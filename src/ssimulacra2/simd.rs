//! The SIMD kernels of the SSIMULACRA2 scorer: AVX2 with FMA on x86_64, NEON on aarch64. Every
//! lane runs the same IEEE operation, in the same order, as the scalar code it replaces
//! (`docs/ssimulacra2.md`), so every score has the same bits with or without them.
//!
//! The kernels (module `kernels`) are written once against one small vector type per
//! architecture (`V`, `V4`, `VD`). Each kernel takes whole blocks of pixels and returns how many
//! it did; the caller finishes the rest with the scalar code, which stays and is the only path
//! under `VIDGATE_SIMD=scalar`.

use std::sync::OnceLock;

use super::{Blur, Job};

/// Proof that the kernels may run: only [`Simd::get`] makes one, and only when the CPU has what
/// the kernels use and `VIDGATE_SIMD=scalar` is not set.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy)]
pub(crate) struct Simd {
    _token: (),
}

/// On other architectures there are no kernels, so there is no token.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[derive(Clone, Copy)]
pub(crate) enum Simd {}

impl Simd {
    /// The token, when the kernels may run; decided once. `None` under `VIDGATE_SIMD=scalar`, on
    /// x86_64 without AVX2 and FMA, and on architectures with no kernels.
    /// `is_x86_feature_detected!` is true only when the OS saves the AVX state.
    pub(crate) fn get() -> Option<Simd> {
        static SIMD: OnceLock<Option<Simd>> = OnceLock::new();
        *SIMD.get_or_init(|| {
            if std::env::var("VIDGATE_SIMD").is_ok_and(|v| v == "scalar") {
                None
            } else {
                native()
            }
        })
    }
}

#[cfg(target_arch = "x86_64")]
fn native() -> Option<Simd> {
    let ok = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    ok.then_some(Simd { _token: () })
}

#[cfg(target_arch = "aarch64")]
fn native() -> Option<Simd> {
    Some(Simd { _token: () })
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn native() -> Option<Simd> {
    None
}

/// Runs `job` inside [`with_fma`] when `simd` is set, else as it is. Every task goes through
/// here on its own thread: a thread does not inherit the target features of the function that
/// starts it. The FMA and AVX2 compile of the scalar tails comes from the trampoline.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline(always)]
pub(crate) fn run<J: Job>(simd: Option<Simd>, job: J) -> J::Out {
    if simd.is_some() {
        // SAFETY: a `Simd` exists only after `Simd::get` detected avx2 and fma, the features
        // `with_fma` enables.
        unsafe { with_fma(job, simd) }
    } else {
        job.go(simd)
    }
}

/// `job`, compiled with AVX2 and FMA: [`Job::go`] and the helpers it calls are
/// `#[inline(always)]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn with_fma<J: Job>(job: J, simd: Option<Simd>) -> J::Out {
    job.go(simd)
}

/// Runs `job`: on other architectures there is no trampoline (FMA is baseline on aarch64).
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn run<J: Job>(simd: Option<Simd>, job: J) -> J::Out {
    job.go(simd)
}

#[cfg(target_arch = "x86_64")]
pub(super) use x86::{blur_blocks, down_row, linear16, norms, vcols, xyb};

#[cfg(target_arch = "aarch64")]
pub(super) use neon::{blur_blocks, down_row, linear16, norms, vcols, xyb};

/// The kernels, shared text. Each takes whole blocks of `N` pixels (the blur: of 4) and returns
/// the number it did, which is the same for every architecture of that width.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod kernels {
    #[cfg(target_arch = "aarch64")]
    use super::neon::{D, N, V, V4, VD};
    #[cfg(target_arch = "x86_64")]
    use super::x86::{D, N, V, V4, VD};
    use super::{Blur, Simd};
    use crate::ssimulacra2::{
        BIAS, C2, Filter, INV_65535, K1_3, K4_3, LOW_DIV_INV, M00, M01, M02, M10, M11, M12, M20,
        M21, M22, P, Q, THRESH, add_terms,
    };

    /// `vrec` of one filter on `N` columns: the state `y1`, `y2` of each column is one lane.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn vrec(f: &Filter, sum: V, y1: &mut [f32; N], y2: &mut [f32; N]) -> V {
        let (p1, p2) = (V::load(y1), V::load(y2));
        let inner = V::splat(-f.d1).mul_add(p1, p2.negate());
        let y = V::splat(f.n2).mul_add(sum, inner);
        p1.store(y2);
        y.store(y1);
        y
    }

    /// `vstep` of `N` columns at a time, as `vcols` does for one: `st` holds the six state runs,
    /// `top` and `bottom` the horizontal pass rows `n - 6` and `n + 4` when the image has them.
    /// A row is present exactly when its block is, so the columns it does are those every run
    /// has. Returns the number of columns done.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    pub(in crate::ssimulacra2) fn vcols(
        _: Simd,
        b: &Blur,
        st: &mut [&mut [f32]; 6],
        out: &mut [f32],
        top: Option<&[f32]>,
        bottom: Option<&[f32]>,
    ) -> usize {
        let [f1, f3, f5] = &b.f;
        let [a1, a2, c1, c2, e1, e2] = st;
        let (a1, a2) = (a1.as_chunks_mut::<N>().0, a2.as_chunks_mut::<N>().0);
        let (c1, c2) = (c1.as_chunks_mut::<N>().0, c2.as_chunks_mut::<N>().0);
        let (e1, e2) = (e1.as_chunks_mut::<N>().0, e2.as_chunks_mut::<N>().0);
        let s1 = a1.iter_mut().zip(a2.iter_mut());
        let s3 = c1.iter_mut().zip(c2.iter_mut());
        let s5 = e1.iter_mut().zip(e2.iter_mut());
        let outs = out.as_chunks_mut::<N>().0.iter_mut();
        let cols = s1.zip(s3).zip(s5).zip(outs);
        let mut tops = top.map(|t| t.as_chunks::<N>().0.iter());
        let mut bots = bottom.map(|t| t.as_chunks::<N>().0.iter());
        let mut done = 0;
        for ((((a1, a2), (c1, c2)), (e1, e2)), o) in cols {
            let (t, u) = (
                tops.as_mut().map(Iterator::next),
                bots.as_mut().map(Iterator::next),
            );
            // `u` itself, not `0.0 + u`, which turns -0.0 into 0.0; `t + 0.0` keeps the add.
            let sum = match (t, u) {
                (Some(Some(t)), Some(Some(u))) => V::load(t).plus(V::load(u)),
                (None, Some(Some(u))) => V::load(u),
                (Some(Some(t)), None) => V::load(t).plus(V::splat(0.0)),
                (None, None) => V::splat(0.0),
                _ => break,
            };
            let y1 = vrec(f1, sum, a1, a2);
            let y3 = vrec(f3, sum, c1, c2);
            let y5 = vrec(f5, sum, e1, e2);
            y1.plus(y3.plus(y5)).store(o);
            done += N;
        }
        done
    }

    /// The coefficients of one filter in the lane form of `step4`.
    struct Coef {
        mul_in: V4,
        shifted: [V4; 3],
        mul_prev2: V4,
        mul_prev: V4,
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn coef(f: &Filter) -> Coef {
        let [s0, s1, s2] = &f.shifted;
        Coef {
            mul_in: V4::load(&f.mul_in),
            shifted: [V4::load(s0), V4::load(s1), V4::load(s2)],
            mul_prev2: V4::load(&f.mul_prev2),
            mul_prev: V4::load(&f.mul_prev),
        }
    }

    /// `step4` of one filter: lane j of the result is `step4`'s lane j. `o` holds the last
    /// block's outputs, of which lanes 2 and 3 are the state `s[1]` and `s[0]`.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn block(c: &Coef, sum: V4, o: V4) -> V4 {
        let [s0, s1, s2] = &c.shifted;
        let v = c.mul_in.mul_lane::<0>(sum);
        let v = s0.mul_add_lane::<1>(sum, v);
        let v = s1.mul_add_lane::<2>(sum, v);
        let v = s2.mul_add_lane::<3>(sum, v);
        let v = c.mul_prev2.mul_add_lane::<2>(o, v);
        c.mul_prev.mul_add_lane::<3>(o, v)
    }

    /// The block loop of `blur_row`: blocks of four outputs from `lo[i] + hi[i]`, as many as the
    /// shortest of the three has. `st` is the state `[prev, prev2]` of each filter, updated.
    /// Returns the outputs done, four per block.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    pub(in crate::ssimulacra2) fn blur_blocks(
        _: Simd,
        b: &Blur,
        lo: &[[f32; 4]],
        hi: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        st: &mut [[f32; 2]; 3],
    ) -> usize {
        let [f1, f3, f5] = &b.f;
        let (c1, c3, c5) = (coef(f1), coef(f3), coef(f5));
        let [s1, s3, s5] = st;
        let mut o1 = V4::load(&[0.0, 0.0, s1[1], s1[0]]);
        let mut o3 = V4::load(&[0.0, 0.0, s3[1], s3[0]]);
        let mut o5 = V4::load(&[0.0, 0.0, s5[1], s5[0]]);
        let mut count = 0;
        for ((lo, hi), dst) in lo.iter().zip(hi).zip(dst) {
            let sum = V4::load(lo).plus(V4::load(hi));
            o1 = block(&c1, sum, o1);
            o3 = block(&c3, sum, o3);
            o5 = block(&c5, sum, o5);
            o1.plus(o3.plus(o5)).store(dst);
            count += 1;
        }
        let (mut a1, mut a3, mut a5) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
        o1.store(&mut a1);
        o3.store(&mut a3);
        o5.store(&mut a5);
        *s1 = [a1[3], a1[2]];
        *s3 = [a3[3], a3[2]];
        *s5 = [a5[3], a5[2]];
        4 * count
    }

    /// `quartic` on `D` lanes.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn quartic(x: VD) -> VD {
        let x2 = x.times(x);
        x2.times(x2)
    }

    /// The six terms of `terms` for `D` pixels from `q` (the SSIM ratio) and `|b - m2|`,
    /// `|a - m1|`, widened, into `out` (a row per term).
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn terms_half(q: VD, bm: VD, am: VD, out: &mut [[f64; D]; 6]) {
        let one = VD::splat(1.0);
        let d = one.minus(q).zero_below();
        let d1 = one.plus(bm).divide(one.plus(am)).minus(one);
        let artifact = d1.zero_below();
        let detail_lost = d1.negate().zero_below();
        let [t0, t1, t2, t3, t4, t5] = out;
        d.store(t0);
        quartic(d).store(t1);
        artifact.store(t2);
        quartic(artifact).store(t3);
        detail_lost.store(t4);
        quartic(detail_lost).store(t5);
    }

    /// The `terms` of `N` pixels at a time, added to `acc` with `add_terms` one pixel after the
    /// other, so no sum is reassociated. `x` is `[x1, x2, mu1, mu2, s11, s22, s12]`, as in
    /// `norms_row`. Returns the pixels done.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    pub(in crate::ssimulacra2) fn norms(_: Simd, x: [&[f32]; 7], acc: &mut [f64; 6]) -> usize {
        let [a, b, m1, m2, v11, v22, v12] = x.map(|v| v.as_chunks::<N>().0);
        let sigmas = v11.iter().zip(v22).zip(v12);
        let blocks = a.iter().zip(b).zip(m1.iter().zip(m2)).zip(sigmas);
        let (c2, two) = (V::splat(C2), V::splat(2.0));
        let one = VD::splat(1.0);
        let mut done = 0;
        for (((a, b), (m1, m2)), ((v11, v22), v12)) in blocks {
            let (a, b, m1, m2) = (V::load(a), V::load(b), V::load(m1), V::load(m2));
            let (v11, v22, v12) = (V::load(v11), V::load(v22), V::load(v12));
            let (mu11, mu22, mu12) = (m1.times(m1), m2.times(m2), m1.times(m2));
            let dm = m1.minus(m2);
            let (sq_lo, sq_hi) = dm.times(dm).widen();
            let num_m = V::narrow(one.minus(sq_lo), one.minus(sq_hi));
            let num_s = two.times(v12.minus(mu12)).plus(c2);
            let den = v11.minus(mu11).plus(v22.minus(mu22)).plus(c2);
            let q = num_m.times(num_s).divide(den);
            let (q_lo, q_hi) = q.widen();
            let (bm_lo, bm_hi) = b.minus(m2).abs().widen();
            let (am_lo, am_hi) = a.minus(m1).abs().widen();
            let mut ts = [[[0.0f64; D]; 6]; 2];
            let [lo, hi] = &mut ts;
            terms_half(q_lo, bm_lo, am_lo, lo);
            terms_half(q_hi, bm_hi, am_hi, hi);
            for half in &ts {
                let [t0, t1, t2, t3, t4, t5] = half;
                let lanes = t0.iter().zip(t1).zip(t2).zip(t3).zip(t4).zip(t5);
                for (((((&x0, &x1), &x2), &x3), &x4), &x5) in lanes {
                    add_terms(acc, &[x0, x1, x2, x3, x4, x5]);
                }
            }
            done += N;
        }
        done
    }

    /// `cube_root_and_add` on `N` lanes.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn cube_root_and_add(x: V, add: V) -> V {
        let (k1_3, k4_3) = (V::splat(K1_3), V::splat(K4_3));
        let xa_3 = k1_3.times(x);
        let mut r = x.cbrt_seed();
        for _ in 0..3 {
            let r2 = r.times(r);
            r = xa_3.negate().mul_add(r2.times(r2), k4_3.times(r));
        }
        let r2 = r.times(r);
        r = k1_3.mul_add(x.negate().mul_add(r2.times(r2), r), r);
        let r2 = r.times(r);
        r2.mul_add(x, add)
    }

    /// One `m` of `xyb_pixel`, clamped at 0: `m.0 * r + (m.1 * g + (m.2 * b + BIAS))`, fused.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn opsin(m: [f32; 3], r: V, g: V, b: V) -> V {
        let [c0, c1, c2] = m;
        let inner = V::splat(c2).mul_add(b, V::splat(BIAS));
        let mid = V::splat(c1).mul_add(g, inner);
        V::splat(c0).mul_add(r, mid).zero_below()
    }

    /// `xyb_pixel` on `N` pixels at a time: `ins` the linear `r`, `g`, `b`, `outs` the X', Y'
    /// and B' planes. Returns the pixels done.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    pub(in crate::ssimulacra2) fn xyb(
        _: Simd,
        ins: [&[f32]; 3],
        outs: &mut [&mut [f32]; 3],
        neg_cbrt_bias: f32,
    ) -> usize {
        let [r, g, b] = ins.map(|v| v.as_chunks::<N>().0);
        let [xo, yo, zo] = outs;
        let (xo, yo) = (xo.as_chunks_mut::<N>().0, yo.as_chunks_mut::<N>().0);
        let zo = zo.as_chunks_mut::<N>().0;
        let ins = r.iter().zip(g).zip(b);
        let outs = xo.iter_mut().zip(yo.iter_mut()).zip(zo.iter_mut());
        let neg_bias = V::splat(neg_cbrt_bias);
        let half = V::splat(0.5);
        let mut done = 0;
        for (((r, g), b), ((xo, yo), zo)) in ins.zip(outs) {
            let (r, g, b) = (V::load(r), V::load(g), V::load(b));
            let m0 = cube_root_and_add(opsin([M00, M01, M02], r, g, b), neg_bias);
            let m1 = cube_root_and_add(opsin([M10, M11, M12], r, g, b), neg_bias);
            let m2 = cube_root_and_add(opsin([M20, M21, M22], r, g, b), neg_bias);
            let x = half.times(m0.minus(m1));
            let y = half.times(m0.plus(m1));
            x.times(V::splat(14.0)).plus(V::splat(0.42)).store(xo);
            y.plus(V::splat(0.01)).store(yo);
            m2.minus(y).plus(V::splat(0.55)).store(zo);
            done += N;
        }
        done
    }

    /// `srgb_to_linear` on `N` lanes.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    fn srgb_to_linear(x: V) -> V {
        let [p0, p1, p2, p3, p4] = P;
        let [q0, q1, q2, q3, q4] = Q;
        let linear = x.times(V::splat(LOW_DIV_INV));
        let yp = V::splat(p4).mul_add(x, V::splat(p3));
        let yp = yp.mul_add(x, V::splat(p2));
        let yp = yp.mul_add(x, V::splat(p1));
        let yp = yp.mul_add(x, V::splat(p0));
        let yq = V::splat(q4).mul_add(x, V::splat(q3));
        let yq = yq.mul_add(x, V::splat(q2));
        let yq = yq.mul_add(x, V::splat(q1));
        let yq = yq.mul_add(x, V::splat(q0));
        x.above(V::splat(THRESH), yp.divide(yq), linear)
    }

    /// `linear16_px` on `N` pixels at a time. The samples of a block become floats (exact) in
    /// stack arrays, then `x = v * INV_65535` and the transfer function run on lanes. Returns the
    /// pixels done.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    pub(in crate::ssimulacra2) fn linear16(
        _: Simd,
        px: &[[u16; 3]],
        r: &mut [f32],
        g: &mut [f32],
        b: &mut [f32],
    ) -> usize {
        let (r, g) = (r.as_chunks_mut::<N>().0, g.as_chunks_mut::<N>().0);
        let b = b.as_chunks_mut::<N>().0;
        let outs = r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut());
        let scale = V::splat(INV_65535);
        let mut done = 0;
        for (p, ((r, g), b)) in px.as_chunks::<N>().0.iter().zip(outs) {
            let (mut fr, mut fg, mut fb) = ([0.0f32; N], [0.0f32; N], [0.0f32; N]);
            let fs = fr.iter_mut().zip(fg.iter_mut()).zip(fb.iter_mut());
            for (&[pr, pg, pb], ((fr, fg), fb)) in p.iter().zip(fs) {
                *fr = f32::from(pr);
                *fg = f32::from(pg);
                *fb = f32::from(pb);
            }
            srgb_to_linear(V::load(&fr).times(scale)).store(r);
            srgb_to_linear(V::load(&fg).times(scale)).store(g);
            srgb_to_linear(V::load(&fb).times(scale)).store(b);
            done += N;
        }
        done
    }

    /// The downsample of one row from row 1 on, `N` outputs at a time from `2 * N` values of
    /// each of `top` and `bottom`: `((((0.0 + a00) + a01) + a10) + a11) * 0.25`. Only whole
    /// pairs of columns: the odd last column is the caller's. Returns the outputs done.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[inline]
    pub(in crate::ssimulacra2) fn down_row(
        _: Simd,
        top: &[f32],
        bottom: &[f32],
        dst: &mut [f32],
    ) -> usize {
        let tops = top.as_chunks::<N>().0.as_chunks::<2>().0;
        let bots = bottom.as_chunks::<N>().0.as_chunks::<2>().0;
        let quarter = V::splat(0.25);
        let mut done = 0;
        for ((t, u), o) in tops.iter().zip(bots).zip(dst.as_chunks_mut::<N>().0) {
            let (t_even, t_odd) = V::evens_odds(t);
            let (u_even, u_odd) = V::evens_odds(u);
            let sum = V::splat(0.0).plus(t_even).plus(t_odd);
            let sum = sum.plus(u_even).plus(u_odd);
            sum.times(quarter).store(o);
            done += N;
        }
        done
    }
}

/// AVX2 and FMA: eight f32 lanes (`V`), four f32 lanes for the blur block (`V4`) and four f64
/// lanes (`VD`). Every method is a safe `#[target_feature]` function; only the kernels' entry
/// functions and the memory helpers are `unsafe` inside.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{Blur, Simd, kernels};

    /// f32 lanes of `V`.
    pub(super) const N: usize = 8;
    /// f64 lanes of `VD`: half of `N`.
    pub(super) const D: usize = N / 2;

    /// Unaligned loads and stores; the array reference proves the bounds.
    #[allow(unsafe_code)]
    mod mem {
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn load(a: &[f32; 8]) -> __m256 {
            // SAFETY: `a` is 8 readable f32 (32 bytes); the load is unaligned and avx is enabled
            // on this function.
            unsafe { _mm256_loadu_ps(a.as_ptr()) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn store(a: &mut [f32; 8], v: __m256) {
            // SAFETY: `a` is 8 writable f32 (32 bytes); the store is unaligned and avx is enabled
            // on this function.
            unsafe { _mm256_storeu_ps(a.as_mut_ptr(), v) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn load4(a: &[f32; 4]) -> __m128 {
            // SAFETY: `a` is 4 readable f32 (16 bytes); the load is unaligned and sse is x86_64
            // baseline.
            unsafe { _mm_loadu_ps(a.as_ptr()) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn store4(a: &mut [f32; 4], v: __m128) {
            // SAFETY: `a` is 4 writable f32 (16 bytes); the store is unaligned and sse is x86_64
            // baseline.
            unsafe { _mm_storeu_ps(a.as_mut_ptr(), v) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn store_f64(a: &mut [f64; 4], v: __m256d) {
            // SAFETY: `a` is 4 writable f64 (32 bytes); the store is unaligned and avx is enabled
            // on this function.
            unsafe { _mm256_storeu_pd(a.as_mut_ptr(), v) }
        }
    }

    /// Eight f32 lanes.
    #[derive(Clone, Copy)]
    pub(super) struct V(__m256);

    /// Four f32 lanes: a block of the horizontal blur.
    #[derive(Clone, Copy)]
    pub(super) struct V4(__m128);

    /// Four f64 lanes.
    #[derive(Clone, Copy)]
    pub(super) struct VD(__m256d);

    impl V {
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn splat(x: f32) -> V {
            V(_mm256_set1_ps(x))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn load(a: &[f32; N]) -> V {
            V(mem::load(a))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn store(self, a: &mut [f32; N]) {
            mem::store(a, self.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn plus(self, o: V) -> V {
            V(_mm256_add_ps(self.0, o.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn minus(self, o: V) -> V {
            V(_mm256_sub_ps(self.0, o.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn times(self, o: V) -> V {
            V(_mm256_mul_ps(self.0, o.0))
        }

        /// A true divide, never a reciprocal estimate.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn divide(self, o: V) -> V {
            V(_mm256_div_ps(self.0, o.0))
        }

        /// `self * b + c` with one rounding.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn mul_add(self, b: V, c: V) -> V {
            V(_mm256_fmadd_ps(self.0, b.0, c.0))
        }

        /// The sign flip of `-x`: it flips a NaN's sign too.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn negate(self) -> V {
            V(_mm256_xor_ps(self.0, _mm256_set1_ps(-0.0)))
        }

        /// `x.abs()`: clears the sign bit, a NaN's too.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn abs(self) -> V {
            V(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0))
        }

        /// `if x < 0.0 { 0.0 } else { x }` per lane: the compare is ordered, so a NaN and -0.0
        /// are kept.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn zero_below(self) -> V {
            let zero = _mm256_setzero_ps();
            let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, zero);
            V(_mm256_blendv_ps(self.0, zero, lt))
        }

        /// `if x > t { a } else { b }` per lane, ordered: a NaN `x` gives `b`.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn above(self, t: V, a: V, b: V) -> V {
            let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(self.0, t.0);
            V(_mm256_blendv_ps(b.0, a.0, gt))
        }

        /// The bit-trick start of `cube_root_and_add`: `0x5480_0000 - (bits >> 23) * 0x2A_AAAA`
        /// in wrapping i32, 0 for bits 0 (-0.0 takes the formula).
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn cbrt_seed(self) -> V {
            let m = _mm256_castps_si256(self.0);
            let q = _mm256_mullo_epi32(_mm256_srai_epi32::<23>(m), _mm256_set1_epi32(0x2A_AAAA));
            let s = _mm256_sub_epi32(_mm256_set1_epi32(0x5480_0000), q);
            let zero = _mm256_cmpeq_epi32(m, _mm256_setzero_si256());
            V(_mm256_castsi256_ps(_mm256_andnot_si256(zero, s)))
        }

        /// `f64::from` per lane: the lower four, then the upper four.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn widen(self) -> (VD, VD) {
            let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(self.0));
            let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(self.0));
            (VD(lo), VD(hi))
        }

        /// `as f32` per lane (round to nearest even), `lo` the lower four lanes.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn narrow(lo: VD, hi: VD) -> V {
            V(_mm256_set_m128(
                _mm256_cvtpd_ps(hi.0),
                _mm256_cvtpd_ps(lo.0),
            ))
        }

        /// The values at even and at odd places of the 16 values of `c`, in order.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn evens_odds(c: &[[f32; N]; 2]) -> (V, V) {
            let [c0, c1] = c;
            let (a, b) = (mem::load(c0), mem::load(c1));
            let evens = _mm256_shuffle_ps::<0x88>(a, b);
            let odds = _mm256_shuffle_ps::<0xDD>(a, b);
            (V(in_order(evens)), V(in_order(odds)))
        }
    }

    /// Puts the quarters of a `_mm256_shuffle_ps` of two vectors (a0 a2 b0 b2 | a4 a6 b4 b6)
    /// back in order: a0 a2 a4 a6 b0 b2 b4 b6.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn in_order(x: __m256) -> __m256 {
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(x)))
    }

    impl VD {
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn splat(x: f64) -> VD {
            VD(_mm256_set1_pd(x))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn plus(self, o: VD) -> VD {
            VD(_mm256_add_pd(self.0, o.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn minus(self, o: VD) -> VD {
            VD(_mm256_sub_pd(self.0, o.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn times(self, o: VD) -> VD {
            VD(_mm256_mul_pd(self.0, o.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn divide(self, o: VD) -> VD {
            VD(_mm256_div_pd(self.0, o.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn negate(self) -> VD {
            VD(_mm256_xor_pd(self.0, _mm256_set1_pd(-0.0)))
        }

        /// `if x < 0.0 { 0.0 } else { x }` per lane, ordered.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn zero_below(self) -> VD {
            let zero = _mm256_setzero_pd();
            let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(self.0, zero);
            VD(_mm256_blendv_pd(self.0, zero, lt))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn store(self, a: &mut [f64; D]) {
            mem::store_f64(a, self.0)
        }
    }

    /// Lane `I` of `v` in every lane.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bc<const I: i32>(v: __m128) -> __m128 {
        _mm_permutevar_ps(v, _mm_set1_epi32(I))
    }

    impl V4 {
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn load(a: &[f32; 4]) -> V4 {
            V4(mem::load4(a))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn store(self, a: &mut [f32; 4]) {
            mem::store4(a, self.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn plus(self, o: V4) -> V4 {
            V4(_mm_add_ps(self.0, o.0))
        }

        /// `self * v[I]`.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn mul_lane<const I: i32>(self, v: V4) -> V4 {
            V4(_mm_mul_ps(self.0, bc::<I>(v.0)))
        }

        /// `self * v[I] + acc` with one rounding.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(super) fn mul_add_lane<const I: i32>(self, v: V4, acc: V4) -> V4 {
            V4(_mm_fmadd_ps(self.0, bc::<I>(v.0), acc.0))
        }
    }

    /// [`kernels::vcols`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn vcols(
        s: Simd,
        b: &Blur,
        st: &mut [&mut [f32]; 6],
        out: &mut [f32],
        top: Option<&[f32]>,
        bottom: Option<&[f32]>,
    ) -> usize {
        // SAFETY: a Simd exists only after Simd::get detected avx2 and fma
        unsafe { kernels::vcols(s, b, st, out, top, bottom) }
    }

    /// [`kernels::blur_blocks`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn blur_blocks(
        s: Simd,
        b: &Blur,
        lo: &[[f32; 4]],
        hi: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        st: &mut [[f32; 2]; 3],
    ) -> usize {
        // SAFETY: a Simd exists only after Simd::get detected avx2 and fma
        unsafe { kernels::blur_blocks(s, b, lo, hi, dst, st) }
    }

    /// [`kernels::norms`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn norms(s: Simd, x: [&[f32]; 7], acc: &mut [f64; 6]) -> usize {
        // SAFETY: a Simd exists only after Simd::get detected avx2 and fma
        unsafe { kernels::norms(s, x, acc) }
    }

    /// [`kernels::xyb`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn xyb(
        s: Simd,
        ins: [&[f32]; 3],
        outs: &mut [&mut [f32]; 3],
        bias: f32,
    ) -> usize {
        // SAFETY: a Simd exists only after Simd::get detected avx2 and fma
        unsafe { kernels::xyb(s, ins, outs, bias) }
    }

    /// [`kernels::linear16`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn linear16(
        s: Simd,
        px: &[[u16; 3]],
        r: &mut [f32],
        g: &mut [f32],
        b: &mut [f32],
    ) -> usize {
        // SAFETY: a Simd exists only after Simd::get detected avx2 and fma
        unsafe { kernels::linear16(s, px, r, g, b) }
    }

    /// [`kernels::down_row`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn down_row(
        s: Simd,
        top: &[f32],
        bottom: &[f32],
        dst: &mut [f32],
    ) -> usize {
        // SAFETY: a Simd exists only after Simd::get detected avx2 and fma
        unsafe { kernels::down_row(s, top, bottom, dst) }
    }
}

/// NEON, baseline on aarch64: four f32 lanes (`V`, also the blur block `V4`) and two f64 lanes
/// (`VD`). Every method is a safe `#[target_feature]` function; only the kernels' entry
/// functions and the memory helpers are `unsafe` inside.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{Blur, Simd, kernels};

    /// [`kernels::vcols`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn vcols(
        s: Simd,
        b: &Blur,
        st: &mut [&mut [f32]; 6],
        out: &mut [f32],
        top: Option<&[f32]>,
        bottom: Option<&[f32]>,
    ) -> usize {
        // SAFETY: neon is aarch64 baseline, which a Simd stands for
        unsafe { kernels::vcols(s, b, st, out, top, bottom) }
    }

    /// [`kernels::blur_blocks`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn blur_blocks(
        s: Simd,
        b: &Blur,
        lo: &[[f32; 4]],
        hi: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        st: &mut [[f32; 2]; 3],
    ) -> usize {
        // SAFETY: neon is aarch64 baseline, which a Simd stands for
        unsafe { kernels::blur_blocks(s, b, lo, hi, dst, st) }
    }

    /// [`kernels::norms`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn norms(s: Simd, x: [&[f32]; 7], acc: &mut [f64; 6]) -> usize {
        // SAFETY: neon is aarch64 baseline, which a Simd stands for
        unsafe { kernels::norms(s, x, acc) }
    }

    /// [`kernels::xyb`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn xyb(
        s: Simd,
        ins: [&[f32]; 3],
        outs: &mut [&mut [f32]; 3],
        bias: f32,
    ) -> usize {
        // SAFETY: neon is aarch64 baseline, which a Simd stands for
        unsafe { kernels::xyb(s, ins, outs, bias) }
    }

    /// [`kernels::linear16`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn linear16(
        s: Simd,
        px: &[[u16; 3]],
        r: &mut [f32],
        g: &mut [f32],
        b: &mut [f32],
    ) -> usize {
        // SAFETY: neon is aarch64 baseline, which a Simd stands for
        unsafe { kernels::linear16(s, px, r, g, b) }
    }

    /// [`kernels::down_row`], entered through a `Simd`.
    #[allow(unsafe_code)]
    pub(in crate::ssimulacra2) fn down_row(
        s: Simd,
        top: &[f32],
        bottom: &[f32],
        dst: &mut [f32],
    ) -> usize {
        // SAFETY: neon is aarch64 baseline, which a Simd stands for
        unsafe { kernels::down_row(s, top, bottom, dst) }
    }

    /// f32 lanes of `V`.
    pub(super) const N: usize = 4;
    /// f64 lanes of `VD`: half of `N`.
    pub(super) const D: usize = N / 2;

    /// Loads and stores; the array reference proves the bounds.
    #[allow(unsafe_code)]
    mod mem {
        use std::arch::aarch64::*;

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn load(a: &[f32; 4]) -> float32x4_t {
            // SAFETY: `a` is 4 readable f32 (16 bytes); neon is aarch64 baseline.
            unsafe { vld1q_f32(a.as_ptr()) }
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn store(a: &mut [f32; 4], v: float32x4_t) {
            // SAFETY: `a` is 4 writable f32 (16 bytes); neon is aarch64 baseline.
            unsafe { vst1q_f32(a.as_mut_ptr(), v) }
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn store_f64(a: &mut [f64; 2], v: float64x2_t) {
            // SAFETY: `a` is 2 writable f64 (16 bytes); neon is aarch64 baseline.
            unsafe { vst1q_f64(a.as_mut_ptr(), v) }
        }
    }

    /// Four f32 lanes.
    #[derive(Clone, Copy)]
    pub(super) struct V(float32x4_t);

    /// The blur block is four lanes too.
    pub(super) type V4 = V;

    /// Two f64 lanes.
    #[derive(Clone, Copy)]
    pub(super) struct VD(float64x2_t);

    impl V {
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn splat(x: f32) -> V {
            V(vdupq_n_f32(x))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn load(a: &[f32; N]) -> V {
            V(mem::load(a))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn store(self, a: &mut [f32; N]) {
            mem::store(a, self.0)
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn plus(self, o: V) -> V {
            V(vaddq_f32(self.0, o.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn minus(self, o: V) -> V {
            V(vsubq_f32(self.0, o.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn times(self, o: V) -> V {
            V(vmulq_f32(self.0, o.0))
        }

        /// A true divide, never a reciprocal estimate.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn divide(self, o: V) -> V {
            V(vdivq_f32(self.0, o.0))
        }

        /// `self * b + c` with one rounding: `vfmaq_f32(a, b, c)` is `a + b * c`, fused (not
        /// `vmlaq_f32`).
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn mul_add(self, b: V, c: V) -> V {
            V(vfmaq_f32(c.0, self.0, b.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn negate(self) -> V {
            V(vnegq_f32(self.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn abs(self) -> V {
            V(vabsq_f32(self.0))
        }

        /// `if x < 0.0 { 0.0 } else { x }` per lane: the compare is ordered, so a NaN and -0.0
        /// are kept.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn zero_below(self) -> V {
            V(vbslq_f32(vcltzq_f32(self.0), vdupq_n_f32(0.0), self.0))
        }

        /// `if x > t { a } else { b }` per lane, ordered: a NaN `x` gives `b`.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn above(self, t: V, a: V, b: V) -> V {
            V(vbslq_f32(vcgtq_f32(self.0, t.0), a.0, b.0))
        }

        /// The bit-trick start of `cube_root_and_add`: `0x5480_0000 - (bits >> 23) * 0x2A_AAAA`
        /// in wrapping i32, 0 for bits 0 (-0.0 takes the formula).
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn cbrt_seed(self) -> V {
            let m = vreinterpretq_s32_f32(self.0);
            let q = vmulq_s32(vshrq_n_s32::<23>(m), vdupq_n_s32(0x2A_AAAA));
            let s = vsubq_s32(vdupq_n_s32(0x5480_0000), q);
            let seed = vbicq_u32(vreinterpretq_u32_s32(s), vceqzq_s32(m));
            V(vreinterpretq_f32_u32(seed))
        }

        /// `f64::from` per lane: the lower two, then the upper two.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn widen(self) -> (VD, VD) {
            let lo = vcvt_f64_f32(vget_low_f32(self.0));
            (VD(lo), VD(vcvt_high_f64_f32(self.0)))
        }

        /// `as f32` per lane (round to nearest even), `lo` the lower two lanes.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn narrow(lo: VD, hi: VD) -> V {
            V(vcvt_high_f32_f64(vcvt_f32_f64(lo.0), hi.0))
        }

        /// The values at even and at odd places of the 8 values of `c`, in order.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn evens_odds(c: &[[f32; N]; 2]) -> (V, V) {
            let [c0, c1] = c;
            let (a, b) = (mem::load(c0), mem::load(c1));
            (V(vuzp1q_f32(a, b)), V(vuzp2q_f32(a, b)))
        }

        /// `self * v[I]`.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn mul_lane<const I: i32>(self, v: V) -> V {
            V(vmulq_laneq_f32::<I>(self.0, v.0))
        }

        /// `self * v[I] + acc` with one rounding (FMLA by element).
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn mul_add_lane<const I: i32>(self, v: V, acc: V) -> V {
            V(vfmaq_laneq_f32::<I>(acc.0, self.0, v.0))
        }
    }

    impl VD {
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn splat(x: f64) -> VD {
            VD(vdupq_n_f64(x))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn plus(self, o: VD) -> VD {
            VD(vaddq_f64(self.0, o.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn minus(self, o: VD) -> VD {
            VD(vsubq_f64(self.0, o.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn times(self, o: VD) -> VD {
            VD(vmulq_f64(self.0, o.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn divide(self, o: VD) -> VD {
            VD(vdivq_f64(self.0, o.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn negate(self) -> VD {
            VD(vnegq_f64(self.0))
        }

        /// `if x < 0.0 { 0.0 } else { x }` per lane, ordered.
        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn zero_below(self) -> VD {
            VD(vbslq_f64(vcltzq_f64(self.0), vdupq_n_f64(0.0), self.0))
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(super) fn store(self, a: &mut [f64; D]) {
            mem::store_f64(a, self.0)
        }
    }
}

/// With no kernels on this architecture a `Simd` cannot exist, so the entries are never called.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod none {
    use super::{Blur, Simd};

    pub(in crate::ssimulacra2) fn vcols(
        s: Simd,
        _b: &Blur,
        _st: &mut [&mut [f32]; 6],
        _out: &mut [f32],
        _top: Option<&[f32]>,
        _bottom: Option<&[f32]>,
    ) -> usize {
        match s {}
    }

    pub(in crate::ssimulacra2) fn blur_blocks(
        s: Simd,
        _b: &Blur,
        _lo: &[[f32; 4]],
        _hi: &[[f32; 4]],
        _dst: &mut [[f32; 4]],
        _st: &mut [[f32; 2]; 3],
    ) -> usize {
        match s {}
    }

    pub(in crate::ssimulacra2) fn norms(s: Simd, _x: [&[f32]; 7], _acc: &mut [f64; 6]) -> usize {
        match s {}
    }

    pub(in crate::ssimulacra2) fn xyb(
        s: Simd,
        _ins: [&[f32]; 3],
        _outs: &mut [&mut [f32]; 3],
        _bias: f32,
    ) -> usize {
        match s {}
    }

    pub(in crate::ssimulacra2) fn linear16(
        s: Simd,
        _px: &[[u16; 3]],
        _r: &mut [f32],
        _g: &mut [f32],
        _b: &mut [f32],
    ) -> usize {
        match s {}
    }

    pub(in crate::ssimulacra2) fn down_row(
        s: Simd,
        _top: &[f32],
        _bottom: &[f32],
        _dst: &mut [f32],
    ) -> usize {
        match s {}
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(super) use none::{blur_blocks, down_row, linear16, norms, vcols, xyb};
