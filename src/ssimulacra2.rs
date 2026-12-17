//! SSIMULACRA2, ported from libjxl v0.11.2 (`tools/ssimulacra2.cc` and what it calls; the map of
//! functions is in `docs/ssimulacra2.md`). Every float operation keeps libjxl's type (f32 or f64)
//! and order. `mul_add` (one rounding) stands exactly where libjxl uses a Highway
//! `MulAdd`/`NegMulAdd`/`NegMulSub`, which is fused on the x86-64 AVX2 build; everywhere else the
//! operations are plain, as libjxl's scalar C++ is on baseline x86-64.
// The constants keep the digits of the libjxl source.
#![allow(clippy::excessive_precision)]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::{Error, Limits};

/// One image of a pair: interleaved RGB, row-major with no padding, `3 * width * height`
/// samples, sRGB-encoded (as the libjxl tool reads a PPM or PNG without colour chunks).
#[derive(Debug, Clone, Copy)]
pub enum Image<'a> {
    /// 8-bit samples, `0..=255`.
    Rgb8(&'a [u8]),
    /// 16-bit samples, `0..=65535`.
    Rgb16(&'a [u16]),
}

impl Image<'_> {
    fn samples(&self) -> usize {
        match self {
            Image::Rgb8(d) => d.len(),
            Image::Rgb16(d) => d.len(),
        }
    }
}

/// The SSIMULACRA2 scorer for one frame size. It owns every buffer a score needs (about
/// `72 * width * height` bytes, `docs/ssimulacra2.md`), allocated once by [`Ssimulacra2::new`] and
/// reused by every [`Ssimulacra2::score`].
pub struct Ssimulacra2 {
    width: usize,
    height: usize,
    /// Linear RGB of the reference and the distorted image, three planes each of
    /// `width * height` floats; each scale is downsampled in place, packed at its own width.
    lin: [Vec<f32>; 2],
    /// Positive XYB of both images at the current scale, same layout.
    xyb: [Vec<f32>; 2],
    /// One plane each: the blurred `x1*x1`, `x2*x2`, `x1*x2`, `x1` and `x2`.
    planes: [Vec<f32>; 5],
    /// The output of the horizontal blur pass.
    temp: Vec<f32>,
    /// The vertical pass state per column: the last two outputs of each of the three filters.
    columns: Vec<[f32; 6]>,
    srgb8: [f32; 256],
    blur: Blur,
    neg_cbrt_bias: f32,
}

impl Ssimulacra2 {
    /// The scorer for `width` x `height` pairs. Errors: [`Error::TooSmall`] below 8x8,
    /// [`Error::LimitExceeded`] when the buffers would pass `limits.max_alloc`.
    pub fn new(width: usize, height: usize, limits: &Limits) -> Result<Self, Error> {
        if width < 8 || height < 8 {
            return Err(Error::TooSmall);
        }
        let bytes = alloc_bytes(width, height).ok_or(Error::LimitExceeded)?;
        if bytes > limits.max_alloc {
            return Err(Error::LimitExceeded);
        }
        // Cannot overflow: alloc_bytes checked 72 * width * height.
        let p = width * height;
        Ok(Self {
            width,
            height,
            lin: [zeroed(3 * p, 0.0)?, zeroed(3 * p, 0.0)?],
            xyb: [zeroed(3 * p, 0.0)?, zeroed(3 * p, 0.0)?],
            planes: [
                zeroed(p, 0.0)?,
                zeroed(p, 0.0)?,
                zeroed(p, 0.0)?,
                zeroed(p, 0.0)?,
                zeroed(p, 0.0)?,
            ],
            temp: zeroed(p, 0.0)?,
            columns: zeroed(width, [0.0; 6])?,
            srgb8: std::array::from_fn(|i| srgb_to_linear(i as f32 * INV_255)),
            blur: recursive_gaussian(1.5),
            // libjxl's -cbrtf(bias) is folded at compile time (correctly rounded); the f64 cube
            // root rounded to f32 is the same value.
            neg_cbrt_bias: -(f64::from(BIAS).cbrt() as f32),
        })
    }

    /// The SSIMULACRA2 score of `distorted` against `reference` (not symmetric): 100 for
    /// identical images, lower for worse, unbounded below. Errors: [`Error::SizeMismatch`] when
    /// an image does not hold `3 * width * height` samples, [`Error::Cancelled`] when `cancel`
    /// is set (checked between steps).
    pub fn score(
        &mut self,
        reference: Image<'_>,
        distorted: Image<'_>,
        cancel: &AtomicBool,
    ) -> Result<f64, Error> {
        #[cfg(target_arch = "x86_64")]
        if let Some(got) = x86::score(self, reference, distorted, cancel) {
            return got;
        }
        self.score_body(reference, distorted, cancel)
    }

    /// The body of [`Ssimulacra2::score`], inlined into each kernel with the helpers below, so
    /// each kernel compiles all of it with its own target features.
    #[inline(always)]
    fn score_body(
        &mut self,
        reference: Image<'_>,
        distorted: Image<'_>,
        cancel: &AtomicBool,
    ) -> Result<f64, Error> {
        let p0 = self.width * self.height;
        if reference.samples() != 3 * p0 || distorted.samples() != 3 * p0 {
            return Err(Error::SizeMismatch);
        }
        check(cancel)?;
        let Self {
            width,
            height,
            lin,
            xyb,
            planes,
            temp,
            columns,
            srgb8,
            blur,
            neg_cbrt_bias,
        } = self;
        for (img, l) in [reference, distorted].into_iter().zip(lin.iter_mut()) {
            to_linear(img, srgb8, l, p0);
        }
        let mut norms = [Norms::default(); 6];
        let mut count = 0;
        let (mut w, mut h) = (*width, *height);
        for (scale, slot) in norms.iter_mut().enumerate() {
            // libjxl checks the size of the previous scale, so the last scale can be 4 wide.
            if w < 8 || h < 8 {
                break;
            }
            check(cancel)?;
            if scale > 0 {
                for l in lin.iter_mut() {
                    for plane in l.chunks_mut(p0) {
                        downsample(plane, w, h);
                    }
                }
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
            let p = w * h;
            for (l, x) in lin.iter().zip(xyb.iter_mut()) {
                to_xyb(l, x, p0, p, *neg_cbrt_bias);
            }
            let [xa, xb] = xyb.each_ref();
            for (c, (x1, x2)) in xa.chunks(p0).zip(xb.chunks(p0)).enumerate() {
                check(cancel)?;
                let (x1, x2) = (&x1[..p], &x2[..p]);
                {
                    let [s11, s22, s12, mu1, mu2] = planes.each_mut();
                    let outs = s11
                        .iter_mut()
                        .zip(s22.iter_mut())
                        .zip(s12.iter_mut())
                        .zip(mu1.iter_mut().zip(mu2.iter_mut()));
                    for ((&a, &b), (((o11, o22), o12), (m1, m2))) in x1.iter().zip(x2).zip(outs) {
                        *o11 = a * a;
                        *o22 = b * b;
                        *o12 = a * b;
                        *m1 = a;
                        *m2 = b;
                    }
                }
                for buf in planes.iter_mut() {
                    blur_plane(blur, &mut buf[..p], &mut temp[..p], w, columns);
                }
                let [s11, s22, s12, mu1, mu2] = planes.each_ref();
                let (ssim, edge) = plane_norms(
                    x1,
                    x2,
                    &mu1[..p],
                    &mu2[..p],
                    &s11[..p],
                    &s22[..p],
                    &s12[..p],
                );
                slot.ssim[2 * c] = ssim[0];
                slot.ssim[2 * c + 1] = ssim[1];
                slot.edge[4 * c..4 * c + 4].copy_from_slice(&edge);
            }
            count += 1;
        }
        Ok(final_score(&norms[..count]))
    }
}

/// The x86_64 kernel: the same code compiled with FMA, so each `mul_add` is one instruction, not
/// a call to `fmaf`. Both round once, correctly, so every score has the same bits.
/// `VIDGATE_SIMD=scalar` forces the plain code.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicBool;

    use super::{Error, Image, Ssimulacra2};

    /// FMA is usable and the plain code is not forced. `is_x86_feature_detected!("fma")` is true
    /// only when the OS saves the AVX state.
    pub(super) fn available() -> bool {
        static FMA: OnceLock<bool> = OnceLock::new();
        *FMA.get_or_init(|| {
            !std::env::var("VIDGATE_SIMD").is_ok_and(|v| v == "scalar")
                && is_x86_feature_detected!("fma")
        })
    }

    /// The score with the FMA kernel; `None` when it is not [`available`].
    #[allow(unsafe_code)]
    pub(super) fn score(
        s: &mut Ssimulacra2,
        reference: Image<'_>,
        distorted: Image<'_>,
        cancel: &AtomicBool,
    ) -> Option<Result<f64, Error>> {
        if !available() {
            return None;
        }
        // SAFETY: `available` detected `fma`, the only feature `score_fma` enables.
        Some(unsafe { score_fma(s, reference, distorted, cancel) })
    }

    #[target_feature(enable = "fma")]
    fn score_fma(
        s: &mut Ssimulacra2,
        reference: Image<'_>,
        distorted: Image<'_>,
        cancel: &AtomicBool,
    ) -> Result<f64, Error> {
        s.score_body(reference, distorted, cancel)
    }
}

/// Bytes the buffers of a `width` x `height` scorer take: 18 planes of f32 (linear RGB and XYB
/// of both images, five blurred planes and the blur temp) and 24 bytes of blur state per column.
pub(crate) fn alloc_bytes(width: usize, height: usize) -> Option<usize> {
    let p = width.checked_mul(height)?;
    p.checked_mul(72)?.checked_add(width.checked_mul(24)?)
}

fn zeroed<T: Clone>(n: usize, v: T) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::LimitExceeded)?;
    out.resize(n, v);
    Ok(out)
}

fn check(cancel: &AtomicBool) -> Result<(), Error> {
    if cancel.load(Ordering::Relaxed) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

// ---- Input: samples to linear sRGB (lib/jxl/enc_external_image.cc, lib/jxl/cms) ----

/// `1.0f / ((1 << bits) - 1)` of `ConvertFromExternalNoSizeCheck`.
const INV_255: f32 = 1.0 / 255.0;
const INV_65535: f32 = 1.0 / 65535.0;

/// `TF_SRGB::DisplayFromEncoded` (lib/jxl/cms/transfer_functions-inl.h) for `x >= 0`: the
/// rational polynomial of `EvalRationalPolynomial`, Horner with fused steps, true division.
#[inline(always)]
fn srgb_to_linear(x: f32) -> f32 {
    const P: [f32; 5] = [
        2.200248328e-04,
        1.043637593e-02,
        1.624820318e-01,
        7.961564959e-01,
        8.210152774e-01,
    ];
    const Q: [f32; 5] = [
        2.631846970e-01,
        1.076976492e+00,
        4.987528350e-01,
        -5.512498495e-02,
        6.521209011e-03,
    ];
    const THRESH: f32 = 0.04045;
    const LOW_DIV_INV: f32 = 1.0 / 12.92;
    let linear = x * LOW_DIV_INV;
    let [p0, p1, p2, p3, p4] = P;
    let [q0, q1, q2, q3, q4] = Q;
    let yp = p4
        .mul_add(x, p3)
        .mul_add(x, p2)
        .mul_add(x, p1)
        .mul_add(x, p0);
    let yq = q4
        .mul_add(x, q3)
        .mul_add(x, q2)
        .mul_add(x, q1)
        .mul_add(x, q0);
    let poly = yp / yq;
    if x > THRESH { poly } else { linear }
}

#[inline(always)]
fn to_linear(img: Image<'_>, lut: &[f32; 256], lin: &mut [f32], p0: usize) {
    let mut planes = lin.chunks_exact_mut(p0);
    let (Some(r), Some(g), Some(b)) = (planes.next(), planes.next(), planes.next()) else {
        return;
    };
    let outs = r.iter_mut().zip(g.iter_mut().zip(b.iter_mut()));
    match img {
        Image::Rgb8(d) => {
            for (&[pr, pg, pb], (r, (g, b))) in d.as_chunks::<3>().0.iter().zip(outs) {
                *r = lut[usize::from(pr)];
                *g = lut[usize::from(pg)];
                *b = lut[usize::from(pb)];
            }
        }
        Image::Rgb16(d) => {
            for (&[pr, pg, pb], (r, (g, b))) in d.as_chunks::<3>().0.iter().zip(outs) {
                *r = srgb_to_linear(f32::from(pr) * INV_65535);
                *g = srgb_to_linear(f32::from(pg) * INV_65535);
                *b = srgb_to_linear(f32::from(pb) * INV_65535);
            }
        }
    }
}

// ---- Linear sRGB to XYB (lib/jxl/enc_xyb.cc, lib/jxl/cms/opsin_params.h) ----

const M02: f32 = 0.078;
const M00: f32 = 0.30;
const M01: f32 = 1.0 - M02 - M00;
const M12: f32 = 0.078;
const M10: f32 = 0.23;
const M11: f32 = 1.0 - M12 - M10;
const M20: f32 = 0.24342268924547819;
const M21: f32 = 0.20476744424496821;
const M22: f32 = 1.0 - M20 - M21;
const BIAS: f32 = 0.0037930732552754493;

/// `CubeRootAndAdd` (lib/jxl/base/fast_math-inl.h): a bit-trick estimate, three Newton steps
/// and a final one, for `x >= 0`.
#[inline(always)]
fn cube_root_and_add(x: f32, add: f32) -> f32 {
    const K1_3: f32 = 1.0 / 3.0;
    const K4_3: f32 = 4.0 / 3.0;
    let xa_3 = K1_3 * x;
    let m1 = x.to_bits() as i32;
    let m2 = if m1 == 0 {
        0
    } else {
        0x5480_0000_i32.wrapping_sub((m1 >> 23).wrapping_mul(0x002A_AAAA))
    };
    let mut r = f32::from_bits(m2 as u32);
    for _ in 0..3 {
        let r2 = r * r;
        r = (-xa_3).mul_add(r2 * r2, K4_3 * r);
    }
    let r2 = r * r;
    r = K1_3.mul_add((-x).mul_add(r2 * r2, r), r);
    let r2 = r * r;
    r2.mul_add(x, add)
}

/// `LinearRGBToXYB` then `MakePositiveXYB` (tools/ssimulacra2.cc) of one pixel: `[X', Y', B']`.
#[inline(always)]
fn xyb_pixel(r: f32, g: f32, b: f32, neg_cbrt_bias: f32) -> [f32; 3] {
    let mut m0 = M00.mul_add(r, M01.mul_add(g, M02.mul_add(b, BIAS)));
    let mut m1 = M10.mul_add(r, M11.mul_add(g, M12.mul_add(b, BIAS)));
    let mut m2 = M20.mul_add(r, M21.mul_add(g, M22.mul_add(b, BIAS)));
    for m in [&mut m0, &mut m1, &mut m2] {
        if *m < 0.0 {
            *m = 0.0;
        }
        *m = cube_root_and_add(*m, neg_cbrt_bias);
    }
    let x = 0.5 * (m0 - m1);
    let y = 0.5 * (m0 + m1);
    [x * 14.0 + 0.42, y + 0.01, (m2 - y) + 0.55]
}

#[inline(always)]
fn to_xyb(lin: &[f32], xyb: &mut [f32], p0: usize, p: usize, neg_cbrt_bias: f32) {
    let mut src = lin.chunks_exact(p0);
    let mut dst = xyb.chunks_exact_mut(p0);
    let (Some(r), Some(g), Some(b), Some(xo), Some(yo), Some(bo)) = (
        src.next(),
        src.next(),
        src.next(),
        dst.next(),
        dst.next(),
        dst.next(),
    ) else {
        return;
    };
    let ins = r.iter().zip(g.iter().zip(b));
    let outs = xo.iter_mut().zip(yo.iter_mut().zip(bo.iter_mut()));
    for ((&r, (&g, &b)), (xo, (yo, bo))) in ins.zip(outs).take(p) {
        [*xo, *yo, *bo] = xyb_pixel(r, g, b, neg_cbrt_bias);
    }
}

// ---- Downsampling (tools/ssimulacra2.cc Downsample, 2x2) ----

/// Halves a `w` x `h` plane in place (output packed at width `ceil(w/2)`): the mean of each 2x2
/// block in libjxl's order, the last column and row repeated for odd sizes. In place is safe:
/// output index `oy*ow+ox` never passes an input index still to be read.
#[inline(always)]
fn downsample(plane: &mut [f32], w: usize, h: usize) {
    let (ow, oh) = (w.div_ceil(2), h.div_ceil(2));
    for oy in 0..oh {
        for ox in 0..ow {
            let mut sum = 0.0f32;
            for iy in 0..2 {
                for ix in 0..2 {
                    let x = (ox * 2 + ix).min(w - 1);
                    let y = (oy * 2 + iy).min(h - 1);
                    sum += plane.get(y * w + x).copied().unwrap_or(0.0);
                }
            }
            if let Some(o) = plane.get_mut(oy * ow + ox) {
                *o = sum * 0.25;
            }
        }
    }
}

// ---- Recursive Gaussian, sigma 1.5 (tools/gauss_blur.cc) ----

/// One of the three filters (k = 1, 3, 5) of `RecursiveGaussian`, as f32.
#[derive(Debug, Clone, Copy)]
struct Filter {
    n2: f32,
    d1: f32,
    mul_in: [f32; 4],
    mul_prev: [f32; 4],
    mul_prev2: [f32; 4],
    /// `ShiftLeftLanes<s>(mul_in)` for s = 1, 2, 3.
    shifted: [[f32; 4]; 3],
}

#[derive(Debug, Clone, Copy)]
struct Blur {
    f: [Filter; 3],
}

/// `Inv3x3Matrix` (lib/jxl/base/matrix_ops.h): adjugate over determinant, in f64.
fn inv3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let t = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ];
    let det = m[0][0] * t[0][0] + m[0][1] * t[1][0] + m[0][2] * t[2][0];
    let idet = 1.0 / det;
    t.map(|row| row.map(|v| v * idet))
}

/// `CreateRecursiveGaussian` (Charalampidis 2016): f64 maths, then the f32 tables.
fn recursive_gaussian(sigma: f64) -> Blur {
    let radius = f64::from(((3.2795 * sigma + 0.2546) as f32).round());
    let pi_div_2r = std::f64::consts::PI / (2.0 * radius);
    let omega = [pi_div_2r, 3.0 * pi_div_2r, 5.0 * pi_div_2r];
    let p_1 = 1.0 / (0.5 * omega[0]).tan();
    let p_3 = -1.0 / (0.5 * omega[1]).tan();
    let p_5 = 1.0 / (0.5 * omega[2]).tan();
    let r_1 = p_1 * p_1 / omega[0].sin();
    let r_3 = -p_3 * p_3 / omega[1].sin();
    let r_5 = p_5 * p_5 / omega[2].sin();
    let neg_half_sigma2 = -0.5 * sigma * sigma;
    let recip_radius = 1.0 / radius;
    let rho = omega.map(|w| (neg_half_sigma2 * w * w).exp() * recip_radius);
    let d_13 = p_1 * r_3 - r_1 * p_3;
    let d_35 = p_3 * r_5 - r_3 * p_5;
    let d_51 = p_5 * r_1 - r_5 * p_1;
    let recip_d13 = 1.0 / d_13;
    let zeta_15 = d_35 * recip_d13;
    let zeta_35 = d_51 * recip_d13;
    let a = inv3x3([[p_1, p_3, p_5], [r_1, r_3, r_5], [zeta_15, zeta_35, 1.0]]);
    let gamma = [
        1.0,
        radius * radius - sigma * sigma,
        zeta_15 * rho[0] + zeta_35 * rho[1] + rho[2],
    ];
    // Mul3x3Vector: e = 0; e += a[y][x] * b[x].
    let beta = a.map(|row| {
        let mut e = 0.0f64;
        for (&m, &g) in row.iter().zip(&gamma) {
            e += m * g;
        }
        e
    });
    let f = std::array::from_fn(|i| {
        let n2 = -beta[i] * (omega[i] * (radius + 1.0)).cos();
        let d1 = -2.0 * omega[i].cos();
        let d_2 = d1 * d1;
        let mul_in = [
            n2 as f32,
            (-d1 * n2) as f32,
            (d_2 * n2 - n2) as f32,
            (-d_2 * d1 * n2 + 2.0 * d1 * n2) as f32,
        ];
        Filter {
            n2: n2 as f32,
            d1: d1 as f32,
            mul_in,
            mul_prev: [
                -d1 as f32,
                (d_2 - 1.0) as f32,
                (-d_2 * d1 + 2.0 * d1) as f32,
                (d_2 * d_2 - 3.0 * d_2 + 1.0) as f32,
            ],
            mul_prev2: [
                -1.0,
                d1 as f32,
                (-d_2 + 1.0) as f32,
                (d_2 * d1 - 2.0 * d1) as f32,
            ],
            shifted: std::array::from_fn(|s| {
                std::array::from_fn(|j| if j > s { mul_in[j - s - 1] } else { 0.0 })
            }),
        }
    });
    Blur { f }
}

/// One output of one filter in the scalar loops of `FastGaussian1D` (lane 0). `s` is
/// `[prev, prev2]`.
#[inline(always)]
fn step1(f: &Filter, sum: f32, s: &mut [f32; 2]) -> f32 {
    let mut v = sum * f.mul_in[0];
    v = f.mul_prev2[0].mul_add(s[1], v);
    v = f.mul_prev[0].mul_add(s[0], v);
    s[1] = s[0];
    s[0] = v;
    v
}

#[inline(always)]
fn scalar(b: &Blur, sum: f32, st: &mut [[f32; 2]; 3]) -> f32 {
    let [s1, s3, s5] = st;
    let [f1, f3, f5] = &b.f;
    let o1 = step1(f1, sum, s1);
    let o3 = step1(f3, sum, s3);
    let o5 = step1(f5, sum, s5);
    o1 + (o3 + o5)
}

/// Four outputs of one filter in the unrolled loop of `FastGaussian1D`: lane j sums
/// `in_i * mul_in[j-i]` (fused, i = 0 a plain product), then the `prev2` and `prev` terms.
#[inline(always)]
fn step4(f: &Filter, sum: [f32; 4], s: &mut [f32; 2]) -> [f32; 4] {
    let [in0, in1, in2, in3] = sum;
    let mut o = [0.0f32; 4];
    for (j, oj) in o.iter_mut().enumerate() {
        let mut v = in0 * f.mul_in[j];
        v = f.shifted[0][j].mul_add(in1, v);
        v = f.shifted[1][j].mul_add(in2, v);
        v = f.shifted[2][j].mul_add(in3, v);
        v = f.mul_prev2[j].mul_add(s[1], v);
        v = f.mul_prev[j].mul_add(s[0], v);
        *oj = v;
    }
    s[1] = o[2];
    s[0] = o[3];
    o
}

#[inline(always)]
fn put(out: &mut [f32], n: isize, v: f32) {
    if let Some(o) = usize::try_from(n).ok().and_then(|i| out.get_mut(i)) {
        *o = v;
    }
}

/// `FastGaussian1D` on one row (radius 5, zero padding): scalar for n in -4..min(8, W), blocks of
/// four while n < W - 7, then scalar to the end. The input pair of output n is
/// `in[n-6] + in[n+4]`.
#[inline(always)]
fn blur_row(b: &Blur, inp: &[f32], out: &mut [f32]) {
    let at = |i: isize| -> f32 {
        usize::try_from(i)
            .ok()
            .and_then(|i| inp.get(i))
            .copied()
            .unwrap_or(0.0)
    };
    let w = inp.len() as isize;
    let mut st = [[0.0f32; 2]; 3];
    let mut n: isize = -4;
    while n < w.min(8) {
        let v = scalar(b, at(n - 6) + at(n + 4), &mut st);
        put(out, n, v);
        n += 1;
    }
    while n < w - 7 {
        let sum: [f32; 4] = std::array::from_fn(|i| {
            let i = i as isize;
            at(n - 6 + i) + at(n + 4 + i)
        });
        let [s1, s3, s5] = &mut st;
        let [f1, f3, f5] = &b.f;
        let o1 = step4(f1, sum, s1);
        let o3 = step4(f3, sum, s3);
        let o5 = step4(f5, sum, s5);
        for (i, ((a, c), e)) in o1.iter().zip(&o3).zip(&o5).enumerate() {
            put(out, n + i as isize, a + (c + e));
        }
        n += 4;
    }
    while n < w {
        let v = scalar(b, at(n - 6) + at(n + 4), &mut st);
        put(out, n, v);
        n += 1;
    }
}

/// One output of one filter in `VerticalBlock`: `MulAdd(n2, sum, NegMulSub(d1, y1, y2))`.
#[inline(always)]
fn vrec(f: &Filter, sum: f32, y1: &mut f32, y2: &mut f32) -> f32 {
    let y = f.n2.mul_add(sum, (-f.d1).mul_add(*y1, -*y2));
    *y2 = *y1;
    *y1 = y;
    y
}

#[inline(always)]
fn vstep(b: &Blur, s: &mut [f32; 6], sum: f32) -> f32 {
    let [f1, f3, f5] = &b.f;
    let [a1, a2, c1, c2, e1, e2] = s;
    let y1 = vrec(f1, sum, a1, a2);
    let y3 = vrec(f3, sum, c1, c2);
    let y5 = vrec(f5, sum, e1, e2);
    y1 + (y3 + y5)
}

/// `FastGaussianVertical`, row by row with per-column state (the columns are independent, so
/// libjxl's column strips give the same values). Rows above the image add nothing; a missing
/// row below adds 0.0 to the row above.
#[inline(always)]
fn blur_cols(b: &Blur, inp: &[f32], out: &mut [f32], w: usize, columns: &mut [[f32; 6]]) {
    let h = inp.len() / w;
    let row = |y: isize| {
        usize::try_from(y)
            .ok()
            .filter(|&y| y < h)
            .and_then(|y| inp.get(y * w..(y + 1) * w))
    };
    columns.fill([0.0; 6]);
    for n in -4..h as isize {
        let (top, bottom) = (row(n - 6), row(n + 4));
        let mut dst = usize::try_from(n)
            .ok()
            .and_then(|y| out.get_mut(y * w..(y + 1) * w));
        for (x, s) in columns.iter_mut().take(w).enumerate() {
            let below = bottom.map_or(0.0, |u| u[x]);
            let sum = match top {
                Some(t) => t[x] + below,
                None => below,
            };
            let v = vstep(b, s, sum);
            if let Some(o) = dst.as_deref_mut().and_then(|d| d.get_mut(x)) {
                *o = v;
            }
        }
    }
}

/// `FastGaussian` of a `w`-wide plane in place: rows into `temp`, then columns back.
#[inline(always)]
fn blur_plane(b: &Blur, buf: &mut [f32], temp: &mut [f32], w: usize, columns: &mut [[f32; 6]]) {
    for (src, dst) in buf.chunks(w).zip(temp.chunks_mut(w)) {
        blur_row(b, src, dst);
    }
    blur_cols(b, temp, buf, w, columns);
}

// ---- Maps, norms and score (tools/ssimulacra2.cc) ----

const C2: f32 = 0.0009;

#[derive(Debug, Clone, Copy, Default)]
struct Norms {
    /// Per plane c: `[2c]` the 1-norm and `[2c+1]` the 4-norm of the SSIM map.
    ssim: [f64; 6],
    /// Per plane c: artifact 1-norm, 4-norm, detail-lost 1-norm, 4-norm at `[4c..4c+4]`.
    edge: [f64; 12],
}

#[inline(always)]
fn quartic(mut x: f64) -> f64 {
    x *= x;
    x *= x;
    x
}

/// `SSIMMap` and `EdgeDiffMap` of one plane, in one pass (separate accumulators, row-major).
#[inline(always)]
fn plane_norms(
    x1: &[f32],
    x2: &[f32],
    mu1: &[f32],
    mu2: &[f32],
    s11: &[f32],
    s22: &[f32],
    s12: &[f32],
) -> ([f64; 2], [f64; 4]) {
    let mut s = [0.0f64; 2];
    let mut e = [0.0f64; 4];
    let sigmas = s11.iter().zip(s22).zip(s12);
    for (((&a, &b), (&m1, &m2)), ((&v11, &v22), &v12)) in
        x1.iter().zip(x2).zip(mu1.iter().zip(mu2)).zip(sigmas)
    {
        let mu11 = m1 * m1;
        let mu22 = m2 * m2;
        let mu12 = m1 * m2;
        let num_m = (1.0f64 - f64::from((m1 - m2) * (m1 - m2))) as f32;
        let num_s = 2.0f32 * (v12 - mu12) + C2;
        let denom_s = (v11 - mu11) + (v22 - mu22) + C2;
        // std::max(d, 0.0) keeps a NaN; so do these ifs.
        let mut d = 1.0f64 - f64::from(num_m * num_s / denom_s);
        if d < 0.0 {
            d = 0.0;
        }
        s[0] += d;
        s[1] += quartic(d);
        let d1 = (1.0f64 + f64::from((b - m2).abs())) / (1.0 + f64::from((a - m1).abs())) - 1.0;
        let mut artifact = d1;
        if artifact < 0.0 {
            artifact = 0.0;
        }
        e[0] += artifact;
        e[1] += quartic(artifact);
        let mut detail_lost = -d1;
        if detail_lost < 0.0 {
            detail_lost = 0.0;
        }
        e[2] += detail_lost;
        e[3] += quartic(detail_lost);
    }
    let one_per_pixels = 1.0 / x1.len() as f64;
    (
        [one_per_pixels * s[0], (one_per_pixels * s[1]).sqrt().sqrt()],
        [
            one_per_pixels * e[0],
            (one_per_pixels * e[1]).sqrt().sqrt(),
            one_per_pixels * e[2],
            (one_per_pixels * e[3]).sqrt().sqrt(),
        ],
    )
}

/// The 108 weights of `Msssim::Score`, in its order: per channel (X, Y, B), per scale, per
/// norm (1, 4): ssim, ringing (artifact), blur (detail lost).
#[rustfmt::skip]
const WEIGHTS: [f64; 108] = [
    0.0, 0.0007376606707406586, 0.0,
    0.0, 0.0007793481682867309, 0.0,
    0.0, 0.0004371155730107379, 0.0,
    1.1041726426657346, 0.00066284834129271, 0.00015231632783718752,
    0.0, 0.0016406437456599754, 0.0,
    1.8422455520539298, 11.441172603757666, 0.0,
    0.0007989109436015163, 0.000176816438078653, 0.0,
    1.8787594979546387, 10.94906990605142, 0.0,
    0.0007289346991508072, 0.9677937080626833, 0.0,
    0.00014003424285435884, 0.9981766977854967, 0.00031949755934435053,
    0.0004550992113792063, 0.0, 0.0,
    0.0013648766163243398, 0.0, 0.0,
    0.0, 0.0, 0.0,
    7.466890328078848, 0.0, 17.445833984131262,
    0.0006235601634041466, 0.0, 0.0,
    6.683678146179332, 0.00037724407979611296, 1.027889937768264,
    225.20515300849274, 0.0, 0.0,
    19.213238186143016, 0.0011401524586618361, 0.001237755635509985,
    176.39317598450694, 0.0, 0.0,
    24.43300999870476, 0.28520802612117757, 0.0004485436923833408,
    0.0, 0.0, 0.0,
    34.77906344483772, 44.835625328877896, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0008680556573291698, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0005313191874358747, 0.0,
    0.00016533814161379112, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0004179171803251336, 0.0017290828234722833, 0.0,
    0.0020827005846636437, 0.0, 0.0,
    8.826982764996862, 23.19243343998926, 0.0,
    95.1080498811086, 0.9863978034400682, 0.9834382792465353,
    0.0012286405048278493, 171.2667255897307, 0.9807858872435379,
    0.0, 0.0, 0.0,
    0.0005130064588990679, 0.0, 0.00010854057858411537,
];

/// `Msssim::Score`. The weight index runs over the computed scales only, so below 6 scales the
/// weights shift, as in libjxl.
fn final_score(scales: &[Norms]) -> f64 {
    let mut weight = WEIGHTS.iter().copied();
    let mut ssim = 0.0f64;
    for c in 0..3 {
        for s in scales {
            for n in 0..2 {
                ssim += weight.next().unwrap_or(0.0) * s.ssim[c * 2 + n].abs();
                ssim += weight.next().unwrap_or(0.0) * s.edge[c * 4 + n].abs();
                ssim += weight.next().unwrap_or(0.0) * s.edge[c * 4 + n + 2].abs();
            }
        }
    }
    ssim *= 0.9562382616834844;
    ssim = 2.326765642916932 * ssim - 0.020884521182843837 * ssim * ssim
        + 6.248496625763138e-05 * ssim * ssim * ssim;
    if ssim > 0.0 {
        100.0 - 10.0 * ssim.powf(0.6276336467831387)
    } else {
        100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOMY: Limits = Limits::new(usize::MAX);

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// A deterministic pseudo-random RGB8 image.
    fn noise8(w: usize, h: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..w * h * 3)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn identical_images_score_exactly_100() {
        let no = AtomicBool::new(false);
        for (w, h) in [(8, 8), (33, 17), (64, 40), (17, 70)] {
            let img = noise8(w, h, 7);
            let mut s = Ssimulacra2::new(w, h, &ROOMY).unwrap();
            assert_eq!(
                s.score(Image::Rgb8(&img), Image::Rgb8(&img), &no),
                Ok(100.0)
            );
            let img16: Vec<u16> = img.iter().map(|&v| u16::from(v) * 256 + 7).collect();
            assert_eq!(
                s.score(Image::Rgb16(&img16), Image::Rgb16(&img16), &no),
                Ok(100.0)
            );
        }
    }

    #[test]
    fn a_distortion_scores_below_100_and_the_scorer_is_reusable() {
        let no = AtomicBool::new(false);
        let (w, h) = (48, 32);
        let a = noise8(w, h, 1);
        let b: Vec<u8> = a.iter().map(|&v| v / 2 + 64).collect();
        let mut s = Ssimulacra2::new(w, h, &ROOMY).unwrap();
        let first = s.score(Image::Rgb8(&a), Image::Rgb8(&b), &no).unwrap();
        assert!(first < 100.0 && first.is_finite());
        assert_eq!(s.score(Image::Rgb8(&a), Image::Rgb8(&a), &no), Ok(100.0));
        assert_eq!(s.score(Image::Rgb8(&a), Image::Rgb8(&b), &no), Ok(first));
        // 8-bit v and 16-bit v * 257 are the same sample value.
        let a16: Vec<u16> = a.iter().map(|&v| u16::from(v) * 257).collect();
        let b16: Vec<u16> = b.iter().map(|&v| u16::from(v) * 257).collect();
        let wide = s
            .score(Image::Rgb16(&a16), Image::Rgb16(&b16), &no)
            .unwrap();
        assert!(close(wide, first, 1e-3));
    }

    #[test]
    fn below_8x8_is_too_small() {
        assert_eq!(Ssimulacra2::new(7, 8, &ROOMY).err(), Some(Error::TooSmall));
        assert_eq!(Ssimulacra2::new(8, 7, &ROOMY).err(), Some(Error::TooSmall));
        assert!(Ssimulacra2::new(8, 8, &ROOMY).is_ok());
    }

    #[test]
    fn wrong_sample_count_is_a_size_mismatch() {
        let no = AtomicBool::new(false);
        let mut s = Ssimulacra2::new(8, 8, &ROOMY).unwrap();
        let ok = vec![0u8; 8 * 8 * 3];
        let short = vec![0u8; 8 * 8 * 3 - 1];
        let err = Err(Error::SizeMismatch);
        assert_eq!(s.score(Image::Rgb8(&ok), Image::Rgb8(&short), &no), err);
        assert_eq!(s.score(Image::Rgb8(&short), Image::Rgb8(&ok), &no), err);
    }

    #[test]
    fn limits_are_checked_before_allocating() {
        let bytes = alloc_bytes(64, 48).unwrap();
        assert_eq!(bytes, 72 * 64 * 48 + 24 * 64);
        let tight = Limits::new(bytes);
        assert!(Ssimulacra2::new(64, 48, &tight).is_ok());
        let under = Limits::new(bytes - 1);
        assert_eq!(
            Ssimulacra2::new(64, 48, &under).err(),
            Some(Error::LimitExceeded)
        );
        assert_eq!(
            Ssimulacra2::new(usize::MAX, 8, &ROOMY).err(),
            Some(Error::LimitExceeded)
        );
        // 1080p fits 160 MiB (the gate's part is 200).
        assert!(alloc_bytes(1920, 1080).unwrap() <= 160 << 20);
    }

    #[test]
    fn cancel_stops_the_score() {
        let yes = AtomicBool::new(true);
        let img = noise8(16, 16, 3);
        let mut s = Ssimulacra2::new(16, 16, &ROOMY).unwrap();
        assert_eq!(
            s.score(Image::Rgb8(&img), Image::Rgb8(&img), &yes),
            Err(Error::Cancelled)
        );
    }

    #[test]
    fn blur_coefficients_match_the_libjxl_formula() {
        // Values of the CreateRecursiveGaussian formula for sigma 1.5, evaluated in double
        // precision outside this crate.
        let n2 = [0.05529523573, -0.05883668703, 0.01295581911];
        let d1 = [-1.902113033, -1.175570505, -1.224646799e-16];
        let mul_prev = [
            [1.90211303, 2.61803399, 3.07768354, 3.23606798],
            [1.17557051, 0.381966012, -0.726542527, -1.23606798],
            [1.2246468e-16, -1.0, -2.4492936e-16, 1.0],
        ];
        let mul_prev2 = [
            [-1.0, -1.90211303, -2.61803399, -3.07768354],
            [-1.0, -1.17557051, -0.381966012, 0.726542527],
            [-1.0, -1.2246468e-16, 1.0, 2.4492936e-16],
        ];
        let mul_in = [
            [0.0552952357, 0.105177789, 0.144764807, 0.170181237],
            [-0.058836687, -0.0691666739, -0.0224736147, 0.0427473553],
            [0.0129558191, 1.58663024e-18, -0.0129558191, -3.17326048e-18],
        ];
        let b = recursive_gaussian(1.5);
        for (k, f) in b.f.iter().enumerate() {
            assert!(close(f64::from(f.n2), n2[k], 1e-7), "n2 {k}");
            assert!(close(f64::from(f.d1), d1[k], 1e-6), "d1 {k}");
            for j in 0..4 {
                assert!(close(f64::from(f.mul_prev[j]), mul_prev[k][j], 1e-6));
                assert!(close(f64::from(f.mul_prev2[j]), mul_prev2[k][j], 1e-6));
                assert!(close(f64::from(f.mul_in[j]), mul_in[k][j], 1e-7));
                for s in 0..3 {
                    let want = if j > s { f.mul_in[j - s - 1] } else { 0.0 };
                    assert_eq!(f.shifted[s][j].to_bits(), want.to_bits());
                }
            }
        }
        // d1 of k = 5 is -2 cos(pi/2): tiny but not zero, as in libjxl.
        assert!(b.f[2].d1 != 0.0 && f64::from(b.f[2].d1).abs() < 1e-15);
    }

    #[test]
    fn blur_impulse_response_is_the_gaussian() {
        // Double-precision recursion of the same filter: the kernel around an impulse.
        let kernel = [0.26462111, 0.21292859, 0.10933537, 0.03601111, 0.00941437];
        let b = recursive_gaussian(1.5);
        // Row: x = 20 is in the four-wide blocks of a 41-wide row.
        let mut row = vec![0.0f32; 41];
        row[20] = 1.0;
        let mut out = vec![0.0f32; 41];
        blur_row(&b, &row, &mut out);
        for (t, &k) in kernel.iter().enumerate() {
            assert!(close(f64::from(out[20 + t]), k, 2e-6), "+{t}");
            assert!(close(f64::from(out[20 - t]), k, 2e-6), "-{t}");
        }
        let total: f64 = out.iter().map(|&v| f64::from(v)).sum();
        assert!(close(total, 1.0, 1e-5));
        // Plane: the product kernel, through both passes.
        let w = 41;
        let mut plane = vec![0.0f32; w * w];
        plane[20 * w + 20] = 1.0;
        let mut temp = vec![0.0f32; w * w];
        let mut columns = vec![[0.0f32; 6]; w];
        blur_plane(&b, &mut plane, &mut temp, w, &mut columns);
        for (t, &k) in kernel.iter().enumerate() {
            let v = f64::from(plane[(20 + t) * w + 20]);
            assert!(close(v, k * kernel[0], 2e-6), "column +{t}");
        }
        let total: f64 = plane.iter().map(|&v| f64::from(v)).sum();
        assert!(close(total, 1.0, 1e-5));
    }

    #[test]
    fn srgb_to_linear_matches_the_transfer_function() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        // (v/255 + 0.055) / 1.055)^2.4 above the threshold, v/255/12.92 below.
        for (v, want) in [
            (128u8, 0.21586050),
            (255, 1.0),
            (10, 0.00303527),
            (5, 0.00151770),
        ] {
            let got = srgb_to_linear(f32::from(v) * INV_255);
            assert!(close(f64::from(got), want, 2e-6), "{v}: {got}");
        }
    }

    #[test]
    fn xyb_of_a_few_pixels() {
        // Hand computation in double: exact sRGB curve, opsin matrix, true cube roots.
        let cases = [
            ([0u8, 0, 0], [0.42, 0.01, 0.55]),
            ([255, 255, 255], [0.42, 0.8553086, 0.55]),
            ([255, 0, 0], [0.8134012, 0.4981882, 0.5334708]),
            ([0, 255, 0], [0.2045944, 0.7247814, 0.2722954]),
            ([0, 0, 255], [0.42, 0.2881282, 0.9380117]),
            ([10, 128, 200], [0.3153304, 0.4303164, 0.6899803]),
        ];
        let s = Ssimulacra2::new(8, 8, &ROOMY).unwrap();
        for ([r, g, b], want) in cases {
            let lin = |v: u8| s.srgb8[usize::from(v)];
            let got = xyb_pixel(lin(r), lin(g), lin(b), s.neg_cbrt_bias);
            for (gv, wv) in got.iter().zip(want) {
                assert!(close(f64::from(*gv), wv, 2e-5), "{r},{g},{b}: {got:?}");
            }
        }
    }

    #[test]
    fn downsample_in_place_averages_2x2_and_repeats_the_edge() {
        // 3x3 plane -> 2x2: the odd column and row are repeated.
        let mut p = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        downsample(&mut p, 3, 3);
        assert_eq!(&p[..4], &[3.0, 4.5, 7.5, 9.0]);
    }

    /// A deterministic `w` x `h` pair of kind `k`: a reference with gradients, flat areas and
    /// noise, and a distorted copy (0 quantised, 1 shifted a pixel, 2 darkened, 3 noisier).
    fn pair(w: usize, h: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
        let noise = noise8(w, h, 5 + k as u32);
        let mut a = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let i = (y * w + x) * 3 + c;
                    let flat = (x * 4 / w + y * 4 / h).is_multiple_of(2);
                    let ramp = (x * 255 / w + y * 128 / h + c * 40) % 256;
                    let n = usize::from(noise[i] >> 4);
                    a[i] = if flat {
                        (60 + 50 * c) as u8
                    } else {
                        ((ramp + n) % 256) as u8
                    };
                }
            }
        }
        let b = match k {
            0 => a.iter().map(|&v| v & 0xF0).collect(),
            1 => [&a[3..], &a[..3]].concat(),
            2 => a.iter().map(|&v| v - v / 4).collect(),
            _ => a.iter().zip(&noise).map(|(&v, &n)| v ^ (n & 7)).collect(),
        };
        (a, b)
    }

    /// The four pairs of `pair` at `size`.
    fn pairs(size: (usize, usize)) -> Vec<(Vec<u8>, Vec<u8>)> {
        (0..4).map(|k| pair(size.0, size.1, k)).collect()
    }

    /// FNV-1a of the bits of each score, in order.
    fn score_hash(scores: &[f64]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for s in scores {
            for byte in s.to_bits().to_le_bytes() {
                h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    /// 8-bit samples as 16-bit ones of the same value.
    fn wide(v: &[u8]) -> Vec<u16> {
        v.iter().map(|&x| u16::from(x) * 257).collect()
    }

    /// The scores of `pairs` at `size` with `threads`: each pair as 8-bit samples, then as
    /// 16-bit samples (`v * 257`, the same values; the reference path scores 16-bit images).
    fn scores(size: (usize, usize), pairs: &[(Vec<u8>, Vec<u8>)], threads: usize) -> Vec<f64> {
        let no = AtomicBool::new(false);
        let limits = Limits {
            max_threads: threads,
            ..ROOMY
        };
        let mut s = Ssimulacra2::new(size.0, size.1, &limits).unwrap();
        let mut out = Vec::new();
        for (a, b) in pairs {
            out.push(s.score(Image::Rgb8(a), Image::Rgb8(b), &no).unwrap());
            let (a, b) = (wide(a), wide(b));
            out.push(s.score(Image::Rgb16(&a), Image::Rgb16(&b), &no).unwrap());
        }
        out
    }

    /// Small sizes, odd and narrow ones included, so the hash runs in a debug build.
    const HASH_SIZES: [(usize, usize); 7] = [
        (8, 8),
        (33, 17),
        (17, 70),
        (70, 9),
        (64, 40),
        (97, 61),
        (321, 181),
    ];

    /// The thread counts every hash is checked with.
    const THREADS: [usize; 5] = [1, 2, 3, 4, 7];

    /// The scores of the pairs at every size of `HASH_SIZES`, hashed: a speed change must not
    /// move one bit of one score, on any architecture, kernel or thread count.
    #[test]
    fn scores_are_pinned() {
        for threads in THREADS {
            let mut all = Vec::new();
            for size in HASH_SIZES {
                all.extend(scores(size, &pairs(size), threads));
            }
            let hash = score_hash(&all);
            assert_eq!(hash, PINNED, "threads {threads}: score hash {hash:016x}");
        }
    }

    /// The hash of `scores_are_pinned`, from the plain code before any speed change (the same
    /// on x86_64 and arm64).
    const PINNED: u64 = 0x2c8b_89b5_183f_e451;

    /// The time of one score at 640x360 and 1920x1080 (8 and 16-bit pairs) with each thread
    /// count, in release (the log gives ms per score), and the hash of those scores, pinned
    /// from the plain code before any speed change (the same on x86_64 and arm64).
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_ssimulacra2_cost() {
        let sizes = [
            ((640, 360), 0xb97c_e2f2_497a_173a),
            ((1920, 1080), 0xdf5f_3907_0233_4a25),
        ];
        for (size, want) in sizes {
            let pairs = pairs(size);
            for threads in THREADS {
                let start = std::time::Instant::now();
                let got = scores(size, &pairs, threads);
                let ms = start.elapsed().as_secs_f64() * 1000.0 / got.len() as f64;
                let hash = score_hash(&got);
                println!(
                    "ssimulacra2 {}x{}, {threads} thread(s): {ms:.1} ms per score, score hash \
                     {hash:016x}",
                    size.0, size.1
                );
                assert_eq!(hash, want, "{size:?}, {threads} thread(s)");
            }
        }
    }

    /// The FMA kernel runs when the CPU has FMA and gives the plain code's scores, bit for bit;
    /// `VIDGATE_SIMD=scalar` turns it off.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fma_kernel_matches_scalar() {
        let scalar = std::env::var("VIDGATE_SIMD").is_ok_and(|v| v == "scalar");
        assert_eq!(x86::available(), !scalar && is_x86_feature_detected!("fma"));
        let no = AtomicBool::new(false);
        for size in [(33, 17), (97, 61)] {
            let mut s = Ssimulacra2::new(size.0, size.1, &ROOMY).unwrap();
            for (a, b) in pairs(size) {
                let (wa, wb) = (wide(&a), wide(&b));
                for (x, y) in [
                    (Image::Rgb8(&a), Image::Rgb8(&b)),
                    (Image::Rgb16(&wa), Image::Rgb16(&wb)),
                ] {
                    let plain = s.score_body(x, y, &no).map(f64::to_bits);
                    if let Some(fast) = x86::score(&mut s, x, y, &no) {
                        assert_eq!(fast.map(f64::to_bits), plain, "{size:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn eight_by_eight_runs_two_scales() {
        // 8x8: scale 0 and a 4x4 scale 1; the weights shift (only 2 * 3 * 3 * 2 are used).
        let no = AtomicBool::new(false);
        let a = noise8(8, 8, 11);
        let b = noise8(8, 8, 12);
        let mut s = Ssimulacra2::new(8, 8, &ROOMY).unwrap();
        let v = s.score(Image::Rgb8(&a), Image::Rgb8(&b), &no).unwrap();
        assert!(v < 100.0);
    }
}
