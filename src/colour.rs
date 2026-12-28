//! The conversion of a 4:2:0 frame to the SSIMULACRA2 input (`docs/reference.md`, Conversion to
//! the SSIMULACRA2 input): chroma replicated 2x2, Y'CbCr to R'G'B' with the VUI matrix and range,
//! each channel clamped to `[0, 1]`, to linear light by the VUI transfer, and to 16-bit sRGB
//! codes, interleaved as [`crate::Image::Rgb16`] reads them.
//!
//! Every power and exponent goes through [`pow`] and [`exp`], ports of FreeBSD msun's `e_pow.c`
//! and `e_exp.c` (fdlibm; Copyright (C) 2004 by Sun Microsystems, Inc.; see NOTICE), which use
//! only `+ - * /` on `f64` and so give the same bits on every target.
//!
//! Speed: a 1080p pair is 12 million channel values, so each function of one variable goes
//! through a table of [`NODES`] + 1 `f32` nodes made once with the exact port, read with linear
//! interpolation. The direct formulas stay ([`first`], [`last`], `hlg_direct`); a test holds
//! the tables to them. Computed with the node spacing and `f64` arithmetic (an `f32` table
//! and position add at most 0.02), the largest distance between the interpolated and the direct
//! value, in 16-bit codes: BT.1886 0.004, sRGB 0.002, PQ 0.001; HLG, the inverse OETF 0.0001 and
//! the final OETF 0.031, 0.034 for the whole chain. All stay far below the 1 code that the
//! contract allows. The reasons by transfer:
//!
//! - BT.1886 then sRGB OETF: above `E' = 0.0905` the chain is `1.055 E' - 0.055`, a line; below it
//!   is `12.92 E'^2.4`, with a second derivative of at most 16.6. Interpolation error is at most
//!   `h^2 / 8` times that, `h = 2^-16`.
//! - PQ: the function is smooth (zero up to `E' = 7.3e-7`, then a power of 6.27), but it reaches
//!   1000 cd/m2 at `E' = 0.7518` and is constant above. That corner would cost up to a code inside
//!   one interval, so the table spans `[0, 0.7518]` and the corner is its last node.
//! - HLG: the inverse OETF is smooth, with a second derivative of at most 31 (and the same slope on
//!   both sides of `E' = 0.5`). The final sRGB OETF has a second derivative of at most 2.4e3 above
//!   its knee at 0.0031308 and none below. The OOTF factor `Ys^0.2` is not smooth near 0, so it is
//!   computed for each pixel and no table: [`fifth_roots`] gives the bits of the port's
//!   `pow(Ys, 0.2)` in vector code.
//!
//! A row is converted in blocks of [`BLOCK`] pixels in fixed arrays: the samples, the matrix, the
//! table positions and `Ys^0.2` compile to vector code (AVX2 on x86_64 through the trampoline of
//! `ssimulacra2::simd`, unless `VIDGATE_SIMD=scalar`; NEON on aarch64), and the table reads stay
//! one at a time. The rows of a frame are split over the threads of the converter's limits. The
//! codes are those of the formula taken one pixel at a time.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::hash::Samples;
use crate::reference::Frame;
use crate::ssimulacra2::simd::Simd;
use crate::ssimulacra2::{Job, MAX_THREADS, parallel};
use crate::{Error, Feature, Limits};

const COLOUR: Error = Error::Unsupported(Feature::Colour);
const CHROMA: Error = Error::Unsupported(Feature::ChromaOrDepth);

// ---- fdlibm (FreeBSD msun e_pow.c, e_exp.c) ----

const L1: f64 = f64::from_bits(0x3FE3_3333_3333_3303);
const L2: f64 = f64::from_bits(0x3FDB_6DB6_DB6F_ABFF);
const L3: f64 = f64::from_bits(0x3FD5_5555_518F_264D);
const L4: f64 = f64::from_bits(0x3FD1_7460_A91D_4101);
const L5: f64 = f64::from_bits(0x3FCD_864A_93C9_DB65);
const L6: f64 = f64::from_bits(0x3FCA_7E28_4A45_4EEF);
const P1: f64 = f64::from_bits(0x3FC5_5555_5555_553E);
const P2: f64 = f64::from_bits(0xBF66_C16C_16BE_BD93);
const P3: f64 = f64::from_bits(0x3F11_566A_AF25_DE2C);
const P4: f64 = f64::from_bits(0xBEBB_BD41_C5D2_6BF1);
const P5: f64 = f64::from_bits(0x3E66_3769_72BE_A4D0);
const LG2: f64 = f64::from_bits(0x3FE6_2E42_FEFA_39EF);
const LG2_H: f64 = f64::from_bits(0x3FE6_2E43_0000_0000);
const LG2_L: f64 = f64::from_bits(0xBE20_5C61_0CA8_6C39);
/// 2/(3 ln 2), its first 24 bits, and the rest.
const CP: f64 = f64::from_bits(0x3FEE_C709_DC3A_03FD);
const CP_H: f64 = f64::from_bits(0x3FEE_C709_E000_0000);
const CP_L: f64 = f64::from_bits(0xBE3E_2FE0_145B_01F5);
/// log2(1.5), its first 24 bits (`dp_h[1]`), and the rest (`dp_l[1]`).
const DP_H: f64 = f64::from_bits(0x3FE2_B803_4000_0000);
const DP_L: f64 = f64::from_bits(0x3E4C_FDEB_43CF_D006);
const TWO53: f64 = f64::from_bits(0x4340_0000_0000_0000);

const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
const INVLN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE);

/// The high word of `x` as fdlibm's `GET_HIGH_WORD` reads it.
fn high(x: f64) -> i32 {
    (x.to_bits() >> 32) as u32 as i32
}

/// `x` with its low word cleared (`SET_LOW_WORD(x, 0)`).
fn clear_low(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0xFFFF_FFFF_0000_0000)
}

/// `x` with its high word set to `h` (`SET_HIGH_WORD`).
fn with_high(x: f64, h: i32) -> f64 {
    f64::from_bits((u64::from(h as u32) << 32) | (x.to_bits() & 0xFFFF_FFFF))
}

/// `x^y`, a port of FreeBSD msun's `pow` (`e_pow.c`), bit for bit for its domain: `x` finite and
/// not negative (0 and subnormal numbers included), `y` finite with `0 < y < 2^31` and not 0.5, 1
/// or 2 (the C code returns `sqrt(x)`, `x` and `x * x` for those), and `x^y` normal, between
/// `2^-1000` and `2^1000`. The checks for infinities, NaNs, negative `x`, huge `y`, overflow
/// and subnormal results are left out, as the conversion never reaches them; `x <= 0` gives 0.
fn pow(x: f64, y: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    let mut ax = x;
    let mut ix = high(x);
    let mut n = 0i32;
    if ix < 0x0010_0000 {
        // Subnormal x.
        ax *= TWO53;
        n -= 53;
        ix = high(ax);
    }
    n += (ix >> 20) - 0x3ff;
    let j = ix & 0x000f_ffff;
    // Normalise ix and pick the interval: |x| < sqrt(3/2), < sqrt(3), or above.
    ix = j | 0x3ff0_0000;
    let (bp, dp_h, dp_l, k18) = if j <= 0x3988e {
        (1.0, 0.0, 0.0, 0)
    } else if j < 0xbb67a {
        (1.5, DP_H, DP_L, 1 << 18)
    } else {
        n += 1;
        ix -= 0x0010_0000;
        (1.0, 0.0, 0.0, 0)
    };
    ax = with_high(ax, ix);

    // ss = s_h + s_l = (ax - bp) / (ax + bp)
    let u = ax - bp;
    let v = 1.0 / (ax + bp);
    let ss = u * v;
    let s_h = clear_low(ss);
    // t_h = ax + bp, high part.
    let h = ((ix >> 1) | 0x2000_0000) + 0x0008_0000 + k18;
    let t_h = f64::from_bits(u64::from(h as u32) << 32);
    let t_l = ax - (t_h - bp);
    let s_l = v * ((u - s_h * t_h) - s_h * t_l);
    // log(ax)
    let s2 = ss * ss;
    let mut r = s2 * s2 * (L1 + s2 * (L2 + s2 * (L3 + s2 * (L4 + s2 * (L5 + s2 * L6)))));
    r += s_l * (s_h + ss);
    let s2 = s_h * s_h;
    let t_h = clear_low(3.0 + s2 + r);
    let t_l = r - ((t_h - 3.0) - s2);
    // u + v = ss * (1 + ...)
    let u = s_h * t_h;
    let v = s_l * t_h + t_l * ss;
    // 2/(3 log 2) * (ss + ...)
    let p_h = clear_low(u + v);
    let p_l = v - (p_h - u);
    let z_h = CP_H * p_h;
    let z_l = CP_L * p_h + p_l * CP + dp_l;
    // log2(ax) = n + dp_h + z_h + z_l, as t1 + t2.
    let t = f64::from(n);
    let t1 = clear_low(((z_h + z_l) + dp_h) + t);
    let t2 = z_l - (((t1 - t) - dp_h) - z_h);

    // y * (t1 + t2), with y split in two.
    let y1 = clear_low(y);
    let p_l = (y - y1) * t1 + y * t2;
    let mut p_h = y1 * t1;
    let z = p_l + p_h;
    let j = high(z);

    // 2^(p_h + p_l)
    let i = j & 0x7fff_ffff;
    let mut k = (i >> 20) - 0x3ff;
    n = 0;
    if i > 0x3fe0_0000 {
        // |z| > 0.5: n = [z + 0.5]
        n = j + (0x0010_0000 >> (k + 1));
        k = ((n & 0x7fff_ffff) >> 20) - 0x3ff;
        let t = with_high(0.0, n & !(0x000f_ffff >> k));
        n = ((n & 0x000f_ffff) | 0x0010_0000) >> (20 - k);
        if j < 0 {
            n = -n;
        }
        p_h -= t;
    }
    let t = clear_low(p_l + p_h);
    let u = t * LG2_H;
    let v = (p_l - (t - p_h)) * LG2 + t * LG2_L;
    let z = u + v;
    let w = v - (z - u);
    let t = z * z;
    let t1 = z - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    let r = (z * t1) / (t1 - 2.0) - (w + z * w);
    let z = 1.0 - (r - z);
    with_high(z, high(z) + (n << 20))
}

/// `e^x`, a port of FreeBSD msun's `exp` (`e_exp.c`), bit for bit for its domain: `|x| < 700`.
/// The checks for infinities, NaNs, overflow and underflow, and the scaling for `k < -1021` and
/// `k = 1024`, which that domain never reaches, are left out.
fn exp(x: f64) -> f64 {
    let hx = high(x) & 0x7fff_ffff;
    let neg = x.is_sign_negative();
    let (k, hi, lo) = if hx > 0x3fd6_2e42 {
        // |x| > 0.5 ln 2
        if hx < 0x3ff0_a2b2 {
            // |x| < 1.5 ln 2
            if neg {
                (-1, x + LN2_HI, -LN2_LO)
            } else {
                (1, x - LN2_HI, LN2_LO)
            }
        } else {
            let half = if neg { -0.5 } else { 0.5 };
            let k = (INVLN2 * x + half) as i32;
            let t = f64::from(k);
            (k, x - t * LN2_HI, t * LN2_LO)
        }
    } else if hx < 0x3e30_0000 {
        // |x| < 2^-28
        return 1.0 + x;
    } else {
        (0, x, 0.0)
    };
    let x = hi - lo;
    let t = x * x;
    let c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    if k == 0 {
        return 1.0 - ((x * c) / (c - 2.0) - x);
    }
    let y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi);
    y * f64::from_bits(((0x3ff + k) as u64) << 52)
}

// ---- The transfer functions ----

/// The interval count of each table; a table has `NODES + 1` nodes, from 0 to the span.
const NODES: usize = 1 << 16;
const NODES_F: f32 = NODES as f32;
/// 16-bit full scale.
const MAX_CODE: f64 = 65535.0;

/// Hybrid Log-Gamma constants (BT.2100).
const HLG_A: f64 = 0.17883277;
const HLG_B: f64 = 0.28466892;
const HLG_C: f64 = 0.55991073;
/// The BT.2020 luminance coefficients of the HLG OOTF, whatever the primaries.
const YS: [f32; 3] = [0.2627, 0.6780, 0.0593];

/// PQ constants (SMPTE ST 2084).
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

/// The transfer groups of the VUI codes the conversion reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transfer {
    /// Codes 1, 2, 6, 14, 15: BT.1886, `L = E'^2.4`.
    Sdr,
    /// Code 13: the sRGB EOTF.
    Srgb,
    /// Code 16: PQ, with `L = min(Fd, 1000) / 1000`.
    Pq,
    /// Code 18: HLG with the OOTF of a 1000 cd/m2 display.
    Hlg,
}

impl Transfer {
    /// Every code outside the table is refused; there is no default.
    fn from_code(code: u8) -> Result<Transfer, Error> {
        match code {
            1 | 2 | 6 | 14 | 15 => Ok(Transfer::Sdr),
            13 => Ok(Transfer::Srgb),
            16 => Ok(Transfer::Pq),
            18 => Ok(Transfer::Hlg),
            _ => Err(COLOUR),
        }
    }
}

/// The sRGB OETF, `l` in `[0, 1]`.
fn srgb_oetf(l: f64) -> f64 {
    if l <= 0.0031308 {
        12.92 * l
    } else {
        1.055 * pow(l, 1.0 / 2.4) - 0.055
    }
}

fn srgb_eotf(e: f64) -> f64 {
    if e <= 0.04045 {
        e / 12.92
    } else {
        pow((e + 0.055) / 1.055, 2.4)
    }
}

/// `min(Fd, 1000) / 1000` of the PQ EOTF.
fn pq_eotf(e: f64) -> f64 {
    let n = pow(e, 1.0 / PQ_M2);
    let ratio = (n - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * n);
    (10000.0 * pow(ratio, 1.0 / PQ_M1)).min(1000.0) / 1000.0
}

/// The `E'` at which PQ reaches 1000 cd/m2 (the inverse EOTF at 0.1 of 10000), above which
/// [`pq_eotf`] is 1.
fn pq_knee() -> f64 {
    let p = pow(0.1, PQ_M1);
    pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), PQ_M2)
}

/// The BT.2100 HLG inverse OETF, scene light of one channel.
fn hlg_inverse(e: f64) -> f64 {
    if e <= 0.5 {
        e * e / 3.0
    } else {
        (exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0
    }
}

/// The function of the first table: for BT.1886, sRGB and PQ the 16-bit code (not rounded) of
/// the channel `e`; for HLG the scene light.
fn first(t: Transfer, e: f64) -> f64 {
    match t {
        Transfer::Sdr => MAX_CODE * srgb_oetf(pow(e, 2.4)),
        Transfer::Srgb => MAX_CODE * srgb_oetf(srgb_eotf(e)),
        Transfer::Pq => MAX_CODE * srgb_oetf(pq_eotf(e)),
        Transfer::Hlg => hlg_inverse(e),
    }
}

/// The function of the second table, HLG only: the 16-bit code (not rounded) of linear light `l`.
fn last(l: f64) -> f64 {
    MAX_CODE * srgb_oetf(l)
}

/// The direct formula of HLG for R'G'B' in `[0, 1]`: the codes (not rounded) of the three
/// channels after the inverse OETF, the OOTF `L = Ys^0.2 * Es` and the sRGB OETF.
#[cfg(test)]
fn hlg_direct(e: [f64; 3]) -> [f64; 3] {
    let s = e.map(hlg_inverse);
    let ys = f64::from(YS[0]) * s[0] + f64::from(YS[1]) * s[1] + f64::from(YS[2]) * s[2];
    let f = pow(ys, 0.2);
    s.map(|v| last((f * v).clamp(0.0, 1.0)))
}

/// A table of `f` over `[0, span]` at [`NODES`] + 1 equal steps.
fn table(f: impl Fn(f64) -> f64, span: f64) -> Result<Vec<f32>, Error> {
    let mut t = Vec::new();
    t.try_reserve_exact(NODES + 1)
        .map_err(|_| Error::LimitExceeded)?;
    let node = |i: usize| f(span * i as f64 / NODES as f64) as f32;
    t.extend((0..=NODES).map(node));
    Ok(t)
}

/// The interval of node position `pos`, held to `[0, NODES]` at the end, and the position in it.
#[inline(always)]
fn place(pos: f32) -> (u32, f32) {
    let pos = pos.min(NODES_F);
    let i = (pos as i32).clamp(0, NODES as i32 - 1);
    (i as u32, pos - i as f32)
}

/// The value `f` of the way from node `i` of a table to the next.
#[inline(always)]
fn between(t: &[f32; NODES + 1], i: u32, f: f32) -> f32 {
    // `i` is below `NODES` already: the bound drops the index checks.
    let i = (i as usize).min(NODES - 1);
    let (a, b) = (t[i], t[i + 1]);
    a + (b - a) * f
}

/// Linear interpolation in a table at node position `pos`, held to `[0, NODES]` at the end.
#[cfg(test)]
fn lerp(t: &[f32], pos: f32) -> f32 {
    let (i, f) = place(pos);
    t.first_chunk().map_or(0.0, |t| between(t, i, f))
}

/// How near the midpoint of two `f32` numbers, in units in the last place of an `f64`,
/// [`fifth_roots`] leaves the rounding to [`pow`].
const NEAR: u64 = 256;

/// `pow(f64::from(x), 0.2) as f32` of each `x` in `[0, 2]` (not -0.0), bit for bit, mostly in
/// operations that vectorize. `r`, near `x^-0.2`, starts within 4% from the high word of `x` and
/// takes three Newton steps `r (6 - x r^5) / 5`; `y = x r^4` then takes one more on `y^5 = x`,
/// which leaves it within 64 `f64` units in the last place of `pow`'s result (`pow`'s exponent is
/// the `f64` next to 0.2, not 1/5). Both round to the same `f32` unless `y` is within [`NEAR`]
/// units of a midpoint, where `pow` decides. A test compares every `f32` of the domain.
#[inline(always)]
fn fifth_roots(x: &[f32; BLOCK]) -> [f32; BLOCK] {
    let mut y = [0.0f64; BLOCK];
    for (y, &x) in y.iter_mut().zip(x) {
        let x = f64::from(x);
        let high = (x.to_bits() >> 32) as u32;
        let mut r = f64::from_bits(u64::from(0x4CB8_CCCD - high / 5) << 32);
        for _ in 0..3 {
            let r2 = r * r;
            // `x * r` first: for `x = 0`, `r^5` alone can overflow.
            r *= 1.2 - 0.2 * (x * r * r2 * r2);
        }
        let r4 = (r * r) * (r * r);
        let a = x * r4;
        let a2 = a * a;
        *y = a - 0.2 * (a2 * a2 * a - x) * r4;
    }
    // The 29 bits of `y` below an `f32`'s last place; half of it is `1 << 28`.
    let near = |y: f64| (y.to_bits() & 0x1FFF_FFFF).wrapping_sub((1 << 28) - NEAR) <= 2 * NEAR;
    let mut out = y.map(|y| y as f32);
    if y.iter().fold(false, |any, &y| any | near(y)) {
        for ((o, &y), &x) in out.iter_mut().zip(&y).zip(x) {
            if near(y) {
                *o = pow(f64::from(x), 0.2) as f32;
            }
        }
    }
    out
}

// ---- The converter ----

/// A converter from the VUI codes of a source and its bit depth, made once. It holds the
/// tables of its transfer ([`Converter::bytes`]).
#[derive(Debug)]
pub(crate) struct Converter {
    depth: u8,
    transfer: Transfer,
    /// `Y' = (Y - y_off) / y_range`, `Cb' = (Cb - c_off) / c_range`, the same for Cr.
    y_off: f32,
    y_range: f32,
    c_off: f32,
    c_range: f32,
    /// `R' = Y' + rv Cr'`, `B' = Y' + bu Cb'`, `G' = Y' + gu Cb' + gv Cr'`.
    rv: f32,
    bu: f32,
    gu: f32,
    gv: f32,
    /// Node positions per unit of the first table's argument.
    scale: f32,
    first: Vec<f32>,
    /// The final OETF, HLG only.
    last: Vec<f32>,
    /// The most threads a conversion uses, the calling thread included (`1..=MAX_THREADS`).
    threads: usize,
}

impl Converter {
    /// The converter for the VUI `matrix` and `transfer` codes, the full range flag and the bit
    /// depth (8 or 10). Matrix 1 and 2 are BT.709, 5 and 6 BT.601, 9 BT.2020 non-constant
    /// luminance; transfer 1, 2, 6, 14 and 15 are BT.1886, 13 sRGB, 16 PQ and 18 HLG.
    /// [`Converter::convert`] uses `limits.max_threads` threads (0 is read as 1, more than 8
    /// as 8).
    ///
    /// Errors: [`Error::Unsupported`]`(`[`Feature::Colour`]`)` for any other code,
    /// `Unsupported(`[`Feature::ChromaOrDepth`]`)` for another depth, [`Error::LimitExceeded`]
    /// when the tables would pass `limits.max_alloc` or the allocator refuses.
    pub(crate) fn new(
        matrix: u8,
        transfer: u8,
        full_range: bool,
        depth: u8,
        limits: &Limits,
    ) -> Result<Converter, Error> {
        let (kr, kb) = match matrix {
            1 | 2 => (0.2126, 0.0722),
            5 | 6 => (0.299, 0.114),
            9 => (0.2627, 0.0593),
            _ => return Err(COLOUR),
        };
        let transfer = Transfer::from_code(transfer)?;
        if !matches!(depth, 8 | 10) {
            return Err(CHROMA);
        }
        let tables = if transfer == Transfer::Hlg { 2 } else { 1 };
        if tables * (NODES + 1) * size_of::<f32>() > limits.max_alloc {
            return Err(Error::LimitExceeded);
        }
        let (y_off, y_range, c_off, c_range) = if full_range {
            let max = f32::from((1u16 << depth) - 1);
            (0.0, max, f32::from(1u16 << (depth - 1)), max)
        } else {
            let s = f32::from(1u16 << (depth - 8));
            (16.0 * s, 219.0 * s, 128.0 * s, 224.0 * s)
        };
        let kg = 1.0 - kr - kb;
        let span = if transfer == Transfer::Pq {
            pq_knee()
        } else {
            1.0
        };
        Ok(Converter {
            depth,
            transfer,
            y_off,
            y_range,
            c_off,
            c_range,
            rv: (2.0 * (1.0 - kr)) as f32,
            bu: (2.0 * (1.0 - kb)) as f32,
            gu: (-2.0 * kb * (1.0 - kb) / kg) as f32,
            gv: (-2.0 * kr * (1.0 - kr) / kg) as f32,
            scale: (NODES as f64 / span) as f32,
            first: table(|e| first(transfer, e), span)?,
            last: if transfer == Transfer::Hlg {
                table(last, 1.0)?
            } else {
                Vec::new()
            },
            threads: limits.max_threads.clamp(1, MAX_THREADS),
        })
    }

    /// The bytes of the tables the converter holds, for the caller to charge.
    pub(crate) fn bytes(&self) -> usize {
        (self.first.len() + self.last.len()) * size_of::<f32>()
    }

    /// The 16-bit codes, not rounded, of R'G'B' in `[0, 1]`: the formula of one pixel, which
    /// [`Converter::row`] takes a block at a time.
    #[cfg(test)]
    fn encode(&self, e: [f32; 3]) -> [f32; 3] {
        if self.transfer != Transfer::Hlg {
            return e.map(|v| lerp(&self.first, v * self.scale));
        }
        let s = e.map(|v| lerp(&self.first, v * NODES_F));
        let ys = YS[0] * s[0] + YS[1] * s[1] + YS[2] * s[2];
        // A direct pow: Ys^0.2 is steep near 0, which no table of this size holds.
        let f = pow(f64::from(ys), 0.2) as f32;
        let out = |v: f32| lerp(&self.last, (v * f).clamp(0.0, 1.0) * NODES_F);
        s.map(out)
    }

    /// The threads that convert a frame of `pixels` pixels: one for each 16384 pixels (4096
    /// for HLG, whose pixels cost about twice as much and which splits well from there), at
    /// least one and at most `threads`. With less work than that a thread costs more to
    /// start than it saves.
    fn threads_for(&self, pixels: usize) -> usize {
        let log2 = if self.transfer == Transfer::Hlg {
            12
        } else {
            14
        };
        (pixels >> log2).clamp(1, self.threads)
    }

    /// Converts `frame` to interleaved RGB16 in `out`, which the caller owns: `3 * width *
    /// height` values, rows packed. The cancel flag is read once per row. The rows are split in
    /// equal bands, one for each thread; a small frame uses fewer threads than the limit, or the
    /// calling thread only ([`Converter::threads_for`]).
    ///
    /// Errors: [`Error::SizeMismatch`] for a luma plane that is not `width * height` samples, a
    /// chroma plane that is not `width.div_ceil(2) * height.div_ceil(2)`, or an `out` of another
    /// length; `Unsupported(`[`Feature::ChromaOrDepth`]`)` when the frame's depth is not the
    /// converter's; [`Error::Cancelled`]; [`Error::LimitExceeded`] when the OS refuses a
    /// thread.
    pub(crate) fn convert(
        &self,
        frame: &Frame<'_>,
        out: &mut [u16],
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        if frame.depth != self.depth {
            return Err(CHROMA);
        }
        let (w, h) = (frame.width, frame.height);
        let luma = w.checked_mul(h).ok_or(Error::SizeMismatch)?;
        // At most `luma`, so it cannot overflow.
        let chroma = w.div_ceil(2) * h.div_ceil(2);
        let want = luma.checked_mul(3).ok_or(Error::SizeMismatch)?;
        let [y, cb, cr] = &frame.planes;
        if len(y) != luma || len(cb) != chroma || len(cr) != chroma || out.len() != want {
            return Err(Error::SizeMismatch);
        }
        if luma == 0 {
            return Ok(());
        }
        let band = h.div_ceil(self.threads_for(luma));
        let jobs = out
            .chunks_mut(3 * w * band)
            .enumerate()
            .map(|(i, out)| BandJob {
                conv: self,
                planes: &frame.planes,
                width: w,
                row: i * band,
                out,
                cancel,
            });
        parallel(Simd::get(), jobs, |()| {})
    }

    /// The RGB16 of one row of pixels into `out`, from luma sample `y0` and chroma sample `c0`.
    /// The lanes of the last block past the row's end are computed and dropped.
    #[inline(always)]
    fn row(&self, planes: &[Samples<'_>; 3], y0: usize, c0: usize, out: &mut [u16]) {
        let Some(first) = self.first.first_chunk::<{ NODES + 1 }>() else {
            return;
        };
        let [y, cb, cr] = planes;
        for (b, block) in out.chunks_mut(3 * BLOCK).enumerate() {
            let x = b * BLOCK;
            let mut luma = [0.0f32; BLOCK];
            let (mut blue, mut red) = ([0.0f32; BLOCK / 2], [0.0f32; BLOCK / 2]);
            load(y, y0 + x, &mut luma);
            load(cb, c0 + x / 2, &mut blue);
            load(cr, c0 + x / 2, &mut red);
            // The chroma terms of the matrix, once per chroma sample.
            let mut r_pr = [0.0f32; BLOCK / 2];
            let (mut g_pb, mut g_pr, mut b_pb) = (r_pr, r_pr, r_pr);
            for (j, (&u, &v)) in blue.iter().zip(&red).enumerate() {
                let pb = (u - self.c_off) / self.c_range;
                let pr = (v - self.c_off) / self.c_range;
                r_pr[j] = self.rv * pr;
                g_pb[j] = self.gu * pb;
                g_pr[j] = self.gv * pr;
                b_pb[j] = self.bu * pb;
            }
            let mut e = [[0.0f32; BLOCK]; 3];
            for (k, &v) in luma.iter().enumerate() {
                let ly = (v - self.y_off) / self.y_range;
                let j = k / 2;
                e[0][k] = (ly + r_pr[j]).clamp(0.0, 1.0);
                e[1][k] = (ly + g_pb[j] + g_pr[j]).clamp(0.0, 1.0);
                e[2][k] = (ly + b_pb[j]).clamp(0.0, 1.0);
            }
            let pixels = block.as_chunks_mut::<3>().0;
            let mut node = [[0u32; BLOCK]; 3];
            let mut part = [[0.0f32; BLOCK]; 3];
            for ((e, node), part) in e.iter().zip(&mut node).zip(&mut part) {
                for (k, &v) in e.iter().enumerate() {
                    (node[k], part[k]) = place(v * self.scale);
                }
            }
            let mut table = first;
            // HLG only: the first table gave scene light, which takes the OOTF `Ys^0.2` and then
            // the second table (its span is 1, so its positions are `NODES_F` times the value).
            if self.transfer == Transfer::Hlg
                && let Some(last) = self.last.first_chunk::<{ NODES + 1 }>()
            {
                let mut s = [[0.0f32; BLOCK]; 3];
                for ((s, node), part) in s.iter_mut().zip(&node).zip(&part) {
                    for (k, s) in s.iter_mut().enumerate() {
                        *s = between(first, node[k], part[k]);
                    }
                }
                let [r, g, b] = &s;
                let mut ys = [0.0f32; BLOCK];
                for (k, ys) in ys.iter_mut().enumerate() {
                    *ys = YS[0] * r[k] + YS[1] * g[k] + YS[2] * b[k];
                }
                let f = fifth_roots(&ys);
                for ((s, node), part) in s.iter().zip(&mut node).zip(&mut part) {
                    for (k, (&v, &f)) in s.iter().zip(&f).enumerate() {
                        (node[k], part[k]) = place((v * f).clamp(0.0, 1.0) * NODES_F);
                    }
                }
                table = last;
            }
            for (k, o) in (0..BLOCK).zip(pixels) {
                for ((d, node), part) in o.iter_mut().zip(&node).zip(&part) {
                    // Saturates at 65535.
                    *d = (between(table, node[k], part[k]) + 0.5) as u16;
                }
            }
        }
    }
}

/// Pixels of a row the conversion takes at a time.
const BLOCK: usize = 16;

/// [`Converter::row`] of the rows of `out`, from row `row` of the frame, as a [`Job`], so that
/// it compiles with AVX2 on x86_64.
struct BandJob<'a, 'f> {
    conv: &'a Converter,
    planes: &'a [Samples<'f>; 3],
    width: usize,
    row: usize,
    out: &'a mut [u16],
    cancel: &'a AtomicBool,
}

impl Job for BandJob<'_, '_> {
    type Out = Result<(), Error>;

    #[inline(always)]
    fn go(self, _: Option<Simd>) -> Result<(), Error> {
        let (w, cw) = (self.width, self.width.div_ceil(2));
        for (row, px) in (self.row..).zip(self.out.chunks_exact_mut(3 * w)) {
            if self.cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            self.conv.row(self.planes, row * w, (row / 2) * cw, px);
        }
        Ok(())
    }
}

/// The number of samples of a plane.
fn len(s: &Samples<'_>) -> usize {
    match s {
        Samples::U8(v) => v.len(),
        Samples::U16(v) => v.len(),
    }
}

/// The samples of a plane from `start`, into `out`; past the plane's end `out` stays as it is.
#[inline(always)]
fn load<const N: usize>(s: &Samples<'_>, start: usize, out: &mut [f32; N]) {
    match s {
        Samples::U8(v) => widen(v, start, out),
        Samples::U16(v) => widen(v, start, out),
    }
}

/// [`load`] of one sample type.
#[inline(always)]
fn widen<T: Copy + Into<f32>, const N: usize>(v: &[T], start: usize, out: &mut [f32; N]) {
    let tail = v.get(start..).unwrap_or(&[]);
    match tail.first_chunk::<N>() {
        // A whole block: a fixed count, so it compiles to vector code.
        Some(block) => {
            for (o, &s) in out.iter_mut().zip(block) {
                *o = s.into();
            }
        }
        None => {
            for (o, &s) in out.iter_mut().zip(tail) {
                *o = s.into();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssimulacra2::simd::run;

    static GO: AtomicBool = AtomicBool::new(false);
    static STOP: AtomicBool = AtomicBool::new(true);

    /// The distance in units in the last place of two positive finite numbers.
    fn ulps(a: f64, b: f64) -> u64 {
        a.to_bits().abs_diff(b.to_bits())
    }

    fn limits() -> Limits {
        Limits::new(usize::MAX)
    }

    fn conv(matrix: u8, transfer: u8, full: bool, depth: u8) -> Converter {
        Converter::new(matrix, transfer, full, depth, &limits()).unwrap()
    }

    /// An 8-bit frame of the three planes.
    fn frame(planes: [&[u8]; 3], width: usize, height: usize) -> Frame<'_> {
        Frame {
            index: 0,
            planes: planes.map(Samples::U8),
            width,
            height,
            depth: 8,
        }
    }

    /// One pixel `[Y, Cb, Cr]` through a converter, as a 1x1 frame.
    fn pixel(c: &Converter, ycc: [u16; 3]) -> [u16; 3] {
        let [y, cb, cr] = ycc.map(|v| [v]);
        let f = Frame {
            index: 0,
            planes: [Samples::U16(&y), Samples::U16(&cb), Samples::U16(&cr)],
            width: 1,
            height: 1,
            depth: c.depth,
        };
        let mut out = [0u16; 3];
        c.convert(&f, &mut out, &GO).unwrap();
        out
    }

    /// `pixel` with a converter of matrix `m`, transfer `t`, range and depth.
    fn px(m: u8, t: u8, full: bool, depth: u8, ycc: [u16; 3]) -> [u16; 3] {
        pixel(&conv(m, t, full, depth), ycc)
    }

    /// The pixel gives `want` on all three channels, exactly.
    fn exact(c: &Converter, ycc: [u16; 3], want: u16) {
        let got = pixel(c, ycc);
        assert_eq!(got, [want; 3], "{ycc:?}");
    }

    /// The codes within 1 of the expected ones: the tables are held to 0.1 of a code, which can
    /// move a value that the direct formula puts next to a rounding boundary.
    fn near(got: [u16; 3], want: [u16; 3]) {
        for (g, w) in got.into_iter().zip(want) {
            assert!(g.abs_diff(w) <= 1, "{got:?} against {want:?}");
        }
    }

    #[test]
    fn pow_known_answers() {
        // Expected values from bc at 80 digits with the exact binary arguments, rounded to f64.
        let cases = [
            (2.0, 2.4, 5.278031643091577),
            (0.5, 2.4, 0.18946457081379978),
            (0.1, 0.2, 0.6309573444801932),
            (0.0031308, 1.0 / 2.4, 0.09047384595515653),
            (0.75, 2.4, 0.5013569413029385),
            (0.9, 1.0 / 78.84375, 0.9986645720263261),
            (0.3, 6.2771, 0.0005222011549326945),
            (1.2345, 1.2, 1.2876247418852886),
            (0.2, 78.84375, 7.772911457813405e-56),
            (0.01, 1.2, 0.003981071705534973),
        ];
        for (x, y, want) in cases {
            let got = pow(x, y);
            assert!(ulps(got, want) <= 1, "pow({x}, {y}) = {got:e}");
        }
        assert_eq!(pow(0.0, 2.4), 0.0);
        assert_eq!(pow(1.0, 2.4), 1.0);
    }

    #[test]
    fn exp_known_answers() {
        let cases = [
            (-0.3, 0.7408182206817179),
            (2.46, 11.704811539980854),
            (0.0001, 1.0001000050001667),
            (-0.5, 0.6065306597126334),
            (0.5, 1.6487212707001282),
            (3.5, 33.11545195869231),
            (-1.2, 0.30119421191220214),
            (0.34, 1.4049475905635938),
        ];
        for (x, want) in cases {
            let got = exp(x);
            assert!(ulps(got, want) <= 1, "exp({x}) = {got:e}");
        }
        assert_eq!(exp(0.0), 1.0);
        assert!(ulps(exp(1.0), std::f64::consts::E) <= 1);
    }

    #[test]
    fn pow_and_exp_follow_the_platform_library() {
        // Both are below 1 ulp, so they differ from a correctly rounded libm by at most 2.
        for y in [2.4, 1.0 / 2.4, 0.2, 6.2771, 1.2] {
            for i in 1..2000 {
                let x = f64::from(i) / 1000.0;
                assert!(ulps(pow(x, y), x.powf(y)) <= 2, "pow({x}, {y})");
            }
        }
        for i in -3000..3000 {
            let x = f64::from(i) / 1000.0;
            assert!(ulps(exp(x), x.exp()) <= 2, "exp({x})");
        }
    }

    /// The `f32` numbers with bits in `from..to` whose [`fifth_roots`] differ in a bit from the
    /// port's `pow(x, 0.2)`, counted; a [`Job`], so the vector code of the conversion runs.
    struct Roots(u32, u32);

    impl Job for Roots {
        type Out = u64;

        #[inline(always)]
        fn go(self, _: Option<Simd>) -> u64 {
            let Roots(from, to) = self;
            let mut bad = 0;
            for start in (from..to).step_by(BLOCK) {
                let x: [f32; BLOCK] =
                    std::array::from_fn(|i| f32::from_bits((start + i as u32).min(to - 1)));
                for (got, x) in fifth_roots(&x).into_iter().zip(x) {
                    let want = pow(f64::from(x), 0.2) as f32;
                    bad += u64::from(got.to_bits() != want.to_bits());
                }
            }
            bad
        }
    }

    /// The whole domain of [`fifth_roots`], which holds every `Ys` of the conversion (at most 1
    /// and a last-place error): every `f32` from 0 to 2. In the release tests only, for its time.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_fifth_roots_of_every_f32() {
        let end = 2.0f32.to_bits() + 1;
        let threads = std::thread::available_parallelism();
        let threads = threads.map_or(1, |n| n.get() as u32);
        let part = end.div_ceil(threads);
        let bad: u64 = std::thread::scope(|scope| {
            let parts: Vec<_> = (0..threads)
                .map(|t| {
                    let job = Roots(t * part, end.min((t + 1) * part));
                    scope.spawn(move || run(Simd::get(), job))
                })
                .collect();
            parts.into_iter().map(|p| p.join().unwrap()).sum()
        });
        assert_eq!(bad, 0, "of {end} values");
    }

    /// [`fifth_roots`] on every target, in the dev tests: every 4099th `f32` of the domain.
    #[test]
    fn fifth_roots_of_sampled_f32() {
        let end = 2.0f32.to_bits() + 1;
        for from in (0..end - BLOCK as u32).step_by(4099 * BLOCK) {
            assert_eq!(
                run(Simd::get(), Roots(from, from + BLOCK as u32)),
                0,
                "{from:#x}"
            );
        }
        let one = 1.0f32.to_bits();
        assert_eq!(run(Simd::get(), Roots(one - 8, one + 8)), 0);
    }

    /// The thread count follows the work: small frames stay on the calling thread.
    #[test]
    fn threads_follow_the_work() {
        let limits = Limits {
            max_threads: 8,
            ..limits()
        };
        let threads = |t: u8, pixels: usize| {
            let conv = Converter::new(9, t, false, 8, &limits).unwrap();
            conv.threads_for(pixels)
        };
        assert_eq!(
            [96 * 64, 160 * 90, 320 * 180].map(|p| threads(1, p)),
            [1, 1, 3]
        );
        assert_eq!(
            [96 * 64, 160 * 90, 320 * 180].map(|p| threads(18, p)),
            [1, 3, 8]
        );
        assert_eq!(threads(1, 1920 * 1080), 8);
    }

    /// Threads split the rows and change no code; the cancel flag stops them.
    #[test]
    fn threads_give_the_codes_of_one_thread() {
        // Enough pixels for 8 threads, with an odd height, so the bands differ in size.
        let (w, h) = (481usize, 273usize);
        let y: Vec<u8> = (0..w * h).map(|i| (i * 7 % 251) as u8).collect();
        let c: Vec<u8> = (0..w.div_ceil(2) * h.div_ceil(2))
            .map(|i| (i * 13 % 241) as u8)
            .collect();
        for t in [1, 18] {
            let convert = |threads: usize| {
                let limits = Limits {
                    max_threads: threads,
                    ..limits()
                };
                let conv = Converter::new(9, t, false, 8, &limits).unwrap();
                let mut out = vec![0u16; 3 * w * h];
                let f = frame([&y, &c, &c], w, h);
                assert_eq!(conv.convert(&f, &mut out, &STOP), Err(Error::Cancelled));
                conv.convert(&f, &mut out, &GO).unwrap();
                out
            };
            let one = convert(1);
            for threads in [0, 2, 3, 8, 100] {
                assert_eq!(convert(threads), one, "transfer {t}, {threads} threads");
            }
        }
    }

    #[test]
    fn codes_outside_the_table_are_refused() {
        for code in 0..=255u8 {
            let m = Converter::new(code, 1, false, 8, &limits());
            if matches!(code, 1 | 2 | 5 | 6 | 9) {
                assert!(m.is_ok(), "matrix {code}");
            } else {
                assert_eq!(m.err(), Some(COLOUR), "matrix {code}");
            }
            let t = Converter::new(1, code, false, 8, &limits());
            if matches!(code, 1 | 2 | 6 | 13 | 14 | 15 | 16 | 18) {
                assert!(t.is_ok(), "transfer {code}");
            } else {
                assert_eq!(t.err(), Some(COLOUR), "transfer {code}");
            }
        }
        let c = Converter::new(1, 1, false, 12, &limits());
        assert_eq!(c.err(), Some(CHROMA));
    }

    #[test]
    fn matrices_and_ranges() {
        // Y = 126, Cb = 100, Cr = 160 (8 bit, narrow): Y' = (126 - 16) / 219 = 0.502283,
        // Cb' = (100 - 128) / 224 = -0.125, Cr' = (160 - 128) / 224 = 0.142857.
        // BT.709: R' = Y' + 1.5748 Cr' = 0.727255, B' = Y' + 1.8556 Cb' = 0.270333,
        //   G' = (Y' - 0.2126 R' - 0.0722 B') / 0.7152 = 0.458824.
        // BT.1886 then the sRGB OETF is 1.055 E' - 0.055 above E' = 0.0905 (the line, with
        // E'^2.4 inside and its 1/2.4 power outside): 65535 * 0.712250 = 46677.5 and so on.
        let pix = [126, 100, 160];
        let want = [46678, 28118, 15086];
        for m in [1, 2] {
            near(px(m, 1, false, 8, pix), want);
        }
        // BT.601: R' = 0.702569, G' = 0.443281, B' = 0.280783.
        for m in [5, 6] {
            near(px(m, 1, false, 8, pix), [44971, 27044, 15809]);
        }
        // BT.2020: R' = 0.712940, G' = 0.441230, B' = 0.267108.
        near(px(9, 1, false, 8, pix), [45688, 26902, 14863]);
        // Full range: Y' = 126 / 255 = 0.494118, Cb' = -28 / 255, Cr' = 32 / 255 give BT.709
        // R' = 0.691740, G' = 0.455942, B' = 0.290365.
        near(px(1, 1, true, 8, pix), [44222, 27919, 16471]);
        // 10 bit narrow, the same pixel times 4 (Y' = (504 - 64) / 876): the same values.
        let pix10 = [504, 400, 640];
        near(px(1, 1, false, 10, pix10), want);
        // 10 bit full: Y' = 504 / 1023, Cb' = (400 - 512) / 1023, Cr' = 128 / 1023 give
        // R' = 0.689711, G' = 0.454605, B' = 0.289514.
        near(px(1, 1, true, 10, pix10), [44082, 27827, 16412]);
    }

    #[test]
    fn transfers() {
        // The BT.709 narrow pixel above: R'G'B' = 0.727255, 0.458824, 0.270333.
        let p = |t: u8| px(1, t, false, 8, [126, 100, 160]);
        for t in [2, 6, 14, 15] {
            near(p(t), [46678, 28118, 15086]);
        }
        // sRGB EOTF: ((E' + 0.055) / 1.055)^2.4 then the OETF gives E' back: 65535 * E'.
        near(p(13), [47661, 30069, 17716]);
        // PQ: N = E'^(1 / m2) = 0.995969, 0.990167, 0.983546; Fd = 798.02, 60.669, 6.8167
        // cd/m2, L = Fd / 1000 = 0.798016, 0.060669, 0.006817; the sRGB OETF of those.
        near(p(16), [59331, 17905, 5046]);
        // HLG: Es = E'^2 / 3 = 0.070173 for G' (at most 0.5) and (exp((E' - c) / a) + b) / 12 =
        // 0.236151, 0.024360 for R', B'; Ys = 0.2627 Es_R + 0.678 Es_G + 0.0593 Es_B = 0.111059,
        // Ys^0.2 = 0.644333; L = Ys^0.2 Es = 0.152160, 0.045215, 0.015696; the sRGB OETF of those.
        near(p(18), [27947, 15425, 8641]);
        // Grey Y = 150: E' = 134 / 219 = 0.611872. BT.1886 1.055 E' - 0.055 -> 38700; sRGB
        // 40099; PQ Fd = 273.03, L = 0.273030 -> 36650; HLG Es = 0.135154, Ys = Es, L = Es^1.2 =
        // 0.090572 -> 21813.
        let g = |t: u8| px(1, t, false, 8, [150, 128, 128]);
        near(g(1), [38700; 3]);
        near(g(13), [40099; 3]);
        near(g(16), [36650; 3]);
        near(g(18), [21813; 3]);
        // 10 bit narrow grey at E' = 0.5 (Y = 64 + 438): 1.055 * 0.5 - 0.055 = 0.4725, 30965.3;
        // sRGB 0.5 -> 32767.5; PQ Fd = 92.246 -> 22008; HLG Es = 1/12, L = 0.083333^1.2 -> 16354.
        let h = |t: u8| px(1, t, false, 10, [502, 512, 512]);
        near(h(1), [30965; 3]);
        near(h(13), [32768; 3]);
        near(h(16), [22008; 3]);
        near(h(18), [16354; 3]);
    }

    #[test]
    fn black_and_white_are_exact() {
        for t in [1, 13, 16, 18] {
            for depth in [8u8, 10] {
                let s = 1u16 << (depth - 8);
                let mid = 128 * s;
                let top = 256 * s - 1;
                let narrow = conv(1, t, false, depth);
                exact(&narrow, [16 * s, mid, mid], 0);
                exact(&narrow, [235 * s, mid, mid], 65535);
                let full = conv(1, t, true, depth);
                exact(&full, [0, mid, mid], 0);
                exact(&full, [top, mid, mid], 65535);
            }
        }
    }

    #[test]
    fn values_outside_the_nominal_range_are_clamped() {
        let c = conv(1, 1, false, 8);
        // Y' = 1.091324 and -0.073059 clamp to 1 and 0, on all three channels.
        exact(&c, [255, 128, 128], 65535);
        exact(&c, [0, 128, 128], 0);
        // Cr' = 0.567: R' = 1.404271 clamps to 1; G' = 0.246006 -> 13404, B' = 0.511416 ->
        // 31755 by 1.055 E' - 0.055.
        near(pixel(&c, [128, 128, 255]), [65535, 13404, 31755]);
        // A sample above the depth's range also clamps.
        exact(&c, [1000, 128, 128], 65535);
    }

    #[test]
    fn odd_sizes_replicate_the_chroma_sample_of_each_block() {
        let c = conv(1, 1, true, 8);
        let y = [10u8, 50, 90, 130, 170, 210, 40, 80, 120];
        let cb = [60u8, 100, 150, 200];
        let cr = [200u8, 140, 90, 30];
        let mut out = [0u16; 27];
        let f = frame([&y, &cb, &cr], 3, 3);
        c.convert(&f, &mut out, &GO).unwrap();
        for row in 0..3 {
            for x in 0..3 {
                let ci = (row / 2) * 2 + x / 2;
                let want = pixel(&c, [y[row * 3 + x], cb[ci], cr[ci]].map(u16::from));
                let o = (row * 3 + x) * 3;
                assert_eq!(out[o..o + 3], want, "pixel {x},{row}");
            }
        }
        // A 1 x 5 frame has 1 x 3 chroma samples.
        let (y, cb) = ([1u8; 5], [128u8; 3]);
        let mut out = [0u16; 15];
        let f = frame([&y, &cb, &cb], 1, 5);
        c.convert(&f, &mut out, &GO).unwrap();
        assert_eq!(out[12..], pixel(&c, [1, 128, 128]));
    }

    /// The blocks of `convert` give the codes of the formula taken one pixel at a time, at widths
    /// around [`BLOCK`], both sample types, every transfer group, samples above the depth included.
    #[test]
    fn blocks_match_the_pixel_formula() {
        let h = 3usize;
        for (t, full) in [(1, false), (13, true), (16, false), (18, true)] {
            for depth in [8u8, 10] {
                let c = conv(9, t, full, depth);
                for w in [1usize, 2, 15, 16, 17, 31, 32, 49] {
                    let cw = w.div_ceil(2);
                    let sample = |i: usize| ((i * 617 + 31) % (5 << (depth - 2))) as u16;
                    let y: Vec<u16> = (0..w * h).map(sample).collect();
                    let cb: Vec<u16> = (0..cw * 2).map(|i| sample(i + 7)).collect();
                    let cr: Vec<u16> = (0..cw * 2).map(|i| sample(i + 77)).collect();
                    let clip =
                        |p: &[u16]| -> Vec<u8> { p.iter().map(|&v| v.min(255) as u8).collect() };
                    let narrow = [clip(&y), clip(&cb), clip(&cr)];
                    let planes = if depth == 8 {
                        [&narrow[0][..], &narrow[1][..], &narrow[2][..]].map(Samples::U8)
                    } else {
                        [&y[..], &cb[..], &cr[..]].map(Samples::U16)
                    };
                    let value = |p: &Samples<'_>, i: usize| match p {
                        Samples::U8(v) => f32::from(v[i]),
                        Samples::U16(v) => f32::from(v[i]),
                    };
                    let frame = Frame {
                        index: 0,
                        planes,
                        width: w,
                        height: h,
                        depth,
                    };
                    let mut out = vec![0u16; 3 * w * h];
                    c.convert(&frame, &mut out, &GO).unwrap();
                    for (i, got) in out.as_chunks::<3>().0.iter().enumerate() {
                        let ci = (i / w / 2) * cw + (i % w) / 2;
                        let [y, cb, cr] = &frame.planes;
                        let ly = (value(y, i) - c.y_off) / c.y_range;
                        let pb = (value(cb, ci) - c.c_off) / c.c_range;
                        let pr = (value(cr, ci) - c.c_off) / c.c_range;
                        let e = [ly + c.rv * pr, ly + c.gu * pb + c.gv * pr, ly + c.bu * pb];
                        let want = c
                            .encode(e.map(|v| v.clamp(0.0, 1.0)))
                            .map(|v| (v + 0.5) as u16);
                        assert_eq!(*got, want, "transfer {t}, depth {depth}, width {w}, {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn wrong_sizes_depth_and_cancel() {
        let c = conv(1, 1, false, 8);
        let mut out = [1u16; 27];
        let (y, cb) = ([16u8; 9], [128u8; 4]);
        let good = frame([&y, &cb, &cb], 3, 3);
        assert_eq!(c.convert(&good, &mut out, &GO), Ok(()));
        assert_eq!(out, [0u16; 27]);
        // A short luma plane, a chroma plane of floor sizes, an output of another length.
        let short = [16u8; 8];
        let r = c.convert(&frame([&short, &cb, &cb], 3, 3), &mut out, &GO);
        assert_eq!(r, Err(Error::SizeMismatch));
        let floor = [128u8; 1];
        let r = c.convert(&frame([&y, &floor, &floor], 3, 3), &mut out, &GO);
        assert_eq!(r, Err(Error::SizeMismatch));
        let r = c.convert(&good, &mut out[..26], &GO);
        assert_eq!(r, Err(Error::SizeMismatch));
        // The other depth, and the cancel flag.
        let ten = Frame { depth: 10, ..good };
        assert_eq!(c.convert(&ten, &mut out, &GO), Err(CHROMA));
        let r = c.convert(&good, &mut out, &STOP);
        assert_eq!(r, Err(Error::Cancelled));
        // No samples is no work.
        let none = frame([&[], &[], &[]], 0, 4);
        assert_eq!(c.convert(&none, &mut [], &GO), Ok(()));
    }

    #[test]
    fn the_tables_are_counted_and_limited() {
        let one = (NODES + 1) * 4;
        assert_eq!(conv(1, 1, false, 8).bytes(), one);
        assert_eq!(conv(1, 16, false, 8).bytes(), one);
        assert_eq!(conv(1, 18, false, 8).bytes(), 2 * one);
        let lim = Limits::new(one);
        assert!(Converter::new(1, 1, false, 8, &lim).is_ok());
        let small = Limits::new(one - 1);
        let r = Converter::new(1, 1, false, 8, &small).err();
        assert_eq!(r, Some(Error::LimitExceeded));
        let small = Limits::new(2 * one - 1);
        let r = Converter::new(1, 18, false, 8, &small).err();
        assert_eq!(r, Some(Error::LimitExceeded));
    }

    #[test]
    fn the_tables_match_the_direct_formula() {
        // Off the nodes, on a grid of 200 003 points: within 0.1 of a code, so the rounded
        // codes differ by at most 1.
        for code in [1, 13, 16] {
            let t = Transfer::from_code(code).unwrap();
            let c = conv(1, code, false, 8);
            let mut worst = 0.0f64;
            for i in 0..=200_002u32 {
                let e = i as f32 / 200_002.0;
                let got = f64::from(lerp(&c.first, e * c.scale));
                worst = worst.max((got - first(t, f64::from(e))).abs());
            }
            assert!(worst < 0.1, "transfer {code}: {worst}");
        }
        // HLG over a grid of colours.
        let c = conv(1, 18, false, 8);
        let grid = |i: u32| (i as f32 + 0.3) / 21.0;
        let mut worst = 0.0f64;
        for i in 0..21 {
            for j in 0..21 {
                for k in 0..21 {
                    let e = [grid(i), grid(j), grid(k)];
                    let want = hlg_direct(e.map(f64::from));
                    for (g, w) in c.encode(e).into_iter().zip(want) {
                        worst = worst.max((f64::from(g) - w).abs());
                    }
                }
            }
        }
        assert!(worst < 0.1, "HLG: {worst}");
        // The ends: black, and PQ at its knee and above.
        assert_eq!(first(Transfer::Pq, 0.0), 0.0);
        assert!((first(Transfer::Pq, 1.0) - MAX_CODE).abs() < 1e-9);
        assert!((first(Transfer::Pq, pq_knee()) - MAX_CODE).abs() < 1e-6);
    }

    /// Each case of the `colour-fixtures` stage (`VIDGATE_COLOUR`, made by
    /// `tests/oracle/colour.sh`) against ffmpeg zscale's conversion of the same raw frame: at
    /// least 50 dB PSNR on each channel, over 16-bit values with peak 65535. The log shows the
    /// PSNR of each channel and the largest difference of every case.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_colour_against_zscale() {
        let var = "VIDGATE_COLOUR";
        let dir = std::path::PathBuf::from(std::env::var_os(var).expect(var));
        let list = std::fs::read_to_string(dir.join("cases.txt")).unwrap();
        assert!(!list.is_empty());
        println!("case: PSNR of R, G and B, largest difference");
        let mut low = Vec::new();
        for line in list.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            let [case, raw, w, h, depth, m, t, full] = words.as_slice() else {
                panic!("{line}");
            };
            let [w, h] = [w, h].map(|s| s.parse::<usize>().unwrap());
            let [depth, m, t] = [depth, m, t].map(|s| s.parse::<u8>().unwrap());
            let bytes = std::fs::read(dir.join(raw)).unwrap();
            let wide: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            let (luma, chroma) = (w * h, w.div_ceil(2) * h.div_ceil(2));
            let planes = if depth == 8 {
                let (y, rest) = bytes.split_at(luma);
                let (cb, cr) = rest.split_at(chroma);
                [y, cb, cr].map(Samples::U8)
            } else {
                let (y, rest) = wide.split_at(luma);
                let (cb, cr) = rest.split_at(chroma);
                [y, cb, cr].map(Samples::U16)
            };
            let frame = Frame {
                index: 0,
                planes,
                width: w,
                height: h,
                depth,
            };
            let c = Converter::new(m, t, *full == "1", depth, &limits()).unwrap();
            let mut out = vec![0u16; 3 * luma];
            c.convert(&frame, &mut out, &GO).unwrap();
            // zscale's planes are G, B and R.
            let gbr = std::fs::read(dir.join(format!("{case}.gbr"))).unwrap();
            let want: Vec<u16> = gbr
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            assert_eq!(want.len(), 3 * luma, "{case}");
            let mut psnr = [0.0f64; 3];
            let mut worst = 0u16;
            for (ch, plane) in [2, 0, 1].into_iter().enumerate() {
                let mut sum = 0.0f64;
                for i in 0..luma {
                    let d = out[3 * i + ch].abs_diff(want[plane * luma + i]);
                    worst = worst.max(d);
                    sum += f64::from(d) * f64::from(d);
                }
                psnr[ch] = 10.0 * (MAX_CODE * MAX_CODE * luma as f64 / sum).log10();
            }
            let [r, g, b] = psnr;
            println!("{case}: {r:.2} {g:.2} {b:.2} dB, {worst}");
            if psnr.iter().any(|&p| p < 50.0) {
                low.push(*case);
            }
        }
        assert!(low.is_empty(), "below 50 dB: {low:?}");
    }
}
