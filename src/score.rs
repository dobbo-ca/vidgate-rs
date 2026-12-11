//! The scores of the reference path (`docs/reference.md`, SSIMULACRA2, Temporal and Floors): a
//! streaming accumulator for the SSIMULACRA2 scores of the kept frames, one for the luma
//! difference between the copy and the reference of each frame, and the floor table they are
//! checked against. Both give a [`Check`] with the summary the design defines.

use std::sync::atomic::AtomicBool;

use crate::{Check, Error, Feature, boxes};

/// The floors (`docs/reference.md`, Floors), all proposals until they are fixed after the
/// worst-frame crops (sign-off item S2).
pub(crate) struct Floors {
    /// SSIMULACRA2 `min`, in hundredths (60.00).
    pub(crate) min: i64,
    /// SSIMULACRA2 `p1`, in hundredths (70.00).
    pub(crate) p1: i64,
    /// Temporal `T`, in 10-bit code values times 1000 (8 at 10 bit, 2 at 8 bit).
    pub(crate) temporal: i64,
}

pub(crate) const FLOORS: Floors = Floors {
    min: 6000,
    p1: 7000,
    temporal: 8000,
};

/// The bins of the histogram: 0.01 each over `[0, 100)`.
const BINS: usize = 10_000;

/// The bytes of the histogram, for the caller to charge before [`Scores::new`].
pub(crate) const HIST_BYTES: usize = BINS * size_of::<u64>();

/// `floor(100 * x)` of the rounded `f64` product, saturating at the ends of `i64`: a score within /// about 1e-13 of a hundredth can fall on either side of it.
fn hundredths(x: f64) -> i64 {
    (x * 100.0).floor() as i64
}

/// The SSIMULACRA2 figures of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ssim {
    /// `reference.ssimulacra2`: `summary = [min, index of the first frame with it]`, or `[0, -1]`
    /// with no frame, which does not pass.
    pub(crate) check: Check,
    /// The lower edge of the first bin at which the cumulative count reaches `ceil(N / 100)`.
    pub(crate) p1: i64,
    /// `floor(100 * mean)`.
    pub(crate) mean: i64,
}

/// The scores of the kept frames, in presentation order.
pub(crate) struct Scores {
    /// A score below 0 counts in bin 0, one of 100 or more in the last bin.
    hist: Vec<u64>,
    min: f64,
    /// The index of the first frame with `min`.
    at: i64,
    sum: f64,
    count: u64,
}

impl Scores {
    /// An empty run. [`HIST_BYTES`] are allocated: [`Error::LimitExceeded`] when the allocator
    /// refuses.
    pub(crate) fn new() -> Result<Scores, Error> {
        let mut hist = Vec::new();
        hist.try_reserve_exact(BINS)
            .map_err(|_| Error::LimitExceeded)?;
        hist.resize(BINS, 0);
        Ok(Scores {
            hist,
            min: 0.0,
            at: -1,
            sum: 0.0,
            count: 0,
        })
    }

    /// Adds the score of the next frame. A score that is not finite is [`Error::Malformed`]: no
    /// image pair has one, and a figure that is not a number cannot meet a floor, so it must not
    /// pass; the run is left as it was.
    pub(crate) fn push(&mut self, score: f64) -> Result<(), Error> {
        if !score.is_finite() {
            return Err(Error::Malformed);
        }
        let bin = hundredths(score).clamp(0, BINS as i64 - 1);
        let bin = usize::try_from(bin).unwrap_or(0);
        if let Some(c) = self.hist.get_mut(bin) {
            *c = c.saturating_add(1);
        }
        // A tie keeps the first frame.
        if self.count == 0 || score < self.min {
            self.min = score;
            self.at = i64::try_from(self.count).unwrap_or(i64::MAX);
        }
        self.sum += score;
        self.count = self.count.saturating_add(1);
        Ok(())
    }

    /// The figures of the scores pushed so far; the check passes when `min` and `p1` are at or
    /// above their [`FLOORS`], and never with no frame.
    pub(crate) fn finish(&self) -> Ssim {
        if self.count == 0 {
            return Ssim {
                check: Check {
                    ran: true,
                    pass: false,
                    summary: [0, -1],
                },
                p1: 0,
                mean: 0,
            };
        }
        let need = self.count.div_ceil(100);
        let mut cum = 0u64;
        let p1 = self
            .hist
            .iter()
            .position(|&c| {
                cum = cum.saturating_add(c);
                cum >= need
            })
            .and_then(|i| i64::try_from(i).ok())
            .unwrap_or(0);
        let min = hundredths(self.min);
        Ssim {
            check: Check {
                ran: true,
                pass: min >= FLOORS.min && p1 >= FLOORS.p1,
                summary: [min, self.at],
            },
            p1,
            mean: hundredths(self.sum / self.count as f64),
        }
    }
}

/// The luma plane of a frame: `h` rows of `w` samples, `stride` samples apart, of `depth` bits
/// (8 or 10).
pub(crate) struct Luma<'a, S> {
    pub(crate) plane: &'a [S],
    pub(crate) stride: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) depth: u32,
}

/// Row `y` of `p`: [`Error::SizeMismatch`] when the plane does not hold it.
fn row<'a, S>(p: &'a Luma<'_, S>, y: usize) -> Result<&'a [S], Error> {
    let start = y.checked_mul(p.stride).ok_or(Error::SizeMismatch)?;
    let end = start.checked_add(p.w).ok_or(Error::SizeMismatch)?;
    p.plane.get(start..end).ok_or(Error::SizeMismatch)
}

/// `d(f)` of one frame: `floor(4000 * sum / (W * H))` at 8 bits, `floor(1000 * sum / (W * H))` at
/// 10, where `sum` is the sum of `|copy - reference|` over the luma samples. The sum is a `u64`
/// that saturates and the scale is a checked multiplication, so no figure is ever wrapped. At
/// 8192x4320 and 10 bits `sum` is at most `8192 * 4320 * 1023` = 36 203 397 120, and
/// `1000 * sum` 36 203 397 120 000, far below 2^64 (about 1.8e19); even at 16 bits `sum` stays
/// below 2.4e12.
///
/// Errors: [`Error::SizeMismatch`] for planes of other sizes, or one that does not hold its
/// rows; [`Error::Unsupported`]`(`[`Feature::ChromaOrDepth`]`)` for depths that differ or are not
/// 8 or 10; [`Error::TooSmall`] for an empty plane; [`Error::LimitExceeded`] if a sum does not
/// fit; [`Error::Cancelled`], read once per row.
fn luma_diff<S: Copy + Into<u32>>(
    reference: &Luma<'_, S>,
    copy: &Luma<'_, S>,
    cancel: &AtomicBool,
) -> Result<i64, Error> {
    if (reference.w, reference.h) != (copy.w, copy.h) {
        return Err(Error::SizeMismatch);
    }
    let scale = match (reference.depth, copy.depth) {
        (8, 8) => 4000u64,
        (10, 10) => 1000,
        _ => return Err(Error::Unsupported(Feature::ChromaOrDepth)),
    };
    let (w, h) = (reference.w, reference.h);
    let n = w.checked_mul(h).ok_or(Error::LimitExceeded)?;
    if n == 0 {
        return Err(Error::TooSmall);
    }
    let mut sum = 0u64;
    for y in 0..h {
        boxes::check(cancel)?;
        let line = row(reference, y)?.iter().zip(row(copy, y)?);
        let part = line.fold(0u64, |s, (&r, &c)| {
            let (r, c): (u32, u32) = (r.into(), c.into());
            s.saturating_add(u64::from(r.abs_diff(c)))
        });
        sum = sum.saturating_add(part);
    }
    let n = u64::try_from(n).map_err(|_| Error::LimitExceeded)?;
    let d = sum.checked_mul(scale).ok_or(Error::LimitExceeded)? / n;
    i64::try_from(d).map_err(|_| Error::LimitExceeded)
}

/// The frame-to-frame steps of `d(f)` over the kept frames, in presentation order.
pub(crate) struct Temporal {
    last: Option<i64>,
    /// The frames added.
    frames: i64,
    /// The largest `|d(f) - d(f - 1)|` and the first `f` with it, -1 before the second frame.
    max: i64,
    at: i64,
}

impl Temporal {
    pub(crate) const fn new() -> Temporal {
        Temporal {
            last: None,
            frames: 0,
            max: 0,
            at: -1,
        }
    }

    /// Adds the next frame from its reference and copy luma. Errors are those of `d(f)`; the run
    /// is left as it was.
    pub(crate) fn push<S: Copy + Into<u32>>(
        &mut self,
        reference: &Luma<'_, S>,
        copy: &Luma<'_, S>,
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        self.add(luma_diff(reference, copy, cancel)?);
        Ok(())
    }

    /// Adds the figure `d` of the next frame.
    fn add(&mut self, d: i64) {
        if let Some(p) = self.last {
            let step = i64::try_from(d.abs_diff(p)).unwrap_or(i64::MAX);
            if self.at < 0 || step > self.max {
                self.max = step;
                self.at = self.frames;
            }
        }
        self.last = Some(d);
        self.frames = self.frames.saturating_add(1);
    }

    /// `reference.temporal`: `summary = [max step, its frame or -1 with one frame]`. It passes
    /// when the largest step is at most [`FLOORS`]`.temporal`, and never with no frame.
    pub(crate) fn finish(&self) -> Check {
        Check {
            ran: true,
            pass: self.frames > 0 && self.max <= FLOORS.temporal,
            summary: [self.max, self.at],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(scores: &[f64]) -> Ssim {
        let mut s = Scores::new().unwrap();
        for &x in scores {
            s.push(x).unwrap();
        }
        s.finish()
    }

    /// `n` scores of `rest`, with `low` at the front.
    fn with(low: &[f64], rest: f64, n: usize) -> Vec<f64> {
        let mut v = low.to_vec();
        v.resize(n, rest);
        v
    }

    #[test]
    fn floors_and_histogram_size() {
        assert_eq!(FLOORS.min, 6000);
        assert_eq!(FLOORS.p1, 7000);
        assert_eq!(FLOORS.temporal, 8000);
        assert_eq!(HIST_BYTES, 80_000);
        assert_eq!(Scores::new().unwrap().hist.len(), BINS);
    }

    #[test]
    fn no_frame_does_not_pass() {
        let r = run(&[]);
        assert_eq!((r.check.ran, r.check.pass), (true, false));
        assert_eq!(r.check.summary, [0, -1]);
        let t = Temporal::new().finish();
        assert_eq!((t.ran, t.pass, t.summary), (true, false, [0, -1]));
    }

    #[test]
    fn not_finite_is_an_error_and_changes_nothing() {
        let mut s = Scores::new().unwrap();
        s.push(80.0).unwrap();
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(s.push(x), Err(Error::Malformed));
        }
        let r = s.finish();
        assert_eq!(r.check.summary, [8000, 0]);
        assert_eq!((r.p1, r.mean, r.check.pass), (8000, 8000, true));
    }

    #[test]
    fn min_floor_boundary() {
        // 101 frames: p1 is the second lowest, 90.00.
        let at = run(&with(&[60.0], 90.0, 101));
        assert_eq!(at.check.summary, [6000, 0]);
        assert!(at.check.pass);
        let below = run(&with(&[59.995], 90.0, 101));
        assert_eq!(below.check.summary, [5999, 0]);
        assert!(!below.check.pass);
    }

    #[test]
    fn p1_floor_boundary() {
        let at = run(&with(&[70.0, 70.0], 90.0, 101));
        assert_eq!(at.p1, 7000);
        assert!(at.check.pass);
        let below = run(&with(&[69.995, 69.995], 90.0, 101));
        assert_eq!((below.p1, below.check.summary[0]), (6999, 6999));
        assert!(!below.check.pass);
        // One frame at 65.00 is below the floor of p1, which skips it, and above that of min.
        let min_only = run(&with(&[65.0], 90.0, 101));
        assert_eq!((min_only.p1, min_only.check.pass), (9000, true));
    }

    #[test]
    fn p1_needs_ceil_n_over_100_frames() {
        // One low score of 10.00 and the rest 90.00: p1 is 10.00 while one frame is enough
        // (N up to 100), 90.00 from N = 101 (two frames), and with two low scores at N = 200.
        let p1 = |low: &[f64], n: usize| run(&with(low, 90.0, n)).p1;
        assert_eq!(run(&[10.0]).p1, 1000);
        assert_eq!(p1(&[10.0], 99), 1000);
        assert_eq!(p1(&[10.0], 100), 1000);
        assert_eq!(p1(&[10.0], 101), 9000);
        assert_eq!(p1(&[10.0], 200), 9000);
        assert_eq!(p1(&[10.0, 10.0], 200), 1000);
        assert_eq!(p1(&[10.0, 10.0], 201), 9000);
    }

    #[test]
    fn bin_edges_and_clamps() {
        assert_eq!(run(&[0.5]).p1, 50);
        assert_eq!(run(&[99.995]).p1, 9999);
        // 100 and more go in the last bin; the figures stay exact.
        let r = run(&[100.0]);
        assert_eq!((r.p1, r.mean), (9999, 10_000));
        assert_eq!(r.check.summary, [10_000, 0]);
        assert_eq!(run(&[250.0]).p1, 9999);
        // Below 0 goes in bin 0, and the figure is floor(100 * score), so it rounds down.
        let r = run(&[-0.001]);
        assert_eq!((r.p1, r.mean, r.check.summary), (0, -1, [-1, 0]));
        let r = run(&[-3.0, 80.0]);
        assert_eq!((r.p1, r.mean, r.check.summary), (0, 3850, [-300, 0]));
        assert!(!r.check.pass);
    }

    #[test]
    fn mean_is_exact_and_floored() {
        assert_eq!(run(&[50.0, 51.0]).mean, 5050);
        assert_eq!(run(&[50.0, 50.005]).mean, 5000);
    }

    #[test]
    fn a_tie_takes_the_first_frame() {
        let r = run(&[80.0, 70.0, 70.0, 90.0]);
        assert_eq!(r.check.summary, [7000, 1]);
        // Only a smaller score moves the index, also within one bin.
        let r = run(&[80.0, 79.999, 79.999, 79.998]);
        assert_eq!(r.check.summary, [7999, 3]);
    }

    fn luma<S>(plane: &[S], w: usize, h: usize, depth: u32) -> Luma<'_, S> {
        Luma {
            plane,
            stride: w,
            w,
            h,
            depth,
        }
    }

    fn diff<S: Copy + Into<u32>>(a: &Luma<'_, S>, b: &Luma<'_, S>) -> Result<i64, Error> {
        luma_diff(a, b, &AtomicBool::new(false))
    }

    /// An 8x8 luma plane of 10 bits.
    fn l10(plane: &[u16]) -> Luma<'_, u16> {
        luma(plane, 8, 8, 10)
    }

    #[test]
    fn d_scales_with_the_depth() {
        // A difference of 1 everywhere is 4000 at 8 bits and 1000 at 10 bits: 4 code values at
        // 10 bits are the 1 of 8 bits.
        let (a8, b8) = (vec![10u8; 64], vec![11u8; 64]);
        assert_eq!(diff(&luma(&a8, 8, 8, 8), &luma(&b8, 8, 8, 8)), Ok(4000));
        let (a10, b10, c10) = (vec![100u16; 64], vec![99u16; 64], vec![104u16; 64]);
        assert_eq!(diff(&l10(&a10), &l10(&b10)), Ok(1000));
        assert_eq!(diff(&l10(&a10), &l10(&c10)), Ok(4000));
        // The largest 10-bit difference.
        let (lo, hi) = (vec![0u16; 64], vec![1023u16; 64]);
        assert_eq!(diff(&l10(&lo), &l10(&hi)), Ok(1_023_000));
        // The figure is floored: a sum of 1 over 64 samples is 15.6 at 10 bits.
        let five = vec![5u16; 64];
        let mut one = five.clone();
        one[3] = 6;
        assert_eq!(diff(&l10(&five), &l10(&one)), Ok(15));
    }

    #[test]
    fn d_reads_rows_by_stride() {
        // A 2x2 picture in planes of stride 3: the padding is not read.
        let a = [1u8, 1, 99, 1, 1, 99];
        let b = [2u8, 2, 0, 2, 2, 0];
        let (mut la, mut lb) = (luma(&a, 2, 2, 8), luma(&b, 2, 2, 8));
        la.stride = 3;
        lb.stride = 3;
        assert_eq!(diff(&la, &lb), Ok(4000));
    }

    #[test]
    fn d_refuses_what_does_not_match() {
        let (a, b) = (vec![0u8; 64], vec![0u8; 72]);
        let wide = Err(Error::SizeMismatch);
        assert_eq!(diff(&luma(&a, 8, 8, 8), &luma(&b, 9, 8, 8)), wide);
        assert_eq!(diff(&luma(&a, 8, 8, 8), &luma(&b, 8, 9, 8)), wide);
        let depth = Err(Error::Unsupported(Feature::ChromaOrDepth));
        assert_eq!(diff(&luma(&a, 8, 8, 8), &luma(&a, 8, 8, 10)), depth);
        assert_eq!(diff(&luma(&a, 8, 8, 9), &luma(&a, 8, 8, 9)), depth);
        // A plane too short for its rows, and an empty one.
        assert_eq!(diff(&luma(&a, 8, 8, 8), &luma(&a[..60], 8, 8, 8)), wide);
        assert_eq!(
            diff(&luma(&a, 0, 8, 8), &luma(&a, 0, 8, 8)),
            Err(Error::TooSmall)
        );
        let stop = AtomicBool::new(true);
        let l = luma(&a, 8, 8, 8);
        assert_eq!(luma_diff(&l, &l, &stop), Err(Error::Cancelled));
    }

    #[test]
    fn temporal_steps_and_floor() {
        let run = |ds: &[i64]| {
            let mut t = Temporal::new();
            for &d in ds {
                t.add(d);
            }
            t.finish()
        };
        // One frame: no step, -1, and it passes.
        let one = run(&[5000]);
        assert_eq!((one.pass, one.summary), (true, [0, -1]));
        // A step of exactly T passes, one above fails; the first frame of the maximum is named.
        let at = run(&[0, 0, 8000, 8000, 0, 8000]);
        assert_eq!((at.pass, at.summary), (true, [8000, 2]));
        let above = run(&[0, 0, 8001]);
        assert_eq!((above.pass, above.summary), (false, [8001, 2]));
        // A step down counts the same.
        let down = run(&[9000, 999]);
        assert_eq!((down.pass, down.summary), (false, [8001, 1]));
        // Equal frames: the first step is the maximum.
        assert_eq!(run(&[7, 7, 7]).summary, [0, 1]);
    }

    #[test]
    fn a_quality_step_above_t() {
        // Frame 1 is as good as frame 0; frame 2 is 9 code values (10 bit) off, a step of 9000.
        let go = AtomicBool::new(false);
        let r = vec![500u16; 64];
        let (same, off) = (r.clone(), vec![509u16; 64]);
        let mut t = Temporal::new();
        for c in [&r, &same, &off] {
            t.push(&l10(&r), &l10(c), &go).unwrap();
        }
        let c = t.finish();
        assert_eq!((c.pass, c.summary), (false, [9000, 2]));
        // A mismatched frame is an error and is not counted.
        let short = vec![0u16; 63];
        let bad = t.push(&l10(&r), &l10(&short), &go);
        assert_eq!(bad, Err(Error::SizeMismatch));
        assert_eq!(t.finish(), c);
    }
}
