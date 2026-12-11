//! The end of the source (`docs/rate.md`).

use crate::{Error, Feature};

/// The end of the source, `p_end = p0 + D_src` in ticks: the smallest `pts` plus the sum of the
/// video sample durations. `samples` are `(dts, composition offset, duration)` in decode order.
///
/// Errors: `Unsupported(Timing)` for `ts = 0`, a `pts` outside `i64`, `p_end` before the last
/// `pts`, or `p_end <= 0` without an edit list; `Unsupported(VideoTrackCount)` for no samples.
pub fn end(
    samples: impl IntoIterator<Item = (i128, i64, u32)>,
    ts: u32,
    edit_list: bool,
) -> Result<i128, Error> {
    let timing = Error::Unsupported(Feature::Timing);
    if ts == 0 {
        return Err(timing);
    }
    let mut range: Option<(i128, i128)> = None;
    let mut duration: i128 = 0;
    for (dts, offset, dur) in samples {
        let pts = dts.checked_add(i128::from(offset)).ok_or(timing)?;
        if i64::try_from(pts).is_err() {
            return Err(timing);
        }
        range = Some(range.map_or((pts, pts), |(lo, hi)| (lo.min(pts), hi.max(pts))));
        duration = duration.checked_add(i128::from(dur)).ok_or(timing)?;
    }
    let (p0, last) = range.ok_or(Error::Unsupported(Feature::VideoTrackCount))?;
    let p_end = p0 + duration;
    if p_end < last || (!edit_list && p_end <= 0) {
        return Err(timing);
    }
    Ok(p_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Samples at `ts` 600 from `stts` deltas and `ctts` offsets, `dts` from 0.
    fn samples(stts: &[u32], ctts: &[i64]) -> Vec<(i128, i64, u32)> {
        let mut dts = 0;
        let mut out = Vec::new();
        for (&delta, &offset) in stts.iter().zip(ctts) {
            out.push((dts, offset, delta));
            dts += i128::from(delta);
        }
        out
    }

    #[test]
    fn end_of_source_vectors() {
        let timing = Err(Error::Unsupported(Feature::Timing));
        let end_of = |stts: &[u32], ctts: &[i64], edit| end(samples(stts, ctts), 600, edit);
        // Last duration 0, nominal, and out to the audio end.
        assert_eq!(end_of(&[10, 10, 0], &[0, 0, 0], false), Ok(20));
        assert_eq!(end_of(&[10, 10, 10], &[0, 0, 0], false), Ok(30));
        assert_eq!(end_of(&[10, 10, 50], &[0, 0, 0], false), Ok(70));
        // pts 0, 30, 15: p_end 25 < 30.
        assert_eq!(end_of(&[10, 5, 10], &[0, 20, 0], false), timing);
        assert_eq!(end_of(&[10, 5, 10], &[0, 20, 0], true), timing);
        // No reordering, unequal offsets: pts 0, 40, p_end 20 < 40.
        assert_eq!(end_of(&[10, 10], &[0, 30], false), timing);
        // A truncated GOP: pts 10, 20, 30, 40, 50, 70, p_end 60 < 70.
        let gop = [10, 10, 10, 10, 10, 0];
        assert_eq!(end_of(&gop, &[10, 10, 10, 10, 10, 20], false), timing);
        // pts -30, -20, p_end -10: Timing without an edit list, -10 with one.
        assert_eq!(end_of(&[10, 10], &[-30, -30], false), timing);
        assert_eq!(end_of(&[10, 10], &[-30, -30], true), Ok(-10));
    }

    #[test]
    fn end_errors() {
        let timing = Err(Error::Unsupported(Feature::Timing));
        assert_eq!(end([(0, 0, 10)], 0, true), timing);
        let empty = Err(Error::Unsupported(Feature::VideoTrackCount));
        assert_eq!(end([], 600, true), empty);
        let big = i128::from(i64::MAX);
        assert_eq!(end([(big, 1, 0)], 600, true), timing);
        assert_eq!(end([(big, 0, 0)], 600, true), Ok(big));
    }
}
