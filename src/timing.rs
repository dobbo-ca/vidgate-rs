//! The end of the source (`docs/rate.md`) and the timing checks of a copy against its source
//! (`docs/timing.md`): frame count, presentation times and durations, edit list and A/V offset.

use std::collections::VecDeque;
use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::{Edit, Movie, Sample, Track};

use crate::rate::{self, Classifier, Gaps, Keep, Order, RateClass};
use crate::{Check, Error, Feature, Limits, boxes};

const TIMING: Error = Error::Unsupported(Feature::Timing);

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
    if ts == 0 {
        return Err(TIMING);
    }
    let end = samples
        .into_iter()
        .try_fold(End::default(), |mut e, (dts, offset, dur)| {
            e.push(dts, offset, dur).map(|_| e)
        })?;
    end.finish(edit_list).map(|(_, p_end)| p_end)
}

/// [`end`], one sample at a time.
#[derive(Default)]
struct End {
    /// The smallest and the largest `pts`.
    range: Option<(i128, i128)>,
    duration: i128,
}

impl End {
    /// Adds a sample; returns its `pts`.
    fn push(&mut self, dts: i128, offset: i64, dur: u32) -> Result<i128, Error> {
        let pts = dts.checked_add(i128::from(offset)).ok_or(TIMING)?;
        if i64::try_from(pts).is_err() {
            return Err(TIMING);
        }
        self.range = Some(
            self.range
                .map_or((pts, pts), |(lo, hi)| (lo.min(pts), hi.max(pts))),
        );
        self.duration = self.duration.checked_add(i128::from(dur)).ok_or(TIMING)?;
        Ok(pts)
    }

    /// `(p0, p_end)`.
    fn finish(&self, edit_list: bool) -> Result<(i128, i128), Error> {
        let (p0, last) = self
            .range
            .ok_or(Error::Unsupported(Feature::VideoTrackCount))?;
        let p_end = p0.checked_add(self.duration).ok_or(TIMING)?;
        if p_end < last || (!edit_list && p_end <= 0) {
            return Err(TIMING);
        }
        Ok((p0, p_end))
    }
}

/// An empty edit of `e` ticks of the movie timescale `mvhd_ts`, in ticks of the track timescale
/// `ts`, rounded half up: `E' = (2 * E * ts + mvhd_ts) / (2 * mvhd_ts)`. The copy keeps the empty
/// edit and does not shift its media by it; `E'` is only the lead of the `sidx` earliest
/// presentation time (rate design section 7.3). 0 for `e = 0`; `Unsupported(Timing)` for `e > 0`
/// and `mvhd_ts = 0`.
pub(crate) fn lead(e: u64, ts: u32, mvhd_ts: u32) -> Result<i128, Error> {
    if e == 0 {
        return Ok(0);
    }
    if mvhd_ts == 0 {
        return Err(TIMING);
    }
    let m = i128::from(mvhd_ts);
    // Below 2^98: no overflow.
    Ok((2 * i128::from(e) * i128::from(ts) + m) / (2 * m))
}

/// The timing checks of a copy (`docs/timing.md`).
///
/// | Check | `summary[0]` | `summary[1]` |
/// |---|---|---|
/// | `frame_count` | expected kept frames K | copy video sample count |
/// | `pts` | bitmask of the failed rules | first failing copy decode index, or -1 |
/// | `edit_list` | bitmask of the failed rules | id of the first failing track, or 0 |
/// | `av_offset` | tracks compared | tracks failing |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timing {
    /// The rate figures of the source, as [`rate::plan`] gives them.
    pub rate: rate::Stats,
    /// The copy has exactly the kept frames.
    pub frame_count: Check,
    /// Presentation times and durations. Bits: 0 timescale; 1 `cts - pts_src` not constant or
    /// negative, or for an `av01` copy of a source with a lead, `S` other than `max(0, -p0)`;
    /// 2 decode times not strictly increasing; 3 `cts < dts`; 4 `av01` with `trun`
    /// flag 0x800 or `ctts`; 5 a duration; 6 `mdhd` duration not the sum of the durations;
    /// 7 a reorder deeper than 16 frames.
    pub pts: Check,
    /// Edit lists. Bits: 0 the empty edit (a copy track has one exactly when its source has a
    /// lead, with the same duration); 1 movie timescale; 2 a video media rate not 1;
    /// 3 the video edit count; 4 the shift `S` or the video `media_time`; 5 the video
    /// `segment_duration`; 6 the video `tkhd` duration; 7 the edit list of an audio, timed
    /// metadata or time code track.
    pub edit_list: Check,
    /// The first presented time of the video and of each source audio track.
    pub av_offset: Check,
}

pub(crate) const SKIPPED: Check = Check {
    ran: false,
    pass: false,
    summary: [0, 0],
};

/// The kept-frame ring: the copy's presentation order runs at most 16 frames behind its decode
/// order, and a duration needs the next kept frame.
const RING: usize = 18;

/// Checks the timing of `copy` against `source` (rate design sections 1 and 7.3). `opt_in` is
/// the full-frame-rate opt-in.
///
/// It walks the source video samples twice (the class and target, then the kept frames) and
/// the copy's once, and keeps no per-sample list. Memory: what isobmff-rs charges for the two
/// movies, two reorder heaps of 17 entries, the `s_max` window of 301 and a ring of 18 kept
/// `pts` (about 6 KiB), all within `limits.max_alloc`; the source and copy walks run side by
/// side and each gets half of what is left. The cancel flag is checked by every walk.
///
/// A copy that breaks a rule fails a [`Check`]; with no video track in the copy, `frame_count`
/// fails and the other checks do not run.
///
/// Errors, for the source: `Unsupported(Timing)` for a video timescale of 0, an empty edit
/// before an edit at a `media_time` above 0 on the video or an audio, timed metadata or time code
/// track, a video empty edit with a shift `S` above 0 (the copy would carry
/// `[(E, -1), (seg, S)]`; for an `av01` copy `S` is the source's `max(0, -p0)`), an empty edit
/// on any track in a movie of timescale 0, an `mdhd` timescale of 0 on a track that is not video,
/// and the [`end`] and [`rate::plan`] rules; `Unsupported(EditListRate)` for an edit of any track
/// with a media rate other than 1; `Unsupported(EditList)` for an edit list other than one
/// edit, or one empty edit and one edit, or for a track that is not video whose media ends at
/// least one movie tick before its edit; `Unsupported(VideoTrackCount)` for no video track or
/// no video samples. For either file: [`Error::Container`], [`Error::Malformed`] (the own reader
/// of the copy's fragments), [`Error::LimitExceeded`], [`Error::Cancelled`], [`Error::Io`].
pub fn check<S: Read + Seek, C: Read + Seek>(
    mut source: S,
    mut copy: C,
    opt_in: bool,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Timing, Error> {
    let mut budget = limits.max_alloc;
    let src = movie(&mut source, &mut budget, cancel)?;
    let video = src
        .video_track()
        .ok_or(Error::Unsupported(Feature::VideoTrackCount))?;
    let ts = video.timescale;
    if ts == 0 {
        return Err(TIMING);
    }
    if !src.tracks.iter().flat_map(|t| &t.edits).all(rate_one) {
        return Err(Error::Unsupported(Feature::EditListRate));
    }
    for t in &src.tracks {
        shape(&t.edits)?;
    }
    // An empty edit on any track in a movie of timescale 0 is `Timing` (`lead`), as in
    // `tracks::check`.
    for t in &src.tracks {
        let (e, last) = shape(&t.edits)?;
        // Only for its refusal of a movie timescale of 0.
        lead(e, t.timescale, src.timescale)?;
        if (t.id == video.id || is_copied(t)) && last.is_some_and(|l| l.media_time > 0) && e > 0 {
            return Err(TIMING);
        }
    }
    // An edit of any other track that its media does not fill, to a movie tick, is `EditList`.
    for t in src.tracks.iter().filter(|t| t.id != video.id) {
        // `filled` would pass a timescale of 0.
        if t.timescale == 0 {
            return Err(TIMING);
        }
        if !filled(t, src.timescale, &mut source, budget, cancel)? {
            return Err(Error::Unsupported(Feature::EditList));
        }
    }
    let (e_v, src_edit) = shape(&video.edits)?;

    // Pass 1: the end of the source, the class and the target.
    let tsi = i128::from(ts);
    let mut order = Order::new(&mut budget)?;
    let (p0, p_end, class) = pass1(
        video,
        &mut source,
        &mut order,
        src_edit.is_some(),
        budget,
        cancel,
    )?;
    let target = if opt_in { None } else { rate::target(class) };

    // Pass 2, side by side with the copy walk: the kept frames.
    let dst = movie(&mut copy, &mut budget, cancel)?;
    order.restart();
    let gaps = Gaps::new(tsi, &mut budget)?;
    rate::charge::<i128>(RING, &mut budget)?;
    let mut ring = VecDeque::new();
    ring.try_reserve_exact(RING)
        .map_err(|_| Error::LimitExceeded)?;
    let mut copy_order = Order::new(&mut budget)?;
    let iso = boxes::iso_limits(budget / 2);
    let mut kept = Kept {
        samples: video.samples(&mut source, &iso, cancel),
        order,
        keep: Keep::new(tsi, target, opt_in),
        gaps,
        ring,
        base: 0,
        count: 0,
        done: false,
    };
    let Some(cv) = dst.video_track() else {
        let rate = kept.finish(class, target)?;
        let frame_count = Check {
            ran: true,
            pass: false,
            summary: [int(rate.kept), 0],
        };
        return Ok(Timing {
            rate,
            frame_count,
            pts: SKIPPED,
            edit_list: SKIPPED,
            av_offset: SKIPPED,
        });
    };

    let mut pts = Fails::default();
    let mut ranks = Ranks::default();
    let mut ordered = true;
    // No overflow in i128 below: a `cts` or `q` is a u64 `dts` plus an i32 offset (below 2^65
    // in size), `sum` adds at most 2^64 u32 durations (below 2^96) and `p_end` is below 2^97.
    let (mut count, mut sum) = (0u64, 0i128);
    let (mut prev, mut min_cts): (Option<i128>, Option<i128>) = (None, None);
    for (i, s) in (0u64..).zip(cv.samples(&mut copy, &iso, cancel)) {
        let s = s.map_err(boxes::iso_err)?;
        let at = Some(int(i));
        let dts = i128::from(s.dts);
        let cts = dts + i128::from(s.cto);
        if prev.is_some_and(|p| dts <= p) {
            pts.fail(2, at);
        }
        if s.cto < 0 {
            pts.fail(3, at);
        }
        prev = Some(dts);
        min_cts = Some(min_cts.map_or(cts, |m| m.min(cts)));
        sum += i128::from(s.duration);
        if let Some(q) = kept.at(i)? {
            let want = match kept.at(i + 1)? {
                Some(next) => next - q,
                None => p_end - q,
            };
            if i128::from(s.duration) != want {
                pts.fail(5, at);
            }
        }
        if ordered {
            match copy_order.push(cts) {
                Ok(Some(c)) => ranks.compare(c, &mut kept, &mut pts, at)?,
                Ok(None) => {}
                Err(_) => {
                    ordered = false;
                    pts.fail(7, at);
                }
            }
        }
        kept.trim(if ordered {
            ranks.rank.min(i + 1)
        } else {
            i + 1
        });
        count = i + 1;
    }
    if ordered {
        let at = Some(int(count));
        while let Some(c) = copy_order.pop() {
            ranks.compare(c, &mut kept, &mut pts, at)?;
        }
    }
    let rate = kept.finish(class, target)?;
    if cv.timescale != ts {
        pts.fail(0, None);
    }
    let av1 = cv.entries.iter().any(|e| e.kind.0 == *b"av01");
    if av1
        && (cv.tables.iter().any(|(k, _)| k.0 == *b"ctts")
            || boxes::trun_cto(&mut copy, cv.id, dst.tail.map(|t| t.offset), cancel)?)
    {
        pts.fail(4, None);
    }
    if i128::from(cv.duration) != sum {
        pts.fail(6, None);
    }
    let frame_count = Check {
        ran: true,
        pass: count == rate.kept,
        summary: [int(rate.kept), int(count)],
    };

    // Edit lists (rate design section 7.3, gate check 2, and the audio edit rule).
    let mut ed = Fails::default();
    // The copy of a track has an empty edit exactly when its source has a lead, the same `E`.
    for t in &dst.tracks {
        let src_t = if t.id == cv.id {
            Some(video)
        } else {
            src.track(t.id)
        };
        let e = match src_t {
            Some(s) => shape(&s.edits)?.0,
            None => 0,
        };
        let got = t
            .edits
            .first()
            .filter(|c| c.media_time == -1)
            .map(|c| c.segment_duration);
        if got != (e > 0).then_some(e) {
            ed.fail(0, Some(i64::from(t.id)));
        }
    }
    if dst.timescale != src.timescale {
        ed.fail(1, None);
    }
    let vid = Some(i64::from(cv.id));
    if !cv.edits.iter().all(rate_one) {
        ed.fail(2, vid);
    }
    // The shift S: the copy presents the kept frames at `pts_src + S`. In i128 with `m` and `p0`
    // below 2^65: no overflow.
    let shift = min_cts.map(|m| m - p0);
    // A video lead before a shift: the copy would carry `[(E, -1), (seg, S)]`. Decided from the
    // source: an `av01` copy has `delta` 0, so `S` is `max(0, -p0)`, and a copy whose measured
    // shift differs fails `pts` bit 1. For another codec `delta` is unknown, so the measured `S`
    // decides.
    if e_v > 0 {
        match (av1.then_some((-p0).max(0)), shift) {
            (Some(w), _) if w > 0 => return Err(TIMING),
            (Some(w), Some(s)) if s != w => pts.fail(1, None),
            (None, Some(s)) if s > 0 => return Err(TIMING),
            _ => {}
        }
    }
    let want = if e_v > 0 {
        2
    } else {
        usize::from(src_edit.is_some() || shift.is_some_and(|s| s > 0))
    };
    if cv.edits.len() != want {
        ed.fail(3, vid);
    }
    if shift.is_some_and(|s| s < 0) {
        ed.fail(4, vid);
    }
    // The rate-1 edit: the only one, or the second after the empty edit.
    let rest = if e_v > 0 {
        cv.edits.get(1..)
    } else {
        Some(cv.edits.as_slice())
    };
    if let (Some([e]), Some(s)) = (rest, shift) {
        let mt_src = src_edit.map_or(0, |e| i128::from(e.media_time));
        // Two i64 values in i128: no overflow.
        if i128::from(e.media_time) - mt_src != s {
            ed.fail(4, vid);
        }
        let sd = match src_edit {
            Some(se) => Some(i128::from(se.segment_duration)),
            // `p_end` (above 0 without an edit list) rounded up into the movie timescale.
            None => p_end
                .checked_mul(i128::from(src.timescale))
                .and_then(|x| x.checked_add(tsi - 1))
                .map(|x| x / tsi),
        };
        if sd != Some(i128::from(e.segment_duration)) {
            ed.fail(5, vid);
        }
    }
    if src_edit.is_some()
        && boxes::tkhd_duration(&mut source, &video.tkhd)?
            != boxes::tkhd_duration(&mut copy, &cv.tkhd)?
    {
        ed.fail(6, vid);
    }
    for t in src.tracks.iter().filter(|t| is_copied(t)) {
        let Some(ct) = dst.track(t.id) else {
            continue;
        };
        if !edit_kept(&t.edits, &ct.edits)? {
            ed.fail(7, Some(i64::from(t.id)));
        }
    }

    // A/V offset: the first presented time of each track, after its edit list.
    let mut compared = 1;
    let mut failing = 0;
    let video_ok = min_cts.is_some_and(|c| offset((c, mt(cv)), (p0, mt(video))));
    if !video_ok {
        failing += 1;
    }
    for t in src.tracks.iter().filter(|t| is_audio(t)) {
        let Some(ps) = first_pts(t, &mut source, budget, cancel)? else {
            continue;
        };
        compared += 1;
        let pc = match dst.track(t.id) {
            Some(ct) => first_pts(ct, &mut copy, budget, cancel)?.map(|p| (p, mt(ct))),
            None => None,
        };
        let ok = pc.is_some_and(|pc| offset(pc, (ps, mt(t))));
        if !ok {
            failing += 1;
        }
    }

    Ok(Timing {
        rate,
        frame_count,
        pts: pts.check(-1),
        edit_list: ed.check(0),
        av_offset: Check {
            ran: true,
            pass: failing == 0,
            summary: [compared, failing],
        },
    })
}

/// Reads a movie, charging what isobmff-rs keeps to `budget`. Samples of more than twice the
/// file's bytes in all are `Malformed`: every later walk reads each sample, so samples that share
/// bytes would multiply its work.
pub(crate) fn movie<R: Read + Seek>(
    r: &mut R,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<Movie, Error> {
    let m = isobmff::read_movie(&mut *r, &boxes::iso_limits(*budget), cancel)
        .map_err(boxes::iso_err)?;
    *budget = budget
        .checked_sub(m.stats.alloc)
        .ok_or(Error::LimitExceeded)?;
    let mut left = boxes::len(r)?.saturating_mul(2);
    let iso = boxes::iso_limits(*budget);
    for t in &m.tracks {
        for s in t.samples(&mut *r, &iso, cancel) {
            // The walk that needs the sample reports its error.
            let Ok(s) = s else { break };
            left = left.checked_sub(s.range.length).ok_or(Error::Malformed)?;
        }
    }
    Ok(m)
}

/// Pass 1 of the source walk (rate design section 1): `(p0, p_end, class)` of the video track
/// `video` read from `r`, through `order`, which it leaves empty. `edit_list`: the source video
/// has an edit. The walk may use `budget` bytes. Errors: those of [`end`] and of the reorder.
pub(crate) fn pass1<R: Read + Seek>(
    video: &Track,
    r: &mut R,
    order: &mut Order,
    edit_list: bool,
    budget: usize,
    cancel: &AtomicBool,
) -> Result<(i128, i128, RateClass), Error> {
    let mut end = End::default();
    let mut classifier = Classifier::new(i128::from(video.timescale));
    let iso = boxes::iso_limits(budget);
    for s in video.samples(r, &iso, cancel) {
        let s = s.map_err(boxes::iso_err)?;
        let pts = end.push(i128::from(s.dts), i64::from(s.cto), s.duration)?;
        if let Some(p) = order.push(pts)? {
            classifier.push(p);
        }
    }
    while let Some(p) = order.pop() {
        classifier.push(p);
    }
    let (p0, p_end) = end.finish(edit_list)?;
    Ok((p0, p_end, classifier.finish()))
}

pub(crate) fn is_audio(t: &Track) -> bool {
    t.handler.0 == *b"soun"
}

/// A track the copy carries byte for byte after the video: audio, timed metadata (`meta`) or
/// time code (`tmcd`).
pub(crate) fn is_copied(t: &Track) -> bool {
    matches!(&t.handler.0, b"soun" | b"meta" | b"tmcd")
}

fn rate_one(e: &Edit) -> bool {
    (e.rate_integer, e.rate_fraction) == (1, 0)
}

/// The empty edit's duration (0 without one) and the edit of an edit list of the supported
/// shapes, `[]`, `[edit]` and `[empty, edit]`; `Unsupported(EditList)` for any other.
pub(crate) fn shape(edits: &[Edit]) -> Result<(u64, Option<Edit>), Error> {
    match edits {
        [] => Ok((0, None)),
        [e] if e.media_time >= 0 => Ok((0, Some(*e))),
        [empty, e] if empty.media_time == -1 && e.media_time >= 0 => {
            Ok((empty.segment_duration, Some(*e)))
        }
        _ => Err(Error::Unsupported(Feature::EditList)),
    }
}

/// The copy of a track that is not video has the edits of its source: none without one, else one
/// edit of rate 1 at the source's `media_time` with the source's `segment_duration` (0 stays 0),
/// after an empty edit of rate 1 with the source's duration when the source has a lead.
pub(crate) fn edit_kept(src: &[Edit], copy: &[Edit]) -> Result<bool, Error> {
    let (e, last) = shape(src)?;
    let same = |l: &Edit, c: &Edit| {
        rate_one(c) && c.media_time == l.media_time && c.segment_duration == l.segment_duration
    };
    Ok(match (last, copy) {
        (None, []) => true,
        (Some(l), [c]) if e == 0 => same(&l, c),
        (Some(l), [z, c]) if e > 0 => {
            rate_one(z) && z.media_time == -1 && z.segment_duration == e && same(&l, c)
        }
        _ => false,
    })
}

/// The media of `t` reaches the last movie tick of its edit: with `sum` the media from the edit's
/// `media_time` to the end of the last sample, `sum * mvhd_ts > (segment_duration - 1) * ts`.
/// True without an edit and for a `segment_duration` of 0, which runs to the end of the media.
fn filled<R: Read + Seek>(
    t: &Track,
    mvhd_ts: u32,
    r: &mut R,
    budget: usize,
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    let Some(e) = shape(&t.edits)?.1.filter(|e| e.segment_duration > 0) else {
        return Ok(true);
    };
    let mut end = 0i128;
    for s in t.samples(r, &boxes::iso_limits(budget), cancel) {
        let s = s.map_err(boxes::iso_err)?;
        end = i128::from(s.dts) + i128::from(s.duration);
    }
    // Each factor is below 2^65 and 2^32: no overflow.
    let sum = (end - i128::from(e.media_time)).max(0);
    Ok(sum * i128::from(mvhd_ts) > i128::from(e.segment_duration - 1) * i128::from(t.timescale))
}

/// The `media_time` of the last edit; 0 without edits.
fn mt(t: &Track) -> i128 {
    t.edits.last().map_or(0, |e| i128::from(e.media_time))
}

/// The `pts` of the first sample in decode order.
fn first_pts<R: Read + Seek>(
    t: &Track,
    r: &mut R,
    budget: usize,
    cancel: &AtomicBool,
) -> Result<Option<i128>, Error> {
    let iso = boxes::iso_limits(budget);
    let first = t
        .samples(r, &iso, cancel)
        .next()
        .transpose()
        .map_err(boxes::iso_err)?;
    Ok(first.map(|s| i128::from(s.dts) + i128::from(s.cto)))
}

/// The A/V offset rule (rate design section 7.3) for a track with first presented time `P` and
/// last edit `media_time` `mt`, `(P, mt)` in the copy and in the source: `P_c - mt_c = P_s - mt_s`.
/// The copy keeps the source's empty edit (an edit-list check), so the lead is the same in both.
fn offset(copy: (i128, i128), src: (i128, i128)) -> bool {
    // Values below 2^66: no overflow.
    copy.0 - copy.1 == src.0 - src.1
}

/// A count as a summary number.
pub(crate) fn int(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The failed rules of a check, and where the first failure was.
#[derive(Default)]
pub(crate) struct Fails {
    bits: i64,
    at: Option<i64>,
}

impl Fails {
    pub(crate) fn fail(&mut self, bit: u32, at: Option<i64>) {
        self.bits |= 1 << bit;
        self.at = self.at.or(at);
    }

    pub(crate) fn check(&self, none: i64) -> Check {
        Check {
            ran: true,
            pass: self.bits == 0,
            summary: [self.bits, self.at.unwrap_or(none)],
        }
    }
}

/// The source's kept frames in presentation order, streamed: the second source walk through
/// [`Order`], [`Keep`] and [`Gaps`]. The frames the copy walk may still compare stay in `ring`.
struct Kept<I> {
    samples: I,
    order: Order,
    keep: Keep,
    gaps: Gaps,
    /// Kept frames from rank `base` on.
    ring: VecDeque<i128>,
    base: u64,
    /// Kept frames pulled.
    count: u64,
    done: bool,
}

impl<I: Iterator<Item = Result<Sample, isobmff::Error>>> Kept<I> {
    /// The next kept frame.
    fn pull(&mut self) -> Result<Option<i128>, Error> {
        while !self.done {
            let decided = match self.samples.next() {
                Some(s) => {
                    let s = s.map_err(boxes::iso_err)?;
                    // A u64 plus an i32 in i128: no overflow.
                    let pts = i128::from(s.dts) + i128::from(s.cto);
                    self.order.push(pts)?.and_then(|p| self.keep.push(p))
                }
                None => match self.order.pop() {
                    Some(p) => self.keep.push(p),
                    None => {
                        self.done = true;
                        self.keep.finish()
                    }
                },
            };
            if let Some((q, true)) = decided {
                self.gaps.push(q);
                self.count += 1;
                return Ok(Some(q));
            }
        }
        Ok(None)
    }

    /// The kept frame of presentation rank `rank`; `None` past the last one.
    fn at(&mut self, rank: u64) -> Result<Option<i128>, Error> {
        while self.count <= rank {
            match self.pull()? {
                Some(q) => self.ring.push_back(q),
                None => break,
            }
        }
        let i = rank
            .checked_sub(self.base)
            .and_then(|i| usize::try_from(i).ok());
        Ok(i.and_then(|i| self.ring.get(i)).copied())
    }

    /// Drops the frames below rank `below` from the ring.
    fn trim(&mut self, below: u64) {
        while self.base < below && self.ring.pop_front().is_some() {
            self.base += 1;
        }
    }

    /// Pulls the rest and gives the rate figures.
    fn finish(
        mut self,
        class: RateClass,
        target: Option<(u32, u32)>,
    ) -> Result<rate::Stats, Error> {
        while self.pull()?.is_some() {}
        let (g_min, s_max) = self.gaps.finish();
        Ok(rate::Stats {
            class,
            target,
            kept: self.count,
            short_gap: self.keep.short_gap,
            g_min,
            s_max,
        })
    }
}

/// The copy's `cts` in presentation order against the kept frames: `cts - q` must be one value
/// `c0 >= 0` (rate design section 7.3, gate check 1).
#[derive(Default)]
struct Ranks {
    rank: u64,
    c0: Option<i128>,
}

impl Ranks {
    fn compare<I: Iterator<Item = Result<Sample, isobmff::Error>>>(
        &mut self,
        c: i128,
        kept: &mut Kept<I>,
        pts: &mut Fails,
        at: Option<i64>,
    ) -> Result<(), Error> {
        if let Some(q) = kept.at(self.rank)? {
            // Each a u64 plus an i32 in i128: no overflow.
            let d = c - q;
            let c0 = *self.c0.get_or_insert(d);
            if d != c0 || c0 < 0 {
                pts.fail(1, at);
            }
        }
        self.rank += 1;
        Ok(())
    }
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

    // The timing checks: the vectors of rate design section 7.3 and the section 2.6 rows E1,
    // E8, E10 and E13 as files.

    use crate::boxes::build::{
        RATE1 as R1, Timed, be, bx, entry, fbx, frag, head, mp4a, mvex, mvhd, trak_timed,
    };
    use std::io::Cursor;

    const L: Limits = Limits::new(64 << 20);

    static GO: AtomicBool = AtomicBool::new(false);

    type Edits<'a> = &'a [(u32, i32, u32)];

    fn go(src: &[u8], copy: &[u8], opt_in: bool) -> Result<Timing, Error> {
        check(Cursor::new(src), Cursor::new(copy), opt_in, &L, &GO)
    }

    fn all_pass(t: &Timing) -> bool {
        [t.frame_count, t.pts, t.edit_list, t.av_offset]
            .iter()
            .all(|c| c.ran && c.pass)
    }

    /// Video track 1 (`hvc1`) with its samples in `moov`.
    fn video(ts: u32, stts: &[u32], ctts: Option<&[i32]>) -> Timed {
        Timed {
            id: 1,
            handler: *b"vide",
            entry: entry(b"hvc1", &[]),
            ts,
            edits: Vec::new(),
            stts: stts.to_vec(),
            ctts: ctts.map(<[i32]>::to_vec),
            tkhd: 0,
            mdhd: None,
            size: 1,
        }
    }

    /// Audio track 2 (`mp4a`): 3 samples of 1024 from 0.
    fn audio(ts: u32, edits: Edits) -> Timed {
        Timed {
            id: 2,
            handler: *b"soun",
            entry: mp4a(),
            ts,
            edits: edits.to_vec(),
            stts: vec![1024; 3],
            ctts: None,
            tkhd: 0,
            mdhd: None,
            size: 1,
        }
    }

    /// `t` with its samples in fragments and an `mdhd` duration of `mdhd`.
    fn frag_track(mut t: Timed, mdhd: u32) -> Timed {
        t.stts.clear();
        t.ctts = None;
        t.mdhd = Some(mdhd);
        t
    }

    /// The fragment of track `id` from decode time `start`: `durs`, and `ctos` in a version 1
    /// `trun` with flag 0x800, or no offsets.
    fn run(id: u32, start: u64, durs: &[u32], ctos: Option<&[i32]>) -> Vec<u8> {
        let n = u32::try_from(durs.len()).unwrap();
        match ctos {
            Some(c) => {
                let recs: Vec<u32> = durs
                    .iter()
                    .zip(c)
                    .flat_map(|(&d, &o)| [d, 1, u32::from_be_bytes(o.to_be_bytes())])
                    .collect();
                frag(id, start, 0x0100_0B00, &recs, n)
            }
            None => {
                let recs: Vec<u32> = durs.iter().flat_map(|&d| [d, 1]).collect();
                frag(id, start, 0x300, &recs, n)
            }
        }
    }

    /// `head`, then `moov` (movie timescale `mvhd_ts`, the tracks, `mvex` when there are
    /// fragments), then the fragments.
    fn file(mvhd_ts: u32, tracks: &[&Timed], frags: &[Vec<u8>]) -> Vec<u8> {
        let mut moov = vec![mvhd(mvhd_ts)];
        moov.extend(tracks.iter().map(|&t| trak_timed(t)));
        if !frags.is_empty() {
            let ids: Vec<u32> = tracks.iter().map(|t| t.id).collect();
            moov.push(mvex(&ids));
        }
        [head(256), bx(b"moov", &moov.concat()), frags.concat()].concat()
    }

    /// The source of the rate design section 7.3 vector: `ts` 600, `stts` and `ctts` 10 (`pts`
    /// 10 to 50, `p_end` 60).
    fn v_source(mvhd_ts: u32, edits: Edits, tkhd: u32) -> Vec<u8> {
        let mut t = video(600, &[10; 5], Some(&[10; 5][..]));
        t.edits = edits.to_vec();
        t.tkhd = tkhd;
        file(mvhd_ts, &[&t], &[])
    }

    /// The composition offsets of the section 7.3 vector copy: `dts` 0, 10, 20, 30, 40 and `cts`
    /// 20, 60, 40, 30, 50.
    const CTOS: [i32; 5] = [20, 50, 20, 0, 10];

    /// The section 7.3 vector copy track: `hvc1` at `ts` 600, fragmented, `mdhd` 50.
    fn v_track(edits: Edits, tkhd: u32) -> Timed {
        let mut t = frag_track(video(600, &[], None), 50);
        t.edits = edits.to_vec();
        t.tkhd = tkhd;
        t
    }

    fn v_copy(mvhd_ts: u32, t: &Timed, start: u64, durs: &[u32], ctos: &[i32]) -> Vec<u8> {
        file(mvhd_ts, &[t], &[run(t.id, start, durs, Some(ctos))])
    }

    #[test]
    fn section_7_3_vector() {
        let src = v_source(600, &[], 0);
        let copy = v_copy(600, &v_track(&[(60, 10, R1)], 0), 0, &[10; 5], &CTOS);
        let t = go(&src, &copy, true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        assert_eq!(t.rate.kept, 5);
        assert_eq!(t.frame_count.summary, [5, 5]);
        assert_eq!(t.pts.summary, [0, -1]);
        assert_eq!(t.edit_list.summary, [0, 0]);
        assert_eq!(t.av_offset.summary, [1, 0]);
        // No edit, but S = 10 needs one.
        let copy = v_copy(600, &v_track(&[], 0), 0, &[10; 5], &CTOS);
        let t = go(&src, &copy, true).unwrap();
        assert_eq!(t.edit_list.summary, [1 << 3, 1]);
        // At mvhd_ts 1000 the edit is 100; 99 and 101 fail.
        let src = v_source(1000, &[], 0);
        let edit = |sd| v_copy(1000, &v_track(&[(sd, 10, R1)], 0), 0, &[10; 5], &CTOS);
        let t = go(&src, &edit(100), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        for sd in [99, 101] {
            let t = go(&src, &edit(sd), true).unwrap();
            assert_eq!(t.edit_list.summary, [1 << 5, 1]);
        }
    }

    /// The copy of the empty-edit vector: `dts` from `start`, at `mvhd_ts` 1000.
    fn shifted(start: u64, edits: Edits, tkhd: u32) -> Vec<u8> {
        v_copy(1000, &v_track(edits, tkhd), start, &[10; 5], &CTOS)
    }

    /// The copy of the empty-edit vector with no shift (`delta` 0, S 0, `cts` = `pts_src`): `dts`
    /// 10 to 50, at `mvhd_ts` 1000.
    fn unshifted(edits: Edits, tkhd: u32) -> Vec<u8> {
        v_copy(1000, &v_track(edits, tkhd), 10, &[10; 5], &[0; 5])
    }

    /// An `av01` copy of `t` (no composition offsets, `cts` = `dts`) from decode time `start`.
    fn av1_copy(mvhd_ts: u32, mut t: Timed, start: u64) -> Vec<u8> {
        t.entry = entry(b"av01", &[]);
        file(mvhd_ts, &[&t], &[run(t.id, start, &[10; 5], None)])
    }

    #[test]
    fn empty_edit_is_kept() {
        // Source [empty 26, (100, 0)]: the copy keeps both, the media is not shifted, tkhd 126.
        let src = v_source(1000, &[(26, -1, R1), (100, 0, R1)], 126);
        let t = go(&src, &unshifted(&[(26, -1, R1), (100, 0, R1)], 126), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        assert_eq!(t.edit_list.summary, [0, 0]);
        // No empty edit in the copy: bit 0 and the edit count.
        let t = go(&src, &unshifted(&[(100, 0, R1)], 126), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 | (1 << 3), 1]);
        // E off by 1.
        for e in [25, 27] {
            let t = go(&src, &unshifted(&[(e, -1, R1), (100, 0, R1)], 126), true).unwrap();
            assert_eq!(t.edit_list.summary, [1, 1]);
        }
        // The old segment_duration, seg + E.
        let t = go(&src, &unshifted(&[(26, -1, R1), (126, 0, R1)], 126), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 << 5, 1]);
        // segment_duration off by 1 after the empty edit.
        for sd in [99, 101] {
            let t = go(&src, &unshifted(&[(26, -1, R1), (sd, 0, R1)], 126), true).unwrap();
            assert_eq!(t.edit_list.summary, [1 << 5, 1]);
        }
        // media_time off by 1.
        let t = go(&src, &unshifted(&[(26, -1, R1), (100, 1, R1)], 126), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 << 4, 1]);
        assert_eq!(t.av_offset.summary, [1, 1]);
        // A rate other than 1 on the empty edit.
        let t = go(
            &src,
            &unshifted(&[(26, -1, 0x2_0000), (100, 0, R1)], 126),
            true,
        )
        .unwrap();
        assert_eq!(t.edit_list.summary, [1 << 2, 1]);
        // An `av01` copy with the samples shifted by E' = 16 (the old shape): S would be 0, so
        // the copy fails (`pts` bit 1), and the edit with it unless its `media_time` matches.
        for mt in [0, 16] {
            let copy = av1_copy(1000, v_track(&[(26, -1, R1), (100, mt, R1)], 126), 26);
            let t = go(&src, &copy, true).unwrap();
            assert_eq!(t.pts.summary, [1 << 1, -1]);
            assert_eq!(
                t.edit_list.summary,
                if mt == 0 { [1 << 4, 1] } else { [0, 0] }
            );
        }
        // A source with p0 < 0 (pts -10 to 30) and a lead, copied as `av01`, has S = 10 > 0:
        // refused.
        let mut v = video(600, &[10; 5], Some(&[-10; 5][..]));
        v.edits = vec![(26, -1, R1), (100, 0, R1)];
        v.tkhd = 126;
        let neg = file(1000, &[&v], &[]);
        let copy = av1_copy(1000, v_track(&[(26, -1, R1), (100, 10, R1)], 126), 0);
        assert_eq!(go(&neg, &copy, true), Err(TIMING));
        // An empty edit in the copy when the source has none, or has one of 0.
        let none = v_source(1000, &[], 0);
        let t = go(&none, &unshifted(&[(26, -1, R1), (100, 0, R1)], 126), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 | (1 << 3), 1]);
        let zero = v_source(1000, &[(0, -1, R1), (100, 0, R1)], 100);
        let t = go(&zero, &unshifted(&[(100, 0, R1)], 100), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        let t = go(&zero, &unshifted(&[(0, -1, R1), (100, 0, R1)], 100), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 | (1 << 3), 1]);
    }

    #[test]
    fn empty_edit_with_media_time() {
        let copy = shifted(16, &[(126, 10, R1)], 126);
        let src = v_source(1000, &[(26, -1, R1), (100, 5, R1)], 126);
        assert_eq!(go(&src, &copy, true), Err(TIMING));
        // A video lead with S = 10: the copy would be [(26, -1), (100, 10)].
        let src = v_source(1000, &[(26, -1, R1), (100, 0, R1)], 126);
        let copy = shifted(0, &[(26, -1, R1), (100, 10, R1)], 126);
        assert_eq!(go(&src, &copy, true), Err(TIMING));
        // E = 0: no lead, the edit copied with media_time 5 + S.
        let src = v_source(1000, &[(0, -1, R1), (100, 5, R1)], 100);
        let t = go(&src, &shifted(0, &[(100, 15, R1)], 100), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
    }

    #[test]
    fn empty_edit_in_a_finer_timescale() {
        // E = 5 at mvhd_ts 1000 and ts 100 (E' = 1 for the sidx): kept as 5, the media not shifted.
        let mut v = video(100, &[10; 5], Some(&[10; 5][..]));
        v.edits = vec![(5, -1, R1), (600, 0, R1)];
        v.tkhd = 605;
        let src = file(1000, &[&v], &[]);
        let mut c = v_track(&[(5, -1, R1), (600, 0, R1)], 605);
        c.ts = 100;
        let t = go(&src, &v_copy(1000, &c, 10, &[10; 5], &[0; 5]), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        // An `av01` copy moved by E' = 1 (the old shape): `pts` bit 1 and the edit `media_time`.
        let t = go(&src, &av1_copy(1000, c, 11), true).unwrap();
        assert_eq!(t.pts.summary, [1 << 1, -1]);
        assert_eq!(t.edit_list.summary, [1 << 4, 1]);
    }

    /// A source with the section 7.3 vector video and the audio track `a`.
    fn av_source(mvhd_ts: u32, a: &Timed) -> Vec<u8> {
        let v = video(600, &[10; 5], Some(&[10; 5][..]));
        file(mvhd_ts, &[&v, a], &[])
    }

    /// A copy with the section 7.3 vector video (edit `(sd, 10)`) and the audio track `a` from
    /// `start`.
    fn with_audio(mvhd_ts: u32, sd: u32, a: &Timed, start: u64) -> Vec<u8> {
        let v = v_track(&[(sd, 10, R1)], 0);
        let a = frag_track(a.clone(), 3072);
        let frags = [
            run(1, 0, &[10; 5], Some(&CTOS[..])),
            run(2, start, &[1024; 3], None),
        ];
        file(mvhd_ts, &[&v, &a], &frags)
    }

    #[test]
    fn audio_edits_and_offsets() {
        // AAC priming after an empty edit is refused.
        let src = av_source(1000, &audio(48000, &[(26, -1, R1), (0, 1024, R1)]));
        let copy = with_audio(1000, 100, &audio(48000, &[(26, -1, R1), (0, 1024, R1)]), 0);
        assert_eq!(go(&src, &copy, true), Err(TIMING));
        // The offset edit alone is copied as is.
        let a = audio(48000, &[(0, 1024, R1)]);
        let src = av_source(600, &a);
        let t = go(&src, &with_audio(600, 60, &a, 0), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        assert_eq!(t.av_offset.summary, [2, 0]);
        let other = audio(48000, &[(500, 1024, R1)]);
        let t = go(&src, &with_audio(600, 60, &other, 0), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 << 7, 2]);
        // No copy audio.
        let copy = v_copy(600, &v_track(&[(60, 10, R1)], 0), 0, &[10; 5], &CTOS);
        let t = go(&src, &copy, true).unwrap();
        assert_eq!(t.av_offset.summary, [2, 1]);
        assert!(t.edit_list.pass);
        // 44.1 kHz after an empty edit of 26: the copy keeps it and does not shift the media; a
        // shift of 1147 (the old shape) or no empty edit fails.
        let src = av_source(1000, &audio(44100, &[(26, -1, R1), (0, 0, R1)]));
        let a = audio(44100, &[(26, -1, R1), (0, 0, R1)]);
        let t = go(&src, &with_audio(1000, 100, &a, 0), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        let t = go(&src, &with_audio(1000, 100, &a, 1147), true).unwrap();
        assert_eq!(t.av_offset.summary, [2, 1]);
        let bare = audio(44100, &[(0, 0, R1)]);
        let t = go(&src, &with_audio(1000, 100, &bare, 0), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 | (1 << 7), 2]);
    }

    #[test]
    fn audio_edit_lengths() {
        // 2048 ticks of media after the priming are 25.6 ticks at 600.
        let src = |sd| av_source(600, &audio(48000, &[(sd, 1024, R1)]));
        let copy = |sd| with_audio(600, 60, &audio(48000, &[(sd, 1024, R1)]), 0);
        // An end trim, and the media rounded up; a copy edit of another length fails.
        for sd in [20, 26] {
            let t = go(&src(sd), &copy(sd), true).unwrap();
            assert!(all_pass(&t), "{t:?}");
            for other in [0, sd - 1, sd + 1] {
                let t = go(&src(sd), &copy(other), true).unwrap();
                assert_eq!(t.edit_list.summary, [1 << 7, 2]);
            }
        }
        // The media ends a tick before the edit: an error before the copy is read.
        let short = Err(Error::Unsupported(Feature::EditList));
        assert_eq!(go(&src(27), &[0; 16], true), short);
        let text = Timed {
            handler: *b"text",
            ..audio(48000, &[(27, 1024, R1)])
        };
        assert_eq!(go(&av_source(600, &text), &[0; 16], true), short);
        // After an empty edit of 26 the copy keeps it and the edit's length (50, not 76).
        let src = av_source(1000, &audio(48000, &[(26, -1, R1), (50, 0, R1)]));
        let copy = |edits: Edits| with_audio(1000, 100, &audio(48000, edits), 0);
        let t = go(&src, &copy(&[(26, -1, R1), (50, 0, R1)]), true).unwrap();
        assert!(all_pass(&t), "{t:?}");
        let t = go(&src, &copy(&[(26, -1, R1), (76, 0, R1)]), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 << 7, 2]);
        let t = go(&src, &copy(&[(50, 0, R1)]), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 | (1 << 7), 2]);
        let t = go(&src, &copy(&[(25, -1, R1), (50, 0, R1)]), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 | (1 << 7), 2]);
    }

    /// Track 2 of handler `handler` (`meta` or `tmcd`) with one entry: the samples and the
    /// timescale `ts` of [`audio`].
    fn copied(handler: &[u8; 4], ts: u32, edits: Edits) -> Timed {
        let kind = if handler == b"meta" { b"mebx" } else { b"tmcd" };
        Timed {
            handler: *handler,
            entry: bx(kind, &[0, 0, 0, 0, 0, 0, 0, 1]),
            ..audio(ts, edits)
        }
    }

    #[test]
    fn timed_metadata_and_time_code_edits() {
        for handler in [b"meta", b"tmcd"] {
            let track = |edits: Edits| copied(handler, 48000, edits);
            // An empty edit before an edit past media time 0 is refused, as for audio.
            let led = av_source(1000, &track(&[(26, -1, R1), (0, 1024, R1)]));
            assert_eq!(go(&led, &[0; 16], true), Err(TIMING));
            // The copy keeps the edit of the source, and its length.
            let src = av_source(600, &track(&[(20, 1024, R1)]));
            let copy = |sd| with_audio(600, 60, &track(&[(sd, 1024, R1)]), 0);
            let t = go(&src, &copy(20), true).unwrap();
            assert!(all_pass(&t), "{t:?}");
            for other in [0, 19, 21] {
                let t = go(&src, &copy(other), true).unwrap();
                assert_eq!(t.edit_list.summary, [1 << 7, 2]);
            }
        }
    }

    #[test]
    fn mdhd_timescale_of_0_on_a_track_that_is_not_video() {
        let zero = |t: Timed| av_source(600, &Timed { ts: 0, ..t });
        let tracks = [
            audio(48000, &[]),
            copied(b"meta", 48000, &[]),
            copied(b"tmcd", 48000, &[]),
        ];
        for t in tracks {
            assert_eq!(go(&zero(t), &[0; 16], true), Err(TIMING));
        }
    }

    #[test]
    fn copy_without_video() {
        let a = audio(48000, &[]);
        let t = go(&av_source(600, &a), &file(600, &[&a], &[]), true).unwrap();
        let fail = Check {
            ran: true,
            pass: false,
            summary: [5, 0],
        };
        assert_eq!(t.frame_count, fail);
        assert!(!t.pts.ran && !t.edit_list.ran && !t.av_offset.ran);
    }

    #[test]
    fn no_source_edit_and_no_shift() {
        let src = file(600, &[&video(600, &[10; 5], None)], &[]);
        let copy = |edits: Edits| v_copy(600, &v_track(edits, 0), 0, &[10; 5], &[0; 5]);
        assert!(all_pass(&go(&src, &copy(&[]), true).unwrap()));
        let t = go(&src, &copy(&[(50, 0, R1)]), true).unwrap();
        assert_eq!(t.edit_list.summary, [1 << 3, 1]);
    }

    #[test]
    fn decode_time_rules() {
        let src = v_source(600, &[], 0);
        let edit = [(60, 10, R1)];
        let pts_of = |t: &Timed, durs: &[u32], ctos: &[i32]| {
            go(&src, &v_copy(600, t, 0, durs, ctos), true).unwrap().pts
        };
        // A delay of 10 and S = 0: dts = q - 10, and the frame at decode index 3 has cts < dts.
        let copy = v_copy(600, &v_track(&[], 0), 0, &[10; 5], &[10, 40, 10, -10, 0]);
        let t = go(&src, &copy, true).unwrap();
        assert_eq!(t.pts.summary, [1 << 3, 3]);
        assert!(t.edit_list.pass && t.av_offset.pass);
        // Durations 10, 0, 20, 10, 10 with the same cts: equal decode times, wrong durations.
        let p = pts_of(
            &v_track(&edit, 0),
            &[10, 0, 20, 10, 10],
            &[20, 50, 30, 0, 10],
        );
        assert_eq!(p.summary, [(1 << 2) | (1 << 5), 1]);
        // A last duration of 11 (mdhd 51 = the sum); mdhd 49.
        let mut t = v_track(&edit, 0);
        t.mdhd = Some(51);
        assert_eq!(
            pts_of(&t, &[10, 10, 10, 10, 11], &CTOS).summary,
            [1 << 5, 4]
        );
        t.mdhd = Some(49);
        assert_eq!(pts_of(&t, &[10; 5], &CTOS).summary, [1 << 6, -1]);
        // Copy timescale 1200, every value doubled.
        let mut t = v_track(&[(60, 20, R1)], 0);
        t.ts = 1200;
        t.mdhd = Some(100);
        let p = pts_of(&t, &[20; 5], &[40, 100, 40, 0, 20]);
        assert_ne!(p.summary[0] & 1, 0);
    }

    #[test]
    fn av01_has_no_composition_offsets() {
        let src = file(600, &[&video(600, &[10; 5], None)], &[]);
        let mut t = v_track(&[], 0);
        t.entry = entry(b"av01", &[]);
        // trun flag 0x800 with zero offsets.
        let copy = file(600, &[&t], &[run(1, 0, &[10; 5], Some(&[0; 5][..]))]);
        assert_eq!(go(&src, &copy, true).unwrap().pts.summary, [1 << 4, -1]);
        let copy = file(600, &[&t], &[run(1, 0, &[10; 5], None)]);
        let r = go(&src, &copy, true).unwrap();
        assert!(all_pass(&r), "{r:?}");
        // A moov copy with ctts of zeros.
        let mut m = video(600, &[10; 5], Some(&[0; 5][..]));
        m.entry = entry(b"av01", &[]);
        let copy = file(600, &[&m], &[]);
        assert_eq!(go(&src, &copy, true).unwrap().pts.summary, [1 << 4, -1]);
    }

    #[test]
    fn av01_copy_with_a_damaged_tail() {
        // A box size past the end after the last fragment: isobmff-rs reports a tail, and the
        // `trun` walk stops there.
        let src = file(600, &[&video(600, &[10; 5], None)], &[]);
        let mut t = v_track(&[], 0);
        t.entry = entry(b"av01", &[]);
        let mut copy = file(600, &[&t], &[run(1, 0, &[10; 5], None)]);
        copy.extend([0xFF; 12]);
        let r = go(&src, &copy, true).unwrap();
        assert!(all_pass(&r), "{r:?}");
    }

    #[test]
    fn e1_decimated() {
        let e1 = video(90000, &[1500, 1501, 1501, 1501, 1501], None);
        let src = file(1000, &[&e1], &[]);
        let copy = |durs: &[u32]| {
            let t = frag_track(video(90000, &[], None), 7504);
            file(1000, &[&t], &[run(1, 0, durs, None)])
        };
        let t = go(&src, &copy(&[3001, 3002, 1501]), false).unwrap();
        assert!(all_pass(&t), "{t:?}");
        let ntsc60 = RateClass::Cfr {
            sn: 60000,
            sd: 1001,
        };
        assert_eq!(t.rate.class, ntsc60);
        assert_eq!(t.rate.target, Some((30000, 1001)));
        assert_eq!(t.rate.kept, 3);
        let t = go(&src, &copy(&[3001, 3002]), false).unwrap();
        assert_eq!(t.frame_count.summary, [3, 2]);
        let t = go(&src, &copy(&[3001, 3002, 1501, 1]), false).unwrap();
        assert_eq!(t.frame_count.summary, [3, 4]);
    }

    #[test]
    fn e10_short_gaps() {
        let e10 = video(6000, &[99, 301, 99, 301, 99, 301, 400], None);
        let src = file(1000, &[&e10], &[]);
        let t = frag_track(video(6000, &[], None), 1600);
        let copy = file(1000, &[&t], &[run(1, 0, &[400; 4], None)]);
        let r = go(&src, &copy, false).unwrap();
        assert!(all_pass(&r), "{r:?}");
        assert_eq!((r.rate.kept, r.rate.short_gap), (4, 3));
        assert_eq!(go(&src, &copy, true).unwrap().frame_count.summary, [7, 4]);
    }

    #[test]
    fn streamed_stats_equal_the_plan() {
        let mut gaps: Vec<u32> = vec![51, 51, 200, 51, 200, 200, 51, 51, 51, 51, 51];
        for _ in 0..46 {
            gaps.extend([51, 51, 200]);
        }
        let mut pts = vec![0i128];
        for &g in &gaps {
            let last = *pts.last().unwrap();
            pts.push(last + i128::from(g));
        }
        assert_eq!(pts.len(), 150);
        gaps.push(51);
        let src = file(1000, &[&video(6000, &gaps, None)], &[]);
        let plan = rate::plan(pts, 6000, false).unwrap();
        let kept = plan.kept.iter().filter(|&&k| k).count();
        let want = rate::Stats {
            class: plan.class,
            target: plan.target,
            kept: u64::try_from(kept).unwrap(),
            short_gap: plan.short_gap,
            g_min: plan.g_min,
            s_max: plan.s_max,
        };
        let t = go(&src, &src, false).unwrap();
        assert_eq!(t.rate, want);
        assert_eq!((t.rate.kept, t.rate.g_min), (76, Some(102)));
    }

    #[test]
    fn copy_written_by_isobmff() {
        let e13 = video(600, &[10, 20, 10, 20, 10, 20, 10, 20, 10], None);
        let src = file(600, &[&e13], &[]);
        let movie_header = mvhd(600);
        let tkhd = fbx(b"tkhd", 3, &[be(&[0, 0, 1, 0, 0]), vec![0; 60]].concat());
        let mdhd = fbx(b"mdhd", 0, &[be(&[0, 0, 600, 0]), vec![0; 4]].concat());
        let hdlr = fbx(b"hdlr", 0, &[&[0u8; 4][..], b"vide", &[0; 13]].concat());
        let spec = isobmff::MovieSpec {
            mvhd: &movie_header[8..],
            video: isobmff::Av1Track {
                header: isobmff::TrackHeader {
                    tkhd: &tkhd[8..],
                    mdhd: &mdhd[8..],
                    hdlr: &hdlr,
                    edits: &[],
                    start: 0,
                },
                width: 64 << 16,
                height: 48 << 16,
                entry_width: 64,
                entry_height: 48,
                av1c: &[0x81, 0x00, 0x0c, 0x00],
                colr: isobmff::Nclx {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                    full_range: false,
                },
                pasp: None,
                mdcv: None,
                clli: None,
                amve: None,
                dvvc: None,
                clap: None,
                tapt: None,
            },
            audio: &[],
            raw: None,
        };
        let limits = isobmff::Limits::default();
        let mut w = isobmff::MovieWriter::new(Vec::new(), &spec, &limits, &GO).unwrap();
        let flags = isobmff::video_flags(true, true, false);
        // The E13 kept frames 0, 10, 40, 60, 70, 100, 120, ending at p_end 130.
        for duration in [10, 30, 20, 10, 30, 20, 10] {
            let s = isobmff::WriteSample {
                duration,
                cto: 0,
                flags,
            };
            w.push(1, s, &[0x12, 0x00]).unwrap();
        }
        let (top, body) = w.finish().unwrap();
        let t = go(&src, &[top, body].concat(), false).unwrap();
        assert!(all_pass(&t), "{t:?}");
        assert_eq!(t.rate.kept, 7);
    }

    #[test]
    fn reorder_deeper_than_16() {
        // Frame 0 decoded after 17 frames with a larger pts.
        let mut ctts = vec![10; 17];
        ctts.push(-170);
        let deep = file(600, &[&video(600, &[10; 18], Some(ctts.as_slice()))], &[]);
        let flat = file(600, &[&video(600, &[10; 18], None)], &[]);
        assert_eq!(go(&deep, &flat, true), Err(TIMING));
        let t = frag_track(video(600, &[], None), 180);
        let copy = file(600, &[&t], &[run(1, 0, &[10; 18], Some(ctts.as_slice()))]);
        let p = go(&flat, &copy, true).unwrap().pts;
        assert_ne!(p.summary[0] & (1 << 7), 0);
    }

    #[test]
    fn source_edit_errors() {
        let copy = file(600, &[&video(600, &[10; 5], None)], &[]);
        let with = |ts: u32, edits: Edits| {
            let mut v = video(ts, &[10; 5], None);
            v.edits = edits.to_vec();
            file(600, &[&v], &[])
        };
        let rate2 = [(50, 0, 0x2_0000)];
        assert_eq!(go(&with(0, &rate2), &copy, true), Err(TIMING));
        let edit_list_rate = Err(Error::Unsupported(Feature::EditListRate));
        assert_eq!(go(&with(600, &rate2), &copy, true), edit_list_rate);
        let three = [(10, -1, R1), (10, 0, R1), (30, 0, R1)];
        let edit_list = Err(Error::Unsupported(Feature::EditList));
        assert_eq!(go(&with(600, &three), &copy, true), edit_list);
    }

    #[test]
    fn limits_and_cancel() {
        let src = v_source(600, &[], 0);
        let copy = v_copy(600, &v_track(&[(60, 10, R1)], 0), 0, &[10; 5], &CTOS);
        let cost = |f: &[u8]| {
            let iso = boxes::iso_limits(L.max_alloc);
            isobmff::read_movie(Cursor::new(f), &iso, &GO)
                .unwrap()
                .stats
                .alloc
        };
        // The fixed buffers are about 6 KiB.
        let tight = Limits::new(cost(&src) + cost(&copy) + 1024);
        let call = |limits: &Limits, cancel: &AtomicBool| {
            check(Cursor::new(&src), Cursor::new(&copy), true, limits, cancel)
        };
        assert_eq!(call(&tight, &GO), Err(Error::LimitExceeded));
        assert_eq!(call(&L, &AtomicBool::new(true)), Err(Error::Cancelled));
        assert!(call(&L, &GO).is_ok());
    }
}
