//! The track and box checks of a copy against its source (`docs/tracks.md`): the tracks, the
//! samples of every track that is not video, the movie and track headers, the rotation, the
//! video sample entry (colour, children, aperture), the metadata boxes, the segment index and a
//! Dolby Vision scan. A problem in the source is an `Err`; a problem in the copy is a failed
//! [`Check`].

use std::cell::RefCell;
use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::{Clap, Colr, Edit, Extent, FourCc, Movie, Sample, SampleEntry, Tapt, Track};

use crate::boxes::{self, Children, Header, Shared};
use crate::dolby::Scan;
use crate::entry::{self, Child, EntryCheck, Fail};
use crate::timing::{Fails, SKIPPED, int, is_audio, lead, movie, shape};
use crate::{Check, Error, Feature, Limits};

const SAMPLE_ENTRY: Error = Error::Unsupported(Feature::SampleEntryBox);
const APERTURE: Error = Error::Unsupported(Feature::ApertureBox);
const SAMPLE_TABLE: Error = Error::Unsupported(Feature::SampleTable);
const DOLBY: Error = Error::Unsupported(Feature::DolbyVision);
const CODEC: Error = Error::Unsupported(Feature::Codec);

/// The sample tables a copied track does not carry (ISO/IEC 14496-12 8.6.4, 8.7.6, 8.5.3, 8.7.7,
/// 8.6.3, 8.7.8, 8.7.9; `stps` from QuickTime).
const TABLES: [&[u8; 4]; 8] = [
    b"sdtp", b"padb", b"stdp", b"subs", b"stps", b"stsh", b"saiz", b"saio",
];
/// The sample group boxes (8.9.2, 8.9.3).
const GROUPS: [&[u8; 4]; 2] = [b"sgpd", b"sbgp"];
/// The Dolby Vision sample entry types.
const DV_ENTRIES: [&[u8; 4]; 5] = [b"dvh1", b"dvhe", b"dav1", b"dvav", b"dva1"];
/// The Dolby Vision configuration boxes.
const DV_CONFIGS: [&[u8; 4]; 3] = [b"dvcC", b"dvvC", b"dvwC"];
/// The children an `av01` copy entry may have, each at most once.
const COPY_CHILDREN: [&[u8; 4]; 8] = [
    b"av1C", b"colr", b"pasp", b"clap", b"mdcv", b"clli", b"amve", b"btrt",
];
/// The children the copy has exactly when the source has them.
const FOLLOWED: [&[u8; 4]; 5] = [b"pasp", b"clap", b"mdcv", b"clli", b"amve"];
/// The `sidx` SAP word of a reference that starts with a SAP of type 1: `starts_with_SAP` 1,
/// `SAP_type` 1, `SAP_delta_time` 0.
const SAP1: u32 = 0x9000_0000;
/// `sample_is_non_sync_sample` (8.8.3.1).
const NON_SYNC: u32 = 0x0001_0000;

/// The track and box checks of a copy (`docs/tracks.md`). `summary` is
/// `[bitmask of the failed rules, id of the first failing track or 0]` unless said otherwise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tracks {
    /// The tracks. Bits: 0 the track count; 1 a track id of one file missing from the other;
    /// 2 a handler; 3 not exactly one copy video track with the source video id; 4 a sample
    /// table or sample group box on the copy video track.
    pub tracks: Check,
    /// The samples of each track that is not video. Bits: 0 the count; 1 the bytes; 2 a duration
    /// or composition offset; 3 a decode time; 4 the sample flags; 5 the sample entry index;
    /// 6 the sample groups; 7 a sample table the copy does not carry; 8 the edit list of a track
    /// that is neither video nor audio.
    pub samples: Check,
    /// The headers. Bits: 0 an `mvhd` field; 1 a `tkhd` field; 2 the video `tkhd` width or
    /// height; 3 an `mdhd` field; 4 an `mdhd` duration of a track that is not video; 5 a `tkhd`
    /// duration; 6 the `mvhd` or `mehd` duration.
    pub headers: Check,
    /// The `tkhd` matrix of every track: `[tracks compared, tracks failing]`.
    pub rotation: Check,
    /// The video `colr`. Bits: 0 not exactly one; 1 not `nclx` of 19 bytes without reserved
    /// bits; 2 the code points; 3 the range. `summary[1]` is the copy's
    /// `primaries << 33 | transfer << 17 | matrix << 1 | full_range`.
    pub colour: Check,
    /// The video sample entry. Bits: 0 not one `av01` entry; 1 the own walk; 2 a child outside
    /// the list or repeated; 3 no `av1C` or `btrt`; 4 a child the source has or lacks; 5 a
    /// copied child not byte for byte; 6 the `clap` values. `summary[1]` is the first offending
    /// child type as a big-endian `u32`, or 0.
    pub entry: Check,
    /// The `tapt`. Bits: 0 present in one file only; 1 the child types or order; 2 a version or
    /// flags; 3 a scaled width or height; 4 a malformed or misplaced `tapt`.
    /// `summary = [bits, children compared]`.
    pub aperture: Check,
    /// The metadata boxes: `[boxes compared, boxes unequal]`, with their paths in
    /// [`Tracks::unequal`].
    pub metadata: Check,
    /// The segment index. Bits: 0 not one `sidx` between `moov` and the first `moof`; 1 a header
    /// field; 2 the references against the fragments; 3 a `subsegment_duration`; 4 the SAP
    /// fields or the first sample of a fragment; 5 the earliest presentation time.
    /// `summary = [references, bits]`.
    pub sidx: Check,
    /// The Dolby Vision scan of the copy: `[copy video samples scanned, signals]`.
    pub dolby: Check,
    /// The paths of the boxes `metadata` found not equal (missing, added or different), source
    /// order first.
    pub unequal: Vec<BoxPath>,
}

/// Where a box is: its type and its index among the boxes of that type before it, at each level
/// from the file root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxPath {
    /// The track id when the path runs through a `trak` (matched by id, not by position).
    pub track: Option<u32>,
    /// `(type, index among siblings of that type)`, from the file root; a `trak` has index 0.
    /// Depth is at most 6: `moov/trak/mdia/minf/stbl/x`.
    pub steps: [([u8; 4], u32); 6],
    /// The steps used.
    pub depth: u8,
}

impl BoxPath {
    const ROOT: BoxPath = BoxPath {
        track: None,
        steps: [([0; 4], 0); 6],
        depth: 0,
    };

    /// The path one level down (unchanged past 6 levels).
    fn with(mut self, kind: [u8; 4], index: u32) -> Self {
        if let Some(s) = self.steps.get_mut(usize::from(self.depth)) {
            *s = (kind, index);
            self.depth = self.depth.saturating_add(1);
        }
        self
    }
}

/// `moov/trak@1/mdia/minf/hdlr#0`: the track id after `trak`, and the index after the last step
/// and after any other step whose index is not 0.
impl std::fmt::Display for BoxPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = usize::from(self.depth);
        for (i, (kind, index)) in self.steps.iter().take(n).enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            for &b in kind {
                let c = if b.is_ascii_graphic() || b == b' ' {
                    char::from(b)
                } else {
                    '?'
                };
                write!(f, "{c}")?;
            }
            match self.track {
                Some(t) if kind == b"trak" => write!(f, "@{t}")?,
                _ if i + 1 == n || *index > 0 => write!(f, "#{index}")?,
                _ => {}
            }
        }
        Ok(())
    }
}

/// The two files, each shared by an isobmff-rs walk and the crate's own reads between its steps.
struct Io<'a, S, C> {
    src: &'a RefCell<S>,
    copy: &'a RefCell<C>,
    cancel: &'a AtomicBool,
}

impl<'a, S, C> Io<'a, S, C> {
    fn s(&self) -> Shared<'a, S> {
        Shared(self.src)
    }

    fn c(&self) -> Shared<'a, C> {
        Shared(self.copy)
    }
}

/// What the source checks keep.
struct Source<'m> {
    video: &'m Track,
    /// The own walk of the source video sample entry.
    walk: EntryCheck,
    /// The source video sample entry width and height.
    size: (u16, u16),
}

/// Checks the tracks and boxes of `copy` against `source` (`docs/tracks.md`).
///
/// Memory: what isobmff-rs charges for the two movies, the child lists of the two video sample
/// entries, the per-level child lists of the metadata walk (32 bytes a box), the `unequal` paths
/// and the isobmff-rs walk windows, all within `limits.max_alloc`; the source and copy sample
/// walks run side by side and each gets half of what is left. Two 4 KiB stack buffers compare
/// bytes. Nothing grows with the number of samples or fragments. The cancel flag is checked at
/// every box of the own reader, every 4 KiB of a compare, every sample and in every isobmff-rs
/// walk.
///
/// A copy that breaks a rule fails a [`Check`]. With no video track in the copy, `tracks` fails
/// and `colour`, `entry`, `aperture`, `sidx` and `dolby` do not run.
///
/// Errors, for the source, in this order: `Unsupported(VideoTrackCount)` for no video track or
/// more than one; `Unsupported(SampleEntryBox)` for a video track with other than one sample
/// entry, an entry the sample-entry walk fails, or a `clap` with a denominator of 0;
/// `Unsupported(Size)` for an entry width or height of 0; `Unsupported(ApertureBox)` for a
/// `tapt` that is not on the video track, repeated, or malformed; `Unsupported(SampleTable)` for
/// a track that is not video with a sample table the copy does not carry, or with a sample group
/// box in a fragment; `Unsupported(DolbyVision)` for any Dolby Vision signal,
/// `Unsupported(Codec)` for a video entry the scan cannot read, and [`Error::Malformed`] for an
/// HEVC or AV1 sample whose framing does not tile it; `Unsupported(EditList)` for an edit list
/// shape other than `[]`, `[edit]` or `[empty, edit]`. For either file: [`Error::Container`],
/// [`Error::Malformed`] (the own reader; a source with a damaged tail), [`Error::LimitExceeded`],
/// [`Error::Cancelled`], [`Error::Io`].
pub fn check<S: Read + Seek, C: Read + Seek>(
    source: S,
    copy: C,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Tracks, Error> {
    let (src_cell, copy_cell) = (RefCell::new(source), RefCell::new(copy));
    let io = Io {
        src: &src_cell,
        copy: &copy_cell,
        cancel,
    };
    let (mut sr, mut cr) = (io.s(), io.c());
    let mut budget = limits.max_alloc;
    let src = movie(&mut sr, &mut budget, cancel)?;
    let s = source_checks(&io, &src, &mut budget)?;
    let video = s.video;
    let dst = movie(&mut cr, &mut budget, cancel)?;
    let end = match dst.tail {
        Some(t) => t.offset,
        None => boxes::len(&mut cr)?,
    };
    let cv = dst.video_track();
    let id = |t: &Track| Some(i64::from(t.id));

    // Tracks.
    let mut tr = Fails::default();
    if src.tracks.len() != dst.tracks.len() {
        tr.fail(0, None);
    }
    for t in &src.tracks {
        if dst.track(t.id).is_none() {
            tr.fail(1, id(t));
        }
    }
    for t in &dst.tracks {
        match src.track(t.id) {
            None => tr.fail(1, id(t)),
            Some(x) if x.handler != t.handler => tr.fail(2, id(t)),
            Some(_) => {}
        }
    }
    let videos = dst.tracks.iter().filter(|t| is_video(t)).count();
    if videos != 1 || cv.is_none_or(|c| c.id != video.id) {
        tr.fail(3, id(video));
    }
    if let Some(c) = cv
        && (listed(&c.other_boxes, &TABLES) || listed(&c.other_boxes, &GROUPS))
    {
        tr.fail(4, id(c));
    }

    // Samples of the tracks that are not video, and their `mdhd` durations.
    let mut sm = Fails::default();
    let mut hd = Fails::default();
    for st in src.tracks.iter().filter(|t| t.id != video.id) {
        let Some(ct) = dst.track(st.id) else {
            continue;
        };
        let at = id(st);
        let (e, last) = shape(&st.edits)?;
        let shift = lead(e, st.timescale, src.timescale)?;
        let sum = pair(&io, (st, ct), shift, budget, &mut sm, at)?;
        if u128::from(ct.duration) != sum {
            hd.fail(4, at);
        }
        if !is_audio(st) && !offset_edit(last, &ct.edits) {
            sm.fail(8, at);
        }
        if !groups(&io, st, ct, end)? {
            sm.fail(6, at);
        }
        if listed(&ct.other_boxes, &TABLES) {
            sm.fail(7, at);
        }
    }

    // Headers.
    let (ms, mc) = (
        boxes::timed(&mut sr, &src.mvhd, 4)?,
        boxes::timed(&mut cr, &dst.mvhd, 4)?,
    );
    if !same_times(&io, &ms, &mc)? || !boxes::same(&mut sr, ms.tail, &mut cr, mc.tail, cancel)? {
        hd.fail(0, None);
    }
    let mut longest: u128 = 0;
    for ct in &dst.tracks {
        let at = id(ct);
        let tc = boxes::timed(&mut cr, &ct.tkhd, 8)?;
        longest = longest.max(u128::from(tc.duration));
        let first = match ct.edits.last() {
            Some(e) if e.segment_duration == 0 => first_dts(&io, ct, budget)?,
            _ => None,
        };
        if tkhd_duration(ct, first, dst.timescale) != Some(u128::from(tc.duration)) {
            hd.fail(5, at);
        }
        let Some(st) = src.track(ct.id) else {
            continue;
        };
        let ts = boxes::timed(&mut sr, &st.tkhd, 8)?;
        // From the reserved word after the duration to the one after `volume`; the matrix is
        // `rotation`, the video width and height are bit 2.
        let mut eq = same_times(&io, &ts, &tc)?
            && boxes::same(
                &mut sr,
                sub(ts.tail, 0, 16),
                &mut cr,
                sub(tc.tail, 0, 16),
                cancel,
            )?;
        if st.id != video.id {
            eq = eq
                && boxes::same(
                    &mut sr,
                    sub(ts.tail, 52, 8),
                    &mut cr,
                    sub(tc.tail, 52, 8),
                    cancel,
                )?;
        }
        if !eq {
            hd.fail(1, at);
        }
        let (ds, dc) = (
            boxes::timed(&mut sr, &st.mdhd, 4)?,
            boxes::timed(&mut cr, &ct.mdhd, 4)?,
        );
        if !same_times(&io, &ds, &dc)? || !boxes::same(&mut sr, ds.tail, &mut cr, dc.tail, cancel)?
        {
            hd.fail(3, at);
        }
    }
    if let Some(c) = cv {
        let n = c.entries.first().and_then(|e| e.size);
        let ok = n.is_some_and(|n| {
            scale(video.width, n.0, s.size.0) == Some(u128::from(c.width))
                && scale(video.height, n.1, s.size.1) == Some(u128::from(c.height))
        });
        if !ok {
            hd.fail(2, id(c));
        }
    }
    let mehd = boxes::mehd(&mut cr, end, cancel)?;
    if u128::from(dst.duration) != longest || mehd.map(u128::from) != Some(longest) {
        hd.fail(6, None);
    }

    // Rotation.
    let (mut compared, mut failing) = (0i64, 0i64);
    for st in &src.tracks {
        if let Some(ct) = dst.track(st.id) {
            compared += 1;
            if st.matrix != ct.matrix {
                failing += 1;
            }
        }
    }

    let [colour, entry_check, aperture, sidx, dolby] = match cv {
        Some(c) => video_checks(&io, &s, c, &dst, end, &mut budget)?,
        None => [SKIPPED; 5],
    };

    // Metadata.
    let mut meta = Meta {
        src: io.s(),
        copy: io.c(),
        cancel,
        video: video.id,
        budget,
        compared: 0,
        unequal: Vec::new(),
    };
    let slen = boxes::len(&mut sr)?;
    let files = (Children::file(slen), Children::file(end));
    meta.level(Level::File, files, BoxPath::ROOT, false)?;
    let unequal = i64::try_from(meta.unequal.len()).unwrap_or(i64::MAX);

    Ok(Tracks {
        tracks: tr.check(0),
        samples: sm.check(0),
        headers: hd.check(0),
        rotation: Check {
            ran: true,
            pass: failing == 0,
            summary: [compared, failing],
        },
        colour,
        entry: entry_check,
        aperture,
        metadata: Check {
            ran: true,
            pass: unequal == 0,
            summary: [meta.compared, unequal],
        },
        sidx,
        dolby,
        unequal: meta.unequal,
    })
}

/// The source checks (`docs/tracks.md`, Errors), in order.
fn source_checks<'m, S: Read + Seek, C>(
    io: &Io<'_, S, C>,
    src: &'m Movie,
    budget: &mut usize,
) -> Result<Source<'m>, Error> {
    let mut r = io.s();
    let mut videos = src.tracks.iter().filter(|t| is_video(t));
    let (Some(video), None) = (videos.next(), videos.next()) else {
        return Err(Error::Unsupported(Feature::VideoTrackCount));
    };
    let [ventry] = video.entries.as_slice() else {
        return Err(SAMPLE_ENTRY);
    };
    let walk = entry::walk(&mut r, ventry.range, budget, io.cancel)?;
    let clap = ventry.video.and_then(|v| v.clap);
    if !walk.pass() || (has(&walk, b"clap") && !clap.is_some_and(|c| whole_clap(&c))) {
        return Err(SAMPLE_ENTRY);
    }
    let size = ventry.size.unwrap_or((0, 0));
    if size.0 == 0 || size.1 == 0 {
        return Err(Error::Unsupported(Feature::Size));
    }
    for t in &src.tracks {
        let ok = match t.raw.tapt.as_slice() {
            [] => true,
            [x] => is_video(t) && tapt_ok(x),
            _ => false,
        };
        if !ok {
            return Err(APERTURE);
        }
    }
    for t in src.tracks.iter().filter(|t| t.id != video.id) {
        let frag = t
            .other_boxes
            .get(t.fragment_other_from..)
            .unwrap_or_default();
        if listed(&t.other_boxes, &TABLES) || listed(frag, &GROUPS) {
            return Err(SAMPLE_TABLE);
        }
    }
    if DV_ENTRIES.contains(&&ventry.kind.0) || walk.children.iter().any(dv_config) {
        return Err(DOLBY);
    }
    let scan = match &ventry.kind.0 {
        b"hvc1" | b"hev1" => match ventry.config().map(|p| &p.value) {
            Some(isobmff::PropValue::Hvcc(h)) => {
                Scan::Hevc(h.length_size_minus_one.saturating_add(1))
            }
            _ => return Err(CODEC),
        },
        b"av01" => Scan::Av1,
        b"avc1" | b"avc2" | b"avc3" | b"avc4" => Scan::Off,
        _ => return Err(CODEC),
    };
    if scan != Scan::Off {
        let iso = boxes::iso_limits(*budget);
        for x in video.samples(io.s(), &iso, io.cancel) {
            let x = x.map_err(boxes::iso_err)?;
            boxes::check(io.cancel)?;
            if scan.dv(&mut r, x.range)? {
                return Err(DOLBY);
            }
        }
    }
    for t in &src.tracks {
        shape(&t.edits)?;
    }
    // The own top-level walk: a damaged tail is `Malformed`.
    let mut top = Children::file(boxes::len(&mut r)?);
    while top.next(&mut r, io.cancel)?.is_some() {}
    Ok(Source { video, walk, size })
}

fn is_video(t: &Track) -> bool {
    matches!(&t.handler.0, b"vide" | b"pict")
}

/// A box of one of the `kinds` is in `boxes`.
fn listed(boxes: &[(FourCc, Extent)], kinds: &[&[u8; 4]]) -> bool {
    boxes.iter().any(|(k, _)| kinds.contains(&&k.0))
}

fn has(w: &EntryCheck, kind: &[u8; 4]) -> bool {
    first(w, kind).is_some()
}

fn first<'w>(w: &'w EntryCheck, kind: &[u8; 4]) -> Option<&'w Child> {
    w.children.iter().find(|c| c.kind == *kind)
}

fn dv_config(c: &Child) -> bool {
    DV_CONFIGS.contains(&&c.kind)
}

/// A child type as an [`entry`](Tracks::entry) summary number.
fn kind(k: &[u8; 4]) -> Option<i64> {
    Some(i64::from(u32::from_be_bytes(*k)))
}

fn whole_clap(c: &Clap) -> bool {
    [c.width_d, c.height_d, c.horiz_off_d, c.vert_off_d]
        .iter()
        .all(|&d| d != 0)
}

/// A `tapt` with `clef`, `prof` and `enof` children of 20 bytes each, at most once each, and
/// nothing else.
fn tapt_ok(t: &Tapt) -> bool {
    let children = t.children.iter().enumerate().all(|(i, c)| {
        matches!(&c.kind.0, b"clef" | b"prof" | b"enof")
            && !t.children.iter().take(i).any(|p| p.kind == c.kind)
            && c.dims.is_some()
            && c.whole.length == 20
    });
    let whole = u64::try_from(t.children.len())
        .ok()
        .and_then(|n| n.checked_mul(20))
        .and_then(|n| n.checked_add(8));
    children && whole == Some(t.whole.length)
}

/// `v * new / src` rounded half up, `(2 * v * new + src) / (2 * src)`; `None` for `src = 0`.
fn scale(v: u32, new: u16, src: u16) -> Option<u128> {
    let src = u128::from(src);
    (2 * u128::from(v) * u128::from(new) + src).checked_div(2 * src)
}

/// `len` bytes from `from` into `e`, cut at its end.
fn sub(e: Extent, from: u64, len: u64) -> Extent {
    let from = from.min(e.length);
    Extent {
        offset: e.offset.saturating_add(from),
        length: len.min(e.length - from),
    }
}

/// The flags, creation and modification times and the bytes before the duration are equal.
fn same_times<S: Read + Seek, C: Read + Seek>(
    io: &Io<'_, S, C>,
    a: &boxes::Times,
    b: &boxes::Times,
) -> Result<bool, Error> {
    Ok(
        (a.flags, a.created, a.modified) == (b.flags, b.created, b.modified)
            && boxes::same(&mut io.s(), a.mid, &mut io.c(), b.mid, io.cancel)?,
    )
}

/// The edit list of a copied track that is neither video nor audio: the source's last edit as an
/// offset edit (`segment_duration` 0, rate 1), or none without source edits.
fn offset_edit(last: Option<Edit>, edits: &[Edit]) -> bool {
    match (last, edits) {
        (None, []) => true,
        (Some(l), [e]) => {
            *e == Edit {
                segment_duration: 0,
                media_time: l.media_time,
                rate_integer: 1,
                rate_fraction: 0,
            }
        }
        _ => false,
    }
}

/// The `tkhd` duration of a copy track from its own facts, in the movie timescale `mvhd_ts`:
/// without edits the media duration rounded up; with edits the sum of their
/// `segment_duration`, where a last edit of 0 runs from its `media_time` to the end of the media
/// (`first` is the first decode time), rounded up (ISO/IEC 14496-12 8.6.6). `None` for a
/// timescale of 0, an overflow or a negative span.
fn tkhd_duration(t: &Track, first: Option<i64>, mvhd_ts: u32) -> Option<u128> {
    let ts = u128::from(t.timescale);
    let up = |x: u128| {
        x.checked_mul(u128::from(mvhd_ts))?
            .checked_add(ts.checked_sub(1)?)?
            .checked_div(ts)
    };
    let Some((last, rest)) = t.edits.split_last() else {
        return up(u128::from(t.duration));
    };
    let sum = rest
        .iter()
        .try_fold(0u128, |a, e| a.checked_add(u128::from(e.segment_duration)))?;
    let tail = if last.segment_duration == 0 {
        let media = i128::from(first?)
            .checked_add(i128::from(t.duration))?
            .checked_sub(i128::from(last.media_time))?;
        up(u128::try_from(media).ok()?)?
    } else {
        u128::from(last.segment_duration)
    };
    sum.checked_add(tail)
}

/// The decode time of the first sample of the copy track `t`.
fn first_dts<S, C: Read + Seek>(
    io: &Io<'_, S, C>,
    t: &Track,
    budget: usize,
) -> Result<Option<i64>, Error> {
    let iso = boxes::iso_limits(budget);
    let first = t
        .samples(io.c(), &iso, io.cancel)
        .next()
        .transpose()
        .map_err(boxes::iso_err)?;
    Ok(first.map(|x| x.dts))
}

/// Walks the samples of the source track `st` and the copy track `ct` side by side (`samples`
/// bits 0 to 5); returns the sum of the copy's durations. `lead` is the source empty edit in the
/// track timescale.
fn pair<S: Read + Seek, C: Read + Seek>(
    io: &Io<'_, S, C>,
    (st, ct): (&Track, &Track),
    lead: i128,
    budget: usize,
    f: &mut Fails,
    at: Option<i64>,
) -> Result<u128, Error> {
    let iso = boxes::iso_limits(budget / 2);
    let mut a = st.samples(io.s(), &iso, io.cancel);
    let mut b = ct.samples(io.c(), &iso, io.cancel);
    let (mut sr, mut cr) = (io.s(), io.c());
    let mut sum: u128 = 0;
    loop {
        boxes::check(io.cancel)?;
        let x = a.next().transpose().map_err(boxes::iso_err)?;
        let y = b.next().transpose().map_err(boxes::iso_err)?;
        if let Some(y) = &y {
            sum = sum.saturating_add(u128::from(y.duration));
        }
        let (x, y) = match (x, y) {
            (Some(x), Some(y)) => (x, y),
            (None, None) => return Ok(sum),
            _ => {
                f.fail(0, at);
                continue;
            }
        };
        if !boxes::same(&mut sr, x.range, &mut cr, y.range, io.cancel)? {
            f.fail(1, at);
        }
        if (x.duration, x.cto) != (y.duration, y.cto) {
            f.fail(2, at);
        }
        if i128::from(x.dts).checked_add(lead) != Some(i128::from(y.dts)) {
            f.fail(3, at);
        }
        if y.flags != Some(x.flags.unwrap_or(if x.sync { 0 } else { NON_SYNC })) {
            f.fail(4, at);
        }
        if x.entry != y.entry {
            f.fail(5, at);
        }
    }
}

/// The sample group membership of the copy track `ct` equals that of the source track `st`
/// (`samples` bit 6): for each `sbgp` of the source `stbl`, the runs of the source (padded with
/// index 0 to the sample count) and of the copy (each `traf`'s `sbgp` of that type, padded with
/// 0 to the `traf`'s `trun` samples), adjacent runs of one index merged, are equal; no copy
/// `traf` has an `sgpd`, an `sbgp` of another type, or runs past its samples.
fn groups<S: Read + Seek, C: Read + Seek>(
    io: &Io<'_, S, C>,
    st: &Track,
    ct: &Track,
    end: u64,
) -> Result<bool, Error> {
    let mut sr = io.s();
    let stbl = st
        .other_boxes
        .get(..st.fragment_other_from)
        .unwrap_or_default();
    for (_, e) in stbl.iter().filter(|(k, _)| k.0 == *b"sbgp") {
        let h = whole(&mut sr, *e)?;
        let g = boxes::sbgp(&mut sr, &h)?;
        let mut a = Merged::new(SrcRuns {
            r: io.s(),
            cancel: io.cancel,
            at: g.at,
            end: h.end,
            left: g.count,
            covered: 0,
            total: st.sample_count,
        });
        let mut b = Merged::new(CopyRuns {
            r: io.c(),
            cancel: io.cancel,
            id: ct.id,
            key: g.key,
            top: Children::file(end),
            moof: None,
            at: 0,
            end: 0,
            left: 0,
            pad: 0,
            over: false,
        });
        loop {
            let (x, y) = (a.pull()?, b.pull()?);
            if x != y || b.runs.over {
                return Ok(false);
            }
            if x.is_none() {
                break;
            }
        }
    }
    let mut cr = io.c();
    let mut top = Children::file(end);
    while let Some(moof) = top.next(&mut cr, io.cancel)? {
        if moof.kind != *b"moof" {
            continue;
        }
        let mut trafs = Children::of(&moof);
        while let Some(traf) = trafs.next(&mut cr, io.cancel)? {
            if traf.kind != *b"traf" || traf_id(&mut cr, &traf, io.cancel)? != ct.id {
                continue;
            }
            let mut c = Children::of(&traf);
            while let Some(h) = c.next(&mut cr, io.cancel)? {
                if h.kind == *b"sgpd" {
                    return Ok(false);
                }
                if h.kind == *b"sbgp" && !has_sbgp(&mut sr, stbl, boxes::sbgp(&mut cr, &h)?.key)? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// The box whose whole extent is `e`.
fn whole<R: Read + Seek>(r: &mut R, e: Extent) -> Result<Header, Error> {
    boxes::header(r, e.offset, e.end().ok_or(Error::Malformed)?)
}

/// The track id of a `traf`.
fn traf_id<R: Read + Seek>(r: &mut R, traf: &Header, cancel: &AtomicBool) -> Result<u32, Error> {
    let tfhd = boxes::child(r, traf, b"tfhd", cancel)?.ok_or(Error::Malformed)?;
    Ok(boxes::tfhd(r, &tfhd)?.0)
}

/// An `sbgp` of `key` is among the boxes `stbl`.
fn has_sbgp<R: Read + Seek>(
    r: &mut R,
    stbl: &[(FourCc, Extent)],
    key: ([u8; 4], Option<u32>),
) -> Result<bool, Error> {
    for (_, e) in stbl.iter().filter(|(k, _)| k.0 == *b"sbgp") {
        let h = whole(r, *e)?;
        if boxes::sbgp(r, &h)?.key == key {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A stream of sample group runs.
trait Runs {
    /// The next run `(sample_count, group_description_index)`; `None` at the end.
    fn raw(&mut self) -> Result<Option<(u64, u32)>, Error>;
}

/// Runs with adjacent runs of one index merged and empty runs left out.
struct Merged<T> {
    runs: T,
    pending: Option<(u64, u32)>,
}

impl<T: Runs> Merged<T> {
    fn new(runs: T) -> Self {
        Merged {
            runs,
            pending: None,
        }
    }

    fn pull(&mut self) -> Result<Option<(u64, u32)>, Error> {
        loop {
            match self.runs.raw()? {
                Some((0, _)) => {}
                Some((n, i)) => match self.pending {
                    Some((m, j)) if j == i => self.pending = Some((m.saturating_add(n), i)),
                    Some(p) => {
                        self.pending = Some((n, i));
                        return Ok(Some(p));
                    }
                    None => self.pending = Some((n, i)),
                },
                None => return Ok(self.pending.take()),
            }
        }
    }
}

/// The runs of a source `stbl` `sbgp`, then index 0 up to the sample count.
struct SrcRuns<'a, S> {
    r: Shared<'a, S>,
    cancel: &'a AtomicBool,
    /// The next entry, and the end of the box.
    at: u64,
    end: u64,
    left: u32,
    covered: u64,
    total: u64,
}

impl<S: Read + Seek> Runs for SrcRuns<'_, S> {
    fn raw(&mut self) -> Result<Option<(u64, u32)>, Error> {
        boxes::check(self.cancel)?;
        if self.left > 0 {
            let (n, i) = boxes::run(&mut self.r, self.at, self.end)?;
            self.at = self.at.saturating_add(8);
            self.left -= 1;
            self.covered = self.covered.saturating_add(u64::from(n));
            return Ok(Some((u64::from(n), i)));
        }
        if self.covered < self.total {
            let pad = self.total - self.covered;
            self.covered = self.total;
            return Ok(Some((pad, 0)));
        }
        Ok(None)
    }
}

/// The runs of the copy track `id`: each `traf` in file order, its `sbgp` of `key`, then index 0
/// up to its `trun` samples.
struct CopyRuns<'a, C> {
    r: Shared<'a, C>,
    cancel: &'a AtomicBool,
    id: u32,
    key: ([u8; 4], Option<u32>),
    top: Children,
    moof: Option<Children>,
    /// The next entry of the current `sbgp`, and the end of that box.
    at: u64,
    end: u64,
    left: u32,
    /// Samples of the current `traf` not yet covered.
    pad: u64,
    /// A `traf`'s runs cover more than its samples.
    over: bool,
}

impl<C: Read + Seek> CopyRuns<'_, C> {
    /// Moves to the next `traf` of the track; false after the last.
    fn next_traf(&mut self) -> Result<bool, Error> {
        loop {
            if let Some(m) = &mut self.moof {
                if let Some(traf) = m.next(&mut self.r, self.cancel)? {
                    if traf.kind != *b"traf" || traf_id(&mut self.r, &traf, self.cancel)? != self.id
                    {
                        continue;
                    }
                    let (mut n, mut found) = (0u64, false);
                    let mut c = Children::of(&traf);
                    while let Some(h) = c.next(&mut self.r, self.cancel)? {
                        if h.kind == *b"trun" {
                            let samples = boxes::trun(&mut self.r, &h, Some(0), self.cancel)?.0;
                            n = n.saturating_add(samples);
                        } else if h.kind == *b"sbgp" && !found {
                            let g = boxes::sbgp(&mut self.r, &h)?;
                            if g.key == self.key {
                                (self.at, self.end, self.left) = (g.at, h.end, g.count);
                                found = true;
                            }
                        }
                    }
                    self.pad = n;
                    return Ok(true);
                }
                self.moof = None;
            }
            match self.top.next(&mut self.r, self.cancel)? {
                Some(h) if h.kind == *b"moof" => self.moof = Some(Children::of(&h)),
                Some(_) => {}
                None => return Ok(false),
            }
        }
    }
}

impl<C: Read + Seek> Runs for CopyRuns<'_, C> {
    fn raw(&mut self) -> Result<Option<(u64, u32)>, Error> {
        loop {
            boxes::check(self.cancel)?;
            if self.left > 0 {
                let (n, i) = boxes::run(&mut self.r, self.at, self.end)?;
                self.at = self.at.saturating_add(8);
                self.left -= 1;
                let n = u64::from(n);
                self.over |= n > self.pad;
                self.pad = self.pad.saturating_sub(n);
                return Ok(Some((n, i)));
            }
            if self.pad > 0 {
                return Ok(Some((std::mem::take(&mut self.pad), 0)));
            }
            if !self.next_traf()? {
                return Ok(None);
            }
        }
    }
}

/// `colour`, `entry`, `aperture`, `sidx` and `dolby` of the copy video track `cv`.
fn video_checks<S: Read + Seek, C: Read + Seek>(
    io: &Io<'_, S, C>,
    s: &Source<'_>,
    cv: &Track,
    dst: &Movie,
    end: u64,
    budget: &mut usize,
) -> Result<[Check; 5], Error> {
    let mut cr = io.c();
    let centry = cv.entries.first();
    let walk = centry
        .map(|e| entry::walk(&mut cr, e.range, budget, io.cancel))
        .transpose()?;
    let csize = centry.and_then(|e| e.size).unwrap_or((0, 0));
    let scolr = s
        .video
        .entries
        .first()
        .and_then(|e| e.video)
        .and_then(|v| v.colr);
    let ccolr = centry.and_then(|e| e.video).and_then(|v| v.colr);
    let colour = colour(&mut cr, walk.as_ref(), ccolr, scolr)?;
    let entry_check = entry_check(io, s, cv, walk.as_ref(), csize)?;
    let aperture = aperture(s, cv, dst, csize);
    let [sidx, dolby] = index(io, cv, centry, walk.as_ref(), end, *budget)?;
    Ok([colour, entry_check, aperture, sidx, dolby])
}

/// The code points `(primaries, transfer, matrix, full_range)` of an `nclx` or `nclc`.
fn codes(c: Option<Colr>) -> Option<(u16, u16, u16, Option<bool>)> {
    match c? {
        Colr::Nclx {
            primaries,
            transfer,
            matrix,
            full_range,
        } => Some((primaries, transfer, matrix, Some(full_range))),
        Colr::Nclc {
            primaries,
            transfer,
            matrix,
        } => Some((primaries, transfer, matrix, None)),
        _ => None,
    }
}

/// The `colour` check: the copy `colr` (from the own walk and its bytes) against the source's.
fn colour<R: Read + Seek>(
    r: &mut R,
    walk: Option<&EntryCheck>,
    copy: Option<Colr>,
    src: Option<Colr>,
) -> Result<Check, Error> {
    let mut f = Fails::default();
    let mut colrs = walk
        .into_iter()
        .flat_map(|w| &w.children)
        .filter(|c| c.kind == *b"colr");
    let one = colrs.next();
    if one.is_none() || colrs.next().is_some() {
        f.fail(0, None);
    }
    if let Some(c) = one {
        let end = c.offset.saturating_add(c.length);
        let ok = c.length == 19 && {
            let [n0, n1, n2, n3, ..]: [u8; 11] = boxes::bytes(r, c.offset.saturating_add(8), end)?;
            let [last]: [u8; 1] = boxes::bytes(r, c.offset.saturating_add(18), end)?;
            [n0, n1, n2, n3] == *b"nclx" && last & 0x7F == 0
        };
        if !ok {
            f.fail(1, None);
        }
    }
    let (cc, sc) = (codes(copy), codes(src));
    if let (Some(c), Some(s)) = (cc, sc) {
        if (c.0, c.1, c.2) != (s.0, s.1, s.2) {
            f.fail(2, None);
        }
        if c.3.is_some() && s.3.is_some() && c.3 != s.3 {
            f.fail(3, None);
        }
    }
    let value = cc.map_or(0, |(p, t, m, range)| {
        (i64::from(p) << 33)
            | (i64::from(t) << 17)
            | (i64::from(m) << 1)
            | i64::from(range == Some(true))
    });
    let c = f.check(0);
    Ok(Check {
        summary: [c.summary[0], value],
        ..c
    })
}

/// The `entry` check of the copy video track `cv`, whose first entry the own walk read as `walk`.
fn entry_check<S: Read + Seek, C: Read + Seek>(
    io: &Io<'_, S, C>,
    s: &Source<'_>,
    cv: &Track,
    walk: Option<&EntryCheck>,
    csize: (u16, u16),
) -> Result<Check, Error> {
    let (mut sr, mut cr) = (io.s(), io.c());
    let mut f = Fails::default();
    let centry = cv.entries.first();
    if cv.entries.len() != 1 || centry.is_none_or(|e| e.kind.0 != *b"av01") {
        f.fail(0, None);
    }
    let Some(w) = walk else {
        return Ok(f.check(0));
    };
    if matches!(w.fail, Some(Fail::BoxSize | Fail::Differs)) {
        f.fail(1, None);
    }
    for (i, c) in w.children.iter().enumerate() {
        let again = w.children.iter().take(i).any(|p| p.kind == c.kind);
        if again || !COPY_CHILDREN.contains(&&c.kind) {
            f.fail(2, kind(&c.kind));
        }
    }
    for k in [b"av1C", b"btrt"] {
        if !has(w, k) {
            f.fail(3, kind(k));
        }
    }
    for k in FOLLOWED {
        let (a, b) = (first(&s.walk, k), first(w, k));
        if a.is_some() != b.is_some() {
            f.fail(4, kind(k));
        }
        if let (Some(a), Some(b)) = (a, b)
            && k != b"clap"
            && !boxes::same(&mut sr, extent(a), &mut cr, extent(b), io.cancel)?
        {
            f.fail(5, kind(k));
        }
    }
    if has(&s.walk, b"clap") && has(w, b"clap") {
        let sclap = s
            .video
            .entries
            .first()
            .and_then(|e| e.video)
            .and_then(|v| v.clap);
        let cclap = centry.and_then(|e| e.video).and_then(|v| v.clap);
        let ok = match (sclap, cclap) {
            (Some(a), Some(b)) => clap_eq(&a, &b, s.size, csize),
            _ => false,
        };
        if !ok {
            f.fail(6, kind(b"clap"));
        }
    }
    Ok(f.check(0))
}

fn extent(c: &Child) -> Extent {
    Extent {
        offset: c.offset,
        length: c.length,
    }
}

/// Each copy `clap` value `c` is the source value `s` scaled by the entry size, from `src` to
/// `new`, as an exact rational (any reduction).
fn clap_eq(s: &Clap, c: &Clap, src: (u16, u16), new: (u16, u16)) -> bool {
    let (w, h) = ((src.0, new.0), (src.1, new.1));
    ratio(
        (c.width_n.into(), c.width_d),
        (s.width_n.into(), s.width_d),
        w,
    ) && ratio(
        (c.height_n.into(), c.height_d),
        (s.height_n.into(), s.height_d),
        h,
    ) && ratio(
        (c.horiz_off_n.into(), c.horiz_off_d),
        (s.horiz_off_n.into(), s.horiz_off_d),
        w,
    ) && ratio(
        (c.vert_off_n.into(), c.vert_off_d),
        (s.vert_off_n.into(), s.vert_off_d),
        h,
    )
}

/// `cN / cD == sN / sD * to / from`: `cN * sD * from == sN * to * cD`, `cD` not 0. Each product
/// is below 2^80.
fn ratio(c: (i128, u32), s: (i128, u32), (from, to): (u16, u16)) -> bool {
    c.1 != 0 && c.0 * i128::from(s.1) * i128::from(from) == s.0 * i128::from(to) * i128::from(c.1)
}

/// The `aperture` check.
fn aperture(s: &Source<'_>, cv: &Track, dst: &Movie, csize: (u16, u16)) -> Check {
    let mut f = Fails::default();
    let (st, ct) = (s.video.raw.tapt.first(), cv.raw.tapt.first());
    if st.is_some() != ct.is_some() {
        f.fail(0, None);
    }
    let misplaced = dst
        .tracks
        .iter()
        .any(|t| !t.raw.tapt.is_empty() && !is_video(t));
    if misplaced || cv.raw.tapt.len() > 1 || ct.is_some_and(|t| !tapt_ok(t)) {
        f.fail(4, None);
    }
    let mut compared = 0i64;
    if let (Some(a), Some(b)) = (st, ct) {
        if a.children.len() != b.children.len() {
            f.fail(1, None);
        }
        for (x, y) in a.children.iter().zip(&b.children) {
            compared += 1;
            if x.kind != y.kind {
                f.fail(1, None);
            }
            let (Some((xv, xf, xw, xh)), Some((yv, yf, yw, yh))) = (x.dims, y.dims) else {
                f.fail(4, None);
                continue;
            };
            if (xv, xf) != (yv, yf) {
                f.fail(2, None);
            }
            if scale(xw, csize.0, s.size.0) != Some(u128::from(yw))
                || scale(xh, csize.1, s.size.1) != Some(u128::from(yh))
            {
                f.fail(3, None);
            }
        }
    }
    let c = f.check(0);
    Check {
        summary: [c.summary[0], compared],
        ..c
    }
}

/// `sidx` and `dolby`: one walk of the copy video samples, in step with the `sidx` references
/// and through the Dolby Vision scan.
fn index<S, C: Read + Seek>(
    io: &Io<'_, S, C>,
    cv: &Track,
    centry: Option<&SampleEntry>,
    walk: Option<&EntryCheck>,
    end: u64,
    budget: usize,
) -> Result<[Check; 2], Error> {
    let mut r = io.c();
    let len = boxes::len(&mut r)?;
    let (mut found, mut count, mut moofs) = (None, 0u32, 0u64);
    let (mut moov_end, mut first_moof) = (None, None);
    let mut top = Children::file(end);
    while let Some(h) = top.next(&mut r, io.cancel)? {
        match &h.kind {
            b"sidx" => {
                count = count.saturating_add(1);
                found = found.or(Some(h));
            }
            b"moof" => {
                moofs = moofs.saturating_add(1);
                first_moof = first_moof.or(Some(h.start));
            }
            b"moov" => moov_end = moov_end.or(Some(h.end)),
            _ => {}
        }
    }
    let mut f = Fails::default();
    let placed = found.is_some_and(|x| {
        moov_end.is_some_and(|m| x.start >= m) && first_moof.is_none_or(|m| x.end <= m)
    });
    if count != 1 || !placed {
        f.fail(0, None);
    }
    let mt = cv
        .edits
        .iter()
        .find(|e| e.media_time >= 0)
        .map_or(0, |e| i128::from(e.media_time));
    let (mut refs, mut idx) = (0i64, None);
    if let Some(h) = found {
        let x = boxes::sidx(&mut r, &h)?;
        refs = i64::from(x.count);
        if x.version > 1
            || x.reference_id != cv.id
            || x.timescale != cv.timescale
            || x.first_offset != 0
        {
            f.fail(1, None);
        }
        if u64::from(x.count) != moofs || !tiled(&mut r, &h, &x, (end, len), io.cancel)? {
            f.fail(2, None);
        }
        idx = Some(Index {
            r: io.c(),
            pos: x.refs,
            end: h.end,
            left: x.count,
            at: h.end,
            cur: None,
            first: true,
            rem: 0,
            mt,
            ept: x.ept,
        });
    }

    let scan = if centry.is_some_and(|e| e.kind.0 == *b"av01") {
        Scan::Av1
    } else {
        Scan::Off
    };
    let mut signals = i64::from(centry.is_some_and(|e| DV_ENTRIES.contains(&&e.kind.0)));
    for c in walk.iter().flat_map(|w| &w.children) {
        signals += i64::from(dv_config(c));
    }
    let (mut scanned, mut broken) = (0u64, false);
    let iso = boxes::iso_limits(budget / 2);
    for x in cv.samples(io.c(), &iso, io.cancel) {
        let x = x.map_err(boxes::iso_err)?;
        boxes::check(io.cancel)?;
        scanned = scanned.saturating_add(1);
        match scan.dv(&mut r, x.range) {
            Ok(dv) => signals = signals.saturating_add(i64::from(dv)),
            Err(Error::Malformed) => broken = true,
            Err(e) => return Err(e),
        }
        if let Some(i) = idx.as_mut() {
            i.sample(&x, &mut f)?;
        }
    }
    if let Some(i) = idx.as_mut() {
        i.finish(&mut f)?;
    }
    let c = f.check(0);
    let sidx = Check {
        summary: [refs, c.summary[0]],
        ..c
    };
    let dolby = Check {
        ran: true,
        pass: signals == 0 && !broken,
        summary: [int(scanned), signals],
    };
    Ok([sidx, dolby])
}

/// The references of the `sidx` `x` (the box `h`) tile the file from the end of `h` to its end
/// as `moof` + `mdat` pairs, none of type 1. The top-level walk stops at `end` (a damaged tail).
fn tiled<R: Read + Seek>(
    r: &mut R,
    h: &Header,
    x: &boxes::Sidx,
    (end, len): (u64, u64),
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    let mut top = Children::file(end);
    while let Some(b) = top.next(r, cancel)? {
        if b.start == h.start {
            break;
        }
    }
    let (mut at, mut pos, mut ok) = (h.end, x.refs, true);
    for _ in 0..x.count {
        let (index, size, _, _) = boxes::sidx_ref(r, pos, h.end)?;
        pos = pos.saturating_add(12);
        let pair = match (top.next(r, cancel)?, top.next(r, cancel)?) {
            (Some(a), Some(b)) => {
                a.kind == *b"moof"
                    && b.kind == *b"mdat"
                    && a.start == at
                    && b.end == at.saturating_add(u64::from(size))
            }
            _ => false,
        };
        ok &= !index && pair;
        at = at.saturating_add(u64::from(size));
    }
    Ok(ok && at == len && top.next(r, cancel)?.is_none())
}

/// The `sidx` references walked in step with the copy video samples (`sidx` bits 2 to 5).
struct Index<'a, C> {
    r: Shared<'a, C>,
    /// The next reference, and the end of the `sidx`.
    pos: u64,
    end: u64,
    left: u16,
    /// Where the bytes of the next reference start.
    at: u64,
    cur: Option<Ref>,
    /// The next reference closed is the first.
    first: bool,
    /// The media time before the edit not yet taken off a reference.
    rem: u128,
    /// The copy edit's `media_time` (0 without edits).
    mt: i128,
    ept: u64,
}

/// One reference and the copy video samples in its bytes.
struct Ref {
    lo: u64,
    hi: u64,
    duration: u32,
    sap: u32,
    sum: u128,
    samples: u64,
    first_sync: bool,
    min_cts: Option<i128>,
}

impl<C: Read + Seek> Index<'_, C> {
    /// Opens the next reference; false when none is left.
    fn open(&mut self) -> Result<bool, Error> {
        if self.left == 0 {
            return Ok(false);
        }
        let (_, size, duration, sap) = boxes::sidx_ref(&mut self.r, self.pos, self.end)?;
        self.pos = self.pos.saturating_add(12);
        self.left -= 1;
        let hi = self.at.saturating_add(u64::from(size));
        self.cur = Some(Ref {
            lo: self.at,
            hi,
            duration,
            sap,
            sum: 0,
            samples: 0,
            first_sync: false,
            min_cts: None,
        });
        self.at = hi;
        Ok(true)
    }

    /// Checks the open reference against its samples. The first sets the clamp carry:
    /// `EPT = max(0, min_cts - mt)`, and `max(0, mt - min_cts)` comes off the durations.
    fn close(&mut self, f: &mut Fails) {
        let Some(c) = self.cur.take() else {
            return;
        };
        if c.samples == 0 || !c.first_sync || c.sap != SAP1 {
            f.fail(4, None);
        }
        if self.first {
            self.first = false;
            // Two i64 values in i128: no overflow.
            let m = c.min_cts.unwrap_or(0);
            if i128::from(self.ept) != (m - self.mt).max(0) {
                f.fail(5, None);
            }
            self.rem = u128::try_from((self.mt - m).max(0)).unwrap_or(0);
        }
        let cut = c.sum.min(self.rem);
        self.rem -= cut;
        if u128::from(c.duration) != c.sum - cut {
            f.fail(3, None);
        }
    }

    /// Adds a copy video sample to the reference whose bytes hold it.
    fn sample(&mut self, x: &Sample, f: &mut Fails) -> Result<(), Error> {
        while self.cur.as_ref().is_none_or(|c| x.range.offset >= c.hi) {
            self.close(f);
            if !self.open()? {
                f.fail(2, None);
                return Ok(());
            }
        }
        if let Some(c) = self.cur.as_mut() {
            if x.range.offset < c.lo {
                f.fail(2, None);
                return Ok(());
            }
            if c.samples == 0 {
                c.first_sync = x.sync;
            }
            c.samples = c.samples.saturating_add(1);
            c.sum = c.sum.saturating_add(u128::from(x.duration));
            // An i64 plus an i32 in i128: no overflow.
            let cts = i128::from(x.dts) + i128::from(x.cto);
            c.min_cts = Some(c.min_cts.map_or(cts, |m| m.min(cts)));
        }
        Ok(())
    }

    /// Closes the open reference and the references with no sample.
    fn finish(&mut self, f: &mut Fails) -> Result<(), Error> {
        self.close(f);
        while self.open()? {
            self.close(f);
        }
        Ok(())
    }
}

/// A level of the metadata walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    File,
    Moov,
    Trak,
    Mdia,
    Minf,
    Stbl,
}

impl Level {
    /// A box the copy rebuilds at this level, which the walk skips; `video` in the video `trak`.
    fn rebuilt(self, kind: &[u8; 4], video: bool) -> bool {
        match self {
            Level::File => matches!(
                kind,
                b"ftyp"
                    | b"mdat"
                    | b"moof"
                    | b"sidx"
                    | b"free"
                    | b"skip"
                    | b"wide"
                    | b"mfra"
                    | b"styp"
                    | b"ssix"
            ),
            Level::Moov => matches!(kind, b"mvhd" | b"mvex" | b"free" | b"skip" | b"wide"),
            Level::Trak => matches!(kind, b"tkhd" | b"edts" | b"tapt"),
            Level::Mdia => kind == b"mdhd",
            Level::Minf => {
                matches!(kind, b"vmhd" | b"smhd" | b"dinf") || (video && kind == b"stbl")
            }
            Level::Stbl => !matches!(kind, b"stsd" | b"sgpd"),
        }
    }

    /// The level inside a box of type `kind`, when the walk descends into it.
    fn inner(self, kind: &[u8; 4]) -> Option<Level> {
        match (self, kind) {
            (Level::File, b"moov") => Some(Level::Moov),
            (Level::Moov, b"trak") => Some(Level::Trak),
            (Level::Trak, b"mdia") => Some(Level::Mdia),
            (Level::Mdia, b"minf") => Some(Level::Minf),
            (Level::Minf, b"stbl") => Some(Level::Stbl),
            _ => None,
        }
    }
}

/// One box of a level of the metadata walk (32 bytes): its type, its index among the boxes of
/// that type before it (the track id for a `trak`) and its positions.
#[derive(Debug, Clone, Copy)]
struct Node {
    kind: [u8; 4],
    key: u32,
    start: u64,
    body: u64,
    end: u64,
}

impl Node {
    fn children(&self) -> Children {
        Children::of(&Header {
            kind: self.kind,
            start: self.start,
            body: self.body,
            end: self.end,
        })
    }

    fn whole(&self) -> Extent {
        Extent {
            offset: self.start,
            length: self.end.saturating_sub(self.start),
        }
    }
}

/// The metadata walk.
struct Meta<'a, S, C> {
    src: Shared<'a, S>,
    copy: Shared<'a, C>,
    cancel: &'a AtomicBool,
    /// The source video track id.
    video: u32,
    budget: usize,
    compared: i64,
    unequal: Vec<BoxPath>,
}

impl<S: Read + Seek, C: Read + Seek> Meta<'_, S, C> {
    /// Pairs the boxes of one level of each file by type and index (`trak` by id): a box that
    /// is not rebuilt is descended into or compared whole, and one in a single file is unequal.
    fn level(
        &mut self,
        lv: Level,
        (s, c): (Children, Children),
        path: BoxPath,
        video: bool,
    ) -> Result<(), Error> {
        let a = list(&mut self.src, s, (lv, video), &mut self.budget, self.cancel)?;
        let b = list(
            &mut self.copy,
            c,
            (lv, video),
            &mut self.budget,
            self.cancel,
        )?;
        for n in &a {
            let p = step(path, lv, n);
            let Some(m) = b.iter().find(|m| (m.kind, m.key) == (n.kind, n.key)) else {
                self.note(p)?;
                continue;
            };
            if let Some(inner) = lv.inner(&n.kind) {
                let v = video || (lv == Level::Moov && n.key == self.video);
                self.level(inner, (n.children(), m.children()), p, v)?;
            } else {
                self.compared = self.compared.saturating_add(1);
                let same = boxes::same(
                    &mut self.src,
                    n.whole(),
                    &mut self.copy,
                    m.whole(),
                    self.cancel,
                )?;
                if !same {
                    self.note(p)?;
                }
            }
        }
        for m in &b {
            if !a.iter().any(|n| (n.kind, n.key) == (m.kind, m.key)) {
                self.note(step(path, lv, m))?;
            }
        }
        let freed = (a.capacity() + b.capacity()).saturating_mul(size_of::<Node>());
        self.budget = self.budget.saturating_add(freed);
        Ok(())
    }

    fn note(&mut self, p: BoxPath) -> Result<(), Error> {
        boxes::push(&mut self.unequal, p, &mut self.budget)
    }
}

/// The path of the box `n` of the level `lv` under `path`.
fn step(path: BoxPath, lv: Level, n: &Node) -> BoxPath {
    if lv == Level::Moov && n.kind == *b"trak" {
        BoxPath {
            track: Some(n.key),
            ..path
        }
        .with(*b"trak", 0)
    } else {
        path.with(n.kind, n.key)
    }
}

/// The boxes of one level the copy does not rebuild, each charged to `budget`; `video` in the
/// video `trak`. The rebuilt boxes (`moof`, `mdat`, ...) are not kept.
fn list<R: Read + Seek>(
    r: &mut R,
    mut c: Children,
    (lv, video): (Level, bool),
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<Vec<Node>, Error> {
    let mut out: Vec<Node> = Vec::new();
    while let Some(h) = c.next(r, cancel)? {
        if lv.rebuilt(&h.kind, video) {
            continue;
        }
        let key = if lv == Level::Moov && h.kind == *b"trak" {
            let tkhd = boxes::child(r, &h, b"tkhd", cancel)?.ok_or(Error::Malformed)?;
            boxes::tkhd_id(r, &tkhd)?
        } else {
            let n = out.iter().filter(|n| n.kind == h.kind).count();
            u32::try_from(n).unwrap_or(u32::MAX)
        };
        let node = Node {
            kind: h.kind,
            key,
            start: h.start,
            body: h.body,
            end: h.end,
        };
        boxes::push(&mut out, node, budget)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::{
        Dim, Extra, RATE1, Timed, be, bx, cat, entry as visual, fbx, head_bytes, hvcc, moov, mp4a,
        nclc, nclx, sbgp_box, sgpd, t35, tapt, trak_extra, udta_meta,
    };
    use std::io::Cursor;

    static GO: AtomicBool = AtomicBool::new(false);

    const L: Limits = Limits {
        max_alloc: 64 << 20,
    };

    /// A 90-degree rotation.
    const MATRIX: [i32; 9] = [0, 0x1_0000, 0, -0x1_0000, 0, 0, 0, 0, 0x4000_0000];

    const DIMS: [Dim; 3] = [
        (*b"clef", 0, 0, 64 << 16, 48 << 16),
        (*b"prof", 0, 0, 64 << 16, 48 << 16),
        (*b"enof", 0, 0, 64 << 16, 48 << 16),
    ];

    fn go(src: &[u8], copy: &[u8]) -> Result<Tracks, Error> {
        check(Cursor::new(src), Cursor::new(copy), &L, &GO)
    }

    fn pasp() -> Vec<u8> {
        bx(b"pasp", &be(&[1, 1]))
    }

    fn mdcv() -> Vec<u8> {
        bx(b"mdcv", &[1; 24])
    }

    fn clli() -> Vec<u8> {
        bx(b"clli", &[0, 100, 0, 50])
    }

    fn amve() -> Vec<u8> {
        bx(b"amve", &be(&[100, 0x0001_0001]))
    }

    fn clap(w: u32, wd: u32) -> Vec<u8> {
        bx(b"clap", &be(&[w, wd, 44, 1, 0, 1, 0, 1]))
    }

    /// The source video entry children.
    fn kids() -> Vec<Vec<u8>> {
        vec![
            hvcc(),
            nclx(1, 1, 1, false),
            pasp(),
            bx(b"fiel", &[1, 0]),
            mdcv(),
            clli(),
            amve(),
            clap(60, 1),
        ]
    }

    /// The source video track: a 64x48 `hvc1` entry, 4 samples of 10 at 600.
    fn video(children: &[Vec<u8>]) -> Timed {
        Timed {
            id: 1,
            handler: *b"vide",
            entry: visual(b"hvc1", children),
            ts: 600,
            edits: Vec::new(),
            stts: vec![10; 4],
            ctts: None,
            tkhd: 67,
            mdhd: None,
            size: 6,
        }
    }

    /// The source video `tkhd` fields (the rotation, 64x48) and `tapt`.
    fn video_extra() -> Extra {
        let m: Vec<u32> = MATRIX
            .iter()
            .map(|v| u32::from_be_bytes(v.to_be_bytes()))
            .collect();
        Extra {
            tkhd: [vec![0; 16], be(&m), be(&[64 << 16, 48 << 16])].concat(),
            trak: vec![tapt(&DIMS)],
            ..Extra::default()
        }
    }

    /// The source audio track: 3 samples of 1024 at 48000, all in one `roll` group.
    fn audio() -> Timed {
        Timed {
            id: 2,
            handler: *b"soun",
            entry: mp4a(),
            ts: 48000,
            edits: Vec::new(),
            stts: vec![1024; 3],
            ctts: None,
            tkhd: 64,
            mdhd: None,
            size: 6,
        }
    }

    fn audio_extra() -> Extra {
        Extra {
            stbl: vec![sgpd(b"roll"), sbgp_box(b"roll", &[(3, 1)])],
            ..Extra::default()
        }
    }

    /// A file of `traks` whose samples are four HEVC samples of one IDR NAL unit (both tracks
    /// read the same bytes), with a `moov` `udta`, then a top-level `uuid` and `free`.
    fn file(traks: &[Vec<u8>]) -> Vec<u8> {
        let data = [0, 0, 0, 2, 0x26, 1].repeat(4);
        let moov = moov(&[traks.concat(), udta_meta()]);
        cat(&[
            &head_bytes(&data),
            &moov,
            &bx(b"uuid", &[9; 16]),
            &bx(b"free", &[0; 4]),
        ])
    }

    fn source() -> Vec<u8> {
        file(&[
            trak_extra(&video(&kids()), &video_extra()),
            trak_extra(&audio(), &audio_extra()),
        ])
    }

    /// The copy as isobmff-rs's writer makes it from `src`: a 32x24 `av01` track with the
    /// entry children, `clap` and `tapt` scaled, the audio track and the raw boxes copied, in
    /// two fragments (video 0 and 1 with audio 0 and 1, then video 2 and 3 with audio 2). Each
    /// video sample is `vdata`; `edit` changes the video track first.
    fn copy_with(
        src: &[u8],
        vdata: &[u8],
        edit: impl FnOnce(&mut isobmff::Av1Track<'_>),
    ) -> Vec<u8> {
        let iso = isobmff::Limits::default();
        let m = isobmff::read_movie(Cursor::new(src), &iso, &GO).unwrap();
        let (v, a) = (&m.tracks[0], &m.tracks[1]);
        let at = |e: Extent| &src[e.offset as usize..e.end().unwrap() as usize];
        let audio = [isobmff::CopiedTrack::read(&m, a, Cursor::new(src), &iso, &GO).unwrap()];
        let raw = isobmff::RawHead::read(&m, Cursor::new(src), &iso, &GO).unwrap();
        let aperture = isobmff::TrackAperture::read(v)
            .unwrap()
            .map(|t| t.scaled((64, 48), (32, 24)).unwrap());
        let (p, md, cl, am) = (pasp(), mdcv(), clli(), amve());
        let mut video = isobmff::Av1Track {
            header: isobmff::TrackHeader {
                tkhd: at(v.tkhd),
                mdhd: at(v.mdhd),
                hdlr: at(v.hdlr),
                edits: &[],
                start: 0,
            },
            width: 32 << 16,
            height: 24 << 16,
            entry_width: 32,
            entry_height: 24,
            av1c: &[0x81, 0x00, 0x0c, 0x00],
            colr: isobmff::Nclx {
                primaries: 1,
                transfer: 1,
                matrix: 1,
                full_range: false,
            },
            pasp: Some(&p),
            mdcv: Some(&md),
            clli: Some(&cl),
            amve: Some(&am),
            clap: Some(isobmff::Clap {
                width_n: 30,
                width_d: 1,
                height_n: 22,
                height_d: 1,
                horiz_off_n: 0,
                horiz_off_d: 1,
                vert_off_n: 0,
                vert_off_d: 1,
            }),
            tapt: aperture,
        };
        edit(&mut video);
        let spec = isobmff::MovieSpec {
            mvhd: at(m.mvhd),
            video,
            audio: &audio,
            raw: Some(&raw),
        };
        let samples: Vec<Sample> = a
            .samples(Cursor::new(src), &iso, &GO)
            .map(Result::unwrap)
            .collect();
        let mut w = isobmff::MovieWriter::new(Vec::new(), &spec, &iso, &GO).unwrap();
        for i in 0..4usize {
            if i == 2 {
                w.cut().unwrap();
            }
            let key = i.is_multiple_of(2);
            let s = isobmff::WriteSample {
                duration: 10,
                cto: 0,
                flags: isobmff::video_flags(key, key, false),
            };
            w.push(1, s, vdata).unwrap();
            if let Some(x) = samples.get(i) {
                w.push(2, isobmff::WriteSample::copy(x), at(x.range))
                    .unwrap();
            }
        }
        let (top, body) = w.finish().unwrap();
        [top, body].concat()
    }

    fn copy(src: &[u8]) -> Vec<u8> {
        copy_with(src, &[0x12, 0], |_| {})
    }

    /// The position of the `n`-th `kind` in `f`.
    fn find(f: &[u8], kind: &[u8; 4], n: usize) -> usize {
        f.windows(4)
            .enumerate()
            .filter(|(_, w)| *w == kind)
            .nth(n)
            .unwrap()
            .0
    }

    fn ok(a: i64, b: i64) -> Check {
        Check {
            ran: true,
            pass: true,
            summary: [a, b],
        }
    }

    fn fails(a: i64, b: i64) -> Check {
        Check {
            pass: false,
            ..ok(a, b)
        }
    }

    fn code(kind: &[u8; 4]) -> i64 {
        i64::from(u32::from_be_bytes(*kind))
    }

    #[test]
    fn copy_written_by_isobmff_passes() {
        let src = source();
        let want = Tracks {
            tracks: ok(0, 0),
            samples: ok(0, 0),
            headers: ok(0, 0),
            rotation: ok(2, 0),
            colour: ok(0, (1 << 33) | (1 << 17) | (1 << 1)),
            entry: ok(0, 0),
            aperture: ok(0, 3),
            metadata: ok(6, 0),
            sidx: ok(2, 0),
            dolby: ok(4, 0),
            unequal: Vec::new(),
        };
        assert_eq!(go(&src, &copy(&src)), Ok(want));
    }

    #[test]
    fn source_errors() {
        let good = copy(&source());
        let with_video = |children: &[Vec<u8>]| {
            file(&[
                trak_extra(&video(children), &video_extra()),
                trak_extra(&audio(), &audio_extra()),
            ])
        };
        let with_audio = |t: &Timed, x: &Extra| {
            file(&[
                trak_extra(&video(&kids()), &video_extra()),
                trak_extra(t, x),
            ])
        };
        let two = file(&[
            trak_extra(&video(&kids()), &video_extra()),
            trak_extra(
                &Timed {
                    id: 3,
                    ..video(&kids())
                },
                &Extra::default(),
            ),
        ]);
        let count = Err(Error::Unsupported(Feature::VideoTrackCount));
        assert_eq!(go(&two, &good), count);
        let mut zero = kids();
        zero[7] = clap(60, 0);
        assert_eq!(go(&with_video(&zero), &good), Err(SAMPLE_ENTRY));
        let mut src = source();
        let p = find(&src, b"hvc1", 0);
        src[p + 29] = 0;
        assert_eq!(go(&src, &good), Err(Error::Unsupported(Feature::Size)));
        let tapt_audio = Extra {
            trak: vec![tapt(&DIMS)],
            ..audio_extra()
        };
        assert_eq!(go(&with_audio(&audio(), &tapt_audio), &good), Err(APERTURE));
        let mut sdtp = audio_extra();
        sdtp.stbl.push(fbx(b"sdtp", 0, &[0; 3]));
        assert_eq!(go(&with_audio(&audio(), &sdtp), &good), Err(SAMPLE_TABLE));
        let mut dv = kids();
        dv.push(bx(b"dvcC", &[0; 24]));
        assert_eq!(go(&with_video(&dv), &good), Err(DOLBY));
        // An RPU NAL unit (type 62) in the first sample, then a NAL length past the sample.
        let mut src = source();
        src[28] = 0x7C;
        assert_eq!(go(&src, &good), Err(DOLBY));
        let mut src = source();
        src[27] = 9;
        assert_eq!(go(&src, &good), Err(Error::Malformed));
        let mut src = source();
        src[p..p + 4].copy_from_slice(b"vp09");
        assert_eq!(go(&src, &good), Err(CODEC));
        let three = Timed {
            edits: vec![(10, -1, RATE1), (10, -1, RATE1), (10, 0, RATE1)],
            ..audio()
        };
        let edit_list = Err(Error::Unsupported(Feature::EditList));
        assert_eq!(go(&with_audio(&three, &audio_extra()), &good), edit_list);
        // A damaged tail: 4 bytes, short of a box header.
        let mut src = source();
        src.extend_from_slice(&[0, 0, 0, 99]);
        assert_eq!(go(&src, &good), Err(Error::Malformed));
    }

    #[test]
    fn entry_colour_and_aperture_failures() {
        let src = source();
        let run = |edit: fn(&mut isobmff::Av1Track<'_>)| {
            go(&src, &copy_with(&src, &[0x12, 0], edit)).unwrap()
        };
        let t = run(|v| v.colr.full_range = true);
        assert_eq!(t.colour, fails(8, (1 << 33) | (1 << 17) | (1 << 1) | 1));
        assert_eq!(run(|v| v.colr.primaries = 9).colour.summary[0], 4);
        // A source `nclc` has no range bit to compare.
        let mut qt = kids();
        qt[1] = nclc(1, 1, 1);
        let qt = file(&[
            trak_extra(&video(&qt), &video_extra()),
            trak_extra(&audio(), &audio_extra()),
        ]);
        let c = copy_with(&qt, &[0x12, 0], |v| v.colr.full_range = true);
        assert_eq!(go(&qt, &c).unwrap().colour.summary[0], 0);
        assert_eq!(run(|v| v.pasp = None).entry, fails(16, code(b"pasp")));
        fn wide(v: &mut isobmff::Av1Track<'_>) {
            if let Some(c) = v.clap.as_mut() {
                c.width_n = 31;
            }
        }
        assert_eq!(run(wide).entry, fails(64, code(b"clap")));
        assert_eq!(run(|v| v.tapt = None).aperture, fails(1, 0));
        assert_eq!(run(|v| v.width = 33 << 16).headers, fails(4, 1));
        let mut c = copy(&src);
        let p = find(&c, b"mdcv", 0);
        c[p + 4] ^= 1;
        assert_eq!(go(&src, &c).unwrap().entry, fails(32, code(b"mdcv")));
        let mut c = copy(&src);
        let p = find(&c, b"clef", 0);
        c[p + 11] ^= 1;
        assert_eq!(go(&src, &c).unwrap().aperture, fails(8, 3));
    }

    #[test]
    fn copy_byte_failures() {
        let src = source();
        let good = copy(&src);
        let patched = |kind: &[u8; 4], n: usize, at: usize, f: fn(&mut u8)| {
            let mut c = good.clone();
            f(&mut c[find(&good, kind, n) + at]);
            go(&src, &c).unwrap()
        };
        // The last byte of the first matrix value of the video `tkhd` (version 0).
        assert_eq!(patched(b"tkhd", 0, 47, |b| *b ^= 1).rotation, fails(2, 1));
        // The `mvhd` duration.
        assert_eq!(patched(b"mvhd", 0, 23, |b| *b ^= 1).headers, fails(64, 0));
        // The first audio sample, after the 4 video bytes of the first fragment.
        assert_eq!(patched(b"mdat", 0, 12, |b| *b ^= 1).samples, fails(2, 2));
        // The group index of the run of the second fragment's `sbgp`.
        assert_eq!(patched(b"sbgp", 1, 23, |b| *b = 2).samples, fails(64, 2));
        // The `sidx` earliest presentation time.
        assert_eq!(patched(b"sidx", 0, 19, |b| *b = 1).sidx, fails(2, 32));
        assert_eq!(patched(b"soun", 0, 1, |b| *b = b'b').tracks, fails(4, 2));
        let t = patched(b"uuid", 0, 3, |b| *b = b'e');
        assert_eq!(t.metadata, fails(5, 2));
        let paths: Vec<String> = t.unequal.iter().map(ToString::to_string).collect();
        assert_eq!(paths, ["uuid#0", "uuie#0"]);
    }

    #[test]
    fn dolby_scan_of_the_copy() {
        let src = source();
        let rpu = [&[0x12, 0][..], &t35(0xB5, 0x003B)].concat();
        assert_eq!(
            go(&src, &copy_with(&src, &rpu, |_| {})).unwrap().dolby,
            fails(4, 4)
        );
        // An OBU size past the sample.
        let broken = go(&src, &copy_with(&src, &[0x12, 5], |_| {})).unwrap();
        assert_eq!(broken.dolby, fails(4, 0));
    }

    #[test]
    fn copy_without_video() {
        let src = source();
        let c = file(&[trak_extra(&audio(), &audio_extra())]);
        let t = go(&src, &c).unwrap();
        assert_eq!(t.tracks, fails(0b1011, 1));
        for x in [t.colour, t.entry, t.aperture, t.sidx, t.dolby] {
            assert_eq!(x, SKIPPED);
        }
    }

    #[test]
    fn limits_and_cancel() {
        let src = source();
        let c = copy(&src);
        let none = Limits { max_alloc: 0 };
        let r = check(
            Cursor::new(src.as_slice()),
            Cursor::new(c.as_slice()),
            &none,
            &GO,
        );
        assert_eq!(r, Err(Error::LimitExceeded));
        let stop = AtomicBool::new(true);
        let r = check(
            Cursor::new(src.as_slice()),
            Cursor::new(c.as_slice()),
            &L,
            &stop,
        );
        assert_eq!(r, Err(Error::Cancelled));
    }

    #[test]
    fn box_paths() {
        let moov = BoxPath::ROOT.with(*b"moov", 0);
        let hdlr = BoxPath {
            track: Some(1),
            ..moov
        }
        .with(*b"trak", 0)
        .with(*b"mdia", 0)
        .with(*b"minf", 0)
        .with(*b"hdlr", 0);
        assert_eq!(hdlr.to_string(), "moov/trak@1/mdia/minf/hdlr#0");
        let odd = BoxPath::ROOT.with(*b"moov", 1).with(*b"u\0id", 2);
        assert_eq!(odd.to_string(), "moov#1/u?id#2");
        let deep = (0..8).fold(BoxPath::ROOT, |p, i| p.with(*b"udta", i));
        assert_eq!(deep.depth, 6);
    }
}
