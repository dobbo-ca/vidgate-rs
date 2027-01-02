//! The track and box checks of a copy against its source (`docs/tracks.md`): the tracks, the
//! samples of every track that is not video, the movie and track headers, the rotation, the
//! video sample entry (colour, children, aperture), the metadata boxes, the segment index and a
//! Dolby Vision scan. A problem in the source is an `Err`; a problem in the copy is a failed
//! [`Check`].

use std::cell::RefCell;
use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::{Clap, Colr, Extent, FourCc, Movie, Sample, SampleEntry, Tapt, Track};

use crate::av1::{self, hevc_err, read_into};
use crate::boxes::{self, Children, Header, Shared};
use crate::chan;
use crate::dolby::{self, Scan};
use crate::dovi_carry;
use crate::entry::{self, Child, EntryCheck, Fail};
use crate::level;
use crate::mp4a;
use crate::other;
use crate::rate;
use crate::timing::{Fails, SKIPPED, edit_kept, int, is_audio, lead, movie, shape};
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
/// The most `sbgp` boxes the `stbl` of a source track that is not video may have: each one walks
/// the copy track again.
const MAX_SBGP: usize = 16;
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
    /// table or sample group box on the copy video track; 5 the copy's track ids in file order
    /// are not the video id, then the ids of the source tracks that are not video in the
    /// source's order.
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
    /// The Dolby Vision scan of the copy: `[copy video samples scanned, signals]`. For a Dolby
    /// Vision 8.4 source, the copy's Dolby Vision entry and level instead (`docs/tracks.md`,
    /// check 6 of a copy): bits 0 not one `av01` entry with exactly one `dvvC` and no `dvcC` or
    /// `dvwC`; 1 the `dvvC` is not the 24-byte record of profile 10 at level `L` that the crate
    /// builds; 2 no level fits the copy's size and rate, or `L` is above 09.
    /// `summary = [bits, L or 0]`.
    pub dolby: Check,
    /// The paths of the boxes `metadata` found not equal (missing, added or different), source
    /// order first.
    pub unequal: Vec<BoxPath>,
    /// The metadata items inside the unequal `udta` and `meta` boxes (`docs/tracks.md`, Items):
    /// each child of an `ilst`, `keys`, `meta` or `udta` that is not equal or is in one file
    /// only, or a whole box whose children cannot be read. Not a pass input.
    pub items: Vec<BoxPath>,
    /// The copy's metadata items: the children of each `ilst` in a `meta` of the copy's `moov`,
    /// of a `trak` in it, or of a `udta` of either.
    pub item_count: u64,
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
/// and after any other step whose index is not 0. A type with a byte other than an ASCII letter,
/// digit or space prints as 8 hex digits (`u\0id` as `75006964`), so a path holds only those
/// characters and `/`, `#` and `@`.
impl std::fmt::Display for BoxPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = usize::from(self.depth);
        for (i, (kind, index)) in self.steps.iter().take(n).enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            if kind.iter().all(|&b| b.is_ascii_alphanumeric() || b == b' ') {
                kind.iter()
                    .try_for_each(|&b| write!(f, "{}", char::from(b)))?;
            } else {
                write!(f, "{:08x}", u32::from_be_bytes(*kind))?;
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
    /// A Dolby Vision 8.4 source.
    dv: bool,
}

/// Checks the tracks and boxes of `copy` against `source` (`docs/tracks.md`).
///
/// Memory: what isobmff-rs charges for the two movies, the child lists of the two video sample
/// entries, the per-level child lists of the metadata walk and its item walk (32 bytes a box),
/// the `unequal` and `items` paths, the index of the copy's `traf` boxes of the tracks that are
/// not video and the isobmff-rs walk windows, all within
/// `limits.max_alloc`; the source and copy sample walks run side by side and each gets half of
/// what is left. Counting the copy's items allocates nothing. Two 4 KiB stack buffers compare
/// bytes. Nothing grows with the number of samples, and only the `traf` index with the number of
/// fragments. The cancel flag is checked at every box of the own reader, every 4 KiB of a
/// compare, every sample and in every isobmff-rs walk.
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
/// box in a fragment; `Unsupported(DolbyVision)` for any Dolby Vision signal of a source that is
/// not a Dolby Vision 8.4 source, or a rule of one that its configuration, base layer or a sample's
/// RPU breaks (`docs/tracks.md`, source check 6), `Unsupported(Codec)` for a video entry the scan
/// cannot read, and [`Error::Malformed`] for an HEVC or AV1 sample whose framing does not tile it;
/// `Unsupported(EditList)` for an edit list shape other than `[]`, `[edit]` or `[empty, edit]`;
/// `Unsupported(Timing)` for an empty edit on a track that is not video in a movie of timescale 0;
/// [`Error::Malformed`] for an `mvhd`, `tkhd`, `mdhd` or `stbl` `sbgp` the own reader cannot read,
/// and `Unsupported(SampleTable)` for a `stbl` with more than 16 `sbgp` boxes on a track that is
/// not video;
/// then, in one walk of the top-level boxes, `Unsupported(SampleTable)` for a `minf` `hdlr` that is
/// not a QuickTime data handler (`dhlr`) and [`Error::Malformed`] for one too short to say or a
/// damaged tail; `Unsupported(AudioCodec)` for an audio `mp4a` entry of version 1 or 2 that cannot
/// be written as an entry of version 0, or whose `chan` order differs from its `esds` channel order
/// (`docs/tracks.md`, source check 10; [`Error::Malformed`] for a `chan` that is not version 0 or
/// not 24 + 20n bytes); last, `Unsupported(TrackType)`,
/// `Unsupported(SampleEntryBox)`, `Unsupported(Container)` or `Unsupported(Timing)` for a track
/// that is not video and that the copy cannot carry as audio, `meta` or `tmcd`, and
/// `Unsupported(Container)` or [`Error::Malformed`] for a `tref` (`docs/tracks.md`, source check
/// 11). These run before the copy is read. For
/// either file: [`Error::Container`], [`Error::Malformed`] (the own reader),
/// [`Error::LimitExceeded`], [`Error::Cancelled`], [`Error::Io`].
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
    // The copy writes the video track, then the others in the source's order.
    let ids = dst.tracks.iter().map(|t| t.id);
    let others = src.tracks.iter().map(|t| t.id).filter(|&i| i != video.id);
    if !ids.eq(std::iter::once(video.id).chain(others)) {
        tr.fail(5, None);
    }

    // Samples of the tracks that are not video, and their `mdhd` durations.
    let mut sm = Fails::default();
    let mut hd = Fails::default();
    let mut left = budget;
    let trafs = trafs(&mut cr, video.id, end, &mut left, cancel)?;
    for st in src.tracks.iter().filter(|t| t.id != video.id) {
        let Some(ct) = dst.track(st.id) else {
            continue;
        };
        let at = id(st);
        let sum = pair(&io, (st, ct), left, &mut sm, at)?;
        if u128::from(ct.duration) != sum {
            hd.fail(4, at);
        }
        if !is_audio(st) && !edit_kept(&st.edits, &ct.edits)? {
            sm.fail(8, at);
        }
        if !groups(&io, st, ct, &trafs)? {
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
        items: Vec::new(),
    };
    let slen = boxes::len(&mut sr)?;
    let files = (Children::file(slen), Children::file(end));
    meta.level(Level::File, files, BoxPath::ROOT, false)?;
    let unequal = i64::try_from(meta.unequal.len()).unwrap_or(i64::MAX);
    let item_count = item_count(&mut cr, end, cancel)?;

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
        items: meta.items,
        item_count,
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
    if DV_ENTRIES.contains(&&ventry.kind.0) {
        return Err(DOLBY);
    }
    // A Dolby Vision 8.4 source: an `hvc1` entry with one configuration child. `dv` holds the
    // VUI full-range flag its RPUs must match.
    let mut configs = walk.children.iter().filter(|c| dv_config(c));
    let dv = match (configs.next(), configs.next()) {
        (None, _) => None,
        (Some(c), None) if ventry.kind.0 == *b"hvc1" => {
            Some(dv_source(&mut r, ventry, c, *budget, io.cancel)?)
        }
        _ => return Err(DOLBY),
    };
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
        if dv.is_some() {
            rate::charge::<u8>(dovi_carry::SAMPLE, budget)?;
        }
        let iso = boxes::iso_limits(*budget);
        let mut nal = Vec::new();
        for x in video.samples(io.s(), &iso, io.cancel) {
            let x = x.map_err(boxes::iso_err)?;
            boxes::check(io.cancel)?;
            if let (Some(full), Scan::Hevc(n)) = (dv, scan) {
                dovi_carry::sample(&mut r, x.range, n, full, &mut nal, io.cancel)?;
            } else if scan.dv(&mut r, x.range)? {
                return Err(DOLBY);
            }
        }
    }
    for t in &src.tracks {
        let (e, _) = shape(&t.edits)?;
        // The copy keeps the empty edit of a track that is not video; in a movie of timescale 0
        // it has no duration: `Timing`, as `timing::check` says.
        if t.id != video.id {
            lead(e, t.timescale, src.timescale)?;
        }
    }
    // The own reads of the headers and the `stbl` `sbgp` boxes the copy is compared with.
    boxes::timed(&mut r, &src.mvhd, 4)?;
    for t in &src.tracks {
        boxes::timed(&mut r, &t.tkhd, 8)?;
        boxes::timed(&mut r, &t.mdhd, 4)?;
        let stbl = t.other_boxes.get(..t.fragment_other_from);
        for (i, (_, e)) in stbl
            .unwrap_or_default()
            .iter()
            .filter(|(k, _)| k.0 == *b"sbgp")
            .enumerate()
        {
            if t.id != video.id && i >= MAX_SBGP {
                return Err(SAMPLE_TABLE);
            }
            let h = whole(&mut r, *e)?;
            boxes::sbgp(&mut r, &h)?;
        }
    }
    // The own top-level walk: a damaged tail is `Malformed`, and each `minf` `hdlr` of the
    // `moov` must be a data handler.
    let mut top = Children::file(boxes::len(&mut r)?);
    while let Some(h) = top.next(&mut r, io.cancel)? {
        if h.kind == *b"moov" && !data_handlers(&mut r, &h, io.cancel)? {
            return Err(SAMPLE_TABLE);
        }
    }
    mp4a::check(&mut r, src, *budget, io.cancel)?;
    chan::check(&mut r, src, *budget, io.cancel)?;
    other::check(&mut r, src, *budget, io.cancel)?;
    Ok(Source {
        video,
        walk,
        size,
        dv: dv.is_some(),
    })
}

/// A Dolby Vision 8.4 source (`docs/tracks.md`, source check 6): the 24-byte configuration
/// child `c` of the entry `e` (`dovi_carry::config`), then the base layer that its `hvcC`
/// describes: 10-bit luma and chroma, primaries 9, matrix 9 and transfer 18. Returns the VUI
/// full-range flag. A broken rule is `Unsupported(DolbyVision)`; an `hvcC` that hevc-rs cannot
/// probe fails as `av1::check` reports it.
fn dv_source<R: Read + Seek>(
    r: &mut R,
    e: &SampleEntry,
    c: &Child,
    budget: usize,
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    if c.length != 32 {
        return Err(DOLBY);
    }
    let end = c.offset.saturating_add(c.length);
    let payload: [u8; 24] = boxes::bytes(r, c.offset.saturating_add(8), end)?;
    dovi_carry::config(&payload, c.kind, cancel)?;
    let Some(isobmff::PropValue::Hvcc(h)) = e.config().map(|p| &p.value) else {
        return Err(CODEC);
    };
    let mut bytes = Vec::new();
    read_into(r, h.raw, &mut bytes, budget)?;
    let hl = ::hevc::Limits {
        max_alloc: budget.saturating_sub(bytes.len()),
        max_threads: 1,
        ..::hevc::Limits::default()
    };
    let info = ::hevc::probe_hvcc(&bytes, &hl).map_err(hevc_err)?;
    let vui = info.vui.ok_or(DOLBY)?;
    let ok = info.bit_depth_luma == 10
        && info.bit_depth_chroma == 10
        && vui.colour_primaries == 9
        && vui.matrix_coeffs == 9
        && vui.transfer_characteristics == 18;
    if !ok {
        return Err(DOLBY);
    }
    Ok(vui.video_full_range)
}

/// Every `hdlr` in the `minf` of each `trak` of `moov` is a QuickTime data handler: component
/// type `dhlr`, the 4 bytes after the version and flags. A copy rebuilds the `minf` without one.
fn data_handlers<R: Read + Seek>(
    r: &mut R,
    moov: &Header,
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    let mut traks = Children::of(moov);
    while let Some(trak) = traks.next(r, cancel)? {
        if trak.kind != *b"trak" {
            continue;
        }
        let Some(mdia) = boxes::child(r, &trak, b"mdia", cancel)? else {
            continue;
        };
        let Some(minf) = boxes::child(r, &mdia, b"minf", cancel)? else {
            continue;
        };
        let mut c = Children::of(&minf);
        while let Some(h) = c.next(r, cancel)? {
            if h.kind == *b"hdlr" {
                let kind: [u8; 4] = boxes::bytes(r, h.body.saturating_add(4), h.end)?;
                if kind != *b"dhlr" {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

pub(crate) fn is_video(t: &Track) -> bool {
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

/// The `tkhd` duration of a copy track from its own facts, in the movie timescale `mvhd_ts`:
/// without edits the media duration rounded up; with edits the sum of their
/// `segment_duration`, where a last edit of 0 runs from its `media_time` to the end of the media
/// (`first` is the first decode time), rounded up (ISO/IEC 14496-12 8.6.6). `None` for a
/// timescale of 0, an overflow or a negative span.
fn tkhd_duration(t: &Track, first: Option<i64>, mvhd_ts: u32) -> Option<u128> {
    let ts = u128::from(t.timescale);
    if ts == 0 {
        return None;
    }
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
/// bits 0 to 5); returns the sum of the copy's durations.
fn pair<S: Read + Seek, C: Read + Seek>(
    io: &Io<'_, S, C>,
    (st, ct): (&Track, &Track),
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
        if x.dts != y.dts {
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
/// `traf` has an `sgpd`, an `sbgp` of another type, or runs past its samples. `trafs` is that of
/// [`trafs`].
fn groups<S: Read + Seek, C: Read + Seek>(
    io: &Io<'_, S, C>,
    st: &Track,
    ct: &Track,
    trafs: &[(u32, Header)],
) -> Result<bool, Error> {
    let mut sr = io.s();
    let stbl = st
        .other_boxes
        .get(..st.fragment_other_from)
        .unwrap_or_default();
    let from = trafs.partition_point(|&(id, _)| id < ct.id);
    let to = trafs.partition_point(|&(id, _)| id <= ct.id);
    let trafs = trafs.get(from..to).unwrap_or_default();
    // At most `MAX_SBGP` of them.
    let mut keys = [None; MAX_SBGP];
    let boxes = stbl.iter().filter(|(k, _)| k.0 == *b"sbgp");
    for ((_, e), key) in boxes.zip(&mut keys) {
        let h = whole(&mut sr, *e)?;
        let g = boxes::sbgp(&mut sr, &h)?;
        *key = Some(g.key);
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
            key: g.key,
            trafs: trafs.iter(),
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
    for (_, traf) in trafs {
        let mut c = Children::of(traf);
        while let Some(h) = c.next(&mut cr, io.cancel)? {
            if h.kind == *b"sgpd" {
                return Ok(false);
            }
            if h.kind == *b"sbgp" && !keys.contains(&Some(boxes::sbgp(&mut cr, &h)?.key)) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The `traf` boxes of the copy tracks other than `video`, with their track ids, sorted by id and
/// then file order. One walk, so that no track walks the file again; charged to `budget`.
fn trafs<R: Read + Seek>(
    r: &mut R,
    video: u32,
    end: u64,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<Vec<(u32, Header)>, Error> {
    let mut out = Vec::new();
    let mut top = Children::file(end);
    while let Some(moof) = top.next(r, cancel)? {
        if moof.kind != *b"moof" {
            continue;
        }
        let mut c = Children::of(&moof);
        while let Some(traf) = c.next(r, cancel)? {
            if traf.kind != *b"traf" {
                continue;
            }
            let id = traf_id(r, &traf, cancel)?;
            if id != video {
                boxes::push(&mut out, (id, traf), budget)?;
            }
        }
    }
    out.sort_unstable_by_key(|(id, h)| (*id, h.start));
    Ok(out)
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

/// The runs of a copy track: each of its `trafs` in file order, its `sbgp` of `key`, then index 0
/// up to its `trun` samples.
struct CopyRuns<'a, C> {
    r: Shared<'a, C>,
    cancel: &'a AtomicBool,
    key: ([u8; 4], Option<u32>),
    trafs: std::slice::Iter<'a, (u32, Header)>,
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
        let Some((_, traf)) = self.trafs.next() else {
            return Ok(false);
        };
        let (mut n, mut found) = (0u64, false);
        let mut c = Children::of(traf);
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
        Ok(true)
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
    let [sidx, mut dolby] = index(io, (cv, dst.timescale), centry, walk.as_ref(), end, *budget)?;
    if s.dv {
        dolby = dv_copy(io, cv, centry, walk.as_ref(), *budget)?;
    }
    Ok([colour, entry_check, aperture, sidx, dolby])
}

/// `dolby` of the copy video track `cv` of a Dolby Vision 8.4 source (`docs/tracks.md`, check 6
/// of a copy): one `av01` entry with exactly one `dvvC` and no other configuration box (bit 0);
/// that `dvvC` is a 32-byte box whose payload is [`dolby::dvvc`] at the level `L` of
/// [`av1::dv_level`] (bit 1); `L` is found and at most [`level::DV_HIGHEST`] (bit 2).
fn dv_copy<S, C: Read + Seek>(
    io: &Io<'_, S, C>,
    cv: &Track,
    centry: Option<&SampleEntry>,
    walk: Option<&EntryCheck>,
    budget: usize,
) -> Result<Check, Error> {
    let kids = walk.map_or(&[][..], |w| w.children.as_slice());
    let mut dvvcs = kids.iter().filter(|c| c.kind == *b"dvvC");
    let one = match (dvvcs.next(), dvvcs.next()) {
        (Some(c), None) => Some(c),
        _ => None,
    };
    let other = kids.iter().any(|c| dv_config(c) && c.kind != *b"dvvC");
    let av01 = cv.entries.len() == 1 && centry.is_some_and(|e| e.kind.0 == *b"av01");
    let mut bits = 0;
    if !av01 || one.is_none() || other {
        bits |= 1;
    }
    let found = match centry {
        Some(e) => av1::dv_level(cv, e, io.c(), budget, io.cancel)?,
        None => None,
    };
    let l = found.map_or(0, |f| f.level);
    if found.is_none() || l > level::DV_HIGHEST {
        bits |= 4;
    }
    if let Some(c) = one {
        let (at, end) = (
            c.offset.saturating_add(8),
            c.offset.saturating_add(c.length),
        );
        let same = match found {
            Some(_) if c.length == 32 => {
                boxes::bytes::<_, 24>(&mut io.c(), at, end)? == dolby::dvvc(l)
            }
            _ => false,
        };
        if !same {
            bits |= 2;
        }
    }
    Ok(Check {
        ran: true,
        pass: bits == 0,
        summary: [bits, i64::from(l)],
    })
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
        // A copy of a Dolby Vision 8.4 source also has its `dvvC` (`dolby` checks it).
        let listed = COPY_CHILDREN.contains(&&c.kind) || (s.dv && c.kind == *b"dvvC");
        if again || !listed {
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
/// and through the Dolby Vision scan. `cv` is the copy video track and its movie timescale.
fn index<S, C: Read + Seek>(
    io: &Io<'_, S, C>,
    (cv, mvhd_ts): (&Track, u32),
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
    // The copy's own empty edit in the `sidx` timescale, half up. A movie timescale of 0 is a
    // header failure, not a lead.
    let ept_lead = cv
        .edits
        .first()
        .filter(|e| e.media_time == -1)
        .and_then(|e| lead(e.segment_duration, cv.timescale, mvhd_ts).ok())
        .unwrap_or(0);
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
            ept_lead,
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
    /// The copy's empty edit in the `sidx` timescale (0 without one).
    ept_lead: i128,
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
    /// `EPT = max(0, min_cts - mt) + ept_lead` within 1 tick (players round differently), and
    /// `max(0, mt - min_cts)` comes off the durations.
    fn close(&mut self, f: &mut Fails) {
        let Some(c) = self.cur.take() else {
            return;
        };
        if c.samples == 0 || !c.first_sync || c.sap != SAP1 {
            f.fail(4, None);
        }
        if self.first {
            self.first = false;
            // Two i64 values and a lead below 2^97 in i128: no overflow.
            let m = c.min_cts.unwrap_or(0);
            let want = (m - self.mt).max(0) + self.ept_lead;
            if (i128::from(self.ept) - want).abs() > 1 {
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
    /// The children of a `udta`, `meta`, `ilst` or `keys` in the item walk: none skipped.
    Item,
}

impl Level {
    /// A box the copy rebuilds at this level, which the walk skips; `video` in the video `trak`.
    fn rebuilt(self, kind: &[u8; 4], video: bool) -> bool {
        // Padding: it holds nothing (ISO/IEC 14496-12 8.1.2; `wide` is QuickTime's).
        if self != Level::Item && matches!(kind, b"free" | b"skip" | b"wide") {
            return true;
        }
        match self {
            Level::File => matches!(
                kind,
                b"ftyp" | b"mdat" | b"moof" | b"sidx" | b"mfra" | b"styp" | b"ssix"
            ),
            Level::Moov => matches!(kind, b"mvhd" | b"mvex"),
            Level::Trak => matches!(kind, b"tkhd" | b"edts" | b"tapt"),
            Level::Mdia => kind == b"mdhd",
            Level::Minf => kind == b"dinf" || (video && matches!(kind, b"vmhd" | b"stbl")),
            Level::Stbl => {
                TABLES.contains(&kind)
                    || matches!(
                        kind,
                        b"stts"
                            | b"ctts"
                            | b"cslg"
                            | b"stsc"
                            | b"stsz"
                            | b"stz2"
                            | b"stco"
                            | b"co64"
                            | b"stss"
                            | b"sbgp"
                    )
            }
            Level::Item => false,
        }
    }

    /// A box the copy leaves out because it would be invalid there: skipped in the source, and
    /// unequal when the copy has one.
    fn removed(self, kind: &[u8; 4]) -> bool {
        match self {
            // A QuickTime preview atom: it points to a preview that is not copied.
            Level::File => kind == b"pnot",
            // The MPEG-4 object descriptor: its values describe the source codecs.
            Level::Moov => kind == b"iods",
            // The QuickTime data handler, checked to be `dhlr` in the source.
            Level::Minf => kind == b"hdlr",
            _ => false,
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
    /// The order [`find`] searches: type, key, then position.
    fn order(&self) -> ([u8; 4], u32, u64) {
        (self.kind, self.key, self.start)
    }

    fn children(&self) -> Children {
        Children::of(&Header {
            kind: self.kind,
            start: self.start,
            body: self.body,
            end: self.end,
        })
    }

    fn head(&self) -> Header {
        Header {
            kind: self.kind,
            start: self.start,
            body: self.body,
            end: self.end,
        }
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
    items: Vec<BoxPath>,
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
        let a = list(
            &mut self.src,
            s,
            (lv, video, true),
            &mut self.budget,
            self.cancel,
        )?;
        let mut b = list(
            &mut self.copy,
            c,
            (lv, video, false),
            &mut self.budget,
            self.cancel,
        )?;
        b.sort_unstable_by_key(Node::order);
        for n in &a {
            let p = step(path, lv, n);
            let Some(m) = find(&b, n) else {
                self.note(p)?;
                continue;
            };
            if let Some(inner) = lv.inner(&n.kind) {
                let v = video || (lv == Level::Moov && n.key == self.video);
                self.level(inner, (n.children(), m.children()), p, v)?;
            } else {
                self.compared = self.compared.saturating_add(1);
                let same = if lv == Level::Minf && !video && n.kind == *b"smhd" {
                    let b = balance(&mut self.src, n)?;
                    b.is_some() && b == balance(&mut self.copy, m)?
                } else if lv == Level::Stbl && !video && n.kind == *b"stsd" {
                    self.stsd_same(n, m)?
                } else {
                    same_box(
                        &mut self.src,
                        n.whole(),
                        &mut self.copy,
                        m.whole(),
                        self.cancel,
                    )?
                };
                if !same {
                    self.note(p)?;
                    if matches!(&n.kind, b"udta" | b"meta") {
                        self.items(p, n, m)?;
                    }
                }
            }
        }
        let mut a = a;
        a.sort_unstable_by_key(Node::order);
        b.sort_unstable_by_key(|n| n.start);
        for m in &b {
            if find(&a, m).is_some() {
                continue;
            }
            // The writer gives an audio track an `smhd` when the source has no media header.
            let added = lv == Level::Minf
                && !video
                && (&m.kind, m.key) == (b"smhd", 0)
                && !a
                    .iter()
                    .any(|n| matches!(&n.kind, b"smhd" | b"gmhd" | b"nmhd" | b"sthd"));
            if !added || balance(&mut self.copy, m)? != Some([0; 2]) {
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

    /// Whether the `stsd` `m` of the copy is the one the source's `n` gives: byte for byte,
    /// unless a source entry is an `mp4a` of version 1 or 2 ([`quicktime_stsd`]) or has a
    /// `data_reference_index` other than 1 ([`first_reference`]). The bytes read are charged to
    /// the budget.
    fn stsd_same(&mut self, n: &Node, m: &Node) -> Result<bool, Error> {
        let mut src = Vec::new();
        // At most a third of the budget: the rewrite and the expected box (neither longer than
        // the source) are held beside it, and the copy must fit in what is left, or the result
        // is `LimitExceeded`.
        read_into(&mut self.src, n.whole(), &mut src, self.budget / 3)?;
        let changed = first_reference(&mut src);
        let want = match quicktime_stsd(&src) {
            Some(want) => want,
            None if changed => std::mem::take(&mut src),
            None => {
                return same_box(
                    &mut self.src,
                    n.whole(),
                    &mut self.copy,
                    m.whole(),
                    self.cancel,
                );
            }
        };
        let left = self
            .budget
            .checked_sub(src.len().saturating_add(want.len()))
            .ok_or(Error::LimitExceeded)?;
        if usize::try_from(m.whole().length).ok() != Some(want.len()) {
            return Ok(false);
        }
        let mut got = Vec::new();
        read_into(&mut self.copy, m.whole(), &mut got, left)?;
        Ok(got == want)
    }

    /// The item walk of `n` (source) and `m` (copy), unequal boxes at `path`
    /// (`docs/tracks.md`, Items): their children paired by type and index, each child that is
    /// not equal or is in one file only kept in `items`, except a `meta` in a `udta` and an
    /// `ilst` or `keys` in a `meta`, which are walked the same way. A box whose children cannot
    /// be read in either file ([`item_kids`]), or whose children would be past the 6 steps of a
    /// path, is kept whole.
    fn items(&mut self, path: BoxPath, n: &Node, m: &Node) -> Result<(), Error> {
        let room = usize::from(path.depth) < path.steps.len();
        let kids = if room {
            (
                item_kids(&mut self.src, &n.head(), self.cancel)?,
                item_kids(&mut self.copy, &m.head(), self.cancel)?,
            )
        } else {
            (None, None)
        };
        let (Some(s), Some(c)) = kids else {
            return boxes::push(&mut self.items, path, &mut self.budget);
        };
        let lv = (Level::Item, false, false);
        let a = list(&mut self.src, s, lv, &mut self.budget, self.cancel)?;
        let mut b = list(&mut self.copy, c, lv, &mut self.budget, self.cancel)?;
        b.sort_unstable_by_key(Node::order);
        for x in &a {
            let p = path.with(x.kind, x.key);
            let Some(y) = find(&b, x) else {
                boxes::push(&mut self.items, p, &mut self.budget)?;
                continue;
            };
            if same_box(
                &mut self.src,
                x.whole(),
                &mut self.copy,
                y.whole(),
                self.cancel,
            )? {
                continue;
            }
            let walked = (&n.kind, &x.kind);
            if matches!(walked, (b"udta", b"meta") | (b"meta", b"ilst" | b"keys")) {
                self.items(p, x, y)?;
            } else {
                boxes::push(&mut self.items, p, &mut self.budget)?;
            }
        }
        let mut a = a;
        a.sort_unstable_by_key(Node::order);
        b.sort_unstable_by_key(|n| n.start);
        for y in &b {
            if find(&a, y).is_none() {
                let p = path.with(y.kind, y.key);
                boxes::push(&mut self.items, p, &mut self.budget)?;
            }
        }
        let freed = a
            .capacity()
            .saturating_add(b.capacity())
            .saturating_mul(size_of::<Node>());
        self.budget = self.budget.saturating_add(freed);
        Ok(())
    }
}

/// The children of a box of the item walk: a `udta` or `ilst` from its payload, `keys` after
/// its version, flags and `entry_count`, a `meta` after a zero FullBox word or else at its
/// payload (the QuickTime form; isobmff-rs's `MetaForm` rule). `None` for any other type, a
/// `meta` whose first word is 1 to 7 or whose payload is under 4 bytes, and children that do not
/// tile the rest of the box (a `meta` of unknown form included), but for a `udta` a tail under 8
/// bytes after its children, such as a QuickTime terminator (isobmff-rs's `lenient_tail`).
fn item_kids<R: Read + Seek>(
    r: &mut R,
    h: &Header,
    cancel: &AtomicBool,
) -> Result<Option<Children>, Error> {
    let start = match &h.kind {
        b"udta" | b"ilst" => h.body,
        b"keys" => h.body.saturating_add(8),
        b"meta" => match boxes::bytes::<_, 4>(r, h.body, h.end) {
            Ok([0, 0, 0, 0]) => h.body.saturating_add(4),
            Ok(w) if u32::from_be_bytes(w) >= 8 => h.body,
            Ok(_) | Err(Error::Malformed) => return Ok(None),
            Err(e) => return Err(e),
        },
        _ => return Ok(None),
    };
    if start > h.end {
        return Ok(None);
    }
    let within = |end| {
        Children::of(&Header {
            body: start,
            end,
            ..*h
        })
    };
    let (mut c, mut at) = (within(h.end), start);
    loop {
        match c.next(r, cancel) {
            Ok(Some(k)) => at = k.end,
            Ok(None) => return Ok(Some(within(h.end))),
            Err(Error::Malformed) if h.kind == *b"udta" && h.end.saturating_sub(at) < 8 => {
                return Ok(Some(within(at)));
            }
            Err(Error::Malformed) => return Ok(None),
            Err(e) => return Err(e),
        }
    }
}

/// The metadata items of a file up to `end` (`docs/tracks.md`, Items): the children of each
/// `ilst` in a `meta` of its `moov`, of a `trak` in it, or of a `udta` of either. Allocates
/// nothing.
fn item_count<R: Read + Seek>(r: &mut R, end: u64, cancel: &AtomicBool) -> Result<u64, Error> {
    let mut n = 0u64;
    let mut top = Children::file(end);
    while let Some(moov) = top.next(r, cancel)? {
        if moov.kind != *b"moov" {
            continue;
        }
        n = n.saturating_add(metas(r, &moov, cancel)?);
        let mut c = Children::of(&moov);
        while let Some(t) = c.next(r, cancel)? {
            if t.kind == *b"trak" {
                n = n.saturating_add(metas(r, &t, cancel)?);
            }
        }
    }
    Ok(n)
}

/// The items of the `meta` children of `h` and of the `meta` children of its `udta` children.
fn metas<R: Read + Seek>(r: &mut R, h: &Header, cancel: &AtomicBool) -> Result<u64, Error> {
    let mut n = 0u64;
    let mut c = Children::of(h);
    while let Some(k) = c.next(r, cancel)? {
        if k.kind == *b"meta" {
            n = n.saturating_add(ilst_items(r, &k, cancel)?);
        } else if k.kind == *b"udta"
            && let Some(mut u) = item_kids(r, &k, cancel)?
        {
            while let Some(m) = u.next(r, cancel)? {
                if m.kind == *b"meta" {
                    n = n.saturating_add(ilst_items(r, &m, cancel)?);
                }
            }
        }
    }
    Ok(n)
}

/// The children of the `ilst` boxes of the `meta` `h`.
fn ilst_items<R: Read + Seek>(r: &mut R, h: &Header, cancel: &AtomicBool) -> Result<u64, Error> {
    let mut n = 0u64;
    let Some(mut c) = item_kids(r, h, cancel)? else {
        return Ok(0);
    };
    while let Some(k) = c.next(r, cancel)? {
        if k.kind == *b"ilst"
            && let Some(mut i) = item_kids(r, &k, cancel)?
        {
            while i.next(r, cancel)?.is_some() {
                n = n.saturating_add(1);
            }
        }
    }
    Ok(n)
}

/// The boxes `a` and `b` are equal byte for byte, a size field of 0 (the box runs to the end of
/// its parent) read as the box's length: isobmff-rs's `RawHead` writes the real size there.
fn same_box<A: Read + Seek, B: Read + Seek>(
    ra: &mut A,
    a: Extent,
    rb: &mut B,
    b: Extent,
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    Ok(a.length == b.length
        && size_field(ra, a)? == size_field(rb, b)?
        && boxes::same(ra, sub(a, 4, a.length), rb, sub(b, 4, b.length), cancel)?)
}

/// The balance of the `smhd` `n` (ISO/IEC 14496-12 12.2.2); `None` when its payload is not 8
/// bytes.
fn balance<R: Read + Seek>(r: &mut R, n: &Node) -> Result<Option<[u8; 2]>, Error> {
    if n.end.checked_sub(n.body) != Some(8) {
        return Ok(None);
    }
    // After the version and the flags.
    boxes::bytes(r, n.body.saturating_add(4), n.end).map(Some)
}

/// Sets the `data_reference_index` of every entry of the `stsd` `s` (the whole box) to 1, as the
/// copy has it: its `dref` has one entry. Whether one had another value.
fn first_reference(s: &mut [u8]) -> bool {
    let mut changed = false;
    let mut rest = s.get_mut(16..).unwrap_or_default();
    while let Some(len) = chan::split(rest).map(|(_, entry, _)| entry.len()) {
        let Some((entry, after)) = rest.split_at_mut_checked(len) else {
            break;
        };
        if let Some(index) = entry.get_mut(14..16) {
            changed |= *index != [0, 1];
            index.copy_from_slice(&[0, 1]);
        }
        rest = after;
    }
    changed
}

/// The `stsd` the copy holds for the source `stsd` `s` (the whole box) when one of its entries is
/// an `mp4a` of version 1 or 2: version 0, flags 0, one entry, the rewrite of the source entry
/// (`docs/plans/2026-12-14-quicktime-mp4a.md`). Empty, which no box equals, for a source `stsd`
/// no copy can match: more than one entry, or an entry the rule refuses. `None` when the copy
/// carries `s` byte for byte.
fn quicktime_stsd(s: &[u8]) -> Option<Vec<u8>> {
    let entries = s.get(16..).unwrap_or_default();
    let quicktime =
        |(k, e): ([u8; 4], &[u8])| k == *b"mp4a" && matches!(chan::u16_at(e, 16), Some(1 | 2));
    if !chan::kids(entries).any(quicktime) {
        return None;
    }
    let mut kids = chan::kids(entries);
    let (Some((_, e)), None) = (kids.next(), kids.next()) else {
        return Some(Vec::new());
    };
    let one = chan::u32_at(s, 12) == Some(1) && e.len() == entries.len();
    let (true, Ok(Some(entry))) = (one, mp4a::rewrite(e)) else {
        return Some(Vec::new());
    };
    let Ok(size) = u32::try_from(entry.len().saturating_add(16)) else {
        return Some(Vec::new());
    };
    let parts: [&[u8]; 5] = [&size.to_be_bytes(), b"stsd", &[0; 4], &[0, 0, 0, 1], &entry];
    Some(parts.concat())
}

/// The size field of the box `e`, 0 read as its length.
fn size_field<R: Read + Seek>(r: &mut R, e: Extent) -> Result<u64, Error> {
    let end = e.end().ok_or(Error::Malformed)?;
    match u32::from_be_bytes(boxes::bytes(r, e.offset, end)?) {
        0 => Ok(e.length),
        n => Ok(u64::from(n)),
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
/// video `trak`, `src` in the source. The rebuilt boxes (`moof`, `mdat`, ...) are not kept, nor
/// the removed ones of the source.
fn list<R: Read + Seek>(
    r: &mut R,
    mut c: Children,
    (lv, video, src): (Level, bool, bool),
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<Vec<Node>, Error> {
    let mut out: Vec<Node> = Vec::new();
    while let Some(h) = c.next(r, cancel)? {
        if lv.rebuilt(&h.kind, video) || (src && lv.removed(&h.kind)) {
            continue;
        }
        let key = if lv == Level::Moov && h.kind == *b"trak" {
            let tkhd = boxes::child(r, &h, b"tkhd", cancel)?.ok_or(Error::Malformed)?;
            boxes::tkhd_id(r, &tkhd)?
        } else {
            0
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
    // The other keys count the earlier boxes of the type: sorted by type, then back.
    out.sort_unstable_by_key(|n| (n.kind, n.start));
    for same in out.chunk_by_mut(|x, y| x.kind == y.kind) {
        if lv == Level::Moov && same.first().is_some_and(|n| n.kind == *b"trak") {
            continue;
        }
        for (i, n) in (0u32..).zip(same) {
            n.key = i;
        }
    }
    out.sort_unstable_by_key(|n| n.start);
    Ok(out)
}

/// The first box of the type and key of `n` in `sorted`, which is in [`Node::order`].
fn find<'a>(sorted: &'a [Node], n: &Node) -> Option<&'a Node> {
    let i = sorted.partition_point(|m| (m.kind, m.key) < (n.kind, n.key));
    sorted.get(i).filter(|m| (m.kind, m.key) == (n.kind, n.key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::{
        Counted, Dim, Extra, RATE1, SPS, Sps, Timed, Vui, be, bx, cat, chan, entry as visual,
        esds_asc, fbx, frag, head_bytes, hvcc, hvcc_sps, moov, mp4a, mp4a_with, mvex, nclc, nclx,
        overlapping, sbgp_box, sgpd, t35, tapt, trak_extra, udta_meta,
    };
    use crate::dovi_carry::tests::{dm_rpu, nal_of};
    use std::io::Cursor;
    use std::slice::from_ref;

    static GO: AtomicBool = AtomicBool::new(false);

    const L: Limits = Limits::new(64 << 20);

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

    /// A time code track: the samples of [`audio`] with one `tmcd` entry.
    fn tmcd() -> Timed {
        Timed {
            handler: *b"tmcd",
            entry: bx(b"tmcd", &[0, 0, 0, 0, 0, 0, 0, 1]),
            ..audio()
        }
    }

    /// The `gmhd` media header of [`tmcd`].
    fn tmcd_extra() -> Extra {
        Extra {
            minf: vec![bx(b"gmhd", &fbx(b"gmin", 0, &[0; 12]))],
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
    /// entry children, `clap` and `tapt` scaled, the audio track (when `src` has one) and the raw
    /// boxes copied, in two fragments (video 0 and 1 with audio 0 and 1, then video 2 and 3 with
    /// the audio samples 2 and 3 there are). Each video sample is `vdata`; `edit` changes the
    /// video track first.
    fn copy_with(
        src: &[u8],
        vdata: &[u8],
        edit: impl FnOnce(&mut isobmff::Av1Track<'_>),
    ) -> Vec<u8> {
        let iso = isobmff::Limits::default();
        let m = isobmff::read_movie(Cursor::new(src), &iso, &GO).unwrap();
        let v = &m.tracks[0];
        let at = |e: Extent| &src[e.offset as usize..e.end().unwrap() as usize];
        let audio: Vec<isobmff::CopiedTrack> = m
            .tracks
            .get(1)
            .map(|a| isobmff::CopiedTrack::read(&m, a, Cursor::new(src), &iso, &GO).unwrap())
            .into_iter()
            .collect();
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
            dvvc: None,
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
        let samples: Vec<Sample> = match m.tracks.get(1) {
            Some(a) => a
                .samples(Cursor::new(src), &iso, &GO)
                .map(Result::unwrap)
                .collect(),
            None => Vec::new(),
        };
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
            w.push(v.id, s, vdata).unwrap();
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

    /// The `colour` summary of a copy `colr` of code points 1, 1, 1 and limited range.
    const BT709: i64 = (1 << 33) | (1 << 17) | (1 << 1);

    /// A source of the video track `v` with `x`, then the audio track `a` with `y`.
    fn src_of(v: &Timed, x: &Extra, a: &Timed, y: &Extra) -> Vec<u8> {
        file(&[trak_extra(v, x), trak_extra(a, y)])
    }

    /// `f` with the `n`-th `kind` renamed `to`.
    fn renamed(f: &[u8], kind: &[u8; 4], n: usize, to: &[u8; 4]) -> Vec<u8> {
        let mut f = f.to_vec();
        let p = find(&f, kind, n);
        f[p..p + 4].copy_from_slice(to);
        f
    }

    /// `f` with `b` added at the end of its `moov`.
    fn grow_moov(f: &mut Vec<u8>, b: &[u8]) {
        let p = find(f, b"moov", 0) - 4;
        let size = u32::from_be_bytes(f[p..p + 4].try_into().unwrap());
        let tail = f.split_off(p + size as usize);
        f.extend_from_slice(b);
        f.extend_from_slice(&tail);
        let grown = size + u32::try_from(b.len()).unwrap();
        f[p..p + 4].copy_from_slice(&grown.to_be_bytes());
    }

    /// The position of the type of the copy's video entry: 86 bytes before that of `av1C`, its
    /// first child (the entry header and the 78 fixed bytes between).
    fn av01_at(c: &[u8]) -> usize {
        find(c, b"av1C", 0) - 86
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
            items: Vec::new(),
            // The `udta` `meta` of the source, copied, has an empty `ilst`.
            item_count: 0,
        };
        assert_eq!(go(&src, &copy(&src)), Ok(want));
    }

    #[test]
    fn source_chan() {
        let good = copy(&source());
        let with = |layout: u32, bitmap: u32| {
            let children = [esds_asc(&[0x12, 0x30]), chan(layout, bitmap, &[])];
            let audio = Timed {
                entry: mp4a_with(0, &children),
                ..audio()
            };
            file(&[
                trak_extra(&video(&kids()), &video_extra()),
                trak_extra(&audio, &audio_extra()),
            ])
        };
        // Configuration 6 with the bitmap 0x3F, as an ffmpeg 5.1 MOV has: refused, before the
        // copy is read. With the 5.1 tag the source passes the rule.
        assert_eq!(
            go(&with(0x0001_0000, 0x3F), &good),
            Err(Error::Unsupported(Feature::AudioCodec))
        );
        assert!(go(&with(0x007C_0006, 0), &good).is_ok());
    }

    /// An `mp4a` entry of version 1 (2 channels, 48000 Hz, the `esds` in a `wave`) and the
    /// entry of version 0 a copy holds for it.
    fn quicktime_entries() -> (Vec<u8>, Vec<u8>) {
        let es = esds_asc(&[0x12, 0x10]);
        let fixed = cat(&[
            &[0; 6],
            &[0, 1],
            &[0, 1],
            &[0; 2],
            &[0; 4],
            &[0, 2],
            &[0, 16],
            &[0xFF, 0xFE],
            &[0, 0],
            &[0xBB, 0x80, 0, 0],
            &[0; 16],
        ]);
        let inner = [bx(b"frma", b"mp4a"), es.clone(), bx(&[0; 4], &[])].concat();
        let v1 = bx(b"mp4a", &[fixed, bx(b"wave", &inner)].concat());
        let v0 = bx(
            b"mp4a",
            &cat(&[
                &[0; 6],
                &[0, 1],
                &[0; 8],
                &[0, 2],
                &[0, 16],
                &[0; 4],
                &[0xBB, 0x80, 0, 0],
                &es,
            ]),
        );
        (v1, v0)
    }

    #[test]
    fn quicktime_stsd_rule() {
        let (v1, v0) = quicktime_entries();
        let stsd = |entries: &[&[u8]]| {
            let n = u32::try_from(entries.len()).unwrap();
            fbx(b"stsd", 0, &[be(&[n]), entries.concat()].concat())
        };
        assert_eq!(quicktime_stsd(&stsd(&[&v0])), None);
        assert_eq!(quicktime_stsd(&stsd(&[&v1])), Some(stsd(&[&v0])));
        // More than one entry never matches, nor does an entry the rule refuses.
        assert_eq!(quicktime_stsd(&stsd(&[&v1, &v0])), Some(Vec::new()));
        assert_eq!(quicktime_stsd(&stsd(&[&v0, &v1])), Some(Vec::new()));
        let refused = mp4a_with(1, &[]);
        assert_eq!(quicktime_stsd(&stsd(&[&refused])), Some(Vec::new()));
    }

    #[test]
    fn source_quicktime_mp4a() {
        let (v1, v0) = quicktime_entries();
        let with = |entry: &[u8]| {
            let a = Timed {
                entry: entry.to_vec(),
                ..audio()
            };
            src_of(&video(&kids()), &video_extra(), &a, &audio_extra())
        };
        let (src, plain) = (with(&v1), with(&v0));
        let good = copy(&plain);
        let unequal = |s: &[u8], c: &[u8]| {
            let t = go(s, c).unwrap();
            let paths: Vec<String> = t.unequal.iter().map(ToString::to_string).collect();
            (t.metadata, paths)
        };
        // The copy of the entry of version 0 passes, as the plain source does.
        let base = unequal(&plain, &good);
        assert!(base.1.is_empty());
        assert_eq!(unequal(&src, &good), base);
        let path = "moov/trak@2/mdia/minf/stbl/stsd#0";
        let differs = (fails(base.0.summary[0], 1), vec![path.to_string()]);
        // One byte of the entry changed.
        let mut c = good.clone();
        let p = find(&c, b"mp4a", 0);
        c[p + 24] ^= 1;
        assert_eq!(unequal(&src, &c), differs);
        // The copy keeps the entry of version 1.
        let mut c = good.clone();
        let p = find(&c, b"mp4a", 0) - 4;
        let old = u32::from_be_bytes(c[p..p + 4].try_into().unwrap());
        c.splice(p..p + old as usize, v1.iter().copied());
        let delta = u32::try_from(v1.len()).unwrap() - old;
        for (kind, n) in [
            (b"moov", 0),
            (b"trak", 1),
            (b"mdia", 1),
            (b"minf", 1),
            (b"stbl", 1),
            (b"stsd", 1),
        ] {
            let q = find(&c, kind, n);
            let size = u32::from_be_bytes(c[q - 4..q].try_into().unwrap()) + delta;
            c[q - 4..q].copy_from_slice(&size.to_be_bytes());
        }
        assert_eq!(unequal(&src, &c), differs);
        // A copy `stsd` of version 1.
        let mut c = good.clone();
        let p = find(&c, b"stsd", 1);
        c[p + 4] = 1;
        assert_eq!(unequal(&src, &c), differs);
        // A source the rule refuses, before the copy is read.
        let bad = with(&mp4a_with(1, &[esds_asc(&[0x12, 0x10])]));
        assert_eq!(
            go(&bad, &good),
            Err(Error::Unsupported(Feature::AudioCodec))
        );
    }

    /// The copy's `dref` has one entry, so the copy's sample entry has `data_reference_index` 1
    /// whatever the source has.
    #[test]
    fn source_data_reference_index() {
        let (v1, v0) = quicktime_entries();
        let with = |entry: &[u8], index: u8| {
            let mut entry = entry.to_vec();
            entry[15] = index;
            let a = Timed { entry, ..audio() };
            src_of(&video(&kids()), &video_extra(), &a, &audio_extra())
        };
        let good = copy(&with(&v0, 2));
        let mut kept = good.clone();
        let p = find(&kept, b"mp4a", 0) + 11;
        assert_eq!(std::mem::replace(&mut kept[p], 2), 1);
        for entry in [&v0, &v1] {
            let unequal = |c: &[u8]| go(&with(entry, 2), c).unwrap().unequal.len();
            assert_eq!(unequal(&good), 0);
            assert_eq!(unequal(&kept), 1);
        }
    }

    /// An `apac` audio track (its entry made up here: the gate reads nothing in it) is compared
    /// as the AAC one, its entry byte for byte.
    #[test]
    fn apac_entry_compared() {
        let body = [
            &[0, 0, 0, 0, 0, 0, 0, 1][..],
            &[0; 20],
            &bx(b"dapa", &[1; 8]),
        ]
        .concat();
        let a = Timed {
            entry: bx(b"apac", &body),
            ..audio()
        };
        let src = src_of(&video(&kids()), &video_extra(), &a, &audio_extra());
        let good = copy(&src);
        let t = go(&src, &good).unwrap();
        assert!(t.tracks.pass && t.samples.pass && t.metadata.pass);
        assert!(t.unequal.is_empty());
        let mut c = good.clone();
        let p = find(&c, b"dapa", 0);
        c[p + 4] ^= 1;
        let t = go(&src, &c).unwrap();
        let paths: Vec<String> = t.unequal.iter().map(ToString::to_string).collect();
        assert_eq!(paths, ["moov/trak@2/mdia/minf/stbl/stsd#0"]);
        assert!(!t.metadata.pass);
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
        // The `sidx` earliest presentation time, 4 ticks off (1 tick is allowed).
        assert_eq!(patched(b"sidx", 0, 19, |b| *b ^= 4).sidx, fails(2, 32));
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
        assert_eq!(t.tracks, fails(0b10_1011, 1));
        for x in [t.colour, t.entry, t.aperture, t.sidx, t.dolby] {
            assert_eq!(x, SKIPPED);
        }
    }

    #[test]
    fn limits_and_cancel() {
        let src = source();
        let c = copy(&src);
        let none = Limits::new(0);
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
    fn more_source_errors() {
        let good = copy(&source());
        let k = kids();
        let with = |v: &Timed| src_of(v, &video_extra(), &audio(), &audio_extra());
        // An ICC `colr`, two entries, a Dolby Vision entry and a `dvvC` child.
        let mut icc = kids();
        icc[1] = bx(b"colr", &cat(&[b"prof", &[0; 4]]));
        assert_eq!(go(&with(&video(&icc)), &good), Err(SAMPLE_ENTRY));
        let entries = [visual(b"hvc1", &k), visual(b"hvc1", &k)].concat();
        let mut two = with(&Timed {
            entry: entries,
            ..video(&k)
        });
        let p = find(&two, b"stsd", 0);
        two[p + 11] = 2;
        assert_eq!(go(&two, &good), Err(SAMPLE_ENTRY));
        let dvh1 = Timed {
            entry: visual(b"dvh1", &k),
            ..video(&k)
        };
        assert_eq!(go(&with(&dvh1), &good), Err(DOLBY));
        let mut dv = kids();
        dv.push(bx(b"dvvC", &[0; 24]));
        assert_eq!(go(&with(&video(&dv)), &good), Err(DOLBY));
        // An AV1 source whose samples are each a Dolby T.35 metadata OBU.
        let mut a = kids();
        a[0] = bx(b"av1C", &[0x81, 0, 0x0c, 0]);
        let mut av1 = with(&Timed {
            entry: visual(b"av01", &a),
            ..video(&a)
        });
        av1[24..48].copy_from_slice(&t35(0xB5, 0x003B).repeat(4));
        assert_eq!(go(&av1, &good), Err(DOLBY));
        // AVC samples are not scanned.
        let avc = with(&Timed {
            entry: visual(b"avc1", &k),
            ..video(&k)
        });
        assert_eq!(go(&avc, &copy(&avc)).unwrap().dolby, ok(4, 0));
        // An audio empty edit in a movie of timescale 0, reported before the copy is read.
        let zero = |media_time: i32| {
            let lead = Timed {
                edits: vec![(10, -1, RATE1), (10, media_time, RATE1)],
                ..audio()
            };
            let mut f = src_of(&video(&k), &video_extra(), &lead, &audio_extra());
            let p = find(&f, b"mvhd", 0);
            f[p + 16..p + 20].copy_from_slice(&[0; 4]);
            f
        };
        let timing = Some(Error::Unsupported(Feature::Timing));
        // The timing check says `Timing` too, at media time 0 and 10.
        for media_time in [0, 10] {
            let src = zero(media_time);
            assert_eq!(go(&src, &[0; 16]).err(), timing, "{media_time}");
            let t = crate::timing::check(
                Cursor::new(src.as_slice()),
                Cursor::new(&[0u8; 16][..]),
                false,
                &L,
                &GO,
            );
            assert_eq!(t.err(), timing, "{media_time}");
        }
        // A `minf` `hdlr` that is not a data handler.
        let x = Extra {
            minf: vec![fbx(b"hdlr", 0, &cat(&[&b"mhlr"[..], b"vide", &[0; 13]]))],
            ..video_extra()
        };
        let mhlr = src_of(&video(&k), &x, &audio(), &audio_extra());
        assert_eq!(go(&mhlr, &good), Err(SAMPLE_TABLE));
        // A copy as the source: its audio `traf` has an `sbgp`; then an `sgpd` in its place.
        assert_eq!(go(&good, &good), Err(SAMPLE_TABLE));
        let sgpd = renamed(&good, b"sbgp", 0, b"sgpd");
        assert_eq!(go(&sgpd, &good), Err(SAMPLE_TABLE));
    }

    #[test]
    fn dolby_vision_source_entry() {
        let good = copy(&source());
        let mut p84 = [0u8; 24];
        p84[..5].copy_from_slice(&[1, 0, 0x10, 0x0D, 0x40]);
        // A Main 10 base layer of VUI codes (primaries, transfer, matrix) with a profile 8.4
        // `dvvC` and the `extra` children, whose first sample has a NAL length past it: an entry
        // that passes gets to the sample check and is `Malformed` there.
        let dv = |codes: (u8, u8, u8), extra: &[Vec<u8>]| {
            let s = Sps {
                depth: (10, 10),
                ptl: 2,
                compat: 0x2000_0000,
                vui: Some(Vui {
                    full_range: false,
                    codes: Some(codes),
                    loc: None,
                }),
                ..SPS
            };
            let mut k = kids();
            k[0] = hvcc_sps(&s);
            k.push(bx(b"dvvC", &p84));
            k.extend_from_slice(extra);
            let mut src = src_of(&video(&k), &video_extra(), &audio(), &audio_extra());
            src[27] = 9;
            go(&src, &good)
        };
        assert_eq!(dv((9, 18, 9), &[]), Err(Error::Malformed));
        // BT.709 primaries, transfer or matrix.
        for codes in [(1, 18, 9), (9, 1, 9), (9, 18, 1)] {
            assert_eq!(dv(codes, &[]), Err(DOLBY), "{codes:?}");
        }
        // A `dvcC` beside the `dvvC`.
        assert_eq!(dv((9, 18, 9), &[bx(b"dvcC", &p84)]), Err(DOLBY));
    }

    /// A whole `dvvC` box of profile 10 whose fourth payload byte is `b`, `dv_level << 3` then
    /// `rpu_present`, `el_present` and `bl_present` 1, 0, 1; compatibility id 4.
    const fn dvvc_box(b: u8) -> [u8; 32] {
        let head = [0, 0, 0, 32, b'd', b'v', b'v', b'C', 1, 0, 0x14, b, 0x40];
        let mut x = [0u8; 32];
        let mut i = 0;
        while i < head.len() {
            x[i] = head[i];
            i += 1;
        }
        x
    }

    /// Level 1, the level of the 32x24 copy at 60 frames a second, and level 2.
    static DVVC1: [u8; 32] = dvvc_box(0x0D);
    static DVVC2: [u8; 32] = dvvc_box(0x15);
    /// Level 1 with compatibility id 0, and level 1 of profile 8.
    static DVVC_ID0: [u8; 32] = {
        let mut x = dvvc_box(0x0D);
        x[12] = 0;
        x
    };
    static DVVC_P8: [u8; 32] = {
        let mut x = dvvc_box(0x0D);
        x[10] = 0x10;
        x
    };

    /// A Dolby Vision 8.4 source of the video track alone: [`kids`] with a Main 10 BT.2020 HLG
    /// `hvcC` and a profile 8.4 `dvvC`, each sample an IDR NAL unit then an RPU NAL unit.
    fn dv_src() -> Vec<u8> {
        let s = Sps {
            depth: (10, 10),
            ptl: 2,
            compat: 0x2000_0000,
            vui: Some(Vui {
                full_range: false,
                codes: Some((9, 18, 9)),
                loc: None,
            }),
            ..SPS
        };
        let mut p84 = [0u8; 24];
        p84[..5].copy_from_slice(&[1, 0, 0x10, 0x0D, 0x40]);
        let mut k = kids();
        k[0] = hvcc_sps(&s);
        k.push(bx(b"dvvC", &p84));
        let nal = nal_of(&dm_rpu(0, None));
        let n = u32::try_from(nal.len()).unwrap();
        let sample = cat(&[&[0, 0, 0, 2, 0x26, 1], &be(&[n]), &nal]);
        let v = Timed {
            size: u32::try_from(sample.len()).unwrap(),
            ..video(&k)
        };
        let moov = moov(&[trak_extra(&v, &video_extra()), udta_meta()]);
        cat(&[&head_bytes(&sample.repeat(4)), &moov])
    }

    /// The copy of a Dolby Vision 8.4 source carries one `dvvC` of profile 10 at the level of
    /// its size and rate (`dolby`, `docs/tracks.md` check 6 of a copy), which `entry` admits.
    #[test]
    fn dolby_vision_copy_entry() {
        let src = dv_src();
        let make = |b: &'static [u8; 32]| copy_with(&src, &[0x12, 0], |v| v.dvvc = Some(&b[..]));
        let good = make(&DVVC1);
        let t = go(&src, &good).unwrap();
        assert_eq!((t.entry, t.dolby), (ok(0, 0), ok(0, 1)));
        // No `dvvC`; one of level 2; a `dvcC` or `dvwC` in its place.
        assert_eq!(go(&src, &copy(&src)).unwrap().dolby, fails(1, 1));
        assert_eq!(go(&src, &make(&DVVC2)).unwrap().dolby, fails(2, 1));
        // Compatibility id 0; profile 8.
        for b in [&DVVC_ID0, &DVVC_P8] {
            assert_eq!(go(&src, &make(b)).unwrap().dolby, fails(2, 1));
        }
        for k in [b"dvcC", b"dvwC"] {
            let t = go(&src, &renamed(&good, b"dvvC", 0, k)).unwrap();
            assert_eq!((t.entry, t.dolby), (fails(4, code(k)), fails(1, 1)));
        }
        // A `dav1` entry.
        let mut c = good.clone();
        let p = av01_at(&c);
        c[p..p + 4].copy_from_slice(b"dav1");
        let t = go(&src, &c).unwrap();
        assert!(!t.dolby.pass && t.dolby.summary[0] & 1 == 1, "{t:?}");
    }

    #[test]
    fn track_failures() {
        let src = source();
        let k = kids();
        let alone = file(&[trak_extra(&video(&k), &video_extra())]);
        // A copy track the source has not, and a source track the copy has not.
        assert_eq!(go(&alone, &copy(&src)).unwrap().tracks, fails(0b10_0011, 2));
        assert_eq!(go(&src, &copy(&alone)).unwrap().tracks, fails(0b10_0011, 2));
        // The copy video track under another id.
        let three = Timed { id: 3, ..video(&k) };
        let three = src_of(&three, &video_extra(), &audio(), &audio_extra());
        assert_eq!(go(&src, &copy(&three)).unwrap().tracks, fails(0b10_1010, 1));
        // An `sbgp` in a video `traf`: the first fragment's video `tfdt` renamed.
        let c = renamed(&copy(&src), b"tfdt", 0, b"sbgp");
        assert_eq!(go(&src, &c).unwrap().tracks, fails(16, 1));
    }

    /// A source with a time code track 2 and a `tref` of type `tmcd` to it in the video track.
    fn with_time_code() -> Vec<u8> {
        let tref = bx(b"tref", &bx(b"tmcd", &be(&[2])));
        let x = Extra {
            trak: vec![tapt(&DIMS), tref],
            ..video_extra()
        };
        src_of(&video(&kids()), &x, &tmcd(), &tmcd_extra())
    }

    /// `f` with its first two `trak` boxes in the other order.
    fn swapped(f: &[u8]) -> Vec<u8> {
        let size = |p: usize| u32::from_be_bytes(f[p..p + 4].try_into().unwrap()) as usize;
        let (a, b) = (find(f, b"trak", 0) - 4, find(f, b"trak", 1) - 4);
        let (ea, eb) = (a + size(a), b + size(b));
        [&f[..a], &f[b..eb], &f[ea..b], &f[a..ea], &f[eb..]].concat()
    }

    #[test]
    fn time_code_track_and_tref() {
        let src = with_time_code();
        let good = copy(&src);
        let t = go(&src, &good).unwrap();
        assert_eq!(t.tracks, ok(0, 0));
        assert_eq!(t.samples, ok(0, 0));
        assert_eq!(t.headers, ok(0, 0));
        assert_eq!(t.rotation, ok(2, 0));
        assert!(t.metadata.pass && t.unequal.is_empty());
        // The two tracks of the copy in the other order: only the order differs.
        let t = go(&src, &swapped(&good)).unwrap();
        assert_eq!(t.tracks, fails(32, 0));
        assert_eq!(t.samples, ok(0, 0));
        // A changed `gmhd` byte and a copy without the `tref` are one unequal path each.
        let mut c = good.clone();
        let p = find(&c, b"gmin", 0);
        c[p + 8] ^= 1;
        let t = go(&src, &c).unwrap();
        assert!(!t.metadata.pass);
        assert_eq!(paths(&t.unequal), ["moov/trak@2/mdia/minf/gmhd#0"]);
        let plain = src_of(&video(&kids()), &video_extra(), &tmcd(), &tmcd_extra());
        let t = go(&src, &copy(&plain)).unwrap();
        assert!(!t.metadata.pass);
        assert_eq!(paths(&t.unequal), ["moov/trak@1/tref#0"]);
    }

    #[test]
    fn sample_failures() {
        let src = source();
        let good = copy(&src);
        let patched = |kind: &[u8; 4], n: usize, at: usize, f: fn(&mut u8)| {
            let mut c = good.clone();
            f(&mut c[find(&good, kind, n) + at]);
            go(&src, &c).unwrap().samples
        };
        // The duration, the flags and the decode time of the third audio sample, the one of the
        // second fragment's audio `traf`.
        assert_eq!(patched(b"trun", 3, 19, |b| *b ^= 1), fails(4, 2));
        assert_eq!(patched(b"trun", 3, 27, |b| *b ^= 1), fails(16, 2));
        assert_eq!(patched(b"tfdt", 3, 15, |b| *b ^= 1), fails(8, 2));
        // The first fragment's `sbgp` of another grouping type, and an `sgpd` in its place.
        assert_eq!(patched(b"sbgp", 0, 11, |b| *b = b'm'), fails(64, 2));
        let c = renamed(&good, b"sbgp", 0, b"sgpd");
        assert_eq!(go(&src, &c).unwrap().samples, fails(64, 2));
        // A sample table the copy does not carry.
        let c = renamed(&good, b"sgpd", 0, b"subs");
        assert_eq!(go(&src, &c).unwrap().samples, fails(128, 2));
        // Five source audio samples, four in the copy.
        let five = Timed {
            stts: vec![1024; 5],
            size: 4,
            ..audio()
        };
        let five = src_of(&video(&kids()), &video_extra(), &five, &Extra::default());
        assert_eq!(go(&five, &copy(&five)).unwrap().samples, fails(1, 2));
        // A time code track, which is not audio, whose copy has an edit the source has not.
        let plain = src_of(&video(&kids()), &video_extra(), &tmcd(), &tmcd_extra());
        let edit = Timed {
            edits: vec![(10, 0, RATE1)],
            ..tmcd()
        };
        let edited = src_of(&video(&kids()), &video_extra(), &edit, &tmcd_extra());
        assert_eq!(go(&plain, &copy(&plain)).unwrap().samples, ok(0, 0));
        let t = go(&plain, &copy(&edited)).unwrap();
        assert_eq!(t.samples, fails(256, 2));
        // Its edit keeps the source length of 10; 0 fails.
        let mut c = copy(&edited);
        let p = find(&c, b"elst", 0);
        c[p + 15] = 10;
        assert_eq!(go(&edited, &c).unwrap().samples, ok(0, 0));
        c[p + 15] = 0;
        assert_eq!(go(&edited, &c).unwrap().samples, fails(256, 2));
    }

    /// `samples` bit 5 on a hand-built copy: an audio track of two `mp4a` entries whose three
    /// 1-byte samples are in `moov` at entry 1 in the source and in a fragment at entry 2 (the
    /// `trex` default `sample_description_index`) in the copy. The video entry is `avc1`, whose
    /// samples are not scanned, so both files can hold bytes of 1.
    #[test]
    fn sample_entry_index() {
        let k = kids();
        let avc = Timed {
            entry: visual(b"avc1", &k),
            ..video(&k)
        };
        let two = Timed {
            entry: [mp4a(), mp4a()].concat(),
            size: 1,
            ..audio()
        };
        let fragmented = Timed {
            stts: Vec::new(),
            mdhd: Some(3072),
            ..two.clone()
        };
        let build = |a: &Timed, rest: &[Vec<u8>]| {
            let mut traks = vec![
                trak_extra(&avc, &video_extra()),
                trak_extra(a, &Extra::default()),
            ];
            traks.extend_from_slice(rest);
            let mut f = [head_bytes(&[1; 24]), moov(&traks)].concat();
            let p = find(&f, b"stsd", 1);
            f[p + 11] = 2;
            f
        };
        let src = build(&two, &[]);
        let mut c = build(&fragmented, &[mvex(&[1, 2])]);
        c.extend(frag(2, 0, 0x300, &[1024, 1, 1024, 1, 1024, 1], 3));
        let p = find(&c, b"trex", 1);
        assert_eq!(go(&src, &c).unwrap().samples, ok(0, 0));
        c[p + 15] = 2;
        assert_eq!(go(&src, &c).unwrap().samples, fails(32, 2));
    }

    #[test]
    fn header_failures() {
        let src = source();
        let good = copy(&src);
        let patched = |kind: &[u8; 4], n: usize, at: usize, f: fn(&mut u8)| {
            let mut c = good.clone();
            f(&mut c[find(&good, kind, n) + at]);
            go(&src, &c).unwrap().headers
        };
        // `next_track_ID`, the audio `tkhd` volume, the video `tkhd` creation time and the video
        // `mdhd` language (all version 0).
        assert_eq!(patched(b"mvhd", 0, 103, |b| *b ^= 1), fails(1, 0));
        assert_eq!(patched(b"tkhd", 1, 41, |b| *b ^= 1), fails(2, 2));
        assert_eq!(patched(b"tkhd", 0, 11, |b| *b ^= 1), fails(2, 1));
        assert_eq!(patched(b"mdhd", 0, 25, |b| *b ^= 1), fails(8, 1));
        // The audio `mdhd` duration 3073: not the sum of the samples, and 64.02 ms is 65.
        assert_eq!(patched(b"mdhd", 1, 23, |b| *b = 1), fails(0b11_0000, 2));
        // `mehd` not the `mvhd` duration, and no `mehd`.
        assert_eq!(patched(b"mehd", 0, 11, |b| *b ^= 1), fails(64, 0));
        let c = renamed(&good, b"mehd", 0, b"free");
        assert_eq!(go(&src, &c).unwrap().headers, fails(64, 0));
        // 3000 ticks at 48000 are 62.5 ms: the `tkhd` duration is 63, not 62.
        let half = Timed {
            stts: vec![1000; 3],
            ..audio()
        };
        let half = src_of(&video(&kids()), &video_extra(), &half, &audio_extra());
        let mut c = copy(&half);
        assert_eq!(go(&half, &c).unwrap().headers, ok(0, 0));
        let p = find(&c, b"tkhd", 1);
        c[p + 27] = 62;
        assert_eq!(go(&half, &c).unwrap().headers, fails(32, 2));
        // An offset edit runs from its `media_time` to the end of the media: 3072 - 48 ticks
        // are 63 ms, not 64.
        let edit = Timed {
            edits: vec![(0, 0, RATE1)],
            ..audio()
        };
        let edited = src_of(&video(&kids()), &video_extra(), &edit, &audio_extra());
        let mut c = copy(&edited);
        assert_eq!(go(&edited, &c).unwrap().headers, ok(0, 0));
        let p = find(&c, b"elst", 0);
        c[p + 19] = 48;
        assert_eq!(go(&edited, &c).unwrap().headers, fails(32, 2));
        // A copy audio `mdhd` timescale of 0 past the offset edit: the `tkhd` duration and the
        // `mdhd` timescale fail.
        let mut c = copy(&edited);
        let p = find(&c, b"mdhd", 1);
        c[p + 16..p + 20].copy_from_slice(&[0; 4]);
        assert_eq!(go(&edited, &c).unwrap().headers, fails(0b10_1000, 2));
        // 1001 ticks at 600 are 1668.33 ticks at 1000: the `tkhd` duration is 1669, not 1668.
        // The audio track is the longest, so the `mvhd` and `mehd` durations fail with it.
        let long = Timed {
            ts: 600,
            stts: vec![334, 334, 333],
            ..audio()
        };
        let long = src_of(&video(&kids()), &video_extra(), &long, &audio_extra());
        let mut c = copy(&long);
        let p = find(&c, b"tkhd", 1);
        assert_eq!(c[p + 24..p + 28], 1669u32.to_be_bytes());
        assert_eq!(go(&long, &c).unwrap().headers, ok(0, 0));
        c[p + 27] = 0x84;
        assert_eq!(go(&long, &c).unwrap().headers, fails(0b110_0000, 2));
        // A source width of 64 + 1/65536 is 32 + 0.5/65536 at 32: half up, 32 + 1/65536.
        let mut x = video_extra();
        x.tkhd[52..56].copy_from_slice(&((64 << 16) + 1u32).to_be_bytes());
        let odd = src_of(&video(&kids()), &x, &audio(), &audio_extra());
        let width = |w: u32| {
            let c = copy_with(&odd, &[0x12, 0], move |v| v.width = w);
            go(&odd, &c).unwrap().headers
        };
        assert_eq!(width((32 << 16) + 1), ok(0, 0));
        assert_eq!(width(32 << 16), fails(4, 1));
    }

    #[test]
    fn scale_rounds_half_up() {
        // A `clef` width of 1916.0 at 1920 to 1280: 1277.33.. in 16.16 is 0x04FD5555.
        assert_eq!(scale(1916 << 16, 1280, 1920), Some(0x04FD_5555));
        // 3 * 1 / 2 = 1.5 rounds up to 2.
        assert_eq!(scale(3, 1, 2), Some(2));
    }

    #[test]
    fn rotation_failures() {
        let src = source();
        // The identity against a 90-degree source.
        let mut c = copy(&src);
        let p = find(&c, b"tkhd", 0);
        let identity = be(&[0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000]);
        c[p + 44..p + 80].copy_from_slice(&identity);
        assert_eq!(go(&src, &c).unwrap().rotation, fails(2, 1));
        // The audio matrix.
        let mut c = copy(&src);
        let p = find(&c, b"tkhd", 1);
        c[p + 47] = 1;
        assert_eq!(go(&src, &c).unwrap().rotation, fails(2, 1));
    }

    #[test]
    fn colour_failures() {
        let src = source();
        let good = copy(&src);
        let colour_of = |c: &[u8]| go(&src, c).unwrap().colour;
        // A reserved bit, an `nclc`, no `colr`, two `colr`.
        let mut c = good.clone();
        let p = find(&c, b"colr", 0);
        c[p + 14] |= 1;
        assert_eq!(colour_of(&c), fails(2, BT709));
        let c = renamed(&good, b"nclx", 0, b"nclc");
        assert_eq!(colour_of(&c), fails(2, BT709));
        assert_eq!(colour_of(&renamed(&good, b"colr", 0, b"free")), fails(1, 0));
        assert_eq!(
            colour_of(&renamed(&good, b"clli", 0, b"colr")),
            fails(1, BT709)
        );
    }

    #[test]
    fn entry_failures() {
        let src = source();
        let good = copy(&src);
        let entry_of = |c: &[u8]| go(&src, c).unwrap().entry;
        // Not `av01`; the Dolby Vision scan does not read the samples of an `avc1` entry.
        let mut c = good.clone();
        let p = av01_at(&c);
        c[p..p + 4].copy_from_slice(b"avc1");
        let t = go(&src, &c).unwrap();
        assert_eq!((t.entry, t.dolby), (fails(1, 0), ok(4, 0)));
        // A `btrt` of size 0: the own walk stops there.
        let mut c = good.clone();
        let p = find(&c, b"btrt", 0);
        c[p - 4..p].copy_from_slice(&[0; 4]);
        assert_eq!(entry_of(&c), fails(0b1010, code(b"btrt")));
        // A child outside the list in place of `colr`, a repeated `pasp`, a `uuid` for `mdcv`.
        for k in [b"fiel", b"lhvC", b"hvcC"] {
            assert_eq!(entry_of(&renamed(&good, b"colr", 0, k)), fails(4, code(k)));
        }
        let t = go(&src, &renamed(&good, b"colr", 0, b"dvvC")).unwrap();
        assert_eq!((t.entry, t.dolby), (fails(4, code(b"dvvC")), fails(4, 1)));
        let c = renamed(&good, b"colr", 0, b"pasp");
        assert_eq!(entry_of(&c), fails(0b10_0100, code(b"pasp")));
        let c = renamed(&good, b"mdcv", 0, b"uuid");
        assert_eq!(entry_of(&c), fails(0b1_0100, code(b"uuid")));
        // No `av1C`: renamed `fiel`, also outside the list.
        let c = renamed(&good, b"av1C", 0, b"fiel");
        assert_eq!(entry_of(&c), fails(0b1100, code(b"fiel")));
        // No `mdcv`, and one the source has not.
        let c = copy_with(&src, &[0x12, 0], |v| v.mdcv = None);
        assert_eq!(entry_of(&c), fails(16, code(b"mdcv")));
        let mut k = kids();
        k.remove(4);
        let plain = src_of(&video(&k), &video_extra(), &audio(), &audio_extra());
        let t = go(&plain, &copy(&plain)).unwrap();
        assert_eq!(t.entry, fails(16, code(b"mdcv")));
        // A `clap` width of 3832/3 at 64 is 1916/3 at 32, not 1277.
        let mut k = kids();
        k[7] = clap(3832, 3);
        let wide = src_of(&video(&k), &video_extra(), &audio(), &audio_extra());
        let clapped = |n: u32, d: u32| {
            copy_with(&wide, &[0x12, 0], move |v| {
                if let Some(c) = v.clap.as_mut() {
                    (c.width_n, c.width_d) = (n, d);
                }
            })
        };
        assert_eq!(go(&wide, &clapped(1916, 3)).unwrap().entry, ok(0, 0));
        let t = go(&wide, &clapped(1277, 1)).unwrap();
        assert_eq!(t.entry, fails(64, code(b"clap")));
    }

    #[test]
    fn aperture_failures() {
        let src = source();
        let good = copy(&src);
        let aperture_of = |c: &[u8]| go(&src, c).unwrap().aperture;
        // `prof` before `clef`, a flags bit, `clef` twice.
        let swapped = renamed(&renamed(&good, b"clef", 0, b"prof"), b"prof", 1, b"clef");
        assert_eq!(aperture_of(&swapped), fails(2, 3));
        let mut c = good.clone();
        let p = find(&c, b"clef", 0);
        c[p + 7] = 1;
        assert_eq!(aperture_of(&c), fails(4, 3));
        let c = renamed(&good, b"enof", 0, b"clef");
        assert_eq!(aperture_of(&c), fails(0b1_0010, 3));
        // Source errors: an `abcd` child, a repeated `clef`, two `tapt`, a 21-byte child.
        let with = |trak: Vec<Vec<u8>>| {
            let x = Extra {
                trak,
                ..video_extra()
            };
            src_of(&video(&kids()), &x, &audio(), &audio_extra())
        };
        let abcd: Dim = (*b"abcd", 0, 0, 64 << 16, 48 << 16);
        let long = fbx(b"clef", 0, &[be(&[64 << 16, 48 << 16]), vec![0]].concat());
        for t in [
            vec![tapt(&[DIMS[0], DIMS[1], abcd])],
            vec![tapt(&[DIMS[0], DIMS[0], DIMS[2]])],
            vec![tapt(&DIMS), tapt(&DIMS)],
            vec![bx(b"tapt", &long)],
        ] {
            assert_eq!(go(&with(t), &good), Err(APERTURE));
        }
    }

    #[test]
    fn metadata_failures() {
        let src = source();
        let good = copy(&src);
        let unequal = |s: &[u8], c: &[u8]| {
            let t = go(s, c).unwrap();
            let paths: Vec<String> = t.unequal.iter().map(ToString::to_string).collect();
            (t.metadata, paths)
        };
        let one = |path: &str| (fails(6, 1), vec![path.to_string()]);
        // A `udta` byte, a `moov` `uuid` added, an audio entry byte, an `sgpd` byte.
        let mut c = good.clone();
        let p = find(&c, b"mdir", 0);
        c[p + 3] = b's';
        assert_eq!(unequal(&src, &c), one("moov/udta#0"));
        let mut c = good.clone();
        grow_moov(&mut c, &bx(b"uuid", &[7; 16]));
        assert_eq!(unequal(&src, &c), one("moov/uuid#0"));
        let mut c = good.clone();
        let p = find(&c, b"mp4a", 0);
        c[p + 24] ^= 1;
        assert_eq!(unequal(&src, &c), one("moov/trak@2/mdia/minf/stbl/stsd#0"));
        let mut c = good.clone();
        let p = find(&c, b"sgpd", 0);
        c[p + 21] = 0xFE;
        assert_eq!(unequal(&src, &c), one("moov/trak@2/mdia/minf/stbl/sgpd#0"));
        // A source `tref`: the writer copies it, and a copy without it fails.
        let tref = bx(b"tref", &bx(b"chap", &be(&[2])));
        let x = Extra {
            trak: vec![tapt(&DIMS), tref],
            ..video_extra()
        };
        let s = src_of(&video(&kids()), &x, &audio(), &audio_extra());
        assert_eq!(unequal(&s, &copy(&s)), (ok(7, 0), Vec::new()));
        assert_eq!(unequal(&s, &good), one("moov/trak@1/tref#0"));
        // Boxes of the audio track that a copy does not carry: one in `stbl` that is not a sample
        // table, and a video media header. Padding is not compared.
        let with = |x: Extra| src_of(&video(&kids()), &video_extra(), &audio(), &x);
        let mut x = audio_extra();
        x.stbl.push(bx(b"abcd", &[]));
        let s = with(x);
        assert_eq!(unequal(&s, &good), one("moov/trak@2/mdia/minf/stbl/abcd#0"));
        let mut x = audio_extra();
        x.minf.push(fbx(b"vmhd", 1, &[0; 8]));
        let s = with(x);
        assert_eq!(unequal(&s, &good), one("moov/trak@2/mdia/minf/vmhd#0"));
        let mut x = audio_extra();
        x.trak.push(bx(b"skip", &[0; 4]));
        x.minf.push(bx(b"wide", &[]));
        x.stbl.push(bx(b"free", &[]));
        assert_eq!(unequal(&with(x), &good), (ok(6, 0), Vec::new()));
        // The `smhd`: the copy has one of balance 0, which a source without one gives too.
        let smhd = |balance: &[u8]| {
            let mut x = audio_extra();
            x.minf.push(fbx(b"smhd", 0, balance));
            with(x)
        };
        let half = smhd(&[0xFF, 0x80, 0, 0]);
        let path = "moov/trak@2/mdia/minf/smhd#0";
        let differs = (fails(7, 1), vec![path.to_string()]);
        assert_eq!(unequal(&smhd(&[0; 4]), &good), (ok(7, 0), Vec::new()));
        assert_eq!(unequal(&half, &good), differs);
        assert_eq!(unequal(&smhd(&[0; 2]), &good), differs);
        let mut c = good.clone();
        let p = find(&c, b"smhd", 0);
        c[p + 8..p + 10].copy_from_slice(&[0xFF, 0x80]);
        assert_eq!(unequal(&half, &c), (ok(7, 0), Vec::new()));
        assert_eq!(unequal(&src, &c), one(path));
        // A header with a 64-bit size, and a second `smhd`.
        let mut x = audio_extra();
        let large = [&be(&[1])[..], b"smhd", &be(&[0, 24, 0, 0xFF80_0000])].concat();
        x.minf.push(large);
        assert_eq!(unequal(&with(x.clone()), &good), differs);
        x.minf[0] = fbx(b"smhd", 0, &[0; 4]);
        x.minf.push(fbx(b"smhd", 0, &[0; 4]));
        let path = "moov/trak@2/mdia/minf/smhd#1";
        let second = (fails(7, 1), vec![path.to_string()]);
        assert_eq!(unequal(&with(x), &good), second);
        // A copy may have one `smhd` that the source has not, and none next to a `gmhd`.
        let mut two = good.clone();
        let p = find(&two, b"smhd", 0);
        let more = two[p - 4..p + 12].to_vec();
        two.splice(p + 12..p + 12, more);
        for (kind, n) in [(b"moov", 0), (b"trak", 1), (b"mdia", 1), (b"minf", 1)] {
            let p = find(&two, kind, n);
            let size = u32::from_be_bytes(two[p - 4..p].try_into().unwrap()) + 16;
            two[p - 4..p].copy_from_slice(&size.to_be_bytes());
        }
        assert_eq!(unequal(&src, &two), one(path));
        assert_eq!(unequal(&smhd(&[0; 4]), &two), second);
        let mut x = audio_extra();
        x.minf.push(bx(b"gmhd", &[]));
        let both = ["gmhd#0", "smhd#0"].map(|b| format!("moov/trak@2/mdia/minf/{b}"));
        assert_eq!(unequal(&with(x), &good), (fails(6, 2), both.to_vec()));
        // A QuickTime `minf` data handler, an `iods` and a `pnot` are left out of a copy: in the
        // source they are not compared, in the copy each is unequal.
        let dhlr = fbx(b"hdlr", 0, &cat(&[&b"dhlr"[..], b"alis", &[0; 13]]));
        let x = Extra {
            minf: vec![dhlr],
            ..video_extra()
        };
        let iods = fbx(
            b"iods",
            0,
            &[0x10, 7, 0, 0x4F, 0xFF, 0xFF, 0x29, 0x15, 0xFF],
        );
        let pnot = bx(b"pnot", &[0; 12]);
        let mut s = src_of(&video(&kids()), &x, &audio(), &audio_extra());
        grow_moov(&mut s, &iods);
        s.extend_from_slice(&pnot);
        assert_eq!(unequal(&s, &copy(&s)), (ok(6, 0), Vec::new()));
        let c = renamed(&good, b"vmhd", 0, b"hdlr");
        assert_eq!(unequal(&src, &c), one("moov/trak@1/mdia/minf/hdlr#0"));
        let mut c = good.clone();
        grow_moov(&mut c, &iods);
        assert_eq!(unequal(&src, &c), one("moov/iods#0"));
        let c = [&good[..], &pnot[..]].concat();
        assert_eq!(unequal(&src, &c), one("pnot#0"));
    }

    #[test]
    fn metadata_size_zero_and_free() {
        // The last top-level box and the last `moov` box, both a `udta` of size 0: the copy
        // writes their real sizes, and they are equal.
        let mut src = source();
        src.truncate(src.len() - 12);
        let mut udta = udta_meta();
        udta[..4].copy_from_slice(&[0; 4]);
        src.extend_from_slice(&udta);
        let p = find(&src, b"udta", 0);
        src[p - 4..p].copy_from_slice(&[0; 4]);
        assert_eq!(go(&src, &copy(&src)).unwrap().metadata, ok(7, 0));
        // A `skip` in the source `moov` is not compared.
        let mut src = source();
        grow_moov(&mut src, &bx(b"skip", &[0; 4]));
        assert_eq!(go(&src, &copy(&src)).unwrap().metadata, ok(6, 0));
    }

    /// An `ilst` item of type `kind` whose `data` box holds `value` (UTF-8).
    fn item(kind: &[u8; 4], value: &[u8]) -> Vec<u8> {
        bx(
            kind,
            &bx(b"data", &cat(&[&[0, 0, 0, 1, 0, 0, 0, 0][..], value])),
        )
    }

    /// A `udta` holding an iTunes `meta` (a FullBox) with an `ilst` of `items`.
    fn itunes(items: &[Vec<u8>]) -> Vec<u8> {
        let hdlr = fbx(b"hdlr", 0, &cat(&[&[0; 4][..], b"mdir", &[0; 13]]));
        let ilst = bx(b"ilst", &items.concat());
        bx(b"udta", &fbx(b"meta", 0, &[hdlr, ilst].concat()))
    }

    /// A QuickTime `meta` (no FullBox word) with one `mdta` key and its item, of type 1.
    fn quicktime(key: &[u8], value: &[u8]) -> Vec<u8> {
        let hdlr = fbx(b"hdlr", 0, &cat(&[&[0; 4][..], b"mdta", &[0; 13]]));
        let keys = fbx(b"keys", 0, &[be(&[1]), bx(b"mdta", key)].concat());
        let ilst = bx(b"ilst", &item(&[0, 0, 0, 1], value));
        bx(b"meta", &[hdlr, keys, ilst].concat())
    }

    /// The source with `added` at the end of its `moov` in place of its `udta`, renamed `free`
    /// (which the copy and the metadata walk leave out).
    fn with_meta(added: &[Vec<u8>]) -> Vec<u8> {
        let mut s = renamed(&source(), b"udta", 0, b"free");
        grow_moov(&mut s, &added.concat());
        s
    }

    fn paths(v: &[BoxPath]) -> Vec<String> {
        v.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn metadata_items() {
        let xyz = |v: &[u8]| item(b"\xa9xyz", v);
        let nam = item(b"\xa9nam", b"a");
        let src = with_meta(&[itunes(&[xyz(b"+1"), nam.clone()]), quicktime(b"k", b"v")]);
        // The unequal and item paths of `src` against the copy of `other`.
        let walk = |other: &[u8]| {
            let t = go(&src, &copy(other)).unwrap();
            assert!(!t.metadata.pass);
            (paths(&t.unequal), paths(&t.items))
        };
        let one = |unequal: &str, item: &str| (vec![unequal.to_string()], vec![item.to_string()]);
        // Equal: no items, and the copy's three `ilst` items counted.
        let t = go(&src, &copy(&src)).unwrap();
        assert_eq!((t.metadata.pass, t.items.len(), t.item_count), (true, 0, 3));
        // The iTunes `©xyz` item changed, then missing in the copy: its type prints as hex.
        let other = with_meta(&[itunes(&[xyz(b"-1"), nam.clone()]), quicktime(b"k", b"v")]);
        let want = one("moov/udta#0", "moov/udta/meta/ilst/a978797a#0");
        assert_eq!(walk(&other), want);
        let other = with_meta(&[itunes(from_ref(&nam)), quicktime(b"k", b"v")]);
        assert_eq!(walk(&other), want);
        assert_eq!(go(&src, &copy(&other)).unwrap().item_count, 2);
        // An item added in the copy.
        let other = with_meta(&[
            itunes(&[xyz(b"+1"), nam.clone(), nam.clone()]),
            quicktime(b"k", b"v"),
        ]);
        assert_eq!(
            walk(&other),
            one("moov/udta#0", "moov/udta/meta/ilst/a96e616d#1")
        );
        // The QuickTime `meta`: an `mdta` item (type 1) changed, then its key.
        let other = with_meta(&[itunes(&[xyz(b"+1"), nam.clone()]), quicktime(b"k", b"w")]);
        assert_eq!(
            walk(&other),
            one("moov/meta#0", "moov/meta/ilst/00000001#0")
        );
        let other = with_meta(&[itunes(&[xyz(b"+1"), nam.clone()]), quicktime(b"j", b"v")]);
        assert_eq!(walk(&other), one("moov/meta#0", "moov/meta/keys/mdta#0"));
        // A `meta` of unknown form (first word 1) is kept whole, and its items not counted.
        let odd = |v: &[u8]| {
            bx(
                b"udta",
                &fbx(b"meta", 1, &bx(b"ilst", &item(b"\xa9nam", v))),
            )
        };
        let s = with_meta(&[odd(b"a")]);
        let t = go(&s, &copy(&with_meta(&[odd(b"b")]))).unwrap();
        assert_eq!(paths(&t.items), ["moov/udta/meta#0"]);
        assert_eq!(t.item_count, 0);
        // A `udta` ending with a QuickTime terminator is walked.
        let ended = |v: &[u8]| {
            let mut u = itunes(&[xyz(v)]);
            u.extend([0; 4]);
            u[3] += 4;
            u
        };
        let s = with_meta(&[ended(b"+1")]);
        let t = go(&s, &copy(&with_meta(&[ended(b"-1")]))).unwrap();
        assert_eq!(paths(&t.items), ["moov/udta/meta/ilst/a978797a#0"]);
        assert_eq!(t.item_count, 1);
    }

    #[test]
    fn metadata_items_in_a_trak() {
        let with = |v: &[u8]| {
            let x = Extra {
                trak: vec![tapt(&DIMS), itunes(&[item(b"\xa9xyz", v)])],
                ..video_extra()
            };
            src_of(&video(&kids()), &x, &audio(), &audio_extra())
        };
        let src = with(b"+1");
        let t = go(&src, &copy(&with(b"-1"))).unwrap();
        assert_eq!(paths(&t.unequal), ["moov/trak@1/udta#0"]);
        // Six steps, the most a path holds.
        let want = "moov/trak@1/udta/meta/ilst/a978797a#0";
        assert_eq!(paths(&t.items), [want]);
        assert_eq!(t.items[0].depth, 6);
        assert_eq!(t.item_count, 1);
        assert_eq!(go(&src, &copy(&src)).unwrap().items, Vec::new());
    }

    #[test]
    fn items_charged_to_the_budget() {
        let src = with_meta(&[itunes(&[item(b"\xa9xyz", b"+1")])]);
        let c = copy(&with_meta(&[itunes(&[item(b"\xa9xyz", b"-1")])]));
        let at = |max_alloc: usize| {
            let limits = Limits::new(max_alloc);
            check(
                Cursor::new(src.as_slice()),
                Cursor::new(c.as_slice()),
                &limits,
                &GO,
            )
        };
        // `lo` fails and `hi` passes.
        let (mut lo, mut hi) = (0, L.max_alloc);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if at(mid).is_ok() {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        assert_eq!(at(hi).unwrap().items.len(), 1);
        assert_eq!(at(lo), Err(Error::LimitExceeded));
        // The metadata walk alone, from a fixed budget: a `udta` that differs only in its tail
        // walks the same boxes as one whose `meta` differs, less the item path, which keeps the
        // 4 paths of a first push.
        let udta = |v: &[u8], tail: &[u8]| {
            let meta = fbx(b"meta", 1, &bx(b"ilst", &item(b"\xa9nam", v)));
            moov(&[bx(b"udta", &cat(&[&meta[..], tail]))])
        };
        let left = |src: &[u8], copy: &[u8]| {
            let len = |b: &[u8]| u64::try_from(b.len()).unwrap();
            let files = (Children::file(len(src)), Children::file(len(copy)));
            let (s, c) = (
                RefCell::new(Cursor::new(src)),
                RefCell::new(Cursor::new(copy)),
            );
            let mut m = Meta {
                src: Shared(&s),
                copy: Shared(&c),
                cancel: &GO,
                video: 1,
                budget: L.max_alloc,
                compared: 0,
                unequal: Vec::new(),
                items: Vec::new(),
            };
            m.level(Level::File, files, BoxPath::ROOT, false).unwrap();
            (paths(&m.unequal), paths(&m.items), m.budget)
        };
        let (u, i, one) = left(&udta(b"a", &[]), &udta(b"b", &[]));
        assert_eq!(u, ["moov/udta#0"]);
        assert_eq!(i, ["moov/udta/meta#0"]);
        let (u, i, none) = left(&udta(b"a", &[0; 4]), &udta(b"a", &[]));
        assert_eq!(u, ["moov/udta#0"]);
        assert!(i.is_empty());
        assert_eq!(one + 4 * size_of::<BoxPath>(), none);
    }

    #[test]
    fn sidx_failures() {
        let src = source();
        let good = copy(&src);
        let patched = |at: usize, f: fn(&mut u8)| {
            let mut c = good.clone();
            f(&mut c[find(&good, b"sidx", 0) + at]);
            go(&src, &c).unwrap().sidx
        };
        let none = renamed(&good, b"sidx", 0, b"free");
        assert_eq!(go(&src, &none).unwrap().sidx, fails(0, 1));
        // `reference_ID`, then the first reference's type, duration and SAP type.
        assert_eq!(patched(11, |b| *b ^= 2), fails(2, 2));
        assert_eq!(patched(28, |b| *b |= 0x80), fails(2, 4));
        assert_eq!(patched(35, |b| *b ^= 1), fails(2, 8));
        assert_eq!(patched(36, |b| *b = 0x80), fails(2, 16));
        // The timescale, `first_offset` 4, and a reference count of 1 for 2 `moof` boxes.
        assert_eq!(patched(15, |b| *b ^= 1), fails(2, 2));
        assert_eq!(patched(23, |b| *b = 4), fails(2, 2));
        assert_eq!(patched(27, |b| *b = 1), fails(1, 4));
        // The first `referenced_size` 1 more and 1 less: the samples still fall in their
        // references.
        let resized = |d: i32| {
            let mut c = good.clone();
            let p = find(&good, b"sidx", 0) + 28;
            let size = u32::from_be_bytes(c[p..p + 4].try_into().unwrap());
            c[p..p + 4].copy_from_slice(&size.wrapping_add_signed(d).to_be_bytes());
            go(&src, &c).unwrap().sidx
        };
        assert_eq!(resized(1), fails(2, 4));
        assert_eq!(resized(-1), fails(2, 4));
        // A second `sidx` at the end of the file.
        let p = find(&good, b"sidx", 0) - 4;
        let n = u32::from_be_bytes(good[p..p + 4].try_into().unwrap()) as usize;
        let sidx = &good[p..p + n];
        let twice = [&good[..], sidx].concat();
        assert_eq!(go(&src, &twice).unwrap().sidx, fails(2, 0b101));
        // The one `sidx` after the `moof` boxes: its references start at the end of the file,
        // so every sample is before its reference and each reference holds none.
        let after = [&none[..], sidx].concat();
        assert_eq!(go(&src, &after).unwrap().sidx, fails(2, 0b1_1101));
        // The first video sample not sync (`trun` flags of sample 0).
        let mut c = good.clone();
        let p = find(&good, b"trun", 0);
        c[p + 25] |= 1;
        assert_eq!(go(&src, &c).unwrap().sidx, fails(2, 16));
    }

    /// The `sidx` of copies with an edit at `media_time` 10, 30 and 50, the first video sample
    /// at decode time 20 and two references of 20 ticks: EPT `max(0, 20 - media_time)`, and
    /// `max(0, media_time - 20)` off the references, carried into the second past the first.
    #[test]
    fn sidx_after_an_edit() {
        let src = source();
        let at = |media_time: i64| {
            let e: &'static [isobmff::Edit] = Box::leak(Box::new([isobmff::Edit {
                segment_duration: 67,
                media_time,
                rate_integer: 1,
                rate_fraction: 0,
            }]));
            copy_with(&src, &[0x12, 0], move |v| {
                v.header.edits = e;
                v.header.start = 20;
            })
        };
        let word = |c: &[u8], i: usize| u32::from_be_bytes(c[i..i + 4].try_into().unwrap());
        // `[EPT, first subsegment_duration, second subsegment_duration]`.
        let fields = |c: &[u8]| {
            let p = find(c, b"sidx", 0);
            [word(c, p + 16), word(c, p + 32), word(c, p + 44)]
        };
        let mut c = at(10);
        assert_eq!(fields(&c), [10, 20, 20]);
        assert_eq!(go(&src, &c).unwrap().sidx, ok(2, 0));
        // An EPT of the first composition time, as if there were no edit.
        let p = find(&c, b"sidx", 0);
        c[p + 19] = 20;
        assert_eq!(go(&src, &c).unwrap().sidx, fails(2, 32));
        let c = at(30);
        assert_eq!(fields(&c), [0, 10, 20]);
        assert_eq!(go(&src, &c).unwrap().sidx, ok(2, 0));
        // 30 ticks before the edit: 20 off the first reference, 10 carried into the second.
        let mut c = at(50);
        assert_eq!(fields(&c), [0, 0, 10]);
        assert_eq!(go(&src, &c).unwrap().sidx, ok(2, 0));
        let p = find(&c, b"sidx", 0);
        c[p + 47] = 20;
        assert_eq!(go(&src, &c).unwrap().sidx, fails(2, 8));
        // An empty edit of 25 movie ticks (mvhd 1000) is 15 at 600: EPT `10 + 15`. The gate
        // allows 1 tick of difference for the EPT; 2 fails, and so does the EPT without the lead.
        let edit = |segment_duration, media_time| isobmff::Edit {
            segment_duration,
            media_time,
            rate_integer: 1,
            rate_fraction: 0,
        };
        let e: &'static [isobmff::Edit] = Box::leak(Box::new([edit(25, -1), edit(67, 10)]));
        let mut c = copy_with(&src, &[0x12, 0], move |v| {
            v.header.edits = e;
            v.header.start = 20;
        });
        assert_eq!(fields(&c), [25, 20, 20]);
        assert_eq!(go(&src, &c).unwrap().sidx, ok(2, 0));
        let p = find(&c, b"sidx", 0);
        for (ept, pass) in [
            (24, true),
            (26, true),
            (23, false),
            (27, false),
            (10, false),
        ] {
            c[p + 19] = ept;
            let sidx = go(&src, &c).unwrap().sidx;
            assert_eq!(sidx, if pass { ok(2, 0) } else { fails(2, 32) }, "{ept}");
        }
        // The spec vector E = 26 (mvhd 1000, ts 600): E' = 15.6 rounded half up = 16, EPT 26.
        let e: &'static [isobmff::Edit] = Box::leak(Box::new([edit(26, -1), edit(67, 10)]));
        let mut c = copy_with(&src, &[0x12, 0], move |v| {
            v.header.edits = e;
            v.header.start = 20;
        });
        assert_eq!(fields(&c), [26, 20, 20]);
        assert_eq!(go(&src, &c).unwrap().sidx, ok(2, 0));
        let p = find(&c, b"sidx", 0);
        for (ept, pass) in [(25, true), (27, true), (24, false), (28, false)] {
            c[p + 19] = ept;
            let sidx = go(&src, &c).unwrap().sidx;
            assert_eq!(sidx, if pass { ok(2, 0) } else { fails(2, 32) }, "{ept}");
        }
    }

    #[test]
    fn budget_just_below_what_the_check_needs() {
        let src = source();
        let c = copy(&src);
        let at = |max_alloc: usize| {
            let limits = Limits::new(max_alloc);
            check(
                Cursor::new(src.as_slice()),
                Cursor::new(c.as_slice()),
                &limits,
                &GO,
            )
        };
        // `lo` fails and `hi` passes.
        let (mut lo, mut hi) = (0, L.max_alloc);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if at(mid).is_ok() {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        assert!(at(hi).is_ok());
        assert_eq!(at(lo), Err(Error::LimitExceeded));
    }

    /// The bytes `check` of `src` and `c` reads, whatever its result, over the bytes of the two.
    fn reads_per_byte(src: &[u8], c: &[u8]) -> usize {
        let read = std::cell::Cell::new(0);
        let counted = |f| Counted {
            file: Cursor::new(f),
            read: &read,
        };
        let _ = check(counted(src), counted(c), &L, &GO);
        read.get() / (src.len() + c.len())
    }

    #[test]
    fn overlapping_samples_do_not_multiply_the_reads() {
        // 1000 samples that are all the same 1000 NAL units of 5 bytes: a 9.5 KB file.
        let data = [0, 0, 0, 1, 2].repeat(1000);
        let one = overlapping(&visual(b"hvc1", &[hvcc()]), &data, 1);
        assert!(reads_per_byte(&one, &one) < 16);
        let f = overlapping(&visual(b"hvc1", &[hvcc()]), &data, 1000);
        let n = reads_per_byte(&f, &f);
        assert!(n < 16, "{n} bytes read per byte of the files");
    }

    #[test]
    fn many_sample_group_boxes_do_not_multiply_the_reads() {
        // `s` empty groups in the source, each of its own type, and `f` empty boxes in the copy.
        let files = |s: u32, f: usize| {
            let group = |i: u32| sbgp_box(&i.to_be_bytes(), &[]);
            let audio = |stbl| {
                let t = Timed {
                    stts: Vec::new(),
                    ..audio()
                };
                trak_extra(
                    &t,
                    &Extra {
                        stbl,
                        ..Extra::default()
                    },
                )
            };
            let v = trak_extra(&video(&kids()), &video_extra());
            (
                file(&[v.clone(), audio((0..s).map(group).collect())]),
                [file(&[v, audio(Vec::new())]), bx(b"free", &[]).repeat(f)].concat(),
            )
        };
        let (src, c) = files(1, 1500);
        assert!(reads_per_byte(&src, &c) < 16);
        let (src, c) = files(1500, 1500);
        let n = reads_per_byte(&src, &c);
        assert!(n < 16, "{n} bytes read per byte of the files");
    }

    #[test]
    fn many_tracks_do_not_multiply_the_reads() {
        // `n` audio tracks of no samples, each with `s` empty groups in the source, and `f` empty
        // boxes in the copy.
        let files = |n: u32, s: u32, f: usize| {
            let group = |i: u32| sbgp_box(&i.to_be_bytes(), &[]);
            let tracks = |stbl: Vec<Vec<u8>>| {
                let x = Extra {
                    stbl,
                    ..Extra::default()
                };
                let mut v = vec![trak_extra(&video(&kids()), &video_extra())];
                v.extend((0..n).map(|i| {
                    let t = Timed {
                        id: 2 + i,
                        stts: Vec::new(),
                        ..audio()
                    };
                    trak_extra(&t, &x)
                }));
                file(&v)
            };
            (
                tracks((0..s).map(group).collect()),
                [tracks(Vec::new()), bx(b"free", &[]).repeat(f)].concat(),
            )
        };
        for (n, s, f) in [(50, 16, 2000), (100, 0, 10_000)] {
            let (src, c) = files(n, s, f);
            let n = reads_per_byte(&src, &c);
            assert!(n < 16, "{n} bytes read per byte of the files");
        }
    }

    #[test]
    fn video_sample_group_boxes_are_not_limited() {
        let video = Extra {
            stbl: (0..17u32)
                .map(|i| sbgp_box(&i.to_be_bytes(), &[]))
                .collect(),
            ..video_extra()
        };
        let src = file(&[
            trak_extra(&self::video(&kids()), &video),
            trak_extra(&audio(), &audio_extra()),
        ]);
        assert!(go(&src, &copy(&source())).is_ok());
    }

    #[test]
    fn many_unpaired_boxes_are_paired_in_time() {
        // 15,000 empty top-level boxes in each file (120 KB), of a type the other does not have.
        // Linear work takes well under a second here; the pairs of boxes are 4.5e8.
        let pad = |kind| [source(), bx(kind, &[]).repeat(15_000)].concat();
        let t = std::time::Instant::now();
        let _ = go(&pad(b"aaaa"), &pad(b"bbbb"));
        let t = t.elapsed();
        assert!(t.as_secs() < 2, "{t:?}");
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
        assert_eq!(odd.to_string(), "moov#1/75006964#2");
        // A quote, a backslash, '/', '#' and '@' never reach the path.
        let quote = BoxPath::ROOT.with(*b"a\"\\/", 0).with(*b"b#c@", 0);
        assert_eq!(quote.to_string(), "61225c2f/62236340#0");
        let deep = (0..8).fold(BoxPath::ROOT, |p, i| p.with(*b"udta", i));
        assert_eq!(deep.depth, 6);
    }
}
