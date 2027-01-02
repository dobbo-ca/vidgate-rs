//! The AV1 bitstream checks of a copy against its source (`docs/av1.md`): the `av1C` and the
//! sequence header, the colour, the frame size, the frame structure, the sample flags, the
//! declared level, the AV1 Annex A limits with the byte-rate cap, the `btrt`, and the metadata
//! OBUs against the source's SEI messages. The source facts come from its `hvcC` (hevc-rs
//! `probe_hvcc`) or `avcC` (h264-rs `probe_avcc`) and the crate's own SEI scan of its samples
//! (`sei`); the copy is read with av1-rs's `HeaderReader` and with the crate's own OBU walk. A
//! problem in the source is an `Err`; a problem in the copy is a failed [`Check`].

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::AtomicBool;

use ::av1::{FrameFacts, HeaderReader, SequenceFacts, UnitFacts};
use isobmff::{Av1c, Btrt, Colr, Extent, Movie, PropValue, SampleEntry, Track};

use crate::boxes::{self, Shared};
use crate::chan;
use crate::dovi_carry::{self, Carry};
use crate::level::{self, Av1Level, Codec};
use crate::mp4a;
use crate::rate::{self, Gaps, Keep, Order};
use crate::timing::{self, Fails, SKIPPED, int, movie};
use crate::tracks::is_video;
use crate::{Check, Error, Feature, Limits, Params, avc, entry, other, scale, sei};

const SAMPLE_ENTRY: Error = Error::Unsupported(Feature::SampleEntryBox);
const CODEC: Error = Error::Unsupported(Feature::Codec);
const CHROMA: Error = Error::Unsupported(Feature::ChromaOrDepth);
const COLOUR: Error = Error::Unsupported(Feature::Colour);
const SIZE: Error = Error::Unsupported(Feature::Size);

/// OBU types (AV1 6.2.2).
const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_FRAME_HEADER: u8 = 3;
const OBU_TILE_GROUP: u8 = 4;
const OBU_METADATA: u8 = 5;
const OBU_FRAME: u8 = 6;
const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
/// `frame_type` (AV1 6.8.2).
const KEY_FRAME: u8 = 0;
const INTRA_ONLY_FRAME: u8 = 2;
const SWITCH_FRAME: u8 = 3;
/// `sample_is_non_sync_sample` (ISO/IEC 14496-12 8.8.3.1).
const NON_SYNC: u32 = 0x0001_0000;
/// `sample_depends_on`, `sample_is_depended_on` and `sample_is_non_sync_sample`.
const FLAG_BITS: u32 = 0x0300_0000 | 0x00C0_0000 | NON_SYNC;
/// The window ring: once a 1 s window holds 301 samples the header rate fails at every level.
const RING: usize = 301;

/// The AV1 bitstream checks of a copy (`docs/av1.md`). `summary` is
/// `[bitmask of the failed rules, decode index of the first failing copy sample or -1]` unless
/// said otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1 {
    /// The `av1C` and the sequence header. Bits: 0 not one video track with one `av01` entry
    /// and a parsed `av1C`; 1 `configOBUs` not exactly one sequence header OBU; 2 an `av1C`
    /// field differs from the sequence header; 3 not profile 0, tier 0, 4:2:0, one operating
    /// point with `operating_point_idc` 0 and no still picture, or a frame with a
    /// `temporal_id` or `spatial_id`; 4 the bit depth is not the source's; 5 a sample's
    /// sequence header OBU is not `configOBUs` byte for byte; 6 film grain; 7 timing info, a
    /// decoder model, frame ids or superres enabled.
    pub config: Check,
    /// The sequence header colour against the source VUI. Bits: 0 the code points; 1 the range;
    /// 2 `chroma_sample_position`; 3 the copy `colr` is not `nclx` with the VUI's codes and
    /// range; 4 for a Dolby Vision 8.4 source, the sequence header is not 10-bit with primaries
    /// 9, transfer 18 and matrix 9, or the `colr` does not have those codes. `summary[1]` is the
    /// sequence header's
    /// `primaries << 33 | transfer << 17 | matrix << 1 | color_range`.
    pub colour: Check,
    /// The frame size. Bits: 0 a frame's `UpscaledWidth` x `FrameHeight` is not the expected
    /// copy size; 1 superres; 2 a render size differs from the frame size; 3 the sample entry
    /// size; 4 the sequence header's largest frame size.
    pub size: Check,
    /// The frame structure. Bits: 0 the reader refuses a unit; 1 a switch frame; 2 a hidden
    /// key frame; 3 a `show_existing_frame` of a key or intra-only frame; 4 a unit without
    /// exactly one shown frame; 5 the own OBU walk fails; 6 the own walk's frame or metadata
    /// OBU count differs from the reader's; 7 a metadata OBU before the sequence header of its
    /// unit, before or inside a hidden frame (common decoders attach it to that frame), inside
    /// any frame, or after the shown frame's frame or frame header OBU; 8 the first unit has no
    /// sequence header.
    pub frames: Check,
    /// The sample flags. Bits: 0 no fragment flags; 1 the sync bit; 2 `sample_depends_on`;
    /// 3 `sample_is_depended_on`; 4 another flag bit set.
    pub flags: Check,
    /// The declared level (`level::check`): `[0 on pass, else 1 + the index of the failed
    /// level::Limit, or -1 for a timescale of 0 or presentation times not strictly increasing;
    /// seq_level_idx]`.
    pub level: Check,
    /// The AV1 Annex A limits of the declared level and the byte-rate cap. Bits (0 unused):
    /// 1 decode rate; 2 header rate; 3 compressed ratio 0.8; 4 compressed ratio of the level;
    /// 5 tile counts; 6 tile rate; 7 tile geometry; 8 tile size rate; 9 the byte-rate cap
    /// (`MainMbps`, or for a Dolby Vision 8.4 source the lower of it and the main-tier rate of
    /// the copy's Dolby Vision level); 10 a window of more than 301 samples.
    pub limits: Check,
    /// The `btrt`. Bits: 0 none; 1 `bufferSizeDB`; 2 `maxBitrate`; 3 `avgBitrate`.
    /// `summary[1]` is the `maxBitrate` worked out from the samples.
    pub btrt: Check,
    /// The metadata OBUs against the source's SEI messages, copy sample `i` against kept frame
    /// `i`. Bits: 0 the metadata OBU payloads differ from the expected list; 1 a persisting
    /// message changes on a sample that is not a sync key frame; 2 the copy sample count is not
    /// the kept frame count. For a Dolby Vision 8.4 source the expected list ends with the
    /// expected T.35 OBU, and: 3 not exactly one metadata OBU of type 4 (ITU-T T.35), or its
    /// T.35 bytes are not the Dolby prefix and EMDF wrapper of a payload of 6 to 512 bytes;
    /// 4 its RPU does not parse or differs from the expected RPU; 5 its RPU does not write back
    /// to its bytes (`docs/av1.md`, Metadata).
    pub metadata: Check,
    /// The `base_q_idx` of the copy's frame headers, `show_existing_frame` left out; `None`
    /// when no frame header was read. Report-only: no check reads it.
    pub q_idx: Option<QIdx>,
}

/// The `base_q_idx` figures of a copy (AV1 5.9.12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QIdx {
    /// The lowest `base_q_idx`.
    pub min: u8,
    /// The highest `base_q_idx`.
    pub max: u8,
    /// The frames whose `base_q_idx` is not the one of [`Params::q`]: the frames the rate
    /// cap coded at a lower quality (with [`Params::r`] above 0, every frame).
    pub lowered: u64,
}

/// The `base_q_idx` av1-rs's encoder uses for quality `q` at bit depth `depth`, 4:2:0 (a copy
/// of av1-rs's private mapping): 255 at 0, `k` at 85, 1 at 100, linear in between, `k` 45 at
/// 8 bits and 51 at 10; `q` above 100 is taken as 100.
fn q_idx(q: u8, depth: u8) -> u8 {
    let q = u32::from(q.min(100));
    let k: u32 = if depth > 8 { 51 } else { 45 };
    // q <= 100 and k <= 51: every step stays in 0..=255.
    let v = if q <= 85 {
        255 - (255 - k) * q / 85
    } else {
        k - (k - 1) * (q - 85) / 15
    };
    u8::try_from(v).unwrap_or(u8::MAX)
}

/// What the source checks keep.
pub(crate) struct Source {
    /// The SPS bit depth.
    pub(crate) depth: u8,
    pub(crate) vui: ::hevc::Vui,
    /// The copy's `(width, height)`.
    pub(crate) size: (u32, u32),
    /// The source's cropped `(width, height)`, the sample entry's.
    pub(crate) cropped: (u32, u32),
    /// The source's uncropped `(width, height)`.
    pub(crate) coded: (u32, u32),
    /// The copy's `chroma_sample_position`.
    pub(crate) position: u8,
    /// An `avc1` source; else `hvc1` or `hev1`.
    pub(crate) avc: bool,
}

/// Checks the AV1 bitstream of `copy` against `source` (`docs/av1.md`). `params` are the copy's
/// parameters: [`Params::full_frame_rate`] is the opt-in of [`timing::check`],
/// [`Params::short_side_cap`] the copy's short-side cap and [`Params::q`] the quality that
/// [`Av1::q_idx`] counts `lowered` against.
///
/// Memory: what isobmff-rs charges for the two movies, the reorder heap of 17, the 17 entries
/// of held SEI messages, the `s_max` window of 301 and the window ring of 301 entries (about
/// 20 KiB), all within `limits.max_alloc`; of the rest, a quarter each for the copy sample
/// walk, the av1-rs reader (half its working memory, half its metadata) and the source sample
/// walk, and the last quarter half for the `configOBUs`, the copy sample buffer and the facts
/// av1-rs returns for one unit, half for the SEI messages held, the persisting ones in effect,
/// one frame's expected metadata and the NAL unit being read. The source `hvcC` is read whole,
/// and hevc-rs gets what is left for its probe. A Dolby Vision 8.4 source also charges, before
/// the quarters, the at most 32 RPUs its walk holds with the NAL unit payload of each, the RPU
/// sample read and three dovi-rs calls of 1 MiB (about 38 MiB), and the copy's samples are
/// walked once more for its Dolby Vision level. Nothing grows with the number of samples. The
/// cancel flag is checked by every isobmff-rs walk, by av1-rs before every OBU, at every copy
/// sample and at every source NAL unit.
///
/// A copy that breaks a rule fails a [`Check`]. With no single `av01` video track with an
/// `av1C`, `config` fails and the other checks do not run. When the reader refuses a unit or finds
/// a switch frame, `frames` fails, the bitstream walk stops there and `flags`, `limits` and
/// `metadata` do not run. The source is read to its end in every case.
///
/// Errors: first [`Error::InvalidParams`] for `params`; then, for the source, in this order:
/// `Unsupported(VideoTrackCount)` for not exactly one video track;
/// `Unsupported(SampleEntryBox)` for other than one sample entry;
/// `Unsupported(Codec)` for an entry other than `hvc1`, `hev1` or `avc1`, or without its `hvcC`
/// or `avcC`; for an `avc1` entry the errors and the order of `docs/av1.md`, H.264 sources; the
/// hevc-rs probe of the `hvcC` (`Unsupported(ChromaOrDepth)` for 4:2:2, 4:4:4, a depth above 12
/// or a range extension tool, [`Error::Malformed`] for invalid data, `Unsupported(Size)` for
/// its size limits, `Unsupported(Codec)` for any other); `Unsupported(ChromaOrDepth)` for an
/// SPS that is not 4:2:0 at 8 or 10 bits with equal luma and chroma depths;
/// `Unsupported(SampleEntryBox)` for `hvcC` bytes 1 to 12 that differ from the SPS;
/// `Unsupported(ChromaOrDepth)` for a profile other than Main, Main 10, Main Intra and
/// Main 10 Intra; `Unsupported(Colour)` for no VUI, code points outside the allow-list, a
/// chroma sample location type above 5, or a `colr` that differs from the VUI;
/// `Unsupported(SampleEntryBox)` for an entry size other than the SPS's cropped size;
/// `Unsupported(Size)` for [`scale::size`]; `Unsupported(SampleEntryBox)` for an entry that the
/// sample-entry walk fails (`entry::Fail`); the `hvcC` arrays: a record or a parameter set id
/// that does not parse `Malformed`; then `Unsupported(AudioCodec)` for an audio `mp4a` entry of
/// version 1 or 2 that cannot be written as an entry of version 0, or whose `chan` order
/// differs from its `esds` (`docs/tracks.md`, source check 10), `Malformed`
/// for a `chan` that is not version 0 or not 24 + 20n bytes; last, source check 11 of
/// `docs/tracks.md`: `Unsupported(TrackType)` for a track that is not video, audio, timed
/// metadata (`meta` with a `mebx` entry) or time code (`tmcd` with a `tmcd` entry),
/// `Unsupported(SampleEntryBox)` for a `meta` or `tmcd` track with other than one entry,
/// `Unsupported(Timing)` for an `mdhd` timescale of 0 on a track that is not video,
/// `Unsupported(Container)` for a box the copy does not carry in a `meta` or `tmcd` track, two
/// `tref` boxes in a `trak` or a `tref` naming a track the source does not have, `Malformed` for
/// a `tref` that does not read. These run before the copy is read.
/// Then the source walks:
/// the [`timing::check`] source errors of its first walk (`Unsupported(Timing)`,
/// `Unsupported(EditList)`); and in the SEI scan of each sample, `Malformed` for a NAL unit
/// length, header or parameter set id that does not parse or a slice whose PPS or SPS is
/// missing, an MDCV SEI other than 24 bytes or a CLL SEI other than 4,
/// `Unsupported(DolbyVision)` for a Dolby Vision T.35 SEI, `Unsupported(Sei)` for a
/// `payloadType` outside the table or an MDCV value AV1 cannot hold, and for the SPS a picture
/// uses: `Unsupported(ChromaOrDepth)` for another format or depth, `Unsupported(Size)` for
/// another cropped size, `Unsupported(Colour)` for no VUI or another colour (`docs/av1.md`);
/// `Unsupported(Colour)` for an MDCV or CLL SEI whose payload differs from the source entry's
/// `mdcv` or `clli` payload; for a source entry with a Dolby Vision configuration child,
/// `Unsupported(DolbyVision)` for a sample's RPU that breaks a rule of `docs/tracks.md` (source
/// check 6), a scene cut moved to a kept frame without DM data, or an expected RPU that cannot
/// be written or carried (`docs/av1.md`, Metadata). For either file: [`Error::Container`],
/// [`Error::LimitExceeded`], [`Error::Cancelled`], [`Error::Io`].
pub fn check<S: Read + Seek, C: Read + Seek>(
    mut source: S,
    copy: C,
    params: &Params,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Av1, Error> {
    params.check()?;
    let opt_in = params.full_frame_rate;
    let mut budget = limits.max_alloc;
    let src_movie = movie(&mut source, &mut budget, cancel)?;
    let (src, scan, _) = source_checks(
        &mut source,
        &src_movie,
        params.short_side_cap,
        budget,
        false,
        cancel,
    )?;
    rate::charge::<u8>(scan.held(), &mut budget)?;
    let video = src_movie
        .tracks
        .iter()
        .find(|t| is_video(t))
        .ok_or(Error::Unsupported(Feature::VideoTrackCount))?;
    if video.timescale == 0 {
        return Err(Error::Unsupported(Feature::Timing));
    }
    let edit = timing::shape(&video.edits)?.1.is_some();
    let mut order = Order::new(&mut budget)?;
    let (_, _, class) = timing::pass1(video, &mut source, &mut order, edit, budget, cancel)?;
    let target = if opt_in { None } else { rate::target(class) };
    let keep = Keep::new(i128::from(video.timescale), target, opt_in);
    rate::charge::<(u64, sei::Messages)>(sei::HELD, &mut budget)?;
    // A Dolby Vision 8.4 source: its RPUs are read with the SEI messages of its samples.
    let dv = video.entries.first().and_then(dovi_carry::nal_size);
    let carry = match dv {
        Some(n) => {
            rate::charge::<u8>(dovi_carry::CARRY, &mut budget)?;
            let full = src.vui.video_full_range;
            Some(Carry::new(n, full, src.cropped, src.size)?)
        }
        None => None,
    };
    let src_cell = RefCell::new(source);
    let cell = RefCell::new(copy);
    let dst = movie(&mut Shared(&cell), &mut budget, cancel)?;
    let Some((cv, centry, av1c)) = copy_track(&dst) else {
        let quarter = budget / 4;
        let iso = boxes::iso_limits(quarter);
        let samples = video.samples(Shared(&src_cell), &iso, cancel);
        let r = Shared(&src_cell);
        let frames = sei::Frames::new(samples, r, cancel, order, keep, scan, quarter)?;
        frames.with(carry).finish()?;
        return Ok(Av1 {
            config: Check {
                ran: true,
                pass: false,
                summary: [1, -1],
            },
            colour: SKIPPED,
            size: SKIPPED,
            frames: SKIPPED,
            flags: SKIPPED,
            level: SKIPPED,
            limits: SKIPPED,
            btrt: SKIPPED,
            metadata: SKIPPED,
            q_idx: None,
        });
    };
    let ts = cv.timescale;
    let tsi = i128::from(ts);
    let found = match dv {
        Some(_) => dv_level(cv, centry, Shared(&cell), budget, cancel)?,
        None => None,
    };
    let dv_kbps = found.map(|l| l.main_kbps);
    let mut gaps = Gaps::new(tsi, &mut budget)?;
    let mut window = Window::new(&mut budget)?;
    let quarter = budget / 4;
    let half = quarter / 2;
    let src_iso = boxes::iso_limits(quarter);
    let samples = video.samples(Shared(&src_cell), &src_iso, cancel);
    let r = Shared(&src_cell);
    let frames = sei::Frames::new(samples, r, cancel, order, keep, scan, quarter - half)?;
    let mut frames = frames.with(carry);
    let reader_limits = ::av1::Limits {
        max_alloc: quarter / 2,
        max_threads: 1,
        max_width: 65536,
        max_height: 65536,
        max_pixels: 1 << 32,
        max_metadata: quarter / 2,
    };
    let mut reader = HeaderReader::new(&reader_limits);
    let mut cr = Shared(&cell);
    let mut cfg = Vec::new();
    read_into(&mut cr, av1c.config_obus, &mut cfg, half)?;
    let room = half.saturating_sub(cfg.len());
    let mut w = Walk {
        exp: src.size,
        cfg: &cfg,
        config: Fails::default(),
        size: Fails::default(),
        frames: Fails::default(),
        flags: Fails::default(),
        limits: Fails::default(),
        seq: None,
        broken: false,
        q: q_idx(params.q, src.depth),
        q_idx: None,
    };
    match reader.read_unit(&cfg, ::av1::Format::Section5, cancel) {
        Ok(u) => {
            charge_facts(&u, room)?;
            let one = matches!(u.sequence_headers.as_slice(), [r] if *r == (0..cfg.len()));
            if !one || !u.frames.is_empty() || !u.metadata.is_empty() {
                w.config.fail(1, None);
            }
            w.seq = u.sequence;
        }
        Err(e) => {
            av1_fatal(e)?;
            w.config.fail(1, None);
            reader = HeaderReader::new(&reader_limits);
        }
    }

    let mut buf = Vec::new();
    let mut ahead = Lookahead::default();
    let (mut prev_pts, mut ordered) = (None, true);
    let (mut largest, mut total, mut tile_area, mut most) = (0u64, 0u128, 0u64, 0u64);
    let mut meta = Fails::default();
    let (mut count, mut changes) = (0u64, 0u64);
    let iso = boxes::iso_limits(quarter);
    for (i, s) in (0u64..).zip(cv.samples(Shared(&cell), &iso, cancel)) {
        let s = s.map_err(boxes::iso_err)?;
        boxes::check(cancel)?;
        count = i + 1;
        let at = Some(int(i));
        // An i64 plus an i32 in i128: no overflow.
        let pts = i128::from(s.dts) + i128::from(s.cto);
        if prev_pts.is_some_and(|q| pts <= q) {
            ordered = false;
        }
        if ordered {
            gaps.push(pts);
        }
        prev_pts = Some(pts);
        let len = s.range.length;
        largest = largest.max(len);
        total = total.saturating_add(u128::from(len));
        let mut unit = Unit::default();
        if !w.broken {
            read_into(&mut cr, s.range, &mut buf, room)?;
            let want = frames.next()?;
            let list = match &want {
                Some(e) => e.obus.as_slice(),
                None => &[],
            };
            // The metadata OBU payloads, raw, against the expected list in order; for a Dolby
            // Vision source the first T.35 one (`metadata_type` 4) also against the expected RPU.
            let (mut seen, mut same) = (0usize, true);
            let dv_want = want.as_ref().and_then(|e| e.dv.as_ref());
            let (mut t35s, mut dv_bits) = (0usize, None);
            let o = obus(&buf, |p| {
                same &= list.get(seen).is_some_and(|x| x.as_slice() == p);
                seen += 1;
                if p.first() == Some(&4) {
                    t35s += 1;
                    if let Some(w) = dv_want
                        && dv_bits.is_none()
                    {
                        dv_bits = Some(dovi_carry::copy(p, w, cancel));
                    }
                }
            });
            let dv_bits = dv_bits.transpose()?;
            if !o.ok {
                w.frames.fail(5, at);
            }
            if !o.placed {
                w.frames.fail(7, at);
            }
            match reader.read_unit(&buf, ::av1::Format::Section5, cancel) {
                // The reader takes switch frames; a copy has none.
                Ok(u) if switch(&u) => {
                    w.frames.fail(1, at);
                    w.broken = true;
                }
                Ok(u) => {
                    let held = buf
                        .capacity()
                        .saturating_add(want.as_ref().map_or(0, sei::Expected::bytes));
                    charge_facts(&u, room.saturating_sub(held))?;
                    unit = w.unit(&buf, &u, &o, s.flags, at);
                    if let Some(e) = &want {
                        if !same || seen != list.len() {
                            meta.fail(0, at);
                        }
                        if dv.is_some() {
                            let one = if t35s == 1 { 0 } else { dovi_carry::T35 };
                            fail_mask(&mut meta, dv_bits.unwrap_or(dovi_carry::T35) | one, at);
                        }
                        let sync = s.flags.is_some_and(|f| f & NON_SYNC == 0);
                        if e.changes != changes && !(sync && keyed(&u)) {
                            meta.fail(1, at);
                        }
                        changes = e.changes;
                    }
                }
                Err(e) => {
                    av1_fatal(e)?;
                    w.frames.fail(0, at);
                    w.broken = true;
                }
            }
        }
        let slot = Slot {
            dts: i128::from(s.dts),
            bytes: len,
            headers: u64::from(unit.headers),
            tiles: u64::from(unit.tile_sum),
        };
        let (sums, full) = window.push(slot, tsi);
        tile_area = tile_area.max(unit.tile_area);
        most = most.max(sums.headers);
        if w.broken {
            continue;
        }
        let due = ahead.push(slot.dts, unit, at);
        if let Some(r) = w.row() {
            if let Some(d) = due {
                fail_mask(&mut w.limits, unit_bits(r, &d.unit, d.gap, tsi), d.at);
            }
            let cap = cap_kbps(r, dv_kbps);
            let bits = window_bits(r, &sums, tile_area, most, cap) | (i64::from(full) << 10);
            fail_mask(&mut w.limits, bits, at);
        }
    }
    if let (Some(r), Some(d), false) = (w.row(), ahead.finish(), w.broken) {
        fail_mask(&mut w.limits, unit_bits(r, &d.unit, d.gap, tsi), d.at);
    }

    let (mut colour, mut level_check) = (SKIPPED, SKIPPED);
    if let Some(q) = w.seq {
        if !av1c_matches(&av1c, &q) {
            w.config.fail(2, None);
        }
        let tier = q.seq_tier[0];
        let one_point = q.operating_points_cnt_minus_1 == 0 && q.operating_point_idc[0] == 0;
        let yuv420 = !q.mono_chrome && q.subsampling_x && q.subsampling_y;
        if q.seq_profile != 0
            || q.still_picture
            || q.reduced_still_picture_header
            || !one_point
            || tier != 0
            || !yuv420
        {
            w.config.fail(3, None);
        }
        if q.bit_depth != src.depth {
            w.config.fail(4, None);
        }
        if q.film_grain_params_present {
            w.config.fail(6, None);
        }
        if q.timing_info_present_flag
            || q.decoder_model_info_present_flag
            || q.frame_id_numbers_present_flag
            || q.enable_superres
        {
            w.config.fail(7, None);
        }
        if (q.max_frame_width, q.max_frame_height) != src.size {
            w.size.fail(4, None);
        }
        colour = colour_check(&q, &src, centry, dv.is_some());
        let idx = q.seq_level_idx[0];
        let first = if ts == 0 || !ordered {
            -1
        } else {
            let (g_min, s_max) = gaps.finish();
            let t = level::Timing { ts, g_min, s_max };
            let (mw, mh) = (q.max_frame_width, q.max_frame_height);
            match level::check(Codec::Av1, idx, mw, mh, &t, limits)? {
                None => 0,
                Some(l) => 1 + l as i64,
            }
        };
        level_check = Check {
            ran: true,
            pass: first == 0,
            summary: [first, i64::from(idx)],
        };
    }
    if centry.size.map(|(a, b)| (u32::from(a), u32::from(b))) != Some(src.size) {
        w.size.fail(3, None);
    }
    let btrt = centry.video.and_then(|v| v.btrt);
    let rates = (largest, window.peak, total);
    let bits = btrt_bits(btrt, rates, ts, cv.duration);
    let max = int(window.peak.saturating_mul(8));
    let limits_check = if w.broken || ts == 0 || w.row().is_none() {
        SKIPPED
    } else {
        w.limits.check(-1)
    };
    let kept = frames.finish()?;
    let metadata = if w.broken {
        SKIPPED
    } else {
        if kept != count {
            meta.fail(2, None);
        }
        meta.check(-1)
    };
    Ok(Av1 {
        config: w.config.check(-1),
        colour,
        size: w.size.check(-1),
        frames: w.frames.check(-1),
        flags: if w.broken { SKIPPED } else { w.flags.check(-1) },
        level: level_check,
        limits: limits_check,
        btrt: Check {
            ran: true,
            pass: bits == 0,
            summary: [bits, max],
        },
        metadata,
        q_idx: w.q_idx,
    })
}

/// The source checks (`docs/av1.md`, Errors), in order, and the SEI scan of the source samples
/// that its `hvcC` or `avcC` starts (with `hashes`, see [`sei::Scan::new`]; H.264 has no picture
/// hash). `budget` is what is left of `max_alloc`. It also returns the `hvcC` or `avcC` payload.
pub(crate) fn source_checks<R: Read + Seek>(
    r: &mut R,
    src: &Movie,
    cap: Option<u32>,
    budget: usize,
    hashes: bool,
    cancel: &AtomicBool,
) -> Result<(Source, sei::Scan, Vec<u8>), Error> {
    let mut videos = src.tracks.iter().filter(|t| is_video(t));
    let (Some(video), None) = (videos.next(), videos.next()) else {
        return Err(Error::Unsupported(Feature::VideoTrackCount));
    };
    let [entry] = video.entries.as_slice() else {
        return Err(SAMPLE_ENTRY);
    };
    // An `hvc1` or `hev1` entry takes its `hvcC`, an `avc1` entry its `avcC`.
    let (avc, record) = match (&entry.kind.0, entry.config()) {
        (b"hvc1" | b"hev1", Some(p)) => match &p.value {
            PropValue::Hvcc(h) => (false, h.raw),
            _ => return Err(CODEC),
        },
        (b"avc1", Some(p)) if p.kind.0 == *b"avcC" => (true, p.range),
        _ => return Err(CODEC),
    };
    let mut bytes = Vec::new();
    read_into(r, record, &mut bytes, budget)?;
    let room = budget.saturating_sub(bytes.len());
    let info = if avc {
        // The record's first SPS. h264-rs refuses another profile, chroma format or depth; the
        // record's profile bytes are not compared.
        avc::info(::h264::probe_avcc(&bytes, &avc::limits(room)).map_err(avc::err)?)
    } else {
        let hl = ::hevc::Limits {
            max_alloc: room,
            max_threads: 1,
            ..::hevc::Limits::default()
        };
        let info = ::hevc::probe_hvcc(&bytes, &hl).map_err(hevc_err)?;
        if info.chroma_format != ::hevc::ChromaFormat::Yuv420
            || info.bit_depth_luma != info.bit_depth_chroma
            || !matches!(info.bit_depth_luma, 8 | 10)
        {
            return Err(CHROMA);
        }
        if !hvcc_matches(&bytes, &info) {
            return Err(SAMPLE_ENTRY);
        }
        let (idc, compat) = (info.profile_idc, info.profile_compatibility_flags);
        if !profile_ok(idc, compat, info.profile_constraint_flags) {
            return Err(CHROMA);
        }
        info
    };
    let vui = info.vui.ok_or(COLOUR)?;
    let allowed = matches!(vui.colour_primaries, 1 | 2 | 5 | 6 | 9)
        && matches!(
            vui.transfer_characteristics,
            1 | 2 | 6 | 13 | 14 | 15 | 16 | 18
        )
        && matches!(vui.matrix_coeffs, 1 | 2 | 5 | 6 | 9);
    if !allowed {
        return Err(COLOUR);
    }
    let position = match scale::siting(Some(vui.chroma_sample_loc_type_top))? {
        Some(2) => 2,
        _ => 1,
    };
    if !colr_matches(entry.video.and_then(|v| v.colr), &vui) {
        return Err(COLOUR);
    }
    let size = (info.width, info.height);
    if entry.size.map(|(w, h)| (u32::from(w), u32::from(h))) != Some(size) {
        return Err(SAMPLE_ENTRY);
    }
    let copy_size = scale::size(size.0, size.1, cap)?;
    let mut left = budget.saturating_sub(bytes.len());
    let walk = entry::walk(r, entry.range, &mut left, cancel)?;
    // A child the walk cannot read (a 64-bit size, for example) could be an `mdcv` or `clli`
    // that the equality rule below would not see.
    if !walk.pass() {
        return Err(SAMPLE_ENTRY);
    }
    // H.264 has no Dolby Vision form here: the Dolby Vision 8.4 rules are HEVC's.
    let dv = |c: &entry::Child| matches!(&c.kind, b"dvcC" | b"dvvC");
    if avc && walk.children.iter().any(dv) {
        return Err(Error::Unsupported(Feature::DolbyVision));
    }
    let mut found: [Option<Vec<u8>>; 3] = [None, None, None];
    for (slot, kind) in found.iter_mut().zip([b"mdcv", b"clli", b"pasp"]) {
        let Some(c) = walk.children.iter().find(|c| c.kind == *kind) else {
            continue;
        };
        // Only the H.264 sample aspect ratio rule reads `pasp`.
        if !avc && c.kind == *b"pasp" {
            continue;
        }
        let payload = Extent {
            offset: c.offset.saturating_add(8),
            length: c.length.saturating_sub(8),
        };
        let mut v = Vec::new();
        read_into(r, payload, &mut v, left)?;
        left = left.saturating_sub(v.len());
        *slot = Some(v);
    }
    drop(walk);
    let [mdcv, clli, pasp] = found;
    let hdr = [mdcv, clli];
    let first = sei::First {
        depth: info.bit_depth_luma,
        size,
        colour: sei::colour(&vui),
    };
    let cap = budget.saturating_sub(bytes.len());
    let scan = if avc {
        let pasp = pasp.as_deref().and_then(avc::pasp);
        sei::Scan::avc(&bytes, first, hdr, pasp, cap)?
    } else {
        sei::Scan::new(&bytes, first, hdr, hashes, cap)?
    };
    let s = Source {
        coded: (info.coded_width, info.coded_height),
        depth: info.bit_depth_luma,
        vui,
        size: copy_size,
        cropped: size,
        position,
        avc,
    };
    mp4a::check(r, src, cap.saturating_sub(scan.held()), cancel)?;
    chan::check(r, src, cap.saturating_sub(scan.held()), cancel)?;
    other::check(r, src, cap.saturating_sub(scan.held()), cancel)?;
    Ok((s, scan, bytes))
}

/// A hevc-rs error of an SPS probe as a crate error.
pub(crate) fn hevc_err(e: ::hevc::Error) -> Error {
    use ::hevc::Error as E;
    match e {
        E::Unsupported(
            "chroma format"
            | "chroma_format_idc 2 or 3"
            | "sps range extension tool"
            | "log2_max_transform_skip_block_size_minus2"
            | "cross_component_prediction"
            | "chroma_qp_offset_list",
        ) => CHROMA,
        E::Unsupported(what) if what.starts_with("bit depth") => CHROMA,
        E::InvalidData(_) => Error::Malformed,
        E::WidthLimit | E::HeightLimit | E::PixelLimit => SIZE,
        E::AllocLimit | E::OutOfMemory => Error::LimitExceeded,
        E::Cancelled => Error::Cancelled,
        // The multilayer, 3D and SCC extensions, and the errors a probe does not return (the
        // enum is non-exhaustive).
        _ => CODEC,
    }
}

/// The av1-rs errors that stop the check: the cancel flag and the limits.
pub(crate) fn av1_fatal(e: ::av1::Error) -> Result<(), Error> {
    match e {
        ::av1::Error::Cancelled => Err(Error::Cancelled),
        ::av1::Error::AllocLimit | ::av1::Error::OutOfMemory | ::av1::Error::MetadataLimit => {
            Err(Error::LimitExceeded)
        }
        _ => Ok(()),
    }
}

/// `hvcC` bytes 1 to 12 equal the SPS's (ISO/IEC 14496-15 8.3.3.1): byte 1
/// `general_profile_space << 6 | general_tier_flag << 5 | general_profile_idc`, bytes 2 to 5 the
/// compatibility flags, bytes 6 to 11 the 48 constraint flags, byte 12 `general_level_idc`. A
/// shorter record differs.
fn hvcc_matches(hvcc: &[u8], i: &::hevc::Info) -> bool {
    let [f0, f1, f2, f3] = i.profile_compatibility_flags.to_be_bytes();
    let [_, _, c0, c1, c2, c3, c4, c5] = i.profile_constraint_flags.to_be_bytes();
    let byte1 = (i.profile_space << 6) | (u8::from(i.tier_flag) << 5) | i.profile_idc;
    let sps = [byte1, f0, f1, f2, f3, c0, c1, c2, c3, c4, c5, i.level_idc];
    hvcc.get(1..13) == Some(&sps[..])
}

/// Main, Main 10, Main Intra or Main 10 Intra (H.265 A.3.2, A.3.3, A.3.5), from the SPS
/// (`flag[j]` in bit `31 - j`, the constraint flags in bits 47 to 0): `general_profile_idc` 1 or
/// `flag[1]`, 2 or `flag[2]`, or 4 or `flag[4]` with constraint bits 43 to 36 equal to the
/// H.265 Table A.2 row of Main Intra or of Main 10 Intra (bit 35, `lower_bit_rate`, either).
fn profile_ok(idc: u8, compat: u32, constraint: u64) -> bool {
    let main = matches!(idc, 1 | 2) || compat & 0x6000_0000 != 0;
    let rext = idc == 4 || compat & 0x0800_0000 != 0;
    let row = constraint & 0x0FF0_0000_0000;
    main || (rext && matches!(row, 0x0FA0_0000_0000 | 0x0DA0_0000_0000))
}

/// A source `colr` (`nclx` or `nclc`) has the VUI's codes, and an `nclx` its range. Any other
/// `colr`, or none, matches.
fn colr_matches(colr: Option<Colr>, v: &::hevc::Vui) -> bool {
    let codes = |p: u16, t: u16, m: u16| {
        (p, t, m)
            == (
                u16::from(v.colour_primaries),
                u16::from(v.transfer_characteristics),
                u16::from(v.matrix_coeffs),
            )
    };
    match colr {
        Some(Colr::Nclx {
            primaries,
            transfer,
            matrix,
            full_range,
        }) => codes(primaries, transfer, matrix) && full_range == v.video_full_range,
        Some(Colr::Nclc {
            primaries,
            transfer,
            matrix,
        }) => codes(primaries, transfer, matrix),
        _ => true,
    }
}

/// The copy's video track, its entry and `av1C`: exactly one video track, with one `av01` entry
/// whose configuration child is a parsed `av1C`.
fn copy_track(m: &Movie) -> Option<(&Track, &SampleEntry, Av1c)> {
    let mut videos = m.tracks.iter().filter(|t| is_video(t));
    let (Some(t), None) = (videos.next(), videos.next()) else {
        return None;
    };
    let [e] = t.entries.as_slice() else {
        return None;
    };
    match (&e.kind.0, e.config().map(|p| &p.value)) {
        (b"av01", Some(PropValue::Av1c(a))) => Some((t, e, *a)),
        _ => None,
    }
}

/// Reads the bytes of `e` into `buf`; more than `cap` bytes is [`Error::LimitExceeded`].
pub(crate) fn read_into<R: Read + Seek>(
    r: &mut R,
    e: Extent,
    buf: &mut Vec<u8>,
    cap: usize,
) -> Result<(), Error> {
    let n = usize::try_from(e.length)
        .ok()
        .filter(|&n| n <= cap)
        .ok_or(Error::LimitExceeded)?;
    buf.clear();
    if buf.capacity() < n {
        // The old bytes go first: a growth can hold both buffers, and only one is charged.
        *buf = Vec::new();
    }
    buf.try_reserve_exact(n).map_err(|_| Error::LimitExceeded)?;
    buf.resize(n, 0);
    let io = |x: std::io::Error| Error::Io(x.kind());
    r.seek(SeekFrom::Start(e.offset)).map_err(io)?;
    r.read_exact(buf).map_err(io)
}

/// The facts av1-rs returned for one unit, which it does not count, must fit `room` bytes.
fn charge_facts(u: &UnitFacts, room: usize) -> Result<(), Error> {
    let frames = u.frames.iter().fold(0usize, |a, f| {
        let starts = f.mi_col_starts.len().saturating_add(f.mi_row_starts.len());
        a.saturating_add(size_of::<FrameFacts>())
            .saturating_add(starts.saturating_mul(4))
    });
    let metadata = u.metadata.iter().fold(0usize, |a, m| {
        a.saturating_add(size_of::<::av1::Metadata>())
            .saturating_add(m.payload.len())
    });
    let ranges = u
        .sequence_headers
        .len()
        .saturating_mul(size_of::<std::ops::Range<usize>>());
    let bytes = size_of::<UnitFacts>()
        .saturating_add(ranges)
        .saturating_add(frames)
        .saturating_add(metadata);
    if bytes > room {
        return Err(Error::LimitExceeded);
    }
    Ok(())
}

/// Fails every bit of `mask` at `at`.
fn fail_mask(f: &mut Fails, mask: i64, at: Option<i64>) {
    for bit in 0..16 {
        if (mask >> bit) & 1 == 1 {
            f.fail(bit, at);
        }
    }
}

/// The copy walk: the expected size, the `configOBUs`, the failures so far and the active
/// sequence header.
struct Walk<'a> {
    exp: (u32, u32),
    cfg: &'a [u8],
    config: Fails,
    size: Fails,
    frames: Fails,
    flags: Fails,
    limits: Fails,
    /// The sequence header of `configOBUs`, else of the first unit that has one.
    seq: Option<SequenceFacts>,
    /// The reader refused a unit or found a switch frame: the bitstream walk stopped.
    broken: bool,
    /// The `base_q_idx` of [`Params::q`].
    q: u8,
    q_idx: Option<QIdx>,
}

impl Walk<'_> {
    /// The level row of the declared level; `None` for a level outside the table.
    fn row(&self) -> Option<&'static Av1Level> {
        let idx = self.seq?.seq_level_idx[0];
        level::AV1.iter().find(|r| r.idx == idx)
    }

    /// The per-sample rules of the unit `u` read from `data`, whose own walk is `o`; returns
    /// the unit as the Annex A rules see it.
    fn unit(
        &mut self,
        data: &[u8],
        u: &UnitFacts,
        o: &Obus,
        flags: Option<u32>,
        at: Option<i64>,
    ) -> Unit {
        self.seq = self.seq.or(u.sequence);
        for f in &u.frames {
            let i = &f.info;
            if i.temporal_id != 0 || i.spatial_id != 0 {
                self.config.fail(3, at);
            }
            if (i.width, i.height) != self.exp {
                self.size.fail(0, at);
            }
            if f.superres_denom != 8 || i.frame_width != i.width {
                self.size.fail(1, at);
            }
            if (i.render_width, i.render_height) != (i.width, i.height) {
                self.size.fail(2, at);
            }
            if !i.show_existing_frame {
                let b = f.base_q_idx;
                let lowered = u64::from(b != self.q);
                self.q_idx = Some(match self.q_idx {
                    None => QIdx {
                        min: b,
                        max: b,
                        lowered,
                    },
                    Some(x) => QIdx {
                        min: x.min.min(b),
                        max: x.max.max(b),
                        lowered: x.lowered.saturating_add(lowered),
                    },
                });
            }
        }
        for r in &u.sequence_headers {
            if data.get(r.clone()) != Some(self.cfg) {
                self.config.fail(5, at);
            }
        }
        // The first unit starts the stream, so it carries the sequence header; later units may
        // not (an inter copy has it on key units only).
        if at == Some(0) && u.sequence_headers.is_empty() {
            self.frames.fail(8, at);
        }
        fail_mask(&mut self.frames, frame_bits(u), at);
        if o.frames != u.frames.len() || o.metadata != u.metadata.len() {
            self.frames.fail(6, at);
        }
        if o.metadata > 0 && !metadata_placed(u, o) {
            self.frames.fail(7, at);
        }
        fail_mask(&mut self.flags, flag_bits(flags, u), at);
        unit_of(u, o.bytes)
    }
}

/// Every metadata OBU of the walk `o` of `u` comes after the last frame header with
/// `show_frame` 0 (and `show_existing_frame` 0) and before the first other one, the frame the
/// unit shows: metadata before a hidden frame is attached to it by common decoders, so the
/// shown frame would lose it. Without a hidden frame, before the first frame header.
fn metadata_placed(u: &UnitFacts, o: &Obus) -> bool {
    let hidden = |f: &FrameFacts| !f.info.show_existing_frame && !f.info.show_frame;
    let after = u.frames.iter().rposition(hidden).map_or(0, |i| i + 1);
    let before = u.frames.iter().position(|f| !hidden(f));
    after <= o.meta_first && before.is_none_or(|b| o.meta_last <= b)
}

/// `frames` bits 2 to 4 of a unit.
fn frame_bits(u: &UnitFacts) -> i64 {
    let (mut bits, mut shown) = (0, 0usize);
    for f in &u.frames {
        let i = &f.info;
        if i.show_existing_frame {
            shown += 1;
            if matches!(i.frame_type, KEY_FRAME | INTRA_ONLY_FRAME) {
                bits |= 1 << 3;
            }
        } else {
            shown += usize::from(i.show_frame);
            if i.frame_type == KEY_FRAME && !i.show_frame {
                bits |= 1 << 2;
            }
        }
    }
    if shown != 1 {
        bits |= 1 << 4;
    }
    bits
}

/// The first frame header of `u` is a shown key frame (not a `show_existing_frame`) after a
/// sequence header OBU.
fn keyed(u: &UnitFacts) -> bool {
    let first = u.frames.first();
    let key = first.is_some_and(|x| {
        let i = &x.info;
        !i.show_existing_frame && i.frame_type == KEY_FRAME && i.show_frame
    });
    let after_seq = first.is_some_and(|x| {
        u.sequence_headers
            .first()
            .is_some_and(|h| h.start < x.obu.start)
    });
    key && after_seq
}

/// A frame of `u` is a switch frame.
fn switch(u: &UnitFacts) -> bool {
    u.frames.iter().any(|x| x.info.frame_type == SWITCH_FRAME)
}

/// Every frame of `u` is a key or intra-only frame.
fn intra(u: &UnitFacts) -> bool {
    u.frames
        .iter()
        .all(|x| matches!(x.info.frame_type, KEY_FRAME | INTRA_ONLY_FRAME))
}

/// The `flags` bits of a sample with fragment flags `flags` and facts `u`. Sync: [`keyed`].
fn flag_bits(flags: Option<u32>, u: &UnitFacts) -> i64 {
    let Some(f) = flags else {
        return 1;
    };
    let mut bits = 0;
    if (f & NON_SYNC == 0) != keyed(u) {
        bits |= 1 << 1;
    }
    if (f >> 24) & 3 != if intra(u) { 2 } else { 1 } {
        bits |= 1 << 2;
    }
    let unreferenced = u.frames.iter().all(|x| x.refresh_frame_flags == 0);
    if (f >> 22) & 3 != if unreferenced { 2 } else { 1 } {
        bits |= 1 << 3;
    }
    if f & !FLAG_BITS != 0 {
        bits |= 1 << 4;
    }
    bits
}

/// The crate's own walk of the OBUs of a sample (AV1 5.3): each OBU header, its extension byte
/// and its LEB128 `obu_size` (an OBU without a size field runs to the end of the sample).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Obus {
    /// Every OBU fits the sample and is a sequence header, frame header, tile group, metadata,
    /// frame or redundant frame header OBU.
    ok: bool,
    /// `OBU_FRAME` and `OBU_FRAME_HEADER` OBUs.
    frames: usize,
    /// `OBU_METADATA` OBUs.
    metadata: usize,
    /// The bytes of the `OBU_FRAME`, `OBU_FRAME_HEADER`, `OBU_TILE_GROUP` and `OBU_METADATA`
    /// OBUs, headers included (`CompressedSize` plus 128, AV1 Annex A.3).
    bytes: u64,
    /// Every metadata OBU comes after the sequence header OBU when the sample has one, and none
    /// is inside a frame (between a frame header OBU and its tile group OBUs).
    placed: bool,
    /// The frame and frame header OBUs before the first metadata OBU (0 without one).
    meta_first: usize,
    /// The frame and frame header OBUs before the last metadata OBU (0 without one).
    meta_last: usize,
}

/// The own walk of `data`; `meta` gets the payload of each metadata OBU, in order.
fn obus(data: &[u8], mut meta: impl FnMut(&[u8])) -> Obus {
    let mut o = Obus {
        ok: true,
        frames: 0,
        metadata: 0,
        bytes: 0,
        placed: true,
        meta_first: 0,
        meta_last: 0,
    };
    // A metadata OBU seen since the last frame or frame header OBU.
    let (mut pos, mut loose) = (0usize, false);
    while let Some(&h) = data.get(pos) {
        let start = pos;
        pos = pos.saturating_add(if h & 0x04 != 0 { 2 } else { 1 });
        let size = if h & 0x02 != 0 {
            match leb128(data.get(pos..).unwrap_or_default()) {
                Some((v, n)) => {
                    pos = pos.saturating_add(n);
                    usize::try_from(v).ok()
                }
                None => None,
            }
        } else {
            Some(data.len().saturating_sub(pos))
        };
        let end = size
            .and_then(|s| pos.checked_add(s))
            .filter(|&e| e <= data.len() && pos <= data.len());
        let Some(end) = end else {
            o.ok = false;
            break;
        };
        let len = (end - start) as u64;
        match (h >> 3) & 0x0F {
            OBU_SEQUENCE_HEADER => {
                if o.metadata > 0 {
                    o.placed = false;
                }
            }
            OBU_FRAME_HEADER | OBU_FRAME => {
                o.frames += 1;
                o.bytes = o.bytes.saturating_add(len);
                loose = false;
            }
            OBU_TILE_GROUP => {
                // A metadata OBU between a frame header and its tile group is inside that frame.
                if loose {
                    o.placed = false;
                }
                o.bytes = o.bytes.saturating_add(len);
            }
            OBU_METADATA => {
                loose = true;
                if o.metadata == 0 {
                    o.meta_first = o.frames;
                }
                o.meta_last = o.frames;
                o.metadata += 1;
                o.bytes = o.bytes.saturating_add(len);
                meta(data.get(pos..end).unwrap_or_default());
            }
            OBU_REDUNDANT_FRAME_HEADER => {}
            _ => o.ok = false,
        }
        pos = end;
    }
    o
}

/// An unsigned LEB128 of at most 8 bytes (AV1 4.10.5): the value and its length.
fn leb128(b: &[u8]) -> Option<(u64, usize)> {
    let mut v = 0u64;
    for (i, &x) in b.iter().take(8).enumerate() {
        v |= u64::from(x & 0x7F) << (7 * i);
        if x & 0x80 == 0 {
            return Some((v, i + 1));
        }
    }
    None
}

/// One temporal unit as the AV1 Annex A.3 rules see it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Unit {
    /// The largest `UpscaledWidth * FrameHeight` of its frames.
    pic: u64,
    /// `UpscaledWidth * FrameHeight` summed over its frame headers with `show_existing_frame` 0.
    decoded: u64,
    /// [`Obus::bytes`].
    bytes: u64,
    /// Frame headers with `show_existing_frame` 0.
    headers: u32,
    /// The most tiles and tile columns of one frame.
    tiles: u32,
    cols: u32,
    /// The tiles of all its frames.
    tile_sum: u32,
    /// The largest tile, in luma samples.
    tile_area: u64,
    /// A frame breaks a tile geometry rule.
    geometry: bool,
}

/// The unit of the facts `u` with own-walk bytes `bytes`.
fn unit_of(u: &UnitFacts, bytes: u64) -> Unit {
    let mut x = Unit {
        bytes,
        ..Unit::default()
    };
    for f in &u.frames {
        let i = &f.info;
        let pic = u64::from(i.width) * u64::from(i.height);
        x.pic = x.pic.max(pic);
        if i.show_existing_frame {
            continue;
        }
        x.decoded = x.decoded.saturating_add(pic);
        x.headers = x.headers.saturating_add(1);
        let (cols, rows) = (&f.mi_col_starts, &f.mi_row_starts);
        let t = tiles(i.frame_width, i.height, f.superres_denom, cols, rows);
        x.tiles = x.tiles.max(t.count);
        x.cols = x.cols.max(t.cols);
        x.tile_sum = x.tile_sum.saturating_add(t.count);
        x.tile_area = x.tile_area.max(t.area);
        x.geometry |= !t.ok;
    }
    x
}

/// The tiles of one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Tiles {
    count: u32,
    cols: u32,
    /// The largest tile (not cropped) in luma samples.
    area: u64,
    /// The AV1 Annex A.3 tile geometry holds.
    ok: bool,
}

/// The tiles of a frame of `FrameWidth` `fw`, `FrameHeight` `fh` and `SuperresDenom` `denom`
/// with `MiColStarts` `cols` and `MiRowStarts` `rows` (AV1 5.9.15, 4 luma samples a unit). The
/// geometry rules: `FrameWidth` and `FrameHeight` at least 16, every tile cropped to the frame at
/// least 8 x 8, every tile but the rightmost at least 64 wide (128 with superres),
/// `TileWidth * SuperresDenom / 8` at most 4096 and `TileWidth * TileHeight` at most
/// 4096 x 2304, with `TileWidth` and `TileHeight` not cropped (Annex A.3).
fn tiles(fw: u32, fh: u32, denom: u8, cols: &[u32], rows: &[u32]) -> Tiles {
    let min_w = if denom == 8 { 64 } else { 128 };
    let mut ok = fw >= 16 && fh >= 16;
    let (mut mw, mut mh) = (0u64, 0u64);
    for (c, w, last) in spans(cols, fw) {
        ok &= c >= 8 && (last || w >= min_w) && w * u64::from(denom) / 8 <= 4096;
        mw = mw.max(w);
    }
    for (c, h, _) in spans(rows, fh) {
        ok &= c >= 8;
        mh = mh.max(h);
    }
    let area = mw * mh;
    ok &= area <= 4096 * 2304;
    let n = |s: &[u32]| u32::try_from(s.len().saturating_sub(1)).unwrap_or(u32::MAX);
    Tiles {
        count: n(cols).saturating_mul(n(rows)),
        cols: n(cols),
        area,
        ok,
    }
}

/// The tile sizes in luma samples from the starts `s` in 4-sample units: cropped to `size`, not
/// cropped, and whether each is the last.
fn spans(s: &[u32], size: u32) -> impl Iterator<Item = (u64, u64, bool)> + '_ {
    let n = s.len().saturating_sub(1);
    s.windows(2).enumerate().map(move |(i, w)| match w {
        [a, b] => {
            let (a, b) = (u64::from(*a) * 4, u64::from(*b) * 4);
            let c = b.min(u64::from(size)).saturating_sub(a);
            (c, b.saturating_sub(a), i + 1 == n)
        }
        _ => (0, 0, true),
    })
}

/// The product of `v`; `None` on overflow.
fn prod(v: &[i128]) -> Option<i128> {
    v.iter().try_fold(1i128, |a, &x| a.checked_mul(x))
}

/// `limits` bits 1, 3, 4, 5 and 7 of the unit `u` at level `r`, whose decode-time gap to the
/// next unit is `gap` ticks of `ts` (`None`: a single unit, where only bits 3, 5 and 7 apply).
/// `U = (W * H * 15) >> 3` and `B` = the unit's bytes minus 128 (AV1 Annex A.3): bit 1
/// `n * ts > MaxDecodeRate * gap`; bit 3 `5 * U < 4 * B`; bit 4
/// `U * MaxDisplayRate * gap < B * MainCR * n * ts`, failing on an overflow of the right side.
fn unit_bits(r: &Av1Level, u: &Unit, gap: Option<i128>, ts: i128) -> i64 {
    let mut bits = 0;
    let big_u = (i128::from(u.pic) * 15) >> 3;
    let b = i128::from(u.bytes) - 128;
    let n = i128::from(u.decoded);
    if 5 * big_u < 4 * b {
        bits |= 1 << 3;
    }
    if let Some(g) = gap {
        if prod(&[n, ts]) > prod(&[i128::from(r.max_decode_rate), g]) {
            bits |= 1 << 1;
        }
        let lhs = prod(&[big_u, i128::from(r.max_display_rate), g]);
        let rhs = prod(&[b, i128::from(r.main_cr), n, ts]);
        let low = match (lhs, rhs) {
            (Some(l), Some(r)) => l < r,
            (None, Some(_)) => false,
            (_, None) => true,
        };
        if low {
            bits |= 1 << 4;
        }
    }
    if u.tiles > r.max_tiles || u.cols > r.max_tile_cols {
        bits |= 1 << 5;
    }
    if u.geometry {
        bits |= 1 << 7;
    }
    bits
}

/// The byte-rate cap in kbit/s at level `r`: `MainMbps`, or for a copy of a Dolby Vision 8.4
/// source the lower of it and `dv`, the main-tier rate of the copy's Dolby Vision level.
fn cap_kbps(r: &Av1Level, dv: Option<u32>) -> u32 {
    dv.map_or(r.main_kbps, |d| d.min(r.main_kbps))
}

/// The Dolby Vision level of the copy track `t` with entry `e` (`level::dv`, `docs/tracks.md`,
/// `dolby`): the entry size and the presentation times of its samples in decode order, read
/// from `r` once with a [`Gaps`] charged to a copy of `budget`. `None` when the times are not
/// strictly increasing, the timescale is 0 or no level fits: `tracks.dolby` fails then, and the
/// byte-rate cap is `MainMbps` alone.
pub(crate) fn dv_level<R: Read + Seek>(
    t: &Track,
    e: &SampleEntry,
    r: R,
    mut budget: usize,
    cancel: &AtomicBool,
) -> Result<Option<&'static level::DvLevel>, Error> {
    if t.timescale == 0 {
        return Ok(None);
    }
    let mut gaps = Gaps::new(i128::from(t.timescale), &mut budget)?;
    let mut prev = None;
    for s in t.samples(r, &boxes::iso_limits(budget), cancel) {
        let s = s.map_err(boxes::iso_err)?;
        // An i64 plus an i32 in i128: no overflow.
        let pts = i128::from(s.dts) + i128::from(s.cto);
        if prev.is_some_and(|q| pts <= q) {
            return Ok(None);
        }
        gaps.push(pts);
        prev = Some(pts);
    }
    let (g_min, s_max) = gaps.finish();
    let (w, h) = e.size.unwrap_or((0, 0));
    let timing = level::Timing::new(t.timescale, g_min, s_max);
    level::dv(w.into(), h.into(), &timing, &Limits::new(budget))
}

/// `limits` bits 2, 6, 8 and 9 of the window `w` at level `r`, with `tile_area` the largest tile
/// and `most` the most frame headers in a window so far: headers above `MaxHeaderRate`; tiles
/// above `MaxTiles * 120`; `MaxTileSizeInLumaSamples * NumFrameHeadersSec` above 588,251,136
/// (`TemporalParallelNum` and `TemporalParallelDen` taken as 1); `8 * bytes` above `kbps`, the
/// byte-rate cap of [`cap_kbps`] (rate design section 6).
fn window_bits(r: &Av1Level, w: &Slot, tile_area: u64, most: u64, kbps: u32) -> i64 {
    let mut bits = 0;
    if w.headers > u64::from(r.max_header_rate) {
        bits |= 1 << 2;
    }
    if w.tiles > u64::from(r.max_tiles) * 120 {
        bits |= 1 << 6;
    }
    if u128::from(tile_area) * u128::from(most) > 588_251_136 {
        bits |= 1 << 8;
    }
    if u128::from(w.bytes) * 8 > u128::from(kbps) * 1000 {
        bits |= 1 << 9;
    }
    bits
}

/// One copy sample in the window ring, or the sums of a window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Slot {
    dts: i128,
    bytes: u64,
    headers: u64,
    tiles: u64,
}

/// The 1 s windows `(t - ts, t]` ending at each copy sample, over decode times: the window rules
/// of `limits`, and the peak bytes for the byte-rate cap and the `btrt` `maxBitrate` (the writer's
/// rule).
struct Window {
    ring: VecDeque<Slot>,
    sums: Slot,
    peak: u64,
}

impl Window {
    /// Empty; the ring (301 entries) is charged to `budget`.
    fn new(budget: &mut usize) -> Result<Self, Error> {
        rate::charge::<Slot>(RING, budget)?;
        let mut ring = VecDeque::new();
        ring.try_reserve_exact(RING)
            .map_err(|_| Error::LimitExceeded)?;
        Ok(Window {
            ring,
            sums: Slot::default(),
            peak: 0,
        })
    }

    fn pop(&mut self) {
        if let Some(x) = self.ring.pop_front() {
            self.sums.bytes = self.sums.bytes.saturating_sub(x.bytes);
            self.sums.headers = self.sums.headers.saturating_sub(x.headers);
            self.sums.tiles = self.sums.tiles.saturating_sub(x.tiles);
        }
    }

    /// Adds a sample; returns the window's sums and whether the ring was full (the oldest
    /// sample was dropped from the sums).
    fn push(&mut self, s: Slot, ts: i128) -> (Slot, bool) {
        while self.ring.front().is_some_and(|x| x.dts <= s.dts - ts) {
            self.pop();
        }
        let full = self.ring.len() >= RING;
        if full {
            self.pop();
        }
        self.ring.push_back(s);
        self.sums.bytes = self.sums.bytes.saturating_add(s.bytes);
        self.sums.headers = self.sums.headers.saturating_add(s.headers);
        self.sums.tiles = self.sums.tiles.saturating_add(s.tiles);
        self.peak = self.peak.max(self.sums.bytes);
        (self.sums, full)
    }
}

/// A unit whose per-unit rules can run: it, the decode-time gap to the next unit, and where it
/// is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Due {
    unit: Unit,
    gap: Option<i128>,
    at: Option<i64>,
}

/// The one-unit lookahead of the per-unit rules: a unit runs when the next arrives; the last
/// takes the gap before it, and a single unit has none.
#[derive(Default)]
struct Lookahead {
    pending: Option<(i128, Unit, Option<i64>)>,
    gap: Option<i128>,
}

impl Lookahead {
    /// Adds the unit `unit` at decode time `dts`; returns the unit before it.
    fn push(&mut self, dts: i128, unit: Unit, at: Option<i64>) -> Option<Due> {
        let (d, u, a) = self.pending.replace((dts, unit, at))?;
        self.gap = Some(dts - d);
        Some(Due {
            unit: u,
            gap: self.gap,
            at: a,
        })
    }

    /// The last unit.
    fn finish(&mut self) -> Option<Due> {
        let (_, unit, at) = self.pending.take()?;
        Some(Due {
            unit,
            gap: self.gap,
            at,
        })
    }
}

/// The `av1C` fields equal the sequence header's (AV1-ISOBMFF 2.3.4).
fn av1c_matches(a: &Av1c, q: &SequenceFacts) -> bool {
    a.seq_profile == q.seq_profile
        && a.seq_level_idx_0 == q.seq_level_idx[0]
        && a.tier == (q.seq_tier[0] != 0)
        && a.high_bitdepth == (q.bit_depth > 8)
        && a.twelve_bit == (q.bit_depth == 12)
        && a.monochrome == q.mono_chrome
        && a.subsampling_x == q.subsampling_x
        && a.subsampling_y == q.subsampling_y
        && a.chroma_sample_position == q.color.chroma_sample_position
}

/// The `colour` check of the sequence header `q` and the copy entry `e`; `dv` for a copy of a
/// Dolby Vision 8.4 source, whose base layer must be 10-bit BT.2020 HLG (bit 4).
fn colour_check(q: &SequenceFacts, src: &Source, e: &SampleEntry, dv: bool) -> Check {
    let (c, v) = (q.color, &src.vui);
    let mut f = Fails::default();
    let codes = (
        v.colour_primaries,
        v.transfer_characteristics,
        v.matrix_coeffs,
    );
    let seq = (
        c.color_primaries,
        c.transfer_characteristics,
        c.matrix_coefficients,
    );
    if seq != codes {
        f.fail(0, None);
    }
    if c.color_range != v.video_full_range {
        f.fail(1, None);
    }
    if c.chroma_sample_position != src.position {
        f.fail(2, None);
    }
    let colr = e.video.and_then(|x| x.colr);
    let want = (
        u16::from(codes.0),
        u16::from(codes.1),
        u16::from(codes.2),
        v.video_full_range,
    );
    let nclx = matches!(colr, Some(Colr::Nclx { primaries, transfer, matrix, full_range })
        if (primaries, transfer, matrix, full_range) == want);
    if !nclx {
        f.fail(3, None);
    }
    // Primaries 9, transfer 18 and matrix 9 at 10 bits, in the sequence header and the `colr`.
    let hlg = matches!(colr, Some(Colr::Nclx { primaries, transfer, matrix, .. })
        if (primaries, transfer, matrix) == (9, 18, 9));
    if dv && (q.bit_depth != 10 || seq != (9, 18, 9) || !hlg) {
        f.fail(4, None);
    }
    let packed = (i64::from(seq.0) << 33)
        | (i64::from(seq.1) << 17)
        | (i64::from(seq.2) << 1)
        | i64::from(c.color_range);
    let done = f.check(-1);
    Check {
        summary: [done.summary[0], packed],
        ..done
    }
}

/// The `btrt` bits for the box `b`: `rates` is `(largest sample, peak window bytes, total
/// bytes)`, `ts` the timescale and `duration` the `mdhd` duration. `avgBitrate` is
/// `ceil(8 * total * ts / duration)`, or 0 for a duration of 0 (the isobmff-rs writer's rule).
fn btrt_bits(b: Option<Btrt>, rates: (u64, u64, u128), ts: u32, duration: u64) -> i64 {
    let Some(b) = b else {
        return 1;
    };
    let (largest, peak, total) = rates;
    let mut bits = 0;
    if u64::from(b.buffer_size) != largest {
        bits |= 1 << 1;
    }
    if u128::from(b.max_bitrate) != u128::from(peak) * 8 {
        bits |= 1 << 2;
    }
    let avg = if duration == 0 {
        Some(0)
    } else {
        total
            .checked_mul(8)
            .and_then(|x| x.checked_mul(u128::from(ts)))
            .map(|x| x.div_ceil(u128::from(duration)))
    };
    if avg != Some(u128::from(b.avg_bitrate)) {
        bits |= 1 << 3;
    }
    bits
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::boxes::build::{
        Bits, Counted, SPS, Sps, Timed, Vui, bx, entry as visual, escape, head_bytes, hvcc,
        hvcc_sps, moov, mp4a_with, nclc, nclx, overlapping, trak_timed,
    };
    use crate::dovi_carry::Rpu;
    use crate::dovi_carry::tests::{copy_obu, dm_rpu, nal_of, padded_obu};
    use crate::sei::tests::{bt2020, bt2020_av1, mdcv_bytes};
    use ::av1::{
        ColorInfo, EncodeOptions, Encoded, Image, Layout, Metadata, VideoEncoder, VideoFormat,
        VideoFrame, VideoOptions, VideoTiming,
    };
    use std::io::Cursor;

    static GO: AtomicBool = AtomicBool::new(false);

    const L: Limits = Limits::new(64 << 20);

    /// The parameters of the test copies: a cap of 24, quality 85.
    const P24: Params = Params {
        short_side_cap: Some(24),
        full_frame_rate: false,
        q: 85,
        r: 0,
    };

    /// `video_flags(true, true, false)`: sync, depends on no sample, may be depended on.
    const KEY: u32 = 0x0240_0000;

    /// `video_flags(false, false, false)`: not sync, depends on a sample, may be depended on.
    const INTER: u32 = 0x0141_0000;

    const BT709: ColorInfo = ColorInfo {
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
        color_range: false,
        chroma_sample_position: 1,
    };

    /// The `colour` summary of a BT.709 limited-range sequence header.
    const PACKED: i64 = (1 << 33) | (1 << 17) | (1 << 1);

    /// A video `trak` of 3 samples of 20 ticks at 600 with the sample entry `entry`.
    fn video_trak(id: u32, entry: Vec<u8>) -> Vec<u8> {
        video_trak_sized(id, entry, 7)
    }

    /// [`video_trak`] with samples of `size` bytes.
    fn video_trak_sized(id: u32, entry: Vec<u8>, size: u32) -> Vec<u8> {
        trak_timed(&Timed {
            id,
            handler: *b"vide",
            entry,
            ts: 600,
            edits: Vec::new(),
            stts: vec![20; 3],
            ctts: None,
            tkhd: 60,
            mdhd: None,
            size,
        })
    }

    /// The first slice segment of an IDR picture (`IDR_W_RADL`, H.265 7.3.6.1) of PPS 0, its
    /// payload cut after `slice_pic_parameter_set_id`.
    const SLICE: [u8; 3] = [0x26, 0x01, 0xA0];

    /// A PPS NAL unit (H.265 7.3.2.3.1): PPS 0 of SPS 0, every flag 0 and every value 0.
    fn pps_nal() -> Vec<u8> {
        let mut b = Bits::default();
        b.ue(0); // pps_pic_parameter_set_id
        b.ue(0); // pps_seq_parameter_set_id
        b.put(7, 0); // dependent_slice_segments_enabled_flag .. cabac_init_present_flag
        b.ue(0); // num_ref_idx_l0_default_active_minus1
        b.ue(0); // num_ref_idx_l1_default_active_minus1
        b.ue(0); // init_qp_minus26, se(v) 0
        b.put(3, 0); // constrained_intra_pred, transform_skip_enabled, cu_qp_delta_enabled
        b.ue(0); // pps_cb_qp_offset, se(v) 0
        b.ue(0); // pps_cr_qp_offset, se(v) 0
        // slice_chroma_qp_offsets_present .. lists_modification_present: ten flags.
        b.put(10, 0);
        b.ue(0); // log2_parallel_merge_level_minus2
        b.put(2, 0); // slice_segment_header_extension_present, pps_extension_present
        [vec![34 << 1, 1], escape(&b.trailing())].concat()
    }

    /// The `hvcC` of `s` with one more array for [`pps_nal`] and each NAL unit of `extra`.
    fn hvcc_of(s: &Sps, extra: &[Vec<u8>]) -> Vec<u8> {
        let extra = [vec![pps_nal()], extra.to_vec()].concat();
        let mut p = hvcc_sps(s)[8..].to_vec();
        p[22] += u8::try_from(extra.len()).unwrap();
        for n in &extra {
            p.extend([(n[0] >> 1) & 0x3F, 0, 1]);
            p.extend(u16::try_from(n.len()).unwrap().to_be_bytes());
            p.extend(n);
        }
        bx(b"hvcC", &p)
    }

    /// The NAL units `nals` with 4-byte lengths.
    fn au(nals: &[&[u8]]) -> Vec<u8> {
        nals.iter()
            .flat_map(|n| [&(n.len() as u32).to_be_bytes()[..], n].concat())
            .collect()
    }

    /// Three samples of [`SLICE`] in the `mdat` of [`head_bytes`], then the `moov` of `traks`.
    fn file(traks: &[Vec<u8>]) -> Vec<u8> {
        [head_bytes(&au(&[&SLICE[..]; 3])), moov(traks)].concat()
    }

    /// A source with a 64x48 `hvc1` entry of the `hvcC` of `s` and the children `extra`.
    fn source_of(s: &Sps, extra: &[Vec<u8>]) -> Vec<u8> {
        let kids = [vec![hvcc_of(s, &[])], extra.to_vec()].concat();
        file(&[video_trak(1, visual(b"hvc1", &kids))])
    }

    fn source() -> Vec<u8> {
        source_of(&SPS, &[])
    }

    /// A 64x48 source and its 32x24 copy at a cap of 24, as the writer makes it.
    pub(crate) fn pair() -> (Vec<u8>, Vec<u8>) {
        let src = source();
        let copy = write(&src, &spec(&enc()));
        (src, copy)
    }

    /// A source hevc-rs decodes, with the samples and timing of [`source`]: three flat mid-grey
    /// 64x48 8-bit 4:2:0 pictures from hevc-rs's own encoder, BT.709 limited range with no chroma
    /// location, its `hvcC` in a 64x48 `hvc1` entry.
    pub(crate) fn decodable() -> Vec<u8> {
        let color = ::hevc::ColorInfo {
            colour_primaries: 1,
            transfer_characteristics: 1,
            matrix_coeffs: 1,
            full_range: false,
            chroma_sample_loc: None,
        };
        let timing = ::hevc::VideoTiming {
            timescale: 600,
            min_gap: Some(20),
            decode_delay: 0,
        };
        let (opts, limits) = (::hevc::EncodeOptions::default(), ::hevc::Limits::default());
        let mut e = ::hevc::Encoder::new(64, 48, 8, &color, &timing, &opts, &limits).unwrap();
        let (y, uv) = (vec![128u16; 64 * 48], vec![128u16; 32 * 24]);
        let image = ::hevc::Image {
            width: 64,
            height: 48,
            bit_depth: 8,
            layout: ::hevc::Layout::Yuv420,
            planes: [&y, &uv, &uv],
            strides: [64, 32, 32],
        };
        let mut units = Vec::new();
        for tag in [0, 20, 40] {
            let frame = ::hevc::FrameIn {
                image: &image,
                tag,
                force_idr: false,
                sei: &[],
                rpu: None,
            };
            e.push(&frame, &GO).unwrap();
            units.push(e.pull().unwrap().data);
        }
        // Every picture is the same IDR, so one sample size fits all three.
        assert!(units.iter().all(|u| *u == units[0]));
        let size = u32::try_from(units[0].len()).unwrap();
        let entry = visual(b"hvc1", &[bx(b"hvcC", e.hvcc())]);
        let trak = video_trak_sized(1, entry, size);
        [head_bytes(&units.concat()), moov(&[trak])].concat()
    }

    /// [`decodable`] and its 32x24 copy at a cap of 24, as the writer makes it.
    pub(crate) fn decodable_pair() -> (Vec<u8>, Vec<u8>) {
        let src = decodable();
        let copy = write(&src, &spec(&enc()));
        (src, copy)
    }

    /// [`decodable_pair`] as a Dolby Vision 8.4 source and its copy: three flat 64x48 pictures
    /// at 10 bits in BT.2020 HLG, sample `i` with the RPU NAL unit of `rpus[i]` after the picture
    /// and padded to one size, a profile 8.4 `dvvC` after the `hvcC`; the flat 32x24 copy at 10
    /// bits in HLG (its `colr` too), every frame a key frame with the T.35 metadata OBU of its
    /// RPU, and a `dvvC` of profile 10 at level 1.
    pub(crate) fn decodable_dv_pair(rpus: &[Rpu]) -> (Vec<u8>, Vec<u8>) {
        let color = ::hevc::ColorInfo {
            colour_primaries: 9,
            transfer_characteristics: 18,
            matrix_coeffs: 9,
            full_range: false,
            chroma_sample_loc: None,
        };
        let timing = ::hevc::VideoTiming {
            timescale: 600,
            min_gap: Some(20),
            decode_delay: 0,
        };
        let (opts, limits) = (::hevc::EncodeOptions::default(), ::hevc::Limits::default());
        let mut e = ::hevc::Encoder::new(64, 48, 10, &color, &timing, &opts, &limits).unwrap();
        let (y, uv) = (vec![512u16; 64 * 48], vec![512u16; 32 * 24]);
        let image = ::hevc::Image {
            width: 64,
            height: 48,
            bit_depth: 10,
            layout: ::hevc::Layout::Yuv420,
            planes: [&y, &uv, &uv],
            strides: [64, 32, 32],
        };
        let mut samples = Vec::new();
        for (tag, rpu) in [0, 20, 40].into_iter().zip(rpus) {
            let frame = ::hevc::FrameIn {
                image: &image,
                tag,
                force_idr: false,
                sei: &[],
                rpu: None,
            };
            e.push(&frame, &GO).unwrap();
            samples.push([e.pull().unwrap().data, au(&[&nal_of(rpu)])].concat());
        }
        let mut p84 = [0u8; 24];
        p84[..5].copy_from_slice(&[1, 0, 0x10, 0x0D, 0x40]);
        let kids = [bx(b"hvcC", e.hvcc()), bx(b"dvvC", &p84)].concat();
        let src = sei_source(kids, &samples, 20, None);
        let frames: Vec<Encoded> = rpus
            .iter()
            .map(|r| enc_md(32, 24, 10, HLG, &[meta(4, &t35_of(r))]))
            .collect();
        let mut c = spec(&frames[0]);
        c.samples = frames
            .iter()
            .map(|f| (f.sample().to_vec(), 20, KEY))
            .collect();
        c.colr = (9, 18, 9, false);
        c.dvvc = Some(bx(b"dvvC", &crate::dolby::dvvc(1)));
        let copy = write(&src, &c);
        (src, copy)
    }

    /// A flat `w` x `h` 4:2:0 frame of `depth` bits, encoded by av1-rs as video at 30 fps.
    fn enc_with(w: u32, h: u32, depth: u8, color: ColorInfo) -> Encoded {
        enc_md(w, h, depth, color, &[])
    }

    /// [`enc_with`] with the metadata OBUs `md`.
    fn enc_md(w: u32, h: u32, depth: u8, color: ColorInfo, md: &[Metadata]) -> Encoded {
        let (wu, hu) = (w as usize, h as usize);
        let (cw, ch) = (wu.div_ceil(2), hu.div_ceil(2));
        let mid = 1u16 << (depth - 1);
        let (y, uv) = (vec![mid; wu * hu], vec![mid; cw * ch]);
        let img = Image {
            width: w,
            height: h,
            bit_depth: depth,
            layout: Layout::Yuv420,
            planes: [&y, &uv, &uv],
            strides: [wu, cw, cw],
            color,
        };
        let opts = EncodeOptions {
            still_picture: false,
            video: Some(VideoTiming {
                timescale: 600,
                min_gap: Some(20),
                max_frames_per_second: 3,
            }),
            ..EncodeOptions::default()
        };
        let limits = ::av1::Limits::default();
        ::av1::encode_with_metadata(&img, &opts, md, &limits, &GO).unwrap()
    }

    /// The 32x24 copy frame of the 64x48 source at a cap of 24.
    fn enc() -> Encoded {
        enc_with(32, 24, 8, BT709)
    }

    /// What [`write`] makes a copy of.
    struct Spec {
        /// `(sample, duration, flags)` in decode order.
        samples: Vec<(Vec<u8>, u32, u32)>,
        av1c: Vec<u8>,
        entry: (u16, u16),
        /// The `colr`: primaries, transfer, matrix, full range.
        colr: (u16, u16, u16, bool),
        /// A whole `dvvC` box, written after `av1C`.
        dvvc: Option<Vec<u8>>,
    }

    /// Three samples of `e` of 20 ticks, its `av1C`, a 32x24 entry and a BT.709 `colr`.
    fn spec(e: &Encoded) -> Spec {
        Spec {
            samples: vec![(e.sample().to_vec(), 20, KEY); 3],
            av1c: [&e.av1c[..], &e.sequence_header[..]].concat(),
            entry: (32, 24),
            colr: (1, 1, 1, false),
            dvvc: None,
        }
    }

    /// The copy as isobmff-rs's writer makes it, with the source's headers, in one fragment.
    fn write(src: &[u8], c: &Spec) -> Vec<u8> {
        let iso = isobmff::Limits::default();
        let m = isobmff::read_movie(Cursor::new(src), &iso, &GO).unwrap();
        let v = &m.tracks[0];
        let at = |e: Extent| &src[e.offset as usize..e.end().unwrap() as usize];
        let (primaries, transfer, matrix, full_range) = c.colr;
        let spec = isobmff::MovieSpec {
            mvhd: at(m.mvhd),
            video: isobmff::Av1Track {
                header: isobmff::TrackHeader {
                    tkhd: at(v.tkhd),
                    mdhd: at(v.mdhd),
                    hdlr: at(v.hdlr),
                    edits: &[],
                    start: 0,
                },
                width: u32::from(c.entry.0) << 16,
                height: u32::from(c.entry.1) << 16,
                entry_width: c.entry.0,
                entry_height: c.entry.1,
                av1c: &c.av1c,
                colr: isobmff::Nclx {
                    primaries,
                    transfer,
                    matrix,
                    full_range,
                },
                pasp: None,
                mdcv: None,
                clli: None,
                amve: None,
                dvvc: c.dvvc.as_deref(),
                clap: None,
                tapt: None,
            },
            audio: &[],
            raw: None,
        };
        let mut w = isobmff::MovieWriter::new(Vec::new(), &spec, &iso, &GO).unwrap();
        for (data, duration, flags) in &c.samples {
            let s = isobmff::WriteSample {
                duration: *duration,
                cto: 0,
                flags: *flags,
            };
            w.push(v.id, s, data).unwrap();
        }
        let (top, body) = w.finish().unwrap();
        [top, body].concat()
    }

    fn go(src: &[u8], copy: &[u8]) -> Result<Av1, Error> {
        check(Cursor::new(src), Cursor::new(copy), &P24, &L, &GO)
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

    fn named(a: &Av1) -> [(&'static str, Check); 9] {
        [
            ("config", a.config),
            ("colour", a.colour),
            ("size", a.size),
            ("frames", a.frames),
            ("flags", a.flags),
            ("level", a.level),
            ("limits", a.limits),
            ("btrt", a.btrt),
            ("metadata", a.metadata),
        ]
    }

    /// Every check but those in `but` runs and passes.
    fn pass_but(a: &Av1, but: &[&str]) {
        for (name, c) in named(a) {
            if !but.contains(&name) {
                assert!(c.ran && c.pass, "{name}: {a:?}");
            }
        }
    }

    /// The position of the first `kind` in `f` at or after `from`.
    fn find(f: &[u8], kind: &[u8; 4], from: usize) -> usize {
        from + f[from..].windows(4).position(|w| w == kind).unwrap()
    }

    /// The own walk of `data`.
    fn walk(data: &[u8]) -> Obus {
        obus(data, |_| {})
    }

    /// An OBU with a one-byte size field.
    fn obu(kind: u8, payload: &[u8]) -> Vec<u8> {
        let size = u8::try_from(payload.len()).unwrap();
        [vec![(kind << 3) | 2, size], payload.to_vec()].concat()
    }

    /// A sequence header OBU in the layout of av1-rs's own facts tests: 32x24, 8-bit 4:2:0,
    /// BT.709 limited range, `chroma_sample_position` 1, 64x64 superblocks, no order hints,
    /// screen content tools, CDEF or loop restoration; `level`, superres and film grain given.
    fn toy_seq(level: u8, superres: bool, grain: bool) -> Vec<u8> {
        toy_seq_idc(level, superres, grain, 0)
    }

    /// [`toy_seq`] with `operating_point_idc[0]` `idc`.
    fn toy_seq_idc(level: u8, superres: bool, grain: bool, idc: u16) -> Vec<u8> {
        let mut w = Bits::default();
        w.put(3, 0); // seq_profile
        w.put(1, 0); // still_picture
        w.put(1, 0); // reduced_still_picture_header
        w.put(1, 0); // timing_info_present_flag
        w.put(1, 0); // initial_display_delay_present_flag
        w.put(5, 0); // operating_points_cnt_minus_1
        w.put(12, u64::from(idc)); // operating_point_idc[0]
        w.put(5, u64::from(level)); // seq_level_idx[0]
        if level > 7 {
            w.put(1, 0); // seq_tier[0]
        }
        w.put(4, 4); // frame_width_bits_minus_1
        w.put(4, 4); // frame_height_bits_minus_1
        w.put(5, 31); // max_frame_width_minus_1
        w.put(5, 23); // max_frame_height_minus_1
        w.put(1, 0); // frame_id_numbers_present_flag
        w.put(1, 0); // use_128x128_superblock
        w.put(1, 0); // enable_filter_intra
        w.put(1, 0); // enable_intra_edge_filter
        w.put(4, 0); // interintra, masked, warped, dual_filter
        w.put(1, 0); // enable_order_hint
        w.put(1, 0); // seq_choose_screen_content_tools
        w.put(1, 0); // seq_force_screen_content_tools
        w.put(1, u64::from(superres)); // enable_superres
        w.put(2, 0); // enable_cdef, enable_restoration
        w.put(1, 0); // high_bitdepth
        w.put(1, 0); // mono_chrome
        w.put(1, 1); // color_description_present_flag
        w.put(24, 0x01_01_01); // color_primaries, transfer_characteristics, matrix_coefficients
        w.put(1, 0); // color_range
        w.put(2, 1); // chroma_sample_position
        w.put(1, 0); // separate_uv_delta_q
        w.put(1, u64::from(grain)); // film_grain_params_present
        obu(1, &w.trailing())
    }

    /// An `OBU_FRAME` of one tile for a 32x24 [`toy_seq`] (the frame header of av1-rs's facts
    /// tests, with no tile info bits at this size): `frame_type` 0 (key) or 2 (intra only); a
    /// hidden frame is showable; `superres` is `SuperresDenom` for a sequence with superres
    /// enabled; `render` a render size.
    fn toy_frame(
        frame_type: u64,
        show: bool,
        refresh: u8,
        superres: Option<u64>,
        render: Option<(u64, u64)>,
    ) -> Vec<u8> {
        let mut w = Bits::default();
        w.put(1, 0); // show_existing_frame
        w.put(2, frame_type);
        w.put(1, u64::from(show));
        if !show {
            w.put(1, 1); // showable_frame
        }
        let shown_key = frame_type == 0 && show;
        if !shown_key {
            w.put(1, 0); // error_resilient_mode
        }
        w.put(1, 0); // disable_cdf_update
        w.put(1, 0); // frame_size_override_flag
        if !shown_key {
            w.put(8, u64::from(refresh)); // refresh_frame_flags
        }
        if let Some(d) = superres {
            w.put(1, 1); // use_superres
            w.put(3, d - 9); // coded_denom
        }
        match render {
            Some((rw, rh)) => {
                w.put(1, 1); // render_and_frame_size_different
                w.put(16, rw - 1);
                w.put(16, rh - 1);
            }
            None => w.put(1, 0),
        }
        w.put(1, 0); // disable_frame_end_update_cdf
        w.put(1, 1); // uniform_tile_spacing_flag
        w.put(8, 100); // base_q_idx
        w.put(3, 0); // DeltaQYDc, DeltaQUDc, DeltaQUAc coded
        w.put(1, 0); // using_qmatrix
        w.put(1, 0); // segmentation_enabled
        w.put(1, 0); // delta_q_present
        w.put(12, 0); // loop_filter_level[0], loop_filter_level[1]
        w.put(3, 0); // loop_filter_sharpness
        w.put(1, 0); // loop_filter_delta_enabled
        w.put(1, 1); // tx_mode_select
        w.put(1, 0); // reduced_tx_set
        obu(OBU_FRAME, &[w.align(), vec![1, 2, 3, 4]].concat())
    }

    /// An `OBU_FRAME` of one tile that follows a shown key frame of a 32x24 [`toy_seq`], as in
    /// av1-rs's facts tests: an inter frame that refreshes the slots `refresh`, or a shown switch
    /// frame. A hidden frame is showable. Every reference is slot 0.
    fn toy_inter(switch: bool, show: bool, refresh: u8) -> Vec<u8> {
        let mut w = Bits::default();
        w.put(1, 0); // show_existing_frame
        w.put(2, if switch { 3 } else { 1 }); // frame_type
        w.put(1, u64::from(show)); // show_frame
        if !show {
            w.put(1, 1); // showable_frame
        }
        if switch {
            w.put(1, 0); // disable_cdf_update
            w.put(21, 0); // ref_frame_idx
            w.put(5, 31); // frame_width_minus_1
            w.put(5, 23); // frame_height_minus_1
        } else {
            w.put(1, 0); // error_resilient_mode
            w.put(1, 0); // disable_cdf_update
            w.put(1, 0); // frame_size_override_flag
            w.put(3, 7); // primary_ref_frame
            w.put(8, u64::from(refresh)); // refresh_frame_flags
            w.put(21, 0); // ref_frame_idx
        }
        w.put(1, 0); // render_and_frame_size_different
        w.put(1, 0); // allow_high_precision_mv
        w.put(1, 1); // is_filter_switchable
        w.put(1, 0); // is_motion_mode_switchable
        w.put(1, 0); // disable_frame_end_update_cdf
        w.put(1, 1); // uniform_tile_spacing_flag
        w.put(8, 100); // base_q_idx
        w.put(3, 0); // DeltaQYDc, DeltaQUDc, DeltaQUAc coded
        w.put(1, 0); // using_qmatrix
        w.put(1, 0); // segmentation_enabled
        w.put(1, 0); // delta_q_present
        w.put(12, 0); // loop_filter_level[0], loop_filter_level[1]
        w.put(3, 0); // loop_filter_sharpness
        w.put(1, 0); // loop_filter_delta_enabled
        w.put(1, 1); // tx_mode_select
        w.put(1, 0); // reference_select
        w.put(1, 0); // reduced_tx_set
        w.put(7, 0); // is_global
        obu(OBU_FRAME, &[w.align(), vec![1, 2, 3, 4]].concat())
    }

    /// An `OBU_FRAME_HEADER` with `show_existing_frame` of `slot`.
    fn show_existing(slot: u64) -> Vec<u8> {
        let mut w = Bits::default();
        w.put(1, 1); // show_existing_frame
        w.put(3, slot); // frame_to_show_map_idx
        obu(OBU_FRAME_HEADER, &w.trailing())
    }

    /// Three units `unit` of a [`toy_seq`] `seq` at `level`.
    fn toy(seq: &[u8], level: u8, unit: &[u8]) -> Spec {
        Spec {
            samples: vec![(unit.to_vec(), 20, KEY); 3],
            av1c: [&[0x81, level, 0x0D, 0][..], seq].concat(),
            entry: (32, 24),
            colr: (1, 1, 1, false),
            dvvc: None,
        }
    }

    /// The level row of `seq_level_idx` `idx`.
    fn row(idx: u8) -> &'static Av1Level {
        level::AV1.iter().find(|r| r.idx == idx).unwrap()
    }

    #[test]
    fn encoder_copy_passes() {
        let src = source();
        let e = enc();
        let a = go(&src, &write(&src, &spec(&e))).unwrap();
        pass_but(&a, &[]);
        assert_eq!(a.config, ok(0, -1));
        assert_eq!(a.colour, ok(0, PACKED));
        assert_eq!(a.level, ok(0, 0));
        // Every sample in one 1 s window.
        let n = i64::try_from(e.sample().len()).unwrap();
        assert_eq!(a.btrt, ok(0, 8 * 3 * n));
        // av1-rs's default quality is 85: every frame at its `base_q_idx`.
        let q = QIdx {
            min: 45,
            max: 45,
            lowered: 0,
        };
        assert_eq!(a.q_idx, Some(q));
        // Counted against quality 70, all three frames are lowered; not a pass input.
        let p = Params { q: 70, ..P24 };
        let copy = write(&src, &spec(&e));
        let b = check(Cursor::new(&src), Cursor::new(&copy), &p, &L, &GO).unwrap();
        assert_eq!(b.q_idx, Some(QIdx { lowered: 3, ..q }));
        pass_but(&b, &[]);
    }

    #[test]
    fn q_mapping() {
        // The quality ladder from 85 in steps of 15, at 8 and at 10 bits.
        for (depth, want) in [(8, [45, 83, 120, 157, 194]), (10, [51, 87, 123, 159, 195])] {
            let got = [85, 70, 55, 40, 25].map(|q| q_idx(q, depth));
            assert_eq!(got, want, "{depth}");
        }
        for depth in [8, 10] {
            assert_eq!(q_idx(0, depth), 255);
            assert_eq!(q_idx(100, depth), 1);
            assert_eq!(q_idx(255, depth), 1);
        }
        // 45 - 44 * 8 / 15.
        assert_eq!(q_idx(93, 8), 22);
    }

    #[test]
    fn invalid_params() {
        let src = source();
        let copy = write(&src, &spec(&enc()));
        for p in [Params { q: 101, ..P24 }, Params { r: 3, ..P24 }] {
            let r = check(Cursor::new(&src), Cursor::new(&copy), &p, &L, &GO);
            assert_eq!(r, Err(Error::InvalidParams));
        }
        let edge = Params {
            q: 100,
            r: 2,
            ..P24
        };
        assert!(check(Cursor::new(&src), Cursor::new(&copy), &edge, &L, &GO).is_ok());
    }

    /// An audio `mp4a` entry of version 1 that cannot be written as one of version 0 is refused
    /// before the copy is read (`docs/plans/2026-12-14-quicktime-mp4a.md`).
    #[test]
    fn source_quicktime_mp4a() {
        let copy = write(&source(), &spec(&enc()));
        let audio = trak_timed(&Timed {
            id: 2,
            handler: *b"soun",
            entry: mp4a_with(1, &[]),
            ts: 48000,
            edits: Vec::new(),
            stts: vec![1024; 3],
            ctts: None,
            tkhd: 64,
            mdhd: None,
            size: 7,
        });
        let video = video_trak(1, visual(b"hvc1", &[hvcc_of(&SPS, &[])]));
        let src = file(&[video, audio]);
        let run = check(
            Cursor::new(&src),
            Cursor::new(copy.as_slice()),
            &P24,
            &L,
            &GO,
        );
        assert_eq!(
            run.map(|_| ()),
            Err(Error::Unsupported(Feature::AudioCodec))
        );
    }

    /// An H.264 SPS NAL unit (H.264 7.3.2.1.1 and E.1.1): Baseline, 64 wide and `mbs_high`
    /// macroblocks high, a BT.709 limited-range VUI and `aspect_ratio_idc` `sar` (0: none).
    /// `fields` None is `frame_mbs_only_flag` 1; else it is 0, with that
    /// `mb_adaptive_frame_field_flag`.
    fn avc_sps(sar: u8, mbs_high: u32, fields: Option<bool>) -> Vec<u8> {
        let mut b = Bits::default();
        b.put(24, (66 << 16) | 30); // profile_idc, constraint flags, level_idc
        b.ue(0); // seq_parameter_set_id
        b.ue(0); // log2_max_frame_num_minus4
        b.ue(2); // pic_order_cnt_type
        b.ue(1); // max_num_ref_frames
        b.put(1, 0); // gaps_in_frame_num_value_allowed_flag
        b.ue(3); // pic_width_in_mbs_minus1
        if let Some(mbaff) = fields {
            // Map units of two macroblock rows: an odd `mbs_high` is cropped by 16 lines.
            b.ue(mbs_high.div_ceil(2) - 1); // pic_height_in_map_units_minus1
            b.put(1, 0); // frame_mbs_only_flag
            b.put(1, u64::from(mbaff));
            b.put(2, 0b11); // direct_8x8_inference, frame_cropping
            // Left, right, top and bottom, the last two in units of 4 lines.
            for v in [0, 0, 0, (mbs_high % 2) * 4] {
                b.ue(v);
            }
            b.put(1, 1); // vui_parameters_present_flag
        } else {
            b.ue(mbs_high - 1); // pic_height_in_map_units_minus1
            // frame_mbs_only, direct_8x8_inference, no cropping, vui_parameters_present.
            b.put(4, 0b1101);
        }
        b.put(1, u64::from(sar != 0)); // aspect_ratio_info_present_flag
        if sar != 0 {
            b.put(8, u64::from(sar));
        }
        b.put(2, 0b01); // no overscan info, video_signal_type_present_flag
        b.put(5, 0b10101); // video_format 5, limited range, colour_description_present_flag
        b.put(24, 0x01_01_01); // primaries, transfer, matrix
        // No chroma location, timing, HRD, pic_struct or bitstream restriction.
        b.put(6, 0);
        [vec![0x67], escape(&b.trailing())].concat()
    }

    /// An `avc1` source of three times the sample of `nals`: a 64x48 entry with an `avcC` of the
    /// SPS `sps` and the children `extra`.
    fn avc_source(sps: &[u8], extra: &[Vec<u8>], nals: &[&[u8]]) -> Vec<u8> {
        let len = u16::try_from(sps.len()).unwrap().to_be_bytes();
        let record = [&[1, 66, 0, 30, 0xFF, 0xE1][..], &len, sps, &[0]].concat();
        let kids = [vec![bx(b"avcC", &record)], extra.to_vec()].concat();
        let sample = au(nals);
        let size = u32::try_from(sample.len()).unwrap();
        let trak = video_trak_sized(1, visual(b"avc1", &kids), size);
        [head_bytes(&[&sample[..]; 3].concat()), moov(&[trak])].concat()
    }

    #[test]
    fn avc_sources() {
        let copy = write(&source(), &spec(&enc()));
        let run = |src: Vec<u8>| go(&src, &copy).map(|_| ());
        let err = |f: Feature| -> Result<(), Error> { Err(Error::Unsupported(f)) };
        // The first bytes of an IDR slice.
        let idr: &[u8] = &[0x65, 0x88, 0x80];
        let sps = avc_sps(0, 3, None);
        let plain = |extra: &[Vec<u8>]| avc_source(&sps, extra, &[idr]);
        assert_eq!(run(plain(&[])), Ok(()));
        // The copy's only source of the sample aspect ratio is `pasp`: 4:3 is idc 14.
        let pasp = |h: u32, v: u32| bx(b"pasp", &[h.to_be_bytes(), v.to_be_bytes()].concat());
        let wide = |extra: &[Vec<u8>]| run(avc_source(&avc_sps(14, 3, None), extra, &[idr]));
        assert_eq!(wide(&[]), err(Feature::SampleEntryBox));
        assert_eq!(wide(&[pasp(1, 1)]), err(Feature::SampleEntryBox));
        assert_eq!(wide(&[pasp(4, 3)]), Ok(()));
        // An entry size other than the SPS's.
        let tall = avc_source(&avc_sps(0, 4, None), &[], &[idr]);
        assert_eq!(run(tall), err(Feature::SampleEntryBox));
        // The configuration must match the entry type.
        let other = |kind: &[u8; 4], child: Vec<u8>| file(&[video_trak(1, visual(kind, &[child]))]);
        let avc_hvcc = other(b"avc1", hvcc_of(&SPS, &[]));
        assert_eq!(run(avc_hvcc), err(Feature::Codec));
        let hevc_avcc = other(b"hvc1", bx(b"avcC", &[1, 66, 0, 30, 0xFF, 0xE0, 0]));
        assert_eq!(run(hevc_avcc), err(Feature::Codec));
        let dv = bx(b"dvvC", &crate::dolby::dvvc(1));
        assert_eq!(run(plain(&[dv])), err(Feature::DolbyVision));
        // An SPS in a sample: the same one passes, another size does not.
        assert_eq!(run(avc_source(&sps, &[], &[&sps, idr])), Ok(()));
        let grown = avc_source(&sps, &[], &[&avc_sps(0, 4, None), idr]);
        assert_eq!(run(grown), err(Feature::Size));
        // frame_mbs_only_flag 0 is interlace, with MBAFF or without, in the record or in a
        // sample, though every picture here is a frame. The reference path refuses it too:
        // h264-rs decodes field pairs and MBAFF frames.
        let reference = |src: &[u8]| {
            let src = Cursor::new(src);
            crate::reference::source(src, None, &P24, &L, 0, &GO, |_, _| Ok(())).map(|_| ())
        };
        // The bare slice header does not decode, so `Codec` below comes before the decoder.
        assert_eq!(reference(&plain(&[])), Err(Error::Malformed));
        for mbaff in [false, true] {
            let fields = avc_sps(0, 3, Some(mbaff));
            let record = avc_source(&fields, &[], &[idr]);
            assert_eq!(reference(&record), err(Feature::Codec), "{mbaff}");
            assert_eq!(run(record), err(Feature::Codec), "{mbaff}");
            let sample = avc_source(&sps, &[], &[&fields, idr]);
            assert_eq!(reference(&sample), err(Feature::Codec), "{mbaff}");
            assert_eq!(run(sample), err(Feature::Codec), "{mbaff}");
        }
        // SEI: pic_timing (1) and type 132 are not given to the copy; frame packing (45), a
        // Dolby T.35 message and a unit without its trailing byte are refused.
        let msg = |m: &[u8]| run(avc_source(&sps, &[], &[m, idr]));
        assert_eq!(msg(&[0x06, 1, 1, 0, 0x80]), Ok(()));
        assert_eq!(msg(&[0x06, 132, 1, 0, 0x80]), Ok(()));
        assert_eq!(msg(&[0x06, 45, 1, 0, 0x80]), err(Feature::Sei));
        let dolby = [0x06, 4, 5, 0xB5, 0x00, 0x3B, 0x00, 0x01, 0x80];
        assert_eq!(msg(&dolby), err(Feature::DolbyVision));
        assert_eq!(msg(&[0x06, 45, 1, 0, 0x81]), err(Feature::Sei));
        // A `forbidden_zero_bit`.
        assert_eq!(msg(&[0x86, 0x80]), Err(Error::Malformed));
    }

    #[test]
    fn source_errors() {
        let copy = write(&source(), &spec(&enc()));
        let run = |src: &[u8], cap: Option<u32>| {
            check(
                Cursor::new(src),
                Cursor::new(copy.as_slice()),
                &Params {
                    short_side_cap: cap,
                    ..P24
                },
                &L,
                &GO,
            )
            .map(|_| ())
        };
        let err = |f: Feature| -> Result<(), Error> { Err(Error::Unsupported(f)) };
        let with = |s: Sps| source_of(&s, &[]);
        let hvc1 = || visual(b"hvc1", &[hvcc_sps(&SPS)]);
        assert_eq!(run(&source(), Some(24)), Ok(()));
        // Two video tracks; two sample entries; an `avc1` entry; an `hvc1` without `hvcC`.
        let two = file(&[video_trak(1, hvc1()), video_trak(2, hvc1())]);
        assert_eq!(run(&two, Some(24)), err(Feature::VideoTrackCount));
        let mut two = file(&[video_trak(1, [hvc1(), hvc1()].concat())]);
        let p = find(&two, b"stsd", 0);
        two[p + 11] = 2;
        assert_eq!(run(&two, Some(24)), err(Feature::SampleEntryBox));
        let avc1 = file(&[video_trak(1, visual(b"avc1", &[]))]);
        assert_eq!(run(&avc1, Some(24)), err(Feature::Codec));
        let bare = file(&[video_trak(1, visual(b"hvc1", &[nclx(1, 1, 1, false)]))]);
        assert_eq!(run(&bare, Some(24)), err(Feature::Codec));
        // An entry the sample-entry walk fails: a repeated `mdcv`.
        let twice = source_of(&SPS, &[bx(b"mdcv", &[0; 24]), bx(b"mdcv", &[0; 24])]);
        assert_eq!(run(&twice, Some(24)), err(Feature::SampleEntryBox));
        // An `hvcC` without an SPS: invalid data.
        let empty = file(&[video_trak(1, visual(b"hvc1", &[hvcc()]))]);
        assert_eq!(run(&empty, Some(24)), Err(Error::Malformed));
        // 4:2:2 (refused by the probe), 4:0:0, 9 bits, and luma and chroma depths that differ.
        for s in [
            Sps { chroma: 2, ..SPS },
            Sps { chroma: 0, ..SPS },
            Sps {
                depth: (9, 9),
                ..SPS
            },
            Sps {
                depth: (10, 8),
                ..SPS
            },
        ] {
            assert_eq!(run(&with(s), Some(24)), err(Feature::ChromaOrDepth));
        }
        // Wider than hevc-rs's default limit of 16384.
        let wide = Sps {
            width: 16392,
            ..SPS
        };
        assert_eq!(run(&with(wide), Some(24)), err(Feature::Size));
        // An `hvcC` level byte other than the SPS's.
        let mut f = source();
        let p = find(&f, b"hvcC", 0);
        f[p + 4 + 12] = 63;
        assert_eq!(run(&f, Some(24)), err(Feature::SampleEntryBox));
        // Main Still Picture.
        let still = Sps {
            ptl: 3,
            compat: 0x1000_0000,
            ..SPS
        };
        assert_eq!(run(&with(still), Some(24)), err(Feature::ChromaOrDepth));
        // No VUI, primaries 4, chroma sample location type 6.
        let vui = |codes: (u8, u8, u8), loc: Option<u32>| {
            Some(Vui {
                full_range: false,
                codes: Some(codes),
                loc,
            })
        };
        for v in [None, vui((4, 1, 1), None), vui((1, 1, 1), Some(6))] {
            let s = Sps { vui: v, ..SPS };
            assert_eq!(run(&with(s), Some(24)), err(Feature::Colour));
        }
        // Each code point on its own, the other two at 1, over 0..=19: only the allow-list
        // passes.
        let allowed: [&[u8]; 3] = [
            &[1, 2, 5, 6, 9],
            &[1, 2, 6, 13, 14, 15, 16, 18],
            &[1, 2, 5, 6, 9],
        ];
        for (field, list) in allowed.into_iter().enumerate() {
            for code in 0..=19u8 {
                let mut codes = [1, 1, 1];
                codes[field] = code;
                let s = Sps {
                    vui: vui((codes[0], codes[1], codes[2]), None),
                    ..SPS
                };
                let want = if list.contains(&code) {
                    Ok(())
                } else {
                    err(Feature::Colour)
                };
                assert_eq!(run(&with(s), Some(24)), want, "field {field} code {code}");
            }
        }
        // A VUI with no colour description is 2, 2, 2, which passes.
        let plain = Some(Vui {
            full_range: false,
            codes: None,
            loc: None,
        });
        let s = Sps { vui: plain, ..SPS };
        assert_eq!(run(&with(s), Some(24)), Ok(()));
        // A `colr` that differs from the VUI, and one that matches.
        for c in [nclx(1, 1, 9, false), nclx(1, 1, 1, true), nclc(1, 1, 9)] {
            assert_eq!(run(&source_of(&SPS, &[c]), Some(24)), err(Feature::Colour));
        }
        let same = source_of(&SPS, &[nclx(1, 1, 1, false)]);
        assert_eq!(run(&same, Some(24)), Ok(()));
        // An iPhone entry: `hvcC`, `colr`, then the QuickTime terminator of 4 zero bytes, which
        // passes; a 4-byte tail that is not zero does not.
        let tail = |t: Vec<u8>| source_of(&SPS, &[nclx(1, 1, 1, false), t]);
        assert_eq!(run(&tail(vec![0; 4]), Some(24)), Ok(()));
        assert_eq!(
            run(&tail(vec![0, 0, 0, 1]), Some(24)),
            err(Feature::SampleEntryBox)
        );
        // An entry size other than the SPS's, and a cap outside 16..=1080.
        let short = Sps { height: 40, ..SPS };
        assert_eq!(run(&with(short), Some(24)), err(Feature::SampleEntryBox));
        assert_eq!(run(&source(), Some(8)), err(Feature::Size));
    }

    #[test]
    fn colour_codes_pass() {
        // A VUI with no colour description reads as 2, 2, 2 and the copy's sequence header
        // carries the same.
        for (p, t, m, described) in [
            (2, 2, 2, false),
            (5, 6, 5, true),
            (6, 6, 6, true),
            (9, 16, 9, true),
        ] {
            let vui = Some(Vui {
                full_range: false,
                codes: described.then_some((p, t, m)),
                loc: None,
            });
            let src = source_of(&Sps { vui, ..SPS }, &[]);
            let color = ColorInfo {
                color_primaries: p,
                transfer_characteristics: t,
                matrix_coefficients: m,
                ..BT709
            };
            let e = enc_with(32, 24, 8, color);
            let mut c = spec(&e);
            c.colr = (p.into(), t.into(), m.into(), false);
            let a = go(&src, &write(&src, &c)).unwrap();
            pass_but(&a, &[]);
            let packed = (i64::from(p) << 33) | (i64::from(t) << 17) | (i64::from(m) << 1);
            assert_eq!(a.colour, ok(0, packed), "{p} {t} {m}");
        }
    }

    #[test]
    fn hvcc_and_sps_agree() {
        let b = hvcc_sps(&SPS);
        let payload = &b[8..];
        let info = ::hevc::probe_hvcc(payload, &::hevc::Limits::default()).unwrap();
        assert!(hvcc_matches(payload, &info));
        // `general_profile_idc`, a compatibility byte, a constraint byte, the level.
        for at in [1, 3, 8, 12] {
            let mut p = payload.to_vec();
            p[at] ^= 1;
            assert!(!hvcc_matches(&p, &info), "{at}");
        }
        assert!(!hvcc_matches(&payload[..12], &info));
    }

    #[test]
    fn profile_vectors() {
        let intra = 0x0800_0000;
        // Main Intra: profile_idc 4, flag[4] and the Table A.2 constraint row.
        assert!(profile_ok(4, intra, 0x9FA8_0000_0000));
        assert!(profile_ok(4, intra, 0x9DA8_0000_0000)); // Main 10 Intra
        assert!(profile_ok(4, intra, 0x9FA0_0000_0000)); // lower_bit_rate clear
        assert!(!profile_ok(4, intra, 0x99A8_0000_0000)); // Main 12 Intra
        assert!(!profile_ok(4, intra, 0x9F88_0000_0000)); // intra_constraint clear
        assert!(profile_ok(4, 0x4000_0000, 0)); // flag[1]: Main
        assert!(!profile_ok(4, 0, 0));
        assert!(profile_ok(1, 0, 0) && profile_ok(2, 0, 0) && profile_ok(0, 0x2000_0000, 0));
        assert!(!profile_ok(3, 0x1000_0000, 0)); // Main Still Picture
    }

    #[test]
    fn config_bits() {
        let src = source();
        let e = enc();
        let run = |c: &Spec| go(&src, &write(&src, c)).unwrap();
        // Two sequence headers in `configOBUs` (bit 1), which no sample's equals (bit 5).
        let mut c = spec(&e);
        c.av1c.extend_from_slice(&e.sequence_header);
        let a = run(&c);
        assert_eq!(a.config, fails(34, 0));
        pass_but(&a, &["config"]);
        // `av1C` `seq_level_idx_0` 1 against the sequence header's 0.
        let mut c = spec(&e);
        c.av1c[1] = 1;
        let a = run(&c);
        assert_eq!(a.config, fails(4, -1));
        pass_but(&a, &["config"]);
        // A frame OBU with an extension header of `temporal_id` 1.
        let h = e.sequence_header.len();
        assert_eq!(e.sample()[h], 0x32);
        let mut c = spec(&e);
        c.samples[0].0 = [&e.sample()[..h], &[0x36, 0x20][..], &e.sample()[h + 1..]].concat();
        let a = run(&c);
        assert_eq!(a.config, fails(8, 0));
        pass_but(&a, &["config"]);
        // A 10-bit Main 10 source.
        let s10 = Sps {
            depth: (10, 10),
            ptl: 2,
            compat: 0x2000_0000,
            ..SPS
        };
        let src10 = source_of(&s10, &[]);
        let a = go(&src10, &write(&src10, &spec(&e))).unwrap();
        assert_eq!(a.config, fails(16, -1));
        pass_but(&a, &["config"]);
        // Sample 2 with another sequence header (matrix 9).
        let mut c = spec(&e);
        let bt2020 = ColorInfo {
            matrix_coefficients: 9,
            ..BT709
        };
        c.samples[2].0 = enc_with(32, 24, 8, bt2020).sample().to_vec();
        let a = run(&c);
        assert_eq!(a.config, fails(32, 2));
        pass_but(&a, &["config"]);
        // Film grain (bit 6) and superres (bit 7) in `configOBUs` alone, so bit 5 too.
        for (seq, bits) in [
            (toy_seq(0, false, true), 96),
            (toy_seq(0, true, false), 160),
        ] {
            let mut c = spec(&e);
            c.av1c = [&e.av1c[..], &seq[..]].concat();
            let a = run(&c);
            assert_eq!(a.config, fails(bits, 0));
            pass_but(&a, &["config"]);
        }
    }

    #[test]
    fn copy_without_one_av01_track() {
        let src = source();
        let f = write(&src, &spec(&enc()));
        let mut other = f.clone();
        let p = find(&f, b"av01", find(&f, b"stsd", 0));
        other[p + 3] = b'2';
        let mut no_av1c = f.clone();
        let p = find(&f, b"av1C", 0);
        no_av1c[p + 3] = b'D';
        // No video track: the handler is not `vide`.
        let mut no_video = f.clone();
        let p = find(&f, b"vide", find(&f, b"hdlr", 0));
        no_video[p..p + 4].copy_from_slice(b"abcd");
        for x in [other, no_av1c, no_video] {
            let a = go(&src, &x).unwrap();
            assert_eq!(a.config, fails(1, -1));
            for (name, c) in named(&a).into_iter().skip(1) {
                assert_eq!(c, SKIPPED, "{name}");
            }
        }
    }

    #[test]
    fn colour_bits() {
        let e = enc();
        let vui = |full_range: bool, codes: (u8, u8, u8), loc: Option<u32>| Sps {
            vui: Some(Vui {
                full_range,
                codes: Some(codes),
                loc,
            }),
            ..SPS
        };
        for (s, colr, bits) in [
            (vui(false, (9, 14, 9), None), (9, 14, 9, false), 1),
            (vui(true, (1, 1, 1), None), (1, 1, 1, true), 2),
            (vui(false, (1, 1, 1), Some(2)), (1, 1, 1, false), 4),
            (SPS, (1, 1, 9, false), 8),
        ] {
            let src = source_of(&s, &[]);
            let mut c = spec(&e);
            c.colr = colr;
            let a = go(&src, &write(&src, &c)).unwrap();
            assert_eq!(a.colour, fails(bits, PACKED));
            pass_but(&a, &["colour"]);
        }
    }

    #[test]
    fn size_bits() {
        let src = source();
        let e = enc();
        let run = |c: &Spec| go(&src, &write(&src, c)).unwrap();
        // Sample 1 is 34 wide (bit 0), with its own sequence header.
        let wide = enc_with(34, 24, 8, BT709);
        let mut c = spec(&e);
        c.samples[1].0 = wide.sample().to_vec();
        let a = run(&c);
        assert_eq!((a.size, a.config), (fails(1, 1), fails(32, 1)));
        pass_but(&a, &["size", "config"]);
        // A 30-wide entry.
        let mut c = spec(&e);
        c.entry = (30, 24);
        let a = run(&c);
        assert_eq!(a.size, fails(8, -1));
        pass_but(&a, &["size"]);
        // `configOBUs` of a 34x24 sequence (bit 4).
        let mut c = spec(&e);
        c.av1c = [&e.av1c[..], &wide.sequence_header[..]].concat();
        let a = run(&c);
        assert_eq!((a.size, a.config), (fails(16, -1), fails(32, 0)));
        pass_but(&a, &["size", "config"]);
        // A 16x16 render size (bit 2).
        let seq = toy_seq(0, false, false);
        let unit = [seq.clone(), toy_frame(0, true, 0, None, Some((16, 16)))].concat();
        let a = run(&toy(&seq, 0, &unit));
        assert_eq!(a.size, fails(4, 0));
        pass_but(&a, &["size"]);
        // Superres at `SuperresDenom` 16 (bit 1), which the sequence enables (config bit 7).
        let seq = toy_seq(0, true, false);
        let unit = [seq.clone(), toy_frame(0, true, 0, Some(16), None)].concat();
        let a = run(&toy(&seq, 0, &unit));
        assert_eq!((a.size, a.config), (fails(2, 0), fails(128, -1)));
        pass_but(&a, &["size", "config"]);
    }

    #[test]
    fn frames_bits() {
        let src = source();
        let e = enc();
        let run = |c: &Spec| go(&src, &write(&src, c)).unwrap();
        let seq = toy_seq(0, false, false);
        let key = [seq.clone(), toy_frame(0, true, 0, None, None)].concat();
        pass_but(&run(&toy(&seq, 0, &key)), &[]);
        // Unit 1: a hidden key frame (bit 2), shown by a `show_existing_frame` (bit 3).
        let mut c = toy(&seq, 0, &key);
        let hidden = [
            seq.clone(),
            toy_frame(0, false, 1, None, None),
            show_existing(0),
        ];
        c.samples[1] = (hidden.concat(), 20, 0x0241_0000);
        let a = run(&c);
        assert_eq!(a.frames, fails(12, 1));
        pass_but(&a, &["frames"]);
        let h = e.sequence_header.len();
        // Two shown frames in unit 1 (bit 4), a temporal delimiter (bit 5), a metadata OBU after
        // the frame (bit 7).
        let twice = [e.sample(), &e.sample()[h..]].concat();
        let delimited = [&[0x12, 0][..], e.sample()].concat();
        let late = [e.sample(), &obu(OBU_METADATA, &[6, 1, 2, 3, 0x80])[..]].concat();
        // The late metadata OBU is also one the source does not have (`metadata` bit 0).
        for (unit, bits, meta) in [
            (twice, 16, ok(0, -1)),
            (delimited, 32, ok(0, -1)),
            (late, 128, fails(1, 1)),
        ] {
            let mut c = spec(&e);
            c.samples[1].0 = unit;
            let a = run(&c);
            assert_eq!(a.frames, fails(bits, 1));
            assert_eq!(a.metadata, meta);
            pass_but(&a, &["frames", "metadata"]);
        }
        // A unit the reader refuses (a truncated metadata OBU, an inter frame header cut short,
        // bit 0): the walk stops, and `flags`, `limits` and `metadata` do not run.
        for tail in [obu(OBU_METADATA, &[]), obu(OBU_FRAME_HEADER, &[0x30])] {
            let mut c = spec(&e);
            c.samples[1].0 = [e.sequence_header.clone(), tail].concat();
            let a = run(&c);
            assert_eq!(a.frames, fails(1, 1));
            assert_eq!((a.flags, a.limits, a.metadata), (SKIPPED, SKIPPED, SKIPPED));
            pass_but(&a, &["frames", "flags", "limits", "metadata"]);
        }
        // A switch frame whose header reads (bit 1) stops the walk too.
        let mut c = toy(&seq, 0, &key);
        c.samples[1].0 = toy_inter(true, true, 2);
        let a = run(&c);
        assert_eq!(a.frames, fails(2, 1));
        assert_eq!((a.flags, a.limits, a.metadata), (SKIPPED, SKIPPED, SKIPPED));
        pass_but(&a, &["frames", "flags", "limits", "metadata"]);
        // An inter frame is accepted: not sync, depends on a sample, may be depended on.
        let mut c = toy(&seq, 0, &key);
        c.samples[1] = (toy_inter(false, true, 2), 20, INTER);
        pass_but(&run(&c), &[]);
        // The first unit without a sequence header (bit 8).
        let mut c = toy(&seq, 0, &key);
        c.samples[0].0 = toy_frame(0, true, 0, None, None);
        let a = run(&c);
        assert_eq!(a.frames, fails(256, 0));
        assert_eq!(a.flags, fails(2, 0));
        pass_but(&a, &["frames", "flags"]);
        // Bit 6: operating point 0 of `operating_point_idc` 0x101 holds temporal layer 0 only,
        // so the reader drops a metadata OBU of `temporal_id` 1 that the own walk counts. The
        // sequence header fails `config` bit 3, and the OBU `metadata` bit 0.
        let seq = toy_seq_idc(0, false, false, 0x101);
        let key = [seq.clone(), toy_frame(0, true, 0, None, None)].concat();
        let mut c = toy(&seq, 0, &key);
        let layered = vec![(OBU_METADATA << 3) | 6, 0x20, 4, 6, 1, 2, 0x80];
        c.samples[1].0 = [seq.clone(), layered, toy_frame(0, true, 0, None, None)].concat();
        let a = run(&c);
        assert_eq!(a.frames, fails(64, 1));
        assert_eq!(a.config, fails(8, -1));
        assert_eq!(a.metadata, fails(1, 1));
        pass_but(&a, &["frames", "config", "metadata"]);
    }

    /// Sample flags of a unit whose frames refresh no slot, not sync, depending on a sample.
    const UNREFERENCED: u32 = 0x0181_0000;

    /// A hidden inter frame refreshing slot 2 with a shown one that refreshes none in unit 1,
    /// and a `show_existing_frame` of slot 2 in unit 2. Unit 1 has a frame that refreshes a
    /// slot, so it needs `sample_is_depended_on` 1 (`INTER`); unit 2 refreshes none, so it
    /// needs 2 (`flags` bit 3).
    #[test]
    fn hidden_inter_units() {
        let src = source();
        let run = |c: &Spec| go(&src, &write(&src, c)).unwrap();
        let seq = toy_seq(0, false, false);
        let key = [seq.clone(), toy_frame(0, true, 0, None, None)].concat();
        let pair = [toy_inter(false, false, 4), toy_inter(false, true, 0)].concat();
        let mut c = toy(&seq, 0, &key);
        c.samples[1] = (pair, 20, INTER);
        c.samples[2] = (show_existing(2), 20, UNREFERENCED);
        pass_but(&run(&c), &[]);
        // Unit 2 with flag 1 fails `flags` bit 3 at sample 2.
        c.samples[2].2 = INTER;
        let a = run(&c);
        assert_eq!(a.flags, fails(8, 2));
        pass_but(&a, &["flags"]);
        // Unit 1 with flag 2 fails the same bit at sample 1, as one frame refreshes slot 2.
        c.samples[2].2 = UNREFERENCED;
        c.samples[1].2 = UNREFERENCED;
        let a = run(&c);
        assert_eq!(a.flags, fails(8, 1));
        pass_but(&a, &["flags"]);
    }

    /// A unit of 1080p frames at 30 units a second (a gap of 20 at 600): two decoded frames fit
    /// the decode rate of level 4.1 and not of 4.0, three do not fit 4.1. At level 2.1 a unit
    /// at the compressed-ratio limit of one 640x360 frame is over it with two.
    #[test]
    fn decoded_frames_per_unit() {
        let pic = 1920 * 1080;
        let two = Unit {
            pic,
            decoded: 2 * pic,
            bytes: 1_128,
            headers: 2,
            tiles: 1,
            cols: 1,
            tile_sum: 2,
            tile_area: pic,
            geometry: false,
        };
        let rate = 1 << 1;
        assert_eq!(unit_bits(row(9), &two, Some(20), 600), 0);
        assert_eq!(unit_bits(row(8), &two, Some(20), 600), rate);
        let three = Unit {
            decoded: 3 * pic,
            headers: 3,
            tile_sum: 3,
            ..two
        };
        assert_eq!(unit_bits(row(9), &three, Some(20), 600), rate);
        let one = Unit {
            pic: 230_400,
            decoded: 230_400,
            bytes: 261_360 + 128,
            headers: 1,
            tiles: 1,
            cols: 1,
            tile_sum: 1,
            tile_area: 230_400,
            geometry: false,
        };
        assert_eq!(unit_bits(row(1), &one, Some(20), 600), 0);
        let both = Unit {
            decoded: 460_800,
            headers: 2,
            tile_sum: 2,
            ..one
        };
        assert_eq!(unit_bits(row(1), &both, Some(20), 600), (1 << 4) | rate);
    }

    /// The metadata OBU of the expected T.35 bytes of `rpu`, with a LEB128 `obu_size`.
    fn t35_obu(rpu: &Rpu) -> Vec<u8> {
        let p = copy_obu(rpu);
        let n = p.len();
        let size = if n < 128 {
            vec![u8::try_from(n).unwrap()]
        } else {
            let (low, high) = (n & 0x7F, n >> 7);
            vec![
                u8::try_from(low).unwrap() | 0x80,
                u8::try_from(high).unwrap(),
            ]
        };
        [vec![(OBU_METADATA << 3) | 2], size, p].concat()
    }

    /// A Dolby Vision copy whose unit 1 is a hidden inter frame and a shown one, and unit 2 a
    /// `show_existing_frame`, with unit 1's T.35 OBU between its hidden and its shown frame and
    /// unit 2's before its frame header, passes `frames` and `metadata`. Unit 1's T.35 before
    /// the hidden frame (common decoders attach it to that frame) or after the shown frame
    /// fails `frames` bit 7; so does unit 2's after its `show_existing_frame`.
    #[test]
    fn hidden_inter_units_dolby_vision() {
        let rpus = [dm_rpu(1, None), dm_rpu(0, None), dm_rpu(0, None)];
        let src = dv_source((9, 18, 9), &rpus, 20, None);
        let seq = toy_seq(0, false, false);
        let t35 = |i: usize| t35_obu(&rpus[i]);
        let key = [seq.clone(), t35(0), toy_frame(0, true, 0, None, None)].concat();
        let (hidden, shown) = (toy_inter(false, false, 4), toy_inter(false, true, 0));
        let mut c = toy(&seq, 0, &key);
        c.colr = (9, 18, 9, false);
        c.dvvc = Some(bx(b"dvvC", &crate::dolby::dvvc(1)));
        let (first, second) = (
            [hidden.clone(), t35(1), shown.clone()].concat(),
            [t35(2), show_existing(2)].concat(),
        );
        c.samples[1] = (first, 20, INTER);
        c.samples[2] = (second, 20, UNREFERENCED);
        let a = go(&src, &write(&src, &c)).unwrap();
        assert!(a.frames.ran && a.frames.pass, "{a:?}");
        assert_eq!(a.metadata, ok(0, -1));
        for bad in [
            [t35(1), hidden.clone(), shown.clone()].concat(),
            [hidden.clone(), shown.clone(), t35(1)].concat(),
        ] {
            c.samples[1].0 = bad;
            let a = go(&src, &write(&src, &c)).unwrap();
            assert_eq!(a.frames, fails(128, 1));
            assert_eq!(a.metadata, ok(0, -1));
        }
        c.samples[1].0 = [hidden, t35(1), shown].concat();
        c.samples[2].0 = [show_existing(2), t35(2)].concat();
        let a = go(&src, &write(&src, &c)).unwrap();
        assert_eq!(a.frames, fails(128, 2));
    }

    #[test]
    fn own_obu_walk() {
        let e = enc();
        let s = e.sample();
        let h = e.sequence_header.len();
        let o = walk(s);
        let frame = Obus {
            ok: true,
            frames: 1,
            metadata: 0,
            bytes: (s.len() - h) as u64,
            placed: true,
            meta_first: 0,
            meta_last: 0,
        };
        assert_eq!(o, frame);
        // A metadata OBU between the sequence header and the frame counts and is placed.
        let meta = obu(OBU_METADATA, &[6, 1, 2, 3, 0x80]);
        let with = [&s[..h], &meta[..], &s[h..]].concat();
        let want = Obus {
            metadata: 1,
            bytes: (with.len() - h) as u64,
            ..o
        };
        assert_eq!(walk(&with), want);
        let mut payloads = Vec::new();
        obus(&with, |p| payloads.push(p.to_vec()));
        assert_eq!(payloads, [vec![6, 1, 2, 3, 0x80]]);
        // Before the sequence header it is not placed; after the frame it counts that frame
        // (`metadata_placed` then refuses it).
        assert!(!walk(&[&meta[..], s].concat()).placed);
        let late = walk(&[s, &meta[..]].concat());
        assert_eq!((late.placed, late.meta_first, late.meta_last), (true, 1, 1));
        // A sample without a sequence header (an inter unit) may carry metadata before its frame.
        assert!(walk(&[&meta[..], &s[h..]].concat()).placed);
        let two = walk(&[&meta[..], &s[h..], &meta[..]].concat());
        assert_eq!((two.meta_first, two.meta_last), (0, 1));
        // Between a frame header OBU and its tile group it is inside that frame.
        let (fh, tg) = (obu(OBU_FRAME_HEADER, &[0]), obu(OBU_TILE_GROUP, &[0]));
        assert!(!walk(&[&fh[..], &meta[..], &tg[..]].concat()).placed);
        assert!(walk(&[&meta[..], &fh[..], &tg[..]].concat()).placed);
        // A size past the sample, a truncated LEB128, padding and tile list OBUs.
        assert!(!walk(&s[..s.len() - 1]).ok);
        assert!(!walk(&[0x32, 0x80]).ok);
        assert!(!walk(&obu(15, &[])).ok);
        assert!(!walk(&obu(8, &[0])).ok);
        // Without a size field a tile group runs to the end of the sample.
        let bare = walk(&[OBU_TILE_GROUP << 3, 1, 2, 3]);
        let want = Obus {
            frames: 0,
            bytes: 4,
            ..o
        };
        assert_eq!(bare, want);
    }

    #[test]
    fn flags_bits() {
        let src = source();
        let e = enc();
        let run = |c: &Spec| go(&src, &write(&src, c)).unwrap();
        // Sample 1 not sync (bit 1), and also depending on others (bit 2).
        for (flags, bits) in [(0x0241_0000, 2), (0x0141_0000, 6)] {
            let mut c = spec(&e);
            c.samples[1].2 = flags;
            let a = run(&c);
            assert_eq!(a.flags, fails(bits, 1));
            pass_but(&a, &["flags"]);
        }
        // `video_flags(true, true, true)`: not depended on, though a shown key frame refreshes
        // every slot.
        let mut c = spec(&e);
        for s in &mut c.samples {
            s.2 = 0x0280_0000;
        }
        let a = run(&c);
        assert_eq!(a.flags, fails(8, 0));
        pass_but(&a, &["flags"]);
        // No fragment flags (bit 0), and a flag outside the three fields (bit 4).
        let mut reader = HeaderReader::new(&::av1::Limits::default());
        let u = reader
            .read_unit(e.sample(), ::av1::Format::Section5, &GO)
            .unwrap();
        assert_eq!(flag_bits(Some(KEY), &u), 0);
        assert_eq!(flag_bits(None, &u), 1);
        assert_eq!(flag_bits(Some(KEY | 0x0800_0000), &u), 16);
        assert_eq!(flag_bits(Some(KEY | 1), &u), 16);
    }

    #[test]
    fn level_bits() {
        let src = source();
        let e = enc();
        let run = |c: &Spec| go(&src, &write(&src, c)).unwrap();
        // Gaps of 1 tick at 600 are below the 2.0 minimum presentation interval:
        // `Limit::PresentationInterval`, index 9.
        let mut c = spec(&e);
        for s in &mut c.samples {
            s.1 = 1;
        }
        let a = run(&c);
        assert_eq!(a.level, fails(10, 0));
        pass_but(&a, &["level"]);
        // Presentation times not strictly increasing.
        let mut c = spec(&e);
        c.samples[1].1 = 0;
        assert_eq!(run(&c).level, fails(-1, 0));
        // A timescale of 0.
        let mut f = write(&src, &spec(&e));
        let p = find(&f, b"mdhd", 0);
        f[p + 16..p + 20].fill(0);
        assert_eq!(go(&src, &f).unwrap().level, fails(-1, 0));
        // Level 5.0, above the highest allowed (index 1), and level 31, where `limits` does not
        // run.
        for level in [12, 31] {
            let seq = toy_seq(level, false, false);
            let unit = [seq.clone(), toy_frame(0, true, 0, None, None)].concat();
            let a = run(&toy(&seq, level, &unit));
            assert_eq!(a.level, fails(2, i64::from(level)));
            assert_eq!(a.limits.ran, level == 12);
            assert_eq!(a.limits.pass, level == 12);
            pass_but(&a, &["level", "limits"]);
        }
    }

    #[test]
    fn annex_a_unit_rules() {
        // 640x360 at level 2.1 with a gap of 20 at 600: U = 432,000 and n = 230,400, so
        // B = 261,360 is the most bytes U * MaxDisplayRate * gap >= B * MainCR * n * ts allows.
        let u = Unit {
            pic: 230_400,
            decoded: 230_400,
            bytes: 261_360 + 128,
            headers: 1,
            tiles: 1,
            cols: 1,
            tile_sum: 1,
            tile_area: 230_400,
            geometry: false,
        };
        assert_eq!(unit_bits(row(1), &u, Some(20), 600), 0);
        let over = Unit {
            bytes: u.bytes + 1,
            ..u
        };
        assert_eq!(unit_bits(row(1), &over, Some(20), 600), 1 << 4);
        // A single unit: only 5U >= 4B and the tile rules apply.
        assert_eq!(unit_bits(row(1), &over, None, 600), 0);
        let dense = Unit {
            bytes: 540_001 + 128,
            ..u
        };
        assert_eq!(unit_bits(row(1), &dense, None, 600), 1 << 3);
        // Decode rate: n * ts = 138,240,000 against 10,454,400 * gap.
        assert_eq!(unit_bits(row(1), &u, Some(14), 600) & (1 << 1), 0);
        assert_eq!(unit_bits(row(1), &u, Some(13), 600) & (1 << 1), 1 << 1);
        // MaxTiles 8 and MaxTileCols 4 at 2.1, and the tile geometry.
        for (x, bits) in [
            (Unit { tiles: 9, ..u }, 1 << 5),
            (Unit { cols: 5, ..u }, 1 << 5),
            (
                Unit {
                    geometry: true,
                    ..u
                },
                1 << 7,
            ),
        ] {
            assert_eq!(unit_bits(row(1), &x, Some(20), 600), bits);
        }
    }

    #[test]
    fn lookahead_gaps() {
        let u = |bytes| Unit {
            bytes,
            ..Unit::default()
        };
        let due = |bytes, gap, at| {
            Some(Due {
                unit: u(bytes),
                gap,
                at: Some(at),
            })
        };
        let mut l = Lookahead::default();
        assert_eq!(l.push(0, u(1), Some(0)), None);
        assert_eq!(l.push(20, u(2), Some(1)), due(1, Some(20), 0));
        assert_eq!(l.push(50, u(3), Some(2)), due(2, Some(30), 1));
        // The last unit takes the gap before it.
        assert_eq!(l.finish(), due(3, Some(30), 2));
        assert_eq!(l.finish(), None);
        // A single unit has none.
        let mut l = Lookahead::default();
        assert_eq!(l.push(0, u(1), Some(0)), None);
        assert_eq!(l.finish(), due(1, None, 0));
    }

    #[test]
    fn annex_a_window_rules() {
        let w = |bytes, headers| Slot {
            dts: 0,
            bytes,
            headers,
            tiles: headers,
        };
        let wb = |r: &Av1Level, s: &Slot, area: u64, most: u64| {
            window_bits(r, s, area, most, r.main_kbps)
        };
        // The byte-rate cap at 2.1 (MainMbps 3.0): 375,000 bytes in a second pass.
        assert_eq!(wb(row(1), &w(375_000, 30), 1024, 30), 0);
        assert_eq!(wb(row(1), &w(375_001, 30), 1024, 30), 1 << 9);
        // A Dolby Vision copy's cap is the lower of MainMbps and its level's main tier. At 5.0
        // (30 Mbps) against Dolby Vision level 4 (20 Mbps) the second binds: 2,500,001 bytes in
        // a second fail it and pass MainMbps.
        let dv4 = level::DV.get(3).map(|l| l.main_kbps);
        let cap = cap_kbps(row(12), dv4);
        assert_eq!((cap, cap_kbps(row(12), None)), (20_000, 30_000));
        assert_eq!(cap_kbps(row(1), dv4), 3_000);
        let (under, over) = (w(2_500_000, 30), w(2_500_001, 30));
        assert_eq!(window_bits(row(12), &under, 1024, 30, cap), 0);
        assert_eq!(window_bits(row(12), &over, 1024, 30, cap), 1 << 9);
        assert_eq!(wb(row(12), &over, 1024, 30), 0);
        // 151 frame headers in a second at 2.0 (MaxHeaderRate 150).
        assert_eq!(wb(row(0), &w(1000, 150), 1024, 150), 0);
        assert_eq!(wb(row(0), &w(1000, 151), 1024, 151), 1 << 2);
        // Tiles above MaxTiles * 120 = 960 at 2.0.
        let tiles = Slot {
            tiles: 961,
            ..w(1000, 30)
        };
        assert_eq!(wb(row(0), &tiles, 1024, 30), 1 << 6);
        // MaxTileSizeInLumaSamples * NumFrameHeadersSec against 588,251,136.
        assert_eq!(wb(row(0), &w(1000, 150), 3_921_674, 150), 0);
        assert_eq!(wb(row(0), &w(1000, 150), 3_921_675, 150), 1 << 8);
        // The most headers of an earlier window count against a later, larger tile.
        assert_eq!(wb(row(0), &w(1000, 1), 3_921_675, 150), 1 << 8);
        // The window (t - ts, t]: a sample exactly ts back is out.
        let mut budget = 1 << 20;
        let mut win = Window::new(&mut budget).unwrap();
        let s = |dts, bytes| Slot {
            dts,
            bytes,
            headers: 1,
            tiles: 1,
        };
        win.push(s(0, 1), 10);
        win.push(s(5, 2), 10);
        let sums = |bytes, n| Slot {
            dts: 0,
            bytes,
            headers: n,
            tiles: n,
        };
        assert_eq!(win.push(s(10, 4), 10), (sums(6, 2), false));
        // A full ring drops the oldest sample.
        let mut win = Window::new(&mut budget).unwrap();
        for _ in 0..RING {
            assert!(!win.push(s(0, 1), 600).1);
        }
        assert_eq!(win.push(s(0, 1), 600), (sums(301, 301), true));
        assert_eq!(win.peak, 301);
    }

    #[test]
    fn tile_geometry() {
        let ok = |fw, fh, denom, cols: &[u32], rows: &[u32]| tiles(fw, fh, denom, cols, rows).ok;
        let two = Tiles {
            count: 2,
            cols: 2,
            area: 64 * 64,
            ok: true,
        };
        assert_eq!(tiles(96, 64, 8, &[0, 16, 24], &[0, 16]), two);
        // A 4-wide last tile, and a first tile of 32.
        assert!(!ok(68, 64, 8, &[0, 16, 18], &[0, 16]));
        assert!(!ok(96, 64, 8, &[0, 8, 24], &[0, 16]));
        // With superres every tile but the rightmost is at least 128 wide.
        assert!(!ok(192, 64, 16, &[0, 16, 48], &[0, 16]));
        assert!(ok(192, 64, 16, &[0, 32, 48], &[0, 16]));
        // A frame under 16 wide; a tile over 4096 wide; a tile over 4096 x 2304.
        assert!(!ok(8, 64, 8, &[0, 2], &[0, 16]));
        assert!(!ok(4100, 64, 8, &[0, 1025], &[0, 16]));
        assert!(ok(4096, 64, 8, &[0, 1024], &[0, 16]));
        // The width rule takes the tile not cropped: 3648 * 9 / 8 = 4104, though the frame is
        // 3641 wide.
        assert!(!ok(3641, 64, 9, &[0, 912], &[0, 16]));
        assert!(!ok(4096, 2305, 8, &[0, 1024], &[0, 577]));
        assert!(ok(4096, 2304, 8, &[0, 1024], &[0, 576]));
    }

    #[test]
    fn btrt_rules() {
        let rates = (10, 30, 30);
        let b = Btrt {
            buffer_size: 10,
            max_bitrate: 240,
            avg_bitrate: 0,
        };
        assert_eq!(btrt_bits(Some(b), rates, 600, 0), 0);
        assert_eq!(btrt_bits(Some(b), rates, 600, 60), 8);
        let avg = Btrt {
            avg_bitrate: 2400,
            ..b
        };
        assert_eq!(btrt_bits(Some(avg), rates, 600, 60), 0);
        assert_eq!(btrt_bits(None, rates, 600, 60), 1);
    }

    #[test]
    fn btrt_bits_of_the_copy() {
        let src = source();
        let f = write(&src, &spec(&enc()));
        let p = find(&f, b"btrt", 0);
        // `bufferSizeDB`, `maxBitrate`, `avgBitrate`, each one off in both directions.
        for (off, bit) in [(4, 2), (8, 4), (12, 8)] {
            for d in [1, u32::MAX] {
                let mut x = f.clone();
                let r = p + off..p + off + 4;
                let v = u32::from_be_bytes(x[r.clone()].try_into().unwrap()).wrapping_add(d);
                x[r].copy_from_slice(&v.to_be_bytes());
                let a = go(&src, &x).unwrap();
                assert_eq!((a.btrt.pass, a.btrt.summary[0]), (false, bit));
                pass_but(&a, &["btrt"]);
            }
        }
        let mut x = f;
        x[p + 3] = b'X';
        let a = go(&src, &x).unwrap();
        assert_eq!((a.btrt.pass, a.btrt.summary[0]), (false, 1));
        pass_but(&a, &["btrt"]);
    }

    #[test]
    fn budget_and_cancel() {
        // A plain source, and one with SEI messages in its `hvcC` and samples.
        let (sei_src, sei_copy) = hdr_pair();
        let plain = source();
        let plain_copy = write(&plain, &spec(&enc()));
        for (src, c) in [(plain, plain_copy), (sei_src, sei_copy)] {
            let at = |max_alloc: usize| {
                let limits = Limits::new(max_alloc);
                let (s, c) = (Cursor::new(src.as_slice()), Cursor::new(c.as_slice()));
                check(s, c, &P24, &limits, &GO)
            };
            assert_eq!(at(0), Err(Error::LimitExceeded));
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
            assert!(at(hi).is_ok_and(|a| a.metadata == ok(0, -1)));
            assert_eq!(at(lo), Err(Error::LimitExceeded));
            let stop = AtomicBool::new(true);
            let (s, c) = (Cursor::new(src.as_slice()), Cursor::new(c.as_slice()));
            assert_eq!(check(s, c, &P24, &L, &stop), Err(Error::Cancelled));
        }
    }

    #[test]
    fn overlapping_samples_do_not_multiply_the_reads() {
        // `n` samples that are all the same 1000 filler NAL units and a slice: 11 KB for 1000.
        let data = [au(&[&[41 << 1, 1]]).repeat(1000), au(&[&SLICE[..]])].concat();
        let reads_per_byte = |n| {
            let f = overlapping(&visual(b"hvc1", &[hvcc_with(&[])]), &data, n);
            let read = std::cell::Cell::new(0);
            let counted = || Counted {
                file: Cursor::new(&f),
                read: &read,
            };
            let r = check(counted(), counted(), &P24, &L, &GO);
            (r.map(|_| ()), read.get() / f.len())
        };
        let (r, n) = reads_per_byte(1);
        assert!(r.is_ok() && n < 16, "{r:?} {n}");
        let (_, n) = reads_per_byte(1000);
        assert!(n < 16, "{n} bytes read per byte of the file");
    }

    // The metadata OBUs against the source's SEI messages.

    /// A NAL unit of `nal_type` (layer 0, `nuh_temporal_id_plus1` 1) with the RBSP `rbsp`,
    /// escaped.
    fn nal(nal_type: u8, rbsp: &[u8]) -> Vec<u8> {
        [vec![nal_type << 1, 1], escape(rbsp)].concat()
    }

    /// A `payloadType` or `payloadSize` (H.265 7.3.5): bytes of 0xFF, then the rest.
    fn ff(mut v: usize) -> Vec<u8> {
        let mut out = Vec::new();
        while v >= 255 {
            out.push(0xFF);
            v -= 255;
        }
        out.push(v as u8);
        out
    }

    /// A prefix (39) or suffix (40) SEI NAL unit of the messages `msgs`.
    fn sei_nal(nal_type: u8, msgs: &[(u32, &[u8])]) -> Vec<u8> {
        let mut rbsp = Vec::new();
        for &(ty, p) in msgs {
            rbsp.extend(ff(ty as usize));
            rbsp.extend(ff(p.len()));
            rbsp.extend_from_slice(p);
        }
        rbsp.push(0x80);
        nal(nal_type, &rbsp)
    }

    /// The SPS NAL unit of the [`hvcc_sps`] of `s`.
    fn sps_nal(s: &Sps) -> Vec<u8> {
        hvcc_sps(s)[8 + 28..].to_vec()
    }

    /// The [`hvcc_of`] of [`SPS`].
    fn hvcc_with(extra: &[Vec<u8>]) -> Vec<u8> {
        hvcc_of(&SPS, extra)
    }

    /// A 64x48 `hvc1` source of the `hvcC` `hvcc` whose samples are `samples` (NAL units with
    /// 4-byte lengths), each padded with a filler NAL unit to one size, `gap` ticks apart at
    /// 600, with the composition offsets `ctts`.
    fn sei_source(hvcc: Vec<u8>, samples: &[Vec<u8>], gap: u32, ctts: Option<Vec<i32>>) -> Vec<u8> {
        let size = samples.iter().map(Vec::len).max().unwrap() + 8;
        let data: Vec<u8> = samples
            .iter()
            .flat_map(|s| {
                let fill = [vec![38 << 1, 1], vec![0xFF; size - s.len() - 6]].concat();
                [s.clone(), au(&[fill.as_slice()])].concat()
            })
            .collect();
        let n = u32::try_from(samples.len()).unwrap();
        let t = Timed {
            id: 1,
            handler: *b"vide",
            entry: visual(b"hvc1", &[hvcc]),
            ts: 600,
            edits: Vec::new(),
            stts: vec![gap; samples.len()],
            ctts,
            tkhd: n * gap,
            mdhd: None,
            size: u32::try_from(size).unwrap(),
        };
        [head_bytes(&data), moov(&[trak_timed(&t)])].concat()
    }

    /// The sample of `e` with metadata OBUs of the payloads `md` after its sequence header.
    fn with_md(e: &Encoded, md: &[Vec<u8>]) -> Vec<u8> {
        let h = e.sequence_header.len();
        let obus: Vec<u8> = md.iter().flat_map(|p| obu(OBU_METADATA, p)).collect();
        [&e.sample()[..h], &obus[..], &e.sample()[h..]].concat()
    }

    /// A copy of [`enc`] whose sample `i` carries the metadata OBU payloads `md[i]`.
    fn md_copy(src: &[u8], md: &[Vec<Vec<u8>>]) -> Vec<u8> {
        let e = enc();
        let mut c = spec(&e);
        c.samples = md.iter().map(|m| (with_md(&e, m), 20, KEY)).collect();
        write(src, &c)
    }

    /// `[metadata_type] ++ data ++ [0x80]`.
    fn md(metadata_type: u8, data: &[u8]) -> Vec<u8> {
        [&[metadata_type][..], data, &[0x80][..]].concat()
    }

    /// `[6, payloadType] ++ data ++ [0x80]`.
    fn private(ty: u8, data: &[u8]) -> Vec<u8> {
        md(6, &[&[ty][..], data].concat())
    }

    const CLL: [u8; 4] = [0x03, 0xE8, 0x01, 0x90];

    /// The MDCV and CLL of [`hdr_pair`] as metadata OBU payloads.
    fn hdr() -> Vec<Vec<u8>> {
        vec![md(2, &bt2020_av1()), md(1, &CLL)]
    }

    /// The metadata OBU payloads of frame 0 of [`hdr_pair`].
    fn hdr_frame0() -> Vec<Vec<u8>> {
        let udu = vec![private(5, b"x265 build"), private(5, b"first")];
        [hdr(), udu].concat()
    }

    /// A source of three pictures with an MDCV, a CLL and a user data unregistered SEI (5) in
    /// the `hvcC`, a 132 suffix SEI on each picture and a second 5 on picture 0, and its copy.
    fn hdr_pair() -> (Vec<u8>, Vec<u8>) {
        let pre = sei_nal(
            39,
            &[
                (137, &bt2020()[..]),
                (144, &CLL[..]),
                (5, &b"x265 build"[..]),
            ],
        );
        let hash = sei_nal(40, &[(132, &[0; 17][..])]);
        let own = sei_nal(39, &[(5, &b"first"[..])]);
        let first = au(&[&own[..], &SLICE[..], &hash[..]]);
        let next = au(&[&SLICE[..], &hash[..]]);
        let src = sei_source(hvcc_with(&[pre]), &[first, next.clone(), next], 20, None);
        let copy = md_copy(&src, &[hdr_frame0(), hdr(), hdr()]);
        (src, copy)
    }

    /// A source whose info SEI (5) is in the `hvcC` and again in band in picture 0, as x265
    /// writes it with `repeat-headers`, and in band in picture 1. Picture 0 also has a 136 of
    /// the same bytes and a 5 one byte apart. The expected lists of the three frames.
    fn repeat_pair() -> (Vec<u8>, [Vec<Vec<u8>>; 3]) {
        let (info, near) = (&b"x265 build"[..], &b"x265 builD"[..]);
        let pre = sei_nal(39, &[(5, info)]);
        let own = sei_nal(39, &[(5, info), (136, info), (5, near)]);
        let again = sei_nal(39, &[(5, info)]);
        let first = au(&[&own[..], &SLICE[..]]);
        let second = au(&[&again[..], &SLICE[..]]);
        let third = au(&[&SLICE[..]]);
        let src = sei_source(hvcc_with(&[pre]), &[first, second, third], 20, None);
        let f0 = vec![private(5, info), private(136, info), private(5, near)];
        (src, [f0, vec![private(5, info)], vec![]])
    }

    /// The metadata OBU of `metadata_type` and `payload`, as av1-rs's video encoder takes it.
    fn meta(metadata_type: u64, payload: &[u8]) -> Metadata {
        Metadata {
            metadata_type,
            payload: payload.to_vec(),
        }
    }

    /// The MDCV of [`hdr`] and the CLL `cll`.
    fn hdr_meta(cll: &[u8]) -> Vec<Metadata> {
        vec![meta(2, &bt2020_av1()), meta(1, cll)]
    }

    /// Three 32x24 frames at 30 fps coded by av1-rs's video encoder, a key frame at most every
    /// second frame, frame `i` with the metadata `md[i]`: each unit's `key` and sample, and the
    /// `av1C` with the sequence header.
    pub(crate) fn video(md: &[Vec<Metadata>]) -> (Vec<(bool, Vec<u8>)>, Vec<u8>) {
        video_as(md, 8, BT709)
    }

    /// [`video`] at `depth` bits in the colour `color`.
    fn video_as(
        md: &[Vec<Metadata>],
        depth: u8,
        color: ColorInfo,
    ) -> (Vec<(bool, Vec<u8>)>, Vec<u8>) {
        let format = VideoFormat {
            width: 32,
            height: 24,
            bit_depth: depth,
            layout: Layout::Yuv420,
            color,
        };
        let opts = VideoOptions {
            quality: 85,
            speed: ::av1::Speed::Default,
            timing: VideoTiming {
                timescale: 600,
                min_gap: Some(20),
                max_frames_per_second: 3,
            },
            key_interval: 2,
            rate_cap: None,
        };
        let limits = ::av1::Limits::default();
        let mut e = VideoEncoder::new(&format, &opts, &limits).unwrap();
        let mut units = Vec::new();
        for (t, m) in (0u16..).zip(md) {
            let y: Vec<u16> = (0..32 * 24).map(|i| (i % 32) * 4 + t * 8 + 16).collect();
            let uv = vec![128u16; 16 * 12];
            let frame = VideoFrame {
                image: Image {
                    width: 32,
                    height: 24,
                    bit_depth: depth,
                    layout: Layout::Yuv420,
                    planes: [&y, &uv, &uv],
                    strides: [32, 16, 16],
                    color,
                },
                pts: u64::from(t) * 20,
                force_key: false,
                metadata: m,
            };
            units.extend(e.encode(&frame, &limits, &GO).unwrap());
        }
        units.extend(e.flush(&limits, &GO).unwrap());
        let units = units.iter().map(|u| (u.key, u.sample().to_vec()));
        (
            units.collect(),
            [&e.av1c()[..], e.sequence_header()].concat(),
        )
    }

    /// A copy of the units of [`video`] for `src`: key units sync, the others inter.
    pub(crate) fn video_copy(src: &[u8], units: &[(bool, Vec<u8>)], av1c: &[u8]) -> Vec<u8> {
        let mut c = spec(&enc());
        c.av1c = av1c.to_vec();
        c.samples = units
            .iter()
            .map(|(key, s)| (s.clone(), 20, if *key { KEY } else { INTER }))
            .collect();
        write(src, &c)
    }

    /// The base colour of a Dolby Vision 8.4 source and its copy: BT.2020 primaries and matrix,
    /// HLG transfer, limited range.
    const HLG: ColorInfo = ColorInfo {
        color_primaries: 9,
        transfer_characteristics: 18,
        matrix_coefficients: 9,
        ..BT709
    };

    /// A Dolby Vision 8.4 source of pictures `gap` ticks apart with the composition offsets
    /// `ctts`: a 64x48 `hvc1` entry of a Main 10 `hvcC` whose VUI has the codes `codes` and a
    /// profile 8.4 `dvvC`, picture `i` a [`SLICE`] and the RPU NAL unit of `rpus[i]`.
    fn dv_source(codes: (u8, u8, u8), rpus: &[Rpu], gap: u32, ctts: Option<Vec<i32>>) -> Vec<u8> {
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
        let mut p84 = [0u8; 24];
        p84[..5].copy_from_slice(&[1, 0, 0x10, 0x0D, 0x40]);
        // `sei_source` writes the entry's children as given: the `hvcC`, then the `dvvC`.
        let kids = [hvcc_of(&s, &[]), bx(b"dvvC", &p84)].concat();
        let samples: Vec<Vec<u8>> = rpus.iter().map(|r| au(&[&SLICE[..], &nal_of(r)])).collect();
        sei_source(kids, &samples, gap, ctts)
    }

    /// The T.35 bytes of the expected metadata OBU of `rpu` ([`copy_obu`] without its
    /// `metadata_type` byte and its trailing bits), as a copy gives them to av1-rs's encoder.
    fn t35_of(rpu: &Rpu) -> Vec<u8> {
        let o = copy_obu(rpu);
        o[1..o.len() - 1].to_vec()
    }

    /// The 32x24 copy of `src` coded by av1-rs's video encoder at 10 bits in `color` (its `colr`
    /// too), frame `i` with one metadata OBU of type 4 for each of the T.35 bytes `t35s[i]`, and
    /// a `dvvC` of profile 10 at level 1.
    fn dv_copy(src: &[u8], t35s: &[Vec<Vec<u8>>], color: ColorInfo) -> Vec<u8> {
        let md: Vec<Vec<Metadata>> = t35s
            .iter()
            .map(|f| f.iter().map(|t| meta(4, t)).collect())
            .collect();
        let (units, av1c) = video_as(&md, 10, color);
        let mut c = spec(&enc());
        c.av1c = av1c;
        c.samples = units
            .iter()
            .map(|(key, s)| (s.clone(), 20, if *key { KEY } else { INTER }))
            .collect();
        let ColorInfo {
            color_primaries: p,
            transfer_characteristics: t,
            matrix_coefficients: m,
            ..
        } = color;
        c.colr = (p.into(), t.into(), m.into(), false);
        let mut dvvc = [0u8; 24];
        dvvc[..5].copy_from_slice(&[1, 0, 0x14, 0x0D, 0x40]);
        c.dvvc = Some(bx(b"dvvC", &dvvc));
        write(src, &c)
    }

    /// A Dolby Vision 8.4 source and its copy coded at 10 bits in BT.2020 HLG with the expected
    /// T.35 metadata OBU on every frame pass every check. `metadata` catches a frame without it,
    /// with two, with another provider-oriented code, with another RPU and with the same RPU plus
    /// two zero bytes (bit 0 alone: only the writer-free compare sees it); `colour` bit 4 a
    /// BT.709 copy of a BT.709 source.
    #[test]
    fn dolby_vision_copy() {
        let rpus = [dm_rpu(1, None), dm_rpu(0, None), dm_rpu(0, None)];
        let src = dv_source((9, 18, 9), &rpus, 20, None);
        let good: Vec<Vec<Vec<u8>>> = rpus.iter().map(|r| vec![t35_of(r)]).collect();
        let a = go(&src, &dv_copy(&src, &good, HLG)).unwrap();
        pass_but(&a, &[]);
        assert_eq!(a.metadata, ok(0, -1));
        let mut prefix = t35_of(&rpus[1]);
        prefix[5] ^= 1;
        let padded = padded_obu(&rpus[1]);
        let padded = padded[1..padded.len() - 1].to_vec();
        for (frame1, bits) in [
            (Vec::new(), 0b1001),
            (vec![t35_of(&rpus[1]); 2], 0b1001),
            (vec![prefix], 0b1001),
            (vec![t35_of(&dm_rpu(1, None))], 0b1_0001),
            (vec![padded], 0b1),
        ] {
            let mut t = good.clone();
            t[1] = frame1;
            let a = go(&src, &dv_copy(&src, &t, HLG)).unwrap();
            assert_eq!(a.metadata, fails(bits, 1), "{bits}");
            pass_but(&a, &["metadata"]);
        }
        let bt709 = dv_source((1, 1, 1), &rpus, 20, None);
        let a = go(&bt709, &dv_copy(&bt709, &good, BT709)).unwrap();
        assert_eq!(a.colour, fails(16, PACKED));
        pass_but(&a, &["colour"]);
    }

    /// [`dm_rpu`] without DM data.
    fn no_dm() -> Rpu {
        let mut r = dm_rpu(0, None);
        r.header.vdr_dm_metadata_present_flag = false;
        r.vdr_dm_data = None;
        r
    }

    /// A Dolby Vision 8.4 source at 60 per second with B-frames: decode order 0 to 7 at
    /// presentation times 10, 40, 20, 30, 50, 80, 60, 70 (presentation order decode 0, 2, 3, 1,
    /// 4, 6, 7, 5). The RPU of decode `d` has the L5 left offset `2 * d + 2` (`d + 1` in the
    /// 32x24 copy) and, for decode 1 only, a scene cut; decode `plain` has no DM data.
    fn dv_b_frames(plain: Option<u16>) -> Vec<u8> {
        let rpus: Vec<Rpu> = (0..8u16)
            .map(|d| {
                if plain == Some(d) {
                    no_dm()
                } else {
                    dm_rpu(u64::from(d == 1), Some([2 * d + 2, 0, 0, 0]))
                }
            })
            .collect();
        let ctts = vec![10, 30, 0, 0, 10, 30, 0, 0];
        dv_source((9, 18, 9), &rpus, 10, Some(ctts))
    }

    /// The 32x24 copy of `src` at 10 bits in HLG (its `colr` too), frame `i` a key frame with
    /// the T.35 metadata OBU of `rpus[i]`, and a `dvvC` of profile 10 at level 1.
    fn dv_key_copy(src: &[u8], rpus: &[Rpu]) -> Vec<u8> {
        let frames: Vec<Encoded> = rpus
            .iter()
            .map(|r| enc_md(32, 24, 10, HLG, &[meta(4, &t35_of(r))]))
            .collect();
        let mut c = spec(&frames[0]);
        c.samples = frames
            .iter()
            .map(|f| (f.sample().to_vec(), 20, KEY))
            .collect();
        c.colr = (9, 18, 9, false);
        c.dvvc = Some(bx(b"dvvC", &crate::dolby::dvvc(1)));
        write(src, &c)
    }

    /// [`check`] of `src` and `copy` with the full-frame-rate opt-in.
    fn full(src: &[u8], copy: &[u8]) -> Result<Av1, Error> {
        let all = Params {
            full_frame_rate: true,
            ..P24
        };
        check(Cursor::new(src), Cursor::new(copy), &all, &L, &GO)
    }

    /// Through `sei::Frames` and `dovi_carry::Carry` in `check`, the expected RPU of each kept
    /// frame of [`dv_b_frames`] is the one of the same presentation frame, and the scene cut of
    /// a dropped frame moves to the next kept one in presentation order.
    #[test]
    fn dolby_vision_b_frames_and_dropped_cuts() {
        let want = |d: u16, scene: u64| dm_rpu(scene, Some([d + 1, 0, 0, 0]));
        let cut = |d: u16| want(d, u64::from(d == 1));
        let src = dv_b_frames(None);
        // Every frame kept: presentation order passes, decode order fails bits 0 and 4 from
        // frame 1 on.
        let shown = [0, 2, 3, 1, 4, 6, 7, 5].map(cut);
        let a = full(&src, &dv_key_copy(&src, &shown)).unwrap();
        assert_eq!(a.metadata, ok(0, -1));
        let decoded = [0, 1, 2, 3, 4, 5, 6, 7].map(cut);
        let a = full(&src, &dv_key_copy(&src, &decoded)).unwrap();
        assert_eq!(a.metadata, fails(0b1_0001, 1));
        // Decimated to 30 per second: ranks 0, 2, 4, 6 (decode 0, 3, 4, 7) are kept, and the cut
        // of decode 1 (rank 3) lands on decode 4. A copy without it fails on frame 2.
        let kept = [want(0, 0), want(3, 0), want(4, 1), want(7, 0)];
        let a = go(&src, &dv_key_copy(&src, &kept)).unwrap();
        assert_eq!(a.metadata, ok(0, -1));
        let unmoved = [want(0, 0), want(3, 0), want(4, 0), want(7, 0)];
        let a = go(&src, &dv_key_copy(&src, &unmoved)).unwrap();
        assert_eq!(a.metadata, fails(0b1_0001, 2));
        // Decode 4 without DM data: kept with every frame it passes; decimated, the moved cut
        // has no DM data to land in.
        let plain = dv_b_frames(Some(4));
        let mut shown_plain = shown;
        shown_plain[4] = no_dm();
        let a = full(&plain, &dv_key_copy(&plain, &shown_plain)).unwrap();
        assert_eq!(a.metadata, ok(0, -1));
        let got = go(&plain, &dv_key_copy(&plain, &kept));
        assert_eq!(got.err(), Some(dovi_carry::DOLBY));
    }

    /// A source of three pictures with an MDCV and a CLL in its `hvcC`, and the CLL `cll` in
    /// picture 1: a repeat of the CLL of the `hvcC`, or a change.
    fn cll_source(cll: &[u8; 4]) -> Vec<u8> {
        let pre = sei_nal(39, &[(137, &bt2020()[..]), (144, &CLL[..])]);
        let update = sei_nal(39, &[(144, &cll[..])]);
        let (plain, second) = (au(&[&SLICE[..]]), au(&[&update[..], &SLICE[..]]));
        sei_source(hvcc_with(&[pre]), &[plain.clone(), second, plain], 20, None)
    }

    /// A copy coded inter by av1-rs's video encoder, with the persisting messages on every
    /// unit, passes every check; the key units carry the sequence header and the others do not.
    #[test]
    fn inter_copy_passes() {
        let src = cll_source(&CLL);
        let m = hdr_meta(&CLL);
        let (units, av1c) = video(&[m.clone(), m.clone(), m]);
        assert!(units[0].0 && units.iter().any(|u| !u.0));
        for (key, s) in &units {
            assert_eq!((s[0] >> 3) & 0x0F == OBU_SEQUENCE_HEADER, *key);
        }
        let a = go(&src, &video_copy(&src, &units, &av1c)).unwrap();
        pass_but(&a, &[]);
        assert_eq!(a.frames, ok(0, -1));
        assert_eq!(a.flags, ok(0, -1));
        assert_eq!(a.metadata, ok(0, -1));
        assert!(a.q_idx.is_some());
    }

    /// A metadata OBU after the frame OBU of an inter unit fails `frames` bit 7.
    #[test]
    fn late_metadata_on_an_inter_unit() {
        let src = cll_source(&CLL);
        let m = hdr_meta(&CLL);
        let (mut units, av1c) = video(&[m.clone(), m.clone(), m]);
        let at = units.iter().position(|u| !u.0).unwrap();
        units[at].1.extend(obu(OBU_METADATA, &private(5, b"late")));
        let a = go(&src, &video_copy(&src, &units, &av1c)).unwrap();
        let i = i64::try_from(at).unwrap();
        assert_eq!(a.frames, fails(128, i));
        assert_eq!(a.metadata, fails(1, i));
        pass_but(&a, &["frames", "metadata"]);
    }

    /// A persisting message that changes on an inter unit fails `metadata` bit 1; an exact repeat
    /// on it passes.
    #[test]
    fn persisting_change_on_an_inter_unit() {
        let new: [u8; 4] = [0x03, 0xE9, 0x01, 0x90];
        for cll in [CLL, new] {
            let src = cll_source(&cll);
            let (units, av1c) = video(&[hdr_meta(&CLL), hdr_meta(&cll), hdr_meta(&cll)]);
            assert!(!units[1].0);
            let a = go(&src, &video_copy(&src, &units, &av1c)).unwrap();
            let want = if cll == CLL { ok(0, -1) } else { fails(2, 1) };
            assert_eq!(a.metadata, want, "{cll:?}");
            pass_but(&a, &["metadata"]);
        }
    }

    /// An exact repeat of a 5 or 136 on one picture is expected once; a repeat on a later
    /// picture is that picture's own; a message that is not an exact repeat must be there.
    #[test]
    fn metadata_exact_repeat() {
        let (src, [f0, f1, f2]) = repeat_pair();
        let run = |md: &[Vec<Vec<u8>>]| go(&src, &md_copy(&src, md)).unwrap();
        let a = run(&[f0.clone(), f1.clone(), f2.clone()]);
        pass_but(&a, &[]);
        assert_eq!(a.metadata, ok(0, -1));
        // The repeat carried twice on frame 0, the 136 or the near 5 dropped there.
        let twice = [f0.clone(), vec![f0[0].clone()]].concat();
        let no_136 = vec![f0[0].clone(), f0[2].clone()];
        let no_near = f0[..2].to_vec();
        for x in [twice, no_136, no_near] {
            let a = run(&[x, f1.clone(), f2.clone()]);
            assert_eq!(a.metadata, fails(1, 0));
            pass_but(&a, &["metadata"]);
        }
        // The repeat on picture 1 dropped from frame 1.
        let a = run(&[f0, vec![], f2]);
        assert_eq!(a.metadata, fails(1, 1));
        pass_but(&a, &["metadata"]);
    }

    #[test]
    fn metadata_passes() {
        let (src, copy) = hdr_pair();
        let a = go(&src, &copy).unwrap();
        pass_but(&a, &[]);
        assert_eq!(a.metadata, ok(0, -1));
        // No SEI, no metadata.
        let a = go(&source(), &write(&source(), &spec(&enc()))).unwrap();
        assert_eq!(a.metadata, ok(0, -1));
    }

    #[test]
    fn mdcv_clli_boxes() {
        let fixed = write(&source(), &spec(&enc()));
        let plain = au(&[&SLICE[..]]);
        let three = vec![plain.clone(); 3];
        let m = bt2020();
        let (pass, colour) = (Ok(()), Err(Error::Unsupported(Feature::Colour)));
        // A source with the SEI messages `pre` in its `hvcC`, the payloads of its `mdcv` and
        // `clli` boxes and `samples` `gap` ticks apart, against the fixed copy.
        let run = |pre: &[(u32, &[u8])], boxes: [Option<&[u8]>; 2], samples: &[Vec<u8>], gap| {
            let nals = if pre.is_empty() {
                Vec::new()
            } else {
                vec![sei_nal(39, pre)]
            };
            let kids = [
                hvcc_with(&nals),
                boxes[0].map(|b| bx(b"mdcv", b)).unwrap_or_default(),
                boxes[1].map(|b| bx(b"clli", b)).unwrap_or_default(),
            ]
            .concat();
            go(&sei_source(kids, samples, gap, None), &fixed).map(|_| ())
        };
        // Equal boxes and messages pass, with the copy that carries the metadata too.
        let both = [(137, &m[..]), (144, &CLL[..])];
        let equal = [Some(&m[..]), Some(&CLL[..])];
        let r = run(&both, equal, &three, 20);
        assert_eq!(r, pass);
        let kids = [
            hvcc_with(&[sei_nal(39, &both)]),
            bx(b"mdcv", &m),
            bx(b"clli", &CLL),
        ]
        .concat();
        let src = sei_source(kids, &three, 20, None);
        let a = go(&src, &md_copy(&src, &[hdr(), hdr(), hdr()])).unwrap();
        pass_but(&a, &[]);
        // One byte of the `mdcv`, and another `clli`.
        let mut off = m.clone();
        off[23] ^= 1;
        let r = run(&both, [Some(&off[..]), Some(&CLL[..])], &three, 20);
        assert_eq!(r, colour);
        let cll = [0x03, 0xE8, 0x01, 0x91];
        let r = run(&both, [Some(&m[..]), Some(&cll[..])], &three, 20);
        assert_eq!(r, colour);
        // No presence rule: boxes without messages, and a box without its message.
        let r = run(&[], equal, &three, 20);
        assert_eq!(r, pass);
        let r = run(
            &[(144, &[1, 2, 3, 4][..])],
            [Some(&m[..]), None],
            &three,
            20,
        );
        assert_eq!(r, pass);
        // A 23-byte MDCV message is `Malformed`, whatever the box.
        let r = run(&[(137, &m[..23])], [Some(&m[..]), None], &three, 20);
        assert_eq!(r, Err(Error::Malformed));
        // A differing message on dropped picture 1 of six at 10 ticks.
        let other = sei_nal(39, &[(137, &off[..])]);
        let six = [
            plain.clone(),
            au(&[&other[..], &SLICE[..]]),
            plain.clone(),
            plain.clone(),
            plain.clone(),
            plain,
        ];
        let r = run(&[], [Some(&m[..]), None], &six, 10);
        assert_eq!(r, colour);
        // A 25-byte `mdcv` never equals a message.
        let long = [m.clone(), vec![0]].concat();
        let r = run(&[(137, &m[..])], [Some(&long[..]), None], &three, 20);
        assert_eq!(r, colour);
        // The update runs first: a chromaticity of 50000 is `Unsupported(Sei)`.
        let wide = mdcv_bytes(
            [50000, 39850, 6550, 2300, 35400, 14600, 15635, 16450],
            10_000_000,
            50,
        );
        let r = run(&[(137, &wide[..])], [Some(&m[..]), None], &three, 20);
        assert_eq!(r, Err(Error::Unsupported(Feature::Sei)));
    }

    #[test]
    fn metadata_copy_failures() {
        let (src, _) = hdr_pair();
        let run = |f0: Vec<Vec<u8>>| go(&src, &md_copy(&src, &[f0, hdr(), hdr()])).unwrap();
        let f0 = hdr_frame0();
        let swapped = [vec![f0[1].clone(), f0[0].clone()], f0[2..].to_vec()].concat();
        let hash = [f0.clone(), vec![private(132, &[0; 17])]].concat();
        let mut flipped = f0.clone();
        flipped[0][5] ^= 1;
        let mut cut = f0.clone();
        cut[1].pop();
        let timecode = [f0.clone(), vec![md(5, &[1, 2, 3])]].concat();
        // CLL before MDCV, a 132 carried, one byte flipped, the trailing 0x80 missing, a
        // TIMECODE OBU, and the MDCV missing.
        for x in [swapped, hash, flipped, cut, timecode, f0[1..].to_vec()] {
            let a = run(x);
            assert_eq!(a.metadata, fails(1, 0));
            pass_but(&a, &["metadata"]);
        }
        // Two samples for three kept frames.
        let e = enc();
        let mut c = spec(&e);
        c.samples = vec![(with_md(&e, &f0), 20, KEY), (with_md(&e, &hdr()), 40, KEY)];
        let a = go(&src, &write(&src, &c)).unwrap();
        assert_eq!(a.metadata, fails(4, -1));
        // An MDCV from picture 1 on, whose copy sample 1 is not sync: `metadata` bit 1 and the
        // `flags` sync bit.
        let mdcv = sei_nal(39, &[(137, &bt2020()[..])]);
        let plain = au(&[&SLICE[..]]);
        let with = au(&[&mdcv[..], &SLICE[..]]);
        let src = sei_source(hvcc_with(&[]), &[plain, with.clone(), with], 20, None);
        let one = vec![md(2, &bt2020_av1())];
        let mut c = spec(&e);
        c.samples = vec![
            (with_md(&e, &[]), 20, KEY),
            (with_md(&e, &one), 20, 0x0241_0000),
            (with_md(&e, &one), 20, KEY),
        ];
        let a = go(&src, &write(&src, &c)).unwrap();
        assert_eq!(a.metadata, fails(2, 1));
        assert_eq!(a.flags, fails(2, 1));
        pass_but(&a, &["metadata", "flags"]);
    }

    #[test]
    fn dropped_frames_carry_persisting_messages() {
        // 60 fps at 600, decimated to 30: pictures 0, 2 and 4 are kept. The MDCV of dropped
        // picture 1 goes on kept frames 1 and 2; the 5 of dropped picture 3 is lost, the 5 of
        // picture 2 stays on its own frame.
        let mdcv = sei_nal(39, &[(137, &bt2020()[..])]);
        let udu = |text: &[u8]| sei_nal(39, &[(5, text)]);
        let plain = au(&[&SLICE[..]]);
        let samples = [
            plain.clone(),
            au(&[&mdcv[..], &SLICE[..]]),
            au(&[&udu(&b"two"[..])[..], &SLICE[..]]),
            au(&[&udu(&b"three"[..])[..], &SLICE[..]]),
            plain.clone(),
            plain,
        ];
        let src = sei_source(hvcc_with(&[]), &samples, 10, None);
        let one = md(2, &bt2020_av1());
        let frames = [vec![], vec![one.clone(), private(5, b"two")], vec![one]];
        let copy = md_copy(&src, &frames);
        let a = go(&src, &copy).unwrap();
        pass_but(&a, &[]);
        // With the full-frame-rate opt-in all six are kept: frames 1 and 2 differ, and the
        // count.
        let r = check(
            Cursor::new(&src),
            Cursor::new(&copy),
            &Params {
                full_frame_rate: true,
                ..P24
            },
            &L,
            &GO,
        );
        assert_eq!(r.unwrap().metadata, fails(5, 1));
    }

    #[test]
    fn persisting_messages_follow_presentation_order() {
        // Decode order 0, 1, 2 at presentation times 0, 60, 40: the MDCV of decode sample 2
        // (Display P3 primaries) is in effect before that of sample 1 (BT.2020).
        let p3 = mdcv_bytes(
            [13250, 34500, 7500, 3000, 34000, 16000, 15635, 16450],
            10_000_000,
            50,
        );
        let p3_av1 = mdcv_bytes(
            [44564, 20972, 17367, 45220, 9830, 3932, 20493, 21561],
            256_000,
            82,
        );
        let mdcv = |p: &[u8]| sei_nal(39, &[(137, p)]);
        let samples = [
            au(&[&SLICE[..]]),
            au(&[&mdcv(&bt2020()[..])[..], &SLICE[..]]),
            au(&[&mdcv(&p3[..])[..], &SLICE[..]]),
        ];
        let src = sei_source(hvcc_with(&[]), &samples, 20, Some(vec![0, 40, 0]));
        let frames = [vec![], vec![md(2, &p3_av1)], vec![md(2, &bt2020_av1())]];
        let a = go(&src, &md_copy(&src, &frames)).unwrap();
        assert_eq!(a.metadata, ok(0, -1));
        // In decode order instead.
        let frames = [vec![], vec![md(2, &bt2020_av1())], vec![md(2, &p3_av1)]];
        let a = go(&src, &md_copy(&src, &frames)).unwrap();
        assert_eq!(a.metadata, fails(1, 1));
    }

    #[test]
    fn sei_grouped_by_picture() {
        // A suffix SEI in the `hvcC` has no picture. A prefix SEI after the last slice of
        // sample 0 waits for picture 1; a suffix SEI before the slice of sample 1 has no
        // picture; one after it is picture 1's. A prefix SEI between two slice segments of
        // picture 2 is its own, an SEI of layer 1 is skipped, and a suffix SEI after an end of
        // sequence NAL unit has no picture. The payload of `own` needs emulation prevention.
        let in_hvcc = sei_nal(40, &[(5, &b"hvcC suffix"[..])]);
        let late = sei_nal(39, &[(5, &b"late"[..])]);
        let early = sei_nal(40, &[(5, &b"early"[..])]);
        let own_payload = [0, 0, 1, 0, 0, 2, 0, 0];
        let own = sei_nal(40, &[(5, &own_payload[..])]);
        let mid = sei_nal(39, &[(5, &b"mid"[..])]);
        let mut layer1 = sei_nal(39, &[(5, &b"layer 1"[..])]);
        layer1[1] = 0x09;
        let next_slice = [0x26, 0x01, 0x00];
        let eos = [36u8 << 1, 1];
        let after = sei_nal(40, &[(5, &b"after"[..])]);
        let samples = [
            au(&[&SLICE[..], &late[..]]),
            au(&[&early[..], &SLICE[..], &own[..]]),
            au(&[
                &layer1[..],
                &SLICE[..],
                &mid[..],
                &next_slice[..],
                &eos[..],
                &after[..],
            ]),
        ];
        let src = sei_source(hvcc_with(&[in_hvcc]), &samples, 20, None);
        let frames = [
            vec![],
            vec![private(5, b"late"), private(5, &own_payload)],
            vec![private(5, b"mid")],
        ];
        let a = go(&src, &md_copy(&src, &frames)).unwrap();
        pass_but(&a, &[]);
    }

    #[test]
    fn source_sei_errors() {
        let copy = write(&source(), &spec(&enc()));
        let run = |samples: Vec<Vec<u8>>, gap: u32| {
            let src = sei_source(hvcc_with(&[]), &samples, gap, None);
            go(&src, &copy).map(|_| ())
        };
        let one = |n: &[u8]| vec![au(&[n, &SLICE[..]]); 3];
        let err = |f: Feature| -> Result<(), Error> { Err(Error::Unsupported(f)) };
        let msg = |ty: u32, p: &[u8]| sei_nal(39, &[(ty, p)]);
        let t35 = msg(4, &[0xB5, 0x00, 0x3B, 0x00, 0x01][..]);
        assert_eq!(run(one(&t35[..]), 20), err(Feature::DolbyVision));
        // Another T.35 message (HDR10+), frame packing (45) and an extended type (256).
        let hdr10plus = msg(4, &[0xB5, 0x00, 0x3C, 0x00, 0x01][..]);
        for m in [hdr10plus, msg(45, &[0u8][..]), msg(256, &[0u8][..])] {
            assert_eq!(run(one(&m[..]), 20), err(Feature::Sei));
        }
        // An MDCV of 23 or 25 bytes, a CLL of 3 or 5.
        let b = bt2020();
        let long = [b.clone(), vec![0]].concat();
        for m in [
            msg(137, &b[..23]),
            msg(137, &long[..]),
            msg(144, &CLL[..3]),
            msg(144, &[1u8, 2, 3, 4, 5][..]),
        ] {
            assert_eq!(run(one(&m[..]), 20), Err(Error::Malformed));
        }
        // An SEI NAL unit without exactly the 0x80 trailing byte, in a sample or in the hvcC.
        let mut bad = msg(144, &CLL[..]);
        *bad.last_mut().unwrap() = 0x81;
        assert_eq!(run(one(&bad[..]), 20), Err(Error::Malformed));
        let plain = vec![au(&[&SLICE[..]]); 3];
        let src = sei_source(hvcc_with(&[bad]), &plain, 20, None);
        assert_eq!(go(&src, &copy).map(|_| ()), Err(Error::Malformed));
        // A message on a dropped picture (60 fps, picture 1) is an error too.
        let mut samples = vec![au(&[&SLICE[..]]); 6];
        samples[1] = au(&[&msg(45, &[0u8][..])[..], &SLICE[..]]);
        assert_eq!(run(samples, 10), err(Feature::Sei));
        // A NAL unit length past the sample, and a `forbidden_zero_bit`.
        assert_eq!(
            run(vec![vec![0u8, 0, 0xFF, 0xFF]; 3], 20),
            Err(Error::Malformed)
        );
        let forbidden = [0xA6u8, 0x01, 0x80];
        assert_eq!(run(one(&forbidden[..]), 20), Err(Error::Malformed));
        // An SPS in a sample: the same one passes; another size, depth or colour does not.
        assert_eq!(run(one(&sps_nal(&SPS)[..]), 20), Ok(()));
        let vui = Some(Vui {
            full_range: false,
            codes: Some((9, 14, 9)),
            loc: None,
        });
        for (s, f) in [
            (Sps { width: 48, ..SPS }, Feature::Size),
            (
                Sps {
                    depth: (10, 10),
                    ..SPS
                },
                Feature::ChromaOrDepth,
            ),
            (Sps { vui: None, ..SPS }, Feature::Colour),
            (Sps { vui, ..SPS }, Feature::Colour),
        ] {
            assert_eq!(run(one(&sps_nal(&s)[..]), 20), err(f));
        }
        // Only the SPS a picture uses is checked: one replaced before the next slice, or one
        // after the last slice, passes.
        let wide = sps_nal(&Sps { width: 48, ..SPS });
        let replaced = vec![au(&[&wide[..], &sps_nal(&SPS)[..], &SLICE[..]]); 3];
        assert_eq!(run(replaced, 20), Ok(()));
        let mut unused = vec![au(&[&SLICE[..]]); 3];
        unused[2] = au(&[&SLICE[..], &wide[..]]);
        assert_eq!(run(unused, 20), Ok(()));
        // A slice of PPS 1, which was never sent.
        let pps1 = [0x26u8, 0x01, 0x90];
        assert_eq!(run(one(&pps1[..]), 20), Err(Error::Malformed));
        // A second, equal SPS in the `hvcC` passes.
        let slices = vec![au(&[&SLICE[..]]); 3];
        let src = sei_source(hvcc_with(&[sps_nal(&SPS)]), &slices, 20, None);
        assert_eq!(go(&src, &copy).map(|_| ()), Ok(()));
    }
}
