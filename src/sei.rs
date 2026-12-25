//! The source's SEI messages as the AV1 metadata OBUs of a copy, and the in-band SPS rule, for
//! [`av1::check`](crate::av1::check) (`docs/av1.md`, Metadata). The crate's own scan reads the
//! NAL units of each source sample (H.265 7.3.1, 7.3.2.4, 7.3.5) and groups the SEI messages by
//! picture as hevc-rs's decoder does: a prefix SEI waits for the next picture, the prefix SEI
//! arrays of the `hvcC` for the first picture in decode order, and a suffix SEI belongs to the
//! picture of its sample. The mapping follows H.265 D.2 and AV1 5.8 and 6.7. An H.264 source's
//! messages are read the same way and take the same mapping (`docs/av1.md`, H.264 sources).

use std::collections::VecDeque;
use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::{Extent, Sample};

use crate::av1::{hevc_err, read_into};
use crate::avc::{self, Pasp};
use crate::dovi_carry::{Carry, Rpu};
use crate::rate::{Keep, Order};
use crate::{Error, Feature, boxes};

const SEI: Error = Error::Unsupported(Feature::Sei);
const CHROMA: Error = Error::Unsupported(Feature::ChromaOrDepth);
const COLOUR: Error = Error::Unsupported(Feature::Colour);
const SIZE: Error = Error::Unsupported(Feature::Size);
const TIMING: Error = Error::Unsupported(Feature::Timing);
const SAMPLE_ENTRY: Error = Error::Unsupported(Feature::SampleEntryBox);
const CODEC: Error = Error::Unsupported(Feature::Codec);

/// The ITU-T T.35 country code (United States) and provider code of a Dolby Vision RPU.
const DOLBY_T35: [u8; 3] = [0xB5, 0x00, 0x3B];

/// AV1 `metadata_type` (AV1 6.7.1): HDR CLL, HDR MDCV, and 6, the first unregistered private
/// type.
const TYPE_CLL: u8 = 1;
const TYPE_MDCV: u8 = 2;
const TYPE_PRIVATE: u8 = 6;

/// NAL unit types (H.265 Table 7-1).
const SPS_NUT: u8 = 33;
const PPS_NUT: u8 = 34;
const PREFIX_SEI: u8 = 39;
const SUFFIX_SEI: u8 = 40;

/// The samples whose SEI messages wait in [`Frames`] for the reorder: the 17 of [`Order`].
pub(crate) const HELD: usize = 17;

/// `payloadType` of the decoded picture hash (H.265 D.2.20).
pub(crate) const HASH: u32 = 132;

/// The type a payloadType 132 of a prefix SEI is held under with `hashes`: it takes its bytes of
/// [`MAX_METADATA`] as in hevc-rs but is not given to the caller.
const PREFIX_HASH: u32 = u32::MAX;

/// One SEI message: `payloadType` and its `sei_payload` bytes, emulation prevention removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Message {
    pub(crate) ty: u32,
    pub(crate) payload: Vec<u8>,
}

/// The bytes a list of messages holds.
fn cost(list: &Vec<Message>) -> usize {
    let slots = list.capacity().saturating_mul(size_of::<Message>());
    list.iter()
        .fold(slots, |a, m| a.saturating_add(m.payload.capacity()))
}

/// An MDCV (type 137) or CLL (144) message must equal the payload of the source entry's `mdcv`
/// or `clli`, byte for byte, when the entry has that box. A message of another type, or a box
/// with no message, is not checked.
fn hdr_boxes(msgs: &[Message], hdr: &[Option<Vec<u8>>; 2]) -> Result<(), Error> {
    let [mdcv, clli] = hdr;
    for m in msgs {
        let want = match m.ty {
            137 => mdcv,
            144 => clli,
            _ => continue,
        };
        if want.as_ref().is_some_and(|b| *b != m.payload) {
            return Err(COLOUR);
        }
    }
    Ok(())
}

/// hevc-rs's default `Limits::max_metadata`: the SEI bytes it keeps for a picture, each message
/// its payload plus `size_of::<SeiMessage>()`; a message past it is dropped.
const MAX_METADATA: usize = 1 << 20;

/// The bytes of `max_metadata` the message of `payload` takes.
fn meta(payload: &[u8]) -> usize {
    payload
        .len()
        .saturating_add(size_of::<::hevc::SeiMessage>())
}

/// The bytes of `max_metadata` a list of messages takes.
fn meta_of(list: &[Message]) -> usize {
    list.iter()
        .fold(0, |a, m| a.saturating_add(meta(&m.payload)))
}

/// `from` moved to the end of `into`, as hevc-rs appends a prefix SEI that comes between two
/// slice segments: a message that would take `into` past [`MAX_METADATA`] is dropped.
fn append(into: &mut Vec<Message>, from: &mut Vec<Message>) -> Result<(), Error> {
    let mut used = meta_of(into);
    into.try_reserve_exact(from.len())
        .map_err(|_| Error::LimitExceeded)?;
    for m in std::mem::take(from) {
        let c = used.saturating_add(meta(&m.payload));
        if c <= MAX_METADATA {
            used = c;
            into.push(m);
        }
    }
    Ok(())
}

/// The bits of an RBSP, most significant first.
struct Bits<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<u32> {
        let byte = *self.b.get(self.pos / 8)?;
        let v = (byte >> (7 - self.pos % 8)) & 1;
        self.pos = self.pos.saturating_add(1);
        Some(u32::from(v))
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n);
    }

    /// `ue(v)` (H.265 9.2), `None` above `max`.
    fn ue(&mut self, max: u32) -> Option<u32> {
        let mut zeros = 0u32;
        while self.bit()? == 0 {
            zeros = zeros.saturating_add(1);
            if zeros > 31 {
                return None;
            }
        }
        let mut v = 1u64;
        for _ in 0..zeros {
            v = (v << 1) | u64::from(self.bit()?);
        }
        u32::try_from(v.saturating_sub(1))
            .ok()
            .filter(|&x| x <= max)
    }
}

/// The first bytes of a NAL unit payload with the emulation prevention bytes removed: enough
/// for the ids of a PPS or slice segment header, or of an SPS up to `sps_seq_parameter_set_id`.
fn head(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    unescape(payload.get(..160).unwrap_or(payload), &mut out);
    out
}

/// `sps_seq_parameter_set_id` of an SPS RBSP (H.265 7.3.2.2.1, `profile_tier_level` 7.3.3).
fn sps_id(rbsp: &[u8]) -> Option<usize> {
    sps_head(&mut Bits { b: rbsp, pos: 0 })
}

/// Reads an SPS RBSP up to and with `sps_seq_parameter_set_id`, which it returns.
fn sps_head(r: &mut Bits<'_>) -> Option<usize> {
    r.skip(4);
    let sub = (0..3).try_fold(0usize, |a, _| Some((a << 1) | r.bit()? as usize))?;
    // sps_temporal_id_nesting_flag, the general profile, tier and level.
    r.skip(1 + 88 + 8);
    let mut present = [(0u32, 0u32); 7];
    for p in present.iter_mut().take(sub) {
        *p = (r.bit()?, r.bit()?);
    }
    if sub > 0 {
        r.skip(2 * (8 - sub));
    }
    for &(profile, level) in present.iter().take(sub) {
        r.skip(88 * profile as usize + 8 * level as usize);
    }
    r.ue(15).map(|v| v as usize)
}

/// `frame_mbs_only_flag` of an H.264 SPS RBSP (H.264 7.3.2.1.1), which h264-rs's `Info` does not
/// hold. `None` for a profile other than those h264-rs takes at its pin (66, 77, 88 and 100),
/// whose fields this would not know, and for a short or invalid SPS.
fn frame_mbs_only(rbsp: &[u8]) -> Option<bool> {
    let profile = *rbsp.first()?;
    let mut r = Bits { b: rbsp, pos: 0 };
    // profile_idc, the constraint flags and level_idc.
    r.skip(24);
    r.ue(31)?; // seq_parameter_set_id
    match profile {
        66 | 77 | 88 => {}
        100 => {
            if r.ue(3)? != 1 {
                return None; // chroma_format_idc
            }
            r.ue(6)?; // bit_depth_luma_minus8
            r.ue(6)?; // bit_depth_chroma_minus8
            r.skip(1); // qpprime_y_zero_transform_bypass_flag
            // seq_scaling_matrix_present_flag, then six 4x4 and two 8x8 lists.
            if r.bit()? == 1 {
                for size in [16, 16, 16, 16, 16, 16, 64, 64] {
                    if r.bit()? == 0 {
                        continue;
                    }
                    let mut scale = 8;
                    for _ in 0..size {
                        // delta_scale, se(v); a scale of 0 ends the list.
                        let v = r.ue(256)?;
                        let delta = if v % 2 == 1 { v / 2 + 1 } else { 256 - v / 2 };
                        scale = (scale + delta) % 256;
                        if scale == 0 {
                            break;
                        }
                    }
                }
            }
        }
        _ => return None,
    }
    r.ue(12)?; // log2_max_frame_num_minus4
    match r.ue(2)? {
        0 => {
            r.ue(12)?; // log2_max_pic_order_cnt_lsb_minus4
        }
        1 => {
            r.skip(1); // delta_pic_order_always_zero_flag
            r.ue(u32::MAX)?; // offset_for_non_ref_pic
            r.ue(u32::MAX)?; // offset_for_top_to_bottom_field
            for _ in 0..r.ue(255)? {
                r.ue(u32::MAX)?; // offset_for_ref_frame
            }
        }
        _ => {}
    }
    r.ue(16)?; // max_num_ref_frames
    r.skip(1); // gaps_in_frame_num_value_allowed_flag
    r.ue(u32::MAX)?; // pic_width_in_mbs_minus1
    r.ue(u32::MAX)?; // pic_height_in_map_units_minus1
    r.bit().map(|b| b == 1)
}

/// `sps_max_dec_pic_buffering_minus1 + 1` and `sps_max_num_reorder_pics` of the highest
/// sub-layer, from the payload of an SPS NAL unit (H.265 7.3.2.2.1).
#[cfg(all(test, feature = "fixtures"))]
pub(crate) fn sps_dpb(payload: &[u8]) -> Option<(usize, usize)> {
    let rbsp = head(payload);
    let mut r = Bits { b: &rbsp, pos: 0 };
    sps_head(&mut r)?;
    if r.ue(3)? == 3 {
        r.skip(1);
    }
    // The coded size, the conformance window, the bit depths and the POC length.
    r.ue(u32::MAX)?;
    r.ue(u32::MAX)?;
    if r.bit()? == 1 {
        for _ in 0..4 {
            r.ue(u32::MAX)?;
        }
    }
    for _ in 0..3 {
        r.ue(12)?;
    }
    let sub = usize::from((rbsp.first()? >> 1) & 7);
    let layers = if r.bit()? == 1 { sub + 1 } else { 1 };
    let mut last = None;
    for _ in 0..layers {
        last = Some((r.ue(15)? as usize + 1, r.ue(15)? as usize));
        r.ue(u32::MAX)?;
    }
    last
}

/// `pps_pic_parameter_set_id` and `pps_seq_parameter_set_id` of a PPS RBSP (H.265 7.3.2.3.1).
fn pps_ids(rbsp: &[u8]) -> Option<(usize, u8)> {
    let mut r = Bits { b: rbsp, pos: 0 };
    let pps = r.ue(63)? as usize;
    let sps = u8::try_from(r.ue(15)?).ok()?;
    Some((pps, sps))
}

/// `slice_pic_parameter_set_id` of the slice segment header RBSP of a NAL unit of `kind`
/// (H.265 7.3.6.1).
fn slice_pps(rbsp: &[u8], kind: u8) -> Option<usize> {
    let mut r = Bits { b: rbsp, pos: 0 };
    r.skip(1);
    if (16..=23).contains(&kind) {
        r.skip(1);
    }
    r.ue(63).map(|v| v as usize)
}

/// The VUI fields every SPS must share with the first: the colour code points, the range and
/// `chroma_sample_loc_type_top_field`.
pub(crate) type Colour = (u8, u8, u8, bool, u8);

pub(crate) fn colour(v: &::hevc::Vui) -> Colour {
    (
        v.colour_primaries,
        v.transfer_characteristics,
        v.matrix_coeffs,
        v.video_full_range,
        v.chroma_sample_loc_type_top,
    )
}

/// What every SPS must share with the first SPS of the `hvcC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct First {
    pub(crate) depth: u8,
    /// The cropped size.
    pub(crate) size: (u32, u32),
    pub(crate) colour: Colour,
}

/// The SPS NAL unit `nal` against `first`, in the order vidcopy-rs checks each picture's SPS:
/// not 4:2:0 at 8 or 10 bits with equal depths, or another depth, `ChromaOrDepth`; another
/// cropped size, `Size`; no VUI, or other colour fields, `Colour`. A probe error maps as for the
/// `hvcC`. `cap`: the bytes it may use.
fn sps(nal: &[u8], first: &First, cap: usize) -> Result<(), Error> {
    let n = nal.len().saturating_add(4);
    if n > cap {
        return Err(Error::LimitExceeded);
    }
    let mut s = Vec::new();
    s.try_reserve_exact(n).map_err(|_| Error::LimitExceeded)?;
    s.extend_from_slice(&[0, 0, 0, 1]);
    s.extend_from_slice(nal);
    let limits = ::hevc::Limits {
        max_alloc: cap.saturating_sub(n),
        max_threads: 1,
        ..::hevc::Limits::default()
    };
    let i = ::hevc::probe(&s, &limits).map_err(hevc_err)?;
    if i.chroma_format != ::hevc::ChromaFormat::Yuv420
        || i.bit_depth_luma != i.bit_depth_chroma
        || !matches!(i.bit_depth_luma, 8 | 10)
        || i.bit_depth_luma != first.depth
    {
        return Err(CHROMA);
    }
    if (i.width, i.height) != first.size {
        return Err(SIZE);
    }
    match i.vui {
        Some(v) if colour(&v) == first.colour => Ok(()),
        _ => Err(COLOUR),
    }
}

/// The H.264 SPS NAL unit `nal` against `first`, read as h264-rs reads an `avcC` record that
/// holds it: another depth, `ChromaOrDepth`; another cropped size, `Size`; no VUI, or other
/// colour fields, `Colour`; a sample aspect ratio that `pasp` does not keep, `SampleEntryBox`.
/// h264-rs refuses another profile or chroma format. `frame_mbs_only_flag` 0 is interlace,
/// `Codec`, even when every picture is a frame: h264-rs decodes such frames. `cap`: the bytes it
/// may use.
fn avc_sps(nal: &[u8], first: &First, pasp: Pasp, cap: usize) -> Result<(), Error> {
    let len = u16::try_from(nal.len()).map_err(|_| Error::Malformed)?;
    let n = nal.len().saturating_add(9);
    if n > cap {
        return Err(Error::LimitExceeded);
    }
    let mut record = Vec::new();
    record
        .try_reserve_exact(n)
        .map_err(|_| Error::LimitExceeded)?;
    // configurationVersion 1, the profile and level bytes, 4-byte lengths, one SPS, no PPS.
    record.extend_from_slice(&[1, 0, 0, 0, 0xFF, 1]);
    record.extend_from_slice(&len.to_be_bytes());
    record.extend_from_slice(nal);
    record.push(0);
    let limits = avc::limits(cap.saturating_sub(n));
    let i = avc::info(::h264::probe_avcc(&record, &limits).map_err(avc::err)?);
    if i.bit_depth_luma != first.depth {
        return Err(CHROMA);
    }
    if (i.width, i.height) != first.size {
        return Err(SIZE);
    }
    let v = i.vui.filter(|v| colour(v) == first.colour).ok_or(COLOUR)?;
    if !avc::sar_kept(&v, pasp) {
        return Err(SAMPLE_ENTRY);
    }
    // The RBSP takes the record's place: it is shorter.
    record.clear();
    unescape(nal.get(1..).unwrap_or_default(), &mut record);
    if frame_mbs_only(&record) != Some(true) {
        return Err(CODEC);
    }
    Ok(())
}

/// The type of a NAL unit of layer 0 from its header bytes (H.265 7.3.1.2); `None` for another
/// layer, which hevc-rs skips. `forbidden_zero_bit` set or `nuh_temporal_id_plus1` 0 is
/// `Malformed`.
fn nal_type(h0: u8, h1: u8) -> Result<Option<u8>, Error> {
    if h0 >> 7 != 0 || h1 & 7 == 0 {
        return Err(Error::Malformed);
    }
    if ((h0 & 1) << 5) | (h1 >> 3) != 0 {
        return Ok(None);
    }
    Ok(Some((h0 >> 1) & 0x3F))
}

/// `payload` with the emulation prevention bytes removed (H.265 7.4.2): a 3 after two zeros.
fn unescape(payload: &[u8], out: &mut Vec<u8>) {
    let mut zeros = 0u32;
    for &b in payload {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros.saturating_add(1) } else { 0 };
        out.push(b);
    }
}

/// A `payloadType` or `payloadSize`: bytes of 0xFF added up to the first other byte.
fn number(b: &[u8], pos: &mut usize) -> Option<usize> {
    let mut n = 0usize;
    loop {
        let x = *b.get(*pos)?;
        *pos = pos.saturating_add(1);
        n = n.checked_add(usize::from(x))?;
        if x != 0xFF {
            return Some(n);
        }
    }
}

/// Whether an SEI RBSP is well formed (H.265 7.3.2.4, 7.3.5): one or more whole `sei_message()`s
/// followed by exactly `rbsp_trailing_bits`: the last byte is 0x80, and the messages end just
/// before it. This is the rule hevc-rs applies with `strict_sei`.
fn well_formed(rbsp: &[u8]) -> bool {
    let Some((&0x80, body)) = rbsp.split_last() else {
        return false;
    };
    let mut pos = 0usize;
    while pos < body.len() {
        let ty = number(body, &mut pos).and_then(|t| u32::try_from(t).ok());
        let end = number(body, &mut pos).and_then(|s| pos.checked_add(s));
        match (ty, end) {
            (Some(_), Some(end)) if end <= body.len() => pos = end,
            _ => return false,
        }
    }
    pos > 0
}

/// The `sei_message()`s of a well formed SEI RBSP (H.265 7.3.5): up to the byte that holds
/// `rbsp_stop_one_bit` (the last byte other than 0).
fn walk(rbsp: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    let mut pos = 0usize;
    let stop = rbsp.iter().rposition(|&b| b != 0).unwrap_or(0);
    std::iter::from_fn(move || {
        if pos >= stop {
            return None;
        }
        let ty = u32::try_from(number(rbsp, &mut pos)?).ok()?;
        let size = number(rbsp, &mut pos)?;
        let end = pos.checked_add(size).filter(|&e| e <= stop)?;
        let payload = rbsp.get(pos..end)?;
        pos = end;
        Some((ty, payload))
    })
    .fuse()
}

/// The messages of `rbsp` that hevc-rs keeps after `used` bytes of [`MAX_METADATA`].
fn kept(rbsp: &[u8], mut used: usize) -> impl Iterator<Item = (u32, &[u8])> {
    walk(rbsp).filter(move |(_, p)| {
        let c = used.saturating_add(meta(p));
        let keep = c <= MAX_METADATA;
        if keep {
            used = c;
        }
        keep
    })
}

/// Whether [`kept`] drops a decoded picture hash of `rbsp` after `used` bytes.
fn dropped_hash(rbsp: &[u8], used: usize) -> bool {
    let all = walk(rbsp).filter(|&(ty, _)| ty == HASH).count();
    all != kept(rbsp, used).filter(|&(ty, _)| ty == HASH).count()
}

/// The messages of the SEI NAL unit `nal`, appended to `into` as hevc-rs keeps them: a message
/// that would take `into` past [`MAX_METADATA`] is dropped, except that with `hashes` a dropped
/// decoded picture hash is `Unsupported(Sei)`. Its RBSP copy and the messages it adds may take
/// `cap` bytes.
fn sei(nal: &[u8], into: &mut Vec<Message>, cap: usize, hashes: bool) -> Result<(), Error> {
    let payload = nal.get(2..).unwrap_or_default();
    messages(payload, into, cap, hashes).map(drop)
}

/// The messages of the H.264 SEI NAL unit `nal`, appended to `into`. h264-rs keeps every one,
/// so one that would take `into` past [`MAX_METADATA`] is `LimitExceeded`, not dropped. A
/// malformed unit is `Unsupported(Sei)`, as vidcopy-rs reports it.
fn avc_sei(nal: &[u8], into: &mut Vec<Message>, cap: usize) -> Result<(), Error> {
    match messages(nal.get(1..).unwrap_or_default(), into, cap, false) {
        Ok(false) => Ok(()),
        Ok(true) => Err(Error::LimitExceeded),
        Err(Error::Malformed) => Err(SEI),
        Err(e) => Err(e),
    }
}

/// [`sei`] of the escaped `payload` after a NAL unit header; `true` when a message was dropped.
fn messages(
    payload: &[u8],
    into: &mut Vec<Message>,
    cap: usize,
    hashes: bool,
) -> Result<bool, Error> {
    let left = cap.checked_sub(payload.len()).ok_or(Error::LimitExceeded)?;
    let mut rbsp = Vec::new();
    rbsp.try_reserve_exact(payload.len())
        .map_err(|_| Error::LimitExceeded)?;
    unescape(payload, &mut rbsp);
    if !well_formed(&rbsp) {
        return Err(Error::Malformed);
    }
    let start = meta_of(into);
    if hashes && dropped_hash(&rbsp, start) {
        return Err(SEI);
    }
    let (n, bytes) = kept(&rbsp, start).fold((0usize, 0usize), |(n, b), (_, p)| {
        (n.saturating_add(1), b.saturating_add(p.len()))
    });
    if n.saturating_mul(size_of::<Message>()).saturating_add(bytes) > left {
        return Err(Error::LimitExceeded);
    }
    into.try_reserve_exact(n)
        .map_err(|_| Error::LimitExceeded)?;
    for (ty, p) in kept(&rbsp, start) {
        let mut v = Vec::new();
        v.try_reserve_exact(p.len())
            .map_err(|_| Error::LimitExceeded)?;
        v.extend_from_slice(p);
        into.push(Message { ty, payload: v });
    }
    Ok(n < walk(&rbsp).count())
}

/// The scan of the source samples, in decode order.
pub(crate) struct Scan {
    /// The NAL unit length size: 1, 2 or 4.
    len: u8,
    first: First,
    /// Prefix SEI messages waiting for the next picture.
    pending: Vec<Message>,
    /// The last SPS NAL unit of each `sps_seq_parameter_set_id`, and whether a picture has used
    /// it, so it is checked once.
    sps: [Option<(Vec<u8>, bool)>; 16],
    /// The `pps_seq_parameter_set_id` of each `pps_pic_parameter_set_id`.
    pps: [Option<u8>; 64],
    /// The payloads of the source entry's `mdcv` and `clli`, when it has them.
    hdr: [Option<Vec<u8>>; 2],
    /// Refuse to drop a decoded picture hash (the reference path checks every one).
    hashes: bool,
    /// The entry's `pasp`, when the source is H.264 (`avc1`); `None` for HEVC.
    avc: Option<Pasp>,
}

impl Scan {
    /// The scan of the samples of the `avcC` payload `avcc` (ISO/IEC 14496-15 5.3.3.1) of an
    /// H.264 source whose entry has `pasp`. Every SPS NAL unit, in either list of the record or
    /// in a sample, is checked against `first` (see [`avc_sps`]); the record holds no SEI
    /// message. `cap`: the bytes it may use. A record that does not parse is `Malformed`.
    // ponytail: every SPS is checked, not only those a picture uses (the HEVC scan): stricter, so
    // a stream with an unused odd SPS is refused. Track the PPS and slice ids if that matters.
    pub(crate) fn avc(
        avcc: &[u8],
        first: First,
        hdr: [Option<Vec<u8>>; 2],
        pasp: Pasp,
        cap: usize,
    ) -> Result<Scan, Error> {
        let (Some(&b4), Some(mut rest)) = (avcc.get(4), avcc.get(5..)) else {
            return Err(Error::Malformed);
        };
        let len = (b4 & 3) + 1;
        if len == 3 {
            return Err(Error::Malformed);
        }
        let s = Scan {
            len,
            first,
            pending: Vec::new(),
            sps: Default::default(),
            pps: [None; 64],
            hdr,
            hashes: false,
            avc: Some(pasp),
        };
        // The SPS list, whose count is the low 5 bits, and the PPS list. h264-rs takes an SPS
        // from either.
        for mask in [0x1F, 0xFF] {
            let [count, tail @ ..] = rest else {
                return Err(Error::Malformed);
            };
            rest = tail;
            for _ in 0..(*count & mask) {
                let [l0, l1, tail @ ..] = rest else {
                    return Err(Error::Malformed);
                };
                let n = usize::from(u16::from_be_bytes([*l0, *l1]));
                let (nal, tail) = tail.split_at_checked(n).ok_or(Error::Malformed)?;
                rest = tail;
                if nal.first().is_some_and(|h| h & 0x1F == 7) {
                    avc_sps(nal, &s.first, pasp, cap.saturating_sub(s.held()))?;
                }
            }
        }
        Ok(s)
    }

    /// The scan of the samples of the `hvcC` payload `hvcc` (ISO/IEC 14496-15 8.3.3.1): its SPS
    /// and PPS NAL units are kept for the pictures that use them, and the messages of its prefix
    /// SEI NAL units wait for the first picture; a suffix SEI there has no picture and is left
    /// out. `cap`: the bytes it may use. With `hashes`, every decoded picture hash (payloadType
    /// 132 in a suffix SEI) is kept or refused, see [`Scan::sample`]; one that the per-picture cap
    /// would drop is `Unsupported(Sei)`. A record that does not parse, or a parameter set id that
    /// does not, is `Malformed`.
    pub(crate) fn new(
        hvcc: &[u8],
        first: First,
        hdr: [Option<Vec<u8>>; 2],
        hashes: bool,
        cap: usize,
    ) -> Result<Scan, Error> {
        let (Some(&b21), Some(&arrays), Some(mut rest)) =
            (hvcc.get(21), hvcc.get(22), hvcc.get(23..))
        else {
            return Err(Error::Malformed);
        };
        let len = (b21 & 3) + 1;
        if len == 3 {
            return Err(Error::Malformed);
        }
        let mut s = Scan {
            len,
            first,
            pending: Vec::new(),
            sps: Default::default(),
            pps: [None; 64],
            hdr,
            hashes,
            avc: None,
        };
        for _ in 0..arrays {
            let [_, n0, n1, tail @ ..] = rest else {
                return Err(Error::Malformed);
            };
            rest = tail;
            for _ in 0..u16::from_be_bytes([*n0, *n1]) {
                let [l0, l1, tail @ ..] = rest else {
                    return Err(Error::Malformed);
                };
                let n = usize::from(u16::from_be_bytes([*l0, *l1]));
                let (nal, tail) = tail.split_at_checked(n).ok_or(Error::Malformed)?;
                rest = tail;
                let [h0, h1, ..] = nal else {
                    return Err(Error::Malformed);
                };
                let room = cap.saturating_sub(s.held());
                match nal_type(*h0, *h1)? {
                    Some(kind @ (SPS_NUT | PPS_NUT)) => {
                        if nal.len() > room {
                            return Err(Error::LimitExceeded);
                        }
                        let mut v = Vec::new();
                        v.try_reserve_exact(nal.len())
                            .map_err(|_| Error::LimitExceeded)?;
                        v.extend_from_slice(nal);
                        s.param_set(kind, v)?;
                    }
                    Some(PREFIX_SEI) => s.prefix(nal, room)?,
                    _ => {}
                }
            }
        }
        Ok(s)
    }

    /// The bytes the scan holds between samples: the waiting messages, the SPS NAL units and the
    /// `mdcv` and `clli` payloads.
    pub(crate) fn held(&self) -> usize {
        let hdr_bytes = self.hdr.iter().flatten().map(Vec::capacity).sum::<usize>();
        self.sps.iter().flatten().fold(
            cost(&self.pending).saturating_add(hdr_bytes),
            |a, (v, _)| a.saturating_add(v.capacity()),
        )
    }

    /// The messages of the prefix SEI NAL unit `nal`, to wait for the next picture. With
    /// `hashes`, a payloadType 132 there is no hash (H.265 D.2.1 reserves it in a prefix SEI) and
    /// is not given to the caller, but it still takes its bytes of [`MAX_METADATA`], as in hevc-rs.
    fn prefix(&mut self, nal: &[u8], cap: usize) -> Result<(), Error> {
        sei(nal, &mut self.pending, cap, false)?;
        if self.hashes {
            for m in self.pending.iter_mut().filter(|m| m.ty == HASH) {
                m.ty = PREFIX_HASH;
            }
        }
        Ok(())
    }

    /// Keeps the SPS (`kind` 33) or PPS (34) NAL unit `nal` under its id; an id that does not
    /// parse is `Malformed`.
    fn param_set(&mut self, kind: u8, nal: Vec<u8>) -> Result<(), Error> {
        let rbsp = head(nal.get(2..).unwrap_or_default());
        if kind == SPS_NUT {
            let slot = sps_id(&rbsp)
                .and_then(|id| self.sps.get_mut(id))
                .ok_or(Error::Malformed)?;
            *slot = Some((nal, false));
        } else {
            let (pps, sps) = pps_ids(&rbsp).ok_or(Error::Malformed)?;
            let slot = self.pps.get_mut(pps).ok_or(Error::Malformed)?;
            *slot = Some(sps);
        }
        Ok(())
    }

    /// The SPS of the picture whose first slice segment header RBSP starts `rbsp`, checked
    /// against the first SPS the first time a picture uses it (as vidcopy-rs checks each
    /// picture's SPS); `cap`: the bytes the check may use. A PPS or SPS it names that has not
    /// been seen is `Malformed`.
    fn active(&mut self, rbsp: &[u8], kind: u8, cap: usize) -> Result<(), Error> {
        let (nal, checked) = slice_pps(rbsp, kind)
            .and_then(|p| self.pps.get(p).copied().flatten())
            .and_then(|id| self.sps.get_mut(usize::from(id)))
            .and_then(Option::as_mut)
            .ok_or(Error::Malformed)?;
        if !*checked {
            sps(nal, &self.first, cap)?;
            *checked = true;
        }
        Ok(())
    }

    /// The SEI messages of the picture of the sample at `e`, read from `r` one NAL unit at a
    /// time; `used` of the `cap` bytes are held outside the scan. The picture starts at the
    /// first VCL NAL unit with `first_slice_segment_in_pic_flag`, which takes the waiting prefix
    /// messages and is checked for its SPS; a prefix SEI before a later slice segment of it
    /// joins it, one after its last waits for the next picture. An end of sequence or bitstream
    /// NAL unit ends the picture, and a suffix SEI after it is left out. A sample without a
    /// picture has no messages, and the prefix messages still wait. The cancel flag is checked
    /// at every NAL unit. A length past the sample, or a NAL unit shorter than its header or
    /// with a bad one, is `Malformed`. With `hashes`, so is a decoded picture hash with no open
    /// picture, and a second picture in the sample is `Unsupported(Timing)`.
    ///
    /// In H.264 the picture starts at the first slice (NAL unit type 1 or 5) of the sample, a
    /// SEI after it waits for the next picture, as in h264-rs, and each SPS is checked where it
    /// is (see [`avc_sps`]). payloadType 132 is no hash there and is not given to the caller.
    pub(crate) fn sample<R: Read + Seek>(
        &mut self,
        r: &mut R,
        e: Extent,
        used: usize,
        cap: usize,
        cancel: &AtomicBool,
    ) -> Result<Vec<Message>, Error> {
        let end = e.end().ok_or(Error::Malformed)?;
        let mut pos = e.offset;
        let mut pic: Option<Vec<Message>> = None;
        // A picture is open: hevc-rs's current picture.
        let mut open = false;
        while pos < end {
            boxes::check(cancel)?;
            let mut n = 0u64;
            for _ in 0..self.len {
                let [b]: [u8; 1] = boxes::bytes(r, pos, end)?;
                n = (n << 8) | u64::from(b);
                pos = pos.saturating_add(1);
            }
            let start = pos;
            pos = pos
                .checked_add(n)
                .filter(|&x| x <= end)
                .ok_or(Error::Malformed)?;
            let held = used
                .saturating_add(self.held())
                .saturating_add(pic.as_ref().map_or(0, cost));
            let room = cap.saturating_sub(held);
            if let Some(pasp) = self.avc {
                let [h]: [u8; 1] = boxes::bytes(r, start, pos)?;
                if h & 0x80 != 0 {
                    return Err(Error::Malformed);
                }
                match h & 0x1F {
                    1 | 5 if pic.is_none() => pic = Some(std::mem::take(&mut self.pending)),
                    kind @ (6 | 7) => {
                        let mut nal = Vec::new();
                        let at = Extent {
                            offset: start,
                            length: n,
                        };
                        read_into(r, at, &mut nal, room)?;
                        let left = room.saturating_sub(nal.capacity());
                        if kind == 6 {
                            avc_sei(&nal, &mut self.pending, left)?;
                        } else {
                            avc_sps(&nal, &self.first, pasp, left)?;
                        }
                    }
                    _ => {}
                }
                continue;
            }
            let [h0, h1]: [u8; 2] = boxes::bytes(r, start, pos)?;
            let Some(kind) = nal_type(h0, h1)? else {
                continue;
            };
            match kind {
                0..=9 | 16..=21 => {
                    let mut nal = Vec::new();
                    let at = Extent {
                        offset: start.saturating_add(2),
                        length: n.saturating_sub(2).min(160),
                    };
                    read_into(r, at, &mut nal, room)?;
                    let first = nal.first().is_some_and(|b| b & 0x80 != 0);
                    if first {
                        if self.hashes && pic.is_some() {
                            return Err(TIMING);
                        }
                        self.active(&head(&nal), kind, room.saturating_sub(nal.capacity()))?;
                        match pic.as_mut() {
                            Some(p) => append(p, &mut self.pending)?,
                            None => pic = Some(std::mem::take(&mut self.pending)),
                        }
                        open = true;
                    } else if let (true, Some(p)) = (open, pic.as_mut()) {
                        append(p, &mut self.pending)?;
                    }
                }
                36 | 37 => open = false,
                SUFFIX_SEI if !open && !self.hashes => {}
                SPS_NUT | PPS_NUT | PREFIX_SEI | SUFFIX_SEI => {
                    let mut nal = Vec::new();
                    let at = Extent {
                        offset: start,
                        length: n,
                    };
                    read_into(r, at, &mut nal, room)?;
                    let left = room.saturating_sub(nal.capacity());
                    match (kind, pic.as_mut()) {
                        (SPS_NUT | PPS_NUT, _) => self.param_set(kind, nal)?,
                        (PREFIX_SEI, _) => self.prefix(&nal, left)?,
                        (_, Some(p)) if open => sei(&nal, p, left, self.hashes)?,
                        _ => {
                            let mut lost = Vec::new();
                            sei(&nal, &mut lost, left, true)?;
                            if lost.iter().any(|m| m.ty == HASH) {
                                return Err(Error::Malformed);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let mut pic = pic.unwrap_or_default();
        if self.avc.is_some() {
            pic.retain(|m| m.ty != HASH);
        } else if self.hashes {
            pic.retain(|m| m.ty != PREFIX_HASH);
        }
        Ok(pic)
    }
}

/// `[metadata_type] ++ head ++ data ++ [0x80]`: a metadata OBU payload as av1-rs writes it, its
/// `metadata_type` a one-byte LEB128 and its trailing bits one byte (AV1 5.8.1).
fn obu(metadata_type: u8, head: &[u8], data: &[u8]) -> Result<Vec<u8>, Error> {
    let n = data.len().saturating_add(head.len()).saturating_add(2);
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::LimitExceeded)?;
    v.push(metadata_type);
    v.extend_from_slice(head);
    v.extend_from_slice(data);
    v.push(0x80);
    Ok(v)
}

/// `v * n / d` rounded half up, `(2 * v * n + d) / (2 * d)`: below 2^50 for a `v` below 2^32
/// and an `n` up to 2^16.
fn round(v: u64, n: u64, d: u64) -> u64 {
    (2 * v * n + d) / (2 * d)
}

/// H.265 D.2.28 `mastering_display_colour_volume` to AV1 5.8.4 `metadata_hdr_mdcv`: the
/// primaries from the order green, blue, red to red, green, blue, each chromaticity
/// `v * 65536 / 50000`, the maximum luminance `v * 256 / 10000` and the minimum
/// `v * 16384 / 10000`, each rounded half up. A payload other than 24 bytes is `Malformed`; a
/// value AV1 cannot hold (a chromaticity of 50000 or more, a minimum luminance of 262,144 cd/m2
/// or more) is `Unsupported(Sei)`.
fn mdcv(p: &[u8]) -> Result<Vec<u8>, Error> {
    let p: &[u8; 24] = p.try_into().map_err(|_| Error::Malformed)?;
    let (chroma, lum) = p.split_at(16);
    let mut v = [0u64; 8];
    for (d, b) in v.iter_mut().zip(chroma.as_chunks::<2>().0) {
        *d = u64::from(u16::from_be_bytes(*b));
    }
    let mut l = [0u64; 2];
    for (d, b) in l.iter_mut().zip(lum.as_chunks::<4>().0) {
        *d = u64::from(u32::from_be_bytes(*b));
    }
    let [gx, gy, bx, by, rx, ry, wx, wy] = v;
    let [max, min] = l;
    let mut out = Vec::new();
    out.try_reserve_exact(24)
        .map_err(|_| Error::LimitExceeded)?;
    for c in [rx, ry, gx, gy, bx, by, wx, wy] {
        let c = u16::try_from(round(c, 65536, 50000)).map_err(|_| SEI)?;
        out.extend_from_slice(&c.to_be_bytes());
    }
    for (value, scale) in [(max, 256), (min, 16384)] {
        let x = u32::try_from(round(value, scale, 10000)).map_err(|_| SEI)?;
        out.extend_from_slice(&x.to_be_bytes());
    }
    Ok(out)
}

/// The persisting messages in effect (137, 144, 147 and 148) as metadata OBU payloads, and the
/// number of updates that changed one.
#[derive(Debug, Default)]
pub(crate) struct State {
    /// MDCV, CLL, 147, 148.
    slots: [Option<Vec<u8>>; 4],
    pub(crate) changes: u64,
}

impl State {
    /// Takes the messages of the next picture in presentation order, kept or dropped, and
    /// returns the metadata OBU payloads of its AV1 frame: MDCV (type 2), CLL (type 1), the 147
    /// and 148 in effect, then the picture's own 5 and 136, in bitstream order, an exact repeat
    /// (same type, same payload) on this picture once, at the place of the first; 147, 148, 5
    /// and 136 as the private type 6 with `[payloadType] ++ payload`. 0, 1, 3, 6, 129, 130 and
    /// 132 are dropped. Errors: an MDCV other than 24 bytes or a CLL other than 4 bytes
    /// `Malformed`; a T.35 message with the Dolby Vision prefix `Unsupported(DolbyVision)`; any
    /// other type, or an MDCV value AV1 cannot hold, `Unsupported(Sei)`.
    pub(crate) fn update(&mut self, msgs: &[Message]) -> Result<Vec<Vec<u8>>, Error> {
        let mut next: [Option<Vec<u8>>; 4] = Default::default();
        let mut own = Vec::new();
        for m in msgs {
            let p = m.payload.as_slice();
            let (slot, payload) = match m.ty {
                0 | 1 | 3 | 6 | 129 | 130 | 132 => continue,
                137 => (Some(0), obu(TYPE_MDCV, &[], &mdcv(p)?)?),
                144 if p.len() == 4 => (Some(1), obu(TYPE_CLL, &[], p)?),
                144 => return Err(Error::Malformed),
                147 => (Some(2), obu(TYPE_PRIVATE, &[147], p)?),
                148 => (Some(3), obu(TYPE_PRIVATE, &[148], p)?),
                5 => (None, obu(TYPE_PRIVATE, &[5], p)?),
                136 => (None, obu(TYPE_PRIVATE, &[136], p)?),
                4 if p.starts_with(&DOLBY_T35) => {
                    return Err(Error::Unsupported(Feature::DolbyVision));
                }
                _ => return Err(SEI),
            };
            match slot.and_then(|i| next.get_mut(i)) {
                Some(s) => *s = Some(payload),
                // An exact repeat of a 5 or 136 on this picture is carried once.
                None if own.contains(&payload) => {}
                None => {
                    own.try_reserve(1).map_err(|_| Error::LimitExceeded)?;
                    own.push(payload);
                }
            }
        }
        let mut changed = false;
        for (slot, new) in self.slots.iter_mut().zip(next) {
            if let Some(v) = new {
                changed |= slot.as_ref() != Some(&v);
                *slot = Some(v);
            }
        }
        if changed {
            self.changes = self.changes.saturating_add(1);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(own.len().saturating_add(4))
            .map_err(|_| Error::LimitExceeded)?;
        for s in self.slots.iter().flatten() {
            out.push(obu_copy(s)?);
        }
        out.extend(own);
        Ok(out)
    }

    /// The bytes the slots hold.
    fn bytes(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .fold(0, |a, s| a.saturating_add(s.len()))
    }
}

/// A copy of `s`.
fn obu_copy(s: &[u8]) -> Result<Vec<u8>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(s.len())
        .map_err(|_| Error::LimitExceeded)?;
    v.extend_from_slice(s);
    Ok(v)
}

/// The expected metadata of a kept frame: its metadata OBU payloads, and [`State::changes`]
/// after it. For a Dolby Vision 8.4 source the last payload is the expected T.35 OBU, and `dv`
/// the expected RPU ([`Carry::decide`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Expected {
    pub(crate) obus: Vec<Vec<u8>>,
    pub(crate) changes: u64,
    pub(crate) dv: Option<Rpu>,
}

/// Appends the expected T.35 OBU and RPU `want` of a kept frame to its `e`.
fn attach(e: &mut Option<Expected>, want: Option<(Rpu, Vec<u8>)>) -> Result<(), Error> {
    if let (Some(e), Some((rpu, obu))) = (e.as_mut(), want) {
        e.obus.try_reserve(1).map_err(|_| Error::LimitExceeded)?;
        e.obus.push(obu);
        e.dv = Some(rpu);
    }
    Ok(())
}

impl Expected {
    pub(crate) fn bytes(&self) -> usize {
        self.obus.iter().fold(0, |a, o| {
            a.saturating_add(size_of::<Vec<u8>>())
                .saturating_add(o.len())
        })
    }
}

/// The source's kept frames in presentation order with their expected metadata, streamed: the
/// second source walk of `timing::check` (the reorder heap and the keep rule), each sample's
/// SEI messages read in decode order and held until its frame leaves the heap, where they
/// update the persisting state (every frame, dropped ones too).
pub(crate) struct Frames<'a, I, R> {
    samples: I,
    r: R,
    cancel: &'a AtomicBool,
    order: Order,
    keep: Keep,
    scan: Scan,
    state: State,
    /// The messages of the samples in the heap, by decode index.
    held: VecDeque<(u64, Vec<Message>)>,
    /// The last frame out of the heap; the next one decides it.
    waiting: Option<Expected>,
    index: u64,
    done: bool,
    /// The bytes the messages, the state and the waiting frame may hold.
    cap: usize,
    /// Kept frames given.
    count: u64,
    /// The RPUs of a Dolby Vision 8.4 source.
    dv: Option<Carry>,
}

impl<'a, I: Iterator<Item = Result<Sample, isobmff::Error>>, R: Read + Seek> Frames<'a, I, R> {
    /// The stream of the source `samples`, whose bytes are read from `r`. `order` is restarted;
    /// the [`HELD`] entries of the held messages are charged by the caller.
    pub(crate) fn new(
        samples: I,
        r: R,
        cancel: &'a AtomicBool,
        mut order: Order,
        keep: Keep,
        scan: Scan,
        cap: usize,
    ) -> Result<Self, Error> {
        order.restart();
        let mut held = VecDeque::new();
        held.try_reserve_exact(HELD)
            .map_err(|_| Error::LimitExceeded)?;
        Ok(Frames {
            samples,
            r,
            cancel,
            order,
            keep,
            scan,
            state: State::default(),
            held,
            waiting: None,
            index: 0,
            done: false,
            cap,
            count: 0,
            dv: None,
        })
    }

    /// The stream with the RPUs of a Dolby Vision 8.4 source, `dv`: each sample's RPU is read
    /// with its SEI messages, and each kept frame's [`Expected`] gets the expected T.35 OBU and
    /// RPU of [`Carry::decide`]. Their memory is charged by the caller.
    pub(crate) fn with(self, dv: Option<Carry>) -> Self {
        Frames { dv, ..self }
    }

    /// The bytes held outside the scan.
    fn others(&self) -> usize {
        let held = self
            .held
            .iter()
            .fold(0usize, |a, (_, m)| a.saturating_add(cost(m)));
        held.saturating_add(self.state.bytes())
            .saturating_add(self.waiting.as_ref().map_or(0, Expected::bytes))
    }

    /// The held bytes and `extra` more must fit the cap.
    fn fits(&self, extra: usize) -> Result<(), Error> {
        let used = self
            .others()
            .saturating_add(self.scan.held())
            .saturating_add(extra);
        if used > self.cap {
            return Err(Error::LimitExceeded);
        }
        Ok(())
    }

    /// The next kept frame; `None` past the last.
    pub(crate) fn next(&mut self) -> Result<Option<Expected>, Error> {
        while !self.done {
            let out = match self.samples.next() {
                Some(s) => {
                    let s = s.map_err(boxes::iso_err)?;
                    let used = self.others();
                    let msgs =
                        self.scan
                            .sample(&mut self.r, s.range, used, self.cap, self.cancel)?;
                    if let Some(d) = self.dv.as_mut() {
                        d.read(&mut self.r, s.range, self.index, self.cancel)?;
                    }
                    self.held.try_reserve(1).map_err(|_| Error::LimitExceeded)?;
                    self.held.push_back((self.index, msgs));
                    self.index = self.index.saturating_add(1);
                    self.fits(0)?;
                    // An i64 plus an i32 in i128: no overflow.
                    self.order
                        .push_indexed(i128::from(s.dts) + i128::from(s.cto))?
                }
                None => match self.order.pop_indexed() {
                    Some(x) => Some(x),
                    None => {
                        self.done = true;
                        let mut last = self.waiting.take();
                        let decided = self.keep.finish();
                        if let (Some(d), Some((_, kept))) = (self.dv.as_mut(), decided) {
                            attach(&mut last, d.decide(kept, self.cancel)?)?;
                        }
                        return Ok(match decided {
                            Some((_, true)) => {
                                self.count = self.count.saturating_add(1);
                                last
                            }
                            _ => None,
                        });
                    }
                },
            };
            let Some((p, i)) = out else {
                continue;
            };
            let msgs = self
                .held
                .iter()
                .position(|(j, _)| *j == i)
                .and_then(|k| self.held.remove(k))
                .map(|(_, m)| m)
                .unwrap_or_default();
            let obus = self.state.update(&msgs)?;
            hdr_boxes(&msgs, &self.scan.hdr)?;
            let exp = Expected {
                obus,
                changes: self.state.changes,
                dv: None,
            };
            let decided = self.keep.push(p);
            let mut prev = self.waiting.replace(exp);
            if let Some(d) = self.dv.as_mut() {
                if let Some((_, kept)) = decided {
                    attach(&mut prev, d.decide(kept, self.cancel)?)?;
                }
                d.next(i)?;
            }
            self.fits(cost(&msgs).saturating_add(prev.as_ref().map_or(0, Expected::bytes)))?;
            if let Some((_, true)) = decided {
                self.count = self.count.saturating_add(1);
                return Ok(prev);
            }
        }
        Ok(None)
    }

    /// Reads the rest of the source; the number of kept frames.
    pub(crate) fn finish(mut self) -> Result<u64, Error> {
        while self.next()?.is_some() {}
        Ok(self.count)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::boxes::tests::Bits as Writer;

    fn msg(ty: u32, payload: &[u8]) -> Message {
        Message {
            ty,
            payload: payload.to_vec(),
        }
    }

    /// Eight 16-bit chromaticities (G, B, R, white point), then the maximum and minimum
    /// luminance, big-endian.
    pub(crate) fn mdcv_bytes(c: [u16; 8], max: u32, min: u32) -> Vec<u8> {
        let mut p: Vec<u8> = c.iter().flat_map(|v| v.to_be_bytes()).collect();
        p.extend(max.to_be_bytes());
        p.extend(min.to_be_bytes());
        p
    }

    /// x265 `master-display` `G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)
    /// L(10000000,50)`: BT.2020 primaries, D65, 1000 and 0.005 cd/m2.
    pub(crate) fn bt2020() -> Vec<u8> {
        mdcv_bytes(
            [8500, 39850, 6550, 2300, 35400, 14600, 15635, 16450],
            10_000_000,
            50,
        )
    }

    /// The AV1 `metadata_hdr_mdcv` of [`bt2020`]: R (46399, 19137), G (11141, 52232),
    /// B (8585, 3015), WP (20493, 21561), max 256,000, min 82 (vidcopy-rs `docs/pipeline.md`).
    pub(crate) fn bt2020_av1() -> Vec<u8> {
        mdcv_bytes(
            [46399, 19137, 11141, 52232, 8585, 3015, 20493, 21561],
            256_000,
            82,
        )
    }

    /// Every field before `frame_mbs_only_flag` is read past: High profile with a scaling matrix
    /// (a whole list, one that a scale of 0 ends, absent ones and an 8x8 one) and POC type 1.
    #[test]
    fn frame_mbs_only_flag() {
        let sps = |profile: u64, flag: u64| {
            let mut b = Writer::default();
            b.put(24, profile << 16);
            b.ue(0); // seq_parameter_set_id
            b.ue(1); // chroma_format_idc
            b.ue(0); // bit_depth_luma_minus8
            b.ue(0); // bit_depth_chroma_minus8
            b.put(2, 0b01); // no transform bypass, a scaling matrix
            b.put(1, 1); // list 0: 16 deltas of 0
            for _ in 0..16 {
                b.ue(0);
            }
            b.put(1, 1); // list 1: a delta of -8, a scale of 0
            b.ue(16);
            b.put(5, 0); // lists 2 to 6 absent
            b.put(1, 1); // list 7: 64 deltas of 0
            for _ in 0..64 {
                b.ue(0);
            }
            b.ue(0); // log2_max_frame_num_minus4
            b.ue(1); // pic_order_cnt_type
            b.put(1, 0); // delta_pic_order_always_zero_flag
            b.ue(1); // offset_for_non_ref_pic
            b.ue(2); // offset_for_top_to_bottom_field
            b.ue(2); // num_ref_frames_in_pic_order_cnt_cycle
            b.ue(3);
            b.ue(4);
            b.ue(1); // max_num_ref_frames
            b.put(1, 0); // gaps_in_frame_num_value_allowed_flag
            b.ue(3); // pic_width_in_mbs_minus1
            b.ue(1); // pic_height_in_map_units_minus1
            b.put(1, flag); // frame_mbs_only_flag
            b.trailing()
        };
        assert_eq!(frame_mbs_only(&sps(100, 1)), Some(true));
        assert_eq!(frame_mbs_only(&sps(100, 0)), Some(false));
        // A profile whose fields are not known, and a short SPS.
        assert_eq!(frame_mbs_only(&sps(110, 1)), None);
        assert_eq!(frame_mbs_only(&sps(100, 1)[..4]), None);
        assert_eq!(frame_mbs_only(&[]), None);
    }

    #[test]
    fn mdcv_vectors() {
        assert_eq!(mdcv(&bt2020()), Ok(bt2020_av1()));
        // Display P3: G(13250,34500) B(7500,3000) R(34000,16000), the same white point and
        // luminance, gives R (44564, 20972), G (17367, 45220), B (9830, 3932).
        let p3 = mdcv_bytes(
            [13250, 34500, 7500, 3000, 34000, 16000, 15635, 16450],
            10_000_000,
            50,
        );
        let want = mdcv_bytes(
            [44564, 20972, 17367, 45220, 9830, 3932, 20493, 21561],
            256_000,
            82,
        );
        assert_eq!(mdcv(&p3), Ok(want));
        // A chromaticity of 50000 and a minimum luminance of 262,144 cd/m2 do not fit AV1.
        let mut x = bt2020();
        x[0..2].copy_from_slice(&50000u16.to_be_bytes());
        assert_eq!(mdcv(&x), Err(SEI));
        assert!(mdcv(&mdcv_bytes([49999; 8], 0, 0)).is_ok());
        let low = mdcv_bytes([1; 8], 0, 2_621_440_000);
        assert_eq!(mdcv(&low), Err(SEI));
        // 23 and 25 bytes.
        assert_eq!(mdcv(&bt2020()[..23]), Err(Error::Malformed));
        assert_eq!(mdcv(&[bt2020(), vec![0]].concat()), Err(Error::Malformed));
    }

    #[test]
    fn state_mapping() {
        let mut s = State::default();
        let cll = [0x03, 0xE8, 0x01, 0x90];
        let got = s
            .update(&[
                msg(5, b"udu"),
                msg(144, &cll),
                msg(132, &[0; 17]),
                msg(148, &[9; 8]),
                msg(137, &bt2020()),
                msg(136, &[1, 2]),
                msg(1, &[7]),
            ])
            .unwrap();
        let want = vec![
            [&[2][..], &bt2020_av1(), &[0x80]].concat(),
            [&[1][..], &cll, &[0x80]].concat(),
            [&[6, 148][..], &[9; 8], &[0x80]].concat(),
            [&[6, 5][..], b"udu", &[0x80]].concat(),
            [&[6, 136][..], &[1, 2], &[0x80]].concat(),
        ];
        assert_eq!(got, want);
        assert_eq!(s.changes, 1);
        // The persisting ones stay; the same values again are no change; 5 and 136 do not.
        let got = s.update(&[msg(144, &cll)]).unwrap();
        assert_eq!(got, want[..3].to_vec());
        assert_eq!(s.changes, 1);
        let got = s.update(&[msg(147, &[18])]).unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(got[2], vec![6, 147, 18, 0x80]);
        assert_eq!(s.changes, 2);
        // An exact repeat of a 5 or 136 on one picture is one OBU; the same bytes under the
        // other type, a payload one byte apart and a repeat on a later picture are not merged.
        let (a, b) = (msg(5, b"x265 build"), msg(5, b"x265 builD"));
        let got = s
            .update(&[a.clone(), msg(136, b"x265 build"), a.clone(), b, a.clone()])
            .unwrap();
        let mine = [
            [&[6, 5][..], b"x265 build", &[0x80]].concat(),
            [&[6, 136][..], b"x265 build", &[0x80]].concat(),
            [&[6, 5][..], b"x265 builD", &[0x80]].concat(),
        ];
        assert_eq!(got[4..], mine[..]);
        let got = s.update(&[a.clone(), a]).unwrap();
        assert_eq!(got[4..], mine[..1]);
        // Errors.
        let err = |m: Message| State::default().update(&[m]);
        assert_eq!(err(msg(144, &[1, 2, 3])), Err(Error::Malformed));
        assert_eq!(err(msg(144, &[1, 2, 3, 4, 5])), Err(Error::Malformed));
        assert_eq!(err(msg(137, &bt2020()[..23])), Err(Error::Malformed));
        let mut long = bt2020();
        long.push(0);
        assert_eq!(err(msg(137, &long)), Err(Error::Malformed));
        let dolby = Err(Error::Unsupported(Feature::DolbyVision));
        assert_eq!(err(msg(4, &[0xB5, 0x00, 0x3B, 0, 1])), dolby);
        // Another T.35 message (HDR10+), frame packing (45) and an extended type (256).
        for ty in [4, 45, 256] {
            assert_eq!(err(msg(ty, &[0xB5, 0x00, 0x3C])), Err(SEI), "{ty}");
        }
    }

    #[test]
    fn walk_and_emulation_prevention() {
        // 137 (3 bytes), 256 (extended type, empty), 132, the trailing bits.
        let v = [137, 3, 1, 2, 3, 0xFF, 0x01, 0, 132, 2, 1, 9, 0x80];
        let all: Vec<(u32, &[u8])> = walk(&v).collect();
        let want: [(u32, &[u8]); 3] = [(137, &[1, 2, 3][..]), (256, &[][..]), (132, &[1, 9][..])];
        assert_eq!(all, want);
        // A truncated message ends the walk; the ones before it stay.
        let v = [144, 1, 7, 137, 5, 1];
        assert_eq!(walk(&v).collect::<Vec<_>>(), [(144, &[7][..])]);
        // A payload of 0, 0, 1, 0, 0, 2, 0, 0 is sent as 0, 0, 3, 1, 0, 0, 3, 2, 0, 0.
        let nal = [0x4E, 0x01, 5, 8, 0, 0, 3, 1, 0, 0, 3, 2, 0, 0, 0x80];
        let mut out = Vec::new();
        sei(&nal, &mut out, 1 << 10, false).unwrap();
        assert_eq!(out, [msg(5, &[0, 0, 1, 0, 0, 2, 0, 0])]);
        assert_eq!(sei(&nal, &mut out, 4, false), Err(Error::LimitExceeded));
        // An extended type 256 becomes Sei.
        let mut out = Vec::new();
        sei(
            &[0x4E, 0x01, 0xFF, 0x01, 1, 9, 0x80],
            &mut out,
            1 << 10,
            false,
        )
        .unwrap();
        assert_eq!(out, [msg(256, &[9])]);
        assert_eq!(State::default().update(&out), Err(SEI));
    }

    #[test]
    fn malformed_sei() {
        let good: &[u8] = &[144, 1, 7, 0x80];
        assert!(well_formed(good));
        let bad: [&[u8]; 8] = [
            // Empty, or only the trailing byte: no message.
            &[],
            &[0x80],
            // The last byte is not 0x80, or a zero byte follows it.
            &[144, 1, 7, 0x81],
            &[144, 1, 7, 0x80, 0],
            // A payload that runs into the trailing byte, or a size past the end.
            &[144, 2, 7, 0x80],
            &[144, 0xFF, 7, 0x80],
            // A stray byte before the trailing byte.
            &[144, 1, 7, 9, 0x80],
            // A truncated second message: the first one does not save it.
            &[144, 1, 7, 137, 5, 1, 0x80],
        ];
        for b in bad {
            assert!(!well_formed(b), "{b:?}");
            let nal = [&[0x4E, 0x01][..], b].concat();
            let mut out = Vec::new();
            assert_eq!(
                sei(&nal, &mut out, 1 << 10, false),
                Err(Error::Malformed),
                "{b:?}"
            );
            assert!(out.is_empty());
        }
    }

    #[test]
    fn message_memory_and_max_metadata() {
        // 64 empty messages (type 1, size 0) take 64 message slots: past 200 bytes.
        let nal = [vec![0x4E, 0x01], [1u8, 0].repeat(64), vec![0x80]].concat();
        assert_eq!(
            sei(&nal, &mut Vec::new(), 200, false),
            Err(Error::LimitExceeded)
        );
        let mut out = Vec::new();
        sei(&nal, &mut out, 1 << 12, false).unwrap();
        assert_eq!(out.len(), 64);
        // Two messages of 600 KiB: the second passes 1 MiB and is dropped, as by hevc-rs.
        let len = 600 << 10;
        let mut one = vec![5u8; len / 255 + 1];
        one[..len / 255].fill(0xFF);
        *one.last_mut().unwrap() = (len % 255) as u8;
        one.extend(vec![0x11; len]);
        let nal = [vec![0x4E, 0x01, 5], one.clone(), vec![5], one, vec![0x80]].concat();
        let mut out = Vec::new();
        sei(&nal, &mut out, 8 << 20, false).unwrap();
        assert_eq!(out.len(), 1);
        let mut pending = out.clone();
        append(&mut out, &mut pending).unwrap();
        assert_eq!((out.len(), pending.len()), (1, 0));
    }

    #[test]
    fn a_dropped_hash_is_refused() {
        // A picture whose messages already take the 1 MiB: the next message is dropped, as by
        // hevc-rs, unless it is a hash and the scan keeps hashes.
        let big = vec![0u8; MAX_METADATA];
        let full = vec![msg(5, &big)];
        let hash = [0x50, 0x01, 132, 1, 0, 0x80];
        let other = [0x50, 0x01, 5, 1, 0, 0x80];
        let mut out = full.clone();
        sei(&hash, &mut out, 8 << 20, false).unwrap();
        sei(&other, &mut out, 8 << 20, true).unwrap();
        assert_eq!(out, full);
        assert_eq!(sei(&hash, &mut out, 8 << 20, true), Err(SEI));
    }

    /// The messages of one sample of `nals` (4-byte lengths), PPS 0 and SPS 0 known.
    fn scan(hashes: bool, nals: &[&[u8]]) -> Result<Vec<Message>, Error> {
        let mut s = Scan {
            len: 4,
            first: First {
                depth: 8,
                size: (64, 64),
                colour: (1, 1, 1, false, 0),
            },
            pending: Vec::new(),
            sps: Default::default(),
            pps: [None; 64],
            hdr: [None, None],
            hashes,
            avc: None,
        };
        s.sps[0] = Some((Vec::new(), true));
        s.pps[0] = Some(0);
        let mut data = Vec::new();
        for n in nals {
            data.extend((n.len() as u32).to_be_bytes());
            data.extend_from_slice(n);
        }
        let at = Extent {
            offset: 0,
            length: data.len() as u64,
        };
        let go = AtomicBool::new(false);
        s.sample(&mut std::io::Cursor::new(data), at, 0, 8 << 20, &go)
    }

    #[test]
    fn hashes_belong_to_one_picture() {
        // The first slice segment of an IDR picture with PPS 0, and an end of sequence.
        let idr: &[u8] = &[0x26, 0x01, 0xA0, 0x80];
        let eos: &[u8] = &[0x48, 0x01];
        let suffix: &[u8] = &[0x50, 0x01, 132, 1, 7, 0x80];
        let prefix: &[u8] = &[0x4E, 0x01, 132, 1, 9, 0x80];
        let other: &[u8] = &[0x50, 0x01, 5, 1, 7, 0x80];
        let one = Ok(vec![msg(HASH, &[7])]);
        assert_eq!(scan(true, &[idr, suffix]), one);
        // Type 132 is reserved in a prefix SEI, so it is no hash.
        assert_eq!(scan(true, &[prefix, idr, suffix]), one);
        // A hash with no open picture is refused, another message there is not.
        assert_eq!(scan(true, &[suffix, idr]), Err(Error::Malformed));
        assert_eq!(scan(true, &[idr, eos, suffix]), Err(Error::Malformed));
        assert_eq!(scan(true, &[idr, eos, other]), Ok(Vec::new()));
        // Two pictures in one sample.
        assert_eq!(scan(true, &[idr, suffix, idr, suffix]), Err(TIMING));
        // Without `hashes` the scan keeps what hevc-rs keeps.
        assert_eq!(scan(false, &[idr, eos, suffix]), Ok(Vec::new()));
        let both = Ok(vec![msg(HASH, &[7]), msg(HASH, &[7])]);
        assert_eq!(scan(false, &[idr, suffix, idr, suffix]), both);
    }

    #[test]
    fn a_prefix_hash_takes_its_bytes() {
        // A type 132 in a prefix SEI is no hash and is not given, but hevc-rs keeps it: with its
        // bytes the picture holds MAX_METADATA, so the one-byte suffix hash is dropped by hevc-rs
        // and refused here.
        let idr: &[u8] = &[0x26, 0x01, 0xA0, 0x80];
        let suffix: &[u8] = &[0x50, 0x01, 132, 1, 7, 0x80];
        let len = MAX_METADATA - meta(&[]);
        let mut size = vec![0xFF; len / 255];
        size.push((len % 255) as u8);
        let prefix = [vec![0x4E, 0x01, 132], size, vec![1; len], vec![0x80]].concat();
        assert_eq!(scan(true, &[&prefix, idr, suffix]), Err(SEI));
        assert_eq!(scan(true, &[&prefix, idr]), Ok(Vec::new()));
    }

    #[test]
    fn parameter_set_ids() {
        use crate::boxes::build::{SPS, hvcc_sps};
        let h = hvcc_sps(&SPS);
        assert_eq!(sps_id(&head(&h[8 + 28 + 2..])), Some(0));
        // ue(v) 1 is 010 and 2 is 011.
        assert_eq!(pps_ids(&[0b0100_1100]), Some((1, 2)));
        // An IDR slice: first_slice_segment_in_pic_flag, no_output_of_prior_pics_flag, then the
        // PPS id; a TRAIL slice has no no_output_of_prior_pics_flag.
        assert_eq!(slice_pps(&[0b1001_1000], 19), Some(2));
        assert_eq!(slice_pps(&[0b1011_0000], 1), Some(2));
        assert_eq!(slice_pps(&[0x80], 19), None);
    }

    #[test]
    fn nal_headers() {
        assert_eq!(nal_type(0x4E, 0x01), Ok(Some(PREFIX_SEI)));
        assert_eq!(nal_type(0x50, 0x01), Ok(Some(SUFFIX_SEI)));
        // nuh_layer_id 1.
        assert_eq!(nal_type(0x4E, 0x09), Ok(None));
        assert_eq!(nal_type(0xCE, 0x01), Err(Error::Malformed));
        assert_eq!(nal_type(0x4E, 0x00), Err(Error::Malformed));
    }
}
