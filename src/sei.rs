//! The source's SEI messages as the AV1 metadata OBUs of a copy, and the in-band SPS rule, for
//! [`av1::check`](crate::av1::check) (`docs/av1.md`, Metadata). The crate's own scan reads the
//! NAL units of each source sample (H.265 7.3.1, 7.3.2.4, 7.3.5) and groups the SEI messages by
//! picture as hevc-rs's decoder does: a prefix SEI waits for the next picture, the prefix SEI
//! arrays of the `hvcC` for the first picture in decode order, and a suffix SEI belongs to the
//! picture of its sample. The mapping follows H.265 D.2 and AV1 5.8 and 6.7.

use std::collections::VecDeque;
use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::{Extent, Sample};

use crate::av1::{hevc_err, read_into};
use crate::rate::{Keep, Order};
use crate::{Error, Feature, boxes};

const SEI: Error = Error::Unsupported(Feature::Sei);
const CHROMA: Error = Error::Unsupported(Feature::ChromaOrDepth);
const COLOUR: Error = Error::Unsupported(Feature::Colour);
const SIZE: Error = Error::Unsupported(Feature::Size);

/// The ITU-T T.35 country code (United States) and provider code of a Dolby Vision RPU.
const DOLBY_T35: [u8; 3] = [0xB5, 0x00, 0x3B];

/// AV1 `metadata_type` (AV1 6.7.1): HDR CLL, HDR MDCV, and 6, the first unregistered private
/// type.
const TYPE_CLL: u8 = 1;
const TYPE_MDCV: u8 = 2;
const TYPE_PRIVATE: u8 = 6;

/// NAL unit types (H.265 Table 7-1).
const SPS_NUT: u8 = 33;
const PREFIX_SEI: u8 = 39;
const SUFFIX_SEI: u8 = 40;

/// The samples whose SEI messages wait in [`Frames`] for the reorder: the 17 of [`Order`].
pub(crate) const HELD: usize = 17;

/// One SEI message: `payloadType` and its `sei_payload` bytes, emulation prevention removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Message {
    pub(crate) ty: u32,
    pub(crate) payload: Vec<u8>,
}

/// The bytes a list of messages holds.
fn cost(list: &[Message]) -> usize {
    list.iter().fold(0, |a, m| {
        a.saturating_add(size_of::<Message>())
            .saturating_add(m.payload.len())
    })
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

/// The `sei_message()`s of an SEI RBSP (H.265 7.3.5), as hevc-rs walks them: up to the byte that
/// holds `rbsp_stop_one_bit` (the last byte other than 0); a message that does not fit ends the
/// walk, and the messages before it stay.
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

/// The messages of the SEI NAL unit `nal`, appended to `into`; its payload copy may take `cap`
/// bytes.
fn sei(nal: &[u8], into: &mut Vec<Message>, cap: usize) -> Result<(), Error> {
    let payload = nal.get(2..).unwrap_or_default();
    if payload.len() > cap {
        return Err(Error::LimitExceeded);
    }
    let mut rbsp = Vec::new();
    rbsp.try_reserve_exact(payload.len())
        .map_err(|_| Error::LimitExceeded)?;
    unescape(payload, &mut rbsp);
    for (ty, p) in walk(&rbsp) {
        let mut v = Vec::new();
        v.try_reserve_exact(p.len())
            .map_err(|_| Error::LimitExceeded)?;
        v.extend_from_slice(p);
        into.try_reserve(1).map_err(|_| Error::LimitExceeded)?;
        into.push(Message { ty, payload: v });
    }
    Ok(())
}

/// The scan of the source samples, in decode order.
pub(crate) struct Scan {
    /// The NAL unit length size: 1, 2 or 4.
    len: u8,
    first: First,
    /// Prefix SEI messages waiting for the next picture.
    pending: Vec<Message>,
}

impl Scan {
    /// The scan of the samples of the `hvcC` payload `hvcc` (ISO/IEC 14496-15 8.3.3.1): every SPS
    /// NAL unit of its arrays is checked against `first`, and the messages of its prefix SEI
    /// NAL units wait for the first picture; a suffix SEI there has no picture and is left out.
    /// `cap`: the bytes it may use. A record that does not parse is `Malformed`.
    pub(crate) fn new(hvcc: &[u8], first: First, cap: usize) -> Result<Scan, Error> {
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
                let room = cap.saturating_sub(cost(&s.pending));
                match nal_type(*h0, *h1)? {
                    Some(SPS_NUT) => sps(nal, &s.first, room)?,
                    Some(PREFIX_SEI) => sei(nal, &mut s.pending, room)?,
                    _ => {}
                }
            }
        }
        Ok(s)
    }

    /// The SEI messages of the picture of the sample at `e`, read from `r` one NAL unit at a
    /// time; `used` of the `cap` bytes are held elsewhere. The picture starts at the first VCL
    /// NAL unit with `first_slice_segment_in_pic_flag`, which takes the waiting prefix messages;
    /// a prefix SEI before a later slice segment of it joins it, one after its last waits for
    /// the next picture. A sample without a picture has no messages, and the prefix messages
    /// still wait. An SPS is checked against the first. The cancel flag is checked at every NAL
    /// unit. A length past the sample, or a NAL unit shorter than its header or with a bad one,
    /// is `Malformed`.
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
            let [h0, h1]: [u8; 2] = boxes::bytes(r, start, pos)?;
            let Some(kind) = nal_type(h0, h1)? else {
                continue;
            };
            let held = used
                .saturating_add(cost(&self.pending))
                .saturating_add(pic.as_deref().map_or(0, cost));
            let half = cap.saturating_sub(held) / 2;
            match kind {
                0..=31 => {
                    let first = n > 2 && {
                        let [b]: [u8; 1] = boxes::bytes(r, start.saturating_add(2), pos)?;
                        b & 0x80 != 0
                    };
                    if first || pic.is_some() {
                        let p = pic.get_or_insert_with(Vec::new);
                        p.try_reserve(self.pending.len())
                            .map_err(|_| Error::LimitExceeded)?;
                        p.append(&mut self.pending);
                    }
                }
                SUFFIX_SEI if pic.is_none() => {}
                SPS_NUT | PREFIX_SEI | SUFFIX_SEI => {
                    let mut nal = Vec::new();
                    let at = Extent {
                        offset: start,
                        length: n,
                    };
                    read_into(r, at, &mut nal, half)?;
                    match (kind, pic.as_mut()) {
                        (SPS_NUT, _) => sps(&nal, &self.first, half)?,
                        (PREFIX_SEI, _) => sei(&nal, &mut self.pending, half)?,
                        (_, Some(p)) => sei(&nal, p, half)?,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Ok(pic.unwrap_or_default())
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
    /// and 148 in effect, then the picture's own 5 and 136, in bitstream order; 147, 148, 5 and
    /// 136 as the private type 6 with `[payloadType] ++ payload`. 0, 1, 3, 6, 129, 130 and 132
    /// are dropped. Errors: an MDCV other than 24 bytes or a CLL other than 4 bytes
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
/// after it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Expected {
    pub(crate) obus: Vec<Vec<u8>>,
    pub(crate) changes: u64,
}

impl Expected {
    fn bytes(&self) -> usize {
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
        })
    }

    fn used(&self) -> usize {
        let held = self
            .held
            .iter()
            .fold(0usize, |a, (_, m)| a.saturating_add(cost(m)));
        held.saturating_add(cost(&self.scan.pending))
            .saturating_add(self.state.bytes())
            .saturating_add(self.waiting.as_ref().map_or(0, Expected::bytes))
    }

    fn fits(&self) -> Result<(), Error> {
        if self.used() > self.cap {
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
                    let used = self.used();
                    let msgs =
                        self.scan
                            .sample(&mut self.r, s.range, used, self.cap, self.cancel)?;
                    self.held.try_reserve(1).map_err(|_| Error::LimitExceeded)?;
                    self.held.push_back((self.index, msgs));
                    self.index = self.index.saturating_add(1);
                    self.fits()?;
                    // A u64 plus an i32 in i128: no overflow.
                    self.order
                        .push_indexed(i128::from(s.dts) + i128::from(s.cto))?
                }
                None => match self.order.pop_indexed() {
                    Some(x) => Some(x),
                    None => {
                        self.done = true;
                        let last = self.waiting.take();
                        return Ok(match self.keep.finish() {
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
            let exp = Expected {
                obus,
                changes: self.state.changes,
            };
            let decided = self.keep.push(p);
            let prev = self.waiting.replace(exp);
            self.fits()?;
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
        // A payload of 0, 0, 1, 0, 0, 2, 0, 0 is sent as 0, 0, 3, 1, 0, 0, 3, 2, 0, 0, 3, 0.
        let nal = [0x4E, 0x01, 5, 8, 0, 0, 3, 1, 0, 0, 3, 2, 0, 0, 3, 0, 0x80];
        let mut out = Vec::new();
        sei(&nal, &mut out, 1 << 10).unwrap();
        assert_eq!(out, [msg(5, &[0, 0, 1, 0, 0, 2, 0, 0])]);
        assert_eq!(sei(&nal, &mut out, 4), Err(Error::LimitExceeded));
        // An extended type 256 becomes Sei.
        let mut out = Vec::new();
        sei(&[0x4E, 0x01, 0xFF, 0x01, 1, 9, 0x80], &mut out, 1 << 10).unwrap();
        assert_eq!(out, [msg(256, &[9])]);
        assert_eq!(State::default().update(&out), Err(SEI));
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
