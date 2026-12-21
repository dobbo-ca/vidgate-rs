//! Dolby Vision 8.4 sources and their copies (`docs/tracks.md`, source check 6 and `dolby`;
//! `docs/av1.md`, Metadata): the configuration record of the source entry and the RPU of each
//! source sample, read with dovi-rs; the expected RPU of each kept frame of a copy, with the
//! crate's own scene-cut and L5 rules; and the copy's RPU, read back from its T.35 metadata OBU.
//! This is the one module of the crate that names the `dovi` crate (a CI step checks it). It may
//! call only the dovi-rs readers (`Rpu::parse`, `rpu_from_nal`, `rpu_from_t35`,
//! `DoviConfig::parse`, `validate` and `box_type`) and `Rpu::write`, each with the explicit
//! limits below; the copy's `dvvC` bytes, its T.35 wrapper and its level come from the crate's
//! own code (`dolby`, `level`).

use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use dovi::av1::rpu_from_t35;
use dovi::config::DoviConfig;
use dovi::hevc::rpu_from_nal;
use dovi::rpu::Profile;
use dovi::rpu::ext::ExtMetadataBlock;
use isobmff::{Extent, PropValue, SampleEntry};

use crate::av1::read_into;
use crate::{Error, Feature, boxes, dolby};

/// A parsed RPU.
pub(crate) type Rpu = dovi::rpu::Rpu;

/// Every Dolby Vision refusal.
pub(crate) const DOLBY: Error = Error::Unsupported(Feature::DolbyVision);

/// The working memory of one dovi-rs call.
const RPU_ALLOC: usize = 1 << 20;

/// The limits of every dovi-rs call: 1 MiB, one thread.
const LIMITS: dovi::Limits = dovi::Limits {
    max_alloc: RPU_ALLOC,
    max_threads: 1,
};

/// The largest RPU NAL unit, its 2-byte header included.
pub(crate) const NAL_MAX: usize = 64 << 10;

/// The largest RPU body: the payload without its `0x19` byte and its trailing zero bytes.
const BODY_MAX: usize = 512;

/// The most RPUs held at once.
pub(crate) const BUFFERED: usize = 32;

/// The worst case of [`BUFFERED`] RPUs, each the memory of one dovi-rs call: 32 MiB.
pub(crate) const BUFFER: usize = BUFFERED * RPU_ALLOC;

/// What the sample check of `tracks::check` holds: the NAL unit, its payload and one dovi-rs
/// call.
pub(crate) const SAMPLE: usize = 2 * NAL_MAX + RPU_ALLOC;

/// What [`Carry`] and [`copy`] hold in `av1::check`: [`BUFFERED`] RPUs, each with the NAL unit
/// payload its body is kept in, the sample read of [`SAMPLE`], and three dovi-rs calls for the
/// expected RPU of a kept frame and the copy's RPU (its T.35 read, its parse and its write).
pub(crate) const CARRY: usize = BUFFERED * (RPU_ALLOC + NAL_MAX) + SAMPLE + 3 * RPU_ALLOC;

/// Whether one more RPU may be held when `held` are: at most [`BUFFERED`] at once.
pub(crate) fn hold(held: usize) -> Result<(), Error> {
    if held >= BUFFERED {
        return Err(DOLBY);
    }
    Ok(())
}

/// The configuration record `payload` of a child of type `found` (`dvcC` or `dvvC`): it parses
/// and validates, `found` is the box its profile goes in, and it is profile 8 with compatibility
/// id 4 (HLG), an RPU and a base layer, no enhancement layer, `dv_md_compression` 0 and no
/// feature flag. Any other record is `Unsupported(DolbyVision)`.
pub(crate) fn config(payload: &[u8], found: [u8; 4], cancel: &AtomicBool) -> Result<(), Error> {
    let c = DoviConfig::parse(payload, &LIMITS, cancel).map_err(map)?;
    c.validate().map_err(map)?;
    let ok = c.box_type() == Some(found)
        && c.dv_profile == 8
        && c.dv_bl_signal_compatibility_id == 4
        && c.rpu_present_flag
        && !c.el_present_flag
        && c.bl_present_flag
        && c.dv_md_compression == 0
        && c.dv_feature_flags == 0;
    if !ok {
        return Err(DOLBY);
    }
    Ok(())
}

/// The RPU of one sample of a Dolby Vision 8.4 source: the HEVC sample `range`, whose NAL units
/// have length prefixes of `size` bytes, holds exactly one NAL unit of type 62 and none of type
/// 63; that unit is at most 64 KiB (checked on its length, before it is read into `nal`) and its
/// RPU passes [`rpu`] against `full`, the VUI full-range flag of the base layer.
///
/// Errors: [`Error::Malformed`] for length prefixes that do not tile the sample;
/// `Unsupported(DolbyVision)` for a broken rule; `Cancelled` and `LimitExceeded` from dovi-rs;
/// `Io`.
pub(crate) fn sample<R: Read + Seek>(
    r: &mut R,
    range: Extent,
    size: u8,
    full: bool,
    nal: &mut Vec<u8>,
    cancel: &AtomicBool,
) -> Result<Rpu, Error> {
    Ok(frame(r, range, size, full, nal, cancel)?.rpu)
}

/// One source frame's RPU and its body: the payload without its `0x19` byte and its trailing
/// zero bytes, the bytes a T.35 carries.
pub(crate) struct Held {
    rpu: Rpu,
    body: Vec<u8>,
}

/// [`sample`] with the RPU's body.
fn frame<R: Read + Seek>(
    r: &mut R,
    range: Extent,
    size: u8,
    full: bool,
    nal: &mut Vec<u8>,
    cancel: &AtomicBool,
) -> Result<Held, Error> {
    let at = rpu_nal(r, range, size)?;
    if at.length > NAL_MAX as u64 {
        return Err(DOLBY);
    }
    read_into(r, at, nal, NAL_MAX)?;
    rpu(nal, full, cancel)
}

/// The one NAL unit of type 62 (first header byte `0x7C` or `0x7D`) of the sample `range`. A
/// second, none, or a NAL unit of type 63 (`0x7E` or `0x7F`) is `Unsupported(DolbyVision)`.
fn rpu_nal<R: Read + Seek>(r: &mut R, range: Extent, size: u8) -> Result<Extent, Error> {
    let end = range.end().ok_or(Error::Malformed)?;
    let mut pos = range.offset;
    let mut found = None;
    while pos < end {
        let mut n: u64 = 0;
        for _ in 0..size {
            let [b]: [u8; 1] = boxes::bytes(r, pos, end)?;
            n = (n << 8) | u64::from(b);
            pos = pos.saturating_add(1);
        }
        let next = pos
            .checked_add(n)
            .filter(|&e| e <= end)
            .ok_or(Error::Malformed)?;
        if n > 0 {
            let [h]: [u8; 1] = boxes::bytes(r, pos, end)?;
            match h >> 1 {
                62 if found.is_none() => {
                    found = Some(Extent {
                        offset: pos,
                        length: n,
                    });
                }
                62 | 63 => return Err(DOLBY),
                _ => {}
            }
        }
        pos = next;
    }
    found.ok_or(DOLBY)
}

/// The RPU of the NAL unit `nal`, whose header must be `7C 01`: a body of at most 512 bytes (the
/// payload without its `0x19` byte and its trailing zero bytes, checked before the parse), then
/// profile 8, no use of the previous RPU, one partition, a `scene_refresh_flag` of 0 or 1 and a
/// `bl_video_full_range_flag` equal to `full`. The body is kept in the payload's own buffer.
fn rpu(nal: &[u8], full: bool, cancel: &AtomicBool) -> Result<Held, Error> {
    let mut payload = rpu_from_nal(nal, &LIMITS, cancel).map_err(map)?;
    let zeros = payload.iter().rev().take_while(|&&b| b == 0).count();
    let end = payload.len().saturating_sub(zeros);
    if end.saturating_sub(1) > BODY_MAX {
        return Err(DOLBY);
    }
    let rpu = Rpu::parse(&payload, &LIMITS, cancel).map_err(map)?;
    let m = rpu.rpu_data_mapping.as_ref();
    let x = m.map_or(0, |p| p.num_x_partitions_minus1);
    let y = m.map_or(0, |p| p.num_y_partitions_minus1);
    let scene = rpu.vdr_dm_data.as_ref().map_or(0, |d| d.scene_refresh_flag);
    let ok = rpu.profile() == Profile::P8
        && !rpu.header.use_prev_vdr_rpu_flag
        && x == 0
        && y == 0
        && scene <= 1
        && rpu.header.bl_video_full_range_flag == full;
    if !ok {
        return Err(DOLBY);
    }
    payload.truncate(end);
    payload.drain(..1.min(end));
    Ok(Held { rpu, body: payload })
}

/// The scene-cut rule, given the RPUs of a source in presentation order: a scene cut on a
/// dropped frame (`kept` false) moves to the next kept frame, which must have DM data, else
/// `Unsupported(DolbyVision)`. `carry` holds a moved cut between calls.
pub(crate) fn scene(carry: &mut bool, rpu: &Rpu, kept: bool) -> Result<(), Error> {
    let dm = rpu.vdr_dm_data.as_ref();
    if !kept {
        *carry |= dm.is_some_and(|d| d.scene_refresh_flag != 0);
        return Ok(());
    }
    if *carry && dm.is_none() {
        return Err(DOLBY);
    }
    *carry = false;
    Ok(())
}

/// The RPUs of a Dolby Vision 8.4 source for the copy checks of `av1::check` (`docs/av1.md`,
/// Metadata): each source sample's RPU read in decode order ([`Carry::read`]), held until its
/// frame leaves the reorder ([`Carry::next`]), then, when the keep rule decides that frame
/// ([`Carry::decide`]), the scene-cut rule and, for a kept frame, its expected RPU.
pub(crate) struct Carry {
    /// The NAL unit length size of the source samples.
    size: u8,
    /// The VUI full-range flag the RPUs must match.
    full: bool,
    /// The source's cropped size and the copy's size, when they differ.
    scale: Option<((u32, u32), (u32, u32))>,
    nal: Vec<u8>,
    /// The RPUs of the frames in the reorder, by decode index.
    held: Vec<(u64, Held)>,
    /// The RPU of the frame out of the reorder whose keep decision has not come.
    waiting: Option<Held>,
    /// A scene cut on a dropped frame that the next kept frame carries.
    scene: bool,
}

impl Carry {
    /// The RPUs of a source whose samples have NAL unit lengths of `size` bytes and whose VUI
    /// full-range flag is `full`, for a copy of size `to` from a cropped source size `from`.
    pub(crate) fn new(
        size: u8,
        full: bool,
        from: (u32, u32),
        to: (u32, u32),
    ) -> Result<Carry, Error> {
        let mut held = Vec::new();
        held.try_reserve_exact(BUFFERED)
            .map_err(|_| Error::LimitExceeded)?;
        Ok(Carry {
            size,
            full,
            scale: (from != to).then_some((from, to)),
            nal: Vec::new(),
            held,
            waiting: None,
            scene: false,
        })
    }

    /// Reads the RPU of the source sample `range`, decode index `index` ([`sample`]); the 33rd
    /// held, the waiting one included, is `Unsupported(DolbyVision)`.
    pub(crate) fn read<R: Read + Seek>(
        &mut self,
        r: &mut R,
        range: Extent,
        index: u64,
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        hold(self.held.len() + usize::from(self.waiting.is_some()))?;
        let h = frame(r, range, self.size, self.full, &mut self.nal, cancel)?;
        self.held.push((index, h));
        Ok(())
    }

    /// The frame of decode index `index` leaves the reorder: its RPU waits for the keep
    /// decision. A frame without one is [`Error::Internal`].
    pub(crate) fn next(&mut self, index: u64) -> Result<(), Error> {
        let at = self
            .held
            .iter()
            .position(|(i, _)| *i == index)
            .ok_or(Error::Internal)?;
        self.waiting = Some(self.held.swap_remove(at).1);
        Ok(())
    }

    /// The keep decision of the waiting frame. A dropped frame gives `None`, its scene cut
    /// carried; a kept frame gives its expected RPU and the payload of its expected T.35
    /// metadata OBU (`docs/av1.md`, Metadata):
    /// - the source RPU with `scene_refresh_flag` 1 when a dropped frame since the last kept one
    ///   had a scene cut (a kept frame without DM data is then `Unsupported(DolbyVision)`), the
    ///   L5 offsets of its CM v2.9 DM data scaled when the size changes ([`l5`]), and
    ///   `trailing_zeroes` 0;
    /// - the OBU from the crate's own wrapper (`dolby::t35_obu`) around the source body when
    ///   the expected RPU equals the source's, else around `Rpu::write` of it without `0x19`.
    ///
    /// An RPU that does not write, or a payload outside 6..=512 bytes, is
    /// `Unsupported(DolbyVision)`: the copy cannot carry it.
    pub(crate) fn decide(
        &mut self,
        kept: bool,
        cancel: &AtomicBool,
    ) -> Result<Option<(Rpu, Vec<u8>)>, Error> {
        let Some(h) = self.waiting.take() else {
            return Ok(None);
        };
        let carried = kept && self.scene;
        scene(&mut self.scene, &h.rpu, kept)?;
        if !kept {
            return Ok(None);
        }
        let mut want = h.rpu.clone();
        if let (true, Some(d)) = (carried, want.vdr_dm_data.as_mut()) {
            d.scene_refresh_flag = 1;
        }
        if let Some((from, to)) = self.scale {
            l5(&mut want, from, to);
        }
        let same = want == h.rpu;
        want.trailing_zeroes = 0;
        let body = if same {
            h.body
        } else {
            let mut b = want.write(&LIMITS, cancel).map_err(map)?;
            b.drain(..1.min(b.len()));
            b
        };
        let obu = dolby::t35_obu(&body)?;
        Ok(Some((want, obu)))
    }
}

/// The L5 active area offsets in the CM v2.9 DM data of `rpu` scaled from the size `from` to
/// `to`: left and right by the widths, top and bottom by the heights, each `v * to / from`
/// rounded half up and at most 8191 (13 bits). L1, L3, L4 and every other field are kept.
fn l5(rpu: &mut Rpu, from: (u32, u32), to: (u32, u32)) {
    let cm = rpu
        .vdr_dm_data
        .as_mut()
        .and_then(|d| d.cmv29_metadata.as_mut());
    let Some(cm) = cm else {
        return;
    };
    for b in &mut cm.ext_metadata_blocks {
        if let ExtMetadataBlock::Level5(b) = b {
            b.active_area_left_offset = offset(b.active_area_left_offset, to.0, from.0);
            b.active_area_right_offset = offset(b.active_area_right_offset, to.0, from.0);
            b.active_area_top_offset = offset(b.active_area_top_offset, to.1, from.1);
            b.active_area_bottom_offset = offset(b.active_area_bottom_offset, to.1, from.1);
        }
    }
}

/// `v * to / from` rounded half up, `(2 * v * to + from) / (2 * from)`, at most 8191: below
/// `2^50` for a `u16` and two `u32` sizes.
fn offset(v: u16, to: u32, from: u32) -> u16 {
    let (v, to, from) = (u64::from(v), u64::from(to), u64::from(from));
    let n = (2 * v * to + from) / (2 * from).max(1);
    u16::try_from(n.min(8191)).unwrap_or(8191)
}

/// `metadata` bit 3: the T.35 bytes of a copy frame.
pub(crate) const T35: i64 = 1 << 3;
/// `metadata` bit 4: the copy's parsed RPU.
pub(crate) const PARSED: i64 = 1 << 4;
/// `metadata` bit 5: the copy's RPU written back.
pub(crate) const WRITTEN: i64 = 1 << 5;

/// The copy side of the expected RPU `want` (`docs/av1.md`, Metadata), on the payload `p` of a
/// copy frame's metadata OBU of type 4 (`metadata_type` 4, the T.35 bytes, the trailing byte
/// `0x80`). Returns the failed `metadata` bits:
/// - [`T35`]: not that layout, not [`dolby::T35_PREFIX`], a wrapper dovi-rs `rpu_from_t35`
///   does not read, or a payload outside 6..=512 bytes or of other than 14 bytes less than the
///   T.35 bytes (15 from 256: the size in its shortest form);
/// - [`PARSED`]: `Rpu::parse` refuses the RPU, or it differs from `want` with the CRC and the
///   trailing zeros set equal;
/// - [`WRITTEN`]: `Rpu::write` of the parsed RPU is not the RPU's bytes.
///
/// dovi-rs's `Cancelled` stops the check; every other dovi-rs error, `LimitExceeded` included,
/// is the bit of its step. The input is bounded (the T.35 bytes at most 527, each call 1 MiB),
/// so a `LimitExceeded` comes from a size the copy's bytes declare: a fault of the copy.
pub(crate) fn copy(p: &[u8], want: &Rpu, cancel: &AtomicBool) -> Result<i64, Error> {
    let [4, t35 @ .., 0x80] = p else {
        return Ok(T35);
    };
    let max = dolby::PAYLOAD_MAX.saturating_add(15);
    if !t35.starts_with(&dolby::T35_PREFIX) || t35.len() > max {
        return Ok(T35);
    }
    let rpu = match rpu_from_t35(t35, &LIMITS, cancel) {
        Ok(r) => r,
        Err(e) => return cancelled(e).map(|()| T35),
    };
    let n = rpu.len().saturating_sub(1);
    let more = if n > 255 { 15 } else { 14 };
    let mut bits = 0;
    if !(6..=dolby::PAYLOAD_MAX).contains(&n) || t35.len() != n.saturating_add(more) {
        bits |= T35;
    }
    let mut c = match Rpu::parse(&rpu, &LIMITS, cancel) {
        Ok(c) => c,
        Err(e) => return cancelled(e).map(|()| bits | PARSED),
    };
    match c.write(&LIMITS, cancel) {
        Ok(b) if b == rpu => {}
        Ok(_) => bits |= WRITTEN,
        Err(e) => {
            cancelled(e)?;
            bits |= WRITTEN;
        }
    }
    c.rpu_data_crc32 = want.rpu_data_crc32;
    c.trailing_zeroes = want.trailing_zeroes;
    if c != *want {
        bits |= PARSED;
    }
    Ok(bits)
}

/// The one dovi-rs error that stops a copy check: the cancel flag. Any other, `LimitExceeded`
/// included, is `Ok`: the caller sets the bit of its step.
fn cancelled(e: dovi::Error) -> Result<(), Error> {
    match e {
        dovi::Error::Cancelled => Err(Error::Cancelled),
        _ => Ok(()),
    }
}

/// The NAL unit length size of a source entry with a Dolby Vision configuration child (`dvcC` or
/// `dvvC`) and an `hvcC`; `None` for any other entry.
pub(crate) fn nal_size(e: &SampleEntry) -> Option<u8> {
    let n = e.video?.counts;
    if n.dvcc == 0 && n.dvvc == 0 {
        return None;
    }
    match e.config().map(|p| &p.value) {
        Some(PropValue::Hvcc(h)) => Some(h.length_size_minus_one.saturating_add(1)),
        _ => None,
    }
}

/// The dovi-rs errors: the cancel flag and the limits stop the call; any other (the enum is
/// non-exhaustive) is a Dolby Vision refusal, never a pass.
fn map(e: dovi::Error) -> Error {
    match e {
        dovi::Error::Cancelled => Error::Cancelled,
        dovi::Error::LimitExceeded => Error::LimitExceeded,
        _ => DOLBY,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use dovi::rpu::dm::{DmData, VdrDmData};
    use dovi::rpu::ext::{ExtMetadataBlockLevel1, ExtMetadataBlockLevel5};
    use dovi::rpu::header::RpuDataHeader;
    use dovi::rpu::mapping::{
        DoviMappingMethod, DoviPolynomialCurve, DoviReshapingCurve, RpuDataMapping,
    };
    use std::io::Cursor;

    static GO: AtomicBool = AtomicBool::new(false);
    static STOP: AtomicBool = AtomicBool::new(true);

    /// A profile 8 RPU without DM data: the same two-piece polynomial curve for each component.
    fn base() -> Rpu {
        let curve = DoviReshapingCurve {
            num_pivots_minus2: 1,
            pivots: vec![0, 512, 1023],
            mapping_idc: DoviMappingMethod::Polynomial,
            polynomial: Some(DoviPolynomialCurve {
                poly_order_minus1: vec![0, 1],
                linear_interp_flag: vec![false, false],
                poly_coef_int: vec![vec![0, 1], vec![0, 1, -2]],
                poly_coef: vec![vec![0, 0], vec![5, 6, 7]],
            }),
            mmr: None,
        };
        Rpu {
            header: RpuDataHeader {
                rpu_type: 2,
                rpu_format: 18,
                vdr_rpu_profile: 1,
                vdr_seq_info_present_flag: true,
                coefficient_log2_denom: 23,
                vdr_rpu_normalized_idc: 1,
                bl_bit_depth_minus8: 2,
                el_bit_depth_minus8: 2,
                vdr_bit_depth_minus8: 4,
                disable_residual_flag: true,
                ..Default::default()
            },
            rpu_data_mapping: Some(RpuDataMapping {
                vdr_rpu_id: 0,
                mapping_color_space: 0,
                mapping_chroma_format_idc: 0,
                num_x_partitions_minus1: 0,
                num_y_partitions_minus1: 0,
                curves: [curve.clone(), curve.clone(), curve],
                nlq_method_idc: None,
                nlq_num_pivots_minus2: None,
                nlq_pred_pivot_value: None,
                nlq: None,
            }),
            vdr_dm_data: None,
            remaining: None,
            rpu_data_crc32: 0,
            trailing_zeroes: 0,
        }
    }

    /// The NAL unit of `rpu` written: `7C 01`, then the payload with an emulation prevention byte
    /// after every `00 00` that a byte up to 3 follows.
    pub(crate) fn nal_of(rpu: &Rpu) -> Vec<u8> {
        let mut out = vec![0x7C, 0x01];
        let mut zeros = 0;
        for b in rpu.write(&LIMITS, &GO).unwrap() {
            if zeros >= 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        out
    }

    /// [`sample`] over one sample of the NAL units `nals`, each after a 4-byte length.
    fn run(nals: &[&[u8]], full: bool) -> Result<Rpu, Error> {
        let mut s = Vec::new();
        for n in nals {
            s.extend_from_slice(&(n.len() as u32).to_be_bytes());
            s.extend_from_slice(n);
        }
        let range = Extent {
            offset: 0,
            length: s.len() as u64,
        };
        let mut r = Cursor::new(s);
        sample(&mut r, range, 4, full, &mut Vec::new(), &GO)
    }

    fn refused(nals: &[&[u8]], full: bool) -> bool {
        run(nals, full).err() == Some(DOLBY)
    }

    /// [`run`] over a sample of the NAL unit of `rpu` alone.
    fn alone(rpu: &Rpu, full: bool) -> Result<Rpu, Error> {
        run(&[nal_of(rpu).as_slice()], full)
    }

    #[test]
    fn one_rpu_per_sample() {
        let idr: &[u8] = &[0x26, 0x01, 0xAF];
        let el: &[u8] = &[0x7E, 0x01, 0x80];
        let rpu: &[u8] = &nal_of(&base());
        assert_eq!(run(&[idr, rpu], false).unwrap().profile(), Profile::P8);
        // No RPU, two RPUs, and an RPU with a NAL unit of type 63.
        assert!(refused(&[idr], false));
        assert!(refused(&[idr, rpu, rpu], false));
        assert!(refused(&[idr, rpu, el], false));
        // A type 62 header other than `7C 01`.
        let mut other = rpu.to_vec();
        other[0] = 0x7D;
        assert!(refused(&[idr, other.as_slice()], false));
        // A length past the sample.
        let s = [0u8, 0, 0, 9, 0x26, 0x01];
        let range = Extent {
            offset: 0,
            length: 6,
        };
        let got = sample(&mut Cursor::new(s), range, 4, false, &mut Vec::new(), &GO);
        assert_eq!(got.err(), Some(Error::Malformed));
    }

    #[test]
    fn rpu_rules() {
        // The VUI range differs.
        assert_eq!(alone(&base(), true).err(), Some(DOLBY));
        // The previous RPU is used: no mapping.
        let mut prev = base();
        prev.header.use_prev_vdr_rpu_flag = true;
        prev.rpu_data_mapping = None;
        assert_eq!(alone(&prev, false).err(), Some(DOLBY));
        // Two partitions.
        let mut parts = base();
        if let Some(m) = parts.rpu_data_mapping.as_mut() {
            m.num_x_partitions_minus1 = 1;
        }
        assert_eq!(alone(&parts, false).err(), Some(DOLBY));
        // Profile 5 (full range, as profile 5 requires): it parses, and it is not profile 8.
        let mut p5 = base();
        p5.header.vdr_rpu_profile = 0;
        p5.header.bl_video_full_range_flag = true;
        assert_eq!(alone(&p5, true).err(), Some(DOLBY));
        // DM data with a scene refresh flag of 1 passes, of 2 does not.
        let mut dm = base();
        dm.header.vdr_dm_metadata_present_flag = true;
        dm.vdr_dm_data = Some(VdrDmData {
            scene_refresh_flag: 1,
            signal_eotf: 65535,
            signal_bit_depth: 12,
            cmv29_metadata: Some(DmData {
                ext_metadata_blocks: Vec::new(),
            }),
            ..Default::default()
        });
        assert!(alone(&dm, false).is_ok());
        if let Some(d) = dm.vdr_dm_data.as_mut() {
            d.scene_refresh_flag = 2;
        }
        assert_eq!(alone(&dm, false).err(), Some(DOLBY));
    }

    #[test]
    fn scene_cuts() {
        let mut cut = base();
        cut.vdr_dm_data = Some(VdrDmData {
            scene_refresh_flag: 1,
            ..Default::default()
        });
        let plain = base();
        // A cut on a kept frame, and a kept frame without DM data after no dropped cut.
        let mut carry = false;
        assert_eq!(scene(&mut carry, &cut, true), Ok(()));
        assert_eq!(scene(&mut carry, &plain, true), Ok(()));
        // A dropped cut lands on a kept frame with DM data, then is gone.
        assert_eq!(scene(&mut carry, &cut, false), Ok(()));
        assert_eq!(scene(&mut carry, &plain, false), Ok(()));
        assert_eq!(scene(&mut carry, &cut, true), Ok(()));
        assert_eq!(scene(&mut carry, &plain, true), Ok(()));
        // A dropped cut, then a kept frame without DM data.
        assert_eq!(scene(&mut carry, &cut, false), Ok(()));
        assert_eq!(scene(&mut carry, &plain, true), Err(DOLBY));
    }

    #[test]
    fn rpu_sizes() {
        // A NAL unit of 64 KiB and one byte, refused on its length.
        let mut big = vec![0x7C, 0x01];
        big.resize(NAL_MAX + 1, 0x55);
        assert!(refused(&[big.as_slice()], false));
        // A body of 513 bytes, refused before the parse.
        let mut body = vec![0x7C, 0x01, 0x19];
        body.resize(3 + 513, 0x55);
        assert!(refused(&[body.as_slice()], false));
        // Valid RPUs padded with tail bytes to bodies of 512 and 513 bytes: only the first passes.
        let len = base().write(&LIMITS, &GO).unwrap().len();
        for (body, ok) in [(512, true), (513, false)] {
            let mut rpu = base();
            rpu.remaining = Some(vec![0x55; body + 1 - len]);
            assert_eq!(alone(&rpu, false).is_ok(), ok, "{body}");
        }
        // The 33rd RPU held at once is refused.
        assert!(hold(31).is_ok());
        assert_eq!(hold(32), Err(DOLBY));
        // Trailing zero bytes do not count.
        let mut rpu = base();
        rpu.trailing_zeroes = 600;
        assert!(alone(&rpu, false).is_ok());
    }

    #[test]
    fn configs() {
        let mut p84 = [0u8; 24];
        p84[..5].copy_from_slice(&[1, 0, 0x10, 0x0D, 0x40]);
        assert_eq!(config(&p84, *b"dvvC", &GO), Ok(()));
        // Profile 8 in a `dvcC`.
        assert_eq!(config(&p84, *b"dvcC", &GO), Err(DOLBY));
        // Compatibility id 1, md_compression 1, the Dolby Vision 2 feature flag, version 0.
        for (at, v) in [(4, 0x10), (4, 0x44), (4, 0x42), (0, 0)] {
            let mut p = p84;
            p[at] = v;
            assert_eq!(config(&p, *b"dvvC", &GO), Err(DOLBY), "{at} {v}");
        }
        assert_eq!(config(&[0; 25], *b"dvvC", &GO), Err(DOLBY));
        assert_eq!(config(&p84, *b"dvvC", &STOP), Err(Error::Cancelled));
    }

    #[test]
    fn dovi_errors() {
        assert_eq!(map(dovi::Error::Cancelled), Error::Cancelled);
        assert_eq!(map(dovi::Error::LimitExceeded), Error::LimitExceeded);
        let crc = dovi::Error::Malformed(dovi::Reason::Crc);
        assert_eq!(map(crc), DOLBY);
        let range = dovi::Error::Unsupported(dovi::Reason::FieldRange);
        assert_eq!(map(range), DOLBY);
    }

    /// [`base`] with DM data: `scene_refresh_flag` `scene` and, in its CM v2.9 data, an L1 and,
    /// with `l5`, an L5 of the offsets left, right, top and bottom.
    pub(crate) fn dm_rpu(scene: u64, l5: Option<[u16; 4]>) -> Rpu {
        let mut blocks = vec![ExtMetadataBlock::Level1(ExtMetadataBlockLevel1 {
            min_pq: 20,
            max_pq: 3000,
            avg_pq: 1200,
        })];
        if let Some([left, right, top, bottom]) = l5 {
            blocks.push(ExtMetadataBlock::Level5(ExtMetadataBlockLevel5 {
                active_area_left_offset: left,
                active_area_right_offset: right,
                active_area_top_offset: top,
                active_area_bottom_offset: bottom,
            }));
        }
        let mut r = base();
        r.header.vdr_dm_metadata_present_flag = true;
        r.vdr_dm_data = Some(VdrDmData {
            scene_refresh_flag: scene,
            signal_eotf: 65535,
            signal_bit_depth: 12,
            cmv29_metadata: Some(DmData {
                ext_metadata_blocks: blocks,
            }),
            ..Default::default()
        });
        r
    }

    /// `body` (an RPU without `0x19`) as a T.35 metadata OBU payload, in the crate's own wrapper
    /// (`tests/t35.rs` compares it with dovi-rs's).
    pub(crate) fn obu_of(body: &[u8]) -> Vec<u8> {
        dolby::t35_obu(body).unwrap()
    }

    /// The T.35 metadata OBU payload of `rpu` as a copy carries it: `Rpu::write` without `0x19`
    /// and without its trailing zero bytes.
    pub(crate) fn copy_obu(rpu: &Rpu) -> Vec<u8> {
        let b = rpu.write(&LIMITS, &GO).unwrap();
        let end = b.iter().rposition(|&x| x != 0).unwrap() + 1;
        obu_of(&b[1..end])
    }

    /// [`copy_obu`] with two zero bytes after the RPU's terminator: they parse and write back the
    /// same RPU, so only the writer-free compare sees them.
    pub(crate) fn padded_obu(rpu: &Rpu) -> Vec<u8> {
        let b = rpu.write(&LIMITS, &GO).unwrap();
        let end = b.iter().rposition(|&x| x != 0).unwrap() + 1;
        obu_of(&[&b[1..end], &[0, 0]].concat())
    }

    /// A sample of the NAL unit of `rpu` after a 4-byte length, and its range.
    fn sample_of(rpu: &Rpu) -> (Cursor<Vec<u8>>, Extent) {
        let n = nal_of(rpu);
        let s = [&(n.len() as u32).to_be_bytes()[..], &n].concat();
        let range = Extent {
            offset: 0,
            length: s.len() as u64,
        };
        (Cursor::new(s), range)
    }

    /// The expected RPUs and OBUs of the kept frames of `frames`, `(rpu, kept)` in presentation
    /// order, for a copy of size `to` from a cropped source size `from`.
    fn carried(
        frames: &[(Rpu, bool)],
        from: (u32, u32),
        to: (u32, u32),
    ) -> Result<Vec<(Rpu, Vec<u8>)>, Error> {
        let mut c = Carry::new(4, false, from, to)?;
        let mut out = Vec::new();
        for (i, (rpu, kept)) in (0u64..).zip(frames) {
            let (mut r, range) = sample_of(rpu);
            c.read(&mut r, range, i, &GO)?;
            c.next(i)?;
            out.extend(c.decide(*kept, &GO)?);
        }
        Ok(out)
    }

    fn scene_of(rpu: &Rpu) -> Option<u64> {
        rpu.vdr_dm_data.as_ref().map(|d| d.scene_refresh_flag)
    }

    #[test]
    fn expected_rpus() {
        let (big, small) = ((64, 48), (32, 24));
        // The same size and no cut moved: the source body in the wrapper, trailing zeros gone.
        let mut src = dm_rpu(0, Some([10, 11, 20, 21]));
        src.trailing_zeroes = 3;
        let got = carried(&[(src.clone(), true)], big, big).unwrap();
        let (rpu, obu) = &got[0];
        assert_eq!(rpu.trailing_zeroes, 0);
        assert_eq!(*obu, copy_obu(&src));
        assert_eq!(copy(obu, rpu, &GO), Ok(0));
        // Half the size: L5 scaled half up (11 / 2 is 6, 21 / 2 is 11), then written.
        let got = carried(&[(src.clone(), true)], big, small).unwrap();
        let (rpu, obu) = &got[0];
        assert_eq!(*obu, copy_obu(&dm_rpu(0, Some([5, 6, 10, 11]))));
        assert_eq!(copy(obu, rpu, &GO), Ok(0));
        // A copy that kept the source L5 fails the parsed compare.
        assert_eq!(copy(&copy_obu(&src), rpu, &GO), Ok(PARSED));
        // A cut on a dropped frame moves to the next kept frame, once.
        let frames = [
            (dm_rpu(0, None), true),
            (dm_rpu(1, None), false),
            (dm_rpu(0, None), true),
            (dm_rpu(0, None), true),
        ];
        let got = carried(&frames, big, big).unwrap();
        let scenes: Vec<_> = got.iter().map(|(r, _)| scene_of(r)).collect();
        assert_eq!(scenes, [Some(0), Some(1), Some(0)]);
        assert_eq!(got[1].1, copy_obu(&dm_rpu(1, None)));
        // A moved cut on a kept frame without DM data.
        let frames = [(dm_rpu(1, None), false), (base(), true)];
        assert_eq!(carried(&frames, big, big).err(), Some(DOLBY));
        // The offsets: half up, at most 8191.
        assert_eq!(offset(1, 1, 2), 1);
        assert_eq!(offset(1, 1, 3), 0);
        assert_eq!(offset(8191, 64, 32), 8191);
    }

    #[test]
    fn copy_side() {
        let rpu = dm_rpu(0, None);
        let good = copy_obu(&rpu);
        let bits = |o: &[u8]| copy(o, &rpu, &GO);
        assert_eq!(bits(&good), Ok(0));
        // Not `4 ... 0x80`; another provider-oriented code; a damaged EMDF header; too long.
        assert_eq!(bits(&good[..good.len() - 1]), Ok(T35));
        let mut o = good.clone();
        o[0] = 5;
        assert_eq!(bits(&o), Ok(T35));
        let mut o = good.clone();
        o[6] ^= 1;
        assert_eq!(bits(&o), Ok(T35));
        let mut o = good.clone();
        o[8] ^= 0x80;
        assert_eq!(bits(&o), Ok(T35));
        let long = [&[4][..], &dolby::T35_PREFIX, &[0x55; 600], &[0x80]].concat();
        assert_eq!(bits(&long), Ok(T35));
        // Another RPU, and a payload byte changed (the CRC fails).
        assert_eq!(bits(&copy_obu(&dm_rpu(1, None))), Ok(PARSED));
        let mut o = good.clone();
        o[20] ^= 1;
        assert_eq!(bits(&o), Ok(PARSED));
        // A changed L1.
        let mut l1 = dm_rpu(0, None);
        let d = l1.vdr_dm_data.as_mut().unwrap();
        let m = d.cmv29_metadata.as_mut().unwrap();
        if let Some(ExtMetadataBlock::Level1(b)) = m.ext_metadata_blocks.first_mut() {
            b.max_pq = 3001;
        }
        assert_eq!(bits(&copy_obu(&l1)), Ok(PARSED));
        // Zero bytes after the terminator parse and write back the same: only the raw compare of
        // the `metadata` check sees them.
        let padded = padded_obu(&rpu);
        assert_ne!(padded, good);
        assert_eq!(bits(&padded), Ok(0));
        assert_eq!(copy(&good, &rpu, &STOP), Err(Error::Cancelled));
        // The EMDF header, then a payload size of 65536 (`variable_bits(8)`: 255 with a
        // continuation, then 0) in 6 bytes: dovi-rs's `LimitExceeded`, the T.35 bit of the copy.
        let emdf: [u8; 6] = [0x37, 0xCD, 0x08, 0x3F, 0xF0, 0];
        let big = [&[4][..], &dolby::T35_PREFIX, &emdf, &[0x80]].concat();
        let t35 = &big[1..big.len() - 1];
        let limit = Err(dovi::Error::LimitExceeded);
        assert_eq!(rpu_from_t35(t35, &LIMITS, &GO), limit);
        assert_eq!(bits(&big), Ok(T35));
        assert_eq!(copy(&big, &rpu, &STOP), Err(Error::Cancelled));
        // The parse and write steps share the mapping; their `LimitExceeded` needs more than a
        // T.35 of 527 bytes declares, so only the mapping is tested.
        assert_eq!(cancelled(dovi::Error::LimitExceeded), Ok(()));
        assert_eq!(cancelled(dovi::Error::Cancelled), Err(Error::Cancelled));
    }
}
