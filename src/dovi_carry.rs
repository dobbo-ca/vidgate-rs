//! Dolby Vision 8.4 sources (`docs/tracks.md`, source check 6): the configuration record of the
//! source entry and the RPU of each source sample, read with dovi-rs. This is the one module of
//! the crate that names the `dovi` crate (a CI step checks it). It may call only the dovi-rs
//! readers (`Rpu::parse`, `rpu_from_nal`, `rpu_from_t35`, `DoviConfig::parse`, `validate` and
//! `box_type`) and `Rpu::write`, each with the explicit limits below.

use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use dovi::config::DoviConfig;
use dovi::hevc::rpu_from_nal;
use dovi::rpu::Profile;
use isobmff::{Extent, PropValue, SampleEntry};

use crate::av1::read_into;
use crate::{Error, Feature, boxes};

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
/// `bl_video_full_range_flag` equal to `full`.
fn rpu(nal: &[u8], full: bool, cancel: &AtomicBool) -> Result<Rpu, Error> {
    let payload = rpu_from_nal(nal, &LIMITS, cancel).map_err(map)?;
    let zeros = payload.iter().rev().take_while(|&&b| b == 0).count();
    if payload.len().saturating_sub(zeros).saturating_sub(1) > BODY_MAX {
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
    Ok(rpu)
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
mod tests {
    use super::*;
    use dovi::rpu::dm::{DmData, VdrDmData};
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
    fn nal_of(rpu: &Rpu) -> Vec<u8> {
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
}
