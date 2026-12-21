//! Dolby Vision bytes the crate checks without dovi-rs (`docs/tracks.md`, `docs/av1.md`).
//!
//! - The sample scan of the track checks, fail closed: in an HEVC sample, a NAL unit of type 62
//!   or 63 (ITU-T H.265 7.4.2.2, the types Dolby Vision carries its RPU and enhancement layer
//!   in); in an AV1 sample, a metadata OBU of type ITU-T T.35 with Dolby's country and provider
//!   codes (AV1 5.3 and 5.8). Each header is read where it is with the crate's own reader.
//! - The crate's own builders of what a copy of a Dolby Vision 8.4 source must hold: [`t35`],
//!   the T.35 bytes of an RPU in an AV1 metadata OBU, and the `dvvC` payload of profile 10.

use std::io::{Read, Seek};

use isobmff::Extent;

use crate::{Error, Feature, Limits, boxes};

/// The ITU-T T.35 country code (United States) and the provider code of Dolby.
const DOLBY_T35: (u8, u16) = (0xB5, 0x003B);

/// The samples a scan reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scan {
    /// HEVC samples with length prefixes of this many bytes (1 to 4).
    Hevc(u8),
    /// AV1 samples (OBUs).
    Av1,
    /// No sample scan.
    Off,
}

impl Scan {
    /// Whether the sample `range` carries a Dolby Vision signal. Framing that does not tile the
    /// sample (a length or OBU size past its end) is [`Error::Malformed`].
    pub(crate) fn dv<R: Read + Seek>(self, r: &mut R, range: Extent) -> Result<bool, Error> {
        match self {
            Scan::Hevc(n) => hevc(r, range, n),
            Scan::Av1 => av1(r, range),
            Scan::Off => Ok(false),
        }
    }
}

/// A NAL unit of type 62 or 63 (first header byte `0x7C..=0x7F`) in an HEVC sample whose NAL
/// units have length prefixes of `size` bytes.
fn hevc<R: Read + Seek>(r: &mut R, range: Extent, size: u8) -> Result<bool, Error> {
    let end = range.end().ok_or(Error::Malformed)?;
    let mut pos = range.offset;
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
            if (0x7C..=0x7F).contains(&h) {
                return Ok(true);
            }
        }
        pos = next;
    }
    Ok(false)
}

/// A metadata OBU of type ITU-T T.35 with Dolby's codes in an AV1 sample. An OBU header with
/// `obu_extension_flag` has one more byte; an OBU without `obu_has_size_field` runs to the end of
/// the sample.
fn av1<R: Read + Seek>(r: &mut R, range: Extent) -> Result<bool, Error> {
    let end = range.end().ok_or(Error::Malformed)?;
    let mut pos = range.offset;
    while pos < end {
        let [h]: [u8; 1] = boxes::bytes(r, pos, end)?;
        pos = pos.saturating_add(if h & 0x04 != 0 { 2 } else { 1 });
        let size = if h & 0x02 != 0 {
            let (size, at) = leb128(r, pos, end)?;
            pos = at;
            size
        } else {
            end.saturating_sub(pos)
        };
        let next = pos
            .checked_add(size)
            .filter(|&e| e <= end && pos <= end)
            .ok_or(Error::Malformed)?;
        if (h >> 3) & 0x0F == 5 && dolby_t35(r, pos, next)? {
            return Ok(true);
        }
        pos = next;
    }
    Ok(false)
}

/// The metadata OBU payload `pos..end` is `metadata_type` 4 (ITU-T T.35) with Dolby's country
/// and provider codes. A T.35 payload too short for them is [`Error::Malformed`].
fn dolby_t35<R: Read + Seek>(r: &mut R, pos: u64, end: u64) -> Result<bool, Error> {
    let (kind, at) = leb128(r, pos, end)?;
    if kind != 4 {
        return Ok(false);
    }
    let [country, p0, p1]: [u8; 3] = boxes::bytes(r, at, end)?;
    Ok((country, u16::from_be_bytes([p0, p1])) == DOLBY_T35)
}

/// An unsigned LEB128 of at most 8 bytes at `pos` (AV1 4.10.5); the value and the position after
/// it.
fn leb128<R: Read + Seek>(r: &mut R, mut pos: u64, end: u64) -> Result<(u64, u64), Error> {
    let mut value: u64 = 0;
    for i in 0..8u32 {
        let [b]: [u8; 1] = boxes::bytes(r, pos, end)?;
        pos = pos.saturating_add(1);
        value |= u64::from(b & 0x7F) << (7 * i);
        if b & 0x80 == 0 {
            return Ok((value, pos));
        }
    }
    Err(Error::Malformed)
}

/// The first T.35 bytes of a Dolby Vision RPU in AV1: country code 0xB5, provider code 0x003B
/// and provider-oriented code 0x00000800.
pub(crate) const T35_PREFIX: [u8; 7] = [0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x00];

/// The EMDF container header, `(bits, value)`: `emdf_version` 0, `key_id` 6, `emdf_payload_id`
/// 31 with `emdf_payload_id_ext` 225, four zero flags and `discard_unknown_payload` 1.
const EMDF_HEADER: (u32, u64) = (27, 0x01BE_6841);

/// The EMDF container footer, `(bits, value)`: `emdf_payload_id` 0,
/// the two protection lengths, 1 and 0, and 8 zero protection bits.
const EMDF_FOOTER: (u32, u64) = (17, 0x400);

/// The smallest and largest RPU payload in an AV1 T.35 (the sizes FFmpeg reads).
const PAYLOAD_MIN: usize = 6;
pub(crate) const PAYLOAD_MAX: usize = 512;

/// The T.35 bytes of an AV1 metadata OBU of type 4 that carry the Dolby Vision RPU `payload`
/// (`docs/av1.md`, Metadata), built by the crate: [`T35_PREFIX`], the 27-bit EMDF header
/// `0x01BE6841`, the payload size as `variable_bits(8)` in its shortest form (9 bits up to 255,
/// else 18), the payload, the 17-bit EMDF footer `0x400`, then 1-bits to the byte boundary. The
/// result is the payload plus 14 bytes, or plus 15 from 256. `payload` is an RPU without its
/// `0x19` byte and its trailing zero bytes.
///
/// Errors: `Unsupported(DolbyVision)` for a payload outside 6..=512 bytes; `LimitExceeded` when
/// the payload plus 17 bytes (the working buffer) would pass `limits.max_alloc`.
pub fn t35(payload: &[u8], limits: &Limits) -> Result<Vec<u8>, Error> {
    if payload.len().saturating_add(17) > limits.max_alloc {
        return Err(Error::LimitExceeded);
    }
    wrap(payload, false)
}

/// [`t35`] as a metadata OBU payload: `metadata_type` 4 first and the trailing-bits byte `0x80`
/// last, as av1-rs writes it (the RPU payload plus 16 bytes, or plus 17 from 256).
pub(crate) fn t35_obu(payload: &[u8]) -> Result<Vec<u8>, Error> {
    wrap(payload, true)
}

fn wrap(payload: &[u8], obu: bool) -> Result<Vec<u8>, Error> {
    if !(PAYLOAD_MIN..=PAYLOAD_MAX).contains(&payload.len()) {
        return Err(Error::Unsupported(Feature::DolbyVision));
    }
    let mut w = Writer::default();
    w.out
        .try_reserve_exact(payload.len().saturating_add(17))
        .map_err(|_| Error::LimitExceeded)?;
    if obu {
        w.put(8, 4);
    }
    for b in T35_PREFIX {
        w.put(8, u64::from(b));
    }
    w.put(EMDF_HEADER.0, EMDF_HEADER.1);
    let n = payload.len() as u64;
    if n > 255 {
        w.put(8, (n >> 8) - 1);
        w.put(1, 1);
        w.put(8, n & 0xFF);
    } else {
        w.put(8, n);
    }
    w.put(1, 0);
    for &b in payload {
        w.put(8, u64::from(b));
    }
    w.put(EMDF_FOOTER.0, EMDF_FOOTER.1);
    while w.n != 0 {
        w.put(1, 1);
    }
    if obu {
        w.put(8, 0x80);
    }
    Ok(w.out)
}

/// A bit writer, most significant bit first.
#[derive(Default)]
struct Writer {
    out: Vec<u8>,
    /// The bits of the byte not yet written, and how many.
    byte: u8,
    n: u32,
}

impl Writer {
    /// The low `bits` bits of `v`.
    fn put(&mut self, bits: u32, v: u64) {
        for i in (0..bits).rev() {
            self.byte = (self.byte << 1) | u8::from((v >> i) & 1 == 1);
            self.n += 1;
            if self.n == 8 {
                self.out.push(self.byte);
                (self.byte, self.n) = (0, 0);
            }
        }
    }
}

/// The 24-byte `dvvC` payload (the Dolby Vision decoder configuration record) of a profile 10
/// copy at `level` (6 bits), as the crate builds it: version 1.0, `dv_profile` 10, `dv_level`,
/// `rpu_present_flag` 1, `el_present_flag` 0, `bl_present_flag` 1,
/// `dv_bl_signal_compatibility_id` 4, `dv_md_compression` 0, then zeros.
pub(crate) fn dvvc(level: u8) -> [u8; 24] {
    let head = [
        1,
        0,
        (10 << 1) | ((level >> 5) & 1),
        ((level & 0x1F) << 3) | 0b101,
        4 << 4,
    ];
    let mut p = [0u8; 24];
    for (d, s) in p.iter_mut().zip(head) {
        *d = s;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::t35;
    use std::io::Cursor;

    fn scan(s: Scan, sample: &[u8]) -> Result<bool, Error> {
        let range = Extent {
            offset: 0,
            length: sample.len() as u64,
        };
        s.dv(&mut Cursor::new(sample), range)
    }

    #[test]
    fn hevc_nal_types() {
        let hevc = Scan::Hevc(4);
        // NAL type 19 (IDR), then 62 and 63.
        assert_eq!(scan(hevc, &[0, 0, 0, 2, 0x26, 1]), Ok(false));
        assert_eq!(
            scan(hevc, &[0, 0, 0, 2, 0x26, 1, 0, 0, 0, 2, 0x7C, 1]),
            Ok(true)
        );
        assert_eq!(scan(hevc, &[0, 0, 0, 2, 0x7E, 1]), Ok(true));
        // A length past the sample, and a length prefix cut short.
        assert_eq!(scan(hevc, &[0, 0, 0, 9, 0x26, 1]), Err(Error::Malformed));
        assert_eq!(
            scan(hevc, &[0, 0, 0, 2, 0x26, 1, 0, 0]),
            Err(Error::Malformed)
        );
        // Two-byte prefixes.
        assert_eq!(scan(Scan::Hevc(2), &[0, 2, 0x7C, 1]), Ok(true));
    }

    #[test]
    fn av1_metadata_obus() {
        // A temporal delimiter, then the Dolby T.35 OBU; HDR10+ (provider 0x003C) is not Dolby.
        let dolby = [&[0x12, 0][..], &t35(0xB5, 0x003B)].concat();
        assert_eq!(scan(Scan::Av1, &dolby), Ok(true));
        assert_eq!(scan(Scan::Av1, &t35(0xB5, 0x003C)), Ok(false));
        assert_eq!(scan(Scan::Av1, &[0x12, 0]), Ok(false));
        // An extension byte and no size field: the OBU runs to the end of the sample.
        assert_eq!(scan(Scan::Av1, &[0x2C, 0, 4, 0xB5, 0, 0x3B]), Ok(true));
        // A size past the sample; a T.35 payload too short for its codes.
        assert_eq!(scan(Scan::Av1, &[0x12, 5]), Err(Error::Malformed));
        assert_eq!(scan(Scan::Av1, &[0x2A, 2, 4, 0xB5]), Err(Error::Malformed));
        // A LEB128 size of two bytes (130), cut short.
        assert_eq!(scan(Scan::Av1, &[0x12, 0x82, 0x01]), Err(Error::Malformed));
        assert_eq!(scan(Scan::Off, &[0xFF]), Ok(false));
    }

    /// The T.35 bytes of the RPU `19 11 22 33 44 55 80`, derived by hand bit by bit: the prefix,
    /// the header `37 CD 08 2`, the size 6 in 9 bits, the payload 4 bits off the byte boundary,
    /// the footer and 3 padding bits.
    const HAND: [u8; 20] = [
        0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x00, 0x37, 0xCD, 0x08, 0x20, 0xC1, 0x12, 0x23, 0x34,
        0x45, 0x58, 0x00, 0x20, 0x07,
    ];

    #[test]
    fn t35_wrapper() {
        let l = Limits::new(1 << 10);
        let payload = [0x11, 0x22, 0x33, 0x44, 0x55, 0x80];
        assert_eq!(super::t35(&payload, &l), Ok(HAND.to_vec()));
        let obu = t35_obu(&payload).unwrap();
        assert_eq!(obu, [&[4][..], &HAND, &[0x80]].concat());
        // 14 bytes more up to 255, 15 from 256 (two size groups: 00000000 1 00000000 0).
        for (n, more) in [(255, 14), (256, 15), (512, 15)] {
            let t = super::t35(&vec![0x55; n], &l).unwrap();
            assert_eq!(t.len(), n + more, "{n}");
        }
        let t = super::t35(&[0x55; 256], &l).unwrap();
        assert_eq!(t[10..12], [0x20, 0x10]);
        // Sizes outside 6..=512, and a result past the limit.
        let dv = Err(Error::Unsupported(Feature::DolbyVision));
        assert_eq!(super::t35(&[0x80; 5], &l), dv);
        assert_eq!(super::t35(&[0x80; 513], &l), dv);
        assert_eq!(
            super::t35(&payload, &Limits::new(20)),
            Err(Error::LimitExceeded)
        );
    }

    #[test]
    fn dvvc_payloads() {
        let mut level9 = [0u8; 24];
        level9[..6].copy_from_slice(&[1, 0, 0x14, 0x4D, 0x40, 0]);
        assert_eq!(dvvc(9), level9);
        assert_eq!(dvvc(1)[2..5], [0x14, 0x0D, 0x40]);
        // `dv_level` 32 sets the low bit of byte 2.
        assert_eq!(dvvc(32)[2..4], [0x15, 0x05]);
    }
}
