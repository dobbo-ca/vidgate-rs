//! The Dolby Vision sample scan of the track checks (`docs/tracks.md`), fail closed: in an HEVC
//! sample, a NAL unit of type 62 or 63 (ITU-T H.265 7.4.2.2, the types Dolby Vision carries its
//! RPU and enhancement layer in); in an AV1 sample, a metadata OBU of type ITU-T T.35 with
//! Dolby's country and provider codes (AV1 5.3 and 5.8). Each header is read where it is with
//! the crate's own reader.

use std::io::{Read, Seek};

use isobmff::Extent;

use crate::{Error, boxes};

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
}
