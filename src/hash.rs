//! The decoded picture hash of a source picture (H.265 D.2.20 and D.3.19), computed by this
//! crate over the uncropped decoded picture, for the `reference.source_hash` check
//! (`docs/reference.md`). The picture data of a component is its samples in raster order, each
//! as one byte, or as two bytes, low byte first, when the component's bit depth is above 8.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::md5::Md5;
use crate::{Error, Feature};

/// The `hash_type` of a decoded picture hash SEI message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// 0: MD5 (RFC 1321), 16 bytes per component.
    Md5,
    /// 1: CRC-16 of D.3.19, 2 bytes per component.
    Crc,
    /// 2: the checksum of D.3.19, 4 bytes per component.
    Checksum,
}

impl Kind {
    fn len(self) -> usize {
        match self {
            Kind::Md5 => 16,
            Kind::Crc => 2,
            Kind::Checksum => 4,
        }
    }
}

/// A parsed decoded picture hash: the expected value of each of the three components, in the
/// first [`Kind`] length bytes of each entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PictureHash {
    pub(crate) kind: Kind,
    pub(crate) values: [[u8; 16]; 3],
}

/// Parses a `decoded_picture_hash` payload (D.2.20) of a 4:2:0 picture: `hash_type`, then the
/// value of each of the three components.
///
/// Errors: [`Error::Unsupported`]`(`[`Feature::Sei`]`)` for a reserved `hash_type` (above 2): a
/// hash the crate cannot check is not a hash that passed. [`Error::Malformed`] for an empty
/// payload or one that is not exactly `1 + 3 * n` bytes.
pub(crate) fn parse(payload: &[u8]) -> Result<PictureHash, Error> {
    let (&hash_type, rest) = payload.split_first().ok_or(Error::Malformed)?;
    let kind = match hash_type {
        0 => Kind::Md5,
        1 => Kind::Crc,
        2 => Kind::Checksum,
        _ => return Err(Error::Unsupported(Feature::Sei)),
    };
    let n = kind.len();
    if rest.len() != 3 * n {
        return Err(Error::Malformed);
    }
    let mut values = [[0u8; 16]; 3];
    for (v, c) in values.iter_mut().zip(rest.chunks_exact(n)) {
        for (d, &b) in v.iter_mut().zip(c) {
            *d = b;
        }
    }
    Ok(PictureHash { kind, values })
}

/// The samples of one plane.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Samples<'a> {
    /// 8-bit samples.
    U8(&'a [u8]),
    /// Samples of 9 to 16 bits.
    U16(&'a [u16]),
}

/// One plane of the uncropped decoded picture: `height` rows of `width` samples, row `y`
/// starting at sample `y * stride`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Plane<'a> {
    pub(crate) samples: Samples<'a>,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) stride: usize,
    /// The component's bit depth, 8 to 16.
    pub(crate) depth: u8,
}

/// Whether the picture's Y, Cb and Cr planes match `hash`.
///
/// Memory: a 1 KiB stack buffer and the digest state; nothing is allocated. The cancel flag is
/// read before each row.
///
/// Errors: [`Error::Cancelled`]; [`Error::SizeMismatch`] when a plane's samples do not hold
/// `height` rows of `width` at `stride`, the stride is below the width, or the depth is outside
/// 8..=16 (8 for 8-bit samples).
pub(crate) fn check(
    hash: &PictureHash,
    planes: &[Plane<'_>; 3],
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    for (plane, want) in planes.iter().zip(&hash.values) {
        let n = hash.kind.len();
        let got: [u8; 16] = match hash.kind {
            Kind::Md5 => {
                let mut md5 = Md5::new();
                bytes(plane, cancel, |b| md5.update(b))?;
                md5.finish()
            }
            Kind::Crc => {
                let mut crc = CRC_INIT;
                bytes(plane, cancel, |b| crc = crc_update(crc, b))?;
                widen(&crc.to_be_bytes())
            }
            Kind::Checksum => widen(&checksum(plane, cancel)?.to_be_bytes()),
        };
        if got.get(..n) != want.get(..n) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn widen(b: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (d, &s) in out.iter_mut().zip(b) {
        *d = s;
    }
    out
}

/// One row of a plane.
enum Row<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
}

/// Calls `f(y, row)` for each row. The cancel flag is read before each row.
fn rows<'a>(
    p: &Plane<'a>,
    cancel: &AtomicBool,
    mut f: impl FnMut(usize, Row<'a>),
) -> Result<(), Error> {
    let max_depth = if matches!(p.samples, Samples::U8(_)) {
        8
    } else {
        16
    };
    if !(8..=max_depth).contains(&p.depth) || p.stride < p.width {
        return Err(Error::SizeMismatch);
    }
    for y in 0..p.height {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let start = y.checked_mul(p.stride).ok_or(Error::SizeMismatch)?;
        let end = start.checked_add(p.width).ok_or(Error::SizeMismatch)?;
        let row = match p.samples {
            Samples::U8(s) => s.get(start..end).map(Row::U8),
            Samples::U16(s) => s.get(start..end).map(Row::U16),
        };
        f(y, row.ok_or(Error::SizeMismatch)?);
    }
    Ok(())
}

/// Feeds the picture data of the plane (D.3.19) to `sink`, in pieces.
fn bytes(p: &Plane<'_>, cancel: &AtomicBool, mut sink: impl FnMut(&[u8])) -> Result<(), Error> {
    let wide = p.depth > 8;
    let mut buf = [0u8; 1024];
    rows(p, cancel, |_, row| match row {
        Row::U8(r) => sink(r),
        Row::U16(r) => {
            let per = if wide { 2 } else { 1 };
            for chunk in r.chunks(buf.len() / per) {
                let mut n = 0;
                for &s in chunk {
                    let [lo, hi] = s.to_le_bytes();
                    if let Some(d) = buf.get_mut(n) {
                        *d = lo;
                    }
                    n += 1;
                    if wide {
                        if let Some(d) = buf.get_mut(n) {
                            *d = hi;
                        }
                        n += 1;
                    }
                }
                sink(buf.get(..n).unwrap_or(&[]));
            }
        }
    })
}

/// The D.3.19 CRC starts its register at 0xFFFF and shifts in the picture data followed by two
/// zero bytes (an augmented CRC, MSB first, polynomial 0x1021). The same value comes from the
/// direct table form with the register at 0x1D0F and no augmentation (CRC-16/AUG-CCITT, check
/// value 0xE5CC); the test `crc_matches_spec` checks the two forms against each other.
const CRC_INIT: u16 = 0x1D0F;

const CRC_TABLE: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ 0x1021
            } else {
                c << 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

fn crc_update(crc: u16, data: &[u8]) -> u16 {
    data.iter().fold(crc, |c, &b| {
        (c << 8) ^ CRC_TABLE[usize::from((c >> 8) as u8 ^ b)]
    })
}

/// The D.3.19 checksum: each picture data byte XOR a mask of its sample's position, summed
/// modulo 2^32.
fn checksum(p: &Plane<'_>, cancel: &AtomicBool) -> Result<u32, Error> {
    let wide = p.depth > 8;
    let mut sum = 0u32;
    rows(p, cancel, |y, row| {
        let mut add = |x: usize, s: u16| {
            let mask = ((x & 0xff) ^ (y & 0xff) ^ (x >> 8) ^ (y >> 8)) as u32;
            sum = sum.wrapping_add(u32::from(s & 0xff) ^ mask);
            if wide {
                sum = sum.wrapping_add(u32::from(s >> 8) ^ mask);
            }
        };
        match row {
            Row::U8(r) => r
                .iter()
                .enumerate()
                .for_each(|(x, &s)| add(x, u16::from(s))),
            Row::U16(r) => r.iter().enumerate().for_each(|(x, &s)| add(x, s)),
        }
    })?;
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    static GO: AtomicBool = AtomicBool::new(false);

    /// The CRC of D.3.19 exactly as the spec writes it, bit by bit.
    fn spec_crc(data: &[u8]) -> u16 {
        let mut crc: u32 = 0xFFFF;
        let mut aug = data.to_vec();
        aug.extend([0, 0]);
        for bit in 0..aug.len() * 8 {
            let byte = aug[bit >> 3];
            let msb = (crc >> 15) & 1;
            let v = u32::from(byte >> (7 - (bit & 7))) & 1;
            crc = (((crc << 1) + v) & 0xFFFF) ^ (msb * 0x1021);
        }
        crc as u16
    }

    #[test]
    fn crc_matches_spec() {
        assert_eq!(spec_crc(b"123456789"), 0xE5CC);
        assert_eq!(crc_update(CRC_INIT, b"123456789"), 0xE5CC);
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 131 + 7) as u8).collect();
        for len in [0, 1, 2, 3, 64, 999, 1000] {
            assert_eq!(
                crc_update(CRC_INIT, &data[..len]),
                spec_crc(&data[..len]),
                "{len}"
            );
        }
    }

    /// A 4:2:0 picture of `w` x `h` with a pattern, at `depth`.
    fn picture(w: usize, h: usize, depth: u8) -> [Vec<u16>; 3] {
        let max = (1u32 << depth) - 1;
        let sample = |i: usize, seed: u32| {
            let v = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
            ((v >> 7) & max) as u16
        };
        let plane = |pw: usize, ph: usize, seed: u32| -> Vec<u16> {
            (0..pw * ph).map(|i| sample(i, seed)).collect()
        };
        [
            plane(w, h, 1),
            plane(w / 2, h / 2, 2),
            plane(w / 2, h / 2, 3),
        ]
    }

    fn planes(p: &[Vec<u16>; 3], w: usize, h: usize, depth: u8) -> [Plane<'_>; 3] {
        let sizes = [(w, h), (w / 2, h / 2), (w / 2, h / 2)];
        std::array::from_fn(|c| Plane {
            samples: Samples::U16(&p[c]),
            width: sizes[c].0,
            height: sizes[c].1,
            stride: sizes[c].0,
            depth,
        })
    }

    /// The expected payload, computed the plain way: the picture data bytes in full, then the
    /// digest.
    fn payload(p: &[Vec<u16>; 3], w: usize, depth: u8, hash_type: u8) -> Vec<u8> {
        let mut out = vec![hash_type];
        for (c, plane) in p.iter().enumerate() {
            let pw = if c == 0 { w } else { w / 2 };
            let mut data = Vec::new();
            for &s in plane {
                data.push(s as u8);
                if depth > 8 {
                    data.push((s >> 8) as u8);
                }
            }
            match hash_type {
                0 => {
                    let mut m = Md5::new();
                    m.update(&data);
                    out.extend(m.finish());
                }
                1 => out.extend(spec_crc(&data).to_be_bytes()),
                _ => {
                    let step = if depth > 8 { 2 } else { 1 };
                    let mut sum = 0u32;
                    for (i, b) in data.iter().enumerate() {
                        let (x, y) = ((i / step) % pw, (i / step) / pw);
                        let mask = ((x & 0xff) ^ (y & 0xff) ^ (x >> 8) ^ (y >> 8)) as u32;
                        sum = sum.wrapping_add(u32::from(*b) ^ mask);
                    }
                    out.extend(sum.to_be_bytes());
                }
            }
        }
        out
    }

    #[test]
    fn every_type_and_depth() {
        // 300 x 520: positions above 255 use the high bits of the checksum mask in x and y.
        let (w, h) = (300, 520);
        for depth in [8, 10] {
            let p = picture(w, h, depth);
            for hash_type in 0..3 {
                let mut pay = payload(&p, w, depth, hash_type);
                let hash = parse(&pay).unwrap();
                assert!(check(&hash, &planes(&p, w, h, depth), &GO).unwrap());
                // One bit of the Cr value changed.
                *pay.last_mut().unwrap() ^= 1;
                let hash = parse(&pay).unwrap();
                assert!(!check(&hash, &planes(&p, w, h, depth), &GO).unwrap());
            }
        }
    }

    #[test]
    fn one_sample_changed() {
        let (w, h) = (64, 16);
        let mut p = picture(w, h, 10);
        let pay = payload(&p, w, 10, 0);
        p[1][77] ^= 0x100; // the high byte of one Cb sample
        let hash = parse(&pay).unwrap();
        assert!(!check(&hash, &planes(&p, w, h, 10), &GO).unwrap());
    }

    #[test]
    fn eight_bit_samples_and_stride() {
        let (w, h) = (40, 8);
        let p = picture(w, h, 8);
        // The same picture as u8 rows inside a wider buffer.
        let padded: Vec<Vec<u8>> = p
            .iter()
            .enumerate()
            .map(|(c, plane)| {
                let pw = if c == 0 { w } else { w / 2 };
                plane
                    .chunks(pw)
                    .flat_map(|r| r.iter().map(|&s| s as u8).chain([0xAA; 5]))
                    .collect()
            })
            .collect();
        let sizes = [(w, h), (w / 2, h / 2), (w / 2, h / 2)];
        let planes: [Plane<'_>; 3] = std::array::from_fn(|c| Plane {
            samples: Samples::U8(&padded[c]),
            width: sizes[c].0,
            height: sizes[c].1,
            stride: sizes[c].0 + 5,
            depth: 8,
        });
        for hash_type in 0..3 {
            let pay = payload(&p, w, 8, hash_type);
            assert!(check(&parse(&pay).unwrap(), &planes, &GO).unwrap());
        }
    }

    #[test]
    fn payload_rules() {
        assert_eq!(parse(&[]), Err(Error::Malformed));
        assert_eq!(parse(&[3; 49]), Err(Error::Unsupported(Feature::Sei)));
        assert_eq!(parse(&[255]), Err(Error::Unsupported(Feature::Sei)));
        // One component only (a 4:0:0 payload), and one byte short or long.
        assert_eq!(parse(&[0; 17]), Err(Error::Malformed));
        assert_eq!(parse(&[0; 48]), Err(Error::Malformed));
        assert_eq!(parse(&[0; 50]), Err(Error::Malformed));
        assert_eq!(parse(&[1, 0, 0, 0]), Err(Error::Malformed));
        assert_eq!(parse(&[2; 12]), Err(Error::Malformed));
        assert_eq!(parse(&[0; 49]).unwrap().kind, Kind::Md5);
        assert_eq!(parse(&[1; 7]).unwrap().kind, Kind::Crc);
        let h = parse(&[2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
        assert_eq!(h.kind, Kind::Checksum);
        assert_eq!(&h.values[2][..4], &[9, 10, 11, 12]);
    }

    #[test]
    fn bad_planes_and_cancel() {
        let (w, h) = (16, 4);
        let p = picture(w, h, 10);
        let hash = parse(&payload(&p, w, 10, 0)).unwrap();
        let mut bad = planes(&p, w, h, 10);
        bad[0].height = h + 1;
        assert_eq!(check(&hash, &bad, &GO), Err(Error::SizeMismatch));
        let bytes = [0u8; 64];
        let mut wrong = planes(&p, w, h, 10);
        wrong[0].samples = Samples::U8(&bytes);
        assert_eq!(check(&hash, &wrong, &GO), Err(Error::SizeMismatch));
        let mut narrow = planes(&p, w, h, 10);
        narrow[1].stride = w / 2 - 1;
        assert_eq!(check(&hash, &narrow, &GO), Err(Error::SizeMismatch));
        for depth in [7, 17] {
            let mut deep = planes(&p, w, h, 10);
            deep[2].depth = depth;
            assert_eq!(check(&hash, &deep, &GO), Err(Error::SizeMismatch));
        }
        let stop = AtomicBool::new(true);
        assert_eq!(
            check(&hash, &planes(&p, w, h, 10), &stop),
            Err(Error::Cancelled)
        );
    }
}
