//! The crate's own box reader (ISO/IEC 14496-12 4.2) over any `Read + Seek`, and the table
//! parsers the sample census uses: `tkhd` (8.3.2, the track id), `stsz` and `stz2` (8.7.3),
//! `trex` (8.8.3), `tfhd` (8.8.7) and `trun` (8.8.8). It shares no code with isobmff-rs: the
//! census and the sample-entry walk compare what it reads with what isobmff-rs reads from the
//! same bytes. It reads headers and table fields where they are and keeps nothing but a 4 KiB
//! stack buffer. The timing check reads two facts with it that isobmff-rs does not give: the
//! `tkhd` duration and the `trun` flag 0x800.

use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::Error;

/// One box: its type and absolute positions in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub(crate) kind: [u8; 4],
    /// The first byte after the header.
    pub(crate) body: u64,
    /// The byte after the box.
    pub(crate) end: u64,
}

pub(crate) fn check(cancel: &AtomicBool) -> Result<(), Error> {
    if cancel.load(Ordering::Relaxed) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn io(e: std::io::Error) -> Error {
    Error::Io(e.kind())
}

/// The length of the file.
pub(crate) fn len<R: Seek>(r: &mut R) -> Result<u64, Error> {
    r.seek(SeekFrom::End(0)).map_err(io)
}

/// `N` bytes at `pos`; they must end by `end`.
pub(crate) fn bytes<R: Read + Seek, const N: usize>(
    r: &mut R,
    pos: u64,
    end: u64,
) -> Result<[u8; N], Error> {
    pos.checked_add(N as u64)
        .filter(|&e| e <= end)
        .ok_or(Error::Malformed)?;
    let mut b = [0; N];
    r.seek(SeekFrom::Start(pos)).map_err(io)?;
    r.read_exact(&mut b).map_err(io)?;
    Ok(b)
}

fn be32<R: Read + Seek>(r: &mut R, pos: u64, end: u64) -> Result<u32, Error> {
    Ok(u32::from_be_bytes(bytes(r, pos, end)?))
}

/// A big-endian field of up to 8 bytes.
fn be(field: &[u8]) -> u64 {
    field.iter().fold(0, |a, &b| (a << 8) | u64::from(b))
}

/// The position `n` bytes into the body of `h` (saturating: a read there then fails).
fn at(h: &Header, n: u64) -> u64 {
    h.body.saturating_add(n)
}

/// The header of the box at `pos`, which must end by `end`: a 32-bit size, size 1 with a
/// 64-bit largesize, or size 0 (the box runs to `end`).
pub(crate) fn header<R: Read + Seek>(r: &mut R, pos: u64, end: u64) -> Result<Header, Error> {
    let [s0, s1, s2, s3, k0, k1, k2, k3]: [u8; 8] = bytes(r, pos, end)?;
    let (size, head) = match u32::from_be_bytes([s0, s1, s2, s3]) {
        0 => (end.saturating_sub(pos), 8),
        1 => (
            u64::from_be_bytes(bytes(r, pos.saturating_add(8), end)?),
            16,
        ),
        n => (u64::from(n), 8),
    };
    if size < head {
        return Err(Error::Malformed);
    }
    let end = pos
        .checked_add(size)
        .filter(|&e| e <= end)
        .ok_or(Error::Malformed)?;
    Ok(Header {
        kind: [k0, k1, k2, k3],
        body: pos.saturating_add(head),
        end,
    })
}

/// The boxes of one level, in order. Bytes after the last box that do not hold a header are
/// [`Error::Malformed`].
pub(crate) struct Children {
    pos: u64,
    end: u64,
}

impl Children {
    pub(crate) fn of(parent: &Header) -> Self {
        Children {
            pos: parent.body,
            end: parent.end,
        }
    }

    /// The top-level boxes of a file of `len` bytes.
    pub(crate) fn file(len: u64) -> Self {
        Children { pos: 0, end: len }
    }

    pub(crate) fn next<R: Read + Seek>(
        &mut self,
        r: &mut R,
        cancel: &AtomicBool,
    ) -> Result<Option<Header>, Error> {
        if self.pos >= self.end {
            return Ok(None);
        }
        check(cancel)?;
        let h = header(r, self.pos, self.end)?;
        self.pos = h.end;
        Ok(Some(h))
    }
}

/// The first child of `parent` of type `kind`.
pub(crate) fn child<R: Read + Seek>(
    r: &mut R,
    parent: &Header,
    kind: &[u8; 4],
    cancel: &AtomicBool,
) -> Result<Option<Header>, Error> {
    let mut c = Children::of(parent);
    while let Some(h) = c.next(r, cancel)? {
        if h.kind == *kind {
            return Ok(Some(h));
        }
    }
    Ok(None)
}

/// Checks that `n` records of `rec` bytes from `pos` end by `end`.
fn fits(pos: u64, n: u64, rec: u64, end: u64) -> Result<(), Error> {
    n.checked_mul(rec)
        .and_then(|t| pos.checked_add(t))
        .filter(|&e| e <= end)
        .map(|_| ())
        .ok_or(Error::Malformed)
}

/// The sum of `value(record)` over `n` records of `rec` bytes (1 to 16) from `pos`, which must
/// end by `end`. Reads 4 KiB at a time and checks `cancel` before each read.
fn sum<R: Read + Seek>(
    r: &mut R,
    (pos, end): (u64, u64),
    n: u64,
    rec: usize,
    cancel: &AtomicBool,
    value: impl Fn(&[u8]) -> u64,
) -> Result<u64, Error> {
    fits(pos, n, rec as u64, end)?;
    let mut buf = [0u8; 4096];
    let per = buf.len().checked_div(rec).ok_or(Error::Malformed)?;
    r.seek(SeekFrom::Start(pos)).map_err(io)?;
    let (mut left, mut total) = (n, 0u64);
    while left > 0 {
        check(cancel)?;
        let k = usize::try_from(left).map_or(per, |l| l.min(per));
        let chunk = buf.get_mut(..k * rec).ok_or(Error::Malformed)?;
        r.read_exact(chunk).map_err(io)?;
        for c in chunk.chunks_exact(rec) {
            total = total.checked_add(value(c)).ok_or(Error::Malformed)?;
        }
        left = left.saturating_sub(k as u64);
    }
    Ok(total)
}

/// The track id of a `tkhd`.
pub(crate) fn tkhd_id<R: Read + Seek>(r: &mut R, h: &Header) -> Result<u32, Error> {
    let [version]: [u8; 1] = bytes(r, h.body, h.end)?;
    // version, flags, creation and modification time (32 or 64 bits each), then the id.
    let id = if version == 1 { 20 } else { 12 };
    be32(r, at(h, id), h.end)
}

/// The duration of the `tkhd` whose payload (version and flags first) is `payload`: 32 bits at
/// 20 in version 0, 64 bits at 28 in version 1.
pub(crate) fn tkhd_duration<R: Read + Seek>(
    r: &mut R,
    payload: &isobmff::Extent,
) -> Result<u64, Error> {
    let h = Header {
        kind: *b"tkhd",
        body: payload.offset,
        end: payload.end().ok_or(Error::Malformed)?,
    };
    let [version]: [u8; 1] = bytes(r, h.body, h.end)?;
    if version == 1 {
        Ok(u64::from_be_bytes(bytes(r, at(&h, 28), h.end)?))
    } else {
        Ok(u64::from(be32(r, at(&h, 20), h.end)?))
    }
}

/// Whether a `trun` of track `id` in a top-level `moof` sets flag 0x800
/// (sample_composition_time_offsets_present), with zero offsets or not. The top-level walk
/// stops at `end`, the start of the damaged tail isobmff-rs reports (`None` for no tail).
pub(crate) fn trun_cto<R: Read + Seek>(
    r: &mut R,
    id: u32,
    end: Option<u64>,
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    let end = match end {
        Some(e) => e,
        None => len(r)?,
    };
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
            let tfhd_box = child(r, &traf, b"tfhd", cancel)?.ok_or(Error::Malformed)?;
            if tfhd(r, &tfhd_box)?.0 != id {
                continue;
            }
            let mut runs = Children::of(&traf);
            while let Some(h) = runs.next(r, cancel)? {
                if h.kind == *b"trun" && be32(r, h.body, h.end)? & 0x800 != 0 {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// `stsz`: the sample count and the sum of the sample sizes.
pub(crate) fn stsz<R: Read + Seek>(
    r: &mut R,
    h: &Header,
    cancel: &AtomicBool,
) -> Result<(u64, u64), Error> {
    let size = u64::from(be32(r, at(h, 4), h.end)?);
    let n = u64::from(be32(r, at(h, 8), h.end)?);
    if size != 0 {
        return Ok((n, size.checked_mul(n).ok_or(Error::Malformed)?));
    }
    Ok((n, sum(r, (at(h, 12), h.end), n, 4, cancel, be)?))
}

/// `stz2`: the sample count and the sum of the 4, 8 or 16-bit sample sizes (4-bit: high nibble
/// first, the last low nibble of an odd count is padding).
pub(crate) fn stz2<R: Read + Seek>(
    r: &mut R,
    h: &Header,
    cancel: &AtomicBool,
) -> Result<(u64, u64), Error> {
    let [_, _, _, field]: [u8; 4] = bytes(r, at(h, 4), h.end)?;
    let n = u64::from(be32(r, at(h, 8), h.end)?);
    let pos = (at(h, 12), h.end);
    let total = match field {
        4 => {
            let nibbles = |c: &[u8]| {
                c.first()
                    .map_or(0, |&b| u64::from(b >> 4) + u64::from(b & 15))
            };
            let pairs = sum(r, pos, n / 2, 1, cancel, nibbles)?;
            if n.is_multiple_of(2) {
                pairs
            } else {
                let [last]: [u8; 1] = bytes(r, pos.0.saturating_add(n / 2), h.end)?;
                pairs
                    .checked_add(u64::from(last >> 4))
                    .ok_or(Error::Malformed)?
            }
        }
        8 => sum(r, pos, n, 1, cancel, be)?,
        16 => sum(r, pos, n, 2, cancel, be)?,
        _ => return Err(Error::Malformed),
    };
    Ok((n, total))
}

/// `trex`: the track id and its default sample size.
pub(crate) fn trex<R: Read + Seek>(r: &mut R, h: &Header) -> Result<(u32, u32), Error> {
    Ok((be32(r, at(h, 4), h.end)?, be32(r, at(h, 16), h.end)?))
}

/// `tfhd`: the track id and the default sample size when the flags carry one (0x10).
pub(crate) fn tfhd<R: Read + Seek>(r: &mut R, h: &Header) -> Result<(u32, Option<u32>), Error> {
    let flags = be32(r, h.body, h.end)? & 0xFF_FFFF;
    let id = be32(r, at(h, 4), h.end)?;
    if flags & 0x10 == 0 {
        return Ok((id, None));
    }
    // base_data_offset (0x1, 64 bits), sample_description_index (0x2) and
    // default_sample_duration (0x8) come first.
    let size = 8
        + 8 * u64::from(flags & 1)
        + 4 * u64::from((flags >> 1) & 1)
        + 4 * u64::from((flags >> 3) & 1);
    Ok((id, Some(be32(r, at(h, size), h.end)?)))
}

/// `trun`: the sample count and the sum of the sample sizes, from the run's own size field when
/// the flags carry it (0x200), else `default` (the `tfhd` or `trex` default size).
pub(crate) fn trun<R: Read + Seek>(
    r: &mut R,
    h: &Header,
    default: Option<u32>,
    cancel: &AtomicBool,
) -> Result<(u64, u64), Error> {
    let flags = be32(r, h.body, h.end)? & 0xFF_FFFF;
    let n = u64::from(be32(r, at(h, 4), h.end)?);
    // data_offset (0x1) and first_sample_flags (0x4), then per sample: duration (0x100),
    // size (0x200), flags (0x400) and composition offset (0x800), 32 bits each.
    let pos = at(
        h,
        8 + 4 * u64::from(flags & 1) + 4 * u64::from((flags >> 2) & 1),
    );
    let rec = 4 * ((flags >> 8) & 0xF).count_ones() as usize;
    if flags & 0x200 != 0 {
        let size = 4 * ((flags >> 8) & 1) as usize;
        let value = |c: &[u8]| c.get(size..size + 4).map_or(0, be);
        return Ok((n, sum(r, (pos, h.end), n, rec, cancel, value)?));
    }
    fits(pos, n, rec as u64, h.end)?;
    if n == 0 {
        return Ok((0, 0));
    }
    let size = u64::from(default.ok_or(Error::Malformed)?);
    Ok((n, size.checked_mul(n).ok_or(Error::Malformed)?))
}

/// The isobmff-rs limits of a call that may use `max_alloc` bytes: its defaults otherwise, on
/// the calling thread.
pub(crate) fn iso_limits(max_alloc: usize) -> isobmff::Limits {
    isobmff::Limits {
        max_alloc,
        max_threads: 1,
        ..isobmff::Limits::default()
    }
}

/// An isobmff-rs error as a crate error: its `max_alloc` and allocator errors are
/// [`Error::LimitExceeded`], every other error that is not cancel or I/O is
/// [`Error::Container`] with its class.
pub(crate) fn iso_err(e: isobmff::Error) -> Error {
    match e {
        isobmff::Error::LimitExceeded(isobmff::Limit::Alloc) | isobmff::Error::OutOfMemory => {
            Error::LimitExceeded
        }
        isobmff::Error::Cancelled => Error::Cancelled,
        isobmff::Error::Io(kind) => Error::Io(kind),
        e => Error::Container(e.class()),
    }
}

/// Pushes `x`, charging the growth of `v` to `budget`, the bytes left of `max_alloc`.
pub(crate) fn push<T>(v: &mut Vec<T>, x: T, budget: &mut usize) -> Result<(), Error> {
    if v.len() == v.capacity() {
        let more = v.capacity().max(4);
        let bytes = more
            .checked_mul(size_of::<T>())
            .ok_or(Error::LimitExceeded)?;
        *budget = budget.checked_sub(bytes).ok_or(Error::LimitExceeded)?;
        v.try_reserve_exact(more)
            .map_err(|_| Error::LimitExceeded)?;
    }
    v.push(x);
    Ok(())
}

/// Byte builders for the unit tests.
#[cfg(test)]
pub(crate) mod build {
    pub(crate) fn cat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    pub(crate) fn bx(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut v = u32::try_from(body.len() + 8)
            .unwrap()
            .to_be_bytes()
            .to_vec();
        v.extend_from_slice(kind);
        v.extend_from_slice(body);
        v
    }

    /// A FullBox of version 0.
    pub(crate) fn fbx(kind: &[u8; 4], flags: u32, body: &[u8]) -> Vec<u8> {
        bx(kind, &cat(&[&flags.to_be_bytes()[..], body]))
    }

    pub(crate) fn be(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_be_bytes()).collect()
    }

    /// A visual sample entry of type `kind`: the 78 fixed bytes (data_reference_index 1,
    /// 64x48), then `children`.
    pub(crate) fn entry(kind: &[u8; 4], children: &[Vec<u8>]) -> Vec<u8> {
        let mut fixed = vec![0u8; 78];
        fixed[7] = 1;
        fixed[25] = 64;
        fixed[27] = 48;
        bx(kind, &[fixed, children.concat()].concat())
    }

    /// An `mp4a` entry (only its first fields are read).
    pub(crate) fn mp4a() -> Vec<u8> {
        let mut body = vec![0u8; 28];
        body[7] = 1;
        bx(b"mp4a", &body)
    }

    /// A `trak` of track `id` with `handler`, one sample entry and the `stbl` tables.
    pub(crate) fn trak(id: u32, handler: &[u8; 4], entry: &[u8], tables: &[Vec<u8>]) -> Vec<u8> {
        let tkhd = fbx(
            b"tkhd",
            3,
            &[be(&[0, 0, id, 0, 1000]), vec![0; 60]].concat(),
        );
        let mdhd = fbx(b"mdhd", 0, &[be(&[0, 0, 1000, 0]), vec![0; 4]].concat());
        let hdlr = fbx(b"hdlr", 0, &cat(&[&[0; 4][..], handler, &[0; 13]]));
        let stsd = fbx(b"stsd", 0, &cat(&[&be(&[1])[..], entry]));
        let stbl = bx(b"stbl", &[stsd, tables.concat()].concat());
        let mdia = bx(b"mdia", &[mdhd, hdlr, bx(b"minf", &stbl)].concat());
        bx(b"trak", &[tkhd, mdia].concat())
    }

    /// `moov`: `mvhd`, then `children`.
    pub(crate) fn moov(children: &[Vec<u8>]) -> Vec<u8> {
        let mvhd = fbx(b"mvhd", 0, &[be(&[0, 0, 1000, 0]), vec![0; 80]].concat());
        bx(b"moov", &[mvhd, children.concat()].concat())
    }

    /// `ftyp` (16 bytes), then an `mdat` of `n` bytes, whose payload starts at 24.
    pub(crate) fn head(n: usize) -> Vec<u8> {
        [bx(b"ftyp", b"isom\0\0\0\0"), bx(b"mdat", &vec![7; n])].concat()
    }

    /// `mvhd` of version 0 with timescale `ts`.
    pub(crate) fn mvhd(ts: u32) -> Vec<u8> {
        fbx(b"mvhd", 0, &[be(&[0, 0, ts, 0]), vec![0; 80]].concat())
    }

    /// The media rate 1 of an `elst` entry (16.16).
    pub(crate) const RATE1: u32 = 0x1_0000;

    /// A track with timing for [`trak_timed`].
    #[derive(Clone)]
    pub(crate) struct Timed {
        pub(crate) id: u32,
        pub(crate) handler: [u8; 4],
        /// The one sample entry.
        pub(crate) entry: Vec<u8>,
        /// The `mdhd` timescale.
        pub(crate) ts: u32,
        /// `elst` entries `(segment_duration, media_time, rate)`; none writes no `edts`.
        pub(crate) edits: Vec<(u32, i32, u32)>,
        /// One `stts` delta per sample in `moov`; none for a track whose samples are in
        /// fragments.
        pub(crate) stts: Vec<u32>,
        /// One `ctts` offset per sample; `None` writes no `ctts`.
        pub(crate) ctts: Option<Vec<i32>>,
        /// The `tkhd` duration.
        pub(crate) tkhd: u32,
        /// The `mdhd` duration; `None` is the sum of `stts`.
        pub(crate) mdhd: Option<u32>,
    }

    /// A `trak` with `tkhd`, `edts`, `mdhd`, `hdlr` and `stbl`: the samples of `stts` are 1 byte
    /// each, in one chunk at 24, the payload of [`head`]'s `mdat`.
    pub(crate) fn trak_timed(t: &Timed) -> Vec<u8> {
        let n = u32::try_from(t.stts.len()).unwrap();
        let tkhd = fbx(
            b"tkhd",
            3,
            &[be(&[0, 0, t.id, 0, t.tkhd]), vec![0; 60]].concat(),
        );
        let edts = if t.edits.is_empty() {
            Vec::new()
        } else {
            let mut body = be(&[u32::try_from(t.edits.len()).unwrap()]);
            for &(sd, mt, rate) in &t.edits {
                body.extend(be(&[sd, u32::from_be_bytes(mt.to_be_bytes()), rate]));
            }
            bx(b"edts", &fbx(b"elst", 0, &body))
        };
        let dur = t.mdhd.unwrap_or_else(|| t.stts.iter().sum());
        let mdhd = fbx(b"mdhd", 0, &[be(&[0, 0, t.ts, dur]), vec![0; 4]].concat());
        let hdlr = fbx(b"hdlr", 0, &cat(&[&[0; 4][..], &t.handler, &[0; 13]]));
        let mut stts = be(&[n]);
        for &d in &t.stts {
            stts.extend(be(&[1, d]));
        }
        let mut tables = vec![
            fbx(b"stsd", 0, &cat(&[&be(&[1])[..], &t.entry])),
            fbx(b"stts", 0, &stts),
        ];
        if let Some(c) = &t.ctts {
            let mut body = be(&[u32::try_from(c.len()).unwrap()]);
            for &o in c {
                body.extend(be(&[1, u32::from_be_bytes(o.to_be_bytes())]));
            }
            tables.push(fbx(b"ctts", 0, &body));
        }
        let (stsc, stco) = if n == 0 {
            (be(&[0]), be(&[0]))
        } else {
            (be(&[1, 1, n, 1]), be(&[1, 24]))
        };
        tables.push(fbx(b"stsc", 0, &stsc));
        tables.push(fbx(b"stsz", 0, &be(&[1, n])));
        tables.push(fbx(b"stco", 0, &stco));
        let stbl = bx(b"stbl", &tables.concat());
        let mdia = bx(b"mdia", &[mdhd, hdlr, bx(b"minf", &stbl)].concat());
        bx(b"trak", &[tkhd, edts, mdia].concat())
    }

    /// `mvex` with a `trex` of no defaults for each track id.
    pub(crate) fn mvex(ids: &[u32]) -> Vec<u8> {
        let trex: Vec<Vec<u8>> = ids
            .iter()
            .map(|&id| fbx(b"trex", 0, &be(&[id, 1, 0, 0, 0])))
            .collect();
        bx(b"mvex", &trex.concat())
    }

    /// A `moof` with one `traf` of track `id` (`default-base-is-moof`, a version 1 `tfdt` of
    /// `start`, one `trun` with `flags` plus a data offset, and the per-sample `recs`), then
    /// its `mdat` of `n` samples of 1 byte.
    pub(crate) fn frag(id: u32, start: u64, flags: u32, recs: &[u32], n: u32) -> Vec<u8> {
        let moof = |offset: u32| {
            let tfhd = fbx(b"tfhd", 0x2_0000, &be(&[id]));
            let tfdt = fbx(b"tfdt", 0x0100_0000, &start.to_be_bytes());
            let trun = fbx(b"trun", flags | 1, &[be(&[n, offset]), be(recs)].concat());
            let traf = bx(b"traf", &[tfhd, tfdt, trun].concat());
            bx(b"moof", &[fbx(b"mfhd", 0, &be(&[id])), traf].concat())
        };
        let len = u32::try_from(moof(0).len()).unwrap();
        [moof(len + 8), bx(b"mdat", &vec![1; n as usize])].concat()
    }
}

#[cfg(test)]
mod tests {
    use super::build::be;
    use super::build::*;
    use super::*;
    use std::io::Cursor;

    static GO: AtomicBool = AtomicBool::new(false);

    fn first(f: &[u8]) -> Result<Header, Error> {
        header(&mut Cursor::new(f), 0, f.len() as u64)
    }

    #[test]
    fn header_sizes() {
        // Size 0 runs to the end of the parent.
        let f = cat(&[&0u32.to_be_bytes()[..], b"mdat", &[1; 20]]);
        let h = first(&f).unwrap();
        assert_eq!((h.kind, h.body, h.end), (*b"mdat", 8, 28));
        // Size 1: the 64-bit largesize follows the type.
        let f = cat(&[
            &1u32.to_be_bytes()[..],
            b"free",
            &20u64.to_be_bytes(),
            &[0; 6],
        ]);
        let h = first(&f).unwrap();
        assert_eq!((h.kind, h.body, h.end), (*b"free", 16, 20));
        // A largesize below its 16-byte header, a size past the parent, a size below 8, fewer
        // than 8 bytes for a header.
        let f = cat(&[&1u32.to_be_bytes()[..], b"free", &12u64.to_be_bytes()]);
        assert_eq!(first(&f), Err(Error::Malformed));
        let f = cat(&[&40u32.to_be_bytes()[..], b"free", &[0; 8]]);
        assert_eq!(first(&f), Err(Error::Malformed));
        let f = cat(&[&4u32.to_be_bytes()[..], b"free", &[0; 8]]);
        assert_eq!(first(&f), Err(Error::Malformed));
        assert_eq!(first(&[0, 0, 0, 8, b'f']), Err(Error::Malformed));
        // A size past its parent inside a container.
        let f = bx(b"moov", &cat(&[&16u32.to_be_bytes()[..], b"trak"]));
        let mut r = Cursor::new(&f);
        let moov = first(&f).unwrap();
        assert_eq!(Children::of(&moov).next(&mut r, &GO), Err(Error::Malformed));
        // Four bytes left after the last child (a QuickTime terminator) are not a header.
        let f = bx(b"moov", &[bx(b"free", &[]), vec![0; 4]].concat());
        let mut r = Cursor::new(&f);
        let mut c = Children::of(&first(&f).unwrap());
        assert_eq!(c.next(&mut r, &GO).unwrap().unwrap().kind, *b"free");
        assert_eq!(c.next(&mut r, &GO), Err(Error::Malformed));
        let cancel = AtomicBool::new(true);
        assert_eq!(
            Children::file(f.len() as u64).next(&mut Cursor::new(&f), &cancel),
            Err(Error::Cancelled)
        );
    }

    fn table(f: &[u8]) -> (Cursor<&[u8]>, Header) {
        let h = first(f).unwrap();
        (Cursor::new(f), h)
    }

    #[test]
    fn sample_size_tables() {
        let f = fbx(b"stsz", 0, &be(&[0, 3, 10, 11, 12]));
        let (mut r, h) = table(&f);
        assert_eq!(stsz(&mut r, &h, &GO), Ok((3, 33)));
        let f = fbx(b"stsz", 0, &be(&[7, 5]));
        let (mut r, h) = table(&f);
        assert_eq!(stsz(&mut r, &h, &GO), Ok((5, 35)));
        // A count the table does not hold.
        let f = fbx(b"stsz", 0, &be(&[0, 4, 10, 11, 12]));
        let (mut r, h) = table(&f);
        assert_eq!(stsz(&mut r, &h, &GO), Err(Error::Malformed));
        let f = fbx(b"stsz", 0, &be(&[0, u32::MAX]));
        let (mut r, h) = table(&f);
        assert_eq!(stsz(&mut r, &h, &GO), Err(Error::Malformed));
        // Over 4 KiB of entries: two reads.
        let sizes: Vec<u32> = (0..3000).collect();
        let f = fbx(b"stsz", 0, &[be(&[0, 3000]), be(&sizes)].concat());
        let (mut r, h) = table(&f);
        assert_eq!(stsz(&mut r, &h, &GO), Ok((3000, 2999 * 3000 / 2)));
        let cancel = AtomicBool::new(true);
        assert_eq!(stsz(&mut r, &h, &cancel), Err(Error::Cancelled));
        // stz2: 4 bits (odd count, padding nibble ignored), 8 and 16 bits, a bad field size.
        let f = fbx(b"stz2", 0, &cat(&[&be(&[4, 3])[..], &[0x12, 0x3F]]));
        let (mut r, h) = table(&f);
        assert_eq!(stz2(&mut r, &h, &GO), Ok((3, 6)));
        let f = fbx(b"stz2", 0, &cat(&[&be(&[8, 2])[..], &[200, 100]]));
        let (mut r, h) = table(&f);
        assert_eq!(stz2(&mut r, &h, &GO), Ok((2, 300)));
        let f = fbx(b"stz2", 0, &cat(&[&be(&[16, 2])[..], &[1, 0, 0, 2]]));
        let (mut r, h) = table(&f);
        assert_eq!(stz2(&mut r, &h, &GO), Ok((2, 258)));
        let f = fbx(b"stz2", 0, &cat(&[&be(&[16, 3])[..], &[1, 0, 0, 2]]));
        let (mut r, h) = table(&f);
        assert_eq!(stz2(&mut r, &h, &GO), Err(Error::Malformed));
        let f = fbx(b"stz2", 0, &cat(&[&be(&[12, 1])[..], &[1, 0]]));
        let (mut r, h) = table(&f);
        assert_eq!(stz2(&mut r, &h, &GO), Err(Error::Malformed));
    }

    #[test]
    fn track_id_by_tkhd_version() {
        // Version 0: 32-bit times, the id at 12.
        let f = fbx(b"tkhd", 3, &be(&[0, 0, 7, 0, 1000]));
        let (mut r, h) = table(&f);
        assert_eq!(tkhd_id(&mut r, &h), Ok(7));
        // Version 1: 64-bit creation and modification times, the id at 20.
        let f = fbx(b"tkhd", 0x0100_0003, &be(&[0, 1, 0, 2, 9, 0, 0, 0, 1000]));
        let (mut r, h) = table(&f);
        assert_eq!(tkhd_id(&mut r, &h), Ok(9));
        // Version 1 that ends before the id.
        let f = fbx(b"tkhd", 0x0100_0003, &be(&[0, 1, 0, 2]));
        let (mut r, h) = table(&f);
        assert_eq!(tkhd_id(&mut r, &h), Err(Error::Malformed));
    }

    #[test]
    fn fragment_tables() {
        let f = fbx(b"trex", 0, &be(&[5, 1, 100, 9, 0]));
        let (mut r, h) = table(&f);
        assert_eq!(trex(&mut r, &h), Ok((5, 9)));
        // tfhd with base_data_offset, sample_description_index, duration, size and flags.
        let f = fbx(b"tfhd", 0x3B, &be(&[5, 0, 64, 1, 100, 9, 0]));
        let (mut r, h) = table(&f);
        assert_eq!(tfhd(&mut r, &h), Ok((5, Some(9))));
        let f = fbx(b"tfhd", 0x2_0000, &be(&[5]));
        let (mut r, h) = table(&f);
        assert_eq!(tfhd(&mut r, &h), Ok((5, None)));
        // trun with data_offset, first_sample_flags, duration, size and composition offset.
        let f = fbx(b"trun", 0xB05, &be(&[2, 8, 0, 100, 5, 0, 100, 6, 0]));
        let (mut r, h) = table(&f);
        assert_eq!(trun(&mut r, &h, None, &GO), Ok((2, 11)));
        // No size field: the default.
        let f = fbx(b"trun", 0x101, &be(&[3, 8, 100, 100, 100]));
        let (mut r, h) = table(&f);
        assert_eq!(trun(&mut r, &h, Some(7), &GO), Ok((3, 21)));
        assert_eq!(trun(&mut r, &h, None, &GO), Err(Error::Malformed));
        // A count the run does not hold, with and without the size field.
        let f = fbx(b"trun", 0x200, &be(&[3, 5, 6]));
        let (mut r, h) = table(&f);
        assert_eq!(trun(&mut r, &h, None, &GO), Err(Error::Malformed));
        let f = fbx(b"trun", 0x100, &be(&[3, 100, 100]));
        let (mut r, h) = table(&f);
        assert_eq!(trun(&mut r, &h, Some(7), &GO), Err(Error::Malformed));
    }

    #[test]
    fn budget_is_charged() {
        let mut v: Vec<u64> = Vec::new();
        let mut budget = 32;
        push(&mut v, 1, &mut budget).unwrap();
        assert_eq!(budget, 0);
        for x in 2..=4 {
            push(&mut v, x, &mut budget).unwrap();
        }
        assert_eq!(push(&mut v, 5, &mut budget), Err(Error::LimitExceeded));
    }
}
