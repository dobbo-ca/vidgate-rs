//! The crate's own box reader (ISO/IEC 14496-12 4.2) over any `Read + Seek`, and the table
//! parsers the sample census uses: `tkhd` (8.3.2, the track id), `stsz` and `stz2` (8.7.3),
//! `trex` (8.8.3), `tfhd` (8.8.7) and `trun` (8.8.8). It shares no code with isobmff-rs: the
//! census and the sample-entry walk compare what it reads with what isobmff-rs reads from the
//! same bytes. It reads headers and table fields where they are and keeps nothing but a 4 KiB
//! stack buffer. The timing check reads two facts with it that isobmff-rs does not give: the
//! `tkhd` duration and the `trun` flag 0x800. The track checks read the `tkhd`, `mdhd` and
//! `mvhd` fields (8.3.2, 8.4.2, 8.2.2), `mehd` (8.8.2), `sidx` (8.16.3) and `sbgp` (8.9.2) with
//! it, and compare byte ranges of two files 4 KiB at a time.

use std::cell::RefCell;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, Ordering};

use isobmff::Extent;

use crate::Error;

/// One box: its type and absolute positions in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub(crate) kind: [u8; 4],
    /// The first byte of the box.
    pub(crate) start: u64,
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
        start: pos,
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
        start: payload.offset,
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

/// The fields of a `tkhd`, `mdhd` or `mvhd` payload (version and flags first), version 0 or 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Times {
    /// The 24 flag bits.
    pub(crate) flags: u32,
    pub(crate) created: u64,
    pub(crate) modified: u64,
    /// The bytes between the modification time and the duration.
    pub(crate) mid: Extent,
    pub(crate) duration: u64,
    /// The bytes after the duration, to the end of the payload.
    pub(crate) tail: Extent,
}

/// The [`Times`] of the payload `payload`, which has `pre` bytes between the modification time
/// and the duration (8 in `tkhd`: `track_ID` and a reserved word; 4 in `mdhd` and `mvhd`: the
/// timescale). The times and the duration are 32 bits in version 0 and 64 bits in version 1.
pub(crate) fn timed<R: Read + Seek>(r: &mut R, payload: &Extent, pre: u64) -> Result<Times, Error> {
    let end = payload.end().ok_or(Error::Malformed)?;
    let word = be32(r, payload.offset, end)?;
    let wide = match word >> 24 {
        0 => 4,
        1 => 8,
        _ => return Err(Error::Malformed),
    };
    let created = time(r, payload.offset.saturating_add(4), wide, end)?;
    let modified = time(r, payload.offset.saturating_add(4 + wide), wide, end)?;
    let mid = payload.offset.saturating_add(4 + 2 * wide);
    let at = mid.saturating_add(pre);
    let duration = time(r, at, wide, end)?;
    // The duration ended by `end`.
    let rest = at.saturating_add(wide);
    Ok(Times {
        flags: word & 0xFF_FFFF,
        created,
        modified,
        mid: Extent {
            offset: mid,
            length: pre,
        },
        duration,
        tail: Extent {
            offset: rest,
            length: end.saturating_sub(rest),
        },
    })
}

/// A time field at `pos` of `wide` bytes (4 or 8).
fn time<R: Read + Seek>(r: &mut R, pos: u64, wide: u64, end: u64) -> Result<u64, Error> {
    if wide == 8 {
        Ok(u64::from_be_bytes(bytes(r, pos, end)?))
    } else {
        Ok(u64::from(be32(r, pos, end)?))
    }
}

/// The `fragment_duration` of the first `moov/mvex/mehd` among the top-level boxes before `end`,
/// version 0 or 1; `None` without one.
pub(crate) fn mehd<R: Read + Seek>(
    r: &mut R,
    end: u64,
    cancel: &AtomicBool,
) -> Result<Option<u64>, Error> {
    let mut top = Children::file(end);
    while let Some(moov) = top.next(r, cancel)? {
        if moov.kind != *b"moov" {
            continue;
        }
        let Some(mvex) = child(r, &moov, b"mvex", cancel)? else {
            return Ok(None);
        };
        let Some(h) = child(r, &mvex, b"mehd", cancel)? else {
            return Ok(None);
        };
        let [version]: [u8; 1] = bytes(r, h.body, h.end)?;
        return match version {
            0 => time(r, at(&h, 4), 4, h.end).map(Some),
            1 => time(r, at(&h, 4), 8, h.end).map(Some),
            _ => Err(Error::Malformed),
        };
    }
    Ok(None)
}

/// A `sidx` (8.16.3) up to its references.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sidx {
    pub(crate) version: u8,
    pub(crate) reference_id: u32,
    pub(crate) timescale: u32,
    pub(crate) ept: u64,
    pub(crate) first_offset: u64,
    pub(crate) count: u16,
    /// The first reference.
    pub(crate) refs: u64,
}

/// The `sidx` `h`: 32-bit times in version 0, 64-bit otherwise. The references must fit the box.
pub(crate) fn sidx<R: Read + Seek>(r: &mut R, h: &Header) -> Result<Sidx, Error> {
    let [version]: [u8; 1] = bytes(r, h.body, h.end)?;
    let reference_id = be32(r, at(h, 4), h.end)?;
    let timescale = be32(r, at(h, 8), h.end)?;
    let wide = if version == 0 { 4 } else { 8 };
    let ept = time(r, at(h, 12), wide, h.end)?;
    let first_offset = time(r, at(h, 12 + wide), wide, h.end)?;
    let pos = at(h, 12 + 2 * wide);
    let [_, _, c0, c1]: [u8; 4] = bytes(r, pos, h.end)?;
    let count = u16::from_be_bytes([c0, c1]);
    let refs = pos.saturating_add(4);
    fits(refs, u64::from(count), 12, h.end)?;
    Ok(Sidx {
        version,
        reference_id,
        timescale,
        ept,
        first_offset,
        count,
        refs,
    })
}

/// The `sidx` reference at `pos`, which must end by `end`: `reference_type`,
/// `referenced_size`, `subsegment_duration` and the SAP word (`starts_with_SAP`, `SAP_type`,
/// `SAP_delta_time`).
pub(crate) fn sidx_ref<R: Read + Seek>(
    r: &mut R,
    pos: u64,
    end: u64,
) -> Result<(bool, u32, u32, u32), Error> {
    let [s0, s1, s2, s3, d0, d1, d2, d3, a0, a1, a2, a3]: [u8; 12] = bytes(r, pos, end)?;
    let size = u32::from_be_bytes([s0, s1, s2, s3]);
    Ok((
        size >> 31 == 1,
        size & 0x7FFF_FFFF,
        u32::from_be_bytes([d0, d1, d2, d3]),
        u32::from_be_bytes([a0, a1, a2, a3]),
    ))
}

/// An `sbgp` (8.9.2) up to its entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sbgp {
    /// `grouping_type`, and `grouping_type_parameter` in version 1.
    pub(crate) key: ([u8; 4], Option<u32>),
    pub(crate) count: u32,
    /// The first entry.
    pub(crate) at: u64,
}

/// The `sbgp` `h`, version 0 or 1. The entries must fit the box.
pub(crate) fn sbgp<R: Read + Seek>(r: &mut R, h: &Header) -> Result<Sbgp, Error> {
    let [version]: [u8; 1] = bytes(r, h.body, h.end)?;
    let kind: [u8; 4] = bytes(r, at(h, 4), h.end)?;
    let (param, pos) = match version {
        0 => (None, at(h, 8)),
        1 => (Some(be32(r, at(h, 8), h.end)?), at(h, 12)),
        _ => return Err(Error::Malformed),
    };
    let count = be32(r, pos, h.end)?;
    let at = pos.saturating_add(4);
    fits(at, u64::from(count), 8, h.end)?;
    Ok(Sbgp {
        key: (kind, param),
        count,
        at,
    })
}

/// The `sbgp` entry at `pos`, which must end by `end`: `sample_count` and
/// `group_description_index`.
pub(crate) fn run<R: Read + Seek>(r: &mut R, pos: u64, end: u64) -> Result<(u32, u32), Error> {
    let [c0, c1, c2, c3, i0, i1, i2, i3]: [u8; 8] = bytes(r, pos, end)?;
    Ok((
        u32::from_be_bytes([c0, c1, c2, c3]),
        u32::from_be_bytes([i0, i1, i2, i3]),
    ))
}

/// Whether the bytes `a` of `ra` equal the bytes `b` of `rb`: the lengths, then 4 KiB at a time
/// into two stack buffers, `cancel` checked before each piece.
pub(crate) fn same<A: Read + Seek, B: Read + Seek>(
    ra: &mut A,
    a: Extent,
    rb: &mut B,
    b: Extent,
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    if a.length != b.length {
        return Ok(false);
    }
    let (mut x, mut y) = ([0u8; 4096], [0u8; 4096]);
    let mut done = 0u64;
    while done < a.length {
        check(cancel)?;
        let n = usize::try_from(a.length.saturating_sub(done)).map_or(4096, |n| n.min(4096));
        let (px, py) = (
            x.get_mut(..n).ok_or(Error::Malformed)?,
            y.get_mut(..n).ok_or(Error::Malformed)?,
        );
        ra.seek(SeekFrom::Start(a.offset.saturating_add(done)))
            .map_err(io)?;
        ra.read_exact(px).map_err(io)?;
        rb.seek(SeekFrom::Start(b.offset.saturating_add(done)))
            .map_err(io)?;
        rb.read_exact(py).map_err(io)?;
        if *px != *py {
            return Ok(false);
        }
        done = done.saturating_add(n as u64);
    }
    Ok(true)
}

/// A reader shared by an isobmff-rs sample walk and the crate's own reads between its steps.
/// Every call borrows the cell for that call only, and every read of both readers seeks first.
pub(crate) struct Shared<'a, R>(pub(crate) &'a RefCell<R>);

fn busy() -> std::io::Error {
    std::io::Error::from(std::io::ErrorKind::ResourceBusy)
}

impl<R: Read> Read for Shared<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.try_borrow_mut().map_err(|_| busy())?.read(buf)
    }
}

impl<R: Seek> Seek for Shared<'_, R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.try_borrow_mut().map_err(|_| busy())?.seek(pos)
    }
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

    /// A descriptor of `tag` around `body` (a size of one byte, so `body` is under 128 bytes).
    fn descr(tag: u8, body: &[u8]) -> Vec<u8> {
        let size = u8::try_from(body.len()).unwrap();
        cat(&[&[tag, size][..], body])
    }

    /// An `esds` whose `AudioSpecificConfig` is `asc`.
    pub(crate) fn esds_asc(asc: &[u8]) -> Vec<u8> {
        let fixed = [0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let dsi = descr(5, asc);
        let config = descr(4, &cat(&[&fixed[..], &dsi[..]]));
        let es = descr(3, &cat(&[&[0, 1, 0][..], &config[..]]));
        fbx(b"esds", 0, &es)
    }

    /// A `chan` of `tag` and `bitmap` with one description of each of `labels`.
    pub(crate) fn chan(tag: u32, bitmap: u32, labels: &[u32]) -> Vec<u8> {
        let n = u32::try_from(labels.len()).unwrap();
        let mut body = be(&[tag, bitmap, n]);
        for &l in labels {
            body.extend(be(&[l, 0, 0, 0, 0]));
        }
        fbx(b"chan", 0, &body)
    }

    /// An `mp4a` entry of QuickTime sound description `version` (0, 1 or 2) with `children`.
    pub(crate) fn mp4a_with(version: u8, children: &[Vec<u8>]) -> Vec<u8> {
        let mut body = vec![0u8; [28, 44, 64][usize::from(version)]];
        body[7] = 1;
        body[9] = version;
        bx(b"mp4a", &[body, children.concat()].concat())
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
        head_bytes(&vec![7; n])
    }

    /// [`head`] with the `mdat` payload `data`.
    pub(crate) fn head_bytes(data: &[u8]) -> Vec<u8> {
        [bx(b"ftyp", b"isom\0\0\0\0"), bx(b"mdat", data)].concat()
    }

    /// A `colr` of type `nclx` (19 bytes).
    pub(crate) fn nclx(primaries: u16, transfer: u16, matrix: u16, full_range: bool) -> Vec<u8> {
        let codes = [primaries, transfer, matrix].map(u16::to_be_bytes).concat();
        let range = if full_range { 0x80 } else { 0 };
        bx(b"colr", &cat(&[b"nclx", &codes, &[range]]))
    }

    /// A `colr` of type `nclc` (18 bytes).
    pub(crate) fn nclc(primaries: u16, transfer: u16, matrix: u16) -> Vec<u8> {
        let codes = [primaries, transfer, matrix].map(u16::to_be_bytes).concat();
        bx(b"colr", &cat(&[b"nclc", &codes]))
    }

    /// A bit writer, most significant bit first.
    #[derive(Default)]
    pub(crate) struct Bits(Vec<bool>);

    impl Bits {
        /// The low `n` bits of `v`.
        pub(crate) fn put(&mut self, n: u32, v: u64) {
            for i in (0..n).rev() {
                self.0.push((v >> i) & 1 == 1);
            }
        }

        /// `ue(v)`, unsigned exponential Golomb (H.265 9.2).
        pub(crate) fn ue(&mut self, v: u32) {
            let x = u64::from(v) + 1;
            let n = 64 - x.leading_zeros();
            self.put(n - 1, 0);
            self.put(n, x);
        }

        /// The bits, padded with zeros to a whole byte.
        pub(crate) fn align(&self) -> Vec<u8> {
            let mut out: Vec<u8> = Vec::new();
            for (i, &b) in self.0.iter().enumerate() {
                if i.is_multiple_of(8) {
                    out.push(0);
                }
                if b {
                    *out.last_mut().unwrap() |= 0x80 >> (i % 8);
                }
            }
            out
        }

        /// The bits, then a 1 and zeros to a whole byte (the trailing bits).
        pub(crate) fn trailing(mut self) -> Vec<u8> {
            self.0.push(true);
            self.align()
        }
    }

    /// `rbsp` with emulation prevention bytes (H.265 7.4.2).
    pub(crate) fn escape(rbsp: &[u8]) -> Vec<u8> {
        let (mut out, mut zeros) = (Vec::new(), 0);
        for &b in rbsp {
            if zeros >= 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        out
    }

    /// The VUI of an [`Sps`]: `video_full_range_flag`, the colour code points (none: no colour
    /// description) and `chroma_sample_loc_type` of both fields (none: no chroma location).
    #[derive(Clone, Copy)]
    pub(crate) struct Vui {
        pub(crate) full_range: bool,
        pub(crate) codes: Option<(u8, u8, u8)>,
        pub(crate) loc: Option<u32>,
    }

    /// An H.265 SPS for [`hvcc_sps`].
    #[derive(Clone, Copy)]
    pub(crate) struct Sps {
        pub(crate) width: u32,
        pub(crate) height: u32,
        /// `chroma_format_idc`.
        pub(crate) chroma: u32,
        /// Luma and chroma bit depths.
        pub(crate) depth: (u32, u32),
        /// `general_profile_space << 6 | general_tier_flag << 5 | general_profile_idc`.
        pub(crate) ptl: u8,
        /// The 32 compatibility flags.
        pub(crate) compat: u32,
        /// The 48 constraint flags.
        pub(crate) constraint: u64,
        pub(crate) level: u8,
        /// `None` writes no VUI.
        pub(crate) vui: Option<Vui>,
    }

    /// A 64x48 Main 4:2:0 8-bit SPS at level 2 (progressive, frame only) with a BT.709 VUI of
    /// limited range and no chroma location.
    pub(crate) const SPS: Sps = Sps {
        width: 64,
        height: 48,
        chroma: 1,
        depth: (8, 8),
        ptl: 1,
        compat: 0x6000_0000,
        constraint: 0x9000_0000_0000,
        level: 60,
        vui: Some(Vui {
            full_range: false,
            codes: Some((1, 1, 1)),
            loc: None,
        }),
    };

    /// An `hvcC` with 4-byte NAL lengths and one array of one SPS NAL unit made from `s` (H.265
    /// 7.3.2.2, no conformance window, 8x8 to 16x16 coding blocks, no extensions); its profile,
    /// level and format bytes are those of `s`.
    pub(crate) fn hvcc_sps(s: &Sps) -> Vec<u8> {
        let mut b = Bits::default();
        b.put(4, 0); // sps_video_parameter_set_id
        b.put(3, 0); // sps_max_sub_layers_minus1
        b.put(1, 1); // sps_temporal_id_nesting_flag
        b.put(8, u64::from(s.ptl));
        b.put(32, u64::from(s.compat));
        b.put(48, s.constraint);
        b.put(8, u64::from(s.level));
        b.ue(0); // sps_seq_parameter_set_id
        b.ue(s.chroma);
        if s.chroma == 3 {
            b.put(1, 0); // separate_colour_plane_flag
        }
        b.ue(s.width);
        b.ue(s.height);
        b.put(1, 0); // conformance_window_flag
        b.ue(s.depth.0 - 8);
        b.ue(s.depth.1 - 8);
        b.ue(4); // log2_max_pic_order_cnt_lsb_minus4
        b.put(1, 1); // sps_sub_layer_ordering_info_present_flag
        for _ in 0..3 {
            b.ue(0); // max_dec_pic_buffering_minus1, max_num_reorder_pics, max_latency_increase
        }
        b.ue(0); // log2_min_luma_coding_block_size_minus3
        b.ue(1); // log2_diff_max_min_luma_coding_block_size
        b.ue(0); // log2_min_luma_transform_block_size_minus2
        b.ue(2); // log2_diff_max_min_luma_transform_block_size
        b.ue(0); // max_transform_hierarchy_depth_inter
        b.ue(0); // max_transform_hierarchy_depth_intra
        b.put(4, 0); // scaling_list_enabled, amp, sample_adaptive_offset, pcm
        b.ue(0); // num_short_term_ref_pic_sets
        b.put(3, 0); // long_term_ref_pics_present, temporal_mvp, strong_intra_smoothing
        match s.vui {
            None => b.put(1, 0),
            Some(v) => {
                b.put(1, 1); // vui_parameters_present_flag
                b.put(2, 0); // aspect_ratio_info_present_flag, overscan_info_present_flag
                b.put(1, 1); // video_signal_type_present_flag
                b.put(3, 5); // video_format
                b.put(1, u64::from(v.full_range));
                match v.codes {
                    Some((p, t, m)) => {
                        b.put(1, 1);
                        b.put(
                            24,
                            (u64::from(p) << 16) | (u64::from(t) << 8) | u64::from(m),
                        );
                    }
                    None => b.put(1, 0),
                }
                match v.loc {
                    Some(l) => {
                        b.put(1, 1);
                        b.ue(l);
                        b.ue(l);
                    }
                    None => b.put(1, 0),
                }
                // Neutral chroma, field sequence, frame field info, default display window,
                // timing and bitstream restriction flags.
                b.put(6, 0);
            }
        }
        b.put(1, 0); // sps_extension_present_flag
        let nal = [vec![0x42, 0x01], escape(&b.trailing())].concat();
        let (c, d0, d1) = (s.chroma as u8, (s.depth.0 - 8) as u8, (s.depth.1 - 8) as u8);
        let mut p = vec![1, s.ptl];
        p.extend(s.compat.to_be_bytes());
        p.extend(&s.constraint.to_be_bytes()[2..]);
        p.push(s.level);
        p.extend([
            0xF0,
            0,
            0xFC,
            0xFC | c,
            0xF8 | d0,
            0xF8 | d1,
            0,
            0,
            0x0F,
            1,
            0xA1,
            0,
            1,
        ]);
        p.extend(u16::try_from(nal.len()).unwrap().to_be_bytes());
        p.extend(nal);
        bx(b"hvcC", &p)
    }

    /// An `hvcC` of 23 bytes with no parameter set arrays and 4-byte NAL lengths.
    pub(crate) fn hvcc() -> Vec<u8> {
        let mut p = [0u8; 23];
        p[0] = 1;
        p[21] = 3;
        bx(b"hvcC", &p)
    }

    /// A `tapt` child: type, version, flags, width and height.
    pub(crate) type Dim = ([u8; 4], u8, u32, u32, u32);

    /// A `tapt` with one 20-byte child per [`Dim`].
    pub(crate) fn tapt(children: &[Dim]) -> Vec<u8> {
        let kids: Vec<Vec<u8>> = children
            .iter()
            .map(|&(kind, v, f, w, h)| fbx(&kind, (u32::from(v) << 24) | f, &be(&[w, h])))
            .collect();
        bx(b"tapt", &kids.concat())
    }

    /// An `sbgp` of version 0 with the runs `(sample_count, group_description_index)`.
    pub(crate) fn sbgp_box(kind: &[u8; 4], runs: &[(u32, u32)]) -> Vec<u8> {
        let n = u32::try_from(runs.len()).unwrap();
        let recs: Vec<u32> = runs.iter().flat_map(|&(c, i)| [c, i]).collect();
        fbx(b"sbgp", 0, &cat(&[kind, &be(&[n]), &be(&recs)]))
    }

    /// An `sgpd` of version 1 with one 2-byte entry (a `roll_distance` of -1).
    pub(crate) fn sgpd(kind: &[u8; 4]) -> Vec<u8> {
        fbx(
            b"sgpd",
            0x0100_0000,
            &cat(&[kind, &be(&[2, 1]), &[0xFF, 0xFF]]),
        )
    }

    /// A `udta` holding a `meta` with an `hdlr` of type `mdir` and an empty `ilst`.
    pub(crate) fn udta_meta() -> Vec<u8> {
        let hdlr = fbx(b"hdlr", 0, &cat(&[&[0; 4][..], b"mdir", &[0; 13]]));
        bx(
            b"udta",
            &fbx(b"meta", 0, &[hdlr, bx(b"ilst", &[])].concat()),
        )
    }

    /// An AV1 metadata OBU (type 5) with a size field: `metadata_type` 4 (ITU-T T.35), the
    /// country code and the 16-bit provider code.
    pub(crate) fn t35(country: u8, provider: u16) -> Vec<u8> {
        let [p0, p1] = provider.to_be_bytes();
        vec![0x2A, 4, 4, country, p0, p1]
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
        /// The size of every sample.
        pub(crate) size: u32,
    }

    /// What [`trak_extra`] adds to the `trak` of [`trak_timed`].
    #[derive(Clone, Default)]
    pub(crate) struct Extra {
        /// The 60 `tkhd` bytes after the duration (matrix, width, height); empty writes zeros.
        pub(crate) tkhd: Vec<u8>,
        /// Boxes right after `tkhd`.
        pub(crate) trak: Vec<Vec<u8>>,
        /// Boxes at the start of `minf`.
        pub(crate) minf: Vec<Vec<u8>>,
        /// Boxes at the end of `stbl`.
        pub(crate) stbl: Vec<Vec<u8>>,
    }

    /// A `trak` with `tkhd`, `edts`, `mdhd`, `hdlr` and `stbl`: the samples of `stts` are
    /// [`Timed::size`] bytes each, in one chunk at 24, the payload of [`head`]'s `mdat`.
    pub(crate) fn trak_timed(t: &Timed) -> Vec<u8> {
        trak_extra(t, &Extra::default())
    }

    /// [`trak_timed`] with the boxes and `tkhd` fields of `x`.
    pub(crate) fn trak_extra(t: &Timed, x: &Extra) -> Vec<u8> {
        let n = u32::try_from(t.stts.len()).unwrap();
        let rest = if x.tkhd.is_empty() {
            vec![0; 60]
        } else {
            x.tkhd.clone()
        };
        let tkhd = fbx(b"tkhd", 3, &[be(&[0, 0, t.id, 0, t.tkhd]), rest].concat());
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
        tables.push(fbx(b"stsz", 0, &be(&[t.size, n])));
        tables.push(fbx(b"stco", 0, &stco));
        tables.extend(x.stbl.iter().cloned());
        let stbl = bx(b"stbl", &tables.concat());
        let minf = bx(b"minf", &[x.minf.concat(), stbl].concat());
        let mdia = bx(b"mdia", &[mdhd, hdlr, minf].concat());
        bx(b"trak", &[tkhd, x.trak.concat(), edts, mdia].concat())
    }

    /// A file whose one video track, of the entry `entry`, has `n` samples that are each the whole
    /// `mdat` payload `data`: one chunk a sample, every chunk offset 24.
    pub(crate) fn overlapping(entry: &[u8], data: &[u8], n: u32) -> Vec<u8> {
        let size = u32::try_from(data.len()).unwrap();
        let tables = [
            fbx(b"stts", 0, &be(&[1, n, 20])),
            fbx(b"stsc", 0, &be(&[1, 1, 1, 1])),
            fbx(b"stsz", 0, &be(&[size, n])),
            fbx(b"stco", 0, &[be(&[n]), be(&vec![24; n as usize])].concat()),
        ];
        [head_bytes(data), moov(&[trak(1, b"vide", entry, &tables)])].concat()
    }

    /// A file that adds the bytes read from it to `read`.
    pub(crate) struct Counted<'a> {
        pub(crate) file: std::io::Cursor<&'a [u8]>,
        pub(crate) read: &'a std::cell::Cell<usize>,
    }

    impl std::io::Read for Counted<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.file.read(buf)?;
            self.read.set(self.read.get() + n);
            Ok(n)
        }
    }

    impl std::io::Seek for Counted<'_> {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.file.seek(pos)
        }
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
