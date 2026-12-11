//! The record of one AV1 copy (`docs/record.md`): [`check_av1`] runs the census, timing, track
//! and AV1 checks of a copy against its source, the `ftyp` brand check, and the size and
//! SHA-256 of both files, and keeps them in a [`Record`] with a fixed pass rule and a JSON form.
//! A problem in the source is an `Err`; a problem in the copy, an unreadable copy included, is a
//! failed [`Check`].

use std::cell::Cell;
use std::fmt::{self, Write};
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::AtomicBool;

use crate::av1::{self, Av1};
use crate::boxes::{self, Children, Header};
use crate::census::{self, Census};
use crate::rate::RateClass;
use crate::sha256::{self, Kernel};
use crate::timing::{self, SKIPPED, Timing};
use crate::tracks::{self, BoxPath, Tracks};
use crate::{Check, Error, Limits, Params};

/// The `ftyp` of a copy with no sample groups and every `trun` of version 0: major brand
/// `iso5`, minor version 0, compatible brands `iso5`, `iso6`, `av01`.
const FTYP_ISO5: [u8; 28] = *b"\0\0\0\x1cftypiso5\0\0\0\0iso5iso6av01";
/// The `ftyp` of any other copy: major brand `iso6`, minor version 0, compatible brands `iso6`,
/// `av01`.
const FTYP_ISO6: [u8; 24] = *b"\0\0\0\x18ftypiso6\0\0\0\0iso6av01";

const PASSED: Check = Check {
    ran: true,
    pass: true,
    summary: [0, -1],
};

/// What a record covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rendition {
    /// An AV1 copy.
    Av1,
}

/// The size and SHA-256 of a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hashed {
    /// The SHA-256 of every byte.
    pub sha256: [u8; 32],
    /// The length in bytes.
    pub size: u64,
}

/// The checks of one AV1 copy against its source (`docs/record.md`). `None` for `timing`,
/// `tracks` or `av1` means the check did not run (every one of its checks `ran: false`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// What the record covers.
    pub rendition: Rendition,
    /// The copy's parameters, as given.
    pub params: Params,
    /// The source file.
    pub source: Hashed,
    /// The copy file.
    pub copy: Hashed,
    /// The copy could be read. `summary = [0, -1]` on pass, else `[step, class]`: the step
    /// that could not read it (1 census, 2 timing, 3 tracks, 4 AV1, 5 `ftyp`) and the reader
    /// (1 the crate's own, [`Error::Malformed`]; 2 isobmff-rs, [`Error::Container`]). When it
    /// fails, every other copy check has `ran: false`.
    pub copy_readable: Check,
    /// The census of the source and of the copy: pass when the two readers agree;
    /// `summary = [tracks of the own reader, index of the first tally that differs or -1]`.
    pub census: [Check; 2],
    /// [`timing::check`].
    pub timing: Option<Timing>,
    /// [`tracks::check`].
    pub tracks: Option<Tracks>,
    /// [`av1::check`].
    pub av1: Option<Av1>,
    /// The `ftyp` against the writer's brand rule. Bits: 0 the first top-level box is not
    /// `ftyp`, or there is more than one; 1 the box is not the expected one byte for byte.
    /// `summary = [bits, 5 or 6]`, the major brand (`iso5` or `iso6`) the copy's boxes allow.
    pub ftyp: Check,
    /// The reference checks: SSIMULACRA2 against the crate's own decode and scale of the
    /// source, the temporal check, the source picture hash and the copy decode. Not in this
    /// version: all `ran: false`.
    pub reference: [Check; 4],
    /// The SHA-256 kernel in use ([`sha256::kernel`]).
    pub simd: Kernel,
}

impl Record {
    /// Every check, `copy_readable`, census, timing, tracks, AV1, `ftyp` and reference, ran
    /// and passed. The rate figures, `q_idx`, the hashes and `simd` are not inputs.
    pub fn pass(&self) -> bool {
        self.checks().iter().all(|(_, c)| c.ran && c.pass)
    }

    /// The record as one JSON object (`docs/record.md`, JSON): no whitespace, keys in a fixed
    /// order, integers, booleans, `null`, lowercase hex and plain ASCII strings.
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        // Writing to a `String` does not fail.
        let _ = self.write_json(&mut s);
        s
    }

    /// Every check with its JSON key, in key order.
    fn checks(&self) -> [(&'static str, Check); 31] {
        let [cs, cc] = self.census;
        let [t0, t1, t2, t3] = self.timing.map_or([SKIPPED; 4], |t| {
            [t.frame_count, t.pts, t.edit_list, t.av_offset]
        });
        let [k0, k1, k2, k3, k4, k5, k6, k7, k8, k9] =
            self.tracks.as_ref().map_or([SKIPPED; 10], |t| {
                [
                    t.tracks, t.samples, t.headers, t.rotation, t.colour, t.entry, t.aperture,
                    t.metadata, t.sidx, t.dolby,
                ]
            });
        let [a0, a1, a2, a3, a4, a5, a6, a7, a8] = self.av1.map_or([SKIPPED; 9], |a| {
            [
                a.config, a.colour, a.size, a.frames, a.flags, a.level, a.limits, a.btrt,
                a.metadata,
            ]
        });
        let [r0, r1, r2, r3] = self.reference;
        [
            ("copy_readable", self.copy_readable),
            ("census.source", cs),
            ("census.copy", cc),
            ("timing.frame_count", t0),
            ("timing.pts", t1),
            ("timing.edit_list", t2),
            ("timing.av_offset", t3),
            ("tracks.tracks", k0),
            ("tracks.samples", k1),
            ("tracks.headers", k2),
            ("tracks.rotation", k3),
            ("tracks.colour", k4),
            ("tracks.entry", k5),
            ("tracks.aperture", k6),
            ("tracks.metadata", k7),
            ("tracks.sidx", k8),
            ("tracks.dolby", k9),
            ("av1.config", a0),
            ("av1.colour", a1),
            ("av1.size", a2),
            ("av1.frames", a3),
            ("av1.flags", a4),
            ("av1.level", a5),
            ("av1.limits", a6),
            ("av1.btrt", a7),
            ("av1.metadata", a8),
            ("ftyp", self.ftyp),
            ("reference.ssimulacra2", r0),
            ("reference.temporal", r1),
            ("reference.source_hash", r2),
            ("reference.decode", r3),
        ]
    }

    fn write_json(&self, f: &mut String) -> fmt::Result {
        let p = &self.params;
        let rendition = match self.rendition {
            Rendition::Av1 => "av1",
        };
        write!(
            f,
            "{{\"v\":1,\"rendition\":\"{rendition}\",\"params\":{{\"short_side_cap\":"
        )?;
        or_null(f, p.short_side_cap)?;
        write!(
            f,
            ",\"full_frame_rate\":{},\"q\":{},\"r\":{}}}",
            p.full_frame_rate, p.q, p.r
        )?;
        for (key, h) in [("source", &self.source), ("copy", &self.copy)] {
            write!(f, ",\"{key}\":{{\"sha256\":\"")?;
            for b in h.sha256 {
                write!(f, "{b:02x}")?;
            }
            write!(f, "\",\"size\":{}}}", h.size)?;
        }
        write!(f, ",\"pass\":{},\"rate\":", self.pass())?;
        match self.timing.map(|t| t.rate) {
            None => f.write_str("null")?,
            Some(r) => {
                let (class, nominal) = match r.class {
                    RateClass::AtMost30 => ("at-most-30", None),
                    RateClass::Cfr { sn, sd } => ("cfr", Some((sn, sd))),
                    RateClass::VfrAbove30 => ("vfr-above-30", None),
                };
                write!(f, "{{\"class\":\"{class}\",\"sn\":")?;
                or_null(f, nominal.map(|n| n.0))?;
                f.write_str(",\"sd\":")?;
                or_null(f, nominal.map(|n| n.1))?;
                f.write_str(",\"target\":")?;
                match r.target {
                    Some((tn, td)) => write!(f, "[{tn},{td}]")?,
                    None => f.write_str("null")?,
                }
                write!(
                    f,
                    ",\"kept\":{},\"short_gap\":{},\"g_min\":",
                    r.kept, r.short_gap
                )?;
                or_null(f, r.g_min)?;
                write!(f, ",\"s_max\":{}}}", r.s_max)?;
            }
        }
        f.write_str(",\"q_idx\":")?;
        match self.av1.and_then(|a| a.q_idx) {
            Some(q) => write!(
                f,
                "{{\"min\":{},\"max\":{},\"lowered\":{}}}",
                q.min, q.max, q.lowered
            )?,
            None => f.write_str("null")?,
        }
        f.write_str(",\"checks\":{")?;
        for (i, (key, c)) in self.checks().iter().enumerate() {
            let comma = if i == 0 { "" } else { "," };
            let [s0, s1] = c.summary;
            write!(f, "{comma}\"{key}\":[{},{},{s0},{s1}]", c.ran, c.pass)?;
        }
        // A `BoxPath` prints only ASCII letters, digits, spaces, `/`, `#` and `@`: nothing to
        // escape.
        f.write_str("},\"metadata_unequal\":[")?;
        let unequal = self
            .tracks
            .as_ref()
            .map_or(&[][..], |t| t.unequal.as_slice());
        for (i, path) in unequal.iter().enumerate() {
            let comma = if i == 0 { "" } else { "," };
            write!(f, "{comma}\"{path}\"")?;
        }
        let simd = match self.simd {
            Kernel::Scalar => "scalar",
            Kernel::ShaNi => "sha-ni",
            Kernel::Armv8 => "armv8",
        };
        write!(f, "],\"simd\":\"{simd}\"}}")
    }
}

fn or_null(f: &mut String, v: Option<impl fmt::Display>) -> fmt::Result {
    match v {
        Some(x) => write!(f, "{x}"),
        None => f.write_str("null"),
    }
}

/// Checks one AV1 copy against its source and records the result (`docs/record.md`): the census
/// of the source, then of the copy, [`timing::check`], [`tracks::check`], [`av1::check`] with
/// `params`, the `ftyp` brand check, and the size and SHA-256 of each file. The reference
/// checks are not in this version, so no record passes yet ([`Record::pass`]). Nothing is
/// deleted.
///
/// Memory: one step at a time, each within `limits.max_alloc` less the `unequal` paths of
/// [`tracks::check`] the record already holds; the `ftyp` check and the hashes allocate
/// nothing. The cancel flag is checked between the steps and inside each.
///
/// A copy that breaks a rule fails a [`Check`]. A copy that cannot be read fails
/// `copy_readable`: an [`Error::Malformed`] or [`Error::Container`] raised while the copy was
/// the file read last (each step reads the source first), and the other copy checks then have
/// `ran: false`.
///
/// Errors: [`Error::InvalidParams`] for `params`; the source errors of each step, in step order
/// ([`census::census`] of the source first, so a source the census cannot read is an `Err`);
/// [`Error::LimitExceeded`], [`Error::Cancelled`] and [`Error::Io`] for either file.
pub fn check_av1<S: Read + Seek, C: Read + Seek>(
    src: S,
    av1: C,
    params: &Params,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Record, Error> {
    params.check()?;
    let last = Cell::new(false);
    let mut s = Side {
        r: src,
        copy: false,
        last: &last,
    };
    let mut c = Side {
        r: av1,
        copy: true,
        last: &last,
    };
    let source_census = census_check(&census::census(&mut s, limits, cancel)?);
    let mut rec = Record {
        rendition: Rendition::Av1,
        params: *params,
        source: Hashed {
            sha256: [0; 32],
            size: 0,
        },
        copy: Hashed {
            sha256: [0; 32],
            size: 0,
        },
        copy_readable: PASSED,
        census: [source_census, SKIPPED],
        timing: None,
        tracks: None,
        av1: None,
        ftyp: SKIPPED,
        reference: [SKIPPED; 4],
        simd: sha256::kernel(limits),
    };
    let mut step = 0;
    if let Err(e) = copy_steps(&mut s, &mut c, &mut rec, &mut step, limits, cancel) {
        let class = copy_fault(e, last.get()).ok_or(e)?;
        rec.copy_readable = Check {
            ran: true,
            pass: false,
            summary: [step, class],
        };
        let [_, copy] = &mut rec.census;
        *copy = SKIPPED;
        (rec.timing, rec.tracks, rec.av1, rec.ftyp) = (None, None, None, SKIPPED);
    }
    boxes::check(cancel)?;
    rec.source = hashed(&mut s, limits, cancel)?;
    rec.copy = hashed(&mut c, limits, cancel)?;
    Ok(rec)
}

/// The steps that read the copy, in order; `step` is set to the one running.
fn copy_steps<S: Read + Seek, C: Read + Seek>(
    s: &mut S,
    c: &mut C,
    rec: &mut Record,
    step: &mut i64,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    *step = 1;
    let [_, copy] = &mut rec.census;
    *copy = census_check(&census::census(&mut *c, limits, cancel)?);
    boxes::check(cancel)?;
    *step = 2;
    let p = rec.params;
    rec.timing = Some(timing::check(
        &mut *s,
        &mut *c,
        p.full_frame_rate,
        limits,
        cancel,
    )?);
    boxes::check(cancel)?;
    *step = 3;
    let t = tracks::check(&mut *s, &mut *c, limits, cancel)?;
    let held = t.unequal.capacity().saturating_mul(size_of::<BoxPath>());
    let left = Limits {
        max_alloc: limits
            .max_alloc
            .checked_sub(held)
            .ok_or(Error::LimitExceeded)?,
    };
    rec.tracks = Some(t);
    boxes::check(cancel)?;
    *step = 4;
    rec.av1 = Some(av1::check(&mut *s, &mut *c, &p, &left, cancel)?);
    boxes::check(cancel)?;
    *step = 5;
    rec.ftyp = ftyp(c, cancel)?;
    Ok(())
}

/// The `copy_readable` class of an error raised while the copy was the file read last
/// (`copy_last`): 1 for [`Error::Malformed`], 2 for [`Error::Container`]; `None` for any other
/// error, or one raised on the source.
fn copy_fault(e: Error, copy_last: bool) -> Option<i64> {
    match e {
        Error::Malformed if copy_last => Some(1),
        Error::Container(_) if copy_last => Some(2),
        _ => None,
    }
}

/// A census as a check.
fn census_check(c: &Census) -> Check {
    let first = match c.own.iter().zip(&c.walk).position(|(a, b)| a != b) {
        Some(i) => count(i),
        None if c.own.len() != c.walk.len() => count(c.own.len().min(c.walk.len())),
        None => -1,
    };
    Check {
        ran: true,
        pass: c.pass(),
        summary: [count(c.own.len()), first],
    }
}

fn count(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The size and SHA-256 of `r`, read from its start.
fn hashed<R: Read + Seek>(
    r: &mut R,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Hashed, Error> {
    let io = |e: std::io::Error| Error::Io(e.kind());
    let size = r.seek(SeekFrom::End(0)).map_err(io)?;
    r.seek(SeekFrom::Start(0)).map_err(io)?;
    let sha256 = sha256::hash(&mut *r, limits, cancel)?;
    Ok(Hashed { sha256, size })
}

/// The `ftyp` brand check of a copy (the writer's brand rule, isobmff-rs `docs/fmp4-writer.md`,
/// Brands): `iso5` while no `traf` has an `sbgp` or `sgpd` and every `trun` is of version 0,
/// else `iso6`; the box must be the first top-level box, the only `ftyp`, and the expected
/// form byte for byte. Read with the crate's own box reader; nothing is allocated.
fn ftyp<R: Read + Seek>(r: &mut R, cancel: &AtomicBool) -> Result<Check, Error> {
    let len = boxes::len(r)?;
    let (mut first, mut found, mut ftyps, mut iso5) = (None, None::<Header>, 0u64, true);
    let mut top = Children::file(len);
    while let Some(h) = top.next(r, cancel)? {
        first = first.or(Some(h.kind));
        if h.kind == *b"ftyp" {
            found = found.or(Some(h));
            ftyps = ftyps.saturating_add(1);
        }
        if h.kind != *b"moof" {
            continue;
        }
        let mut moof = Children::of(&h);
        while let Some(t) = moof.next(r, cancel)? {
            if t.kind != *b"traf" {
                continue;
            }
            let mut traf = Children::of(&t);
            while let Some(x) = traf.next(r, cancel)? {
                match &x.kind {
                    b"sbgp" | b"sgpd" => iso5 = false,
                    b"trun" => {
                        let [version] = boxes::bytes::<_, 1>(r, x.body, x.end)?;
                        iso5 &= version == 0;
                    }
                    _ => {}
                }
            }
        }
    }
    let mut bits = 0;
    if first != Some(*b"ftyp") || ftyps != 1 {
        bits |= 1;
    }
    let size = found.map(|h| h.end.saturating_sub(h.start));
    let same = match (found, size, iso5) {
        (Some(h), Some(28), true) => boxes::bytes::<_, 28>(r, h.start, h.end)? == FTYP_ISO5,
        (Some(h), Some(24), false) => boxes::bytes::<_, 24>(r, h.start, h.end)? == FTYP_ISO6,
        _ => false,
    };
    if !same {
        bits |= 2;
    }
    Ok(Check {
        ran: true,
        pass: bits == 0,
        summary: [bits, if iso5 { 5 } else { 6 }],
    })
}

/// One of the two files, marking itself in `last` as the file read last at every read and
/// seek.
struct Side<'a, R> {
    r: R,
    copy: bool,
    last: &'a Cell<bool>,
}

impl<R: Read> Read for Side<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.last.set(self.copy);
        self.r.read(buf)
    }
}

impl<R: Seek> Seek for Side<'_, R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.last.set(self.copy);
        self.r.seek(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Feature;
    use crate::av1::QIdx;
    use crate::av1::tests::pair;
    use crate::boxes::build::bx;
    use crate::rate::Stats;
    use std::io::Cursor;
    use std::slice::from_ref;

    static GO: AtomicBool = AtomicBool::new(false);

    const L: Limits = Limits {
        max_alloc: 64 << 20,
    };

    /// The parameters of the test copy: a cap of 24, quality 85.
    const P24: Params = Params {
        short_side_cap: Some(24),
        full_frame_rate: false,
        q: 85,
        r: 0,
    };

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

    fn run(src: &[u8], copy: &[u8]) -> Result<Record, Error> {
        check_av1(Cursor::new(src), Cursor::new(copy), &P24, &L, &GO)
    }

    #[test]
    fn writer_copy() {
        let (src, copy) = pair();
        let r = run(&src, &copy).unwrap();
        assert_eq!(r.copy_readable, ok(0, -1));
        assert_eq!(r.census, [ok(1, -1); 2]);
        assert!(r.timing.is_some() && r.tracks.is_some());
        let a = r.av1.unwrap();
        for c in [
            a.config, a.colour, a.size, a.frames, a.flags, a.level, a.limits, a.btrt, a.metadata,
        ] {
            assert!(c.ran && c.pass, "{a:?}");
        }
        let q = QIdx {
            min: 45,
            max: 45,
            lowered: 0,
        };
        assert_eq!(a.q_idx, Some(q));
        // The writer's own copy: no groups, `trun` version 0.
        assert_eq!(r.ftyp, ok(0, 5));
        assert_eq!(r.reference, [SKIPPED; 4]);
        assert!(!r.pass());
        let size = |b: &[u8]| u64::try_from(b.len()).unwrap();
        let hash = |b: &[u8]| sha256::hash(b, &L, &GO).unwrap();
        assert_eq!(
            r.source,
            Hashed {
                sha256: hash(&src),
                size: size(&src)
            }
        );
        assert_eq!(
            r.copy,
            Hashed {
                sha256: hash(&copy),
                size: size(&copy)
            }
        );
        assert_eq!(r.simd, sha256::kernel(&L));
        assert_eq!(r.params, P24);
    }

    #[test]
    fn copy_fault_classes() {
        let container = Error::Container("no-moov");
        assert_eq!(copy_fault(Error::Malformed, true), Some(1));
        assert_eq!(copy_fault(container, true), Some(2));
        // Raised on the source.
        for e in [Error::Malformed, container] {
            assert_eq!(copy_fault(e, false), None);
        }
        // Never a copy failure.
        let io = Error::Io(std::io::ErrorKind::UnexpectedEof);
        let timing = Error::Unsupported(Feature::Timing);
        for e in [io, Error::LimitExceeded, Error::Cancelled, timing] {
            assert_eq!(copy_fault(e, true), None);
        }
    }

    #[test]
    fn side_marks_last() {
        let last = Cell::new(false);
        let mut s = Side {
            r: Cursor::new([1u8; 4]),
            copy: false,
            last: &last,
        };
        let mut c = Side {
            r: Cursor::new([2u8; 4]),
            copy: true,
            last: &last,
        };
        let mut buf = [0; 2];
        c.read_exact(&mut buf).unwrap();
        assert_eq!(copy_fault(Error::Malformed, last.get()), Some(1));
        // A source read after the copy: an error then is the source's.
        s.read_exact(&mut buf).unwrap();
        assert_eq!(copy_fault(Error::Malformed, last.get()), None);
        c.seek(SeekFrom::Start(0)).unwrap();
        assert!(last.get());
        s.seek(SeekFrom::Start(0)).unwrap();
        assert!(!last.get());
    }

    #[test]
    fn unreadable_copy() {
        let (src, _) = pair();
        // A box smaller than its header (the own reader), and no `moov` (isobmff-rs).
        let short = vec![0, 0, 0, 4, b'f', b'r', b'e', b'e'];
        for (copy, class) in [(short, 1), (bx(b"free", &[]), 2)] {
            let r = run(&src, &copy).unwrap();
            assert_eq!(r.copy_readable, fails(1, class));
            assert_eq!(r.census[0], ok(1, -1));
            assert_eq!(r.census[1], SKIPPED);
            assert!(r.timing.is_none() && r.tracks.is_none() && r.av1.is_none());
            assert_eq!(r.ftyp, SKIPPED);
            assert_eq!(r.copy.size, 8);
            assert!(!r.pass());
            let json = r.to_json();
            let want = format!("\"copy_readable\":[true,false,1,{class}],");
            assert!(json.contains(&want), "{json}");
            assert!(json.contains(",\"rate\":null,\"q_idx\":null,"), "{json}");
            assert!(json.contains("\"metadata_unequal\":[],"), "{json}");
        }
    }

    #[test]
    fn source_errors_params_limits_cancel() {
        let (src, copy) = pair();
        // The source census: the own reader, then isobmff-rs.
        let short = [0, 0, 0, 4, b'f', b'r', b'e', b'e'];
        assert_eq!(run(&short, &copy).err(), Some(Error::Malformed));
        let free = bx(b"free", &[]);
        assert!(matches!(run(&free, &copy), Err(Error::Container(_))));
        for p in [Params { q: 101, ..P24 }, Params { r: 3, ..P24 }] {
            let r = check_av1(Cursor::new(&src), Cursor::new(&copy), &p, &L, &GO);
            assert_eq!(r.err(), Some(Error::InvalidParams));
        }
        let none = Limits { max_alloc: 0 };
        let r = check_av1(Cursor::new(&src), Cursor::new(&copy), &P24, &none, &GO);
        assert_eq!(r.err(), Some(Error::LimitExceeded));
        let stop = AtomicBool::new(true);
        let r = check_av1(Cursor::new(&src), Cursor::new(&copy), &P24, &L, &stop);
        assert_eq!(r.err(), Some(Error::Cancelled));
    }

    fn moof(traf: &[Vec<u8>]) -> Vec<u8> {
        bx(b"moof", &bx(b"traf", &traf.concat()))
    }

    fn trun(version: u8) -> Vec<u8> {
        bx(b"trun", &[version, 0, 0, 0, 0, 0, 0, 0])
    }

    fn brands(f: &[u8]) -> Check {
        ftyp(&mut Cursor::new(f), &GO).unwrap()
    }

    /// An `ftyp` of `major`, `minor` and `compat`.
    fn ftyp_box(major: &[u8; 4], minor: u32, compat: &[&[u8; 4]]) -> Vec<u8> {
        let mut body = major.to_vec();
        body.extend(minor.to_be_bytes());
        for &c in compat {
            body.extend_from_slice(c);
        }
        bx(b"ftyp", &body)
    }

    #[test]
    fn ftyp_rule() {
        let (iso5, iso6) = (FTYP_ISO5.to_vec(), FTYP_ISO6.to_vec());
        let (v0, v1) = (trun(0), trun(1));
        let (sbgp, sgpd) = (bx(b"sbgp", &[0; 8]), bx(b"sgpd", &[0; 8]));
        let file = |head: &[u8], traf: &[Vec<u8>]| brands(&[head.to_vec(), moof(traf)].concat());
        assert_eq!(file(&iso5, from_ref(&v0)), ok(0, 5));
        assert_eq!(file(&iso6, from_ref(&v0)), fails(2, 5));
        assert_eq!(file(&iso5, &[sbgp.clone(), v0.clone()]), fails(2, 6));
        assert_eq!(file(&iso6, &[sbgp.clone(), v0.clone()]), ok(0, 6));
        assert_eq!(file(&iso5, &[sgpd.clone(), v0.clone()]), fails(2, 6));
        assert_eq!(file(&iso6, &[sgpd, v0.clone()]), ok(0, 6));
        assert_eq!(file(&iso5, from_ref(&v1)), fails(2, 6));
        assert_eq!(file(&iso6, from_ref(&v1)), ok(0, 6));
        // A group box outside a `traf` does not count.
        let outside = bx(b"moof", &[sbgp.clone(), bx(b"traf", &v0)].concat());
        assert_eq!(brands(&[iso5.clone(), outside].concat()), ok(0, 5));
        // Not first, repeated, missing.
        let free = bx(b"free", &[]);
        assert_eq!(brands(&[free.clone(), iso5.clone()].concat()), fails(1, 5));
        assert_eq!(brands(&[iso5.clone(), iso5.clone()].concat()), fails(1, 5));
        assert_eq!(brands(&free), fails(3, 5));
        // The two forms built field by field, then every other brand, minor version or order.
        let six: [&[u8; 4]; 2] = [b"iso6", b"av01"];
        assert_eq!(ftyp_box(b"iso5", 0, &[b"iso5", b"iso6", b"av01"]), iso5);
        assert_eq!(ftyp_box(b"iso6", 0, &six), iso6);
        for bad in [
            ftyp_box(b"iso5", 0, &[b"iso5", b"iso6", b"av01", b"isom"]),
            ftyp_box(b"iso5", 0, &[b"iso5", b"iso6", b"av01", b"cmfc"]),
            ftyp_box(b"iso5", 1, &[b"iso5", b"iso6", b"av01"]),
            ftyp_box(b"iso5", 0, &[b"iso6", b"iso5", b"av01"]),
            ftyp_box(b"isom", 0, &[b"iso5", b"iso6", b"av01"]),
            ftyp_box(b"mp42", 0, &[b"iso5", b"iso6", b"av01"]),
            iso6.clone(),
        ] {
            assert_eq!(brands(&bad), fails(2, 5));
        }
        for bad in [
            ftyp_box(b"iso6", 0, &[b"iso6", b"av01", b"dash"]),
            ftyp_box(b"iso6", 1, &six),
            ftyp_box(b"iso6", 0, &[b"av01", b"iso6"]),
            ftyp_box(b"iso5", 0, &six),
            iso5.clone(),
        ] {
            let f = [bad, moof(from_ref(&sbgp))].concat();
            assert_eq!(brands(&f), fails(2, 6));
        }
        // A `trun` with no version byte.
        let empty = moof(&[bx(b"trun", &[])]);
        assert_eq!(ftyp(&mut Cursor::new(&empty), &GO), Err(Error::Malformed));
    }

    /// A record with every check passing but the reference checks, and a metadata path whose
    /// box type holds `"`, `\` and `/`.
    fn fixed() -> Record {
        let mut steps = [([0; 4], 0); 6];
        steps[0] = (*b"moov", 0);
        steps[1] = (*b"a\"\\/", 1);
        let path = BoxPath {
            track: None,
            steps,
            depth: 2,
        };
        let t = ok(0, 0);
        let a = ok(0, -1);
        Record {
            rendition: Rendition::Av1,
            params: Params {
                short_side_cap: Some(360),
                ..Params::default()
            },
            source: Hashed {
                sha256: [0xab; 32],
                size: 1000,
            },
            copy: Hashed {
                sha256: [0x01; 32],
                size: 500,
            },
            copy_readable: PASSED,
            census: [ok(1, -1); 2],
            timing: Some(Timing {
                rate: Stats {
                    class: RateClass::Cfr { sn: 30, sd: 1 },
                    target: None,
                    kept: 3,
                    short_gap: 0,
                    g_min: Some(20),
                    s_max: 3,
                },
                frame_count: ok(3, 3),
                pts: ok(0, -1),
                edit_list: ok(0, 0),
                av_offset: ok(1, 0),
            }),
            tracks: Some(Tracks {
                tracks: t,
                samples: t,
                headers: t,
                rotation: t,
                colour: t,
                entry: t,
                aperture: t,
                metadata: t,
                sidx: t,
                dolby: t,
                unequal: vec![path],
            }),
            av1: Some(Av1 {
                config: a,
                colour: a,
                size: a,
                frames: a,
                flags: a,
                level: a,
                limits: a,
                btrt: a,
                metadata: a,
                q_idx: Some(QIdx {
                    min: 45,
                    max: 83,
                    lowered: 2,
                }),
            }),
            ftyp: ok(0, 5),
            reference: [SKIPPED; 4],
            simd: Kernel::ShaNi,
        }
    }

    #[test]
    fn pass_rule() {
        let r = fixed();
        assert!(!r.pass());
        let mut all = Record {
            reference: [ok(0, 0); 4],
            ..r
        };
        assert!(all.pass());
        // The figures are not pass inputs.
        if let Some(a) = all.av1.as_mut() {
            a.q_idx = None;
        }
        all.simd = Kernel::Scalar;
        assert!(all.pass());
        for broken in [
            Record {
                copy_readable: fails(1, 1),
                ..all.clone()
            },
            Record {
                census: [ok(1, -1), fails(1, 0)],
                ..all.clone()
            },
            Record {
                timing: None,
                ..all.clone()
            },
            Record {
                tracks: None,
                ..all.clone()
            },
            Record {
                av1: None,
                ..all.clone()
            },
            Record {
                ftyp: fails(2, 5),
                ..all.clone()
            },
            Record {
                reference: [ok(0, 0), ok(0, 0), ok(0, 0), SKIPPED],
                ..all.clone()
            },
        ] {
            assert!(!broken.pass(), "{broken:?}");
        }
        // A check that ran and failed, and one that did not run.
        let mut one = all.clone();
        if let Some(t) = one.tracks.as_mut() {
            t.sidx = fails(1, 1);
        }
        assert!(!one.pass());
        if let Some(a) = all.av1.as_mut() {
            a.limits = SKIPPED;
        }
        assert!(!all.pass());
    }

    #[test]
    fn json_golden() {
        let tracks = [
            "tracks", "samples", "headers", "rotation", "colour", "entry", "aperture", "metadata",
            "sidx", "dolby",
        ]
        .map(|k| format!(",\"tracks.{k}\":[true,true,0,0]"))
        .concat();
        let av1 = [
            "config", "colour", "size", "frames", "flags", "level", "limits", "btrt", "metadata",
        ]
        .map(|k| format!(",\"av1.{k}\":[true,true,0,-1]"))
        .concat();
        let reference = ["ssimulacra2", "temporal", "source_hash", "decode"]
            .map(|k| format!(",\"reference.{k}\":[false,false,0,0]"))
            .concat();
        let parts: [&str; 17] = [
            "{\"v\":1,\"rendition\":\"av1\",",
            "\"params\":{\"short_side_cap\":360,\"full_frame_rate\":false,\"q\":85,\"r\":0},",
            &format!(
                "\"source\":{{\"sha256\":\"{}\",\"size\":1000}},",
                "ab".repeat(32)
            ),
            &format!(
                "\"copy\":{{\"sha256\":\"{}\",\"size\":500}},",
                "01".repeat(32)
            ),
            "\"pass\":false,",
            "\"rate\":{\"class\":\"cfr\",\"sn\":30,\"sd\":1,\"target\":null,\"kept\":3,",
            "\"short_gap\":0,\"g_min\":20,\"s_max\":3},",
            "\"q_idx\":{\"min\":45,\"max\":83,\"lowered\":2},",
            "\"checks\":{\"copy_readable\":[true,true,0,-1],",
            "\"census.source\":[true,true,1,-1],\"census.copy\":[true,true,1,-1],",
            "\"timing.frame_count\":[true,true,3,3],\"timing.pts\":[true,true,0,-1],",
            "\"timing.edit_list\":[true,true,0,0],\"timing.av_offset\":[true,true,1,0]",
            &tracks,
            &av1,
            ",\"ftyp\":[true,true,0,5]",
            &reference,
            "},\"metadata_unequal\":[\"moov/61225c2f#1\"],\"simd\":\"sha-ni\"}",
        ];
        let want = parts.concat();
        assert_eq!(fixed().to_json(), want);
        // The other rate classes, a target, no `g_min`, no cap, the other kernels.
        let mut r = fixed();
        r.params.short_side_cap = None;
        r.simd = Kernel::Armv8;
        if let Some(t) = r.timing.as_mut() {
            t.rate.class = RateClass::VfrAbove30;
            t.rate.target = Some((30, 1));
            t.rate.g_min = None;
        }
        let json = r.to_json();
        assert!(json.contains("{\"short_side_cap\":null,"), "{json}");
        let rate = "{\"class\":\"vfr-above-30\",\"sn\":null,\"sd\":null,\"target\":[30,1],";
        assert!(json.contains(rate), "{json}");
        assert!(json.contains("\"g_min\":null,"), "{json}");
        assert!(json.ends_with(",\"simd\":\"armv8\"}"), "{json}");
        if let Some(t) = r.timing.as_mut() {
            t.rate.class = RateClass::AtMost30;
        }
        r.simd = Kernel::Scalar;
        let json = r.to_json();
        assert!(
            json.contains("{\"class\":\"at-most-30\",\"sn\":null,"),
            "{json}"
        );
        assert!(json.ends_with(",\"simd\":\"scalar\"}"), "{json}");
        // One line of printable ASCII.
        assert!(json.bytes().all(|b| (0x20..0x7F).contains(&b)), "{json}");
    }
}
