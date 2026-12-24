//! The record of one AV1 copy (`docs/record.md`): [`check_av1`] runs the census, timing, track
//! and AV1 checks of a copy against its source, the `ftyp` brand check, the size and SHA-256 of
//! both files and the reference checks, and keeps them in a [`Record`] with a fixed pass rule and a
//! JSON form.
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
use crate::{Check, Error, Limits, Params, reference};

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

/// Bytes charged for one codecs string: more than the longest, `av01.7.31H.12` (13).
const CODEC: usize = 16;

/// The RFC 6381 codecs strings of a copy (`docs/record.md`, Codecs), read from its boxes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Codecs {
    /// `av01.{seq_profile}.{seq_level_idx_0:02}{M|H}.{08|10|12}`, from the `av1C` of the first
    /// video track.
    pub video: String,
    /// `dav1.{dv_profile:02}.{dv_level:02}` (`dav1.10.LL` for a copy of a Dolby Vision 8.4
    /// source), from the `dvvC` of that `av01` entry; `None` without one.
    pub dolby: Option<String>,
    /// `mp4a.40.{audio object type}` from the `esds` of each audio track, in track order
    /// (`mp4a.{object type, 2 hex digits}` for an object type other than MPEG-4 audio).
    pub audio: Vec<String>,
}

/// The figures of `reference.ssimulacra2` that are not in its summary, in hundredths of a score.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Figures {
    /// The lower edge of the first histogram bin at which the cumulative count reaches
    /// `ceil(N / 100)`.
    pub p1: i64,
    /// `floor(100 * mean)` of the scores.
    pub mean: i64,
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
    /// that could not read it (1 census, 2 timing, 3 tracks, 4 AV1, 5 `ftyp`, 6 codecs) and the
    /// reader (1 the crate's own, [`Error::Malformed`]; 2 isobmff-rs, [`Error::Container`]).
    /// When it fails, every other copy check has `ran: false`.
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
    /// The reference checks (`docs/reference.md`): SSIMULACRA2 against the crate's own decode
    /// and scale of the source, the temporal check, the source picture hash and the copy decode.
    /// All `ran: false` when `copy_readable` fails or `timing` did not run; `ssimulacra2` and
    /// `temporal` also when `decode` fails.
    pub reference: [Check; 4],
    /// The SSIMULACRA2 `p1` and `mean`; `None` when `reference.ssimulacra2` did not run.
    pub ssimulacra2: Option<Figures>,
    /// The codecs strings of the copy; `None` when `copy_readable` fails.
    pub codecs: Option<Codecs>,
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
        f.write_str(",\"ssimulacra2\":")?;
        match self.ssimulacra2 {
            Some(s) => write!(f, "{{\"p1\":{},\"mean\":{}}}", s.p1, s.mean)?,
            None => f.write_str("null")?,
        }
        f.write_str(",\"checks\":{")?;
        for (i, (key, c)) in self.checks().iter().enumerate() {
            let comma = if i == 0 { "" } else { "," };
            let [s0, s1] = c.summary;
            write!(f, "{comma}\"{key}\":[{},{},{s0},{s1}]", c.ran, c.pass)?;
        }
        // A `BoxPath` prints only ASCII letters, digits, spaces, `/`, `#` and `@`, and a codecs
        // string only letters, digits and `.`: nothing to escape.
        let t = self.tracks.as_ref();
        f.write_str("}")?;
        for (key, paths) in [
            (
                "metadata_unequal",
                t.map_or(&[][..], |t| t.unequal.as_slice()),
            ),
            ("metadata_items", t.map_or(&[][..], |t| t.items.as_slice())),
        ] {
            write!(f, ",\"{key}\":[")?;
            for (i, path) in paths.iter().enumerate() {
                let comma = if i == 0 { "" } else { "," };
                write!(f, "{comma}\"{path}\"")?;
            }
            f.write_str("]")?;
        }
        f.write_str(",\"metadata_item_count\":")?;
        or_null(f, t.map(|t| t.item_count))?;
        f.write_str(",\"codecs\":")?;
        match &self.codecs {
            Some(c) => {
                write!(f, "{{\"video\":\"{}\",\"dolby\":", c.video)?;
                match &c.dolby {
                    Some(d) => write!(f, "\"{d}\"")?,
                    None => f.write_str("null")?,
                }
                f.write_str(",\"audio\":[")?;
                for (i, a) in c.audio.iter().enumerate() {
                    let comma = if i == 0 { "" } else { "," };
                    write!(f, "{comma}\"{a}\"")?;
                }
                f.write_str("]}")?;
            }
            None => f.write_str("null")?,
        }
        let simd = match self.simd {
            Kernel::Scalar => "scalar",
            Kernel::ShaNi => "sha-ni",
            Kernel::Armv8 => "armv8",
        };
        write!(f, ",\"simd\":\"{simd}\"}}")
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
/// `params`, the `ftyp` brand check, the codecs strings of the copy, the size and SHA-256 of
/// each file, and last the reference checks (`docs/reference.md`) when the copy was readable and
/// `timing` ran. Nothing is deleted.
///
/// Memory: one step at a time, each within `limits.max_alloc` less the `unequal` and `items`
/// paths of [`tracks::check`] the record already holds; the codecs strings take 16 bytes each;
/// the `ftyp` check and the hashes allocate nothing. The cancel flag is checked between the
/// steps and inside each.
///
/// A copy that breaks a rule fails a [`Check`]. A copy that cannot be read fails
/// `copy_readable`: an [`Error::Malformed`] or [`Error::Container`] raised while the copy was
/// the file read last (each step reads the source first), a copy whose codecs strings cannot be
/// read included, and the other copy checks then have `ran: false`.
///
/// Errors: [`Error::InvalidParams`] for `params`; the source errors of each step, in step order
/// ([`census::census`] of the source first, so a source the census cannot read is an `Err`);
/// [`Error::LimitExceeded`], [`Error::Cancelled`] and [`Error::Io`] for either file;
/// [`Error::Internal`] on a defect in the crate.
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
        ssimulacra2: None,
        codecs: None,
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
    if let (true, Some(t), Some(k)) = (rec.copy_readable.pass, rec.timing, &rec.tracks) {
        boxes::check(cancel)?;
        let left = left(limits, k)?;
        // The codecs strings the record holds, as `codecs` charged them.
        let mut strings = 0;
        if let Some(c) = &rec.codecs {
            let video = 1 + usize::from(c.dolby.is_some());
            let names = c.audio.len().saturating_add(video).saturating_mul(CODEC);
            let list = c.audio.capacity().saturating_mul(size_of::<String>());
            strings = names.saturating_add(list);
        }
        let left = Limits {
            max_alloc: left
                .max_alloc
                .checked_sub(strings)
                .ok_or(Error::LimitExceeded)?,
            ..left
        };
        let target = t.rate.target;
        let (checks, figures) = reference::check(&mut s, &mut c, target, params, &left, cancel)?;
        (rec.reference, rec.ssimulacra2) = (checks, figures);
    }
    Ok(rec)
}

/// `limits` less the `unequal` and `items` paths of `t`, which the record holds.
fn left(limits: &Limits, t: &Tracks) -> Result<Limits, Error> {
    let held = t
        .unequal
        .capacity()
        .saturating_add(t.items.capacity())
        .saturating_mul(size_of::<BoxPath>());
    Ok(Limits {
        max_alloc: limits
            .max_alloc
            .checked_sub(held)
            .ok_or(Error::LimitExceeded)?,
        ..*limits
    })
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
    let left = left(limits, &t)?;
    rec.tracks = Some(t);
    boxes::check(cancel)?;
    *step = 4;
    rec.av1 = Some(av1::check(&mut *s, &mut *c, &p, &left, cancel)?);
    boxes::check(cancel)?;
    *step = 5;
    rec.ftyp = ftyp(c, cancel)?;
    boxes::check(cancel)?;
    *step = 6;
    // The copy's audio entries are the source's bytes, or for an `mp4a` of version 1 or 2 its
    // rewrite as version 0 (`tracks.metadata` compares them), so the source's are read first,
    // and a fault in them is the source's; their strings are dropped.
    let (mut spare, mut budget) = (left.max_alloc, left.max_alloc);
    codecs(s, false, &mut spare, cancel)?;
    rec.codecs = Some(codecs(c, true, &mut budget, cancel)?);
    Ok(())
}

/// The codecs strings of a copy (`docs/record.md`, Codecs), read with the crate's own box reader
/// from the `av1C` (and any `dvvC`) of the first video track and the `esds` of each `mp4a` track
/// (an `apac` track has no string),
/// each string charged to `budget`; with `copy` false, those of the audio tracks only, `video`
/// left empty. [`Error::Malformed`] when a string cannot be read: no video track, a video entry
/// other than `av01` or one without an `av1C` that starts with 0x81, a `dvvC` of fewer than 4
/// payload bytes, an audio entry other than `mp4a` or `apac`, or
/// one without an `esds` of the descriptors below; or a missing `mdia`, `hdlr`, `minf`, `stbl`
/// or `stsd` in a video or audio track.
fn codecs<R: Read + Seek>(
    r: &mut R,
    copy: bool,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<Codecs, Error> {
    let len = boxes::len(r)?;
    let (mut video, mut dolby, mut audio) = (None, None, Vec::new());
    let mut top = Children::file(len);
    while let Some(moov) = top.next(r, cancel)? {
        if moov.kind != *b"moov" {
            continue;
        }
        let mut traks = Children::of(&moov);
        while let Some(t) = traks.next(r, cancel)? {
            if t.kind != *b"trak" {
                continue;
            }
            let mdia = within(r, &t, b"mdia", cancel)?;
            let hdlr = within(r, &mdia, b"hdlr", cancel)?;
            // Version and flags, `pre_defined`, then `handler_type`.
            let handler = boxes::bytes::<_, 4>(r, hdlr.body.saturating_add(8), hdlr.end)?;
            if (handler != *b"vide" || video.is_some() || !copy) && handler != *b"soun" {
                continue;
            }
            let minf = within(r, &mdia, b"minf", cancel)?;
            let stbl = within(r, &minf, b"stbl", cancel)?;
            let stsd = within(r, &stbl, b"stsd", cancel)?;
            // Version and flags and `entry_count`, then the first entry.
            let e = boxes::header(r, stsd.body.saturating_add(8), stsd.end)?;
            match (&handler, &e.kind) {
                // The 78 bytes of a visual sample entry, then its children.
                (b"vide", b"av01") => {
                    let c = within(r, &skip(&e, 78), b"av1C", cancel)?;
                    // `marker` and `version`; `seq_profile` and `seq_level_idx_0`; `seq_tier_0`,
                    // `high_bitdepth`, `twelve_bit` and the chroma fields.
                    let [marker, p, f, _] = boxes::bytes::<_, 4>(r, c.body, c.end)?;
                    if marker != 0x81 {
                        return Err(Error::Malformed);
                    }
                    let tier = if f & 0x80 == 0 { 'M' } else { 'H' };
                    let (profile, level) = (p >> 5, p & 0x1F);
                    // `twelve_bit` counts in profile 2 only (AV1 5.5.2, `color_config`).
                    let depth = match (f & 0x40 != 0, f & 0x20 != 0 && profile == 2) {
                        (false, _) => 8,
                        (true, false) => 10,
                        (true, true) => 12,
                    };
                    video = Some(text(
                        format_args!("av01.{profile}.{level:02}{tier}.{depth:02}"),
                        budget,
                    )?);
                    // `dv_version_major` and `_minor`, then 7 bits `dv_profile` and 6 bits
                    // `dv_level`.
                    if let Some(d) = boxes::child(r, &skip(&e, 78), b"dvvC", cancel)? {
                        let [_, _, a, b] = boxes::bytes::<_, 4>(r, d.body, d.end)?;
                        let (profile, level) = (a >> 1, ((a & 1) << 5) | (b >> 3));
                        let s = text(format_args!("dav1.{profile:02}.{level:02}"), budget)?;
                        dolby = Some(s);
                    }
                }
                // The 28 bytes of an audio sample entry of version 0, then its children; an entry
                // of version 1 or 2 is read as the entry of version 0 the copy holds.
                (b"soun", b"mp4a") => {
                    let version = boxes::bytes::<_, 2>(r, e.start.saturating_add(16), e.end)?;
                    let s = if matches!(version, [0, 1 | 2]) {
                        rewritten(r, &e, budget, cancel)?
                    } else {
                        let esds = within(r, &skip(&e, 28), b"esds", cancel)?;
                        mp4a(r, &esds, budget)?
                    };
                    boxes::push(&mut audio, s, budget)?;
                }
                // Apple Positional Audio has no string here. The copy keeps the source's track
                // flags and order, and Chromium Media Source rejects a file with an `apac`
                // track. `tracks` compares the entry byte for byte.
                (b"soun", b"apac") => {}
                _ => return Err(Error::Malformed),
            }
        }
    }
    let video = match video {
        Some(v) => v,
        None if !copy => String::new(),
        None => return Err(Error::Malformed),
    };
    Ok(Codecs {
        video,
        dolby,
        audio,
    })
}

/// The codecs string of the `mp4a` entry `e` of version 1 or 2, read from its rewrite as an entry
/// of version 0 (`docs/plans/2026-12-14-quicktime-mp4a.md`), whose children start at 36.
fn rewritten<R: Read + Seek>(
    r: &mut R,
    e: &Header,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<String, Error> {
    let whole = isobmff::Extent {
        offset: e.start,
        length: e.end.saturating_sub(e.start),
    };
    let mut buf = Vec::new();
    av1::read_into(r, whole, &mut buf, *budget / 2)?;
    // A source entry the rule refuses was refused by the source checks; in the copy it is a fault.
    let Ok(Some(v0)) = crate::mp4a::rewrite(&buf) else {
        return Err(Error::Malformed);
    };
    let end = u64::try_from(v0.len()).map_err(|_| Error::Malformed)?;
    let h = Header {
        kind: *b"mp4a",
        start: 0,
        body: 8,
        end,
    };
    let mut c = std::io::Cursor::new(v0);
    let esds = within(&mut c, &skip(&h, 28), b"esds", cancel)?;
    mp4a(&mut c, &esds, budget)
}

/// The first child of `h` of type `kind`; [`Error::Malformed`] when there is none.
fn within<R: Read + Seek>(
    r: &mut R,
    h: &Header,
    kind: &[u8; 4],
    cancel: &AtomicBool,
) -> Result<Header, Error> {
    boxes::child(r, h, kind, cancel)?.ok_or(Error::Malformed)
}

/// `h` with its children `n` bytes into its payload.
fn skip(h: &Header, n: u64) -> Header {
    Header {
        body: h.body.saturating_add(n),
        ..*h
    }
}

/// `args` as a string, charged [`CODEC`] bytes of `budget`.
fn text(args: fmt::Arguments<'_>, budget: &mut usize) -> Result<String, Error> {
    *budget = budget.checked_sub(CODEC).ok_or(Error::LimitExceeded)?;
    let mut s = String::new();
    s.try_reserve_exact(CODEC)
        .map_err(|_| Error::LimitExceeded)?;
    // Writing to a `String` does not fail.
    let _ = s.write_fmt(args);
    Ok(s)
}

/// The codecs string of the `esds` `h` (ISO/IEC 14496-1 7.2.6.5 and 7.2.6.6, ISO/IEC 14496-3
/// 1.6.2.1): its `ES_Descriptor` (tag 3), whose `DecoderConfigDescriptor` (tag 4) gives the
/// object type; for MPEG-4 audio (0x40) its `DecoderSpecificInfo` (tag 5), an
/// `AudioSpecificConfig` whose first 5 bits are the audio object type, 31 meaning 32 plus the
/// next 6 bits.
fn mp4a<R: Read + Seek>(r: &mut R, h: &Header, budget: &mut usize) -> Result<String, Error> {
    // Version and flags.
    let (pos, end) = descriptor(r, h.body.saturating_add(4), h.end, 3)?;
    // `ES_ID`, then the flags of `dependsOn_ES_ID`, a URL and `OCR_ES_Id`.
    let [_, _, flags] = boxes::bytes::<_, 3>(r, pos, end)?;
    let mut at = pos.saturating_add(3);
    if flags & 0x80 != 0 {
        at = at.saturating_add(2);
    }
    if flags & 0x40 != 0 {
        let [n] = boxes::bytes::<_, 1>(r, at, end)?;
        at = at.saturating_add(1).saturating_add(u64::from(n));
    }
    if flags & 0x20 != 0 {
        at = at.saturating_add(2);
    }
    let (pos, end) = descriptor(r, at, end, 4)?;
    let [object] = boxes::bytes::<_, 1>(r, pos, end)?;
    if object != 0x40 {
        return text(format_args!("mp4a.{object:02X}"), budget);
    }
    // `objectTypeIndication`, `streamType`, `bufferSizeDB`, `maxBitrate`, `avgBitrate`.
    let (pos, end) = descriptor(r, pos.saturating_add(13), end, 5)?;
    let [b0] = boxes::bytes::<_, 1>(r, pos, end)?;
    let aot = match b0 >> 3 {
        31 => {
            let [_, b1] = boxes::bytes::<_, 2>(r, pos, end)?;
            (((b0 & 7) << 3) | (b1 >> 5)).saturating_add(32)
        }
        a => a,
    };
    text(format_args!("mp4a.40.{aot}"), budget)
}

/// The payload `(start, end)` of the descriptor at `pos`, which must be of tag `tag` and end by
/// `end`: the tag byte, then a size of 1 to 4 bytes of 7 bits each, the high bit set on all but
/// the last.
fn descriptor<R: Read + Seek>(r: &mut R, pos: u64, end: u64, tag: u8) -> Result<(u64, u64), Error> {
    let [t] = boxes::bytes::<_, 1>(r, pos, end)?;
    if t != tag {
        return Err(Error::Malformed);
    }
    let (mut size, mut at) = (0u64, pos.saturating_add(1));
    for _ in 0..4 {
        let [b] = boxes::bytes::<_, 1>(r, at, end)?;
        at = at.saturating_add(1);
        size = (size << 7) | u64::from(b & 0x7F);
        if b & 0x80 == 0 {
            let stop = at
                .checked_add(size)
                .filter(|&s| s <= end)
                .ok_or(Error::Malformed)?;
            return Ok((at, stop));
        }
    }
    Err(Error::Malformed)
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
    use crate::av1::tests::{
        decodable, decodable_dv_pair, decodable_pair, pair, video, video_copy,
    };
    use crate::boxes::build::{bx, entry as visual, fbx, moov, trak};
    use crate::dovi_carry::tests::dm_rpu;
    use crate::rate::Stats;
    use std::io::Cursor;
    use std::slice::from_ref;

    static GO: AtomicBool = AtomicBool::new(false);

    const L: Limits = Limits::new(64 << 20);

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

    /// The writer's copy of a source hevc-rs decodes passes the AV1, `ftyp` and four reference
    /// checks.
    #[test]
    fn writer_copy() {
        let (src, copy) = decodable_pair();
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
        // Three frames kept, no source hash SEI, every copy frame decoded.
        assert_eq!(r.timing.map(|t| t.rate.kept), Some(3));
        let [ssimulacra2, temporal, source_hash, decode] = r.reference;
        assert!(ssimulacra2.ran && ssimulacra2.pass, "{:?}", r.reference);
        assert!(temporal.ran && temporal.pass, "{:?}", r.reference);
        assert_eq!(source_hash, ok(0, -1));
        assert_eq!(decode, ok(3, -1));
        assert!(r.ssimulacra2.is_some());
        // The test writer keeps the source's `tkhd` size, so `tracks.headers` fails (bit 2) and
        // the record does not pass; every other check does.
        let headers = r.tracks.as_ref().map(|t| t.headers);
        assert_eq!(headers, Some(fails(4, 1)));
        assert!(!r.pass(), "{r:?}");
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
        // The `enc_with` `av1C`: profile 0, `seq_level_idx_0` 0, tier 0, 8 bits; no audio.
        let codecs = Codecs {
            video: "av01.0.00M.08".to_string(),
            dolby: None,
            audio: Vec::new(),
        };
        assert_eq!(r.codecs, Some(codecs));
    }

    /// The writer's copy of a Dolby Vision 8.4 source hevc-rs decodes, with the T.35 metadata OBU
    /// of each RPU and a `dvvC` of profile 10 at level 1, passes `tracks.dolby`, the AV1 checks
    /// and the reference checks, and its Dolby Vision codecs string is `dav1.10.01`.
    #[test]
    fn dolby_vision_record() {
        let rpus = [dm_rpu(1, None), dm_rpu(0, None), dm_rpu(0, None)];
        let (src, copy) = decodable_dv_pair(&rpus);
        // The source decode part less the 32 MiB held for the RPUs must still hold the decoder.
        let l = Limits::new(128 << 20);
        let r = check_av1(Cursor::new(&src), Cursor::new(&copy), &P24, &l, &GO).unwrap();
        let t = r.tracks.as_ref().unwrap();
        assert_eq!(t.dolby, ok(0, 1), "{r:?}");
        let a = r.av1.unwrap();
        for c in [a.colour, a.level, a.limits, a.metadata] {
            assert!(c.ran && c.pass, "{a:?}");
        }
        assert_eq!(a.metadata, ok(0, -1));
        let dolby = r.codecs.as_ref().and_then(|c| c.dolby.as_deref());
        assert_eq!(dolby, Some("dav1.10.01"));
        // As in `writer_copy`, the test writer keeps the source's `tkhd` size, so
        // `tracks.headers` fails (bit 2) and the record does not pass; no other check fails.
        assert_eq!(t.headers, fails(4, 1));
        let failed: Vec<&str> = r
            .checks()
            .iter()
            .filter(|(_, c)| !(c.ran && c.pass))
            .map(|(k, _)| *k)
            .collect();
        assert_eq!(failed, ["tracks.headers"], "{r:?}");
        assert!(!r.pass());
    }

    /// A copy coded inter by av1-rs's video encoder (a key unit, then an inter unit, then a key
    /// unit) passes the AV1 checks, and the reference decode check decodes all three units.
    #[test]
    fn inter_copy_decodes() {
        let src = decodable();
        let (units, av1c) = video(&[Vec::new(), Vec::new(), Vec::new()]);
        assert!(units[0].0 && !units[1].0);
        let copy = video_copy(&src, &units, &av1c);
        let r = run(&src, &copy).unwrap();
        let a = r.av1.unwrap();
        for c in [a.config, a.size, a.frames, a.flags, a.limits] {
            assert!(c.ran && c.pass, "{a:?}");
        }
        assert_eq!(r.reference[3], ok(3, -1), "{:?}", r.reference);
    }

    /// An `ES_Descriptor` in an `esds` with the object type `object` and the
    /// `AudioSpecificConfig` `asc`; `wide` writes each descriptor size in 4 bytes.
    fn esds(object: u8, asc: &[u8], wide: bool) -> Vec<u8> {
        let d = |tag: u8, body: &[u8]| {
            let n = u8::try_from(body.len()).unwrap();
            let size = if wide {
                vec![0x80, 0x80, 0x80, n]
            } else {
                vec![n]
            };
            [&[tag][..], &size[..], body].concat()
        };
        let dsi = d(5, asc);
        let fixed = [object, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let dcd = d(4, &[&fixed[..], &dsi[..]].concat());
        fbx(b"esds", 0, &d(3, &[&[0, 1, 0][..], &dcd[..]].concat()))
    }

    /// The codecs strings of a file with the video `entry` and an `mp4a` entry of each of
    /// `audio`, the children after the 28 bytes of an audio sample entry.
    fn codecs_of(entry: &[u8], audio: &[Vec<u8>]) -> Result<Codecs, Error> {
        codecs_as(entry, audio, true)
    }

    /// [`codecs_of`], read as the copy or, with `copy` false, as the source.
    fn codecs_as(entry: &[u8], audio: &[Vec<u8>], copy: bool) -> Result<Codecs, Error> {
        let mut traks = vec![trak(1, b"vide", entry, &[])];
        for (id, kids) in (2..).zip(audio) {
            let mut body = vec![0u8; 28];
            body[7] = 1;
            body.extend_from_slice(kids);
            traks.push(trak(id, b"soun", &bx(b"mp4a", &body), &[]));
        }
        let f = [bx(b"ftyp", b"iso6\0\0\0\0"), moov(&traks)].concat();
        let mut budget = L.max_alloc;
        codecs(&mut Cursor::new(f), copy, &mut budget, &GO)
    }

    fn av01(av1c: &[u8]) -> Vec<u8> {
        visual(b"av01", &[bx(b"av1C", av1c)])
    }

    #[test]
    fn codecs_strings() {
        let lc = esds(0x40, &[0x11, 0x90], false);
        // Profile 2, level 13, tier 1, 12 bits; AAC-LC (2) with 1-byte and 4-byte sizes, an
        // escaped type (31: 32 + 10, USAC), and an object type other than MPEG-4 audio.
        let usac = esds(0x40, &[0xF9, 0x40], true);
        let mp3 = esds(0x6B, &[], false);
        let c = codecs_of(
            &av01(&[0x81, 0x4D, 0xE0, 0]),
            &[lc.clone(), esds(0x40, &[0x11, 0x90], true), usac, mp3],
        )
        .unwrap();
        assert_eq!(c.video, "av01.2.13H.12");
        assert_eq!(c.audio, ["mp4a.40.2", "mp4a.40.2", "mp4a.40.42", "mp4a.6B"]);
        let video = |av1c: &[u8]| codecs_of(&av01(av1c), &[]);
        // `twelve_bit` outside profile 2.
        assert_eq!(
            video(&[0x81, 0x2D, 0xE0, 0]).unwrap().video,
            "av01.1.13H.10"
        );
        assert_eq!(
            video(&[0x81, 0x08, 0x40, 0]).unwrap().video,
            "av01.0.08M.10"
        );
        // `twelve_bit` without `high_bitdepth`.
        assert_eq!(
            video(&[0x81, 0x1F, 0x20, 0]).unwrap().video,
            "av01.0.31M.08"
        );
        // The Dolby Vision string from a `dvvC` after the `av1C`: profile 10 at levels 9 and 32;
        // none without one; a `dvvC` too short to hold the level.
        assert_eq!(video(&[0x81, 0, 0, 0]).unwrap().dolby, None);
        let dv = |dvvc: &[u8]| {
            let entry = visual(b"av01", &[bx(b"av1C", &[0x81, 0, 0, 0]), bx(b"dvvC", dvvc)]);
            codecs_of(&entry, &[]).map(|c| c.dolby)
        };
        let mut level9 = [0u8; 24];
        level9[..5].copy_from_slice(&[1, 0, 0x14, 0x4D, 0x40]);
        assert_eq!(dv(&level9), Ok(Some("dav1.10.09".to_string())));
        assert_eq!(
            dv(&[1, 0, 0x15, 0x05, 0x40]),
            Ok(Some("dav1.10.32".to_string()))
        );
        assert_eq!(dv(&[1, 0, 0x14]), Err(Error::Malformed));
        // An ES_Descriptor with `dependsOn_ES_ID`, a URL of 2 bytes and `OCR_ES_Id`.
        let dsi = [5, 2, 0x11, 0x90];
        let dcd = [&[4, 17, 0x40, 0x15][..], &[0; 11], &dsi].concat();
        let es = [
            &[3, 29, 0, 1, 0xE0, 0, 2, 2, b'a', b'b', 0, 3][..],
            &dcd[..],
        ]
        .concat();
        let c = codecs_of(&av01(&[0x81, 0, 0, 0]), &[fbx(b"esds", 0, &es)]).unwrap();
        assert_eq!(c.audio, ["mp4a.40.2"]);
        // What cannot be read: no `av1C`, another marker, a short `av1C`; no `esds`, an MPEG-4
        // audio `esds` without `DecoderSpecificInfo`, a wrong tag, a size past the box, a size
        // of 5 bytes, an escaped type with no second byte; no video track.
        let bad = Err(Error::Malformed);
        assert_eq!(codecs_of(&visual(b"av01", &[]), &[]), bad);
        assert_eq!(video(&[0x01, 0, 0, 0]), bad);
        assert_eq!(video(&[0x81, 0, 0]), bad);
        let ok_video = av01(&[0x81, 0, 0, 0]);
        let no_dsi = [&[4, 13, 0x40][..], &[0; 12]].concat();
        let size5 = [3, 0x80, 0x80, 0x80, 0x80, 0];
        for kids in [
            Vec::new(),
            fbx(b"esds", 0, &[&[3, 18, 0, 1, 0][..], &no_dsi[..]].concat()),
            fbx(b"esds", 0, &[&[4, 18, 0, 1, 0][..], &no_dsi[..]].concat()),
            fbx(b"esds", 0, &[3, 40, 0, 1, 0]),
            fbx(b"esds", 0, &size5),
            esds(0x40, &[0xF9], false),
        ] {
            assert_eq!(codecs_of(&ok_video, from_ref(&kids)), bad);
            // Read as the source: the same fault, which step 6 then reports as the source's.
            assert_eq!(codecs_as(&ok_video, &[kids], false), bad);
        }
        // The source: its audio only, so an HEVC video track is not read.
        let hevc = visual(b"hvc1", &[]);
        let src = codecs_as(&hevc, &[lc], false).unwrap();
        assert_eq!(src.video, "");
        assert_eq!(src.audio, ["mp4a.40.2"]);
        let file =
            |traks: &[Vec<u8>]| Cursor::new([bx(b"ftyp", b"iso6\0\0\0\0"), moov(traks)].concat());
        let mut budget = L.max_alloc;
        assert_eq!(codecs(&mut file(&[]), true, &mut budget, &GO), bad);
        // Each string is charged.
        let mut budget = CODEC - 1;
        let one = [trak(1, b"vide", &ok_video, &[])];
        let r = codecs(&mut file(&one), true, &mut budget, &GO);
        assert_eq!(r, Err(Error::LimitExceeded));
    }

    /// The codecs string of a version 1 entry, whose `esds` is in a `wave` child, is read from
    /// the rewritten entry.
    #[test]
    fn quicktime_codecs() {
        let fixed: [u8; 28] = [
            0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 16, 0xFF, 0xFE, 0, 0, 0xAC,
            0x44, 0, 0,
        ];
        let inner = [
            bx(b"frma", b"mp4a"),
            esds(0x40, &[0x11, 0x90], false),
            bx(&[0; 4], &[]),
        ]
        .concat();
        let body = [&fixed[..], &[0; 16], &bx(b"wave", &inner)[..]].concat();
        let mut entry = bx(b"mp4a", &body);
        let codecs_of_entry = |entry: &[u8]| {
            let traks = [
                trak(1, b"vide", &av01(&[0x81, 0, 0, 0]), &[]),
                trak(2, b"soun", entry, &[]),
            ];
            let f = [bx(b"ftyp", b"iso6\0\0\0\0"), moov(&traks)].concat();
            let mut budget = L.max_alloc;
            codecs(&mut Cursor::new(f), true, &mut budget, &GO)
        };
        assert_eq!(codecs_of_entry(&entry).unwrap().audio, ["mp4a.40.2"]);
        // A channel count of 0 is not an entry the rule accepts: in the copy, a fault.
        entry[24..26].copy_from_slice(&[0, 0]);
        assert_eq!(codecs_of_entry(&entry), Err(Error::Malformed));
    }

    #[test]
    fn apac_has_no_codecs_string() {
        let body = [
            &[0, 0, 0, 0, 0, 0, 0, 1][..],
            &[0; 20],
            &esds(0x40, &[0x11, 0x90], false),
        ]
        .concat();
        let traks = [
            trak(1, b"vide", &av01(&[0x81, 0, 0, 0]), &[]),
            trak(2, b"soun", &bx(b"mp4a", &body), &[]),
            trak(3, b"soun", &bx(b"apac", &[0; 28]), &[]),
        ];
        let f = [bx(b"ftyp", b"iso6\0\0\0\0"), moov(&traks)].concat();
        for copy in [true, false] {
            let mut budget = L.max_alloc;
            let c = codecs(&mut Cursor::new(&f), copy, &mut budget, &GO).unwrap();
            assert_eq!(c.audio, ["mp4a.40.2"]);
        }
    }

    #[test]
    fn unreadable_codecs() {
        // A copy whose `av1C` is renamed: the AV1 `config` check fails, then the codecs step
        // cannot read the copy.
        let (src, copy) = pair();
        let p = copy.windows(4).position(|w| w == b"av1C").unwrap();
        let mut c = copy;
        c[p..p + 4].copy_from_slice(b"av1X");
        let r = run(&src, &c).unwrap();
        assert_eq!(r.copy_readable, fails(6, 1));
        assert!(r.av1.is_none() && r.codecs.is_none());
        assert!(r.to_json().contains(",\"codecs\":null,"));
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
        let none = Limits::new(0);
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

    /// A record with every check passing but the reference checks, a metadata path whose box
    /// type holds `"`, `\` and `/`, an iTunes `©xyz` item path and two audio tracks.
    fn fixed() -> Record {
        let mut steps = [([0; 4], 0); 6];
        steps[0] = (*b"moov", 0);
        steps[1] = (*b"a\"\\/", 1);
        let path = BoxPath {
            track: None,
            steps,
            depth: 2,
        };
        let mut steps = [([0; 4], 0); 6];
        for (s, kind) in steps
            .iter_mut()
            .zip([b"moov", b"udta", b"meta", b"ilst", b"\xa9xyz"])
        {
            *s = (*kind, 0);
        }
        let item = BoxPath {
            track: None,
            steps,
            depth: 5,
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
                items: vec![item],
                item_count: 4,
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
            ssimulacra2: None,
            codecs: Some(Codecs {
                video: "av01.0.01M.08".to_string(),
                dolby: None,
                audio: vec!["mp4a.40.2".to_string(), "mp4a.40.5".to_string()],
            }),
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
        let parts: [&str; 21] = [
            "{\"v\":1,\"rendition\":\"av1\",",
            "\"params\":{\"short_side_cap\":360,\"full_frame_rate\":false,\"q\":75,\"r\":0},",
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
            "\"q_idx\":{\"min\":45,\"max\":83,\"lowered\":2},\"ssimulacra2\":null,",
            "\"checks\":{\"copy_readable\":[true,true,0,-1],",
            "\"census.source\":[true,true,1,-1],\"census.copy\":[true,true,1,-1],",
            "\"timing.frame_count\":[true,true,3,3],\"timing.pts\":[true,true,0,-1],",
            "\"timing.edit_list\":[true,true,0,0],\"timing.av_offset\":[true,true,1,0]",
            &tracks,
            &av1,
            ",\"ftyp\":[true,true,0,5]",
            &reference,
            "},\"metadata_unequal\":[\"moov/61225c2f#1\"],",
            "\"metadata_items\":[\"moov/udta/meta/ilst/a978797a#0\"],",
            "\"metadata_item_count\":4,",
            "\"codecs\":{\"video\":\"av01.0.01M.08\",\"dolby\":null,",
            "\"audio\":[\"mp4a.40.2\",\"mp4a.40.5\"]},\"simd\":\"sha-ni\"}",
        ];
        let want = parts.concat();
        assert_eq!(fixed().to_json(), want);
        // The SSIMULACRA2 figures, right after `q_idx`.
        let mut r = fixed();
        r.ssimulacra2 = Some(Figures {
            p1: 7012,
            mean: 8576,
        });
        let json = r.to_json();
        let figures = ",\"lowered\":2},\"ssimulacra2\":{\"p1\":7012,\"mean\":8576},\"checks\":{";
        assert!(json.contains(figures), "{json}");
        // No audio track; no tracks or codecs (an unreadable copy).
        let mut r = fixed();
        if let Some(c) = r.codecs.as_mut() {
            c.audio.clear();
        }
        let json = r.to_json();
        assert!(json.contains(",\"audio\":[]},"), "{json}");
        r.tracks = None;
        r.codecs = None;
        let json = r.to_json();
        let none = ",\"metadata_items\":[],\"metadata_item_count\":null,\"codecs\":null,";
        assert!(json.contains(none), "{json}");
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
