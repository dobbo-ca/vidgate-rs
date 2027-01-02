//! The sample census, the sample-entry walk, the timing checks, the track and box checks, the
//! AV1 bitstream checks and the record over real copies (`docs/testing.md`, Copies): fragmented
//! AV1 copies made by vidcopy-rs's pipeline tests at a pinned commit, so the census reads `trun`
//! boxes from real files. `VIDGATE_COPIES` is the directory that the `copies` stage of
//! `.github/ci/Dockerfile` fills; the timing, track and AV1 checks and the record also read the
//! source fixtures from `VIDGATE_FIXTURES`.

use std::fs::File;
use std::io::{BufReader, Cursor};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use vidgate::{Error, Feature, Limits, Params};

/// Every copy, with its video sample count (the kept frames).
const COPIES: [(&str, u64); 13] = [
    ("m4.av1.mp4", 60),
    ("m4a.av1.mp4", 60),
    ("hdr.av1.mp4", 30),
    ("m4_full.av1.mp4", 120),
    ("m4a_full.av1.mp4", 60),
    ("tapt.av1.mp4", 3),
    ("hdr_boxes.av1.mp4", 3),
    ("unspec.av1.mp4", 3),
    ("bt601_625.av1.mp4", 3),
    ("bt601_525.av1.mp4", 3),
    ("pq.av1.mp4", 3),
    ("pq_sei.av1.mp4", 3),
    ("pq_boxes.av1.mp4", 3),
];

/// The source fixture of each copy, in the order of `COPIES`, and whether it has an audio track
/// (the `_full` fixtures carry AAC).
const SOURCES: [(&str, bool); 13] = [
    ("m4.mov", false),
    ("m4a.mov", false),
    ("hdr.mov", false),
    ("m4_full.mp4", true),
    ("m4a_full.mp4", true),
    ("tapt.mov", false),
    ("hdr_boxes.mov", false),
    ("unspec.mov", false),
    ("bt601_625.mov", false),
    ("bt601_525.mov", false),
    ("pq.mov", false),
    ("pq_sei.mov", false),
    ("pq_boxes.mov", false),
];

/// The short-side cap each copy was made with.
const CAPS: [u32; 13] = [
    360, 360, 360, 360, 360, 180, 360, 360, 360, 360, 360, 360, 360,
];

/// The copies of the 10-bit sources (`hdr`, `hdr_boxes`, `pq`, `pq_sei`, `pq_boxes`), in the
/// order of `COPIES`.
const TEN_BIT: [bool; 13] = [
    false, false, true, false, false, false, true, false, false, false, true, true, true,
];

/// The reference path of `check_av1` needs the default split (`docs/reference.md`, Memory).
const LIMITS: Limits = Limits::new(794 << 20);

/// The parameters vidcopy-rs made a copy with: its cap, no opt-in, quality 75, first try.
fn params(cap: u32) -> Params {
    Params {
        short_side_cap: Some(cap),
        full_frame_rate: false,
        q: 75,
        r: 0,
    }
}

fn open(name: &str) -> BufReader<File> {
    let dir = PathBuf::from(std::env::var_os("VIDGATE_COPIES").expect("VIDGATE_COPIES"));
    BufReader::new(File::open(dir.join(name)).expect(name))
}

/// The length of the file `name` in the directory of the variable `var`.
fn size(var: &str, name: &str) -> u64 {
    let dir = PathBuf::from(std::env::var_os(var).expect(var));
    std::fs::metadata(dir.join(name)).expect(name).len()
}

fn fixture(name: &str) -> BufReader<File> {
    let dir = PathBuf::from(std::env::var_os("VIDGATE_FIXTURES").expect("VIDGATE_FIXTURES"));
    BufReader::new(File::open(dir.join(name)).expect(name))
}

#[test]
fn census_agrees_on_every_copy() {
    let cancel = AtomicBool::new(false);
    for (name, frames) in COPIES {
        let c = vidgate::census::census(open(name), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(c.pass(), "{name}: {c:?}");
        assert!(
            c.own
                .first()
                .is_some_and(|t| t.samples == frames && t.bytes > 0),
            "{name}: {c:?}"
        );
    }
}

#[test]
fn every_copy_video_entry_passes() {
    let cancel = AtomicBool::new(false);
    for (name, _) in COPIES {
        let checks = vidgate::entry::source(open(name), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(checks.len(), 1, "{name}");
        let c = &checks[0];
        assert!(c.pass(), "{name}: {c:?}");
        assert_eq!(c.kind, *b"av01", "{name}");
        assert!(
            c.children.iter().any(|k| k.kind == *b"av1C"),
            "{name}: {c:?}"
        );
    }
}

/// vidcopy-rs made the copies at its default 30 fps limit (`full_frame_rate` false), so the
/// check runs without the opt-in.
#[test]
fn timing_passes_on_every_copy() {
    let cancel = AtomicBool::new(false);
    for ((source, audio), (name, frames)) in SOURCES.into_iter().zip(COPIES) {
        let t = vidgate::timing::check(fixture(source), open(name), false, &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in [t.frame_count, t.pts, t.edit_list, t.av_offset] {
            assert!(c.ran && c.pass, "{name}: {t:?}");
        }
        let k = i64::try_from(frames).unwrap();
        assert_eq!(t.frame_count.summary, [k, k], "{name}");
        // The video track, and the audio track when the source has one.
        assert_eq!(t.av_offset.summary, [1 + i64::from(audio), 0], "{name}");
    }
}

/// Every track and box check runs and passes, `metadata` included: the QuickTime `minf` `hdlr`
/// of the MOV sources is a data handler, which a copy leaves out.
#[test]
fn tracks_pass_on_every_copy() {
    let cancel = AtomicBool::new(false);
    // The `sidx`, `rotation` and `dolby` summaries of each copy.
    let want: [[[i64; 2]; 3]; 13] = [
        [[1, 0], [1, 0], [60, 0]],
        [[1, 0], [1, 0], [60, 0]],
        [[1, 0], [1, 0], [30, 0]],
        [[2, 0], [2, 0], [120, 0]],
        [[1, 0], [2, 0], [60, 0]],
        [[1, 0], [1, 0], [3, 0]],
        [[1, 0], [1, 0], [3, 0]],
        [[1, 0], [1, 0], [3, 0]],
        [[1, 0], [1, 0], [3, 0]],
        [[1, 0], [1, 0], [3, 0]],
        [[1, 0], [1, 0], [3, 0]],
        [[1, 0], [1, 0], [3, 0]],
        [[1, 0], [1, 0], [3, 0]],
    ];
    for (((source, _), (name, _)), summaries) in SOURCES.into_iter().zip(COPIES).zip(want) {
        let t = vidgate::tracks::check(fixture(source), open(name), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in [
            t.tracks, t.samples, t.headers, t.rotation, t.colour, t.entry, t.aperture, t.metadata,
            t.sidx, t.dolby,
        ] {
            assert!(c.ran && c.pass, "{name}: {t:?}");
        }
        let got = [t.sidx.summary, t.rotation.summary, t.dolby.summary];
        assert_eq!(got, summaries, "{name}");
    }
}

/// Every AV1 bitstream check, metadata included, runs and passes on every copy (no rate opt-in),
/// at the short-side cap each copy was made with.
#[test]
fn av1_passes_on_every_copy() {
    // The VUI code points `(primaries, transfer, matrix)` of each copy's source, from `make.sh`.
    const CODES: [(i64, i64, i64); 13] = [
        (1, 1, 1),
        (1, 1, 1),
        (9, 18, 9),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 1),
        (9, 18, 9),
        (2, 2, 2),
        (5, 6, 5),
        (6, 6, 6),
        (9, 16, 9),
        (9, 16, 9),
        (9, 16, 9),
    ];
    let cancel = AtomicBool::new(false);
    // The `level` summary of each copy: pass, and the declared `seq_level_idx`.
    let want: [[i64; 2]; 13] = [
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
        // Level 2.0: the level table's lowest level that holds the small `tapt` copy.
        [0, 0],
        [0, 1],
        // The six colour copies are 3 frames at 320x180: level 2.0.
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
    ];
    for (((source, _), (name, _)), ((cap, level), (p, t, m))) in SOURCES
        .into_iter()
        .zip(COPIES)
        .zip(CAPS.into_iter().zip(want).zip(CODES))
    {
        let a = vidgate::av1::check(fixture(source), open(name), &params(cap), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in [
            a.config, a.colour, a.size, a.frames, a.flags, a.level, a.limits, a.btrt, a.metadata,
        ] {
            assert!(c.ran && c.pass, "{name}: {a:?}");
        }
        assert_eq!(a.level.summary, level, "{name}");
        // The copy carries the source's code points, all of limited range.
        assert_eq!(
            a.colour.summary,
            [0, (p << 33) | (t << 17) | (m << 1)],
            "{name}"
        );
    }
}

/// The record of every copy: every check runs, the reference checks included, and every
/// record passes.
#[test]
fn check_av1_on_every_copy() {
    let cancel = AtomicBool::new(false);
    for (i, ((source, audio), (name, frames))) in SOURCES.into_iter().zip(COPIES).enumerate() {
        let r = vidgate::check_av1(
            fixture(source),
            open(name),
            &params(CAPS[i]),
            &LIMITS,
            &cancel,
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let t = r.timing.unwrap_or_else(|| panic!("{name}: {r:?}"));
        let k = r.tracks.as_ref().unwrap_or_else(|| panic!("{name}: {r:?}"));
        let a = r.av1.unwrap_or_else(|| panic!("{name}: {r:?}"));
        for c in [
            r.copy_readable,
            r.census[0],
            r.census[1],
            t.frame_count,
            t.pts,
            t.edit_list,
            t.av_offset,
            k.tracks,
            k.samples,
            k.headers,
            k.rotation,
            k.colour,
            k.entry,
            k.aperture,
            k.metadata,
            k.sidx,
            k.dolby,
            a.config,
            a.colour,
            a.size,
            a.frames,
            a.flags,
            a.level,
            a.limits,
            a.btrt,
            a.metadata,
            r.ftyp,
        ] {
            assert!(c.ran && c.pass, "{name}: {r:?}");
        }
        for c in r.reference {
            assert!(c.ran, "{name}: {r:?}");
        }
        let [ssim, temporal, hash, decode] = r.reference;
        assert!(hash.pass && decode.pass, "{name}: {r:?}");
        assert_eq!(
            decode.summary,
            [i64::try_from(frames).unwrap(), -1],
            "{name}"
        );
        let s = r.ssimulacra2.unwrap_or_else(|| panic!("{name}: {r:?}"));
        let (pass, bytes, src) = (r.pass(), r.copy.size, r.source.size);
        print!("{name}: pass {pass}, bytes {bytes} source {src}, ");
        println!(
            "SSIMULACRA2 {ssim:?} p1 {} mean {}, temporal {temporal:?}",
            s.p1, s.mean
        );
        assert!(r.pass(), "{name}: {r:?}");
        // The writer's brand rule: `iso6` for the two copies with an AAC track, whose `roll`
        // group the copy carries as an `sbgp` in each audio `traf`; `iso5` for the others.
        assert_eq!(r.ftyp.summary, [0, 5 + i64::from(audio)], "{name}");
        // Quality 75 and the encoder rate cap's steps below it (60, 45), at the copy's bit depth.
        let ladder: [u8; 3] = if TEN_BIT[i] {
            [75, 111, 147]
        } else {
            [70, 107, 144]
        };
        let q = a.q_idx.unwrap_or_else(|| panic!("{name}: {a:?}"));
        assert!(
            ladder.contains(&q.min) && ladder.contains(&q.max),
            "{name}: {q:?}"
        );
        assert!(q.lowered <= frames, "{name}: {q:?}");
        assert_eq!(r.source.size, size("VIDGATE_FIXTURES", source), "{name}");
        assert_eq!(r.copy.size, size("VIDGATE_COPIES", name), "{name}");
        assert_eq!(r.params, params(CAPS[i]), "{name}");
        // The `av1C` facts the AV1 checks passed: profile 0, tier 0, the declared level and the
        // source depth; ffmpeg's AAC encoder writes AAC-LC (audio object type 2).
        let depth = if TEN_BIT[i] { 10 } else { 8 };
        let video = format!("av01.0.{:02}M.{depth:02}", a.level.summary[1]);
        let codecs = r.codecs.as_ref().unwrap_or_else(|| panic!("{name}: {r:?}"));
        assert_eq!(codecs.video, video, "{name}");
        let want: &[&str] = if audio { &["mp4a.40.2"] } else { &[] };
        assert_eq!(codecs.audio, want, "{name}");
        // The copy's metadata equals the source's, so no item differs. The fixtures set no tag:
        // the MOV ones drop all metadata, the MP4 ones are written bit-exact.
        assert!(k.items.is_empty(), "{name}: {k:?}");
        assert_eq!(k.item_count, 0, "{name}");
        assert!(
            r.to_json().starts_with("{\"v\":1,\"rendition\":\"av1\","),
            "{name}"
        );
    }
}

/// The copies of the QuickTime sources with an AAC `mp4a` entry of version 1 or 2 (`aac_v1.mov`,
/// `aac_late.mov`): every track and box check passes with no unequal box, and the record's audio
/// codecs string is `mp4a.40.2`.
#[test]
fn quicktime_aac_copies() {
    let cancel = AtomicBool::new(false);
    for (source, name) in [
        ("aac_v1.mov", "aac_v1.av1.mp4"),
        ("aac_late.mov", "aac_late.av1.mp4"),
    ] {
        let t = vidgate::tracks::check(fixture(source), open(name), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in [
            t.tracks, t.samples, t.headers, t.rotation, t.colour, t.entry, t.aperture, t.metadata,
            t.sidx, t.dolby,
        ] {
            assert!(c.ran && c.pass, "{name}: {t:?}");
        }
        assert!(t.unequal.is_empty(), "{name}: {t:?}");
        let r = vidgate::check_av1(fixture(source), open(name), &params(360), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let codecs = r.codecs.as_ref().unwrap_or_else(|| panic!("{name}: {r:?}"));
        assert_eq!(codecs.audio, ["mp4a.40.2"], "{name}");
    }
}

/// A source whose MDCV or CLL SEI differs from its `mdcv` or `clli` box is refused as `Colour`,
/// whatever the copy. The sources have no copy, so each is paired with the copy of the source
/// whose SEI they share.
#[test]
fn colour_refusals() {
    let cancel = AtomicBool::new(false);
    for source in ["pq_mdcv_differ.mov", "pq_boxes_differ.mov"] {
        let r = vidgate::check_av1(
            fixture(source),
            open("pq_boxes.av1.mp4"),
            &params(360),
            &LIMITS,
            &cancel,
        );
        assert_eq!(
            r.err(),
            Some(Error::Unsupported(Feature::Colour)),
            "{source}"
        );
    }
}

/// The frames that av1-rs decodes from every copy equal dav1d's, byte for byte: the `copies`
/// output of `ffmpeg -c:v libdav1d` with film grain off, in `VIDGATE_DAV1D`, is planar 4:2:0 with
/// 8-bit samples as bytes and 10-bit samples as little-endian 16 bits.
#[test]
fn copies_match_dav1d() {
    let copies = PathBuf::from(std::env::var_os("VIDGATE_COPIES").expect("VIDGATE_COPIES"));
    let dav1d = PathBuf::from(std::env::var_os("VIDGATE_DAV1D").expect("VIDGATE_DAV1D"));
    let cancel = AtomicBool::new(false);
    let iso = isobmff::Limits::default();
    for (name, frames) in COPIES {
        let file = std::fs::read(copies.join(name)).expect(name);
        let path = dav1d.join(format!("{name}.yuv"));
        let want = std::fs::read(path).expect(name);
        let movie = isobmff::parse_movie(&file, &iso, &cancel).expect(name);
        let mut tracks = movie.tracks.iter();
        let video = tracks.find(|t| t.handler.0 == *b"vide").expect(name);
        let opts = av1::Options {
            film_grain: false,
            keep_metadata: false,
            tile_exit_check: true,
            ..av1::Options::default()
        };
        let mut dec = av1::Decoder::new(opts, av1::Limits::default());
        let mut at = 0usize;
        let mut count = 0u64;
        for s in video.samples(Cursor::new(&file), &iso, &cancel) {
            let s = s.expect(name);
            let len = usize::try_from(s.range.length).expect(name);
            let start = usize::try_from(s.range.offset).expect(name);
            let end = start.checked_add(len).expect(name);
            let unit = file.get(start..end).expect(name);
            let out = dec.decode_temporal_unit(unit, av1::Format::Section5, &cancel);
            for f in out.expect(name) {
                for p in &f.planes {
                    let bytes: Vec<u8> = match &p.data {
                        av1::PlaneData::U8(d) => d.clone(),
                        av1::PlaneData::U16(d) => d.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    };
                    let next = at.checked_add(bytes.len()).expect(name);
                    assert!(
                        want.get(at..next) == Some(&bytes[..]),
                        "{name}: frame {count}"
                    );
                    at = next;
                }
                count += 1;
            }
        }
        assert_eq!(count, frames, "{name}");
        assert_eq!(at, want.len(), "{name}");
    }
}

/// The record of the source fixture `name` against the `hdr.av1.mp4` copy (of another source).
fn dv_record(name: &str, cancel: &AtomicBool) -> Result<vidgate::Record, Error> {
    let copy = open("hdr.av1.mp4");
    vidgate::check_av1(fixture(name), copy, &params(360), &LIMITS, cancel)
}

/// The Dolby Vision sources (`docs/tracks.md`, source check 6). The two 8.4 sources have an
/// `hvc1` entry with one `dvvC` that the sample-entry walk passes, and every step reads them as
/// sources; against a copy without Dolby Vision `tracks.dolby` runs and fails bit 0 (no `dvvC`),
/// so the record fails. The 8.1 configuration, the `hev1` entry, the NAL unit of type 63 and
/// the 8-bit base layer are each `Unsupported(DolbyVision)`.
#[test]
fn dolby_vision_sources() {
    let cancel = AtomicBool::new(false);
    for name in ["dv84.mp4", "dv84_60.mp4"] {
        let walk = vidgate::entry::source(fixture(name), &LIMITS, &cancel);
        let walk = walk.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(walk.len() == 1 && walk[0].pass(), "{name}: {walk:?}");
        assert_eq!(walk[0].kind, *b"hvc1", "{name}");
        let dvvc = walk[0].children.iter().filter(|c| c.kind == *b"dvvC");
        assert_eq!(dvvc.count(), 1, "{name}: {walk:?}");
        let r = dv_record(name, &cancel);
        let r = r.unwrap_or_else(|e| panic!("{name}: {e}"));
        let dolby = r.tracks.as_ref().map(|t| t.dolby);
        let no_dvvc = dolby.is_some_and(|d| d.ran && !d.pass && d.summary[0] & 1 == 1);
        assert!(no_dvvc, "{name}: {dolby:?}");
        assert!(!r.pass(), "{name}");
    }
    let dolby = Error::Unsupported(Feature::DolbyVision);
    for name in [
        "dv81.mp4",
        "dv84_hev1.mp4",
        "dv84_nal63.mp4",
        "dv84_8bit.mp4",
    ] {
        assert_eq!(dv_record(name, &cancel).err(), Some(dolby), "{name}");
    }
}

/// The copies of the Dolby Vision 8.4 sources (`docs/testing.md`, Copies): the source fixture, the
/// copy, the short-side cap and the kept frames.
const DV_COPIES: [(&str, &str, u32, u64); 3] = [
    ("dv84.mp4", "dv84.av1.mp4", 360, 48),
    ("dv84_60.mp4", "dv84_60.av1.mp4", 360, 24),
    ("dv84_720.mp4", "dv84_360.av1.mp4", 360, 48),
];

/// Every check of a record but `reference.ssimulacra2` runs and passes.
fn all_but_ssimulacra2(r: &vidgate::Record, name: &str) {
    let t = r.timing.unwrap_or_else(|| panic!("{name}: {r:?}"));
    let k = r.tracks.as_ref().unwrap_or_else(|| panic!("{name}: {r:?}"));
    let a = r.av1.unwrap_or_else(|| panic!("{name}: {r:?}"));
    let [_, temporal, hash, decode] = r.reference;
    for c in [
        r.copy_readable,
        r.census[0],
        r.census[1],
        t.frame_count,
        t.pts,
        t.edit_list,
        t.av_offset,
        k.tracks,
        k.samples,
        k.headers,
        k.rotation,
        k.colour,
        k.entry,
        k.aperture,
        k.metadata,
        k.sidx,
        k.dolby,
        a.config,
        a.colour,
        a.size,
        a.frames,
        a.flags,
        a.level,
        a.limits,
        a.btrt,
        a.metadata,
        r.ftyp,
        temporal,
        hash,
        decode,
    ] {
        assert!(c.ran && c.pass, "{name}: {r:?}");
    }
}

/// The Dolby Vision copies pass vidgate: the census and the sample-entry walk, and a record whose
/// `tracks.dolby` (the `dvvC` and its level), `av1.metadata` (one T.35 RPU per unit) and every
/// other check pass, with the codecs string `dav1.10.01`. The `hdr` copy, whose source has no
/// Dolby Vision, is the control: the same checks pass and its codecs string has no Dolby Vision
/// part.
#[test]
fn dolby_vision_copies() {
    let cancel = AtomicBool::new(false);
    for (source, name, cap, frames) in DV_COPIES {
        let c = vidgate::census::census(open(name), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(c.pass(), "{name}: {c:?}");
        let walk = vidgate::entry::source(open(name), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(walk.len() == 1 && walk[0].pass(), "{name}: {walk:?}");
        assert_eq!(walk[0].kind, *b"av01", "{name}");
        let dvvc = walk[0].children.iter().filter(|k| k.kind == *b"dvvC");
        assert_eq!(dvvc.count(), 1, "{name}: {walk:?}");
        let r = vidgate::check_av1(fixture(source), open(name), &params(cap), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        all_but_ssimulacra2(&r, name);
        let k = i64::try_from(frames).unwrap();
        assert_eq!(r.reference[3].summary, [k, -1], "{name}");
        let dolby = r.codecs.as_ref().and_then(|c| c.dolby.as_deref());
        assert_eq!(dolby, Some("dav1.10.01"), "{name}: {r:?}");
        let [ssim, ..] = r.reference;
        assert!(ssim.ran && ssim.pass && r.pass(), "{name}: {r:?}");
    }
    let name = "hdr.av1.mp4";
    let r = vidgate::check_av1(
        fixture("hdr.mov"),
        open(name),
        &params(360),
        &LIMITS,
        &cancel,
    )
    .unwrap_or_else(|e| panic!("{name}: {e}"));
    all_but_ssimulacra2(&r, name);
    assert!(r.pass(), "{name}: {r:?}");
    let dolby = r.codecs.as_ref().and_then(|c| c.dolby.as_deref());
    assert_eq!(dolby, None, "{name}");
}

/// The H.264 (`avc1`) sources with a copy: the source fixture, the copy, the kept frames and the
/// audio codecs.
const H264: [(&str, &str, u64, &[&str]); 3] = [
    ("h264_full.mp4", "h264_full.av1.mp4", 120, &["mp4a.40.2"]),
    ("h264_slices.mov", "h264_slices.av1.mp4", 3, &[]),
    ("h264_rot.mov", "h264_rot.av1.mp4", 3, &[]),
];

/// The record of every H.264 copy passes. H.264 has no decoded picture hash, so none is
/// checked.
#[test]
fn h264_copies_pass() {
    let cancel = AtomicBool::new(false);
    for (source, name, frames, audio) in H264 {
        let r = vidgate::check_av1(fixture(source), open(name), &params(360), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        all_but_ssimulacra2(&r, name);
        let k = i64::try_from(frames).unwrap();
        assert_eq!(r.reference[2].summary, [0, -1], "{name}");
        assert_eq!(r.reference[3].summary, [k, -1], "{name}");
        let codecs = r.codecs.as_ref().unwrap_or_else(|| panic!("{name}: {r:?}"));
        assert_eq!(codecs.audio, audio, "{name}");
        let [ssim, ..] = r.reference;
        assert!(ssim.ran && ssim.pass && r.pass(), "{name}: {r:?}");
    }
}

/// The bytes of the file `name` in the directory of the variable `var`.
fn read(var: &str, name: &str) -> Vec<u8> {
    let dir = PathBuf::from(std::env::var_os(var).expect(var));
    std::fs::read(dir.join(name)).expect(name)
}

/// The byte range of each video sample of `file`, in decode order.
fn video_samples(file: &[u8]) -> Vec<Range<usize>> {
    let cancel = AtomicBool::new(false);
    let iso = isobmff::Limits::default();
    let movie = isobmff::parse_movie(file, &iso, &cancel).unwrap();
    let video = movie.tracks.iter().find(|t| t.handler.0 == *b"vide");
    video
        .unwrap()
        .samples(Cursor::new(file), &iso, &cancel)
        .map(|s| {
            let r = s.unwrap().range;
            let at = usize::try_from(r.offset).unwrap();
            at..at + usize::try_from(r.length).unwrap()
        })
        .collect()
}

/// An H.264 copy with its first sample altered does not pass: the second half of that sample,
/// coded picture data, is inverted. The source side still runs and passes.
#[test]
fn h264_altered_copy_fails() {
    let cancel = AtomicBool::new(false);
    let mut copy = read("VIDGATE_COPIES", "h264_slices.av1.mp4");
    let s = video_samples(&copy)[0].clone();
    for b in &mut copy[s.start + s.len() / 2..s.end] {
        *b ^= 0xFF;
    }
    let source = fixture("h264_slices.mov");
    let r = vidgate::check_av1(source, Cursor::new(copy), &params(360), &LIMITS, &cancel).unwrap();
    let [ssim, _, hash, decode] = r.reference;
    assert!(hash.ran && hash.pass, "{r:?}");
    assert!(!(decode.pass && ssim.pass) && !r.pass(), "{r:?}");
}

/// `file` with the `keep`-th and later slice NAL units (type 1 or 5) of its video sample `k`
/// made filler data (type 12), which a decoder skips; the sample lengths are 4 bytes, so every
/// size and offset stays.
fn without_slices(mut file: Vec<u8>, k: usize, keep: usize) -> Vec<u8> {
    let s = video_samples(&file)[k].clone();
    let mut at = s.start;
    let mut slices = 0;
    while at < s.end {
        let n = u32::from_be_bytes(file[at..at + 4].try_into().unwrap());
        if matches!(file[at + 4] & 0x1F, 1 | 5) {
            if slices >= keep {
                file[at + 4] = 12;
            }
            slices += 1;
        }
        at += 4 + usize::try_from(n).unwrap();
    }
    assert!(slices > keep, "sample {k} has {slices} slices");
    file
}

/// The H.264 sources a copy must not stand for, as vidcopy-rs refuses them: High 10, interlace,
/// a picture its slices do not cover, a `frame_num` gap, a start that is not an IDR picture and
/// a sample aspect ratio that no `pasp` keeps. Each but the first two is made from a source that
/// gives a record.
#[test]
fn h264_refusals() {
    let cancel = AtomicBool::new(false);
    let copy = "h264_slices.av1.mp4";
    let record = |src: Vec<u8>| {
        let src = Cursor::new(src);
        vidgate::check_av1(src, open(copy), &params(360), &LIMITS, &cancel).map(|_| ())
    };
    let source = |name: &str| read("VIDGATE_FIXTURES", name);
    let refused = |f: Feature| -> Result<(), Error> { Err(Error::Unsupported(f)) };
    assert_eq!(
        record(source("h264_hi10.mov")),
        refused(Feature::ChromaOrDepth)
    );
    // An interlaced `fiel`, if the muxer wrote one, is made progressive, so the refusal is the
    // SPS rule's and not the sample-entry walk's.
    let mut f = source("h264_i.mov");
    if let Some(at) = f.windows(4).rposition(|w| w == b"fiel") {
        f[at + 4..at + 6].copy_from_slice(&[1, 0]);
    }
    assert_eq!(record(f), refused(Feature::Codec));
    // Interlace by the SPS alone (frame_mbs_only_flag 0, no MBAFF): every picture is a frame.
    assert_eq!(record(source("h264_fi.mov")), refused(Feature::Codec));
    // The second picture without its second slice.
    let f = source("h264_slices.mov");
    assert_eq!(record(f.clone()), Ok(()));
    assert_eq!(record(without_slices(f, 1, 1)), Err(Error::Malformed));
    // Decode order I P B without the P picture.
    let f = source("h264_gap.mov");
    assert_eq!(record(f.clone()), Ok(()));
    assert_eq!(record(without_slices(f, 1, 0)), Err(Error::Malformed));
    // Without its IDR picture.
    let f = source("h264_open.mov");
    assert_eq!(record(f.clone()), Ok(()));
    assert_eq!(record(without_slices(f, 0, 0)), refused(Feature::Codec));
    // The VUI says 4:3, and so does `pasp`; a `pasp` of 1:1 does not keep it.
    let mut f = source("h264_sar.mov");
    let av1 = |src: &[u8]| {
        let src = Cursor::new(src);
        vidgate::av1::check(src, open(copy), &params(360), &LIMITS, &cancel).map(|_| ())
    };
    assert_eq!(av1(&f), Ok(()));
    let at = f.windows(4).rposition(|w| w == b"pasp").unwrap() + 4;
    f[at..at + 8].copy_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1]);
    assert_eq!(av1(&f), refused(Feature::SampleEntryBox));
}
