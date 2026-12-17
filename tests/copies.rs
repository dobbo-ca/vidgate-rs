//! The sample census, the sample-entry walk, the timing checks, the track and box checks, the
//! AV1 bitstream checks and the record over real copies (`docs/testing.md`, Copies): fragmented
//! AV1 copies made by vidcopy-rs's pipeline tests at a pinned commit, so the census reads `trun`
//! boxes from real files. `VIDGATE_COPIES` is the directory that the `copies` stage of
//! `.github/ci/Dockerfile` fills; the timing, track and AV1 checks and the record also read the
//! source fixtures from `VIDGATE_FIXTURES`.

use std::fs::File;
use std::io::{BufReader, Cursor};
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
const LIMITS: Limits = Limits::new(840 << 20);

/// The parameters vidcopy-rs made a copy with: its cap, no opt-in, quality 85, first try.
fn params(cap: u32) -> Params {
    Params {
        short_side_cap: Some(cap),
        full_frame_rate: false,
        q: 85,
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

/// The copies the reference checks refuse, with the summaries of `reference.ssimulacra2` and
/// `reference.temporal`. In the copy of `pq_sei` the byte-rate cap lowered one frame to the
/// bottom of the quality ladder (`q_idx` 195), and frame 0 scores 0.32; the copy of `pq_boxes`
/// gives the same figures. The copy of `pq`, the same source without that metadata, passes.
const REFUSED: [&str; 2] = [
    "pq_sei.av1.mp4: ssimulacra2 [32, 0], temporal [8076, 1]",
    "pq_boxes.av1.mp4: ssimulacra2 [32, 0], temporal [8076, 1]",
];

/// The record of every copy: every check runs, every check but the reference checks passes,
/// the copy decode and the source hash pass, and the copies of [`REFUSED`] fail SSIMULACRA2 and
/// the temporal check; every other record passes.
#[test]
fn check_av1_on_every_copy() {
    let cancel = AtomicBool::new(false);
    let mut refused = Vec::new();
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
        println!(
            "{name}: SSIMULACRA2 {ssim:?} p1 {} mean {}, temporal {temporal:?}",
            s.p1, s.mean
        );
        if ssim.pass && temporal.pass {
            assert!(r.pass(), "{name}");
        } else {
            let (s, t) = (ssim.summary, temporal.summary);
            refused.push(format!("{name}: ssimulacra2 {s:?}, temporal {t:?}"));
        }
        // The writer's brand rule: `iso6` for the two copies with an AAC track, whose `roll`
        // group the copy carries as an `sbgp` in each audio `traf`; `iso5` for the others.
        assert_eq!(r.ftyp.summary, [0, 5 + i64::from(audio)], "{name}");
        // Quality 85 and the byte-rate cap's steps below it, at the copy's bit depth.
        let ladder: [u8; 5] = if TEN_BIT[i] {
            [51, 87, 123, 159, 195]
        } else {
            [45, 83, 120, 157, 194]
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
    assert_eq!(refused, REFUSED);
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
