//! The sample census, the sample-entry walk, the timing checks and the track and box checks over
//! real copies (`docs/testing.md`, Copies): fragmented AV1 copies made by vidcopy-rs's pipeline
//! tests at a pinned commit, so the census reads `trun` boxes from real files. `VIDGATE_COPIES`
//! is the directory that the `copies` stage of `.github/ci/Dockerfile` fills; the timing and
//! track checks also read the source fixtures from `VIDGATE_FIXTURES`.

use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use vidgate::Limits;

/// Every copy, with its video sample count (the kept frames).
const COPIES: [(&str, u64); 5] = [
    ("m4.av1.mp4", 60),
    ("m4a.av1.mp4", 60),
    ("hdr.av1.mp4", 30),
    ("m4_full.av1.mp4", 120),
    ("m4a_full.av1.mp4", 60),
];

/// The source fixture of each copy, in the order of `COPIES`, and whether it has an audio track
/// (the `_full` fixtures carry AAC).
const SOURCES: [(&str, bool); 5] = [
    ("m4.mov", false),
    ("m4a.mov", false),
    ("hdr.mov", false),
    ("m4_full.mp4", true),
    ("m4a_full.mp4", true),
];

const LIMITS: Limits = Limits {
    max_alloc: 64 << 20,
};

fn open(name: &str) -> BufReader<File> {
    let dir = PathBuf::from(std::env::var_os("VIDGATE_COPIES").expect("VIDGATE_COPIES"));
    BufReader::new(File::open(dir.join(name)).expect(name))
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

/// Every track and box check passes, except `metadata` on the copies of the MOV sources: their
/// video `minf` holds a QuickTime `hdlr` that the copy does not carry.
#[test]
fn tracks_pass_on_every_copy() {
    let cancel = AtomicBool::new(false);
    // The `sidx`, `rotation` and `dolby` summaries of each copy.
    let want: [[[i64; 2]; 3]; 5] = [
        [[1, 0], [1, 0], [60, 0]],
        [[1, 0], [1, 0], [60, 0]],
        [[1, 0], [1, 0], [30, 0]],
        [[2, 0], [2, 0], [120, 0]],
        [[1, 0], [2, 0], [60, 0]],
    ];
    for (((source, _), (name, _)), summaries) in SOURCES.into_iter().zip(COPIES).zip(want) {
        let t = vidgate::tracks::check(fixture(source), open(name), &LIMITS, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in [
            t.tracks, t.samples, t.headers, t.rotation, t.colour, t.entry, t.aperture, t.sidx,
            t.dolby,
        ] {
            assert!(c.ran && c.pass, "{name}: {t:?}");
        }
        let mov = source.ends_with(".mov");
        assert!(t.metadata.ran && t.metadata.pass != mov, "{name}: {t:?}");
        let unequal: Vec<String> = t.unequal.iter().map(ToString::to_string).collect();
        let hdlr: &[&str] = if mov {
            &["moov/trak@1/mdia/minf/hdlr#0"]
        } else {
            &[]
        };
        assert_eq!(unequal, hdlr, "{name}");
        let got = [t.sidx.summary, t.rotation.summary, t.dolby.summary];
        assert_eq!(got, summaries, "{name}");
    }
}
