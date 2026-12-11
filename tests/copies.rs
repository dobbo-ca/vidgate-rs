//! The sample census and the sample-entry walk over real copies (`docs/testing.md`, Copies):
//! fragmented AV1 copies made by vidcopy-rs's pipeline tests at a pinned commit, so the census
//! reads `trun` boxes from real files. `VIDGATE_COPIES` is the directory that the `copies` stage
//! of `.github/ci/Dockerfile` fills.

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

const LIMITS: Limits = Limits {
    max_alloc: 64 << 20,
};

fn open(name: &str) -> BufReader<File> {
    let dir = PathBuf::from(std::env::var_os("VIDGATE_COPIES").expect("VIDGATE_COPIES"));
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
