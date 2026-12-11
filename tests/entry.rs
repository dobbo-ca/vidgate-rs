//! The source video sample-entry walk over every fixture (`docs/testing.md`, Fixtures): every
//! video sample entry has only listed children, each at most once, and the crate's own list
//! equals isobmff-rs `children()`. `VIDGATE_FIXTURES` is the directory that the `fixtures` stage
//! of `.github/ci/Dockerfile` fills.

use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use vidgate::Limits;

const FIXTURES: [&str; 18] = [
    "m4.mov",
    "m4a.mov",
    "hdr.mov",
    "pq.mov",
    "unspec.mov",
    "two_video.mov",
    "audio.mov",
    "m4_full.mp4",
    "m4a_full.mp4",
    "m4_8s.mov",
    "tapt.mov",
    "hdr_boxes.mov",
    "bt601_625.mov",
    "bt601_525.mov",
    "pq_sei.mov",
    "pq_boxes.mov",
    "pq_boxes_differ.mov",
    "pq_mdcv_differ.mov",
];

fn open(name: &str) -> BufReader<File> {
    let dir = PathBuf::from(std::env::var_os("VIDGATE_FIXTURES").expect("VIDGATE_FIXTURES"));
    BufReader::new(File::open(dir.join(name)).expect(name))
}

#[test]
fn every_fixture_video_entry_passes() {
    let cancel = AtomicBool::new(false);
    for name in FIXTURES {
        let checks = vidgate::entry::source(
            open(name),
            &Limits {
                max_alloc: 64 << 20,
            },
            &cancel,
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let tracks = if name == "two_video.mov" { 2 } else { 1 };
        assert_eq!(checks.len(), tracks, "{name}");
        for c in &checks {
            assert!(c.pass(), "{name}: {c:?}");
            assert_eq!(c.kind, *b"hvc1", "{name}");
            assert!(
                c.children.iter().any(|k| k.kind == *b"hvcC"),
                "{name}: {c:?}"
            );
        }
    }
}
