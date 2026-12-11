//! The sample census over every fixture (`docs/testing.md`, Fixtures): the crate's own reader
//! and the isobmff-rs walk agree on every track. `VIDGATE_FIXTURES` is the directory that the
//! `fixtures` stage of `.github/ci/Dockerfile` fills.

use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use vidgate::Limits;

/// Every fixture of the recipe, with the sample count of its first track (video) when it is a
/// MOV file of video only, or `None`.
const FIXTURES: [(&str, Option<u64>); 18] = [
    ("m4.mov", Some(120)),
    ("m4a.mov", Some(120)),
    ("hdr.mov", Some(30)),
    ("pq.mov", Some(3)),
    ("unspec.mov", Some(3)),
    ("two_video.mov", None),
    ("audio.mov", None),
    ("m4_full.mp4", None),
    ("m4a_full.mp4", None),
    ("m4_8s.mov", Some(480)),
    ("tapt.mov", Some(3)),
    ("hdr_boxes.mov", Some(3)),
    ("bt601_625.mov", Some(3)),
    ("bt601_525.mov", Some(3)),
    ("pq_sei.mov", Some(3)),
    ("pq_boxes.mov", Some(3)),
    ("pq_boxes_differ.mov", Some(3)),
    ("pq_mdcv_differ.mov", Some(3)),
];

fn open(name: &str) -> BufReader<File> {
    let dir = PathBuf::from(std::env::var_os("VIDGATE_FIXTURES").expect("VIDGATE_FIXTURES"));
    BufReader::new(File::open(dir.join(name)).expect(name))
}

#[test]
fn census_agrees_on_every_fixture() {
    let cancel = AtomicBool::new(false);
    for (name, video) in FIXTURES {
        let c = vidgate::census::census(
            open(name),
            &Limits {
                max_alloc: 64 << 20,
            },
            &cancel,
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(c.pass(), "{name}: {c:?}");
        assert!(!c.own.is_empty(), "{name}");
        assert!(
            c.own.iter().all(|t| t.samples > 0 && t.bytes > 0),
            "{name}: {c:?}"
        );
        if let Some(n) = video {
            assert_eq!(c.own.first().map(|t| t.samples), Some(n), "{name}");
        }
    }
}
