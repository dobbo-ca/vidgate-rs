//! The crate's own T.35 wrapper of a Dolby Vision RPU (`vidgate::dolby::t35`, `docs/av1.md`,
//! Metadata) against dovi-rs's `t35_from_rpu`, which the crate itself never calls: both must
//! give the same bytes for every payload size the wrapper takes, and dovi-rs's reader must give
//! the RPU back from them.

use std::sync::atomic::AtomicBool;

use dovi::av1::{rpu_from_t35, t35_from_rpu};
use vidgate::{Error, Feature, Limits, dolby};

static GO: AtomicBool = AtomicBool::new(false);

const DOVI: dovi::Limits = dovi::Limits {
    max_alloc: 1 << 20,
    max_threads: 1,
};

const L: Limits = Limits::new(1 << 20);

/// An RPU as dovi-rs takes it: `0x19`, `n` bytes without a zero byte that end in `0x80` (the
/// payload), then `zeros` zero bytes.
fn rpu(n: usize, zeros: usize) -> Vec<u8> {
    let mut v = vec![0x19];
    v.extend((1..n).map(|i| u8::try_from(i % 251 + 1).unwrap()));
    v.push(0x80);
    v.resize(v.len() + zeros, 0);
    v
}

#[test]
fn wrapper_matches_dovi() {
    for n in [6, 7, 100, 254, 255, 256, 257, 300, 511, 512] {
        for zeros in [0, 3] {
            let r = rpu(n, zeros);
            let ours = dolby::t35(&r[1..=n], &L).unwrap();
            assert_eq!(ours, t35_from_rpu(&r, &DOVI, &GO).unwrap(), "{n} {zeros}");
            let more = if n > 255 { 15 } else { 14 };
            assert_eq!(ours.len(), n + more, "{n}");
            assert_eq!(rpu_from_t35(&ours, &DOVI, &GO).unwrap(), r[..=n], "{n}");
        }
    }
}

#[test]
fn sizes_outside_both() {
    let dv = Err(Error::Unsupported(Feature::DolbyVision));
    for n in [5, 513] {
        let r = rpu(n, 0);
        assert_eq!(dolby::t35(&r[1..], &L), dv, "{n}");
        assert!(t35_from_rpu(&r, &DOVI, &GO).is_err(), "{n}");
    }
}
