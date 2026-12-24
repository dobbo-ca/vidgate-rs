#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;
use std::sync::atomic::AtomicBool;
use vidgate::{census, entry, sha256};

#[path = "../common.rs"]
#[allow(dead_code)]
mod common;

// data = the source file, for every call that reads one file. `entry::check` takes the whole
// input as one sample entry.
fuzz_target!(|data: &[u8]| {
    let lim = common::LIMITS;
    let cancel = AtomicBool::new(false);
    let _ = census::census(Cursor::new(data), &lim, &cancel);
    let _ = entry::source(Cursor::new(data), &lim, &cancel);
    let range = isobmff::Extent {
        offset: 0,
        length: data.len() as u64,
    };
    let _ = entry::check(Cursor::new(data), range, &lim, &cancel);
    let _ = sha256::hash(data, &lim, &cancel);
});
