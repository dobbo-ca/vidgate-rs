#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;
use std::sync::atomic::AtomicBool;
use vidgate::check_av1;

#[path = "../common.rs"]
mod common;

// data = see common::pair. The whole gate, the reference path included, and the JSON form.
fuzz_target!(|data: &[u8]| {
    let Some((params, source, copy)) = common::pair(data) else {
        return;
    };
    let cancel = AtomicBool::new(false);
    let (s, c) = (Cursor::new(source), Cursor::new(copy));
    if let Ok(record) = check_av1(s, c, &params, &common::LIMITS, &cancel) {
        let _ = record.to_json();
    }
});
