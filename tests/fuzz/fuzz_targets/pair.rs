#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;
use std::sync::atomic::AtomicBool;
use vidgate::{av1, timing, tracks};

#[path = "../common.rs"]
mod common;

// data = see common::pair. Each check on its own, so one that fails does not hide the others.
fuzz_target!(|data: &[u8]| {
    let Some((params, source, copy)) = common::pair(data) else {
        return;
    };
    let lim = common::LIMITS;
    let cancel = AtomicBool::new(false);
    let (s, c) = (Cursor::new(source), Cursor::new(copy));
    let _ = tracks::check(s.clone(), c.clone(), &lim, &cancel);
    let opt_in = params.full_frame_rate;
    let _ = timing::check(s.clone(), c.clone(), opt_in, &lim, &cancel);
    let _ = av1::check(s, c, &params, &lim, &cancel);
});
