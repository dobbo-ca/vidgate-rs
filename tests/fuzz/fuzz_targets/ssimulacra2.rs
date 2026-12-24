#![no_main]
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;
use vidgate::{Image, Ssimulacra2};

#[path = "../common.rs"]
#[allow(dead_code)]
mod common;

// data = width, height, then the reference and the distorted samples in equal halves.
fuzz_target!(|data: &[u8]| {
    let Some((&[w, h], rest)) = data.split_first_chunk() else {
        return;
    };
    let lim = common::LIMITS;
    let Ok(mut scorer) = Ssimulacra2::new(usize::from(w), usize::from(h), &lim) else {
        return;
    };
    let (a, b) = rest.split_at(rest.len() / 2);
    let cancel = AtomicBool::new(false);
    let _ = scorer.score(Image::Rgb8(a), Image::Rgb8(b), &cancel);
});
