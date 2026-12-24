#![no_main]
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;
use vidgate::{Image, Ssimulacra2};

#[path = "../common.rs"]
#[allow(dead_code)]
mod common;

// data = width, height, then samples, repeated to fill the reference and the distorted image.
fuzz_target!(|data: &[u8]| {
    let Some((&[w, h], rest)) = data.split_first_chunk() else {
        return;
    };
    let (w, h) = (usize::from(w), usize::from(h));
    let lim = common::LIMITS;
    let Ok(mut scorer) = Ssimulacra2::new(w, h, &lim) else {
        return;
    };
    let mut samples = rest.iter().copied().cycle();
    let a: Vec<u8> = samples.by_ref().take(3 * w * h).collect();
    let b: Vec<u8> = samples.take(3 * w * h).collect();
    let cancel = AtomicBool::new(false);
    let _ = scorer.score(Image::Rgb8(&a), Image::Rgb8(&b), &cancel);
});
