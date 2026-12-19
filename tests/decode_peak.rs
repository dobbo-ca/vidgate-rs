//! The peak heap of the copy decode over an inter copy (`docs/testing.md`, Copy decode peak heap):
//! av1-rs's decoder with the options and limits of the reference path (`src/reference.rs`) and its
//! copy decode part, 176 MiB, as `max_alloc`, with 8 workers. A counting global allocator measures
//! the decode alone, so the tests run one at a time (`SERIAL`): another test's allocations would
//! count too.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use av1::{
    ColorInfo, Decoder, Format, Image, Layout as Chroma, Limits, Options, Speed, VideoEncoder,
    VideoFormat, VideoFrame, VideoOptions, VideoTiming,
};

/// The copy decode part at the default caps (`PARTS` of `src/reference.rs`), in bytes.
const PART: usize = 176 << 20;

/// The workers of the decode: the most `max_threads` gives it.
const WORKERS: usize = 8;

/// Frames of a copy: a key frame and inter frames, enough to fill every reference slot.
const FRAMES: u16 = 12;

/// The heap in use and its peak, in bytes.
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

fn grew(n: usize) {
    let now = CURRENT.fetch_add(n, Ordering::Relaxed) + n;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every call goes to `System` unchanged; the counters only observe it.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc` holds for `System`.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc_zeroed` holds for `System`.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` are those of an allocation of `System`.
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr`, `layout` and `new_size` are as the caller gave them for `System`.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                grew(new_size - layout.size());
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

static GO: AtomicBool = AtomicBool::new(false);

const BT709: ColorInfo = ColorInfo {
    color_primaries: 1,
    transfer_characteristics: 1,
    matrix_coefficients: 1,
    color_range: false,
    chroma_sample_position: 1,
};

/// `FRAMES` temporal units of a `w` x `h` copy at `depth` bits, coded by av1-rs's video encoder:
/// a key frame, then inter frames (the key interval is past the length). The content is a
/// gradient that moves a little each frame.
fn copy(w: u32, h: u32, depth: u8) -> Vec<Vec<u8>> {
    let format = VideoFormat {
        width: w,
        height: h,
        bit_depth: depth,
        layout: Chroma::Yuv420,
        color: BT709,
    };
    let opts = VideoOptions {
        quality: 30,
        speed: Speed::Fast,
        timing: VideoTiming {
            timescale: 600,
            min_gap: Some(20),
            max_frames_per_second: 30,
        },
        key_interval: 1000,
        rate_cap: None,
    };
    let limits = Limits::default();
    let mut e = VideoEncoder::new(&format, &opts, &limits).unwrap();
    let (cw, ch) = (w.div_ceil(2) as usize, h.div_ceil(2) as usize);
    let max = (1u32 << depth) - 1;
    let uv = vec![128u16 << (depth - 8); cw * ch];
    let mut units = Vec::new();
    for t in 0..FRAMES {
        let y: Vec<u16> = (0..w as usize * h as usize)
            .map(|i| {
                let (x, r) = ((i % w as usize) as u32, (i / w as usize) as u32);
                ((x * 3 + r + u32::from(t) * 8) & max) as u16
            })
            .collect();
        let frame = VideoFrame {
            image: Image {
                width: w,
                height: h,
                bit_depth: depth,
                layout: Chroma::Yuv420,
                planes: [&y, &uv, &uv],
                strides: [w as usize, cw, cw],
                color: BT709,
            },
            pts: u64::from(t) * 20,
            force_key: false,
            metadata: &[],
        };
        units.push(e.encode(&frame, &limits, &GO).unwrap().sample().to_vec());
    }
    units
}

/// Decodes a `w` x `h` copy as the reference path does and checks that the peak heap of the
/// decode is within the part; prints the peak, the part and the spare.
fn within_part(w: u32, h: u32, depth: u8) {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let units = copy(w, h, depth);
    let base = CURRENT.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let opts = Options {
        film_grain: false,
        keep_metadata: false,
        ..Options::default()
    };
    let limits = Limits {
        max_alloc: PART,
        max_threads: WORKERS,
        ..Limits::default()
    };
    let mut dec = Decoder::new(opts, limits);
    for u in &units {
        let out = dec.decode_temporal_unit(u, Format::Section5, &GO).unwrap();
        assert_eq!(out.len(), 1);
        dec.recycle(out);
    }
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(base);
    drop(dec);
    let spare = PART as i64 - peak as i64;
    let pct = spare as f64 * 100.0 / PART as f64;
    eprintln!("decode peak {w}x{h}: {peak} of {PART} (spare {spare}, {pct:.1}%)");
    assert!(peak <= PART, "{w}x{h}: peak {peak} B, part {PART} B");
}

#[test]
fn decode_peak_386x7682() {
    within_part(386, 7682, 10);
}

#[test]
fn decode_peak_1920x1080() {
    within_part(1920, 1080, 10);
}
