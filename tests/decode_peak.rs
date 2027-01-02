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
        units.extend(e.encode(&frame, &limits, &GO).unwrap());
    }
    units.extend(e.flush(&limits, &GO).unwrap());
    assert_eq!(units.len(), usize::from(FRAMES));
    units.iter().map(|u| u.sample().to_vec()).collect()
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

/// A box of type `kind`.
fn bx(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let size = (body.len() as u32 + 8).to_be_bytes();
    [&size[..], kind, body].concat()
}

fn be(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

/// A track of one sample entry and `n` samples of 5 bytes, each at 24.
fn trak(id: u32, handler: &[u8; 4], entry: &[u8], n: u32) -> Vec<u8> {
    let full = |kind, body: &[u8]| bx(kind, &[&[0; 4], body].concat());
    let one = |v: &[u32]| if n == 0 { be(&[0]) } else { be(v) };
    let stbl = [
        full(b"stsd", &[&be(&[1]), entry].concat()),
        full(b"stts", &one(&[1, n, 20])),
        full(b"stsc", &one(&[1, 1, 1, 1])),
        full(b"stsz", &be(&[5, n])),
        full(b"stco", &one(&[1, 24])),
    ];
    let mdia = [
        full(b"mdhd", &be(&[0, 0, 600, n * 20, 0])),
        full(b"hdlr", &[&[0; 4], &handler[..], &[0; 13]].concat()),
        bx(b"minf", &bx(b"stbl", &stbl.concat())),
    ];
    let tkhd = full(b"tkhd", &[be(&[0, 0, id, 0, 0]), vec![0; 60]].concat());
    bx(b"trak", &[tkhd, bx(b"mdia", &mdia.concat())].concat())
}

/// `tracks::check` of a source whose QuickTime `mp4a` entry (version 1) is almost half of
/// `max_alloc`: the source `stsd` and its rewrite stay within `max_alloc`, or the check is
/// `LimitExceeded`.
#[test]
fn quicktime_stsd_peak() {
    const MAX: usize = 8 << 20;
    let mut mp4a = vec![0u8; 44];
    for (at, v) in [(7, 1), (9, 1), (17, 2), (19, 16), (20, 0xFF), (21, 0xFE)] {
        mp4a[at] = v;
    }
    mp4a[24..26].copy_from_slice(&44_100u16.to_be_bytes());
    let esds = [
        0, 0, 0, 0, 3, 22, 0, 1, 0, 4, 17, 0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 2, 0x12,
        0x10,
    ];
    let free = bx(b"free", &vec![0; MAX / 2 - (64 << 10)]);
    let v1 = bx(b"mp4a", &[mp4a, bx(b"esds", &esds), free].concat());
    let mut hvcc = [0u8; 23];
    (hvcc[0], hvcc[21]) = (1, 3);
    let mut hvc1 = vec![0u8; 78];
    (hvc1[7], hvc1[25], hvc1[27]) = (1, 64, 48);
    let hvc1 = bx(b"hvc1", &[hvc1, bx(b"hvcC", &hvcc)].concat());
    let mvhd = bx(b"mvhd", &[be(&[0, 0, 0, 1000, 0]), vec![0; 80]].concat());
    let file = |audio: &[u8]| {
        let traks = [trak(1, b"vide", &hvc1, 1), trak(2, b"soun", audio, 0)];
        [
            bx(b"ftyp", b"isom\0\0\0\0"),
            bx(b"mdat", &[0, 0, 0, 1, 2]),
            bx(b"moov", &[mvhd.clone(), traks.concat()].concat()),
        ]
        .concat()
    };
    let mut v0 = [0u8; 28];
    v0[7] = 1;
    let (src, copy) = (file(&v1), file(&bx(b"mp4a", &v0)));
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let base = CURRENT.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let (s, c) = (std::io::Cursor::new(&src), std::io::Cursor::new(&copy));
    let r = vidgate::tracks::check(s, c, &vidgate::Limits::new(MAX), &GO);
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(base);
    let r = r.map(|t| t.metadata.ran);
    assert!(
        r == Ok(true) || r == Err(vidgate::Error::LimitExceeded),
        "{r:?}"
    );
    assert!(peak <= MAX, "peak {peak} B, max_alloc {MAX} B, {r:?}");
}
