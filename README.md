# vidgate-rs

A quality gate for video copies, in pure Rust. Its dependencies, each pinned by git rev, are
isobmff-rs (the container parser it checks against), av1-rs and hevc-rs (whose header readers
give the bitstream facts of the copy and of the source), and yuvscale-rs (the scaler of the
reference path, with rayon for its threads). `unsafe` appears only in the SHA-256
kernel modules (`src/sha256.rs`), and each region is listed in `docs/safety.md`.

Its first module is **SSIMULACRA2**, ported from the `ssimulacra2` tool of libjxl v0.11.2.

## Status

- SSIMULACRA2 is ported operation for operation: f32 and f64 where libjxl uses them, and fused
  multiply-adds where libjxl's x86-64 build fuses them (`docs/ssimulacra2.md`).
- CI compares it with the libjxl tool on 362 synthetic pairs, 8-bit and 16-bit, with a bound of
  0.001 on the score difference (`docs/testing.md`).
- Alpha input is not implemented yet.
- `src/colour.rs` (the conversion of decoded frames to 16-bit sRGB-encoded RGB, checked against
  ffmpeg `zscale` in CI) and `src/score.rs` (the score histogram, the temporal figure and the
  floors) are step 3 of the reference path (`docs/reference.md`); step 4 wires them in.
- `rate::plan` (rate class, target rate, expected kept set, `g_min`, `s_max`), `timing::end`,
  `scale::size` and `scale::siting` hold the copy's rate, timing and scale rules in exact
  integers, with the rate design's golden vectors as unit tests (`docs/rate.md`).
- `timing::check` checks a copy's frame count, presentation times and durations, edit lists and
  A/V offset against its source, streaming the same rate rules as `rate::plan` with a few KiB
  of fixed buffers (`docs/timing.md`).
- `level::check`, `level::cpb` and `level::au_size` check a declared HEVC or AV1 level, the HEVC
  CPB and the H.265 A.4.2 access-unit sizes, from the H.265 and AV1 level tables
  (`docs/level.md`).
- `census::census` reads each track's sample count and sample bytes with the crate's own box
  reader and with the isobmff-rs sample walk and requires them equal; `entry::source` walks each
  source video sample entry with the own reader, runs the sample-entry allow-list on it and
  requires its child list to equal isobmff-rs `children()` (`docs/census.md`). CI runs both over
  the fixtures of vidcopy-rs's recipe, fetched at a pinned commit, and over the AV1 copies that
  vidcopy-rs makes of them at that commit (`docs/testing.md`).
- `tracks::check` checks a copy's tracks, the samples of its tracks that are not video, its
  headers and rotation, its video sample entry, colour and aperture, its metadata boxes, its
  segment index and the absence of Dolby Vision against its source, comparing copied bytes in
  4 KiB pieces with nothing held per sample (`docs/tracks.md`).
- `sha256::hash` is streaming SHA-256 (FIPS 180-4) of a reader, ported from Go `crypto/sha256`
  with its x86_64 SHA-NI and aarch64 SHA2 kernels, picked at run time (`VIDGATE_SIMD=scalar`
  forces the scalar kernel); `sha256::kernel` names the kernel in use. It takes `&Limits` and a
  cancel flag, which it checks before every read.
- `check_av1` runs every check above on one AV1 copy against its HEVC source, with the `ftyp`
  brand check, the copy's RFC 6381 codecs strings, the paths and count of its metadata items
  and the size and SHA-256 of both files, and returns a `Record` with a pass rule
  and a JSON form (`docs/record.md`). The reference checks (SSIMULACRA2 against the crate's own
  decode and scale of the source, the temporal check, the source picture hash and the copy
  decode) are not in this version; they report `ran: false`, so no record passes yet. Their source
  side (decode, picture hash, crop and scale, `docs/reference.md`) is in the crate but not run by
  `check_av1` yet. A record covers one AV1 copy. Nothing in this crate deletes anything.

## API

```rust,ignore
use std::sync::atomic::AtomicBool;
use vidgate::{Image, Limits, Ssimulacra2};

// Buffers for one frame size, allocated once: 72·W·H + 24·W bytes (142 MiB at 1080p).
let mut scorer = Ssimulacra2::new(1920, 1080, &Limits::new(160 << 20))?;
let cancel = AtomicBool::new(false);
// Interleaved sRGB RGB, 8-bit (Image::Rgb8) or 16-bit (Image::Rgb16); reused for every pair.
let score: f64 = scorer.score(Image::Rgb8(&reference), Image::Rgb8(&distorted), &cancel)?;
```

The score is 100 for identical frames and lower for worse ones. It is not symmetric: the
reference goes first.

The errors are the codes `TooSmall`, `SizeMismatch`, `LimitExceeded` and `Cancelled`.

Every call runs on the calling thread; only the reference path will use `max_threads`.

`examples/score.rs` scores two PPM files the way `ssimulacra2 a.ppm b.ppm` does.

```rust,ignore
use vidgate::{Limits, Params, check_av1};

// The copy's parameters, the same values the encoder was given.
let params = Params { short_side_cap: Some(360), ..Params::default() };
let record = check_av1(source, copy, &params, &Limits::new(64 << 20), &cancel)?;
let json: String = record.to_json(); // one line, integers only, "v":1 first
let pass: bool = record.pass();      // false until the reference checks land
```

A problem in the source is an `Err`; a problem in the copy, an unreadable copy included, is a
failed check in the record. The caller records the library revisions, lockfile hashes and time.

## Licence

MIT (`LICENSE`). `src/ssimulacra2.rs` is a port of libjxl code. libjxl is under the BSD-3-Clause
licence, and its copyright notice and licence text are in `NOTICE`. `pow` and `exp` in
`src/colour.rs` are ports of fdlibm (from FreeBSD msun); its notice is in `NOTICE` too.
