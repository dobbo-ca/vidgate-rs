# Level limits

The module `level` checks that a copy's declared level is within the level limits for its coded
size and timing, and runs the HEVC CPB and access-unit size checks over the real access-unit
sizes. It checks a declared level; it never chooses one. It is written from the specifications,
separately from the encoders.

Sources:

- ITU-T H.265 (V9, 09/2023), Annex A: A.4.1 (general tier and level limits), A.4.2
  (profile-specific level limits for the video profiles), Table A.8 (general tier and level
  limits), Table A.9 (tier and level limits for the video profiles) and Table A.10
  (`FormatCapabilityFactor`). The 2013 edition numbers the first two tables A-1 and A-2.
- AV1 Bitstream & Decoding Process Specification, Annex A.3 (levels) and Annex E (minimum
  presentation interval).
- Dolby Vision Profiles and Levels, Dolby's public specification: the level table (maximum
  pixel rate, maximum width, main-tier bit rate) for the Dolby Vision level of a copy of a Dolby
  Vision 8.4 source (`level::dv`, below). FFmpeg's `dv_levels` lists the same rows; it gives
  450 Mbps for the high tier of level 12 where Dolby's page gives 480, and the high tier is not
  used here.

All arithmetic is exact integers in `i128`; there are no floats.

## API

```rust,ignore
pub enum Codec { Hevc, Av1 }
pub enum HevcProfile { Main, Main10 }
pub struct Timing { pub ts: u32, pub g_min: Option<i128>, pub s_max: u32 }
Timing::new(ts: u32, g_min: Option<i128>, s_max: u32) -> Timing // const
pub enum Limit {
    UndefinedLevel, AboveHighestAllowed, PictureSize, Width, Height,
    LumaSampleRate, FrameInterval, DisplayRate, HeaderRate, PresentationInterval,
}

vidgate::level::check(codec: Codec, level: u8, w: u32, h: u32, t: &Timing, limits: &Limits)
    -> Result<Option<Limit>, Error>
vidgate::level::levels(codec: Codec) -> &'static [u8]
vidgate::level::cpb(aus: impl IntoIterator<Item = (u32, i64)>, ts: u32, bit_rate: u32,
    buffer: u32, limits: &Limits) -> Result<Option<usize>, Error>
vidgate::level::au_size(row: &HevcLevel, profile: HevcProfile, w: u32, h: u32, ts: u32,
    aus: impl IntoIterator<Item = (u32, i64)>, limits: &Limits) -> Result<Option<usize>, Error>
vidgate::level::{HEVC, AV1} // the table rows, Main tier
vidgate::level::dv(w: u32, h: u32, t: &Timing, limits: &Limits)
    -> Result<Option<&'static DvLevel>, Error>
vidgate::level::{DV, DV_HIGHEST} // the Dolby Vision rows, main tier; the copy bound, 9
```

`level::dv` gives the lowest Dolby Vision level of a `w` x `h` copy: the first row of `DV` with
`w <= max_width` and `w * h * ts <= max_pps * g`, `g` being `t.g_min`, or `ts` for a single
frame (1 frame a second), the rule of the codec level over the kept frames. `None` when no row
fits (wider than 7680, past level 13, or a gap of 0 or less). `ts = 0` is `Unsupported(Timing)`.
The bound `DV_HIGHEST` is checked by the caller (`docs/tracks.md`, `dolby`).

`level` is the HEVC `general_level_idc` (30 times the level number: 4.1 is 123) or the AV1
`seq_level_idx` (level `X.Y` is `4 * (X - 2) + Y`: 4.1 is 9). `Timing` is what `rate::plan`
gives: `ts` the timescale, `g_min` the smallest gap between consecutive frames in ticks (`None`
with fewer than 2 frames), `s_max` the most frames in any window `(p - ts, p]`. `ts = 0` is
`Unsupported(Timing)`. Nothing allocates.

## `level::check`

`Ok(None)` when the level is within every limit; otherwise `Ok(Some(limit))` for the first
failing limit, in this order:

1. **Undefined level.** No table row (for HEVC also not 255, level 8.5; for AV1 not 31).
2. **Above the highest allowed level.** The copies use at most HEVC 5.1 and AV1 4.1; AV1 stops
   at 4.1 until a level 5 copy is proven to play on hardware. HEVC 8.5 and AV1 31, which have
   no limits, are above it too.
3. **Size.** HEVC (A.4.1 a to c), with `W8` and `H8` the width and height rounded up to
   multiples of 8 (the coded `pic_width_in_luma_samples` and `pic_height_in_luma_samples`):
   `W8 * H8 <= MaxLumaPs`, `W8^2 <= 8 * MaxLumaPs`, `H8^2 <= 8 * MaxLumaPs`. AV1 (A.3), on the
   width and height as given: `W * H <= MaxPicSize`, `W <= MaxHSize`, `H <= MaxVSize`.
4. **AV1 header rate.** `s_max <= MaxHeaderRate` (`NumFrameHeadersSec`, one frame header per
   frame).
5. **Rates**, only when `g_min` is `Some`:
   - HEVC (A.4.2 a, Main tier, `fR = 1/300` s): every gap is at least
     `Max(PicSizeInSamplesY / MaxLumaSr, fR)`, that is `W8 * H8 * ts <= MaxLumaSr * g_min`
     (`LumaSampleRate`) and `300 * g_min >= ts` (`FrameInterval`).
   - AV1 display rate (A.3): `W * H * ts <= MaxDisplayRate * g_min`.
   - AV1 minimum presentation interval (Annex E): every gap is at least
     `Max(W * H / MaxDisplayRate, MinFrameTime)` with
     `MinFrameTime = MaxDecodeRate / (MaxHeaderRate * MaxDisplayRate)`; the second term is
     `g_min * MaxHeaderRate * MaxDisplayRate >= ts * MaxDecodeRate`.

The AV1 checks assume one decoded frame per temporal unit (no hidden frames). The decode-rate
limit is then implied by the display-rate limit, because `MaxDecodeRate >= MaxDisplayRate` in
every row. HEVC has no header-rate limit: more than 300 frames in one second means a gap below
1/300 s, which `FrameInterval` rejects. `g_min` is clamped to `[-1, 2^80]` first, which changes
no result and keeps every product below `2^123`.

`levels(codec)` lists the table rows in increasing order, so a caller can step to the next
lower defined level.

## `level::cpb`

The HEVC CPB run (Annex C, VBR, with the largest initial removal delay `buffer / bit_rate`).
The input is `(bytes, removal time in ticks)` per access unit in decode order. Bits of each unit
arrive at `bit_rate` from `removal - buffer / bit_rate`, or from the end of the previous unit's
arrival if that is later. A unit whose last bit arrives after its removal time underflows. Under
this schedule the buffer never holds more than `buffer` bits, so the run is equivalent to
`8 * (bytes of units m..=n) <= bit_rate * (removal(n) - removal(m)) / ts + buffer` for every
`m <= n`. In ticks scaled by `bit_rate * ts`, one running value is kept (O(1) memory).

For a copy, `bit_rate` is the cap (`MaxBR * 1000` of the level, or a lower cap) and `buffer` is
`MaxCPB * 1000` of the level (`CpbVclFactor` 1000 for Main and Main 10; every row's products fit
`u32`). `HevcLevel::cpb_vcl` gives the pair `(MaxBR * 1000, MaxCPB * 1000)`: the rate from
`MaxBR`, the size from `MaxCPB`. The VCL factors (1000) are below the NAL factors (1100), so a
stream that passes with them also passes the NAL-unit limits. The result is `Ok(None)`, or `Ok(Some(n))` for the first unit that underflows.

## `level::au_size`

H.265 A.4.2 g) and h) at a level row, with `MinCr = MinCrBase` (Main tier; `MinCrScaleFactor`
and `HbrFactor` are 1 for Main and Main 10) and `FormatCapabilityFactor` 1.5 (Main) or 1.875
(Main 10):

- access unit 0: `bytes <= FormatCapabilityFactor * Max(W8 * H8, MaxLumaSr / 300) / MinCr`
  (its CPB removal time is its nominal removal time, so the delay term is 0);
- access unit `n > 0`:
  `bytes <= FormatCapabilityFactor * MaxLumaSr * (removal(n) - removal(n - 1)) / ts / MinCr`.

Each is cross-multiplied into integers. The result is `Ok(None)`, or `Ok(Some(n))` for the first
unit above its bound.

## Tables

HEVC, Main tier (Tables A.8 and A.9). `MaxCPB` is in 1000 bits and `MaxBR` in 1000 bits/s for
Main and Main 10.

| Level | idc | MaxLumaPs | MaxCPB | Slices | Tile rows x cols | MaxLumaSr | MaxBR | MinCrBase |
|---|---|---|---|---|---|---|---|---|
| 1 | 30 | 36,864 | 350 | 16 | 1 x 1 | 552,960 | 128 | 2 |
| 2 | 60 | 122,880 | 1,500 | 16 | 1 x 1 | 3,686,400 | 1,500 | 2 |
| 2.1 | 63 | 245,760 | 3,000 | 20 | 1 x 1 | 7,372,800 | 3,000 | 2 |
| 3 | 90 | 552,960 | 6,000 | 30 | 2 x 2 | 16,588,800 | 6,000 | 2 |
| 3.1 | 93 | 983,040 | 10,000 | 40 | 3 x 3 | 33,177,600 | 10,000 | 2 |
| 4 | 120 | 2,228,224 | 12,000 | 75 | 5 x 5 | 66,846,720 | 12,000 | 4 |
| 4.1 | 123 | 2,228,224 | 20,000 | 75 | 5 x 5 | 133,693,440 | 20,000 | 4 |
| 5 | 150 | 8,912,896 | 25,000 | 200 | 11 x 10 | 267,386,880 | 25,000 | 6 |
| 5.1 | 153 | 8,912,896 | 40,000 | 200 | 11 x 10 | 534,773,760 | 40,000 | 8 |
| 5.2 | 156 | 8,912,896 | 60,000 | 200 | 11 x 10 | 1,069,547,520 | 60,000 | 8 |
| 6 | 180 | 35,651,584 | 60,000 | 600 | 22 x 20 | 1,069,547,520 | 60,000 | 8 |
| 6.1 | 183 | 35,651,584 | 120,000 | 600 | 22 x 20 | 2,139,095,040 | 120,000 | 8 |
| 6.2 | 186 | 35,651,584 | 240,000 | 600 | 22 x 20 | 4,278,190,080 | 240,000 | 6 |
| 6.3 | 189 | 80,216,064 | 240,000 | 600 | 22 x 20 | 4,812,963,840 | 320,000 | 6 |
| 7 | 210 | 142,606,336 | 240,000 | 1,800 | 44 x 40 | 4,812,963,840 | 320,000 | 6 |
| 7.1 | 213 | 142,606,336 | 480,000 | 1,800 | 44 x 40 | 8,556,380,160 | 480,000 | 6 |
| 7.2 | 216 | 142,606,336 | 960,000 | 1,800 | 44 x 40 | 17,112,760,320 | 960,000 | 6 |

AV1, Main tier (A.3). `MinFrameTime` is derived.

| Level | idx | MaxPicSize | MaxHSize | MaxVSize | MaxDisplayRate | MaxDecodeRate | MaxHeaderRate | MainMbps | MainCR | MaxTiles | MaxTileCols | MinFrameTime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.0 | 0 | 147,456 | 2048 | 1152 | 4,423,680 | 5,529,600 | 150 | 1.5 | 2 | 8 | 4 | 1/120 s |
| 2.1 | 1 | 278,784 | 2816 | 1584 | 8,363,520 | 10,454,400 | 150 | 3 | 2 | 8 | 4 | 1/120 s |
| 3.0 | 4 | 665,856 | 4352 | 2448 | 19,975,680 | 24,969,600 | 150 | 6 | 2 | 16 | 6 | 1/120 s |
| 3.1 | 5 | 1,065,024 | 5504 | 3096 | 31,950,720 | 39,938,400 | 150 | 10 | 2 | 16 | 6 | 1/120 s |
| 4.0 | 8 | 2,359,296 | 6144 | 3456 | 70,778,880 | 77,856,768 | 300 | 12 | 4 | 32 | 8 | 11/3000 s |
| 4.1 | 9 | 2,359,296 | 6144 | 3456 | 141,557,760 | 155,713,536 | 300 | 20 | 4 | 32 | 8 | 11/3000 s |
| 5.0 | 12 | 8,912,896 | 8192 | 4352 | 267,386,880 | 273,715,200 | 300 | 30 | 6 | 64 | 8 | 297/87040 s |
| 5.1 | 13 | 8,912,896 | 8192 | 4352 | 534,773,760 | 547,430,400 | 300 | 40 | 8 | 64 | 8 | 297/87040 s |
| 5.2 | 14 | 8,912,896 | 8192 | 4352 | 1,069,547,520 | 1,094,860,800 | 300 | 60 | 8 | 64 | 8 | 297/87040 s |
| 5.3 | 15 | 8,912,896 | 8192 | 4352 | 1,069,547,520 | 1,176,502,272 | 300 | 60 | 8 | 64 | 8 | 11/3000 s |
| 6.0 | 16 | 35,651,584 | 16384 | 8704 | 1,069,547,520 | 1,176,502,272 | 300 | 60 | 8 | 128 | 16 | 11/3000 s |
| 6.1 | 17 | 35,651,584 | 16384 | 8704 | 2,139,095,040 | 2,189,721,600 | 300 | 100 | 8 | 128 | 16 | 297/87040 s |
| 6.2 | 18 | 35,651,584 | 16384 | 8704 | 4,278,190,080 | 4,379,443,200 | 300 | 160 | 8 | 128 | 16 | 297/87040 s |
| 6.3 | 19 | 35,651,584 | 16384 | 8704 | 4,278,190,080 | 4,706,009,088 | 300 | 160 | 8 | 128 | 16 | 11/3000 s |

Dolby Vision, main tier (Dolby's Profiles and Levels). The pixel rate is the luma samples per
second, written in `src/level.rs` as width x height x frame rate.

| Level | Max pixel rate | As | Max width | Main tier Mbps |
|---|---|---|---|---|
| 01 | 22,118,400 | 1280 x 720 x 24 | 1280 | 20 |
| 02 | 27,648,000 | 1280 x 720 x 30 | 1280 | 20 |
| 03 | 49,766,400 | 1920 x 1080 x 24 | 1920 | 20 |
| 04 | 62,208,000 | 1920 x 1080 x 30 | 2560 | 20 |
| 05 | 124,416,000 | 1920 x 1080 x 60 | 3840 | 20 |
| 06 | 199,065,600 | 3840 x 2160 x 24 | 3840 | 25 |
| 07 | 248,832,000 | 3840 x 2160 x 30 | 3840 | 25 |
| 08 | 398,131,200 | 3840 x 2160 x 48 | 3840 | 40 |
| 09 | 497,664,000 | 3840 x 2160 x 60 | 3840 | 40 |
| 10 | 995,328,000 | 3840 x 2160 x 120 | 3840 | 60 |
| 11 | 995,328,000 | 3840 x 2160 x 120 | 7680 | 60 |
| 12 | 1,990,656,000 | 7680 x 4320 x 60 | 7680 | 120 |
| 13 | 3,981,312,000 | 7680 x 4320 x 120 | 7680 | 240 |

A copy is held to level 09 at most (as to AV1 4.1, whose 141,557,760 samples a second keep a
copy at level 06 or below unless it is wider than 3840, which is level 11). The main-tier rate
of the copy's level caps its bytes with `MainMbps` (`docs/av1.md`, `limits` bit 9).

## Golden vectors

Unit tests hold, with exact expected values:

- Every row of the rate design section 6 level table (640x360 to 3840x2160, gaps 1/30 to
  1/240 s): the lowest passing table level, the limit the next lower level fails, and `check`
  accepting the level or reporting it above the highest allowed level. 3840x2160 at 120 fits
  no allowed level of either codec.
- Rate design section 8, property 12: E9 at 1080p (`ts` 6000, `g_min` 101) is HEVC 4.1 and AV1
  4.1; 640x360 at 1/30 s gaps is AV1 2.1; 640x360 at `ts` 6000 with `p` = 0, 49 is AV1 4.0
  (3.1 fails the presentation interval: `234,837,792,000 < 239,630,400,000`); 640x360 at
  `ts` 600 with `p` = 0, 2 fits no AV1 level (at 5.2 `641,728,512,000 < 656,916,480,000`) and is
  HEVC 4.1, with `fR` met exactly.
- The `s_max` cap vector (`ts` 600, `pts` 0..=301, 1920x1080: `s_max` 301, `g_min` 1): rejected
  at every level of both codecs.
- Next lower defined levels, undefined indices, the highest allowed levels, size and rate
  bounds at equality and one past, and the CPB and A.4.2 bounds at equality and one byte over.
- Dolby Vision (`dolby_vision_levels`): the 13 rows in order with rising pixel rates; 1080p30 is
  level 04 at its edge and 05 with a gap one tick short at 90 kHz; 2160x1080 at 60 is 06; one
  32x24 frame is 01; one 4096x2160 frame is 11, past the bound; 7681 wide and a gap of 0 fit
  none; `ts` 0 is `Unsupported(Timing)`; the main-tier rates up to level 09.
