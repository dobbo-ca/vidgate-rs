//! Level limits of a copy: the HEVC and AV1 level tables, the check of a declared level against
//! the copy's size and timing, and the HEVC CPB and access-unit size checks (`docs/level.md`).
//!
//! Sources: ITU-T H.265 (V9, 09/2023) Annex A (A.4.1, A.4.2, Tables A.8, A.9 and A.10) and the
//! AV1 Bitstream & Decoding Process Specification, Annex A.3 (levels) and Annex E (minimum
//! presentation interval); Dolby's public Dolby Vision profiles and levels specification for
//! the Dolby Vision level table ([`DV`]). Every check is exact integer arithmetic in `i128`; the
//! bounds that rule out overflow are given at each function. Nothing here allocates, so `Limits`
//! is taken for a uniform API and never binds.

use crate::{Error, Feature, Limits};

/// The codec of the copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// H.265, Main or Main 10 profile, Main tier. The level is `general_level_idc` (30 times the
    /// level number).
    Hevc,
    /// AV1, `seq_profile` 0, `seq_tier` 0. The level is `seq_level_idx`.
    Av1,
}

/// The HEVC profile, for `FormatCapabilityFactor` (H.265 Table A.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HevcProfile {
    /// `FormatCapabilityFactor` 1.5.
    Main,
    /// `FormatCapabilityFactor` 1.875.
    Main10,
}

/// The copy's timing, as `rate::plan` gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timing {
    /// The `mdhd` timescale.
    pub ts: u32,
    /// The smallest gap between consecutive frames in ticks; `None` with fewer than 2 frames.
    pub g_min: Option<i128>,
    /// The most frames in any window `(p - ts, p]`.
    pub s_max: u32,
}

impl Timing {
    /// The timing from its three facts; a field added later gets a default here, so callers
    /// outside this crate keep compiling.
    pub const fn new(ts: u32, g_min: Option<i128>, s_max: u32) -> Timing {
        Timing { ts, g_min, s_max }
    }
}

/// The first limit a declared level fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    /// The level is not defined (no table row and not the unconstrained level).
    UndefinedLevel,
    /// The level is above the highest level the copies may use: HEVC 5.1, AV1 4.1. The
    /// unconstrained levels (HEVC 8.5, AV1 `seq_level_idx` 31) are above it too.
    AboveHighestAllowed,
    /// Picture samples above `MaxLumaPs` (HEVC) or `MaxPicSize` (AV1).
    PictureSize,
    /// Width above `Sqrt(8 * MaxLumaPs)` (HEVC) or `MaxHSize` (AV1).
    Width,
    /// Height above `Sqrt(8 * MaxLumaPs)` (HEVC) or `MaxVSize` (AV1).
    Height,
    /// HEVC: a gap shorter than `PicSizeInSamplesY / MaxLumaSr` (A.4.2 a).
    LumaSampleRate,
    /// HEVC: a gap shorter than `fR = 1/300` s (A.4.2 a).
    FrameInterval,
    /// AV1: a gap shorter than `W * H / MaxDisplayRate`.
    DisplayRate,
    /// AV1: more than `MaxHeaderRate` frames in one second (`s_max`).
    HeaderRate,
    /// AV1: a gap shorter than `MinFrameTime = MaxDecodeRate / (MaxHeaderRate * MaxDisplayRate)`
    /// (Annex E, minimum presentation interval).
    PresentationInterval,
}

/// One row of H.265 Tables A.8 and A.9, Main tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HevcLevel {
    /// `general_level_idc`.
    pub idc: u8,
    /// `MaxLumaPs`, samples.
    pub max_luma_ps: u64,
    /// `MaxCPB`, Main tier, in units of `CpbVclFactor` (1000 for Main and Main 10) bits.
    pub max_cpb: u32,
    /// `MaxSliceSegmentsPerPicture`.
    pub max_slice_segments: u32,
    /// `MaxTileRows`.
    pub max_tile_rows: u32,
    /// `MaxTileCols`.
    pub max_tile_cols: u32,
    /// `MaxLumaSr`, samples per second.
    pub max_luma_sr: u64,
    /// `MaxBR`, Main tier, in units of `BrVclFactor` (1000 for Main and Main 10) bits per second.
    pub max_br: u32,
    /// `MinCrBase`, Main tier (`MinCr` for Main and Main 10).
    pub min_cr_base: u32,
}

/// One row of the AV1 Annex A.3 level tables, Main tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1Level {
    /// `seq_level_idx`: level `X.Y` is `4 * (X - 2) + Y`.
    pub idx: u8,
    /// `MaxPicSize`, samples.
    pub max_pic_size: u64,
    /// `MaxHSize`, samples.
    pub max_h_size: u32,
    /// `MaxVSize`, samples.
    pub max_v_size: u32,
    /// `MaxDisplayRate`, samples per second.
    pub max_display_rate: u64,
    /// `MaxDecodeRate`, samples per second.
    pub max_decode_rate: u64,
    /// `MaxHeaderRate`, frame headers per second.
    pub max_header_rate: u32,
    /// `MainMbps` in kbit/s (1000 times the table value).
    pub main_kbps: u32,
    /// `MainCR` (`MinCompBasis` at `seq_tier` 0).
    pub main_cr: u32,
    /// `MaxTiles`.
    pub max_tiles: u32,
    /// `MaxTileCols`.
    pub max_tile_cols: u32,
}

impl HevcLevel {
    /// The CPB input rate and size for [`cpb`] at this level: `(MaxBR * BrVclFactor` bits/s,
    /// `MaxCPB * CpbVclFactor` bits), both factors 1000 for Main and Main 10. The rate comes from
    /// `MaxBR` and the size from `MaxCPB`. The VCL factors are below the NAL ones (1100), so a
    /// stream that passes with them also passes the NAL-unit limits.
    pub const fn cpb_vcl(&self) -> (u32, u32) {
        (
            self.max_br.saturating_mul(1000),
            self.max_cpb.saturating_mul(1000),
        )
    }
}

/// A row from its Table A.8 columns `(MaxLumaPs, MaxCPB, MaxSliceSegmentsPerPicture,
/// MaxTileRows, MaxTileCols)` and Table A.9 columns `(MaxLumaSr, MaxBR, MinCrBase)`.
const fn hevc(idc: u8, a8: (u64, u32, u32, u32, u32), a9: (u64, u32, u32)) -> HevcLevel {
    HevcLevel {
        idc,
        max_luma_ps: a8.0,
        max_cpb: a8.1,
        max_slice_segments: a8.2,
        max_tile_rows: a8.3,
        max_tile_cols: a8.4,
        max_luma_sr: a9.0,
        max_br: a9.1,
        min_cr_base: a9.2,
    }
}

/// H.265 V9 (09/2023) Tables A.8 and A.9, Main tier, every level but 8.5 (which has no limits).
/// Every value is from the spec text. Rate design section 6 lists `MaxLumaPs`, `MaxLumaSr` and
/// `MaxBR` (as the cap) for 2.1, 3, 4, 4.1, 5, 5.1 and 5.2, and those values agree with these rows.
pub const HEVC: [HevcLevel; 17] = [
    hevc(30, (36_864, 350, 16, 1, 1), (552_960, 128, 2)),
    hevc(60, (122_880, 1_500, 16, 1, 1), (3_686_400, 1_500, 2)),
    hevc(63, (245_760, 3_000, 20, 1, 1), (7_372_800, 3_000, 2)),
    hevc(90, (552_960, 6_000, 30, 2, 2), (16_588_800, 6_000, 2)),
    hevc(93, (983_040, 10_000, 40, 3, 3), (33_177_600, 10_000, 2)),
    hevc(120, (2_228_224, 12_000, 75, 5, 5), (66_846_720, 12_000, 4)),
    hevc(123, (2_228_224, 20_000, 75, 5, 5), (133_693_440, 20_000, 4)),
    hevc(
        150,
        (8_912_896, 25_000, 200, 11, 10),
        (267_386_880, 25_000, 6),
    ),
    hevc(
        153,
        (8_912_896, 40_000, 200, 11, 10),
        (534_773_760, 40_000, 8),
    ),
    hevc(
        156,
        (8_912_896, 60_000, 200, 11, 10),
        (1_069_547_520, 60_000, 8),
    ),
    hevc(
        180,
        (35_651_584, 60_000, 600, 22, 20),
        (1_069_547_520, 60_000, 8),
    ),
    hevc(
        183,
        (35_651_584, 120_000, 600, 22, 20),
        (2_139_095_040, 120_000, 8),
    ),
    hevc(
        186,
        (35_651_584, 240_000, 600, 22, 20),
        (4_278_190_080, 240_000, 6),
    ),
    hevc(
        189,
        (80_216_064, 240_000, 600, 22, 20),
        (4_812_963_840, 320_000, 6),
    ),
    hevc(
        210,
        (142_606_336, 240_000, 1_800, 44, 40),
        (4_812_963_840, 320_000, 6),
    ),
    hevc(
        213,
        (142_606_336, 480_000, 1_800, 44, 40),
        (8_556_380_160, 480_000, 6),
    ),
    hevc(
        216,
        (142_606_336, 960_000, 1_800, 44, 40),
        (17_112_760_320, 960_000, 6),
    ),
];

/// A row from `(MaxPicSize, MaxHSize, MaxVSize)`, `(MaxDisplayRate, MaxDecodeRate,
/// MaxHeaderRate)`, `(MainMbps * 1000, MainCR)` and `(MaxTiles, MaxTileCols)`.
const fn av1(
    idx: u8,
    size: (u64, u32, u32),
    rates: (u64, u64, u32),
    main: (u32, u32),
    tiles: (u32, u32),
) -> Av1Level {
    Av1Level {
        idx,
        max_pic_size: size.0,
        max_h_size: size.1,
        max_v_size: size.2,
        max_display_rate: rates.0,
        max_decode_rate: rates.1,
        max_header_rate: rates.2,
        main_kbps: main.0,
        main_cr: main.1,
        max_tiles: tiles.0,
        max_tile_cols: tiles.1,
    }
}

const AV1_2: (u64, u32, u32) = (147_456, 2048, 1152);
const AV1_21: (u64, u32, u32) = (278_784, 2816, 1584);
const AV1_3: (u64, u32, u32) = (665_856, 4352, 2448);
const AV1_31: (u64, u32, u32) = (1_065_024, 5504, 3096);
const AV1_4: (u64, u32, u32) = (2_359_296, 6144, 3456);
const AV1_5: (u64, u32, u32) = (8_912_896, 8192, 4352);
const AV1_6: (u64, u32, u32) = (35_651_584, 16384, 8704);

/// AV1 Annex A.3, every defined level (2.0 to 6.3), Main tier. Every value is from the spec
/// text. Rate design section 6 lists `MaxPicSize`, the display, decode and header rates and
/// `MainCR` it uses, and `MainMbps` for 2.0 to 5.2; those values agree with these rows.
pub const AV1: [Av1Level; 14] = [
    av1(0, AV1_2, (4_423_680, 5_529_600, 150), (1_500, 2), (8, 4)),
    av1(1, AV1_21, (8_363_520, 10_454_400, 150), (3_000, 2), (8, 4)),
    av1(4, AV1_3, (19_975_680, 24_969_600, 150), (6_000, 2), (16, 6)),
    av1(
        5,
        AV1_31,
        (31_950_720, 39_938_400, 150),
        (10_000, 2),
        (16, 6),
    ),
    av1(
        8,
        AV1_4,
        (70_778_880, 77_856_768, 300),
        (12_000, 4),
        (32, 8),
    ),
    av1(
        9,
        AV1_4,
        (141_557_760, 155_713_536, 300),
        (20_000, 4),
        (32, 8),
    ),
    av1(
        12,
        AV1_5,
        (267_386_880, 273_715_200, 300),
        (30_000, 6),
        (64, 8),
    ),
    av1(
        13,
        AV1_5,
        (534_773_760, 547_430_400, 300),
        (40_000, 8),
        (64, 8),
    ),
    av1(
        14,
        AV1_5,
        (1_069_547_520, 1_094_860_800, 300),
        (60_000, 8),
        (64, 8),
    ),
    av1(
        15,
        AV1_5,
        (1_069_547_520, 1_176_502_272, 300),
        (60_000, 8),
        (64, 8),
    ),
    av1(
        16,
        AV1_6,
        (1_069_547_520, 1_176_502_272, 300),
        (60_000, 8),
        (128, 16),
    ),
    av1(
        17,
        AV1_6,
        (2_139_095_040, 2_189_721_600, 300),
        (100_000, 8),
        (128, 16),
    ),
    av1(
        18,
        AV1_6,
        (4_278_190_080, 4_379_443_200, 300),
        (160_000, 8),
        (128, 16),
    ),
    av1(
        19,
        AV1_6,
        (4_278_190_080, 4_706_009_088, 300),
        (160_000, 8),
        (128, 16),
    ),
];

const HEVC_LEVELS: [u8; 17] = [
    30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186, 189, 210, 213, 216,
];
const AV1_LEVELS: [u8; 14] = [0, 1, 4, 5, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19];

/// The highest allowed level and the unconstrained level of each codec. AV1 stops at 4.1 until a
/// level 5 copy is proven to play on hardware.
const fn bounds(codec: Codec) -> (u8, u8) {
    match codec {
        Codec::Hevc => (153, 255),
        Codec::Av1 => (9, 31),
    }
}

/// The defined levels of `codec` in increasing order (the rows of [`HEVC`] or [`AV1`]), so a
/// caller can find the next lower defined level. The unconstrained levels are not listed.
pub fn levels(codec: Codec) -> &'static [u8] {
    match codec {
        Codec::Hevc => &HEVC_LEVELS,
        Codec::Av1 => &AV1_LEVELS,
    }
}

/// One row of the Dolby Vision level table, main tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DvLevel {
    /// `dv_level`.
    pub level: u8,
    /// The most luma samples per second (width x height x frame rate).
    pub max_pps: u64,
    /// The largest width.
    pub max_width: u32,
    /// The main-tier bit rate in kbit/s (1000 times the table's Mbps).
    pub main_kbps: u32,
}

const fn dv_row(level: u8, max_pps: u64, max_width: u32, main_mbps: u32) -> DvLevel {
    DvLevel {
        level,
        max_pps,
        max_width,
        main_kbps: main_mbps * 1000,
    }
}

/// The Dolby Vision levels 1 to 13 from Dolby's public profiles and levels specification (the
/// level table, main tier). FFmpeg's `dv_levels` has the same pixel rates, widths and main-tier
/// rates; the high-tier rates are not used here.
pub const DV: [DvLevel; 13] = [
    dv_row(1, 1280 * 720 * 24, 1280, 20),
    dv_row(2, 1280 * 720 * 30, 1280, 20),
    dv_row(3, 1920 * 1080 * 24, 1920, 20),
    dv_row(4, 1920 * 1080 * 30, 2560, 20),
    dv_row(5, 1920 * 1080 * 60, 3840, 20),
    dv_row(6, 3840 * 2160 * 24, 3840, 25),
    dv_row(7, 3840 * 2160 * 30, 3840, 25),
    dv_row(8, 3840 * 2160 * 48, 3840, 40),
    dv_row(9, 3840 * 2160 * 60, 3840, 40),
    dv_row(10, 3840 * 2160 * 120, 3840, 60),
    dv_row(11, 3840 * 2160 * 120, 7680, 60),
    dv_row(12, 7680 * 4320 * 60, 7680, 120),
    dv_row(13, 7680 * 4320 * 120, 7680, 240),
];

/// The highest Dolby Vision level a copy may use: 09. Under AV1 4.1 a copy above 3840 wide is
/// the only one past it (level 11).
pub const DV_HIGHEST: u8 = 9;

/// The lowest Dolby Vision level of a `w` x `h` copy with timing `t`: the first row of [`DV`]
/// with `w <= max_width` and `w * h * ts <= max_pps * g`, `g` the shortest gap `t.g_min`, or
/// `ts` for a single frame (1 frame per second). The same rate rule as the codec level. `None`
/// when no row fits. The bound [`DV_HIGHEST`] is the caller's. Bounds as in [`check`]: the
/// samples per tick product is below `2^96` and `max_pps * g` below `2^113`, with `g` clamped
/// to `[-1, 2^80]`.
///
/// Errors: `Unsupported(Timing)` for `t.ts = 0`.
pub fn dv(w: u32, h: u32, t: &Timing, _limits: &Limits) -> Result<Option<&'static DvLevel>, Error> {
    if t.ts == 0 {
        return Err(Error::Unsupported(Feature::Timing));
    }
    let ts = i128::from(t.ts);
    let g = t.g_min.unwrap_or(ts).clamp(-1, 1 << 80);
    let rate = i128::from(w) * i128::from(h) * ts;
    let fits = |r: &&DvLevel| w <= r.max_width && rate <= i128::from(r.max_pps) * g;
    Ok(DV.iter().find(fits))
}

/// Checks the declared `level` of a `w` x `h` copy with timing `t`: `Ok(None)` when it is within
/// every limit, `Ok(Some(limit))` for the first limit it fails. Order: undefined level, above
/// the highest allowed level, picture size, width, height, then the rate limits (skipped when
/// `t.g_min` is `None`, except the AV1 header rate).
///
/// HEVC pads `w` and `h` up to multiples of 8 (`PicSizeInSamplesY` of the coded picture); AV1
/// uses them as given. AV1 assumes one decoded frame per temporal unit (no hidden frames), so
/// the decode-rate limit is implied by the display-rate limit (`MaxDecodeRate >=
/// MaxDisplayRate` in every row). HEVC has no header-rate limit: more than 300 frames in a
/// second means a gap below 1/300 s, which `FrameInterval` rejects.
///
/// Errors: `Unsupported(Timing)` for `t.ts = 0`.
pub fn check(
    codec: Codec,
    level: u8,
    w: u32,
    h: u32,
    t: &Timing,
    _limits: &Limits,
) -> Result<Option<Limit>, Error> {
    if t.ts == 0 {
        return Err(Error::Unsupported(Feature::Timing));
    }
    let (highest, unconstrained) = bounds(codec);
    let found = table_limit(codec, level, w, h, t);
    Ok(match found {
        Some(Limit::UndefinedLevel) if level != unconstrained => found,
        _ if level > highest => Some(Limit::AboveHighestAllowed),
        _ => found,
    })
}

/// The table limits alone, with no ceiling. Bounds: `w8, h8 <= 2^32`, so picture samples are
/// below `2^65` and times `ts` below `2^97`; `g_min` is clamped to `[-1, 2^80]`, which changes no
/// result (every rate check fails at -1 as at any value up to 0 and passes from `2^80`, since
/// every rate is at least `2^19` samples per second), so a rate times `g_min` stays below `2^115`
/// and `g_min * MaxHeaderRate * MaxDisplayRate` below `2^122`.
fn table_limit(codec: Codec, level: u8, w: u32, h: u32, t: &Timing) -> Option<Limit> {
    let ts = i128::from(t.ts);
    let g = t.g_min.map(|g| g.clamp(-1, 1 << 80));
    match codec {
        Codec::Hevc => HEVC
            .iter()
            .find(|r| r.idc == level)
            .map_or(Some(Limit::UndefinedLevel), |r| hevc_limit(r, w, h, ts, g)),
        Codec::Av1 => AV1
            .iter()
            .find(|r| r.idx == level)
            .map_or(Some(Limit::UndefinedLevel), |r| {
                av1_limit(r, w, h, ts, g, t.s_max)
            }),
    }
}

/// H.265 A.4.1 a) to c) and A.4.2 a), Main tier (`fR = 1/300`).
fn hevc_limit(r: &HevcLevel, w: u32, h: u32, ts: i128, g: Option<i128>) -> Option<Limit> {
    let pad = |x: u32| i128::from(x.div_ceil(8)) * 8;
    let (w8, h8) = (pad(w), pad(h));
    let ps = i128::from(r.max_luma_ps);
    if w8 * h8 > ps {
        return Some(Limit::PictureSize);
    }
    if w8 * w8 > 8 * ps {
        return Some(Limit::Width);
    }
    if h8 * h8 > 8 * ps {
        return Some(Limit::Height);
    }
    // No gap (fewer than 2 frames): no rate limit applies.
    let g = g?;
    if w8 * h8 * ts > i128::from(r.max_luma_sr) * g {
        return Some(Limit::LumaSampleRate);
    }
    if 300 * g < ts {
        return Some(Limit::FrameInterval);
    }
    None
}

/// AV1 Annex A.3 size, display and header limits, and the Annex E minimum presentation interval.
fn av1_limit(r: &Av1Level, w: u32, h: u32, ts: i128, g: Option<i128>, s_max: u32) -> Option<Limit> {
    let ps = i128::from(w) * i128::from(h);
    if ps > i128::from(r.max_pic_size) {
        return Some(Limit::PictureSize);
    }
    if w > r.max_h_size {
        return Some(Limit::Width);
    }
    if h > r.max_v_size {
        return Some(Limit::Height);
    }
    if s_max > r.max_header_rate {
        return Some(Limit::HeaderRate);
    }
    let g = g?;
    let display = i128::from(r.max_display_rate);
    if ps * ts > display * g {
        return Some(Limit::DisplayRate);
    }
    if g * i128::from(r.max_header_rate) * display < ts * i128::from(r.max_decode_rate) {
        return Some(Limit::PresentationInterval);
    }
    None
}

/// The CPB leaky-bucket check (H.265 Annex C, VBR, with the largest initial removal delay
/// `buffer / bit_rate`): access units of `bytes` each, removed at `removal` ticks of `ts`, in
/// decode order, against `bit_rate` bits/s and a `buffer` of bits. Bits arrive at `bit_rate`
/// from `removal - buffer / bit_rate`, or from the end of the previous unit's arrival if later;
/// a unit whose last bit arrives after its removal time underflows. Under this schedule the
/// buffer never holds more than `buffer` bits, so the check is equivalent to
/// `8 * (bytes of units m..=n) <= bit_rate * (removal(n) - removal(m)) / ts + buffer` for every
/// `m <= n`. For a copy, `bit_rate` is the cap (`MaxBR * 1000` of the level, or lower) and
/// `buffer` is `MaxCPB * 1000` of the level. O(1) memory, one pass.
///
/// Returns `Ok(None)` when every unit arrives in time, `Ok(Some(n))` for the first unit `n` (in
/// the input order) that does not.
///
/// Errors: `Unsupported(Timing)` for `ts = 0`.
pub fn cpb(
    aus: impl IntoIterator<Item = (u32, i64)>,
    ts: u32,
    bit_rate: u32,
    buffer: u32,
    _limits: &Limits,
) -> Result<Option<usize>, Error> {
    if ts == 0 {
        return Err(Error::Unsupported(Feature::Timing));
    }
    // Times are scaled by `bit_rate * ts`: removal `p * bit_rate`, a unit's arrival
    // `8 * bytes * ts`, the initial delay `buffer * ts`. `|p * bit_rate| < 2^95`,
    // `buffer * ts < 2^64` and `8 * bytes * ts < 2^67`; the last arrival never passes the last
    // removal (the walk stops there), so every value stays within `2^97`.
    let (ts, rate, buffer) = (i128::from(ts), i128::from(bit_rate), i128::from(buffer));
    let mut last: Option<i128> = None;
    for (n, (bytes, removal)) in aus.into_iter().enumerate() {
        let remove = i128::from(removal) * rate;
        let earliest = remove - buffer * ts;
        let done = last.map_or(earliest, |l| l.max(earliest)) + 8 * i128::from(bytes) * ts;
        if done > remove {
            return Ok(Some(n));
        }
        last = Some(done);
    }
    Ok(None)
}

/// The H.265 A.4.2 g) and h) access-unit size bound at level `row` for a `w` x `h` picture
/// (padded to multiples of 8): access unit 0 holds at most
/// `FormatCapabilityFactor * Max(PicSizeInSamplesY, MaxLumaSr / 300) / MinCr` bytes (its CPB
/// removal time taken as its nominal removal time), and access unit `n > 0` at most
/// `FormatCapabilityFactor * MaxLumaSr * (removal(n) - removal(n - 1)) / ts / MinCr`, with
/// `MinCr = MinCrBase` (Main tier, `MinCrScaleFactor` and `HbrFactor` 1 for Main and Main 10).
/// The input is `(bytes, removal ticks)` per access unit in decode order. O(1) memory, one pass.
///
/// Returns `Ok(None)` when every unit is within its bound, `Ok(Some(n))` for the first that is
/// not.
///
/// Errors: `Unsupported(Timing)` for `ts = 0`.
pub fn au_size(
    row: &HevcLevel,
    profile: HevcProfile,
    w: u32,
    h: u32,
    ts: u32,
    aus: impl IntoIterator<Item = (u32, i64)>,
    _limits: &Limits,
) -> Result<Option<usize>, Error> {
    if ts == 0 {
        return Err(Error::Unsupported(Feature::Timing));
    }
    // FormatCapabilityFactor = num / den (Table A.10). Bounds: bytes * MinCr * den * ts * 300
    // < 2^32 * 2^3 * 2^3 * 2^32 * 2^9 = 2^79; num * MaxLumaSr * (a removal difference below
    // 2^64) < 2^4 * 2^35 * 2^64 = 2^103; 300 * PicSizeInSamplesY < 2^74.
    let (num, den) = match profile {
        HevcProfile::Main => (3, 2),
        HevcProfile::Main10 => (15, 8),
    };
    let pad = |x: u32| i128::from(x.div_ceil(8)) * 8;
    let sr = i128::from(row.max_luma_sr);
    let scale = i128::from(row.min_cr_base) * den;
    let mut prev: Option<i64> = None;
    for (n, (bytes, removal)) in aus.into_iter().enumerate() {
        let bytes = i128::from(bytes);
        let fits = match prev {
            None => bytes * scale * 300 <= num * sr.max(300 * pad(w) * pad(h)),
            Some(p) => {
                bytes * scale * i128::from(ts) <= num * sr * (i128::from(removal) - i128::from(p))
            }
        };
        if !fits {
            return Ok(Some(n));
        }
        prev = Some(removal);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: Limits = Limits::new(0);

    fn t(ts: u32, g_min: Option<i128>, s_max: u32) -> Timing {
        Timing::new(ts, g_min, s_max)
    }

    /// The lowest table level that passes, ignoring the allowed ceiling (test only: the gate
    /// checks a declared level and never chooses one).
    fn lowest(codec: Codec, w: u32, h: u32, t: &Timing) -> Option<u8> {
        levels(codec)
            .iter()
            .copied()
            .find(|&l| table_limit(codec, l, w, h, t).is_none())
    }

    /// The level below `level` in `levels(codec)`.
    fn below(codec: Codec, level: u8) -> Option<u8> {
        let list = levels(codec);
        let i = list.iter().position(|&l| l == level)?;
        i.checked_sub(1).and_then(|i| list.get(i).copied())
    }

    /// Checks that `level` is the lowest table level and that the next lower one fails with
    /// `fail`; then that `check` accepts `level` (or reports it above the ceiling).
    fn walk(codec: Codec, w: u32, h: u32, t: Timing, level: u8, fail: Limit) {
        assert_eq!(
            lowest(codec, w, h, &t),
            Some(level),
            "{codec:?} {w}x{h} {t:?}"
        );
        let lower = below(codec, level).expect("a lower level");
        assert_eq!(
            table_limit(codec, lower, w, h, &t),
            Some(fail),
            "{codec:?} {lower}"
        );
        // `check` reports a level above the ceiling before any table limit.
        let above = |l: u8| l > bounds(codec).0;
        let want_lower = if above(lower) {
            Limit::AboveHighestAllowed
        } else {
            fail
        };
        assert_eq!(
            check(codec, lower, w, h, &t, &L),
            Ok(Some(want_lower)),
            "{codec:?} {lower}"
        );
        let want = if above(level) {
            Some(Limit::AboveHighestAllowed)
        } else {
            None
        };
        assert_eq!(check(codec, level, w, h, &t, &L), Ok(want));
    }

    #[test]
    fn tables_are_consistent() {
        let hevc: Vec<u8> = HEVC.iter().map(|r| r.idc).collect();
        assert_eq!(hevc, HEVC_LEVELS);
        let av1: Vec<u8> = AV1.iter().map(|r| r.idx).collect();
        assert_eq!(av1, AV1_LEVELS);
        for list in [levels(Codec::Hevc), levels(Codec::Av1)] {
            assert!(list.windows(2).all(|p| p[0] < p[1]));
        }
        for r in &HEVC {
            assert!(r.idc.is_multiple_of(3));
            assert!(u32::try_from(u64::from(r.max_cpb) * 1000).is_ok());
            assert!(u32::try_from(u64::from(r.max_br) * 1000).is_ok());
        }
        // The decode-rate limit is implied by the display-rate limit with no hidden frames.
        for r in &AV1 {
            assert!(r.max_decode_rate >= r.max_display_rate);
            assert!(r.max_header_rate <= 300);
        }
    }

    /// Rate design section 6 level table, at `ts` 2400 (1/30 s = 80 ticks, 1/60 = 40, 1/120 = 20,
    /// 1/240 = 10); `s_max` is the frames in one second.
    #[test]
    fn section_6_table() {
        use Codec::{Av1, Hevc};
        use Limit::{DisplayRate as D, LumaSampleRate as R, PictureSize as P};
        let at = |g: i128| t(2400, Some(g), u32::try_from(2400 / g).unwrap_or(0));
        let rows = [
            // (w, h, gap, HEVC level, lower fails, AV1 level, lower fails)
            (640, 360, 80, 63, P, 1, P),
            (640, 360, 40, 90, R, 4, D),
            (1920, 1080, 80, 120, P, 8, P),
            (1920, 1080, 40, 123, R, 9, D),
            (1920, 1080, 20, 150, R, 12, D),
            (1920, 1080, 10, 153, R, 13, D),
            (2160, 1080, 80, 150, P, 8, P),
            (2160, 1080, 40, 150, P, 9, D),
            (2582, 1080, 40, 150, P, 12, P),
            (2560, 1440, 80, 150, P, 12, P),
            (2560, 1440, 40, 150, P, 12, P),
            (3840, 2160, 80, 150, P, 12, P),
            (3840, 2160, 40, 153, R, 13, D),
            (3840, 2160, 20, 156, R, 14, D),
        ];
        for (w, h, g, hevc, hf, av1, af) in rows {
            walk(Hevc, w, h, at(g), hevc, hf);
            walk(Av1, w, h, at(g), av1, af);
        }
        // 2582x1080 pads to 2584x1080 = 2,790,720 > 2,228,224 for HEVC.
        assert_eq!(check(Hevc, 123, 2582, 1080, &at(40), &L), Ok(Some(P)));
        // 3840x2160 at 120 fits no allowed level of either codec.
        for &l in levels(Hevc) {
            assert!(check(Hevc, l, 3840, 2160, &at(20), &L).is_ok_and(|r| r.is_some()));
        }
        for &l in levels(Av1) {
            assert!(check(Av1, l, 3840, 2160, &at(20), &L).is_ok_and(|r| r.is_some()));
        }
    }

    /// Rate design section 8, property 12 vectors.
    #[test]
    fn property_12() {
        use Codec::{Av1, Hevc};
        // E9 at 1080p: ts 6000, g_min 101, 7 frames: HEVC 4.1, AV1 4.1.
        let e9 = t(6000, Some(101), 7);
        walk(Hevc, 1920, 1080, e9, 123, Limit::LumaSampleRate);
        walk(Av1, 1920, 1080, e9, 9, Limit::DisplayRate);
        // The 640x360 copy at 1/30 s gaps is AV1 2.1.
        walk(Av1, 640, 360, t(600, Some(20), 30), 1, Limit::PictureSize);
        // Opt-in, ts 6000, p = 0, 49: AV1 4.0; 3.1 passes the display check
        // (1,382,400,000 <= 1,565,585,280) but not the interval
        // (234,837,792,000 < 239,630,400,000).
        walk(
            Av1,
            640,
            360,
            t(6000, Some(49), 2),
            8,
            Limit::PresentationInterval,
        );
        // Opt-in, ts 600, p = 0, 2: no AV1 level (at 5.2 641,728,512,000 < 656,916,480,000), and
        // HEVC 4.1 (300 * 2 = 600 is exactly fR).
        let v = t(600, Some(2), 2);
        assert_eq!(lowest(Av1, 640, 360, &v), None);
        assert_eq!(
            table_limit(Av1, 14, 640, 360, &v),
            Some(Limit::PresentationInterval)
        );
        for &l in levels(Av1) {
            assert!(check(Av1, l, 640, 360, &v, &L).is_ok_and(|r| r.is_some()));
        }
        walk(Hevc, 640, 360, v, 123, Limit::LumaSampleRate);
        // One tick less than fR fails HEVC at every level.
        let short = t(601, Some(2), 2);
        assert_eq!(lowest(Hevc, 640, 360, &short), None);
        assert_eq!(
            check(Hevc, 153, 640, 360, &short, &L),
            Ok(Some(Limit::FrameInterval))
        );
    }

    /// The `s_max` cap vector: opt-in, ts 600, 302 frames at pts 0..=301, 1920x1080:
    /// `s_max` 301, `g_min` 1, rejected at every level of both codecs.
    #[test]
    fn s_max_cap() {
        let v = t(600, Some(1), 301);
        for codec in [Codec::Hevc, Codec::Av1] {
            assert_eq!(lowest(codec, 1920, 1080, &v), None);
            for &l in levels(codec) {
                assert!(check(codec, l, 1920, 1080, &v, &L).is_ok_and(|r| r.is_some()));
            }
        }
        // The header rate alone: 301 frames in a second fail every AV1 row, 300 pass from 4.0,
        // and 150 is the bound below 4.0.
        let slow = |s| t(600, Some(600), s);
        for &l in levels(Codec::Av1) {
            assert_eq!(
                table_limit(Codec::Av1, l, 16, 16, &slow(301)),
                Some(Limit::HeaderRate)
            );
        }
        assert_eq!(check(Codec::Av1, 8, 640, 360, &slow(300), &L), Ok(None));
        assert_eq!(check(Codec::Av1, 5, 640, 360, &slow(150), &L), Ok(None));
        assert_eq!(
            check(Codec::Av1, 5, 640, 360, &slow(151), &L),
            Ok(Some(Limit::HeaderRate))
        );
    }

    #[test]
    fn next_lower_steps() {
        assert_eq!(below(Codec::Hevc, 123), Some(120));
        assert_eq!(below(Codec::Hevc, 120), Some(93));
        assert_eq!(below(Codec::Hevc, 90), Some(63));
        assert_eq!(below(Codec::Hevc, 30), None);
        assert_eq!(below(Codec::Av1, 8), Some(5));
        assert_eq!(below(Codec::Av1, 4), Some(1));
        assert_eq!(below(Codec::Av1, 12), Some(9));
        assert_eq!(below(Codec::Av1, 0), None);
    }

    #[test]
    fn undefined_and_ceiling() {
        let v = t(600, Some(600), 1);
        let undefined = Ok(Some(Limit::UndefinedLevel));
        let above = Ok(Some(Limit::AboveHighestAllowed));
        for l in [0, 1, 29, 31, 33, 61, 64, 91, 119, 122, 124, 151, 200, 254] {
            assert_eq!(check(Codec::Hevc, l, 640, 360, &v, &L), undefined, "{l}");
        }
        for l in [2, 3, 6, 7, 10, 11, 20, 24, 30, 32, 255] {
            assert_eq!(check(Codec::Av1, l, 640, 360, &v, &L), undefined, "{l}");
        }
        // HEVC 5.1 and AV1 4.1 are the highest allowed; every defined level above, and the
        // unconstrained levels (HEVC 8.5, AV1 31), are above the ceiling.
        assert_eq!(check(Codec::Hevc, 153, 640, 360, &v, &L), Ok(None));
        assert_eq!(check(Codec::Av1, 9, 640, 360, &v, &L), Ok(None));
        for l in [156, 180, 183, 186, 189, 210, 213, 216, 255] {
            assert_eq!(check(Codec::Hevc, l, 640, 360, &v, &L), above, "{l}");
        }
        for l in [12, 13, 14, 15, 16, 17, 18, 19, 31] {
            assert_eq!(check(Codec::Av1, l, 640, 360, &v, &L), above, "{l}");
        }
        assert_eq!(
            check(Codec::Hevc, 63, 640, 360, &t(0, None, 0), &L),
            Err(Error::Unsupported(Feature::Timing))
        );
    }

    #[test]
    fn size_bounds() {
        let one = t(600, None, 1);
        // HEVC level 1: Sqrt(8 * 36,864) = 543.06; 536 passes, 537 pads to 544 and fails.
        assert_eq!(check(Codec::Hevc, 30, 536, 8, &one, &L), Ok(None));
        assert_eq!(
            check(Codec::Hevc, 30, 537, 8, &one, &L),
            Ok(Some(Limit::Width))
        );
        assert_eq!(check(Codec::Hevc, 30, 8, 536, &one, &L), Ok(None));
        assert_eq!(
            check(Codec::Hevc, 30, 8, 537, &one, &L),
            Ok(Some(Limit::Height))
        );
        // HEVC picture size: 2.1 holds 245,760 samples; 640x384 = 245,760, 640x385 pads to 392.
        assert_eq!(check(Codec::Hevc, 63, 640, 384, &one, &L), Ok(None));
        assert_eq!(
            check(Codec::Hevc, 63, 640, 385, &one, &L),
            Ok(Some(Limit::PictureSize))
        );
        // AV1 2.0: MaxHSize 2048, MaxVSize 1152, MaxPicSize 147,456 = 384x384 (no padding).
        assert_eq!(check(Codec::Av1, 0, 2048, 16, &one, &L), Ok(None));
        assert_eq!(
            check(Codec::Av1, 0, 2049, 16, &one, &L),
            Ok(Some(Limit::Width))
        );
        assert_eq!(check(Codec::Av1, 0, 16, 1152, &one, &L), Ok(None));
        assert_eq!(
            check(Codec::Av1, 0, 16, 1153, &one, &L),
            Ok(Some(Limit::Height))
        );
        assert_eq!(check(Codec::Av1, 0, 384, 384, &one, &L), Ok(None));
        assert_eq!(
            check(Codec::Av1, 0, 384, 385, &one, &L),
            Ok(Some(Limit::PictureSize))
        );
        // With no gap, rates are not checked: 1080p at any gap-free level within the size.
        assert_eq!(check(Codec::Av1, 8, 1920, 1080, &one, &L), Ok(None));
        assert_eq!(check(Codec::Hevc, 120, 1920, 1080, &one, &L), Ok(None));
        // A zero or negative gap fails the rate checks; the largest sizes and gaps do not
        // overflow.
        let zero = t(600, Some(0), 2);
        assert_eq!(
            check(Codec::Hevc, 63, 16, 16, &zero, &L),
            Ok(Some(Limit::LumaSampleRate))
        );
        assert_eq!(
            check(Codec::Av1, 0, 16, 16, &t(600, Some(i128::MIN), 2), &L),
            Ok(Some(Limit::DisplayRate))
        );
        let huge = t(u32::MAX, Some(i128::MAX), 1);
        assert_eq!(check(Codec::Av1, 0, 16, 16, &huge, &L), Ok(None));
        assert_eq!(check(Codec::Hevc, 30, 16, 16, &huge, &L), Ok(None));
        assert_eq!(
            check(Codec::Hevc, 30, u32::MAX, u32::MAX, &huge, &L),
            Ok(Some(Limit::PictureSize))
        );
    }

    #[test]
    fn rate_bounds() {
        // HEVC 2.1 at 640x360: 230,400 * ts <= 7,372,800 * g, i.e. g >= ts / 32.
        assert_eq!(
            check(Codec::Hevc, 63, 640, 360, &t(3200, Some(100), 32), &L),
            Ok(None)
        );
        assert_eq!(
            check(Codec::Hevc, 63, 640, 360, &t(3201, Some(100), 32), &L),
            Ok(Some(Limit::LumaSampleRate))
        );
        // AV1 2.0 at 384x384 (147,456): display 4,423,680 = 30 pictures per second.
        assert_eq!(
            check(Codec::Av1, 0, 384, 384, &t(30, Some(1), 30), &L),
            Ok(None)
        );
        assert_eq!(
            check(Codec::Av1, 0, 384, 384, &t(31, Some(1), 30), &L),
            Ok(Some(Limit::DisplayRate))
        );
        // MinFrameTime at 2.0 is 1/120 s: g = 1 at ts 120 passes, at ts 121 fails.
        assert_eq!(
            check(Codec::Av1, 0, 16, 16, &t(120, Some(1), 120), &L),
            Ok(None)
        );
        assert_eq!(
            check(Codec::Av1, 0, 16, 16, &t(121, Some(1), 121), &L),
            Ok(Some(Limit::PresentationInterval))
        );
    }

    #[test]
    fn cpb_bucket() {
        let run = |aus: &[(u32, i64)], ts, rate, buf| cpb(aus.iter().copied(), ts, rate, buf, &L);
        // 1000 bit/s, 2000 bits: the first unit holds at most 250 bytes.
        assert_eq!(run(&[(250, 0)], 1, 1000, 2000), Ok(None));
        assert_eq!(run(&[(251, 0)], 1, 1000, 2000), Ok(Some(0)));
        // Units 0..=1 hold at most 1000 * 1 + 2000 bits = 375 bytes, and no unit more than the
        // buffer.
        assert_eq!(run(&[(250, 0), (125, 1)], 1, 1000, 2000), Ok(None));
        assert_eq!(run(&[(250, 0), (126, 1)], 1, 1000, 2000), Ok(Some(1)));
        assert_eq!(run(&[(0, 0), (250, 1)], 1, 1000, 2000), Ok(None));
        assert_eq!(run(&[(0, 0), (251, 1)], 1, 1000, 2000), Ok(Some(1)));
        // A long run at exactly the rate passes; one more byte at the end fails.
        let steady =
            |extra: u32| (0..1000i64).map(move |n| (if n == 999 { 125 + extra } else { 125 }, n));
        assert_eq!(cpb(steady(0), 1, 1000, 1000, &L), Ok(None));
        assert_eq!(cpb(steady(1), 1, 1000, 1000, &L), Ok(Some(999)));
        // After an idle second the buffer refills only to its size: 2000 bits, not 3000.
        assert_eq!(run(&[(0, 0), (250, 3)], 1, 1000, 2000), Ok(None));
        assert_eq!(run(&[(0, 0), (251, 3)], 1, 1000, 2000), Ok(Some(1)));
        // Ticks: ts 600, gap 20 (1/30 s) at 12,000,000 bit/s with HEVC 4's buffer (12,000,000
        // bits): unit 0 at most 1,500,000 bytes, then 50,000 bytes per gap at the rate.
        let (rate, buf) = (12_000_000, 12_000_000);
        assert_eq!(
            run(&[(1_500_000, 0), (50_000, 20)], 600, rate, buf),
            Ok(None)
        );
        assert_eq!(
            run(&[(1_500_000, 0), (50_001, 20)], 600, rate, buf),
            Ok(Some(1))
        );
        assert_eq!(run(&[], 600, rate, buf), Ok(None));
        // Level 1, where MaxBR (128) and MaxCPB (350) differ: the rate is 128,000 bit/s and the
        // buffer 350,000 bits. Unit 0 holds at most 43,750 bytes, and units at 0 and 2 s at most
        // 2 * 128,000 + 350,000 bits = 75,750 bytes. With the two swapped, unit 0 would fail.
        assert_eq!(HEVC[0].idc, 30);
        let (rate, buf) = HEVC[0].cpb_vcl();
        assert_eq!((rate, buf), (128_000, 350_000));
        assert_eq!(run(&[(43_750, 0)], 1, rate, buf), Ok(None));
        assert_eq!(run(&[(43_751, 0)], 1, rate, buf), Ok(Some(0)));
        assert_eq!(run(&[(43_750, 0), (32_000, 2)], 1, rate, buf), Ok(None));
        assert_eq!(run(&[(43_750, 0), (32_001, 2)], 1, rate, buf), Ok(Some(1)));
        assert_eq!(run(&[(43_750, 0)], 1, buf, rate), Ok(Some(0)));
        assert_eq!(
            run(&[(1, 0)], 0, rate, buf),
            Err(Error::Unsupported(Feature::Timing))
        );
        // Extreme inputs do not overflow.
        let (max, top) = (u32::MAX, (u32::MAX, i64::MAX));
        assert_eq!(run(&[(max, i64::MIN), top], max, max, max), Ok(Some(0)));
        assert_eq!(
            run(&[(0, i64::MIN), (1, i64::MAX)], max, max, max),
            Ok(None)
        );
    }

    #[test]
    fn au_size_bound() {
        let row = |idc| HEVC.iter().find(|r| r.idc == idc).copied();
        let l41 = row(123).expect("4.1");
        let run =
            |p, w, h, aus: &[(u32, i64)]| au_size(&l41, p, w, h, 600, aus.iter().copied(), &L);
        use HevcProfile::{Main, Main10};
        // Access unit 0 at 1080p, Main: 1.5 * 2,073,600 / 4 = 777,600 bytes.
        assert_eq!(run(Main, 1920, 1080, &[(777_600, 0)]), Ok(None));
        assert_eq!(run(Main, 1920, 1080, &[(777_601, 0)]), Ok(Some(0)));
        // Main 10: 1.875 * 2,073,600 / 4 = 972,000 bytes.
        assert_eq!(run(Main10, 1920, 1080, &[(972_000, 0)]), Ok(None));
        assert_eq!(run(Main10, 1920, 1080, &[(972_001, 0)]), Ok(Some(0)));
        // 640x360 is below MaxLumaSr / 300 = 445,644.8: 1.5 * 445,644.8 / 4 = 167,116.8 bytes.
        assert_eq!(run(Main, 640, 360, &[(167_116, 0)]), Ok(None));
        assert_eq!(run(Main, 640, 360, &[(167_117, 0)]), Ok(Some(0)));
        // Unit n > 0 at a 1/60 s gap: 1.5 * 133,693,440 / 60 / 4 = 835,584 bytes.
        assert_eq!(
            run(Main, 1920, 1080, &[(0, 0), (835_584, 10), (835_584, 20)]),
            Ok(None)
        );
        assert_eq!(
            run(Main, 1920, 1080, &[(0, 0), (835_584, 10), (835_585, 20)]),
            Ok(Some(2))
        );
        // A repeated removal time allows no bytes.
        assert_eq!(run(Main, 1920, 1080, &[(0, 0), (0, 0)]), Ok(None));
        assert_eq!(run(Main, 1920, 1080, &[(0, 0), (1, 0)]), Ok(Some(1)));
        assert_eq!(
            au_size(&l41, Main, 16, 16, 0, [(0, 0)], &L),
            Err(Error::Unsupported(Feature::Timing))
        );
        // Extreme inputs do not overflow.
        let top = row(216).expect("7.2");
        let big = [(u32::MAX, i64::MIN), (u32::MAX, i64::MAX)];
        assert_eq!(
            au_size(&top, Main10, u32::MAX, u32::MAX, u32::MAX, big, &L),
            Ok(None)
        );
    }

    #[test]
    fn dolby_vision_levels() {
        let levels: Vec<u8> = DV.iter().map(|r| r.level).collect();
        assert_eq!(levels, (1..=13).collect::<Vec<u8>>());
        assert!(DV.windows(2).all(|p| p[0].max_pps <= p[1].max_pps));
        let level = |w: u32, h: u32, t: Timing| dv(w, h, &t, &L).map(|r| r.map(|r| r.level));
        // 1080p30 is level 4 at its edge; a gap one tick short at 90 kHz is level 5.
        assert_eq!(level(1920, 1080, t(600, Some(20), 30)), Ok(Some(4)));
        assert_eq!(level(1920, 1080, t(90_000, Some(2_999), 31)), Ok(Some(5)));
        // 2160x1080 at 60 fps: 139,968,000 samples per second.
        assert_eq!(level(2160, 1080, t(600, Some(10), 60)), Ok(Some(6)));
        // One frame is 1 frame per second; above 3840 wide is level 11, past the bound.
        assert_eq!(level(32, 24, t(600, None, 1)), Ok(Some(1)));
        assert_eq!(level(4096, 2160, t(600, None, 1)), Ok(Some(11)));
        // No row fits: past level 13, or a gap of 0.
        assert_eq!(level(7681, 16, t(600, None, 1)), Ok(None));
        assert_eq!(level(16, 16, t(600, Some(0), 2)), Ok(None));
        let timing = Err(Error::Unsupported(Feature::Timing));
        assert_eq!(level(16, 16, t(0, None, 1)), timing);
        // The main-tier caps of the levels up to the bound.
        let caps: Vec<u32> = DV.iter().take(9).map(|r| r.main_kbps).collect();
        let want: [u32; 9] = [
            20_000, 20_000, 20_000, 20_000, 20_000, 25_000, 25_000, 40_000, 40_000,
        ];
        assert_eq!(caps, want);
        assert_eq!(DV.get(8).map(|r| r.level), Some(DV_HIGHEST));
    }
}
