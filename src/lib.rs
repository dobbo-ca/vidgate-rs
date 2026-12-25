//! A quality gate for video copies, in pure Rust. Its dependencies are isobmff-rs, the
//! container parser it checks against, av1-rs, hevc-rs and h264-rs, whose header readers give the
//! bitstream facts of the copy and of the source, and yuvscale-rs, the scaler of the reference
//! path, where hevc-rs or h264-rs also decodes the source (`docs/reference.md`).
//!
//! - [`Ssimulacra2`]: SSIMULACRA2 as computed by the `ssimulacra2` tool of libjxl v0.11.2, ported
//!   operation for operation (`docs/ssimulacra2.md`). One value holds the buffers for one frame
//!   size and scores any number of pairs of that size.
//! - [`rate::plan`]: the frame rate class, target rate and expected kept set of a copy
//!   (`docs/rate.md`); [`timing::end`]: the end of the source; [`timing::check`]: the frame
//!   count, presentation times, edit list and A/V offset of a copy against its source
//!   (`docs/timing.md`); [`scale::size`] and
//!   [`scale::siting`]: the copy's size and chroma siting.
//! - [`level::check`]: a declared HEVC or AV1 level against the copy's size and timing;
//!   [`level::cpb`] and [`level::au_size`]: the HEVC CPB and access-unit size checks
//!   (`docs/level.md`).
//! - [`sha256::hash`]: streaming SHA-256 (FIPS 180-4) of a reader, ported from Go `crypto/sha256`
//!   with its x86_64 SHA-NI and aarch64 SHA2 kernels; [`sha256::kernel`] names the kernel in use.
//! - [`census::census`]: each track's sample count and sample bytes, read by the crate's own box
//!   reader and by the isobmff-rs sample walk, which must agree; [`entry::source`] and
//!   [`entry::check`]: the source video sample entry walked by the crate's own reader, against
//!   the allow-list and isobmff-rs `children()` (`docs/census.md`).
//! - [`tracks::check`]: the tracks, non-video samples, headers, rotation, video sample entry,
//!   aperture, metadata boxes, segment index and Dolby Vision signals of a copy against its
//!   source (`docs/tracks.md`).
//! - [`av1::check`]: the `av1C` and sequence header, colour, frame size, frame structure, sample
//!   flags, declared level, AV1 Annex A limits, byte-rate cap, `btrt` and metadata OBUs of a copy
//!   against its source (`docs/av1.md`).
//! - [`dolby::t35`]: the T.35 bytes the crate expects around a Dolby Vision RPU in an AV1
//!   metadata OBU (`docs/av1.md`, Metadata), built by the crate's own code.
//! - [`check_av1`]: every check above of one AV1 copy against its source, the `ftyp` brands,
//!   the copy's RFC 6381 codecs strings, the sizes and SHA-256 of both files, and the reference
//!   checks (`docs/reference.md`), as one [`Record`] with a pass rule and a JSON form
//!   (`docs/record.md`).
#![deny(
    unsafe_code,
    unsafe_op_in_unsafe_fn,
    clippy::undocumented_unsafe_blocks
)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented
    )
)]

pub mod av1;
mod avc;
mod boxes;
pub mod census;
mod chan;
mod colour;
pub mod dolby;
mod dovi_carry;
pub mod entry;
mod hash;
pub mod level;
mod md5;
mod mp4a;
mod other;
pub mod rate;
pub mod record;
mod reference;
pub mod scale;
mod score;
mod sei;
pub mod sha256;
pub mod ssimulacra2;
pub mod timing;
pub mod tracks;

pub use record::{Record, check_av1};
pub use ssimulacra2::{Image, Ssimulacra2};

/// Resource limits of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Bytes of working memory the call may allocate; past it the call is
    /// [`Error::LimitExceeded`], never a passed check. The reference path splits it in fixed
    /// parts: a 10-bit source within Level 5.1 needs 794 MiB with a short-side cap of 1080 (for a
    /// copy of at most 2696x1080, about 2.5:1), and 1483 MiB without a cap (`docs/reference.md`,
    /// Memory). The process needs more than that.
    pub max_alloc: usize,
    /// The most threads a call may use, the calling thread included; 0 is read as 1. The
    /// reference path (`docs/reference.md`) gives it to hevc-rs, to yuvscale-rs, to av1-rs's
    /// decoder, to its own conversion to RGB and to SSIMULACRA2 (the last three use at most 8),
    /// which run one after another; every other check runs on the calling thread.
    /// [`Limits::new`] sets 1.
    pub max_threads: usize,
}

impl Limits {
    /// `max_alloc` bytes on the calling thread only (`max_threads` 1).
    pub const fn new(max_alloc: usize) -> Limits {
        Limits {
            max_alloc,
            max_threads: 1,
        }
    }
}

/// The copy's parameters, the same values the encoder was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Params {
    /// The largest short side of the copy (`16..=1080`); `None` keeps the source size (the
    /// full-resolution opt-in).
    pub short_side_cap: Option<u32>,
    /// The full-frame-rate opt-in: every frame kept instead of at most 30 per second.
    pub full_frame_rate: bool,
    /// The AV1 quality the encoder started from (`0..=100`).
    pub q: u8,
    /// The gate retry number (`0..=2`).
    pub r: u32,
}

impl Default for Params {
    /// Short side at most 1080, at most 30 frames per second, quality 75, first try.
    fn default() -> Self {
        Params {
            short_side_cap: Some(1080),
            full_frame_rate: false,
            q: 75,
            r: 0,
        }
    }
}

impl Params {
    /// [`Error::InvalidParams`] for `q` above 100 or `r` above 2. The cap is checked where it is
    /// used ([`scale::size`]).
    pub(crate) fn check(&self) -> Result<(), Error> {
        if self.q > 100 || self.r > 2 {
            return Err(Error::InvalidParams);
        }
        Ok(())
    }
}

/// The error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A width or height below 8, the smallest size SSIMULACRA2 accepts.
    TooSmall,
    /// An image whose sample count is not `3 * width * height`.
    SizeMismatch,
    /// The buffers would pass [`Limits::max_alloc`], or the allocator refused.
    LimitExceeded,
    /// The cancel flag was set.
    Cancelled,
    /// The source uses a feature the copy does not support.
    Unsupported(Feature),
    /// The crate's own box reader cannot read the file: a box smaller than its header or past
    /// its parent, a table whose entries do not fit its box, a fragment without a track header,
    /// or a sample run with no size to use; for [`av1::check`], an `hvcC` whose parameter sets
    /// hevc-rs finds invalid, a source sample whose NAL unit lengths or headers do not parse, an
    /// SEI NAL unit (in a sample or in the `hvcC`) that is not whole `sei_message()`s followed by
    /// exactly the 0x80 trailing byte, an MDCV SEI message other than 24 bytes or a CLL one other
    /// than 4; for the reference path (`docs/reference.md`), a decoded picture hash payload other
    /// than `1 + 3 * n` bytes, two hashes of one picture and type that differ, a hash outside a
    /// picture, or a source sample that hevc-rs finds invalid. For an `avc1` source: an `avcC`
    /// record or a sample that h264-rs finds invalid, a `frame_num` gap and a picture its slices
    /// do not cover among it.
    Malformed,
    /// isobmff-rs cannot parse the file; the text is its error class (`truncated`, `malformed`,
    /// `no-moov`, ...).
    Container(&'static str),
    /// The reader failed.
    Io(std::io::ErrorKind),
    /// A [`Params`] value no copy is made with: `q` above 100 or `r` above 2.
    InvalidParams,
    /// An invariant of the crate's own code did not hold: a defect, which no input is known to
    /// reach. The check fails instead of going on with a wrong value.
    Internal,
}

/// The feature behind an [`Error::Unsupported`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    /// Timescale 0, a presentation time outside `i64`, a reorder deeper than 16 frames, an end
    /// of the source before the last presentation time (or at or before 0 with no edit list), or
    /// an empty edit (`E > 0`) before a video, audio, timed metadata or time code edit that
    /// starts past media time 0, or before a video with a shift `S` above 0 (for an `av01` copy
    /// the source's `max(0, -p0)`), or with a movie timescale of 0; an `mdhd` timescale of 0 on a
    /// track that is not video; for
    /// [`tracks::check`], an empty edit on any track that is not video in a movie of timescale 0;
    /// for the reference path, a source sample that gives other than one decoded picture, or
    /// decoded pictures that come out in an order other than presentation order (equal
    /// presentation times included).
    Timing,
    /// No video track, or no video samples.
    VideoTrackCount,
    /// A short side outside 16..=2160, or a short-side cap outside 16..=1080; for `av1::check`,
    /// also the hevc-rs size limits of the `hvcC` probe (h264-rs's limits on an `avcC` are
    /// `LimitExceeded`), or an SPS in the `hvcC`, the `avcC` or a sample with another cropped
    /// size; for the reference path, a decoded picture of another cropped size or a conformance
    /// window that leaves no sample.
    Size,
    /// Colour metadata outside the allow-list: a chroma sample location type above 5; for
    /// [`av1::check`], also no VUI, VUI code points outside the allow-list, or a `colr` that
    /// differs from the VUI, or an SPS in the `hvcC`, the `avcC` or a sample with another VUI
    /// colour, or an MDCV (CLL) SEI message whose payload differs from the source entry's `mdcv`
    /// (`clli`).
    Colour,
    /// An edit list shape other than one edit, or one empty edit and one edit, or an edit of a
    /// track that is not video that ends at least one movie tick after its media.
    EditList,
    /// An edit whose media rate is not 1.
    EditListRate,
    /// A video track with other than one sample entry, an entry the sample-entry walk fails, or
    /// a `clap` with a denominator of 0; for [`av1::check`], also `hvcC` profile, tier and level
    /// bytes that differ from the SPS, or an entry size other than the SPS's cropped size, or,
    /// for an `avc1` entry, a VUI sample aspect ratio other than 1:1 that its `pasp` does not
    /// keep; a `meta` or `tmcd` track with other than one sample entry.
    SampleEntryBox,
    /// A `tapt` on a track that is not video, a second `tapt`, or one with children other than
    /// one each of `clef`, `prof` and `enof` of 20 bytes.
    ApertureBox,
    /// A track that is not video with a sample table the copy does not carry (`sdtp`, `padb`,
    /// `stdp`, `subs`, `stps`, `stsh`, `saiz`, `saio`) or a sample group box in a fragment, or a
    /// `minf` `hdlr` that is not a QuickTime data handler (`dhlr`).
    SampleTable,
    /// A Dolby Vision sample entry, configuration box, HEVC RPU NAL unit or AV1 metadata OBU,
    /// except in a Dolby Vision 8.4 source, whose configuration, base layer and per-sample RPU
    /// must pass the rules of `docs/tracks.md` (source check 6) instead; for [`av1::check`], an
    /// ITU-T T.35 SEI message with the Dolby Vision prefix.
    DolbyVision,
    /// A video sample entry other than HEVC, AVC or AV1, or an HEVC entry without a readable
    /// `hvcC`; for [`av1::check`], any source entry other than `hvc1` or `hev1` with an `hvcC` and
    /// `avc1` with an `avcC`, or an HEVC extension hevc-rs does not read; for the reference path,
    /// an H.264 feature h264-rs does not decode or a stream whose first picture is not an IDR
    /// picture; for both, an H.264 SPS with `frame_mbs_only_flag` 0 (interlace).
    Codec,
    /// A source `mp4a` entry of version 1 or 2 that cannot be written as an entry of version 0
    /// (`docs/plans/2026-12-14-quicktime-mp4a.md`), or with a `chan` box whose channel order
    /// differs from the default order of the `esds` channel configuration, or that cannot be
    /// compared with it (`docs/tracks.md`, source check 10).
    AudioCodec,
    /// An HEVC source that is not 4:2:0 at 8 or 10 bits with equal luma and chroma depths, uses a
    /// range extension tool, or is not Main, Main 10, Main Intra or Main 10 Intra; for
    /// [`av1::check`], also an SPS in the `hvcC` or a sample with another depth. An H.264 source
    /// that is not Baseline, Main or High, 4:2:0, 8 bits.
    ChromaOrDepth,
    /// An SEI message the copy does not carry (`docs/av1.md`, Metadata): a `payloadType` other
    /// than 0, 1, 3, 5, 6, 129, 130, 132, 136, 137, 144, 147 and 148, an ITU-T T.35 message
    /// other than Dolby Vision's, or a mastering display value AV1 cannot hold; for the reference
    /// path, a decoded picture hash with a reserved `hash_type`, or one past the 1 MiB of SEI a
    /// picture may hold. For an `avc1` source, also a malformed SEI message and, for the reference
    /// path, a picture timing time code.
    Sei,
    /// A track whose handler is not `vide`, `pict`, `soun`, `meta` or `tmcd`, a `meta` track whose
    /// entry is not `mebx`, or a `tmcd` track whose entry is not `tmcd` (`docs/tracks.md`, source
    /// check 11).
    TrackType,
    /// A `meta` or `tmcd` track with a box the copy does not carry or without exactly one media
    /// header, more than one `tref` in a `trak`, or a `tref` that names a track the source does
    /// not have (`docs/tracks.md`, source check 11).
    Container,
}

/// One gate check. `summary` holds two numbers whose meaning each check documents
/// ([`timing::Timing`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Check {
    /// The check ran.
    pub ran: bool,
    /// The check ran and passed.
    pub pass: bool,
    /// Two numbers that say what the check found.
    pub summary: [i64; 2],
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}
