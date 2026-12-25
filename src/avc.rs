//! The H.264 (`avc1`) side of the source (`docs/av1.md`, H.264 sources): h264-rs's limits, its
//! errors, its facts and pictures in hevc-rs's form, which the source checks and the reference
//! path take, and the sample aspect ratio rule. The errors and the refusals are vidcopy-rs's.

use crate::{Error, Feature};

/// The `pasp` of an `avc1` entry, `(hSpacing, vSpacing)`.
pub(crate) type Pasp = Option<(u32, u32)>;

/// h264-rs's default limits with `max_alloc` bytes. It counts pictures over the decoder's life
/// (hevc-rs per push), so its default cap would refuse a long video.
pub(crate) fn limits(max_alloc: usize) -> ::h264::Limits {
    ::h264::Limits {
        max_alloc,
        max_pictures: usize::MAX,
        ..::h264::Limits::default()
    }
}

/// An h264-rs error as a crate error.
pub(crate) fn err(e: ::h264::Error) -> Error {
    use ::h264::Error as E;
    match e {
        // High 10, 4:2:2 and 4:4:4 are profiles of their own, refused by profile.
        E::Unsupported("profile_idc" | "chroma_format_idc" | "bit depth") => {
            Error::Unsupported(Feature::ChromaOrDepth)
        }
        // A time code in a picture timing SEI message, which the copy does not carry, and an SEI
        // fault, after which the copy would lose the messages.
        E::Unsupported("pic_timing clock timestamp") | E::MalformedSei => {
            Error::Unsupported(Feature::Sei)
        }
        E::Unsupported(_) => Error::Unsupported(Feature::Codec),
        E::WidthLimit
        | E::HeightLimit
        | E::PixelLimit
        | E::PictureLimit
        | E::AllocLimit
        | E::OutOfMemory => Error::LimitExceeded,
        E::Cancelled => Error::Cancelled,
        // Invalid data (a `frame_num` gap and a picture its slices do not cover among it), no
        // picture, and any variant added later (`h264::Error` is non-exhaustive).
        _ => Error::Malformed,
    }
}

/// H.264 stream facts in hevc-rs's form. h264-rs's pictures are already cropped, so the coded
/// size is the cropped one and there is no conformance window. The profile, tier and level fields
/// are H.265's and are not read for H.264.
pub(crate) fn info(i: ::h264::Info) -> ::hevc::Info {
    ::hevc::Info {
        width: i.width,
        height: i.height,
        coded_width: i.width,
        coded_height: i.height,
        conformance_window: [0; 4],
        // h264-rs takes 4:2:0 only.
        chroma_format: ::hevc::ChromaFormat::Yuv420,
        bit_depth_luma: i.bit_depth,
        bit_depth_chroma: i.bit_depth,
        profile_space: 0,
        tier_flag: false,
        profile_idc: 0,
        profile_compatibility_flags: 0,
        profile_constraint_flags: 0,
        level_idc: 0,
        vui: i.vui.map(|v| ::hevc::Vui {
            aspect_ratio_idc: v.aspect_ratio_idc,
            aspect_ratio: v.aspect_ratio,
            video_format: 5,
            video_full_range: v.video_full_range,
            colour_primaries: v.colour_primaries,
            transfer_characteristics: v.transfer_characteristics,
            matrix_coeffs: v.matrix_coeffs,
            chroma_sample_loc_type_top: v.chroma_sample_loc_type_top,
            chroma_sample_loc_type_bottom: v.chroma_sample_loc_type_top,
            default_display_window: None,
        }),
    }
}

/// An H.264 picture in hevc-rs's form, its planes moved. The reference path does not read the
/// SEI messages: the crate's own scan does.
pub(crate) fn picture(p: ::h264::Picture) -> ::hevc::Picture {
    ::hevc::Picture {
        info: info(p.info),
        planes: p
            .planes
            .into_iter()
            .map(|p| ::hevc::Plane {
                width: p.width,
                height: p.height,
                samples: ::hevc::Samples::U8(p.data),
            })
            .collect(),
        poc: p.poc,
        hash_ok: None,
        sei: Vec::new(),
    }
}

/// The `pasp` payload `p`; `None` for one under 8 bytes.
pub(crate) fn pasp(p: &[u8]) -> Pasp {
    let (h, rest) = p.split_first_chunk::<4>()?;
    let v = rest.first_chunk::<4>()?;
    Some((u32::from_be_bytes(*h), u32::from_be_bytes(*v)))
}

/// The sample aspect ratio of the VUI (H.264 Table E-1); `None` when unspecified.
fn vui_sar(v: &::hevc::Vui) -> Option<(u32, u32)> {
    // aspect_ratio_idc 1 to 16; 17 to 254 are reserved and count as unspecified.
    const TABLE: [(u32, u32); 16] = [
        (1, 1),
        (12, 11),
        (10, 11),
        (16, 11),
        (40, 33),
        (24, 11),
        (20, 11),
        (32, 11),
        (80, 33),
        (18, 11),
        (15, 11),
        (64, 33),
        (160, 99),
        (4, 3),
        (3, 2),
        (2, 1),
    ];
    let (w, h) = match v.aspect_ratio_idc {
        255 => v.aspect_ratio.map(|(w, h)| (u32::from(w), u32::from(h)))?,
        n => *TABLE.get(usize::from(n).checked_sub(1)?)?,
    };
    (w > 0 && h > 0).then_some((w, h))
}

/// Whether a copy keeps the VUI's sample aspect ratio. The copy's only source of it is the
/// entry's `pasp`, so a ratio other than 1:1 needs a `pasp` of the same ratio.
pub(crate) fn sar_kept(v: &::hevc::Vui, pasp: Pasp) -> bool {
    let Some((w, h)) = vui_sar(v) else {
        return true;
    };
    w == h
        || pasp.is_some_and(|(x, y)| {
            x > 0 && y > 0 && u64::from(x) * u64::from(h) == u64::from(y) * u64::from(w)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes() {
        use ::h264::Error as E;
        let code = |f| Error::Unsupported(f);
        let chroma = code(Feature::ChromaOrDepth);
        let cases = [
            (E::Unsupported("profile_idc"), chroma),
            (E::Unsupported("chroma_format_idc"), chroma),
            (E::Unsupported("bit depth"), chroma),
            (E::Unsupported("interlace"), code(Feature::Codec)),
            (
                E::Unsupported("first picture is not IDR"),
                code(Feature::Codec),
            ),
            (
                E::Unsupported("pic_timing clock timestamp"),
                code(Feature::Sei),
            ),
            (E::MalformedSei, code(Feature::Sei)),
            (E::InvalidData("frame_num gap"), Error::Malformed),
            (E::NoPicture, Error::Malformed),
            (E::PictureLimit, Error::LimitExceeded),
            (E::AllocLimit, Error::LimitExceeded),
            (E::Cancelled, Error::Cancelled),
        ];
        for (from, to) in cases {
            assert_eq!(err(from.clone()), to, "{from:?}");
        }
    }

    #[test]
    fn sample_aspect_ratio() {
        let vui = |aspect_ratio_idc, aspect_ratio| ::hevc::Vui {
            aspect_ratio_idc,
            aspect_ratio,
            video_format: 5,
            video_full_range: false,
            colour_primaries: 1,
            transfer_characteristics: 1,
            matrix_coeffs: 1,
            chroma_sample_loc_type_top: 0,
            chroma_sample_loc_type_bottom: 0,
            default_display_window: None,
        };
        // Unspecified, reserved and 1:1 need no `pasp`.
        for v in [vui(0, None), vui(17, None), vui(1, None)] {
            assert!(sar_kept(&v, None), "{v:?}");
        }
        // 4:3 (idc 14) and Extended_SAR 8:6 need a `pasp` of that ratio.
        for v in [vui(14, None), vui(255, Some((8, 6)))] {
            assert!(sar_kept(&v, Some((4, 3))), "{v:?}");
            for bad in [None, Some((1, 1)), Some((3, 4)), Some((0, 0))] {
                assert!(!sar_kept(&v, bad), "{v:?} {bad:?}");
            }
        }
        assert_eq!(pasp(&[0, 0, 0, 4, 0, 0, 0, 3]), Some((4, 3)));
        assert_eq!(pasp(&[0; 7]), None);
    }
}
