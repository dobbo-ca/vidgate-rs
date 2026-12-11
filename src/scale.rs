//! The copy's coded size and chroma siting (`docs/rate.md`, Scaling).

use crate::{Error, Feature};

/// The copy's `(width, height)` for a `width` x `height` source under the short-side `cap`
/// (`None`: the full-resolution opt-in, no scaling). The short side becomes `min(short, cap)`
/// rounded down to even; the long side becomes `long * S / short` rounded to the nearest even
/// number, an exact tie going down, so no side grows.
///
/// Errors: `Unsupported(Size)` for a short side outside 16..=2160 or a cap outside 16..=1080.
pub fn size(width: u32, height: u32, cap: Option<u32>) -> Result<(u32, u32), Error> {
    let err = Error::Unsupported(Feature::Size);
    let (short, long) = (width.min(height), width.max(height));
    if !(16..=2160).contains(&short) {
        return Err(err);
    }
    let Some(cap) = cap else {
        return Ok((width, height));
    };
    if !(16..=1080).contains(&cap) {
        return Err(err);
    }
    let s = short.min(cap) & !1;
    // y = long * s / (2 * short); 2 * round_half_down(y) = 2 * ((2a + b - 1) / 2b) with
    // a = long * s, b = 2 * short (2a >= b here).
    let (a, b) = (u64::from(long) * u64::from(s), 2 * u64::from(short));
    let l = u32::try_from(2 * ((2 * a + b - 1) / (2 * b))).map_err(|_| err)?;
    Ok(if width <= height { (s, l) } else { (l, s) })
}

/// The copy's chroma sample location type for the source's (H.265 or H.264 VUI
/// `chroma_sample_loc_type`; an absent `chroma_loc_info_present_flag` is 0, so `None` is only an
/// unspecified siting). Types 0 and 2 are kept, 1, 3, 4 and 5 are resampled to 0, and `None`
/// stays `None`. The scaler resamples exactly when the result differs from the input.
///
/// Errors: `Unsupported(Colour)` for a type above 5.
pub fn siting(loc: Option<u8>) -> Result<Option<u8>, Error> {
    match loc {
        None => Ok(None),
        Some(0 | 1 | 3 | 4 | 5) => Ok(Some(0)),
        Some(2) => Ok(Some(2)),
        Some(_) => Err(Error::Unsupported(Feature::Colour)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_rule() {
        // The check vector: 1280x720 with cap 360 gives 640x360.
        assert_eq!(size(1280, 720, Some(360)), Ok((640, 360)));
        assert_eq!(size(720, 1280, Some(360)), Ok((360, 640)));
        assert_eq!(size(3840, 2160, Some(1080)), Ok((1920, 1080)));
        // An odd short side below the cap loses one pixel; an exact tie rounds down.
        assert_eq!(size(1280, 721, Some(1080)), Ok((1278, 720)));
        assert_eq!(size(1281, 720, Some(1080)), Ok((1280, 720)));
        assert_eq!(size(640, 360, Some(1080)), Ok((640, 360)));
        assert_eq!(size(2338, 1080, Some(1080)), Ok((2338, 1080)));
        assert_eq!(size(1000, 1000, Some(360)), Ok((360, 360)));
        // The full-resolution opt-in keeps the source size.
        assert_eq!(size(3841, 2159, None), Ok((3841, 2159)));
        assert_eq!(size(641, 361, None), Ok((641, 361)));
        let err = Err(Error::Unsupported(Feature::Size));
        assert_eq!(size(15, 100, Some(1080)), err);
        assert_eq!(size(4096, 2162, None), err);
        assert_eq!(size(1280, 720, Some(15)), err);
        assert_eq!(size(1280, 720, Some(1081)), err);
    }

    #[test]
    fn siting_rule() {
        let want = [Some(0), Some(0), Some(2), Some(0), Some(0), Some(0)];
        for (loc, want) in (0..=5u8).zip(want) {
            assert_eq!(siting(Some(loc)), Ok(want));
        }
        assert_eq!(siting(None), Ok(None));
        let err = Err(Error::Unsupported(Feature::Colour));
        assert_eq!(siting(Some(6)), err);
        assert_eq!(siting(Some(255)), err);
    }
}
