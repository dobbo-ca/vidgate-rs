//! The source `mp4a` `chan` rule (`docs/plans/2026-12-12-chan.md`): a `chan` box whose channel
//! order differs from the default order of the `esds` `channelConfiguration` is refused,
//! because a QuickTime reader uses it and the copy (an ISO file) does not carry it.

use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::Movie;

use crate::av1::read_into;
use crate::boxes;
use crate::timing::is_audio;
use crate::{Error, Feature};

const AUDIO: Error = Error::Unsupported(Feature::AudioCodec);

/// Applies the rule to every `mp4a` entry of every audio track of `src`. An entry larger than
/// `budget` is [`Error::LimitExceeded`].
pub(crate) fn check<R: Read + Seek>(
    r: &mut R,
    src: &Movie,
    budget: usize,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    let mut buf = Vec::new();
    for t in src.tracks.iter().filter(|t| is_audio(t)) {
        for e in t.entries.iter().filter(|e| e.kind.0 == *b"mp4a") {
            boxes::check(cancel)?;
            read_into(r, e.range, &mut buf, budget)?;
            entry(&buf)?;
        }
    }
    Ok(())
}

/// The rule for the whole `mp4a` box `b`.
fn entry(b: &[u8]) -> Result<(), Error> {
    let head = if u32_at(b, 0) == Some(1) { 16 } else { 8 };
    let body = b.get(head..).unwrap_or_default();
    // The fixed bytes of the entry body by version (0, 1, 2).
    let start = match u16_at(body, 8) {
        Some(0) => 28,
        Some(1) => 44,
        Some(2) => 64,
        _ => return Ok(()),
    };
    let children = body.get(start..).unwrap_or_default();
    let mut chans = kids(children).filter(|(k, _)| *k == *b"chan");
    let chan = match (chans.next(), chans.next()) {
        (None, _) => return Ok(()),
        (Some((_, c)), None) => c,
        _ => return Err(AUDIO),
    };
    let n = u32_at(chan, 20)
        .and_then(|n| usize::try_from(n).ok())
        .and_then(|n| n.checked_mul(20))
        .and_then(|n| n.checked_add(24));
    if chan.get(8) != Some(&0) || n != Some(chan.len()) {
        return Err(Error::Malformed);
    }
    // The `esds` children of the entry and of a `wave` child.
    let (mut esds, mut count) = (None, 0usize);
    for (kind, whole) in kids(children) {
        let inner = if kind == *b"wave" {
            whole.get(8..).unwrap_or_default()
        } else {
            &[]
        };
        for (k, w) in std::iter::once((kind, whole)).chain(kids(inner)) {
            if k == *b"esds" {
                esds = Some(w);
                count = count.saturating_add(1);
            }
        }
    }
    let order = esds
        .filter(|_| count == 1)
        .and_then(asc)
        .and_then(channel_config)
        .and_then(config_order)
        .ok_or(AUDIO)?;
    if agrees(chan, order) {
        Ok(())
    } else {
        Err(AUDIO)
    }
}

/// Whether the labels of the `chan` box `b` (its size is checked) are `order`.
fn agrees(b: &[u8], order: &[u32]) -> bool {
    let (Some(tag), Some(bitmap)) = (u32_at(b, 12), u32_at(b, 16)) else {
        return false;
    };
    match tag {
        // A mono label 42 is the C of configuration 1.
        0 => {
            let mono = order.len() == 1;
            let descriptions = b.get(24..).unwrap_or_default().as_chunks::<20>().0;
            descriptions
                .iter()
                .map(|d| u32_at(d, 0).map(|l| if mono && l == 42 { 3 } else { l }))
                .eq(order.iter().copied().map(Some))
        }
        0x0001_0000 => {
            let labels = (0..18u32)
                .filter(|&k| (bitmap >> k) & 1 == 1)
                .map(|k| k.saturating_add(1));
            bitmap >> 18 == 0 && labels.eq(order.iter().copied())
        }
        _ => tag_order(tag) == Some(order),
    }
}

/// The labels of the layout tags that can agree with an AAC order.
fn tag_order(tag: u32) -> Option<&'static [u32]> {
    match tag {
        0x0064_0001 => Some(&[3]),
        0x0065_0002 => Some(&[1, 2]),
        0x0072_0003 => Some(&[3, 1, 2]),
        0x0074_0004 => Some(&[3, 1, 2, 9]),
        0x0078_0005 => Some(&[3, 1, 2, 5, 6]),
        0x007C_0006 => Some(&[3, 1, 2, 5, 6, 4]),
        0x008E_0007 => Some(&[3, 1, 2, 5, 6, 9, 4]),
        0x007F_0008 => Some(&[3, 7, 8, 1, 2, 5, 6, 4]),
        _ => None,
    }
}

/// The default order of an AAC `channelConfiguration` (ISO/IEC 14496-3 Table 1.19) as CoreAudio
/// labels; none for 0 (a `program_config_element`) and 8 or above.
fn config_order(config: u32) -> Option<&'static [u32]> {
    match config {
        1 => Some(&[3]),
        2 => Some(&[1, 2]),
        3 => Some(&[3, 1, 2]),
        4 => Some(&[3, 1, 2, 9]),
        5 => Some(&[3, 1, 2, 5, 6]),
        6 => Some(&[3, 1, 2, 5, 6, 4]),
        7 => Some(&[3, 7, 8, 1, 2, 5, 6, 4]),
        _ => None,
    }
}

/// The `AudioSpecificConfig` in the `esds` box `b`, when its `DecoderConfigDescriptor` is of
/// MPEG-4 audio (ISO/IEC 14496-1 7.2.6.5, 7.2.6.6).
pub(crate) fn asc(b: &[u8]) -> Option<&[u8]> {
    let es = descriptor(b.get(12..)?, 3)?;
    let flags = *es.get(2)?;
    let mut rest = es.get(3..)?;
    if flags & 0x80 != 0 {
        rest = rest.get(2..)?;
    }
    if flags & 0x40 != 0 {
        let (&n, url) = rest.split_first()?;
        rest = url.get(usize::from(n)..)?;
    }
    if flags & 0x20 != 0 {
        rest = rest.get(2..)?;
    }
    let config = descriptor(rest, 4)?;
    if config.first() != Some(&0x40) {
        return None;
    }
    descriptor(config.get(13..)?, 5)
}

/// The `channelConfiguration` of the `AudioSpecificConfig` `asc` (ISO/IEC 14496-3 1.6.2.1): after
/// the `audioObjectType` and the `samplingFrequencyIndex` with their escapes.
fn channel_config(asc: &[u8]) -> Option<u32> {
    let mut at = 0usize;
    if bits(asc, &mut at, 5)? == 31 {
        bits(asc, &mut at, 6)?;
    }
    if bits(asc, &mut at, 4)? == 15 {
        bits(asc, &mut at, 24)?;
    }
    bits(asc, &mut at, 4)
}

/// The next `n` bits of `b` from bit `at`, most significant first.
pub(crate) fn bits(b: &[u8], at: &mut usize, n: usize) -> Option<u32> {
    let mut v = 0u32;
    for _ in 0..n {
        let byte = *b.get(*at / 8)?;
        let shift = 7usize.saturating_sub(*at % 8);
        v = (v << 1) | u32::from((byte >> shift) & 1);
        *at = at.saturating_add(1);
    }
    Some(v)
}

/// The payload of the descriptor of tag `tag` at the start of `b`: a size of 1 to 4 bytes, 7 bits
/// each.
fn descriptor(b: &[u8], tag: u8) -> Option<&[u8]> {
    let (&t, mut rest) = b.split_first()?;
    if t != tag {
        return None;
    }
    let mut size = 0usize;
    for _ in 0..4 {
        let (&x, next) = rest.split_first()?;
        rest = next;
        size = (size << 7) | usize::from(x & 0x7F);
        if x & 0x80 == 0 {
            return rest.get(..size);
        }
    }
    None
}

/// The boxes of `b` with a 32-bit size, as `(type, whole box)`, up to the first bytes that are
/// not one.
pub(crate) fn kids(b: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::successors(split(b), |&(_, _, rest)| split(rest)).map(|(k, whole, _)| (k, whole))
}

/// The first box of `b` with a 32-bit size: its type, the whole box and the bytes after it.
pub(crate) fn split(b: &[u8]) -> Option<([u8; 4], &[u8], &[u8])> {
    let size = usize::try_from(u32_at(b, 0)?).ok().filter(|&s| s >= 8)?;
    let (whole, rest) = b.split_at_checked(size)?;
    Some((*whole.get(4..)?.first_chunk::<4>()?, whole, rest))
}

pub(crate) fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    b.get(at..)?
        .first_chunk::<2>()
        .map(|x| u16::from_be_bytes(*x))
}

pub(crate) fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..)?
        .first_chunk::<4>()
        .map(|x| u32::from_be_bytes(*x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::{bx, chan, esds_asc, mp4a_with};
    use std::slice::from_ref;

    /// The `AudioSpecificConfig` of AAC-LC at 44100 with channel configuration `config`.
    fn lc(config: u8) -> [u8; 2] {
        [0x12, config << 3]
    }

    /// The rule for a version 0 entry with the `esds` of configuration `config` and `chan`.
    fn v0(config: u8, chan: &[u8]) -> Result<(), Error> {
        entry(&mp4a_with(0, &[esds_asc(&lc(config)), chan.to_vec()]))
    }

    #[test]
    fn order_of_the_configuration() {
        // The ffmpeg 5.1 MOV: configuration 6 and the bitmap 0x3F, labels 1 to 6.
        assert_eq!(v0(6, &chan(0x0001_0000, 0x3F, &[])), Err(AUDIO));
        assert_eq!(v0(6, &chan(0x007C_0006, 0, &[])), Ok(()));
        assert_eq!(v0(2, &chan(0x0065_0002, 0, &[])), Ok(()));
        assert_eq!(v0(2, &chan(0x0001_0000, 3, &[])), Ok(()));
        assert_eq!(v0(2, &chan(0x0001_0000, 0x4_0003, &[])), Err(AUDIO));
        assert_eq!(v0(6, &chan(0, 0, &[3, 1, 2, 5, 6, 4])), Ok(()));
        assert_eq!(v0(6, &chan(0, 0, &[1, 2, 3, 4, 5, 6])), Err(AUDIO));
        assert_eq!(v0(6, &chan(0x007F_0008, 0, &[])), Err(AUDIO));
        assert_eq!(v0(6, &chan(0x1234_5678, 0, &[])), Err(AUDIO));
        assert_eq!(v0(1, &chan(0, 0, &[42])), Ok(()));
        assert_eq!(v0(2, &chan(0, 0, &[42, 1])), Err(AUDIO));
    }

    #[test]
    fn refused_without_a_configuration() {
        let stereo = chan(0x0065_0002, 0, &[]);
        assert_eq!(v0(0, &stereo), Err(AUDIO));
        assert_eq!(v0(8, &stereo), Err(AUDIO));
        let no_esds = mp4a_with(0, from_ref(&stereo));
        assert_eq!(entry(&no_esds), Err(AUDIO));
        let two = [esds_asc(&lc(2)), esds_asc(&lc(2)), stereo.clone()];
        assert_eq!(entry(&mp4a_with(0, &two)), Err(AUDIO));
        let twin = [esds_asc(&lc(2)), stereo.clone(), stereo];
        assert_eq!(entry(&mp4a_with(0, &twin)), Err(AUDIO));
        assert_eq!(v0(2, &chan(0, 0, &[])), Err(AUDIO));
    }

    #[test]
    fn malformed_chan() {
        let mut long = chan(0x0065_0002, 0, &[]);
        long.push(0);
        long[3] += 1;
        assert_eq!(v0(2, &long), Err(Error::Malformed));
        // A count of 1 with no description.
        let mut short = chan(0x0065_0002, 0, &[]);
        short[23] = 1;
        assert_eq!(v0(2, &short), Err(Error::Malformed));
        let mut version = chan(0x0065_0002, 0, &[]);
        version[8] = 1;
        assert_eq!(v0(2, &version), Err(Error::Malformed));
    }

    #[test]
    fn no_chan_passes() {
        assert_eq!(entry(&mp4a_with(0, &[esds_asc(&lc(6))])), Ok(()));
        assert_eq!(entry(&mp4a_with(0, &[])), Ok(()));
    }

    #[test]
    fn versions_and_wave() {
        let es = esds_asc(&lc(6));
        let inner = [bx(b"frma", b"mp4a"), es.clone()].concat();
        let wave = bx(b"wave", &inner);
        let bad = chan(0x0001_0000, 0x3F, &[]);
        let good = chan(0x007C_0006, 0, &[]);
        let v1 = [wave.clone(), bad.clone()];
        assert_eq!(entry(&mp4a_with(1, &v1)), Err(AUDIO));
        let v2 = [es.clone(), bad];
        assert_eq!(entry(&mp4a_with(2, &v2)), Err(AUDIO));
        let v1 = [wave, good.clone()];
        assert_eq!(entry(&mp4a_with(1, &v1)), Ok(()));
        let v2 = [es, good];
        assert_eq!(entry(&mp4a_with(2, &v2)), Ok(()));
    }

    #[test]
    fn channel_config_escapes() {
        assert_eq!(channel_config(&[0xF9, 0x46, 0x40]), Some(2));
        assert_eq!(channel_config(&[0x17, 0x80, 0x5D, 0xC0, 0x10]), Some(2));
        assert_eq!(channel_config(&lc(6)), Some(6));
        assert_eq!(channel_config(&[0x12]), None);
    }
}
