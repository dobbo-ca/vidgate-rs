//! The source `mp4a` sound description rule (`docs/plans/2026-12-14-quicktime-mp4a.md`): a
//! QuickTime entry of version 1 or 2 is written to the copy as an ISO entry of version 0, and the
//! entries that cannot be written that way are refused.

use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::Movie;

use crate::av1::read_into;
use crate::boxes;
use crate::chan::{asc, bits, kids, split, u16_at, u32_at};
use crate::timing::is_audio;
use crate::{Error, Feature};

const AUDIO: Error = Error::Unsupported(Feature::AudioCodec);

/// Applies the rule to every `mp4a` entry of every audio track of `src`. An entry larger than
/// half of `budget` is [`Error::LimitExceeded`]: the other half holds its rewrite, which is never
/// longer than the entry.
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
            read_into(r, e.range, &mut buf, budget / 2)?;
            rewrite(&buf)?;
        }
    }
    Ok(())
}

/// The rule for the whole `mp4a` box `b`: `None` for an entry of version 0 that the copy carries
/// byte for byte, the entry of version 0 the copy holds for one of version 1 or 2, and
/// `Unsupported(AudioCodec)` for an entry that cannot be written that way.
pub(crate) fn rewrite(b: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    if u32_at(b, 0) == Some(1) {
        return Err(AUDIO);
    }
    let version = u16_at(b, 16).ok_or(AUDIO)?;
    let start = match version {
        0 => {
            let rest = b.get(36..).ok_or(AUDIO)?;
            if kids(rest).any(|(k, _)| k == *b"wave") {
                return Err(AUDIO);
            }
            return Ok(None);
        }
        1 => 52,
        2 => 72,
        _ => return Err(AUDIO),
    };
    let rest = b.get(start..).ok_or(AUDIO)?;
    if !fixed(b, version) {
        return Err(AUDIO);
    }
    // The rewrite is never longer than the entry: 36 fixed bytes for 52 or 72, and a `wave`
    // replaced by a part of it. Its fixed part is written once the checks pass.
    let mut out = Vec::new();
    out.try_reserve_exact(rest.len().saturating_add(36))
        .map_err(|_| Error::LimitExceeded)?;
    out.resize(36, 0);
    let esds = children(rest, &mut out)?;
    // The `formatSpecificFlags` of version 2.
    if version == 2 {
        let flags = u32_at(b, 60).ok_or(AUDIO)?;
        if flags != 0 && Some(flags) != object_type(esds) {
            return Err(AUDIO);
        }
    }
    let (channels, rate) = format(b, version).ok_or(AUDIO)?;
    let size = u32::try_from(out.len()).map_err(|_| AUDIO)?;
    let head: [&[u8]; 9] = [
        &size.to_be_bytes(),
        b"mp4a",
        &[0; 6],
        b.get(14..16).ok_or(AUDIO)?,
        &[0; 8],
        &channels.to_be_bytes(),
        &16u16.to_be_bytes(),
        &[0; 4],
        &(u32::from(rate) << 16).to_be_bytes(),
    ];
    let mut at = 0usize;
    for part in head {
        let end = at.checked_add(part.len()).ok_or(AUDIO)?;
        out.get_mut(at..end).ok_or(AUDIO)?.copy_from_slice(part);
        at = end;
    }
    Ok(Some(out))
}

/// The fixed fields of a version 1 or 2 entry `b` (step 2 of the plan) are as the rule says.
fn fixed(b: &[u8], version: u16) -> bool {
    let common = b.get(8..14) == Some(&[0; 6][..])
        && u16_at(b, 18) == Some(0)
        && u32_at(b, 20) == Some(0)
        && u16_at(b, 26) == Some(16)
        && u16_at(b, 28) == Some(0xFFFE)
        && u16_at(b, 30) == Some(0);
    common
        && (version == 1
            || (u16_at(b, 24) == Some(3)
                && u32_at(b, 32) == Some(0x0001_0000)
                && u32_at(b, 36) == Some(72)
                && u32_at(b, 52) == Some(0x7F00_0000)
                && u32_at(b, 56) == Some(0)
                && u32_at(b, 64) == Some(0)))
}

/// Appends to `out` the children `rest` of a version 1 or 2 entry, as the children of the
/// rewritten entry (a `wave` replaced by the `esds` it holds), and returns the one `esds`.
fn children<'a>(mut rest: &'a [u8], out: &mut Vec<u8>) -> Result<&'a [u8], Error> {
    let (mut esds, mut wave) = (None, false);
    while !rest.is_empty() {
        let (kind, whole, next) = split(rest).ok_or(AUDIO)?;
        rest = next;
        let kept = match &kind {
            [0, 0, 0, 0] => return Err(AUDIO),
            b"wave" if !wave => {
                wave = true;
                in_wave(whole)?
            }
            b"wave" => return Err(AUDIO),
            _ => whole,
        };
        if kept.get(4..8) == Some(&b"esds"[..]) && esds.replace(kept).is_some() {
            return Err(AUDIO);
        }
        out.extend_from_slice(kept);
    }
    esds.ok_or(AUDIO)
}

/// The `esds` of the `wave` box `w`: its children are, in any order, at most one `frma` of
/// `mp4a`, at most one `mp4a` of 0 and one `esds`, then an optional terminator.
fn in_wave(w: &[u8]) -> Result<&[u8], Error> {
    let mut rest = w.get(8..).ok_or(AUDIO)?;
    let (mut esds, mut frma, mut zero, mut end) = (None, false, false, false);
    while !rest.is_empty() {
        let (kind, whole, next) = split(rest).ok_or(AUDIO)?;
        rest = next;
        let tail = whole.get(8..);
        match &kind {
            _ if end => return Err(AUDIO),
            b"frma" if !frma && tail == Some(&b"mp4a"[..]) => frma = true,
            b"mp4a" if !zero && tail == Some(&[0; 4][..]) => zero = true,
            b"esds" if esds.is_none() => esds = Some(whole),
            [0, 0, 0, 0] if whole.len() == 8 => end = true,
            _ => return Err(AUDIO),
        }
    }
    esds.ok_or(AUDIO)
}

/// The first audio object type of the `esds` `b` (ISO/IEC 14496-3 1.6.2.1, 31 meaning 32 plus
/// the next 6 bits), when its `DecoderConfigDescriptor` is of MPEG-4 audio.
fn object_type(b: &[u8]) -> Option<u32> {
    let config = asc(b)?;
    let mut at = 0usize;
    match bits(config, &mut at, 5)? {
        31 => bits(config, &mut at, 6)?.checked_add(32),
        t => Some(t),
    }
}

/// The channel count and the whole sample rate of the entry `b` of version 1 or 2.
fn format(b: &[u8], version: u16) -> Option<(u16, u16)> {
    if version == 1 {
        let rate = u32_at(b, 32)?;
        let whole = u16::try_from(rate >> 16).ok().filter(|&r| r >= 1)?;
        let channels = u16_at(b, 24).filter(|&c| c >= 1)?;
        return (rate & 0xFFFF == 0).then_some((channels, whole));
    }
    let channels = u32_at(b, 48)
        .and_then(|c| u16::try_from(c).ok())
        .filter(|&c| c >= 1)?;
    let rate = f64::from_be_bytes(*b.get(40..)?.first_chunk::<8>()?);
    // A NaN or an infinity is not in the range, and has no fraction to compare.
    if rate.fract() != 0.0 || !(1.0..=65535.0).contains(&rate) {
        return None;
    }
    Some((channels, rate as u16))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::{bx, cat, chan, esds_asc};
    use std::slice::from_ref;

    /// The `esds` of AAC-LC at 44100 Hz, stereo (audio object type 2).
    const ESDS: [u8; 36] = [
        0, 0, 0, 36, b'e', b's', b'd', b's', 0, 0, 0, 0, 3, 22, 0, 1, 0, 4, 17, 0x40, 0x15, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 2, 0x12, 0x10,
    ];

    fn esds() -> Vec<u8> {
        ESDS.to_vec()
    }

    fn wave(inner: &[Vec<u8>]) -> Vec<u8> {
        bx(b"wave", &inner.concat())
    }

    fn frma() -> Vec<u8> {
        bx(b"frma", b"mp4a")
    }

    fn zero() -> Vec<u8> {
        bx(b"mp4a", &[0; 4])
    }

    fn term() -> Vec<u8> {
        bx(&[0; 4], &[])
    }

    fn full_wave() -> Vec<u8> {
        wave(&[frma(), zero(), esds(), term()])
    }

    fn btrt() -> Vec<u8> {
        bx(b"btrt", &[0; 12])
    }

    /// `b` with `v` at `at`.
    fn put(mut b: Vec<u8>, at: usize, v: &[u8]) -> Vec<u8> {
        b[at..at + v.len()].copy_from_slice(v);
        b
    }

    /// A version 1 entry of 2 channels at 44100 Hz with `kids`.
    fn v1(kids: &[Vec<u8>]) -> Vec<u8> {
        let head = cat(&[
            &[0; 6],
            &[0, 1],
            &[0, 1],
            &[0; 2],
            &[0; 4],
            &[0, 2],
            &[0, 16],
            &[0xFF, 0xFE],
            &[0, 0],
            &[0xAC, 0x44, 0, 0],
            &[0xAA; 16],
        ]);
        bx(b"mp4a", &[head, kids.concat()].concat())
    }

    /// A version 2 entry with the given rate, channel count and flags, then `kids`.
    fn v2(rate: f64, channels: u32, flags: u32, kids: &[Vec<u8>]) -> Vec<u8> {
        let head = cat(&[
            &[0; 6],
            &[0, 1],
            &[0, 2],
            &[0; 2],
            &[0; 4],
            &[0, 3],
            &[0, 16],
            &[0xFF, 0xFE],
            &[0, 0],
            &[0, 1, 0, 0],
            &72u32.to_be_bytes(),
            &rate.to_be_bytes(),
            &channels.to_be_bytes(),
            &0x7F00_0000u32.to_be_bytes(),
            &[0; 4],
            &flags.to_be_bytes(),
            &[0; 4],
            &[0xBB; 4],
        ]);
        bx(b"mp4a", &[head, kids.concat()].concat())
    }

    /// The rewrite of an entry with `channels` and `rate` Hz and the children `kids`.
    fn want(channels: u16, rate: u16, kids: &[&[u8]]) -> Result<Option<Vec<u8>>, Error> {
        let body = kids.concat();
        let size = u32::try_from(36 + body.len()).unwrap();
        Ok(Some(cat(&[
            &size.to_be_bytes(),
            b"mp4a",
            &[0; 6],
            &[0, 1],
            &[0; 8],
            &channels.to_be_bytes(),
            &[0, 16],
            &[0; 4],
            &(u32::from(rate) << 16).to_be_bytes(),
            &body,
        ])))
    }

    fn refused(cases: &[(&str, Vec<u8>)]) {
        for (name, b) in cases {
            assert_eq!(rewrite(b), Err(AUDIO), "{name}");
        }
    }

    #[test]
    fn version_1_and_2_rewrites() {
        let (btrt, chan) = (btrt(), chan(0x0065_0002, 0, &[]));
        let kids = [full_wave(), btrt.clone(), chan.clone()];
        let tail = cat(&[&ESDS, &btrt[..], &chan[..]]);
        let mut expect = vec![
            0, 0, 0, 116, b'm', b'p', b'4', b'a', 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 2, 0, 16, 0, 0, 0, 0, 0xAC, 0x44, 0, 0,
        ];
        expect.extend_from_slice(&tail);
        assert_eq!(rewrite(&v1(&kids)), Ok(Some(expect.clone())));
        // Version 2, 48000 Hz: the rate field and nothing else changes.
        expect[32..34].copy_from_slice(&[0xBB, 0x80]);
        assert_eq!(rewrite(&v2(48000.0, 2, 2, &kids)), Ok(Some(expect)));
    }

    #[test]
    fn accepted_shapes() {
        let (e, w) = (esds(), wave(&[esds()]));
        let rate = |c, r| want(c, r, &[&e[..]]);
        assert_eq!(rewrite(&v1(&[esds()])), rate(2, 44100));
        assert_eq!(rewrite(&v1(from_ref(&w))), rate(2, 44100));
        assert_eq!(rewrite(&v2(48000.0, 2, 0, from_ref(&w))), rate(2, 48000));
        assert_eq!(rewrite(&v2(48000.0, 2, 2, &[esds()])), rate(2, 48000));
        // Any bytes at version 1 36-51 and version 2 68-71.
        let x = put(v1(&[esds()]), 36, &[0x5A; 16]);
        assert_eq!(rewrite(&x), rate(2, 44100));
        let x = put(v2(48000.0, 2, 2, &[esds()]), 68, &[1, 2, 3, 4]);
        assert_eq!(rewrite(&x), rate(2, 48000));
        // Flags 42 against the escape: object type 32 + 10.
        let esc = esds_asc(&[0xF9, 0x46, 0x40]);
        assert_eq!(
            rewrite(&v2(48000.0, 2, 42, from_ref(&esc))),
            want(2, 48000, &[&esc[..]])
        );
        // Flags 0 need no object type.
        let other = put(esds(), 19, &[0x6B]);
        let x = v2(48000.0, 2, 0, from_ref(&other));
        assert_eq!(rewrite(&x), want(2, 48000, &[&other[..]]));
        // The ends of the ranges.
        let x = v2(65535.0, 65535, 0, &[esds()]);
        assert_eq!(rewrite(&x), want(65535, 65535, &[&e[..]]));
        let x = v2(1.0, 1, 0, &[esds()]);
        assert_eq!(rewrite(&x), want(1, 1, &[&e[..]]));
        // Version 0 is carried unchanged.
        assert_eq!(rewrite(&bx(b"mp4a", &[0; 28])), Ok(None));
        assert_eq!(rewrite(&bx(b"mp4a", &cat(&[&[0; 28], &ESDS]))), Ok(None));
    }

    #[test]
    fn refused_entries() {
        let good = [v1(&[esds()]), v2(48000.0, 2, 2, &[esds()])];
        let mut cases = vec![
            ("version 3", put(good[0].clone(), 16, &[0, 3])),
            ("short v0", bx(b"mp4a", &[0; 27])),
            ("short v1", good[0][..51].to_vec()),
            ("short v2", good[1][..71].to_vec()),
            (
                "v0 with wave",
                bx(b"mp4a", &[vec![0; 28], full_wave()].concat()),
            ),
            ("64-bit size", put(good[0].clone(), 0, &[0, 0, 0, 1])),
        ];
        // Each fixed field of step 2, in both versions.
        let fields: [(usize, &[u8]); 6] = [
            (13, &[1]),
            (18, &[0, 1]),
            (23, &[1]),
            (26, &[0, 8]),
            (28, &[0, 0]),
            (31, &[1]),
        ];
        for g in &good {
            for (at, v) in fields {
                cases.push(("fixed", put(g.clone(), at, v)));
            }
        }
        // Each field of version 2.
        let fields: [(usize, &[u8]); 6] = [
            (24, &[0, 2]),
            (32, &[0, 2, 0, 0]),
            (36, &[0, 0, 0, 73]),
            (52, &[0x7F, 0, 0, 1]),
            (56, &[0, 0, 0, 1]),
            (64, &[0, 0, 0, 1]),
        ];
        for (at, v) in fields {
            cases.push(("version 2", put(good[1].clone(), at, v)));
        }
        refused(&cases);
    }

    #[test]
    fn refused_children() {
        let free = |n: usize| bx(b"free", &vec![0; n]);
        let inside = |k: Vec<Vec<u8>>| v1(&[wave(&k)]);
        let kids: [(&str, Vec<Vec<u8>>); 10] = [
            ("no esds", vec![]),
            ("two esds", vec![esds(), esds()]),
            ("esds and wave", vec![esds(), wave(&[esds()])]),
            ("wave without esds", vec![wave(&[frma()])]),
            ("wave without esds, esds", vec![esds(), wave(&[frma()])]),
            ("two waves", vec![wave(&[esds()]), wave(&[esds()])]),
            ("terminator first", vec![term(), esds()]),
            ("direct terminator", vec![esds(), term()]),
            (
                "short child",
                vec![esds(), vec![0, 0, 0, 4, b'f', b'r', b'e', b'e']],
            ),
            ("trailing bytes", vec![esds(), vec![0, 0, 0]]),
        ];
        let mut cases: Vec<(&str, Vec<u8>)> = kids.iter().map(|(n, k)| (*n, v1(k))).collect();
        cases.push((
            "long child",
            v1(&[esds(), put(free(4), 0, &[0, 0, 0, 100])]),
        ));
        cases.push((
            "child of size 1",
            v1(&[esds(), put(free(8), 0, &[0, 0, 0, 1])]),
        ));
        cases.push(("child of size 0", v1(&[esds(), put(free(0), 0, &[0; 4])])));
        let inner: [(&str, Vec<Vec<u8>>); 14] = [
            ("chan in wave", vec![esds(), chan(0x0065_0002, 0, &[])]),
            ("free in wave", vec![esds(), free(0)]),
            ("two frma", vec![frma(), frma(), esds()]),
            ("frma of another type", vec![bx(b"frma", b"alac"), esds()]),
            ("long frma", vec![bx(b"frma", b"mp4a\0\0\0\0"), esds()]),
            ("short frma", vec![bx(b"frma", &[]), esds()]),
            ("short mp4a", vec![bx(b"mp4a", &[]), esds()]),
            ("long mp4a", vec![bx(b"mp4a", &[0; 8]), esds()]),
            ("two mp4a", vec![zero(), zero(), esds()]),
            ("mp4a of 1", vec![bx(b"mp4a", &[0, 0, 0, 1]), esds()]),
            ("two esds in wave", vec![esds(), esds()]),
            ("terminator not last", vec![term(), esds()]),
            ("two terminators", vec![esds(), term(), term()]),
            ("long terminator", vec![esds(), bx(&[0; 4], &[0; 4])]),
        ];
        for (n, k) in inner {
            cases.push((n, inside(k)));
        }
        refused(&cases);
    }

    #[test]
    fn refused_flags_channels_and_rates() {
        let other = put(esds(), 19, &[0x6B]);
        let esc = esds_asc(&[0xF9, 0x46, 0x40]);
        let mut cases = vec![
            ("flags 2, type 42", v2(48000.0, 2, 2, &[esc])),
            ("flags 5, type 2", v2(48000.0, 2, 5, &[esds()])),
            ("flags 2, no type", v2(48000.0, 2, 2, &[other])),
            ("v1 channels 0", put(v1(&[esds()]), 24, &[0, 0])),
            ("v2 channels 0", v2(48000.0, 0, 0, &[esds()])),
            ("v2 channels 65536", v2(48000.0, 65536, 0, &[esds()])),
        ];
        let rates: [(&str, &[u8]); 3] = [
            ("v1 rate 0", &[0, 0, 0, 0]),
            ("v1 rate 0xFFFF", &[0, 0, 0xFF, 0xFF]),
            ("v1 rate fraction", &[0xAC, 0x44, 0, 1]),
        ];
        for (n, v) in rates {
            cases.push((n, put(v1(&[esds()]), 32, v)));
        }
        let rates = [
            0.0,
            -48000.0,
            44099.5,
            65536.0,
            96000.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for r in rates {
            cases.push(("v2 rate", v2(r, 2, 0, &[esds()])));
        }
        refused(&cases);
    }

    #[test]
    fn the_esds_literal_is_the_builder_esds() {
        assert_eq!(esds_asc(&[0x12, 0x10]), ESDS);
    }
}
