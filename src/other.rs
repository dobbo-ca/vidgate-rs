//! The source rules for the tracks that are not video (`docs/tracks.md`, source check 11): the
//! copy carries audio, timed metadata (`meta`, one `mebx` entry) and time code (`tmcd`, one
//! `tmcd` entry) tracks byte for byte, with the `tref` of every track, so a source with another
//! kind of track, or with a box of such a track that the copy does not carry, is refused.

use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use isobmff::{Movie, Track};

use crate::av1::read_into;
use crate::boxes;
use crate::chan::split;
use crate::tracks::is_video;
use crate::{Error, Feature};

const TRACK_TYPE: Error = Error::Unsupported(Feature::TrackType);
const SAMPLE_ENTRY: Error = Error::Unsupported(Feature::SampleEntryBox);
const CONTAINER: Error = Error::Unsupported(Feature::Container);
const TIMING: Error = Error::Unsupported(Feature::Timing);

/// Applies the rules to every track of `src`: first those of each track that is not video, then
/// those of the `tref` boxes of every track. A `tref` larger than `budget` is
/// [`Error::LimitExceeded`].
pub(crate) fn check<R: Read + Seek>(
    r: &mut R,
    src: &Movie,
    budget: usize,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    for t in src.tracks.iter().filter(|t| !is_video(t)) {
        boxes::check(cancel)?;
        track(t)?;
    }
    let mut left = budget;
    let mut ids = Vec::new();
    for t in &src.tracks {
        boxes::push(&mut ids, t.id, &mut left)?;
    }
    ids.sort_unstable();
    let mut buf = Vec::new();
    for t in &src.tracks {
        boxes::check(cancel)?;
        match t.raw.tref.as_slice() {
            [] => {}
            [e] => {
                read_into(r, *e, &mut buf, left)?;
                tref(&buf, &ids, cancel)?;
            }
            _ => return Err(CONTAINER),
        }
    }
    Ok(())
}

/// The rules for the track `t`, which is not video: its handler, its sample entries, its boxes
/// and its `mdhd` timescale.
fn track(t: &Track) -> Result<(), Error> {
    let kind = match &t.handler.0 {
        b"soun" => return timescale(t),
        b"meta" => b"mebx",
        b"tmcd" => b"tmcd",
        _ => return Err(TRACK_TYPE),
    };
    let [entry] = t.entries.as_slice() else {
        return Err(SAMPLE_ENTRY);
    };
    if entry.kind.0 != *kind {
        return Err(TRACK_TYPE);
    }
    timescale(t)?;
    boxes_of(t)
}

/// Each box of a `meta` or `tmcd` track `t` only where the copy writes it: the media header,
/// `dinf` and `hdlr` in `minf`, the sample groups in `stbl`, the raw boxes and `tref` in `trak`.
/// The padding boxes hold nothing and are not written. Exactly one media header.
fn boxes_of(t: &Track) -> Result<(), Error> {
    if t.other_parents.len() != t.other_boxes.len() {
        return Err(CONTAINER);
    }
    let mut headers = 0u32;
    for ((kind, _), parent) in t.other_boxes.iter().zip(&t.other_parents) {
        match (&kind.0, &parent.0) {
            (b"free" | b"skip" | b"wide", _) => {}
            (b"gmhd" | b"nmhd" | b"sthd", b"minf") => headers = headers.saturating_add(1),
            (b"dinf" | b"hdlr", b"minf")
            | (b"sgpd" | b"sbgp", b"stbl")
            | (b"udta" | b"meta" | b"uuid" | b"tref", b"trak") => {}
            _ => return Err(CONTAINER),
        }
    }
    if headers != 1 {
        return Err(CONTAINER);
    }
    Ok(())
}

/// An `mdhd` timescale of 0 gives the track no duration.
fn timescale(t: &Track) -> Result<(), Error> {
    if t.timescale == 0 {
        return Err(TIMING);
    }
    Ok(())
}

/// The rules for the whole `tref` box `b`: each child a whole box with a 32-bit size and a
/// payload of whole 32-bit ids, and every id that is not 0 in `known` (sorted). It stops at the
/// first id that is not; cancel is checked per child and every 4096 ids.
fn tref(b: &[u8], known: &[u32], cancel: &AtomicBool) -> Result<(), Error> {
    let mut rest = match split(b) {
        Some((kind, whole, [])) if kind == *b"tref" => whole.get(8..).unwrap_or_default(),
        _ => return Err(Error::Malformed),
    };
    let mut seen = 0usize;
    while !rest.is_empty() {
        boxes::check(cancel)?;
        let (_, child, next) = split(rest).ok_or(Error::Malformed)?;
        let (ids, extra) = child.get(8..).unwrap_or_default().as_chunks::<4>();
        if !extra.is_empty() {
            return Err(Error::Malformed);
        }
        for w in ids {
            seen = seen.saturating_add(1);
            if seen.is_multiple_of(4096) {
                boxes::check(cancel)?;
            }
            let n = u32::from_be_bytes(*w);
            if n != 0 && known.binary_search(&n).is_err() {
                return Err(CONTAINER);
            }
        }
        rest = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::{
        Extra, Timed, be, bx, entry as visual, head, moov, mp4a, sbgp_box, sgpd, trak_extra,
        udta_meta,
    };
    use std::io::Cursor;

    static GO: AtomicBool = AtomicBool::new(false);

    /// Track `id` of `handler` with the sample entries `entry`: 3 samples of 1 byte at 600.
    fn timed(id: u32, handler: &[u8; 4], entry: Vec<u8>) -> Timed {
        Timed {
            id,
            handler: *handler,
            entry,
            ts: 600,
            edits: Vec::new(),
            stts: vec![10; 3],
            ctts: None,
            tkhd: 0,
            mdhd: None,
            size: 1,
        }
    }

    /// A sample entry of `kind` that is not visual or audio.
    fn plain(kind: &[u8; 4]) -> Vec<u8> {
        bx(kind, &[0, 0, 0, 0, 0, 0, 0, 1])
    }

    /// The `trak` of track `id` of `handler` with one entry of `kind` and the boxes of `x`.
    fn trak(id: u32, handler: &[u8; 4], kind: &[u8; 4], x: &Extra) -> Vec<u8> {
        trak_extra(&timed(id, handler, plain(kind)), x)
    }

    /// The media header `kind` in `minf`.
    fn header(kind: &[u8; 4]) -> Extra {
        Extra {
            minf: vec![bx(kind, &[])],
            ..Extra::default()
        }
    }

    /// The `tmcd` track 2 and the `meta` track 3 the copy carries.
    fn time_code() -> Vec<u8> {
        trak(2, b"tmcd", b"tmcd", &header(b"gmhd"))
    }

    fn metadata() -> Vec<u8> {
        trak(3, b"meta", b"mebx", &header(b"nmhd"))
    }

    /// The video track 1, with the boxes of `x`.
    fn video(x: &Extra) -> Vec<u8> {
        trak_extra(&timed(1, b"vide", visual(b"hvc1", &[])), x)
    }

    fn parsed(f: &[u8]) -> Movie {
        isobmff::read_movie(Cursor::new(f), &isobmff::Limits::default(), &GO).unwrap()
    }

    fn file(traks: &[Vec<u8>]) -> Vec<u8> {
        [head(16), moov(traks)].concat()
    }

    fn run(traks: &[Vec<u8>]) -> Result<(), Error> {
        let f = file(traks);
        check(&mut Cursor::new(&f), &parsed(&f), 1 << 20, &GO)
    }

    /// The video track and `t`.
    fn with(t: Vec<u8>) -> Result<(), Error> {
        run(&[video(&Extra::default()), t])
    }

    #[test]
    fn tracks_the_copy_carries_pass() {
        let audio = trak_extra(&timed(4, b"soun", mp4a()), &Extra::default());
        let traks = [video(&Extra::default()), time_code(), metadata(), audio];
        assert_eq!(run(&traks), Ok(()));
        // Every box the copy writes, and the padding boxes.
        let x = Extra {
            trak: vec![
                udta_meta(),
                bx(b"uuid", &[9; 16]),
                bx(b"tref", &bx(b"chap", &be(&[1]))),
                bx(b"skip", &[0; 4]),
            ],
            minf: vec![bx(b"sthd", &[]), bx(b"dinf", &[]), bx(b"wide", &[])],
            stbl: vec![
                sgpd(b"roll"),
                sbgp_box(b"roll", &[(3, 1)]),
                bx(b"free", &[]),
            ],
            ..Extra::default()
        };
        assert_eq!(with(trak(2, b"meta", b"mebx", &x)), Ok(()));
    }

    #[test]
    fn handler_and_entry_type() {
        let refused = Err(TRACK_TYPE);
        assert_eq!(with(trak(2, b"text", b"text", &header(b"gmhd"))), refused);
        assert_eq!(with(trak(2, b"meta", b"mett", &header(b"nmhd"))), refused);
        assert_eq!(with(trak(2, b"meta", b"urim", &header(b"nmhd"))), refused);
        assert_eq!(with(trak(2, b"tmcd", b"tc64", &header(b"gmhd"))), refused);
        // The entry of the other kind of track.
        assert_eq!(with(trak(2, b"tmcd", b"mebx", &header(b"gmhd"))), refused);
    }

    #[test]
    fn sample_entries() {
        let two = Timed {
            entry: [plain(b"tmcd"), plain(b"tmcd")].concat(),
            ..timed(2, b"tmcd", Vec::new())
        };
        let t = trak_extra(&two, &header(b"gmhd"));
        assert_eq!(with(t), Err(SAMPLE_ENTRY));
        let none = Timed {
            entry: Vec::new(),
            ..timed(2, b"meta", Vec::new())
        };
        let t = trak_extra(&none, &header(b"nmhd"));
        assert_eq!(with(t), Err(SAMPLE_ENTRY));
    }

    #[test]
    fn boxes_the_copy_does_not_carry() {
        let refused = Err(CONTAINER);
        // A `load` box in the `trak`, and a `vmhd` in `minf`.
        let load = Extra {
            trak: vec![bx(b"load", &[0; 8])],
            ..header(b"gmhd")
        };
        assert_eq!(with(trak(2, b"tmcd", b"tmcd", &load)), refused);
        let vmhd = Extra {
            minf: vec![bx(b"gmhd", &[]), bx(b"vmhd", &[0; 12])],
            ..Extra::default()
        };
        assert_eq!(with(trak(2, b"tmcd", b"tmcd", &vmhd)), refused);
        // A box in the wrong parent: `tref` in `minf`, `sgpd` in `trak`.
        let in_minf = Extra {
            minf: vec![bx(b"gmhd", &[]), bx(b"tref", &[])],
            ..Extra::default()
        };
        assert_eq!(with(trak(2, b"tmcd", b"tmcd", &in_minf)), refused);
        let in_trak = Extra {
            trak: vec![bx(b"sgpd", &[])],
            ..header(b"gmhd")
        };
        assert_eq!(with(trak(2, b"meta", b"mebx", &in_trak)), refused);
        // No media header, and two.
        let none = Extra::default();
        assert_eq!(with(trak(2, b"tmcd", b"tmcd", &none)), refused);
        let both = Extra {
            minf: vec![bx(b"gmhd", &[]), bx(b"nmhd", &[])],
            ..Extra::default()
        };
        assert_eq!(with(trak(2, b"tmcd", b"tmcd", &both)), refused);
    }

    #[test]
    fn mdhd_timescale_of_0() {
        let zero = |t: Timed, x: &Extra| trak_extra(&Timed { ts: 0, ..t }, x);
        let audio = zero(timed(2, b"soun", mp4a()), &Extra::default());
        assert_eq!(with(audio), Err(TIMING));
        let tmcd = zero(timed(2, b"tmcd", plain(b"tmcd")), &header(b"gmhd"));
        assert_eq!(with(tmcd), Err(TIMING));
        let meta = zero(timed(2, b"meta", plain(b"mebx")), &header(b"nmhd"));
        assert_eq!(with(meta), Err(TIMING));
        // Before the box list, as the writer: a `load` box too is still `Timing`.
        let load = Extra {
            trak: vec![bx(b"load", &[0; 8])],
            ..header(b"gmhd")
        };
        let both = zero(timed(2, b"tmcd", plain(b"tmcd")), &load);
        assert_eq!(with(both), Err(TIMING));
    }

    /// The `tref` of the video track with the children `kids`, and the track 2.
    fn refs(kids: &[Vec<u8>]) -> Result<(), Error> {
        let x = Extra {
            trak: vec![bx(b"tref", &kids.concat())],
            ..Extra::default()
        };
        run(&[video(&x), time_code()])
    }

    #[test]
    fn tref_ids() {
        // A reference of 0, one to the `tmcd` track, to the video track itself, and both.
        assert_eq!(refs(&[bx(b"chap", &be(&[0]))]), Ok(()));
        assert_eq!(refs(&[bx(b"tmcd", &be(&[2]))]), Ok(()));
        assert_eq!(refs(&[bx(b"abcd", &be(&[1]))]), Ok(()));
        assert_eq!(refs(&[bx(b"tmcd", &be(&[2, 0, 1]))]), Ok(()));
        assert_eq!(
            refs(&[bx(b"tmcd", &be(&[2])), bx(b"chap", &be(&[0]))]),
            Ok(())
        );
        assert_eq!(refs(&[]), Ok(()));
        // A track the source does not have, of any type, after ids it has, or in a later child.
        assert_eq!(refs(&[bx(b"tmcd", &be(&[99]))]), Err(CONTAINER));
        assert_eq!(refs(&[bx(b"abcd", &be(&[99]))]), Err(CONTAINER));
        assert_eq!(refs(&[bx(b"tmcd", &be(&[2, 99]))]), Err(CONTAINER));
        let later = [bx(b"tmcd", &be(&[2])), bx(b"chap", &be(&[3]))];
        assert_eq!(refs(&later), Err(CONTAINER));
        // The `tref` of a track that is not video.
        let x = Extra {
            trak: vec![bx(b"tref", &bx(b"tmcd", &be(&[99])))],
            ..header(b"gmhd")
        };
        assert_eq!(with(trak(2, b"tmcd", b"tmcd", &x)), Err(CONTAINER));
    }

    #[test]
    fn two_tref_boxes() {
        let one = bx(b"tref", &bx(b"chap", &be(&[2])));
        let x = Extra {
            trak: vec![one.clone(), one],
            ..Extra::default()
        };
        assert_eq!(run(&[video(&x), time_code()]), Err(CONTAINER));
    }

    #[test]
    fn tref_cut_short() {
        let malformed = Err(Error::Malformed);
        // A child of 12 bytes with 2 bytes of payload, a payload that is not whole ids, a child
        // with a 64-bit size, and a child header cut short.
        let short = [&be(&[12])[..], b"chap", &[0, 0]].concat();
        assert_eq!(refs(&[short]), malformed);
        assert_eq!(refs(&[bx(b"chap", &[0, 0, 0, 2, 0])]), malformed);
        let large = [&be(&[1])[..], b"chap", &[0; 12]].concat();
        assert_eq!(refs(&[large]), malformed);
        assert_eq!(refs(&[vec![0, 0, 0]]), malformed);
        // An id the source does not have is reported before a cut later in the box.
        let cut = [bx(b"tmcd", &be(&[99])), vec![0, 0, 0]];
        assert_eq!(refs(&cut), Err(CONTAINER));
    }

    #[test]
    fn limits_and_cancel() {
        let f = file(&[video(&Extra::default()), time_code()]);
        let m = parsed(&f);
        let r = check(&mut Cursor::new(&f), &m, 0, &GO);
        assert_eq!(r, Err(Error::LimitExceeded));
        let stop = AtomicBool::new(true);
        let r = check(&mut Cursor::new(&f), &m, 1 << 20, &stop);
        assert_eq!(r, Err(Error::Cancelled));
        // A `tref` larger than the budget left after the track ids.
        let x = Extra {
            trak: vec![bx(b"tref", &bx(b"chap", &be(&[2; 100])))],
            ..Extra::default()
        };
        let f = file(&[video(&x), time_code()]);
        let r = check(&mut Cursor::new(&f), &parsed(&f), 100, &GO);
        assert_eq!(r, Err(Error::LimitExceeded));
    }
}
