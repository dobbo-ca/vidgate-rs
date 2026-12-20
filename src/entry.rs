//! The source video sample-entry walk (`docs/census.md`). The crate's own reader lists the
//! children of a video sample entry from the raw bytes of the entry (isobmff-rs
//! `SampleEntry::range`): it skips the 78 bytes of SampleEntry and VisualSampleEntry fields after
//! the header (ISO/IEC 14496-12 8.5.2.2 and 12.1.3.2), then runs a size/type loop to the end of
//! the entry. It runs the allow-list and the at-most-once rule on its own list, and requires the
//! list (types, order and byte ranges) to equal isobmff-rs `children()` over the same extent, so
//! a child that isobmff-rs drops (for example an ICC `colr`) cannot hide in both.

use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use crate::boxes::{self, Header};
use crate::{Error, Feature, Limits};

/// One child of a sample entry: its type and whole-box range in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Child {
    /// The box type.
    pub kind: [u8; 4],
    /// The offset of the first byte of the box in the file.
    pub offset: u64,
    /// The box size, header included.
    pub length: u64,
}

/// Why a sample entry fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fail {
    /// The entry is shorter than its 78 bytes of fixed fields, or a child has size 0, size 1
    /// (largesize), a size below 8 or a size past the end of the entry, or 1 to 7 bytes are left
    /// after the last child that are not the QuickTime terminator (exactly 4 zero bytes, which
    /// passes: Apple QuickTime File Format, Video sample description).
    BoxSize,
    /// The list differs from isobmff-rs `children()` over the same bytes.
    Differs,
    /// A child outside the allow-list. A `colr` other than `nclx` or `nclc` and a `fiel` that is
    /// not progressive are outside it.
    NotAllowed([u8; 4]),
    /// A second child of a listed type. `hvcC`, `avcC` and `av1C` are one type, the codec
    /// configuration; `dvcC` and `dvvC` are two types.
    Repeated([u8; 4]),
}

/// The walk of one sample entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryCheck {
    /// The entry type (`hvc1`, `hev1`, `avc1`, `av01`, ...).
    pub kind: [u8; 4],
    /// The children the own reader found, in file order (up to a [`Fail::BoxSize`]).
    pub children: Vec<Child>,
    /// `None` when the entry passes.
    pub fail: Option<Fail>,
}

impl EntryCheck {
    /// The entry passes.
    pub fn pass(&self) -> bool {
        self.fail.is_none()
    }
}

/// The SampleEntry and VisualSampleEntry fields after the box header.
const FIXED: u64 = 78;

/// The listed child types, each allowed at most once; `avcC` and `av1C` count as `hvcC`.
const LISTED: [&[u8; 4]; 11] = [
    b"hvcC", b"dvcC", b"dvvC", b"colr", b"pasp", b"clap", b"mdcv", b"clli", b"amve", b"btrt",
    b"fiel",
];

/// Every sample entry of every video track (handler `vide`) of the file `src`, each walked as
/// [`check`] does, in track and entry order.
///
/// Errors: [`Error::Unsupported`]`(`[`Feature::VideoTrackCount`]`)` when the file has no video
/// sample entry; those of [`check`] and of the isobmff-rs parse ([`Error::Container`]).
pub fn source<R: Read + Seek>(
    mut src: R,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Vec<EntryCheck>, Error> {
    let mut budget = limits.max_alloc;
    let movie = isobmff::read_movie(&mut src, &boxes::iso_limits(budget), cancel)
        .map_err(boxes::iso_err)?;
    budget = budget
        .checked_sub(movie.stats.alloc)
        .ok_or(Error::LimitExceeded)?;
    let mut out = Vec::new();
    for t in movie.tracks.iter().filter(|t| t.handler.0 == *b"vide") {
        for e in &t.entries {
            let c = walk(&mut src, e.range, &mut budget, cancel)?;
            boxes::push(&mut out, c, &mut budget)?;
        }
    }
    if out.is_empty() {
        return Err(Error::Unsupported(Feature::VideoTrackCount));
    }
    Ok(out)
}

/// Walks the video sample entry whose whole box is `range` in `src` (isobmff-rs
/// `SampleEntry::range`). A failed rule is [`EntryCheck::fail`], not an error.
///
/// Memory: 24 bytes per child, and what isobmff-rs `children()` charges, within
/// `limits.max_alloc`. The cancel flag is checked at every child.
///
/// Errors: [`Error::Malformed`] when `range` is not one box inside the file;
/// [`Error::Container`] when isobmff-rs `children()` fails; [`Error::LimitExceeded`];
/// [`Error::Cancelled`]; [`Error::Io`].
pub fn check<R: Read + Seek>(
    mut src: R,
    range: isobmff::Extent,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<EntryCheck, Error> {
    let mut budget = limits.max_alloc;
    walk(&mut src, range, &mut budget, cancel)
}

pub(crate) fn walk<R: Read + Seek>(
    r: &mut R,
    range: isobmff::Extent,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<EntryCheck, Error> {
    let len = boxes::len(r)?;
    let end = range.end().filter(|&e| e <= len).ok_or(Error::Malformed)?;
    let h = boxes::header(r, range.offset, end)?;
    if h.end != end {
        return Err(Error::Malformed);
    }
    let mut out = EntryCheck {
        kind: h.kind,
        children: Vec::new(),
        fail: None,
    };
    out.fail = own(r, &h, &mut out.children, budget, cancel)?;
    if out.fail.is_none() {
        let theirs = isobmff::children(&mut *r, range, &boxes::iso_limits(*budget), cancel)
            .map_err(boxes::iso_err)?;
        let same = theirs.len() == out.children.len()
            && theirs.iter().zip(&out.children).all(|((kind, e), c)| {
                kind.0 == c.kind && e.offset == c.offset && e.length == c.length
            });
        out.fail = if same {
            allow(r, &out.children, cancel)?
        } else {
            Some(Fail::Differs)
        };
    }
    Ok(out)
}

/// The children after the fixed fields: a size/type loop without size 0 and size 1, which a
/// sample-entry child never needs. A size error stops the walk.
fn own<R: Read + Seek>(
    r: &mut R,
    entry: &Header,
    out: &mut Vec<Child>,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<Option<Fail>, Error> {
    let Some(mut pos) = entry.body.checked_add(FIXED).filter(|&p| p <= entry.end) else {
        return Ok(Some(Fail::BoxSize));
    };
    while pos < entry.end {
        boxes::check(cancel)?;
        let left = entry.end.saturating_sub(pos);
        if left < 8 {
            // The optional terminator of Apple's QuickTime File Format (Video sample
            // description): exactly 4 zero bytes, counted in the entry size. Any other tail is
            // malformed.
            let end = left == 4 && boxes::bytes::<_, 4>(r, pos, entry.end)? == [0; 4];
            return Ok((!end).then_some(Fail::BoxSize));
        }
        let [s0, s1, s2, s3, k0, k1, k2, k3]: [u8; 8] = boxes::bytes(r, pos, entry.end)?;
        let length = u64::from(u32::from_be_bytes([s0, s1, s2, s3]));
        let Some(next) = pos
            .checked_add(length)
            .filter(|&e| length >= 8 && e <= entry.end)
        else {
            return Ok(Some(Fail::BoxSize));
        };
        let child = Child {
            kind: [k0, k1, k2, k3],
            offset: pos,
            length,
        };
        boxes::push(out, child, budget)?;
        pos = next;
    }
    Ok(None)
}

/// The allow-list and the at-most-once rule: the codec configuration (`hvcC`, `avcC` or
/// `av1C`), the Dolby Vision configurations `dvcC` and `dvvC` (each its own type), `colr` of type
/// `nclx` or `nclc`, `pasp`, `clap`, `mdcv`, `clli`, `amve`, `btrt`, and a QuickTime `fiel` of
/// one field (progressive); nothing else.
fn allow<R: Read + Seek>(
    r: &mut R,
    children: &[Child],
    cancel: &AtomicBool,
) -> Result<Option<Fail>, Error> {
    let mut seen = [false; LISTED.len()];
    for c in children {
        boxes::check(cancel)?;
        let kind = match &c.kind {
            b"avcC" | b"av1C" => b"hvcC",
            k => k,
        };
        let Some(i) = LISTED.iter().position(|&l| l == kind) else {
            return Ok(Some(Fail::NotAllowed(c.kind)));
        };
        let (body, end) = (
            c.offset.saturating_add(8),
            c.offset.saturating_add(c.length),
        );
        let ok = match &c.kind {
            b"colr" => {
                c.length >= 12 && {
                    let t: [u8; 4] = boxes::bytes(r, body, end)?;
                    t == *b"nclx" || t == *b"nclc"
                }
            }
            b"fiel" => {
                c.length >= 10 && {
                    let [fields]: [u8; 1] = boxes::bytes(r, body, end)?;
                    fields == 1
                }
            }
            _ => true,
        };
        if !ok {
            return Ok(Some(Fail::NotAllowed(c.kind)));
        }
        match seen.get_mut(i) {
            Some(true) => return Ok(Some(Fail::Repeated(c.kind))),
            Some(s) => *s = true,
            None => {}
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::*;
    use std::io::Cursor;

    const L: Limits = Limits::new(64 << 20);

    fn av1c() -> Vec<u8> {
        bx(b"av1C", &[0x81, 0x00, 0x0c, 0x00])
    }

    fn colr(kind: &[u8; 4]) -> Vec<u8> {
        bx(b"colr", &cat(&[kind, &[0, 1, 0, 1, 0, 1, 0]]))
    }

    /// The walk of an entry that is the whole file.
    fn walk(e: &[u8]) -> EntryCheck {
        let range = isobmff::Extent {
            offset: 0,
            length: e.len() as u64,
        };
        check(Cursor::new(e), range, &L, &AtomicBool::new(false)).unwrap()
    }

    fn fail(children: &[Vec<u8>]) -> Option<Fail> {
        walk(&entry(b"av01", children)).fail
    }

    #[test]
    fn listed_children_pass() {
        let kids = [
            av1c(),
            colr(b"nclx"),
            bx(b"pasp", &be(&[1, 1])),
            bx(b"btrt", &be(&[0, 0, 0])),
            bx(b"fiel", &[1, 0]),
        ];
        let c = walk(&entry(b"av01", &kids));
        assert!(c.pass(), "{c:?}");
        assert_eq!(c.kind, *b"av01");
        let spans: Vec<(u64, u64)> = c.children.iter().map(|c| (c.offset, c.length)).collect();
        assert_eq!(spans, [(86, 12), (98, 19), (117, 16), (133, 20), (153, 10)]);
        assert_eq!(fail(&[av1c(), colr(b"nclc")]), None);
        assert_eq!(fail(&[]), None);
    }

    #[test]
    fn allow_list_and_at_most_once() {
        assert_eq!(
            fail(&[av1c(), colr(b"nclx"), colr(b"nclx")]),
            Some(Fail::Repeated(*b"colr"))
        );
        assert_eq!(
            fail(&[av1c(), bx(b"hvcC", &[1])]),
            Some(Fail::Repeated(*b"hvcC"))
        );
        // `dvcC` and `dvvC` are two types, each at most once: the source and copy checks
        // decide which of them may be there.
        let dv = |kind: &[u8; 4]| bx(kind, &[0; 24]);
        assert_eq!(fail(&[av1c(), dv(b"dvcC")]), None);
        assert_eq!(fail(&[av1c(), dv(b"dvvC")]), None);
        assert_eq!(fail(&[av1c(), dv(b"dvcC"), dv(b"dvvC")]), None);
        assert_eq!(
            fail(&[av1c(), dv(b"dvvC"), dv(b"dvvC")]),
            Some(Fail::Repeated(*b"dvvC"))
        );
        assert_eq!(
            fail(&[av1c(), dv(b"dvcC"), dv(b"dvcC")]),
            Some(Fail::Repeated(*b"dvcC"))
        );
        assert_eq!(
            fail(&[av1c(), colr(b"prof")]),
            Some(Fail::NotAllowed(*b"colr"))
        );
        assert_eq!(
            fail(&[bx(b"colr", &[0, 0])]),
            Some(Fail::NotAllowed(*b"colr"))
        );
        assert_eq!(
            fail(&[bx(b"fiel", &[2, 1])]),
            Some(Fail::NotAllowed(*b"fiel"))
        );
        for kind in [b"gama", b"uuid", b"lhvC", b"free"] {
            assert_eq!(
                fail(&[av1c(), bx(kind, &[0; 16])]),
                Some(Fail::NotAllowed(*kind))
            );
        }
    }

    #[test]
    fn child_sizes() {
        let child = |size: u32, rest: &[u8]| cat(&[&size.to_be_bytes(), b"btrt", rest]);
        // Size 0 (to the end), size 1 (largesize), below 8, past the end of the entry.
        assert_eq!(fail(&[child(0, &[0; 12])]), Some(Fail::BoxSize));
        assert_eq!(
            fail(&[child(1, &cat(&[&28u64.to_be_bytes(), &[0; 12]]))]),
            Some(Fail::BoxSize)
        );
        assert_eq!(fail(&[child(4, &[0; 12])]), Some(Fail::BoxSize));
        assert_eq!(fail(&[child(21, &[0; 12])]), Some(Fail::BoxSize));
        // The QuickTime terminator after the children (exactly 4 zero bytes) passes; any other
        // tail of 1 to 7 bytes does not.
        let c = walk(&entry(b"av01", &[av1c(), vec![0; 4]]));
        assert_eq!((c.fail, c.children.len()), (None, 1));
        assert_eq!(fail(&[av1c(), vec![0, 0, 0, 1]]), Some(Fail::BoxSize));
        for n in [1, 3, 5, 7] {
            assert_eq!(fail(&[av1c(), vec![0; n]]), Some(Fail::BoxSize));
        }
        // Shorter than the fixed fields.
        let c = walk(&bx(b"av01", &[0; 40]));
        assert_eq!((c.fail, c.children.len()), (Some(Fail::BoxSize), 0));
        // The children before the bad one are listed.
        let c = walk(&entry(b"av01", &[av1c(), child(4, &[])]));
        assert_eq!(c.children.len(), 1);
    }

    /// The layout of an iPhone HEVC entry: `hvcC`, `colr` (`nclx`), then the QuickTime
    /// terminator. The own list and isobmff-rs `children()` both end at `colr`.
    #[test]
    fn iphone_entry_with_terminator() {
        let kids = [bx(b"hvcC", &[1; 23]), colr(b"nclx"), vec![0; 4]];
        let c = walk(&entry(b"hvc1", &kids));
        assert!(c.pass(), "{c:?}");
        let spans: Vec<(u64, u64)> = c.children.iter().map(|c| (c.offset, c.length)).collect();
        assert_eq!(spans, [(86, 31), (117, 19)]);
        let kinds: Vec<[u8; 4]> = c.children.iter().map(|c| c.kind).collect();
        assert_eq!(kinds, [*b"hvcC", *b"colr"]);
    }

    #[test]
    fn a_list_that_differs_fails() {
        // isobmff-rs does not know `zzzz` as a video entry, so it lists from the payload.
        let c = walk(&entry(b"zzzz", &[av1c()]));
        assert_eq!(c.fail, Some(Fail::Differs));
        assert_eq!(c.children.len(), 1);
    }

    #[test]
    fn errors() {
        let e = entry(b"av01", &[av1c()]);
        let at = |offset, length| isobmff::Extent { offset, length };
        let go = AtomicBool::new(false);
        let len = e.len() as u64;
        // Past the file, and not one box.
        assert_eq!(
            check(Cursor::new(&e), at(0, len + 1), &L, &go),
            Err(Error::Malformed)
        );
        assert_eq!(
            check(Cursor::new(&e), at(0, len - 1), &L, &go),
            Err(Error::Malformed)
        );
        assert_eq!(
            check(Cursor::new(&e), at(0, len), &Limits::new(0), &go),
            Err(Error::LimitExceeded)
        );
        assert_eq!(
            check(Cursor::new(&e), at(0, len), &L, &AtomicBool::new(true)),
            Err(Error::Cancelled)
        );
    }

    /// The tables of `n` samples of 1 byte in one chunk at 24.
    fn tables(n: u32) -> [Vec<u8>; 4] {
        [
            fbx(b"stts", 0, &be(&[1, n, 100])),
            fbx(b"stsc", 0, &be(&[1, 1, n, 1])),
            fbx(b"stsz", 0, &be(&[1, n])),
            fbx(b"stco", 0, &be(&[1, 24])),
        ]
    }

    /// A movie with a video track whose entry has `children`, and an audio track.
    fn movie(children: &[Vec<u8>]) -> Vec<u8> {
        let video = trak(1, b"vide", &entry(b"av01", children), &tables(2));
        let audio = trak(2, b"soun", &mp4a(), &tables(1));
        [head(8), moov(&[video, audio])].concat()
    }

    #[test]
    fn every_video_entry_of_a_file() {
        let f = movie(&[av1c(), colr(b"nclx")]);
        let go = AtomicBool::new(false);
        let checks = source(Cursor::new(&f), &L, &go).unwrap();
        assert_eq!(checks.len(), 1);
        assert!(checks[0].pass(), "{checks:?}");
        assert_eq!(checks[0].children.len(), 2);
        let f = movie(&[av1c(), colr(b"rICC")]);
        let checks = source(Cursor::new(&f), &L, &go).unwrap();
        assert_eq!(checks[0].fail, Some(Fail::NotAllowed(*b"colr")));
        // No video track.
        let audio = trak(2, b"soun", &mp4a(), &tables(1));
        let f = [head(8), moov(&[audio])].concat();
        assert_eq!(
            source(Cursor::new(&f), &L, &go),
            Err(Error::Unsupported(Feature::VideoTrackCount))
        );
    }
}
