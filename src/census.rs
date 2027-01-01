//! The sample census (`docs/census.md`): each track's sample count and total sample bytes, read
//! twice from the same file. The crate's own box reader takes them straight from `stsz` or
//! `stz2` (ISO/IEC 14496-12 8.7.3) and from each `trun` of the fragments (8.8.8, a size from the
//! run, else the `tfhd` default, else the `trex` default); the isobmff-rs sample walk
//! (`Track::samples`) counts the samples it gives and adds their lengths. The two must agree. A
//! sample that either reader skips or doubles shows as a difference; a wrong timestamp does not.

use std::collections::HashMap;
use std::io::{Read, Seek};
use std::sync::atomic::AtomicBool;

use crate::boxes::{self, Children, Header};
use crate::rate;
use crate::{Error, Limits};

/// One track's sample count and total sample bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tally {
    /// The `tkhd` track id.
    pub id: u32,
    /// The number of samples.
    pub samples: u64,
    /// The sum of the sample sizes.
    pub bytes: u64,
}

/// The census of a file: one [`Tally`] per `trak`, in file order, from each reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Census {
    /// From the crate's own reader. A `traf` of a track that `moov` does not have adds a tally
    /// after the others, which the walk never has.
    pub own: Vec<Tally>,
    /// From the isobmff-rs sample walk.
    pub walk: Vec<Tally>,
}

impl Census {
    /// Both readers found the same tracks, sample counts and sample bytes.
    pub fn pass(&self) -> bool {
        self.own == self.walk
    }
}

/// The census of the file `src`. A difference between the readers is [`Census::pass`] false,
/// not an error.
///
/// Memory: the tallies, their index and the `trex` defaults (under 100 bytes per track) and what
/// isobmff-rs charges (its `moov` and `moof` copies and 4 KiB walk windows), all within
/// `limits.max_alloc`; sample tables are read in 4 KiB pieces from `src`. The cancel flag is
/// checked at every box and every 4 KiB of a table.
///
/// Errors: [`Error::Malformed`] when the own reader cannot read the file (a box smaller than its
/// header or past its parent, a table whose entries do not fit its box, a `traf` without
/// `tfhd`, a second `moov`, a `trun` without sizes and no default); [`Error::Container`] when
/// isobmff-rs cannot parse it; [`Error::LimitExceeded`]; [`Error::Cancelled`]; [`Error::Io`].
pub fn census<R: Read + Seek>(
    mut src: R,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Census, Error> {
    let mut budget = limits.max_alloc;
    let own = own(&mut src, &mut budget, cancel)?;
    let movie = isobmff::read_movie(&mut src, &boxes::iso_limits(budget), cancel)
        .map_err(boxes::iso_err)?;
    budget = budget
        .checked_sub(movie.stats.alloc)
        .ok_or(Error::LimitExceeded)?;
    let mut walk = Vec::new();
    for t in &movie.tracks {
        let mut tally = Tally {
            id: t.id,
            samples: 0,
            bytes: 0,
        };
        let iso = boxes::iso_limits(budget);
        for s in t.samples(&mut src, &iso, cancel) {
            let s = s.map_err(boxes::iso_err)?;
            tally.samples = tally.samples.checked_add(1).ok_or(Error::Malformed)?;
            tally.bytes = tally
                .bytes
                .checked_add(s.range.length)
                .ok_or(Error::Malformed)?;
        }
        boxes::push(&mut walk, tally, &mut budget)?;
    }
    Ok(Census { own, walk })
}

/// The tallies of the own reader: `moov` first, then every `moof` wherever it is (isobmff-rs
/// reads a `moof` before `moov` too).
fn own<R: Read + Seek>(
    r: &mut R,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<Vec<Tally>, Error> {
    let len = boxes::len(r)?;
    let (mut tracks, mut trex) = (Vec::new(), HashMap::new());
    let mut moov = false;
    let mut top = Children::file(len);
    while let Some(h) = top.next(r, cancel)? {
        if h.kind == *b"moov" {
            if moov {
                return Err(Error::Malformed);
            }
            moov = true;
            read_moov(r, &h, (&mut tracks, &mut trex), budget, cancel)?;
        }
    }
    // The tally of each track id, the first of an id.
    let mut index = HashMap::new();
    for (i, t) in tracks.iter().enumerate() {
        insert(&mut index, t.id, i, budget)?;
    }
    let mut top = Children::file(len);
    while let Some(h) = top.next(r, cancel)? {
        if h.kind == *b"moof" {
            read_moof(r, &h, (&mut tracks, &mut index), &trex, budget, cancel)?;
        }
    }
    Ok(tracks)
}

/// The tracks of `moov` and the `trex` defaults (default sample size by track id) of its `mvex`.
type Moov<'a> = (&'a mut Vec<Tally>, &'a mut HashMap<u32, u32>);

/// `v` under `id`, unless `id` has a value. Charges three entries to `budget`, for the table's
/// spare slots and its growth.
fn insert<V>(map: &mut HashMap<u32, V>, id: u32, v: V, budget: &mut usize) -> Result<(), Error> {
    if !map.contains_key(&id) {
        rate::charge::<(u32, V)>(3, budget)?;
        map.try_reserve(1).map_err(|_| Error::LimitExceeded)?;
        map.insert(id, v);
    }
    Ok(())
}

fn read_moov<R: Read + Seek>(
    r: &mut R,
    moov: &Header,
    (tracks, trex): Moov<'_>,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    let mut c = Children::of(moov);
    while let Some(h) = c.next(r, cancel)? {
        if h.kind == *b"trak" {
            let t = read_trak(r, &h, cancel)?;
            boxes::push(tracks, t, budget)?;
        } else if h.kind == *b"mvex" {
            let mut m = Children::of(&h);
            while let Some(x) = m.next(r, cancel)? {
                if x.kind == *b"trex" {
                    let (id, size) = boxes::trex(r, &x)?;
                    insert(trex, id, size, budget)?;
                }
            }
        }
    }
    Ok(())
}

/// The tally of a `trak` from the first `stsz` or `stz2` of `mdia/minf/stbl` (none: 0 samples).
fn read_trak<R: Read + Seek>(
    r: &mut R,
    trak: &Header,
    cancel: &AtomicBool,
) -> Result<Tally, Error> {
    let tkhd = boxes::child(r, trak, b"tkhd", cancel)?.ok_or(Error::Malformed)?;
    let mut tally = Tally {
        id: boxes::tkhd_id(r, &tkhd)?,
        samples: 0,
        bytes: 0,
    };
    let mut stbl = Some(*trak);
    for kind in [b"mdia", b"minf", b"stbl"] {
        stbl = match stbl {
            Some(h) => boxes::child(r, &h, kind, cancel)?,
            None => None,
        };
    }
    let Some(stbl) = stbl else {
        return Ok(tally);
    };
    let mut c = Children::of(&stbl);
    while let Some(h) = c.next(r, cancel)? {
        let (samples, bytes) = match &h.kind {
            b"stsz" => boxes::stsz(r, &h, cancel)?,
            b"stz2" => boxes::stz2(r, &h, cancel)?,
            _ => continue,
        };
        (tally.samples, tally.bytes) = (samples, bytes);
        break;
    }
    Ok(tally)
}

/// Adds the runs of every `traf` of a `moof` to its track.
fn read_moof<R: Read + Seek>(
    r: &mut R,
    moof: &Header,
    (tracks, index): (&mut Vec<Tally>, &mut HashMap<u32, usize>),
    trex: &HashMap<u32, u32>,
    budget: &mut usize,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    let mut c = Children::of(moof);
    while let Some(traf) = c.next(r, cancel)? {
        if traf.kind != *b"traf" {
            continue;
        }
        let tfhd = boxes::child(r, &traf, b"tfhd", cancel)?.ok_or(Error::Malformed)?;
        let (id, size) = boxes::tfhd(r, &tfhd)?;
        let default = size.or_else(|| trex.get(&id).copied());
        let i = match index.get(&id) {
            Some(&i) => i,
            None => {
                let t = Tally {
                    id,
                    samples: 0,
                    bytes: 0,
                };
                boxes::push(tracks, t, budget)?;
                let i = tracks.len().saturating_sub(1);
                insert(index, id, i, budget)?;
                i
            }
        };
        let mut runs = Children::of(&traf);
        while let Some(h) = runs.next(r, cancel)? {
            if h.kind != *b"trun" {
                continue;
            }
            let (samples, bytes) = boxes::trun(r, &h, default, cancel)?;
            let t = tracks.get_mut(i).ok_or(Error::Malformed)?;
            t.samples = t.samples.checked_add(samples).ok_or(Error::Malformed)?;
            t.bytes = t.bytes.checked_add(bytes).ok_or(Error::Malformed)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::*;
    use std::io::Cursor;

    const L: Limits = Limits::new(64 << 20);

    fn run(f: &[u8], limits: &Limits) -> Result<Census, Error> {
        census(Cursor::new(f), limits, &AtomicBool::new(false))
    }

    fn tally(id: u32, samples: u64, bytes: u64) -> Tally {
        Tally { id, samples, bytes }
    }

    /// A video track (3 samples of 10, 11 and 12 bytes from 24, `stsz`) and an audio track (3
    /// samples of 1, 2 and 3 bytes from 57, 4-bit `stz2`), with `trex` defaults of 4 bytes, then
    /// a `moof` from `moof(moof_start, mdat2_payload_start)` and an `mdat` of 64 bytes.
    fn movie(video_sizes: &[u32], moof: impl Fn(u32, u32) -> Vec<u8>) -> Vec<u8> {
        let n = video_sizes.len() as u32;
        let video = trak(
            1,
            b"vide",
            &entry(b"av01", &[]),
            &[
                fbx(b"stts", 0, &be(&[1, 3, 100])),
                fbx(b"stsc", 0, &be(&[1, 1, 3, 1])),
                fbx(b"stsz", 0, &[be(&[0, n]), be(video_sizes)].concat()),
                fbx(b"stco", 0, &be(&[1, 24])),
            ],
        );
        let audio = trak(
            2,
            b"soun",
            &mp4a(),
            &[
                fbx(b"stts", 0, &be(&[1, 3, 1024])),
                fbx(b"stsc", 0, &be(&[1, 1, 3, 1])),
                fbx(b"stz2", 0, &cat(&[&be(&[4, 3])[..], &[0x12, 0x30]])),
                fbx(b"stco", 0, &be(&[1, 57])),
            ],
        );
        let trex = |id| fbx(b"trex", 0, &be(&[id, 1, 100, 4, 0]));
        let head = head(64);
        let moov = moov(&[video, audio, bx(b"mvex", &[trex(1), trex(2)].concat())]);
        let at = (head.len() + moov.len()) as u32;
        let len = moof(0, 0).len() as u32;
        [head, moov, moof(at, at + len + 8), bx(b"mdat", &[9; 64])].concat()
    }

    /// A `moof`: track 1 runs 2 samples of 5 and 6 bytes (per-sample sizes); track 2 runs 2
    /// samples at its `tfhd` default of 7 bytes, and 1 sample at the `trex` default of 4.
    fn moof(at: u32, data: u32) -> Vec<u8> {
        let off = data.wrapping_sub(at);
        let mfhd = fbx(b"mfhd", 0, &be(&[1]));
        let a = bx(
            b"traf",
            &[
                fbx(b"tfhd", 0x2_0000, &be(&[1])),
                fbx(b"trun", 0x201, &be(&[2, off, 5, 6])),
            ]
            .concat(),
        );
        let b = bx(
            b"traf",
            &[
                fbx(b"tfhd", 0x2_0010, &be(&[2, 7])),
                fbx(b"trun", 0x1, &be(&[2, off + 11])),
            ]
            .concat(),
        );
        let c = bx(
            b"traf",
            &[
                fbx(b"tfhd", 0x2_0000, &be(&[2])),
                fbx(b"trun", 0x1, &be(&[1, off + 25])),
            ]
            .concat(),
        );
        bx(b"moof", &[mfhd, a, b, c].concat())
    }

    #[test]
    fn both_readers_agree() {
        let c = run(&movie(&[10, 11, 12], moof), &L).unwrap();
        assert_eq!(c.own, [tally(1, 5, 44), tally(2, 6, 24)]);
        assert!(c.pass(), "{c:?}");
    }

    #[test]
    fn moof_before_moov() {
        let f = movie(&[10, 11, 12], moof);
        let (at, data) = (16 + 72, f.len() as u32 - 64);
        // Move the moof in front of moov (its data offsets are relative to it).
        let m = moof(0, 0).len();
        let moov = &f[at..f.len() - 72 - m];
        let f = [
            &f[..at],
            &moof(at as u32, data)[..],
            moov,
            &f[f.len() - 72..],
        ]
        .concat();
        let c = run(&f, &L).unwrap();
        assert_eq!(c.own, [tally(1, 5, 44), tally(2, 6, 24)]);
        assert!(c.pass(), "{c:?}");
    }

    #[test]
    fn a_traf_of_no_track_fails() {
        // isobmff-rs keeps the traf of track 9 raw; the own reader counts its sample.
        let f = movie(&[10, 11, 12], |at, data| {
            let t = bx(
                b"traf",
                &[
                    fbx(b"tfhd", 0x2_0010, &be(&[9, 7])),
                    fbx(b"trun", 0x1, &be(&[1, data.wrapping_sub(at)])),
                ]
                .concat(),
            );
            bx(b"moof", &[fbx(b"mfhd", 0, &be(&[1])), t].concat())
        });
        let c = run(&f, &L).unwrap();
        assert_eq!(c.own, [tally(1, 3, 33), tally(2, 3, 6), tally(9, 1, 7)]);
        assert_eq!(c.walk, [tally(1, 3, 33), tally(2, 3, 6)]);
        assert!(!c.pass());
    }

    #[test]
    fn many_trafs_of_no_track_are_counted_in_time() {
        // 60,000 `traf` boxes (1.4 MB), each of another track id. Linear work takes well under a
        // second here.
        let f = movie(&[10, 11, 12], |_, _| {
            let traf = |id| bx(b"traf", &fbx(b"tfhd", 0x2_0000, &be(&[id])));
            bx(b"moof", &(10..60_010).flat_map(traf).collect::<Vec<u8>>())
        });
        let t = std::time::Instant::now();
        let _ = run(&f, &L);
        let t = t.elapsed();
        assert!(t.as_secs() < 2, "{t:?}");
    }

    #[test]
    fn counts_that_do_not_fit_are_malformed() {
        // stsz says 4 samples and holds 3.
        let f = movie(&[10, 11, 12], moof);
        let at = f.windows(4).position(|w| w == b"stsz").unwrap() + 12;
        let mut g = f.clone();
        g[at..at + 4].copy_from_slice(&4u32.to_be_bytes());
        assert_eq!(run(&g, &L), Err(Error::Malformed));
        // A trun says 3 samples and holds sizes for 2.
        let at = f.windows(4).position(|w| w == b"trun").unwrap() + 8;
        let mut g = f;
        g[at..at + 4].copy_from_slice(&3u32.to_be_bytes());
        assert_eq!(run(&g, &L), Err(Error::Malformed));
    }

    #[test]
    fn limits_and_cancel() {
        let f = movie(&[10, 11, 12], moof);
        assert_eq!(run(&f, &Limits::new(0)), Err(Error::LimitExceeded));
        // Room for the own tallies and trex defaults only: isobmff-rs runs out.
        let own = 4 * size_of::<Tally>() + 4 * size_of::<(u32, u32)>();
        assert_eq!(run(&f, &Limits::new(own)), Err(Error::LimitExceeded));
        assert_eq!(
            census(Cursor::new(&f), &L, &AtomicBool::new(true)),
            Err(Error::Cancelled)
        );
        // Not a movie: the own reader finds no tracks, isobmff-rs fails.
        assert_eq!(run(&head(8), &L), Err(Error::Container("no-moov")));
    }
}
