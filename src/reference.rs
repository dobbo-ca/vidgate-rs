//! The source side of the reference path (`docs/reference.md`): one walk of the source video
//! samples through hevc-rs's decoder and the crate's own SEI scan, a second walk of their
//! presentation times that pairs each decoded picture with its rank and its kept decision, the
//! source picture hash over each uncropped picture, and each kept picture cropped and scaled to
//! the copy's size by yuvscale-rs. The copy side, the scores and the checks of the record come
//! with the later steps of the plan.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{self, Read, Seek};
use std::sync::atomic::AtomicBool;

use ::hevc::Decoder;
use isobmff::{Extent, Sample};
use yuvscale::{ChromaLoc, Filter, Frame420, Frame420Mut, Scaler, Spec};

use crate::av1::{hevc_err, read_into, source_checks};
use crate::boxes::{self, Shared};
use crate::hash::{self, Kind, PictureHash, Samples};
use crate::rate::{self, Keep, Order};
use crate::timing::{int, movie};
use crate::tracks::is_video;
use crate::{Check, Error, Feature, Limits, Params, scale, sei};

const TIMING: Error = Error::Unsupported(Feature::Timing);
const SIZE: Error = Error::Unsupported(Feature::Size);
const CHROMA: Error = Error::Unsupported(Feature::ChromaOrDepth);
const COLOUR: Error = Error::Unsupported(Feature::Colour);

/// The entries of the cursor ring ([`Ranks`]).
const RING: usize = 18;

/// What each sample walk may take, in bytes: isobmff-rs's seven table windows of 4 KiB.
const WALK: usize = 32 << 10;

/// The memory parts at the default caps (`docs/reference.md`, Split): source decode, scale, copy
/// decode, SSIMULACRA2, walks and buffers.
const PARTS: [usize; 5] = [352, 32, 160, 200, 96];

/// The parts with the full-resolution opt-in (`short_side_cap: None`).
const PARTS_FULL: [usize; 5] = [352, 8, 512, 640, 192];

/// The memory of the reference path, split between the libraries (each part is that library's
/// `max_alloc`) and the crate's own walks and buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Split {
    pub(crate) source: usize,
    pub(crate) scale: usize,
    pub(crate) copy: usize,
    pub(crate) score: usize,
    pub(crate) walks: usize,
}

impl Split {
    /// The parts of `base` bytes, with the full-resolution column when `full`: each part is
    /// `base * part / total` rounded down, so they add up to at most `base`.
    pub(crate) fn new(base: usize, full: bool) -> Result<Split, Error> {
        let parts = if full { PARTS_FULL } else { PARTS };
        let total: usize = parts.iter().sum();
        let share = |n: usize| -> Result<usize, Error> {
            let whole = (base / total).checked_mul(n).ok_or(Error::LimitExceeded)?;
            let rest = (base % total).checked_mul(n).ok_or(Error::LimitExceeded)?;
            whole.checked_add(rest / total).ok_or(Error::LimitExceeded)
        };
        let [source, scale, copy, score, walks] = parts.map(share);
        Ok(Split {
            source: source?,
            scale: scale?,
            copy: copy?,
            score: score?,
            walks: walks?,
        })
    }
}

/// A kept source frame, cropped and scaled to the copy's size: the reference for the copy's
/// frame of the same kept index.
pub(crate) struct Frame<'a> {
    /// The index among the kept frames, from 0, in presentation order.
    pub(crate) index: u64,
    /// Y, Cb and Cr, rows packed: Y `width` x `height`, Cb and Cr `width.div_ceil(2)` x
    /// `height.div_ceil(2)`.
    pub(crate) planes: [Samples<'a>; 3],
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// The bit depth, 8 or 10.
    pub(crate) depth: u8,
}

/// The source side of the reference path (`docs/reference.md`): the `reference.source_hash`
/// check, and each kept frame given to `sink` in presentation order.
///
/// `target` is `Timing.rate.target` of `timing::check`; with `params.full_frame_rate` every
/// frame is kept. `limits.max_alloc` is the base of the [`Split`] and `limits.max_threads` goes
/// to hevc-rs and yuvscale-rs. `later` is the bytes the later stages take from the
/// walks-and-buffers part.
///
/// The walk pushes each sample to the decoder with its decode index as tag (metadata off, whole
/// pictures) and reads its SEI messages with the crate's own scan; a second walk reads only the
/// presentation times, through the reorder heap and the keep rule of `timing::check`. The `k`-th
/// picture out of the decoder must carry the decode index of presentation rank `k`, and there
/// must be as many pictures as samples. Every picture with a decoded picture hash SEI is checked
/// over the uncropped picture; each kept one is cropped to its conformance window and scaled
/// (Lanczos-3, `scale::size` and `scale::siting`; the scaler always runs). `summary` is
/// `[pictures checked, decode index of the first mismatch in presentation order, or -1]`.
///
/// Memory: hevc-rs and yuvscale-rs get their parts as their own `max_alloc`. The movie, the
/// `hvcC` and the SEI scan, `later`, the scaled reference, the uncropped pulled picture (from
/// the coded size of the `hvcC`), the two sample walks, the reorder heap, the cursor ring and the
/// held hashes are charged to the walks part before the first push; the sample buffer and the SEI
/// scan share what is left. A pulled picture is freed before `sink` gets its scaled frame. The
/// cancel flag is read before each sample and before the flush, and by every library call that
/// takes one.
///
/// Errors, for the source: those of the source checks and the SEI scan of `av1::check`;
/// `Unsupported(Timing)` for a timescale of 0, a reorder deeper than 16 frames, a picture out of
/// presentation order, or other than one picture per sample; `Unsupported(Sei)` for a reserved
/// `hash_type` or a hash past the 1 MiB per-picture cap; `Malformed` for a hash payload of the
/// wrong length, two hashes of one picture and type that differ, a hash outside a picture, or a
/// sample hevc-rs finds invalid; the other hevc-rs errors as `av1::hevc_err` maps them;
/// `Unsupported(Size)` for a picture of another cropped size; `LimitExceeded`, `Cancelled`,
/// `Container` and `Io`. Any error of `sink` ends the walk.
pub(crate) fn source<R: Read + Seek>(
    mut r: R,
    target: Option<(u32, u32)>,
    params: &Params,
    limits: &Limits,
    later: usize,
    cancel: &AtomicBool,
    mut sink: impl FnMut(Frame<'_>) -> Result<(), Error>,
) -> Result<Check, Error> {
    let split = Split::new(limits.max_alloc, params.short_side_cap.is_none())?;
    let mut budget = split.walks;
    let m = movie(&mut r, &mut budget, cancel)?;
    let (src, mut scan, hvcc) =
        source_checks(&mut r, &m, params.short_side_cap, budget, true, cancel)?;
    rate::charge::<u8>(hvcc.capacity().saturating_add(scan.held()), &mut budget)?;
    let video = m
        .tracks
        .iter()
        .find(|t| is_video(t))
        .ok_or(Error::Unsupported(Feature::VideoTrackCount))?;
    if video.timescale == 0 {
        return Err(TIMING);
    }
    let size = (usize_of(src.size.0)?, usize_of(src.size.1)?);
    let cropped = (usize_of(src.cropped.0)?, usize_of(src.cropped.1)?);

    // The buffers allocated before the first push.
    let scaled = Scaled::bytes(size, src.depth)?;
    let coded = (usize_of(src.coded.0)?, usize_of(src.coded.1)?);
    let pulled = Scaled::bytes(coded, src.depth)?;
    fixed(&mut budget, scaled, pulled, later)?;
    let order = Order::new(&mut budget)?;
    let out = Scaled::new(size, src.depth)?;
    let mut held = Vec::new();
    held.try_reserve_exact(sei::HELD)
        .map_err(|_| Error::LimitExceeded)?;

    // The scaler, with its own part.
    let loc = src.vui.chroma_sample_loc_type_top;
    let to = scale::siting(Some(loc))?.unwrap_or(0);
    let spec = Spec {
        src: cropped,
        dst: size,
        depth: u32::from(src.depth),
        filter: Filter::Lanczos3,
        chroma: ChromaLoc::from_h273(loc).ok_or(COLOUR)?,
        dst_chroma: ChromaLoc::from_h273(to).ok_or(COLOUR)?,
    };
    let sl = yuvscale::Limits {
        max_alloc: split.scale,
        max_threads: limits.max_threads,
        ..yuvscale::Limits::default()
    };
    let scaler = Scaler::new(&spec, &sl, cancel).map_err(scale_err)?;

    // The decoder, with its own part.
    let opts = ::hevc::Options {
        metadata: false,
        uncropped: true,
        ..::hevc::Options::default()
    };
    let hl = ::hevc::Limits {
        max_alloc: split.source,
        max_threads: limits.max_threads,
        ..::hevc::Limits::default()
    };
    let mut dec = Decoder::with_hvcc(&hvcc, &opts, &hl).map_err(hevc_err)?;

    // The two sample walks side by side, then the sample buffer and the SEI scan.
    let room = budget;
    let iso = boxes::iso_limits(WALK);
    let cell = RefCell::new(r);
    let keep = Keep::new(i128::from(video.timescale), target, params.full_frame_rate);
    let times = video.samples(Shared(&cell), &iso, cancel).map(pts);
    let mut walk = Walk {
        ranks: Ranks::new(times, order, keep)?,
        held,
        scale: Scale {
            scaler,
            limits: sl,
            out,
            size,
            cropped,
            depth: src.depth,
        },
        pulled: 0,
        kept: 0,
        checked: 0,
        mismatch: None,
    };
    let mut sr = Shared(&cell);
    let mut sample = Vec::new();
    let mut count = 0u64;
    for (i, s) in (0u64..).zip(video.samples(Shared(&cell), &iso, cancel)) {
        let s = s.map_err(boxes::iso_err)?;
        boxes::check(cancel)?;
        count = i.saturating_add(1);
        let free = room.saturating_sub(scan.held());
        read_into(&mut sr, s.range, &mut sample, free)?;
        let at = Extent {
            offset: 0,
            length: s.range.length,
        };
        let mut bytes = io::Cursor::new(sample.as_slice());
        let used = sample.capacity();
        let msgs = scan.sample(&mut bytes, at, used, room, cancel)?;
        if let Some(h) = hash_of(&msgs)? {
            if walk.held.len() >= sei::HELD {
                return Err(TIMING);
            }
            walk.held.push((i, h));
        }
        drop(msgs);
        dec.push(&sample, i, cancel).map_err(hevc_err)?;
        walk.drain(&mut dec, pulled, cancel, &mut sink)?;
    }
    // `flush` takes no cancel flag.
    boxes::check(cancel)?;
    dec.flush().map_err(hevc_err)?;
    walk.drain(&mut dec, pulled, cancel, &mut sink)?;
    if walk.pulled != count {
        return Err(TIMING);
    }
    Ok(Check {
        ran: true,
        pass: walk.mismatch.is_none(),
        summary: [int(walk.checked), walk.mismatch.map_or(-1, int)],
    })
}

/// The presentation time of a sample: an i64 plus an i32 in i128, no overflow.
fn pts(s: Result<Sample, isobmff::Error>) -> Result<i128, Error> {
    let s = s.map_err(boxes::iso_err)?;
    Ok(i128::from(s.dts) + i128::from(s.cto))
}

fn usize_of(v: u32) -> Result<usize, Error> {
    usize::try_from(v).map_err(|_| SIZE)
}

/// Charges to `budget` (the walks part) the buffers allocated before the first push, besides
/// the reorder heap: `later` bytes for the later stages, the scaled reference of `scaled` bytes,
/// the uncropped pulled picture of `pulled` bytes, the two sample walks, the cursor ring and the
/// held hashes. Too little is `LimitExceeded`.
fn fixed(budget: &mut usize, scaled: usize, pulled: usize, later: usize) -> Result<(), Error> {
    rate::charge::<u8>(later, budget)?;
    rate::charge::<u8>(scaled, budget)?;
    rate::charge::<u8>(pulled, budget)?;
    rate::charge::<[u8; WALK]>(2, budget)?;
    rate::charge::<(u64, bool)>(RING, budget)?;
    rate::charge::<(u64, Hashes)>(sei::HELD, budget)
}

/// The decoded picture hashes of one picture, at most one of each type: MD5, CRC, checksum.
type Hashes = [Option<PictureHash>; 3];

/// The decoded picture hashes of a picture's SEI messages, parsed. H.265 allows messages of
/// different types, and repeats, on one picture; two of one type that differ are `Malformed`.
fn hash_of(msgs: &[sei::Message]) -> Result<Option<Hashes>, Error> {
    let mut all: Hashes = [None; 3];
    for m in msgs.iter().filter(|m| m.ty == sei::HASH) {
        let h = hash::parse(&m.payload)?;
        let [md5, crc, sum] = &mut all;
        let slot = match h.kind {
            Kind::Md5 => md5,
            Kind::Crc => crc,
            Kind::Checksum => sum,
        };
        if slot.is_some_and(|old| old != h) {
            return Err(Error::Malformed);
        }
        *slot = Some(h);
    }
    Ok(all.iter().any(Option::is_some).then_some(all))
}

/// The decode walk's state between pictures.
struct Walk<I> {
    ranks: Ranks<I>,
    /// The hashes of the samples pushed and not yet pulled, by decode index.
    held: Vec<(u64, Hashes)>,
    scale: Scale,
    /// Pictures pulled, kept frames given and pictures checked.
    pulled: u64,
    kept: u64,
    checked: u64,
    /// The decode index of the first picture whose hash did not match.
    mismatch: Option<u64>,
}

impl<I: Iterator<Item = Result<i128, Error>>> Walk<I> {
    /// Takes every picture the decoder has output. `room`: the bytes one picture may take.
    fn drain(
        &mut self,
        dec: &mut Decoder,
        room: usize,
        cancel: &AtomicBool,
        sink: &mut impl FnMut(Frame<'_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        while let Some((tag, pic)) = dec.pull() {
            self.picture(tag, pic, room, cancel, sink)?;
        }
        Ok(())
    }

    /// The next picture: paired with its rank, checked against its hash, and if kept, scaled and
    /// given to `sink` after the picture itself is freed.
    fn picture(
        &mut self,
        tag: u64,
        pic: ::hevc::Picture,
        room: usize,
        cancel: &AtomicBool,
        sink: &mut impl FnMut(Frame<'_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let kept = self.ranks.pair(tag)?;
        self.pulled = self.pulled.saturating_add(1);
        if picture_bytes(&pic)? > room {
            return Err(Error::LimitExceeded);
        }
        if let Some(at) = self.held.iter().position(|&(t, _)| t == tag) {
            let (_, h) = self.held.swap_remove(at);
            self.checked = self.checked.saturating_add(1);
            if !picture_hash(&pic, &h, cancel)? && self.mismatch.is_none() {
                self.mismatch = Some(tag);
            }
        }
        if kept {
            let frame = self.scale.frame(&pic, self.kept, cancel)?;
            drop(pic);
            sink(frame)?;
            self.kept = self.kept.saturating_add(1);
        }
        Ok(())
    }
}

/// The presentation ranks of the source samples: per rank, the decode index of its sample and
/// whether the frame is kept, from the reorder heap and the keep rule as `timing::check` builds
/// them. The keep rule decides a rank when the next one leaves the heap.
struct Ranks<I> {
    pts: I,
    order: Order,
    keep: Keep,
    /// The decode index of the rank out of the heap that `keep` has not decided yet.
    undecided: Option<u64>,
    /// Decided ranks not yet paired. A rank is decided when a picture needs it, so this holds
    /// at most one; the [`RING`] entries are the bound of `docs/reference.md`.
    ring: VecDeque<(u64, bool)>,
    done: bool,
}

impl<I: Iterator<Item = Result<i128, Error>>> Ranks<I> {
    /// The ranks of the presentation times `pts`, given in decode order. The ring is charged by
    /// the caller ([`fixed`]).
    fn new(pts: I, order: Order, keep: Keep) -> Result<Self, Error> {
        let mut ring = VecDeque::new();
        ring.try_reserve_exact(RING)
            .map_err(|_| Error::LimitExceeded)?;
        Ok(Ranks {
            pts,
            order,
            keep,
            undecided: None,
            ring,
            done: false,
        })
    }

    /// The next rank, `(decode index, kept)`; `None` after the last.
    fn next(&mut self) -> Result<Option<(u64, bool)>, Error> {
        while self.ring.is_empty() && !self.done {
            match self.pts.next() {
                Some(p) => {
                    if let Some((q, i)) = self.order.push_indexed(p?)? {
                        self.release(q, i);
                    }
                }
                None => match self.order.pop_indexed() {
                    Some((q, i)) => self.release(q, i),
                    None => {
                        self.done = true;
                        if let Some((_, kept)) = self.keep.finish() {
                            self.decide(kept);
                        }
                    }
                },
            }
        }
        Ok(self.ring.pop_front())
    }

    /// A rank out of the heap; `keep` decides the rank before it.
    fn release(&mut self, q: i128, i: u64) {
        if let Some((_, kept)) = self.keep.push(q) {
            self.decide(kept);
        }
        self.undecided = Some(i);
    }

    fn decide(&mut self, kept: bool) {
        if let Some(i) = self.undecided.take() {
            self.ring.push_back((i, kept));
        }
    }

    /// Pairs the next picture out of the decoder with the next rank: whether it is kept. A tag
    /// other than the rank's decode index, or a picture past the last rank, is
    /// `Unsupported(Timing)`.
    fn pair(&mut self, tag: u64) -> Result<bool, Error> {
        match self.next()? {
            Some((i, kept)) if i == tag => Ok(kept),
            _ => Err(TIMING),
        }
    }
}

/// Crops and scales the kept pictures into one buffer.
struct Scale {
    scaler: Scaler,
    limits: yuvscale::Limits,
    out: Scaled,
    /// The copy's size and the source's cropped size, in luma samples.
    size: (usize, usize),
    cropped: (usize, usize),
    depth: u8,
}

impl Scale {
    /// `pic` cropped to its conformance window and scaled, as kept frame `index`.
    fn frame(
        &mut self,
        pic: &::hevc::Picture,
        index: u64,
        cancel: &AtomicBool,
    ) -> Result<Frame<'_>, Error> {
        let info = &pic.info;
        if (usize_of(info.width)?, usize_of(info.height)?) != self.cropped {
            return Err(SIZE);
        }
        let [y, cb, cr] = hash_planes(pic)?;
        let win = info.conformance_window;
        let (scaler, limits) = (&mut self.scaler, &self.limits);
        let done = match (y.samples, cb.samples, cr.samples, &mut self.out) {
            (Samples::U8(a), Samples::U8(b), Samples::U8(c), Scaled::U8(d)) => {
                let src = input([(a, y), (b, cb), (c, cr)], win, self.cropped)?;
                let mut dst = output(d, self.size)?;
                scaler.scale(&mut dst, &src, limits, cancel)
            }
            (Samples::U16(a), Samples::U16(b), Samples::U16(c), Scaled::U16(d)) => {
                let src = input([(a, y), (b, cb), (c, cr)], win, self.cropped)?;
                let mut dst = output(d, self.size)?;
                scaler.scale(&mut dst, &src, limits, cancel)
            }
            _ => return Err(CHROMA),
        };
        done.map_err(scale_err)?;
        let planes = match &self.out {
            Scaled::U8(v) => split(v, self.size)?.map(Samples::U8),
            Scaled::U16(v) => split(v, self.size)?.map(Samples::U16),
        };
        Ok(Frame {
            index,
            planes,
            width: self.size.0,
            height: self.size.1,
            depth: self.depth,
        })
    }
}

/// The scaled reference: Y, Cb and Cr packed one after another, at the source depth.
enum Scaled {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl Scaled {
    /// The bytes of a scaled reference of `size` luma samples at `depth`.
    fn bytes(size: (usize, usize), depth: u8) -> Result<usize, Error> {
        let n = samples(size)?;
        let wide = if depth == 8 { 1 } else { 2 };
        n.checked_mul(wide).ok_or(Error::LimitExceeded)
    }

    /// A zeroed scaled reference; its bytes are charged by the caller ([`fixed`]).
    fn new(size: (usize, usize), depth: u8) -> Result<Scaled, Error> {
        let n = samples(size)?;
        Ok(if depth == 8 {
            Scaled::U8(zeroed(n)?)
        } else {
            Scaled::U16(zeroed(n)?)
        })
    }
}

fn zeroed<T: Copy + Default>(n: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::LimitExceeded)?;
    v.resize(n, T::default());
    Ok(v)
}

/// The samples of the luma plane and of one chroma plane of a 4:2:0 frame of `(w, h)` luma
/// samples.
fn plane_sizes((w, h): (usize, usize)) -> Result<(usize, usize), Error> {
    let luma = w.checked_mul(h).ok_or(SIZE)?;
    let chroma = w.div_ceil(2).checked_mul(h.div_ceil(2)).ok_or(SIZE)?;
    Ok((luma, chroma))
}

/// The samples of a packed 4:2:0 frame of `size` luma samples.
fn samples(size: (usize, usize)) -> Result<usize, Error> {
    let (luma, chroma) = plane_sizes(size)?;
    let both = chroma.checked_mul(2).ok_or(SIZE)?;
    both.checked_add(luma).ok_or(SIZE)
}

/// The Y, Cb and Cr planes of a packed 4:2:0 frame of `size` luma samples.
fn split<S>(v: &[S], size: (usize, usize)) -> Result<[&[S]; 3], Error> {
    let (luma, chroma) = plane_sizes(size)?;
    let (y, rest) = v.split_at_checked(luma).ok_or(SIZE)?;
    let (cb, cr) = rest.split_at_checked(chroma).ok_or(SIZE)?;
    Ok([y, cb, cr])
}

/// [`split`], as the frame yuvscale-rs writes.
fn output<S: yuvscale::Sample>(
    v: &mut [S],
    size: (usize, usize),
) -> Result<Frame420Mut<'_, S>, Error> {
    let (luma, chroma) = plane_sizes(size)?;
    let (y, rest) = v.split_at_mut_checked(luma).ok_or(SIZE)?;
    let (cb, cr) = rest.split_at_mut_checked(chroma).ok_or(SIZE)?;
    let (w, h) = size;
    let cw = w.div_ceil(2);
    Ok(Frame420Mut {
        planes: [y, cb, cr],
        strides: [w, cw, cw],
        w,
        h,
    })
}

/// The conformance window of a decoded picture as the frame yuvscale-rs reads, `crop` luma
/// samples: an offset into each plane, not a copy.
fn input<'a, S: yuvscale::Sample>(
    planes: [(&'a [S], hash::Plane<'_>); 3],
    win: [u32; 4],
    crop: (usize, usize),
) -> Result<Frame420<'a, S>, Error> {
    let mut out: [&[S]; 3] = [&[]; 3];
    for ((o, (data, p)), shift) in out.iter_mut().zip(planes).zip([0, 1, 1]) {
        let start = crop_start(win, shift, p.stride, p.height)?;
        *o = data.get(start..).ok_or(SIZE)?;
    }
    Ok(Frame420 {
        planes: out,
        strides: planes.map(|(_, p)| p.stride),
        w: crop.0,
        h: crop.1,
    })
}

/// The first sample of the conformance window `win` (`[left, right, top, bottom]` in luma
/// samples) in a plane of `rows` rows of `stride` samples, `shift` 0 for luma and 1 for chroma.
/// A window that leaves no sample is `Unsupported(Size)`.
fn crop_start(win: [u32; 4], shift: u32, stride: usize, rows: usize) -> Result<usize, Error> {
    let [left, right, top, bottom] = win.map(|v| usize_of(v >> shift));
    let (left, right, top, bottom) = (left?, right?, top?, bottom?);
    if left.saturating_add(right) >= stride || top.saturating_add(bottom) >= rows {
        return Err(SIZE);
    }
    let start = top.checked_mul(stride).ok_or(SIZE)?;
    start.checked_add(left).ok_or(SIZE)
}

/// The planes of a decoded picture, each at its component's depth; a picture that is not 4:2:0
/// is `Unsupported(ChromaOrDepth)`.
fn hash_planes(pic: &::hevc::Picture) -> Result<[hash::Plane<'_>; 3], Error> {
    let [y, cb, cr] = pic.planes.as_slice() else {
        return Err(CHROMA);
    };
    let (luma, chroma) = (pic.info.bit_depth_luma, pic.info.bit_depth_chroma);
    Ok([plane(y, luma)?, plane(cb, chroma)?, plane(cr, chroma)?])
}

fn plane(p: &::hevc::Plane, depth: u8) -> Result<hash::Plane<'_>, Error> {
    let width = usize_of(p.width)?;
    let samples = match &p.samples {
        ::hevc::Samples::U8(v) => Samples::U8(v),
        ::hevc::Samples::U16(v) => Samples::U16(v),
    };
    Ok(hash::Plane {
        samples,
        width,
        height: usize_of(p.height)?,
        stride: width,
        depth,
    })
}

/// Whether the uncropped picture `pic` matches every one of its decoded picture hashes `hashes`
/// (H.265 D.3.20).
fn picture_hash(
    pic: &::hevc::Picture,
    hashes: &Hashes,
    cancel: &AtomicBool,
) -> Result<bool, Error> {
    let planes = hash_planes(pic)?;
    for h in hashes.iter().flatten() {
        if !hash::check(h, &planes, cancel)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The bytes of a decoded picture's samples.
fn picture_bytes(pic: &::hevc::Picture) -> Result<usize, Error> {
    let mut n = 0usize;
    for p in &pic.planes {
        let b = match &p.samples {
            ::hevc::Samples::U8(v) => Some(v.capacity()),
            ::hevc::Samples::U16(v) => v.capacity().checked_mul(2),
        };
        let b = b.ok_or(Error::LimitExceeded)?;
        n = n.checked_add(b).ok_or(Error::LimitExceeded)?;
    }
    Ok(n)
}

/// A yuvscale-rs error as a crate error.
fn scale_err(e: yuvscale::Error) -> Error {
    use yuvscale::Error as E;
    match e {
        E::AllocLimit { .. } | E::OutOfMemory => Error::LimitExceeded,
        E::Cancelled => Error::Cancelled,
        E::Invalid(_) | E::Upscale | E::PixelLimit { .. } => SIZE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::build::{be, entry, fbx, frag, head, moov, mvex, trak};
    use crate::colour::Converter;
    use crate::md5::Md5;
    use crate::ssimulacra2::alloc_bytes;

    static GO: AtomicBool = AtomicBool::new(false);

    #[test]
    fn split_parts() {
        let parts = |s: Split| [s.source, s.scale, s.copy, s.score, s.walks];
        assert_eq!(parts(Split::new(840, false).unwrap()), PARTS);
        assert_eq!(parts(Split::new(1704, true).unwrap()), PARTS_FULL);
        for full in [false, true] {
            let want = if full { PARTS_FULL } else { PARTS };
            let total: u128 = want.iter().map(|&p| p as u128).sum();
            for base in [0, 1, 839, 841, 1703, 64 << 20, 1 << 30, usize::MAX] {
                let got = parts(Split::new(base, full).unwrap());
                let exact = want.map(|p| (base as u128 * p as u128 / total) as usize);
                assert_eq!(got, exact, "{base} {full}");
                let sum: u128 = got.iter().map(|&p| p as u128).sum();
                assert!(sum <= base as u128);
            }
        }
    }

    fn ranked(
        pts: &[i128],
        target: Option<(u32, u32)>,
        all: bool,
    ) -> Ranks<impl Iterator<Item = Result<i128, Error>> + '_> {
        let mut budget = usize::MAX;
        let order = Order::new(&mut budget).unwrap();
        let keep = Keep::new(600, target, all);
        let pts = pts.iter().map(|&p| Ok(p));
        Ranks::new(pts, order, keep).unwrap()
    }

    /// Every rank of `pts`, given in decode order, at 600 ticks per second.
    fn ranks(pts: &[i128], target: Option<(u32, u32)>, all: bool) -> Vec<(u64, bool)> {
        let mut r = ranked(pts, target, all);
        std::iter::from_fn(|| r.next().unwrap()).collect()
    }

    #[test]
    fn ranks_follow_presentation_order_and_keep() {
        // 120 frames at 60 per second, two B-frames between anchors, in decode order.
        let pts: Vec<i128> = (0..30)
            .flat_map(|g| [0, 3, 1, 2].map(|k| (4 * g + k) * 10))
            .collect();
        let plan = rate::plan(pts.iter().copied(), 600, false).unwrap();
        assert_eq!(plan.target, Some((30, 1)));
        let got = ranks(&pts, plan.target, false);
        let mut order: Vec<u64> = (0..120).collect();
        order.sort_by_key(|&i| pts[i as usize]);
        let indices: Vec<u64> = got.iter().map(|&(i, _)| i).collect();
        let kept: Vec<bool> = got.iter().map(|&(_, k)| k).collect();
        assert_eq!(indices, order);
        assert_eq!(kept, plan.kept);
        assert_eq!(kept.iter().filter(|&&k| k).count(), 60);
        // The full-frame-rate opt-in keeps every frame; no sample, no rank.
        assert!(ranks(&pts, None, true).iter().all(|&(_, k)| k));
        assert!(ranks(&[], None, false).is_empty());
    }

    #[test]
    fn pairing() {
        // Presentation order is decode indices 0, 2, 1, 3.
        let pts = [0, 20, 10, 30];
        let mut r = ranked(&pts, None, false);
        for tag in [0, 2, 1, 3] {
            assert_eq!(r.pair(tag), Ok(true));
        }
        // A picture past the last rank.
        assert_eq!(r.pair(4), Err(TIMING));
        // Pictures in decode order instead.
        let mut r = ranked(&pts, None, false);
        assert_eq!(r.pair(0), Ok(true));
        assert_eq!(r.pair(1), Err(TIMING));
        // Equal times rank in decode order (the second is closer than 1/60 s, so dropped);
        // pictures in another order are refused.
        let same = [0, 0];
        let mut r = ranked(&same, None, false);
        assert_eq!((r.pair(0), r.pair(1)), (Ok(true), Ok(false)));
        let mut r = ranked(&same, None, false);
        assert_eq!(r.pair(1), Err(TIMING));
        // A time outside i64.
        let far = [i128::from(i64::MAX) + 1];
        let mut r = ranked(&far, None, false);
        assert_eq!(r.pair(0), Err(TIMING));
    }

    #[test]
    fn crop_offsets() {
        // Coded 64 x 64, window [2, 6, 4, 8] in luma samples.
        let win = [2, 6, 4, 8];
        assert_eq!(crop_start(win, 0, 64, 64), Ok(4 * 64 + 2));
        assert_eq!(crop_start(win, 1, 32, 32), Ok(2 * 32 + 1));
        assert_eq!(crop_start([0; 4], 1, 32, 32), Ok(0));
        // Windows that leave no column or no row.
        assert_eq!(crop_start([32, 32, 0, 0], 0, 64, 64), Err(SIZE));
        assert_eq!(crop_start([0, 0, 60, 4], 0, 64, 64), Err(SIZE));
        assert_eq!(crop_start([u32::MAX, 0, 0, 0], 0, 64, 64), Err(SIZE));
    }

    #[test]
    fn own_buffers_before_push() {
        let scaled = Scaled::bytes((640, 360), 8).unwrap();
        assert_eq!(scaled, 640 * 360 * 3 / 2);
        // Odd sizes round the chroma up; 10 bits take two bytes a sample.
        assert_eq!(Scaled::bytes((5, 3), 10), Ok(2 * (15 + 2 * 3 * 2)));
        let pulled = 4000;
        let ring = RING * size_of::<(u64, bool)>();
        let held = sei::HELD * size_of::<(u64, Hashes)>();
        let walks = 2 * WALK;
        let need = scaled + pulled + 100 + ring + held + walks;
        let mut budget = need;
        assert_eq!(fixed(&mut budget, scaled, pulled, 100), Ok(()));
        assert_eq!(budget, 0);
        let mut budget = need - 1;
        assert_eq!(
            fixed(&mut budget, scaled, pulled, 100),
            Err(Error::LimitExceeded)
        );
    }

    /// The CPB of H.265 Level 5.1, High tier (Table A.6, with the CpbNalFactor of Main 10).
    const CPB: usize = 160_000 * 1100 / 8;

    /// The buffers before the first push for a 10-bit source at the memory of the budget table, in
    /// bytes, and the whole MiB they leave the sample buffer, the SEI scan and the sample tables.
    /// It is enough for a coded picture of the whole Level 5.1 High tier CPB and 7 MiB more.
    /// 2696x1080 is the widest copy the SSIMULACRA2 part holds; its source is coded with the most
    /// samples of Level 5.1 (cropped, so the coded shape does not matter).
    #[test]
    fn level_5_1_fits_the_budget_table() {
        // The converter's tables are the largest for HLG, which has two.
        let hlg = Converter::new(9, 18, false, 10, &Limits::new(usize::MAX)).unwrap();
        assert_eq!(hlg.bytes(), 524_296);
        for (full, coded, size, total, need, least) in [
            (false, (3840, 2160), (1920, 1080), 840, 56_591_496, 41),
            (false, (4096, 2160), (2048, 1080), 840, 60_323_976, 38),
            (false, (3840, 1600), (2592, 1080), 840, 61_026_696, 37),
            (false, (1600, 3840), (1080, 2592), 840, 61_026_696, 37),
            (false, (4096, 2176), (2696, 1080), 840, 71_018_184, 28),
            (true, (3840, 2160), (3840, 2160), 1704, 149_903_496, 48),
            (true, (4096, 2160), (4096, 2160), 1704, 159_856_776, 39),
            (true, (8192, 1088), (8192, 1088), 1704, 161_036_424, 38),
        ] {
            let split = Split::new(total << 20, full).unwrap();
            let walks = if full { 192 } else { 96 };
            assert_eq!(split.walks, walks << 20);
            let mut budget = split.walks;
            // Two RGB16 frames of `6 * W * H` bytes, the 80 000-byte histogram and the
            // converter's tables.
            let later = 12 * size.0 * size.1 + 80_000 + hlg.bytes();
            let scaled = Scaled::bytes(size, 10).unwrap();
            let pulled = Scaled::bytes(coded, 10).unwrap();
            assert_eq!(later + scaled + pulled, need, "{coded:?}");
            // The copy's decoded frame takes the room of the pulled picture.
            assert!(scaled <= pulled, "{coded:?}");
            fixed(&mut budget, scaled, pulled, later).unwrap();
            Order::new(&mut budget).unwrap();
            assert_eq!(budget >> 20, least, "{coded:?}");
            assert!(budget >= CPB + (7 << 20), "{coded:?}");
        }
    }

    /// A walk over tables and a `trun` that each fill isobmff-rs's window of 4 KiB fits [`WALK`];
    /// six windows are too few for it.
    #[test]
    fn a_walk_of_long_tables_fits_its_share() {
        const N: u32 = 2000;
        let table = |kind: &[u8; 4], head: &[u32], row: &dyn Fn(u32) -> Vec<u32>| {
            let rows: Vec<u32> = (1..=N).flat_map(row).collect();
            fbx(kind, 0, &[be(head), be(&rows)].concat())
        };
        let tables = [
            table(b"stts", &[N], &|_| vec![1, 10]),
            table(b"ctts", &[N], &|_| vec![1, 10]),
            table(b"stsc", &[N], &|i| vec![i, 1, 1]),
            table(b"stsz", &[0, N], &|_| vec![1]),
            table(b"co64", &[N], &|_| vec![0, 24]),
            table(b"stss", &[N], &|i| vec![i]),
        ];
        let video = trak(1, b"vide", &entry(b"hvc1", &[]), &tables);
        let recs: Vec<u32> = (0..N).flat_map(|_| [10, 1]).collect();
        let tail = frag(1, 20_000, 0x300, &recs, N);
        let file = [head(8), moov(&[video, mvex(&[1])]), tail].concat();
        let mut budget = 1 << 20;
        let m = movie(&mut io::Cursor::new(&file), &mut budget, &GO).unwrap();
        let count = |share: usize| {
            let iso = boxes::iso_limits(share);
            let walk = m.tracks[0].samples(io::Cursor::new(&file), &iso, &GO);
            walk.map(|s| s.map_err(boxes::iso_err))
                .try_fold(0, |n, s| s.map(|_| n + 1))
        };
        assert_eq!(count(WALK), Ok(2 * N));
        assert_eq!(count(6 * 4096), Err(Error::LimitExceeded));
    }

    /// The SSIMULACRA2 part holds the copy of a 3840x1600 source, landscape and portrait; the
    /// widest copy of 1080 lines it holds is 2696 (H.265 and the scale rule give even sides).
    #[test]
    fn wide_copies_fit_the_score_part() {
        let part = PARTS[3] << 20;
        for (size, bytes) in [
            ((2592, 1080), 201_616_128),
            ((1080, 2592), 201_579_840),
            ((2696, 1080), 209_705_664),
            ((1080, 2696), 209_666_880),
        ] {
            assert_eq!(alloc_bytes(size.0, size.1), Some(bytes), "{size:?}");
            assert!(bytes <= part, "{size:?}");
        }
        assert!(alloc_bytes(2698, 1080).unwrap() > part);
        assert!(alloc_bytes(1080, 2698).unwrap() > part);
        // Full resolution: a picture of the most samples of Level 5.1.
        assert!(alloc_bytes(8192, 1088).unwrap() <= PARTS_FULL[3] << 20);
    }

    /// The scale part holds the largest buffers of a Level 5.1 source: at the default caps a long
    /// source scaled by a few lines, at full resolution a chroma siting change of both axes.
    #[test]
    fn long_sources_fit_the_scale_part() {
        let new = |src, dst, chroma, mib: usize| {
            let spec = Spec {
                src,
                dst,
                depth: 10,
                filter: Filter::Lanczos3,
                chroma,
                dst_chroma: ChromaLoc::Left,
            };
            let limits = yuvscale::Limits {
                max_alloc: mib << 20,
                ..yuvscale::Limits::default()
            };
            Scaler::new(&spec, &limits, &GO)
                .map(drop)
                .map_err(scale_err)
        };
        let (long, copy) = ((8440, 1056), (8424, 1054));
        assert_eq!(new(long, copy, ChromaLoc::Left, PARTS[1]), Ok(()));
        assert_eq!(
            new(long, copy, ChromaLoc::Left, 17),
            Err(Error::LimitExceeded)
        );
        let top = ChromaLoc::from_h273(3).unwrap();
        assert_eq!(new(long, long, top, PARTS_FULL[1]), Ok(()));
        assert_eq!(new(long, long, top, 4), Err(Error::LimitExceeded));
    }

    /// The most bytes hevc-rs charges for pictures of `w` x `h` coded samples: `d` is
    /// `sps_max_dec_pic_buffering_minus1 + 1`, `r` is `sps_max_num_reorder_pics` and `bytes` the
    /// bytes of a luma and of a chroma output sample (`docs/reference.md`, Memory). The coded data
    /// of the current picture comes on top.
    fn decoder_need((w, h): (usize, usize), (d, r): (usize, usize), bytes: [usize; 2]) -> usize {
        let blocks = |n: usize| w.div_ceil(n) * h.div_ceil(n);
        // The planes (two bytes a sample) and the motion field (20 bytes per 16x16 block).
        let picture = 3 * w * h + 20 * blocks(16);
        // Per 4x4 cell six byte grids, the prediction flags and the motion; the z-scan table per
        // 4x4 cell of whole 64x64 CTBs; the slice index, SAO and scan tables per 16x16 CTB.
        let grids = 17 * blocks(4) + 4 * 256 * blocks(64) + 56 * blocks(16);
        // An output copy, or for the current picture the luma copy of SAO, if that is larger.
        let copy = w * h * bytes[0] + w * h / 2 * bytes[1];
        (d - 1) * picture + r * copy + picture + grids + copy.max(2 * w * h)
    }

    /// The source decode part holds the most pictures Levels 5.1 and 5.2 allow at 4K and 10 bits
    /// (MaxDpbSize 6, H.265 A.4.2), with a coded picture of the whole Level 5.1 High tier CPB.
    /// The 16 pictures of Level 6 do not fit.
    #[test]
    fn four_k_fits_the_source_part() {
        let part = PARTS[0] << 20;
        assert_eq!(PARTS[0], PARTS_FULL[0]);
        for (size, need) in [
            ((3840, 2160), 315_202_560),
            ((4096, 2160), 336_216_064),
            ((4096, 2176), 338_690_048),
        ] {
            assert_eq!(decoder_need(size, (6, 5), [2, 2]), need, "{size:?}");
            assert!(need + CPB + (1 << 20) <= part, "{size:?}");
            assert!(decoder_need(size, (16, 15), [2, 2]) > 2 * part, "{size:?}");
        }
        // Smaller pictures may keep more of them: 8, 12 and 16 (A.4.2). The largest of each, and
        // for 6 also the largest with the 32x32 CTBs Level 5 asks for.
        for (size, d) in [
            ((1432, 6224), 6),
            ((1256, 7096), 6),
            ((792, 8440), 8),
            ((528, 8440), 12),
            ((264, 8440), 16),
        ] {
            let need = decoder_need(size, (d, d - 1), [2, 2]);
            assert!(need + CPB + (1 << 20) <= part, "{size:?}");
        }
    }

    #[test]
    fn hash_of_a_picture() {
        const SEI: Error = Error::Unsupported(Feature::Sei);
        let m = |ty: u32, payload: &[u8]| sei::Message {
            ty,
            payload: payload.to_vec(),
        };
        let a: Vec<u8> = std::iter::once(0).chain([7; 48]).collect();
        let b: Vec<u8> = std::iter::once(0).chain([8; 48]).collect();
        assert_eq!(hash_of(&[m(5, &[1])]), Ok(None));
        let one = hash_of(&[m(5, &[1]), m(132, &a)]).unwrap().unwrap();
        assert_eq!(one, [Some(hash::parse(&a).unwrap()), None, None]);
        // The same hash twice is one hash; two of one type that differ are Malformed.
        assert_eq!(hash_of(&[m(132, &a), m(132, &a)]), Ok(Some(one)));
        assert_eq!(hash_of(&[m(132, &a), m(132, &b)]), Err(Error::Malformed));
        // Two types: both are kept.
        let crc = [1, 0, 1, 0, 2, 0, 3];
        let two = hash_of(&[m(132, &crc), m(132, &a)]).unwrap().unwrap();
        assert_eq!((two[0], two[2]), (one[0], None));
        assert_eq!(two[1], Some(hash::parse(&crc).unwrap()));
        // One component (a 4:0:0 payload), and a reserved hash_type, also beside a good hash.
        assert_eq!(hash_of(&[m(132, &[0; 17])]), Err(Error::Malformed));
        assert_eq!(hash_of(&[m(132, &a), m(132, &[3; 49])]), Err(SEI));
    }

    /// An 8-bit 4:2:0 picture of `(w, h)` coded samples with the window `win`, a pattern.
    fn picture((w, h): (u32, u32), win: [u32; 4]) -> ::hevc::Picture {
        let (cw, ch) = (w / 2, h / 2);
        let plane = |pw: u32, ph: u32, seed: u32| {
            let v = (0..pw * ph).map(|i| (i * 37 + seed) as u8).collect();
            ::hevc::Plane {
                width: pw,
                height: ph,
                samples: ::hevc::Samples::U8(v),
            }
        };
        ::hevc::Picture {
            info: ::hevc::Info {
                width: w - win[0] - win[1],
                height: h - win[2] - win[3],
                coded_width: w,
                coded_height: h,
                conformance_window: win,
                chroma_format: ::hevc::ChromaFormat::Yuv420,
                bit_depth_luma: 8,
                bit_depth_chroma: 8,
                profile_space: 0,
                tier_flag: false,
                profile_idc: 1,
                profile_compatibility_flags: 0,
                profile_constraint_flags: 0,
                level_idc: 30,
                vui: None,
            },
            planes: vec![plane(w, h, 1), plane(cw, ch, 2), plane(cw, ch, 3)],
            poc: 0,
            hash_ok: None,
            sei: Vec::new(),
        }
    }

    fn samples_of(pic: &::hevc::Picture, c: usize) -> &[u8] {
        match &pic.planes[c].samples {
            ::hevc::Samples::U8(v) => v,
            ::hevc::Samples::U16(_) => panic!("8-bit planes"),
        }
    }

    /// `w` x `h` samples of plane `c` from `(x0, y0)`, row by row.
    fn window(
        pic: &::hevc::Picture,
        c: usize,
        (x0, y0): (usize, usize),
        (w, h): (usize, usize),
    ) -> Vec<u8> {
        let stride = pic.planes[c].width as usize;
        let s = samples_of(pic, c);
        (y0..y0 + h)
            .flat_map(|y| s[y * stride + x0..][..w].iter().copied())
            .collect()
    }

    /// A crop and scale to the same size, from siting `loc` to type 0.
    fn same_size(cropped: (usize, usize), loc: ChromaLoc) -> Scale {
        let spec = Spec {
            src: cropped,
            dst: cropped,
            depth: 8,
            filter: Filter::Lanczos3,
            chroma: loc,
            dst_chroma: ChromaLoc::Left,
        };
        let limits = yuvscale::Limits {
            max_threads: 1,
            ..yuvscale::Limits::default()
        };
        Scale {
            scaler: Scaler::new(&spec, &limits, &GO).unwrap(),
            limits,
            out: Scaled::new(cropped, 8).unwrap(),
            size: cropped,
            cropped,
            depth: 8,
        }
    }

    #[test]
    fn crop_then_scale() {
        // Coded 8 x 8, window 6 x 4 from (2, 2); chroma 3 x 2 from (1, 1).
        let pic = picture((8, 8), [2, 0, 2, 2]);
        let y = window(&pic, 0, (2, 2), (6, 4));
        let cb = window(&pic, 1, (1, 1), (3, 2));
        let cr = window(&pic, 2, (1, 1), (3, 2));
        // The same size and siting: the window, byte for byte.
        let mut s = same_size((6, 4), ChromaLoc::Left);
        let f = s.frame(&pic, 3, &GO).unwrap();
        assert_eq!((f.index, f.width, f.height, f.depth), (3, 6, 4, 8));
        let [Samples::U8(a), Samples::U8(b), Samples::U8(c)] = f.planes else {
            panic!("8-bit planes");
        };
        assert_eq!((a, b, c), (y.as_slice(), cb.as_slice(), cr.as_slice()));
        // Siting type 1 to 0 at the same size: chroma is resampled, luma is not.
        let mut s = same_size((6, 4), ChromaLoc::Center);
        let f = s.frame(&pic, 0, &GO).unwrap();
        let [Samples::U8(a), Samples::U8(b), _] = f.planes else {
            panic!("8-bit planes");
        };
        assert_eq!(a, y.as_slice());
        assert_ne!(b, cb.as_slice());
        // A picture of another cropped size.
        let mut s = same_size((4, 4), ChromaLoc::Left);
        assert!(matches!(s.frame(&pic, 0, &GO), Err(SIZE)));
    }

    #[test]
    fn picture_hash_is_uncropped() {
        let pic = picture((8, 8), [2, 0, 2, 2]);
        let md5 = |planes: [&[u8]; 3]| {
            let mut out = vec![0];
            for p in planes {
                let mut m = Md5::new();
                m.update(p);
                out.extend(m.finish());
            }
            [Some(hash::parse(&out).unwrap()), None, None]
        };
        let whole = md5([0, 1, 2].map(|c| samples_of(&pic, c)));
        assert_eq!(picture_hash(&pic, &whole, &GO), Ok(true));
        let y = window(&pic, 0, (2, 2), (6, 4));
        let cb = window(&pic, 1, (1, 1), (3, 2));
        let cr = window(&pic, 2, (1, 1), (3, 2));
        let cropped = md5([y.as_slice(), cb.as_slice(), cr.as_slice()]);
        assert_eq!(picture_hash(&pic, &cropped, &GO), Ok(false));
        // Two hashes of different types: both must match.
        let sum = hash::parse(&[2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        let both = [whole[0], None, Some(sum)];
        assert_eq!(picture_hash(&pic, &both, &GO), Ok(false));
    }

    /// The directory variables of the CI files (`docs/testing.md`).
    #[cfg(feature = "fixtures")]
    const F: &str = "VIDGATE_FIXTURES";
    #[cfg(feature = "fixtures")]
    const H: &str = "VIDGATE_HASH";
    #[cfg(feature = "fixtures")]
    const C: &str = "VIDGATE_COPIES";

    #[cfg(feature = "fixtures")]
    fn open(var: &str, name: &str) -> std::io::BufReader<std::fs::File> {
        let dir = std::env::var_os(var).expect(var);
        let path = std::path::Path::new(&dir).join(name);
        std::io::BufReader::new(std::fs::File::open(path).expect(name))
    }

    /// `timing::check` of a source against itself, for the target rate and the kept count.
    #[cfg(feature = "fixtures")]
    fn timing_of(var: &str, name: &str, opt_in: bool) -> crate::timing::Timing {
        let l = Limits::new(64 << 20);
        let t = crate::timing::check(open(var, name), open(var, name), opt_in, &l, &GO);
        t.unwrap()
    }

    /// Every picture of each source matches its MD5, CRC or checksum SEI, and the kept frames are
    /// as many as `timing::check` keeps, in order, at the copy's size and the source depth. The
    /// two files of the `hash-fixtures` stage are cropped.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_source_hash_and_frames() {
        // Directory, file, cap, opt-in, threads, pictures, size, depth.
        let cases = [
            (F, "m4.mov", Some(360), false, 1, 120, (640, 360), 8),
            (F, "m4a.mov", Some(360), false, 1, 120, (640, 360), 8),
            (F, "hdr.mov", Some(360), false, 1, 30, (640, 360), 10),
            (F, "tapt.mov", Some(180), false, 1, 3, (320, 180), 8),
            (F, "m4.mov", None, true, 2, 120, (1280, 720), 8),
            (H, "crop_crc.mov", Some(360), false, 1, 8, (204, 64), 8),
            (H, "crop_sum.mov", Some(58), false, 2, 12, (102, 58), 10),
        ];
        for (var, name, cap, opt_in, threads, pictures, size, depth) in cases {
            let params = Params {
                short_side_cap: cap,
                full_frame_rate: opt_in,
                ..Params::default()
            };
            let limits = Limits {
                max_alloc: 512 << 20,
                max_threads: threads,
            };
            let t = timing_of(var, name, opt_in);
            let (target, kept) = (t.rate.target, t.rate.kept);
            let mut frames = 0u64;
            let sink = |f: Frame<'_>| {
                assert_eq!(
                    (f.index, f.width, f.height, f.depth),
                    (frames, size.0, size.1, depth)
                );
                frames += 1;
                Ok(())
            };
            let got = source(open(var, name), target, &params, &limits, 0, &GO, sink);
            let want = Check {
                ran: true,
                pass: true,
                summary: [pictures, -1],
            };
            assert_eq!(got, Ok(want), "{name}");
            assert_eq!(frames, kept, "{name}");
            if var == H {
                let mut r = open(var, name);
                let mut budget = 64 << 20;
                let m = movie(&mut r, &mut budget, &GO).unwrap();
                let (_, _, hvcc) = source_checks(&mut r, &m, cap, budget, true, &GO).unwrap();
                let l = ::hevc::Limits::default();
                let info = ::hevc::probe_hvcc(&hvcc, &l).unwrap();
                assert_ne!(info.conformance_window, [0; 4], "{name}");
            }
        }
    }

    /// The cancel flag set while kept frame 4 is given stops the walk before the next frame.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_cancel_before_frame_k() {
        let stop = AtomicBool::new(false);
        let params = Params {
            short_side_cap: Some(360),
            ..Params::default()
        };
        let limits = Limits::new(512 << 20);
        let target = timing_of(F, "m4a.mov", false).rate.target;
        let mut frames = 0u64;
        let sink = |f: Frame<'_>| {
            frames += 1;
            if f.index == 4 {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        };
        let got = source(open(F, "m4a.mov"), target, &params, &limits, 0, &stop, sink);
        assert_eq!(got, Err(Error::Cancelled));
        assert_eq!(frames, 5);
    }

    /// A walks part below the scaled reference is `LimitExceeded` before any push.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_limit_before_push() {
        let params = Params {
            short_side_cap: Some(360),
            ..Params::default()
        };
        let limits = Limits::new(1 << 20);
        let target = timing_of(F, "m4a.mov", false).rate.target;
        let mut frames = 0u64;
        let sink = |_: Frame<'_>| {
            frames += 1;
            Ok(())
        };
        let got = source(open(F, "m4a.mov"), target, &params, &limits, 0, &GO, sink);
        assert_eq!(got, Err(Error::LimitExceeded));
        assert_eq!(frames, 0);
    }

    /// The luma plane `y` of a frame of `size` luma samples, rows packed, at `depth` bits.
    #[cfg(feature = "fixtures")]
    fn luma<S>(y: &[S], (w, h): (usize, usize), depth: u8) -> crate::score::Luma<'_, S> {
        crate::score::Luma {
            plane: y,
            stride: w,
            w,
            h,
            depth: u32::from(depth),
        }
    }

    /// The rehearsal of step 4 of `docs/reference.md` on the real copies of `m4a_full` and
    /// `m4_full`: `source` gives each kept frame to a sink that decodes the copy's next sample
    /// with av1-rs (film grain and metadata off), converts both frames, scores them with
    /// SSIMULACRA2 and feeds both accumulators. The log shows the figures, the floors, whether
    /// each check would pass, and the wall time per frame of the conversion and of the score.
    /// For information only: it fails only when a step returns an error.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_copy_scores() {
        use std::time::{Duration, Instant};

        use crate::score::{FLOORS, HIST_BYTES, Scores, Temporal};
        use crate::{Image, Ssimulacra2};

        if cfg!(debug_assertions) {
            println!("dev profile: the crate's own code is not optimised");
        }
        let params = Params {
            short_side_cap: Some(360),
            ..Params::default()
        };
        let limits = Limits::new(840 << 20);
        let split = Split::new(limits.max_alloc, false).unwrap();
        for (name, copy) in [
            ("m4a_full.mp4", "m4a_full.av1.mp4"),
            ("m4_full.mp4", "m4_full.av1.mp4"),
        ] {
            let l = Limits::new(64 << 20);
            let timed = crate::timing::check(open(F, name), open(C, copy), false, &l, &GO);
            let target = timed.unwrap().rate.target;
            // The source's colour codes and depth, and the copy's size.
            let mut r = open(F, name);
            let mut budget = 64 << 20;
            let m = movie(&mut r, &mut budget, &GO).unwrap();
            let cap = params.short_side_cap;
            let (src, _, _) = source_checks(&mut r, &m, cap, budget, true, &GO).unwrap();
            let vui = &src.vui;
            let full = vui.video_full_range;
            let (matrix, transfer) = (vui.matrix_coeffs, vui.transfer_characteristics);
            let conv = Converter::new(matrix, transfer, full, src.depth, &limits).unwrap();
            let (w, h) = (src.size.0 as usize, src.size.1 as usize);
            let later = 12 * w * h + HIST_BYTES + conv.bytes();
            let mut scorer = Ssimulacra2::new(w, h, &Limits::new(split.score)).unwrap();
            let (mut a, mut b) = (vec![0u16; 3 * w * h], vec![0u16; 3 * w * h]);
            let mut scores = Scores::new().unwrap();
            let mut temporal = Temporal::new();
            // The copy's samples, and its decoder with the copy decode part.
            let dir = std::env::var_os(C).expect(C);
            let data = std::fs::read(std::path::Path::new(&dir).join(copy)).unwrap();
            let mut budget = 64 << 20;
            let copy_movie = movie(&mut io::Cursor::new(&data), &mut budget, &GO).unwrap();
            let video = copy_movie.tracks.iter().find(|t| is_video(t)).unwrap();
            let iso = boxes::iso_limits(budget);
            let walk = video.samples(io::Cursor::new(&data), &iso, &GO);
            let mut units = walk.map(|s| s.unwrap().range);
            let opts = ::av1::Options {
                film_grain: false,
                keep_metadata: false,
                ..::av1::Options::default()
            };
            let al = ::av1::Limits {
                max_alloc: split.copy,
                max_threads: 1,
                ..::av1::Limits::default()
            };
            let mut dec = ::av1::Decoder::new(opts, al);
            let mut frames = 0u32;
            let (mut converting, mut scoring) = (Duration::ZERO, Duration::ZERO);
            let sink = |f: Frame<'_>| -> Result<(), Error> {
                let e = units.next().expect("a copy sample for each kept frame");
                let unit = &data[e.offset as usize..][..e.length as usize];
                let out = dec
                    .decode_temporal_unit(unit, ::av1::Format::Section5, &GO)
                    .expect("copy decode");
                let [decoded] = out.as_slice() else {
                    panic!("{copy}: {} frames from one sample", out.len());
                };
                let [y, u, v] = decoded.planes.as_slice() else {
                    panic!("{copy}: {} planes", decoded.planes.len());
                };
                let planes = [y, u, v].map(|p| match &p.data {
                    ::av1::PlaneData::U8(d) => Samples::U8(d),
                    ::av1::PlaneData::U16(d) => Samples::U16(d),
                });
                let copied = Frame {
                    index: f.index,
                    planes,
                    width: decoded.width as usize,
                    height: decoded.height as usize,
                    depth: decoded.bit_depth,
                };
                let start = Instant::now();
                conv.convert(&f, &mut a, &GO)?;
                conv.convert(&copied, &mut b, &GO)?;
                let converted = Instant::now();
                let score = scorer.score(Image::Rgb16(&a), Image::Rgb16(&b), &GO)?;
                converting += converted - start;
                scoring += converted.elapsed();
                scores.push(score)?;
                let (fs, cs) = ((f.width, f.height), (copied.width, copied.height));
                match (f.planes[0], copied.planes[0]) {
                    (Samples::U8(p), Samples::U8(q)) => {
                        temporal.push(&luma(p, fs, f.depth), &luma(q, cs, copied.depth), &GO)?
                    }
                    (Samples::U16(p), Samples::U16(q)) => {
                        temporal.push(&luma(p, fs, f.depth), &luma(q, cs, copied.depth), &GO)?
                    }
                    _ => return Err(CHROMA),
                }
                frames += 1;
                dec.recycle(out);
                Ok(())
            };
            let hash = source(open(F, name), target, &params, &limits, later, &GO, sink).unwrap();
            let s = scores.finish();
            let t = temporal.finish();
            let ([min, at], (p1, mean)) = (s.check.summary, (s.p1, s.mean));
            let [step, step_at] = t.summary;
            let (fmin, fp1, ft) = (FLOORS.min, FLOORS.p1, FLOORS.temporal);
            let n = f64::from(frames.max(1));
            let cm = converting.as_secs_f64() * 1000.0 / n;
            let sm = scoring.as_secs_f64() * 1000.0 / n;
            println!("{copy}: {frames} frames, hash {:?}", hash.summary);
            println!("  SSIMULACRA2, hundredths: floors min {fmin}, p1 {fp1}");
            println!("  min {min} (frame {at}), p1 {p1}, mean {mean}");
            println!("  pass: {}", s.check.pass);
            println!("  temporal max {step} (frame {step_at}), floor {ft}");
            println!("  pass: {}", t.pass);
            println!("  ms per frame: two conversions {cm:.1}, score {sm:.1}");
            println!("  copy samples left: {}", units.count());
        }
    }

    #[cfg(feature = "fixtures")]
    fn message(m: &::hevc::SeiMessage) -> sei::Message {
        sei::Message {
            ty: m.payload_type,
            payload: m.payload.clone(),
        }
    }

    #[cfg(feature = "fixtures")]
    fn sorted(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut v = Vec::new();
        for e in std::fs::read_dir(dir).unwrap() {
            v.push(e.unwrap().path());
        }
        v.sort();
        v
    }

    /// H.265 conformance streams (`tests/conformance.txt`, Annex B, one directory each): every
    /// picture carries a decoded picture hash SEI, and the crate's hash of every uncropped
    /// picture matches it. hevc-rs gives the SEI messages here, not the own scan.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_conformance_hashes() {
        let var = "VIDGATE_CONFORMANCE";
        let dir = std::env::var_os(var).expect(var);
        let opts = ::hevc::Options {
            uncropped: true,
            ..::hevc::Options::default()
        };
        let limits = ::hevc::Limits {
            max_threads: 1,
            ..::hevc::Limits::default()
        };
        let streams = sorted(std::path::Path::new(&dir));
        let want = include_str!("../tests/conformance.txt").lines().count();
        assert_eq!(streams.len(), want);
        for stream in streams {
            let files = sorted(&stream);
            assert!(!files.is_empty(), "{stream:?}");
            for file in files {
                let data = std::fs::read(&file).unwrap();
                let pics = ::hevc::decode(&data, &opts, &limits, &GO).unwrap();
                assert!(!pics.is_empty(), "{file:?}");
                for (i, pic) in pics.iter().enumerate() {
                    let msgs: Vec<sei::Message> = pic.sei.iter().map(message).collect();
                    let h = hash_of(&msgs).unwrap().expect("a hash on every picture");
                    assert_eq!(picture_hash(pic, &h, &GO), Ok(true), "{file:?} {i}");
                }
            }
        }
    }

    /// The access units of an Annex B stream (H.265 7.4.2.4.4), and the pictures the DPB holds
    /// and reorders (`sei::sps_dpb`), the most of every SPS.
    #[cfg(feature = "fixtures")]
    fn access_units(data: &[u8]) -> (Vec<&[u8]>, (usize, usize)) {
        let (mut units, mut dpb) = (Vec::new(), (1, 0));
        let (mut start, mut vcl) = (0, false);
        for i in 0..data.len() {
            let [0, 0, 1, h, _, first, ..] = data[i..] else {
                continue;
            };
            let kind = (h >> 1) & 0x3F;
            let begins = match kind {
                0..=31 => first & 0x80 != 0,
                32..=35 | 39 | 41..=44 | 48..=55 => true,
                _ => false,
            };
            if vcl && begins {
                units.push(&data[start..i]);
                (start, vcl) = (i, false);
            }
            vcl |= kind <= 31;
            if kind == 33 {
                let (d, r) = sei::sps_dpb(&data[i + 5..]).unwrap();
                dpb = (d.max(dpb.0), r.max(dpb.1));
            }
        }
        units.push(&data[start..]);
        (units, dpb)
    }

    /// Each conformance stream decodes inside [`decoder_need`] for its own SPS, with the options
    /// of `source`: one access unit a push, then every picture pulled. On top of it the decoder
    /// gets its largest access unit and 128 KiB (its fixed reserve is 64 KiB), less than one
    /// output copy of every stream but WPP_D. The log shows D and R of each stream.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_conformance_decoder_need() {
        let var = "VIDGATE_CONFORMANCE";
        let dir = std::env::var_os(var).expect(var);
        let opts = ::hevc::Options {
            metadata: false,
            uncropped: true,
            ..::hevc::Options::default()
        };
        for stream in sorted(std::path::Path::new(&dir)) {
            for file in sorted(&stream) {
                let data = std::fs::read(&file).unwrap();
                let info = ::hevc::probe(&data, &::hevc::Limits::default()).unwrap();
                let size = (info.coded_width as usize, info.coded_height as usize);
                let bytes = [info.bit_depth_luma, info.bit_depth_chroma];
                let bytes = bytes.map(|b| if b == 8 { 1 } else { 2 });
                let (units, dpb) = access_units(&data);
                let need = decoder_need(size, dpb, bytes);
                let unit = units.iter().map(|u| u.len()).max().unwrap();
                let limits = ::hevc::Limits {
                    max_alloc: need + unit + (128 << 10),
                    max_threads: 1,
                    ..::hevc::Limits::default()
                };
                let (name, (d, r)) = (file.file_name().unwrap(), dpb);
                println!("{name:?} {size:?} D {d} R {r} need {need} + {unit}");
                let mut dec = Decoder::new(&opts, &limits).unwrap();
                let mut pictures = 0;
                for (i, u) in units.iter().enumerate() {
                    let got = dec.push(u, i as u64, &GO);
                    assert_eq!(got, Ok(()), "{name:?} {i}");
                    pictures += std::iter::from_fn(|| dec.pull()).count();
                }
                dec.flush().unwrap();
                pictures += std::iter::from_fn(|| dec.pull()).count();
                assert!(pictures > 0, "{name:?}");
            }
        }
    }
}
