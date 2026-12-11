//! Frame rate class, target rate and expected kept set of a copy (`docs/rate.md`).
//!
//! Exact integer arithmetic in `i128`. With every `pts` in `i64`, fewer than `2^32` samples and
//! `ts < 2^32`, the largest product (the tie cross-multiplication) stays below `2^100`; with any
//! sample count below `2^64` it stays below `2^125`, so the sample count is not limited.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::{Error, Feature};

/// The rate class of the source (rate design section 2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateClass {
    /// The at-most-30 test passes.
    AtMost30,
    /// The CFR test passes with the nominal rate `sn/sd`.
    Cfr { sn: u32, sd: u32 },
    /// Neither test passes.
    VfrAbove30,
}

/// The rate plan of a copy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The rate class (recorded under the opt-in too).
    pub class: RateClass,
    /// The target rate `(tn, td)` when the copy is decimated; `None` at the source timing and
    /// with the full-frame-rate opt-in.
    pub target: Option<(u32, u32)>,
    /// Kept or dropped, per frame in presentation order.
    pub kept: Vec<bool>,
    /// Candidates rejected for being closer than 1/60 s to the last kept frame.
    pub short_gap: u64,
    /// The smallest gap between consecutive kept frames in ticks; `None` below 2 kept frames.
    pub g_min: Option<i128>,
    /// The most kept frames in any window `(p - ts, p]`, capped at 301.
    pub s_max: u32,
}

/// The 16 standard rates `sn/sd` (rate design section 2.1). The first five are at or below 30.
/// Each `/1001` rate comes before its integer neighbour, which the tie rule relies on.
const RATES: [(u32, u32); 16] = [
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (48000, 1001),
    (48, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
    (100, 1),
    (120000, 1001),
    (120, 1),
    (200, 1),
    (240000, 1001),
    (240, 1),
];

const S_MAX_CAP: u32 = 301;

/// Plans the copy's frames from the video `pts` in decode order and the `mdhd` timescale `ts`.
/// `opt_in` is the full-frame-rate opt-in: every frame kept, nothing decimated.
///
/// Errors: `Unsupported(Timing)` for `ts = 0` (checked first), a `pts` outside `i64`, a reorder
/// deeper than 16 frames; `Unsupported(VideoTrackCount)` for no samples.
pub fn plan(pts: impl IntoIterator<Item = i128>, ts: u32, opt_in: bool) -> Result<Plan, Error> {
    if ts == 0 {
        return Err(Error::Unsupported(Feature::Timing));
    }
    let p = presentation(pts)?;
    if p.is_empty() {
        return Err(Error::Unsupported(Feature::VideoTrackCount));
    }
    let ts = i128::from(ts);
    let class = classify(&p, ts);
    let (target, kept, short_gap) = if opt_in {
        (None, vec![true; p.len()], 0)
    } else {
        let target = target(class);
        let (kept, short_gap) = keep(&p, ts, target);
        (target, kept, short_gap)
    };
    let (g_min, s_max) = gaps(&p, &kept, ts);
    Ok(Plan {
        class,
        target,
        kept,
        short_gap,
        g_min,
        s_max,
    })
}

/// Sorts decode-order `pts` into presentation order with a min-heap of at most 17 entries
/// `(pts, decode index)`, so equal `pts` keep decode order (rate design section 1).
fn presentation(pts: impl IntoIterator<Item = i128>) -> Result<Vec<i128>, Error> {
    let timing = Error::Unsupported(Feature::Timing);
    let mut heap = BinaryHeap::new();
    let mut out: Vec<i128> = Vec::new();
    for (index, p) in pts.into_iter().enumerate() {
        if i64::try_from(p).is_err() || out.last().is_some_and(|&last| p < last) {
            return Err(timing);
        }
        heap.push(Reverse((p, index)));
        if heap.len() == 17
            && let Some(Reverse((q, _))) = heap.pop()
        {
            out.push(q);
        }
    }
    while let Some(Reverse((q, _))) = heap.pop() {
        out.push(q);
    }
    Ok(out)
}

/// The class (rate design sections 2.2 to 2.4), from one walk over the sorted `p`: the
/// at-most-30 test with one running maximum and the per-gap test with one flag per rate.
fn classify(p: &[i128], ts: i128) -> RateClass {
    let mut g_max = i128::MIN;
    let mut at_most_30 = true;
    let mut gaps_ok = [true; 16];
    let mut prev: Option<i128> = None;
    for (i, &pi) in p.iter().enumerate() {
        let g = 6003 * pi - 200 * (i as i128) * ts;
        g_max = g_max.max(g);
        if g_max - g > 200 * ts {
            at_most_30 = false;
        }
        if let Some(q) = prev {
            for (ok, &(sn, sd)) in gaps_ok.iter_mut().zip(&RATES) {
                *ok &= gap_fits(pi - q, i128::from(sn), i128::from(sd), ts);
            }
        }
        prev = Some(pi);
    }
    if at_most_30 {
        return RateClass::AtMost30;
    }
    match nominal(p, ts) {
        Some(r) if gaps_ok[r] => RateClass::Cfr {
            sn: RATES[r].0,
            sd: RATES[r].1,
        },
        _ => RateClass::VfrAbove30,
    }
}

/// Per-gap test (rate design section 2.3 step 3): `g` is within half a nominal frame of
/// `k >= 1` nominal frames, strictly.
fn gap_fits(g: i128, sn: i128, sd: i128, ts: i128) -> bool {
    let k = (2 * sn * g + ts * sd) / (2 * ts * sd);
    k >= 1 && (2 * sn * g - 2 * k * ts * sd).abs() < ts * sd
}

/// The index in [`RATES`] of the nominal rate: the nearest rate whose inclusive 0.05% window
/// holds the mean `A / P`, an exact tie going to the `/1001` rate (rate design section 2.3).
fn nominal(p: &[i128], ts: i128) -> Option<usize> {
    let (&first, &last) = (p.first()?, p.last()?);
    let a = (p.len() as i128 - 1) * ts;
    let span = last - first;
    if p.len() < 2 || span == 0 {
        return None;
    }
    let mut best: Option<(usize, i128)> = None;
    for (r, &(sn, sd)) in RATES.iter().enumerate() {
        let (sn, sd) = (i128::from(sn), i128::from(sd));
        let diff = (a * sd - sn * span).abs();
        if 2000 * diff > sn * span {
            continue;
        }
        // Strictly nearer only: on a tie the earlier `/1001` rate stays.
        let nearer = match best {
            None => true,
            Some((b, best_diff)) => diff * i128::from(RATES[b].0) < best_diff * sn,
        };
        if nearer {
            best = Some((r, diff));
        }
    }
    best.map(|(r, _)| r)
}

/// The target rate at the default cap (rate design sections 2.5 and 3); `None` at the source
/// timing.
fn target(class: RateClass) -> Option<(u32, u32)> {
    match class {
        RateClass::AtMost30 => None,
        RateClass::VfrAbove30 => Some((30, 1)),
        RateClass::Cfr { sn, sd } if u64::from(sn) <= 30 * u64::from(sd) => None,
        RateClass::Cfr { sn, sd } => Some(divisor(sn, sd).map_or((30, 1), |(_, tn, td)| (tn, td))),
    }
}

/// The smallest `d` in 2..=10 for which `sn / (sd * d)` is a rate at or below 30, with that
/// rate `(d, tn, td)`.
fn divisor(sn: u32, sd: u32) -> Option<(u32, u32, u32)> {
    (2..=10u32).find_map(|d| {
        RATES[..5]
            .iter()
            .find(|&&(tn, td)| {
                u64::from(sn) * u64::from(td) == u64::from(tn) * u64::from(sd) * u64::from(d)
            })
            .map(|&(tn, td)| (d, tn, td))
    })
}

/// The kept flags and `short_gap` (rate design sections 4 and 5). With a target each frame's
/// slot comes from its midpoint key; without one every frame is its own slot.
fn keep(p: &[i128], ts: i128, target: Option<(u32, u32)>) -> (Vec<bool>, u64) {
    let p0 = p.first().copied().unwrap_or(0);
    let mut kept = vec![false; p.len()];
    let mut next: i128 = 0;
    let mut last: Option<i128> = None;
    let mut short_gap = 0;
    for (f, (&pf, k)) in p.iter().zip(kept.iter_mut()).enumerate() {
        let slot = match target {
            None => f as i128,
            Some((tn, td)) => {
                let key = match (p.get(f + 1), f.checked_sub(1).and_then(|i| p.get(i))) {
                    (Some(&after), _) => pf + after,
                    (None, Some(&before)) => 3 * pf - before,
                    (None, None) => 2 * pf,
                };
                (key - 2 * p0) * i128::from(tn) / (2 * ts * i128::from(td))
            }
        };
        if slot < next {
            continue;
        }
        if let Some(l) = last
            && 60 * (pf - l) < ts
        {
            short_gap += 1;
            continue;
        }
        *k = true;
        last = Some(pf);
        next = slot + 1;
    }
    (kept, short_gap)
}

/// `g_min` and `s_max` over the kept frames (rate design section 6). The window queue holds at
/// most 301 entries: once it reaches 301, `s_max` is final.
fn gaps(p: &[i128], kept: &[bool], ts: i128) -> (Option<i128>, u32) {
    let mut g_min: Option<i128> = None;
    let mut prev: Option<i128> = None;
    let mut window: VecDeque<i128> = VecDeque::new();
    let mut s_max = 0;
    for (&pf, _) in p.iter().zip(kept).filter(|(_, k)| **k) {
        if let Some(q) = prev {
            g_min = Some(g_min.map_or(pf - q, |m| m.min(pf - q)));
        }
        prev = Some(pf);
        if s_max < S_MAX_CAP {
            window.push_back(pf);
            while window.front().is_some_and(|&q| q <= pf - ts) {
                window.pop_front();
            }
            s_max = s_max.max(u32::try_from(window.len()).unwrap_or(S_MAX_CAP));
        }
    }
    (g_min, s_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NTSC60: RateClass = RateClass::Cfr {
        sn: 60000,
        sd: 1001,
    };
    const CFR60: RateClass = RateClass::Cfr { sn: 60, sd: 1 };

    fn run(ts: u32, p: &[i128]) -> Plan {
        plan(p.iter().copied(), ts, false).unwrap()
    }

    fn kept_pts(p: &[i128], plan: &Plan) -> Vec<i128> {
        p.iter()
            .zip(&plan.kept)
            .filter(|(_, k)| **k)
            .map(|(&x, _)| x)
            .collect()
    }

    /// Checks a small vector: class, target, kept `p`, `short_gap` and `g_min`.
    fn check(
        ts: u32,
        p: &[i128],
        class: RateClass,
        target: Option<(u32, u32)>,
        kept: &[i128],
        short_gap: u64,
        g_min: Option<i128>,
    ) {
        let plan = run(ts, p);
        assert_eq!(plan.class, class);
        assert_eq!(plan.target, target);
        assert_eq!(kept_pts(p, &plan), kept);
        assert_eq!(plan.short_gap, short_gap);
        assert_eq!(plan.g_min, g_min);
    }

    /// Checks a long vector by kept count and last kept `p`.
    fn check_count(
        ts: u32,
        p: &[i128],
        class: RateClass,
        target: (u32, u32),
        count: usize,
        last: i128,
        g_min: i128,
    ) {
        let plan = run(ts, p);
        assert_eq!(plan.class, class);
        assert_eq!(plan.target, Some(target));
        let kept = kept_pts(p, &plan);
        assert_eq!(kept.len(), count);
        assert_eq!(kept.last(), Some(&last));
        assert_eq!(plan.short_gap, 0);
        assert_eq!(plan.g_min, Some(g_min));
    }

    fn from_gaps(gaps: &[i128]) -> Vec<i128> {
        let mut p = vec![0];
        let mut last = 0;
        for g in gaps {
            last += g;
            p.push(last);
        }
        p
    }

    #[test]
    fn e1_e3_jitter_at_the_touching_windows() {
        let ntsc30 = Some((30000, 1001));
        let e1 = [0, 1500, 3001, 4502, 6003];
        check(90000, &e1, NTSC60, ntsc30, &[0, 3001, 6003], 0, Some(3001));
        let e2 = [0, 1500, 3000, 4501, 6002];
        check(
            90000,
            &e2,
            CFR60,
            Some((30, 1)),
            &[0, 3000, 6002],
            0,
            Some(3000),
        );
        let e3 = [0, 1500, 3001, 4502, 6004];
        check(90000, &e3, NTSC60, ntsc30, &[0, 3001, 6004], 0, Some(3001));
    }

    #[test]
    fn e4_e5_drops_into_the_ntsc_window() {
        let ntsc30 = (30000, 1001);
        let e4: Vec<i128> = (0..=2000).filter(|&j| j != 1000).map(|j| 10 * j).collect();
        assert_eq!(e4.len(), 2000);
        check_count(600, &e4, NTSC60, ntsc30, 1000, 20000, 20);
        let e5: Vec<i128> = (0..=2002)
            .filter(|j| ![500, 1000, 1500].contains(j))
            .map(|j| 10 * j)
            .collect();
        assert_eq!(e5.len(), 2000);
        check_count(600, &e5, NTSC60, ntsc30, 1001, 20020, 20);
        let e5b: Vec<i128> = (0..=2002)
            .filter(|j| ![400, 800, 1200, 1600].contains(j))
            .map(|j| 10 * j)
            .collect();
        assert_eq!(e5b.len(), 1999);
        check_count(600, &e5b, RateClass::VfrAbove30, (30, 1), 1002, 20020, 10);
    }

    #[test]
    fn e6_clock_exactly_fast_at_the_window_edge() {
        let e6: Vec<i128> = (1..=6003u32)
            .map(|i| if i.is_multiple_of(200) { 9 } else { 10 })
            .collect();
        let e6 = from_gaps(&e6);
        assert_eq!((e6.len(), e6.last()), (6004, Some(&60000)));
        check_count(600, &e6, CFR60, (30, 1), 3001, 60000, 19);
        let e6b: Vec<i128> = (1..=6003u32)
            .map(|i| {
                if i.is_multiple_of(200) || i == 6003 {
                    9
                } else {
                    10
                }
            })
            .collect();
        let e6b = from_gaps(&e6b);
        assert_eq!(e6b.last(), Some(&59999));
        check_count(600, &e6b, RateClass::VfrAbove30, (30, 1), 3001, 59999, 19);
    }

    #[test]
    fn e7_e8_bursts_inside_a_matched_rate() {
        let e7 = [0, 54, 200, 254, 400, 454, 600];
        check(
            6000,
            &e7,
            CFR60,
            Some((30, 1)),
            &[0, 200, 400, 600],
            0,
            Some(200),
        );

        let mut gaps = vec![51, 51, 200, 51, 200, 200, 51, 51, 51, 51, 51];
        for _ in 0..46 {
            gaps.extend([51, 51, 200]);
        }
        let e8 = from_gaps(&gaps);
        assert_eq!((e8.len(), e8.last()), (150, Some(&14900)));
        let plan = run(6000, &e8);
        assert_eq!(plan.class, CFR60);
        assert_eq!(plan.target, Some((30, 1)));
        assert_eq!(plan.short_gap, 0);
        assert_eq!(plan.g_min, Some(102));
        let mut want = vec![
            0, 2, 4, 5, 7, 11, 13, 16, 17, 19, 22, 23, 25, 28, 29, 31, 34, 35, 37,
        ];
        want.extend((39..=115).step_by(2));
        want.extend([
            116, 119, 121, 122, 125, 127, 128, 131, 133, 134, 137, 139, 140, 143, 145, 146, 148,
            149,
        ]);
        assert_eq!(want.len(), 76);
        let got: Vec<usize> = (0..e8.len()).filter(|&f| plan.kept[f]).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn e9_e11_cfr30_bursts() {
        let e9 = [0, 101, 400, 501, 800, 901, 1200];
        check(6000, &e9, RateClass::AtMost30, None, &e9, 0, Some(101));
        let e10 = [0, 99, 400, 499, 800, 899, 1200];
        let kept = [0, 400, 800, 1200];
        check(6000, &e10, RateClass::AtMost30, None, &kept, 3, Some(400));
        let e11: Vec<i128> = (0..=60)
            .map(|j| {
                if j <= 30 {
                    101 * j
                } else {
                    3030 + 299 * (j - 30)
                }
            })
            .collect();
        assert_eq!(e11.last(), Some(&12000));
        let cfr30 = RateClass::Cfr { sn: 30, sd: 1 };
        check(6000, &e11, cfr30, None, &e11, 0, Some(101));
    }

    #[test]
    fn e12_ntsc60_at_timescale_600() {
        let e12: Vec<i128> = (0..=2000).map(|j| 10 * j + j / 100).collect();
        assert_eq!(e12.last(), Some(&20020));
        let plan = run(600, &e12);
        assert_eq!(plan.class, NTSC60);
        assert_eq!(plan.target, Some((30000, 1001)));
        let even: Vec<bool> = (0..=2000u32).map(|j| j.is_multiple_of(2)).collect();
        assert_eq!(plan.kept, even);
        assert_eq!(plan.short_gap, 0);
        assert_eq!(plan.g_min, Some(20));
    }

    #[test]
    fn e13_vfr_above_30() {
        let vfr = RateClass::VfrAbove30;
        let e13 = [0, 10, 30, 40, 60, 70, 90, 100, 120];
        let kept = [0, 10, 40, 60, 70, 100, 120];
        check(600, &e13, vfr, Some((30, 1)), &kept, 0, Some(10));
        let kept = [0, 10, 40, 60, 70, 90];
        check(600, &e13[..7], vfr, Some((30, 1)), &kept, 0, Some(10));
    }

    #[test]
    fn e14_e16_edge_sizes() {
        check(600, &[0], RateClass::AtMost30, None, &[0], 0, None);
        check(600, &[0, 1], RateClass::AtMost30, None, &[0], 1, None);
        let timing = Err(Error::Unsupported(Feature::Timing));
        assert_eq!(plan([0, 1, 2], 0, false), timing);
        assert_eq!(plan([], 0, false), timing);
        let empty = Err(Error::Unsupported(Feature::VideoTrackCount));
        assert_eq!(plan([], 600, false), empty);
    }

    #[test]
    fn target_table() {
        let table = [
            ((48000, 1001), (2, 24000, 1001)),
            ((48, 1), (2, 24, 1)),
            ((50, 1), (2, 25, 1)),
            ((60000, 1001), (2, 30000, 1001)),
            ((60, 1), (2, 30, 1)),
            ((100, 1), (4, 25, 1)),
            ((120000, 1001), (4, 30000, 1001)),
            ((120, 1), (4, 30, 1)),
            ((200, 1), (8, 25, 1)),
            ((240000, 1001), (8, 30000, 1001)),
            ((240, 1), (8, 30, 1)),
        ];
        for ((sn, sd), (d, tn, td)) in table {
            assert_eq!(divisor(sn, sd), Some((d, tn, td)));
            assert_eq!(target(RateClass::Cfr { sn, sd }), Some((tn, td)));
            // An exact grid (floored) keeps every d-th frame but the last.
            let p: Vec<i128> = (0..64)
                .map(|j| j * 90000 * i128::from(sd) / i128::from(sn))
                .collect();
            let plan = run(90000, &p);
            assert_eq!(plan.class, RateClass::Cfr { sn, sd });
            for (j, &k) in (0..63u32).zip(&plan.kept) {
                assert_eq!(k, j.is_multiple_of(d), "{sn}/{sd} frame {j}");
            }
        }
        assert_eq!(target(RateClass::VfrAbove30), Some((30, 1)));
        assert_eq!(target(RateClass::AtMost30), None);
        assert_eq!(target(RateClass::Cfr { sn: 25, sd: 1 }), None);
    }

    #[test]
    fn minimum_gap_is_a_condition_on_the_candidate() {
        // The order example: target 30 at ts 600, keys taken as given.
        let (kept, short_gap) = keep(&[0, 9, 31, 45], 600, Some((30, 1)));
        assert_eq!((kept, short_gap), (vec![true, false, true, true], 1));
        // The gap example: every frame its own slot.
        let (kept, short_gap) = keep(&[0, 4, 8, 12, 30], 600, None);
        assert_eq!((kept, short_gap), (vec![true, false, false, true, true], 2));
    }

    #[test]
    fn s_max_cap_under_the_opt_in() {
        let plan = plan(0..=301, 600, true).unwrap();
        assert_eq!(plan.s_max, 301);
        assert_eq!(plan.g_min, Some(1));
        assert_eq!(plan.short_gap, 0);
        assert_eq!(plan.target, None);
        assert!(plan.kept.iter().all(|&k| k));
    }

    #[test]
    fn opt_in_keeps_all() {
        let e10 = [0, 99, 400, 499, 800, 899, 1200];
        let plan = plan(e10, 6000, true).unwrap();
        assert_eq!(plan.class, RateClass::AtMost30);
        assert_eq!(plan.kept, vec![true; 7]);
        assert_eq!((plan.short_gap, plan.g_min), (0, Some(99)));
    }

    #[test]
    fn decode_order_and_timing_errors() {
        // Frame 0 decoded after 16 frames with a larger pts: reorder 16 passes, 17 fails.
        let deep16 = (1..=16).chain([0]);
        assert_eq!(plan(deep16, 600, true).unwrap().s_max, 17);
        let deep17 = (1..=17).chain([0]);
        let timing = Err(Error::Unsupported(Feature::Timing));
        assert_eq!(plan(deep17, 600, true), timing);
        // A shallow reorder gives the same plan as presentation order.
        let e13 = [0, 10, 30, 40, 60, 70, 90, 100, 120];
        let decode = [0, 30, 10, 60, 40, 90, 70, 120, 100];
        assert_eq!(plan(decode, 600, false), plan(e13, 600, false));
        let big = i128::from(i64::MAX);
        assert!(plan([big - 1, big], 600, false).is_ok());
        assert_eq!(plan([0, big + 1], 600, false), timing);
        assert_eq!(plan([i128::from(i64::MIN) - 1], 600, false), timing);
    }
}
