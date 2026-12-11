# Rate, timing and scale rules

The modules `rate`, `timing` and `scale` compute, from timestamps and sizes only, what the gate
expects of a copy: which source frames it keeps, where the source ends, and the copy's size and
chroma siting. They are written separately from the copy pipeline; a CI tool runs both crates
on generated timestamp sets and requires equal results.

All rate and timing arithmetic is exact integers in `i128`. There are no floats. `ts` is the
video `mdhd` timescale. Rates are fractions `sn/sd` (source) and `tn/td` (target).

## API

```rust,ignore
pub enum RateClass { AtMost30, Cfr { sn: u32, sd: u32 }, VfrAbove30 }

pub struct Plan {
    pub class: RateClass,
    pub target: Option<(u32, u32)>, // (tn, td) when decimated
    pub kept: Vec<bool>,            // per frame, presentation order
    pub short_gap: u64,
    pub g_min: Option<i128>,        // ticks; None below 2 kept frames
    pub s_max: u32,                 // at most 301
}

vidgate::rate::plan(pts: impl IntoIterator<Item = i128>, ts: u32, opt_in: bool) -> Result<Plan, Error>
vidgate::timing::end(samples: impl IntoIterator<Item = (i128, i64, u32)>, ts: u32, edit_list: bool) -> Result<i128, Error>
vidgate::scale::size(width: u32, height: u32, cap: Option<u32>) -> Result<(u32, u32), Error>
vidgate::scale::siting(loc: Option<u8>) -> Result<Option<u8>, Error>
```

`opt_in` is the full-frame-rate opt-in. The errors are `Error::Unsupported(Feature)` codes.

`rate::plan` runs the same streaming parts (presentation order, classifier, target, keep, gaps)
that `timing::check` runs over a source file (`docs/timing.md`); it only adds the list of kept
flags.

## `rate::plan`

Input: every video sample's `pts` (decode time plus composition offset) in decode order.

1. **Checks** (rate design section 1). `ts = 0` is `Unsupported(Timing)`, before anything else.
   A `pts` outside `i64` is `Unsupported(Timing)`. No samples is
   `Unsupported(VideoTrackCount)`.
2. **Presentation order.** A min-heap of at most 17 `(pts, decode index)` entries: push in
   decode order, pop the smallest while it holds 17, drain at the end. Equal `pts` keep decode
   order. A pushed `pts` below the last popped one is a reorder deeper than 16 frames and is
   `Unsupported(Timing)`. This gives `p[0..N)`.
3. **At-most-30 test** (section 2.2), streamed with one running maximum: with
   `G(i) = 6003 * p[i] - 200 * i * ts`, it passes when `max(G(0..=j)) - G(j) <= 200 * ts` for
   every `j`.
4. **CFR test** (section 2.3). The mean is `A / P` with `A = (N - 1) * ts` and
   `P = p[N-1] - p[0]`; `N < 2` or `P = 0` fails. A standard rate (the 16 of section 2.1) is in
   the window when `2000 * |A*sd - sn*P| <= sn*P`. The nearest rate in the window wins, by
   `|A*sd1 - sn1*P| * sn2 < |A*sd2 - sn2*P| * sn1`, an exact tie going to the `/1001` rate.
   Every gap `g` must then pass against that rate only: `k = floor((2*sn*g + ts*sd) / (2*ts*sd))`,
   `k >= 1` and `|2*sn*g - 2*k*ts*sd| < ts*sd`. The gap test is streamed in the same walk as
   step 3, with one pass flag per standard rate (16 flags), and the rate is picked after it.
5. **Class** (section 2.4): `AtMost30` if step 3 passes, else `Cfr { sn, sd }` if step 4 passes,
   else `VfrAbove30`.
6. **Target** (sections 2.5 and 3), at the default cap only. `AtMost30` and `Cfr` at or below 30
   (`sn <= 30 * sd`) have none: they are copied at the source timing. `VfrAbove30` gets `30/1`.
   `Cfr` above 30 gets `sn / (sd * d)` for the smallest `d` in 2..=10 that gives one of
   24000/1001, 24, 25, 30000/1001, 30 (`d` is 2, 4 or 8 for every standard rate above 30). With
   the opt-in there is no target.
7. **Kept set** (sections 4 and 5). With the opt-in every frame is kept and `short_gap` is 0.
   Otherwise each frame has a slot: with a target,
   `slot(f) = floor((K(f) - 2*p[0]) * tn / (2 * ts * td))`, where `K(f) = p[f] + p[f+1]`,
   `K(N-1) = 3*p[N-1] - p[N-2]`, and `K(0) = 2*p[0]` when `N = 1`; at the source timing
   `slot(f) = f`. Then, in presentation order, starting from `next = 0`: skip a frame whose
   slot is below `next`; reject a frame with `60 * (p[f] - p[last kept]) < ts` and count it in
   `short_gap`; otherwise keep it and set `next = slot + 1`. The first frame is always kept.
8. **`g_min` and `s_max`** (section 6). `g_min` is the smallest gap between consecutive kept
   frames. `s_max` is the most kept frames with `pts` in any window `(p(f) - ts, p(f)]` over the
   kept frames `f`, capped at 301; the window queue never holds more than 301 entries. A value of
   301 still returns `Ok`: the level check rejects it.

## `timing::end`

Input: `(dts, composition offset, duration)` per video sample, in decode order. The result is
`p_end = p0 + D_src`: the smallest `pts` plus the sum of the durations (rate design sections 1
and 8). `Unsupported(Timing)` for `ts = 0`, a `pts` outside `i64`, `p_end` below the largest
`pts`, or, when `edit_list` is false, `p_end <= 0`. No samples is
`Unsupported(VideoTrackCount)`. `p_end` equal to the largest `pts` (a last duration of 0) is
allowed.

## `scale::size`

The short side becomes `S = min(short, cap)` rounded down to even; the long side becomes
`long * S / short` rounded to the nearest even number. An exact tie (an odd `long * S / short`)
rounds down, so no side ever grows and the scaler never upscales. A square source scales both
sides to `S`. With `cap = None` (the full-resolution opt-in) the size is unchanged.
`Unsupported(Size)` for a short side outside 16..=2160 or a cap outside 16..=1080. Example:
1280x720 with cap 360 is 640x360.

## `scale::siting`

The input is the source's chroma sample location type (H.265 or H.264 VUI); an absent
`chroma_loc_info_present_flag` means type 0, so `None` stands only for an unspecified siting.
Types 0 and 2 are kept, types 1, 3, 4 and 5 become 0 (the scaler resamples chroma to it), and
`None` stays `None`. A type above 5 is `Unsupported(Colour)`. The scaler resamples
exactly when the result differs from the input.

## Golden vectors

Unit tests hold the rate design's vectors with their exact expected values:

- `rate`: E1-E16 with E5b, E6b and E13b (class, target, kept `pts` or kept count and last kept
  `pts`, `short_gap`, `g_min`; E8 by kept index); the section 3 divisor table, each rate also on
  a floored exact grid at `ts` 90000 keeping every `d`-th frame but the last; the section 5
  order example (`ts` 600, target 30, `p` = 0, 9, 31, 45: kept 0, 31, 45, `short_gap` 1) and
  gap example; the `s_max` cap vector (opt-in, `ts` 600, `pts` 0..=301: `s_max` 301,
  `g_min` 1). Also reorder depth 16 against 17, a shuffled decode order, and the `i64` bound.
- `timing::end`: the section 8 end-of-source vectors at `ts` 600, including `pts` -30, -20
  (`Timing` without an edit list, `-10` with one).
- `scale`: the 1280x720, cap 360 check vector, orientation, odd sides, ties and the error
  bounds; `siting` for every type 0..=5, `None`, 6 and 255.
