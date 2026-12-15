# Timing checks

`timing::check` compares the timing of a copy with its source: the frame count, each kept
frame's presentation time and duration, the edit lists, and the first presented time of the
video and each audio track. It computes what the copy must hold from the source alone, with the
same rate rules as `rate::plan` (`docs/rate.md`), and reads the copy only to compare.

All arithmetic is exact integers in `i128`. `ts` is the source video `mdhd` timescale and
`mvhd_ts` the source movie timescale. Spec: ISO/IEC 14496-12 (`elst` 8.6.6, `tkhd` 8.3.2,
`trun` 8.8.8).

## API

```rust,ignore
pub struct Check { pub ran: bool, pub pass: bool, pub summary: [i64; 2] }

pub struct Stats {            // rate::Plan without the per-frame kept flags
    pub class: RateClass, pub target: Option<(u32, u32)>, pub kept: u64,
    pub short_gap: u64, pub g_min: Option<i128>, pub s_max: u32,
}

pub struct Timing {
    pub rate: rate::Stats,
    pub frame_count: Check, pub pts: Check, pub edit_list: Check, pub av_offset: Check,
}

vidgate::timing::check(source: impl Read + Seek, copy: impl Read + Seek, opt_in: bool,
                       limits: &Limits, cancel: &AtomicBool) -> Result<Timing, Error>
```

`opt_in` is the full-frame-rate opt-in. A problem in the source is an `Err`; a problem in the
copy is a failed `Check`, never an `Err` (except a copy that cannot be read at all:
`Container`, `Malformed`, `Io`, or that goes past the limits or is cancelled: `LimitExceeded`,
`Cancelled`). A copy without a video track fails `frame_count` with
`summary = [K, 0]`, and the other three checks do not run (`ran: false`).

| Check | `summary[0]` | `summary[1]` |
|---|---|---|
| `frame_count` | expected kept frames K | copy video sample count |
| `pts` | bitmask of the failed rules | first failing copy decode index, or -1 |
| `edit_list` | bitmask of the failed rules | id of the first failing track, or 0 |
| `av_offset` | tracks compared | tracks failing |

## Streaming

`rate.rs` holds the rate rules as five streaming parts, which `rate::plan` and `timing::check`
both run:

- `Order`: presentation order from decode order, a min-heap of 17 `(pts, decode index)`
  entries; a `pts` outside `i64` or below the last one popped is `Unsupported(Timing)`.
- `Classifier`: the at-most-30 test and the 16 per-gap flags, then the class.
- `target`: the target rate of a class.
- `Keep`: keep or drop per frame, one frame behind (a frame's slot key needs the next `pts`).
- `Gaps`: `g_min`, and `s_max` over a window queue of at most 301 entries.

`rate::plan` collects the frames into a list (it is the test API and returns the kept flags);
`timing::check` keeps no per-sample list. It walks the samples of each source track that is not
video and has an edit of a length above 0 once (source check 4), and the source video samples twice (rate design
section 1): pass 1 gives `p_end`, the class and the target; pass 2 streams the kept `pts`
`q[0..K)` into a ring of at most 18 entries, side by side with the one walk of the copy's video
samples in decode order. The copy's `cts` go through a second `Order` and are compared with `q`
by presentation rank; the copy runs at most 16 frames behind, and a duration needs the next
kept frame, hence 18.

Memory: what isobmff-rs charges for the two movies, two heaps of 17 entries of 32 bytes, the
window of 301 and the ring of 18 entries of 16 bytes (about 6 KiB), all charged to
`Limits::max_alloc`. The source and the copy walks run side by side and each gets half of what
is left. The cancel flag is checked by every isobmff-rs walk and at every box of the crate's
own reader.

## Where each fact comes from

| Fact | Source |
|---|---|
| Movie and tracks | `isobmff::read_movie`; the video track is `Movie::video_track()`, audio tracks have handler `soun`, a copy track is found by its id |
| `ts`, `mvhd_ts`, `mdhd` duration | `Track::timescale`, `Movie::timescale`, `Track::duration` |
| Edit lists | `Track::edits` |
| `dts`, composition offset, duration | `Track::samples`, in decode order; `pts = dts + cto` in `i128` |
| Copy `ctts` present, copy entry `av01` | `Track::tables`, `Track::entries` |
| `tkhd` duration | the crate's own reader: 32 bits at 20 (version 0) or 64 bits at 28 (version 1) of the payload |
| `trun` flag 0x800 | the crate's own reader: every top-level `moof`, each `traf` whose `tfhd` names the copy video track. isobmff-rs gives a composition offset of 0 both for no offsets and for zero offsets |

The gate keeps its own presentation order, edit rules and shift; it does not use isobmff-rs's
presentation walk or edit-copy helpers.

## Source checks (errors), in order

1. Source video `ts = 0`: `Unsupported(Timing)`. No video track: `Unsupported(VideoTrackCount)`.
2. Any track with an edit whose media rate is not 1: `Unsupported(EditListRate)`. Any track
   whose edit list is not `[]`, `[edit]` or `[empty, edit]` (`media_time >= 0` on the edit,
   `-1` on the empty edit): `Unsupported(EditList)`.
3. The video track and every `soun`, `meta` and `tmcd` track (the tracks the copy carries): with
   `E` the empty edit's duration (0 without one), `E > 0` and the edit's `media_time > 0` is
   `Unsupported(Timing)` (an empty edit with `media_time`; rate design section 7.3). An empty
   edit on any track with `mvhd_ts = 0` is `Unsupported(Timing)`; for a track that is not video
   `tracks::check` gives the same error.
4. Every track that is not video: an `mdhd` timescale of 0 is `Unsupported(Timing)`, before the
   edit length is measured. Then, with an edit whose `segment_duration` is above 0: the media ends
   at least one movie tick before the edit, `sum * mvhd_ts <= (segment_duration - 1) * ts_track`
   with `sum` the media from `media_time` to the end of the last sample: `Unsupported(EditList)`.
   An edit that is the media rounded up to the next movie tick is accepted.
5. No video samples: `Unsupported(VideoTrackCount)`; the `timing::end` and `rate::plan` timing
   rules: `Unsupported(Timing)`.
6. After the copy walk: a video track with `E > 0` and a shift `S > 0` is `Unsupported(Timing)`
   (the copy would carry `[(E, -1), (seg, S)]`). For an `av01` copy `S` is the expected
   `max(0, -p0)` of the source; for another codec it is the measured one, so this check uses the
   copy.

## Rules

`q[0..K)` are the kept source `pts` in ascending order, `p0 = q[0]`, `p_end` the end of the
source (`timing::end`, with `edit_list` true when the source video has edits), `E` the source
video's empty edit (0 without one), and `S = min(cts_copy) - p0`. The copy keeps an empty edit
with `E > 0` and does not shift its media by it.

**`frame_count`** passes when the copy has exactly K video samples.

**`pts`** (rate design section 7.3, gate checks 1, 3, 4 and 5):

| Bit | Fails when |
|---|---|
| 0 | the copy video `mdhd` timescale differs from `ts` |
| 1 | `cts_copy[j] - q[j]`, in presentation rank `j`, is not one value `c0`, or `c0 < 0` (`c0 = S`); for an `av01` copy of a source with a lead, `S` other than `max(0, -p0)` |
| 2 | a decode time is not above the one before it |
| 3 | a sample has `cts < dts` |
| 4 | an `av01` copy has a video `trun` with flag 0x800 (even with zero offsets) or a `ctts` |
| 5 | the duration of decode index `i` is not `q[i+1] - q[i]`, or the last is not `p_end - q[K-1]` |
| 6 | the copy video `mdhd` duration is not the sum of its sample durations (with bit 5 clear, this is `p_end - p0`) |
| 7 | the copy's reorder is deeper than 16 frames |

**`edit_list`** (rate design section 7.3, gate check 2, and the audio edit rule):

| Bit | Fails when |
|---|---|
| 0 | a copy track has an empty edit (its first edit with `media_time` -1) when its source track has none or has `E = 0`, has none when its source has `E > 0`, or has a different duration (the same `E`) |
| 1 | the copy `mvhd` timescale differs from the source's |
| 2 | a copy video edit has a media rate other than 1 |
| 3 | the copy video edit count is wrong: 2 when the source has a lead (`E > 0`); else 1 when the source has edits; without, 0 for `S = 0` and 1 for `S > 0` |
| 4 | `S < 0`, or, for the copy video rate-1 edit (the second after the empty edit, or the only one), `media_time_copy - media_time_src != S` (`media_time_src = 0` without source edits) |
| 5 | for the copy video rate-1 edit, its `segment_duration` is not `segment_duration_src` (0 stays 0); without source edits, not `(p_end * mvhd_ts + ts - 1) / ts` |
| 6 | the source has edits and the copy video `tkhd` duration differs from the source's |
| 7 | a copied audio, timed metadata or time code track's edits are not one edit of rate 1 with the source's `media_time` and `segment_duration` (0 stays 0), after an empty edit of rate 1 with the source's `E` when `E > 0`, or `[]` for a source without edits |

**`av_offset`** (rate design section 7.3). For the video track and
each source `soun` track with samples: `P` is the first presented time (video: `p0` and the
copy's smallest `cts`; audio: the first sample's `pts` in decode order) and `mt` the last edit's
`media_time` (0 without edits). The track passes when `P_c - mt_c = P_s - mt_s`: the copy keeps
the empty edit and does not shift the media, so no lead enters. A source audio track with no
copy track fails.

## Choices

- A source audio edit that ends before its media (an end trim) is accepted: the copy holds all of
  the media and the same edit length.
- The first audio time is the first sample in decode order (AAC has no composition offsets).
- The copy keeps the edits of a timed metadata (`meta`) and a time code (`tmcd`) track as it
  keeps those of an audio track, so the lead rule (source check 3) and `edit_list` bit 7 apply to
  them too. The A/V offset stays audio only.
- A lead (`E > 0`) before an edit with `media_time` above 0 is `Timing`, as rate design section
  7.3 says: a player test of that shape (a lead before an AAC priming edit) did not agree across
  players, so the shape is not copied. A video lead with `S > 0` is the same error. The record
  cannot tell them from the other `Timing` cases.
- For a track that is not video, audio, timed metadata or time code, only the source edits are
  checked here: media rate, shape and length (source check 4); `tracks::check` refuses such a
  track (`TrackType`).
- A source with equal `pts` under the opt-in keeps both frames; the copy's decode times cannot
  strictly increase, so `pts` bit 2 fails.
- Without a lead the gate does not require `S` to be the smallest shift: a larger `S` still
  presents every frame at its time. With a lead the copy keeps it as its own empty edit; a
  video lead with `S` > 0 is a source refusal (`Unsupported(Timing)`: for an `av01` copy
  `S` = `max(0, -p0)` is known from the source, for other codecs the measured `S`), and an
  `av01` lead copy whose measured `S` is not that value fails `pts` bit 1.

## Tests

Unit tests in `src/timing.rs`, on files built by the byte builders of `src/boxes.rs` (and one
copy written by isobmff-rs's `MovieWriter`):

- The rate design section 7.3 vector (`ts` = `mvhd_ts` = 600, `pts` 10 to 50, copy `dts` 0 to
  40, `cts` 20, 60, 40, 30, 50, edit `(60, 10)`): all pass; at `mvhd_ts` 1000 the edit is 100,
  and 99 or 101 fail; no edit fails bit 3.
- The empty-edit vector (`[empty 26, (100, 0)]`, `mvhd_ts` 1000, `ts` 600, `S` 0, `cts` = `pts`:
  copy `[(26, -1), (100, 0)]`, both `tkhd` 126): all pass. Each of these fails: no empty edit
  (bits 0 and 3), `E` 25 or 27 (bit 0), `segment_duration` 126, the old `seg + E` (bit 5),
  `media_time` 1 (bit 4 and the A/V offset), a media rate 2 on the empty edit (bit 2), an empty
  edit in the copy of a source with none or with `E = 0` (bits 0 and 3). An `av01` copy with the
  samples shifted by `E'` = 16 fails `pts` bit 1, and bit 4 when its edit is not shifted to match;
  shifted by 1 at `ts` 100, it fails `pts` bit 1 and bit 4. A source with `p0 < 0` and a lead,
  copied as `av01`, is `Timing`.
- A lead before `media_time` (video and audio) is `Timing`, and so is the same vector with `S` 10
  copied by a non-`av01` copy (`[(26, -1), (100, 10)]`); with `E = 0` the edit is copied with
  `media_time` 15. `ts` 100
  and `E = 5` keep the 5 and the media unshifted.
- Audio edit lengths (`ts` 48000, 2048 ticks after the priming, 25.6 ticks at `mvhd_ts` 600): 20 and
  26 copied, another length fails bit 7, 27 is `EditList`; an edit of 50 after an empty edit of 26 is
  `[(26, -1), (50, 0)]` in the copy, and 76 (the old `seg + E`), no empty edit or 25 fail bit 7.
- Audio: the offset edit `[(0, 1024)]` copied as is, a different one failing bit 7, a 44.1 kHz
  track behind an empty edit of 26 kept with no shift (a shift of 1147 or no empty edit fails), a
  missing copy track.
- Timed metadata and time code: for a `meta` and a `tmcd` track, an empty edit before an edit
  with `media_time` above 0 is `Timing`; an edit of 20 copied passes, and a copy edit of 0, 19 or
  21 fails bit 7. An `mdhd` timescale of 0 on an audio, a `meta` and a `tmcd` track is `Timing`.
- Decode times: a reorder delay with `cts < dts`, equal decode times, wrong durations, an
  `mdhd` duration off the sum, a copy timescale of 1200, `av01` with `trun` 0x800 or `ctts`,
  a reorder of 17 in source and copy, an `av01` copy with a damaged tail.
- E1 (decimated, kept 0, 3001, 6003), E10 (`short_gap` 3), E8 (the streamed `Stats` equal
  `rate::plan`), E13 (an `av01` copy from `MovieWriter`); the edit errors, the limits and the
  cancel flag.
