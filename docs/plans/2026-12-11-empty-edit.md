# Plan: a source lead is kept as an empty edit in the copy

## Goal

A source whose video, audio or other track starts late has an empty edit (`media_time` -1,
`segment_duration` `E` in the movie timescale) before its first edit. The copy keeps it. The gate
checks that the copy has the same empty edit and that the media is not shifted by it, so the copy
presents every frame at the time the source does (ISO/IEC 14496-12 8.6.6).

The earlier rule replaced the empty edit by a shift of the media by `E' = round(E * ts / mvhd_ts)`.
That is replaced because a start shift plus an empty edit would apply the lead twice in FFmpeg and
in Chrome 159 or later, and because a shifted copy needs a different `tfdt` per track. The copy is
for progressive playback; Chrome MSE 158 and earlier ignores both edit entries.

## Rules

- A lead is an empty edit with `E > 0`. `E = 0` is no lead and the copy has no empty edit.
- Check 1 (`pts` bit 1): `cts_copy(f) - pts_src(f) = S` for every kept frame. No `E'`.
- Check 2 (`edit_list`):
  - The copy of each track has an empty edit exactly when its source has a lead, with the same `E`
    and rate 1 (bit 0; bit 7 for audio, `samples` bit 8 for other tracks).
  - The rate-1 edit (the second entry after the empty edit, or the only one) has the source's
    `segment_duration` (0 stays 0) and `media_time = media_time_src + S`.
  - The copy's `tkhd` duration is `E + seg` (with `seg` 0, `E` plus the media from `media_time` to
    the end, rounded up); `mvhd` is the largest `tkhd` and `mehd` equals it. These rules were
    already in place and need no change.
  - A/V offset: `P_c - mt_c = P_s - mt_s`, exact.
- `sidx`: the first reference's `earliest_presentation_time` is `max(0, cts - media_time) + E'_v`
  with `E'_v = (2 * E * ts_v + mvhd_ts) / (2 * mvhd_ts)`, within 1 tick. The tolerance is for this
  value only, since players round it differently (FFmpeg to nearest, Chrome MSE down).
- `samples` bit 3 (audio, `mebx`, `tmcd`): decode times equal the source's.
- Source refusals, `Unsupported(Timing)`: a lead before an edit with `media_time > 0` (the test is
  now `E > 0`); and a video lead with `S > 0`, since the copy would carry `[(E, -1), (seg, S)]`.
  A copy shifted by `E'` is therefore refused, with the edit shifted to match or not.

## Tests

Unit tests in `src/timing.rs` and `src/tracks.rs`, on byte-built files:

- Positive: `E = 26`, `mvhd_ts` 1000, `ts` 600, `S = 0`, kept `q` 10 to 50: copy
  `[(26, -1), (100, 0)]`, `cts = pts`, `tkhd` 126. The same with `E = 5` at `ts` 100, and audio at
  44.1 kHz and 48 kHz behind an empty edit of 26.
- Negative: no empty edit; `E` off by 1; the old `segment_duration` `seg + E`; `media_time` off by
  1; a media rate of 2 on the empty edit; an empty edit in the copy of a source with none or with
  `E = 0`; the samples shifted by `E'`; for audio, no empty edit, `E` 25, and 76 for 50.
- `sidx`: EPT off by 1 passes, off by 2 fails, and the EPT without the lead fails.
- Refusal: the positive vector with `S = 10` (copy `[(26, -1), (100, 10)]`).
