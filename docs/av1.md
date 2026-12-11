# AV1 bitstream checks

`av1::check` checks the AV1 bitstream of a copy against its HEVC source: the `av1C` and the
sequence header, the colour, the frame size, the frame structure, the sample flags, the declared
level, the AV1 Annex A limits with the byte-rate cap, and the `btrt`. The source facts come from
its `hvcC`, read with hevc-rs's `probe_hvcc`; the copy is read with av1-rs's `HeaderReader` and
with the crate's own OBU walk. Specs: AV1 (OBUs 5.3 and 6.2, the sequence header 5.5, the frame
header 5.9, Annex A.3), AV1-ISOBMFF (`av1C` 2.3), H.265 (the SPS 7.3.2.2, the profiles A.3) and
ISO/IEC 14496-15 (`hvcC` 8.3.3).

## API

```rust,ignore
pub struct Av1 {
    pub config: Check, pub colour: Check, pub size: Check, pub frames: Check,
    pub flags: Check, pub level: Check, pub limits: Check, pub btrt: Check,
}

vidgate::av1::check(source: impl Read + Seek, copy: impl Read + Seek, cap: Option<u32>,
                    limits: &Limits, cancel: &AtomicBool) -> Result<Av1, Error>
```

`cap` is the short-side cap the copy was made with (`None`: the full-resolution opt-in); the
expected copy size is `scale::size` of the source SPS size.

A problem in the source is an `Err`; a problem in the copy is a failed `Check` (except a copy
that cannot be read: `Container`, `Malformed`, `Io`, `LimitExceeded`, `Cancelled`). A copy
without exactly one video track with one `av01` entry and a parsed `av1C` fails `config` bit 0,
and the other checks do not run (`ran: false`). When the reader refuses a copy unit, `frames`
fails, the bitstream walk stops there, and `flags` and `limits` do not run; `level` and `btrt`
still cover every sample.

| Check | `summary[0]` | `summary[1]` |
|---|---|---|
| `config`, `size`, `frames`, `flags`, `limits`, `btrt` | bitmask of the failed rules | decode index of the first failing copy sample, or -1 (`btrt`: below) |
| `colour` | bitmask | the sequence header's `primaries << 33 \| transfer << 17 \| matrix << 1 \| color_range` |
| `level` | 0 on pass, 1 + the index of the failed `level::Limit`, or -1 | `seq_level_idx[0]` |
| `btrt` | bitmask | the `maxBitrate` worked out from the samples |

## Source checks (errors), in order

1. Not exactly one video track (handler `vide` or `pict`): `Unsupported(VideoTrackCount)`.
2. A video track with other than one sample entry: `Unsupported(SampleEntryBox)`.
3. An entry other than `hvc1` or `hev1`, or one without a parsed `hvcC`: `Unsupported(Codec)`.
4. The hevc-rs probe of the `hvcC` payload fails: 4:2:2, 4:4:4, a depth above 12 or a range
   extension tool: `Unsupported(ChromaOrDepth)`; invalid data, or no SPS: `Malformed`; its
   width, height or picture size limits: `Unsupported(Size)`; its allocation limit:
   `LimitExceeded`; the cancel flag: `Cancelled`; anything else (the multilayer, 3D and SCC
   extensions): `Unsupported(Codec)`.
5. An SPS that is not 4:2:0 at 8 or 10 bits with equal luma and chroma depths:
   `Unsupported(ChromaOrDepth)`.
6. `hvcC` bytes 1 to 12 (profile space, tier, profile, the compatibility and constraint flags,
   the level) that differ from the SPS, or a shorter record: `Unsupported(SampleEntryBox)`.
7. A profile other than Main, Main 10, Main Intra and Main 10 Intra: `Unsupported(ChromaOrDepth)`.
   `general_profile_idc` 1 or compatibility flag 1, 2 or flag 2, or 4 or flag 4 with constraint
   flags 43 to 36 equal to the H.265 Table A.2 row of Main Intra or Main 10 Intra
   (`general_lower_bit_rate_constraint_flag` either).
8. No VUI; primaries other than 1 or 9, transfer other than 1, 13, 14, 15 or 18, or matrix
   other than 1 or 9; a chroma sample location type above 5; a source `nclx` or `nclc` `colr`
   whose code points differ from the VUI's, or an `nclx` whose range differs:
   `Unsupported(Colour)`. An ICC `colr`, or none, passes.
9. An entry size other than the SPS's cropped size: `Unsupported(SampleEntryBox)`.
10. `scale::size` refuses the size or the cap: `Unsupported(Size)`.

All of them run before the copy is read. The expected `chroma_sample_position` is 2 for a chroma
sample location type of 2 and 1 otherwise (`scale::siting`).

## Rules

**`config`**: the `av1C` and the sequence header. The sequence header checked is that of
`configOBUs`, else of the first unit that has one.

| Bit | Fails when |
|---|---|
| 0 | not one video track with one `av01` entry and a parsed `av1C` (the other checks then skip) |
| 1 | `configOBUs` is not exactly one sequence header OBU, or the reader refuses it |
| 2 | an `av1C` field (profile, level, tier, depth, monochrome, subsampling, `chroma_sample_position`) differs from the sequence header |
| 3 | not profile 0, tier 0, 4:2:0, one operating point with `operating_point_idc` 0 and no still picture; or a frame with a `temporal_id` or `spatial_id` |
| 4 | the bit depth is not the source's |
| 5 | a sample's sequence header OBU is not `configOBUs` byte for byte |
| 6 | `film_grain_params_present` |
| 7 | timing info, a decoder model, frame ids or superres enabled |

**`colour`**: the sequence header against the source VUI.

| Bit | Fails when |
|---|---|
| 0 | the primaries, transfer or matrix differ |
| 1 | `color_range` differs from `video_full_range_flag` |
| 2 | `chroma_sample_position` is not the expected one |
| 3 | the copy `colr` is not `nclx` with the VUI's codes and range |

**`size`**

| Bit | Fails when |
|---|---|
| 0 | a frame's `UpscaledWidth` x `FrameHeight` is not the expected copy size |
| 1 | a frame uses superres (`SuperresDenom` not 8, or `FrameWidth` not `UpscaledWidth`) |
| 2 | a render size differs from the frame size |
| 3 | the sample entry size is not the expected copy size |
| 4 | the sequence header's largest frame size is not the expected copy size |

**`frames`**: each sample is one temporal unit.

| Bit | Fails when |
|---|---|
| 0 | the reader refuses a unit (other than at an inter frame) |
| 1 | an inter frame |
| 2 | a hidden key frame |
| 3 | a `show_existing_frame` of a key or intra-only frame |
| 4 | a unit without exactly one shown frame |
| 5 | the own OBU walk fails: an OBU past the sample, a truncated LEB128, or an OBU other than a sequence header, frame header, tile group, metadata, frame or redundant frame header (a temporal delimiter, a tile list, padding) |
| 6 | the own walk's frame or metadata OBU count differs from the reader's |
| 7 | a metadata OBU not after a sequence header and before the first frame OBU |

**`flags`**: the fragment sample flags (ISO/IEC 14496-12 8.8.3.1) against the unit.

| Bit | Fails when |
|---|---|
| 0 | the sample has no fragment flags |
| 1 | `sample_is_non_sync_sample` is set when the first frame header is a shown key frame (not a `show_existing_frame`) after a sequence header OBU, or clear when it is not |
| 2 | `sample_depends_on` is not 2 for a unit of key and intra-only frames, or not 1 otherwise |
| 3 | `sample_is_depended_on` is not 2 when every frame has `refresh_frame_flags` 0, or not 1 otherwise |
| 4 | another flag bit is set |

**`level`**: `level::check` of `seq_level_idx[0]` (`docs/level.md`) with the sequence header's
largest frame size, the timescale, the smallest presentation-time gap and the most frames in a
1 s window. -1 for a timescale of 0 or presentation times that are not strictly increasing.

**`limits`**: AV1 Annex A.3 at the declared level, Main tier; it does not run for a level outside
the table or a timescale of 0. With `U = (W * H * 15) >> 3` of the unit's largest frame, `B` its
frame header, tile group, frame and metadata OBU bytes minus 128, `n` the samples of its decoded
frames, `gap` the decode-time gap to the next unit (the last unit takes the gap before it; a
single unit has none, so bits 1 and 4 do not apply), and the 1 s windows `(t - ts, t]` over
decode times:

| Bit | Fails when |
|---|---|
| 1 | `n * ts > MaxDecodeRate * gap` |
| 2 | frame headers in a window above `MaxHeaderRate` |
| 3 | `5 * U < 4 * B` |
| 4 | `U * MaxDisplayRate * gap < B * MainCR * n * ts` (an overflow of the right side fails) |
| 5 | a frame's tiles above `MaxTiles`, or tile columns above `MaxTileCols` |
| 6 | tiles in a window above `MaxTiles * 120` |
| 7 | a frame under 16 x 16, a tile (cropped to the frame) under 8 x 8, a tile other than the rightmost under 64 wide (128 with superres), `TileWidth * SuperresDenom / 8` above 4096, or a tile above 4096 x 2304 (`TileWidth` and `TileHeight` not cropped) |
| 8 | the largest tile (not cropped) so far times the most frame headers in a window so far above 588,251,136 |
| 9 | `8 * bytes` in a window above `MainMbps` (the byte-rate cap, rate design section 6) |
| 10 | a window of more than 301 samples |

Bit 0 is not used. A redundant frame header and a `show_existing_frame` are not frame headers
here.

**`btrt`**: the copy entry's `btrt` against the samples, by the isobmff-rs writer's rules.

| Bit | Fails when |
|---|---|
| 0 | there is no `btrt` |
| 1 | `bufferSizeDB` is not the largest sample |
| 2 | `maxBitrate` is not 8 times the most bytes in a 1 s window `(t - ts, t]` over decode times |
| 3 | `avgBitrate` is not `ceil(8 * total * ts / duration)` with the `mdhd` duration, or 0 for a duration of 0 |

## Memory and cancel

What isobmff-rs charges for the two movies, the `s_max` window of 301 presentation times and the
window ring of 301 entries (about 20 KiB), all charged to `Limits::max_alloc`. Of the rest, a
quarter each goes to the copy sample walk, the av1-rs reader (half its working memory, half its
metadata) and the `configOBUs`, the copy sample buffer and the facts av1-rs returns for one unit.
The source `hvcC` is read whole, and hevc-rs gets what is left for its probe. Nothing grows with
the number of samples. The cancel flag is checked in every isobmff-rs walk, by av1-rs before
every OBU, and at every copy sample.

## Choices

- `level` uses the sequence header's largest frame size, which the `size` rules hold to the
  expected copy size.
- After the reader refuses a unit, the window and timing walk goes on for `level` and `btrt`.
- `B` counts frame header, tile group, frame and metadata OBUs; redundant frame headers are left
  out.
- The window ring holds 301 samples; when full it drops the oldest and fails `limits` bit 10,
  since a window that size fails the header rate at every level. The `btrt` `maxBitrate` peak
  then leaves out the dropped samples too, so `btrt` bit 2 can fail on a writer's correct value;
  such a copy fails `limits` unless its level is outside the table.
- A unit of key or intra-only frames is expected to depend on no sample, even when its only
  frame is a `show_existing_frame` of a frame from an earlier sample; `frames` bit 3 fails
  such a unit.
- A range extension tool in the SPS or PPS is `ChromaOrDepth`; the multilayer, 3D and SCC
  extensions are `Codec`. The hevc-rs size limits are `Size`.

## Tests

Unit tests in `src/av1.rs`, on sources built by the byte builders of `src/boxes.rs` (a 64x48
`hvc1` entry whose `hvcC` holds a written SPS) and copies written by isobmff-rs's `MovieWriter`
from av1-rs encodes at 32x24, or from hand-written sequence and frame headers:

- The pass case: every check runs and passes, `level` `[0, 0]`, `colour` `[0, BT.709]`.
- Each source error above, from an SPS builder or a patched byte, and a cap of 8.
- One copy failure per rule bit, with its exact bitmask: two sequence headers in
  `configOBUs`, an `av1C` level, a frame with `temporal_id` 1, a 10-bit source, a sample with
  another sequence header, film grain and superres in `configOBUs`; each `colour` bit; a 34-wide
  frame, superres, a render size, the entry size and the sequence header's largest size; a
  truncated metadata OBU, an inter frame, a hidden key frame shown by `show_existing_frame`, two
  frames in a unit, a temporal delimiter, a metadata OBU after the frame; the sync,
  `sample_depends_on` and `sample_is_depended_on` flags (bits 0 and 4 on the rule alone, since the
  writer refuses such flags); gaps of 1 tick, presentation times not increasing, a timescale of
  0, levels 5.0 and 31; each `btrt` field one off in both directions and no `btrt`.
- AV1 Annex A vectors: 640x360 at level 2.1 with a gap of 20 at 600 passes at `B` = 261,360 and
  fails bit 4 at 261,361; 375,000 bytes in a window at 2.1 pass and 375,001 fail bit 9; 150
  frame headers in a window at 2.0 pass and 151 fail bit 2; the decode rate, tile counts, tile
  rate and tile size rate; the tile geometry rules; the lookahead gaps; the window bounds and a
  full ring.
- The profile rule (Main Intra, Main 10 Intra, `lower_bit_rate` either, Main 12 Intra and Main
  Still Picture refused) and `hvcC` bytes against the SPS.
- The own OBU walk, `max_alloc` 0, the budget one byte below what the check needs, and the
  cancel flag.
