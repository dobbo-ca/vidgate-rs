# AV1 bitstream checks

`av1::check` checks the AV1 bitstream of a copy against its HEVC or H.264 source: the `av1C` and
the sequence header, the colour, the frame size, the frame structure, the sample flags, the
declared level, the AV1 Annex A limits with the byte-rate cap, the `btrt`, and the metadata OBUs
against the source's SEI messages. The source facts come from its `hvcC`, read with hevc-rs's
`probe_hvcc` (an H.264 source: its `avcC`, with h264-rs's `probe_avcc`; H.264 sources, below),
and from the crate's own scan of the source samples' NAL units; the copy is read with av1-rs's
`HeaderReader` and with the crate's own OBU walk. Specs: AV1 (OBUs 5.3 and 6.2, the sequence
header 5.5, metadata 5.8 and 6.7, the frame header 5.9, Annex A.3), AV1-ISOBMFF (`av1C` 2.3),
H.265 (NAL units 7.3.1, the SPS 7.3.2.2, SEI 7.3.5 and D.2, the profiles A.3), H.264 (the SPS
7.3.2.1, the VUI E.1) and ISO/IEC 14496-15 (`avcC` 5.3.3, `hvcC` 8.3.3).

## API

```rust,ignore
pub struct Av1 {
    pub config: Check, pub colour: Check, pub size: Check, pub frames: Check,
    pub flags: Check, pub level: Check, pub limits: Check, pub btrt: Check,
    pub metadata: Check,
    pub q_idx: Option<QIdx>,
}
pub struct QIdx { pub min: u8, pub max: u8, pub lowered: u64 }

vidgate::av1::check(source: impl Read + Seek, copy: impl Read + Seek, params: &Params,
                    limits: &Limits, cancel: &AtomicBool) -> Result<Av1, Error>
```

`params` are the copy's parameters, the same values the encoder was given (`docs/record.md`).
`params.full_frame_rate` is the full-frame-rate opt-in, as for `timing::check`: it decides which
source frames are kept, and so which SEI messages each copy sample carries.
`params.short_side_cap` is the short-side cap the copy was made with (`None`: the
full-resolution opt-in); the expected copy size is `scale::size` of the source SPS size. A `q`
above 100 or an `r` above 2 is `InvalidParams`, before anything is read.

`q_idx` is report-only: no check reads it. It holds the lowest and highest `base_q_idx` (AV1
5.9.12) of the copy's frame headers, `show_existing_frame` left out, and `lowered`, the frames
whose `base_q_idx` is not the one of `params.q`: the frames the encoder rate cap coded at a lower
quality (with `r` above 0 the encoder starts below `q`, so every frame). It is `None` when no
frame header was read. The `base_q_idx` of a quality `q` is av1-rs's encoder mapping for 4:2:0
(a private function there; the crate keeps a copy with golden vectors): with `k` 45 at 8 bits
and 51 at 10 (the source depth), `255 - (255 - k) * q / 85` up to 85 and
`k - (k - 1) * (q - 85) / 15` above, in integers, `q` above 100 taken as 100. Quality 85 and
70, 55, 40 and 25 below it give 45, 83, 120, 157 and 194 at 8 bits and 51, 87, 123, 159 and 195
at 10. Quality 75 and the encoder rate cap's steps below it (60, 45) give 70, 107 and 144 at 8
bits and 75, 111 and 147 at 10.

A problem in the source is an `Err`; a problem in the copy is a failed `Check` (except a copy
that cannot be read: `Container`, `Malformed`, `Io`, `LimitExceeded`, `Cancelled`). A copy
without exactly one video track with one `av01` entry and a parsed `av1C` fails `config` bit 0,
and the other checks do not run (`ran: false`). When the reader refuses a copy unit, `frames`
fails, the bitstream walk stops there (a switch frame stops it too), and `flags`, `limits` and
`metadata` do not run; `level` and `btrt` still cover every sample. The source is read to its
end in every case, so a source error in a late sample is always an `Err`.

| Check | `summary[0]` | `summary[1]` |
|---|---|---|
| `config`, `size`, `frames`, `flags`, `limits`, `btrt`, `metadata` | bitmask of the failed rules | decode index of the first failing copy sample, or -1 (`btrt`: below) |
| `colour` | bitmask | the sequence header's `primaries << 33 \| transfer << 17 \| matrix << 1 \| color_range` |
| `level` | 0 on pass, 1 + the index of the failed `level::Limit`, or -1 | `seq_level_idx[0]` |
| `btrt` | bitmask | the `maxBitrate` worked out from the samples |

## Source checks (errors), in order

1. Not exactly one video track (handler `vide` or `pict`): `Unsupported(VideoTrackCount)`.
2. A video track with other than one sample entry: `Unsupported(SampleEntryBox)`.
3. An entry other than `hvc1`, `hev1` or `avc1` (H.264 sources, below), or an `hvc1` or `hev1`
   one without a parsed `hvcC`: `Unsupported(Codec)`.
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
8. No VUI; primaries other than 1, 2, 5, 6 or 9, transfer other than 1, 2, 6, 13, 14, 15, 16
   or 18, or matrix other than 1, 2, 5, 6 or 9 (each field on its own; a VUI with no colour
   description is 2, 2, 2); a chroma sample location type above 5; a source `nclx` or `nclc`
   whose code points differ from the VUI's, or an `nclx` whose range differs:
   `Unsupported(Colour)`. An ICC `colr`, or none, passes.
9. An entry size other than the SPS's cropped size: `Unsupported(SampleEntryBox)`.
10. `scale::size` refuses the size or the cap: `Unsupported(Size)`.
11. The entry is walked by the crate's own reader (`entry::walk`, as for `tracks`); an entry the
    walk fails (`entry::Fail`): `Unsupported(SampleEntryBox)`. The payloads of its first `mdcv`
    and `clli` are kept.
12. The `hvcC` arrays: a record that does not parse, a NAL unit length size of 3, or an SPS or
    PPS whose id does not parse: `Malformed`; its SPS and PPS NAL units are kept for the
    pictures that use them (below); the messages of each prefix SEI NAL unit wait for the first
    picture, as below.

Then the sound description rule and the `chan` rule of `docs/tracks.md` (source check 10) for
each audio `mp4a` entry of the source: `Unsupported(AudioCodec)`, or `Malformed` for a `chan` the
own reader cannot read. Last of these, the rules of `docs/tracks.md` source check 11 for the
tracks after the video and their `tref` boxes: `Unsupported(TrackType)`,
`Unsupported(SampleEntryBox)`, `Unsupported(Container)`, `Unsupported(Timing)`, or `Malformed`
for a `tref` the own reader cannot read.

All of them run before the copy is read. The expected `chroma_sample_position` is 2
for a chroma sample location type of 2 and 1 otherwise (`scale::siting`). Then, as the source is
walked:

13. The first walk (rate design section 1), as for `timing::check`: a timescale of 0, a
    presentation time outside `i64` or a reorder deeper than 16 frames: `Unsupported(Timing)`;
    an edit list shape that `timing::check` refuses: `Unsupported(EditList)`.
14. The SEI scan of each sample, in decode order: a NAL unit length past the sample, a NAL unit
    shorter than its 2-byte header, `forbidden_zero_bit` set or `nuh_temporal_id_plus1` 0:
    `Malformed`; then the SEI rules and the SPS rule below.

**SPS of each picture** (as vidcopy-rs checks each picture's SPS): the scan keeps the last SPS
of each `sps_seq_parameter_set_id` and the SPS id of each PPS, from the `hvcC` and the samples.
The first slice segment of each picture names its PPS, and so its SPS; an id that does not
parse, or a PPS or SPS not yet seen: `Malformed`. That SPS is probed with hevc-rs and checked
against the first SPS of the `hvcC` the first time a picture uses it. An SPS no picture uses is
not checked. A probe error maps as in step 4; not 4:2:0 at 8 or 10 bits with equal luma and
chroma depths, or another depth: `Unsupported(ChromaOrDepth)`; another cropped size:
`Unsupported(Size)`; no VUI, or other primaries, transfer, matrix, `video_full_range_flag` or
`chroma_sample_loc_type_top_field`: `Unsupported(Colour)`.

## H.264 sources

An `avc1` entry with an `avcC` (ISO/IEC 14496-15 5.3.3.1) is an H.264 source; `avc3` and the
other entry types stay `Unsupported(Codec)`. The errors and the refusals are vidcopy-rs's, but
for interlace (below). The steps above change as follows:

- Step 3: an `avc1` entry without an `avcC` as its first configuration child is
  `Unsupported(Codec)`.
- Steps 4 to 7: h264-rs's `probe_avcc` reads the first SPS of the record. A profile, chroma
  format or depth it does not take (High 10, 4:2:2 and 4:4:4 are profiles of their own):
  `Unsupported(ChromaOrDepth)`; invalid data, or no SPS: `Malformed`; its size and allocation
  limits: `LimitExceeded`; any other feature it refuses: `Unsupported(Codec)`. The profile and
  level bytes of the record are not compared.
- Steps 8 to 10: as for HEVC, with the cropped size of the SPS.
- Step 11: the same walk. An entry with a `dvcC` or `dvvC` is `Unsupported(DolbyVision)`: the
  Dolby Vision 8.4 rules are HEVC's. The payload of `pasp` is kept too.
- Step 12: the record holds no SEI message. A record that does not parse, or a NAL unit length
  size of 3, is `Malformed`.
- Step 14: the SEI scan reads the one-byte NAL unit header; `forbidden_zero_bit` set, or a NAL
  unit of no bytes, is `Malformed`.

**SPS rule.** Every SPS NAL unit, in either list of the `avcC` (h264-rs takes one from both)
and in a sample, is checked against the first: the depth (`ChromaOrDepth`), the cropped size
(`Size`), the colour fields of the VUI (`Colour`) and the sample aspect ratio
(`SampleEntryBox`). HEVC checks only the SPS a picture uses; this is stricter.

**Interlace.** An SPS with `frame_mbs_only_flag` 0, in the `avcC` or in a sample, is
`Unsupported(Codec)`, with MBAFF or without, also when every picture is a frame. h264-rs decodes
such frames, so the two fields of an interlaced picture would be scaled together and the scores
would not see it. h264-rs's `Info` does not hold the flag: vidgate reads the SPS up to it, after
h264-rs has accepted the SPS, for the profiles h264-rs takes at its pin (another profile is
refused too).

**Sample aspect ratio.** The copy's only source of it is the entry's `pasp`, so a VUI ratio
other than 1:1 needs a `pasp` of the same ratio, else `Unsupported(SampleEntryBox)`. An
unspecified or reserved `aspect_ratio_idc` needs none.

**SEI.** The picture of a sample starts at its first slice (NAL unit type 1 or 5) and takes the
messages before it; a SEI NAL unit (type 6) after it waits for the next picture, as in h264-rs.
The messages take the mapping of SEI rules below, but payloadType 132 is no picture hash in
H.264 and is dropped. h264-rs keeps every message, so one past the 1 MiB of a picture is
`LimitExceeded`, not left out; a malformed SEI NAL unit is `Unsupported(Sei)`, not
`Malformed`.

`av1::check` does not decode. What only the decoder refuses (a `frame_num` gap, a
picture its slices do not cover, a first picture that is not IDR, a picture timing time code)
is refused by the reference path (`docs/reference.md`), as for HEVC.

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
| 4 | Dolby Vision 8.4 source (copy check 6): the sequence header is not 10-bit with primaries 9, transfer 18 and matrix 9, or the `colr` is not `nclx` with those codes. Equal colour alone would pass a BT.709 copy of a BT.709 source |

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
| 0 | the reader refuses a unit (an inter frame whose header is broken or has no valid reference too) |
| 1 | a switch frame; the walk stops there, as at bit 0 (inter frames are accepted) |
| 2 | a hidden key frame |
| 3 | a `show_existing_frame` of a key or intra-only frame |
| 4 | a unit without exactly one shown frame |
| 5 | the own OBU walk fails: an OBU past the sample, a truncated LEB128, or an OBU other than a sequence header, frame header, tile group, metadata, frame or redundant frame header (a temporal delimiter, a tile list, padding) |
| 6 | the own walk's frame or metadata OBU count differs from the reader's |
| 7 | a metadata OBU before the sequence header OBU of a sample that has one, before a hidden frame's frame or frame header OBU (`show_frame` 0, `show_existing_frame` 0), inside any frame (between a frame header OBU and its tile group OBUs), or after the shown frame's (the one frame header that shows a frame); a sample without a hidden frame carries its metadata OBUs before its first frame header, as before. Reason (accepted in review): AV1 7.5 lets metadata OBUs appear in any order in a temporal unit, but common decoders (libdav1d) attach metadata to the next frame they decode, so metadata before a hidden frame goes to that frame and the shown frame loses it. The gate's own decode gives every metadata OBU of a unit to its output frame, so the payload check alone does not catch that order. |
| 8 | the first sample has no sequence header OBU |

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
| 9 | `8 * bytes` in a window above the byte-rate cap (rate design section 6): `MainMbps`, or for a Dolby Vision 8.4 source the lower of `MainMbps` and the main-tier rate of the copy's Dolby Vision level (copy check 8) |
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

**`metadata`**: copy sample `i` against kept source frame `i`, in presentation order. The kept
frames are those of `timing::check` (the reorder heap of 17 and the keep rule, rate design
sections 4 and 5, with `opt_in`). Each copy sample's metadata OBU payloads, in bitstream order, are
compared raw with the expected list of its kept frame: `leb128(metadata_type) ++ data ++ 0x80`,
as av1-rs writes them.

| Bit | Fails when |
|---|---|
| 0 | the metadata OBU payloads differ from the expected list (a payload, the order or the count) |
| 1 | the number of persisting updates changes on a sample that is not a sync sample whose first frame header is a shown key frame after a sequence header |
| 2 | the number of copy samples is not the number of kept frames |
| 3 | Dolby Vision 8.4 source: not exactly one metadata OBU of type 4 (ITU-T T.35), or its T.35 bytes are not the Dolby prefix, an EMDF wrapper dovi-rs `rpu_from_t35` reads, a payload of 6 to 512 bytes and a size of payload + 14 (+ 15 from 256) |
| 4 | Dolby Vision 8.4 source: the copy's RPU does not parse (dovi-rs `Rpu::parse`, the CRC included), or differs from the expected RPU with `rpu_data_crc32` and `trailing_zeroes` set equal |
| 5 | Dolby Vision 8.4 source: `Rpu::write` of the copy's parsed RPU is not the copy's RPU bytes |

**Dolby Vision 8.4 source** (copy checks 3 to 5; `docs/tracks.md`, source check 6). Each
source sample's RPU is read with its SEI messages, by the source check's rules, and held until
its frame leaves the reorder heap (at most 32 at once, else `Unsupported(DolbyVision)`). When
the keep rule decides a frame, the scene-cut rule runs: a `scene_refresh_flag` of 1 on a
dropped frame moves to the next kept frame, which must have DM data (else
`Unsupported(DolbyVision)`). Each kept frame gets an expected RPU, built by the crate:

- the source RPU, with `scene_refresh_flag` 1 when a cut moved onto it;
- when the copy size differs from the source's cropped size, each L5 active area offset in its
  CM v2.9 DM data scaled: left and right by the widths, top and bottom by the heights,
  `(2 * v * to + from) / (2 * from)` (half up), at most 8191; L1, L3, L4 and every other field
  are kept;
- `trailing_zeroes` 0.

The expected T.35 metadata OBU of that frame is appended last to its expected list (the order
of the copy: the messages above, then the RPU). Its payload is `04`, the T.35 bytes, `80`. The
T.35 bytes are the crate's own wrapper (`dolby::t35`, never dovi-rs's writer): the prefix
`B5 00 3B 00 00 08 00` (country, provider and provider-oriented codes), the 27-bit EMDF header
`0x01BE6841`, the payload size as `variable_bits(8)` in its shortest form (9 bits up to 255, 18
from 256), the payload, the 17-bit EMDF footer `0x400`, then 1-bits to the byte boundary: the
payload plus 14 bytes, or plus 15 from 256, and the OBU payload plus 16 or 17. The payload is
the source RPU's own bytes without `0x19` and its trailing zero bytes when the expected RPU
equals the parsed source RPU (no cut moved, no L5 change), else `Rpu::write` of the expected
RPU without `0x19`. A payload outside 6 to 512 bytes, or an expected RPU that does not write,
is `Unsupported(DolbyVision)`: no copy can carry it. A test under `tests/` compares the
wrapper with dovi-rs's `t35_from_rpu`, which the crate does not call.

Each copy sample is then checked three ways, so that dovi-rs's writer is never the only judge:
bit 0 compares the OBU raw with the expected one (with no writer at all whenever the expected
RPU equals the source's); bit 4 compares the copy's parsed RPU with the expected RPU; bit 5
writes the copy's parsed RPU back and compares the bytes. A copy sample with one RPU per frame
and as many samples as kept frames (bit 2) has as many RPUs as kept source frames. dovi-rs's
`Cancelled` stops the check; every other dovi-rs error on the copy's OBU, `LimitExceeded`
included, is the bit of its step (bit 3 for `rpu_from_t35`, 4 for `Rpu::parse`, 5 for
`Rpu::write`). The copy's input is bounded (the T.35 bytes at most 527, each call 1 MiB), so a
`LimitExceeded` there comes from a size the copy's bytes declare, such as an EMDF payload size
of 64 KiB or more: a fault of the copy, not of the run. On the source side `LimitExceeded`
still stops the check.

## SEI rules

The scan groups the SEI messages of layer 0 by picture as hevc-rs's decoder does. A picture
starts at a VCL NAL unit (types 0 to 9 and 16 to 21; the reserved VCL types are skipped) with
`first_slice_segment_in_pic_flag`, and ends with its sample or at an end of sequence or end of
bitstream NAL unit (36, 37). A prefix SEI (type 39) waits for the next picture; one between two
slice segments of a picture joins it. A suffix SEI (type 40) belongs to the sample's picture;
one with no picture is left out. The prefix SEI arrays of the `hvcC` wait for the first
picture; its suffix SEI arrays are left out. A sample without a picture has no messages. The
emulation prevention bytes are removed, and the messages are walked up to the last byte other
than 0; a message that does not fit ends the walk, and the messages before it stay. As in
hevc-rs, a message that would take a picture's messages (or the waiting ones) past 1 MiB, its
payload plus the size of hevc-rs's `SeiMessage` each, is left out.

Each picture, in presentation order and dropped pictures too, updates the persisting state:

| `payloadType` | Metadata OBU |
|---|---|
| 0, 1, 3, 6, 129, 130, 132 | none (dropped) |
| 137 MDCV, 24 bytes | type 2, persisting; another size: `Malformed` |
| 144 CLL, 4 bytes | type 1, persisting; another size: `Malformed` |
| 147, 148 | private type 6, `[payloadType] ++ payload`, persisting |
| 5, 136 | private type 6, `[payloadType] ++ payload`, this picture only |
| 4 with T.35 prefix `B5 00 3B` | `Unsupported(DolbyVision)`, in a Dolby Vision 8.4 source too: it carries its RPUs in NAL units of type 62, not in SEI (`docs/tracks.md`, source check 6) |
| any other | `Unsupported(Sei)` |

The MDCV (H.265 D.2.28 to AV1 5.8.4) takes the primaries from the order green, blue, red to red,
green, blue; each chromaticity is `v * 65536 / 50000`, the maximum luminance `v * 256 / 10000`
and the minimum `v * 16384 / 10000`, each rounded half up; a value AV1 cannot hold (a
chromaticity of 50000 or more, a minimum luminance of 262,144 cd/m2 or more) is
`Unsupported(Sei)`. The CLL is copied as is.

A kept frame's list is MDCV, CLL, 147 and 148 as in effect after its picture, then the
picture's own 5 and 136 in bitstream order. An exact repeat of a 5 or 136 (same type, same
payload bytes) on one picture is expected once, at the place of the first in bitstream order:
x265 with `repeat-headers` (on whenever `master-display` or `max-cll` is set) writes its info
SEI (5) in the `hvcC` and again in band in the first access unit, and the decoder gives the
first picture both. A repeat on a later picture is that picture's own, and messages that differ
in type or in any byte all stay (accepted in review, 2026-12-17). A persisting message on a
dropped picture carries to the kept frames after it; a 5 or 136 on a dropped picture is lost.
An update that changes a persisting message counts once (`metadata` bit 1); a change and a
change back count twice. No TIMECODE OBU (type 5) is expected.

A message of type 137 (MDCV) or 144 (CLL) must equal, byte for byte, the payload of the source
entry's `mdcv` or `clli` when the entry has that box; a difference is `Unsupported(Colour)` (the
colour allow-list decision). The rule runs after the picture's update, so the same picture's
errors (`Malformed`, `Unsupported(Sei)`, `Unsupported(DolbyVision)`) come first, and on every
picture, dropped ones too. There is no presence rule: a box with no message, or a message with
no box, passes. A box of another size has no rule of its own; it can never equal a valid
message.

## Memory and cancel

What isobmff-rs charges for the two movies, the reorder heap of 17, the 17 entries of held SEI
messages, the `s_max` window of 301 presentation times and the window ring of 301 entries (about
20 KiB), all charged to `Limits::max_alloc`. Of the rest, a quarter each goes to the copy sample
walk, the av1-rs reader (half its working memory, half its metadata) and the source sample walk;
of the last quarter, half goes to the `configOBUs`, the copy sample buffer and the facts av1-rs
returns for one unit, and half to the SEI messages of the samples in the heap, the persisting
messages in effect, one frame's expected list and the NAL unit being read. The source `hvcC` is
read whole, and hevc-rs gets what is left for each probe. The source entry is walked by the
crate's own reader (24 bytes per child), and the payloads of its `mdcv` and `clli` are held for
the whole walk. A Dolby Vision 8.4 source also charges, before the quarters, the at most 32
RPUs held with the NAL unit payload of each (1 MiB and 64 KiB each), the RPU sample read
(128 KiB and a 1 MiB dovi-rs call) and three dovi-rs calls of 1 MiB for one frame's expected
RPU and the copy's RPU, about 38 MiB; its expected T.35 OBU is in the frame's expected list,
and its copy samples are walked once more, with a 301-entry window, for the Dolby Vision level.
Nothing grows with the number of samples. The cancel flag is checked in every isobmff-rs walk,
by av1-rs before every OBU, at every copy sample and at every source NAL unit.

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
- A copy may code inter frames (av1-rs's video encoder does, from a key frame at an interval).
  The first unit and every sync sample carry the sequence header (a key unit without one is
  non-sync); an inter unit is not sync, depends on a sample (`sample_depends_on` 1), and its
  `sample_is_depended_on` is 1 (depended on) when `refresh_frame_flags` is not 0, else 2 (not
  depended on). A sequence header on a sample must equal `configOBUs` (`config` bit 5). The
  persisting messages are on every unit, so an inter unit carries a repeat of them; a change is
  allowed on a sync key frame only (`metadata` bit 1). A switch frame is still refused
  (`frames` bit 1).
- The byte-rate cap (`limits` bit 9) covers every sample, inter units included: for each sample
  the bytes of the samples whose decode time lies in `(t - ts, t]`, times 8, are at most
  the cap. The cap is `MainMbps` of the level; for a copy of a Dolby Vision 8.4 source it is
  `min(MainMbps, main-tier rate of the copy's Dolby Vision level L)`, `L` as `tracks.dolby`
  finds it from the copy's size and timing (`docs/tracks.md`, `dolby`; the rates are in
  `docs/level.md`), read in one more walk of the copy's samples before the main one. With no
  `L` (times not increasing, or no level fits; `tracks.dolby` fails) the cap is `MainMbps`
  alone. At AV1 4.1 and below `MainMbps` is at most 20 Mbps and the Dolby Vision main tier at
  least 20, so the minimum binds only above 4.1 (5.0 allows 30 against level 04's 20); a unit
  test makes it bind. The copy of a source without Dolby Vision has no Dolby Vision signal
  (the `dolby` check of `tracks::check`), so no other cap applies to it. The window runs over
  decode times, which are the presentation times of a copy without reordering.
- A range extension tool in the SPS or PPS is `ChromaOrDepth`; the multilayer, 3D and SCC
  extensions are `Codec`. The hevc-rs size limits are `Size`.
- An SEI NAL unit, in a sample or in the `hvcC`, that is not one or more whole
  `sei_message()`s followed by exactly the 0x80 trailing byte is `Malformed`: the rule vidcopy-rs
  applies through the hevc-rs `strict_sei` option. That option also refuses a picture hash that no
  check could use; this check does not look at picture hashes (the reference path does).
  An `hvcC` suffix SEI is left out, as by vidcopy-rs.
- The SPS of a picture is checked in decode order as the sample is scanned, and its SEI
  messages in presentation order, so for a source with several errors the one returned can
  differ from vidcopy-rs's, which checks the format, size, colour and SEI of each picture in
  output order.
- RASL pictures hevc-rs skips after a CRA or BLA that starts the stream, and pictures whose
  `pic_output_flag` is 0, still take the waiting prefix SEI and are checked for their SPS. A
  suffix SEI after such a RASL picture is checked too, so a malformed one is `Malformed` here
  while vidcopy-rs, which has no open picture for it, leaves it out.
- The SEI messages are read in decode order and held for the 17 samples of the reorder heap,
  so each sample is read once; a sample's messages are freed when its frame leaves the heap.
- The NAL unit types 62 and 63 (Dolby Vision) are left to `tracks::check`.

## Tests

Unit tests in `src/av1.rs`, on sources built by the byte builders of `src/boxes.rs` (a 64x48
`hvc1` entry whose `hvcC` holds a written SPS) and copies written by isobmff-rs's `MovieWriter`
from av1-rs encodes at 32x24, or from hand-written sequence and frame headers:

- The pass case: every check runs and passes, `level` `[0, 0]`, `colour` `[0, BT.709]`,
  `q_idx` `{45, 45, 0}` at quality 85 and `lowered` 3 counted against quality 70.
- The `base_q_idx` mapping: the 8-bit and 10-bit vectors above, 0 to 255, 100 to 1, 255 taken
  as 100, and 93 between the steps; `q` 101 and `r` 3 are `InvalidParams`, `q` 100 with `r` 2
  passes.
- Each source error above, from an SPS builder or a patched byte, and a cap of 8.
- One copy failure per rule bit, with its exact bitmask: two sequence headers in
  `configOBUs`, an `av1C` level, a frame with `temporal_id` 1, a 10-bit source, a sample with
  another sequence header, film grain and superres in `configOBUs`; each `colour` bit; a 34-wide
  frame, superres, a render size, the entry size and the sequence header's largest size; a
  truncated metadata OBU, an inter frame header cut short, a switch frame (an inter frame
  passes), a first sample without a sequence header, a hidden key
  frame shown by `show_existing_frame`, two
  frames in a unit, a temporal delimiter, a metadata OBU after the frame; the sync,
  `sample_depends_on` and `sample_is_depended_on` flags (bits 0 and 4 on the rule alone, since the
  writer refuses such flags); gaps of 1 tick, presentation times not increasing, a timescale of
  0, levels 5.0 and 31; each `btrt` field one off in both directions and no `btrt`.
- AV1 Annex A vectors: 640x360 at level 2.1 with a gap of 20 at 600 passes at `B` = 261,360 and
  fails bit 4 at 261,361; 375,000 bytes in a window at 2.1 pass and 375,001 fail bit 9; 150
  frame headers in a window at 2.0 pass and 151 fail bit 2; the decode rate, tile counts, tile
  rate and tile size rate; the tile geometry rules; the lookahead gaps; the window bounds and a
  full ring.
- Inter copies, coded by av1-rs's video encoder (the dev-dependency feature `unstable-video`):
  `inter_copy_passes` (key units with the sequence header and inter units without it, both
  with the MDCV and CLL, pass every check); `late_metadata_on_an_inter_unit` (`frames` bit 7);
  `hidden_inter_units_dolby_vision` (hand-made frames: a T.35 between the hidden and the shown
  frame passes; before the hidden frame, after the shown frame or after a `show_existing_frame`
  fails `frames` bit 7);
  `persisting_change_on_an_inter_unit` (a CLL repeat on an inter unit passes, a changed CLL
  fails `metadata` bit 1).
- The profile rule (Main Intra, Main 10 Intra, `lower_bit_rate` either, Main 12 Intra and Main
  Still Picture refused) and `hvcC` bytes against the SPS.
- The own OBU walk, `max_alloc` 0, the budget one byte below what the check needs, and the
  cancel flag.
- The `metadata` vectors on sources built with SEI NAL units: a source with MDCV, CLL and two
  5s in the `hvcC` and on picture 0 and a 132 on each picture, and its copy, pass; a copy with
  CLL before MDCV, a 132 carried, one byte flipped, the trailing 0x80 missing, a TIMECODE OBU
  or the MDCV missing fails bit 0; with the info SEI in the `hvcC` and again in band on
  picture 0 (and in band on picture 1), the copy that carries it once on frame 0 and once on
  frame 1 passes, while a copy that carries it twice on frame 0, drops a 136 of the same bytes
  or a 5 one byte apart from frame 0, or drops it from frame 1 fails bit 0; two samples for
  three kept frames fail bit 2; an MDCV from a sample that is not sync fails bit 1 and `flags`
  bit 1; at 60 to 30 fps, the MDCV of a dropped picture goes on the kept frames after it and a
  dropped picture's 5 is lost (with the opt-in, all six frames are kept, and the copy fails
  bits 0 and 2); an MDCV order that follows presentation, not decode, order; prefix and suffix
  SEI grouped by picture, a layer 1 SEI skipped, a suffix SEI after an end of sequence left out.
- The source SEI errors: a Dolby Vision T.35; another T.35, types 45 and 256; an MDCV of 23 or
  25 bytes and a CLL of 3 or 5; an error on a dropped picture; a NAL unit length past the
  sample and a set `forbidden_zero_bit`; an SPS a picture uses of another size, depth or
  colour; an SPS replaced before the next slice, or after the last slice, passes; a slice of a
  PPS never sent (`Malformed`); an equal second `hvcC` SPS passes.
- In `src/sei.rs`: the MDCV of BT.2020 (x265 `master-display`) and Display P3 against
  vidcopy-rs's values, a chromaticity of 50000 and a minimum luminance of 262,144 cd/m2
  (`Unsupported(Sei)`), and 23 and 25 bytes (`Malformed`); CLL of 3 and 5 bytes (`Malformed`);
  types 4 (Dolby Vision), 45 and 256; the order of the list, the persisting slots and the
  update count; emulation prevention, the SEI walk and its malformed cases; the NAL unit
  header rules; the bytes the messages take and the 1 MiB drop; the SPS, PPS and slice
  parameter set ids.
- The allow-list: each of the three fields over codes 0 to 19 with the other two at 1, and a VUI
  with no colour description (2, 2, 2). `colour_codes_pass`: copies for (2, 2, 2), (5, 6, 5),
  (6, 6, 6) and (9, 16, 9) pass with `colour` `[0, codes]`.
- `mdcv_clli_boxes`: equal boxes and SEI pass, also with no SEI or with only one box; a box
  byte flipped, a different CLL box, a 25-byte box, a differing SEI on a dropped picture and a
  box with a 23-byte MDCV SEI (`Malformed`) or a chromaticity of 50000 (`Unsupported(Sei)`,
  the update runs first).
- `tests/copies.rs`: `colour_refusals` pairs `pq_mdcv_differ.mov` and `pq_boxes_differ.mov`
  with `pq_boxes.av1.mp4`: `Unsupported(Colour)`.
- `budget_and_cancel` runs both on the plain source and on an SEI source.
- Dolby Vision 8.4: `dolby_vision_copy` builds a source of a Main 10 BT.2020 HLG `hvcC`, a
  profile 8.4 `dvvC` and an RPU NAL unit (written by dovi-rs) in each sample, and a copy coded
  by av1-rs's video encoder at 10 bits that attaches the expected T.35 bytes to each frame as a
  metadata OBU of type 4: every check passes. A frame without the T.35 OBU, with two, with
  another provider-oriented code or with another RPU fails `metadata`; a BT.709 copy of a
  BT.709 source fails `colour` bit 4 alone. In `src/dovi_carry.rs`, `expected_rpus` covers the
  source body kept with its trailing zeros dropped, the L5 offsets scaled half up when the size
  halves (a copy that kept them fails bit 4), a cut on a dropped frame moved once, and a moved
  cut on a kept frame without DM data; `copy_side` covers each T.35 failure, a CRC failure and
  zero bytes after the terminator (only the raw compare sees them), and an EMDF size of 65536
  that makes dovi-rs return `LimitExceeded` (bit 3, not an error).
  `dolby_vision_b_frames_and_dropped_cuts` runs `check` on a 60 fps source with B-frames: the
  RPUs follow presentation order, a cut on a dropped frame moves to the next kept frame, and a
  kept frame without DM data after a moved cut is `Unsupported(DolbyVision)`;
  `dolby_vision_walk_order_and_cuts` in `src/reference.rs` covers the same rules in the
  reference walk. `src/dolby.rs` checks the
  wrapper against bytes derived by hand, the sizes at 255, 256 and 512, and the refused sizes;
  `tests/t35.rs` checks it against dovi-rs's `t35_from_rpu` from 6 to 512 bytes. The level
  and its source are in `docs/level.md`; the entry and level checks in `docs/tracks.md`.

Every check bit and the test that covers it (`src/av1.rs` unless named):

| Check | Bit | Test |
|---|---|---|
| `config` | 0 | `copy_without_one_av01_track` |
| `config` | 1, 5 | `config_bits` (two sequence headers) |
| `config` | 2 | `config_bits` (`av1C` level) |
| `config` | 3 | `config_bits` (`temporal_id` 1), `frames_bits` (`operating_point_idc` 0x101) |
| `config` | 4 | `config_bits` (10-bit source) |
| `config` | 5 | `config_bits` (another sequence header in sample 2) |
| `config` | 6, 7 | `config_bits` (film grain, superres) |
| `colour` | 0 to 3 | `colour_bits` |
| `colour` | 4 | `dolby_vision_copy` (a BT.709 copy of a BT.709 source) |
| `size` | 0 to 4 | `size_bits` |
| `frames` | 0, 1 | `frames_bits` (truncated metadata OBU, switch frame; an inter frame passes) |
| `frames` | 2, 3 | `frames_bits` (hidden key frame shown by `show_existing_frame`) |
| `frames` | 4, 5, 7 | `frames_bits` (two frames, temporal delimiter, late metadata OBU), `late_metadata_on_an_inter_unit`, `own_obu_walk` |
| `frames` | 8 | `frames_bits` (first sample without a sequence header) |
| `frames` | 6 | `frames_bits` (a metadata OBU outside the operating point) |
| `flags` | 0, 4 | `flags_bits` (the rule alone) |
| `flags` | 1, 2, 3 | `flags_bits`; bit 1 also `metadata_copy_failures` |
| `level` | index, -1 | `level_bits` |
| `limits` | 1, 3, 4, 5 | `annex_a_unit_rules` |
| `limits` | 2, 6, 8, 9 | `annex_a_window_rules`; bit 9 with the Dolby Vision cap forced to bind (5.0 against level 04) there too |
| `limits` | 7 | `tile_geometry` |
| `limits` | 10 | `annex_a_window_rules` (full ring) |
| `btrt` | 0 to 3 | `btrt_rules`, `btrt_bits_of_the_copy` |
| `metadata` | 0 | `metadata_copy_failures`, `frames_bits`, `dropped_frames_carry_persisting_messages`, `persisting_messages_follow_presentation_order` |
| `metadata` | 1 | `metadata_copy_failures`, `persisting_change_on_an_inter_unit` |
| `metadata` | 2 | `metadata_copy_failures`, `dropped_frames_carry_persisting_messages` |
| `metadata` | 0, 3 | `dolby_vision_copy` (no T.35, two, another provider-oriented code); `copy_side` in `src/dovi_carry.rs` (layout, prefix, EMDF header, size, a size dovi-rs refuses) |
| `metadata` | 4 | `dolby_vision_copy` (another RPU); `expected_rpus`, `copy_side` in `src/dovi_carry.rs` (L5 kept, scene flag, a damaged CRC); `dolby_vision_b_frames_and_dropped_cuts` (decode order, a cut not moved) |
| `metadata` | 5 | unit coverage only: `copy_side` in `src/dovi_carry.rs` reaches the round trip, which passes for every RPU dovi-rs parses; no test makes it fail |
