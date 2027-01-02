# Track and box checks

`tracks::check` compares the tracks and boxes of a copy with its source: the track list, the
samples of every track that is not video, the movie, track and media headers, the rotation, the
video sample entry (colour, children, clean aperture), the QuickTime track aperture, the
metadata boxes, the segment index, and a scan for Dolby Vision signals. The copy is the
fragmented `av01` MP4 that isobmff-rs's `MovieWriter` makes; everything it rebuilds is checked
against what the source says, and everything it copies is compared byte for byte. Spec: ISO/IEC
14496-12 (`tkhd` 8.3.2, `mdhd` 8.4.2, `sbgp` 8.9.2, `sidx` 8.16.3, `trun` 8.8.8, `elst` 8.6.6).

## API

```rust,ignore
pub struct Tracks {
    pub tracks: Check, pub samples: Check, pub headers: Check, pub rotation: Check,
    pub colour: Check, pub entry: Check, pub aperture: Check, pub metadata: Check,
    pub sidx: Check, pub dolby: Check,
    pub unequal: Vec<BoxPath>,
    pub items: Vec<BoxPath>,         // the metadata items inside unequal `udta` and `meta`
    pub item_count: u64,             // the copy's `ilst` items
}

pub struct BoxPath { pub track: Option<u32>, pub steps: [([u8; 4], u32); 6], pub depth: u8 }

vidgate::tracks::check(source: impl Read + Seek, copy: impl Read + Seek,
                       limits: &Limits, cancel: &AtomicBool) -> Result<Tracks, Error>
```

A problem in the source is an `Err`; a problem in the copy is a failed `Check` (except a copy
that cannot be read: `Container`, `Malformed`, `Io`, `LimitExceeded`, `Cancelled`). A copy
without a video track fails `tracks`, and `colour`, `entry`, `aperture`, `sidx` and `dolby` do
not run (`ran: false`).

A `BoxPath` prints as `moov/trak@1/mdia/minf/hdlr#0`: the track id after `trak`, and the index
among same-type siblings after the last step and after any other step whose index is not 0. A
type with a byte other than an ASCII letter, digit or space prints as 8 hex digits (`u\0id` as
`75006964`), so a path holds only those characters and `/`, `#` and `@`, and goes into the
record's JSON as it is.

| Check | `summary[0]` | `summary[1]` |
|---|---|---|
| `tracks`, `samples`, `headers` | bitmask of the failed rules | id of the first failing track, or 0 |
| `rotation` | tracks compared | tracks failing |
| `colour` | bitmask | the copy's `primaries << 33 \| transfer << 17 \| matrix << 1 \| full_range` |
| `entry` | bitmask | the first offending child type as a big-endian `u32`, or 0 |
| `aperture` | bitmask | `tapt` children compared |
| `metadata` | boxes compared | boxes unequal (their paths in `unequal`) |
| `sidx` | references | bitmask |
| `dolby` | copy video samples scanned (bitmask for a Dolby Vision 8.4 source) | signals found (the copy's Dolby Vision level `L`, or 0, for a Dolby Vision 8.4 source) |

## Source checks (errors), in order

1. Not exactly one video track (handler `vide` or `pict`): `Unsupported(VideoTrackCount)`.
2. A video track with other than one sample entry, an entry the sample-entry walk fails
   (`docs/census.md`), or a `clap` with a denominator of 0: `Unsupported(SampleEntryBox)`.
3. An entry width or height of 0: `Unsupported(Size)`.
4. A `tapt` on a track that is not video, two `tapt` boxes, or a `tapt` whose children are not
   one each of `clef`, `prof` and `enof` of 20 bytes (with nothing else): `Unsupported(ApertureBox)`.
5. A track that is not video with `sdtp`, `padb`, `stdp`, `subs`, `stps`, `stsh`, `saiz` or
   `saio`, or with an `sgpd` or `sbgp` in a `traf`: `Unsupported(SampleTable)`. The copy does
   not carry them. Also a `stbl` of such a track with more than 16 `sbgp` boxes: each one walks
   the copy track again.
6. Dolby Vision. Only a Dolby Vision 8.4 source (HLG base layer, RPU only) is read; every other
   Dolby Vision signal is `Unsupported(DolbyVision)`:
   - a Dolby Vision entry (`dvh1`, `dvhe`, `dav1`, `dvav`, `dva1`);
   - a configuration child (`dvcC`, `dvvC`) on an entry other than `hvc1` (an `hev1` included),
     or more than one (a `dvwC` fails the sample-entry walk first, check 2);
   - the one configuration of an `hvc1` entry, unless it is 24 bytes that dovi-rs's
     `DoviConfig::parse` and `validate` accept, its `box_type()` is the box it is in, and it is
     profile 8 with compatibility id 4, `rpu_present_flag` 1, `el_present_flag` 0,
     `bl_present_flag` 1, `dv_md_compression` 0 and no feature flag;
   - then a base layer, from the SPS of the `hvcC`, other than 10-bit luma and chroma with VUI
     primaries 9, matrix 9 and transfer 18 (BT.2020, HLG).

   A video entry other than `hvc1`, `hev1`, `avc1` to `avc4` and `av01`, or an HEVC entry
   without a parsed `hvcC`: `Unsupported(Codec)`. Then every source video sample is scanned:
   HEVC NAL units by their `hvcC` length prefix, AV1 OBUs by their size fields. In a source that
   is not Dolby Vision 8.4, a NAL unit of type 62 or 63 (the RPU and EL types) or a metadata OBU
   of type ITU-T T.35 with country 0xB5 and provider 0x003B is `Unsupported(DolbyVision)`. In a
   Dolby Vision 8.4 source every sample must hold exactly one NAL unit of type 62 and none of
   type 63, and its RPU must pass these rules, else `Unsupported(DolbyVision)`:
   - the NAL unit is at most 64 KiB, checked on its length before it is read;
   - its header is `7C 01` (dovi-rs `rpu_from_nal`);
   - the RPU body, the payload without its `0x19` byte and its trailing zero bytes, is at most
     512 bytes, checked on its length before the parse;
   - dovi-rs `Rpu::parse` accepts it (the CRC included) and its profile is 8;
   - `use_prev_vdr_rpu_flag` is 0, the mapping has one partition (`num_x_partitions_minus1` and
     `num_y_partitions_minus1` 0), `scene_refresh_flag` is 0 or 1, and
     `bl_video_full_range_flag` equals the VUI `video_full_range_flag`.

   A prefix or OBU that runs past its sample, a truncated LEB128 or a T.35 payload too short for
   its codes is `Malformed`. AVC samples are not scanned. The dovi-rs calls run with their own
   limits of 1 MiB and one thread; dovi-rs's `Cancelled` and `LimitExceeded` are the crate's
   `Cancelled` and `LimitExceeded`, and every other dovi-rs error (the enum is non-exhaustive) is
   `Unsupported(DolbyVision)`. All dovi-rs use is in `src/dovi_carry.rs`, the one file under
   `src/` that may name the crate (a CI step checks it).

   A copy of a Dolby Vision 8.4 source is then held to the Dolby Vision copy checks: its entry
   and level in `dolby` below (checks 1 and 2 of a copy), its T.35 metadata OBUs and RPUs in
   `av1.metadata`, its base colour in `av1.colour` bit 4 and its byte-rate cap in `av1.limits`
   bit 9 (`docs/av1.md`), and its `dav1.10.LL` codecs string in the record (`docs/record.md`).
   The rule that a scene cut on a dropped frame moves to the next kept frame, which must have DM
   data, needs the RPUs in presentation order and the keep rule; the reference path and
   `av1::check` have both and check it there (`docs/reference.md`, `docs/av1.md`), with at most
   32 RPUs held. Holding more is `Unsupported(DolbyVision)`
   on purpose, where vidcopy-rs reports `LimitExceeded`: a source this gate cannot check is
   refused as Dolby Vision, not as a memory limit.
7. Any edit list other than `[]`, `[edit]` or `[empty, edit]`: `Unsupported(EditList)`. An
   empty edit on a track that is not video in a movie whose `mvhd` timescale is 0:
   `Unsupported(Timing)`, as `timing::check` reports it (the copy keeps the empty edit, which has
   no duration in a movie of timescale 0).
8. An `mvhd`, `tkhd` or `mdhd` not of version 0 or 1 or too short for its fields, or an `stbl`
   `sbgp` whose runs do not fit it: `Malformed`, from the crate's own reader.
9. In one walk of the top-level boxes, in file order: a `trak/mdia/minf/hdlr` whose component
   type (the 4 bytes after version and flags) is not `dhlr`, the QuickTime data handler:
   `Unsupported(SampleTable)`; one too short for that field, or top-level boxes that do not
   tile the file (a damaged tail): `Malformed`.
10. An audio `mp4a` entry, first by the sound description rule
    (`docs/plans/2026-12-14-quicktime-mp4a.md`, `src/mp4a.rs`), then by the `chan` rule. A
    QuickTime writer stores AAC in a sound description of version 1 (16 more fixed bytes) or 2 (36
    more) with the `esds` in a `wave` child; the copy holds such an entry as an ISO entry of
    version 0 with the `esds` as a direct child. Offsets are from the start of the `mp4a` box,
    which has a 32-bit size (a 64-bit size is refused). Every refusal is
    `Unsupported(AudioCodec)`, and the first check that fails gives the error:
    1. Version 0: at least 36 bytes and no `wave` child; the copy carries it byte for byte.
       Version 1: at least 52 bytes, children at 52. Version 2: at least 72 bytes, children at 72.
       Any other version is refused.
    2. Fixed fields, both versions: reserved (8-13) 0; revision (18) 0; vendor (20) 0; sample
       size (26) 16; compression ID (28) -2; packet size (30) 0. Version 2 also: channel count
       (24) 3; sample rate (32) 0x00010000; `sizeOfStructOnly` (36) 72; `always7F000000` (52)
       0x7F000000; `constBitsPerChannel` (56) 0; `constBytesPerAudioPacket` (64) 0. The version 1
       fields at 36-51 and the version 2 `constLPCMFramesPerAudioPacket` (68) can hold any value.
    3. Children: each is a whole box with a 32-bit size of at least 8, and they fill the entry.
       Exactly one `esds` in total, a direct child or inside `wave`. At most one `wave`; a `wave`
       without an `esds` is refused, also next to a direct `esds`. Inside `wave`, in any order:
       `frma` (12 bytes, payload `mp4a`) and `mp4a` (12 bytes, payload 0), each at most once, and
       the `esds`; then, last, an optional terminator (8 bytes, type 0). Anything else in `wave`
       (a `chan` included), and a direct child of type 0, is refused.
    4. Version 2 `formatSpecificFlags` (60): 0, or the first audio object type of the `esds`
       (ISO/IEC 14496-3 1.6.2.1, with the escape 31: 32 plus the next 6 bits) of a
       `DecoderConfigDescriptor` with object type 0x40. Flags other than 0 with an `esds` that
       gives no object type are refused.
    5. Channel count and rate. Version 1: the u16 at 24, at least 1; the 16.16 rate at 32, its
       upper 16 bits at least 1 and its lower 16 bits 0. Version 2: `numAudioChannels` (u32 at
       48) from 1 to 65535 and `audioSampleRate` (f64 at 40) a whole number from 1 to 65535.
       Anything else (96 kHz included) is refused.

    The entry the copy holds for a version 1 or 2 entry is: size and `mp4a`; 6 zero bytes; the
    `data_reference_index` 1; 8 zero bytes; the channel count (u16); sample size 16; 4 zero
    bytes; the rate shifted left by 16 (u32); then the source's children in order, each byte for
    byte, with `wave` replaced by the `esds` it holds. `av1::check` runs the rule just before
    the `chan` rule, so that rule sees only entries this one accepts.

    The `chan` rule: an `mp4a` entry (version 0, 1 or 2) with a direct `chan` child whose channel
    order differs from the default order of the `channelConfiguration` in its `esds`:
    `Unsupported(AudioCodec)`. A `chan` that agrees is copied unchanged, and an entry with no `chan`
    is not checked. Two direct `chan` children, a configuration of 0 or 8 and above, or an
    `esds` (a direct child or in a `wave`; not exactly one) that does not read to a
    configuration, with a `chan` present, are also `Unsupported(AudioCodec)`; a `chan` that is not
    version 0 or not 24 + 20n bytes is `Malformed`. AVFoundation reads a `chan` in a QuickTime
    source and ignores it in the ISO copy, so the copy would play on other speakers. The order
    is that of the labels: tag 0 descriptions (label 42 is C for configuration 1), the bitmap
    layout 0x00010000 (bits 0 to 17 ascending are labels 1 to 18, a higher bit disagrees), or
    one of the layout tags 0x00640001, 0x00650002, 0x00720003, 0x00740004, 0x00780005,
    0x007C0006, 0x008E0007 and 0x007F0008 (any other tag
    disagrees), against 1: C; 2: L R; 3: C L R; 4: C L R Cs; 5: C L R Ls Rs; 6: C L R Ls Rs LFE;
    7: C Lc Rc L R Ls Rs LFE (CoreAudio labels). `av1::check` runs the same rule after the
    others of its source checks, before the copy is read.
11. The tracks after the video. The copy carries audio, timed metadata (handler `meta`, one
    `mebx` entry) and time code (handler `tmcd`, one `tmcd` entry) tracks byte for byte, after the
    video track in the source's order, with the `tref` of every track. An audio track is `mp4a`
    or `apac` (Apple Positional Audio Codec); an `apac` entry is not read. `av1::check` runs this
    rule after source check 10. For each track that is not video, in this order:
    1. A handler other than `soun`, `meta` and `tmcd`: `Unsupported(TrackType)`.
    2. A `meta` or `tmcd` track with other than one sample entry: `Unsupported(SampleEntryBox)`.
    3. A `meta` track whose entry is not `mebx` (`mett` and `urim` are refused), or a `tmcd`
       track whose entry is not `tmcd` (`tc64` is refused): `Unsupported(TrackType)`.
    4. An `mdhd` timescale of 0 (an audio, `meta` or `tmcd` track): `Unsupported(Timing)`.
    5. A `meta` or `tmcd` track with a box the copy does not carry: each box isobmff-rs lists
       for the track as an other box, with its parent, must be `free`, `skip` or `wide` (in any
       parent); `gmhd`, `nmhd` or `sthd` in `minf`, exactly one of them; `dinf` or `hdlr` in
       `minf`; `sgpd` or `sbgp` in `stbl`; or `udta`, `meta`, `uuid` or `tref` in `trak`. Any
       other box, no media header, two media headers, or lists of boxes and parents of unequal
       length: `Unsupported(Container)`.

    Then, for every track, the video track included:

    6. More than one `tref` in the `trak`: `Unsupported(Container)`.
    7. A `tref` reference other than 0 to a track id the source does not have, of any reference
       type: `Unsupported(Container)`. A `tref` that is not one whole box whose children are
       whole boxes with 32-bit sizes and a whole number of 4-byte ids is `Malformed`. A
       reference of 0 passes: the copy writes it as it is.

All of them run before the copy is read, so a source error is reported even when the copy
cannot be read.

## Rules

**`tracks`**

| Bit | Fails when |
|---|---|
| 0 | the track counts differ |
| 1 | a track id of one file is missing from the other |
| 2 | a copy track's handler differs from the source track of its id |
| 3 | the copy does not have exactly one video track, with the source video track's id |
| 4 | the copy video track has a sample table of the list in source check 5, an `sgpd` or an `sbgp` |
| 5 | the copy's track ids in file order are not the video id, then the ids of the source tracks that are not video, in the source's order |

**`samples`**: every source track that is not video, against the copy track of its id, walked
side by side. The copy keeps a source empty edit and does not shift the media by it. Timed
metadata and time code tracks are walked like audio ones.

| Bit | Fails when |
|---|---|
| 0 | the sample counts differ |
| 1 | a sample's bytes differ |
| 2 | a duration or composition offset differs |
| 3 | a copy decode time is not the source's |
| 4 | the copy flags are not the source's fragment flags, or for a `moov` sample 0 (sync) or `sample_is_non_sync_sample` |
| 5 | a sample description index differs |
| 6 | the sample groups differ (below) |
| 7 | the copy track has a sample table of the list in source check 5 |
| 8 | a track that is neither video nor audio does not have one edit of rate 1 with the source's `media_time` and `segment_duration` (0 stays 0), after an empty edit of rate 1 with the source's duration when the source has a lead (`E > 0`), or no edits without source edits |

Sample groups: for each `sbgp` of the source `stbl`, its runs padded with index 0 to the sample
count are compared with the copy's: each `traf` of the track in file order, its `sbgp` of the
same grouping type and parameter, padded with index 0 to the `traf`'s `trun` samples. Empty runs
are dropped and adjacent runs of one index merged on both sides. A copy `traf` whose runs cover
more than its samples, an `sgpd` in a copy `traf`, or a copy `sbgp` of a type the source `stbl`
has not, fails.

**`headers`**: version 0 and 1 fields read by the crate's own reader.

| Bit | Fails when |
|---|---|
| 0 | the `mvhd` flags, creation or modification time, timescale or the fields after the duration differ |
| 1 | a `tkhd`'s flags, times, track id, or the 16 bytes after the duration differ; for a track that is not video, also the width and height (the matrix is `rotation`) |
| 2 | the copy video `tkhd` width or height is not the source's scaled by the entry sizes, `(2 * v * new + src) / (2 * src)` |
| 3 | an `mdhd`'s flags, times, timescale, language or `pre_defined` differ |
| 4 | the `mdhd` duration of a copy track that is not video is not the sum of its sample durations |
| 5 | a copy `tkhd` duration is not, in the movie timescale, the media duration rounded up (no edits), or the sum of the edit durations, where a last edit with `segment_duration` 0 runs from its `media_time` to the end of the media, rounded up (for every track, video included); a copy `mdhd` timescale of 0 fails |
| 6 | the copy `mvhd` duration or `mehd` `fragment_duration` is not the largest copy `tkhd` duration, or there is no `mehd` |

**`rotation`**: the `tkhd` matrix of each source track equals its copy's.

**`colour`**: the copy video entry's `colr`, as the crate's own entry walk lists it.

| Bit | Fails when |
|---|---|
| 0 | the entry does not have exactly one `colr` |
| 1 | it is not `nclx` of 19 bytes with the 7 reserved bits 0 |
| 2 | the primaries, transfer or matrix differ from the source's `nclx` or `nclc` |
| 3 | the range bit differs from the source's `nclx` |

**`entry`**

| Bit | Fails when |
|---|---|
| 0 | the copy video track does not have exactly one entry, of type `av01` |
| 1 | the own walk of the entry finds a bad box size, or a child list unlike isobmff-rs's |
| 2 | a child is not `av1C`, `colr`, `pasp`, `clap`, `mdcv`, `clli`, `amve` or `btrt` (or, for a copy of a Dolby Vision 8.4 source, `dvvC`, which `dolby` checks), or is repeated |
| 3 | there is no `av1C` or no `btrt` |
| 4 | the copy has a `pasp`, `clap`, `mdcv`, `clli` or `amve` the source has not, or lacks one it has |
| 5 | a copied `pasp`, `mdcv`, `clli` or `amve` is not the source's byte for byte |
| 6 | a `clap` value is not the source's scaled by the entry sizes, as an exact fraction: `cN * sD * src == sN * new * cD`, `cD` not 0 |

**`aperture`**

| Bit | Fails when |
|---|---|
| 0 | one file has a video `tapt` and the other has not |
| 1 | the child types or their order differ |
| 2 | a child's version or flags differ |
| 3 | a width or height is not the source's scaled as in `headers` bit 2 |
| 4 | the copy `tapt` breaks source check 4, or a child is shorter than 20 bytes |

**`metadata`**: the boxes that the copy carries as they are. Both files are walked level by
level: the top level, `moov`, each `trak` (paired by track id), `mdia`, `minf` and `stbl`. At
each level a box is paired with the box of the other file with the same type and the same index
among the boxes of that type, and compared whole, byte for byte, except that a size field of 0
(the box runs to the end of its parent) is read as the box's length, since the writer writes the
real size there; a box in one file only is unequal. The boxes the writer rebuilds are skipped:

| Level | Skipped |
|---|---|
| every level | the padding boxes `free`, `skip`, `wide`, which hold nothing (ISO/IEC 14496-12 8.1.2; `wide` is QuickTime's) |
| top | `ftyp`, `mdat`, `moof`, `sidx`, `mfra`, `styp`, `ssix` |
| `moov` | `mvhd`, `mvex` |
| `trak` | `tkhd`, `edts`, `tapt` |
| `mdia` | `mdhd` |
| `minf` | `dinf`; `vmhd` and `stbl` of the video track |
| `stbl` | `stts`, `ctts`, `cslg`, `stsc`, `stsz`, `stz2`, `stco`, `co64`, `stss`, `sbgp` and the tables of source check 5 |

Some boxes are removed because they would be invalid in the copy. They are skipped in the source
and must be absent from the copy, where each one is unequal:

| Level | Removed | Why |
|---|---|---|
| top | `pnot` | it points to a QuickTime preview atom, which is not copied |
| `moov` | `iods` | its values describe the source codecs |
| `minf` | `hdlr` | the QuickTime data handler; the copy rebuilds `minf` like `dinf`, without one, and source check 9 holds the source's to `dhlr` |

The `smhd` of a track that is not video is compared by its balance only (the writer makes a new
box): a payload other than 8 bytes is unequal, and a copy may have one of balance 0 where the source
has no media header (`smhd`, `gmhd`, `nmhd`, `sthd`).

So `udta`, `meta`, `uuid`, the `mdia` `hdlr`, the audio `stsd` and `sgpd` are compared. Any
other box the walk does not list is compared too, so one in one file only is unequal.

The `stsd` of a track that is not video is compared byte for byte when every source entry is an
`mp4a` of version 0 or another entry. When the source `stsd` holds an `mp4a` entry of version 1 or
2, the copy's `stsd` must be version 0, flags 0, one entry, and that entry the rewrite of the
source entry (source check 10); a source `stsd` with more than one entry then never matches. In
both cases the `data_reference_index` of each entry in the copy must be 1, whatever the source
has, because the copy's `dref` has one entry. A mismatch is the unequal path `.../stsd#0`, as for
any other box.

For a `meta` or `tmcd` track the same walk compares, byte for byte, the `hdlr`, the sample
entry, the media header (`gmhd` with every child, `nmhd` or `sthd`) and the `tref`; the `tref` of
every other track is compared the same way.

**Items.** A `udta` or `meta` found unequal is also walked, to say which metadata items differ;
`unequal` and the `metadata` summary still count the whole box, so the result of the check does
not change. The children of the two boxes are paired by type and index among same-type siblings
and compared whole. Each child that differs or is in one file only goes into `items`, except a
`meta` in a `udta` and an `ilst` or `keys` in a `meta`, which are walked the same way, so the
children of an `ilst` (the items) and of a `keys` (the key entries) are what a path names:

- `udta` and `ilst`: the children start at the payload. A `udta` may end with a tail under 8
  bytes, such as the 4 zero bytes of a QuickTime terminator, as isobmff-rs reads it.
- `keys`: after its version, flags and `entry_count`; each key entry reads as a box of its
  namespace (`mdta`).
- `meta`: after a zero FullBox word (ISO, iTunes), else at the payload when the first word is a
  child size of 8 or more (the QuickTime form), as isobmff-rs's `MetaForm` rule. Any other first
  word, a payload under 4 bytes, or children that do not tile the box make it of unknown form.

A box whose children cannot be read this way in either file (a `meta` of unknown form included),
or whose children would need a seventh step in a path, goes into `items` whole and is not walked.
The deepest item path has the 6 steps a `BoxPath` holds: `moov/trak@1/udta/meta/ilst/a978797a#0`
(`©xyz`, whose `©` byte makes the type print in hex). A QuickTime `mdta` item is named by its
key index, as in `moov/meta/ilst/00000001#0`. The paths name boxes only; no item value is kept.

`item_count` is the number of metadata items in the copy: the children of each `ilst` in a `meta`
that is a child of `moov`, of a `trak` in it, or of a `udta` that is a child of either. A `meta`
or `udta` whose children cannot be read as above adds none. It is a fact, not a pass input.

**`sidx`**

| Bit | Fails when |
|---|---|
| 0 | the copy does not have exactly one `sidx`, after `moov` and before the first `moof` |
| 1 | its version is above 1, `reference_ID` is not the video track id, `timescale` not the video timescale, or `first_offset` not 0 |
| 2 | the reference count is not the `moof` count, a reference is of type 1, or the references do not tile the rest of the file as `moof` + `mdat` pairs |
| 3 | a `subsegment_duration` is not the sum of the video sample durations in its bytes, less the media time before the copy's edit not yet taken off |
| 4 | a reference holds no video sample, its first is not sync, or its SAP word is not `starts_with_SAP` 1, `SAP_type` 1, `SAP_delta_time` 0 |
| 5 | `earliest_presentation_time` of the first reference is more than 1 tick from `max(0, min_cts - media_time) + E'_v`, with `E'_v = (2 * E * ts_v + mvhd_ts) / (2 * mvhd_ts)` (half up) for the copy's empty edit `E` (0 without one); the 1 tick is for the EPT only |

**`dolby`**: the copy's video entry type and children are counted as signals as in source check
6, and each copy video sample of an `av01` entry is scanned for the Dolby T.35 metadata OBU. It
passes with no signal and every sample read; a sample the scan cannot frame fails it. This is
the check for a copy of a source without Dolby Vision.

For a Dolby Vision 8.4 source (source check 6) `dolby` checks instead the copy's Dolby Vision
entry and level, `summary = [bits, L or 0]`:

| Bit | Fails when |
|---|---|
| 0 | the copy video track does not have exactly one entry, of type `av01` (a `dav1` entry fails), with exactly one `dvvC` child and no `dvcC` or `dvwC` |
| 1 | that `dvvC` is not a 32-byte box whose 24-byte payload is the crate's own record of profile 10 at level `L` (built by the crate, not by dovi-rs): `01 00`, 7 bits `dv_profile` 10, 6 bits `dv_level` `L`, then `rpu_present_flag` 1, `el_present_flag` 0, `bl_present_flag` 1, 4 bits `dv_bl_signal_compatibility_id` 4, 2 bits `dv_md_compression` 0, then zeros (for level 9: `01 00 14 4D 40` and 19 zero bytes) |
| 2 | no level fits, or `L` is above 09 |

`L` is the lowest Dolby Vision level whose row of the crate's own table (`level::DV`,
`docs/level.md`) has `W <= max_width` and `W * H * ts <= max_pps * g_min`, with `W` x `H` the
copy entry size, `ts` the copy timescale and `g_min` the shortest gap between the copy's
presentation times, or `ts` for a single frame (1 frame a second): the rule of the codec level,
over the kept frames the copy holds. Times that are not strictly increasing in decode order,
or a timescale of 0, give no level. Level 09 is the bound of the copy, as AV1 4.1 is: under
AV1 4.1 a copy above level 06 is one wider than 3840 (level 11).

## Memory and cancel

What isobmff-rs charges for the two movies, the child lists of the two video sample entries, the
child list of each level of the metadata walk (32 bytes a box, kept only for boxes that are not
skipped, given back after the level) and of each box of the item walk, and the `unequal` and
`items` paths, and the index of the copy's `traf` boxes of the tracks that are not video (32
bytes a box), all charged to `Limits::max_alloc`. A Dolby Vision 8.4 source also charges
128 KiB for its RPU NAL unit buffer and the payload dovi-rs unescapes from it, and 1 MiB for the
dovi-rs call that reads it, and reads its `hvcC` within what is left while its base layer is
read. The sample walks of source and copy run side by side and each gets half of what is left.
Counting the copy's items allocates nothing. Two 4 KiB stack buffers compare bytes. Nothing
grows with the number of samples, and only the `traf` index with the number of fragments. A
file whose samples hold more than twice its bytes in all (samples that share bytes) is
`Malformed`, here and in every check that reads a movie. The cancel flag is checked at every box
of the crate's own reader, every 4 KiB of a compare, every sample, and in every isobmff-rs walk.

## Choices

- A Dolby Vision configuration box the sample-entry allow-list does not hold (`dvwC`) fails the
  walk first: `Unsupported(SampleEntryBox)`.
- A zero-length NAL unit is skipped by the HEVC scan.
- The `mdhd` comparison includes its flags.
- The `tkhd` comparison leaves out the matrix (`rotation` checks it) and, for the video track,
  the width and height (`headers` bit 2).
- The `dolby` summary counts the copy's Dolby Vision entry type and configuration children as
  signals, beside the samples.

## Tests

Unit tests in `src/tracks.rs` and `src/dolby.rs`, on files built by the byte builders of
`src/boxes.rs` and a copy written by isobmff-rs's `MovieWriter`, and in `src/dovi_carry.rs` on
bytes built in memory (RPUs written by dovi-rs from values built there):

- Dolby Vision 8.4 (source check 6): a sample with one RPU NAL unit passes; none, two, an added
  NAL unit of type 63, a header `7D 01`, and a length past the sample (`Malformed`) do not. A
  `bl_video_full_range_flag` other than the VUI's, `use_prev_vdr_rpu_flag`, two partitions, a
  profile 5 RPU and a `scene_refresh_flag` of 2 are refused (1 passes); so are a NAL unit of
  64 KiB and one byte and a body of 513 bytes, while 600 trailing zero bytes pass. The 8.4
  configuration in a `dvvC` passes; in a `dvcC`, with compatibility id 1, `dv_md_compression` 1,
  the Dolby Vision 2 feature flag, version 0, or 25 bytes it is refused; a set cancel flag is
  `Cancelled`. dovi-rs `Cancelled` and `LimitExceeded` map to themselves, the others to
  `Unsupported(DolbyVision)`. A scene cut on a dropped frame passes onto a kept frame with DM
  data, and is refused on a kept frame without it. The fixture sources are in
  `docs/testing.md` (Copies).
- Dolby Vision 8.4 copy (`dolby`): a 32x24 copy at 60 frames a second of a source whose samples
  carry an RPU passes `entry` and `dolby` with a level 1 `dvvC` (`L` 1); no `dvvC`, a level 2
  `dvvC`, a `dvcC` or `dvwC` in its place and a `dav1` entry fail. The level table and rule
  (level 4 at the edge of 1080p30, 5 one tick past it, 6 for 2160x1080 at 60, 1 for one frame,
  11 above 3840 wide, none past level 13 or for a gap of 0) are unit tests in `src/level.rs`;
  level 11 above the bound is only covered there. The `dvvC` bytes (levels 1, 9 and 32) are
  unit tests in `src/dolby.rs`.

- The copy of a source with a 64x48 `hvc1` track (rotated 90 degrees, a `tapt`, `colr`,
  `pasp`, `fiel`, `mdcv`, `clli`, `amve` and `clap`), an `mp4a` track in one `roll` group, a
  `moov` `udta` and a top-level `uuid`, written at 32x24 in two fragments: every check passes,
  with 6 metadata boxes compared.
- Each source error above, from a builder or a patched byte.
- Copy failures: the range bit and primaries, a missing `pasp`, a `clap` width, an `mdcv` byte,
  no `tapt`, an unscaled `clef`, the video width, a matrix value, the `mvhd` duration, an audio
  sample byte, a group index of the second fragment, the `sidx` earliest presentation time, an
  audio handler, a renamed `uuid` (paths `uuid#0` and `uuie#0`), Dolby T.35 OBUs and a broken
  OBU in the copy samples, a copy with no video track.
- One copy failure per rule bit, with its exact bitmask: tracks added, dropped or renumbered
  and an `sbgp` in a video `traf`; audio sample counts, durations, flags, decode times, sample
  groups, tables and the edit of a track that is neither video nor audio; `samples` bit 5 on a
  hand-built pair, an audio track of two entries whose fragment takes entry 2 from its `trex`
  default `sample_description_index` (the writer's `tfhd` has none); `mvhd`, `tkhd` and `mdhd`
  fields, a `tkhd` duration rounded down (62.5 ms is 63; 1001 ticks at 600 are 1669 at 1000,
  not 1668, which also fails the `mvhd` and `mehd` durations) or past an offset edit, a copy
  `mdhd` timescale of 0 past an offset edit, `mehd` wrong or missing, and a video width whose
  scaled value is fractional (64 + 1/65536 at 64 is 32 + 1/65536 at 32, half up, not 32); an
  identity and an audio matrix; each `colr` bit; each `entry` bit, including a `dvvC` that also
  fails `dolby`, no `av1C`, and a `clap` of 3832/3 that passes at 1916/3; each `aperture` bit;
  the metadata paths of a changed `udta`, an added `moov` `uuid`, the audio entry and `sgpd`, a
  source `tref`, a source `stbl` box that is not a table, an audio `vmhd`, an `smhd` with another
  balance, a short one and a second one, and a `minf` `hdlr`, an `iods` and a `pnot` in the copy
  (in the source these last three pass, as do padding inside a track and an `smhd` of the same
  balance); each `sidx` bit, and a wrong timescale, `first_offset` 4, a reference count of
  1 for 2 `moof` boxes, the first `referenced_size` 1 more or 1 less, a second `sidx` at the end
  of the file, the one `sidx` after the `moof` boxes and a first video sample that is not sync.
- `scale` rounds half up: a `clef` width of 1916.0 from 1920 to 1280 is `0x04FD5555`
  (1277.33..), and 3 from 2 to 1 is 2.
- The `sidx` of copies whose video edit has `media_time` 10, 30 and 50 with the first sample at
  decode time 20: EPT 10 and durations 20, 20; EPT 0 and 10, 20; EPT 0 and 0, 10, the 30 ticks
  before the edit carried from the first reference into the second. An EPT of 20 for the first
  and a second duration of 20 for the last fail. An empty edit of 25 at `mvhd_ts` 1000 and
  `ts` 600 (`E'_v` 15) before the edit at 10: EPT 25, and 24 or 26 pass; 23, 27 and 10 fail.
  `E` = 26 (`E'_v` 16): EPT 26, and 25 or 27 pass; 24 and 28 fail.
- Sources that pass: `udta` boxes of size 0 at the top level and at the end of `moov`, a
  `skip` in `moov`, an `avc1` entry (not scanned), a `dhlr` `minf` `hdlr`, an `iods` and a
  `pnot`. More source errors: an ICC `colr`, two entries, a `dvh1` entry, a `dvvC` and a `dvcC`
  child of 24 zero bytes (version 0), Dolby T.35 OBUs in AV1 samples, `tapt` boxes with an
  `abcd` child, a repeated `clef`, two `tapt` and a 21-byte child, an `mhlr` `minf` `hdlr`, an
  audio `traf` with an `sbgp` or an `sgpd` (a copy as the source), and an empty edit in a movie
  of timescale 0 against a copy that cannot be read: `Timing`, and `timing::check` says `Timing`
  too, with the edit at media time 0 and 10.
- The sound description rule (source check 10), in `src/mp4a.rs` on entries built there: a
  version 1 and a version 2 entry (with a `wave` holding `frma`, `mp4a`, `esds` and a terminator,
  a direct `btrt` and a `chan`) rewritten to the exact expected bytes; a direct `esds`; a `wave`
  holding only the `esds`; any bytes at version 1 36-51 and version 2 68-71; version 2 flags 0,
  2 (object type 2) and 42 (escape, object type 42). Refused: version 3, each short entry, each
  fixed field of step 2, each version 2 field, every child case of step 3, flags 2 against
  object type 42, flags 5 against object type 2, flags 2 with an `esds` that gives no object
  type, channel count 0 and 65536, rates 0, 0xFFFF and 44100 << 16 + 1, and for version 2 0.0,
  -48000.0, 44099.5, 65536.0, 96000.0, NaN and infinity, a version 0 entry with a `wave`, and a
  64-bit size. In `src/tracks.rs`: a version 1 source against a hand-built version 0 copy
  passes; the copy with one byte of its entry changed, the copy that keeps the version 1 entry
  and a copy `stsd` of version 1 each give one unequal `stsd#0`; `quicktime_stsd` of an entry of
  version 0 is `None`, of version 1 the `stsd` of its rewrite, and of two entries or a refused
  entry never matches; for a source entry with `data_reference_index` 2, of version 0 and 1, the
  copy with 1 passes and the copy with 2 does not; a refused source gives
  `Unsupported(AudioCodec)` before the copy is read,
  in `tracks::check` and in `av1::check`. In `src/record.rs`: the codecs string of a version 1
  source with the `esds` in `wave`. In `tests/copies.rs`: `quicktime_aac_copies`
  (`docs/testing.md`, Copies).
- The `chan` rule (source check 10), in `src/chan.rs` on entries built from `src/boxes.rs`
  (`esds_asc`, `chan`, `mp4a_with`): configuration 6 with the bitmap 0x3F (an ffmpeg 5.1 MOV)
  is refused, and with the tag 0x007C0006 it passes; stereo (configuration 2) with the Stereo
  tag passes; descriptions [3,1,2,5,6,4] with configuration 6 pass and [1,2,3,4,5,6] are
  refused; a bitmap bit above 17, the tag 0x007F0008 on configuration 6, an unknown tag and
  label 42 on configuration 2 are refused, label 42 on configuration 1 passes; configuration 0
  and 8, no `esds`, two `esds` and two `chan` are refused; a `chan` of 25 bytes, of a count with
  no description, and of version 1 are `Malformed`; an entry with no `chan` passes; versions 1
  and 2, and an `esds` in a `wave`; the `AudioSpecificConfig` escapes `[0xF9, 0x46, 0x40]` and
  `[0x17, 0x80, 0x5D, 0xC0, 0x10]` both read configuration 2. `tracks::check` of a source with
  the 0x3F bitmap returns `Unsupported(AudioCodec)` before the copy is read.
- Source check 11, in `src/other.rs` on tracks built from `src/boxes.rs`: a `tmcd` track with a
  `gmhd`, a `meta` track with a `mebx` entry and an `nmhd`, and an audio track pass, as do the
  boxes the copy writes (`udta`, `uuid`, `tref`, `dinf`, `sgpd`, `sbgp` and the padding boxes). A
  `text` handler, a `meta` track with `mett` or `urim`, a `tmcd` track with `tc64` and a `tmcd`
  track with a `mebx` entry are `TrackType`; a `tmcd` track with two entries, and a `meta` track
  with none, `SampleEntryBox`; a `tmcd` track with a `load` box or a `vmhd`, with no media
  header, with `gmhd` and `nmhd`, with a `tref` in `minf` or an `sgpd` in `trak`, `Container`; an
  `mdhd` timescale of 0 on an audio, a `tmcd` and a `meta` track, `Timing`. Two `tref` boxes in
  the video `trak`, a `tref` naming track 99 of any type, after other ids, in a later child or in
  a `tmcd` track: `Container`; a `tref` with a reference of 0, one naming the `tmcd` track, one
  naming the video track and an empty one pass; a child cut short, a payload of 5 bytes, a
  child with a 64-bit size and a header of 3 bytes: `Malformed`. A budget of 0, a `tref` larger
  than the budget and a set cancel flag.
- A source with a `tmcd` track and a video `tref` of type `tmcd`, and its copy: every check
  passes. The copy with its two tracks in the other order fails `tracks` bit 5 only; a changed
  `gmhd` byte and a copy of a source without the `tref` are one unequal path each
  (`moov/trak@2/mdia/minf/gmhd#0`, `moov/trak@1/tref#0`). The `samples` bit 8 case uses a
  `tmcd` track.
- The HEVC NAL and AV1 OBU scans; `BoxPath` printing (types with a NUL, `"`, `\`, `/`, `#` or
  `@` in hex); `max_alloc` 0, the budget one byte below what the check needs, and the cancel
  flag.
- Items, each copy made from a source that differs from the one checked: an iTunes `©xyz` item
  changed, missing in the copy and an item added (`moov/udta/meta/ilst/a978797a#0`,
  `a96e616d#1`); the `mdta` item of a QuickTime `meta` in `moov` (`moov/meta/ilst/00000001#0`)
  and its key (`moov/meta/keys/mdta#0`); a `meta` of unknown form, kept whole
  (`moov/udta/meta#0`); a `udta` with a QuickTime terminator; the 6-step path of an item in the
  video `trak` `udta`; the copy's item count in each case; the budget one byte below what the
  check needs with an item path; and the item path charged to the budget of the metadata walk.
