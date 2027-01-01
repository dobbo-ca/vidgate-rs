# Sample census and sample-entry walk

vidgate reads a source's tracks through isobmff-rs, the container parser that the copy pipeline
uses too. A bug in that parser that skips a sample or drops a box would be the same in the copy and
in the check, so the check would pass. Two checks read the same facts a second time with a small
box reader of vidgate's own (`src/boxes.rs`) and require both readers to agree. Neither check
decides on its own whether a source is supported; a difference fails the record.

Spec: ISO/IEC 14496-12 (ISOBMFF, "14496-12") and, for `fiel` and `nclc`, the QuickTime File Format.

## Own box reader (`src/boxes.rs`)

Box headers as in 14496-12 4.2: a 32-bit size and a type; size 1 with a 64-bit largesize after
the type; size 0 for a box that runs to the end of its parent. A size below the header (8, or 16
with a largesize), a box past the end of its parent, and bytes after the last box of a level that
do not hold a header are `Malformed`. It reads from any `Read + Seek` and keeps nothing but a 4 KiB
stack buffer for table entries. It shares no code with isobmff-rs.

Tables it reads, and only those:

| Box | Spec | Read |
|---|---|---|
| `tkhd` | 8.3.2 | `track_ID` (version 0 or 1) |
| `stsz` | 8.7.3.2 | `sample_size`, `sample_count` and, when `sample_size` is 0, the sum of the entries |
| `stz2` | 8.7.3.3 | `field_size` (4, 8 or 16; else `Malformed`), `sample_count`, the sum of the entries (4-bit: high nibble first, the last low nibble of an odd count is padding) |
| `trex` | 8.8.3 | `track_ID`, `default_sample_size` |
| `tfhd` | 8.8.7 | `track_ID`, and `default_sample_size` when flag 0x10 is set (after the optional base offset, description index and duration) |
| `trun` | 8.8.8 | `sample_count`, and the sum of the per-sample sizes when flag 0x200 is set |

A table whose entries do not fit its box (a count larger than the table holds) is `Malformed`.

## Sample census (`census::census`)

For each `trak`, in file order:

- **Own reader.** The track id from `tkhd`; the count and the bytes from the first `stsz` or `stz2`
  of `mdia/minf/stbl` (none: 0 samples). Then every `moof` of the file (before or after `moov`),
  each `traf` by its `tfhd` track id: each `trun` adds its count and its bytes. A run's sample size
  is the run's own field (flag 0x200), else the `tfhd` default (flag 0x10), else the `trex`
  default of that track; a run of one or more samples with none of these is `Malformed`, and so is
  a `traf` without `tfhd` or a second `moov`. A `traf` of a track id that `moov` does not have
  adds a tally of its own after the others.
- **isobmff-rs walk.** `read_movie`, then `Track::samples` over each track: the number of samples
  and the sum of their range lengths.

`Census::pass` is true when the two lists are equal: the same track ids in the same order, the same
counts and the same bytes. A skipped or doubled sample in either reader shows as a difference. A
wrong timestamp does not; other checks cover timing. A `traf` that isobmff-rs keeps raw (a track it
does not know, or a track with no `trex`) holds samples that the walk never gives, so the census
fails on it.

The video track is counted before any decimation: the census is over the source.

## Source sample-entry walk (`entry::source`, `entry::check`)

For each sample entry of each video track (handler `vide`), from the raw bytes of the entry
(isobmff-rs `SampleEntry::range`):

1. **Own list.** Skip the box header and the 78 bytes of SampleEntry and VisualSampleEntry fields
   (8.5.2.2, 12.1.3.2), then a size/type loop to the end of the entry. An entry shorter than its
   fixed fields, a child of size 0, size 1 (largesize), size below 8 or past the end of the entry,
   1 to 7 bytes after the last child other than the QuickTime terminator is `Fail::BoxSize`; the
   walk stops there. The terminator, exactly 4 zero bytes counted in the entry size, ends the walk
   and passes (Apple QuickTime File Format, Video sample description: "more than or fewer than
   these four optional bytes ... indicates a malformed sample description"). It cannot hold a box
   header, so it cannot hide a child from the allow-list. isobmff-rs `children()` also stops
   before it.
2. **Same as isobmff-rs.** isobmff-rs `children()` over the same extent must give the same list:
   types, order, offsets and lengths. Otherwise `Fail::Differs`. A `children()` bug that drops a
   child (for example an ICC `colr`) would otherwise hide from the allow-list in the next step.
3. **Allow-list, each type at most once,** on the own list: the codec configuration (`hvcC`,
   `avcC` or `av1C`, which count as one type), the Dolby Vision configurations `dvcC` and `dvvC`
   (two types: which of them a source or copy may have is for `tracks::check` to say),
   `colr` of type `nclx` or `nclc`,
   `pasp`, `clap`, `mdcv`, `clli`, `amve`, `btrt`, and `fiel` with one field (progressive). Any
   other child (an ICC or other `colr`, an interlaced `fiel`, `gama`, `uuid`, vendor and unknown
   types) is `Fail::NotAllowed`; a second child of a listed type is `Fail::Repeated`.

The result lists the children and the first failure; a file without a video sample entry is
`Unsupported(VideoTrackCount)`.

## Limits

Both checks take `&Limits` and a cancel flag. The own reader's vectors (24 bytes per tally or
child) and maps by track id (the tallies' index and the `trex` defaults) are charged to
`max_alloc` as they grow; what is left is the `max_alloc` of
the isobmff-rs calls, whose other limits are its defaults. The cancel flag is checked at every box
and every 4 KiB of a table. isobmff-rs errors map to `LimitExceeded` (its `max_alloc` and the
allocator), `Cancelled`, `Io`, or `Container` with its error class.

## Tests

Unit tests with byte builders (`src/boxes.rs`, `src/census.rs`, `src/entry.rs`): box sizes 0, 1
and below 8, a box past its parent, the 4-byte QuickTime terminator (passes) and the tails of
1, 3, 5 and 7 zero bytes and a 4-byte tail not all zero (fail), an iPhone layout (`hvcC`, `colr`, terminator)
through the walk and the isobmff-rs comparison; each table form, and the `tkhd` id
of version 0 and 1; counts that do not fit
(`stsz` and `trun`); a census over `moov` tables and fragments with every default rule, a `moof`
before `moov`, a `traf` of an unknown track (fails); `max_alloc` and cancel; every allow-list rule,
each child size error, a list that differs from `children()`. The fixture tests run both checks
over every fixture and every AV1 copy that vidcopy-rs makes of them, and expect them to pass
(`docs/testing.md`).
