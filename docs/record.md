# The record of an AV1 copy

`check_av1` runs every check of the crate on one AV1 copy against its HEVC source, adds the
`ftyp` brand check, the copy's RFC 6381 codecs strings and the size and SHA-256 of both files,
and returns a `Record` with a fixed pass rule and a JSON form. A record covers one AV1 copy.
Nothing in this crate deletes anything.

The reference checks (SSIMULACRA2 against the crate's own decode and scale of the source, the
temporal check, the source picture hash and the copy decode) run last (`docs/reference.md`).

## API

```rust,ignore
pub struct Params {
    pub short_side_cap: Option<u32>, // 16..=1080; None: the full-resolution opt-in
    pub full_frame_rate: bool,       // the full-frame-rate opt-in
    pub q: u8,                       // the AV1 quality the encoder started from, 0..=100
    pub r: u32,                      // the gate retry number, 0..=2
}
impl Default for Params // Some(1080), false, 75, 0

pub struct Record {
    pub rendition: Rendition,        // Av1
    pub params: Params,
    pub source: Hashed, pub copy: Hashed, // { sha256: [u8; 32], size: u64 }
    pub copy_readable: Check,
    pub census: [Check; 2],          // source, copy
    pub timing: Option<timing::Timing>,
    pub tracks: Option<tracks::Tracks>,
    pub av1: Option<av1::Av1>,
    pub ftyp: Check,
    pub reference: [Check; 4],       // ssimulacra2, temporal, source_hash, decode
    pub ssimulacra2: Option<Figures>, // None when reference.ssimulacra2 did not run
    pub codecs: Option<Codecs>,      // None when copy_readable fails
    pub simd: sha256::Kernel,
}
pub struct Figures { pub p1: i64, pub mean: i64 }               // vidgate::record::Figures
pub struct Codecs { pub video: String, pub dolby: Option<String>, pub audio: Vec<String> } // vidgate::record::Codecs
impl Record { pub fn pass(&self) -> bool; pub fn to_json(&self) -> String }

vidgate::check_av1(src: impl Read + Seek, av1: impl Read + Seek, params: &Params,
                   limits: &Limits, cancel: &AtomicBool) -> Result<Record, Error>
```

`Params` are the copy's parameters, the same values the encoder was given; the caller builds
the encoder's and the gate's from the same values (the gate has no dependency on the
pipeline). A `q` above 100 or an `r` above 2 is `InvalidParams`, so a record never holds a value
no copy is made with; a cap outside 16..=1080 is `Unsupported(Size)` from `scale::size`.

The caller records the library revisions, lockfile hashes and time. The record names only the
SHA-256 kernel the crate used (`simd`).

## Steps

In this order; the first `Err` ends the call:

1. `Params` (`InvalidParams`).
2. `census::census` of the source; its `Census::pass` is `census[0]`.
3. `census::census` of the copy (`census[1]`).
4. `timing::check` with `params.full_frame_rate`.
5. `tracks::check`.
6. `av1::check` with `params`.
7. The `ftyp` check of the copy.
8. The codecs strings of the audio tracks of the source, then those of the copy.
9. The size (a seek to the end) and SHA-256 of the source, then of the copy, each read from its
   start.
10. The reference checks (`docs/reference.md`), when `copy_readable` passed and `timing` ran,
    with the limits of step 6. A copy problem there is a failed check (`reference.decode`
    for a sample that cannot be read or decoded), never `copy_readable`.

The census checks have `summary = [tracks of the own reader, index of the first tally that
differs, or -1]`. Timing, tracks and AV1 are as in `docs/timing.md`, `docs/tracks.md` and
`docs/av1.md`; their rate figures, `q_idx`, the metadata item paths and the copy's item count
are kept with them.

## Errors and failed checks

A problem in the source is an `Err` and no record is made: every source error of the steps, in
step order, including a source that the census cannot read (`Malformed`, `Container`).
`LimitExceeded`, `Cancelled`, `Io` and `Internal` (a defect in the crate) are always an `Err`,
for either file. Every other problem
in the copy is a failed check in an `Ok(Record)`. The record holds no error text.

**`copy_readable`.** The copy is the pipeline's own output, so a copy that cannot be read is a
copy failure, not an `Err`. It fails when a step returns `Malformed` (the crate's own box reader)
or `Container` (isobmff-rs) and the copy was the file read last when the error was raised. Each
step reads the source first, and each read and seek marks its file, so an error raised while
reading the copy is the copy's and one raised while reading the source is the source's. Then
`copy_readable` is `[step, class]` (step 1 census, 2 timing, 3 tracks, 4 AV1, 5 `ftyp`,
6 codecs, counted from the copy census, step 3 above; class 1 own reader, 2 isobmff-rs), and
every other copy check has `ran: false`: `census[1]` and `ftyp` are not run, and `timing`,
`tracks`, `av1` and `codecs` are `None`, even when a step before ran. On pass it is `[0, -1]`.
The sizes and hashes are still taken.

In practice the copy census (step 1) reads every box of the copy with both readers, so an
unreadable copy fails there: a box smaller than its header or past its parent, a table that does
not fit its box (class 1), or a file isobmff-rs cannot parse, such as one without `moov` (class
2). This pre-walk is what makes the last-read rule sound: isobmff-rs serves sample tables from
cached windows, so a copy table error in a later step could be raised with no copy read after a
source read, but step 1 has already walked every copy sample with the same walk and limits.

A unit the av1-rs reader refuses is not a `copy_readable` failure: it fails `frames` (or
`config` for the configuration OBUs) in step 4, as in `docs/av1.md`.

A copy whose codecs strings cannot be read (Codecs, below) is a `copy_readable` failure
`[6, 1]`, like any other copy the crate's own reader cannot read: the strings name the copy, the
pipeline's own output, so a copy that cannot be named is not one the pipeline should have made.
A copy with no `av01` video track or no `av1C` therefore fails at step 6 even though `av1.config`
would fail too; the record fails either way. The copy's audio entries are the source's bytes,
or for an `mp4a` of version 1 or 2 its rewrite as version 0 (`tracks.metadata` compares them),
so step 6 first reads the audio strings of the source the same way and drops them: an audio
entry of the source that cannot be read is an `Err` (`Malformed`), not a copy failure. A copy
entry of version 1 or 2 that the rewrite rule refuses is a copy failure.

## Pass rule

`pass()` is true when every check, `copy_readable`, both census checks, the 4 timing, 10 track
and 9 AV1 checks, `ftyp` and the 4 reference checks, has `ran` and `pass`. A check that did not
run fails the record. The rate figures, `q_idx`, the metadata item paths and count, the codecs
strings, the hashes and `simd` are facts, not inputs.
Checks that do not apply to a copy (no audio, no `tapt`, ...) run and pass. A Dolby Vision
source other than a Dolby Vision 8.4 source is an `Err` (`Unsupported(DolbyVision)`). The copy
of a Dolby Vision 8.4 source passes only with every Dolby Vision copy check: its entry and level
in `tracks.dolby` (`docs/tracks.md`), its T.35 metadata OBUs and RPUs in `av1.metadata`, its
base colour in `av1.colour` and the lower byte-rate cap in `av1.limits` (`docs/av1.md`). Its
`dav1.10.LL` codecs string (Codecs, below) is a fact, as the other strings are.

## `ftyp`

The writer's brand rule (isobmff-rs `docs/fmp4-writer.md`, Brands): while no `traf` has an
`sbgp` or an `sgpd` and every `trun` is of version 0, the copy's `ftyp` is exactly the 28
bytes `00 00 00 1c 'ftyp' 'iso5' 00 00 00 00 'iso5' 'iso6' 'av01'`; otherwise exactly the 24
bytes `00 00 00 18 'ftyp' 'iso6' 00 00 00 00 'iso6' 'av01'`. The crate's own box reader walks
the top-level boxes and the children of each `moof` `traf`, reading one byte of each `trun`;
nothing is allocated.

| Bit | Fails when |
|---|---|
| 0 | the first top-level box is not `ftyp`, or there is more than one |
| 1 | the first `ftyp` is not the expected box byte for byte: another major or compatible brand (`isom`, `mp42`, `cmfc`, `dash`, ...), a minor version other than 0, another order, or `iso5` with a group box or a `trun` of version 1 |

`summary = [bits, 5 or 6]`: the major brand the copy's boxes allow. The metadata walk of
`tracks::check` skips `ftyp`, which the writer rebuilds.

## Codecs

The RFC 6381 `codecs` strings of the copy, read with the crate's own box reader from the first
`stsd` entry of each `trak` of the copy's `moov` whose `mdia` `hdlr` is `vide` or `soun`:

- **Video**, from the first video track: an `av01` entry whose `av1C` (AV1-ISOBMFF 2.3.3) starts
  with 0x81 (marker and version 1) gives `av01.P.LLT.DD`: `P` is `seq_profile`, `LL` is
  `seq_level_idx_0` in two decimal digits, `T` is `M` for `seq_tier_0` 0 and `H` for 1, and `DD`
  is `08`, `10` (`high_bitdepth`) or `12` (`high_bitdepth` and `twelve_bit`, profile 2 only, as
  AV1 5.5.2). The `av1C` is the first `av1C` child after the 78 bytes of the visual sample entry
  fields, and is at least its 4 fixed bytes. Another video track is not read.
- **Dolby Vision**, from the same entry: when it has a `dvvC` child (the first after the 78
  bytes), `dav1.PP.LL` from its payload, `PP` the 7-bit `dv_profile` and `LL` the 6-bit
  `dv_level` after the two version bytes, each in two decimal digits: `dav1.10.LL` for the copy
  of a Dolby Vision 8.4 source, whose `dvvC` `tracks.dolby` checks. A `dvvC` of fewer than 4
  payload bytes cannot be read. Without a `dvvC` there is no Dolby Vision string (`null`). The
  `av01` string stays the first one.
- **Audio**, one string per `mp4a` audio track, in track order. An `apac` entry (Apple
  Positional Audio Codec) gives no string. The copy keeps the source's track flags and order,
  and Chromium Media Source rejects a file with an `apac` track, whatever the strings say. For an `mp4a` entry (version 0, whose `esds` is
  the first `esds` child after its 28 bytes of fields; an entry of version 1 or 2 is read from
  its rewrite as version 0, `docs/tracks.md`, source check 10). The
  `esds` holds an `ES_Descriptor` (tag 3, ISO/IEC 14496-1 7.2.6.5; its optional
  `dependsOn_ES_ID`, URL and `OCR_ES_Id` skipped), then a `DecoderConfigDescriptor` (tag 4,
  7.2.6.6) whose `objectTypeIndication` is the second element in two hex digits. For MPEG-4
  audio (0x40), its `DecoderSpecificInfo` (tag 5) is an `AudioSpecificConfig` (ISO/IEC 14496-3
  1.6.2.1) whose first 5 bits are the audio object type, the third element in decimal; 31 means
  32 plus the next 6 bits. So AAC-LC is `mp4a.40.2`. Another object type gives `mp4a.OO` (upper
  case hex, as `mp4a.6B`). Each descriptor size is 1 to 4 bytes of 7 bits, the high bit set on
  all but the last.

Any other case is `Malformed`, and so a `copy_readable` failure `[6, 1]` in the copy or an `Err`
in the source's audio: no video track, a video entry other than `av01`, no `av1C`, one under 4
bytes or with another first byte, an audio entry other than `mp4a` or `apac`, no `esds`, a descriptor with
another tag, a size past its parent or of more than 4 bytes, an MPEG-4 audio `esds` without
`DecoderSpecificInfo`, or an escaped object type without its second byte.
The strings hold only letters, digits and `.`. Each is charged 16 bytes.

## JSON

`to_json` writes one object on one line, with no whitespace, keys in a fixed order, integers,
booleans, `null`, lowercase hex and ASCII strings. The first key is `"v":1`; adding or renaming
a key changes `v`. Version 1 is fixed with the reference checks; their figures are integers in
hundredths of a score.

```text
{"v":1,"rendition":"av1",
 "params":{"short_side_cap":360|null,"full_frame_rate":false,"q":75,"r":0},
 "source":{"sha256":"<64 hex>","size":N},"copy":{"sha256":"<64 hex>","size":N},
 "pass":false,
 "rate":{"class":"at-most-30"|"cfr"|"vfr-above-30","sn":N|null,"sd":N|null,
         "target":[tn,td]|null,"kept":N,"short_gap":N,"g_min":N|null,"s_max":N}|null,
 "q_idx":{"min":N,"max":N,"lowered":N}|null,
 "ssimulacra2":{"p1":N,"mean":N}|null,
 "checks":{"copy_readable":[ran,pass,s0,s1],"census.source":[...],"census.copy":[...],
           "timing.frame_count",...,"timing.av_offset",
           "tracks.tracks","tracks.samples","tracks.headers","tracks.rotation","tracks.colour",
           "tracks.entry","tracks.aperture","tracks.metadata","tracks.sidx","tracks.dolby",
           "av1.config","av1.colour","av1.size","av1.frames","av1.flags","av1.level",
           "av1.limits","av1.btrt","av1.metadata","ftyp",
           "reference.ssimulacra2","reference.temporal","reference.source_hash",
           "reference.decode"},
 "metadata_unequal":["moov/udta#0",...],
 "metadata_items":["moov/udta/meta/ilst/a978797a#0",...],
 "metadata_item_count":N|null,
 "codecs":{"video":"av01.0.08M.08","dolby":"dav1.10.01"|null,"audio":["mp4a.40.2",...]}|null,
 "simd":"scalar"|"sha-ni"|"armv8"}
```

(Shown on several lines here; every check is `[ran, pass, summary[0], summary[1]]`.) `rate` is
`timing::Timing.rate`, `null` when timing did not run; `sn` and `sd` are the nominal rate of a
`cfr` class. `ssimulacra2` is `Record.ssimulacra2`, `null` when `reference.ssimulacra2` did not
run. `metadata_unequal` holds the `tracks::Tracks.unequal` paths, `metadata_items` the
`tracks::Tracks.items` paths (empty when tracks did not run) and `metadata_item_count` the
`tracks::Tracks.item_count` (`null` when tracks did not run), as in `docs/tracks.md`, Items:
the children of each `ilst` in a `meta` of the copy's `moov`, of a `trak` in it, or of a `udta`
of either. `codecs` is `null` when the copy could not be read. A `BoxPath` prints only ASCII
letters, digits, spaces, `/`, `#` and `@` (a type with any other byte prints as 8 hex digits,
`docs/tracks.md`), so a path needs no escaping and a `"`, `\`, `/` or `#` in a box type can
neither break the JSON nor make a path ambiguous; a codecs string needs none either.

The record holds only numbers, hashes, enum names, box paths and codecs strings: no times,
revisions, file names, titles, locations, key strings, metadata values or error text.

## Memory and cancel

The steps run one at a time and free their memory on return. Each gets `limits.max_alloc`; the
AV1 step and the steps after it get it less the `unequal` and `items` paths the record already
holds. The codecs strings take 16 bytes each. The `ftyp` check and the hashes allocate nothing.
The reference checks take a fixed split of what is left (`docs/reference.md`, Memory): 794 MiB
at the default caps and 1483 MiB with the full-resolution opt-in hold every source within
Level 5.1. The cancel flag is checked between the steps and inside every step.

## Tests

Unit tests in `src/record.rs`, on the 64x48 source and 32x24 copy of `src/av1.rs`:

- The writer's copy, of a 64x48 source that hevc-rs encodes (three flat BT.709 frames, so the
  reference path can decode it): `copy_readable` and both census checks pass, every AV1 check
  passes, `q_idx` `{45, 45, 0}`, `ftyp` `[0, 5]`, all four reference checks run and pass
  (`source_hash` `[0, -1]`, since the source has no hash SEI, and `decode` `[3, -1]`) with
  figures, and `tracks.headers` fails (`[4, 1]`, the test writer keeps the source's `tkhd` size),
  so `pass()` is false; the sizes and hashes are those of the bytes, `simd` is
  `sha256::kernel`, and the codecs string of the `enc_with` `av1C` is `av01.0.00M.08`, with no
  audio.
- Codecs: `av01.2.13H.12`, `av01.0.08M.10`, `twelve_bit` without `high_bitdepth`
  (`av01.0.31M.08`) and outside profile 2 (`av01.1.13H.10`); `dav1.10.09` and `dav1.10.32` from a
  `dvvC`, none without one, a 3-byte `dvvC` `Malformed`; `esds` boxes of AAC-LC with 1-byte
  and 4-byte descriptor sizes (`mp4a.40.2`), an escaped object type 31 (`mp4a.40.42`), object
  type 0x6B (`mp4a.6B`) and an `ES_Descriptor` with all three optional fields; each `Malformed`
  case above, each audio one read as the source too; the source read for its audio only, past
  an `hvc1` video track; and a string past the budget (`LimitExceeded`). A copy whose `av1C` is
  renamed fails `copy_readable` `[6, 1]` with `codecs` `null`.
- `copy_readable`: a copy with a box smaller than its header (`[1, 1]`) and a copy without
  `moov` (`[1, 2]`), with every other copy check `ran: false` and the JSON `rate` and `q_idx`
  `null`; the class of each error, `Malformed` and `Container` raised on the source (an `Err`),
  and `Io`, `LimitExceeded`, `Cancelled` and `Unsupported` (never a copy failure).
- Source errors from the census (`Malformed`, `Container`), `q` 101 and `r` 3, `max_alloc` 0
  and the cancel flag.
- `ftyp`: each form with and without a `traf` `sbgp` or `sgpd` and with a `trun` of version 1,
  a group box outside a `traf`, `ftyp` not first, repeated and missing, each byte form built
  field by field, and an added `isom` or `cmfc`, a minor version of 1, the compatible brands in
  another order, another major brand and the other form, for each major; a `trun` with no
  version byte is `Malformed`.
- The pass rule: false with only the reference checks not run, true when they pass (with or
  without `q_idx`, on any kernel), and false for each check failing or not run.
- A golden JSON string with a metadata path whose box type holds `"`, `\` and `/`, an item path,
  an item count and two audio codecs strings, the other rate classes, a target, no `g_min`, no
  cap, each kernel, no audio track, and no tracks or codecs.

The real copies (`docs/testing.md`, Copies): every check but the reference checks runs and
passes on each of the thirteen copies, with the codecs strings their boxes imply, no item paths and
an item count of 0.
