# The reference path

The four reference checks of a `Record` (`reference.ssimulacra2`, `reference.temporal`,
`reference.source_hash`, `reference.decode`) compare the copy with a reference that this crate
builds from the source bytes itself (`docs/record.md`). This note is the design and the
implementation plan, which is done: the source side and the copy side are `src/reference.rs`,
the conversion to the SSIMULACRA2 input is `src/colour.rs`, and the SSIMULACRA2 histogram, the
temporal figure and the floor table are `src/score.rs`.

```text
source samples, decode order        source timestamps        copy samples
  |                                 (cursor ahead)             |
  +--> own SEI scan --> SEI 132 --+    |                       +--> av1-rs Decoder
  |                               |    +--> rate::Order               | shown frames
  +--> hevc-rs Decoder            |         rate::Keep                |
       (uncropped output)         |         | kept? per rank          |
         | pictures, output order |         |                         |
         +--> source picture hash <+        |                         |
         |    (own MD5, CRC, checksum)      |                         |
         +--> kept? <-----------------------+                         |
                | kept pictures                                       |
                +--> crop, yuvscale-rs (size and siting rules)        |
                        | reference frame                copy frame   |
                        +----------------------+----------------------+
                                               |
                  luma MAD --> temporal        +--> Y'CbCr -> linear -> RGB16 --> SSIMULACRA2
```

## What "own" means

The path calls the shared libraries directly and never the pipeline crate (the CI grep on
`Cargo.toml` stays). The sample walk, the kept-frame decision, the picture pairing, the hash,
the colour conversion, the scores and every pass/fail rule are this crate's code. The decoders
(hevc-rs, h264-rs, av1-rs) and the scaler (yuvscale-rs) are shared with the pipeline; that is the
shared-code risk the gate accepts and documents.

## Inputs

`reference::check(src, copy, target, params, limits, cancel)` runs inside `check_av1` as the
last step, after the sizes and hashes, with the limits of the AV1 step. It needs the target rate
that `timing::check` found (`Timing.rate.target`), so it runs only when `timing` ran. When
`copy_readable` fails or `timing` is `None`, the four reference checks stay `ran: false`.

Source problems are an `Err`, as in every other step: a source picture that does not decode, a
source sample that gives other than one picture (P2: `Unsupported(Timing)`), a malformed SEI
(`Malformed`). Copy problems are failed checks.

The source side is the crate-internal `reference::source(src, target, params, limits, later,
cancel, sink)`: `target` is `Timing.rate.target`, `limits.max_alloc` the base of the split,
`later` the bytes the later stages take from the walks-and-buffers part, and `sink` gets each
kept frame, cropped and scaled, in presentation order with its kept index. It returns the
`reference.source_hash` check.

## Source decode and the kept set

- **Decode walk.** One walk of the source video samples in decode order. Each sample is one
  access unit: it goes to `hevc::Decoder::push` with `tag` = its decode index, and to the
  crate's own SEI scan (`sei::Scan`), which gives the SEI messages of the sample's picture. The
  own scan is what refuses a malformed SEI NAL unit (`Malformed`, as in `docs/av1.md`); the
  decoder runs with `Options::metadata` off, so its `strict_sei` has no effect and is not relied
  on.
- **H.264 sources** (`docs/av1.md`, H.264 sources). The same walk, with h264-rs's decoder for
  hevc-rs's (`Decoder::with_avcc`), its `Options::metadata` on, so a picture timing time code is
  refused (`Unsupported(Sei)`). It gets the source decode part as `max_alloc`, and no picture
  limit (it counts pictures over its life). Its pictures are already cropped and carry no
  picture hash. It refuses a picture its slices do not cover and a `frame_num` gap
  (`Malformed`), and a first picture that is not IDR and SVC or MVC units
  (`Unsupported(Codec)`), so no damaged H.264 source gives a record. It decodes field pictures
  and MBAFF frames; the SPS rule of `docs/av1.md` refuses those first (`Unsupported(Codec)`).
- **Timestamp cursor.** A second walk of the same samples reads only the presentation times. It
  feeds `rate::Order::push_indexed` and `rate::Keep::new(ts, Timing.rate.target,
  params.full_frame_rate)` (the same construction as `timing::check`) and runs ahead of the
  decode walk until the next presentation rank and its kept decision are known (about 18
  samples ahead: `Order` releases a time once it holds 17, and `Keep` decides a frame when the
  next one arrives). It holds those ranks in a ring of at most 18 entries of (decode index,
  kept); no decoded picture waits for its decision. A rank is decided when a pulled picture
  needs it, so the ring holds at most one entry at a time.
- **Pairing (P2).** `Decoder::pull` gives pictures in output order. The `k`-th picture pulled
  must carry the tag of rank `k`, the decode index `push_indexed` gave for it; any other tag is
  `Unsupported(Timing)` at once. After `flush` the count pulled must equal the sample count,
  else `Unsupported(Timing)`. Together these make pictures and samples one to one in constant
  memory, and they refuse a source whose output order differs from its presentation order (equal
  presentation times output in another order included: fail closed). A kept picture goes on to
  the scale; a dropped one is only hashed. At most 17 hashes wait between push and pull; an
  18th is `Unsupported(Timing)`.
- `flush` takes no cancel flag; the flag is read before it.

## Source picture hash (`reference.source_hash`)

- Every source picture whose access unit has a decoded picture hash SEI (payloadType 132, a
  suffix SEI) is checked, kept or dropped. The payload comes from the own SEI scan of that
  sample, matched to the picture by its `tag`. The scan never drops a 132 message of the
  decoded layer (`nuh_layer_id` 0; a suffix SEI in the `hvcC` has no picture): one that would
  pass the scan's fixed per-picture cap of 1 MiB is `Unsupported(Sei)`, not a silent
  skip (the `hashes` flag of `Scan::new`, set by the reference path only; `av1::check` still
  drops what hevc-rs drops). H.265 allows more than one 132 message on a picture, also of
  different types (D.3.1 limits only identical repeats): every type is checked, and all must
  match. Two messages of one type with different values are `Malformed`, and so is a message in a
  sample with no open picture (before the first slice, or after an end of sequence). In a prefix
  SEI the type 132 is reserved (D.2.1), so it is no hash and is not given to the reference path;
  its bytes still count toward the 1 MiB cap of its picture, as hevc-rs counts every message it
  keeps with metadata on, so the cap is the same with and without `hashes`. A sample with two
  pictures is `Unsupported(Timing)`. The parsed hashes of the pictures between push and pull (at
  most the 17 of the decoder's reorder) are held with their tags.
- The hash is computed by this crate (`src/md5.rs`, `src/hash.rs`) over the **uncropped**
  decoded picture, as H.265 D.3.20 defines it, with samples above 8 bits as two bytes, low byte
  first, one value per colour component:
  - `hash_type` 0: MD5 (RFC 1321), 16 bytes per component;
  - `hash_type` 1: CRC-16, polynomial 0x1021, initial value 0xFFFF, over the sample bytes
    followed by two zero bytes (the D.3.20 augmentation; check value of `"123456789"`
    0xE5CC, CRC-16/AUG-CCITT), 2 bytes per component;
  - `hash_type` 2: checksum with the D.3.20 position mask, 4 bytes per component.
- `hash_type` is read first: above 2 (reserved) is `Unsupported(Sei)`, since a hash the crate
  cannot check is not a hash that passed; an empty payload is `Malformed`. Then the payload must
  be exactly `1 + 3 * n` bytes (`n` = 16, 2 or 4): three components, since only 4:2:0 sources
  pass the allow-list. Any other length is `Malformed`.
- hevc-rs's own `Options::check_hash` is not used: the check must be this crate's.
- `summary = [pictures checked, decode index of the first mismatch in presentation order, or
  -1]`. A source with no SEI 132 passes with `[0, -1]`; this is the record's "no source hash".
- In CI the conformance streams are Annex B, which the own scan does not read, so their SEI
  messages come from hevc-rs (`Picture::sei`). The own scan is tested on the MP4 and MOV
  fixtures and by unit tests.
- Known limit: x265 3.5 with `hash=2` (CRC, not its default) starts the chroma CRC again at
  every CTU row, so its CRC of a picture taller than one CTU row is wrong. Such a source fails
  `source_hash` although its pictures are good; the check stays fail closed. This is read from the
  x265 3.5 source (`FrameEncoder::initDecodedPictureHashSEI`), not confirmed by another decoder.
- Needs hevc-rs to give the uncropped picture and the conformance window offsets (a small
  opt-in hevc-rs option, default output unchanged; plan step H below). The reference crops by
  those offsets before the scale.

## Scale

- Target size: this crate's `scale::size` of the source sample-entry size and
  `params.short_side_cap`. Chroma siting: source siting from the source VUI
  `chroma_sample_loc_type`, target siting `scale::siting` of it. Filter Lanczos-3.
- The `yuvscale::Scaler` always runs, also at an unchanged size: `scale::siting` maps types 1,
  3, 4 and 5 to 0, and yuvscale resamples chroma whenever the siting changes. At an unchanged
  size and siting it returns the input byte for byte. It is built once for the size pair and
  reads borrowed planes with strides, so the crop is an offset, not a copy.

## Copy decode (`reference.decode`)

- The copy's video samples in decode order, one temporal unit each, through
  `av1::Decoder::decode_temporal_unit` with film grain off and metadata not kept; frames are
  recycled. av1-rs decodes the intra and inter frames of a profile 0 stream, so a copy may be
  coded inter (a key frame, then inter frames that refer to the frames before them). The decode
  refuses a frame with a tile that fails the exit check of spec 8.2.4 (av1-rs
  `tile_exit_check`), as libaom does, so such a copy fails the decode check.
- The sink of the source side decodes the copy's next sample for each kept frame, so the copy is
  read in step with the source and no frame waits.
- The check passes when every unit decodes, each gives one shown frame, the frame count equals
  the kept count, and each frame has the expected size, 4:2:0 and the source bit depth, in the
  room of the freed source picture (below). A missing sample fails at the kept frame that has
  none, a sample left over at the index past the last kept frame, and a sample the container
  reader cannot read fails like one that does not decode. Only the cancel flag, the limits and
  I/O are errors.
- `summary = [frames decoded, kept index of the first failing frame or -1]`. After the first
  failing frame no sample is decoded, and `reference.ssimulacra2` and `reference.temporal` do
  not run. The source walk goes on, for `reference.source_hash`.
- In CI the copy is also decoded by dav1d and must be bit-exact with av1-rs (plan, Decode row).

## SSIMULACRA2 (`reference.ssimulacra2`)

- Per kept frame, `Ssimulacra2::score(reference, copy)` (the C1 port), both images converted
  as below. One scorer for the copy size, built once.
- Histogram: 10 000 bins of 0.01 over `[0, 100)`; a score below 0 goes in bin 0, a score of 100
  or more in bin 9 999. `p1` is the lower edge of the first bin at which the cumulative count
  reaches `ceil(N / 100)`. `min` and `mean` are exact, from the scores (`mean` over a running
  f64 sum).
- Figures as integers in hundredths: `floor(100 * score)`. `summary = [min, index of the min
  frame]` (the first kept frame with that score, counted from 0); `p1` and `mean` are figures
  of the record (`Record.ssimulacra2`, JSON `"ssimulacra2":{"p1":N,"mean":N}`, `docs/record.md`).
  The check passes when `min` and `p1` meet their floors.

### Conversion to the SSIMULACRA2 input

Both frames go through the same conversion. The CI oracle (libjxl `ssimulacra2`) reads the same
RGB, written as 16-bit PPM, so the oracle checks the metric; a separate CI check holds the
conversion against ffmpeg `zscale` (point chroma resampling, `npl=1000` for HLG and PQ, the source
matrix, range and transfer, with code 2 passed to zscale as 709 explicitly; PSNR per channel at
least 50 dB). The HLG oracle fixtures use primaries 9, because zimg takes the HLG luminance from
the signalled primaries while this crate fixes the BT.2020 coefficients. zimg 3.0.4 also needs
the centre chroma siting (its point filter then replicates), approximate gamma off (ffmpeg's
default `agamma=1` puts every curve in a table and gives HLG a gamma of 1.2 per channel), output
primaries equal to the input ones (no gamut step), and two steps with 16-bit R'G'B' between them,
because zimg clips only when it writes integers and the HLG OOTF mixes the channels
(`tests/oracle/colour.sh`, `docs/testing.md`). The 16-bit oracle pairs are made by that zscale
graph.

1. Chroma to 4:4:4 by replication: each chroma sample covers its 2x2 luma block (the same for
   both frames, so the siting does not matter here).
2. Y'CbCr to R'G'B' with the source VUI matrix and range (the copy carries the same values; the
   colour checks hold it): matrix 1 and 2 BT.709 (KR 0.2126, KB 0.0722), matrix 5 and 6
   BT.601 (KR 0.299, KB 0.114), matrix 9 BT.2020 non-constant luminance (KR 0.2627,
   KB 0.0593). Then clamp each of R', G', B' to `[0, 1]`, for every transfer.
3. R'G'B' to linear:
   - transfer 1, 2, 6, 14, 15 (SDR): BT.1886, `L = E'^2.4` (Lw = 1, Lb = 0);
   - transfer 13: the sRGB EOTF;
   - transfer 18 (HLG): BT.2100 HLG inverse OETF, then the OOTF for a 1000 cd/m2 display
     (system gamma 1.2, luminance `Ys` with the BT.2020 coefficients 0.2627, 0.6780, 0.0593,
     whatever the signalled primaries) with Lw = 1000, Lb = 0, and `L = Fd / 1000`;
   - transfer 16 (PQ, a proposal): the SMPTE ST 2084 / BT.2100 PQ EOTF per R, G and
     B (no OOTF: PQ is display-referred), `m1 = 2610/16384`, `m2 = 2523/4096 * 128`,
     `c1 = 3424/4096`, `c2 = 2413/4096 * 32`, `c3 = 2392/4096 * 32`, peak 10 000 cd/m2, to
     absolute display light `Fd`; then `L = min(Fd, 1000) / 1000`. Known limit: differences
     above 1000 cd/m2 are not scored.
   Code 2 (unspecified) is read as BT.709 and BT.1886 in the gate only; the copy signals 2
   unchanged.
4. No gamut mapping: the primaries (1, 2, 5, 6, 9) do not change the conversion; they are
   scored as they are, in both frames and the oracle.
5. Encode with the sRGB OETF to 16 bits: `round(65535 * oetf(clamp(L, 0, 1)))`, as
   `Image::Rgb16`.

Every power, exponent and logarithm of the conversion goes through a deterministic port
(fdlibm `pow` and `exp`, as yuvscale-rs ports `sin`; its notice goes in `NOTICE`), not
`f64::powf`, so the conversion does not depend on the host's libm. The scorer itself keeps the
libm calls `docs/ssimulacra2.md` lists; making those host-independent is a separate item.

The codes 2, 5, 6 and PQ come from the colour allow-list extension; this conversion is its one
implementation (the pipeline has none). The CI oracle cases cover each matrix and transfer of
the table with the extension's fixtures.

## Temporal (`reference.temporal`)

- Per kept frame `f`: `d(f) = floor(4000 * sum |Y_copy - Y_ref| / (W * H))` for 8-bit frames and
  `floor(1000 * sum |Y_copy - Y_ref| / (W * H))` for 10-bit frames: the mean absolute luma
  difference in 10-bit code values, times 1000.
- The check passes when `|d(f) - d(f - 1)| <= T` for every `f > 0`.
- `summary = [max |d(f) - d(f - 1)|, the f of that maximum, or -1 with one frame]`.
- Why: a copy whose quality steps between frames (the encoder rate cap can move one frame from
  q75 to q60) shows as pumping; this check sees it.

## Floors

One table, `FLOORS` in `src/score.rs`. The values are fixed (2026-12-14). They can be raised
later from results on real videos:

| Floor | Value | Unit |
|---|---|---|
| SSIMULACRA2 min | 6000 | hundredths (60.00) |
| SSIMULACRA2 p1 | 7000 | hundredths (70.00) |
| Temporal `T` | 8000 | 10-bit code values x 1000 (8 at 10 bit, 2 at 8 bit) |

## Memory, threads, cancel

- `Limits` gains `max_threads` (finite default 1). The stages run one after another per frame,
  so each library call gets `max_threads` threads; none runs beside another. The SSIMULACRA2
  scorer and the AV1 decoder get them too and use at most 8 (`ssimulacra2::MAX_THREADS`), as
  does the conversion, which splits the rows of a frame into one band for each thread, and uses
  one thread for each 16384 pixels (4096 for HLG), at least one. Its thread stacks are those
  the SSIMULACRA2 part allows for, as the two never run together.
  `Limits::new(max_alloc)` sets 1. Above 1, yuvscale-rs runs its bands on its process-wide pool,
  at most `max_threads - 1` of its workers per call.
- **Split.** The base is `max_alloc` less what the record already holds (the `unequal` paths, as
  `check_av1` does for its other steps). It is split in the parts of the table below, 794 at the
  default caps and 1483 with the full-resolution opt-in (`short_side_cap: None`). Each library gets
  its share as its own `max_alloc`; a library's alloc error is `LimitExceeded`. `Split::new` gives
  each part as `base * part / total`, rounded down, with checked arithmetic.
- **The parts.** The goal is every source within Level 5.1, High tier, whose copy the SSIMULACRA2
  part holds. The bytes are the most each part needs, read from the sources at the pinned commits
  and searched over the picture sizes of that level (at most 8 912 896 luma samples, no side above
  8444). One part is 1 MiB. Unit tests check that the parts marked `*` hold their worst case, and
  that the copy decode part holds the largest figure of its rows; `tests/decode_peak.rs` also
  measures the decoder's peak heap against that part. For the walks part that worst case is a
  landscape copy (see its note below).

  | Part | Default | Worst source or copy | Bytes | Full | Worst source or copy | Bytes |
  |---|---|---|---|---|---|---|
  | Source decode `*` | 352 | 1256x7096, 10 bit, 12 pictures, CTB 32, an access unit of the whole CPB | 359 727 826 | 352 | the same | 359 727 826 |
  | Scale `*` | 32 | 8440x1056 to 8424x1054, 8 or 10 bit | 18 132 792 | 8 | 8440x1056 unchanged, siting type 3 or 5 to 0 | 4 551 328 |
  | Copy decode, intra | 176 | 7538x386, 10 bit, 8 pictures kept, 4 threads | 138 271 388 | 512 | 7680x1154, the same | 353 928 864 |
  | Copy decode, inter | 176 | 386x7682, 10 bit, 8 references and the current frame, 8 workers | 171 548 672 | 512 | 1154x7722, the same | 424 902 656 |
  | SSIMULACRA2 `*` | 138 | copy 2696x1080, 8 threads | 144 654 368 | 419 | 8192x1088, 8 threads | 438 714 368 |
  | Walks and buffers `*` | 96 | 8 912 896 coded samples to 2696x1080, 10 bit | 93 087 272 | 192 | 8192x1088, 10 bit | 183 105 512 |

  - *Source decode*: the derivation is below. Level 5.2, High tier, allows an access unit of
    33 000 000 bytes; that one can need 370 727 826 bytes and is then `LimitExceeded`.
  - *Scale*: the tap tables and one intermediate plane, allocated once; it does not depend on
    `max_threads`. A small cap needs less, because the plane shrinks faster than the taps grow. At
    an unchanged size only a siting change needs memory: types 3 and 5 need the plane, types 1 and 4
    only taps, types 0 and 2 nothing.
  - *Copy decode*: the figure is for intra-only frames with all eight slots full. A copy of shown key
    frames keeps no earlier frame while it decodes and needs at most 45 472 412 bytes at the default
    caps and 118 999 092 at full resolution. av1-rs pads the planes to blocks of 128, so a long and
    thin copy needs more than a 2696x1080 one. The inter figures are av1-rs's documented
    estimate for a decoder that holds 8 distinct reference frames and decodes a ninth (av1-rs's
    `docs/inter-decode.md`, section 3.2, and `docs/limits.md`): 41 bytes per luma sample and
    about 20 bytes per 4x4 block of mode info, of the frame with its sides rounded up to 128
    (512x7808 and 1280x7808), and 330 752 bytes of prediction scratch for each worker, at most 8
    workers (the decoder gets `max_threads` capped at 8, as SSIMULACRA2 does). A 10-bit frame
    costs the same as an 8-bit one (`u16` samples). The estimate is 171 548 672 bytes at the
    default caps and 424 902 656 at full resolution, which leaves 13 000 704 bytes (7.0%) and
    111 968 256 (20.9%) to spare. The estimate covers any stream the decoder accepts.
    `tests/decode_peak.rs` measures the real peak heap of the decode, with up to 8 workers, of
    what the pinned av1-rs video encoder makes at 386x7682 and at 1920x1080, and fails above
    the part. That encoder holds at most 4 distinct frames, codes 4 tiles at both sizes and no
    loop restoration or superres, so the measured peak is below the estimate's case. The CI log
    has a line for each, in the form `decode peak WxH: <peak> of <part> (spare <bytes>, <pct>%)`.
  - *SSIMULACRA2*: `48 * W * H + 364 * W * k + 278 528 * (t - 1)` bytes, with `t` the threads
    (`max_threads` from 1 to 8) and `k = min(t, 3)` (`docs/ssimulacra2.md`, Memory); the figures
    are for 8 threads or more, the most. 138 MiB is the least whole MiB that holds 2696x1080 and
    leaves 49 120 bytes; at 1080 lines the widest copy that fits is 2696x1080 (1080x2730 in
    portrait). A 21:9 source fits (2592x1080, 139 149 440 bytes). A wider copy, for example
    3840x1080, is `LimitExceeded`. The copies that the AV1 level bound lets through (below) are
    far smaller. A 3840x2160 copy needs 404 274 176 bytes: the 419 MiB full-resolution part
    holds it, the 138 MiB default part does not, so a 4K copy needs the full-resolution budget
    (1483 MiB in all).
  - *Walks and buffers*: the buffers listed below and a source sample of the whole CPB,
    22 000 000 bytes. The worst case leaves 7 576 024 bytes at the default caps and 18 221 080 at
    full resolution for the SEI scan and the sample tables of both files. That worst case is a
    2696x1080 copy: a portrait copy taller than 2696 lines, which the score part still holds up
    to 1080x2730, takes about 15 bytes more per added pixel (550 800 at 1080x2730), so the SEI
    scan and the tables get less than the CPB and 7 MiB. Such a copy fails the `level` check
    (2 916 000 luma samples at 1080x2700, above 2 359 296, below), but the reference check
    still runs on it. A part too small is `LimitExceeded`, never a check that passes.
  - The temporal check has no buffer of its own: it reads the luma of the scaled reference and of
    the copy's frame.
  - *Sample tables*: a plain file keeps only table offsets, so its length costs nothing. A
    fragmented file keeps 64 bytes for each `trun` and 24 for each box isobmff-rs does not parse
    (`mfhd`, `mdat`, `styp`, `sidx`, `sbgp`), in lists that take at most twice that. With a video
    and an audio `trun` and seven such boxes a fragment is at most 592 bytes, so three hours of 2 s
    fragments are at most 3.2 MB.

  The memory is not the only limit: a copy of more than 2 359 296 luma samples (2184x1080) is above
  AV1 level 4.1, so it fails the `level` check today (`docs/level.md`).
- **What the caller gives.** `max_alloc` 794 MiB at the default caps and 1483 MiB at full
  resolution. The limit of the process must be above that. Less memory is `LimitExceeded`, which is
  an `Err` and gives no record, never a check that passes.
- **The source decode part.** hevc-rs keeps two sets of planes: the references, and the output
  copies that wait for their turn. With `D = sps_max_dec_pic_buffering_minus1 + 1` and
  `R = sps_max_num_reorder_pics` it holds at most `D - 1` references, `R` waiting copies, the
  current picture and its copy, `D + R + 1` pictures. `R` is at most `D - 1`, so that is `2 * D`.
  At Levels 5.1 and 5.2 a 4K picture has `D` at most 6 (MaxDpbSize, H.265 A.4.2): 12 pictures. At
  10 bits a picture is `3 * W * H` bytes, plus 20 bytes per 16x16 block of motion for each
  reference and the current picture, plus the grids of the current picture (17 bytes per 4x4
  cell, 4 per 4x4 cell of the z-scan table, 56 per 16x16 CTB). For 12 pictures:

  | Coded size | Bytes | MiB |
  |---|---|---|
  | 3840x2160 | 315 202 560 | 300.6 |
  | 4096x2160 | 336 216 064 | 320.6 |
  | 4096x2176 | 338 690 048 | 323.0 |

  The coded data of the current picture is charged too. 352 MiB leaves 29 MiB for it at the
  largest size; the CPB of Level 5.1, High tier, is 22 MB. The bytes come from the hevc-rs source
  at the pinned commit; a unit test keeps them, and each conformance stream of
  `tests/conformance.txt` decodes inside the formula for its own SPS (CI prints `D` and `R`). The
  deepest is BUMPING_A with `D` 6 and `R` 4, 11 pictures. None with references has `R = D - 1`, so
  the case of `2 * D` pictures rests on the derivation alone.

  In smaller pictures `D` can be larger (8, 12 and 16 at three quarters, half and a quarter of the
  most samples), but `D` = 6 at the full size stays the largest case. The 16x16 CTB of the formula
  is the most expensive; Level 5 and above allows only 32 and 64, which gives the figure in the
  table of the parts.

  The pulled picture is charged from the coded size in the `hvcC`. A later SPS with a larger coded
  size and the same cropped size is legal, but its pictures are larger than that charge, so the
  source is `LimitExceeded`, whatever `max_alloc` is.

  At Level 6 and above MaxDpbSize is 16 for a 4K picture. A stream that uses all of it needs 32
  pictures, 780 to 840 MiB, and is `LimitExceeded`: the budget does not cover it.
- **Dolby Vision 8.4 sources** (`docs/tracks.md`, source check 6). The source walk reads each
  sample's RPU from the sample buffer, checks it as `tracks::check` does, and holds it by its
  decode index until its picture comes out, so the RPUs leave in presentation order. As each
  leaves, the scene-cut rule runs: a scene cut on a dropped frame moves to the next kept frame,
  which must have DM data, else `Unsupported(DolbyVision)`. At most 32 are held (a sample read
  with 32 held is `Unsupported(DolbyVision)`, before its RPU is parsed), each charged at 1 MiB,
  the limit of one dovi-rs call: their 32 MiB are taken from the **source decode part**, the
  part that holds the source pictures, for a Dolby Vision source only. hevc-rs then gets
  320 MiB at 794 or 1483 MiB (less than 32 MiB is `LimitExceeded`). That holds 12 pictures of
  3840x2160 with a coded picture of 19 000 000 bytes and 1 MiB more, not one of the whole 22 MB
  CPB, and not the 4096-wide sizes of the table above with the whole CPB: such a source is
  `LimitExceeded` (a unit test keeps the 3840x2160 figures). The walks part is charged 128 KiB
  for the RPU NAL unit buffer and the payload dovi-rs unescapes from it (64 KiB each), and the
  32 entries of the held RPU list.
- **The crate's own buffers**, charged to the walks-and-buffers part: the uncropped pulled source
  picture (it leaves hevc-rs's ledger on `pull`; reserved up front from the coded size of the
  `hvcC`), the sample buffer for `push` (grown to the largest sample so far and charged as it
  grows, as `av1::check` reads samples), the scaled reference, two RGB16 frames of `6 * W * H`
  bytes each, the histogram of 80 000 bytes, the interpolation tables of the conversion (65 537
  `f32` nodes each: one table, 262 148 bytes, or two for HLG, 524 296; `Converter::bytes`), the
  SEI scan with the held 132 payloads, the cursor ring, and the two sample walks (decode and
  timestamps), 32 KiB each (isobmff-rs's seven windows of 4 KiB). The SSIMULACRA2 scorer is
  charged to its own part. At most one decoded source picture is held, and it is freed before the
  scaled frame goes on. Only the sample tables of a fragmented file grow with the video length.
  What is left after the buffers allocated up front is for the sample buffer and the SEI scan.
- **The copy side** adds a third sample walk and no large buffer: the decoded copy frame, which
  av1-rs stops charging when it returns it, takes the room of the freed source picture (a copy is
  never larger than its coded source; a frame of more bytes fails `reference.decode`), and the
  copy's samples go through the sample buffer of the source, which is free after the `push`. The
  copy's movie, its sample walk, the RGB16 frames, the histogram and the conversion tables are
  charged to the walks part with the source's buffers, before the first `push`.
- **Before any decode** the crate allocates the scorer, the RGB16 frames, the pulled picture and
  the scaled reference; a `max_alloc` too small for them is `LimitExceeded` before the first
  `push`. The libraries and the sample buffer check their shares as they go.
- The cancel flag is read once per frame here and inside every library call.

Cost: `fixture_reference_cost` logs the time of each stage in milliseconds per kept frame, in
release on GitHub-hosted runners: x86_64 in the `fixtures` job (in its container), arm64 in
`cost-arm64` (native). The copies are 640x360; "rest" is the source side less the decode (read,
SEI scan, scale and hash). First figures, from the run that wired the path in:

| Copy, threads | Arch | Source decode | Rest | Copy decode | Conversion | SSIMULACRA2 | Whole |
|---|---|---|---|---|---|---|---|
| `m4a_full`, 1 | x86_64 | 22.0 | 16.4 | 3.0 | 7.6 | 306.8 | 334.5 |
| `m4a_full`, 4 | x86_64 | 15.0 | 9.7 | 3.1 | 7.7 | 300.6 | 335.0 |
| `m4_full`, 1 | x86_64 | 10.3 | 9.1 | 3.5 | 7.3 | 299.3 | 333.6 |
| `m4_full`, 4 | x86_64 | 11.5 | 7.6 | 3.4 | 7.3 | 300.1 | 331.9 |
| `m4a_full`, 1 | arm64 | 15.7 | 14.1 | 3.8 | 6.4 | 46.5 | 87.1 |
| `m4a_full`, 4 | arm64 | 14.8 | 9.7 | 2.7 | 6.5 | 46.5 | 80.8 |
| `m4_full`, 1 | arm64 | 9.9 | 14.2 | 4.2 | 6.4 | 46.4 | 82.5 |
| `m4_full`, 4 | arm64 | 10.8 | 10.0 | 3.0 | 6.4 | 46.5 | 78.3 |

These figures are from before the scorer took `max_threads` and before its FMA and SIMD kernels
(`docs/ssimulacra2.md`, Streaming and threads, Float choices); then SSIMULACRA2 took most of
the time, and on x86_64 about 6.5 times its arm64 time.

## Decisions (accepted in review, 2026-12-11)

- The source hash is this crate's own, over the uncropped picture from a new hevc-rs option,
  not hevc-rs `hash_ok`.
- The temporal figure and floor as above, fixed with the other floors (2026-12-14); the first
  figures come from the M4a run, with the per-frame values around a quality step.
- The conversion: own Y'CbCr to linear to 16-bit sRGB-encoded RGB, the same RGB to the oracle;
  HLG at 1000 cd/m2.
- `Limits::max_threads`, finite default 1.
- The SSIMULACRA2 figures in hundredths: `summary = [min, index of the min frame]`, `p1` and
  `mean` as record figures; the JSON stays at `"v":1`, which is not fixed until these checks land.
- The colour codes 2, 5, 6 and PQ (transfer 16) in the conversion as above, from the colour
  allow-list extension.
- Step 2: the source side with a caller-supplied sink, not yet run by `check_av1`;
  `Limits::new(max_alloc)` as the one-thread constructor; every hash of a picture is checked, and
  two of one type that differ are `Malformed`; 192 parts for the walks and buffers at full
  resolution; hevc-rs and yuvscale-rs are optimised in test builds.

## Plan

Each step is one PR, with its tests, docs and CI in the same PR.

| Step | Repo | What | Size |
|---|---|---|---|
| 0 | vidgate-rs | This note | docs |
| H | hevc-rs | `Options::uncropped` and `Info::conformance_window` (hevc-rs #66); default output byte-identical; a test with a cropped stream. The output copy is made at decode time, so the DPB is unchanged | S |
| 1 | vidgate-rs | `src/md5.rs` (RFC 1321 A.5 vectors), `src/hash.rs` (D.3.20 MD5, CRC, checksum on planes; synthetic vectors for each `hash_type`, the CRC check value, payload-length and reserved-type cases) | about 400 lines |
| 2 | vidgate-rs | `src/reference.rs` source side: decode walk, timestamp cursor, own SEI 132, pairing, kept set, crop, scale; `Limits::max_threads`; the split; pin hevc-rs (step H) and add yuvscale-rs; CI: the hevc-rs conformance streams with SEI 132 (cropped ones included) through the own hash | about 700 lines; the code is `src/reference.rs` |
| 3 | vidgate-rs | `src/colour.rs` (conversion, fdlibm ports, `NOTICE`), histogram, temporal, floor table; CI: libjxl `ssimulacra2` on the PPM pairs, the conversion against `zscale` | about 600 lines; done: `src/colour.rs`, `src/score.rs` |
| 4 | vidgate-rs | Copy decode, the four checks in `Record` and the JSON (`docs/record.md`), alloc and cancel tests, dav1d bit-exact in CI, the cost report | about 500 lines; done: `src/reference.rs`, `src/record.rs` |

Tests that must exist when the path is wired in:

- a copy equal to the reference passes every reference check;
- a copy with one frame changed fails `ssimulacra2`, and its summary names that frame;
- a copy with a quality step between two frames above `T` fails `temporal`;
- a copy with one frame missing fails `decode`;
- the M4a source with one byte of one SEI 132 changed fails `source_hash`; a source with no SEI
  132 gives `[0, -1]`; a cropped source (coded 1088) is hashed uncropped and cropped for the
  reference; a one-component hash payload is `Malformed`;
- the P2 fixtures (RASL after a starting CRA, `pic_output_flag` 0, `no_output_of_prior_pics_flag`
  1) are each `Unsupported(Timing)`;
- with the full-frame-rate opt-in, a 120 fps source keeps the same frames as `timing::check`;
- a source with chroma siting type 1 at an unchanged size gives a resampled reference;
- a `max_alloc` below the own buffers gives `LimitExceeded` before any `push`;
- the cancel flag set before frame `k` gives `Cancelled`.
- Step 2 has the source-side tests: the hash of each type over the fixtures, two cropped movies
  and conformance streams, the kept set against `timing::check`, the resampled siting type 1, the
  limit and the cancel tests.
