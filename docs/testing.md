# Testing

CI (`.github/workflows/ci.yml`) runs on a PR from a `/ci` comment (`.github/workflows/pr.yml`),
with fuzzing and Semgrep; a push to a PR starts nothing. It has five jobs. `test`, `oracle` and `fixtures` run on
GitHub-hosted `ubuntu-24.04` runners and are built from `.github/ci/Dockerfile`; `arm64` runs on
`ubuntu-24.04-arm` without Docker; so does `cost-arm64`.

- `test` checks that `Cargo.toml` and `Cargo.lock` do not name vidcopy (the gate is written
  separately from the pipeline) and that no file under `src/` other than `src/dovi_carry.rs`
  names the `dovi` crate (`dovi::`, `dovi as`, `extern crate dovi`), then runs
  `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test`
  (which skips the two `decode_peak` tests),
  `tests/decode_peak.rs` with `--nocapture` (its peak lines), and the unit tests again with
  `VIDGATE_SIMD=scalar` (the scalar SHA-256 kernel and scalar SSIMULACRA2).
- `arm64` installs the toolchain of `rust-toolchain.toml` with rustup and runs the unit tests
  natively on arm64 (the aarch64 SHA2 kernel and the NEON SSIMULACRA2 kernels), then again
  with `VIDGATE_SIMD=scalar`.
- `oracle` compares the SSIMULACRA2 port with libjxl's tool on synthetic pairs (Oracle, below).
- `fixtures` makes the fixtures and the AV1 copies of them, and runs the census and sample-entry
  tests over both and the timing, track and AV1 checks and the record over each copy (Fixtures
  and Copies, below), the reference path (Reference path, below), and the colour conversion
  against ffmpeg `zscale` (Colour conversion, below). It runs the fixture tests in release,
  since the reference path scores every copy with SSIMULACRA2, and it uploads the fixtures and
  copies for `cost-arm64`.
- `cost-arm64` (after `fixtures`) downloads those files and runs `fixture_reference_cost` in
  release natively on arm64, so the per-frame cost of the reference path is logged for aarch64
  as well as for the x86-64 run of `fixtures` (`docs/reference.md`, Cost).
  It then runs `fixture_ssimulacra2_cost` alone with `--test-threads=1`; `fixtures` skips that
  test and runs it again on its own after the other fixture tests.

The dependencies, isobmff-rs, av1-rs, hevc-rs and yuvscale-rs (which brings rayon), are fetched by `cargo fetch --locked` in their
own image layer; every cargo step of the crate after it runs offline. The crate root denies
`unsafe_code`, `unsafe_op_in_unsafe_fn` and `clippy::undocumented_unsafe_blocks`; only the
SHA-256 kernel dispatch functions and their load/store helper modules in `src/sha256.rs` allow
`unsafe_code`, and every region is listed in `docs/safety.md`. Non-test code also denies
`unwrap`, `expect`, `panic`, `todo` and `unimplemented` (`src/lib.rs`).

## Unit tests (`cargo test`)

In `src/ssimulacra2.rs`:

- **Identical images** score exactly `100.0`. libjxl gives exactly 100 too, for the reason given
  in `docs/ssimulacra2.md`. This is checked for 8-bit and 16-bit input at 8x8, 33x17, 64x40 and
  17x70.
- **A distortion** scores below 100. Scoring again with the same scorer gives the same value.
  8-bit `v` and 16-bit `257·v` give the same score within 1e-3.
- **Errors.** `TooSmall` below 8x8, `SizeMismatch` for a wrong sample count, `LimitExceeded` one
  byte under the buffer size and on size overflow, and `Cancelled`; `downsample_fails_closed`
  gives `Internal` for a plane shorter than its size, and `short_buffers_fail_closed` for
  planes, and for a vertical-pass state or output row shorter than its size. The test also checks
  the memory formula `48·W·H + 364·W·k + 278 528·(t - 1)` for each thread count and that 1080p
  fits 100 MiB. `plane_task_matches_old` checks the streamed plane task against the whole-plane
  blur and norms, bit for bit. `blur_row_matches_old`, `col_step_matches_blur_cols`,
  `norms_row_matches_plane_norms`, `to_xyb_matches_xyb_pixel`, `to_linear16_matches` and
  `downsample_matches_old` check each kernel, scalar and SIMD (AVX2 and FMA on x86_64, NEON on
  aarch64), against the scalar code it replaced, bit for bit (a NaN is compared as any NaN), at
  lengths around the block size and up to 321, on ordinary values and on the edge cases: zeros
  of both signs, subnormals, huge values, infinities and NaN, with a zero denominator for the
  norms and the sentinels around the buffers of `col_step`. `simd_kernels_match_scalar` checks
  that the dispatch (`Simd::get`) gives the kernels exactly when the CPU has them and
  `VIDGATE_SIMD=scalar` is not set, and that whole scores through them match the plain code.
- **Pinned scores.** `scores_are_pinned` hashes (FNV-1a over the f64 bits) the scores of 8 and
  16-bit pairs at seven sizes from 8x8 to 321x181, at 1, 2, 3, 4, 7 and 8 threads, and compares
  each hash with one value printed from the plain code. `fixture_ssimulacra2_cost` does the
  same at 640x360 and 1920x1080, in the `fixtures` and `cost-arm64` jobs. `scores_are_pinned`
  runs on every path CI tests: x86_64 and arm64, each with and without `VIDGATE_SIMD=scalar`.
- **Blur coefficients.** `n2`, `d1`, `mul_in`, `mul_prev` and `mul_prev2` of all three filters
  are checked against the `CreateRecursiveGaussian` formula, evaluated in double precision
  outside the crate. The test also checks the shifted tables, and that `d1` of the third filter
  is not 0.
- **Blur impulse response.** In a 41-wide row (the 4-wide block path) and a 41x41 plane (both
  passes), the response matches the double-precision recursion within 2e-6 and sums to 1.
- **sRGB to linear and XYB.** A few pixels are checked against hand computation with the exact
  sRGB curve, the opsin matrix and true cube roots: black, white, red, green, blue and one mixed
  colour.
- **Downsampling** in place, with the odd last row and column repeated.
- **8x8**, which scores with two scales.

Symmetry is not asserted: SSIMULACRA2 is not symmetric.

The box reader, the sample census and the sample-entry walk have byte-builder unit tests in
`src/boxes.rs`, `src/census.rs` and `src/entry.rs`, listed in `docs/census.md`. The timing
checks and the track and box checks have them in `src/timing.rs`, `src/tracks.rs` and
`src/dolby.rs`, each with a copy written by isobmff-rs's `MovieWriter`, listed in
`docs/timing.md` and `docs/tracks.md`; the source refusals of `src/other.rs` have source-only
byte-builder tests, listed in `docs/tracks.md`. The AV1 bitstream checks have them in `src/av1.rs`, with
copies of av1-rs encodes (stills, and inter copies from its video encoder, the dev-dependency
feature `unstable-video`) and hand-written AV1 headers, the AV1 Annex A vectors, and the SEI
and metadata vectors (with `src/sei.rs`: MDCV, CLL, the type table, dropped frames,
presentation order, and a prefix SEI 132 that counts toward the cap but is not a hash), listed
with every check bit in `docs/av1.md`. The inter copy tests are `inter_copy_passes` (key and
inter units with persisting metadata pass), `late_metadata_on_an_inter_unit` (`frames` bit 7)
and `persisting_change_on_an_inter_unit` (a repeat passes, a change fails `metadata` bit 1);
`frames_bits` holds the switch frame and the first unit without a sequence header. The record
has them in `src/record.rs` (`copy_readable`, the `ftyp` rule, the codecs strings, the pass rule
and the JSON form), listed in `docs/record.md`; there `inter_copy_decodes` runs the reference
decode check over a copy coded inter by av1-rs's video encoder (all three units decode). The
reference path's source side has them in `src/reference.rs` (the split, ranks and pairing, crop
offsets, the crop and scale and the uncropped hash of a synthetic picture, the buffers charged
before the first push, and the budget table of level 5.1 with the conversion's tables),
`src/hash.rs` and `src/md5.rs`.

The conversion to the SSIMULACRA2 input has them in `src/colour.rs`: `pow` and `exp` known
answers (evaluated with `bc`) and agreement with the platform library, the refused codes, every
matrix and range, every transfer, exact black and white, the clamp of values outside the nominal
range, odd sizes (each 2x2 block takes its chroma sample), wrong sizes, depth and cancel, the
size and limit of the interpolation tables, and the tables against the direct formula. The
scores have them in `src/score.rs`: the floors and histogram size, no frame does not pass, a
non-finite score is an error and changes nothing, the min and p1 floor boundaries, p1 over
`ceil(n / 100)` frames, the bin edges and clamps, the exact mean, the first frame of a tie, and
the temporal figure (scaled to the depth, read by stride, refused on mismatch, its steps, floor
and a quality step above `T`).

`src/sha256.rs` has the NIST CAVP and FIPS 180-2 vectors, every split of a message, `hash` over a
reader (cancel and a failed read), and the kernel parity and dispatch tests listed in
`docs/safety.md`.

## Copy decode peak heap (`tests/decode_peak.rs`, job `test`)

A counting global allocator measures the peak heap of av1-rs's decoder over an inter copy, with
the options and limits of the reference path: film grain off, metadata not kept, 8 workers (the
most it gets), and the default copy decode part (176 MiB) as `max_alloc`. The copy is 12 frames
from av1-rs's video encoder (the dev-dependency feature `unstable-video`; `Speed::Fast`, quality
30, no key frame after the first), so the reference slots are full. The peak is read from the
decode alone: the counter is reset to the heap in use after the copy is built. Two tests, run one
at a time: `decode_peak_386x7682` (10 bit, the worst copy of the default caps) and
`decode_peak_1920x1080` (10 bit). Each prints one line and fails when the peak is above the part:

```
decode peak 386x7682: <peak> of <part> (spare <bytes>, <pct>%)
```

The job `test` (the `ci` target of `.github/ci/Dockerfile`) runs it in `cargo test --locked`,
where a passing test prints nothing, so a step after that runs the file again with `--nocapture`
and the log carries the lines. The peak is checked against the part; `docs/reference.md`
(Memory) has the estimate of the worst stream. The encoder holds 4 distinct frames in its 8
slots and codes 4 tiles at both sizes, with no loop restoration, so the peak is that of 4
distinct references, the current frame and 4 tile workers, not the estimate's case.

## Fixtures (`tests/census.rs`, `tests/entry.rs`, job `fixtures`)

There is one fixture recipe, vidcopy-rs's `tests/fixtures/make.sh` with its `SHA256SUMS`. The
`fixture-recipe` stage fetches both from raw.githubusercontent.com at the pinned commit
`5e8fd061ed03101a783d5217856e3e0f157c39d1` (a file fetch, not a Cargo dependency). The `fixtures`
stage runs the script on the `fixture-tools` image (Debian 12.0 with apt on the 2023-06-12
snapshot: `ffmpeg` 7:5.1.3-1, `libx265-199` 3.5-2+b1, and dovi_tool 2.3.4 from its GitHub release,
checked by SHA-256: the pins of vidcopy-rs's own fixture stage), and the script checks every file
against `SHA256SUMS`, so a different file fails the job. The `copies` stage keeps its own pin of
vidcopy-rs (below), so the copies do not move with the recipe.
The fixtures are small synthetic HEVC movies from ffmpeg's `testsrc2`: MOV files of video only,
with PCM audio and with two video tracks, MP4 files with AAC audio and `udta`/`meta`, an HLG file,
a file with a `tapt`, an HLG file with `mdcv` and `clli` boxes, files with BT.601 625-line and
525-line colour codes, PQ files whose HDR metadata is in SEI messages, in boxes, or in both, and
two PQ files whose SEI differs from the boxes (`pq_boxes_differ.mov`, `pq_mdcv_differ.mov`).
Eight Dolby Vision MP4 files are HLG with an RPU in every sample: two 8.4 sources at 24 and
60 frames per second (`dv84.mp4`, `dv84_60.mp4`, 256x144), one at 1280x720 that is copied
scaled (`dv84_720.mp4`), one at 640x360 with B-frames (`dv84_b.mp4`, not read by vidgate's
tests), and four that a source check refuses (`dv81.mp4`, `dv84_hev1.mp4`, `dv84_nal63.mp4`,
`dv84_8bit.mp4`, 256x144); only `tests/copies.rs` and the reference path read them.
The recipe also makes H.264 (`avc1`) movies (`h264_*`, libx264). The `fixtures` stage adds one
that the recipe does not make, `h264_fi.mov` (x264 `fake-interlaced=1`: `frame_mbs_only_flag` 0
with frame pictures), with no pinned sum.

The `fixture-tests` stage puts them in `/fixtures` (`VIDGATE_FIXTURES`) and runs the two tests,
which need the `fixtures` feature, so a plain `cargo test` skips them:

- `tests/census.rs`: the census of every fixture passes, every track has samples, and the video
  track of each video-only MOV has the recipe's frame count (120, 30, 3 or 480).
- `tests/entry.rs`: every video sample entry of every fixture is `hvc1` with an `hvcC` and passes
  the sample-entry walk (two entries for the file with two video tracks).

## Copies (`tests/copies.rs`, job `fixtures`)

Every copy that vidgate checks is a fragmented MP4, so the `trun` path of the census needs real
files as well as the byte builders. The `copies` stage clones vidcopy-rs, checks out the pinned
commit `5e8fd061ed03101a783d5217856e3e0f157c39d1` (the fixture recipe's commit;
it builds with its own `Cargo.lock`) and
runs its pipeline tests in release over the fixtures with `VIDCOPY_OUT=/copies` (all but seven that write no copy), so every checked
copy is kept. The stage only makes files: vidgate has no Cargo dependency on vidcopy-rs, and the
`test` job fails if `Cargo.toml` or `Cargo.lock` names it.

The `fixture-tests` stage puts the copies in `/copies` (`VIDGATE_COPIES`) and runs
`tests/copies.rs` over the thirteen copies (`m4`, `m4a`, `hdr`, `m4_full`, `m4a_full`, `tapt`,
`hdr_boxes`, `unspec`, `bt601_625`, `bt601_525`, `pq`, `pq_sei`, `pq_boxes`, each
`<stem>.av1.mp4`; the `tapt` copy is scaled to a short side of 180). The tests of the stage run in
release (`cargo test --release`) with `--show-output`, so the per-copy scores print:

- the census of every copy passes, and the video track (the first track) has the kept frame
  count (60, 60, 30, 120, 60, then 3 for each of the other eight) with a non-zero byte total;
- every copy has one video sample entry, `av01` with an `av1C`, and it passes the sample-entry
  walk;
- `timing::check` of each copy against its source fixture (`m4.mov`, `m4a.mov`, `hdr.mov`,
  `m4_full.mp4`, `m4a_full.mp4`, `tapt.mov`, `hdr_boxes.mov`, `unspec.mov`, `bt601_625.mov`,
  `bt601_525.mov`, `pq.mov`, `pq_sei.mov`, `pq_boxes.mov`) without the full-frame-rate
  opt-in, as vidcopy-rs made them: `frame_count`, `pts`, `edit_list` and `av_offset` all run and
  pass, `frame_count` is `[K, K]` with K the kept frame count above, and `av_offset` compares the
  video track plus the AAC track of the two `_full` fixtures;
- `tracks::check` of each copy against its source fixture: every check runs and passes,
  `metadata` included (the QuickTime data handler in the `minf` of the MOV sources is left out
  of a copy, `docs/tracks.md`), `aperture` on the scaled `tapt` copy, and `entry` on the
  `mdcv`/`clli` boxes of the `hdr_boxes` copy. The `sidx` summaries are `[1, 0]`, `[1, 0]`,
  `[1, 0]`, `[2, 0]`, `[1, 0]`, `[1, 0]` and `[1, 0]`, then `[1, 0]` for each of the six colour
  copies (references), the `rotation` summaries `[1, 0]`, `[1, 0]`, `[1, 0]`, `[2, 0]`, `[2, 0]`,
  `[1, 0]` and `[1, 0]`, then `[1, 0]` for each of the six (tracks compared), and the `dolby`
  summaries `[60, 0]`, `[60, 0]`, `[30, 0]`, `[120, 0]`, `[60, 0]`, `[3, 0]` and `[3, 0]`, then
  `[3, 0]` for each of the six (samples scanned);
- `av1::check` of each copy against its source fixture with the parameters it was made with
  (cap 360, and 180 for `tapt`, without the rate opt-in, quality 75, first try): every check
  runs and passes, `metadata` included (the source SEI as metadata OBUs), and the `level`
  summary is `[0, 1]` (level 2.1) for the six 640x360 copies and `[0, 0]` (level 2.0, the lowest
  level the level table allows for the small `tapt` copy and the six 320x180 colour copies). The
  `colour` summary is the source's code points, all limited range: 1, 1, 1 for the BT.709 copies,
  9, 18, 9 for the HLG copies (`hdr`, `hdr_boxes`), 2, 2, 2 for `unspec`, 5, 6, 5 for
  `bt601_625`, 6, 6, 6 for `bt601_525` and 9, 16, 9 for the three PQ copies;
- `check_av1` of each copy against its source fixture with the same parameters: an `Ok` record
  whose every check runs, the four reference checks included, with `source_hash` and `decode`
  passing (`decode` is `[frames, -1]`); the log gives, for each copy, `pass()`, the copy and
  source byte sizes, and the SSIMULACRA2 and temporal summaries and figures. Every check passes
  and so does `pass()`. (The `pq_sei` and `pq_boxes` sources carry x265's info SEI in the
  `hvcC` and again in band on the first picture; the copy carries it once, `docs/av1.md`,
  Metadata.) `ftyp` is `iso5` (`[0, 5]`) for the video-only copies and `iso6` (`[0, 6]`) for the
  two `_full` copies, whose AAC `roll` group the copy carries as an `sbgp` in each audio `traf`.
  The `q_idx` minimum and maximum are on the steps of the encoder rate cap at the copy's depth
  (quality 75, 60 and 45: 70, 107, 144 at 8 bits; 75, 111, 147 for the 10-bit `hdr`,
  `hdr_boxes`, `pq`, `pq_sei` and `pq_boxes`), `lowered` is at most the frame count, and the
  sizes are the file lengths. The video codecs string is `av01.0.LLM.DD` with the copy's
  declared level (`01`, `00` for `tapt` and the six colour copies) and depth (`08`, `10` for the
  five 10-bit copies); the two `_full` copies have one audio string, `mp4a.40.2` (ffmpeg's AAC
  encoder writes AAC-LC), the others none. No metadata item path is kept, since the copy's
  metadata equals the source's, and the copy's item count is 0: the fixtures set no tag (the MOV
  ones drop all metadata, the MP4 ones are written bit-exact).
- `copies_match_dav1d`: the `dav1d` stage decodes every copy with ffmpeg 5.1.3 `-c:v libdav1d`
  (film grain off, no edit list, every frame kept) to raw planar 4:2:0 in the stream's own pixel
  format (`yuv420p`, or `yuv420p10le` for the five 10-bit copies), one `<copy>.yuv` each in
  `/dav1d` (`VIDGATE_DAV1D`). The test walks the video samples of each copy, decodes each with
  av1-rs (film grain and metadata off) and compares the Y, U and V samples of every frame (10-bit
  samples as little-endian bytes) with the next bytes of that file: every byte and the total
  length must match.
- `quicktime_aac_copies`: `tracks::check` of the copies of `aac_v1.mov` and `aac_late.mov`
  (`aac_v1.av1.mp4` and `aac_late.av1.mp4`, cap 360), whose AAC `mp4a` entry is of QuickTime
  sound description version 1 or 2: every check runs and passes with no unequal box (the copy's
  `stsd` is the rewrite of the source entry, `docs/tracks.md`, source check 10), and the codecs
  audio of the `check_av1` record is `["mp4a.40.2"]`.
- `colour_refusals`: `check_av1` of `pq_mdcv_differ.mov` and `pq_boxes_differ.mov`, each against
  the `pq_boxes` copy (these sources have no copy of their own), is
  `Err(Unsupported(Colour))`: their MDCV or CLL SEI differs from their `mdcv` or `clli` box.
- `dolby_vision_sources`: `dv84.mp4` and `dv84_60.mp4` have one `hvc1` entry with one `dvvC`
  that passes the sample-entry walk, and `check_av1` of each against the `hdr` copy (they have
  no copy of their own) is an `Ok` record that fails, with `tracks.dolby` run and failing
  bit 0: the copy has no `dvvC` (`docs/tracks.md`, `dolby`). `dv81.mp4` (an 8.1
  configuration), `dv84_hev1.mp4`, `dv84_nal63.mp4` (a NAL unit of type 63 in the last sample)
  and `dv84_8bit.mp4` (an 8-bit base layer) are each `Err(Unsupported(DolbyVision))`. The error
  does not say which rule refused; that the positives carry the same RPUs shows the RPU rules
  alone do not refuse the negatives, and the configuration and per-sample rules have unit tests
  in `src/dovi_carry.rs`.
- `dolby_vision_copies`: the three copies of the Dolby Vision 8.4 sources, `dv84.av1.mp4` and
  `dv84_60.av1.mp4` (cap 360, 48 and 24 frames) and `dv84_360.av1.mp4` (`dv84_720.mp4` at a cap
  of 360, 640x360, 48 frames), made by vidcopy-rs at the pinned commit (AV1 Dolby Vision 10.4: a
  `dvvC` and one T.35 RPU OBU per unit). Each passes the census and the sample-entry walk (one
  `av01` entry with one `dvvC`), and `check_av1` against its source gives a record whose every
  check runs and passes, `tracks.dolby` and `av1.metadata` included, with `decode`
  `[frames, -1]` and the codecs Dolby Vision string `dav1.10.01`; `pass()` is true for all
  three. The control is the `hdr` copy against `hdr.mov`, a 10-bit HLG pair with no Dolby Vision
  on either side: every check passes and its codecs string has no Dolby Vision part. The copies
  stage cannot make a copy of a source with the Dolby Vision stripped (the pipeline tests of
  vidcopy-rs copy only their own fixtures), so the stripped-source control is this pair.
  `copies_match_dav1d` does not read these copies yet (the `dav1d` stage decodes them as well).
  Real phone Dolby Vision clips are not used here: they carry location metadata, and public CI
  would have to fetch them by URL, strip it before use and carry the CC-BY attribution of one.

H.264 (`avc1`) sources have tests of their own. `h264_copies_pass`: the record of the
`h264_full`, `h264_slices` and `h264_rot` copies passes (cap 360), with no picture hash
checked. `h264_altered_copy_fails`: the `h264_slices` copy with the second half of its first
sample inverted does not pass. `h264_refusals`: High 10 (`ChromaOrDepth`), interlace (`Codec`,
MBAFF in `h264_i.mov` and `frame_mbs_only_flag` 0 with frame pictures only in `h264_fi.mov`),
a second picture without its second slice and a `frame_num` gap (`Malformed`), a start that is
not an IDR picture (`Codec`), and `av1::check` of `h264_sar.mov` with a `pasp` of 1:1
(`SampleEntryBox`). The damaged sources are made in the test by turning slice NAL units into
filler data, so no size or offset moves; each gives a record before it is damaged.

## Reference path (`src/reference.rs`, `src/md5.rs`, job `fixtures`)

The `fixture-tests` stage also runs the `fixture_` unit tests, which need the `fixtures` feature:

- `reference::source` over `dv84`, `dv84_60`, `m4`, `m4a`, `hdr` (cap 360), `tapt` (cap 180) and
  `m4` with both opt-ins on two threads: every picture matches its x265 MD5 hash SEI (`[N, -1]`),
  and the kept frames are as many as `timing::check` keeps, in order, at the copy's size and the
  source depth. For the two Dolby Vision 8.4 sources every sample's RPU passes the source rules
  and is held until its picture comes out.
- The same over the two movies of the `hash-fixtures` stage (`VIDGATE_HASH`), both coded with a
  conformance window (asserted): 204x64 with x265's CRC at 8 bits, and 204x116 with its checksum
  at 10 bits, at 60 frames per second, scaled to a short side of 58. The CRC movie is one row of
  CTUs, because x265 3.5 starts the chroma CRC again at every CTU row: its `hash=2` is wrong for
  a taller picture, and the check fails such a source.
- The cancel flag set while kept frame 4 is given stops the walk after five frames, and a
  `max_alloc` of 1 MiB is `LimitExceeded` before any frame.
- The twelve H.265 conformance streams of `tests/conformance.txt` (`VIDGATE_CONFORMANCE`, fetched
  with size and SHA-256 checked): every picture carries a decoded picture hash SEI, and the
  crate's hash of every uncropped picture matches it. They include 10-bit streams, unequal luma
  and chroma depths, and pictures of 1920x1080 and 8440x1056. Each also decodes inside the
  memory formula of `docs/reference.md` for its own SPS, and the log shows its `D` and `R`.
- MD5 of 55, 56, 63, 64, 119 and 120 bytes against GNU coreutils `md5sum`, run by the same stage.
- `fixture_changed_hash_fails`: one changed byte in the MD5 of the first picture's hash SEI of
  `m4a.mov` fails `source_hash` at `[120, 0]`; the unchanged file is `[120, -1]`.
- `fixture_copy_samples_changed`: `check_with` over `m4a_full` and its copy with the copy's
  samples changed. The unchanged copy passes. With sample 10 dropped, the later samples shift
  onto the wrong frames (every av1-rs sample is a shown frame: one key frame, then inter
  frames); the frame after the gap reads the CDFs and references of the wrong frame and its
  tiles fail the exit check of spec 8.2.4: `decode` fails at `[10, 10]` and `ssimulacra2` and
  `temporal` do not run. With the last sample dropped, `decode` fails at `[kept - 1, kept - 1]`;
  with the first sample repeated at the end, at `[kept, kept]`. A swap puts inter frames on the
  wrong references, and the first swapped frame fails the tile exit check: samples 20 and 40
  fail at a kept frame of 20 or more, 56 and 57 at `[56, 56]`, the last two at `[58, 58]`, and
  the scores do not run. With the key frame in place of the last sample, `decode` passes, the
  scores run, and `ssimulacra2` or `temporal` fails. The log prints each result.
- `fixture_copy_bad_tile_exit`: one padding bit set after the last tile of one frame of the copy
  (spec 8.2.4) changes no frame av1-rs decodes by default, where it counts the tile; with
  `tile_exit_check` the frame is `Invalid`, and `decode` fails at that sample, so the scores do
  not run.
- `fixture_reference_limits_and_cancel`: a `max_alloc` of 1 MiB is `LimitExceeded`, and a set
  cancel flag is `Cancelled`.
- `fixture_reference_cost`: `check` over `m4a_full`, `m4_full` and the HLG `hdr` and their
  copies with 1 and 4 threads. Every reference check passes, and the log gives the milliseconds
  per kept frame of the source decode, the rest of the source side (read, SEI scan, scale and
  hash), the copy decode, the conversion of both frames, SSIMULACRA2 and the whole path
  (`docs/reference.md`, Cost).

## Colour conversion (`src/colour.rs`, `tests/oracle/colour.sh`, job `fixtures`)

The `colour-fixtures` stage (from `fixture-tools`, the Debian 12.0 snapshot with ffmpeg 5.1.3 and
libzimg 3.0.4) runs `tests/oracle/colour.sh`. It writes one 192x108 frame of each source, in
yuv420p and yuv420p10le: `smptehdbars` and `testsrc2` (saturated colours), a luma ramp from 0 to
the largest code with neutral chroma (black to white, and beyond both in narrow range), and noise
on every plane (R'G'B' far outside [0, 1]). Each case converts all four with zscale to 16-bit
sRGB-encoded RGB:

```
zscale=f=point:cin=center:min=M:tin=T:rin=R:pin=2020:t=T:p=2020,format=gbrp16le,
zscale=agamma=0:npl=1000:tin=T:pin=2020:t=iec61966-2-1:p=2020
```

Why each part is there, from the zimg 3.0.4 and ffmpeg 5.1 sources (the script's header has the
detail): the centre siting makes zimg's point filter the crate's 2x2 replication; zimg's 709
curve is the BT.1886 EOTF; `agamma=0` turns off the tables and the per-channel HLG gamma of
ffmpeg's default, so HLG takes the OOTF with the luminance of primaries 9; equal input and output
primaries add no gamut step; and zimg clips only when it writes integers, so the first step's
16-bit R'G'B' is the clip to [0, 1] that the HLG OOTF needs before it mixes the channels.

The cases, matrix, transfer, range and depth, cover every matrix (1, 2, 5, 6, 9), every transfer
(1, 2, 6, 13, 14, 15, 16, 18), both ranges and both depths without their product: 13 cases, 52
frames. Code 2 is passed as 709 for both matrix and transfer.

`fixture_colour_against_zscale` (`VIDGATE_COLOUR`) converts each frame with the crate and
requires at least **50 dB** PSNR per channel against zscale, with a peak of 65535. It prints the
PSNR of R, G and B and the largest difference in codes of every case.

`fixture_fifth_roots_of_every_f32` (no files; with the fixture tests for its time, in release)
takes HLG's `Ys^0.2`, as the conversion computes it in vector code, for every `f32` from 0 to 2,
and requires the bits of the fdlibm `pow` port. `fifth_roots_of_sampled_f32` does every 4099th
one in the unit tests, on arm64 too.

## Oracle (`tests/oracle/run.sh`, job `oracle`)

The `oracle` stage of the Dockerfile runs on the Debian 12.0 image with apt on the 2023-06-12
snapshot (`ffmpeg` 7:5.1.3-1). It holds three things:

- the libjxl v0.11.2 `ssimulacra2` tool, built from the tag (commit checked) with the flags of
  the `ssimulacra2` stage, for plain x86-64;
- `examples/score.rs` in release, which reads two P6 PPM files and prints `%.8f` like the tool;
- the script.

The script makes every image with ffmpeg and downloads nothing. The 16-bit pairs below come from
the zscale graph of Colour conversion.

**References.** One frame of each lavfi source, written as 8-bit P6 PPM:

- Sources: `testsrc2`, `smptehdbars`, `mandelbrot`, `gradients`, `cellauto`, `life`, and noise
  (`geq` with `random()`).
- Sizes: 8x8 (the smallest the tool accepts), 33x17, 641x359 and 640x360 for every source;
  1280x720 and 1920x1080 for `testsrc2`, `mandelbrot` and noise.

**Distortions of each reference:**

- the identical file;
- JPEG at `-q:v` 2, 8 and 24, decoded back;
- Gaussian blur, sigma 1.5;
- scale to half and back, bicubic;
- a yuv420p round trip;
- a 1-pixel shift right (black first column).

**16-bit pairs.** One frame of `testsrc2`, `gradients` and noise at 32x18 and 640x360 in 10-bit
narrow-range Y'CbCr, read as HLG (matrix 9, transfer 18), PQ (9, 16) and SDR (1, 1). The
distortions are made in Y'CbCr (identical, Gaussian blur sigma 1.5, bicubic half and back, an
8-bit round trip, a 2-pixel shift right), and the reference and each distortion go through the
zscale graph to 16-bit P6 PPM (maxval 65535). That is 90 pairs.

That gives 362 pairs. Both scorers read the same files, with the same tolerance.

**Output.** The script prints a table (pair, libjxl, vidgate, |difference|), then the summary
line:

```
ssimulacra2 port: pairs=N max_abs_diff=X mean_abs_diff=Y
```

A second line counts the exact pairs and the failed ones.

**Failure.** The job fails if any pair fails to score with either tool, or if `max_abs_diff` is
above **0.001**. Why 0.001 and not 0.05 is explained under Tolerance in `docs/ssimulacra2.md`.
The stage itself does not fail on a difference. The report (`oracle.txt`, `status`) is the build
output, so a cache hit still prints it, and the workflow step fails on `status`.

## Fuzzing (`tests/fuzz`, `fuzz.yml`)

A cargo-fuzz crate, the only place that depends on `libfuzzer-sys`. Each target checks that the
call returns: no panic, no hang (`-timeout=60`), no allocation above `-malloc_limit_mb=512`.

| Target | Calls |
|---|---|
| `source` | `census::census`, `entry::source`, `entry::check`, `sha256::hash` |
| `pair` | `tracks::check`, `timing::check`, `av1::check` on a source and a copy |
| `record` | `check_av1` and `Record::to_json` |
| `ssimulacra2` | `Ssimulacra2::new` and `score` |
| `rules` | `rate::plan`, `timing::end`, `scale`, `level`, `dolby::t35` |

`.github/workflows/fuzz.yml` runs 120 s per target from a `/ci` comment (300 s for `record`) and 600
s weekly (and on dispatch, `max_total_time`). A `build` job makes the targets and the seeds once, in
the `fuzz` stage of `.github/ci/Dockerfile`, and each target's job runs its binary natively, as one
libFuzzer process; the grown corpus is kept in the Actions cache, minimised after a passing run on
`main`, and crashing inputs are uploaded as artifacts. The job summary gives the time the corpus
took to run once, with a warning from half of the run's time. A failed scheduled run opens an issue.
Fuzzing runs in CI only.
