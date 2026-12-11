# Testing

CI (`.github/workflows/ci.yml`) has four jobs. `test`, `oracle` and `fixtures` run on
GitHub-hosted `ubuntu-24.04` runners and are built from `.github/ci/Dockerfile`; `arm64` runs on
`ubuntu-24.04-arm` without Docker.

- `test` checks that `Cargo.toml` and `Cargo.lock` do not name vidcopy (the gate is written
  separately from the pipeline), then runs `cargo fmt --check`, `cargo clippy --all-targets
  --all-features -- -D warnings`, `cargo test`, and the unit tests again with
  `VIDGATE_SIMD=scalar` (the scalar SHA-256 kernel).
- `arm64` installs the toolchain of `rust-toolchain.toml` with rustup and runs the unit tests
  natively on arm64 (the aarch64 SHA2 kernel), then again with `VIDGATE_SIMD=scalar`.
- `oracle` compares the SSIMULACRA2 port with libjxl's tool on synthetic pairs (Oracle, below).
- `fixtures` makes the fixtures and the AV1 copies of them, and runs the census and sample-entry
  tests over both and the timing, track and AV1 checks and the record over each copy (Fixtures
  and Copies, below), and the source side of the reference path (Reference source side, below).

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
  byte under the buffer size and on size overflow, and `Cancelled`. The test also checks the
  memory formula `72·W·H + 24·W` and that 1080p fits 160 MiB.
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
`docs/timing.md` and `docs/tracks.md`. The AV1 bitstream checks have them in `src/av1.rs`, with
copies of av1-rs encodes and hand-written AV1 headers, the AV1 Annex A vectors, and the SEI
and metadata vectors (with `src/sei.rs`: MDCV, CLL, the type table, dropped frames and
presentation order), listed with every check bit in `docs/av1.md`. The record has them in
`src/record.rs` (`copy_readable`, the `ftyp` rule, the codecs strings, the pass rule and the
JSON form), listed in `docs/record.md`. The reference path's source side has them in
`src/reference.rs` (the split, ranks and pairing, crop offsets, the crop and scale and the
uncropped hash of a synthetic picture, the buffers charged before the first push), `src/hash.rs`
and `src/md5.rs`.

`src/sha256.rs` has the NIST CAVP and FIPS 180-2 vectors, every split of a message, `hash` over a
reader (cancel and a failed read), and the kernel parity and dispatch tests listed in
`docs/safety.md`.

## Fixtures (`tests/census.rs`, `tests/entry.rs`, job `fixtures`)

There is one fixture recipe, vidcopy-rs's `tests/fixtures/make.sh` with its `SHA256SUMS`. The
`fixture-recipe` stage fetches both from raw.githubusercontent.com at the pinned commit
`7ac7c4d5b7961d173ab66855f91bd8b7613e6f1f` (a file fetch, not a Cargo dependency). The `fixtures`
stage runs the script on the `fixture-tools` image (Debian 12.0 with apt on the 2023-06-12
snapshot: `ffmpeg` 7:5.1.3-1, `libx265-199` 3.5-2+b1, the pins of vidcopy-rs's own fixture
stage), and the script checks every file against `SHA256SUMS`, so a different file fails the job.
The fixtures are small synthetic HEVC movies from ffmpeg's `testsrc2`: MOV files of video only,
with PCM audio and with two video tracks, MP4 files with AAC audio and `udta`/`meta`, an HLG file,
a file with a `tapt`, an HLG file with `mdcv` and `clli` boxes, files with BT.601 625-line and
525-line colour codes, PQ files whose HDR metadata is in SEI messages, in boxes, or in both, and
two PQ files whose SEI differs from the boxes (`pq_boxes_differ.mov`, `pq_mdcv_differ.mov`).

The `fixture-tests` stage puts them in `/fixtures` (`VIDGATE_FIXTURES`) and runs the two tests,
which need the `fixtures` feature, so a plain `cargo test` skips them:

- `tests/census.rs`: the census of every fixture passes, every track has samples, and the video
  track of each video-only MOV has the recipe's frame count (120, 30, 3 or 480).
- `tests/entry.rs`: every video sample entry of every fixture is `hvc1` with an `hvcC` and passes
  the sample-entry walk (two entries for the file with two video tracks).

## Copies (`tests/copies.rs`, job `fixtures`)

Every copy that vidgate checks is a fragmented MP4, so the `trun` path of the census needs real
files as well as the byte builders. The `copies` stage clones vidcopy-rs, checks out the pinned
commit `7ac7c4d5b7961d173ab66855f91bd8b7613e6f1f` (the same commit as the fixture recipe) and
runs its pipeline tests in release over the fixtures with `VIDCOPY_OUT=/copies`, so every checked
copy is kept. The stage only makes files: vidgate has no Cargo dependency on vidcopy-rs, and the
`test` job fails if `Cargo.toml` or `Cargo.lock` names it.

The `fixture-tests` stage puts the copies in `/copies` (`VIDGATE_COPIES`) and runs
`tests/copies.rs` over the thirteen copies (`m4`, `m4a`, `hdr`, `m4_full`, `m4a_full`, `tapt`,
`hdr_boxes`, `unspec`, `bt601_625`, `bt601_525`, `pq`, `pq_sei`, `pq_boxes`, each
`<stem>.av1.mp4`; the `tapt` copy is scaled to a short side of 180):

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
  (cap 360, and 180 for `tapt`, without the rate opt-in, quality 85, first try): every check
  runs and passes, `metadata` included (the source SEI as metadata OBUs), and the `level`
  summary is `[0, 1]` (level 2.1) for the six 640x360 copies and `[0, 0]` (level 2.0, the lowest
  level the level table allows for the small `tapt` copy and the six 320x180 colour copies). The
  `colour` summary is the source's code points, all limited range: 1, 1, 1 for the BT.709 copies,
  9, 18, 9 for the HLG copies (`hdr`, `hdr_boxes`), 2, 2, 2 for `unspec`, 5, 6, 5 for
  `bt601_625`, 6, 6, 6 for `bt601_525` and 9, 16, 9 for the three PQ copies;
- `check_av1` of each copy against its source fixture with the same parameters: an `Ok` record
  whose every check runs and passes, `copy_readable` and `ftyp` included, while the reference
  checks do not run, so `pass()` is false. `ftyp` is `iso5` (`[0, 5]`) for the video-only copies
  and `iso6` (`[0, 6]`) for the two `_full` copies, whose AAC `roll` group the copy carries as an
  `sbgp` in each audio `traf`. The `q_idx` minimum and maximum are on the quality ladder of the
  copy's depth (45, 83, 120, 157, 194 at 8 bits; 51, 87, 123, 159, 195 for the 10-bit `hdr`,
  `hdr_boxes`, `pq`, `pq_sei` and `pq_boxes`), `lowered` is at most the frame count, and the
  sizes are the file lengths. The video codecs string is `av01.0.LLM.DD` with the copy's declared
  level (`01`, `00` for `tapt` and the six colour copies) and depth (`08`, `10` for the five
  10-bit copies); the two `_full` copies have one audio string, `mp4a.40.2` (ffmpeg's AAC encoder
  writes AAC-LC), the others none. No metadata item path is kept, since the copy's metadata
  equals the source's, and the copy's item count is 0: the fixtures set no tag (the MOV ones drop
  all metadata, the MP4 ones are written bit-exact).
- `colour_refusals`: `check_av1` of `pq_mdcv_differ.mov` and `pq_boxes_differ.mov`, each against
  the `pq_boxes` copy (these sources have no copy of their own), is
  `Err(Unsupported(Colour))`: their MDCV or CLL SEI differs from their `mdcv` or `clli` box.

## Reference source side (`src/reference.rs`, `src/md5.rs`, job `fixtures`)

The `fixture-tests` stage also runs the `fixture_` unit tests, which need the `fixtures` feature:

- `reference::source` over `m4`, `m4a`, `hdr` (cap 360), `tapt` (cap 180) and `m4` with both
  opt-ins on two threads: every picture matches its x265 MD5 hash SEI (`[N, -1]`), and the kept
  frames are as many as `timing::check` keeps, in order, at the copy's size and the source depth.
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

## Oracle (`tests/oracle/run.sh`, job `oracle`)

The `oracle` stage of the Dockerfile runs on the Debian 12.0 image with apt on the 2023-06-12
snapshot (`ffmpeg` 7:5.1.3-1). It holds three things:

- the libjxl v0.11.2 `ssimulacra2` tool, built from the tag (commit checked) with the flags of
  the `ssimulacra2` stage, for plain x86-64;
- `examples/score.rs` in release, which reads two P6 PPM files and prints `%.8f` like the tool;
- the script.

The script makes every image with ffmpeg and downloads nothing.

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

That gives 272 pairs. Both scorers read the same files.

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
