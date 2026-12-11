# Testing

CI (`.github/workflows/ci.yml`) has two jobs. Both run on GitHub-hosted `ubuntu-24.04` runners
and are built from `.github/ci/Dockerfile`.

- `test` runs `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings` and
  `cargo test`.
- `oracle` compares the SSIMULACRA2 port with libjxl's tool on synthetic pairs (Oracle, below).

The crate has no dependencies, so every cargo step runs offline. Non-test code forbids `unsafe`
and denies `unwrap`, `expect`, `panic`, `todo` and `unimplemented` (`src/lib.rs`).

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
