# SSIMULACRA2

`src/ssimulacra2.rs` ports SSIMULACRA2 as the `ssimulacra2` tool of libjxl v0.11.2 computes it
(commit 332feb17d173). The aim is the tool's exact score: every step keeps libjxl's float type
(f32 or f64) and its operation order, and fused multiply-adds stand exactly where libjxl's
x86-64 build fuses.

## API

```rust,ignore
let mut s = Ssimulacra2::new(width, height, &Limits::new(max_alloc))?;   // buffers, once
let score = s.score(Image::Rgb8(reference), Image::Rgb8(distorted), &cancel)?;
```

`Image` holds interleaved RGB, row-major, `3 * width * height` samples, sRGB-encoded: `Rgb8`
(`0..=255`) or `Rgb16` (`0..=65535`). This is what the tool reads from a PPM or a PNG without
colour chunks. Alpha is not supported. (The tool blends alpha against grey levels 0.1 and 0.9 in
the encoded values and keeps the lower score; a caller could do the same with two calls.) The
score is 100 for identical images and falls as the distortion grows. It has no lower bound. It is
not symmetric: `reference` is the tool's first argument.

Errors: `TooSmall` (a side below 8), `SizeMismatch` (a wrong sample count), `LimitExceeded` (the
buffers and thread stacks would pass `max_alloc`, the allocator refused, or the OS refused a
thread), `Cancelled` (the flag is checked before each scale, before each plane and every 64 rows
of a plane), `Internal` (a defect in the crate that no input is known to reach: a check fails
instead of going on with a wrong value).

## The algorithm as ported

1. **Samples to float.** `v as f32 * (1.0f32 / 255.0)`, or `/ 65535.0` for 16 bits
   (`ConvertFromExternalNoSizeCheck`).
2. **sRGB to linear.** `TF_SRGB::DisplayFromEncoded` evaluates a 4/4 rational polynomial with
   Horner steps (each one fused), then a true division. At `x <= 0.04045` it uses
   `x * (1/12.92)` instead. For 8-bit input the values come from a 256-entry table built with
   the same function, which gives the same bits.
3. **Linear RGB to XYB** (`LinearRGBToXYB`):
   - The opsin matrix rows are `[0.30, 0.622, 0.078]`, `[0.23, 0.692, 0.078]` and
     `[0.2434…, 0.2048…, 1 - both]`. The last entry of each row is computed in f32.
   - Each row is evaluated as fused `m0*r + (m1*g + (m2*b + bias))`, with bias
     `0.0037930732552754493`.
   - Negative values are clamped to 0, then `CubeRootAndAdd(v, -cbrt(bias))` is applied: a bit
     trick estimate, three Newton steps and a final one, all fused as in Highway.
   - Then `X = 0.5*(m0 - m1)`, `Y = 0.5*(m0 + m1)`, `B = m2`.
4. **MakePositiveXYB.** `B' = (B - Y) + 0.55`, `X' = X*14 + 0.42` (two roundings) and
   `Y' = Y + 0.01`.
5. **Six scales.** A scale runs only if the previous scale is at least 8x8. As a result an 8x8
   image gets two scales, the second one 4x4. Each later scale downsamples the linear RGB 2x2:
   `((((0 + a00) + a01) + a10) + a11) * 0.25`, with sizes rounded up and the last row and column
   repeated. XYB is then recomputed (step 3).
6. **Recursive Gaussian blur** (`tools/gauss_blur.cc`, sigma 1.5, radius 5, zero padding). The
   coefficients are computed in f64 with libm `tan`/`sin`/`cos`/`exp` and a 3x3 inverse, then
   cast to f32. `d1` of the third filter is `-2cos(pi/2) = -1.22e-16`, not zero.
   - **Horizontal pass.** Positions n in `-4..8` use the scalar recursion. After that come
     4-wide blocks while `n < W - 7`, then a scalar tail. In a block, lane j is
     `in0*mul_in[j]`, plus fused `ShiftLeftLanes<i>(mul_in)[j]*in_i`, then fused `prev2` and
     `prev` terms. This rounds differently from the scalar recursion, so it is ported as is.
   - **Vertical pass.** Per column, `fma(n2, sum, fma(-d1, y1, -y2))`.
   - Both passes use the input pair `in[n-6] + in[n+4]`. Their output is `o1 + (o3 + o5)`.
7. **SSIM map** (`SSIMMap`, per plane, row-major sums in f64):
   - `num_m = (1.0f64 - (mu1-mu2)²) as f32`
   - `num_s = 2(s12 - mu1·mu2) + C2`
   - `den_s = (s11 - mu1²) + (s22 - mu2²) + C2`, with `C2 = 0.0009f32` and no C1
   - `d = 1 - (num_m*num_s/den_s)` in f32 then f64, clamped below at 0 (a NaN passes, as with
     `std::max`)
   - The norms are the mean of d and the 4th root of the mean of d⁴.
8. **Edge maps** (`EdgeDiffMap`). `d = (1 + |x2 - mu2|) / (1 + |x1 - mu1|) - 1` in f64.
   Artifact is `max(d, 0)` and detail lost is `max(-d, 0)`, each with both norms.
9. **Score** (`Msssim::Score`):
   - Sum `weight[i] * |norm|` over channel, scale, norm (1, 4) and map (ssim, artifact,
     detail lost). There are 108 weights, and `i` advances only over the computed scales, so
     below six scales the weights shift as in libjxl.
   - Multiply by `0.9562382616834844`.
   - Apply the cubic `2.3268 s - 0.020885 s² + 6.2485e-5 s³` in libjxl's order.
   - Return `100 - 10 s^0.6276336467831387` if `s > 0`, else 100.

**Identical images score exactly 100.0**, as in libjxl:
- mu1 equals mu2, and s11, s22 and s12 are the same floats.
- `2a + C2` and `(a + a) + C2` round alike.
- So every SSIM term is `1 - 1 = 0`, every edge term is `x/x - 1 = 0`, and the sum is 0, which
  returns 100.

A unit test asserts this.

## File and function map (libjxl v0.11.2)

| vidgate (`src/ssimulacra2.rs`) | libjxl |
|---|---|
| `Ssimulacra2::score` | `tools/ssimulacra2.cc` `ComputeSSIMULACRA2`; `tools/ssimulacra2_main.cc` `main` (size checks) |
| `to_linear`, `linear16`, `INV_255` | `lib/jxl/enc_external_image.cc` `ConvertFromExternalNoSizeCheck`, `lib/jxl/base/float.h` `LoadFloatRow` |
| `srgb_to_linear` | `lib/jxl/cms/transfer_functions-inl.h` `TF_SRGB::DisplayFromEncoded`, `lib/jxl/base/rational_polynomial-inl.h` `EvalRationalPolynomial` (reached through `lib/jxl/cms/jxl_cms.cc` `BeforeTransform`, `ExtraTF::kSRGB`) |
| `M00`..`M22`, `BIAS` | `lib/jxl/cms/opsin_params.h` |
| `xyb_pixel`, `xyb_px`, `to_xyb` | `lib/jxl/enc_xyb.cc` `OpsinAbsorbance`, `LinearRGBToXYB`, `StoreXYB`, `ComputePremulAbsorb`; `tools/ssimulacra2.cc` `MakePositiveXYB` |
| `cube_root_and_add` | `lib/jxl/base/fast_math-inl.h` `CubeRootAndAdd` |
| `downsample` | `tools/ssimulacra2.cc` `Downsample` |
| `recursive_gaussian`, `inv3x3` | `tools/gauss_blur.cc` `CreateRecursiveGaussian`; `lib/jxl/base/matrix_ops.h` `Inv3x3Matrix`, `Mul3x3Vector` |
| `blur_row`, `step1`, `step4` | `tools/gauss_blur.cc` `FastGaussian1D` |
| `col_step`, `vstep` (`blur_cols` in the tests) | `tools/gauss_blur.cc` `FastGaussianVertical`, `VerticalStrip`, `VerticalBlock` |
| `plane_task` (`blur_plane` in the tests) | `tools/gauss_blur.cc` `FastGaussian` |
| `norms_row`, `terms`, `finish` (`plane_norms` in the tests) | `tools/ssimulacra2.cc` `SSIMMap`, `EdgeDiffMap` |
| `final_score`, `WEIGHTS` | `tools/ssimulacra2.cc` `Msssim::Score` |
| `simd::kernels::vcols`, `blur_blocks` | `tools/gauss_blur.cc` `VerticalBlock`; the unrolled loop of `FastGaussian1D`, as Highway runs them |
| `simd::kernels::norms` | `tools/ssimulacra2.cc` `SSIMMap`, `EdgeDiffMap` |
| `simd::kernels::xyb`, `linear16` | `lib/jxl/enc_xyb.cc` `LinearRGBToXYB`, `MakePositiveXYB`; `lib/jxl/cms/transfer_functions-inl.h` `TF_SRGB::DisplayFromEncoded` |
| `simd::kernels::down_row` | `tools/ssimulacra2.cc` `Downsample` |

## Float choices

- **f32** wherever libjxl uses `float`: samples, linear RGB, XYB, the blur, and the per-pixel
  SSIM and edge terms up to their promotion.
- **f64** for the blur coefficients before their cast, the per-plane sums, the norms and the
  score.
- `mul_add` stands where libjxl calls a Highway `MulAdd`, `NegMulAdd` or `NegMulSub`. On x86-64,
  Highway's AVX2 code is chosen at run time and fuses these. Everything else uses plain
  operations, because libjxl's scalar C++ is built for baseline x86-64, where GCC cannot contract
  to FMA. Rust never contracts on its own, and `mul_add` is always one rounding, so the score
  does not depend on the target features. Speed does: on baseline x86-64 each `mul_add` is a
  call to `fmaf` (about 124 million calls in one 640x360 score of 16-bit images). So `score`
  picks the kernels once at run time (`Simd::get`, below). On x86_64 each task of a score (each
  band, plane task and downsample task) is a small struct whose `Job::go` is `#[inline(always)]`,
  and runs through `simd::run`, which calls it inside a `#[target_feature(enable =
  "avx2,fma")]` trampoline. `go` and the helpers it calls are all `#[inline(always)]`, so the
  scalar code that is left (the tails of rows, the lookup table) compiles there with FMA, and
  each `mul_add` is one instruction with the same result. A closure would not do: its body is a
  function of its own, compiled without FMA. A thread does not inherit target features, so every
  task goes through the trampoline on its own thread. A CPU with FMA but no AVX2 (for example AMD
  Piledriver) gets the plain code: the same scores, only slower. `VIDGATE_SIMD=scalar` forces
  the plain code (`docs/safety.md`). On aarch64, FMA and NEON are baseline.
- `-cbrt(bias)` is the f64 cube root rounded to f32. GCC folds libjxl's
  `-cbrtf(kOpsinAbsorbanceBias)` at compile time, correctly rounded.
- The blur coefficients and the final `pow` come from the platform libm, which is glibc in CI
  for both scorers.
- `std::max(d, 0.0)` is ported as `if d < 0.0 { d = 0.0 }`, which keeps a NaN. `f64::max` would
  not keep it.
- The SIMD kernels are exact. The hot loops (the vertical blur pass, the blocks of the
  horizontal one, XYB, the 16-bit transfer function, the per-pixel norm terms and the
  downsample rows) have kernels in `src/ssimulacra2/simd.rs`, written once against one small
  vector type per architecture (8 f32 lanes with AVX2, 4 with NEON). Each lane runs the same
  IEEE operation, in the same order, as the scalar code on its own pixel or column:
  - A fused operation is used only for `mul_add` (`_mm256_fmadd_ps` or `_mm_fmadd_ps`,
    `vfmaq_f32` or `vfmaq_laneq_f32`), which has one rounding. A separate multiply and add stay
    `mul` and `add`: rustc emits no fast-math or contraction flags, so LLVM never fuses them.
  - Clamps and selects are an ordered compare plus a bitwise select, never `min` or `max`, so a
    NaN and -0.0 behave as in `if d < 0.0 { d = 0.0 }` and `if x > t { a } else { b }`.
  - A divide is a true IEEE vector divide, never a reciprocal estimate. `f32` to `f64` and back
    are the exact and the round-to-nearest-even conversions of `as`. Negation and `abs` flip or
    clear the sign bit, as the scalar ones do.
  - A reduction is never reordered. The norm kernel computes the six terms of a block in
    vectors, stores them to the stack and adds them to each f64 sum one pixel after the other,
    in row-major pixel order; no lanes of one sum are added together.
  - The blur block works across the four outputs of one filter (lane j is `step4`'s lane j),
    with the `in_i * coef[j]` terms as products by one lane of the input vector.
  - Subnormals behave as in the scalar code: Linux leaves FTZ and DAZ off, and AArch64
    Advanced SIMD obeys FPCR, which leaves flush-to-zero off.

  Each kernel does the whole blocks of a row and returns how many pixels it did; the scalar
  code, which stays, does the rest. A kernel entry is safe to call only with a `Simd` token,
  which `Simd::get` hands out once the CPU has AVX2 and FMA (x86_64; NEON is baseline on
  aarch64) and `VIDGATE_SIMD=scalar` is not set. That variable forces the scalar code on both
  architectures.
- Per-plane processing gives the same bits as libjxl's three-plane images, because the planes
  never mix after XYB. The vertical pass runs row by row with per-column state. Its columns are
  independent, so the result matches libjxl's column strips.

## Streaming and threads

Each XYB plane (X, Y, B) is one sequential task, `plane_task`, which streams the five maps
(`x1²`, `x2²`, `x1·x2`, `x1`, `x2`) through the blur by rows instead of holding whole blurred
planes:

- Step `s` (from 0 to `H + 3`) computes the products of row `s` and its horizontal pass, as
  before, into a ring of 11 rows per map (row `y` in slot `y % 11`).
- It then runs one vertical step over all columns of each map, with the per-column state of
  `blur_cols`: output row `n = s - 4` reads rows `n - 6` and `n + 4` of the ring. A row above the
  image adds nothing (the sum is the row below itself, not `0.0 +` it, which would turn -0.0 into
  0.0); a row below the image adds 0.0. Slot `(s - 10) % 11` is never the slot `s % 11` just
  written.
  The state of a map is six runs of `W` floats (`y1`, `y2` of each of the three filters), one
  value across the columns per run, so a vertical step reads and writes whole runs.
- Row `n` of the five blurred maps then goes to the six f64 sums, pixel by pixel, as
  `plane_norms` adds them; the norms end as before. `norms_row` adds the terms of each pixel
  to each sum in pixel order; with the SIMD kernel (`simd::kernels::norms`) it computes the
  terms of a block of pixels in vectors first, then adds them to each sum one pixel after the
  other.

So every value gets the same float operations in the same order, and each sum adds the pixels
of its plane in the same order. The old whole-plane functions (`blur_row_old`, `blur_cols`,
`blur_plane`, `plane_norms`) stay in the tests as the oracle of `plane_task_matches_old`.

A score uses `t = min(max(max_threads, 1), 8)` threads, the calling thread included, with
`std::thread::scope`. Per scale:

1. The downsample of the six linear planes for this scale, whole planes per task (an in-place
   downsample cannot be split by rows), on up to `t` threads.
2. `to_linear` (first scale only) and `to_xyb` in `t` bands of pixels.
3. The three plane tasks on `k = min(t, 3)` threads; with fewer than three, one thread runs two
   or three planes in turn.

A stage that reads fewer than 4096 pixels runs on the calling thread (the downsample into a
scale counts the pixels of the scale it reads). Any split gives the same bits: the pixel
stages are per pixel, and each plane's sums stay in one task. More than 8 threads would add
only stacks.

## Memory

`Ssimulacra2::new` allocates everything once, checking `Limits::max_alloc` first. Each `score`
reuses the buffers and downsamples each scale in place. On the heap it allocates only what
threads need: each thread's records and, for a phase of more than one job, the scope that
joins them, both inside the 16 KiB per thread below. The first score in a process also reads
`VIDGATE_SIMD` once.

| Buffer | Bytes |
|---|---|
| Linear RGB of both images | `24·W·H` |
| XYB of both images | `24·W·H` |
| Per plane task (`k` of them): the ring (5 maps x 11 rows), the vertical state (5 maps x 6 floats per column), the output row of each map and a product row | `364·W` |
| Per thread past the first: a stack of 256 KiB, and 16 KiB for its records, guard page and thread-local storage | `278 528·(t - 1)` |

The total is **`48·W·H + 364·W·k + 278 528·(t - 1)` bytes**, with `t` and `k` as above, plus
a 1 KiB table inside the struct. A plane task needs a few KiB of stack: its rows are on the heap.
The 16 KiB per thread is an allowance for pages of 4 or 16 KiB; a system with 64 KiB pages
uses more for each guard page. With one job in a phase (one thread, or a stage that reads fewer
than 4096 pixels) the phase starts no thread and opens no scope.

| Size | 1 thread | 8 threads or more |
|---|---|---|
| 640x360 | 11,292,160 (10.8 MiB) | 13,707,776 (13.1 MiB) |
| 1280x720 | 44,702,720 (42.6 MiB) | 47,584,256 (45.4 MiB) |
| 1920x1080 | 100,231,680 (95.6 MiB) | 103,579,136 (98.8 MiB) |
| 2696x1080 | 140,741,984 (134.2 MiB) | 144,654,368 (138.0 MiB) |

1920x1080 fits 100 MiB with any thread count, and a unit test asserts it; the gate gives the
scorer 138 MiB, the least whole MiB that holds 2696x1080 (`docs/reference.md`). libjxl's own
peak is about 124 bytes per pixel.

## Tolerance

The oracle (`docs/testing.md`) fails if any pair differs from the libjxl tool by more than
**0.001**. That is tighter than the 0.05 first proposed, for three reasons:

- The port follows libjxl op for op, so the expected difference is 0.
- The only sources of difference left are ULP-level: the libm values, and the compile-time
  `cbrtf`. These move a score by well under 1e-5.
- At 0.001 the bound still has two orders of headroom, and it catches any real porting slip
  (a wrong constant, weight, scale count or norm) long before 0.05 would.

Once CI shows the observed maximum, the bound can be lowered to it. Pinning the f32 bits of the
blur tables and `-cbrt(bias)` in a test would then remove the dependence on libm.
