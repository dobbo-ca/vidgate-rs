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
buffers would pass `max_alloc`, or the allocator refused), `Cancelled` (the flag is checked before
each scale and each plane).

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
| `to_linear`, `INV_255` | `lib/jxl/enc_external_image.cc` `ConvertFromExternalNoSizeCheck`, `lib/jxl/base/float.h` `LoadFloatRow` |
| `srgb_to_linear` | `lib/jxl/cms/transfer_functions-inl.h` `TF_SRGB::DisplayFromEncoded`, `lib/jxl/base/rational_polynomial-inl.h` `EvalRationalPolynomial` (reached through `lib/jxl/cms/jxl_cms.cc` `BeforeTransform`, `ExtraTF::kSRGB`) |
| `M00`..`M22`, `BIAS` | `lib/jxl/cms/opsin_params.h` |
| `xyb_pixel`, `to_xyb` | `lib/jxl/enc_xyb.cc` `OpsinAbsorbance`, `LinearRGBToXYB`, `StoreXYB`, `ComputePremulAbsorb`; `tools/ssimulacra2.cc` `MakePositiveXYB` |
| `cube_root_and_add` | `lib/jxl/base/fast_math-inl.h` `CubeRootAndAdd` |
| `downsample` | `tools/ssimulacra2.cc` `Downsample` |
| `recursive_gaussian`, `inv3x3` | `tools/gauss_blur.cc` `CreateRecursiveGaussian`; `lib/jxl/base/matrix_ops.h` `Inv3x3Matrix`, `Mul3x3Vector` |
| `blur_row`, `step1`, `step4` | `tools/gauss_blur.cc` `FastGaussian1D` |
| `blur_cols`, `vstep` | `tools/gauss_blur.cc` `FastGaussianVertical`, `VerticalStrip`, `VerticalBlock` |
| `blur_plane` | `tools/gauss_blur.cc` `FastGaussian` |
| `plane_norms` | `tools/ssimulacra2.cc` `SSIMMap`, `EdgeDiffMap` |
| `final_score`, `WEIGHTS` | `tools/ssimulacra2.cc` `Msssim::Score` |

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
  runs an FMA kernel when the CPU has FMA, picked once at run time: the same code, inlined into
  a `#[target_feature(enable = "fma")]` function, where each `mul_add` is one instruction with
  the same result. `VIDGATE_SIMD=scalar` forces the plain code (`docs/safety.md`). On aarch64,
  FMA is baseline.
- `-cbrt(bias)` is the f64 cube root rounded to f32. GCC folds libjxl's
  `-cbrtf(kOpsinAbsorbanceBias)` at compile time, correctly rounded.
- The blur coefficients and the final `pow` come from the platform libm, which is glibc in CI
  for both scorers.
- `std::max(d, 0.0)` is ported as `if d < 0.0 { d = 0.0 }`, which keeps a NaN. `f64::max` would
  not keep it.
- Per-plane processing gives the same bits as libjxl's three-plane images, because the planes
  never mix after XYB. The vertical pass runs row by row with per-column state. Its columns are
  independent, so the result matches libjxl's column strips.

## Memory

`Ssimulacra2::new` allocates everything once, checking `Limits::max_alloc` first. Each `score`
reuses the buffers, and each scale downsamples in place.

| Buffer | Floats |
|---|---|
| Linear RGB of both images | `6·W·H` |
| XYB of both images | `6·W·H` |
| Blurred `x1²`, `x2²`, `x1·x2`, `x1`, `x2` (one plane at a time) | `5·W·H` |
| Blur temp | `W·H` |
| Vertical blur state | `6·W` |

The total is **`72·W·H + 24·W` bytes**, plus a 1 KiB table inside the struct:

| Size | Bytes |
|---|---|
| 640x360 | 16,604,160 (15.8 MiB) |
| 1280x720 | 66,385,920 (63.3 MiB) |
| 1920x1080 | 149,345,280 (142.4 MiB) |

1920x1080 fits 160 MiB, and a unit test asserts it; the gate gives the scorer 200 MiB. libjxl's own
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
