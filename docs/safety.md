# Safety

The crate root (`src/lib.rs`) denies `unsafe_code`, `unsafe_op_in_unsafe_fn` and
`clippy::undocumented_unsafe_blocks`. `unsafe` is allowed only on the items below, in
`src/sha256.rs` and `src/ssimulacra2/simd.rs`, and each block has a `// SAFETY:` comment. The
kernels themselves (`compress_ni`, `compress_sha2`, `with_fma`, the `simd::kernels` functions
and the methods of the `simd::x86` vector types) are safe `#[target_feature]` functions with no
`unsafe` inside: their arithmetic intrinsics are safe calls there, and they reach memory only
through the helpers or through safe Rust. On aarch64 the `simd::neon` methods, the memory helpers
and the shared kernels are `#[target_feature(enable = "neon")]` functions too (NEON being
baseline does not make calls to them safe), entered through `unsafe` wrappers like the x86 ones.

| File | Function | Why it is sound |
|------|----------|-----------------|
| `src/ssimulacra2/simd.rs` | `run` (x86_64) | Calls the `#[target_feature(enable = "avx2,fma")]` trampoline `with_fma`, safe code with no `unsafe` inside, which runs the task it is given; the task's `Job::go` and the helpers it calls are `#[inline(always)]`, so they compile with AVX2 and FMA there. It runs only when it is given a `Simd` token, which exists only after `Simd::get` has detected `avx2` and `fma` with `is_x86_feature_detected!`; that reports them only when the OS saves the AVX state they imply. Each task of a score goes through it on its own thread, since a thread does not inherit target features, and so does each band of rows of the colour conversion (`src/colour.rs`, safe code). |
| `src/ssimulacra2/simd.rs` | `simd::x86::{blur_blocks, vcols, norms, xyb, linear16, down_row}` | Each calls the same-named safe `#[target_feature(enable = "avx2,fma")]` kernel of `simd::kernels`. The `Simd` token it takes proves `avx2` and `fma` were detected (`Simd::get`). The kernel reaches memory only through the helpers below and safe slices and chunks. |
| `src/ssimulacra2/simd.rs` | `simd::neon::{blur_blocks, vcols, norms, xyb, linear16, down_row}` | Each calls the same-named safe `#[target_feature(enable = "neon")]` kernel of `simd::kernels`. `neon` is aarch64 baseline, which the `Simd` token it takes stands for (`Simd::get` always makes one on aarch64). The kernel reaches memory only through the helpers below and safe slices and chunks. |
| `src/ssimulacra2/simd.rs` | `simd::x86::mem::{load, store}` | `_mm256_loadu_ps` from a `&[f32; 8]` and `_mm256_storeu_ps` to a `&mut [f32; 8]`: the reference proves 32 readable or writable bytes, the access is unaligned, and the function is `#[target_feature(enable = "avx2,fma")]`. |
| `src/ssimulacra2/simd.rs` | `simd::x86::mem::{load4, store4}` | `_mm_loadu_ps` from a `&[f32; 4]` and `_mm_storeu_ps` to a `&mut [f32; 4]`: 16 readable or writable bytes, unaligned; `sse` is x86_64 baseline. |
| `src/ssimulacra2/simd.rs` | `simd::x86::mem::store_f64` | `_mm256_storeu_pd` to a `&mut [f64; 4]`: 32 writable bytes, unaligned, and the function is `#[target_feature(enable = "avx2,fma")]`. |
| `src/ssimulacra2/simd.rs` | `simd::neon::mem::{load, store}` | `vld1q_f32` from a `&[f32; 4]` and `vst1q_f32` to a `&mut [f32; 4]`: 4 readable or writable `f32`; `neon` is aarch64 baseline. |
| `src/ssimulacra2/simd.rs` | `simd::neon::mem::store_f64` | `vst1q_f64` to a `&mut [f64; 2]`: 2 writable `f64`; `neon` is aarch64 baseline. |
| `src/sha256.rs` | `x86::compress` | Calls the `#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]` kernel `compress_ni`. It runs only after `x86::available()` has detected `sha`, `sse4.1` and `ssse3` with `is_x86_feature_detected!` (`sse2` is x86_64 baseline). |
| `src/sha256.rs` | `x86::mem::load_u8` | `_mm_loadu_si128` from a `&[u8; 16]`: the reference proves 16 readable bytes, the load is unaligned, and `sse2` is x86_64 baseline. |
| `src/sha256.rs` | `x86::mem::load_u32` | `_mm_loadu_si128` from a `&[u32; 4]`: 16 readable bytes, unaligned load. |
| `src/sha256.rs` | `x86::mem::store_u32` | `_mm_storeu_si128` to a `&mut [u32; 4]`: 16 writable bytes, unaligned store. |
| `src/sha256.rs` | `aarch64::compress` | Calls the `#[target_feature(enable = "sha2")]` kernel `compress_sha2`. It runs only after `aarch64::available()` has detected `sha2` with `is_aarch64_feature_detected!`. |
| `src/sha256.rs` | `aarch64::mem::load_u8` | `vld1q_u8` from a `&[u8; 16]`: 16 readable bytes; `neon` is aarch64 baseline. |
| `src/sha256.rs` | `aarch64::mem::load_u32` | `vld1q_u32` from a `&[u32; 4]`: 4 readable, aligned `u32`. |
| `src/sha256.rs` | `aarch64::mem::store_u32` | `vst1q_u32` to a `&mut [u32; 4]`: 4 writable, aligned `u32`. |

The kernels get those arrays in safe code: the message block (`&[u8; 64]`) through
`as_chunks::<16>()`, the round constants through `K.as_chunks::<4>()`, and the state by
destructuring the `[u32; 8]` into two `[u32; 4]`. No input value reaches an index or a length
inside a kernel: the block count is the length of a `&[[u8; 64]]` slice.

Outside the crate, the test binary `tests/decode_peak.rs` has one `unsafe impl GlobalAlloc`, a
counting allocator that passes every call to `System` with the same layout and pointer and only
adds or subtracts the size from two atomic counters.

## Tests

- `kernels_match_scalar`: every hardware kernel the CPU has gives the scalar state, bit for bit,
  on padded random messages of 0 to 300 bytes.
- `kernel_picks_hardware`: the dispatch takes the hardware kernel when the CPU has it, and the
  scalar one under `VIDGATE_SIMD=scalar`.
- `simd_kernels_match_scalar` (x86_64 and aarch64): the SSIMULACRA2 SIMD kernels (AVX2 and FMA,
  or NEON) run when the CPU has them, not under `VIDGATE_SIMD=scalar`, and give the plain code's
  score bit for bit on 8-bit and 16-bit pairs, on one thread and on three. `blur_row_matches_old`,
  `col_step_matches_blur_cols`, `norms_row_matches_plane_norms`, `to_xyb_matches_xyb_pixel`,
  `to_linear16_matches`, `downsample_matches_old` and `plane_task_matches_old` check each kernel
  against the scalar code bit for bit, on odd widths and on the edge cases (-0.0, subnormals,
  huge values, infinities and NaN). `scores_are_pinned` and `fixture_ssimulacra2_cost` check the
  score hashes through whichever kernel the dispatch picks.
- `cavp_vectors`, `fips_examples`, `every_split_matches_one_shot` and `hash_of_a_reader` run
  through whichever kernel the dispatch picks.

CI runs the unit tests with the hardware kernel and again with `VIDGATE_SIMD=scalar`, on x86_64
(job `test`) and natively on arm64 (job `arm64`), so both kernels and the scalar fallback are
tested on each architecture (`docs/testing.md`).
