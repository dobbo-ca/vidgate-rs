# Safety

The crate root (`src/lib.rs`) denies `unsafe_code`, `unsafe_op_in_unsafe_fn` and
`clippy::undocumented_unsafe_blocks`. `unsafe` is allowed only on the items below, in
`src/sha256.rs` and `src/ssimulacra2.rs`, and each block has a `// SAFETY:` comment. The kernels
themselves (`compress_ni`, `compress_sha2`, `with_fma`) are safe `#[target_feature]` functions
with no `unsafe` inside: their arithmetic intrinsics are safe calls there, and they reach memory
only through the helpers or through safe Rust.

| File | Function | Why it is sound |
|------|----------|-----------------|
| `src/ssimulacra2.rs` | `x86::run` | Calls the `#[target_feature(enable = "fma")]` trampoline `with_fma`, safe code with no `unsafe` inside, which runs the task it is given; the task's `Job::go` and the helpers it calls are `#[inline(always)]`, so they compile with FMA there. It runs only after `x86::available()`, in the same function, has detected `fma` with `is_x86_feature_detected!`, which reports it only when the OS saves the AVX state that `fma` implies. Each task of a score goes through it on its own thread, since a thread does not inherit target features. |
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

## Tests

- `kernels_match_scalar`: every hardware kernel the CPU has gives the scalar state, bit for bit,
  on padded random messages of 0 to 300 bytes.
- `kernel_picks_hardware`: the dispatch takes the hardware kernel when the CPU has it, and the
  scalar one under `VIDGATE_SIMD=scalar`.
- `fma_kernel_matches_scalar` (x86_64): the SSIMULACRA2 FMA kernel runs when the CPU has FMA,
  not under `VIDGATE_SIMD=scalar`, and gives the plain code's score bit for bit on 8-bit and
  16-bit pairs, on one thread and on three. `scores_are_pinned` and `fixture_ssimulacra2_cost`
  check the score hashes through whichever kernel the dispatch picks.
- `cavp_vectors`, `fips_examples`, `every_split_matches_one_shot` and `hash_of_a_reader` run
  through whichever kernel the dispatch picks.

CI runs the unit tests with the hardware kernel and again with `VIDGATE_SIMD=scalar`, on x86_64
(job `test`) and natively on arm64 (job `arm64`), so both kernels and the scalar fallback are
tested on each architecture (`docs/testing.md`).
