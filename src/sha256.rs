//! SHA-256 (FIPS 180-4) as a streaming digest, ported from Go `crypto/sha256` (go1.27.4) by way
//! of graphify-rs `gostd::sha256` (<https://github.com/dobbo-ca/graphify-rs>): a scalar block
//! function and two hardware kernels, x86_64 SHA-NI (as Go's `sha256block_amd64.s`) and aarch64
//! SHA2 (as Go's `sha256block_arm64.s`), picked once at run time. `VIDGATE_SIMD=scalar` forces the
//! scalar kernel.
//!
//! [`hash`] reads a source to its end through a 16 KiB stack buffer and checks the cancel flag
//! before every read. It allocates nothing, so no `max_alloc` is needed.

use std::io::{ErrorKind, Read};
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

use crate::{Error, Limits, boxes};

const H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// The round constants (FIPS 180-4 section 4.2.2), shared by every kernel.
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// The SHA-256 of every byte of `src`, read to its end.
///
/// Memory: a 16 KiB stack buffer and 112 bytes of state; nothing is allocated, so `limits`
/// bounds nothing here. The cancel flag is checked before every read.
///
/// Errors: [`Error::Cancelled`]; [`Error::Io`] when a read fails (an interrupted read is
/// retried).
pub fn hash<R: Read>(mut src: R, limits: &Limits, cancel: &AtomicBool) -> Result<[u8; 32], Error> {
    let _ = limits;
    let mut d = Digest::new();
    let mut buf = [0u8; 16 << 10];
    loop {
        boxes::check(cancel)?;
        let n = match src.read(&mut buf) {
            Ok(0) => return Ok(d.finish()),
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(e.kind())),
        };
        // A reader that claims more than the buffer breaks the `Read` contract.
        d.update(buf.get(..n).ok_or(Error::Io(ErrorKind::InvalidData))?);
    }
}

/// A running SHA-256 (Go's `digest` layout).
#[derive(Debug, Clone)]
pub(crate) struct Digest {
    h: [u32; 8],
    x: [u8; 64],
    nx: usize,
    len: u64,
}

impl Digest {
    /// The empty digest.
    pub(crate) fn new() -> Self {
        Digest {
            h: H0,
            x: [0; 64],
            nx: 0,
            len: 0,
        }
    }

    /// Hash `p` after the bytes already given.
    pub(crate) fn update(&mut self, mut p: &[u8]) {
        self.len = self.len.wrapping_add(p.len() as u64);
        if self.nx > 0 {
            let n = p.len().min(64 - self.nx);
            let (head, rest) = p.split_at(n);
            self.x[self.nx..self.nx + n].copy_from_slice(head);
            self.nx += n;
            if self.nx == 64 {
                compress(&mut self.h, std::slice::from_ref(&self.x));
                self.nx = 0;
            }
            p = rest;
        }
        let (blocks, rest) = p.as_chunks::<64>();
        compress(&mut self.h, blocks);
        self.x[..rest.len()].copy_from_slice(rest);
        self.nx += rest.len();
    }

    /// The digest of every byte given.
    pub(crate) fn finish(mut self) -> [u8; 32] {
        let len = self.len;
        let mut pad = [0u8; 64];
        pad[0] = 0x80;
        let n = (if len % 64 < 56 { 56 } else { 120 }) - len % 64;
        self.update(&pad[..n as usize]);
        self.update(&(len << 3).to_be_bytes());
        let mut out = [0u8; 32];
        for (o, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.h) {
            *o = w.to_be_bytes();
        }
        out
    }
}

impl Default for Digest {
    fn default() -> Self {
        Self::new()
    }
}

/// A SHA-256 block kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Portable Rust.
    Scalar,
    /// x86_64 SHA extensions (with SSSE3 and SSE4.1).
    ShaNi,
    /// aarch64 SHA2 extension.
    Armv8,
}

/// The kernel [`hash`] uses in this process: the hardware one when the CPU has it, unless
/// `VIDGATE_SIMD=scalar`. Decided on the first call. It allocates nothing, so `limits` bounds
/// nothing here.
pub fn kernel(limits: &Limits) -> Kernel {
    let _ = limits;
    active()
}

fn active() -> Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    *KERNEL.get_or_init(|| {
        if std::env::var("VIDGATE_SIMD").is_ok_and(|v| v == "scalar") {
            return Kernel::Scalar;
        }
        #[cfg(target_arch = "x86_64")]
        if x86::available() {
            return Kernel::ShaNi;
        }
        #[cfg(target_arch = "aarch64")]
        if aarch64::available() {
            return Kernel::Armv8;
        }
        Kernel::Scalar
    })
}

fn compress(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    let done = match active() {
        #[cfg(target_arch = "x86_64")]
        Kernel::ShaNi => x86::compress(h, blocks),
        #[cfg(target_arch = "aarch64")]
        Kernel::Armv8 => aarch64::compress(h, blocks),
        _ => false,
    };
    if !done {
        scalar(h, blocks);
    }
}

/// FIPS 180-4 section 6.2.2, the oracle for the hardware kernels.
fn scalar(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut w = [0u32; 64];
        for (wi, c) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *wi = u32::from_be_bytes(*c);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (&k, &wi) in K.iter().zip(&w) {
            let t1 = hh
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(k)
                .wrapping_add(wi);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
}

/// SHA-NI kernel (the Intel SHA extensions reference flow, as Go's `sha256block_amd64.s`).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::K;
    use std::arch::x86_64::*;

    pub(super) fn available() -> bool {
        is_x86_feature_detected!("sha")
            && is_x86_feature_detected!("sse4.1")
            && is_x86_feature_detected!("ssse3")
    }

    /// Run the kernel; `false` (h untouched) when the CPU lacks it.
    #[allow(unsafe_code)]
    pub(super) fn compress(h: &mut [u32; 8], blocks: &[[u8; 64]]) -> bool {
        if !available() {
            return false;
        }
        // SAFETY: sha, sse4.1 and ssse3 detected by `available` above (sse2 is x86_64 baseline).
        unsafe { compress_ni(h, blocks) };
        true
    }

    /// Unaligned 16-byte loads and stores; the array reference proves the bounds.
    #[allow(unsafe_code)]
    mod mem {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128};

        #[inline(always)]
        pub(super) fn load_u8(a: &[u8; 16]) -> __m128i {
            // SAFETY: `a` is 16 readable bytes; the load is unaligned and sse2 is x86_64 baseline.
            unsafe { _mm_loadu_si128(a.as_ptr().cast()) }
        }

        #[inline(always)]
        pub(super) fn load_u32(a: &[u32; 4]) -> __m128i {
            // SAFETY: `a` is 16 readable bytes; the load is unaligned and sse2 is x86_64 baseline.
            unsafe { _mm_loadu_si128(a.as_ptr().cast()) }
        }

        #[inline(always)]
        pub(super) fn store_u32(a: &mut [u32; 4], v: __m128i) {
            // SAFETY: `a` is 16 writable bytes; the store is unaligned and sse2 is x86_64
            // baseline.
            unsafe { _mm_storeu_si128(a.as_mut_ptr().cast(), v) }
        }
    }

    #[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
    fn compress_ni(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
        // Byte swap of each 32-bit word (big-endian message words).
        let mask = _mm_set_epi64x(0x0c0d0e0f08090a0b, 0x0405060700010203);
        let [a, b, c, d, e, f, g, hh] = *h;
        let (dcba, hgfe) = (mem::load_u32(&[a, b, c, d]), mem::load_u32(&[e, f, g, hh]));
        // Pack ABCD/EFGH into the ABEF/CDGH layout `sha256rnds2` works on.
        let tmp = _mm_shuffle_epi32::<0xB1>(dcba);
        let hgfe = _mm_shuffle_epi32::<0x1B>(hgfe);
        let mut s0 = _mm_alignr_epi8::<8>(tmp, hgfe);
        let mut s1 = _mm_blend_epi16::<0xF0>(hgfe, tmp);

        for block in blocks {
            let (save0, save1) = (s0, s1);
            let mut m = [_mm_setzero_si128(); 4];
            for (mj, bytes) in m.iter_mut().zip(block.as_chunks::<16>().0) {
                *mj = _mm_shuffle_epi8(mem::load_u8(bytes), mask);
            }
            for (i, k) in K.as_chunks::<4>().0.iter().enumerate() {
                let cur = i % 4;
                let wk = _mm_add_epi32(m[cur], mem::load_u32(k));
                s1 = _mm_sha256rnds2_epu32(s1, s0, wk);
                if (3..15).contains(&i) {
                    let next = (i + 1) % 4;
                    let t = _mm_alignr_epi8::<4>(m[cur], m[(i + 3) % 4]);
                    m[next] = _mm_sha256msg2_epu32(_mm_add_epi32(m[next], t), m[cur]);
                }
                s0 = _mm_sha256rnds2_epu32(s0, s1, _mm_shuffle_epi32::<0x0E>(wk));
                if (1..13).contains(&i) {
                    let prev = (i + 3) % 4;
                    m[prev] = _mm_sha256msg1_epu32(m[prev], m[cur]);
                }
            }
            s0 = _mm_add_epi32(s0, save0);
            s1 = _mm_add_epi32(s1, save1);
        }

        // Unpack ABEF/CDGH back to ABCD/EFGH.
        let tmp = _mm_shuffle_epi32::<0x1B>(s0);
        let s1 = _mm_shuffle_epi32::<0xB1>(s1);
        let dcba = _mm_blend_epi16::<0xF0>(tmp, s1);
        let hgfe = _mm_alignr_epi8::<8>(s1, tmp);
        let (mut lo, mut hi) = ([0; 4], [0; 4]);
        mem::store_u32(&mut lo, dcba);
        mem::store_u32(&mut hi, hgfe);
        let ([a, b, c, d], [e, f, g, hh]) = (lo, hi);
        *h = [a, b, c, d, e, f, g, hh];
    }
}

/// ARMv8 SHA2 kernel (as Go's `sha256block_arm64.s`).
#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::K;
    use std::arch::aarch64::*;

    pub(super) fn available() -> bool {
        std::arch::is_aarch64_feature_detected!("sha2")
    }

    /// Run the kernel; `false` (h untouched) when the CPU lacks it.
    #[allow(unsafe_code)]
    pub(super) fn compress(h: &mut [u32; 8], blocks: &[[u8; 64]]) -> bool {
        if !available() {
            return false;
        }
        // SAFETY: sha2 detected by `available` above.
        unsafe { compress_sha2(h, blocks) };
        true
    }

    /// 16-byte NEON loads and stores; the array reference proves the bounds.
    #[allow(unsafe_code)]
    mod mem {
        use std::arch::aarch64::{uint8x16_t, uint32x4_t, vld1q_u8, vld1q_u32, vst1q_u32};

        #[inline(always)]
        pub(super) fn load_u8(a: &[u8; 16]) -> uint8x16_t {
            // SAFETY: `a` is 16 readable bytes; neon is aarch64 baseline.
            unsafe { vld1q_u8(a.as_ptr()) }
        }

        #[inline(always)]
        pub(super) fn load_u32(a: &[u32; 4]) -> uint32x4_t {
            // SAFETY: `a` is 4 readable, aligned u32; neon is aarch64 baseline.
            unsafe { vld1q_u32(a.as_ptr()) }
        }

        #[inline(always)]
        pub(super) fn store_u32(a: &mut [u32; 4], v: uint32x4_t) {
            // SAFETY: `a` is 4 writable, aligned u32; neon is aarch64 baseline.
            unsafe { vst1q_u32(a.as_mut_ptr(), v) }
        }
    }

    #[target_feature(enable = "sha2")]
    fn compress_sha2(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
        let [a, b, c, d, e, f, g, hh] = *h;
        let (mut s0, mut s1) = (mem::load_u32(&[a, b, c, d]), mem::load_u32(&[e, f, g, hh]));
        for block in blocks {
            let (save0, save1) = (s0, s1);
            let mut m = [vdupq_n_u32(0); 4];
            for (mj, bytes) in m.iter_mut().zip(block.as_chunks::<16>().0) {
                *mj = vreinterpretq_u32_u8(vrev32q_u8(mem::load_u8(bytes)));
            }
            for (i, k) in K.as_chunks::<4>().0.iter().enumerate() {
                let cur = i % 4;
                let wk = vaddq_u32(m[cur], mem::load_u32(k));
                let prev0 = s0;
                s0 = vsha256hq_u32(s0, s1, wk);
                s1 = vsha256h2q_u32(s1, prev0, wk);
                if i < 12 {
                    let su0 = vsha256su0q_u32(m[cur], m[(i + 1) % 4]);
                    m[cur] = vsha256su1q_u32(su0, m[(i + 2) % 4], m[(i + 3) % 4]);
                }
            }
            s0 = vaddq_u32(s0, save0);
            s1 = vaddq_u32(s1, save1);
        }
        let (mut lo, mut hi) = ([0; 4], [0; 4]);
        mem::store_u32(&mut lo, s0);
        mem::store_u32(&mut hi, s1);
        let ([a, b, c, d], [e, f, g, hh]) = (lo, hi);
        *h = [a, b, c, d, e, f, g, hh];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn sum(msg: &[u8]) -> [u8; 32] {
        let mut d = Digest::new();
        d.update(msg);
        d.finish()
    }

    const L: Limits = Limits { max_alloc: 0 };

    struct Broken;

    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(ErrorKind::BrokenPipe.into())
        }
    }

    /// `hash` reads past its 16 KiB buffer, stops on the cancel flag and maps a failed read.
    #[test]
    fn hash_of_a_reader() {
        let go = AtomicBool::new(false);
        let msg = random(40_000, 11);
        assert_eq!(hash(msg.as_slice(), &L, &go), Ok(sum(&msg)));
        assert_eq!(hash(&[][..], &L, &go), Ok(sum(&[])));
        assert_eq!(
            hash(msg.as_slice(), &L, &AtomicBool::new(true)),
            Err(Error::Cancelled)
        );
        assert_eq!(hash(Broken, &L, &go), Err(Error::Io(ErrorKind::BrokenPipe)));
    }

    fn xorshift(s: &mut u64) -> u8 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s as u8
    }

    fn random(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n).map(|_| xorshift(&mut s)).collect()
    }

    /// NIST CAVP SHA256ShortMsg.rsp (Msg, MD) rows, byte lengths 0..=64, and the first row of
    /// SHA256LongMsg.rsp.
    const CAVP: &[(&str, &str)] = &[
        (
            "",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            "d3",
            "28969cdfa74a12c82f3bad960b0b000aca2ac329deea5c2328ebc6f2ba9802c1",
        ),
        (
            "11af",
            "5ca7133fa735326081558ac312c620eeca9970d1e70a4b95533d956f072d1f98",
        ),
        (
            "b4190e",
            "dff2e73091f6c05e528896c4c831b9448653dc2ff043528f6769437bc7b975c2",
        ),
        (
            "95a765809caf30ada90ad6d61c2b4b30250df0a7ce23b7753c9187f4319ce2",
            "a4139b74b102cf1e2fce229a6cd84c87501f50afa4c80feacf7d8cf5ed94f042",
        ),
        (
            "09fc1accc230a205e4a208e64a8f204291f581a12756392da4b8c0cf5ef02b95",
            "4f44c1c7fbebb6f9601829f3897bfd650c56fa07844be76489076356ac1886a4",
        ),
        (
            "3ebfb06db8c38d5ba037f1363e118550aad94606e26835a01af05078533cc25f2f39573c04b632f62f68c294ab31f2a3e2a1a0d8c2be51",
            "6595a2ef537a69ba8583dfbf7f5bec0ab1f93ce4c8ee1916eff44a93af5749c4",
        ),
        (
            "2d52447d1244d2ebc28650e7b05654bad35b3a68eedc7f8515306b496d75f3e73385dd1b002625024b81a02f2fd6dffb6e6d561cb7d0bd7a",
            "cfb88d6faf2de3a69d36195acec2e255e2af2b7d933997f348e09f6ce5758360",
        ),
        (
            "4cace422e4a015a75492b3b3bbfbdf3758eaff4fe504b46a26c90dacc119fa9050f603d2b58b398cad6d6d9fa922a154d9e0bc4389968274b0",
            "4d54b2d284a6794581224e08f675541c8feab6eefa3ac1cfe5da4e03e62f72e4",
        ),
        (
            "e2f76e97606a872e317439f1a03fcd92e632e5bd4e7cbc4e97f1afc19a16fde92d77cbe546416b51640cddb92af996534dfd81edb17c4424cf1ac4d75aceeb",
            "18041bd4665083001fba8c5411d2d748e8abbfdcdfd9218cb02b68a78e7d4c23",
        ),
        (
            "5a86b737eaea8ee976a0a24da63e7ed7eefad18a101c1211e2b3650c5187c2a8a650547208251f6d4237e661c7bf4c77f335390394c37fa1a9f9be836ac28509",
            "42e61e174fbb3897d6dd6cef3dd2802fe67b331953b06114a65c772859dfc1aa",
        ),
        (
            "451101250ec6f26652249d59dc974b7361d571a8101cdfd36aba3b5854d3ae086b5fdd4597721b66e3c0dc5d8c606d9657d0e323283a5217d1f53f2f284f57b85c8a61ac8924711f895c5ed90ef17745ed2d728abd22a5f7a13479a462d71b56c19a74a40b655c58edfe0a188ad2cf46cbf30524f65d423c837dd1ff2bf462ac4198007345bb44dbb7b1c861298cdf61982a833afc728fae1eda2f87aa2c9480858bec",
            "3c593aa539fdcdae516cdf2f15000f6634185c88f505b39775fb9ab137a10aa2",
        ),
    ];

    #[test]
    fn cavp_vectors() {
        for &(msg, md) in CAVP {
            let msg = unhex(msg);
            assert_eq!(sum(&msg).to_vec(), unhex(md), "{} bytes", msg.len());
        }
    }

    /// The FIPS 180-2 appendix B examples: one block, two blocks, and a million 'a'.
    #[test]
    fn fips_examples() {
        let rows: [(&[u8], &str); 3] = [
            (
                b"abc".as_slice(),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".as_slice(),
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu".as_slice(),
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];
        for (msg, md) in rows {
            assert_eq!(sum(msg).to_vec(), unhex(md), "{} bytes", msg.len());
        }
        let mut d = Digest::new();
        for _ in 0..1000 {
            d.update(&[b'a'; 1000]);
        }
        assert_eq!(
            d.finish().to_vec(),
            unhex("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")
        );
    }

    #[test]
    fn every_split_matches_one_shot() {
        for (n, seed) in [
            (0, 1),
            (1, 2),
            (55, 3),
            (56, 4),
            (64, 5),
            (127, 6),
            (200, 7),
        ] {
            let msg = random(n, seed);
            let want = sum(&msg);
            for i in 0..=n {
                let mut d = Digest::new();
                d.update(&msg[..i]);
                d.update(&[]);
                d.update(&msg[i..]);
                assert_eq!(d.finish(), want, "{n} bytes split at {i}");
            }
            let mut d = Digest::new();
            for b in &msg {
                d.update(std::slice::from_ref(b));
            }
            assert_eq!(d.finish(), want, "{n} bytes one at a time");
        }
    }

    /// Every hardware kernel the CPU has gives the scalar state, on padded random messages.
    #[test]
    fn kernels_match_scalar() {
        for n in 0..=300 {
            let msg = random(n, 0x9e37_79b9_7f4a_7c15);
            let mut padded = msg.clone();
            padded.push(0x80);
            while padded.len() % 64 != 56 {
                padded.push(0);
            }
            padded.extend_from_slice(&((n as u64) << 3).to_be_bytes());
            let blocks = padded.as_chunks::<64>().0;
            let mut want = H0;
            scalar(&mut want, blocks);
            let bytes: Vec<u8> = want.iter().flat_map(|w| w.to_be_bytes()).collect();
            assert_eq!(sum(&msg).to_vec(), bytes, "Digest vs scalar, {n} bytes");
            #[cfg(target_arch = "x86_64")]
            {
                let mut h = H0;
                if x86::compress(&mut h, blocks) {
                    assert_eq!(h, want, "SHA-NI vs scalar, {n} bytes");
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                let mut h = H0;
                if aarch64::compress(&mut h, blocks) {
                    assert_eq!(h, want, "SHA2 vs scalar, {n} bytes");
                }
            }
        }
    }

    /// The dispatch takes the hardware kernel when the CPU has it, not a quiet scalar fallback.
    #[test]
    fn kernel_picks_hardware() {
        if std::env::var("VIDGATE_SIMD").is_ok_and(|v| v == "scalar") {
            assert_eq!(kernel(&L), Kernel::Scalar);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if x86::available() {
            assert_eq!(kernel(&L), Kernel::ShaNi);
        }
        #[cfg(target_arch = "aarch64")]
        if aarch64::available() {
            assert_eq!(kernel(&L), Kernel::Armv8);
        }
    }
}
