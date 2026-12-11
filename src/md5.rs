//! MD5 (RFC 1321) as a streaming digest, written from the RFC for the source picture hash check
//! (`docs/reference.md`). Scalar only: a source picture is hashed once, beside a full decode.
//! Tested against the RFC 1321 section A.5 suite.

/// The per-round shift amounts (RFC 1321 section 3.4), four per round.
const S: [[u32; 4]; 4] = [
    [7, 12, 17, 22],
    [5, 9, 14, 20],
    [4, 11, 16, 23],
    [6, 10, 15, 21],
];

/// `K[i] = floor(2^32 * abs(sin(i + 1)))` (RFC 1321 section 3.4).
const K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

/// A running MD5. 88 bytes of state; nothing is allocated.
pub(crate) struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    /// Bytes waiting in `buf`, `0..64`.
    fill: usize,
    /// Message length in bytes, modulo 2^64.
    len: u64,
}

impl Md5 {
    pub(crate) fn new() -> Self {
        Md5 {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0; 64],
            fill: 0,
            len: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        if self.fill > 0 {
            let take = data.len().min(64 - self.fill);
            let (head, rest) = data.split_at(take);
            for (d, &b) in self.buf.iter_mut().skip(self.fill).zip(head) {
                *d = b;
            }
            self.fill += take;
            data = rest;
            if self.fill < 64 {
                return;
            }
            let block = self.buf;
            compress(&mut self.state, &block);
            self.fill = 0;
        }
        let (blocks, rest) = data.as_chunks::<64>();
        for block in blocks {
            compress(&mut self.state, block);
        }
        for (d, &b) in self.buf.iter_mut().zip(rest) {
            *d = b;
        }
        self.fill = rest.len();
    }

    /// The digest: the padding of RFC 1321 sections 3.1 and 3.2, then the state, low byte first.
    pub(crate) fn finish(mut self) -> [u8; 16] {
        let bits = self.len.wrapping_mul(8);
        let pad = if self.fill < 56 {
            56 - self.fill
        } else {
            120 - self.fill
        };
        let mut tail = [0u8; 72];
        tail[0] = 0x80;
        self.update(tail.get(..pad).unwrap_or(&[]));
        tail[..8].copy_from_slice(&bits.to_le_bytes());
        self.update(tail.get(..8).unwrap_or(&[]));
        let mut out = [0u8; 16];
        for (d, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *d = w.to_le_bytes();
        }
        out
    }
}

/// One 64-byte block (RFC 1321 section 3.4).
fn compress(state: &mut [u32; 4], block: &[u8; 64]) {
    let mut m = [0u32; 16];
    for (w, c) in m.iter_mut().zip(block.as_chunks::<4>().0) {
        *w = u32::from_le_bytes(*c);
    }
    let [mut a, mut b, mut c, mut d] = *state;
    for (i, &k) in K.iter().enumerate() {
        let round = i / 16;
        let (f, g) = match round {
            0 => ((b & c) | (!b & d), i),
            1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let t = f.wrapping_add(a).wrapping_add(k).wrapping_add(m[g]);
        a = d;
        d = c;
        c = b;
        b = b.wrapping_add(t.rotate_left(S[round][i % 4]));
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn md5(data: &[u8]) -> String {
        let mut m = Md5::new();
        m.update(data);
        hex(&m.finish())
    }

    /// RFC 1321 section A.5.
    #[test]
    fn rfc1321_suite() {
        let digits = "1234567890".repeat(8);
        let suite: [(&[u8], &str); 7] = [
            (b"", "d41d8cd98f00b204e9800998ecf8427e"),
            (b"a", "0cc175b9c0f1b6a831c399e269772661"),
            (b"abc", "900150983cd24fb0d6963f7d28e17f72"),
            (b"message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (
                b"abcdefghijklmnopqrstuvwxyz",
                "c3fcd3d76192e4007dfb496cca67e13b",
            ),
            (
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (digits.as_bytes(), "57edf4a22be3c955ac49da2e2107b67a"),
        ];
        for (input, want) in suite {
            assert_eq!(md5(input), want);
        }
    }

    /// Any split of the input into updates gives the one-shot digest, across the padding
    /// boundaries 55, 56, 63, 64 and 65.
    #[test]
    fn split_updates() {
        let data: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 128, 300] {
            let whole = md5(&data[..len]);
            for step in [1, 3, 17, 63, 64, 65] {
                let mut m = Md5::new();
                for chunk in data[..len].chunks(step) {
                    m.update(chunk);
                }
                assert_eq!(hex(&m.finish()), whole, "len {len} step {step}");
            }
        }
    }

    #[test]
    fn sine_table() {
        for (i, &k) in K.iter().enumerate() {
            let want = (((i + 1) as f64).sin().abs() * 4_294_967_296.0).floor() as u32;
            assert_eq!(k, want, "K[{i}]");
        }
    }

    /// The digests GNU coreutils `md5sum` gives for the first `n` bytes of the alphabet repeated,
    /// at the padding edges 55, 56, 63, 64, 119 and 120 (`md5sum.txt` of the `hash-fixtures` CI
    /// stage, in `VIDGATE_HASH`): one-shot and in split updates.
    #[cfg(feature = "fixtures")]
    #[test]
    fn fixture_md5sum_known_answers() {
        let dir = std::env::var_os("VIDGATE_HASH").expect("VIDGATE_HASH");
        let path = std::path::Path::new(&dir).join("md5sum.txt");
        let text = std::fs::read_to_string(path).expect("md5sum.txt");
        let data: Vec<u8> = (0..120u8).map(|i| b'a' + i % 26).collect();
        let mut lens = Vec::new();
        for line in text.lines() {
            let (n, want) = line.split_once(' ').expect(line);
            let n: usize = n.parse().expect(line);
            assert_eq!(md5(&data[..n]), want, "len {n}");
            for step in [1, 3, 17, 63, 64, 65] {
                let mut m = Md5::new();
                for chunk in data[..n].chunks(step) {
                    m.update(chunk);
                }
                assert_eq!(hex(&m.finish()), want, "len {n} step {step}");
            }
            lens.push(n);
        }
        assert_eq!(lens, [55, 56, 63, 64, 119, 120]);
    }
}
