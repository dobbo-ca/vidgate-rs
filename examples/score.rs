//! `score REFERENCE.ppm DISTORTED.ppm`: the SSIMULACRA2 score of the pair, printed as libjxl's
//! `ssimulacra2` tool prints it (`%.8f`). Reads binary PPM (P6) with maxval 255 or 65535.
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

use vidgate::{Image, Limits, Ssimulacra2};

enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

struct Ppm {
    width: usize,
    height: usize,
    samples: Samples,
}

impl Ppm {
    fn image(&self) -> Image<'_> {
        match &self.samples {
            Samples::U8(v) => Image::Rgb8(v),
            Samples::U16(v) => Image::Rgb16(v),
        }
    }
}

fn read_ppm(path: &str) -> Result<Ppm, String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let bad = || format!("{path}: not a binary PPM (P6)");
    if !data.starts_with(b"P6") {
        return Err(bad());
    }
    let mut pos = 2;
    let mut fields = [0usize; 3];
    for field in &mut fields {
        loop {
            match data.get(pos) {
                Some(b'#') => {
                    while data.get(pos).is_some_and(|&c| c != b'\n') {
                        pos += 1;
                    }
                }
                Some(c) if c.is_ascii_whitespace() => pos += 1,
                _ => break,
            }
        }
        let start = pos;
        while data.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        *field = data
            .get(start..pos)
            .and_then(|d| std::str::from_utf8(d).ok())
            .and_then(|s| s.parse().ok())
            .ok_or_else(bad)?;
    }
    // One whitespace byte ends the header.
    let body = data.get(pos + 1..).ok_or_else(bad)?;
    let [width, height, maxval] = fields;
    let n = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(bad)?;
    let samples = match maxval {
        255 => Samples::U8(body.get(..n).ok_or_else(bad)?.to_vec()),
        65535 => {
            let bytes = body
                .get(..n.checked_mul(2).ok_or_else(bad)?)
                .ok_or_else(bad)?;
            Samples::U16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| u16::from_be_bytes(b))
                    .collect(),
            )
        }
        _ => return Err(format!("{path}: maxval {maxval} (only 255 and 65535)")),
    };
    Ok(Ppm {
        width,
        height,
        samples,
    })
}

fn run(reference: &str, distorted: &str) -> Result<f64, String> {
    let a = read_ppm(reference)?;
    let b = read_ppm(distorted)?;
    if (a.width, a.height) != (b.width, b.height) {
        return Err("image size mismatch".to_string());
    }
    let limits = Limits {
        max_alloc: usize::MAX,
    };
    let mut scorer = Ssimulacra2::new(a.width, a.height, &limits).map_err(|e| e.to_string())?;
    scorer
        .score(a.image(), b.image(), &AtomicBool::new(false))
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let [_, reference, distorted] = args.as_slice() else {
        eprintln!("usage: score REFERENCE.ppm DISTORTED.ppm");
        return ExitCode::from(2);
    };
    match run(reference, distorted) {
        Ok(score) => {
            println!("{score:.8}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
