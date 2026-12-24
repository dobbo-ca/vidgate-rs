#![no_main]
use libfuzzer_sys::fuzz_target;
use vidgate::level::{self, Codec, HevcProfile};
use vidgate::{dolby, rate, scale, timing};

#[path = "../common.rs"]
#[allow(dead_code)]
mod common;

// data = ts, w, h, short-side cap (u32 LE each), a flags byte, a level byte, then 20-byte
// samples: dts (i64), composition offset (i64), duration (u32).
fuzz_target!(|data: &[u8]| {
    let Some((head, rest)) = data.split_first_chunk::<18>() else {
        return;
    };
    let word = |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
    let (ts, w, h, cap) = (word(0), word(4), word(8), word(12));
    let (flags, idc) = (head[16], head[17]);
    let samples: Vec<(i64, i64, u32)> = rest
        .chunks_exact(20)
        .filter_map(|c| {
            let (dts, c) = c.split_first_chunk()?;
            let (offset, c) = c.split_first_chunk()?;
            let (dur, _) = c.split_first_chunk()?;
            Some((
                i64::from_le_bytes(*dts),
                i64::from_le_bytes(*offset),
                u32::from_le_bytes(*dur),
            ))
        })
        .collect();
    let lim = common::LIMITS;
    let pts = samples.iter().map(|s| i128::from(s.0) + i128::from(s.1));
    let plan = rate::plan(pts, ts, flags & 1 != 0);
    let all = samples.iter().map(|&(d, o, n)| (i128::from(d), o, n));
    let _ = timing::end(all, ts, flags & 2 != 0);
    let _ = scale::size(w, h, (flags & 4 != 0).then_some(cap));
    let _ = scale::siting((flags & 8 != 0).then_some(idc));

    let (g_min, s_max) = plan.map_or((None, 0), |p| (p.g_min, p.s_max));
    let t = level::Timing::new(ts, g_min, s_max);
    let _ = level::check(Codec::Hevc, idc, w, h, &t, &lim);
    let _ = level::check(Codec::Av1, idc, w, h, &t, &lim);
    let _ = level::dv(w, h, &t, &lim);
    // The access units: (bytes, removal time).
    let aus = || samples.iter().map(|s| (s.2, s.0));
    let _ = level::cpb(aus(), ts, w, h, &lim);
    if let Some(row) = level::HEVC.get(usize::from(flags >> 4)) {
        let _ = level::au_size(row, HevcProfile::Main, w, h, ts, aus(), &lim);
    }
    let _ = dolby::t35(rest, &lim);
});
