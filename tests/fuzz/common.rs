//! Shared by the targets (`#[path = "../common.rs"] mod common;`): the small limits they run under.

use vidgate::{Limits, Params};

/// Half the `-malloc_limit_mb=512` of the fuzz run: a single allocation over 512 MiB is a crash.
/// One over this limit and under that is not caught.
pub const LIMITS: Limits = Limits::new(256 << 20);

/// Splits `data` into the parameters, the source and the copy: an options byte (bit 0 full frame
/// rate, bits 1-2 the short-side cap, bits 3-4 `r`), the source length (u32 LE), the source, then
/// the copy.
pub fn pair(data: &[u8]) -> Option<(Params, &[u8], &[u8])> {
    let (&[opts, a, b, c, d], rest) = data.split_first_chunk()?;
    let n = usize::try_from(u32::from_le_bytes([a, b, c, d])).ok()?;
    let (source, copy) = rest.split_at_checked(n)?;
    let params = Params {
        short_side_cap: [Some(1080), None, Some(16), Some(360)][usize::from(opts >> 1 & 3)],
        full_frame_rate: opts & 1 != 0,
        r: u32::from(opts >> 3 & 3),
        ..Params::default()
    };
    Some((params, source, copy))
}
