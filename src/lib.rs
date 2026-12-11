//! A quality gate for video copies, in pure Rust with no dependencies.
//!
//! - [`Ssimulacra2`]: SSIMULACRA2 as computed by the `ssimulacra2` tool of libjxl v0.11.2, ported
//!   operation for operation (`docs/ssimulacra2.md`). One value holds the buffers for one frame
//!   size and scores any number of pairs of that size.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented
    )
)]

pub mod ssimulacra2;

pub use ssimulacra2::{Image, Ssimulacra2};

/// Resource limits of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Bytes of working memory the call may allocate.
    pub max_alloc: usize,
}

/// The error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A width or height below 8, the smallest size SSIMULACRA2 accepts.
    TooSmall,
    /// An image whose sample count is not `3 * width * height`.
    SizeMismatch,
    /// The buffers would pass [`Limits::max_alloc`], or the allocator refused.
    LimitExceeded,
    /// The cancel flag was set.
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}
