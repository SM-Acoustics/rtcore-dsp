// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared error types for Layer-0 numerical and backend operations.

use core::fmt;

/// Errors returned by `rtcore-dsp` primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreError {
    /// Requested SIMD instruction set is unavailable on the current target or host.
    BackendUnavailable,
    /// Input or output slice length violates a precondition (empty, mismatched, or too small).
    InvalidLength,
    /// A parameter lies outside its mathematically valid domain.
    InvalidParameter,
    /// A non-finite floating-point value (`NaN` or `±Inf`) was rejected.
    NonFiniteInput,
    /// Numerical or arithmetic overflow prevented a valid representation.
    Overflow,
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::BackendUnavailable => "requested SIMD backend is unavailable",
            Self::InvalidLength => "invalid or mismatched buffer length",
            Self::InvalidParameter => "parameter outside valid domain",
            Self::NonFiniteInput => "non-finite floating-point input rejected",
            Self::Overflow => "numeric overflow",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for CoreError {}
