// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtcore_dsp`: Layer-0 allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` numerical,
//! fixed-point (`Q1.31`/`Q1.15`/BFP), `Double64`, compensated vector, dither, and SIMD
//! primitives shared across the SM Acoustics DSP ecosystem.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

// `std` brings the inherent `f64::mul_add` that `fma` needs (`two_prod_fma`); without it
// `--features double64,fma,std` only compiled when another dependency happened to link std.
#[cfg(feature = "std")]
extern crate std;

pub mod aligned;
#[cfg(feature = "dither")]
pub mod dither;
#[cfg(feature = "double64")]
pub mod double64;
pub mod error;
#[cfg(any(feature = "q31", feature = "q15"))]
pub mod fixed;
#[cfg(any(feature = "f32", feature = "f64"))]
pub mod guard;
#[cfg(any(feature = "q31", feature = "q15"))]
pub mod numconv;
#[cfg(feature = "simd")]
pub mod simd;
#[cfg(any(feature = "f32", feature = "f64"))]
pub mod vec;

pub use aligned::Aligned64;
#[cfg(feature = "double64")]
pub use double64::Double64;
pub use error::CoreError;
#[cfg(feature = "simd")]
pub use fearless_simd::Level;
#[cfg(feature = "simd")]
pub use simd::Backend;
