// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Vector reductions, compensated summation/statistics, and scalar/SIMD dot-product primitives.

pub mod compensated;
#[cfg(feature = "f32")]
pub mod dot;

pub use compensated::NeumaierSumF64;
#[cfg(feature = "f32")]
pub use dot::dot_product_scalar;
