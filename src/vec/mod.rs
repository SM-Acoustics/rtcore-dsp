// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Vector reductions, compensated summation/statistics, and scalar/SIMD dot-product primitives.

pub mod compensated;
pub mod dot;

#[cfg(feature = "f64")]
pub use compensated::{Dot2F64, NeumaierSumF64, WelfordStats, dot2_f64, l1_norm_f64, l2_norm_f64};
#[cfg(feature = "f32")]
pub use compensated::{NeumaierSumF32, dot2_f32, l1_norm_f32, l2_norm_f32};
#[cfg(feature = "f64")]
pub use dot::dot_product_f64_scalar;
#[cfg(all(feature = "f64", feature = "simd"))]
pub use dot::dot_product_f64_simd;
#[cfg(feature = "f32")]
pub use dot::{complex_dot_scalar, dot_product_scalar};
#[cfg(all(feature = "f32", feature = "simd"))]
pub use dot::{complex_dot_simd, complex_dot_with, dot_product_simd, dot_product_with};
