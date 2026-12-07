// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free fixed-point (`Q1.31`, `Q1.15`) and Block Floating Point (BFP) primitives.

pub mod bfp;
#[cfg(feature = "q15")]
pub mod q15;
#[cfg(feature = "q31")]
pub mod q31;
pub mod round;
pub mod words;

pub use round::{round_shift_even_i32, round_shift_even_i64};
pub use words::{
    Words32, Words64, load_i32_from_i16, load_i64_from_i16, store_i32_to_i16, store_i64_to_i16,
};
