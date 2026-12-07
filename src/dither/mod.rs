// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Deterministic `#![no_std]` TPDF dither (2 LSB p-p) and error-feedback noise shaping
//! following Lipshitz, Wannamaker & Vanderkooy (1992).

pub mod prng;
pub mod tpdf;

pub use prng::{SplitMix64, Xoshiro256PlusPlus};
pub use tpdf::{NoiseShaping, TpdfDither};
