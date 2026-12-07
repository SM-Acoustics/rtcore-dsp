// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Integer-only IEEE 754 bit decomposition and exact decimal-to-fixed-point scaling (ABNT NBR 5891).
//!
//! Executes zero floating-point instructions so FPU-less targets (`riscv32imac`, Cortex-M0)
//! link no soft-float routines or `dec2flt` tables.

pub mod decimal;
pub mod ieee;

pub use decimal::{Decimal, pow5};
pub use ieee::{
    Ieee, dyadic_floor, dyadic_rne, f32_to_q15_rne_sat, f32_to_q31_rne, ieee_exceeds_q15_headroom,
    ieee_to_fixed_rne, q15_to_f32_exact, q31_to_f32_rne, rne_from_floor2, signed_sat,
};

/// Magnitude ceiling above which every target fixed-point format saturates (`2^40`).
pub const MAG_CAP: u64 = 1 << 40;

/// Largest supported scaling exponent `k` (Q1.31 + 1 guard bit for rounding).
pub const MAX_SCALE_EXP: i32 = 32;

/// Smallest supported scaling exponent `k`.
pub const MIN_SCALE_EXP: i32 = -64;
