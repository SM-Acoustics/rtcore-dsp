// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Unified SIMD backend selection (`fearless_simd::Level`) and microarchitectural policies.

pub mod backend;
pub mod policy;

pub use backend::Backend;
pub use policy::has_32_simd_regs;
