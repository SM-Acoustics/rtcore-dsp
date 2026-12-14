// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Vendor-neutral SIMD: the port ([`Isa`], [`FloatVec`], [`Kernel`]), backend selection made
//! once at setup ([`Backend`]), and microarchitectural policies.
//!
//! No type of the underlying SIMD library is public. Kernels are generic over [`Isa`] and are
//! run with [`Backend::dispatch`].

pub mod backend;
mod fearless;
pub mod policy;
pub mod port;

pub use backend::Backend;
pub use policy::has_32_simd_regs;
pub use port::{FloatVec, Isa, Kernel, Real};
