// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Centralized microarchitectural SIMD policies (FMA contraction and register-pressure hints).

/// Computes `p * q - a * b` with one fused product: `fmul` + `fmls` on NEON (`(-a).mul_add`),
/// and `vfmsub` (`p.mul_sub(q, a * b)`) on x86/x86-64 to avoid an extra `vxorps` sign-flip.
#[macro_export]
macro_rules! mul_diff {
    ($p:expr, $q:expr, $a:expr, $b:expr) => {
        if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            $p.mul_sub($q, $a * $b)
        } else {
            (-$a).mul_add($b, $p * $q)
        }
    };
}

/// Returns `true` on targets with 32 architectural SIMD registers (AArch64 NEON, AVX-512),
/// where wider tiling avoids register spills compared to 16-register x86-64 (SSE/AVX2).
#[inline(always)]
pub const fn has_32_simd_regs(lanes_f32: usize) -> bool {
    !cfg!(any(target_arch = "x86", target_arch = "x86_64")) || lanes_f32 >= 16
}
