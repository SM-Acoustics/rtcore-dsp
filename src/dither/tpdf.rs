// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! 2 LSB p-p TPDF dither and error-feedback noise shaping (Lipshitz, Wannamaker & Vanderkooy 1992).

use super::prng::Xoshiro256PlusPlus;

/// Stateful deterministic 2 LSB peak-to-peak TPDF dither generator.
///
/// Computes the difference of two independent uniform samples (`u1 - u2`), decoupling both
/// first and second error moments from the input signal. Integer APIs execute zero FPU instructions.
#[derive(Clone, Copy, Debug)]
pub struct TpdfDither {
    rng: Xoshiro256PlusPlus,
}

impl TpdfDither {
    /// Creates a deterministic TPDF dither generator from `seed`.
    #[must_use]
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        Self {
            rng: Xoshiro256PlusPlus::from_seed(seed),
        }
    }

    /// Returns a signed centered triangular sample in `[-2^31 + 1, 2^31 - 1]` using two 31-bit
    /// uniform draws (`u1 - u2`, 2 LSB p-p when normalized by `2^31`). FPU-free.
    #[inline(always)]
    pub fn next_triangular_i32(&mut self) -> i32 {
        let raw = self.rng.next_u64();
        let u1 = (raw & 0x7FFF_FFFF) as i32;
        let u2 = ((raw >> 32) & 0x7FFF_FFFF) as i32;
        u1 - u2
    }

    /// Returns a 2 LSB p-p TPDF sample in `(-1.0, 1.0)` (unit LSB scale).
    #[cfg(feature = "f64")]
    #[inline(always)]
    pub fn next_lsb_f64(&mut self) -> f64 {
        const INV_2P31: f64 = 1.0 / 2_147_483_648.0;
        (self.next_triangular_i32() as f64) * INV_2P31
    }

    /// Returns a 2 LSB p-p TPDF sample in `(-1.0, 1.0)` as `f32` (unit LSB scale).
    #[cfg(feature = "f32")]
    #[inline(always)]
    pub fn next_lsb_f32(&mut self) -> f32 {
        const INV_2P31: f32 = 1.0 / 2_147_483_648.0;
        (self.next_triangular_i32() as f32) * INV_2P31
    }
}
