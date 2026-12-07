// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! 2 LSB p-p TPDF dither and error-feedback noise shaping (Lipshitz, Wannamaker & Vanderkooy 1992).

use super::prng::Xoshiro256PlusPlus;

/// Error-feedback noise shaping order `(1 - z^-1)^K` applied during quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NoiseShaping {
    /// Unshaped (`K = 0`): flat TPDF noise floor (`2/12 LSB^2` total variance).
    #[default]
    None,
    /// First-order differentiator (`K = 1`, `NTF(z) = 1 - z^-1`): `-6 dB/oct` low-frequency tilt.
    FirstOrder,
    /// Second-order differentiator (`K = 2`, `NTF(z) = (1 - z^-1)^2`): `-12 dB/oct` low-frequency tilt.
    SecondOrder,
}

impl NoiseShaping {
    /// Returns the polynomial order `K` (`0`, `1`, or `2`).
    #[inline(always)]
    pub const fn order(self) -> usize {
        match self {
            Self::None => 0,
            Self::FirstOrder => 1,
            Self::SecondOrder => 2,
        }
    }
}

/// Stateful deterministic 2 LSB peak-to-peak TPDF dither generator with optional `(1 - z^-1)^K`
/// error-feedback noise shaping.
///
/// Computes the difference of two independent uniform samples (`u1 - u2`), decoupling both
/// first and second error moments from the input signal. Integer APIs execute zero FPU instructions.
#[derive(Clone, Copy, Debug)]
pub struct TpdfDither {
    rng: Xoshiro256PlusPlus,
    shaping: NoiseShaping,
    #[cfg(any(feature = "f32", feature = "f64"))]
    e1: f64,
    #[cfg(any(feature = "f32", feature = "f64"))]
    e2: f64,
}

#[cfg(any(feature = "f32", feature = "f64"))]
#[inline(always)]
fn round_ties_even_i64(v: f64) -> i64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    if v.abs() < 4_503_599_627_370_496.0 {
        ((v + MAGIC) - MAGIC) as i64
    } else if v >= 0.0 {
        i64::MAX
    } else {
        i64::MIN
    }
}

impl TpdfDither {
    /// Creates a deterministic unshaped (`K = 0`) TPDF dither generator from `seed`.
    #[must_use]
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        Self::with_shaping(seed, NoiseShaping::None)
    }

    /// Creates a deterministic TPDF dither generator with the given [`NoiseShaping`] order.
    #[must_use]
    #[inline]
    pub fn with_shaping(seed: u64, shaping: NoiseShaping) -> Self {
        Self {
            rng: Xoshiro256PlusPlus::from_seed(seed),
            shaping,
            #[cfg(any(feature = "f32", feature = "f64"))]
            e1: 0.0,
            #[cfg(any(feature = "f32", feature = "f64"))]
            e2: 0.0,
        }
    }

    /// Returns the configured noise-shaping mode.
    #[inline(always)]
    pub const fn shaping(&self) -> NoiseShaping {
        self.shaping
    }

    /// Resets the error-feedback delay line (`e[n-1] = e[n-2] = 0`).
    #[inline(always)]
    pub fn reset_shaper(&mut self) {
        #[cfg(any(feature = "f32", feature = "f64"))]
        {
            self.e1 = 0.0;
            self.e2 = 0.0;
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

    /// Quantizes an `f64` value already scaled in LSB units with TPDF dither and `(1 - z^-1)^K`
    /// noise shaping (`min..=max`), returning `(quantized, saturated)`.
    #[cfg(any(feature = "f32", feature = "f64"))]
    #[inline]
    pub fn quantize_lsb_clamped(&mut self, sample_lsb: f64, min: i64, max: i64) -> (i64, bool) {
        if !sample_lsb.is_finite() {
            self.e1 = 0.0;
            self.e2 = 0.0;
            return (0, true);
        }
        const INV_2P31: f64 = 1.0 / 2_147_483_648.0;
        let d = (self.next_triangular_i32() as f64) * INV_2P31;
        let u = match self.shaping {
            NoiseShaping::None => sample_lsb,
            NoiseShaping::FirstOrder => sample_lsb - self.e1,
            NoiseShaping::SecondOrder => sample_lsb - 2.0 * self.e1 + self.e2,
        };
        let q_raw = round_ties_even_i64(u + d);
        let (q, sat) = if q_raw > max {
            (max, true)
        } else if q_raw < min {
            (min, true)
        } else {
            (q_raw, false)
        };
        match self.shaping {
            NoiseShaping::None => {}
            NoiseShaping::FirstOrder => {
                self.e1 = if sat { 0.0 } else { (q as f64) - u };
            }
            NoiseShaping::SecondOrder => {
                if sat {
                    self.e1 = 0.0;
                    self.e2 = 0.0;
                } else {
                    let e = (q as f64) - u;
                    self.e2 = self.e1;
                    self.e1 = e;
                }
            }
        }
        (q, sat)
    }

    /// Quantizes normalized `f64` audio in `[-1.0, 1.0)` to Q1.15 (`i16`) with 2 LSB p-p TPDF
    /// dither and configured error-feedback noise shaping.
    #[cfg(feature = "f64")]
    #[inline]
    pub fn quantize_f64_to_i16(&mut self, x: f64) -> (i16, bool) {
        let (q, sat) = self.quantize_lsb_clamped(x * 32_768.0, i16::MIN as i64, i16::MAX as i64);
        (q as i16, sat)
    }

    /// Quantizes normalized `f32` audio in `[-1.0, 1.0)` to Q1.15 (`i16`) with 2 LSB p-p TPDF
    /// dither and configured error-feedback noise shaping.
    #[cfg(feature = "f32")]
    #[inline]
    pub fn quantize_f32_to_i16(&mut self, x: f32) -> (i16, bool) {
        let (q, sat) =
            self.quantize_lsb_clamped((x as f64) * 32_768.0, i16::MIN as i64, i16::MAX as i64);
        (q as i16, sat)
    }

    /// Quantizes normalized `f64` audio in `[-1.0, 1.0)` to 24-bit signed PCM (`i32` in
    /// `[-8_388_608, 8_388_607]`) with 2 LSB p-p TPDF dither and noise shaping.
    #[cfg(feature = "f64")]
    #[inline]
    pub fn quantize_f64_to_i24(&mut self, x: f64) -> (i32, bool) {
        let (q, sat) = self.quantize_lsb_clamped(x * 8_388_608.0, -8_388_608, 8_388_607);
        (q as i32, sat)
    }
}
