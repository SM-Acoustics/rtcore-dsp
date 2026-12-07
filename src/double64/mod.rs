// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Non-overlapping double-double (`Double64`) extended-precision arithmetic (~106-bit significand).
//!
//! Represents `x = hi + lo` with `|lo| <= 0.5 * ulp(hi)`, following Dekker (1971), Shewchuk (1997),
//! Hida–Li–Bailey (2001), and Joldes–Muller–Popescu (2017).

pub mod arith;
pub mod eft;
pub mod elem;

/// Non-overlapping double-word floating-point number (`hi + lo`).
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Double64 {
    /// Leading IEEE 754 `binary64` component.
    pub hi: f64,
    /// Error-compensation `binary64` component (`|lo| <= 0.5 * ulp(hi)`).
    pub lo: f64,
}

impl Double64 {
    /// Exact zero (`0.0 + 0.0`).
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    /// Exact one (`1.0 + 0.0`).
    pub const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    /// High-precision `pi` rounded to ~106 bits.
    pub const PI: Self = Self {
        hi: core::f64::consts::PI,
        lo: 1.224_646_799_147_353_2e-16,
    };

    /// High-precision `2 * pi` rounded to ~106 bits.
    pub const TAU: Self = Self {
        hi: core::f64::consts::TAU,
        lo: 2.449_293_598_294_706_4e-16,
    };

    /// High-precision `pi / 2` rounded to ~106 bits.
    pub const FRAC_PI_2: Self = Self {
        hi: core::f64::consts::FRAC_PI_2,
        lo: 6.123_233_995_736_766e-17,
    };

    /// High-precision `ln(2)` rounded to ~106 bits.
    pub const LN2: Self = Self {
        hi: core::f64::consts::LN_2,
        lo: 2.319_046_813_846_299_6e-17,
    };

    /// IEEE 754 `NaN`.
    pub const NAN: Self = Self {
        hi: f64::NAN,
        lo: f64::NAN,
    };

    /// Positive infinity.
    pub const INFINITY: Self = Self {
        hi: f64::INFINITY,
        lo: 0.0,
    };

    /// Negative infinity.
    pub const NEG_INFINITY: Self = Self {
        hi: f64::NEG_INFINITY,
        lo: 0.0,
    };

    /// Constructs a `Double64` directly from pre-normalized `(hi, lo)` without re-normalizing.
    #[inline(always)]
    pub const fn from_raw(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// Constructs a normalized `Double64` from `(a, b)` with `|a| >= |b|` via `quick_two_sum`.
    #[inline(always)]
    pub fn from_normalized(a: f64, b: f64) -> Self {
        let (hi, lo) = eft::quick_two_sum(a, b);
        Self { hi, lo }
    }

    /// Promotes an exact `f64` to `Double64`.
    #[inline(always)]
    pub const fn from_f64(hi: f64) -> Self {
        Self { hi, lo: 0.0 }
    }

    /// Rounds back to `f64` (`hi + lo`).
    #[inline(always)]
    pub const fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Negates both components.
    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    /// Returns `|self|`.
    #[inline(always)]
    pub const fn abs(self) -> Self {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            self.neg()
        } else {
            self
        }
    }

    /// Returns `true` when both components are finite.
    #[inline(always)]
    pub const fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }

    /// Returns `true` when either component is `NaN`.
    #[inline(always)]
    pub const fn is_nan(self) -> bool {
        self.hi.is_nan() || self.lo.is_nan()
    }

    /// Scales `self` exactly by `2^k` (no rounding when in normal `f64` range).
    #[inline]
    pub fn scale_pow2(self, mut k: i32) -> Self {
        if self.hi == 0.0 || !self.hi.is_finite() {
            return self;
        }
        let mut hi = self.hi;
        let mut lo = self.lo;
        while k > 1023 {
            const SCALE_UP: f64 = f64::from_bits(((1023i32 + 1023) as u64) << 52);
            hi *= SCALE_UP;
            lo *= SCALE_UP;
            k -= 1023;
        }
        while k < -1022 {
            const SCALE_DN: f64 = f64::from_bits(((-1022i32 + 1023) as u64) << 52);
            hi *= SCALE_DN;
            lo *= SCALE_DN;
            k += 1022;
        }
        let scale = f64::from_bits(((k + 1023) as u64) << 52);
        Self {
            hi: hi * scale,
            lo: lo * scale,
        }
    }

    /// Square root in `Double64` precision (`~106` bits).
    #[inline]
    pub fn sqrt(self) -> Self {
        elem::sqrt(self)
    }

    /// Computes `(sin(self), cos(self))` simultaneously in `Double64` precision.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        elem::sin_cos(self)
    }

    /// Sine in `Double64` precision.
    #[inline]
    pub fn sin(self) -> Self {
        elem::sin(self)
    }

    /// Cosine in `Double64` precision.
    #[inline]
    pub fn cos(self) -> Self {
        elem::cos(self)
    }

    /// Natural exponential `e^self` in `Double64` precision.
    #[inline]
    pub fn exp(self) -> Self {
        elem::exp(self)
    }

    /// Natural logarithm `ln(self)` in `Double64` precision.
    #[inline]
    pub fn ln(self) -> Self {
        elem::ln(self)
    }

    /// Modified Bessel function of the first kind `I0(self)` in `Double64` precision.
    #[inline]
    pub fn bessel_i0(self) -> Self {
        elem::bessel_i0(self)
    }

    /// Exponentially scaled modified Bessel function `exp(-|self|) * I0(self)` in `Double64`.
    #[inline]
    pub fn bessel_i0_scaled(self) -> Self {
        elem::bessel_i0_scaled(self)
    }
}
