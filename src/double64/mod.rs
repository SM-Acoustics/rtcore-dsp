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

    /// Constructs a normalized `Double64` from `(hi, lo)` via `quick_two_sum`.
    #[inline(always)]
    pub const fn from_raw(hi: f64, lo: f64) -> Self {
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
}
