// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Compensated summation (Neumaier 1974), `Dot2` (Ogita–Rump–Oishi 2005), and Welford statistics.

/// Neumaier compensated `f64` accumulator resistant to swamping in long DSP sums.
#[derive(Clone, Copy, Debug, Default)]
pub struct NeumaierSumF64 {
    sum: f64,
    comp: f64,
}

impl NeumaierSumF64 {
    /// Creates an empty accumulator initialized to `0.0`.
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Adds `x` with Neumaier compensation.
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total (`sum + comp`).
    #[inline(always)]
    pub const fn finish(self) -> f64 {
        self.sum + self.comp
    }
}
