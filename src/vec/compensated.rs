// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Compensated summation (Neumaier 1974), `Dot2` (Ogita–Rump–Oishi 2005), Welford statistics,
//! and numerically stable `L1`/`L2` vector norms.

/// Neumaier compensated `f64` accumulator resistant to swamping in long DSP sums.
#[cfg(feature = "f64")]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeumaierSumF64 {
    sum: f64,
    comp: f64,
}

#[cfg(feature = "f64")]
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

/// Neumaier compensated `f32` accumulator resistant to swamping in long DSP sums.
#[cfg(feature = "f32")]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeumaierSumF32 {
    sum: f32,
    comp: f32,
}

#[cfg(feature = "f32")]
impl NeumaierSumF32 {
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
    pub fn add(&mut self, x: f32) {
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
    pub const fn finish(self) -> f32 {
        self.sum + self.comp
    }
}

#[cfg(feature = "f64")]
#[inline(always)]
fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[cfg(feature = "f64")]
#[inline(always)]
fn two_prod_f64(a: f64, b: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let ca = SPLITTER * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLITTER * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

#[cfg(feature = "f32")]
#[inline(always)]
fn two_sum_f32(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[cfg(feature = "f32")]
#[inline(always)]
fn two_prod_f32(a: f32, b: f32) -> (f32, f32) {
    const SPLITTER: f32 = 4097.0; // 2^12 + 1
    let p = a * b;
    let ca = SPLITTER * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLITTER * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

/// Streaming Ogita–Rump–Oishi (2005) `Dot2` compensated dot-product accumulator (`f64`).
///
/// Achieves error bound `O(u + cond * u^2)`, effectively doubling working precision for
/// ill-conditioned inner products without heap allocation.
#[cfg(feature = "f64")]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dot2F64 {
    p: f64,
    s: f64,
}

#[cfg(feature = "f64")]
impl Dot2F64 {
    /// Creates an empty `Dot2` accumulator.
    #[inline(always)]
    pub const fn new() -> Self {
        Self { p: 0.0, s: 0.0 }
    }

    /// Accumulates `a * b` using error-free `TwoProd` + `TwoSum`.
    #[inline(always)]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod_f64(a, b);
        let (p_next, q) = two_sum_f64(self.p, h);
        self.p = p_next;
        self.s += q + r;
    }

    /// Returns the compensated dot product.
    #[inline(always)]
    pub const fn finish(self) -> f64 {
        self.p + self.s
    }
}

/// Computes the `Dot2` compensated dot product of `a` and `b` (`f64`, Ogita–Rump–Oishi 2005).
#[cfg(feature = "f64")]
#[inline]
pub fn dot2_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = Dot2F64::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc.add_prod(x, y);
    }
    acc.finish()
}

/// Computes the `Dot2` compensated dot product of `a` and `b` (`f32`, Ogita–Rump–Oishi 2005).
#[cfg(feature = "f32")]
#[inline]
pub fn dot2_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut p = 0.0f32;
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (h, r) = two_prod_f32(x, y);
        let (p_next, q) = two_sum_f32(p, h);
        p = p_next;
        s += q + r;
    }
    p + s
}

/// Single-pass online mean and variance estimator (Welford 1962), immune to catastrophic
/// cancellation `E[x^2] - E[x]^2` on signals with large DC offsets.
#[cfg(feature = "f64")]
#[derive(Clone, Copy, Debug, Default)]
pub struct WelfordStats {
    count: u64,
    mean: f64,
    m2: f64,
}

#[cfg(feature = "f64")]
impl WelfordStats {
    /// Creates an empty statistics accumulator.
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Incorporates one sample `x`.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Merges another [`WelfordStats`] accumulator into `self` (Chan's parallel formula).
    #[inline]
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other;
            return;
        }
        let n1 = self.count as f64;
        let n2 = other.count as f64;
        let total = n1 + n2;
        let delta = other.mean - self.mean;
        self.mean += delta * (n2 / total);
        self.m2 += other.m2 + delta * delta * (n1 * n2 / total);
        self.count += other.count;
    }

    /// Number of samples pushed so far.
    #[inline(always)]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Running sample mean (`0.0` when empty).
    #[inline(always)]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Population variance (`M2 / N`; `0.0` when empty).
    #[inline]
    pub fn variance_population(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.m2 / (self.count as f64)
        }
    }

    /// Unbiased sample variance (`M2 / (N - 1)`; `0.0` when `count < 2`).
    #[inline]
    pub fn variance_sample(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            self.m2 / ((self.count - 1) as f64)
        }
    }

    /// Population standard deviation (`sqrt(variance_population)`).
    #[inline]
    pub fn std_dev_population(&self) -> f64 {
        sqrt_f64_portable(self.variance_population())
    }

    /// Sample standard deviation (`sqrt(variance_sample)`).
    #[inline]
    pub fn std_dev_sample(&self) -> f64 {
        sqrt_f64_portable(self.variance_sample())
    }
}

/// Portable `#![no_std]` square root for `f64 >= 0`.
#[cfg(feature = "f64")]
#[inline]
fn sqrt_f64_portable(x: f64) -> f64 {
    if x <= 0.0 || x.is_nan() {
        return if x.is_nan() { f64::NAN } else { 0.0 };
    }
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let e = ((bits >> 52) as i32) - 1023;
    let even_e = e & !1;
    let m = f64::from_bits(bits - ((even_e as i64) << 52) as u64);
    let mut y = f64::from_bits(
        ((m.to_bits() >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1)) & 0x7fff_ffff_ffff_ffff,
    );
    for _ in 0..6 {
        y = 0.5 * (y + m / y);
    }
    let scale = f64::from_bits((((even_e >> 1) + 1023) as u64) << 52);
    y * scale
}

/// Portable `#![no_std]` square root for `f32 >= 0`.
#[cfg(feature = "f32")]
#[inline]
fn sqrt_f32_portable(x: f32) -> f32 {
    if x <= 0.0 || x.is_nan() {
        return if x.is_nan() { f32::NAN } else { 0.0 };
    }
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let e = ((bits >> 23) as i32) - 127;
    let even_e = e & !1;
    let m = f32::from_bits(bits - (even_e << 23) as u32);
    let mut y = f32::from_bits(((m.to_bits() >> 1) + (0x3f80_0000_u32 >> 1)) & 0x7fff_ffff);
    for _ in 0..5 {
        y = 0.5 * (y + m / y);
    }
    let scale = f32::from_bits((((even_e >> 1) + 127) as u32) << 23);
    y * scale
}

/// Compensated `L1` norm (`sum |x[i]|`) for `f64` slices.
#[cfg(feature = "f64")]
#[inline]
pub fn l1_norm_f64(x: &[f64]) -> f64 {
    let mut sum = NeumaierSumF64::new();
    for &v in x {
        sum.add(v.abs());
    }
    sum.finish()
}

/// Compensated `L1` norm (`sum |x[i]|`) for `f32` slices.
#[cfg(feature = "f32")]
#[inline]
pub fn l1_norm_f32(x: &[f32]) -> f32 {
    let mut sum = NeumaierSumF32::new();
    for &v in x {
        sum.add(v.abs());
    }
    sum.finish()
}

/// Overflow-safe `L2` norm (`sqrt(sum x[i]^2)`) for `f64` slices using LAPACK-style scaling.
#[cfg(feature = "f64")]
pub fn l2_norm_f64(x: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    for &v in x {
        if v != 0.0 {
            let ax = v.abs();
            if !ax.is_finite() {
                return ax;
            }
            if scale < ax {
                let r = scale / ax;
                ssq = 1.0 + ssq * r * r;
                scale = ax;
            } else {
                let r = ax / scale;
                ssq += r * r;
            }
        }
    }
    if scale == 0.0 {
        0.0
    } else {
        scale * sqrt_f64_portable(ssq)
    }
}

/// Overflow-safe `L2` norm (`sqrt(sum x[i]^2)`) for `f32` slices using LAPACK-style scaling.
#[cfg(feature = "f32")]
pub fn l2_norm_f32(x: &[f32]) -> f32 {
    let mut scale = 0.0f32;
    let mut ssq = 1.0f32;
    for &v in x {
        if v != 0.0 {
            let ax = v.abs();
            if !ax.is_finite() {
                return ax;
            }
            if scale < ax {
                let r = scale / ax;
                ssq = 1.0 + ssq * r * r;
                scale = ax;
            } else {
                let r = ax / scale;
                ssq += r * r;
            }
        }
    }
    if scale == 0.0 {
        0.0
    } else {
        scale * sqrt_f32_portable(ssq)
    }
}
