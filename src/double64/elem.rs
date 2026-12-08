// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Elementary and special functions in [`Double64`] precision (`sqrt`, `sin_cos`, `exp`, `ln`,
//! `bessel_i0`) following Hida–Li–Bailey (2001), Joldes–Muller–Popescu (2017), and CR-LIBM (2006).

use super::Double64;
use super::eft::two_prod;

/// 4-word `ln(2)` (~212 bits) from mpmath (80 digits).
const LN2_WORDS: [f64; 4] = [
    core::f64::consts::LN_2,
    2.319_046_813_846_299_6e-17,
    5.707_708_438_416_212e-34,
    -3.582_432_210_601_811_4e-50,
];

/// 4-word `pi / 2` (~212 bits) from mpmath (80 digits).
const PI_2_WORDS: [f64; 4] = [
    core::f64::consts::FRAC_PI_2,
    6.123_233_995_736_766e-17,
    -1.497_384_904_859_169_8e-33,
    5.562_271_104_316_826e-50,
];

/// `2 / pi` leading `f64` for Cody-Waite quadrant selection.
const INV_PI_2: f64 = core::f64::consts::FRAC_2_PI;

/// `1 / sqrt(2 * pi)` in `Double64` (~106 bits) from mpmath.
const INV_SQRT_2PI: Double64 =
    Double64::from_raw(3.989_422_804_014_327e-1, -2.492_327_202_277_73e-17);

/// Evaluates a polynomial `c[0] + c[1]*x + ...` via Horner's scheme in [`Double64`] precision.
#[inline]
pub fn horner(x: Double64, coeffs: &[Double64]) -> Double64 {
    let mut acc = Double64::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Branchless IEEE 754 round-to-nearest-even integer for `|v| < 2^51`.
#[inline(always)]
fn round_even_i64(v: f64) -> i64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    ((v + MAGIC) - MAGIC) as i64
}

/// Extracts `(m, exp)` with `m in [1.0, 2.0)` and `x = m * 2^exp` for finite positive `x`.
#[inline]
fn frexp_dd(mut x: Double64) -> (Double64, i32) {
    let mut exp = 0i32;
    let biased = ((x.hi.to_bits() >> 52) & 0x7FF) as i32;
    if biased == 0 {
        x = x.scale_pow2(54);
        exp -= 54;
    }
    let b2 = ((x.hi.to_bits() >> 52) & 0x7FF) as i32;
    let k = b2 - 1023;
    exp += k;
    (x.scale_pow2(-k), exp)
}

/// Portable `#![no_std]` `f64` square root for `x in [0.5, 4.0)`.
#[inline]
fn sqrt_f64_unit(x: f64) -> f64 {
    let guess_bits =
        ((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1)) & 0x7fff_ffff_ffff_ffff;
    let mut y = f64::from_bits(guess_bits);
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Double-word square root (`DWSqrt`) accurate to ~106 bits (`< 1e-31` relative error).
pub fn sqrt(x: Double64) -> Double64 {
    if x.hi == 0.0 && x.lo == 0.0 {
        return Double64::ZERO;
    }
    if x.is_nan() || x.hi < 0.0 {
        return Double64::NAN;
    }
    if !x.hi.is_finite() {
        return x;
    }
    let (mut m, mut e) = frexp_dd(x);
    if (e & 1) != 0 {
        m = m.scale_pow2(1);
        e -= 1;
    }
    let y0 = Double64::from_f64(sqrt_f64_unit(m.hi));
    let y1 = (y0 + m / y0).scale_pow2(-1);
    let y2 = (y1 + m / y1).scale_pow2(-1);
    y2.scale_pow2(e >> 1)
}

/// Reduces `x` modulo `pi / 2` using 4-word Cody-Waite (`|x| < 1e12` retains full ~106 bits).
#[inline]
fn reduce_pi_2(x: Double64) -> (i64, Double64) {
    if x.hi.abs() <= core::f64::consts::FRAC_PI_4 {
        return (0, x);
    }
    let mut q = round_even_i64(x.hi * INV_PI_2);
    let qf = q as f64;
    let (p0h, p0l) = two_prod(qf, PI_2_WORDS[0]);
    let (p1h, p1l) = two_prod(qf, PI_2_WORDS[1]);
    let (p2h, p2l) = two_prod(qf, PI_2_WORDS[2]);
    let p3 = qf * PI_2_WORDS[3];

    // Subtract largest term first so cancellation in x.hi - p0h is exact via two_sum.
    let mut r = x - Double64::from_f64(p0h);
    r -= Double64::from_f64(p0l);
    r -= Double64::from_raw(p1h, p1l);
    r -= Double64::from_raw(p2h, p2l);
    r -= Double64::from_f64(p3);

    let pi_2 = Double64::from_raw(PI_2_WORDS[0], PI_2_WORDS[1]);
    let pi_4 = pi_2.scale_pow2(-1);
    if r.hi > pi_4.hi {
        r -= pi_2;
        q += 1;
    } else if r.hi < -pi_4.hi {
        r += pi_2;
        q -= 1;
    }
    (q, r)
}

/// Evaluates `(sin(r), cos(r))` for `|r| <= pi / 4` via `r / 16` Taylor series + 4 double-angles.
#[inline]
fn sin_cos_reduced(r: Double64) -> (Double64, Double64) {
    let rs = r.scale_pow2(-4);
    let r2 = rs * rs;

    // sin(rs) = rs * sum_{k=0}^{8} (-1)^k r2^k / (2k+1)!
    let mut s_poly = Double64::ONE;
    for k in (1..=8).rev() {
        let denom = ((2 * k) * (2 * k + 1)) as f64;
        s_poly = Double64::ONE - s_poly * r2 / Double64::from_f64(denom);
    }
    let mut s = rs * s_poly;

    // cos(rs) - 1 = -r2/2 * sum_{k=0}^{8} (-1)^k r2^k / ((2k+2)! / 2)
    let mut c_poly = Double64::ONE;
    for k in (1..=8).rev() {
        let denom = ((2 * k + 1) * (2 * k + 2)) as f64;
        c_poly = Double64::ONE - c_poly * r2 / Double64::from_f64(denom);
    }
    let mut cm1 = -(r2.scale_pow2(-1) * c_poly);

    // 4 double-angle steps: sin(2t) = 2*sin(t)*(1 + cm1(t)), cm1(2t) = -2*sin(t)^2.
    for _ in 0..4 {
        let next_s = (s * (Double64::ONE + cm1)).scale_pow2(1);
        let next_cm1 = -((s * s).scale_pow2(1));
        s = next_s;
        cm1 = next_cm1;
    }
    (s, Double64::ONE + cm1)
}

/// Computes `(sin(x), cos(x))` simultaneously in [`Double64`] precision (~106 bits).
pub fn sin_cos(x: Double64) -> (Double64, Double64) {
    if !x.is_finite() {
        return (Double64::NAN, Double64::NAN);
    }
    if x.hi == 0.0 && x.lo == 0.0 {
        return (Double64::ZERO, Double64::ONE);
    }
    let (q, r) = reduce_pi_2(x);
    let (s, c) = sin_cos_reduced(r);
    match q.rem_euclid(4) {
        0 => (s, c),
        1 => (c, s.neg()),
        2 => (s.neg(), c.neg()),
        _ => (c.neg(), s),
    }
}

/// Sine in [`Double64`] precision.
#[inline]
pub fn sin(x: Double64) -> Double64 {
    sin_cos(x).0
}

/// Cosine in [`Double64`] precision.
#[inline]
pub fn cos(x: Double64) -> Double64 {
    sin_cos(x).1
}

/// Natural exponential `e^x` in [`Double64`] precision (~106 bits).
pub fn exp(x: Double64) -> Double64 {
    if x.is_nan() {
        return Double64::NAN;
    }
    if x.hi >= 710.0 {
        return Double64::INFINITY;
    }
    if x.hi <= -750.0 {
        return Double64::ZERO;
    }
    if x.hi == 0.0 && x.lo == 0.0 {
        return Double64::ONE;
    }

    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    let k = round_even_i64(x.hi * INV_LN2) as i32;
    let kf = k as f64;
    let (p0h, p0l) = two_prod(kf, LN2_WORDS[0]);
    let (p1h, p1l) = two_prod(kf, LN2_WORDS[1]);
    let (p2h, p2l) = two_prod(kf, LN2_WORDS[2]);
    let p3 = kf * LN2_WORDS[3];

    let mut r = x - Double64::from_f64(p0h);
    r -= Double64::from_f64(p0l);
    r -= Double64::from_raw(p1h, p1l);
    r -= Double64::from_raw(p2h, p2l);
    r -= Double64::from_f64(p3);

    // Scale by 2^-8 so |rs| < 1.4e-3, evaluate expm1(rs), then square 8 times via 2u + u^2.
    let rs = r.scale_pow2(-8);
    let mut u_poly = Double64::ONE;
    for j in (2..=13).rev() {
        u_poly = Double64::ONE + u_poly * rs / Double64::from_f64(j as f64);
    }
    let mut u = rs * u_poly;
    for _ in 0..8 {
        u = u.scale_pow2(1) + u * u;
    }
    (Double64::ONE + u).scale_pow2(k)
}

/// Natural logarithm `ln(x)` in [`Double64`] precision (~106 bits).
pub fn ln(x: Double64) -> Double64 {
    if x.is_nan() || x.hi < 0.0 {
        return Double64::NAN;
    }
    if x.hi == 0.0 && x.lo == 0.0 {
        return Double64::NEG_INFINITY;
    }
    if !x.hi.is_finite() {
        return Double64::INFINITY;
    }
    let (mut m, mut k) = frexp_dd(x);
    if m.hi > core::f64::consts::SQRT_2 {
        m = m.scale_pow2(-1);
        k += 1;
    }
    // Now m in [sqrt(0.5), sqrt(2)], so |u| <= 0.1716 and u^2 <= 0.02945.
    let u = (m - Double64::ONE) / (m + Double64::ONE);
    let u2 = u * u;
    let mut sum = Double64::ZERO;
    for j in (0..=22).rev() {
        let term = Double64::ONE / Double64::from_f64((2 * j + 1) as f64);
        sum = sum * u2 + term;
    }
    let ln_m = (u * sum).scale_pow2(1);
    let kf = k as f64;
    let (p0h, p0l) = two_prod(kf, LN2_WORDS[0]);
    let (p1h, p1l) = two_prod(kf, LN2_WORDS[1]);
    let k_ln2 = Double64::from_raw(p0h, p0l)
        + Double64::from_raw(p1h, p1l)
        + Double64::from_f64(kf * LN2_WORDS[2]);
    ln_m + k_ln2
}

/// Exponentially scaled modified Bessel function `exp(-|x|) * I0(x)` in [`Double64`] precision.
///
/// Never overflows for large `|x|` (e.g. `beta > 700` in Kaiser window ratios).
pub fn bessel_i0_scaled(x: Double64) -> Double64 {
    let ax = x.abs();
    if ax.is_nan() {
        return Double64::NAN;
    }
    if !ax.hi.is_finite() {
        return Double64::ZERO;
    }
    if ax.hi < 50.0 {
        return bessel_i0_series(ax) * exp(ax.neg());
    }
    bessel_i0_asymptotic_scaled(ax)
}

/// Modified Bessel function of the first kind, order zero, `I0(x)` in [`Double64`] precision.
///
/// Uses the ascending power series for `|x| < 50` and scaled asymptotic expansion for `|x| >= 50`
/// (exact to `< 1e-31` relative error for all non-overflowing `|x| < 713`).
pub fn bessel_i0(x: Double64) -> Double64 {
    let ax = x.abs();
    if ax.is_nan() {
        return Double64::NAN;
    }
    if !ax.hi.is_finite() {
        return Double64::INFINITY;
    }
    if ax.hi < 50.0 {
        return bessel_i0_series(ax);
    }
    if ax.hi >= 714.0 {
        return Double64::INFINITY;
    }
    bessel_i0_asymptotic_scaled(ax) * exp(ax)
}

#[inline]
fn bessel_i0_series(ax: Double64) -> Double64 {
    let half = ax.scale_pow2(-1);
    let z = half * half;
    let mut term = Double64::ONE;
    let mut sum = Double64::ONE;
    let mut k = 1usize;
    while k <= 128 {
        let denom = (k * k) as f64;
        term = term * z / Double64::from_f64(denom);
        sum += term;
        if term.hi.abs() <= sum.hi * 1e-34 {
            break;
        }
        k += 1;
    }
    sum
}

#[inline]
fn bessel_i0_asymptotic_scaled(ax: Double64) -> Double64 {
    let inv_8x = Double64::ONE / ax.scale_pow2(3);
    let mut term = Double64::ONE;
    let mut sum = Double64::ONE;
    let mut prev_abs = f64::INFINITY;
    let mut k = 1usize;
    while k <= 64 {
        let odd = (2 * k - 1) as f64;
        term = term * inv_8x * Double64::from_f64(odd * odd) / Double64::from_f64(k as f64);
        let term_abs = term.hi.abs();
        // Hankel's expansion is asymptotic: terms grow past k_opt ~ 2x, so stop at the smallest.
        if term_abs > prev_abs {
            break;
        }
        sum += term;
        if term_abs <= sum.hi * 1e-34 {
            break;
        }
        prev_abs = term_abs;
        k += 1;
    }
    sum * INV_SQRT_2PI / sqrt(ax)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: Double64, b: Double64) -> f64 {
        ((a - b).abs() / b.abs()).to_f64()
    }

    #[test]
    fn asymptotic_i0_stops_at_smallest_term_before_divergence() {
        // x = 10: k_opt = 21, smallest term 3.6e-10; summing all 64 terms gives rel_err ~ 5e3.
        let x = Double64::from_f64(10.0);
        let truth = bessel_i0_series(x) * exp(x.neg());
        let err = rel(bessel_i0_asymptotic_scaled(x), truth);
        assert!(err < 1e-9, "asymptotic I0(10) rel_err={err:e}");
    }

    #[test]
    fn series_and_asymptotic_i0_agree_at_hand_off() {
        let x = Double64::from_f64(50.0);
        let series = bessel_i0_series(x) * exp(x.neg());
        let err = rel(bessel_i0_asymptotic_scaled(x), series);
        assert!(
            err < 1e-30,
            "I0 branches disagree at x = 50: rel_err={err:e}"
        );
    }
}
