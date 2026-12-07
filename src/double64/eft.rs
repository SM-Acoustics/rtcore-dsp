// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Error-Free Transformations (EFT): `quick_two_sum`, `two_sum`, Veltkamp `split`, and `two_prod`.

/// Dekker's `FastTwoSum`: requires `|a| >= |b|`, returns `(s, e)` with `a + b == s + e` exactly.
#[inline(always)]
pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Knuth's branchless `TwoSum` (6 flops): exact for all finite `a, b` without magnitude ordering.
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Veltkamp 26-bit/27-bit significand split for portable FMA-free `two_prod` (`2^27 + 1`).
#[inline(always)]
pub fn veltkamp_split(a: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134_217_729.0;
    let c = SPLITTER * a;
    let hi = c - (c - a);
    let lo = a - hi;
    (hi, lo)
}

/// Exact product `a * b == p + e` using Veltkamp splitting (17 flops, portable `#![no_std]`).
#[inline(always)]
pub fn two_prod_dekker(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (a_hi, a_lo) = veltkamp_split(a);
    let (b_hi, b_lo) = veltkamp_split(b);
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

/// Exact product `a * b == p + e` using hardware/standard FMA (`a.mul_add(b, -p)`).
#[cfg(all(feature = "fma", feature = "std"))]
#[inline(always)]
pub fn two_prod_fma(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let err = a.mul_add(b, -p);
    (p, err)
}

/// Error-free product `a * b == p + e` (uses `two_prod_fma` when `fma`+`std` are enabled,
/// otherwise Veltkamp splitting for portable `#![no_std]` bit-exactness).
#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    #[cfg(all(feature = "fma", feature = "std"))]
    {
        two_prod_fma(a, b)
    }
    #[cfg(not(all(feature = "fma", feature = "std")))]
    {
        two_prod_dekker(a, b)
    }
}
