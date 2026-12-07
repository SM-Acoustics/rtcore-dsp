// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Portable anti-denormal guards and non-finite (`NaN`/`Inf`) sanitization helpers.

/// Magnitude threshold below which `f32` samples/states are flushed to zero:
/// `2^-63` (`≈ 1.084e-19`, approx. −379 dBFS), guaranteeing that any non-zero product stays
/// strictly normal (`>= 2^-126`) in IEEE 754 `binary32`.
#[cfg(feature = "f32")]
pub const DENORMAL_GUARD_F32: f32 = f32::from_bits(0x2000_0000);

/// Backwards-compatible alias matching `rtconv-simd`'s `DENORMAL_GUARD`.
#[cfg(feature = "f32")]
pub const DENORMAL_GUARD: f32 = DENORMAL_GUARD_F32;

/// Magnitude threshold below which `f64` samples/states are flushed to zero:
/// `2^-511` (`≈ 1.49e-154`), guaranteeing non-zero products stay normal (`>= 2^-1022`).
#[cfg(feature = "f64")]
pub const DENORMAL_GUARD_F64: f64 = f64::from_bits(0x2000_0000_0000_0000);

/// Returns `0.0` when `|x| < DENORMAL_GUARD_F32`; otherwise returns `x` (`NaN`/`±Inf` pass through).
#[cfg(feature = "f32")]
#[inline(always)]
pub fn flush_tiny(x: f32) -> f32 {
    if x.abs() < DENORMAL_GUARD_F32 { 0.0 } else { x }
}

/// Copies `src` into `dst` (up to the shorter length) applying [`flush_tiny`].
#[cfg(feature = "f32")]
#[inline]
pub fn copy_flush_tiny(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = flush_tiny(s);
    }
}

/// Applies [`flush_tiny`] in place across `buf`.
#[cfg(feature = "f32")]
#[inline]
pub fn flush_tiny_in_place(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = flush_tiny(*v);
    }
}

/// Replaces non-finite `f32` values (`NaN` or `±Inf`) with `0.0` and flushes sub-guard magnitudes.
#[cfg(feature = "f32")]
#[inline(always)]
pub fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() { flush_tiny(x) } else { 0.0 }
}

/// Applies [`sanitize_f32`] in place across `buf`.
#[cfg(feature = "f32")]
#[inline]
pub fn sanitize_f32_in_place(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = sanitize_f32(*v);
    }
}

/// Returns `0.0` when `|x| < DENORMAL_GUARD_F64`; otherwise returns `x`.
#[cfg(feature = "f64")]
#[inline(always)]
pub fn flush_tiny_f64(x: f64) -> f64 {
    if x.abs() < DENORMAL_GUARD_F64 { 0.0 } else { x }
}

/// Copies `src` into `dst` (up to the shorter length) applying [`flush_tiny_f64`].
#[cfg(feature = "f64")]
#[inline]
pub fn copy_flush_tiny_f64(dst: &mut [f64], src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = flush_tiny_f64(s);
    }
}

/// Applies [`flush_tiny_f64`] in place across `buf`.
#[cfg(feature = "f64")]
#[inline]
pub fn flush_tiny_f64_in_place(buf: &mut [f64]) {
    for v in buf.iter_mut() {
        *v = flush_tiny_f64(*v);
    }
}

/// Replaces non-finite `f64` values (`NaN` or `±Inf`) with `0.0` and flushes sub-guard magnitudes.
#[cfg(feature = "f64")]
#[inline(always)]
pub fn sanitize_f64(x: f64) -> f64 {
    if x.is_finite() {
        flush_tiny_f64(x)
    } else {
        0.0
    }
}

/// Applies [`sanitize_f64`] in place across `buf`.
#[cfg(feature = "f64")]
#[inline]
pub fn sanitize_f64_in_place(buf: &mut [f64]) {
    for v in buf.iter_mut() {
        *v = sanitize_f64(*v);
    }
}
