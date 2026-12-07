// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.15 fixed-point rounding, saturation, and sample conversion primitives.

/// Fractional bit shift for Q1.15 (`15`).
pub const Q15_SHIFT: u32 = 15;

/// Half-LSB rounding bias for Q1.15 (`1 << 14 = 16384`).
pub const Q15_HALF: i64 = 1i64 << (Q15_SHIFT - 1);

/// Scale factor `2^15` as `f32`.
pub const Q15_SCALE_F32: f32 = 32768.0;

/// Scale factor `2^15` as `f64`.
pub const Q15_SCALE_F64: f64 = 32768.0;

/// Saturates an `i32` value directly into `i16` (`[i16::MIN, i16::MAX]`).
#[inline]
pub const fn sat_i16_from_i32(x: i32) -> i16 {
    if x > i16::MAX as i32 {
        i16::MAX
    } else if x < i16::MIN as i32 {
        i16::MIN
    } else {
        x as i16
    }
}

/// Scales a Q2.30 `i64` accumulator to Q1.15 with round-half-up and saturation,
/// returning `(result_q15, saturated)`.
#[inline]
pub const fn round_sat_q15_from_i64(acc: i64) -> (i16, bool) {
    let shifted = acc.saturating_add(Q15_HALF) >> Q15_SHIFT;
    if shifted > i16::MAX as i64 {
        (i16::MAX, true)
    } else if shifted < i16::MIN as i64 {
        (i16::MIN, true)
    } else {
        (shifted as i16, false)
    }
}

/// Scales a Q2.30 `i64` accumulator to Q1.15 with convergent rounding (round-to-nearest-even,
/// zero DC bias) and saturation, returning `(result_q15, saturated)`.
#[inline]
pub const fn round_even_sat_q15_from_i64(acc: i64) -> (i16, bool) {
    let mask = (1i64 << Q15_SHIFT) - 1;
    let q = acc >> Q15_SHIFT;
    let rem = acc & mask;
    let rounded = if rem > Q15_HALF || (rem == Q15_HALF && (q & 1) != 0) {
        q + 1
    } else {
        q
    };
    if rounded > i16::MAX as i64 {
        (i16::MAX, true)
    } else if rounded < i16::MIN as i64 {
        (i16::MIN, true)
    } else {
        (rounded as i16, false)
    }
}

/// Multiplies two Q1.15 values with round-half-up and saturation (`(-32768)*(-32768) -> 32767`).
#[inline]
pub const fn mul_q15(a: i16, b: i16) -> i16 {
    let prod = (a as i32) * (b as i32);
    let rounded = (prod + (1i32 << 14)) >> 15;
    sat_i16_from_i32(rounded)
}

/// Converts a normalized `f32` in `[-1.0, 1.0)` to Q1.15 (`i16`) with clamping and rounding.
/// Non-finite inputs map to `0`.
#[inline]
pub fn f32_to_q15(x: f32) -> i16 {
    if !x.is_finite() {
        return 0;
    }
    let scaled = x * Q15_SCALE_F32;
    let rounded = if scaled >= 0.0 {
        scaled + 0.5
    } else {
        scaled - 0.5
    };
    if rounded >= i16::MAX as f32 {
        i16::MAX
    } else if rounded <= i16::MIN as f32 {
        i16::MIN
    } else {
        rounded as i16
    }
}

/// Converts a Q1.15 `i16` sample back to `f32` (FPU-free IEEE 754 bit assembly).
#[inline]
pub const fn q15_to_f32(x: i16) -> f32 {
    crate::numconv::ieee::q15_to_f32_exact(x)
}

/// Converts a normalized `f64` in `[-1.0, 1.0)` to Q1.15 (`i16`) with clamping and rounding.
/// Non-finite inputs map to `0`.
#[inline]
pub fn f64_to_q15(x: f64) -> i16 {
    if !x.is_finite() {
        return 0;
    }
    let scaled = x * Q15_SCALE_F64;
    let rounded = if scaled >= 0.0 {
        scaled + 0.5
    } else {
        scaled - 0.5
    };
    if rounded >= i16::MAX as f64 {
        i16::MAX
    } else if rounded <= i16::MIN as f64 {
        i16::MIN
    } else {
        rounded as i16
    }
}

/// Converts a Q1.15 `i16` sample back to `f64` (FPU-free IEEE 754 bit assembly).
#[inline]
pub const fn q15_to_f64(x: i16) -> f64 {
    if x == 0 {
        return f64::from_bits(0);
    }
    let sign = if x < 0 { 1u64 << 63 } else { 0 };
    let m = (x as i32).unsigned_abs() as u64;
    let p = 63 - m.leading_zeros();
    let biased = (p as i32 - 15 + 1023) as u64;
    let frac = (m << (52 - p)) & 0x000F_FFFF_FFFF_FFFF;
    f64::from_bits(sign | (biased << 52) | frac)
}
