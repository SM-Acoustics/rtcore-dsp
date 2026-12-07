// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Block Floating Point (BFP) headroom normalization and spectrum quantization helpers.

use crate::fixed::round::{round_shift_even_i32, round_shift_even_i64};
use crate::fixed::words::{Words32, Words64};

/// Sentinel block exponent returned for an all-zero BFP spectrum.
pub const ZERO_SPECTRUM_EXP: i32 = i32::MIN;

/// Number of significant bits of `v` (`0` for `v == 0`).
#[inline(always)]
pub const fn bitlen32(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Number of significant bits of `v` (`0` for `v == 0`).
#[inline(always)]
pub const fn bitlen64(v: u64) -> u32 {
    64 - v.leading_zeros()
}

/// Returns the minimum right-shift `s >= 0` such that `peak >> s <= 32767`.
#[inline]
pub const fn excess_shift_i32(peak: u32) -> u32 {
    if peak <= 32767 {
        0
    } else {
        (32 - peak.leading_zeros()) - 15
    }
}

/// Minimum right shift `s >= 0` so that every value with `|v| <= or_abs` satisfies
/// `|shr_rne(v, s)| <= max_safe` (accounting for RNE `+1` round-up when `s > 0`).
#[inline(always)]
pub const fn headroom_shift_safe(or_abs: u32, max_safe: u32) -> u32 {
    if or_abs <= max_safe {
        return 0;
    }
    let mut s = 1u32;
    while (or_abs >> s) + 1 > max_safe {
        s += 1;
    }
    s
}

/// Entry shift `sh` (`> 0` left shift, `< 0` RNE right shift) maximizing mantissa bits while
/// guaranteeing `|scale_to_fit(v, sh)| <= max_safe` for all `|v| <= or_abs` (`or_abs > 0`).
#[inline(always)]
pub const fn entry_shift_safe(or_abs: u32, max_safe: u32) -> i32 {
    if or_abs > max_safe {
        -(headroom_shift_safe(or_abs, max_safe) as i32)
    } else {
        let mut sh = 0i32;
        while (or_abs << (sh as u32)) <= (max_safe >> 1) {
            sh += 1;
        }
        sh
    }
}

/// Scales `v` by `2^sh` (`sh >= 0`: exact left shift; `sh < 0`: convergent right shift).
#[inline(always)]
pub const fn scale_to_fit(v: i32, sh: i32) -> i32 {
    if sh >= 0 {
        v << sh
    } else {
        round_shift_even_i32(v, sh.unsigned_abs())
    }
}

/// `RNE(v * 2^sh)` saturated to `[min, max]` (`sh` of either sign), reporting saturation.
#[inline(always)]
pub const fn scale_rne_sat(v: i32, sh: i32, min: i64, max: i64) -> (i64, bool) {
    let r = if sh >= 0 {
        if v == 0 {
            0
        } else if sh >= 32 {
            if v > 0 { i64::MAX } else { i64::MIN }
        } else {
            (v as i64) << sh
        }
    } else if sh <= -40 {
        0
    } else {
        round_shift_even_i64(v as i64, sh.unsigned_abs())
    };
    if r > max {
        (max, true)
    } else if r < min {
        (min, true)
    } else {
        (r, false)
    }
}

/// Normalizes an `i32` complex buffer `(re[..n], im[..n])` in place so all values fit
/// inside `[-32767, +32767]` using convergent rounding, returning the right-shift applied.
#[inline]
pub fn bfp_downscale_i32_stage(re: &mut [i32], im: &mut [i32]) -> i8 {
    let mut peak = 0u32;
    for (&r, &i) in re.iter().zip(im.iter()) {
        let ar = r.unsigned_abs();
        let ai = i.unsigned_abs();
        if ar > peak {
            peak = ar;
        }
        if ai > peak {
            peak = ai;
        }
    }
    let shift = excess_shift_i32(peak);
    if shift > 0 {
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r = round_shift_even_i32(*r, shift);
            *i = round_shift_even_i32(*i, shift);
        }
    }
    shift as i8
}

/// Quantizes a finished forward spectrum (`X(k) = mant * 2^e`) to `i32` BFP storage with
/// `|out| <= 2^bits` (`bits <= 30`). Returns `s` with `X(k) ≈ out * 2^s`, or `ZERO_SPECTRUM_EXP`.
pub fn q31_spectrum_to_i32<B: Words32 + ?Sized>(
    buf: &B,
    n: usize,
    e: i32,
    bits: u32,
    out_re: &mut [i32],
    out_im: &mut [i32],
) -> i32 {
    let m = n / 2;
    let im0 = m + 1;
    let mut or_abs = 0u32;
    for k in 0..=m {
        or_abs |= buf.ld(k).unsigned_abs() | buf.ld(im0 + k).unsigned_abs();
    }
    if or_abs == 0 {
        out_re[..=m].fill(0);
        out_im[..=m].fill(0);
        return ZERO_SPECTRUM_EXP;
    }
    let sh = bits as i32 - bitlen32(or_abs) as i32;
    for k in 0..=m {
        out_re[k] = scale_to_fit(buf.ld(k), sh);
        out_im[k] = scale_to_fit(buf.ld(im0 + k), sh);
    }
    e - sh
}

/// Converts per-bin `i64` spectral accumulators in place into `i32` BFP mantissas bounded by
/// `2^limit_bits`, returning the resulting spectrum exponent (or `None` when all zero).
pub fn acc_i64_to_bfp_spectrum_in_place<B: Words64 + ?Sized>(
    ws: &mut B,
    bins: usize,
    acc_exp: i32,
    limit_bits: u32,
) -> Option<i32> {
    let mut or_abs = 0u64;
    for k in 0..2 * bins {
        or_abs |= ws.ld64(k).unsigned_abs();
    }
    if or_abs == 0 {
        return None;
    }
    let sh = limit_bits as i32 - bitlen64(or_abs) as i32;
    for k in 0..2 * bins {
        let v = ws.ld64(k);
        let scaled = if sh >= 0 {
            (v << sh) as i32
        } else {
            round_shift_even_i64(v, sh.unsigned_abs()) as i32
        };
        ws.st(k, scaled);
    }
    Some(acc_exp - sh)
}
