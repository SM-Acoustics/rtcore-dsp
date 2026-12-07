// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Elementary and special functions in [`Double64`] precision (`sin_cos`, `exp`, `ln`, `bessel_i0`)
//! for high-dynamic-range window generation (`rtwin`) and twiddle synthesis (`rtfft`).

use super::Double64;

/// Evaluates a polynomial `c[0] + c[1]*x + ...` via Horner's scheme in [`Double64`] precision.
#[inline]
pub fn horner(x: Double64, coeffs: &[Double64]) -> Double64 {
    let mut acc = Double64::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}
