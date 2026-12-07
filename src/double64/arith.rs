// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Basic arithmetic (`Add`, `Sub`, `Mul`, `Div`) for [`Double64`] following
//! Joldes, Muller & Popescu (2017) and Hida, Li & Bailey (2001).

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::Double64;
use super::eft::{quick_two_sum, two_prod, two_sum};

impl Neg for Double64 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self::neg(self)
    }
}

impl Add for Double64 {
    type Output = Self;

    /// Accurate double-word addition (`AccurateDWPlusDW`, error `<= 3u^2 + 13u^3`).
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (sh, sl) = two_sum(self.hi, rhs.hi);
        let (th, tl) = two_sum(self.lo, rhs.lo);
        let c = sl + th;
        let (vh, vl) = quick_two_sum(sh, c);
        let w = tl + vl;
        let (zh, zl) = quick_two_sum(vh, w);
        Self { hi: zh, lo: zl }
    }
}

impl Sub for Double64 {
    type Output = Self;

    /// Accurate double-word subtraction (`self - rhs`).
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Add::add(self, rhs.neg())
    }
}

impl Mul for Double64 {
    type Output = Self;

    /// Double-word multiplication (`DWMultDW`).
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let (ch, cl1) = two_prod(self.hi, rhs.hi);
        let cl2 = self.hi * rhs.lo + self.lo * rhs.hi;
        let (zh, zl) = quick_two_sum(ch, cl1 + cl2);
        Self { hi: zh, lo: zl }
    }
}

impl Div for Double64 {
    type Output = Self;

    /// Double-word division (`DWDivDW`) via three-term compensated refinement.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if !self.hi.is_finite() || !rhs.hi.is_finite() || rhs.hi == 0.0 {
            return Self::from_f64(self.hi / rhs.hi);
        }
        let q1 = self.hi / rhs.hi;
        if q1 == 0.0 {
            return Self::from_f64(q1);
        }
        let r = self - (rhs * Self::from_f64(q1));
        let q2 = r.hi / rhs.hi;
        let r2 = r - (rhs * Self::from_f64(q2));
        let q3 = r2.hi / rhs.hi;
        let (s, e) = quick_two_sum(q1, q2);
        Self::from_raw(s, e) + Self::from_f64(q3)
    }
}

impl AddAssign for Double64 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Double64 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for Double64 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for Double64 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}
