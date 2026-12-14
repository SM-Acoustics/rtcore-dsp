// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! The one adapter of the SIMD port, built on `fearless_simd`.
//!
//! Everything here is private to the crate: the port's traits are the public surface, and the
//! types below only ever reach callers as `I::F32x4`, `I::Mask` and so on. Each wrapper is a
//! `#[repr(transparent)]` newtype whose methods forward with `#[inline(always)]`, so the port
//! costs nothing after inlining.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use fearless_simd::{Level, Select, Simd, SimdFloat, f32x4, f32x8, f32x16, f64x2, f64x4, f64x8};

use super::port::{FloatVec, Isa, Kernel, Real, sealed::Sealed};

/// Runs `kernel` once on the instruction set behind `level`, with its target features enabled.
#[inline]
pub(super) fn dispatch<K: Kernel>(level: Level, kernel: K) -> K::Output {
    fearless_simd::dispatch!(level, simd => kernel.run(Fearless(simd)))
}

/// [`Isa`] implemented by a `fearless_simd` token.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fearless<S: Simd>(S);

/// [`FloatVec`] implemented by a `fearless_simd` float vector.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub(super) struct Vector<T>(T);

/// Comparison mask of a [`Vector`].
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct LaneMask<M>(M);

impl<S: Simd> Sealed for Fearless<S> {}
impl<T> Sealed for Vector<T> {}
impl<M> Sealed for LaneMask<M> {}

macro_rules! forward_binary {
    ($($op:ident :: $f:ident, $assign:ident :: $fa:ident;)*) => {$(
        impl<T: $op<Output = T>> $op for Vector<T> {
            type Output = Self;
            #[inline(always)]
            fn $f(self, rhs: Self) -> Self {
                Self(self.0.$f(rhs.0))
            }
        }
        impl<T: $assign> $assign for Vector<T> {
            #[inline(always)]
            fn $fa(&mut self, rhs: Self) {
                self.0.$fa(rhs.0);
            }
        }
    )*};
}

forward_binary! {
    Add::add, AddAssign::add_assign;
    Sub::sub, SubAssign::sub_assign;
    Mul::mul, MulAssign::mul_assign;
    Div::div, DivAssign::div_assign;
}

impl<T: Neg<Output = T>> Neg for Vector<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl<S, T> FloatVec<Fearless<S>> for Vector<T>
where
    S: Simd,
    T: SimdFloat<S>,
    T::Element: Real,
{
    type Elem = T::Element;
    type Array = T::Array;
    type Mask = LaneMask<T::Mask>;

    const LANES: usize = T::LEN;

    #[inline(always)]
    fn splat(isa: Fearless<S>, value: Self::Elem) -> Self {
        Self(T::splat(isa.0, value))
    }

    #[inline(always)]
    fn load(isa: Fearless<S>, src: &Self::Array) -> Self {
        Self(T::load_array_ref(isa.0, src))
    }

    #[inline(always)]
    fn store(self, dst: &mut Self::Array) {
        self.0.store_array(dst);
    }

    #[inline(always)]
    fn to_array(self) -> Self::Array {
        self.0.to_array()
    }

    #[inline(always)]
    fn split_load(isa: Fearless<S>, src: &[Self::Elem]) -> Option<(Self, &[Self::Elem])> {
        let (head, rest) = src.split_at_checked(T::LEN)?;
        // `head.len() == T::LEN`, so the backend's length check folds away.
        Some((Self(T::from_slice(isa.0, head)), rest))
    }

    #[inline(always)]
    fn split_store(self, dst: &mut [Self::Elem]) -> Result<&mut [Self::Elem], &mut [Self::Elem]> {
        if dst.len() < T::LEN {
            return Err(dst);
        }
        // `dst.len() >= T::LEN` was just checked, so neither the split nor the backend's
        // length check keeps a panic edge.
        let (head, rest) = dst.split_at_mut(T::LEN);
        self.0.store_slice(head);
        Ok(rest)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self(self.0.mul_add(a.0, b.0))
    }

    #[inline(always)]
    fn mul_sub(self, a: Self, b: Self) -> Self {
        Self(self.0.mul_sub(a.0, b.0))
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        Self(self.0.min(rhs.0))
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        Self(self.0.max(rhs.0))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }

    #[inline(always)]
    fn round(self) -> Self {
        Self(self.0.round())
    }

    #[inline(always)]
    fn round_ties_even(self) -> Self {
        Self(self.0.round_ties_even())
    }

    #[inline(always)]
    fn floor(self) -> Self {
        Self(self.0.floor())
    }

    #[inline(always)]
    fn reduce_sum(self) -> Self::Elem {
        self.0.reduce_sum()
    }

    #[inline(always)]
    fn zip_low(self, rhs: Self) -> Self {
        Self(self.0.zip_low(rhs.0))
    }

    #[inline(always)]
    fn zip_high(self, rhs: Self) -> Self {
        Self(self.0.zip_high(rhs.0))
    }

    #[inline(always)]
    fn unzip_low(self, rhs: Self) -> Self {
        Self(self.0.unzip_low(rhs.0))
    }

    #[inline(always)]
    fn unzip_high(self, rhs: Self) -> Self {
        Self(self.0.unzip_high(rhs.0))
    }

    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        let (lo, hi) = self.0.interleave(rhs.0);
        (Self(lo), Self(hi))
    }

    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        let (even, odd) = self.0.deinterleave(rhs.0);
        (Self(even), Self(odd))
    }

    #[inline(always)]
    fn reverse(self) -> Self {
        Self(self.0.reverse())
    }

    #[inline(always)]
    fn slide<const SHIFT: usize>(self, rhs: Self) -> Self {
        Self(self.0.slide::<SHIFT>(rhs.0))
    }

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        LaneMask(self.0.simd_lt(rhs.0))
    }

    #[inline(always)]
    fn simd_le(self, rhs: Self) -> Self::Mask {
        LaneMask(self.0.simd_le(rhs.0))
    }

    #[inline(always)]
    fn simd_gt(self, rhs: Self) -> Self::Mask {
        LaneMask(self.0.simd_gt(rhs.0))
    }

    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        LaneMask(self.0.simd_ge(rhs.0))
    }

    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        LaneMask(self.0.simd_eq(rhs.0))
    }

    #[inline(always)]
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self {
        Self(mask.0.select(if_true.0, if_false.0))
    }
}

impl<S: Simd> Isa for Fearless<S> {
    type F32 = Vector<S::f32s>;
    type F64 = Vector<S::f64s>;
    type F32x4 = Vector<f32x4<S>>;
    type F32x8 = Vector<f32x8<S>>;
    type F32x16 = Vector<f32x16<S>>;
    type F64x2 = Vector<f64x2<S>>;
    type F64x4 = Vector<f64x4<S>>;
    type F64x8 = Vector<f64x8<S>>;

    #[inline(always)]
    fn vectorize<R>(self, f: impl FnOnce() -> R) -> R {
        self.0.vectorize(f)
    }

    #[inline(always)]
    fn combine_f32x4(self, lo: Self::F32x4, hi: Self::F32x4) -> Self::F32x8 {
        Vector(self.0.combine_f32x4(lo.0, hi.0))
    }

    #[inline(always)]
    fn combine_f32x8(self, lo: Self::F32x8, hi: Self::F32x8) -> Self::F32x16 {
        Vector(self.0.combine_f32x8(lo.0, hi.0))
    }

    #[inline(always)]
    fn split_f32x8(self, v: Self::F32x8) -> (Self::F32x4, Self::F32x4) {
        let (lo, hi) = self.0.split_f32x8(v.0);
        (Vector(lo), Vector(hi))
    }

    #[inline(always)]
    fn split_f32x16(self, v: Self::F32x16) -> (Self::F32x8, Self::F32x8) {
        let (lo, hi) = self.0.split_f32x16(v.0);
        (Vector(lo), Vector(hi))
    }

    #[inline(always)]
    fn combine_f64x2(self, lo: Self::F64x2, hi: Self::F64x2) -> Self::F64x4 {
        Vector(self.0.combine_f64x2(lo.0, hi.0))
    }

    #[inline(always)]
    fn combine_f64x4(self, lo: Self::F64x4, hi: Self::F64x4) -> Self::F64x8 {
        Vector(self.0.combine_f64x4(lo.0, hi.0))
    }

    #[inline(always)]
    fn split_f64x4(self, v: Self::F64x4) -> (Self::F64x2, Self::F64x2) {
        let (lo, hi) = self.0.split_f64x4(v.0);
        (Vector(lo), Vector(hi))
    }

    #[inline(always)]
    fn split_f64x8(self, v: Self::F64x8) -> (Self::F64x4, Self::F64x4) {
        let (lo, hi) = self.0.split_f64x8(v.0);
        (Vector(lo), Vector(hi))
    }
}
