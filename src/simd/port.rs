// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Vendor-neutral SIMD port: the only SIMD vocabulary that kernels in this ecosystem may use.
//!
//! The port follows the ports-and-adapters split. Kernels are written once, generic over
//! [`Isa`], against the curated operation set of [`FloatVec`]. One adapter, private to this
//! crate, implements the port on top of the current SIMD backend, so no backend type, trait
//! or level ever appears in a public signature here or downstream. Replacing the backend means
//! writing one new adapter; no kernel changes.
//!
//! Dispatch happens once, at the top: [`crate::simd::Backend::dispatch`] selects the
//! instruction set and calls [`Kernel::run`] with target features enabled. Everything the
//! kernel calls must be inlined into it (`#[inline(always)]`) or re-enter the target features
//! through [`Isa::vectorize`]; an out-of-line helper otherwise runs with baseline features.
//!
//! All traits here are sealed. New operations and new associated types can be added in a
//! minor release without breaking any caller, and no foreign type can implement them.
//!
//! Every operation is panic-free. Loads and stores either take exact arrays
//! ([`FloatVec::load`], [`FloatVec::store`]) or report a short slice without touching it
//! ([`FloatVec::split_load`] returns `None`, [`FloatVec::split_store`] hands the slice back
//! as `Err`).

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub(super) mod sealed {
    /// Prevents implementations outside this crate.
    pub trait Sealed {}
}

/// Scalar lane type of a floating-point vector: `f32` or `f64`. `Default` is `0.0`.
pub trait Real:
    sealed::Sealed
    + Copy
    + Debug
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
}

impl sealed::Sealed for f32 {}
impl sealed::Sealed for f64 {}
impl Real for f32 {}
impl Real for f64 {}

/// A floating-point SIMD vector of [`FloatVec::LANES`] lanes, tied to the instruction set `I`.
///
/// Arithmetic comes from the `core::ops` traits (`+ - * / -x` and the assigning forms). Lane
/// semantics follow IEEE 754 except where an operation says otherwise.
pub trait FloatVec<I: Isa>:
    sealed::Sealed
    + Copy
    + Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// Lane type.
    type Elem: Real;
    /// Exact array of [`FloatVec::LANES`] lanes (`[Self::Elem; LANES]`).
    type Array: Copy + Debug + AsRef<[Self::Elem]> + AsMut<[Self::Elem]>;
    /// Per-lane boolean result of a comparison, consumed by [`FloatVec::select`].
    type Mask: sealed::Sealed + Copy + Send + Sync + 'static;

    /// Number of lanes.
    const LANES: usize;

    /// All lanes set to `value`.
    fn splat(isa: I, value: Self::Elem) -> Self;
    /// Loads an exact array.
    fn load(isa: I, src: &Self::Array) -> Self;
    /// Stores into an exact array.
    fn store(self, dst: &mut Self::Array);
    /// Returns the lanes as an array.
    fn to_array(self) -> Self::Array;
    /// Loads the first [`FloatVec::LANES`] elements of `src` and returns the rest, or `None`
    /// when `src` is shorter than one vector.
    fn split_load(isa: I, src: &[Self::Elem]) -> Option<(Self, &[Self::Elem])>;
    /// Stores into the first [`FloatVec::LANES`] elements of `dst` and returns the rest as
    /// `Ok`. When `dst` is shorter than one vector nothing is written and `dst` comes back
    /// unchanged as `Err`, so a cursor loop can move its slice in and always get it back.
    fn split_store(self, dst: &mut [Self::Elem]) -> Result<&mut [Self::Elem], &mut [Self::Elem]>;

    /// `self * a + b`, fused where the instruction set has FMA (one or two roundings).
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `self * a - b`, fused where the instruction set has FMA (one or two roundings).
    fn mul_sub(self, a: Self, b: Self) -> Self;
    /// Lane-wise minimum. If either lane is NaN, which operand is returned is unspecified.
    fn min(self, rhs: Self) -> Self;
    /// Lane-wise maximum. If either lane is NaN, which operand is returned is unspecified.
    fn max(self, rhs: Self) -> Self;
    /// Absolute value (clears the sign bit).
    fn abs(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Rounds to the nearest integer, ties away from zero (emulated outside AArch64).
    fn round(self) -> Self;
    /// Rounds to the nearest integer, ties to even (one instruction on every SIMD target).
    fn round_ties_even(self) -> Self;
    /// Rounds towards negative infinity.
    fn floor(self) -> Self;
    /// Sum of all lanes, pairwise: each lane is rounded at most `log2(LANES)` times.
    fn reduce_sum(self) -> Self::Elem;

    /// `[a0, b0, a1, b1, ...]` from the low halves of `self` and `rhs`.
    fn zip_low(self, rhs: Self) -> Self;
    /// `[a(n/2), b(n/2), ...]` from the high halves of `self` and `rhs`.
    fn zip_high(self, rhs: Self) -> Self;
    /// Even lanes of `self` followed by even lanes of `rhs`.
    fn unzip_low(self, rhs: Self) -> Self;
    /// Odd lanes of `self` followed by odd lanes of `rhs`.
    fn unzip_high(self, rhs: Self) -> Self;
    /// `(zip_low, zip_high)` in one step; the inverse of [`FloatVec::deinterleave`].
    fn interleave(self, rhs: Self) -> (Self, Self);
    /// `(unzip_low, unzip_high)` in one step; the inverse of [`FloatVec::interleave`].
    fn deinterleave(self, rhs: Self) -> (Self, Self);
    /// Lanes in reverse order.
    fn reverse(self) -> Self;
    /// Lanes `SHIFT .. SHIFT + LANES` of the concatenation `[self, rhs]`. `SHIFT` must not
    /// exceed [`FloatVec::LANES`]; a larger value is rejected at compile time by the backend.
    fn slide<const SHIFT: usize>(self, rhs: Self) -> Self;

    /// Lane-wise `self < rhs`.
    fn simd_lt(self, rhs: Self) -> Self::Mask;
    /// Lane-wise `self <= rhs`.
    fn simd_le(self, rhs: Self) -> Self::Mask;
    /// Lane-wise `self > rhs`.
    fn simd_gt(self, rhs: Self) -> Self::Mask;
    /// Lane-wise `self >= rhs`.
    fn simd_ge(self, rhs: Self) -> Self::Mask;
    /// Lane-wise `self == rhs`.
    fn simd_eq(self, rhs: Self) -> Self::Mask;
    /// Lane-wise `if mask { if_true } else { if_false }`.
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self;
}

/// An instruction set selected at run time, carried as a zero-sized proof that its features
/// are present.
///
/// `F32` and `F64` have the native width of the instruction set (for example 8 `f32` lanes on
/// AVX2, 4 on NEON). The fixed-width types exist on every instruction set; where the hardware
/// is narrower they are emulated with several registers, so code written for `F32x8` runs, and
/// gives bit-identical results, everywhere.
pub trait Isa: sealed::Sealed + Copy + Debug + Send + Sync + 'static {
    /// Native-width `f32` vector.
    type F32: FloatVec<Self, Elem = f32>;
    /// Native-width `f64` vector.
    type F64: FloatVec<Self, Elem = f64>;
    /// 4 × `f32`.
    type F32x4: FloatVec<Self, Elem = f32, Array = [f32; 4]>;
    /// 8 × `f32`.
    type F32x8: FloatVec<Self, Elem = f32, Array = [f32; 8]>;
    /// 16 × `f32`.
    type F32x16: FloatVec<Self, Elem = f32, Array = [f32; 16]>;
    /// 2 × `f64`.
    type F64x2: FloatVec<Self, Elem = f64, Array = [f64; 2]>;
    /// 4 × `f64`.
    type F64x4: FloatVec<Self, Elem = f64, Array = [f64; 4]>;
    /// 8 × `f64`.
    type F64x8: FloatVec<Self, Elem = f64, Array = [f64; 8]>;

    /// Runs `f` with this instruction set's target features enabled. Use it to call a helper
    /// that is too large to inline into the kernel.
    fn vectorize<R>(self, f: impl FnOnce() -> R) -> R;

    /// `[lo, hi]` as one 8-lane vector.
    fn combine_f32x4(self, lo: Self::F32x4, hi: Self::F32x4) -> Self::F32x8;
    /// `[lo, hi]` as one 16-lane vector.
    fn combine_f32x8(self, lo: Self::F32x8, hi: Self::F32x8) -> Self::F32x16;
    /// `(low half, high half)`.
    fn split_f32x8(self, v: Self::F32x8) -> (Self::F32x4, Self::F32x4);
    /// `(low half, high half)`.
    fn split_f32x16(self, v: Self::F32x16) -> (Self::F32x8, Self::F32x8);
    /// `[lo, hi]` as one 4-lane vector.
    fn combine_f64x2(self, lo: Self::F64x2, hi: Self::F64x2) -> Self::F64x4;
    /// `[lo, hi]` as one 8-lane vector.
    fn combine_f64x4(self, lo: Self::F64x4, hi: Self::F64x4) -> Self::F64x8;
    /// `(low half, high half)`.
    fn split_f64x4(self, v: Self::F64x4) -> (Self::F64x2, Self::F64x2);
    /// `(low half, high half)`.
    fn split_f64x8(self, v: Self::F64x8) -> (Self::F64x4, Self::F64x4);
}

/// A SIMD kernel: code written once against [`Isa`] and run by
/// [`crate::simd::Backend::dispatch`] on the selected instruction set.
///
/// `run` executes with the instruction set's target features enabled, so mark it
/// `#[inline(always)]` and keep every callee inlined or behind [`Isa::vectorize`].
pub trait Kernel {
    /// Value returned by the kernel.
    type Output;
    /// Runs the kernel on `isa`.
    fn run<I: Isa>(self, isa: I) -> Self::Output;
}
