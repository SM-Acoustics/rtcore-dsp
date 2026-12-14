// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Real and split-complex dot products: scalar 4-way unrolled references and SIMD kernels
//! written once against the vendor-neutral port (`crate::simd::port`).

#[cfg(feature = "simd")]
use crate::simd::backend::Backend;
#[cfg(feature = "simd")]
use crate::simd::port::{FloatVec, Isa, Kernel};

/// Scalar 4-way unrolled `f32` dot product over two equal-length slices.
#[cfg(feature = "f32")]
#[inline]
pub fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += a0 * b0;
        acc1 += a1 * b1;
        acc2 += a2 * b2;
        acc3 += a3 * b3;
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

/// Scalar 4-way unrolled `f64` dot product over two equal-length slices.
#[cfg(feature = "f64")]
#[inline]
pub fn dot_product_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += a0 * b0;
        acc1 += a1 * b1;
        acc2 += a2 * b2;
        acc3 += a3 * b3;
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

/// Scalar split-complex SoA dot product `sum (a_re + j*a_im) * (b_re + j*b_im)`.
#[cfg(feature = "f32")]
#[inline]
pub fn complex_dot_scalar(a_re: &[f32], a_im: &[f32], b_re: &[f32], b_im: &[f32]) -> (f32, f32) {
    let n = a_re.len().min(a_im.len()).min(b_re.len()).min(b_im.len());
    let (mut re0, mut re1, mut im0, mut im1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut i = 0;
    while i + 2 <= n {
        re0 += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        im0 += a_re[i] * b_im[i] + a_im[i] * b_re[i];
        re1 += a_re[i + 1] * b_re[i + 1] - a_im[i + 1] * b_im[i + 1];
        im1 += a_re[i + 1] * b_im[i + 1] + a_im[i + 1] * b_re[i + 1];
        i += 2;
    }
    let mut re = re0 + re1;
    let mut im = im0 + im1;
    if i < n {
        re += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        im += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
    (re, im)
}

/// Two-accumulator dot product over native-width vectors. Blocks alternate between the two
/// accumulators, an odd last block goes to the first, and the short tail is scalar.
#[cfg(feature = "simd")]
#[inline(always)]
fn dot_vec<I: Isa, V: FloatVec<I>>(isa: I, mut a: &[V::Elem], mut b: &[V::Elem]) -> V::Elem {
    let zero = V::splat(isa, V::Elem::default());
    let (mut acc0, mut acc1) = (zero, zero);
    while let (Some((a0, ra)), Some((b0, rb))) = (V::split_load(isa, a), V::split_load(isa, b)) {
        acc0 = a0.mul_add(b0, acc0);
        (a, b) = (ra, rb);
        let (Some((a1, ra)), Some((b1, rb))) = (V::split_load(isa, a), V::split_load(isa, b))
        else {
            break;
        };
        acc1 = a1.mul_add(b1, acc1);
        (a, b) = (ra, rb);
    }
    let mut sum = (acc0 + acc1).reduce_sum();
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

#[cfg(all(feature = "f32", feature = "simd"))]
struct DotF32<'a> {
    a: &'a [f32],
    b: &'a [f32],
}

#[cfg(all(feature = "f32", feature = "simd"))]
impl Kernel for DotF32<'_> {
    type Output = f32;
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) -> f32 {
        dot_vec::<I, I::F32>(isa, self.a, self.b)
    }
}

#[cfg(all(feature = "f64", feature = "simd"))]
struct DotF64<'a> {
    a: &'a [f64],
    b: &'a [f64],
}

#[cfg(all(feature = "f64", feature = "simd"))]
impl Kernel for DotF64<'_> {
    type Output = f64;
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) -> f64 {
        dot_vec::<I, I::F64>(isa, self.a, self.b)
    }
}

/// SIMD `f32` dot product on `backend`'s instruction set (the portable fallback for
/// [`Backend::scalar`]). Pairs past the shorter slice are ignored.
#[cfg(all(feature = "f32", feature = "simd"))]
#[inline]
pub fn dot_product_simd(backend: Backend, a: &[f32], b: &[f32]) -> f32 {
    backend.dispatch(DotF32 { a, b })
}

/// `f32` dot product: the scalar reference for [`Backend::scalar`], SIMD otherwise.
#[cfg(all(feature = "f32", feature = "simd"))]
#[inline]
pub fn dot_product_with(backend: Backend, a: &[f32], b: &[f32]) -> f32 {
    if backend.is_scalar() {
        dot_product_scalar(a, b)
    } else {
        dot_product_simd(backend, a, b)
    }
}

/// SIMD `f64` dot product on `backend`'s instruction set (the portable fallback for
/// [`Backend::scalar`]). Pairs past the shorter slice are ignored.
#[cfg(all(feature = "f64", feature = "simd"))]
#[inline]
pub fn dot_product_f64_simd(backend: Backend, a: &[f64], b: &[f64]) -> f64 {
    backend.dispatch(DotF64 { a, b })
}

#[cfg(all(feature = "f32", feature = "simd"))]
struct ComplexDotF32<'a> {
    a_re: &'a [f32],
    a_im: &'a [f32],
    b_re: &'a [f32],
    b_im: &'a [f32],
}

#[cfg(all(feature = "f32", feature = "simd"))]
impl Kernel for ComplexDotF32<'_> {
    type Output = (f32, f32);
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) -> (f32, f32) {
        type V<I> = <I as Isa>::F32;
        let Self {
            mut a_re,
            mut a_im,
            mut b_re,
            mut b_im,
        } = self;
        let zero = V::<I>::splat(isa, 0.0);
        let (mut acc_re, mut acc_im) = (zero, zero);
        while let (Some((ar, rar)), Some((ai, rai)), Some((br, rbr)), Some((bi, rbi))) = (
            V::<I>::split_load(isa, a_re),
            V::<I>::split_load(isa, a_im),
            V::<I>::split_load(isa, b_re),
            V::<I>::split_load(isa, b_im),
        ) {
            acc_re += crate::mul_diff!(ar, br, ai, bi);
            acc_im = ar.mul_add(bi, ai.mul_add(br, acc_im));
            (a_re, a_im, b_re, b_im) = (rar, rai, rbr, rbi);
        }
        let mut re = acc_re.reduce_sum();
        let mut im = acc_im.reduce_sum();
        let tail = a_re.iter().zip(a_im).zip(b_re.iter().zip(b_im));
        for ((&ar, &ai), (&br, &bi)) in tail {
            re += ar * br - ai * bi;
            im += ar * bi + ai * br;
        }
        (re, im)
    }
}

/// SIMD split-complex SoA dot product `sum (a_re + j*a_im) * (b_re + j*b_im)` on `backend`'s
/// instruction set (the portable fallback for [`Backend::scalar`]).
#[cfg(all(feature = "f32", feature = "simd"))]
#[inline]
pub fn complex_dot_simd(
    backend: Backend,
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) -> (f32, f32) {
    backend.dispatch(ComplexDotF32 {
        a_re,
        a_im,
        b_re,
        b_im,
    })
}

/// Split-complex SoA dot product: the scalar reference for [`Backend::scalar`], SIMD otherwise.
#[cfg(all(feature = "f32", feature = "simd"))]
#[inline]
pub fn complex_dot_with(
    backend: Backend,
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) -> (f32, f32) {
    if backend.is_scalar() {
        complex_dot_scalar(a_re, a_im, b_re, b_im)
    } else {
        complex_dot_simd(backend, a_re, a_im, b_re, b_im)
    }
}
