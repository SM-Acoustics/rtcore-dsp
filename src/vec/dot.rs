// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Real and split-complex dot products (scalar 4-way unrolled reference and `fearless_simd`).

#[cfg(feature = "simd")]
use crate::simd::Backend;
#[cfg(feature = "simd")]
use fearless_simd::{Level, Simd, dispatch, prelude::*};
#[cfg(feature = "simd")]
use fearless_simd_macros::simd;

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

#[cfg(all(feature = "f32", feature = "simd"))]
#[inline(always)]
fn dot_product_f32_vec<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    let mut acc0 = S::f32s::splat(simd, 0.0);
    let mut acc1 = S::f32s::splat(simd, 0.0);

    for (ac, bc) in a[..main_len]
        .chunks_exact(two_lanes)
        .zip(b[..main_len].chunks_exact(two_lanes))
    {
        let (a0, a1) = ac.split_at(lanes);
        let (b0, b1) = bc.split_at(lanes);
        acc0 = S::f32s::from_slice(simd, a0).mul_add(S::f32s::from_slice(simd, b0), acc0);
        acc1 = S::f32s::from_slice(simd, a1).mul_add(S::f32s::from_slice(simd, b1), acc1);
    }

    let mut i = main_len;
    if i + lanes <= n {
        let av = S::f32s::from_slice(simd, &a[i..i + lanes]);
        let bv = S::f32s::from_slice(simd, &b[i..i + lanes]);
        acc0 = av.mul_add(bv, acc0);
        i += lanes;
    }

    let mut sum = (acc0 + acc1).reduce_sum();
    for (&x, &y) in a[i..n].iter().zip(&b[i..n]) {
        sum += x * y;
    }
    sum
}

#[cfg(all(feature = "f32", feature = "simd"))]
#[simd]
fn dot_product_simd_impl<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    dot_product_f32_vec(simd, a, b)
}

/// Dispatched SIMD `f32` dot product using a pre-validated `fearless_simd::Level`.
#[cfg(all(feature = "f32", feature = "simd"))]
#[inline]
pub fn dot_product_simd(level: Level, a: &[f32], b: &[f32]) -> f32 {
    dispatch!(level, simd => dot_product_simd_impl(simd, a, b))
}

/// Dispatches `f32` dot product according to `backend` (scalar override or SIMD).
#[cfg(all(feature = "f32", feature = "simd"))]
#[inline]
pub fn dot_product_with(backend: Backend, a: &[f32], b: &[f32]) -> f32 {
    if backend.is_scalar() {
        dot_product_scalar(a, b)
    } else {
        dot_product_simd(backend.level(), a, b)
    }
}

#[cfg(all(feature = "f64", feature = "simd"))]
#[simd]
fn dot_product_f64_simd_impl<S: Simd>(simd: S, a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let lanes = S::f64s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    let mut acc0 = S::f64s::splat(simd, 0.0);
    let mut acc1 = S::f64s::splat(simd, 0.0);

    for (ac, bc) in a[..main_len]
        .chunks_exact(two_lanes)
        .zip(b[..main_len].chunks_exact(two_lanes))
    {
        let (a0, a1) = ac.split_at(lanes);
        let (b0, b1) = bc.split_at(lanes);
        acc0 = S::f64s::from_slice(simd, a0).mul_add(S::f64s::from_slice(simd, b0), acc0);
        acc1 = S::f64s::from_slice(simd, a1).mul_add(S::f64s::from_slice(simd, b1), acc1);
    }

    let mut i = main_len;
    if i + lanes <= n {
        let av = S::f64s::from_slice(simd, &a[i..i + lanes]);
        let bv = S::f64s::from_slice(simd, &b[i..i + lanes]);
        acc0 = av.mul_add(bv, acc0);
        i += lanes;
    }

    let mut sum = (acc0 + acc1).reduce_sum();
    for (&x, &y) in a[i..n].iter().zip(&b[i..n]) {
        sum += x * y;
    }
    sum
}

/// Dispatched SIMD `f64` dot product using a pre-validated `fearless_simd::Level`.
#[cfg(all(feature = "f64", feature = "simd"))]
#[inline]
pub fn dot_product_f64_simd(level: Level, a: &[f64], b: &[f64]) -> f64 {
    dispatch!(level, simd => dot_product_f64_simd_impl(simd, a, b))
}

#[cfg(all(feature = "f32", feature = "simd"))]
#[simd]
fn complex_dot_simd_impl<S: Simd>(
    simd: S,
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) -> (f32, f32) {
    let n = a_re.len().min(a_im.len()).min(b_re.len()).min(b_im.len());
    let lanes = S::f32s::LEN;
    let main_len = (n / lanes) * lanes;

    let mut acc_re = S::f32s::splat(simd, 0.0);
    let mut acc_im = S::f32s::splat(simd, 0.0);

    for (((ar_c, ai_c), br_c), bi_c) in a_re[..main_len]
        .chunks_exact(lanes)
        .zip(a_im[..main_len].chunks_exact(lanes))
        .zip(b_re[..main_len].chunks_exact(lanes))
        .zip(b_im[..main_len].chunks_exact(lanes))
    {
        let ar = S::f32s::from_slice(simd, ar_c);
        let ai = S::f32s::from_slice(simd, ai_c);
        let br = S::f32s::from_slice(simd, br_c);
        let bi = S::f32s::from_slice(simd, bi_c);
        acc_re += crate::mul_diff!(ar, br, ai, bi);
        acc_im = ar.mul_add(bi, ai.mul_add(br, acc_im));
    }

    let mut re = acc_re.reduce_sum();
    let mut im = acc_im.reduce_sum();
    for i in main_len..n {
        re += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        im += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
    (re, im)
}

/// Dispatched SIMD split-complex SoA dot product `sum (a_re + j*a_im) * (b_re + j*b_im)`.
#[cfg(all(feature = "f32", feature = "simd"))]
#[inline]
pub fn complex_dot_simd(
    level: Level,
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) -> (f32, f32) {
    dispatch!(level, simd => complex_dot_simd_impl(simd, a_re, a_im, b_re, b_im))
}

/// Dispatches split-complex SoA dot product according to `backend`.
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
        complex_dot_simd(backend.level(), a_re, a_im, b_re, b_im)
    }
}
