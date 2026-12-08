// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Standalone zero-allocation real-time harness (`harness = false`) with positive control.

#![cfg(all(
    feature = "f32",
    feature = "f64",
    feature = "double64",
    feature = "q31",
    feature = "q15",
    feature = "dither",
    feature = "simd"
))]

use core::alloc::{GlobalAlloc, Layout};
use core::hint::black_box;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() {
    // 1. Positive control: prove the counter actually catches heap allocations.
    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let probe = black_box(Box::new(42u64));
    drop(probe);
    TRACKING.store(false, Ordering::SeqCst);
    assert!(
        ALLOCS.load(Ordering::SeqCst) >= 2,
        "positive control failed: GlobalAlloc hook did not observe Box alloc/dealloc"
    );

    // 2. Real-time zero-allocation proof across all 5 numeric domains.
    let backend = rtcore_dsp::Backend::auto();
    let a = [0.25f32; 128];
    let b = [-0.5f32; 128];
    let mut buf = [1e-30f32; 64];
    let mut dither = rtcore_dsp::dither::TpdfDither::with_shaping(
        0x1234_5678,
        rtcore_dsp::dither::tpdf::NoiseShaping::SecondOrder,
    );

    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    // f32 guard + SIMD dot
    rtcore_dsp::guard::flush_tiny_in_place(&mut buf);
    let _ = black_box(rtcore_dsp::vec::dot::dot_product_with(backend, &a, &b));

    // Double64 severe cancellation + elementary ops
    let x = rtcore_dsp::Double64::from_f64(black_box(1.0));
    let tiny = rtcore_dsp::Double64::from_f64(black_box(2.0f64.powi(-80)));
    let _ = black_box(((x + tiny) - x).sin_cos());
    let _ = black_box(rtcore_dsp::double64::elem::bessel_i0(
        rtcore_dsp::Double64::from_f64(12.0),
    ));

    // Fixed-point Q1.31 & Q1.15 + numconv
    let q31 = black_box(rtcore_dsp::fixed::q31::f64_to_q31(0.5));
    let _ = black_box(rtcore_dsp::fixed::q31::mul_q31(q31, q31));
    let q15 = black_box(rtcore_dsp::fixed::q15::f32_to_q15(0.25));
    let _ = black_box(rtcore_dsp::fixed::q15::mul_q15(q15, q15));
    let _ = black_box(rtcore_dsp::numconv::Decimal::parse(b"-0.125e-1"));

    // Compensated sum + TPDF dither
    let mut ns = rtcore_dsp::vec::compensated::NeumaierSumF64::new();
    ns.add(1.0);
    ns.add(1e-16);
    let _ = black_box(ns.finish());
    let _ = black_box(dither.quantize_f64_to_i16(0.125));

    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "rtcore-dsp performed {count} heap operations in RT path"
    );
    println!("rtcore-dsp no_alloc_rt: PASS (0 allocations; positive control verified)");
}
