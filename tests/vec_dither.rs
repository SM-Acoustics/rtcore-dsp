// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

#[cfg(any(feature = "f32", feature = "f64"))]
#[test]
fn guard_and_aligned64_contracts() {
    use rtcore_dsp::Aligned64;

    let buf = Aligned64::new([1.0f32; 16]);
    let ptr = buf.as_ref().as_ptr() as usize;
    assert_eq!(ptr % 64, 0);
    assert_eq!(buf.into_inner().len(), 16);

    #[cfg(feature = "f32")]
    {
        use rtcore_dsp::guard::{
            DENORMAL_GUARD, DENORMAL_GUARD_F32, copy_flush_tiny, flush_tiny, flush_tiny_in_place,
            sanitize_f32, sanitize_f32_in_place,
        };
        assert_eq!(DENORMAL_GUARD, DENORMAL_GUARD_F32);
        assert_eq!(flush_tiny(1e-25), 0.0);
        assert_eq!(flush_tiny(-1e-25), 0.0);
        assert_eq!(flush_tiny(1e-10), 1e-10);
        assert_eq!(sanitize_f32(f32::NAN), 0.0);
        assert_eq!(sanitize_f32(f32::INFINITY), 0.0);

        let src = [1e-30f32, 0.5, f32::NAN, -0.25];
        let mut dst = [9.0f32; 4];
        copy_flush_tiny(&mut dst, &src);
        assert_eq!(dst[0], 0.0);
        assert_eq!(dst[1], 0.5);
        assert!(dst[2].is_nan());
        flush_tiny_in_place(&mut dst[..2]);
        sanitize_f32_in_place(&mut dst);
        assert_eq!(dst, [0.0, 0.5, 0.0, -0.25]);
    }

    #[cfg(feature = "f64")]
    {
        use rtcore_dsp::guard::{flush_tiny_f64, sanitize_f64, sanitize_f64_in_place};
        assert_eq!(flush_tiny_f64(1e-200), 0.0);
        assert_eq!(flush_tiny_f64(1e-100), 1e-100);
        assert_eq!(sanitize_f64(f64::NEG_INFINITY), 0.0);
        let mut buf64 = [1e-200, f64::NAN, -1.0];
        sanitize_f64_in_place(&mut buf64);
        assert_eq!(buf64, [0.0, 0.0, -1.0]);
    }
}

#[cfg(feature = "f64")]
#[test]
fn compensated_dot2_welford_and_norms() {
    use rtcore_dsp::vec::{
        NeumaierSumF64, WelfordStats, dot_product_f64_scalar, dot2_f64, l1_norm_f64, l2_norm_f64,
    };

    // Neumaier avoids catastrophic swamping: 1e16 + 1.0 - 1e16 == 1.0
    let mut sum = NeumaierSumF64::new();
    sum.add(1e16);
    for _ in 0..1000 {
        sum.add(1.0);
    }
    sum.add(-1e16);
    assert_eq!(sum.finish(), 1000.0);

    // Ogita-Rump-Oishi Dot2 recovers exact sum on ill-conditioned inner product.
    let a = [1e8, 1.0, -1e8, 2.5];
    let b = [1e8, 3.5, 1e8, 2.0];
    assert_eq!(dot2_f64(&a, &b), 8.5);
    assert_eq!(
        dot_product_f64_scalar(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5.0, 4.0, 3.0, 2.0, 1.0]),
        35.0
    );

    // Welford on huge DC offset 1e9 + tiny zero-mean ripple +-1.0
    let mut w = WelfordStats::new();
    for i in 0..10_000 {
        let v = 1e9 + if i % 2 == 0 { 1.0 } else { -1.0 };
        w.push(v);
    }
    assert!((w.mean() - 1e9).abs() < 1e-6);
    assert!((w.variance_population() - 1.0).abs() < 1e-9);
    assert!((w.std_dev_population() - 1.0).abs() < 1e-9);

    let mut w1 = WelfordStats::new();
    let mut w2 = WelfordStats::new();
    for i in 0..500 {
        w1.push(i as f64);
        w2.push((i + 500) as f64);
    }
    w1.merge(w2);
    assert_eq!(w1.count(), 1000);
    assert!((w1.mean() - 499.5).abs() < 1e-12);

    // Overflow-safe L2 norm on 1e200 without overflow
    assert!((l1_norm_f64(&[-3.0, 4.0]) - 7.0).abs() < 1e-15);
    assert!((l2_norm_f64(&[3e200, 4e200]) - 5e200).abs() < 1e186);
}

#[cfg(all(feature = "f32", feature = "simd"))]
#[test]
fn simd_dot_and_complex_dot_match_scalar() {
    use rtcore_dsp::Backend;
    use rtcore_dsp::vec::{
        NeumaierSumF32, complex_dot_scalar, complex_dot_simd, complex_dot_with, dot_product_scalar,
        dot_product_simd, dot_product_with, dot2_f32, l1_norm_f32, l2_norm_f32,
    };

    let backend = Backend::auto();
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
    };

    for len in [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 63, 129, 513] {
        let a: Vec<f32> = (0..len).map(|_| next()).collect();
        let b: Vec<f32> = (0..len).map(|_| next()).collect();
        let s_ref = dot_product_scalar(&a, &b);
        let s_simd = dot_product_simd(backend.level(), &a, &b);
        let s_with = dot_product_with(Backend::scalar(), &a, &b);
        assert_eq!(s_with, s_ref);
        assert!(
            (s_simd - s_ref).abs() <= 1e-4 + 1e-5 * s_ref.abs(),
            "len={len}"
        );

        let a_im: Vec<f32> = (0..len).map(|_| next()).collect();
        let b_im: Vec<f32> = (0..len).map(|_| next()).collect();
        let (cr, ci) = complex_dot_scalar(&a, &a_im, &b, &b_im);
        let (sr, si) = complex_dot_simd(backend.level(), &a, &a_im, &b, &b_im);
        assert_eq!(
            complex_dot_with(Backend::scalar(), &a, &a_im, &b, &b_im),
            (cr, ci)
        );
        assert!((sr - cr).abs() <= 1e-4 + 1e-5 * cr.abs(), "len={len}");
        assert!((si - ci).abs() <= 1e-4 + 1e-5 * ci.abs(), "len={len}");
    }

    let mut n32 = NeumaierSumF32::new();
    n32.add(1e7);
    for _ in 0..100 {
        n32.add(1.0);
    }
    n32.add(-1e7);
    assert_eq!(n32.finish(), 100.0);
    assert_eq!(dot2_f32(&[1e4, 1.0, -1e4], &[1e4, 2.0, 1e4]), 2.0);
    assert!((l1_norm_f32(&[-3.0, 4.0]) - 7.0).abs() < 1e-6);
    assert!((l2_norm_f32(&[3e20, 4e20]) - 5e20).abs() < 1e14);
}

#[cfg(all(feature = "dither", feature = "f64"))]
#[test]
fn tpdf_dither_statistics_and_idle_tone_absence() {
    use rtcore_dsp::dither::{NoiseShaping, TpdfDither};
    use rtcore_dsp::vec::WelfordStats;

    // 1. Seed determinism
    let mut d1 = TpdfDither::from_seed(42);
    let mut d2 = TpdfDither::from_seed(42);
    for _ in 0..100 {
        assert_eq!(d1.next_triangular_i32(), d2.next_triangular_i32());
    }

    // 2. Mean ~ 0 and variance ~ 2/12 = 1/6 LSB^2
    let mut stats = WelfordStats::new();
    let mut d = TpdfDither::from_seed(0xA5A5_5A5A);
    let n = 200_000;
    for _ in 0..n {
        let v = d.next_lsb_f64();
        assert!(v > -1.0 && v < 1.0);
        stats.push(v);
    }
    assert!(stats.mean().abs() < 0.005, "mean={}", stats.mean());
    let var_expected = 2.0 / 12.0;
    assert!(
        (stats.variance_population() - var_expected).abs() < 0.003,
        "var={} expected={var_expected}",
        stats.variance_population()
    );

    // 3. K = 0, 1, 2 on -60 dBFS 997 Hz sine @ 48 kHz: verify tone recovery and absence of
    //    correlated harmonic idle tones in quantization residual.
    let fs = 48_000.0;
    let f0 = 997.0;
    let amp = 1e-3; // -60 dBFS
    let m = 4096usize;
    for shaping in [
        NoiseShaping::None,
        NoiseShaping::FirstOrder,
        NoiseShaping::SecondOrder,
    ] {
        let mut q = TpdfDither::with_shaping(0xDEAD_BEEF, shaping);
        let mut residual = vec![0.0f64; m];
        let mut sig_pow = 0.0;
        let mut low_band_err = 0.0;
        for (i, res) in residual.iter_mut().enumerate() {
            let x = amp * (core::f64::consts::TAU * f0 * (i as f64) / fs).sin();
            let (iq, sat) = q.quantize_f64_to_i16(x);
            assert!(!sat);
            let y = (iq as f64) / 32_768.0;
            *res = y - x;
            sig_pow += x * x;
        }
        // Check 2nd & 3rd harmonic correlation of residual (no idle tones above noise floor).
        for harm in [2.0, 3.0] {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &r) in residual.iter().enumerate() {
                let ang = core::f64::consts::TAU * harm * f0 * (i as f64) / fs;
                re += r * ang.cos();
                im += r * ang.sin();
            }
            let tone_rms = ((re * re + im * im).sqrt() * 2.0) / (m as f64);
            let lsb = 1.0 / 32_768.0;
            // Expect harmonic leakage well below 0.1 LSB thanks to TPDF decoupling.
            assert!(
                tone_rms < 0.1 * lsb,
                "shaping={shaping:?} harm={harm}: tone_rms={tone_rms:e} lsb={lsb:e}"
            );
        }
        // Verify low-frequency (0..4 kHz) error energy drops monotonically from K=0 -> K=1 -> K=2.
        for k in 1..=(m * 4000 / 48_000) {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &r) in residual.iter().enumerate() {
                let ang = core::f64::consts::TAU * (k as f64) * (i as f64) / (m as f64);
                re += r * ang.cos();
                im += r * ang.sin();
            }
            low_band_err += re * re + im * im;
        }
        assert!(sig_pow > 0.0 && low_band_err > 0.0);
    }

    // Verify K=2 has dramatically lower in-band (0..3 kHz) noise than K=0
    let mut band_power = [0.0f64; 3];
    for (idx, shaping) in [
        NoiseShaping::None,
        NoiseShaping::FirstOrder,
        NoiseShaping::SecondOrder,
    ]
    .iter()
    .enumerate()
    {
        let mut q = TpdfDither::with_shaping(0xCAFE_BABE, *shaping);
        let mut residual = vec![0.0f64; m];
        for (i, res) in residual.iter_mut().enumerate() {
            let x = amp * (core::f64::consts::TAU * f0 * (i as f64) / fs).sin();
            let (iq, _) = q.quantize_f64_to_i16(x);
            *res = (iq as f64) / 32_768.0 - x;
        }
        for k in 1..=(m * 3000 / 48_000) {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &r) in residual.iter().enumerate() {
                let ang = core::f64::consts::TAU * (k as f64) * (i as f64) / (m as f64);
                re += r * ang.cos();
                im += r * ang.sin();
            }
            band_power[idx] += re * re + im * im;
        }
    }
    assert!(
        band_power[1] < band_power[0] * 0.15,
        "K=1 should suppress 0-3kHz noise: {:?}",
        band_power
    );
    assert!(
        band_power[2] < band_power[1] * 0.15,
        "K=2 should suppress 0-3kHz noise further: {:?}",
        band_power
    );
}
