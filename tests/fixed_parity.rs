// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(feature = "q31", feature = "q15"))]

use rtcore_dsp::fixed::bfp::{
    ZERO_SPECTRUM_EXP, acc_i64_to_bfp_spectrum_in_place, bfp_downscale_i32_stage,
    bfp_normalize_acc_i64_to_q15, bit_reverse, entry_shift_safe, excess_shift_i32, headroom_shift,
    headroom_shift_safe, q31_spectrum_to_i32, q31_spectrum_to_q15, scale_rne_sat, scale_to_fit,
    shr_rne,
};
use rtcore_dsp::fixed::{
    Words32, Words64, load_i32_from_i16, load_i64_from_i16, round_shift_even_i32,
    round_shift_even_i64, store_i32_to_i16, store_i64_to_i16,
};

#[test]
fn round_shift_even_is_unbiased_and_overflow_free() {
    assert_eq!(round_shift_even_i32(1, 1), 0);
    assert_eq!(round_shift_even_i32(3, 1), 2);
    assert_eq!(round_shift_even_i32(-1, 1), 0);
    assert_eq!(round_shift_even_i32(-3, 1), -2);
    assert_eq!(round_shift_even_i32(i32::MAX, 1), 1 << 30);
    assert_eq!(round_shift_even_i32(i32::MIN, 1), -(1 << 30));
    assert_eq!(round_shift_even_i64(i64::MAX, 31), (1i64 << 32) - 1 + 1);
    assert_eq!(round_shift_even_i64(i64::MIN, 31), -(1i64 << 32));
    assert_eq!(shr_rne(5, 0), 5);
    assert_eq!(shr_rne(5, 1), 2);
}

#[test]
fn words_pack_and_bfp_helpers_match_reference() {
    let mut w16 = [0i16; 16];
    store_i32_to_i16(&mut w16, 0, -0x1234_5678);
    assert_eq!(load_i32_from_i16(&w16, 0), -0x1234_5678);
    store_i64_to_i16(&mut w16, 4, -0x0123_4567_89AB_CDEF);
    assert_eq!(load_i64_from_i16(&w16, 4), -0x0123_4567_89AB_CDEF);
    assert_eq!(w16[..].ld(0), -0x1234_5678);
    assert_eq!(w16[..].ld64(1), -0x0123_4567_89AB_CDEF);

    assert_eq!(bit_reverse(0b101100, 6), 0b001101);
    assert_eq!(headroom_shift(0, 28), 0);
    assert_eq!(headroom_shift(1 << 29, 28), 2);
    assert_eq!(headroom_shift_safe(32767, 32767), 0);
    assert_eq!(entry_shift_safe(1, 32767), 14);
    assert_eq!(scale_to_fit(100, 2), 400);
    assert_eq!(scale_to_fit(3, -1), 2);
    assert_eq!(scale_rne_sat(3, -1, -10, 10), (2, false));
    assert_eq!(scale_rne_sat(5, -1, -10, 10), (2, false));
    assert_eq!(scale_rne_sat(-5, -1, -10, 10), (-2, false));
    assert_eq!(scale_rne_sat(6, 1, -10, 10), (10, true));
    assert_eq!(scale_rne_sat(-1, 40, -10, 10), (-10, true));

    let mut bre = [70_000i32, -10_000];
    let mut bim = [0i32, 10_000];
    assert_eq!(excess_shift_i32(70_000), 2);
    assert_eq!(bfp_downscale_i32_stage(&mut bre, &mut bim), 2);
    assert!(bre.iter().chain(&bim).all(|v| v.abs() <= 32_767));
}

#[test]
fn bfp_spectrum_quantization_and_acc_in_place() {
    assert_eq!(rtcore_dsp::fixed::bfp::ZERO_SPECTRUM_EXP, i16::MIN as i32);
    assert!(
        rtcore_dsp::fixed::bfp::ZERO_SPECTRUM_EXP
            .checked_add(-1024)
            .is_some()
    );
    let zero_buf = [0i32; 16];
    let mut zre = [0i32; 5];
    let mut zim = [0i32; 5];
    assert_eq!(
        q31_spectrum_to_i32(&zero_buf[..], 8, 0, 29, &mut zre, &mut zim),
        rtcore_dsp::fixed::bfp::ZERO_SPECTRUM_EXP
    );

    let n = 64;
    let bins = n / 2 + 1;
    let mut spec = vec![0i32; 2 * bins];
    for k in 0..bins {
        spec[k] = (k as i32 - 12) << 18;
        spec[bins + k] = if k == 0 || k == bins - 1 {
            0
        } else {
            -(k as i32) << 17
        };
    }
    let mut re16 = vec![0i16; bins];
    let mut im16 = vec![0i16; bins];
    let se = q31_spectrum_to_q15(&spec[..], n, -12, &mut re16, &mut im16);
    let peak = re16
        .iter()
        .chain(&im16)
        .map(|v| v.unsigned_abs())
        .max()
        .unwrap();
    assert!((16_384..=32_767).contains(&peak), "peak={peak}");
    for (k, &r) in re16.iter().enumerate() {
        let full = spec[k] as f64 * (2.0f64).powi(-12);
        let stored = r as f64 * (2.0f64).powi(se - 15);
        assert!((full - stored).abs() <= (2.0f64).powi(se - 15) * 0.5 + 1e-12);
    }

    let mut re32 = vec![0i32; bins];
    let mut im32 = vec![0i32; bins];
    let se32 = q31_spectrum_to_i32(&spec[..], n, -12, 28, &mut re32, &mut im32);
    assert_ne!(se32, ZERO_SPECTRUM_EXP);

    let zeros = vec![0i32; 2 * bins];
    assert_eq!(
        q31_spectrum_to_q15(&zeros[..], n, 0, &mut re16, &mut im16),
        ZERO_SPECTRUM_EXP
    );
    assert_eq!(
        q31_spectrum_to_i32(&zeros[..], n, 0, 28, &mut re32, &mut im32),
        ZERO_SPECTRUM_EXP
    );

    let mut ws = vec![0i16; 8 * bins];
    for k in 0..bins {
        store_i64_to_i16(&mut ws, 4 * k, (k as i64 - 20) << 33);
        store_i64_to_i16(&mut ws, 4 * (bins + k), -(k as i64) << 30);
    }
    let ex = acc_i64_to_bfp_spectrum_in_place(&mut ws[..], bins, -10, 28).unwrap();
    for k in 0..bins {
        let r = ws[..].ld(k) as f64 * (2.0f64).powi(ex);
        let i = ws[..].ld(bins + k) as f64 * (2.0f64).powi(ex);
        assert_eq!(r, (k as f64 - 20.0) * (2.0f64).powi(33 - 10));
        assert_eq!(i, -(k as f64) * (2.0f64).powi(30 - 10));
    }

    let acc_re = [1i64 << 20, -(3i64 << 19)];
    let acc_im = [0i64, 1i64 << 18];
    let mut out_re = [0i16; 2];
    let mut out_im = [0i16; 2];
    let out_exp = bfp_normalize_acc_i64_to_q15(&acc_re, &acc_im, -5, &mut out_re, &mut out_im);
    assert!(
        out_re
            .iter()
            .chain(&out_im)
            .any(|&v| v.unsigned_abs() >= 16_384)
    );
    assert_eq!(
        out_re[0] as f64 * (2.0f64).powi(out_exp as i32 - 15),
        (acc_re[0] as f64) * (2.0f64).powi(-5 - 30)
    );
}

#[cfg(feature = "q31")]
#[test]
fn q31_conversions_match_f32_and_f64_reference() {
    use rtcore_dsp::fixed::q31::{
        f32_to_q31, f64_to_q31, mul_q31, q31_to_f32, q31_to_f64, round_even_sat_q31_from_i64,
        sat_q31_sym,
    };
    assert_eq!(sat_q31_sym(i64::MAX), (i32::MAX, true));
    assert_eq!(sat_q31_sym(i32::MIN as i64), (-i32::MAX, true));
    assert_eq!(round_even_sat_q31_from_i64(1i64 << 30), (0, false));
    assert_eq!(
        round_even_sat_q31_from_i64((1i64 << 31) + (1i64 << 30)),
        (2, false)
    );
    assert_eq!(mul_q31(i32::MAX, i32::MAX), i32::MAX - 1);
    assert_eq!(f32_to_q31(f32::NAN), 0);
    assert_eq!(f32_to_q31(1.0), i32::MAX);
    assert_eq!(f32_to_q31(-1.0), -i32::MAX);
    assert_eq!(f64_to_q31(0.5), 1 << 30);
    assert_eq!(q31_to_f32(1 << 30), 0.5);
    assert_eq!(q31_to_f64(-(1 << 30)), -0.5);
    assert_eq!(q31_to_f64(i32::MIN), -1.0);
}

#[cfg(feature = "q15")]
#[test]
fn q15_helpers_and_exhaustive_f32_f64_roundtrip() {
    use rtcore_dsp::fixed::q15::{
        f32_to_q15, f64_to_q15, mul_q15, q15_to_f32, q15_to_f64, round_even_sat_q15_from_i64,
        round_sat_q15_from_i64, sat_i16_from_i32,
    };
    assert_eq!(sat_i16_from_i32(40_000), i16::MAX);
    assert_eq!(sat_i16_from_i32(-40_000), i16::MIN);
    assert_eq!(mul_q15(i16::MIN, i16::MIN), i16::MAX);
    assert_eq!(round_sat_q15_from_i64(1i64 << 14), (1, false));
    assert_eq!(round_even_sat_q15_from_i64(1i64 << 14), (0, false));
    assert_eq!(
        round_even_sat_q15_from_i64((1i64 << 15) + (1i64 << 14)),
        (2, false)
    );
    assert_eq!(f32_to_q15(f32::NAN), 0);
    assert_eq!(f32_to_q15(-1.0), i16::MIN);
    assert_eq!(f64_to_q15(1.0), i16::MAX);
    assert_eq!(q15_to_f32(16384), 0.5);
    assert_eq!(q15_to_f64(-32768), -1.0);

    for q in i16::MIN..=i16::MAX {
        assert_eq!(q15_to_f32(q).to_bits(), (q as f32 / 32768.0).to_bits());
        assert_eq!(q15_to_f64(q).to_bits(), (q as f64 / 32768.0).to_bits());
    }
}
