// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Lane-exact parity of every SIMD port operation against a scalar model, on every
//! instruction set this host can run (portable fallback, baseline, detected, and each x86
//! level the CPU supports).

#![cfg(feature = "simd")]

use rtcore_dsp::simd::{Backend, FloatVec, Isa, Kernel};

fn backends() -> Vec<Backend> {
    let mut all = vec![Backend::scalar(), Backend::baseline(), Backend::auto()];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    all.extend(
        [
            Backend::try_sse2(),
            Backend::try_sse4_2(),
            Backend::try_avx2(),
            Backend::try_avx512(),
        ]
        .into_iter()
        .flatten(),
    );
    all
}

trait Bits: Copy + std::fmt::Debug {
    fn bits(self) -> u64;
}
impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

/// Records a mismatch unless `got` and `want` are bit-identical.
fn check<T: Bits>(errs: &mut Vec<String>, name: &str, what: &str, got: &[T], want: &[T]) {
    if got.len() != want.len() || got.iter().zip(want).any(|(g, w)| g.bits() != w.bits()) {
        errs.push(format!("{name} {what}: got {got:?}, want {want:?}"));
    }
}

/// Checks one vector type `$v` with lane type `$t`, pushing a message per mismatch.
macro_rules! check_vec {
    ($isa:expr, $errs:expr, $v:ty, $t:ty) => {{
        let isa = $isa;
        let errs: &mut Vec<String> = $errs;
        let n = <$v as FloatVec<_>>::LANES;
        let name = stringify!($v);
        let a: Vec<$t> = (0..n).map(|i| i as $t * 0.75 - 2.5).collect();
        let b: Vec<$t> = (0..n).map(|i| 1.5 - i as $t * 0.5).collect();
        let c: Vec<$t> = (0..n).map(|i| 0.25 * i as $t + 0.125).collect();
        let lane = |v: $v| v.to_array().as_ref().to_vec();
        let ld = |s: &[$t]| <$v>::split_load(isa, s).expect("one full vector").0;
        let (va, vb, vc) = (ld(&a), ld(&b), ld(&c));
        let map2 =
            |f: fn($t, $t) -> $t| -> Vec<$t> { a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect() };
        let map1 = |f: fn($t) -> $t| -> Vec<$t> { a.iter().map(|&x| f(x)).collect() };

        // Loads, stores and the panic-free slice cursor.
        check(errs, name, "split_load/to_array", &lane(va), &a);
        let short = &a[..n - 1];
        if <$v>::split_load(isa, short).is_some() {
            errs.push(format!("{name} split_load accepted a short slice"));
        }
        let mut long = a.clone();
        long.push(42.0);
        match <$v>::split_load(isa, &long) {
            Some((v, rest)) if rest == [42.0] => check(errs, name, "split_load rest", &lane(v), &a),
            _ => errs.push(format!("{name} split_load remainder")),
        }
        let mut out = vec![0.0 as $t; n + 1];
        match vb.split_store(&mut out) {
            Ok(rest) if rest.len() == 1 => check(errs, name, "split_store", &out[..n], &b),
            _ => errs.push(format!("{name} split_store remainder")),
        }
        let mut short_out = vec![7.0 as $t; n - 1];
        match vb.split_store(&mut short_out) {
            Err(back) if back.len() == n - 1 && back.iter().all(|&x| x == 7.0) => {}
            _ => errs.push(format!(
                "{name} split_store wrote into or lost a short slice"
            )),
        }
        let mut arr = va.to_array();
        vb.store(&mut arr);
        check(errs, name, "store/load", &lane(<$v>::load(isa, &arr)), &b);
        check(
            errs,
            name,
            "splat",
            &lane(<$v>::splat(isa, 3.5)),
            &vec![3.5; n],
        );

        // Arithmetic (exact) and fused forms (one or two roundings).
        check(errs, name, "add", &lane(va + vb), &map2(|x, y| x + y));
        check(errs, name, "sub", &lane(va - vb), &map2(|x, y| x - y));
        check(errs, name, "mul", &lane(va * vb), &map2(|x, y| x * y));
        check(errs, name, "div", &lane(va / vb), &map2(|x, y| x / y));
        check(errs, name, "neg", &lane(-va), &map1(|x| -x));
        let mut acc = va;
        acc += vb;
        acc -= vc;
        acc *= vb;
        acc /= vc;
        let want: Vec<$t> = (0..n).map(|i| (a[i] + b[i] - c[i]) * b[i] / c[i]).collect();
        check(errs, name, "assign ops", &lane(acc), &want);
        for (what, got, sign) in [
            ("mul_add", va.mul_add(vb, vc), 1.0),
            ("mul_sub", va.mul_sub(vb, vc), -1.0),
        ] {
            for (i, &g) in lane(got).iter().enumerate() {
                let exact = a[i] as f64 * b[i] as f64 + sign * c[i] as f64;
                let bound = 2.0 * <$t>::EPSILON as f64 * ((a[i] * b[i]).abs() as f64 + c[i] as f64);
                if (g as f64 - exact).abs() > bound {
                    errs.push(format!("{name} {what} lane {i}: {g} vs {exact}"));
                }
            }
        }

        // Lane-wise math.
        check(errs, name, "min", &lane(va.min(vb)), &map2(|x, y| x.min(y)));
        check(errs, name, "max", &lane(va.max(vb)), &map2(|x, y| x.max(y)));
        check(errs, name, "abs", &lane(va.abs()), &map1(|x| x.abs()));
        check(
            errs,
            name,
            "sqrt",
            &lane(va.abs().sqrt()),
            &map1(|x| x.abs().sqrt()),
        );
        check(errs, name, "round", &lane(va.round()), &map1(|x| x.round()));
        check(
            errs,
            name,
            "round_ties_even",
            &lane(va.round_ties_even()),
            &map1(|x| x.round_ties_even()),
        );
        check(errs, name, "floor", &lane(va.floor()), &map1(|x| x.floor()));
        let exact_sum: f64 = a.iter().map(|&x| x as f64).sum();
        if (va.reduce_sum() as f64 - exact_sum).abs() > 1e-5 {
            errs.push(format!("{name} reduce_sum"));
        }

        // Permutations.
        let h = n / 2;
        let zl: Vec<$t> = (0..h).flat_map(|i| [a[i], b[i]]).collect();
        let zh: Vec<$t> = (h..n).flat_map(|i| [a[i], b[i]]).collect();
        let ul: Vec<$t> = a
            .iter()
            .step_by(2)
            .chain(b.iter().step_by(2))
            .copied()
            .collect();
        let uh: Vec<$t> = a
            .iter()
            .skip(1)
            .step_by(2)
            .chain(b.iter().skip(1).step_by(2))
            .copied()
            .collect();
        check(errs, name, "zip_low", &lane(va.zip_low(vb)), &zl);
        check(errs, name, "zip_high", &lane(va.zip_high(vb)), &zh);
        check(errs, name, "unzip_low", &lane(va.unzip_low(vb)), &ul);
        check(errs, name, "unzip_high", &lane(va.unzip_high(vb)), &uh);
        let (il, ih) = va.interleave(vb);
        check(errs, name, "interleave.0", &lane(il), &zl);
        check(errs, name, "interleave.1", &lane(ih), &zh);
        let (de, dodd) = il.deinterleave(ih);
        check(errs, name, "deinterleave.0", &lane(de), &a);
        check(errs, name, "deinterleave.1", &lane(dodd), &b);
        check(
            errs,
            name,
            "reverse",
            &lane(va.reverse()),
            &a.iter().rev().copied().collect::<Vec<_>>(),
        );
        let cat: Vec<$t> = a.iter().chain(&b).copied().collect();
        check(
            errs,
            name,
            "slide<1>",
            &lane(va.slide::<1>(vb)),
            &cat[1..=n],
        );
        check(errs, name, "slide<0>", &lane(va.slide::<0>(vb)), &a);

        // Comparisons and select.
        let preds: [(&str, fn($t, $t) -> bool); 4] = [
            ("lt", |x, y| x < y),
            ("le", |x, y| x <= y),
            ("gt", |x, y| x > y),
            ("ge", |x, y| x >= y),
        ];
        let masks = [
            va.simd_lt(vb),
            va.simd_le(vb),
            va.simd_gt(vb),
            va.simd_ge(vb),
        ];
        for ((what, f), m) in preds.into_iter().zip(masks) {
            let want: Vec<$t> = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| if f(x, y) { x } else { y })
                .collect();
            check(
                errs,
                name,
                &format!("select {what}"),
                &lane(<$v>::select(m, va, vb)),
                &want,
            );
        }
        let eq = va.simd_eq(va.min(vb));
        let want: Vec<$t> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| if x <= y { x } else { y })
            .collect();
        check(
            errs,
            name,
            "select eq",
            &lane(<$v>::select(eq, va, vb)),
            &want,
        );
    }};
}

struct PortParity;

impl Kernel for PortParity {
    type Output = Vec<String>;

    #[inline(always)]
    fn run<I: Isa>(self, isa: I) -> Vec<String> {
        let mut errs = Vec::new();
        check_vec!(isa, &mut errs, <I as Isa>::F32, f32);
        check_vec!(isa, &mut errs, <I as Isa>::F64, f64);
        check_vec!(isa, &mut errs, <I as Isa>::F32x4, f32);
        check_vec!(isa, &mut errs, <I as Isa>::F32x8, f32);
        check_vec!(isa, &mut errs, <I as Isa>::F32x16, f32);
        check_vec!(isa, &mut errs, <I as Isa>::F64x2, f64);
        check_vec!(isa, &mut errs, <I as Isa>::F64x4, f64);
        check_vec!(isa, &mut errs, <I as Isa>::F64x8, f64);

        // Width changes are exact concatenation and halving.
        let f4: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let g4: [f32; 4] = [5.0, 6.0, 7.0, 8.0];
        let x8 = isa.combine_f32x4(I::F32x4::load(isa, &f4), I::F32x4::load(isa, &g4));
        if x8.to_array() != [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
            errs.push("combine_f32x4".into());
        }
        let (lo, hi) = isa.split_f32x8(x8);
        if lo.to_array() != f4 || hi.to_array() != g4 {
            errs.push("split_f32x8".into());
        }
        let x16 = isa.combine_f32x8(x8, x8.reverse());
        let (lo, hi) = isa.split_f32x16(x16);
        if lo.to_array() != x8.to_array() || hi.to_array() != x8.reverse().to_array() {
            errs.push("combine/split f32x16".into());
        }
        let d2: [f64; 2] = [1.0, 2.0];
        let e2: [f64; 2] = [3.0, 4.0];
        let y4 = isa.combine_f64x2(I::F64x2::load(isa, &d2), I::F64x2::load(isa, &e2));
        let (lo, hi) = isa.split_f64x4(y4);
        if y4.to_array() != [1.0, 2.0, 3.0, 4.0] || lo.to_array() != d2 || hi.to_array() != e2 {
            errs.push("combine/split f64x4".into());
        }
        let y8 = isa.combine_f64x4(y4, y4.reverse());
        let (lo, hi) = isa.split_f64x8(y8);
        if lo.to_array() != y4.to_array() || hi.to_array() != y4.reverse().to_array() {
            errs.push("combine/split f64x8".into());
        }

        // `vectorize` returns the closure's value.
        if isa.vectorize(|| 41 + 1) != 42 {
            errs.push("vectorize".into());
        }
        errs
    }
}

#[test]
fn every_port_operation_matches_the_scalar_model_on_every_available_isa() {
    for backend in backends() {
        let errs = backend.dispatch(PortParity);
        assert!(errs.is_empty(), "{}: {errs:#?}", backend.name());
    }
}

#[test]
fn backend_names_are_vendor_neutral() {
    for backend in backends() {
        let name = backend.name();
        assert!(!name.contains("fearless"), "{name}");
        assert_eq!(backend.is_scalar(), name == "scalar-reference");
    }
}
