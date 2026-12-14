<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Architecture (`docs/ARCHITECTURE.md`)

## 1. What this crate is

`rtcore-dsp` is the **Layer-0 (L0)** numerical foundation of the SM Acoustics ecosystem (`SM-ENG-001`): number formats, rounding, compensated arithmetic, dither and SIMD backend selection, with caller-owned memory and no knowledge of any algorithm built on top of it. It is `#![no_std]`, `#![forbid(unsafe_code)]` and allocation-free; it has no clock, thread, file, HAL or OS dependency. Its consumers are L1 crates (`rtwin`, `rtfft-rs`, `rtconv-simd`).

## 2. Layers and dependency rules

```
 tier 2   double64    dither    simd <──── vec        algorithms on primitives
             │          │        │          │
 tier 1   aligned    guard    numconv <── fixed       formats and primitives
             │          │        │          │
 tier 0   ─────────────────── error ──────────        CoreError

 lib.rs   facade: module declarations and re-exports only
```

An arrow means "may import". These are the real edges of `src/` today; every other edge is forbidden:

1. `error` imports nothing.
2. Tier 1 (`aligned`, `guard`, `numconv`, `fixed`) imports only `error`, plus one lateral edge: `fixed` → `numconv` (`q15_to_f32` delegates to the integer-only IEEE 754 assembler, so the FPU-free path has one owner).
3. Tier 2 (`double64`, `dither`, `simd`, `vec`) imports tiers 0 and 1, plus one lateral edge: `vec` → `simd` (SIMD dot products dispatch through `simd::Backend` and use the `mul_diff!` FMA policy macro defined in `simd::policy`).
4. Lateral edges never go the other way (`numconv` ↛ `fixed`, `simd` ↛ `vec`), so the graph is acyclic.
5. Internal code imports the canonical layer path (`crate::numconv::ieee::...`), never the crate-root facade (`crate::CoreError`). The one exception is forced by the language: a `#[macro_export]` macro lives at the crate root, so `crate::mul_diff!` is mapped to its defining layer (`simd`).
6. `lib.rs` contains no logic: `pub mod`, `pub use` and `cfg` attributes only.
7. Only `simd/fearless.rs` (the adapter) and `simd/backend.rs` (the selector) name the SIMD library. Every other module, and every downstream crate, writes SIMD code against the `simd::port` traits.

[`scripts/check-layering.py`](../scripts/check-layering.py) enforces rules 1–7 in CI (`sm-rust-hygiene.yml`, `check_layering: true`). Its `--self-test` proves that it rejects upward imports, disallowed lateral imports, root-facade imports, unowned root macros, logic in `lib.rs`, modules outside every tier and the SIMD library named outside its adapter, while ignoring comments and `#[cfg(test)]` modules. There is no tolerated layering debt.

## 3. Crate layout

```
src/
├── lib.rs           facade: crate docs, `pub mod`, root re-exports (Aligned64, CoreError, Double64, Backend)
├── error.rs         CoreError
├── aligned.rs       64-byte aligned wrappers for SoA buffers
├── guard.rs         portable anti-denormal guards, NaN/Inf sanitization
├── numconv/         ieee.rs (integer-only IEEE 754 decomposition, RNE fixed-point conversion)
│                    decimal.rs (exact decimal parser, integer-only RNE scaling)
├── fixed/           q31.rs  q15.rs  bfp.rs (block floating point)  round.rs (convergent shifts)  words.rs
├── double64/        mod.rs (Double64)  eft.rs (quick_two_sum, two_sum, two_prod)  arith.rs  elem.rs
├── dither/          prng.rs (SplitMix64, Xoshiro256++)  tpdf.rs (2 LSB p-p TPDF, noise shaping)
├── simd/            port.rs (Isa, FloatVec, Kernel, Real: the vendor-neutral port)  backend.rs (Backend, dispatch)
│                    fearless.rs (private adapter: the only file that names fearless_simd)  policy.rs (mul_diff!, register pressure)
└── vec/             compensated.rs (Neumaier, Dot2, Welford, norms)  dot.rs (scalar and SIMD dot products)
```

## 4. Features by layer

| Feature | Modules compiled | Tier |
| :--- | :--- | :--- |
| *(always)* | `error`, `aligned` | 0, 1 |
| `f32`, `f64` *(`f32` default)* | `guard`, `vec` | 1, 2 |
| `q31`, `q15` | `numconv`, `fixed` (FPU-free: zero `f32`/`f64`/`libm`/`fearless_simd`) | 1 |
| `double64` (implies `f64`) | `double64` | 2 |
| `fma` (implies `double64`) | hardware `two_prod_fma` when `std` is also on | 2 |
| `dither` | `dither` | 2 |
| `simd` | `simd` (port, backend, adapter), SIMD kernels in `vec` | 2 |
| `std` | runtime CPU probe (`Backend::auto()`) through the SIMD library's `std` feature | 2 |

The `cfg` gates of a module and of everything it imports always agree (`fixed` and `numconv` are both gated on `q31`/`q15`), so no feature set can compile an edge to a module that is absent.

## 5. Verification hooks

- **EFT assembly audit:** `quick_two_sum` and `two_sum` are `inline(always)` in normal builds and `inline(never)` under `--cfg sm_asm_audit` (declared in `[lints.rust] unexpected_cfgs.check-cfg`). The SM-ENG-006 v3 asm audit builds with that flag on `x86-64-v3`, `x86-64-v4` and `aarch64` and runs `check-asm.py --check-eft`, which fails if either symbol is missing or has fewer FP add/sub than the algorithm needs (3 and 6).
- **Oracle and BMOA matrix:** `tests/double64_oracle.rs` checks every family against 60-digit `mpmath` vectors (`scripts/double64_oracle.py`) and seeded algebraic properties, and writes `target/sm-audit/rtcore_oracle_residuals.json` when `SM_ORACLE_RESIDUALS_OUT` is set; CI runs it in the 4 BMOA profiles.

## 6. SIMD port

SIMD code in the ecosystem is written against a port that belongs to this crate, not against a SIMD library, so that the library can be replaced by writing one adapter instead of rewriting every kernel (ports and adapters; the same split Highway uses between its op set and its targets).

- **Port (`simd::port`).** `Isa` is a zero-sized proof that an instruction set is present. It names the native-width vectors `F32`/`F64` and the fixed-width vectors `F32x4`, `F32x8`, `F32x16`, `F64x2`, `F64x4`, `F64x8`, which exist on every instruction set (emulated with several registers where the hardware is narrower) and give bit-identical results everywhere. `FloatVec` is the curated operation set: arithmetic through `core::ops`, `mul_add`/`mul_sub`, `min`/`max`/`abs`/`sqrt`, rounding, `reduce_sum`, the lane permutations (`zip`, `unzip`, `interleave`, `deinterleave`, `reverse`, `slide`), comparisons and `select`. It is the union of what `rtfft-rs` and `rtconv-simd` use today, and nothing more.
- **Sealed and panic-free.** Every port trait is sealed, so operations can be added in a minor release and no foreign type can implement them. Loads and stores take exact arrays (`load`, `store`) or report a short slice without touching it (`split_load` returns `None`, `split_store` hands the slice back as `Err`); no operation has a panic edge of its own.
- **Dispatch once, at the top.** A kernel implements `Kernel` and is run by `Backend::dispatch`, which selects the instruction set and enables its target features for the whole call. Everything the kernel calls is `#[inline(always)]` or re-enters the features through `Isa::vectorize`. Dispatching inside a hot loop is a design error.
- **Adapter (`simd/fearless.rs`).** The only implementation, on `fearless_simd`. Its types are `#[repr(transparent)]` newtypes whose methods forward with `#[inline(always)]`; none of them is public, so no backend type, trait or level reaches any public signature.
- **Verification.** `tests/simd_port.rs` checks every operation, lane by lane and bit for bit (one or two roundings for the fused forms), against a scalar model on every instruction set the host runs: the portable fallback, the compile-time baseline, the detected level and each x86 level the CPU supports. `scripts/check-layering.py` (rule 7) keeps the SIMD library confined to the adapter.
