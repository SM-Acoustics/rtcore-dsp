<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Scientific & Normative References — `rtcore-dsp`

Every algorithmic primitive in `rtcore-dsp` must trace back to peer-reviewed literature or formal metrological/arithmetic standards before implementation.

## 1. IEEE 754, Rounding & Metrological Standards (`fixed/round.rs`, `numconv/`, `guard.rs`)

1. **IEEE Std 754-2019** — *IEEE Standard for Floating-Point Arithmetic*. Governs `binary32` (`f32`, 24-bit significand, $\epsilon = 2^{-23}$), `binary64` (`f64`, 53-bit significand, $\epsilon = 2^{-52}$), subnormal ranges, and `roundTiesToEven`.
2. **ABNT NBR 5891:2014** — *Regras de arredondamento na numeração decimal*. Governs unbiased tie-to-even rounding for decimal scaling (`numconv/decimal.rs`) and metrological reporting.

## 2. Double-Word (`Double64`) & Error-Free Transformations (`double64/`)

3. **Dekker, T. J. (1971).** *A Floating-Point Technique for Extending the Available Precision*. Numerische Mathematik, 18, 224–242. DOI: `10.1007/BF01397083`. (Veltkamp splitting and double-length arithmetic.)
4. **Knuth, D. E. (1997).** *The Art of Computer Programming, Vol. 2: Seminumerical Algorithms* (3rd ed.), §4.2.2. (`TwoSum` 6-flop branchless error-free transformation.)
5. **Shewchuk, J. R. (1997).** *Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates*. Discrete & Computational Geometry, 18(3), 305–363. DOI: `10.1007/PL00009321`. (`Fast-Two-Sum`, `Two-Sum`, non-overlapping expansions.)
6. **Hida, Y., Li, X. S., & Bailey, D. H. (2001).** *Algorithms for Quad-Double Precision Floating Point Arithmetic*. Proc. 15th IEEE Symposium on Computer Arithmetic (ARITH-15), pp. 155–162. (Double-double division, `sqrt`, and elementary function algorithms.)
7. **Joldes, M., Muller, J.-M., & Popescu, V. (2017).** *Tight and Rigorous Error Bounds for Basic Building Blocks of Double-Word Arithmetic*. ACM Transactions on Mathematical Software (TOMS), 44(2), Article 15, 1–27. DOI: `10.1145/3121432`. (Tight proven error bounds: `AccurateDWPlusDW` $\le 3u^2 + 13u^3$, `DWMultDW` $\le 5u^2$ with FMA / $\le 7u^2$ without FMA, `DWDivDW`, `DWSqrt`.)
8. **de Dinechin, F., Lauter, C., & Muller, J.-M. (2006).** *CR-LIBM: A library of correctly rounded elementary functions in double-precision*. HAL `ensl-01529804`. (Range reduction and polynomial approximation strategies in double-double precision.)

## 3. Compensated Summation, Dot Products & Statistics (`vec/compensated.rs`, `vec/dot.rs`)

9. **Neumaier, A. (1974).** *Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen*. ZAMM, 54(1), 39–51. (Improved Kahan–Babuška compensated summation.)
10. **Ogita, T., Rump, S. M., & Oishi, S. (2005).** *Accurate Sum and Dot Product*. SIAM Journal on Scientific Computing, 26(6), 1955–1988. DOI: `10.1137/030601818`. (`Sum2` and `Dot2` error-free compensated dot products.)
11. **Welford, B. P. (1962).** *Note on a Method for Calculating Corrected Sums of Squares and Products*. Technometrics, 4(3), 419–420. (Single-pass variance without catastrophic cancellation.)

## 4. Fixed-Point Arithmetic, Block Floating Point & Quantization (`fixed/`, `dither/`)

12. **Oppenheim, A. V. (1970).** *Realization of Digital Filters Using Block-Floating-Point Arithmetic*. IEEE Transactions on Audio and Electroacoustics, 18(2), 130–136.
13. **Drumond, M., et al. (2018).** *Training DNNs with Hybrid Block Floating Point*. NeurIPS 2018. (Modern BFP scaling discipline; local reference copy in `docs-ref/dsp-papers/drumond_2018_hbfp.pdf`.)
14. **Lipshitz, S. P., Wannamaker, R. A., & Vanderkooy, J. (1992).** *Quantization and Dither: A Theoretical Survey*. Journal of the Audio Engineering Society (JAES), 40(5), 355–375. (2 LSB p-p TPDF dither decoupling first and second error moments, plus $(1 - z^{-1})^K$ error-feedback noise shaping.)
15. **Blackman, D., & Vigna, S. (2021).** *Scrambled Linear Pseudorandom Number Generators*. ACM Transactions on Mathematical Software, 47(4), Article 36. DOI: `10.1145/3460772`. (`Xoshiro256++` and `SplitMix64` deterministic `no_std` PRNGs for TPDF dither.)

## 5. Architecture & SIMD Portability (`simd/`)

16. **Frigo, M., & Johnson, S. G. (2005).** *The Design and Implementation of FFTW3*. Proc. IEEE, 93(2), 216–231. (Planar SoA memory layouts, alignment, and FMA contraction discipline.)
17. **SM Acoustics Engineering Standards** (`SM-Acoustics/.github/standards/SM-ENG-001..005`): `#![no_std]`, `#![forbid(unsafe_code)]`, `no_alloc`, anti-monolith 500-LoC cap, and golden-oracle empirical verification.
18. **Cockburn, A. (2005).** *Hexagonal Architecture* (ports and adapters). (`simd::port` is the port; `simd/fearless.rs` is its only adapter.)
19. **Blacher, M., Giesen, J., Sanders, P., & Wassenberg, J. (2022).** *Vectorized and Performance-Portable Quicksort*. Software: Practice and Experience, 52(12), 2684–2699. DOI: `10.1002/spe.3142`. (Google Highway: a curated, width-agnostic op set, dispatch hoisted to the top of the call tree.)
20. **Rust API Guidelines**, *Future proofing: sealed traits protect against downstream implementations (C-SEALED)*. (Every port trait is sealed so operations can be added without a breaking release.)
