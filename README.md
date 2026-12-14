<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# `rtcore-dsp`

Layer-0 numerical foundation for the **SM Acoustics** modular DSP ecosystem (`rtfft-rs`, `rtconv-simd`, `rtwin`, and higher-layer filter/resampling/spectral crates).

## Core Guarantees

- `#![no_std]` and `#![forbid(unsafe_code)]`; strictly `no_alloc` across all runtime primitives.
- **Strict FPU-free isolation:** compiling with `--no-default-features --features q31` or `q15` links zero floating-point, `libm`, or `fearless_simd` symbols (for ESP32-C6 `riscv32imac` and Cortex-M0/M0+).
- **Five numeric domains:** `f32`, `f64`, `Double64` (~106-bit non-overlapping double-double), `Q1.31` (`i32` / BFP-32), and `Q1.15` (`i16` / BFP-16).
- **Deterministic rounding and overflow safety:** convergent round-to-nearest-even (ABNT NBR 5891:2014 / IEEE 754-2019), explicit saturation (zero wrap-around), portable anti-denormal guards (`DENORMAL_GUARD = 2^-63`), and `NaN`/`Inf` sanitization.
- **Vendor-neutral SIMD port:** kernels are written once against sealed, panic-free traits (`simd::{Isa, FloatVec, Kernel}`) and dispatched once per call with `Backend::dispatch`; no SIMD library type appears in the public API (see [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) §6).
- **Anti-monolith modular layout:** every source file under `src/` stays below 500 lines (`scripts/agentic_guard.py`).

## Documentation

- Scientific and normative references: [`docs/REFERENCES.md`](./docs/REFERENCES.md)
- Contributing & governance: [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`CLA.md`](./CLA.md) · [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md) · [`SECURITY.md`](./SECURITY.md)

## License

Licensed under the Mozilla Public License, version 2.0 ([`MPL-2.0`](./LICENSE)), a file-level copyleft: you may use `rtcore-dsp` in any product, open or closed; if you distribute it you tell recipients where to get the source of its files, and if you modify one of its files you publish that modified file under the MPL. Files of your own that only use the crate stay yours.

**Trademark Notice:** This license applies exclusively to the source code and does not grant any rights to use the name, acronym, logo, or visual identity of **SM Acoustics**. Derivative projects (*forks*) must use their own names and visual identities, and may not imply an official connection or endorsement without prior written authorization.

Copyright© 2026 Salatiel Mangabeira Barbosa (SM Acoustics). External contributions are governed by [`CLA.md`](./CLA.md). Every file carries an SPDX header and the repository follows the [REUSE](https://reuse.software) specification.
