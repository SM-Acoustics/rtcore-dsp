#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Fails when `src/` breaks the layering rules of docs/ARCHITECTURE.md.

Tiers (a module may import only the modules listed for it):

    tier 2   double64, dither, simd, vec     -> tiers 1 and 0; vec -> simd
    tier 1   aligned, guard, numconv, fixed  -> tier 0; fixed -> numconv
    tier 0   error                           -> (nothing)

Real code is checked, not comments or `#[cfg(test)]` modules. Internal code must import from
the canonical layer paths, never through the crate-root facade (`crate::CoreError`), so that
"who depends on whom" stays visible. `#[macro_export]` macros live at the crate root by language
rule; ROOT_MACROS maps each to the layer that defines it. `lib.rs` is a pure facade: module
declarations and re-exports only. The SIMD library is named only by its adapter
(`src/simd/fearless.rs`) and the backend selector (`src/simd/backend.rs`); everything else uses
the vendor-neutral `simd::port` traits. No layering debt is allowed in this Layer-0 crate.

Usage (from the repository root):
    python3 scripts/check-layering.py              check src/
    python3 scripts/check-layering.py --self-test  check the checker itself
"""
import glob
import re
import sys

TIER0 = {"error"}
TIER1 = {"aligned", "guard", "numconv", "fixed"}
TIER2 = {"double64", "dither", "simd", "vec"}
LAYERS = TIER0 | TIER1 | TIER2
ALLOWED = {
    **{m: set() for m in TIER0},
    **{m: set(TIER0) for m in TIER1},
    **{m: TIER0 | TIER1 for m in TIER2},
}
ALLOWED["fixed"] |= {"numconv"}  # q15_to_f32 delegates to the integer-only IEEE assembler
ALLOWED["vec"] |= {"simd"}  # SIMD dot products dispatch through simd::Backend
ROOT_MACROS = {"mul_diff": "simd"}
# The SIMD library is an implementation detail behind the vendor-neutral port (`simd::port`):
# only its adapter and the backend selector may name it.
VENDOR_CRATE_RE = re.compile(r"\bfearless_simd\w*")
VENDOR_FILES = {"src/simd/fearless.rs", "src/simd/backend.rs"}
FACADE_ITEM_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:fn|impl|struct|enum|trait|const|static|macro_rules!|type)\b")


def layer_of(path):
    rel = path.replace("\\", "/").split("src/", 1)[1]
    for name in LAYERS:
        if rel.startswith(name + "/") or rel == name + ".rs":
            return name
    return None  # lib.rs: the root facade, not a layer


def code_of(text):
    text = text.split("#[cfg(test)]")[0]
    return "\n".join(l for l in text.splitlines() if not l.strip().startswith("//"))


def scan(sources):
    """`sources` maps a path such as `src/vec/dot.rs` to its text. Returns a list of problems."""
    problems = []
    for path in sorted(sources):
        code = code_of(sources[path])
        src = layer_of(path)
        if path.replace("\\", "/") not in VENDOR_FILES:
            for m in VENDOR_CRATE_RE.finditer(code):
                problems.append(
                    f"{path}: `{m.group(0)}` outside the SIMD adapter; use the `simd::port` traits"
                )
        if src is None:
            if path.replace("\\", "/").endswith("src/lib.rs"):
                for line in code.splitlines():
                    if FACADE_ITEM_RE.match(line):
                        problems.append(f"{path}: lib.rs must stay a facade (mod/use only): {line.strip()}")
            else:
                problems.append(f"{path}: module outside every layer; add it to the tier lists")
            continue
        for m in re.finditer(r"crate::(\w+)(!?)", code):
            name, is_macro = m.group(1), m.group(2) == "!"
            dst = ROOT_MACROS.get(name) if is_macro else name
            if dst is None:
                problems.append(f"{path}: macro `crate::{name}!` has no ROOT_MACROS owner layer")
            elif dst in LAYERS:
                if dst != src and dst not in ALLOWED[src]:
                    problems.append(f"{path}: layer '{src}' must not import '{dst}'")
            else:
                problems.append(
                    f"{path}: `crate::{name}` goes through the root facade or a non-layer path; "
                    "import from the canonical layer module"
                )
    return problems


def self_test():
    """The checker must accept a valid tree and reject each kind of violation."""
    ok = {
        "src/vec/dot.rs": "use crate::simd::Backend;\nlet x = crate::mul_diff!(a, b, c, d);",
        "src/fixed/q15.rs": "crate::numconv::ieee::q15_to_f32_exact(x)",
        "src/simd/backend.rs": "use crate::error::CoreError;\nuse fearless_simd::Level;",
        "src/simd/fearless.rs": "use fearless_simd::{Simd, SimdFloat};",
        "src/lib.rs": "pub mod vec;\n#[cfg(feature = \"simd\")]\npub use simd::Backend;",
    }
    assert scan(ok) == [], f"valid tree rejected: {scan(ok)}"
    cases = {
        "upward import (tier 1 -> tier 2)": {"src/numconv/ieee.rs": "use crate::double64::Double64;"},
        "lateral import not allowed (simd -> vec)": {"src/simd/backend.rs": "use crate::vec::dot;"},
        "lateral import not allowed (numconv -> fixed)": {"src/numconv/ieee.rs": "use crate::fixed::q31;"},
        "tier 0 importing anything": {"src/error.rs": "use crate::aligned::Aligned64;"},
        "root-facade import": {"src/vec/dot.rs": "use crate::CoreError;"},
        "unowned root macro": {"src/vec/dot.rs": "crate::unknown_macro!(a)"},
        "root macro of a forbidden layer": {"src/numconv/ieee.rs": "crate::mul_diff!(a, b, c, d)"},
        "logic in lib.rs": {"src/lib.rs": "pub mod vec;\npub fn helper() {}"},
        "module outside the layers": {"src/newmod.rs": "pub fn f() {}"},
        "SIMD library outside the adapter": {"src/vec/dot.rs": "use fearless_simd::Simd;"},
        "SIMD library re-exported by the facade": {"src/lib.rs": "pub use fearless_simd::Level;"},
    }
    for label, tree in cases.items():
        assert scan(tree), f"{label} not rejected"
    hidden = {"src/numconv/ieee.rs": "// use crate::vec::x;\n#[cfg(test)]\nmod t { use crate::vec::y; }"}
    assert scan(hidden) == [], "comments and test modules must be ignored"
    print(f"check-layering self-test: {2 + len(cases)} PASS")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    sources = {p: open(p, encoding="utf-8").read() for p in glob.glob("src/**/*.rs", recursive=True)}
    problems = scan(sources)
    for p in problems:
        print("ERROR:", p)
    print(f"check-layering: {len(problems)} problem(s), 0 known debt(s), {len(sources)} file(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
