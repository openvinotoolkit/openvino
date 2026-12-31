#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests cmake/version_script.map with the real linker.

A small library is linked with the version script. It defines the namespaces ve1 and ve10 (exported), and gpu, kernels
and a namespace that only starts with "ve" (hidden). The following must hold:
  - member functions (const and non-const), constructors, destructors, vtable, typeinfo and typeinfo name of the
    ve<N> classes are exported (GNU ld matches quoted patterns literally: the data symbols need mangled patterns);
  - nothing outside ov::op::extension::ve<N> and the two entry points is exported.
Linux only (exits with 77, the ctest skip code, elsewhere).
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
SKIP_RETURN_CODE = 77

SOURCE = """
namespace ov::op::extension::ve1 {
struct A { virtual ~A(); virtual int f() const; int g(); int h() const; };
A::~A() {}
int A::f() const { return 1; }
int A::g() { return 2; }
int A::h() const { return 3; }
}
namespace ov::op::extension::ve10 {
struct B { virtual ~B(); int g() const; };
B::~B() {}
int B::g() const { return 2; }
}
namespace ov::op::extension::gpu { struct Hidden { virtual ~Hidden(); }; Hidden::~Hidden() {} int hidden() { return 3; } }
namespace ov::op::extension::kernels { int kernel() { return 4; } }
namespace ov::op::extension::version_x { struct V { virtual ~V(); }; V::~V() {} int vx() { return 5; } }
extern "C" int create_extensions() { return 0; }
extern "C" int ov_query_runtime_extension() { return 0; }
extern "C" int ov_create_runtime_extensions() { return 0; }
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cxx", default="c++")
    parser.add_argument("--version-script", type=Path, default=EXT_DIR / "cmake" / "version_script.map")
    args = parser.parse_args()

    if not sys.platform.startswith("linux"):
        print("test_version_script: SKIPPED (Linux only)")
        return SKIP_RETURN_CODE

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "lib.cpp"
        lib = Path(tmp) / "liblib.so"
        src.write_text(SOURCE)
        subprocess.run([args.cxx, "-std=c++17", "-fPIC", "-shared", f"-Wl,--version-script={args.version_script}",
                        str(src), "-o", str(lib)], check=True)
        out = subprocess.run(["nm", "-DC", "--defined-only", str(lib)], check=True, capture_output=True, text=True).stdout
    symbols = {line.split(None, 2)[2] for line in out.splitlines() if len(line.split(None, 2)) == 3}

    errors = []
    required = [
        "ov_query_runtime_extension",
        "ov_create_runtime_extensions",
        "ov::op::extension::ve1::A::g()",
        "ov::op::extension::ve1::A::f() const",
        "ov::op::extension::ve1::A::h() const",
        "ov::op::extension::ve10::B::g() const",
        "vtable for ov::op::extension::ve1::A",
        "typeinfo for ov::op::extension::ve1::A",
        "typeinfo name for ov::op::extension::ve1::A",
        "vtable for ov::op::extension::ve10::B",
        "typeinfo for ov::op::extension::ve10::B",
        "typeinfo name for ov::op::extension::ve10::B",
    ]
    errors += [f"not exported: {s}" for s in required if s not in symbols]
    for s in sorted(symbols):
        outside = ("ov_query_runtime_extension", "ov_create_runtime_extensions")
        if s not in outside and "ov::op::extension::ve1::" not in s and "ov::op::extension::ve10::" not in s:
            errors.append(f"exported but must be hidden: {s}")
    for e in errors:
        print(e)
    print("test_version_script: " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
