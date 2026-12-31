#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""UT-5 / R13: the export surface of libopenvino_runtime_extension.

The exported (dynamic, defined) symbols must be exactly:
  - ov_query_runtime_extension and ov_create_runtime_extensions (create_extensions must not be exported: every loader
    uses ov::Core::add_extension);
  - the developer API: ov::op::extension::ve<N>::* (members, vtable, typeinfo, typeinfo name).
Every operation of ops.yaml with dev_api != false must export its vtable, typeinfo and typeinfo name (an empty
registry is valid: the library then ships the framework only).
The library must have a SONAME, and its NEEDED entries must be libopenvino and system / C++ runtime libraries only (D5).
The SONAME suffix must equal the one of libopenvino next to it: `libopenvino.so.<soversion>` and
`libopenvino_runtime_extension.so.<soversion>` (ov_add_library_version is called unconditionally, and the SOVERSION is
the one of OpenVINO).
Linux only (exits with 77, the ctest skip code, elsewhere).
"""

import argparse
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
SKIP_RETURN_CODE = 77
ENTRY_POINTS = {"ov_query_runtime_extension", "ov_create_runtime_extensions"}
DEV_API_SYMBOL = re.compile(r"^(?:(?:vtable|typeinfo|typeinfo name|VTT|construction vtable) for )?ov::op::extension::ve\d+::")
ALLOWED_NEEDED = re.compile(r"^(libopenvino\.so[.\d]*|libstdc\+\+\.so[.\d]*|libgcc_s\.so[.\d]*|libc\.so[.\d]*|libm\.so[.\d]*|"
                            r"libpthread\.so[.\d]*|libdl\.so[.\d]*|ld-linux[\w.-]*\.so[.\d]*)$")


def load_ops(ops_yaml: Path):
    spec = importlib.util.spec_from_file_location("check_op_completeness", EXT_DIR / "tools" / "check_op_completeness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_ops(ops_yaml)


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def soname_suffix(soname: str):
    """Returns `.so.<soversion>` of a `libX.so.<soversion>` SONAME, or None if it has none."""
    match = re.search(r"\.so\.(.+)$", soname)
    return match.group(0) if match else None


def soname_of(path: Path):
    match = re.search(r"\(SONAME\)\s+Library soname: \[([^\]]+)\]", run("readelf", "-d", str(path)))
    return match.group(1) if match else None


def check_soname_matches_openvino(lib: Path, soname: str) -> list:
    """The version suffix of the extension SONAME must be the one of libopenvino in the same directory."""
    candidates = sorted(p for p in lib.parent.glob("libopenvino.so*") if p.is_file() and p.name.startswith("libopenvino.so"))
    if not candidates:
        # A build without versioning (ENABLE_LIBRARY_VERSIONING=OFF) has plain libopenvino.so as well.
        if soname_suffix(soname) is not None:
            return [f"D21 '{lib.name}' is versioned ('{soname}') while libopenvino next to it is not"]
        return []
    reference = soname_of(candidates[0]) or candidates[0].name
    if soname_suffix(soname) != soname_suffix(reference):
        return [f"D21 the SONAME of '{lib.name}' ('{soname}') and of '{candidates[0].name}' ('{reference}') do not share "
                "the version suffix: the extension must follow the versioning rules of libopenvino "
                "(ov_add_library_version)"]
    return []


def exported_symbols(lib: Path):
    symbols = set()
    for line in run("nm", "-DC", "--defined-only", str(lib)).splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            symbols.add(parts[2])
    return symbols


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--ops-yaml", type=Path, default=EXT_DIR / "ops.yaml")
    args = parser.parse_args()

    if not sys.platform.startswith("linux"):
        print("check_exports: SKIPPED (Linux only)")
        return SKIP_RETURN_CODE

    errors = []
    symbols = exported_symbols(args.lib)

    unexpected = sorted(s for s in symbols if s not in ENTRY_POINTS and not DEV_API_SYMBOL.match(s))
    errors += [f"R13 unexpected exported symbol: {s}" for s in unexpected]
    errors += [f"R13 missing entry point: {s}" for s in sorted(ENTRY_POINTS - symbols)]

    for op in load_ops(args.ops_yaml):
        if op.get("dev_api", "true") == "false":
            continue
        cls = f"ov::op::extension::ve{op['ve']}::{op['type']}"
        for kind in ("vtable for", "typeinfo for", "typeinfo name for"):
            if f"{kind} {cls}" not in symbols:
                errors.append(f"R13 '{kind} {cls}' is not exported (the class cannot be used outside the library)")
        if not any(s.startswith(f"{cls}::{op['type']}(") for s in symbols):
            errors.append(f"R13 no constructor of {cls} is exported")

    dynamic = run("readelf", "-d", str(args.lib))
    soname = re.search(r"\(SONAME\)\s+Library soname: \[([^\]]+)\]", dynamic)
    if not soname:
        errors.append("D21 the library has no SONAME")
    else:
        errors += check_soname_matches_openvino(args.lib, soname.group(1))
    for needed in re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dynamic):
        if not ALLOWED_NEEDED.match(needed):
            errors.append(f"D5 unexpected NEEDED entry: {needed}")

    for e in errors:
        print(e)
    print(f"check_exports: {len(symbols)} exported symbol(s), " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
