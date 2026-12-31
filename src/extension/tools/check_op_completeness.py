#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R6: every op registered in src/extension/ops.yaml is complete (files, IR version, entry registration, tests).

An empty registry (`ops:` with no entries, or the flow form `ops: []`) is valid: the library then ships the framework
only and has no operation of its own. The check prints `0 op(s), OK`.
"""

import re
import sys
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
BASE_CLASS = "ov::op::Op"


def class_bases(header: str, name: str):
    """Returns the base classes of `class|struct name` declared in the header, or None if it is not found."""
    match = re.search(rf"\b(?:class|struct)\s+(?:[A-Z][A-Z0-9_]*\s+)?{re.escape(name)}\b\s*(?:final\s*)?:\s*([^{{;]+)\{{", header)
    if not match:
        return None
    return [re.sub(r"^(?:public|protected|private)\s+", "", base.strip()).lstrip(":") for base in match.group(1).split(",")]


def parse_value(raw: str):
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        return [item.strip() for item in raw[1:-1].split(",") if item.strip()]
    return raw


# The registry key, with no entry (block form) or with the flow form of an empty sequence.
EMPTY_OPS = {"ops:", "ops: []"}

# Every key an op entry may carry: the required ones plus the optional ones the checkers read (`gpu_provider` here and
# in the GPU check below, `dev_api` in check_exports.py). `status` and `gpu_passes` are documentation: an unknown key is
# silently ignored by every checker, so it is reported as a typo instead.
REQUIRED_KEYS = ("type", "ve", "base", "min_ov", "devices", "header", "source", "spec", "tests")
OPTIONAL_KEYS = ("gpu_provider", "dev_api", "status", "gpu_passes")


def parse_ops(path: Path) -> list:
    """Parses the restricted flat YAML format used by ops.yaml (no external dependency)."""
    ops = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].rstrip()
        if not stripped.strip() or stripped.strip() in EMPTY_OPS:
            continue
        item = stripped.strip()
        if item.startswith("- "):
            ops.append({})
            item = item[2:]
        if not ops:
            raise ValueError(f"unexpected line in {path.name}: {line}")
        key, sep, value = item.partition(":")
        if not sep:
            raise ValueError(f"expected 'key: value' in {path.name}: {line}")
        ops[-1][key.strip()] = parse_value(value)
    return ops


def check_op(op: dict) -> list:
    errors = []
    name = op.get("type", "<unnamed>")

    def err(msg):
        errors.append(f"R6 {name}: {msg}")

    for key in REQUIRED_KEYS:
        if key not in op:
            err(f"missing key '{key}'")
    for key in op:
        if key not in REQUIRED_KEYS and key not in OPTIONAL_KEYS:
            err(f"unknown key '{key}'")
    if errors:
        return errors

    files = [op["header"], op["source"], op["spec"]] + list(op["tests"])
    if "GPU" in op["devices"]:
        if "gpu_provider" not in op:
            err("GPU listed in devices but no gpu_provider")
        else:
            files.append(op["gpu_provider"])
    for rel in files:
        if not (EXT_DIR / rel).is_file():
            err(f"missing file {rel}")
    if errors:
        return errors

    header = (EXT_DIR / op["header"]).read_text(encoding="utf-8")
    if not re.search(rf'OPENVINO_OP\(\s*"{re.escape(name)}"\s*,\s*"ve{op["ve"]}"', header):
        err(f'{op["header"]} does not declare OPENVINO_OP("{name}", "ve{op["ve"]}")')
    if f"namespace ov::op::extension::ve{op['ve']}" not in header:
        err(f"{op['header']} is not in namespace ov::op::extension::ve{op['ve']}")

    # Extension ops derive directly from ov::op::Op: the GPU plugin binds an operation that derives from a built-in
    # operation to the built-in implementation (and rejects it when a provider exists), see AGENTS.md.
    if op["base"] != BASE_CLASS:
        err(f"base must be {BASE_CLASS} (extension ops derive directly from it), got '{op['base']}'")
    bases = class_bases(header, name)
    if bases is None:
        err(f"{op['header']} does not declare class {name} with a base class")
    elif bases != [BASE_CLASS]:
        err(f"{name} must derive directly from {BASE_CLASS} (only), got: {', '.join(bases)}")

    entry = (EXT_DIR / "src" / "extension_entry.cpp").read_text(encoding="utf-8")
    if not re.search(rf"OpExtension<[^>]*\b{re.escape(name)}\b", entry):
        err("not registered with ov::OpExtension in src/extension_entry.cpp")

    if "GPU" in op["devices"]:
        binder_rel = "src/gpu/binder/gpu_runtime_kernel_extension.cpp"
        binder_path = EXT_DIR / binder_rel
        registered = re.compile(rf"\b{re.escape(name)}::get_type_info_static\s*\(\)")
        if not binder_path.is_file():
            err(f"missing file {binder_rel}")
        elif not registered.search(binder_path.read_text(encoding="utf-8")):
            err(f"GPU provider is not registered: {binder_rel} does not use {name}::get_type_info_static()")

    tests = "".join((EXT_DIR / t).read_text(encoding="utf-8") for t in op["tests"])
    if name not in tests:
        err("not referenced by its tests")
    return errors


def main() -> int:
    errors = []
    try:
        ops = parse_ops(EXT_DIR / "ops.yaml")
    except (OSError, ValueError) as e:
        print(f"check_op_completeness: {e}")
        return 1
    types = [op.get("type") for op in ops]
    for dup in {t for t in types if types.count(t) > 1}:
        errors.append(f"R6 {dup}: registered more than once")
    for op in ops:
        errors += check_op(op)
    for e in errors:
        print(e)
    print(f"check_op_completeness: {len(ops)} op(s), " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
