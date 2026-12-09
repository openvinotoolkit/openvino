#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""List object targets for the SYCL build that uses staged oneDNN headers."""

import argparse
import shlex
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()
    command = ["ninja", "-f", f"build-{args.config}.ninja", "-t", "commands"]
    recipes = subprocess.check_output([*command, *args.targets], cwd=args.build_dir, text=True)
    outputs = set()
    for recipe in recipes.splitlines():
        if " -c " in recipe and " -o " in recipe:
            tokens = shlex.split(recipe)
            output = tokens[tokens.index("-o") + 1]
            if output.endswith(".o"):
                outputs.add(output)
    if not outputs:
        parser.error("No object targets found for the SYCL plugin")
    targets = sorted(outputs)
    plan = subprocess.check_output([*command, *targets], cwd=args.build_dir, text=True)
    if any("onednn_gpu_build &&" in recipe and "cmake --build" in recipe for recipe in plan.splitlines()):
        parser.error("The object targets still schedule the oneDNN build")
    print(*targets, sep="\n")


if __name__ == "__main__":
    main()
