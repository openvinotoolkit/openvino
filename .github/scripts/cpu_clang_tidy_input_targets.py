#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""List the generated sources and headers required for CPU clang-tidy."""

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
    build_dir = args.build_dir.resolve()
    command = ["ninja", "-f", f"build-{args.config}.ninja", "-t", "commands"]
    recipes = subprocess.check_output([*command, *args.targets], cwd=build_dir, text=True).splitlines()
    inputs = {f"src/inference/{args.config}/ov_plugins.hpp"}
    for recipe in recipes:
        if " -c " in recipe and " -o " in recipe:
            tokens = shlex.split(recipe)
            source = build_dir / tokens[tokens.index("-c") + 1]
            if source.is_relative_to(build_dir):
                inputs.add(str(source.relative_to(build_dir)))
    targets = sorted(inputs)
    plan = subprocess.check_output([*command, *targets], cwd=build_dir, text=True).splitlines()
    if any(" -c " in recipe and " -o " in recipe for recipe in plan):
        parser.error("The CPU input targets still schedule compilation")
    print(*targets, sep="\n")


if __name__ == "__main__":
    main()
