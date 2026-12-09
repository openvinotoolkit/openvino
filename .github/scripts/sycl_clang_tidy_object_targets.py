#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Select, package and restore compiled objects from the SYCL build jobs."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def recipe_digest(compiler):
    return hashlib.sha256(json.dumps(compiler, separators=(",", ":")).encode()).hexdigest()


def compiler_recipes(ninja, build_dir, targets):
    recipes = {}
    for recipe in subprocess.check_output([*ninja, *targets], cwd=build_dir, text=True).splitlines():
        if " -c " in recipe and " -o " in recipe:
            compiler = shlex.split(recipe)
            output = compiler[compiler.index("-o") + 1]
            if output.endswith(".o"):
                recipes[output] = compiler
    return recipes


def includes_object(part, output):
    # oneDNN took about a third of the object build's cold runtime. Its runner
    # starts with oneDNN and has capacity for about a third of the object work.
    digest = hashlib.sha256(output.encode()).digest()
    onednn_share = int.from_bytes(digest, "big") % 3 == 0
    return onednn_share == (part == "onednn-and-objects")


def package(build_dir, recipes, archive, jobs):
    entries = []
    for output, compiler in recipes.items():
        depfile = compiler[compiler.index("-MF") + 1]
        if depfile != f"{output}.d" or not (build_dir / output).is_file() or not (build_dir / depfile).is_file():
            raise ValueError(f"Missing compiled object or depfile for {output}")
        marker = f"{output}.recipe.sha256"
        (build_dir / marker).write_text(recipe_digest(compiler) + "\n")
        entries.extend((output, depfile, marker))
    subprocess.run(
        ["tar", "--format=pax", "-I", f"pigz -p {jobs}", "-cf", str(archive), "-C", str(build_dir), "--null", "-T", "-"],
        input="\0".join(entries) + "\0",
        text=True,
        check=True,
    )


def restore_object(staged_objects, compiler):
    # Ninja still runs its usual link and records dependencies from the
    # original depfile. The compiler argument check protects the object reuse.
    output = Path(compiler[compiler.index("-o") + 1])
    depfile = Path(compiler[compiler.index("-MF") + 1])
    if output.is_absolute() or ".." in output.parts or depfile != Path(f"{output}.d"):
        raise ValueError(f"Invalid staged object destination {output}")
    expected = (staged_objects / f"{output}.recipe.sha256").read_text().strip()
    if recipe_digest(compiler) != expected:
        raise ValueError(f"Compiler recipe changed for {output}")
    shutil.copyfile(staged_objects / output, output)
    shutil.copyfile(staged_objects / depfile, depfile)


def main():
    if staged_objects := os.getenv("OV_SYCL_STAGED_OBJECTS_DIR"):
        restore_object(Path(staged_objects), sys.argv[1:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", choices=("objects", "onednn-and-objects"), required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()

    ninja = ["ninja", "-f", f"build-{args.config}.ninja", "-t", "commands"]
    recipes = compiler_recipes(ninja, args.build_dir, args.targets)
    selected = {output: recipes[output] for output in sorted(recipes) if includes_object(args.part, output)}
    if not selected:
        parser.error(f"No object targets found for {args.part}")
    if args.archive:
        package(args.build_dir, selected, args.archive, args.jobs)
        return

    plan = subprocess.check_output([*ninja, *selected], cwd=args.build_dir, text=True)
    if any("onednn_gpu_build &&" in recipe and "cmake --build" in recipe for recipe in plan.splitlines()):
        parser.error("The object targets still schedule the oneDNN build")
    print(*selected, sep="\n")


if __name__ == "__main__":
    main()
