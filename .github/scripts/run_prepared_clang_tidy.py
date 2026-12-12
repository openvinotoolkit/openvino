#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run the clang-tidy portion of Ninja recipes from a prepared build."""

import argparse
import hashlib
import shlex
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def signature(line):
    if " -c " in line and " -o " in line:
        return tuple(shlex.split(line))
    return line


def analysis_commands(build_dir, prepared_commands, configured_commands, *, inputs_only=False):
    prepared = Counter(map(signature, prepared_commands))
    configured = Counter()
    analysis = []
    for line in configured_commands:
        if " --tidy=" not in line:
            configured[signature(line)] += 1
            continue

        args = shlex.split(line)
        if args[1:3] != ["-E", "__run_co_compile"]:
            raise ValueError(f"Unsupported clang-tidy command: {args[:3]}")
        separator = args.index("--")
        compiler = args[separator + 1 :]
        if not inputs_only:
            obj = build_dir / compiler[compiler.index("-o") + 1]
            if not obj.is_file():
                raise ValueError(f"Prepared object is missing: {obj}")

        launchers = [i for i in range(3, separator) if args[i].startswith("--launcher=")]
        if not launchers:
            configured[tuple(compiler)] += 1
            args.insert(3, "--launcher=/usr/bin/true")
        else:
            (launcher,) = launchers
            if args[launcher] != "--launcher=sccache":
                raise ValueError(f"Unsupported compiler launcher: {args[launcher]}")
            configured[tuple(["sccache", *compiler])] += 1
            args[launcher] = "--launcher=/usr/bin/true"
        analysis.append(args)

    if configured != prepared:
        added = sum((configured - prepared).values())
        removed = sum((prepared - configured).values())
        raise ValueError(f"Prepared and configured Ninja graphs differ ({added} added and {removed} removed commands)")
    if not analysis:
        raise ValueError("No clang-tidy recipes found for the requested targets")
    return analysis


def select_shard(commands, index, count):
    if count == 1:
        return commands

    selected = []
    for command in commands:
        compiler = command[command.index("--") + 1 :]
        output = compiler[compiler.index("-o") + 1]
        digest = hashlib.sha256(output.encode()).digest()
        if int.from_bytes(digest, "big") % count == index:
            selected.append(command)
    return selected


def source_size(build_dir, command):
    compiler = command[command.index("--") + 1 :]
    return (build_dir / compiler[compiler.index("-c") + 1]).stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--prepared-commands", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--inputs-only", action="store_true", help="Allow missing objects when analysis runs alongside compilation")
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--largest-source-first", action="store_true")
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, --shard-count)")

    configured = subprocess.check_output(
        ["ninja", "-f", f"build-{args.config}.ninja", "-t", "commands", *args.targets], cwd=args.build_dir, text=True
    ).splitlines()
    try:
        commands = analysis_commands(args.build_dir, args.prepared_commands.read_text().splitlines(), configured, inputs_only=args.inputs_only)
    except ValueError as error:
        sys.exit(str(error))

    commands = select_shard(commands, args.shard_index, args.shard_count)
    if args.largest_source_first:
        commands.sort(key=lambda command: source_size(args.build_dir, command), reverse=True)
    print(f"Running {len(commands)} clang-tidy recipes from the prepared build", flush=True)

    def run(command):
        return subprocess.run(command, cwd=args.build_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    failed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        for future in as_completed([workers.submit(run, command) for command in commands]):
            result = future.result()
            if result.stdout:
                print(result.stdout.rstrip("\n"), flush=True)
            failed += result.returncode != 0
    if failed:
        sys.exit(f"clang-tidy failed in {failed} of {len(commands)} recipes")


if __name__ == "__main__":
    main()
