#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Preserve target options and analyze SYCL device and host compiler contexts."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


SDK = Path("/opt/intel/oneapi/compiler/2024.2")


def analyze(args, mode):
    separator = args.index("--") if "--" in args else len(args)
    database = next((arg[3:] for arg in args[:separator] if arg.startswith("-p=")), None)
    if database:
        source = args[-1]
        options = [arg for arg in args[:-1] if arg != "-p=" + database]
        with (Path(database) / "compile_commands.json").open() as stream:
            commands = [
                command for command in json.load(stream) if os.path.abspath(os.path.join(command["directory"], command["file"])) == os.path.abspath(source)
            ]
        if not commands:
            sys.exit("No compilation command for " + source)
        status = 0
        for command in commands:
            argv = command.get("arguments") or shlex.split(command["command"])
            result = subprocess.call(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--sycl-mode=" + mode,
                    *command.get("tidy_args", []),
                    *options,
                    source,
                    "--",
                    *argv,
                ],
                cwd=command["directory"],
            )
            status = result or status
        return status

    host_args = []
    for index, arg in enumerate(args):
        if index > separator and arg == "-fsycl":
            host_args.extend(
                [
                    "-fno-sycl",
                    "-Xclang",
                    "-fsycl-is-host",
                    "-D__SYCL_ANY_DEVICE_HAS_ANY_ASPECT__=1",
                    "-isystem",
                    str(SDK / "include/sycl"),
                    "-isystem",
                    str(SDK / "include/sycl/stl_wrappers"),
                    "-isystem",
                    str(SDK / "include"),
                    "-isystem",
                    str(SDK / "opt/compiler/include"),
                ]
            )
        else:
            host_args.append(arg)
    tidy = str(SDK / "bin/compiler/clang-tidy")
    if mode == "host":
        return subprocess.call([tidy, *host_args])
    sycl = "-fsycl" in args[separator + 1 :]
    if mode == "device":
        return subprocess.call([tidy, *args]) if sycl else 0
    status = subprocess.call([tidy, *args])
    if sycl:
        result = subprocess.call([tidy, *host_args])
        status = result or status
    return status


def main():
    mode = "both"
    args = []
    compiler_args = False
    for arg in sys.argv[1:]:
        if arg == "--":
            compiler_args = True
        if not compiler_args and arg.startswith("--sycl-mode="):
            mode = arg.split("=", 1)[1]
        else:
            args.append(arg)
    if mode not in ("both", "host", "device"):
        sys.exit("Unsupported SYCL analysis mode: " + mode)
    options = args[: args.index("--")] if "--" in args else args
    if "--version" in options:
        # The SDK clang-tidy uses the SDK frontend, whose version CMake must check.
        return subprocess.call([str(SDK / "bin/compiler/clang"), "-cc1", "-version"])
    if any(
        arg.lstrip("-")
        in (
            "list-checks",
            "dump-config",
            "explain-config",
            "verify-config",
            "help",
            "h",
            "help-hidden",
        )
        for arg in options
    ):
        return subprocess.call([str(SDK / "bin/compiler/clang-tidy"), *args])
    return analyze(args, mode)


if __name__ == "__main__":
    sys.exit(main())
