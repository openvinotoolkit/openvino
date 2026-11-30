#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run the official LLVM runner with every clang-tidy context of the selected targets."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


def main():
    database = Path(os.environ["BUILD_DIR"]) / "clang-tidy"
    database.mkdir(parents=True, exist_ok=True)
    with (database / "targets.json").open("w") as stream:
        subprocess.run(
            [
                "ninja",
                "-C",
                os.environ["BUILD_DIR"],
                "-f",
                "build-" + os.environ["CMAKE_BUILD_TYPE"] + ".ninja",
                "-t",
                "compdb-targets",
                *shlex.split(os.environ["BUILD_TARGET"]),
            ],
            stdout=stream,
            check=True,
        )

    commands = []
    profiles = set()
    use_target_options = os.environ["USE_TARGET_OPTIONS"] == "true"
    with (database / "targets.json").open() as stream:
        for command in json.load(stream):
            argv = shlex.split(command["command"])
            tidy = next((arg for arg in argv if arg.startswith("--tidy=")), None)
            if tidy is None:
                continue
            tidy_command = tidy.split("=", 1)[1].split(";")
            if use_target_options and os.path.realpath(tidy_command[0]) != os.path.realpath(os.environ["CLANG_TIDY"]):
                sys.exit("Selected commands use a different clang-tidy binary")
            command["arguments"] = argv[argv.index("--") + 1 :]
            profiles.add(tuple(tidy_command[1:]))
            if not use_target_options:
                # The SYCL adapter reads each target's options from command metadata.
                command["tidy_args"] = tidy_command[1:]
            del command["command"]
            commands.append(command)
    if not commands:
        sys.exit("No clang-tidy commands in the selected target")
    with (database / "compile_commands.json").open("w") as stream:
        json.dump(commands, stream)

    runner = [
        os.environ["RUN_CLANG_TIDY"],
        "-clang-tidy-binary",
        os.environ["CLANG_TIDY"],
        "-p",
        str(database),
        "-j",
        os.environ["CMAKE_BUILD_PARALLEL_LEVEL"],
    ]
    if use_target_options:
        if len(profiles) != 1:
            sys.exit("Selected commands have different clang-tidy options")
        for option in profiles.pop():
            name, separator, value = option.partition("=")
            if not separator or name not in ("--extra-arg", "--extra-arg-before"):
                sys.exit("Unsupported clang-tidy option: " + option)
            runner.append(name[1:] + "=" + value)
    print(f"Analyzing {len(commands)} commands", flush=True)
    return subprocess.call(runner)


if __name__ == "__main__":
    sys.exit(main())
