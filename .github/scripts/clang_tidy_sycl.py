#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Adapt native CMake clang-tidy commands to the SDK's host/device analysis."""

import subprocess
import sys


SDK = "/opt/intel/oneapi/compiler/2024.2"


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

    separator = args.index("--") if "--" in args else len(args)
    if "--version" in args[:separator]:
        return subprocess.call([SDK + "/bin/compiler/clang", "-cc1", "-version"])
    tidy = SDK + "/bin/compiler/clang-tidy"
    if separator == len(args):
        return subprocess.call([tidy, *args])

    host_flags = ["-fno-sycl", "-Xclang", "-fsycl-is-host", "-D__SYCL_ANY_DEVICE_HAS_ANY_ASPECT__=1"]
    for directory in ("include/sycl", "include/sycl/stl_wrappers", "include", "opt/compiler/include"):
        host_flags.extend(["-isystem", SDK + "/" + directory])
    host_args = []
    for index, arg in enumerate(args):
        host_args.extend(host_flags if index > separator and arg == "-fsycl" else [arg])

    sycl = "-fsycl" in args[separator + 1 :]
    if mode == "host":
        return subprocess.call([tidy, *host_args])
    if mode == "device":
        return subprocess.call([tidy, *args]) if sycl else 0
    status = subprocess.call([tidy, *args])
    if sycl:
        status = subprocess.call([tidy, *host_args]) or status
    return status


if __name__ == "__main__":
    sys.exit(main())
