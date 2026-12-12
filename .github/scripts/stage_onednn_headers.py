#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stage oneDNN headers from its configured CMake installation manifest."""

import argparse
import re
import shutil
from pathlib import Path

INSTALL = re.compile(
    r'^  file\(INSTALL DESTINATION "\$\{CMAKE_INSTALL_PREFIX\}/(include(?:/[^" ]+)?)" '
    r'TYPE FILE FILES "([^"\n]+)"\)$',
    flags=re.MULTILINE,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('build', type=Path)
    parser.add_argument('install', type=Path)
    args = parser.parse_args()
    approved = ((args.source / 'include').resolve(), (args.build / 'include').resolve())
    staged = set()
    for manifest in sorted(args.build.rglob('cmake_install.cmake')):
        for destination, source in INSTALL.findall(manifest.read_text()):
            path = Path(source).resolve(strict=True)
            if not any(path.is_relative_to(prefix) for prefix in approved):
                raise ValueError(f'Unexpected install input: {path}')
            output = args.install / destination / path.name
            if output in staged:
                raise ValueError(f'Duplicate header installation: {output}')
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, output)
            staged.add(output)
    config = args.install / 'include/oneapi/dnnl/dnnl_config.h'
    version = args.install / 'include/oneapi/dnnl/dnnl_version.h'
    if not {config, version} <= staged:
        raise ValueError('The configured oneDNN install manifest did not stage its generated headers')
    print(f'Staged {len(staged)} oneDNN headers')


if __name__ == '__main__':
    main()
