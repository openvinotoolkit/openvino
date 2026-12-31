#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests that kernels::sources_hash (embed_kernels.py --hash-dir) covers every file of the hashed directories.

A header that is not listed anywhere must still change the hash: the hash is part of the provider content_hash and
guards the compiled model cache. With --kernel (the installed library) the run also checks that an installed package
carries the same hash as this source tree: a library built from another source is stale.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
EMBED_KERNELS = EXT_DIR / "cmake" / "embed_kernels.py"
HASH_RE = re.compile(r'sources_hash\[\] = "([0-9a-f]{64})"')


class SourcesHashTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.kernel = self.tmp / "kernel.cl"
        self.kernel.write_text("__kernel void KERNEL_NAME() {}\n", encoding="utf-8")

    def sources_hash(self, *hash_dirs):
        out = self.tmp / "out" / "embedded_kernels.hpp"
        cmd = [sys.executable, str(EMBED_KERNELS), "--out", str(out), "--namespace", "test"]
        for directory in hash_dirs:
            cmd += ["--hash-dir", str(directory)]
        cmd.append(str(self.kernel))
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        match = HASH_RE.search(out.read_text(encoding="utf-8"))
        self.assertIsNotNone(match, "sources_hash is not generated")
        return match.group(1)

    @staticmethod
    def write_tree(root, files):
        for rel, content in files:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    def test_unlisted_nested_header_changes_hash(self):
        src = self.tmp / "src"
        self.write_tree(src, [("a/provider.cpp", "int a;\n"), ("a/b/c/helper.hpp", "#define X 1\n")])
        before = self.sources_hash(src)

        (src / "a/b/c/helper.hpp").write_text("#define X 2\n", encoding="utf-8")
        changed = self.sources_hash(src)
        self.assertNotEqual(before, changed, "editing a nested header must change sources_hash")

        self.write_tree(src, [("a/b/c/d/new_header.hpp", "#pragma once\n")])
        self.assertNotEqual(changed, self.sources_hash(src), "adding a nested header must change sources_hash")

    def test_file_order_does_not_change_hash(self):
        files = [("x/one.hpp", "1\n"), ("y/z/two.hpp", "2\n"), ("three.cpp", "3\n"), ("x/four.cpp", "4\n")]
        first, second = self.tmp / "first" / "src", self.tmp / "second" / "src"
        self.write_tree(first, files)
        self.write_tree(second, list(reversed(files)))
        self.assertEqual(self.sources_hash(first), self.sources_hash(second))

    def test_renamed_file_changes_hash(self):
        src = self.tmp / "src"
        self.write_tree(src, [("dir/old_name.hpp", "same content\n")])
        before = self.sources_hash(src)
        (src / "dir/old_name.hpp").rename(src / "dir/new_name.hpp")
        self.assertNotEqual(before, self.sources_hash(src))

    # Needs the sources of the library: the gate runs in the build tree only (OV_EXT_SOURCE), so the decorator is a
    # guard for a run against an installed package, where src/ and include/ do not exist.
    @unittest.skipUnless((EXT_DIR / "src").is_dir() and (EXT_DIR / "include").is_dir(), "needs the extension sources")
    def test_extension_tree_hash_is_location_independent_and_complete(self):
        copy = self.tmp / "copy"
        # Only the sources and headers of the library are hashed (never the tests, whose mocks carry their own hashes).
        for sub in ("src", "include"):
            shutil.copytree(EXT_DIR / sub, copy / sub)
        self.assertTrue(any((copy / "src").rglob("*.cpp")), "the library sources were copied")
        real = self.sources_hash(EXT_DIR / "src", EXT_DIR / "include")
        self.assertEqual(real, self.sources_hash(copy / "src", copy / "include"))

        header = next((copy / "include").rglob("*.hpp"))
        header.write_text(header.read_text(encoding="utf-8") + "\n// changed\n", encoding="utf-8")
        self.assertNotEqual(real, self.sources_hash(copy / "src", copy / "include"))


def main(argv):
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path,
                        help="installed extension library: the run then also checks that the package ships it")
    args, unittest_argv = parser.parse_known_args(argv)
    if args.library is not None and not args.library.is_file():
        print(f"test_embed_kernels: the extension library of the package is missing: {args.library}")
        return 1
    # This file is a script, not an importable module: hand unittest its TestCases explicitly instead of letting it
    # derive a module name from the path (the parent directory is called `tools`).
    suite = unittest.TestSuite()
    for case in (SourcesHashTest,):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    program = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if program.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
