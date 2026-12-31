// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A library that defines no extension entry point of its own: it exists to check that the loader only accepts the entry
// points of the library it opens, never one a dependency library exports (on Linux the loader sees the symbol tables of
// the whole dependency closure). The library links the extension library of the build, which does export them and is kept
// in the dependency list with --no-as-needed (src/extension/tests/CMakeLists.txt), so the symbol lookup of the process
// finds the entry point through this library's handle while nothing here defines it.

int ov_runtime_ext_mock_plain_library_marker() {
    return 0;
}
