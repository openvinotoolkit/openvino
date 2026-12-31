# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if (MSVC)
    # NPU plugin tests don't have macros that have `defined`
    # in their expansion
    ov_add_compiler_flags(/wd5105)
endif()
if(ENABLE_FUNCTIONAL_TESTS)
    add_subdirectory(functional)
endif()
add_subdirectory(unit)
