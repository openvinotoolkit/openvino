# Copyright (C) 2018-2026 Intel Corporation.
# SPDX-License-Identifier: Apache 2.0
#

add_subdirectory(bytecode_interpreter)
add_subdirectory(common)
add_subdirectory(compile_tool)
add_subdirectory(app_npu_compilation_target)
add_subdirectory(single-image-test)

if (ENABLE_INTEL_NPU_PROTOPIPE)
    add_subdirectory(protopipe)
endif()
