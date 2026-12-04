# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME ov_mp_func_tests)

# The plugins are loaded at run time, but must exist before the test runs. The
# rank devices are of type OV_MP_TEST_DEVICE (GPU by default).
set(MP_FUNC_TESTS_DEPENDENCIES openvino_mp_plugin)
if(ENABLE_INTEL_GPU)
    list(APPEND MP_FUNC_TESTS_DEPENDENCIES openvino_intel_gpu_plugin)
endif()

ov_add_test_target(
    NAME ${TARGET_NAME}
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/accuracy_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device_name_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/options_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/serialization_test.cpp
    INCLUDES
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    LINK_LIBRARIES
        openvino::runtime
        openvino::runtime::dev  # the MP plugin's internal properties
        common_test_utils
        gtest
        gtest_main
    DEPENDENCIES
        ${MP_FUNC_TESTS_DEPENDENCIES}
    LABELS
        MP
    CHECK_SOURCES_LISTED)

if(ENABLE_MP_DEBUG_CAPS)
    target_compile_definitions(${TARGET_NAME} PRIVATE ENABLE_MP_DEBUG_CAPS)
endif()
