# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME ov_mp_func_tests)

# The collective contract the mock rank devices meet; compiled here rather than linked
# with the shared tests, whose main writes test reports.
set(MP_CONTRACT_TESTS_DIR ${OpenVINO_SOURCE_DIR}/src/tests/functional/plugin/shared)

# The ranks run on the mock rank devices (../mock_device). The MP plugin is loaded
# at run time, but must exist before the test runs.
ov_add_test_target(
    NAME ${TARGET_NAME}
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/accuracy_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device_name_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device_properties_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/mock_device_contract_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/options_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/serialization_test.cpp
        ${MP_CONTRACT_TESTS_DIR}/src/behavior/mp/collective_contract.cpp
    INCLUDES
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${MP_CONTRACT_TESTS_DIR}/include
    LINK_LIBRARIES
        openvino::runtime
        openvino::runtime::dev  # the MP plugin's internal properties
        ov_mp_mock_device
        common_test_utils
        gtest
        gtest_main
    DEPENDENCIES
        openvino_mp_plugin
    ADD_CLANG_FORMAT
    LABELS
        MP
    CHECK_SOURCES_LISTED)

if(ENABLE_MP_DEBUG_CAPS)
    target_compile_definitions(${TARGET_NAME} PRIVATE ENABLE_MP_DEBUG_CAPS)
endif()
