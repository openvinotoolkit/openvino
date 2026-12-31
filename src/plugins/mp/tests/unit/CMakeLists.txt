# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME ov_mp_unit_tests)

# A static OpenVINO links the MP plugin, these helpers included, into every test.
if(BUILD_SHARED_LIBS)
    set(MP_PLUGIN_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/../../src/cache_controller.cpp
                          ${CMAKE_CURRENT_SOURCE_DIR}/../../src/hsm_reader_handler.cpp
                          ${CMAKE_CURRENT_SOURCE_DIR}/../../src/hsm_section_io.cpp)
endif()

ov_add_test_target(
    NAME ${TARGET_NAME}
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/analyzer_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/annotations_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/block_utils_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cache_controller_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hsm_reader_handler_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hsm_section_io_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/rank_passes_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/rank_weights_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/rank_workers_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/verifier_test.cpp
        ${MP_PLUGIN_SOURCES}
    INCLUDES
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/transformations/src
    LINK_LIBRARIES
        openvino_mp_transformations
        openvino::runtime::dev
        common_test_utils
        gtest_main
    ADD_CLANG_FORMAT
    LABELS
        MP
    CHECK_SOURCES_LISTED)

if(ENABLE_MP_DEBUG_CAPS)
    target_compile_definitions(${TARGET_NAME} PRIVATE MP_DEBUG_CONFIG=1)
endif()
