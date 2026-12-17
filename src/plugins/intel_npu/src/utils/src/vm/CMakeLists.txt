# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME openvino_npu_vm_utils)

set(SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/npu_vm_runtime_api.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mem_ref_type.cpp
)
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${SOURCES})

add_library(${TARGET_NAME} OBJECT ${SOURCES})

set_target_properties(${TARGET_NAME} PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${ENABLE_LTO}
    EXPORT_NAME npu_vm_utils)

ov_add_clang_format_target(${TARGET_NAME}_clang FOR_TARGETS ${TARGET_NAME})

target_include_directories(${TARGET_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${NPU_UTILS_SOURCE_DIR}/include>
        $<TARGET_PROPERTY:openvino::util,INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:openvino::core::dev,INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:openvino::runtime::dev,INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:openvino::intel_npu_vm_runtime,INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:openvino::intel_npu_bytecode_utils,INTERFACE_INCLUDE_DIRECTORIES>
)

target_link_libraries(${TARGET_NAME} PUBLIC
    LevelZero::NPUExt     # contain ze_graph_ext.h for zero_utils.hpp (included by mem_ref_type.cpp)
    openvino::zero_loader # contain level_zero/ze_api.h for zero_utils.hpp (included by mem_ref_type.cpp)
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${TARGET_NAME} PRIVATE OPENVINO_STATIC_LIBRARY)
endif()

# The include directories above use TARGET_PROPERTY expressions instead of
# target_link_libraries, so CMake creates no build-order edge. Level Zero
# headers are copied into the build directory by prepare_ze_headers; without
# this explicit dependency a parallel build may compile ${TARGET_NAME} before
# the headers are copied, causing a missing-header error
# If ENABLE_SYSTEM_LEVEL_ZERO enabled, prepare_ze_headers is not defined
if (TARGET prepare_ze_headers)
    add_dependencies(${TARGET_NAME} prepare_ze_headers)
endif()
