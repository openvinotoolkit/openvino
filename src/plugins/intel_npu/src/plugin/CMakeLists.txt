# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

include(${CMAKE_CURRENT_SOURCE_DIR}/sources.cmake)

set(NPU_PLUGIN_TARGET "openvino_intel_npu_plugin")
set(NPU_PLUGIN_ENGINE_SOURCE_FILE "src/plugin.cpp")
set(TARGET_NAME ${NPU_PLUGIN_TARGET})

set(MEGAKERNEL_PATH_SOURCES)
if(ENABLE_INTEL_NPU_MEGAKERNEL)
    set(MEGAKERNEL_PATH_SOURCES ${MEGAKERNEL_SOURCES})
endif()

#
# Plugin library
#

ov_add_plugin(NAME ${NPU_PLUGIN_TARGET}
    DEVICE_NAME ${NPU_DEVICE_NAME}
    SOURCES ${SOURCES} ${NPUW_SOURCES} ${MEGAKERNEL_PATH_SOURCES}
    VERSION_DEFINES_FOR ${NPU_PLUGIN_ENGINE_SOURCE_FILE}
)

if(ENABLE_INTEL_NPU_MEGAKERNEL)
    target_compile_definitions(${TARGET_NAME} PRIVATE ENABLE_INTEL_NPU_MEGAKERNEL)

    # The graph launch fills the kernel wrapper's control block and runtime memory (kernel_wrapper_defines.hpp of generic_compute)
    set(NPU_KERNEL_WRAPPER_INCLUDE "" CACHE PATH "Directory with kernel_wrapper_defines.hpp (generic_compute src/shared/include)")
    if(NOT NPU_KERNEL_WRAPPER_INCLUDE)
        message(FATAL_ERROR "ENABLE_INTEL_NPU_MEGAKERNEL: set NPU_KERNEL_WRAPPER_INCLUDE to the generic_compute directory with kernel_wrapper_defines.hpp")
    endif()
    target_include_directories(${TARGET_NAME} SYSTEM PRIVATE "${NPU_KERNEL_WRAPPER_INCLUDE}")

    # model.json is read with nlohmann/json (header-only: its include directory, not a link dependency, so the static
    # plugin export does not need it installed)
    target_include_directories(${TARGET_NAME} SYSTEM PRIVATE
        $<TARGET_PROPERTY:nlohmann_json::nlohmann_json,INTERFACE_INCLUDE_DIRECTORIES>)
endif()

set_target_properties(${TARGET_NAME} PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE ${ENABLE_LTO})
ov_add_clang_format_target(${TARGET_NAME}_clang FOR_TARGETS ${TARGET_NAME})

# rtti.hpp applies __attribute__((visibility("hidden"))) to static member functions.
# GCC 13+ warns about this with -Wattributes. All transformation files are affected;
# existing ones escape only because incremental CI caches their .o files.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${TARGET_NAME} PRIVATE -Wno-attributes)
endif()

target_link_libraries(${TARGET_NAME}
    PRIVATE
        openvino_npu_common
        openvino_npu_compiler_adapter
        openvino_npu_level_zero_backend
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${TARGET_NAME} PRIVATE OPENVINO_STATIC_LIBRARY)
endif()

target_link_libraries(${TARGET_NAME}
    PRIVATE
        openvino::npu_al
        openvino::reference
        openvino::npu_ops
)

# Embed objects directly instead of target_link_libraries so the static plugin export does not require
# openvino_npu_transformations to be installed
target_sources(${TARGET_NAME} PRIVATE $<TARGET_OBJECTS:openvino_npu_transformations>)

target_include_directories(${TARGET_NAME}
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/>
        $<TARGET_PROPERTY:openvino_npu_transformations,INTERFACE_INCLUDE_DIRECTORIES>
)

cross_compiled_file(${TARGET_NAME}
        ARCH AVX2 ANY
                    npuw/util_xarch.cpp
        API         npuw/util_xarch.hpp
        NAME        unpack_i4i8 unpack_u4i8 unpack_i4f16 unpack_i4f16_scale unpack_i4f16_z unpack_u4f16 unpack_u4f16_scale_zp unpack_u4f16_asymm_zp unpack_u4f16_z unpack_u4f32 unpack_i8f16 unpack_i8f16_scale unpack_i8f16_zp unpack_u8f16 to_f16 copy_row_as_column transpose_i4 transpose_f16 transpose_f32 unpack_f8f16_scale subtract_128 rerotate_f16_rows
        NAMESPACE   ov::npuw::util::XARCH
)

ov_add_api_validator_post_build_step(TARGET ${NPU_PLUGIN_TARGET})

if(BUILD_SHARED_LIBS)
    add_dependencies(${TARGET_NAME} openvino_intel_npu_vm_runtime)
endif()
