# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(NOT ENABLE_MP)
    return()
endif()

set(TARGET_NAME openvino_mp_plugin)

set(SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cache_controller.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/compiled_model.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hsm_reader_handler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hsm_section_io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hsm_writer_handler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/infer_request.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mp_config.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/plugin.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/remote_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/version.cpp)

set(HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mp/internal_properties.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mp/itt.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mp/mp_config.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mp/mp_debug.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cache_controller.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/compiled_model.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/device_locks.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hsm_common.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hsm_reader_handler.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hsm_section_io.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hsm_writer_handler.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/infer_request.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/plugin.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/rank_workers.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/remote_context.hpp)

add_subdirectory(src/transformations)

ov_add_plugin(NAME ${TARGET_NAME}
              DEVICE_NAME "MP"
              PSEUDO_DEVICE
              SOURCES ${SOURCES} ${HEADERS}
              VERSION_DEFINES_FOR src/version.cpp
              ADD_CLANG_FORMAT)

target_include_directories(${TARGET_NAME}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(ENABLE_MP_DEBUG_CAPS)
    target_compile_definitions(${TARGET_NAME} PRIVATE MP_DEBUG_CONFIG=1)
endif()

ov_build_target_faster(${TARGET_NAME}
    UNITY
)

find_package(Threads REQUIRED)
target_link_libraries(${TARGET_NAME} PRIVATE
    Threads::Threads
    openvino_mp_transformations
    openvino::runtime::dev)  # transformations/utils/utils.hpp, the collective contract

ov_set_threading_interface_for(${TARGET_NAME})

# must be called after all target_link_libraries
ov_add_api_validator_post_build_step(TARGET ${TARGET_NAME})

set_target_properties(${TARGET_NAME} PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE ${ENABLE_LTO})

if(ENABLE_TESTS)
    add_subdirectory(tests)
endif()
