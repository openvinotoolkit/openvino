# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# The MP transformations. Depend on OpenVINO core only, the collective ops included.
set(TARGET_NAME openvino_mp_transformations)

ov_add_target(
    NAME ${TARGET_NAME}
    TYPE STATIC
    ADD_CLANG_FORMAT
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/include/mp_transformations/analyzer.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/include/mp_transformations/annotations.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/include/mp_transformations/rank_passes.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/include/mp_transformations/rank_weights.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/include/mp_transformations/verifier.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/analyzer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/annotations.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/attention_blocks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/block_utils.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/block_utils.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/itt.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/linear_attention_blocks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/mlp_blocks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/moe_blocks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/rank_passes.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/rank_weights.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/verifier.cpp
    INCLUDES
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    LINK_LIBRARIES
        PUBLIC
            openvino::runtime::dev)

set_target_properties(${TARGET_NAME} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${ENABLE_LTO})

ov_mark_target_as_cc(${TARGET_NAME})

ov_install_static_lib(${TARGET_NAME} ${OV_CPACK_COMP_CORE})
