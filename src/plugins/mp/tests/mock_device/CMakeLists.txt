# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# The mock rank devices of the MP functional tests: a device plugin of the collective
# contract that runs on the host, with the reference interpreter of the TEMPLATE plugin.
set(TARGET_NAME ov_mp_mock_device)

ov_add_target(
    NAME ${TARGET_NAME}
    TYPE STATIC
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/collectives.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/collectives.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/compiled_model.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/compiled_model.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/context.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/context.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/mock_device.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/plugin.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/plugin.hpp
    ADD_CLANG_FORMAT
    INCLUDES
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}
    LINK_LIBRARIES
        PUBLIC
            openvino::runtime
        PRIVATE
            openvino::runtime::dev
            openvino::interpreter_backend
            common_test_utils
    DEPENDENCIES
        mock_engine)

# An import reads the rank model back from IR.
if(ENABLE_OV_IR_FRONTEND)
    add_dependencies(${TARGET_NAME} openvino_ir_frontend)
endif()
