# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME openvino_c)

add_definitions(-DIN_OV_COMPONENT)

set(SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/common.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_auto_property.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_common.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_compiled_model.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_core.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_dimension.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_infer_request.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_model.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_partial_shape.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_prepostprocess.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_property.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_rank.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_remote_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_shape.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_tensor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_util.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ov_variable_state.cpp
)

set(HEADERS
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/auto/properties.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/deprecated.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/gpu/gpu_plugin_properties.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/openvino.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_common.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_compiled_model.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_core.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_dimension.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_infer_request.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_layout.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_model.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_node.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_partial_shape.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_prepostprocess.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_property.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_rank.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_remote_context.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_shape.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_tensor.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_util.h
    ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/c/ov_variable_state.h
)

# create library
add_library(${TARGET_NAME} ${HEADERS} ${SOURCES})
add_library(openvino::runtime::c ALIAS ${TARGET_NAME})

target_link_libraries(${TARGET_NAME} PRIVATE openvino openvino::util)

target_include_directories(${TARGET_NAME} PUBLIC
    $<BUILD_INTERFACE:${OpenVINO_C_API_SOURCE_DIR}/include>)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${TARGET_NAME} PUBLIC OPENVINO_STATIC_LIBRARY)
endif()

ov_add_clang_format_target(${TARGET_NAME}_clang FOR_SOURCES ${HEADERS} ${SOURCES})

set_target_properties(${TARGET_NAME} PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE ${ENABLE_LTO})

ov_add_vs_version_file(NAME ${TARGET_NAME}
    FILEDESCRIPTION "OpenVINO C API Core Runtime library")

ov_set_install_rpath(${TARGET_NAME}
                     # openvino_c installed in the same directory as openvino
                     ${OV_CPACK_RUNTIMEDIR} ${OV_CPACK_RUNTIMEDIR})

# export

set_target_properties(${TARGET_NAME} PROPERTIES EXPORT_NAME runtime::c)

ov_add_library_version(${TARGET_NAME})

export(TARGETS ${TARGET_NAME} NAMESPACE openvino::
       APPEND FILE "${CMAKE_BINARY_DIR}/OpenVINOTargets.cmake")

# install

ov_cpack_add_component(${OV_CPACK_COMP_CORE_C} HIDDEN)
ov_cpack_add_component(${OV_CPACK_COMP_CORE_C_DEV} HIDDEN)

if(BUILD_SHARED_LIBS)
    set(archive_comp CORE_C_DEV)
else()
    set(archive_comp CORE_C)
endif()

install(TARGETS ${TARGET_NAME} EXPORT OpenVINOTargets
        RUNTIME DESTINATION ${OV_CPACK_RUNTIMEDIR} COMPONENT ${OV_CPACK_COMP_CORE_C} ${OV_CPACK_COMP_CORE_C_EXCLUDE_ALL}
        ARCHIVE DESTINATION ${OV_CPACK_ARCHIVEDIR} COMPONENT ${OV_CPACK_COMP_${archive_comp}} ${OV_CPACK_COMP_${archive_comp}_EXCLUDE_ALL}
        LIBRARY DESTINATION ${OV_CPACK_LIBRARYDIR} COMPONENT ${OV_CPACK_COMP_CORE_C} ${OV_CPACK_COMP_CORE_C_EXCLUDE_ALL}
        NAMELINK_COMPONENT ${OV_CPACK_COMP_LINKS} ${OV_CPACK_COMP_LINKS_EXCLUDE_ALL}
        INCLUDES DESTINATION ${OV_CPACK_INCLUDEDIR})

ov_install_pdb(${TARGET_NAME})

ov_build_target_faster(${TARGET_NAME} PCH)

install(DIRECTORY ${OpenVINO_C_API_SOURCE_DIR}/include/openvino/
        DESTINATION ${OV_CPACK_INCLUDEDIR}/openvino
        COMPONENT ${OV_CPACK_COMP_CORE_C_DEV}
        ${OV_CPACK_COMP_CORE_C_DEV_EXCLUDE_ALL})
