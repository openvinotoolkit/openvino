# Copyright (C) 2018-2026 Intel Corporation SPDX-License-Identifier: Apache-2.0
#

if(ENABLE_LTO)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

if(SUGGEST_OVERRIDE_SUPPORTED)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-suggest-override")
endif()

set(TARGET_NAME ov_npu_func_tests)
set(OPTIONAL_FUNC_TESTS_INCLUDES "")
set(OPTIONAL_FUNC_TESTS_LIBS "")

set(SKIP_CONFIG "npu_skip_func_tests.xml")
set(SKIP_CONFIG_PATH ${CMAKE_CURRENT_SOURCE_DIR}/shared_tests_instances/${SKIP_CONFIG})

list(APPEND OPTIONAL_FUNC_TESTS_INCLUDES
      "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/compiler_adapter/include"
      "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/include"
      "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/utils/src/vm_runtime/vm_runtime/src/utils"
)

list(APPEND OPTIONAL_FUNC_TESTS_LIBS openvino_npu_common openvino_npu_compiler_adapter
      openvino_npu_level_zero_backend openvino_npu_zero_utils openvino_npu_logger_utils)

include(sources.cmake)

ov_add_test_target(
  NAME
  ${TARGET_NAME}
  SOURCES ${OV_NPU_FUNCTIONAL_TEST_SOURCES}
  INCLUDES
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${OPTIONAL_FUNC_TESTS_INCLUDES}
  "${CMAKE_CURRENT_SOURCE_DIR}/shared_tests_instances"
  "${CMAKE_CURRENT_SOURCE_DIR}/behavior"
  "${CMAKE_CURRENT_SOURCE_DIR}/internal"
  OBJECT_FILES
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/read_write.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/hsm_sections_registry.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/cre.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/compiler_schedule_instance_evaluator.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/batch_size_section.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/compiler_schedules_sections.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/io_layouts_section.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/encrypted_schedules_flag_section.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/runtime_requirements.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/isection.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/isection_type_evaluator.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/single_section_instance_evaluator.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/section_type.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/hsm_format/section_id.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/async_infer_request.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/blob_source.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/compiled_model.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/compiled_model_property_manager.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/metadata.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/compiler_option_support_helper.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/major_minor_version.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/plugin_property_manager.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/runtime_requirements_validation.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/remote_context.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/transformations.cpp"
  "${OpenVINO_SOURCE_DIR}/src/plugins/intel_npu/src/plugin/src/executor.cpp"
  LINK_LIBRARIES
  ${OPTIONAL_FUNC_TESTS_LIBS}
  openvino::func_test_utils
  openvino::funcSharedTests
  openvino::format_reader
  openvino::reference
  openvino::runtime
  openvino::npu_al
  openvino::intel_npu_vm_runtime
  CHECK_SOURCES_EXCLUDE_FILES ${OV_NPU_FUNCTIONAL_TEST_CHECK_SOURCES_EXCLUDE_FILES}
  CHECK_SOURCES_LISTED)

if(ENABLE_INTEL_CPU)
    add_dependencies(${TARGET_NAME} openvino_intel_cpu_plugin)
    target_compile_definitions(${TARGET_NAME} PRIVATE WITH_CPU_PLUGIN)
endif()

if(ENABLE_OV_ONNX_FRONTEND)
    add_dependencies(${TARGET_NAME} openvino_onnx_frontend)
endif()

if(WIN32)
    target_link_libraries(${TARGET_NAME} PRIVATE d3d12)
endif()

set_target_properties(
  ${TARGET_NAME} PROPERTIES CXX_STANDARD ${CMAKE_CXX_STANDARD})

if(ENABLE_LTO AND CMAKE_COMPILER_IS_GNUCXX AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
  # GCC 15 can emit false-positive string operation warnings in std::unordered_map::emplace during LTO.
  # Keep these diagnostics visible without failing the Release link of this test executable.
  target_link_options(${TARGET_NAME} PRIVATE
    $<$<CONFIG:Release>:-Wno-error=stringop-overflow>
    $<$<CONFIG:Release>:-Wno-error=stringop-overread>)
endif()

if(MSVC)
  # Enforce standards conformance on MSVC
  target_compile_options(${TARGET_NAME} PRIVATE /Zc:preprocessor)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
  # GCC 15 false positive in gtest-param-util.h (suite_name_to_info_index_.emplace; reported at LTO link time)
  target_compile_options(${TARGET_NAME} PRIVATE -Wno-stringop-overflow -Wno-stringop-overread)
  target_link_options(${TARGET_NAME} PRIVATE -Wno-stringop-overflow -Wno-stringop-overread)
endif()

target_compile_definitions(${TARGET_NAME} PRIVATE CI_BUILD_NUMBER=\"mock_version\")

file(GLOB_RECURSE BLOBS "*.blob" "*.xml" "*.bin")
file(MAKE_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/intel_npu_blobs)
add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
                  COMMAND ${CMAKE_COMMAND} -E copy ${BLOBS}
                  ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/intel_npu_blobs)

install(
  TARGETS ${TARGET_NAME}
  RUNTIME DESTINATION tests
          COMPONENT tests
          EXCLUDE_FROM_ALL)

install(
  FILES ${SKIP_CONFIG_PATH}
  DESTINATION tests
  COMPONENT tests
  EXCLUDE_FROM_ALL)

# For developer builds we need to find the output folder of compiled binaries
get_target_property(EXE_LOCATION ${TARGET_NAME} RUNTIME_OUTPUT_DIRECTORY)

if(EXE_LOCATION)
    # Copy tests skip config to binary output folder
    configure_file(
        ${SKIP_CONFIG_PATH}
        ${EXE_LOCATION}/${SKIP_CONFIG}
        COPYONLY
    )
endif()

install(
  FILES ${BLOBS}
  DESTINATION tests/intel_npu_blobs
  COMPONENT tests
  EXCLUDE_FROM_ALL)
