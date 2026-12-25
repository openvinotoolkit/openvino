# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(NOT TARGET gtest_main)
    message(STATUS "runtime extension tests are skipped: gtest_main target is not available")
    return()
endif()

#
# Protocol mocks: libraries that follow or violate the C ABI handshake (mocks/protocol)
#
# CONCURRENT, SYMLINK and PINNED are extra well-formed libraries with their own counters, so that the tests of the registry
# that assert "phase 2 ran exactly once" hold whatever the order of the tests (each starts with create_calls == 0).
# RESERVED_NON_NULL, STRUCT_SIZE_TOO_LARGE, PAYLOAD_RESERVED, PAYLOAD_COUNT_OVERFLOW and PAYLOAD_NO_DESTROY violate one
# field the host validates; REENTRANT_LOAD and REENTRANT_CORE load a library again from their phase 2.
set(OV_EXT_MOCK_KINDS OK OV_NEXT_MINOR OV_PREV_MAJOR OV_PREV_RELEASE ABI_MAJOR ABI_MINOR TOOLCHAIN SMALL_STRUCT
    RESERVED_NON_NULL STRUCT_SIZE_TOO_LARGE PAYLOAD_RESERVED PAYLOAD_COUNT_OVERFLOW PAYLOAD_NO_DESTROY
    PRE_RELEASE_CREATE_ONLY QUERY_ONLY CREATE_FAIL LEGACY CONCURRENT SYMLINK PINNED REENTRANT_LOAD REENTRANT_CORE)

set(OV_EXT_MOCK_TARGETS)

# The previous release N-1 that the OV_PREV_RELEASE mock stands for (a placeholder until a real released package with the
# SPI exists, see docs/release_maintenance.md).
set(OV_EXT_PREV_RELEASE_VERSION_DEFINITIONS OV_EXT_PREV_RELEASE_MAJOR=2026 OV_EXT_PREV_RELEASE_MINOR=3 OV_EXT_PREV_RELEASE_PATCH=0)
foreach(kind IN LISTS OV_EXT_MOCK_KINDS)
    string(TOLOWER ${kind} kind_lower)
    set(mock_target ov_runtime_ext_mock_${kind_lower})
    add_library(${mock_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/mock_extension.cpp)
    # Every mock reports a distinct extension_name, so that a well-formed library never collides with another one (the
    # duplicate-name mocks below report the same name on purpose).
    target_compile_definitions(${mock_target} PRIVATE
        MOCK_KIND_${kind}
        MOCK_EXTENSION_NAME="ov_runtime_ext_mock_${kind_lower}"
        ${OV_EXT_PREV_RELEASE_VERSION_DEFINITIONS})
    if(kind MATCHES "^REENTRANT_")
        # The path of the library its phase 2 loads: its own file again, or a fresh well-formed mock (a second load of
        # the same file from a Core is idempotent and would not reach the nested handshake).
        if(kind STREQUAL "REENTRANT_LOAD")
            set(reentrant_path "$<TARGET_FILE:${mock_target}>")
        else()
            set(reentrant_path "$<TARGET_FILE:ov_runtime_ext_mock_ok>")
        endif()
        target_compile_definitions(${mock_target} PRIVATE MOCK_REENTRANT_PATH="${reentrant_path}")
    endif()
    target_link_libraries(${mock_target} PRIVATE openvino::runtime openvino::core::dev)
    set_target_properties(${mock_target} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
    list(APPEND OV_EXT_MOCK_TARGETS ${mock_target})
endforeach()

#
# Duplicate-name mocks: the same extension library built twice as two different files (two different inodes), which is
# what a Windows installation with two copies of the same DLL in different directories, or a copied library on Linux,
# looks like. Both report the same extension_name, the registry must refuse the second one (see test_handshake.cpp).
#
set(OV_EXT_DUPLICATE_NAME_MOCKS)
foreach(suffix IN ITEMS a b)
    set(dup_target ov_runtime_ext_mock_duplicate_${suffix})
    set(dup_output ov_runtime_ext_mock_duplicate_${suffix})
    add_library(${dup_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/mock_extension.cpp)
    target_compile_definitions(${dup_target} PRIVATE
        MOCK_KIND_OK
        MOCK_EXTENSION_NAME="ov_runtime_ext_mock_duplicate")
    target_link_libraries(${dup_target} PRIVATE openvino::runtime openvino::core::dev)
    set_target_properties(${dup_target} PROPERTIES
        OUTPUT_NAME ${dup_output}
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
    list(APPEND OV_EXT_MOCK_TARGETS ${dup_target})
    list(APPEND OV_EXT_DUPLICATE_NAME_MOCKS ${dup_target})
endforeach()

#
# A legacy extension library that does not define its handshake entry points itself: mock_legacy_linked exports
# create_extensions only through a dependency library it links (the linker keeps a library no symbol of it is used from
# only with --no-as-needed). The entry points a loader sees must be the ones the library under test defines, so this one
# is loaded as a legacy extension and never as a two-phase one.
#
# Linux only: `-Wl,--no-as-needed` is a GNU ld / lld option, and the Apple linker (ld64) rejects it, so the scenario is
# not expressible on macOS with UNIX alone.
set(OV_EXT_LINKED_MOCK_TARGETS)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(dependency_target ov_runtime_ext_mock_dependency)
    add_library(${dependency_target} SHARED ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/mock_extension.cpp)
    target_compile_definitions(${dependency_target} PRIVATE
        MOCK_KIND_OK
        MOCK_EXTENSION_NAME="ov_runtime_ext_mock_dependency")
    target_link_libraries(${dependency_target} PRIVATE openvino::runtime openvino::core::dev)
    set_target_properties(${dependency_target} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)

    set(linked_target ov_runtime_ext_mock_legacy_linked)
    add_library(${linked_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/mock_extension.cpp)
    target_compile_definitions(${linked_target} PRIVATE MOCK_KIND_LEGACY MOCK_EXTENSION_NAME="ov_runtime_ext_mock_legacy")
    target_link_libraries(${linked_target} PRIVATE openvino::runtime openvino::core::dev
                          -Wl,--no-as-needed ${dependency_target})
    set_target_properties(${linked_target} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)

    # A plain library that defines no entry point of its own: it exports none either, even though it links the
    # extension library of the build, which does (the library is kept with --no-as-needed). It links no library of this
    # tree that links it back, so it installs the way every other test binary of this directory does.
    set(plain_target ov_runtime_ext_mock_plain_linked)
    add_library(${plain_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/plain_library.cpp)
    target_link_libraries(${plain_target} PRIVATE openvino::runtime openvino::core::dev
                          -Wl,--no-as-needed ${TARGET_NAME})
    set_target_properties(${plain_target} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
    list(APPEND OV_EXT_LINKED_MOCK_TARGETS ${dependency_target} ${linked_target} ${plain_target})
endif()
list(APPEND OV_EXT_MOCK_TARGETS ${OV_EXT_LINKED_MOCK_TARGETS})

#
# Complex mock: a legitimate extension with multi-input / multi-output / multi-stage GPU operations and a plugin pass
# (mocks/complex, loaded with mock_library("pair"))
#
set(pair_target ov_runtime_ext_mock_pair)
add_library(${pair_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/complex/pair_extension.cpp)
target_link_libraries(${pair_target} PRIVATE openvino::runtime openvino::runtime::dev)
set_target_properties(${pair_target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
list(APPEND OV_EXT_MOCK_TARGETS ${pair_target})

#
# Sample extension (mocks/sample): the reference extension of this directory, one file and one MODULE like
# mocks/complex/pair_extension.cpp. It carries ve1::SampleScaleAdd, its GPU provider and two PRE_GPU_TRANSFORMATIONS
# passes, and it is not installed: the shipped library is a pure framework skeleton (src/extension/src/).
#
# As a MODULE it is the library the functional tests load (add_extension(path)); the unit test targets below include the
# same file, so they see the providers and passes it declares in its anonymous namespace. The same source is also compiled
# for the SPI 0 snapshot (mocks/sdk_synthetic_v0), which keeps the two-release adaptation mechanism exercised.
#
set(SAMPLE_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/sample/sample_extension.cpp)
set(SAMPLE_TARGET ov_ext_sample_extension)
add_library(${SAMPLE_TARGET} MODULE ${SAMPLE_SOURCE})
target_link_libraries(${SAMPLE_TARGET} PRIVATE openvino::runtime openvino::runtime::dev)
# Output name of the shipped library on purpose: the tests of the loading path use a library with the name of the
# shipped one (the MODULE lives in mocks/, not next to libopenvino, so it is never picked up implicitly).
#
# The installed tests live in <ov package>/tests, the libraries in <ov package>/runtime/lib/<arch>; the RPATH below is
# resolved relative to the test binary, so it works in the build tree (same directory as libopenvino) and in the
# installed one.
set(SAMPLE_TARGET_INSTALL_RPATH "$ORIGIN:\$ORIGIN/../../../runtime/lib/intel64_win:\$ORIGIN/../../../runtime/lib/ARM64")
set_target_properties(${SAMPLE_TARGET} PROPERTIES
    INSTALL_RPATH "${SAMPLE_TARGET_INSTALL_RPATH}"
    OUTPUT_NAME openvino_runtime_extension
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
list(APPEND OV_EXT_MOCK_TARGETS ${SAMPLE_TARGET})

#
# Order-sensitive variants of the sample extension: the same source and the same passes, one MODULE with the passes
# registered P1 -> P2 (ov_ext_sample_a) and one with P2 -> P1 (ov_ext_sample_b). Each reports its own extension_name, so
# both can be built and loaded in one process (the registry pins a library once and refuses a second library with the
# same extension_name); only the registration order makes their pass fingerprints differ. The cache test of
# test_ext_scale_add_gpu.cpp compiles the same model with each of them in a shared cache_dir.
#
# The base MODULE keeps the name of the shipped library (openvino_runtime_extension) on purpose: the tests of the loading
# path use a library with that name. Only the variants have their own names.
#
foreach(variant IN ITEMS a b)
    set(variant_target ov_ext_sample_${variant})
    add_library(${variant_target} MODULE ${SAMPLE_SOURCE})
    target_link_libraries(${variant_target} PRIVATE openvino::runtime openvino::runtime::dev)
    set(variant_definitions OV_EXT_SAMPLE_EXT_NAME="ov_ext_sample_${variant}")
    if(variant STREQUAL "b")
        list(APPEND variant_definitions OV_EXT_SAMPLE_REVERSE_PASS_ORDER)
    endif()
    target_compile_definitions(${variant_target} PRIVATE ${variant_definitions})
    set_target_properties(${variant_target} PROPERTIES
        INSTALL_RPATH "${SAMPLE_TARGET_INSTALL_RPATH}"
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
    list(APPEND OV_EXT_MOCK_TARGETS ${variant_target})
endforeach()

#
# Functional tests: consume the extension like any OpenVINO user (IR, plugins) and
# depend on OpenVINO only. They must not include or compile extension sources.
#
set(TEST_TARGET ov_runtime_extension_tests)
add_executable(${TEST_TARGET}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_attributes_helper.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_handshake.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_discovery.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_public_op.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_lifecycle.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_loaders.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_multi_io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_derived_op_gpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_ext_scale_add_gpu.cpp)

target_link_libraries(${TEST_TARGET} PRIVATE gtest_main openvino::runtime openvino::runtime::dev openvino::util)
add_dependencies(${TEST_TARGET} ${TARGET_NAME} ${OV_EXT_MOCK_TARGETS})

# The paths of the build tree below are defaults: every one of them can be replaced at run time by an environment
# variable of the same name (test_utils.hpp, extension_library()), which is how the installed gates point the same
# binary at the package it runs from (ov_ext_gates.CTestfile.in).
#
# $<TARGET_SONAME_FILE_NAME> is not allowed on a DLL platform (the generator rejects the target property SONAME there),
# where the library has no SONAME and the test is compiled out instead (_WIN32 in test_loaders.cpp): the definition is
# emitted only where it is meaningful.
set(OV_EXT_LIBRARY_SONAME_DEFINITION)
if(NOT WIN32)
    set(OV_EXT_LIBRARY_SONAME_DEFINITION OV_EXT_LIBRARY_SONAME="$<TARGET_SONAME_FILE_NAME:${TARGET_NAME}>")
endif()
target_compile_definitions(${TEST_TARGET} PRIVATE
    ${OV_EXT_PREV_RELEASE_VERSION_DEFINITIONS}
    OV_EXT_LIBRARY_PATH="$<TARGET_FILE:${TARGET_NAME}>"
    ${OV_EXT_LIBRARY_SONAME_DEFINITION}
    OV_EXT_SAMPLE_LIBRARY_PATH="$<TARGET_FILE:${SAMPLE_TARGET}>"
    OV_EXT_SAMPLE_A_PATH="$<TARGET_FILE:ov_ext_sample_a>"
    OV_EXT_SAMPLE_B_PATH="$<TARGET_FILE:ov_ext_sample_b>"
    OV_EXT_MOCK_DIR="${CMAKE_CURRENT_BINARY_DIR}/mocks"
    OV_EXT_MOCK_PREFIX="${CMAKE_SHARED_MODULE_PREFIX}"
    OV_EXT_MOCK_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}"
    # RT-6: the loader test also loads a shared library that is not an extension (libopenvino itself).
    OV_EXT_SHARED_LIBRARY_SUFFIX="${CMAKE_SHARED_LIBRARY_SUFFIX}")

install(TARGETS ${TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)

#
# Developer API test (UT-DEVAPI): uses a developer API header and links the library like a consumer outside this
# repository does (openvino::runtime::extension); it compiles no extension source and does not use the dev API of OpenVINO.
#
# PR #30 ships no developer API operation: include/openvino/extension/dev/ holds visibility.hpp (the export macro of the
# library) and nothing else, so both targets are built only when at least one operation header exists. Otherwise they
# would have nothing to check and UT-HDR would call add_library() with no source.
#
# The gates install directory is defined here (and not with the other install() rules below): the two conditional targets
# install into it, and a package gate (ctest -L OV_EXT) can only see a binary that is next to its CTestTestfile.cmake.
# tests/tests keeps the layout of the build tree: the install() rules of the gates below use the directory as their
# destination, not a path of the OpenVINO package.
#
set(OV_EXT_GATES_INSTALL_DIR tests/tests)
file(GLOB_RECURSE OV_EXT_DEV_API_HEADERS CONFIGURE_DEPENDS ${OV_EXT_ROOT}/include/openvino/extension/dev/*.hpp)
list(FILTER OV_EXT_DEV_API_HEADERS EXCLUDE REGEX "/visibility\\.hpp$")
if(OV_EXT_DEV_API_HEADERS)
    message(STATUS "runtime extension: developer API test built for ${OV_EXT_DEV_API_HEADERS}")
else()
    message(STATUS "runtime extension: UT-DEVAPI and UT-HDR are skipped (no developer API operation header)")
endif()
if(OV_EXT_DEV_API_HEADERS)
    set(DEVAPI_TEST_TARGET ov_runtime_extension_devapi_tests)
    add_executable(${DEVAPI_TEST_TARGET} ${CMAKE_CURRENT_SOURCE_DIR}/test_dev_api.cpp)
    target_link_libraries(${DEVAPI_TEST_TARGET} PRIVATE gtest_main openvino::runtime::extension)
    target_compile_definitions(${DEVAPI_TEST_TARGET} PRIVATE OV_EXT_LIBRARY_PATH="$<TARGET_FILE:${TARGET_NAME}>")
    install(TARGETS ${DEVAPI_TEST_TARGET} RUNTIME DESTINATION ${OV_EXT_GATES_INSTALL_DIR} COMPONENT tests EXCLUDE_FROM_ALL)
endif()

#
# Header tests (UT-HDR): every developer API header compiles on its own, with the OpenVINO public headers and the include
# directory of the developer API only (no src/, no OpenVINO dev API). Skipped along with UT-DEVAPI when there is none.
#
if(OV_EXT_DEV_API_HEADERS)
    set(OV_EXT_HDR_SOURCES)
    foreach(header IN LISTS OV_EXT_DEV_API_HEADERS)
        file(RELATIVE_PATH header_rel ${OV_EXT_ROOT}/include ${header})
        string(MAKE_C_IDENTIFIER ${header_rel} header_id)
        set(header_source ${CMAKE_CURRENT_BINARY_DIR}/header_tests/${header_id}.cpp)
        file(WRITE ${header_source} "#include \"${header_rel}\"\n")
        list(APPEND OV_EXT_HDR_SOURCES ${header_source})
    endforeach()
    add_library(${TARGET_NAME}_header_tests OBJECT ${OV_EXT_HDR_SOURCES})
    target_include_directories(${TARGET_NAME}_header_tests PRIVATE ${OV_EXT_ROOT}/include)
    target_link_libraries(${TARGET_NAME}_header_tests PRIVATE openvino::runtime)
    # Consumer view: the library symbols are imported (OPENVINO_RUNTIME_EXTENSION_EXPORTS is not defined).
endif()

#
# Unit tests: white-box tests of the extension framework and of the sample extension, no GPU and no extension library
# required. They link the OBJECT library of the library (the same objects as the shared library, so a process contains
# one copy of the binder) and compile the single-file sample MODULE source in, so that the providers and passes it
# declares in its anonymous namespace are visible without changing that file (the mocks/complex pattern).
#
set(UNIT_TEST_TARGET ov_runtime_extension_unit_tests)
# One generated translation unit per test file, the sample source first (see tests/mocks/sample/sample_extension.cpp).
set(UNIT_TEST_SOURCES)
foreach(test_source IN ITEMS test_provider_logic.cpp test_spi_binding.cpp)
    get_filename_component(test_name ${test_source} NAME_WE)
    set(generated_source ${CMAKE_CURRENT_BINARY_DIR}/${test_name}_sample_under_test.cpp)
    file(WRITE ${generated_source}
         "// Generated: tests/mocks/sample/sample_extension.cpp and tests/${test_source}, in one translation unit.\n"
         "#define OV_EXT_SAMPLE_NO_ENTRY\n"
         "#include \"${SAMPLE_SOURCE}\"\n"
         "#include \"${CMAKE_CURRENT_SOURCE_DIR}/${test_source}\"\n")
    list(APPEND UNIT_TEST_SOURCES ${generated_source})
endforeach()
add_executable(${UNIT_TEST_TARGET} ${UNIT_TEST_SOURCES})

target_link_libraries(${UNIT_TEST_TARGET} PRIVATE gtest_main ${OBJS_TARGET})
add_dependencies(${UNIT_TEST_TARGET} ${TARGET_NAME}_kernels ${SAMPLE_TARGET})
if(TARGET ${TARGET_NAME}_header_tests)
    add_dependencies(${UNIT_TEST_TARGET} ${TARGET_NAME}_header_tests)
endif()

install(TARGETS ${UNIT_TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)

#
# Prev SPI tests: the white-box test compiled against the SPI 0 snapshot (mocks/sdk_synthetic_v0), with the sample
# extension source compiled against the snapshot as well (the same file, included as a whole). This is the mechanism
# test of R31-5: with SPI 0 there is no pass slot and a provider that needs ArgKind::INOUT fails fast in validate().
#
# The snapshot directory comes first in the include path, so the SPI header is the snapshot one while every other header
# is still the one of this tree (only the SPI layer is simulated, see mocks/sdk_synthetic_v0/README.md).
#
set(SDK_PREV_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/mocks/sdk_synthetic_v0/include)
if(EXISTS ${SDK_PREV_INCLUDE_DIR}/openvino/runtime/extension/gpu_extension_api.hpp)
    set(PREV_TEST_TARGET ov_runtime_extension_prev_spi_tests)
    # One translation unit, the sample source first: its synthetic SPI 0 branch is then visible to the test that follows
    # (the object and the binder it checks are the ones the sample MODULE would ship).
    set(PREV_TEST_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/test_prev_spi_sample_under_test.cpp)
    file(WRITE ${PREV_TEST_SOURCE}
         "// Generated: tests/mocks/sample/sample_extension.cpp and tests/test_prev_spi.cpp, in one translation unit.\n"
         "#define OV_EXT_SAMPLE_NO_ENTRY\n"
         "#include \"${SAMPLE_SOURCE}\"\n"
         "#include \"${CMAKE_CURRENT_SOURCE_DIR}/test_prev_spi.cpp\"\n")
    add_executable(${PREV_TEST_TARGET} ${PREV_TEST_SOURCE})
    # The snapshot comes first, so gpu_extension_api.hpp is the SPI 0 one. src/ is deliberately not on the include path:
    # the binder of the library is SPI 1 code and is not compiled against the snapshot (R9); the SPI 0 half of the
    # sample and of the test needs the SPI header only.
    target_include_directories(${PREV_TEST_TARGET} BEFORE PRIVATE ${SDK_PREV_INCLUDE_DIR})
    target_link_libraries(${PREV_TEST_TARGET} PRIVATE gtest_main openvino::runtime openvino::runtime::dev)
    install(TARGETS ${PREV_TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)
else()
    message(STATUS "prev SPI tests are skipped: mocks/sdk_synthetic_v0 has no gpu_extension_api.hpp")
endif()

# The extension gates next to the tests they check, with the same layout as the build tree, so that
# `ctest -L OV_EXT` in <ov package>/tests/tests runs them unchanged (the CI job job_cxx_unit_tests.yml does that).
# OV_EXT_GATES_INSTALL_DIR is defined above, before the conditional targets that install into it.
# What the installed gates need: the test binaries, every mock (including the sample MODULE and its variants, the way
# they sit in <build>/mocks) and the check scripts. What they do not need stays out of the package: the extension library
# is installed by the runtime_extension component next to libopenvino, and the source-level checks (op completeness, the
# sources_hash coverage test, the purity rules) need the OpenVINO tree, so they run in the build tree
# (`ctest -L OV_EXT_SOURCE`, job_build_linux.yml).
# The mocks are MODULE libraries: CMake requires LIBRARY DESTINATION for a MODULE target on every platform (a RUNTIME
# DESTINATION alone fails to configure, Windows included), and it is the artifact kind they are installed under.
set(OV_EXT_MOCK_ARTIFACT_DESTINATION LIBRARY DESTINATION ${OV_EXT_GATES_INSTALL_DIR}/mocks)
install(TARGETS ${TEST_TARGET} ${UNIT_TEST_TARGET}
        RUNTIME DESTINATION ${OV_EXT_GATES_INSTALL_DIR} COMPONENT tests EXCLUDE_FROM_ALL)
install(TARGETS ${OV_EXT_MOCK_TARGETS}
        ${OV_EXT_MOCK_ARTIFACT_DESTINATION} COMPONENT tests EXCLUDE_FROM_ALL)
if(TARGET ${PREV_TEST_TARGET})
    install(TARGETS ${PREV_TEST_TARGET}
            RUNTIME DESTINATION ${OV_EXT_GATES_INSTALL_DIR} COMPONENT tests EXCLUDE_FROM_ALL)
endif()
# The check script of the installed gates, in its own directory as in the build tree, with the modules it imports (the
# registry parser it shares with the op completeness check). ops.yaml is the input of check_exports.py.
install(PROGRAMS ${OV_EXT_ROOT}/tools/check_exports.py ${OV_EXT_ROOT}/tools/check_op_completeness.py
        DESTINATION ${OV_EXT_GATES_INSTALL_DIR}/tools COMPONENT tests EXCLUDE_FROM_ALL)
install(FILES ${OV_EXT_ROOT}/ops.yaml DESTINATION ${OV_EXT_GATES_INSTALL_DIR} COMPONENT tests EXCLUDE_FROM_ALL)
# The gates check the library of the package, not a copy next to the tests: runtime/lib/<arch> on Unix, but
# runtime/bin/<arch> on Windows, where the library is a DLL and install() puts its RUNTIME artifact into
# OV_EXT_INSTALL_BINDIR (src/extension/CMakeLists.txt). The path relative to the gates directory is computed here, never
# written by hand; ov_ext_gates.CTestfile.in resolves it from its own directory, so a moved package still finds it.
if(WIN32)
    set(OV_EXT_GATES_LIBRARY_DIR ${OV_EXT_INSTALL_BINDIR})
else()
    set(OV_EXT_GATES_LIBRARY_DIR ${OV_EXT_INSTALL_LIBDIR})
endif()
file(RELATIVE_PATH OV_EXT_GATES_TO_LIBDIR "/_/${OV_EXT_GATES_INSTALL_DIR}" "/_/${OV_EXT_GATES_LIBRARY_DIR}")
set(OV_EXT_LIB_NAME "${CMAKE_SHARED_LIBRARY_PREFIX}${TARGET_NAME}${CMAKE_SHARED_LIBRARY_SUFFIX}")
# $<TARGET_FILE_NAME> is not expanded by configure_file: the names of the MODULE mocks are composed instead.
set(OV_EXT_SAMPLE_FILE "${CMAKE_SHARED_MODULE_PREFIX}openvino_runtime_extension${CMAKE_SHARED_MODULE_SUFFIX}")
set(OV_EXT_SAMPLE_A_FILE "${CMAKE_SHARED_MODULE_PREFIX}ov_ext_sample_a${CMAKE_SHARED_MODULE_SUFFIX}")
set(OV_EXT_SAMPLE_B_FILE "${CMAKE_SHARED_MODULE_PREFIX}ov_ext_sample_b${CMAKE_SHARED_MODULE_SUFFIX}")
# UT-DEVAPI is part of the installed gates only when it is built, under the same condition as its binary, so a package
# without the binary has no test for it and a package with it runs it under ctest -L OV_EXT (no separate CI step).
if(TARGET ${DEVAPI_TEST_TARGET})
    set(OV_EXT_DEVAPI_TEST_BLOCK "add_test(ov_ext_devapi_tests ./ov_runtime_extension_devapi_tests)\nset_tests_properties(ov_ext_devapi_tests PROPERTIES LABELS \"OV_EXT\" ENVIRONMENT \"\${OV_EXT_ENV}\")")
else()
    set(OV_EXT_DEVAPI_TEST_BLOCK "# UT-DEVAPI: not built in this configuration (no developer API operation header)")
endif()
set(OV_EXT_DEVAPI_TEST_PROPERTIES "# UT-DEVAPI properties are set next to its add_test()")
# Every path in the Testfile of the gates is resolved from the directory ctest processes it in, so it holds no prefix of
# the runner that built the package and a moved package still works. The paths do not depend on the configuration, but
# the variables they are composed from may: on Ninja Multi-Config OV_EXT_INSTALL_BINDIR holds a $<CONFIG> (archive.cmake),
# which configure_file copies literally. The template is configured into a staging file and file(GENERATE) expands it per
# configuration; that output carries a head comment, which is accepted for a CTestTestfile.cmake.
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/ov_ext_gates.CTestfile.in
               ${CMAKE_CURRENT_BINARY_DIR}/ov_ext_gates.CTestfile.staging @ONLY)
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/CTestTestfile.cmake
              INPUT ${CMAKE_CURRENT_BINARY_DIR}/ov_ext_gates.CTestfile.staging)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/CTestTestfile.cmake
        DESTINATION ${OV_EXT_GATES_INSTALL_DIR} COMPONENT tests EXCLUDE_FROM_ALL)
