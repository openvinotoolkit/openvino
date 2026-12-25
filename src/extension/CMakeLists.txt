# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# OpenVINO runtime extension (src/extension).
#
# In-tree:     cmake -S <openvino> -B build -DENABLE_OV_RUNTIME_EXTENSION=ON
# Standalone:  cmake -S <openvino>/src/extension -B build_ext \
#                    -DOpenVINODeveloperPackage_DIR=<ov install>/developer_package/cmake
#
# The library depends on OpenVINO only (openvino::runtime + dev API headers); OpenVINO never depends on it.
#
# Targets:
#   openvino_runtime_extension_objs   OBJECT library with the whole implementation (shared by the library and the unit tests)
#   openvino_runtime_extension        SHARED library (alias openvino::runtime::extension), the entry points of the library
#                                     and the developer API classes (include/openvino/extension/dev) are exported

cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(openvino_runtime_extension LANGUAGES CXX)
    if(NOT DEFINED CMAKE_CXX_STANDARD)
        set(CMAKE_CXX_STANDARD 20)
    endif()
    set(OV_EXT_STANDALONE ON)
    find_package(OpenVINODeveloperPackage REQUIRED)
else()
    set(OV_EXT_STANDALONE OFF)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(TARGET_NAME openvino_runtime_extension)
set(OV_EXT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

if(DEFINED OpenVINO_VERSION AND NOT OpenVINO_VERSION STREQUAL "")
    set(OV_EXT_VERSION "${OpenVINO_VERSION}")
else()
    set(OV_EXT_VERSION "unknown")
endif()

#
# Sources: derived from the directory layout, so a new file needs no edit here. CONFIGURE_DEPENDS re-runs the glob at
# build time and regenerates the build system when a file is added or removed.
#
file(GLOB_RECURSE OV_EXT_SOURCES CONFIGURE_DEPENDS ${OV_EXT_ROOT}/src/*.cpp)
file(GLOB_RECURSE OV_EXT_KERNELS CONFIGURE_DEPENDS ${OV_EXT_ROOT}/src/gpu/*/kernels/ocl/*.cl)
# Every file of the library (sources, headers, kernels) contributes to kernels::sources_hash.
file(GLOB_RECURSE OV_EXT_HASH_INPUTS CONFIGURE_DEPENDS ${OV_EXT_ROOT}/src/* ${OV_EXT_ROOT}/include/*)

#
# Kernel sources -> self-contained C++ strings (+ content hash)
#
set(OV_EXT_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(OV_EXT_EMBEDDED_HEADER ${OV_EXT_GENERATED_DIR}/embedded_kernels.hpp)

# kernels::sources_hash is part of the provider content_hash: GPU compiled models cached with another version of the
# passes / providers are recompiled. embed_kernels.py hashes every file under src/ and include/ (relative path and
# content, in sorted order), so a file that is included by a source but not otherwise listed is covered as well.

add_custom_command(
    OUTPUT ${OV_EXT_EMBEDDED_HEADER}
    COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/cmake/embed_kernels.py
            --out ${OV_EXT_EMBEDDED_HEADER}
            --namespace ov::op::extension::gpu::kernels
            --hash-dir ${OV_EXT_ROOT}/src
            --hash-dir ${OV_EXT_ROOT}/include
            ${OV_EXT_KERNELS}
    DEPENDS ${OV_EXT_ROOT}/cmake/embed_kernels.py ${OV_EXT_HASH_INPUTS}
    COMMENT "Embedding runtime extension kernels"
    VERBATIM)
add_custom_target(${TARGET_NAME}_kernels DEPENDS ${OV_EXT_EMBEDDED_HEADER})

#
# Implementation (OBJECT library): shared by the shared library and the white-box unit tests, so that a process
# contains one copy of the operation, provider and pass code.
#
set(OBJS_TARGET ${TARGET_NAME}_objs)
set(OV_EXT_ENTRY_SOURCE ${OV_EXT_ROOT}/src/extension_entry.cpp)
set(OV_EXT_IMPL_SOURCES ${OV_EXT_SOURCES})
list(REMOVE_ITEM OV_EXT_IMPL_SOURCES ${OV_EXT_ENTRY_SOURCE})

add_library(${OBJS_TARGET} OBJECT ${OV_EXT_IMPL_SOURCES})
add_dependencies(${OBJS_TARGET} ${TARGET_NAME}_kernels)

set(OV_EXT_VERSION_DEFINITION OV_RUNTIME_EXTENSION_VERSION="${OV_EXT_VERSION}")

target_include_directories(${OBJS_TARGET} PUBLIC
    ${OV_EXT_ROOT}/include
    ${OV_EXT_ROOT}/src
    ${OV_EXT_ROOT}/src/gpu
    ${OV_EXT_GENERATED_DIR})
target_link_libraries(${OBJS_TARGET} PUBLIC openvino::runtime openvino::runtime::dev)
target_compile_definitions(${OBJS_TARGET} PUBLIC OPENVINO_RUNTIME_EXTENSION_EXPORTS)
target_compile_definitions(${OBJS_TARGET} PRIVATE ${OV_EXT_VERSION_DEFINITION})
set_target_properties(${OBJS_TARGET} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

#
# Library
#
# The sources are listed explicitly (not through target_link_libraries of the OBJECT library) so that the exported
# target does not refer to the OBJECT library.
#
add_library(${TARGET_NAME} SHARED ${OV_EXT_ENTRY_SOURCE} $<TARGET_OBJECTS:${OBJS_TARGET}>)
add_library(openvino::runtime::extension ALIAS ${TARGET_NAME})
add_dependencies(${TARGET_NAME} ${TARGET_NAME}_kernels)

target_include_directories(${TARGET_NAME}
    PRIVATE ${OV_EXT_ROOT}/src ${OV_EXT_ROOT}/src/gpu ${OV_EXT_GENERATED_DIR}
    PUBLIC  $<BUILD_INTERFACE:${OV_EXT_ROOT}/include>)

# openvino::runtime is the only dependency visible to the users of the library (developer API classes derive from ov::op::Op).
target_link_libraries(${TARGET_NAME} PUBLIC openvino::runtime PRIVATE openvino::runtime::dev)
target_compile_definitions(${TARGET_NAME} PRIVATE OPENVINO_RUNTIME_EXTENSION_EXPORTS ${OV_EXT_VERSION_DEFINITION})

set_target_properties(${TARGET_NAME} PROPERTIES
    EXPORT_NAME extension
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# SONAME / version follow the rules of libopenvino (OpenVINO_SOVERSION); a loader that links the library by its SONAME
# and a loader that opens it by path get the same file, hence the same instance.
# Unconditional: ov_add_library_version is provided by OpenVINODeveloperScriptsConfig.cmake both in-tree and in the
# standalone developer package, and it fails loudly when OpenVINO_SOVERSION is missing. The real switch is
# ENABLE_LIBRARY_VERSIONING (OFF on WIN32 / Android): setting VERSION / SOVERSION here would fork the versioning rules
# of the extension and of libopenvino. check_exports.py asserts that the SONAME suffixes match.
ov_add_library_version(${TARGET_NAME})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Exported: the two entry points and the developer API (ov::op::extension::ve<N>, see cmake/version_script.map).
    # --as-needed: do not record unused dependencies (e.g. TBB from the dev targets).
    target_link_options(${TARGET_NAME} PRIVATE
        "LINKER:--version-script=${OV_EXT_ROOT}/cmake/version_script.map"
        "LINKER:--as-needed"
        "LINKER:--no-undefined")
    set_property(TARGET ${TARGET_NAME} APPEND PROPERTY LINK_DEPENDS ${OV_EXT_ROOT}/cmake/version_script.map)
endif()

# RPATH: the library finds libopenvino next to itself. How a consumer (e.g. the GenAI extension) finds this library is
# decided by the consumer's own RPATH.
if(APPLE)
    set_target_properties(${TARGET_NAME} PROPERTIES BUILD_RPATH "@loader_path" INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set_target_properties(${TARGET_NAME} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

# In-tree the library is built into the directory of libopenvino; it is never loaded implicitly: load it with
# ov::Core::add_extension() (e.g. benchmark_app -extensions <path>) or link it.
if(OV_EXT_STANDALONE)
    set(OV_EXT_OUTPUT_DIR ${CMAKE_BINARY_DIR})
else()
    set(OV_EXT_OUTPUT_DIR $<TARGET_FILE_DIR:openvino>)
endif()
set_target_properties(${TARGET_NAME} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${OV_EXT_OUTPUT_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${OV_EXT_OUTPUT_DIR})

if(COMMAND ov_add_clang_format_target)
    ov_add_clang_format_target(${TARGET_NAME}_clang FOR_TARGETS ${TARGET_NAME} ${OBJS_TARGET})
endif()

#
# Install: component runtime_extension = the library (next to libopenvino), the developer API headers and the CMake package
# (find_package(OpenVINORuntimeExtension), target openvino::runtime::extension; the OpenVINO version must match exactly)
#
# Same layout as the OpenVINO archive (runtime/lib/<arch>, runtime/include, runtime/cmake): the package of the extension,
# built standalone against a released developer package, is unpacked over the OpenVINO package and the library lands next to
# libopenvino. The developer package defines the OV_CPACK_* variables; the fallback is for packages that do not.
# The architecture sub-directory of the OpenVINO package (runtime/lib/<arch>): the installed extension tests locate the
# library of the package from there.
if(DEFINED OV_CPACK_RUNTIMEDIR AND NOT OV_CPACK_RUNTIMEDIR STREQUAL "")
    get_filename_component(OV_EXT_INSTALL_ARCH_SUBDIR ${OV_CPACK_RUNTIMEDIR} NAME)
elseif(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(OV_EXT_INSTALL_ARCH_SUBDIR "arm64")
else()
    set(OV_EXT_INSTALL_ARCH_SUBDIR "intel64")
endif()

if(DEFINED OV_CPACK_LIBRARYDIR AND NOT OV_CPACK_LIBRARYDIR STREQUAL "")
    set(OV_EXT_INSTALL_LIBDIR ${OV_CPACK_LIBRARYDIR})
    set(OV_EXT_INSTALL_BINDIR ${OV_CPACK_RUNTIMEDIR})
    set(OV_EXT_INSTALL_INCLUDEDIR ${OV_CPACK_INCLUDEDIR})
    set(OV_EXT_INSTALL_CMAKEDIR ${OV_CPACK_OPENVINO_CMAKEDIR})
else()
    set(OV_EXT_INSTALL_LIBDIR lib)
    set(OV_EXT_INSTALL_BINDIR bin)
    set(OV_EXT_INSTALL_INCLUDEDIR include)
    set(OV_EXT_INSTALL_CMAKEDIR lib/cmake/OpenVINORuntimeExtension)
endif()

install(TARGETS ${TARGET_NAME} EXPORT OpenVINORuntimeExtensionTargets
        LIBRARY DESTINATION ${OV_EXT_INSTALL_LIBDIR} COMPONENT runtime_extension
                NAMELINK_COMPONENT runtime_extension
        RUNTIME DESTINATION ${OV_EXT_INSTALL_BINDIR} COMPONENT runtime_extension
        ARCHIVE DESTINATION ${OV_EXT_INSTALL_LIBDIR} COMPONENT runtime_extension
        INCLUDES DESTINATION ${OV_EXT_INSTALL_INCLUDEDIR})
install(DIRECTORY ${OV_EXT_ROOT}/include/openvino/extension
        DESTINATION ${OV_EXT_INSTALL_INCLUDEDIR}/openvino
        COMPONENT runtime_extension
        FILES_MATCHING PATTERN "*.hpp")

# The packages only carry the components registered with ov_cpack_add_component(): without this the component is never
# packed, although its files are installed. DEB / RPM have no package definition for the extension yet (package name,
# dependencies, lintian), so they keep excluding it; the archive generators carry it.
if(COMMAND ov_cpack_add_component)
    if(CPACK_GENERATOR MATCHES "^(DEB|RPM)$")
        set(OV_CPACK_COMP_RUNTIME_EXTENSION_EXCLUDE_ALL EXCLUDE_FROM_ALL CACHE INTERNAL "")
    else()
        unset(OV_CPACK_COMP_RUNTIME_EXTENSION_EXCLUDE_ALL CACHE)
    endif()
    ov_cpack_add_component(runtime_extension HIDDEN DEPENDS ${OV_CPACK_COMP_CORE})
endif()

include(CMakePackageConfigHelpers)
set(OV_EXT_PACKAGE_DIR ${CMAKE_CURRENT_BINARY_DIR}/package)
file(WRITE ${OV_EXT_PACKAGE_DIR}/OpenVINORuntimeExtensionConfig.cmake
"include(CMakeFindDependencyMacro)
find_dependency(OpenVINO ${OV_EXT_VERSION} EXACT)
include(\"\${CMAKE_CURRENT_LIST_DIR}/OpenVINORuntimeExtensionTargets.cmake\")
")
set(OV_EXT_PACKAGE_FILES ${OV_EXT_PACKAGE_DIR}/OpenVINORuntimeExtensionConfig.cmake)
if(NOT OV_EXT_VERSION STREQUAL "unknown")
    write_basic_package_version_file(${OV_EXT_PACKAGE_DIR}/OpenVINORuntimeExtensionConfig-version.cmake
                                     VERSION ${OV_EXT_VERSION} COMPATIBILITY ExactVersion)
    list(APPEND OV_EXT_PACKAGE_FILES ${OV_EXT_PACKAGE_DIR}/OpenVINORuntimeExtensionConfig-version.cmake)
endif()
install(EXPORT OpenVINORuntimeExtensionTargets
        FILE OpenVINORuntimeExtensionTargets.cmake
        NAMESPACE openvino::runtime::
        DESTINATION ${OV_EXT_INSTALL_CMAKEDIR}
        COMPONENT runtime_extension)
install(FILES ${OV_EXT_PACKAGE_FILES}
        DESTINATION ${OV_EXT_INSTALL_CMAKEDIR}
        COMPONENT runtime_extension)

#
# Checks (ctest -L OV_EXT): op completeness, dependency red lines and the sources_hash coverage test.
#
if(OV_EXT_STANDALONE)
    enable_testing()
endif()
set(OV_EXT_PUBLIC_API_BASE "auto" CACHE STRING "Git revision the R11 public API check compares with ('auto': merge-base with master)")
add_test(NAME ov_ext_op_completeness
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_op_completeness.py)
add_test(NAME ov_ext_purity_ext_includes
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --ext-includes)
# R9: src/extension/src/ (the binder included) has no version conditional; the synthetic branches of the test mock are
# the only allowed place for OV_GPU_EXTENSION_SPI_VERSION.
add_test(NAME ov_ext_purity_no_version_ifs
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --no-version-ifs)
add_test(NAME ov_ext_purity_dev_api
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --dev-api)
add_test(NAME ov_ext_purity_ov_tree
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --ov-tree)
# D5: the interface the build tree exports, evaluated by ctest from the target property itself, so the gate sees exactly
# what a consumer of the library links (the OBJECT library, which carries the dev dependency, is not exported).
add_test(NAME ov_ext_purity_interface_libs
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --interface-libs --interface-link-libraries
                 "$<TARGET_PROPERTY:${TARGET_NAME},INTERFACE_LINK_LIBRARIES>")
add_test(NAME ov_ext_purity_public_api
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --public-api ${OV_EXT_PUBLIC_API_BASE})
add_test(NAME ov_ext_version_script
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/test_version_script.py --cxx ${CMAKE_CXX_COMPILER})
add_test(NAME ov_ext_exports
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_exports.py --lib $<TARGET_FILE:${TARGET_NAME}>)
add_test(NAME ov_ext_spi_snapshot
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_spi_snapshot.py)
add_test(NAME ov_ext_embed_kernels_hash
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/test_embed_kernels.py)
set_tests_properties(ov_ext_op_completeness ov_ext_purity_ext_includes ov_ext_purity_no_version_ifs ov_ext_purity_dev_api
                     ov_ext_purity_ov_tree ov_ext_purity_interface_libs ov_ext_purity_public_api ov_ext_embed_kernels_hash
                     ov_ext_version_script ov_ext_exports ov_ext_spi_snapshot
                     PROPERTIES LABELS OV_EXT)
# The gates that need this source tree (or a git checkout) and are therefore not installed: they run in the build tree
# after the build, in CI by `ctest -L OV_EXT_SOURCE` (job_build_linux.yml). The installed package only runs the gates
# that a package can satisfy (ctest -L OV_EXT in <package>/tests/tests).
set_property(TEST ov_ext_op_completeness ov_ext_purity_ext_includes ov_ext_purity_no_version_ifs ov_ext_purity_dev_api
             ov_ext_purity_ov_tree ov_ext_purity_interface_libs ov_ext_version_script ov_ext_exports
             ov_ext_spi_snapshot ov_ext_embed_kernels_hash
             APPEND PROPERTY LABELS OV_EXT_SOURCE)
set_tests_properties(ov_ext_version_script ov_ext_exports ov_ext_spi_snapshot PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(ov_ext_purity_public_api PROPERTIES SKIP_RETURN_CODE 77)

if(ENABLE_TESTS OR OV_EXT_STANDALONE)
    add_subdirectory(tests)
endif()

# Every extension test binary is part of ctest -L OV_EXT. GPU cases skip themselves when no GPU device is available.
# A target that is not built (UT-DEVAPI with no developer API header, the prev SPI tests with no snapshot) is skipped:
# add_test on a missing target would be a configure error.
foreach(ov_ext_test_entry
        "ov_ext_functional_tests:ov_runtime_extension_tests"
        "ov_ext_unit_tests:ov_runtime_extension_unit_tests"
        "ov_ext_devapi_tests:ov_runtime_extension_devapi_tests"
        "ov_ext_prev_spi_tests:ov_runtime_extension_prev_spi_tests")
    string(REPLACE ":" ";" ov_ext_test_entry ${ov_ext_test_entry})
    list(GET ov_ext_test_entry 0 ov_ext_test_name)
    list(GET ov_ext_test_entry 1 ov_ext_test_target)
    if(TARGET ${ov_ext_test_target})
        add_test(NAME ${ov_ext_test_name} COMMAND ${ov_ext_test_target})
        set_tests_properties(${ov_ext_test_name} PROPERTIES LABELS OV_EXT)
    endif()
endforeach()
