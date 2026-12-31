# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

find_package(Git QUIET)

function(ov_branch_name VAR REPO_ROOT)
    if(GIT_FOUND)
        execute_process(
                COMMAND ${GIT_EXECUTABLE} rev-parse --abbrev-ref HEAD
                WORKING_DIRECTORY ${REPO_ROOT}
                OUTPUT_VARIABLE GIT_BRANCH
                RESULT_VARIABLE EXIT_CODE
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(EXIT_CODE EQUAL 0)
            set(${VAR} ${GIT_BRANCH} PARENT_SCOPE)
        endif()
    endif()
endfunction()

function(ov_commit_hash VAR REPO_ROOT)
    if(GIT_FOUND)
        execute_process(
                COMMAND ${GIT_EXECUTABLE} rev-parse --short=11 HEAD
                WORKING_DIRECTORY ${REPO_ROOT}
                OUTPUT_VARIABLE GIT_COMMIT_HASH
                RESULT_VARIABLE EXIT_CODE
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(EXIT_CODE EQUAL 0)
            set(${VAR} ${GIT_COMMIT_HASH} PARENT_SCOPE)
        endif()
    endif()
endfunction()

function(ov_commit_number VAR REPO_ROOT)
    set(GIT_COMMIT_NUMBER_FOUND OFF)
    if(GIT_FOUND)
        execute_process(
                COMMAND ${GIT_EXECUTABLE} rev-list --count --first-parent HEAD
                WORKING_DIRECTORY ${REPO_ROOT}
                OUTPUT_VARIABLE GIT_COMMIT_NUMBER
                RESULT_VARIABLE EXIT_CODE
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(EXIT_CODE EQUAL 0)
            set(GIT_COMMIT_NUMBER_FOUND ON)
            set(${VAR} ${GIT_COMMIT_NUMBER} PARENT_SCOPE)
        endif()
    endif()
    if(NOT GIT_COMMIT_NUMBER_FOUND)
        # set zeros since git is not available
        set(${VAR} "000" PARENT_SCOPE)
    endif()
endfunction()

macro(ov_parse_ci_build_number repo_root)
    # provides OpenVINO version
    # 1. If CI_BUILD_NUMBER is defined, parses this information
    # 2. Otherwise, either:
    #  - parses openvino/core/version.hpp
    #  - takes from OpenVINOConfig-version.cmake in case of relocatable Developer package
    if (DEFINED ENV{CI_BUILD_NUMBER})
        set(CI_BUILD_NUMBER $ENV{CI_BUILD_NUMBER})
    endif()

    if(CI_BUILD_NUMBER MATCHES "^([0-9]+)\.([0-9]+)\.([0-9]+)(\.([0-9]+))?\-([0-9]+)\-.*")
        set(OpenVINO_VERSION_MAJOR ${CMAKE_MATCH_1})
        set(OpenVINO_VERSION_MINOR ${CMAKE_MATCH_2})
        set(OpenVINO_VERSION_PATCH ${CMAKE_MATCH_3})
        set(OpenVINO_VERSION_TWEAK ${CMAKE_MATCH_5}) # optional, the 4th version number is not used in OpenVINO, but it is used in OpenVINO extensions
        set(OpenVINO_VERSION_BUILD ${CMAKE_MATCH_6})
        set(the_whole_version_is_defined_by_ci ON)
    elseif(CI_BUILD_NUMBER MATCHES "^[0-9]+$")
        set(OpenVINO_VERSION_BUILD ${CI_BUILD_NUMBER})
        # only build number is defined by CI
        set(the_whole_version_is_defined_by_ci OFF)
    elseif(CI_BUILD_NUMBER)
        message(FATAL_ERROR "Failed to parse CI_BUILD_NUMBER which is ${CI_BUILD_NUMBER}")
    endif()

    function(ov_compare_version_with_headers)
        if(NOT DEFINED OpenVINO_SOURCE_DIR)
            # if we are not in OpenVINO source tree, let's ignore this comparison
            return()
        endif()

        set(ov_version_hpp "${OpenVINO_SOURCE_DIR}/src/core/include/openvino/core/version.hpp")
        if(NOT EXISTS ${ov_version_hpp})
            message(FATAL_ERROR "File openvino/core/version.hpp with OPENVINO_VERSION definitions is not found")
        endif()

        file(STRINGS "${ov_version_hpp}" OV_VERSION_PARTS REGEX "#define OPENVINO_VERSION_[A-Z]+[ ]+" )

        foreach(suffix MAJOR MINOR PATCH)
            set(ov_version_name "OpenVINO_VERSION_${suffix}")
            set(ov_version_name_hpp "OPENVINO_VERSION_${suffix}")

            string(REGEX REPLACE ".+${ov_version_name_hpp}[ ]+([0-9]+).*" "\\1"
                    ${ov_version_name}_HPP "${OV_VERSION_PARTS}")
        endforeach()

        foreach(var OpenVINO_VERSION_MAJOR OpenVINO_VERSION_MINOR OpenVINO_VERSION_PATCH)
            # Starting from CMake 4.0, version variables are set to "" if not defined by project(). See policy CMP0048.
            if(${var} AND NOT ${var} EQUAL ${var}_HPP)
                message(FATAL_ERROR "${var} parsed from CI_BUILD_NUMBER (${${var}}) \
                    and from openvino/core/version.hpp (${${var}_HPP}) are different")
            else()
                # CI_BUILD_NUMBER is not defined well, take info from openvino/core/version.hpp as a baseline
                set(${var} ${${var}_HPP} PARENT_SCOPE)
            endif()
        endforeach()
    endfunction()

    # detect OpenVINO version via openvino/core/version.hpp
    ov_compare_version_with_headers()

    # detect commit number
    ov_commit_number(OpenVINO_VERSION_BUILD_FROM_GIT "${repo_root}")

    if(OpenVINO_VERSION_BUILD AND NOT OpenVINO_VERSION_BUILD STREQUAL OpenVINO_VERSION_BUILD_FROM_GIT)
        # TODO: replace with FATAL_ERROR once NPU version will be discussed
        message(WARNING "OpenVINO_VERSION_BUILD parsed from CI_BUILD_NUMBER (${OpenVINO_VERSION_BUILD}) \
            and determined by git (${OpenVINO_VERSION_BUILD_FROM_GIT}) are different")
    else()
        set(OpenVINO_VERSION_BUILD "${OpenVINO_VERSION_BUILD_FROM_GIT}")
    endif()

    set(OpenVINO_SOVERSION "${OpenVINO_VERSION_MAJOR}${OpenVINO_VERSION_MINOR}${OpenVINO_VERSION_PATCH}")
    string(REGEX REPLACE "^20" "" OpenVINO_SOVERSION "${OpenVINO_SOVERSION}")
    set(OpenVINO_VERSION "${OpenVINO_VERSION_MAJOR}.${OpenVINO_VERSION_MINOR}.${OpenVINO_VERSION_PATCH}")
    if(ENABLE_LIBRARY_VERSIONING)
        set(OpenVINO_VERSION_SUFFIX ".${OpenVINO_SOVERSION}")
    else()
        set(OpenVINO_VERSION_SUFFIX "")
    endif()
    message(STATUS "OpenVINO version is ${OpenVINO_VERSION} (Build ${OpenVINO_VERSION_BUILD})")

    if(NOT the_whole_version_is_defined_by_ci)
        # create CI_BUILD_NUMBER

        ov_branch_name(GIT_BRANCH "${repo_root}")
        ov_commit_hash(GIT_COMMIT_HASH "${repo_root}")

        if(NOT GIT_BRANCH MATCHES "^(master|HEAD)$")
            set(GIT_BRANCH_POSTFIX "-${GIT_BRANCH}")
        endif()

        set(CI_BUILD_NUMBER "${OpenVINO_VERSION}-${OpenVINO_VERSION_BUILD}-${GIT_COMMIT_HASH}${GIT_BRANCH_POSTFIX}")

        unset(GIT_BRANCH_POSTFIX)
        unset(GIT_BRANCH)
        unset(GIT_COMMIT_HASH)
    else()
        unset(the_whole_version_is_defined_by_ci)
    endif()
endmacro()

macro (ov_add_version_defines FILE TARGET)
    set(__version_file ${FILE})
    if(NOT IS_ABSOLUTE ${__version_file})
        set(__version_file "${CMAKE_CURRENT_SOURCE_DIR}/${__version_file}")
    endif()
    if(NOT EXISTS ${__version_file})
        message(FATAL_ERROR "${FILE} does not exists in current source directory")
    endif()
    if (NOT TARGET ${TARGET})
        message(FATAL_ERROR "Invalid target ${TARGET}")
    endif()
    _remove_source_from_target(${TARGET} ${FILE})
    _remove_source_from_target(${TARGET} ${__version_file})
    get_target_property(__target_type ${TARGET} TYPE)
    if (__target_type STREQUAL "STATIC_LIBRARY")
        set(__lib_type STATIC)
    else()
        set(__lib_type OBJECT)
    endif()
    add_library(${TARGET}_version ${__lib_type} ${__version_file})
    if(SUGGEST_OVERRIDE_SUPPORTED)
        set_source_files_properties(${__version_file}
            PROPERTIES COMPILE_OPTIONS -Wno-suggest-override)
    endif()

    target_compile_definitions(${TARGET}_version PRIVATE
        CI_BUILD_NUMBER=\"${CI_BUILD_NUMBER}\"
        $<TARGET_PROPERTY:${TARGET},INTERFACE_COMPILE_DEFINITIONS>
        $<TARGET_PROPERTY:${TARGET},COMPILE_DEFINITIONS>)
    target_include_directories(${TARGET}_version PRIVATE
        $<TARGET_PROPERTY:${TARGET},INTERFACE_INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:${TARGET},INCLUDE_DIRECTORIES>)
    target_link_libraries(${TARGET}_version PRIVATE
        $<TARGET_PROPERTY:${TARGET},LINK_LIBRARIES>)
    target_compile_options(${TARGET}_version PRIVATE
        $<TARGET_PROPERTY:${TARGET},INTERFACE_COMPILE_OPTIONS>
        $<TARGET_PROPERTY:${TARGET},COMPILE_OPTIONS>)
    set_target_properties(${TARGET}_version
        PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE
        $<TARGET_PROPERTY:${TARGET},INTERPROCEDURAL_OPTIMIZATION_RELEASE>)

    target_sources(${TARGET} PRIVATE $<TARGET_OBJECTS:${TARGET}_version>)
    unset(__version_file)
endmacro()

function(ov_add_library_version library)
    if(NOT DEFINED OpenVINO_SOVERSION)
        message(FATAL_ERROR "Internal error: OpenVINO_SOVERSION is not defined")
    endif()

    if(ENABLE_LIBRARY_VERSIONING)
        set_target_properties(${library} PROPERTIES
            SOVERSION ${OpenVINO_SOVERSION}
            VERSION ${OpenVINO_VERSION})
    endif()

    # only the DLL is renamed, the import library keeps its name (openvino.lib)
    if(ENABLE_WIN_LIBRARY_SUFFIX)
        set_target_properties(${library} PROPERTIES
            RUNTIME_OUTPUT_NAME ${library}${OpenVINO_SOVERSION})
    endif()
endfunction()

#
# ov_add_legacy_name_forwarder(<library> COMPONENT <component> [<more install(TARGETS) options>])
#
# With ENABLE_WIN_LIBRARY_SUFFIX, builds and installs <library>.dll next to <library><SOVERSION>.dll.
# It has no code: every export forwards to <library><SOVERSION>.dll, so code that loads the old name
# at runtime (LoadLibrary, DllImport, ctypes) gets the same single runtime. Nothing links to it.
#
function(ov_add_legacy_name_forwarder library)
    if(NOT ENABLE_WIN_LIBRARY_SUFFIX)
        return()
    endif()

    cmake_parse_arguments(FWD "" "COMPONENT" "" ${ARGN})

    set(forwarder ${library}_legacy_name)
    set(gen_dir "${CMAKE_CURRENT_BINARY_DIR}/${forwarder}/$<CONFIG>")
    set(script "${OpenVINODeveloperScripts_DIR}/legacy_name/generate_forwarder.cmake")

    # shortcut: reads exports with MSVC "link /dump"; lld-link has no /dump, use llvm-readobj there if needed
    add_custom_command(OUTPUT "${gen_dir}/forwarders.def" "${gen_dir}/anchor.c"
        COMMAND "${CMAKE_COMMAND}"
            -D "DLL=$<TARGET_FILE:${library}>"
            -D "LIB=$<TARGET_LINKER_FILE:${library}>"
            -D "LINKER=${CMAKE_LINKER}"
            -D "DEF=${gen_dir}/forwarders.def"
            -D "ANCHOR=${gen_dir}/anchor.c"
            -P "${script}"
        DEPENDS ${library} "${script}"
        COMMENT "Generating ${library} legacy name forwarders"
        VERBATIM)

    add_library(${forwarder} MODULE "${gen_dir}/anchor.c" "${gen_dir}/forwarders.def")
    # the import library resolves the C-named forwarders and provides the anchor import
    target_link_libraries(${forwarder} PRIVATE ${library})
    set_target_properties(${forwarder} PROPERTIES OUTPUT_NAME ${library} PDB_NAME ${forwarder})
    # no code, no CRT; /NOIMPLIB keeps the real ${library}.lib from being overwritten
    target_link_options(${forwarder} PRIVATE /NOENTRY /NODEFAULTLIB /NOIMPLIB /NOEXP)

    ov_add_vs_version_file(NAME ${forwarder}
        FILEDESCRIPTION "${library} legacy name, forwards to ${library}${OpenVINO_SOVERSION}")
    ov_add_api_validator_post_build_step(TARGET ${forwarder})

    install(TARGETS ${forwarder}
            LIBRARY DESTINATION ${OV_CPACK_RUNTIMEDIR} COMPONENT ${FWD_COMPONENT} ${FWD_UNPARSED_ARGUMENTS})
endfunction()
