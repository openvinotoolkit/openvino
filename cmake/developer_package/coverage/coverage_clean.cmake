# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(NOT DEFINED OV_COVERAGE_REPORTS)
    message(FATAL_ERROR "OV_COVERAGE_REPORTS variable is not defined")
    return()
endif()

file(REMOVE_RECURSE "${OV_COVERAGE_REPORTS}")

if(NOT DEFINED OV_COVERAGE_DIRECTORY)
    message(FATAL_ERROR "OV_COVERAGE_DIRECTORY variable is not defined")
    return()
endif()

# remove .gcno files which are kept from the previous build

file(GLOB_RECURSE gcno_files "${OV_COVERAGE_DIRECTORY}/*.gcno")
foreach(file IN LISTS gcno_files)
    if(NOT file MATCHES "^(.*)/CMakeFiles/[^/]+\\.dir/(.+)\\.gcno$")
        continue()
    endif()
    set(object_dir "${CMAKE_MATCH_1}")
    set(source_rel "${CMAKE_MATCH_2}")

    # CMake encodes ".." as "__" in object paths of sources located outside the target directory
    string(REPLACE "/" ";" source_parts "${source_rel}")
    list(TRANSFORM source_parts REPLACE "^__$" "..")
    list(JOIN source_parts "/" source_rel)

    file(RELATIVE_PATH object_dir_rel "${CMAKE_BINARY_DIRECTORY}" "${object_dir}")
    set(source_file "${CMAKE_SOURCE_DIRECTORY}/${object_dir_rel}/${source_rel}")
    set(generated_file "${object_dir}/${source_rel}")

    if(NOT EXISTS "${source_file}" AND NOT EXISTS "${generated_file}")
        file(REMOVE "${file}")
        string(REPLACE "${CMAKE_BINARY_DIRECTORY}/" "" file "${file}")
        message("Removing ${file}")
    endif()
endforeach()
