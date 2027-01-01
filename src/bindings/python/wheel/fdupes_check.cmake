# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

foreach(var Python3_EXECUTABLE WORKING_DIRECTORY REPORT_FILE WHEEL_VERSION PACKAGE_FILE CMAKE_SHARED_LIBRARY_SUFFIX)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "Variable ${var} is not defined")
    endif()
endforeach()

# find programs

find_program(fdupes_PROGRAM NAMES fdupes DOC "Path to fdupes")
if(NOT fdupes_PROGRAM)
    set(fdupes_install_msg "refer to your platform's package manager or install it manually.")
    if(CMAKE_HOST_LINUX)
        set(fdupes_install_msg "sudo apt-get install fdupes")
    elseif(CMAKE_HOST_APPLE)
        set(fdupes_install_msg "brew install fdupes")
    endif()
    message(WARNING "Failed to find 'fdupes' tool. Install it using: ${fdupes_install_msg}")
    return()
endif()

# execute

get_filename_component(wheel_name "${PACKAGE_FILE}" NAME)

execute_process(COMMAND ${Python3_EXECUTABLE} -m wheel unpack ${PACKAGE_FILE}
                WORKING_DIRECTORY ${WORKING_DIRECTORY}
                OUTPUT_VARIABLE output_message
                ERROR_VARIABLE error_message
                RESULT_VARIABLE exit_code
                OUTPUT_STRIP_TRAILING_WHITESPACE)

if(NOT exit_code EQUAL 0)
    message(FATAL_ERROR "Failed to unpack wheel package")
endif()

set(WORKING_DIRECTORY "${WORKING_DIRECTORY}/openvino-${WHEEL_VERSION}")
if(NOT EXISTS "${WORKING_DIRECTORY}")
    message(FATAL_ERROR "Failed to find ${WORKING_DIRECTORY}")
endif()

execute_process(COMMAND ${fdupes_PROGRAM} -f -r "${WORKING_DIRECTORY}"
                OUTPUT_VARIABLE duplicated_files
                ERROR_VARIABLE error_message
                RESULT_VARIABLE exit_code
                OUTPUT_STRIP_TRAILING_WHITESPACE)

# remove unpacked directory
file(REMOVE_RECURSE "${WORKING_DIRECTORY}")

# filtering of 'duplicated_files'

# fdupes prints one path per line, but CMake lists are separated by semicolons
string(REPLACE "\n" ";" duplicated_files "${duplicated_files}")
# escape the dot, so the suffix is matched literally
string(REPLACE "." "\\." library_suffix_regex "${CMAKE_SHARED_LIBRARY_SUFFIX}")

foreach(duplicated_file IN LISTS duplicated_files)
    # check only the file name, since the build path can contain anything
    get_filename_component(file_name "${duplicated_file}" NAME)
    if(file_name MATCHES "${library_suffix_regex}(\\.|$)" AND NOT file_name MATCHES "\\.pyi$")
        set(duplicated_libraries "${duplicated_file}\n${duplicated_libraries}")
    endif()
endforeach()

# write output

file(WRITE "${REPORT_FILE}" "${duplicated_libraries}")

if(duplicated_libraries)
    message(FATAL_ERROR "${duplicated_libraries}")
endif()
