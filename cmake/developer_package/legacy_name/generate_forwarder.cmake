# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Script mode, used by ov_add_legacy_name_forwarder(): writes a .def file that forwards every export
# of DLL to the same name in DLL, and a C source file with the symbols the linker needs for that.
# cmake -D DLL=<dll> -D LIB=<its import library> -D LINKER=<link.exe> -D DEF=<output .def>
#       -D ANCHOR=<output .c> -P generate_forwarder.cmake

foreach(var DLL LIB LINKER DEF ANCHOR)
    if(NOT ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

function(_ov_dump option file output_var)
    execute_process(COMMAND "${LINKER}" /dump ${option} "${file}"
                    OUTPUT_VARIABLE dump
                    ERROR_VARIABLE error
                    RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "'${LINKER} /dump ${option} ${file}' failed (${result}): ${error}")
    endif()
    set(${output_var} "${dump}" PARENT_SCOPE)
endfunction()

get_filename_component(target "${DLL}" NAME_WE)

# rows of "link /dump /exports": <ordinal> <hint> <RVA> <name>[ = <decorated name> (<undecorated name>)]
_ov_dump(/exports "${DLL}" dump)
set(row "\n +[0-9]+ +[0-9A-F]+ +[0-9A-F]+ +([^ \r\n]+)")
string(REGEX MATCHALL "${row}" exports "${dump}")
if(NOT exports)
    message(FATAL_ERROR "No exports found in ${DLL}")
endif()
list(GET exports 0 first)
string(REGEX REPLACE "${row}" "\\1" first "${first}")
list(TRANSFORM exports REPLACE "${row}" "    \\1=${target}.\\1")
list(JOIN exports "\n" forwarders)

# The linker resolves a C-named (undecorated) forwarder against a symbol before it emits the forwarder.
# Functions resolve from the import library; data has only __imp_<name> there, so define a dummy.
_ov_dump(/headers "${LIB}" dump)
set(member "Symbol name +: ([^ \r\n?][^ \r\n]*)[^\r\n]*\r?\n +Type +: data")
string(REGEX MATCHALL "${member}" c_data "${dump}")
list(TRANSFORM c_data REPLACE "${member}" "char \\1")
list(JOIN c_data ";\n" dummies)
if(dummies)
    string(APPEND dummies ";")
endif()

# The import makes the loader load the target together with the forwarder, so a missing target
# fails at LoadLibrary with 126 instead of at the first GetProcAddress with 127.
file(WRITE "${DEF}.tmp" "EXPORTS\n${forwarders}\n")
file(WRITE "${ANCHOR}.tmp" "#pragma comment(linker, \"/INCLUDE:__imp_${first}\")\n${dummies}\n")
foreach(output IN ITEMS "${DEF}" "${ANCHOR}")
    file(COPY_FILE "${output}.tmp" "${output}" ONLY_IF_DIFFERENT)
    file(REMOVE "${output}.tmp")
endforeach()
