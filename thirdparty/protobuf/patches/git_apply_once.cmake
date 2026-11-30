# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Idempotently apply a git patch to the tree in the current working directory.
# Used as a FetchContent PATCH_COMMAND; FetchContent runs it with the working
# directory set to the dependency's populated source tree.
#
# Usage:
#   cmake -DPATCH=<absolute-path-to-.patch> -P git_apply_once.cmake
#   cmake -DPATCHES=<patch-1>;<patch-2> -P git_apply_once.cmake
#
# PATCHES applies several patches in order (each idempotently). PATCH remains
# supported for a single patch.
#
# If a patch already applies in reverse, it is considered applied and the
# step is skipped, so re-running configure/populate does not fail.

if((NOT DEFINED PATCH OR PATCH STREQUAL "") AND
   (NOT DEFINED PATCHES OR PATCHES STREQUAL ""))
    message(FATAL_ERROR "git_apply_once.cmake: PATCH or PATCHES argument is required")
endif()

if(DEFINED PATCHES AND NOT PATCHES STREQUAL "")
    set(_patch_list "${PATCHES}")
elseif(DEFINED PATCH AND NOT PATCH STREQUAL "")
    set(_patch_list "${PATCH}")
else()
    set(_patch_list "")
endif()

foreach(_patch IN LISTS _patch_list)
    if(NOT EXISTS "${_patch}")
        message(FATAL_ERROR "git_apply_once.cmake: patch file does not exist: ${_patch}")
    endif()
endforeach()

find_package(Git QUIET REQUIRED)

foreach(_patch IN LISTS _patch_list)
# Reverse-check succeeds only if the patch is already applied -> nothing to do.
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -c core.autocrlf=false apply
        --reverse --check --ignore-whitespace --ignore-space-change "${_patch}"
    RESULT_VARIABLE _reverse_rc
    OUTPUT_QUIET
    ERROR_QUIET)

if(_reverse_rc EQUAL 0)
    message(STATUS "git_apply_once: patch already applied: ${_patch}")
    continue()
endif()

execute_process(
    COMMAND "${GIT_EXECUTABLE}" -c core.autocrlf=false apply
        --ignore-whitespace --ignore-space-change "${_patch}"
    RESULT_VARIABLE _apply_rc
    ERROR_VARIABLE _apply_err)

if(NOT _apply_rc EQUAL 0)
    message(FATAL_ERROR "git_apply_once: failed to apply ${_patch}:\n${_apply_err}")
endif()

message(STATUS "git_apply_once: applied patch: ${_patch}")

endforeach()
