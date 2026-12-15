# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Resolves the prebuilt model runner library of the DSL path (npudsl) and the C interface it was built against (npudsl_runner_abi.h): one archive made by the npu_dsl
# repository (eng/model_runner/tools/package_npudsl_prebuilt.py), pinned below by runner API version, commit and SHA256:
#     npudsl_runner_windows-<runner api version>-<commit>.zip
#         lib/npudsl.dll    include/npudsl_runner_abi.h    build_manifest.json
# The library and the header come from the same archive, so they cannot disagree; the header is not part of this repository.
#
#     NPU_DSL_SERVER_PATH (environment variable or cmake option): where the archive is, an https URL or a local directory.
#     NPU_DSL_ROOT (environment variable or cmake option): an extracted archive; skips the download. Its files are still checked against its build_manifest.json.
#     ARTIFACTORY_USER and ARTIFACTORY_TOKEN (environment variables): the account and its reference token, sent as basic authentication when the server needs it.
#
# Checked, each a FATAL_ERROR: the archive's SHA256 against the pin; every file of the archive against build_manifest.json; the manifest's runner API version
# against the one the plugin is written for.
#
# To update the prebuilt library, update NPU_DSL_RUNNER_API_VERSION, NPU_DSL_COMMIT_SHA and NPU_DSL_WINDOWS_CHECKSUM with what package_npudsl_prebuilt.py printed.

if(ENABLE_INTEL_NPU_DSL)
    message(STATUS "Resolving the prebuilt DSL model runner library...")

    set(NPU_DSL_RUNNER_API_VERSION 7)
    set(NPU_DSL_COMMIT_SHA 2d9aebcf)
    set(NPU_DSL_WINDOWS_CHECKSUM a1c4b419ab82e35538c0c3bd14e7cb7341211979bcc3ac7075e2f55a28349604)

    if(NOT WIN32)
        message(FATAL_ERROR "ENABLE_INTEL_NPU_DSL: there is no prebuilt DSL model runner library for this OS yet (Windows only).")
    endif()
    set(NPU_DSL_LIB_NAME "npudsl.dll")
    set(NPU_DSL_ARCHIVE_NAME "npudsl_runner_windows-${NPU_DSL_RUNNER_API_VERSION}-${NPU_DSL_COMMIT_SHA}.zip")
    set(NPU_DSL_CHECKSUM "${NPU_DSL_WINDOWS_CHECKSUM}")

    if(DEFINED ENV{NPU_DSL_ROOT} AND NOT "$ENV{NPU_DSL_ROOT}" STREQUAL "")
        set(NPU_DSL_ROOT "$ENV{NPU_DSL_ROOT}")
    endif()

    if(NOT NPU_DSL_ROOT)
        if(DEFINED ENV{NPU_DSL_SERVER_PATH} AND NOT "$ENV{NPU_DSL_SERVER_PATH}" STREQUAL "")
            set(NPU_DSL_SERVER_PATH "$ENV{NPU_DSL_SERVER_PATH}")
        endif()
        if(NOT NPU_DSL_SERVER_PATH)
            message(FATAL_ERROR "ENABLE_INTEL_NPU_DSL needs the prebuilt DSL model runner library ${NPU_DSL_ARCHIVE_NAME}: set NPU_DSL_SERVER_PATH (environment variable or "
                                "cmake option) to where it is (an https URL or a local directory), or NPU_DSL_ROOT to an extracted archive.")
        endif()

        set(NPU_DSL_DOWNLOAD_DIR "${CMAKE_BINARY_DIR}/npu_dsl_prebuilt")
        set(NPU_DSL_ARCHIVE "${NPU_DSL_DOWNLOAD_DIR}/${NPU_DSL_ARCHIVE_NAME}")
        set(NPU_DSL_ROOT "${NPU_DSL_DOWNLOAD_DIR}/npudsl_runner_${NPU_DSL_RUNNER_API_VERSION}-${NPU_DSL_COMMIT_SHA}")

        set(NPU_DSL_NEED_ARCHIVE TRUE)
        if(EXISTS "${NPU_DSL_ARCHIVE}")
            file(SHA256 "${NPU_DSL_ARCHIVE}" NPU_DSL_ARCHIVE_SHA256)
            if(NPU_DSL_ARCHIVE_SHA256 STREQUAL NPU_DSL_CHECKSUM)
                set(NPU_DSL_NEED_ARCHIVE FALSE)
            endif()
        endif()
        if(NPU_DSL_NEED_ARCHIVE)
            file(MAKE_DIRECTORY "${NPU_DSL_DOWNLOAD_DIR}")
            file(REMOVE "${NPU_DSL_ARCHIVE}")
            if(EXISTS "${NPU_DSL_SERVER_PATH}/${NPU_DSL_ARCHIVE_NAME}")
                message(STATUS "Copying ${NPU_DSL_SERVER_PATH}/${NPU_DSL_ARCHIVE_NAME}")
                file(COPY_FILE "${NPU_DSL_SERVER_PATH}/${NPU_DSL_ARCHIVE_NAME}" "${NPU_DSL_ARCHIVE}")
            else()
                set(NPU_DSL_HEADERS)
                if(DEFINED ENV{ARTIFACTORY_USER} AND DEFINED ENV{ARTIFACTORY_TOKEN})
                    set(NPU_DSL_HEADERS USERPWD "$ENV{ARTIFACTORY_USER}:$ENV{ARTIFACTORY_TOKEN}")
                endif()
                message(STATUS "Downloading ${NPU_DSL_SERVER_PATH}/${NPU_DSL_ARCHIVE_NAME}")
                file(DOWNLOAD "${NPU_DSL_SERVER_PATH}/${NPU_DSL_ARCHIVE_NAME}" "${NPU_DSL_ARCHIVE}" STATUS NPU_DSL_STATUS ${NPU_DSL_HEADERS} SHOW_PROGRESS)
                list(GET NPU_DSL_STATUS 0 NPU_DSL_STATUS_CODE)
                if(NOT NPU_DSL_STATUS_CODE EQUAL 0)
                    file(REMOVE "${NPU_DSL_ARCHIVE}")
                    message(FATAL_ERROR "Failed to download ${NPU_DSL_SERVER_PATH}/${NPU_DSL_ARCHIVE_NAME}: ${NPU_DSL_STATUS}")
                endif()
            endif()
            file(SHA256 "${NPU_DSL_ARCHIVE}" NPU_DSL_ARCHIVE_SHA256)
            if(NOT NPU_DSL_ARCHIVE_SHA256 STREQUAL NPU_DSL_CHECKSUM)
                file(REMOVE "${NPU_DSL_ARCHIVE}")
                message(FATAL_ERROR "${NPU_DSL_ARCHIVE_NAME}: SHA256 is ${NPU_DSL_ARCHIVE_SHA256}, this script pins ${NPU_DSL_CHECKSUM}. The archive was removed.")
            endif()
            file(REMOVE_RECURSE "${NPU_DSL_ROOT}")
        endif()
        if(NOT EXISTS "${NPU_DSL_ROOT}/build_manifest.json")
            file(REMOVE_RECURSE "${NPU_DSL_ROOT}")
            file(ARCHIVE_EXTRACT INPUT "${NPU_DSL_ARCHIVE}" DESTINATION "${NPU_DSL_ROOT}")
        endif()
    endif()

    # every file against the manifest, and the manifest against what the plugin is written for (also for an NPU_DSL_ROOT given by hand)
    if(NOT EXISTS "${NPU_DSL_ROOT}/build_manifest.json")
        message(FATAL_ERROR "${NPU_DSL_ROOT}/build_manifest.json not found: it is not an extracted DSL model runner archive.")
    endif()
    file(READ "${NPU_DSL_ROOT}/build_manifest.json" NPU_DSL_MANIFEST)
    string(JSON NPU_DSL_API_VERSION GET "${NPU_DSL_MANIFEST}" runner_api_version)
    string(JSON NPU_DSL_COMMIT GET "${NPU_DSL_MANIFEST}" npudsl_commit)
    if(NPU_DSL_API_VERSION LESS NPU_DSL_RUNNER_API_VERSION)
        message(FATAL_ERROR "The DSL model runner library in ${NPU_DSL_ROOT} is runner API ${NPU_DSL_API_VERSION}, the plugin needs ${NPU_DSL_RUNNER_API_VERSION}.")
    endif()
    string(JSON NPU_DSL_FILES GET "${NPU_DSL_MANIFEST}" files)
    string(JSON NPU_DSL_FILE_COUNT LENGTH "${NPU_DSL_FILES}")
    if(NPU_DSL_FILE_COUNT LESS 2)
        message(FATAL_ERROR "${NPU_DSL_ROOT}/build_manifest.json lists ${NPU_DSL_FILE_COUNT} files, the library and the header are expected.")
    endif()
    math(EXPR NPU_DSL_LAST "${NPU_DSL_FILE_COUNT} - 1")
    foreach(NPU_DSL_INDEX RANGE ${NPU_DSL_LAST})
        string(JSON NPU_DSL_FILE_NAME MEMBER "${NPU_DSL_FILES}" ${NPU_DSL_INDEX})
        string(JSON NPU_DSL_FILE_SHA256 GET "${NPU_DSL_FILES}" "${NPU_DSL_FILE_NAME}")
        if(NOT EXISTS "${NPU_DSL_ROOT}/${NPU_DSL_FILE_NAME}")
            message(FATAL_ERROR "${NPU_DSL_ROOT}: ${NPU_DSL_FILE_NAME} of the manifest is missing.")
        endif()
        file(SHA256 "${NPU_DSL_ROOT}/${NPU_DSL_FILE_NAME}" NPU_DSL_ACTUAL_SHA256)
        if(NOT NPU_DSL_ACTUAL_SHA256 STREQUAL NPU_DSL_FILE_SHA256)
            message(FATAL_ERROR "${NPU_DSL_ROOT}/${NPU_DSL_FILE_NAME}: SHA256 is ${NPU_DSL_ACTUAL_SHA256}, build_manifest.json says ${NPU_DSL_FILE_SHA256}.")
        endif()
    endforeach()
    foreach(NPU_DSL_REQUIRED "lib/${NPU_DSL_LIB_NAME}" "include/npudsl_runner_abi.h")
        if(NOT EXISTS "${NPU_DSL_ROOT}/${NPU_DSL_REQUIRED}")
            message(FATAL_ERROR "${NPU_DSL_ROOT}/${NPU_DSL_REQUIRED} is missing.")
        endif()
    endforeach()
    message(STATUS "Using the prebuilt DSL model runner library from ${NPU_DSL_ROOT} (runner API ${NPU_DSL_API_VERSION}, npu_dsl commit ${NPU_DSL_COMMIT})")

    set(NPU_DSL_INCLUDE_DIR "${NPU_DSL_ROOT}/include")
    set(NPU_DSL_LIB "${NPU_DSL_ROOT}/lib/${NPU_DSL_LIB_NAME}")

    if(USE_BUILD_TYPE_SUBFOLDER)
        set(NPU_DSL_LIB_DESTINATION ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
    else()
        set(NPU_DSL_LIB_DESTINATION "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${CMAKE_BUILD_TYPE}")
    endif()
    # COPY_FILE, not COPY: the archive's fixed timestamps make COPY keep an older library with the same timestamp
    file(MAKE_DIRECTORY "${NPU_DSL_LIB_DESTINATION}")
    file(COPY_FILE "${NPU_DSL_LIB}" "${NPU_DSL_LIB_DESTINATION}/${NPU_DSL_LIB_NAME}" ONLY_IF_DIFFERENT)
    message(STATUS "Copying the prebuilt DSL model runner library ${NPU_DSL_LIB} to ${NPU_DSL_LIB_DESTINATION}")
    install(FILES "${NPU_DSL_LIB}" DESTINATION ${OV_CPACK_PLUGINSDIR} COMPONENT ${NPU_PLUGIN_COMPONENT})
endif()
