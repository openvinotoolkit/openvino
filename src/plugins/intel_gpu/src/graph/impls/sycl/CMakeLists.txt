# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(NOT OV_GPU_WITH_SYCL)
    return()
endif()

set(TARGET_NAME "openvino_intel_gpu_sycl_backend${OV_GPU_SUFFIX}")

include(${CMAKE_CURRENT_LIST_DIR}/sources.cmake)

set(SYCL_BACKEND_SOURCES ${GPU_SYCL_HEADERS})
if(OV_GPU_RT STREQUAL "SYCL")
    # No SYCL implementation is built for the SYCL runtime: OpenCL C kernels run on every SYCL device through the
    # vendor kernel builders, and eltwise.{hpp,cpp} stay as the example but are not built (see sources.cmake).
    # Append the sources of the SYCL implementations added for it here.
else()
    list(APPEND SYCL_BACKEND_SOURCES ${GPU_SYCL_IMPL_EXAMPLE_SOURCES})
endif()

# A backend with nothing to compile is not created: the graph links only the backends whose targets exist.
set(SYCL_BACKEND_COMPILED_SOURCES ${SYCL_BACKEND_SOURCES})
list(FILTER SYCL_BACKEND_COMPILED_SOURCES INCLUDE REGEX "\\.cpp$")
if(NOT SYCL_BACKEND_COMPILED_SOURCES)
    return()
endif()

ov_gpu_add_backend_target(
    NAME ${TARGET_NAME}
    SOURCES ${SYCL_BACKEND_SOURCES}
)

add_sycl_to_target(TARGET ${TARGET_NAME})
