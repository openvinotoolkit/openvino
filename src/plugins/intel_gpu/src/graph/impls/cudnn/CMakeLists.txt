# Copyright (C) 2018-2026 Intel Corporation
# Copyright (C) 2026 FUJITSU LIMITED
# SPDX-License-Identifier: Apache-2.0
#

if(NOT OV_GPU_WITH_CUDNN)
    return()
endif()

set(TARGET_NAME "openvino_intel_gpu_cudnn_backend${OV_GPU_SUFFIX}")

include(${CMAKE_CURRENT_LIST_DIR}/sources.cmake)

# cudnn-frontend is header only and is not vendored here: point CUDNN_FRONTEND_ROOT at a checkout
# (or an installed prefix) that contains include/cudnn_frontend.h.
find_path(CUDNN_FRONTEND_INCLUDE_DIR
    NAMES cudnn_frontend.h
    HINTS
        ${CUDNN_FRONTEND_ROOT}
        ENV CUDNN_FRONTEND_ROOT
    PATH_SUFFIXES include)
mark_as_advanced(CUDNN_FRONTEND_INCLUDE_DIR)

if(NOT CUDNN_FRONTEND_INCLUDE_DIR)
    message(FATAL_ERROR
        "cudnn_frontend.h was not found, but the cuDNN backend requires the header-only NVIDIA "
        "cudnn-frontend library (https://github.com/NVIDIA/cudnn-frontend). Set CUDNN_FRONTEND_ROOT to a "
        "checkout or install prefix containing include/cudnn_frontend.h, or configure with "
        "-DENABLE_CUDNN_FOR_GPU=OFF to build without the cuDNN backend.")
endif()
message(STATUS "Found cudnn_frontend.h: ${CUDNN_FRONTEND_INCLUDE_DIR}/cudnn_frontend.h")

# cuDNN is found directly instead of through the cuDNN::cuDNN target that the oneDNN for GPU build
# creates: that interface target adds CUDA_NO_HALF, which makes half and nv_bfloat16 undeclared in
# the cudnn-frontend headers.
find_path(CUDNN_HEADERS_DIR
    NAMES cudnn.h
    PATHS ${CUDAToolkit_INCLUDE_DIRS} /usr/include/${CMAKE_LIBRARY_ARCHITECTURE} /usr/include /usr/local/include
    NO_DEFAULT_PATH)
find_library(CUDNN_LIBRARY_PATH
    NAMES cudnn
    PATHS ${CUDAToolkit_LIBRARY_DIR} /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} /usr/lib64 /usr/local/lib
    NO_DEFAULT_PATH)
if(NOT CUDNN_HEADERS_DIR OR NOT CUDNN_LIBRARY_PATH)
    message(FATAL_ERROR "cuDNN headers or library were not found (cudnn.h, libcudnn). Install cuDNN or configure "
                        "with -DENABLE_CUDNN_FOR_GPU=OFF to build without the cuDNN backend.")
endif()
message(STATUS "Found cuDNN: ${CUDNN_LIBRARY_PATH}")

# ov_gpu_add_backend_target expands every LINK_LIBRARIES entry with $<TARGET_PROPERTY:...>, so the
# library has to be a target. An imported target also keeps oneDNN's cuDNN::cuDNN interface
# definitions (-DCUDA_NO_HALF) out of this backend.
add_library(openvino_intel_gpu_cudnn_imported SHARED IMPORTED GLOBAL)
set_target_properties(openvino_intel_gpu_cudnn_imported PROPERTIES
    IMPORTED_LOCATION "${CUDNN_LIBRARY_PATH}"
    INTERFACE_INCLUDE_DIRECTORIES "${CUDNN_HEADERS_DIR}")

ov_gpu_add_backend_target(
    NAME ${TARGET_NAME}
    SOURCES ${GPU_CUDNN_SOURCES}
    INCLUDES
        ${CUDNN_FRONTEND_INCLUDE_DIR}
        ${CUDNN_HEADERS_DIR}
    LINK_LIBRARIES
        openvino_intel_gpu_cudnn_imported
        CUDA::cuda_driver
        CUDA::cudart
        # cudnn-frontend references NVRTC for its runtime-compiled engines, even when the graphs this
        # backend builds are all pre-compiled plans.
        CUDA::nvrtc
    BYPASS
        ADD_CLANG_FORMAT
)

# CUDA and cuDNN headers are third-party headers: keep their warnings out of the plugin's error set.
target_include_directories(${TARGET_NAME} SYSTEM PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CUDNN_HEADERS_DIR}
    ${CUDNN_FRONTEND_INCLUDE_DIR})
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # <sycl/backend/cuda.hpp> carries a #warning about its own deprecation; its interop is still the
    # only way to get the CUDA context that matches the plugin's SYCL queue.
    target_compile_options(${TARGET_NAME} PRIVATE "-Wno-#warnings")
endif()

# cudnn-frontend uses half and nv_bfloat16, which CUDA_NO_HALF removes from the CUDA headers. The
# define is part of the oneDNN for GPU usage requirements, so undo it for this backend; CMake puts
# compile options after compile definitions, so the -U wins.
target_compile_options(${TARGET_NAME} PRIVATE "-UCUDA_NO_HALF")

add_sycl_to_target(TARGET ${TARGET_NAME})
