# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Headers shared by the SYCL implementations of every runtime.
set(GPU_SYCL_HEADERS
    ${CMAKE_CURRENT_LIST_DIR}/primitive_sycl_base.h
)

# impl_example.{hpp,cpp}: the example of a SYCL implementation for the OpenCL runtime's SYCL interop, built for the
# runtimes other than SYCL. eltwise.{hpp,cpp} and mem_adapter.hpp are the example for the SYCL runtime: they stay here
# as the starting point for SYCL implementations added later, but are neither built nor registered, so add them back to
# the build and check that they still compile when using them.
set(GPU_SYCL_IMPL_EXAMPLE_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/impl_example.hpp
    ${CMAKE_CURRENT_LIST_DIR}/impl_example.cpp
)
