# Copyright (C) 2018-2026 Intel Corporation
# Copyright (C) 2026 FUJITSU LIMITED
# SPDX-License-Identifier: Apache-2.0
#

set(GPU_CUDNN_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/cudnn_common.hpp
    ${CMAKE_CURRENT_LIST_DIR}/cudnn_context.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cudnn_context.hpp
    ${CMAKE_CURRENT_LIST_DIR}/cudnn_sdpa_graph.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cudnn_sdpa_graph.hpp
    ${CMAKE_CURRENT_LIST_DIR}/paged_attention_cudnn.cpp
    ${CMAKE_CURRENT_LIST_DIR}/paged_attention_cudnn.hpp
    ${CMAKE_CURRENT_LIST_DIR}/primitive_cudnn_base.hpp
)
