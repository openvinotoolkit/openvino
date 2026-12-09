/* Copyright (C) 2018-2026 Intel Corporation
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GRAPH_ITERATOR_C_CLIENT_H
#define GRAPH_ITERATOR_C_CLIENT_H

#include "openvino/frontend/onnx/graph_iterator.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Creates Y = Identity(X), X and Y f32 [2]. release() increments *released and frees the graph. */
int c_client_create_identity_graph(int* released, ov_onnx_graph_iterator_t* handle);

#ifdef __cplusplus
}
#endif

#endif /* GRAPH_ITERATOR_C_CLIENT_H */
