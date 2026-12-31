/* Copyright (C) 2018-2026 Intel Corporation
 * SPDX-License-Identifier: Apache-2.0
 */

/* A graph iterator client written in C: keeps graph_iterator.h valid C and checks a C client end to end. */

#include "graph_iterator_c_client.h"

#include <stdlib.h>
#include <string.h>

#define ONNX_FLOAT 1

typedef struct identity_graph {
    int* released;
    int64_t dims[1];
    ov_onnx_gi_tensor_t x;
    ov_onnx_gi_tensor_t y;
    ov_onnx_gi_node_t node;
} identity_graph;

static void OV_ONNX_GI_CALL release(void* ctx) {
    identity_graph* graph = (identity_graph*)ctx;
    ++*graph->released;
    free(graph);
}

static const char* OV_ONNX_GI_CALL get_model_dir(void* ctx) {
    (void)ctx;
    return "";
}

static int64_t OV_ONNX_GI_CALL get_opset_version(void* ctx, const char* domain) {
    (void)ctx;
    return (domain == NULL || domain[0] == '\0') ? 13 : -1;
}

static int32_t OV_ONNX_GI_CALL get_metadata(void* ctx, const ov_onnx_gi_metadata_entry_t** entries, size_t* count) {
    (void)ctx;
    *entries = NULL;
    *count = 0;
    return OV_ONNX_GI_OK;
}

static size_t OV_ONNX_GI_CALL get_one(void* ctx) {
    (void)ctx;
    return 1;
}

static int32_t OV_ONNX_GI_CALL get_input(void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor) {
    if (index != 0) {
        return OV_ONNX_GI_OUT_OF_RANGE;
    }
    *tensor = &((identity_graph*)ctx)->x;
    return OV_ONNX_GI_OK;
}

static int32_t OV_ONNX_GI_CALL get_output(void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor) {
    if (index != 0) {
        return OV_ONNX_GI_OUT_OF_RANGE;
    }
    *tensor = &((identity_graph*)ctx)->y;
    return OV_ONNX_GI_OK;
}

static int32_t OV_ONNX_GI_CALL acquire_node(void* ctx, size_t index, const ov_onnx_gi_node_t** node) {
    if (index != 0) {
        return OV_ONNX_GI_OUT_OF_RANGE;
    }
    *node = &((identity_graph*)ctx)->node;
    return OV_ONNX_GI_OK;
}

static void OV_ONNX_GI_CALL release_node(void* ctx, const ov_onnx_gi_node_t* node) {
    (void)ctx;
    (void)node;
}

static const ov_onnx_graph_iterator_api_t identity_graph_api = {
    OV_ONNX_GRAPH_ITERATOR_VERSION,
    (uint32_t)sizeof(ov_onnx_graph_iterator_api_t),
    release,
    NULL, /* get_last_error */
    get_model_dir,
    get_opset_version,
    get_metadata,
    get_one, /* get_input_count */
    get_input,
    get_one, /* get_output_count */
    get_output,
    get_one, /* get_node_count */
    acquire_node,
    release_node,
};

static void init_tensor(ov_onnx_gi_tensor_t* tensor, const char* name, const int64_t* dims) {
    memset(tensor, 0, sizeof(*tensor));
    tensor->name = name;
    tensor->element_type = ONNX_FLOAT;
    tensor->data_kind = OV_ONNX_GI_DATA_NONE;
    tensor->rank = 1;
    tensor->dims = dims;
    tensor->source_location = OV_ONNX_GI_SOURCE_UNKNOWN;
}

int c_client_create_identity_graph(int* released, ov_onnx_graph_iterator_t* handle) {
    identity_graph* graph = (identity_graph*)malloc(sizeof(identity_graph));
    if (graph == NULL) {
        return OV_ONNX_GI_FAIL;
    }
    memset(graph, 0, sizeof(*graph));
    graph->released = released;
    graph->dims[0] = 2;
    init_tensor(&graph->x, "X", graph->dims);
    init_tensor(&graph->y, "Y", graph->dims);
    graph->node.op_type = "Identity";
    graph->node.name = "identity";
    graph->node.domain = "";
    graph->node.opset_version = 13;
    graph->node.input_count = 1;
    graph->node.inputs = &graph->x;
    graph->node.output_count = 1;
    graph->node.outputs = &graph->y;

    handle->version = OV_ONNX_GRAPH_ITERATOR_VERSION;
    handle->struct_size = (uint32_t)sizeof(ov_onnx_graph_iterator_t);
    handle->ctx = graph;
    handle->api = &identity_graph_api;
    return OV_ONNX_GI_OK;
}
