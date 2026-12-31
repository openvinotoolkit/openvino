/* Copyright (C) 2018-2026 Intel Corporation
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file graph_iterator.h
 * @brief C interface through which a client supplies an ONNX graph to the OpenVINO ONNX frontend.
 *
 * This interface coexists with the C++ interface in graph_iterator.hpp. It exchanges only plain C types, so the
 * client and OpenVINO do not have to agree on a C++ ABI. The header declares types only; it exports no functions.
 *
 * Usage:
 *   - The client fills an ov_onnx_graph_iterator_t (a context pointer and a pointer to a table of callbacks)
 *     and passes its address to ov::frontend::FrontEnd::load() as `const ov_onnx_graph_iterator_t*`, optionally
 *     followed by `bool enable_mmap` and `bool reuse_const_data`:
 *         frontend->load(ov::AnyVector{static_cast<const ov_onnx_graph_iterator_t*>(&gi), enable_mmap, reuse});
 *   - The frontend copies the struct. Ownership of `ctx` moves to the frontend as soon as load() is called with it,
 *     even if load() then fails: the frontend calls api->release(ctx) exactly once (if api and api->release are
 *     non-NULL). Pass a handle to load() at most once. FrontEnd::supported() does not take ownership.
 *
 * Object model:
 *   - Graph inputs and outputs are reported in model order by index. Operation nodes are reported in topological
 *     order by index; constants (initializers) are not nodes, they are reported as node input tensors with data.
 *   - acquire_node() returns a description of a whole node, valid until release_node().
 *
 * Lifetime of pointers returned by callbacks:
 *   - get_input/get_output tensors, get_model_dir and get_metadata strings: until release(ctx).
 *   - Everything reachable from an ov_onnx_gi_node_t, including nested graphs in GRAPH attributes: until
 *     release_node(). The frontend never calls release() on a nested graph.
 *   - get_last_error: until the next callback on the same ctx.
 *   - Tensor data (RAW, STRINGS): if load() is called with reuse_const_data == true, the data must stay valid
 *     as long as the resulting ov::Model lives; otherwise until release_node()/release().
 *
 * Threading: the callbacks of one graph are never called concurrently.
 * Errors: callbacks must not let C++ exceptions escape; fallible callbacks return an OV_ONNX_GI_* status.
 *
 * Versioning: the frontend accepts only OV_ONNX_GRAPH_ITERATOR_VERSION. The leading fields of
 * ov_onnx_graph_iterator_t (version, struct_size, ctx, api) and of ov_onnx_graph_iterator_api_t (version,
 * struct_size, release) keep their layout in every version.
 */

#ifndef OPENVINO_FRONTEND_ONNX_GRAPH_ITERATOR_H
#define OPENVINO_FRONTEND_ONNX_GRAPH_ITERATOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OV_ONNX_GRAPH_ITERATOR_VERSION 1u

#if defined(_WIN32) && !defined(_WIN64)
#    define OV_ONNX_GI_CALL __cdecl
#else
#    define OV_ONNX_GI_CALL
#endif

/* All enum-valued fields are int32_t; the enums only name the constants. */

/* ---- status ------------------------------------------------------------------------------------------------- */
enum {
    OV_ONNX_GI_OK = 0,
    OV_ONNX_GI_FAIL = 1,
    OV_ONNX_GI_INVALID_ARGUMENT = 2,
    OV_ONNX_GI_OUT_OF_RANGE = 3
};

/* ---- basic types -------------------------------------------------------------------------------------------- */
/** Byte string; not necessarily NUL-terminated, may contain NUL. */
typedef struct ov_onnx_gi_string {
    const char* data;
    size_t size; /* bytes */
} ov_onnx_gi_string_t;

/* ---- tensors ------------------------------------------------------------------------------------------------ */
/** ov_onnx_gi_tensor_t::data_kind */
enum {
    OV_ONNX_GI_DATA_NONE = 0,     /* no data: graph input, activation */
    OV_ONNX_GI_DATA_RAW = 1,      /* data.raw: bytes in ONNX raw_data layout */
    OV_ONNX_GI_DATA_STRINGS = 2,  /* data.strings: elements of a string tensor */
    OV_ONNX_GI_DATA_EXTERNAL = 3  /* data.external: bytes in a file */
};

/** ov_onnx_gi_tensor_t::source_location: where the source model held an initializer's data. */
enum {
    OV_ONNX_GI_SOURCE_UNKNOWN = 0,  /* provider can't tell */
    OV_ONNX_GI_SOURCE_NONE = 1,     /* not in the source model (created, rewritten or replaced after loading) */
    OV_ONNX_GI_SOURCE_INTERNAL = 2, /* inline in the source model */
    OV_ONNX_GI_SOURCE_EXTERNAL = 3  /* in the source model's external data */
};

typedef struct ov_onnx_gi_tensor {
    const char* name;     /* UTF-8, NUL-terminated; "" (or NULL) = missing optional input/output */
    int32_t element_type; /* ONNX TensorProto.DataType; 0 (UNDEFINED) = dynamic */
    int32_t data_kind;    /* OV_ONNX_GI_DATA_* */
    int64_t rank;         /* -1 = dynamic rank (dims ignored) */
    const int64_t* dims;  /* `rank` entries; -1 = dynamic dimension */
    union {
        struct {
            const void* data; /* may be NULL only if size == 0 */
            size_t size;      /* bytes; sub-byte types packed as in ONNX raw_data */
        } raw;
        struct {
            const ov_onnx_gi_string_t* data;
            size_t count;
        } strings;
        struct {
            const char* location; /* UTF-8 path, relative to get_model_dir() */
            uint64_t offset;      /* bytes */
            uint64_t size;        /* bytes */
        } external;
    } data;

    /* Source provenance of an initializer, independent of how its data is supplied now. UNKNOWN for tensors
       without data. */
    int32_t source_location; /* OV_ONNX_GI_SOURCE_* */
    struct {
        const char* location; /* declared by the source model, relative to its directory; NULL if none */
        uint64_t offset;      /* bytes */
        uint64_t size;        /* bytes */
    } source_external;
} ov_onnx_gi_tensor_t;

typedef struct ov_onnx_gi_sparse_tensor {
    ov_onnx_gi_tensor_t values;
    ov_onnx_gi_tensor_t indices;
    int64_t rank; /* dense shape */
    const int64_t* dims;
} ov_onnx_gi_sparse_tensor_t;

/* ---- attributes --------------------------------------------------------------------------------------------- */
/** ov_onnx_gi_attribute_t::type; values are ONNX AttributeProto.AttributeType. */
enum {
    OV_ONNX_GI_ATTR_UNDEFINED = 0,
    OV_ONNX_GI_ATTR_FLOAT = 1,
    OV_ONNX_GI_ATTR_INT = 2,
    OV_ONNX_GI_ATTR_STRING = 3,
    OV_ONNX_GI_ATTR_TENSOR = 4,
    OV_ONNX_GI_ATTR_GRAPH = 5,
    OV_ONNX_GI_ATTR_FLOATS = 6,
    OV_ONNX_GI_ATTR_INTS = 7,
    OV_ONNX_GI_ATTR_STRINGS = 8,
    OV_ONNX_GI_ATTR_SPARSE_TENSOR = 11
};

typedef struct ov_onnx_graph_iterator ov_onnx_graph_iterator_t;

typedef struct ov_onnx_gi_attribute {
    const char* name; /* UTF-8, NUL-terminated */
    int32_t type;     /* OV_ONNX_GI_ATTR_* */
    union {
        float f;
        int64_t i;
        ov_onnx_gi_string_t s;
        struct {
            const float* data;
            size_t count;
        } floats;
        struct {
            const int64_t* data;
            size_t count;
        } ints;
        struct {
            const ov_onnx_gi_string_t* data;
            size_t count;
        } strings;
        const ov_onnx_gi_tensor_t* tensor;
        const ov_onnx_gi_sparse_tensor_t* sparse_tensor;
        const ov_onnx_graph_iterator_t* graph; /* borrowed; valid until release_node() */
    } value;
} ov_onnx_gi_attribute_t;

/* ---- nodes -------------------------------------------------------------------------------------------------- */
typedef struct ov_onnx_gi_node {
    const char* op_type;
    const char* name;
    const char* domain;    /* "" (or NULL) or "ai.onnx" for the default domain */
    int64_t opset_version; /* same meaning as DecoderBaseOperation::get_op_set() */
    size_t input_count;
    const ov_onnx_gi_tensor_t* inputs;
    size_t output_count;
    const ov_onnx_gi_tensor_t* outputs;
    size_t attribute_count;
    const ov_onnx_gi_attribute_t* attributes;
    const void* native_handle; /* optional, client-defined (e.g. const OrtNode*); may be NULL */
} ov_onnx_gi_node_t;

typedef struct ov_onnx_gi_metadata_entry {
    const char* key;
    const char* value;
} ov_onnx_gi_metadata_entry_t;

/* ---- function table ----------------------------------------------------------------------------------------- */
typedef struct ov_onnx_graph_iterator_api {
    uint32_t version;     /* OV_ONNX_GRAPH_ITERATOR_VERSION */
    uint32_t struct_size; /* sizeof(ov_onnx_graph_iterator_api_t) */

    /* lifetime */
    void(OV_ONNX_GI_CALL* release)(void* ctx);
    const char*(OV_ONNX_GI_CALL* get_last_error)(void* ctx); /* optional (may be NULL) */

    /* graph properties */
    const char*(OV_ONNX_GI_CALL* get_model_dir)(void* ctx);                     /* UTF-8; "" if unknown */
    int64_t(OV_ONNX_GI_CALL* get_opset_version)(void* ctx, const char* domain); /* -1 if absent */
    int32_t(OV_ONNX_GI_CALL* get_metadata)(void* ctx, const ov_onnx_gi_metadata_entry_t** entries, size_t* count);

    /* graph inputs / outputs, in model order */
    size_t(OV_ONNX_GI_CALL* get_input_count)(void* ctx);
    int32_t(OV_ONNX_GI_CALL* get_input)(void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor);
    size_t(OV_ONNX_GI_CALL* get_output_count)(void* ctx);
    int32_t(OV_ONNX_GI_CALL* get_output)(void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor);

    /* operation nodes, in topological order */
    size_t(OV_ONNX_GI_CALL* get_node_count)(void* ctx);
    int32_t(OV_ONNX_GI_CALL* acquire_node)(void* ctx, size_t index, const ov_onnx_gi_node_t** node);
    void(OV_ONNX_GI_CALL* release_node)(void* ctx, const ov_onnx_gi_node_t* node);
} ov_onnx_graph_iterator_api_t;

/* ---- handle passed to FrontEnd::load() as `const ov_onnx_graph_iterator_t*` --------------------------------- */
struct ov_onnx_graph_iterator {
    uint32_t version;     /* OV_ONNX_GRAPH_ITERATOR_VERSION */
    uint32_t struct_size; /* sizeof(ov_onnx_graph_iterator_t) */
    void* ctx;            /* client graph object, passed to every callback */
    const ov_onnx_graph_iterator_api_t* api;
};

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OPENVINO_FRONTEND_ONNX_GRAPH_ITERATOR_H */
