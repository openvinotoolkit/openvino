// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "openvino/runtime/tensor.hpp"
#include "openvino/util/mmap_object.hpp"
#include "transformations/utils/gguf_quants.hpp"

namespace ov::frontend::gguf {

// GGUF metadata value type ids (the kv-pair value encoding).
enum GgufValueType {
    GGUF_VALUE_TYPE_UINT8 = 0,
    GGUF_VALUE_TYPE_INT8 = 1,
    GGUF_VALUE_TYPE_UINT16 = 2,
    GGUF_VALUE_TYPE_INT16 = 3,
    GGUF_VALUE_TYPE_UINT32 = 4,
    GGUF_VALUE_TYPE_INT32 = 5,
    GGUF_VALUE_TYPE_FLOAT32 = 6,
    GGUF_VALUE_TYPE_BOOL = 7,
    GGUF_VALUE_TYPE_STRING = 8,
    GGUF_VALUE_TYPE_ARRAY = 9,
    GGUF_VALUE_TYPE_UINT64 = 10,
    GGUF_VALUE_TYPE_INT64 = 11,
    GGUF_VALUE_TYPE_FLOAT64 = 12,
};

// A metadata value: scalars are stored as an ov::Tensor of shape {} (so that numeric
// metadata round-trips through ov::element types), strings as std::string, and arrays as
// an ov::Tensor of shape {n} or a vector<std::string>.
using GGUFMetaData =
    std::variant<std::monostate, float, int, ov::Tensor, std::string, std::vector<std::string>, std::vector<int32_t>>;

struct GgufWeight {
    ov::Tensor data;
    ov::Shape shape;
    GgufTensorType qtype = GGUF_TYPE_F32;
    std::string source_name;
    bool native = true;
    bool preserve_raw = false;
    std::filesystem::path external_source;
    uint64_t external_offset = 0;
    std::shared_ptr<ov::MappedMemory> mapped;

    GgufWeight() = default;
    GgufWeight(const ov::Tensor& tensor);
};

using GgufWeightTable = std::unordered_map<std::string, GgufWeight>;

// Raw weight descriptors retain the source mapping without unpacking quantized tensors.
using GGUFLoad = std::tuple<std::unordered_map<std::string, GGUFMetaData>,
                            GgufWeightTable,
                            std::vector<std::shared_ptr<ov::MappedMemory>>>;

// Select formats to retain as native blocks during deferred weight materialization.
struct GGUFLoadOptions {
    bool preserve_q4_k = false;
    bool preserve_q5_k = false;
    bool preserve_q6_k = false;
    bool preserve_q8_0 = false;
    bool preserve_q4_0 = false;
    bool preserve_q4_1 = false;
    bool preserve_q3_k = false;
    bool preserve_iq2_xs = false;
    bool preserve_iq2_s = false;
    bool preserve_iq3_xxs = false;
    bool preserve_iq3_s = false;
};

ov::element::Type gguf_raw_element_type(GgufTensorType type);

struct WeightTensors;

WeightTensors allocate_gguf_weight(const GgufWeight& source, const ov::Shape& shape);
void unpack_gguf_weight_into(const GgufWeight& source, WeightTensors& destination);
WeightTensors unpack_gguf_weight(const GgufWeight& source);
bool gguf_column_groups_are_aligned(const GgufWeight& source, const std::vector<int64_t>& columns);
size_t gguf_weight_group_size(const GgufWeight& source);
// Q2_0, PQ2_0 and PTQ1_0 share the ternary Q2_0 code layout.
bool gguf_is_q2_0_family(GgufTensorType type);
// Whether rows of `a` and `b` unpack into tensors of the same types, so they can share one buffer.
bool gguf_same_unpacked_layout(const GgufWeight& a, const GgufWeight& b);
// Hint the OS to drop the mmap pages backing source.data after it has been unpacked.
void evict_gguf_weight(const GgufWeight& source);
// Types unpacked to u2 weights: the Q2_0 family plus Q2_K.
bool gguf_has_u2_weights(GgufTensorType type);

// Parse GGUF metadata and raw weight descriptors.
GGUFLoad get_gguf_data(const std::filesystem::path& file);
GGUFLoad get_gguf_data(const std::filesystem::path& file, const GGUFLoadOptions& options);
GGUFLoad get_gguf_data(const std::vector<std::filesystem::path>& files);
GGUFLoad get_gguf_data(const std::vector<std::filesystem::path>& files, const GGUFLoadOptions& options);

// Reverse of the GGML dimension order (GGUF stores dims fastest-first).
ov::Shape get_shape(const GgufTensor& tensor);

}  // namespace ov::frontend::gguf
