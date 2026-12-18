// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/utils/gguf_weight_graph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type_info.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/decompositions/low_precision_dequantize.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/bitwise_right_shift.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/util/common_util.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::frontend::gguf {

GgufBlockLayout gguf_block_layout(uint32_t type) {
    switch (type) {
    case GGUF_TYPE_F32:
        return {1, 4};
    case GGUF_TYPE_F16:
        return {1, 2};
    case GGUF_TYPE_Q4_0:
        return {32, 18};
    case GGUF_TYPE_Q1_0:
        return {128, 18};
    case GGUF_TYPE_Q4_1:
        return {32, 20};
    case GGUF_TYPE_Q5_0:
        return {32, 22};
    case GGUF_TYPE_Q5_1:
        return {32, 24};
    case GGUF_TYPE_Q8_0:
        return {32, 34};
    case GGUF_TYPE_Q8_1:
        return {32, 36};
    case GGUF_TYPE_Q2_K:
        return {256, 84};
    case GGUF_TYPE_Q2_0:
        return {64, 18};  // f16 scale + 64x 2-bit codes (16 bytes)
    case GGUF_TYPE_PQ2_0:
        return {128, 34};
    case GGUF_TYPE_PTQ1_0:
        return {128, 28};
    case GGUF_TYPE_Q3_K:
        return {256, 110};
    case GGUF_TYPE_Q4_K:
        return {256, 144};
    case GGUF_TYPE_Q5_K:
        return {256, 176};
    case GGUF_TYPE_Q6_K:
        return {256, 210};
    case GGUF_TYPE_Q8_K:
        return {256, 292};
    case GGUF_TYPE_I8:
        return {1, 1};
    case GGUF_TYPE_I16:
        return {1, 2};
    case GGUF_TYPE_I32:
        return {1, 4};
    case GGUF_TYPE_I64:
        return {1, 8};
    case GGUF_TYPE_F64:
        return {1, 8};
    case GGUF_TYPE_BF16:
        return {1, 2};
    case GGUF_TYPE_MXFP4:
        return {32, 17};  // 1-byte E8M0 scale + 16 bytes (32x 4-bit)
    default:
        return {0, 0};
    }
}

ov::element::Type gguf_native_element_type(uint32_t type) {
    switch (type) {
    case GGUF_TYPE_Q4_0:
        return element::ggufq40;
    case GGUF_TYPE_Q4_1:
        return element::ggufq41;
    case GGUF_TYPE_Q4_K:
        return element::ggufq4k;
    case GGUF_TYPE_Q5_K:
        return element::ggufq5k;
    case GGUF_TYPE_Q6_K:
        return element::ggufq6k;
    case GGUF_TYPE_Q8_0:
        return element::ggufq80;
    case GGUF_TYPE_Q3_K:
        return element::ggufq3k;
    case GGUF_TYPE_Q2_K:
        return element::ggufq2k;
    case GGUF_TYPE_Q5_0:
        return element::ggufq50;
    case GGUF_TYPE_Q5_1:
        return element::ggufq51;
    case GGUF_TYPE_Q8_1:
        return element::ggufq81;
    case GGUF_TYPE_Q8_K:
        return element::ggufq8k;
    case GGUF_TYPE_Q1_0:
        return element::ggufq10;
    case GGUF_TYPE_Q2_0:
        return element::ggufq20;
    case GGUF_TYPE_PQ2_0:
        return element::ggufpq20;
    case GGUF_TYPE_PTQ1_0:
        return element::ggufptq10;
    case GGUF_TYPE_MXFP4:
        return element::ggufmxfp4;
    default:
        return element::dynamic;
    }
}

size_t gguf_packed_byte_size(GgufTensorType type, const Shape& shape) {
    const auto layout = gguf_block_layout(type);
    OPENVINO_ASSERT(layout.items_per_block != 0, "Unsupported GGUF weight type: ", type);
    const auto columns = shape.empty() ? size_t{1} : shape.back();
    OPENVINO_ASSERT(columns % layout.items_per_block == 0, "GGUF weight columns are not block-aligned: ", shape);
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
        return 0;
    size_t elements = 1;
    for (const auto extent : shape) {
        OPENVINO_ASSERT(extent <= std::numeric_limits<size_t>::max() / elements, "GGUF weight element count overflow");
        elements *= extent;
    }
    const size_t blocks = elements / layout.items_per_block;
    OPENVINO_ASSERT(blocks <= std::numeric_limits<size_t>::max() / layout.bytes_per_block,
                    "GGUF weight byte size overflow");
    return blocks * layout.bytes_per_block;
}

std::optional<QuantLayout> quant_layout(uint32_t type, const std::string& name, bool fractional_zero_point) {
    constexpr bool asymmetric = true;
    constexpr bool symmetric = false;
    switch (type) {
    case GGUF_TYPE_Q4_0:
        return QuantLayout{ov::element::i4, 1, ov::element::f16, 32, symmetric};
    case GGUF_TYPE_Q1_0:
        return QuantLayout{ov::element::u1, 1, ov::element::f16, 128, symmetric};
    case GGUF_TYPE_Q3_K:
        // Plugins have no u3 Gather; embedding tables keep centered i4 codes.
        return QuantLayout{q3_k_keeps_i4(name) ? ov::element::i4 : ov::element::u3, 1, ov::element::f16, 16, symmetric};
    case GGUF_TYPE_Q5_0:
    case GGUF_TYPE_Q8_0:
    case GGUF_TYPE_Q8_1:
        return QuantLayout{ov::element::i8, 1, ov::element::f16, 32, symmetric};
    case GGUF_TYPE_Q6_K:
        return QuantLayout{ov::element::i8, 1, ov::element::f16, 16, symmetric};
    case GGUF_TYPE_Q8_K:
        // 256 i8 weights + an f32 (not f16) scale + 16 i16 bsums, which the dequant ignores.
        return QuantLayout{ov::element::i8, 1, ov::element::f32, 256, symmetric};
    case GGUF_TYPE_Q2_K:
        return QuantLayout{ov::element::u2, 1, ov::element::f16, 16, asymmetric};
    case GGUF_TYPE_Q2_0:
        return QuantLayout{ov::element::u2, 1, ov::element::f16, 64, asymmetric};
    case GGUF_TYPE_PQ2_0:
    case GGUF_TYPE_PTQ1_0:
        return QuantLayout{ov::element::u2, 1, ov::element::f16, 128, asymmetric};
    case GGUF_TYPE_Q4_1:
    case GGUF_TYPE_Q4_K:
        return QuantLayout{ov::element::u32, 8, ov::element::f16, 32, asymmetric};
    case GGUF_TYPE_Q5_1:
        return QuantLayout{ov::element::i8, 1, ov::element::f16, 32, asymmetric};
    case GGUF_TYPE_Q5_K:
        return native_q5_k_is_symmetric(name, fractional_zero_point)
                   ? QuantLayout{ov::element::i8, 1, ov::element::f16, 32, symmetric}
                   : QuantLayout{ov::element::u8, 1, ov::element::f16, 32, asymmetric};
    case GGUF_TYPE_MXFP4:
        return QuantLayout{ov::element::f4e2m1, 1, ov::element::f8e8m0, 32, symmetric};
    default:
        return std::nullopt;
    }
}

bool gguf_is_q2_0_family(GgufTensorType type) {
    return type == GGUF_TYPE_Q2_0 || type == GGUF_TYPE_PQ2_0 || type == GGUF_TYPE_PTQ1_0;
}

WeightTensors allocate_gguf_weight(const GgufWeightView& source,
                                   const ov::Shape& shape,
                                   const WeightTensorAllocator& allocator) {
    WeightTensors result;
    const auto allocate = [&](const ov::element::Type& type, const ov::Shape& tensor_shape) {
        if (!allocator)
            return ov::Tensor(type, tensor_shape);
        auto tensor = allocator(type, tensor_shape);
        OPENVINO_ASSERT(tensor && tensor.get_element_type() == type && tensor.get_shape() == tensor_shape,
                        "GGUF weight allocator returned an incompatible tensor");
        return tensor;
    };
    const auto layout = quant_layout(source.qtype, source.source_name, source.fractional_zero_point);
    if (!layout) {
        result.weight = allocate(source.data.get_element_type(), shape);
        return result;
    }
    OPENVINO_ASSERT(!shape.empty() && shape.back() % layout->group_size == 0 && shape.back() % layout->weight_div == 0,
                    "Invalid GGUF weight shape ",
                    shape);
    auto weight_shape = shape;
    weight_shape.back() /= layout->weight_div;
    auto scale_shape = shape;
    scale_shape.back() /= layout->group_size;
    result.weight = allocate(layout->weight_type, weight_shape);
    result.scales = allocate(layout->scale_type, scale_shape);
    if (layout->asymmetric)
        result.zero_point =
            allocate(gguf_zero_point_type(source.source_name, source.qtype, source.fractional_zero_point), scale_shape);
    return result;
}

void unpack_gguf_weight_into(const GgufWeightView& source, WeightTensors& destination) {
    const auto layout = quant_layout(source.qtype, source.source_name, source.fractional_zero_point);
    if (!layout) {
        OPENVINO_ASSERT(source.data.get_element_type() == destination.weight.get_element_type() &&
                        source.data.get_byte_size() == destination.weight.get_byte_size());
        std::memcpy(destination.weight.data(), source.data.data(), source.data.get_byte_size());
        return;
    }
    GgufTensor tensor;
    tensor.type = source.qtype;
    OPENVINO_ASSERT(source.shape.size() <= 4, "Unsupported GGUF weight rank");
    OPENVINO_ASSERT(source.data.get_byte_size() == gguf_packed_byte_size(source.qtype, source.shape),
                    "Invalid GGUF weight payload size: ",
                    source.source_name);
    tensor.ndim = static_cast<uint32_t>(source.shape.size());
    tensor.num_weights = ov::shape_size(source.shape);
    for (size_t i = 0; i < source.shape.size(); ++i)
        tensor.dim[i] = source.shape[source.shape.size() - 1 - i];
    tensor.name = source.source_name.data();
    tensor.namelen = source.source_name.size();
    tensor.weights_data = source.data.data<const uint8_t>();
    tensor.bsize = source.data.get_byte_size();
    if (source.qtype == GGUF_TYPE_Q5_K && !layout->asymmetric)
        gguf_fill_q5_k_i8(tensor, destination.weight, destination.scales);
    else if (source.qtype == GGUF_TYPE_MXFP4)
        gguf_fill_mxfp4(tensor, destination.weight, destination.scales);
    else if (gguf_is_q2_0_family(source.qtype))
        gguf_fill_q2_0(tensor, destination.weight, destination.scales, destination.zero_point);
    else if (layout->asymmetric)
        gguf_fill_asym(tensor, destination.weight, destination.scales, destination.zero_point);
    else
        gguf_fill_sym(tensor, destination.weight, destination.scales);
}

namespace {

enum class FillKind { NONE, MXFP4, SYMMETRIC, ASYMMETRIC, Q2_0 };

struct WeightFormat {
    FillKind fill;
    size_t group_size;
    // Element type gguf_fill_* writes the weight blob as; dynamic for the non-quantized formats.
    ov::element::Type weight_element_type;

    // A non-quantized weight: a plain Constant, no scales or zero-point.
    bool is_plain() const {
        return weight_element_type == ov::element::dynamic;
    }
    bool has_scales() const {
        return !is_plain();
    }
    bool has_zero_point() const {
        return fill == FillKind::ASYMMETRIC || fill == FillKind::Q2_0;
    }
    // u32-packed weights hold 8 sub-byte elements per word rather than one element per byte.
    bool packed_u32() const {
        return weight_element_type == ov::element::u32;
    }
    // Element type of the weight Constant in the decompression subgraph: the storage type,
    // except that a u32-packed blob is read back as the u4 elements it actually holds.
    ov::element::Type node_element_type() const {
        return packed_u32() ? ov::element::u4 : weight_element_type;
    }
};

WeightFormat get_weight_format(GgufTensorType qtype) {
    switch (qtype) {
    case GGUF_TYPE_MXFP4:
        return {FillKind::MXFP4, 32, ov::element::f4e2m1};
    case GGUF_TYPE_Q1_0:
        return {FillKind::SYMMETRIC, 128, ov::element::u1};
    case GGUF_TYPE_Q4_0:
        return {FillKind::SYMMETRIC, 32, ov::element::i4};
    case GGUF_TYPE_Q3_K:
        return {FillKind::SYMMETRIC, 16, ov::element::u3};
    case GGUF_TYPE_Q5_0:
    case GGUF_TYPE_Q8_0:
    case GGUF_TYPE_Q8_1:
        return {FillKind::SYMMETRIC, 32, ov::element::i8};
    case GGUF_TYPE_Q6_K:
        return {FillKind::SYMMETRIC, 16, ov::element::i8};
    case GGUF_TYPE_Q8_K:
        return {FillKind::NONE, 256, ov::element::i8};
    case GGUF_TYPE_Q2_K:
        return {FillKind::ASYMMETRIC, 16, ov::element::u2};
    case GGUF_TYPE_Q2_0:
        return {FillKind::Q2_0, 64, ov::element::u2};
    case GGUF_TYPE_PQ2_0:
    case GGUF_TYPE_PTQ1_0:
        return {FillKind::Q2_0, 128, ov::element::u2};
    case GGUF_TYPE_Q4_1:
    case GGUF_TYPE_Q4_K:
        return {FillKind::ASYMMETRIC, 32, ov::element::u32};
    case GGUF_TYPE_Q5_1:
        return {FillKind::ASYMMETRIC, 32, ov::element::i8};
    case GGUF_TYPE_Q5_K:
        return {FillKind::ASYMMETRIC, 32, ov::element::u8};
    case GGUF_TYPE_F16:
    case GGUF_TYPE_F32:
    case GGUF_TYPE_BF16:
    default:
        return {FillKind::NONE, 0, ov::element::dynamic};
    }
}

WeightFormat get_weight_format(GgufTensorType qtype,
                               const ov::Tensor& weight,
                               const ov::Tensor& zero_point,
                               const std::string& name) {
    const auto format = get_weight_format(qtype);
    if (qtype == GGUF_TYPE_Q3_K && weight.get_element_type() == ov::element::i4) {
        return WeightFormat{FillKind::SYMMETRIC, 16, ov::element::i4};
    }
    if (qtype != GGUF_TYPE_Q5_K) {
        return format;
    }
    const auto et = weight.get_element_type();
    OPENVINO_ASSERT((et == ov::element::u8 && zero_point) || (et == ov::element::i8 && !zero_point),
                    "[GGUF] unsupported Q5_K storage layout: ",
                    name);
    return et == ov::element::i8 ? WeightFormat{FillKind::SYMMETRIC, 32, ov::element::i8} : format;
}

// Keep all leading dims separate rather than flattening: the trailing Reshape must be
// (orig_rank+1)D -> orig_rank for the CompressedWeightsBlock matcher to fire.
ov::Shape grouped_weight_shape(const ov::Shape& orig, size_t num_groups, size_t group_size) {
    ov::Shape s(orig.begin(), orig.end() - 1);
    s.push_back(num_groups);
    s.push_back(group_size);
    return s;
}
ov::Shape per_group_shape(const ov::Shape& orig, size_t num_groups) {
    ov::Shape s(orig.begin(), orig.end() - 1);
    s.push_back(num_groups);
    s.push_back(1);
    return s;
}

// Build a Constant with an explicit shape wrapping `weight`'s bytes (no copy: the Tensor is held
// alive by the Constant's shared buffer).
std::shared_ptr<ov::op::v0::Constant> make_shared_constant(ov::element::Type et,
                                                           const ov::Shape& shape,
                                                           const ov::Tensor& weight) {
    // Shared-buffer ctor: the Constant wraps the bytes without copying and keeps the Tensor alive.
    return std::make_shared<ov::op::v0::Constant>(et,
                                                  shape,
                                                  static_cast<const void*>(weight.data()),
                                                  std::make_shared<ov::Tensor>(weight));
}

// Build the decompression subgraph for one grouped compressed weight: an `et` weight Constant
// viewed as [.., num_groups, group_size], a per-group scale, and an optional per-group
// zero-point, reshaped back to the weight's logical shape. Covers every quantized format
// except MXFP4 (which keeps its own f16 arithmetic, see make_mxfp4).
//
// `explicit_f32` builds Convert -> [Subtract] -> Multiply -> Reshape in f32 instead of the
// low_precision_dequantize decomposition.
std::shared_ptr<ov::Node> make_compressed(const WeightTensors& tensors, ov::element::Type et, bool explicit_f32) {
    ov::Shape orig_shape = tensors.weight.get_shape();
    if (tensors.weight.get_element_type() == ov::element::u32) {
        orig_shape.back() *= sizeof(uint32_t) / sizeof(uint8_t) * 2;  // u32 packs 8 u4
    }
    const size_t num_groups = tensors.scales.get_shape().back();
    const auto scale_shape = per_group_shape(orig_shape, num_groups);

    auto weights_node =
        make_shared_constant(et,
                             grouped_weight_shape(orig_shape, num_groups, orig_shape.back() / num_groups),
                             tensors.weight);
    // Tensor copies share their shape metadata. View each buffer through a Constant
    // without reshaping the caller's tensors: tied K/V projections reuse them.
    auto scales_node = make_shared_constant(tensors.scales.get_element_type(), scale_shape, tensors.scales);
    auto zp_node = et == ov::element::u3 ? ov::op::v0::Constant::create(ov::element::u8, {}, {4})
                   : tensors.zero_point
                       ? make_shared_constant(tensors.zero_point.get_element_type(), scale_shape, tensors.zero_point)
                       : nullptr;
    if (et == ov::element::u2 && tensors.zero_point) {
        const auto all_one = [&](const auto* values) {
            return std::all_of(values, values + tensors.zero_point.get_size(), [](auto value) {
                return static_cast<float>(value) == 1.f;
            });
        };
        const auto type = tensors.zero_point.get_element_type();
        const bool uniform = type == ov::element::u8    ? all_one(tensors.zero_point.data<const uint8_t>())
                             : type == ov::element::f16 ? all_one(tensors.zero_point.data<const ov::float16>())
                                                        : false;
        const auto* codes = static_cast<const uint8_t*>(tensors.weight.data());
        if (uniform && std::none_of(codes, codes + tensors.weight.get_byte_size(), [](uint8_t value) {
                return (value & (value >> 1) & 0x55) != 0;
            })) {
            zp_node = ov::op::v0::Constant::create(type, {}, {1});
        }
    }
    auto final_shape_node =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{orig_shape.size()}, orig_shape);

    if (et == ov::element::u1) {
        const auto precision = tensors.scales.get_element_type();
        auto bits = std::make_shared<ov::op::v0::Convert>(weights_node, precision);
        auto doubled = std::make_shared<ov::op::v1::Multiply>(bits, ov::op::v0::Constant::create(precision, {}, {2}));
        auto signs = std::make_shared<ov::op::v1::Subtract>(doubled, ov::op::v0::Constant::create(precision, {}, {1}));
        auto scaled = std::make_shared<ov::op::v1::Multiply>(signs, scales_node);
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(scaled, final_shape_node, false);
        return std::make_shared<ov::op::v0::Convert>(reshaped, ov::element::f32);
    }

    if (explicit_f32) {
        ov::Output<ov::Node> values = std::make_shared<ov::op::v0::Convert>(weights_node, ov::element::f32);
        if (zp_node) {
            values = std::make_shared<ov::op::v1::Subtract>(
                values,
                std::make_shared<ov::op::v0::Convert>(zp_node, ov::element::f32));
        }
        auto scales_f32 = std::make_shared<ov::op::v0::Convert>(scales_node, ov::element::f32);
        auto dequant = std::make_shared<ov::op::v1::Multiply>(values, scales_f32);
        return std::make_shared<ov::op::v1::Reshape>(dequant, final_shape_node, false);
    }

    auto result = ov::decomposition::low_precision_dequantize(weights_node->output(0),
                                                              scales_node->output(0),
                                                              zp_node ? zp_node->output(0) : ov::Output<ov::Node>{},
                                                              final_shape_node->output(0));
    if (zp_node && zp_node->get_shape().empty()) {
        auto multiply = result.get_node_shared_ptr();
        if (auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(multiply)) {
            multiply = reshape->get_input_node_shared_ptr(0);
        }
        multiply->get_input_node_shared_ptr(0)->get_rt_info()["gguf_u2_zero_point_shape"] = scale_shape;
    }
    return std::make_shared<ov::op::v0::Convert>(result, ov::element::f32);
}

// MXFP4 (gpt-oss): native compressed weights = f4e2m1 weight * f8e8m0 per-32 scale, both
// kept compressed so the CPU plugin decompresses on the fly (no host f16 expansion). The
// parser already deinterleaved into natural order; here we just build the subgraph.
std::shared_ptr<ov::Node> make_mxfp4(const WeightTensors& tensors) {
    ov::Tensor weight = tensors.weight;  // f4e2m1 [.., cols]
    ov::Tensor scales = tensors.scales;  // f8e8m0 [.., groups]

    ov::Shape orig_shape = weight.get_shape();
    size_t rows = 1;
    for (size_t i = 0; i + 1 < orig_shape.size(); ++i) {
        rows *= orig_shape[i];
    }
    const size_t num_groups = scales.get_shape().back();
    const size_t group_size = orig_shape.back() / num_groups;

    auto w_node = std::make_shared<ov::op::v0::Constant>(weight);
    auto w_grp = std::make_shared<ov::op::v1::Reshape>(
        w_node,
        ov::op::v0::Constant::create(ov::element::i64,
                                     {3},
                                     std::vector<int64_t>{(int64_t)rows, (int64_t)num_groups, (int64_t)group_size}),
        false);
    auto w_f16 = std::make_shared<ov::op::v0::Convert>(w_grp, ov::element::f16);

    auto s_node = make_shared_constant(scales.get_element_type(), {rows, num_groups, 1}, scales);
    auto s_f16 = std::make_shared<ov::op::v0::Convert>(s_node, ov::element::f16);

    auto scaled = std::make_shared<ov::op::v1::Multiply>(w_f16, s_f16, ov::op::AutoBroadcastType::NUMPY);
    auto final_shape =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{orig_shape.size()}, orig_shape);
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(scaled, final_shape, false);
    return std::make_shared<ov::op::v0::Convert>(reshaped, ov::element::f32);
}

// Build the Q8_0_C compressed-weights OV subgraph from pre-filled i8 weights [rows,cols] +
// f16 scales [rows,1] -- channel-wise requantization matching the llama.cpp ggml-openvino
// backend's CPU/GPU weight pipeline (ggml_openvino_get_requant_type -> Q8_0_C for
// embed/output/Q6_K/Q5_K). Shared by the extracted-tensor requant and the fused faithful one.
static std::shared_ptr<ov::Node> build_q8_0_c_node(ov::Tensor weights, ov::Tensor scales, size_t rows, size_t cols) {
    // Build the channel-wise compressed-weights subgraph exactly as the llama.cpp
    // ggml-openvino backend does for Q8_0_C: a 2D i8 Constant (rows x cols) + 2D f16 scale
    // (rows x 1), Convert(i8)->Multiply(scale), with NO Reshape and NO low_precision_dequantize.
    // The 2D form (group == cols, a single group per row) is what the CPU/GPU plugin fuses
    // into an int8 MatMul; routing it through the grouped low_precision_dequantize path
    // (3D weight + Reshape) defeats that fusion and roughly halves prefill throughput.
    auto weights_node = make_shared_constant(ov::element::i8, ov::Shape{rows, cols}, weights);
    auto weights_f16 = std::make_shared<ov::op::v0::Convert>(weights_node, ov::element::f16);
    auto scales_node = std::make_shared<ov::op::v0::Constant>(scales);  // {rows, 1}
    auto scaled = std::make_shared<ov::op::v1::Multiply>(weights_f16, scales_node, ov::op::AutoBroadcastType::NUMPY);
    return std::make_shared<ov::op::v0::Convert>(scaled, ov::element::f32);
}

// Dequantize ONE row of the gguf_fill_* output (i8, i4, u2, or u32-packed u4 weights +
// per-group f16 scale and optional f16 zero-point) to f32: f32 = (w - zp) * scale, grouped
// along cols. Iterating group-major keeps the scale/zero-point lookup (and the group division)
// out of the per-element loop.
void dequant_extracted_row_to_f32(const WeightTensors& tensors, size_t r, size_t cols, float* out) {
    const ov::Tensor& weight = tensors.weight;
    const size_t num_groups = tensors.scales.get_shape().back();
    const size_t group = cols / num_groups;
    const auto* s = tensors.scales.data<ov::float16>() + r * num_groups;

    const bool has_zp = static_cast<bool>(tensors.zero_point);
    const ov::float16* z = has_zp ? tensors.zero_point.data<ov::float16>() + r * num_groups : nullptr;

    const auto et = weight.get_element_type();
    for (size_t g = 0; g < num_groups; ++g) {
        const float scale = static_cast<float>(s[g]);
        const float zpf = z ? static_cast<float>(z[g]) : 0.0f;
        float* dst = out + g * group;
        if (et == ov::element::i8) {
            const auto* q = weight.data<int8_t>() + r * cols + g * group;
            for (size_t k = 0; k < group; ++k) {
                dst[k] = (static_cast<float>(q[k]) - zpf) * scale;
            }
        } else if (et == ov::element::u8) {
            const auto* q = weight.data<uint8_t>() + r * cols + g * group;
            for (size_t k = 0; k < group; ++k) {
                dst[k] = (static_cast<float>(q[k]) - zpf) * scale;
            }
        } else if (et == ov::element::u2) {
            // Q2_K / Q2_0: u2 weights, 4 per byte LSB-first, raw [0..3] with a zero-point.
            const auto* bytes = static_cast<const uint8_t*>(weight.data()) + r * (cols / 4) + (g * group) / 4;
            for (size_t k = 0; k < group; ++k) {
                const uint8_t v = (bytes[k / 4] >> ((k % 4) * 2)) & 0x3;
                dst[k] = (static_cast<float>(v) - zpf) * scale;
            }
        } else {
            // u32-packed 4-bit, 8 nibbles per u32. With a zero-point (Q4_1/Q4_K) the nibbles are
            // unsigned u4; without one (Q4_0 XOR-encoded) they are signed i4.
            const auto* packed = static_cast<const uint32_t*>(weight.data()) + r * (cols / 8) + (g * group) / 8;
            for (size_t k = 0; k < group; ++k) {
                const int nib = static_cast<int>((packed[k / 8] >> ((k % 8) * 4)) & 0xF);
                const int q = (!has_zp && nib >= 8) ? nib - 16 : nib;
                dst[k] = (static_cast<float>(q) - zpf) * scale;
            }
        }
    }
}

// Reproduce the backend's channel-wise Q8_0_C from already-extracted tensors, for the requant
// sources that have no faithful per-row dequant (e.g. an F16 / Q4_0 / Q8_0 token_embd). Streams
// one row at a time, like requantize_q8_0_channelwise_faithful, so the full f32 weight is never
// materialized -- for a 150k x 4k embedding that temporary would be gigabytes.
std::shared_ptr<ov::Node> requantize_extracted_q8_0_channelwise(const WeightTensors& tensors,
                                                                size_t rows,
                                                                size_t cols) {
    ov::Tensor weights(ov::element::i8, ov::Shape{rows, cols});
    ov::Tensor scales(ov::element::f16, ov::Shape{rows, 1});
    auto* w = weights.data<int8_t>();
    auto* s = scales.data<ov::float16>();
    ov::parallel_for(rows, [&](size_t r) {
        // Reuse scratch across rows; capacity follows the largest row seen and is retained
        // until the worker thread exits, avoiding per-row allocation.
        thread_local std::vector<float> rowf;
        rowf.resize(cols);
        dequant_extracted_row_to_f32(tensors, r, cols, rowf.data());
        quantize_row_q8_0_c(rowf.data(), cols, w + r * cols, s[r]);
    });
    return build_q8_0_c_node(weights, scales, rows, cols);
}

}  // namespace

namespace {

std::shared_ptr<ov::Node> build_packed_u2_rows(const ov::Output<ov::Node>& data,
                                               const ov::Output<ov::Node>& indices,
                                               const std::shared_ptr<ov::Node>& source = nullptr) {
    const auto axis = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
    const auto output_convert = ov::as_type_ptr<ov::op::v0::Convert>(data.get_node_shared_ptr());
    if (!output_convert || data.get_element_type() != ov::element::f32 || !data.get_partial_shape().is_static() ||
        data.get_partial_shape().rank() != 2 || indices.get_partial_shape().rank() != 2)
        return nullptr;
    const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(output_convert->get_input_node_shared_ptr(0));
    if (!reshape)
        return nullptr;
    const auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(reshape->get_input_node_shared_ptr(0));
    if (!multiply || multiply->get_element_type() != ov::element::f16)
        return nullptr;
    const auto scales = ov::as_type_ptr<ov::op::v0::Constant>(multiply->get_input_node_shared_ptr(1));
    const auto subtract = ov::as_type_ptr<ov::op::v1::Subtract>(multiply->get_input_node_shared_ptr(0));
    if (!scales || scales->get_element_type() != ov::element::f16 || !subtract)
        return nullptr;
    const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(subtract->get_input_node_shared_ptr(0));
    const auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(subtract->get_input_node_shared_ptr(1));
    if (!convert || convert->get_element_type() != ov::element::f16)
        return nullptr;
    const auto weights = ov::as_type_ptr<ov::op::v0::Constant>(convert->get_input_node_shared_ptr(0));
    const auto zp = ov::as_type_ptr<ov::op::v0::Constant>(zp_convert ? zp_convert->get_input_node_shared_ptr(0)
                                                                     : subtract->get_input_node_shared_ptr(1));
    if (!weights || weights->get_element_type() != ov::element::u2 || weights->get_shape().size() != 3 ||
        weights->get_shape().back() % 4 != 0 || !zp ||
        (zp->get_element_type() != ov::element::u8 && zp->get_element_type() != ov::element::f16) ||
        !zp->get_shape().empty() || zp->cast_vector<float>()[0] != 1.f)
        return nullptr;

    const auto shape = data.get_shape();
    const auto rows = shape[0];
    const auto cols = shape[1];
    if (weights->get_shape()[0] != rows || weights->get_shape()[1] * weights->get_shape()[2] != cols ||
        scales->get_shape() != ov::Shape{rows, weights->get_shape()[1], 1})
        return nullptr;
    const auto& compressed_shape = weights->get_shape();
    // Gather packed bytes before unpacking, sharing the original two-bit buffer.
    auto dictionary =
        std::make_shared<ov::op::v0::Constant>(ov::element::u8,
                                               ov::Shape{rows, compressed_shape[1], compressed_shape[2] / 4},
                                               weights->get_data_ptr(),
                                               weights);
    dictionary->set_friendly_name(weights->get_friendly_name() + "_gather_packed_u2");
    DecodedGGUFConstant::inherit(*weights, *dictionary);
    auto selected = std::make_shared<ov::op::v8::Gather>(dictionary, indices, axis);
    auto packed_values = std::make_shared<ov::op::v0::Convert>(selected, ov::element::i32);
    auto expanded = std::make_shared<ov::op::v1::Reshape>(
        packed_values,
        ov::op::v0::Constant::create(ov::element::i64,
                                     {5},
                                     std::vector<int64_t>{0,
                                                          0,
                                                          static_cast<int64_t>(compressed_shape[1]),
                                                          static_cast<int64_t>(compressed_shape[2] / 4),
                                                          1}),
        true);
    auto shifted = std::make_shared<ov::op::v15::BitwiseRightShift>(
        expanded,
        ov::op::v0::Constant::create(ov::element::i32, {4}, {0, 2, 4, 6}));
    auto codes =
        std::make_shared<ov::op::v13::BitwiseAnd>(shifted, ov::op::v0::Constant::create(ov::element::i32, {}, {3}));
    auto grouped = std::make_shared<ov::op::v1::Reshape>(
        codes,
        ov::op::v0::Constant::create(ov::element::i64,
                                     {4},
                                     std::vector<int64_t>{0,
                                                          0,
                                                          static_cast<int64_t>(weights->get_shape()[1]),
                                                          static_cast<int64_t>(weights->get_shape()[2])}),
        true);
    auto values = std::make_shared<ov::op::v0::Convert>(grouped, ov::element::f16);
    auto signs = std::make_shared<ov::op::v1::Subtract>(values, subtract->input_value(1));
    auto selected_scales = std::make_shared<ov::op::v8::Gather>(scales, indices, axis);
    auto dequantized = std::make_shared<ov::op::v1::Multiply>(signs, selected_scales);
    auto restored = std::make_shared<ov::op::v1::Reshape>(
        dequantized,
        ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 0, static_cast<int64_t>(cols)}),
        true);
    auto output = std::make_shared<ov::op::v0::Convert>(restored, ov::element::f32);
    if (source) {
        source->get_rt_info().emplace(FusedNames::get_type_info_static(), FusedNames{source->get_friendly_name()});
        NodeVector created;
        traverse_nodes({output},
                       [&](const std::shared_ptr<Node>& node) {
                           created.push_back(node);
                       },
                       {indices.get_node_shared_ptr(), scales, subtract->get_input_node_shared_ptr(1)});
        copy_runtime_info(source, created);
    }
    return output;
}

}  // namespace

std::shared_ptr<ov::Node> gather_packed_u2_rows(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& indices) {
    return build_packed_u2_rows(data, indices);
}

void gather_packed_rows(const std::shared_ptr<Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        const auto gather = as_type_ptr<op::v8::Gather>(node);
        if (!gather || gather->get_batch_dims() != 0)
            continue;
        const auto axis = as_type_ptr<op::v0::Constant>(gather->get_input_node_shared_ptr(2));
        if (!axis || !axis->get_element_type().is_integral_number() ||
            axis->cast_vector<int64_t>() != std::vector<int64_t>{0})
            continue;
        if (const auto packed = build_packed_u2_rows(gather->input_value(0), gather->input_value(1), gather))
            ov::replace_node_update_name(gather, packed);
    }
}

ov::Output<ov::Node> gather_weight_rows(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& indices) {
    if (const auto packed = gather_packed_u2_rows(data, indices))
        return packed;
    return std::make_shared<ov::op::v8::Gather>(data, indices, ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
}

namespace {

// GPU GatherMatmul runs non-4-bit expert weights through oneDNN grouped matmul, which needs
// scale groups that are multiples of 32 and integer zero points. Q6_K (group 16) and Q5_1
// (fractional f16 zero point) experts are re-quantized to Q8_0 (i8, group 32).
bool needs_expert_q8_0_requant(const WeightTensors& t, GgufTensorType qtype, const std::string& name) {
    if (name.find("_exps") == std::string::npos || !t.weight || !t.scales)
        return false;
    const auto et = t.weight.get_element_type();
    if (et != ov::element::i8 && et != ov::element::u8)
        return false;
    const bool fractional_zp = t.zero_point && t.zero_point.get_element_type() == ov::element::f16;
    return qtype == GGUF_TYPE_Q6_K || (qtype == GGUF_TYPE_Q5_1 && fractional_zp);
}

WeightTensors requantize_extracted_q8_0_groups(const WeightTensors& t) {
    notify_lossy_weight_approximation(LossyWeightApproximation::EXPERT_Q8_0_REQUANT);
    const auto& shape = t.weight.get_shape();
    const size_t cols = shape.back();
    const size_t rows = ov::shape_size(shape) / cols;
    OPENVINO_ASSERT(cols % 32 == 0, "[GGUF] Q8_0 expert requant needs cols divisible by 32");
    auto scale_shape = shape;
    scale_shape.back() = cols / 32;
    WeightTensors out;
    out.weight = ov::Tensor(ov::element::i8, shape);
    out.scales = ov::Tensor(ov::element::f16, scale_shape);
    auto* w = out.weight.data<int8_t>();
    auto* s = out.scales.data<ov::float16>();
    ov::parallel_for(rows, [&](size_t r) {
        thread_local std::vector<float> rowf;
        rowf.resize(cols);
        dequant_extracted_row_to_f32(t, r, cols, rowf.data());
        for (size_t g = 0; g < cols / 32; ++g) {
            const float* x = rowf.data() + g * 32;
            float amax = 0.0f;
            for (size_t k = 0; k < 32; ++k)
                amax = std::max(amax, std::abs(x[k]));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            s[r * (cols / 32) + g] = ov::float16(d);
            for (size_t k = 0; k < 32; ++k)
                w[r * cols + g * 32 + k] = static_cast<int8_t>(std::lround(x[k] * id));
        }
    });
    return out;
}

}  // namespace

std::shared_ptr<ov::Node> make_weight_node(const WeightTensors& tensors,
                                           GgufTensorType qtype,
                                           const std::string& name) {
    OPENVINO_ASSERT(tensors.weight, "[GGUF] missing weight tensor: ", name);
    if (needs_expert_q8_0_requant(tensors, qtype, name)) {
        // Keep the source's explicit f32 arithmetic: an f16 multiply can overflow finite weights.
        auto node = make_compressed(requantize_extracted_q8_0_groups(tensors), ov::element::i8, true);
        node->set_friendly_name(name);
        return node;
    }
    const auto format = get_weight_format(qtype, tensors.weight, tensors.zero_point, name);
    OPENVINO_ASSERT(!format.has_scales() || tensors.scales, "[GGUF] missing scales tensor: ", name);
    OPENVINO_ASSERT(!format.has_zero_point() || tensors.zero_point, "[GGUF] missing zero-point tensor: ", name);

    std::shared_ptr<ov::Node> node;
    if (format.is_plain()) {
        // Non-quantized weight: a plain Constant (converted to f32 for the translators).
        const ov::Tensor& w = tensors.weight;
        auto cnst = std::make_shared<ov::op::v0::Constant>(w);
        node = (w.get_element_type() == ov::element::f32)
                   ? std::static_pointer_cast<ov::Node>(cnst)
                   : std::make_shared<ov::op::v0::Convert>(cnst, ov::element::f32);
    } else if (qtype == GGUF_TYPE_Q5_K && format.fill == FillKind::SYMMETRIC) {
        const auto& shape = tensors.weight.get_shape();
        const auto& scale_shape = tensors.scales.get_shape();
        OPENVINO_ASSERT(!shape.empty() && scale_shape.size() == shape.size() && shape.back() != 0 &&
                            shape.back() % 32 == 0 && scale_shape.back() == shape.back() / 32 &&
                            std::equal(shape.begin(), shape.end() - 1, scale_shape.begin()),
                        "[GGUF] invalid Q5_K symmetric scale shape: ",
                        name);
        OPENVINO_ASSERT(tensors.scales.get_element_type() == ov::element::f16,
                        "[GGUF] Q5_K symmetric scales must be f16: ",
                        name);
        node = make_compressed(tensors, format.node_element_type(), false);
    } else if (format.fill == FillKind::MXFP4) {
        node = make_mxfp4(tensors);
    } else {
        const auto node_et = format.node_element_type();
        // Explicit f32 arithmetic instead of the low-precision decomposition when:
        //  - Q3_K/Q6_K/Q8_1, to preserve the reference dequantization accuracy; or
        //  - a 4-/8-bit weight carries a FRACTIONAL f16 zero-point, which cannot fold into a
        //    compressed FullyConnected anyway, so the exact f32 form costs nothing.
        // The 2-bit formats (Q2_K/Q2_0) always stay on the decomposition.
        const bool fractional_zp = tensors.zero_point && tensors.zero_point.get_element_type() == ov::element::f16;
        const bool explicit_f32 = node_et == ov::element::u3 || qtype == GGUF_TYPE_Q6_K || qtype == GGUF_TYPE_Q8_1 ||
                                  (fractional_zp && node_et.bitwidth() >= 4);
        node = make_compressed(tensors, node_et, explicit_f32);
    }
    node->set_friendly_name(name);
    return node;
}

GgufTensorType gguf_type_from_name(const std::string& quant_type) {
    static const std::unordered_map<std::string, GgufTensorType> names = {
        {"F32", GGUF_TYPE_F32},   {"F16", GGUF_TYPE_F16},   {"BF16", GGUF_TYPE_BF16},   {"Q4_0", GGUF_TYPE_Q4_0},
        {"Q4_1", GGUF_TYPE_Q4_1}, {"Q5_0", GGUF_TYPE_Q5_0}, {"Q5_1", GGUF_TYPE_Q5_1},   {"Q8_0", GGUF_TYPE_Q8_0},
        {"Q8_1", GGUF_TYPE_Q8_1}, {"Q2_K", GGUF_TYPE_Q2_K}, {"Q3_K", GGUF_TYPE_Q3_K},   {"Q4_K", GGUF_TYPE_Q4_K},
        {"Q5_K", GGUF_TYPE_Q5_K}, {"Q6_K", GGUF_TYPE_Q6_K}, {"Q8_K", GGUF_TYPE_Q8_K},   {"MXFP4", GGUF_TYPE_MXFP4},
        {"Q1_0", GGUF_TYPE_Q1_0}, {"Q2_0", GGUF_TYPE_Q2_0}, {"PQ2_0", GGUF_TYPE_PQ2_0}, {"PTQ1_0", GGUF_TYPE_PTQ1_0}};
    // Accept ggml's lowercase type names ("q4_0", "q6_K", "f16", ...) as well as the
    // canonical uppercase form.
    auto it = names.find(ov::util::to_upper(quant_type));
    OPENVINO_ASSERT(it != names.end(), "[GGUF] unsupported weight quant type: ", quant_type);
    return it->second;
}

std::shared_ptr<ov::Node> make_weight_node(const ov::Tensor& data,
                                           const std::string& quant_type,
                                           const ov::Shape& logical_shape,
                                           const std::string& name) {
    return make_weight_node(data, gguf_type_from_name(quant_type), logical_shape, name);
}

std::shared_ptr<ov::Node> make_weight_node(const ov::Tensor& data,
                                           GgufTensorType qtype,
                                           const ov::Shape& logical_shape,
                                           const std::string& name) {
    OPENVINO_ASSERT(logical_shape.size() == 2,
                    "[GGUF] weight logical shape must be 2D [rows, cols], got rank ",
                    logical_shape.size());
    const size_t rows = logical_shape[0];
    const size_t cols = logical_shape[1];

    if (qtype == GGUF_TYPE_Q8_1) {
        OPENVINO_ASSERT(cols != 0 && cols % 32 == 0, "[GGUF] Q8_1 columns must be a nonzero multiple of 32");
        OPENVINO_ASSERT(rows <= std::numeric_limits<size_t>::max() / cols, "[GGUF] Q8_1 weight count overflow");
        const size_t blocks = rows * (cols / 32);
        OPENVINO_ASSERT(blocks <= std::numeric_limits<size_t>::max() / 36, "[GGUF] Q8_1 payload size overflow");
        OPENVINO_ASSERT(data.get_byte_size() == blocks * 36, "[GGUF] invalid Q8_1 payload size");
    }

    if (qtype == GGUF_TYPE_Q4_1 || qtype == GGUF_TYPE_Q5_1) {
        ov::Tensor decoded(ov::element::f32, logical_shape);
        auto* out = decoded.data<float>();
        const auto* src = static_cast<const uint8_t*>(data.data());
        const size_t block_bytes = qtype == GGUF_TYPE_Q4_1 ? 20 : 24;
        const size_t blocks = rows * cols / 32;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* block = src + b * block_bytes;
            uint16_t d_bits, m_bits;
            std::memcpy(&d_bits, block, sizeof(d_bits));
            std::memcpy(&m_bits, block + 2, sizeof(m_bits));
            const float d = static_cast<float>(ov::float16::from_bits(d_bits));
            const float m = static_cast<float>(ov::float16::from_bits(m_bits));
            uint32_t qh = 0;
            const uint8_t* qs = block + 4;
            if (qtype == GGUF_TYPE_Q5_1) {
                std::memcpy(&qh, block + 4, sizeof(qh));
                qs = block + 8;
            }
            for (size_t j = 0; j < 32; ++j) {
                const uint8_t lo = j < 16 ? (qs[j] & 0x0f) : (qs[j - 16] >> 4);
                const uint8_t q = lo | (qtype == GGUF_TYPE_Q5_1 ? ((qh >> j) & 1) << 4 : 0);
                out[b * 32 + j] = d * static_cast<float>(q) + m;
            }
        }
        return std::make_shared<ov::op::v0::Constant>(decoded);
    }

    // Non-quantized weights: wrap the bytes directly as a Constant of the matching type.
    if (qtype == GGUF_TYPE_F32 || qtype == GGUF_TYPE_F16 || qtype == GGUF_TYPE_BF16) {
        ov::element::Type et = qtype == GGUF_TYPE_F32   ? ov::element::f32
                               : qtype == GGUF_TYPE_F16 ? ov::element::f16
                                                        : ov::element::bf16;
        ov::Tensor typed(et, logical_shape, data.data());
        typed = ov::Tensor(typed, std::make_shared<ov::Tensor>(data));
        return make_weight_node({typed, {}, {}}, qtype, name);
    }

    // Quantized weights: run the matching fill function to extract weights/scales/zp into
    // OpenVINO-native tensors, then build the decompression subgraph via make_weight_node.
    GgufTensor tensor{};
    tensor.type = static_cast<uint32_t>(qtype);
    tensor.ndim = 2;
    tensor.dim[0] = cols;  // GGUF stores dims fastest-first
    tensor.dim[1] = rows;
    tensor.num_weights = rows * cols;
    tensor.bsize = data.get_byte_size();
    tensor.weights_data = static_cast<const uint8_t*>(data.data());

    const auto sub_blocks_per_row = [&](size_t block) {
        return cols / block;
    };

    WeightTensors tensors;

    // Asymmetric zero-points. The CPU plugin only folds the dequant into the MatMul when the
    // zp is an INTEGER (u8) low-precision constant; a fractional f16 zp leaves a standalone
    // dequant MatMul (~2x slower prefill). Q4_K is decoded to f32 one 32-element group at a time
    // and requantized to an integer-zp u4 grid. Q2_0's zp is exactly 1, so it also uses u8.
    // The legacy Q4_1/Q5_1/Q2_K types keep a faithful f16 zp:
    // they are not perf-critical here, and their zp = -min/scale can fall outside u8 range. The
    // requant path (token_embd/output) also keeps f16 -- its dequant feeds channel-wise Q8_0_C.
    const bool requant = needs_q8_0_c_requant(name, qtype);
    const ov::element::Type zp_type = requant ? ov::element::f16 : gguf_zero_point_type(name, qtype);
    if (requant) {
        notify_lossy_weight_approximation(LossyWeightApproximation::Q8_0_C_REQUANT);
    }

    // K-quant requant sources: the fused dequant -> Q8_0_C streams from the raw bytes, so skip the
    // full-tensor gguf_fill_* extraction below (it would be discarded) and return before the switch.
    if (requant && (qtype == GGUF_TYPE_Q4_K || qtype == GGUF_TYPE_Q5_K || qtype == GGUF_TYPE_Q6_K)) {
        ov::Tensor rq_weights(ov::element::i8, ov::Shape{rows, cols});
        ov::Tensor rq_scales(ov::element::f16, ov::Shape{rows, 1});
        bool ok = requantize_q8_0_channelwise_faithful(tensor,
                                                       rows,
                                                       cols,
                                                       qtype,
                                                       rq_weights.data<int8_t>(),
                                                       rq_scales.data<ov::float16>());
        OPENVINO_ASSERT(ok, "[GGUF] faithful K-quant requant failed for ", name);
        return build_q8_0_c_node(rq_weights, rq_scales, rows, cols);
    }

    const auto format = qtype == GGUF_TYPE_Q3_K && q3_k_keeps_i4(name)
                            ? WeightFormat{FillKind::SYMMETRIC, 16, ov::element::i4}
                            : get_weight_format(qtype);
    switch (format.fill) {
    case FillKind::MXFP4: {
        // 2D here means a bare MXFP4 tensor from the llama.cpp cgraph path (e.g. test-backend-ops
        // op tests), not a stored MoE expert weight -- those stay rank>2 and are intercepted
        // earlier in translate_weight() to keep them packed for MUL_MAT_ID.
        ov::Tensor weights(format.weight_element_type, ov::Shape{rows, cols});
        ov::Tensor scales(ov::element::f8e8m0, ov::Shape{rows, sub_blocks_per_row(format.group_size)});
        gguf_fill_mxfp4(tensor, weights, scales);
        tensors.weight = weights;
        tensors.scales = scales;
        break;
    }
    case FillKind::SYMMETRIC: {
        ov::Tensor weights(format.weight_element_type, ov::Shape{rows, cols});
        ov::Tensor scales(ov::element::f16, ov::Shape{rows, sub_blocks_per_row(format.group_size)});
        gguf_fill_sym(tensor, weights, scales);
        tensors.weight = weights;
        tensors.scales = scales;
        break;
    }
    case FillKind::ASYMMETRIC: {
        ov::Tensor weights(format.weight_element_type, ov::Shape{rows, format.packed_u32() ? cols / 8 : cols});
        ov::Tensor scales(ov::element::f16, ov::Shape{rows, sub_blocks_per_row(format.group_size)});
        ov::Tensor zp(zp_type, scales.get_shape());
        gguf_fill_asym(tensor, weights, scales, zp);
        tensors.weight = weights;
        tensors.scales = scales;
        tensors.zero_point = zp;
        break;
    }
    case FillKind::Q2_0: {
        // Ternary: u2 weights + f16 scales + a zero-point that is the constant 1 (group 64).
        ov::Tensor weights(format.weight_element_type, ov::Shape{rows, cols});
        ov::Tensor scales(ov::element::f16, ov::Shape{rows, sub_blocks_per_row(format.group_size)});
        ov::Tensor zp(zp_type, scales.get_shape());
        gguf_fill_q2_0(tensor, weights, scales, zp);
        tensors.weight = weights;
        tensors.scales = scales;
        tensors.zero_point = zp;
        break;
    }
    case FillKind::NONE:
        OPENVINO_THROW("[GGUF] unsupported weight quant type: ", static_cast<int>(qtype));
    }

    // Non-K requant sources (e.g. an F16 / Q4_0 / Q8_0 token_embd or output): the K-quant fast path
    // above already handled Q4_K/Q5_K/Q6_K, so here reproduce the backend's channel-wise Q8_0_C by
    // dequantizing to f32 from the extracted tensors, then re-quantizing.
    if (requant) {
        return requantize_extracted_q8_0_channelwise(tensors, rows, cols);
    }

    return make_weight_node(tensors, qtype, name);
}

ov::Shape mxfp4_packed_shape(const ov::Shape& shape) {
    OPENVINO_ASSERT(shape.size() > 2 && shape.back() % 32 == 0, "Invalid packed MXFP4 expert shape");
    return {1, shape[shape.size() - 3], shape[shape.size() - 2], shape.back() / 32, 17};
}

}  // namespace ov::frontend::gguf

ov::op::internal::GGUFFileWeight::GGUFFileWeight(const Output<Node>& bytes,
                                                 Shape shape,
                                                 uint32_t type,
                                                 std::string source_name,
                                                 std::vector<int64_t> columns,
                                                 bool fractional_zero_point)
    : GGUFFileWeight(OutputVector{bytes},
                     std::move(shape),
                     type,
                     std::move(source_name),
                     std::move(columns),
                     fractional_zero_point) {}

ov::op::internal::GGUFFileWeight::GGUFFileWeight(const OutputVector& fragments,
                                                 Shape shape,
                                                 uint32_t type,
                                                 std::string source_name,
                                                 std::vector<int64_t> columns,
                                                 bool fractional_zero_point)
    : Op(fragments),
      m_shape(std::move(shape)),
      m_type(type),
      m_source_name(std::move(source_name)),
      m_columns(std::move(columns)),
      m_fractional_zero_point(fractional_zero_point) {
    constructor_validate_and_infer_types();
}

bool ov::op::internal::GGUFFileWeight::visit_attributes(AttributeVisitor& visitor) {
    visitor.on_attribute("logical_shape", m_shape);
    visitor.on_attribute("gguf_type", m_type);
    visitor.on_attribute("source_name", m_source_name);
    visitor.on_attribute("columns", m_columns);
    visitor.on_attribute("fractional_zero_point", m_fractional_zero_point);
    return true;
}

void ov::op::internal::GGUFFileWeight::validate_and_infer_types() {
    namespace gguf = ov::frontend::gguf;
    NODE_VALIDATION_CHECK(this, get_input_size() != 0, "Expected a GGUF payload");
    NODE_VALIDATION_CHECK(this, !m_shape.empty() && m_shape.size() <= 4, "Invalid GGUF weight rank");
    NODE_VALIDATION_CHECK(this,
                          std::find(m_shape.begin(), m_shape.end(), 0) == m_shape.end(),
                          "GGUF file weights must be nonempty");
    const auto layout = gguf::quant_layout(m_type, m_source_name, m_fractional_zero_point);
    NODE_VALIDATION_CHECK(this, layout, "Unsupported GGUF weight format");
    const auto size = gguf::gguf_packed_byte_size(static_cast<gguf::GgufTensorType>(m_type), m_shape);
    NODE_VALIDATION_CHECK(this,
                          m_shape.size() == 2 || (get_input_size() == 1 && m_columns.empty()),
                          "GGUF fragments and column selection require a matrix");
    const auto row_bytes = m_shape.size() == 2 ? size / m_shape.front() : size;
    size_t remaining = size;
    for (const auto& fragment : input_values()) {
        const auto bytes = as_type_ptr<v0::Constant>(fragment.get_node_shared_ptr());
        NODE_VALIDATION_CHECK(
            this,
            bytes &&
                ((bytes->get_element_type() == element::u8 && bytes->get_shape().size() == 1) ||
                 (element::is_gguf_block(bytes->get_element_type()) &&
                  bytes->get_element_type() == gguf::gguf_native_element_type(m_type) &&
                  bytes->get_shape().size() == m_shape.size() &&
                  (m_shape.size() == 2 ? bytes->get_shape().back() == m_shape.back() : bytes->get_shape() == m_shape))),
            "Expected a matching GGUF block Constant or one-dimensional u8 payload");
        const auto fragment_size = bytes->get_byte_size();
        NODE_VALIDATION_CHECK(this,
                              fragment_size != 0 && fragment_size <= remaining && fragment_size % row_bytes == 0,
                              "Invalid GGUF row fragment size");
        remaining -= fragment_size;
    }
    NODE_VALIDATION_CHECK(this, remaining == 0, "Invalid GGUF weight payload size");

    auto output_shape = m_shape;
    if (!m_columns.empty()) {
        const auto group_size = layout->group_size;
        NODE_VALIDATION_CHECK(this,
                              m_columns.size() % group_size == 0 &&
                                  m_columns.size() <= std::numeric_limits<size_t>::max() / m_shape.front(),
                              "Expected complete GGUF compatibility groups");
        for (size_t index = 0; index < m_columns.size(); ++index) {
            const auto column = m_columns[index];
            const auto offset = index % group_size;
            NODE_VALIDATION_CHECK(this,
                                  column >= 0 && static_cast<size_t>(column) < m_shape.back() &&
                                      static_cast<size_t>(column) % group_size == offset &&
                                      column - static_cast<int64_t>(offset) == m_columns[index - offset],
                                  "Invalid GGUF column group");
        }
        output_shape.back() = m_columns.size();
    }
    set_output_type(0, element::f32, output_shape);
}

std::shared_ptr<ov::Node> ov::op::internal::GGUFFileWeight::clone_with_new_inputs(const OutputVector& inputs) const {
    check_new_args_count(this, inputs);
    return std::make_shared<GGUFFileWeight>(inputs, m_shape, m_type, m_source_name, m_columns, m_fractional_zero_point);
}

ov::element::Type ov::op::internal::GGUFFileWeight::get_compatibility_weight_type() const {
    const auto layout = frontend::gguf::quant_layout(m_type, m_source_name, m_fractional_zero_point);
    if (!layout)
        return element::dynamic;
    return layout->weight_type == element::u32 ? element::u4 : layout->weight_type;
}

bool ov::op::internal::GGUFFileWeight::has_evaluate() const {
    return true;
}

bool ov::op::internal::GGUFFileWeight::evaluate(TensorVector& outputs, const TensorVector& inputs) const {
    OPENVINO_ASSERT(inputs.size() == get_input_size() && outputs.size() == 1, "Unexpected GGUFFileWeight tensor count");
    OutputVector fragments;
    fragments.reserve(inputs.size());
    for (const auto& input : inputs) {
        fragments.push_back(std::make_shared<v0::Constant>(input));
    }
    const GGUFFileWeight weight(fragments, m_shape, m_type, m_source_name, m_columns, m_fractional_zero_point);
    const auto decoded = ov::util::get_constant_from_source(weight.materialize());
    OPENVINO_ASSERT(decoded, "Cannot evaluate GGUFFileWeight; run ov::pass::ConvertGGUFFileWeights before evaluation");
    decoded->get_tensor_view().copy_to(outputs[0]);
    return true;
}

bool ov::op::internal::GGUFFileWeight::constant_fold(OutputVector&, const OutputVector&) {
    return false;
}

std::shared_ptr<ov::Node> ov::op::internal::GGUFFileWeight::materialize() const {
    namespace gguf = ov::frontend::gguf;
    const auto bytes = as_type_ptr<v0::Constant>(get_input_node_shared_ptr(0));
    const auto byte_view = [](const std::shared_ptr<v0::Constant>& fragment) {
        return Tensor(element::u8, Shape{fragment->get_byte_size()}, fragment->get_data_ptr());
    };
    const auto data = byte_view(bytes);
    const gguf::GgufWeightView source{data,
                                      m_shape,
                                      static_cast<gguf::GgufTensorType>(m_type),
                                      m_source_name,
                                      m_fractional_zero_point};
    const auto& output_shape = get_output_shape(0);
    auto components = gguf::allocate_gguf_weight(source, output_shape);
    if (get_input_size() == 1 && m_columns.empty()) {
        gguf::unpack_gguf_weight_into(source, components);
        ov::weight_sharing::Extension::hint_evict(*bytes);
        return gguf::make_weight_node(components, source.qtype, m_source_name);
    }

    const auto layout = gguf::quant_layout(m_type, m_source_name, m_fractional_zero_point).value();
    const auto row_bytes = gguf::gguf_packed_byte_size(source.qtype, {1, m_shape.back()});
    size_t first_row = 0;
    for (const auto& fragment : input_values()) {
        const auto constant = as_type_ptr<v0::Constant>(fragment.get_node_shared_ptr());
        const auto fragment_bytes = byte_view(constant);
        const auto rows = fragment_bytes.get_byte_size() / row_bytes;
        const Shape fragment_shape{rows, m_shape.back()};
        const gguf::GgufWeightView fragment_source{fragment_bytes,
                                                   fragment_shape,
                                                   source.qtype,
                                                   m_source_name,
                                                   m_fractional_zero_point};
        const auto row_view = [&](Tensor& tensor) -> Tensor {
            if (!tensor)
                return {};
            auto shape = tensor.get_shape();
            const auto stride = tensor.get_byte_size() / shape.front();
            shape.front() = rows;
            return Tensor(tensor.get_element_type(), shape, static_cast<uint8_t*>(tensor.data()) + first_row * stride);
        };
        gguf::WeightTensors target{row_view(components.weight),
                                   row_view(components.scales),
                                   row_view(components.zero_point)};
        if (m_columns.empty()) {
            gguf::unpack_gguf_weight_into(fragment_source, target);
        } else {
            auto decoded = gguf::allocate_gguf_weight(fragment_source, fragment_shape);
            gguf::unpack_gguf_weight_into(fragment_source, decoded);
            const auto copy_groups = [&](const Tensor& input, Tensor& output) {
                if (!input)
                    return;
                const auto group_size = layout.group_size;
                const auto input_stride = input.get_byte_size() / rows;
                const auto output_stride = output.get_byte_size() / rows;
                const auto groups = m_shape.back() / group_size;
                OPENVINO_ASSERT(input_stride % groups == 0, "GGUF groups must be byte-aligned");
                const auto group_bytes = input_stride / groups;
                const auto* src = static_cast<const uint8_t*>(input.data());
                auto* dst = static_cast<uint8_t*>(output.data());
                for (size_t row = 0; row < rows; ++row)
                    for (size_t col = 0; col < m_columns.size(); col += group_size)
                        std::memcpy(
                            dst + row * output_stride + col / group_size * group_bytes,
                            src + row * input_stride + static_cast<size_t>(m_columns[col]) / group_size * group_bytes,
                            group_bytes);
            };
            copy_groups(decoded.weight, target.weight);
            copy_groups(decoded.scales, target.scales);
            copy_groups(decoded.zero_point, target.zero_point);
        }
        ov::weight_sharing::Extension::hint_evict(*constant);
        first_row += rows;
    }
    return gguf::make_weight_node(components, source.qtype, m_source_name);
}

bool ov::pass::ConvertGGUFFileWeights::run_on_model(const std::shared_ptr<Model>& model) {
    RUN_ON_MODEL_SCOPE(ConvertGGUFFileWeights);
    bool changed = false;
    bool lowered_u2 = false;
    for (const auto& node : model->get_ordered_ops()) {
        changed |= op::util::process_subgraph(*this, node);
        if (const auto weight = as_type_ptr<op::internal::GGUFFileWeight>(node)) {
            lowered_u2 |= weight->get_compatibility_weight_type() == element::u2;
            const auto replacement = weight->materialize();
            NodeVector replacement_nodes;
            traverse_nodes(NodeVector{replacement}, [&](const std::shared_ptr<Node>& created) {
                if (m_mark_decoded_constants && is_type<op::v0::Constant>(created)) {
                    using Marker = frontend::gguf::DecodedGGUFConstant;
                    created->get_rt_info()[Marker::get_type_info_static()] = Marker{};
                }
                replacement_nodes.push_back(created);
            });
            auto& rt_info = weight->get_rt_info();
            const auto& fused_names_key = FusedNames::get_type_info_static();
            if (rt_info.count(fused_names_key) == 0) {
                rt_info.emplace(fused_names_key, FusedNames{weight->get_friendly_name()});
            }
            copy_runtime_info(weight, replacement_nodes);
            changed |= replace_node_update_name(weight, replacement);
        }
    }
    if (lowered_u2) {
        frontend::gguf::gather_packed_rows(model);
        frontend::gguf::fold_hadamard_input_signs(model);
        frontend::gguf::normalize_u2_zero_points(model);
    }
    return changed;
}
