// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Weight node construction for the native GGUF path. Quantized weights become a
// low-bitness compressed decompression subgraph (u4 for 4-bit, u8 for 8-bit; OpenVINO
// supports every GGUF bitness used here except 3-bit). Adapted from the genai gguf_utils
// make_int4/int8_weights helpers, working from the parser's compressed tensors
// (.weight u32-packed + .scales f16 + .biases f16).

#include "weights.hpp"
#include "transformations/common_optimizations/convert_gguf_weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/decompositions/low_precision_dequantize.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/bitwise_right_shift.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/util/common_util.hpp"
#include "openvino/util/file_util.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf {

namespace {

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
            // unsigned u4; without one (Q4_0 XOR-encoded, Q3_K centered) they are signed i4.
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

// Decide whether a weight is requantized to Q8_0_C, mirroring llama.cpp's
// ggml_openvino_get_requant_type for the CPU/GPU (non-NPU) path.
bool needs_q8_0_c_requant(const std::string& name, GgufTensorType qtype) {
    return qtype != GGUF_TYPE_Q1_0 && qtype != GGUF_TYPE_Q8_1 &&
           (is_embedding_or_output(name) || qtype == GGUF_TYPE_Q5_K);
}


}  // namespace

ov::Output<ov::Node> gather_weight_rows(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& indices) {
    if (const auto packed = gather_packed_u2_rows(data, indices))
        return packed;
    return std::make_shared<ov::op::v8::Gather>(data, indices, ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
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

bool same_weight_conversion_policy(const std::string& lhs, const std::string& rhs) {
    return is_embedding_or_output(lhs) == is_embedding_or_output(rhs);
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

    const auto format = get_weight_format(qtype);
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

std::shared_ptr<ov::Node> make_weight_node(const GgufWeight& source) {
    if (source.preserve_raw) {
        const auto tensors = unpack_gguf_weight(source);
        const auto type = tensors.weight.get_element_type();
        OPENVINO_ASSERT(type == gguf_raw_element_type(source.qtype) && source.shape.size() == 2 &&
                            source.shape[0] > 0 && source.shape[1] > 0 &&
                            source.shape[1] % type.block_elem_count() == 0,
                        "Unsupported raw GGUF weight contract: ", source.source_name);
        auto constant = std::make_shared<ov::op::v0::Constant>(tensors.weight);
        if (!source.external_source.empty()) {
            auto& info = constant->get_rt_info();
            info["gguf_ext_source"] = ov::util::path_to_string(source.external_source.filename());
            info["gguf_ext_source_path"] = ov::util::path_to_string(source.external_source);
            info["gguf_ext_offset"] = source.external_offset;
            info["gguf_ext_size"] = static_cast<uint64_t>(source.data.get_byte_size());
        }
        return constant;
    }
    if (source.native && quant_layout(source.qtype, source.source_name)) {
        auto bytes = std::make_shared<ov::op::v0::Constant>(source.data);
        auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes, source.shape,
                                                                        source.qtype, source.source_name);
        auto converted = weight->to_compatibility_graph();
        evict_gguf_weight(source);
        return converted;
    }
    if (source.native)
        return make_weight_node(unpack_gguf_weight(source), source.qtype, source.source_name);
    const auto& shape = source.shape;
    if (shape.size() > 2 && source.qtype == GGUF_TYPE_MXFP4) {
        const auto packed_shape = mxfp4_packed_shape(shape);
        OPENVINO_ASSERT(source.data.get_byte_size() == ov::shape_size(packed_shape), "MXFP4 packed byte size mismatch");
        return std::make_shared<ov::op::v0::Constant>(ov::element::u8, packed_shape, source.data.data());
    }
    if (shape.size() > 2) {
        const auto rows = std::accumulate(shape.begin(), shape.end() - 1, size_t{1}, std::multiplies<size_t>());
        auto node = make_weight_node(source.data, source.qtype, {rows, shape.back()}, source.source_name);
        auto target = ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape);
        return std::make_shared<ov::op::v1::Reshape>(node, target, false);
    }
    return make_weight_node(source.data, source.qtype, shape, source.source_name);
}

}  // namespace ov::frontend::gguf
