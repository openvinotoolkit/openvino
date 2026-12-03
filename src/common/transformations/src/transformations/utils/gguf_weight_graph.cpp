#include "transformations/utils/gguf_weight_graph.hpp"
#include "transformations/utils/gguf_postprocessing.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <cstring>

#include "openvino/decompositions/low_precision_dequantize.hpp"
#include "gguf_iq_codebooks.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/matmul.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "transformations/common_optimizations/convert_gguf_weights.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::frontend::gguf {

TypeTraits type_traits(uint32_t type) {
    switch (type) {
    case GGUF_TYPE_F32:
    case GGUF_TYPE_I32: return {1, 4};
    case GGUF_TYPE_F16:
    case GGUF_TYPE_BF16:
    case GGUF_TYPE_I16: return {1, 2};
    case GGUF_TYPE_I64:
    case GGUF_TYPE_F64: return {1, 8};
    case GGUF_TYPE_I8: return {1, 1};
    case GGUF_TYPE_Q4_0: return {32, 18};
    case GGUF_TYPE_Q1_0: return {128, 18};
    case GGUF_TYPE_Q4_1: return {32, 20};
    case GGUF_TYPE_Q5_0: return {32, 22};
    case GGUF_TYPE_Q5_1: return {32, 24};
    case GGUF_TYPE_Q8_0: return {32, 34};
    case GGUF_TYPE_Q8_1: return {32, 36};
    case GGUF_TYPE_Q2_K: return {256, 84};
    case GGUF_TYPE_Q2_0: return {64, 18};
    case GGUF_TYPE_PQ2_0: return {128, 34};
    case GGUF_TYPE_PTQ1_0: return {128, 28};
    case GGUF_TYPE_Q3_K: return {256, 110};
    case GGUF_TYPE_Q4_K: return {256, 144};
    case GGUF_TYPE_Q5_K: return {256, 176};
    case GGUF_TYPE_Q6_K: return {256, 210};
    case GGUF_TYPE_Q8_K: return {256, 292};
    case GGUF_TYPE_IQ2_XS: return {256, 74};
    case GGUF_TYPE_IQ2_S: return {256, 82};
    case GGUF_TYPE_IQ3_XXS: return {256, 98};
    case GGUF_TYPE_IQ3_S: return {256, 110};
    case GGUF_TYPE_MXFP4: return {32, 17};
    default: return {0, 0};
    }
}

bool is_embedding_or_output(const std::string& name) {
    return name.rfind("token_embd.weight", 0) == 0 || name.rfind("output.weight", 0) == 0;
}

static std::shared_ptr<op::v0::Constant> expand_legacy_block(const op::v0::Constant& raw,
                                                            GgufTensorType type,
                                                            bool half_output) {
    const bool q4 = type == GGUF_TYPE_Q4_0 || type == GGUF_TYPE_Q4_1;
    if (!q4 && type != GGUF_TYPE_IQ2_XS && type != GGUF_TYPE_IQ2_S && type != GGUF_TYPE_IQ3_S && type != GGUF_TYPE_IQ3_XXS)
        return {};
    const auto traits = type_traits(type);
    Tensor output(half_output ? element::f16 : element::f32, raw.get_shape());
    const auto* payload = static_cast<const uint8_t*>(raw.get_data_ptr());
    const size_t width = q4 ? 32 : 256;
    const size_t blocks = output.get_size() / width;
    OPENVINO_ASSERT(blocks && raw.get_byte_size() == blocks * traits.bytes_per_block);
    auto* halves = half_output ? output.data<float16>() : nullptr;
    auto* floats = half_output ? nullptr : output.data<float>();
    parallel_for(blocks, [&](size_t index) {
        const auto* block = payload + index * traits.bytes_per_block;
        const float scale = float16::from_bits(block[0] | (block[1] << 8));
        const auto store = [&](size_t lane, float value) {
            if (halves) halves[index * width + lane] = float16(value);
            else floats[index * width + lane] = value;
        };
        if (q4) {
            const bool affine = type == GGUF_TYPE_Q4_1;
            const float minimum = affine ? float(float16::from_bits(block[2] | (block[3] << 8))) : -8.f * scale;
            for (size_t lane = 0; lane < width; ++lane) {
                const auto packed = block[(affine ? 4 : 2) + lane % 16];
                store(lane, scale * ((packed >> (4 * (lane / 16))) & 15) + minimum);
            }
            return;
        }
        for (size_t group = 0; group < 8; ++group) {
            for (size_t octet = 0; octet < 4; ++octet) {
                const size_t pos = 4 * group + octet;
                uint64_t grid;
                uint8_t signs;
                float factor;
                if (type == GGUF_TYPE_IQ2_XS || type == GGUF_TYPE_IQ2_S) {
                    const bool xs = type == GGUF_TYPE_IQ2_XS;
                    const auto sub = block[(xs ? 66 : 74) + group];
                    factor = scale * (0.5f + ((sub >> (octet < 2 ? 0 : 4)) & 15)) * 0.25f;
                    if (xs) {
                        const unsigned packed = block[2 + 2 * pos] | (block[3 + 2 * pos] << 8);
                        grid = codebooks::iq2xs_grid[packed & 511];
                        signs = codebooks::ksigns_iq2xs[packed >> 9];
                    } else {
                        grid = codebooks::iq2s_grid[block[2 + pos] | (((block[66 + group] >> (2 * octet)) & 3) << 8)];
                        signs = block[34 + pos];
                    }
                } else if (type == GGUF_TYPE_IQ3_XXS) {
                    const auto* aux = block + 66 + 4 * group;
                    const uint32_t packed = aux[0] | (aux[1] << 8) | (aux[2] << 16) | (uint32_t(aux[3]) << 24);
                    signs = codebooks::ksigns_iq2xs[(packed >> (7 * octet)) & 127];
                    factor = scale * (0.5f + (packed >> 28)) * 0.5f;
                    grid = codebooks::iq3xxs_grid[block[2 + 2 * pos]] |
                           (uint64_t(codebooks::iq3xxs_grid[block[3 + 2 * pos]]) << 32);
                } else {
                    const auto high = block[66 + group] >> (2 * octet);
                    grid = codebooks::iq3s_grid[block[2 + 2 * pos] | ((high & 1) << 8)] |
                           (uint64_t(codebooks::iq3s_grid[block[3 + 2 * pos] | ((high & 2) << 7)]) << 32);
                    signs = block[74 + pos];
                    factor = scale * (1 + 2 * ((block[106 + group / 2] >> (4 * (group % 2))) & 15));
                }
                for (size_t lane = 0; lane < 8; ++lane)
                    store(pos * 8 + lane, factor * float((grid >> (8 * lane)) & 255) * ((signs >> lane) & 1 ? -1.f : 1.f));
            }
        }
    });
    return std::make_shared<op::v0::Constant>(output);
}

bool native_q5_k_is_symmetric(const std::string& name) {
    return !is_embedding_or_output(name) && name.size() >= 7 && name.compare(name.size() - 7, 7, ".weight") == 0;
}

ov::element::Type gguf_zero_point_type(const std::string& name, GgufTensorType qtype) {
    if (qtype == GGUF_TYPE_Q2_0)
        return ov::element::u8;
    bool requantized = qtype == GGUF_TYPE_Q5_K;
    if (qtype == GGUF_TYPE_Q4_1 || qtype == GGUF_TYPE_Q4_K) {
        static const bool faithful = [] {
            const char* env = std::getenv("OV_GGUF_Q4_K_ZP_F16");
            return env && *env && std::strcmp(env, "0") != 0;
        }();
        requantized = !faithful;
    }
    return requantized && !is_embedding_or_output(name) ? ov::element::u8 : ov::element::f16;
}

static std::optional<QuantLayout> gguf_component_layout(uint32_t type, bool symmetric_q5_k) {
    constexpr bool asymmetric = true;
    constexpr bool symmetric = false;
    switch (type) {
    case GGUF_TYPE_Q4_0:
        return QuantLayout{ov::element::i4, 1, ov::element::f16, 32, symmetric};
    case GGUF_TYPE_Q1_0:
        return QuantLayout{ov::element::u1, 1, ov::element::f16, 128, symmetric};
    case GGUF_TYPE_Q3_K:
        return QuantLayout{ov::element::i4, 1, ov::element::f16, 16, symmetric};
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
        return symmetric_q5_k ? QuantLayout{ov::element::i8, 1, ov::element::f16, 32, symmetric}
                              : QuantLayout{ov::element::u8, 1, ov::element::f16, 32, asymmetric};
    case GGUF_TYPE_MXFP4:
        return QuantLayout{ov::element::f4e2m1, 1, ov::element::f8e8m0, 32, symmetric};
    default:
        return std::nullopt;
    }
}

std::optional<QuantLayout> quant_layout(uint32_t type, const std::string& source_name) {
    auto layout = gguf_component_layout(type, type == GGUF_TYPE_Q5_K && native_q5_k_is_symmetric(source_name));
    if (layout && layout->asymmetric)
        layout->zero_point_type = gguf_zero_point_type(source_name, static_cast<GgufTensorType>(type));
    return layout;
}

WeightTensors allocate_gguf_components(const ov::Shape& shape, const QuantLayout& layout) {
    OPENVINO_ASSERT(!shape.empty() && layout.group_size && layout.weight_div && shape.back() % layout.group_size == 0 &&
                        shape.back() % layout.weight_div == 0,
                    "Invalid GGUF weight shape ",
                    shape);
    auto weight_shape = shape;
    weight_shape.back() /= layout.weight_div;
    auto scale_shape = shape;
    scale_shape.back() /= layout.group_size;
    WeightTensors result;
    result.weight = ov::Tensor(layout.weight_type, weight_shape);
    result.scales = ov::Tensor(layout.scale_type, scale_shape);
    if (layout.asymmetric)
        result.zero_point = ov::Tensor(layout.zero_point_type, scale_shape);
    return result;
}

void decode_gguf_components(const ov::Tensor& data,
                            const ov::Shape& shape,
                            GgufTensorType qtype,
                            const std::string& name,
                            const QuantLayout& layout,
                            WeightTensors& destination) {
    GgufTensor tensor{};
    tensor.type = qtype;
    OPENVINO_ASSERT(shape.size() <= 4, "Unsupported GGUF weight rank");
    tensor.ndim = static_cast<uint32_t>(shape.size());
    tensor.num_weights = ov::shape_size(shape);
    for (size_t index = 0; index < shape.size(); ++index)
        tensor.dim[index] = shape[shape.size() - 1 - index];
    tensor.name = name.data();
    tensor.namelen = name.size();
    tensor.weights_data = data.data<const uint8_t>();
    tensor.bsize = data.get_byte_size();
    if (qtype == GGUF_TYPE_Q5_K && !layout.asymmetric)
        gguf_fill_q5_k_i8(tensor, destination.weight, destination.scales);
    else if (qtype == GGUF_TYPE_MXFP4)
        gguf_fill_mxfp4(tensor, destination.weight, destination.scales);
    else if (gguf_is_q2_0_family(qtype))
        gguf_fill_q2_0(tensor, destination.weight, destination.scales, destination.zero_point);
    else if (layout.asymmetric)
        gguf_fill_asym(tensor, destination.weight, destination.scales, destination.zero_point);
    else
        gguf_fill_sym(tensor, destination.weight, destination.scales);
}

WeightTensors gguf_weight_row_view(WeightTensors& output, size_t first, size_t count) {
    const auto view = [first, count](ov::Tensor& tensor) -> ov::Tensor {
        if (!tensor)
            return {};
        auto shape = tensor.get_shape();
        OPENVINO_ASSERT(!shape.empty() && count && first < shape[0] && count <= shape[0] - first);
        const auto row_bytes = tensor.get_byte_size() / shape[0];
        shape[0] = count;
        ov::Tensor rows(tensor.get_element_type(), shape, static_cast<uint8_t*>(tensor.data()) + first * row_bytes);
        return ov::Tensor(rows, std::make_shared<ov::Tensor>(tensor));
    };
    return {view(output.weight), view(output.scales), view(output.zero_point)};
}

void gguf_copy_column_groups(const WeightTensors& input,
                             WeightTensors& destination,
                             size_t source_columns,
                             size_t group_size,
                             const std::vector<int64_t>& columns) {
    const auto rows = destination.weight.get_shape().at(0);
    OPENVINO_ASSERT(rows && group_size && source_columns && source_columns % group_size == 0 &&
                    columns.size() % group_size == 0);
    for (size_t col = 0; col < columns.size(); col += group_size) {
        const auto first = columns[col];
        OPENVINO_ASSERT(first >= 0 && static_cast<size_t>(first) <= source_columns - group_size &&
                        static_cast<size_t>(first) % group_size == 0);
    }
    const auto copy = [&](const ov::Tensor& source, ov::Tensor& target) {
        if (!source)
            return;
        OPENVINO_ASSERT(target && source.get_shape().at(0) == rows && target.get_shape().at(0) == rows);
        const auto input_row_bytes = source.get_byte_size() / rows;
        const auto output_row_bytes = target.get_byte_size() / rows;
        const auto block_bytes = input_row_bytes / (source_columns / group_size);
        OPENVINO_ASSERT(block_bytes && input_row_bytes % (source_columns / group_size) == 0 &&
                        columns.size() / group_size <= output_row_bytes / block_bytes);
        const auto* in = static_cast<const uint8_t*>(source.data());
        auto* out = static_cast<uint8_t*>(target.data());
        for (size_t row = 0; row < rows; ++row)
            for (size_t col = 0; col < columns.size(); col += group_size)
                std::memcpy(out + row * output_row_bytes + col / group_size * block_bytes,
                            in + row * input_row_bytes + columns[col] / group_size * block_bytes,
                            block_bytes);
    };
    copy(input.weight, destination.weight);
    copy(input.scales, destination.scales);
    copy(input.zero_point, destination.zero_point);
}

WeightFormat get_weight_format(GgufTensorType qtype) {
    switch (qtype) {
    case GGUF_TYPE_MXFP4:
        return {FillKind::MXFP4, 32, ov::element::f4e2m1};
    case GGUF_TYPE_Q1_0:
        return {FillKind::SYMMETRIC, 128, ov::element::u1};
    case GGUF_TYPE_Q4_0:
        return {FillKind::SYMMETRIC, 32, ov::element::i4};
    case GGUF_TYPE_Q3_K:
        return {FillKind::SYMMETRIC, 16, ov::element::i4};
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

namespace {

WeightFormat get_weight_format(GgufTensorType qtype,
                               const ov::Tensor& weight,
                               const ov::Tensor& zero_point,
                               const std::string& name) {
    const auto format = get_weight_format(qtype);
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
    auto zp_node = tensors.zero_point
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

}  // namespace

std::shared_ptr<ov::Node> make_weight_node(const WeightTensors& tensors,
                                           GgufTensorType qtype,
                                           const std::string& name) {
    OPENVINO_ASSERT(tensors.weight, "[GGUF] missing weight tensor: ", name);
    OPENVINO_ASSERT(!tensors.weight.get_element_type().is_gguf_block(),
                    "[GGUF] raw GGUF weights require a supported graph boundary: ",
                    name);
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
        //  - Q6_K/Q8_1, to preserve the reference dequantization accuracy; or
        //  - a 4-/8-bit weight carries a FRACTIONAL f16 zero-point, which cannot fold into a
        //    compressed FullyConnected anyway, so the exact f32 form costs nothing.
        // The 2-bit formats (Q2_K/Q2_0) always stay on the decomposition.
        const bool fractional_zp = tensors.zero_point && tensors.zero_point.get_element_type() == ov::element::f16;
        const bool explicit_f32 =
            qtype == GGUF_TYPE_Q6_K || qtype == GGUF_TYPE_Q8_1 || (fractional_zp && node_et.bitwidth() >= 4);
        node = make_compressed(tensors, node_et, explicit_f32);
    }
    node->set_friendly_name(name);
    return node;
}

}  // namespace ov::frontend::gguf

namespace ov::op::internal {
GGUFFileWeight::GGUFFileWeight(const Output<Node>& bytes, Shape shape, uint32_t type, std::string source_name,
                                                             std::vector<int64_t> columns)
        : GGUFFileWeight(OutputVector{bytes}, std::move(shape), type, std::move(source_name), std::move(columns)) {}

    GGUFFileWeight::GGUFFileWeight(const OutputVector& fragments, Shape shape, uint32_t type, std::string source_name,
                       std::vector<int64_t> columns)
        : Op(fragments), m_shape(std::move(shape)), m_type(type), m_source_name(std::move(source_name)),
            m_columns(std::move(columns)) {
    constructor_validate_and_infer_types();
}

bool GGUFFileWeight::visit_attributes(AttributeVisitor& visitor) {
    visitor.on_attribute("logical_shape", m_shape);
    visitor.on_attribute("gguf_type", m_type);
    visitor.on_attribute("source_name", m_source_name);
    visitor.on_attribute("columns", m_columns);
    return true;
}

void GGUFFileWeight::validate_and_infer_types() {
    const auto disk = frontend::gguf::type_traits(m_type);
    NODE_VALIDATION_CHECK(this, get_input_size() > 0 &&
                              disk.items_per_block > 1 && !m_shape.empty() && m_shape.size() <= 4 &&
                              m_shape.back() % disk.items_per_block == 0, "Invalid GGUF block weight");
    size_t elements = 1;
    for (const auto extent : m_shape) {
        NODE_VALIDATION_CHECK(this, extent && extent <= std::numeric_limits<size_t>::max() / elements,
                              "Invalid GGUF weight extent");
        elements *= extent;
    }
    size_t size = 0;
    for (const auto& fragment : input_values()) {
        const auto bytes = as_type_ptr<v0::Constant>(fragment.get_node_shared_ptr());
        NODE_VALIDATION_CHECK(this, bytes && bytes->get_element_type() == element::u8 && bytes->get_shape().size() == 1 &&
                                  bytes->get_byte_size() % disk.bytes_per_block == 0 &&
                                  bytes->get_byte_size() <= std::numeric_limits<size_t>::max() - size,
                              "Invalid GGUF byte fragment");
        size += bytes->get_byte_size();
    }
    NODE_VALIDATION_CHECK(this, size % disk.bytes_per_block == 0 &&
                              size / disk.bytes_per_block == elements / disk.items_per_block, "Invalid GGUF byte count");
    auto output_shape = m_shape;
    if (!m_columns.empty()) {
        const auto layout = frontend::gguf::quant_layout(m_type, m_source_name);
        NODE_VALIDATION_CHECK(this, layout && m_shape.size() == 2 && m_columns.size() % layout->group_size == 0,
                              "Expected complete GGUF compatibility groups");
        NODE_VALIDATION_CHECK(this, m_columns.size() <= std::numeric_limits<size_t>::max() / m_shape.front(),
                      "GGUF selection exceeds the supported tensor size");
        for (size_t index = 0; index < m_columns.size(); ++index) {
            const auto col = m_columns[index];
            const auto offset = index % layout->group_size;
            NODE_VALIDATION_CHECK(this, col >= 0 && static_cast<size_t>(col) < m_shape.back() &&
                                  static_cast<size_t>(col) % layout->group_size == offset &&
                                  col - static_cast<int64_t>(offset) == m_columns[index - offset],
                                  "Invalid GGUF column group");
        }
        output_shape.back() = m_columns.size();
    }
    set_output_type(0, element::f32, output_shape);
}

std::shared_ptr<Node> GGUFFileWeight::clone_with_new_inputs(const OutputVector& inputs) const {
    check_new_args_count(this, inputs);
    return std::make_shared<GGUFFileWeight>(inputs, m_shape, m_type, m_source_name, m_columns);
}

std::shared_ptr<v0::Constant> GGUFFileWeight::packed_bytes() const {
    if (get_input_size() == 1)
        return as_type_ptr<v0::Constant>(get_input_node_shared_ptr(0));
    size_t total = 0;
    for (const auto& fragment : input_values())
        total += fragment.get_shape()[0];
    Tensor packed(element::u8, {total});
    auto* out = packed.data<uint8_t>();
    for (const auto& fragment : input_values()) {
        const auto bytes = as_type_ptr<v0::Constant>(fragment.get_node_shared_ptr());
        std::memcpy(out, bytes->get_data_ptr(), bytes->get_byte_size());
        out += bytes->get_byte_size();
    }
    return std::make_shared<v0::Constant>(packed);
}

std::shared_ptr<Node> GGUFFileWeight::to_compatibility_graph() const {
    using namespace frontend::gguf;
    const auto layout = quant_layout(m_type, m_source_name);
    OPENVINO_ASSERT(layout, "No legacy GGUF representation for ", m_source_name, " (type ", m_type, ")");
    const auto type = static_cast<GgufTensorType>(m_type);
    auto components = allocate_gguf_components(m_shape, *layout);
    const auto bytes = packed_bytes();
    decode_gguf_components(bytes->get_tensor_view(), m_shape, type, m_source_name, *layout, components);
    if (!m_columns.empty()) {
        auto selected = allocate_gguf_components(get_output_shape(0), *layout);
        gguf_copy_column_groups(components, selected, m_shape.back(), layout->group_size, m_columns);
        components = std::move(selected);
    }
    return make_weight_node(components, type, m_source_name);
}
}  // namespace ov::op::internal

bool ov::pass::ConvertGGUFFileWeights::run_on_model(const std::shared_ptr<Model>& model) {
    bool changed = false;
    bool converted_here = false;
    using namespace frontend::gguf;
    const std::map<element::Type_t, GgufTensorType> legacy_types{
        {element::Type_t::gguf_q4_0, GGUF_TYPE_Q4_0}, {element::Type_t::gguf_q4_1, GGUF_TYPE_Q4_1},
        {element::Type_t::gguf_q4_k, GGUF_TYPE_Q4_K}, {element::Type_t::gguf_q5_k, GGUF_TYPE_Q5_K},
        {element::Type_t::gguf_q6_k, GGUF_TYPE_Q6_K}, {element::Type_t::gguf_q8_0, GGUF_TYPE_Q8_0},
        {element::Type_t::gguf_q3_k, GGUF_TYPE_Q3_K}, {element::Type_t::gguf_iq2_xs, GGUF_TYPE_IQ2_XS},
        {element::Type_t::gguf_iq2_s, GGUF_TYPE_IQ2_S}, {element::Type_t::gguf_iq3_xxs, GGUF_TYPE_IQ3_XXS},
        {element::Type_t::gguf_iq3_s, GGUF_TYPE_IQ3_S}};
    std::map<std::pair<const Node*, bool>, std::shared_ptr<Node>> decoded;
    for (const auto& node : model->get_ordered_ops()) {
        changed |= op::util::process_subgraph(*this, node);
        if (const auto weight = as_type_ptr<op::internal::GGUFFileWeight>(node)) {
            auto replacement = weight->to_compatibility_graph();
            copy_runtime_info(weight, replacement);
            replace_node_update_name(weight, replacement);
            converted_here = true;
        } else if (m_convert_legacy) {
            const auto fc = as_type_ptr<op::internal::FullyConnectedCompressed>(node);
            const auto gather = as_type_ptr<op::internal::GatherCompressed>(node);
            if (!fc && !gather)
                continue;
            const auto raw = as_type_ptr<op::v0::Constant>(node->get_input_node_shared_ptr(fc ? 1 : 0));
            if (!raw || !raw->get_element_type().is_gguf_block())
                continue;
            if (fc) {
                for (size_t port = 3; port < fc->get_input_size(); ++port) {
                    const auto empty = as_type_ptr<op::v0::Constant>(fc->get_input_node_shared_ptr(port));
                    OPENVINO_ASSERT(empty && shape_size(empty->get_shape()) == 0, "Unexpected GGUF FC operand");
                }
            } else {
                const auto scale = as_type_ptr<op::v0::Constant>(gather->get_input_node_shared_ptr(3));
                OPENVINO_ASSERT(gather->get_input_size() == 4 && scale && scale->cast_vector<float>() == std::vector<float>{1.f},
                                "Unexpected GGUF Gather scale or zero point");
            }
            const bool half_output = gather && gather->get_output_element_type(0) == element::f16;
            auto& data = decoded[{raw.get(), half_output}];
            if (!data) {
                data = expand_legacy_block(*raw, legacy_types.at(raw->get_element_type()), half_output);
            }
            if (!data) {
                auto bytes = std::make_shared<op::v0::Constant>(element::u8, Shape{raw->get_byte_size()}, raw->get_data_ptr(), raw);
                op::internal::GGUFFileWeight source(bytes, raw->get_shape(), legacy_types.at(raw->get_element_type()), raw->get_friendly_name());
                data = source.to_compatibility_graph();
            }
            std::shared_ptr<Node> replacement;
            if (fc) {
                Output<Node> weights = data;
                if (weights.get_element_type() != fc->get_input_element_type(0))
                    weights = std::make_shared<op::v0::Convert>(weights, fc->get_input_element_type(0));
                replacement = std::make_shared<op::v0::MatMul>(fc->input_value(0), weights, false, true);
                const auto bias = fc->input_value(2);
                if (!bias.get_partial_shape().is_static() || shape_size(bias.get_shape()) != 0) {
                    Output<Node> addend = bias;
                    if (addend.get_element_type() != replacement->get_output_element_type(0))
                        addend = std::make_shared<op::v0::Convert>(addend, replacement->get_output_element_type(0));
                    replacement = std::make_shared<op::v1::Add>(replacement, addend);
                }
            } else {
                replacement = std::make_shared<op::v8::Gather>(data, gather->input_value(1), gather->input_value(2), gather->get_batch_dims());
            }
            if (replacement->get_output_element_type(0) != node->get_output_element_type(0))
                replacement = std::make_shared<op::v0::Convert>(replacement, node->get_output_element_type(0));
            copy_runtime_info(node, replacement);
            replacement->set_friendly_name(node->get_friendly_name());
            replace_node(node, replacement);
            converted_here = true;
        }
    }
    if (converted_here) {
        frontend::gguf::gather_packed_rows(model);
        frontend::gguf::normalize_u2_zero_points(model);
    }
    return changed || converted_here;
}
