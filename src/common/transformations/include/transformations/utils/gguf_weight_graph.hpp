#pragma once

#include <optional>

#include "openvino/op/constant.hpp"
#include "transformations/utils/gguf_quants.hpp"

namespace ov::frontend::gguf {

// The tensors extracted from one GGUF weight. `scales` and `zero_point` are empty for formats
// that do not use them.
struct WeightTensors {
    ov::Tensor weight;
    ov::Tensor scales;
    ov::Tensor zero_point;
};

struct QuantLayout {
    ov::element::Type weight_type;
    size_t weight_div;
    ov::element::Type scale_type;
    size_t group_size;
    bool asymmetric;
    ov::element::Type zero_point_type = ov::element::dynamic;
};

OPENVINO_API std::optional<QuantLayout> quant_layout(uint32_t type, const std::string& source_name);
OPENVINO_API bool is_embedding_or_output(const std::string& name);
OPENVINO_API bool native_q5_k_is_symmetric(const std::string& name);
OPENVINO_API ov::element::Type gguf_zero_point_type(const std::string& name, GgufTensorType qtype);
OPENVINO_API ov::element::Type gguf_zero_point_type(const std::string& name, GgufTensorType qtype, bool fractional_zero_point);
inline bool gguf_is_q2_0_family(GgufTensorType type) {
    return type == GGUF_TYPE_Q2_0 || type == GGUF_TYPE_PQ2_0 || type == GGUF_TYPE_PTQ1_0;
}

OPENVINO_API WeightTensors allocate_gguf_components(const ov::Shape& shape,
                                                    const QuantLayout& layout);
OPENVINO_API void decode_gguf_components(const ov::Tensor& data,
                                         const ov::Shape& shape,
                                         GgufTensorType qtype,
                                         const std::string& name,
                                         const QuantLayout& layout,
                                         WeightTensors& destination);

OPENVINO_API WeightTensors gguf_weight_row_view(WeightTensors& output, size_t first, size_t count);
OPENVINO_API void gguf_copy_column_groups(const WeightTensors& input,
                                          WeightTensors& destination,
                                          size_t source_columns,
                                          size_t group_size,
                                          const std::vector<int64_t>& columns);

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

inline bool q3_k_keeps_i4(const std::string& name) {
    return name.find("token_embd") != std::string::npos;
}

OPENVINO_API WeightFormat get_weight_format(GgufTensorType qtype);

// Build a Constant with an explicit shape wrapping `weight`'s bytes (no copy: the Tensor is held
// alive by the Constant's shared buffer).
inline std::shared_ptr<ov::op::v0::Constant> make_shared_constant(ov::element::Type et,
                                                           const ov::Shape& shape,
                                                           const ov::Tensor& weight) {
    // Shared-buffer ctor: the Constant wraps the bytes without copying and keeps the Tensor alive.
    return std::make_shared<ov::op::v0::Constant>(et,
                                                  shape,
                                                  static_cast<const void*>(weight.data()),
                                                  std::make_shared<ov::Tensor>(weight));
}

// Build the OpenVINO node for one extracted GGUF weight. Quantized weights become a
// low-bitness compressed subgraph (u4/u8 weights + zero-point + f16 scale, Convert ->
// Subtract -> Multiply -> Reshape), matching what the cgraph path produces; F16/F32 weights
// become a plain Constant. The returned node's output is f32 and feeds the translators.
OPENVINO_API std::shared_ptr<ov::Node> make_weight_node(const WeightTensors& tensors,
                                           GgufTensorType qtype,
                                           const std::string& name = "weight");

}  // namespace ov::frontend::gguf
