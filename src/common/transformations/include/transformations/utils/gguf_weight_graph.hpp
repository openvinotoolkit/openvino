#pragma once

#include <memory>
#include <string>

#include "openvino/core/node_output.hpp"
#include "transformations/utils/gguf_quants.hpp"

namespace ov::frontend::gguf {

// The tensors extracted from one GGUF weight. Scales and zero point are empty for formats that do not use them.
struct WeightTensors {
    Tensor weight;
    Tensor scales;
    Tensor zero_point;
};

// Q3_K embedding tables keep centered i4 codes because plugins have no u3 Gather.
inline bool q3_k_keeps_i4(const std::string& name) {
    return name.find("token_embd") != std::string::npos;
}

// Construct a plain Constant or an f32-output decompression graph from already extracted tensors.
OPENVINO_API std::shared_ptr<Node> make_weight_node(const WeightTensors& tensors,
                                                   GgufTensorType qtype,
                                                   const std::string& name = "weight");
// Convert a supplied decoder's packed bytes for logical shape [rows, cols], keeping the original weight role.
OPENVINO_API std::shared_ptr<Node> make_weight_node(const Tensor& data,
                                                   GgufTensorType qtype,
                                                   const Shape& logical_shape,
                                                   const std::string& name = "");
OPENVINO_API std::shared_ptr<Node> make_weight_node(const Tensor& data,
                                                   const std::string& quant_type,
                                                   const Shape& logical_shape,
                                                   const std::string& name = "");
OPENVINO_API GgufTensorType gguf_type_from_name(const std::string& quant_type);
OPENVINO_API Shape mxfp4_packed_shape(const Shape& shape);
// Return nullptr when data does not match the ternary packed-row representation.
OPENVINO_API std::shared_ptr<Node> gather_packed_u2_rows(const Output<Node>& data, const Output<Node>& indices);
OPENVINO_API Output<Node> gather_weight_rows(const Output<Node>& data, const Output<Node>& indices);

}  // namespace ov::frontend::gguf