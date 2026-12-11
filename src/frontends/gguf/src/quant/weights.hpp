// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <memory>
#include <string>
#include <unordered_map>

#include "gguf.hpp"
#include "openvino/core/node_output.hpp"

namespace ov {
class Node;
class Model;
}  // namespace ov

namespace ov::frontend::gguf {

void normalize_u2_zero_points(const std::shared_ptr<ov::Model>& model);

// Rows of a ternary (Q2_0 family) decompressed weight gathered from its packed bytes before
// unpacking; nullptr when `data` is not such a weight.
std::shared_ptr<ov::Node> gather_packed_u2_rows(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& indices);
ov::Output<ov::Node> gather_weight_rows(const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& indices);

// Element type of the zero-point constant for an asymmetric quantized weight.
// Q2_0 always uses u8. The raw-byte Q8_0_C requantization path separately uses temporary f16
// zero-points for its host dequantizer, including Q2_0 embedding/output tensors.
// Q4_K and Q4_1 matmul weights are faithfully decoded and requantized to u4 with an integer
// zero-point, which keeps the compressed-FullyConnected path available on CPU and GPU. Native
// Q5_K matmul weights use symmetric i8 by default. OV_GGUF_Q4_K_ZP_F16 selects fractional f16
// zero-points for Q4_K, Q4_1 and Q5_K. token_embd/output keep an f16 zero-point.
ov::element::Type gguf_zero_point_type(const std::string& name, GgufTensorType qtype);
ov::element::Type gguf_zero_point_type(const std::string& name, GgufTensorType qtype, bool fractional_zero_point);

bool native_q5_k_is_symmetric(const std::string& name);

// The tensors extracted from one GGUF weight. `scales` and `zero_point` are empty for formats
// that do not use them.
struct WeightTensors {
    ov::Tensor weight;
    ov::Tensor scales;
    ov::Tensor zero_point;
};

bool same_weight_conversion_policy(const std::string& lhs, const std::string& rhs);

// Build the OpenVINO node for one extracted GGUF weight. Quantized weights become a
// low-bitness compressed subgraph (u4/u8 weights + zero-point + f16 scale, Convert ->
// Subtract -> Multiply -> Reshape), matching what the cgraph path produces; F16/F32 weights
// become a plain Constant. The returned node's output is f32 and feeds the translators.
std::shared_ptr<ov::Node> make_weight_node(const WeightTensors& tensors,
                                           GgufTensorType qtype,
                                           const std::string& name = "weight");

std::shared_ptr<ov::Node> make_weight_node(const GgufWeight& source);
// u8 shape {1, E, M, K/32, 17} of a packed MXFP4 expert tensor with ggml shape [..., E, M, K].
ov::Shape mxfp4_packed_shape(const ov::Shape& shape);

// Build the OpenVINO weight node directly from the raw GGUF weight bytes, as provided by a
// decoder (e.g. wrapping llama.cpp's tensor->data). `data` holds the bytes exactly as ggml
// laid them out; `qtype` is the ggml tensor type; `logical_shape` is the {rows, cols} element shape. This is the
// frontend entry point used by translate_weight: it runs the appropriate fill function to extract weights/scales/zp and
// builds the decompression subgraph. Throws on an unsupported quant type. The returned node's output is f32.
//
// `name` is the gguf tensor name (e.g. "token_embd.weight", "blk.0.ffn_down.weight"). It is
// used to decide channel-wise requantization to Q8_0_C for the embedding / output / Q6_K /
// Q5_K tensors, matching the llama.cpp ggml-openvino backend's CPU/GPU weight pipeline.
std::shared_ptr<ov::Node> make_weight_node(const ov::Tensor& data,
                                           GgufTensorType qtype,
                                           const ov::Shape& logical_shape,
                                           const std::string& name = "");
// Same, with `quant_type` given as the ggml type name ("F16", "Q4_0", "q6_K", ...).
std::shared_ptr<ov::Node> make_weight_node(const ov::Tensor& data,
                                           const std::string& quant_type,
                                           const ov::Shape& logical_shape,
                                           const std::string& name = "");

// Map a ggml quant type name (e.g. "Q4_K") to its GgufTensorType id. Throws if unknown.
GgufTensorType gguf_type_from_name(const std::string& quant_type);

}  // namespace ov::frontend::gguf
