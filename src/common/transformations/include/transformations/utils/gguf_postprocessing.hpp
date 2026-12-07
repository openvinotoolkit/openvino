#pragma once

#include <functional>

#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"

namespace ov::frontend::gguf {
using GGUFConstantFactory = std::function<std::shared_ptr<ov::op::v0::Constant>(ov::element::Type, const ov::Shape&, const std::vector<int64_t>&)>;
OPENVINO_API Output<Node> hadamard_butterfly(Output<Node> input, int64_t block, const GGUFConstantFactory& factory, bool keep_fp32);
OPENVINO_API void decompose_hadamard(Output<Node> input);
OPENVINO_API std::shared_ptr<Node> gather_packed_u2_rows(const Output<Node>& data, const Output<Node>& indices);
OPENVINO_API void gather_packed_rows(const std::shared_ptr<Model>& model);
OPENVINO_API void normalize_u2_zero_points(const std::shared_ptr<Model>& model);
}  // namespace ov::frontend::gguf
