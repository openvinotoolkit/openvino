// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/topk.hpp"

#include "core/operator_set.hpp"
#include "openvino/frontend/exception.hpp"
#include "utils/reshape.hpp"
namespace {
/// \return Return the second input to the TopK node reshaped to a scalar.
ov::Output<ov::Node> get_k(const ov::frontend::onnx::Node& node) {
    auto k_node = node.get_ov_inputs().at(1);
    const auto& k_pshape = k_node.get_partial_shape();

    FRONT_END_GENERAL_CHECK(k_pshape.rank().is_dynamic() || k_pshape.rank().get_length() <= 1,
                            "ONNX TopK operator: 'K' input must be a scalar or 1D tensor.",
                            node);

    if (k_pshape.rank().is_static() && k_pshape.rank().get_length() == 1 && k_pshape[0].is_static()) {
        FRONT_END_GENERAL_CHECK(k_pshape[0].get_length() == 1,
                                "ONNX TopK operator: 'K' parameter must contain a single value.",
                                node);
    }

    return ov::frontend::onnx::reshape::interpret_as_scalar(k_node);
}
}  // namespace

using namespace ov::op;

using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx {
namespace opset_1 {
ov::OutputVector topk(const ov::frontend::onnx::Node& node) {
    auto data = node.get_ov_inputs().at(0);
    const auto k_node = node.get_attribute_as_constant<std::int64_t>("k");
    const std::int64_t axis{node.get_attribute_value<std::int64_t>("axis", -1)};

    std::shared_ptr<ov::Node> top_k = std::make_shared<v11::TopK>(data,
                                                                  k_node,
                                                                  axis,
                                                                  v11::TopK::Mode::MAX,
                                                                  v11::TopK::SortType::SORT_VALUES,
                                                                  ov::element::i64);

    return {top_k->output(0), top_k->output(1)};
}
ONNX_OP("TopK", OPSET_RANGE(1, 9), ai_onnx::opset_1::topk);
}  // namespace opset_1

namespace opset_10 {
ov::OutputVector topk(const ov::frontend::onnx::Node& node) {
    auto data = node.get_ov_inputs().at(0);
    auto k = get_k(node);
    const std::int64_t axis{node.get_attribute_value<std::int64_t>("axis", -1)};

    std::shared_ptr<ov::Node> top_k = std::make_shared<v11::TopK>(data,
                                                                  k,
                                                                  axis,
                                                                  v11::TopK::Mode::MAX,
                                                                  v11::TopK::SortType::SORT_VALUES,
                                                                  ov::element::i64);

    return {top_k->output(0), top_k->output(1)};
}
ONNX_OP("TopK", OPSET_IN(10), ai_onnx::opset_10::topk);
}  // namespace opset_10

namespace opset_11 {
ov::OutputVector topk(const ov::frontend::onnx::Node& node) {
    // Process inputs
    auto data = node.get_ov_inputs().at(0);
    auto k = get_k(node);

    // Process attributes
    const std::int64_t axis{node.get_attribute_value<std::int64_t>("axis", -1)};
    const auto largest = node.get_attribute_value<std::int64_t>("largest", 1);
    const auto sorted = node.get_attribute_value<std::int64_t>("sorted", 1);

    // Map attribute values to OpenVINO enums
    const auto sort_type = sorted ? v11::TopK::SortType::SORT_VALUES : v11::TopK::SortType::NONE;

    const auto compute_max = static_cast<bool>(largest);
    const auto mode = compute_max ? v11::TopK::Mode::MAX : v11::TopK::Mode::MIN;

    const bool stable = sort_type != v11::TopK::SortType::NONE;
    std::shared_ptr<ov::Node> top_k =
        std::make_shared<v11::TopK>(data, k, axis, mode, sort_type, ov::element::i64, stable);

    return {top_k->output(0), top_k->output(1)};
}
ONNX_OP("TopK", OPSET_SINCE(11), ai_onnx::opset_11::topk);
}  // namespace opset_11
}  // namespace ov::frontend::onnx::ai_onnx
