// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/elu.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/hard_sigmoid.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/selu.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/op/softsign.hpp"
#include "openvino/op/tanh.hpp"
using namespace ov::op;
using ov::Shape;

namespace ov::frontend::onnx::com_microsoft::opset_1 {
ov::OutputVector fusedgemm(const ov::frontend::onnx::Node& node) {
    ov::OutputVector inputs{node.get_ov_inputs()};
    auto num_inputs = inputs.size();
    FRONT_END_GENERAL_CHECK(num_inputs == 2 || num_inputs == 3,
                            "FusedGemm takes 2/3 inputs. Provided " + std::to_string(num_inputs));

    ov::Output<ov::Node> input_a = inputs.at(0);
    ov::Output<ov::Node> input_b = inputs.at(1);
    ov::Output<ov::Node> input_c;

    if (num_inputs == 3 && !ov::op::util::is_null(inputs[2])) {
        input_c = inputs.at(2);
    } else {
        input_c = v0::Constant::create(input_b.get_element_type(), ov::Shape{}, {0});
    }

    const auto alpha_node = node.get_attribute_as_constant<float>("alpha", 1, input_b.get_element_type());
    const auto beta_node = node.get_attribute_as_constant<float>("beta", 1, input_c.get_element_type());

    const bool trans_a = node.get_attribute_value<int64_t>("transA", 0);
    const bool trans_b = node.get_attribute_value<int64_t>("transB", 0);

    const auto matmul_node = std::make_shared<v0::MatMul>(input_a, input_b, trans_a, trans_b);
    const auto matmul_times_alpha = std::make_shared<v1::Multiply>(matmul_node, alpha_node);

    const auto beta_times_input_c = std::make_shared<v1::Multiply>(beta_node, input_c);
    const std::string onnx_name = !node.get_name().empty() ? node.get_name() : node.output(0);
    matmul_node->set_friendly_name(onnx_name + "/WithoutBiases");
    const auto gemm_res = std::make_shared<v1::Add>(matmul_times_alpha, beta_times_input_c);

    const auto activation_type = node.get_attribute_value<std::string>("activation", "Relu");
    const auto element_type = input_b.get_element_type();
    const auto activation_param = [&](const std::string& name, float default_value) {
        return v0::Constant::create(element_type, ov::Shape{}, {node.get_attribute_value<float>(name, default_value)});
    };

    if (activation_type == "Relu") {
        return {std::make_shared<v0::Relu>(gemm_res)};
    } else if (activation_type == "LeakyRelu") {
        return {std::make_shared<v0::PRelu>(
            gemm_res,
            v0::Constant::create(element_type,
                                 ov::Shape{1},
                                 {node.get_attribute_value<float>("activation_alpha", 0.01f)}))};
    } else if (activation_type == "Sigmoid") {
        return {std::make_shared<v0::Sigmoid>(gemm_res)};
    } else if (activation_type == "Tanh") {
        return {std::make_shared<v0::Tanh>(gemm_res)};
    } else if (activation_type == "Elu") {
        return {std::make_shared<v0::Elu>(gemm_res, node.get_attribute_value<float>("activation_alpha", 1.0f))};
    } else if (activation_type == "HardSigmoid") {
        return {std::make_shared<v0::HardSigmoid>(gemm_res,
                                                  activation_param("activation_alpha", 0.2f),
                                                  activation_param("activation_beta", 0.5f))};
    } else if (activation_type == "Selu") {
        return {std::make_shared<v0::Selu>(gemm_res,
                                           activation_param("activation_alpha", 1.67326319217681884765625f),
                                           activation_param("activation_gamma", 1.05070102214813232421875f))};
    } else if (activation_type == "Softplus") {
        return {std::make_shared<v4::SoftPlus>(gemm_res)};
    } else if (activation_type == "Softsign") {
        return {std::make_shared<v9::SoftSign>(gemm_res)};
    } else if (activation_type == "ThresholdedRelu") {
        // Select, not a multiplication by a mask: -inf * 0 and NaN * 0 are NaN, the result must be 0
        const auto above_threshold =
            std::make_shared<v1::Greater>(gemm_res, activation_param("activation_alpha", 1.0f));
        const auto zero = v0::Constant::create(element_type, ov::Shape{}, {0});
        return {std::make_shared<v1::Select>(above_threshold, gemm_res, zero)};
    }
    FRONT_END_GENERAL_CHECK(false, "FusedGemm: activation is not supported: " + activation_type);
    return {gemm_res};
}

ONNX_OP("FusedGemm", OPSET_SINCE(1), com_microsoft::opset_1::fusedgemm, MICROSOFT_DOMAIN);
}  // namespace ov::frontend::onnx::com_microsoft::opset_1
