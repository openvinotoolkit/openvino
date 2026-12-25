// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <sstream>
#include <transformations/cpu_opset/common/pass/move_readvalue_inputs_to_subgraph.hpp>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/split.hpp"
#include "openvino/pass/serialize.hpp"
#include "transformations/cpu_opset/common/op/read_value_with_subgraph.hpp"

using namespace testing;
/****************************************************************
 * Pattern 1 (From whisper decoder):
 *  input                       input
 *    |                           |
 *  MatMul                      ReadValueWithSubgraph (MatMul)
 *    |                ->         |   \
 *  ReadValue                  Result  Assign
 *    |     \
 *  Result  Assign
 ****************************************************************/
static std::shared_ptr<ov::intel_cpu::ReadValueWithSubgraph> constructRVWithSubGraph(
    std::shared_ptr<ov::op::v0::Parameter> input,
    const ov::element::Type& type,
    std::shared_ptr<ov::op::util::Variable> variable) {
    auto mm_weights = std::make_shared<ov::op::v0::Constant>(type, ov::Shape{2, 2}, std::vector<float>{1, 2, 3, 4});

    auto func_input =
        std::make_shared<ov::op::v0::Parameter>(input->get_element_type(), input->get_output_partial_shape(0));

    auto matmul = std::make_shared<ov::op::v0::MatMul>(func_input, mm_weights, false, false);

    auto func_output = std::make_shared<ov::op::v0::Result>(matmul);

    auto func = std::make_shared<ov::Model>(ov::OutputVector({func_output}),
                                            ov::ParameterVector{func_input},
                                            "state_init_submodel");

    auto readvalue = std::make_shared<ov::intel_cpu::ReadValueWithSubgraph>(variable, func);
    readvalue->set_input(input->output(0), func_input);
    readvalue->set_output(func_output);
    readvalue->validate_and_infer_types();

    return readvalue;
}

TEST_F(TransformationTestsF, ReadValueWithSubgraph_1) {
    disable_rt_info_check();
    const ov::PartialShape shape{1, 1, 2};
    const ov::element::Type type = ov::element::f32;
    auto variable = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape{1, 1, 2}, type, "var_id"});

    {
        auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);

        auto mm_weights =
            std::make_shared<ov::op::v0::Constant>(type, ov::Shape{2, 2}, std::vector<float>{1, 2, 3, 4});

        auto matmul = std::make_shared<ov::op::v0::MatMul>(input, mm_weights, false, false);

        auto readvalue = std::make_shared<ov::op::v6::ReadValue>(matmul, variable);

        auto assign = std::make_shared<ov::op::v6::Assign>(readvalue, variable);

        auto result = std::make_shared<ov::op::v0::Result>(readvalue);
        model = std::make_shared<ov::Model>(ov::ResultVector{result},
                                            ov::SinkVector{assign},
                                            ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);

        auto readvalue = constructRVWithSubGraph(input, type, variable);

        auto assign = std::make_shared<ov::op::v6::Assign>(readvalue, variable);

        auto result = std::make_shared<ov::op::v0::Result>(readvalue);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result},
                                                ov::SinkVector{assign},
                                                ov::ParameterVector{input});
    }
    manager.register_pass<ov::intel_cpu::MoveReadValueInputsToSubgraph>();
}

/***************************************************************************************************
 * Decompressed weights shared by the init graph and the main graph: the constant path is copied to the subgraph.
 *
 *  input   Constant   input_1            input                      Constant   input_1
 *    |        |          |                 |                           |          |
 *    |     Convert       |               ReadValueWithSubgraph      Convert       |
 *     \    /     \     /         ->      (Constant->Convert->MatMul)     \     /
 *     MatMul     MatMul                    |   \                         MatMul
 *       |           |                  Result  Assign                       |
 *   ReadValue    Result                                                   Result
 *    |     \
 *  Result  Assign
 ***************************************************************************************************/
TEST_F(TransformationTestsF, ReadValueWithSubgraph_SharedConstantPath) {
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    const ov::PartialShape shape{1, 1, 2};
    const ov::element::Type type = ov::element::f32;
    auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, type, "var_id"});

    auto make_weights = [&]() {
        auto weights =
            std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{2, 2}, std::vector<float>{1, 2, 3, 4});
        return std::make_shared<ov::op::v0::Convert>(weights, type);
    };
    auto make_model = [&](const std::shared_ptr<ov::Node>& readvalue,
                          const std::shared_ptr<ov::Node>& weights,
                          const std::shared_ptr<ov::op::v0::Parameter>& input) {
        auto input_1 = std::make_shared<ov::op::v0::Parameter>(type, shape);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input_1, weights, false, false);
        auto assign = std::make_shared<ov::op::v6::Assign>(readvalue, variable);
        return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(readvalue),
                                                            std::make_shared<ov::op::v0::Result>(matmul)},
                                           ov::SinkVector{assign},
                                           ov::ParameterVector{input, input_1});
    };

    {
        auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);
        auto weights = make_weights();
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weights, false, false);
        model = make_model(std::make_shared<ov::op::v6::ReadValue>(matmul, variable), weights, input);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);
        auto func_input = std::make_shared<ov::op::v0::Parameter>(type, shape);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(func_input, make_weights(), false, false);
        auto func_output = std::make_shared<ov::op::v0::Result>(matmul);
        auto func = std::make_shared<ov::Model>(ov::ResultVector{func_output},
                                                ov::ParameterVector{func_input},
                                                "state_init_submodel");
        auto readvalue = std::make_shared<ov::intel_cpu::ReadValueWithSubgraph>(variable, func);
        readvalue->set_input(input->output(0), func_input);
        readvalue->set_output(func_output);
        readvalue->validate_and_infer_types();
        model_ref = make_model(readvalue, make_weights(), input);
    }
    manager.register_pass<ov::intel_cpu::MoveReadValueInputsToSubgraph>();
}

// Without the attribute, the weights are stored in the model cache blob even if they can be read from the original
// file.
TEST(TransformationTests, ReadValueWithSubgraph_SharedConstantWeightlessAttribute) {
    const ov::PartialShape shape{1, 1, 2};
    const ov::element::Type type = ov::element::f32;
    auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, type, "var_id"});
    auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);
    auto weights = std::make_shared<ov::op::v0::Constant>(type, ov::Shape{2, 2}, std::vector<float>{1, 2, 3, 4});
    weights->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(weights->get_byte_size(), 64, type);
    auto init = std::make_shared<ov::op::v0::MatMul>(input, weights);
    auto readvalue = std::make_shared<ov::op::v6::ReadValue>(init, variable);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(readvalue, weights);
    auto assign = std::make_shared<ov::op::v6::Assign>(matmul, variable);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(matmul)},
                                             ov::SinkVector{assign},
                                             ov::ParameterVector{input});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_cpu::MoveReadValueInputsToSubgraph>();
    manager.run_passes(model);

    const auto readvalue_with_subgraph =
        ov::as_type_ptr<ov::intel_cpu::ReadValueWithSubgraph>(matmul->get_input_node_shared_ptr(0));
    ASSERT_NE(readvalue_with_subgraph, nullptr);
    std::shared_ptr<ov::op::v0::Constant> copied_weights;
    for (const auto& node : readvalue_with_subgraph->get_function()->get_ops()) {
        if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            copied_weights = constant;
        }
    }
    ASSERT_NE(copied_weights, nullptr);
    EXPECT_EQ(copied_weights->get_data_ptr(), weights->get_data_ptr());
    EXPECT_EQ(copied_weights->get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()), 1);
}

/***************************************************************************************************
 * Pattern 2 (Complex pattern):
 *           input                                  input
 *             |                                      |
 *          Convert                                Convert
 *         /   |   \                              /   |    \
 *        /    |    \                            /   Add2   \
 *     Add1   Add2   \                          |     |  \   |
 *      |      |  \   |         --->            |     |   Add3
 *       \     |   Add3                         |     |   /   \
 *        \    |   /   \               ReadValueWithSubgraph  Result2     Subgraph(Add1, Add4, Add5)
 *         \  Add4      \                           /   \
 *          \  |         \                     Result1  Assign
 *           Add5       Result2
 *             |
 *          ReadValue
 *           /   \
 *      Result1  Assign
 *
 ***************************************************************************************************/

static std::shared_ptr<ov::op::v0::Constant> create_const_node(ov::Shape shape) {
    return std::make_shared<ov::op::v0::Constant>(ov::element::i32, shape, std::vector<int32_t>{1});
}

static std::shared_ptr<ov::intel_cpu::ReadValueWithSubgraph> constructRVWithSubGraph2(
    ov::NodeVector inputs,
    const ov::element::Type& type,
    std::shared_ptr<ov::op::util::Variable> variable) {
    ov::ParameterVector func_inputs;
    for (auto input : inputs) {
        auto func_input =
            std::make_shared<ov::op::v0::Parameter>(input->get_element_type(), input->get_output_partial_shape(0));
        func_inputs.push_back(func_input);
    }

    auto add1 = std::make_shared<ov::op::v1::Add>(func_inputs[0], create_const_node(ov::Shape{4}));

    auto add4 = std::make_shared<ov::op::v1::Add>(func_inputs[1], func_inputs[2]);

    auto add5 = std::make_shared<ov::op::v1::Add>(add1, add4);

    auto func_output = std::make_shared<ov::op::v0::Result>(add5);

    auto func = std::make_shared<ov::Model>(ov::OutputVector({func_output}), func_inputs, "state_init_submodel");

    auto readvalue = std::make_shared<ov::intel_cpu::ReadValueWithSubgraph>(variable, func);
    for (size_t i = 0; i < inputs.size(); i++) {
        readvalue->set_input(inputs[i]->output(0), func_inputs[i]);
    }
    readvalue->set_output(func_output);
    readvalue->validate_and_infer_types();

    return readvalue;
}

TEST_F(TransformationTestsF, ReadValueWithSubgraph_2) {
    disable_rt_info_check();
    const ov::PartialShape shape{1, 2, 4};
    const ov::element::Type in_type = ov::element::f32;
    const ov::element::Type out_type = ov::element::i32;

    auto variable =
        std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, out_type, "var_id"});

    {
        auto input = std::make_shared<ov::op::v0::Parameter>(in_type, shape);
        input->set_friendly_name("input");

        auto convert = std::make_shared<ov::op::v0::Convert>(input, out_type);
        convert->set_friendly_name("convert");

        auto add1 = std::make_shared<ov::op::v1::Add>(convert, create_const_node(ov::Shape{4}));
        add1->set_friendly_name("add1");

        auto add2 = std::make_shared<ov::op::v1::Add>(convert, create_const_node(ov::Shape{4}));
        add2->set_friendly_name("add2");

        auto add3 = std::make_shared<ov::op::v1::Add>(add2, convert);
        add3->set_friendly_name("add3");

        auto add4 = std::make_shared<ov::op::v1::Add>(add2, add3);
        add4->set_friendly_name("add4");

        auto add5 = std::make_shared<ov::op::v1::Add>(add1, add4);
        add5->set_friendly_name("add5");

        auto readvalue = std::make_shared<ov::op::v6::ReadValue>(add5, variable);
        readvalue->set_friendly_name("readvalue");

        auto assign = std::make_shared<ov::op::v6::Assign>(readvalue, variable);
        assign->set_friendly_name("assign");

        auto result1 = std::make_shared<ov::op::v0::Result>(readvalue);
        result1->set_friendly_name("result1");

        auto result2 = std::make_shared<ov::op::v0::Result>(add3);
        result2->set_friendly_name("result2");

        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2},
                                            ov::SinkVector{assign},
                                            ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(in_type, shape);

        auto convert = std::make_shared<ov::op::v0::Convert>(input, out_type);

        auto add2 = std::make_shared<ov::op::v1::Add>(convert, create_const_node(ov::Shape{4}));

        auto add3 = std::make_shared<ov::op::v1::Add>(add2, convert);

        auto readvalue = constructRVWithSubGraph2({convert, add2, add3}, out_type, variable);

        auto assign = std::make_shared<ov::op::v6::Assign>(readvalue, variable);

        auto result1 = std::make_shared<ov::op::v0::Result>(readvalue);

        auto result2 = std::make_shared<ov::op::v0::Result>(add3);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2},
                                                ov::SinkVector{assign},
                                                ov::ParameterVector{input});
    }
    manager.register_pass<ov::intel_cpu::MoveReadValueInputsToSubgraph>();
}

static std::shared_ptr<ov::intel_cpu::ReadValueWithSubgraph> constructRVWithSubGraph3(
    std::shared_ptr<ov::op::v0::Parameter> input_lhs,
    std::shared_ptr<ov::op::v0::Parameter> input_rhs,
    std::shared_ptr<ov::op::util::Variable> variable) {
    auto func_input_lhs =
        std::make_shared<ov::op::v0::Parameter>(input_lhs->get_element_type(), input_lhs->get_output_partial_shape(0));
    auto func_input_rhs =
        std::make_shared<ov::op::v0::Parameter>(input_rhs->get_element_type(), input_rhs->get_output_partial_shape(0));

    auto add = std::make_shared<ov::op::v1::Add>(func_input_lhs, func_input_rhs);
    auto func_output = std::make_shared<ov::op::v0::Result>(add);

    auto func = std::make_shared<ov::Model>(ov::OutputVector({func_output}),
                                            ov::ParameterVector{func_input_lhs, func_input_rhs},
                                            "state_init_submodel_no_const");

    auto readvalue = std::make_shared<ov::intel_cpu::ReadValueWithSubgraph>(variable, func);
    readvalue->set_input(input_lhs->output(0), func_input_lhs);
    readvalue->set_input(input_rhs->output(0), func_input_rhs);
    readvalue->set_output(func_output);
    readvalue->validate_and_infer_types();

    return readvalue;
}

/***************************************************************************************************
 * Only one output of Split is used by the init graph, so Split stays in the main graph.
 *
 *         input                            input
 *           |                                |
 *         Split                            Split
 *         /   \            ->             /    \
 *      Relu   Result     ReadValueWithSubgraph  Result
 *        |                     (Relu)
 *    ReadValue                 /    \
 *     /    \               Result  Assign
 *  Result  Assign
 ***************************************************************************************************/
class ReadValueWithSubgraphSplitTest : public TransformationTestsF, public WithParamInterface<size_t> {};

TEST_P(ReadValueWithSubgraphSplitTest, OutputUsedOutside) {
    disable_rt_info_check();
    const ov::element::Type type = ov::element::f32;
    const ov::PartialShape part_shape{1, 2};
    const size_t init_port = GetParam();
    auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{part_shape, type, "var_id"});

    auto make_model = [&](bool with_subgraph) {
        auto input = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{2, 2});
        auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
        auto split = std::make_shared<ov::op::v1::Split>(input, axis, 2);

        std::shared_ptr<ov::Node> readvalue;
        if (with_subgraph) {
            auto func_input = std::make_shared<ov::op::v0::Parameter>(type, part_shape);
            auto func_output = std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v0::Relu>(func_input));
            auto func = std::make_shared<ov::Model>(ov::ResultVector{func_output},
                                                    ov::ParameterVector{func_input},
                                                    "state_init_submodel");
            auto rv_with_subgraph = std::make_shared<ov::intel_cpu::ReadValueWithSubgraph>(variable, func);
            rv_with_subgraph->set_input(split->output(init_port), func_input);
            rv_with_subgraph->set_output(func_output);
            rv_with_subgraph->validate_and_infer_types();
            readvalue = rv_with_subgraph;
        } else {
            auto relu = std::make_shared<ov::op::v0::Relu>(split->output(init_port));
            readvalue = std::make_shared<ov::op::v6::ReadValue>(relu, variable);
        }

        auto assign = std::make_shared<ov::op::v6::Assign>(readvalue, variable);
        return std::make_shared<ov::Model>(
            ov::ResultVector{std::make_shared<ov::op::v0::Result>(readvalue),
                             std::make_shared<ov::op::v0::Result>(split->output(1 - init_port))},
            ov::SinkVector{assign},
            ov::ParameterVector{input});
    };

    model = make_model(false);
    model_ref = make_model(true);
    manager.register_pass<ov::intel_cpu::MoveReadValueInputsToSubgraph>();
}

INSTANTIATE_TEST_SUITE_P(TransformationTests, ReadValueWithSubgraphSplitTest, Values(0, 1));

TEST(TransformationTests, ReadValueWithSubgraph_Serialize) {
    const ov::PartialShape shape{1, 1, 2};
    const ov::element::Type type = ov::element::f32;
    auto variable =
        std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, 1, 2}, type, "var_id"});

    auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);
    auto input_rhs = std::make_shared<ov::op::v0::Parameter>(type, shape);
    auto readvalue = constructRVWithSubGraph3(input, input_rhs, variable);
    auto assign = std::make_shared<ov::op::v6::Assign>(readvalue, variable);
    auto result = std::make_shared<ov::op::v0::Result>(readvalue);

    auto model = std::make_shared<ov::Model>(ov::ResultVector{result},
                                             ov::SinkVector{assign},
                                             ov::ParameterVector{input, input_rhs});

    std::stringstream model_ss;
    std::stringstream weights_ss;
    ASSERT_NO_THROW(ov::pass::Serialize(model_ss, weights_ss).run_on_model(model));
}
