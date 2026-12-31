// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/base/ov_subgraph.hpp"

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "utils/cpu_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/softmax.hpp"

using namespace ov::test;
using namespace CPUTestUtils;
using InitGraphStatefulModelTestParams = std::tuple<std::vector<InputShape>,  // input shapes
                                                    bool                      // ReadValue Assgin Direct pair or not
                                                    >;
class InitGraphStatefulModelBase : virtual public ov::test::SubgraphBaseTest,
                                   public testing::WithParamInterface<InitGraphStatefulModelTestParams>,
                                   public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<InitGraphStatefulModelTestParams>& obj) {
        std::ostringstream result;
        const auto& [inputShapes, directPair] = obj.param;
        result << "IS=";
        for (const auto& shape : inputShapes) {
            result << ov::test::utils::partialShape2str({shape.first}) << "_";
        }
        result << "TS=";
        for (const auto& shape : inputShapes) {
            result << "(";
            if (!shape.second.empty()) {
                for (const auto& itr : shape.second) {
                    result << ov::test::utils::vec2str(itr);
                }
            }
            result << ")";
        }
        result << "_DirectAssign=" << ov::test::utils::bool2str(directPair);
        result << ")";

        return result.str();
    }

    std::vector<ov::Tensor> calculate_refs() override {
        for (const auto& param : functionRefs->get_parameters()) {
            inferRequestRef.set_tensor(param->get_default_output(), inputs.at(matched_parameters[param]));
        }
        inferRequestRef.infer();

        auto outputs = std::vector<ov::Tensor>{};
        for (const auto& output : functionRefs->outputs()) {
            outputs.push_back(inferRequestRef.get_tensor(output));
        }

        return outputs;
    }

    std::vector<ov::Tensor> get_plugin_outputs() override {
        for (const auto& input : inputs) {
            inferRequest.set_tensor(input.first, input.second);
        }
        inferRequest.infer();
        auto outputs = std::vector<ov::Tensor>{};
        for (const auto& output : function->outputs()) {
            outputs.push_back(inferRequest.get_tensor(output));
        }
        return outputs;
    }

    void run() override {
        prepare();

        auto&& states = inferRequest.query_state();
        auto&& refStates = inferRequestRef.query_state();

        for (size_t i = 0; i < targetStaticShapes.size(); i++) {
            for (auto iters = 0; iters < 5; iters++) {
                generate_inputs(targetStaticShapes[i]);

                if (iters & 0x1) {
                    states.front().reset();
                    refStates.front().reset();
                } else {
                    // generate and set state tensors every even iteration
                    using ov::test::utils::InputGenerateData;

                    auto stateShape = get_state_shape(i);
                    auto tensor = utils::create_and_fill_tensor(statePrc,
                                                                stateShape,
                                                                InputGenerateData{1, 10, 1, iters});
                    states.front().set_state(tensor);
                    refStates.front().set_state(tensor);
                }

                validate();
            }
        }
    }

protected:
    // run() sets or resets the state before each inference, so it never reads a state written by the model
    void validate_written_state() {
        validate();

        inferRequest.reset_state();
        inferRequestRef.reset_state();
        validate();
        validate();
    }

    virtual void check_init_graph_node() = 0;

    virtual ov::Shape get_state_shape(size_t i) = 0;

    void prepare() {
        compile_model();

        inferRequest = compiledModel.create_infer_request();
        ASSERT_TRUE(inferRequest);

        check_init_graph_node();

        // ref
        functionRefs = function->clone();

        matched_parameters.clear();
        const auto& ref_params = functionRefs->get_parameters();
        const auto& params = function->get_parameters();
        for (size_t in_idx = 0; in_idx < params.size(); ++in_idx) {
            matched_parameters.insert({ref_params[in_idx], params[in_idx]});
        }

        auto compiledModelRef = core->compile_model(functionRefs, ov::test::utils::DEVICE_TEMPLATE);
        inferRequestRef = compiledModelRef.create_infer_request();
    }

    std::vector<InputShape> inputShapes;
    const ov::element::Type netPrc = ElementType::f32;
    ov::InferRequest inferRequestRef;
    ov::element::Type statePrc;
};

// ReadValue Assign direct pair
//
//             input_1   input_2
//                |        |
//              Add_1     /
//                \      /
//                 MatMul
//                   |
//   input_0     ReadValue ..........
//       \      /       \           .
//         Add_0      Assign ........
//          |
//        Result

class InitGraphStatefulModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [_inputShapes, directPair] = this->GetParam();
        inputShapes = _inputShapes;
        init_input_shapes(inputShapes);
        ov::ParameterVector input_params;
        for (auto&& shape : inputDynamicShapes) {
            input_params.push_back(std::make_shared<ov::op::v0::Parameter>(netPrc, shape));
        }

        input_params[0]->set_friendly_name("input_0");
        input_params[1]->set_friendly_name("input_1");
        input_params[2]->set_friendly_name("input_2");

        // init_graph
        auto add_1 =
            std::make_shared<ov::op::v1::Add>(input_params[1], ov::op::v0::Constant::create(netPrc, {1}, {1.0f}));
        add_1->set_friendly_name("init_graph/add_1");
        auto mm_0 = std::make_shared<ov::op::v0::MatMul>(add_1, input_params[2]);
        mm_0->set_friendly_name("init_graph/mm_0");

        const std::string variable_name("var_direct_pair");
        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{{inputDynamicShapes[1][0], inputDynamicShapes[2][1]}, statePrc, variable_name});

        auto read = std::make_shared<ov::op::v6::ReadValue>(mm_0, variable);
        std::shared_ptr<ov::Node> add_0 = std::make_shared<ov::op::v1::Add>(input_params[0], read);
        add_0->set_friendly_name("add_0");
        auto assign = std::make_shared<ov::op::v6::Assign>(directPair ? read : add_0, variable);
        auto res = std::make_shared<ov::op::v0::Result>(add_0);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), input_params);
    }

    void check_init_graph_node() override {
        // Node with friendly name "init_graph/add_1" and init_graph/mm_0 should be moved into subgraph.
        CheckNumberOfNodesWithType(compiledModel, "Add", 0);
        CheckNumberOfNodesWithType(compiledModel, "MatMul", 0);
    }

    ov::Shape get_state_shape(size_t i) override {
        ov::Shape shape{inputShapes[1].second[i][0], inputShapes[2].second[i][1]};
        if (inputShapes[1].first[0].is_dynamic()) {
            // reshape the ReadValue output memory, which shares the memory block with the init graph output,
            // between the init graph runs with the same input shapes
            shape[0] += 1;
        }
        return shape;
    }
};

TEST_P(InitGraphStatefulModel, CompareWithRefs) {
    run();
}

// The Assign input has a static shape while the Variable shape is dynamic.
//
//      input
//     /     \
//    |   ReadValue ........
//    |       |            .
//    |      Add           .
//    |       |            .
//    |     Result         .
//    |                    .
//  Multiply -- Assign .....
class StatefulStaticAssignModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        inputShapes = std::get<0>(this->GetParam());
        init_input_shapes(inputShapes);
        auto input = std::make_shared<ov::op::v0::Parameter>(netPrc, inputDynamicShapes[0]);

        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape::dynamic(2), statePrc, "var_static_assign"});

        auto read = std::make_shared<ov::op::v6::ReadValue>(input, variable);
        auto add = std::make_shared<ov::op::v1::Add>(read, ov::op::v0::Constant::create(netPrc, {1}, {1.0f}));
        auto multiply = std::make_shared<ov::op::v1::Multiply>(input, ov::op::v0::Constant::create(netPrc, {1}, {3.0f}));
        auto assign = std::make_shared<ov::op::v6::Assign>(multiply, variable);
        // the state is read before it is written, even though the assigned value doesn't depend on it
        assign->add_control_dependency(read);
        auto res = std::make_shared<ov::op::v0::Result>(add);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), ov::ParameterVector{input});
    }

    void check_init_graph_node() override {}

    ov::Shape get_state_shape(size_t i) override {
        auto shape = inputShapes[0].second[i];
        shape[0] += 1;
        return shape;
    }
};

TEST_P(StatefulStaticAssignModel, CompareWithRefs) {
    run();

    validate_written_state();
}

// Init graph ending with Softmax. Unlike Eltwise, which reads the data pointers at the execution time,
// Softmax binds its oneDNN memory objects in prepareParams() only, i.e. when the input shapes change.
//
//      input
//        |
//     Softmax
//        |
//    ReadValue ..........
//     /     \           .
//   Add    Assign .......
//    |
//  Result
class InitGraphStatefulSoftmaxModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [_inputShapes, directPair] = this->GetParam();
        inputShapes = _inputShapes;
        init_input_shapes(inputShapes);
        auto input = std::make_shared<ov::op::v0::Parameter>(netPrc, inputDynamicShapes[0]);

        // init_graph
        auto softmax = std::make_shared<ov::op::v8::Softmax>(input, 1);
        softmax->set_friendly_name("init_graph/softmax");

        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{inputDynamicShapes[0], statePrc, "var_softmax"});

        auto read = std::make_shared<ov::op::v6::ReadValue>(softmax, variable);
        std::shared_ptr<ov::Node> add =
            std::make_shared<ov::op::v1::Add>(read, ov::op::v0::Constant::create(netPrc, {1}, {1.0f}));
        auto assign = std::make_shared<ov::op::v6::Assign>(directPair ? read : add, variable);
        auto res = std::make_shared<ov::op::v0::Result>(add);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), ov::ParameterVector{input});
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "Softmax", 0);
    }

    ov::Shape get_state_shape(size_t i) override {
        auto shape = inputShapes[0].second[i];
        if (inputShapes[0].first.is_dynamic()) {
            // reshape the ReadValue output memory between the init graph runs with the same input shapes
            shape[0] += 1;
        }
        return shape;
    }
};

TEST_P(InitGraphStatefulSoftmaxModel, CompareWithRefs) {
    run();
}

// Init graph input with several consumers.
//
//      input
//     /     \
//  Multiply  |
//     \     /
//       Add
//        |
//    ReadValue ..........
//     /     \           .
//   Add    Assign .......
//    |
//  Result
class InitGraphStatefulMultiConsumerModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        // keep the eltwise nodes countable
        configuration.insert({"SNIPPETS_MODE", "DISABLE"});
        const auto& [_inputShapes, directPair] = this->GetParam();
        inputShapes = _inputShapes;
        init_input_shapes(inputShapes);
        auto input = std::make_shared<ov::op::v0::Parameter>(netPrc, inputDynamicShapes[0]);

        // init_graph
        auto multiply =
            std::make_shared<ov::op::v1::Multiply>(input, ov::op::v0::Constant::create(netPrc, {1}, {2.0f}));
        auto init = std::make_shared<ov::op::v1::Add>(multiply, input);

        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{inputDynamicShapes[0], statePrc, "var_multi_consumer"});

        auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
        std::shared_ptr<ov::Node> add =
            std::make_shared<ov::op::v1::Add>(read, ov::op::v0::Constant::create(netPrc, {1}, {1.0f}));
        auto assign = std::make_shared<ov::op::v6::Assign>(directPair ? read : add, variable);
        auto res = std::make_shared<ov::op::v0::Result>(add);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), ov::ParameterVector{input});
    }

    void check_init_graph_node() override {
        // only the Add after ReadValue is left in the outer graph
        CheckNumberOfNodesWithType(compiledModel, "Eltwise", 1);
    }

    ov::Shape get_state_shape(size_t i) override {
        auto shape = inputShapes[0].second[i];
        if (inputShapes[0].first.is_dynamic()) {
            shape[0] += 1;
        }
        return shape;
    }
};

TEST_P(InitGraphStatefulMultiConsumerModel, CompareWithRefs) {
    run();
}

// Init graph with Concat, which may be executed in-place with static shapes.
//
//   input_0  input_1
//       \     /
//        Concat
//          |
//    [MatMul(weights)]
//          |
//      ReadValue ..........
//       /     \           .
//     Add    Assign .......
//      |
//    Result
class InitGraphStatefulConcatModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [_inputShapes, directPair] = this->GetParam();
        inputShapes = _inputShapes;
        init_input_shapes(inputShapes);
        ov::ParameterVector input_params;
        for (auto&& shape : inputDynamicShapes) {
            input_params.push_back(std::make_shared<ov::op::v0::Parameter>(netPrc, shape));
        }

        // init_graph
        std::shared_ptr<ov::Node> init =
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{input_params[0], input_params[1]}, 0);
        if (withMatMul()) {
            const auto channels = static_cast<size_t>(inputDynamicShapes[0][1].get_length());
            auto weights = ov::test::utils::make_constant(netPrc,
                                                          ov::Shape{channels, channels},
                                                          ov::test::utils::InputGenerateData(0, 1));
            init = std::make_shared<ov::op::v0::MatMul>(init, weights);
        }

        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{init->get_output_partial_shape(0), statePrc, "var_concat"});

        auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
        std::shared_ptr<ov::Node> add =
            std::make_shared<ov::op::v1::Add>(read, ov::op::v0::Constant::create(netPrc, {1}, {1.0f}));
        auto assign = std::make_shared<ov::op::v6::Assign>(directPair ? read : add, variable);
        auto res = std::make_shared<ov::op::v0::Result>(add);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), input_params);
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "Concatenation", 0);
    }

    ov::Shape get_state_shape(size_t i) override {
        auto shape = inputShapes[0].second[i];
        shape[0] += inputShapes[1].second[i][0];
        return shape;
    }

protected:
    virtual bool withMatMul() const {
        return false;
    }
};

TEST_P(InitGraphStatefulConcatModel, CompareWithRefs) {
    run();
}

class InitGraphStatefulConcatMatMulModel : public InitGraphStatefulConcatModel {
protected:
    bool withMatMul() const override {
        return true;
    }

    void check_init_graph_node() override {
        InitGraphStatefulConcatModel::check_init_graph_node();
        CheckNumberOfNodesWithType(compiledModel, "FullyConnected", 0);
    }
};

TEST_P(InitGraphStatefulConcatMatMulModel, CompareWithRefs) {
    run();
}

// ReadValue consumed by a Concat with dynamic shapes, which requests the ReadValue memory descriptor before it is
// defined.
//
//   input_0  input_1
//      |        |
//      |     Multiply
//      |        |
//      |    ReadValue ..........
//       \      /               .
//        Concat                .
//        /    \                .
//    Result  Assign ............
class InitGraphStatefulConcatConsumerModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({"SNIPPETS_MODE", "DISABLE"});
        inputShapes = std::get<0>(this->GetParam());
        init_input_shapes(inputShapes);
        ov::ParameterVector input_params;
        for (auto&& shape : inputDynamicShapes) {
            input_params.push_back(std::make_shared<ov::op::v0::Parameter>(netPrc, shape));
        }

        // init_graph
        auto init =
            std::make_shared<ov::op::v1::Multiply>(input_params[1], ov::op::v0::Constant::create(netPrc, {1}, {2.0f}));

        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{inputDynamicShapes[1], statePrc, "var_concat_consumer"});

        auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{read, input_params[0]}, 1);
        auto assign = std::make_shared<ov::op::v6::Assign>(concat, variable);
        auto res = std::make_shared<ov::op::v0::Result>(concat);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), input_params);
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "Eltwise", 0);
    }

    ov::Shape get_state_shape(size_t i) override {
        auto shape = inputShapes[1].second[i];
        shape[1] += 1;
        return shape;
    }
};

TEST_P(InitGraphStatefulConcatConsumerModel, CompareWithRefs) {
    run();
}

// ReadValueWithSubgraph have different precision.
//
//         input[fp32]
//            |
//       Convert[fp32->fp16]
//            |
//        ReadValue ..........
//       /       \           .
//     Add      Assign .......
//      |
//    Result
class InitGraphStatefulDiffPrimitiveModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;

        configuration.insert({"SNIPPETS_MODE", "DISABLE"});

        std::tie(inputShapes, directPair) = this->GetParam();

        init_input_shapes(inputShapes);
        ov::ParameterVector input_params;
        for (auto&& shape : inputDynamicShapes) {
            input_params.push_back(std::make_shared<ov::op::v0::Parameter>(netPrc, shape));
        }

        input_params[0]->set_friendly_name("input");

        // init_graph
        auto convert = std::make_shared<ov::op::v0::Convert>(input_params[0], ov::element::f16);
        convert->set_friendly_name("init_graph/convert");

        const std::string variable_name("var_diff_precison");
        statePrc = ov::element::f16;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{{inputDynamicShapes[0]}, statePrc, variable_name});

        auto readvalue = std::make_shared<ov::op::v6::ReadValue>(convert, variable);

        std::shared_ptr<ov::Node> add =
            std::make_shared<ov::op::v1::Add>(readvalue, ov::op::v0::Constant::create(ov::element::f16, {1}, {1.0f}));

        auto assign = std::make_shared<ov::op::v6::Assign>(directPair ? readvalue : add, variable);

        auto res = std::make_shared<ov::op::v0::Result>(add);

        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), input_params);
    }

    void check_init_graph_node() override {
#if defined(OPENVINO_ARCH_ARM64)
        // Convert node is fused into Eltwise on arm platforms
        if (directPair) {
            CheckNumberOfNodesWithType(compiledModel, "Convert", 0);
        } else {
            CheckNumberOfNodesWithType(compiledModel, "Convert", 1);
        }
#else
        CheckNumberOfNodesWithType(compiledModel, "Convert", 1);
#endif
    }

    ov::Shape get_state_shape(size_t i) override {
        return inputShapes[0].second[i];
    }

private:
    bool directPair;
};

TEST_P(InitGraphStatefulDiffPrimitiveModel, CompareWithRefs) {
    run();
}

// ReadValueWithSubgraph connected with FakeConverts.
// Note that the other parent branch is ommited for MatMul_2
// and MatMul_3 to improve readability of the graph. They have
// the same pattern as MatMul_1.
//
//                         Input
//                           |
//       Convert_1      Multiply_0
//            |              |
//      Multiply_1    FakeConvert_1
//             \     /       |
//            MatMul_1       |
//                |          |
//          ReadValue        |
//          /     |          |
//    Assign  FakeConvert_2  |
//                |          |
//              MatMul_2  MatMul_3
//                   \     /
//                     Add
//                      |
//                    Result
//
class InitGraphStatefulModelFakeConvert : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;

        std::tie(inputShapes, directPair) = this->GetParam();

#if defined(OPENVINO_ARCH_X86_64)
        configuration.insert(ov::hint::inference_precision(ov::element::bf16));
#endif

        // Input
        init_input_shapes(inputShapes);
        ov::ParameterVector input_params;
        for (auto&& shape : inputDynamicShapes) {
            input_params.push_back(std::make_shared<ov::op::v0::Parameter>(netPrc, shape));
        }

        // Multiply_0
        const ov::Shape mul_shape = {targetStaticShapes[0][0][-1]};
        const auto mul_0 = std::make_shared<ov::op::v1::Multiply>(input_params[0],
            ov::test::utils::make_constant(netPrc, mul_shape, ov::test::utils::InputGenerateData(0, 1)));

        // FakeConvert_1
        const ov::Shape scale_shape = {1}, shift_shape = {1};
        const auto fake_convert_1 = std::make_shared<ov::op::v13::FakeConvert>(mul_0,
            ov::test::utils::make_constant(netPrc, scale_shape, ov::test::utils::InputGenerateData(0, 1)),
            ov::test::utils::make_constant(netPrc, shift_shape, ov::test::utils::InputGenerateData(0, 1)),
            ov::element::f8e4m3);

        // Convert_1
        const ov::Shape convert_shape = {targetStaticShapes[0][0][-1], 1};
        auto convert_1 = std::make_shared<ov::op::v0::Convert>(
            ov::test::utils::make_constant(ov::element::f8e4m3, convert_shape, ov::test::utils::InputGenerateData(0, 1)), netPrc);

        // Multiply_1
        const auto mul_1 = std::make_shared<ov::op::v1::Multiply>(convert_1,
            ov::test::utils::make_constant(netPrc, mul_shape, ov::test::utils::InputGenerateData(0, 1)));

        // MatMul_1
        auto matmul_1 = std::make_shared<ov::op::v0::MatMul>(fake_convert_1, mul_1);

        // ReadValue
        statePrc = ov::element::f32;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{inputDynamicShapes[0], statePrc, "var"});
        auto readvalue = std::make_shared<ov::op::v6::ReadValue>(matmul_1, variable);

        // FakeConvert_2
        std::shared_ptr<ov::Node> fake_convert_2 = std::make_shared<ov::op::v13::FakeConvert>(readvalue,
            ov::test::utils::make_constant(netPrc, scale_shape, ov::test::utils::InputGenerateData(0, 1)),
            ov::test::utils::make_constant(netPrc, shift_shape, ov::test::utils::InputGenerateData(0, 1)),
            ov::element::f8e4m3);

        // Assign
        auto assign = std::make_shared<ov::op::v6::Assign>(directPair ? readvalue : fake_convert_2, variable);

        // Convert_2
        auto convert_2 = std::make_shared<ov::op::v0::Convert>(
            ov::test::utils::make_constant(ov::element::f8e4m3, convert_shape, ov::test::utils::InputGenerateData(0, 1)), netPrc);

        // Multiply_2
        const auto mul_2 = std::make_shared<ov::op::v1::Multiply>(convert_2,
            ov::test::utils::make_constant(netPrc, mul_shape, ov::test::utils::InputGenerateData(0, 1)));

        // MatMul_2
        auto matmul_2 = std::make_shared<ov::op::v0::MatMul>(fake_convert_2, mul_2);

        // Convert_3
        auto convert_3 = std::make_shared<ov::op::v0::Convert>(
            ov::test::utils::make_constant(ov::element::f8e4m3, convert_shape, ov::test::utils::InputGenerateData(0, 1)), netPrc);

        // Multiply_3
        const auto mul_3 = std::make_shared<ov::op::v1::Multiply>(convert_3,
            ov::test::utils::make_constant(netPrc, mul_shape, ov::test::utils::InputGenerateData(0, 1)));

        // MatMul_3
        auto matmul_3 = std::make_shared<ov::op::v0::MatMul>(fake_convert_1, mul_3);

        // Add
        auto add = std::make_shared<ov::op::v1::Add>(matmul_2, matmul_3);

        // Result
        auto result = std::make_shared<ov::op::v0::Result>(add);

        function = std::make_shared<ov::Model>(ov::ResultVector({result}), ov::SinkVector({assign}), input_params);
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "FakeConvert", 0);
        CheckNumberOfNodesWithType(compiledModel, "FullyConnected", 2);
    }

    ov::Shape get_state_shape(size_t i) override {
        return inputShapes[0].second[i];
    }

private:
    bool directPair;
};

TEST_P(InitGraphStatefulModelFakeConvert, CompareWithRefs) {
    run();
}

// The output shape of the init graph is more specific than the Variable shape.
//
//    input_0    init graph
//       |           |
//       |       ReadValue ..........
//        \         /               .
//          Concat                  .
//         /      \                 .
//     Result    Assign .............
class InitGraphStatefulWideVariableModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [_inputShapes, directPair] = this->GetParam();
        inputShapes = _inputShapes;
        init_input_shapes(inputShapes);
        ov::ParameterVector input_params;
        for (auto&& shape : inputDynamicShapes) {
            input_params.push_back(std::make_shared<ov::op::v0::Parameter>(netPrc, shape));
        }

        const auto init = makeInitGraph(input_params);

        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{{-1, -1, channels}, statePrc, "var_wide"});

        auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{read, input_params[0]}, 1);
        const std::shared_ptr<ov::Node> assigned = directPair ? read : makeAssigned(input_params, concat);
        auto assign = std::make_shared<ov::op::v6::Assign>(assigned, variable);
        // the state is read before it is written, even when the assigned value doesn't depend on it
        assign->add_control_dependency(read);
        auto res = std::make_shared<ov::op::v0::Result>(concat);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), input_params);
    }

    ov::Shape get_state_shape(size_t i) override {
        return {inputShapes[0].second[i][0], 3, channels};
    }

protected:
    virtual std::shared_ptr<ov::Node> makeInitGraph(const ov::ParameterVector& params) const = 0;

    virtual std::shared_ptr<ov::Node> makeAssigned(const ov::ParameterVector&,
                                                   const std::shared_ptr<ov::Node>& concat) const {
        return concat;
    }

    static constexpr size_t channels = 8;
};

// The init graph output shape is [?,0,8]
class InitGraphStatefulFromEmptyModel : public InitGraphStatefulWideVariableModel {
protected:
    std::shared_ptr<ov::Node> makeInitGraph(const ov::ParameterVector& params) const override {
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(params[0]);
        auto batch = std::make_shared<ov::op::v8::Gather>(shape_of,
                                                          ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                                                          ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        auto dims = ov::op::v0::Constant::create(ov::element::i64, {2}, {size_t{0}, channels});
        auto shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch, dims}, 0);
        return std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(netPrc, {}, {0.0f}), shape);
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "Broadcast", 0);
    }
};

TEST_P(InitGraphStatefulFromEmptyModel, CompareWithRefs) {
    run();

    validate_written_state();
}

// The init graph output has a static dimension that is dynamic in the Variable
class InitGraphStatefulFromNarrowModel : public InitGraphStatefulWideVariableModel {
protected:
    std::shared_ptr<ov::Node> makeInitGraph(const ov::ParameterVector& params) const override {
        auto weights = ov::test::utils::make_constant(netPrc,
                                                      ov::Shape{channels, channels},
                                                      ov::test::utils::InputGenerateData(1, 10));
        return std::make_shared<ov::op::v0::MatMul>(params[1], weights);
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "FullyConnected", 0);
    }
};

TEST_P(InitGraphStatefulFromNarrowModel, CompareWithRefs) {
    run();

    validate_written_state();
}

// The shapes of the init graph output and of the Assign input are static
class InitGraphStatefulStaticAssignModel : public InitGraphStatefulFromNarrowModel {
protected:
    std::shared_ptr<ov::Node> makeAssigned(const ov::ParameterVector& params,
                                           const std::shared_ptr<ov::Node>&) const override {
        return std::make_shared<ov::op::v1::Multiply>(params[1], ov::op::v0::Constant::create(netPrc, {1}, {3.0f}));
    }
};

TEST_P(InitGraphStatefulStaticAssignModel, CompareWithRefs) {
    run();

    validate_written_state();
}

namespace {
const std::vector<std::vector<InputShape>> inputShapes = {
    {
        // Dynamic shape.
        {{1, -1}, {{1, 2}, {1, 2}, {1, 1}}},
        {{-1, -1}, {{2, 3}, {2, 10}, {2, 1}}},
        {{-1, 2}, {{3, 2}, {10, 2}, {1, 2}}},
    },
    {
        // Static shape.
        {{1, 1}, {{1, 1}}},
        {{4, 2}, {{4, 2}}},
        {{2, 10}, {{2, 10}}},
    }
};

const std::vector<bool> readValueAssginDirectPair = {true, false};

const auto testParams_smoke = ::testing::Combine(
    ::testing::ValuesIn(inputShapes),
    ::testing::ValuesIn(readValueAssginDirectPair));

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulModel,
                         testParams_smoke,
                         InitGraphStatefulModel::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesStaticAssign = {
    {
        {{2, 8}, {{2, 8}}},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         StatefulStaticAssignModel,
                         ::testing::Combine(::testing::ValuesIn(inputShapesStaticAssign), ::testing::Values(false)),
                         StatefulStaticAssignModel::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesSoftmax = {
    {
        // Dynamic shape: a state of another shape reshapes the ReadValue output memory
        {{-1, -1}, {{2, 8}, {3, 8}, {2, 8}}},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulSoftmaxModel,
                         ::testing::Combine(::testing::ValuesIn(inputShapesSoftmax),
                                            ::testing::ValuesIn(readValueAssginDirectPair)),
                         InitGraphStatefulSoftmaxModel::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesMultiConsumer = {
    {
        // Dynamic shape: the init graph input memory is redefined at runtime
        {{-1, -1}, {{2, 8}, {3, 8}, {2, 8}}},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulMultiConsumerModel,
                         ::testing::Combine(::testing::ValuesIn(inputShapesMultiConsumer),
                                            ::testing::ValuesIn(readValueAssginDirectPair)),
                         InitGraphStatefulMultiConsumerModel::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesConcat = {
    {
        // Static shape: Concat may be executed in-place
        {{2, 8}, {{2, 8}}},
        {{3, 8}, {{3, 8}}},
    },
};

const auto testParamsConcat_smoke =
    ::testing::Combine(::testing::ValuesIn(inputShapesConcat), ::testing::ValuesIn(readValueAssginDirectPair));

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulConcatModel,
                         testParamsConcat_smoke,
                         InitGraphStatefulConcatModel::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulConcatMatMulModel,
                         testParamsConcat_smoke,
                         InitGraphStatefulConcatMatMulModel::getTestCaseName);


const std::vector<std::vector<InputShape>> inputShapesConcatConsumer = {
    {
        {{-1, -1, 8}, {{1, 10, 8}, {1, 1, 8}, {2, 4, 8}}},
        {{-1, -1, 8}, {{1, 2, 8}, {1, 5, 8}, {2, 3, 8}}},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulConcatConsumerModel,
                         ::testing::Combine(::testing::ValuesIn(inputShapesConcatConsumer), ::testing::Values(false)),
                         InitGraphStatefulConcatConsumerModel::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesDiffPrecision = {
    {
        // Dynamic shape.
        {{1, -1}, {{1, 10}, {1, 1}}},
    },
    {
        // Static shape.
        {{1, 1}, {{1, 1}}},
    }
};

const auto testParamsDiffPrecision_smoke = ::testing::Combine(
    ::testing::ValuesIn(inputShapesDiffPrecision),
    ::testing::ValuesIn(readValueAssginDirectPair));

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulDiffPrimitiveModel,
                         testParamsDiffPrecision_smoke,
                         InitGraphStatefulDiffPrimitiveModel::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesFakeConvert = {
    {
        // Dynamic shape.
        {{-1, -1}, {{1, 10}, {2, 10}}},
    },
    {
        // Static shape.
        {{2, 10}, {{2, 10}}},
    }
};

const auto testParamsFakeConvert_smoke = ::testing::Combine(
    ::testing::ValuesIn(inputShapesFakeConvert),
    ::testing::ValuesIn(readValueAssginDirectPair));

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulModelFakeConvert,
                         testParamsFakeConvert_smoke,
                         InitGraphStatefulModelFakeConvert::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesFromEmpty = {
    {
        {{-1, -1, 8}, {{1, 10, 8}, {1, 1, 8}, {2, 4, 8}}},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulFromEmptyModel,
                         ::testing::Combine(::testing::ValuesIn(inputShapesFromEmpty),
                                            ::testing::ValuesIn(readValueAssginDirectPair)),
                         InitGraphStatefulFromEmptyModel::getTestCaseName);

const std::vector<std::vector<InputShape>> inputShapesFromNarrow = {
    {
        // Static init graph shape.
        {{1, -1, 8}, {{1, 10, 8}, {1, 1, 8}}},
        {{1, 2, 8}, {{1, 2, 8}, {1, 2, 8}}},
    },
    {
        // Dynamic init graph shape.
        {{-1, -1, 8}, {{1, 10, 8}, {2, 4, 8}}},
        {{-1, 2, 8}, {{1, 2, 8}, {2, 2, 8}}},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulFromNarrowModel,
                         ::testing::Combine(::testing::ValuesIn(inputShapesFromNarrow),
                                            ::testing::ValuesIn(readValueAssginDirectPair)),
                         InitGraphStatefulFromNarrowModel::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulStaticAssignModel,
                         ::testing::Combine(::testing::Values(inputShapesFromNarrow.front()), ::testing::Values(false)),
                         InitGraphStatefulStaticAssignModel::getTestCaseName);

}  // namespace
