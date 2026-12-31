// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/base/ov_subgraph.hpp"

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "utils/cpu_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/multiply.hpp"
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
                                                                InputGenerateData{0, 1, 1, iters});
                    states.front().set_state(tensor);
                    refStates.front().set_state(tensor);
                }

                validate();
            }
        }
    }

protected:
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

// Init graph starting with Softmax, which may be executed in-place with static shapes, while its input has another
// consumer.
//
//          input
//         /     \
//  [Reshape]     |
//      |         |
//   Softmax   Multiply
//      |         |
//  ReadValue...Assign
//      |
//     Add
//      |
//   Result
class InitGraphStatefulSharedInputModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        inputShapes = std::get<0>(this->GetParam());
        init_input_shapes(inputShapes);
        auto input = std::make_shared<ov::op::v0::Parameter>(netPrc, inputDynamicShapes[0]);

        // init_graph
        auto softmax = std::make_shared<ov::op::v8::Softmax>(make_softmax_input(input), 1);

        statePrc = netPrc;
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{softmax->get_output_partial_shape(0), statePrc, "var_shared_input"});

        auto read = std::make_shared<ov::op::v6::ReadValue>(softmax, variable);
        auto add = std::make_shared<ov::op::v1::Add>(read, ov::op::v0::Constant::create(netPrc, {1}, {1.0f}));
        auto multiply = std::make_shared<ov::op::v1::Multiply>(make_softmax_input(input),
                                                               ov::op::v0::Constant::create(netPrc, {1}, {3.0f}));
        auto assign = std::make_shared<ov::op::v6::Assign>(multiply, variable);
        // the state is read before it is written, even though the assigned value does not depend on it
        assign->add_control_dependency(read);
        auto res = std::make_shared<ov::op::v0::Result>(add);
        function =
            std::make_shared<ov::Model>(ov::ResultVector({res}), ov::SinkVector({assign}), ov::ParameterVector{input});
    }

    void run() override {
        InitGraphStatefulModelBase::run();
        // read the state written after the init graph was executed
        inferRequest.query_state().front().reset();
        inferRequestRef.query_state().front().reset();
        validate();
        validate();
    }

    std::vector<ov::Tensor> get_plugin_outputs() override {
        const auto& input = inputs.begin()->second;
        ov::Tensor expected(input.get_element_type(), input.get_shape());
        input.copy_to(expected);
        auto outputs = InitGraphStatefulModelBase::get_plugin_outputs();
        // the user memory is read only
        utils::compare(expected, input, 0, 0);
        return outputs;
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "Softmax", 0);
    }

    ov::Shape get_state_shape([[maybe_unused]] size_t i) override {
        return function->get_variables().front()->get_info().data_shape.to_shape();
    }

protected:
    virtual std::shared_ptr<ov::Node> make_softmax_input(const std::shared_ptr<ov::Node>& input) {
        return input;
    }
};

TEST_P(InitGraphStatefulSharedInputModel, CompareWithRefs) {
    run();
}

class InitGraphStatefulSharedInputReshapeModel : public InitGraphStatefulSharedInputModel {
protected:
    std::shared_ptr<ov::Node> make_softmax_input(const std::shared_ptr<ov::Node>& input) override {
        auto shape = ov::op::v0::Constant::create(ov::element::i64, {2}, {4, 4});
        return std::make_shared<ov::op::v1::Reshape>(input, shape, false);
    }
};

TEST_P(InitGraphStatefulSharedInputReshapeModel, CompareWithRefs) {
    run();
}

// The init graph starts with an in-place Softmax and its input is another state, which is never updated.
//
//        input
//          |
//       Multiply
//          |
//      ReadValue_a...Assign_a
//          |
//       Softmax
//          |
//      ReadValue_b
//       /     \
//     Add   Multiply
//      |       |
//   Result  Assign_b
class InitGraphStatefulSharedStateModel : public InitGraphStatefulModelBase {
public:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        inputShapes = std::get<0>(this->GetParam());
        init_input_shapes(inputShapes);
        statePrc = netPrc;
        auto input = std::make_shared<ov::op::v0::Parameter>(netPrc, inputDynamicShapes[0]);
        auto make_variable = [&](const std::string& name) {
            return std::make_shared<ov::op::util::Variable>(
                ov::op::util::VariableInfo{inputDynamicShapes[0], statePrc, name});
        };
        auto multiply = [&](const std::shared_ptr<ov::Node>& node, float value) {
            return std::make_shared<ov::op::v1::Multiply>(node, ov::op::v0::Constant::create(netPrc, {1}, {value}));
        };

        auto variable_a = make_variable("var_a");
        auto read_a = std::make_shared<ov::op::v6::ReadValue>(multiply(input, 2.0f), variable_a);
        auto assign_a = std::make_shared<ov::op::v6::Assign>(read_a, variable_a);

        auto variable_b = make_variable(reset_name);
        auto softmax = std::make_shared<ov::op::v8::Softmax>(read_a, 1);
        auto read_b = std::make_shared<ov::op::v6::ReadValue>(softmax, variable_b);
        auto assign_b = std::make_shared<ov::op::v6::Assign>(multiply(read_b, 1.5f), variable_b);

        auto add = std::make_shared<ov::op::v1::Add>(read_b, ov::op::v0::Constant::create(netPrc, {1}, {1.0f}));
        auto res = std::make_shared<ov::op::v0::Result>(add);
        function = std::make_shared<ov::Model>(ov::ResultVector({res}),
                                               ov::SinkVector({assign_a, assign_b}),
                                               ov::ParameterVector{input});
    }

    void run() override {
        prepare();
        generate_inputs(targetStaticShapes.front());
        for (size_t i = 0; i < 3; i++) {
            validate();
            // only the second state is initialized again, from the value of the first one
            for (auto* request : {&inferRequest, &inferRequestRef}) {
                for (auto&& state : request->query_state()) {
                    if (state.get_name() == reset_name) {
                        state.reset();
                    }
                }
            }
        }
    }

    void check_init_graph_node() override {
        CheckNumberOfNodesWithType(compiledModel, "Softmax", 0);
    }

    ov::Shape get_state_shape(size_t i) override {
        return inputShapes[0].second[i];
    }

private:
    const std::string reset_name = "var_b";
};

TEST_P(InitGraphStatefulSharedStateModel, CompareWithRefs) {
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

const std::vector<std::vector<InputShape>> inputShapesSharedInput = {
    {
        // Static shape: Softmax may be executed in-place
        {{2, 8}, {{2, 8}}},
    },
};

const auto testParamsSharedInput_smoke =
    ::testing::Combine(::testing::ValuesIn(inputShapesSharedInput), ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulSharedInputModel,
                         testParamsSharedInput_smoke,
                         InitGraphStatefulSharedInputModel::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulSharedInputReshapeModel,
                         testParamsSharedInput_smoke,
                         InitGraphStatefulSharedInputReshapeModel::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_StatefulInitGraph,
                         InitGraphStatefulSharedStateModel,
                         testParamsSharedInput_smoke,
                         InitGraphStatefulSharedStateModel::getTestCaseName);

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

}  // namespace
