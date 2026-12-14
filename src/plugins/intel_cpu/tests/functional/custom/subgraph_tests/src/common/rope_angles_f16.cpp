// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/einsum.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/precision_support.h"

namespace ov::test {

// Rotary embedding whose cos/sin tables are built at run time from integer positions, as in LLM and encoder
// exports, or from float positions. Under f16 (bf16) inference the angle chain must stay f32 (positions beyond 2048
// (256) are not exact), while the rotation of q keeps the inference precision. Under bf16 the model ends with a MatMul,
// which the CPU plugin executes in bf16, so that the rotation is not part of the graph tail kept in f32.
enum class RopeAngleOp {
    MatMulTranspose,
    Multiply,
    LongRope,  // Phi-3 LongRoPE: 1 / (factors * base powers), long or short factors selected from the sequence length
    LongRopeCompressed,  // LongRope with f16 Constants decompressed to f32, as ovc compresses the IR by default
    FloatPositions,      // f32 positions with a fractional part (e.g. Flux grids, diffusion timesteps)
    Einsum,              // torch.einsum("i,j->ij", positions, inv_freq), decomposed by EinsumDecomposition
    BroadcastV3,         // positions behind a v3 Broadcast (ModernBERT), converted by ConvertBroadcast3
};

using RopeAnglesF16Params = std::tuple<RopeAngleOp,         // angle operation
                                       InputShape,          // position_ids shape
                                       ov::element::Type>;  // inference precision

class RopeAnglesF16CPUTest : public testing::WithParamInterface<RopeAnglesF16Params>, public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RopeAnglesF16Params>& obj) {
        const auto& [angle_op, shape, precision] = obj.param;
        std::ostringstream result;
        const char* ops[] = {"MatMulTranspose",
                             "Multiply",
                             "LongRope",
                             "LongRopeCompressed",
                             "FloatPositions",
                             "Einsum",
                             "BroadcastV3"};
        result << ops[static_cast<int>(angle_op)] << "_" << precision << "_";
        result << "IS=" << ov::test::utils::partialShape2str({shape.first}) << "_TS=";
        for (const auto& item : shape.second) {
            result << ov::test::utils::vec2str(item) << "_";
        }
        return result.str();
    }

protected:
    static constexpr size_t HEADS = 2;
    static constexpr size_t HALF_DIM = 32;
    static constexpr int64_t FIRST_POSITION = 8192;

    void SetUp() override {
        const auto& [angle_op, positions_shape, precision] = GetParam();
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), precision});
        // From position 8192, the f16 (bf16) step is 8 (64): the positions, hence the angles, are off by up to 4 (32)
        // times inv_freq rad, i.e. O(1) errors on cos/sin for the high frequencies. With f32 angles, |q| <= 1 and
        // |cos|, |sin| <= 1, the rotation rounds q, cos/sin, each product and the sum by a relative 2^-11 (2^-8): the
        // error stays under 2 * 3 * 2^-11 + 2 * 2^-11 = 4e-3 (2 * 3 * 2^-8 + 2 * 2^-8 = 3.1e-2; the identity MatMul
        // reads the rotation already rounded to bf16).
        abs_threshold = precision == ov::element::bf16 ? 5e-2 : 2e-2;

        const auto& length = positions_shape.first[1];
        InputShape q_shape{ov::PartialShape{1, static_cast<int64_t>(HEADS), length, 2 * HALF_DIM}, {}};
        for (const auto& shape : positions_shape.second) {
            q_shape.second.push_back(ov::Shape{1, HEADS, shape[1], 2 * HALF_DIM});
        }
        init_input_shapes({positions_shape, q_shape});

        const auto positions_type = angle_op == RopeAngleOp::FloatPositions ? ov::element::f32 : ov::element::i64;
        auto position_ids = std::make_shared<ov::op::v0::Parameter>(positions_type, inputDynamicShapes[0]);
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[1]);

        std::vector<float> inv_freq(HALF_DIM);
        for (size_t i = 0; i < HALF_DIM; i++) {
            inv_freq[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(2 * HALF_DIM));
        }
        std::shared_ptr<ov::Node> angles;
        if (angle_op == RopeAngleOp::Einsum) {
            angles = std::make_shared<ov::op::v7::Einsum>(
                ov::OutputVector{std::make_shared<ov::op::v0::Convert>(position_ids, ov::element::f32),
                                 utils::make_constant(ov::element::f32, ov::Shape{HALF_DIM}, inv_freq)},
                "bi,j->bij");
        } else if (angle_op == RopeAngleOp::BroadcastV3) {
            auto positions = std::make_shared<ov::op::v0::Convert>(
                std::make_shared<ov::op::v0::Unsqueeze>(
                    position_ids,
                    utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1})),
                ov::element::f32);
            auto broadcast = std::make_shared<ov::op::v3::Broadcast>(
                positions,
                utils::make_constant(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 1, 1}),
                ov::op::BroadcastType::BIDIRECTIONAL);
            angles = std::make_shared<ov::op::v1::Multiply>(
                broadcast,
                utils::make_constant(ov::element::f32, ov::Shape{1, 1, HALF_DIM}, inv_freq));
        } else if (angle_op == RopeAngleOp::MatMulTranspose) {
            auto positions = std::make_shared<ov::op::v0::Unsqueeze>(
                position_ids,
                utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}));
            auto converted = std::make_shared<ov::op::v0::Convert>(positions, ov::element::f32);
            auto freq = utils::make_constant(ov::element::f32, ov::Shape{1, HALF_DIM, 1}, inv_freq);
            auto matmul = std::make_shared<ov::op::v0::MatMul>(freq, converted);
            angles = std::make_shared<ov::op::v1::Transpose>(
                matmul,
                utils::make_constant(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1}));
        } else {
            auto positions = std::make_shared<ov::op::v0::Unsqueeze>(
                position_ids,
                utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}));
            std::shared_ptr<ov::Node> converted = positions;
            if (angle_op != RopeAngleOp::FloatPositions) {
                converted = std::make_shared<ov::op::v0::Convert>(positions, ov::element::f32);
            }
            std::shared_ptr<ov::Node> freq =
                utils::make_constant(ov::element::f32, ov::Shape{1, 1, HALF_DIM}, inv_freq);
            if (angle_op == RopeAngleOp::LongRope || angle_op == RopeAngleOp::LongRopeCompressed) {
                // a regular local: C++17 does not allow a lambda to capture a structured binding
                const bool compressed = angle_op == RopeAngleOp::LongRopeCompressed;
                const auto factor_constant =
                    [compressed](const std::vector<float>& values) -> std::shared_ptr<ov::Node> {
                    if (compressed) {
                        return std::make_shared<ov::op::v0::Convert>(
                            utils::make_constant(ov::element::f16, ov::Shape{HALF_DIM}, values),
                            ov::element::f32);
                    }
                    return utils::make_constant(ov::element::f32, ov::Shape{HALF_DIM}, values);
                };
                // factors not exact in f16, so that f16 frequencies give O(1) angle errors at these positions
                std::vector<float> long_factors(HALF_DIM), short_factors(HALF_DIM), base_powers(HALF_DIM);
                for (size_t i = 0; i < HALF_DIM; i++) {
                    long_factors[i] = 1.0f + 0.0137f * static_cast<float>(i);
                    short_factors[i] = 1.0f + 0.0031f * static_cast<float>(i);
                    base_powers[i] = 1.0f / inv_freq[i];
                }
                auto sequence_length = std::make_shared<ov::op::v8::Gather>(
                    std::make_shared<ov::op::v3::ShapeOf>(position_ids),
                    utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
                    utils::make_constant(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
                auto is_long = std::make_shared<ov::op::v1::Greater>(
                    sequence_length,
                    utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{32}));
                auto factors = std::make_shared<ov::op::v1::Select>(is_long,
                                                                    factor_constant(long_factors),
                                                                    factor_constant(short_factors));
                auto scaled = std::make_shared<ov::op::v1::Multiply>(factors, factor_constant(base_powers));
                auto inverse = std::make_shared<ov::op::v1::Divide>(
                    utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{1.0f}),
                    scaled);
                freq = std::make_shared<ov::op::v0::Unsqueeze>(
                    inverse,
                    utils::make_constant(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, 1}));
            }
            angles = std::make_shared<ov::op::v1::Multiply>(converted, freq);
        }
        angles->set_friendly_name("rope_angles");
        auto table = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{angles, angles}, -1);
        table->set_friendly_name("rope_table");
        auto head_axis = utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
        auto cos = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Cos>(table), head_axis);
        auto sin = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Sin>(table), head_axis);

        // q * cos + rotate_half(q) * sin
        auto halves = std::make_shared<ov::op::v1::Split>(
            q,
            utils::make_constant(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
            2);
        auto rotated_half = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{std::make_shared<ov::op::v0::Negative>(halves->output(1)), halves->output(0)},
            -1);
        rotated_half->set_friendly_name("rope_rotate_half");
        std::shared_ptr<ov::Node> rotated =
            std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(q, cos),
                                              std::make_shared<ov::op::v1::Multiply>(rotated_half, sin));
        if (precision == ov::element::bf16) {
            std::vector<float> identity(4 * HALF_DIM * HALF_DIM, 0.0f);
            for (size_t i = 0; i < 2 * HALF_DIM; i++) {
                identity[i * 2 * HALF_DIM + i] = 1.0f;
            }
            rotated = std::make_shared<ov::op::v0::MatMul>(
                rotated,
                utils::make_constant(ov::element::f32, ov::Shape{2 * HALF_DIM, 2 * HALF_DIM}, identity));
        }
        function = std::make_shared<ov::Model>(ov::OutputVector{rotated},
                                               ov::ParameterVector{position_ids, q},
                                               "RopeAnglesF16");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        ov::Tensor positions(model_inputs[0].get_element_type(), targetInputStaticShapes[0]);
        for (size_t i = 0; i < positions.get_size(); i++) {
            if (positions.get_element_type() == ov::element::f32) {
                // not exact in f16, whose step is 8 at these positions
                positions.data<float>()[i] = static_cast<float>(FIRST_POSITION + static_cast<int64_t>(i)) + 0.375f;
            } else {
                positions.data<int64_t>()[i] = FIRST_POSITION + static_cast<int64_t>(i);
            }
        }
        inputs.insert({model_inputs[0].get_node_shared_ptr(), positions});
        utils::InputGenerateData q_data(-1, 2, 1000);
        inputs.insert({model_inputs[1].get_node_shared_ptr(),
                       utils::create_and_fill_tensor(ov::element::f32, targetInputStaticShapes[1], q_data)});
    }

    // The accuracy check covers the f32 angles. Under f16, check also that their f32 does not spread into the rotation
    // of q. Under bf16, check that the table and the angle operation, when it is not fused away, stay f32; the
    // precision of the rotation is not checked there: for a MatMul fed by a Convert of integers (MatMulTranspose),
    // Graph::EnforceInferencePrecision keeps the whole subgraph down to the next MatMul in f32 on its own.
    void validate() override {
        SubgraphBaseTest::validate();
        const bool bf16 = std::get<2>(GetParam()) == ov::element::bf16;
        const std::string checked = bf16 ? "rope_table" : "rope_rotate_half";
        bool found = false;
        for (const auto& node : compiledModel.get_runtime_model()->get_ordered_ops()) {
            const auto& rt_info = node->get_rt_info();
            const auto precision = rt_info.at(ov::exec_model_info::OUTPUT_PRECISIONS).as<std::string>();
            std::stringstream names(rt_info.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>());
            for (std::string name; std::getline(names, name, ',');) {
                if (name == checked) {
                    found = true;
                    EXPECT_EQ(precision, bf16 ? "f32" : "f16") << name;
                } else if (bf16 && name == "rope_angles") {
                    EXPECT_EQ(precision, "f32") << name;
                }
            }
        }
        EXPECT_TRUE(found);
    }
};

TEST_P(RopeAnglesF16CPUTest, CompareWithRefs) {
    const auto& precision = std::get<2>(GetParam());
    if (!ov::intel_cpu::hasHardwareSupport(precision)) {
        GTEST_SKIP() << precision << " inference precision is not supported on this platform";
    }
    run();
}

namespace {

const std::vector<InputShape> positions_shapes = {
    {{1, 64}, {{1, 64}}},
    {{1, -1}, {{1, 64}, {1, 17}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_RopeAnglesF16_CPU,
                         RopeAnglesF16CPUTest,
                         ::testing::Combine(::testing::Values(RopeAngleOp::MatMulTranspose,
                                                              RopeAngleOp::Multiply,
                                                              RopeAngleOp::LongRope,
                                                              RopeAngleOp::LongRopeCompressed,
                                                              RopeAngleOp::FloatPositions,
                                                              RopeAngleOp::Einsum,
                                                              RopeAngleOp::BroadcastV3),
                                            ::testing::ValuesIn(positions_shapes),
                                            ::testing::Values(ov::element::f16, ov::element::bf16)),
                         RopeAnglesF16CPUTest::getTestCaseName);

}  // namespace

// Float positions held in a state, as in stateful decoders: ReadValue(initializer from a model input) -> angles ->
// Sin/Cos -> rotation of q, and Assign(ReadValue + 1). The state is written by the initializer at the first inference
// after a reset and by the Assign at the next ones: under f16 (bf16), each write would round the positions (from 8192,
// the f16 step is 8 and the bf16 step 64), so the state, its initializer and its update must stay f32 with the angles.
class RopeAnglesF16StatefulCPUTest : public testing::WithParamInterface<ov::element::Type>, public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ov::element::Type>& obj) {
        std::ostringstream result;
        result << obj.param;
        return result.str();
    }

protected:
    static constexpr size_t HEADS = 2;
    static constexpr size_t HALF_DIM = 32;
    static constexpr size_t LENGTH = 16;
    static constexpr int64_t FIRST_POSITION = 8192;
    static constexpr size_t INFERENCES = 3;

    void SetUp() override {
        const auto precision = GetParam();
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), precision});
        // as in RopeAnglesF16CPUTest
        abs_threshold = precision == ov::element::bf16 ? 5e-2 : 2e-2;
        init_input_shapes({InputShape{{1, LENGTH}, {{1, LENGTH}}},
                           InputShape{{1, HEADS, LENGTH, 2 * HALF_DIM}, {{1, HEADS, LENGTH, 2 * HALF_DIM}}}});
        auto start = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[1]);
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{inputDynamicShapes[0], ov::element::f32, "rope_positions"});
        auto positions = std::make_shared<ov::op::v6::ReadValue>(start, variable);
        auto next = std::make_shared<ov::op::v1::Add>(
            positions,
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{1.0f}));
        auto assign = std::make_shared<ov::op::v6::Assign>(next, variable);

        std::vector<float> inv_freq(HALF_DIM);
        for (size_t i = 0; i < HALF_DIM; i++) {
            inv_freq[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(2 * HALF_DIM));
        }
        auto angles = std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v0::Unsqueeze>(
                positions,
                utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1})),
            utils::make_constant(ov::element::f32, ov::Shape{1, 1, HALF_DIM}, inv_freq));
        auto table = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{angles, angles}, -1);
        auto head_axis = utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
        auto cos = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Cos>(table), head_axis);
        auto sin = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Sin>(table), head_axis);
        std::shared_ptr<ov::Node> rotated =
            std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(q, cos),
                                              std::make_shared<ov::op::v1::Multiply>(q, sin));
        if (precision == ov::element::bf16) {
            // as in RopeAnglesF16CPUTest: the rotation is not part of the graph tail kept in f32
            std::vector<float> identity(4 * HALF_DIM * HALF_DIM, 0.0f);
            for (size_t i = 0; i < 2 * HALF_DIM; i++) {
                identity[i * 2 * HALF_DIM + i] = 1.0f;
            }
            rotated = std::make_shared<ov::op::v0::MatMul>(
                rotated,
                utils::make_constant(ov::element::f32, ov::Shape{2 * HALF_DIM, 2 * HALF_DIM}, identity));
        }
        function = std::make_shared<ov::Model>(ov::OutputVector{rotated},
                                               ov::SinkVector{assign},
                                               ov::ParameterVector{start, q},
                                               "RopeAnglesF16Stateful");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        ov::Tensor start(ov::element::f32, targetInputStaticShapes[0]);
        for (size_t i = 0; i < start.get_size(); i++) {
            // not exact in f16, whose step is 8 at these positions
            start.data<float>()[i] = static_cast<float>(FIRST_POSITION + static_cast<int64_t>(i)) + 0.375f;
        }
        inputs.insert({model_inputs[0].get_node_shared_ptr(), start});
        utils::InputGenerateData q_data(-1, 2, 1000);
        inputs.insert({model_inputs[1].get_node_shared_ptr(),
                       utils::create_and_fill_tensor(ov::element::f32, targetInputStaticShapes[1], q_data)});
    }

    // After a reset, INFERENCES inferences with the same inputs, all the outputs compared with the reference plugin at
    // each one: the first reads the initializer, the next ones the positions written by the Assign
    void run() override {
        compile_model();
        inferRequest = compiledModel.create_infer_request();
        functionRefs = function->clone();
        auto reference_request = core->compile_model(functionRefs, utils::DEVICE_TEMPLATE).create_infer_request();
        generate_inputs(targetStaticShapes.front());
        for (auto& state : inferRequest.query_state()) {
            state.reset();
        }
        for (auto& state : reference_request.query_state()) {
            state.reset();
        }
        const auto& parameters = function->get_parameters();
        const auto& reference_parameters = functionRefs->get_parameters();
        for (size_t i = 0; i < parameters.size(); ++i) {
            const auto& tensor = inputs.at(parameters[i]);
            inferRequest.set_tensor(parameters[i]->output(0), tensor);
            reference_request.set_tensor(reference_parameters[i]->output(0), tensor);
        }
        for (size_t inference = 0; inference < INFERENCES; ++inference) {
            SCOPED_TRACE("inference " + std::to_string(inference));
            inferRequest.infer();
            reference_request.infer();
            std::vector<ov::Tensor> expected, actual;
            for (size_t output = 0; output < function->outputs().size(); ++output) {
                expected.push_back(reference_request.get_output_tensor(output));
                actual.push_back(inferRequest.get_output_tensor(output));
            }
            compare(expected, actual);
        }
    }
};

TEST_P(RopeAnglesF16StatefulCPUTest, CompareWithRefs) {
    if (!ov::intel_cpu::hasHardwareSupport(GetParam())) {
        GTEST_SKIP() << GetParam() << " inference precision is not supported on this platform";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_RopeAnglesF16Stateful_CPU,
                         RopeAnglesF16StatefulCPUTest,
                         ::testing::Values(ov::element::f16, ov::element::bf16),
                         RopeAnglesF16StatefulCPUTest::getTestCaseName);

// A scale of the angles shared with another branch: float positions * 100000 -> Sin/Cos -> rotation of q, and
// x * 100000 with x = 0. Under f16 the other branch must get the scale as without the angles kept in f32, clamped to
// the f16 maximum (0 * 65504 = 0), not converted at run time (100000 -> inf, 0 * inf = NaN). f16 only: bf16 has the
// f32 range, so 100000 stays finite.
class RopeAnglesF16SharedScaleCPUTest : public testing::WithParamInterface<ov::element::Type>, public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ov::element::Type>& obj) {
        std::ostringstream result;
        result << obj.param;
        return result.str();
    }

protected:
    static constexpr size_t HEADS = 2;
    static constexpr size_t HALF_DIM = 32;
    static constexpr size_t LENGTH = 16;

    void SetUp() override {
        const auto precision = GetParam();
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), precision});
        // as in RopeAnglesF16CPUTest
        abs_threshold = 2e-2;
        init_input_shapes({InputShape{{1, LENGTH}, {{1, LENGTH}}},
                           InputShape{{1, HEADS, LENGTH, 2 * HALF_DIM}, {{1, HEADS, LENGTH, 2 * HALF_DIM}}},
                           InputShape{{1, LENGTH, HALF_DIM}, {{1, LENGTH, HALF_DIM}}}});
        auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[1]);
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[2]);
        auto scale =
            utils::make_constant(ov::element::f32, ov::Shape{1, 1, HALF_DIM}, std::vector<float>(HALF_DIM, 100000.0f));
        auto angles = std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v0::Unsqueeze>(
                positions,
                utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1})),
            scale);
        auto table = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{angles, angles}, -1);
        auto head_axis = utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
        auto cos = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Cos>(table), head_axis);
        auto sin = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Sin>(table), head_axis);
        auto rotated = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(q, cos),
                                                         std::make_shared<ov::op::v1::Multiply>(q, sin));
        auto other = std::make_shared<ov::op::v1::Multiply>(x, scale);
        function = std::make_shared<ov::Model>(ov::OutputVector{rotated, other},
                                               ov::ParameterVector{positions, q, x},
                                               "RopeAnglesF16SharedScale");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        ov::Tensor positions(ov::element::f32, targetInputStaticShapes[0]);
        for (size_t i = 0; i < positions.get_size(); i++) {
            // angles of about i rad: small positions, scaled by 100000
            positions.data<float>()[i] = static_cast<float>(i) * 1e-5f + 3e-6f;
        }
        inputs.insert({model_inputs[0].get_node_shared_ptr(), positions});
        utils::InputGenerateData q_data(-1, 2, 1000);
        inputs.insert({model_inputs[1].get_node_shared_ptr(),
                       utils::create_and_fill_tensor(ov::element::f32, targetInputStaticShapes[1], q_data)});
        ov::Tensor x(ov::element::f32, targetInputStaticShapes[2]);
        std::fill_n(x.data<float>(), x.get_size(), 0.0f);
        inputs.insert({model_inputs[2].get_node_shared_ptr(), x});
    }

    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        SubgraphBaseTest::compare(expected, actual);
        for (const auto& tensor : actual) {
            // the outputs keep the f32 type of the model: the inference precision does not change it
            ASSERT_EQ(tensor.get_element_type(), ov::element::f32);
            const auto data = tensor.data<float>();
            EXPECT_TRUE(std::none_of(data, data + tensor.get_size(), [](float value) {
                return std::isnan(value);
            }));
        }
    }
};

TEST_P(RopeAnglesF16SharedScaleCPUTest, CompareWithRefs) {
    if (!ov::intel_cpu::hasHardwareSupport(GetParam())) {
        GTEST_SKIP() << GetParam() << " inference precision is not supported on this platform";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_RopeAnglesF16SharedScale_CPU,
                         RopeAnglesF16SharedScaleCPUTest,
                         ::testing::Values(ov::element::f16),
                         RopeAnglesF16SharedScaleCPUTest::getTestCaseName);

// A state of positions that another branch also reads: ReadValue(Constant 100000) -> angles -> Sin/Cos -> rotation
// of q, Assign(ReadValue + 1), and ReadValue * x with x = 0. Under f16 the other branch must read the state as without
// the angles kept in f32, saturated to the f16 maximum (0 * 65504 = 0, as ConvertPrecision clamps the Constant), not
// converted at run time (100000 -> inf, 0 * inf = NaN), at the first inference (the initializer) and at the next ones
// (the f32 state written by the Assign). f16 only: bf16 has the f32 range.
class RopeAnglesF16StatefulSharedStateCPUTest : public RopeAnglesF16StatefulCPUTest {
protected:
    void SetUp() override {
        const auto precision = GetParam();
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), precision});
        abs_threshold = 2e-2;
        init_input_shapes({InputShape{{1, HEADS, LENGTH, 2 * HALF_DIM}, {{1, HEADS, LENGTH, 2 * HALF_DIM}}},
                           InputShape{{1, LENGTH}, {{1, LENGTH}}}});
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[1]);
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{1, LENGTH}, ov::element::f32, "rope_positions"});
        auto positions = std::make_shared<ov::op::v6::ReadValue>(
            utils::make_constant(ov::element::f32, ov::Shape{1, LENGTH}, std::vector<float>(LENGTH, 100000.0f)),
            variable);
        auto next = std::make_shared<ov::op::v1::Add>(
            positions,
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{1.0f}));
        auto assign = std::make_shared<ov::op::v6::Assign>(next, variable);

        // angles of at most 10 rad: the f32 Sin/Cos of the CPU and of the reference agree
        std::vector<float> frequencies(HALF_DIM);
        for (size_t i = 0; i < HALF_DIM; i++) {
            frequencies[i] = 1e-4f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(2 * HALF_DIM));
        }
        auto angles = std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v0::Unsqueeze>(
                positions,
                utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1})),
            utils::make_constant(ov::element::f32, ov::Shape{1, 1, HALF_DIM}, frequencies));
        auto table = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{angles, angles}, -1);
        auto head_axis = utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
        auto cos = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Cos>(table), head_axis);
        auto sin = std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Sin>(table), head_axis);
        auto rotated = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(q, cos),
                                                         std::make_shared<ov::op::v1::Multiply>(q, sin));
        auto other = std::make_shared<ov::op::v1::Multiply>(positions, x);
        function = std::make_shared<ov::Model>(ov::OutputVector{rotated, other},
                                               ov::SinkVector{assign},
                                               ov::ParameterVector{q, x},
                                               "RopeAnglesF16StatefulSharedState");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        utils::InputGenerateData q_data(-1, 2, 1000);
        inputs.insert({model_inputs[0].get_node_shared_ptr(),
                       utils::create_and_fill_tensor(ov::element::f32, targetInputStaticShapes[0], q_data)});
        ov::Tensor x(ov::element::f32, targetInputStaticShapes[1]);
        std::fill_n(x.data<float>(), x.get_size(), 0.0f);
        inputs.insert({model_inputs[1].get_node_shared_ptr(), x});
    }

    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        SubgraphBaseTest::compare(expected, actual);
        for (const auto& tensor : actual) {
            ASSERT_EQ(tensor.get_element_type(), ov::element::f32);
            const auto data = tensor.data<float>();
            EXPECT_TRUE(std::none_of(data, data + tensor.get_size(), [](float value) {
                return std::isnan(value);
            }));
        }
    }
};

TEST_P(RopeAnglesF16StatefulSharedStateCPUTest, CompareWithRefs) {
    if (!ov::intel_cpu::hasHardwareSupport(GetParam())) {
        GTEST_SKIP() << GetParam() << " inference precision is not supported on this platform";
    }
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_RopeAnglesF16StatefulSharedState_CPU,
                         RopeAnglesF16StatefulSharedStateCPUTest,
                         ::testing::Values(ov::element::f16),
                         RopeAnglesF16StatefulCPUTest::getTestCaseName);

}  // namespace ov::test
