// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/moe_builders.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {

using ov::test::InputShape;
using ov::test::MoEActivationType;

using MoEGroupedMatMulFusionTestParams = std::tuple<InputShape,          // hidden states
                                                    size_t,              // top_k
                                                    size_t,              // number of experts
                                                    size_t,              // intermediate size
                                                    ov::element::Type,   // weights type
                                                    int,                 // group size
                                                    MoEActivationType>;  // gate activation

// hidden -> router (softmax, top-k, normalization) -> expert sort -> Gather -> GroupedMatMul (gate_up) -> GLU -> GroupedMatMul (down) -> combine
// The block that the plugin fuses into one moe_3gemm_fused_compressed on the MOECompressed weights
class MoEGroupedMatMulFusionTest : public testing::WithParamInterface<MoEGroupedMatMulFusionTestParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MoEGroupedMatMulFusionTestParams>& info) {
        const auto& [hidden_shape, top_k, num_experts, inter_size, weights_type, group_size, activation] = info.param;
        using ov::test::operator<<;
        std::ostringstream result;
        result << "IS=" << hidden_shape << "_K=" << top_k << "_E=" << num_experts << "_I=" << inter_size << "_WT=" << weights_type << "_GS=" << group_size
               << "_act="
               << (activation == MoEActivationType::SWISH  ? "Swish"
                   : activation == MoEActivationType::GELU ? "GeluTanh"
                                                           : "GeluErf");
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& [hidden_shape, top_k, num_experts, inter_size, weights_type, group_size, activation] = GetParam();
        inType = outType = inference_precision = ov::element::f16;
        abs_threshold = 0.1f;
        rel_threshold = 0.05f;
        init_input_shapes({hidden_shape});

        auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, inputDynamicShapes[0]);
        const auto hidden_size = static_cast<size_t>(inputDynamicShapes[0][1].get_length());
        const auto axis0 = ov::op::v0::Constant::create(ov::element::i32, {}, {0});

        // The ids and the weights come from the hidden states, so the sort has provably the tokens of the hidden states
        ov::test::utils::InputGenerateData router_data(-1, 2, 128, 7);
        auto router_weights = ov::test::utils::make_constant(ov::element::f16, ov::Shape{num_experts, hidden_size}, router_data);
        auto logits = std::make_shared<ov::op::v0::MatMul>(hidden, router_weights, false, true);
        auto probabilities = std::make_shared<ov::op::v8::Softmax>(logits, 1);
        auto topk = std::make_shared<ov::op::v11::TopK>(probabilities,
                                                        ov::op::v0::Constant::create(ov::element::i64, {}, {static_cast<int64_t>(top_k)}),
                                                        1,
                                                        ov::op::v11::TopK::Mode::MAX,
                                                        ov::op::v11::TopK::SortType::SORT_VALUES,
                                                        ov::element::i64);
        auto sum = std::make_shared<ov::op::v1::ReduceSum>(topk->output(0), ov::op::v0::Constant::create(ov::element::i64, {1}, {1}), true);
        auto topk_weights = std::make_shared<ov::op::v1::Divide>(topk->output(0), sum);

        const auto [perm, offsets, token, inv_perm] = ov::test::build_moe_expert_sort_subgraph(topk->output(1), num_experts);
        auto sorted_hidden = std::make_shared<ov::op::v8::Gather>(hidden, token, axis0);

        // [experts, out, in] decompressed weights: u4 with zero points and scales, symmetric i8 with scales
        const auto decompression_subtract =
            ov::element::Type(weights_type).is_signed() ? ov::test::utils::DecompressionType::empty : ov::test::utils::DecompressionType::full;
        auto make_weights = [&](size_t out_size, size_t in_size, size_t seed) {
            return ov::test::utils::initMatMulDecompressionSubgraphQuantization(ov::Shape{num_experts, in_size, out_size},
                                                                                group_size,
                                                                                ov::element::f16,
                                                                                weights_type,
                                                                                ov::element::f16,
                                                                                ov::element::f16,
                                                                                true,
                                                                                ov::test::utils::DecompressionType::full,
                                                                                decompression_subtract,
                                                                                true,
                                                                                false,
                                                                                seed);
        };
        auto gate_up = std::make_shared<ov::op::v17::GroupedMatMul>(sorted_hidden, make_weights(2 * inter_size, hidden_size, 1), offsets);

        // chunk(2): the activation of the first half multiplies the second one
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(gate_up,
                                                                 ov::op::v0::Constant::create(ov::element::i32, {}, {1}),
                                                                 ov::op::v0::Constant::create(ov::element::i32, {2}, {static_cast<int32_t>(inter_size), -1}));
        std::shared_ptr<ov::Node> gate_activation;
        if (activation == MoEActivationType::GELU) {
            gate_activation = std::make_shared<ov::op::v7::Gelu>(split->output(0), ov::op::GeluApproximationMode::TANH);
        } else if (activation == MoEActivationType::GELU_ERF) {
            gate_activation = std::make_shared<ov::op::v7::Gelu>(split->output(0), ov::op::GeluApproximationMode::ERF);
        } else {
            gate_activation = std::make_shared<ov::op::v4::Swish>(split->output(0));
        }
        auto glu = std::make_shared<ov::op::v1::Multiply>(gate_activation, split->output(1));
        auto down = std::make_shared<ov::op::v17::GroupedMatMul>(glu, make_weights(hidden_size, inter_size, 2), offsets);

        // combine: back to the (token, slot) order, weighted by the router weights and summed over the slots
        auto rows = std::make_shared<ov::op::v8::Gather>(down, inv_perm, axis0);
        auto flat_weights = std::make_shared<ov::op::v1::Reshape>(topk_weights, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), false);
        auto col_weights = std::make_shared<ov::op::v0::Unsqueeze>(flat_weights, ov::op::v0::Constant::create(ov::element::i64, {}, {-1}));
        auto weighted = std::make_shared<ov::op::v1::Multiply>(rows, col_weights);
        auto split_slots = std::make_shared<ov::op::v1::Reshape>(
            weighted,
            ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{-1, static_cast<int64_t>(top_k), static_cast<int64_t>(hidden_size)}),
            false);
        auto out = std::make_shared<ov::op::v1::ReduceSum>(split_slots, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}), false);
        function = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{hidden}, "MoEGroupedMatMulFusion");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        inputs.insert({params[0],
                       ov::test::utils::create_and_fill_tensor_normal_distribution(params[0]->get_element_type(),
                                                                                   target_input_static_shapes[0],
                                                                                   /*mean=*/0.0f,
                                                                                   /*stddev=*/1.0f,
                                                                                   /*seed=*/1234)});
    }

    void validate() override {
        ov::test::SubgraphBaseTest::validate();
        // The whole block runs on the 3-GEMM MoE kernels
        ov::test::CheckNumberOfNodesWithType(compiledModel, "moe_3gemm_fused_compressed", 1);
        ov::test::CheckNumberOfNodesWithTypes(compiledModel, {"grouped_matmul", "moe_mask_gen", "moe_scatter_reduction"}, 0);
    }
};

TEST_P(MoEGroupedMatMulFusionTest, Inference) {
    run();
}

// Token counts change between the inferences of one compiled model: decode, a short and a long prefill
const std::vector<InputShape> hidden_shapes = {
    {{-1, 256}, {{1, 256}, {30, 256}, {7, 256}}},
    {{-1, 256}, {{16, 256}, {1, 256}, {200, 256}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_MoEGroupedMatMulFusion,
                         MoEGroupedMatMulFusionTest,
                         ::testing::Combine(::testing::ValuesIn(hidden_shapes),
                                            ::testing::Values(2, 4),
                                            ::testing::Values(8),
                                            ::testing::Values(512),
                                            ::testing::Values(ov::element::u4, ov::element::i8),
                                            ::testing::Values(128, -1),
                                            ::testing::Values(MoEActivationType::SWISH, MoEActivationType::GELU)),
                         MoEGroupedMatMulFusionTest::getTestCaseName);

}  // namespace
