// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <numeric>
#include <random>

#include "common_test_utils/node_builders/moe_builders.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/topk.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {

using ov::test::InputShape;

enum class Routing {
    Random,     // every token picks its own experts
    Collapsed,  // every token picks the same experts: one expert gets all the tokens
};

using MoEGroupedMatMulHintTestParams = std::tuple<std::vector<InputShape>,  // hidden states and router logits
                                                  size_t,                   // top_k
                                                  Routing>;

std::ostream& operator<<(std::ostream& os, Routing routing) {
    return os << (routing == Routing::Random ? "Random" : "Collapsed");
}

// router logits -> TopK -> expert sort -> Gather -> GroupedMatMul -> Gather(inv_perm)
// The GroupedMatMul is given the bound `tokens` (rows / top_k) of the rows of one expert as the oneDNN max group size
// instead of the exact maximum, so the collapsed routing, where the maximum reaches the bound, must give the same result.
class MoEGroupedMatMulHintTest : public testing::WithParamInterface<MoEGroupedMatMulHintTestParams>,
                                 virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MoEGroupedMatMulHintTestParams>& info) {
        const auto& [input_shapes, top_k, routing] = info.param;
        using ov::test::operator<<;
        std::ostringstream result;
        result << "IS=";
        for (const auto& shape : input_shapes) {
            result << shape << "_";
        }
        result << "K=" << top_k << "_routing=" << routing;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& [input_shapes, top_k, routing] = GetParam();
        inference_precision = ov::element::f16;
        abs_threshold = 0.05f;
        rel_threshold = 0.01f;
        init_input_shapes(input_shapes);

        auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, inputDynamicShapes[0]);
        auto logits = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, inputDynamicShapes[1]);
        const auto num_experts = static_cast<size_t>(inputDynamicShapes[1][1].get_length());
        const auto hidden_size = static_cast<size_t>(inputDynamicShapes[0][1].get_length());

        auto topk = std::make_shared<ov::op::v11::TopK>(logits,
                                                        ov::op::v0::Constant::create(ov::element::i64, {}, {top_k}),
                                                        1,
                                                        ov::op::v11::TopK::Mode::MAX,
                                                        ov::op::v11::TopK::SortType::SORT_VALUES,
                                                        ov::element::i64);
        const auto [perm, offsets, token, inv_perm] = ov::test::build_moe_expert_sort_subgraph(topk->output(1), num_experts);
        auto axis0 = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
        auto sorted_hidden = std::make_shared<ov::op::v8::Gather>(hidden, token, axis0);

        ov::test::utils::InputGenerateData weights_data(-1, 2, 128);
        auto weights = std::make_shared<ov::op::v0::Constant>(
            ov::test::utils::create_and_fill_tensor(ov::element::f16, ov::Shape{num_experts, hidden_size, hidden_size}, weights_data));
        auto experts_out = std::make_shared<ov::op::v17::GroupedMatMul>(sorted_hidden, weights, offsets);
        auto out = std::make_shared<ov::op::v8::Gather>(experts_out, inv_perm, axis0);
        function = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{hidden, logits}, "MoEGroupedMatMulHint");
    }

    // The logits of a token are distinct, so the TopK has no ties and picks the same experts on the GPU and in the reference
    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        ov::test::utils::InputGenerateData hidden_data(-1, 2, 128);
        inputs.insert({params[0], ov::test::utils::create_and_fill_tensor(ov::element::f16, target_input_static_shapes[0], hidden_data)});

        const size_t tokens = target_input_static_shapes[1][0];
        const size_t num_experts = target_input_static_shapes[1][1];
        std::mt19937 gen(static_cast<uint32_t>(tokens));
        std::vector<int> rank(num_experts);
        std::iota(rank.begin(), rank.end(), 0);
        ov::Tensor logits_tensor(ov::element::f16, target_input_static_shapes[1]);
        auto* logits = logits_tensor.data<ov::float16>();
        for (size_t t = 0; t < tokens; t++) {
            if (std::get<2>(GetParam()) == Routing::Random) {
                std::shuffle(rank.begin(), rank.end(), gen);
            }
            for (size_t e = 0; e < num_experts; e++) {
                logits[t * num_experts + e] = ov::float16(static_cast<float>(rank[e]) / static_cast<float>(num_experts));
            }
        }
        inputs.insert({params[1], logits_tensor});
    }

    void validate() override {
        ov::test::SubgraphBaseTest::validate();
        ov::test::CheckNumberOfNodesWithType(compiledModel, "moe_mask_gen", 1);
        ov::test::CheckNumberOfNodesWithType(compiledModel, "grouped_matmul", 1);
    }
};

TEST_P(MoEGroupedMatMulHintTest, Inference) {
    run();
}

// Token counts change between the inferences of one compiled model. T * K >= E leaves the oneDNN GEMV dispatch, which
// ignores the hint, and 300 rows exceed the single work-group limit of the expert sort
const std::vector<std::vector<InputShape>> input_shapes = {
    {{{-1, 128}, {{300, 128}, {96, 128}, {1, 128}}}, {{-1, 64}, {{300, 64}, {96, 64}, {1, 64}}}},
    {{{-1, 64}, {{130, 64}, {40, 64}}}, {{-1, 256}, {{130, 256}, {40, 256}}}},
};

const std::vector<size_t> top_k = {4, 8};

INSTANTIATE_TEST_SUITE_P(smoke_MoEGroupedMatMulHint,
                         MoEGroupedMatMulHintTest,
                         ::testing::Combine(::testing::ValuesIn(input_shapes),
                                            ::testing::ValuesIn(top_k),
                                            ::testing::Values(Routing::Random, Routing::Collapsed)),
                         MoEGroupedMatMulHintTest::getTestCaseName);

}  // namespace
