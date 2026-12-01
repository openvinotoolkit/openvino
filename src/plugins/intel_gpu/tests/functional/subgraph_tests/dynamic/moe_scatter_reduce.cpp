// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <numeric>
#include <random>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {

using ov::test::InputShape;

using MoEScatterReduceTestParams = std::tuple<std::vector<InputShape>,  // hidden states, router ids and router weights
                                              size_t>;                  // number of experts

std::shared_ptr<ov::Node> argsort(const ov::Output<ov::Node>& data) {
    auto len = std::make_shared<ov::op::v0::Squeeze>(std::make_shared<ov::op::v3::ShapeOf>(data));
    return std::make_shared<ov::op::v11::TopK>(data, len, -1, ov::op::v11::TopK::Mode::MIN, ov::op::v11::TopK::SortType::SORT_VALUES, ov::element::i64);
}

// hidden [T, H] -> Gather -> GroupedMatMul -> Gather(row_lut) -> Multiply(weights) -> Reshape [T, K, H] -> ReduceSum(axis 1)
//                                            └─────────────────── moe_scatter_reduction ──────────────────────────┘
class MoEScatterReduceTest : public testing::WithParamInterface<MoEScatterReduceTestParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MoEScatterReduceTestParams>& info) {
        const auto& [input_shapes, num_experts] = info.param;
        using ov::test::operator<<;
        std::ostringstream result;
        result << "IS=";
        for (const auto& shape : input_shapes) {
            result << shape << "_";
        }
        result << "E=" << num_experts;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& [input_shapes, num_experts] = GetParam();
        inference_precision = ov::element::f16;
        abs_threshold = 0.05f;
        rel_threshold = 0.01f;
        init_input_shapes(input_shapes);

        auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, inputDynamicShapes[0]);
        auto topk_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, inputDynamicShapes[1]);
        auto topk_weights = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, inputDynamicShapes[2]);
        const auto hidden_size = static_cast<size_t>(inputDynamicShapes[0][1].get_length());
        const auto top_k = inputDynamicShapes[1][1].get_length();
        const auto axis0 = ov::op::v0::Constant::create(ov::element::i32, {}, {0});

        // expert sort: permutation of the (token, slot) rows, token of each sorted row and rows of each expert
        auto flat_ids = std::make_shared<ov::op::v1::Reshape>(topk_ids, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), false);
        auto perm = argsort(flat_ids)->output(1);
        auto ids_shape = std::make_shared<ov::op::v3::ShapeOf>(topk_ids);
        auto range =
            std::make_shared<ov::op::v4::Range>(ov::op::v0::Constant::create(ov::element::i64, {}, {0}),
                                                std::make_shared<ov::op::v8::Gather>(ids_shape, ov::op::v0::Constant::create(ov::element::i64, {}, {0}), axis0),
                                                ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                                ov::element::i64);
        auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(range, ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
        auto expand = std::make_shared<ov::op::v3::Broadcast>(unsqueeze, ids_shape);
        auto token_src = std::make_shared<ov::op::v1::Reshape>(expand, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), false);
        auto ones =
            std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(ov::element::i32, {}, {1}), std::make_shared<ov::op::v3::ShapeOf>(perm));
        auto counts = std::make_shared<ov::op::v12::ScatterElementsUpdate>(ov::op::v0::Constant::create(ov::element::i32, {num_experts}, {0}),
                                                                           std::make_shared<ov::op::v8::Gather>(flat_ids, perm, axis0),
                                                                           ones,
                                                                           ov::op::v0::Constant::create(ov::element::i64, {}, {0}),
                                                                           ov::op::v12::ScatterElementsUpdate::Reduction::SUM);
        auto offsets = std::make_shared<ov::op::v0::CumSum>(counts, ov::op::v0::Constant::create(ov::element::i64, {}, {0}));

        ov::test::utils::InputGenerateData weights_data(-1, 2, 128);
        auto weights = std::make_shared<ov::op::v0::Constant>(
            ov::test::utils::create_and_fill_tensor(ov::element::f16, ov::Shape{num_experts, hidden_size, hidden_size}, weights_data));
        auto sorted_hidden = std::make_shared<ov::op::v8::Gather>(hidden, std::make_shared<ov::op::v8::Gather>(token_src, perm, axis0), axis0);
        auto experts_out = std::make_shared<ov::op::v17::GroupedMatMul>(sorted_hidden, weights, offsets);

        // combine: back to the (token, slot) order, weighted by the router weights and summed over the slots
        auto rows = std::make_shared<ov::op::v8::Gather>(experts_out, argsort(perm)->output(1), axis0);
        auto flat_weights = std::make_shared<ov::op::v1::Reshape>(topk_weights, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), false);
        auto col_weights = std::make_shared<ov::op::v0::Unsqueeze>(flat_weights, ov::op::v0::Constant::create(ov::element::i64, {}, {-1}));
        auto weighted = std::make_shared<ov::op::v1::Multiply>(rows, col_weights);
        auto split = std::make_shared<ov::op::v1::Reshape>(
            weighted,
            ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{-1, top_k, static_cast<int64_t>(hidden_size)}),
            false);
        auto out = std::make_shared<ov::op::v1::ReduceSum>(split, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}), false);
        function = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{hidden, topk_ids, topk_weights}, "MoEScatterReduce");
    }

    // The router ids must be distinct experts of [0, E) for each token, as the router TopK gives:
    // random ids out of [0, E) would make the reference ScatterElementsUpdate and GroupedMatMul read out of bounds
    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        ov::test::utils::InputGenerateData hidden_data(-1, 2, 128);
        inputs.insert({params[0], ov::test::utils::create_and_fill_tensor(ov::element::f16, target_input_static_shapes[0], hidden_data)});

        const size_t num_experts = std::get<1>(GetParam());
        const size_t tokens = target_input_static_shapes[1][0];
        const size_t top_k = target_input_static_shapes[1][1];
        std::mt19937 gen(static_cast<uint32_t>(tokens));
        std::vector<int64_t> experts(num_experts);
        std::iota(experts.begin(), experts.end(), 0);
        ov::Tensor ids_tensor(ov::element::i64, target_input_static_shapes[1]);
        for (size_t t = 0; t < tokens; t++) {
            std::shuffle(experts.begin(), experts.end(), gen);
            std::copy_n(experts.begin(), top_k, ids_tensor.data<int64_t>() + t * top_k);
        }
        inputs.insert({params[1], ids_tensor});

        ov::test::utils::InputGenerateData router_weights_data(0, 1, 256);
        inputs.insert({params[2], ov::test::utils::create_and_fill_tensor(ov::element::f16, target_input_static_shapes[2], router_weights_data)});
    }

    void validate() override {
        ov::test::SubgraphBaseTest::validate();
        // The combine tail is fused into one moe_scatter_reduction on the inverse permutation
        ov::test::CheckNumberOfNodesWithType(compiledModel, "moe_scatter_reduction", 1);
        ov::test::CheckNumberOfNodesWithTypes(compiledModel, {"reduce", "eltwise"}, 0);
    }
};

TEST_P(MoEScatterReduceTest, Inference) {
    run();
}

// Token counts change between the inferences of one compiled model. 66 is not a multiple of the kernel vector size
const std::vector<std::vector<InputShape>> input_shapes = {
    {{{-1, 128}, {{1, 128}, {30, 128}, {7, 128}}}, {{-1, 2}, {{1, 2}, {30, 2}, {7, 2}}}, {{-1, 2}, {{1, 2}, {30, 2}, {7, 2}}}},
    {{{-1, 64}, {{5, 64}, {1, 64}, {64, 64}}}, {{-1, 4}, {{5, 4}, {1, 4}, {64, 4}}}, {{-1, 4}, {{5, 4}, {1, 4}, {64, 4}}}},
    {{{-1, 66}, {{7, 66}, {30, 66}}}, {{-1, 4}, {{7, 4}, {30, 4}}}, {{-1, 4}, {{7, 4}, {30, 4}}}},
    {{{-1, 32}, {{17, 32}, {1, 32}}}, {{-1, 8}, {{17, 8}, {1, 8}}}, {{-1, 8}, {{17, 8}, {1, 8}}}},
};

// Mixtral-8x7B, gpt-oss-20b / LFM2-8B-A1B, Qwen3.5-MoE tiny, Granite-4.0-h-tiny, Qwen3-30B-A3B, Qwen3.5/3.6-35B-A3B
const std::vector<size_t> num_experts = {8, 32, 56, 64, 128, 256};

INSTANTIATE_TEST_SUITE_P(smoke_MoEScatterReduce,
                         MoEScatterReduceTest,
                         ::testing::Combine(::testing::ValuesIn(input_shapes), ::testing::ValuesIn(num_experts)),
                         MoEScatterReduceTest::getTestCaseName);

}  // namespace
