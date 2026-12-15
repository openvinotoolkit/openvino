// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/dsa_prepare.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/qsa_indexer.hpp"
#include "openvino/op/qsa_prepare.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/fuse_qsa_indexer.hpp"

namespace {

using namespace ov;
namespace v0 = ov::op::v0;
namespace v17 = ov::op::v17;
namespace op_internal = ov::op::internal;
using In = op_internal::QSAIndexer::InputIdx;

constexpr int64_t query_heads = 4;
constexpr int64_t head_size = 16;
constexpr int64_t key_block_size = 4;
constexpr int64_t token_budget = 8;

struct GraphOptions {
    bool dynamic_shapes = false;
    element::Type precision = element::f32;
    element::Type key_length_type = element::i32;
    int64_t indexer_key_block_size = key_block_size;
    int64_t num_selection_heads = 1;
    bool index_weights = true;
};

// DSAPrepare feeding SparseAttentionIndexer; the indexer selections and both DSAPrepare states are model outputs.
std::shared_ptr<Model> make_model(const GraphOptions& o) {
    const int64_t batch = o.dynamic_shapes ? -1 : 2;
    const int64_t length = o.dynamic_shapes ? -1 : 3;
    const int64_t blocks = o.dynamic_shapes ? -1 : 5;
    ParameterVector params;
    const auto param = [&params](element::Type type, const PartialShape& shape) {
        params.push_back(std::make_shared<v0::Parameter>(type, shape));
        return params.back();
    };
    const auto query = param(o.precision, PartialShape{batch, query_heads, length, head_size});
    const auto raw_keys = param(o.precision, PartialShape{batch, length, 2 * head_size});
    const auto past_block_keys = param(o.precision, PartialShape{batch, blocks, head_size});
    const auto key_length = param(o.key_length_type, PartialShape{batch});
    const auto incomplete_raw_keys = param(o.precision, PartialShape{batch, key_block_size - 1, 2 * head_size});
    const auto pool_bias = v0::Constant::create(o.precision, Shape{head_size, key_block_size}, {0.25f});
    const auto prepare = std::make_shared<op_internal::DSAPrepare>(
        OutputVector{raw_keys, past_block_keys, key_length, incomplete_raw_keys, pool_bias},
        key_block_size);
    prepare->set_friendly_name("prepare");
    OutputVector indexer_inputs{query, prepare->output(0), key_length};
    if (o.index_weights) {
        indexer_inputs.push_back(param(o.precision, PartialShape{batch, length, query_heads}));
    }
    const auto indexer = std::make_shared<v17::SparseAttentionIndexer>(indexer_inputs,
                                                                       o.indexer_key_block_size,
                                                                       token_budget,
                                                                       o.num_selection_heads);
    indexer->set_friendly_name("indexer");
    return std::make_shared<Model>(
        OutputVector{indexer->output(0), indexer->output(1), prepare->output(0), prepare->output(1)},
        params);
}

template <class T>
std::shared_ptr<T> find_op(const std::shared_ptr<Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto op = ov::as_type_ptr<T>(node)) {
            return op;
        }
    }
    return nullptr;
}

void run_fusion(const std::shared_ptr<Model>& model, bool padding) {
    pass::Manager manager;
    manager.register_pass<pass::FuseQSAIndexer>(padding);
    manager.register_pass<pass::FuseDSAIndexer>(padding);
    manager.run_passes(model);
}

struct FusedCase {
    std::string name;
    GraphOptions options;
    bool padding;
};

class FuseDSAIndexerFusedTest : public testing::TestWithParam<FusedCase> {};

TEST_P(FuseDSAIndexerFusedTest, FusesToQSAIndexerInDsaKpoolMode) {
    const auto& [name, o, padding] = GetParam();
    const auto model = make_model(o);
    std::vector<PartialShape> output_shapes;
    std::vector<element::Type> output_types;
    for (const auto& output : model->outputs()) {
        output_shapes.push_back(output.get_partial_shape());
        output_types.push_back(output.get_element_type());
    }
    const auto pool_bias = find_op<op_internal::DSAPrepare>(model)->input_value(4);

    run_fusion(model, padding);

    EXPECT_EQ(find_op<op_internal::DSAPrepare>(model), nullptr);
    EXPECT_EQ(find_op<v17::SparseAttentionIndexer>(model), nullptr);
    const auto fused = find_op<op_internal::QSAIndexer>(model);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->get_friendly_name(), "indexer");

    const auto& config = fused->get_config();
    EXPECT_TRUE(config.dsa_kpool);
    EXPECT_EQ(config.key_block_size, static_cast<size_t>(key_block_size));
    EXPECT_EQ(config.block_topk, static_cast<size_t>(token_budget / key_block_size));
    EXPECT_EQ(config.indexer_head_dim, static_cast<size_t>(head_size));
    EXPECT_EQ(config.indexer_rotary_dim, 0u);
    EXPECT_EQ(config.scale, 1.0f);
    EXPECT_FALSE(config.query_norm);
    EXPECT_FALSE(config.query_rope);

    // The adapters: token-major activations with a head axis, no RoPE, unit norm weights.
    const int64_t batch = o.dynamic_shapes ? -1 : 2;
    const int64_t length = o.dynamic_shapes ? -1 : 3;
    ASSERT_EQ(fused->get_input_size(), In::COUNT_DSA);
    EXPECT_EQ(fused->get_input_partial_shape(In::INDEX_QUERY), (PartialShape{batch, length, query_heads, head_size}));
    EXPECT_EQ(fused->get_input_partial_shape(In::RAW_INDEX_KEYS), (PartialShape{batch, length, 1, 2 * head_size}));
    EXPECT_EQ(fused->get_input_partial_shape(In::ROPE_COS), (PartialShape{batch, length, 0}));
    EXPECT_EQ(fused->get_input_partial_shape(In::ROPE_SIN), (PartialShape{batch, length, 0}));
    EXPECT_EQ(fused->get_input_partial_shape(In::PAST_INCOMPLETE_ROPE), (PartialShape{batch, 0}));
    EXPECT_EQ(fused->get_input_partial_shape(In::PAST_INCOMPLETE_RAW_K),
              (PartialShape{batch, 1, key_block_size - 1, 2 * head_size}));
    EXPECT_EQ(fused->get_input_element_type(In::KEY_LENGTH), element::i32);
    EXPECT_EQ(fused->input_value(In::POOL_APE), pool_bias);
    EXPECT_EQ(fused->get_input_partial_shape(In::HEAD_WEIGHTS), (PartialShape{batch, length, query_heads}));
    for (const auto idx : {In::Q_NORM_WEIGHT, In::K_NORM_WEIGHT}) {
        const auto weight = ov::as_type_ptr<v0::Constant>(fused->get_input_node_shared_ptr(idx));
        ASSERT_NE(weight, nullptr);
        EXPECT_EQ(weight->get_element_type(), o.precision);
        EXPECT_EQ(weight->cast_vector<float>(), std::vector<float>(head_size, 1.0f));
    }

    // The model outputs keep their types and stay compatible with the shapes of the source ops.
    model->validate_nodes_and_infer_types();
    const auto outputs = model->outputs();
    ASSERT_EQ(outputs.size(), output_shapes.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
        EXPECT_EQ(outputs[i].get_element_type(), output_types[i]) << "output " << i;
        EXPECT_TRUE(outputs[i].get_partial_shape().compatible(output_shapes[i]))
            << "output " << i << ": " << outputs[i].get_partial_shape() << " vs " << output_shapes[i];
    }
}

INSTANTIATE_TEST_SUITE_P(FuseDSAIndexer,
                         FuseDSAIndexerFusedTest,
                         testing::Values(FusedCase{"StaticShapes_Padding", {}, true},
                                         FusedCase{"StaticShapes_NoPadding", {}, false},
                                         FusedCase{"DynamicShapes_Padding", {true}, true},
                                         FusedCase{"DynamicShapes_NoPadding", {true}, false},
                                         FusedCase{"F16", {false, element::f16}, true},
                                         FusedCase{"I64KeyLength", {true, element::f32, element::i64}, true}),
                         [](const testing::TestParamInfo<FusedCase>& info) {
                             return info.param.name;
                         });

struct NotFusedCase {
    std::string name;
    GraphOptions options;
};

class FuseDSAIndexerNotFusedTest : public TransformationTestsF, public testing::WithParamInterface<NotFusedCase> {};

TEST_P(FuseDSAIndexerNotFusedTest, KeepsSourceOps) {
    model = make_model(GetParam().options);
    model_ref = make_model(GetParam().options);
    manager.register_pass<pass::FuseQSAIndexer>(true);
    manager.register_pass<pass::FuseDSAIndexer>(true);
}

INSTANTIATE_TEST_SUITE_P(
    FuseDSAIndexer,
    FuseDSAIndexerNotFusedTest,
    testing::Values(NotFusedCase{"DistinctKeyBlockSize", {false, element::f32, element::i32, 2 * key_block_size}},
                    NotFusedCase{"PerHeadSelection", {false, element::f32, element::i32, key_block_size, query_heads}},
                    NotFusedCase{"NoIndexWeights", {false, element::f32, element::i32, key_block_size, 1, false}}),
    [](const testing::TestParamInfo<NotFusedCase>& info) {
        return info.param.name;
    });

TEST_F(TransformationTestsF, FuseDSAIndexerHonorsCallback) {
    model = make_model({});
    model_ref = make_model({});
    manager.register_pass<pass::FuseDSAIndexer>(true);
    manager.get_pass_config()->set_callback<pass::FuseDSAIndexer>([](const std::shared_ptr<const Node>&) {
        return true;
    });
}

}  // namespace
