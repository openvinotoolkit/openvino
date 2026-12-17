// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/dsa_prepare.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/qsa_indexer.hpp"
#include "openvino/op/qsa_prepare.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/fuse_qsa_indexer.hpp"
#include "transformations/utils/utils.hpp"

namespace {

using namespace ov;
namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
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

struct FusedCase {
    std::string name;
    GraphOptions options;
    bool padding;
};

std::shared_ptr<Model> make_reference(const GraphOptions& o, bool padding) {
    using Out = op_internal::QSAIndexer::OutputIdx;
    using ov::op::util::make_try_fold;
    const auto params = make_model(o)->get_parameters();
    const auto& query = params.at(0);
    const auto& raw = params.at(1);
    const auto& past = params.at(2);
    const auto dims_of = [](const Output<Node>& data, const std::vector<size_t>& axes) {
        return ov::op::util::node_to_get_shape_value_of_indices_from_shape_source(data, axes, {}, element::i32);
    };

    Output<Node> key_length = params.at(3);
    if (o.dynamic_shapes) {
        key_length = std::make_shared<v3::Broadcast>(key_length, dims_of(raw, {0}));
    }
    const auto zero = v0::Constant::create(element::i32, Shape{1}, {0});
    const auto one = v0::Constant::create(element::i32, Shape{1}, {1});
    const Output<Node> key_length_i32 = key_length.get_element_type() == element::i64
                                            ? std::make_shared<v0::Convert>(key_length, element::i32)
                                            : key_length;

    Output<Node> cache = std::make_shared<v0::Unsqueeze>(past, v0::Constant::create(element::i64, Shape{1}, {1}));
    Output<Node> needed_blocks;
    if (padding) {
        // The block-key cache grows by zero blocks up to the complete blocks of the longest sequence.
        const auto longest = std::make_shared<v1::ReduceMax>(key_length_i32, zero, true);
        needed_blocks =
            std::make_shared<v1::Divide>(longest, v0::Constant::create(element::i32, Shape{1}, {key_block_size}));
        const auto missing_blocks = std::make_shared<v1::Subtract>(needed_blocks, dims_of(past, {1}));
        const auto growth = std::make_shared<v1::Maximum>(missing_blocks, zero);
        const auto growth_shape = make_try_fold<v0::Concat>(
            OutputVector{dims_of(raw, {0}), one, growth, v0::Constant::create(element::i32, Shape{1}, {head_size})},
            0);
        const auto zeros =
            std::make_shared<v3::Broadcast>(v0::Constant::create(o.precision, Shape{}, {0.0f}), growth_shape);
        cache = std::make_shared<v0::Concat>(OutputVector{cache, zeros}, 2);
    }

    const auto empty_rope = [&](const std::vector<size_t>& axes) {
        const auto shape = make_try_fold<v0::Concat>(OutputVector{dims_of(raw, axes), zero}, 0);
        return std::make_shared<v3::Broadcast>(v0::Constant::create(o.precision, Shape{}, {0.f}), shape);
    };
    const auto axis = v0::Constant::create(element::i64, Shape{1}, {1});
    OutputVector inputs(In::COUNT_DSA);
    inputs[In::INDEX_QUERY] =
        std::make_shared<v1::Transpose>(query, v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3}));
    inputs[In::RAW_INDEX_KEYS] =
        std::make_shared<v0::Unsqueeze>(raw, v0::Constant::create(element::i64, Shape{1}, {2}));
    inputs[In::ROPE_COS] = inputs[In::ROPE_SIN] = empty_rope({0, 1});
    inputs[In::KEY_LENGTH] = key_length_i32;
    inputs[In::Q_NORM_WEIGHT] = v0::Constant::create(o.precision, Shape{head_size}, {1.f});
    inputs[In::K_NORM_WEIGHT] = v0::Constant::create(o.precision, Shape{head_size}, {1.f});
    inputs[In::BLOCK_INDEX_KEYS_CACHE] = cache;
    inputs[In::PAST_INCOMPLETE_RAW_K] = std::make_shared<v0::Unsqueeze>(params.at(4), axis);
    inputs[In::PAST_INCOMPLETE_ROPE] = empty_rope({0});
    inputs[In::POOL_APE] = v0::Constant::create(o.precision, Shape{head_size, key_block_size}, {0.25f});
    inputs[In::HEAD_WEIGHTS] = params.at(5);
    op_internal::QSAIndexer::Config config;
    config.key_block_size = key_block_size;
    config.block_topk = token_budget / key_block_size;
    config.indexer_head_dim = head_size;
    config.indexer_rotary_dim = 0;
    config.dsa_kpool = true;
    config.scale = 1.f;
    config.query_norm = config.query_rope = false;
    const auto fused = std::make_shared<op_internal::QSAIndexer>(inputs, config);
    fused->set_friendly_name("indexer");
    Output<Node> blocks = std::make_shared<v0::Squeeze>(fused->output(Out::BLOCK_INDEX_KEYS_CACHE), axis);
    if (padding) {
        blocks = std::make_shared<v8::Slice>(blocks, zero, needed_blocks, one, one);
    }
    blocks.get_node()->set_friendly_name("prepare.0");
    const auto tail = std::make_shared<v0::Squeeze>(fused->output(Out::PAST_INCOMPLETE_RAW_K), axis);
    tail->set_friendly_name("prepare.1");
    return std::make_shared<Model>(OutputVector{fused->output(Out::SELECTED_BLOCK_INDICES),
                                                fused->output(Out::SELECTED_BLOCK_COUNT),
                                                blocks,
                                                tail},
                                   params);
}

class FuseDSAIndexerFusedTest : public TransformationTestsF, public testing::WithParamInterface<FusedCase> {};

TEST_P(FuseDSAIndexerFusedTest, FusesToQSAIndexerInDsaKpoolMode) {
    const auto& [name, o, padding] = GetParam();
    model = make_model(o);
    model_ref = make_reference(o, padding);
    manager.register_pass<pass::FuseQSAIndexer>(padding);
    manager.register_pass<pass::FuseDSAIndexer>(padding);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    disable_result_friendly_names_check();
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
