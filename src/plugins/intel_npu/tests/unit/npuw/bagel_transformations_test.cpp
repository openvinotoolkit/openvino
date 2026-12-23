// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/core.hpp"
#include "pipelines/bagel/bagel_utils.hpp"
#include "pipelines/bagel/transformations/convert_index_copy_to_scatter_update.hpp"
#include "pipelines/bagel/transformations/fold_key_padding_mask.hpp"
#include "pipelines/bagel/transformations/output_new_kv_only.hpp"
#include "pipelines/bagel/transformations/remove_result_by_name.hpp"

namespace {

namespace bagel = ov::npuw::bagel;

std::shared_ptr<ov::op::v0::Parameter> make_param(const std::string& name,
                                                  const ov::element::Type& type,
                                                  const ov::PartialShape& shape) {
    auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
    param->output(0).set_names({name});
    return param;
}

std::shared_ptr<ov::Model> make_index_copy_model(
    const ov::PartialShape& data_shape,
    int64_t index_len,
    int64_t update_rows,
    int64_t axis_val = 0,
    ov::op::v12::ScatterElementsUpdate::Reduction reduction = ov::op::v12::ScatterElementsUpdate::Reduction::NONE) {
    ov::PartialShape updates_shape = data_shape;
    updates_shape[0] = update_rows;
    auto data = make_param("data", ov::element::f32, data_shape);
    auto index = make_param("index", ov::element::i64, {index_len});
    auto updates = make_param("updates", ov::element::f32, updates_shape);
    auto bcast = std::make_shared<ov::op::v1::Broadcast>(index,
                                                         std::make_shared<ov::op::v3::ShapeOf>(updates),
                                                         ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    auto seu = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        data,
        bcast,
        updates,
        ov::op::v0::Constant::create(ov::element::i64, {}, {axis_val}),
        reduction);
    seu->set_friendly_name("index_copy_0");
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(seu)},
                                       ov::ParameterVector{data, index, updates});
}

std::shared_ptr<ov::Model> make_index_copy_ref_model(const ov::Shape& data_shape, int64_t index_len) {
    ov::Shape updates_shape = data_shape;
    updates_shape[0] = static_cast<std::size_t>(index_len);
    auto data = make_param("data", ov::element::f32, data_shape);
    auto index = make_param("index", ov::element::i64, {index_len});
    auto updates = make_param("updates", ov::element::f32, updates_shape);

    int64_t row = 1;
    std::vector<int64_t> full_shape{0};
    for (std::size_t d = 1; d < data_shape.size(); ++d) {
        row *= static_cast<int64_t>(data_shape[d]);
        full_shape.push_back(static_cast<int64_t>(data_shape[d]));
    }
    const std::vector<int64_t> row_shape{0, row};

    const auto flat = [](const ov::Output<ov::Node>& value, const std::vector<int64_t>& shape) {
        return std::make_shared<ov::op::v1::Reshape>(
                   value,
                   ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape),
                   true)
            ->output(0);
    };
    const auto zero_idx = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    const auto dim0 = ov::op::v0::Constant::create(ov::element::i64, {}, {static_cast<int64_t>(data_shape[0])});
    const auto is_neg = std::make_shared<ov::op::v1::Less>(index, zero_idx);
    const auto shifted = std::make_shared<ov::op::v1::Add>(index, dim0);
    const auto norm_index = std::make_shared<ov::op::v1::Select>(is_neg, shifted, index);

    const auto scatter =
        std::make_shared<ov::op::v3::ScatterUpdate>(flat(data, row_shape),
                                                    norm_index,
                                                    flat(updates, row_shape),
                                                    ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    const auto result = flat(scatter, full_shape).get_node_shared_ptr();
    result->set_friendly_name("index_copy_0");
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(result)},
                                       ov::ParameterVector{data, index, updates});
}

std::shared_ptr<ov::Model> make_sdpa_model(const ov::element::Type& qk_type,
                                           const std::string& mask_name = "attention_mask",
                                           bool causal = false,
                                           int64_t head_dim = 4) {
    auto q = make_param("q", qk_type, {1, 2, 4, head_dim});
    auto k = make_param("k", qk_type, {1, 2, 8, head_dim});
    auto v = make_param("v", qk_type, {1, 2, 8, head_dim});
    auto mask = make_param(mask_name, qk_type, {1, 1, 4, 8});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, causal);
    sdpa->set_friendly_name("sdpa_0");
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                       ov::ParameterVector{q, k, v, mask});
}

std::shared_ptr<ov::Model> make_folded_sdpa_ref_model(const ov::element::Type& qk_type, int64_t head_dim = 4) {
    const auto i64_const = [](const std::vector<std::size_t>& values) {
        return ov::op::v0::Constant::create(ov::element::i64, {values.size()}, values);
    };
    auto q = make_param("q", qk_type, {1, 2, 4, head_dim});
    auto k = make_param("k", qk_type, {1, 2, 8, head_dim});
    auto v = make_param("v", qk_type, {1, 2, 8, head_dim});
    auto mask = make_param("attention_mask", qk_type, {1, 1, 4, 8});

    const double sdpa_scale = std::sqrt(double(head_dim + 1));
    auto q_scale = ov::op::v0::Constant::create(qk_type, {}, {sdpa_scale / std::sqrt(double(head_dim))});
    auto q_scaled = std::make_shared<ov::op::v1::Multiply>(q, q_scale);
    auto ones = ov::op::v0::Constant::create(qk_type, {1, 2, 4, 1}, {1});
    auto q_new = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{q_scaled, ones}, 3);

    auto row = std::make_shared<ov::op::v8::Slice>(mask,
                                                   i64_const({0, 0, 0, 0}),
                                                   i64_const({1, 1, 1, 8}),
                                                   i64_const({1, 1, 1, 1}));
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(row, i64_const({1, 1, 8, 1}), false);
    auto clamped = std::make_shared<ov::op::v0::Clamp>(reshaped,
                                                       -static_cast<double>(bagel::kFoldedMaskBiasLimit),
                                                       static_cast<double>(bagel::kFoldedMaskBiasLimit));
    auto scaled =
        std::make_shared<ov::op::v1::Multiply>(clamped, ov::op::v0::Constant::create(qk_type, {}, {sdpa_scale}));
    auto column_b = std::make_shared<ov::op::v3::Broadcast>(scaled, i64_const({1, 2, 8, 1}));
    auto k_new = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{k, column_b}, 3);

    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q_new, k_new, v, false);
    sdpa->set_friendly_name("sdpa_0");
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                       ov::ParameterVector{q, k, v, mask});
}

// --- ConvertIndexCopyToScatterUpdate ----------------------------------------

class ConvertIndexCopyToScatterUpdateTest : public TransformationTestsF {
public:
    ConvertIndexCopyToScatterUpdateTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<bagel::ConvertIndexCopyToScatterUpdate>();
    }
};

TEST_F(ConvertIndexCopyToScatterUpdateTest, Rewrites2DRowScatter) {
    model = make_index_copy_model({4, 8}, 2, 2);
    model_ref = make_index_copy_ref_model({4, 8}, 2);
}

TEST_F(ConvertIndexCopyToScatterUpdateTest, Rewrites3DRowFlatteningScatter) {
    model = make_index_copy_model({4, 2, 4}, 2, 2);
    model_ref = make_index_copy_ref_model({4, 2, 4}, 2);
}

TEST_F(ConvertIndexCopyToScatterUpdateTest, NormalizesConstantNegativeIndex) {
    {
        auto data = make_param("data", ov::element::f32, {4, 8});
        auto updates = make_param("updates", ov::element::f32, {1, 8});
        auto neg_index = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
        auto bcast = std::make_shared<ov::op::v1::Broadcast>(neg_index,
                                                             std::make_shared<ov::op::v3::ShapeOf>(updates),
                                                             ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
        auto seu = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
            data,
            bcast,
            updates,
            ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        seu->set_friendly_name("index_copy_0");
        model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(seu)},
                                            ov::ParameterVector{data, updates});
    }
    {
        auto data = make_param("data", ov::element::f32, {4, 8});
        auto updates = make_param("updates", ov::element::f32, {1, 8});
        const auto flat = [](const ov::Output<ov::Node>& value) {
            return std::make_shared<ov::op::v1::Reshape>(value,
                                                         ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 8}),
                                                         true)
                ->output(0);
        };
        auto norm_index = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
        auto scatter =
            std::make_shared<ov::op::v3::ScatterUpdate>(flat(data),
                                                        norm_index,
                                                        flat(updates),
                                                        ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        auto result = flat(scatter).get_node_shared_ptr();
        result->set_friendly_name("index_copy_0");
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(result)},
                                                ov::ParameterVector{data, updates});
    }
}

TEST_F(ConvertIndexCopyToScatterUpdateTest, IdempotentOnRewrittenGraph) {
    model = make_index_copy_ref_model({4, 8}, 2);
}

TEST_F(ConvertIndexCopyToScatterUpdateTest, SkipsSingletonIndexBroadcastAcrossMultipleRows) {
    model = make_index_copy_model({4, 8}, 1, 2);
}

TEST_F(ConvertIndexCopyToScatterUpdateTest, SkipsNonZeroAxis) {
    model = make_index_copy_model({4, 8}, 2, 2, 1);
}

TEST_F(ConvertIndexCopyToScatterUpdateTest, SkipsNonNoneReduction) {
    model = make_index_copy_model({4, 8}, 2, 2, 0, ov::op::v12::ScatterElementsUpdate::Reduction::SUM);
}

TEST(BagelTransformationsNumericalTest, ConvertIndexCopyToScatterUpdateMatchesReferenceNumerically) {
    const auto devices = ov::Core().get_available_devices();
    if (std::find(devices.begin(), devices.end(), "CPU") == devices.end()) {
        GTEST_SKIP() << "the CPU plugin is needed to evaluate the rewritten model";
    }

    const auto eval_model = [](const std::shared_ptr<ov::Model>& model,
                               const std::vector<float>& data_vals,
                               const std::vector<int64_t>& idx_vals,
                               const std::vector<float>& upd_vals) {
        ov::Core core;
        auto req = core.compile_model(model, "CPU").create_infer_request();
        for (const auto& input : req.get_compiled_model().inputs()) {
            auto t = req.get_tensor(input);
            const auto name = input.get_any_name();
            if (name == "data") {
                std::copy(data_vals.begin(), data_vals.end(), t.data<float>());
            } else if (name == "index") {
                std::copy(idx_vals.begin(), idx_vals.end(), t.data<int64_t>());
            } else if (name == "updates") {
                std::copy(upd_vals.begin(), upd_vals.end(), t.data<float>());
            }
        }
        req.infer();
        const auto out = req.get_output_tensor();
        return std::vector<float>(out.data<float>(), out.data<float>() + out.get_size());
    };

    // 1. 2D and 3D row-flattening scatter with negative and positive indices
    for (const ov::PartialShape& shape : {ov::PartialShape{4, 8}, ov::PartialShape{4, 2, 4}}) {
        auto ref_model = make_index_copy_model(shape, 2, 2);
        auto rewritten = ref_model->clone();

        ov::pass::Manager manager;
        manager.register_pass<bagel::ConvertIndexCopyToScatterUpdate>();
        ASSERT_TRUE(manager.run_passes(rewritten));
        EXPECT_FALSE(manager.run_passes(rewritten));

        std::vector<float> data(4 * 8);
        for (std::size_t i = 0; i < data.size(); ++i) {
            data[i] = -static_cast<float>(i + 1);
        }
        std::vector<float> updates(2 * 8);
        for (std::size_t i = 0; i < updates.size(); ++i) {
            updates[i] = static_cast<float>(i + 1);
        }
        const std::vector<int64_t> indices{-1, 1};
        const auto expected = eval_model(ref_model, data, indices, updates);
        const auto actual = eval_model(rewritten, data, indices, updates);
        EXPECT_EQ(actual, expected) << "shape=" << shape;
        // Verify row 3 (index -1) received update row 0
        for (std::size_t c = 0; c < 8; ++c) {
            EXPECT_FLOAT_EQ(actual[3 * 8 + c], static_cast<float>(c + 1));
        }
    }

    // 2. Constant negative index {-1}
    {
        auto data = make_param("data", ov::element::f32, {4, 8});
        auto updates = make_param("updates", ov::element::f32, {1, 8});
        auto neg_index = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
        auto bcast = std::make_shared<ov::op::v1::Broadcast>(neg_index,
                                                             std::make_shared<ov::op::v3::ShapeOf>(updates),
                                                             ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
        auto seu = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
            data,
            bcast,
            updates,
            ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        auto ref_model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(seu)},
                                                     ov::ParameterVector{data, updates});
        auto rewritten = ref_model->clone();

        ov::pass::Manager manager;
        manager.register_pass<bagel::ConvertIndexCopyToScatterUpdate>();
        ASSERT_TRUE(manager.run_passes(rewritten));

        std::vector<float> data_vals(4 * 8, 0.f);
        std::vector<float> upd_vals(8, 7.f);
        EXPECT_EQ(eval_model(rewritten, data_vals, {}, upd_vals), eval_model(ref_model, data_vals, {}, upd_vals));
    }
}

// --- FoldKeyPaddingMask -----------------------------------------------------

class FoldKeyPaddingMaskTest : public TransformationTestsF {
public:
    FoldKeyPaddingMaskTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<bagel::FoldKeyPaddingMask>();
    }
};

TEST_F(FoldKeyPaddingMaskTest, RewritesF32Attention) {
    model = make_sdpa_model(ov::element::f32);
    model_ref = make_folded_sdpa_ref_model(ov::element::f32);
}

TEST_F(FoldKeyPaddingMaskTest, IdempotentOnFoldedAttention) {
    model = make_folded_sdpa_ref_model(ov::element::f32);
}

TEST_F(FoldKeyPaddingMaskTest, SkipsFp16Attention) {
    model = make_sdpa_model(ov::element::f16);
}

TEST_F(FoldKeyPaddingMaskTest, SkipsCausalAttention) {
    model = make_sdpa_model(ov::element::f32, "attention_mask", true);
}

TEST_F(FoldKeyPaddingMaskTest, SkipsNonExternalMask) {
    model = make_sdpa_model(ov::element::f32, "custom_mask", false);
}

TEST_F(TransformationTestsF, FoldKeyPaddingMaskSkipsExcessiveBiasLimit) {
    model = make_sdpa_model(ov::element::f32);
    manager.register_pass<bagel::FoldKeyPaddingMask>(20000.0);
}

// --- OutputNewKVOnly --------------------------------------------------------

class OutputNewKVOnlyTest : public TransformationTestsF {
public:
    OutputNewKVOnlyTest() {
        comparator.enable(FunctionsComparator::TENSOR_NAMES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        // OutputNewKVOnly redirects Result nodes from Concat to new_kv, changing the Result input node.
        disable_result_friendly_names_check();
        manager.register_pass<bagel::OutputNewKVOnly>();
    }
};

TEST_F(OutputNewKVOnlyTest, RedirectsMatchingPresentOutput) {
    {
        auto past = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
        auto new_kv = make_param("new_key", ov::element::f32, {1, 2, 2, 8});
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, new_kv}, 2);
        concat->output(0).set_names({"present.0.key"});
        model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat)},
                                            ov::ParameterVector{past, new_kv});
    }
    {
        auto past = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
        auto new_kv = make_param("new_key", ov::element::f32, {1, 2, 2, 8});
        new_kv->output(0).add_names({"present.0.key"});
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(new_kv)},
                                                ov::ParameterVector{past, new_kv});
    }
}

TEST_F(OutputNewKVOnlyTest, KeepsNonPresentAliasOnOriginalConcat) {
    auto past = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
    auto new_kv = make_param("new_key", ov::element::f32, {1, 2, 2, 8});
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, new_kv}, 2);
    concat->output(0).set_names({"present.0.key", "internal_alias"});
    auto m = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat)},
                                         ov::ParameterVector{past, new_kv});

    ov::pass::Manager pass_mgr;
    pass_mgr.register_pass<bagel::OutputNewKVOnly>();
    EXPECT_TRUE(pass_mgr.run_passes(m));
    EXPECT_EQ(m->output(0).get_names().count("present.0.key"), 1u);
    EXPECT_EQ(m->output(0).get_names().count("internal_alias"), 0u);
    EXPECT_EQ(concat->output(0).get_names().count("present.0.key"), 0u);
    EXPECT_EQ(concat->output(0).get_names().count("internal_alias"), 1u);
    EXPECT_FALSE(pass_mgr.run_passes(m));

    // Satisfy TransformationTestsF::TearDown with the already-redirected model (also checks idempotency)
    model = m;
}

TEST_F(OutputNewKVOnlyTest, IdempotentOnRedirectedOutput) {
    auto past = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
    auto new_kv = make_param("new_key", ov::element::f32, {1, 2, 2, 8});
    new_kv->output(0).add_names({"present.0.key"});
    model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(new_kv)},
                                        ov::ParameterVector{past, new_kv});
}

TEST_F(OutputNewKVOnlyTest, SkipsMismatchedSuffix) {
    auto past = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
    auto new_kv = make_param("new_val", ov::element::f32, {1, 2, 2, 8});
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, new_kv}, 2);
    concat->output(0).set_names({"present.0.value"});
    model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat)},
                                        ov::ParameterVector{past, new_kv});
}

TEST_F(OutputNewKVOnlyTest, SkipsSecondConsumerOfSharedNewKV) {
    {
        auto past0 = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
        auto past1 = make_param("past_key_values.1.key", ov::element::f32, {1, 2, 4, 8});
        auto shared_new = make_param("shared_new", ov::element::f32, {1, 2, 2, 8});
        auto concat0 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past0, shared_new}, 2);
        concat0->output(0).set_names({"present.0.key"});
        auto concat1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past1, shared_new}, 2);
        concat1->output(0).set_names({"present.1.key"});
        model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat0),
                                                             std::make_shared<ov::op::v0::Result>(concat1)},
                                            ov::ParameterVector{past0, past1, shared_new});
    }
    {
        auto past0 = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
        auto past1 = make_param("past_key_values.1.key", ov::element::f32, {1, 2, 4, 8});
        auto shared_new = make_param("shared_new", ov::element::f32, {1, 2, 2, 8});
        shared_new->output(0).add_names({"present.0.key"});
        auto concat1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past1, shared_new}, 2);
        concat1->output(0).set_names({"present.1.key"});
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(shared_new),
                                                                 std::make_shared<ov::op::v0::Result>(concat1)},
                                                ov::ParameterVector{past0, past1, shared_new});
    }
}

// --- RemoveResultByName -----------------------------------------------------

class RemoveResultByNameTest : public TransformationTestsF {
public:
    RemoveResultByNameTest() {
        comparator.enable(FunctionsComparator::TENSOR_NAMES);
    }

protected:
    void SetUp() override {
        // RemoveResultByName changes the number of model Results, which CopyTensorNamesToRefModel
        // and CheckUniqueNames in TransformationTestsF do not support; run InitNodeInfo, the pass,
        // check_rt_info, and FunctionsComparator directly.
        manager.register_pass<ov::pass::InitNodeInfo>();
        manager.register_pass<bagel::RemoveResultByName>("logits");
    }

    void TearDown() override {
        ASSERT_NE(model, nullptr);
        if (!model_ref) {
            model_ref = model->clone();
        }
        manager.run_passes(model);
        OV_ASSERT_NO_THROW(check_rt_info(model));
        const auto res = comparator.compare(model, model_ref);
        ASSERT_TRUE(res.valid) << res.message;
    }
};

TEST_F(RemoveResultByNameTest, RemovesOnlyMatchingResult) {
    {
        auto x = make_param("x", ov::element::f32, {2, 4});
        auto zero = ov::op::v0::Constant::create(ov::element::f32, {1}, {0.f});
        zero->output(0).set_names({"zero"});
        auto logits = std::make_shared<ov::op::v1::Add>(x, zero);
        logits->output(0).set_names({"logits"});
        auto keep = std::make_shared<ov::op::v1::Add>(x, zero);
        keep->output(0).set_names({"hidden_states"});
        model = std::make_shared<ov::Model>(
            ov::ResultVector{std::make_shared<ov::op::v0::Result>(logits), std::make_shared<ov::op::v0::Result>(keep)},
            ov::ParameterVector{x});
    }
    {
        auto x = make_param("x", ov::element::f32, {2, 4});
        auto zero = ov::op::v0::Constant::create(ov::element::f32, {1}, {0.f});
        zero->output(0).set_names({"zero"});
        auto keep = std::make_shared<ov::op::v1::Add>(x, zero);
        keep->output(0).set_names({"hidden_states"});
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(keep)},
                                                ov::ParameterVector{x});
    }
}

TEST_F(RemoveResultByNameTest, IdempotentWhenTargetResultAbsent) {
    auto x = make_param("x", ov::element::f32, {2, 4});
    auto zero = ov::op::v0::Constant::create(ov::element::f32, {1}, {0.f});
    zero->output(0).set_names({"zero"});
    auto keep = std::make_shared<ov::op::v1::Add>(x, zero);
    keep->output(0).set_names({"hidden_states"});
    model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(keep)},
                                        ov::ParameterVector{x});
}

}  // namespace
