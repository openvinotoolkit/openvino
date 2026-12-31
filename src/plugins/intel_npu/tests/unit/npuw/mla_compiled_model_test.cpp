// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "gqa_compiled_model.hpp"
#include "intel_npu/config/npuw.hpp"
#include "llm_test_helpers.hpp"
#include "npuw_transformations/decompose_mla.hpp"
#include "npuw_transformations/reshape_to_static_gqa.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "partitioning/online/group.hpp"
#include "partitioning/online/snapshot.hpp"
#include "partitioning/patterns/gqa.hpp"
#include "transformations/op_conversions/multi_head_latent_attention_decomposition.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"

namespace {

using ov::op::internal::GroupQueryAttention;
using ov::op::internal::MultiHeadLatentAttention;
using ov::op::v0::Constant;
using ov::op::v0::Parameter;
using ov::op::v0::Result;
using ov::test::npuw::NullPlugin;

constexpr int64_t kHeads = 2;
constexpr int64_t kWidth = 8;
constexpr int64_t kValueWidth = 5;
constexpr int64_t kValueOffset = 2;
constexpr float kScale = 0.25f;

std::shared_ptr<Parameter> make_param(const char* name, ov::element::Type type, const ov::PartialShape& shape) {
    auto p = std::make_shared<Parameter>(type, shape);
    p->set_friendly_name(name);
    p->output(0).set_names({name});
    return p;
}

template <class Op>
size_t count_ops(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ordered_ops();
    return static_cast<size_t>(std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<Op>(op);
    }));
}

std::shared_ptr<ov::Model> build_mla_model(size_t batch,
                                           size_t seq,
                                           std::optional<int64_t> past_len,
                                           bool has_past = true,
                                           std::optional<int32_t> const_total = std::nullopt) {
    const auto b = static_cast<int64_t>(batch);
    const auto s = static_cast<int64_t>(seq);
    auto query = make_param("query", ov::element::f32, {b, s, kHeads * kWidth});
    auto key = make_param("key", ov::element::f32, {b, s, kWidth});
    auto seqlens = make_param("last_row", ov::element::i32, {b});

    ov::ParameterVector params{query, key};
    ov::Output<ov::Node> past = Constant::create(ov::element::f32, ov::Shape{0}, {});
    if (has_past) {
        auto past_dim = past_len ? ov::Dimension(*past_len) : ov::Dimension::dynamic();
        auto past_param = make_param("history", ov::element::f32, {b, 1, past_dim, kWidth});
        params.push_back(past_param);
        past = past_param;
    }
    params.push_back(seqlens);

    ov::Output<ov::Node> total;
    if (const_total.has_value()) {
        total = Constant::create<int32_t>(ov::element::i32, ov::Shape{1}, {*const_total});
    } else {
        auto total_param = make_param("total", ov::element::i32, {});
        params.push_back(total_param);
        total = total_param;
    }

    auto mla = std::make_shared<MultiHeadLatentAttention>(
        ov::OutputVector{query, key, past, seqlens, total},
        MultiHeadLatentAttention::Config{kHeads, kValueWidth, kValueOffset, kScale});
    mla->set_friendly_name("mla_0");

    auto out_res = std::make_shared<Result>(mla->output(0));
    out_res->set_friendly_name("attn_out");
    out_res->output(0).set_names({"attn_out"});
    auto present_res = std::make_shared<Result>(mla->output(1));
    present_res->set_friendly_name("updated_history");
    present_res->output(0).set_names({"updated_history"});

    auto model = std::make_shared<ov::Model>(ov::ResultVector{out_res, present_res}, params, "mla_test_model");
    model->validate_nodes_and_infer_types();
    return model;
}

std::shared_ptr<ov::Model> build_hybrid_gqa_mla_model(const char* gqa_k_name = "k_hist",
                                                      const char* gqa_v_name = "v_hist",
                                                      const char* mla_past_name = "latent_history",
                                                      const char* gqa_pk_name = "k_next",
                                                      const char* gqa_pv_name = "v_next",
                                                      const char* mla_present_name = "updated_latent") {
    const auto fp = ov::element::f32;
    auto q = make_param("q", fp, {1, kHeads, 1, kWidth});
    auto k = make_param("k", fp, {1, 1, 1, kWidth});
    auto past_k = make_param(gqa_k_name, fp, {1, 1, -1, kWidth});
    auto past_v = make_param(gqa_v_name, fp, {1, 1, -1, kWidth});
    auto latent = make_param(mla_past_name, fp, {1, 1, -1, kWidth});
    auto gl = make_param("gqa_lengths", ov::element::i32, {1});
    auto gt = make_param("gqa_total", ov::element::i32, {});
    auto ml = make_param("mla_lengths", ov::element::i32, {1});
    auto mt = make_param("mla_total", ov::element::i32, {});

    auto gqa = std::make_shared<GroupQueryAttention>(ov::OutputVector{q, k, k, past_k, past_v, gl, gt},
                                                     kHeads,
                                                     1,
                                                     kScale,
                                                     false,
                                                     false);
    gqa->set_friendly_name("gqa_0");
    auto key_3d =
        std::make_shared<ov::op::v1::Reshape>(k,
                                              Constant::create<int64_t>(ov::element::i64, ov::Shape{3}, {1, 1, kWidth}),
                                              false);
    auto mla = std::make_shared<MultiHeadLatentAttention>(
        ov::OutputVector{gqa->output(0), key_3d, latent, ml, mt},
        MultiHeadLatentAttention::Config{kHeads, kValueWidth, kValueOffset, kScale});
    mla->set_friendly_name("mla_0");

    auto out_res = std::make_shared<Result>(mla->output(0));
    out_res->set_friendly_name("out");
    out_res->output(0).set_names({"out"});
    auto mla_res = std::make_shared<Result>(mla->output(1));
    mla_res->set_friendly_name(mla_present_name);
    mla_res->output(0).set_names({mla_present_name});
    auto pk_res = std::make_shared<Result>(gqa->output(1));
    pk_res->set_friendly_name(gqa_pk_name);
    pk_res->output(0).set_names({gqa_pk_name});
    auto pv_res = std::make_shared<Result>(gqa->output(2));
    pv_res->set_friendly_name(gqa_pv_name);
    pv_res->output(0).set_names({gqa_pv_name});

    auto model = std::make_shared<ov::Model>(ov::ResultVector{out_res, mla_res, pk_res, pv_res},
                                             ov::ParameterVector{q, k, past_k, past_v, latent, gl, gt, ml, mt},
                                             "hybrid_gqa_mla_model");
    model->validate_nodes_and_infer_types();
    return model;
}

struct CountingFakeInnerState {
    std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> tensors;
    size_t infer_calls = 0;
};

class CountingFakeInnerSyncInferRequest final : public ov::ISyncInferRequest {
public:
    CountingFakeInnerSyncInferRequest(const std::shared_ptr<const ov::ICompiledModel>& compiled_model,
                                      std::shared_ptr<CountingFakeInnerState> state)
        : ov::ISyncInferRequest(compiled_model),
          m_state(std::move(state)) {}

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override {
        const auto& name = port.get_node()->get_friendly_name();
        auto& tensor = m_state->tensors[name];
        if (!tensor) {
            ov::Shape shape;
            if (port.get_partial_shape().is_static()) {
                shape = port.get_shape();
            } else {
                for (const auto& dim : port.get_partial_shape()) {
                    shape.push_back(dim.is_static() ? static_cast<size_t>(dim.get_length()) : 0u);
                }
            }
            tensor = ov::get_tensor_impl(ov::Tensor(port.get_element_type(), shape));
            if (tensor->get_byte_size() > 0) {
                std::memset(tensor->data(), 0, tensor->get_byte_size());
            }
        }
        return tensor;
    }

    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override {
        m_state->tensors[port.get_node()->get_friendly_name()] = tensor;
    }

    void check_tensors() const override {}

    void infer() override {
        ++m_state->infer_calls;
    }

    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }

private:
    std::shared_ptr<CountingFakeInnerState> m_state;
};

class CountingFakeInnerCompiledModel final : public ov::npuw::ICompiledModel {
public:
    CountingFakeInnerCompiledModel(const std::shared_ptr<ov::Model>& model,
                                   const std::shared_ptr<const ov::IPlugin>& plugin,
                                   std::shared_ptr<CountingFakeInnerState> state)
        : ov::npuw::ICompiledModel(model, plugin),
          m_state(std::move(state)) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return {};
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&) const override {
        return {};
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return std::make_shared<CountingFakeInnerSyncInferRequest>(shared_from_this(), m_state);
    }

private:
    std::shared_ptr<CountingFakeInnerState> m_state;
};

class CountingFakeSubCompiledModel final : public ov::ICompiledModel {
public:
    CountingFakeSubCompiledModel(const std::shared_ptr<ov::Model>& model,
                                 const std::shared_ptr<const ov::IPlugin>& plugin,
                                 std::shared_ptr<CountingFakeInnerState> state)
        : ov::ICompiledModel(model, plugin),
          m_state(std::move(state)) {}

    void export_model(std::ostream& s) const override {
        s << "mock_submodel_blob";
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return {};
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        if (name == ov::execution_devices.name()) {
            return std::vector<std::string>{"CPU"};
        }
        return ov::Any("");
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return std::make_shared<CountingFakeInnerSyncInferRequest>(shared_from_this(), m_state);
    }

private:
    std::shared_ptr<CountingFakeInnerState> m_state;
};

ov::npuw::GQACompiledModel::CompiledModelFactory make_counting_factory(
    std::shared_ptr<CountingFakeInnerState> state,
    std::shared_ptr<ov::Model>* captured_model = nullptr) {
    return [state, captured_model](const std::shared_ptr<ov::Model>& model,
                                   const std::shared_ptr<const ov::IPlugin>& plugin,
                                   const ov::AnyMap&) -> std::shared_ptr<ov::npuw::ICompiledModel> {
        if (captured_model != nullptr) {
            *captured_model = model;
        }
        return std::make_shared<CountingFakeInnerCompiledModel>(model, plugin, state);
    };
}

ov::Output<const ov::Node> find_port(const std::vector<ov::Output<const ov::Node>>& ports, const std::string& name) {
    auto it = std::find_if(ports.begin(), ports.end(), [&](const auto& port) {
        return port.get_node()->get_friendly_name() == name;
    });
    OPENVINO_ASSERT(it != ports.end(), "Port '", name, "' not found");
    return *it;
}

ov::SoPtr<ov::ITensor> make_f32_tensor(const ov::Shape& shape, float base = 1.0f) {
    auto tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f32, shape));
    auto* data = tensor->data<float>();
    for (size_t i = 0; i < tensor->get_size(); ++i) {
        data[i] = base + static_cast<float>(i);
    }
    return tensor;
}

ov::SoPtr<ov::ITensor> make_i32_tensor(const ov::Shape& shape, const std::vector<int32_t>& vals) {
    auto tensor = ov::get_tensor_impl(ov::Tensor(ov::element::i32, shape));
    OPENVINO_ASSERT(tensor->get_size() == vals.size());
    std::copy(vals.begin(), vals.end(), tensor->data<int32_t>());
    return tensor;
}

}  // namespace

namespace {

struct NpuwMlaDecompCase {
    std::string name;
    size_t batch;
    size_t seq;
    std::optional<int64_t> past_len;
    bool has_past;
    std::optional<int64_t> expected_static_len;  // nullopt => dynamic fallback to common decomposition
};

std::shared_ptr<ov::Model> build_npuw_mla_decomp_ref(const NpuwMlaDecompCase& c) {
    struct ReferenceBuilder : ov::pass::MultiHeadLatentAttentionDecomposition {
        explicit ReferenceBuilder(std::optional<int64_t> static_len) : fixed_len(static_len) {}
        using ov::pass::MultiHeadLatentAttentionDecomposition::decompose;

    protected:
        KVCacheOutputs construct_kvcache(const ov::Output<ov::Node>& past,
                                         const ov::Output<ov::Node>& key,
                                         const ov::Output<ov::Node>& past_rows,
                                         const ov::Output<ov::Node>& total,
                                         const ov::Output<ov::Node>& total_rows,
                                         bool single_batch) override {
            if (!fixed_len.has_value()) {
                return ov::pass::MultiHeadLatentAttentionDecomposition::construct_kvcache(past,
                                                                                          key,
                                                                                          past_rows,
                                                                                          total,
                                                                                          total_rows,
                                                                                          single_batch);
            }
            const int64_t len = *fixed_len;
            const auto static_total = register_new_node(Constant::create(ov::element::i64, ov::Shape{1}, {len}));
            const auto present =
                past.get_node() != nullptr ? write_kvcache(past, key, past_rows, static_total, single_batch) : key;
            const auto zero_scalar = register_new_node(Constant::create(ov::element::i64, ov::Shape{}, {0}));
            const auto one_scalar = register_new_node(Constant::create(ov::element::i64, ov::Shape{}, {1}));
            const auto len_scalar = register_new_node(Constant::create(ov::element::i64, ov::Shape{}, {len}));
            const auto row_pos =
                register_new_node<ov::op::v4::Range>(zero_scalar, len_scalar, one_scalar, ov::element::i64);
            const auto row_pos_4d = register_new_node<ov::op::v1::Reshape>(
                row_pos,
                register_new_node(Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {1, 1, len, 1})),
                false);
            const auto total_rows_4d = register_new_node<ov::op::v1::Reshape>(
                total_rows,
                register_new_node(Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {-1, 1, 1, 1})),
                false);
            const auto valid_rows = register_new_node<ov::op::v1::Less>(row_pos_4d, total_rows_4d);
            const auto sdpa_kv = register_new_node<ov::op::v1::Select>(
                valid_rows,
                present,
                register_new_node(Constant::create(present.get_element_type(), ov::Shape{}, {0})));
            return {present, sdpa_kv};
        }

        std::optional<int64_t> fixed_len;
    };

    auto ref = build_mla_model(c.batch, c.seq, c.past_len, c.has_past);
    std::shared_ptr<MultiHeadLatentAttention> mla;
    for (const auto& op : ref->get_ordered_ops()) {
        if (auto typed = ov::as_type_ptr<MultiHeadLatentAttention>(op)) {
            mla = std::move(typed);
            break;
        }
    }
    OPENVINO_ASSERT(mla != nullptr);
    ReferenceBuilder builder(c.expected_static_len);
    auto outputs = builder.decompose(mla);
    for (size_t i = 0; i < outputs.size(); ++i) {
        outputs[i].get_node_shared_ptr()->set_friendly_name(
            i == 0 ? mla->get_friendly_name() : mla->get_friendly_name() + "." + std::to_string(i));
    }
    ov::replace_node(mla, outputs);
    ref->validate_nodes_and_infer_types();
    return ref;
}

class NPUWMLADecompositionTransformTest : public TransformationTestsF,
                                          public ::testing::WithParamInterface<NpuwMlaDecompCase> {
public:
    NPUWMLADecompositionTransformTest() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string getTestCaseName(const ::testing::TestParamInfo<NpuwMlaDecompCase>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& c = GetParam();
        model = build_mla_model(c.batch, c.seq, c.past_len, c.has_past);
        model_ref = build_npuw_mla_decomp_ref(c);
        manager.register_pass<ov::npuw::MultiHeadLatentAttentionDecomposition>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (HasFailure()) {
            return;
        }
        const auto& c = GetParam();
        if (c.expected_static_len.has_value()) {
            EXPECT_FALSE(model->is_dynamic());
            EXPECT_EQ(
                model->output(1).get_shape(),
                (ov::Shape{c.batch, 1, static_cast<size_t>(*c.expected_static_len), static_cast<size_t>(kWidth)}));
        } else {
            EXPECT_TRUE(model->output(1).get_partial_shape()[2].is_dynamic());
        }
    }
};

TEST_P(NPUWMLADecompositionTransformTest, LowersAsExpected) {}

INSTANTIATE_TEST_SUITE_P(
    NPUWMLADecompositionTest,
    NPUWMLADecompositionTransformTest,
    ::testing::Values(NpuwMlaDecompCase{"StaticPast", 2, 3, 8, true, 8},
                      NpuwMlaDecompCase{"AbsentPast", 2, 3, std::nullopt, false, 3},
                      NpuwMlaDecompCase{"DynamicPastRetainsGrowth", 1, 2, std::nullopt, true, std::nullopt}),
    NPUWMLADecompositionTransformTest::getTestCaseName);

TEST(NPUWMLADecompositionTest, RejectsQueryExceedingStaticCapacity) {
    auto bad_cap = build_mla_model(/*batch=*/1, /*seq=*/5, /*past_len=*/4, /*has_past=*/true);
    ov::pass::Manager bad_mgr;
    bad_mgr.register_pass<ov::npuw::MultiHeadLatentAttentionDecomposition>();
    EXPECT_THROW(bad_mgr.run_passes(bad_cap), ov::Exception);
}

std::shared_ptr<ov::Model> build_hybrid_sliding_model(ov::Dimension mla_dim,
                                                      ov::Dimension gqa1_dim,
                                                      ov::Dimension gqa2_dim) {
    // Hybrid [layer 0: MLA, layer 1: sliding GQA, layer 2: full GQA] with rt_info sliding_window_layers="[1]".
    const auto fp = ov::element::f32;
    auto q_mla = make_param("q_mla", fp, {1, 1, kHeads * kWidth});
    auto k_mla = make_param("k_mla", fp, {1, 1, kWidth});
    auto past_mla = make_param("latent_0", fp, {1, 1, mla_dim, kWidth});
    auto ml = make_param("mla_len", ov::element::i32, {1});
    auto mt = make_param("mla_total", ov::element::i32, {});
    auto mla = std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{q_mla, k_mla, past_mla, ml, mt},
                                                          MultiHeadLatentAttention::Config{kHeads, kWidth, 0, kScale});

    auto q_gqa1 = std::make_shared<ov::op::v1::Reshape>(
        mla->output(0),
        Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {1, kHeads, 1, kWidth}),
        false);
    auto k1 = make_param("k1", fp, {1, 1, 1, kWidth});
    auto pk1 = make_param("k_hist_1", fp, {1, 1, gqa1_dim, kWidth});
    auto pv1 = make_param("v_hist_1", fp, {1, 1, gqa1_dim, kWidth});
    auto gl1 = make_param("gl1", ov::element::i32, {1});
    auto gt1 = make_param("gt1", ov::element::i32, {});
    auto gqa1 = std::make_shared<GroupQueryAttention>(ov::OutputVector{q_gqa1, k1, k1, pk1, pv1, gl1, gt1},
                                                      kHeads,
                                                      1,
                                                      kScale,
                                                      false,
                                                      false);

    auto q_gqa2 = std::make_shared<ov::op::v1::Reshape>(
        gqa1->output(0),
        Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {1, kHeads, 1, kWidth}),
        false);
    auto k2 = make_param("k2", fp, {1, 1, 1, kWidth});
    auto pk2 = make_param("k_hist_2", fp, {1, 1, gqa2_dim, kWidth});
    auto pv2 = make_param("v_hist_2", fp, {1, 1, gqa2_dim, kWidth});
    auto gl2 = make_param("gl2", ov::element::i32, {1});
    auto gt2 = make_param("gt2", ov::element::i32, {});
    auto gqa2 = std::make_shared<GroupQueryAttention>(ov::OutputVector{q_gqa2, k2, k2, pk2, pv2, gl2, gt2},
                                                      kHeads,
                                                      1,
                                                      kScale,
                                                      false,
                                                      false);

    auto model = std::make_shared<ov::Model>(
        ov::OutputVector{gqa2->output(0),
                         mla->output(1),
                         gqa1->output(1),
                         gqa1->output(2),
                         gqa2->output(1),
                         gqa2->output(2)},
        ov::ParameterVector{q_mla, k_mla, past_mla, ml, mt, k1, pk1, pv1, gl1, gt1, k2, pk2, pv2, gl2, gt2});
    model->set_rt_info("[1]", "framework", "sliding_window_layers");
    model->set_rt_info("16", "framework", "sliding_window_size");
    model->validate_nodes_and_infer_types();
    return model;
}

}  // namespace

class ReshapeToStaticMLATransformTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::npuw::ReshapeToStaticGQA>(/*max_seq_len=*/64);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (!HasFailure() && check_model) {
            check_model(model);
        }
    }
    std::function<void(const std::shared_ptr<ov::Model>&)> check_model;
};

TEST_F(ReshapeToStaticMLATransformTest, DiscoversArbitraryNamesAndCountsMLAInHybridSlidingLayerOrdinals) {
    model = build_hybrid_sliding_model(ov::Dimension::dynamic(), ov::Dimension::dynamic(), ov::Dimension::dynamic());
    model_ref = build_hybrid_sliding_model(64, 16, 64);
    check_model = [](const std::shared_ptr<ov::Model>& transformed) {
        const auto& params = transformed->get_parameters();
        EXPECT_EQ(params[2]->get_partial_shape(), ov::PartialShape({1, 1, 64, kWidth}));
        EXPECT_EQ(params[6]->get_partial_shape(), ov::PartialShape({1, 1, 16, kWidth}));
        EXPECT_EQ(params[7]->get_partial_shape(), ov::PartialShape({1, 1, 16, kWidth}));
        EXPECT_EQ(params[11]->get_partial_shape(), ov::PartialShape({1, 1, 64, kWidth}));
        EXPECT_EQ(params[12]->get_partial_shape(), ov::PartialShape({1, 1, 64, kWidth}));
    };
}

TEST(ReshapeToStaticMLATest, RejectsInvalidDynamicAxisOnMLAPast) {
    auto model = build_mla_model(/*batch=*/1, /*seq=*/1, /*past_len=*/8, /*has_past=*/true);
    model->get_parameters()[2]->set_partial_shape(ov::PartialShape{1, 1, 8, ov::Dimension::dynamic()});
    model->validate_nodes_and_infer_types();

    ov::npuw::ReshapeToStaticGQA pass(/*max_seq_len=*/16);
    EXPECT_THROW(pass.run_on_model(model), ov::Exception);
}

TEST(MLACompiledModelTest, StaticOuterPastAllowsORTGrowthForRuntimeAndConstantTotalIdentically) {
    auto plugin = std::make_shared<NullPlugin>();

    for (const auto& props :
         std::vector<ov::AnyMap>{{{"NPUW_DEVICES", "CPU"}},
                                 {{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}}}) {
        auto state = std::make_shared<CountingFakeInnerState>();
        std::shared_ptr<ov::Model> inner;
        auto model = build_mla_model(/*batch=*/1, /*seq=*/1, /*past_len=*/4, /*has_past=*/true);
        auto compiled =
            std::make_shared<ov::npuw::GQACompiledModel>(model, plugin, props, make_counting_factory(state, &inner));
        ASSERT_NE(inner, nullptr);
        EXPECT_FALSE(inner->is_dynamic());
        EXPECT_EQ(count_ops<MultiHeadLatentAttention>(inner), 0u);
        EXPECT_EQ(inner->get_parameters()[2]->get_shape()[2], 5u);

        auto req = compiled->create_infer_request();
        req->set_tensor(find_port(compiled->inputs(), "history"),
                        make_f32_tensor({1, 1, 4, static_cast<size_t>(kWidth)}));

        req->set_tensor(find_port(compiled->inputs(), "last_row"), make_i32_tensor({1}, {2}));
        req->set_tensor(find_port(compiled->inputs(), "total"), make_i32_tensor({}, {3}));
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "updated_history"))->get_shape()[2], 4u);

        req->set_tensor(find_port(compiled->inputs(), "last_row"), make_i32_tensor({1}, {4}));
        req->set_tensor(find_port(compiled->inputs(), "total"), make_i32_tensor({}, {5}));
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "updated_history"))->get_shape()[2], 5u);

        // Constant total=5 matches runtime total=5 identically (inner capacity 5, output length 5).
        auto const_state = std::make_shared<CountingFakeInnerState>();
        std::shared_ptr<ov::Model> const_inner;
        auto const_model =
            build_mla_model(/*batch=*/1, /*seq=*/1, /*past_len=*/4, /*has_past=*/true, /*const_total=*/5);
        auto const_compiled =
            std::make_shared<ov::npuw::GQACompiledModel>(const_model,
                                                         plugin,
                                                         props,
                                                         make_counting_factory(const_state, &const_inner));
        ASSERT_NE(const_inner, nullptr);
        EXPECT_FALSE(const_inner->is_dynamic());
        EXPECT_EQ(const_inner->get_parameters()[2]->get_shape()[2], 5u);
        auto const_req = const_compiled->create_infer_request();
        const_req->set_tensor(find_port(const_compiled->inputs(), "history"),
                              make_f32_tensor({1, 1, 4, static_cast<size_t>(kWidth)}));
        const_req->set_tensor(find_port(const_compiled->inputs(), "last_row"), make_i32_tensor({1}, {4}));
        ASSERT_NO_THROW(const_req->infer());
        EXPECT_EQ(const_req->get_tensor(find_port(const_compiled->outputs(), "updated_history"))->get_shape()[2], 5u);
    }

    // Explicit lower ceiling MAX_CONTEXT_LEN=8 on L=8, S=3 keeps inner capacity 8.
    auto cap_state = std::make_shared<CountingFakeInnerState>();
    std::shared_ptr<ov::Model> cap_inner;
    auto cap_compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        build_mla_model(/*batch=*/1, /*seq=*/3, /*past_len=*/8, /*has_past=*/true),
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(cap_state, &cap_inner));
    ASSERT_NE(cap_inner, nullptr);
    EXPECT_EQ(cap_inner->get_parameters()[2]->get_shape()[2], 8u);
}

TEST(MLACompiledModelTest, UnfoldDefaultUsesCompiledLatentCacheCapacity) {
    const auto unfold = [](std::optional<int64_t> past,
                           uint32_t capacity,
                           bool force = false,
                           std::optional<ov::Dimension> unspecialized = std::nullopt) {
        auto model = build_mla_model(1, 1, past);
        model->get_parameters().front()->set_friendly_name("input_hidden_states");
        if (unspecialized) {
            model->get_parameters()[2]->set_partial_shape({1, 1, *unspecialized, kWidth});
            model->add_results({std::make_shared<Result>(
                std::make_shared<ov::op::v3::ShapeOf>(model->get_results()[1]->input_value(0)))});
            model->validate_nodes_and_infer_types();
        }
        ov::AnyMap props{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", capacity}};
        if (force) {
            props["NPUW_UNFOLD_IREQS"] = "YES";
        }
        bool value = false;
        const auto factory = make_counting_factory(std::make_shared<CountingFakeInnerState>());
        ov::npuw::GQACompiledModel compiled(model,
                                            std::make_shared<NullPlugin>(),
                                            props,
                                            [&](const auto& inner, const auto& plugin, const ov::AnyMap& effective) {
                                                value = effective.at("NPUW_UNFOLD_IREQS").as<bool>();
                                                return factory(inner, plugin, effective);
                                            });
        return value;
    };
    EXPECT_TRUE(unfold(std::nullopt, 8192));
    EXPECT_FALSE(unfold(std::nullopt, 8193));
    EXPECT_FALSE(unfold(32768, 32768));
    EXPECT_TRUE(unfold(32768, 32768, true));
    EXPECT_TRUE(unfold(std::nullopt, 8192, false, ov::Dimension(0, 8192)));
    EXPECT_FALSE(unfold(std::nullopt, 8192, false, ov::Dimension(0, 32768)));
    EXPECT_FALSE(unfold(std::nullopt, 8192, false, ov::Dimension::dynamic()));
}

TEST(MLACompiledModelTest, UnsafeViewsAndInternalConsumersFallBackWithoutReshapingOrLowering) {
    auto plugin = std::make_shared<NullPlugin>();
    auto expect_unspecialized = [&](const std::shared_ptr<ov::Model>& model, const char* label) {
        SCOPED_TRACE(label);
        auto state = std::make_shared<CountingFakeInnerState>();
        std::shared_ptr<ov::Model> inner;
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            plugin,
            ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
            make_counting_factory(state, &inner));
        ASSERT_NE(inner, nullptr);
        EXPECT_EQ(count_ops<MultiHeadLatentAttention>(inner), 1u);
        for (size_t i = 0; i < model->get_parameters().size(); ++i) {
            EXPECT_EQ(inner->get_parameters()[i]->get_partial_shape(), model->get_parameters()[i]->get_partial_shape());
        }
    };

    // 1. Untraceable Add on seqlens_k.
    {
        auto m = build_mla_model(1, 1, std::nullopt, true);
        auto mla = m->get_results()[0]->input_value(0).get_node_shared_ptr();
        auto add_len =
            std::make_shared<ov::op::v1::Add>(mla->input_value(3),
                                              Constant::create<int32_t>(ov::element::i32, ov::Shape{1}, {0}));
        mla->input(3).replace_source_output(add_len->output(0));
        m->validate_nodes_and_infer_types();
        expect_unspecialized(m, "Add(seqlens_k)");
    }

    // 2. Abs(total) arbitrary unary op.
    {
        auto m = build_mla_model(1, 1, std::nullopt, true);
        auto mla = m->get_results()[0]->input_value(0).get_node_shared_ptr();
        auto abs_total = std::make_shared<ov::op::v0::Abs>(mla->input_value(4));
        mla->input(4).replace_source_output(abs_total->output(0));
        m->validate_nodes_and_infer_types();
        expect_unspecialized(m, "Abs(total)");
    }

    // 3. Narrowing Convert(i64 -> i32) on total.
    {
        auto m = build_mla_model(1, 1, std::nullopt, true);
        auto mla = m->get_results()[0]->input_value(0).get_node_shared_ptr();
        auto wide_total = make_param("wide_total", ov::element::i64, {});
        auto narrow = std::make_shared<ov::op::v0::Convert>(wide_total, ov::element::i32);
        mla->input(4).replace_source_output(narrow->output(0));
        m->remove_parameter(m->get_parameters().back());
        m->add_parameters({wide_total});
        m->validate_nodes_and_infer_types();
        expect_unspecialized(m, "Convert(i64->i32) on total");
    }

    // 4. Transpose on MLA past_kv.
    {
        auto m = build_mla_model(1, 1, std::nullopt, true);
        auto mla = m->get_results()[0]->input_value(0).get_node_shared_ptr();
        auto transposed_past = make_param("transposed_past", ov::element::f32, {1, 1, kWidth, -1});
        auto trans = std::make_shared<ov::op::v1::Transpose>(
            transposed_past,
            Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2}));
        mla->input(2).replace_source_output(trans->output(0));
        m->replace_parameter(2, transposed_past);
        m->validate_nodes_and_infer_types();
        expect_unspecialized(m, "Transpose on past_kv");
    }

    // 5. Multi-dim Reshape([2, 2] -> [4]) on seqlens_k.
    {
        auto m = build_mla_model(4, 1, std::nullopt, true);
        auto mla = m->get_results()[0]->input_value(0).get_node_shared_ptr();
        auto grid_len = make_param("grid_len", ov::element::i32, {2, 2});
        auto flat =
            std::make_shared<ov::op::v1::Reshape>(grid_len,
                                                  Constant::create<int64_t>(ov::element::i64, ov::Shape{1}, {-1}),
                                                  false);
        mla->input(3).replace_source_output(flat->output(0));
        m->replace_parameter(3, grid_len);
        m->validate_nodes_and_infer_types();
        expect_unspecialized(m, "Reshape([2,2]->[4]) on seqlens_k");
    }

    // 6. Internal ShapeOf(present) consumer sees logical rows, not padded capacity.
    {
        auto m = build_mla_model(1, 1, 4, true);
        auto present = m->get_results()[1]->input_value(0);
        m->add_results({std::make_shared<Result>(std::make_shared<ov::op::v3::ShapeOf>(present))});
        m->validate_nodes_and_infer_types();
        expect_unspecialized(m, "ShapeOf(present)");
    }

    // 7. Non-exclusive past_kv shared with ShapeOf(past).
    {
        auto m = build_mla_model(1, 1, std::nullopt, true);
        m->add_results({std::make_shared<Result>(std::make_shared<ov::op::v3::ShapeOf>(m->get_parameters()[2]))});
        m->validate_nodes_and_infer_types();
        expect_unspecialized(m, "Shared past_kv");
    }
}

TEST(MLACompiledModelTest, PrepareLowersOnlyValidatedMLANodesToStaticInnerModel) {
    auto plugin = std::make_shared<NullPlugin>();
    auto state = std::make_shared<CountingFakeInnerState>();
    std::shared_ptr<ov::Model> captured_inner;

    auto model = build_mla_model(/*batch=*/2, /*seq=*/3, /*past_len=*/std::nullopt, /*has_past=*/true);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(state, &captured_inner));

    ASSERT_NE(captured_inner, nullptr);
    EXPECT_FALSE(captured_inner->is_dynamic());
    EXPECT_EQ(count_ops<MultiHeadLatentAttention>(captured_inner), 0u);
    EXPECT_EQ(compiled->get_property("NPUW_LLM_MAX_CONTEXT_LEN").as<uint32_t>(), 8u);

    // Outer runtime model stays un-decomposed and dynamic.
    EXPECT_EQ(count_ops<MultiHeadLatentAttention>(std::const_pointer_cast<ov::Model>(compiled->get_runtime_model())),
              1u);
    EXPECT_TRUE(find_port(compiled->inputs(), "history").get_partial_shape().is_dynamic());
}

TEST(MLACompiledModelTest, PreExecutionValidationBlocksInvalidCallsBeforeInnerInfer) {
    auto plugin = std::make_shared<NullPlugin>();
    auto state = std::make_shared<CountingFakeInnerState>();

    // Dynamic past model, B=2, S=1, capacity=8.
    auto model = build_mla_model(/*batch=*/2, /*seq=*/1, /*past_len=*/std::nullopt, /*has_past=*/true);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(state));
    auto req = compiled->create_infer_request();

    const auto q_port = find_port(compiled->inputs(), "query");
    const auto k_port = find_port(compiled->inputs(), "key");
    const auto past_port = find_port(compiled->inputs(), "history");
    const auto seqlens_port = find_port(compiled->inputs(), "last_row");
    const auto total_port = find_port(compiled->inputs(), "total");

    req->set_tensor(q_port, make_f32_tensor({2, 1, static_cast<size_t>(kHeads * kWidth)}));
    req->set_tensor(k_port, make_f32_tensor({2, 1, static_cast<size_t>(kWidth)}));

    // 1. Capacity overflow: total = 9 > capacity = 8 -> rejected before inner infer.
    req->set_tensor(past_port, make_f32_tensor({2, 1, 8, static_cast<size_t>(kWidth)}));
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {8, 8}));
    req->set_tensor(total_port, make_i32_tensor({}, {9}));
    EXPECT_THROW(req->infer(), ov::Exception);
    EXPECT_EQ(state->infer_calls, 0u);

    // 2. Missing past row: past_len = 1, S = 1, total = 3, seqlens_k = {2, 2} (needs past_rows = 2 > 1).
    req->set_tensor(past_port, make_f32_tensor({2, 1, 1, static_cast<size_t>(kWidth)}));
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {2, 2}));
    req->set_tensor(total_port, make_i32_tensor({}, {3}));
    EXPECT_THROW(req->infer(), ov::Exception);
    EXPECT_EQ(state->infer_calls, 0u);

    // 3. Negative seqlens_k -> rejected before inner infer.
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {-1, 1}));
    req->set_tensor(total_port, make_i32_tensor({}, {2}));
    EXPECT_THROW(req->infer(), ov::Exception);
    EXPECT_EQ(state->infer_calls, 0u);

    // 4. Non-positive total -> rejected before inner infer.
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {0, 0}));
    req->set_tensor(total_port, make_i32_tensor({}, {0}));
    EXPECT_THROW(req->infer(), ov::Exception);
    EXPECT_EQ(state->infer_calls, 0u);

    // 5. The last row is outside the public present allocation.
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {2, 1}));
    req->set_tensor(total_port, make_i32_tensor({}, {2}));
    EXPECT_THROW(req->infer(), ov::Exception);
    EXPECT_EQ(state->infer_calls, 0u);

    // 6. Valid step (past_len = 1, S = 1, seqlens_k = {1, 0}, total = 2) -> runs inner infer.
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {1, 0}));
    req->set_tensor(total_port, make_i32_tensor({}, {2}));
    ASSERT_NO_THROW(req->infer());
    EXPECT_EQ(state->infer_calls, 1u);
    EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "updated_history"))->get_shape(),
              (ov::Shape{2, 1, 2, static_cast<size_t>(kWidth)}));

    // 7. Chunk S=2 with B=1: total < S and growing total != past_len + S must be rejected.
    auto chunk_state = std::make_shared<CountingFakeInnerState>();
    auto chunk_model = build_mla_model(/*batch=*/1, /*seq=*/2, /*past_len=*/std::nullopt, /*has_past=*/true);
    auto chunk_compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        chunk_model,
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(chunk_state));
    auto chunk_req = chunk_compiled->create_infer_request();
    chunk_req->set_tensor(find_port(chunk_compiled->inputs(), "history"),
                          make_f32_tensor({1, 1, 2, static_cast<size_t>(kWidth)}));
    chunk_req->set_tensor(find_port(chunk_compiled->inputs(), "last_row"), make_i32_tensor({1}, {0}));
    chunk_req->set_tensor(find_port(chunk_compiled->inputs(), "total"), make_i32_tensor({}, {1}));
    EXPECT_THROW(chunk_req->infer(), ov::Exception);  // total=1 < S=2
    chunk_req->set_tensor(find_port(chunk_compiled->inputs(), "last_row"), make_i32_tensor({1}, {2}));
    chunk_req->set_tensor(find_port(chunk_compiled->inputs(), "total"), make_i32_tensor({}, {3}));
    EXPECT_THROW(chunk_req->infer(), ov::Exception);  // growing total=3 != past_len(2) + S(2)
    EXPECT_EQ(chunk_state->infer_calls, 0u);

    // 8. Non-first chunk with S > 1 and B > 1 must be rejected.
    auto b2_chunk_state = std::make_shared<CountingFakeInnerState>();
    auto b2_chunk_model = build_mla_model(/*batch=*/2, /*seq=*/2, /*past_len=*/std::nullopt, /*has_past=*/true);
    auto b2_chunk_compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        b2_chunk_model,
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(b2_chunk_state));
    auto b2_chunk_req = b2_chunk_compiled->create_infer_request();
    b2_chunk_req->set_tensor(find_port(b2_chunk_compiled->inputs(), "history"),
                             make_f32_tensor({2, 1, 2, static_cast<size_t>(kWidth)}));
    b2_chunk_req->set_tensor(find_port(b2_chunk_compiled->inputs(), "last_row"), make_i32_tensor({2}, {3, 3}));
    b2_chunk_req->set_tensor(find_port(b2_chunk_compiled->inputs(), "total"), make_i32_tensor({}, {4}));
    EXPECT_THROW(b2_chunk_req->infer(), ov::Exception);
    EXPECT_EQ(b2_chunk_state->infer_calls, 0u);
}

TEST(MLACompiledModelTest, FirstPromptDoesNotConflateSEqualsTotalWithCapacity) {
    auto plugin = std::make_shared<NullPlugin>();
    auto state = std::make_shared<CountingFakeInnerState>();

    // B=2, S=3, capacity=8, empty dynamic past (past_len=0), right-padded first prompt (total=3 == S < capacity=8).
    auto model = build_mla_model(/*batch=*/2, /*seq=*/3, /*past_len=*/std::nullopt, /*has_past=*/true);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(state));
    auto req = compiled->create_infer_request();

    req->set_tensor(find_port(compiled->inputs(), "query"),
                    make_f32_tensor({2, 3, static_cast<size_t>(kHeads * kWidth)}));
    req->set_tensor(find_port(compiled->inputs(), "key"), make_f32_tensor({2, 3, static_cast<size_t>(kWidth)}));
    req->set_tensor(find_port(compiled->inputs(), "history"),
                    ov::get_tensor_impl(ov::Tensor(ov::element::f32, {2, 1, 0, static_cast<size_t>(kWidth)})));
    req->set_tensor(find_port(compiled->inputs(), "last_row"), make_i32_tensor({2}, {2, 1}));
    req->set_tensor(find_port(compiled->inputs(), "total"), make_i32_tensor({}, {3}));

    ASSERT_NO_THROW(req->infer());
    EXPECT_EQ(state->infer_calls, 1u);
    EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "updated_history"))->get_shape(),
              (ov::Shape{2, 1, 3, static_cast<size_t>(kWidth)}));
}

TEST(MLACompiledModelTest, ShrinkingPastZeroesStaleTailInPrivateBufferForBatch2) {
    auto plugin = std::make_shared<NullPlugin>();
    auto state = std::make_shared<CountingFakeInnerState>();

    auto model = build_mla_model(/*batch=*/2, /*seq=*/1, /*past_len=*/std::nullopt, /*has_past=*/true);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(state));
    auto req = compiled->create_infer_request();

    const auto past_port = find_port(compiled->inputs(), "history");
    const auto seqlens_port = find_port(compiled->inputs(), "last_row");
    const auto total_port = find_port(compiled->inputs(), "total");

    // Step 1: populate rows [0..4] for both batches with non-zero values.
    req->set_tensor(past_port, make_f32_tensor({2, 1, 5, static_cast<size_t>(kWidth)}, /*base=*/10.0f));
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {5, 4}));
    req->set_tensor(total_port, make_i32_tensor({}, {6}));
    ASSERT_NO_THROW(req->infer());

    // Step 2: shrink past to length 1; rows [1..7] in the inner private buffer must be zeroed.
    req->set_tensor(past_port, make_f32_tensor({2, 1, 1, static_cast<size_t>(kWidth)}, /*base=*/1.0f));
    req->set_tensor(seqlens_port, make_i32_tensor({2}, {1, 1}));
    req->set_tensor(total_port, make_i32_tensor({}, {2}));
    ASSERT_NO_THROW(req->infer());

    const auto& inner_past = state->tensors.at("history");
    ASSERT_EQ(inner_past->get_shape(), (ov::Shape{2, 1, 8, static_cast<size_t>(kWidth)}));
    const auto* data = inner_past->data<float>();
    const size_t D = static_cast<size_t>(kWidth);
    for (size_t b = 0; b < 2; ++b) {
        for (size_t r = 1; r < 8; ++r) {
            for (size_t d = 0; d < D; ++d) {
                EXPECT_FLOAT_EQ(data[(b * 8 + r) * D + d], 0.0f) << "stale value at b=" << b << " r=" << r;
            }
        }
    }
}

TEST(MLACompiledModelTest, BatchedCopyKvCachePrefixHandlesAxis2AndAxis3AndEmpty) {
    // Axis 2, B=2
    auto src2 = make_f32_tensor({2, 2, 3, 4}, 1.0f);
    auto dst2 = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {2, 2, 5, 4}));
    std::memset(dst2->data(), 0, dst2->get_byte_size());
    ov::npuw::GQAInferRequest::copy_kv_cache_prefix(src2, dst2, 2);
    for (size_t b = 0; b < 2; ++b) {
        for (size_t h = 0; h < 2; ++h) {
            for (size_t r = 0; r < 3; ++r) {
                for (size_t d = 0; d < 4; ++d) {
                    EXPECT_FLOAT_EQ(dst2->data<float>()[((b * 2 + h) * 5 + r) * 4 + d],
                                    src2->data<float>()[((b * 2 + h) * 3 + r) * 4 + d]);
                }
            }
        }
    }

    // Axis 3, B=2
    auto src3 = make_f32_tensor({2, 2, 4, 3}, 1.0f);
    auto dst3 = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {2, 2, 4, 5}));
    std::memset(dst3->data(), 0, dst3->get_byte_size());
    ov::npuw::GQAInferRequest::copy_kv_cache_prefix(src3, dst3, 3);
    for (size_t b = 0; b < 2; ++b) {
        for (size_t h = 0; h < 2; ++h) {
            for (size_t r = 0; r < 4; ++r) {
                for (size_t c = 0; c < 3; ++c) {
                    EXPECT_FLOAT_EQ(dst3->data<float>()[((b * 2 + h) * 4 + r) * 5 + c],
                                    src3->data<float>()[((b * 2 + h) * 4 + r) * 3 + c]);
                }
            }
        }
    }

    // Empty source (length 0 along axis 2, matching batch/heads/width) must be a clean no-op.
    auto empty_src = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {2, 2, 0, 4}));
    EXPECT_NO_THROW(ov::npuw::GQAInferRequest::copy_kv_cache_prefix(empty_src, dst2, 2));
}

TEST(MLACompiledModelTest, HybridIndependentLayerLengthsWithArbitraryNames) {
    auto plugin = std::make_shared<NullPlugin>();
    auto state = std::make_shared<CountingFakeInnerState>();

    auto model = build_hybrid_gqa_mla_model("k_hist", "v_hist", "m_hist", "k_next", "v_next", "m_next");
    auto total_map = ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(model);
    EXPECT_EQ(total_map.at("k_next"), "gqa_total");
    EXPECT_EQ(total_map.at("v_next"), "gqa_total");
    EXPECT_EQ(total_map.at("m_next"), "mla_total");

    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        plugin,
        ov::AnyMap{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}},
        make_counting_factory(state));
    auto req = compiled->create_infer_request();

    req->set_tensor(find_port(compiled->inputs(), "q"),
                    make_f32_tensor({1, static_cast<size_t>(kHeads), 1, static_cast<size_t>(kWidth)}));
    req->set_tensor(find_port(compiled->inputs(), "k"), make_f32_tensor({1, 1, 1, static_cast<size_t>(kWidth)}));
    req->set_tensor(find_port(compiled->inputs(), "k_hist"), make_f32_tensor({1, 1, 2, static_cast<size_t>(kWidth)}));
    req->set_tensor(find_port(compiled->inputs(), "v_hist"), make_f32_tensor({1, 1, 2, static_cast<size_t>(kWidth)}));
    req->set_tensor(find_port(compiled->inputs(), "m_hist"), make_f32_tensor({1, 1, 5, static_cast<size_t>(kWidth)}));
    req->set_tensor(find_port(compiled->inputs(), "gqa_lengths"), make_i32_tensor({1}, {2}));
    req->set_tensor(find_port(compiled->inputs(), "gqa_total"), make_i32_tensor({}, {3}));
    req->set_tensor(find_port(compiled->inputs(), "mla_lengths"), make_i32_tensor({1}, {5}));
    req->set_tensor(find_port(compiled->inputs(), "mla_total"), make_i32_tensor({}, {6}));

    ASSERT_NO_THROW(req->infer());
    EXPECT_EQ(state->infer_calls, 1u);
    EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "k_next"))->get_shape(),
              (ov::Shape{1, 1, 3, static_cast<size_t>(kWidth)}));
    EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "v_next"))->get_shape(),
              (ov::Shape{1, 1, 3, static_cast<size_t>(kWidth)}));
    EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "m_next"))->get_shape(),
              (ov::Shape{1, 1, 6, static_cast<size_t>(kWidth)}));
}

TEST(MLACompiledModelTest, CallerBoundShortPresentUsesKnownOwnTotalOnUnboundFirstPromptAndAcrossORC) {
    // First prompt (S=3, total=3) with dynamic past NEVER explicitly bound by caller:
    // caller-bound shorter present buffers (length 0 or 5 < capacity 8) must resize to
    // known per-output total=3, both before and after ORC export/import.
    auto plugin = std::make_shared<NullPlugin>();
    auto model = build_mla_model(/*batch=*/1, /*seq=*/3, /*past_len=*/std::nullopt, /*has_past=*/true);

    auto static_clone = model->clone();
    ov::npuw::ReshapeToStaticGQA(/*max_seq_len=*/8).run_on_model(static_clone);
    {
        ov::pass::Manager mgr;
        mgr.register_pass<ov::npuw::MultiHeadLatentAttentionDecomposition>();
        mgr.run_passes(static_clone);
        static_clone->validate_nodes_and_infer_types();
    }

    auto state = std::make_shared<CountingFakeInnerState>();
    auto mock_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto fake_sub_compiled = std::make_shared<CountingFakeSubCompiledModel>(static_clone, plugin, state);
    plugin->set_core(mock_core);

    ON_CALL(*mock_core, get_property(testing::_, testing::_, testing::_)).WillByDefault(testing::Return(ov::Any("")));
    ON_CALL(*mock_core, get_property(testing::_, testing::StrEq(ov::available_devices.name()), testing::_))
        .WillByDefault(testing::Return(ov::Any(std::vector<std::string>{})));
    ON_CALL(*mock_core, get_supported_property(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Return(ov::AnyMap{}));
    ON_CALL(*mock_core,
            compile_model(testing::An<const std::shared_ptr<const ov::Model>&>(),
                          testing::An<const std::string&>(),
                          testing::An<const ov::AnyMap&>()))
        .WillByDefault(testing::Return(ov::SoPtr<ov::ICompiledModel>(fake_sub_compiled)));
    ON_CALL(
        *mock_core,
        import_model(testing::An<std::istream&>(), testing::An<const std::string&>(), testing::An<const ov::AnyMap&>()))
        .WillByDefault(testing::Return(ov::SoPtr<ov::ICompiledModel>(fake_sub_compiled)));

    ov::AnyMap props{{"NPUW_DEVICES", "CPU"},
                     {"NPUW_ONLINE_PIPELINE", "NONE"},
                     {"NPUW_FALLBACK_EXEC", "NO"},
                     {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}};
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(model, plugin, props);

    std::stringstream blob;
    ASSERT_NO_THROW(compiled->export_model(blob));
    auto imported = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
        ov::npuw::ICompiledModel::import_model(blob, plugin, props));
    ASSERT_NE(imported, nullptr);

    const size_t D = static_cast<size_t>(kWidth);
    for (const auto& cm : {compiled, imported}) {
        auto req = cm->create_infer_request();
        const auto present_port = find_port(cm->outputs(), "updated_history");
        // Do NOT bind "history" (dynamic past left absent on first prompt).
        req->set_tensor(find_port(cm->inputs(), "last_row"), make_i32_tensor({1}, {2}));
        req->set_tensor(find_port(cm->inputs(), "total"), make_i32_tensor({}, {3}));

        // Bound length 5 (> total 3, < capacity 8): shrinks to 3.
        auto bound5 = make_f32_tensor({1, 1, 5, D});
        req->set_tensor(present_port, bound5);
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(present_port)._ptr, bound5._ptr);
        EXPECT_EQ(bound5->get_shape(), (ov::Shape{1, 1, 3, D}));

        // Bound length 0 (OV-owned tensor): resizes to 3.
        auto bound0 = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {1, 1, 0, D}));
        req->set_tensor(present_port, bound0);
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(present_port)._ptr, bound0._ptr);
        EXPECT_EQ(bound0->get_shape(), (ov::Shape{1, 1, 3, D}));

        // Full-capacity caller buffer (length 8 == capacity) must still honor runtime
        // logical length (3) and survive full(8) -> short(3) -> full(8) transitions
        // without shrinking the inner request buffer.
        auto bound8 = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {1, 1, 8, D}));
        req->set_tensor(present_port, bound8);
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(present_port)._ptr, bound8._ptr);
        EXPECT_EQ(bound8->get_shape(), (ov::Shape{1, 1, 3, D}));

        const auto past_port = find_port(cm->inputs(), "history");
        req->set_tensor(past_port, make_f32_tensor({1, 1, 5, D}));
        req->set_tensor(find_port(cm->inputs(), "last_row"), make_i32_tensor({1}, {7}));
        req->set_tensor(find_port(cm->inputs(), "total"), make_i32_tensor({}, {8}));
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(present_port)._ptr, bound8._ptr);
        EXPECT_EQ(bound8->get_shape(), (ov::Shape{1, 1, 8, D}));

        req->set_tensor(past_port, make_f32_tensor({1, 1, 0, D}));
        req->set_tensor(find_port(cm->inputs(), "last_row"), make_i32_tensor({1}, {2}));
        req->set_tensor(find_port(cm->inputs(), "total"), make_i32_tensor({}, {3}));
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(present_port)._ptr, bound8._ptr);
        EXPECT_EQ(bound8->get_shape(), (ov::Shape{1, 1, 3, D}));

        req->set_tensor(past_port, make_f32_tensor({1, 1, 5, D}));
        req->set_tensor(find_port(cm->inputs(), "last_row"), make_i32_tensor({1}, {7}));
        req->set_tensor(find_port(cm->inputs(), "total"), make_i32_tensor({}, {8}));
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(present_port)._ptr, bound8._ptr);
        EXPECT_EQ(bound8->get_shape(), (ov::Shape{1, 1, 8, D}));

        // Overflow still rejected on imported model.
        req->set_tensor(find_port(cm->inputs(), "last_row"), make_i32_tensor({1}, {8}));
        req->set_tensor(find_port(cm->inputs(), "total"), make_i32_tensor({}, {9}));
        EXPECT_THROW(req->infer(), ov::Exception);
    }
}

class LoweredMLAPartitioningTest : public ::testing::TestWithParam<bool> {};

TEST_P(LoweredMLAPartitioningTest, IsolatesSharedLatentCache) {
    auto lowered = build_mla_model(/*batch=*/1, /*seq=*/3, /*past_len=*/8, /*has_past=*/true);
    const bool whole_row = GetParam();
    if (whole_row) {
        auto mla = lowered->get_results()[0]->get_input_node_shared_ptr(0);
        ov::replace_node(
            mla,
            std::make_shared<MultiHeadLatentAttention>(mla->input_values(),
                                                       MultiHeadLatentAttention::Config{kHeads, kWidth, 0, kScale}));
    }
    {
        ov::pass::Manager mgr;
        mgr.register_pass<ov::npuw::MultiHeadLatentAttentionDecomposition>();
        mgr.run_passes(lowered);
        lowered->validate_nodes_and_infer_types();
    }
    auto snapshot = std::make_shared<ov::npuw::online::Snapshot>(lowered);
    snapshot->buildGraph();

    ov::pass::GraphRewrite rewr;
    rewr.add_matcher<ov::npuw::patterns::attn::MLA>(snapshot, "attn");
    rewr.run_on_model(lowered);

    bool isolated_sdpa = false;
    bool isolated_v_slice = false;
    bool isolated_scatter = false;
    for (const auto& [node, group] : *snapshot->getNodeToGroupMap()) {
        EXPECT_FALSE(ov::op::util::is_parameter(node) && group->isolatedTag() == "attn");
        EXPECT_FALSE(ov::op::util::is_constant(node) && group->isolatedTag() == "attn");
        if (ov::is_type<ov::op::v13::ScaledDotProductAttention>(node)) {
            EXPECT_EQ(group->isolatedTag(), "attn");
            isolated_sdpa = true;
        } else if (ov::is_type<ov::op::v8::Slice>(node)) {
            EXPECT_EQ(group->isolatedTag(), "attn");
            isolated_v_slice = true;
        } else if (ov::is_type<ov::op::v3::ScatterUpdate>(node)) {
            EXPECT_EQ(group->isolatedTag(), "attn");
            isolated_scatter = true;
        }
    }
    EXPECT_TRUE(isolated_sdpa);
    EXPECT_EQ(isolated_v_slice, !whole_row);
    EXPECT_TRUE(isolated_scatter);
}

INSTANTIATE_TEST_SUITE_P(MLA, LoweredMLAPartitioningTest, ::testing::Bool());

TEST(MLAPartitioningPatternTest, IsolatesPreLoweredOpWithAttnTag) {
    auto bare = build_mla_model(/*batch=*/1, /*seq=*/3, /*past_len=*/std::nullopt, /*has_past=*/false);
    auto bare_snap = std::make_shared<ov::npuw::online::Snapshot>(bare);
    bare_snap->buildGraph();
    ov::pass::GraphRewrite bare_rewr;
    bare_rewr.add_matcher<ov::npuw::patterns::attn::MLAOp>(bare_snap, "attn");
    bare_rewr.run_on_model(bare);

    bool found_isolated_mla = false;
    for (const auto& [node, group] : *bare_snap->getNodeToGroupMap()) {
        if (ov::is_type<MultiHeadLatentAttention>(node)) {
            EXPECT_EQ(group->isolatedTag(), "attn");
            found_isolated_mla = true;
        }
    }
    EXPECT_TRUE(found_isolated_mla);
}

TEST(MLACompiledModelTest, RejectedNamedMLACacheIsNotReshapedByGQAFallbackOrSharedGQA) {
    // Model combining:
    //  - Layer 0: eligible MLA with past_key_values.0 [1, 1, ?, D] (triggers ReshapeToStaticGQA)
    //  - Layer 1: rejected MLA with past_key_values.1 [1, 1, ?, D] consumed also by ShapeOf (non-exclusive)
    //  - Layer 2: rejected MLA fed by Transpose(past_key_values.2) (ancestor Parameter)
    //  - Layer 3: GQA sharing past_key_values.3 with a rejected MLA (must not bypass exclusive-use check)
    constexpr int64_t D = kWidth;
    const auto cfg = MultiHeadLatentAttention::Config{kHeads, kValueWidth, kValueOffset, kScale};
    auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, kHeads * D});
    auto k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, D});
    auto seqlens = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
    auto total = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
    auto past0 =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, ov::Dimension::dynamic(), D});
    auto past1 =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, ov::Dimension::dynamic(), D});
    auto past2 =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, D, ov::Dimension::dynamic()});
    auto past3 =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, ov::Dimension::dynamic(), D});
    auto gqa_v =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, ov::Dimension::dynamic(), D});
    past0->set_friendly_name("past_key_values.0");
    past1->set_friendly_name("past_key_values.1");
    past2->set_friendly_name("past_key_values.2");
    past3->set_friendly_name("past_key_values.3");
    gqa_v->set_friendly_name("past_value_gqa");

    auto mla0 = std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{q, k, past0, seqlens, total}, cfg);
    auto mla1 = std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{q, k, past1, seqlens, total}, cfg);
    auto past1_shape = std::make_shared<ov::op::v3::ShapeOf>(past1);

    auto perm = ov::op::v0::Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    auto past2_t = std::make_shared<ov::op::v1::Transpose>(past2, perm);
    auto mla2 = std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{q, k, past2_t, seqlens, total}, cfg);

    auto mla3 = std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{q, k, past3, seqlens, total}, cfg);
    auto gqa_q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, kHeads, 1, D});
    auto gqa_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, D});
    auto gqa_v_in = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, D});
    auto gqa =
        std::make_shared<GroupQueryAttention>(ov::OutputVector{gqa_q, gqa_k, gqa_v_in, past3, gqa_v, seqlens, total},
                                              kHeads,
                                              1,
                                              kScale,
                                              false,
                                              false);

    auto model = std::make_shared<ov::Model>(
        ov::OutputVector{mla0->output(0),
                         mla0->output(1),
                         mla1->output(0),
                         past1_shape->output(0),
                         mla2->output(0),
                         mla3->output(0),
                         gqa->output(0)},
        ov::ParameterVector{q, k, seqlens, total, past0, past1, past2, past3, gqa_v, gqa_q, gqa_k, gqa_v_in});
    model->validate_nodes_and_infer_types();

    ov::npuw::ReshapeToStaticGQA pass(/*max_seq_len=*/8);
    pass.run_on_model(model);

    const auto& axes = pass.dynamic_kv_cache_axes();
    EXPECT_EQ(axes.count("past_key_values.0"), 1u);
    EXPECT_EQ(past0->get_partial_shape(), (ov::PartialShape{1, 1, 8, D}));

    EXPECT_EQ(axes.count("past_key_values.1"), 0u);
    EXPECT_TRUE(past1->get_partial_shape()[2].is_dynamic());

    EXPECT_EQ(axes.count("past_key_values.2"), 0u);
    EXPECT_TRUE(past2->get_partial_shape()[3].is_dynamic());

    EXPECT_EQ(axes.count("past_key_values.3"), 0u);
    EXPECT_TRUE(past3->get_partial_shape()[2].is_dynamic());
}

TEST(MLACompiledModelTest, UnvalidatedDynamicMLANamedPresentRoundTripsAndReExportsAsV1) {
    // Unvalidated-only dynamic MLA with named "present.0", dynamic past_key_values.0,
    // computed Abs(total) length, and internal ShapeOf(present.0) consumer:
    // v0 import would wrongly re-guess present.0 axis 2 from its name and fail against
    // the unmanaged dynamic past port. Must emit ORC v1 on both initial export and
    // re-export of the imported model, preserving empty managed output axes.
    constexpr int64_t D = kWidth;
    const auto cfg = MultiHeadLatentAttention::Config{kHeads, kValueWidth, kValueOffset, kScale};
    auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, kHeads * D});
    auto k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, D});
    auto past =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, ov::Dimension::dynamic(), D});
    auto seqlens = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
    auto total = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
    past->set_friendly_name("past_key_values.0");
    auto computed_total = std::make_shared<ov::op::v0::Abs>(total);
    auto mla = std::make_shared<MultiHeadLatentAttention>(ov::OutputVector{q, k, past, seqlens, computed_total}, cfg);
    auto present_shape = std::make_shared<ov::op::v3::ShapeOf>(mla->output(1));

    auto res_attn = std::make_shared<ov::op::v0::Result>(mla->output(0));
    auto res_present = std::make_shared<ov::op::v0::Result>(mla->output(1));
    auto res_shape = std::make_shared<ov::op::v0::Result>(present_shape->output(0));
    res_attn->set_friendly_name("attn");
    res_present->set_friendly_name("present.0");
    res_shape->set_friendly_name("present_shape");

    auto model = std::make_shared<ov::Model>(ov::ResultVector{res_attn, res_present, res_shape},
                                             ov::ParameterVector{q, k, past, seqlens, total});
    model->validate_nodes_and_infer_types();

    auto plugin = std::make_shared<NullPlugin>();
    auto state = std::make_shared<CountingFakeInnerState>();
    auto mock_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto fake_sub_compiled = std::make_shared<CountingFakeSubCompiledModel>(model->clone(), plugin, state);
    plugin->set_core(mock_core);

    ON_CALL(*mock_core, get_property(testing::_, testing::_, testing::_)).WillByDefault(testing::Return(ov::Any("")));
    ON_CALL(*mock_core, get_property(testing::_, testing::StrEq(ov::available_devices.name()), testing::_))
        .WillByDefault(testing::Return(ov::Any(std::vector<std::string>{})));
    ON_CALL(*mock_core, get_supported_property(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Return(ov::AnyMap{}));
    ON_CALL(*mock_core,
            compile_model(testing::An<const std::shared_ptr<const ov::Model>&>(),
                          testing::An<const std::string&>(),
                          testing::An<const ov::AnyMap&>()))
        .WillByDefault(testing::Return(ov::SoPtr<ov::ICompiledModel>(fake_sub_compiled)));
    ON_CALL(
        *mock_core,
        import_model(testing::An<std::istream&>(), testing::An<const std::string&>(), testing::An<const ov::AnyMap&>()))
        .WillByDefault(testing::Return(ov::SoPtr<ov::ICompiledModel>(fake_sub_compiled)));

    ov::AnyMap props{{"NPUW_DEVICES", "CPU"},
                     {"NPUW_ONLINE_PIPELINE", "NONE"},
                     {"NPUW_FALLBACK_EXEC", "NO"},
                     {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{8}}};
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(model, plugin, props);

    // Export -> import -> re-export -> second import.
    std::stringstream blob1;
    ASSERT_NO_THROW(compiled->export_model(blob1));
    auto imported1 = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
        ov::npuw::ICompiledModel::import_model(blob1, plugin, props));
    ASSERT_NE(imported1, nullptr);

    std::stringstream blob2;
    ASSERT_NO_THROW(imported1->export_model(blob2));
    auto imported2 = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
        ov::npuw::ICompiledModel::import_model(blob2, plugin, props));
    ASSERT_NE(imported2, nullptr);

    for (const auto& cm : {compiled, imported1, imported2}) {
        auto req = cm->create_infer_request();
        req->set_tensor(find_port(cm->inputs(), "past_key_values.0"),
                        make_f32_tensor({1, 1, 2, static_cast<size_t>(D)}));
        // Binding present.0 directly would crash inside set_tensor() if v0 import had
        // re-guessed present.0 as a managed static-capacity output.
        req->set_tensor(find_port(cm->outputs(), "present.0"), make_f32_tensor({1, 1, 2, static_cast<size_t>(D)}));
        ASSERT_NO_THROW(req->infer());
    }
}

// Regression test: GQA past_key/past_value Parameters behind shape-preserving Converts (including
// with transposed past_value) must retain their present-to-past mapping so preallocated outputs
// preserve caller-provided past length instead of shrinking to total_seq_len.
TEST(MLACompiledModelTest, GQACacheBehindConvertRetainsPresentToPastMappingAndPreallocatedLength) {
    auto q = make_param("input_hidden_states", ov::element::f32, {1, kHeads, 1, kWidth});
    auto k = make_param("k", ov::element::f32, {1, 1, 1, kWidth});
    auto past_k = make_param("past_key_0", ov::element::f16, {1, 1, -1, kWidth});
    auto past_v = make_param("past_value_0", ov::element::f16, {1, 1, kWidth, -1});
    auto seqlens = make_param("past_seq_len", ov::element::i32, {1});
    auto total = make_param("total_seq_len", ov::element::i32, {});

    auto past_k_f32 = std::make_shared<ov::op::v0::Convert>(past_k, ov::element::f32);
    auto perm = Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    auto past_v_t =
        std::make_shared<ov::op::v1::Transpose>(std::make_shared<ov::op::v0::Convert>(past_v, ov::element::f32), perm);
    auto gqa = std::make_shared<GroupQueryAttention>(ov::OutputVector{q, k, k, past_k_f32, past_v_t, seqlens, total},
                                                     kHeads,
                                                     1,
                                                     kScale,
                                                     false,
                                                     false);
    auto present_k_f16 = std::make_shared<ov::op::v0::Convert>(gqa->output(1), ov::element::f16);
    auto present_v_f16 =
        std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v1::Transpose>(gqa->output(2), perm),
                                              ov::element::f16);

    auto out_res = std::make_shared<Result>(gqa->output(0));
    out_res->set_friendly_name("out");
    auto pk_res = std::make_shared<Result>(present_k_f16);
    pk_res->set_friendly_name("present_key_0");
    auto pv_res = std::make_shared<Result>(present_v_f16);
    pv_res->set_friendly_name("present_value_0");

    auto model = std::make_shared<ov::Model>(ov::ResultVector{out_res, pk_res, pv_res},
                                             ov::ParameterVector{q, k, past_k, past_v, seqlens, total},
                                             "gqa_convert_cache");
    model->validate_nodes_and_infer_types();

    const auto mapping = ov::npuw::GQACompiledModel::find_present_to_past_param_names(model);
    ASSERT_EQ(mapping.count("present_key_0"), 1u);
    ASSERT_EQ(mapping.count("present_value_0"), 1u);
    EXPECT_EQ(mapping.at("present_key_0"), "past_key_0");
    EXPECT_EQ(mapping.at("present_value_0"), "past_value_0");

    auto plugin = std::make_shared<NullPlugin>();
    auto state = std::make_shared<CountingFakeInnerState>();
    std::shared_ptr<ov::Model> inner;
    ov::AnyMap props{{"NPUW_DEVICES", "CPU"}, {"NPUW_LLM_MAX_CONTEXT_LEN", uint32_t{16}}};
    auto compiled =
        std::make_shared<ov::npuw::GQACompiledModel>(model, plugin, props, make_counting_factory(state, &inner));
    ASSERT_NE(inner, nullptr);
    EXPECT_EQ(inner->get_parameters()[2]->get_shape(), (ov::Shape{1, 1, 16, static_cast<size_t>(kWidth)}));
    EXPECT_EQ(inner->get_parameters()[3]->get_shape(), (ov::Shape{1, 1, static_cast<size_t>(kWidth), 16}));

    auto req = compiled->create_infer_request();
    auto past_k_tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f16, {1, 1, 10, static_cast<size_t>(kWidth)}));
    auto past_v_tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f16, {1, 1, static_cast<size_t>(kWidth), 10}));
    std::memset(past_k_tensor->data(), 0, past_k_tensor->get_byte_size());
    std::memset(past_v_tensor->data(), 0, past_v_tensor->get_byte_size());
    req->set_tensor(find_port(compiled->inputs(), "past_key_0"), past_k_tensor);
    req->set_tensor(find_port(compiled->inputs(), "past_value_0"), past_v_tensor);
    req->set_tensor(find_port(compiled->inputs(), "past_seq_len"), make_i32_tensor({1}, {2}));
    req->set_tensor(find_port(compiled->inputs(), "total_seq_len"), make_i32_tensor({}, {3}));
    ASSERT_NO_THROW(req->infer());

    EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "present_key_0"))->get_shape(),
              (ov::Shape{1, 1, 10, static_cast<size_t>(kWidth)}));
    EXPECT_EQ(req->get_tensor(find_port(compiled->outputs(), "present_value_0"))->get_shape(),
              (ov::Shape{1, 1, static_cast<size_t>(kWidth), 10}));
}
