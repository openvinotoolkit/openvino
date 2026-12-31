// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/multi_head_latent_attention_decomposition.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/op/stateless_kv.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.h"
#include "transformations/op_conversions/multi_head_latent_attention_decomposition.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::test::intel_gpu {
namespace {

using MLA = ov::op::internal::MultiHeadLatentAttention;

enum class TotalKind {
    UNBOUNDED_PARAM,
    CONSTANT,
    MIN_CONST,
    CLAMP_CONST,
    MIN_PAST_LEN,
};

struct MlaModelSpec {
    ov::Dimension batch = 1;
    ov::Dimension seq_len = 1;
    ov::Dimension past_len = 16;
    ov::Dimension seqlens_dim = 1;
    int64_t num_heads = 3;
    int64_t head_size = 12;
    int64_t v_head_size = 8;
    int64_t v_offset = 3;
    float scale = 0.25f;
    ov::element::Type data_type = ov::element::f32;
    TotalKind total_kind = TotalKind::UNBOUNDED_PARAM;
    bool total_scalar = false;
    int64_t total_min = 1;
    int64_t total_max = 16;
    int64_t const_seqlens = -1;
    bool has_past = true;
    bool present_result = true;
    bool present_sliced = false;
    bool present_two_consumers = false;
};

std::shared_ptr<ov::Model> make_mla_model(const MlaModelSpec& spec) {
    const auto dt = spec.data_type;
    auto query = std::make_shared<ov::op::v0::Parameter>(dt, ov::PartialShape{spec.batch, spec.seq_len, spec.num_heads * spec.head_size});
    auto key = std::make_shared<ov::op::v0::Parameter>(dt, ov::PartialShape{spec.batch, spec.seq_len, spec.head_size});
    ov::ParameterVector params{query, key};

    ov::Output<ov::Node> past = ov::op::v0::Constant::create(dt, ov::Shape{0}, {});
    if (spec.has_past) {
        auto past_param = std::make_shared<ov::op::v0::Parameter>(dt, ov::PartialShape{spec.batch, 1, spec.past_len, spec.head_size});
        params.push_back(past_param);
        past = past_param;
    }

    ov::Output<ov::Node> seqlens;
    if (spec.const_seqlens >= 0) {
        seqlens = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {static_cast<int32_t>(spec.const_seqlens)});
    } else {
        auto seqlens_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{spec.seqlens_dim});
        params.push_back(seqlens_param);
        seqlens = seqlens_param;
    }

    ov::Output<ov::Node> total;
    if (spec.total_kind == TotalKind::CONSTANT) {
        total = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {static_cast<int32_t>(spec.total_max)});
    } else {
        const auto total_shape = spec.total_scalar ? ov::PartialShape{} : ov::PartialShape{1};
        auto total_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, total_shape);
        params.push_back(total_param);
        if (spec.total_kind == TotalKind::MIN_CONST) {
            auto cap = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {static_cast<int32_t>(spec.total_max)});
            total = std::make_shared<ov::op::v1::Minimum>(total_param, cap);
        } else if (spec.total_kind == TotalKind::CLAMP_CONST) {
            total = std::make_shared<ov::op::v0::Clamp>(total_param, static_cast<double>(spec.total_min), static_cast<double>(spec.total_max));
        } else if (spec.total_kind == TotalKind::MIN_PAST_LEN) {
            auto past_shape = std::make_shared<ov::op::v3::ShapeOf>(past, ov::element::i32);
            auto idx = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
            auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
            auto past_len_dim = std::make_shared<ov::op::v8::Gather>(past_shape, idx, axis);
            total = std::make_shared<ov::op::v1::Minimum>(total_param, past_len_dim);
        } else {
            total = total_param;
        }
    }

    auto mla =
        std::make_shared<MLA>(ov::OutputVector{query, key, past, seqlens, total}, MLA::Config{spec.num_heads, spec.v_head_size, spec.v_offset, spec.scale});
    mla->set_friendly_name("mla");

    ov::ResultVector results;
    results.push_back(std::make_shared<ov::op::v0::Result>(mla->output(0)));
    if (spec.present_result) {
        ov::Output<ov::Node> present = mla->output(1);
        if (spec.present_sliced) {
            const auto start = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
            const auto stop = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
            const auto step = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
            const auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
            present = std::make_shared<ov::op::v8::Slice>(present, start, stop, step, axis);
        }
        results.push_back(std::make_shared<ov::op::v0::Result>(present));
        if (spec.present_two_consumers) {
            const auto zero = ov::op::v0::Constant::create(dt, ov::Shape{1}, {0});
            auto copy = std::make_shared<ov::op::v1::Add>(mla->output(1), zero);
            results.push_back(std::make_shared<ov::op::v0::Result>(copy));
        }
    }
    return std::make_shared<ov::Model>(results, params);
}

enum class ExpectedGpuLowering {
    STATELESS_KV_FIXED,
    STATELESS_KV_ONNX,
    COMMON_CACHE_GPU_CAUSAL_SDPA,
    COMMON_EXPLICIT_MASK_SDPA,
    DECOMPOSED_SDPA,
};

// Independent reference builder for TransformationTestsF: constructs the exact subgraph expected
// for `expected` without calling ov::intel_gpu::MultiHeadLatentAttentionDecomposition's eligibility logic.
std::shared_ptr<ov::Model> make_mla_gpu_ref_model(const MlaModelSpec& spec, ExpectedGpuLowering expected) {
    struct ReferenceBuilder : ov::pass::MultiHeadLatentAttentionDecomposition {
        explicit ReferenceBuilder(ExpectedGpuLowering mode, std::shared_ptr<MLA> mla_node) : expected_mode(mode), mla(std::move(mla_node)) {}
        using ov::pass::MultiHeadLatentAttentionDecomposition::decompose;

    protected:
        KVCacheOutputs construct_kvcache(const ov::Output<ov::Node>& past,
                                         const ov::Output<ov::Node>& key,
                                         const ov::Output<ov::Node>& past_rows,
                                         const ov::Output<ov::Node>& total,
                                         const ov::Output<ov::Node>& total_rows,
                                         bool single_batch) override {
            if (expected_mode == ExpectedGpuLowering::STATELESS_KV_FIXED || expected_mode == ExpectedGpuLowering::STATELESS_KV_ONNX) {
                const auto one = register_new_node(ov::op::v0::Constant::create(ov::element::i64, {1}, {1}));
                auto valid = register_new_node<ov::op::v1::Reshape>(total_rows, one, false);
                const auto raw_total = mla->input_value(static_cast<size_t>(ov::op::internal::MultiHeadLatentAttentionInputs::TOTAL_SEQUENCE_LENGTH));
                const auto& raw_total_ps = raw_total.get_partial_shape();
                const auto& raw_total_dt = raw_total.get_element_type();
                const auto total_seq_len = (raw_total_dt.is_integral_number() && raw_total_dt != ov::element::u64 && raw_total_ps.is_static() &&
                                            ov::shape_size(raw_total_ps.to_shape()) == 1)
                                               ? raw_total
                                               : total;
                const auto growth = expected_mode == ExpectedGpuLowering::STATELESS_KV_FIXED ? ov::intel_gpu::op::StatelessKV::GrowthBehavior::FIXED
                                                                                             : ov::intel_gpu::op::StatelessKV::GrowthBehavior::ONNX;
                auto kv = register_new_node<ov::intel_gpu::op::StatelessKV>(past, key, valid, 2, true, total_seq_len, -1, false, true, growth);
                return {kv->output(0), kv->output(1)};
            }
            return ov::pass::MultiHeadLatentAttentionDecomposition::construct_kvcache(past, key, past_rows, total, total_rows, single_batch);
        }

        ov::Output<ov::Node> make_attention_mask(const ov::Output<ov::Node>& key_pos,
                                                 const ov::Output<ov::Node>& seq_len,
                                                 const ov::Output<ov::Node>& past_rows,
                                                 const ov::Output<ov::Node>& total_rows,
                                                 const ov::element::Type& type,
                                                 bool single_batch) override {
            if (expected_mode == ExpectedGpuLowering::STATELESS_KV_FIXED || expected_mode == ExpectedGpuLowering::STATELESS_KV_ONNX ||
                expected_mode == ExpectedGpuLowering::COMMON_CACHE_GPU_CAUSAL_SDPA) {
                return {};
            }
            return ov::pass::MultiHeadLatentAttentionDecomposition::make_attention_mask(key_pos, seq_len, past_rows, total_rows, type, single_batch);
        }

        ov::Output<ov::Node> create_sdpa(const ov::OutputVector& inputs, bool causal) override {
            if (expected_mode == ExpectedGpuLowering::DECOMPOSED_SDPA) {
                const auto orig_type = inputs.at(0).get_element_type();
                const bool widen_to_f32 = orig_type == ov::element::f16 || orig_type == ov::element::bf16;
                ov::OutputVector sdpa_inputs = inputs;
                if (widen_to_f32) {
                    for (auto& in : sdpa_inputs) {
                        in = register_new_node(ov::op::util::make_try_fold<ov::op::v0::Convert>(in, ov::element::f32));
                    }
                }
                const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(sdpa_inputs, false);
                ov::pass::ScaledDotProductAttentionDecomposition sdpa_decomp;
                const auto decomposed = sdpa_decomp.decompose(sdpa);
                for (const auto& new_node : sdpa_decomp.get_new_nodes()) {
                    register_new_node(new_node);
                }
                return widen_to_f32 ? register_new_node<ov::op::v0::Convert>(decomposed, orig_type)->output(0) : decomposed->output(0);
            }
            if (expected_mode == ExpectedGpuLowering::COMMON_EXPLICIT_MASK_SDPA) {
                return ov::pass::MultiHeadLatentAttentionDecomposition::create_sdpa(inputs, causal);
            }
            const auto order = ov::intel_gpu::op::SDPA::default_order(4);
            return register_new_node<ov::intel_gpu::op::SDPA>(inputs,
                                                              true,
                                                              order,
                                                              order,
                                                              order,
                                                              order,
                                                              ov::element::dynamic,
                                                              ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
        }

        ExpectedGpuLowering expected_mode;
        std::shared_ptr<MLA> mla;
    };

    auto ref = make_mla_model(spec);
    std::shared_ptr<MLA> mla;
    for (const auto& op : ref->get_ordered_ops()) {
        if (auto typed = ov::as_type_ptr<MLA>(op)) {
            mla = std::move(typed);
            break;
        }
    }
    OPENVINO_ASSERT(mla != nullptr, "Expected MLA node in reference model");
    ReferenceBuilder builder(expected, mla);
    auto outputs = builder.decompose(mla);
    for (size_t i = 0; i < outputs.size(); ++i) {
        outputs[i].get_node_shared_ptr()->set_friendly_name(i == 0 ? mla->get_friendly_name() : mla->get_friendly_name() + "." + std::to_string(i));
    }
    ov::replace_node(mla, outputs);
    ref->validate_nodes_and_infer_types();
    return ref;
}

void mla_reference(const MlaModelSpec& spec,
                   size_t seq,
                   size_t past_len,
                   int32_t seqlens_k,
                   int32_t total,
                   const std::vector<float>& q,
                   const std::vector<float>& k,
                   const std::vector<float>& past,
                   std::vector<float>& out,
                   std::vector<float>& present,
                   size_t& present_len,
                   size_t& effective_rows) {
    const size_t N = static_cast<size_t>(spec.num_heads);
    const size_t D = static_cast<size_t>(spec.head_size);
    const size_t DV = static_cast<size_t>(spec.v_head_size);
    const size_t v_off = static_cast<size_t>(spec.v_offset);
    const bool first_prompt = static_cast<int64_t>(seq) == total;
    const int64_t reported_rows = static_cast<int64_t>(seqlens_k) + 1;
    const int64_t past_rows = first_prompt ? 0 : (reported_rows - static_cast<int64_t>(seq));
    effective_rows = static_cast<size_t>(first_prompt ? std::min<int64_t>(reported_rows, static_cast<int64_t>(seq)) : reported_rows);
    present_len = spec.has_past ? std::max<size_t>(past_len, static_cast<size_t>(total)) : seq;

    present.assign(present_len * D, 0.0f);
    for (int64_t r = 0; r < std::min<int64_t>(past_rows, static_cast<int64_t>(past_len)); ++r) {
        std::copy_n(&past[static_cast<size_t>(r) * D], D, &present[static_cast<size_t>(r) * D]);
    }
    for (size_t s = 0; s < seq; ++s) {
        std::copy_n(&k[s * D], D, &present[(static_cast<size_t>(past_rows) + s) * D]);
    }

    out.assign(seq * N * DV, 0.0f);
    for (size_t s = 0; s < seq; ++s) {
        const size_t limit = std::min<size_t>(static_cast<size_t>(past_rows) + s + 1, effective_rows);
        for (size_t h = 0; h < N; ++h) {
            const float* qr = &q[(s * N + h) * D];
            std::vector<double> scores(limit);
            double mx = -1e300;
            for (size_t j = 0; j < limit; ++j) {
                double acc = 0.0;
                for (size_t d = 0; d < D; ++d) {
                    acc += static_cast<double>(qr[d]) * static_cast<double>(present[j * D + d]);
                }
                scores[j] = acc * static_cast<double>(spec.scale);
                mx = std::max(mx, scores[j]);
            }
            double sum = 0.0;
            for (auto& sc : scores) {
                sc = std::exp(sc - mx);
                sum += sc;
            }
            for (size_t d = 0; d < DV; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < limit; ++j) {
                    acc += scores[j] * static_cast<double>(present[j * D + v_off + d]);
                }
                out[(s * N + h) * DV + d] = static_cast<float>(acc / sum);
            }
        }
    }
}

std::vector<float> make_random_floats(size_t count, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (auto& v : values) {
        v = dist(gen);
    }
    return values;
}

template <typename T>
std::vector<std::shared_ptr<T>> collect_ops(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::shared_ptr<T>> found;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto typed = ov::as_type_ptr<T>(op)) {
            found.push_back(std::move(typed));
        }
    }
    return found;
}

bool gpu_available_in_core(ov::Core& core, const std::string& device_name) {
    const auto devices = core.get_available_devices();
    return std::any_of(devices.begin(), devices.end(), [&](const std::string& d) {
        return d == device_name || (device_name == "GPU" && d.rfind("GPU", 0) == 0);
    });
}

bool exec_graph_has_layer_type(const ov::CompiledModel& compiled, const std::string& layer_type) {
    const auto runtime_model = compiled.get_runtime_model();
    for (const auto& op : runtime_model->get_ops()) {
        const auto& rt_info = op->get_rt_info();
        const auto it = rt_info.find(ov::exec_model_info::LAYER_TYPE);
        if (it != rt_info.end() && it->second.as<std::string>() == layer_type) {
            return true;
        }
    }
    return false;
}

bool exec_graph_has_stateless_kv(const ov::CompiledModel& compiled) {
    return exec_graph_has_layer_type(compiled, "stateless_kv");
}

// --- Structural GPU transformation tests (TransformationTestsF) ---

struct GpuMlaTransformCase {
    std::string name;
    MlaModelSpec spec;
    ExpectedGpuLowering expected;
    bool enable_sdpa_optimization = true;
    std::function<void(const std::shared_ptr<ov::Model>&)> extra_check;
};

class MultiHeadLatentAttentionGpuTransformTests : public TransformationTestsF, public ::testing::WithParamInterface<GpuMlaTransformCase> {
public:
    MultiHeadLatentAttentionGpuTransformTests() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string getTestCaseName(const ::testing::TestParamInfo<GpuMlaTransformCase>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& c = GetParam();
        model = make_mla_model(c.spec);
        model_ref = make_mla_gpu_ref_model(c.spec, c.expected);
        manager.register_pass<ov::intel_gpu::MultiHeadLatentAttentionDecomposition>(c.enable_sdpa_optimization);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        const auto& c = GetParam();
        if (!HasFailure() && c.extra_check) {
            c.extra_check(model);
        }
    }
};

TEST_P(MultiHeadLatentAttentionGpuTransformTests, MatchesExpectedLowering) {}

std::vector<GpuMlaTransformCase> make_gpu_mla_structural_cases() {
    std::vector<GpuMlaTransformCase> cases;

    // 1. Bounded totals on static past -> FIXED StatelessKV + LOWER_RIGHT causal GPU SDPA.
    {
        MlaModelSpec spec;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        cases.push_back({"StatelessKV_MinConstBounded", spec, ExpectedGpuLowering::STATELESS_KV_FIXED, true, [spec](const std::shared_ptr<ov::Model>& m) {
                             const auto kvs = collect_ops<ov::intel_gpu::op::StatelessKV>(m);
                             ASSERT_EQ(kvs.size(), 1u);
                             EXPECT_TRUE(kvs[0]->has_total_seq_len());
                             EXPECT_EQ(kvs[0]->get_growth_behavior(), ov::intel_gpu::op::StatelessKV::GrowthBehavior::FIXED);
                             EXPECT_EQ(kvs[0]->output(0).get_partial_shape(), (ov::PartialShape{1, 1, 16, spec.head_size}));
                             const auto sdpas = collect_ops<ov::intel_gpu::op::SDPA>(m);
                             ASSERT_EQ(sdpas.size(), 1u);
                             EXPECT_EQ(sdpas[0]->get_causal_mask_alignment(), ov::intel_gpu::op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
                             EXPECT_EQ(sdpas[0]->input_value(1).get_partial_shape()[3], ov::Dimension(spec.head_size));
                             EXPECT_EQ(sdpas[0]->input_value(2).get_partial_shape()[3], ov::Dimension(spec.v_head_size));
                         }});
    }
    {
        MlaModelSpec spec;
        spec.past_len = ov::Dimension(16, 64);
        spec.total_kind = TotalKind::CLAMP_CONST;
        spec.total_min = 1;
        spec.total_max = 16;
        cases.push_back({"StatelessKV_ClampBoundedDynamicPast", spec, ExpectedGpuLowering::STATELESS_KV_ONNX, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.past_len = ov::Dimension::dynamic();
        spec.total_kind = TotalKind::MIN_PAST_LEN;
        cases.push_back({"StatelessKV_MinPastLenDynamicPast", spec, ExpectedGpuLowering::STATELESS_KV_ONNX, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.seq_len = 3;
        spec.past_len = 16;
        spec.total_kind = TotalKind::CLAMP_CONST;
        spec.total_min = 4;
        spec.total_max = 16;
        cases.push_back({"StatelessKV_ClampChunkNoRightPad", spec, ExpectedGpuLowering::STATELESS_KV_FIXED, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.seqlens_dim = ov::Dimension::dynamic();
        spec.total_kind = TotalKind::CONSTANT;
        spec.total_max = 10;
        cases.push_back(
            {"StatelessKV_ConstTotalDynamicSeqlensRank1", spec, ExpectedGpuLowering::STATELESS_KV_FIXED, true, [](const std::shared_ptr<ov::Model>& m) {
                 const auto kvs = collect_ops<ov::intel_gpu::op::StatelessKV>(m);
                 ASSERT_EQ(kvs.size(), 1u);
                 EXPECT_TRUE(kvs[0]->input_value(2).get_partial_shape().is_static());
                 EXPECT_EQ(ov::shape_size(kvs[0]->input_value(2).get_shape()), 1u);
             }});
    }

    // 2. Plain/unbounded or growing total -> ONNX StatelessKV (total_seq_len) + LOWER_RIGHT causal GPU SDPA.
    {
        MlaModelSpec spec;
        spec.total_kind = TotalKind::UNBOUNDED_PARAM;
        cases.push_back({"StatelessKV_PlainTotalStaticPast", spec, ExpectedGpuLowering::STATELESS_KV_ONNX, true, [spec](const std::shared_ptr<ov::Model>& m) {
                             const auto kvs = collect_ops<ov::intel_gpu::op::StatelessKV>(m);
                             ASSERT_EQ(kvs.size(), 1u);
                             EXPECT_TRUE(kvs[0]->has_total_seq_len());
                             EXPECT_EQ(kvs[0]->get_growth_behavior(), ov::intel_gpu::op::StatelessKV::GrowthBehavior::ONNX);
                             EXPECT_EQ(kvs[0]->output(0).get_partial_shape(), (ov::PartialShape{1, 1, ov::Dimension::dynamic(), spec.head_size}));
                         }});
    }
    {
        MlaModelSpec spec;
        spec.past_len = ov::Dimension::dynamic();
        spec.total_kind = TotalKind::UNBOUNDED_PARAM;
        cases.push_back({"StatelessKV_PlainTotalDynamicPast", spec, ExpectedGpuLowering::STATELESS_KV_ONNX, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.past_len = ov::Dimension::dynamic();
        spec.total_kind = TotalKind::UNBOUNDED_PARAM;
        spec.total_scalar = true;
        cases.push_back(
            {"StatelessKV_PlainScalarTotalDynamicPast", spec, ExpectedGpuLowering::STATELESS_KV_ONNX, true, [](const std::shared_ptr<ov::Model>& m) {
                 const auto kvs = collect_ops<ov::intel_gpu::op::StatelessKV>(m);
                 ASSERT_EQ(kvs.size(), 1u);
                 EXPECT_EQ(kvs[0]->input_value(3).get_shape(), ov::Shape{});
             }});
    }
    {
        MlaModelSpec spec;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 20;
        cases.push_back({"StatelessKV_MinExceedingStaticPast", spec, ExpectedGpuLowering::STATELESS_KV_ONNX, true, [spec](const std::shared_ptr<ov::Model>& m) {
                             const auto kvs = collect_ops<ov::intel_gpu::op::StatelessKV>(m);
                             ASSERT_EQ(kvs.size(), 1u);
                             EXPECT_EQ(kvs[0]->get_growth_behavior(), ov::intel_gpu::op::StatelessKV::GrowthBehavior::ONNX);
                             EXPECT_EQ(kvs[0]->output(0).get_partial_shape(), (ov::PartialShape{1, 1, ov::Dimension::dynamic(), spec.head_size}));
                         }});
    }
    {
        MlaModelSpec spec;
        spec.seq_len = 3;
        spec.past_len = 6;
        spec.total_kind = TotalKind::CONSTANT;
        spec.total_max = 9;
        cases.push_back({"StatelessKV_ConstTotalGrowingChunk", spec, ExpectedGpuLowering::STATELESS_KV_ONNX, true, [spec](const std::shared_ptr<ov::Model>& m) {
                             const auto kvs = collect_ops<ov::intel_gpu::op::StatelessKV>(m);
                             ASSERT_EQ(kvs.size(), 1u);
                             EXPECT_EQ(kvs[0]->output(0).get_partial_shape(), (ov::PartialShape{1, 1, 9, spec.head_size}));
                         }});
    }

    // 3. Fallbacks to common explicit-mask SDPA (ragged batch, right-padded, dynamic seq).
    {
        MlaModelSpec spec;
        spec.batch = 3;
        spec.seqlens_dim = 3;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        cases.push_back({"Fallback_RaggedBatchStatic3", spec, ExpectedGpuLowering::COMMON_EXPLICIT_MASK_SDPA, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.batch = ov::Dimension::dynamic();
        spec.seqlens_dim = ov::Dimension::dynamic();
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        cases.push_back({"Fallback_RaggedBatchDynamic", spec, ExpectedGpuLowering::COMMON_EXPLICIT_MASK_SDPA, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.seq_len = 5;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        cases.push_back({"Fallback_RightPaddedSeq5", spec, ExpectedGpuLowering::COMMON_EXPLICIT_MASK_SDPA, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.seq_len = ov::Dimension::dynamic();
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        cases.push_back({"Fallback_DynamicSeq", spec, ExpectedGpuLowering::COMMON_EXPLICIT_MASK_SDPA, true, {}});
    }

    // 4. Fallbacks that keep GPU LOWER_RIGHT causal SDPA without StatelessKV.
    {
        MlaModelSpec spec;
        spec.has_past = false;
        spec.total_kind = TotalKind::CONSTANT;
        spec.total_max = 1;
        cases.push_back({"Fallback_NoPast", spec, ExpectedGpuLowering::COMMON_CACHE_GPU_CAUSAL_SDPA, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        spec.present_sliced = true;
        cases.push_back({"Fallback_PresentSliced", spec, ExpectedGpuLowering::COMMON_CACHE_GPU_CAUSAL_SDPA, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        spec.present_two_consumers = true;
        cases.push_back({"Fallback_PresentTwoConsumers", spec, ExpectedGpuLowering::COMMON_CACHE_GPU_CAUSAL_SDPA, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        spec.present_result = false;
        cases.push_back({"Fallback_PresentNoConsumer", spec, ExpectedGpuLowering::COMMON_CACHE_GPU_CAUSAL_SDPA, true, {}});
    }
    {
        MlaModelSpec spec;
        spec.data_type = ov::element::bf16;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        cases.push_back({"Fallback_BF16Cache", spec, ExpectedGpuLowering::COMMON_CACHE_GPU_CAUSAL_SDPA, true, {}});
    }

    // 5. Wide scale in f16 widens GPU SDPA to f32 and returns f16.
    {
        MlaModelSpec spec;
        spec.data_type = ov::element::f16;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        spec.scale = 1e-8f;
        cases.push_back({"WideScaleF16WidensSdpaToF32", spec, ExpectedGpuLowering::STATELESS_KV_FIXED, true, [](const std::shared_ptr<ov::Model>& m) {
                             const auto sdpas = collect_ops<ov::intel_gpu::op::SDPA>(m);
                             ASSERT_EQ(sdpas.size(), 1u);
                             EXPECT_EQ(sdpas[0]->get_output_element_type(0), ov::element::f32);
                             EXPECT_EQ(m->get_output_element_type(0), ov::element::f16);
                         }});
    }

    // 6. enable_sdpa_optimization=false -> decomposed MatMul/Softmax (with CPU evaluation against ORT reference).
    {
        MlaModelSpec spec;
        spec.past_len = ov::Dimension::dynamic();
        spec.total_kind = TotalKind::UNBOUNDED_PARAM;
        cases.push_back({"EnableSdpaOptFalse_PlainDecode", spec, ExpectedGpuLowering::DECOMPOSED_SDPA, false, [spec](const std::shared_ptr<ov::Model>& m) {
                             const size_t N = static_cast<size_t>(spec.num_heads);
                             const size_t D = static_cast<size_t>(spec.head_size);
                             const size_t DV = static_cast<size_t>(spec.v_head_size);
                             struct Step {
                                 size_t past_len;
                                 int32_t seqlens_k;
                                 int32_t total;
                                 uint32_t seed;
                             };
                             for (const auto& step : std::vector<Step>{
                                      {16, 9, 10, 11},  // preallocated fit
                                      {16, 4, 10, 12},  // preallocated underfilled
                                      {16, 2, 3, 13},   // preallocated shrink
                                      {6, 6, 7, 14},    // growing L->L+1 (total_rows == total)
                                      {6, 3, 7, 15},    // growing L->L+1 (total_rows != total)
                                      {4, 3, 1, 16},    // first prompt edge (total == S == 1, seqlens_k + 1 > S)
                                  }) {
                                 auto q_data = make_random_floats(N * D, step.seed);
                                 auto k_data = make_random_floats(D, step.seed + 100);
                                 auto past_data = make_random_floats(step.past_len * D, step.seed + 200);
                                 const bool first_prompt = step.total == 1;
                                 const int64_t past_rows = first_prompt ? 0 : static_cast<int64_t>(step.seqlens_k);
                                 for (size_t r = static_cast<size_t>(past_rows); r < step.past_len; ++r) {
                                     std::fill_n(&past_data[r * D], D, std::numeric_limits<float>::quiet_NaN());
                                 }
                                 int32_t seqlens_val = step.seqlens_k;
                                 int32_t total_val = step.total;

                                 ov::TensorVector inputs{
                                     ov::Tensor(ov::element::f32, {1, 1, N * D}, q_data.data()),
                                     ov::Tensor(ov::element::f32, {1, 1, D}, k_data.data()),
                                     ov::Tensor(ov::element::f32, {1, 1, step.past_len, D}, past_data.data()),
                                     ov::Tensor(ov::element::i32, {1}, &seqlens_val),
                                     ov::Tensor(ov::element::i32, {1}, &total_val),
                                 };
                                 ov::TensorVector outputs(2);
                                 ASSERT_TRUE(m->evaluate(outputs, inputs));

                                 std::vector<float> ref_out, ref_present;
                                 size_t ref_present_len = 0;
                                 size_t ref_valid_rows = 0;
                                 mla_reference(spec,
                                               1,
                                               step.past_len,
                                               step.seqlens_k,
                                               step.total,
                                               q_data,
                                               k_data,
                                               past_data,
                                               ref_out,
                                               ref_present,
                                               ref_present_len,
                                               ref_valid_rows);
                                 ASSERT_EQ(outputs[0].get_shape(), (ov::Shape{1, 1, N * DV}));
                                 ASSERT_EQ(outputs[1].get_shape(), (ov::Shape{1, 1, ref_present_len, D}));
                                 for (size_t i = 0; i < ref_out.size(); ++i) {
                                     ASSERT_NEAR(outputs[0].data<const float>()[i], ref_out[i], 1e-4f) << "seed=" << step.seed << " i=" << i;
                                 }
                                 for (size_t i = 0; i < ref_valid_rows * D; ++i) {
                                     ASSERT_EQ(outputs[1].data<const float>()[i], ref_present[i]) << "seed=" << step.seed << " i=" << i;
                                 }
                             }
                         }});
    }
    {
        MlaModelSpec spec;
        spec.seq_len = 5;
        spec.past_len = 8;
        spec.total_kind = TotalKind::UNBOUNDED_PARAM;
        cases.push_back(
            {"EnableSdpaOptFalse_RightPaddedPrompt", spec, ExpectedGpuLowering::DECOMPOSED_SDPA, false, [spec](const std::shared_ptr<ov::Model>& m) {
                 const size_t N = static_cast<size_t>(spec.num_heads);
                 const size_t D = static_cast<size_t>(spec.head_size);
                 const size_t DV = static_cast<size_t>(spec.v_head_size);
                 auto q_data = make_random_floats(5 * N * D, 41);
                 auto k_data = make_random_floats(5 * D, 42);
                 for (size_t r = 2; r < 5; ++r) {
                     std::fill_n(&k_data[r * D], D, std::numeric_limits<float>::quiet_NaN());
                 }
                 std::vector<float> past_data(8 * D, std::numeric_limits<float>::quiet_NaN());
                 int32_t seqlens_val = 1;
                 int32_t total_val = 5;

                 ov::TensorVector inputs{
                     ov::Tensor(ov::element::f32, {1, 5, N * D}, q_data.data()),
                     ov::Tensor(ov::element::f32, {1, 5, D}, k_data.data()),
                     ov::Tensor(ov::element::f32, {1, 1, 8, D}, past_data.data()),
                     ov::Tensor(ov::element::i32, {1}, &seqlens_val),
                     ov::Tensor(ov::element::i32, {1}, &total_val),
                 };
                 ov::TensorVector outputs(2);
                 ASSERT_TRUE(m->evaluate(outputs, inputs));

                 std::vector<float> ref_out, ref_present;
                 size_t ref_present_len = 0;
                 size_t ref_valid_rows = 0;
                 mla_reference(spec, 5, 8, 1, 5, q_data, k_data, past_data, ref_out, ref_present, ref_present_len, ref_valid_rows);
                 ASSERT_EQ(outputs[0].get_shape(), (ov::Shape{1, 5, N * DV}));
                 ASSERT_EQ(outputs[1].get_shape(), (ov::Shape{1, 1, 8, D}));
                 for (size_t i = 0; i < ref_out.size(); ++i) {
                     ASSERT_NEAR(outputs[0].data<const float>()[i], ref_out[i], 1e-4f) << "i=" << i;
                 }
             }});
    }
    {
        MlaModelSpec spec;
        spec.data_type = ov::element::f16;
        spec.total_kind = TotalKind::MIN_CONST;
        spec.total_max = 16;
        spec.scale = 1e-8f;
        cases.push_back({"EnableSdpaOptFalse_WideScaleF16", spec, ExpectedGpuLowering::DECOMPOSED_SDPA, false, [](const std::shared_ptr<ov::Model>& m) {
                             const auto softmaxes = collect_ops<ov::op::v8::Softmax>(m);
                             ASSERT_EQ(softmaxes.size(), 1u);
                             EXPECT_EQ(softmaxes[0]->get_output_element_type(0), ov::element::f32);
                             EXPECT_EQ(m->get_output_element_type(0), ov::element::f16);
                         }});
    }
    {
        MlaModelSpec spec;
        spec.data_type = ov::element::f16;
        spec.seq_len = 2;
        spec.has_past = false;
        spec.num_heads = 1;
        spec.head_size = 2;
        spec.v_head_size = 2;
        spec.v_offset = 0;
        spec.scale = 1.0f;
        spec.total_kind = TotalKind::UNBOUNDED_PARAM;
        cases.push_back(
            {"EnableSdpaOptFalse_F16LargeDotNoOverflow", spec, ExpectedGpuLowering::DECOMPOSED_SDPA, false, [](const std::shared_ptr<ov::Model>& m) {
                 const auto softmaxes = collect_ops<ov::op::v8::Softmax>(m);
                 ASSERT_EQ(softmaxes.size(), 1u);
                 EXPECT_EQ(softmaxes[0]->get_output_element_type(0), ov::element::f32);
                 EXPECT_EQ(m->get_output_element_type(0), ov::element::f16);

                 std::vector<ov::float16> q_data{ov::float16(300.0f), ov::float16(0.0f), ov::float16(300.0f), ov::float16(0.0f)};
                 std::vector<ov::float16> k_data{ov::float16(300.0f), ov::float16(0.0f), ov::float16(400.0f), ov::float16(1.0f)};
                 int32_t seqlens_val = 1;
                 int32_t total_val = 2;

                 ov::TensorVector inputs{
                     ov::Tensor(ov::element::f16, {1, 2, 2}, q_data.data()),
                     ov::Tensor(ov::element::f16, {1, 2, 2}, k_data.data()),
                     ov::Tensor(ov::element::i32, {1}, &seqlens_val),
                     ov::Tensor(ov::element::i32, {1}, &total_val),
                 };
                 ov::TensorVector outputs(2);
                 ASSERT_TRUE(m->evaluate(outputs, inputs));
                 ASSERT_EQ(outputs[0].get_shape(), (ov::Shape{1, 2, 2}));
                 const float final_q_v1 = static_cast<float>(outputs[0].data<const ov::float16>()[3]);
                 EXPECT_FALSE(std::isnan(final_q_v1));
                 EXPECT_NEAR(final_q_v1, 1.0f, 1e-3f);
             }});
    }

    return cases;
}

INSTANTIATE_TEST_SUITE_P(MultiHeadLatentAttentionDecompositionTest,
                         MultiHeadLatentAttentionGpuTransformTests,
                         ::testing::ValuesIn(make_gpu_mla_structural_cases()),
                         MultiHeadLatentAttentionGpuTransformTests::getTestCaseName);

// --- Focused GPU runtime check for variable bounded-total StatelessKV fast path ---

TEST(MultiHeadLatentAttentionGpuExecutionTest, StatelessKVFastPath_BoundedVariableTotalDecode) {
    ov::Core core;
    const auto device_name = ::tests::get_engine_gpu_device_name();
    if (!gpu_available_in_core(core, device_name)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    MlaModelSpec spec;
    spec.batch = 1;
    spec.seq_len = 1;
    spec.past_len = 16;
    spec.num_heads = 2;
    spec.head_size = 12;
    spec.v_head_size = 8;
    spec.v_offset = 2;
    spec.total_kind = TotalKind::MIN_CONST;
    spec.total_max = 16;

    auto compiled = core.compile_model(make_mla_model(spec), device_name, ov::hint::inference_precision(ov::element::f32));
    EXPECT_TRUE(exec_graph_has_stateless_kv(compiled));
    auto req = compiled.create_infer_request();

    const size_t N = static_cast<size_t>(spec.num_heads);
    const size_t D = static_cast<size_t>(spec.head_size);
    const size_t DV = static_cast<size_t>(spec.v_head_size);
    const size_t L = 16;

    // Run two decode steps with changing runtime total_sequence_length (advance then shrink).
    for (const int32_t step_total : {10, 5}) {
        ov::Tensor q(ov::element::f32, {1, 1, N * D});
        ov::Tensor k(ov::element::f32, {1, 1, D});
        ov::Tensor past(ov::element::f32, {1, 1, L, D});
        ov::Tensor seqlens(ov::element::i32, {1});
        ov::Tensor total(ov::element::i32, {1});

        std::fill_n(q.data<float>(), q.get_size(), 0.0f);
        std::fill_n(k.data<float>(), k.get_size(), 2.0f);
        std::fill_n(past.data<float>(), past.get_size(), 1.0f);
        seqlens.data<int32_t>()[0] = step_total - 1;
        total.data<int32_t>()[0] = step_total;

        req.set_input_tensor(0, q);
        req.set_input_tensor(1, k);
        req.set_input_tensor(2, past);
        req.set_input_tensor(3, seqlens);
        req.set_input_tensor(4, total);
        req.infer();

        const auto out = req.get_output_tensor(0);
        const auto present = req.get_output_tensor(1);
        ASSERT_EQ(out.get_shape(), (ov::Shape{1, 1, N * DV}));
        ASSERT_EQ(present.get_shape(), (ov::Shape{1, 1, L, D}));

        // Q=0 -> uniform softmax over `step_total` rows: (step_total - 1) past rows of 1.0 and 1 new row of 2.0.
        const float expected_out = static_cast<float>(step_total + 1) / static_cast<float>(step_total);
        for (size_t i = 0; i < out.get_size(); ++i) {
            ASSERT_NEAR(out.data<const float>()[i], expected_out, 1e-4f);
        }
        const auto* p = present.data<const float>();
        for (size_t d = 0; d < D; ++d) {
            ASSERT_EQ(p[static_cast<size_t>(step_total - 1) * D + d], 2.0f);
        }
    }
}

TEST(MultiHeadLatentAttentionGpuExecutionTest, StatelessKVFastPath_PlainTotal_MultiStepAndEdgeCases) {
    ov::Core core;
    const auto device_name = ::tests::get_engine_gpu_device_name();
    if (!gpu_available_in_core(core, device_name)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    MlaModelSpec spec;
    spec.batch = 1;
    spec.seq_len = 1;
    spec.past_len = ov::Dimension::dynamic();
    spec.num_heads = 2;
    spec.head_size = 12;
    spec.v_head_size = 8;
    spec.v_offset = 2;
    spec.total_kind = TotalKind::UNBOUNDED_PARAM;

    auto compiled = core.compile_model(make_mla_model(spec), device_name, ov::hint::inference_precision(ov::element::f32));
    ASSERT_TRUE(exec_graph_has_stateless_kv(compiled));
    auto req = compiled.create_infer_request();

    const size_t N = static_cast<size_t>(spec.num_heads);
    const size_t D = static_cast<size_t>(spec.head_size);
    const size_t DV = static_cast<size_t>(spec.v_head_size);

    const auto run_separate_step =
        [&](const char* label, size_t past_len, int32_t seqlens_k, int32_t total, uint32_t seed, std::vector<float>* feedback = nullptr) {
            SCOPED_TRACE(label);
            auto q_data = make_random_floats(N * D, seed);
            auto k_data = make_random_floats(D, seed + 100);
            const bool use_feedback = feedback && !feedback->empty();
            std::vector<float> past_data = use_feedback ? *feedback : make_random_floats(past_len * D, seed + 200);
            if (!use_feedback) {
                const bool first_prompt = total == 1;
                const int64_t past_rows = first_prompt ? 0 : static_cast<int64_t>(seqlens_k);
                for (size_t r = static_cast<size_t>(past_rows); r < past_len; ++r) {
                    std::fill_n(&past_data[r * D], D, std::numeric_limits<float>::quiet_NaN());
                }
            }

            ov::Tensor q(ov::element::f32, {1, 1, N * D}, q_data.data());
            ov::Tensor k(ov::element::f32, {1, 1, D}, k_data.data());
            ov::Tensor past(ov::element::f32, {1, 1, past_len, D}, past_data.data());
            ov::Tensor seqlens(ov::element::i32, {1});
            ov::Tensor total_t(ov::element::i32, {1});
            seqlens.data<int32_t>()[0] = seqlens_k;
            total_t.data<int32_t>()[0] = total;

            req.set_input_tensor(0, q);
            req.set_input_tensor(1, k);
            req.set_input_tensor(2, past);
            req.set_input_tensor(3, seqlens);
            req.set_input_tensor(4, total_t);
            req.infer();

            const auto out = req.get_output_tensor(0);
            const auto present = req.get_output_tensor(1);
            std::vector<float> ref_out, ref_present;
            size_t ref_present_len = 0;
            size_t ref_valid_rows = 0;
            mla_reference(spec, 1, past_len, seqlens_k, total, q_data, k_data, past_data, ref_out, ref_present, ref_present_len, ref_valid_rows);

            ASSERT_EQ(out.get_shape(), (ov::Shape{1, 1, N * DV}));
            ASSERT_EQ(present.get_shape(), (ov::Shape{1, 1, ref_present_len, D}));
            for (size_t i = 0; i < ref_out.size(); ++i) {
                ASSERT_NEAR(out.data<const float>()[i], ref_out[i], 1e-4f) << "i=" << i;
            }
            const auto* data = present.data<const float>();
            for (size_t i = 0; i < ref_valid_rows * D; ++i) {
                ASSERT_NEAR(data[i], ref_present[i], 1e-5f) << "i=" << i;
            }
            if (feedback) {
                feedback->assign(data, data + present.get_size());
            }
        };

    std::vector<float> feedback;
    ASSERT_NO_FATAL_FAILURE(run_separate_step("grow_4_to_5", 4, 4, 5, 101, &feedback));
    run_separate_step("grow_5_to_6_chained", 5, 5, 6, 102, &feedback);
    run_separate_step("grow_6_to_7_underfilled", 6, 3, 7, 103);
    run_separate_step("grow_7_to_8_rows_eq_past", 7, 6, 8, 104);
    run_separate_step("prealloc_normal", 16, 9, 10, 105);
    run_separate_step("prealloc_underfilled", 16, 4, 10, 106);
    run_separate_step("prealloc_shrink", 16, 2, 3, 107);
    run_separate_step("first_prompt_S1_total1_L4_seqlens3", 4, 3, 1, 108);

    // Bind past and present to the same storage on a fresh request.
    auto alias_req = compiled.create_infer_request();
    constexpr size_t L = 16;
    std::vector<float> cache_buf = make_random_floats(L * D, 201);
    for (size_t r = 4; r < L; ++r) {
        std::fill_n(&cache_buf[r * D], D, std::numeric_limits<float>::quiet_NaN());
    }
    ov::Tensor past_alias(ov::element::f32, {1, 1, L, D}, cache_buf.data());
    ov::Tensor present_alias(ov::element::f32, {1, 1, L, D}, cache_buf.data());
    for (const auto& [seqlens_k, total, seed] : std::vector<std::tuple<int32_t, int32_t, uint32_t>>{
             {4, 10, 210},
             {5, 10, 211},
             {6, 7, 212},
         }) {
        auto q_data = make_random_floats(N * D, seed);
        auto k_data = make_random_floats(D, seed + 50);
        const auto past_snapshot = cache_buf;

        ov::Tensor q(ov::element::f32, {1, 1, N * D}, q_data.data());
        ov::Tensor k(ov::element::f32, {1, 1, D}, k_data.data());
        ov::Tensor seqlens(ov::element::i32, {1});
        ov::Tensor total_t(ov::element::i32, {1});
        seqlens.data<int32_t>()[0] = seqlens_k;
        total_t.data<int32_t>()[0] = total;

        alias_req.set_input_tensor(0, q);
        alias_req.set_input_tensor(1, k);
        alias_req.set_input_tensor(2, past_alias);
        alias_req.set_input_tensor(3, seqlens);
        alias_req.set_input_tensor(4, total_t);
        alias_req.set_output_tensor(1, present_alias);
        alias_req.infer();

        std::vector<float> ref_out, ref_present;
        size_t ref_present_len = 0;
        size_t ref_valid_rows = 0;
        mla_reference(spec, 1, L, seqlens_k, total, q_data, k_data, past_snapshot, ref_out, ref_present, ref_present_len, ref_valid_rows);

        const auto out = alias_req.get_output_tensor(0);
        ASSERT_EQ(out.get_shape(), (ov::Shape{1, 1, N * DV}));
        for (size_t i = 0; i < ref_out.size(); ++i) {
            ASSERT_NEAR(out.data<const float>()[i], ref_out[i], 1e-4f) << "seqlens_k=" << seqlens_k << " i=" << i;
        }
        for (size_t i = 0; i < ref_valid_rows * D; ++i) {
            ASSERT_NEAR(cache_buf[i], ref_present[i], 1e-5f) << "seqlens_k=" << seqlens_k << " i=" << i;
        }
    }
}

TEST(MultiHeadLatentAttentionGpuExecutionTest, StatelessKVFastPath_StaticPastPlainTotal_FitAndGrow) {
    ov::Core core;
    const auto device_name = ::tests::get_engine_gpu_device_name();
    if (!gpu_available_in_core(core, device_name)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    MlaModelSpec spec;
    spec.batch = 1;
    spec.seq_len = 1;
    spec.past_len = 8;
    spec.num_heads = 2;
    spec.head_size = 12;
    spec.v_head_size = 8;
    spec.v_offset = 2;
    spec.total_kind = TotalKind::UNBOUNDED_PARAM;

    auto compiled = core.compile_model(make_mla_model(spec), device_name, ov::hint::inference_precision(ov::element::f32));
    ASSERT_TRUE(exec_graph_has_stateless_kv(compiled));
    auto req = compiled.create_infer_request();

    const size_t N = static_cast<size_t>(spec.num_heads);
    const size_t D = static_cast<size_t>(spec.head_size);
    const size_t DV = static_cast<size_t>(spec.v_head_size);

    for (const auto& [seqlens_k, total, seed] : std::vector<std::tuple<int32_t, int32_t, uint32_t>>{
             {4, 8, 301},  // preallocated fit (L=8)
             {8, 9, 302},  // grow 8 -> 9 (total_rows == total)
             {5, 9, 303},  // grow 8 -> 9 (total_rows != total)
         }) {
        auto q_data = make_random_floats(N * D, seed);
        auto k_data = make_random_floats(D, seed + 50);
        auto past_data = make_random_floats(8 * D, seed + 100);
        for (size_t r = static_cast<size_t>(seqlens_k); r < 8; ++r) {
            std::fill_n(&past_data[r * D], D, std::numeric_limits<float>::quiet_NaN());
        }

        ov::Tensor q(ov::element::f32, {1, 1, N * D}, q_data.data());
        ov::Tensor k(ov::element::f32, {1, 1, D}, k_data.data());
        ov::Tensor past(ov::element::f32, {1, 1, 8, D}, past_data.data());
        ov::Tensor seqlens(ov::element::i32, {1});
        ov::Tensor total_t(ov::element::i32, {1});
        seqlens.data<int32_t>()[0] = seqlens_k;
        total_t.data<int32_t>()[0] = total;

        req.set_input_tensor(0, q);
        req.set_input_tensor(1, k);
        req.set_input_tensor(2, past);
        req.set_input_tensor(3, seqlens);
        req.set_input_tensor(4, total_t);
        req.infer();

        std::vector<float> ref_out, ref_present;
        size_t ref_present_len = 0;
        size_t ref_valid_rows = 0;
        mla_reference(spec, 1, 8, seqlens_k, total, q_data, k_data, past_data, ref_out, ref_present, ref_present_len, ref_valid_rows);

        const auto out = req.get_output_tensor(0);
        const auto present = req.get_output_tensor(1);
        ASSERT_EQ(out.get_shape(), (ov::Shape{1, 1, N * DV}));
        ASSERT_EQ(present.get_shape(), (ov::Shape{1, 1, ref_present_len, D}));
        for (size_t i = 0; i < ref_out.size(); ++i) {
            ASSERT_NEAR(out.data<const float>()[i], ref_out[i], 1e-4f) << "total=" << total << " i=" << i;
        }
        for (size_t i = 0; i < ref_valid_rows * D; ++i) {
            ASSERT_NEAR(present.data<const float>()[i], ref_present[i], 1e-5f) << "total=" << total << " i=" << i;
        }
    }
}

TEST(MultiHeadLatentAttentionGpuExecutionTest, EnableSdpaOptimizationFalse_GpuExecution) {
    ov::Core core;
    const auto device_name = ::tests::get_engine_gpu_device_name();
    if (!gpu_available_in_core(core, device_name)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    MlaModelSpec spec;
    spec.batch = 1;
    spec.seq_len = 1;
    spec.past_len = ov::Dimension::dynamic();
    spec.num_heads = 2;
    spec.head_size = 12;
    spec.v_head_size = 8;
    spec.v_offset = 2;
    spec.total_kind = TotalKind::UNBOUNDED_PARAM;

    auto compiled = core.compile_model(make_mla_model(spec),
                                       device_name,
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::intel_gpu::hint::enable_sdpa_optimization(false));
    EXPECT_FALSE(exec_graph_has_stateless_kv(compiled));
    EXPECT_FALSE(exec_graph_has_layer_type(compiled, "scaled_dot_product_attention"));

    auto req = compiled.create_infer_request();
    const size_t N = static_cast<size_t>(spec.num_heads);
    const size_t D = static_cast<size_t>(spec.head_size);
    const size_t DV = static_cast<size_t>(spec.v_head_size);
    auto q_data = make_random_floats(N * D, 401);
    auto k_data = make_random_floats(D, 402);
    auto past_data = make_random_floats(6 * D, 403);
    for (size_t r = 3; r < 6; ++r) {
        std::fill_n(&past_data[r * D], D, std::numeric_limits<float>::quiet_NaN());
    }

    ov::Tensor q(ov::element::f32, {1, 1, N * D}, q_data.data());
    ov::Tensor k(ov::element::f32, {1, 1, D}, k_data.data());
    ov::Tensor past(ov::element::f32, {1, 1, 6, D}, past_data.data());
    ov::Tensor seqlens(ov::element::i32, {1});
    ov::Tensor total_t(ov::element::i32, {1});
    seqlens.data<int32_t>()[0] = 3;
    total_t.data<int32_t>()[0] = 7;

    req.set_input_tensor(0, q);
    req.set_input_tensor(1, k);
    req.set_input_tensor(2, past);
    req.set_input_tensor(3, seqlens);
    req.set_input_tensor(4, total_t);
    req.infer();

    std::vector<float> ref_out, ref_present;
    size_t ref_present_len = 0;
    size_t ref_valid_rows = 0;
    mla_reference(spec, 1, 6, 3, 7, q_data, k_data, past_data, ref_out, ref_present, ref_present_len, ref_valid_rows);

    const auto out = req.get_output_tensor(0);
    const auto present = req.get_output_tensor(1);
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 1, N * DV}));
    ASSERT_EQ(present.get_shape(), (ov::Shape{1, 1, 7, D}));
    for (size_t i = 0; i < ref_out.size(); ++i) {
        ASSERT_NEAR(out.data<const float>()[i], ref_out[i], 1e-4f) << "i=" << i;
    }
    for (size_t i = 0; i < ref_valid_rows * D; ++i) {
        ASSERT_NEAR(present.data<const float>()[i], ref_present[i], 1e-5f) << "i=" << i;
    }
}

}  // namespace
}  // namespace ov::test::intel_gpu
