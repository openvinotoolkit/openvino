// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_npu/config/npuw.hpp"
#include "lazy_tensor.hpp"
#include "openvino/cc/selective_build.h"
#include "openvino/op/ops.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "partitioning/partitioning.hpp"
#include "partitioning/patterns/opt.hpp"

namespace {

using ov::npuw::patterns::opt::Context;
using ov::npuw::patterns::opt::MoECompressedScaleGroupMajor;
using ov::op::internal::MOE;
using ov::op::internal::MOECompressed;

constexpr size_t kExperts = 4;
constexpr size_t kOutRows = 64;
constexpr size_t kGroupSize = 16;
constexpr size_t kTokens = 2;
constexpr size_t kTopK = 2;
const std::vector<size_t> kGroupMajor = {0, 2, 1};

constexpr bool group_major_matcher_enabled() {
#if defined(SELECTIVE_BUILD)
    return OV_CC_SCOPE_IS_ENABLED(ov_pass_MoECompressedScaleGroupMajor);
#else
    return true;
#endif
}

struct Options {
    bool has_zp = false;
    size_t groups = 4;
    ov::element::Type scale_type = ov::element::f16;
    bool rank4_scales = false;
    bool share_gate_up_scale = false;
    std::optional<size_t> overridden_scale;
    ov::element::Type overridden_type = ov::element::f16;
    bool mark_runtime_info = false;
    // Number of leading scales (gate, up, down) which are function inputs instead of closures
    size_t non_closure_scales = 0;
};

struct Graph {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<MOECompressed> moe;
    ov::ParameterVector scales;  // one per scale input of the MOE (gate, up, down)
    size_t param_base_idx = 0;
};

constexpr size_t kScaleInputs[] = {4, 7, 10};

Graph make_graph(const Options& opts = {}) {
    using ov::op::v0::Constant;
    using ov::op::v0::Parameter;

    const size_t K = opts.groups * kGroupSize;

    auto hidden_states = std::make_shared<Parameter>(ov::element::f16, ov::Shape{kTokens, K});
    auto routing_weights = std::make_shared<Parameter>(ov::element::f16, ov::Shape{kTokens, kTopK});
    auto topk_idx = std::make_shared<Parameter>(ov::element::i32, ov::Shape{kTokens, kTopK});

    ov::ParameterVector params{hidden_states, routing_weights, topk_idx};

    auto make_weight = [&] {
        return Constant::create(ov::element::u4, ov::Shape{kExperts, kOutRows, opts.groups, kGroupSize}, {1});
    };
    auto make_scale = [&](size_t index) {
        ov::Shape shape{kExperts, kOutRows, opts.groups};
        if (opts.rank4_scales) {
            shape.push_back(1);
        }
        const auto type = opts.overridden_scale == index ? opts.overridden_type : opts.scale_type;
        auto scale = std::make_shared<Parameter>(type, shape);
        if (opts.mark_runtime_info) {
            scale->get_rt_info()["test_scale_origin"] = std::string("scale_") + std::to_string(index);
        }
        return scale;
    };
    auto make_zp = [&]() -> ov::Output<ov::Node> {
        if (opts.has_zp) {
            return Constant::create(ov::element::u4, ov::Shape{kExperts, kOutRows, opts.groups, 1}, {0})->output(0);
        }
        // Absent zero point: a dynamic-typed placeholder
        auto zp = std::make_shared<Parameter>(ov::element::dynamic, ov::Shape{0});
        params.push_back(zp);
        return zp->output(0);
    };

    ov::OutputVector args{hidden_states, routing_weights, topk_idx};
    std::vector<std::shared_ptr<Parameter>> scales;
    for (size_t i = 0; i < 3; ++i) {
        std::shared_ptr<Parameter> scale;
        if (i == 1 && opts.share_gate_up_scale) {
            scale = scales.front();
        } else {
            scale = make_scale(i);
            scale->set_friendly_name(std::string("scale_") + std::to_string(i));
        }
        scales.push_back(scale);
        args.push_back(make_weight());
        args.push_back(scale);
        args.push_back(make_zp());
    }

    // Function inputs come first, closures after them
    ov::ParameterVector scale_params;
    for (const auto& s : scales) {
        if (std::find(scale_params.begin(), scale_params.end(), s) == scale_params.end()) {
            scale_params.push_back(s);
        }
    }
    for (size_t i = 0; i < opts.non_closure_scales; ++i) {
        params.push_back(scale_params[i]);
    }
    const size_t base = params.size();
    for (size_t i = opts.non_closure_scales; i < scale_params.size(); ++i) {
        params.push_back(scale_params[i]);
    }

    MOECompressed::Config config;
    config.expert_type = MOE::Expert_type::GEMM3_SWIGLU;
    config.activation_type = MOE::Activation_type::SWIGLU;
    config.hidden_size = K;
    config.inter_size = K;
    config.num_expert = kExperts;
    config.top_k = kTopK;
    config.group_size = opts.groups == 1 ? std::numeric_limits<size_t>::max() : kGroupSize;
    config.has_zp = opts.has_zp;
    config.out_type = ov::element::dynamic;

    auto moe = std::make_shared<MOECompressed>(args, config);
    moe->set_friendly_name("moe");
    moe->output(0).set_names({"moe_output"});
    auto result = std::make_shared<ov::op::v0::Result>(moe->output(0));
    result->set_friendly_name("moe_result");
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, params, "moe_compressed_scale_gm");
    return {model, moe, ov::ParameterVector(scales.begin(), scales.end()), base};
}

void run_pass(Graph& graph, Context& ctx, bool to_f32 = false) {
    ov::pass::GraphRewrite rewr;
    rewr.add_matcher<MoECompressedScaleGroupMajor>(std::ref(ctx), to_f32);
    rewr.run_on_model(graph.model);
}

std::shared_ptr<ov::Model> make_relaid_reference(const Options& opts, bool to_f32) {
    auto reference = make_graph(opts);
    for (size_t i = 0; i < reference.scales.size(); ++i) {
        const auto& scale = reference.scales[i];
        scale->set_partial_shape(ov::Shape{kExperts, opts.groups, kOutRows});
        if (to_f32 && scale->get_element_type() == ov::element::f16) {
            scale->set_element_type(ov::element::f32);
        }
        scale->validate_and_infer_types();
        auto order = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 2, 1});
        auto transpose = std::make_shared<ov::op::v1::Transpose>(scale, order);
        if (opts.mark_runtime_info) {
            const auto marker = std::string("scale_") + std::to_string(i);
            order->get_rt_info()["test_scale_origin"] = marker;
            transpose->get_rt_info()["test_scale_origin"] = marker;
        }
        reference.moe->input(kScaleInputs[i]).replace_source_output(transpose);
    }
    reference.moe->validate_and_infer_types();
    return reference.model;
}

class MoECompressedScaleGroupMajorGraphTest : public TransformationTestsF {
protected:
    void set_graph(Graph input, bool expect_relayout, bool to_f32 = false) {
        graph = std::move(input);
        model = graph.model;
        context = std::make_unique<Context>(model, graph.param_base_idx);
        expected_relayout = expect_relayout;
        for (const auto& scale : graph.scales) {
            expected_conversion.push_back(expect_relayout && to_f32 && scale->get_element_type() == ov::element::f16);
        }
        comparator.enable(FunctionsComparator::CONST_VALUES).enable(FunctionsComparator::ATTRIBUTES);
        if (!expect_relayout) {
            comparator.enable(FunctionsComparator::NAMES).enable(FunctionsComparator::CONSUMERS_COUNT);
        }
        manager.register_pass<ov::pass::GraphRewrite>()->add_matcher<MoECompressedScaleGroupMajor>(std::ref(*context),
                                                                                                   to_f32);
    }

    void set_case(const Options& opts, bool expect_relayout, bool to_f32 = false) {
        set_graph(make_graph(opts), expect_relayout, to_f32);
        if (expect_relayout) {
            model_ref = make_relaid_reference(opts, to_f32);
        }
    }

    void TearDown() override {
        if (test_skipped) {
            return;
        }
        TransformationTestsF::TearDown();
        ASSERT_NE(context, nullptr);
        if (expect_callback) {
            EXPECT_TRUE(callback_called);
        }
        if (!expected_relayout) {
            EXPECT_TRUE(context->closures_to_permute.empty());
            EXPECT_TRUE(context->closures_to_f32.empty());
            return;
        }
        ASSERT_EQ(context->closures_to_permute.size(), graph.scales.size());
        EXPECT_EQ(context->closures_to_f32.size(),
                  static_cast<size_t>(std::count(expected_conversion.begin(), expected_conversion.end(), true)));
        for (size_t i = 0; i < graph.scales.size(); ++i) {
            const auto& scale = graph.scales[i];
            ASSERT_EQ(context->closures_to_permute.count(scale), 1u);
            EXPECT_EQ(context->closures_to_permute.at(scale), kGroupMajor);
            EXPECT_EQ(context->closures_to_f32.count(scale), expected_conversion[i] ? 1u : 0u);
        }
    }

    Graph graph;
    std::unique_ptr<Context> context;
    bool expected_relayout = false;
    bool expect_callback = false;
    bool callback_called = false;
    std::vector<bool> expected_conversion;
};

class MoECompressedScaleGroupMajorEnabledGraphTest : public MoECompressedScaleGroupMajorGraphTest {
protected:
    void SetUp() override {
        if (!group_major_matcher_enabled()) {
            test_skipped = true;
            GTEST_SKIP() << "MoECompressedScaleGroupMajor is excluded from this selective build";
        }
        TransformationTestsF::SetUp();
    }
};

class MoECompressedScaleGroupMajorUnsupportedInputTest : public MoECompressedScaleGroupMajorGraphTest,
                                                         public ::testing::WithParamInterface<size_t> {};

}  // namespace

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, RelayoutsAllThreeScales) {
    set_case({}, true);
}

TEST(MoECompressedScaleGroupMajorSelectiveBuildTest, RespectsMatcherScope) {
    auto graph = make_graph();
    Context ctx(graph.model, graph.param_base_idx);
    ov::pass::GraphRewrite rewr;
    const auto pass = rewr.add_matcher<MoECompressedScaleGroupMajor>(std::ref(ctx));
    constexpr bool enabled = group_major_matcher_enabled();
    ASSERT_EQ(pass->get_matcher() != nullptr, enabled);
    if (enabled) {
        EXPECT_EQ(pass->get_matcher()->get_name(), "MoECompressedScaleGroupMajor");
    }
    EXPECT_EQ(rewr.run_on_model(graph.model), enabled);
    EXPECT_EQ(ctx.closures_to_permute.size(), enabled ? 3u : 0u);
}

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, RelayoutsF32Scales) {
    Options opts;
    opts.scale_type = ov::element::f32;
    set_case(opts, true);
}

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, PreservesScaleRuntimeInfo) {
    Options opts;
    opts.mark_runtime_info = true;
    set_case(opts, true);
}

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, ConvertsF16ScalesToF32WhenRequested) {
    set_case({}, true, true);
}

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, F32ScalesNeedNoConversion) {
    Options opts;
    opts.scale_type = ov::element::f32;
    set_case(opts, true, true);
}

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, ConvertsOnlyF16InMixedScaleTypes) {
    Options opts;
    opts.overridden_scale = 1u;
    opts.overridden_type = ov::element::f32;
    set_case(opts, true, true);
}

// The partitioner builds permute(...).convert(f32) for these closures
TEST(MoECompressedScaleGroupMajorTest, F32ClosureDataIsPermutedAndConverted) {
    if (!group_major_matcher_enabled()) {
        GTEST_SKIP() << "MoECompressedScaleGroupMajor is excluded from this selective build";
    }
    constexpr size_t G = 4;
    std::vector<ov::float16> raw(kExperts * kOutRows * G);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = ov::float16(static_cast<float>(i % 1024) * 0.125f);
    }
    auto source =
        std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{kExperts, kOutRows, G}, raw.data());

    auto graph = make_graph();
    Context ctx(graph.model, graph.param_base_idx);
    run_pass(graph, ctx, /*to_f32=*/true);
    ASSERT_EQ(ctx.closures_to_f32.count(graph.scales[0]), 1u);

    auto lazy = ov::npuw::weights::LazyTensor(source)
                    .permute(ctx.closures_to_permute.at(graph.scales[0]))
                    .convert(ov::element::f32);
    const auto meta = lazy.eval_meta();
    EXPECT_EQ(meta.shape, graph.scales[0]->get_shape());
    EXPECT_EQ(meta.type, graph.scales[0]->get_element_type());

    const auto evaluated = lazy.eval();
    ASSERT_EQ(evaluated.get_element_type(), ov::element::f32);
    ASSERT_EQ(evaluated.get_shape(), (ov::Shape{kExperts, G, kOutRows}));
    const auto* data = static_cast<const float*>(evaluated.data());
    for (size_t e = 0; e < kExperts; ++e) {
        for (size_t g = 0; g < G; ++g) {
            for (size_t n = 0; n < kOutRows; ++n) {
                ASSERT_EQ(data[(e * G + g) * kOutRows + n], static_cast<float>(raw[(e * kOutRows + n) * G + g]))
                    << "e=" << e << " g=" << g << " n=" << n;
            }
        }
    }
}

// The lazy closure which the partitioner builds from ctx.closures_to_permute holds the group-major data
TEST(MoECompressedScaleGroupMajorTest, ClosureDataIsPermutedOriginal) {
    if (!group_major_matcher_enabled()) {
        GTEST_SKIP() << "MoECompressedScaleGroupMajor is excluded from this selective build";
    }
    constexpr size_t G = 4;
    std::vector<uint16_t> raw(kExperts * kOutRows * G);
    std::iota(raw.begin(), raw.end(), uint16_t{1});
    auto source =
        std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{kExperts, kOutRows, G}, raw.data());

    auto graph = make_graph();
    Context ctx(graph.model, graph.param_base_idx);
    run_pass(graph, ctx);
    ASSERT_EQ(ctx.closures_to_permute.size(), 3u);

    auto lazy = ov::npuw::weights::LazyTensor(source).permute(ctx.closures_to_permute.at(graph.scales[0]));
    const auto meta = lazy.eval_meta();
    EXPECT_EQ(meta.shape, graph.scales[0]->get_shape());
    EXPECT_EQ(meta.type, graph.scales[0]->get_element_type());

    const auto evaluated = lazy.eval();
    ASSERT_EQ(evaluated.get_shape(), (ov::Shape{kExperts, G, kOutRows}));
    const auto* data = static_cast<const uint16_t*>(evaluated.data());
    for (size_t e = 0; e < kExperts; ++e) {
        for (size_t g = 0; g < G; ++g) {
            for (size_t n = 0; n < kOutRows; ++n) {
                ASSERT_EQ(data[(e * G + g) * kOutRows + n], raw[(e * kOutRows + n) * G + g])
                    << "e=" << e << " g=" << g << " n=" << n;
            }
        }
    }
}

TEST(MoECompressedScaleGroupMajorTest, RelayoutsF16AndF32WithUnalignedDimensions) {
    constexpr size_t experts = 2;
    constexpr size_t rows = 17;
    constexpr size_t groups = 5;
    const ov::Shape shape{experts, rows, groups};
    std::vector<ov::float16> f16(experts * rows * groups);
    std::vector<float> f32(f16.size());
    for (size_t i = 0; i < f16.size(); ++i) {
        f32[i] = static_cast<float>(i) * 0.125f;
        f16[i] = ov::float16(f32[i]);
    }

    auto f16_source = std::make_shared<ov::op::v0::Constant>(ov::element::f16, shape, f16.data());
    auto f32_source = std::make_shared<ov::op::v0::Constant>(ov::element::f32, shape, f32.data());
    const auto f16_result = ov::npuw::weights::LazyTensor(f16_source).permute(kGroupMajor).eval();
    const auto f32_result = ov::npuw::weights::LazyTensor(f32_source).permute(kGroupMajor).eval();
    ASSERT_EQ(f16_result.get_shape(), (ov::Shape{experts, groups, rows}));
    ASSERT_EQ(f32_result.get_shape(), (ov::Shape{experts, groups, rows}));
    for (size_t e = 0; e < experts; ++e) {
        for (size_t g = 0; g < groups; ++g) {
            for (size_t n = 0; n < rows; ++n) {
                const auto source_idx = (e * rows + n) * groups + g;
                const auto target_idx = (e * groups + g) * rows + n;
                EXPECT_EQ(f16_result.data<ov::float16>()[target_idx], f16[source_idx]);
                EXPECT_EQ(f32_result.data<float>()[target_idx], f32[source_idx]);
            }
        }
    }
}

class MoECompressedScaleGroupMajorPartitioningTest : public ::testing::TestWithParam<std::tuple<bool, bool>> {
protected:
    void SetUp() override {
        if (!group_major_matcher_enabled()) {
            GTEST_SKIP() << "MoECompressedScaleGroupMajor is excluded from this selective build";
        }
    }
};

TEST_P(MoECompressedScaleGroupMajorPartitioningTest, ConvertsTheCorrectFoldedClosureSlots) {
    const auto [to_f32, share_source] = GetParam();
    auto input = make_graph();
    std::vector<std::vector<float>> values(3, std::vector<float>(kExperts * kOutRows * 4));
    std::vector<std::shared_ptr<ov::op::v0::Constant>> sources;
    for (size_t i = 0; i < values.size(); ++i) {
        for (size_t j = 0; j < values[i].size(); ++j) {
            values[i][j] = static_cast<float>((j % 127) + i * 200) * 0.125f;
        }
        sources.push_back(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{kExperts, kOutRows, 4}, values[i]));
    }
    if (share_source) {
        sources[1] = sources[0];
        values[1] = values[0];
    }
    for (size_t i = 0; i < sources.size(); ++i) {
        input.moe->input(kScaleInputs[i]).replace_source_output(sources[i]);
        input.model->remove_parameter(input.scales[i]);
    }
    input.model->validate_nodes_and_infer_types();

    auto options = std::make_shared<::intel_npu::OptionsDesc>();
    ::intel_npu::registerNPUWOptions(*options);
    ::intel_npu::Config cfg(options);
    cfg.update({{"NPUW_ONLINE_PIPELINE", "NONE"},
                {"NPUW_FUNCALL_FOR_ALL", "YES"},
                {"NPUW_FOLD", "YES"},
                {"NPUW_DQ", "NO"},
                {"NPUW_MOE_SCALE_GM", "YES"},
                {"NPUW_MOE_SCALE_GM_F32", to_f32 ? "YES" : "NO"}});
    const auto partitioning = ov::npuw::getPartitioning(input.model, cfg);
    ASSERT_EQ(partitioning.functions.size(), 1u);
    const auto& function = partitioning.functions.begin()->second;
    const auto funcall = std::find_if(partitioning.subgraphs.begin(),
                                      partitioning.subgraphs.end(),
                                      [](const ov::npuw::Subgraph& subgraph) {
                                          return !subgraph._funcall.empty();
                                      });
    ASSERT_NE(funcall, partitioning.subgraphs.end());
    std::shared_ptr<MOECompressed> moe;
    for (const auto& node : function._model->get_ops()) {
        if (const auto candidate = ov::as_type_ptr<MOECompressed>(node)) {
            ASSERT_EQ(moe, nullptr);
            moe = candidate;
        }
    }
    ASSERT_NE(moe, nullptr);
    std::vector<int64_t> closure_indices;
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(moe->get_input_node_shared_ptr(kScaleInputs[i]));
        ASSERT_NE(transpose, nullptr);
        const auto param = ov::as_type_ptr<ov::op::v0::Parameter>(transpose->get_input_node_shared_ptr(0));
        ASSERT_NE(param, nullptr);
        const auto param_idx = function._model->get_parameter_index(param);
        ASSERT_GE(param_idx, static_cast<int64_t>(function._param_offset));
        const auto closure_idx = param_idx - static_cast<int64_t>(function._param_offset);
        ASSERT_LT(static_cast<size_t>(closure_idx), funcall->_lazy_closure.size());
        closure_indices.push_back(closure_idx);
        const auto result = funcall->_lazy_closure[closure_idx].eval();
        ASSERT_EQ(result.get_shape(), (ov::Shape{kExperts, 4, kOutRows}));
        ASSERT_EQ(result.get_element_type(), to_f32 ? ov::element::f32 : ov::element::f16);
        for (size_t e = 0; e < kExperts; ++e) {
            for (size_t g = 0; g < 4; ++g) {
                for (size_t n = 0; n < kOutRows; ++n) {
                    const auto src = (e * kOutRows + n) * 4 + g;
                    const auto dst = (e * 4 + g) * kOutRows + n;
                    const auto actual = to_f32 ? result.data<const float>()[dst]
                                               : static_cast<float>(result.data<const ov::float16>()[dst]);
                    ASSERT_EQ(actual, values[i][src])
                        << "scale=" << i << " expert=" << e << " group=" << g << " row=" << n;
                }
            }
        }
    }
    EXPECT_NE(closure_indices[0], closure_indices[1]);
    EXPECT_NE(closure_indices[0], closure_indices[2]);
    EXPECT_NE(closure_indices[1], closure_indices[2]);
}

INSTANTIATE_TEST_SUITE_P(ScaleTypesAndSharing,
                         MoECompressedScaleGroupMajorPartitioningTest,
                         ::testing::Values(std::make_tuple(false, false),
                                           std::make_tuple(true, false),
                                           std::make_tuple(true, true)));

TEST_F(MoECompressedScaleGroupMajorGraphTest, SkipsWhenZeroPointsArePresent) {
    Options opts;
    opts.has_zp = true;
    set_case(opts, false);
}

TEST_F(MoECompressedScaleGroupMajorGraphTest, SkipsPerChannelScales) {
    Options opts;
    opts.groups = 1;
    set_case(opts, false);
}

TEST_F(MoECompressedScaleGroupMajorGraphTest, SkipsWhenAnyScaleIsNotAClosure) {
    Options opts;
    opts.non_closure_scales = 1;
    set_case(opts, false);
}

TEST_F(MoECompressedScaleGroupMajorGraphTest, SkipsRank4Scales) {
    Options opts;
    opts.rank4_scales = true;
    set_case(opts, false);
}

TEST_F(MoECompressedScaleGroupMajorGraphTest, SkipsUnsupportedScaleType) {
    Options opts;
    opts.scale_type = ov::element::bf16;
    set_case(opts, false);
}

TEST_P(MoECompressedScaleGroupMajorUnsupportedInputTest, SkipsWhenAnyScaleHasUnsupportedType) {
    Options opts;
    opts.overridden_scale = GetParam();
    opts.overridden_type = ov::element::bf16;
    set_case(opts, false);
}

INSTANTIATE_TEST_SUITE_P(EachScale, MoECompressedScaleGroupMajorUnsupportedInputTest, ::testing::Values(0u, 1u, 2u));

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, HonorsTransformationCallback) {
    set_case({}, false);
    expect_callback = true;
    manager.get_pass_config()->set_callback<MoECompressedScaleGroupMajor>(
        [this](const std::shared_ptr<const ov::Node>&) {
            callback_called = true;
            return true;
        });
}

TEST_F(MoECompressedScaleGroupMajorGraphTest, SkipsWhenAScaleIsSharedBetweenInputs) {
    Options opts;
    opts.share_gate_up_scale = true;
    set_case(opts, false);
}

TEST_F(MoECompressedScaleGroupMajorEnabledGraphTest, SecondRunLeavesRelaidGraphAlone) {
    auto input = make_graph();
    Context first(input.model, input.param_base_idx);
    run_pass(input, first);
    ASSERT_EQ(first.closures_to_permute.size(), 3u);
    set_graph(std::move(input), false);
}
