// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <algorithm>
#include <array>
#include <cmath>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/moe_router_fused.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/runtime/engine.hpp>
#include <intel_gpu/runtime/layout.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <numeric>
#include <vector>

#include "../../common/random_generator.hpp"
#include "../test_utils/test_utils.h"

using namespace cldnn;
using namespace ::tests;

struct MoeRouterTestParams {
    size_t num_tokens;
    size_t num_experts;
    size_t top_k;
    bool padded = false;
    bool dynamic_shape = false;
    size_t batch_size = 0;
};

static memory::ptr make_router_logits(engine& engine, const MoeRouterTestParams& param, const std::vector<ov::float16>& logits_data) {
    ov::PartialShape input_shape{static_cast<int64_t>(param.num_tokens), static_cast<int64_t>(param.num_experts)};
    const size_t sequence_length = param.batch_size == 0 ? 1 : param.num_tokens / param.batch_size;
    if (param.batch_size != 0) {
        input_shape = {static_cast<int64_t>(param.batch_size), static_cast<int64_t>(sequence_length), static_cast<int64_t>(param.num_experts)};
    }
    layout logits_layout{input_shape, data_types::f16, format::bfyx};
    if (param.padded) {
        std::vector<ov::Dimension::value_type> lower_padding(input_shape.size(), 0);
        std::vector<ov::Dimension::value_type> upper_padding(input_shape.size(), 0);
        lower_padding.back() = 3;
        upper_padding.back() = 5;
        logits_layout.data_padding = padding{lower_padding, upper_padding};
    }
    auto logits_mem = engine.allocate_memory(logits_layout);
    std::vector<ov::float16> storage(logits_layout.get_linear_size(), ov::float16(10.0f));
    const auto pitches = logits_layout.get_pitches();
    for (size_t token = 0; token < param.num_tokens; ++token) {
        for (size_t expert = 0; expert < param.num_experts; ++expert) {
            const size_t offset =
                logits_layout.get_linear_offset() + (token / sequence_length) * pitches[0] + (token % sequence_length) * pitches[1] + expert * pitches.back();
            storage[offset] = logits_data[token * param.num_experts + expert];
        }
    }
    set_values(logits_mem, storage);
    return logits_mem;
}

class moe_router_fused_softmax_gpu : public ::testing::TestWithParam<MoeRouterTestParams> {};

TEST_P(moe_router_fused_softmax_gpu, router_accuracy_test) {
    auto param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    const size_t num_tokens = param.num_tokens;
    const size_t num_experts = param.num_experts;
    const size_t top_k = param.top_k;

    // Generate random logits
    auto logits_data = rg.generate_random_1d<ov::float16>(num_tokens * num_experts, -2.0f, 2.0f, 1000);

    // Create input memory
    auto logits_mem = make_router_logits(engine, param, logits_data);
    get_test_stream().finish();

    // Build topology
    topology topology;
    auto logits_layout = logits_mem->get_layout();
    if (param.dynamic_shape) {
        logits_layout.set_partial_shape(ov::PartialShape::dynamic(logits_layout.get_partial_shape().size()));
    }
    topology.add(input_layout("logits", logits_layout));

    MoERouterFused::Config config;
    config.num_expert = num_experts;
    config.top_k = top_k;
    config.routing_type = MoERouterFused::RoutingType::SOFTMAX;

    topology.add(moe_router_fused("router", {input_info("logits")}, config));
    topology.add(reorder("topk_weights", input_info("router", 0), format::bfyx, data_types::f16));
    topology.add(reorder("topk_indices", input_info("router", 1), format::bfyx, data_types::i32));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("logits", logits_mem);

    auto outputs = network.execute();
    get_test_stream().flush();

    auto weights_mem = outputs.at("topk_weights").get_memory();
    auto indices_mem = outputs.at("topk_indices").get_memory();

    cldnn::mem_lock<ov::float16, mem_lock_type::read> weights_ptr(weights_mem, get_test_stream());
    cldnn::mem_lock<int32_t, mem_lock_type::read> indices_ptr(indices_mem, get_test_stream());

    // Compute reference: softmax + top-k + normalize
    for (size_t t = 0; t < num_tokens; ++t) {
        // Softmax
        std::vector<float> logits(num_experts);
        float max_val = std::numeric_limits<float>::lowest();
        for (size_t e = 0; e < num_experts; ++e) {
            logits[e] = static_cast<float>(logits_data[t * num_experts + e]);
            if (logits[e] > max_val) max_val = logits[e];
        }
        float sum_exp = 0.0f;
        for (size_t e = 0; e < num_experts; ++e) {
            logits[e] = std::exp(logits[e] - max_val);
            sum_exp += logits[e];
        }
        for (size_t e = 0; e < num_experts; ++e) {
            logits[e] /= sum_exp;
        }

        // Top-k by sorting
        std::vector<std::pair<float, size_t>> expert_weights;
        for (size_t e = 0; e < num_experts; ++e) {
            expert_weights.push_back({logits[e], e});
        }
        std::partial_sort(expert_weights.begin(),
                          expert_weights.begin() + top_k,
                          expert_weights.end(),
                          [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });

        // Normalize top-k weights
        float sum_weights = 0.0f;
        for (size_t k = 0; k < top_k; ++k)
            sum_weights += expert_weights[k].first;

        // Compare
        for (size_t k = 0; k < top_k; ++k) {
            float ref_weight = expert_weights[k].first / sum_weights;
            int32_t ref_index = static_cast<int32_t>(expert_weights[k].second);

            float actual_weight = static_cast<float>(weights_ptr[t * top_k + k]);
            int32_t actual_index = indices_ptr[t * top_k + k];

            ASSERT_NEAR(actual_weight, ref_weight, 0.01f)
                << "Token " << t << ", k=" << k << " weight mismatch";
            ASSERT_EQ(actual_index, ref_index)
                << "Token " << t << ", k=" << k << " index mismatch";
        }
    }
}

class moe_router_fused_sigmoid_bias_gpu : public ::testing::TestWithParam<MoeRouterTestParams> {};

TEST_P(moe_router_fused_sigmoid_bias_gpu, router_accuracy_test) {
    auto param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    // Before Xe3p the router sorts sigmoid + bias in the input precision (f16), while the reference below is fp32.
    // With many experts the two orders differ on close values.
    if (param.num_experts >= 128 && engine.get_device_info().arch < gpu_arch::xe3p) {
        GTEST_SKIP() << "Large expert counts require the Xe3p FP32 subgroup top-k router";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    const size_t num_tokens = param.num_tokens;
    const size_t num_experts = param.num_experts;
    const size_t top_k = param.top_k;

    // Generate random data
    auto logits_data = rg.generate_random_1d<ov::float16>(num_tokens * num_experts, -2.0f, 2.0f, 1000);
    auto bias_data = rg.generate_random_1d<ov::float16>(num_experts, -0.5f, 0.5f, 1000);
    ov::float16 eps_val = ov::float16(1e-6f);

    // Create memories
    auto logits_mem = make_router_logits(engine, param, logits_data);
    get_test_stream().finish();

    auto bias_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(num_experts)},
                                                  data_types::f16, format::bfyx});
    set_values(bias_mem, bias_data);
    get_test_stream().finish();

    auto eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
    set_values(eps_mem, {eps_val});
    get_test_stream().finish();

    // Build topology
    topology topology;
    auto logits_layout = logits_mem->get_layout();
    if (param.dynamic_shape) {
        logits_layout.set_partial_shape(ov::PartialShape::dynamic(logits_layout.get_partial_shape().size()));
    }
    topology.add(input_layout("logits", logits_layout));
    topology.add(data("bias", bias_mem));
    topology.add(data("eps", eps_mem));

    MoERouterFused::Config config;
    config.num_expert = num_experts;
    config.top_k = top_k;
    config.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;

    topology.add(moe_router_fused("router", {input_info("logits"), input_info("bias"), input_info("eps")}, config));
    topology.add(reorder("topk_weights", input_info("router", 0), format::bfyx, data_types::f16));
    topology.add(reorder("topk_indices", input_info("router", 1), format::bfyx, data_types::i32));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("logits", logits_mem);

    auto outputs = network.execute();
    get_test_stream().flush();

    auto weights_mem = outputs.at("topk_weights").get_memory();
    auto indices_mem = outputs.at("topk_indices").get_memory();

    cldnn::mem_lock<ov::float16, mem_lock_type::read> weights_ptr(weights_mem, get_test_stream());
    cldnn::mem_lock<int32_t, mem_lock_type::read> indices_ptr(indices_mem, get_test_stream());

    // Compute reference: sigmoid + bias topk + normalize
    for (size_t t = 0; t < num_tokens; ++t) {
        // Sigmoid
        std::vector<float> sigmoid_scores(num_experts);
        for (size_t e = 0; e < num_experts; ++e) {
            float logit = static_cast<float>(logits_data[t * num_experts + e]);
            sigmoid_scores[e] = 1.0f / (1.0f + std::exp(-logit));
        }

        // Selection = sigmoid + bias
        std::vector<std::pair<float, size_t>> expert_weights;
        for (size_t e = 0; e < num_experts; ++e) {
            float score = sigmoid_scores[e] + static_cast<float>(bias_data[e]);
            expert_weights.push_back({score, e});
        }
        std::partial_sort(expert_weights.begin(),
                          expert_weights.begin() + top_k,
                          expert_weights.end(),
                          [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });

        // Normalize using raw sigmoid values at top-k indices + eps
        float sum_weights = 0.0f;
        for (size_t k = 0; k < top_k; ++k)
            sum_weights += sigmoid_scores[expert_weights[k].second];
        sum_weights += static_cast<float>(eps_val);

        // Compare
        for (size_t k = 0; k < top_k; ++k) {
            float ref_weight = sigmoid_scores[expert_weights[k].second] / sum_weights;
            int32_t ref_index = static_cast<int32_t>(expert_weights[k].second);

            float actual_weight = static_cast<float>(weights_ptr[t * top_k + k]);
            int32_t actual_index = indices_ptr[t * top_k + k];

            ASSERT_NEAR(actual_weight, ref_weight, 0.02f)
                << "Token " << t << ", k=" << k << " weight mismatch";
            ASSERT_EQ(actual_index, ref_index)
                << "Token " << t << ", k=" << k << " index mismatch";
        }
    }
}

// Fewer than top_k experts have a finite score: the router must still take each expert only one time.
static void run_router_removed_experts(MoERouterFused::RoutingType routing_type) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    constexpr size_t num_experts = 32;
    constexpr size_t top_k = 4;
    const bool sigmoid_bias = routing_type == MoERouterFused::RoutingType::SIGMOID_BIAS;
    const auto removed = ov::float16(-std::numeric_limits<float>::infinity());

    // two experts stay: their scores come from the logits (softmax) or from the bias (sigmoid)
    std::vector<ov::float16> logits_data(num_experts, sigmoid_bias ? ov::float16(0.0f) : removed);
    std::vector<ov::float16> bias_data(num_experts, removed);
    if (sigmoid_bias) {
        bias_data[0] = ov::float16(1.0f);
        bias_data[1] = ov::float16(0.0f);
    } else {
        logits_data[0] = ov::float16(2.0f);
        logits_data[1] = ov::float16(1.0f);
    }

    auto logits_mem = engine.allocate_memory(layout{ov::PartialShape{1, num_experts}, data_types::f16, format::bfyx});
    set_values(logits_mem, logits_data);

    topology topology;
    topology.add(input_layout("logits", logits_mem->get_layout()));
    std::vector<input_info> router_inputs = {input_info("logits")};
    if (sigmoid_bias) {
        auto bias_mem = engine.allocate_memory(layout{ov::PartialShape{1, num_experts}, data_types::f16, format::bfyx});
        set_values(bias_mem, bias_data);
        auto eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(eps_mem, {ov::float16(1e-6f)});
        topology.add(data("bias", bias_mem));
        topology.add(data("eps", eps_mem));
        router_inputs.push_back(input_info("bias"));
        router_inputs.push_back(input_info("eps"));
    }

    MoERouterFused::Config config;
    config.num_expert = num_experts;
    config.top_k = top_k;
    config.routing_type = routing_type;
    topology.add(moe_router_fused("router", router_inputs, config));
    topology.add(reorder("topk_weights", input_info("router", 0), format::bfyx, data_types::f16));
    topology.add(reorder("topk_indices", input_info("router", 1), format::bfyx, data_types::i32));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("logits", logits_mem);
    auto outputs = network.execute();

    cldnn::mem_lock<ov::float16, mem_lock_type::read> weights_ptr(outputs.at("topk_weights").get_memory(), get_test_stream());
    cldnn::mem_lock<int32_t, mem_lock_type::read> indices_ptr(outputs.at("topk_indices").get_memory(), get_test_stream());

    for (size_t k = 0; k < top_k; ++k) {
        ASSERT_EQ(indices_ptr[k], static_cast<int32_t>(k)) << "k=" << k;
    }
    // softmax of (2, 1, -inf, -inf); sigmoid routing normalizes the four selected sigmoid(0) values
    const std::vector<float> expected = sigmoid_bias ? std::vector<float>{0.25f, 0.25f, 0.25f, 0.25f} : std::vector<float>{0.7311f, 0.2689f, 0.0f, 0.0f};
    for (size_t k = 0; k < top_k; ++k) {
        ASSERT_NEAR(static_cast<float>(weights_ptr[k]), expected[k], 0.01f) << "k=" << k;
    }
}

TEST(moe_router_fused_gpu, softmax_removed_experts_are_not_repeated) {
    run_router_removed_experts(MoERouterFused::RoutingType::SOFTMAX);
}

TEST(moe_router_fused_gpu, sigmoid_bias_removed_experts_are_not_repeated) {
    run_router_removed_experts(MoERouterFused::RoutingType::SIGMOID_BIAS);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_router_fused_softmax_gpu,
                         ::testing::Values(MoeRouterTestParams{1, 4, 2},
                                           MoeRouterTestParams{4, 4, 2},
                                           MoeRouterTestParams{16, 8, 2},
                                           MoeRouterTestParams{1, 8, 4},
                                           MoeRouterTestParams{1, 8, 4, true},
                                           MoeRouterTestParams{4, 8, 2, true},
                                           MoeRouterTestParams{6, 8, 2, true, false, 2},
                                           MoeRouterTestParams{4, 8, 2, true, true},
                                           MoeRouterTestParams{6, 8, 2, true, true, 2},
                                           MoeRouterTestParams{6, 8, 2, false, false, 2},
                                           MoeRouterTestParams{6, 8, 2, false, true, 2}));

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_router_fused_sigmoid_bias_gpu,
                         ::testing::Values(MoeRouterTestParams{1, 4, 2},
                                           MoeRouterTestParams{4, 4, 2},
                                           MoeRouterTestParams{16, 8, 2},
                                           MoeRouterTestParams{1, 8, 4},
                                           MoeRouterTestParams{1, 8, 4, true},
                                           MoeRouterTestParams{4, 8, 2, true},
                                           MoeRouterTestParams{6, 8, 2, true, false, 2},
                                           MoeRouterTestParams{4, 8, 2, true, true},
                                           MoeRouterTestParams{6, 8, 2, true, true, 2},
                                           MoeRouterTestParams{6, 8, 2, false, false, 2},
                                           MoeRouterTestParams{6, 8, 2, false, true, 2}));

// E=128 (gemma-4) and E=256 (qwen3.6) with top_k=8, including T=1 and non-multiples of TOKENS_PER_WG (T=5, T=67).
INSTANTIATE_TEST_SUITE_P(smoke_large_experts,
                         moe_router_fused_softmax_gpu,
                         ::testing::Values(MoeRouterTestParams{1, 128, 8},
                                           MoeRouterTestParams{5, 128, 8},
                                           MoeRouterTestParams{67, 128, 8, true, true},
                                           MoeRouterTestParams{1, 256, 8},
                                           MoeRouterTestParams{5, 256, 8},
                                           MoeRouterTestParams{67, 256, 8, true, true}));

INSTANTIATE_TEST_SUITE_P(smoke_large_experts,
                         moe_router_fused_sigmoid_bias_gpu,
                         ::testing::Values(MoeRouterTestParams{1, 128, 8},
                                           MoeRouterTestParams{5, 128, 8},
                                           MoeRouterTestParams{67, 128, 8, true, true},
                                           MoeRouterTestParams{1, 256, 8},
                                           MoeRouterTestParams{5, 256, 8},
                                           MoeRouterTestParams{67, 256, 8, true, true}));

TEST(moe_router_fused_tie_break_gpu, exact_tie_breaking_softmax_and_sigmoid_bias) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    for (size_t num_experts : {size_t{128}, size_t{256}}) {
        constexpr size_t num_tokens = 5;  // non-multiple of TOKENS_PER_WG
        constexpr size_t top_k = 8;

        // Construct logits with intentional exact ties across different subgroup lanes and m-slots:
        // Three experts tied at 2.0f, four experts tied at 1.5f, three experts tied at 1.0f, rest -1.0f.
        std::vector<ov::float16> logits_data(num_tokens * num_experts, ov::float16(-1.0f));
        std::vector<std::array<int32_t, top_k>> expected_indices(num_tokens);
        for (size_t t = 0; t < num_tokens; ++t) {
            const size_t base = t * 3;
            const std::array<size_t, 3> tier1 = {base + 3, base + 35, base + 99};              // tied @ 2.0
            const std::array<size_t, 4> tier2 = {base + 7, base + 39, base + 71, base + 103};  // tied @ 1.5
            const std::array<size_t, 3> tier3 = {base + 11, base + 43, base + 107};            // tied @ 1.0
            for (size_t idx : tier1)
                logits_data[t * num_experts + idx] = ov::float16(2.0f);
            for (size_t idx : tier2)
                logits_data[t * num_experts + idx] = ov::float16(1.5f);
            for (size_t idx : tier3)
                logits_data[t * num_experts + idx] = ov::float16(1.0f);
            // Smallest expert index must win within each tied tier; only the smallest of tier3 fits in top-8.
            expected_indices[t] = {static_cast<int32_t>(tier1[0]),
                                   static_cast<int32_t>(tier1[1]),
                                   static_cast<int32_t>(tier1[2]),
                                   static_cast<int32_t>(tier2[0]),
                                   static_cast<int32_t>(tier2[1]),
                                   static_cast<int32_t>(tier2[2]),
                                   static_cast<int32_t>(tier2[3]),
                                   static_cast<int32_t>(tier3[0])};
        }

        MoeRouterTestParams param{num_tokens, num_experts, top_k};
        auto logits_mem = make_router_logits(engine, param, logits_data);
        get_test_stream().finish();

        // 1. Softmax Top-K tie-breaking check
        {
            topology topo;
            topo.add(input_layout("logits", logits_mem->get_layout()));
            MoERouterFused::Config cfg;
            cfg.num_expert = num_experts;
            cfg.top_k = top_k;
            cfg.routing_type = MoERouterFused::RoutingType::SOFTMAX;
            topo.add(moe_router_fused("router", {input_info("logits")}, cfg));
            topo.add(reorder("topk_weights", input_info("router", 0), format::bfyx, data_types::f16));
            topo.add(reorder("topk_indices", input_info("router", 1), format::bfyx, data_types::i32));

            auto net_cfg = get_test_default_config(engine);
            net_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            network net(engine, topo, net_cfg);
            net.set_input_data("logits", logits_mem);
            auto outputs = net.execute();
            get_test_stream().flush();

            auto weights_mem = outputs.at("topk_weights").get_memory();
            auto indices_mem = outputs.at("topk_indices").get_memory();
            cldnn::mem_lock<ov::float16, mem_lock_type::read> w_ptr(weights_mem, get_test_stream());
            cldnn::mem_lock<int32_t, mem_lock_type::read> idx_ptr(indices_mem, get_test_stream());

            const float e0 = 1.0f;
            const float e1 = std::exp(1.5f - 2.0f);
            const float e2 = std::exp(1.0f - 2.0f);
            const float sum_e = 3.0f * e0 + 4.0f * e1 + 1.0f * e2;
            const std::array<float, top_k> ref_w = {e0 / sum_e, e0 / sum_e, e0 / sum_e, e1 / sum_e, e1 / sum_e, e1 / sum_e, e1 / sum_e, e2 / sum_e};

            for (size_t t = 0; t < num_tokens; ++t) {
                for (size_t k = 0; k < top_k; ++k) {
                    ASSERT_EQ(idx_ptr[t * top_k + k], expected_indices[t][k]) << "SOFTMAX E=" << num_experts << " t=" << t << " k=" << k;
                    ASSERT_NEAR(static_cast<float>(w_ptr[t * top_k + k]), ref_w[k], 2e-3f) << "SOFTMAX E=" << num_experts << " t=" << t << " k=" << k;
                }
            }
        }

        // 2. Sigmoid + Bias Top-K tie-breaking check (uniform zero bias keeps exact ties)
        {
            auto bias_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(num_experts)}, data_types::f16, format::bfyx});
            set_values(bias_mem, std::vector<ov::float16>(num_experts, ov::float16(0.0f)));
            auto eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
            set_values(eps_mem, {ov::float16(1e-6f)});
            get_test_stream().finish();

            topology topo;
            topo.add(input_layout("logits", logits_mem->get_layout()));
            topo.add(data("bias", bias_mem));
            topo.add(data("eps", eps_mem));
            MoERouterFused::Config cfg;
            cfg.num_expert = num_experts;
            cfg.top_k = top_k;
            cfg.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
            topo.add(moe_router_fused("router", {input_info("logits"), input_info("bias"), input_info("eps")}, cfg));
            topo.add(reorder("topk_weights", input_info("router", 0), format::bfyx, data_types::f16));
            topo.add(reorder("topk_indices", input_info("router", 1), format::bfyx, data_types::i32));

            auto net_cfg = get_test_default_config(engine);
            net_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            network net(engine, topo, net_cfg);
            net.set_input_data("logits", logits_mem);
            auto outputs = net.execute();
            get_test_stream().flush();

            auto indices_mem = outputs.at("topk_indices").get_memory();
            cldnn::mem_lock<int32_t, mem_lock_type::read> idx_ptr(indices_mem, get_test_stream());

            for (size_t t = 0; t < num_tokens; ++t) {
                for (size_t k = 0; k < top_k; ++k) {
                    ASSERT_EQ(idx_ptr[t * top_k + k], expected_indices[t][k]) << "SIGMOID_BIAS E=" << num_experts << " t=" << t << " k=" << k;
                }
            }
        }
    }
}

TEST(moe_router_fused_tie_break_gpu, sigmoid_bias_sub_f16_ulp_separation) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad || engine.get_device_info().arch < gpu_arch::xe3p) {
        GTEST_SKIP() << "Requires Xe3p FP32 subgroup top-k router";
    }

    constexpr size_t num_experts = 256;
    constexpr size_t num_tokens = 5;
    constexpr size_t top_k = 8;

    // Expert 29 has logit=0.0, bias=0.5 -> score = 0.5 + 0.5 = 1.000000f.
    // Expert 183 has logit=0.0005, bias=0.5 -> FP32 sigmoid ~ 0.500125f, score ~ 1.000125f > 1.0f,
    // which would round to 1.0h in FP16 and wrongly lose the tie-break to smaller index 29.
    std::vector<ov::float16> logits_data(num_tokens * num_experts, ov::float16(-4.0f));
    std::vector<ov::float16> bias_data(num_experts, ov::float16(0.0f));
    bias_data[29] = ov::float16(0.5f);
    bias_data[183] = ov::float16(0.5f);
    for (size_t k = 0; k < 6; ++k) {
        bias_data[10 + k] = ov::float16(0.75f);
    }

    for (size_t t = 0; t < num_tokens; ++t) {
        for (size_t k = 0; k < 6; ++k) {
            logits_data[t * num_experts + 10 + k] = ov::float16(2.0f - 0.1f * static_cast<float>(k));
        }
        logits_data[t * num_experts + 29] = ov::float16(0.0f);
        logits_data[t * num_experts + 183] = ov::float16(0.0005f);
    }

    MoeRouterTestParams param{num_tokens, num_experts, top_k};
    auto logits_mem = make_router_logits(engine, param, logits_data);
    auto bias_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(num_experts)}, data_types::f16, format::bfyx});
    set_values(bias_mem, bias_data);
    auto eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
    set_values(eps_mem, {ov::float16(1e-6f)});
    get_test_stream().finish();

    topology topo;
    topo.add(input_layout("logits", logits_mem->get_layout()));
    topo.add(data("bias", bias_mem));
    topo.add(data("eps", eps_mem));
    MoERouterFused::Config cfg;
    cfg.num_expert = num_experts;
    cfg.top_k = top_k;
    cfg.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
    topo.add(moe_router_fused("router", {input_info("logits"), input_info("bias"), input_info("eps")}, cfg));
    topo.add(reorder("topk_weights", input_info("router", 0), format::bfyx, data_types::f16));
    topo.add(reorder("topk_indices", input_info("router", 1), format::bfyx, data_types::i32));

    auto net_cfg = get_test_default_config(engine);
    net_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topo, net_cfg);
    net.set_input_data("logits", logits_mem);

    for (int iter = 0; iter < 2; ++iter) {
        auto outputs = net.execute();
        get_test_stream().flush();
        auto indices_mem = outputs.at("topk_indices").get_memory();
        cldnn::mem_lock<int32_t, mem_lock_type::read> idx_ptr(indices_mem, get_test_stream());
        for (size_t t = 0; t < num_tokens; ++t) {
            ASSERT_EQ(idx_ptr[t * top_k + 6], 183) << "iter=" << iter << " t=" << t;
            ASSERT_EQ(idx_ptr[t * top_k + 7], 29) << "iter=" << iter << " t=" << t;
        }
    }

    // Mutate logits in-place so expert 29 now exceeds expert 183.
    for (size_t t = 0; t < num_tokens; ++t) {
        logits_data[t * num_experts + 29] = ov::float16(0.01f);
    }
    set_values(logits_mem, logits_data);
    get_test_stream().finish();
    {
        auto outputs = net.execute();
        get_test_stream().flush();
        auto indices_mem = outputs.at("topk_indices").get_memory();
        cldnn::mem_lock<int32_t, mem_lock_type::read> idx_ptr(indices_mem, get_test_stream());
        for (size_t t = 0; t < num_tokens; ++t) {
            ASSERT_EQ(idx_ptr[t * top_k + 6], 29) << "t=" << t;
            ASSERT_EQ(idx_ptr[t * top_k + 7], 183) << "t=" << t;
        }
    }
}
