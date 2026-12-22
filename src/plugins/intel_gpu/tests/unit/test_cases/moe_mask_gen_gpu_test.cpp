// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "primitive_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/moe_mask_gen.hpp>
#include <intel_gpu/primitives/reorder.hpp>

using namespace cldnn;
using namespace ov::intel_gpu;
using namespace ::tests;

TEST(moe_unit, moe_mask_gen_test) {
    auto& engine = get_test_engine();
    // num total experts 32
    // num active experts 2
    // input activation [30, 64]
    // topk [30, 2]
    // output expert_info_offsets [32]
    // output tokens_indices_per_expert [30*2]

    std::vector<int32_t> topk_idx = {
        4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4 ,8,
        4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4 ,8,
        4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4 ,8,
    };

    int64_t num_tokens = 30;
    int64_t num_total_experts = 32;
    int64_t num_active_experts_per_token = 2;
    int32_t num_actually_used_experts = 2;
    // input shape
    auto topk_shape = ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension(num_active_experts_per_token)};
    auto topk_layout = layout{topk_shape, data_types::i32, format::bfyx};

    std::vector<int32_t> num_actually_used_experts_ref = {num_actually_used_experts};
    topology topology(
        input_layout("input_topk", topk_layout),
        moe_mask_gen("moe_mask_gen", input_info("input_topk"), 32, 2, true),
        moe_mask_gen_reshape("moe_mask_gen_reshape",
                             input_info("moe_mask_gen", 0),
                             input_info("moe_mask_gen", 1),
                             input_info("moe_mask_gen", 2),
                             input_info("moe_mask_gen", 3),
                             input_info("moe_mask_gen", 4)),
        reorder("num_actual_used_experts",
                input_info("moe_mask_gen", moe_mask_gen::MoEMaskGenOutputIdx::NUM_ACTUALLY_USED_EXPERTS),
                format::bfyx,
                data_types::f32),
        reorder("tokens_per_experts", input_info("moe_mask_gen_reshape", moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::TOKENS_PER_EXPERT), format::bfyx, data_types::f32),
        reorder("experts_info_start_idx", input_info("moe_mask_gen_reshape", moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_INFO_START_IDX), format::bfyx, data_types::f32),
        reorder("experts_ids", input_info("moe_mask_gen_reshape", moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::EXPERTS_ID), format::bfyx, data_types::f32),
        reorder("tokens_lens_per_expert",
                input_info("moe_mask_gen_reshape", moe_mask_gen_reshape::MoEMaskGenReshapeOutputIdx::TOKENS_LENS_PER_EXPERT),
                format::bfyx,
                data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);

    auto topk_data_shape = ov::PartialShape{ov::Dimension(num_tokens), ov::Dimension(num_active_experts_per_token)};
    auto topk_data_layout = layout{topk_data_shape, data_types::i32, format::bfyx};
    auto topk_idx_mem = engine.allocate_memory(topk_data_layout);
    set_values(topk_idx_mem, topk_idx);
    network->set_input_data("input_topk", topk_idx_mem);

    auto outputs = network->execute();
    const auto& output_num_actual_experts = outputs.at("num_actual_used_experts").get_memory();

    cldnn::mem_lock<float, mem_lock_type::read> output_num_actual_experts_ptr(output_num_actual_experts, get_test_stream());
    ASSERT_EQ(static_cast<int32_t>(output_num_actual_experts_ptr[0]), num_actually_used_experts);

    const auto& output_tokens_per_experts = outputs.at("tokens_per_experts").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_tokens_per_experts_ptr(output_tokens_per_experts, get_test_stream());
    std::vector<float> tokens_per_expert_ref = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
                                                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29};
    for (size_t i = 0; i < static_cast<size_t>(num_tokens * num_active_experts_per_token); i++) {
        ASSERT_EQ(output_tokens_per_experts_ptr[i], tokens_per_expert_ref[i]);
    }
    std::vector<float> expert_ids_ref = {4, 8};
    const auto& output_expert_ids = outputs.at("experts_ids").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_expert_ids_ptr(output_expert_ids, get_test_stream());
    for (size_t i = 0; i < static_cast<size_t>(num_actually_used_experts); i++) {
        ASSERT_EQ(static_cast<int32_t>(output_expert_ids_ptr[i]), expert_ids_ref[i]);
    }
    std::vector<float> experts_info_start_idx_ref = {0, 0, 0, 0, 30, 30, 30, 30, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60};
    const auto& output_experts_info_start_idx = outputs.at("experts_info_start_idx").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_experts_info_start_idx_ptr(output_experts_info_start_idx, get_test_stream());
    for (size_t i = 0; i < static_cast<size_t>(num_total_experts); i++) {
        ASSERT_EQ(static_cast<int32_t>(output_experts_info_start_idx_ptr[i]), experts_info_start_idx_ref[i]);
    }
    std::vector<float> tokens_lens_per_expert_ref = {30, 30};
    const auto& output_tokens_lens_per_expert = outputs.at("tokens_lens_per_expert").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_tokens_lens_per_expert_ptr(output_tokens_lens_per_expert, get_test_stream());
    for (size_t i = 0; i < static_cast<size_t>(num_actually_used_experts); i++) {
        ASSERT_EQ(static_cast<int32_t>(output_tokens_lens_per_expert_ptr[i]), tokens_lens_per_expert_ref[i]);
    }
}

namespace {

enum class RoutingPattern {
    PSEUDO_RANDOM,
    SPARSE_UNUSED,
    HEAVY_SKEW,
    ALL_UNUSED_SENTINEL,
};

struct MoeMaskGenRefResult {
    std::vector<int32_t> tokens_per_expert;
    std::vector<int32_t> experts_info_start_idx;
    std::vector<int32_t> experts_id;
    std::vector<int32_t> tokens_lens_per_expert;
    int32_t num_actual_used_experts = 0;
};

std::vector<int32_t> make_topk_indices(size_t num_tokens,
                                       int32_t num_total_experts,
                                       int32_t topk,
                                       RoutingPattern pattern,
                                       uint32_t seed = 0x9E3779B9u) {
    std::vector<int32_t> topk_idx(num_tokens * static_cast<size_t>(topk), -1);
    if (pattern == RoutingPattern::ALL_UNUSED_SENTINEL) {
        return topk_idx;
    }

    uint32_t state = seed ^ static_cast<uint32_t>(num_tokens * 131u + num_total_experts * 17u + topk);
    auto next_u32 = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };

    for (size_t t = 0; t < num_tokens; ++t) {
        int32_t* row = &topk_idx[t * static_cast<size_t>(topk)];
        if (pattern == RoutingPattern::SPARSE_UNUSED) {
            // Activate at most 2 non-adjacent experts so most experts have 0 tokens.
            const int32_t e0 = (num_total_experts > 3) ? 2 : 0;
            const int32_t e1 = (num_total_experts > 1) ? (num_total_experts - 1) : 0;
            for (int32_t k = 0; k < topk; ++k) {
                row[k] = (k % 2 == 0) ? e0 : e1;
            }
        } else if (pattern == RoutingPattern::HEAVY_SKEW) {
            // Every token routes slot 0 to expert 0 (heavy histogram/scatter contention).
            row[0] = 0;
            for (int32_t k = 1; k < topk; ++k) {
                row[k] = static_cast<int32_t>((t + static_cast<size_t>(k)) % static_cast<size_t>(num_total_experts));
            }
        } else {
            // Distinct top-k experts per token in deterministic pseudo-random order.
            int32_t chosen = 0;
            while (chosen < topk) {
                const int32_t cand = static_cast<int32_t>(next_u32() % static_cast<uint32_t>(num_total_experts));
                bool duplicate = false;
                for (int32_t j = 0; j < chosen; ++j) {
                    if (row[j] == cand) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) {
                    row[chosen++] = cand;
                }
            }
        }
    }
    return topk_idx;
}

MoeMaskGenRefResult compute_moe_mask_gen_cpu_ref(const std::vector<int32_t>& topk_idx,
                                                 size_t num_tokens,
                                                 int32_t num_total_experts,
                                                 int32_t topk,
                                                 bool onednn_grouped_gemm_used) {
    MoeMaskGenRefResult ref;
    ref.tokens_per_expert.assign(num_tokens * static_cast<size_t>(topk), 0);
    ref.experts_info_start_idx.assign(static_cast<size_t>(num_total_experts), 0);

    std::vector<std::vector<int32_t>> per_expert(static_cast<size_t>(num_total_experts));
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int32_t k = 0; k < topk; ++k) {
            const int32_t e = topk_idx[t * static_cast<size_t>(topk) + static_cast<size_t>(k)];
            if (e >= 0 && e < num_total_experts) {
                per_expert[static_cast<size_t>(e)].push_back(static_cast<int32_t>(t));
            }
        }
    }

    int32_t tok_iter = 0;
    int32_t exp_iter = 0;
    for (int32_t e = 0; e < num_total_experts; ++e) {
        const auto& list = per_expert[static_cast<size_t>(e)];
        const auto count = static_cast<int32_t>(list.size());
        if (onednn_grouped_gemm_used) {
            ref.experts_info_start_idx[static_cast<size_t>(e)] = tok_iter + count;
        }
        if (count > 0) {
            if (!onednn_grouped_gemm_used) {
                ref.experts_info_start_idx[static_cast<size_t>(exp_iter)] = tok_iter;
            }
            ref.experts_id.push_back(e);
            ref.tokens_lens_per_expert.push_back(count);
            for (int32_t tok : list) {
                ref.tokens_per_expert[static_cast<size_t>(tok_iter++)] = tok;
            }
            exp_iter++;
        }
    }
    ref.num_actual_used_experts = exp_iter;
    return ref;
}

cldnn::network::ptr build_moe_mask_gen_network(engine& engine,
                                               bool is_dynamic,
                                               size_t static_num_tokens,
                                               int32_t num_total_experts,
                                               int32_t topk,
                                               bool onednn_grouped_gemm_used,
                                               bool is_caching_test = false) {
    const auto in_shape = is_dynamic
                              ? ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension(topk)}
                              : ov::PartialShape{ov::Dimension(static_cast<int64_t>(static_num_tokens)), ov::Dimension(topk)};
    const layout in_layout{in_shape, data_types::i32, format::bfyx};

    topology topo(
        input_layout("input_topk", in_layout),
        moe_mask_gen("moe_mask_gen", input_info("input_topk"), num_total_experts, topk, onednn_grouped_gemm_used),
        reorder("tokens_per_expert",
                input_info("moe_mask_gen", moe_mask_gen::MoEMaskGenOutputIdx::TOKENS_PER_EXPERT),
                format::bfyx,
                data_types::i32),
        reorder("experts_info_start_idx",
                input_info("moe_mask_gen", moe_mask_gen::MoEMaskGenOutputIdx::EXPERTS_INFO_START_IDX),
                format::bfyx,
                data_types::i32),
        reorder("experts_id",
                input_info("moe_mask_gen", moe_mask_gen::MoEMaskGenOutputIdx::EXPERTS_ID),
                format::bfyx,
                data_types::i32),
        reorder("tokens_lens_per_expert",
                input_info("moe_mask_gen", moe_mask_gen::MoEMaskGenOutputIdx::TOKENS_LENS_PER_EXPERT),
                format::bfyx,
                data_types::i32),
        reorder("num_actual_used_experts",
                input_info("moe_mask_gen", moe_mask_gen::MoEMaskGenOutputIdx::NUM_ACTUALLY_USED_EXPERTS),
                format::bfyx,
                data_types::i32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);
}

void run_and_verify_moe_mask_gen(cldnn::network::ptr& network,
                                 engine& engine,
                                 size_t num_tokens,
                                 int32_t num_total_experts,
                                 int32_t topk,
                                 bool onednn_grouped_gemm_used,
                                 RoutingPattern pattern = RoutingPattern::PSEUDO_RANDOM) {
    const auto topk_idx = make_topk_indices(num_tokens, num_total_experts, topk, pattern);
    const auto ref = compute_moe_mask_gen_cpu_ref(topk_idx, num_tokens, num_total_experts, topk, onednn_grouped_gemm_used);

    const layout data_layout{ov::PartialShape{ov::Dimension(static_cast<int64_t>(num_tokens)), ov::Dimension(topk)},
                             data_types::i32,
                             format::bfyx};
    auto topk_mem = engine.allocate_memory(data_layout);
    set_values(topk_mem, topk_idx);
    network->set_input_data("input_topk", topk_mem);

    auto outputs = network->execute();

    const auto* impl = network->get_primitive("moe_mask_gen")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_FALSE(impl->is_cpu());

    auto& stream = get_test_stream();
    cldnn::mem_lock<int32_t, mem_lock_type::read> used_ptr(outputs.at("num_actual_used_experts").get_memory(), stream);
    ASSERT_EQ(used_ptr[0], ref.num_actual_used_experts)
        << "num_tokens=" << num_tokens << " E=" << num_total_experts << " K=" << topk << " onednn=" << onednn_grouped_gemm_used;

    const size_t active_experts = static_cast<size_t>(ref.num_actual_used_experts);
    cldnn::mem_lock<int32_t, mem_lock_type::read> exp_id_ptr(outputs.at("experts_id").get_memory(), stream);
    cldnn::mem_lock<int32_t, mem_lock_type::read> exp_len_ptr(outputs.at("tokens_lens_per_expert").get_memory(), stream);
    int32_t total_routed_tokens = 0;
    for (size_t i = 0; i < active_experts; ++i) {
        ASSERT_EQ(exp_id_ptr[i], ref.experts_id[i]) << "experts_id mismatch at i=" << i;
        ASSERT_EQ(exp_len_ptr[i], ref.tokens_lens_per_expert[i]) << "tokens_lens_per_expert mismatch at i=" << i;
        total_routed_tokens += ref.tokens_lens_per_expert[i];
    }

    cldnn::mem_lock<int32_t, mem_lock_type::read> start_idx_ptr(outputs.at("experts_info_start_idx").get_memory(), stream);
    const size_t offsets_to_check = onednn_grouped_gemm_used ? static_cast<size_t>(num_total_experts) : active_experts;
    for (size_t i = 0; i < offsets_to_check; ++i) {
        ASSERT_EQ(start_idx_ptr[i], ref.experts_info_start_idx[i]) << "experts_info_start_idx mismatch at i=" << i;
    }

    cldnn::mem_lock<int32_t, mem_lock_type::read> tok_ptr(outputs.at("tokens_per_expert").get_memory(), stream);
    for (size_t i = 0; i < static_cast<size_t>(total_routed_tokens); ++i) {
        ASSERT_EQ(tok_ptr[i], ref.tokens_per_expert[i]) << "tokens_per_expert mismatch at i=" << i << " (num_tokens=" << num_tokens << ")";
    }
}

struct MoeMaskGenDynamicSweepParams {
    int32_t num_total_experts;
    int32_t topk;
    bool onednn_grouped_gemm_used;
};

class MoeMaskGenDynamicSweepTest : public ::testing::TestWithParam<MoeMaskGenDynamicSweepParams> {};

TEST_P(MoeMaskGenDynamicSweepTest, moe_mask_gen_dynamic_sweep) {
    auto& engine = get_test_engine();
    const auto& p = GetParam();
    auto network = build_moe_mask_gen_network(engine, true, 0, p.num_total_experts, p.topk, p.onednn_grouped_gemm_used);

    // Sweep decode, single/multi-WG threshold boundaries, non-multiples of WGs/LWS, 4k/16k prefill, and transition back to 1-token decode.
    const std::vector<size_t> token_counts = {1, 7, 32, 64, 256, 257, 4096, 16384, 1};
    for (const size_t num_tokens : token_counts) {
        SCOPED_TRACE("num_tokens=" + std::to_string(num_tokens));
        run_and_verify_moe_mask_gen(network, engine, num_tokens, p.num_total_experts, p.topk, p.onednn_grouped_gemm_used);
    }
}

INSTANTIATE_TEST_SUITE_P(
    moe_unit,
    MoeMaskGenDynamicSweepTest,
    ::testing::Values(
        MoeMaskGenDynamicSweepParams{8, 2, false},
        MoeMaskGenDynamicSweepParams{8, 2, true},
        MoeMaskGenDynamicSweepParams{8, 4, false},
        MoeMaskGenDynamicSweepParams{8, 4, true},
        MoeMaskGenDynamicSweepParams{8, 8, false},
        MoeMaskGenDynamicSweepParams{8, 8, true},
        MoeMaskGenDynamicSweepParams{32, 2, false},
        MoeMaskGenDynamicSweepParams{32, 2, true},
        MoeMaskGenDynamicSweepParams{32, 4, false},
        MoeMaskGenDynamicSweepParams{32, 4, true},
        MoeMaskGenDynamicSweepParams{32, 8, false},
        MoeMaskGenDynamicSweepParams{32, 8, true},
        MoeMaskGenDynamicSweepParams{128, 2, false},
        MoeMaskGenDynamicSweepParams{128, 2, true},
        MoeMaskGenDynamicSweepParams{128, 4, false},
        MoeMaskGenDynamicSweepParams{128, 4, true},
        MoeMaskGenDynamicSweepParams{128, 8, false},
        MoeMaskGenDynamicSweepParams{128, 8, true}));

struct MoeMaskGenStaticParams {
    size_t num_tokens;
    int32_t num_total_experts;
    int32_t topk;
    bool onednn_grouped_gemm_used;
};

class MoeMaskGenStaticTest : public ::testing::TestWithParam<MoeMaskGenStaticParams> {};

TEST_P(MoeMaskGenStaticTest, moe_mask_gen_static) {
    auto& engine = get_test_engine();
    const auto& p = GetParam();
    auto network = build_moe_mask_gen_network(engine, false, p.num_tokens, p.num_total_experts, p.topk, p.onednn_grouped_gemm_used);
    run_and_verify_moe_mask_gen(network, engine, p.num_tokens, p.num_total_experts, p.topk, p.onednn_grouped_gemm_used);
}

INSTANTIATE_TEST_SUITE_P(
    moe_unit,
    MoeMaskGenStaticTest,
    ::testing::Values(
        MoeMaskGenStaticParams{1, 32, 4, true},
        MoeMaskGenStaticParams{1, 32, 4, false},
        MoeMaskGenStaticParams{7, 8, 2, true},
        MoeMaskGenStaticParams{32, 32, 4, true},
        MoeMaskGenStaticParams{32, 128, 8, false},
        MoeMaskGenStaticParams{64, 8, 2, false},
        MoeMaskGenStaticParams{64, 32, 4, true},
        MoeMaskGenStaticParams{256, 32, 4, false},
        MoeMaskGenStaticParams{257, 32, 4, true},
        MoeMaskGenStaticParams{257, 128, 8, false},
        MoeMaskGenStaticParams{4096, 32, 4, true},
        MoeMaskGenStaticParams{4096, 128, 8, true},
        MoeMaskGenStaticParams{16384, 32, 4, true},
        MoeMaskGenStaticParams{16384, 32, 4, false},
        MoeMaskGenStaticParams{16384, 128, 2, true}));

TEST(moe_unit, moe_mask_gen_edge_cases_and_caching) {
    auto& engine = get_test_engine();

    // Unused-expert sparse routing, heavy single-expert contention, and zero-routed sentinel cases across both paths.
    auto dyn_net = build_moe_mask_gen_network(engine, true, 0, 128, 4, true, false);
    for (const size_t num_tokens : {size_t{1}, size_t{32}, size_t{64}, size_t{257}, size_t{4096}}) {
        run_and_verify_moe_mask_gen(dyn_net, engine, num_tokens, 128, 4, true, RoutingPattern::SPARSE_UNUSED);
        run_and_verify_moe_mask_gen(dyn_net, engine, num_tokens, 128, 4, true, RoutingPattern::HEAVY_SKEW);
        run_and_verify_moe_mask_gen(dyn_net, engine, num_tokens, 128, 4, true, RoutingPattern::ALL_UNUSED_SENTINEL);
    }

    auto dyn_compact_net = build_moe_mask_gen_network(engine, true, 0, 32, 4, false, false);
    for (const size_t num_tokens : {size_t{7}, size_t{257}}) {
        run_and_verify_moe_mask_gen(dyn_compact_net, engine, num_tokens, 32, 4, false, RoutingPattern::SPARSE_UNUSED);
        run_and_verify_moe_mask_gen(dyn_compact_net, engine, num_tokens, 32, 4, false, RoutingPattern::ALL_UNUSED_SENTINEL);
    }

    // Model cache export/import round-trip for both static multi-WG and dynamic multi-stage paths.
    auto cached_static = build_moe_mask_gen_network(engine, false, 257, 32, 4, true, true);
    run_and_verify_moe_mask_gen(cached_static, engine, 257, 32, 4, true);

    auto cached_dynamic = build_moe_mask_gen_network(engine, true, 0, 32, 4, true, true);
    run_and_verify_moe_mask_gen(cached_dynamic, engine, 1, 32, 4, true);
    run_and_verify_moe_mask_gen(cached_dynamic, engine, 4096, 32, 4, true);
    run_and_verify_moe_mask_gen(cached_dynamic, engine, 7, 32, 4, true);
}

}  // namespace