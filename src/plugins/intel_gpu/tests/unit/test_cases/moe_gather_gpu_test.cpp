// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <iostream>
#include <numeric>
#include "test_utils.h"
#include "random_generator.hpp"

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/moe_gather.hpp>
#include "ov_ops/moe_compressed.hpp"

using namespace cldnn;
using namespace ov::intel_gpu;
using namespace ::tests;


// moe_gather
template <typename T>
void test_moe_gather(bool is_caching_test, int k) {
    auto& engine = get_test_engine();
    // num_tokens 30
    // hidden_size 64
    // num total experts 32
    // experts_per_token 2
    // num_actual_used_experts 7
    // input0 activation [30, 64]
    // input1 experts_info_offset [7]
    // input2 tokens_per_expert [30*2*64]
    size_t num_tokens = 30;
    size_t num_total_experts = 32;
    size_t hidden_size = k;
    int32_t num_experts_per_token = 2;

    ov::op::internal::MOECompressed::Config moe_config;
    moe_config.top_k = 2;
    moe_config.hidden_size = k;
    moe_config.num_expert = num_total_experts;
    moe_config.has_batch_dim = false;

    auto input_activation_shape = ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension(hidden_size)};
    auto input_activation_layout = layout{input_activation_shape, data_types::f16, format::bfyx};

    auto tokens_per_expert_shape = ov::PartialShape{ov::Dimension::dynamic()};
    auto tokens_per_expert_layout = layout{tokens_per_expert_shape, data_types::i32, format::bfyx};

    topology topology(
        input_layout("input", input_activation_layout),
        input_layout("tokens_per_expert", tokens_per_expert_layout),
        moe_gather("moe_gather", input_info("input"), input_info("tokens_per_expert"), moe_config)
    );
    auto input_data_shape = ov::PartialShape{ov::Dimension(num_tokens), ov::Dimension(hidden_size)};
    auto input_data_layout = layout{input_data_shape, data_types::f16, format::bfyx};

    std::vector<ov::float16> input_data;
    for (size_t i = 0; i < num_tokens; ++i) {
        for (size_t h = 0; h < hidden_size; ++h)
            input_data.push_back(static_cast<ov::float16>(i));
    }
    auto input_mem = engine.allocate_memory(input_data_layout);
    set_values(input_mem, input_data);

    // topk result
    std::vector<std::vector<int32_t>> experts_per_token = {{0, 5},  {5, 7},   {0, 10}, {11, 20}, {7, 10},  {0, 7},   {20, 31}, {11, 31}, {11, 20}, {7, 10},
                                          {0, 5},  {11, 31}, {0, 7},  {0, 20},  {10, 31}, {10, 20}, {7, 31},  {0, 31},  {5, 31},  {7, 31},
                                          {7, 20}, {0, 10},  {0, 5},  {5, 11},  {7, 11},  {5, 31},  {7, 31},  {0, 31},  {0, 10},  {11, 20}};

    std::vector<std::vector<int32_t>> tokens_per_expert_tmp(num_total_experts, std::vector<int32_t>{});

    for (size_t i = 0; i < experts_per_token.size(); ++i) {
        for (size_t j = 0; j < experts_per_token[i].size(); ++j)
            tokens_per_expert_tmp[experts_per_token[i][j]].push_back(static_cast<int32_t>(i));
    }

    std::vector<int32_t> tokens_per_expert_data;

    for (size_t i = 0; i < tokens_per_expert_tmp.size(); ++i) {
        if (tokens_per_expert_tmp[i].empty())
            continue;
        for (size_t j = 0; j < tokens_per_expert_tmp[i].size(); ++j) {
            tokens_per_expert_data.push_back(tokens_per_expert_tmp[i][j]);
        }
    }
    // experts 0, 5, 7, 10, 11, 20, 31 are used
    // experts[0] offset  : 0  {0, 2, 5, 10, 12, 13, 17, 21, 22, 27, 28}
    // experts[5] offset  : 11 {0, 1, 10, 18, 22, 23, 25}
    // experts[7] offset  : 18 {1, 4, 5, 9, 12, 16, 19, 20, 24, 26}
    // experts[10] offset : 28 {2, 4, 9, 14, 15, 21, 28}
    // experts[11] offset : 35 {3, 7, 8, 11, 23, 24, 29}
    // experts[20] offset : 42 {3, 6, 8, 13, 15, 20, 29}
    // experts[31] offset : 49 {6, 7, 11, 14, 16, 17, 18, 19, 25, 26, 27}

    auto tokens_per_expert_data_shape    = ov::PartialShape{ov::Dimension(tokens_per_expert_data.size())};
    auto tokens_per_expert_data_layout   = layout{tokens_per_expert_data_shape, data_types::i32, format::bfyx};
    auto tokens_per_expert_data_mem      = engine.allocate_memory(tokens_per_expert_data_layout);
    set_values(tokens_per_expert_data_mem, tokens_per_expert_data);


    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
          {"moe_gather", {format::bfyx, "", impl_types::ocl}}}));

    network network(engine, topology, config, is_caching_test);
    network.set_input_data("input", input_mem);
    network.set_input_data("tokens_per_expert", tokens_per_expert_data_mem);
    auto outputs = network.execute();
    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    std::vector<ov::float16> ref_output;
    for (size_t i = 0; i < tokens_per_expert_data.size(); ++i) {
        int32_t token_id = tokens_per_expert_data[i];
        for (size_t h = 0; h < hidden_size; ++h) {
            ref_output.push_back(input_data[token_id * hidden_size + h]);
        }
    }
    for (size_t i = 0; i < num_tokens * num_experts_per_token * hidden_size; i++) {
        ASSERT_EQ(ref_output[i], output_ptr[i]);
    }
}

TEST(moe_unit, moe_gather_test_single_batch_aligned) {
    test_moe_gather<float>(false, 64);
}

TEST(moe_unit, moe_gather_test_single_batch_noaligned) {
    test_moe_gather<float>(false, 66);
}

TEST(moe_unit, moe_gather_test_multi_batch_aligned) {
    test_moe_gather<float>(false, 5120);
}

TEST(moe_unit, moe_gather_test_multi_batch_unaligned) {
    test_moe_gather<float>(false, 5124);
}

TEST(moe_unit, moe_gather_test_cached) {
    test_moe_gather<float>(true, 64);
}

// Rank-3 hidden states whose token axis disagrees with has_batch_dim (e.g. PagedAttention [T,1,H] with has_batch_dim=true).
// Runs prefill -> decode -> prefill on one network to also cover output buffer reuse across shape changes.
static void test_moe_gather_rank3(bool has_batch_dim, bool tokens_first) {
    auto& engine = get_test_engine();
    const size_t hidden_size = 64;
    const int32_t top_k = 2;

    ov::op::internal::MOECompressed::Config moe_config;
    moe_config.top_k = top_k;
    moe_config.hidden_size = hidden_size;
    moe_config.num_expert = 8;
    moe_config.has_batch_dim = has_batch_dim;

    auto dyn_layout = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), ov::Dimension(hidden_size)},
                             data_types::f16, format::bfyx};
    topology topology(input_layout("input", dyn_layout),
                      input_layout("tokens_per_expert", layout{ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx}),
                      moe_gather("moe_gather", input_info("input"), input_info("tokens_per_expert"), moe_config));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"moe_gather", {format::bfyx, "", impl_types::ocl}}}));
    network network(engine, topology, config);

    for (size_t num_tokens : std::vector<size_t>{30, 1, 30}) {
        const ov::Shape in_shape = tokens_first ? ov::Shape{num_tokens, 1, hidden_size} : ov::Shape{1, num_tokens, hidden_size};
        std::vector<ov::float16> input_data(num_tokens * hidden_size);
        for (size_t i = 0; i < input_data.size(); ++i)
            input_data[i] = static_cast<ov::float16>(static_cast<float>((i / hidden_size) * 2 + (i % hidden_size) % 2));
        auto input_mem = engine.allocate_memory(layout{in_shape, data_types::f16, format::bfyx});
        set_values(input_mem, input_data);

        std::vector<int32_t> token_indices;
        for (int32_t k = 0; k < top_k; ++k)
            for (size_t t = 0; t < num_tokens; ++t)
                token_indices.push_back(static_cast<int32_t>((t + k) % num_tokens));
        auto indices_mem = engine.allocate_memory(layout{ov::Shape{token_indices.size()}, data_types::i32, format::bfyx});
        set_values(indices_mem, token_indices);

        network.set_input_data("input", input_mem);
        network.set_input_data("tokens_per_expert", indices_mem);
        auto outputs = network.execute();
        auto output = outputs.at("moe_gather").get_memory();

        ASSERT_EQ(output->get_layout().count(), token_indices.size() * hidden_size);
        ASSERT_GE(output->get_mem_tracker() ? output->get_mem_tracker()->size() : output->size(),
                  token_indices.size() * hidden_size * sizeof(ov::float16));
        const bool expected_batch_layout = (num_tokens == 1) ? has_batch_dim : !tokens_first;
        const ov::PartialShape expected_out_shape = expected_batch_layout
            ? ov::PartialShape{ov::Dimension(1), ov::Dimension(static_cast<int64_t>(token_indices.size())), ov::Dimension(static_cast<int64_t>(hidden_size))}
            : ov::PartialShape{ov::Dimension(static_cast<int64_t>(token_indices.size())), ov::Dimension(1), ov::Dimension(static_cast<int64_t>(hidden_size))};
        ASSERT_EQ(output->get_layout().get_partial_shape(), expected_out_shape);
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
        for (size_t r = 0; r < token_indices.size(); ++r) {
            for (size_t h = 0; h < hidden_size; ++h) {
                ASSERT_EQ(output_ptr[r * hidden_size + h], input_data[token_indices[r] * hidden_size + h]) << "tokens=" << num_tokens << " row=" << r;
            }
        }
    }
}

TEST(moe_unit, moe_gather_tokens_first_with_batch_dim_flag) {
    test_moe_gather_rank3(true, true);
}

TEST(moe_unit, moe_gather_batch_first_without_batch_dim_flag) {
    test_moe_gather_rank3(false, false);
}

TEST(moe_unit, moe_gather_batch_first_with_batch_dim_flag) {
    test_moe_gather_rank3(true, false);
}

TEST(moe_unit, moe_gather_test_gpt_oss_hidden_2880_f16) {
    test_moe_gather<ov::float16>(false, 2880);
}

TEST(moe_unit, moe_gather_test_gpt_oss_hidden_2880_cached) {
    test_moe_gather<ov::float16>(true, 2880);
}

TEST(moe_unit, moe_gather_test_unaligned_hidden_2884) {
    test_moe_gather<ov::float16>(false, 2884);
}

TEST(moe_unit, moe_gather_test_gemma4_hidden_2816_and_sentinel) {
    auto& engine = get_test_engine();
    const size_t num_tokens = 35;
    const size_t hidden_size = 2816;
    const int32_t top_k = 2;

    ov::op::internal::MOECompressed::Config moe_config;
    moe_config.top_k = top_k;
    moe_config.hidden_size = hidden_size;
    moe_config.num_expert = 16;
    moe_config.has_batch_dim = false;

    topology topo(
        input_layout("input", layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension(hidden_size)}, data_types::f16, format::bfyx}),
        input_layout("tokens_per_expert", layout{ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx}),
        moe_gather("moe_gather", input_info("input"), input_info("tokens_per_expert"), moe_config));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"moe_gather", {format::bfyx, "", impl_types::ocl}}}));

    network net(engine, topo, config);

    std::vector<ov::float16> input_data(num_tokens * hidden_size);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = static_cast<ov::float16>(static_cast<float>((i % 97) - 48) * 0.125f);
    }
    auto input_mem = engine.allocate_memory(layout{ov::Shape{num_tokens, hidden_size}, data_types::f16, format::bfyx});
    set_values(input_mem, input_data);

    std::vector<int32_t> token_indices(num_tokens * top_k);
    for (size_t r = 0; r + 2 < token_indices.size(); ++r) {
        token_indices[r] = static_cast<int32_t>((r * 7) % num_tokens);
    }
    // Sentinel negative indices at the tail must zero-fill without OOB global reads.
    token_indices[token_indices.size() - 2] = -1;
    token_indices[token_indices.size() - 1] = -1;

    auto indices_mem = engine.allocate_memory(layout{ov::Shape{token_indices.size()}, data_types::i32, format::bfyx});
    set_values(indices_mem, token_indices);

    net.set_input_data("input", input_mem);
    net.set_input_data("tokens_per_expert", indices_mem);
    auto outputs = net.execute();
    auto output = outputs.at("moe_gather").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(output, get_test_stream());

    for (size_t r = 0; r < token_indices.size(); ++r) {
        const int32_t src_tok = token_indices[r];
        for (size_t h = 0; h < hidden_size; ++h) {
            const ov::float16 expected = (src_tok < 0) ? ov::float16(0.0f) : input_data[static_cast<size_t>(src_tok) * hidden_size + h];
            ASSERT_EQ(out_ptr[r * hidden_size + h], expected) << "row=" << r << " col=" << h;
        }
    }
}
