// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "impls/ocl_v2/paged_gated_delta_net.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/paged_gated_delta_net.hpp>
#include <numeric>
#include <vector>

#include "paged_gated_delta_net_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

struct paged_gated_delta_net_test_params {
    std::vector<int32_t> subsequence_tokens;  // Explicit token count for each subsequence
    std::vector<int32_t> past_lens;           // Explicit past length for each subsequence
    std::vector<int32_t> cache_intervals;     // Explicit cache interval for each subsequence
    int32_t qk_heads;                         // Number of query/key heads
    int32_t v_heads;                          // Number of value heads
    int32_t head_size;                        // Per-head hidden size (K and V dims in this test)
    ov::element::Type precision;              // Data precision for query/key/value/state tensors
    bool is_caching_test = false;
    bool fused_gate = false;  // raw a / b at the gate / beta inputs, see paged_gated_delta_net::fused_gate
    // gate and beta are views of wider buffers, as crops of the horizontally fused projection are: padded on the heads axis, with
    // another pad and so another token pitch and first element for each
    bool padded_gate_beta = false;
};

struct paged_gated_delta_net_gpu_test : public ::testing::TestWithParam<paged_gated_delta_net_test_params> {
    tests::random_generator rg;

    template <typename T>
    static void normalize_and_scale(const T* src, size_t n, float scale, std::vector<float>& dst) {
        dst.resize(n);
        float sum = 0.0f;
        for (size_t i = 0; i < n; i++) {
            float v = static_cast<float>(src[i]);
            dst[i] = v;
            sum += v * v;
        }
        float inv = 1.0f / std::sqrt(sum + 1e-6f);
        for (size_t i = 0; i < n; i++) {
            dst[i] *= inv * scale;
        }
    }

    template <typename T>
    static void run_reference(const std::vector<T>& query,
                              const std::vector<T>& key,
                              const std::vector<T>& value,
                              const std::vector<T>& gate,
                              const std::vector<T>& beta,
                              std::vector<T>& recurrent_state_table,
                              const std::vector<int32_t>& subsequence_begins,
                              const std::vector<int32_t>& block_indices,
                              const std::vector<int32_t>& block_indices_begins,
                              const std::vector<int32_t>& past_lens,
                              const std::vector<int32_t>& cache_interval,
                              int32_t qk_heads,
                              int32_t v_heads,
                              int32_t qk_head_size,
                              int32_t v_head_size,
                              std::vector<T>& output) {
        const int32_t tokens = static_cast<int32_t>(query.size()) / (qk_heads * qk_head_size);

        OPENVINO_ASSERT(static_cast<int32_t>(key.size()) == tokens * qk_heads * qk_head_size, "Key tensor size does not match inferred qk head size");
        OPENVINO_ASSERT(static_cast<int32_t>(value.size()) == tokens * v_heads * v_head_size, "Value tensor size does not match provided v head size");
        OPENVINO_ASSERT(static_cast<int32_t>(gate.size()) == tokens * v_heads, "Gate tensor size does not match inferred token/head dimensions");
        OPENVINO_ASSERT(static_cast<int32_t>(beta.size()) == tokens * v_heads, "Beta tensor size does not match inferred token/head dimensions");

        output.resize(static_cast<size_t>(tokens) * v_heads * v_head_size);

        const auto state_off = [=](int32_t block, int32_t h, int32_t k_idx, int32_t v_idx) {
            return ((block * v_heads + h) * v_head_size + v_idx) * qk_head_size + k_idx;
        };

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qk_head_size));
        const int32_t num_sequences = static_cast<int32_t>(subsequence_begins.size()) - 1;
        const int32_t group_size = v_heads / qk_heads;

        OPENVINO_ASSERT(static_cast<int32_t>(recurrent_state_table.size()) % (v_heads * qk_head_size * v_head_size) == 0,
                        "State table size is inconsistent with inferred qk/v head sizes");

        for (int32_t seq = 0; seq < num_sequences; seq++) {
            const int32_t token_begin = subsequence_begins[seq];
            const int32_t token_end = subsequence_begins[seq + 1];
            const int32_t block_begin = block_indices_begins[seq];
            const int32_t block_end = block_indices_begins[seq + 1];
            const int32_t seq_blocks = std::max(block_end - block_begin, 0);
            const int32_t past_len = past_lens[seq];
            const int32_t interval = cache_interval[seq];
            const int32_t prev_nums = (interval > 0) ? (past_len % interval) : 0;

            for (int32_t h = 0; h < v_heads; h++) {
                const int32_t hk = h / group_size;
                std::vector<float> state(static_cast<size_t>(qk_head_size) * v_head_size, 0.0f);

                const int32_t block_id = block_indices[block_begin];

                for (int32_t k_idx = 0; k_idx < qk_head_size; k_idx++) {
                    for (int32_t v_idx = 0; v_idx < v_head_size; v_idx++) {
                        state[k_idx * v_head_size + v_idx] = static_cast<float>(recurrent_state_table[state_off(block_id, h, k_idx, v_idx)]);
                    }
                }

                for (int32_t token = token_begin; token < token_end; token++) {
                    const auto q_ptr = query.data() + (token * qk_heads + hk) * qk_head_size;
                    const auto k_ptr = key.data() + (token * qk_heads + hk) * qk_head_size;

                    std::vector<float> q_norm;
                    std::vector<float> k_norm;
                    normalize_and_scale(q_ptr, qk_head_size, attn_scale, q_norm);
                    normalize_and_scale(k_ptr, qk_head_size, 1.0f, k_norm);

                    const float b_g = std::exp(static_cast<float>(gate[token * v_heads + h]));
                    const float b_beta = static_cast<float>(beta[token * v_heads + h]);

                    for (int32_t v_idx = 0; v_idx < v_head_size; v_idx++) {
                        const float b_v = static_cast<float>(value[(token * v_heads + h) * v_head_size + v_idx]);

                        float h_k = 0.0f;
                        for (int32_t k_idx = 0; k_idx < qk_head_size; k_idx++) {
                            auto& s = state[k_idx * v_head_size + v_idx];
                            s *= b_g;
                            h_k += s * k_norm[k_idx];
                        }

                        const float update = (b_v - h_k) * b_beta;
                        float out_v = 0.0f;
                        for (int32_t k_idx = 0; k_idx < qk_head_size; k_idx++) {
                            auto& s = state[k_idx * v_head_size + v_idx];
                            s += k_norm[k_idx] * update;
                            out_v += s * q_norm[k_idx];
                        }

                        output[(token * v_heads + h) * v_head_size + v_idx] = static_cast<T>(out_v);
                    }

                    const int32_t processed_tokens = (token - token_begin) + 1;
                    const int32_t cached_tokens = prev_nums + processed_tokens;
                    const bool reached_interval_boundary = (interval > 0) && ((cached_tokens % interval) == 0);
                    const bool reached_sequence_end = (token == token_end - 1);
                    if (reached_interval_boundary || reached_sequence_end) {
                        const int32_t slot = interval > 0 ? (1 + (cached_tokens - 1) / interval) : 1;
                        if (slot < seq_blocks) {
                            const int32_t block_id = block_indices[block_begin + slot];
                            for (int32_t k_idx = 0; k_idx < qk_head_size; k_idx++) {
                                for (int32_t v_idx = 0; v_idx < v_head_size; v_idx++) {
                                    recurrent_state_table[state_off(block_id, h, k_idx, v_idx)] = static_cast<T>(state[k_idx * v_head_size + v_idx]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    template <typename T>
    void execute_t(const paged_gated_delta_net_test_params& p) {
        auto& engine = get_test_engine();

        const auto& subseq_tokens = p.subsequence_tokens;
        const auto& param_past_lens = p.past_lens;
        const auto& param_cache_intervals = p.cache_intervals;
        const int32_t num_sequences = static_cast<int32_t>(subseq_tokens.size());
        const int32_t tokens = static_cast<int32_t>(std::accumulate(subseq_tokens.begin(), subseq_tokens.end(), size_t{0}));
        const int32_t qk_heads = p.qk_heads;
        const int32_t v_heads = p.v_heads;
        const int32_t head_size = p.head_size;

        OPENVINO_ASSERT(num_sequences > 0, "Test needs at least one sequence");
        OPENVINO_ASSERT(tokens >= num_sequences, "tokens should be >= num_sequences");
        OPENVINO_ASSERT(static_cast<int32_t>(param_past_lens.size()) == num_sequences, "past_lens size must match number of subsequences");
        OPENVINO_ASSERT(static_cast<int32_t>(param_cache_intervals.size()) == num_sequences, "cache_intervals size must match number of subsequences");

        std::vector<int32_t> subsequence_begins;
        std::vector<int32_t> past_lens;
        std::vector<int32_t> cache_interval;
        std::vector<int32_t> block_indices;
        std::vector<int32_t> block_indices_begins;

        subsequence_begins.reserve(static_cast<size_t>(num_sequences + 1));
        block_indices_begins.reserve(static_cast<size_t>(num_sequences + 1));
        past_lens.reserve(static_cast<size_t>(num_sequences));
        cache_interval.reserve(static_cast<size_t>(num_sequences));

        subsequence_begins.push_back(0);
        block_indices_begins.push_back(0);

        int32_t acc_tokens = 0;
        int32_t total_blocks = 0;
        for (int32_t seq = 0; seq < num_sequences; seq++) {
            const int32_t seq_tokens = static_cast<int32_t>(subseq_tokens[seq]);
            OPENVINO_ASSERT(seq_tokens > 0, "Each subsequence must contain at least one token");
            acc_tokens += seq_tokens;
            subsequence_begins.push_back(acc_tokens);

            const int32_t seq_past_len = param_past_lens[seq];
            const int32_t seq_interval = param_cache_intervals[seq];
            OPENVINO_ASSERT(seq_past_len >= 0, "past_len must be non-negative");
            OPENVINO_ASSERT(seq_interval >= 0, "cache_interval must be >= 0");
            past_lens.push_back(seq_past_len);
            cache_interval.push_back(seq_interval);

            const int32_t required_slots = [&]() {
                if (seq_interval == 0) {
                    return 2;
                }

                const int32_t prev_nums = seq_past_len % seq_interval;
                const int32_t write_blocks = (prev_nums + seq_tokens + seq_interval - 1) / seq_interval;
                return 1 + write_blocks;
            }();
            for (int32_t i = 0; i < required_slots; i++) {
                block_indices.push_back(total_blocks + i);
            }
            total_blocks += required_slots;
            block_indices_begins.push_back(total_blocks);
        }

        layout q_layout({tokens, qk_heads, head_size}, p.precision, format::bfyx);
        layout k_layout({tokens, qk_heads, head_size}, p.precision, format::bfyx);
        layout v_layout({tokens, v_heads, head_size}, p.precision, format::bfyx);
        layout state_layout({static_cast<int32_t>(block_indices.size()), v_heads, head_size, head_size}, p.precision, format::bfyx);
        constexpr int32_t gate_pad_lower = 3, gate_pad_upper = 2, beta_pad_lower = 5, beta_pad_upper = 7;
        const auto heads_padding = [&](int32_t lower, int32_t upper) {
            return p.padded_gate_beta ? padding({0, lower, 0, 0}, {0, upper, 0, 0}) : padding();
        };
        layout gate_layout({tokens, v_heads}, p.precision, format::bfyx, heads_padding(gate_pad_lower, gate_pad_upper));
        layout beta_layout({tokens, v_heads}, p.precision, format::bfyx, heads_padding(beta_pad_lower, beta_pad_upper));
        layout seq_begins_layout({static_cast<int32_t>(subsequence_begins.size())}, data_types::i32, format::bfyx);
        layout block_indices_layout({static_cast<int32_t>(block_indices.size())}, data_types::i32, format::bfyx);
        layout block_indices_begins_layout({static_cast<int32_t>(block_indices_begins.size())}, data_types::i32, format::bfyx);
        layout past_lens_layout({static_cast<int32_t>(past_lens.size())}, data_types::i32, format::bfyx);
        layout cache_interval_layout({static_cast<int32_t>(cache_interval.size())}, data_types::i32, format::bfyx);

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(k_layout);
        auto v_mem = engine.allocate_memory(v_layout);
        auto state_mem = engine.allocate_memory(state_layout);
        auto gate_mem = engine.allocate_memory(gate_layout);
        auto beta_mem = engine.allocate_memory(beta_layout);
        auto seq_begins_mem = engine.allocate_memory(seq_begins_layout);
        auto block_indices_mem = engine.allocate_memory(block_indices_layout);
        auto block_indices_begins_mem = engine.allocate_memory(block_indices_begins_layout);
        auto past_lens_mem = engine.allocate_memory(past_lens_layout);
        auto cache_interval_mem = engine.allocate_memory(cache_interval_layout);

        auto query = rg.generate_random_1d<T>(q_mem->count(), -1, 1, 1024);
        auto key = rg.generate_random_1d<T>(k_mem->count(), -1, 1, 256);
        auto value = rg.generate_random_1d<T>(v_mem->count(), -1, 1, 256);
        // The log decay: exp(gate) is at most 1, as with the fused gate (gate_scale <= 0, softplus >= 0), so the state stays bounded
        auto gate = rg.generate_random_1d<T>(gate_mem->count(), -1, 0, 256);
        auto beta = rg.generate_random_1d<T>(beta_mem->count(), 0, 1, 256);
        // fused_gate: the inputs hold a and b, the reference takes gate = scale * softplus(a + bias) and beta = sigmoid(b)
        auto gate_bias = rg.generate_random_1d<T>(v_heads, -1, 1, 256);
        auto gate_scale = rg.generate_random_1d<T>(v_heads, -1, 0, 256);
        auto ref_gate = gate;
        auto ref_beta = beta;
        if (p.fused_gate) {
            beta = rg.generate_random_1d<T>(beta_mem->count(), -3, 3, 256);
            for (size_t i = 0; i < gate.size(); i++) {
                const size_t h = i % static_cast<size_t>(v_heads);
                const float x = static_cast<float>(gate[i]) + static_cast<float>(gate_bias[h]);
                ref_gate[i] = static_cast<T>(static_cast<float>(gate_scale[h]) * std::log1p(std::exp(x)));
                ref_beta[i] = static_cast<T>(1.0F / (1.0F + std::exp(-static_cast<float>(beta[i]))));
            }
        }
        auto state = rg.generate_random_1d<T>(state_mem->count(), -1, 1, 256);

        set_values(q_mem, query);
        set_values(k_mem, key);
        set_values(v_mem, value);
        // The padding holds a value a wrong stride or first element would read, instead of zeros
        const auto set_gate_values = [&](const cldnn::memory::ptr& mem, const std::vector<T>& dense, int32_t lower, int32_t upper) {
            if (!p.padded_gate_beta) {
                set_values(mem, dense);
                return;
            }
            const size_t pitch = static_cast<size_t>(v_heads + lower + upper);
            cldnn::mem_lock<T, mem_lock_type::write> lock(mem, get_test_stream());
            ASSERT_GE(lock.size(), static_cast<size_t>(tokens) * pitch);
            std::fill(lock.begin(), lock.end(), static_cast<T>(50));
            for (size_t t = 0; t < static_cast<size_t>(tokens); t++) {
                for (size_t h = 0; h < static_cast<size_t>(v_heads); h++) {
                    lock[t * pitch + static_cast<size_t>(lower) + h] = dense[t * static_cast<size_t>(v_heads) + h];
                }
            }
        };
        set_gate_values(gate_mem, gate, gate_pad_lower, gate_pad_upper);
        set_gate_values(beta_mem, beta, beta_pad_lower, beta_pad_upper);
        set_values(state_mem, state);
        set_values(seq_begins_mem, subsequence_begins);
        set_values(block_indices_mem, block_indices);
        set_values(block_indices_begins_mem, block_indices_begins);
        set_values(past_lens_mem, past_lens);
        set_values(cache_interval_mem, cache_interval);

        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", v_layout));
        topo.add(input_layout("state", state_layout));
        topo.add(input_layout("g", gate_layout));
        topo.add(input_layout("beta", beta_layout));
        topo.add(input_layout("subsequence_begins", seq_begins_layout));
        topo.add(input_layout("block_indices", block_indices_layout));
        topo.add(input_layout("block_indices_begins", block_indices_begins_layout));
        topo.add(input_layout("past_lens", past_lens_layout));
        topo.add(input_layout("cache_interval", cache_interval_layout));
        std::vector<input_info> gdn_inputs{input_info("q"),
                                           input_info("k"),
                                           input_info("v"),
                                           input_info("state"),
                                           input_info("g"),
                                           input_info("beta"),
                                           input_info("subsequence_begins"),
                                           input_info("block_indices"),
                                           input_info("block_indices_begins"),
                                           input_info("past_lens"),
                                           input_info("cache_interval")};
        if (p.fused_gate) {
            layout heads_layout({v_heads}, p.precision, format::bfyx);
            auto bias_mem = engine.allocate_memory(heads_layout);
            auto scale_mem = engine.allocate_memory(heads_layout);
            set_values(bias_mem, gate_bias);
            set_values(scale_mem, gate_scale);
            topo.add(data("gate_bias", bias_mem));
            topo.add(data("gate_scale", scale_mem));
            gdn_inputs.emplace_back("gate_bias");
            gdn_inputs.emplace_back("gate_scale");
        }
        paged_gated_delta_net gdn_prim("paged_gdn", gdn_inputs, true, 1e-6F, 1e-6F);
        gdn_prim.fused_gate = p.fused_gate;
        topo.add(gdn_prim);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto network = get_network(engine, topo, config, get_test_stream_ptr(), p.is_caching_test);

        network->set_input_data("q", q_mem);
        network->set_input_data("k", k_mem);
        network->set_input_data("v", v_mem);
        network->set_input_data("state", state_mem);
        network->set_input_data("g", gate_mem);
        network->set_input_data("beta", beta_mem);
        network->set_input_data("subsequence_begins", seq_begins_mem);
        network->set_input_data("block_indices", block_indices_mem);
        network->set_input_data("block_indices_begins", block_indices_begins_mem);
        network->set_input_data("past_lens", past_lens_mem);
        network->set_input_data("cache_interval", cache_interval_mem);

        auto outputs = network->execute();
        auto out_mem = outputs.at("paged_gdn").get_memory();

        std::vector<T> ref_output;
        auto ref_state = state;
        run_reference(query,
                      key,
                      value,
                      ref_gate,
                      ref_beta,
                      ref_state,
                      subsequence_begins,
                      block_indices,
                      block_indices_begins,
                      past_lens,
                      cache_interval,
                      qk_heads,
                      v_heads,
                      head_size,
                      head_size,
                      ref_output);

        // f16 rounds to a relative step of up to 2^-10, so one ulp of a value of 128 or more (0.125) is more than the 5e-4 relative
        // part alone: the tolerance allows two ulps there
        const float atol = std::is_same<T, ov::float16>::value ? 4e-2f : 1e-3f;
        const float rtol = std::is_same<T, ov::float16>::value ? 2e-3f : 1e-5f;

        {
            cldnn::mem_lock<T, mem_lock_type::read> out_lock(out_mem, get_test_stream());
            ASSERT_EQ(out_mem->count(), ref_output.size());
            for (size_t i = 0; i < ref_output.size(); i++) {
                const float actual = static_cast<float>(out_lock[i]);
                const float expected = static_cast<float>(ref_output[i]);
                ASSERT_TRUE(std::isfinite(expected)) << "reference overflows at output index=" << i;
                const float tol = atol + rtol * std::abs(expected);
                ASSERT_LE(std::abs(actual - expected), tol) << " at output index=" << i;
            }
        }

        {
            cldnn::mem_lock<T, mem_lock_type::read> state_lock(state_mem, get_test_stream());
            ASSERT_EQ(state_mem->count(), ref_state.size());
            for (size_t i = 0; i < ref_state.size(); i++) {
                const float actual = static_cast<float>(state_lock[i]);
                const float expected = static_cast<float>(ref_state[i]);
                ASSERT_TRUE(std::isfinite(expected)) << "reference overflows at state index=" << i;
                const float tol = atol + rtol * std::abs(expected);
                ASSERT_LE(std::abs(actual - expected), tol) << " at state index=" << i;
            }
        }
    }

    void execute(const paged_gated_delta_net_test_params& p) {
        if (p.precision == ov::element::f16) {
            execute_t<ov::float16>(p);
            return;
        }

        if (p.precision == ov::element::f32) {
            execute_t<float>(p);
            return;
        }

        FAIL() << "Unsupported precision for paged_gated_delta_net test";
    }

    static std::string PrintToStringParamName(const testing::TestParamInfo<paged_gated_delta_net_test_params>& info) {
        std::string subseq_tokens_str;
        for (size_t i = 0; i < info.param.subsequence_tokens.size(); i++) {
            if (i > 0)
                subseq_tokens_str += "-";
            subseq_tokens_str += std::to_string(info.param.subsequence_tokens[i]);
        }

        std::string past_lens_str;
        for (size_t i = 0; i < info.param.past_lens.size(); i++) {
            if (i > 0)
                past_lens_str += "-";
            past_lens_str += std::to_string(info.param.past_lens[i]);
        }

        std::string cache_intervals_str;
        for (size_t i = 0; i < info.param.cache_intervals.size(); i++) {
            if (i > 0)
                cache_intervals_str += "-";
            cache_intervals_str += std::to_string(info.param.cache_intervals[i]);
        }

        std::string result = "paged_gated_delta_net_gpu_test_" + info.param.precision.to_string() + "_" + subseq_tokens_str + "_" + past_lens_str + "_" +
                             cache_intervals_str + "_" + std::to_string(info.param.qk_heads) + "_" + std::to_string(info.param.v_heads) + "_" +
                             std::to_string(info.param.head_size);
        if (info.param.is_caching_test)
            result += "_cached";
        if (info.param.fused_gate) {
            result += "_fused_gate";
        }
        if (info.param.padded_gate_beta) {
            result += "_padded_gate_beta";
        }
        return result;
    }
};

TEST_P(paged_gated_delta_net_gpu_test, basic) {
    execute(GetParam());
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_gated_delta_net_gpu_test,
                         paged_gated_delta_net_gpu_test,
                         // Parameter order:
                         // {subsequence_tokens, past_lens, cache_intervals, qk_heads, v_heads, head_size, precision}
                         ::testing::Values(
                             // f16: decode stage (past_len > 0), head_size 16/64/128, different sequence counts.
                             paged_gated_delta_net_test_params{{3, 3}, {2, 3}, {2, 3}, 2, 2, 16, ov::element::f16},
                             paged_gated_delta_net_test_params{{2, 3, 2}, {1, 2, 4}, {2, 3, 2}, 2, 2, 64, ov::element::f16},
                             paged_gated_delta_net_test_params{{1, 2, 3, 2}, {1, 3, 2, 4}, {2, 2, 3, 4}, 2, 2, 128, ov::element::f16},
                             // f16: prefill stage (all past_len = 0), head_size 16/64/128, different sequence counts.
                             paged_gated_delta_net_test_params{{3, 2}, {0, 0}, {2, 2}, 2, 2, 16, ov::element::f16},
                             paged_gated_delta_net_test_params{{2, 2, 2}, {0, 0, 0}, {2, 2, 2}, 2, 2, 64, ov::element::f16},
                             paged_gated_delta_net_test_params{{1, 2, 2, 3}, {0, 0, 0, 0}, {2, 2, 3, 2}, 2, 2, 128, ov::element::f16},
                             // f16: mixed stage (some past_len = 0, some past_len > 0), head_size 16/64/128.
                             paged_gated_delta_net_test_params{{4, 2}, {0, 3}, {2, 2}, 2, 2, 16, ov::element::f16},
                             paged_gated_delta_net_test_params{{1, 4, 2}, {0, 2, 0}, {2, 3, 2}, 2, 2, 64, ov::element::f16},
                             paged_gated_delta_net_test_params{{2, 1, 3, 2}, {0, 4, 0, 1}, {2, 2, 3, 2}, 2, 2, 128, ov::element::f16},
                             // f16: blocking stress (cache_interval=16), seq lengths occupy 1/2/3/4 blocks.
                             // fully occupied past blocks
                             paged_gated_delta_net_test_params{{16, 32, 48, 64}, {16, 32, 48, 64}, {16, 16, 16, 16}, 2, 2, 64, ov::element::f16},
                             // partially occupied past blocks
                             paged_gated_delta_net_test_params{{16, 32, 48, 64}, {1, 17, 33, 49}, {16, 16, 16, 16}, 2, 2, 64, ov::element::f16},

                             // f32: decode stage (past_len > 0), head_size 16/64/128, different sequence counts.
                             paged_gated_delta_net_test_params{{3, 3}, {2, 3}, {2, 3}, 2, 2, 16, ov::element::f32},
                             paged_gated_delta_net_test_params{{2, 3, 2}, {1, 2, 4}, {2, 3, 2}, 2, 2, 64, ov::element::f32},
                             paged_gated_delta_net_test_params{{1, 2, 3, 2}, {1, 3, 2, 4}, {2, 2, 3, 4}, 2, 2, 128, ov::element::f32},
                             // f32: prefill stage (all past_len = 0), head_size 16/64/128, different sequence counts.
                             paged_gated_delta_net_test_params{{3, 2}, {0, 0}, {2, 2}, 2, 2, 16, ov::element::f32},
                             paged_gated_delta_net_test_params{{2, 2, 2}, {0, 0, 0}, {2, 2, 2}, 2, 2, 64, ov::element::f32},
                             paged_gated_delta_net_test_params{{1, 2, 2, 3}, {0, 0, 0, 0}, {2, 2, 3, 2}, 2, 2, 128, ov::element::f32},
                             // f32: mixed stage (some past_len = 0, some past_len > 0), head_size 16/64/128.
                             paged_gated_delta_net_test_params{{4, 2}, {0, 3}, {2, 2}, 2, 2, 16, ov::element::f32},
                             paged_gated_delta_net_test_params{{1, 4, 2}, {0, 2, 0}, {2, 3, 2}, 2, 2, 64, ov::element::f32},
                             paged_gated_delta_net_test_params{{2, 1, 3, 2}, {0, 4, 0, 1}, {2, 2, 3, 2}, 2, 2, 128, ov::element::f32},
                             // f32: blocking stress (cache_interval=16), seq lengths occupy 1/2/3/4 blocks.
                             // fully occupied past blocks
                             paged_gated_delta_net_test_params{{16, 32, 48, 64}, {16, 32, 48, 64}, {16, 16, 16, 16}, 2, 2, 64, ov::element::f32},
                             // partially occupied past blocks
                             paged_gated_delta_net_test_params{{16, 32, 48, 64}, {1, 17, 33, 49}, {16, 16, 16, 16}, 2, 2, 64, ov::element::f32},
                             paged_gated_delta_net_test_params{{3, 3}, {2, 3}, {2, 3}, 2, 2, 16, ov::element::f16, true},
                             // one long sequence: the only shape the WY stages take (Xe3p with XMX), with each gate / beta input variant
                             paged_gated_delta_net_test_params{{96}, {0}, {64}, 2, 2, 64, ov::element::f16, false, true},
                             paged_gated_delta_net_test_params{{96}, {17}, {64}, 2, 2, 64, ov::element::f16, false, false, true},
                             // gate and beta activations inside the kernel: decode, blocked prefill, f32, cached, and a sequence
                             // longer than one 256-token gate tile
                             paged_gated_delta_net_test_params{{1, 2, 3, 2}, {1, 3, 2, 4}, {2, 2, 3, 4}, 2, 4, 128, ov::element::f16, false, true},
                             paged_gated_delta_net_test_params{{16, 32, 48, 64}, {1, 17, 33, 49}, {16, 16, 16, 16}, 2, 2, 64, ov::element::f16, false, true},
                             paged_gated_delta_net_test_params{{2, 3, 2}, {1, 2, 4}, {2, 3, 2}, 2, 2, 64, ov::element::f32, false, true},
                             paged_gated_delta_net_test_params{{300, 5}, {0, 7}, {64, 4}, 2, 2, 64, ov::element::f16, false, true},
                             paged_gated_delta_net_test_params{{3, 3}, {2, 3}, {2, 3}, 2, 2, 16, ov::element::f16, true, true},
                             // gate and beta as padded views: the short and the general stage (a sequence longer than the short
                             // calls), with the gate inside the kernel or not
                             paged_gated_delta_net_test_params{{1, 2, 3, 2}, {1, 3, 2, 4}, {2, 2, 3, 4}, 2, 4, 128, ov::element::f16, false, false, true},
                             paged_gated_delta_net_test_params{{1, 2, 3, 2}, {1, 3, 2, 4}, {2, 2, 3, 4}, 2, 4, 128, ov::element::f16, false, true, true},
                             paged_gated_delta_net_test_params{{2, 3, 2}, {1, 2, 4}, {2, 3, 2}, 2, 2, 64, ov::element::f32, false, true, true},
                             paged_gated_delta_net_test_params{{300, 5}, {0, 7}, {64, 4}, 2, 2, 64, ov::element::f16, false, false, true},
                             paged_gated_delta_net_test_params{{300, 5}, {0, 7}, {64, 4}, 2, 2, 64, ov::element::f16, false, true, true}),
                         paged_gated_delta_net_gpu_test::PrintToStringParamName);

TEST(paged_gated_delta_net_gpu_single_seq, per_buffer_scalar_meta_only_reads_usm_host) {
    using ov::intel_gpu::ocl::extract_gdn_seq0_meta;

    auto& engine = get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "usm_host is not supported on this device";
    }

    const layout one_i32({1}, data_types::i32, format::bfyx);
    const layout two_i32({2}, data_types::i32, format::bfyx);
    const layout three_i32({3}, data_types::i32, format::bfyx);
    const layout four_i32({4}, data_types::i32, format::bfyx);

    auto subseq_host = engine.allocate_memory(two_i32, allocation_type::usm_host);
    auto blk_idx_host = engine.allocate_memory(four_i32, allocation_type::usm_host);
    auto blk_beg_host = engine.allocate_memory(two_i32, allocation_type::usm_host);
    auto past_host = engine.allocate_memory(one_i32, allocation_type::usm_host);
    auto cint_host = engine.allocate_memory(one_i32, allocation_type::usm_host);

    set_values<int32_t>(subseq_host, {0, 1});
    set_values<int32_t>(blk_idx_host, {9, 5, 2, 7});
    set_values<int32_t>(blk_beg_host, {1, 3});
    set_values<int32_t>(past_host, {37});
    set_values<int32_t>(cint_host, {16});

    const std::array<layout, 5> single_layouts = {two_i32, four_i32, two_i32, one_i32, one_i32};
    const auto all_host = extract_gdn_seq0_meta({subseq_host, blk_idx_host, blk_beg_host, past_host, cint_host}, single_layouts);
    EXPECT_EQ(all_host.scalar_meta_mask, 31);
    EXPECT_EQ(all_host.seq0_token_begin, 0);
    EXPECT_EQ(all_host.seq0_token_end, 1);
    EXPECT_EQ(all_host.seq0_block_begin, 1);
    EXPECT_EQ(all_host.seq0_init_block, 5);
    EXPECT_EQ(all_host.seq0_next_block, 2);
    EXPECT_EQ(all_host.seq0_past_len, 37);
    EXPECT_EQ(all_host.seq0_interval, 16);

    auto non_host_blk_idx = engine.supports_allocation(allocation_type::usm_device) ? engine.allocate_memory(four_i32, allocation_type::usm_device)
                                                                                    : engine.allocate_memory(four_i32, allocation_type::cl_mem);
    auto non_host_blk_beg =
        engine.supports_allocation(allocation_type::usm_shared) ? engine.allocate_memory(two_i32, allocation_type::usm_shared) : non_host_blk_idx;
    auto non_host_cint = engine.supports_allocation(allocation_type::cl_mem) ? engine.allocate_memory(one_i32, allocation_type::cl_mem) : non_host_blk_idx;

    const auto mixed = extract_gdn_seq0_meta({subseq_host, non_host_blk_idx, non_host_blk_beg, past_host, non_host_cint}, single_layouts);
    EXPECT_EQ(mixed.scalar_meta_mask, (1 << 0) | (1 << 3));
    EXPECT_EQ(mixed.seq0_token_begin, 0);
    EXPECT_EQ(mixed.seq0_token_end, 1);
    EXPECT_EQ(mixed.seq0_past_len, 37);

    if (engine.supports_allocation(allocation_type::usm_shared)) {
        auto subseq_shared = engine.allocate_memory(two_i32, allocation_type::usm_shared);
        set_values<int32_t>(subseq_shared, {0, 1});
        const auto shared_res = extract_gdn_seq0_meta({subseq_shared, non_host_blk_idx, non_host_blk_beg, non_host_cint, non_host_cint}, single_layouts);
        EXPECT_EQ(shared_res.scalar_meta_mask, 0);
    }

    auto subseq_multi = engine.allocate_memory(three_i32, allocation_type::usm_host);
    set_values<int32_t>(subseq_multi, {0, 1, 2});
    const std::array<layout, 5> multi_layouts = {three_i32, four_i32, three_i32, two_i32, two_i32};
    const auto multi_res = extract_gdn_seq0_meta({subseq_multi, blk_idx_host, blk_beg_host, past_host, cint_host}, multi_layouts);
    EXPECT_EQ(multi_res.scalar_meta_mask, 0);
}

TEST(paged_gated_delta_net_gpu_single_seq, usm_host_multi_step_decode_and_strided_prefill) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "fp16 is not supported on this device";
    }
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "usm_host is not supported on this device";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    constexpr int32_t qk_heads = 16;
    constexpr int32_t v_heads = 32;
    constexpr int32_t head_size = 128;
    constexpr int32_t num_state_blocks = 8;

    const layout dyn_q_layout({-1, qk_heads, head_size}, data_types::f16, format::bfyx);
    const layout dyn_k_layout({-1, qk_heads, head_size}, data_types::f16, format::bfyx);
    const layout dyn_v_layout({-1, v_heads, head_size}, data_types::f16, format::bfyx);
    const layout dyn_state_layout({-1, v_heads, head_size, head_size}, data_types::f16, format::bfyx);
    const layout dyn_gate_layout({-1, v_heads}, data_types::f16, format::bfyx);
    const layout dyn_beta_layout({-1, v_heads}, data_types::f16, format::bfyx);
    const layout dyn_i32_1d({-1}, data_types::i32, format::bfyx);

    topology topo(input_layout("q", dyn_q_layout),
                  input_layout("k", dyn_k_layout),
                  input_layout("v", dyn_v_layout),
                  input_layout("state", dyn_state_layout),
                  input_layout("g", dyn_gate_layout),
                  input_layout("beta", dyn_beta_layout),
                  input_layout("subsequence_begins", dyn_i32_1d),
                  input_layout("block_indices", dyn_i32_1d),
                  input_layout("block_indices_begins", dyn_i32_1d),
                  input_layout("past_lens", dyn_i32_1d),
                  input_layout("cache_interval", dyn_i32_1d),
                  paged_gated_delta_net("paged_gdn",
                                        {input_info("q"),
                                         input_info("k"),
                                         input_info("v"),
                                         input_info("state"),
                                         input_info("g"),
                                         input_info("beta"),
                                         input_info("subsequence_begins"),
                                         input_info("block_indices"),
                                         input_info("block_indices_begins"),
                                         input_info("past_lens"),
                                         input_info("cache_interval")},
                                        true,
                                        1e-6f,
                                        1e-6f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);

    const layout state_layout({num_state_blocks, v_heads, head_size, head_size}, data_types::f16, format::bfyx);
    auto state_mem = engine.allocate_memory(state_layout);
    auto ref_state = rg.generate_random_1d<ov::float16>(state_mem->count(), -1, 1, 256);
    set_values(state_mem, ref_state);

    auto load_strided_3d = [&](memory::ptr mem, const std::vector<ov::float16>& src, int32_t tokens, int32_t heads, int32_t dim) {
        cldnn::mem_lock<ov::float16, mem_lock_type::write> dst(mem, get_test_stream());
        std::fill(dst.begin(), dst.end(), ov::float16(0.0f));
        const auto& l = mem->get_layout();
        const auto& pitches = l.get_pitches();
        const size_t base_off = l.get_linear_offset();
        for (int32_t t = 0; t < tokens; ++t) {
            for (int32_t h = 0; h < heads; ++h) {
                for (int32_t d = 0; d < dim; ++d) {
                    dst[base_off + static_cast<size_t>(t) * pitches[0] + static_cast<size_t>(h) * pitches[1] + d] =
                        src[(static_cast<size_t>(t) * heads + h) * dim + d];
                }
            }
        }
    };

    const float atol = 4e-2f;
    const float rtol = 5e-4f;

    // Phase 1: Single-sequence prefill (T=64, T=65 with cache_interval=20, T=115 with cache_interval=0, and T=256)
    // with strided Crop-like q/k/v layouts and usm_host metadata.
    struct PrefillCase {
        int32_t tokens;
        int32_t cint;
    };
    for (const auto& tc : std::vector<PrefillCase>{{64, 64}, {65, 20}, {115, 0}, {256, 64}}) {
        const int32_t tokens = tc.tokens;
        const int32_t cint = tc.cint;
        const padding qk_pad({0, 2, 0}, {0, 46, 0});  // 64 * 128 = 8192 elements/token (16 KiB stride)
        const padding v_pad({0, 16, 0}, {0, 16, 0});  // 64 * 128 = 8192 elements/token (16 KiB stride)
        const layout q_l({tokens, qk_heads, head_size}, data_types::f16, format::bfyx, qk_pad);
        const layout k_l({tokens, qk_heads, head_size}, data_types::f16, format::bfyx, qk_pad);
        const layout v_l({tokens, v_heads, head_size}, data_types::f16, format::bfyx, v_pad);
        const layout g_l({tokens, v_heads}, data_types::f16, format::bfyx);
        const layout b_l({tokens, v_heads}, data_types::f16, format::bfyx);

        auto q_mem = engine.allocate_memory(q_l);
        auto k_mem = engine.allocate_memory(k_l);
        auto v_mem = engine.allocate_memory(v_l);
        auto g_mem = engine.allocate_memory(g_l);
        auto b_mem = engine.allocate_memory(b_l);

        auto query = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * qk_heads * head_size, -1, 1, 512);
        auto key = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * qk_heads * head_size, -1, 1, 256);
        auto value = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * v_heads * head_size, -1, 1, 256);
        auto gate = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * v_heads, -1, 0, 256);
        auto beta = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * v_heads, 0, 1, 256);

        load_strided_3d(q_mem, query, tokens, qk_heads, head_size);
        load_strided_3d(k_mem, key, tokens, qk_heads, head_size);
        load_strided_3d(v_mem, value, tokens, v_heads, head_size);
        set_values(g_mem, gate);
        set_values(b_mem, beta);

        const int32_t write_blocks = cint > 0 ? (tokens + cint - 1) / cint : 1;
        std::vector<int32_t> subseq_begins = {0, tokens};
        std::vector<int32_t> blk_indices = {0, 1, 2, 3, 4};
        std::vector<int32_t> blk_begins = {0, 1 + write_blocks};
        std::vector<int32_t> past_lens = {0};
        std::vector<int32_t> cache_interval = {cint};

        auto subseq_mem = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto blk_idx_mem = engine.allocate_memory(layout({5}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto blk_beg_mem = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto past_mem = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto cint_mem = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);

        set_values(subseq_mem, subseq_begins);
        set_values(blk_idx_mem, blk_indices);
        set_values(blk_beg_mem, blk_begins);
        set_values(past_mem, past_lens);
        set_values(cint_mem, cache_interval);

        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("state", state_mem);
        net->set_input_data("g", g_mem);
        net->set_input_data("beta", b_mem);
        net->set_input_data("subsequence_begins", subseq_mem);
        net->set_input_data("block_indices", blk_idx_mem);
        net->set_input_data("block_indices_begins", blk_beg_mem);
        net->set_input_data("past_lens", past_mem);
        net->set_input_data("cache_interval", cint_mem);

        auto out_mem = net->execute().at("paged_gdn").get_memory();

        std::vector<ov::float16> ref_output;
        paged_gated_delta_net_gpu_test::run_reference(query,
                                                      key,
                                                      value,
                                                      gate,
                                                      beta,
                                                      ref_state,
                                                      subseq_begins,
                                                      blk_indices,
                                                      blk_begins,
                                                      past_lens,
                                                      cache_interval,
                                                      qk_heads,
                                                      v_heads,
                                                      head_size,
                                                      head_size,
                                                      ref_output);

        {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mem, get_test_stream());
            ASSERT_GE(out_mem->count(), ref_output.size());
            for (size_t i = 0; i < ref_output.size(); ++i) {
                const float expected = static_cast<float>(ref_output[i]);
                ASSERT_LE(std::abs(static_cast<float>(out_lock[i]) - expected), atol + rtol * std::abs(expected))
                    << "tokens=" << tokens << " cint=" << cint << " i=" << i;
            }
        }
        {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> state_lock(state_mem, get_test_stream());
            ASSERT_EQ(state_mem->count(), ref_state.size());
            for (size_t i = 0; i < ref_state.size(); ++i) {
                const float expected = static_cast<float>(ref_state[i]);
                ASSERT_LE(std::abs(static_cast<float>(state_lock[i]) - expected), atol + rtol * std::abs(expected))
                    << "state tokens=" << tokens << " cint=" << cint << " i=" << i;
            }
        }
    }

    // Phase 2: Multi-step static-shape T=1 decode where usm_host metadata (past_lens, block_indices)
    // is mutated in-place between steps WITHOUT calling set_input_data() or changing any tensor shape.
    auto q_dec_mem = engine.allocate_memory(layout({1, qk_heads, head_size}, data_types::f16, format::bfyx));
    auto k_dec_mem = engine.allocate_memory(layout({1, qk_heads, head_size}, data_types::f16, format::bfyx));
    auto v_dec_mem = engine.allocate_memory(layout({1, v_heads, head_size}, data_types::f16, format::bfyx));
    auto g_dec_mem = engine.allocate_memory(layout({1, v_heads}, data_types::f16, format::bfyx));
    auto b_dec_mem = engine.allocate_memory(layout({1, v_heads}, data_types::f16, format::bfyx));

    auto subseq_dec = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto blk_idx_dec = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto blk_beg_dec = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto past_dec = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto cint_dec = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);

    set_values<int32_t>(subseq_dec, {0, 1});
    set_values<int32_t>(blk_idx_dec, {0, 1});
    set_values<int32_t>(blk_beg_dec, {0, 2});
    set_values<int32_t>(past_dec, {10});
    set_values<int32_t>(cint_dec, {2});

    net->set_input_data("q", q_dec_mem);
    net->set_input_data("k", k_dec_mem);
    net->set_input_data("v", v_dec_mem);
    net->set_input_data("state", state_mem);
    net->set_input_data("g", g_dec_mem);
    net->set_input_data("beta", b_dec_mem);
    net->set_input_data("subsequence_begins", subseq_dec);
    net->set_input_data("block_indices", blk_idx_dec);
    net->set_input_data("block_indices_begins", blk_beg_dec);
    net->set_input_data("past_lens", past_dec);
    net->set_input_data("cache_interval", cint_dec);

    for (int32_t step = 0; step < 4; ++step) {
        auto query = rg.generate_random_1d<ov::float16>(qk_heads * head_size, -1, 1, 256);
        auto key = rg.generate_random_1d<ov::float16>(qk_heads * head_size, -1, 1, 256);
        auto value = rg.generate_random_1d<ov::float16>(v_heads * head_size, -1, 1, 256);
        auto gate = rg.generate_random_1d<ov::float16>(v_heads, -1, 0, 256);
        auto beta = rg.generate_random_1d<ov::float16>(v_heads, 0, 1, 256);

        set_values(q_dec_mem, query);
        set_values(k_dec_mem, key);
        set_values(v_dec_mem, value);
        set_values(g_dec_mem, gate);
        set_values(b_dec_mem, beta);

        // Mutate usm_host metadata directly through buffer_ptr() without set_input_data!
        auto* blk_ptr = static_cast<int32_t*>(blk_idx_dec->buffer_ptr());
        auto* past_ptr = static_cast<int32_t*>(past_dec->buffer_ptr());
        blk_ptr[0] = step;
        blk_ptr[1] = step + 1;
        past_ptr[0] = 10 + step;

        auto out_mem = net->execute().at("paged_gdn").get_memory();

        std::vector<ov::float16> ref_output;
        paged_gated_delta_net_gpu_test::run_reference(query,
                                                      key,
                                                      value,
                                                      gate,
                                                      beta,
                                                      ref_state,
                                                      {0, 1},
                                                      {step, step + 1},
                                                      {0, 2},
                                                      {10 + step},
                                                      {2},
                                                      qk_heads,
                                                      v_heads,
                                                      head_size,
                                                      head_size,
                                                      ref_output);

        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mem, get_test_stream());
        ASSERT_GE(out_mem->count(), ref_output.size());
        for (size_t i = 0; i < ref_output.size(); ++i) {
            const float expected = static_cast<float>(ref_output[i]);
            ASSERT_LE(std::abs(static_cast<float>(out_lock[i]) - expected), atol + rtol * std::abs(expected)) << "step=" << step << " i=" << i;
        }
    }

    // Phase 3: GenAI mixed allocation mode — ONLY subsequence_begins is usm_host (scalar_meta_mask == 1),
    // while block_indices, block_indices_begins, past_lens, and cache_interval are default device memory.
    for (int32_t tokens : {48, 1}) {
        auto q_mix = engine.allocate_memory(layout({tokens, qk_heads, head_size}, data_types::f16, format::bfyx));
        auto k_mix = engine.allocate_memory(layout({tokens, qk_heads, head_size}, data_types::f16, format::bfyx));
        auto v_mix = engine.allocate_memory(layout({tokens, v_heads, head_size}, data_types::f16, format::bfyx));
        auto g_mix = engine.allocate_memory(layout({tokens, v_heads}, data_types::f16, format::bfyx));
        auto b_mix = engine.allocate_memory(layout({tokens, v_heads}, data_types::f16, format::bfyx));

        auto query = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * qk_heads * head_size, -1, 1, 256);
        auto key = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * qk_heads * head_size, -1, 1, 256);
        auto value = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * v_heads * head_size, -1, 1, 256);
        auto gate = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * v_heads, -1, 0, 256);
        auto beta = rg.generate_random_1d<ov::float16>(static_cast<size_t>(tokens) * v_heads, 0, 1, 256);

        set_values(q_mix, query);
        set_values(k_mix, key);
        set_values(v_mix, value);
        set_values(g_mix, gate);
        set_values(b_mix, beta);

        auto subseq_mix = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto blk_idx_mix = engine.allocate_memory(layout({3}, data_types::i32, format::bfyx));
        auto blk_beg_mix = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx));
        auto past_mix = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx));
        auto cint_mix = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx));

        const std::vector<int32_t> blk_idx_vals = (tokens == 48) ? std::vector<int32_t>{4, 2, 1} : std::vector<int32_t>{1, 0, 2};
        const std::vector<int32_t> blk_beg_vals = (tokens == 48) ? std::vector<int32_t>{0, 3} : std::vector<int32_t>{0, 2};
        const int32_t past_val = (tokens == 48) ? 0 : 48;

        set_values<int32_t>(subseq_mix, {0, tokens});
        set_values(blk_idx_mix, blk_idx_vals);
        set_values(blk_beg_mix, blk_beg_vals);
        set_values<int32_t>(past_mix, {past_val});
        set_values<int32_t>(cint_mix, {32});

        net->set_input_data("q", q_mix);
        net->set_input_data("k", k_mix);
        net->set_input_data("v", v_mix);
        net->set_input_data("state", state_mem);
        net->set_input_data("g", g_mix);
        net->set_input_data("beta", b_mix);
        net->set_input_data("subsequence_begins", subseq_mix);
        net->set_input_data("block_indices", blk_idx_mix);
        net->set_input_data("block_indices_begins", blk_beg_mix);
        net->set_input_data("past_lens", past_mix);
        net->set_input_data("cache_interval", cint_mix);

        auto out_mem = net->execute().at("paged_gdn").get_memory();

        std::vector<ov::float16> ref_output;
        paged_gated_delta_net_gpu_test::run_reference(query,
                                                      key,
                                                      value,
                                                      gate,
                                                      beta,
                                                      ref_state,
                                                      {0, tokens},
                                                      blk_idx_vals,
                                                      blk_beg_vals,
                                                      {past_val},
                                                      {32},
                                                      qk_heads,
                                                      v_heads,
                                                      head_size,
                                                      head_size,
                                                      ref_output);

        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mem, get_test_stream());
        ASSERT_GE(out_mem->count(), ref_output.size());
        for (size_t i = 0; i < ref_output.size(); ++i) {
            const float expected = static_cast<float>(ref_output[i]);
            ASSERT_LE(std::abs(static_cast<float>(out_lock[i]) - expected), atol + rtol * std::abs(expected)) << "mixed tokens=" << tokens << " i=" << i;
        }
    }

    cldnn::mem_lock<ov::float16, mem_lock_type::read> state_lock(state_mem, get_test_stream());
    for (size_t i = 0; i < ref_state.size(); ++i) {
        const float expected = static_cast<float>(ref_state[i]);
        ASSERT_LE(std::abs(static_cast<float>(state_lock[i]) - expected), atol + rtol * std::abs(expected)) << "state i=" << i;
    }
}

TEST(paged_gated_delta_net_gpu_single_seq, cl_mem_inputs_device_scratch_and_wy_shapes) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "fp16 is not supported on this device";
    }
    if (!engine.supports_allocation(allocation_type::cl_mem)) {
        GTEST_SKIP() << "cl_mem is not supported on this engine";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    constexpr float atol = 4e-2f;
    constexpr float rtol = 5e-4f;

    for (int32_t head_size : {16, 64, 128}) {
        constexpr int32_t tokens = 96;
        constexpr int32_t qk_heads = 4;
        constexpr int32_t v_heads = 8;
        constexpr int32_t cint = 24;
        const int32_t write_blocks = (tokens + cint - 1) / cint;
        const int32_t total_blocks = 1 + write_blocks;

        const layout q_l({tokens, qk_heads, head_size}, data_types::f16, format::bfyx);
        const layout k_l({tokens, qk_heads, head_size}, data_types::f16, format::bfyx);
        const layout v_l({tokens, v_heads, head_size}, data_types::f16, format::bfyx);
        const layout state_l({total_blocks, v_heads, head_size, head_size}, data_types::f16, format::bfyx);
        const layout g_l({tokens, v_heads}, data_types::f16, format::bfyx);
        const layout b_l({tokens, v_heads}, data_types::f16, format::bfyx);
        const layout subseq_l({2}, data_types::i32, format::bfyx);
        const layout blk_idx_l({total_blocks}, data_types::i32, format::bfyx);
        const layout blk_beg_l({2}, data_types::i32, format::bfyx);
        const layout one_i32_l({1}, data_types::i32, format::bfyx);

        topology topo(input_layout("q", q_l),
                      input_layout("k", k_l),
                      input_layout("v", v_l),
                      input_layout("state", state_l),
                      input_layout("g", g_l),
                      input_layout("beta", b_l),
                      input_layout("subsequence_begins", subseq_l),
                      input_layout("block_indices", blk_idx_l),
                      input_layout("block_indices_begins", blk_beg_l),
                      input_layout("past_lens", one_i32_l),
                      input_layout("cache_interval", one_i32_l),
                      paged_gated_delta_net("paged_gdn",
                                            {input_info("q"),
                                             input_info("k"),
                                             input_info("v"),
                                             input_info("state"),
                                             input_info("g"),
                                             input_info("beta"),
                                             input_info("subsequence_begins"),
                                             input_info("block_indices"),
                                             input_info("block_indices_begins"),
                                             input_info("past_lens"),
                                             input_info("cache_interval")},
                                            true,
                                            1e-6f,
                                            1e-6f));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);

        auto q_mem = engine.allocate_memory(q_l, allocation_type::cl_mem);
        auto k_mem = engine.allocate_memory(k_l, allocation_type::cl_mem);
        auto v_mem = engine.allocate_memory(v_l, allocation_type::cl_mem);
        auto state_mem = engine.allocate_memory(state_l, allocation_type::cl_mem);
        auto g_mem = engine.allocate_memory(g_l, allocation_type::cl_mem);
        auto b_mem = engine.allocate_memory(b_l, allocation_type::cl_mem);
        auto subseq_mem = engine.allocate_memory(subseq_l, allocation_type::cl_mem);
        auto blk_idx_mem = engine.allocate_memory(blk_idx_l, allocation_type::cl_mem);
        auto blk_beg_mem = engine.allocate_memory(blk_beg_l, allocation_type::cl_mem);
        auto past_mem = engine.allocate_memory(one_i32_l, allocation_type::cl_mem);
        auto cint_mem = engine.allocate_memory(one_i32_l, allocation_type::cl_mem);

        auto query = rg.generate_random_1d<ov::float16>(q_mem->count(), -1, 1, 512);
        auto key = rg.generate_random_1d<ov::float16>(k_mem->count(), -1, 1, 256);
        auto value = rg.generate_random_1d<ov::float16>(v_mem->count(), -1, 1, 256);
        auto gate = rg.generate_random_1d<ov::float16>(g_mem->count(), -1, 0, 256);
        auto beta = rg.generate_random_1d<ov::float16>(b_mem->count(), 0, 1, 256);
        auto ref_state = rg.generate_random_1d<ov::float16>(state_mem->count(), -1, 1, 256);

        std::vector<int32_t> blk_indices(total_blocks);
        std::iota(blk_indices.begin(), blk_indices.end(), 0);
        const std::vector<int32_t> subseq_begins = {0, tokens};
        const std::vector<int32_t> blk_begins = {0, total_blocks};
        const std::vector<int32_t> past_lens = {0};
        const std::vector<int32_t> cache_interval = {cint};

        set_values(q_mem, query);
        set_values(k_mem, key);
        set_values(v_mem, value);
        set_values(state_mem, ref_state);
        set_values(g_mem, gate);
        set_values(b_mem, beta);
        set_values(subseq_mem, subseq_begins);
        set_values(blk_idx_mem, blk_indices);
        set_values(blk_beg_mem, blk_begins);
        set_values(past_mem, past_lens);
        set_values(cint_mem, cache_interval);

        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("state", state_mem);
        net->set_input_data("g", g_mem);
        net->set_input_data("beta", b_mem);
        net->set_input_data("subsequence_begins", subseq_mem);
        net->set_input_data("block_indices", blk_idx_mem);
        net->set_input_data("block_indices_begins", blk_beg_mem);
        net->set_input_data("past_lens", past_mem);
        net->set_input_data("cache_interval", cint_mem);

        auto out_mem = net->execute().at("paged_gdn").get_memory();

        auto gdn_inst = net->get_primitive("paged_gdn");
        ASSERT_NE(gdn_inst, nullptr);
        if (engine.supports_allocation(allocation_type::usm_device)) {
            for (const auto& scratch : gdn_inst->get_intermediates_memories()) {
                ASSERT_NE(scratch, nullptr);
                EXPECT_NE(scratch->get_allocation_type(), allocation_type::usm_host) << "head_size=" << head_size;
            }
        }

        std::vector<ov::float16> ref_output;
        paged_gated_delta_net_gpu_test::run_reference(query,
                                                      key,
                                                      value,
                                                      gate,
                                                      beta,
                                                      ref_state,
                                                      subseq_begins,
                                                      blk_indices,
                                                      blk_begins,
                                                      past_lens,
                                                      cache_interval,
                                                      qk_heads,
                                                      v_heads,
                                                      head_size,
                                                      head_size,
                                                      ref_output);

        {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mem, get_test_stream());
            ASSERT_EQ(out_mem->count(), ref_output.size());
            for (size_t i = 0; i < ref_output.size(); ++i) {
                const float expected = static_cast<float>(ref_output[i]);
                ASSERT_LE(std::abs(static_cast<float>(out_lock[i]) - expected), atol + rtol * std::abs(expected))
                    << "cl_mem head_size=" << head_size << " i=" << i;
            }
        }
        {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> state_lock(state_mem, get_test_stream());
            ASSERT_EQ(state_mem->count(), ref_state.size());
            for (size_t i = 0; i < ref_state.size(); ++i) {
                const float expected = static_cast<float>(ref_state[i]);
                ASSERT_LE(std::abs(static_cast<float>(state_lock[i]) - expected), atol + rtol * std::abs(expected))
                    << "cl_mem state head_size=" << head_size << " i=" << i;
            }
        }
    }
}

TEST(paged_gated_delta_net_gpu_single_seq, multi_stream_shared_kernels) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "fp16 is not supported on this device";
    }
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "usm_host is not supported on this device";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    constexpr int32_t qk_heads = 4;
    constexpr int32_t v_heads = 8;
    constexpr int32_t head_size = 64;
    constexpr float atol = 4e-2f;
    constexpr float rtol = 5e-4f;

    const layout q_l({1, qk_heads, head_size}, data_types::f16, format::bfyx);
    const layout k_l({1, qk_heads, head_size}, data_types::f16, format::bfyx);
    const layout v_l({1, v_heads, head_size}, data_types::f16, format::bfyx);
    const layout state_l({4, v_heads, head_size, head_size}, data_types::f16, format::bfyx);
    const layout g_l({1, v_heads}, data_types::f16, format::bfyx);
    const layout b_l({1, v_heads}, data_types::f16, format::bfyx);
    const layout two_i32({2}, data_types::i32, format::bfyx);
    const layout one_i32({1}, data_types::i32, format::bfyx);

    // Build one program with kernel reuse enabled across two separate stream networks.
    topology topo(input_layout("q", q_l),
                  input_layout("k", k_l),
                  input_layout("v", v_l),
                  input_layout("state", state_l),
                  input_layout("g", g_l),
                  input_layout("beta", b_l),
                  input_layout("subsequence_begins", two_i32),
                  input_layout("block_indices", two_i32),
                  input_layout("block_indices_begins", two_i32),
                  input_layout("past_lens", one_i32),
                  input_layout("cache_interval", one_i32),
                  paged_gated_delta_net("paged_gdn",
                                        {input_info("q"),
                                         input_info("k"),
                                         input_info("v"),
                                         input_info("state"),
                                         input_info("g"),
                                         input_info("beta"),
                                         input_info("subsequence_begins"),
                                         input_info("block_indices"),
                                         input_info("block_indices_begins"),
                                         input_info("past_lens"),
                                         input_info("cache_interval")},
                                        true,
                                        1e-6f,
                                        1e-6f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::hint::enable_kernels_reuse(true));
    auto prog = program::build_program(engine, topo, config);

    constexpr size_t num_streams = 2;
    std::vector<network::ptr> nets;
    for (size_t s = 0; s < num_streams; ++s) {
        nets.push_back(network::allocate_network(engine, prog));
    }

    auto write_stream_vec = [&](stream& strm, const memory::ptr& mem, const auto& vals) {
        using ElemT = typename std::decay_t<decltype(vals)>::value_type;
        cldnn::mem_lock<ElemT, mem_lock_type::write> lock(mem, strm);
        for (size_t i = 0; i < vals.size(); ++i) {
            lock[i] = vals[i];
        }
    };

    struct StreamCtx {
        memory::ptr q, k, v, state, g, b, subseq, blk, blk_beg, past, cint;
        std::vector<ov::float16> ref_state;
    };
    std::vector<StreamCtx> ctx(num_streams);
    for (size_t s = 0; s < num_streams; ++s) {
        auto& st = ctx[s];
        auto& strm = nets[s]->get_stream();
        st.q = engine.allocate_memory(q_l);
        st.k = engine.allocate_memory(k_l);
        st.v = engine.allocate_memory(v_l);
        st.state = engine.allocate_memory(state_l);
        st.g = engine.allocate_memory(g_l);
        st.b = engine.allocate_memory(b_l);
        st.subseq = engine.allocate_memory(two_i32, allocation_type::usm_host);
        st.blk = engine.allocate_memory(two_i32, allocation_type::usm_host);
        st.blk_beg = engine.allocate_memory(two_i32, allocation_type::usm_host);
        st.past = engine.allocate_memory(one_i32, allocation_type::usm_host);
        st.cint = engine.allocate_memory(one_i32, allocation_type::usm_host);

        st.ref_state = rg.generate_random_1d<ov::float16>(st.state->count(), -1, 1, 256);
        write_stream_vec(strm, st.state, st.ref_state);
        write_stream_vec(strm, st.subseq, std::vector<int32_t>{0, 1});
        write_stream_vec(strm, st.blk, std::vector<int32_t>{static_cast<int32_t>(s), static_cast<int32_t>(s + 1)});
        write_stream_vec(strm, st.blk_beg, std::vector<int32_t>{0, 2});
        write_stream_vec(strm, st.past, std::vector<int32_t>{static_cast<int32_t>(5 + 10 * s)});
        write_stream_vec(strm, st.cint, std::vector<int32_t>{2});

        nets[s]->set_input_data("q", st.q);
        nets[s]->set_input_data("k", st.k);
        nets[s]->set_input_data("v", st.v);
        nets[s]->set_input_data("state", st.state);
        nets[s]->set_input_data("g", st.g);
        nets[s]->set_input_data("beta", st.b);
        nets[s]->set_input_data("subsequence_begins", st.subseq);
        nets[s]->set_input_data("block_indices", st.blk);
        nets[s]->set_input_data("block_indices_begins", st.blk_beg);
        nets[s]->set_input_data("past_lens", st.past);
        nets[s]->set_input_data("cache_interval", st.cint);
    }

    auto task_executor = std::make_shared<ov::threading::CPUStreamsExecutor>(ov::threading::IStreamsExecutor::Config{"gdn_ms", 2});
    for (int32_t step = 0; step < 3; ++step) {
        std::vector<std::vector<ov::float16>> q_step(num_streams), k_step(num_streams), v_step(num_streams), g_step(num_streams), b_step(num_streams);
        for (size_t s = 0; s < num_streams; ++s) {
            auto& strm = nets[s]->get_stream();
            q_step[s] = rg.generate_random_1d<ov::float16>(qk_heads * head_size, -1, 1, 256);
            k_step[s] = rg.generate_random_1d<ov::float16>(qk_heads * head_size, -1, 1, 256);
            v_step[s] = rg.generate_random_1d<ov::float16>(v_heads * head_size, -1, 1, 256);
            g_step[s] = rg.generate_random_1d<ov::float16>(v_heads, -1, 0, 256);
            b_step[s] = rg.generate_random_1d<ov::float16>(v_heads, 0, 1, 256);
            write_stream_vec(strm, ctx[s].q, q_step[s]);
            write_stream_vec(strm, ctx[s].k, k_step[s]);
            write_stream_vec(strm, ctx[s].v, v_step[s]);
            write_stream_vec(strm, ctx[s].g, g_step[s]);
            write_stream_vec(strm, ctx[s].b, b_step[s]);

            const int32_t rd_blk = (static_cast<int32_t>(s) + step) % 3;
            const int32_t wr_blk = rd_blk + 1;
            write_stream_vec(strm, ctx[s].blk, std::vector<int32_t>{rd_blk, wr_blk});
            static_cast<int32_t*>(ctx[s].past->buffer_ptr())[0] = static_cast<int32_t>(5 + 10 * s + step);
        }

        std::vector<memory::ptr> out_mems(num_streams);
        std::vector<ov::threading::Task> tasks;
        for (size_t s = 0; s < num_streams; ++s) {
            tasks.push_back([&, s]() {
                out_mems[s] = nets[s]->execute().at("paged_gdn").get_memory();
                nets[s]->get_stream().finish();
            });
        }
        task_executor->run_and_wait(tasks);

        for (size_t s = 0; s < num_streams; ++s) {
            const int32_t rd_blk = (static_cast<int32_t>(s) + step) % 3;
            const int32_t wr_blk = rd_blk + 1;
            std::vector<ov::float16> ref_output;
            paged_gated_delta_net_gpu_test::run_reference(q_step[s],
                                                          k_step[s],
                                                          v_step[s],
                                                          g_step[s],
                                                          b_step[s],
                                                          ctx[s].ref_state,
                                                          {0, 1},
                                                          {rd_blk, wr_blk},
                                                          {0, 2},
                                                          {static_cast<int32_t>(5 + 10 * s + step)},
                                                          {2},
                                                          qk_heads,
                                                          v_heads,
                                                          head_size,
                                                          head_size,
                                                          ref_output);

            cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mems[s], nets[s]->get_stream());
            for (size_t i = 0; i < ref_output.size(); ++i) {
                const float expected = static_cast<float>(ref_output[i]);
                ASSERT_LE(std::abs(static_cast<float>(out_lock[i]) - expected), atol + rtol * std::abs(expected))
                    << "stream=" << s << " step=" << step << " i=" << i;
            }
        }
    }

    for (size_t s = 0; s < num_streams; ++s) {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> state_lock(ctx[s].state, nets[s]->get_stream());
        ASSERT_EQ(ctx[s].state->count(), ctx[s].ref_state.size());
        for (size_t i = 0; i < ctx[s].ref_state.size(); ++i) {
            const float expected = static_cast<float>(ctx[s].ref_state[i]);
            ASSERT_LE(std::abs(static_cast<float>(state_lock[i]) - expected), atol + rtol * std::abs(expected)) << "stream=" << s << " state i=" << i;
        }
    }
}

}  // namespace
