// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <openvino/openvino.hpp>
#include <openvino/op/paged_gated_delta_net.hpp>
#include <openvino/runtime/internal_properties.hpp>
#include <cstring>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/paged_gated_delta_net.hpp>
#include <numeric>
#include <type_traits>
#include <vector>

#include "impls/ocl_v2/gated_delta_net_jit_utils.hpp"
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
                              std::vector<T>& output,
                              bool round_state) {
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

                    if (round_state && token_end - token_begin <= 4 && token + 1 < token_end)
                        for (auto& value : state)
                            value = static_cast<float>(static_cast<T>(value));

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

        OPENVINO_ASSERT(num_sequences > 1, "Test should cover num_sequences > 1");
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
        // These test shapes select the optimized implementation; mirror its short-stage dispatch.
        const auto& device_info = engine.get_device_info();
        const auto sequences = subsequence_begins.size() - 1;
        const bool round_state = device_info.num_slices * device_info.num_sub_slices_per_slice > 20 ||
                                 (sequences == 1
                                      ? tokens <= 4
                                      : static_cast<size_t>(tokens) <=
                                            (std::is_same<T, ov::float16>::value ? 16 : 8) * sequences);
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
                      ref_output,
                      round_state);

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

template <typename State>
void check_state_snapshots(const std::vector<int>& lengths) {
    constexpr bool fp32 = std::is_same_v<State, float>;
    const auto state_type = fp32 ? ov::element::f32 : ov::element::f16;
    const auto max_tokens = *std::max_element(lengths.begin(), lengths.end());
    using F = ov::float16;
    constexpr size_t D = 128, S = D * D;
    ov::Core core;
    ov::ParameterVector params;
    for (int i = 0; i < 11; ++i) {
        ov::PartialShape shape;
        if (i < 3)
            shape = {ov::Dimension::dynamic(), 1, D};
        else if (i == 3)
            shape = {3, 1, D, D};
        else if (i < 6)
            shape = {ov::Dimension::dynamic(), 1};
        else if (i == 7)
            shape = {3};
        else if (i == 6 || i == 8)
            shape = {2};
        else
            shape = {1};
        // The state table is left undefined, as PagedGatedDeltaNetFusion leaves it, so that ConvertPagedAttnInputs sets its
        // precision. A static f32 table would get a Convert to the inference precision first, and the kernel would update
        // that copy and not the table bound to the request.
        const auto type = i == 3 ? ov::element::dynamic : (i < 6 ? ov::element::f16 : ov::element::i32);
        params.push_back(std::make_shared<ov::op::v0::Parameter>(type, shape));
    }
    ov::OutputVector args;
    for (const auto& p : params)
        args.push_back(p);
    auto op = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(args, true);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, params);
    // The f32 state is the default. The f16 state, which rounds the state between tokens, is an explicit opt-in.
    ov::AnyMap config;
    if (!fp32)
        config = {ov::internal::gated_delta_state_precision(ov::element::f16)};
    auto compiled = core.compile_model(model, "GPU", config);
    ASSERT_EQ(compiled.input(3).get_element_type(), state_type);
    auto context = compiled.get_context();
    std::vector<F> q(max_tokens * D), k(q.size()), v(q.size()), g(max_tokens, F(-.03f)), beta(max_tokens, F(.4f));
    std::vector<State> initial(S);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = F(float(int(i % 31) - 15) * .01f);
        k[i] = F(float(int(i % 29) - 14) * .01f);
        v[i] = F(float(int(i % 23) - 11) * .02f);
    }
    for (size_t i = 0; i < S; ++i)
        initial[i] = F(float(int(i % 19) - 9) * .003f);
    if constexpr (fp32) {
        // Leave one key coordinate unchanged. Its low bits must survive every cache write.
        initial[0] = 1.000244140625f;
        for (int t = 0; t < max_tokens; ++t) {
            k[t * D] = F(0);
            g[t] = F(0);
        }
    }
    auto run = [&](int first, int count, int interval, const std::vector<State>& state) {
        auto request = compiled.create_infer_request();
        for (int i = 0; i < 6; ++i) {
            ov::Shape shape = i < 3 ? ov::Shape{size_t(count), 1, D} : i == 3 ? ov::Shape{3, 1, D, D} : ov::Shape{size_t(count), 1};
            ov::Tensor host(i == 3 ? state_type : ov::element::f16, shape);
            if (i == 3) {
                auto* dest = host.data<State>();
                std::fill(dest, dest + host.get_size(), State(0));
                std::copy(state.begin(), state.end(), dest);
            } else {
                const F* src = i == 0   ? q.data() + first * D
                               : i == 1 ? k.data() + first * D
                               : i == 2 ? v.data() + first * D
                               : i == 4 ? g.data() + first
                                        : beta.data() + first;
                std::copy(src, src + host.get_size(), host.data<F>());
            }
            auto remote = context.create_tensor(host.get_element_type(), shape);
            remote.copy_from(host);
            request.set_input_tensor(i, remote);
        }
        int seq[] = {0, count}, blocks[] = {0, 1, 2}, begins[] = {0, 3}, past[] = {0}, intervals[] = {interval};
        int* values[] = {seq, blocks, begins, past, intervals};
        for (int i = 6; i < 11; ++i) {
            ov::Shape shape{i == 7 ? size_t(3) : i == 6 || i == 8 ? size_t(2) : size_t(1)};
            ov::Tensor tensor(ov::element::i32, shape);
            std::copy(values[i - 6], values[i - 6] + shape[0], tensor.data<int32_t>());
            request.set_input_tensor(i, tensor);
        }
        request.infer();
        ov::Tensor output(ov::element::f16, request.get_output_tensor().get_shape());
        request.get_output_tensor().copy_to(output);
        ov::Tensor states(state_type, {3, 1, D, D});
        request.get_input_tensor(3).copy_to(states);
        return std::make_pair(std::vector<F>(output.data<F>(), output.data<F>() + output.get_size()),
                              std::vector<State>(states.data<State>(), states.data<State>() + states.get_size()));
    };

    for (int n : lengths) {
        SCOPED_TRACE(n);
        const int interval = n == 8 ? 4 : 2;
        // An f16 state is rounded between tokens only up to the rounding limit. A longer call, such as verification of 7
        // draft tokens, must still match within the rounding.
        const bool exact = !fp32 && n <= ov::intel_gpu::ocl::gated_delta_net_jit::max_round_state_tokens;
        auto multi = run(0, n, interval, initial);
        auto state = initial;
        std::vector<F> outputs;
        for (int t = 0; t < n; ++t) {
            auto single = run(t, 1, 0, state);
            outputs.insert(outputs.end(), single.first.begin(), single.first.end());
            state.assign(single.second.begin() + S, single.second.begin() + 2 * S);
            if (t + 1 == interval || t + 1 == n) {
                const size_t slot = t + 1 == interval ? 1 : 2;
                const auto* snapshot = multi.second.data() + slot * S;
                if constexpr (fp32) {
                    EXPECT_EQ(snapshot[0], initial[0]);
                    // The general stage can reduce in a different order at eight tokens.
                    for (size_t j = 0; j < S; ++j) {
                        ASSERT_NEAR(snapshot[j], state[j], 1e-6f) << "token " << t + 1 << " state " << j;
                    }
                } else if (exact) {
                    EXPECT_EQ(0, std::memcmp(snapshot, state.data(), S * sizeof(State))) << "snapshot after token " << t + 1;
                } else {
                    // A few f16 steps: measured up to 6.1e-5 on the Arc B390 at eight tokens.
                    for (size_t j = 0; j < S; ++j) {
                        ASSERT_NEAR(float(snapshot[j]), float(state[j]), 2.5e-4f) << "token " << t + 1 << " state " << j;
                    }
                }
            }
        }
        ASSERT_EQ(outputs.size(), multi.first.size());
        if (!exact) {
            for (size_t j = 0; j < outputs.size(); ++j) {
                ASSERT_NEAR(float(outputs[j]), float(multi.first[j]), fp32 ? 1e-5f : 1e-4f) << "output " << j;
            }
        } else {
            EXPECT_EQ(0, std::memcmp(outputs.data(), multi.first.data(), outputs.size() * sizeof(F)));
        }
    }
}

TEST(paged_gated_delta_net_gpu_test, f16_state_matches_single_token_calls_and_cache_snapshots) {
    check_state_snapshots<ov::float16>({2, 3, 4, 8});
}

TEST(paged_gated_delta_net_gpu_test, f32_state_with_f16_inputs_preserves_cache_precision) {
    check_state_snapshots<float>({2, 3, 4, 8});
}

}  // namespace
