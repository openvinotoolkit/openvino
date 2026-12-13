// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/paged_causal_conv1d.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <numeric>
#include <vector>

#include "impls/ocl_v2/paged_causal_conv1d_opt.hpp"
#include "impls/ocl_v2/paged_causal_conv1d_ref.hpp"
#include "paged_causal_conv1d_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

// Conv state block layout of each sequence.
enum class paging_mode {
    cache_interval,  // read slot followed by cache_interval checkpoint slots
    aliased_slot,    // non-speculative step: block_indices = {row, row} and no cache_interval
    mixed,           // cycles per sequence through cache_interval, aliased_slot and a missing write slot
    // cache_interval layout, but the first checkpoint slot reuses the read row when the step starts mid-interval
    // (past_lens % cache_interval != 0), so an early checkpoint overwrites the cached state that later outputs depend on
    interval_aliased,
    // cache_interval larger than both tokens_per_item and kernel_size - 1, so the first interval hit lands after the
    // head item's token range and the post-range checkpoint loop starts from it without re-alignment
    wide_interval,
};

struct paged_causal_conv1d_test_params {
    int32_t tokens;
    int32_t num_sequences;
    int32_t hidden_size;
    int32_t kernel_size;
    ov::element::Type precision;
    bool with_bias;
    bool is_caching_test = false;
    bool padded_input = false;
    // Spacing between convolution taps; causal_window = (kernel_size-1)*dilation+1.
    int32_t dilation = 1;
    paging_mode mode = paging_mode::cache_interval;
    // Explicit sequence lengths; when empty, the tokens are split evenly between the sequences.
    std::vector<int32_t> seq_lens = {};
};

std::vector<int32_t> prefill_with_decode_lens(int32_t prefill_tokens, int32_t decode_sequences) {
    std::vector<int32_t> seq_lens(static_cast<size_t>(decode_sequences) + 1, 1);
    seq_lens[0] = prefill_tokens;
    return seq_lens;
}

struct paged_causal_conv1d_gpu_test : public ::testing::TestWithParam<paged_causal_conv1d_test_params> {
    tests::random_generator rg;

    struct paging_desc {
        std::vector<int32_t> subsequence_begins;
        std::vector<int32_t> block_indices;
        std::vector<int32_t> block_indices_begins;
        std::vector<int32_t> past_lens;
        std::vector<int32_t> cache_interval;
        int32_t num_blocks = 0;
    };

    template <typename T>
    static T to_data_type(float v) {
        if constexpr (std::is_same<T, ov::float16>::value) {
            return ov::float16(v);
        }
        return static_cast<T>(v);
    }

    template <typename T>
    void load_input(cldnn::memory::ptr mem, const std::vector<T>& input_data) {
        set_values(mem, input_data);
    }

    template <typename T>
    void load_padded_input(cldnn::memory::ptr mem, const std::vector<T>& input_data, int32_t tokens, int32_t hidden_size) {
        cldnn::mem_lock<T, mem_lock_type::write> data(mem, get_test_stream());
        std::fill(data.begin(), data.end(), T{});
        const auto& layout = mem->get_layout();
        for (int32_t token = 0; token < tokens; token++) {
            for (int32_t hidden = 0; hidden < hidden_size; hidden++) {
                const auto offset = layout.get_linear_offset(tensor(batch(token), feature(hidden), spatial(0, 0, 0, 0)));
                data[offset] = input_data[static_cast<size_t>(token) * hidden_size + hidden];
            }
        }
    }

    static std::vector<int32_t> make_seq_lens(const paged_causal_conv1d_test_params& p) {
        if (!p.seq_lens.empty()) {
            OPENVINO_ASSERT(static_cast<int32_t>(p.seq_lens.size()) == p.num_sequences, "seq_lens size must be equal to num_sequences");
            OPENVINO_ASSERT(std::accumulate(p.seq_lens.begin(), p.seq_lens.end(), 0) == p.tokens, "seq_lens must sum up to tokens");
            return p.seq_lens;
        }

        std::vector<int32_t> seq_lens;
        int32_t consumed_tokens = 0;
        for (int32_t seq = 0; seq < p.num_sequences; seq++) {
            const int32_t seq_tokens = (p.tokens - consumed_tokens) / (p.num_sequences - seq);
            seq_lens.push_back(seq_tokens);
            consumed_tokens += seq_tokens;
        }
        return seq_lens;
    }

    static paging_desc make_paging_desc(const paged_causal_conv1d_test_params& p) {
        OPENVINO_ASSERT(p.num_sequences > 0, "num_sequences must be positive");
        OPENVINO_ASSERT(p.tokens >= p.num_sequences, "tokens must be >= num_sequences");
        const auto seq_lens = make_seq_lens(p);

        paging_desc d;
        d.subsequence_begins.reserve(static_cast<size_t>(p.num_sequences + 1));
        d.block_indices_begins.reserve(static_cast<size_t>(p.num_sequences + 1));
        d.past_lens.reserve(static_cast<size_t>(p.num_sequences));
        d.cache_interval.reserve(static_cast<size_t>(p.num_sequences));

        d.subsequence_begins.push_back(0);
        d.block_indices_begins.push_back(0);

        int32_t consumed_tokens = 0;
        int32_t total_blocks = 0;
        for (int32_t seq = 0; seq < p.num_sequences; seq++) {
            const int32_t seq_tokens = seq_lens[seq];

            consumed_tokens += seq_tokens;
            d.subsequence_begins.push_back(consumed_tokens);

            const bool mixed = p.mode == paging_mode::mixed;
            const bool interval_aliased = p.mode == paging_mode::interval_aliased;
            const bool wide_interval = p.mode == paging_mode::wide_interval;
            if (p.mode == paging_mode::cache_interval || interval_aliased || wide_interval || (mixed && seq % 3 == 0)) {
                const int32_t seq_past_len = 1 + (seq % 3);
                const int32_t seq_interval = wide_interval ? 32 : 2 + (seq % 2);
                d.past_lens.push_back(seq_past_len);
                d.cache_interval.push_back(seq_interval);

                const int32_t prev_nums = seq_past_len % seq_interval;
                const int32_t total_cached = prev_nums + seq_tokens;
                const int32_t max_slot = 1 + (total_cached - 1) / seq_interval;
                const int32_t required_slots = 1 + std::max<int32_t>(1, max_slot);
                for (int32_t i = 0; i < required_slots; i++) {
                    d.block_indices.push_back(total_blocks + i);
                }
                if (interval_aliased && prev_nums != 0) {
                    d.block_indices[d.block_indices.size() - required_slots + 1] = total_blocks;
                }
                total_blocks += required_slots;
            } else {
                // Without cache_interval only the last token writes the state, into slot 1. The aliased layout reuses the read
                // row as slot 1; the other one has no slot 1, so the sequence gets zero outputs and keeps its state.
                d.past_lens.push_back(3 + seq);
                d.cache_interval.push_back(0);
                d.block_indices.push_back(total_blocks);
                if (p.mode == paging_mode::aliased_slot || seq % 3 == 1) {
                    d.block_indices.push_back(total_blocks);
                }
                total_blocks += 1;
            }
            d.block_indices_begins.push_back(static_cast<int32_t>(d.block_indices.size()));
        }

        d.num_blocks = total_blocks;
        return d;
    }

    template <typename T>
    static void run_reference(const std::vector<T>& input_embeds,
                              const std::vector<T>& conv_weight,
                              const std::vector<T>& conv_bias,
                              std::vector<T>& conv_state_table,
                              const std::vector<int32_t>& subsequence_begins,
                              const std::vector<int32_t>& block_indices,
                              const std::vector<int32_t>& block_indices_begins,
                              const std::vector<int32_t>& past_lens,
                              const std::vector<int32_t>& cache_interval,
                              int32_t hidden_size,
                              int32_t num_taps,
                              int32_t dilation,
                              std::vector<T>& output_embeds) {
        const int32_t window = (num_taps - 1) * dilation + 1;
        const int32_t token_count = static_cast<int32_t>(input_embeds.size()) / hidden_size;
        output_embeds.resize(static_cast<size_t>(token_count) * hidden_size);

        auto state_off = [hidden_size, window](int32_t block, int32_t h, int32_t k) {
            return (block * hidden_size + h) * window + k;
        };

        for (int32_t seq = 0; seq < static_cast<int32_t>(subsequence_begins.size()) - 1; seq++) {
            const int32_t token_begin = subsequence_begins[seq];
            const int32_t token_end = subsequence_begins[seq + 1];
            const int32_t blk_begin = block_indices_begins[seq];
            const int32_t blk_end = block_indices_begins[seq + 1];

            if (token_begin < 0 || token_end < token_begin || blk_end <= blk_begin) {
                continue;
            }

            const int32_t block_span = blk_end - blk_begin;
            if (block_span <= 1) {
                continue;
            }

            const int32_t seq_interval = cache_interval[seq];
            const int32_t prev_nums = (seq_interval > 0) ? (past_lens[seq] % seq_interval) : 0;
            const int32_t seq_tokens = token_end - token_begin;
            const int32_t read_physical_block = block_indices[blk_begin];

            for (int32_t h = 0; h < hidden_size; h++) {
                std::vector<float> state(static_cast<size_t>(window), 0.0f);
                for (int32_t k = 0; k < window; k++) {
                    state[k] = static_cast<float>(conv_state_table[state_off(read_physical_block, h, k)]);
                }

                const float bias_val = conv_bias.empty() ? 0.0f : static_cast<float>(conv_bias[h]);

                for (int32_t t = 0; t < seq_tokens; t++) {
                    for (int32_t k = 0; k + 1 < window; k++) {
                        state[k] = state[k + 1];
                    }

                    const int32_t token_idx = token_begin + t;
                    state[window - 1] = static_cast<float>(input_embeds[token_idx * hidden_size + h]);

                    float sum = bias_val;
                    const int32_t w_base = h * num_taps;
                    for (int32_t k = 0; k < num_taps; k++) {
                        sum = std::fma(state[k * dilation], static_cast<float>(conv_weight[w_base + k]), sum);
                    }

                    output_embeds[token_idx * hidden_size + h] = to_data_type<T>(sum);

                    const int32_t cached_tokens = prev_nums + (t + 1);
                    const bool interval_hit = (seq_interval > 0) && ((cached_tokens % seq_interval) == 0);
                    const bool is_last_token = (t == seq_tokens - 1);
                    if (interval_hit || is_last_token) {
                        const int32_t slot = (seq_interval > 0) ? (1 + (cached_tokens - 1) / seq_interval) : 1;
                        if (slot >= 1 && slot < block_span) {
                            const int32_t physical_block = block_indices[blk_begin + slot];
                            for (int32_t k = 0; k < window; k++) {
                                conv_state_table[state_off(physical_block, h, k)] = to_data_type<T>(state[k]);
                            }
                        }
                    }
                }
            }
        }
    }

    topology create_topology(layout input_data_layout,
                             layout state_data_layout,
                             layout weight_data_layout,
                             layout bias_data_layout,
                             layout subseq_data_layout,
                             layout block_idx_data_layout,
                             layout block_idx_begins_data_layout,
                             layout past_lens_data_layout,
                             layout cache_interval_data_layout,
                             data_types output_dt,
                             int32_t dilation = 1) {
        topology topo;

        topo.add(input_layout("input_embeds", input_data_layout));
        topo.add(input_layout("conv_state_table", state_data_layout));
        topo.add(input_layout("conv_weight", weight_data_layout));
        topo.add(input_layout("conv_bias", bias_data_layout));
        topo.add(input_layout("subsequence_begins", subseq_data_layout));
        topo.add(input_layout("block_indices", block_idx_data_layout));
        topo.add(input_layout("block_indices_begins", block_idx_begins_data_layout));
        topo.add(input_layout("past_lens", past_lens_data_layout));
        topo.add(input_layout("cache_interval", cache_interval_data_layout));

        paged_causal_conv1d prim("paged_causal_conv1d",
                                 {input_info("input_embeds"),
                                  input_info("conv_state_table"),
                                  input_info("conv_weight"),
                                  input_info("conv_bias"),
                                  input_info("subsequence_begins"),
                                  input_info("block_indices"),
                                  input_info("block_indices_begins"),
                                  input_info("past_lens"),
                                  input_info("cache_interval")});
        prim.dilation = static_cast<size_t>(dilation);
        topo.add(prim);

        topo.add(reorder("output", input_info("paged_causal_conv1d"), format::bfyx, output_dt));
        return topo;
    }

    std::tuple<cldnn::memory::ptr, cldnn::network::ptr> run_network(topology& topo,
                                                                    cldnn::memory::ptr input_mem,
                                                                    cldnn::memory::ptr state_mem,
                                                                    cldnn::memory::ptr weight_mem,
                                                                    cldnn::memory::ptr bias_mem,
                                                                    cldnn::memory::ptr subseq_mem,
                                                                    cldnn::memory::ptr block_idx_mem,
                                                                    cldnn::memory::ptr block_idx_begins_mem,
                                                                    cldnn::memory::ptr past_lens_mem,
                                                                    cldnn::memory::ptr cache_interval_mem,
                                                                    bool is_caching_test) {
        auto& engine = get_test_engine();

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);

        net->set_input_data("input_embeds", input_mem);
        net->set_input_data("conv_state_table", state_mem);
        net->set_input_data("conv_weight", weight_mem);
        net->set_input_data("conv_bias", bias_mem);
        net->set_input_data("subsequence_begins", subseq_mem);
        net->set_input_data("block_indices", block_idx_mem);
        net->set_input_data("block_indices_begins", block_idx_begins_mem);
        net->set_input_data("past_lens", past_lens_mem);
        net->set_input_data("cache_interval", cache_interval_mem);

        auto outputs = net->execute();
        auto output = outputs.at("output").get_memory();

        return std::make_tuple(output, net);
    }

    template <typename T>
    void execute_t(const paged_causal_conv1d_test_params& p, data_types data_type, float output_tolerance, float state_tolerance) {
        auto& engine = get_test_engine();

        const auto page = make_paging_desc(p);
        const int32_t window = (p.kernel_size - 1) * p.dilation + 1;

        const auto input_padding = p.padded_input ? padding({0, 3}, {0, 5}) : padding{};
        const layout input_layout({p.tokens, p.hidden_size}, data_type, format::bfyx, input_padding);
        const layout state_layout({page.num_blocks, p.hidden_size, window}, data_type, format::bfyx);
        const layout weight_layout({p.hidden_size, 1, p.kernel_size}, data_type, format::bfyx);
        const layout bias_layout({p.with_bias ? p.hidden_size : 0}, data_type, format::bfyx);

        const layout subseq_layout({static_cast<int32_t>(page.subsequence_begins.size())}, data_types::i32, format::bfyx);
        const layout block_idx_layout({static_cast<int32_t>(page.block_indices.size())}, data_types::i32, format::bfyx);
        const layout block_idx_begins_layout({static_cast<int32_t>(page.block_indices_begins.size())}, data_types::i32, format::bfyx);
        const layout past_lens_layout({static_cast<int32_t>(page.past_lens.size())}, data_types::i32, format::bfyx);
        const layout cache_interval_layout({static_cast<int32_t>(page.cache_interval.size())}, data_types::i32, format::bfyx);

        auto input_mem = engine.allocate_memory(input_layout);
        auto state_mem = engine.allocate_memory(state_layout);
        auto weight_mem = engine.allocate_memory(weight_layout);
        auto bias_mem = engine.allocate_memory(bias_layout);
        auto subseq_mem = engine.allocate_memory(subseq_layout);
        auto block_idx_mem = engine.allocate_memory(block_idx_layout);
        auto block_idx_begins_mem = engine.allocate_memory(block_idx_begins_layout);
        auto past_lens_mem = engine.allocate_memory(past_lens_layout);
        auto cache_interval_mem = engine.allocate_memory(cache_interval_layout);

        auto input_embeds = rg.generate_random_1d<T>(ov::shape_size(input_layout.get_shape()), -1.0f, 1.0f, 256);
        auto conv_state_table = rg.generate_random_1d<T>(ov::shape_size(state_layout.get_shape()), -1.0f, 1.0f, 256);
        auto conv_weight = rg.generate_random_1d<T>(ov::shape_size(weight_layout.get_shape()), -1.0f, 1.0f, 256);
        std::vector<T> conv_bias;
        if (p.with_bias) {
            conv_bias = rg.generate_random_1d<T>(ov::shape_size(bias_layout.get_shape()), -0.5f, 0.5f, 256);
        }

        auto ref_state = conv_state_table;
        std::vector<T> ref_output;
        run_reference(input_embeds,
                      conv_weight,
                      conv_bias,
                      ref_state,
                      page.subsequence_begins,
                      page.block_indices,
                      page.block_indices_begins,
                      page.past_lens,
                      page.cache_interval,
                      p.hidden_size,
                      p.kernel_size,
                      p.dilation,
                      ref_output);

        if (p.padded_input)
            load_padded_input(input_mem, input_embeds, p.tokens, p.hidden_size);
        else
            load_input(input_mem, input_embeds);
        load_input(state_mem, conv_state_table);
        load_input(weight_mem, conv_weight);
        if (!conv_bias.empty()) {
            load_input(bias_mem, conv_bias);
        }
        load_input(subseq_mem, page.subsequence_begins);
        load_input(block_idx_mem, page.block_indices);
        load_input(block_idx_begins_mem, page.block_indices_begins);
        load_input(past_lens_mem, page.past_lens);
        load_input(cache_interval_mem, page.cache_interval);

        auto topo = create_topology(input_layout,
                                    state_layout,
                                    weight_layout,
                                    bias_layout,
                                    subseq_layout,
                                    block_idx_layout,
                                    block_idx_begins_layout,
                                    past_lens_layout,
                                    cache_interval_layout,
                                    data_type,
                                    p.dilation);

        auto [out_mem, net] = run_network(topo,
                                          input_mem,
                                          state_mem,
                                          weight_mem,
                                          bias_mem,
                                          subseq_mem,
                                          block_idx_mem,
                                          block_idx_begins_mem,
                                          past_lens_mem,
                                          cache_interval_mem,
                                          p.is_caching_test);

        ASSERT_TRUE(out_mem != nullptr);
        ASSERT_EQ(out_mem->count(), ref_output.size());
        if (!p.is_caching_test) {
            const auto expected_impl = p.dilation == 1 ? ov::intel_gpu::ocl::PagedCausalConv1DOpt::get_type_info_static()
                                                       : ov::intel_gpu::ocl::PagedCausalConv1DRef::get_type_info_static();
            ASSERT_EQ(net->get_primitive("paged_causal_conv1d")->get_impl()->m_manager->get_type_info(), expected_impl);
        }

        {
            cldnn::mem_lock<T, mem_lock_type::read> out_data(out_mem, get_test_stream());
            for (size_t i = 0; i < ref_output.size(); i++) {
                ASSERT_NEAR(static_cast<float>(out_data[i]), static_cast<float>(ref_output[i]), output_tolerance) << " at index=" << i;
            }
        }

        ASSERT_EQ(state_mem->count(), ref_state.size());
        {
            cldnn::mem_lock<T, mem_lock_type::read> state_data(state_mem, get_test_stream());
            for (size_t i = 0; i < ref_state.size(); i++) {
                ASSERT_NEAR(static_cast<float>(state_data[i]), static_cast<float>(ref_state[i]), state_tolerance) << " at index=" << i;
            }
        }
    }

    void execute(const paged_causal_conv1d_test_params& p) {
        const auto cldnn_precision = cldnn::element_type_to_data_type(p.precision);

        if (p.precision == ov::element::f16) {
            execute_t<ov::float16>(p, cldnn_precision, 0.03f, 0.03f);
            return;
        }

        if (p.precision == ov::element::f32) {
            execute_t<float>(p, cldnn_precision, 1e-4f, 1e-4f);
            return;
        }

        FAIL() << "Unsupported precision for paged_causal_conv1d test";
    }

    static std::string PrintToStringParamName(const testing::TestParamInfo<paged_causal_conv1d_test_params>& info) {
        const auto& p = info.param;
        std::string mode_name;
        if (p.mode == paging_mode::aliased_slot) {
            mode_name = "_aliased_slot";
        } else if (p.mode == paging_mode::mixed) {
            mode_name = "_mixed_slots";
        } else if (p.mode == paging_mode::interval_aliased) {
            mode_name = "_interval_aliased_slot";
        } else if (p.mode == paging_mode::wide_interval) {
            mode_name = "_wide_interval";
        }
        return "paged_causal_conv1d_gpu_test_" + p.precision.to_string() + "_tokens_" + std::to_string(p.tokens) + "_seq_" + std::to_string(p.num_sequences) +
               "_hidden_" + std::to_string(p.hidden_size) + "_kernel_" + std::to_string(p.kernel_size) + (p.with_bias ? "_bias" : "_no_bias") +
               (p.is_caching_test ? "_cached" : "") + (p.padded_input ? "_padded_input" : "") + "_dilation_" + std::to_string(p.dilation) + mode_name +
               (p.seq_lens.empty() ? "" : "_uneven");
    }
};

TEST_P(paged_causal_conv1d_gpu_test, basic) {
    const auto p = GetParam();
    execute(p);
}

INSTANTIATE_TEST_SUITE_P(smoke_paged_causal_conv1d_gpu_test,
                         paged_causal_conv1d_gpu_test,
                         ::testing::Values(paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true},
                                           paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f16, true},
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true},
                                           paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f32, true},
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, false},
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, false},
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, true},
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, true},
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, false, true},
                                           // PLE scenario: num_taps=4, dilation=ngram_size=3 -> window=10.
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, false, 3},
                                           paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f16, true, false, false, 2},
                                           // Dilated conv combined with padded input and prefix-caching writes.
                                           paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, true, true, 3}),
                         paged_causal_conv1d_gpu_test::PrintToStringParamName);

// The opt kernel splits the flattened tokens into ranges of up to 16 tokens. These cases cover sequences that span many
// ranges (including cache_interval checkpoints after the first range), ranges that cross sequence boundaries, sequences
// shorter than kernel_size - 1, aliased read/write state slots (also with cache_interval checkpoints, where
// tokens_per_item < kernel_size - 1), and decode batches.
INSTANTIATE_TEST_SUITE_P(
    smoke_paged_causal_conv1d_gpu_test_token_ranges,
    paged_causal_conv1d_gpu_test,
    ::testing::Values(
        paged_causal_conv1d_test_params{1000, 1, 300, 7, ov::element::f16, true},
        paged_causal_conv1d_test_params{2100, 1, 64, 7, ov::element::f32, false},
        paged_causal_conv1d_test_params{1000, 7, 48, 4, ov::element::f16, true},
        paged_causal_conv1d_test_params{1024, 1, 512, 7, ov::element::f16, false, false, false, 1, paging_mode::aliased_slot},
        paged_causal_conv1d_test_params{64, 64, 300, 4, ov::element::f16, true, false, false, 1, paging_mode::aliased_slot},
        paged_causal_conv1d_test_params{720, 21, 32, 7, ov::element::f32, true, false, false, 1, paging_mode::aliased_slot, prefill_with_decode_lens(700, 20)},
        paged_causal_conv1d_test_params{847, 8, 32, 7, ov::element::f16, true, false, false, 1, paging_mode::mixed, {701, 128, 2, 1, 3, 5, 6, 1}},
        paged_causal_conv1d_test_params{847, 8, 32, 7, ov::element::f32, true, false, true, 1, paging_mode::mixed, {701, 128, 2, 1, 3, 5, 6, 1}},
        // tokens_per_item = 5 and 3, both below kernel_size - 1 = 6
        paged_causal_conv1d_test_params{600, 3, 32, 7, ov::element::f16, true, false, false, 1, paging_mode::interval_aliased},
        paged_causal_conv1d_test_params{300, 4, 48, 7, ov::element::f32, false, false, true, 1, paging_mode::interval_aliased, {3, 40, 1, 256}},
        // cache_interval (32) > max(tokens_per_item=16, kernel_size-1=6): first hit lt=30 > lt_end=16, exercising the
        // `first_hit >= lt_end` branch of the post-range checkpoint loop.
        paged_causal_conv1d_test_params{2100, 1, 64, 7, ov::element::f32, false, false, false, 1, paging_mode::wide_interval}),
    paged_causal_conv1d_gpu_test::PrintToStringParamName);

TEST(paged_causal_conv1d_gpu_single_seq, per_buffer_scalar_meta_only_reads_usm_host) {
    using ov::intel_gpu::ocl::extract_conv1d_seq0_meta;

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
    set_values<int32_t>(blk_idx_host, {8, 3, 6, 9});
    set_values<int32_t>(blk_beg_host, {1, 3});
    set_values<int32_t>(past_host, {21});
    set_values<int32_t>(cint_host, {4});

    const std::array<layout, 5> single_layouts = {two_i32, four_i32, two_i32, one_i32, one_i32};
    const auto all_host = extract_conv1d_seq0_meta({subseq_host, blk_idx_host, blk_beg_host, past_host, cint_host}, single_layouts);
    EXPECT_EQ(all_host.scalar_meta_mask, 31);
    EXPECT_EQ(all_host.seq0_token_begin, 0);
    EXPECT_EQ(all_host.seq0_token_end, 1);
    EXPECT_EQ(all_host.seq0_blk_begin, 1);
    EXPECT_EQ(all_host.seq0_blk_span, 2);
    EXPECT_EQ(all_host.seq0_read_blk, 3);
    EXPECT_EQ(all_host.seq0_write_blk, 6);
    EXPECT_EQ(all_host.seq0_past_len, 21);
    EXPECT_EQ(all_host.seq0_interval, 4);

    auto non_host_blk_idx = engine.supports_allocation(allocation_type::usm_device)
                                ? engine.allocate_memory(four_i32, allocation_type::usm_device)
                                : engine.allocate_memory(four_i32, allocation_type::cl_mem);
    auto non_host_blk_beg = engine.supports_allocation(allocation_type::usm_shared)
                                ? engine.allocate_memory(two_i32, allocation_type::usm_shared)
                                : non_host_blk_idx;
    auto non_host_cint = engine.supports_allocation(allocation_type::cl_mem)
                             ? engine.allocate_memory(one_i32, allocation_type::cl_mem)
                             : non_host_blk_idx;

    const auto mixed = extract_conv1d_seq0_meta({subseq_host, non_host_blk_idx, non_host_blk_beg, past_host, non_host_cint}, single_layouts);
    EXPECT_EQ(mixed.scalar_meta_mask, (1 << 0) | (1 << 3));
    EXPECT_EQ(mixed.seq0_token_begin, 0);
    EXPECT_EQ(mixed.seq0_token_end, 1);
    EXPECT_EQ(mixed.seq0_past_len, 21);

    auto subseq_multi = engine.allocate_memory(three_i32, allocation_type::usm_host);
    set_values<int32_t>(subseq_multi, {0, 1, 2});
    const std::array<layout, 5> multi_layouts = {three_i32, four_i32, three_i32, two_i32, two_i32};
    const auto multi_res = extract_conv1d_seq0_meta({subseq_multi, blk_idx_host, blk_beg_host, past_host, cint_host}, multi_layouts);
    EXPECT_EQ(multi_res.scalar_meta_mask, 0);
}

TEST(paged_causal_conv1d_gpu_single_seq, usm_host_multi_step_decode_and_prefill) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "fp16 is not supported on this device";
    }
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "usm_host is not supported on this device";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    constexpr int32_t hidden_size = 128;
    constexpr int32_t kernel_size = 4;
    constexpr int32_t num_blocks = 10;

    const layout dyn_in_layout({-1, hidden_size}, data_types::f16, format::bfyx);
    const layout dyn_state_layout({-1, hidden_size, kernel_size}, data_types::f16, format::bfyx);
    const layout weight_layout({hidden_size, 1, kernel_size}, data_types::f16, format::bfyx);
    const layout bias_layout({hidden_size}, data_types::f16, format::bfyx);
    const layout dyn_i32_1d({-1}, data_types::i32, format::bfyx);

    paged_causal_conv1d prim("paged_causal_conv1d",
                             {input_info("input_embeds"),
                              input_info("conv_state_table"),
                              input_info("conv_weight"),
                              input_info("conv_bias"),
                              input_info("subsequence_begins"),
                              input_info("block_indices"),
                              input_info("block_indices_begins"),
                              input_info("past_lens"),
                              input_info("cache_interval")});
    prim.dilation = 1;

    topology topo(input_layout("input_embeds", dyn_in_layout),
                  input_layout("conv_state_table", dyn_state_layout),
                  input_layout("conv_weight", weight_layout),
                  input_layout("conv_bias", bias_layout),
                  input_layout("subsequence_begins", dyn_i32_1d),
                  input_layout("block_indices", dyn_i32_1d),
                  input_layout("block_indices_begins", dyn_i32_1d),
                  input_layout("past_lens", dyn_i32_1d),
                  input_layout("cache_interval", dyn_i32_1d),
                  prim);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::hint::enable_kernels_reuse(true));
    auto prog = program::build_program(engine, topo, config);
    auto net = network::allocate_network(engine, prog);
    auto net_secondary = network::allocate_network(engine, prog);

    auto state_mem = engine.allocate_memory(layout({num_blocks, hidden_size, kernel_size}, data_types::f16, format::bfyx));
    auto weight_mem = engine.allocate_memory(weight_layout);
    auto bias_mem = engine.allocate_memory(bias_layout);

    auto ref_state = rg.generate_random_1d<ov::float16>(state_mem->count(), -1.0f, 1.0f, 256);
    auto conv_weight = rg.generate_random_1d<ov::float16>(weight_mem->count(), -1.0f, 1.0f, 256);
    auto conv_bias = rg.generate_random_1d<ov::float16>(bias_mem->count(), -0.5f, 0.5f, 256);
    set_values(state_mem, ref_state);
    set_values(weight_mem, conv_weight);
    set_values(bias_mem, conv_bias);

    // Phase 1: K=4 prefill (T=64) with usm_host metadata and checkpointing.
    {
        constexpr int32_t prefill_tokens = 64;
        auto in_pre_mem = engine.allocate_memory(layout({prefill_tokens, hidden_size}, data_types::f16, format::bfyx));
        auto in_pre = rg.generate_random_1d<ov::float16>(in_pre_mem->count(), -1.0f, 1.0f, 256);
        set_values(in_pre_mem, in_pre);

        auto subseq_pre = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto blk_idx_pre = engine.allocate_memory(layout({5}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto blk_beg_pre = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto past_pre = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);
        auto cint_pre = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);

        std::vector<int32_t> subseq_begins = {0, prefill_tokens};
        std::vector<int32_t> blk_indices = {0, 1, 2, 3, 4};
        std::vector<int32_t> blk_begins = {0, 5};
        std::vector<int32_t> past_lens = {0};
        std::vector<int32_t> cache_interval = {16};

        set_values(subseq_pre, subseq_begins);
        set_values(blk_idx_pre, blk_indices);
        set_values(blk_beg_pre, blk_begins);
        set_values(past_pre, past_lens);
        set_values(cint_pre, cache_interval);

        net->set_input_data("input_embeds", in_pre_mem);
        net->set_input_data("conv_state_table", state_mem);
        net->set_input_data("conv_weight", weight_mem);
        net->set_input_data("conv_bias", bias_mem);
        net->set_input_data("subsequence_begins", subseq_pre);
        net->set_input_data("block_indices", blk_idx_pre);
        net->set_input_data("block_indices_begins", blk_beg_pre);
        net->set_input_data("past_lens", past_pre);
        net->set_input_data("cache_interval", cint_pre);

        auto out_mem = net->execute().at("paged_causal_conv1d").get_memory();

        std::vector<ov::float16> ref_out;
        paged_causal_conv1d_gpu_test::run_reference(in_pre,
                                                    conv_weight,
                                                    conv_bias,
                                                    ref_state,
                                                    subseq_begins,
                                                    blk_indices,
                                                    blk_begins,
                                                    past_lens,
                                                    cache_interval,
                                                    hidden_size,
                                                    kernel_size,
                                                    1,
                                                    ref_out);

        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mem, net->get_stream());
        for (size_t i = 0; i < ref_out.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(out_lock[i]), static_cast<float>(ref_out[i]), 0.03f) << "prefill i=" << i;
        }
    }

    // Phase 2: Multi-step T=1 decode with in-place usm_host metadata mutation (no set_input_data / no shape change),
    // interleaved with a secondary stream network sharing the same program with enable_kernels_reuse(true).
    auto in_dec_mem = engine.allocate_memory(layout({1, hidden_size}, data_types::f16, format::bfyx));
    auto subseq_dec = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto blk_idx_dec = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto blk_beg_dec = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto past_dec = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto cint_dec = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);

    set_values<int32_t>(subseq_dec, {0, 1});
    set_values<int32_t>(blk_idx_dec, {4, 5});
    set_values<int32_t>(blk_beg_dec, {0, 2});
    set_values<int32_t>(past_dec, {64});
    set_values<int32_t>(cint_dec, {4});

    net->set_input_data("input_embeds", in_dec_mem);
    net->set_input_data("conv_state_table", state_mem);
    net->set_input_data("conv_weight", weight_mem);
    net->set_input_data("conv_bias", bias_mem);
    net->set_input_data("subsequence_begins", subseq_dec);
    net->set_input_data("block_indices", blk_idx_dec);
    net->set_input_data("block_indices_begins", blk_beg_dec);
    net->set_input_data("past_lens", past_dec);
    net->set_input_data("cache_interval", cint_dec);

    auto state_mem_s1 = engine.allocate_memory(layout({num_blocks, hidden_size, kernel_size}, data_types::f16, format::bfyx));
    auto ref_state_s1 = rg.generate_random_1d<ov::float16>(state_mem_s1->count(), -1.0f, 1.0f, 256);
    set_values(state_mem_s1, ref_state_s1);
    auto in_dec_s1 = engine.allocate_memory(layout({1, hidden_size}, data_types::f16, format::bfyx));
    auto subseq_s1 = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto blk_idx_s1 = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto blk_beg_s1 = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto past_s1 = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);
    auto cint_s1 = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx), allocation_type::usm_host);
    set_values<int32_t>(subseq_s1, {0, 1});
    set_values<int32_t>(blk_idx_s1, {1, 2});
    set_values<int32_t>(blk_beg_s1, {0, 2});
    set_values<int32_t>(past_s1, {12});
    set_values<int32_t>(cint_s1, {4});

    net_secondary->set_input_data("input_embeds", in_dec_s1);
    net_secondary->set_input_data("conv_state_table", state_mem_s1);
    net_secondary->set_input_data("conv_weight", weight_mem);
    net_secondary->set_input_data("conv_bias", bias_mem);
    net_secondary->set_input_data("subsequence_begins", subseq_s1);
    net_secondary->set_input_data("block_indices", blk_idx_s1);
    net_secondary->set_input_data("block_indices_begins", blk_beg_s1);
    net_secondary->set_input_data("past_lens", past_s1);
    net_secondary->set_input_data("cache_interval", cint_s1);

    for (int32_t step = 0; step < 4; ++step) {
        auto in_step = rg.generate_random_1d<ov::float16>(hidden_size, -1.0f, 1.0f, 256);
        auto in_step_s1 = rg.generate_random_1d<ov::float16>(hidden_size, -1.0f, 1.0f, 256);
        {
            cldnn::mem_lock<ov::float16, mem_lock_type::write> lk0(in_dec_mem, net->get_stream());
            std::copy(in_step.begin(), in_step.end(), lk0.begin());
            cldnn::mem_lock<ov::float16, mem_lock_type::write> lk1(in_dec_s1, net_secondary->get_stream());
            std::copy(in_step_s1.begin(), in_step_s1.end(), lk1.begin());
        }

        auto* blk_ptr = static_cast<int32_t*>(blk_idx_dec->buffer_ptr());
        auto* past_ptr = static_cast<int32_t*>(past_dec->buffer_ptr());
        blk_ptr[0] = 4 + step;
        blk_ptr[1] = 5 + step;
        past_ptr[0] = 64 + step;

        auto* blk_ptr_s1 = static_cast<int32_t*>(blk_idx_s1->buffer_ptr());
        auto* past_ptr_s1 = static_cast<int32_t*>(past_s1->buffer_ptr());
        blk_ptr_s1[0] = 1 + step;
        blk_ptr_s1[1] = 2 + step;
        past_ptr_s1[0] = 12 + step;

        auto out_mem = net->execute().at("paged_causal_conv1d").get_memory();
        auto out_mem_s1 = net_secondary->execute().at("paged_causal_conv1d").get_memory();

        std::vector<ov::float16> ref_out;
        paged_causal_conv1d_gpu_test::run_reference(in_step,
                                                    conv_weight,
                                                    conv_bias,
                                                    ref_state,
                                                    {0, 1},
                                                    {4 + step, 5 + step},
                                                    {0, 2},
                                                    {64 + step},
                                                    {4},
                                                    hidden_size,
                                                    kernel_size,
                                                    1,
                                                    ref_out);

        std::vector<ov::float16> ref_out_s1;
        paged_causal_conv1d_gpu_test::run_reference(in_step_s1,
                                                    conv_weight,
                                                    conv_bias,
                                                    ref_state_s1,
                                                    {0, 1},
                                                    {1 + step, 2 + step},
                                                    {0, 2},
                                                    {12 + step},
                                                    {4},
                                                    hidden_size,
                                                    kernel_size,
                                                    1,
                                                    ref_out_s1);

        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mem, net->get_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock_s1(out_mem_s1, net_secondary->get_stream());
        for (size_t i = 0; i < ref_out.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(out_lock[i]), static_cast<float>(ref_out[i]), 0.03f) << "step=" << step << " i=" << i;
            ASSERT_NEAR(static_cast<float>(out_lock_s1[i]), static_cast<float>(ref_out_s1[i]), 0.03f) << "s1 step=" << step << " i=" << i;
        }
    }

    cldnn::mem_lock<ov::float16, mem_lock_type::read> state_lock(state_mem, net->get_stream());
    for (size_t i = 0; i < ref_state.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(state_lock[i]), static_cast<float>(ref_state[i]), 0.03f) << "state i=" << i;
    }
}

TEST(paged_causal_conv1d_gpu_single_seq, fused_swish_through_unsqueeze_reshape) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "fp16 is not supported on this device";
    }
    tests::random_generator rg(GET_SUITE_NAME);

    constexpr int32_t hidden_size = 256;
    constexpr int32_t kernel_size = 4;
    const bool use_usm_host = engine.supports_allocation(allocation_type::usm_host);
    auto alloc_host_meta = [&](const layout& l) {
        return use_usm_host ? engine.allocate_memory(l, allocation_type::usm_host) : engine.allocate_memory(l);
    };

    const layout dyn_in_layout({-1, hidden_size}, data_types::f16, format::bfyx);
    const layout dyn_state_layout({-1, hidden_size, kernel_size}, data_types::f16, format::bfyx);
    const layout weight_layout({hidden_size, 1, kernel_size}, data_types::f16, format::bfyx);
    const layout bias_layout({hidden_size}, data_types::f16, format::bfyx);
    const layout dyn_i32_1d({-1}, data_types::i32, format::bfyx);

    paged_causal_conv1d prim("paged_causal_conv1d",
                             {input_info("input_embeds"),
                              input_info("conv_state_table"),
                              input_info("conv_weight"),
                              input_info("conv_bias"),
                              input_info("subsequence_begins"),
                              input_info("block_indices"),
                              input_info("block_indices_begins"),
                              input_info("past_lens"),
                              input_info("cache_interval")});
    prim.dilation = 1;

    topology topo(input_layout("input_embeds", dyn_in_layout),
                  input_layout("conv_state_table", dyn_state_layout),
                  input_layout("conv_weight", weight_layout),
                  input_layout("conv_bias", bias_layout),
                  input_layout("subsequence_begins", dyn_i32_1d),
                  input_layout("block_indices", dyn_i32_1d),
                  input_layout("block_indices_begins", dyn_i32_1d),
                  input_layout("past_lens", dyn_i32_1d),
                  input_layout("cache_interval", dyn_i32_1d),
                  prim,
                  reshape("rsh_unsqueeze",
                          input_info("paged_causal_conv1d"),
                          false,
                          {-1, hidden_size, 1},
                          ov::PartialShape{-1, hidden_size, 1}),
                  activation("silu", input_info("rsh_unsqueeze"), activation_func::swish, {1.0f, 0.0f}),
                  reshape("rsh_out",
                          input_info("silu"),
                          false,
                          {-1, 1, hidden_size},
                          ov::PartialShape{-1, 1, hidden_size}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);

    const auto conv_inst = net->get_primitive("paged_causal_conv1d");
    ASSERT_NE(conv_inst, nullptr);
    ASSERT_TRUE(conv_inst->get_node().has_fused_primitives());
    ASSERT_EQ(conv_inst->get_impl()->m_manager->get_type_info(), ov::intel_gpu::ocl::PagedCausalConv1DOpt::get_type_info_static());

    auto state_mem = engine.allocate_memory(layout({6, hidden_size, kernel_size}, data_types::f16, format::bfyx));
    auto weight_mem = engine.allocate_memory(weight_layout);
    auto bias_mem = engine.allocate_memory(bias_layout);

    auto ref_state = rg.generate_random_1d<ov::float16>(state_mem->count(), -1.0f, 1.0f, 256);
    auto conv_weight = rg.generate_random_1d<ov::float16>(weight_mem->count(), -1.0f, 1.0f, 256);
    auto conv_bias = rg.generate_random_1d<ov::float16>(bias_mem->count(), -0.5f, 0.5f, 256);
    set_values(state_mem, ref_state);
    set_values(weight_mem, conv_weight);
    set_values(bias_mem, conv_bias);

    // Exercises GenAI mixed mode (ONLY subsequence_begins is usm_host, others are device memory)
    // across vec4 prefill (tokens=256), scalar prefill (tokens=48), and T=1 fast decode (tokens=1).
    int32_t cur_past = 0;
    int32_t cur_blk = 0;
    for (int32_t tokens : {256, 48, 1}) {
        const int32_t rd_blk = cur_blk;
        const int32_t wr_blk = cur_blk + 1;
        cur_blk++;
        auto in_mem = engine.allocate_memory(layout({tokens, hidden_size}, data_types::f16, format::bfyx));
        auto in_vec = rg.generate_random_1d<ov::float16>(in_mem->count(), -1.0f, 1.0f, 256);
        set_values(in_mem, in_vec);

        auto subseq_mem = alloc_host_meta(layout({2}, data_types::i32, format::bfyx));
        auto blk_idx_mem = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx));
        auto blk_beg_mem = engine.allocate_memory(layout({2}, data_types::i32, format::bfyx));
        auto past_mem = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx));
        auto cint_mem = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx));

        set_values<int32_t>(subseq_mem, {0, tokens});
        set_values<int32_t>(blk_idx_mem, {rd_blk, wr_blk});
        set_values<int32_t>(blk_beg_mem, {0, 2});
        set_values<int32_t>(past_mem, {cur_past});
        set_values<int32_t>(cint_mem, {0});

        net->set_input_data("input_embeds", in_mem);
        net->set_input_data("conv_state_table", state_mem);
        net->set_input_data("conv_weight", weight_mem);
        net->set_input_data("conv_bias", bias_mem);
        net->set_input_data("subsequence_begins", subseq_mem);
        net->set_input_data("block_indices", blk_idx_mem);
        net->set_input_data("block_indices_begins", blk_beg_mem);
        net->set_input_data("past_lens", past_mem);
        net->set_input_data("cache_interval", cint_mem);

        auto out_mem = net->execute().at("rsh_out").get_memory();

        std::vector<ov::float16> ref_conv;
        paged_causal_conv1d_gpu_test::run_reference(in_vec,
                                                    conv_weight,
                                                    conv_bias,
                                                    ref_state,
                                                    {0, tokens},
                                                    {rd_blk, wr_blk},
                                                    {0, 2},
                                                    {cur_past},
                                                    {0},
                                                    hidden_size,
                                                    kernel_size,
                                                    1,
                                                    ref_conv);
        cur_past += tokens;

        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_lock(out_mem, get_test_stream());
        ASSERT_EQ(out_mem->get_layout().count(), ref_conv.size());
        for (size_t i = 0; i < ref_conv.size(); ++i) {
            const float x = static_cast<float>(ref_conv[i]);
            const float expected = x / (1.0f + std::exp(-x));
            ASSERT_NEAR(static_cast<float>(out_lock[i]), expected, 0.03f) << "tokens=" << tokens << " i=" << i;
        }
    }
}

}  // namespace
