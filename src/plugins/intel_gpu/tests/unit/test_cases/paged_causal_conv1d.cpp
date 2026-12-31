// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/paged_causal_conv1d.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <limits>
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
    // Sequence with block_span > 1 and read_physical_block == -1, exercising the invalid-block zero-fill path
    negative_read_block,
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
    bool is_dynamic = false;
    activation_func fused_act = activation_func::none;
    activation_additional_params act_params = {0.0f, 0.0f};
};

std::vector<int32_t> prefill_with_decode_lens(int32_t prefill_tokens, int32_t decode_sequences) {
    std::vector<int32_t> seq_lens(static_cast<size_t>(decode_sequences) + 1, 1);
    seq_lens[0] = prefill_tokens;
    return seq_lens;
}

struct paged_causal_conv1d_test_base : public ::testing::Test {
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
            const bool negative_read_block = p.mode == paging_mode::negative_read_block;
            if (negative_read_block && (p.num_sequences == 1 || seq % 2 == 1)) {
                d.past_lens.push_back(2 + seq);
                d.cache_interval.push_back(0);
                d.block_indices.push_back(-1);
                d.block_indices.push_back(total_blocks);
                total_blocks += 1;
            } else if (p.mode == paging_mode::cache_interval || interval_aliased || wide_interval || (mixed && seq % 3 == 0) ||
                       (negative_read_block && seq % 2 == 0)) {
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

    static float apply_activation_ref(float x, activation_func func, activation_additional_params params) {
        switch (func) {
        case activation_func::none:
            return x;
        case activation_func::swish:
            return x / (1.0f + std::exp(-params.a * x));
        case activation_func::logistic:
            return 1.0f / (1.0f + std::exp(-x));
        case activation_func::clamp:
            return std::max(params.a, std::min(params.b, x));
        case activation_func::softsign:
            return x / (1.0f + std::abs(x));
        default:
            OPENVINO_THROW("Unsupported activation_func in paged_causal_conv1d reference");
        }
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
                              std::vector<T>& output_embeds,
                              activation_func fused_act = activation_func::none,
                              activation_additional_params act_params = {0.0f, 0.0f}) {
        const int32_t window = (num_taps - 1) * dilation + 1;
        const int32_t token_count = static_cast<int32_t>(input_embeds.size()) / hidden_size;
        const int32_t num_blocks = static_cast<int32_t>(conv_state_table.size()) / (hidden_size * window);
        output_embeds.assign(static_cast<size_t>(token_count) * hidden_size, to_data_type<T>(0.0f));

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
            if (read_physical_block < 0 || read_physical_block >= num_blocks) {
                continue;
            }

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

        if (fused_act != activation_func::none) {
            for (auto& v : output_embeds) {
                v = to_data_type<T>(apply_activation_ref(static_cast<float>(v), fused_act, act_params));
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
                             int32_t dilation = 1,
                             activation_func fused_act = activation_func::none,
                             activation_additional_params act_params = {0.0f, 0.0f},
                             bool add_extra_conv_user = false) {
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

        if (fused_act != activation_func::none) {
            topo.add(activation("conv_act", input_info("paged_causal_conv1d"), fused_act, act_params));
            topo.add(reorder("output", input_info("conv_act"), format::bfyx, output_dt));
            if (add_extra_conv_user) {
                topo.add(reorder("raw_output", input_info("paged_causal_conv1d"), format::bfyx, output_dt));
            }
        } else {
            topo.add(reorder("output", input_info("paged_causal_conv1d"), format::bfyx, output_dt));
        }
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
                                                                    bool is_caching_test,
                                                                    bool optimize_data = false) {
        auto& engine = get_test_engine();

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (optimize_data) {
            config.set_property(ov::intel_gpu::optimize_data(true));
        }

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

    static size_t count_executed_by_type(const cldnn::network& net,
                                         const std::map<primitive_id, event::ptr>& executed,
                                         primitive_type_id type_id) {
        size_t count = 0;
        for (const auto& [id, _] : executed) {
            auto prim = net.get_primitive(id);
            if (prim && prim->type() == type_id) {
                count++;
            }
        }
        return count;
    }

    static primitive_id find_executed_conv_id(const cldnn::network& net, const std::map<primitive_id, event::ptr>& executed) {
        if (executed.count("paged_causal_conv1d") != 0u) {
            auto prim = net.get_primitive("paged_causal_conv1d");
            if (prim && prim->type() == paged_causal_conv1d::type_id()) {
                return "paged_causal_conv1d";
            }
        }
        // Static optimize_data removes the no-op output reorder and renames the fused conv node to "output".
        for (const auto& [id, _] : executed) {
            auto prim = net.get_primitive(id);
            if (prim && prim->type() == paged_causal_conv1d::type_id()) {
                return id;
            }
        }
        return "";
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
                      ref_output,
                      p.fused_act,
                      p.act_params);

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

        const layout topo_input_layout =
            p.is_dynamic ? layout(ov::PartialShape{ov::Dimension::dynamic(), p.hidden_size}, data_type, format::bfyx, input_padding) : input_layout;
        const layout topo_state_layout =
            p.is_dynamic ? layout(ov::PartialShape{ov::Dimension::dynamic(), p.hidden_size, window}, data_type, format::bfyx) : state_layout;
        const layout topo_subseq_layout =
            p.is_dynamic ? layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx) : subseq_layout;
        const layout topo_block_idx_layout =
            p.is_dynamic ? layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx) : block_idx_layout;
        const layout topo_block_idx_begins_layout =
            p.is_dynamic ? layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx) : block_idx_begins_layout;
        const layout topo_past_lens_layout =
            p.is_dynamic ? layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx) : past_lens_layout;
        const layout topo_cache_interval_layout =
            p.is_dynamic ? layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx) : cache_interval_layout;

        auto topo = create_topology(topo_input_layout,
                                    topo_state_layout,
                                    weight_layout,
                                    bias_layout,
                                    topo_subseq_layout,
                                    topo_block_idx_layout,
                                    topo_block_idx_begins_layout,
                                    topo_past_lens_layout,
                                    topo_cache_interval_layout,
                                    data_type,
                                    p.dilation,
                                    p.fused_act,
                                    p.act_params);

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
                                          p.is_caching_test,
                                          p.fused_act != activation_func::none);

        ASSERT_TRUE(out_mem != nullptr);
        ASSERT_EQ(out_mem->count(), ref_output.size());
        const auto executed = net->get_executed_primitives();
        const auto conv_id = find_executed_conv_id(*net, executed);
        ASSERT_FALSE(conv_id.empty());
        ASSERT_EQ(count_executed_by_type(*net, executed, paged_causal_conv1d::type_id()), 1u);
        if (!p.is_caching_test) {
            const auto expected_impl = p.dilation == 1 ? ov::intel_gpu::ocl::PagedCausalConv1DOpt::get_type_info_static()
                                                       : ov::intel_gpu::ocl::PagedCausalConv1DRef::get_type_info_static();
            ASSERT_EQ(net->get_primitive(conv_id)->get_impl()->m_manager->get_type_info(), expected_impl);
        }
        ASSERT_TRUE(net->get_primitive(conv_id)->get_impl()->supports_replay());
        if (p.fused_act != activation_func::none) {
            ASSERT_EQ(executed.count("conv_act"), 0u);
            ASSERT_EQ(count_executed_by_type(*net, executed, activation::type_id()), 0u);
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
        } else if (p.mode == paging_mode::negative_read_block) {
            mode_name = "_negative_read_block";
        }
        std::string act_name;
        if (p.fused_act == activation_func::swish) {
            act_name = p.act_params.a == 1.0f ? "_swish" : "_swish_beta" + std::to_string(static_cast<int>(std::round(p.act_params.a * 10.0f)));
        } else if (p.fused_act == activation_func::logistic) {
            act_name = "_sigmoid";
        } else if (p.fused_act == activation_func::clamp) {
            act_name = "_clamp";
        } else if (p.fused_act == activation_func::softsign) {
            act_name = "_softsign";
        }
        return "paged_causal_conv1d_gpu_test_" + p.precision.to_string() + "_tokens_" + std::to_string(p.tokens) + "_seq_" + std::to_string(p.num_sequences) +
               "_hidden_" + std::to_string(p.hidden_size) + "_kernel_" + std::to_string(p.kernel_size) + (p.with_bias ? "_bias" : "_no_bias") +
               (p.is_dynamic ? "_dynamic" : "") + act_name + (p.is_caching_test ? "_cached" : "") + (p.padded_input ? "_padded_input" : "") + "_dilation_" +
               std::to_string(p.dilation) + mode_name + (p.seq_lens.empty() ? "" : "_uneven");
    }
};

struct paged_causal_conv1d_gpu_test : public paged_causal_conv1d_test_base, public ::testing::WithParamInterface<paged_causal_conv1d_test_params> {};

TEST_P(paged_causal_conv1d_gpu_test, basic) {
    const auto& p = GetParam();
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

INSTANTIATE_TEST_SUITE_P(
    smoke_paged_causal_conv1d_gpu_test_fused_activation,
    paged_causal_conv1d_gpu_test,
    ::testing::Values(
        // Swish (SiLU, beta = 1.0): decode, prefill, chunked checkpoints, opt & ref, static & dynamic, cached.
        paged_causal_conv1d_test_params{1, 1, 32, 4, ov::element::f16, true, false, false, 1, paging_mode::aliased_slot, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{1, 1, 32, 4, ov::element::f32, true, false, false, 1, paging_mode::aliased_slot, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{4, 4, 48, 4, ov::element::f16, true, false, false, 1, paging_mode::aliased_slot, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f16, true, false, false, 1, paging_mode::cache_interval, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f32, false, false, false, 1, paging_mode::cache_interval, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{64, 2, 32, 4, ov::element::f16, true, false, true, 1, paging_mode::wide_interval, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f16, true, false, false, 2, paging_mode::cache_interval, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, false, 3, paging_mode::cache_interval, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f16, true, false, false, 1, paging_mode::cache_interval, {}, true, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{4, 4, 32, 4, ov::element::f32, true, false, false, 1, paging_mode::aliased_slot, {}, true, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, false, false, 3, paging_mode::cache_interval, {}, true, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, false, 3, paging_mode::cache_interval, {}, true, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, true, false, 1, paging_mode::cache_interval, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, true, false, 1, paging_mode::cache_interval, {}, true, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, true, false, 3, paging_mode::cache_interval, {}, false, activation_func::swish, {1.0f, 0.0f}},
        paged_causal_conv1d_test_params{12, 3, 32, 5, ov::element::f16, true, true, false, 2, paging_mode::cache_interval, {}, true, activation_func::swish, {1.0f, 0.0f}},
        // Sigmoid (logistic, f(0) == 0.5 != 0): verifies zero-fill paths (read_physical_block < 0 and block_span <= 1).
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, false, false, 1, paging_mode::negative_read_block, {}, false, activation_func::logistic, {0.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, false, 1, paging_mode::negative_read_block, {}, false, activation_func::logistic, {0.0f, 0.0f}},
        paged_causal_conv1d_test_params{12, 3, 16, 4, ov::element::f16, true, false, false, 1, paging_mode::mixed, {}, false, activation_func::logistic, {0.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, false, 3, paging_mode::negative_read_block, {}, false, activation_func::logistic, {0.0f, 0.0f}},
        paged_causal_conv1d_test_params{12, 3, 16, 4, ov::element::f16, true, false, false, 2, paging_mode::mixed, {}, false, activation_func::logistic, {0.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, false, false, 1, paging_mode::negative_read_block, {}, true, activation_func::logistic, {0.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, true, false, 1, paging_mode::negative_read_block, {}, false, activation_func::logistic, {0.0f, 0.0f}},
        // Non-unit swish beta, two-parameter clamp, and softsign (regression for ocl_v2 fabs codegen).
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, false, false, 1, paging_mode::cache_interval, {}, false, activation_func::swish, {2.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, true, false, 3, paging_mode::cache_interval, {}, true, activation_func::swish, {2.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, false, false, 1, paging_mode::cache_interval, {}, false, activation_func::clamp, {-0.5f, 0.75f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, false, 3, paging_mode::cache_interval, {}, true, activation_func::clamp, {-0.5f, 0.75f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f16, true, false, false, 1, paging_mode::cache_interval, {}, false, activation_func::softsign, {0.0f, 0.0f}},
        paged_causal_conv1d_test_params{8, 2, 16, 4, ov::element::f32, true, false, false, 3, paging_mode::cache_interval, {}, false, activation_func::softsign, {0.0f, 0.0f}}),
    paged_causal_conv1d_gpu_test::PrintToStringParamName);

class paged_causal_conv1d_fused_activation_test : public paged_causal_conv1d_test_base {
protected:
    template <typename T>
    void verify_fused_vs_unfused(int32_t dilation, activation_func act, activation_additional_params act_params, float tol) {
        auto& engine = get_test_engine();
        const data_types dt = std::is_same<T, ov::float16>::value ? data_types::f16 : data_types::f32;
        const paged_causal_conv1d_test_params p{10,
                                                2,
                                                32,
                                                4,
                                                std::is_same<T, ov::float16>::value ? ov::element::f16 : ov::element::f32,
                                                true,
                                                false,
                                                false,
                                                dilation,
                                                paging_mode::negative_read_block,
                                                {},
                                                false,
                                                act,
                                                act_params};
        const auto page = make_paging_desc(p);
        const int32_t window = (p.kernel_size - 1) * p.dilation + 1;

        const layout input_l({p.tokens, p.hidden_size}, dt, format::bfyx);
        const layout state_l({page.num_blocks, p.hidden_size, window}, dt, format::bfyx);
        const layout weight_l({p.hidden_size, 1, p.kernel_size}, dt, format::bfyx);
        const layout bias_l({p.hidden_size}, dt, format::bfyx);
        const layout subseq_l({static_cast<int32_t>(page.subsequence_begins.size())}, data_types::i32, format::bfyx);
        const layout block_idx_l({static_cast<int32_t>(page.block_indices.size())}, data_types::i32, format::bfyx);
        const layout block_idx_begins_l({static_cast<int32_t>(page.block_indices_begins.size())}, data_types::i32, format::bfyx);
        const layout past_lens_l({static_cast<int32_t>(page.past_lens.size())}, data_types::i32, format::bfyx);
        const layout cache_interval_l({static_cast<int32_t>(page.cache_interval.size())}, data_types::i32, format::bfyx);

        auto input_embeds = rg.generate_random_1d<T>(ov::shape_size(input_l.get_shape()), -1.5f, 1.5f, 256);
        auto init_state = rg.generate_random_1d<T>(ov::shape_size(state_l.get_shape()), -1.0f, 1.0f, 256);
        auto conv_weight = rg.generate_random_1d<T>(ov::shape_size(weight_l.get_shape()), -1.0f, 1.0f, 256);
        auto conv_bias = rg.generate_random_1d<T>(ov::shape_size(bias_l.get_shape()), -0.5f, 0.5f, 256);

        auto input_mem = engine.allocate_memory(input_l);
        auto weight_mem = engine.allocate_memory(weight_l);
        auto bias_mem = engine.allocate_memory(bias_l);
        auto subseq_mem = engine.allocate_memory(subseq_l);
        auto block_idx_mem = engine.allocate_memory(block_idx_l);
        auto block_idx_begins_mem = engine.allocate_memory(block_idx_begins_l);
        auto past_lens_mem = engine.allocate_memory(past_lens_l);
        auto cache_interval_mem = engine.allocate_memory(cache_interval_l);
        load_input(input_mem, input_embeds);
        load_input(weight_mem, conv_weight);
        load_input(bias_mem, conv_bias);
        load_input(subseq_mem, page.subsequence_begins);
        load_input(block_idx_mem, page.block_indices);
        load_input(block_idx_begins_mem, page.block_indices_begins);
        load_input(past_lens_mem, page.past_lens);
        load_input(cache_interval_mem, page.cache_interval);

        auto fused_state_mem = engine.allocate_memory(state_l);
        auto unfused_state_mem = engine.allocate_memory(state_l);
        load_input(fused_state_mem, init_state);
        load_input(unfused_state_mem, init_state);

        auto fused_topo = create_topology(input_l, state_l, weight_l, bias_l, subseq_l, block_idx_l, block_idx_begins_l, past_lens_l, cache_interval_l, dt, dilation, act, act_params, false);
        auto unfused_topo = create_topology(input_l, state_l, weight_l, bias_l, subseq_l, block_idx_l, block_idx_begins_l, past_lens_l, cache_interval_l, dt, dilation, act, act_params, true);

        auto [fused_out, fused_net] = run_network(fused_topo, input_mem, fused_state_mem, weight_mem, bias_mem, subseq_mem, block_idx_mem, block_idx_begins_mem, past_lens_mem, cache_interval_mem, false, true);
        auto [unfused_out, unfused_net] = run_network(unfused_topo, input_mem, unfused_state_mem, weight_mem, bias_mem, subseq_mem, block_idx_mem, block_idx_begins_mem, past_lens_mem, cache_interval_mem, false, true);

        const auto fused_exec = fused_net->get_executed_primitives();
        const auto unfused_exec = unfused_net->get_executed_primitives();
        ASSERT_EQ(count_executed_by_type(*fused_net, fused_exec, paged_causal_conv1d::type_id()), 1u);
        ASSERT_EQ(fused_exec.count("conv_act"), 0u);
        ASSERT_EQ(count_executed_by_type(*fused_net, fused_exec, activation::type_id()), 0u);
        ASSERT_EQ(count_executed_by_type(*unfused_net, unfused_exec, paged_causal_conv1d::type_id()), 1u);
        ASSERT_EQ(count_executed_by_type(*unfused_net, unfused_exec, activation::type_id()), 1u);

        ASSERT_EQ(fused_out->count(), unfused_out->count());
        {
            cldnn::mem_lock<T, mem_lock_type::read> f_ptr(fused_out, get_test_stream());
            cldnn::mem_lock<T, mem_lock_type::read> u_ptr(unfused_out, get_test_stream());
            for (size_t i = 0; i < fused_out->count(); i++) {
                ASSERT_NEAR(static_cast<float>(f_ptr[i]), static_cast<float>(u_ptr[i]), tol) << " at index=" << i;
            }
        }
        {
            cldnn::mem_lock<T, mem_lock_type::read> f_state(fused_state_mem, get_test_stream());
            cldnn::mem_lock<T, mem_lock_type::read> u_state(unfused_state_mem, get_test_stream());
            for (size_t i = 0; i < fused_state_mem->count(); i++) {
                ASSERT_EQ(static_cast<float>(f_state[i]), static_cast<float>(u_state[i])) << " conv_state_table mismatch at index=" << i;
            }
        }
    }

    template <typename T>
    void verify_sign_unfused_preserves_nan(ov::element::Type elem_type, data_types dt, int32_t dilation) {
        auto& engine = get_test_engine();
        constexpr int32_t tokens = 8;
        constexpr int32_t num_sequences = 2;
        constexpr int32_t hidden_size = 16;
        constexpr int32_t kernel_size = 4;
        const int32_t window = (kernel_size - 1) * dilation + 1;

        const paged_causal_conv1d_test_params p{tokens, num_sequences, hidden_size, kernel_size, elem_type, true, false, false, dilation};
        const auto page = make_paging_desc(p);

        const layout input_l({tokens, hidden_size}, dt, format::bfyx);
        const layout state_l({page.num_blocks, hidden_size, window}, dt, format::bfyx);
        const layout weight_l({hidden_size, 1, kernel_size}, dt, format::bfyx);
        const layout bias_l({hidden_size}, dt, format::bfyx);
        const layout subseq_l({static_cast<int32_t>(page.subsequence_begins.size())}, data_types::i32, format::bfyx);
        const layout block_idx_l({static_cast<int32_t>(page.block_indices.size())}, data_types::i32, format::bfyx);
        const layout block_idx_begins_l({static_cast<int32_t>(page.block_indices_begins.size())}, data_types::i32, format::bfyx);
        const layout past_lens_l({static_cast<int32_t>(page.past_lens.size())}, data_types::i32, format::bfyx);
        const layout cache_interval_l({static_cast<int32_t>(page.cache_interval.size())}, data_types::i32, format::bfyx);

        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        std::vector<T> input_embeds(static_cast<size_t>(tokens) * hidden_size, to_data_type<T>(0.0f));
        for (int32_t t = 0; t < tokens; t++) {
            for (int32_t h = 0; h < hidden_size; h++) {
                const size_t idx = static_cast<size_t>(t) * hidden_size + h;
                if (h % 4 == 0) {
                    input_embeds[idx] = to_data_type<T>(nan_val);
                } else if (h % 4 == 1) {
                    input_embeds[idx] = to_data_type<T>(1.5f);
                } else if (h % 4 == 2) {
                    input_embeds[idx] = to_data_type<T>(-1.5f);
                } else {
                    input_embeds[idx] = to_data_type<T>(0.0f);
                }
            }
        }

        std::vector<T> init_state(ov::shape_size(state_l.get_shape()), to_data_type<T>(0.0f));
        std::vector<T> conv_weight(ov::shape_size(weight_l.get_shape()), to_data_type<T>(0.0f));
        for (int32_t h = 0; h < hidden_size; h++) {
            conv_weight[static_cast<size_t>(h) * kernel_size + (kernel_size - 1)] = to_data_type<T>(1.0f);
        }
        std::vector<T> conv_bias(ov::shape_size(bias_l.get_shape()), to_data_type<T>(0.0f));

        auto input_mem = engine.allocate_memory(input_l);
        auto state_mem = engine.allocate_memory(state_l);
        auto weight_mem = engine.allocate_memory(weight_l);
        auto bias_mem = engine.allocate_memory(bias_l);
        auto subseq_mem = engine.allocate_memory(subseq_l);
        auto block_idx_mem = engine.allocate_memory(block_idx_l);
        auto block_idx_begins_mem = engine.allocate_memory(block_idx_begins_l);
        auto past_lens_mem = engine.allocate_memory(past_lens_l);
        auto cache_interval_mem = engine.allocate_memory(cache_interval_l);
        load_input(input_mem, input_embeds);
        load_input(state_mem, init_state);
        load_input(weight_mem, conv_weight);
        load_input(bias_mem, conv_bias);
        load_input(subseq_mem, page.subsequence_begins);
        load_input(block_idx_mem, page.block_indices);
        load_input(block_idx_begins_mem, page.block_indices_begins);
        load_input(past_lens_mem, page.past_lens);
        load_input(cache_interval_mem, page.cache_interval);

        auto topo = create_topology(input_l,
                                    state_l,
                                    weight_l,
                                    bias_l,
                                    subseq_l,
                                    block_idx_l,
                                    block_idx_begins_l,
                                    past_lens_l,
                                    cache_interval_l,
                                    dt,
                                    dilation,
                                    activation_func::sign,
                                    {0.0f, 0.0f});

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
                                          false,
                                          true);

        const auto executed = net->get_executed_primitives();
        const auto conv_id = find_executed_conv_id(*net, executed);
        ASSERT_FALSE(conv_id.empty());
        const auto expected_impl = dilation == 1 ? ov::intel_gpu::ocl::PagedCausalConv1DOpt::get_type_info_static()
                                                 : ov::intel_gpu::ocl::PagedCausalConv1DRef::get_type_info_static();
        ASSERT_EQ(net->get_primitive(conv_id)->get_impl()->m_manager->get_type_info(), expected_impl);
        ASSERT_EQ(count_executed_by_type(*net, executed, paged_causal_conv1d::type_id()), 1u);
        ASSERT_EQ(count_executed_by_type(*net, executed, activation::type_id()), 1u);

        cldnn::mem_lock<T, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (int32_t t = 0; t < tokens; t++) {
            for (int32_t h = 0; h < hidden_size; h++) {
                const size_t idx = static_cast<size_t>(t) * hidden_size + h;
                const float actual = static_cast<float>(out_ptr[idx]);
                if (h % 4 == 0) {
                    ASSERT_TRUE(std::isnan(actual)) << " expected NaN at token=" << t << ", h=" << h << ", got=" << actual;
                } else if (h % 4 == 1) {
                    ASSERT_FLOAT_EQ(actual, 1.0f) << " at token=" << t << ", h=" << h;
                } else if (h % 4 == 2) {
                    ASSERT_FLOAT_EQ(actual, -1.0f) << " at token=" << t << ", h=" << h;
                } else {
                    ASSERT_FLOAT_EQ(actual, 0.0f) << " at token=" << t << ", h=" << h;
                }
            }
        }
    }
};

TEST_F(paged_causal_conv1d_fused_activation_test, fused_vs_unfused_parity_and_multi_user_no_fuse) {
    verify_fused_vs_unfused<ov::float16>(1, activation_func::swish, {1.0f, 0.0f}, 0.01f);
    verify_fused_vs_unfused<float>(1, activation_func::logistic, {0.0f, 0.0f}, 1e-5f);
    verify_fused_vs_unfused<ov::float16>(3, activation_func::swish, {1.0f, 0.0f}, 0.01f);
    verify_fused_vs_unfused<float>(3, activation_func::logistic, {0.0f, 0.0f}, 1e-5f);
}

TEST_F(paged_causal_conv1d_fused_activation_test, dynamic_prefill_then_decode_fused_swish) {
    auto& engine = get_test_engine();
    constexpr int32_t hidden_size = 32;
    constexpr int32_t kernel_size = 4;
    constexpr int32_t dilation = 1;
    constexpr int32_t num_sequences = 2;
    constexpr int32_t num_blocks = 2;
    const data_types dt = data_types::f16;
    const activation_additional_params act_params{1.0f, 0.0f};

    const layout weight_l({hidden_size, 1, kernel_size}, dt, format::bfyx);
    const layout bias_l({hidden_size}, dt, format::bfyx);
    const layout state_l({num_blocks, hidden_size, kernel_size}, dt, format::bfyx);

    auto conv_weight = rg.generate_random_1d<ov::float16>(ov::shape_size(weight_l.get_shape()), -1.0f, 1.0f, 256);
    auto conv_bias = rg.generate_random_1d<ov::float16>(ov::shape_size(bias_l.get_shape()), -0.5f, 0.5f, 256);
    auto init_state = rg.generate_random_1d<ov::float16>(ov::shape_size(state_l.get_shape()), -1.0f, 1.0f, 256);
    auto ref_state = init_state;

    auto weight_mem = engine.allocate_memory(weight_l);
    auto bias_mem = engine.allocate_memory(bias_l);
    auto state_mem = engine.allocate_memory(state_l);
    load_input(weight_mem, conv_weight);
    load_input(bias_mem, conv_bias);
    load_input(state_mem, init_state);

    auto topo = create_topology(layout(ov::PartialShape{ov::Dimension::dynamic(), hidden_size}, dt, format::bfyx),
                                layout(ov::PartialShape{ov::Dimension::dynamic(), hidden_size, kernel_size}, dt, format::bfyx),
                                weight_l,
                                bias_l,
                                layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx),
                                layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx),
                                layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx),
                                layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx),
                                layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx),
                                dt,
                                dilation,
                                activation_func::swish,
                                act_params);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);

    auto run_step = [&](int32_t tokens, const std::vector<int32_t>& subseq, const std::vector<int32_t>& past_lens) {
        const std::vector<int32_t> block_indices = {0, 0, 1, 1};
        const std::vector<int32_t> block_indices_begins = {0, 2, 4};
        const std::vector<int32_t> cache_interval = {0, 0};

        const layout input_l({tokens, hidden_size}, dt, format::bfyx);
        auto input_embeds = rg.generate_random_1d<ov::float16>(ov::shape_size(input_l.get_shape()), -1.0f, 1.0f, 256);
        auto input_mem = engine.allocate_memory(input_l);
        auto subseq_mem = engine.allocate_memory(layout({static_cast<int32_t>(subseq.size())}, data_types::i32, format::bfyx));
        auto block_idx_mem = engine.allocate_memory(layout({static_cast<int32_t>(block_indices.size())}, data_types::i32, format::bfyx));
        auto block_begins_mem = engine.allocate_memory(layout({static_cast<int32_t>(block_indices_begins.size())}, data_types::i32, format::bfyx));
        auto past_lens_mem = engine.allocate_memory(layout({num_sequences}, data_types::i32, format::bfyx));
        auto cache_interval_mem = engine.allocate_memory(layout({num_sequences}, data_types::i32, format::bfyx));

        load_input(input_mem, input_embeds);
        load_input(subseq_mem, subseq);
        load_input(block_idx_mem, block_indices);
        load_input(block_begins_mem, block_indices_begins);
        load_input(past_lens_mem, past_lens);
        load_input(cache_interval_mem, cache_interval);

        std::vector<ov::float16> ref_output;
        run_reference(input_embeds,
                      conv_weight,
                      conv_bias,
                      ref_state,
                      subseq,
                      block_indices,
                      block_indices_begins,
                      past_lens,
                      cache_interval,
                      hidden_size,
                      kernel_size,
                      dilation,
                      ref_output,
                      activation_func::swish,
                      act_params);

        net->set_input_data("input_embeds", input_mem);
        net->set_input_data("conv_state_table", state_mem);
        net->set_input_data("conv_weight", weight_mem);
        net->set_input_data("conv_bias", bias_mem);
        net->set_input_data("subsequence_begins", subseq_mem);
        net->set_input_data("block_indices", block_idx_mem);
        net->set_input_data("block_indices_begins", block_begins_mem);
        net->set_input_data("past_lens", past_lens_mem);
        net->set_input_data("cache_interval", cache_interval_mem);

        auto outputs = net->execute();
        auto out_mem = outputs.at("output").get_memory();
        const auto executed = net->get_executed_primitives();
        ASSERT_EQ(count_executed_by_type(*net, executed, paged_causal_conv1d::type_id()), 1u);
        ASSERT_EQ(executed.count("conv_act"), 0u);
        ASSERT_EQ(count_executed_by_type(*net, executed, activation::type_id()), 0u);
        ASSERT_EQ(out_mem->count(), ref_output.size());
        {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
            for (size_t i = 0; i < ref_output.size(); i++) {
                ASSERT_NEAR(static_cast<float>(out_ptr[i]), static_cast<float>(ref_output[i]), 0.03f) << " at index=" << i;
            }
        }
    };

    // Step 1: Prefill (6 tokens each)
    run_step(12, {0, 6, 12}, {0, 0});
    // Step 2: Decode (1 token each, reusing updated conv_state_table)
    run_step(2, {0, 1, 2}, {6, 6});

    cldnn::mem_lock<ov::float16, mem_lock_type::read> state_ptr(state_mem, get_test_stream());
    for (size_t i = 0; i < ref_state.size(); i++) {
        ASSERT_NEAR(static_cast<float>(state_ptr[i]), static_cast<float>(ref_state[i]), 0.03f) << " final state mismatch at index=" << i;
    }
}

TEST_F(paged_causal_conv1d_fused_activation_test, fuse_swish_through_rank_changing_unsqueeze) {
    auto& engine = get_test_engine();
    constexpr int32_t tokens = 8;
    constexpr int32_t num_sequences = 2;
    constexpr int32_t hidden_size = 32;
    constexpr int32_t kernel_size = 4;
    constexpr int32_t dilation = 1;
    const data_types dt = data_types::f16;
    const activation_additional_params act_params{1.0f, 0.0f};

    const paged_causal_conv1d_test_params p{tokens, num_sequences, hidden_size, kernel_size, ov::element::f16, true, false, false, dilation};
    const auto page = make_paging_desc(p);

    const layout input_l(ov::PartialShape{tokens, hidden_size}, dt, format::bfyx);
    const layout state_l(ov::PartialShape{page.num_blocks, hidden_size, kernel_size}, dt, format::bfyx);
    const layout weight_l(ov::PartialShape{hidden_size, 1, kernel_size}, dt, format::bfyx);
    const layout bias_l(ov::PartialShape{hidden_size}, dt, format::bfyx);
    const layout subseq_l(ov::PartialShape{static_cast<int64_t>(page.subsequence_begins.size())}, data_types::i32, format::bfyx);
    const layout block_idx_l(ov::PartialShape{static_cast<int64_t>(page.block_indices.size())}, data_types::i32, format::bfyx);
    const layout block_idx_begins_l(ov::PartialShape{static_cast<int64_t>(page.block_indices_begins.size())}, data_types::i32, format::bfyx);
    const layout past_lens_l(ov::PartialShape{static_cast<int64_t>(page.past_lens.size())}, data_types::i32, format::bfyx);
    const layout cache_interval_l(ov::PartialShape{static_cast<int64_t>(page.cache_interval.size())}, data_types::i32, format::bfyx);

    auto input_embeds = rg.generate_random_1d<ov::float16>(ov::shape_size(input_l.get_shape()), -1.0f, 1.0f, 256);
    auto init_state = rg.generate_random_1d<ov::float16>(ov::shape_size(state_l.get_shape()), -1.0f, 1.0f, 256);
    auto conv_weight = rg.generate_random_1d<ov::float16>(ov::shape_size(weight_l.get_shape()), -1.0f, 1.0f, 256);
    auto conv_bias = rg.generate_random_1d<ov::float16>(ov::shape_size(bias_l.get_shape()), -0.5f, 0.5f, 256);

    std::vector<ov::float16> ref_state = init_state;
    std::vector<ov::float16> ref_output;
    run_reference(input_embeds,
                  conv_weight,
                  conv_bias,
                  ref_state,
                  page.subsequence_begins,
                  page.block_indices,
                  page.block_indices_begins,
                  page.past_lens,
                  page.cache_interval,
                  hidden_size,
                  kernel_size,
                  dilation,
                  ref_output,
                  activation_func::swish,
                  act_params);

    auto input_mem = engine.allocate_memory(input_l);
    auto state_mem = engine.allocate_memory(state_l);
    auto weight_mem = engine.allocate_memory(weight_l);
    auto bias_mem = engine.allocate_memory(bias_l);
    auto subseq_mem = engine.allocate_memory(subseq_l);
    auto block_idx_mem = engine.allocate_memory(block_idx_l);
    auto block_idx_begins_mem = engine.allocate_memory(block_idx_begins_l);
    auto past_lens_mem = engine.allocate_memory(past_lens_l);
    auto cache_interval_mem = engine.allocate_memory(cache_interval_l);
    load_input(input_mem, input_embeds);
    load_input(state_mem, init_state);
    load_input(weight_mem, conv_weight);
    load_input(bias_mem, conv_bias);
    load_input(subseq_mem, page.subsequence_begins);
    load_input(block_idx_mem, page.block_indices);
    load_input(block_idx_begins_mem, page.block_indices_begins);
    load_input(past_lens_mem, page.past_lens);
    load_input(cache_interval_mem, page.cache_interval);

    // Exact Qwen4 / PagedCausalConv1DFusion topology:
    // paged_causal_conv1d [?, H] -> reshape (Unsqueeze axis=2) [?, H, 1] -> swish [?, H, 1] -> reshape [?, 1, H]
    auto make_unsqueeze_topo = [&](bool multi_user_reshape) {
        topology topo;
        topo.add(input_layout("input_embeds", layout(ov::PartialShape{ov::Dimension::dynamic(), hidden_size}, dt, format::bfyx)));
        topo.add(input_layout("conv_state_table", layout(ov::PartialShape{ov::Dimension::dynamic(), hidden_size, kernel_size}, dt, format::bfyx)));
        topo.add(input_layout("conv_weight", weight_l));
        topo.add(input_layout("conv_bias", bias_l));
        topo.add(input_layout("subsequence_begins", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        topo.add(input_layout("block_indices", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        topo.add(input_layout("block_indices_begins", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        topo.add(input_layout("past_lens", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        topo.add(input_layout("cache_interval", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));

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
        prim.dilation = dilation;
        topo.add(prim);
        topo.add(reshape("conv_unsqueeze",
                         input_info("paged_causal_conv1d"),
                         false,
                         std::vector<int64_t>{-1, hidden_size, 1},
                         ov::PartialShape{ov::Dimension::dynamic(), hidden_size, 1}));
        topo.add(activation("conv_act", input_info("conv_unsqueeze"), activation_func::swish, act_params));
        topo.add(reshape("post_reshape",
                         input_info("conv_act"),
                         false,
                         std::vector<int64_t>{-1, 1, hidden_size},
                         ov::PartialShape{ov::Dimension::dynamic(), 1, hidden_size}));
        topo.add(reorder("output", input_info("post_reshape"), format::bfyx, dt));
        if (multi_user_reshape) {
            topo.add(reorder("raw_unsqueeze", input_info("conv_unsqueeze"), format::bfyx, dt));
        }
        return topo;
    };

    auto fused_topo = make_unsqueeze_topo(false);
    auto [out_mem, net] = run_network(fused_topo,
                                      input_mem,
                                      state_mem,
                                      weight_mem,
                                      bias_mem,
                                      subseq_mem,
                                      block_idx_mem,
                                      block_idx_begins_mem,
                                      past_lens_mem,
                                      cache_interval_mem,
                                      true,
                                      true);

    const auto executed = net->get_executed_primitives();
    ASSERT_EQ(count_executed_by_type(*net, executed, paged_causal_conv1d::type_id()), 1u);
    ASSERT_EQ(executed.count("conv_act"), 0u);
    ASSERT_EQ(count_executed_by_type(*net, executed, activation::type_id()), 0u);
    const auto conv_id = find_executed_conv_id(*net, executed);
    ASSERT_FALSE(conv_id.empty());
    ASSERT_TRUE(net->get_primitive(conv_id)->get_impl()->supports_replay());

    ASSERT_EQ(out_mem->get_layout().get_shape(), (ov::Shape{static_cast<size_t>(tokens), 1u, static_cast<size_t>(hidden_size)}));
    ASSERT_EQ(out_mem->count(), ref_output.size());
    {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (size_t i = 0; i < ref_output.size(); i++) {
            ASSERT_NEAR(static_cast<float>(out_ptr[i]), static_cast<float>(ref_output[i]), 0.03f) << " at index=" << i;
        }
    }
    {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> state_ptr(state_mem, get_test_stream());
        for (size_t i = 0; i < ref_state.size(); i++) {
            ASSERT_NEAR(static_cast<float>(state_ptr[i]), static_cast<float>(ref_state[i]), 0.03f) << " state mismatch at index=" << i;
        }
    }

    // Negative check: multi-user reshape must NOT raise or fuse activation
    auto state_mem2 = engine.allocate_memory(state_l);
    load_input(state_mem2, init_state);
    auto multi_user_topo = make_unsqueeze_topo(true);
    auto [out_mem2, net2] = run_network(multi_user_topo,
                                        input_mem,
                                        state_mem2,
                                        weight_mem,
                                        bias_mem,
                                        subseq_mem,
                                        block_idx_mem,
                                        block_idx_begins_mem,
                                        past_lens_mem,
                                        cache_interval_mem,
                                        true,
                                        true);
    const auto executed2 = net2->get_executed_primitives();
    ASSERT_EQ(count_executed_by_type(*net2, executed2, paged_causal_conv1d::type_id()), 1u);
    ASSERT_EQ(count_executed_by_type(*net2, executed2, activation::type_id()), 1u);

    // Dilated PLE-like f32 case (dilation = 3 -> PagedCausalConv1DRef) through the same rank-changing Unsqueeze chain.
    {
        constexpr int32_t ple_dilation = 3;
        constexpr int32_t ple_window = (kernel_size - 1) * ple_dilation + 1;
        const data_types f32_dt = data_types::f32;
        const layout f32_input_l(ov::PartialShape{tokens, hidden_size}, f32_dt, format::bfyx);
        const layout f32_state_l(ov::PartialShape{page.num_blocks, hidden_size, ple_window}, f32_dt, format::bfyx);
        const layout f32_weight_l(ov::PartialShape{hidden_size, 1, kernel_size}, f32_dt, format::bfyx);
        const layout f32_bias_l(ov::PartialShape{hidden_size}, f32_dt, format::bfyx);

        auto f32_in = rg.generate_random_1d<float>(ov::shape_size(f32_input_l.get_shape()), -1.0f, 1.0f, 256);
        auto f32_state = rg.generate_random_1d<float>(ov::shape_size(f32_state_l.get_shape()), -1.0f, 1.0f, 256);
        auto f32_weight = rg.generate_random_1d<float>(ov::shape_size(f32_weight_l.get_shape()), -1.0f, 1.0f, 256);
        auto f32_bias = rg.generate_random_1d<float>(ov::shape_size(f32_bias_l.get_shape()), -0.5f, 0.5f, 256);

        std::vector<float> ple_ref_state = f32_state;
        std::vector<float> ple_ref_out;
        run_reference(f32_in,
                      f32_weight,
                      f32_bias,
                      ple_ref_state,
                      page.subsequence_begins,
                      page.block_indices,
                      page.block_indices_begins,
                      page.past_lens,
                      page.cache_interval,
                      hidden_size,
                      kernel_size,
                      ple_dilation,
                      ple_ref_out,
                      activation_func::swish,
                      act_params);

        auto f32_in_mem = engine.allocate_memory(f32_input_l);
        auto f32_state_mem = engine.allocate_memory(f32_state_l);
        auto f32_weight_mem = engine.allocate_memory(f32_weight_l);
        auto f32_bias_mem = engine.allocate_memory(f32_bias_l);
        load_input(f32_in_mem, f32_in);
        load_input(f32_state_mem, f32_state);
        load_input(f32_weight_mem, f32_weight);
        load_input(f32_bias_mem, f32_bias);

        topology ple_topo;
        ple_topo.add(input_layout("input_embeds", layout(ov::PartialShape{ov::Dimension::dynamic(), hidden_size}, f32_dt, format::bfyx)));
        ple_topo.add(input_layout("conv_state_table", layout(ov::PartialShape{ov::Dimension::dynamic(), hidden_size, ple_window}, f32_dt, format::bfyx)));
        ple_topo.add(input_layout("conv_weight", f32_weight_l));
        ple_topo.add(input_layout("conv_bias", f32_bias_l));
        ple_topo.add(input_layout("subsequence_begins", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        ple_topo.add(input_layout("block_indices", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        ple_topo.add(input_layout("block_indices_begins", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        ple_topo.add(input_layout("past_lens", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));
        ple_topo.add(input_layout("cache_interval", layout(ov::PartialShape{ov::Dimension::dynamic()}, data_types::i32, format::bfyx)));

        paged_causal_conv1d ple_prim("paged_causal_conv1d",
                                     {input_info("input_embeds"),
                                      input_info("conv_state_table"),
                                      input_info("conv_weight"),
                                      input_info("conv_bias"),
                                      input_info("subsequence_begins"),
                                      input_info("block_indices"),
                                      input_info("block_indices_begins"),
                                      input_info("past_lens"),
                                      input_info("cache_interval")});
        ple_prim.dilation = ple_dilation;
        ple_topo.add(ple_prim);
        ple_topo.add(reshape("conv_unsqueeze",
                             input_info("paged_causal_conv1d"),
                             false,
                             std::vector<int64_t>{-1, hidden_size, 1},
                             ov::PartialShape{ov::Dimension::dynamic(), hidden_size, 1}));
        ple_topo.add(activation("conv_act", input_info("conv_unsqueeze"), activation_func::swish, act_params));
        ple_topo.add(reshape("post_reshape",
                             input_info("conv_act"),
                             false,
                             std::vector<int64_t>{-1, 1, hidden_size},
                             ov::PartialShape{ov::Dimension::dynamic(), 1, hidden_size}));
        ple_topo.add(reorder("output", input_info("post_reshape"), format::bfyx, f32_dt));

        auto [ple_out_mem, ple_net] = run_network(ple_topo,
                                                  f32_in_mem,
                                                  f32_state_mem,
                                                  f32_weight_mem,
                                                  f32_bias_mem,
                                                  subseq_mem,
                                                  block_idx_mem,
                                                  block_idx_begins_mem,
                                                  past_lens_mem,
                                                  cache_interval_mem,
                                                  false,
                                                  true);
        const auto ple_exec = ple_net->get_executed_primitives();
        const auto ple_conv_id = find_executed_conv_id(*ple_net, ple_exec);
        ASSERT_FALSE(ple_conv_id.empty());
        ASSERT_EQ(ple_net->get_primitive(ple_conv_id)->get_impl()->m_manager->get_type_info(),
                  ov::intel_gpu::ocl::PagedCausalConv1DRef::get_type_info_static());
        ASSERT_EQ(count_executed_by_type(*ple_net, ple_exec, activation::type_id()), 0u);
        ASSERT_EQ(ple_out_mem->get_layout().get_shape(), (ov::Shape{static_cast<size_t>(tokens), 1u, static_cast<size_t>(hidden_size)}));
        cldnn::mem_lock<float, mem_lock_type::read> ple_out_ptr(ple_out_mem, get_test_stream());
        for (size_t i = 0; i < ple_ref_out.size(); i++) {
            ASSERT_NEAR(ple_out_ptr[i], ple_ref_out[i], 1e-4f) << " PLE at index=" << i;
        }
    }
}

TEST_F(paged_causal_conv1d_fused_activation_test, chained_unary_activations_fuse_and_match_ref) {
    auto& engine = get_test_engine();
    constexpr int32_t tokens = 8;
    constexpr int32_t num_sequences = 2;
    constexpr int32_t hidden_size = 16;
    constexpr int32_t kernel_size = 4;
    constexpr int32_t dilation = 1;
    const data_types dt = data_types::f32;
    const activation_additional_params swish_params{1.0f, 0.0f};
    const activation_additional_params clamp_params{-0.25f, 0.5f};

    const paged_causal_conv1d_test_params p{tokens, num_sequences, hidden_size, kernel_size, ov::element::f32, true, false, false, dilation};
    const auto page = make_paging_desc(p);

    const layout input_l({tokens, hidden_size}, dt, format::bfyx);
    const layout state_l({page.num_blocks, hidden_size, kernel_size}, dt, format::bfyx);
    const layout weight_l({hidden_size, 1, kernel_size}, dt, format::bfyx);
    const layout bias_l({hidden_size}, dt, format::bfyx);
    const layout subseq_l({static_cast<int32_t>(page.subsequence_begins.size())}, data_types::i32, format::bfyx);
    const layout block_idx_l({static_cast<int32_t>(page.block_indices.size())}, data_types::i32, format::bfyx);
    const layout block_idx_begins_l({static_cast<int32_t>(page.block_indices_begins.size())}, data_types::i32, format::bfyx);
    const layout past_lens_l({static_cast<int32_t>(page.past_lens.size())}, data_types::i32, format::bfyx);
    const layout cache_interval_l({static_cast<int32_t>(page.cache_interval.size())}, data_types::i32, format::bfyx);

    auto input_embeds = rg.generate_random_1d<float>(ov::shape_size(input_l.get_shape()), -1.5f, 1.5f, 256);
    auto init_state = rg.generate_random_1d<float>(ov::shape_size(state_l.get_shape()), -1.0f, 1.0f, 256);
    auto conv_weight = rg.generate_random_1d<float>(ov::shape_size(weight_l.get_shape()), -1.0f, 1.0f, 256);
    auto conv_bias = rg.generate_random_1d<float>(ov::shape_size(bias_l.get_shape()), -0.5f, 0.5f, 256);

    std::vector<float> ref_state = init_state;
    std::vector<float> ref_output;
    run_reference(input_embeds,
                  conv_weight,
                  conv_bias,
                  ref_state,
                  page.subsequence_begins,
                  page.block_indices,
                  page.block_indices_begins,
                  page.past_lens,
                  page.cache_interval,
                  hidden_size,
                  kernel_size,
                  dilation,
                  ref_output,
                  activation_func::swish,
                  swish_params);
    for (auto& v : ref_output) {
        v = apply_activation_ref(v, activation_func::clamp, clamp_params);
    }

    auto input_mem = engine.allocate_memory(input_l);
    auto state_mem = engine.allocate_memory(state_l);
    auto weight_mem = engine.allocate_memory(weight_l);
    auto bias_mem = engine.allocate_memory(bias_l);
    auto subseq_mem = engine.allocate_memory(subseq_l);
    auto block_idx_mem = engine.allocate_memory(block_idx_l);
    auto block_idx_begins_mem = engine.allocate_memory(block_idx_begins_l);
    auto past_lens_mem = engine.allocate_memory(past_lens_l);
    auto cache_interval_mem = engine.allocate_memory(cache_interval_l);
    load_input(input_mem, input_embeds);
    load_input(state_mem, init_state);
    load_input(weight_mem, conv_weight);
    load_input(bias_mem, conv_bias);
    load_input(subseq_mem, page.subsequence_begins);
    load_input(block_idx_mem, page.block_indices);
    load_input(block_idx_begins_mem, page.block_indices_begins);
    load_input(past_lens_mem, page.past_lens);
    load_input(cache_interval_mem, page.cache_interval);

    topology topo;
    topo.add(input_layout("input_embeds", input_l));
    topo.add(input_layout("conv_state_table", state_l));
    topo.add(input_layout("conv_weight", weight_l));
    topo.add(input_layout("conv_bias", bias_l));
    topo.add(input_layout("subsequence_begins", subseq_l));
    topo.add(input_layout("block_indices", block_idx_l));
    topo.add(input_layout("block_indices_begins", block_idx_begins_l));
    topo.add(input_layout("past_lens", past_lens_l));
    topo.add(input_layout("cache_interval", cache_interval_l));
    topo.add(paged_causal_conv1d("paged_causal_conv1d",
                                 {input_info("input_embeds"),
                                  input_info("conv_state_table"),
                                  input_info("conv_weight"),
                                  input_info("conv_bias"),
                                  input_info("subsequence_begins"),
                                  input_info("block_indices"),
                                  input_info("block_indices_begins"),
                                  input_info("past_lens"),
                                  input_info("cache_interval")}));
    topo.add(activation("conv_swish", input_info("paged_causal_conv1d"), activation_func::swish, swish_params));
    topo.add(activation("conv_clamp", input_info("conv_swish"), activation_func::clamp, clamp_params));
    topo.add(reorder("output", input_info("conv_clamp"), format::bfyx, dt));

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
                                      false,
                                      true);

    const auto executed = net->get_executed_primitives();
    ASSERT_EQ(count_executed_by_type(*net, executed, paged_causal_conv1d::type_id()), 1u);
    ASSERT_EQ(count_executed_by_type(*net, executed, activation::type_id()), 0u);
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    for (size_t i = 0; i < ref_output.size(); i++) {
        ASSERT_NEAR(out_ptr[i], ref_output[i], 1e-4f) << " at index=" << i;
    }
    cldnn::mem_lock<float, mem_lock_type::read> state_ptr(state_mem, get_test_stream());
    for (size_t i = 0; i < ref_state.size(); i++) {
        ASSERT_NEAR(state_ptr[i], ref_state[i], 1e-4f) << " state mismatch at index=" << i;
    }
}

TEST_F(paged_causal_conv1d_fused_activation_test, negative_parameterized_prelu_and_swoosh_do_not_fuse) {
    auto& engine = get_test_engine();
    constexpr int32_t tokens = 8;
    constexpr int32_t num_sequences = 2;
    constexpr int32_t hidden_size = 16;
    constexpr int32_t kernel_size = 4;
    const data_types dt = data_types::f32;

    const paged_causal_conv1d_test_params p{tokens, num_sequences, hidden_size, kernel_size, ov::element::f32, true};
    const auto page = make_paging_desc(p);

    const layout input_l({tokens, hidden_size}, dt, format::bfyx);
    const layout state_l({page.num_blocks, hidden_size, kernel_size}, dt, format::bfyx);
    const layout weight_l({hidden_size, 1, kernel_size}, dt, format::bfyx);
    const layout bias_l({hidden_size}, dt, format::bfyx);
    const layout subseq_l({static_cast<int32_t>(page.subsequence_begins.size())}, data_types::i32, format::bfyx);
    const layout block_idx_l({static_cast<int32_t>(page.block_indices.size())}, data_types::i32, format::bfyx);
    const layout block_idx_begins_l({static_cast<int32_t>(page.block_indices_begins.size())}, data_types::i32, format::bfyx);
    const layout past_lens_l({static_cast<int32_t>(page.past_lens.size())}, data_types::i32, format::bfyx);
    const layout cache_interval_l({static_cast<int32_t>(page.cache_interval.size())}, data_types::i32, format::bfyx);

    auto input_embeds = rg.generate_random_1d<float>(ov::shape_size(input_l.get_shape()), -1.0f, 1.0f, 256);
    auto init_state = rg.generate_random_1d<float>(ov::shape_size(state_l.get_shape()), -1.0f, 1.0f, 256);
    auto conv_weight = rg.generate_random_1d<float>(ov::shape_size(weight_l.get_shape()), -1.0f, 1.0f, 256);
    auto conv_bias = rg.generate_random_1d<float>(ov::shape_size(bias_l.get_shape()), -0.5f, 0.5f, 256);
    auto slope_vals = rg.generate_random_1d<float>(static_cast<size_t>(hidden_size), 0.05f, 0.3f, 256);

    auto input_mem = engine.allocate_memory(input_l);
    auto weight_mem = engine.allocate_memory(weight_l);
    auto bias_mem = engine.allocate_memory(bias_l);
    auto subseq_mem = engine.allocate_memory(subseq_l);
    auto block_idx_mem = engine.allocate_memory(block_idx_l);
    auto block_idx_begins_mem = engine.allocate_memory(block_idx_begins_l);
    auto past_lens_mem = engine.allocate_memory(past_lens_l);
    auto cache_interval_mem = engine.allocate_memory(cache_interval_l);
    load_input(input_mem, input_embeds);
    load_input(weight_mem, conv_weight);
    load_input(bias_mem, conv_bias);
    load_input(subseq_mem, page.subsequence_begins);
    load_input(block_idx_mem, page.block_indices);
    load_input(block_idx_begins_mem, page.block_indices_begins);
    load_input(past_lens_mem, page.past_lens);
    load_input(cache_interval_mem, page.cache_interval);

    auto add_common_inputs = [&](topology& topo) {
        topo.add(input_layout("input_embeds", input_l));
        topo.add(input_layout("conv_state_table", state_l));
        topo.add(input_layout("conv_weight", weight_l));
        topo.add(input_layout("conv_bias", bias_l));
        topo.add(input_layout("subsequence_begins", subseq_l));
        topo.add(input_layout("block_indices", block_idx_l));
        topo.add(input_layout("block_indices_begins", block_idx_begins_l));
        topo.add(input_layout("past_lens", past_lens_l));
        topo.add(input_layout("cache_interval", cache_interval_l));
        topo.add(paged_causal_conv1d("paged_causal_conv1d",
                                     {input_info("input_embeds"),
                                      input_info("conv_state_table"),
                                      input_info("conv_weight"),
                                      input_info("conv_bias"),
                                      input_info("subsequence_begins"),
                                      input_info("block_indices"),
                                      input_info("block_indices_begins"),
                                      input_info("past_lens"),
                                      input_info("cache_interval")}));
    };

    // Case 1: 2-input parameterized PReLU must NOT fuse into paged_causal_conv1d and must execute accurately.
    {
        auto state_mem = engine.allocate_memory(state_l);
        load_input(state_mem, init_state);
        auto slope_mem = engine.allocate_memory(layout({1, hidden_size}, dt, format::bfyx));
        load_input(slope_mem, slope_vals);

        topology topo;
        add_common_inputs(topo);
        topo.add(data("prelu_slope", slope_mem));
        topo.add(activation("conv_prelu", input_info("paged_causal_conv1d"), "prelu_slope", activation_func::relu_negative_slope));
        topo.add(reorder("output", input_info("conv_prelu"), format::bfyx, dt));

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
                                          false,
                                          true);
        const auto executed = net->get_executed_primitives();
        ASSERT_EQ(count_executed_by_type(*net, executed, paged_causal_conv1d::type_id()), 1u);
        ASSERT_EQ(count_executed_by_type(*net, executed, activation::type_id()), 1u);

        std::vector<float> ref_state = init_state;
        std::vector<float> ref_conv;
        run_reference(input_embeds,
                      conv_weight,
                      conv_bias,
                      ref_state,
                      page.subsequence_begins,
                      page.block_indices,
                      page.block_indices_begins,
                      page.past_lens,
                      page.cache_interval,
                      hidden_size,
                      kernel_size,
                      1,
                      ref_conv);
        cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (int32_t t = 0; t < tokens; t++) {
            for (int32_t h = 0; h < hidden_size; h++) {
                const size_t idx = static_cast<size_t>(t) * hidden_size + h;
                const float expected = ref_conv[idx] >= 0.0f ? ref_conv[idx] : ref_conv[idx] * slope_vals[h];
                ASSERT_NEAR(out_ptr[idx], expected, 1e-4f) << " PReLU at index=" << idx;
            }
        }
    }

    // Case 2: swoosh must NOT fuse into paged_causal_conv1d.
    {
        auto state_mem = engine.allocate_memory(state_l);
        load_input(state_mem, init_state);

        topology topo;
        add_common_inputs(topo);
        topo.add(activation("conv_swoosh", input_info("paged_causal_conv1d"), activation_func::swoosh, activation_additional_params{1.0f, 0.0f}));
        topo.add(reorder("output", input_info("conv_swoosh"), format::bfyx, dt));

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
                                          false,
                                          true);
        const auto executed = net->get_executed_primitives();
        ASSERT_EQ(count_executed_by_type(*net, executed, paged_causal_conv1d::type_id()), 1u);
        ASSERT_EQ(count_executed_by_type(*net, executed, activation::type_id()), 1u);
    }
}

TEST_F(paged_causal_conv1d_fused_activation_test, sign_stays_unfused_and_preserves_nan) {
    verify_sign_unfused_preserves_nan<float>(ov::element::f32, data_types::f32, 1);
    verify_sign_unfused_preserves_nan<float>(ov::element::f32, data_types::f32, 3);
    verify_sign_unfused_preserves_nan<ov::float16>(ov::element::f16, data_types::f16, 1);
    verify_sign_unfused_preserves_nan<ov::float16>(ov::element::f16, data_types::f16, 3);
}

}  // namespace
