// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include <intel_gpu/primitives/concatenation.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/rms.hpp>
#include "crop_inst.h"
#include "openvino/core/symbol.hpp"
#include "primitive_inst.h"
#include "primitive_inst_test_helper.h"
#include "program_helpers.h"
#include <cmath>
#include <cstdint>
#include <vector>
#include "random_generator.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/shape_of.hpp>
#include <intel_gpu/primitives/broadcast.hpp>
#include <intel_gpu/primitives/gather.hpp>
#include <intel_gpu/primitives/non_zero.hpp>
#include <intel_gpu/primitives/paged_attention.hpp>
#include <intel_gpu/primitives/gather.hpp>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>

#include "program_wrapper.h"

#include <cmath>
#include <algorithm>

using namespace cldnn;
using namespace ::tests;

namespace update_shape_tests {
TEST(update_shape_test, ocl_impl_in_shapeof_subgraph) {
    auto& engine = get_test_engine();

    layout const1_gather_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto const1_gather = engine.allocate_memory(const1_gather_layout);
    set_values<int32_t>(const1_gather, {1});

    layout const_broadcast_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto const_broadcast = engine.allocate_memory(const_broadcast_layout);
    set_values<int32_t>(const_broadcast, {1});

    layout input_l= layout{ov::PartialShape{1, 128}, data_types::i32, format::bfyx};
    auto input_mem = engine.allocate_memory(input_l);
    set_values<int32_t>(input_mem, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    1, 2, 3, 4, 5, 6, 7, 8,});

    auto input_l_dynamic = layout{ov::PartialShape::dynamic(2), data_types::i32, format::bfyx};
    topology topology(input_layout("input", input_l_dynamic),
                      data("const1_gather", const1_gather),
                      data("const_broadcast", const_broadcast),
                      shape_of("shape_of", input_info("input"), data_types::i32),
                      gather("gather", input_info("shape_of"), input_info("const1_gather"), 0, 1, ov::Shape({1})),
                      broadcast("broadcast1", input_info("const_broadcast"), input_info("gather"), {}, ov::op::BroadcastType::NUMPY),
                      count_nonzero("count_nonzero", input_info("broadcast1")),
                      gather_nonzero("gather_nonzero", input_info("broadcast1"), input_info("count_nonzero")),
                      broadcast("broadcast2", input_info("gather_nonzero"), input_info("shape_of"), {}, ov::op::BroadcastType::BIDIRECTIONAL));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);
    network.set_input_data("input", input_mem);
    std::map<primitive_id, network_output> outputs;
    OV_ASSERT_NO_THROW(outputs = network.execute());
}

TEST(update_shape_test, max_context_len_shapeof_subgraph) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto input_data_layout = layout{ov::PartialShape{1, -1}, data_types::f16, format::bfyx};

    auto qkv_mem_layout = layout{ov::PartialShape{1, 128}, data_types::f16, format::bfyx};
    auto qkv_mem = engine.allocate_memory(qkv_mem_layout);
    auto qkv_rnd = rg.generate_random_1d<ov::float16>(qkv_mem_layout.count(), 0, 10);
    set_values(qkv_mem, qkv_rnd);

    auto key_cache_mem_layout = layout{ov::PartialShape{1, 2, 64, 16}, data_types::f16, format::bfyx};
    auto value_cache_mem_layout = layout{ov::PartialShape{1, 2, 16, 64}, data_types::f16, format::bfyx};
    auto key_cache_mem = engine.allocate_memory(key_cache_mem_layout);
    auto value_cache_mem = engine.allocate_memory(value_cache_mem_layout);
    auto cache_rnd = rg.generate_random_1d<ov::float16>(key_cache_mem_layout.count(), 0, 10);
    set_values(key_cache_mem, cache_rnd);
    set_values(value_cache_mem, cache_rnd);

    auto past_lens_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto past_lens_mem = engine.allocate_memory(past_lens_mem_layout);
    set_values(value_cache_mem, {8});

    auto subsequence_begins_mem_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto subsequence_begins_mem = engine.allocate_memory(subsequence_begins_mem_layout);
    set_values(subsequence_begins_mem, {0, 1});

    auto block_indices_mem_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto block_indices_mem = engine.allocate_memory(block_indices_mem_layout);
    set_values(block_indices_mem, {0});

    auto block_indices_begins_mem_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto block_indices_begins_mem = engine.allocate_memory(block_indices_begins_mem_layout);
    set_values(block_indices_begins_mem, {0, 1});

    auto scale_mem_layout = layout{ov::PartialShape{1}, data_types::f16, format::bfyx};
    auto scale_mem = engine.allocate_memory(scale_mem_layout);
    set_values<ov::float16>(scale_mem, {1});

    auto sliding_window_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto sliding_window_mem = engine.allocate_memory(sliding_window_mem_layout);
    set_values(sliding_window_mem, {0});

    auto alibi_mem_layout = layout{ov::PartialShape{0}, data_types::f16, format::bfyx};
    auto alibi_mem = engine.allocate_memory(alibi_mem_layout);

    auto const_one_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto const_one_mem = engine.allocate_memory(const_one_layout);
    set_values(const_one_mem, {1});

    auto input_data_mem_layout = layout{ov::PartialShape{1, 9}, data_types::f16, format::bfyx};
    auto input_data_mem = engine.allocate_memory(input_data_mem_layout);
    auto input_data_rnd = rg.generate_random_1d<ov::float16>(input_data_mem_layout.count(), 0, 10);
    set_values(input_data_mem, input_data_rnd);

    auto query_layout = layout{ov::PartialShape{-1, 128}, data_types::f16, format::bfyx};
    auto key_layout = query_layout;
    auto value_layout = query_layout;
    auto key_cache_layout = layout{ov::PartialShape{-1, 2, 64, 16}, data_types::f16, format::bfyx};
    auto dynamic_i32_layout = layout{ov::PartialShape::dynamic(1), data_types::i32, format::bfyx};
    auto value_cache_layout = key_cache_layout;
    auto past_lens_layout = dynamic_i32_layout;
    auto subsequence_begins_layout = dynamic_i32_layout;
    auto block_indices_layout = dynamic_i32_layout;
    auto block_indices_begins_layout = dynamic_i32_layout;
    auto scale_layout = layout{ov::PartialShape{1}, data_types::f16, format::bfyx};
    auto sliding_window_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto alibi_layout = layout{ov::PartialShape{0}, data_types::f16, format::bfyx};
    auto max_context_len_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};

    auto score_aggregation_window_layout = layout{ov::PartialShape{0}, data_types::i32, format::bfyx};
    auto score_aggregation_window_mem = engine.allocate_memory(score_aggregation_window_layout);

    auto rotated_block_indices_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto rotated_block_indices_mem = engine.allocate_memory(rotated_block_indices_layout);

    auto rotation_deltas_layout = layout{ov::PartialShape{1, 1}, data_types::i32, format::bfyx};
    auto rotation_deltas_mem = engine.allocate_memory(rotation_deltas_layout);

    auto rotation_trig_lut_layout = layout{ov::PartialShape{1, 1}, data_types::f32, format::bfyx};
    auto rotation_trig_lut_mem = engine.allocate_memory(rotation_trig_lut_layout);

    auto xattention_threshold_layout = layout{ov::PartialShape{1}, data_types::f32, format::bfyx};
    auto xattention_threshold_mem = engine.allocate_memory(xattention_threshold_layout);

    auto xattention_block_size_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto xattention_block_size_mem = engine.allocate_memory(xattention_block_size_layout);

    auto xattention_stride_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};;
    auto xattention_stride_mem = engine.allocate_memory(xattention_stride_layout);

    auto sinks_layout = layout{ov::PartialShape{0, 0, 0, 0}, data_types::f32, format::bfyx};;
    auto sinks_mem = engine.allocate_memory(sinks_layout);

    auto adaptive_rkv_start_size_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto adaptive_rkv_start_size_mem = engine.allocate_memory(adaptive_rkv_start_size_layout);

    auto adaptive_rkv_evictable_sizes_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_evictable_sizes_mem = engine.allocate_memory(adaptive_rkv_evictable_sizes_layout);

    auto adaptive_rkv_diversity_block_set_indices_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_diversity_block_set_indices_mem = engine.allocate_memory(adaptive_rkv_diversity_block_set_indices_layout);

    auto adaptive_rkv_diversity_block_set_indices_begins_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_diversity_block_set_indices_begins_mem = engine.allocate_memory(adaptive_rkv_diversity_block_set_indices_begins_layout);

    auto token_type_ids_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto token_type_ids_mem = engine.allocate_memory(token_type_ids_layout);
    set_values(token_type_ids_mem, {0});
    auto qq_bias_layout = layout{ov::PartialShape{16}, data_types::u8, format::bfyx};
    auto qq_bias_mem = engine.allocate_memory(qq_bias_layout);
    auto qq_bias_begins_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto qq_bias_begins_mem = engine.allocate_memory(qq_bias_begins_layout);

    std::vector<input_info> pa_inputs = {input_info("query"),
                                         input_info("key"),
                                         input_info("value"),
                                         input_info("key_cache"),
                                         input_info("value_cache"),
                                         input_info("past_lens"),
                                         input_info("subsequence_begins"),
                                         input_info("block_indices"),
                                         input_info("block_indices_begins"),
                                         input_info("scale"),
                                         input_info("sliding_window"),
                                         input_info("alibi"),
                                         input_info("max_context_len"),
                                         input_info("score_aggregation_window"),
                                         input_info("rotated_block_indices"),
                                         input_info("rotation_deltas"),
                                         input_info("rotation_trig_lut"),
                                         input_info("xattention_threshold"),
                                         input_info("xattention_block_size"),
                                         input_info("xattention_stride"),
                                         input_info("sinks"),
                                         input_info("adaptive_rkv_start_size"),
                                         input_info("adaptive_rkv_evictable_sizes"),
                                         input_info("adaptive_rkv_diversity_block_set_indices"),
                                         input_info("adaptive_rkv_diversity_block_set_indices_begins"),
                                         input_info("token_type_ids"),
                                         input_info("qq_bias"),
                                         input_info("qq_bias_begins")
    };

    auto pa_prim = paged_attention("paged_attention", pa_inputs);
    pa_prim.k_head_size = 64;
    pa_prim.v_head_size = 64;
    pa_prim.kv_heads_num = 2;
    pa_prim.heads_num = 2;
    pa_prim.scale_val = 1.f;
    pa_prim.has_alibi = false;
    pa_prim.num_outputs = 1;
    pa_prim.has_rotated_blocks = false;
    pa_prim.is_key_by_channel = true;

    topology topology;
    topology.add(input_layout("input_data", input_data_layout));
    topology.add(input_layout("query", query_layout));
    topology.add(input_layout("key", key_layout));
    topology.add(input_layout("value", value_layout));
    topology.add(input_layout("key_cache", key_cache_layout));
    topology.add(input_layout("value_cache", value_cache_layout));
    topology.add(input_layout("past_lens", past_lens_layout));
    topology.add(input_layout("subsequence_begins", subsequence_begins_layout));
    topology.add(input_layout("block_indices", block_indices_layout));
    topology.add(input_layout("block_indices_begins", block_indices_begins_layout));
    topology.add(input_layout("scale", scale_layout));
    topology.add(input_layout("sliding_window", sliding_window_layout));
    topology.add(input_layout("alibi", alibi_layout));
    topology.add(input_layout("max_context_len", max_context_len_layout));
    topology.add(input_layout("score_aggregation_window", score_aggregation_window_layout));
    topology.add(input_layout("rotated_block_indices", rotated_block_indices_layout));
    topology.add(input_layout("rotation_deltas", rotation_deltas_layout));
    topology.add(input_layout("rotation_trig_lut", rotation_trig_lut_layout));
    topology.add(input_layout("xattention_threshold", xattention_threshold_layout));
    topology.add(input_layout("xattention_block_size", xattention_block_size_layout));
    topology.add(input_layout("xattention_stride", xattention_stride_layout));
    topology.add(input_layout("sinks", sinks_layout));
    topology.add(input_layout("adaptive_rkv_start_size", adaptive_rkv_start_size_layout));
    topology.add(input_layout("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_layout));
    topology.add(input_layout("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_layout));
    topology.add(input_layout("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_layout));
    topology.add(input_layout("token_type_ids", token_type_ids_layout));
    topology.add(input_layout("qq_bias", qq_bias_layout));
    topology.add(input_layout("qq_bias_begins", qq_bias_begins_layout));
    topology.add(data("const_one", const_one_mem));
    topology.add(shape_of("shape_of", input_info("input_data"), data_types::i32));
    topology.add(gather("gather", input_info("shape_of"), input_info("const_one"), 0, 1, ov::Shape{}));
    topology.add(broadcast("broadcast", input_info("gather"), input_info("max_context_len"), {}, ov::op::BroadcastType::BIDIRECTIONAL));
    topology.add(pa_prim);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input_data", input_data_mem);
    network.set_input_data("query", qkv_mem);
    network.set_input_data("key", qkv_mem);
    network.set_input_data("value", qkv_mem);
    network.set_input_data("key_cache", key_cache_mem);
    network.set_input_data("value_cache", value_cache_mem);
    network.set_input_data("past_lens", past_lens_mem);
    network.set_input_data("subsequence_begins", subsequence_begins_mem);
    network.set_input_data("block_indices", block_indices_mem);
    network.set_input_data("block_indices_begins", block_indices_begins_mem);
    network.set_input_data("scale", scale_mem);
    network.set_input_data("sliding_window", sliding_window_mem);
    network.set_input_data("alibi", alibi_mem);
    network.set_input_data("score_aggregation_window", score_aggregation_window_mem);
    network.set_input_data("rotated_block_indices", rotated_block_indices_mem);
    network.set_input_data("rotation_deltas", rotation_deltas_mem);
    network.set_input_data("rotation_trig_lut", rotation_trig_lut_mem);
    network.set_input_data("xattention_threshold", xattention_threshold_mem);
    network.set_input_data("xattention_block_size", xattention_block_size_mem);
    network.set_input_data("xattention_stride", xattention_stride_mem);
    network.set_input_data("sinks", sinks_mem);
    network.set_input_data("adaptive_rkv_start_size", adaptive_rkv_start_size_mem);
    network.set_input_data("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_mem);
    network.set_input_data("token_type_ids", token_type_ids_mem);
    network.set_input_data("qq_bias", qq_bias_mem);
    network.set_input_data("qq_bias_begins", qq_bias_begins_mem);

    // Set original max_context_len value
    auto max_context_len_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto max_context_len_mem = engine.allocate_memory(max_context_len_mem_layout);
    set_values(max_context_len_mem, {9});

    network.set_input_data("max_context_len", max_context_len_mem);

    // 1st network execution
    network.execute();

    auto broadcast_inst = network.get_primitive("broadcast");
    ASSERT_EQ(broadcast_inst->get_node().get_dependant_shape_of_nodes().size(), 2);

    // Verify broadcast shape after first execution
    auto broadcast_shape = broadcast_inst->get_impl_params()->get_output_layout().get_shape();
    ASSERT_EQ(broadcast_shape, ov::Shape{9});

    network.set_input_data("input_data", input_data_mem);
    network.set_input_data("query", qkv_mem);
    network.set_input_data("key", qkv_mem);
    network.set_input_data("value", qkv_mem);
    network.set_input_data("key_cache", key_cache_mem);
    network.set_input_data("value_cache", value_cache_mem);
    network.set_input_data("past_lens", past_lens_mem);
    network.set_input_data("subsequence_begins", subsequence_begins_mem);
    network.set_input_data("block_indices", block_indices_mem);
    network.set_input_data("block_indices_begins", block_indices_begins_mem);
    network.set_input_data("scale", scale_mem);
    network.set_input_data("sliding_window", sliding_window_mem);
    network.set_input_data("alibi", alibi_mem);
    network.set_input_data("score_aggregation_window", score_aggregation_window_mem);
    network.set_input_data("rotated_block_indices", rotated_block_indices_mem);
    network.set_input_data("rotation_deltas", rotation_deltas_mem);
    network.set_input_data("rotation_trig_lut", rotation_trig_lut_mem);
    network.set_input_data("xattention_threshold", xattention_threshold_mem);
    network.set_input_data("xattention_block_size", xattention_block_size_mem);
    network.set_input_data("xattention_stride", xattention_stride_mem);
    network.set_input_data("sinks", sinks_mem);
    network.set_input_data("adaptive_rkv_start_size", adaptive_rkv_start_size_mem);
    network.set_input_data("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_mem);
    network.set_input_data("token_type_ids", token_type_ids_mem);
    network.set_input_data("qq_bias", qq_bias_mem);
    network.set_input_data("qq_bias_begins", qq_bias_begins_mem);

    // Update max_context_len value, which should be taken into account in shape recalculation for broadcast
    set_values(max_context_len_mem, {8});

    network.set_input_data("max_context_len", max_context_len_mem);

    // 2nd network execution with updated max_context_len
    network.execute();

    // Check if broadcast shape was recalculated
    broadcast_shape = broadcast_inst->get_impl_params()->get_output_layout().get_shape();
    ASSERT_EQ(broadcast_shape, ov::Shape{8});
}

TEST(update_shape_test, paged_attention_mixed_stage_token_type_ids_buffer_layout) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto qkv_mem_layout = layout{ov::PartialShape{9, 128}, data_types::f16, format::bfyx};
    auto qkv_mem = engine.allocate_memory(qkv_mem_layout);
    auto qkv_rnd = rg.generate_random_1d<ov::float16>(qkv_mem_layout.count(), 0, 10);
    set_values(qkv_mem, qkv_rnd);

    auto key_cache_mem_layout = layout{ov::PartialShape{2, 2, 64, 16}, data_types::f16, format::bfyx};
    auto value_cache_mem_layout = layout{ov::PartialShape{2, 2, 16, 64}, data_types::f16, format::bfyx};
    auto key_cache_mem = engine.allocate_memory(key_cache_mem_layout);
    auto value_cache_mem = engine.allocate_memory(value_cache_mem_layout);
    auto cache_rnd = rg.generate_random_1d<ov::float16>(key_cache_mem_layout.count(), 0, 10);
    set_values(key_cache_mem, cache_rnd);
    set_values(value_cache_mem, cache_rnd);

    auto past_lens_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto past_lens_mem = engine.allocate_memory(past_lens_mem_layout);
    set_values(past_lens_mem, {8});

    auto subsequence_begins_mem_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto subsequence_begins_mem = engine.allocate_memory(subsequence_begins_mem_layout);
    set_values(subsequence_begins_mem, {0, 9});

    auto block_indices_mem_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto block_indices_mem = engine.allocate_memory(block_indices_mem_layout);
    set_values(block_indices_mem, {0, 1});

    auto block_indices_begins_mem_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto block_indices_begins_mem = engine.allocate_memory(block_indices_begins_mem_layout);
    set_values(block_indices_begins_mem, {0, 2});

    auto scale_mem_layout = layout{ov::PartialShape{1}, data_types::f16, format::bfyx};
    auto scale_mem = engine.allocate_memory(scale_mem_layout);
    set_values<ov::float16>(scale_mem, {1});

    auto sliding_window_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto sliding_window_mem = engine.allocate_memory(sliding_window_mem_layout);
    set_values(sliding_window_mem, {0});

    auto alibi_mem_layout = layout{ov::PartialShape{0}, data_types::f16, format::bfyx};
    auto alibi_mem = engine.allocate_memory(alibi_mem_layout);

    auto max_context_len_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto max_context_len_mem = engine.allocate_memory(max_context_len_mem_layout);
    set_values(max_context_len_mem, {17});

    auto score_aggregation_window_layout = layout{ov::PartialShape{0}, data_types::i32, format::bfyx};
    auto score_aggregation_window_mem = engine.allocate_memory(score_aggregation_window_layout);

    auto rotated_block_indices_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto rotated_block_indices_mem = engine.allocate_memory(rotated_block_indices_layout);

    auto rotation_deltas_layout = layout{ov::PartialShape{1, 1}, data_types::i32, format::bfyx};
    auto rotation_deltas_mem = engine.allocate_memory(rotation_deltas_layout);

    auto rotation_trig_lut_layout = layout{ov::PartialShape{1, 1}, data_types::f32, format::bfyx};
    auto rotation_trig_lut_mem = engine.allocate_memory(rotation_trig_lut_layout);

    auto xattention_threshold_layout = layout{ov::PartialShape{1}, data_types::f32, format::bfyx};
    auto xattention_threshold_mem = engine.allocate_memory(xattention_threshold_layout);

    auto xattention_block_size_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto xattention_block_size_mem = engine.allocate_memory(xattention_block_size_layout);

    auto xattention_stride_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto xattention_stride_mem = engine.allocate_memory(xattention_stride_layout);

    auto sinks_layout = layout{ov::PartialShape{0, 0, 0, 0}, data_types::f32, format::bfyx};
    auto sinks_mem = engine.allocate_memory(sinks_layout);

    auto adaptive_rkv_start_size_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto adaptive_rkv_start_size_mem = engine.allocate_memory(adaptive_rkv_start_size_layout);

    auto adaptive_rkv_evictable_sizes_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_evictable_sizes_mem = engine.allocate_memory(adaptive_rkv_evictable_sizes_layout);

    auto adaptive_rkv_diversity_block_set_indices_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_diversity_block_set_indices_mem = engine.allocate_memory(adaptive_rkv_diversity_block_set_indices_layout);

    auto adaptive_rkv_diversity_block_set_indices_begins_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_diversity_block_set_indices_begins_mem = engine.allocate_memory(adaptive_rkv_diversity_block_set_indices_begins_layout);

    auto token_type_ids_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto token_type_ids_mem = engine.allocate_memory(token_type_ids_layout);
    set_values(token_type_ids_mem, {1});

    auto qq_bias_layout = layout{ov::PartialShape{16}, data_types::u8, format::bfyx};
    auto qq_bias_mem = engine.allocate_memory(qq_bias_layout);
    auto qq_bias_begins_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto qq_bias_begins_mem = engine.allocate_memory(qq_bias_begins_layout);

    auto query_layout = layout{ov::PartialShape{-1, 128}, data_types::f16, format::bfyx};
    auto key_layout = query_layout;
    auto value_layout = query_layout;
    auto key_cache_layout = layout{ov::PartialShape{-1, 2, 64, 16}, data_types::f16, format::bfyx};
    auto value_cache_layout = layout{ov::PartialShape{-1, 2, 16, 64}, data_types::f16, format::bfyx};
    auto dynamic_i32_layout = layout{ov::PartialShape::dynamic(1), data_types::i32, format::bfyx};
    auto past_lens_layout = dynamic_i32_layout;
    auto subsequence_begins_layout = dynamic_i32_layout;
    auto block_indices_layout = dynamic_i32_layout;
    auto block_indices_begins_layout = dynamic_i32_layout;
    auto score_aggregation_layout = dynamic_i32_layout;
    auto token_type_ids_input_layout = dynamic_i32_layout;

    std::vector<input_info> pa_inputs = {input_info("query"),
                                         input_info("key"),
                                         input_info("value"),
                                         input_info("key_cache"),
                                         input_info("value_cache"),
                                         input_info("past_lens"),
                                         input_info("subsequence_begins"),
                                         input_info("block_indices"),
                                         input_info("block_indices_begins"),
                                         input_info("scale"),
                                         input_info("sliding_window"),
                                         input_info("alibi"),
                                         input_info("max_context_len"),
                                         input_info("score_aggregation_window"),
                                         input_info("rotated_block_indices"),
                                         input_info("rotation_deltas"),
                                         input_info("rotation_trig_lut"),
                                         input_info("xattention_threshold"),
                                         input_info("xattention_block_size"),
                                         input_info("xattention_stride"),
                                         input_info("sinks"),
                                         input_info("adaptive_rkv_start_size"),
                                         input_info("adaptive_rkv_evictable_sizes"),
                                         input_info("adaptive_rkv_diversity_block_set_indices"),
                                         input_info("adaptive_rkv_diversity_block_set_indices_begins"),
                                         input_info("token_type_ids"),
                                         input_info("qq_bias"),
                                         input_info("qq_bias_begins")};

    auto pa_prim = paged_attention("paged_attention", pa_inputs);
    pa_prim.k_head_size = 64;
    pa_prim.v_head_size = 64;
    pa_prim.kv_heads_num = 2;
    pa_prim.heads_num = 2;
    pa_prim.scale_val = 1.f;
    pa_prim.has_alibi = false;
    pa_prim.num_outputs = 1;
    pa_prim.has_rotated_blocks = false;
    pa_prim.has_token_type_ids = true;
    pa_prim.is_key_by_channel = true;

    topology topology;
    topology.add(input_layout("query", query_layout));
    topology.add(input_layout("key", key_layout));
    topology.add(input_layout("value", value_layout));
    topology.add(input_layout("key_cache", key_cache_layout));
    topology.add(input_layout("value_cache", value_cache_layout));
    topology.add(input_layout("past_lens", past_lens_layout));
    topology.add(input_layout("subsequence_begins", subsequence_begins_layout));
    topology.add(input_layout("block_indices", block_indices_layout));
    topology.add(input_layout("block_indices_begins", block_indices_begins_layout));
    topology.add(input_layout("scale", scale_mem_layout));
    topology.add(input_layout("sliding_window", sliding_window_mem_layout));
    topology.add(input_layout("alibi", alibi_mem_layout));
    topology.add(input_layout("max_context_len", max_context_len_mem_layout));
    topology.add(input_layout("score_aggregation_window", score_aggregation_layout));
    topology.add(input_layout("rotated_block_indices", rotated_block_indices_layout));
    topology.add(input_layout("rotation_deltas", rotation_deltas_layout));
    topology.add(input_layout("rotation_trig_lut", rotation_trig_lut_layout));
    topology.add(input_layout("xattention_threshold", xattention_threshold_layout));
    topology.add(input_layout("xattention_block_size", xattention_block_size_layout));
    topology.add(input_layout("xattention_stride", xattention_stride_layout));
    topology.add(input_layout("sinks", sinks_layout));
    topology.add(input_layout("adaptive_rkv_start_size", adaptive_rkv_start_size_layout));
    topology.add(input_layout("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_layout));
    topology.add(input_layout("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_layout));
    topology.add(input_layout("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_layout));
    topology.add(input_layout("token_type_ids", token_type_ids_input_layout));
    topology.add(input_layout("qq_bias", qq_bias_layout));
    topology.add(input_layout("qq_bias_begins", qq_bias_begins_layout));
    topology.add(pa_prim);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"paged_attention", {format::any, "paged_attention_opt", impl_types::ocl}}}));
    network network(engine, topology, config);

    network.set_input_data("query", qkv_mem);
    network.set_input_data("key", qkv_mem);
    network.set_input_data("value", qkv_mem);
    network.set_input_data("key_cache", key_cache_mem);
    network.set_input_data("value_cache", value_cache_mem);
    network.set_input_data("past_lens", past_lens_mem);
    network.set_input_data("subsequence_begins", subsequence_begins_mem);
    network.set_input_data("block_indices", block_indices_mem);
    network.set_input_data("block_indices_begins", block_indices_begins_mem);
    network.set_input_data("scale", scale_mem);
    network.set_input_data("sliding_window", sliding_window_mem);
    network.set_input_data("alibi", alibi_mem);
    network.set_input_data("max_context_len", max_context_len_mem);
    network.set_input_data("score_aggregation_window", score_aggregation_window_mem);
    network.set_input_data("rotated_block_indices", rotated_block_indices_mem);
    network.set_input_data("rotation_deltas", rotation_deltas_mem);
    network.set_input_data("rotation_trig_lut", rotation_trig_lut_mem);
    network.set_input_data("xattention_threshold", xattention_threshold_mem);
    network.set_input_data("xattention_block_size", xattention_block_size_mem);
    network.set_input_data("xattention_stride", xattention_stride_mem);
    network.set_input_data("sinks", sinks_mem);
    network.set_input_data("adaptive_rkv_start_size", adaptive_rkv_start_size_mem);
    network.set_input_data("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_mem);
    network.set_input_data("token_type_ids", token_type_ids_mem);
    network.set_input_data("qq_bias", qq_bias_mem);
    network.set_input_data("qq_bias_begins", qq_bias_begins_mem);

    OV_ASSERT_NO_THROW(network.execute());

    auto pa_inst = network.get_primitive("paged_attention");
    const auto& intermediate_mems = pa_inst->get_intermediates_memories();

    // Allocation-time and execution-time micro/non-micro decisions must agree; a mismatch shows up
    // as the wrong buffer count. token_type_ids no longer forces the non-micro path in MIXED.
    // The micro path has one extra buffer for the token_type_ids group bounds.
    const bool micro_layout = engine.get_device_info().supports_immad;
    ASSERT_EQ(intermediate_mems.size(), micro_layout ? 5u : 7u);
}
TEST(update_shape_test, paged_attention_mixed_stage_h256_micro_qtile64_buffers) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    // MIXED stage on the micro path: 2 subsequences with q_len 100 / past_len 300 each, head size 256, GQA 8/2.
    // q_len > small-q tile (16) keeps the regular MIXED micro kernel; 100 is not a multiple of the q tile 64.
    auto qkv_mem_layout = layout{ov::PartialShape{200, 2048}, data_types::f16, format::bfyx};
    auto qkv_mem = engine.allocate_memory(qkv_mem_layout);
    auto qkv_rnd = rg.generate_random_1d<ov::float16>(qkv_mem_layout.count(), 0, 10);
    set_values(qkv_mem, qkv_rnd);

    auto key_cache_mem_layout = layout{ov::PartialShape{50, 2, 256, 16}, data_types::f16, format::bfyx};
    auto value_cache_mem_layout = layout{ov::PartialShape{50, 2, 16, 256}, data_types::f16, format::bfyx};
    auto key_cache_mem = engine.allocate_memory(key_cache_mem_layout);
    auto value_cache_mem = engine.allocate_memory(value_cache_mem_layout);
    auto cache_rnd = rg.generate_random_1d<ov::float16>(key_cache_mem_layout.count(), 0, 10);
    set_values(key_cache_mem, cache_rnd);
    set_values(value_cache_mem, cache_rnd);

    auto past_lens_mem_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto past_lens_mem = engine.allocate_memory(past_lens_mem_layout);
    set_values(past_lens_mem, {300, 300});

    auto subsequence_begins_mem_layout = layout{ov::PartialShape{3}, data_types::i32, format::bfyx};
    auto subsequence_begins_mem = engine.allocate_memory(subsequence_begins_mem_layout);
    set_values(subsequence_begins_mem, {0, 100, 200});

    // 25 blocks of 16 tokens per subsequence (past_len + q_len == 400 tokens), 50 physical blocks total
    auto block_indices_mem_layout = layout{ov::PartialShape{50}, data_types::i32, format::bfyx};
    auto block_indices_mem = engine.allocate_memory(block_indices_mem_layout);
    std::vector<int> block_indices_vals;
    for (int b = 0; b < 50; ++b) {
        block_indices_vals.push_back(b);
    }
    set_values(block_indices_mem, block_indices_vals);

    auto block_indices_begins_mem_layout = layout{ov::PartialShape{3}, data_types::i32, format::bfyx};
    auto block_indices_begins_mem = engine.allocate_memory(block_indices_begins_mem_layout);
    set_values(block_indices_begins_mem, {0, 25, 50});

    auto scale_mem_layout = layout{ov::PartialShape{1}, data_types::f16, format::bfyx};
    auto scale_mem = engine.allocate_memory(scale_mem_layout);
    set_values<ov::float16>(scale_mem, {1});

    auto sliding_window_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto sliding_window_mem = engine.allocate_memory(sliding_window_mem_layout);
    set_values(sliding_window_mem, {0});

    auto alibi_mem_layout = layout{ov::PartialShape{0}, data_types::f16, format::bfyx};
    auto alibi_mem = engine.allocate_memory(alibi_mem_layout);

    auto max_context_len_mem_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto max_context_len_mem = engine.allocate_memory(max_context_len_mem_layout);
    set_values(max_context_len_mem, {400});

    auto score_aggregation_window_layout = layout{ov::PartialShape{0}, data_types::i32, format::bfyx};
    auto score_aggregation_window_mem = engine.allocate_memory(score_aggregation_window_layout);

    auto rotated_block_indices_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto rotated_block_indices_mem = engine.allocate_memory(rotated_block_indices_layout);

    auto rotation_deltas_layout = layout{ov::PartialShape{1, 1}, data_types::i32, format::bfyx};
    auto rotation_deltas_mem = engine.allocate_memory(rotation_deltas_layout);

    auto rotation_trig_lut_layout = layout{ov::PartialShape{1, 1}, data_types::f32, format::bfyx};
    auto rotation_trig_lut_mem = engine.allocate_memory(rotation_trig_lut_layout);

    auto xattention_threshold_layout = layout{ov::PartialShape{1}, data_types::f32, format::bfyx};
    auto xattention_threshold_mem = engine.allocate_memory(xattention_threshold_layout);

    auto xattention_block_size_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto xattention_block_size_mem = engine.allocate_memory(xattention_block_size_layout);

    auto xattention_stride_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto xattention_stride_mem = engine.allocate_memory(xattention_stride_layout);

    auto sinks_layout = layout{ov::PartialShape{0, 0, 0, 0}, data_types::f32, format::bfyx};
    auto sinks_mem = engine.allocate_memory(sinks_layout);

    auto adaptive_rkv_start_size_layout = layout{ov::PartialShape{}, data_types::i32, format::bfyx};
    auto adaptive_rkv_start_size_mem = engine.allocate_memory(adaptive_rkv_start_size_layout);

    auto adaptive_rkv_evictable_sizes_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_evictable_sizes_mem = engine.allocate_memory(adaptive_rkv_evictable_sizes_layout);

    auto adaptive_rkv_diversity_block_set_indices_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_diversity_block_set_indices_mem = engine.allocate_memory(adaptive_rkv_diversity_block_set_indices_layout);

    auto adaptive_rkv_diversity_block_set_indices_begins_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto adaptive_rkv_diversity_block_set_indices_begins_mem = engine.allocate_memory(adaptive_rkv_diversity_block_set_indices_begins_layout);

    auto token_type_ids_layout = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto token_type_ids_mem = engine.allocate_memory(token_type_ids_layout);
    set_values(token_type_ids_mem, {1});

    auto qq_bias_layout = layout{ov::PartialShape{16}, data_types::u8, format::bfyx};
    auto qq_bias_mem = engine.allocate_memory(qq_bias_layout);
    auto qq_bias_begins_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto qq_bias_begins_mem = engine.allocate_memory(qq_bias_begins_layout);

    auto query_layout = layout{ov::PartialShape{-1, 2048}, data_types::f16, format::bfyx};
    auto key_layout = query_layout;
    auto value_layout = query_layout;
    auto key_cache_layout = layout{ov::PartialShape{-1, 2, 256, 16}, data_types::f16, format::bfyx};
    auto value_cache_layout = layout{ov::PartialShape{-1, 2, 16, 256}, data_types::f16, format::bfyx};
    auto dynamic_i32_layout = layout{ov::PartialShape::dynamic(1), data_types::i32, format::bfyx};
    auto past_lens_layout = dynamic_i32_layout;
    auto subsequence_begins_layout = dynamic_i32_layout;
    auto block_indices_layout = dynamic_i32_layout;
    auto block_indices_begins_layout = dynamic_i32_layout;
    auto score_aggregation_layout = dynamic_i32_layout;
    auto token_type_ids_input_layout = dynamic_i32_layout;

    std::vector<input_info> pa_inputs = {input_info("query"),
                                         input_info("key"),
                                         input_info("value"),
                                         input_info("key_cache"),
                                         input_info("value_cache"),
                                         input_info("past_lens"),
                                         input_info("subsequence_begins"),
                                         input_info("block_indices"),
                                         input_info("block_indices_begins"),
                                         input_info("scale"),
                                         input_info("sliding_window"),
                                         input_info("alibi"),
                                         input_info("max_context_len"),
                                         input_info("score_aggregation_window"),
                                         input_info("rotated_block_indices"),
                                         input_info("rotation_deltas"),
                                         input_info("rotation_trig_lut"),
                                         input_info("xattention_threshold"),
                                         input_info("xattention_block_size"),
                                         input_info("xattention_stride"),
                                         input_info("sinks"),
                                         input_info("adaptive_rkv_start_size"),
                                         input_info("adaptive_rkv_evictable_sizes"),
                                         input_info("adaptive_rkv_diversity_block_set_indices"),
                                         input_info("adaptive_rkv_diversity_block_set_indices_begins"),
                                         input_info("token_type_ids"),
                                         input_info("qq_bias"),
                                         input_info("qq_bias_begins")};

    auto pa_prim = paged_attention("paged_attention", pa_inputs);
    pa_prim.k_head_size = 256;
    pa_prim.v_head_size = 256;
    pa_prim.kv_heads_num = 2;
    pa_prim.heads_num = 8;
    pa_prim.scale_val = 1.f;
    pa_prim.has_alibi = false;
    pa_prim.num_outputs = 1;
    pa_prim.has_rotated_blocks = false;
    pa_prim.has_token_type_ids = true;
    pa_prim.is_key_by_channel = true;

    topology topology;
    topology.add(input_layout("query", query_layout));
    topology.add(input_layout("key", key_layout));
    topology.add(input_layout("value", value_layout));
    topology.add(input_layout("key_cache", key_cache_layout));
    topology.add(input_layout("value_cache", value_cache_layout));
    topology.add(input_layout("past_lens", past_lens_layout));
    topology.add(input_layout("subsequence_begins", subsequence_begins_layout));
    topology.add(input_layout("block_indices", block_indices_layout));
    topology.add(input_layout("block_indices_begins", block_indices_begins_layout));
    topology.add(input_layout("scale", scale_mem_layout));
    topology.add(input_layout("sliding_window", sliding_window_mem_layout));
    topology.add(input_layout("alibi", alibi_mem_layout));
    topology.add(input_layout("max_context_len", max_context_len_mem_layout));
    topology.add(input_layout("score_aggregation_window", score_aggregation_layout));
    topology.add(input_layout("rotated_block_indices", rotated_block_indices_layout));
    topology.add(input_layout("rotation_deltas", rotation_deltas_layout));
    topology.add(input_layout("rotation_trig_lut", rotation_trig_lut_layout));
    topology.add(input_layout("xattention_threshold", xattention_threshold_layout));
    topology.add(input_layout("xattention_block_size", xattention_block_size_layout));
    topology.add(input_layout("xattention_stride", xattention_stride_layout));
    topology.add(input_layout("sinks", sinks_layout));
    topology.add(input_layout("adaptive_rkv_start_size", adaptive_rkv_start_size_layout));
    topology.add(input_layout("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_layout));
    topology.add(input_layout("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_layout));
    topology.add(input_layout("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_layout));
    topology.add(input_layout("token_type_ids", token_type_ids_input_layout));
    topology.add(input_layout("qq_bias", qq_bias_layout));
    topology.add(input_layout("qq_bias_begins", qq_bias_begins_layout));
    topology.add(pa_prim);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"paged_attention", {format::any, "paged_attention_opt", impl_types::ocl}}}));
    network network(engine, topology, config);

    network.set_input_data("query", qkv_mem);
    network.set_input_data("key", qkv_mem);
    network.set_input_data("value", qkv_mem);
    network.set_input_data("key_cache", key_cache_mem);
    network.set_input_data("value_cache", value_cache_mem);
    network.set_input_data("past_lens", past_lens_mem);
    network.set_input_data("subsequence_begins", subsequence_begins_mem);
    network.set_input_data("block_indices", block_indices_mem);
    network.set_input_data("block_indices_begins", block_indices_begins_mem);
    network.set_input_data("scale", scale_mem);
    network.set_input_data("sliding_window", sliding_window_mem);
    network.set_input_data("alibi", alibi_mem);
    network.set_input_data("max_context_len", max_context_len_mem);
    network.set_input_data("score_aggregation_window", score_aggregation_window_mem);
    network.set_input_data("rotated_block_indices", rotated_block_indices_mem);
    network.set_input_data("rotation_deltas", rotation_deltas_mem);
    network.set_input_data("rotation_trig_lut", rotation_trig_lut_mem);
    network.set_input_data("xattention_threshold", xattention_threshold_mem);
    network.set_input_data("xattention_block_size", xattention_block_size_mem);
    network.set_input_data("xattention_stride", xattention_stride_mem);
    network.set_input_data("sinks", sinks_mem);
    network.set_input_data("adaptive_rkv_start_size", adaptive_rkv_start_size_mem);
    network.set_input_data("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices_begins", adaptive_rkv_diversity_block_set_indices_begins_mem);
    network.set_input_data("adaptive_rkv_diversity_block_set_indices", adaptive_rkv_diversity_block_set_indices_mem);
    network.set_input_data("token_type_ids", token_type_ids_mem);
    network.set_input_data("qq_bias", qq_bias_mem);
    network.set_input_data("qq_bias_begins", qq_bias_begins_mem);

    OV_ASSERT_NO_THROW(network.execute());

    auto pa_inst = network.get_primitive("paged_attention");
    const auto& intermediate_mems = pa_inst->get_intermediates_memories();

    const auto& device_info = engine.get_device_info();
    const bool xe2_xe3_immad = device_info.supports_immad && (device_info.arch == gpu_arch::xe2 || device_info.arch == gpu_arch::xe3);
    if (!xe2_xe3_immad) {
        GTEST_SKIP() << "xe2_h256_pa_mixed (q tile 64) is selected on Xe2/Xe3 with DPAS only, arch = "
                     << static_cast<int>(device_info.arch) << ", supports_immad = " << device_info.supports_immad;
    }

    auto dump_sizes = [&]() {
        std::string res;
        for (size_t i = 0; i < intermediate_mems.size(); ++i) {
            res += "[" + std::to_string(i) + "]=" + std::to_string(intermediate_mems[i]->size()) + " ";
        }
        return res;
    };

    ASSERT_GE(intermediate_mems.size(), 4u) << dump_sizes();

    // get_internal_buffer_descs() sizes the internal buffers with block_size = get_query_block_size(...),
    // i.e. the MIXED micro kernel query tile (wg_tile_n of pa_sdpa_micro_mixed):
    //     aligned_seq_len = block * ceil_div(q_len - (block - past_len % block), block) + block   (past_len % block != 0)
    // For head size 256 on Xe2/Xe3 f96fb1dc55 selects xe2_h256_pa_mixed (q tile 64) instead of the generic
    // h256 PA config (q tile 32), which grows aligned_seq_len (and hence the buffers sized from it).
    const auto aligned_seq_len = [](int64_t q_len, int64_t past_len, int64_t block) {
        const int64_t occupied_slots = past_len % block;
        int64_t len = q_len;
        int64_t aligned = 0;
        if (past_len != 0 && len + occupied_slots > block) {
            aligned += block;
            len -= block - occupied_slots;
        }
        aligned += ((len + block - 1) / block) * block;
        return aligned;
    };
    const size_t aligned_qtile64 = 2 * static_cast<size_t>(aligned_seq_len(100, 300, 64));  // 384
    const size_t aligned_qtile32 = 2 * static_cast<size_t>(aligned_seq_len(100, 300, 32));   // 256

    const size_t qtile64_block_idx_bytes = ((aligned_qtile64 + 7) / 8) * 2 * 4;  // 384
    const size_t qtile32_block_idx_bytes = ((aligned_qtile32 + 7) / 8) * 2 * 4;  // 256
    ASSERT_EQ(intermediate_mems[3]->size(), qtile64_block_idx_bytes)
        << "expected the h256 PA MIXED micro config with q tile 64 (xe2_h256_pa_mixed, aligned_seq_len "
        << aligned_qtile64 << "), sizes: " << dump_sizes();
    EXPECT_NE(intermediate_mems[3]->size(), qtile32_block_idx_bytes)
        << "size matches the generic h256 PA config with q tile 32 (aligned_seq_len " << aligned_qtile32
        << "): " << dump_sizes();
    EXPECT_EQ(intermediate_mems[0]->size(), ((aligned_qtile64 + 15) / 16) * 4) << dump_sizes();
    // [4]: token_type_ids group bounds for the micro kernel, two int32 values per token
    ASSERT_EQ(intermediate_mems.size(), 5u) << dump_sizes();
    ASSERT_EQ(intermediate_mems[4]->size(), 200u * 2 * sizeof(int32_t)) << dump_sizes();
}

TEST(update_shape_test, fc_fused_eltwise_input_from_optimized_reshape) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;

    const int64_t K = 16;
    const int64_t N = 8;
    tests::random_generator rg(GET_SUITE_NAME);
    auto gate_w_data = rg.generate_random_1d<ov::float16>(N * K, -1, 1);
    auto side_w_data = rg.generate_random_1d<ov::float16>(N * K, -1, 1);
    auto gate_w = engine.allocate_memory(layout{ov::PartialShape{N, K}, data_types::f16, format::bfyx});
    auto side_w = engine.allocate_memory(layout{ov::PartialShape{N, K}, data_types::f16, format::bfyx});
    set_values(gate_w, gate_w_data);
    set_values(side_w, side_w_data);

    topology topology(input_layout("input", layout{ov::PartialShape{-1, 1, K}, data_types::f16, format::bfyx}),
                      data("gate_w", gate_w),
                      data("side_w", side_w),
                      activation("act", input_info("input"), activation_func::relu),
                      fully_connected("gate", input_info("act"), "gate_w", "", 3),
                      reshape("act_2d", input_info("act"), true, std::vector<int64_t>{-1, K}, ov::PartialShape{-1, K}),
                      fully_connected("side", input_info("act_2d"), "side_w", "", 2),
                      reshape("side_3d", input_info("side"), true, std::vector<int64_t>{-1, 1, N}, ov::PartialShape{-1, 1, N}),
                      eltwise("prod", {input_info("gate"), input_info("side_3d")}, eltwise_mode::prod),
                      reorder("output", input_info("prod"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    const auto& fc_node = network.get_primitive("output")->get_node();
    ASSERT_TRUE(fc_node.is_type<fully_connected>());
    ASSERT_TRUE(std::any_of(fc_node.get_fused_primitives().begin(), fc_node.get_fused_primitives().end(), [](const fused_primitive_desc& fd) {
        return fd.is_type<eltwise>();
    })) << "eltwise prod is expected to be fused into gate";
    ASSERT_TRUE(network.get_primitive("side_3d")->get_node().can_be_optimized());

    for (const int64_t batch : {7, 1, 9}) {
        auto input_data = rg.generate_random_1d<ov::float16>(batch * K, -1, 1);
        auto input_mem = engine.allocate_memory(layout{ov::PartialShape{batch, 1, K}, data_types::f16, format::bfyx});
        set_values(input_mem, input_data);
        network.set_input_data("input", input_mem);

        std::map<primitive_id, network_output> outputs;
        OV_ASSERT_NO_THROW(outputs = network.execute());
        ASSERT_TRUE(network.get_primitive("output")->get_impl()->is_onednn());

        ASSERT_EQ(outputs.at("output").get_layout().get_partial_shape(), (ov::PartialShape{batch, 1, N}));
        auto output_mem = outputs.at("output").get_memory();
        cldnn::mem_lock<float> output_ptr(output_mem, get_test_stream());
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t n = 0; n < N; ++n) {
                float gate = 0.f;
                float side = 0.f;
                for (int64_t k = 0; k < K; ++k) {
                    const float act = std::max(0.f, static_cast<float>(input_data[b * K + k]));
                    gate += act * static_cast<float>(gate_w_data[n * K + k]);
                    side += act * static_cast<float>(side_w_data[n * K + k]);
                }
                ASSERT_NEAR(output_ptr[b * N + n], gate * side, 5e-2f) << "batch " << batch << ", b " << b << ", n " << n;
            }
        }
    }
}

TEST(update_shape_test, multi_slot_shape_info_and_lru_eviction_ping_pong) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    constexpr int64_t H = 64;
    constexpr float eps = 1e-5f;

    auto gamma1_vals = rg.generate_random_1d<ov::float16>(H, 0.5f, 1.5f);
    auto gamma2_vals = rg.generate_random_1d<ov::float16>(H, 0.5f, 1.5f);
    auto gamma1_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, H}, data_types::f16, format::bfyx});
    auto gamma2_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, H}, data_types::f16, format::bfyx});
    set_values(gamma1_mem, gamma1_vals);
    set_values(gamma2_mem, gamma2_vals);

    topology topo(
        input_layout("input", layout{ov::PartialShape{-1, 1, H}, data_types::f16, format::bfyx}),
        input_layout("residual", layout{ov::PartialShape{-1, 1, H}, data_types::f16, format::bfyx}),
        data("gamma1", gamma1_mem),
        data("gamma2", gamma2_mem),
        rms("rms1", input_info("input"), input_info("gamma1"), eps),
        activation("act1", input_info("rms1"), activation_func::relu),
        eltwise("sum1", {input_info("act1"), input_info("residual")}, eltwise_mode::sum),
        rms("rms2", input_info("sum1"), input_info("gamma2"), eps),
        reorder("output", input_info("rms2"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    network net(engine, topo, cfg);
    const bool staged_to_device = should_stage_shape_info_to_device(engine, net.get_stream());
    const auto all_ids = net.get_all_primitive_ids();
    const primitive_id rms2_id =
        (std::find(all_ids.begin(), all_ids.end(), "rms2") != all_ids.end()) ? primitive_id("rms2") : primitive_id("output");
    auto rms2_inst = net.get_primitive(rms2_id);
    ASSERT_NE(rms2_inst, nullptr);

    // 10 distinct sequence lengths {16, 1, 32, 64, 8, 48, 24, 40, 56, 72} > kShapeInfoDeviceSlots (8):
    // exercises initial slot fills, 0-HtoD Fast Path B slot hits (32->1 and 64->16),
    // Slow Path LRU eviction beyond 8 slots (56, 72, 1), and Fast Path A active-slot match (1->1).
    const std::vector<int64_t> seq_schedule = {16, 1, 32, 1, 64, 16, 8, 48, 24, 40, 56, 72, 1, 1};
    std::vector<const void*> observed_shape_ptrs;
    observed_shape_ptrs.reserve(seq_schedule.size());

    for (size_t step = 0; step < seq_schedule.size(); ++step) {
        const int64_t seq_len = seq_schedule[step];
        const size_t elem_cnt = static_cast<size_t>(seq_len * H);
        std::vector<ov::float16> in_vals(elem_cnt);
        std::vector<ov::float16> res_vals(elem_cnt);
        for (size_t i = 0; i < elem_cnt; ++i) {
            const float angle = 0.03f * static_cast<float>(i + step * 17);
            in_vals[i] = ov::float16(std::sin(angle) * 1.5f);
            res_vals[i] = ov::float16(std::cos(angle) * 0.5f);
        }

        auto in_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, H}, data_types::f16, format::bfyx});
        auto res_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, H}, data_types::f16, format::bfyx});
        set_values(in_mem, in_vals);
        set_values(res_mem, res_vals);

        net.set_input_data("input", in_mem);
        net.set_input_data("residual", res_mem);

        auto outputs = net.execute();
        auto out_mem = outputs.at("output").get_memory();
        ASSERT_EQ(outputs.at("output").get_layout().get_partial_shape(), (ov::PartialShape{seq_len, 1, H}));

        if (rms2_inst->shape_info_memory_ptr()) {
            observed_shape_ptrs.push_back(rms2_inst->shape_info_memory_ptr()->buffer_ptr());
        } else {
            observed_shape_ptrs.push_back(nullptr);
        }

        cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, net.get_stream());
        for (int64_t t = 0; t < seq_len; ++t) {
            float sq1 = 0.f;
            for (int64_t c = 0; c < H; ++c) {
                const float x = static_cast<float>(in_vals[t * H + c]);
                sq1 += x * x;
            }
            const float inv_rms1 = 1.0f / std::sqrt(sq1 / static_cast<float>(H) + eps);

            std::vector<float> mid(H);
            float sq2 = 0.f;
            for (int64_t c = 0; c < H; ++c) {
                const float x = static_cast<float>(in_vals[t * H + c]);
                const float g1 = static_cast<float>(gamma1_vals[c]);
                const float r = static_cast<float>(res_vals[t * H + c]);
                const float v1 = std::max(0.0f, x * inv_rms1 * g1) + r;
                mid[c] = v1;
                sq2 += v1 * v1;
            }
            const float inv_rms2 = 1.0f / std::sqrt(sq2 / static_cast<float>(H) + eps);

            for (int64_t c = 0; c < H; ++c) {
                const float expected = mid[c] * inv_rms2 * static_cast<float>(gamma2_vals[c]);
                ASSERT_NEAR(out_ptr[t * H + c], expected, 1.5e-2f) << "step=" << step << " seq_len=" << seq_len << " t=" << t << " c=" << c;
            }
        }
    }

    if (staged_to_device && observed_shape_ptrs[0] != nullptr) {
        EXPECT_NE(observed_shape_ptrs[0], observed_shape_ptrs[1]);    // T=16 (slot 0) vs T=1 (slot 1)
        EXPECT_EQ(observed_shape_ptrs[1], observed_shape_ptrs[3]);    // T=1 Fast Path B hit on slot 1
        EXPECT_EQ(observed_shape_ptrs[0], observed_shape_ptrs[5]);    // T=16 Fast Path B hit on slot 0
        EXPECT_NE(observed_shape_ptrs[1], observed_shape_ptrs[12]);   // T=1 evicted after >8 shapes and re-staged to slot 3
        EXPECT_EQ(observed_shape_ptrs[12], observed_shape_ptrs[13]);  // T=1 -> T=1 Fast Path A active-slot match
    }
}

TEST(update_shape_test, per_inst_impl_and_onednn_cache_fc_ping_pong) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    constexpr int64_t K = 128;
    constexpr int64_t N = 64;

    auto weights_vals = rg.generate_random_1d<int8_t>(N * K, -4, 4);
    auto scale_vals = rg.generate_random_1d<ov::float16>(N, 0.05f, 0.25f);
    auto weights_mem = engine.allocate_memory(layout{ov::PartialShape{N, K}, data_types::i8, format::bfyx});
    auto scale_mem = engine.allocate_memory(layout{ov::PartialShape{N, 1}, data_types::f16, format::bfyx});
    set_values(weights_mem, weights_vals);
    set_values(scale_mem, scale_vals);

    topology topo(
        input_layout("input", layout{ov::PartialShape{-1, 1, K}, data_types::f16, format::bfyx}),
        input_layout("residual", layout{ov::PartialShape{-1, 1, N}, data_types::f16, format::bfyx}),
        data("weights", weights_mem),
        data("scale", scale_mem),
        fully_connected("fc", input_info("input"), "weights", "", "scale", "", data_types::f16, 3, 2),
        eltwise("add_res", {input_info("fc"), input_info("residual")}, eltwise_mode::sum),
        reorder("output", input_info("add_res"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    network net(engine, topo, cfg);
    const std::vector<int64_t> seq_schedule = {32, 1, 1, 32, 1, 16, 1, 128, 1, 32, 1};
    const primitive_impl* impl_t1_after_warmup = nullptr;

    // Locate the FC primitive instance (either "fc", "add_res", or "output" depending on fusion).
    std::shared_ptr<primitive_inst> fc_inst = nullptr;
    for (const auto& id_cand : {primitive_id("fc"), primitive_id("add_res"), primitive_id("output")}) {
        try {
            auto cand = net.get_primitive(id_cand);
            if (cand && cand->get_node().is_type<fully_connected>()) {
                fc_inst = cand;
                break;
            }
        } catch (...) {
        }
    }
    ASSERT_NE(fc_inst, nullptr);

    for (size_t step = 0; step < seq_schedule.size(); ++step) {
        const int64_t seq_len = seq_schedule[step];
        std::vector<ov::float16> in_vals(static_cast<size_t>(seq_len * K));
        std::vector<ov::float16> res_vals(static_cast<size_t>(seq_len * N));
        for (size_t i = 0; i < in_vals.size(); ++i) {
            in_vals[i] = ov::float16(std::sin(0.05f * static_cast<float>(i + step * 31)) * 0.5f);
        }
        for (size_t i = 0; i < res_vals.size(); ++i) {
            res_vals[i] = ov::float16(std::cos(0.07f * static_cast<float>(i + step * 13)) * 0.25f);
        }

        auto in_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, K}, data_types::f16, format::bfyx});
        auto res_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, N}, data_types::f16, format::bfyx});
        set_values(in_mem, in_vals);
        set_values(res_mem, res_vals);

        net.set_input_data("input", in_mem);
        net.set_input_data("residual", res_mem);

        auto outputs = net.execute();
        auto out_mem = outputs.at("output").get_memory();
        ASSERT_EQ(outputs.at("output").get_layout().get_partial_shape(), (ov::PartialShape{seq_len, 1, N}));

        if (seq_len == 1 && fc_inst->get_impl() && !fc_inst->get_impl()->is_dynamic()) {
            if (impl_t1_after_warmup == nullptr) {
                impl_t1_after_warmup = fc_inst->get_impl();
            } else {
                // Static M=1 impl instance must be reused directly from _inst_impl_lru without cloning.
                EXPECT_EQ(fc_inst->get_impl(), impl_t1_after_warmup) << "step=" << step;
            }
        }

        cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, net.get_stream());
        for (int64_t t = 0; t < seq_len; ++t) {
            for (int64_t n = 0; n < N; ++n) {
                const float w_scale = static_cast<float>(scale_vals[n]);
                float acc = 0.f;
                for (int64_t k = 0; k < K; ++k) {
                    const float x = static_cast<float>(in_vals[t * K + k]);
                    const float w = static_cast<float>(weights_vals[n * K + k]) * w_scale;
                    acc += x * w;
                }
                const float expected = acc + static_cast<float>(res_vals[t * N + n]);
                ASSERT_NEAR(out_ptr[t * N + n], expected, 6e-2f) << "step=" << step << " seq_len=" << seq_len << " t=" << t << " n=" << n;
            }
        }
    }
}

TEST(update_shape_test, pure_shape_subgraph_memoization_and_layout_cache_ping_pong) {
    auto& engine = get_test_engine();

    constexpr int64_t H = 4;
    constexpr int64_t D = 8;

    auto idx0_mem = engine.allocate_memory(layout{ov::PartialShape{1}, data_types::i32, format::bfyx});
    set_values<int32_t>(idx0_mem, {0});

    auto hd_tail_mem = engine.allocate_memory(layout{ov::PartialShape{2}, data_types::i32, format::bfyx});
    set_values<int32_t>(hd_tail_mem, {static_cast<int32_t>(H), static_cast<int32_t>(D)});

    auto side_bias_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, D}, data_types::f32, format::bfyx});
    std::vector<float> side_bias_vals(D, 2.5f);
    set_values<float>(side_bias_mem, side_bias_vals);

    topology topo(
        input_layout("input", layout{ov::PartialShape{-1, H * D}, data_types::f32, format::bfyx}),
        input_layout("side_bias", layout{ov::PartialShape{1, 1, D}, data_types::f32, format::bfyx}),
        data("idx0", idx0_mem),
        data("hd_tail", hd_tail_mem),
        shape_of("shape_of_in", input_info("input"), data_types::i32),
        gather("seq_dim", input_info("shape_of_in"), input_info("idx0"), 0, 1, ov::Shape{1}),
        concatenation("target_shape", {input_info("seq_dim"), input_info("hd_tail")}, 0, data_types::i32),
        reshape("reshaped", input_info("input"), input_info("target_shape"), false, ov::PartialShape{-1, H, D}),
        broadcast("bcast_bias", input_info("side_bias"), input_info("target_shape"), {}, ov::op::BroadcastType::BIDIRECTIONAL),
        eltwise("out", {input_info("reshaped"), input_info("bcast_bias")}, eltwise_mode::sum));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    network net(engine, topo, cfg);
    net.set_input_data("side_bias", side_bias_mem);

    auto shape_of_inst = net.get_primitive("shape_of_in");
    auto target_shape_inst = net.get_primitive("target_shape");
    auto reshaped_inst = net.get_primitive("reshaped");
    auto bcast_inst = net.get_primitive("bcast_bias");

    EXPECT_TRUE(PrimitiveInstTestHelper::is_value_purely_from_shapes(shape_of_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::is_value_purely_from_shapes(target_shape_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::can_memoize_shape_subgraph(shape_of_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::can_memoize_shape_subgraph(target_shape_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::can_cache_output_layouts(reshaped_inst));
    EXPECT_EQ(PrimitiveInstTestHelper::num_output_layout_shape_roots(reshaped_inst), 1u);
    EXPECT_TRUE(PrimitiveInstTestHelper::can_cache_output_layouts(bcast_inst));
    EXPECT_EQ(PrimitiveInstTestHelper::num_output_layout_shape_roots(bcast_inst), 1u);

    const std::vector<int64_t> schedule = {16, 1, 16, 1, 7, 1, 16};
    const memory* t16_memo_mem = nullptr;
    const memory* t1_memo_mem = nullptr;

    for (size_t step = 0; step < schedule.size(); ++step) {
        const int64_t T = schedule[step];
        std::vector<float> in_vals(static_cast<size_t>(T * H * D));
        for (size_t i = 0; i < in_vals.size(); ++i) {
            in_vals[i] = static_cast<float>((i + step * 3) % 29) * 0.25f;
        }
        auto in_mem = engine.allocate_memory(layout{ov::PartialShape{T, H * D}, data_types::f32, format::bfyx});
        set_values(in_mem, in_vals);
        net.set_input_data("input", in_mem);

        const uint64_t prev_shape_of_hits = PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst);
        const uint64_t prev_target_hits = PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst);

        auto outputs = net.execute();
        auto out_mem = outputs.at("out").get_memory();
        ASSERT_EQ(outputs.at("out").get_layout().get_partial_shape(), (ov::PartialShape{T, H, D})) << "step=" << step;

        const memory* cur_target_mem = target_shape_inst->output_memory_ptr().get();
        ASSERT_NE(cur_target_mem, nullptr);
        if (step == 0) {
            t16_memo_mem = cur_target_mem;
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), 0u);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), 0u);
        } else if (step == 1) {
            t1_memo_mem = cur_target_mem;
            EXPECT_NE(t16_memo_mem, t1_memo_mem);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), 0u);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), 0u);
        } else if (T == 16) {
            EXPECT_EQ(cur_target_mem, t16_memo_mem) << "step=" << step;
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), prev_shape_of_hits + 1) << "step=" << step;
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), prev_target_hits + 1) << "step=" << step;
        } else if (T == 1) {
            EXPECT_EQ(cur_target_mem, t1_memo_mem) << "step=" << step;
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), prev_shape_of_hits + 1) << "step=" << step;
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), prev_target_hits + 1) << "step=" << step;
        } else if (T == 7) {
            EXPECT_NE(cur_target_mem, t16_memo_mem);
            EXPECT_NE(cur_target_mem, t1_memo_mem);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), prev_shape_of_hits) << "step=" << step;
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), prev_target_hits) << "step=" << step;
        }

        cldnn::mem_lock<float, mem_lock_type::read> out_lock(out_mem, net.get_stream());
        for (size_t i = 0; i < in_vals.size(); ++i) {
            ASSERT_NEAR(out_lock[i], in_vals[i] + 2.5f, 1e-5f) << "step=" << step << " i=" << i;
        }
    }
}

TEST(update_shape_test, runtime_contiguous_crop_subbuffer_onednn_fc_mul_and_rms_dq_ping_pong) {
    auto& engine = get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_device) || !engine.use_unified_shared_memory() ||
        !engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Requires USM device allocation and IMMAD/oneDNN support";
    }

    constexpr int64_t D_slice = 256;
    constexpr int64_t D_total = 3 * D_slice;  // 768
    constexpr int64_t w_gs = 128;
    constexpr float eps = 1e-6f;

    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto split_lengths_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    set_values<int64_t>(axis_mem, {2});
    set_values<int64_t>(split_lengths_mem, {D_slice, D_slice, D_slice});

    auto prod_gamma_mem = engine.allocate_memory({ov::PartialShape{1, 1, D_total}, data_types::f16, format::bfyx});
    auto rms0_gamma_mem = engine.allocate_memory({ov::PartialShape{1, 1, D_slice}, data_types::f16, format::bfyx});
    auto rms1_gamma_mem = engine.allocate_memory({ov::PartialShape{1, D_slice}, data_types::f16, format::bfyx});

    std::vector<ov::float16> prod_g(D_total), rms0_g(D_slice), rms1_g(D_slice);
    for (int64_t i = 0; i < D_total; ++i) {
        prod_g[i] = ov::float16(0.75f + static_cast<float>(i % 17) / 64.0f);
    }
    for (int64_t i = 0; i < D_slice; ++i) {
        rms0_g[i] = ov::float16(0.8f + static_cast<float>(i % 13) / 64.0f);
        rms1_g[i] = ov::float16(0.9f + static_cast<float>((i + 5) % 11) / 64.0f);
    }
    set_values(prod_gamma_mem, prod_g);
    set_values(rms0_gamma_mem, rms0_g);
    set_values(rms1_gamma_mem, rms1_g);

    auto w0_mem = engine.allocate_memory({ov::PartialShape{D_slice, D_slice}, data_types::i8, format::bfyx});
    auto ws0_mem = engine.allocate_memory({ov::PartialShape{D_slice, D_slice / w_gs}, data_types::f16, format::bfyx});
    auto w1_mem = engine.allocate_memory({ov::PartialShape{D_slice, D_slice}, data_types::i8, format::bfyx});
    auto ws1_mem = engine.allocate_memory({ov::PartialShape{D_slice, D_slice / w_gs}, data_types::f16, format::bfyx});
    auto wp_mem = engine.allocate_memory({ov::PartialShape{D_slice, D_slice}, data_types::f16, format::bfyx});

    std::vector<int8_t> w0_v(D_slice * D_slice), w1_v(D_slice * D_slice);
    std::vector<ov::float16> ws0_v(D_slice * (D_slice / w_gs)), ws1_v(D_slice * (D_slice / w_gs));
    std::vector<ov::float16> wp_v(D_slice * D_slice);
    for (size_t i = 0; i < w0_v.size(); ++i) {
        w0_v[i] = static_cast<int8_t>(static_cast<int>((i * 7 + 3) % 15) - 7);
        w1_v[i] = static_cast<int8_t>(static_cast<int>((i * 11 + 5) % 15) - 7);
        wp_v[i] = ov::float16(static_cast<float>(static_cast<int>((i * 5 + 1) % 13) - 6) / 64.0f);
    }
    for (size_t i = 0; i < ws0_v.size(); ++i) {
        ws0_v[i] = ov::float16(0.015625f + static_cast<float>(i % 4) * 0.00390625f);
        ws1_v[i] = ov::float16(0.015625f + static_cast<float>((i + 1) % 4) * 0.00390625f);
    }
    set_values(w0_mem, w0_v);
    set_values(ws0_mem, ws0_v);
    set_values(w1_mem, w1_v);
    set_values(ws1_mem, ws1_v);
    set_values(wp_mem, wp_v);

    dynamic_quantize::Attributes dq_cfg;
    dq_cfg.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    dq_cfg.quantization_dt = data_types::i8;
    dq_cfg.scale_dt = data_types::f16;
    dq_cfg.zp_dt = data_types::dynamic;
    dq_cfg.group_sizes = {1, 1, static_cast<uint64_t>(w_gs)};
    dq_cfg.scales_zp_output_order = {0, 1, 2};
    dq_cfg.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

    dynamic_quantize::Attributes dq_cfg_2d = dq_cfg;
    dq_cfg_2d.group_sizes = {1, static_cast<uint64_t>(w_gs)};
    dq_cfg_2d.scales_zp_output_order = {0, 1};

    for (bool use_variadic_split : {false, true}) {
        auto sym_t = std::make_shared<ov::Symbol>();
        ov::Dimension dim_t(-1);
        dim_t.set_symbol(sym_t);
        const ov::PartialShape in_ps{1, dim_t, D_total};
        const ov::PartialShape ple_ps{1, dim_t, D_slice};

        topology topo;
        topo.add(input_layout("input", layout{in_ps, data_types::f16, format::bfyx}));
        topo.add(input_layout("ple_in", layout{ple_ps, data_types::f16, format::bfyx}));
        topo.add(data("axis", axis_mem));
        topo.add(data("prod_gamma", prod_gamma_mem));
        topo.add(data("rms0_gamma", rms0_gamma_mem));
        topo.add(data("rms1_gamma", rms1_gamma_mem));
        topo.add(data("w0", w0_mem));
        topo.add(data("ws0", ws0_mem));
        topo.add(data("w1", w1_mem));
        topo.add(data("ws1", ws1_mem));
        topo.add(data("wp", wp_mem));
        topo.add(rms("prod_norm", input_info("input"), input_info("prod_gamma"), eps));

        if (use_variadic_split) {
            topo.add(data("split_lengths", split_lengths_mem));
            for (int idx = 0; idx < 3; ++idx) {
                topo.add(crop("split" + std::to_string(idx),
                              {input_info("prod_norm"), input_info("axis"), input_info("split_lengths")},
                              tensor(1),
                              tensor(0),
                              crop_ngraph_op_mode::variadic_split,
                              idx,
                              2));
            }
        } else {
            for (int idx = 0; idx < 3; ++idx) {
                topo.add(crop("split" + std::to_string(idx),
                              {input_info("prod_norm"), input_info("axis")},
                              tensor(1),
                              tensor(0),
                              crop_ngraph_op_mode::split,
                              idx,
                              2,
                              3));
            }
        }

        // Branch 0: split0 -> RMS+DQ (3D) -> FC0
        topo.add(rms("rms0", input_info("split0"), input_info("rms0_gamma"), eps));
        topo.add(dynamic_quantize("dq0", input_info("rms0"), dq_cfg));
        topo.add(fully_connected("fc0",
                                 input_info("dq0", 0),
                                 "w0",
                                 "",
                                 "ws0",
                                 "",
                                 input_info("dq0", 1),
                                 input_info(),
                                 input_info(),
                                 data_types::f16,
                                 3,
                                 2));

        // Branch 1: split1 -> optimized Reshape (2D) -> RMS+DQ (2D) -> FC1 -> Reshape (3D)
        topo.add(reshape("r1_2d", input_info("split1"), false, {-1, D_slice}, ov::PartialShape{-1, D_slice}, reshape::reshape_mode::base));
        topo.add(rms("rms1", input_info("r1_2d"), input_info("rms1_gamma"), eps));
        topo.add(dynamic_quantize("dq1", input_info("rms1"), dq_cfg_2d));
        topo.add(fully_connected("fc1",
                                 input_info("dq1", 0),
                                 "w1",
                                 "",
                                 "ws1",
                                 "",
                                 input_info("dq1", 1),
                                 input_info(),
                                 input_info(),
                                 data_types::f16,
                                 2,
                                 2));
        topo.add(reshape("r1_3d", input_info("fc1"), false, {1, -1, D_slice}, ov::PartialShape{1, -1, D_slice}, reshape::reshape_mode::base));

        // Branch 2: oneDNN FC(ple_in) + fused binary_mul(split2) (must NOT overwrite split2 in-place)
        topo.add(fully_connected("fc_ple", input_info("ple_in"), "wp", "", data_types::f16, 3, 2));
        topo.add(eltwise("ple_gated", {input_info("fc_ple"), input_info("split2")}, eltwise_mode::prod, data_types::f16));

        topo.add(eltwise("sum01", {input_info("fc0"), input_info("r1_3d")}, eltwise_mode::sum, data_types::f16));
        topo.add(eltwise("sum012", {input_info("sum01"), input_info("ple_gated")}, eltwise_mode::sum, data_types::f16));
        topo.add(reorder("out_f32", input_info("sum012"), layout{ov::PartialShape{1, -1, D_slice}, data_types::f32, format::bfyx}));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network net(engine, topo, cfg);

        auto prod_inst = net.get_primitive("prod_norm");
        auto s0_inst = net.get_primitive("split0");
        auto s1_inst = net.get_primitive("split1");
        auto s2_inst = net.get_primitive("split2");
        auto fc_ple_inst = net.get_primitive("fc_ple");

        EXPECT_TRUE(s0_inst->get_node().as<crop>().can_runtime_contiguous_subbuffer());
        EXPECT_TRUE(s1_inst->get_node().as<crop>().can_runtime_contiguous_subbuffer());
        EXPECT_TRUE(s2_inst->get_node().as<crop>().can_runtime_contiguous_subbuffer());
        EXPECT_FALSE(s0_inst->get_node().can_be_optimized());
        EXPECT_FALSE(s1_inst->get_node().can_be_optimized());
        EXPECT_FALSE(s2_inst->get_node().can_be_optimized());
        EXPECT_EQ(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(fc_ple_inst->get_node()), -1);

        const std::vector<int64_t> schedule = {16, 1, 1, 32, 1};
        const memory* prev_t1_s1_mem = nullptr;

        for (size_t step = 0; step < schedule.size(); ++step) {
            const int64_t T = schedule[step];
            auto in_mem = engine.allocate_memory(layout{ov::PartialShape{1, T, D_total}, data_types::f16, format::bfyx});
            auto ple_mem = engine.allocate_memory(layout{ov::PartialShape{1, T, D_slice}, data_types::f16, format::bfyx});

            std::vector<ov::float16> in_v(static_cast<size_t>(T * D_total));
            std::vector<ov::float16> ple_v(static_cast<size_t>(T * D_slice));
            for (size_t i = 0; i < in_v.size(); ++i) {
                in_v[i] = ov::float16(static_cast<float>(static_cast<int>((i * 13 + step * 7 + 3) % 83) - 41) / 32.0f);
            }
            for (size_t i = 0; i < ple_v.size(); ++i) {
                ple_v[i] = ov::float16(static_cast<float>(static_cast<int>((i * 9 + step * 5 + 1) % 71) - 35) / 32.0f);
            }
            set_values(in_mem, in_v);
            set_values(ple_mem, ple_v);

            net.set_input_data("input", in_mem);
            net.set_input_data("ple_in", ple_mem);
            auto outs = net.execute();

            if (T == 1) {
                EXPECT_TRUE(s0_inst->can_be_optimized()) << "vsplit=" << use_variadic_split << " step=" << step;
                EXPECT_TRUE(s1_inst->can_be_optimized()) << "vsplit=" << use_variadic_split << " step=" << step;
                EXPECT_TRUE(s2_inst->can_be_optimized()) << "vsplit=" << use_variadic_split << " step=" << step;
                EXPECT_TRUE(static_cast<crop_inst*>(s0_inst.get())->is_contiguous_subbuffer_active());
                EXPECT_TRUE(static_cast<crop_inst*>(s1_inst.get())->is_contiguous_subbuffer_active());
                EXPECT_TRUE(static_cast<crop_inst*>(s2_inst.get())->is_contiguous_subbuffer_active());

                const auto* base_ptr = static_cast<const uint8_t*>(prod_inst->output_memory_ptr()->buffer_ptr());
                ASSERT_NE(base_ptr, nullptr);
                EXPECT_EQ(static_cast<const uint8_t*>(s0_inst->output_memory_ptr()->buffer_ptr()), base_ptr);
                EXPECT_EQ(static_cast<const uint8_t*>(s1_inst->output_memory_ptr()->buffer_ptr()),
                          base_ptr + static_cast<size_t>(D_slice) * sizeof(ov::float16));
                EXPECT_EQ(static_cast<const uint8_t*>(s2_inst->output_memory_ptr()->buffer_ptr()),
                          base_ptr + static_cast<size_t>(2 * D_slice) * sizeof(ov::float16));
                if (step == 1) {
                    prev_t1_s1_mem = s1_inst->output_memory_ptr().get();
                } else if (step == 2) {
                    EXPECT_EQ(s1_inst->output_memory_ptr().get(), prev_t1_s1_mem);
                }
            } else {
                EXPECT_FALSE(s0_inst->can_be_optimized()) << "vsplit=" << use_variadic_split << " step=" << step;
                EXPECT_FALSE(s1_inst->can_be_optimized()) << "vsplit=" << use_variadic_split << " step=" << step;
                EXPECT_FALSE(s2_inst->can_be_optimized()) << "vsplit=" << use_variadic_split << " step=" << step;
                EXPECT_FALSE(static_cast<crop_inst*>(s0_inst.get())->is_contiguous_subbuffer_active());
                EXPECT_FALSE(static_cast<crop_inst*>(s1_inst.get())->is_contiguous_subbuffer_active());
                EXPECT_FALSE(static_cast<crop_inst*>(s2_inst.get())->is_contiguous_subbuffer_active());
            }

            // Exact CPU reference across T = 16 -> 1 -> 1 -> 32 -> 1
            const bool dq_skipped = (static_cast<size_t>(T) <= cfg.get_dynamic_quantization_threshold());
            auto quant_row_if_needed = [&](std::vector<float>& row) {
                if (dq_skipped) {
                    return;
                }
                for (int64_t g = 0; g < D_slice / w_gs; ++g) {
                    float max_abs = 0.0f;
                    for (int64_t j = 0; j < w_gs; ++j) {
                        max_abs = std::max(max_abs, std::fabs(row[g * w_gs + j]));
                    }
                    const float sc = max_abs > 0.0f ? static_cast<float>(ov::float16(max_abs / 127.0f)) : 0.0f;
                    for (int64_t j = 0; j < w_gs; ++j) {
                        row[g * w_gs + j] = sc > 0.0f ? (std::clamp(std::nearbyint(row[g * w_gs + j] / sc), -127.0f, 127.0f) * sc) : 0.0f;
                    }
                }
            };

            cldnn::mem_lock<float, mem_lock_type::read> gpu_out(outs.at("out_f32").get_memory(), net.get_stream());
            ASSERT_EQ(outs.at("out_f32").get_layout().count(), static_cast<size_t>(T * D_slice));
            ASSERT_GE(gpu_out.size(), static_cast<size_t>(T * D_slice));

            const float abs_tol = dq_skipped ? 0.05f : 0.15f;
            const float rel_tol = dq_skipped ? 0.02f : 0.04f;
            std::vector<float> prod_row(D_total), r0_row(D_slice), r1_row(D_slice);
            for (int64_t t = 0; t < T; ++t) {
                double sq_prod = 0.0;
                for (int64_t c = 0; c < D_total; ++c) {
                    const float v = static_cast<float>(in_v[t * D_total + c]);
                    sq_prod += static_cast<double>(v) * static_cast<double>(v);
                }
                const float inv_prod = 1.0f / std::sqrt(static_cast<float>(sq_prod / static_cast<double>(D_total)) + eps);
                for (int64_t c = 0; c < D_total; ++c) {
                    prod_row[c] = static_cast<float>(
                        ov::float16(static_cast<float>(in_v[t * D_total + c]) * inv_prod * static_cast<float>(prod_g[c])));
                }

                double sq0 = 0.0, sq1 = 0.0;
                for (int64_t d = 0; d < D_slice; ++d) {
                    sq0 += static_cast<double>(prod_row[d]) * static_cast<double>(prod_row[d]);
                    sq1 += static_cast<double>(prod_row[D_slice + d]) * static_cast<double>(prod_row[D_slice + d]);
                }
                const float inv0 = 1.0f / std::sqrt(static_cast<float>(sq0 / static_cast<double>(D_slice)) + eps);
                const float inv1 = 1.0f / std::sqrt(static_cast<float>(sq1 / static_cast<double>(D_slice)) + eps);
                for (int64_t d = 0; d < D_slice; ++d) {
                    r0_row[d] = static_cast<float>(ov::float16(prod_row[d] * inv0 * static_cast<float>(rms0_g[d])));
                    r1_row[d] = static_cast<float>(ov::float16(prod_row[D_slice + d] * inv1 * static_cast<float>(rms1_g[d])));
                }
                quant_row_if_needed(r0_row);
                quant_row_if_needed(r1_row);

                for (int64_t n = 0; n < D_slice; ++n) {
                    double acc0 = 0.0, acc1 = 0.0, acc_ple = 0.0;
                    for (int64_t k = 0; k < D_slice; ++k) {
                        const float deq0 = static_cast<float>(w0_v[n * D_slice + k]) *
                                           static_cast<float>(ws0_v[n * (D_slice / w_gs) + (k / w_gs)]);
                        const float deq1 = static_cast<float>(w1_v[n * D_slice + k]) *
                                           static_cast<float>(ws1_v[n * (D_slice / w_gs) + (k / w_gs)]);
                        acc0 += static_cast<double>(r0_row[k]) * static_cast<double>(deq0);
                        acc1 += static_cast<double>(r1_row[k]) * static_cast<double>(deq1);
                        acc_ple += static_cast<double>(static_cast<float>(ple_v[t * D_slice + k])) *
                                   static_cast<double>(static_cast<float>(wp_v[n * D_slice + k]));
                    }
                    const float y0 = static_cast<float>(ov::float16(static_cast<float>(acc0)));
                    const float y1 = static_cast<float>(ov::float16(static_cast<float>(acc1)));
                    const float y_ple = static_cast<float>(
                        ov::float16(static_cast<float>(ov::float16(static_cast<float>(acc_ple))) * prod_row[2 * D_slice + n]));
                    const float ref = static_cast<float>(ov::float16(static_cast<float>(ov::float16(y0 + y1)) + y_ple));
                    const float got = gpu_out[t * D_slice + n];
                    ASSERT_NEAR(got, ref, std::max(abs_tol, std::fabs(ref) * rel_tol))
                        << "vsplit=" << use_variadic_split << " step=" << step << " T=" << T << " t=" << t << " n=" << n;
                }
            }
        }
    }
}
}  // update_shape_test
