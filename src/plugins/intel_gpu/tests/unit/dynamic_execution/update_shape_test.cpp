// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/broadcast.hpp>
#include <intel_gpu/primitives/concatenation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/gather.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/non_zero.hpp>
#include <intel_gpu/primitives/paged_attention.hpp>
#include <intel_gpu/primitives/reduce.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/rms.hpp>
#include <intel_gpu/primitives/shape_of.hpp>
#include <vector>

#include "crop_inst.h"
#include "dpas_backend_test_helper.h"
#include "openvino/core/symbol.hpp"
#include "primitive_inst.h"
#include "primitive_inst_test_helper.h"
#include "program_helpers.h"
#include "program_wrapper.h"
#include "random_generator.hpp"
#include "test_utils.h"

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

    auto key_cache_mem_layout = layout{ov::PartialShape{1, 2, 16, 64}, data_types::f16, format::bfyx};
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
    auto key_cache_layout = layout{ov::PartialShape{-1, 2, 16, 64}, data_types::f16, format::bfyx};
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

    // MIXED with token_type_ids stays on the DPAS kernel of the lane, which reads token_type_ids itself. The K page is
    // token-major everywhere (paged_attention.hpp).
    const auto backend = tests::expected_dpas_backend(engine);
    const bool dpas_mixed = backend == tests::dpas_backend::ocl;
    auto key_cache_mem_layout = layout{ov::PartialShape{2, 2, 16, 64}, data_types::f16, format::bfyx};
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

    auto token_type_ids_layout = layout{ov::PartialShape{9}, data_types::i32, format::bfyx};
    auto token_type_ids_mem = engine.allocate_memory(token_type_ids_layout);
    set_values(token_type_ids_mem, {0, 0, 0, 0, 0, 0, 0, 0, 0});

    auto qq_bias_layout = layout{ov::PartialShape{16}, data_types::u8, format::bfyx};
    auto qq_bias_mem = engine.allocate_memory(qq_bias_layout);
    auto qq_bias_begins_layout = layout{ov::PartialShape{2}, data_types::i32, format::bfyx};
    auto qq_bias_begins_mem = engine.allocate_memory(qq_bias_begins_layout);

    auto query_layout = layout{ov::PartialShape{-1, 128}, data_types::f16, format::bfyx};
    auto key_layout = query_layout;
    auto value_layout = query_layout;
    auto key_cache_layout = layout{ov::PartialShape{-1, 2, 16, 64}, data_types::f16, format::bfyx};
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

    // Allocation-time and execution-time DPAS / non-DPAS decisions must agree; a mismatch shows up
    // as the wrong buffer count.
    ASSERT_EQ(intermediate_mems.size(), dpas_mixed ? 4u : 7u);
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

TEST(update_shape_test, shape_info_follows_more_shapes_than_it_keeps) {
    auto& engine = get_test_engine();
    // the reduction over the features reads the feature count from shape_info, so stale words change the result
    topology topology(input_layout("input", layout{ov::PartialShape{-1, -1}, data_types::f32, format::bfyx}),
                      reduce("output", input_info("input"), reduce_mode::mean, {1}, true));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network network(engine, topology, config);

    tests::random_generator rg(GET_SUITE_NAME);
    // enough distinct shapes to replace every device copy and to reuse the staging slots of shape_info,
    // then shapes that alternate so that a device copy which is still kept is bound again
    std::vector<int64_t> feature_counts;
    for (int repeat = 0; repeat < 2; ++repeat) {
        for (int64_t features = 1; features <= 20; ++features) {
            feature_counts.push_back(features);
        }
    }
    feature_counts.insert(feature_counts.end(), {3, 5, 3, 5, 20, 3});

    constexpr int64_t batch = 2;
    for (size_t step = 0; step < feature_counts.size(); ++step) {
        const auto features = feature_counts[step];
        auto input_data = rg.generate_random_1d<float>(batch * features, -1, 1);
        auto input_mem = engine.allocate_memory(layout{ov::PartialShape{batch, features}, data_types::f32, format::bfyx});
        set_values(input_mem, input_data);
        network.set_input_data("input", input_mem);

        auto outputs = network.execute();
        auto output_mem = outputs.at("output").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
        // the buffer can be preallocated for a larger shape
        ASSERT_GE(output_ptr.size(), static_cast<size_t>(batch));
        for (int64_t b = 0; b < batch; ++b) {
            float sum = 0.f;
            for (int64_t f = 0; f < features; ++f) {
                sum += input_data[b * features + f];
            }
            ASSERT_NEAR(output_ptr[b], sum / features, 1e-5f) << "step " << step << ", features " << features << ", batch " << b;
        }
    }
}

TEST(update_shape_test, steady_state_in_place_crop_reshape_rebinds_buffer_and_preserves_values) {
    auto& engine = get_test_engine();

    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto split_lengths_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    set_values<int64_t>(axis_mem, {2});
    set_values<int64_t>(split_lengths_mem, {4, 4, 4});

    topology topo(
        input_layout("input", layout{ov::PartialShape{-1, 1, 12}, data_types::f32, format::bfyx}),
        data("axis", axis_mem),
        data("split_lengths", split_lengths_mem),
        crop("split0", {input_info("input"), input_info("axis"), input_info("split_lengths")}, tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 0, 2),
        crop("split1", {input_info("input"), input_info("axis"), input_info("split_lengths")}, tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 1, 2),
        crop("split2", {input_info("input"), input_info("axis"), input_info("split_lengths")}, tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 2, 2),
        reshape("r0", input_info("split0"), false, {-1, 2, 2}, ov::PartialShape{-1, 2, 2}, reshape::reshape_mode::base),
        reshape("r1", input_info("split1"), false, {-1, 2, 2}, ov::PartialShape{-1, 2, 2}, reshape::reshape_mode::base),
        reshape("r2", input_info("split2"), false, {-1, 2, 2}, ov::PartialShape{-1, 2, 2}, reshape::reshape_mode::base),
        eltwise("sum01", {input_info("r0"), input_info("r1")}, eltwise_mode::sum),
        eltwise("sum012", {input_info("sum01"), input_info("r2")}, eltwise_mode::sum),
        reorder("output", input_info("sum012"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topo, config);

    auto run_step = [&](int64_t seq_len, float base_val, cldnn::memory::ptr reuse_mem = nullptr) {
        auto mem = reuse_mem ? reuse_mem : engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, 12}, data_types::f32, format::bfyx});
        std::vector<float> vals(static_cast<size_t>(seq_len * 12));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = base_val + static_cast<float>(i);
        }
        set_values(mem, vals);
        net.set_input_data("input", mem);
        auto outputs = net.execute();
        auto out_mem = outputs.at("output").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        EXPECT_EQ(out_ptr.size(), static_cast<size_t>(seq_len * 4));
        for (int64_t t = 0; t < seq_len; ++t) {
            for (int64_t c = 0; c < 4; ++c) {
                const float expected = vals[t * 12 + c] + vals[t * 12 + 4 + c] + vals[t * 12 + 8 + c];
                EXPECT_NEAR(out_ptr[t * 4 + c], expected, 1e-4f) << "seq_len=" << seq_len << " t=" << t << " c=" << c;
            }
        }
        return mem;
    };

    // Prefill (T=4) -> Decode 1 (T=1) -> Decode 2 (T=1, same buffer) -> Decode 3 (T=1, newly allocated buffer)
    run_step(4, 1.0f);
    auto decode_buf_a = run_step(1, 10.0f);
    EXPECT_TRUE(net.get_primitive("split1")->can_be_optimized());
    EXPECT_TRUE(net.get_primitive("split2")->can_be_optimized());
    run_step(1, 25.0f, decode_buf_a);
    run_step(1, -7.5f, nullptr);
}

TEST(update_shape_test, paged_attention_preserves_current_shape_infer_deps) {
    auto& engine = get_test_engine();
    auto dyn_f16 = layout{ov::PartialShape{-1, 128}, data_types::f16, format::bfyx};
    auto cache_f16 = layout{ov::PartialShape{-1, 2, 64, 16}, data_types::f16, format::bfyx};
    auto dyn_i32 = layout{ov::PartialShape::dynamic(1), data_types::i32, format::bfyx};
    auto scalar_f16 = layout{ov::PartialShape{1}, data_types::f16, format::bfyx};
    auto scalar_i32 = layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    auto empty_f16 = layout{ov::PartialShape{0}, data_types::f16, format::bfyx};
    auto empty_i32 = layout{ov::PartialShape{0}, data_types::i32, format::bfyx};

    auto make_pa_topo = [&](size_t num_outputs) {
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
        pa_prim.num_outputs = num_outputs;
        pa_prim.is_key_by_channel = true;

        topology topo;
        topo.add(input_layout("query", dyn_f16), input_layout("key", dyn_f16), input_layout("value", dyn_f16));
        topo.add(input_layout("key_cache", cache_f16), input_layout("value_cache", layout{ov::PartialShape{-1, 2, 16, 64}, data_types::f16, format::bfyx}));
        topo.add(input_layout("past_lens", dyn_i32), input_layout("subsequence_begins", dyn_i32));
        topo.add(input_layout("block_indices", dyn_i32), input_layout("block_indices_begins", dyn_i32));
        topo.add(input_layout("scale", scalar_f16), input_layout("sliding_window", scalar_i32), input_layout("alibi", empty_f16));
        topo.add(input_layout("max_context_len", scalar_i32), input_layout("score_aggregation_window", empty_i32));
        topo.add(input_layout("rotated_block_indices", scalar_i32),
                 input_layout("rotation_deltas", layout{ov::PartialShape{1, 1}, data_types::i32, format::bfyx}),
                 input_layout("rotation_trig_lut", layout{ov::PartialShape{1, 1}, data_types::f32, format::bfyx}));
        topo.add(input_layout("xattention_threshold", layout{ov::PartialShape{1}, data_types::f32, format::bfyx}),
                 input_layout("xattention_block_size", layout{ov::PartialShape{}, data_types::i32, format::bfyx}),
                 input_layout("xattention_stride", layout{ov::PartialShape{}, data_types::i32, format::bfyx}));
        topo.add(input_layout("sinks", layout{ov::PartialShape{0, 0, 0, 0}, data_types::f32, format::bfyx}));
        topo.add(input_layout("adaptive_rkv_start_size", layout{ov::PartialShape{}, data_types::i32, format::bfyx}),
                 input_layout("adaptive_rkv_evictable_sizes", scalar_i32),
                 input_layout("adaptive_rkv_diversity_block_set_indices", scalar_i32),
                 input_layout("adaptive_rkv_diversity_block_set_indices_begins", scalar_i32));
        topo.add(input_layout("token_type_ids", scalar_i32),
                 input_layout("qq_bias", layout{ov::PartialShape{16}, data_types::u8, format::bfyx}),
                 input_layout("qq_bias_begins", layout{ov::PartialShape{2}, data_types::i32, format::bfyx}));
        topo.add(pa_prim);
        return topo;
    };

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    const std::vector<size_t> current_master_deps{5, 6, 12, 17, 18};
    network net_no_scores(engine, make_pa_topo(1), cfg);
    const auto& pa_no_scores = net_no_scores.get_primitive("paged_attention")->get_node();
    EXPECT_EQ(pa_no_scores.get_shape_infer_dependencies(), current_master_deps);
    EXPECT_FALSE(pa_no_scores.get_lockable_input_ids().empty());

    network net_with_scores(engine, make_pa_topo(2), cfg);
    const auto& pa_with_scores = net_with_scores.get_primitive("paged_attention")->get_node();
    EXPECT_EQ(pa_with_scores.get_shape_infer_dependencies(), current_master_deps);
}

TEST(update_shape_test, multi_slot_shape_info_and_lru_eviction_ping_pong) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    constexpr int64_t hidden_size = 64;
    constexpr float epsilon = 1e-5f;

    auto gamma1_vals = rg.generate_random_1d<ov::float16>(hidden_size, 0.5f, 1.5f);
    auto gamma2_vals = rg.generate_random_1d<ov::float16>(hidden_size, 0.5f, 1.5f);
    auto gamma1_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, hidden_size}, data_types::f16, format::bfyx});
    auto gamma2_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, hidden_size}, data_types::f16, format::bfyx});
    set_values(gamma1_mem, gamma1_vals);
    set_values(gamma2_mem, gamma2_vals);

    topology topo(input_layout("input", layout{ov::PartialShape{-1, 1, hidden_size}, data_types::f16, format::bfyx}),
                  input_layout("residual", layout{ov::PartialShape{-1, 1, hidden_size}, data_types::f16, format::bfyx}),
                  data("gamma1", gamma1_mem),
                  data("gamma2", gamma2_mem),
                  rms("rms1", input_info("input"), input_info("gamma1"), epsilon),
                  activation("act1", input_info("rms1"), activation_func::relu),
                  eltwise("sum1", {input_info("act1"), input_info("residual")}, eltwise_mode::sum),
                  rms("rms2", input_info("sum1"), input_info("gamma2"), epsilon),
                  reorder("output", input_info("rms2"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    network net(engine, topo, config);
    const bool staged_to_device = should_stage_shape_info_to_device(engine, net.get_stream());
    const auto all_ids = net.get_all_primitive_ids();
    const primitive_id rms2_id = std::find(all_ids.begin(), all_ids.end(), "rms2") != all_ids.end() ? primitive_id("rms2") : primitive_id("output");
    auto rms2_inst = net.get_primitive(rms2_id);
    ASSERT_NE(rms2_inst, nullptr);

    const std::vector<int64_t> seq_schedule = {16, 1, 32, 1, 64, 16, 8, 48, 24, 40, 56, 72, 1, 1};
    std::vector<const void*> observed_shape_ptrs;
    observed_shape_ptrs.reserve(seq_schedule.size());

    for (size_t step = 0; step < seq_schedule.size(); ++step) {
        const int64_t seq_len = seq_schedule[step];
        const size_t elem_count = static_cast<size_t>(seq_len * hidden_size);
        std::vector<ov::float16> input_vals(elem_count);
        std::vector<ov::float16> residual_vals(elem_count);
        for (size_t idx = 0; idx < elem_count; ++idx) {
            const float angle = 0.03f * static_cast<float>(idx + step * 17);
            input_vals[idx] = ov::float16(std::sin(angle) * 1.5f);
            residual_vals[idx] = ov::float16(std::cos(angle) * 0.5f);
        }

        auto input_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, hidden_size}, data_types::f16, format::bfyx});
        auto residual_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, hidden_size}, data_types::f16, format::bfyx});
        set_values(input_mem, input_vals);
        set_values(residual_mem, residual_vals);
        net.set_input_data("input", input_mem);
        net.set_input_data("residual", residual_mem);

        auto outputs = net.execute();
        auto output_mem = outputs.at("output").get_memory();
        ASSERT_EQ(outputs.at("output").get_layout().get_partial_shape(), (ov::PartialShape{seq_len, 1, hidden_size}));
        observed_shape_ptrs.push_back(rms2_inst->shape_info_memory_ptr() ? rms2_inst->shape_info_memory_ptr()->buffer_ptr() : nullptr);

        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, net.get_stream());
        for (int64_t token = 0; token < seq_len; ++token) {
            float sum_squares1 = 0.f;
            for (int64_t channel = 0; channel < hidden_size; ++channel) {
                const float value = static_cast<float>(input_vals[token * hidden_size + channel]);
                sum_squares1 += value * value;
            }
            const float inv_rms1 = 1.0f / std::sqrt(sum_squares1 / static_cast<float>(hidden_size) + epsilon);

            std::vector<float> middle(hidden_size);
            float sum_squares2 = 0.f;
            for (int64_t channel = 0; channel < hidden_size; ++channel) {
                const float input = static_cast<float>(input_vals[token * hidden_size + channel]);
                const float gamma1 = static_cast<float>(gamma1_vals[channel]);
                const float residual = static_cast<float>(residual_vals[token * hidden_size + channel]);
                const float value = std::max(0.0f, input * inv_rms1 * gamma1) + residual;
                middle[channel] = value;
                sum_squares2 += value * value;
            }
            const float inv_rms2 = 1.0f / std::sqrt(sum_squares2 / static_cast<float>(hidden_size) + epsilon);

            for (int64_t channel = 0; channel < hidden_size; ++channel) {
                const float expected = middle[channel] * inv_rms2 * static_cast<float>(gamma2_vals[channel]);
                ASSERT_NEAR(output_ptr[token * hidden_size + channel], expected, 1.5e-2f)
                    << "step=" << step << " seq_len=" << seq_len << " token=" << token << " channel=" << channel;
            }
        }
    }

    if (staged_to_device && observed_shape_ptrs[0] != nullptr) {
        EXPECT_NE(observed_shape_ptrs[0], observed_shape_ptrs[1]);
        EXPECT_EQ(observed_shape_ptrs[1], observed_shape_ptrs[3]);
        EXPECT_EQ(observed_shape_ptrs[0], observed_shape_ptrs[5]);
        EXPECT_NE(observed_shape_ptrs[1], observed_shape_ptrs[12]);
        EXPECT_EQ(observed_shape_ptrs[12], observed_shape_ptrs[13]);
    }
}

TEST(update_shape_test, per_inst_impl_and_onednn_cache_fc_ping_pong) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    constexpr int64_t input_size = 128;
    constexpr int64_t output_size = 64;

    auto weights_vals = rg.generate_random_1d<int8_t>(output_size * input_size, -4, 4);
    auto scale_vals = rg.generate_random_1d<ov::float16>(output_size, 0.05f, 0.25f);
    auto weights_mem = engine.allocate_memory(layout{ov::PartialShape{output_size, input_size}, data_types::i8, format::bfyx});
    auto scale_mem = engine.allocate_memory(layout{ov::PartialShape{output_size, 1}, data_types::f16, format::bfyx});
    set_values(weights_mem, weights_vals);
    set_values(scale_mem, scale_vals);

    topology topo(input_layout("input", layout{ov::PartialShape{-1, 1, input_size}, data_types::f16, format::bfyx}),
                  input_layout("residual", layout{ov::PartialShape{-1, 1, output_size}, data_types::f16, format::bfyx}),
                  data("weights", weights_mem),
                  data("scale", scale_mem),
                  fully_connected("fc", input_info("input"), "weights", "", "scale", "", data_types::f16, 3, 2),
                  eltwise("add_res", {input_info("fc"), input_info("residual")}, eltwise_mode::sum),
                  reorder("output", input_info("add_res"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    network net(engine, topo, config);
    const std::vector<int64_t> seq_schedule = {32, 1, 1, 32, 1, 16, 1, 128, 1, 32, 1};
    const primitive_impl* impl_t1_after_warmup = nullptr;

    std::shared_ptr<primitive_inst> fc_inst = nullptr;
    for (const auto& candidate_id : {primitive_id("fc"), primitive_id("add_res"), primitive_id("output")}) {
        try {
            auto candidate = net.get_primitive(candidate_id);
            if (candidate && candidate->get_node().is_type<fully_connected>()) {
                fc_inst = candidate;
                break;
            }
        } catch (...) {
        }
    }
    ASSERT_NE(fc_inst, nullptr);

    for (size_t step = 0; step < seq_schedule.size(); ++step) {
        const int64_t seq_len = seq_schedule[step];
        std::vector<ov::float16> input_vals(static_cast<size_t>(seq_len * input_size));
        std::vector<ov::float16> residual_vals(static_cast<size_t>(seq_len * output_size));
        for (size_t idx = 0; idx < input_vals.size(); ++idx) {
            input_vals[idx] = ov::float16(std::sin(0.05f * static_cast<float>(idx + step * 31)) * 0.5f);
        }
        for (size_t idx = 0; idx < residual_vals.size(); ++idx) {
            residual_vals[idx] = ov::float16(std::cos(0.07f * static_cast<float>(idx + step * 13)) * 0.25f);
        }

        auto input_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, input_size}, data_types::f16, format::bfyx});
        auto residual_mem = engine.allocate_memory(layout{ov::PartialShape{seq_len, 1, output_size}, data_types::f16, format::bfyx});
        set_values(input_mem, input_vals);
        set_values(residual_mem, residual_vals);
        net.set_input_data("input", input_mem);
        net.set_input_data("residual", residual_mem);

        auto outputs = net.execute();
        auto output_mem = outputs.at("output").get_memory();
        ASSERT_EQ(outputs.at("output").get_layout().get_partial_shape(), (ov::PartialShape{seq_len, 1, output_size}));

        if (seq_len == 1 && fc_inst->get_impl() && !fc_inst->get_impl()->is_dynamic()) {
            if (impl_t1_after_warmup == nullptr) {
                impl_t1_after_warmup = fc_inst->get_impl();
            } else {
                EXPECT_EQ(fc_inst->get_impl(), impl_t1_after_warmup) << "step=" << step;
            }
        }

        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, net.get_stream());
        for (int64_t token = 0; token < seq_len; ++token) {
            for (int64_t output = 0; output < output_size; ++output) {
                const float weight_scale = static_cast<float>(scale_vals[output]);
                float accumulated = 0.f;
                for (int64_t input = 0; input < input_size; ++input) {
                    const float value = static_cast<float>(input_vals[token * input_size + input]);
                    const float weight = static_cast<float>(weights_vals[output * input_size + input]) * weight_scale;
                    accumulated += value * weight;
                }
                const float expected = accumulated + static_cast<float>(residual_vals[token * output_size + output]);
                ASSERT_NEAR(output_ptr[token * output_size + output], expected, 6e-2f)
                    << "step=" << step << " seq_len=" << seq_len << " token=" << token << " output=" << output;
            }
        }
    }
}

TEST(update_shape_test, pure_shape_subgraph_memoization_ping_pong) {
    auto& engine = get_test_engine();

    constexpr int64_t hidden = 4;
    constexpr int64_t inner = 8;

    auto index_mem = engine.allocate_memory(layout{ov::PartialShape{1}, data_types::i32, format::bfyx});
    set_values<int32_t>(index_mem, {0});
    auto tail_mem = engine.allocate_memory(layout{ov::PartialShape{2}, data_types::i32, format::bfyx});
    set_values<int32_t>(tail_mem, {static_cast<int32_t>(hidden), static_cast<int32_t>(inner)});
    auto bias_mem = engine.allocate_memory(layout{ov::PartialShape{1, 1, inner}, data_types::f32, format::bfyx});
    set_values<float>(bias_mem, std::vector<float>(inner, 2.5f));

    topology topo(input_layout("input", layout{ov::PartialShape{-1, hidden * inner}, data_types::f32, format::bfyx}),
                  input_layout("side_bias", layout{ov::PartialShape{1, 1, inner}, data_types::f32, format::bfyx}),
                  data("idx0", index_mem),
                  data("shape_tail", tail_mem),
                  shape_of("shape_of_in", input_info("input"), data_types::i32),
                  gather("seq_dim", input_info("shape_of_in"), input_info("idx0"), 0, 1, ov::Shape{1}),
                  concatenation("target_shape", {input_info("seq_dim"), input_info("shape_tail")}, 0, data_types::i32),
                  reshape("reshaped", input_info("input"), input_info("target_shape"), false, ov::PartialShape{-1, hidden, inner}),
                  broadcast("bcast_bias", input_info("side_bias"), input_info("target_shape"), {}, ov::op::BroadcastType::BIDIRECTIONAL),
                  eltwise("out", {input_info("reshaped"), input_info("bcast_bias")}, eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    network net(engine, topo, config);
    net.set_input_data("side_bias", bias_mem);
    auto shape_of_inst = net.get_primitive("shape_of_in");
    auto target_shape_inst = net.get_primitive("target_shape");
    auto reshaped_inst = net.get_primitive("reshaped");
    auto broadcast_inst = net.get_primitive("bcast_bias");
    EXPECT_TRUE(PrimitiveInstTestHelper::is_value_purely_from_shapes(shape_of_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::is_value_purely_from_shapes(target_shape_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::can_memoize_shape_subgraph(shape_of_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::can_memoize_shape_subgraph(target_shape_inst));
    EXPECT_TRUE(PrimitiveInstTestHelper::can_cache_output_layouts(reshaped_inst));
    EXPECT_EQ(PrimitiveInstTestHelper::num_output_layout_shape_roots(reshaped_inst), 1u);
    EXPECT_TRUE(PrimitiveInstTestHelper::can_cache_output_layouts(broadcast_inst));
    EXPECT_EQ(PrimitiveInstTestHelper::num_output_layout_shape_roots(broadcast_inst), 1u);

    const std::vector<int64_t> schedule = {16, 1, 16, 1, 7, 1, 16};
    const memory* length_16_mem = nullptr;
    const memory* length_1_mem = nullptr;
    for (size_t step = 0; step < schedule.size(); ++step) {
        const int64_t sequence = schedule[step];
        std::vector<float> values(static_cast<size_t>(sequence * hidden * inner));
        for (size_t idx = 0; idx < values.size(); ++idx) {
            values[idx] = static_cast<float>((idx + step * 3) % 29) * 0.25f;
        }
        auto input_mem = engine.allocate_memory(layout{ov::PartialShape{sequence, hidden * inner}, data_types::f32, format::bfyx});
        set_values(input_mem, values);
        net.set_input_data("input", input_mem);

        const uint64_t previous_shape_hits = PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst);
        const uint64_t previous_target_hits = PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst);
        auto outputs = net.execute();
        auto output_mem = outputs.at("out").get_memory();
        ASSERT_EQ(outputs.at("out").get_layout().get_partial_shape(), (ov::PartialShape{sequence, hidden, inner}));

        const memory* current_shape_mem = target_shape_inst->output_memory_ptr().get();
        ASSERT_NE(current_shape_mem, nullptr);
        if (step == 0) {
            length_16_mem = current_shape_mem;
        } else if (step == 1) {
            length_1_mem = current_shape_mem;
            EXPECT_NE(length_16_mem, length_1_mem);
        } else if (sequence == 16) {
            EXPECT_EQ(current_shape_mem, length_16_mem);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), previous_shape_hits + 1);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), previous_target_hits + 1);
        } else if (sequence == 1) {
            EXPECT_EQ(current_shape_mem, length_1_mem);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), previous_shape_hits + 1);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), previous_target_hits + 1);
        } else {
            EXPECT_NE(current_shape_mem, length_16_mem);
            EXPECT_NE(current_shape_mem, length_1_mem);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*shape_of_inst), previous_shape_hits);
            EXPECT_EQ(PrimitiveInstTestHelper::get_shape_memo_hit_count(*target_shape_inst), previous_target_hits);
        }

        cldnn::mem_lock<float, mem_lock_type::read> output_lock(output_mem, net.get_stream());
        for (size_t idx = 0; idx < values.size(); ++idx) {
            ASSERT_NEAR(output_lock[idx], values[idx] + 2.5f, 1e-5f) << "step=" << step << " idx=" << idx;
        }
    }
}

TEST(update_shape_test, runtime_contiguous_crop_subbuffer_onednn_fc_mul_and_rms_dq_ping_pong) {
    auto& engine = get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_device) || !engine.use_unified_shared_memory() || !engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Requires USM device allocation and IMMAD/oneDNN support";
    }

    constexpr int64_t D_slice = 256;
    constexpr int64_t D_total = 3 * D_slice;
    constexpr int64_t weight_group_size = 128;
    constexpr float epsilon = 1e-6f;

    auto axis_memory = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto split_lengths_memory = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    set_values<int64_t>(axis_memory, {2});
    set_values<int64_t>(split_lengths_memory, {D_slice, D_slice, D_slice});

    auto product_gamma = engine.allocate_memory({ov::PartialShape{1, 1, D_total}, data_types::f16, format::bfyx});
    auto rms0_gamma = engine.allocate_memory({ov::PartialShape{1, 1, D_slice}, data_types::f16, format::bfyx});
    auto rms1_gamma = engine.allocate_memory({ov::PartialShape{1, D_slice}, data_types::f16, format::bfyx});
    std::vector<ov::float16> product_gamma_values(D_total);
    std::vector<ov::float16> rms0_gamma_values(D_slice);
    std::vector<ov::float16> rms1_gamma_values(D_slice);
    for (int64_t index = 0; index < D_total; ++index) {
        product_gamma_values[static_cast<size_t>(index)] = ov::float16(0.75f + static_cast<float>(index % 17) / 64.0f);
    }
    for (int64_t index = 0; index < D_slice; ++index) {
        rms0_gamma_values[static_cast<size_t>(index)] = ov::float16(0.8f + static_cast<float>(index % 13) / 64.0f);
        rms1_gamma_values[static_cast<size_t>(index)] = ov::float16(0.9f + static_cast<float>((index + 5) % 11) / 64.0f);
    }
    set_values(product_gamma, product_gamma_values);
    set_values(rms0_gamma, rms0_gamma_values);
    set_values(rms1_gamma, rms1_gamma_values);

    auto weights0 = engine.allocate_memory({ov::PartialShape{D_slice, D_slice}, data_types::i8, format::bfyx});
    auto weights0_scales = engine.allocate_memory({ov::PartialShape{D_slice, D_slice / weight_group_size}, data_types::f16, format::bfyx});
    auto weights1 = engine.allocate_memory({ov::PartialShape{D_slice, D_slice}, data_types::i8, format::bfyx});
    auto weights1_scales = engine.allocate_memory({ov::PartialShape{D_slice, D_slice / weight_group_size}, data_types::f16, format::bfyx});
    auto ple_weights = engine.allocate_memory({ov::PartialShape{D_slice, D_slice}, data_types::f16, format::bfyx});
    std::vector<int8_t> weights0_values(D_slice * D_slice);
    std::vector<int8_t> weights1_values(D_slice * D_slice);
    std::vector<ov::float16> weights0_scale_values(D_slice * (D_slice / weight_group_size));
    std::vector<ov::float16> weights1_scale_values(D_slice * (D_slice / weight_group_size));
    std::vector<ov::float16> ple_weight_values(D_slice * D_slice);
    for (size_t index = 0; index < weights0_values.size(); ++index) {
        weights0_values[index] = static_cast<int8_t>(static_cast<int>((index * 7 + 3) % 15) - 7);
        weights1_values[index] = static_cast<int8_t>(static_cast<int>((index * 11 + 5) % 15) - 7);
        ple_weight_values[index] = ov::float16(static_cast<float>(static_cast<int>((index * 5 + 1) % 13) - 6) / 64.0f);
    }
    for (size_t index = 0; index < weights0_scale_values.size(); ++index) {
        weights0_scale_values[index] = ov::float16(0.015625f + static_cast<float>(index % 4) * 0.00390625f);
        weights1_scale_values[index] = ov::float16(0.015625f + static_cast<float>((index + 1) % 4) * 0.00390625f);
    }
    set_values(weights0, weights0_values);
    set_values(weights0_scales, weights0_scale_values);
    set_values(weights1, weights1_values);
    set_values(weights1_scales, weights1_scale_values);
    set_values(ple_weights, ple_weight_values);

    dynamic_quantize::Attributes quantize_3d;
    quantize_3d.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    quantize_3d.quantization_dt = data_types::i8;
    quantize_3d.scale_dt = data_types::f16;
    quantize_3d.zp_dt = data_types::dynamic;
    quantize_3d.group_sizes = {1, 1, static_cast<uint64_t>(weight_group_size)};
    quantize_3d.scales_zp_output_order = {0, 1, 2};
    quantize_3d.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    auto quantize_2d = quantize_3d;
    quantize_2d.group_sizes = {1, static_cast<uint64_t>(weight_group_size)};
    quantize_2d.scales_zp_output_order = {0, 1};

    for (bool use_variadic_split : {false, true}) {
        auto token_symbol = std::make_shared<ov::Symbol>();
        ov::Dimension token_dimension(-1);
        token_dimension.set_symbol(token_symbol);
        const ov::PartialShape input_shape{1, token_dimension, D_total};
        const ov::PartialShape ple_shape{1, token_dimension, D_slice};

        topology topo;
        topo.add(input_layout("input", layout{input_shape, data_types::f16, format::bfyx}));
        topo.add(input_layout("ple_input", layout{ple_shape, data_types::f16, format::bfyx}));
        topo.add(data("axis", axis_memory));
        topo.add(data("split_lengths", split_lengths_memory));
        topo.add(data("product_gamma", product_gamma));
        topo.add(data("rms0_gamma", rms0_gamma));
        topo.add(data("rms1_gamma", rms1_gamma));
        topo.add(data("weights0", weights0));
        topo.add(data("weights0_scales", weights0_scales));
        topo.add(data("weights1", weights1));
        topo.add(data("weights1_scales", weights1_scales));
        topo.add(data("ple_weights", ple_weights));
        topo.add(rms("product_norm", input_info("input"), input_info("product_gamma"), epsilon));

        if (use_variadic_split) {
            for (int index = 0; index < 3; ++index) {
                topo.add(crop("split" + std::to_string(index),
                              {input_info("product_norm"), input_info("axis"), input_info("split_lengths")},
                              tensor(1),
                              tensor(0),
                              crop_ngraph_op_mode::variadic_split,
                              index,
                              2));
            }
        } else {
            for (int index = 0; index < 3; ++index) {
                topo.add(crop("split" + std::to_string(index),
                              {input_info("product_norm"), input_info("axis")},
                              tensor(1),
                              tensor(0),
                              crop_ngraph_op_mode::split,
                              index,
                              2,
                              3));
            }
        }

        topo.add(rms("rms0", input_info("split0"), input_info("rms0_gamma"), epsilon));
        topo.add(dynamic_quantize("dq0", input_info("rms0"), quantize_3d));
        topo.add(fully_connected("fc0",
                                 input_info("dq0", 0),
                                 "weights0",
                                 "",
                                 "weights0_scales",
                                 "",
                                 input_info("dq0", 1),
                                 input_info(),
                                 input_info(),
                                 data_types::f16,
                                 3,
                                 2));
        topo.add(reshape("r1_2d", input_info("split1"), false, {-1, D_slice}, ov::PartialShape{-1, D_slice}, reshape::reshape_mode::base));
        topo.add(rms("rms1", input_info("r1_2d"), input_info("rms1_gamma"), epsilon));
        topo.add(dynamic_quantize("dq1", input_info("rms1"), quantize_2d));
        topo.add(fully_connected("fc1",
                                 input_info("dq1", 0),
                                 "weights1",
                                 "",
                                 "weights1_scales",
                                 "",
                                 input_info("dq1", 1),
                                 input_info(),
                                 input_info(),
                                 data_types::f16,
                                 2,
                                 2));
        topo.add(reshape("r1_3d", input_info("fc1"), false, {1, -1, D_slice}, ov::PartialShape{1, -1, D_slice}, reshape::reshape_mode::base));
        topo.add(fully_connected("fc_ple", input_info("ple_input"), "ple_weights", "", data_types::f16, 3, 2));
        topo.add(eltwise("ple_gated", {input_info("fc_ple"), input_info("split2")}, eltwise_mode::prod, data_types::f16));
        topo.add(eltwise("sum01", {input_info("fc0"), input_info("r1_3d")}, eltwise_mode::sum, data_types::f16));
        topo.add(eltwise("sum012", {input_info("sum01"), input_info("ple_gated")}, eltwise_mode::sum, data_types::f16));
        topo.add(reorder("output", input_info("sum012"), layout{ov::PartialShape{1, -1, D_slice}, data_types::f32, format::bfyx}));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network net(engine, topo, config);

        auto product_instance = net.get_primitive("product_norm");
        auto split0 = net.get_primitive("split0");
        auto split1 = net.get_primitive("split1");
        auto split2 = net.get_primitive("split2");
        auto ple_fc = net.get_primitive("fc_ple");
        EXPECT_TRUE(split0->get_node().as<crop>().can_runtime_contiguous_subbuffer());
        EXPECT_TRUE(split1->get_node().as<crop>().can_runtime_contiguous_subbuffer());
        // split2 is already an in-place crop, so it stays in-place
        EXPECT_FALSE(split2->get_node().as<crop>().can_runtime_contiguous_subbuffer());
        EXPECT_FALSE(split0->get_node().can_be_optimized());
        EXPECT_FALSE(split1->get_node().can_be_optimized());
        EXPECT_TRUE(split2->get_node().can_be_optimized());
        EXPECT_EQ(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(ple_fc->get_node()), -1);

        const std::vector<int64_t> schedule = {16, 1, 1, 32, 1};
        const memory* previous_sequence_one_split1 = nullptr;
        for (size_t step = 0; step < schedule.size(); ++step) {
            const int64_t token_count = schedule[step];
            auto input_memory = engine.allocate_memory(layout{ov::PartialShape{1, token_count, D_total}, data_types::f16, format::bfyx});
            auto ple_memory = engine.allocate_memory(layout{ov::PartialShape{1, token_count, D_slice}, data_types::f16, format::bfyx});
            std::vector<ov::float16> input_values(static_cast<size_t>(token_count * D_total));
            std::vector<ov::float16> ple_values(static_cast<size_t>(token_count * D_slice));
            for (size_t index = 0; index < input_values.size(); ++index) {
                input_values[index] = ov::float16(static_cast<float>(static_cast<int>((index * 13 + step * 7 + 3) % 83) - 41) / 32.0f);
            }
            for (size_t index = 0; index < ple_values.size(); ++index) {
                ple_values[index] = ov::float16(static_cast<float>(static_cast<int>((index * 9 + step * 5 + 1) % 71) - 35) / 32.0f);
            }
            set_values(input_memory, input_values);
            set_values(ple_memory, ple_values);
            net.set_input_data("input", input_memory);
            net.set_input_data("ple_input", ple_memory);
            auto outputs = net.execute();

            if (token_count == 1) {
                for (const auto* split : {split0.get(), split1.get()}) {
                    EXPECT_TRUE(split->can_be_optimized()) << "variadic=" << use_variadic_split << " step=" << step;
                    EXPECT_TRUE(static_cast<crop_inst*>(const_cast<primitive_inst*>(split))->is_contiguous_subbuffer_active());
                }
                const auto* base_ptr = static_cast<const uint8_t*>(product_instance->output_memory_ptr()->buffer_ptr());
                ASSERT_NE(base_ptr, nullptr);
                EXPECT_EQ(static_cast<const uint8_t*>(split0->output_memory_ptr()->buffer_ptr()), base_ptr);
                EXPECT_EQ(static_cast<const uint8_t*>(split1->output_memory_ptr()->buffer_ptr()),
                          base_ptr + static_cast<size_t>(D_slice) * sizeof(ov::float16));
                // The runtime in-place crop logic handles split2, not the contiguous subbuffer
                EXPECT_FALSE(static_cast<crop_inst*>(split2.get())->is_contiguous_subbuffer_active());
                if (step == 1) {
                    previous_sequence_one_split1 = split1->output_memory_ptr().get();
                } else if (step == 2) {
                    EXPECT_EQ(split1->output_memory_ptr().get(), previous_sequence_one_split1);
                }
            } else {
                EXPECT_FALSE(split0->can_be_optimized());
                EXPECT_FALSE(split1->can_be_optimized());
                EXPECT_FALSE(static_cast<crop_inst*>(split0.get())->is_contiguous_subbuffer_active());
                EXPECT_FALSE(static_cast<crop_inst*>(split1.get())->is_contiguous_subbuffer_active());
                EXPECT_FALSE(static_cast<crop_inst*>(split2.get())->is_contiguous_subbuffer_active());
            }

            const bool quantize_skipped = static_cast<size_t>(token_count) <= config.get_dynamic_quantization_threshold();
            auto quantize_row = [&](std::vector<float>& row) {
                if (quantize_skipped) {
                    return;
                }
                for (int64_t group = 0; group < D_slice / weight_group_size; ++group) {
                    float max_absolute = 0.0f;
                    for (int64_t offset = 0; offset < weight_group_size; ++offset) {
                        max_absolute = std::max(max_absolute, std::fabs(row[static_cast<size_t>(group * weight_group_size + offset)]));
                    }
                    const float scale = max_absolute > 0.0f ? static_cast<float>(ov::float16(max_absolute / 127.0f)) : 0.0f;
                    for (int64_t offset = 0; offset < weight_group_size; ++offset) {
                        auto& value = row[static_cast<size_t>(group * weight_group_size + offset)];
                        value = scale > 0.0f ? std::clamp(std::nearbyint(value / scale), -127.0f, 127.0f) * scale : 0.0f;
                    }
                }
            };

            cldnn::mem_lock<float, mem_lock_type::read> gpu_output(outputs.at("output").get_memory(), net.get_stream());
            ASSERT_EQ(outputs.at("output").get_layout().count(), static_cast<size_t>(token_count * D_slice));
            ASSERT_GE(gpu_output.size(), static_cast<size_t>(token_count * D_slice));
            const float absolute_tolerance = quantize_skipped ? 0.05f : 0.15f;
            const float relative_tolerance = quantize_skipped ? 0.02f : 0.04f;
            std::vector<float> product_row(D_total);
            std::vector<float> rms0_row(D_slice);
            std::vector<float> rms1_row(D_slice);
            for (int64_t token = 0; token < token_count; ++token) {
                double product_sum_squares = 0.0;
                for (int64_t channel = 0; channel < D_total; ++channel) {
                    const float value = static_cast<float>(input_values[static_cast<size_t>(token * D_total + channel)]);
                    product_sum_squares += static_cast<double>(value) * static_cast<double>(value);
                }
                const float inverse_product = 1.0f / std::sqrt(static_cast<float>(product_sum_squares / static_cast<double>(D_total)) + epsilon);
                for (int64_t channel = 0; channel < D_total; ++channel) {
                    product_row[static_cast<size_t>(channel)] =
                        static_cast<float>(ov::float16(static_cast<float>(input_values[static_cast<size_t>(token * D_total + channel)]) * inverse_product *
                                                       static_cast<float>(product_gamma_values[static_cast<size_t>(channel)])));
                }

                double rms0_sum_squares = 0.0;
                double rms1_sum_squares = 0.0;
                for (int64_t channel = 0; channel < D_slice; ++channel) {
                    rms0_sum_squares +=
                        static_cast<double>(product_row[static_cast<size_t>(channel)]) * static_cast<double>(product_row[static_cast<size_t>(channel)]);
                    rms1_sum_squares += static_cast<double>(product_row[static_cast<size_t>(D_slice + channel)]) *
                                        static_cast<double>(product_row[static_cast<size_t>(D_slice + channel)]);
                }
                const float inverse_rms0 = 1.0f / std::sqrt(static_cast<float>(rms0_sum_squares / static_cast<double>(D_slice)) + epsilon);
                const float inverse_rms1 = 1.0f / std::sqrt(static_cast<float>(rms1_sum_squares / static_cast<double>(D_slice)) + epsilon);
                for (int64_t channel = 0; channel < D_slice; ++channel) {
                    rms0_row[static_cast<size_t>(channel)] = static_cast<float>(ov::float16(
                        product_row[static_cast<size_t>(channel)] * inverse_rms0 * static_cast<float>(rms0_gamma_values[static_cast<size_t>(channel)])));
                    rms1_row[static_cast<size_t>(channel)] =
                        static_cast<float>(ov::float16(product_row[static_cast<size_t>(D_slice + channel)] * inverse_rms1 *
                                                       static_cast<float>(rms1_gamma_values[static_cast<size_t>(channel)])));
                }
                quantize_row(rms0_row);
                quantize_row(rms1_row);

                for (int64_t output = 0; output < D_slice; ++output) {
                    double accumulator0 = 0.0;
                    double accumulator1 = 0.0;
                    double accumulator_ple = 0.0;
                    for (int64_t input = 0; input < D_slice; ++input) {
                        const float dequantized0 =
                            static_cast<float>(weights0_values[static_cast<size_t>(output * D_slice + input)]) *
                            static_cast<float>(weights0_scale_values[static_cast<size_t>(output * (D_slice / weight_group_size) + input / weight_group_size)]);
                        const float dequantized1 =
                            static_cast<float>(weights1_values[static_cast<size_t>(output * D_slice + input)]) *
                            static_cast<float>(weights1_scale_values[static_cast<size_t>(output * (D_slice / weight_group_size) + input / weight_group_size)]);
                        accumulator0 += static_cast<double>(rms0_row[static_cast<size_t>(input)]) * static_cast<double>(dequantized0);
                        accumulator1 += static_cast<double>(rms1_row[static_cast<size_t>(input)]) * static_cast<double>(dequantized1);
                        accumulator_ple += static_cast<double>(static_cast<float>(ple_values[static_cast<size_t>(token * D_slice + input)])) *
                                           static_cast<double>(static_cast<float>(ple_weight_values[static_cast<size_t>(output * D_slice + input)]));
                    }
                    const float output0 = static_cast<float>(ov::float16(static_cast<float>(accumulator0)));
                    const float output1 = static_cast<float>(ov::float16(static_cast<float>(accumulator1)));
                    const float ple_output = static_cast<float>(ov::float16(static_cast<float>(ov::float16(static_cast<float>(accumulator_ple))) *
                                                                            product_row[static_cast<size_t>(2 * D_slice + output)]));
                    const float reference = static_cast<float>(ov::float16(static_cast<float>(ov::float16(output0 + output1)) + ple_output));
                    ASSERT_NEAR(gpu_output[static_cast<size_t>(token * D_slice + output)],
                                reference,
                                std::max(absolute_tolerance, std::fabs(reference) * relative_tolerance))
                        << "variadic=" << use_variadic_split << " step=" << step << " tokens=" << token_count << " token=" << token << " output=" << output;
                }
            }
        }
    }
}

TEST(update_shape_test, export_import_keeps_contiguous_split_aliasing) {
    auto& engine = get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_device) || !engine.use_unified_shared_memory()) {
        GTEST_SKIP() << "Requires USM device allocation";
    }

    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto split_lengths_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    set_values<int64_t>(axis_mem, {2});
    set_values<int64_t>(split_lengths_mem, {4, 4, 4});

    // every build needs its own topology: a build moves the constants out of the data primitives
    auto make_topology = [&]() {
        return topology(
            input_layout("input", layout{ov::PartialShape{1, -1, 12}, data_types::f32, format::bfyx}),
            data("axis", axis_mem),
            data("split_lengths", split_lengths_mem),
            // a crop of a network input is never aliased, so split the output of a primitive
            activation("norm", input_info("input"), activation_func::abs),
            crop("split0", {input_info("norm"), input_info("axis"), input_info("split_lengths")}, tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 0, 2),
            crop("split1", {input_info("norm"), input_info("axis"), input_info("split_lengths")}, tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 1, 2),
            crop("split2", {input_info("norm"), input_info("axis"), input_info("split_lengths")}, tensor(1), tensor(0), crop_ngraph_op_mode::variadic_split, 2, 2),
            // The concatenation user keeps the splits from becoming in-place crops. Its network input keeps it from
            // becoming an in-place concatenation.
            concatenation("cat", {input_info("split2"), input_info("split1"), input_info("split0"), input_info("input")}, 2),
            reorder("output", input_info("cat"), format::bfyx, data_types::f32));
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto built_topology = make_topology();
    auto imported_topology = make_topology();
    auto built = get_network(engine, built_topology, config, get_test_stream_ptr(), false);
    auto imported = get_network(engine, imported_topology, config, get_test_stream_ptr(), true);

    bool any_contiguous = false;
    for (const auto* id : {"split0", "split1", "split2"}) {
        const bool expected = built->get_primitive(id)->get_node().as<crop>().can_runtime_contiguous_subbuffer();
        EXPECT_EQ(imported->get_primitive(id)->get_node().as<crop>().can_runtime_contiguous_subbuffer(), expected) << id;
        any_contiguous = any_contiguous || expected;
    }
    ASSERT_TRUE(any_contiguous);

    // prefill -> decode -> prefill, with one token the splits can alias the input
    const std::vector<int64_t> token_counts = {16, 1, 1, 8, 1};
    for (size_t step = 0; step < token_counts.size(); ++step) {
        const int64_t tokens = token_counts[step];
        auto input_memory = engine.allocate_memory(layout{ov::PartialShape{1, tokens, 12}, data_types::f32, format::bfyx});
        std::vector<float> values(static_cast<size_t>(tokens * 12));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(i + 100 * step);
        }
        set_values(input_memory, values);
        imported->set_input_data("input", input_memory);
        auto outputs = imported->execute();

        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(outputs.at("output").get_memory(), get_test_stream());
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t i = 0; i < 12; ++i) {
                const int64_t part = 2 - i / 4;  // the concatenation takes the splits in reverse order
                ASSERT_EQ(output_ptr[token * 24 + i], values[token * 12 + part * 4 + i % 4]) << "step " << step << ", token " << token;
                ASSERT_EQ(output_ptr[token * 24 + 12 + i], values[token * 12 + i]) << "step " << step << ", token " << token;
            }
        }
    }
}

// Two activations share one kernel. The shapes and the memories alternate, so cached dispatch data of an earlier shape
// is restored and every run has to bind the arguments of its own buffers.
TEST(dynamic_shape, alternating_shapes_restore_cached_dispatch_and_rebind_arguments) {
    auto& engine = get_test_engine();

    const layout dynamic_layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
    topology topology;
    topology.add(input_layout("a", dynamic_layout));
    topology.add(input_layout("b", dynamic_layout));
    topology.add(activation("relu_a", input_info("a"), activation_func::relu));
    topology.add(activation("relu_b", input_info("b"), activation_func::relu));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    const std::vector<ov::Shape> shapes = {{1, 16, 4, 4}, {2, 16, 8, 8}, {1, 16, 4, 4}, {1, 16, 4, 4}, {2, 16, 8, 8}, {1, 16, 4, 4}};
    std::vector<memory::ptr> kept_alive;
    for (size_t step = 0; step < shapes.size(); ++step) {
        const layout input_layout_{ov::PartialShape(shapes[step]), data_types::f32, format::bfyx};
        std::vector<std::vector<float>> values(2, std::vector<float>(ov::shape_size(shapes[step])));
        for (size_t input = 0; input < values.size(); ++input) {
            for (size_t i = 0; i < values[input].size(); ++i) {
                values[input][i] = static_cast<float>(static_cast<int>((i + input * 3) % 7) - 3) * static_cast<float>(step + 1 + input * 10);
            }
            auto mem = engine.allocate_memory(input_layout_);
            set_values(mem, values[input]);
            network.set_input_data(input == 0 ? "a" : "b", mem);
            kept_alive.push_back(mem);
        }

        const auto outputs = network.execute();
        for (size_t input = 0; input < values.size(); ++input) {
            cldnn::mem_lock<float, mem_lock_type::read> out(outputs.at(input == 0 ? "relu_a" : "relu_b").get_memory(), get_test_stream());
            ASSERT_EQ(out.size(), values[input].size()) << "step " << step;
            for (size_t i = 0; i < out.size(); ++i) {
                ASSERT_EQ(out[i], std::max(values[input][i], 0.0f)) << "step " << step << " input " << input << " index " << i;
            }
        }
    }
}

}  // update_shape_test
