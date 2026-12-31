// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include "intel_gpu/op/stateless_kv.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/runtime/remote_context.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "stateless_kv_inst.h"

#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/scaled_dot_product_attention.hpp>
#include <intel_gpu/primitives/stateless_kv.hpp>

#include <algorithm>
#include <numeric>
#include <optional>

using namespace cldnn;
using namespace ::tests;

struct stateless_kv_runtime_params {
    int64_t new_token_len;
    int64_t seq_len;
    int64_t cur_seq_len;
    bool is_seq_len_present_len;
    bool has_pos_idx;
    bool use_caching = false;
};

class stateless_kv_runtime : public testing::TestWithParam<stateless_kv_runtime_params> {};

TEST(stateless_kv_runtime, null_sequence_length_memory) {
    kernel_impl_params impl_params;
    impl_params.memory_deps.emplace(2, nullptr);

    stateless_kv desc;
    EXPECT_THROW(stateless_kv_inst::compute_runtime_state(impl_params, desc), ov::Exception);
}

static topology make_stateless_kv_topology(const layout& new_token_layout, data_types result_type = data_types::f32, bool indirect_past = false) {
    topology topology;
    const auto past_id = indirect_past ? "past_unsqueeze" : "past";
    if (indirect_past) {
        topology.add(input_layout("past", layout{ov::PartialShape{2, -1, 4}, data_types::f32, format::bfyx}));
        topology.add(reshape("past_unsqueeze", input_info("past"), false, {0}, ov::PartialShape{1, 2, -1, 4}, reshape::reshape_mode::unsqueeze));
    } else {
        topology.add(input_layout("past", layout{ov::PartialShape{1, 2, -1, 4}, data_types::f32, format::bfyx}));
    }

    auto kv = stateless_kv("stateless_kv", {input_info(past_id), input_info("new_token"), input_info("present_len")}, 2, true);
    kv.num_outputs = 2;
    kv.output_data_types = {data_types::f32, data_types::f32};
    topology.add(input_layout("new_token", new_token_layout));
    topology.add(input_layout("present_len", layout{ov::PartialShape{1}, data_types::i64, format::bfyx}));
    topology.add(kv);
    topology.add(reorder("result", input_info("stateless_kv", 0), format::bfyx, result_type));
    return topology;
}

// Rows [0, token_count) hold plane * 1000 + absolute position; the remaining rows are -1.
static std::vector<float> make_token_values(int64_t batch, int64_t heads, int64_t head_size, int64_t capacity, int64_t first_token_id, int64_t token_count) {
    std::vector<float> values(static_cast<size_t>(batch * heads * capacity * head_size), -1.0f);
    for (int64_t plane = 0; plane < batch * heads; ++plane) {
        for (int64_t row = 0; row < token_count; ++row) {
            const auto offset = (plane * capacity + row) * head_size;
            std::fill_n(values.begin() + offset, head_size, static_cast<float>(plane * 1000 + first_token_id + row));
        }
    }
    return values;
}

// Returns the full [batch, heads, output_capacity, head_size] cache; only the first new_seq_len token rows are appended.
static std::vector<float> expected_concatenated_cache(const std::vector<float>& past_values,
                                                      const std::vector<float>& token_values,
                                                      const ov::Shape& past_shape,
                                                      size_t output_capacity,
                                                      size_t logical_past_len,
                                                      std::optional<size_t> new_seq_len = std::nullopt) {
    const size_t planes = past_shape[0] * past_shape[1];
    const size_t past_capacity = past_shape[2];
    const size_t head_size = past_shape[3];
    const size_t token_len = token_values.size() / (planes * head_size);
    OPENVINO_ASSERT(!new_seq_len.has_value() || *new_seq_len <= token_len, "new_seq_len exceeds token len");
    const size_t copy_len = new_seq_len.value_or(token_len);
    OPENVINO_ASSERT(copy_len + logical_past_len <= output_capacity, "appended tokens exceed output capacity");
    std::vector<float> expected(planes * output_capacity * head_size);
    for (size_t plane = 0; plane < planes; ++plane) {
        std::copy_n(past_values.begin() + plane * past_capacity * head_size, past_capacity * head_size, expected.begin() + plane * output_capacity * head_size);
        std::copy_n(token_values.begin() + plane * token_len * head_size,
                    copy_len * head_size,
                    expected.begin() + (plane * output_capacity + logical_past_len) * head_size);
    }
    return expected;
}

// Copies the first seq_len rows of each [batch, heads] plane of a dense [batch, heads, capacity, head_size] source
static std::vector<float> copy_partial_seqlen(const float* src, int64_t batch, int64_t heads, int64_t head_size, int64_t capacity, int64_t seq_len) {
    std::vector<float> values(static_cast<size_t>(batch * heads * seq_len * head_size));
    auto dst = values.begin();
    for (int64_t plane = 0; plane < batch * heads; ++plane) {
        dst = std::copy_n(src + plane * capacity * head_size, seq_len * head_size, dst);
    }
    return values;
}

static std::vector<float> read_token_values(const memory::ptr& output, int64_t batch, int64_t heads, int64_t head_size, int64_t token_count) {
    const auto& output_layout = output->get_layout();
    const auto shape = output_layout.get_shape();
    OPENVINO_ASSERT(shape.size() == 4 && static_cast<int64_t>(shape[0]) == batch && static_cast<int64_t>(shape[1]) == heads &&
                        static_cast<int64_t>(shape[3]) == head_size && static_cast<int64_t>(shape[2]) >= token_count,
                    "output shape does not match the requested batch/heads/head_size/token_count");
    // A view keeps the buffer's physical seq length as shape + padding; other dims must be unpadded.
    const auto padded = output_layout.get_padded_dims();
    OPENVINO_ASSERT(padded[0] == batch && padded[1] == heads && padded[3] == head_size, "only the seq dim may be padded");
    const auto capacity = padded[2];
    const auto base_offset = output_layout.get_linear_offset();
    mem_lock<float, mem_lock_type::read> output_lock(output, get_test_stream());
    return copy_partial_seqlen(output_lock.data() + base_offset, batch, heads, head_size, capacity, token_count);
}

TEST_P(stateless_kv_runtime, output_memory_reuse) {
    const auto& params = GetParam();
    auto& engine = get_test_engine();

    constexpr int64_t past_capacity = 16;
    constexpr int64_t batch = 1;
    constexpr int64_t heads = 2;
    constexpr int64_t head_size = 4;
    const bool has_cur_len = params.cur_seq_len != -1;
    const auto new_seq_len = has_cur_len ? params.cur_seq_len : params.new_token_len;
    const auto logical_past_len = params.is_seq_len_present_len ? std::max<int64_t>(0, params.seq_len - new_seq_len) : params.seq_len;
    const auto logical_present_len = params.is_seq_len_present_len ? params.seq_len : params.seq_len + new_seq_len;
    const auto padded_present_len = logical_past_len + params.new_token_len;
    const auto output_capacity = std::max(past_capacity, padded_present_len);
    const bool reuse_past_buffer = padded_present_len <= past_capacity;
    const auto past_layout = layout{ov::PartialShape{batch, heads, past_capacity, head_size}, data_types::f32, format::bfyx};
    const auto new_token_layout = layout{ov::PartialShape{batch, heads, params.new_token_len, head_size}, data_types::f32, format::bfyx};
    const auto seq_len_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};
    const auto pos_idx_layout = layout{ov::PartialShape{params.new_token_len}, data_types::i32, format::bfyx};

    if (has_cur_len) {
        ASSERT_FALSE(params.has_pos_idx);
        ASSERT_GT(params.cur_seq_len, 0);
        ASSERT_LE(params.cur_seq_len, params.new_token_len);
    }

    std::vector<input_info> stateless_kv_inputs = {
        input_info("past"),
        input_info("new_token"),
        input_info("present_len"),
    };
    if (params.has_pos_idx) {
        stateless_kv_inputs.emplace_back("pos_idx");
    }
    if (has_cur_len) {
        stateless_kv_inputs.emplace_back("total_seq_len");
        stateless_kv_inputs.emplace_back("cur_seq_len");
    }
    auto stateless_kv_prim = stateless_kv("stateless_kv", stateless_kv_inputs, 2, params.is_seq_len_present_len, -1, params.has_pos_idx);
    stateless_kv_prim.num_outputs = 2;
    stateless_kv_prim.output_data_types = {data_types::f32, data_types::f32};

    topology topology;
    topology.add(input_layout("past", layout{ov::PartialShape{1, 2, -1, 4}, data_types::f32, format::bfyx}));
    topology.add(input_layout("new_token", new_token_layout));
    topology.add(input_layout("present_len", seq_len_layout));
    if (params.has_pos_idx) {
        topology.add(input_layout("pos_idx", pos_idx_layout));
    }
    if (has_cur_len) {
        topology.add(input_layout("cur_seq_len", seq_len_layout));
        topology.add(input_layout("total_seq_len", seq_len_layout));
    }
    topology.add(stateless_kv_prim);
    topology.add(reorder("result", input_info("stateless_kv", 0), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto network_ptr = get_network(engine, topology, config, get_test_stream_ptr(), params.use_caching);
    auto& network = *network_ptr;
    auto past = engine.allocate_memory(past_layout);
    auto new_token = engine.allocate_memory(new_token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    auto pos_idx = engine.allocate_memory(pos_idx_layout);
    auto cur_seq_len = engine.allocate_memory(seq_len_layout);
    const auto past_values = make_token_values(batch, heads, head_size, past_capacity, 0, logical_past_len);
    const auto new_token_values = make_token_values(batch, heads, head_size, params.new_token_len, logical_past_len, params.new_token_len);
    set_values(past, past_values);
    set_values(new_token, new_token_values);
    set_values<int64_t>(seq_len, {params.seq_len});
    std::vector<int32_t> pos_idx_values(static_cast<size_t>(params.new_token_len));
    std::iota(pos_idx_values.begin(), pos_idx_values.end(), static_cast<int32_t>(logical_past_len));
    set_values(pos_idx, pos_idx_values);

    const auto expected = expected_concatenated_cache(past_values, new_token_values, past_layout.get_shape(), output_capacity, logical_past_len, new_seq_len);

    network.set_input_data("past", past);
    network.set_input_data("new_token", new_token);
    network.set_input_data("present_len", seq_len);
    if (params.has_pos_idx) {
        network.set_input_data("pos_idx", pos_idx);
    }
    if (has_cur_len) {
        auto total_seq_len = engine.allocate_memory(seq_len_layout);
        set_values<int64_t>(cur_seq_len, {params.cur_seq_len});
        set_values<int64_t>(total_seq_len, {padded_present_len});
        network.set_input_data("cur_seq_len", cur_seq_len);
        network.set_input_data("total_seq_len", total_seq_len);
    }
    network.set_output_memory("result", past);

    const auto outputs = network.execute();
    const auto stateless_kv_inst = network.get_primitive("stateless_kv");
    const auto output0 = stateless_kv_inst->output_memory_ptr(0);
    const auto output1 = stateless_kv_inst->output_memory_ptr(1);
    const auto result = outputs.at("result").get_memory();

    ASSERT_NE(output0, nullptr);
    ASSERT_NE(output1, nullptr);
    ASSERT_NE(result, nullptr);
    EXPECT_TRUE(engine.is_the_same_buffer(*output0, *result));
    EXPECT_TRUE(engine.is_the_same_buffer(*output1, *output0));
    EXPECT_EQ(engine.is_the_same_buffer(*output0, *past), reuse_past_buffer);
    EXPECT_EQ(output0->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, output_capacity, head_size}));
    const auto view_len = has_cur_len ? padded_present_len : logical_present_len;
    EXPECT_EQ(output1->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, view_len, head_size}));
    ASSERT_NE(output0->get_mem_tracker(), nullptr);
    ASSERT_GE(output0->get_mem_tracker()->size(), output0->get_layout().bytes_count());

    const auto written = logical_past_len + new_seq_len;
    const auto expected_present = copy_partial_seqlen(expected.data(), batch, heads, head_size, output_capacity, written);
    EXPECT_THAT(read_token_values(output0, batch, heads, head_size, written), testing::ElementsAreArray(expected_present));
    const auto expected_view = copy_partial_seqlen(expected.data(), batch, heads, head_size, output_capacity, logical_present_len);
    EXPECT_THAT(read_token_values(output1, batch, heads, head_size, logical_present_len), testing::ElementsAreArray(expected_view));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         stateless_kv_runtime,
                         testing::Values(stateless_kv_runtime_params{4, 0, -1, false, false},
                                         stateless_kv_runtime_params{4, 2, -1, true, false},
                                         stateless_kv_runtime_params{2, 15, -1, true, false},
                                         stateless_kv_runtime_params{1, 16, -1, true, false},
                                         stateless_kv_runtime_params{2, 18, -1, true, false},
                                         stateless_kv_runtime_params{2, 13, -1, false, false},
                                         stateless_kv_runtime_params{1, 15, -1, false, false},
                                         stateless_kv_runtime_params{2, 15, -1, false, false},
                                         stateless_kv_runtime_params{2, 16, -1, false, false},
                                         stateless_kv_runtime_params{2, 15, -1, true, true},
                                         stateless_kv_runtime_params{1, 16, -1, true, true},
                                         stateless_kv_runtime_params{2, 18, -1, true, true},
                                         stateless_kv_runtime_params{2, 13, -1, false, true},
                                         stateless_kv_runtime_params{1, 15, -1, false, true},
                                         stateless_kv_runtime_params{2, 16, -1, false, true},
                                         stateless_kv_runtime_params{2, 15, -1, true, false, true},
                                         stateless_kv_runtime_params{2, 15, -1, false, false, true},
                                         stateless_kv_runtime_params{2, 15, -1, true, true, true},
                                         stateless_kv_runtime_params{4, 13, 1, false, false},
                                         stateless_kv_runtime_params{4, 14, 2, true, false},
                                         stateless_kv_runtime_params{4, 16, 1, true, false},
                                         stateless_kv_runtime_params{4, 15, 4, false, false},
                                         stateless_kv_runtime_params{4, 0, 2, false, false},
                                         stateless_kv_runtime_params{4, 15, 2, false, false},
                                         stateless_kv_runtime_params{4, 17, 3, true, false},
                                         stateless_kv_runtime_params{4, 13, 1, false, false, true},
                                         stateless_kv_runtime_params{4, 17, 3, true, false, true}),
                         [](const testing::TestParamInfo<stateless_kv_runtime_params>& info) {
                             const auto& params = info.param;
                             return std::string{params.is_seq_len_present_len ? "PresentSeq" : "PastSeq"} + std::to_string(params.seq_len) + "_NewToken" +
                                    std::to_string(params.new_token_len) + (params.cur_seq_len != -1 ? "_Cur" + std::to_string(params.cur_seq_len) : "") +
                                    (params.has_pos_idx ? "_Scatter" : "_Concat") + (params.use_caching ? "_cached" : "");
                         });

// Absolute position of the first resident row in a window-sized rolling cache.
static int64_t swa_get_front_idx(int64_t seq_len, int64_t capacity, int64_t window_size) {
    if (seq_len <= capacity)
        return int64_t{0};
    const auto rolling_gap = capacity - window_size + 1;
    return rolling_gap * (1 + (seq_len - capacity - 1) / rolling_gap);
}

struct stateless_kv_swa_runtime_params : stateless_kv_runtime_params {
    stateless_kv_swa_runtime_params(int64_t new_token_len,
                                    int64_t past_seq_len,
                                    int64_t cur_seq_len,
                                    bool reuse_present_buffer,
                                    bool use_caching = false,
                                    bool is_swc = true,
                                    bool should_zero_tail = false)
        : stateless_kv_runtime_params{new_token_len, past_seq_len, cur_seq_len, false, false, use_caching},
          reuse_present_buffer(reuse_present_buffer),
          is_swc(is_swc),
          should_zero_tail(should_zero_tail) {}

    bool reuse_present_buffer;
    bool is_swc;
    bool should_zero_tail;
};

class stateless_kv_swa_runtime : public testing::TestWithParam<stateless_kv_swa_runtime_params> {};

TEST_P(stateless_kv_swa_runtime, swa_memory) {
    const auto& params = GetParam();
    auto& engine = get_test_engine();

    constexpr int64_t past_capacity = 16;
    constexpr int64_t batch = 1;
    constexpr int64_t heads = 2;
    constexpr int64_t head_size = 4;
    constexpr int64_t window_size = 4;
    ASSERT_FALSE(params.has_pos_idx);
    ASSERT_FALSE(params.is_seq_len_present_len);
    const bool has_cur_len = params.cur_seq_len != -1;
    if (has_cur_len) {
        ASSERT_GT(params.cur_seq_len, 0);
        ASSERT_LE(params.cur_seq_len, params.new_token_len);
    }
    const auto new_token_size = params.new_token_len;
    const auto new_seq_len = has_cur_len ? params.cur_seq_len : new_token_size;

    const auto past_seq_len = params.seq_len;
    const auto present_seq_len = past_seq_len + new_seq_len;
    const auto padded_seq_len = past_seq_len + new_token_size;
    const auto past_front_idx = params.is_swc ? swa_get_front_idx(past_seq_len, past_capacity, window_size) : 0;
    const auto present_front_idx = params.is_swc ? swa_get_front_idx(present_seq_len, past_capacity, window_size) : 0;
    const auto padded_front_idx = params.is_swc ? swa_get_front_idx(padded_seq_len, past_capacity, window_size) : 0;
    // A non-SWC cache grows the present buffer instead of rolling.
    const auto present_capacity = params.is_swc ? past_capacity : std::max(past_capacity, padded_seq_len);
    const auto is_capacity_overflow = padded_front_idx > past_front_idx;
    const auto past_resident_len = past_seq_len - past_front_idx;
    const auto present_resident_len = present_seq_len - present_front_idx;
    const auto sdpa_front_idx = std::max<int64_t>(0, past_seq_len - window_size + 1);
    const auto sdpa_seq_len = present_seq_len - sdpa_front_idx;
    const auto sdpa_buffer_seq_len = new_token_size + std::min<int64_t>(window_size - 1, past_seq_len);

    const auto past_layout = layout{ov::PartialShape{batch, heads, past_capacity, head_size}, data_types::f32, format::bfyx};
    const auto new_token_layout = layout{ov::PartialShape{batch, heads, params.new_token_len, head_size}, data_types::f32, format::bfyx};
    const auto seq_len_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    std::vector<input_info> stateless_kv_inputs = {input_info("past"), input_info("new_token"), input_info("seq_len")};
    if (has_cur_len) {
        stateless_kv_inputs.emplace_back("total_seq_len");
        stateless_kv_inputs.emplace_back("cur_seq_len");
    }
    auto stateless_kv_prim =
        stateless_kv("stateless_kv", stateless_kv_inputs, 2, params.is_seq_len_present_len, window_size, false, params.is_swc, params.should_zero_tail);
    stateless_kv_prim.num_outputs = 2;
    stateless_kv_prim.output_data_types = {data_types::f32, data_types::f32};

    topology topology;
    topology.add(input_layout("past", layout{ov::PartialShape{batch, heads, -1, head_size}, data_types::f32, format::bfyx}));
    topology.add(input_layout("new_token", new_token_layout));
    topology.add(input_layout("seq_len", seq_len_layout));
    if (has_cur_len) {
        topology.add(input_layout("cur_seq_len", seq_len_layout));
        topology.add(input_layout("total_seq_len", seq_len_layout));
    }
    topology.add(stateless_kv_prim);
    topology.add(reorder("result", input_info("stateless_kv", 0), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto network_ptr = get_network(engine, topology, config, get_test_stream_ptr(), params.use_caching);
    auto& network = *network_ptr;

    auto past = engine.allocate_memory(past_layout);
    auto new_token = engine.allocate_memory(new_token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    auto cur_seq_len = engine.allocate_memory(seq_len_layout);
    set_values(past, make_token_values(batch, heads, head_size, past_capacity, past_front_idx, past_resident_len));
    set_values(new_token, make_token_values(batch, heads, head_size, params.new_token_len, past_seq_len, params.new_token_len));
    set_values<int64_t>(seq_len, {params.seq_len});
    network.set_input_data("past", past);
    network.set_input_data("new_token", new_token);
    network.set_input_data("seq_len", seq_len);
    if (has_cur_len) {
        auto total_seq_len = engine.allocate_memory(seq_len_layout);
        set_values<int64_t>(cur_seq_len, {params.cur_seq_len});
        set_values<int64_t>(total_seq_len, {padded_seq_len});
        network.set_input_data("cur_seq_len", cur_seq_len);
        network.set_input_data("total_seq_len", total_seq_len);
    }
    network.set_output_memory("result", past);

    const auto outputs = network.execute();
    const auto stateless_kv_inst = network.get_primitive("stateless_kv");
    const auto present = stateless_kv_inst->output_memory_ptr(0);
    const auto sdpa = stateless_kv_inst->output_memory_ptr(1);
    const auto result = outputs.at("result").get_memory();

    ASSERT_NE(present, nullptr);
    ASSERT_NE(sdpa, nullptr);
    ASSERT_NE(result, nullptr);
    EXPECT_TRUE(engine.is_the_same_buffer(*present, *result));
    EXPECT_EQ(engine.is_the_same_buffer(*present, *past), present_capacity == past_capacity);
    ASSERT_EQ(params.reuse_present_buffer, !is_capacity_overflow);
    EXPECT_EQ(engine.is_the_same_buffer(*sdpa, *present), params.reuse_present_buffer);
    ASSERT_EQ(present->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, present_capacity, head_size}));
    ASSERT_EQ(sdpa->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, sdpa_buffer_seq_len, head_size}));

    const auto present_copy_len = params.should_zero_tail ? std::min(padded_seq_len - present_front_idx, present_capacity) : present_resident_len;
    const auto sdpa_copy_len = params.should_zero_tail ? sdpa_buffer_seq_len : sdpa_seq_len;
    const auto present_ref = make_token_values(batch, heads, head_size, present_copy_len, present_front_idx, present_copy_len);
    const auto sdpa_ref = make_token_values(batch, heads, head_size, sdpa_copy_len, sdpa_front_idx, sdpa_copy_len);
    EXPECT_THAT(read_token_values(present, batch, heads, head_size, present_copy_len), testing::ElementsAreArray(present_ref));
    EXPECT_THAT(read_token_values(sdpa, batch, heads, head_size, sdpa_copy_len), testing::ElementsAreArray(sdpa_ref));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         stateless_kv_swa_runtime,
                         testing::Values(stateless_kv_swa_runtime_params{1, 0, -1, true},     // empty past, no rolling
                                         stateless_kv_swa_runtime_params{16, 0, -1, true},    // empty past, fills capacity without rolling
                                         stateless_kv_swa_runtime_params{17, 0, -1, false},   // empty past, rolls
                                         stateless_kv_swa_runtime_params{1, 14, -1, true},    // no previous overflow, no rolling
                                         stateless_kv_swa_runtime_params{1, 16, -1, false},   // no previous overflow, token 0 rolls
                                         stateless_kv_swa_runtime_params{3, 16, -1, false},   // no previous overflow, token 0 rolls
                                         stateless_kv_swa_runtime_params{3, 15, -1, false},   // no previous overflow, token 1 rolls
                                         stateless_kv_swa_runtime_params{13, 15, -1, false},  // rolling with sdpa being same length with capacity
                                         stateless_kv_swa_runtime_params{1, 17, -1, true},    // previous overflow, no rolling
                                         stateless_kv_swa_runtime_params{1, 29, -1, false},   // previous overflow, token 0 rolls
                                         stateless_kv_swa_runtime_params{3, 29, -1, false},   // previous overflow, token 0 rolls
                                         stateless_kv_swa_runtime_params{3, 28, -1, false},   // previous overflow, token 1 rolls
                                         stateless_kv_swa_runtime_params{16, 29, -1, false},  // block crosses multiple eviction boundaries
                                         stateless_kv_swa_runtime_params{1, 0, -1, true, true},
                                         stateless_kv_swa_runtime_params{1, 14, -1, true, true},
                                         stateless_kv_swa_runtime_params{3, 16, -1, false, true},
                                         stateless_kv_swa_runtime_params{16, 29, -1, false, true},
                                         stateless_kv_swa_runtime_params{3, 15, 1, false},   // overflow, no rolling
                                         stateless_kv_swa_runtime_params{3, 16, 2, false},   // ovrflow and token 1 rolls
                                         stateless_kv_swa_runtime_params{16, 0, 1, true},    // empty past, fills capacity without rolling
                                         stateless_kv_swa_runtime_params{16, 29, 5, false},  // overflow crosses multiple eviction boundaries, token 5 rolls
                                         stateless_kv_swa_runtime_params{3, 15, 1, false, true},
                                         stateless_kv_swa_runtime_params{1, 0, -1, true, false, false},
                                         stateless_kv_swa_runtime_params{1, 10, -1, true, false, false},
                                         stateless_kv_swa_runtime_params{3, 3, -1, true, false, false},
                                         stateless_kv_swa_runtime_params{3, 13, -1, true, false, false},
                                         stateless_kv_swa_runtime_params{3, 12, 2, true, false, false},
                                         stateless_kv_swa_runtime_params{3, 12, 2, true, true, false},
                                         stateless_kv_swa_runtime_params{3, 15, -1, true, false, false},  // non-SWC overflow and grows
                                         stateless_kv_swa_runtime_params{4, 14, 2, true, false, false},   // non-SWC overflow and grows with padding
                                         stateless_kv_swa_runtime_params{3, 15, -1, true, true, false},
                                         stateless_kv_swa_runtime_params{4, 14, 1, true, false, false, true},
                                         stateless_kv_swa_runtime_params{4, 10, 1, true, false, true, true},
                                         stateless_kv_swa_runtime_params{4, 14, 1, false, true, true, true},
                                         stateless_kv_swa_runtime_params{16, 29, 10, false, false, true, true}),
                         [](const testing::TestParamInfo<stateless_kv_swa_runtime_params>& info) {
                             const auto& params = info.param;
                             return std::string{"Past"} + std::to_string(params.seq_len) + "_NewToken" + std::to_string(params.new_token_len) +
                                    (params.cur_seq_len != -1 ? "_Cur" + std::to_string(params.cur_seq_len) : "") +
                                    (params.reuse_present_buffer ? "_ReusePresent" : "_SeparateSDPA") + (params.use_caching ? "_cached" : "") +
                                    (params.is_swc ? "" : "_NonSWC") + (params.should_zero_tail ? "_CopyTail" : "");
                         });

TEST(stateless_kv_runtime, swa_runtime_state_refresh) {
    auto& engine = get_test_engine();

    constexpr int64_t past_capacity = 16;
    constexpr int64_t window_size = 4;
    const auto past_layout = layout{ov::PartialShape{1, 2, past_capacity, 4}, data_types::f32, format::bfyx};
    const auto new_token_layout = layout{ov::PartialShape{1, 2, 1, 4}, data_types::f32, format::bfyx};
    const auto seq_len_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    auto primitive = stateless_kv("stateless_kv", {input_info("past"), input_info("new_token"), input_info("past_len")}, 2, false, window_size, false, true);
    primitive.num_outputs = 2;
    primitive.output_data_types = {data_types::f32, data_types::f32};

    topology topology(input_layout("past", layout{ov::PartialShape{1, 2, -1, 4}, data_types::f32, format::bfyx}),
                      input_layout("new_token", new_token_layout),
                      input_layout("past_len", seq_len_layout),
                      primitive,
                      reorder("result", input_info("stateless_kv", 0), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topology, config);
    auto past = engine.allocate_memory(past_layout);
    auto new_token = engine.allocate_memory(new_token_layout);
    auto past_len = engine.allocate_memory(seq_len_layout);
    set_values(past, std::vector<float>(past_layout.count(), 0.0f));
    set_values(new_token, std::vector<float>(new_token_layout.count(), 1.0f));
    network.set_input_data("past", past);
    network.set_input_data("new_token", new_token);
    network.set_input_data("past_len", past_len);
    network.set_output_memory("result", past);

    const auto run_and_check = [&](int64_t absolute_past_len, bool expected_rolling) {
        set_values<int64_t>(past_len, {absolute_past_len});
        network.execute();
        // Wait for kernels to complete so buffers aren't released while still in use
        network.get_stream().finish();

        const auto instance = std::dynamic_pointer_cast<cldnn::stateless_kv_inst>(network.get_primitive("stateless_kv"));
        ASSERT_NE(instance, nullptr);
        ASSERT_TRUE(instance->get_runtime_state().has_value());
        const auto& state = *instance->get_runtime_state();
        EXPECT_EQ(state.past_seq_len, absolute_past_len);
        EXPECT_EQ(state.present_seq_len, absolute_past_len + 1);
        EXPECT_EQ(state.new_token_size, 1);
        EXPECT_EQ(state.is_rolling(), expected_rolling);
        EXPECT_EQ(engine.is_the_same_buffer(*instance->output_memory_ptr(0), *instance->output_memory_ptr(1)), !expected_rolling);
    };

    run_and_check(14, false);
    run_and_check(16, true);
}

TEST(stateless_kv_runtime, reallocation_across_executions) {
    auto& engine = get_test_engine();

    constexpr int64_t batch = 1;
    constexpr int64_t heads = 2;
    constexpr int64_t initial_capacity = 16;
    constexpr int64_t new_token_len = 2;
    constexpr int64_t head_size = 4;
    const auto initial_past_layout = layout{ov::PartialShape{batch, heads, initial_capacity, head_size}, data_types::f32, format::bfyx};
    const auto new_token_layout = layout{ov::PartialShape{batch, heads, new_token_len, head_size}, data_types::f32, format::bfyx};
    const auto seq_len_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    auto topo = make_stateless_kv_topology(new_token_layout);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topo, config);
    auto current_past = engine.allocate_memory(initial_past_layout);
    auto new_token = engine.allocate_memory(new_token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    std::vector<float> current_values(initial_past_layout.count());
    for (size_t i = 0; i < current_values.size(); ++i) {
        current_values[i] = static_cast<float>(i);
    }
    set_values(current_past, current_values);
    network.set_output_memory("result", current_past);

    int64_t current_capacity = initial_capacity;
    auto run_and_verify = [&](int64_t present_len, float token_base, bool expect_reuse) {
        const auto logical_past_len = present_len - new_token_len;
        const auto output_capacity = std::max(current_capacity, present_len);
        std::vector<float> new_token_values(new_token_layout.count());
        for (size_t i = 0; i < new_token_values.size(); ++i) {
            new_token_values[i] = token_base + static_cast<float>(i);
        }
        set_values(new_token, new_token_values);
        set_values<int64_t>(seq_len, {present_len});

        auto expected =
            expected_concatenated_cache(current_values, new_token_values, current_past->get_layout().get_shape(), output_capacity, logical_past_len);

        network.set_input_data("past", current_past);
        network.set_input_data("new_token", new_token);
        network.set_input_data("present_len", seq_len);

        const auto outputs = network.execute();
        const auto stateless_kv_inst = network.get_primitive("stateless_kv");
        const auto output0 = stateless_kv_inst->output_memory_ptr(0);
        const auto output1 = stateless_kv_inst->output_memory_ptr(1);
        const auto result = outputs.at("result").get_memory();

        ASSERT_NE(output0, nullptr);
        ASSERT_NE(output1, nullptr);
        ASSERT_NE(result, nullptr);
        EXPECT_TRUE(engine.is_the_same_buffer(*output0, *result));
        EXPECT_TRUE(engine.is_the_same_buffer(*output1, *output0));
        EXPECT_EQ(engine.is_the_same_buffer(*output0, *current_past), expect_reuse);
        EXPECT_EQ(output0->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, output_capacity, head_size}));
        EXPECT_EQ(output1->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, present_len, head_size}));
        ASSERT_NE(output0->get_mem_tracker(), nullptr);
        ASSERT_GE(output0->get_mem_tracker()->size(), output0->get_layout().bytes_count());

        EXPECT_THAT(read_token_values(output0, batch, heads, head_size, output_capacity), testing::ElementsAreArray(expected));

        current_past = output0;
        current_values = std::move(expected);
        current_capacity = output_capacity;
    };

    run_and_verify(15, 1000.0f, true);
    run_and_verify(18, 2000.0f, false);
    run_and_verify(17, 3000.0f, true);
    run_and_verify(20, 4000.0f, false);
}

// The caller frees its KV buffers and allocates new ones of the same size between inferences with the same shape.
// The driver may return the same address, so SDPA must rebind its stateless_kv inputs anyway.
// Only one SDPA operand comes from stateless_kv; the other is a constant, so each path is checked on its own.
class stateless_kv_reallocated_same_shape : public ::testing::TestWithParam<bool> {};

TEST_P(stateless_kv_reallocated_same_shape, sdpa_rebinds_kv) {
    const bool realloc_k = GetParam();
    auto& engine = get_test_engine();

    // MB-sized KV buffers like a real model, so the driver can hand a freed range back at the same address.
    constexpr int64_t heads = 8;
    constexpr int64_t capacity = 4096;
    constexpr int64_t head_size = 64;
    constexpr int64_t present_len = 5;
    constexpr int64_t past_len = present_len - 1;
    const layout past_layout{ov::PartialShape{1, heads, capacity, head_size}, data_types::f32, format::bfyx};
    const layout present_layout{ov::PartialShape{1, heads, present_len, head_size}, data_types::f32, format::bfyx};
    const layout token_layout{ov::PartialShape{1, heads, 1, head_size}, data_types::f32, format::bfyx};
    const layout seq_len_layout{ov::PartialShape{1}, data_types::i64, format::bfyx};
    const std::string kv = realloc_k ? "k" : "v";

    // Q = 1 and a K row of 10 dominates softmax, so out is the V row selected by K.
    // K-only: constant V row r holds r, and the selected K row changes per iteration.
    // V-only: constant K selects row v_row, and the V values change per iteration.
    constexpr int64_t v_row = 1;
    auto const_kv = engine.allocate_memory(present_layout);
    {
        std::vector<float> vals(present_layout.count(), 0.0f);
        for (int64_t h = 0; h < heads; ++h)
            for (int64_t r = 0; r < present_len; ++r)
                for (int64_t d = 0; d < head_size; ++d)
                    vals[(h * present_len + r) * head_size + d] = realloc_k ? static_cast<float>(r) : (r == v_row ? 10.0f : 0.0f);
        set_values(const_kv, vals);
    }

    topology topo;
    const layout dyn_past_layout{ov::PartialShape{1, heads, -1, head_size}, data_types::f32, format::bfyx};
    topo.add(input_layout("past_" + kv, dyn_past_layout));
    topo.add(input_layout("new_" + kv, token_layout));
    topo.add(input_layout("q_in", token_layout));
    topo.add(input_layout("present_len", seq_len_layout));
    topo.add(data("const_kv", const_kv));
    // A computed query keeps input_layout out of SDPA's inputs, so only stateless_kv can make them mutable.
    auto q_bias = engine.allocate_memory(token_layout);
    set_values(q_bias, std::vector<float>(token_layout.count(), 0.0f));
    topo.add(data("q_bias", q_bias));
    topo.add(eltwise("q", {input_info("q_in"), input_info("q_bias")}, eltwise_mode::sum));
    auto prim = stateless_kv("kv", {input_info("past_" + kv), input_info("new_" + kv), input_info("present_len")}, 2, true);
    prim.num_outputs = 2;
    prim.output_data_types = {data_types::f32, data_types::f32};
    topo.add(prim);
    topo.add(reorder("result", input_info("kv", 0), format::bfyx, data_types::f32));
    const std::vector<int64_t> default_order = {0, 1, 2, 3};
    const auto k_in = realloc_k ? input_info("kv", 1) : input_info("const_kv");
    const auto v_in = realloc_k ? input_info("const_kv") : input_info("kv", 1);
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), k_in, v_in},
                                          false,
                                          -1,
                                          default_order,
                                          default_order,
                                          default_order,
                                          default_order));
    // Keep SDPA a non-output node: output nodes always rebind their arguments.
    topo.add(permute("out", input_info("sdpa"), {0, 2, 1, 3}));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);
    // Rebinding must not depend on the driver returning a new address, so SDPA has to rebind on every execution.
    const auto sdpa_inst = net.get_primitive("sdpa");
    ASSERT_FALSE(sdpa_inst->is_output());
    ASSERT_TRUE(sdpa_inst->has_mutable_input());

    auto new_token = engine.allocate_memory(token_layout);
    auto q = engine.allocate_memory(token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    set_values(q, std::vector<float>(token_layout.count(), 1.0f));
    set_values<int64_t>(seq_len, {present_len});
    net.set_input_data("q_in", q);
    net.set_input_data("new_" + kv, new_token);
    net.set_input_data("present_len", seq_len);

    bool reused = false;
    const auto kv_alloc_type = engine.get_lockable_preferred_memory_allocation_type();
    const bool use_usm_wrapper = memory_capabilities::is_usm_type(kv_alloc_type);
    memory::ptr past_owner;
    for (int iter = 0; iter < 16; ++iter) {
        // Each iteration expects a different output, so a stale binding is observable.
        const float base = static_cast<float>((iter + 1) * 10);
        const float expected = realloc_k ? static_cast<float>(iter % past_len) : base + v_row;
        const void* prev = past_owner ? past_owner->buffer_ptr() : nullptr;
        past_owner.reset();
        // The driver hands out an older free block first; a scratch allocation takes it so KV gets its own range back.
        auto scratch = engine.allocate_memory(past_layout, kv_alloc_type);
        past_owner = engine.allocate_memory(past_layout, kv_alloc_type);
        scratch.reset();
        if (past_owner->buffer_ptr() == prev) {
            reused = true;
            GTEST_LOG_(INFO) << "iter " << iter << ": KV buffer reallocated at the same address " << prev;
        }
        if (realloc_k) {
            std::vector<float> past_vals(past_layout.count(), 0.0f);
            const int64_t target = iter % past_len;
            for (int64_t h = 0; h < heads; ++h)
                for (int64_t d = 0; d < head_size; ++d)
                    past_vals[(h * capacity + target) * head_size + d] = 10.0f;
            set_values(past_owner, past_vals);
            set_values(new_token, std::vector<float>(token_layout.count(), 0.0f));
        } else {
            // Row r holds base + r, so both a stale buffer and a wrong row give a different output.
            std::vector<float> past_vals(past_layout.count(), 0.0f);
            for (int64_t h = 0; h < heads; ++h)
                for (int64_t r = 0; r < past_len; ++r)
                    for (int64_t d = 0; d < head_size; ++d)
                        past_vals[(h * capacity + r) * head_size + d] = base + r;
            set_values(past_owner, past_vals);
            set_values(new_token, std::vector<float>(token_layout.count(), base + past_len));
        }

        auto past = use_usm_wrapper ? engine.share_usm(past_layout, past_owner->buffer_ptr()) : past_owner;
        net.set_input_data("past_" + kv, past);
        net.set_output_memory("result", past);

        auto outputs = net.execute();
        auto out = outputs.at("out").get_memory();
        ASSERT_NE(out, nullptr);
        {
            mem_lock<float, mem_lock_type::read> actual(out, net.get_stream());
            ASSERT_EQ(out->get_layout().count(), token_layout.count());
            for (size_t i = 0; i < token_layout.count(); ++i) {
                ASSERT_NEAR(actual[i], expected, 1e-3f) << "iter=" << iter << " index=" << i;
            }
        }
        net.get_stream().finish();
    }
    if (!reused) {
        GTEST_LOG_(INFO) << "The driver never reallocated a KV buffer at a freed address";
    }
}

INSTANTIATE_TEST_SUITE_P(stateless_kv_runtime,
                         stateless_kv_reallocated_same_shape,
                         ::testing::Values(true, false),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "k_only" : "v_only";
                         });

TEST(stateless_kv_runtime, swa_shape_changes) {
    auto& engine = get_test_engine();

    constexpr int64_t heads = 2;
    constexpr int64_t head_size = 4;
    constexpr int64_t window_size = 4;
    constexpr int64_t new_token_len = 2;
    const auto past_dyn_layout = layout{ov::PartialShape{-1, heads, -1, head_size}, data_types::f32, format::bfyx};
    const auto new_token_dyn_layout = layout{ov::PartialShape{-1, heads, new_token_len, head_size}, data_types::f32, format::bfyx};
    const auto seq_len_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    auto stateless_kv_prim = stateless_kv("stateless_kv", {input_info("past"), input_info("new_token"), input_info("past_len")}, 2, false, window_size, false, true);
    stateless_kv_prim.num_outputs = 2;
    stateless_kv_prim.output_data_types = {data_types::f32, data_types::f32};

    topology topology(input_layout("past", past_dyn_layout),
                      input_layout("new_token", new_token_dyn_layout),
                      input_layout("past_len", seq_len_layout),
                      stateless_kv_prim,
                      reorder("result", input_info("stateless_kv", 0), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topology, config);
    auto past_len = engine.allocate_memory(seq_len_layout);

    auto run_and_verify = [&](int64_t batch, int64_t capacity, int64_t past_seq_len, bool expect_rolling) {
        const auto present_seq_len = past_seq_len + new_token_len;
        const auto past_front_idx = swa_get_front_idx(past_seq_len, capacity, window_size);
        const auto present_front_idx = swa_get_front_idx(present_seq_len, capacity, window_size);
        const auto past_resident_len = past_seq_len - past_front_idx;
        const auto present_resident_len = present_seq_len - present_front_idx;
        const auto sdpa_front_idx = std::max<int64_t>(0, past_seq_len - window_size + 1);
        const auto sdpa_seq_len = present_seq_len - sdpa_front_idx;

        const auto past_layout = layout{ov::PartialShape{batch, heads, capacity, head_size}, data_types::f32, format::bfyx};
        const auto new_token_layout = layout{ov::PartialShape{batch, heads, new_token_len, head_size}, data_types::f32, format::bfyx};
        auto past = engine.allocate_memory(past_layout, allocation_type::usm_host);
        auto new_token = engine.allocate_memory(new_token_layout);

        set_values(past, make_token_values(batch, heads, head_size, capacity, past_front_idx, past_resident_len));
        set_values(new_token, make_token_values(batch, heads, head_size, new_token_len, past_seq_len, new_token_len));
        set_values<int64_t>(past_len, {past_seq_len});

        network.set_input_data("past", past);
        network.set_input_data("new_token", new_token);
        network.set_input_data("past_len", past_len);
        network.set_output_memory("result", past, true);

        const auto outputs = network.execute();
        const auto instance = std::dynamic_pointer_cast<cldnn::stateless_kv_inst>(network.get_primitive("stateless_kv"));
        ASSERT_NE(instance, nullptr);
        ASSERT_TRUE(instance->get_runtime_state().has_value());
        EXPECT_EQ(instance->get_runtime_state()->is_rolling(), expect_rolling);

        const auto present = instance->output_memory_ptr(0);
        const auto sdpa = instance->output_memory_ptr(1);
        const auto result = outputs.at("result").get_memory();
        ASSERT_NE(present, nullptr);
        ASSERT_NE(sdpa, nullptr);
        ASSERT_NE(result, nullptr);
        EXPECT_TRUE(engine.is_the_same_buffer(*result, *past));
        EXPECT_EQ(engine.is_the_same_buffer(*sdpa, *present), !expect_rolling);
        EXPECT_EQ(result->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, capacity, head_size}));
        EXPECT_EQ(sdpa->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, sdpa_seq_len, head_size}));

        const auto present_ref = make_token_values(batch, heads, head_size, present_resident_len, present_front_idx, present_resident_len);
        const auto sdpa_ref = make_token_values(batch, heads, head_size, sdpa_seq_len, sdpa_front_idx, sdpa_seq_len);
        EXPECT_THAT(read_token_values(result, batch, heads, head_size, present_resident_len), testing::ElementsAreArray(present_ref));
        EXPECT_THAT(read_token_values(sdpa, batch, heads, head_size, sdpa_seq_len), testing::ElementsAreArray(sdpa_ref));
    };

    run_and_verify(1, 16, 10, false);
    run_and_verify(2, 32, 32, true);
    run_and_verify(1, 16, 16, true);
}

TEST(stateless_kv_runtime, zero_length_past) {
    auto& engine = get_test_engine();

    constexpr int64_t batch = 1;
    constexpr int64_t heads = 2;
    constexpr int64_t past_capacity = 0;
    constexpr int64_t present_capacity = 16;
    constexpr int64_t new_token_len = 2;
    constexpr int64_t present_len = new_token_len;
    constexpr int64_t head_size = 4;
    const auto past_layout = layout{ov::Shape{heads, past_capacity, head_size}, data_types::f32, format::bfyx};
    const auto present_layout = layout{ov::Shape{batch, heads, present_capacity, head_size}, data_types::f32, format::bfyx};
    const auto new_token_layout = layout{ov::Shape{batch, heads, new_token_len, head_size}, data_types::f32, format::bfyx};
    const auto seq_len_layout = layout{ov::Shape{1}, data_types::i64, format::bfyx};

    auto topo = make_stateless_kv_topology(new_token_layout, data_types::f32, true);
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);

    auto past = engine.allocate_memory(past_layout);
    auto present = engine.allocate_memory(present_layout);
    auto new_token = engine.allocate_memory(new_token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    std::vector<float> token_values(new_token_layout.count());
    std::iota(token_values.begin(), token_values.end(), 1000.0f);
    set_values(new_token, token_values);
    set_values<int64_t>(seq_len, {present_len});

    const auto expected = expected_concatenated_cache({}, token_values, ov::Shape{batch, heads, past_capacity, head_size}, new_token_len, 0);

    net.set_input_data("past", past);
    net.set_input_data("new_token", new_token);
    net.set_input_data("present_len", seq_len);
    net.set_output_memory("result", present);

    const auto outputs = net.execute();
    const auto result = outputs.at("result").get_memory();
    const auto kv_output = net.get_primitive("stateless_kv")->output_memory_ptr(0);

    ASSERT_NE(result, nullptr);
    ASSERT_NE(kv_output, nullptr);
    EXPECT_TRUE(engine.is_the_same_buffer(*result, *present));
    EXPECT_TRUE(engine.is_the_same_buffer(*kv_output, *present));
    EXPECT_EQ(kv_output->get_layout().get_partial_shape(), ov::PartialShape({batch, heads, new_token_len, head_size}));

    EXPECT_THAT(read_token_values(kv_output, batch, heads, head_size, new_token_len), testing::ElementsAreArray(expected));
}

TEST(stateless_kv_runtime, caller_output_binding_respects_inplace_contract) {
    auto& engine = get_test_engine();
    const layout past_layout{ov::Shape{1, 2, 16, 4}, data_types::f32, format::bfyx};
    const layout token_layout{ov::Shape{1, 2, 1, 4}, data_types::f32, format::bfyx};
    const layout seq_len_layout{ov::Shape{1}, data_types::i64, format::bfyx};

    auto topo = make_stateless_kv_topology(token_layout);
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    // network::may_alias() always rejects on out-of-order queues.
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network net(engine, topo, config);

    auto past = engine.allocate_memory(past_layout, allocation_type::usm_host);
    auto token = engine.allocate_memory(token_layout, allocation_type::usm_host);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    std::vector<float> expected(past_layout.count(), 1.0f);
    set_values(past, expected);
    set_values(token, std::vector<float>(token_layout.count(), 3.0f));
    set_values<int64_t>(seq_len, {5});
    net.set_input_data("past", past);
    net.set_input_data("new_token", token);
    net.set_input_data("present_len", seq_len);

    EXPECT_TRUE(net.may_alias("result", "past"));
    EXPECT_FALSE(net.may_alias("result", "new_token"));

    net.set_output_memory("result", past, true);
    auto outputs = net.execute();
    auto result = outputs.at("result").get_memory();
    auto kv_output = net.get_primitive("stateless_kv")->output_memory_ptr(0);
    ASSERT_NE(result, nullptr);
    ASSERT_NE(kv_output, nullptr);
    EXPECT_TRUE(engine.is_the_same_buffer(*result, *past));
    EXPECT_TRUE(engine.is_the_same_buffer(*kv_output, *past));

    for (size_t head = 0; head < 2; ++head)
        std::fill_n(expected.begin() + head * 16 * 4 + 4 * 4, 4, 3.0f);
    mem_lock<float, mem_lock_type::read> actual(past, get_test_stream());
    EXPECT_THAT(std::vector<float>(actual.begin(), actual.begin() + expected.size()), testing::ElementsAreArray(expected));
}

// A reader of past scheduled after stateless_kv restricts it from sharing past's buffer, so a Result bound
// to past (bypassing network::may_alias()) must not make stateless_kv update past in place.
TEST(stateless_kv_runtime, restricted_past_forces_private_present) {
    auto& engine = get_test_engine();
    const layout past_layout{ov::Shape{1, 2, 16, 4}, data_types::f32, format::bfyx};
    const layout token_layout{ov::Shape{1, 2, 1, 4}, data_types::f32, format::bfyx};
    const layout seq_len_layout{ov::Shape{1}, data_types::i64, format::bfyx};

    auto topo = make_stateless_kv_topology(token_layout);
    // Reading output 1 orders this reader of past after stateless_kv.
    topo.add(eltwise("late_reader", input_info("past"), input_info("stateless_kv", 1), eltwise_mode::sum));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network net(engine, topo, config);

    auto past = engine.allocate_memory(past_layout, allocation_type::usm_host);
    auto token = engine.allocate_memory(token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    set_values(past, std::vector<float>(past_layout.count(), 1.0f));
    set_values(token, std::vector<float>(token_layout.count(), 3.0f));
    // Full capacity keeps output 1 the same shape as past for the eltwise.
    set_values<int64_t>(seq_len, {16});
    net.set_input_data("past", past);
    net.set_input_data("new_token", token);
    net.set_input_data("present_len", seq_len);
    EXPECT_FALSE(net.may_alias("result", "past"));

    net.set_output_memory("result", past, true);
    net.execute();
    auto kv_output = net.get_primitive("stateless_kv")->output_memory_ptr(0);
    ASSERT_NE(kv_output, nullptr);
    EXPECT_FALSE(engine.is_the_same_buffer(*kv_output, *past));
}

// Growing present over a caller buffer that also backs past changes the head pitch, so stateless_kv must not
// update in place: it computes into its own buffer and result copies that into the caller buffer.
TEST(stateless_kv_runtime, concat_growth_with_aliased_caller_buffer) {
    auto& engine = get_test_engine();

    constexpr int64_t heads = 2;
    constexpr int64_t head_size = 4;
    constexpr int64_t past_capacity = 16;
    constexpr int64_t new_token_len = 2;
    constexpr int64_t present_len = past_capacity + new_token_len;
    const layout past_layout{ov::PartialShape{1, heads, past_capacity, head_size}, data_types::f32, format::bfyx};
    const layout present_layout{ov::PartialShape{1, heads, present_len, head_size}, data_types::f32, format::bfyx};
    const layout token_layout{ov::PartialShape{1, heads, new_token_len, head_size}, data_types::f32, format::bfyx};
    const layout seq_len_layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    auto topo = make_stateless_kv_topology(token_layout);
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);

    auto caller_buffer = engine.allocate_memory(present_layout, allocation_type::usm_host);
    auto past = engine.reinterpret_buffer(*caller_buffer, past_layout);
    auto new_token = engine.allocate_memory(token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    std::vector<float> past_values(past_layout.count());
    std::iota(past_values.begin(), past_values.end(), 0.0f);
    std::vector<float> token_values(token_layout.count());
    std::iota(token_values.begin(), token_values.end(), 1000.0f);
    set_values(past, past_values);
    set_values(new_token, token_values);
    set_values<int64_t>(seq_len, {present_len});

    const auto expected = expected_concatenated_cache(past_values, token_values, past_layout.get_shape(), present_len, past_capacity);

    net.set_input_data("past", past);
    net.set_input_data("new_token", new_token);
    net.set_input_data("present_len", seq_len);
    net.set_output_memory("result", caller_buffer, true);

    auto outputs = net.execute();
    auto result = outputs.at("result").get_memory();
    auto kv_output = net.get_primitive("stateless_kv")->output_memory_ptr(0);
    ASSERT_NE(result, nullptr);
    ASSERT_NE(kv_output, nullptr);
    EXPECT_TRUE(engine.is_the_same_buffer(*result, *caller_buffer));
    EXPECT_FALSE(engine.is_the_same_buffer(*kv_output, *caller_buffer));

    EXPECT_THAT(read_token_values(caller_buffer, 1, heads, head_size, present_len), testing::ElementsAreArray(expected));
}

// stateless_kv must not write f32 present into the f16 buffer of a converting Result.
TEST(stateless_kv_runtime, converting_result_does_not_share_present_buffer) {
    auto& engine = get_test_engine();

    constexpr int64_t heads = 2;
    constexpr int64_t capacity = 16;
    constexpr int64_t head_size = 4;
    constexpr int64_t present_len = 5;
    const layout past_layout{ov::PartialShape{1, heads, capacity, head_size}, data_types::f32, format::bfyx};
    const layout token_layout{ov::PartialShape{1, heads, 1, head_size}, data_types::f32, format::bfyx};
    const layout seq_len_layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    auto topo = make_stateless_kv_topology(token_layout, data_types::f16);
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);

    auto past = engine.allocate_memory(past_layout);
    auto new_token = engine.allocate_memory(token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    std::vector<float> past_values(past_layout.count());
    std::iota(past_values.begin(), past_values.end(), 0.0f);
    set_values(past, past_values);
    set_values(new_token, std::vector<float>(token_layout.count(), 1000.0f));
    set_values<int64_t>(seq_len, {present_len});

    auto expected = past_values;
    for (int64_t head = 0; head < heads; ++head)
        std::fill_n(expected.begin() + (head * capacity + present_len - 1) * head_size, head_size, 1000.0f);

    net.set_input_data("past", past);
    net.set_input_data("new_token", new_token);
    net.set_input_data("present_len", seq_len);

    auto outputs = net.execute();
    auto result = outputs.at("result").get_memory();
    auto kv_output = net.get_primitive("stateless_kv")->output_memory_ptr(0);
    ASSERT_NE(result, nullptr);
    ASSERT_NE(kv_output, nullptr);
    EXPECT_FALSE(engine.is_the_same_buffer(*kv_output, *result));

    mem_lock<ov::float16, mem_lock_type::read> actual(result, get_test_stream());
    for (int64_t head = 0; head < heads; ++head) {
        for (int64_t i = 0; i < present_len * head_size; ++i) {
            const auto offset = static_cast<size_t>(head * capacity * head_size + i);
            ASSERT_FLOAT_EQ(static_cast<float>(actual[offset]), expected[offset]) << "index=" << offset;
        }
    }
}

// The private present buffer of a converting Result is kept across executions while it is large enough.
TEST(stateless_kv_runtime, converting_result_reuses_private_present_buffer) {
    auto& engine = get_test_engine();

    constexpr int64_t heads = 2;
    constexpr int64_t head_size = 4;
    const layout token_layout{ov::PartialShape{1, heads, 1, head_size}, data_types::f32, format::bfyx};
    const layout seq_len_layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    auto topo = make_stateless_kv_topology(token_layout, data_types::f16);
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);

    auto new_token = engine.allocate_memory(token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    net.set_input_data("new_token", new_token);
    net.set_input_data("present_len", seq_len);

    auto run = [&](int64_t capacity, int64_t present_len) -> memory::ptr {
        const layout past_layout{ov::PartialShape{1, heads, capacity, head_size}, data_types::f32, format::bfyx};
        auto past = engine.allocate_memory(past_layout);
        std::vector<float> past_values(past_layout.count());
        std::iota(past_values.begin(), past_values.end(), 0.0f);
        set_values(past, past_values);
        const float token_value = 1000.0f + static_cast<float>(present_len);
        set_values(new_token, std::vector<float>(token_layout.count(), token_value));
        set_values<int64_t>(seq_len, {present_len});
        net.set_input_data("past", past);

        auto outputs = net.execute();
        auto result = outputs.at("result").get_memory();
        auto kv_output = net.get_primitive("stateless_kv")->output_memory_ptr(0);
        EXPECT_NE(result, nullptr);
        EXPECT_NE(kv_output, nullptr);
        if (!result || !kv_output)
            return nullptr;
        EXPECT_FALSE(engine.is_the_same_buffer(*kv_output, *result));

        auto expected = past_values;
        for (int64_t head = 0; head < heads; ++head)
            std::fill_n(expected.begin() + (head * capacity + present_len - 1) * head_size, head_size, token_value);
        mem_lock<ov::float16, mem_lock_type::read> actual(result, get_test_stream());
        for (int64_t head = 0; head < heads; ++head) {
            for (int64_t i = 0; i < present_len * head_size; ++i) {
                const auto offset = static_cast<size_t>(head * capacity * head_size + i);
                EXPECT_FLOAT_EQ(static_cast<float>(actual[offset]), expected[offset])
                    << "capacity=" << capacity << " present_len=" << present_len << " index=" << offset;
            }
        }
        return kv_output;
    };

    auto first = run(16, 5);
    ASSERT_NE(first, nullptr);
    for (int64_t present_len : {6, 7}) {
        auto kv_output = run(16, present_len);
        ASSERT_NE(kv_output, nullptr);
        EXPECT_TRUE(engine.is_the_same_buffer(*kv_output, *first)) << "present_len=" << present_len;
    }

    // A larger cache needs a larger buffer; shrinking back must keep using it.
    auto grown = run(32, 20);
    ASSERT_NE(grown, nullptr);
    auto shrunk = run(16, 8);
    ASSERT_NE(shrunk, nullptr);
    EXPECT_TRUE(engine.is_the_same_buffer(*shrunk, *grown));
}

namespace {

bool gpu_supports_usm(ov::Core& core) {
    const auto caps = core.get_property("GPU", ov::device::capabilities);
    return std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::USM_MEMORY) != caps.end();
}

// The default context is an OCL or a SYCL context depending on the GPU runtime, and ClContext accepts only an OpenCL
// context, so USM tensors are created through the generic RemoteContext API with the parameters ClContext would pass.
ov::RemoteTensor allocate_usm_tensor(ov::RemoteContext& context,
                                     const ov::element::Type& type,
                                     const ov::Shape& shape,
                                     ov::intel_gpu::SharedMemType mem_type) {
    return context.create_tensor(type, shape, {ov::intel_gpu::shared_mem_type(mem_type)});
}

// Wraps a USM pointer of the context, such as a view of a part of a USM tensor.
ov::RemoteTensor wrap_usm_ptr(ov::RemoteContext& context, const ov::element::Type& type, const ov::Shape& shape, void* usm_ptr) {
    return context.create_tensor(type,
                                 shape,
                                 {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_USER_BUFFER),
                                  ov::intel_gpu::mem_handle(static_cast<ov::intel_gpu::gpu_handle_param>(usm_ptr))});
}

void* get_usm_ptr(const ov::RemoteTensor& tensor) {
    return tensor.get_params().at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>();
}

// Output 0 is present; with_past_reader adds output 1 = past * 2, a second reader of past.
std::shared_ptr<ov::Model> make_stateless_kv_model(size_t new_token_len, bool with_past_reader = false) {
    auto past = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, -1, 4});
    auto token = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, new_token_len, 4});
    auto present_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1});
    auto kv = std::make_shared<ov::intel_gpu::op::StatelessKV>(past, token, present_len, 2, true);
    ov::OutputVector outputs{kv->output(0)};
    if (with_past_reader) {
        auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f});
        outputs.push_back(std::make_shared<ov::op::v1::Multiply>(past, scale));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{past, token, present_len});
}

// KV caches written by ScatterUpdate and read by attention, both caches also outputs, as the llama.cpp OpenVINO backend
// builds them. With dynamic shapes StatelessKVFusion does not apply, so they run as scatter_update.
// Inputs: q, mask, rows, update, past_k, past_v. Outputs: attention, present_k, present_v.
std::shared_ptr<ov::Model> make_scatter_update_attention_model(int64_t heads, int64_t head_size) {
    const auto et = ov::element::f16;
    auto q = std::make_shared<ov::op::v0::Parameter>(et, ov::PartialShape{1, heads, -1, head_size});
    auto mask = std::make_shared<ov::op::v0::Parameter>(et, ov::PartialShape{1, 1, -1, -1});
    auto rows = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
    const ov::PartialShape cache_shape{1, 1, -1, heads * head_size};
    auto update = std::make_shared<ov::op::v0::Parameter>(et, cache_shape);
    auto past_k = std::make_shared<ov::op::v0::Parameter>(et, cache_shape);
    auto past_v = std::make_shared<ov::op::v0::Parameter>(et, cache_shape);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
    auto present_k = std::make_shared<ov::op::v3::ScatterUpdate>(past_k, rows, update, axis);
    auto present_v = std::make_shared<ov::op::v3::ScatterUpdate>(past_v, rows, update, axis);
    const auto to_heads = [&](const ov::Output<ov::Node>& cache) {
        auto split = std::make_shared<ov::op::v1::Reshape>(
            cache, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {int64_t{1}, int64_t{-1}, heads, head_size}), false);
        return std::make_shared<ov::op::v1::Transpose>(split, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3}));
    };
    auto attention = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, to_heads(present_k), to_heads(present_v), mask, false);
    return std::make_shared<ov::Model>(ov::OutputVector{attention, present_k, present_v},
                                       ov::ParameterVector{q, mask, rows, update, past_k, past_v});
}

enum class present_binding { none, live_rows, whole_cache };

// Binds one inference of make_scatter_update_attention_model: a zero query and mask, so attention weighs every cached row
// equally; rows [first, first + rows) of the caches set to value; past as a view of the first first + rows rows of the
// caller buffers; present unbound, as the same view, or as the whole buffer (as the llama.cpp OpenVINO backend binds it).
void bind_scatter_update_attention(ov::InferRequest& request,
                                   ov::RemoteContext& context,
                                   ov::RemoteTensor& cache_k,
                                   ov::RemoteTensor& cache_v,
                                   size_t heads,
                                   size_t head_size,
                                   size_t first,
                                   size_t rows,
                                   float value,
                                   present_binding present) {
    const auto et = ov::element::f16;
    const size_t length = first + rows;
    ov::Tensor q(et, {1, heads, rows, head_size});
    std::fill_n(q.data<ov::float16>(), q.get_size(), ov::float16(0.0f));
    ov::Tensor mask(et, {1, 1, rows, length});
    std::fill_n(mask.data<ov::float16>(), mask.get_size(), ov::float16(0.0f));
    ov::Tensor row_ids(ov::element::i64, {rows});
    std::iota(row_ids.data<int64_t>(), row_ids.data<int64_t>() + rows, static_cast<int64_t>(first));
    ov::Tensor update(et, {1, 1, rows, heads * head_size});
    std::fill_n(update.data<ov::float16>(), update.get_size(), ov::float16(value));
    const ov::Shape live_shape{1, 1, length, heads * head_size};
    request.set_input_tensor(0, q);
    request.set_input_tensor(1, mask);
    request.set_input_tensor(2, row_ids);
    request.set_input_tensor(3, update);
    request.set_input_tensor(4, wrap_usm_ptr(context, et, live_shape, get_usm_ptr(cache_k)));
    request.set_input_tensor(5, wrap_usm_ptr(context, et, live_shape, get_usm_ptr(cache_v)));
    if (present != present_binding::none) {
        const auto shape = present == present_binding::live_rows ? live_shape : cache_k.get_shape();
        request.set_output_tensor(1, wrap_usm_ptr(context, et, shape, get_usm_ptr(cache_k)));
        request.set_output_tensor(2, wrap_usm_ptr(context, et, shape, get_usm_ptr(cache_v)));
    }
}

float first_f16_value(const ov::Tensor& tensor) {
    ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(host);
    return static_cast<float>(host.data<const ov::float16>()[0]);
}

// Number of runtime layers of the given type, and all runtime layer types for the failure message.
size_t count_runtime_layers(const ov::CompiledModel& compiled_model, const std::string& type, std::string& runtime_layers) {
    size_t count = 0;
    for (const auto& op : compiled_model.get_runtime_model()->get_ops()) {
        const auto it = op->get_rt_info().find(ov::exec_model_info::LAYER_TYPE);
        const auto layer_type = it != op->get_rt_info().end() ? it->second.as<std::string>() : std::string("?");
        count += layer_type == type ? 1 : 0;
        runtime_layers += layer_type + " ";
    }
    return count;
}

// The scatter_update tests below cover the unfused path: both caches stay scatter_update, no stateless_kv.
void expect_unfused_scatter_update_caches(const ov::CompiledModel& compiled_model) {
    std::string runtime_layers;
    ASSERT_EQ(count_runtime_layers(compiled_model, "scatter_update", runtime_layers), 2u) << "runtime layers: " << runtime_layers;
    runtime_layers.clear();
    ASSERT_EQ(count_runtime_layers(compiled_model, "stateless_kv", runtime_layers), 0u) << "runtime layers: " << runtime_layers;
}

}  // namespace

class stateless_kv_caller_host_output : public testing::TestWithParam<bool> {};

// The caller output shares past's USM-host allocation, whether past is a remote or plain host tensor.
TEST_P(stateless_kv_caller_host_output, repeated_inference) {
    ov::Core core;
    if (!gpu_supports_usm(core)) {
        GTEST_SKIP() << "USM is not supported";
    }

    auto context = core.get_default_context("GPU");
    auto compiled_model = core.compile_model(make_stateless_kv_model(1), context, ov::hint::inference_precision(ov::element::f32));

    const ov::Shape cache_shape{1, 2, 16, 4};
    auto cache_allocation = allocate_usm_tensor(context, ov::element::f32, cache_shape, ov::intel_gpu::SharedMemType::USM_HOST_BUFFER);
    auto* cache = static_cast<float*>(get_usm_ptr(cache_allocation));
    ASSERT_NE(cache, nullptr);
    ov::Tensor past_tensor(ov::element::f32, cache_shape, cache);
    ov::Tensor present_tensor(ov::element::f32, cache_shape, cache);
    ov::Tensor token_tensor(ov::element::f32, {1, 2, 1, 4});
    ov::Tensor length_tensor(ov::element::i64, {1});
    auto request = compiled_model.create_infer_request();
    std::vector<float> expected(ov::shape_size(cache_shape), 1.0f);
    std::copy(expected.begin(), expected.end(), cache);
    if (GetParam()) {
        request.set_input_tensor(0, cache_allocation);
    } else {
        request.set_input_tensor(0, past_tensor);
    }
    request.set_input_tensor(1, token_tensor);
    request.set_input_tensor(2, length_tensor);
    request.set_output_tensor(0, present_tensor);

    for (int64_t length : {5, 6, 7}) {
        const float token_value = static_cast<float>(length);
        std::fill_n(token_tensor.data<float>(), token_tensor.get_size(), token_value);
        length_tensor.data<int64_t>()[0] = length;
        OV_ASSERT_NO_THROW(request.infer());

        auto actual = request.get_output_tensor(0);
        ASSERT_FALSE(actual.is<ov::RemoteTensor>());
        ASSERT_EQ(actual.data(), cache);
        ASSERT_EQ(actual.get_shape(), cache_shape);
        for (size_t head = 0; head < 2; ++head)
            std::fill_n(expected.begin() + head * 16 * 4 + static_cast<size_t>(length - 1) * 4, 4, token_value);
        // Rows at or beyond present_len are undefined when the plugin falls back to a copy.
        for (size_t head = 0; head < 2; ++head) {
            for (size_t i = 0; i < static_cast<size_t>(length) * 4; ++i) {
                const size_t offset = head * 16 * 4 + i;
                ASSERT_FLOAT_EQ(actual.data<const float>()[offset], expected[offset]) << "length=" << length << " index=" << offset;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, stateless_kv_caller_host_output, testing::Bool(), [](const testing::TestParamInfo<bool>& info) {
    return info.param ? "RemotePast" : "CallerHostPast";
});

// Another reader of past must still see the original past, whether or not present is bound over it.
TEST(stateless_kv_runtime, infer_request_aliased_past_with_another_reader) {
    ov::Core core;
    if (!gpu_supports_usm(core)) {
        GTEST_SKIP() << "USM is not supported";
    }

    auto context = core.get_default_context("GPU");
    auto compiled_model = core.compile_model(make_stateless_kv_model(1, true), context, ov::hint::inference_precision(ov::element::f32));
    auto request = compiled_model.create_infer_request();

    const ov::Shape cache_shape{1, 2, 16, 4};
    auto cache_allocation = allocate_usm_tensor(context, ov::element::f32, cache_shape, ov::intel_gpu::SharedMemType::USM_HOST_BUFFER);
    auto* cache = static_cast<float*>(get_usm_ptr(cache_allocation));
    ov::Tensor past_tensor(ov::element::f32, cache_shape, cache);
    ov::Tensor present_tensor(ov::element::f32, cache_shape, cache);
    ov::Tensor token_tensor(ov::element::f32, {1, 2, 1, 4});
    ov::Tensor length_tensor(ov::element::i64, {1});
    request.set_input_tensor(0, past_tensor);
    request.set_input_tensor(1, token_tensor);
    request.set_input_tensor(2, length_tensor);
    request.set_output_tensor(0, present_tensor);

    std::vector<float> original(ov::shape_size(cache_shape));
    for (size_t i = 0; i < original.size(); ++i)
        original[i] = static_cast<float>(i % 13 + 1);
    constexpr int64_t length = 5;
    constexpr float token_value = 100.0f;
    std::fill_n(token_tensor.data<float>(), token_tensor.get_size(), token_value);
    length_tensor.data<int64_t>()[0] = length;

    auto expected_present = original;
    for (size_t head = 0; head < 2; ++head)
        std::fill_n(expected_present.begin() + head * 16 * 4 + static_cast<size_t>(length - 1) * 4, 4, token_value);

    // An unsafe in-place update would race with the past reader, so repeat to catch it reliably.
    for (int iter = 0; iter < 8; ++iter) {
        std::copy(original.begin(), original.end(), cache);
        OV_ASSERT_NO_THROW(request.infer());

        auto present = request.get_output_tensor(0);
        auto scaled_past = request.get_output_tensor(1);
        ASSERT_EQ(present.data(), cache);
        ASSERT_EQ(scaled_past.get_shape(), cache_shape);
        // Rows at or beyond present_len are undefined when the plugin falls back to a copy.
        for (size_t head = 0; head < 2; ++head) {
            for (size_t i = 0; i < static_cast<size_t>(length) * 4; ++i) {
                const size_t offset = head * 16 * 4 + i;
                ASSERT_FLOAT_EQ(present.data<const float>()[offset], expected_present[offset]) << "iter=" << iter << " index=" << offset;
            }
        }
        for (size_t i = 0; i < original.size(); ++i) {
            ASSERT_FLOAT_EQ(scaled_past.data<const float>()[i], original[i] * 2.0f) << "iter=" << iter << " index=" << i;
        }
    }
}

// The first inference binds the outputs. ScatterUpdate is runtime-skippable, so the output chain stops at it instead of
// binding the caller output memory to its past input too.
TEST(scatter_update_kv_runtime, output_bound_on_first_inference) {
    ov::Core core;
    if (!gpu_supports_usm(core)) {
        GTEST_SKIP() << "USM is not supported";
    }
    constexpr size_t heads = 2, head_size = 16, rows = 8;
    auto context = core.get_default_context("GPU");
    auto compiled_model = core.compile_model(make_scatter_update_attention_model(heads, head_size), context);
    ASSERT_NO_FATAL_FAILURE(expect_unfused_scatter_update_caches(compiled_model));
    const ov::Shape cache_shape{1, 1, 8 * rows, heads * head_size};
    auto cache_k = allocate_usm_tensor(context, ov::element::f16, cache_shape, ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER);
    auto cache_v = allocate_usm_tensor(context, ov::element::f16, cache_shape, ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER);
    // The caches are reused, so every iteration writes its own value: a dropped write leaves the previous one.
    float value = 3.0f;
    for (const auto present : {present_binding::live_rows, present_binding::none, present_binding::live_rows}) {
        auto request = compiled_model.create_infer_request();
        bind_scatter_update_attention(request, context, cache_k, cache_v, heads, head_size, 0, rows, value, present);
        OV_ASSERT_NO_THROW(request.infer());
        ASSERT_FLOAT_EQ(first_f16_value(request.get_output_tensor(0)), value) << "present " << static_cast<int>(present);
        ASSERT_FLOAT_EQ(first_f16_value(request.get_output_tensor(1)), value) << "present " << static_cast<int>(present);
        value += 1.0f;
    }
}

// Past is a new view of the growing live prefix of one caller usm_device buffer each, every inference, and present is the
// whole buffer. Each inference allocates the output buffers before the bound memory replaces them; those buffers have to go
// back to the memory pool, or device memory grows with every inference.
TEST(scatter_update_kv_runtime, growing_caller_view_returns_output_buffer) {
    ov::Core core;
    if (!gpu_supports_usm(core)) {
        GTEST_SKIP() << "USM is not supported";
    }
    constexpr size_t heads = 2, head_size = 16, step_rows = 8, steps = 8;
    auto context = core.get_default_context("GPU");
    auto compiled_model = core.compile_model(make_scatter_update_attention_model(heads, head_size), context);
    ASSERT_NO_FATAL_FAILURE(expect_unfused_scatter_update_caches(compiled_model));
    auto request = compiled_model.create_infer_request();
    const ov::Shape cache_shape{1, 1, step_rows * steps, heads * head_size};
    auto cache_k = allocate_usm_tensor(context, ov::element::f16, cache_shape, ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER);
    auto cache_v = allocate_usm_tensor(context, ov::element::f16, cache_shape, ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER);
    const auto device_memory = [&]() {
        return core.get_property("GPU", ov::intel_gpu::memory_statistics).at("usm_device");
    };

    uint64_t memory_after_first_round = 0;
    for (size_t round = 0; round < 3; ++round) {
        float sum = 0.0f;
        for (size_t step = 1; step <= steps; ++step) {
            const float value = static_cast<float>(round + step);
            sum += value;
            bind_scatter_update_attention(request,
                                          context,
                                          cache_k,
                                          cache_v,
                                          heads,
                                          head_size,
                                          step_rows * (step - 1),
                                          step_rows,
                                          value,
                                          present_binding::whole_cache);
            OV_ASSERT_NO_THROW(request.infer());
            // the mean of every V row written so far: the cache carries the earlier rows over. A chunk left from the
            // previous round moves the mean by at least 1 / steps; f16 attention on an iGPU rounds by a few ulps
            ASSERT_NEAR(first_f16_value(request.get_output_tensor(0)), sum / step, 0.05f) << "round " << round << " step " << step;
        }
        if (round == 0) {
            memory_after_first_round = device_memory();
        }
    }
    EXPECT_EQ(device_memory(), memory_after_first_round);
}

// The same with the stateless_kv primitive: past is a growing view of one caller usm_device buffer, present is the whole
// buffer, and device memory must not grow from one round to the next.
TEST(stateless_kv_runtime, growing_caller_view_returns_output_buffer) {
    ov::Core core;
    if (!gpu_supports_usm(core)) {
        GTEST_SKIP() << "USM is not supported";
    }
    constexpr size_t step_rows = 8, steps = 8, head_size = 16;
    const auto et = ov::element::f16;
    auto past = std::make_shared<ov::op::v0::Parameter>(et, ov::PartialShape{1, 1, -1, head_size});
    auto token = std::make_shared<ov::op::v0::Parameter>(et, ov::Shape{1, 1, step_rows, head_size});
    auto present_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1});
    auto kv = std::make_shared<ov::intel_gpu::op::StatelessKV>(past, token, present_len, 2, true);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{kv->output(0)}, ov::ParameterVector{past, token, present_len});
    auto context = core.get_default_context("GPU");
    auto compiled_model = core.compile_model(model, context);
    std::string runtime_layers;
    ASSERT_EQ(count_runtime_layers(compiled_model, "stateless_kv", runtime_layers), 1u) << "runtime layers: " << runtime_layers;
    auto request = compiled_model.create_infer_request();
    const ov::Shape cache_shape{1, 1, step_rows * (steps + 1), head_size};
    auto cache = allocate_usm_tensor(context, et, cache_shape, ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER);
    ov::Tensor token_tensor(et, {1, 1, step_rows, head_size});
    ov::Tensor length_tensor(ov::element::i64, {1});
    const auto device_memory = [&]() {
        return core.get_property("GPU", ov::intel_gpu::memory_statistics).at("usm_device");
    };

    uint64_t memory_after_first_round = 0;
    for (size_t round = 0; round < 3; ++round) {
        for (size_t step = 1; step <= steps; ++step) {
            const float value = static_cast<float>(round + step);
            const size_t length = step_rows * (step + 1);
            std::fill_n(token_tensor.data<ov::float16>(), token_tensor.get_size(), ov::float16(value));
            length_tensor.data<int64_t>()[0] = static_cast<int64_t>(length);
            request.set_input_tensor(0, wrap_usm_ptr(context, et, {1, 1, step_rows * step, head_size}, get_usm_ptr(cache)));
            request.set_input_tensor(1, token_tensor);
            request.set_input_tensor(2, length_tensor);
            request.set_output_tensor(0, wrap_usm_ptr(context, et, cache_shape, get_usm_ptr(cache)));
            OV_ASSERT_NO_THROW(request.infer());
            ov::Tensor present(et, cache_shape);
            request.get_output_tensor(0).copy_to(present);
            // the new rows end at present_len
            ASSERT_FLOAT_EQ(static_cast<float>(present.data<const ov::float16>()[(length - 1) * head_size]), value) << "round " << round << " step " << step;
        }
        if (round == 0) {
            memory_after_first_round = device_memory();
        }
    }
    EXPECT_EQ(device_memory(), memory_after_first_round);
}

// Each length input is either a constant (visible to compile-time shape inference) or a runtime input (known only at execution).
// Any mix must build, and give the right result once the runtime inputs are supplied.
struct stateless_kv_input_kind_params {
    bool has_cur_len;
    bool seq_len_const;
    bool total_seq_len_const;
    bool cur_len_const;
    bool static_past;
};

class stateless_kv_input_kind : public testing::TestWithParam<stateless_kv_input_kind_params> {};

TEST_P(stateless_kv_input_kind, build_and_execute) {
    const auto& params = GetParam();
    auto& engine = get_test_engine();

    constexpr int64_t heads = 2;
    constexpr int64_t head_size = 4;
    constexpr int64_t capacity = 8;
    constexpr int64_t present_len = 5;
    const int64_t new_token_len = params.has_cur_len ? 2 : 1;
    const int64_t cur_len = params.has_cur_len ? 1 : new_token_len;
    const int64_t past_len = present_len - cur_len;
    const int64_t total_len = past_len + new_token_len;
    const layout past_layout{ov::PartialShape{1, heads, capacity, head_size}, data_types::f32, format::bfyx};
    const layout token_layout{ov::PartialShape{1, heads, new_token_len, head_size}, data_types::f32, format::bfyx};
    const layout len_layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    std::vector<input_info> kv_inputs = {input_info("past"), input_info("new_token"), input_info("seq_len"), input_info("total_seq_len")};
    if (params.has_cur_len) {
        kv_inputs.emplace_back("cur_len");
    }
    auto prim = stateless_kv("stateless_kv", kv_inputs, 2, true);
    prim.num_outputs = 2;
    prim.output_data_types = {data_types::f32, data_types::f32};

    topology topo;
    topo.add(input_layout("past", params.static_past ? past_layout : layout{ov::PartialShape{1, heads, -1, head_size}, data_types::f32, format::bfyx}));
    topo.add(input_layout("new_token", token_layout));

    // Constants go into the topology; runtime ones are bound after the network is built.
    std::vector<std::pair<std::string, memory::ptr>> runtime_inputs;
    const auto add_len = [&](const std::string& id, int64_t value, bool is_const) {
        auto mem = engine.allocate_memory(len_layout);
        set_values<int64_t>(mem, {value});
        if (is_const) {
            topo.add(data(id, mem));
        } else {
            topo.add(input_layout(id, len_layout));
            runtime_inputs.emplace_back(id, mem);
        }
    };
    add_len("seq_len", present_len, params.seq_len_const);
    add_len("total_seq_len", total_len, params.total_seq_len_const);
    if (params.has_cur_len) {
        add_len("cur_len", cur_len, params.cur_len_const);
    }
    topo.add(prim);
    topo.add(reorder("result", input_info("stateless_kv", 0), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    std::unique_ptr<network> net;
    ASSERT_NO_THROW(net = std::make_unique<network>(engine, topo, config));

    auto past = engine.allocate_memory(past_layout);
    auto new_token = engine.allocate_memory(token_layout);
    set_values(past, std::vector<float>(past_layout.count(), 1.0f));
    set_values(new_token, std::vector<float>(token_layout.count(), 3.0f));
    net->set_input_data("past", past);
    net->set_input_data("new_token", new_token);
    for (const auto& [id, mem] : runtime_inputs) {
        net->set_input_data(id, mem);
    }

    decltype(net->execute()) outputs;
    ASSERT_NO_THROW(outputs = net->execute());
    const auto present = net->get_primitive("stateless_kv")->output_memory_ptr(0);
    ASSERT_NE(present, nullptr);
    EXPECT_EQ(present->get_layout().get_partial_shape(), ov::PartialShape({1, heads, capacity, head_size}));
    std::vector<float> reference(static_cast<size_t>(heads * present_len * head_size));
    for (int64_t head = 0; head < heads; ++head) {
        for (int64_t row = 0; row < present_len; ++row) {
            const auto offset = (head * present_len + row) * head_size;
            std::fill_n(reference.begin() + offset, head_size, row < past_len ? 1.0f : 3.0f);
        }
    }
    const auto result = outputs.at("result").get_memory();
    ASSERT_NE(result, nullptr);
    EXPECT_THAT(read_token_values(result, 1, heads, head_size, present_len), testing::ElementsAreArray(reference));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         stateless_kv_input_kind,
                         testing::Values(
                             // has_cur_len, seq_len_const, total_seq_len_const, cur_len_const, static_past
                             stateless_kv_input_kind_params{false, false, false, false, false},
                             stateless_kv_input_kind_params{false, false, false, false, true},
                             stateless_kv_input_kind_params{false, true, false, false, false},
                             stateless_kv_input_kind_params{false, true, false, false, true},
                             stateless_kv_input_kind_params{false, false, true, false, false},
                             stateless_kv_input_kind_params{false, false, true, false, true},
                             stateless_kv_input_kind_params{false, true, true, false, false},
                             stateless_kv_input_kind_params{true, false, false, false, false},
                             stateless_kv_input_kind_params{true, true, false, false, false},
                             stateless_kv_input_kind_params{true, true, false, false, true},
                             stateless_kv_input_kind_params{true, false, true, false, false},
                             stateless_kv_input_kind_params{true, false, false, true, false},
                             stateless_kv_input_kind_params{true, false, false, true, true},
                             stateless_kv_input_kind_params{true, true, true, false, false},
                             stateless_kv_input_kind_params{true, true, false, true, false},
                             stateless_kv_input_kind_params{true, false, true, true, false},
                             stateless_kv_input_kind_params{true, true, true, true, false}),
                         [](const testing::TestParamInfo<stateless_kv_input_kind_params>& info) {
                             const auto& p = info.param;
                             const auto kind = [](bool is_const) {
                                 return is_const ? "Const" : "Rt";
                             };
                             return std::string{"Seq"} + kind(p.seq_len_const) + "_Total" + kind(p.total_seq_len_const) +
                                    (p.has_cur_len ? std::string{"_Cur"} + kind(p.cur_len_const) : "") + (p.static_past ? "_StaticPast" : "_DynPast");
                         });

// Compressed KV caches (u8 also carries packed i4, f8e4m3) must have a stateless_kv implementation.
class stateless_kv_compressed_runtime : public testing::TestWithParam<data_types> {};

TEST_P(stateless_kv_compressed_runtime, compressed_cache_update) {
    const auto dt = GetParam();
    auto& engine = get_test_engine();

    constexpr int64_t batch = 1;
    constexpr int64_t heads = 2;
    constexpr int64_t capacity = 8;
    constexpr int64_t new_token_len = 2;
    constexpr int64_t head_size = 4;
    constexpr int64_t present_len = 5;
    const auto past_layout = layout{ov::PartialShape{batch, heads, capacity, head_size}, dt, format::bfyx};
    const auto new_token_layout = layout{ov::PartialShape{batch, heads, new_token_len, head_size}, dt, format::bfyx};
    const auto seq_len_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};

    auto stateless_kv_prim = stateless_kv("stateless_kv", {input_info("past"), input_info("new_token"), input_info("present_len")}, 2, true);
    stateless_kv_prim.num_outputs = 2;
    stateless_kv_prim.output_data_types = {dt, dt};

    topology topology(input_layout("past", layout{ov::PartialShape{batch, heads, -1, head_size}, dt, format::bfyx}),
                      input_layout("new_token", new_token_layout),
                      input_layout("present_len", seq_len_layout),
                      stateless_kv_prim,
                      reorder("result", input_info("stateless_kv", 0), format::bfyx, dt));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto past = engine.allocate_memory(past_layout);
    auto new_token = engine.allocate_memory(new_token_layout);
    auto seq_len = engine.allocate_memory(seq_len_layout);
    std::vector<uint8_t> past_values(past_layout.count());
    std::vector<uint8_t> new_token_values(new_token_layout.count());
    std::iota(past_values.begin(), past_values.end(), static_cast<uint8_t>(0));
    std::iota(new_token_values.begin(), new_token_values.end(), static_cast<uint8_t>(200));
    set_values(past, past_values);
    set_values(new_token, new_token_values);
    set_values<int64_t>(seq_len, {present_len});

    std::vector<uint8_t> expected = past_values;
    for (int64_t head = 0; head < heads; ++head) {
        std::copy_n(new_token_values.begin() + head * new_token_len * head_size,
                    new_token_len * head_size,
                    expected.begin() + (head * capacity + present_len - new_token_len) * head_size);
    }

    network.set_input_data("past", past);
    network.set_input_data("new_token", new_token);
    network.set_input_data("present_len", seq_len);
    network.set_output_memory("result", past);
    const auto outputs = network.execute();

    const auto output0 = network.get_primitive("stateless_kv")->output_memory_ptr(0);
    const auto result = outputs.at("result").get_memory();
    ASSERT_NE(output0, nullptr);
    ASSERT_NE(result, nullptr);
    EXPECT_TRUE(engine.is_the_same_buffer(*output0, *result));
    EXPECT_EQ(output0->get_layout().data_type, dt);
    mem_lock<uint8_t, mem_lock_type::read> output_lock(output0, get_test_stream());
    const std::vector<uint8_t> actual(output_lock.begin(), output_lock.begin() + expected.size());
    EXPECT_THAT(actual, testing::ElementsAreArray(expected));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         stateless_kv_compressed_runtime,
                         testing::Values(data_types::u8, data_types::f8e4m3),
                         [](const testing::TestParamInfo<data_types>& info) {
                             return ov::element::Type(info.param).get_type_name();
                         });
