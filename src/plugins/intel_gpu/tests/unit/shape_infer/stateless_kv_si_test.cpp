// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/stateless_kv.hpp>
#include <sstream>
#include <utility>

#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "openvino/core/validation_util.hpp"
#include "program_wrapper.h"
#include "stateless_kv_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace shape_infer_tests {

struct stateless_kv_test_params {
    std::vector<layout> input_layouts;
    int64_t concat_axis;
    bool is_seq_len_present_len;
    std::vector<layout> expected_layouts;
    int64_t window_size = -1;
    int64_t seq_len = -1;
    bool has_pos_idx = false;
    bool is_swc = true;
    bool has_min_present_len = false;
    int64_t min_present_len = -1;
};

class stateless_kv_test : public testing::TestWithParam<stateless_kv_test_params> {};

TEST_P(stateless_kv_test, shape_infer) {
    const auto& p = GetParam();

    auto& engine = get_test_engine();

    cldnn::program prog(engine);
    std::vector<std::shared_ptr<input_layout>> input_prims;
    std::vector<input_info> input_prim_ids;
    for (size_t i = 0; i < p.input_layouts.size(); ++i) {
        const auto prim_id = "data" + std::to_string(i);
        input_prims.push_back(std::make_shared<input_layout>(prim_id, p.input_layouts[i]));
        input_prim_ids.emplace_back(prim_id);
    }

    const auto concat_axis = ov::util::normalize(p.concat_axis, p.input_layouts[0].get_rank());
    auto stateless_kv_prim = std::make_shared<stateless_kv>("output",
                                                            input_prim_ids,
                                                            concat_axis,
                                                            p.is_seq_len_present_len,
                                                            p.window_size,
                                                            p.has_pos_idx,
                                                            p.window_size > 0 && p.is_swc,
                                                            p.has_min_present_len);
    stateless_kv_prim->num_outputs = 2;
    stateless_kv_prim->output_data_types = {p.input_layouts[0].data_type, p.input_layouts[0].data_type};
    auto& stateless_kv_node = prog.get_or_create(stateless_kv_prim);
    for (const auto& input_prim : input_prims) {
        auto& input_node = prog.get_or_create(input_prim);
        program_wrapper::add_connection(prog, input_node, stateless_kv_node);
    }

    auto params = stateless_kv_node.get_kernel_impl_params();
    if (p.seq_len >= 0) {
        auto seq_len_mem = engine.allocate_memory(p.input_layouts[2]);
        if (p.input_layouts[2].data_type == data_types::i32) {
            set_values<int32_t>(seq_len_mem, {static_cast<int32_t>(p.seq_len)});
        } else {
            set_values<int64_t>(seq_len_mem, {p.seq_len});
        }
        params->memory_deps.emplace(2, seq_len_mem);
    }
    if (p.min_present_len >= 0) {
        auto min_present_len_mem = engine.allocate_memory(p.input_layouts[3]);
        if (p.input_layouts[3].data_type == data_types::i32) {
            set_values<int32_t>(min_present_len_mem, {static_cast<int32_t>(p.min_present_len)});
        } else {
            set_values<int64_t>(min_present_len_mem, {p.min_present_len});
        }
        params->memory_deps.emplace(3, min_present_len_mem);
    }
    const auto result = stateless_kv_inst::calc_output_layouts<ov::PartialShape>(stateless_kv_node, *params);

    ASSERT_EQ(result.size(), 2);
    ASSERT_EQ(result, p.expected_layouts);
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    stateless_kv_test,
    testing::ValuesIn(std::vector<stateless_kv_test_params>{
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
        },
        {
            {
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{-1, 2, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            false,
            {
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,
            true,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            0,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{-1, 2, 16, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0001"}}},
            },
        },
        {
            {
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{-1, 2, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            -2,
            false,
            {
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,
            true,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            false,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 12}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            0,  // past=0
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 2, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            false,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 2, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 6}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            0,  // past=0, no overflow
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 17, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 17, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            17,  // past=0, overflow, sdpa len limits to new_token len
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx, padding{{0, 0, 1}, {0, 0, 3}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            10,  // past=9, overflow so already trimmed to 5~8, cur=9 requires 6~8, so pad 1,3
        },
        {
            {
                layout{ov::PartialShape{1, 2, 128, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 128, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 30, 4}, data_types::f16, format::bfyx, padding{{0, 0, 70}, {0, 0, 28}, padding::DynamicDimsMask{"0100"}}},
            },
            30,
            100,  // past=99, no overflow
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 2, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 5, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            9,  // past=7, no overflow, cur[1]=8 causes overflow so using new tensor for sdpa, len(cur)+windos-1=5 nopadding
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 2, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            5,
            10,  // past=8, no overflow, cur[0]=8 causes overflow so using new tensor for sdpa, len(cur)+window-1=6 nopadding
        },
        {
            {
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            false,
            {
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 5, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            2,
            7,  // past=7, overflow so already trimmed to 5~6, cur=4 causes overflow so using new tensor for sdpa, len(cur)+window-1=5 nopadding
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 2, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            false,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 3, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 5}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            1,  // non-swc, present=3 < window: sdpa covers all present rows
            false,
            false,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 2, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            false,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 5, 4}, data_types::f16, format::bfyx, padding{{0, 0, 2}, {0, 0, 1}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            5,  // non-swc, present=7 > window: sdpa starts at past-window+1=2
            false,
            false,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            false,
            {
                layout{ov::PartialShape{1, 2, 12, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 7, 4}, data_types::f16, format::bfyx, padding{{0, 0, 5}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            8,  // non-swc, past=8 + new=4 > capacity: present grows to 12, sdpa starts at past-window+1=5
            false,
            false,
        },
        {
            {
                layout{ov::PartialShape{1, 1, 16, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, ov::Dimension(16, 17), 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, -1, 4}, data_types::f32, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,  // Runtime total chooses between retaining L and growing by S.
            false,
            false,
            true,
            -1,
        },
        {
            {
                layout{ov::PartialShape{1, 1, 16, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, 16, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 5, 4}, data_types::f32, format::bfyx, padding{{}, {0, 0, 11}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            5,  // preallocated underfilled: L=16, total_rows=5, total=10
            false,
            false,
            true,
            10,
        },
        {
            {
                layout{ov::PartialShape{1, 1, 16, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, 16, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 3, 4}, data_types::f32, format::bfyx, padding{{}, {0, 0, 13}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            3,  // preallocated shrink: L=16, total_rows=3, total=3
            false,
            false,
            true,
            3,
        },
        {
            {
                layout{ov::PartialShape{1, 1, 7, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, 8, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 8, 4}, data_types::f32, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            8,  // growing L->L+1 with total_rows == total
            false,
            false,
            true,
            8,
        },
        {
            {
                layout{ov::PartialShape{1, 1, 7, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, 8, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 5, 4}, data_types::f32, format::bfyx, padding{{}, {0, 0, 3}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            5,  // growing L->L+1 underfilled (total_rows != total)
            false,
            false,
            true,
            8,
        },
        {
            {
                layout{ov::PartialShape{1, 1, 7, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, 8, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 7, 4}, data_types::f32, format::bfyx, padding{{}, {0, 0, 1}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            7,  // growing L->L+1 with total_rows == L < total
            false,
            false,
            true,
            8,
        },
        {
            {
                layout{ov::PartialShape{1, 1, 6, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 3, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, 9, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 5, 4}, data_types::f32, format::bfyx, padding{{}, {0, 0, 4}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            5,  // chunk growing L->L+S with total_rows != total
            false,
            false,
            true,
            9,
        },
        {
            {
                layout{ov::PartialShape{1, 1, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, -1, 4}, data_types::f32, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            5,  // compile-time dynamic past L with constant seq_len must return dynamic layouts without asserting
            false,
            false,
            false,
            -1,
        },
        {
            {
                layout{ov::PartialShape{1, 1, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, 1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 1, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 1, -1, 4}, data_types::f32, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            5,  // compile-time dynamic past L with constant seq_len + min_present_len must not assert
            false,
            false,
            true,
            8,
        },
    }));

TEST(stateless_kv_test, min_present_len_runtime_state_validation) {
    auto& engine = get_test_engine();
    const auto run_state = [&](int64_t past_len, int64_t new_len, int64_t total_rows, int64_t min_present_len) {
        cldnn::program prog(engine);
        const std::vector<layout> input_layouts = {
            layout{ov::PartialShape{1, 1, past_len, 4}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{1, 1, new_len, 4}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
        };
        std::vector<std::shared_ptr<input_layout>> input_prims;
        std::vector<input_info> input_prim_ids;
        for (size_t i = 0; i < input_layouts.size(); ++i) {
            const auto prim_id = "data" + std::to_string(i);
            input_prims.push_back(std::make_shared<input_layout>(prim_id, input_layouts[i]));
            input_prim_ids.emplace_back(prim_id);
        }
        auto kv_prim = std::make_shared<stateless_kv>("output", input_prim_ids, 2, true, -1, false, false, true);
        kv_prim->num_outputs = 2;
        kv_prim->output_data_types = {data_types::f32, data_types::f32};
        auto& kv_node = prog.get_or_create(kv_prim);
        for (const auto& input_prim : input_prims) {
            auto& input_node = prog.get_or_create(input_prim);
            program_wrapper::add_connection(prog, input_node, kv_node);
        }
        auto params = kv_node.get_kernel_impl_params();
        auto seq_len_mem = engine.allocate_memory(input_layouts[2]);
        set_values<int64_t>(seq_len_mem, {total_rows});
        auto min_present_mem = engine.allocate_memory(input_layouts[3]);
        set_values<int32_t>(min_present_mem, {static_cast<int32_t>(min_present_len)});
        params->memory_deps.emplace(2, seq_len_mem);
        params->memory_deps.emplace(3, min_present_mem);
        return stateless_kv_inst::compute_runtime_state(*params, *kv_prim);
    };

    // Valid: underfilled growth, preallocated shrink, and empty-past start.
    EXPECT_TRUE(run_state(7, 1, 5, 8).has_value());
    EXPECT_TRUE(run_state(16, 1, 3, 3).has_value());
    EXPECT_TRUE(run_state(0, 1, 1, 1).has_value());

    // Invalid: min_present_len < S, growth jumping past L + S, live rows > max(L, total), past_rows > L.
    EXPECT_THROW(run_state(16, 1, 1, 0), ov::Exception);
    EXPECT_THROW(run_state(7, 1, 5, 10), ov::Exception);
    EXPECT_THROW(run_state(16, 1, 17, 10), ov::Exception);
    EXPECT_THROW(run_state(7, 1, 9, 8), ov::Exception);
}

TEST(stateless_kv_test, serialization_preserves_legacy_layout_and_validates_aux_mode) {
    auto& engine = get_test_engine();
    const std::vector<input_info> inputs4 = {input_info("p"), input_info("k"), input_info("s"), input_info("a")};

    const auto roundtrip = [&](const stateless_kv& orig) {
        std::stringstream stream;
        {
            BinaryOutputBuffer ob(stream);
            orig.save(ob);
        }
        const auto bytes = stream.str();
        stateless_kv loaded;
        {
            BinaryInputBuffer ib(stream, engine);
            loaded.load(ib);
        }
        return std::pair<stateless_kv, std::string>{loaded, bytes};
    };

    const stateless_kv cur_len_prim("kv", inputs4, 2, true, -1, false, false, false);
    const stateless_kv pos_idx_prim("kv", inputs4, 2, true, -1, true, false, false);
    const stateless_kv min_len_prim("kv", inputs4, 2, true, -1, false, false, true);

    const auto [loaded_cur, bytes_cur] = roundtrip(cur_len_prim);
    const auto [loaded_pos, bytes_pos] = roundtrip(pos_idx_prim);
    const auto [loaded_min, bytes_min] = roundtrip(min_len_prim);

    EXPECT_EQ(loaded_cur, cur_len_prim);
    EXPECT_EQ(loaded_pos, pos_idx_prim);
    EXPECT_EQ(loaded_min, min_len_prim);
    EXPECT_TRUE(loaded_cur.has_cur_len());
    EXPECT_FALSE(loaded_pos.has_cur_len());
    EXPECT_FALSE(loaded_min.has_cur_len());
    EXPECT_TRUE(loaded_min.has_min_present_len);

    // Identical serialized payload size across all three modes (single aux_mode byte replaces legacy bool).
    ASSERT_EQ(bytes_cur.size(), bytes_pos.size());
    ASSERT_EQ(bytes_cur.size(), bytes_min.size());
    EXPECT_EQ(static_cast<uint8_t>(bytes_cur[bytes_cur.size() - 2]), stateless_kv::kAuxModeNoneOrCurLen);
    EXPECT_EQ(static_cast<uint8_t>(bytes_pos[bytes_pos.size() - 2]), stateless_kv::kAuxModePosIdx);
    EXPECT_EQ(static_cast<uint8_t>(bytes_min[bytes_min.size() - 2]), stateless_kv::kAuxModeMinPresentLen);

    EXPECT_NE(cur_len_prim.hash(), min_len_prim.hash());

    // Unknown aux_mode must fail fast on load.
    std::string bad_bytes = bytes_min;
    bad_bytes[bad_bytes.size() - 2] = static_cast<char>(3);
    std::stringstream bad_stream(bad_bytes);
    BinaryInputBuffer bad_ib(bad_stream, engine);
    stateless_kv bad_loaded;
    EXPECT_THROW(bad_loaded.load(bad_ib), ov::Exception);
}

}  // shape_infer_tests
