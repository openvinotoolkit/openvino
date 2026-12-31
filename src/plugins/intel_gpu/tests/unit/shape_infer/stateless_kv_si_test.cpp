// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/stateless_kv.hpp>

#include "openvino/core/validation_util.hpp"
#include "program_wrapper.h"
#include "stateless_kv_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace shape_infer_tests {

using GrowthBehavior = stateless_kv::GrowthBehavior;

struct stateless_kv_test_params {
    std::vector<layout> input_layouts;
    int64_t concat_axis;
    bool is_seq_len_present_len;
    std::vector<layout> expected_layouts;
    int64_t window_size = -1;
    int64_t seq_len = -1;
    bool has_pos_idx = false;
    bool is_swc = true;
    int32_t query_seq_len = -1;
    int32_t total_seq_len = -1;
    bool total_seq_len_is_constant = false;
    GrowthBehavior growth_behavior = GrowthBehavior::EXACT;
};

class stateless_kv_test : public testing::TestWithParam<stateless_kv_test_params> {};

TEST_P(stateless_kv_test, shape_infer) {
    const auto& p = GetParam();

    auto& engine = get_test_engine();

    cldnn::program prog(engine);
    std::vector<std::shared_ptr<primitive>> input_prims;
    std::vector<input_info> input_prim_ids;
    for (size_t i = 0; i < p.input_layouts.size(); ++i) {
        const auto prim_id = "data" + std::to_string(i);
        if (i == 3 && p.total_seq_len_is_constant) {
            auto total_seq_len_mem = engine.allocate_memory(p.input_layouts[i]);
            set_values<int32_t>(total_seq_len_mem, {p.total_seq_len});
            input_prims.push_back(std::make_shared<data>(prim_id, total_seq_len_mem));
        } else {
            input_prims.push_back(std::make_shared<input_layout>(prim_id, p.input_layouts[i]));
        }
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
                                                            false,
                                                            p.growth_behavior);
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
        set_values<int64_t>(seq_len_mem, {p.seq_len});
        params->memory_deps.emplace(2, seq_len_mem);
    }
    if (p.query_seq_len >= 0) {
        auto query_seq_len_mem = engine.allocate_memory(p.input_layouts[4]);
        set_values<int32_t>(query_seq_len_mem, {p.query_seq_len});
        params->memory_deps.emplace(4, query_seq_len_mem);
    }
    if (p.total_seq_len >= 0 && !p.total_seq_len_is_constant) {
        auto total_seq_len_mem = engine.allocate_memory(p.input_layouts[3]);
        set_values<int32_t>(total_seq_len_mem, {p.total_seq_len});
        params->memory_deps.emplace(3, total_seq_len_mem);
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
                layout{ov::PartialShape{1, 2, 16, 8}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            3,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 8}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{1, 2, 16, 2}, data_types::f32, format::bfyx, padding{{}, {0, 0, 0, 6}, padding::DynamicDimsMask{"1000"}}},
            },
            -1,
            2,  // Four physical rows written, only two valid; retain transposed V's eight-row pitch.
        },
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
            -1,
            -1,
            false,
            false,
            -1,
            -1,
            false,
            GrowthBehavior::FIXED,
        },
        {
            {
                layout{ov::PartialShape{-1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{-1, 2, 1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{-1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,
            false,
            false,
            -1,
            -1,
            false,
            GrowthBehavior::FIXED,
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
            -1,
            -1,
            false,
            false,
            -1,
            -1,
            false,
            GrowthBehavior::FIXED,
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
            true,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 7, 4}, data_types::f16, format::bfyx, padding{{0, 0, 1}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            8,
            false,
            false,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 12, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 12, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 6}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            2,
            false,
            false,
            2,
            9,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 12, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 12, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 9, 4}, data_types::f16, format::bfyx, padding{{0, 0, 3}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            8,
            false,
            false,
            2,
            9,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 12, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 4}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            8,
            false,
            false,
            2,
            16,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 9, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            4,
            7,
            false,
            true,
            2,
            10,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 8}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            8,
            false,
            false,
            -1,
            16,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 5, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 3, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 5, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 1}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            4,
            false,
            false,
            -1,
            4,
            false,
            GrowthBehavior::ONNX,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 5, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 3, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 7, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 1}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            7,
            false,
            false,
            -1,
            8,
            false,
            GrowthBehavior::ONNX,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 0, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            4,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,
            false,
            false,
            -1,
            16,
            true,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 4, 8}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 2}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            3,
            true,
            {
                layout{ov::PartialShape{1, 2, 4, 8}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 4, 5}, data_types::f16, format::bfyx, padding{{}, {0, 0, 0, 3}, padding::DynamicDimsMask{"1000"}}},
            },
            -1,
            5,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 10, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,
            false,
            false,
            -1,
            -1,
            false,
            GrowthBehavior::FIXED,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 10, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,
            false,
            false,
            -1,
            -1,
            false,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 10, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 26, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 26, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            26,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 8, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 6, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 14, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 12, 4}, data_types::f16, format::bfyx, padding{{}, {0, 0, 2}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            8,
            false,
            false,
            2,
            14,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },  // static input shapes with constant totalseqlen, sdpa output must stay dynamic to make statelesskv dynamic.
            -1,
            -1,
            false,
            false,
            -1,
            10,
            true,
            GrowthBehavior::FIXED,
        },
        {
            {
                layout{ov::PartialShape{1, 2, 16, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1}, data_types::i64, format::bfyx},
                layout{ov::PartialShape{}, data_types::i32, format::bfyx},
            },
            2,
            true,
            {
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, -1, 4}, data_types::f16, format::bfyx, padding{{}, {}, padding::DynamicDimsMask{"0100"}}},
            },
            -1,
            -1,
            false,
            false,
            -1,
            10,
            true,
            GrowthBehavior::ONNX,
        },
    }));

}  // namespace shape_infer_tests
