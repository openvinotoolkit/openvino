// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/strided_slice.hpp>
#include <intel_gpu/primitives/data.hpp>

#include "strided_slice_inst.h"

#include "program_wrapper.h"

#include <cmath>
#include <algorithm>

using namespace cldnn;
using namespace ::tests;

namespace shape_infer_tests {

struct strided_slice_test_params {
    layout in_layout;
    layout begin_layout;
    std::vector<int64_t> begin_data;
    layout end_layout;
    std::vector<int64_t> end_data;
    layout strides_layout;
    std::vector<int64_t> strides_data;
    std::vector<int64_t> begin_mask;
    std::vector<int64_t> end_mask;
    std::vector<int64_t> new_axis_mask;
    std::vector<int64_t> shrink_axis_mask;
    std::vector<int64_t> ellipsis_mask;
    layout expected_layout;
};

class strided_slice_test : public testing::TestWithParam<strided_slice_test_params> { };

TEST_P(strided_slice_test, shape_infer) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_prim = std::make_shared<input_layout>("input", p.in_layout);
    auto strided_slice_prim = std::make_shared<strided_slice>("output",
                                                              input_info("input"),
                                                              p.begin_data,
                                                              p.end_data,
                                                              p.strides_data,
                                                              p.begin_mask,
                                                              p.end_mask,
                                                              p.new_axis_mask,
                                                              p.shrink_axis_mask,
                                                              p.ellipsis_mask,
                                                              ov::Shape{});

    cldnn::program prog(engine);

    auto begin_mem = engine.allocate_memory(p.begin_layout);
    auto end_mem = engine.allocate_memory(p.end_layout);
    auto strides_mem = engine.allocate_memory(p.strides_layout);
    set_values(begin_mem, p.begin_data);
    set_values(end_mem, p.end_data);
    set_values(strides_mem, p.strides_data);

    auto& input_node = prog.get_or_create(input_prim);
    auto& strided_slice_node = prog.get_or_create(strided_slice_prim);
    program_wrapper::add_connection(prog, input_node, strided_slice_node);
    auto params = strided_slice_node.get_kernel_impl_params();
    auto res = strided_slice_inst::calc_output_layouts<ov::PartialShape>(strided_slice_node, *params);

    ASSERT_EQ(res.size(), 1);
    ASSERT_EQ(res[0], p.expected_layout);
}

INSTANTIATE_TEST_SUITE_P(smoke, strided_slice_test,
    testing::ValuesIn(std::vector<strided_slice_test_params>{
        {
            layout{ov::PartialShape{1, 128, 1024}, data_types::i64, format::bfyx},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {0, 0, 0},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {0, 1, 0},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {1, 1, 1},
            {1, 0, 1}, {1, 0, 1}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
            layout{ov::PartialShape{1, 1, 1024}, data_types::i64, format::bfyx}
        },
    }));

class strided_slice_test_four_inputs : public testing::TestWithParam<strided_slice_test_params> { };

TEST_P(strided_slice_test_four_inputs, shape_infer) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_prim = std::make_shared<input_layout>("input", p.in_layout);
    auto begin_prim = std::make_shared<input_layout>("begin", p.begin_layout);
    auto end_prim = std::make_shared<input_layout>("end", p.end_layout);
    auto strides_prim = std::make_shared<input_layout>("strides", p.strides_layout);
    auto strided_slice_prim = std::make_shared<strided_slice>("output",
                                                              input_info("input"),
                                                              input_info("begin"),
                                                              input_info("end"),
                                                              input_info("strides"),
                                                              p.begin_mask,
                                                              p.end_mask,
                                                              p.new_axis_mask,
                                                              p.shrink_axis_mask,
                                                              p.ellipsis_mask,
                                                              ov::Shape{});

    cldnn::program prog(engine);

    auto begin_mem = engine.allocate_memory(p.begin_layout);
    auto end_mem = engine.allocate_memory(p.end_layout);
    auto strides_mem = engine.allocate_memory(p.strides_layout);
    set_values(begin_mem, p.begin_data);
    set_values(end_mem, p.end_data);
    set_values(strides_mem, p.strides_data);

    auto& input_node = prog.get_or_create(input_prim);
    auto& begin_node = prog.get_or_create(begin_prim);
    auto& end_node = prog.get_or_create(end_prim);
    auto& strides_node = prog.get_or_create(strides_prim);
    auto& strided_slice_node = prog.get_or_create(strided_slice_prim);
    program_wrapper::add_connection(prog, input_node, strided_slice_node);
    program_wrapper::add_connection(prog, begin_node, strided_slice_node);
    program_wrapper::add_connection(prog, end_node, strided_slice_node);
    program_wrapper::add_connection(prog, strides_node, strided_slice_node);
    auto params = strided_slice_node.get_kernel_impl_params();
    params->memory_deps = {{1, begin_mem}, {2, end_mem}, {3, strides_mem}};
    auto res = strided_slice_inst::calc_output_layouts<ov::PartialShape>(strided_slice_node, *params);

    ASSERT_EQ(res.size(), 1);
    ASSERT_EQ(res[0], p.expected_layout);
}

INSTANTIATE_TEST_SUITE_P(smoke, strided_slice_test_four_inputs,
    testing::ValuesIn(std::vector<strided_slice_test_params>{
        {
            layout{ov::PartialShape{1, 128, 1024}, data_types::i64, format::bfyx},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {0, 0, 0},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {0, 1, 0},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {1, 1, 1},
            {1, 0, 1}, {1, 0, 1}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
            layout{ov::PartialShape{1, 1, 1024}, data_types::i64, format::bfyx}
        },
        {
            layout{ov::PartialShape{200, 128}, data_types::i64, format::bfyx},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {0},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {15},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {1},
            {0}, {0}, {}, {}, {},
            layout{ov::PartialShape{15, 128}, data_types::i64, format::bfyx}
        },
    }));

// Runtime `end` (not in desc->end and not in memory_deps at compile time) must preserve
// static dimensions on all non-sliced axes (e.g., n_heads, head_size after KV-cache Slice).
TEST(strided_slice_runtime_end_si_test, preserves_static_dims_on_non_sliced_axes) {
    auto& engine = get_test_engine();

    auto run_case = [&](const ov::PartialShape& in_pshape,
                        const std::vector<int64_t>& begin_data,
                        const std::vector<int64_t>& strides_data,
                        const std::vector<int64_t>& begin_mask,
                        const std::vector<int64_t>& end_mask,
                        const ov::PartialShape& expected_pshape) {
        const auto in_layout = layout{in_pshape, data_types::f16, format::bfyx};
        const auto idx_layout = layout{ov::PartialShape{static_cast<ov::Dimension::value_type>(begin_data.size())},
                                       data_types::i64,
                                       format::bfyx};

        auto input_prim = std::make_shared<input_layout>("input", in_layout);
        auto begin_prim = std::make_shared<input_layout>("begin", idx_layout);
        auto end_prim = std::make_shared<input_layout>("end", idx_layout);
        auto strides_prim = std::make_shared<input_layout>("strides", idx_layout);
        auto ss_prim = std::make_shared<strided_slice>("output",
                                                       std::vector<input_info>{input_info("input"),
                                                                               input_info("begin"),
                                                                               input_info("end"),
                                                                               input_info("strides")},
                                                       begin_data,
                                                       std::vector<int64_t>{},  // runtime end
                                                       strides_data,
                                                       begin_mask,
                                                       end_mask,
                                                       std::vector<int64_t>{},
                                                       std::vector<int64_t>{},
                                                       std::vector<int64_t>{},
                                                       ov::Shape{});

        cldnn::program prog(engine);
        auto& input_node = prog.get_or_create(input_prim);
        auto& begin_node = prog.get_or_create(begin_prim);
        auto& end_node = prog.get_or_create(end_prim);
        auto& strides_node = prog.get_or_create(strides_prim);
        auto& ss_node = prog.get_or_create(ss_prim);
        program_wrapper::add_connection(prog, input_node, ss_node);
        program_wrapper::add_connection(prog, begin_node, ss_node);
        program_wrapper::add_connection(prog, end_node, ss_node);
        program_wrapper::add_connection(prog, strides_node, ss_node);

        auto params = ss_node.get_kernel_impl_params();
        auto res = strided_slice_inst::calc_output_layouts<ov::PartialShape>(ss_node, *params);
        ASSERT_EQ(res.size(), 1u);
        EXPECT_EQ(res[0].get_partial_shape(), expected_pshape);
    };

    // Static [n_seq, ctx_per_seq, n_heads, head_size], slice axis 1 with runtime end
    run_case({2, 512, 8, 64}, {0, 0}, {1, 1}, {1, 0}, {1, 0}, {2, ov::Dimension(0, 512), 8, 64});
    // Static [1, 1, ctx, n_heads * head_size], slice axis 2 with runtime end
    run_case({1, 1, 512, 512}, {0, 0, 0}, {1, 1, 1}, {1, 1, 0}, {1, 1, 0}, {1, 1, ov::Dimension(0, 512), 512});
    // Dynamic batch [?, ctx_per_seq, n_heads, head_size], slice axis 1 with runtime end
    run_case({-1, 512, 8, 64}, {0, 0}, {1, 1}, {1, 0}, {1, 0}, {-1, ov::Dimension(0, 512), 8, 64});
    // Dynamic [?, ?, n_heads, head_size], slice axis 1 with runtime end
    run_case({-1, -1, 8, 64}, {0, 0}, {1, 1}, {1, 0}, {1, 0}, {-1, -1, 8, 64});
}

}  // shape_infer_tests
