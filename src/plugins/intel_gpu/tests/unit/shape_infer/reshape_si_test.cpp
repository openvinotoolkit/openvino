// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/partial_shape.hpp"
#include "test_utils.h"

#include <intel_gpu/primitives/arg_max_min.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/data.hpp>

#include "reshape_inst.h"

#include "program_wrapper.h"

#include <cmath>
#include <algorithm>
#include <optional>

using namespace cldnn;
using namespace ::tests;

namespace shape_infer_tests {

struct reshape_test_params {
    layout in_layout;
    layout pattern_layout;
    std::vector<int64_t> pattern_data;
    ov::PartialShape output_partial_shape;
    bool special_zero;
    layout expected_layout;
};

inline padding get_pad(format fmt, std::vector<int64_t> axes, bool is_dynamic) {
    std::vector<ov::Dimension::value_type> lower(fmt.dimension(), 0);
    std::vector<ov::Dimension::value_type> upper(fmt.dimension(), 0);
    padding::DynamicDimsMask mask; // empty mask resetted

    auto start_pad_val = 13;
    for (auto& axis : axes) {
        lower[axis] = start_pad_val;
        upper[axis] = start_pad_val / 2;
        if (is_dynamic) {
            mask[axis] = 1;
        }
        start_pad_val += 5;
    }

    return padding(lower, upper, mask);
}

class reshape_test_two_inputs : public testing::TestWithParam<reshape_test_params> {};
TEST_P(reshape_test_two_inputs, shape_infer) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_prim = std::make_shared<input_layout>("input", p.in_layout);
    auto pattern_prim = std::make_shared<input_layout>("pattern", p.pattern_layout);
    auto reshape_prim = std::make_shared<reshape>("output", input_info("input"), input_info("pattern"), p.special_zero, p.output_partial_shape);

    cldnn::program prog(engine);

    auto pattern_mem = engine.allocate_memory(p.pattern_layout);
    set_values(pattern_mem, p.pattern_data);

    auto& input_node = prog.get_or_create(input_prim);
    auto& pattern_node = prog.get_or_create(pattern_prim);
    auto& reshape_node = prog.get_or_create(reshape_prim);
    program_wrapper::add_connection(prog, input_node, reshape_node);
    program_wrapper::add_connection(prog, pattern_node, reshape_node);
    auto params = reshape_node.get_kernel_impl_params();

    auto res_wo_data = reshape_inst::calc_output_layouts<ov::PartialShape>(reshape_node, *params);

    params->memory_deps = {{1, pattern_mem}};
    auto res_w_data = reshape_inst::calc_output_layouts<ov::PartialShape>(reshape_node, *params);

    layout expected_layout_wo_data{p.output_partial_shape, p.expected_layout.data_type, p.expected_layout.format};
    ASSERT_EQ(res_wo_data.size(), 1);
    ASSERT_EQ(res_wo_data[0], expected_layout_wo_data);

    ASSERT_EQ(res_w_data.size(), 1);
    ASSERT_EQ(res_w_data[0], p.expected_layout);
}

INSTANTIATE_TEST_SUITE_P(smoke, reshape_test_two_inputs,
    testing::ValuesIn(std::vector<reshape_test_params>{
        {
            layout{ov::PartialShape{1, 128, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {2, 64, 1, 1024}, ov::PartialShape::dynamic(4), false,
            layout{ov::PartialShape{2, 64, 1, 1024}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 128, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {2, 64, -1}, ov::PartialShape::dynamic(3), false,
            layout{ov::PartialShape{2, 64, 1024}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 384, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {0, 0, 16, 64}, ov::PartialShape::dynamic(4), true,
            layout{ov::PartialShape{1, 384, 16, 64}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 128, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{}, data_types::i64, format::bfyx}, {131072}, ov::PartialShape::dynamic(1), true,
            layout{ov::PartialShape{131072}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape::dynamic(2), data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {0, 1, 2, 3}, ov::PartialShape::dynamic(4), true,
            layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}
        },
    }));

class reshape_test_single_input : public testing::TestWithParam<reshape_test_params> {};
TEST_P(reshape_test_single_input, shape_infer) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_prim = std::make_shared<input_layout>("input", p.in_layout);
    auto reshape_prim = std::make_shared<reshape>("output", input_info("input"), p.special_zero, p.pattern_data, p.output_partial_shape);

    cldnn::program prog(engine);

    auto& input_node = prog.get_or_create(input_prim);
    auto& reshape_node = prog.get_or_create(reshape_prim);
    program_wrapper::add_connection(prog, input_node, reshape_node);
    auto res = reshape_inst::calc_output_layouts<ov::PartialShape>(reshape_node, *reshape_node.get_kernel_impl_params());

    ASSERT_EQ(res.size(), 1);
    ASSERT_EQ(res[0], p.expected_layout);
}

INSTANTIATE_TEST_SUITE_P(smoke, reshape_test_single_input,
    testing::ValuesIn(std::vector<reshape_test_params>{
        {
            layout{ov::PartialShape{1, 128, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {2, 64, 1, 1024}, ov::PartialShape::dynamic(), false,
            layout{ov::PartialShape{2, 64, 1, 1024}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 128, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{3}, data_types::i64, format::bfyx}, {2, 64, -1}, ov::PartialShape::dynamic(), false,
            layout{ov::PartialShape{2, 64, 1024}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 384, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {0, 0, 16, 64}, ov::PartialShape::dynamic(), true,
            layout{ov::PartialShape{1, 384, 16, 64}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 384, 1024}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {}, ov::PartialShape::dynamic(2), true,
            layout{ov::PartialShape::dynamic(2), data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape::dynamic(2), data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {0, 1, 2, 3}, ov::PartialShape{0, 1, 2, 3}, true,
            layout{ov::PartialShape{0, 1, 2, 3}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape::dynamic(2), data_types::f32, format::bfyx},
            layout{ov::PartialShape{4}, data_types::i64, format::bfyx}, {}, ov::PartialShape::dynamic(4), true,
            layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}
        },
    }));

struct squeeze_unsqueeze_test_params {
    layout in_layout;
    layout indices_layout;
    std::vector<int64_t> indices_data;
    ov::PartialShape output_partial_shape;
    layout expected_layout;
};

class squeeze_test : public testing::TestWithParam<squeeze_unsqueeze_test_params> {};
TEST_P(squeeze_test, shape_infer) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_prim = std::make_shared<input_layout>("input", p.in_layout);
    auto indices_prim = std::make_shared<input_layout>("pattern", p.indices_layout);
    auto squeeze_prim = std::make_shared<reshape>("output", input_info("input"), input_info("pattern"),
                                                  false, p.output_partial_shape,
                                                  reshape::reshape_mode::squeeze);
    cldnn::program prog(engine);

    auto indices_mem = engine.allocate_memory(p.indices_layout);
    set_values(indices_mem, p.indices_data);

    auto& input_node = prog.get_or_create(input_prim);
    auto& indices_node = prog.get_or_create(indices_prim);
    auto& squeeze_node = prog.get_or_create(squeeze_prim);
    program_wrapper::add_connection(prog, input_node, squeeze_node);
    program_wrapper::add_connection(prog, indices_node, squeeze_node);
    auto params = squeeze_node.get_kernel_impl_params();

    auto res_wo_data = reshape_inst::calc_output_layouts<ov::PartialShape>(squeeze_node, *params);

    params->memory_deps = {{1, indices_mem}};
    auto res_w_data = reshape_inst::calc_output_layouts<ov::PartialShape>(squeeze_node, *params);

    layout expected_layout_wo_data{p.output_partial_shape, p.expected_layout.data_type, p.expected_layout.format};
    ASSERT_EQ(res_wo_data.size(), 1);
    ASSERT_EQ(res_wo_data[0], expected_layout_wo_data);

    ASSERT_EQ(res_w_data.size(), 1);
    ASSERT_EQ(res_w_data[0], p.expected_layout);
}

INSTANTIATE_TEST_SUITE_P(smoke, squeeze_test,
    testing::ValuesIn(std::vector<squeeze_unsqueeze_test_params>{
        {
            layout{ov::PartialShape{1, 3, 1, 2}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{2}, data_types::i64, format::bfyx}, {0, 2}, ov::PartialShape::dynamic(2),
            layout{ov::PartialShape{3, 2}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {0}, ov::PartialShape::dynamic(0),
            layout{ov::PartialShape{}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 1, 10, 20, 30}, data_types::f32, format::bfzyx, get_pad(format::bfzyx, {3, 4}, true)},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {1}, ov::PartialShape::dynamic(4),
            layout{ov::PartialShape{1, 10, 20, 30}, data_types::f32, format::bfyx, get_pad(format::bfyx, {2, 3}, true)},
        },
        {
            layout{ov::PartialShape{1, 1, 10, 1, 30}, data_types::f32, format::bfzyx, get_pad(format::bfzyx, {3, 4}, true)},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {3}, ov::PartialShape::dynamic(4),
            layout{ov::PartialShape{1, 1, 10, 30}, data_types::f32, format::bfyx}, // pad is removed
        }
    }));

class unsqueeze_test : public testing::TestWithParam<squeeze_unsqueeze_test_params> { };
TEST_P(unsqueeze_test, shape_infer) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    auto input_prim = std::make_shared<input_layout>("input", p.in_layout);
    auto indices_prim = std::make_shared<input_layout>("pattern", p.indices_layout);
    auto unsqueeze_prim = std::make_shared<reshape>("output", input_info("input"), input_info("pattern"),
                                                    false, p.output_partial_shape,
                                                    reshape::reshape_mode::unsqueeze);
    cldnn::program prog(engine);

    auto indices_mem = engine.allocate_memory(p.indices_layout);
    set_values(indices_mem, p.indices_data);

    auto& input_node = prog.get_or_create(input_prim);
    auto& indices_node = prog.get_or_create(indices_prim);
    auto& unsqueeze_node = prog.get_or_create(unsqueeze_prim);
    program_wrapper::add_connection(prog, input_node, unsqueeze_node);
    program_wrapper::add_connection(prog, indices_node, unsqueeze_node);
    auto params = unsqueeze_node.get_kernel_impl_params();

    auto res_wo_data = reshape_inst::calc_output_layouts<ov::PartialShape>(unsqueeze_node, *params);

    params->memory_deps = {{1, indices_mem}};
    auto res_w_data = reshape_inst::calc_output_layouts<ov::PartialShape>(unsqueeze_node, *params);

    layout expected_layout_wo_data{p.output_partial_shape, p.expected_layout.data_type, p.expected_layout.format};
    ASSERT_EQ(res_wo_data.size(), 1);
    ASSERT_EQ(res_wo_data[0], expected_layout_wo_data);

    ASSERT_EQ(res_w_data.size(), 1);
    ASSERT_EQ(res_w_data[0], p.expected_layout);
}

INSTANTIATE_TEST_SUITE_P(smoke, unsqueeze_test,
    testing::ValuesIn(std::vector<squeeze_unsqueeze_test_params>{
        {
            layout{ov::PartialShape{2, 3}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{2}, data_types::i64, format::bfyx}, {0, 3}, ov::PartialShape::dynamic(4),
            layout{ov::PartialShape{1, 2, 3, 1}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{}, data_types::f32, format::bfyx},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {0}, ov::PartialShape::dynamic(1),
            layout{ov::PartialShape{1}, data_types::f32, format::bfyx}
        },
        {
            layout{ov::PartialShape{1, 128}, data_types::f32, format::bfyx, get_pad(format::bfyx, {0, 1}, true)},
            layout{ov::PartialShape{2}, data_types::i64, format::bfyx}, {1, 3}, ov::PartialShape::dynamic(4),
            layout{ov::PartialShape{1, 1, 128, 1}, data_types::f32, format::bfyx, get_pad(format::bfyx, {0, 2}, true)}
        },
        {
            layout{ov::PartialShape{1, 1, 128}, data_types::f32, format::bfyx, get_pad(format::bfyx, {2}, true)},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {1}, ov::PartialShape::dynamic(4),
            layout{ov::PartialShape{1, 1, 1, 128}, data_types::f32, format::bfyx, get_pad(format::bfyx, {3}, true)}
        },
        {
            layout{ov::PartialShape{1, 10, 20, 30}, data_types::f32, format::bfyx, get_pad(format::bfyx, {2}, true)},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {1}, ov::PartialShape::dynamic(5),
            layout{ov::PartialShape{1, 1, 10, 20, 30}, data_types::f32, format::bfzyx, get_pad(format::bfzyx, {3}, true)}
        },
        {
            layout{ov::PartialShape{1, 10, 20, 30}, data_types::f32, format::bfyx, get_pad(format::bfyx, {2, 3}, true)},
            layout{ov::PartialShape{1}, data_types::i64, format::bfyx}, {1}, ov::PartialShape::dynamic(5),
            layout{ov::PartialShape{1, 1, 10, 20, 30}, data_types::f32, format::bfzyx, get_pad(format::bfzyx, {3, 4}, true)}
        },
        {
            layout{ov::PartialShape{1, 10, 20, 30}, data_types::f32, format::bfyx, get_pad(format::bfyx, {2, 3}, true)},
            layout{ov::PartialShape{2}, data_types::i64, format::bfyx}, {1, 4}, ov::PartialShape::dynamic(6),
            layout{ov::PartialShape{1, 1, 10, 20, 1, 30}, data_types::f32, format::bfwzyx, get_pad(format::bfwzyx, {3, 5}, true)}
        }
    }));

// Unsqueeze fed by port 1 of a two-output producer (arg_max_min as TopK). The ports have different shapes, types and padding,
// so any use of port 0 instead of the consumed port gives a wrong result.
static void check_unsqueeze_after_multi_output(const layout& port0_layout,
                                               const layout& port1_layout,
                                               const layout& expected_layout,
                                               bool expected_in_place,
                                               const std::optional<padding>& adjusted_padding = std::nullopt) {
    auto& engine = get_test_engine();

    auto producer_prim = std::make_shared<arg_max_min>("producer",
                                                       std::vector<input_info>{input_info("input")},
                                                       ov::op::TopKMode::MAX,
                                                       1,
                                                       0,
                                                       ov::op::TopKSortType::SORT_VALUES,
                                                       false,
                                                       false,
                                                       data_types::f32,
                                                       2);
    producer_prim->output_paddings = {padding(), padding()};
    producer_prim->output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::i32}};
    // A static pattern is required for runtime padding propagation in unsqueeze mode
    auto unsqueeze_prim = std::make_shared<reshape>("output",
                                                    input_info("producer", 1),
                                                    false,
                                                    std::vector<int64_t>{1},
                                                    ov::PartialShape::dynamic(5),
                                                    reshape::reshape_mode::unsqueeze);
    cldnn::program prog(engine);

    auto& producer_node = prog.get_or_create(producer_prim);
    auto& unsqueeze_node = prog.get_or_create(unsqueeze_prim);

    auto port0 = port0_layout;
    auto port1 = port1_layout;
    producer_node.set_output_layout(port0, false, 0);
    producer_node.set_output_layout(port1, false, 1);

    // The port of the dependency is taken from the reshape primitive inputs
    program_wrapper::add_connection(prog, producer_node, unsqueeze_node);
    ASSERT_EQ(unsqueeze_node.get_dependency_with_port(0).second, 1);

    auto params = unsqueeze_node.get_kernel_impl_params();
    ASSERT_EQ(params->get_input_layout(0), port1_layout);
    auto res = reshape_inst::calc_output_layouts<ov::PartialShape>(unsqueeze_node, *params);

    ASSERT_EQ(res.size(), 1);
    ASSERT_EQ(res[0], expected_layout);

    auto& typed_node = unsqueeze_node.as<reshape>();
    ASSERT_EQ(typed_node.get_input_port_layout(), port1_layout);

    unsqueeze_node.set_output_layout(res[0], false);

    ASSERT_EQ(typed_node.has_padding(), static_cast<bool>(port1_layout.data_padding));
    ASSERT_EQ(typed_node.is_in_place(), expected_in_place);

    // Same sequence as prepare_buffer_fusing
    ASSERT_EQ(typed_node.has_outer_padding_offset(), adjusted_padding.has_value());
    if (typed_node.has_outer_padding_offset()) {
        typed_node.adjust_output_padding();
    }
    ASSERT_EQ(unsqueeze_node.get_output_layout(false).data_padding, adjusted_padding.value_or(expected_layout.data_padding));
}

TEST(reshape_multi_output_input_test, unsqueeze_without_padding) {
    // Port 0 is padded, port 1 is not: the padding of the other port must not leak into the result
    check_unsqueeze_after_multi_output(layout{ov::PartialShape{1, 1, 8, 64}, data_types::f32, format::bfyx, get_pad(format::bfyx, {2}, true)},
                                       layout{ov::PartialShape{1, 10, 20, 30}, data_types::i32, format::bfyx},
                                       layout{ov::PartialShape{1, 1, 10, 20, 30}, data_types::i32, format::bfzyx},
                                       true);
}

TEST(reshape_multi_output_input_test, unsqueeze_with_dynamic_padding) {
    // Port 0 is not padded, port 1 has dynamic padding: it must be propagated to the unsqueeze output
    check_unsqueeze_after_multi_output(layout{ov::PartialShape{1, 1, 8, 64}, data_types::f32, format::bfyx},
                                       layout{ov::PartialShape{1, 10, 20, 30}, data_types::i32, format::bfyx, get_pad(format::bfyx, {2}, true)},
                                       layout{ov::PartialShape{1, 1, 10, 20, 30}, data_types::i32, format::bfzyx, get_pad(format::bfzyx, {3}, true)},
                                       true);
}

TEST(reshape_multi_output_input_test, unsqueeze_with_static_padding) {
    // Port 0 is not padded, port 1 has static padding: it is not propagated, so the unsqueeze can't be in place
    check_unsqueeze_after_multi_output(layout{ov::PartialShape{1, 1, 8, 64}, data_types::f32, format::bfyx},
                                       layout{ov::PartialShape{1, 10, 20, 30}, data_types::i32, format::bfyx, get_pad(format::bfyx, {2}, false)},
                                       layout{ov::PartialShape{1, 1, 10, 20, 30}, data_types::i32, format::bfzyx},
                                       false);
}

TEST(reshape_multi_output_input_test, unsqueeze_with_outer_padding) {
    // Port 1 is padded along batch only: the output batch padding is recalculated from the port 1 pitches
    check_unsqueeze_after_multi_output(layout{ov::PartialShape{1, 1, 8, 64}, data_types::f32, format::bfyx},
                                       layout{ov::PartialShape{1, 10, 20, 30}, data_types::i32, format::bfyx, get_pad(format::bfyx, {0}, false)},
                                       layout{ov::PartialShape{1, 1, 10, 20, 30}, data_types::i32, format::bfzyx},
                                       false,
                                       padding({13, 0, 0, 0}, {0, 0, 0, 0}));
}

}  // shape_infer_tests
