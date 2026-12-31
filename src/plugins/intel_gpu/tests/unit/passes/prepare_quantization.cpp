// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <initializer_list>
#include <memory>

#include "data_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "pass_manager.h"
#include "program_wrapper.h"
#include "quantize_inst.h"
#include "test_utils.h"
#include "to_string_utils.h"

using namespace cldnn;
using namespace ::tests;

TEST(prepare_quantization, program_replace_check_num_of_nodes) {
    auto& engine = get_test_engine();
    auto data0_layout = engine.allocate_memory({ ov::PartialShape{1}, data_types::f32, format::bfyx });
    auto data1_layout = engine.allocate_memory({ ov::PartialShape{1}, data_types::f32, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(0), data_types::f32, format::bfyx };

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("input_low", data0_layout));
    topology.add(data("input_high", data1_layout));
    topology.add(quantize("quantize", input_info("input"), input_info("input_low"), input_info("input_high"), input_info("input_low"), input_info("input_high"), 256, data_types::f32));

    ExecutionConfig config;
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(prog->get_node("quantize").get_dependencies().size() == 5);

    program_wrapper::apply_opt_pass<prepare_quantization>(*prog);

    ASSERT_TRUE(prog->get_node("quantize").get_dependencies().size() == 9);
}

TEST(prepare_quantization, merge_quantizes_only_with_matching_ranges) {
    auto& engine = get_test_engine();
    const layout channel{ov::PartialShape{1, 2, 1, 1}, data_types::f32, format::bfyx};
    const layout height{ov::PartialShape{1, 1, 2, 1}, data_types::f32, format::bfyx};
    topology topology;
    topology.add(input_layout("input", layout{ov::PartialShape{1, 2, 2, 4}, data_types::f32, format::bfyx}));

    auto add_range = [&](const primitive_id& id, const layout& range_layout, std::initializer_list<float> values) {
        auto mem = engine.allocate_memory(range_layout);
        set_values<float>(mem, values);
        topology.add(data(id, mem));
        return input_info(id);
    };
    auto add_quantize = [&](const primitive_id& id, const layout& in_range, const layout& out_range, float upper) {
        auto il = add_range(id + "_il", in_range, {0.f, 2.f});
        auto ih = add_range(id + "_ih", in_range, {1.f, upper});
        auto ol = add_range(id + "_ol", out_range, {0.f, 1.f});
        auto oh = add_range(id + "_oh", out_range, {255.f, 254.f});
        topology.add(quantize(id, input_info("input"), il, ih, ol, oh, 256, data_types::f32));
        return input_info(id);
    };

    auto reference = add_quantize("reference", channel, channel, 3.f);
    auto different_input = add_quantize("different_input", height, channel, 3.f);
    auto different_output = add_quantize("different_output", channel, height, 3.f);
    auto different_value = add_quantize("different_value", channel, channel, 3.5f);
    auto identical = add_quantize("identical", channel, channel, 3.f);
    topology.add(concatenation("concat", {reference, different_input, different_output, different_value, identical}, 1));

    ExecutionConfig config;
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);
    program_wrapper::apply_opt_pass<prepare_quantization>(*prog);

    const auto& concat = prog->get_node("concat");
    ASSERT_EQ(concat.get_dependencies().size(), 5u);
    EXPECT_NE(&concat.get_dependency(0), &concat.get_dependency(1));
    EXPECT_NE(&concat.get_dependency(0), &concat.get_dependency(2));
    EXPECT_NE(&concat.get_dependency(0), &concat.get_dependency(3));
    EXPECT_EQ(&concat.get_dependency(0), &concat.get_dependency(4));
}
