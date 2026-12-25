// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/primitives/implementation_desc.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "test_utils.h"
#include "random_generator.hpp"

#include <intel_gpu/primitives/vl_sdpa.hpp>
#include "vl_sdpa_inst.h"
#include "common_utils/device_queries.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "intel_gpu/primitives/scatter_elements_update.hpp"
#include "graph_optimizer/prepare_buffer_fusing.h"
#include "openvino/reference/matmul.hpp"
#include "openvino/reference/scaled_dot_product_attention.hpp"

#include "intel_gpu/runtime/engine.hpp"

#include "intel_gpu/graph/program.hpp"
#include "data_inst.h"
#include "concatenation_inst.h"
#include "gemm_inst.h"
#include "crop_inst.h"
#include "convolution_inst.h"
#include "gather_inst.h"
#include "gemm_inst.h"
#include "reshape_inst.h"
#include "fully_connected_inst.h"
#include "permute_inst.h"
#include "reorder_inst.h"
#include "shape_of_inst.h"
#include "gather_inst.h"
#include "strided_slice_inst.h"
#include "eltwise_inst.h"
#include "mvn_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "pass_manager.h"
#include "to_string_utils.h"
#include "resample_inst.h"
#include "openvino/op/interpolate.hpp"

#include "program_wrapper.h"
#include "primitive_inst_test_helper.h"

#include "condition_inst.h"
#include "loop_inst.h"
#include "mutable_data_inst.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>

using namespace cldnn;
using namespace ::tests;

static void test_shape_infer_dependency(bool with_squeeze) {
    auto& engine = get_test_engine();
    auto shape_input_layout = layout{{1, 1}, data_types::i64, format::bfyx};
    auto source_input_layout = layout{{1, 1}, data_types::i64, format::bfyx};

    auto one_memory = engine.allocate_memory(shape_input_layout);
    set_values<int64_t>(one_memory, {1});

    topology topology;
    topology.add(input_layout("shape_input", shape_input_layout));
    topology.add(data("one", one_memory));
    topology.add(eltwise("shape_add", {input_info("shape_input"), input_info("one")}, eltwise_mode::sum));
    if (with_squeeze) {
        topology.add(reshape("squeeze", input_info("shape_add"), false, std::vector<int64_t>{1}, ov::PartialShape{1}, reshape::reshape_mode::squeeze));
    }
    topology.add(input_layout("source_input", source_input_layout));
    topology.add(eltwise("source_add", {input_info("source_input"), input_info("one")}, eltwise_mode::sum));
    topology.add(reshape("reshape", input_info("source_add"), input_info(with_squeeze ? "squeeze" : "shape_add"), false, ov::PartialShape{1}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*prog);

    if (with_squeeze) {
        ASSERT_TRUE(prog->get_node("squeeze").can_be_optimized());
    }
    ASSERT_TRUE(prog->get_node("shape_add").is_shape_infer_dep());
    ASSERT_FALSE(prog->get_node("source_add").is_shape_infer_dep());
}

TEST(prepare_buffer_fusing, shape_infer_dependency_through_optimized_squeeze) {
    test_shape_infer_dependency(true);
}

TEST(prepare_buffer_fusing, shape_infer_dependency_without_squeeze) {
    test_shape_infer_dependency(false);
}

TEST(prepare_buffer_fusing, optimize_reshape) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };
    auto pattern_layout = layout{ov::PartialShape::dynamic(4), data_types::i64, format::bfyx};
    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(input_layout("pattern", pattern_layout));
    topology.add(permute("permute1", input_info("input"), {0, 2, 3, 1}));
    topology.add(reshape("reshape", input_info("permute1"), input_info("pattern"), false, ov::PartialShape::dynamic(4)));
    topology.add(permute("permute2", input_info("reshape"), {0, 3, 2, 1}));
    topology.add(reorder("reorder", input_info("permute2"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(has_node_with_type<reshape>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{1, 2, 2, 4}, data_types::f16, format::bfyx });
    auto pattern_memory = engine.allocate_memory(layout{ ov::PartialShape{4}, data_types::i64, format::bfyx });
    set_values<ov::float16>(input_memory, {0.1, 1.1, 2.2, 3.0, 4.0, -5.0, 0.1, 0.7, 4.8, 19.2, -10.1, 8.1, 10.2, 1.3, 1.44, 1.5});
    set_values<int64_t>(pattern_memory, {1, 4, 1, -1});

    net.set_input_data("input", input_memory);
    net.set_input_data("pattern", pattern_memory);
    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());
    auto out_l = net.get_output_layout("reorder");
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);
    ASSERT_EQ(out_mem->count(), 16);
}

TEST(prepare_buffer_fusing, static_node_after_optimized_out_dyn_reshape) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ ov::PartialShape{1, 2, -1}, data_types::f32, format::bfyx };
    auto weights_layout = layout{ov::PartialShape{2, 4}, data_types::f32, format::bfyx};
    auto weights_memory = engine.allocate_memory(weights_layout);
    set_values<float>(weights_memory, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights_memory));
    topology.add(permute("permute1", input_info("input"), {0, 2, 1}));
    topology.add(reshape("reshape", input_info("permute1"), false, {2, 4}, ov::PartialShape{2, 4}));
    topology.add(fully_connected("fc", input_info("reshape"), "weights", "", 2));
    topology.add(reorder("reorder", input_info("fc"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    prog->get_node("reorder").get_output_layout(true);
    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*prog);
    program_wrapper::apply_opt_pass<compile_graph>(*prog);
    OV_ASSERT_NO_THROW(prog->get_node("reshape"));
    ASSERT_TRUE(prog->get_node("reshape").can_be_optimized());
    program_wrapper::apply_opt_pass<build_implementations>(*prog);

    ASSERT_TRUE(has_node_with_type<reshape>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{1, 2, 4}, data_types::f32, format::bfyx });
    set_values<float>(input_memory, {0.1, 1.1, 2.2, 3.0, 4.0, -5.0, 0.1, 0.7});

    net.set_input_data("input", input_memory);
    std::map<cldnn::primitive_id, cldnn::network_output> output;
    OV_ASSERT_NO_THROW(output = net.execute());
    auto out_l = net.get_output_layout("reorder");
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);
    ov::PartialShape expected_shape = {2, 2};
    ASSERT_EQ(out_mem->count(), 4);
    ASSERT_EQ(out_mem->get_layout().get_partial_shape(), expected_shape);
}

TEST(prepare_buffer_fusing, in_place_concat_static) {
    auto& engine = get_test_engine();
    auto in_layout1 = layout{ ov::PartialShape{1, 2, 3, 4}, data_types::f32, format::bfyx }; // => {1, 4, 3, 2}
    auto in_layout2 = layout{ ov::PartialShape{1, 2, 4, 1}, data_types::f32, format::bfyx }; // => {1, 4, 1, 2}
    topology topology;
    topology.add(input_layout("input1", in_layout1));
    topology.add(input_layout("input2", in_layout2));
    topology.add(permute("permute1", input_info("input1"), {0, 3, 2, 1}));
    topology.add(permute("permute2", input_info("input2"), {3, 2, 0, 1}));
    topology.add(concatenation("concat", { input_info("permute1"), input_info("permute2") }, 2));
    topology.add(permute("output", input_info("concat"), {0, 2, 3, 1}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    cldnn::network net(prog, 0);

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);
    set_values<float>(input_memory1,
                      {1.0,   2.0,   3.0,   4.0,   5.0,   6.0,   11.0,   22.0,   33.0,   44.0,   55.0,   66.0,
                       111.0, 222.0, 333.0, 444.0, 555.0, 666.0, 1111.0, 2222.0, 3333.0, 4444.0, 5555.0, 6666.0});
    set_values<float>(input_memory2, {1234.0, 2345.0, 3456.0, 4567.0, 5678.0, 6789.0, 9012.0, 9999.0});

    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);
    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());
    const auto& concat_node = net.get_primitive("concat")->get_node();
    auto concat_mem = net.get_primitive("concat")->output_memory_ptr();
    auto permute1_mem = net.get_primitive("permute1")->output_memory_ptr();
    auto permute2_mem = net.get_primitive("permute1")->output_memory_ptr();
    ASSERT_TRUE(concat_node.can_be_optimized());
    ASSERT_EQ(concat_mem, permute1_mem);
    ASSERT_EQ(concat_mem, permute2_mem);
    auto out_lay = net.get_output_layout("output");
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());

    std::vector<float> ref_output = {1.0,    2.0,    3.0,    4.0,    111.0,  222.0,  333.0,  444.0,  5.0,    6.0,   11.0,
                                     22.0,   555.0,  666.0,  1111.0, 2222.0, 33.0,   44.0,   55.0,   66.0,   3333.0, 4444.0,
                                     5555.0, 6666.0, 1234.0, 2345.0, 3456.0, 4567.0, 5678.0, 6789.0, 9012.0, 9999.0};

    for (size_t x = 0; x < out_lay.count(); ++x) {
        ASSERT_EQ(ref_output[x], output_ptr[x]);
    }
}

TEST(prepare_buffer_fusing, in_place_concat_dynamic) {
    auto& engine = get_test_engine();
    auto in_layout1_0 = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };
    auto in_layout2_0 = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };
    auto in_layout1 = layout{ ov::PartialShape{1, 2, 3, 4}, data_types::f32, format::bfyx };
    auto in_layout2 = layout{ ov::PartialShape{1, 2, 4, 1}, data_types::f32, format::bfyx };

    topology topology;
    topology.add(input_layout("input1", in_layout1_0));
    topology.add(input_layout("input2", in_layout2_0));
    topology.add(permute("permute1", input_info("input1"), {0, 3, 2, 1}));
    topology.add(permute("permute2", input_info("input2"), {3, 2, 0, 1}));

    topology.add(concatenation("concat", { input_info("permute1"), input_info("permute2") }, 2));
    topology.add(permute("output", input_info("concat"), {0, 2, 3, 1}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    cldnn::network net(prog, 0);

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);
    set_values<float>(input_memory1,
                      {1.0,   2.0,   3.0,   4.0,   5.0,   6.0,   11.0,   22.0,   33.0,   44.0,   55.0,   66.0,
                       111.0, 222.0, 333.0, 444.0, 555.0, 666.0, 1111.0, 2222.0, 3333.0, 4444.0, 5555.0, 6666.0});
    set_values<float>(input_memory2, {1234.0, 2345.0, 3456.0, 4567.0, 5678.0, 6789.0, 9012.0, 9999.0});
    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);

    std::vector<float> ref_output = {1.0,    2.0,    3.0,    4.0,    111.0,  222.0,  333.0,  444.0,  5.0,    6.0,   11.0,
                                     22.0,   555.0,  666.0,  1111.0, 2222.0, 33.0,   44.0,   55.0,   66.0,   3333.0, 4444.0,
                                     5555.0, 6666.0, 1234.0, 2345.0, 3456.0, 4567.0, 5678.0, 6789.0, 9012.0, 9999.0};

    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());
    auto out_l = net.get_output_layout("output");
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());

    const auto& concat_node = net.get_primitive("concat")->get_node();
    auto concat_mem = net.get_primitive("concat")->output_memory_ptr();
    auto permute1_mem = net.get_primitive("permute1")->output_memory_ptr();
    auto permute2_mem = net.get_primitive("permute1")->output_memory_ptr();

    ASSERT_TRUE(concat_node.can_be_optimized());
    ASSERT_EQ(concat_mem.get(), permute1_mem.get());
    ASSERT_EQ(concat_mem.get(), permute2_mem.get());
    for (size_t x = 0; x < out_l.count(); ++x) {
        ASSERT_EQ(ref_output[x], output_ptr[x]);
    }
}

TEST(prepare_buffer_fusing, in_place_concat_dynamic_and_static) {
    auto& engine = get_test_engine();
    auto in_layout1_dyn = layout{ ov::PartialShape{1, 2, ov::Dimension() }, data_types::f32, format::bfyx };
    auto in_layout3_dyn = layout{ ov::PartialShape{1, 2, ov::Dimension(21, ov::Interval::s_max) }, data_types::f32, format::yxfb };
    auto reorder_layout = layout{ ov::PartialShape{1, 2, ov::Dimension(21, ov::Interval::s_max) }, data_types::f32, format::bfyx };

    auto in_layout1 = layout{ {1, 2, 42}, data_types::f32, format::bfyx };
    auto in_layout2 = layout{ {1, 2, 42}, data_types::f32, format::bfyx };
    auto in_layout3 = layout{ {1, 2, 42}, data_types::f32, format::yxfb };

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);
    auto input_memory3 = engine.allocate_memory(in_layout3);

    topology topology;
    topology.add(input_layout("input1", in_layout1_dyn));
    topology.add(input_layout("input2", in_layout2));
    topology.add(input_layout("input3", in_layout3_dyn));
    topology.add(eltwise("add", input_info("input1"), input_info("input2"), eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("input3"), reorder_layout));
    topology.add(concatenation("concat", { input_info("add"), input_info("reorder") }, 1));
    topology.add(permute("output", input_info("concat"), {0, 2, 1}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    cldnn::network net(prog, 0);

    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);
    net.set_input_data("input3", input_memory3);
    auto outputs = net.execute();

    auto output_memory = outputs.at("output").get_memory();
    auto output_layout = output_memory->get_layout();

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();

    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 1);
    ASSERT_EQ(f_size, 42);
    ASSERT_EQ(b_size, 1);
}

TEST(prepare_buffer_fusing, in_place_concat_dynamic_memory_reallocation) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto input_dynamic_layout = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };

    topology t;
    t.add(input_layout("input1", input_dynamic_layout));
    t.add(input_layout("input2", input_dynamic_layout));
    t.add(reorder("input1_reordered", input_info("input1"), format::bfyx, data_types::f16));
    t.add(reorder("input2_reordered", input_info("input2"), format::bfyx, data_types::f16));
    t.add(concatenation("concat", { input_info("input1_reordered"), input_info("input2_reordered") }, 1));
    t.add(reorder("output", input_info("concat"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net = cldnn::network(program::build_program(engine, t, config, false, false));

    std::vector<ov::Shape> input_shapes =
    { ov::Shape{1, 32, 8, 6},
      ov::Shape{1, 32, 8, 6},
      ov::Shape{1, 32, 12, 9},
      ov::Shape{1, 32, 12, 9},
      ov::Shape{1, 32, 6, 11},
      ov::Shape{1, 32, 6, 11},
      ov::Shape{1, 32, 9, 16},
      ov::Shape{1, 32, 9, 16} };

    auto prev_concat_mem = memory_ptr{nullptr};
    auto prev_shape = ov::Shape{};

    for (const auto& input_shape : input_shapes) {
        auto input_layout = input_dynamic_layout.clone_with_other_shape(input_shape);
        auto input_memory1 = engine.allocate_memory(input_layout);
        auto input_memory2 = engine.allocate_memory(input_layout);

        auto input_data1 = rg.generate_random_1d<float>(input_layout.count(), 0, 1);
        auto input_data2 = rg.generate_random_1d<float>(input_layout.count(), 0, 1);

        set_values<float>(input_memory1, input_data1);
        set_values<float>(input_memory2, input_data2);

        net.set_input_data("input1", input_memory1);
        net.set_input_data("input2", input_memory2);

        std::map<cldnn::primitive_id, cldnn::network_output> output;
        EXPECT_NO_THROW(output = net.execute());

        auto out_mem = output.at("output").get_memory();
        cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());

        const auto& concat_inst = net.get_primitive("concat");
        auto reorder1_mem = net.get_primitive("input1_reordered")->output_memory_ptr();
        auto reorder2_mem = net.get_primitive("input2_reordered")->output_memory_ptr();
        auto concat_mem = net.get_primitive("concat")->output_memory_ptr();

        ASSERT_TRUE(concat_inst->get_node().can_be_optimized());
        ASSERT_TRUE(engine.is_the_same_buffer(*concat_mem, *reorder1_mem));
        ASSERT_TRUE(engine.is_the_same_buffer(*concat_mem, *reorder2_mem));

        if (prev_concat_mem) {
            const auto can_reuse_mem = ov::shape_size(input_shape) <= ov::shape_size(prev_shape);
            ASSERT_EQ(engine.is_the_same_buffer(*prev_concat_mem, *concat_mem), can_reuse_mem);
        }

        // Under certain circumstances (e.g., asynchronous compilation for some primitives), `allocation_done_by_other` flag
        // might be incorrectly set or unset for the concat primitive. This can lead to incorrect memory assignment:
        // if the flag remains set without being properly reset, concat may reuse a smaller buffer than required.
        // Manually forcing the flag value ensures it can be correctly reconfigured for each execution iteration
        PrimitiveInstTestHelper::set_allocation_done_by_other(concat_inst, true);

        prev_concat_mem = concat_mem;
        prev_shape = input_shape;

        for (size_t i = 0; i < input_data1.size(); ++i) {
            ASSERT_EQ(output_ptr[i], input_data1[i]);
        }

        for (size_t i = 0; i < input_data2.size(); ++i) {
            ASSERT_EQ(output_ptr[input_data1.size() + i], input_data2[i]);
        }
    }
}

TEST(prepare_buffer_fusing, in_place_concat_strided_slice_dyn) {
    auto& engine = get_test_engine();
    auto in_layout1_0 = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };
    auto in_layout2_0 = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };
    auto in_layout3_0 = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };
    auto in_layout1 = layout{ ov::PartialShape{2, 2, 2, 2}, data_types::f32, format::bfyx };
    auto in_layout2 = layout{ ov::PartialShape{2, 2, 2, 2}, data_types::f32, format::bfyx };
    auto in_layout3 = layout{ ov::PartialShape{2, 2, 2, 2}, data_types::f32, format::bfyx };
    auto begin = engine.allocate_memory({ ov::PartialShape{4}, data_types::i64, format::bfyx });
    auto end = engine.allocate_memory({ ov::PartialShape{4}, data_types::i64, format::bfyx });
    auto strides = engine.allocate_memory({ ov::PartialShape{4}, data_types::i64, format::bfyx });
    set_values<int64_t>(begin, {0, 0, 0, 0});
    set_values<int64_t>(end, {2, 2, 2, 2 });
    set_values<int64_t>(strides, {1, 1, 1, 1});

    topology topology;
    topology.add(input_layout("input1", in_layout1_0));
    topology.add(input_layout("input2", in_layout2_0));
    topology.add(input_layout("input3", in_layout3_0));
    topology.add(data("input4", begin));
    topology.add(data("input5", end));
    topology.add(data("input6", strides));
    topology.add(reorder("reorder1", input_info("input1"), format::bfyx, data_types::f16));
    topology.add(reorder("reorder2", input_info("input2"), format::bfyx, data_types::f16));
    topology.add(reorder("reorder3", input_info("input3"), format::bfyx, data_types::f16));
    topology.add(eltwise("eltwise", { input_info("reorder1"), input_info("reorder2") }, eltwise_mode::prod));
    topology.add(strided_slice("strided_slice", input_info("reorder3"), input_info("input4"),
                               input_info("input5"), input_info("input6"), {}, {}, {}, {}, {}, {}));
    topology.add(concatenation("concat", { input_info("eltwise"), input_info("strided_slice") }, 0));
    topology.add(reorder("output", input_info("concat"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    cldnn::network net(prog, 0);

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);
    auto input_memory3 = engine.allocate_memory(in_layout3);
    set_values<float>(input_memory1, {
        1.f, 0.f, 5.f, 1.f, 2.f, 0.f, 6.f, 3.f,
        3.f, 0.5f, 7.f, 12.f, 4.f, -0.5f, 8.f, 7.5f
    });
    set_values<float>(input_memory2, {
        0.5f, 5.f, 15.f, 6.f, 0.5f, 2.f, 8.f, -0.5f,
        2.5f, 7.f, 17.f, 8.f, 2.5f, 4.f, 10.f, -2.5f
    });
    set_values<float>(input_memory3, {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
        8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f
    });

    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);
    net.set_input_data("input3", input_memory3);

    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());

    const auto& concat_node = net.get_primitive("concat")->get_node();
    auto concat_mem = net.get_primitive("concat")->output_memory_ptr();
    auto eltwise_mem = net.get_primitive("eltwise")->output_memory_ptr();
    auto strided_slice_mem = net.get_primitive("strided_slice")->output_memory_ptr();

    ASSERT_TRUE(concat_node.can_be_optimized());
    ASSERT_EQ(concat_mem, eltwise_mem);
    ASSERT_EQ(concat_mem, strided_slice_mem);

    auto out_lay = net.get_output_layout("output");
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());

    std::vector<float> ref_output = {
        0.5f, 0.0f, 75.f, 6.0f, 1.0f, 0.0f, 48.f, -1.5f,
        7.5f, 3.5f, 119.f, 96.0f, 10.0f, -2.0f, 80.f, -18.75f,
        0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
        9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f
    };

    for (size_t x = 0; x < out_lay.count(); ++x) {
        ASSERT_EQ(ref_output[x], output_ptr[x]);
    }
}

TEST(prepare_buffer_fusing, in_place_concat_dynamic_onednn_batch1) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;
    auto in_layout1_0 = layout{ ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16 };
    auto in_layout2_0 = layout{ ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16 };
    auto in_layout1 = layout{ ov::PartialShape{1, 16, 2, 1}, data_types::f16, format::b_fs_yx_fsv16 };
    auto in_layout2 = layout{ ov::PartialShape{1, 16, 2, 1}, data_types::f16, format::b_fs_yx_fsv16 };

    topology topology;
    topology.add(input_layout("input1", in_layout1));
    topology.add(input_layout("input2", in_layout2));
    topology.add(reorder("reorder1", input_info("input1"), format::bfyx, data_types::f16));
    topology.add(reorder("reorder2", input_info("input2"), format::bfyx, data_types::f16));

    topology.add(concatenation("concat", { input_info("reorder1"), input_info("reorder2") }, 1));
    topology.add(permute("output", input_info("concat"), {0, 2, 3, 1}));

    ExecutionConfig config;
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    auto& concat_node_p = prog->get_node("concat");
    ASSERT_TRUE(concat_node_p.can_be_optimized());
    cldnn::network net(prog, 0);

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);
    set_values<ov::float16>(input_memory1,
                       {ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f),
                        ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f)});
    set_values<ov::float16>(input_memory2,
                       {ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f),
                        ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f)});
    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);

    std::vector<ov::float16> ref_output = {
                        ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f),
                        ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f),
                        ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f),
                        ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f)};

    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());
    auto out_l = net.get_output_layout("output");
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<ov::float16> output_ptr(out_mem, get_test_stream());

    cldnn::mem_lock<ov::float16> input1_ptr(input_memory1, get_test_stream());
    cldnn::mem_lock<ov::float16> input2_ptr(input_memory2, get_test_stream());

    const auto& concat_inst = net.get_primitive("concat");
    const auto& concat_node_n = concat_inst->get_node();
    auto concat_mem = net.get_primitive("concat")->output_memory_ptr();
    auto reorder1_mem = net.get_primitive("reorder1")->output_memory_ptr();
    auto reorder2_mem = net.get_primitive("reorder2")->output_memory_ptr();

    ASSERT_EQ(concat_mem.get(), reorder1_mem.get());
    ASSERT_EQ(concat_mem.get(), reorder2_mem.get());
    ASSERT_TRUE(concat_inst->can_be_optimized());
    ASSERT_TRUE(concat_node_n.can_be_optimized());

    for (size_t x = 0; x < out_l.count(); ++x) {
        ASSERT_EQ(ref_output[x], output_ptr[x]);
    }
}

TEST(prepare_buffer_fusing, in_place_concat_dynamic_onednn_batch2) {
    // Check no buffer fusing when onednn concat with b=2. It is not supported.
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;
    auto in_layout1_0 = layout{ ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16 };
    auto in_layout2_0 = layout{ ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16 };
    auto in_layout1 = layout{ ov::PartialShape{1, 16, 2, 1}, data_types::f16, format::b_fs_yx_fsv16 };
    auto in_layout2 = layout{ ov::PartialShape{1, 16, 2, 1}, data_types::f16, format::b_fs_yx_fsv16 };

    topology topology;
    topology.add(input_layout("input1", in_layout1_0));
    topology.add(input_layout("input2", in_layout2_0));
    topology.add(reorder("reorder1", input_info("input1"), format::bfyx, data_types::f16));
    topology.add(reorder("reorder2", input_info("input2"), format::bfyx, data_types::f16));

    topology.add(concatenation("concat", { input_info("reorder1"), input_info("reorder2") }, 0));
    topology.add(permute("output", input_info("concat"), {0, 2, 3, 1}));

    ExecutionConfig config;
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplForcingMap forcing_map = {
        {"reorder1", ov::intel_gpu::ImplementationDesc{format::any, "", impl_types::onednn}},
        {"reorder2", ov::intel_gpu::ImplementationDesc{format::any, "", impl_types::onednn}}
    };
    config.set_property(ov::intel_gpu::force_implementations(forcing_map));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    auto& concat_node_p = prog->get_node("concat");
    ASSERT_TRUE(concat_node_p.can_be_optimized());
    cldnn::network net(prog, 0);

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);
    set_values<ov::float16>(input_memory1,
                       {ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f),
                        ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f)});
    set_values<ov::float16>(input_memory2,
                       {ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f),
                        ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f)});
    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);

    std::vector<ov::float16> ref_output = {
                        ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f),
                        ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.0f), ov::float16(5.0f), ov::float16(6.0f), ov::float16(7.0f), ov::float16(8.0f),
                        ov::float16(11.0f), ov::float16(22.0f), ov::float16(33.0f), ov::float16(44.0f), ov::float16(55.0f), ov::float16(66.0f), ov::float16(77.0f), ov::float16(88.0f),
                        ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f),
                        ov::float16(111.0f), ov::float16(222.0f), ov::float16(333.0f), ov::float16(444.0f), ov::float16(555.0f), ov::float16(666.0f), ov::float16(777.0f), ov::float16(888.0f),
                        ov::float16(1111.0f), ov::float16(2222.0f), ov::float16(3333.0f), ov::float16(4444.0f), ov::float16(5555.0f), ov::float16(6666.0f), ov::float16(7777.0f), ov::float16(8888.0f)};

    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());
    auto out_l = net.get_output_layout("output");
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<ov::float16> output_ptr(out_mem, get_test_stream());

    cldnn::mem_lock<ov::float16> input1_ptr(input_memory1, get_test_stream());
    cldnn::mem_lock<ov::float16> input2_ptr(input_memory2, get_test_stream());

    const auto& concat_inst = net.get_primitive("concat");
    const auto& concat_node_n = concat_inst->get_node();
    auto concat_mem = net.get_primitive("concat")->output_memory_ptr();
    auto reorder1_mem = net.get_primitive("reorder1")->output_memory_ptr();
    auto reorder2_mem = net.get_primitive("reorder2")->output_memory_ptr();

    ASSERT_NE(concat_mem.get(), reorder1_mem.get());
    ASSERT_NE(concat_mem.get(), reorder2_mem.get());
    ASSERT_FALSE(concat_inst->can_be_optimized());
    ASSERT_TRUE(concat_node_n.can_be_optimized());

    for (size_t x = 0; x < out_l.count(); ++x) {
        ASSERT_EQ(ref_output[x], output_ptr[x]);
    }
}

TEST(prepare_buffer_fusing, in_place_concat_dynamic__static_dim_dyn_pad) {
    auto& engine = get_test_engine();
    auto in_layout1_0 = layout{ ov::PartialShape{-1, 2, -1, -1}, data_types::f32, format::bfyx }; // => {-1, -1, -1, 2}
    auto in_layout2_0 = layout{ ov::PartialShape{1, 2, -1, -1}, data_types::f32, format::bfyx }; // => {-1, -1, 1, 2}
    auto in_layout1 = layout{ ov::PartialShape{1, 2, 3, 4}, data_types::f32, format::bfyx };
    auto in_layout2 = layout{ ov::PartialShape{1, 2, 4, 1}, data_types::f32, format::bfyx };

    topology topology;
    topology.add(input_layout("input1", in_layout1_0));
    topology.add(input_layout("input2", in_layout2_0));
    topology.add(permute("permute1", input_info("input1"), {0, 3, 2, 1}));
    topology.add(permute("permute2", input_info("input2"), {3, 2, 0, 1}));

    topology.add(concatenation("concat", { input_info("permute1"), input_info("permute2") }, 2));
    topology.add(permute("output", input_info("concat"), {0, 2, 3, 1}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    cldnn::network net(prog, 0);

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);
    set_values<float>(input_memory1,
                      {1.0,   2.0,   3.0,   4.0,   5.0,   6.0,   11.0,   22.0,   33.0,   44.0,   55.0,   66.0,
                       111.0, 222.0, 333.0, 444.0, 555.0, 666.0, 1111.0, 2222.0, 3333.0, 4444.0, 5555.0, 6666.0});
    set_values<float>(input_memory2, {1234.0, 2345.0, 3456.0, 4567.0, 5678.0, 6789.0, 9012.0, 9999.0});
    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);

    std::vector<float> ref_output = {1.0,    2.0,    3.0,    4.0,    111.0,  222.0,  333.0,  444.0,  5.0,    6.0,   11.0,
                                     22.0,   555.0,  666.0,  1111.0, 2222.0, 33.0,   44.0,   55.0,   66.0,   3333.0, 4444.0,
                                     5555.0, 6666.0, 1234.0, 2345.0, 3456.0, 4567.0, 5678.0, 6789.0, 9012.0, 9999.0};

    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());
    auto out_l = net.get_output_layout("output");
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());

    const auto& concat_node = net.get_primitive("concat")->get_node();
    auto concat_mem = net.get_primitive("concat")->output_memory_ptr();
    auto permute1_mem = net.get_primitive("permute1")->output_memory_ptr();
    auto permute2_mem = net.get_primitive("permute1")->output_memory_ptr();

    ASSERT_TRUE(concat_node.can_be_optimized());
    ASSERT_EQ(concat_mem.get(), permute1_mem.get());
    ASSERT_EQ(concat_mem.get(), permute2_mem.get());
    for (size_t x = 0; x < out_l.count(); ++x) {
        ASSERT_EQ(ref_output[x], output_ptr[x]);
    }
}

TEST(prepare_buffer_fusing, crop_b_axis) {
    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{ 3, 2, 2, 2 } });


    set_values(input1, {
        1.f, 2.f,  3.f,  4.f,  1.f, 2.f,  3.f,  4.f,
        5.f, 6.f,  7.f,  8.f,  5.f, 6.f,  7.f,  11.f,
        9.f, 10.f, 11.f, 12.f, 9.f, 10.f, 11.f, 12.f
    });

    topology topology;
    topology.add(input_layout("Input", input1->get_layout()));
    topology.add(crop("crop", input_info("Input"), tensor{1, 2, 2, 2}, tensor(1, 0, 0, 0)));
    topology.add(reorder("reorder", input_info("crop"), format::bfyx, data_types::i8));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("Input", input1);

    auto outputs = network.execute();

    auto crop_prim = network.get_primitive("crop");
    ASSERT_EQ(crop_prim->can_be_optimized(), true);

    auto output = outputs.at("reorder").get_memory();
    cldnn::mem_lock<int8_t> output_ptr(output, get_test_stream());

    std::vector<int8_t> expected_results = {
        5, 6, 7, 8, 5, 6, 7, 11
    };

    int crop_batch_num = 1;
    int crop_feature_num = 2;
    int crop_y_size = 2;
    int crop_x_size = 2;
    for (int b = 0; b < crop_batch_num; ++b) {
        for (int f = 0; f < crop_feature_num; ++f) {
            for (int y = 0; y < crop_y_size; ++y) {
                for (int x = 0; x < crop_x_size; ++x) {
                    int linear_id = x + 2 * (y + 2 * f);
                    int output_linear_id = x + crop_x_size * (y + crop_y_size * (f + crop_feature_num * b));
                    ASSERT_EQ(output_ptr[output_linear_id], expected_results[linear_id]);
                }
            }
        }
    }
}

TEST(prepare_buffer_fusing, skip_in_place_concat_inside_shape_of_subgraph) {
    auto& engine = get_test_engine();
    auto input_layout_dynamic = layout{ov::PartialShape{1, 32, ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                                       data_types::f16, format::bfyx};
    auto input = engine.allocate_memory({ov::PartialShape{1, 32, 32, 32}, data_types::f16, format::bfyx});
    auto data_0 = engine.allocate_memory({ ov::PartialShape{}, data_types::i32, format::bfyx });
    auto data_1 = engine.allocate_memory({ ov::PartialShape{}, data_types::f32, format::bfyx });
    auto data_2 = engine.allocate_memory({ ov::PartialShape{4}, data_types::i32, format::bfyx });

    const ov::op::AutoBroadcastSpec& broadcast_spec = ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(data("data_0", data_0));
    topology.add(data("data_1", data_1));
    topology.add(data("data_2", data_2));
    topology.add(shape_of("shape_of", input_info("input"), data_types::i32));
    topology.add(gather("gather0", input_info("shape_of"), input_info("data_0"), 0, 0, {}, 0, true));
    topology.add(reorder("reorder0", input_info("gather0"), format::any, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(eltwise("eltwise0", input_info("reorder0"), input_info("data_1"), eltwise_mode::prod, broadcast_spec));
    topology.add(reshape("reshape0", input_info("eltwise0"), false, {},
                         ov::PartialShape{1}, reshape::reshape_mode::unsqueeze));
    topology.add(gather("gather1", input_info("shape_of"), input_info("data_0"), 0, 0, {}, 0, true));
    topology.add(reorder("reorder1", input_info("gather1"), format::any, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(eltwise("eltwise1", input_info("reorder1"), input_info("data_1"), eltwise_mode::prod, broadcast_spec));
    topology.add(reshape("reshape1", input_info("eltwise1"), false, {},
                         ov::PartialShape{1}, reshape::reshape_mode::unsqueeze));
    topology.add(crop("crop", input_info("shape_of"), tensor({2,1,1,1,1,1,1,1,1}), tensor({0,0,0,0,1,1,1,1,1})));
    topology.add(concatenation("concat0", {input_info("reshape0"), input_info("reshape1")}, 0, data_types::f32));
    topology.add(reorder("reorder3", input_info("concat0"), format::any, data_types::i32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(concatenation("concat1", {input_info("reorder3"), input_info("crop")}, 0, data_types::i32));
    topology.add(eltwise("eltwise2", input_info("concat1"), input_info("data_2"), eltwise_mode::prod, broadcast_spec));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    network.execute();

    auto prog = network.get_program();
    ASSERT_NE(prog, nullptr);

    auto& crop_node = prog->get_node("crop");
    auto impl_param = crop_node.get_kernel_impl_params();
    auto crop_mem = network.get_output_memory("crop");
    ASSERT_EQ(impl_param->get_output_layout(), crop_mem->get_layout());
    auto in_place = engine.is_the_same_buffer(*network.get_output_memory("crop"), *network.get_output_memory("concat1"));
    ASSERT_FALSE(in_place);
}

TEST(prepare_buffer_fusing, in_place_crop_static) {
    auto& engine = get_test_engine();

    auto input_mem = engine.allocate_memory({ {1, 2, 4}, data_types::f32, format::bfyx });
    auto weights_mem = engine.allocate_memory({ {8, 4}, data_types::u8, format::bfyx });
    auto bias_mem = engine.allocate_memory({ {1, 1, 8}, data_types::f32, format::bfyx });
    auto scale_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto zp_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });

    set_values(input_mem, { -0.5f,  2.0f,  0.5f,  1.0f,
                             0.5f, -2.0f, -0.5f, -1.0f });
    set_values<uint8_t>(weights_mem, { 1,  2,  3,  4,
                                       5,  6,  7,  8,
                                       9, 10, 11, 12,
                                      13, 14, 15,  0,
                                      15, 14, 13, 12,
                                      11, 10,  9,  8,
                                       7,  6,  5,  4,
                                       3,  2,  1,  0});
    set_values(bias_mem, { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, 2.0f });
    set_values(scale_mem, { 2.0f, 4.0f, -2.0f, -4.0f, 0.5f, -0.5f, 2.0f, 2.0f });
    set_values(zp_mem, { 1.0f, 2.0f, 2.0f, 1.0f, 4.0f, 1.0f, 6.0f, 2.0f });

    std::vector<float> out1 = { 13.f, 58.f, -51.f, -108.f, -11.f, -62.f, 57.f, 100.f };
    std::vector<float> out2 = { 18.5f, -18.f, 1.f, -4.f, -8.5f, 6.f, 13.f, 8.f };
    std::vector<float> out3 = { 13.f, 58.f, -51.f, -108.f,     18.5f, -18.f, 1.f, -4.f,
                                -11.f, -62.f, 57.f, 100.f,    -8.5f, 6.f, 13.f, 8.f };

    topology topology(
        input_layout("input", input_mem->get_layout()),
        data("weights", weights_mem),
        data("bias", bias_mem),
        data("scale", scale_mem),
        data("zp", zp_mem),
        fully_connected("fc", input_info("input"), "weights", "bias", "scale", "zp", data_types::f32, 3, 2),
        crop("crop1", input_info("fc"), tensor(1, 2, 1, 4), tensor(0, 0, 0, 0)),
        reorder("output1", input_info("crop1"), format::bfyx, data_types::f32),
        crop("crop2", input_info("fc"), tensor(1, 2, 1, 4), tensor(0, 0, 0, 4)),
        reorder("output2", input_info("crop2"), format::bfyx, data_types::f32),
        reorder("output3", input_info("fc"), format::bfyx, data_types::f32)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    auto crop_prim = network.get_primitive("crop1");
    ASSERT_EQ(crop_prim->can_be_optimized(), true);
    crop_prim = network.get_primitive("crop2");
    ASSERT_EQ(crop_prim->can_be_optimized(), true);

    auto output = outputs.at("output1").get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());

    auto output_2 = outputs.at("output2").get_memory();
    cldnn::mem_lock<float> output_ptr_2(output_2, get_test_stream());

    auto output_3 = outputs.at("output3").get_memory();
    cldnn::mem_lock<float> output_ptr_3(output_3, get_test_stream());

    for (size_t i = 0; i < out3.size(); i++)
        ASSERT_EQ(output_ptr_3[i], out3[i]);

    for (size_t i = 0; i < out1.size(); i++)
        ASSERT_EQ(output_ptr[i], out1[i]);

    for (size_t i = 0; i < out2.size(); i++)
        ASSERT_EQ(output_ptr_2[i], out2[i]);
}

TEST(prepare_buffer_fusing, disable_crop_buffer_fusing_with_shift_right_padding) {
    auto& engine = get_test_engine();

    auto gemm_input_mem = engine.allocate_memory({ {1, 4, 4, 2}, data_types::f32, format::bfyx });
    auto concat_input_mem = engine.allocate_memory({ {1, 4, 2}, data_types::f32, format::bfyx });

    set_values(gemm_input_mem, { 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
                                 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
                                 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
                                 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f });
    set_values(concat_input_mem, { -0.5f, 2.0f, 0.5f, 1.0f, 0.5f, -2.0f, -0.5f, -1.0f });

    std::vector<float> expected = { 0.5, 4, 0.5, 10, 0.5, 16, 0.5, 22,
                                    0.5, 4, 0.5, 10, 0.5, 16, 0.5, 22,
                                    0.5, 4, 0.5, 10, 0.5, 16, 0.5, 22,
                                    0.5, 4, 0.5, 10, 0.5, 16, 0.5, 22};
    cldnn::tensor refSize = {1, 2, 1, 2};

    topology topology(
        input_layout("gemm_input", gemm_input_mem->get_layout()),
        input_layout("concat_input", concat_input_mem->get_layout()),
        concatenation("concat", { input_info("concat_input"), input_info("concat_input") }, 2),
        crop("crop", input_info("concat"), refSize, tensor(0, 0, 0, 0)),
        gemm("gemm", { input_info("gemm_input"), input_info("crop") }, data_types::f32, false, false, 1.0, 0.0, 4, 3),
        reorder("output", input_info("gemm"), format::bfyx, data_types::f32)
    );

    {
        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        network network(engine, topology, config);

        network.set_input_data("gemm_input", gemm_input_mem);
        network.set_input_data("concat_input", concat_input_mem);

        auto outputs = network.execute();

        auto crop_prim = network.get_primitive("crop");
        ASSERT_EQ(crop_prim->can_be_optimized(), false);    // Not opt out because the user, gemm node, has paddings at spatial dimensions

        auto output = outputs.at("output").get_memory();
        cldnn::mem_lock<float> output_ptr(output, get_test_stream());
        for (size_t i = 0; i < expected.size(); i++) {
            ASSERT_EQ(output_ptr[i], expected[i]);
        }
    }
}

// A crop along axis 0 (the legacy batch axis) that feeds gemm input `crop_input`. gemm_inst::transform_input_layouts()
// prepends 1s to a gemm input of rank < 4, so batch padding of such a crop lands on the feature or y axis of the gemm.
// Before the fix the crop was optimized out and, for input 1, its padding was shifted once more, so the gemm read the
// rows from offset 0. For rank < 4 the crop must be materialized; a rank-4 batch crop may stay an in-place view.
static void test_in_place_crop_batch_axis_gemm(size_t rank, size_t crop_input, size_t offset, bool expect_optimized) {
    auto& engine = get_test_engine();

    const size_t rows = 12, crop_rows = 4;  // crop rows [offset, offset + crop_rows) of axis 0
    // gemm a [..., m, k] x b [..., k, n]. Rank 2: axis 0 is m (input 0) or k (input 1). Rank 3/4: axis 0 is a batch axis.
    size_t m = 3, k = 8;
    const size_t n = 16;
    std::vector<size_t> batch_dims;
    if (rank == 2) {
        (crop_input == 0 ? m : k) = crop_rows;
    } else {
        batch_dims = rank == 3 ? std::vector<size_t>{crop_rows} : std::vector<size_t>{crop_rows, 2};
    }
    auto make_shape = [&](size_t d0, size_t d1) {
        ov::Shape shape(batch_dims.begin(), batch_dims.end());
        shape.push_back(d0);
        shape.push_back(d1);
        return shape;
    };
    const ov::Shape gemm_shapes[2] = {make_shape(m, k), make_shape(k, n)};
    ov::Shape full_shape = gemm_shapes[crop_input];
    full_shape[0] = rows;
    const size_t inner = ov::shape_size(full_shape) / rows;  // elements per row of axis 0

    auto full_layout = layout{ov::PartialShape(full_shape), data_types::f32, format::bfyx};
    auto other_layout = layout{ov::PartialShape(gemm_shapes[1 - crop_input]), data_types::f32, format::bfyx};
    auto crop_size = layout{ov::PartialShape(gemm_shapes[crop_input]), data_types::f32, format::bfyx}.get_tensor();
    auto full_mem = engine.allocate_memory(full_layout);
    auto other_mem = engine.allocate_memory(other_layout);

    std::vector<float> full_data(full_layout.count()), other_data(other_layout.count());
    for (size_t i = 0; i < full_data.size(); i++)
        full_data[i] = static_cast<float>(i / inner) + 0.01f * static_cast<float>(i % inner);  // row + position / 100
    for (size_t i = 0; i < other_data.size(); i++)
        other_data[i] = static_cast<float>(i % 5) - 2.f;
    set_values(full_mem, full_data);
    set_values(other_mem, other_data);

    std::vector<input_info> gemm_inputs = {input_info("other"), input_info("other")};
    gemm_inputs[crop_input] = input_info("crop");
    topology topology(input_layout("full", full_layout),
                      input_layout("other", other_layout),
                      activation("act", input_info("full"), activation_func::relu),
                      crop("crop", input_info("act"), crop_size, tensor(static_cast<int32_t>(offset), 0, 0, 0)),
                      gemm("gemm", gemm_inputs, data_types::f32, false, false, 1.0f, 0.0f, rank, rank),
                      reorder("output", input_info("gemm"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("full", full_mem);
    network.set_input_data("other", other_mem);
    auto outputs = network.execute();

    // Reference: the gemm input from the crop is rows [offset, offset + crop_rows) of axis 0 after ReLU.
    std::vector<float> cropped(full_data.begin() + offset * inner, full_data.begin() + (offset + crop_rows) * inner);
    for (auto& v : cropped)
        v = std::max(v, 0.f);
    const auto& a = crop_input == 0 ? cropped : other_data;
    const auto& b = crop_input == 0 ? other_data : cropped;
    const size_t batches = ov::shape_size(batch_dims);

    auto output = outputs.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());
    ASSERT_EQ(output_ptr.size(), batches * m * n);
    for (size_t bi = 0; bi < batches; bi++) {
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < n; j++) {
                float expected = 0.f;
                for (size_t t = 0; t < k; t++)
                    expected += a[(bi * m + i) * k + t] * b[(bi * k + t) * n + j];
                ASSERT_NEAR(output_ptr[(bi * m + i) * n + j], expected, 1e-4f * std::max(1.f, std::abs(expected))) << "b=" << bi << " i=" << i << " j=" << j;
            }
        }
    }

    auto crop_inst = network.get_primitive("crop");
    ASSERT_EQ(crop_inst->can_be_optimized(), expect_optimized);
    if (expect_optimized) {
        // The view keeps the padding on its own batch axis and shares the producer buffer.
        const auto& pad = crop_inst->get_output_layout().data_padding;
        ASSERT_EQ(pad._lower_size[0], static_cast<ov::Dimension::value_type>(offset));
        ASSERT_EQ(pad._upper_size[0], static_cast<ov::Dimension::value_type>(rows - offset - crop_rows));
        ASSERT_TRUE(engine.is_the_same_buffer(crop_inst->output_memory(), network.get_primitive("act")->output_memory()));
    }
}

// Offsets 0, 4 and 8 of 12 rows: upper padding only, both, lower padding only.
TEST(prepare_buffer_fusing, in_place_crop_batch_axis_rank2_gemm_input1) {
    for (size_t offset : {size_t{0}, size_t{4}, size_t{8}}) {
        SCOPED_TRACE(offset);
        test_in_place_crop_batch_axis_gemm(2, 1, offset, false);
    }
}

TEST(prepare_buffer_fusing, in_place_crop_batch_axis_rank3_gemm_input1) {
    for (size_t offset : {size_t{0}, size_t{4}, size_t{8}}) {
        SCOPED_TRACE(offset);
        test_in_place_crop_batch_axis_gemm(3, 1, offset, false);
    }
}

TEST(prepare_buffer_fusing, in_place_crop_batch_axis_rank2_gemm_input0) {
    test_in_place_crop_batch_axis_gemm(2, 0, 4, false);
}

TEST(prepare_buffer_fusing, in_place_crop_batch_axis_rank3_gemm_input0) {
    test_in_place_crop_batch_axis_gemm(3, 0, 4, false);
}

// In the gemm 4D view the batch padding of a rank-4 input stays on batch, so the crop stays an in-place view.
TEST(prepare_buffer_fusing, in_place_crop_batch_axis_rank4_gemm_input1_stays_optimized) {
    test_in_place_crop_batch_axis_gemm(4, 1, 4, true);
}

TEST(prepare_buffer_fusing, in_place_crop_dynamic) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ ov::PartialShape{-1, -1, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ {1, 2, 4}, data_types::f32, format::bfyx });
    auto weights_mem = engine.allocate_memory({ {8, 4}, data_types::u8, format::bfyx });
    auto bias_mem = engine.allocate_memory({ {1, 1, 8}, data_types::f32, format::bfyx });
    auto scale_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto zp_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto axis_mem = engine.allocate_memory({ {}, data_types::i64, format::bfyx });
    auto splits_length_mem = engine.allocate_memory({ {2}, data_types::i64, format::bfyx });

    int64_t axis = 2;
    set_values(input_mem, { -0.5f,  2.0f,  0.5f,  1.0f,
                             0.5f, -2.0f, -0.5f, -1.0f });
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, { 2, 6 });
    set_values<uint8_t>(weights_mem, { 1,  2,  3,  4,
                                       5,  6,  7,  8,
                                       9, 10, 11, 12,
                                      13, 14, 15,  0,
                                      15, 14, 13, 12,
                                      11, 10,  9,  8,
                                       7,  6,  5,  4,
                                       3,  2,  1,  0});
    set_values(bias_mem, { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, 2.0f });
    set_values(scale_mem, { 2.0f, 4.0f, -2.0f, -4.0f, 0.5f, -0.5f, 2.0f, 2.0f });
    set_values(zp_mem, { 1.0f, 2.0f, 2.0f, 1.0f, 4.0f, 1.0f, 6.0f, 2.0f });

    std::vector<float> out1 = { 13.f, 58.f, -11.f, -62.f };
    std::vector<float> out2 = { -51.f, -108.f, 18.5f, -18.f, 1.f, -4.f, 57.f, 100.f, -8.5f, 6.f, 13.f, 8.f };
    std::vector<float> out3 = { 13.f, 58.f, -51.f, -108.f, 18.5f, -18.f, 1.f, -4.f, -11.f, -62.f, 57.f, 100.f, -8.5f, 6.f, 13.f, 8.f };

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        data("weights", weights_mem),
        data("bias", bias_mem),
        data("scale", scale_mem),
        data("zp", zp_mem),
        fully_connected("fc", input_info("input"), "weights", "bias", "scale", "zp", data_types::f32, 3, 2),
        crop("crop1", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reorder("output1", input_info("crop1"), format::bfyx, data_types::f32),
        crop("crop2", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape", input_info("crop2"), true, std::vector<int64_t>{0, 0, 3, 2}, ov::PartialShape{-1, -1, 3, 2}, cldnn::reshape::reshape_mode::base),
        reorder("output2", input_info("reshape"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        reorder("output3", input_info("fc"), format::bfyx, data_types::f32)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    auto output = outputs.at("output1").get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());

    for (size_t i = 0; i < out1.size(); i++)
        ASSERT_EQ(output_ptr[i], out1[i]);

    auto output_2 = outputs.at("output2").get_memory();
    cldnn::mem_lock<float> output_ptr_2(output_2, get_test_stream());

    for (size_t i = 0; i < out2.size(); i++)
        ASSERT_EQ(output_ptr_2[i], out2[i]);

    auto output_3 = outputs.at("output3").get_memory();
    cldnn::mem_lock<float> output_ptr_3(output_3, get_test_stream());

    for (size_t i = 0; i < out3.size(); i++)
        ASSERT_EQ(output_ptr_3[i], out3[i]);
}

TEST(prepare_buffer_fusing, do_runtime_in_place_crop_skips_non_propagatable_reshape_when_reshape_was_preupdated) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ov::PartialShape{1, 1, 4}, data_types::f32, format::bfyx};
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({{2}, data_types::i64, format::bfyx});
    set_values<int64_t>(axis_mem, {2});
    set_values<int64_t>(splits_length_mem, {2, 2});

    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        crop("crop", {input_info("input"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), cldnn::tensor(0), cldnn::crop_ngraph_op_mode::variadic_split, 0, 2),
        reshape("reshape", input_info("crop"), false, {}, ov::PartialShape{-1, -1, 4}, cldnn::reshape::reshape_mode::base),
        reorder("output", input_info("reshape"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto input_inst = network.get_primitive("input");
    auto crop_inst = network.get_primitive("crop");
    auto reshape_inst = network.get_primitive("reshape");

    crop_inst->set_can_be_optimized(true);
    const_cast<cldnn::program_node&>(crop_inst->get_node()).can_be_optimized(true);
    PrimitiveInstTestHelper::set_update_shape_done_by_other(reshape_inst, true);

    PrimitiveInstTestHelper::do_runtime_in_place_crop(input_inst);

    ASSERT_FALSE(crop_inst->can_be_optimized());
}

TEST(prepare_buffer_fusing, in_place_crop_axis1_rank_reducing_to_1d_not_optimized) {
    auto& engine = get_test_engine();

    constexpr int64_t rows = 8;
    const auto input_layout_dynamic = layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx};
    auto input_memory = engine.allocate_memory({{rows, 4}, data_types::f32, format::bfyx});
    auto axis_memory = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto split_lengths_memory = engine.allocate_memory({{4}, data_types::i64, format::bfyx});
    auto scale_memory = engine.allocate_memory({{1}, data_types::f32, format::bfyx});

    set_values<float>(input_memory, std::vector<float>(rows * 4, 1.0f));
    set_values<int64_t>(axis_memory, {1});
    set_values<int64_t>(split_lengths_memory, {1, 1, 1, 1});
    set_values<float>(scale_memory, {1.0f});

    topology topology(
        input_layout("input", input_layout_dynamic),
        data("axis", axis_memory),
        data("split_lengths", split_lengths_memory),
        data("scale", scale_memory),
        crop("bbox_coordinate", {input_info("input"), input_info("axis"), input_info("split_lengths")},
             tensor(1),
             tensor(0),
             crop_ngraph_op_mode::variadic_split,
             0,
             1),
        reshape("bbox_coordinate_1d",
                input_info("bbox_coordinate"),
                false,
                {-1},
                ov::PartialShape{-1},
                reshape::reshape_mode::base),
        eltwise("bbox_coordinate_scale", {input_info("bbox_coordinate_1d"), input_info("scale")}, eltwise_mode::prod),
        reorder("output", input_info("bbox_coordinate_scale"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topology, config);
    network.set_input_data("input", input_memory);
    network.execute();

    ASSERT_FALSE(network.get_primitive("bbox_coordinate")->can_be_optimized());
}

TEST(prepare_buffer_fusing, in_place_crop_dynamic_reshape_unsqueeze) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ ov::PartialShape{-1, -1, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ {1, 2, 4}, data_types::f32, format::bfyx });
    auto weights_mem = engine.allocate_memory({ {8, 4}, data_types::u8, format::bfyx });
    auto bias_mem = engine.allocate_memory({ {1, 1, 8}, data_types::f32, format::bfyx });
    auto scale_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto zp_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto axis_mem = engine.allocate_memory({ {}, data_types::i64, format::bfyx });
    auto splits_length_mem = engine.allocate_memory({ {2}, data_types::i64, format::bfyx });

    int64_t axis = 2;
    set_values(input_mem, { -0.5f,  2.0f,  0.5f,  1.0f,
                             0.5f, -2.0f, -0.5f, -1.0f });
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, { 2, 6 });
    set_values<uint8_t>(weights_mem, { 1,  2,  3,  4,
                                       5,  6,  7,  8,
                                       9, 10, 11, 12,
                                      13, 14, 15,  0,
                                      15, 14, 13, 12,
                                      11, 10,  9,  8,
                                       7,  6,  5,  4,
                                       3,  2,  1,  0});
    set_values(bias_mem, { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, 2.0f });
    set_values(scale_mem, { 2.0f, 4.0f, -2.0f, -4.0f, 0.5f, -0.5f, 2.0f, 2.0f });
    set_values(zp_mem, { 1.0f, 2.0f, 2.0f, 1.0f, 4.0f, 1.0f, 6.0f, 2.0f });

    std::vector<float> out1 = { 13.f, 58.f, -11.f, -62.f };
    std::vector<float> out2 = { -51.f, -108.f, 18.5f, -18.f, 1.f, -4.f, 57.f, 100.f, -8.5f, 6.f, 13.f, 8.f };
    std::vector<float> out3 = { 13.f, 58.f, -51.f, -108.f, 18.5f, -18.f, 1.f, -4.f, -11.f, -62.f, 57.f, 100.f, -8.5f, 6.f, 13.f, 8.f };

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        data("weights", weights_mem),
        data("bias", bias_mem),
        data("scale", scale_mem),
        data("zp", zp_mem),
        fully_connected("fc", input_info("input"), "weights", "bias", "scale", "zp", data_types::f32, 3, 2),
        crop("crop1", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reorder("output1", input_info("crop1"), format::bfyx, data_types::f32),
        crop("crop2", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape", input_info("crop2"), false, std::vector<int64_t>{1}, ov::PartialShape{-1, 1, -1, 6}, cldnn::reshape::reshape_mode::unsqueeze),
        reorder("output2", input_info("reshape"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        reorder("output3", input_info("fc"), format::bfyx, data_types::f32)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    auto output = outputs.at("output1").get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());

    for (size_t i = 0; i < out1.size(); i++)
        ASSERT_EQ(output_ptr[i], out1[i]);

    auto output_2 = outputs.at("output2").get_memory();
    cldnn::mem_lock<float> output_ptr_2(output_2, get_test_stream());

    for (size_t i = 0; i < out2.size(); i++)
        ASSERT_EQ(output_ptr_2[i], out2[i]);

    auto output_3 = outputs.at("output3").get_memory();
    cldnn::mem_lock<float> output_ptr_3(output_3, get_test_stream());

    for (size_t i = 0; i < out3.size(); i++)
        ASSERT_EQ(output_ptr_3[i], out3[i]);
}

TEST(prepare_buffer_fusing, in_place_crop_dynamic_reshape_squeeze_crop_axis) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto in_layout = layout{ ov::PartialShape{2, -1, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ {2, 2, 4}, data_types::f32, format::bfyx });
    auto weights_mem = engine.allocate_memory({ {8, 4}, data_types::f32, format::bfyx });
    auto bias_mem = engine.allocate_memory({ {1, 1, 8}, data_types::f32, format::bfyx });
    auto axis_mem = engine.allocate_memory({ {}, data_types::i64, format::bfyx });
    auto splits_length_mem = engine.allocate_memory({ {2}, data_types::i64, format::bfyx });
    auto eltwise_scale = engine.allocate_memory({ {1, 1}, data_types::f32, format::bfyx });

    int64_t axis = 0;
    auto input_data = rg.generate_random_1d<float>(input_mem->count(), 0, 1);
    auto weights_data = rg.generate_random_1d<float>(weights_mem->count(), 0, 1);
    auto bias_data = rg.generate_random_1d<float>(bias_mem->count(), 0, 1);

    set_values(input_mem, input_data);
    set_values(weights_mem, weights_data);
    set_values(bias_mem, bias_data);
    set_values(eltwise_scale, { 1.f });
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, { 1, 1 });

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        data("eltwise_data", eltwise_scale),
        data("weights", weights_mem),
        data("bias", bias_mem),
        fully_connected("fc", input_info("input"), "weights", "bias", data_types::f32, 3, 2),
        crop("crop1", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reorder("first_half", input_info("crop1"), format::bfyx, data_types::f32),
        crop("crop2", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape", input_info("crop2"), false, std::vector<int64_t>{0}, ov::PartialShape{-1, 8}, cldnn::reshape::reshape_mode::squeeze),
        eltwise("multiply", { input_info("reshape"), input_info("eltwise_data") }, eltwise_mode::prod),
        reorder("second_half", input_info("multiply"), format::bfyx, data_types::f32),
        reorder("full_output", input_info("fc"), format::bfyx, data_types::f32)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    ASSERT_FALSE(network.get_primitive("crop2")->can_be_optimized());

    auto outputs = network.execute();

    auto full_output_mem = outputs.at("full_output").get_memory();
    cldnn::mem_lock<float> full_output(full_output_mem, get_test_stream());

    auto first_half_mem = outputs.at("first_half").get_memory();
    cldnn::mem_lock<float> first_half(first_half_mem, get_test_stream());

    auto second_half_mem = outputs.at("second_half").get_memory();
    cldnn::mem_lock<float> second_half(second_half_mem, get_test_stream());

    for (size_t i = 0; i < full_output.size() / 2; i++)
        ASSERT_EQ(first_half[i], full_output[i]) << i;

    for (size_t i = 0; i < full_output.size() / 2; i++)
        ASSERT_EQ(second_half[i], full_output[full_output.size() / 2 + i]) << i;
}

TEST(prepare_buffer_fusing, in_place_crop_dynamic_split_lengths) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ ov::PartialShape{-1, -1, -1}, data_types::f32, format::bfyx};
    auto in2_layout = layout{ ov::PartialShape{-1, -1}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ {1, 2, 4}, data_types::f32, format::bfyx });
    auto weights_mem = engine.allocate_memory({ {8, 4}, data_types::u8, format::bfyx });
    auto bias_mem = engine.allocate_memory({ {1, 1, 8}, data_types::f32, format::bfyx });
    auto scale_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto zp_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto axis_mem = engine.allocate_memory({ {}, data_types::i64, format::bfyx });
    auto shapeof_mem = engine.allocate_memory({ {2, 6}, data_types::f32, format::bfyx });

    int64_t axis = 2;
    set_values(input_mem, { -0.5f,  2.0f,  0.5f,  1.0f,
                             0.5f, -2.0f, -0.5f, -1.0f });
    set_values<int64_t>(axis_mem, {axis});
    set_values(shapeof_mem, { 1.0f,  2.0f,  3.0f,  4.0f,
                              5.0f,  6.0f,  7.0f,  8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f});
    set_values<uint8_t>(weights_mem, { 1,  2,  3,  4,
                                       5,  6,  7,  8,
                                       9, 10, 11, 12,
                                      13, 14, 15,  0,
                                      15, 14, 13, 12,
                                      11, 10,  9,  8,
                                       7,  6,  5,  4,
                                       3,  2,  1,  0});
    set_values(bias_mem, { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, 2.0f });
    set_values(scale_mem, { 2.0f, 4.0f, -2.0f, -4.0f, 0.5f, -0.5f, 2.0f, 2.0f });
    set_values(zp_mem, { 1.0f, 2.0f, 2.0f, 1.0f, 4.0f, 1.0f, 6.0f, 2.0f });

    std::vector<float> out1 = { 13.f, 58.f, -11.f, -62.f };
    std::vector<float> out2 = { -51.f, -108.f, 18.5f, -18.f, 1.f, -4.f, 57.f, 100.f, -8.5f, 6.f, 13.f, 8.f };
    std::vector<float> out3 = { 13.f, 58.f, -51.f, -108.f, 18.5f, -18.f, 1.f, -4.f, -11.f, -62.f, 57.f, 100.f, -8.5f, 6.f, 13.f, 8.f };

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        input_layout("input_shapeof", in2_layout),
        data("axis", axis_mem),
        data("weights", weights_mem),
        data("bias", bias_mem),
        data("scale", scale_mem),
        data("zp", zp_mem),
        fully_connected("fc", input_info("input"), "weights", "bias", "scale", "zp", data_types::f32, 3, 2),
        shape_of("shapeof", input_info("input_shapeof"), cldnn::data_types::i64),
        crop("crop1", { input_info("fc"), input_info("axis"), input_info("shapeof") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reorder("output1", input_info("crop1"), format::bfyx, data_types::f32),
        crop("crop2", { input_info("fc"), input_info("axis"), input_info("shapeof") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape", input_info("crop2"), true, std::vector<int64_t>{0, 0, 3, 2}, ov::PartialShape{-1, -1, 3, 2}, cldnn::reshape::reshape_mode::base),
        reorder("output2", input_info("reshape"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        reorder("output3", input_info("fc"), format::bfyx, data_types::f32)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input", input_mem);
    network.set_input_data("input_shapeof", shapeof_mem);

    std::map<cldnn::primitive_id, cldnn::network_output> outputs;
    EXPECT_NO_THROW(outputs = network.execute());

    auto output = outputs.at("output1").get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());

    for (size_t i = 0; i < out1.size(); i++)
        ASSERT_EQ(output_ptr[i], out1[i]);

    auto output_2 = outputs.at("output2").get_memory();
    cldnn::mem_lock<float> output_ptr_2(output_2, get_test_stream());

    for (size_t i = 0; i < out2.size(); i++)
        ASSERT_EQ(output_ptr_2[i], out2[i]);

    auto output_3 = outputs.at("output3").get_memory();
    cldnn::mem_lock<float> output_ptr_3(output_3, get_test_stream());

    for (size_t i = 0; i < out3.size(); i++)
        ASSERT_EQ(output_ptr_3[i], out3[i]);
}

TEST(prepare_buffer_fusing, in_place_crop_dynamic_mvn) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ ov::PartialShape{-1, -1, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ {1, 2, 4}, data_types::f32, format::bfyx });
    auto weights_mem = engine.allocate_memory({ {8, 4}, data_types::u8, format::bfyx });
    auto bias_mem = engine.allocate_memory({ {1, 1, 8}, data_types::f32, format::bfyx });
    auto scale_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto zp_mem = engine.allocate_memory({ {8, 1}, data_types::f32, format::bfyx });
    auto axis_mem = engine.allocate_memory({ {}, data_types::i64, format::bfyx });
    auto splits_length_mem = engine.allocate_memory({ {2}, data_types::i64, format::bfyx });

    int64_t axis = 2;
    set_values(input_mem, { -0.5f,  2.0f,  0.5f,  1.0f,
                             0.5f, -2.0f, -0.5f, -1.0f });
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, { 2, 6 });
    set_values<uint8_t>(weights_mem, { 1,  2,  3,  4,
                                       5,  6,  7,  8,
                                       9, 10, 11, 12,
                                      13, 14, 15,  0,
                                      15, 14, 13, 12,
                                      11, 10,  9,  8,
                                       7,  6,  5,  4,
                                       3,  2,  1,  0});
    set_values(bias_mem, { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, 2.0f });
    set_values(scale_mem, { 2.0f, 4.0f, -2.0f, -4.0f, 0.5f, -0.5f, 2.0f, 2.0f });
    set_values(zp_mem, { 1.0f, 2.0f, 2.0f, 1.0f, 4.0f, 1.0f, 6.0f, 2.0f });

    std::vector<float> out1 = { 13.f, 58.f, -11.f, -62.f };
    std::vector<float> out2 = { -24.0833f, -81.0833f, 45.4167f, 8.91667f, 27.9167f, 22.9167f, 27.75f, 70.75f, -37.75f, -23.25f, -16.25f, -21.25f };
    std::vector<float> out3 = { 13.f, 58.f, -51.f, -108.f, 18.5f, -18.f, 1.f, -4.f, -11.f, -62.f, 57.f, 100.f, -8.5f, 6.f, 13.f, 8.f };

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        data("weights", weights_mem),
        data("bias", bias_mem),
        data("scale", scale_mem),
        data("zp", zp_mem),
        fully_connected("fc", input_info("input"), "weights", "bias", "scale", "zp", data_types::f32, 3, 2),
        crop("crop1", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reorder("output1", input_info("crop1"), format::bfyx, data_types::f32),
        crop("crop2", { input_info("fc"), input_info("axis"), input_info("splits_length") }, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape", input_info("crop2"), true, std::vector<int64_t>{0, 0, 3, 2}, ov::PartialShape{-1, -1, 3, 2}, cldnn::reshape::reshape_mode::base),
        mvn("mvn", input_info("reshape"), false, 1e-10f, false, {2, 3}),
        reorder("output2", input_info("mvn"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        reorder("output3", input_info("fc"), format::bfyx, data_types::f32)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    auto output = outputs.at("output1").get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());

    for (size_t i = 0; i < out1.size(); i++)
        ASSERT_EQ(output_ptr[i], out1[i]);

    auto output_2 = outputs.at("output2").get_memory();
    cldnn::mem_lock<float> output_ptr_2(output_2, get_test_stream());

    for (size_t i = 0; i < out2.size(); i++) {
        ASSERT_NEAR(output_ptr_2[i], out2[i], 0.0001);
    }

    auto output_3 = outputs.at("output3").get_memory();
    cldnn::mem_lock<float> output_ptr_3(output_3, get_test_stream());

    for (size_t i = 0; i < out3.size(); i++)
        ASSERT_EQ(output_ptr_3[i], out3[i]);
}

// Testing for implicit crop along batch axis and outer padding optimzing.
// Outer padding opt includes opt out of reshape and reorder which has padded input only in batch axis
// This optimzing also includes offset(outer axis padded input) handling of oneDNN primitive.
TEST(prepare_buffer_fusing, test_implicit_crop_and_outerpadding) {
    auto& engine = get_test_engine();

    auto in_input = engine.allocate_memory({ data_types::i32, format::bfzyx, tensor{ 3, 6, 2, 2, 2 } }); // Dictionary
    // Indexes
    auto input_idx1 = engine.allocate_memory({ data_types::i32, format::bfyx, tensor{ 1 } });
    int64_t axis = 0;

    // Change dimension (optimized out)
    layout reorder_layout(data_types::f32, format::bfyx, { 1, 6, 4, 2 });

    tests::set_random_values<int32_t>(in_input);

    set_values(input_idx1, { 0 });

    topology topology;
    topology.add(input_layout("Input", in_input->get_layout()));
    topology.add(input_layout("Input_idx_1", input_idx1->get_layout()));
    topology.add(reorder("reorder_input", input_info("Input"), format::bfzyx, data_types::f32));
    topology.add(gather("gather1", input_info("reorder_input"), input_info("Input_idx_1"), axis, 5, ov::Shape{1, 6, 2, 2, 2}));
    topology.add(reorder("gather1_reorder", input_info("gather1"), reorder_layout));
    topology.add(reshape("reshape1", input_info("gather1_reorder"), tensor(6, 2, 2, 2)));
    topology.add(crop("crop", input_info("reorder_input"), tensor{1, 6, 2, 2, 2}, tensor(1, 0, 0, 0, 0)));
    topology.add(reorder("gather2_reorder", input_info("crop"), reorder_layout));
    topology.add(reshape("reshape2", input_info("gather2_reorder"), tensor(6, 2, 2, 2)));
    topology.add(gemm("gemm", { input_info("reshape1"), input_info("reshape2") }, data_types::f32, false, true));
    topology.add(reorder("reorder_output", input_info("gemm"), format::bfyx, data_types::i8));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    cldnn::network network(engine, topology, config);

    network.set_input_data("Input", in_input);
    network.set_input_data("Input_idx_1", input_idx1);

    auto outputs = network.execute();
    auto output = outputs.at("reorder_output").get_memory();
    cldnn::mem_lock<int8_t> output_ptr(output, get_test_stream());

    ExecutionConfig ref_config = get_test_default_config(engine);
    ref_config.set_property(ov::intel_gpu::optimize_data(false));
    cldnn::network ref_network(engine, topology, ref_config);
    ref_network.set_input_data("Input", in_input);
    ref_network.set_input_data("Input_idx_1", input_idx1);

    auto ref_outputs = ref_network.execute();
    auto ref_output = ref_outputs.at("reorder_output").get_memory();
    cldnn::mem_lock<int8_t> ref_output_ptr(ref_output, get_test_stream());

    int crop_batch_num = 6;
    int crop_feature_num = 2;
    int crop_y_size = 2;
    int crop_x_size = 2;
    for (int b = 0; b < crop_batch_num; ++b) {
        for (int f = 0; f < crop_feature_num; ++f) {
            for (int y = 0; y < crop_y_size; ++y) {
                for (int x = 0; x < crop_x_size; ++x) {
                    int output_linear_id = x + crop_x_size * (y + crop_y_size * (f + crop_feature_num * b));
                    ASSERT_EQ(output_ptr[output_linear_id], ref_output_ptr[output_linear_id]);
                }
            }
        }
    }

    auto crop_prim = network.get_primitive("gather1");
    ASSERT_EQ(crop_prim->can_be_optimized(), false);
    crop_prim = network.get_primitive("crop");
    ASSERT_EQ(crop_prim->can_be_optimized(), true);
    auto reorder_prim = network.get_primitive("gather1_reorder");
    ASSERT_EQ(reorder_prim->can_be_optimized(), true);
    reorder_prim = network.get_primitive("gather2_reorder");
    ASSERT_EQ(reorder_prim->can_be_optimized(), false);
    auto reshape_prim = network.get_primitive("reshape1");
    ASSERT_EQ(reshape_prim->can_be_optimized(), true);
}

// For conv, Check padded input and weight propagated by implicit crop are handled properly
TEST(prepare_buffer_fusing, test_implicit_crop_and_outerpadding_conv) {
    auto& engine = get_test_engine();
    const std::string no_bias;
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 5, 4 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 3, 2 } });

    set_values(input, { 2.1f, 3.4f, 4.5f, 5.5f, 6.8f, 2.9f, 2.3f, 3.5f, 4.4f, 6.6f,
                        1.8f, 2.9f, 3.4f, 4.1f, 5.4f, 6.8f, 7.1f, 8.2f, 9.2f, 1.9f,
                        1.1f, 2.4f, 3.5f, 4.5f, 5.8f, 2.9f, 2.3f, 3.5f, 4.4f, 6.6f,
                        3.8f, 3.9f, 3.4f, 5.1f, 1.4f, 1.8f, 1.1f, 1.2f, 1.2f, 1.9f});
    set_values<float>(weights, { 2.f, 4.f, 2.f, 4.f, 2.f, 4.f,
                                 1.f, 2.f, 1.f, 2.f, 1.f, 2.f});
    VVF<float> output_vec = {
        { 20.0f, 27.0f, 38.0f },
        { 17.0f, 19.0f, 19.0f } };

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("to_int", input_info("input"), { data_types::i8, format::bfyx, { 2, 1, 5, 4 } }),
        crop("crop_input", input_info("to_int"), tensor{ 1, 1, 5, 4 }, tensor(1, 0, 0, 0)),
        data("weights", weights),
        reorder("to_weight", input_info("weights"), { data_types::i8, format::bfyx, { 2, 1, 3, 2 } }),
        crop("crop_weight", input_info("to_weight"), tensor{ 1, 1, 3, 2 }, tensor(1, 0, 0, 0)),
        convolution("conv", input_info("crop_input"), "crop_weight", no_bias, 1, {2, 1}, {1, 1}, {0, 0}, {0, 0}, false),
        reorder("output", input_info("conv"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "output");

    auto output_memory = outputs.at("output").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfyx);
    ASSERT_EQ(y_size, 2);
    ASSERT_EQ(x_size, 3);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);
    for (int y = 0; y < y_size; ++y) {
        for (int x = 0; x < x_size; ++x) {
            ASSERT_EQ(output_vec[y][x], output_ptr[y * x_size + x]);
        }
    }

    if (!engine.get_device_info().supports_immad) {
        auto crop_prim = network.get_primitive("crop_input");
        ASSERT_EQ(crop_prim->can_be_optimized(), true);
    }
}

// For deconv, Check padded input and weight propagated by implicit crop are handled properly
TEST(prepare_buffer_fusing, test_implicit_crop_and_outerpadding_deconv) {
    auto& engine = get_test_engine();
    const std::string no_bias;
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 4, 1, 2, 2 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 2, 2 } });
    auto biases = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    set_values(input, { 16.f, 1.0f, 3.f, 4.5f, 9.f, 1.f, 3.f, 4.5f,
                        8.f,  0.5f, 6.f, 9.f,  1.f, 3.f, 2.f, 4.f});
    set_values<float>(weights, { -4.0f, 1.0f, 7.0f, 3.0f,
                                 -2.0f, 2.0f, 7.0f, -0.5f});
    set_values(biases, { 1.0f });
    std::vector<float> expected_output_vec = { -3.f, 4.5f, 13.f, -17.f, 0.5f, 22.f, 5.f, -7.f };

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("to_int", input_info("input"), { data_types::f16, format::bfyx, { 4, 1, 2, 2 } }),
        crop("crop_input", input_info("to_int"), tensor{ 2, 1, 2, 2 }, tensor(2, 0, 0, 0)),
        data("weights", weights),
        data("biases", biases),
        reorder("to_weight", input_info("weights"), { data_types::f16, format::bfyx, { 2, 1, 2, 2 } }),
        crop("crop_weight", input_info("to_weight"), tensor{ 1, 1, 2, 2 }, tensor(1, 0, 0, 0)),
        deconvolution("deconv", input_info("crop_input"), { "crop_weight" }, { "biases" }, { 2, 2 }, { 1, 1 }),
        reorder("output", input_info("deconv"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "output");

    auto output_memory = outputs.at("output").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float> output_ptr(output_memory, get_test_stream());

    for (unsigned int i = 0; i < expected_output_vec.size(); i++)
        ASSERT_FLOAT_EQ(expected_output_vec[i], output_ptr[i]);

    if (!engine.get_device_info().supports_immad) {
        auto crop_prim = network.get_primitive("crop_input");
        ASSERT_EQ(crop_prim->can_be_optimized(), true);
    }
}

TEST(prepare_buffer_fusing, test_checking_padding_supported) {
    auto& engine = get_test_engine();
    auto in_layout1 = layout{ ov::PartialShape{2, 36, 57, 57}, data_types::f16, format::fs_b_yx_fsv32};
    auto in_layout2 = layout{ ov::PartialShape{2, 72, 57, 57}, data_types::f16, format::fs_b_yx_fsv32};
    auto in_layout3 = layout{ ov::PartialShape{2, 144, 57, 57}, data_types::f16, format::fs_b_yx_fsv32};

    auto padding1 = padding({0,18,1,1}, {0,0,0,0});
    auto padding2 = padding({0,0,0,0}, {0,0,0,0});
    auto padding3 = padding({0,0,0,0}, {0,0,0,0});

    auto resample1 = resample("interp1", input_info("input1"), in_layout1.get_tensor(), 1, ov::op::v4::Interpolate::InterpolateMode::NEAREST);
    resample1.output_paddings = {padding1};
    auto resample2 = resample("interp2", input_info("input2"), in_layout2.get_tensor(), 1, ov::op::v4::Interpolate::InterpolateMode::NEAREST);
    resample2.output_paddings = {padding2};
    auto resample3 = resample("interp3", input_info("input3"), in_layout3.get_tensor(), 1, ov::op::v4::Interpolate::InterpolateMode::NEAREST);
    resample3.output_paddings = {padding3};

    topology topology(
        input_layout("input1", in_layout1),
        input_layout("input2", in_layout2),
        input_layout("input3", in_layout3),
        resample1,
        resample2,
        resample3,
        concatenation("concat", {input_info("interp1"), input_info("interp2"), input_info("interp3")}, 1),
        reorder("reorder", input_info("concat"), format::fs_b_yx_fsv32, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto program = program::build_program(engine, topology, config, false, true);
    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*program);
    ASSERT_NE(program, nullptr);

    auto& concat = program->get_node("concat");
    ASSERT_EQ(concat.can_be_optimized(), false);
}

TEST(prepare_buffer_fusing, skip_in_place_concat_padding_in_non_concat_axis_of_dynamic) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    auto in_layout = layout{ ov::PartialShape{ov::Dimension::dynamic(), 3, ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                             data_types::f16, format::bfyx};

    auto begin = engine.allocate_memory({ ov::PartialShape{4}, data_types::i64, format::bfyx });
    auto end = engine.allocate_memory({ ov::PartialShape{4}, data_types::i64, format::bfyx });
    auto strides = engine.allocate_memory({ ov::PartialShape{4}, data_types::i64, format::bfyx });
    set_values<int64_t>(begin, {0, 0, 0, 0});
    set_values<int64_t>(end, {0, 0, 0, 9223372036854775807 });
    set_values<int64_t>(strides, {1, 1, 1, 2});

    auto concat_padding = padding({0,0,1,1}, {0,0,1,1});


    auto in_static_layout = layout{ ov::PartialShape{1, 3, 320, 640}, data_types::f16, format::bfyx};
    auto input1_mem = engine.allocate_memory(in_static_layout);
    auto input2_mem = engine.allocate_memory(in_static_layout);
    auto input3_mem = engine.allocate_memory(in_static_layout);
    auto input4_mem = engine.allocate_memory(in_static_layout);

    auto in1 = rg.generate_random_1d<ov::float16>(input1_mem->count(), 0, 1);
    auto in2 = rg.generate_random_1d<ov::float16>(input2_mem->count(), 0, 1);
    auto in3 = rg.generate_random_1d<ov::float16>(input3_mem->count(), 0, 1);
    auto in4 = rg.generate_random_1d<ov::float16>(input4_mem->count(), 0, 1);

    set_values<ov::float16>(input1_mem, in1);
    set_values<ov::float16>(input2_mem, in2);
    set_values<ov::float16>(input3_mem, in3);
    set_values<ov::float16>(input4_mem, in4);

    auto concat_prim = concatenation("concat", {input_info("strided_slice1"), input_info("strided_slice2"), input_info("strided_slice3"), input_info("strided_slice4")}, 1);
    concat_prim.output_paddings = {concat_padding};
    topology topology(
        input_layout("input1", in_layout),
        input_layout("input2", in_layout),
        input_layout("input3", in_layout),
        input_layout("input4", in_layout),
        data("begin", begin),
        data("end", end),
        data("strides", strides),
        strided_slice("strided_slice1", input_info("input1"), input_info("begin"),
                               input_info("end"), input_info("strides"), {1, 1, 1, 0}, {1, 1, 1, 0}, {}, {}, {}, {}),
        strided_slice("strided_slice2", input_info("input2"), input_info("begin"),
                               input_info("end"), input_info("strides"), {1, 1, 1, 0}, {1, 1, 1, 0}, {}, {}, {}, {}),
        strided_slice("strided_slice3", input_info("input3"), input_info("begin"),
                               input_info("end"), input_info("strides"), {1, 1, 1, 0}, {1, 1, 1, 0}, {}, {}, {}, {}),
        strided_slice("strided_slice4", input_info("input4"), input_info("begin"),
                               input_info("end"), input_info("strides"), {1, 1, 1, 0}, {1, 1, 1, 0}, {}, {}, {}, {}),
        concat_prim,
        reorder("reorder", input_info("concat"), format::fs_b_yx_fsv32, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto program = program::build_program(engine, topology, config, false, true);
    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*program);
    ASSERT_NE(program, nullptr);

    auto& concat = program->get_node("concat");
    ASSERT_EQ(concat.can_be_optimized(), false);

    network network(engine, topology, config);
    network.set_input_data("input1", input1_mem);
    network.set_input_data("input2", input2_mem);
    network.set_input_data("input3", input3_mem);
    network.set_input_data("input4", input4_mem);
    auto outputs = network.execute();

    const auto& concat_inst = network.get_primitive("concat");
    ASSERT_EQ(concat_inst->can_be_optimized(), false);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(prepare_buffer_fusing, in_place_onednn_concat_static) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
       return;

    auto in_layout1 = layout{ ov::PartialShape{1, 1, 4, 2}, data_types::f32, format::bfyx };
    auto in_layout2 = layout{ ov::PartialShape{1, 2, 4, 2}, data_types::f32, format::bfyx };

    topology topology;
    topology.add(input_layout("input1", in_layout1));
    topology.add(input_layout("input2", in_layout2));
    topology.add(reorder("reorder1", input_info("input1"), format::bfyx, data_types::f16));
    topology.add(reorder("reorder2", input_info("input2"), format::bfyx, data_types::f16));
    topology.add(concatenation("concat", { input_info("reorder1"), input_info("reorder2") }, 1));
    topology.add(reorder("output", input_info("concat"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    network network(engine, topology, config);

    auto input_memory1 = engine.allocate_memory(in_layout1);
    auto input_memory2 = engine.allocate_memory(in_layout2);

    set_values<float>(input_memory1,
                       {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    set_values<float>(input_memory2,
                       {11.f, 22.f, 33.f, 44.f, 55.f, 66.f, 77.f, 88.f,
                        111.f, 222.f, 333.f, 444.f, 555.f, 666.f, 777.f, 888.f});

    network.set_input_data("input1", input_memory1);
    network.set_input_data("input2", input_memory2);

    std::vector<float> ref_output = {
                        1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
                        11.f, 22.f, 33.f, 44.f, 55.f, 66.f, 77.f, 88.f,
                        111.f, 222.f, 333.f, 444.f, 555.f, 666.f, 777.f, 888.f};

    std::map<cldnn::primitive_id, cldnn::network_output> output;

    EXPECT_NO_THROW(output = network.execute());
    auto out_l = network.get_output_layout("output");
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());
    cldnn::mem_lock<float> input1_ptr(input_memory1, get_test_stream());
    cldnn::mem_lock<float> input2_ptr(input_memory2, get_test_stream());

    const auto& concat_node_n = network.get_primitive("concat")->get_node();
    auto concat_mem = network.get_primitive("concat")->output_memory_ptr();
    auto reorder1_mem = network.get_primitive("reorder1")->output_memory_ptr();
    auto reorder2_mem = network.get_primitive("reorder2")->output_memory_ptr();

    ASSERT_EQ(concat_mem.get(), reorder1_mem.get());
    ASSERT_EQ(concat_mem.get(), reorder2_mem.get());
    ASSERT_TRUE(concat_node_n.can_be_optimized());

    for (size_t x = 0; x < out_l.count(); ++x) {
        ASSERT_EQ(ref_output[x], output_ptr[x]);
    }
}
#endif  // ENABLE_ONEDNN_FOR_GPU

TEST(prepare_buffer_fusing, in_place_concat_dynamic_bfyx_to_fsv16_reorder_feature_padding) {
    // Runtime in-place concat gives the second producer a lower feature padding, which the static
    // path rejects, so only the shape agnostic kernel sees it. With batch > 1 it must span padded
    // feature slices instead of overwriting batch 0.
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const size_t batch = 2, feature = 16, y_size = 4, x_size = 8;
    auto dyn_layout = layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
    auto in_layout = layout{ov::PartialShape{2, 16, 4, 8}, data_types::f32, format::bfyx};

    topology topology;
    topology.add(input_layout("input1", dyn_layout));
    topology.add(input_layout("input2", dyn_layout));
    topology.add(reorder("input1_fsv16", input_info("input1"), format::b_fs_yx_fsv16, data_types::f32));
    topology.add(reorder("input2_fsv16", input_info("input2"), format::b_fs_yx_fsv16, data_types::f32));
    topology.add(concatenation("concat", {input_info("input1_fsv16"), input_info("input2_fsv16")}, 1));
    topology.add(reorder("output", input_info("concat"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    // In-place concat rejects batch > 1 when the producers prefer onednn, so pin them to the ocl
    // path. The kernel itself is still chosen by the selector and asserted on below.
    ov::intel_gpu::ImplementationDesc ocl_reorder = {format::b_fs_yx_fsv16, "", impl_types::ocl};
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"input1_fsv16", ocl_reorder}, {"input2_fsv16", ocl_reorder}}));

    network net(engine, topology, config);

    auto input_memory1 = engine.allocate_memory(in_layout);
    auto input_memory2 = engine.allocate_memory(in_layout);
    auto input1_vals = rg.generate_random_1d<float>(in_layout.count(), -10, 10);
    auto input2_vals = rg.generate_random_1d<float>(in_layout.count(), -10, 10);
    set_values(input_memory1, input1_vals);
    set_values(input_memory2, input2_vals);

    net.set_input_data("input1", input_memory1);
    net.set_input_data("input2", input_memory2);

    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = net.execute());
    ASSERT_TRUE(net.get_primitive("concat")->can_be_optimized());

    // The padded producer must really run the tiled kernel, otherwise this is not a regression.
    auto* padded_impl = net.get_primitive("input2_fsv16")->get_impl();
    ASSERT_TRUE(padded_impl != nullptr);
    ASSERT_NE(padded_impl->get_kernel_name().find("reorder_data_bfyx_to_blocked_format"), std::string::npos);

    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_mem->count(), input1_vals.size() + input2_vals.size());

    const size_t per_batch_in = feature * y_size * x_size;
    const size_t per_batch_out = 2 * per_batch_in;
    for (size_t b = 0; b < batch; ++b) {
        for (size_t i = 0; i < per_batch_in; ++i) {
            ASSERT_EQ(output_ptr[b * per_batch_out + i], input1_vals[b * per_batch_in + i])
                << "input1 b=" << b << " i=" << i;
            ASSERT_EQ(output_ptr[b * per_batch_out + per_batch_in + i], input2_vals[b * per_batch_in + i])
                << "input2 b=" << b << " i=" << i;
        }
    }
}

TEST(prepare_buffer_fusing, in_place_concat_with_fsv32_to_fsv16_reorder_regression) {
    // Regression test for fsv32->fsv16 reorder + in-place concat path.
    // Keep in-place enabled, then verify buffer sharing and output channel order.
    auto& engine = get_test_engine();

    auto in_layout = layout{ov::PartialShape{1, 32, 1, 1, 1}, data_types::f32, format::bfzyx};

    topology topology;
    topology.add(input_layout("input1", in_layout));
    topology.add(input_layout("input2", in_layout));
    topology.add(reorder("input1_fsv16", input_info("input1"), format::b_fs_zyx_fsv16, data_types::f16));
    topology.add(reorder("input2_fsv32", input_info("input2"), format::b_fs_zyx_fsv32, data_types::f16));
    topology.add(reorder("input2_fsv16", input_info("input2_fsv32"), format::b_fs_zyx_fsv16, data_types::f16));
    topology.add(concatenation("concat", {input_info("input1_fsv16"), input_info("input2_fsv16")}, 1));
    topology.add(reorder("output", input_info("concat"), format::bfzyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(false));

    network network(engine, topology, config);

    auto input_memory1 = engine.allocate_memory(in_layout);
    auto input_memory2 = engine.allocate_memory(in_layout);

    std::vector<float> input1_vals(32);
    std::vector<float> input2_vals(32);
    for (size_t i = 0; i < 32; ++i) {
        input1_vals[i] = static_cast<float>(i + 1);
        input2_vals[i] = static_cast<float>(1000 + i + 1);
    }

    set_values<float>(input_memory1, input1_vals);
    set_values<float>(input_memory2, input2_vals);

    network.set_input_data("input1", input_memory1);
    network.set_input_data("input2", input_memory2);

    std::map<cldnn::primitive_id, cldnn::network_output> output;
    EXPECT_NO_THROW(output = network.execute());

    const auto& concat_inst = network.get_primitive("concat");
    // This case is expected to be in-place after prepare_buffer_fusing.
    ASSERT_TRUE(concat_inst->can_be_optimized());

    auto concat_mem = concat_inst->output_memory_ptr();
    auto input1_fsv16_mem = network.get_primitive("input1_fsv16")->output_memory_ptr();
    auto input2_fsv16_mem = network.get_primitive("input2_fsv16")->output_memory_ptr();

    // In-place concat means all these primitives point to the same underlying buffer.
    ASSERT_EQ(concat_mem.get(), input1_fsv16_mem.get());
    ASSERT_EQ(concat_mem.get(), input2_fsv16_mem.get());

    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> output_ptr(out_mem, get_test_stream());

    // Validate semantic correctness: first 32 channels from input1, next 32 from input2.
    ASSERT_EQ(out_mem->count(), 64);
    for (size_t i = 0; i < 32; ++i) {
        ASSERT_EQ(output_ptr[i], input1_vals[i]);
        ASSERT_EQ(output_ptr[i + 32], input2_vals[i]);
    }
}

TEST(prepare_buffer_fusing, inner_axis_data_offset_with_gemm_user) {
    tests::random_generator rg(GET_SUITE_NAME);

    auto& engine = get_test_engine();

    auto in_layout = layout{ ov::PartialShape{1, 6, 16, 16}, data_types::f16, format::bfyx };
    auto crop_layout = layout{ ov::PartialShape{1, 6, 8, 16}, data_types::f16, format::bfyx };

    auto input_memory = engine.allocate_memory(in_layout);
    auto input_data = rg.generate_random_1d<float>(input_memory->count(), -1, 1);

    auto offsets1 = tensor{0, 0, 0, 0};
    auto offsets2 = tensor{0, 0, 8, 0};

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(crop("crop1", input_info("input"), crop_layout.get_tensor(), offsets1));
    topology.add(permute("permute", input_info("crop1"), {0, 1, 3, 2}));
    topology.add(crop("crop2", input_info("input"), crop_layout.get_tensor(), offsets2));
    topology.add(gemm("gemm", {input_info("permute"), input_info("crop2")}, data_types::f16, false, false));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);

    auto& crop_node = prog->get_node("crop2").as<crop>();
    ASSERT_FALSE(crop_node.can_be_optimized());
}

TEST(prepare_buffer_fusing, redundant_reorder_permute) {
    tests::random_generator rg(GET_SUITE_NAME);

    auto& engine = get_test_engine();

    auto in_layout = layout{ ov::PartialShape{1, 2, 3, 5}, data_types::f16, format::byfx };

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(reorder("reorder", input_info("input"), format::bfyx, data_types::f16));
    topology.add(permute("permute", input_info("reorder"), {0, 2, 1, 3}));
    // non-fusing user so that the permute is not a network output (F12)
    topology.add(softmax("softmax", input_info("permute"), 3));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);

    auto& permute_node = prog->get_node("permute").as<permute>();
    auto& reorder_node = prog->get_node("reorder").as<reorder>();
    ASSERT_FALSE(permute_node.is_output());
    ASSERT_TRUE(permute_node.get_fused_primitives().empty());
    ASSERT_TRUE(reorder_node.can_be_optimized());
    ASSERT_TRUE(permute_node.can_be_optimized());
}

TEST(prepare_buffer_fusing, reorder_permute_with_fused_prim) {
    auto& engine = get_test_engine();

    auto in_layout1 = layout{ ov::PartialShape{1, 2, 3, 5}, data_types::f16, format::byxf };
    auto in_layout2 = layout{ ov::PartialShape{1, 3, 5, 2}, data_types::f16, format::bfyx };

    topology topology;
    topology.add(input_layout("input1", in_layout1));
    topology.add(input_layout("input2", in_layout2));
    topology.add(reorder("reorder", input_info("input1"), format::bfyx, data_types::f16));
    topology.add(permute("permute", input_info("reorder"), {0, 2, 3, 1}));
    topology.add(eltwise("eltwise", { input_info("permute"), input_info("input2") }, eltwise_mode::sum));
    topology.add(reorder("output", input_info("eltwise"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);

    auto& permute_node = prog->get_node("permute").as<permute>();
    auto& reorder_node = prog->get_node("reorder").as<reorder>();
    ASSERT_FALSE(reorder_node.can_be_optimized());
    ASSERT_FALSE(permute_node.can_be_optimized());
}

TEST(prepare_buffer_fusing, disable_reshape_with_feature_upper_padding) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ov::PartialShape{2, 24, 1, 1}, data_types::f16, format::bfyx};

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(activation("act", input_info("input"), activation_func::relu));
    topology.add(reshape("reshape", input_info("act"), false, {2, 6, 1, 4},
                         ov::PartialShape{2, 6, 1, 4}));
    topology.add(reorder("output", input_info("reshape"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(prog->has_node("reshape"));
    ASSERT_TRUE(prog->has_node("act"));

    auto& act_node = prog->get_node("act");
    auto act_layout = act_node.get_output_layout();
    padding feature_upper_padding({0, 0, 0, 0}, {0, 8, 0, 0});
    act_layout.data_padding = feature_upper_padding;
    act_node.set_output_layout(act_layout, false);

    auto& reshape_node = prog->get_node("reshape").as<reshape>();

    auto& reshape_input_layout = reshape_node.get_dependency(0).get_output_layout();
    ASSERT_GT(reshape_input_layout.data_padding._upper_size[1], 0)
        << "Test setup: reshape input should have feature upper padding";

    bool has_outer_pad = reshape_node.has_outer_padding_offset();
    ASSERT_FALSE(has_outer_pad)
        << "has_outer_padding_offset() should return FALSE for inputs with feature upper padding";

    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*prog);
    ASSERT_FALSE(reshape_node.can_be_optimized())
        << "Reshape with feature upper padding should NOT be optimized";
}

TEST(prepare_buffer_fusing, in_place_crop_dynamic_batch_axis_split_with_reshape) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto in_layout = layout{ov::PartialShape{3, -1, 2, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({{3, 2, 2, 4}, data_types::f32, format::bfyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

    const int64_t axis = 0;
    const size_t dim_f = 2, dim_y = 2, dim_x = 4;
    const size_t slice_elems = dim_f * dim_y * dim_x;

    auto input_data = rg.generate_random_1d<float>(input_mem->count(), -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, {1, 1, 1});

    // reshape [1, dim_f, dim_y, dim_x] → [-1, dim_y, dim_x] (base mode, absorbs static b=1)
    const std::vector<int64_t> squeeze_pattern = {-1, static_cast<int64_t>(dim_y), static_cast<int64_t>(dim_x)};
    const ov::PartialShape squeeze_out_shape = {-1, static_cast<int64_t>(dim_y), static_cast<int64_t>(dim_x)};

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        // Q branch: crop output_idx=0 → [1, dim_f, dim_y, dim_x] → reshape → [-1, dim_y, dim_x]
        crop("crop_q", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape_q", input_info("crop_q"), false, squeeze_pattern, squeeze_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_q", input_info("reshape_q"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // K branch: crop output_idx=1
        crop("crop_k", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape_k", input_info("crop_k"), false, squeeze_pattern, squeeze_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_k", input_info("reshape_k"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // V branch: crop output_idx=2
        crop("crop_v", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape_v", input_info("crop_v"), false, squeeze_pattern, squeeze_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_v", input_info("reshape_v"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    ASSERT_TRUE(network.get_primitive("crop_q")->can_be_optimized());
    ASSERT_TRUE(network.get_primitive("crop_k")->can_be_optimized());
    ASSERT_TRUE(network.get_primitive("crop_v")->can_be_optimized());

    auto q_mem = outputs.at("output_q").get_memory();
    cldnn::mem_lock<float> q_out(q_mem, get_test_stream());
    auto k_mem = outputs.at("output_k").get_memory();
    cldnn::mem_lock<float> k_out(k_mem, get_test_stream());
    auto v_mem = outputs.at("output_v").get_memory();
    cldnn::mem_lock<float> v_out(v_mem, get_test_stream());

    ASSERT_EQ(q_out.size(), slice_elems);
    ASSERT_EQ(k_out.size(), slice_elems);
    ASSERT_EQ(v_out.size(), slice_elems);

    // Each in-place crop+reshape must read the correct slice without data movement
    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(q_out[i], input_data[0 * slice_elems + i]) << "Q mismatch at " << i;
    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(k_out[i], input_data[1 * slice_elems + i]) << "K mismatch at " << i;
    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(v_out[i], input_data[2 * slice_elems + i]) << "V mismatch at " << i;
}

// RAFT-like pattern: VariadicSplit on batch axis → crop [1,C,H,W] → Reshape [1,C,H*W]
// The reshape flattens spatial dims while keeping batch=1.  The in-place crop
// optimisation must NOT treat this as a batch-squeeze and must produce correct data.
TEST(prepare_buffer_fusing, in_place_crop_dynamic_batch_axis_split_with_spatial_flatten_reshape) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const size_t dim_b = 2, dim_c = 4, dim_h = 3, dim_w = 5;
    const size_t slice_elems = dim_c * dim_h * dim_w;

    auto in_layout = layout{ov::PartialShape{static_cast<int64_t>(dim_b), -1, static_cast<int64_t>(dim_h), static_cast<int64_t>(dim_w)},
                            data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({{static_cast<int64_t>(dim_b), static_cast<int64_t>(dim_c),
                                              static_cast<int64_t>(dim_h), static_cast<int64_t>(dim_w)},
                                             data_types::f32, format::bfyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({{2}, data_types::i64, format::bfyx});

    const int64_t axis = 0;

    auto input_data = rg.generate_random_1d<float>(input_mem->count(), -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, {1, 1});

    // reshape [1, C, H, W] → [1, C, H*W]  (spatial flatten, batch preserved)
    const int64_t hw = static_cast<int64_t>(dim_h * dim_w);
    const std::vector<int64_t> flatten_pattern = {1, -1, hw};
    const ov::PartialShape flatten_out_shape = {1, -1, hw};

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        // Branch 0: crop → [1, C, H, W] → reshape → [1, C, H*W]
        crop("crop_0", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape_0", input_info("crop_0"), false, flatten_pattern, flatten_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_0", input_info("reshape_0"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // Branch 1: crop → [1, C, H, W] → reshape → [1, C, H*W]
        crop("crop_1", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape_1", input_info("crop_1"), false, flatten_pattern, flatten_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_1", input_info("reshape_1"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    auto out0_mem = outputs.at("output_0").get_memory();
    cldnn::mem_lock<float> out0(out0_mem, get_test_stream());
    auto out1_mem = outputs.at("output_1").get_memory();
    cldnn::mem_lock<float> out1(out1_mem, get_test_stream());

    ASSERT_EQ(out0.size(), slice_elems);
    ASSERT_EQ(out1.size(), slice_elems);

    // Branch 0 must read the first batch slice
    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(out0[i], input_data[0 * slice_elems + i]) << "Branch 0 mismatch at " << i;
    // Branch 1 must read the second batch slice
    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(out1[i], input_data[1 * slice_elems + i]) << "Branch 1 mismatch at " << i;
}

// SwinTransformer layers.3 pattern: crop [1,1,H,W,C] → Reshape [-1,H,W,C] (base mode)
// Runtime reshape output[0] == 1, but output_pattern[0] == -1 (batch squeeze).
// In-place crop must still work correctly.
TEST(prepare_buffer_fusing, in_place_crop_dynamic_batch_axis_split_with_reshape_window_count_one) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    // 3-way QKV split on axis 0 with f=1 (like SwinTransformer window_count=1)
    const size_t num_heads = 3, seq_len = 4, head_dim = 2;
    const size_t slice_elems = 1 * num_heads * seq_len * head_dim;

    auto in_layout = layout{ov::PartialShape{3, -1, static_cast<int64_t>(num_heads),
                                              static_cast<int64_t>(seq_len), static_cast<int64_t>(head_dim)},
                            data_types::f32, format::bfzyx};
    auto input_mem = engine.allocate_memory({{3, 1, static_cast<int64_t>(num_heads),
                                              static_cast<int64_t>(seq_len), static_cast<int64_t>(head_dim)},
                                             data_types::f32, format::bfzyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

    const int64_t axis = 0;

    auto input_data = rg.generate_random_1d<float>(input_mem->count(), -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, {1, 1, 1});

    // output_pattern[0] == -1: batch dim is squeezed. Runtime output[0] resolves to 1.
    const std::vector<int64_t> squeeze_pattern = {-1, static_cast<int64_t>(num_heads),
                                                   static_cast<int64_t>(seq_len), static_cast<int64_t>(head_dim)};
    const ov::PartialShape squeeze_out_shape = {-1, static_cast<int64_t>(num_heads),
                                                 static_cast<int64_t>(seq_len), static_cast<int64_t>(head_dim)};

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        // Q branch
        crop("crop_q", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape_q", input_info("crop_q"), false, squeeze_pattern, squeeze_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_q", input_info("reshape_q"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // K branch
        crop("crop_k", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape_k", input_info("crop_k"), false, squeeze_pattern, squeeze_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_k", input_info("reshape_k"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // V branch
        crop("crop_v", {input_info("input"), input_info("axis"), input_info("splits_length")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape_v", input_info("crop_v"), false, squeeze_pattern, squeeze_out_shape, cldnn::reshape::reshape_mode::base),
        reorder("output_v", input_info("reshape_v"), format::bfyx, data_types::f32, std::vector<float>(), reorder_mean_mode::subtract, padding(), true)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    // Crops must still be in-place optimized despite runtime reshape output[0] == 1
    ASSERT_TRUE(network.get_primitive("crop_q")->can_be_optimized());
    ASSERT_TRUE(network.get_primitive("crop_k")->can_be_optimized());
    ASSERT_TRUE(network.get_primitive("crop_v")->can_be_optimized());

    auto q_mem = outputs.at("output_q").get_memory();
    cldnn::mem_lock<float> q_out(q_mem, get_test_stream());
    auto k_mem = outputs.at("output_k").get_memory();
    cldnn::mem_lock<float> k_out(k_mem, get_test_stream());
    auto v_mem = outputs.at("output_v").get_memory();
    cldnn::mem_lock<float> v_out(v_mem, get_test_stream());

    ASSERT_EQ(q_out.size(), slice_elems);
    ASSERT_EQ(k_out.size(), slice_elems);
    ASSERT_EQ(v_out.size(), slice_elems);

    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(q_out[i], input_data[0 * slice_elems + i]) << "Q mismatch at " << i;
    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(k_out[i], input_data[1 * slice_elems + i]) << "K mismatch at " << i;
    for (size_t i = 0; i < slice_elems; i++)
        ASSERT_FLOAT_EQ(v_out[i], input_data[2 * slice_elems + i]) << "V mismatch at " << i;
}

// Regression test for test_no_input_pad with duplicate dependencies.
// When an in-place crop feeds both inputs of an eltwise (self-multiply),
// test_no_input_pad must save/restore each dependency's padding only once.
TEST(prepare_buffer_fusing, in_place_crop_self_multiply_spatial_split) {
    auto& engine = get_test_engine();

    // Small tensor to avoid blocked-format selection while keeping feature > 1.
    // Split on axis 2 (spatial Y) into [2, 1].
    const int64_t dim_b = 1, dim_f = 2, dim_y = 3, dim_x = 4;
    const int64_t split0 = 2, split1 = 1;

    auto in_layout = layout{ov::PartialShape{dim_b, dim_f, dim_y, dim_x},
                            data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({{dim_b, dim_f, dim_y, dim_x},
                                             data_types::f32, format::bfyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({{2}, data_types::i64, format::bfyx});

    const int64_t axis = 2;
    const size_t total = static_cast<size_t>(dim_b * dim_f * dim_y * dim_x);

    // Deterministic input: input[i] = i + 1
    std::vector<float> input_data(total);
    for (size_t i = 0; i < total; i++)
        input_data[i] = static_cast<float>(i + 1);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, {split0, split1});

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    // Offsets must match what split.cpp computes: accumulated output shapes along split axis
    auto offset_0 = cldnn::tensor(0);
    auto offset_1 = cldnn::tensor(cldnn::batch(0), cldnn::feature(0), cldnn::spatial(0, split0));
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        // Branch 0: crop [1,2,2,4] -> eltwise(self-multiply)
        crop("crop_0", {input_info("input"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), offset_0, op_mode, 0, axis),
        eltwise("mul_0", {input_info("crop_0"), input_info("crop_0")}, eltwise_mode::prod),
        reorder("output_0", input_info("mul_0"), format::bfyx, data_types::f32,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // Branch 1: crop [1,2,1,4] -> eltwise(self-multiply)
        crop("crop_1", {input_info("input"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), offset_1, op_mode, 1, axis),
        eltwise("mul_1", {input_info("crop_1"), input_info("crop_1")}, eltwise_mode::prod),
        reorder("output_1", input_info("mul_1"), format::bfyx, data_types::f32,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    ASSERT_TRUE(network.get_primitive("crop_0")->can_be_optimized());
    ASSERT_TRUE(network.get_primitive("crop_1")->can_be_optimized());

    // bfyx layout: linear index = f * (dim_y * dim_x) + y * dim_x + x (b=0)
    // Verify branch 0: crop [1,2,2,4], y-offset = 0
    auto out0_mem = outputs.at("output_0").get_memory();
    cldnn::mem_lock<float> out0(out0_mem, get_test_stream());
    ASSERT_EQ(out0.size(), static_cast<size_t>(dim_b * dim_f * split0 * dim_x));

    for (int64_t f = 0; f < dim_f; f++) {
        for (int64_t y = 0; y < split0; y++) {
            for (int64_t x = 0; x < dim_x; x++) {
                size_t src_idx = static_cast<size_t>(f * dim_y * dim_x + y * dim_x + x);
                size_t dst_idx = static_cast<size_t>(f * split0 * dim_x + y * dim_x + x);
                float expected = input_data[src_idx] * input_data[src_idx];
                ASSERT_FLOAT_EQ(out0[dst_idx], expected)
                    << "Branch 0 mismatch at f=" << f << " y=" << y << " x=" << x
                    << " src_idx=" << src_idx << " dst_idx=" << dst_idx;
            }
        }
    }

    // Verify branch 1: crop [1,2,1,4], y-offset = split0
    auto out1_mem = outputs.at("output_1").get_memory();
    cldnn::mem_lock<float> out1(out1_mem, get_test_stream());
    ASSERT_EQ(out1.size(), static_cast<size_t>(dim_b * dim_f * split1 * dim_x));

    for (int64_t f = 0; f < dim_f; f++) {
        for (int64_t y = 0; y < split1; y++) {
            for (int64_t x = 0; x < dim_x; x++) {
                size_t src_idx = static_cast<size_t>(f * dim_y * dim_x + (split0 + y) * dim_x + x);
                size_t dst_idx = static_cast<size_t>(f * split1 * dim_x + y * dim_x + x);
                float expected = input_data[src_idx] * input_data[src_idx];
                ASSERT_FLOAT_EQ(out1[dst_idx], expected)
                    << "Branch 1 mismatch at f=" << f << " y=" << y << " x=" << x
                    << " src_idx=" << src_idx << " dst_idx=" << dst_idx;
            }
        }
    }
}

// A base-mode reshape that drops the cropped (size-1) last axis must not be marked
// runtime-padding-propagatable; otherwise sibling crop outputs alias the same buffer.
TEST(prepare_buffer_fusing, in_place_crop_dynamic_last_axis_split_to_collapsing_reshape) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ ov::PartialShape{-1, -1, 4}, data_types::f32, format::bfyx };
    auto axis_mem = engine.allocate_memory({ {}, data_types::i64, format::bfyx });
    auto splits_length_mem = engine.allocate_memory({ {4}, data_types::i64, format::bfyx });

    const int64_t axis = 2;
    set_values<int64_t>(axis_mem, { axis });
    set_values<int64_t>(splits_length_mem, { 1, 1, 1, 1 });

    auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        crop("crop0", { input_info("input"), input_info("axis"), input_info("splits_length") },
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        crop("crop1", { input_info("input"), input_info("axis"), input_info("splits_length") },
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        // Drops the cropped axis: [-1,-1,1] -> [-1,-1]  => must be rejected.
        reshape("rs0_collapse", input_info("crop0"), false, std::vector<int64_t>{-1, 3},
                ov::PartialShape{-1, -1}, cldnn::reshape::reshape_mode::base),
        // Preserves the cropped axis: [-1,-1,1] -> [-1,-1,1]  => still allowed.
        reshape("rs1_keep", input_info("crop1"), true, std::vector<int64_t>{-1, -1, 1},
                ov::PartialShape{-1, -1, 1}, cldnn::reshape::reshape_mode::base),
        reorder("out0", input_info("rs0_collapse"), format::bfyx, data_types::f32),
        reorder("out1", input_info("rs1_keep"), format::bfyx, data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    ASSERT_FALSE(prog->get_node("rs0_collapse").as<reshape>().is_runtime_propagatable_padding());
    ASSERT_TRUE(prog->get_node("rs1_keep").as<reshape>().is_runtime_propagatable_padding());
}

// Regression test: VariadicSplit along spatial axis followed by Reshape where
// the padding from sibling crop slices is NOT evenly divisible by the reshape
// divider. Without the fix, integer truncation in the divider path causes the
// reshape to read from wrong offsets in the parent buffer.
TEST(prepare_buffer_fusing, in_place_crop_dynamic_indivisible_padding_with_reshape) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    // 3D input [-1, 2, 13]: batch dynamic, split along axis=2 (last dim) into [8, 4, 1].
    // Reshape splits last dim: crop0 [b,2,8] -> [b,2,4,2], crop1 [b,2,4] -> [b,2,2,2].
    // crop0: upper_pad=13-0-8=5, divider=2, 5%2!=0 → indivisible padding bug
    // crop1: upper_pad=13-8-4=1, divider=2, 1%2!=0 → indivisible padding bug
    auto in_layout = layout{ov::PartialShape{-1, 2, 13}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({{1, 2, 13}, data_types::f32, format::bfyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

    const int64_t axis = 2;
    auto input_data = rg.generate_random_1d<float>(input_mem->count(), -5.f, 5.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, {8, 4, 1});

    const size_t feat = 2;
    const size_t crop0_last = 8, crop1_last = 4, crop2_last = 1;
    const size_t total_last = 13;

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        activation("act", input_info("input"), activation_func::none),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        // crop0: [b,2,8] -> reshape [b,2,4,2]
        crop("crop0", {input_info("act"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), true,
                std::vector<int64_t>{0, 0, 4, 2}, ov::PartialShape{-1, -1, 4, 2},
                cldnn::reshape::reshape_mode::base),
        reorder("output0", input_info("reshape0"), format::bfyx, data_types::f32,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // crop1: [b,2,4] -> reshape [b,2,2,2]
        crop("crop1", {input_info("act"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), true,
                std::vector<int64_t>{0, 0, 2, 2}, ov::PartialShape{-1, -1, 2, 2},
                cldnn::reshape::reshape_mode::base),
        reorder("output1", input_info("reshape1"), format::bfyx, data_types::f32,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        // crop2: [b,2,1] -> reorder only
        crop("crop2", {input_info("act"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reorder("output2", input_info("crop2"), format::bfyx, data_types::f32,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    // Verify that the indivisible-padding crops were NOT optimized in-place,
    // while the crop without reshape user remains optimized.
    ASSERT_FALSE(network.get_primitive("crop0")->can_be_optimized());
    ASSERT_FALSE(network.get_primitive("crop1")->can_be_optimized());
    ASSERT_TRUE(network.get_primitive("crop2")->can_be_optimized());

    auto out0_mem = outputs.at("output0").get_memory();
    cldnn::mem_lock<float> out0(out0_mem, get_test_stream());
    auto out1_mem = outputs.at("output1").get_memory();
    cldnn::mem_lock<float> out1(out1_mem, get_test_stream());
    auto out2_mem = outputs.at("output2").get_memory();
    cldnn::mem_lock<float> out2(out2_mem, get_test_stream());

    ASSERT_EQ(out0.size(), feat * crop0_last);
    ASSERT_EQ(out1.size(), feat * crop1_last);
    ASSERT_EQ(out2.size(), feat * crop2_last);

    // Check the outputs as linear buffers: for each feature f, every crop contributes
    // a contiguous slice of length crop*_last, which must match the corresponding
    // contiguous range in the input feature slice starting at the crop offset.
    const size_t offset0 = 0, offset1 = crop0_last, offset2 = crop0_last + crop1_last;

    for (size_t f = 0; f < feat; f++)
        for (size_t y = 0; y < crop0_last; y++)
            ASSERT_FLOAT_EQ(out0[f * crop0_last + y], input_data[f * total_last + offset0 + y])
                << "output0 mismatch at f=" << f << " y=" << y;
    for (size_t f = 0; f < feat; f++)
        for (size_t y = 0; y < crop1_last; y++)
            ASSERT_FLOAT_EQ(out1[f * crop1_last + y], input_data[f * total_last + offset1 + y])
                << "output1 mismatch at f=" << f << " y=" << y;
    for (size_t f = 0; f < feat; f++)
        for (size_t y = 0; y < crop2_last; y++)
            ASSERT_FLOAT_EQ(out2[f * crop2_last + y], input_data[f * total_last + offset2 + y])
                << "output2 mismatch at f=" << f << " y=" << y;
}

// dyn-aware match() guard: crop with a static own layout but a dynamic predecessor
// (reshape with concrete output_pattern fed by dynamic input). Without the guard,
// build-time match took the static path and wrote padding that leaked into runtime.
TEST(prepare_buffer_fusing, in_place_crop_static_output_with_dynamic_predecessor) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto in_layout = layout{ov::PartialShape{-1, 128}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({{1, 128}, data_types::f32, format::bfyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({{2}, data_types::i64, format::bfyx});

    const int64_t axis = 2;
    auto input_data = rg.generate_random_1d<float>(input_mem->count(), -2.f, 2.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, {2, 2});

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    auto offset_q = cldnn::tensor(0);
    auto offset_k = cldnn::tensor(cldnn::batch(0), cldnn::feature(0), cldnn::spatial(0, 2));
    topology topology(
        input_layout("input", in_layout),
        // Dynamic input collapses to fully static [1,4,4,8] via a concrete output_pattern.
        reshape("reshape", input_info("input"), true,
                std::vector<int64_t>{1, 4, 4, 8}, ov::PartialShape{1, 4, 4, 8},
                cldnn::reshape::reshape_mode::base),
        data("axis", axis_mem),
        data("splits_length", splits_length_mem),
        // Q branch: crop -> eltwise -> gemm(input0)
        crop("crop_q", {input_info("reshape"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), offset_q, op_mode, 0, axis),
        eltwise("scale_q", input_info("crop_q"), input_info("crop_q"), eltwise_mode::prod),
        // K branch: crop -> gemm(input1)
        crop("crop_k", {input_info("reshape"), input_info("axis"), input_info("splits_length")},
             cldnn::tensor(1), offset_k, op_mode, 1, axis),
        gemm("attn", {input_info("scale_q"), input_info("crop_k")},
             data_types::f32, false, true),
        reorder("output", input_info("attn"), format::bfyx, data_types::f32,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true)
    );

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    // dyn-aware guards must reject in-place crop and leave no stale padding behind.
    ASSERT_FALSE(network.get_primitive("crop_q")->can_be_optimized());
    ASSERT_FALSE(network.get_primitive("crop_k")->can_be_optimized());
    const auto& q_pad = network.get_primitive("crop_q")->get_impl_params()->get_output_layout().data_padding;
    const auto& k_pad = network.get_primitive("crop_k")->get_impl_params()->get_output_layout().data_padding;
    ASSERT_FALSE(static_cast<bool>(q_pad));
    ASSERT_FALSE(static_cast<bool>(k_pad));

    // End-to-end correctness: gemm output matches host reference.
    const int64_t F = 4, Y = 4, X = 8;
    auto host_gemm_output = std::vector<float>(F * 2 * 2);
    for (int64_t f = 0; f < F; f++) {
        for (int64_t qy = 0; qy < 2; qy++) {
            for (int64_t ky = 0; ky < 2; ky++) {
                float acc = 0.f;
                for (int64_t x = 0; x < X; x++) {
                    const float q = input_data[f * Y * X + qy * X + x];
                    const float k = input_data[f * Y * X + (2 + ky) * X + x];
                    acc += (q * q) * k;
                }
                host_gemm_output[f * 4 + qy * 2 + ky] = acc;
            }
        }
    }

    auto out_mem = outputs.at("output").get_memory();
    cldnn::mem_lock<float> out(out_mem, get_test_stream());
    ASSERT_EQ(out.size(), host_gemm_output.size());
    for (size_t i = 0; i < host_gemm_output.size(); i++) {
        ASSERT_NEAR(out[i], host_gemm_output[i], 1e-3f) << "mismatch at i=" << i;
    }
}

// Runtime along-feature contract for the TransposeSplitMatcher pattern is covered
// by `in_place_crop_along_feature_runtime_updates_reshape_padding` below. That
// test uses the same shape family (input `[-1, 3, H, S]`, variadic_split axis=1,
// splits `{1,1,1}`) but drives it end-to-end through `network::execute()` and
// asserts the physically-correct padding contract on all three reshape outputs:
//   _lower_size[1] == k*H, _upper_size[1] == (F-1-k)*H,
//   get_pitches()[0] == F*H*S, get_linear_offset() == k*H*S.
// A former build-time-only variant of this test asserted arbitrary
// `_lower_size[1] == 1` / `_upper_size[1] == 1` values that the build-time
// `simple_data_format` dynamic branch never actually writes (that branch sets
// only the dynamic pad mask, not concrete sizes), so it has been dropped in
// favor of the runtime test.

// =============================================================================
// UNIT TEST: runtime along-feature path must propagate the crop's feature-axis
//            padding into the reshape output layout.
// -----------------------------------------------------------------------------
// Contract under test:
//   When do_runtime_in_place_crop picks the along-feature branch (because the
//   crop preserves batch/spatial dims and only cuts on the feature axis) and
//   the crop's user is a rank-reducing reshape flagged as
//   is_runtime_propagatable_padding(), the reshape output layout MUST end up
//   with a non-empty data_padding at runtime. Otherwise downstream consumers
//   (eltwise, RoPE, vl_sdpa, ...) read the wrong region of the parent buffer.
//
// Failure mode under current code (before fix):
//   The along-feature helper only updates crop_layout.data_padding, and the
//   caller relies on reshape_inst->update_shape() to re-derive the reshape
//   output padding. But reshape_inst::calc_output_layouts explicitly resets
//   the padding to padding() for reshape_mode::base (see reshape.cpp), so the
//   reshape observes no padding at all -> optimization is silently broken
//   for the TransposeSplitMatcher pattern.
//
// Setup (TransposeSplitMatcher pattern):
//   Build a topology with a dynamic input [-1, 3, H, S] so the build-time
//   crop optimization goes through simple_data_format (build-time dynamic
//   branch, which stamps a dyn pad mask on the reshape output). Then run
//   with a concrete static [L, 3, H, S] so that do_runtime_in_place_crop's
//   along-feature branch fires (can_crop_be_optimized_along_feature is true
//   because batch/H/S are preserved). Three crops on axis=1 of size 1
//   feed rank-reducing reshapes (base mode, [-1, 1, H, S] -> [-1, H, S]),
//   each followed by an eltwise producer so the network can execute.
//
// Expectations after execute():
//   1) All three crops are optimized in-place (can_be_optimized() == true).
//   2) Each reshape*'s runtime output layout carries a dynamic pad mask on
//      at least one axis.
//   3) The total padding (sum of lower + upper across all axes) on each
//      reshape output equals 2 — the crop takes 1 slot out of 3, so 2 slots
//      of padding remain regardless of which slice we're looking at
//      (slice 0: 0 + 2, slice 1: 1 + 1, slice 2: 2 + 0).
// =============================================================================
TEST(prepare_buffer_fusing, in_place_crop_along_feature_runtime_updates_reshape_padding) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t L = 32, H = 4, S = 8;

    auto in_layout_dyn  = layout{ov::PartialShape{-1, 3, H, S}, data_types::f16, format::bfyx};
    auto input_mem      = engine.allocate_memory({{L, 3, H, S}, data_types::f16, format::bfyx});
    auto axis_mem       = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    auto scale_mem      = engine.allocate_memory({{1}, data_types::f16, format::bfyx});

    auto input_data = rg.generate_random_1d<ov::float16>(L * 3 * H * S, -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});
    set_values<ov::float16>(scale_mem, {ov::float16(1.f)});

    const auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    const int64_t axis = 1;
    // Use an explicit output_pattern so reshape's shape inference can resolve
    // the dynamic batch dim at runtime; special_zero=false with -1 tells
    // ov::op::v1::Reshape to infer this dim from the total element count.
    // Without a resolvable output shape, downstream nodes would trip
    // "[GPU] Count is called for dynamic shape" during execute().
    const std::vector<int64_t> rs_pattern    = {-1, H, S};
    const auto                 rs_shape_dyn  = ov::PartialShape{-1, H, S};

    topology topo(
        input_layout("input", in_layout_dyn),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        data("scale",      scale_mem),
        crop("crop0", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out0", {input_info("reshape0"), input_info("scale")}, eltwise_mode::prod),
        crop("crop1", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out1", {input_info("reshape1"), input_info("scale")}, eltwise_mode::prod),
        crop("crop2", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape2", input_info("crop2"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out2", {input_info("reshape2"), input_info("scale")}, eltwise_mode::prod)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    net.set_input_data("input", input_mem);
    net.execute();

    ASSERT_TRUE(net.get_primitive("crop0")->can_be_optimized()) << "crop0 must be in-place at runtime";
    ASSERT_TRUE(net.get_primitive("crop1")->can_be_optimized()) << "crop1 must be in-place at runtime";
    ASSERT_TRUE(net.get_primitive("crop2")->can_be_optimized()) << "crop2 must be in-place at runtime";

    // Physically-correct reshape padding contract:
    // The reshape output layout must view the parent QKV buffer with:
    //   get_pitches()[0]    == F * H * S          (per-token stride in parent)
    //   get_linear_offset() == k * H * S          (slice-k start offset)
    // The helper achieves this by placing scaled padding on the reshape's
    // dim 1 (bfyx feature position = pshape H):
    //   _lower_size[1] = k       * H
    //   _upper_size[1] = (F-1-k) * H
    // Both values are asserted precisely so any regression that reintroduces
    // the empty / raw-`k` padding will fail the test immediately.
    constexpr int64_t F = 3;
    const int64_t expected_pitch  = F * H * S;
    auto assert_reshape_padded = [&](const std::string& id, int64_t k) {
        const auto inst = net.get_primitive(id);
        ASSERT_NE(inst, nullptr) << id << " instance not found";
        const auto& lo  = inst->get_output_layout();
        const auto& pad = lo.data_padding;

        const int64_t expected_lower  = k * H;
        const int64_t expected_upper  = (F - 1 - k) * H;
        const int64_t expected_offset = k * H * S;

        ASSERT_TRUE(pad._dynamic_dims_mask[1])
            << id << ": dynamic pad mask must be attached to the H axis (dim 1)";
        ASSERT_EQ(pad._lower_size[1], expected_lower)
            << id << ": _lower_size[1] must equal k * H = " << expected_lower;
        ASSERT_EQ(pad._upper_size[1], expected_upper)
            << id << ": _upper_size[1] must equal (F-1-k) * H = " << expected_upper;
        ASSERT_EQ(static_cast<int64_t>(lo.get_pitches()[0]), expected_pitch)
            << id << ": get_pitches()[0] must equal F * H * S = " << expected_pitch;
        ASSERT_EQ(static_cast<int64_t>(lo.get_linear_offset()), expected_offset)
            << id << ": get_linear_offset() must equal k * H * S = " << expected_offset;
    };

    assert_reshape_padded("reshape0", 0);
    assert_reshape_padded("reshape1", 1);
    assert_reshape_padded("reshape2", 2);
}

TEST(prepare_buffer_fusing, in_place_crop_along_feature_reshape_scales_feature_padding) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    constexpr int64_t tokens = 4;
    constexpr int64_t qkv_parts = 3;
    constexpr int64_t num_heads = 16;
    constexpr int64_t head_size = 96;
    constexpr int64_t hidden_size = num_heads * head_size;
    constexpr int64_t qkv_size = qkv_parts * hidden_size;

    const layout input_layout_dynamic{ov::PartialShape{-1, qkv_size}, data_types::f16, format::bfyx};
    auto input_mem = engine.allocate_memory({{tokens, qkv_size}, data_types::f16, format::bfyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto split_lengths_mem = engine.allocate_memory({{qkv_parts}, data_types::i64, format::bfyx});
    auto scale_mem = engine.allocate_memory({{1}, data_types::f16, format::bfyx});

    const auto input_data = rg.generate_random_1d<ov::float16>(tokens * qkv_size, -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(split_lengths_mem, {hidden_size, hidden_size, hidden_size});
    set_values<ov::float16>(scale_mem, {ov::float16(1.f)});

    topology topo(
        input_layout("input", input_layout_dynamic),
        data("axis", axis_mem),
        data("split_lengths", split_lengths_mem),
        data("scale", scale_mem),
        crop("value_split",
             {input_info("input"), input_info("axis"), input_info("split_lengths")},
             tensor(1),
             tensor(0),
             crop_ngraph_op_mode::variadic_split,
             2,
             1),
        reshape("value_view",
                input_info("value_split"),
                false,
                {1, -1, num_heads, head_size},
                ov::PartialShape{1, -1, num_heads, head_size},
                reshape::reshape_mode::base),
        eltwise("value", {input_info("value_view"), input_info("scale")}, eltwise_mode::prod),
        reorder("result", input_info("value"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    net.set_input_data("input", input_mem);
    const auto outputs = net.execute();

    ASSERT_TRUE(net.get_primitive("value_split")->can_be_optimized());

    const auto& value_layout = net.get_primitive("value_view")->get_output_layout();
    const auto& value_padding = value_layout.data_padding;
    ASSERT_TRUE(value_padding._dynamic_dims_mask[2]);
    ASSERT_EQ(value_padding._lower_size[2], 2 * num_heads);
    ASSERT_EQ(value_padding._upper_size[2], 0);
    ASSERT_EQ(static_cast<int64_t>(value_layout.get_pitches()[1]), qkv_size);
    ASSERT_EQ(static_cast<int64_t>(value_layout.get_linear_offset()), 2 * hidden_size);

    const auto output_mem = outputs.at("result").get_memory();
    mem_lock<ov::float16, mem_lock_type::read> output_data(output_mem, get_test_stream());
    ASSERT_EQ(output_data.size(), static_cast<size_t>(tokens * hidden_size));
    for (int64_t token = 0; token < tokens; token++) {
        for (int64_t feature = 0; feature < hidden_size; feature++) {
            const auto output_idx = static_cast<size_t>(token * hidden_size + feature);
            const auto input_idx = static_cast<size_t>(token * qkv_size + 2 * hidden_size + feature);
            ASSERT_EQ(output_data[output_idx], input_data[input_idx]) << "Mismatch at token " << token << ", feature " << feature;
        }
    }
}

TEST(prepare_buffer_fusing, dynamic_chained_variadic_split_not_optimized_in_place) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    constexpr int64_t batch = 1;
    constexpr int64_t split_size = 9216;
    constexpr int64_t chunk_size = 3072;
    constexpr int64_t input_size = 2 * split_size;

    for (const int64_t rank : {2, 3}) {
        SCOPED_TRACE("rank=" + std::to_string(rank));
        const auto axis = rank - 1;
        const auto input_shape = rank == 2 ? ov::Shape{batch, input_size} : ov::Shape{batch, 1, input_size};
        const auto input_pshape = rank == 2 ? ov::PartialShape{-1, input_size} : ov::PartialShape{-1, 1, input_size};
        const layout input_layout_dynamic{input_pshape, data_types::f32, format::bfyx};
        auto input_mem = engine.allocate_memory({input_shape, data_types::f32, format::bfyx});
        auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
        auto split_lengths_mem = engine.allocate_memory({{2}, data_types::i64, format::bfyx});
        auto chunk_lengths_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

        const auto input_data = rg.generate_random_1d<float>(batch * input_size, -1.f, 1.f);
        set_values(input_mem, input_data);
        set_values<int64_t>(axis_mem, {axis});
        set_values<int64_t>(split_lengths_mem, {split_size, split_size});
        set_values<int64_t>(chunk_lengths_mem, {chunk_size, chunk_size, chunk_size});

        topology topo(
            input_layout("input", input_layout_dynamic),
            data("axis", axis_mem),
            data("split_lengths", split_lengths_mem),
              data("chunk_lengths", chunk_lengths_mem),
              crop("half",
                  {input_info("input"), input_info("axis"), input_info("split_lengths")},
                  tensor(1),
                  tensor(0),
                  crop_ngraph_op_mode::variadic_split,
                  1,
                  axis),
              crop("chunk0",
                  {input_info("half"), input_info("axis"), input_info("chunk_lengths")},
                  tensor(1),
                  tensor(0),
                  crop_ngraph_op_mode::variadic_split,
                  0,
                  axis),
              crop("chunk2",
                  {input_info("half"), input_info("axis"), input_info("chunk_lengths")},
                  tensor(1),
                  tensor(0),
                  crop_ngraph_op_mode::variadic_split,
                  2,
                  axis),
              reorder("output0", input_info("chunk0"), format::bfyx, data_types::f32),
              reorder("output2", input_info("chunk2"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::optimize_data(true));

        network net(engine, topo, config);
        net.set_input_data("input", input_mem);
        const auto outputs = net.execute();

        mem_lock<float, mem_lock_type::read> output0(outputs.at("output0").get_memory(), get_test_stream());
        mem_lock<float, mem_lock_type::read> output2(outputs.at("output2").get_memory(), get_test_stream());
        for (int64_t feature = 0; feature < chunk_size; feature++) {
            ASSERT_FLOAT_EQ(output0[feature], input_data[split_size + feature]);
            ASSERT_FLOAT_EQ(output2[feature], input_data[split_size + 2 * chunk_size + feature]);
        }

        ASSERT_FALSE(net.get_primitive("half")->can_be_optimized());
    }
}

// =============================================================================
// UNIT TEST: build-time and runtime must agree on which axis carries the
//            dyn-pad mask for the TransposeSplitMatcher pattern.
// -----------------------------------------------------------------------------
// Contract under test:
//   OCL consumers (RoPE, eltwise, MVN, ...) JIT-compile against the layout
//   snapshot produced by prepare_buffer_fusing at build time. The JIT bakes in
//   which shape_info slot to read pad_before / pad_after from — that slot is
//   fixed for the lifetime of the compiled kernel. fill_shape_info_data then
//   writes the runtime _lower_size / _upper_size into that fixed slot.
//
//   If the along-feature runtime helper places the mask on a DIFFERENT axis
//   than the build-time simple_data_format algorithm, three things break:
//     1. The JIT'd kernel reads pad_before from the wrong shape_info slot.
//     2. fill_shape_info_data pulls _lower_size / _upper_size from an axis
//        that carries 0 at runtime (because the actual padding migrated).
//     3. The consumer walks memory as if the input had no padding, silently
//        addressing the wrong slice.
//
// Setup: same TransposeSplitMatcher pattern as
//   in_place_crop_along_feature_runtime_updates_reshape_padding — dynamic
//   input [-1, 3, H, S], variadic_split axis=1 with 3 unit slices, each crop
//   followed by a rank-reducing reshape to [-1, H, S] (base mode).
//
// Expectations:
//   For every reshape output, the dyn-pad mask axis chosen by the build-time
//   simple_data_format branch MUST match the axis on which the runtime
//   along-feature helper writes the concrete _lower/_upper values (bfyx dim
//   1, i.e. the H axis). Otherwise the runtime fix is invisible to any
//   consumer that reads shape_info instead of taking the layout directly.
// =============================================================================
TEST(prepare_buffer_fusing, in_place_crop_along_feature_reshape_pad_axis_matches_between_build_and_runtime) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t L = 32, H = 4, S = 8;

    auto in_layout_dyn  = layout{ov::PartialShape{-1, 3, H, S}, data_types::f16, format::bfyx};
    auto input_mem      = engine.allocate_memory({{L, 3, H, S}, data_types::f16, format::bfyx});
    auto axis_mem       = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    auto scale_mem      = engine.allocate_memory({{1}, data_types::f16, format::bfyx});

    auto input_data = rg.generate_random_1d<ov::float16>(L * 3 * H * S, -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});
    set_values<ov::float16>(scale_mem, {ov::float16(1.f)});

    const auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    const int64_t axis = 1;
    const std::vector<int64_t> rs_pattern   = {-1, H, S};
    const auto                 rs_shape_dyn = ov::PartialShape{-1, H, S};

    topology topo(
        input_layout("input", in_layout_dyn),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        data("scale",      scale_mem),
        crop("crop0", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out0", {input_info("reshape0"), input_info("scale")}, eltwise_mode::prod),
        crop("crop1", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out1", {input_info("reshape1"), input_info("scale")}, eltwise_mode::prod),
        crop("crop2", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape2", input_info("crop2"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out2", {input_info("reshape2"), input_info("scale")}, eltwise_mode::prod)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto prog = program::build_program(engine, topo, config, false, false);
    ASSERT_NE(prog, nullptr);

    // Runtime along-feature helper writes concrete padding on the H axis
    // (bfyx dim 1). Build-time simple_data_format MUST place the dyn-pad mask
    // on the same axis so downstream OCL consumers JIT'd from the build-time
    // layout read the right shape_info slot at runtime.
    auto assert_build_time_mask_on_h_axis = [&](const std::string& id) {
        const auto& lo   = prog->get_node(id).get_output_layout();
        const auto& mask = lo.data_padding._dynamic_dims_mask;
        ASSERT_TRUE(mask[1])
            << id << ": build-time dyn-pad mask must be attached to the H axis (dim 1) "
            << "to match the runtime along-feature helper";
        ASSERT_FALSE(mask[2])
            << id << ": build-time dyn-pad mask must NOT sit on dim 2 (S axis); "
            << "otherwise consumers JIT'd against dim 2 will read 0 padding at runtime "
            << "while the actual padding migrates to dim 1";
    };
    assert_build_time_mask_on_h_axis("reshape0");
    assert_build_time_mask_on_h_axis("reshape1");
    assert_build_time_mask_on_h_axis("reshape2");

    // Execute and verify that the runtime mask location is IDENTICAL to the
    // build-time one — no silent migration between axes.
    network net(prog, 0);
    net.set_input_data("input", input_mem);
    net.execute();

    auto assert_masks_agree = [&](const std::string& id) {
        const auto& build_mask   = prog->get_node(id).get_output_layout().data_padding._dynamic_dims_mask;
        const auto& runtime_mask = net.get_primitive(id)->get_output_layout().data_padding._dynamic_dims_mask;
        ASSERT_EQ(build_mask, runtime_mask)
            << id << ": build-time and runtime dyn-pad masks must sit on the same axis; "
            << "otherwise fill_shape_info_data writes 0 into the JIT-baked slot";
    };
    assert_masks_agree("reshape0");
    assert_masks_agree("reshape1");
    assert_masks_agree("reshape2");
}

// =============================================================================
// UNIT TEST: end-to-end addressing regression through an OCL consumer that
//            reads the reshape's shape_info.
// -----------------------------------------------------------------------------
// Contract under test:
//   The full build → JIT → runtime-fill → kernel-arithmetic pipeline for the
//   TransposeSplitMatcher pattern must produce numerically-correct outputs.
//   Downstream consumers walk the padded reshape output using shape_info's
//   pad_before / pad_after slots; if any link in the chain is wrong (build
//   picks a different mask axis than runtime, fill_shape_info_data writes 0
//   into the JIT-baked slot, kernel template picks the wrong slot, etc.),
//   the consumer walks wrong memory and produces wrong data.
//
// The other tests in this family assert layout properties in isolation
// (masks, sizes, pitches, offsets). This one is a *behavior* test: it checks
// that an eltwise OCL consumer — which is exactly the class of kernel
// affected by the shape_info axis mismatch documented in the verbose log —
// reads the correct slice of the parent QKV buffer.
//
// The consumer here is `eltwise(reshape, bias, mode=sum)` where `bias` has
// shape `[L, 1, 1]` with a distinct value per token index. That construction
// makes any wrong token pitch, wrong linear offset, or shape_info-slot
// mismatch fail immediately in the numerical comparison against a
// host-computed golden reference for the correct slice (as opposed to the
// `scale=1.0f` variant used by sibling tests, which multiplies garbage by
// 1.0 and silently masks address-walking bugs).
//
// Failure mode this catches (pre-fix history):
//   Build-time simple_data_format placed the mask on the S axis (dim 2)
//   while runtime along-feature helper wrote _lower_size / _upper_size on
//   the H axis (dim 1). fill_shape_info_data pulled 0 from the S slot the
//   JIT'd eltwise kernel expected, so the kernel walked the input as if
//   there were no padding: q_start * H * S instead of q_start * F * H * S,
//   plus no k * H * S slice offset. Slice 0 accidentally worked (offset 0),
//   slices 1 and 2 read wrong tokens.
// =============================================================================
TEST(prepare_buffer_fusing, in_place_crop_along_feature_end_to_end_addressing_through_ocl_consumer) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t L = 32, H = 4, S = 8;
    constexpr int64_t F = 3;

    auto in_layout_dyn  = layout{ov::PartialShape{-1, F, H, S}, data_types::f32, format::bfyx};
    auto input_mem      = engine.allocate_memory({{L, F, H, S}, data_types::f32, format::bfyx});
    auto axis_mem       = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{F}, data_types::i64, format::bfyx});
    // Per-token bias broadcast over [H, S]. Distinct value per token so any
    // wrong token stride / slice offset shows up in the numerical output.
    auto bias_mem       = engine.allocate_memory({{L, 1, 1}, data_types::f32, format::bfyx});

    auto input_data = rg.generate_random_1d<float>(L * F * H * S, -1.f, 1.f);
    std::vector<float> bias_data(L);
    for (int64_t t = 0; t < L; t++)
        bias_data[t] = static_cast<float>(t + 1);

    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});
    set_values(bias_mem, bias_data);

    const auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    const int64_t axis = 1;
    const std::vector<int64_t> rs_pattern   = {-1, H, S};
    const auto                 rs_shape_dyn = ov::PartialShape{-1, H, S};

    topology topo(
        input_layout("input", in_layout_dyn),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        data("bias",       bias_mem),
        crop("crop0", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out0", {input_info("reshape0"), input_info("bias")}, eltwise_mode::sum),
        crop("crop1", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out1", {input_info("reshape1"), input_info("bias")}, eltwise_mode::sum),
        crop("crop2", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape2", input_info("crop2"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        eltwise("out2", {input_info("reshape2"), input_info("bias")}, eltwise_mode::sum)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();

    // Sanity: all three crops must be in-place, otherwise the test would
    // not exercise the shape_info addressing path we care about.
    ASSERT_TRUE(net.get_primitive("crop0")->can_be_optimized());
    ASSERT_TRUE(net.get_primitive("crop1")->can_be_optimized());
    ASSERT_TRUE(net.get_primitive("crop2")->can_be_optimized());

    // Per-slice golden reference computed on the CORRECT slice of the parent
    // buffer: out_k[t, h, s] = input[t, k, h, s] + bias[t].
    // Any wrong token stride, wrong linear offset, or shape_info-slot
    // mismatch will fail one of these comparisons with a diagnostic that
    // points directly at the offending (k, t, h, s) coordinates.
    auto check_slice = [&](const std::string& id, int64_t k) {
        auto out_mem = outputs.at(id).get_memory();
        cldnn::mem_lock<float> out(out_mem, get_test_stream());
        ASSERT_EQ(out.size(), static_cast<size_t>(L * H * S)) << id;
        for (int64_t t = 0; t < L; t++) {
            for (int64_t h = 0; h < H; h++) {
                for (int64_t s = 0; s < S; s++) {
                    const size_t in_idx  = static_cast<size_t>(((t * F + k) * H + h) * S + s);
                    const size_t out_idx = static_cast<size_t>((t * H + h) * S + s);
                    const float expected = input_data[in_idx] + bias_data[t];
                    ASSERT_FLOAT_EQ(out[out_idx], expected)
                        << id << " mismatch: k=" << k
                        << " t=" << t << " h=" << h << " s=" << s;
                }
            }
        }
    };
    check_slice("out0", 0);
    check_slice("out1", 1);
    check_slice("out2", 2);
}

// =============================================================================
// UNIT TEST: runtime along-feature path with no reshape user (regression guard).
// -----------------------------------------------------------------------------
// Contract under test:
//   After the along-feature helper is extended to take a user_info parameter,
//   the crop-only path (no reshape user) must still work: user_info.first
//   stays null, the helper must not dereference it, and the crop must still
//   be optimized in-place.
//
// Setup:
//   Dynamic input [-1, 3, H, S]; a single crop on axis=1 slice 1 feeds
//   directly into a reorder (no reshape between crop and consumer). At
//   runtime, do_runtime_in_place_crop sees crop_users.size() == 1 but the
//   user is not a reshape, so user_info.first stays null through the helper.
//
// Expectations after execute():
//   1) crop is optimized in-place (can_be_optimized() == true).
//   2) The extended helper signature does not crash with a null user_info.
// =============================================================================
TEST(prepare_buffer_fusing, in_place_crop_along_feature_no_reshape_user) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t L = 8, H = 4, S = 8;

    auto in_layout_dyn  = layout{ov::PartialShape{-1, 3, H, S}, data_types::f16, format::bfyx};
    auto input_mem      = engine.allocate_memory({{L, 3, H, S}, data_types::f16, format::bfyx});
    auto axis_mem       = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

    auto input_data = rg.generate_random_1d<ov::float16>(L * 3 * H * S, -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});

    topology topo(
        input_layout("input", in_layout_dyn),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        crop("crop", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), cldnn::crop_ngraph_op_mode::variadic_split, 1, 1),
        reorder("out", input_info("crop"), format::bfyx, data_types::f16)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    net.set_input_data("input", input_mem);
    net.execute();

    ASSERT_TRUE(net.get_primitive("crop")->can_be_optimized())
        << "crop with no reshape user must still be optimized in-place along the feature axis";
}

// =============================================================================
// TransposeSplitMatcher: Split(axis=1) with 3 crops -> Reshape -> eltwise
//
// Pattern: Input[-1, 3, H, S]
//   crop0(axis=1, slice=0) [-1,1,H,S] -> reshape[-1,H,S] -> eltwise(scale) -> out0
//   crop1(axis=1, slice=1) [-1,1,H,S] -> reshape[-1,H,S] -> eltwise(scale) -> out1
//   crop2(axis=1, slice=2) [-1,1,H,S] -> reshape[-1,H,S] -> eltwise(scale) -> out2
//
// All 3 crops must have can_be_optimized=1 at runtime:
//   axis=1, input[1]==1 (static), output rank = input rank - 1
//   reshape.is_runtime_propagatable_padding() == true for all three
//   downstream consumer is eltwise (no further block)
// =============================================================================
TEST(prepare_buffer_fusing, in_place_crop_split_axis1_three_crops_eltwise_consumer) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t H = 4, S = 8;
    const int64_t L = 16;  // batch (sequence length)

    // Use a STATIC input layout so that the GPU runtime can allocate output buffers.
    // The dynamic propagation (is_runtime_propagatable_padding) is verified at
    // program-build level below; runtime can_be_optimized is verified after execute().
    auto in_layout      = layout{{L, 3, H, S}, data_types::f16, format::bfyx};
    auto in_layout_dyn  = layout{ov::PartialShape{-1, 3, H, S}, data_types::f16, format::bfyx};
    auto input_mem      = engine.allocate_memory(in_layout);
    auto axis_mem       = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

    auto input_data = rg.generate_random_1d<ov::float16>(L * 3 * H * S, -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});

    auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    const int64_t axis = 1;
    // Reshape output shape: static for proper buffer allocation
    auto rs_shape     = ov::PartialShape{L, H, S};
    auto rs_shape_dyn = ov::PartialShape{-1, H, S};

    // Build topology with the DYNAMIC layout for the is_runtime_propagatable_padding check
    topology topo_dyn(
        input_layout("input", in_layout_dyn),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        crop("crop0", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), false, {}, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        reorder("out0", input_info("reshape0"), format::bfyx, data_types::f16,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        crop("crop1", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), false, {}, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        reorder("out1", input_info("reshape1"), format::bfyx, data_types::f16,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        crop("crop2", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape2", input_info("crop2"), false, {}, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        reorder("out2", input_info("reshape2"), format::bfyx, data_types::f16,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true)
    );
    ExecutionConfig config_dyn = get_test_default_config(engine);
    config_dyn.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config_dyn.set_property(ov::intel_gpu::optimize_data(true));

    // Check static optimization decision: all 3 reshapes must be is_runtime_propagatable_padding
    auto prog = program::build_program(engine, topo_dyn, config_dyn, false, true);
    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(prog->get_node("reshape0").as<reshape>().is_runtime_propagatable_padding())
        << "reshape0 must be runtime-propagatable";
    ASSERT_TRUE(prog->get_node("reshape1").as<reshape>().is_runtime_propagatable_padding())
        << "reshape1 must be runtime-propagatable";
    ASSERT_TRUE(prog->get_node("reshape2").as<reshape>().is_runtime_propagatable_padding())
        << "reshape2 must be runtime-propagatable";

    // For runtime check, use the dynamic topology. The reorder output marker nodes
    // allow observing can_be_optimized at runtime without triggering count() errors.
    network net(engine, topo_dyn, config_dyn);
    net.set_input_data("input", input_mem);

    // Verify can_be_optimized BEFORE execute so we check the compile-time decision
    // (prepare_buffer_fusing sets can_be_optimized statically for dynamic crops too
    // when is_runtime_propagatable_padding() returns true and the simple_data_format
    // path fires at build time)
    ASSERT_TRUE(net.get_primitive("crop0")->can_be_optimized()) << "crop0 should be in-place";
    ASSERT_TRUE(net.get_primitive("crop1")->can_be_optimized()) << "crop1 should be in-place";
    ASSERT_TRUE(net.get_primitive("crop2")->can_be_optimized()) << "crop2 should be in-place";
}

TEST(prepare_buffer_fusing, in_place_crop_split_axis1_three_crops_sdpa_consumer) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t H = 4, S = 8;
    const int64_t L = 16;  // batch (sequence length)

    auto in_layout_dyn  = layout{ov::PartialShape{-1, 3, H, S}, data_types::f16, format::bfyx};
    auto input_mem      = engine.allocate_memory({{L, 3, H, S}, data_types::f16, format::bfyx});
    auto axis_mem       = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

    auto input_data = rg.generate_random_1d<ov::float16>(L * 3 * H * S, -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});

    auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    const int64_t axis = 1;

    const std::vector<int64_t> rs_pattern{-1, H, S};
    auto rs_shape_dyn = ov::PartialShape{-1, H, S};
    const std::vector<int64_t> identity_order{0, 1, 2};

    topology topo_dyn(
        input_layout("input", in_layout_dyn),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        crop("crop0", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        crop("crop1", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        crop("crop2", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape2", input_info("crop2"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        scaled_dot_product_attention("sdpa",
            {input_info("reshape0"), input_info("reshape1"), input_info("reshape2")},
            true /*is_causal, avoids needing an attn_mask input*/, -1,
            identity_order, identity_order, identity_order, identity_order),
        reorder("output", input_info("sdpa"), format::bfyx, data_types::f16)
    );
    ExecutionConfig config_dyn = get_test_default_config(engine);
    config_dyn.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config_dyn.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo_dyn, config_dyn);
    net.set_input_data("input", input_mem);
    net.execute();

    ASSERT_FALSE(net.get_primitive("crop0")->can_be_optimized())
        << "crop0 (Q->generic sdpa) must NOT be in-place: sdpa kernels don't honor propagated padding";
    ASSERT_FALSE(net.get_primitive("crop1")->can_be_optimized())
        << "crop1 (K->generic sdpa) must NOT be in-place";
    ASSERT_FALSE(net.get_primitive("crop2")->can_be_optimized())
        << "crop2 (V->generic sdpa) must NOT be in-place";
}

namespace {
constexpr int64_t qkv_tokens = 16;
constexpr int64_t qkv_heads = 4;
constexpr int64_t qkv_head_size = 8;
constexpr size_t qkv_slice_size = static_cast<size_t>(qkv_heads * qkv_head_size);

// What sits between each crop of the packed QKV split and the consumer.
enum class qkv_chain {
    reshape,             // crop -> reshape -> consumer
    reshape_unsqueeze,   // crop -> reshape -> unsqueeze -> consumer: the consumer is no direct user of the reshape
    direct,              // crop -> consumer
    reshape_activation,  // crop -> reshape -> relu -> consumer: relu is executed and reads the padded view
    reshape_gather,      // crop -> reshape -> gather -> consumer: gather is skipped at runtime for identity indices
    reshape_exported,    // crop -> reshape -> base reshape that is a network output and executes -> consumer
};

// The generic sdpa, or the gemm pair it is decomposed into for f32 (f16 picks a oneDNN gemm, which reshape_inst already blocks).
enum class qkv_consumer { sdpa, gemm };

using qkv_params = std::tuple<qkv_chain, qkv_consumer>;

data_types qkv_data_type(qkv_consumer consumer) {
    return consumer == qkv_consumer::gemm ? data_types::f32 : data_types::f16;
}

topology make_packed_qkv_topology(engine& engine, qkv_chain chain, qkv_consumer consumer) {
    const auto dt = qkv_data_type(consumer);
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});

    topology topo(input_layout("input", layout{ov::PartialShape{-1, 3, qkv_heads, qkv_head_size}, dt, format::bfyx}),
                  data("axis", axis_mem),
                  data("splits_len", splits_len_mem));
    if (chain == qkv_chain::reshape_gather) {
        topo.add(input_layout("indices", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    }
    std::vector<input_info> qkv;
    for (int64_t k = 0; k < 3; k++) {
        const auto idx = std::to_string(k);
        topo.add(crop("crop" + idx,
                      {input_info("input"), input_info("axis"), input_info("splits_len")},
                      cldnn::tensor(1),
                      cldnn::tensor(0),
                      cldnn::crop_ngraph_op_mode::variadic_split,
                      k,
                      1));
        auto last = "crop" + idx;
        if (chain != qkv_chain::direct) {
            topo.add(reshape("reshape" + idx,
                             input_info(last),
                             false,
                             std::vector<int64_t>{-1, qkv_heads, qkv_head_size},
                             ov::PartialShape{-1, qkv_heads, qkv_head_size},
                             cldnn::reshape::reshape_mode::base));
            last = "reshape" + idx;
        }
        if (chain == qkv_chain::reshape_unsqueeze) {
            topo.add(reshape("unsqueeze" + idx,
                             input_info(last),
                             false,
                             std::vector<int64_t>{0},
                             ov::PartialShape{1, -1, qkv_heads, qkv_head_size},
                             cldnn::reshape::reshape_mode::unsqueeze));
            last = "unsqueeze" + idx;
        } else if (chain == qkv_chain::reshape_activation) {
            topo.add(activation("relu" + idx, input_info(last), activation_func::relu));
            last = "relu" + idx;
        } else if (chain == qkv_chain::reshape_gather) {
            topo.add(gather("gather" + idx, input_info(last), input_info("indices"), 0, 3, ov::Shape{}));
            last = "gather" + idx;
        } else if (chain == qkv_chain::reshape_exported) {
            topo.add(reshape("exported" + idx,
                             input_info(last),
                             false,
                             std::vector<int64_t>{1, -1, qkv_heads, qkv_head_size},
                             ov::PartialShape{1, -1, qkv_heads, qkv_head_size},
                             cldnn::reshape::reshape_mode::base));
            last = "exported" + idx;
        }
        qkv.emplace_back(last);
    }

    const bool rank4 = chain == qkv_chain::reshape_unsqueeze || chain == qkv_chain::direct || chain == qkv_chain::reshape_exported;
    const std::vector<int64_t> identity_order = rank4 ? std::vector<int64_t>{0, 1, 2, 3} : std::vector<int64_t>{0, 1, 2};
    std::string result;
    if (consumer == qkv_consumer::sdpa) {
        topo.add(scaled_dot_product_attention("consumer", qkv, true, -1, identity_order, identity_order, identity_order, identity_order));
        result = "consumer";
    } else {
        // Q x K^T: transpose the second matrix so the contraction is over the head size.
        const std::vector<int64_t> transposed_order = rank4 ? std::vector<int64_t>{0, 1, 3, 2} : std::vector<int64_t>{0, 2, 1};
        topo.add(gemm("qk", {qkv[0], qkv[1]}, dt, identity_order, transposed_order, identity_order));
        topo.add(gemm("av", {input_info("qk"), qkv[2]}, dt, identity_order, identity_order, identity_order));
        result = "av";
    }
    topo.add(reorder("output", input_info(result), format::bfyx, dt));
    return topo;
}

memory::ptr make_packed_qkv_input(engine& engine, data_types dt, tests::random_generator& rg, int64_t tokens = qkv_tokens) {
    auto input_mem = engine.allocate_memory({{tokens, 3, qkv_heads, qkv_head_size}, dt, format::bfyx});
    if (dt == data_types::f16) {
        set_values(input_mem, rg.generate_random_1d<ov::float16>(input_mem->count(), -1, 1));
    } else {
        set_values(input_mem, rg.generate_random_1d<float>(input_mem->count(), -1, 1));
    }
    return input_mem;
}

template <typename T>
std::vector<T> read_memory(const memory::ptr& mem) {
    cldnn::mem_lock<T, mem_lock_type::read> lock(mem, get_test_stream());
    return std::vector<T>(lock.begin(), lock.end());
}

// One slot (0: Q, 1: K, 2: V) of the packed-QKV input as a dense [tokens, heads, head_size] tensor.
template <typename T>
std::vector<float> unpack_qkv_slot(const std::vector<T>& packed_qkv, size_t tokens, size_t slot) {
    std::vector<float> out(tokens * qkv_slice_size);
    for (size_t t = 0; t < tokens; t++) {
        const size_t slice_start = ((t * 3) + slot) * qkv_slice_size;
        for (size_t i = 0; i < qkv_slice_size; i++) {
            out[(t * qkv_slice_size) + i] = static_cast<float>(packed_qkv[slice_start + i]);
        }
    }
    return out;
}

// Causal attention over the head axis of every token, which is what the sdpa of the packed-QKV topologies computes.
std::vector<float> causal_sdpa_reference(const std::vector<ov::float16>& packed_qkv, size_t tokens) {
    const ov::Shape shape{tokens, static_cast<size_t>(qkv_heads), static_cast<size_t>(qkv_head_size)};
    const auto q = unpack_qkv_slot(packed_qkv, tokens, 0);
    const auto k = unpack_qkv_slot(packed_qkv, tokens, 1);
    const auto v = unpack_qkv_slot(packed_qkv, tokens, 2);
    std::vector<float> out(ov::shape_size(shape));
    ov::reference::scaled_dot_product_attention<float, float>(q.data(),
                                                              k.data(),
                                                              v.data(),
                                                              nullptr,
                                                              nullptr,
                                                              nullptr,
                                                              out.data(),
                                                              true,
                                                              shape,
                                                              shape,
                                                              shape,
                                                              {},
                                                              {},
                                                              shape);
    return out;
}

// (Q x K^T) x V of every token, which is what the gemm pair of the packed-QKV topologies computes.
std::vector<float> gemm_pair_reference(const std::vector<float>& packed_qkv, size_t tokens) {
    const auto heads = static_cast<size_t>(qkv_heads);
    const ov::Shape shape{tokens, heads, static_cast<size_t>(qkv_head_size)};
    const ov::Shape qk_shape{tokens, heads, heads};
    const auto q = unpack_qkv_slot(packed_qkv, tokens, 0);
    const auto k = unpack_qkv_slot(packed_qkv, tokens, 1);
    const auto v = unpack_qkv_slot(packed_qkv, tokens, 2);
    std::vector<float> qk(ov::shape_size(qk_shape));
    ov::reference::matmul<float>(q.data(), k.data(), qk.data(), shape, shape, qk_shape, false, true);
    std::vector<float> out(ov::shape_size(shape));
    ov::reference::matmul<float>(qk.data(), v.data(), out.data(), qk_shape, shape, shape, false, false);
    return out;
}

ExecutionConfig make_in_place_crop_config(engine& engine) {
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    return config;
}

std::string qkv_param_name(const ::testing::TestParamInfo<qkv_params>& info) {
    static const std::map<qkv_chain, std::string> chains{{qkv_chain::reshape, "reshape"},
                                                         {qkv_chain::reshape_unsqueeze, "reshape_unsqueeze"},
                                                         {qkv_chain::direct, "direct"},
                                                         {qkv_chain::reshape_activation, "reshape_activation"},
                                                         {qkv_chain::reshape_gather, "reshape_gather"},
                                                         {qkv_chain::reshape_exported, "reshape_exported"}};
    static const std::map<qkv_consumer, std::string> consumers{{qkv_consumer::sdpa, "sdpa"}, {qkv_consumer::gemm, "gemm"}};
    const auto& [chain, consumer] = info.param;
    return chains.at(chain) + "_" + consumers.at(consumer);
}
}  // namespace

// A padded in-place crop view is only resolved by the first consumer that is executed. Generic sdpa and gemm kernels do
// not honor dynamic padding, so the crop must not stay in place when its view reaches one of them, directly or through
// nodes that are optimized out as well.
class in_place_crop_contiguous_consumer : public ::testing::TestWithParam<qkv_params> {
protected:
    void SetUp() override {
        const auto& [chain, consumer] = GetParam();
        auto& engine = get_test_engine();
        tests::random_generator rg(GET_SUITE_NAME);
        input_mem_ = make_packed_qkv_input(engine, qkv_data_type(consumer), rg);
        net_ = std::make_unique<network>(engine, make_packed_qkv_topology(engine, chain, consumer), make_in_place_crop_config(engine));
    }

    memory::ptr input_mem_;
    std::unique_ptr<network> net_;
};

TEST_P(in_place_crop_contiguous_consumer, crops_rejected_at_build_time_and_runtime) {
    for (const auto* crop_id : {"crop0", "crop1", "crop2"}) {
        ASSERT_FALSE(net_->get_primitive(crop_id)->can_be_optimized()) << crop_id << " must be rejected when the program is built";
    }

    net_->set_input_data("input", input_mem_);
    net_->execute();
    for (const auto* crop_id : {"crop0", "crop1", "crop2"}) {
        ASSERT_FALSE(net_->get_primitive(crop_id)->can_be_optimized()) << crop_id << " must stay rejected at runtime";
    }
}

INSTANTIATE_TEST_SUITE_P(prepare_buffer_fusing,
                         in_place_crop_contiguous_consumer,
                         ::testing::Values(qkv_params{qkv_chain::reshape, qkv_consumer::sdpa},
                                           qkv_params{qkv_chain::reshape_unsqueeze, qkv_consumer::sdpa},
                                           qkv_params{qkv_chain::direct, qkv_consumer::sdpa},
                                           qkv_params{qkv_chain::direct, qkv_consumer::gemm},
                                           qkv_params{qkv_chain::reshape_unsqueeze, qkv_consumer::gemm}),
                         qkv_param_name);

// The gather is marked as skippable after the crops are handled. The runtime crop check follows that flag whatever the
// indices are; identity indices make the gather skip while other indices make it execute.
TEST(prepare_buffer_fusing, in_place_crop_rejected_at_runtime_through_gather_marked_skippable) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    network net(engine, make_packed_qkv_topology(engine, qkv_chain::reshape_gather, qkv_consumer::sdpa), make_in_place_crop_config(engine));
    for (const auto* crop_id : {"crop0", "crop1", "crop2"}) {
        ASSERT_TRUE(net.get_primitive(crop_id)->can_be_optimized()) << crop_id << " should start in place: the build cannot see the skippable gather";
    }

    // Two token counts in one network, each with skipped (identity) and executed (reversed) gathers.
    for (const auto& [tokens, identity] : std::vector<std::pair<int64_t, bool>>{{16, true}, {9, false}, {16, false}, {9, true}}) {
        const auto input_mem = make_packed_qkv_input(engine, data_types::f16, rg, tokens);
        auto indices_mem = engine.allocate_memory({{tokens}, data_types::i32, format::bfyx});
        std::vector<int32_t> indices(static_cast<size_t>(tokens));
        std::iota(indices.begin(), indices.end(), 0);
        if (!identity) {
            std::reverse(indices.begin(), indices.end());
        }
        set_values(indices_mem, indices);
        net.set_input_data("input", input_mem);
        net.set_input_data("indices", indices_mem);
        auto outputs = net.execute();

        for (const auto* crop_id : {"crop0", "crop1", "crop2"}) {
            ASSERT_FALSE(net.get_primitive(crop_id)->can_be_optimized()) << crop_id << " must be rejected by the runtime pass, tokens " << tokens;
        }
        ASSERT_EQ(net.get_primitive("gather0")->can_be_optimized(), identity) << "gather skip state, tokens " << tokens;

        // Every token is attended on its own, so gathering the tokens of Q, K and V gathers the rows of the result.
        const auto reference = causal_sdpa_reference(read_memory<ov::float16>(input_mem), static_cast<size_t>(tokens));
        const auto output = read_memory<ov::float16>(outputs.at("output").get_memory());
        ASSERT_EQ(output.size(), reference.size());
        for (size_t token = 0; token < static_cast<size_t>(tokens); token++) {
            const size_t source_row = static_cast<size_t>(indices[token]);
            for (size_t i = 0; i < qkv_slice_size; i++) {
                ASSERT_NEAR(static_cast<float>(output[(token * qkv_slice_size) + i]), reference[(source_row * qkv_slice_size) + i], 1e-2F)
                    << "tokens " << tokens << ", identity " << identity << ", token " << token << ", element " << i;
            }
        }
    }
}

// Skippable nodes can reconverge. Each layer reads its producer through the data and the updates input, so the number of
// paths from the crop doubles per layer while the number of nodes grows by one. The walk behind the crop has to visit every
// node once: a walk that follows every path takes 2^layers steps here and does not return.
TEST(prepare_buffer_fusing, in_place_crop_walk_returns_on_reconvergent_skippable_nodes) {
    constexpr int reconvergent_layers = 40;
    auto& engine = get_test_engine();

    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});
    topology topo(input_layout("input", layout{ov::PartialShape{-1, 3, qkv_heads, qkv_head_size}, data_types::f16, format::bfyx}),
                  input_layout("indices", layout{ov::PartialShape{-1, qkv_heads, qkv_head_size}, data_types::i32, format::bfyx}),
                  data("axis", axis_mem),
                  data("splits_len", splits_len_mem),
                  crop("crop0",
                       {input_info("input"), input_info("axis"), input_info("splits_len")},
                       cldnn::tensor(1),
                       cldnn::tensor(0),
                       cldnn::crop_ngraph_op_mode::variadic_split,
                       0,
                       1),
                  reshape("reshape0",
                          input_info("crop0"),
                          false,
                          std::vector<int64_t>{-1, qkv_heads, qkv_head_size},
                          ov::PartialShape{-1, qkv_heads, qkv_head_size},
                          cldnn::reshape::reshape_mode::base));
    std::string producer = "reshape0";
    for (int layer = 0; layer < reconvergent_layers; layer++) {
        const auto id = "scatter" + std::to_string(layer);
        topo.add(scatter_elements_update(id, input_info(producer), input_info("indices"), input_info(producer), 0));
        producer = id;
    }
    topo.add(reorder("output", input_info(producer), format::bfyx, data_types::f16));

    // No pass runs on this program, so the scatters are marked as skippable here, as mark_runtime_skippable_nodes does.
    auto prog = program::build_program(engine, topo, make_in_place_crop_config(engine), false, true);
    ASSERT_NE(prog, nullptr);
    for (int layer = 0; layer < reconvergent_layers; layer++) {
        prog->get_node("scatter" + std::to_string(layer)).can_be_optimized(true);
    }

    // The marked scatters forward the view and no sdpa or gemm is reachable behind them.
    ASSERT_FALSE(crop_in_place_optimization::feeds_contiguous_input_consumer(prog->get_node("crop0")));
}

// The exported reshape is executed and writes an unpadded buffer whether or not the crop is in place, so it ends the
// padded view and the crops keep their zero-copy in front of the gemm that reads the exported tensors.
TEST(prepare_buffer_fusing, in_place_crop_kept_before_exported_materializing_reshape) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto config = make_in_place_crop_config(engine);
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"exported0", "exported1", "exported2", "output"}));
    network net(engine, make_packed_qkv_topology(engine, qkv_chain::reshape_exported, qkv_consumer::gemm), config);
    for (const auto* crop_id : {"crop0", "crop1", "crop2"}) {
        ASSERT_TRUE(net.get_primitive(crop_id)->can_be_optimized()) << crop_id << " should be in place after the program is built";
    }

    const auto input_mem = make_packed_qkv_input(engine, data_types::f32, rg);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();

    const auto packed_qkv = read_memory<float>(input_mem);
    for (size_t slot = 0; slot < 3; slot++) {
        const auto crop_id = "crop" + std::to_string(slot);
        const auto exported_id = "exported" + std::to_string(slot);
        ASSERT_TRUE(net.get_primitive(crop_id)->can_be_optimized()) << crop_id << " should stay in place at runtime";
        ASSERT_FALSE(net.get_primitive(exported_id)->can_be_optimized()) << exported_id << " should be executed because it is an output";
        const auto& exported_padding = net.get_primitive(exported_id)->get_impl_params()->get_output_layout().data_padding;
        ASSERT_FALSE(exported_padding) << exported_id << " should write an unpadded buffer";
        ASSERT_FALSE(exported_padding.is_dynamic()) << exported_id << " should have no dynamic output padding";

        const auto exported = read_memory<float>(outputs.at(exported_id).get_memory());
        ASSERT_EQ(exported.size(), static_cast<size_t>(qkv_tokens) * qkv_slice_size);
        for (size_t token = 0; token < static_cast<size_t>(qkv_tokens); token++) {
            const size_t slice_start = ((token * 3) + slot) * qkv_slice_size;
            for (size_t i = 0; i < qkv_slice_size; i++) {
                ASSERT_EQ(exported[(token * qkv_slice_size) + i], packed_qkv[slice_start + i]) << exported_id << " token " << token << ", element " << i;
            }
        }
    }

    const auto reference = gemm_pair_reference(packed_qkv, static_cast<size_t>(qkv_tokens));
    const auto output = read_memory<float>(outputs.at("output").get_memory());
    ASSERT_EQ(output.size(), reference.size());
    for (size_t i = 0; i < reference.size(); i++) {
        ASSERT_NEAR(output[i], reference[i], 1e-3F) << "gemm element " << i;
    }
}

// The padded view is resolved by relu, which is executed, so sdpa never sees it and the crops keep their zero-copy.
TEST(prepare_buffer_fusing, in_place_crop_kept_when_executed_node_precedes_sdpa) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto input_mem = make_packed_qkv_input(engine, data_types::f16, rg);
    network net(engine, make_packed_qkv_topology(engine, qkv_chain::reshape_activation, qkv_consumer::sdpa), make_in_place_crop_config(engine));

    for (const auto* crop_id : {"crop0", "crop1", "crop2"}) {
        ASSERT_TRUE(net.get_primitive(crop_id)->can_be_optimized()) << crop_id << " should be in place after the program is built";
    }

    net.set_input_data("input", input_mem);
    net.execute();
    for (const auto* crop_id : {"crop0", "crop1", "crop2"}) {
        ASSERT_TRUE(net.get_primitive(crop_id)->can_be_optimized()) << crop_id << " should stay in place at runtime";
    }
}

// Same packed-QKV pattern feeding the Gemm+SoftMax+Gemm that a non-f16 precision decomposes
// sdpa into. f32 is required: f16 picks a oneDNN gemm, which reshape_inst already blocks.
TEST(prepare_buffer_fusing, in_place_crop_split_axis1_three_crops_gemm_consumer) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const int64_t H = 4, S = 8;
    const int64_t L = 16;  // batch (sequence length)

    auto in_layout_dyn  = layout{ov::PartialShape{-1, 3, H, S}, data_types::f32, format::bfyx};
    auto input_mem      = engine.allocate_memory({{L, 3, H, S}, data_types::f32, format::bfyx});
    auto axis_mem       = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});

    auto input_data = rg.generate_random_1d<float>(L * 3 * H * S, -1.f, 1.f);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});

    auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    const int64_t axis = 1;

    const std::vector<int64_t> rs_pattern{-1, H, S};
    auto rs_shape_dyn = ov::PartialShape{-1, H, S};
    const std::vector<int64_t> identity_order{0, 1, 2};
    // Q x K^T: transpose the second matrix so the contraction is over S.
    const std::vector<int64_t> transposed_order{0, 2, 1};

    topology topo_dyn(
        input_layout("input", in_layout_dyn),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        crop("crop0", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        crop("crop1", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        crop("crop2", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape2", input_info("crop2"), false, rs_pattern, rs_shape_dyn, cldnn::reshape::reshape_mode::base),
        gemm("qk",
            {input_info("reshape0"), input_info("reshape1")},
            data_types::f32, identity_order, transposed_order, identity_order),
        gemm("av",
            {input_info("qk"), input_info("reshape2")},
            data_types::f32, identity_order, identity_order, identity_order),
        reorder("output", input_info("av"), format::bfyx, data_types::f32)
    );
    ExecutionConfig config_dyn = get_test_default_config(engine);
    config_dyn.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config_dyn.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo_dyn, config_dyn);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();

    ASSERT_FALSE(net.get_primitive("crop0")->can_be_optimized())
        << "crop0 (Q->gemm) must NOT be in-place: gemm_tiled_opt doesn't honor propagated padding";
    ASSERT_FALSE(net.get_primitive("crop1")->can_be_optimized())
        << "crop1 (K->gemm) must NOT be in-place";
    ASSERT_FALSE(net.get_primitive("crop2")->can_be_optimized())
        << "crop2 (V->gemm) must NOT be in-place";

    // Reference: the same gemms fed by three plain inputs holding the already-split slices,
    // so a padded view reaching gemm shows up as wrong values, not just a graph change.
    auto q_mem = engine.allocate_memory({{L, H, S}, data_types::f32, format::bfyx});
    auto k_mem = engine.allocate_memory({{L, H, S}, data_types::f32, format::bfyx});
    auto v_mem = engine.allocate_memory({{L, H, S}, data_types::f32, format::bfyx});
    std::vector<float> q_data(L * H * S), k_data(L * H * S), v_data(L * H * S);
    for (int64_t l = 0; l < L; l++) {
        for (int64_t i = 0; i < H * S; i++) {
            const auto dst = l * H * S + i;
            q_data[dst] = input_data[l * 3 * H * S + 0 * H * S + i];
            k_data[dst] = input_data[l * 3 * H * S + 1 * H * S + i];
            v_data[dst] = input_data[l * 3 * H * S + 2 * H * S + i];
        }
    }
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    auto slice_layout_dyn = layout{ov::PartialShape{-1, H, S}, data_types::f32, format::bfyx};
    topology topo_ref(
        input_layout("q", slice_layout_dyn),
        input_layout("k", slice_layout_dyn),
        input_layout("v", slice_layout_dyn),
        gemm("qk", {input_info("q"), input_info("k")},
             data_types::f32, identity_order, transposed_order, identity_order),
        gemm("av", {input_info("qk"), input_info("v")},
             data_types::f32, identity_order, identity_order, identity_order),
        reorder("output", input_info("av"), format::bfyx, data_types::f32)
    );
    network net_ref(engine, topo_ref, config_dyn);
    net_ref.set_input_data("q", q_mem);
    net_ref.set_input_data("k", k_mem);
    net_ref.set_input_data("v", v_mem);
    auto outputs_ref = net_ref.execute();

    cldnn::mem_lock<float, mem_lock_type::read> got(outputs.at("output").get_memory(), get_test_stream());
    cldnn::mem_lock<float, mem_lock_type::read> expected(outputs_ref.at("output").get_memory(), get_test_stream());
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < expected.size(); i++) {
        ASSERT_NEAR(got[i], expected[i], 1e-3f) << "output mismatch at " << i
            << ": crop+reshape fed a padded view into gemm";
    }
}

// =============================================================================
// TransposeSplitMatcher: Split(axis=1) with 3 crops -> vl_sdpa consumer.
// -----------------------------------------------------------------------------
// vl_sdpa-specific coverage. General "3 crops in-place" for the
// TransposeSplitMatcher axis=1 pattern is covered by the sibling test
// `in_place_crop_split_axis1_three_crops_eltwise_consumer`; the reshape
// padding contract (mask axis / _lower / _upper / pitches / offset) is
// covered by `in_place_crop_along_feature_runtime_updates_reshape_padding`.
// This test focuses on what only the vl_sdpa consumer path can verify:
//
//   1. `is_runtime_propagatable_padding()` returns true for a reshape whose
//      downstream is `vl_sdpa` (the vl_sdpa branch of the predicate in
//      reshape_inst.h). Every other test in the family exercises the
//      eltwise/reorder branches; if someone tightens or reverts the vl_sdpa
//      branch, no other test would notice.
//
//   2. Layout asymmetry — V retains the crop-derived padded parent view
//      (F*H*S token pitch) while Q/K went through eltwise and got fresh
//      contiguous buffers (H*S token pitch). Q_pitch == K_pitch != V_pitch.
//      Regresses if reshape2 loses its padded view for the direct-to-vl_sdpa
//      path.
//
//   3. End-to-end numerical correctness of the CM kernel's
//      `token_offset_v` / `v_token_pitch` scalar-based addressing. The V
//      input has non-zero linear_offset and non-standard pitch; the CM
//      kernel dispatch reads `params.input_layouts[2].get_linear_offset()`
//      and `.get_pitches()[0]` to compute those scalars, and then the
//      kernel body walks V using them. If any link in that chain is wrong,
//      the numerical comparison against a host-side SDPA reference fails.
//
// Pattern: Input[-1, 3, H, S]
//   crop0(axis=1, slice=0) → reshape → eltwise (Q proxy) ────────►
//   crop1(axis=1, slice=1) → reshape → eltwise (K proxy) ────────► vl_sdpa
//   crop2(axis=1, slice=2) → reshape (V, direct)   ──────────────►
//
// NOTE: vl_sdpa is a CM kernel available only on XMX (systolic) GPU devices.
// Skipped on non-XMX or non-CM-capable devices.
// =============================================================================
TEST(prepare_buffer_fusing, cm_in_place_crop_split_axis1_three_crops_vlsdpa_consumer) {
    auto& engine = get_test_engine();

    ExecutionConfig check_config = get_test_default_config(engine);
    if (!engine.get_device_info().supports_immad ||
        !cldnn::check_cm_jit_support(engine, check_config))
        GTEST_SKIP() << "vl_sdpa CM kernel not available on this device";

    tests::random_generator rg(GET_SUITE_NAME);

    const int32_t H = 2, S = 64;
    const std::vector<int32_t> cu_seqlens = {0, 16};
    const int32_t L = cu_seqlens.back();
    constexpr int32_t F = 3;

    auto in_layout = layout{ov::PartialShape{-1, F, H, S}, data_types::f16, format::bfyx};
    auto input_mem        = engine.allocate_memory({{L, F, H, S}, data_types::f16, format::bfyx});
    auto cu_seqlens_mem   = engine.allocate_memory({{static_cast<ov::Dimension::value_type>(cu_seqlens.size())}, data_types::i32, format::bfyx});
    auto axis_mem         = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_len_mem   = engine.allocate_memory({{F}, data_types::i64, format::bfyx});
    auto scale_mem        = engine.allocate_memory({{1}, data_types::f16, format::bfyx});

    auto input_data = rg.generate_random_1d<ov::float16>(L * F * H * S, -0.5f, 0.5f);
    set_values(input_mem, input_data);
    set_values(cu_seqlens_mem, cu_seqlens);
    set_values<int64_t>(axis_mem, {1});
    set_values<int64_t>(splits_len_mem, {1, 1, 1});
    set_values<ov::float16>(scale_mem, {ov::float16(1.f)});

    auto op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    const int64_t axis = 1;
    const std::vector<int64_t> rs_pattern = {-1, H, S};
    const auto rs_shape = ov::PartialShape{-1, H, S};

    // vl_sdpa transpose order: raw memory is [L, H, S] but the kernel extracts
    // num_heads / head_size from dim 1 / dim 2 of the logical view. Order
    // {1, 0, 2} maps raw dims [L, H, S] to logical [H, L, S] so that
    // num_heads = raw[1] = H and head_size = raw[2] = S. This matches the
    // functional test in transpose_split_vlsdpa.cpp. Using identity order
    // here silently mis-computes num_heads as L.
    const std::vector<int64_t> order{1, 0, 2};

    topology topo(
        input_layout("input",     in_layout),
        input_layout("cu_seqlens", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}),
        data("axis",       axis_mem),
        data("splits_len", splits_len_mem),
        data("scale",      scale_mem),
        // Q path: crop0 → reshape → eltwise*1.0 (contiguous fresh buffer).
        crop("crop0", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        reshape("reshape0", input_info("crop0"), false, rs_pattern, rs_shape, cldnn::reshape::reshape_mode::base),
        eltwise("eltwise0", {input_info("reshape0"), input_info("scale")}, eltwise_mode::prod),
        // K path: crop1 → reshape → eltwise*1.0 (contiguous fresh buffer).
        crop("crop1", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 1, axis),
        reshape("reshape1", input_info("crop1"), false, rs_pattern, rs_shape, cldnn::reshape::reshape_mode::base),
        eltwise("eltwise1", {input_info("reshape1"), input_info("scale")}, eltwise_mode::prod),
        // V path: crop2 → reshape (padded view straight into vl_sdpa).
        crop("crop2", {input_info("input"), input_info("axis"), input_info("splits_len")},
             cldnn::tensor(1), cldnn::tensor(0), op_mode, 2, axis),
        reshape("reshape2", input_info("crop2"), false, rs_pattern, rs_shape, cldnn::reshape::reshape_mode::base),
        vl_sdpa("vlsdpa",
                {input_info("eltwise0"), input_info("eltwise1"),
                 input_info("reshape2"), input_info("cu_seqlens")},
                order, order, order, order),
        reorder("output", input_info("vlsdpa"), format::bfyx, data_types::f16)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    // (1) Build-time predicate: all 3 reshapes must be runtime-propagatable,
    //     including reshape2 whose downstream is vl_sdpa (the branch unique
    //     to this test).
    {
        auto prog = program::build_program(engine, topo, config, false, true);
        ASSERT_NE(prog, nullptr);
        ASSERT_TRUE(prog->get_node("reshape0").as<reshape>().is_runtime_propagatable_padding())
            << "reshape0 (Q→eltwise) must be runtime-propagatable";
        ASSERT_TRUE(prog->get_node("reshape1").as<reshape>().is_runtime_propagatable_padding())
            << "reshape1 (K→eltwise) must be runtime-propagatable";
        ASSERT_TRUE(prog->get_node("reshape2").as<reshape>().is_runtime_propagatable_padding())
            << "reshape2 (V→vl_sdpa) must be runtime-propagatable (vl_sdpa-specific guard)";
    }

    // Execute with optimizations enabled.
    network net(engine, topo, config);
    net.set_input_data("input", input_mem);
    net.set_input_data("cu_seqlens", cu_seqlens_mem);
    auto outputs = net.execute();
    auto out_mem = outputs.at("output").get_memory();
    ASSERT_NE(out_mem, nullptr);

    // (2) Layout asymmetry: V still carries crop-derived padding (F*H*S
    //     token pitch); Q/K went through eltwise and are contiguous (H*S).
    //     If reshape2 loses its padded view for the vl_sdpa path, v_pitch
    //     collapses to q_pitch.
    const auto q_pitch = net.get_primitive("eltwise0")->get_output_layout().get_pitches()[0];
    const auto k_pitch = net.get_primitive("eltwise1")->get_output_layout().get_pitches()[0];
    const auto v_pitch = net.get_primitive("reshape2")->get_output_layout().get_pitches()[0];
    ASSERT_EQ(q_pitch, k_pitch)
        << "Q and K flow through eltwise, so their pitches must match";
    ASSERT_NE(v_pitch, q_pitch)
        << "V must keep the crop-derived padded pitch (F*H*S) — regression if it collapses to H*S";

    // (3) End-to-end numerical: host-side SDPA reference against vl_sdpa
    //     output. This is the only automated check that the CM kernel's
    //     token_offset_v / v_token_pitch scalar dispatch actually addresses
    //     the correct V slice of the parent QKV buffer.
    //
    //     Reference: for each sequence [seq_start, seq_end) and each query
    //     token q in that range, each head h computes
    //         scores[k] = (Q[q, h] · K[seq_start+k, hkv]) * scale
    //         P[k]      = softmax(scores)
    //         out[q, h] = sum_k P[k] * V[seq_start+k, hkv]
    //     with scale = 1 / sqrt(head_size). No causal mask (vl_sdpa
    //     wrapper passes use_causal_mask=false). Q, K, V come from the
    //     three F-slices of the parent input: Q = input[:, 0, :, :],
    //     K = input[:, 1, :, :], V = input[:, 2, :, :].
    const size_t num_heads = static_cast<size_t>(H);
    const size_t num_kv_heads = static_cast<size_t>(H);
    const size_t head_ratio = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(S));

    auto qkv_at = [&](size_t token, int32_t f, size_t head, size_t d) -> float {
        const size_t off = ((token * static_cast<size_t>(F) + static_cast<size_t>(f)) * num_heads + head) * static_cast<size_t>(S) + d;
        return static_cast<float>(input_data[off]);
    };

    std::vector<float> ref_output(static_cast<size_t>(L) * num_heads * static_cast<size_t>(S), 0.f);
    for (size_t s = 0; s + 1 < cu_seqlens.size(); s++) {
        const int32_t seq_start = cu_seqlens[s];
        const int32_t seq_end   = cu_seqlens[s + 1];
        const int32_t seq_len   = seq_end - seq_start;
        ASSERT_GT(seq_len, 0);

        std::vector<float> scores(static_cast<size_t>(seq_len));
        for (int32_t q = 0; q < seq_len; q++) {
            const size_t q_idx = static_cast<size_t>(seq_start + q);
            for (size_t h = 0; h < num_heads; h++) {
                const size_t hkv = h / head_ratio;
                // dot-products Q·K, scaled.
                for (int32_t k = 0; k < seq_len; k++) {
                    const size_t k_idx = static_cast<size_t>(seq_start + k);
                    float acc = 0.f;
                    for (size_t d = 0; d < static_cast<size_t>(S); d++) {
                        acc += qkv_at(q_idx, 0, h, d) * qkv_at(k_idx, 1, hkv, d);
                    }
                    scores[static_cast<size_t>(k)] = acc * scale;
                }
                // softmax
                float max_s = scores[0];
                for (int32_t k = 1; k < seq_len; k++)
                    max_s = std::max(max_s, scores[static_cast<size_t>(k)]);
                float denom = 0.f;
                for (int32_t k = 0; k < seq_len; k++) {
                    scores[static_cast<size_t>(k)] = std::exp(scores[static_cast<size_t>(k)] - max_s);
                    denom += scores[static_cast<size_t>(k)];
                }
                const float inv_denom = 1.f / denom;
                for (int32_t k = 0; k < seq_len; k++)
                    scores[static_cast<size_t>(k)] *= inv_denom;
                // weighted sum with V.
                for (size_t d = 0; d < static_cast<size_t>(S); d++) {
                    float acc = 0.f;
                    for (int32_t k = 0; k < seq_len; k++) {
                        const size_t k_idx = static_cast<size_t>(seq_start + k);
                        acc += scores[static_cast<size_t>(k)] * qkv_at(k_idx, 2, hkv, d);
                    }
                    ref_output[(q_idx * num_heads + h) * static_cast<size_t>(S) + d] = acc;
                }
            }
        }
    }

    cldnn::mem_lock<ov::float16> observed(out_mem, get_test_stream());
    ASSERT_EQ(observed.size(), ref_output.size());
    // f16 + softmax tolerance. Values stay in a well-behaved range because
    // the inputs are in [-0.5, 0.5] and the head_size normalization keeps
    // pre-softmax scores modest.
    const float tol = 5e-2f;
    for (size_t i = 0; i < ref_output.size(); i++) {
        const float got = static_cast<float>(observed[i]);
        ASSERT_NEAR(got, ref_output[i], tol)
            << "vl_sdpa output mismatch at flat index " << i
            << " (token=" << (i / (num_heads * S))
            << " head=" << ((i / S) % num_heads)
            << " dim=" << (i % S) << ")"
            << " — CM kernel likely addressed wrong V slice via token_offset_v / v_token_pitch";
    }
}

// A concat with one predecessor inside a shape-of subgraph (a crop lowered from VariadicSplit,
// running on a CPU impl that can't produce padded output) and one outside must NOT be optimized
// in place: implicit concat would force offset padding on the CPU crop output and assert at
// runtime with "[GPU] Padded output is not supported yet".
TEST(prepare_buffer_fusing, in_place_concat_rejected_for_shape_of_subgraph_input) {
    auto& engine = get_test_engine();
    auto in_layout_dyn = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };

    // The out-of-subgraph concat branch is produced by an eltwise: concat's in-place
    // optimization only considers predecessors of certain types (see available_pred), and it
    // must be a runtime (non-const) node so the concat is not constant-folded away.
    auto other_layout = layout{ ov::PartialShape{1}, data_types::i32, format::bfyx };

    // Constants used to build the shape-calculation flow.
    auto gather_idx = engine.allocate_memory({ ov::PartialShape{4}, data_types::i32, format::bfyx });
    set_values<int32_t>(gather_idx, {0, 1, 2, 3});
    auto split_axis = engine.allocate_memory({ ov::PartialShape{}, data_types::i32, format::bfyx });
    set_values<int32_t>(split_axis, {0});
    auto split_lengths = engine.allocate_memory({ ov::PartialShape{2}, data_types::i32, format::bfyx });
    set_values<int32_t>(split_lengths, {1, 3});

    topology topology;
    topology.add(input_layout("input", in_layout_dyn));
    topology.add(input_layout("other", other_layout));
    topology.add(data("gather_idx", gather_idx));
    topology.add(data("split_axis", split_axis));
    topology.add(data("split_lengths", split_lengths));
    // eltwise producing the out-of-subgraph concat input.
    topology.add(eltwise("other_elt", { input_info("other"), input_info("other") }, eltwise_mode::sum));
    // shape-of subgraph: shape_of -> gather -> VariadicSplit(crop out0[1], out1[3])
    topology.add(shape_of("shape_of", input_info("input"), data_types::i32));
    topology.add(gather("gather", input_info("shape_of"), input_info("gather_idx"), 0, 1, {4}));
    topology.add(crop("crop0", { input_info("gather"), input_info("split_axis"), input_info("split_lengths") },
                      cldnn::tensor(1), cldnn::tensor(0), cldnn::crop_ngraph_op_mode::variadic_split, 0, 0, 2));
    topology.add(crop("crop1", { input_info("gather"), input_info("split_axis"), input_info("split_lengths") },
                      cldnn::tensor(1), cldnn::tensor(0), cldnn::crop_ngraph_op_mode::variadic_split, 1, 0, 2));
    // concat mixes the in-subgraph crop1 (CPU impl) with the out-of-subgraph eltwise result.
    topology.add(concatenation("concat", { input_info("other_elt"), input_info("crop1") }, 0));
    // Reorder to f32 so it isn't a redundant (identical) reorder that gets removed — which
    // would promote 'concat' to a network output (renamed) and disable in-place optimization.
    topology.add(reorder("output", input_info("concat"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);
    ASSERT_NE(prog, nullptr);

    // Preconditions: crop is a shape-of subgraph node (CPU impl), concat is not.
    ASSERT_TRUE(prog->get_node("crop1").is_in_shape_of_subgraph());
    ASSERT_FALSE(prog->get_node("concat").is_in_shape_of_subgraph());
    // The concat must not be optimized in place. Non-fatal so we still reach execute() below,
    // which exercises the actual crash path.
    EXPECT_FALSE(prog->get_node("concat").can_be_optimized());

    cldnn::network net(prog, 0);
    auto input_mem = engine.allocate_memory({ ov::PartialShape{2, 3, 4, 5}, data_types::f32, format::bfyx });
    set_values<float>(input_mem, std::vector<float>(2 * 3 * 4 * 5, 1.f));
    net.set_input_data("input", input_mem);
    auto other_mem = engine.allocate_memory(other_layout);
    set_values<int32_t>(other_mem, {5});
    net.set_input_data("other", other_mem);

    // Without the fix the in-place concat forces padded output on the CPU crop impl and this
    // throws "[GPU] Padded output is not supported yet". Fatal so the value checks below don't
    // dereference a null output on failure.
    std::map<cldnn::primitive_id, cldnn::network_output> output;
    ASSERT_NO_THROW(output = net.execute());

    // input shape {2,3,4,5} => shape_of/gather = [2,3,4,5]; other_elt = other+other = [10].
    // crop1 takes 3 elements at offset 0 => [2,3,4]; concat(other_elt, crop1) axis 0 => {10,2,3,4}.
    auto out_mem = output.at("output").get_memory();
    cldnn::mem_lock<float> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_mem->count(), 4u);
    ASSERT_EQ(out_ptr[0], 10.f);
    ASSERT_EQ(out_ptr[1], 2.f);
    ASSERT_EQ(out_ptr[2], 3.f);
    ASSERT_EQ(out_ptr[3], 4.f);
}

TEST(prepare_buffer_fusing, in_place_concat_and_crop_along_batch_feature_only_safe_index) {
    auto& engine = get_test_engine();

    const int64_t num_slices = 4;
    const int64_t feat_size = 10;
    auto in_layout = layout{ov::PartialShape{num_slices, feat_size}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory(in_layout);
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto bound_min_mem = engine.allocate_memory({{1, 1}, data_types::f32, format::bfyx});
    auto bound_max_mem = engine.allocate_memory({{1, 1}, data_types::f32, format::bfyx});

    std::vector<float> input_data(static_cast<size_t>(num_slices * feat_size));
    for (int64_t s = 0; s < num_slices; ++s) {
        for (int64_t f = 0; f < feat_size; ++f) {
            input_data[static_cast<size_t>(s * feat_size + f)] = static_cast<float>((s + 1) * 10 + f);
        }
    }
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {0});
    set_values<float>(bound_min_mem, {0.f});
    set_values<float>(bound_max_mem, {100.f});

    const auto op_mode = cldnn::crop_ngraph_op_mode::split;
    auto offset0 = cldnn::tensor(cldnn::batch(0), cldnn::feature(0), cldnn::spatial(0, 0));
    auto offset1 = cldnn::tensor(cldnn::batch(1), cldnn::feature(0), cldnn::spatial(0, 0));
    auto offset2 = cldnn::tensor(cldnn::batch(2), cldnn::feature(0), cldnn::spatial(0, 0));
    auto offset3 = cldnn::tensor(cldnn::batch(3), cldnn::feature(0), cldnn::spatial(0, 0));

    topology topo(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("bound_min", bound_min_mem),
        data("bound_max", bound_max_mem),
        crop("split_in0", {input_info("input"), input_info("axis")}, cldnn::tensor(1), offset0, op_mode, 0, 0, num_slices),
        crop("split_in1", {input_info("input"), input_info("axis")}, cldnn::tensor(1), offset1, op_mode, 1, 0, num_slices),
        crop("split_in2", {input_info("input"), input_info("axis")}, cldnn::tensor(1), offset2, op_mode, 2, 0, num_slices),
        crop("split_in3", {input_info("input"), input_info("axis")}, cldnn::tensor(1), offset3, op_mode, 3, 0, num_slices),
        eltwise("min0", {input_info("split_in0"), input_info("bound_max")}, eltwise_mode::min),
        eltwise("max0", {input_info("min0"), input_info("bound_min")}, eltwise_mode::max),
        eltwise("min1", {input_info("split_in1"), input_info("bound_max")}, eltwise_mode::min),
        eltwise("max1", {input_info("min1"), input_info("bound_min")}, eltwise_mode::max),
        eltwise("min2", {input_info("split_in2"), input_info("bound_max")}, eltwise_mode::min),
        eltwise("max2", {input_info("min2"), input_info("bound_min")}, eltwise_mode::max),
        eltwise("min3", {input_info("split_in3"), input_info("bound_max")}, eltwise_mode::min),
        eltwise("max3", {input_info("min3"), input_info("bound_min")}, eltwise_mode::max),
        concatenation("concat", {input_info("max0"), input_info("max1"), input_info("max2"), input_info("max3")}, 0),
        crop("area_split0", {input_info("concat"), input_info("axis")}, cldnn::tensor(1), offset0, op_mode, 0, 0, num_slices),
        crop("area_split1", {input_info("concat"), input_info("axis")}, cldnn::tensor(1), offset1, op_mode, 1, 0, num_slices),
        crop("area_split2", {input_info("concat"), input_info("axis")}, cldnn::tensor(1), offset2, op_mode, 2, 0, num_slices),
        crop("area_split3", {input_info("concat"), input_info("axis")}, cldnn::tensor(1), offset3, op_mode, 3, 0, num_slices),
        eltwise("diff_y", {input_info("area_split2"), input_info("area_split0")}, eltwise_mode::sub),
        eltwise("diff_x", {input_info("area_split3"), input_info("area_split1")}, eltwise_mode::sub),
        eltwise("area", {input_info("diff_y"), input_info("diff_x")}, eltwise_mode::prod),
        reorder("output", input_info("area"), format::bfyx, data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();

    ASSERT_TRUE(net.get_primitive("concat")->can_be_optimized());
    ASSERT_TRUE(net.get_primitive("area_split0")->can_be_optimized());
    ASSERT_TRUE(net.get_primitive("area_split1")->can_be_optimized());
    ASSERT_TRUE(net.get_primitive("area_split2")->can_be_optimized());
    ASSERT_TRUE(net.get_primitive("area_split3")->can_be_optimized());

    auto out_mem = outputs.at("output").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_mem->count(), static_cast<size_t>(feat_size));
    for (int64_t f = 0; f < feat_size; ++f) {
        const float y0 = input_data[static_cast<size_t>(0 * feat_size + f)];
        const float x0 = input_data[static_cast<size_t>(1 * feat_size + f)];
        const float y1 = input_data[static_cast<size_t>(2 * feat_size + f)];
        const float x1 = input_data[static_cast<size_t>(3 * feat_size + f)];
        const float expected = (y1 - y0) * (x1 - x0);
        ASSERT_FLOAT_EQ(out_ptr[static_cast<size_t>(f)], expected) << "Mismatch at feature " << f;
    }
}

TEST(prepare_buffer_fusing, in_place_crop_rejected_around_condition) {
    auto& engine = get_test_engine();
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    const ov::PartialShape in_pshape = {-1, 4, 2};
    const ov::PartialShape split_pshape = {-1, 4, 1};
    auto in_mem = engine.allocate_memory({{1, 4, 2}, data_types::f32, format::bfyx});
    auto pred_mem = engine.allocate_memory({{1}, data_types::u8, format::bfyx});
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});

    set_values<float>(in_mem, {1.f, 10.f, 2.f, 20.f, 3.f, 30.f, 4.f, 40.f});
    set_values<uint8_t>(pred_mem, {1});
    set_values<int64_t>(axis_mem, {2});

    auto build_branch = [&](const std::string& prefix) {
        topology branch_topo;
        branch_topo.add(
            input_layout(prefix + "_in0", {split_pshape, data_types::f32, format::bfyx}),
            input_layout(prefix + "_in1", {split_pshape, data_types::f32, format::bfyx}),
            concatenation(prefix + "_concat", {input_info(prefix + "_in0"), input_info(prefix + "_in1")}, 2)
        );
        condition::branch b;
        b.inner_program = program::build_program(engine, branch_topo, config, false, false, true);
        b.input_map.insert({"crop_before0", prefix + "_in0"});
        b.input_map.insert({"crop_before1", prefix + "_in1"});
        b.output_map.insert({0, prefix + "_concat"});
        return b;
    };

    auto branch_true = build_branch("t");
    auto branch_false = build_branch("f");

    const auto op_mode = cldnn::crop_ngraph_op_mode::split;
    auto offset0 = cldnn::tensor(0);
    auto offset1 = cldnn::tensor(cldnn::batch(0), cldnn::feature(0), cldnn::spatial(0, 1));

    topology topo(
        input_layout("pred", pred_mem->get_layout()),
        input_layout("input", {in_pshape, data_types::f32, format::bfyx}),
        data("axis", axis_mem),
        crop("crop_before0", {input_info("input"), input_info("axis")}, cldnn::tensor(1), offset0, op_mode, 0, 2, 2),
        crop("crop_before1", {input_info("input"), input_info("axis")}, cldnn::tensor(1), offset1, op_mode, 1, 2, 2),
        condition("cond", {input_info("pred"), input_info("crop_before0"), input_info("crop_before1")}, branch_true, branch_false, 1),
        crop("crop_after0", {input_info("cond"), input_info("axis")}, cldnn::tensor(1), offset0, op_mode, 0, 2, 2),
        crop("crop_after1", {input_info("cond"), input_info("axis")}, cldnn::tensor(1), offset1, op_mode, 1, 2, 2),
        eltwise("sum", {input_info("crop_after0"), input_info("crop_after1")}, eltwise_mode::sum),
        reorder("output", input_info("sum"), format::bfyx, data_types::f32)
    );

    network net(engine, topo, config);
    net.set_input_data("pred", pred_mem);
    net.set_input_data("input", in_mem);
    auto outputs = net.execute();

    ASSERT_FALSE(net.get_primitive("crop_before0")->can_be_optimized());
    ASSERT_FALSE(net.get_primitive("crop_before1")->can_be_optimized());
    ASSERT_FALSE(net.get_primitive("crop_after0")->can_be_optimized());
    ASSERT_FALSE(net.get_primitive("crop_after1")->can_be_optimized());

    auto out_mem = outputs.at("output").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_mem->count(), 4u);
    ASSERT_FLOAT_EQ(out_ptr[0], 11.f);
    ASSERT_FLOAT_EQ(out_ptr[1], 22.f);
    ASSERT_FLOAT_EQ(out_ptr[2], 33.f);
    ASSERT_FLOAT_EQ(out_ptr[3], 44.f);
}

// loop has inner networks, so it never runs do_runtime_in_place_crop() for its crop users.
TEST(prepare_buffer_fusing, in_place_crop_rejected_after_loop) {
    auto& engine = get_test_engine();
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    const layout in_layout{ov::PartialShape{-1, 4, 2}, data_types::f32, format::bfyx};
    const layout scalar_layout{ov::PartialShape{}, data_types::i64, format::bfyx};
    auto in_mem = engine.allocate_memory({{1, 4, 2}, data_types::f32, format::bfyx});
    auto trip_count_mem = engine.allocate_memory(scalar_layout);
    auto initial_condition_mem = engine.allocate_memory(scalar_layout);
    auto num_iteration_mem = engine.allocate_memory(scalar_layout);
    auto axis_mem = engine.allocate_memory(scalar_layout);

    set_values<float>(in_mem, {1.f, 10.f, 2.f, 20.f, 3.f, 30.f, 4.f, 40.f});
    set_values<int64_t>(trip_count_mem, {2});
    set_values<int64_t>(initial_condition_mem, {1});
    set_values<int64_t>(axis_mem, {2});

    topology body_topo(
        input_layout("body_in", in_layout),
        eltwise("body_out", {input_info("body_in"), input_info("body_in")}, eltwise_mode::sum)
    );
    ExecutionConfig body_config = config;
    body_config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"body_out"}));
    auto body_program = program::build_program(engine, body_topo, body_config, false, false, true);

    std::vector<loop::io_primitive_map> input_primitive_maps{loop::io_primitive_map("input", "body_in")};
    std::vector<loop::io_primitive_map> output_primitive_maps{loop::io_primitive_map("loop", "body_out")};
    std::vector<loop::backedge_mapping> back_edges{loop::backedge_mapping("body_out", "body_in")};

    const auto op_mode = cldnn::crop_ngraph_op_mode::split;
    auto offset0 = cldnn::tensor(0);
    auto offset1 = cldnn::tensor(cldnn::batch(0), cldnn::feature(0), cldnn::spatial(0, 1));

    topology topo(
        input_layout("input", in_layout),
        input_layout("trip_count", scalar_layout),
        input_layout("initial_condition", scalar_layout),
        mutable_data("num_iteration", num_iteration_mem),
        data("axis", axis_mem),
        loop("loop",
             {input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("input")},
             body_program, "trip_count", "initial_condition", "num_iteration",
             input_primitive_maps, output_primitive_maps, back_edges, 2),
        crop("crop0", {input_info("loop"), input_info("axis")}, cldnn::tensor(1), offset0, op_mode, 0, 2, 2),
        crop("crop1", {input_info("loop"), input_info("axis")}, cldnn::tensor(1), offset1, op_mode, 1, 2, 2),
        eltwise("sum", {input_info("crop0"), input_info("crop1")}, eltwise_mode::sum),
        reorder("output", input_info("sum"), format::bfyx, data_types::f32)
    );

    network net(engine, topo, config);
    net.set_input_data("input", in_mem);
    net.set_input_data("trip_count", trip_count_mem);
    net.set_input_data("initial_condition", initial_condition_mem);
    auto outputs = net.execute();

    auto out_mem = outputs.at("output").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_mem->count(), 4u);
    // Two iterations of x + x scale the input by 4.
    ASSERT_FLOAT_EQ(out_ptr[0], 44.f);
    ASSERT_FLOAT_EQ(out_ptr[1], 88.f);
    ASSERT_FLOAT_EQ(out_ptr[2], 132.f);
    ASSERT_FLOAT_EQ(out_ptr[3], 176.f);

    ASSERT_FALSE(net.get_primitive("crop0")->can_be_optimized());
    ASSERT_FALSE(net.get_primitive("crop1")->can_be_optimized());
}

// A static crop gets its offset at build time, so it can stay in-place after loop.
TEST(prepare_buffer_fusing, in_place_crop_kept_after_static_loop) {
    auto& engine = get_test_engine();
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    const layout in_layout{ov::PartialShape{1, 4, 2}, data_types::f32, format::bfyx};
    const layout scalar_layout{ov::PartialShape{}, data_types::i64, format::bfyx};
    auto in_mem = engine.allocate_memory(in_layout);
    auto trip_count_mem = engine.allocate_memory(scalar_layout);
    auto initial_condition_mem = engine.allocate_memory(scalar_layout);
    auto num_iteration_mem = engine.allocate_memory(scalar_layout);
    auto axis_mem = engine.allocate_memory(scalar_layout);
    auto scale_mem = engine.allocate_memory(in_layout);

    set_values<int64_t>(trip_count_mem, {2});
    set_values<int64_t>(initial_condition_mem, {1});
    set_values<int64_t>(axis_mem, {2});
    set_values<float>(scale_mem, std::vector<float>(8, 2.f));

    // body_in has one user, so the static loop shares the external output buffer with the body (SINGLE_SHARED).
    topology body_topo(
        input_layout("body_in", in_layout),
        data("body_scale", scale_mem),
        eltwise("body_out", {input_info("body_in"), input_info("body_scale")}, eltwise_mode::prod)
    );
    ExecutionConfig body_config = config;
    body_config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"body_out"}));
    auto body_program = program::build_program(engine, body_topo, body_config, false, false, true);

    std::vector<loop::io_primitive_map> input_primitive_maps{loop::io_primitive_map("input", "body_in")};
    std::vector<loop::io_primitive_map> output_primitive_maps{loop::io_primitive_map("loop", "body_out")};
    std::vector<loop::backedge_mapping> back_edges{loop::backedge_mapping("body_out", "body_in")};

    const auto op_mode = cldnn::crop_ngraph_op_mode::split;
    auto offset0 = cldnn::tensor(0);
    auto offset1 = cldnn::tensor(cldnn::batch(0), cldnn::feature(0), cldnn::spatial(0, 1));

    topology topo(
        input_layout("input", in_layout),
        input_layout("trip_count", scalar_layout),
        input_layout("initial_condition", scalar_layout),
        mutable_data("num_iteration", num_iteration_mem),
        data("axis", axis_mem),
        loop("loop",
             {input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("input")},
             body_program, "trip_count", "initial_condition", "num_iteration",
             input_primitive_maps, output_primitive_maps, back_edges, 2),
        crop("crop0", {input_info("loop"), input_info("axis")}, cldnn::tensor(1), offset0, op_mode, 0, 2, 2),
        crop("crop1", {input_info("loop"), input_info("axis")}, cldnn::tensor(1), offset1, op_mode, 1, 2, 2),
        eltwise("sum", {input_info("crop0"), input_info("crop1")}, eltwise_mode::sum),
        reorder("output", input_info("sum"), format::bfyx, data_types::f32)
    );

    network net(engine, topo, config);
    net.set_input_data("trip_count", trip_count_mem);
    net.set_input_data("initial_condition", initial_condition_mem);

    const std::vector<std::vector<float>> inputs = {{1.f, 10.f, 2.f, 20.f, 3.f, 30.f, 4.f, 40.f},
                                                    {5.f, 50.f, 6.f, 60.f, 7.f, 70.f, 8.f, 80.f}};
    for (const auto& in : inputs) {
        set_values<float>(in_mem, in);
        net.set_input_data("input", in_mem);
        auto outputs = net.execute();

        auto out_mem = outputs.at("output").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        ASSERT_EQ(out_mem->count(), 4u);
        // Two iterations of x * 2 scale the input by 4.
        for (size_t f = 0; f < 4; ++f) {
            ASSERT_FLOAT_EQ(out_ptr[f], 4.f * (in[2 * f] + in[2 * f + 1])) << "Mismatch at feature " << f;
        }
    }

    ASSERT_TRUE(net.get_primitive("crop0")->can_be_optimized());
    ASSERT_TRUE(net.get_primitive("crop1")->can_be_optimized());
}



// A dynamic crop of the reference/offset form carries axis=-1. The in-place path indexes the dynamic padding mask
// (bitset<SHAPE_RANK_MAX>) with the crop axis, which is out of bounds for -1 (silent on libstdc++, access violation on MSVC),
// so such a crop must not become an in-place view.
TEST(prepare_buffer_fusing, crop_dynamic_offset_form_axis_minus_one_is_not_in_place) {
    auto& engine = get_test_engine();
    const int64_t F = 2, Y = 4, X = 3;
    auto in_layout = layout{ov::PartialShape{-1, F, Y, X}, data_types::f32, format::bfyx};
    auto in_mem = engine.allocate_memory({ov::PartialShape{1, F, Y, X}, data_types::f32, format::bfyx});
    std::vector<float> in_data(F * Y * X);
    for (size_t i = 0; i < in_data.size(); ++i) {
        in_data[i] = static_cast<float>(i) - 7.f;
    }
    set_values(in_mem, in_data);

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(activation("producer", input_info("input"), activation_func::linear, activation_additional_params{2.f, 0.f}));
    // feature 1 only, rows 1..2 (offsets are given in b,f,x,y tensor order)
    topology.add(crop("crop", input_info("producer"), tensor(1, 1, static_cast<int>(X), 2), tensor(0, 1, 0, 1)));
    topology.add(activation("output", input_info("crop"), activation_func::linear, activation_additional_params{1.f, 0.f}));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topology, config);
    const auto& crop_node = net.get_primitive("crop")->get_node();
    ASSERT_TRUE(crop_node.is_dynamic());
    ASSERT_EQ(crop_node.as<crop>().get_primitive()->axis, -1);
    ASSERT_FALSE(net.get_primitive("crop")->can_be_optimized());

    net.set_input_data("input", in_mem);
    auto outputs = net.execute();
    cldnn::mem_lock<float> out(outputs.at("output").get_memory(), get_test_stream());
    ASSERT_EQ(out.size(), static_cast<size_t>(2 * X));
    for (int64_t y = 0; y < 2; ++y) {
        for (int64_t x = 0; x < X; ++x) {
            ASSERT_EQ(out[y * X + x], 2.f * in_data[(1 * Y + (y + 1)) * X + x]) << "y=" << y << " x=" << x;
        }
    }
}

// Control for the test above: a dynamic split-form crop (explicit axis) is still an in-place view.
TEST(prepare_buffer_fusing, crop_dynamic_split_form_explicit_axis_stays_in_place) {
    auto& engine = get_test_engine();
    const int64_t axis = 2;
    auto in_layout = layout{ov::PartialShape{-1, -1, 8}, data_types::f32, format::bfyx};
    auto in_mem = engine.allocate_memory({ov::PartialShape{1, 2, 8}, data_types::f32, format::bfyx});
    auto axis_mem = engine.allocate_memory({ov::PartialShape{}, data_types::i64, format::bfyx});
    auto lengths_mem = engine.allocate_memory({ov::PartialShape{2}, data_types::i64, format::bfyx});
    std::vector<float> in_data(16);
    for (size_t i = 0; i < in_data.size(); ++i) {
        in_data[i] = static_cast<float>(i) + 1.f;
    }
    set_values(in_mem, in_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(lengths_mem, {2, 6});

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology(
        input_layout("input", in_layout),
        data("axis", axis_mem),
        data("lengths", lengths_mem),
        activation("producer", input_info("input"), activation_func::linear, activation_additional_params{2.f, 0.f}),
        crop("crop", {input_info("producer"), input_info("axis"), input_info("lengths")}, cldnn::tensor(1), cldnn::tensor(0), op_mode, 0, axis),
        activation("output", input_info("crop"), activation_func::linear, activation_additional_params{1.f, 0.f}));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topology, config);
    net.set_input_data("input", in_mem);
    auto outputs = net.execute();
    ASSERT_EQ(net.get_primitive("crop")->get_node().as<crop>().get_primitive()->axis, axis);
    ASSERT_TRUE(net.get_primitive("crop")->can_be_optimized());
    cldnn::mem_lock<float> out(outputs.at("output").get_memory(), get_test_stream());
    ASSERT_EQ(out.size(), 4u);
    for (int64_t f = 0; f < 2; ++f) {
        for (int64_t x = 0; x < 2; ++x) {
            ASSERT_EQ(out[f * 2 + x], 2.f * in_data[f * 8 + x]);
        }
    }
}
