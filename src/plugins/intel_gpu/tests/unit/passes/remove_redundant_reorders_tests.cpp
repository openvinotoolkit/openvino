// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "random_generator.hpp"

#include "intel_gpu/runtime/engine.hpp"

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "data_inst.h"
#include "convolution_inst.h"
#include "reorder_inst.h"
#include "softmax_inst.h"
#include "reduce_inst.h"
#include "fully_connected_inst.h"
#include "permute_inst.h"
#include "reshape_inst.h"
#include "activation_inst.h"
#include "mvn_inst.h"
#include "concatenation_inst.h"
#include "shape_of_inst.h"
#include "arg_max_min_inst.h"
#include "gather_inst.h"
#include "select_inst.h"
#include "pass_manager.h"
#include "to_string_utils.h"

#include "program_wrapper.h"

#include <memory>

using namespace cldnn;
using namespace ::tests;

TEST(remove_redundant_reorders, remove_dep_dynamic) {
    // Topology:
    // convolution -> reorder -> softmax
    //
    // Expectation:
    // The preferred format of convolution should be selected as b_fs_yx_fsv16 (reorder_inputs)
    // A new reorder that converts to bfyx should be inserted after convolution (reorder_inputs)
    // In reorders, output format of dependency reorder should be saved as output_format of orginial reorder (remove_redundant_reorders)

    auto& engine = get_test_engine();
    auto input_layout_dynamic = layout{ov::PartialShape{1, 3, ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                                       data_types::f16, format::bfyx};
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 3, 224, 224 } });
    auto weights = engine.allocate_memory({ data_types::f16, format::bfyx, { 64, 3, 7, 7 } });

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(reorder("reorder", input_info("conv"), format::any, data_types::f32));
    topology.add(softmax("softmax", input_info("reorder"), 1));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    network.execute();

    auto prog = network.get_program();
    ASSERT_NE(prog, nullptr);
    auto& softmax_node = prog->get_node("softmax");
    auto softmax_layout = softmax_node.get_output_layout();

    ASSERT_EQ(softmax_layout.format.value, format::bfyx);
}

TEST(remove_redundant_reorders, optimize_fsv16_to_bfyx) {
    // Topology:
    // reorder(b_fs_yx_fsv16) -> reduce(b_fs_yx_fsv16) -> fully_connected(bfyx)
    //
    // Expectation:
    // Reorder that converts b_fs_yx_fsv16 to bfyx is added between reduce and fc (add_required_reorders)
    // If it is post_optimize_graph phase and the batch size of reorder output layout is not 1,
    // reorder optimization (b_fs_yx_fsv16->bfyx when spatials are eqaul to 1) is skipped (remove_redundant_reorders)
    // So there should be no upper padding for feature dim of FC's input layout

    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1080, 7, 7 } });
    auto weights = engine.allocate_memory({ data_types::f32, format::bfyx, { 1001, 1080, 1, 1 } });

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", input->get_layout()));
    topology.add(reorder("reorder", input_info("input"), format::b_fs_yx_fsv16, data_types::f32));
    topology.add(reduce("reduce", input_info("reorder"), reduce_mode::min, {2, 3}, true));
    topology.add(fully_connected("fc", input_info("reduce"), "weights"));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    network.execute();

    auto prog = network.get_program();
    ASSERT_NE(prog, nullptr);
    auto& fc_node = prog->get_node("fc");
    auto fc_in_layout = fc_node.get_input_layouts();
    ASSERT_EQ(fc_in_layout.front().data_padding._upper_size[1], 0);
}

TEST(remove_redundant_reorders, skip_reorder_fusing_when_sibling_not_support_padding) {
    // Reorder fusing with padding in remove_redundant_reorders pass should check all sibiling nodes whether they support padding or not.
    // This test case has two reorders after convolution and one has padding. This reorder shouldn't be fused in the pass.
    // Reference model : Enhance3-lite

    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::f16, format::bfyx, { 2, 32, 480, 270 } });
    auto weights = engine.allocate_memory({ data_types::f16, format::bfyx, { 16, 32, 1, 1 } });
    auto weights_2 = engine.allocate_memory({ data_types::f16, format::bfyx, { 64, 16, 3, 3 } });

    topology topology;
    topology.add(data("weights", weights));
    topology.add(data("weights_2", weights_2));
    topology.add(input_layout("input", input->get_layout()));
    topology.add(convolution("convolution", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false, ov::op::PadType::EXPLICIT));
    topology.add(reorder("reorder_reshape_1", input_info("convolution"), { data_types::f16, format::bfwzyx, { 2, 16, 1, 1, 480, 270 } }));
    topology.add(permute("transpose_1", input_info("reorder_reshape_1"), { 0, 1, 2, 3, 5, 4 }));
    topology.add(reorder("convolution_reorder_1", input_info("convolution"),
                        { data_types::f16, format::fs_b_yx_fsv32, { 2, 16, 480, 270 }, padding({0, 0, 1, 1}, 0) }));
    auto conv = convolution("convolution_2", input_info("convolution_reorder_1"),
                             "weights_2", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false, ov::op::PadType::EXPLICIT);
    conv.output_paddings = {padding({0, 0, 1, 1}, 0)};
    topology.add(conv);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto prog = program::build_program(engine, topology, config, false, true);
    config.set_property(ov::intel_gpu::optimize_data(true));

    bool optimize_data = config.get_optimize_data();
    program_wrapper::apply_opt_pass<remove_redundant_reorders>(*prog, optimize_data);

    ASSERT_NE(prog, nullptr);

    ASSERT_EQ(prog->get_node("convolution").get_output_layout().data_padding, padding());
}

TEST(remove_redundant_reorders, not_to_fuse_reshape_with_fused_prims) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    auto data0_layout = engine.allocate_memory({ ov::PartialShape{1, 32, 2, 2}, data_types::f16, format::bfyx });
    auto in_layout = layout{ ov::PartialShape{1, 32, 2, 2}, data_types::f16, format::bfyx };

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("data0", data0_layout));
    topology.add(eltwise("elt", input_info("input"), input_info("data0"), eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("elt"), { data_types::f16, format::bfzyx, {1, 1, 32, 2, 2}}));
    topology.add(reshape("reshape1", input_info("reorder"), {1, 4, 16, 2}));
    topology.add(reorder("reorder2", input_info("reshape1"), { data_types::f16, format::bfzyx, {1, 1, 32, 2, 2}}));
    topology.add(reshape("reshape2", input_info("reorder2"), {1, 32, 2, 2, 1}));
    topology.add(activation("activation", input_info("reshape2"), activation_func::relu));
    topology.add(reorder("reorder4", input_info("activation"), { data_types::f32, format::bfyx, {1, 4, 32, 1}}));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    bool optimize_data = config.get_optimize_data();
    program_wrapper::apply_opt_pass<remove_redundant_reorders>(*prog, optimize_data);

    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(has_node_with_type<reshape>(*prog));
    network network(engine, topology, config);

    auto input = engine.allocate_memory(in_layout);
    VVVVF<float> input_all_neg = rg.generate_random_4d<float>(1, 32, 2, 2, -10.f, 0.f);
    set_values(input, input_all_neg);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float> output_ptr(output_prim, get_test_stream());
    for (size_t i = 0; i < output_ptr.size(); ++i) {
        ASSERT_GE(output_ptr[i], 0);
    }
}

TEST(remove_redundant_reorders, not_to_fuse_permute) {
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({data_types::f16, format::b_fs_zyx_fsv16, {2, 256, 2, 8, 8}});
    auto weight = engine.allocate_memory({data_types::f16, format::bfzyx, {1, 256, 1, 1, 1}});

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(data("weight", weight));
    topology.add(
        convolution("convolution", input_info("input"), "weight", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(
        reorder("reorder1", input_info("convolution"), {data_types::f16, format::b_fs_zyx_fsv16, {2, 256, 2, 8, 8}}));
    topology.add(reorder("reorder2", input_info("reorder1"), {data_types::f16, format::bfwzyx, {2, 2, 1, 8, 8, 256}}));
    topology.add(permute("permute", input_info("reorder2"), {0, 3, 2, 4, 5, 1}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    bool opt_data = config.get_optimize_data();

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<remove_redundant_reorders>(*prog, opt_data);

    auto& node = prog->get_node("permute");
    auto in_layout = node.get_input_layouts()[0];
    ASSERT_EQ(in_layout.format.value, format::bfwzyx);

    network network(engine, topology, config);
}

TEST(remove_redundant_reorders, not_to_fuse_permute_new_shape_infer) {
    auto& engine = get_test_engine();
    auto input1 = engine.allocate_memory({data_types::f16, format::bfyx, {4, 64, 512, 512}});
    auto input2 = engine.allocate_memory({data_types::f16, format::bfzyx, {1, 4, 64, 512, 512}});
    layout output_layout_fp16( data_types::f16, format::bfzyx, { 4, 512, 64, 512 } );

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(permute("permute", input_info("input1"), {0, 2, 3, 1}));
    topology.add(reorder("reorder1", input_info("permute"), output_layout_fp16));
    topology.add(reshape("reshape", input_info("reorder1"), false, {}, ov::PartialShape{1, 4, 512, 512, 64}));
    topology.add(concatenation("concat", {input_info("reshape"), input_info("input2")}, 4));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    network.execute();

    auto prog = network.get_program();
    ASSERT_NE(prog, nullptr);
    auto& permute_node = prog->get_node("permute");
    auto permute_layout = permute_node.get_output_layout();

    ASSERT_EQ(permute_layout.format.value, format::bfyx);
}

TEST(remove_redundant_reorders, remove_fused) {
    auto& engine = get_test_engine();
    layout output_layout_fp16( data_types::f16, format::bfyx, { 1, 3, 2, 2 } );
    layout output_layout_fp32( data_types::f32, format::bfyx, { 2, 3, 1, 2 } );

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 3, 2, 2 } });
    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(reorder("reorder1", input_info("input1"), output_layout_fp16));
    topology.add(activation("act", input_info("reorder1"), activation_func::relu));
    topology.add(reorder("reorder2", input_info("input1"), output_layout_fp16));
    topology.add(eltwise("sum", input_info("reorder2"), input_info("act"), eltwise_mode::sum));
    topology.add(reorder("reorder3", input_info("sum"), output_layout_fp32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    bool optimize_data = config.get_optimize_data();
    program_wrapper::apply_opt_pass<remove_redundant_reorders>(*prog, optimize_data);

    ASSERT_NE(prog, nullptr);
    network network(engine, topology, config);
    ASSERT_TRUE(has_node(*prog, "reorder2"));
}

TEST(remove_redundant_reorders, fuse_reorder_to_prev_mvn_dyn) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ ov::PartialShape{ 1024, 256 }, data_types::f16, format::bfyx });
    auto in_layout = layout{ov::PartialShape{ ov::Dimension::dynamic(), ov::Dimension::dynamic(), 256 }, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory({ ov::PartialShape{ 1, 33, 256 }, data_types::f32, format::bfyx });

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, true, { 2 }));
    topology.add(reorder("reorder", input_info("mvn"), format::any, data_types::f16,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(fully_connected("fc", input_info("reorder"), { "weights" }, "", data_types::f16, 3, 2));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    bool optimize_data = config.get_optimize_data();
    program_wrapper::apply_opt_pass<remove_redundant_reorders>(*prog, optimize_data);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<reorder>(*prog));

    network network(engine, topology, config);
    network.set_input_data("input", input);

    EXPECT_NO_THROW(network.execute());

    auto& mvn_node = prog->get_node("mvn");
    auto mvn_layout = mvn_node.get_output_layout();

    ASSERT_EQ(mvn_layout.data_type, data_types::f16);
}

TEST(remove_redundant_reorders, fuse_reorder_to_prev_mvn_cross_layout) {
    // Topology: input(bfyx) -> reorder(b_fs_yx_fsv16) -> MVN -> reorder(b_fs_yx_fsv32) -> activation
    // Expectation: MVN supports cross-layout fusing between fsv16 and fsv32,
    // so the reorder after MVN should be fused (MVN outputs fsv32 directly).
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 32, 8, 8 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(reorder("reorder_to_fsv16", input_info("input"),
                         { data_types::f16, format::b_fs_yx_fsv16, { 1, 32, 8, 8 } }));
    topology.add(mvn("mvn", input_info("reorder_to_fsv16"), true, 1e-10f, false, { 2, 3 }));
    topology.add(reorder("reorder_to_fsv32", input_info("mvn"),
                         { data_types::f16, format::b_fs_yx_fsv32, { 1, 32, 8, 8 } }));
    topology.add(activation("act", input_info("reorder_to_fsv32"), activation_func::relu));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    EXPECT_NO_THROW(network.execute());

    auto prog = network.get_program();
    ASSERT_NE(prog, nullptr);

    // The reorder_to_fsv32 should be fused into MVN (MVN outputs fsv32 directly)
    ASSERT_FALSE(has_node(*prog, "reorder_to_fsv32"));
    auto& mvn_node = prog->get_node("mvn");
    auto mvn_layout = mvn_node.get_output_layout();
    ASSERT_EQ(mvn_layout.format.value, format::b_fs_yx_fsv32);
}

TEST(remove_redundant_reorders, fuse_reorder_to_prev_concat_dyn) {
    auto& engine = get_test_engine();
    auto in_layout1 = layout{ov::PartialShape{ ov::Dimension::dynamic(), 32, ov::Dimension::dynamic(), 80 }, data_types::f16, format::bfyx};
    auto in_layout2 = layout{ov::PartialShape{ ov::Dimension::dynamic(), 32, ov::Dimension::dynamic(), 80 }, data_types::f16, format::bfyx};
    auto input1 = engine.allocate_memory({ ov::PartialShape{ 2, 32, 30, 80 }, data_types::f16, format::bfyx });
    auto input2 = engine.allocate_memory({ ov::PartialShape{ 2, 32, 30, 80 }, data_types::f16, format::bfyx });

    topology topology;
    topology.add(input_layout("input1", in_layout1));
    topology.add(input_layout("input2", in_layout2));
    topology.add(reshape("reshape1", input_info("input1"), false, {0},
                         ov::PartialShape{ 1, ov::Dimension::dynamic(), 32, ov::Dimension::dynamic(), 80 },
                         reshape::reshape_mode::unsqueeze));
    topology.add(reshape("reshape2", input_info("input2"), false, {0},
                         ov::PartialShape{ 1, ov::Dimension::dynamic(), 32, ov::Dimension::dynamic(), 80 },
                         reshape::reshape_mode::unsqueeze));
    topology.add(concatenation("concat", { input_info("reshape1"), input_info("reshape2") }, 0, data_types::f16));
    topology.add(reorder("reorder", input_info("concat"), format::any, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(softmax("softmax", input_info("reorder"), 1));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    bool optimize_data = config.get_optimize_data();
    program_wrapper::apply_opt_pass<remove_redundant_reorders>(*prog, optimize_data);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<reorder>(*prog));

    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    EXPECT_NO_THROW(network.execute());

    auto& concat_node = prog->get_node("concat");
    auto concat_layout = concat_node.get_output_layout();

    ASSERT_EQ(concat_layout.data_type, data_types::f32);
}

TEST(remove_redundant_reorders, not_to_fuse_concat_with_reorder_inside_shape_of_subgraph) {
    auto& engine = get_test_engine();
    auto input_layout_dynamic = layout{ov::PartialShape{1, 32, ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                                       data_types::f16, format::bfyx};
    auto input = engine.allocate_memory({ov::PartialShape{1, 32, 32, 32}, data_types::f16, format::bfyx});
    auto data_0 = engine.allocate_memory({ ov::PartialShape{}, data_types::i32, format::bfyx });
    auto data_1 = engine.allocate_memory({ ov::PartialShape{}, data_types::f32, format::bfyx });
    auto data_2 = engine.allocate_memory({ ov::PartialShape{2}, data_types::i32, format::bfyx });

    const ov::op::AutoBroadcastSpec& broadcast_spec = ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(data("data_0", data_0));
    topology.add(data("data_1", data_1));
    topology.add(data("data_2", data_2));
    topology.add(shape_of("shape_of", input_info("input"), data_types::i32));
    topology.add(gather("gather0", input_info("shape_of"), input_info("data_0"), 0, {}, {}, 0, true));
    topology.add(reorder("reorder0", input_info("gather0"), format::any, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(eltwise("eltwise0", input_info("reorder0"), input_info("data_1"), eltwise_mode::prod, broadcast_spec));
    topology.add(reshape("reshape0", input_info("eltwise0"), false, {},
                         ov::PartialShape{1}, reshape::reshape_mode::unsqueeze));
    topology.add(gather("gather1", input_info("shape_of"), input_info("data_0"), 0, {}, {}, 0, true));
    topology.add(reorder("reorder1", input_info("gather1"), format::any, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(eltwise("eltwise1", input_info("reorder1"), input_info("data_1"), eltwise_mode::prod, broadcast_spec));
    topology.add(reshape("reshape1", input_info("eltwise1"), false, {},
                         ov::PartialShape{1}, reshape::reshape_mode::unsqueeze));
    topology.add(concatenation("concat0", {input_info("reshape0"), input_info("reshape1")}, 0, data_types::f32));
    topology.add(reorder("reorder3", input_info("concat0"), format::any, data_types::i32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(concatenation("concat1", {input_info("reorder3"), input_info("data_2")}, 0, data_types::i32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    network.execute();

    auto prog = network.get_program();
    ASSERT_NE(prog, nullptr);

    ASSERT_TRUE(has_node(*prog, "reorder3"));
    auto& concat_node = prog->get_node("concat0");
    auto concat_layout = concat_node.get_output_layout();

    ASSERT_EQ(concat_layout.data_type, data_types::f32);
}

namespace {
// producer(f32) -> reorder(u8, truncate) -> reorder(f32, truncate)
// A Convert from floating point to an integral type truncates toward zero and wraps out-of-range values. A producer other
// than select would store the u8 result with its own output conversion, so the first Convert must stay. The select
// kernel converts the same way as the Convert, but once the first Convert is fused into it, fusing the Convert back to
// f32 as well would make it store the f32 result directly, dropping the truncation.
void test_truncating_fp_to_int_to_fp_reorders(bool select_producer) {
    auto& engine = get_test_engine();
    const auto in_layout = layout{ ov::PartialShape{ 1, 4, 1, 1 }, data_types::f32, format::bfyx };
    auto input = engine.allocate_memory(in_layout);
    set_values(input, { -86.5f, -163.5f, 300.5f, 7.5f });

    topology topology;
    topology.add(input_layout("input", in_layout));
    if (select_producer) {
        auto mask = engine.allocate_memory({ ov::PartialShape{ 1, 4, 1, 1 }, data_types::i8, format::bfyx });
        auto zeros = engine.allocate_memory(in_layout);
        set_values<int8_t>(mask, { 1, 1, 1, 1 });
        set_values(zeros, { 0.0f, 0.0f, 0.0f, 0.0f });
        topology.add(data("mask", mask));
        topology.add(data("zeros", zeros));
        topology.add(cldnn::select("producer", input_info("mask"), input_info("input"), input_info("zeros")));
    } else {
        auto zero = engine.allocate_memory({ ov::PartialShape{ 1, 1, 1, 1 }, data_types::f32, format::bfyx });
        set_values(zero, { 0.0f });
        topology.add(data("zero", zero));
        topology.add(eltwise("producer", input_info("input"), input_info("zero"), eltwise_mode::sum));
    }
    topology.add(reorder("to_u8", input_info("producer"), format::any, data_types::u8,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    topology.add(reorder("to_f32", input_info("to_u8"), format::any, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();

    auto prog = network.get_program();
    ASSERT_NE(prog, nullptr);
    // The eltwise keeps storing f32 and the Convert to u8 stays. The select stores the truncated u8 value itself, and
    // the Convert back to f32 stays.
    ASSERT_EQ(has_node(*prog, "to_u8"), !select_producer);
    ASSERT_TRUE(has_node(*prog, "producer"));
    ASSERT_EQ(prog->get_node("producer").get_output_layout().data_type, select_producer ? data_types::u8 : data_types::f32);

    // -86.5 -> -86 -> 170, -163.5 -> -163 -> 93, 300.5 -> 300 -> 44, 7.5 -> 7
    const std::vector<float> expected = { 170.0f, 93.0f, 44.0f, 7.0f };
    auto output = outputs.at("to_f32").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(output_ptr[i], expected[i]) << "index " << i;
    }
}
}  // namespace

TEST(remove_redundant_reorders, not_to_fuse_truncating_fp_to_int_reorder_to_prev) {
    test_truncating_fp_to_int_to_fp_reorders(false);
}

TEST(remove_redundant_reorders, not_to_fuse_reorder_to_select_storing_truncated_int) {
    test_truncating_fp_to_int_to_fp_reorders(true);
}

TEST(remove_redundant_reorders, reorder_of_non_default_port) {
    static const int32_t x_size = 2, y_size = 2, feature_num = 4, batch_num = 2;
    auto& engine = get_test_engine();
    const int top_k = 2;
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ batch_num, feature_num, x_size , y_size } });
    auto top_k_input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 1, 1, 1 , 1 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(cldnn::data("const", {top_k_input}));
    auto arg_max_min_prim = arg_max_min("arg_max",
                                        { input_info("input"), input_info("const") },
                                        ov::op::TopKMode::MAX, top_k,
                                        0,
                                        ov::op::TopKSortType::SORT_VALUES,
                                        false,
                                        false,
                                        data_types::f32,
                                        2);
    arg_max_min_prim.output_paddings = {padding(), padding()};
    arg_max_min_prim.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    topology.add(arg_max_min_prim);
    topology.add(reorder("reorder_1", input_info("arg_max", 0), format::bfyx, data_types::f32));
    topology.add(reorder("reorder_2", input_info("arg_max", 1), format::bfyx, data_types::f32));
    topology.add(permute("permute_1", input_info("reorder_1", 0), {0, 1, 2, 3}));
    topology.add(permute("permute_2", input_info("reorder_2", 0), {0, 1, 2, 3}));
    topology.add(concatenation("concat", { input_info("permute_1"), input_info("permute_2") }, 0));

    std::vector<float> input_vec = {
            //y0x0 y0x1 y1x0 y1x1
            /*b0f0*/0.1f, 0.2f, 0.3f,  0.4f,
            /*b0f1*/0.5f, 0.6f,  0.7f, 0.8f,
            /*b0f2*/0.9f, 1.0f,  1.1f, 1.2f,
            /*b0f3*/1.3f, 1.4f,  1.5f, 1.6f,

            /*b1f0*/2.1f, 2.2f, 2.3f, 2.4f,
            /*b1f1*/2.5f, 2.6f, 2.7f, 2.8f,
            /*b1f2*/2.9f, 3.0f, 3.1f, 3.2f,
            /*b1f3*/3.3f, 3.4f, 3.5f, 3.6f,
    };

    std::vector<float> ref_result = {
            /*indexes*/
            /*b0*/
            1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1,
            /*b1*/
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            /**values*/
            /*b0*/
            2.1f, 2.2f, 2.3f, 2.4f,
            2.5f, 2.6f, 2.7f, 2.8f,
            2.9f, 3.0f, 3.1f, 3.2f,
            3.3f, 3.4f, 3.5f, 3.6f,
            /*b1*/
            0.1f, 0.2f, 0.3f,  0.4f,
            0.5f, 0.6f,  0.7f, 0.8f,
            0.9f, 1.0f,  1.1f, 1.2f,
            1.3f, 1.4f,  1.5f, 1.6f,
    };

    set_values(input, input_vec);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    ASSERT_NE(network.get_program(), nullptr);
    ASSERT_FALSE(has_node_with_type<reorder>(*network.get_program()));

    network.set_input_data("input", input);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "concat");
    const int out_size = y_size * feature_num * x_size * top_k * 2;
    auto output = outputs.at("concat").get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());

    float out_buffer[out_size];
    for (uint32_t i = 0; i < out_size; i++) {
        out_buffer[i] = get_value<float>(output_ptr.data(), i);
    }
    for (int i = 0; i < out_size; i++) {
        ASSERT_EQ(out_buffer[i], ref_result[i]);
    }
}

TEST(remove_redundant_reorders, removed_mean_reorder_keeps_consumer_format) {
    // data(bfyx) ------------------------> consumer(format::any, mean = mean_reorder)
    // mean_src(bfyx) -> mean_reorder(byxf) --^
    // consumer's format::any follows its data input, so it must stay bfyx after mean_reorder is removed.
    auto& engine = get_test_engine();
    layout in_layout{ov::PartialShape{1, 3, 2, 2}, data_types::f32, format::bfyx};

    topology topology;
    topology.add(input_layout("data", in_layout));
    topology.add(input_layout("mean_src", in_layout));
    topology.add(reorder("mean_reorder", input_info("mean_src"), format::byxf, data_types::f32));
    topology.add(reorder("consumer", input_info("data"), format::any, data_types::f32, "mean_reorder"));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_EQ(prog->get_node("consumer").get_output_layout().format, format::bfyx);

    program_wrapper::apply_opt_pass<remove_redundant_reorders>(*prog, true);

    ASSERT_FALSE(has_node(*prog, "mean_reorder"));
    auto& consumer = prog->get_node("consumer");
    consumer.recalc_output_layout(false);
    ASSERT_EQ(consumer.get_output_layout().format, format::bfyx);
}

TEST(remove_redundant_reorders, removed_mean_reorder_keeps_consumer_format_accuracy) {
    // Same graph as above, but the mean is a constant, so reorder_inputs adds no adapter reorders around it.
    auto& engine = get_test_engine();
    layout in_layout{ov::PartialShape{1, 3, 2, 2}, data_types::f32, format::bfyx};
    auto data_mem = engine.allocate_memory(in_layout);
    auto mean_mem = engine.allocate_memory(in_layout);

    std::vector<float> data_vals(12), mean_vals(12), ref(12);
    for (size_t i = 0; i < 12; ++i) {
        data_vals[i] = static_cast<float>(i * 10);
        mean_vals[i] = static_cast<float>(i);
        ref[i] = data_vals[i] - mean_vals[i];
    }
    set_values(data_mem, data_vals);
    set_values(mean_mem, mean_vals);

    topology topology;
    topology.add(input_layout("data", in_layout));
    topology.add(cldnn::data("mean_src", mean_mem));
    topology.add(reorder("mean_reorder", input_info("mean_src"), format::byxf, data_types::f32));
    topology.add(reorder("consumer", input_info("data"), format::any, data_types::f32, "mean_reorder"));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("data", data_mem);
    auto outputs = network.execute();

    auto out_mem = outputs.at("consumer").get_memory();
    ASSERT_EQ(out_mem->get_layout().format, format::bfyx);
    cldnn::mem_lock<float> out_ptr(out_mem, get_test_stream());
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_FLOAT_EQ(out_ptr[i], ref[i]) << "i=" << i;
    }

    ASSERT_FALSE(network.get_program()->has_node("mean_reorder"));
    // The compiled consumer must still describe a bfyx output, and the caller's topology must stay unchanged.
    auto& consumer = network.get_program()->get_node("consumer");
    ASSERT_EQ(consumer.type()->calc_output_layouts(consumer, *consumer.get_kernel_impl_params())[0].format, format::bfyx);
    ASSERT_EQ(std::static_pointer_cast<const reorder>(topology.at("consumer"))->output_format, format::any);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(remove_redundant_reorders, keep_rank_lowering_reorder_before_quantize) {
    // Topology (window partition of a vision transformer: a Reshape from 6D to 4D is lowered to a reorder):
    // input(bfwzyx) -> permute(bfwzyx) -> reorder(bfyx) -> quantize(i8)
    // fc_input(bfyx) -> fully_connected(oneDNN)
    //
    // Expectation:
    // quantize kernels index the input with the coordinates of the output, so the reorder that merges the w, z and y
    // dimensions must stay (remove_redundant_reorders). Otherwise quantize gets a 6D input and a 4D output.
    // The fully_connected only keeps the oneDNN implementations enabled: reorder_inputs drops them for programs
    // without oneDNN nodes, and with them enabled the reorder in front of quantize is removed.
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "the reorder in front of quantize is removed only with oneDNN implementations (supports_immad)";
    }

    auto input = engine.allocate_memory({ov::PartialShape{1, 2, 2, 3, 3, 16}, data_types::f16, format::bfwzyx});
    auto fc_input = engine.allocate_memory({data_types::f16, format::bfyx, {2, 64, 1, 1}});
    auto fc_weights = engine.allocate_memory({data_types::f16, format::bfyx, {32, 64, 1, 1}});

    // x = (level + 0.5) / 127.5 is quantized to the level exactly with the ranges [-1, 1] -> [-128, 127] below.
    auto get_level = [](size_t i) {
        return static_cast<int>(i % 201) - 100;
    };
    std::vector<ov::float16> input_data(input->count());
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = ov::float16((static_cast<float>(get_level(i)) + 0.5f) / 127.5f);
    }
    set_values(input, input_data);
    set_values(fc_input, std::vector<ov::float16>(fc_input->count(), ov::float16(1.f)));
    set_values(fc_weights, std::vector<ov::float16>(fc_weights->count(), ov::float16(1.f)));

    auto make_range = [&engine](float value) {
        auto range = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values<ov::float16>(range, {ov::float16(value)});
        return range;
    };

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(permute("permute", input_info("input"), {0, 1, 3, 2, 4, 5}));
    topology.add(reorder("reorder", input_info("permute"), format::bfyx, data_types::f16));
    topology.add(data("input_low", make_range(-1.f)));
    topology.add(data("input_high", make_range(1.f)));
    topology.add(data("output_low", make_range(-128.f)));
    topology.add(data("output_high", make_range(127.f)));
    topology.add(quantize("quantize",
                          input_info("reorder"),
                          input_info("input_low"),
                          input_info("input_high"),
                          input_info("output_low"),
                          input_info("output_high"),
                          256,
                          data_types::i8));
    topology.add(input_layout("fc_input", fc_input->get_layout()));
    topology.add(data("fc_weights", fc_weights));
    topology.add(fully_connected("fc", input_info("fc_input"), "fc_weights"));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto prog = network.get_program();
    ASSERT_EQ(prog->get_node("fc").get_preferred_impl_type(), impl_types::onednn);
    auto& quantize_node = prog->get_node("quantize");
    ASSERT_EQ(quantize_node.get_input_layout(0).get_rank(), quantize_node.get_output_layout().get_rank());

    network.set_input_data("input", input);
    network.set_input_data("fc_input", fc_input);
    auto outputs = network.execute();

    auto output = outputs.at("quantize").get_memory();
    ASSERT_EQ(output->count(), input->count());
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());
    // permute {0, 1, 3, 2, 4, 5} swaps w and z: out(f, z, w, y, x) = in(f, w, z, y, x); reorder merges (z, w, y) into y.
    for (size_t f = 0; f < 2; ++f) {
        for (size_t w = 0; w < 2; ++w) {
            for (size_t z = 0; z < 3; ++z) {
                for (size_t y = 0; y < 3; ++y) {
                    for (size_t x = 0; x < 16; ++x) {
                        const size_t in_idx = (((f * 2 + w) * 3 + z) * 3 + y) * 16 + x;
                        const size_t out_idx = (((f * 3 + z) * 2 + w) * 3 + y) * 16 + x;
                        ASSERT_EQ(output_ptr[out_idx], get_level(in_idx)) << "f=" << f << " w=" << w << " z=" << z << " y=" << y << " x=" << x;
                    }
                }
            }
        }
    }
}
#endif  // ENABLE_ONEDNN_FOR_GPU
