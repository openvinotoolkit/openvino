// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <functional>
#include <memory>

#include "convolution_inst.h"
#include "data_inst.h"
#include "deconvolution_inst.h"
#include "depth_to_space_inst.h"
#include "eltwise_inst.h"
#include "fully_connected_inst.h"
#include "gemm_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/gather_matmul.hpp"
#include "intel_gpu/primitives/permute.hpp"
#include "intel_gpu/primitives/pooling.hpp"
#include "intel_gpu/primitives/rms.hpp"
#include "intel_gpu/primitives/scatter_update.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "pass_manager.h"
#include "program_wrapper.h"
#include "random_generator.hpp"
#include "reduce_inst.h"
#include "reshape_inst.h"
#include "swiglu_inst.h"
#include "test_utils.h"
#include "to_string_utils.h"

using namespace cldnn;
using namespace ::tests;

TEST(prepare_primitive_fusing, fuse_activation_to_fc_dyn) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ ov::PartialShape{ 16, 32 }, data_types::u8, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(2), data_types::u8, format::bfyx };

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(fully_connected("fc", input_info("input"), { "weights" }));
    topology.add(activation("act", input_info("fc"), activation_func::relu));
    topology.add(reorder("reorder", input_info("act"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<activation>(*prog));
}

TEST(prepare_primitive_fusing, dont_fuse_incompatible_eltwise) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ ov::PartialShape{-1, -1, 10}, data_types::f32, format::bfyx };
    auto const_layout = layout{ ov::PartialShape{1, 1, 1}, data_types::f32, format::bfyx };
    auto const_mem = engine.allocate_memory(const_layout);

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("const", const_mem));
    topology.add(eltwise("eltw_pre", { input_info("input"), input_info("const") }, eltwise_mode::sum));
    topology.add(reduce("reduce", input_info("eltw_pre"), reduce_mode::max, {2}, true));
    topology.add(eltwise("eltw", { input_info("input"), input_info("reduce") }, eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(has_node(*prog, "eltw"));
}

TEST(prepare_primitive_fusing, fuse_eltwise_to_fc_dyn_legal) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ ov::PartialShape{ 16, 20 }, data_types::u8, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(2), data_types::u8, format::bfyx };
    auto in_eltw_layout = layout{ ov::PartialShape::dynamic(2), data_types::f32, format::bfyx };

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(input_layout("extra_input", in_eltw_layout));
    topology.add(fully_connected("fc", input_info("input"), { "weights" }, "", data_types::f32));
    topology.add(eltwise("eltw", { input_info("fc"), input_info("extra_input") }, eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{32, 20}, data_types::u8, format::bfyx });
    auto extra_input_memory = engine.allocate_memory(layout{ ov::PartialShape{32, 16}, data_types::f32, format::bfyx });

    net.set_input_data("input", input_memory);
    net.set_input_data("extra_input", extra_input_memory);

    auto output = net.execute();
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);
}

TEST(prepare_primitive_fusing, fuse_eltwise_to_fc_dyn_illegal) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ ov::PartialShape{ 2, 10 }, data_types::u8, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(2), data_types::u8, format::bfyx };
    auto in_eltw_layout = layout{ ov::PartialShape::dynamic(2), data_types::f32, format::bfyx };

    set_values<uint8_t>(weights, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(input_layout("extra_input", in_eltw_layout));
    topology.add(fully_connected("fc", input_info("input"), { "weights" }, "", data_types::f32));
    topology.add(eltwise("eltw", { input_info("fc"), input_info("extra_input")}, eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{1, 10}, data_types::u8, format::bfyx });
    auto extra_input_memory = engine.allocate_memory(layout{ ov::PartialShape{2, 2}, data_types::f32, format::bfyx });
    set_values<uint8_t>(input_memory, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    set_values<float>(extra_input_memory, {10, 20, 30, 40});

    net.set_input_data("input", input_memory);
    net.set_input_data("extra_input", extra_input_memory);

    auto output = net.execute();
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);

    ASSERT_EQ(out_mem->count(), 4);
    ASSERT_EQ(out_mem->size(), 4 * sizeof(float));

    mem_lock<float> lock(out_mem, net.get_stream());

    ASSERT_EQ(lock[0], 285 + 10);
    ASSERT_EQ(lock[1], 285 + 20);
    ASSERT_EQ(lock[2], 285 + 30);
    ASSERT_EQ(lock[3], 285 + 40);
}

TEST(prepare_primitive_fusing, fuse_eltwise_to_fc_dyn_illegal_const) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ ov::PartialShape{ 2, 10 }, data_types::u8, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(2), data_types::u8, format::bfyx };
    auto in_eltw_layout = layout{ ov::PartialShape{2, 2}, data_types::f32, format::bfyx };

    set_values<uint8_t>(weights, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto extra_input_memory = engine.allocate_memory(in_eltw_layout);
    set_values<float>(extra_input_memory, {10, 20, 30, 40});

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(data("extra_input", extra_input_memory));
    topology.add(fully_connected("fc", input_info("input"), { "weights" }, "", data_types::f32));
    topology.add(eltwise("eltw", { input_info("fc"), input_info("extra_input") }, eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{1, 10}, data_types::u8, format::bfyx });
    set_values<uint8_t>(input_memory, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    net.set_input_data("input", input_memory);

    auto output = net.execute();
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);

    ASSERT_EQ(out_mem->count(), 4);
    ASSERT_EQ(out_mem->size(), 4 * sizeof(float));

    mem_lock<float> lock(out_mem, net.get_stream());

    ASSERT_EQ(lock[0], 285 + 10);
    ASSERT_EQ(lock[1], 285 + 20);
    ASSERT_EQ(lock[2], 285 + 30);
    ASSERT_EQ(lock[3], 285 + 40);
}

TEST(prepare_primitive_fusing, fuse_eltwise_to_fc_dyn_legal_scalar_const_broadcast) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ ov::PartialShape{ 2, 10 }, data_types::u8, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(2), data_types::u8, format::bfyx };
    auto in_eltw_layout = layout{ ov::PartialShape{1}, data_types::f32, format::bfyx };

    set_values<uint8_t>(weights, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                  9, 8, 7, 6, 5, 4, 3, 2, 1, 0});
    auto extra_input_memory = engine.allocate_memory(in_eltw_layout);
    set_values<float>(extra_input_memory, {10});

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(data("extra_input", extra_input_memory));
    topology.add(fully_connected("fc", input_info("input"), { "weights" }, "", data_types::f32));
    topology.add(eltwise("eltw", { input_info("fc"), input_info("extra_input") }, eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{1, 10}, data_types::u8, format::bfyx });
    set_values<uint8_t>(input_memory, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    net.set_input_data("input", input_memory);

    auto output = net.execute();
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);

    ASSERT_EQ(out_mem->count(), 2);
    ASSERT_EQ(out_mem->size(), 2 * sizeof(float));

    mem_lock<float> lock(out_mem, net.get_stream());

    ASSERT_EQ(lock[0], 285 + 10);
    ASSERT_EQ(lock[1], 120 + 10);
}

TEST(prepare_primitive_fusing, fuse_eltwise_to_fc_dyn_illegal_1) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ ov::PartialShape{ 2, 10 }, data_types::u8, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(2), data_types::u8, format::bfyx };
    auto in_eltw_layout = layout{ ov::PartialShape::dynamic(2), data_types::f32, format::bfyx };

    set_values<uint8_t>(weights, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    // The topology below is intended to check the following tricky things:
    // 1. Cases where original eltw input is also optimized (act_e2 is fused into act_e1)
    // 1. There is another layers in fusion pattern (activations before & after eltwise)
    // 1. Changed inputs order of eltwise, i.e. fused fc node is the second input
    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(input_layout("extra_input", in_eltw_layout));
    topology.add(activation("act_e1", input_info("extra_input"), activation_func::relu));
    topology.add(activation("act_e2", input_info("act_e1"), activation_func::relu));
    topology.add(fully_connected("fc", input_info("input"), { "weights" }, "", data_types::f32));
    topology.add(activation("act_fc1", input_info("fc"), activation_func::relu));
    topology.add(eltwise("eltw", { input_info("act_e2"), input_info("act_fc1")}, eltwise_mode::sum));
    topology.add(activation("act_fc2", input_info("eltw"), activation_func::relu));
    topology.add(reorder("reorder", input_info("act_fc2"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{1, 10}, data_types::u8, format::bfyx });
    auto extra_input_memory = engine.allocate_memory(layout{ ov::PartialShape{2, 2}, data_types::f32, format::bfyx });
    set_values<uint8_t>(input_memory, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    set_values<float>(extra_input_memory, {10, 20, 30, 40});

    net.set_input_data("input", input_memory);
    net.set_input_data("extra_input", extra_input_memory);

    auto output = net.execute();
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);

    ASSERT_EQ(out_mem->count(), 4);
    ASSERT_EQ(out_mem->size(), 4 * sizeof(float));

    mem_lock<float> lock(out_mem, net.get_stream());

    ASSERT_EQ(lock[0], 285 + 10);
    ASSERT_EQ(lock[1], 285 + 20);
    ASSERT_EQ(lock[2], 285 + 30);
    ASSERT_EQ(lock[3], 285 + 40);
}

TEST(prepare_primitive_fusing, fuse_eltwise_to_fc_dyn_illegal_2) {
    auto& engine = get_test_engine();
    auto weights0 = engine.allocate_memory({ ov::PartialShape{ 2, 10 }, data_types::i8, format::bfyx });
    auto weights1 = engine.allocate_memory({ ov::PartialShape{ 4, 2 }, data_types::i8, format::bfyx });
    auto in_layout = layout{ ov::PartialShape::dynamic(2), data_types::i8, format::bfyx };
    auto in_eltw_layout = layout{ ov::PartialShape::dynamic(2), data_types::f32, format::bfyx };

    set_values<uint8_t>(weights0, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
    set_values<uint8_t>(weights1, {1, 1, 1, 1, 1, 1, 1, 1});


    // The topology below is intended to check the following tricky things:
    // 1. Cases where original eltw input is also optimized (act_e2 is fused into act_e1)
    // 1. There is another layers in fusion pattern (activations before & after eltwise)
    // 1. Also, the input (act_fc1) of the fused node of the eltw (i.e., fc2) is fused to other node (fc1)

    topology topology;
    topology.add(data("weights0", weights0));
    topology.add(data("weights1", weights1));
    topology.add(input_layout("input", in_layout));
    topology.add(fully_connected("fc1", input_info("input"), { "weights0" }, "", data_types::i8));
    topology.add(activation("act_fc1", input_info("fc1"), activation_func::relu));
    topology.add(fully_connected("fc2", input_info("act_fc1"), { "weights1" }, "", data_types::i8));
    topology.add(activation("act_fc2", input_info("fc2"), activation_func::relu));
    topology.add(input_layout("extra_input", in_eltw_layout));
    topology.add(activation("act_e1", input_info("extra_input"), activation_func::abs));
    topology.add(activation("act_e2", input_info("act_e1"), activation_func::relu));
    topology.add(eltwise("eltw", { input_info("act_fc2"), input_info("act_e2") }, eltwise_mode::sum));
    topology.add(activation("act_fc3", input_info("eltw"), activation_func::relu));
    topology.add(reorder("reorder", input_info("act_fc3"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ ov::PartialShape{1, 10}, data_types::i8, format::bfyx });
    auto extra_input_memory = engine.allocate_memory(layout{ ov::PartialShape{4, 4}, data_types::f32, format::bfyx });
    set_values<int8_t>(input_memory, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    set_values<float>(extra_input_memory, {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4});

    net.set_input_data("input", input_memory);
    net.set_input_data("extra_input", extra_input_memory);

    auto output = net.execute();
    auto out_l = net.get_output_layout("reorder");
    auto out_mem = output.at("reorder").get_memory();

    ASSERT_NE(out_mem, nullptr);

    ASSERT_EQ(out_l.batch(), 4);
    ASSERT_EQ(out_l.feature(), 4);
    ASSERT_EQ(out_mem->count(), 16);
    ASSERT_EQ(out_mem->size(), 16 * sizeof(float));

    mem_lock<float> lock(out_mem, net.get_stream());

    ASSERT_EQ(lock[0], 91);
    ASSERT_EQ(lock[1], 92);
    ASSERT_EQ(lock[2], 93);
    ASSERT_EQ(lock[3], 94);
}

TEST(prepare_primitive_fusing, dont_remove_only_dep_reshape) {
    // Topology:
    // input -> reshape(w/ 2nd non-const input) -> reshape(w/ 2nd const input) -> gemm
    //
    // Expectation:
    // If only the input size of depedency reshape is not 1 among the sequence of reshapes
    // The current reshape alone should not be removed, and removing redundant reshapes is skipped

    auto& engine = get_test_engine();
    auto in_layout = layout{ ov::PartialShape::dynamic(4), data_types::f32, format::bfyx };
    auto pattern_layout = layout{ ov::PartialShape{ 4 }, data_types::i64, format::bfyx };

    std::vector<int64_t> output_pattern { 0, 1, -1, 0 };

    topology topology;
    topology.add(input_layout("input1", in_layout));
    topology.add(input_layout("pattern1", pattern_layout));
    topology.add(input_layout("input2", in_layout));
    topology.add(reshape("reshape1", input_info("input1"), input_info("pattern1"), true, ov::PartialShape::dynamic(4)));
    topology.add(reshape("reshape2", input_info("reshape1"), true, output_pattern, ov::PartialShape::dynamic(4)));
    topology.add(gemm("gemm", { input_info("reshape2"), input_info("input2") }, data_types::f32, false, false));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(has_node(*prog, "reshape2"));
}

TEST(prepare_primitive_fusing, eltwise_fusing_residual_connection) {
    // Extended eltwise fusing pattern
    //   in    w
    //     \  /
    //     conv   elt1_in1
    //     |  \    /
    //     |   elt1
    //     |    |
    //     |   act
    //     |  /
    //     elt2
    //     |
    //    reorder
    auto& engine = get_test_engine();
    if (engine.get_device_info().supports_immad)
        return;

    tests::random_generator rg(GET_SUITE_NAME);
    topology topology;
    auto conv_in_layout = layout{ ov::PartialShape{1, 3, -1, -1}, data_types::f16, format::bfyx};
    auto weight_layout = layout{ ov::PartialShape{10, 3, 3, 3}, data_types::f16, format::bfyx};
    auto weight_mem = engine.allocate_memory(weight_layout);
    auto weight_data = rg.generate_random_1d<ov::float16>(10 * 3 * 3 * 3, -1, 1);
    set_values(weight_mem, weight_data);
    auto elt1_in1_layout = layout{ ov::PartialShape{1, 10, -1, -1}, data_types::f16, format::bfyx};

    topology.add(data("weights", weight_mem));
    topology.add(input_layout("conv_input", conv_in_layout));
    topology.add(input_layout("elt1_input", elt1_in1_layout));
    topology.add(convolution("conv", input_info("conv_input"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(eltwise("eltw1", { input_info("conv"), input_info("elt1_input") }, eltwise_mode::prod));
    topology.add(activation("act", input_info("eltw1"), activation_func::erf));
    topology.add(eltwise("elt2", { input_info("conv"), input_info("act") }, eltwise_mode::prod));
    topology.add(reorder("reorder", input_info("elt2"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    // Valid
    auto conv_input_data = rg.generate_random_1d<ov::float16>(1 * 3 * 7 * 7, -1, 1);
    auto conv_input_mem = engine.allocate_memory(layout{ov::PartialShape{1, 3, 7, 7}, data_types::f16, format::bfyx});
    set_values(conv_input_mem, conv_input_data);

    auto elt_input_data = rg.generate_random_1d<ov::float16>(1 * 10 * 5 * 5, -10, 10);
    auto elt_input_mem = engine.allocate_memory(layout{ov::PartialShape{1, 10, 5, 5}, data_types::f16, format::bfyx});
    set_values(elt_input_mem, elt_input_data);

    net.set_input_data("conv_input", conv_input_mem);
    net.set_input_data("elt1_input", elt_input_mem);

    auto read_output = [&](const std::map<primitive_id, network_output>& outputs) {
        auto mem = outputs.at("reorder").get_memory();
        mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
        return std::vector<float>(lock.data(), lock.data() + mem->get_layout().count());
    };

    const auto fused_ref = read_output(net.execute());
    const auto& conv_inst = net.get_primitive("conv");
    ASSERT_FALSE(conv_inst->has_unfused_subgraph());
    ASSERT_FALSE(conv_inst->use_unfused_subgraph());

    // Invalid => unfusion
    auto conv_input_data2 = rg.generate_random_1d<ov::float16>(1 * 3 * 3 * 3, -1, 1);
    auto conv_input_mem2 = engine.allocate_memory(layout{ov::PartialShape{1, 3, 3, 3}, data_types::f16, format::bfyx});
    set_values(conv_input_mem2, conv_input_data2);
    net.set_input_data("conv_input", conv_input_mem2);
    net.set_input_data("elt1_input", elt_input_mem);
    net.execute();
    ASSERT_TRUE(conv_inst->has_unfused_subgraph());
    ASSERT_TRUE(conv_inst->use_unfused_subgraph());

    // Valid again => fused primitive is used while the unfused subgraph stays cached
    net.set_input_data("conv_input", conv_input_mem);
    net.set_input_data("elt1_input", elt_input_mem);
    const auto fused_again = read_output(net.execute());
    ASSERT_TRUE(conv_inst->has_unfused_subgraph());
    ASSERT_FALSE(conv_inst->use_unfused_subgraph());
    ASSERT_EQ(fused_ref, fused_again);
}

// Reproducer for two issues found in the unfused-subgraph path (PR #39126 review):
//  - N1 (High): a non-output consumer reads a stale fused buffer on every valid -> invalid transition,
//    because the unfused execution swaps _outputs[0] without publishing MEMORY_CHANGED.
//  - F1 (Medium): one pooled fused output buffer is orphaned per fused -> unfused transition.
// Sequence: valid(b2,x1) -> INVALID(b1,x2) -> valid(b2,x1) -> INVALID(b1,x3) -> valid(b2,x1).
// Expected per step (fc weights all-ones [4,8], dep = [[1,1,1,1],[2,2,2,2]], pool = 1x1 identity):
//   valid:   fc = [2,4] (all 8), fused prod dep -> rows (8,16)
//   INVALID: fc = [1,4] (all 16), unfused broadcast -> rows (16,32)  (N1 stale-read gives (8,16))
//   INVALID x3: fc = [1,4] (all 24) -> rows (24,48)                  (N1 stale-read gives (8,16))
TEST(prepare_primitive_fusing, unfused_subgraph_stale_consumer_and_pool_growth) {
    auto& engine = get_test_engine();

    auto w_mem = engine.allocate_memory(layout{ov::PartialShape{4, 8}, data_types::f16, format::bfyx});
    set_values(w_mem, std::vector<ov::float16>(32, ov::float16(1.0f)));
    auto d_mem = engine.allocate_memory(layout{ov::PartialShape{2, 4}, data_types::f16, format::bfyx});
    {
        std::vector<ov::float16> dv(8, ov::float16(1.0f));
        for (size_t i = 4; i < 8; ++i) dv[i] = ov::float16(2.0f);
        set_values(d_mem, dv);
    }

    topology topo;
    topo.add(input_layout("fc_input", layout{ov::PartialShape{-1, 8}, data_types::f16, format::bfyx}));
    topo.add(data("weights", w_mem));
    topo.add(data("dep", d_mem));
    topo.add(fully_connected("fc", input_info("fc_input"), {"weights"}, "", data_types::f16));
    topo.add(eltwise("eltw", { input_info("fc"), input_info("dep") }, eltwise_mode::prod));
    topo.add(pooling("pool", input_info("eltw"), pooling_mode::max, {1, 1}, {1, 1}));
    topo.add(reorder("reorder", input_info("pool"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    // Full program pipeline: production memory restrictions are required for the F1 pool-growth
    // assertion to be meaningful (a partial build has no self-restriction and self-heals the pool).
    auto prog = program::build_program(engine, topo, config, false, false);
    ASSERT_NE(prog, nullptr);
    cldnn::network net(prog, 0);

    const auto fc_inst = net.get_primitive("fc");
    ASSERT_NE(fc_inst, nullptr);

    auto make_in = [&](size_t batch, float v) {
        auto m = engine.allocate_memory(layout{ov::PartialShape{(int)batch, 8}, data_types::f16, format::bfyx});
        set_values(m, std::vector<ov::float16>(batch * 8, ov::float16(v)));
        return m;
    };
    auto read_out = [&](const std::map<primitive_id, network_output>& outputs) {
        auto om = outputs.at("reorder").get_memory();
        mem_lock<float, mem_lock_type::read> lock(om, get_test_stream());
        return std::vector<float>(lock.data(), lock.data() + 8);
    };
    auto ex = [&]() { return net.execute(); };

    net.set_input_data("fc_input", make_in(2, 1.0f));
    auto o1 = read_out(ex());
    const size_t pool_after_first_valid = net.get_memory_pool().get_non_padded_pool_size();

    net.set_input_data("fc_input", make_in(1, 2.0f));
    auto o2 = read_out(ex());
    ASSERT_TRUE(fc_inst->use_unfused_subgraph()) << "invalid step must run the unfused subgraph";

    net.set_input_data("fc_input", make_in(2, 1.0f));
    auto o3 = read_out(ex());
    ASSERT_FALSE(fc_inst->use_unfused_subgraph()) << "switch back to fused";

    net.set_input_data("fc_input", make_in(1, 3.0f));
    auto o4 = read_out(ex());

    net.set_input_data("fc_input", make_in(2, 1.0f));
    auto o5 = read_out(ex());
    const size_t pool_final = net.get_memory_pool().get_non_padded_pool_size();

    // N1: non-output consumer (pool) must see the fresh subgraph result on invalid steps
    EXPECT_EQ(o1[0], 8.0f); EXPECT_EQ(o1[4], 16.0f);
    EXPECT_EQ(o2[0], 16.0f); EXPECT_EQ(o2[4], 32.0f) << "N1: consumer read stale fused buffer";
    EXPECT_EQ(o3[0], 8.0f); EXPECT_EQ(o3[4], 16.0f);
    EXPECT_EQ(o4[0], 24.0f); EXPECT_EQ(o4[4], 48.0f) << "N1: consumer read stale fused buffer";
    EXPECT_EQ(o5[0], 8.0f); EXPECT_EQ(o5[4], 16.0f);

    // F1: pool must not grow across the valid <-> invalid transitions
    EXPECT_LE(pool_final, pool_after_first_valid) << "F1: pooled fused output buffer orphaned per transition";
}

TEST(prepare_primitive_fusing, unfused_subgraph_waits_for_deps_in_oooq) {
    // act -> conv(+eltw fused). When the fusion becomes invalid at runtime, conv is executed as an unfused subgraph
    // which must still receive the dependency events of its producers in out-of-order queue.
    auto& engine = get_test_engine();
    if (engine.get_device_info().supports_immad)
        return;

    tests::random_generator rg(GET_SUITE_NAME);
    topology topology;
    auto conv_in_layout = layout{ov::PartialShape{1, 3, -1, -1}, data_types::f16, format::bfyx};
    auto weight_layout = layout{ov::PartialShape{10, 3, 3, 3}, data_types::f16, format::bfyx};
    auto weight_mem = engine.allocate_memory(weight_layout);
    auto weight_data = rg.generate_random_4d<ov::float16>(10, 3, 3, 3, -1, 1);
    set_values(weight_mem, weight_data);
    auto elt_in_layout = layout{ov::PartialShape{1, 10, -1, -1}, data_types::f16, format::bfyx};

    topology.add(data("weights", weight_mem));
    topology.add(input_layout("conv_input", conv_in_layout));
    topology.add(input_layout("elt_input", elt_in_layout));
    topology.add(activation("act", input_info("conv_input"), activation_func::relu));
    topology.add(convolution("conv", input_info("act"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(eltwise("eltw", {input_info("conv"), input_info("elt_input")}, eltwise_mode::prod));
    topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    // conv output is 1x10x1x1 while eltwise input is 1x10x5x5 => invalid fusion
    auto conv_input_data = rg.generate_random_4d<ov::float16>(1, 3, 3, 3, -1, 1);
    auto conv_input_mem = engine.allocate_memory(layout{ov::PartialShape{1, 3, 3, 3}, data_types::f16, format::bfyx});
    set_values(conv_input_mem, conv_input_data);

    auto elt_input_data = rg.generate_random_4d<ov::float16>(1, 10, 5, 5, -10, 10);
    auto elt_input_mem = engine.allocate_memory(layout{ov::PartialShape{1, 10, 5, 5}, data_types::f16, format::bfyx});
    set_values(elt_input_mem, elt_input_data);

    net.set_input_data("conv_input", conv_input_mem);
    net.set_input_data("elt_input", elt_input_mem);
    net.execute();

    const auto& conv_inst = net.get_primitive("conv");
    ASSERT_TRUE(conv_inst->has_unfused_subgraph());
    ASSERT_FALSE(conv_inst->get_impl_params()->dep_events.empty());
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_removal_check) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ { 2, 32 }, data_types::f16, format::bfyx });
    auto weights = engine.allocate_memory({{ 32, 2 }, data_types::f32, format::bfyx });

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        permute("permute", input_info("weights"), {1, 0}),
        reorder("reorder_dt", input_info("permute"), format::fbyx, data_types::f16),
        fully_connected("fc", input_info("input"), { "reorder_dt" }, "", data_types::f16)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    if (engine.get_device_info().supports_immad) {
        ov::intel_gpu::ImplementationDesc fc_impl = { format::bfyx, "", impl_types::onednn };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"fc", fc_impl} }));
    }

    auto prog = program::build_program(engine, topology, config, false, true);

    prog->get_layout_optimizer().set_implementation_forcing(config.get_force_implementations());
    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_TRUE(!has_node(*prog, "permute"));
    ASSERT_EQ(prog->get_node("weights").get_output_layout().format, format::fbyx);

    if (engine.get_device_info().supports_immad) {
        ASSERT_TRUE(has_node(*prog, "reorder_dt"));
        ASSERT_EQ(prog->get_node("reorder_dt").get_output_layout().format, format::bfyx);
    }
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_accuracy_test) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ { 2, 32 }, data_types::f16, format::bfyx });
    auto weights = engine.allocate_memory({{ 32, 2 }, data_types::f32, format::bfyx });

    tests::random_generator rg(GET_SUITE_NAME);
    auto input_data = rg.generate_random_2d<ov::float16>(2, 32, -1, 1);
    auto weights_data = rg.generate_random_2d<float>(32, 2, -1, 1);

    set_values(input, flatten_2d(format::bfyx, input_data));
    set_values(weights, flatten_2d(format::bfyx, weights_data));

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        reorder("reorder_dt", input_info("weights"), format::bfyx, data_types::f16,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        permute("permute", input_info("reorder_dt"), {1, 0}),
        fully_connected("fc", input_info("input"), { "permute" }, "", data_types::f16)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    cldnn::network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    auto output = outputs.at("fc").get_memory();
    cldnn::mem_lock<ov::float16> output_ptr(output, get_test_stream());

    ExecutionConfig config_ref = get_test_default_config(engine);
    config_ref.set_property(ov::intel_gpu::optimize_data(false));
    config_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    cldnn::network network_ref(engine, topology, config_ref);
    network_ref.set_input_data("input", input);

    auto outputs_ref = network_ref.execute();
    auto output_ref = outputs_ref.at("fc").get_memory();
    cldnn::mem_lock<ov::float16> output_ptr_ref(output_ref, get_test_stream());

    for (size_t i = 0; i < output_ptr_ref.size(); ++i) {
        ASSERT_EQ(output_ptr[i], output_ptr_ref[i]);
    }
}

// Regression test for https://github.com/openvinotoolkit/openvino/issues/39700:
// a rank-3 [1, N, K] weights constant transposed by {0, 2, 1} must not be fused as a swap of its outer dims.
TEST(prepare_primitive_fusing, fuse_constant_transposes_3d_weights_accuracy_test) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "FC with non-transposed constant weights is only produced for oneDNN (XMX) devices";
    }

    const size_t T = 2, K = 32, N = 4;
    auto input = engine.allocate_memory({ { 1, T, K }, data_types::f16, format::bfyx });
    auto weights = engine.allocate_memory({ { 1, N, K }, data_types::f16, format::bfyx });

    tests::random_generator rg(GET_SUITE_NAME);
    auto input_data = rg.generate_random_1d<ov::float16>(T * K, -1, 1);
    auto weights_data = rg.generate_random_1d<ov::float16>(N * K, -1, 1);
    set_values(input, input_data);
    set_values(weights, weights_data);

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        permute("permute", input_info("weights"), {0, 2, 1}),
        fully_connected("fc", input_info("input"), "permute", "", data_types::f16, 3, 3, false)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    cldnn::network network(engine, topology, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    auto output = outputs.at("fc").get_memory();
    cldnn::mem_lock<ov::float16> output_ptr(output, get_test_stream());

    ASSERT_EQ(output_ptr.size(), T * N);
    for (size_t t = 0; t < T; ++t) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.f;
            for (size_t k = 0; k < K; ++k) {
                ref += static_cast<float>(input_data[t * K + k]) * static_cast<float>(weights_data[n * K + k]);
            }
            ASSERT_NEAR(static_cast<float>(output_ptr[t * N + n]), ref, 2e-2f) << "t=" << t << " n=" << n;
        }
    }
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_multiple_users) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "The weights format reorder is only inserted for oneDNN fully connected";
    }

    auto input = engine.allocate_memory({{2, 32}, data_types::f16, format::bfyx});
    auto weights = engine.allocate_memory({{32, 2}, data_types::f16, format::bfyx});

    topology topology(input_layout("input", input->get_layout()),
                      data("weights", weights),
                      permute("permute", input_info("weights"), {1, 0}),
                      fully_connected("fc0", input_info("input"), {"permute"}, "", data_types::f16),
                      fully_connected("fc1", input_info("input"), {"permute"}, "", data_types::f16),
                      fully_connected("fc2", input_info("input"), {"permute"}, "", data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplementationDesc fc_impl = {format::bfyx, "", impl_types::onednn};
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc0", fc_impl}, {"fc1", fc_impl}, {"fc2", fc_impl}}));

    auto prog = program::build_program(engine, topology, config, false, true);
    prog->get_layout_optimizer().set_implementation_forcing(config.get_force_implementations());
    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_FALSE(has_node(*prog, "permute"));
    for (const auto& fc_id : {"fc0", "fc1", "fc2"}) {
        const auto& fc_weights = prog->get_node(fc_id).get_dependency(1);
        ASSERT_TRUE(fc_weights.is_type<reorder>()) << fc_id << " reads weights from " << fc_weights.id();
        ASSERT_EQ(fc_weights.get_output_layout().format, format::bfyx) << fc_id;
    }
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_multiple_users_accuracy_test) {
    auto& engine = get_test_engine();

    const int64_t m = 4, k = 64, n = 16;
    auto input = engine.allocate_memory({{m, k}, data_types::f16, format::bfyx});
    auto weights = engine.allocate_memory({{k, n}, data_types::f16, format::bfyx});

    tests::random_generator rg(GET_SUITE_NAME);
    auto input_data = rg.generate_random_2d<ov::float16>(m, k, -1, 1);
    auto weights_data = rg.generate_random_2d<ov::float16>(k, n, -1, 1);

    set_values(input, flatten_2d(format::bfyx, input_data));
    set_values(weights, flatten_2d(format::bfyx, weights_data));

    topology topology(input_layout("input", input->get_layout()),
                      data("weights", weights),
                      permute("permute", input_info("weights"), {1, 0}),
                      activation("act1", input_info("input"), activation_func::negative),
                      activation("act2", input_info("input"), activation_func::abs),
                      fully_connected("fc0", input_info("input"), {"permute"}, "", data_types::f16),
                      fully_connected("fc1", input_info("act1"), {"permute"}, "", data_types::f16),
                      fully_connected("fc2", input_info("act2"), {"permute"}, "", data_types::f16));

    auto run = [&](bool optimize) {
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(optimize));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cldnn::network network(engine, topology, config);
        network.set_input_data("input", input);
        auto outputs = network.execute();
        std::vector<std::vector<ov::float16>> results;
        for (const auto& id : {"fc0", "fc1", "fc2"}) {
            cldnn::mem_lock<ov::float16> ptr(outputs.at(id).get_memory(), get_test_stream());
            results.emplace_back(ptr.begin(), ptr.end());
        }
        return results;
    };

    auto results = run(true);
    auto results_ref = run(false);

    for (size_t fc = 0; fc < results_ref.size(); ++fc) {
        ASSERT_EQ(results[fc].size(), results_ref[fc].size());
        for (size_t i = 0; i < results_ref[fc].size(); ++i) {
            ASSERT_NEAR(results[fc][i], results_ref[fc][i], 1e-2f) << "fc" << fc << " index " << i;
        }
    }
}

// Same graph the plugin builds for MatMul(x, Constant) under f16 inference: data(f32) -> permute -> Convert -> FC.
// Here the transposed weight is shared by two FCs, as when one Linear layer is reused across unrolled steps.
TEST(prepare_primitive_fusing, fuse_constant_transposes_shared_weights_accuracy) {
    auto& engine = get_test_engine();
    const int64_t ifm = 29;
    const int64_t ofm = 64;

    tests::random_generator rg(GET_SUITE_NAME);
    auto weights_data = rg.generate_random_1d<float>(ifm * ofm, -1, 1);
    auto input0_data = rg.generate_random_1d<ov::float16>(ifm, -1, 1);
    auto input1_data = rg.generate_random_1d<ov::float16>(ifm, -1, 1);

    auto weights = engine.allocate_memory({ov::PartialShape{ifm, ofm}, data_types::f32, format::bfyx});
    auto input0 = engine.allocate_memory({ov::PartialShape{1, ifm}, data_types::f16, format::bfyx});
    auto input1 = engine.allocate_memory({ov::PartialShape{1, ifm}, data_types::f16, format::bfyx});
    set_values(weights, weights_data);
    set_values(input0, input0_data);
    set_values(input1, input1_data);

    topology topology(
        input_layout("input0", input0->get_layout()),
        input_layout("input1", input1->get_layout()),
        data("weights", weights),
        permute("permute", input_info("weights"), {1, 0}),
        reorder("convert", input_info("permute"), format::any, data_types::f16,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        fully_connected("fc0", input_info("input0"), "convert", "", data_types::f16),
        fully_connected("fc1", input_info("input1"), "convert", "", data_types::f16),
        reorder("out0", input_info("fc0"), format::bfyx, data_types::f32),
        reorder("out1", input_info("fc1"), format::bfyx, data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (engine.get_device_info().supports_immad) {
        ov::intel_gpu::ImplementationDesc fc_impl = { format::bfyx, "", impl_types::onednn };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"fc0", fc_impl}, {"fc1", fc_impl} }));
    }

    cldnn::network network(engine, topology, config);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    auto outputs = network.execute();

    auto check = [&](const primitive_id& out_id, const std::vector<ov::float16>& input_data) {
        cldnn::mem_lock<float> output_ptr(outputs.at(out_id).get_memory(), get_test_stream());
        ASSERT_EQ(output_ptr.size(), static_cast<size_t>(ofm));
        for (int64_t o = 0; o < ofm; ++o) {
            float ref = 0.f;
            for (int64_t i = 0; i < ifm; ++i)
                ref += static_cast<float>(input_data[i]) * weights_data[i * ofm + o];
            ASSERT_NEAR(output_ptr[o], ref, 5e-2f) << out_id << " output " << o;
        }
    };
    check("out0", input0_data);
    check("out1", input1_data);
}

// FC with a 3D [1, ifm, ofm] or 4D [1, 1, ifm, ofm] constant weight whose last two dims are transposed, as built for
// MatMul(x, Constant): f32 weights with an f16 hint, or FP16-compressed IR weights with an f32 hint.
static void test_fuse_constant_transposes_nd_weights(size_t rank, data_types weights_dt, data_types compute_dt) {
    auto& engine = get_test_engine();
    const int64_t rows = 4;
    const int64_t ifm = 16;
    const int64_t ofm = 8;
    const bool is_4d = rank == 4;

    tests::random_generator rg(GET_SUITE_NAME);
    auto weights_data = rg.generate_random_1d<float>(ifm * ofm, -1, 1);
    auto input_data = rg.generate_random_1d<float>(rows * ifm, -1, 1);

    auto weights = engine.allocate_memory({is_4d ? ov::PartialShape{1, 1, ifm, ofm} : ov::PartialShape{1, ifm, ofm}, weights_dt, format::bfyx});
    auto input = engine.allocate_memory({is_4d ? ov::PartialShape{1, 1, rows, ifm} : ov::PartialShape{1, rows, ifm}, compute_dt, format::bfyx});
    // Rounds f16-stored data in place so the reference uses the same values.
    auto fill = [](memory::ptr mem, std::vector<float>& values) {
        if (mem->get_layout().data_type == data_types::f16) {
            std::vector<ov::float16> values_f16(values.begin(), values.end());
            set_values(mem, values_f16);
            values.assign(values_f16.begin(), values_f16.end());
        } else {
            set_values(mem, values);
        }
    };
    fill(weights, weights_data);
    fill(input, input_data);

    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        permute("permute", input_info("weights"), is_4d ? std::vector<uint16_t>{0, 1, 3, 2} : std::vector<uint16_t>{0, 2, 1}),
        reorder("convert", input_info("permute"), format::any, compute_dt,
                std::vector<float>(), reorder_mean_mode::subtract, padding(), true),
        fully_connected("fc", input_info("input"), "convert", "", compute_dt, rank, rank),
        reorder("out", input_info("fc"), format::bfyx, data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (engine.get_device_info().supports_immad) {
        ov::intel_gpu::ImplementationDesc fc_impl = { format::bfyx, "", impl_types::onednn };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"fc", fc_impl} }));
    }

    cldnn::network network(engine, topology, config);
    network.set_input_data("input", input);
    auto outputs = network.execute();

    const float tolerance = compute_dt == data_types::f16 ? 5e-2f : 1e-3f;
    cldnn::mem_lock<float> output_ptr(outputs.at("out").get_memory(), get_test_stream());
    ASSERT_EQ(output_ptr.size(), static_cast<size_t>(rows * ofm));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t o = 0; o < ofm; ++o) {
            float ref = 0.f;
            for (int64_t i = 0; i < ifm; ++i)
                ref += input_data[r * ifm + i] * weights_data[i * ofm + o];
            ASSERT_NEAR(output_ptr[r * ofm + o], ref, tolerance) << "row " << r << " output " << o;
        }
    }
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_3d_weights_accuracy) {
    test_fuse_constant_transposes_nd_weights(3, data_types::f32, data_types::f16);
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_4d_weights_accuracy) {
    test_fuse_constant_transposes_nd_weights(4, data_types::f32, data_types::f16);
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_3d_f16_weights_f32_accuracy) {
    test_fuse_constant_transposes_nd_weights(3, data_types::f16, data_types::f32);
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_4d_f16_weights_f32_accuracy) {
    test_fuse_constant_transposes_nd_weights(4, data_types::f16, data_types::f32);
}

// End-to-end accuracy of a thin f16 MatMul that takes the non-transposed FC weight path on XMX
// (ConvertMatMulToFullyConnected). With a per-channel Multiply of the given rank, MatMulMultiplyFusion
// folds the scale into rank-3/4 [1, ..., N, K] weights, so the reverse weights Transpose is N-D; without
// it the weights stay 2D. Checks that fuse_constant_transposes() keeps the right axes in both cases.
static void test_thin_matmul_non_transposed_weights_accuracy(size_t rank, bool with_multiply) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Non-transposed FC weight path requires XMX (supports_immad)";
    }

    constexpr size_t M = 32, K = 512, N = 256;
    std::vector<float> x_data(M * K);
    std::vector<float> w_data(N * K);
    std::vector<float> s_data(N, 1.0f);
    for (size_t i = 0; i < x_data.size(); ++i) {
        x_data[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }
    for (size_t n = 0; n < N; ++n) {
        if (with_multiply) {
            s_data[n] = 0.25f + 0.5f * static_cast<float>(n % 7) / 6.0f;
        }
        for (size_t k = 0; k < K; ++k) {
            w_data[n * K + k] = static_cast<float>(static_cast<int>((n * 13 + k * 7) % 19) - 9) * 0.0625f;
        }
    }

    std::vector<float> expected(M * N, 0.0f);
    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                acc += x_data[m * K + k] * w_data[n * K + k];
            }
            expected[m * N + n] = acc * s_data[n];
        }
    }

    ov::Shape x_shape(rank - 1, 1);
    x_shape.insert(x_shape.end(), {M, K});
    ov::Shape s_shape(rank - 1, 1);
    s_shape.push_back(N);

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, x_shape);
    auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{N, K}, w_data);
    std::shared_ptr<ov::Node> out = std::make_shared<ov::op::v0::MatMul>(x, w, false, true);
    if (with_multiply) {
        auto s = ov::op::v0::Constant::create(ov::element::f16, s_shape, s_data);
        out = std::make_shared<ov::op::v1::Multiply>(out, s);
    }
    auto model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});

    ov::Core core;
    const auto device_name = get_engine_gpu_device_name();
    auto compiled = core.compile_model(model, device_name, ov::hint::inference_precision(ov::element::f16));
    auto req = compiled.create_infer_request();
    std::vector<ov::float16> x_f16(x_data.begin(), x_data.end());
    req.set_input_tensor(0, ov::Tensor(ov::element::f16, x_shape, x_f16.data()));
    req.infer();
    const auto* actual = req.get_output_tensor().data<const ov::float16>();
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(expected[i], static_cast<float>(actual[i]), 0.25f) << "Mismatch at index " << i;
    }
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_matmul_multiply_fusion_rank3_weights_accuracy) {
    test_thin_matmul_non_transposed_weights_accuracy(3, true);
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_matmul_multiply_fusion_rank4_weights_accuracy) {
    test_thin_matmul_non_transposed_weights_accuracy(4, true);
}

TEST(prepare_primitive_fusing, fuse_constant_transposes_thin_matmul_non_transposed_weights_accuracy) {
    test_thin_matmul_non_transposed_weights_accuracy(3, false);
}

// Regression: a thin f16/bf16 MatMul on the non-transposed (KN) FC path followed by a u8-output quantize.
// oneDNN FC executes KN but cannot produce u8 output for uncompressed f16/bf16 weights; the OCL FCs can
// produce u8 output but reject KN. So if prepare_primitive_fusing() fused Convert(FakeQuantize(mm)) into
// the FC, the resulting u8-output FC would have no implementation and program build would fail
// ("No layout format available for fullyconnected ... data_type: u8"). The fusion must be declined,
// keeping a float FC + a separate u8 quantize primitive. Values are chosen so the u8 result is exact and
// device-independent: the dot product is `expected_sum`, FQ [-r,r]->[0,255] gives round(191.25) = 191.
static void test_kn_fc_with_u8_output_quantize(size_t K, float x_val, float fq_range, ov::element::Type infer_prec) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Non-transposed FC weight path requires XMX (supports_immad)";
    }

    constexpr size_t M = 4, N = 16;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{M, K});
    std::vector<ov::float16> w_data(N * K, ov::float16(0.25f));
    // [N, K] weights + transpose_b=true => MatMul takes the [K, N] non-transposed path after conversion.
    auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{N, K}, w_data);
    auto mm = std::make_shared<ov::op::v0::MatMul>(x, w, false, true);
    auto scalar = [](float v) {
        return ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{v});
    };
    auto fq = std::make_shared<ov::op::v0::FakeQuantize>(mm, scalar(-fq_range), scalar(fq_range), scalar(0.f), scalar(255.f), 256);
    auto convert = std::make_shared<ov::op::v0::Convert>(fq, ov::element::u8);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{convert}, ov::ParameterVector{x});

    ov::Core core;
    const auto device_name = get_engine_gpu_device_name();
    std::shared_ptr<ov::CompiledModel> compiled;
    ASSERT_NO_THROW(compiled = std::make_shared<ov::CompiledModel>(
        core.compile_model(model, device_name, ov::hint::inference_precision(infer_prec))))
        << "u8-output FC must not be left without an implementation";

    // Structural pin: the u8 quantize must remain a separate primitive on the FC output (the FC itself
    // must not carry the u8 output type). Also require that the FC was actually present and executed on the
    // non-transposed (KN) path (oneDNN jit gemm), so the assertions cannot pass vacuously.
    bool fc_seen = false;
    bool fc_outputs_u8 = false;
    bool fc_is_kn_onednn = false;
    for (const auto& node : compiled->get_runtime_model()->get_ordered_ops()) {
        const auto& rt = node->get_rt_info();
        auto lt = rt.find("layerType");
        if (lt != rt.end() && lt->second.as<std::string>() == "FullyConnected") {
            fc_seen = true;
            fc_outputs_u8 = node->get_output_element_type(0) == ov::element::u8;
            auto pt = rt.find("primitiveType");
            fc_is_kn_onednn = pt != rt.end() && pt->second.as<std::string>().find("gemm") != std::string::npos;
        }
    }
    ASSERT_TRUE(fc_seen) << "Expected a FullyConnected in the compiled graph";
    ASSERT_FALSE(fc_outputs_u8) << "Fused u8 quantize must not be absorbed into the FullyConnected";
    ASSERT_TRUE(fc_is_kn_onednn) << "Expected the KN (oneDNN gemm) FullyConnected path";

    auto req = compiled->create_infer_request();
    std::vector<ov::float16> x_data(M * K, ov::float16(x_val));
    req.set_input_tensor(ov::Tensor(ov::element::f16, ov::Shape{M, K}, x_data.data()));
    req.infer();
    const auto* actual = req.get_output_tensor().data<const uint8_t>();
    for (size_t i = 0; i < M * N; ++i) {
        ASSERT_EQ(static_cast<int>(actual[i]), 191) << "u8 quantized output mismatch at index " << i;
    }
}

// K=64: 64 taps of 0.25*0.25 => 4.0, FQ [-8,8].
TEST(prepare_primitive_fusing, thin_matmul_kn_fc_with_u8_output_quantize_is_executable) {
    test_kn_fc_with_u8_output_quantize(64, 0.25f, 8.f, ov::element::f16);
}

// K=8192 takes the large-K KN rule that predates the thin-M region: 8192 taps of 0.25/64 => 32.0, FQ [-64,64].
TEST(prepare_primitive_fusing, large_k_matmul_kn_fc_with_u8_output_quantize_is_executable) {
    test_kn_fc_with_u8_output_quantize(8192, 1.f / 64.f, 64.f, ov::element::f16);
}

TEST(prepare_primitive_fusing, thin_matmul_kn_fc_bf16_with_u8_output_quantize_is_executable) {
    test_kn_fc_with_u8_output_quantize(64, 0.25f, 8.f, ov::element::bf16);
}

TEST(prepare_primitive_fusing, can_profiling_data_when_fuse_illegal) {
    auto& engine = get_test_engine();
    auto weights = engine.allocate_memory({ov::PartialShape{2, 10}, data_types::u8, format::bfyx});
    auto in_layout = layout{ov::PartialShape::dynamic(2), data_types::u8, format::bfyx};
    auto in_eltw_layout = layout{ov::PartialShape::dynamic(2), data_types::f32, format::bfyx};

    set_values<uint8_t>(weights, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    topology topology;
    topology.add(data("weights", weights));
    topology.add(input_layout("input", in_layout));
    topology.add(input_layout("extra_input", in_eltw_layout));
    topology.add(fully_connected("fc", input_info("input"), {"weights"}, "", data_types::f32));
    topology.add(eltwise("eltw", {input_info("fc"), input_info("extra_input")}, eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::queue_type(ov::intel_gpu::QueueTypes::in_order));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::enable_profiling(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node_with_type<eltwise>(*prog));

    cldnn::network net(prog, 0);

    auto input_memory = engine.allocate_memory(layout{ov::PartialShape{1, 10}, data_types::u8, format::bfyx});
    auto extra_input_memory = engine.allocate_memory(layout{ov::PartialShape{2, 2}, data_types::f32, format::bfyx});
    set_values<uint8_t>(input_memory, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    set_values<float>(extra_input_memory, {10, 20, 30, 40});

    net.set_input_data("input", input_memory);
    net.set_input_data("extra_input", extra_input_memory);

    auto output = net.execute();
    for (auto& iter : output)
        ASSERT_NE(iter.second.get_event(), nullptr);
}

TEST(prepare_primitive_fusing, dont_fuse_eltwise_to_dyn_dts) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto in_layout = layout{ ov::PartialShape{-1, -1, -1, -1}, data_types::f32, format::bfyx };
    auto weight_layout = layout{ ov::PartialShape{32, 32, 3, 3}, data_types::f32, format::bfyx};
    auto weight_mem = engine.allocate_memory(weight_layout);
    auto weight_data = rg.generate_random_4d<ov::float16>(32, 32, 3, 3, -1, 1);
    set_values(weight_mem, weight_data);
    auto scale_layout = layout{ ov::PartialShape{1, 2, 1, 1}, data_types::f32, format::bfyx };
    auto scale_mem = engine.allocate_memory(scale_layout);
    auto elt_layout = layout{ ov::PartialShape{1, 2, 32, 32}, data_types::f32, format::bfyx };
    auto elt_mem = engine.allocate_memory(elt_layout);

    topology topology;

    topology.add(data("weights", weight_mem));
    topology.add(input_layout("input", in_layout));
    topology.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(depth_to_space("depth_to_space", input_info("conv"), 4, depth_to_space_mode::blocks_first));
    topology.add(data("scale1_data", scale_mem));
    topology.add(eltwise("scale1", { input_info("depth_to_space"), input_info("scale1_data") }, eltwise_mode::prod, data_types::f32));
    topology.add(activation("actv1", input_info("scale1"), activation_func::relu));
    topology.add(data("eltw_data", elt_mem));
    topology.add(eltwise("eltw", { input_info("actv1"), input_info("eltw_data") }, eltwise_mode::sum, data_types::f32));
    topology.add(reorder("reorder_bfyx", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_TRUE(has_node(*prog, "scale1"));
}

static void move_next(program& p, primitive_id node_id, primitive_id key_id) {
    auto n = &p.get_node(node_id);
    p.get_processing_order().erase(&p.get_node(node_id));
    p.get_processing_order().insert_next(&p.get_node(key_id), n);
}

TEST(prepare_primitive_fusing, fuse_by_priotizing_to_parent_in_fusing_history) {
    //    in1    in2                   in1   in2
    //     |      |                     |     |
    //   conv1  conv2                   |   conv2
    //     |      |                     |    /
    //   actv1  eltw1                   |   /
    //    /   \   |                     |  /
    //  eltw2   eltw3      ----->     conv1 (actv1, eltw2, eltw3, eltw4, eltw5, eltw6)
    //    |       |                     |
    //  eltw4     |                     |
    //    |       |                     |
    //  eltw6 -- eltw5                  |
    //            |                     |
    //           eltw7                eltw7
    //
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto in_layout      = layout{ ov::PartialShape{32, 96, -1, -1}, data_types::f32, format::bfyx };
    auto weights_layout = layout{ ov::PartialShape{32, 96, 1, 1}, data_types::f32, format::bfyx};
    auto eltwise_layout = layout{ ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx };

    auto weights_memory = engine.allocate_memory(weights_layout);
    auto eltwise_memory = engine.allocate_memory(eltwise_layout);

    auto weights_data   = rg.generate_random_4d<ov::float16>(32, 96, 1, 1, 1, 1);
    auto eltwise_data   = rg.generate_random_1d<ov::float16>(1, 1, 1, 1);

    topology topology(
        input_layout("input1", in_layout),
        input_layout("input2", in_layout),
        data("weight1", weights_memory),
        data("weight2", weights_memory),
        data("data1", eltwise_memory),
        data("data2", eltwise_memory),
        data("data3", eltwise_memory),
        data("data4", eltwise_memory),
        data("data5", eltwise_memory),
        convolution("conv1", input_info("input1"), "weight1", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
        convolution("conv2", input_info("input2"), "weight2", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
        activation("actv1", input_info("conv1"), activation_func::hard_sigmoid),
        eltwise("eltw1", { input_info("conv2"), input_info("data1") }, eltwise_mode::sum, data_types::f32),
        eltwise("eltw2", { input_info("actv1"), input_info("data2") }, eltwise_mode::prod, data_types::f32),
        eltwise("eltw3", { input_info("actv1"), input_info("eltw1") }, eltwise_mode::sub, data_types::f32),
        eltwise("eltw4", { input_info("eltw2"), input_info("data3") }, eltwise_mode::prod, data_types::f32),
        eltwise("eltw5", { input_info("eltw3"), input_info("eltw6") }, eltwise_mode::prod, data_types::f32),
        eltwise("eltw6", { input_info("eltw4"), input_info("data4") }, eltwise_mode::sum, data_types::f32),
        eltwise("eltw7", { input_info("eltw5"), input_info("data5") }, eltwise_mode::prod, data_types::f32)
    );


    set_values(weights_memory, weights_data);
    set_values(eltwise_memory, eltwise_data);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto program = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(program, nullptr);

    int32_t process_number_conv1 = program->get_processing_order().get_processing_number(&program->get_node("conv1"));
    int32_t process_number_conv2 = program->get_processing_order().get_processing_number(&program->get_node("conv2"));

    if (process_number_conv1 > process_number_conv2) {
        // Change the processing order to create a expected test case,
        // where fused_idx < peer_idx and the processing order of parents[0] is lower than parents[1].
        //
        // index  : 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
        // before : w2| w1| i2| c2| i1| c1| a1| d5| d4| d3| d2 | e2 | e4 | e6 | d1 | e1 | e3 | e5 | e7 |
        // after  : w1| w2| i1| c1| a1| i2| c2| d5| d4| d3| d2 | d1 | e1 | e2 | e3 | e4 | e6 | e5 | e7 |
        //
        // w : weights
        // i : input
        // c : convolution
        // a : activation
        // d : data
        // e : eltwise
        //
        move_next(*program, "weight2", "weight1");
        move_next(*program, "input1" , "weight2");
        move_next(*program, "conv1"  , "input1" );
        move_next(*program, "actv1"  , "conv1"  );
        move_next(*program, "data1"  , "data2"  );
        move_next(*program, "eltw1"  , "data1"  );
        move_next(*program, "eltw3"  , "eltw2"  );
    }

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*program);

    ASSERT_FALSE(has_node(*program, "actv1"));
    ASSERT_FALSE(has_node(*program, "eltw3"));
    ASSERT_FALSE(has_node(*program, "eltw4"));
    ASSERT_FALSE(has_node(*program, "eltw5"));
    ASSERT_FALSE(has_node(*program, "eltw6"));
}

TEST(prepare_primitive_fusing, dont_fuse_bias_when_multiple_users) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx };
    auto weights = engine.allocate_memory({ ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx });
    auto bias = engine.allocate_memory({ ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx });

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(data("bias", bias));
    topology.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(activation("act", input_info("conv"), activation_func::relu));
    topology.add(eltwise("eltw", { input_info("conv"), input_info("bias") }, eltwise_mode::sum));
    topology.add(reorder("reorder_act", input_info("act"), format::bfyx, data_types::f32));
    topology.add(reorder("reorder_eltw", input_info("eltw"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_TRUE(has_node(*prog, "eltw"));
    ASSERT_TRUE(has_node(*prog, "conv"));
}

TEST(prepare_primitive_fusing, fuse_bias_to_dynamic_deconvolution) {
    auto& engine = get_test_engine();

    auto bias_is_fused = [&](const ov::PartialShape& add_shape, bool deconv_is_output = false) {
        auto weights = engine.allocate_memory({ov::PartialShape{16, 16, 2, 2}, data_types::f32, format::bfyx});
        auto add_data = engine.allocate_memory({add_shape, data_types::f32, format::bfyx});

        topology topology;
        topology.add(input_layout("input", layout{ov::PartialShape{-1, 16, 8, 8}, data_types::f32, format::bfyx}));
        topology.add(data("weights", weights));
        topology.add(data("add_data", add_data));
        topology.add(deconvolution("deconv", input_info("input"), "weights", "", 1, {2, 2}, {0, 0}, {1, 1}, {0, 0}, {0, 0}, {0, 0}, false));
        topology.add(eltwise("eltw", {input_info("deconv"), input_info("add_data")}, eltwise_mode::sum));
        topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (deconv_is_output) {
            config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"deconv", "reorder"}));
        }
        auto prog = program::build_program(engine, topology, config, false, true);

        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

        return prog->get_node("deconv").as<deconvolution>().bias_term();
    };

    ASSERT_TRUE(bias_is_fused(ov::PartialShape{1, 16, 1, 1}));
    ASSERT_FALSE(bias_is_fused(ov::PartialShape{1, 16, 16, 16}));
    // NUMPY broadcasting aligns [1, 16] with the last dims, so it is a per-x addend
    ASSERT_FALSE(bias_is_fused(ov::PartialShape{1, 16}));
    ASSERT_FALSE(bias_is_fused(ov::PartialShape{1, 16, 1, 1}, true));
}

TEST(prepare_primitive_fusing, fuse_bias_to_static_fc_only_along_output_features) {
    auto& engine = get_test_engine();

    // FC [..., K] x [N, K] -> [..., N] followed by a sum with a constant
    auto bias_is_fused = [&](ov::PartialShape in_shape, int64_t n, ov::PartialShape add_shape, bool new_shape_infer, bool pad_to_4d = false) {
        const size_t input_size = in_shape.size();
        const int64_t k = in_shape[input_size - 1].get_length();
        if (pad_to_4d) {
            // The plugin keeps static 2D and 3D shapes in 4D layouts padded with trailing ones for legacy shape infer
            for (auto* shape : {&in_shape, &add_shape}) {
                while (shape->size() < 4) {
                    shape->push_back(1);
                }
            }
        }
        auto weights = engine.allocate_memory({ov::PartialShape{n, k}, data_types::f32, format::bfyx});
        auto add_data = engine.allocate_memory({add_shape, data_types::f32, format::bfyx});

        topology topology;
        topology.add(input_layout("input", layout{in_shape, data_types::f32, format::bfyx}));
        topology.add(data("weights", weights));
        topology.add(data("add_data", add_data));
        topology.add(fully_connected("fc", input_info("input"), "weights", "", input_size, 2));
        topology.add(eltwise("eltw", {input_info("fc"), input_info("add_data")}, eltwise_mode::sum));
        topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(new_shape_infer));
        auto prog = program::build_program(engine, topology, config, false, true);

        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

        return prog->get_node("fc").as<fully_connected>().bias_term();
    };

    // Constants of the FC output rank: legacy shape infer with 4D layouts as the plugin creates them,
    // legacy shape infer with layouts of the logical rank as unit tests create them, and new shape infer
    for (auto [new_shape_infer, pad_to_4d] : {std::make_pair(false, true), std::make_pair(false, false), std::make_pair(true, false)}) {
        SCOPED_TRACE(std::string(new_shape_infer ? "new" : "legacy") + " shape infer" + (pad_to_4d ? ", 4D layouts" : ""));
        // A 4D FC keeps N in its innermost dim, so neither a scalar nor a per-channel constant is a bias (CVS-191245)
        EXPECT_FALSE(bias_is_fused(ov::PartialShape{1, 1, 10, 1}, 10, ov::PartialShape{1, 1, 1, 1}, new_shape_infer, pad_to_4d));
        EXPECT_FALSE(bias_is_fused(ov::PartialShape{1, 4, 10, 16}, 12, ov::PartialShape{1, 4, 1, 1}, new_shape_infer, pad_to_4d));
        // A per-row constant of a 3D FC is not a bias, even when its size equals N
        EXPECT_FALSE(bias_is_fused(ov::PartialShape{1, 12, 16}, 12, ov::PartialShape{1, 12, 1}, new_shape_infer, pad_to_4d));
        // The constant holds one value per output feature N
        EXPECT_TRUE(bias_is_fused(ov::PartialShape{10, 8}, 16, ov::PartialShape{1, 16}, new_shape_infer, pad_to_4d));
        EXPECT_TRUE(bias_is_fused(ov::PartialShape{1, 12, 8}, 16, ov::PartialShape{1, 1, 16}, new_shape_infer, pad_to_4d));
        EXPECT_TRUE(bias_is_fused(ov::PartialShape{1, 4, 10, 8}, 16, ov::PartialShape{1, 1, 1, 16}, new_shape_infer, pad_to_4d));
    }

    // New shape infer keeps a lower rank constant, which NUMPY broadcasting aligns with the innermost dims
    EXPECT_FALSE(bias_is_fused(ov::PartialShape{1, 1, 10, 1}, 10, ov::PartialShape{}, true));
    EXPECT_FALSE(bias_is_fused(ov::PartialShape{1, 12, 16}, 12, ov::PartialShape{12, 1}, true));
    EXPECT_TRUE(bias_is_fused(ov::PartialShape{1, 4, 10, 8}, 16, ov::PartialShape{16}, true));
}

TEST(prepare_primitive_fusing, dont_fuse_bias_to_fc_with_fused_swiglu) {
    auto& engine = get_test_engine();

    // FC [..., K] x [2N, K] -> [..., 2N] with a fused swiglu -> [..., N], followed by a sum with a per-N constant
    auto check_bias_not_fused = [&](const ov::PartialShape& in_shape, int64_t n, const ov::PartialShape& add_shape, bool new_shape_infer) {
        const size_t input_size = in_shape.size();
        const int64_t k = in_shape[input_size - 1].get_length();
        auto weights = engine.allocate_memory({ov::PartialShape{2 * n, k}, data_types::f32, format::bfyx});
        auto add_data = engine.allocate_memory({add_shape, data_types::f32, format::bfyx});

        // Legacy shape infer takes the swiglu output size from the primitive, as the plugin sets it
        tensor swiglu_size;
        if (!new_shape_infer) {
            auto out_shape = in_shape;
            out_shape[input_size - 1] = n;
            swiglu_size = layout{out_shape, data_types::f32, format::bfyx}.get_tensor();
        }

        topology topology;
        topology.add(input_layout("input", layout{in_shape, data_types::f32, format::bfyx}));
        topology.add(data("weights", weights));
        topology.add(data("add_data", add_data));
        topology.add(fully_connected("fc", input_info("input"), "weights", "", input_size, 2));
        topology.add(swiglu("swiglu", input_info("fc"), -1, n, ov::op::internal::GLU::GluType::Swish, 0, swiglu_size));
        topology.add(eltwise("eltw", {input_info("swiglu"), input_info("add_data")}, eltwise_mode::sum));
        topology.add(reorder("reorder", input_info("eltw"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(new_shape_infer));
        auto prog = program::build_program(engine, topology, config, false, true);

        // fuse_swiglu fuses it only on GPUs with 128 or more EUs and without XMX, for f16 inputs and i4/u4 weights
        std::map<primitive_id, std::vector<std::pair<primitive_id, size_t>>> fusing_history;
        prog->fuse_nodes(prog->get_node("fc"), prog->get_node("swiglu"), &fusing_history);

        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

        // Fusing the sum as a bias would replace the FC by a new node without the swiglu, giving it 2N outputs
        auto& fc = prog->get_node("fc").as<fully_connected>();
        const auto& fused_prims = fc.get_fused_primitives();
        EXPECT_FALSE(fc.bias_term());
        EXPECT_TRUE(has_node(*prog, "eltw"));
        EXPECT_TRUE(std::any_of(fused_prims.begin(), fused_prims.end(), [](const fused_primitive_desc& f_desc) {
            return f_desc.is_type<swiglu>();
        }));
    };

    for (auto new_shape_infer : {false, true}) {
        SCOPED_TRACE(std::string(new_shape_infer ? "new" : "legacy") + " shape infer");
        {
            SCOPED_TRACE("2D FC");
            check_bias_not_fused(ov::PartialShape{10, 8}, 16, ov::PartialShape{1, 16}, new_shape_infer);
        }
        {
            SCOPED_TRACE("4D FC");
            check_bias_not_fused(ov::PartialShape{1, 4, 10, 8}, 16, ov::PartialShape{1, 1, 1, 16}, new_shape_infer);
        }
    }
    SCOPED_TRACE("dynamic FC");
    check_bias_not_fused(ov::PartialShape{-1, 8}, 16, ov::PartialShape{1, 16}, true);
}

// A swiglu with an activations scale factor (ScaledGLUFusion) computes act(s * gate) * up. The GatherMatmul and FC
// kernels with a fused swiglu do not apply the scale factor, so fuse_swiglu keeps such a swiglu a separate node.
TEST(prepare_primitive_fusing, dont_fuse_scaled_swiglu_to_gather_matmul) {
    auto& engine = get_test_engine();
    if (engine.get_device_info().execution_units_count < 128) {
        GTEST_SKIP() << "fuse_swiglu fuses only on GPUs with 128 or more EUs";
    }

    // GatherMatmul with f16 data and u4 weights [experts, 2N, K] -> swiglu -> [top_k, tokens, N]
    auto swiglu_is_fused = [&](float scale_factor) {
        const int64_t experts = 4;
        const int64_t k = 128;
        const int64_t n = 64;
        auto weights = engine.allocate_memory({ov::PartialShape{experts, 2 * n, k}, data_types::u4, format::bfyx});
        auto scales = engine.allocate_memory({ov::PartialShape{experts, 2 * n, 1}, data_types::f16, format::bfyx});
        auto bias = engine.allocate_memory({ov::PartialShape{1}, data_types::u8, format::bfyx});
        auto zp = engine.allocate_memory({ov::PartialShape{1}, data_types::u8, format::bfyx});

        topology topology;
        topology.add(input_layout("input", layout{ov::PartialShape{1, 4, k}, data_types::f16, format::bfyx}));
        topology.add(input_layout("indices", layout{ov::PartialShape{4, 2}, data_types::i32, format::bfyx}));
        topology.add(data("weights", weights));
        topology.add(data("bias", bias));
        topology.add(data("scales", scales));
        topology.add(data("zp", zp));
        const std::vector<input_info> bgm_inputs =
            {input_info("input"), input_info("weights"), input_info("indices"), input_info("bias"), input_info("scales"), input_info("zp")};
        topology.add(gather_matmul("bgm", bgm_inputs, false, false, 1));
        topology.add(swiglu("swiglu", input_info("bgm"), -1, n, ov::op::internal::GLU::GluType::Swish, 0, std::numeric_limits<float>::lowest(),
                            std::numeric_limits<float>::max(), 1.0f, 0.0f, tensor(), scale_factor));
        topology.add(reorder("reorder", input_info("swiglu"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto prog = program::build_program(engine, topology, config, false, true);
        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

        const auto& fused_prims = prog->get_node("bgm").get_fused_primitives();
        const bool fused = std::any_of(fused_prims.begin(), fused_prims.end(), [](const fused_primitive_desc& f_desc) {
            return f_desc.is_type<swiglu>();
        });
        EXPECT_NE(fused, has_node(*prog, "swiglu"));
        return fused;
    };

    EXPECT_TRUE(swiglu_is_fused(-1.0f));
    EXPECT_FALSE(swiglu_is_fused(4.0f));
}

TEST(prepare_primitive_fusing, dont_combine_biases_shared_with_other_users) {
    auto& engine = get_test_engine();
    const std::vector<float> bias1_values = {1.f, 2.f, 3.f, 4.f};

    // bias1 is read either by another branch or as a requested output
    auto check_bias1_kept = [&](bool bias1_is_output) {
        auto weights = engine.allocate_memory({ov::PartialShape{4, 4, 2, 2}, data_types::f32, format::bfyx});
        auto bias1 = engine.allocate_memory({ov::PartialShape{1, 4, 1, 1}, data_types::f32, format::bfyx});
        auto bias2 = engine.allocate_memory({ov::PartialShape{1, 4, 1, 1}, data_types::f32, format::bfyx});
        set_values(bias1, bias1_values);
        set_values(bias2, {10.f, 20.f, 30.f, 40.f});

        topology topology;
        topology.add(input_layout("input", layout{ov::PartialShape{-1, 4, 8, 8}, data_types::f32, format::bfyx}));
        topology.add(data("weights", weights));
        topology.add(data("bias1", bias1));
        topology.add(data("bias2", bias2));
        topology.add(deconvolution("deconv", input_info("input"), "weights", "", 1, {2, 2}, {0, 0}, {1, 1}, {0, 0}, {0, 0}, {0, 0}, false));
        topology.add(eltwise("eltw1", {input_info("deconv"), input_info("bias1")}, eltwise_mode::sum));
        topology.add(eltwise("eltw2", {input_info("eltw1"), input_info("bias2")}, eltwise_mode::sum));
        topology.add(reorder("reorder", input_info("eltw2"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (bias1_is_output) {
            config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"bias1", "reorder"}));
        } else {
            topology.add(input_layout("input2", layout{ov::PartialShape{1, 4, 1, 1}, data_types::f32, format::bfyx}));
            topology.add(eltwise("other", {input_info("input2"), input_info("bias1")}, eltwise_mode::prod));
            topology.add(reorder("reorder_other", input_info("other"), format::bfyx, data_types::f32));
        }
        auto prog = program::build_program(engine, topology, config, false, true);

        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

        ASSERT_TRUE(prog->get_node("deconv").as<deconvolution>().bias_term());
        auto bias1_mem = prog->get_node("bias1").as<data>().get_attached_memory_ptr();
        mem_lock<float, mem_lock_type::read> bias1_ptr(bias1_mem, get_test_stream());
        for (size_t i = 0; i < bias1_values.size(); ++i) {
            ASSERT_EQ(bias1_ptr[i], bias1_values[i]) << "i = " << i;
        }
    };

    check_bias1_kept(false);
    check_bias1_kept(true);
}

namespace {
// The FCs run on oneDNN only on XMX devices of a build with oneDNN
bool onednn_fc_available() {
#ifdef ENABLE_ONEDNN_FOR_GPU
    return get_test_engine().get_device_info().supports_immad;
#else
    return false;
#endif
}

memory::ptr make_f16_data(const ov::PartialShape& shape, const std::vector<ov::float16>& values) {
    auto mem = get_test_engine().allocate_memory({shape, data_types::f16, format::bfyx});
    set_values(mem, values);
    return mem;
}

std::vector<ov::float16> read_f16_data(program& prog, const primitive_id& id) {
    mem_lock<ov::float16, mem_lock_type::read> values(prog.get_node(id).as<data>().get_attached_memory_ptr(), get_test_stream());
    return {values.begin(), values.end()};
}

std::vector<ov::float16> scaled(std::vector<ov::float16> values, float factor) {
    for (auto& value : values) {
        value = ov::float16(static_cast<float>(value) * factor);
    }
    return values;
}

// The scalar multiplies that ActivationsScaling leaves around an FC of an f16 model:
// input -> [RMS(gamma) ->] * scale_down [-> Reshape] -> FC(weights [, bias]) [-> * scale_up] -> reorder "out"
struct scaled_fc_graph {
    static constexpr int64_t k = 32;
    static constexpr int64_t n = 16;

    ov::PartialShape input_shape{-1, -1, k};
    bool with_rms = false;
    bool with_reshape = false;
    bool with_bias = false;
    bool compressed_weights = false;
    // gamma and weights imported from a weight sharing context
    bool shared_constants = false;
    float scale_down = 0.25f;
    std::optional<float> scale_up;
    std::vector<ov::float16> gamma;
    std::vector<ov::float16> weights;

    scaled_fc_graph() {
        tests::random_generator rg(GET_SUITE_NAME);
        gamma = rg.generate_random_1d<ov::float16>(k, 0.5, 2);
        weights = rg.generate_random_1d<ov::float16>(n * k, -1, 1);
    }

    data constant(const primitive_id& id, const ov::PartialShape& shape, const std::vector<ov::float16>& values) const {
        data prim(id, make_f16_data(shape, values));
        prim.shared_weights = shared_constants;
        return prim;
    }

    topology build() const {
        topology topology(input_layout("input", layout{input_shape, data_types::f16, format::bfyx}));
        input_info x("input");
        if (with_rms) {
            topology.add(constant("gamma", ov::PartialShape{k}, gamma), rms("rms", x, input_info("gamma"), 1e-6f));
            x = input_info("rms");
        }
        topology.add(data("scale_down", make_f16_data(ov::PartialShape{1}, {ov::float16(scale_down)})),
                     eltwise("mul_down", {x, input_info("scale_down")}, eltwise_mode::prod));
        x = input_info("mul_down");
        size_t input_rank = input_shape.size();
        if (with_reshape) {
            topology.add(reshape("reshape", x, false, {-1, k}, ov::PartialShape{-1, k}));
            x = input_info("reshape");
            input_rank = 2;
        }
        const primitive_id bias_id = with_bias ? "bias" : "";
        if (with_bias) {
            const auto bias_shape = input_rank == 3 ? ov::PartialShape{1, 1, n} : ov::PartialShape{1, n};
            topology.add(data(bias_id, make_f16_data(bias_shape, std::vector<ov::float16>(n, ov::float16(0.5f)))));
        }
        if (compressed_weights) {
            topology.add(data("weights", get_test_engine().allocate_memory({ov::PartialShape{n, k}, data_types::u8, format::bfyx})),
                         data("decompression_scale", make_f16_data(ov::PartialShape{n, 1}, std::vector<ov::float16>(n, ov::float16(0.01f)))),
                         fully_connected("fc", x, "weights", bias_id, "decompression_scale", "", data_types::f16, input_rank, 2));
        } else {
            topology.add(constant("weights", ov::PartialShape{n, k}, weights), fully_connected("fc", x, "weights", bias_id, data_types::f16, input_rank, 2));
        }
        x = input_info("fc");
        if (scale_up) {
            topology.add(data("scale_up", make_f16_data(ov::PartialShape{1}, {ov::float16(*scale_up)})),
                         eltwise("mul_up", {x, input_info("scale_up")}, eltwise_mode::prod));
            x = input_info("mul_up");
        }
        topology.add(reorder("out", x, format::bfyx, data_types::f32));
        return topology;
    }
};

// The config of an f16 model with ACTIVATIONS_SCALE_FACTOR (left unset if not positive) and the FCs forced to fc_impl
ExecutionConfig get_activations_scaling_config(float scale_factor, impl_types fc_impl, const std::vector<primitive_id>& fcs = {"fc"}) {
    ExecutionConfig config = get_test_default_config(get_test_engine());
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (scale_factor > 0.f) {
        config.set_property(ov::hint::activations_scale_factor(scale_factor));
    }
    if (fc_impl != impl_types::any) {
        ov::intel_gpu::ImplForcingMap forcing;
        for (const auto& fc : fcs) {
            forcing[fc] = {format::bfyx, "", fc_impl};
        }
        config.set_property(ov::intel_gpu::force_implementations(forcing));
    }
    return config;
}

program::ptr run_prepare_primitive_fusing(const topology& topology, const ExecutionConfig& config) {
    auto prog = program::build_program(get_test_engine(), topology, config, false, true);
    prog->get_layout_optimizer().set_implementation_forcing(config.get_force_implementations());
    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    return prog;
}

// Runs the topology with ACTIVATIONS_SCALE_FACTOR, which folds the scales folded_ids, and without it, which keeps them all. The FCs
// fcs are forced to fc_impl; unforced FCs on XMX must run on oneDNN at every shape, as the folds expect.
void compare_with_unfolded_scales(const std::function<topology()>& build,
                                  impl_types fc_impl,
                                  const std::vector<primitive_id>& fcs,
                                  const std::vector<ov::Shape>& input_shapes,
                                  const std::vector<primitive_id>& folded_ids) {
    auto& engine = get_test_engine();
    // A topology per network: building a program renames the primitives of the output nodes that it removes
    cldnn::network folded(engine, build(), get_activations_scaling_config(4.f, fc_impl, fcs));
    cldnn::network unfolded(engine, build(), get_activations_scaling_config(-1.f, fc_impl, fcs));
    for (const auto& id : folded_ids) {
        EXPECT_FALSE(has_node(*folded.get_program(), id)) << id;
    }

    tests::random_generator rg(GET_SUITE_NAME);
    for (const auto& shape : input_shapes) {
        SCOPED_TRACE(shape.to_string());
        auto input = engine.allocate_memory({shape, data_types::f16, format::bfyx});
        set_values(input, rg.generate_random_1d<ov::float16>(ov::shape_size(shape), -2, 2));
        folded.set_input_data("input", input);
        unfolded.set_input_data("input", input);
        auto outputs = folded.execute();
        auto outputs_ref = unfolded.execute();
        if (fc_impl == impl_types::any && onednn_fc_available()) {
            for (auto* node : folded.get_program()->get_processing_order()) {
                if (node->is_type<fully_connected>()) {
                    ASSERT_TRUE(folded.get_primitive(node->id())->get_impl()->is_onednn()) << node->id();
                }
            }
        }
        ASSERT_EQ(outputs.size(), outputs_ref.size());
        for (const auto& [id, output_ref] : outputs_ref) {
            mem_lock<float, mem_lock_type::read> output_ptr(outputs.at(id).get_memory(), get_test_stream());
            mem_lock<float, mem_lock_type::read> output_ref_ptr(output_ref.get_memory(), get_test_stream());
            ASSERT_EQ(output_ptr.size(), output_ref_ptr.size()) << id;
            for (size_t i = 0; i < output_ref_ptr.size(); ++i) {
                ASSERT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-2f * std::max(1.f, std::abs(output_ref_ptr[i]))) << id << ", i = " << i;
            }
        }
    }
}

void compare_with_unfolded_scales(const scaled_fc_graph& graph,
                                  impl_types fc_impl,
                                  const std::vector<ov::Shape>& input_shapes,
                                  const std::vector<primitive_id>& folded_ids) {
    const std::function<topology()> build = [&graph] {
        return graph.build();
    };
    compare_with_unfolded_scales(build, fc_impl, {"fc"}, input_shapes, folded_ids);
}
}  // namespace

// RMS(x, gamma) * (1 / 4) -> RMS(x, gamma / 4) when every element of gamma / 4 is exact, whatever FC follows
TEST(prepare_primitive_fusing, fold_activations_scale_into_rms_gamma) {
    // A oneDNN FC with a bias keeps the scales around it
    const auto fc_impl = onednn_fc_available() ? impl_types::onednn : impl_types::any;
    scaled_fc_graph graph;
    graph.input_shape = ov::PartialShape{1, 7, scaled_fc_graph::k};
    graph.with_rms = true;
    graph.with_bias = true;
    graph.scale_up = 4.f;

    auto prog = run_prepare_primitive_fusing(graph.build(), get_activations_scaling_config(4.f, fc_impl));
    ASSERT_FALSE(has_node(*prog, "scale_down"));
    ASSERT_FALSE(prog->get_node("rms").has_fused_primitives());
    ASSERT_EQ(read_f16_data(*prog, "gamma"), scaled(graph.gamma, 0.25f));
    ASSERT_TRUE(has_node(*prog, "scale_up"));
    ASSERT_EQ(read_f16_data(*prog, "weights"), graph.weights);
    compare_with_unfolded_scales(graph, fc_impl, {{1, 7, scaled_fc_graph::k}}, {"scale_down"});

    {
        // A requested output, e.g. a Loop body output, keeps its value
        SCOPED_TRACE("gamma that is a requested output");
        auto config = get_activations_scaling_config(4.f, fc_impl);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"gamma", "out"}));
        prog = run_prepare_primitive_fusing(graph.build(), config);
        EXPECT_TRUE(has_node(*prog, "scale_down"));
        EXPECT_EQ(read_f16_data(*prog, "gamma"), graph.gamma);
    }

    // A quarter of 0x0401, the smallest normal f16 plus one ulp, falls between two subnormals
    graph.gamma[0] = ov::float16::from_bits(0x0401);
    prog = run_prepare_primitive_fusing(graph.build(), get_activations_scaling_config(4.f, fc_impl));
    ASSERT_TRUE(has_node(*prog, "scale_down"));
    ASSERT_EQ(read_f16_data(*prog, "gamma"), graph.gamma);
}

TEST(prepare_primitive_fusing, dont_fold_activations_scales_without_scale_factor_or_onednn_fc) {
    const bool onednn = onednn_fc_available();
    auto check_scales_kept = [&](const scaled_fc_graph& graph, const ExecutionConfig& config) {
        auto prog = run_prepare_primitive_fusing(graph.build(), config);
        EXPECT_TRUE(has_node(*prog, "scale_down"));
        EXPECT_TRUE(has_node(*prog, "scale_up"));
        if (graph.with_rms) {
            EXPECT_EQ(read_f16_data(*prog, "gamma"), graph.gamma);
        }
        EXPECT_EQ(read_f16_data(*prog, "weights"), graph.weights);
    };

    scaled_fc_graph graph;
    graph.with_rms = true;
    graph.scale_up = 4.f;
    {
        SCOPED_TRACE("no activations scale factor");
        check_scales_kept(graph, get_activations_scaling_config(-1.f, onednn ? impl_types::onednn : impl_types::any));
    }
    {
        SCOPED_TRACE("scales that are not powers of two");
        graph.scale_down = 0.3f;
        graph.scale_up = 1.f / 0.3f;
        check_scales_kept(graph, get_activations_scaling_config(4.f, onednn ? impl_types::onednn : impl_types::any));
    }
    {
        // The OCL FC kernels may accumulate f16 inputs in half
        SCOPED_TRACE("OCL FC");
        scaled_fc_graph ocl_graph;
        ocl_graph.scale_up = 4.f;
        check_scales_kept(ocl_graph, get_activations_scaling_config(4.f, onednn ? impl_types::ocl : impl_types::any));
    }
}

// Under weightless caching or OFFLOAD_RATIO, and for constants imported from a weight sharing context, gamma and the FC weights are not
// replaced with scaled copies. The scales around an FC are still cancelled: that replaces no constant.
TEST(prepare_primitive_fusing, dont_fold_activations_scales_into_weightless_or_shared_constants) {
    const bool onednn = onednn_fc_available();
    const auto fc_impl = onednn ? impl_types::onednn : impl_types::any;
    auto check_constants_kept = [&](scaled_fc_graph graph, const ExecutionConfig& config) {
        {
            SCOPED_TRACE("RMS gamma");
            // The FC bias keeps the other folds out
            graph.with_rms = true;
            graph.with_bias = true;
            graph.scale_up = 4.f;
            auto prog = run_prepare_primitive_fusing(graph.build(), config);
            EXPECT_TRUE(has_node(*prog, "scale_down"));
            EXPECT_EQ(read_f16_data(*prog, "gamma"), graph.gamma);
        }
        if (!onednn) {
            return;
        }
        {
            SCOPED_TRACE("oneDNN FC weights");
            graph.with_rms = false;
            graph.with_bias = false;
            graph.scale_up.reset();
            auto prog = run_prepare_primitive_fusing(graph.build(), config);
            EXPECT_TRUE(has_node(*prog, "scale_down"));
            EXPECT_EQ(read_f16_data(*prog, "weights"), graph.weights);
        }
        {
            SCOPED_TRACE("scales around a oneDNN FC");
            graph.with_rms = true;
            graph.scale_up = 4.f;
            auto prog = run_prepare_primitive_fusing(graph.build(), config);
            EXPECT_FALSE(has_node(*prog, "scale_down"));
            EXPECT_FALSE(has_node(*prog, "scale_up"));
            EXPECT_EQ(read_f16_data(*prog, "gamma"), graph.gamma);
            EXPECT_EQ(read_f16_data(*prog, "weights"), graph.weights);
        }
    };

    {
        SCOPED_TRACE("weightless caching");
        auto config = get_activations_scaling_config(4.f, fc_impl);
        config.set_property(ov::enable_weightless(true));
        check_constants_kept(scaled_fc_graph(), config);
    }
    {
        SCOPED_TRACE("OFFLOAD_RATIO");
        auto config = get_activations_scaling_config(4.f, fc_impl);
        config.set_property(ov::intel_gpu::offload_ratio(50));
        check_constants_kept(scaled_fc_graph(), config);
    }
    {
        SCOPED_TRACE("weight sharing context");
        scaled_fc_graph graph;
        graph.shared_constants = true;
        check_constants_kept(graph, get_activations_scaling_config(4.f, fc_impl));
    }
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(prepare_primitive_fusing, fuse_prelu_to_onednn_conv_only_with_per_channel_slope) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP();
    }

    auto prelu_is_fused = [&](const ov::PartialShape& slope_shape) {
        auto weights = engine.allocate_memory({ov::PartialShape{16, 16, 3, 3}, data_types::f16, format::bfyx});
        auto slope = engine.allocate_memory({slope_shape, data_types::f16, format::bfyx});

        topology topology;
        topology.add(input_layout("input", layout{ov::PartialShape{1, 16, 8, 8}, data_types::f16, format::bfyx}));
        topology.add(data("weights", weights));
        topology.add(data("slope", slope));
        topology.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
        topology.add(activation("prelu", input_info("conv"), "slope", activation_func::relu_negative_slope));
        topology.add(reorder("reorder", input_info("prelu"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto prog = program::build_program(engine, topology, config, false, true);
        prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

        return !has_node(*prog, "prelu");
    };

    ASSERT_TRUE(prelu_is_fused(ov::PartialShape{16}));
    ASSERT_TRUE(prelu_is_fused(ov::PartialShape{1, 16, 1, 1}));
    ASSERT_TRUE(prelu_is_fused(ov::PartialShape{16, 1, 1}));
    ASSERT_FALSE(prelu_is_fused(ov::PartialShape{1, 16}));
    ASSERT_FALSE(prelu_is_fused(ov::PartialShape{1, 16, 1}));
    ASSERT_FALSE(prelu_is_fused(ov::PartialShape{1, 16, 8, 8}));
}

TEST(prepare_primitive_fusing, fuse_prelu_to_onednn_dynamic_deconv_only_with_per_channel_slope) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP();
    }

    auto prelu_is_fused = [&](const ov::PartialShape& slope_shape) {
        auto weights = engine.allocate_memory({ov::PartialShape{32, 16, 2, 2}, data_types::f16, format::bfyx});
        auto slope = engine.allocate_memory({slope_shape, data_types::f16, format::bfyx});

        topology topology;
        topology.add(input_layout("input", layout{ov::PartialShape{-1, 16, 8, 8}, data_types::f16, format::bfyx}));
        topology.add(data("weights", weights));
        topology.add(data("slope", slope));
        topology.add(deconvolution("deconv", input_info("input"), "weights", "", 1, {2, 2}, {0, 0}, {1, 1}, {0, 0}, {0, 0}, {0, 0}, false));
        topology.add(activation("prelu", input_info("deconv"), "slope", activation_func::relu_negative_slope));
        topology.add(reorder("reorder", input_info("prelu"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto prog = program::build_program(engine, topology, config, false, true);
        prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

        return !has_node(*prog, "prelu");
    };

    // The dynamic input leaves the whole deconvolution output dynamic, so the channel count comes from the weights
    ASSERT_TRUE(prelu_is_fused(ov::PartialShape{32}));
    ASSERT_TRUE(prelu_is_fused(ov::PartialShape{1, 32, 1, 1}));
    ASSERT_FALSE(prelu_is_fused(ov::PartialShape{1, 1, 16, 16}));
}

TEST(prepare_primitive_fusing, fuse_prelu_to_onednn_conv_after_dynamic_deconv_bias) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP();
    }

    auto deconv_weights = engine.allocate_memory({ov::PartialShape{16, 16, 2, 2}, data_types::f32, format::bfyx});
    auto bias = engine.allocate_memory({ov::PartialShape{1, 16, 1, 1}, data_types::f32, format::bfyx});
    auto spatial_slope = engine.allocate_memory({ov::PartialShape{1, 16, 16, 16}, data_types::f32, format::bfyx});
    auto conv_weights = engine.allocate_memory({ov::PartialShape{16, 16, 3, 3}, data_types::f32, format::bfyx});
    auto channel_slope = engine.allocate_memory({ov::PartialShape{1, 16, 1, 1}, data_types::f32, format::bfyx});

    topology topology;
    topology.add(input_layout("input", layout{ov::PartialShape{-1, 16, 8, 8}, data_types::f32, format::bfyx}));
    topology.add(data("deconv_weights", deconv_weights));
    topology.add(data("bias", bias));
    topology.add(data("spatial_slope", spatial_slope));
    topology.add(data("conv_weights", conv_weights));
    topology.add(data("channel_slope", channel_slope));
    topology.add(deconvolution("deconv", input_info("input"), "deconv_weights", "", 1, {2, 2}, {0, 0}, {1, 1}, {0, 0}, {0, 0}, {0, 0}, false));
    topology.add(eltwise("bias_add", {input_info("deconv"), input_info("bias")}, eltwise_mode::sum));
    topology.add(activation("spatial_prelu", input_info("bias_add"), "spatial_slope", activation_func::relu_negative_slope));
    topology.add(convolution("conv", input_info("spatial_prelu"), "conv_weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topology.add(activation("channel_prelu", input_info("conv"), "channel_slope", activation_func::relu_negative_slope));
    topology.add(reorder("reorder", input_info("channel_prelu"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);
    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

    // Folding the bias into the dynamic deconvolution leaves the conv layout invalid when its PReLU is checked
    OV_ASSERT_NO_THROW(program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog));
    ASSERT_TRUE(prog->get_node("deconv").as<deconvolution>().bias_term());
    ASSERT_FALSE(has_node(*prog, "channel_prelu"));
}

// RMS -> * (1 / 4) -> oneDNN FC -> * 4 of a dynamic LLM: the FC takes the RMS output, both scales go
TEST(prepare_primitive_fusing, fold_activations_scales_around_onednn_fc) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "The FC scales are folded only around oneDNN FCs";
    }
    scaled_fc_graph graph;
    graph.with_rms = true;
    graph.scale_up = 4.f;

    auto prog = run_prepare_primitive_fusing(graph.build(), get_activations_scaling_config(4.f, impl_types::onednn));
    ASSERT_FALSE(has_node(*prog, "scale_down"));
    ASSERT_FALSE(has_node(*prog, "scale_up"));
    auto& fc = prog->get_node("fc");
    ASSERT_EQ(fc.get_dependency(0).id(), "rms");
    ASSERT_FALSE(fc.has_fused_primitives());
    ASSERT_FALSE(prog->get_node("rms").has_fused_primitives());
    ASSERT_EQ(read_f16_data(*prog, "gamma"), graph.gamma);
    ASSERT_EQ(read_f16_data(*prog, "weights"), graph.weights);

    // Prefill and decode shapes
    compare_with_unfolded_scales(graph, impl_types::onednn, {{1, 7, scaled_fc_graph::k}, {1, 1, scaled_fc_graph::k}}, {"scale_down", "scale_up"});
}

// x * (1 / 4) [-> Reshape] -> oneDNN FC(W) -> FC(x, W / 4)
TEST(prepare_primitive_fusing, fold_activations_scale_into_onednn_fc_weights) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "The FC scales are folded only into oneDNN FCs";
    }
    auto check_folded_into_weights = [&](scaled_fc_graph graph) {
        // A quarter of 0x0401 is rounded to a subnormal, as x * (1 / 4) would be
        graph.weights[0] = ov::float16::from_bits(0x0401);
        auto prog = run_prepare_primitive_fusing(graph.build(), get_activations_scaling_config(4.f, impl_types::onednn));
        ASSERT_FALSE(has_node(*prog, "scale_down"));
        ASSERT_EQ(read_f16_data(*prog, "weights"), scaled(graph.weights, 0.25f));
        if (graph.with_rms) {
            ASSERT_EQ(read_f16_data(*prog, "gamma"), graph.gamma);
        }
        compare_with_unfolded_scales(graph, impl_types::onednn, {{1, 7, scaled_fc_graph::k}, {1, 1, scaled_fc_graph::k}}, {"scale_down"});
    };

    scaled_fc_graph graph;
    {
        SCOPED_TRACE("input");
        check_folded_into_weights(graph);
    }
    {
        SCOPED_TRACE("reshape");
        graph.with_reshape = true;
        check_folded_into_weights(graph);
    }
    {
        SCOPED_TRACE("RMS whose gamma cannot take the scale");
        graph.with_reshape = false;
        graph.with_rms = true;
        graph.gamma[0] = ov::float16::from_bits(0x0401);
        check_folded_into_weights(graph);
    }

    // A requested output, e.g. a Loop body output, keeps its value: the weights, and the reshape, which would read x instead of x / 4
    auto check_output_kept = [&](const scaled_fc_graph& graph, const std::string& output) {
        auto config = get_activations_scaling_config(4.f, impl_types::onednn);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{output, "out"}));
        auto prog = run_prepare_primitive_fusing(graph.build(), config);
        EXPECT_TRUE(has_node(*prog, "scale_down"));
        EXPECT_EQ(read_f16_data(*prog, "weights"), graph.weights);
    };
    {
        SCOPED_TRACE("weights that are a requested output");
        check_output_kept(scaled_fc_graph(), "weights");
    }
    {
        SCOPED_TRACE("reshape that is a requested output");
        scaled_fc_graph reshape_graph;
        reshape_graph.with_reshape = true;
        check_output_kept(reshape_graph, "reshape");
    }
}

TEST(prepare_primitive_fusing, dont_fold_activations_scales_into_shared_or_compressed_fc_weights) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "The FC scales are folded only around oneDNN FCs";
    }
    {
        SCOPED_TRACE("scale-up that is not the inverse of the scale-down");
        scaled_fc_graph graph;
        graph.scale_up = 2.f;
        auto prog = run_prepare_primitive_fusing(graph.build(), get_activations_scaling_config(4.f, impl_types::onednn));
        // The scale-down still goes into the weights
        EXPECT_FALSE(has_node(*prog, "scale_down"));
        EXPECT_EQ(read_f16_data(*prog, "weights"), scaled(graph.weights, 0.25f));
        EXPECT_TRUE(has_node(*prog, "scale_up"));
    }
    {
        SCOPED_TRACE("compressed weights");
        scaled_fc_graph graph;
        graph.compressed_weights = true;
        graph.scale_up = 4.f;
        auto prog = run_prepare_primitive_fusing(graph.build(), get_activations_scaling_config(4.f, impl_types::onednn));
        EXPECT_TRUE(has_node(*prog, "scale_down"));
        EXPECT_TRUE(has_node(*prog, "scale_up"));
    }
    {
        SCOPED_TRACE("weights shared by two FCs");
        const auto k = scaled_fc_graph::k;
        const auto weights_values = scaled_fc_graph().weights;
        topology topology(input_layout("input", layout{ov::PartialShape{-1, -1, k}, data_types::f16, format::bfyx}),
                          data("weights", make_f16_data(ov::PartialShape{scaled_fc_graph::n, k}, weights_values)),
                          data("scale_down", make_f16_data(ov::PartialShape{1}, {ov::float16(0.25f)})),
                          data("scale_down2", make_f16_data(ov::PartialShape{1}, {ov::float16(0.25f)})),
                          eltwise("mul_down", {input_info("input"), input_info("scale_down")}, eltwise_mode::prod),
                          eltwise("mul_down2", {input_info("input"), input_info("scale_down2")}, eltwise_mode::prod),
                          fully_connected("fc", input_info("mul_down"), "weights", "", data_types::f16, 3, 2),
                          fully_connected("fc2", input_info("mul_down2"), "weights", "", data_types::f16, 3, 2),
                          reorder("out", input_info("fc"), format::bfyx, data_types::f32),
                          reorder("out2", input_info("fc2"), format::bfyx, data_types::f32));
        auto prog = run_prepare_primitive_fusing(topology, get_activations_scaling_config(4.f, impl_types::onednn, {"fc", "fc2"}));
        EXPECT_TRUE(has_node(*prog, "scale_down"));
        EXPECT_TRUE(has_node(*prog, "scale_down2"));
        EXPECT_EQ(read_f16_data(*prog, "weights"), weights_values);
    }
    {
        // f32 inputs and weights can overflow the f32 accumulator of oneDNN without the scale-down
        SCOPED_TRACE("f32 FC");
        const auto k = scaled_fc_graph::k;
        const auto n = scaled_fc_graph::n;
        auto make_f32_data = [&](const ov::PartialShape& shape, const std::vector<float>& values) {
            auto mem = engine.allocate_memory({shape, data_types::f32, format::bfyx});
            set_values(mem, values);
            return mem;
        };
        tests::random_generator rg(GET_SUITE_NAME);
        const auto weights_values = rg.generate_random_1d<float>(n * k, -1, 1);
        topology topology(input_layout("input", layout{ov::PartialShape{-1, -1, k}, data_types::f32, format::bfyx}),
                          data("weights", make_f32_data(ov::PartialShape{n, k}, weights_values)),
                          data("scale_down", make_f32_data(ov::PartialShape{1}, {0.25f})),
                          data("scale_up", make_f32_data(ov::PartialShape{1}, {4.f})),
                          eltwise("mul_down", {input_info("input"), input_info("scale_down")}, eltwise_mode::prod),
                          fully_connected("fc", input_info("mul_down"), "weights", "", data_types::f32, 3, 2),
                          eltwise("mul_up", {input_info("fc"), input_info("scale_up")}, eltwise_mode::prod),
                          reorder("out", input_info("mul_up"), format::bfyx, data_types::f32));
        auto prog = run_prepare_primitive_fusing(topology, get_activations_scaling_config(4.f, impl_types::onednn));
        EXPECT_TRUE(has_node(*prog, "scale_up"));
        // The scale-down still goes into the weights, exactly
        EXPECT_FALSE(has_node(*prog, "scale_down"));
        std::vector<float> scaled_weights;
        for (const auto value : weights_values) {
            scaled_weights.push_back(value * 0.25f);
        }
        mem_lock<float, mem_lock_type::read> weights(prog->get_node("weights").as<data>().get_attached_memory_ptr(), get_test_stream());
        EXPECT_EQ(std::vector<float>(weights.begin(), weights.end()), scaled_weights);
    }
}

// x * (1 / 4) -> three oneDNN FCs, each followed by * 4, as in front of Q, K and V: all the scales go, unless an FC has a bias
TEST(prepare_primitive_fusing, fold_activations_scales_around_several_onednn_fcs) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "The FC scales are folded only around oneDNN FCs";
    }
    const auto k = scaled_fc_graph::k;
    const auto n = scaled_fc_graph::n;
    const std::vector<primitive_id> fcs{"fc0", "fc1", "fc2"};
    std::vector<std::vector<ov::float16>> weights;
    tests::random_generator rg(GET_SUITE_NAME);
    for (size_t i = 0; i < fcs.size(); ++i) {
        weights.push_back(rg.generate_random_1d<ov::float16>(n * k, -1, 1));
    }
    // input (not an RMS, so that gamma cannot take the scale-down) -> * scale_down -> fc<i>(weights<i>) -> * scale_up<i> -> out<i>
    bool with_bias = false;
    const std::function<topology()> build = [&] {
        topology topology(input_layout("input", layout{ov::PartialShape{-1, -1, k}, data_types::f16, format::bfyx}),
                          data("scale_down", make_f16_data(ov::PartialShape{1}, {ov::float16(0.25f)})),
                          eltwise("mul_down", {input_info("input"), input_info("scale_down")}, eltwise_mode::prod));
        for (size_t i = 0; i < fcs.size(); ++i) {
            const auto idx = std::to_string(i);
            const primitive_id bias_id = with_bias && i == 1 ? "bias" : "";
            if (!bias_id.empty()) {
                topology.add(data(bias_id, make_f16_data(ov::PartialShape{1, 1, n}, std::vector<ov::float16>(n, ov::float16(0.5f)))));
            }
            topology.add(data("weights" + idx, make_f16_data(ov::PartialShape{n, k}, weights[i])),
                         fully_connected(fcs[i], input_info("mul_down"), "weights" + idx, bias_id, data_types::f16, 3, 2),
                         data("scale_up" + idx, make_f16_data(ov::PartialShape{1}, {ov::float16(4.f)})),
                         eltwise("mul_up" + idx, {input_info(fcs[i]), input_info("scale_up" + idx)}, eltwise_mode::prod),
                         reorder("out" + idx, input_info("mul_up" + idx), format::bfyx, data_types::f32));
        }
        return topology;
    };
    const auto config = get_activations_scaling_config(4.f, impl_types::onednn, fcs);

    auto prog = run_prepare_primitive_fusing(build(), config);
    EXPECT_FALSE(has_node(*prog, "scale_down"));
    for (size_t i = 0; i < fcs.size(); ++i) {
        EXPECT_FALSE(has_node(*prog, "scale_up" + std::to_string(i))) << i;
        EXPECT_EQ(prog->get_node(fcs[i]).get_dependency(0).id(), "input") << i;
        EXPECT_EQ(read_f16_data(*prog, "weights" + std::to_string(i)), weights[i]) << i;
    }
    compare_with_unfolded_scales(build, impl_types::onednn, fcs, {{1, 7, k}, {1, 1, k}}, {"scale_down", "scale_up0", "scale_up1", "scale_up2"});

    // fc1(x * (1 / 4) + bias) * 4 != fc1(x) + bias
    with_bias = true;
    prog = run_prepare_primitive_fusing(build(), config);
    EXPECT_TRUE(has_node(*prog, "scale_down"));
    for (size_t i = 0; i < fcs.size(); ++i) {
        EXPECT_TRUE(has_node(*prog, "scale_up" + std::to_string(i))) << i;
    }
}

// The FCs of a dynamic f16 network are not forced: they choose oneDNN on XMX, and the scales fold, at prefill and decode shapes
TEST(prepare_primitive_fusing, fold_activations_scales_around_unforced_fc) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "The FC scales are folded only around oneDNN FCs";
    }
    const std::vector<ov::Shape> input_shapes{{1, 7, scaled_fc_graph::k}, {1, 1, scaled_fc_graph::k}};
    scaled_fc_graph graph;
    graph.with_rms = true;
    graph.scale_up = 4.f;
    {
        SCOPED_TRACE("scales around the FC");
        compare_with_unfolded_scales(graph, impl_types::any, input_shapes, {"scale_down", "scale_up"});
    }
    {
        SCOPED_TRACE("scale-down into the FC weights");
        graph.with_rms = false;
        graph.scale_up.reset();
        compare_with_unfolded_scales(graph, impl_types::any, input_shapes, {"scale_down"});
    }
}
#endif  // ENABLE_ONEDNN_FOR_GPU
