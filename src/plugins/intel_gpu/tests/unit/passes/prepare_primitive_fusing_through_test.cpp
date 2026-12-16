// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include "intel_gpu/runtime/engine.hpp"

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/paged_causal_conv1d.hpp"
#include "activation_inst.h"
#include "data_inst.h"
#include "paged_causal_conv1d_inst.h"
#include "quantize_inst.h"
#include "reshape_inst.h"
#include "fully_connected_inst.h"
#include "pass_manager.h"
#include "to_string_utils.h"

#include "program_wrapper.h"

#include <memory>

using namespace cldnn;
using namespace ::tests;

// Positive test: per-channel quantize should fuse through reshape chain when shapes match (round-trip).
// Topology: Input[4,3,1,1] -> FC[4,3,1,1] -> Reshape1[1,3,2,2] -> Reshape2[4,3,1,1] -> Quantize(per-ch) -> Reorder
// After pass: Quantize should be moved next to FC (quantize's dep 0 == "fc").
TEST(prepare_primitive_fusing_through, fuse_quantize_per_channel_through_reshape_chain) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ov::PartialShape{4, 3, 1, 1}, data_types::f32, format::bfyx};
    auto weights_mem = engine.allocate_memory({ov::PartialShape{3, 3}, data_types::f32, format::bfyx});
    auto in_lo_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto in_hi_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto out_lo_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto out_hi_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});

    set_values<float>(in_lo_mem, {0.f, 0.f, 0.f});
    set_values<float>(in_hi_mem, {1.f, 2.f, 3.f});
    set_values<float>(out_lo_mem, {0.f, 0.f, 0.f});
    set_values<float>(out_hi_mem, {255.f, 255.f, 255.f});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights_mem));
    topology.add(fully_connected("fc", input_info("input"), "weights"));
    topology.add(reshape("reshape1", input_info("fc"), tensor(1, 3, 2, 2)));
    topology.add(reshape("reshape2", input_info("reshape1"), tensor(4, 3, 1, 1)));
    topology.add(data("in_lo", in_lo_mem));
    topology.add(data("in_hi", in_hi_mem));
    topology.add(data("out_lo", out_lo_mem));
    topology.add(data("out_hi", out_hi_mem));
    topology.add(quantize("quantize", input_info("reshape2"),
                          input_info("in_lo"), input_info("in_hi"),
                          input_info("out_lo"), input_info("out_hi"), 256, data_types::u8));
    topology.add(reorder("output", input_info("quantize"), format::bfyx, data_types::f32));

    ExecutionConfig config;
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_quantization>(*prog);
    program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);

    ASSERT_NE(prog, nullptr);
    auto& quant_node = prog->get_node("quantize");
    // After the pass, quantize should have been moved next to FC
    ASSERT_EQ(quant_node.get_dependency(0).id(), "fc");
}

// Negative test: per-channel quantize should NOT fuse through reshape when shapes don't match.
// Topology: Input[4,3,1,1] -> FC[4,3,1,1] -> Reshape1[1,3,2,2] -> Quantize(per-ch) -> Reorder
// FC output is {4,3,1,1} but quantize input is {1,3,2,2} — mismatch blocks fusing.
TEST(prepare_primitive_fusing_through, dont_fuse_quantize_per_channel_shape_mismatch) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ov::PartialShape{4, 3, 1, 1}, data_types::f32, format::bfyx};
    auto weights_mem = engine.allocate_memory({ov::PartialShape{3, 3}, data_types::f32, format::bfyx});
    auto in_lo_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto in_hi_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto out_lo_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto out_hi_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});

    set_values<float>(in_lo_mem, {0.f, 0.f, 0.f});
    set_values<float>(in_hi_mem, {1.f, 2.f, 3.f});
    set_values<float>(out_lo_mem, {0.f, 0.f, 0.f});
    set_values<float>(out_hi_mem, {255.f, 255.f, 255.f});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights_mem));
    topology.add(fully_connected("fc", input_info("input"), "weights"));
    topology.add(reshape("reshape1", input_info("fc"), tensor(1, 3, 2, 2)));
    topology.add(data("in_lo", in_lo_mem));
    topology.add(data("in_hi", in_hi_mem));
    topology.add(data("out_lo", out_lo_mem));
    topology.add(data("out_hi", out_hi_mem));
    topology.add(quantize("quantize", input_info("reshape1"),
                          input_info("in_lo"), input_info("in_hi"),
                          input_info("out_lo"), input_info("out_hi"), 256, data_types::u8));
    topology.add(reorder("output", input_info("quantize"), format::bfyx, data_types::f32));

    ExecutionConfig config;
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_quantization>(*prog);
    program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);

    ASSERT_NE(prog, nullptr);
    auto& quant_node = prog->get_node("quantize");
    // Quantize should NOT have moved — its input should still be reshape1
    ASSERT_EQ(quant_node.get_dependency(0).id(), "reshape1");
}

// Negative test: per-channel quantize should NOT fuse through when shapes are dynamic.
// Topology: Input[-1,3,1,1] -> FC[-1,3,1,1] -> Reshape[-1,3,1,1] -> Quantize(per-ch) -> Reorder
// FC output and quantize input have the same dynamic shape,
// but fusing is conservatively blocked since shape equality cannot be guaranteed at graph compilation time.
TEST(prepare_primitive_fusing_through, dont_fuse_quantize_per_channel_dynamic_shapes) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ov::PartialShape{-1, 3, 1, 1}, data_types::f32, format::bfyx};
    auto weights_mem = engine.allocate_memory({ov::PartialShape{1, 1}, data_types::f32, format::bfyx});
    auto in_lo_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto in_hi_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto out_lo_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});
    auto out_hi_mem = engine.allocate_memory({ov::PartialShape{1, 3, 1, 1}, data_types::f32, format::bfyx});

    set_values<float>(in_lo_mem, {0.f, 0.f, 0.f});
    set_values<float>(in_hi_mem, {1.f, 2.f, 3.f});
    set_values<float>(out_lo_mem, {0.f, 0.f, 0.f});
    set_values<float>(out_hi_mem, {255.f, 255.f, 255.f});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights_mem));
    topology.add(fully_connected("fc", input_info("input"), "weights"));
    topology.add(reshape("reshape1", input_info("fc"), true, std::vector<int64_t>{0, 0, 0, 0}, ov::PartialShape{-1, 3, 1, 1}));
    topology.add(data("in_lo", in_lo_mem));
    topology.add(data("in_hi", in_hi_mem));
    topology.add(data("out_lo", out_lo_mem));
    topology.add(data("out_hi", out_hi_mem));
    topology.add(quantize("quantize",
                          input_info("reshape1"),
                          input_info("in_lo"),
                          input_info("in_hi"),
                          input_info("out_lo"),
                          input_info("out_hi"),
                          256,
                          data_types::u8));
    topology.add(reorder("output", input_info("quantize"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    program_wrapper::apply_opt_pass<prepare_quantization>(*prog);
    program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);

    ASSERT_NE(prog, nullptr);
    auto& quant_node = prog->get_node("quantize");
    // With dynamic shapes, quantize should NOT have moved — stays after reshape
    ASSERT_EQ(quant_node.get_dependency(0).id(), "reshape1");
}

namespace {

topology build_pcc_unsqueeze_activation_topology(engine& eng,
                                                 activation_func act_func,
                                                 bool multi_user_reshape = false,
                                                 bool parameterized_prelu = false) {
    constexpr int32_t hidden_size = 32;
    constexpr int32_t kernel_size = 4;
    const data_types dt = data_types::f16;

    topology topo;
    topo.add(input_layout("input_embeds", layout{ov::PartialShape{-1, hidden_size}, dt, format::bfyx}));
    topo.add(input_layout("conv_state_table", layout{ov::PartialShape{-1, hidden_size, kernel_size}, dt, format::bfyx}));
    topo.add(input_layout("conv_weight", layout{ov::PartialShape{hidden_size, 1, kernel_size}, dt, format::bfyx}));
    topo.add(input_layout("conv_bias", layout{ov::PartialShape{hidden_size}, dt, format::bfyx}));
    topo.add(input_layout("subsequence_begins", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("block_indices", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("block_indices_begins", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("past_lens", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("cache_interval", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));

    topo.add(paged_causal_conv1d("pcc",
                                 {input_info("input_embeds"),
                                  input_info("conv_state_table"),
                                  input_info("conv_weight"),
                                  input_info("conv_bias"),
                                  input_info("subsequence_begins"),
                                  input_info("block_indices"),
                                  input_info("block_indices_begins"),
                                  input_info("past_lens"),
                                  input_info("cache_interval")}));
    topo.add(reshape("unsqueeze",
                     input_info("pcc"),
                     false,
                     std::vector<int64_t>{-1, hidden_size, 1},
                     ov::PartialShape{-1, hidden_size, 1}));
    if (parameterized_prelu) {
        auto slope_mem = eng.allocate_memory({ov::PartialShape{1, hidden_size, 1}, dt, format::bfyx});
        topo.add(data("prelu_slope", slope_mem));
        topo.add(activation("act", input_info("unsqueeze"), "prelu_slope", activation_func::relu_negative_slope));
    } else {
        topo.add(activation("act", input_info("unsqueeze"), act_func, activation_additional_params{1.0f, 0.0f}));
    }
    topo.add(reorder("output", input_info("act"), format::bfyx, dt));
    if (multi_user_reshape) {
        topo.add(reorder("raw_unsqueeze", input_info("unsqueeze"), format::bfyx, dt));
    }
    return topo;
}

}  // namespace

TEST(prepare_primitive_fusing_through, raise_unary_activation_through_rank_changing_reshape_after_paged_causal_conv1d) {
    auto& engine = get_test_engine();
    auto topo = build_pcc_unsqueeze_activation_topology(engine, activation_func::swish);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topo, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);

    ASSERT_NE(prog, nullptr);
    auto& act_node = prog->get_node("act");
    auto& reshape_node = prog->get_node("unsqueeze");
    ASSERT_EQ(act_node.get_dependency(0).id(), "pcc");
    ASSERT_EQ(reshape_node.get_dependency(0).id(), "act");
    ASSERT_EQ(act_node.get_output_layout().get_partial_shape(), (ov::PartialShape{-1, 32}));
    ASSERT_EQ(reshape_node.get_output_layout().get_partial_shape(), (ov::PartialShape{-1, 32, 1}));
}

TEST(prepare_primitive_fusing_through, dont_raise_activation_through_multi_user_rank_changing_reshape) {
    auto& engine = get_test_engine();
    auto topo = build_pcc_unsqueeze_activation_topology(engine, activation_func::swish, /*multi_user_reshape=*/true);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topo, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_EQ(prog->get_node("act").get_dependency(0).id(), "unsqueeze");
}

TEST(prepare_primitive_fusing_through, dont_raise_activation_through_padded_rank_changing_reshape) {
    auto& engine = get_test_engine();
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // Static padding on reshape output
    {
        auto topo = build_pcc_unsqueeze_activation_topology(engine, activation_func::swish);
        auto prog = program::build_program(engine, topo, config, false, true);
        auto padded_layout = prog->get_node("unsqueeze").get_output_layout();
        padded_layout.data_padding = padding({0, 2, 0}, {0, 2, 0});
        prog->get_node("unsqueeze").set_output_layout(padded_layout, false);

        program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);
        ASSERT_EQ(prog->get_node("act").get_dependency(0).id(), "unsqueeze");
    }

    // Dynamic padding mask on reshape output
    {
        auto topo = build_pcc_unsqueeze_activation_topology(engine, activation_func::swish);
        auto prog = program::build_program(engine, topo, config, false, true);
        auto dyn_padded_layout = prog->get_node("unsqueeze").get_output_layout();
        padding::DynamicDimsMask mask;
        mask[1] = true;
        dyn_padded_layout.data_padding = padding({0, 0, 0}, {0, 0, 0}, mask);
        prog->get_node("unsqueeze").set_output_layout(dyn_padded_layout, false);

        program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);
        ASSERT_EQ(prog->get_node("act").get_dependency(0).id(), "unsqueeze");
    }
}

TEST(prepare_primitive_fusing_through, dont_raise_parameterized_or_swoosh_activation_through_rank_changing_reshape) {
    auto& engine = get_test_engine();
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // Parameterized 2-input PReLU must not be raised
    {
        auto topo = build_pcc_unsqueeze_activation_topology(engine, activation_func::relu_negative_slope, false, /*parameterized_prelu=*/true);
        auto prog = program::build_program(engine, topo, config, false, true);
        program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);
        ASSERT_EQ(prog->get_node("act").get_dependency(0).id(), "unsqueeze");
    }

    // Swoosh is not fused by prepare_primitive_fusing and must not be raised through rank-changing reshape
    {
        auto topo = build_pcc_unsqueeze_activation_topology(engine, activation_func::swoosh);
        auto prog = program::build_program(engine, topo, config, false, true);
        program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);
        ASSERT_EQ(prog->get_node("act").get_dependency(0).id(), "unsqueeze");
    }

    // Sign is not fused into paged_causal_conv1d (ocl_v2 fused Sign does not preserve NaN) and must not be raised
    {
        auto topo = build_pcc_unsqueeze_activation_topology(engine, activation_func::sign);
        auto prog = program::build_program(engine, topo, config, false, true);
        program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);
        ASSERT_EQ(prog->get_node("act").get_dependency(0).id(), "unsqueeze");
    }
}

TEST(prepare_primitive_fusing_through, dont_raise_activation_through_rank_changing_reshape_after_fc) {
    auto& engine = get_test_engine();
    auto in_layout = layout{ov::PartialShape{-1, 32}, data_types::f16, format::bfyx};
    auto weights_mem = engine.allocate_memory({ov::PartialShape{32, 32}, data_types::f16, format::bfyx});

    topology topo;
    topo.add(input_layout("input", in_layout));
    topo.add(data("weights", weights_mem));
    topo.add(fully_connected("fc", input_info("input"), "weights"));
    topo.add(reshape("unsqueeze", input_info("fc"), false, std::vector<int64_t>{-1, 32, 1}, ov::PartialShape{-1, 32, 1}));
    topo.add(activation("act", input_info("unsqueeze"), activation_func::swish, activation_additional_params{1.0f, 0.0f}));
    topo.add(reorder("output", input_info("act"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topo, config, false, true);

    program_wrapper::apply_opt_pass<prepare_primitive_fusing_through>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_EQ(prog->get_node("act").get_dependency(0).id(), "unsqueeze");
}
