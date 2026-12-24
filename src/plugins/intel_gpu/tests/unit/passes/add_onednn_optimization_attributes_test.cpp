// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include "intel_gpu/runtime/engine.hpp"

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "data_inst.h"
#include "eltwise_inst.h"
#include "activation_inst.h"
#include "reorder_inst.h"
#include "reshape_inst.h"
#include "convolution_inst.h"
#include "pass_manager.h"
#include "to_string_utils.h"

#include "program_wrapper.h"
#include "program_helpers.h"

#include "primitive_inst.h"

#include <memory>
#include <fully_connected_inst.h>
#include <gemm_inst.h>

using namespace cldnn;
using namespace ::tests;

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
// after the single re-freeze point every remaining frozen in-place sum has no downgrade reason, is a sum in the compiled impl and is
// the index get_reused_eltwmem_idx returns; and a node without frozen in-place sum is not aliased. Applying the pass is a no-op on a
// consistent program (these tests re-run the freeze on an already built program, whose impls may not be the oneDNN ones).
// Without a oneDNN device the impls are not oneDNN ones and nothing is frozen, so the check would pass vacuously: it is skipped.
// `require_surviving_sum` additionally asserts that at least one frozen sum survived the re-freeze.
void expect_refrozen_sum_consistent(program& prog, bool require_surviving_sum) {
    if (!prog.get_engine().get_device_info().supports_immad) {
        GTEST_SKIP() << "the in-place sum consistency check needs a oneDNN device (supports_immad)";
    }
    size_t surviving_sums = 0;
    program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(prog);
    for (auto* n : prog.get_processing_order()) {
        if (n->is_dynamic() || n->get_fused_primitives_onednn().empty()) {
            continue;
        }
        size_t frozen_sums = 0;
        for (const auto& e : n->get_fused_primitives_onednn()) {
            if (e.op_type != onednn_post_op_type::sum && e.op_type != onednn_post_op_type::optimized_sum) {
                continue;
            }
            frozen_sums++;
            surviving_sums++;
            const auto dep = static_cast<int32_t>(e.mem_dep);
            EXPECT_TRUE(onednn_eltwise_fusing_helpers::frozen_sum_downgrade_reason(*n, dep) ==
                        onednn_eltwise_fusing_helpers::sum_downgrade_reason::none)
                << n->id();
            const auto slots = get_compiled_post_op_slots(n->get_fused_primitives_onednn(), e.mem_dep,
                                                          {onednn_post_op_type::sum, onednn_post_op_type::optimized_sum});
            ASSERT_NE(n->get_selected_impl(), nullptr) << n->id();
            EXPECT_TRUE(slots.slot && n->get_selected_impl()->is_sum_post_op(slots.kinds, *slots.slot)) << n->id();
            EXPECT_EQ(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*n), dep) << n->id();
        }
        if (frozen_sums == 0) {
            for (const auto& fused_op : n->get_fused_primitives()) {
                if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1 && fused_op.has_outer_dep() &&
                    fused_op.typed_desc<eltwise>()->mode == eltwise_mode::sum) {
                    EXPECT_NE(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*n), fused_op.outer_dep_start_idx) << n->id();
                }
            }
        }
    }
    if (require_surviving_sum) {
        EXPECT_GT(surviving_sums, 0u) << "vacuity: no frozen in-place sum survived the re-freeze";
    }
}
}  // namespace
#endif  // ENABLE_ONEDNN_FOR_GPU

TEST(add_onednn_optimization_attributes, init_attribute_for_fused_onednn_primitive) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ov::PartialShape({-1, 3, 112, 112}), data_types::f16, format::bfyx};
    auto input = engine.allocate_memory(layout{ov::PartialShape({1, 3, 112, 112}), data_types::f16, format::bfyx});
    auto weight = engine.allocate_memory(layout{ov::PartialShape({128, 3, 3, 3}), data_types::f16, format::bfyx});
    auto const1 = engine.allocate_memory(layout{ov::PartialShape({1, 128, 1, 1}), data_types::f16, format::bfyx});
    auto const2 = engine.allocate_memory(layout{ov::PartialShape({1, 128, 1, 1}), data_types::f16, format::bfyx});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weight", weight));
    topology.add(data("const1", const1));
    topology.add(data("const2", const2));
    topology.add(convolution("convolution", input_info("input"), "weight", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(eltwise("eltwise", input_info("convolution"), input_info("const1"), eltwise_mode::sum));
    topology.add(activation("prelu", input_info("eltwise"), "const2", activation_func::relu_negative_slope));
    topology.add(reorder("reorder", input_info("prelu"), format::bfyx, data_types::f32));


    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

    ASSERT_NE(prog, nullptr);
    ASSERT_FALSE(has_node(*prog, "eltwise"));
    ASSERT_FALSE(has_node(*prog, "prelu"));
}

TEST(add_onednn_optimization_attributes, sum_post_op_for_residual_connection) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN post-ops need supports_immad";

    auto in_layout = layout{ov::PartialShape({1, 16, 32, 32}), data_types::f16, format::bfyx};
    auto input = engine.allocate_memory(layout{ov::PartialShape({1, 16, 32, 32}), data_types::f16, format::bfyx});
    auto weight = engine.allocate_memory(layout{ov::PartialShape({16, 16, 1, 1}), data_types::f16, format::bfyx});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weight", weight));
    topology.add(convolution("conv1", input_info("input"), "weight", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(convolution("conv2", input_info("conv1"), "weight", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(convolution("conv3", input_info("conv2"), "weight", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(eltwise("eltwise", input_info("conv1"), input_info("conv3"), eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltwise"), format::bfyx, data_types::f32));


    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

    auto &conv3 = prog->get_node("conv3");
    auto &cldnn_post_ops = conv3.get_fused_primitives();
    ASSERT_EQ(cldnn_post_ops.size(), 1);
    auto fusing_type = onednn_eltwise_fusing_helpers::get_add_fusing_type(conv3, cldnn_post_ops[0]);

    // Check whether fusing_type is properly selected as sum for residual connection pattern
    ASSERT_EQ(fusing_type, add_fusing_type::sum);
#ifdef ENABLE_ONEDNN_FOR_GPU
    expect_refrozen_sum_consistent(*prog, true);
#endif

}

// Sum must not write into an external or user-visible buffer: a single-user input_layout used to be accepted as a sum destination. The input buffer is replaced
// by set_data without notifying the writer, so the exact predicate now rejects any input_layout owner (binary add instead).
TEST(add_onednn_optimization_attributes, fc_sum_u8_single_user_input_uses_binary) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN sum/binary post-op needs supports_immad";

    auto in_layout = layout{ ov::PartialShape({32, 16}), data_types::u8, format::bfyx };
    auto weights_mem = engine.allocate_memory({ ov::PartialShape({8, 16}), data_types::u8, format::bfyx });
    auto extra_layout = layout{ ov::PartialShape({32, 8}), data_types::u8, format::bfyx };

    topology topology;
    topology.add(data("weights", weights_mem));
    topology.add(input_layout("input", in_layout));
    topology.add(input_layout("extra_input", extra_layout));

    topology.add(fully_connected("fc", input_info("input"), { "weights" }, "", data_types::u8));
    topology.add(eltwise("sum", { input_info("fc"), input_info("extra_input") }, eltwise_mode::sum));
    topology.add(reorder("out", input_info("sum"), format::bfyx, data_types::u8));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

    // eltwise should be fused into fc as a post-op
    auto& fc_node = prog->get_node("fc");
    auto& fused = fc_node.get_fused_primitives();
    ASSERT_EQ(fused.size(), 1);

    // master's dep_is_network_input_or_state already rejects a sum into an input_layout in every query mode, so there is
    // no earlier 'sum' answer to assert here.

    auto fusing_type = onednn_eltwise_fusing_helpers::get_add_fusing_type(fc_node, fused[0]);
    ASSERT_EQ(fusing_type, add_fusing_type::binary_per_tensor);
}

TEST(add_onednn_optimization_attributes, fc_sum_u8_residual_input_uses_binary) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN post-ops need supports_immad";

    auto in_layout = layout{ ov::PartialShape({32, 16}), data_types::u8, format::bfyx };
    auto weights1_mem = engine.allocate_memory({ ov::PartialShape({16, 16}), data_types::u8, format::bfyx });
    auto weights2_mem = engine.allocate_memory({ ov::PartialShape({16, 16}), data_types::u8, format::bfyx });

    topology topology;
    topology.add(data("weights1", weights1_mem));
    topology.add(data("weights2", weights2_mem));
    topology.add(input_layout("input", in_layout));

    topology.add(fully_connected("fc1", input_info("input"), { "weights1" }, "", data_types::u8));
    topology.add(fully_connected("fc2", input_info("fc1"), { "weights2" }, "", data_types::u8));
    topology.add(eltwise("sum", { input_info("fc2"), input_info("input") }, eltwise_mode::sum));
    topology.add(reorder("out", input_info("sum"), format::bfyx, data_types::u8));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

    auto& fc_node = prog->get_node("fc2");
    auto& fused = fc_node.get_fused_primitives();
    ASSERT_EQ(fused.size(), 1);

    auto fusing_type = onednn_eltwise_fusing_helpers::get_add_fusing_type(fc_node, fused[0]);
    ASSERT_EQ(fusing_type, add_fusing_type::binary_per_tensor);
}

// The addend is a network input seen through a reshape, as in a decoder's first residual after
// MoveEltwiseUpThroughDataMovFusableProducer. A sum would accumulate into the input's buffer, which
// has no memory at build time and belongs to the caller.
TEST(add_onednn_optimization_attributes, fc_sum_refused_for_reshaped_network_input) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "onednn sum post-ops are only selected on a device with immad";

    auto weights_mem = engine.allocate_memory({ov::PartialShape({16, 16}), data_types::f16, format::bfyx});

    topology topology;
    topology.add(data("weights", weights_mem));
    topology.add(input_layout("input", layout{ov::PartialShape({32, 16}), data_types::f16, format::bfyx}));
    topology.add(input_layout("residual", layout{ov::PartialShape({1, 32, 16}), data_types::f16, format::bfyx}));
    topology.add(fully_connected("fc", input_info("input"), "weights"));
    topology.add(reshape("residual_view", input_info("residual"), false, {32, 16}, ov::PartialShape{32, 16}));
    topology.add(eltwise("sum", {input_info("fc"), input_info("residual_view")}, eltwise_mode::sum));
    topology.add(reorder("out", input_info("sum"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

    auto& fc_node = prog->get_node("fc");
    auto& fused = fc_node.get_fused_primitives();
    ASSERT_EQ(fused.size(), 1);

    auto fusing_type = onednn_eltwise_fusing_helpers::get_add_fusing_type(fc_node, fused[0]);
    ASSERT_EQ(fusing_type, add_fusing_type::binary_per_tensor);
}

// Runs the fusion passes and returns how the residual eltwise fused into `node_id` reaches oneDNN.
static add_fusing_type fused_residual_fusing_type(cldnn::engine& engine, const topology& topology, const primitive_id& node_id) {
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, true);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();
    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

    auto& node = prog->get_node(node_id);
    auto& fused = node.get_fused_primitives();
    EXPECT_EQ(fused.size(), 1u) << "the residual eltwise did not fuse into " << node_id;
    if (fused.size() != 1)
        return add_fusing_type::not_supported;
    return onednn_eltwise_fusing_helpers::get_add_fusing_type(node, fused[0]);
}

// input -> residual -> fc1 -> fc2 plus eltwise(fc2, residual). The addend is an inner node with the layout of fc2,
// so only the data type decides between the in-place sum and the binary post-op.
static topology fc_residual_topology(cldnn::engine& engine, data_types dt) {
    auto weights1_mem = engine.allocate_memory({ov::PartialShape({16, 16}), dt, format::bfyx});
    auto weights2_mem = engine.allocate_memory({ov::PartialShape({16, 16}), dt, format::bfyx});

    topology topology;
    topology.add(data("weights1", weights1_mem));
    topology.add(data("weights2", weights2_mem));
    topology.add(input_layout("input", layout{ov::PartialShape({32, 16}), dt, format::bfyx}));
    topology.add(activation("residual", input_info("input"), activation_func::relu));
    topology.add(fully_connected("fc1", input_info("residual"), "weights1"));
    topology.add(fully_connected("fc2", input_info("fc1"), "weights2"));
    topology.add(eltwise("sum", {input_info("fc2"), input_info("residual")}, eltwise_mode::sum));
    topology.add(reorder("out", input_info("sum"), format::bfyx, data_types::f32));
    return topology;
}

// gemm with f16 inputs and an out_dt output plus eltwise(gemm, residual) with an inner addend of the same layout.
static topology gemm_residual_topology(cldnn::engine& engine, data_types out_dt) {
    auto b_mem = engine.allocate_memory({ov::PartialShape({1, 1, 16, 16}), data_types::f16, format::bfyx});

    topology topology;
    topology.add(data("b", b_mem));
    topology.add(input_layout("a", layout{ov::PartialShape({1, 1, 32, 16}), data_types::f16, format::bfyx}));
    topology.add(input_layout("hidden", layout{ov::PartialShape({1, 1, 32, 16}), out_dt, format::bfyx}));
    topology.add(activation("residual", input_info("hidden"), activation_func::relu));
    topology.add(gemm("gemm", {input_info("a"), input_info("b")}, out_dt, false, false, 1.0f, 0.0f, 4, 4));
    topology.add(eltwise("sum", {input_info("gemm"), input_info("residual")}, eltwise_mode::sum));
    topology.add(reorder("out", input_info("sum"), format::bfyx, data_types::f32));
    return topology;
}

TEST(add_onednn_optimization_attributes, fc_sum_post_op_for_f16_residual) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "onednn sum post-ops are only selected on a device with immad";

    ASSERT_EQ(fused_residual_fusing_type(engine, fc_residual_topology(engine, data_types::f16), "fc2"), add_fusing_type::sum);
}

// oneDNN turns the sum post-op of a matmul into GEMM beta = 1. With an f32 destination it may then split K between
// work-groups that add their partial sums to dst with float atomics, so the f32 result changes from run to run. The
// residual add has to arrive as a binary post-op, which keeps the result of the unfused add.
TEST(add_onednn_optimization_attributes, fc_sum_post_op_refused_for_f32_residual) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "onednn sum post-ops are only selected on a device with immad";

    ASSERT_EQ(fused_residual_fusing_type(engine, fc_residual_topology(engine, data_types::f32), "fc2"),
              add_fusing_type::binary_per_tensor);
}

TEST(add_onednn_optimization_attributes, gemm_sum_post_op_for_f16_residual) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "onednn sum post-ops are only selected on a device with immad";

    ASSERT_EQ(fused_residual_fusing_type(engine, gemm_residual_topology(engine, data_types::f16), "gemm"), add_fusing_type::sum);
}

TEST(add_onednn_optimization_attributes, gemm_sum_post_op_refused_for_f32_residual) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "onednn sum post-ops are only selected on a device with immad";

    ASSERT_EQ(fused_residual_fusing_type(engine, gemm_residual_topology(engine, data_types::f32), "gemm"),
              add_fusing_type::binary_per_tensor);
}

TEST(add_onednn_optimization_attributes, fc_mul_inplace_refused_for_reshaped_network_input) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "onednn post-ops are only selected on a device with immad";

    auto weights_mem = engine.allocate_memory({ov::PartialShape({16, 16}), data_types::f16, format::bfyx});

    topology topology;
    topology.add(data("weights", weights_mem));
    topology.add(input_layout("input", layout{ov::PartialShape({32, 16}), data_types::f16, format::bfyx}));
    topology.add(input_layout("mul_in", layout{ov::PartialShape({1, 32, 16}), data_types::f16, format::bfyx}));
    topology.add(fully_connected("fc", input_info("input"), "weights"));
    topology.add(reshape("mul_view", input_info("mul_in"), false, {32, 16}, ov::PartialShape{32, 16}));
    topology.add(eltwise("mul", {input_info("fc"), input_info("mul_view")}, eltwise_mode::prod));
    topology.add(reorder("out", input_info("mul"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_NE(prog, nullptr);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

    auto& fc_node = prog->get_node("fc");
    auto& fused = fc_node.get_fused_primitives();
    ASSERT_EQ(fused.size(), 1u);
    ASSERT_FALSE(onednn_eltwise_fusing_helpers::can_use_mul_inplace(fc_node, fused[0]));
}

// Builds input -> conv1 -> ... -> conv{depth} plus eltwise(conv1, conv{depth}), which puts conv1
// exactly depth-1 dependency(0) hops above the node the eltwise fuses into.
static add_fusing_type residual_chain_fusing_type(cldnn::engine& engine, size_t depth) {
    auto in_layout = layout{ov::PartialShape({1, 16, 32, 32}), data_types::f16, format::bfyx};
    auto weight = engine.allocate_memory(layout{ov::PartialShape({16, 16, 1, 1}), data_types::f16, format::bfyx});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weight", weight));
    for (size_t i = 1; i <= depth; i++) {
        auto prev = (i == 1) ? input_info("input") : input_info("conv" + std::to_string(i - 1));
        topology.add(convolution("conv" + std::to_string(i), prev, "weight", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    }
    auto last = "conv" + std::to_string(depth);
    topology.add(eltwise("eltwise", input_info("conv1"), input_info(last), eltwise_mode::sum));
    topology.add(reorder("reorder", input_info("eltwise"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto prog = program::build_program(engine, topology, config, false, false);

    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();
    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    program_wrapper::apply_opt_pass<add_onednn_optimization_attributes>(*prog);

#ifdef ENABLE_ONEDNN_FOR_GPU
    expect_refrozen_sum_consistent(*prog, false);
#endif
    auto& last_node = prog->get_node(last);
    auto& cldnn_post_ops = last_node.get_fused_primitives();
    EXPECT_EQ(cldnn_post_ops.size(), 1u) << "the residual eltwise did not fuse into " << last;
    if (cldnn_post_ops.size() != 1)
        return add_fusing_type::not_supported;
    // conv1 feeds both conv2 and the fused eltwise, which is what puts get_add_fusing_type on the
    // is_direct_ancestor path rather than the single-user shortcut.
    EXPECT_EQ(prog->get_node("conv1").get_users().size(), 2u);
    return onednn_eltwise_fusing_helpers::get_add_fusing_type(last_node, cldnn_post_ops[0]);
}

// The degenerate end of the same construction. A chain of two puts conv1 one hop up, which makes
// it conv2's own input, and is_direct_ancestor tests for equality before the first hop so it
// answers yes here too. An in-place sum would then leave the convolution reading and writing one
// buffer, so the addend has to arrive as a binary post-op instead.
TEST(add_onednn_optimization_attributes, sum_post_op_refused_for_own_input) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "onednn sum post-ops are only selected on a device with immad";

    ASSERT_EQ(residual_chain_fusing_type(engine, 2), add_fusing_type::binary_per_tensor);
}

// An attention residual reaches six hops back -- projection, reshape, attention, reshape, QKV
// matmul, norm, block input -- and the walk must still find it. See the hop-by-hop listing on
// max_ancestor_walk_depth in program_helpers.cpp.
TEST(add_onednn_optimization_attributes, sum_post_op_for_six_hop_residual) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN post-ops need supports_immad";

    ASSERT_EQ(residual_chain_fusing_type(engine, 7), add_fusing_type::sum);
}

// Pins the bound from both sides, so that neither raising nor lowering it passes unnoticed.
// The two depths straddle max_ancestor_walk_depth in program_helpers.cpp: a chain of n
// convolutions puts the target n-1 hops up, and a bound of N reaches N-1 hops. The lower side is
// the same depth the test above uses, since the bound is held at the minimum that case needs.
TEST(add_onednn_optimization_attributes, ancestor_walk_depth_boundary) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN post-ops need supports_immad";

    ASSERT_EQ(residual_chain_fusing_type(engine, 7), add_fusing_type::sum);
    ASSERT_EQ(residual_chain_fusing_type(engine, 8), add_fusing_type::binary_per_tensor);
}
