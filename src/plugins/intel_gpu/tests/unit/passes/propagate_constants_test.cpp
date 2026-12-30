// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <map>
#include <numeric>
#include <optional>

#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "pass_manager.h"
#include "program_wrapper.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace cldnn {

class PropagateConstantsTestHelper {
public:
    static std::vector<std::vector<program_node*>> find_constant_subgraphs(program& prog) {
        return propagate_constants::find_constant_subgraphs(prog);
    }

    static void build_kernels(const std::vector<std::vector<program_node*>>& subgraphs, kernels_cache& cache) {
        propagate_constants::build_kernels(subgraphs, cache);
    }

    static std::vector<std::pair<size_t, size_t>> make_batches(const std::vector<std::vector<program_node*>>& subgraphs) {
        return propagate_constants::make_batches(subgraphs);
    }

    static std::optional<size_t> allocation_size(const std::vector<program_node*>& subgraph) {
        return propagate_constants::allocation_size(subgraph);
    }

    static std::vector<std::pair<program_node*, memory::ptr>> execute_subgraphs(network& net,
                                                                                const std::vector<program_node*>& inputs,
                                                                                const std::vector<std::vector<program_node*>>& subgraphs,
                                                                                size_t begin,
                                                                                size_t end) {
        return propagate_constants::execute_subgraphs(net, inputs, subgraphs, begin, end);
    }
};

}  // namespace cldnn

// Verifies that when constant propagation transforms a dynamic-layout constant node into
// static data, downstream consumers receive updated static implementations.
//
// In real models (e.g., SSM with dynamic shapes), shape inference may leave intermediate
// constant computation nodes with unresolved dynamic layouts during compile_graph.
// After propagate_constants evaluates and folds these constant subgraphs, the resulting
// data nodes have fully resolved static shapes, causing downstream consumers to transition
// from dynamic to static.
//
// This test uses a non-trivial constant subgraph (eltwise of two weight tensors) whose
// layout is set to dynamic to simulate unresolved shape inference. Creating a genuinely
// dynamic constant subgraph requires model-specific conditions that are impractical to
// reproduce in a unit test, so the manual override is necessary.
//
// Topology:
//   data("weights_a") ---+
//                         eltwise("w_sum") --> eltwise("eltwise", sum)
//   data("weights_b") ---+                   /
//   input_layout("input", static) ---------/
//
// After propagation: w_sum is folded into a static data node (was_dynamic=true),
// triggering impl reselection for eltwise which transitions to static.
TEST(propagate_constants, need_impl_reselection_dynamic_to_static_transition) {
    auto& engine = get_test_engine();

    auto static_layout = layout{{1, 3, 4, 4}, data_types::f32, format::bfyx};

    topology topology(
        input_layout("input", static_layout),
        data("weights_a", engine.allocate_memory(layout{{1, 3, 4, 4}, data_types::f32, format::bfyx})),
        data("weights_b", engine.allocate_memory(layout{{1, 3, 4, 4}, data_types::f32, format::bfyx})),
        eltwise("w_sum", input_info("weights_a"), input_info("weights_b"), eltwise_mode::sum),
        eltwise("eltwise", input_info("input"), input_info("w_sum"), eltwise_mode::sum)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);

    // Simulate unresolved dynamic shape on the constant computation node.
    // This models real scenarios where shape inference cannot fully resolve
    // intermediate constant shapes during compile_graph.
    auto& w_sum_node = prog->get_node("w_sum");
    auto dyn_layout = layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
    w_sum_node.set_output_layout(dyn_layout, true);

    program_wrapper::apply_opt_pass<compile_graph>(*prog);

    // After compile_graph: eltwise should have a dynamic impl since one input is dynamic.
    auto& eltwise_node = prog->get_node("eltwise");
    auto impl_before = eltwise_node.get_selected_impl();
    ASSERT_TRUE(impl_before == nullptr || impl_before->is_dynamic());

    // propagate_constants evaluates and folds w_sum into static data.
    // Dynamic -> static transition triggers impl reselection for eltwise.
    program_wrapper::apply_opt_pass<propagate_constants>(*prog);

    // w_sum should be replaced by a propagated data node
    // (program::replace renames the new node to the old id).
    auto& w_sum_replaced = prog->get_node("w_sum");
    ASSERT_TRUE(w_sum_replaced.is_type<data>());

    auto impl_after = eltwise_node.get_selected_impl();
    ASSERT_NE(impl_after, nullptr);
    ASSERT_FALSE(impl_after->is_dynamic());
}

// Verifies that when impl reselection is triggered, nodes that remain dynamic
// (due to a dynamic non-constant input) are correctly skipped — they should NOT
// receive a static implementation.
//
// Uses a non-trivial constant subgraph (eltwise of two weight tensors) shared by
// two consumers: one with a static input and one with a dynamic input.
//
// Topology:
//   input_layout("input_static", static)  ---> eltwise("eltwise_becomes_static", sum)
//   input_layout("input_dynamic", dynamic) --> eltwise("eltwise_stays_dynamic", sum)
//   data("weights_a") ---+                    /
//                         eltwise("w_sum") --/  (shared constant input for both)
//   data("weights_b") ---+
//
// After propagation: eltwise_becomes_static transitions to static (gets static impl),
// while eltwise_stays_dynamic remains dynamic (keeps dynamic impl or nullptr).
TEST(propagate_constants, need_impl_reselection_skips_still_dynamic_nodes) {
    auto& engine = get_test_engine();

    auto static_input_layout = layout{{1, 3, 4, 4}, data_types::f32, format::bfyx};
    auto dynamic_input_layout = layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};

    topology topology(
        input_layout("input_static", static_input_layout),
        input_layout("input_dynamic", dynamic_input_layout),
        data("weights_a", engine.allocate_memory(layout{{1, 3, 4, 4}, data_types::f32, format::bfyx})),
        data("weights_b", engine.allocate_memory(layout{{1, 3, 4, 4}, data_types::f32, format::bfyx})),
        eltwise("w_sum", input_info("weights_a"), input_info("weights_b"), eltwise_mode::sum),
        eltwise("eltwise_becomes_static", input_info("input_static"), input_info("w_sum"), eltwise_mode::sum),
        eltwise("eltwise_stays_dynamic", input_info("input_dynamic"), input_info("w_sum"), eltwise_mode::sum)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);

    // Simulate unresolved dynamic shape on the constant computation node.
    auto& w_sum_node = prog->get_node("w_sum");
    auto dyn_layout = layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
    w_sum_node.set_output_layout(dyn_layout, true);

    program_wrapper::apply_opt_pass<compile_graph>(*prog);

    // Both eltwises should be dynamic after compile_graph (one dynamic input each).
    auto& static_eltwise = prog->get_node("eltwise_becomes_static");
    auto& dynamic_eltwise = prog->get_node("eltwise_stays_dynamic");

    auto static_impl_before = static_eltwise.get_selected_impl();
    auto dynamic_impl_before = dynamic_eltwise.get_selected_impl();
    ASSERT_TRUE(static_impl_before == nullptr || static_impl_before->is_dynamic());
    ASSERT_TRUE(dynamic_impl_before == nullptr || dynamic_impl_before->is_dynamic());

    program_wrapper::apply_opt_pass<propagate_constants>(*prog);

    // eltwise_becomes_static: all inputs now static → should get static impl.
    auto static_impl_after = static_eltwise.get_selected_impl();
    ASSERT_NE(static_impl_after, nullptr);
    ASSERT_FALSE(static_impl_after->is_dynamic());

    // eltwise_stays_dynamic: input_dynamic is still dynamic → should keep dynamic
    // impl or remain without impl (both are valid for dynamic nodes).
    auto dynamic_impl_after = dynamic_eltwise.get_selected_impl();
    ASSERT_TRUE(dynamic_impl_after == nullptr || dynamic_impl_after->is_dynamic());
}

// Verifies that when all propagated constants are already static (was_dynamic=false),
// need_impl_reselection is NOT triggered and existing implementations are preserved.
//
// Topology (same structure, but w_reorder keeps its static layout):
//   input_layout("input", static) ---> eltwise("eltwise", sum)
//   data("weights") --> reorder("w_reorder") --/
//
// Since w_reorder is static before propagation, was_dynamic=false.
// The pass returns early without entering the impl reselection loop.
TEST(propagate_constants, no_reselection_when_constants_are_static) {
    auto& engine = get_test_engine();

    auto static_layout = layout{{1, 3, 4, 4}, data_types::f32, format::bfyx};

    topology topology(
        input_layout("input", static_layout),
        data("weights", engine.allocate_memory(layout{{1, 3, 4, 4}, data_types::f32, format::bfyx})),
        reorder("w_reorder", input_info("weights"), format::bfyx, data_types::f32),
        eltwise("eltwise", input_info("input"), input_info("w_reorder"), eltwise_mode::sum)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);

    // Do NOT set w_reorder to dynamic — it stays static.
    program_wrapper::apply_opt_pass<compile_graph>(*prog);

    auto& eltwise_node = prog->get_node("eltwise");
    auto impl_before = eltwise_node.get_selected_impl();
    ASSERT_NE(impl_before, nullptr);
    ASSERT_FALSE(impl_before->is_dynamic());

    program_wrapper::apply_opt_pass<propagate_constants>(*prog);

    // w_reorder should be folded into a data node.
    auto& w_reorder_replaced = prog->get_node("w_reorder");
    ASSERT_TRUE(w_reorder_replaced.is_type<data>());

    // Eltwise's impl should be preserved (was_dynamic=false, no reselection triggered).
    auto impl_after = eltwise_node.get_selected_impl();
    ASSERT_NE(impl_after, nullptr);
    ASSERT_FALSE(impl_after->is_dynamic());
    ASSERT_EQ(impl_before, impl_after);
}

// Verifies that propagate_constants consistently reselects implementations
// for ALL affected nodes after a dynamic→static constant transition, even
// when processing earlier nodes causes side effects that mark later nodes'
// output layouts as valid.
//
// Regression test for: processing node A in reselection_targets triggers
// calc_output_layouts on its dependencies, which transitively calls
// set_output_layout on node B (also in reselection_targets), setting
// B's valid_output_layout = true. Without the fix, the
// is_valid_output_layout() guard in try_reselect_impl_for_node causes
// node B to skip reselection entirely — keeping its dynamic impl while
// node A gets a static impl. This inconsistency leads to kernel cache
// collisions and CL_INVALID_KERNEL_ARGS at runtime.
//
// Topology:
//   input_layout("input_1", static) --> eltwise("eltwise_1", sum) --+
//                                                                    |
//   data("weights_a") ---+                                           +-- shared constant
//                         eltwise("w_sum") --------------------------+
//   data("weights_b") ---+                                           |
//                                                                    |
//   input_layout("input_2", static) --> eltwise("eltwise_2", sum) --+
//
// Both eltwises share the same dynamic constant (w_sum) and have static
// inputs with identical layouts. After propagate_constants replaces w_sum
// with static data, both nodes enter reselection_targets and both must
// be reselected to static impl.
TEST(propagate_constants, all_reselection_targets_get_consistent_static_impl) {
    auto& engine = get_test_engine();

    const auto static_layout = layout{{1, 3, 4, 4}, data_types::f32, format::bfyx};

    topology topology(
        input_layout("input_1", static_layout),
        input_layout("input_2", static_layout),
        data("weights_a", engine.allocate_memory(layout{{1, 3, 4, 4}, data_types::f32, format::bfyx})),
        data("weights_b", engine.allocate_memory(layout{{1, 3, 4, 4}, data_types::f32, format::bfyx})),
        eltwise("w_sum", input_info("weights_a"), input_info("weights_b"), eltwise_mode::sum),
        eltwise("eltwise_1", input_info("input_1"), input_info("w_sum"), eltwise_mode::sum),
        eltwise("eltwise_2", input_info("input_2"), input_info("w_sum"), eltwise_mode::sum)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);

    // Simulate unresolved dynamic shape on the constant computation node.
    auto& w_sum_node = prog->get_node("w_sum");
    auto dyn_layout = layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
    w_sum_node.set_output_layout(dyn_layout, true);

    program_wrapper::apply_opt_pass<compile_graph>(*prog);

    // After compile_graph both eltwises should have dynamic impl
    // (one of their inputs — w_sum — has a dynamic layout).
    auto& eltwise_1 = prog->get_node("eltwise_1");
    auto& eltwise_2 = prog->get_node("eltwise_2");

    ASSERT_TRUE(eltwise_1.get_selected_impl() == nullptr ||
                eltwise_1.get_selected_impl()->is_dynamic());
    ASSERT_TRUE(eltwise_2.get_selected_impl() == nullptr ||
                eltwise_2.get_selected_impl()->is_dynamic());

    // propagate_constants replaces w_sum with static data.
    // Both eltwise_1 and eltwise_2 are in reselection_targets.
    // The fix ensures both are checked for reselection regardless of
    // stale is_valid_output_layout state caused by processing order.
    program_wrapper::apply_opt_pass<propagate_constants>(*prog);

    // Both eltwises must be consistently reselected to static impl.
    auto impl_1 = eltwise_1.get_selected_impl();
    auto impl_2 = eltwise_2.get_selected_impl();
    ASSERT_NE(impl_1, nullptr);
    ASSERT_NE(impl_2, nullptr);
    ASSERT_FALSE(impl_1->is_dynamic())
        << "eltwise_1 should have been reselected to static impl";
    ASSERT_FALSE(impl_2->is_dynamic())
        << "eltwise_2 should have been reselected to static impl";
}

// Verifies that a constant subgraph of several nodes is executed with the implementations of the main program and
// becomes a single data node, and that its intermediate node is removed.
//
// Topology:
//   data("a") ---+
//                 eltwise("w_sum", sum) --+
//   data("b") ---+-------------------------eltwise("w_prod", prod) --> eltwise("out", sum)
//   input_layout("input") ------------------------------------------/
TEST(propagate_constants, multi_node_subgraph_becomes_one_constant) {
    auto& engine = get_test_engine();

    const auto l = layout{{1, 2, 2, 2}, data_types::f32, format::bfyx};
    const std::vector<float> a_values = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    const std::vector<float> b_values = {0.5f, -1.f, 2.f, 0.25f, -0.5f, 1.5f, 3.f, -2.f};
    const std::vector<float> in_values = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f, 70.f, 80.f};
    auto a = engine.allocate_memory(l);
    auto b = engine.allocate_memory(l);
    set_values(a, a_values);
    set_values(b, b_values);

    topology topology(input_layout("input", l),
                      data("a", a),
                      data("b", b),
                      eltwise("w_sum", input_info("a"), input_info("b"), eltwise_mode::sum),
                      eltwise("w_prod", input_info("w_sum"), input_info("b"), eltwise_mode::prod),
                      eltwise("out", input_info("input"), input_info("w_prod"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto prog = network.get_program();
    ASSERT_FALSE(prog->has_node("w_sum"));
    ASSERT_TRUE(prog->get_node("w_prod").is_type<data>());

    auto input = engine.allocate_memory(l);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto out = get_output_values_to_float(network, outputs.at("out"));
    ASSERT_EQ(out.size(), in_values.size());
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out[i], in_values[i] + (a_values[i] + b_values[i]) * b_values[i]) << "i=" << i;
    }
}

// Verifies that a weight read by two separate constant subgraphs gives correct results in both and that its memory is
// released once both are folded, when the program owns the topology.
//
// Topology:
//   data("w") --+--> eltwise("w_x", prod with data("k1")) --> eltwise("out1", sum with input)
//               +--> eltwise("w_p", sum with data("k2"))  --> eltwise("out2", sum with input)
TEST(propagate_constants, weight_shared_by_two_subgraphs) {
    auto& engine = get_test_engine();

    const auto l = layout{{1, 1, 2, 2}, data_types::f32, format::bfyx};
    const std::vector<float> w_values = {1.f, -2.f, 3.f, 0.5f};
    const std::vector<float> k1_values = {2.f, 2.f, 2.f, 2.f};
    const std::vector<float> k2_values = {10.f, 20.f, 30.f, 40.f};
    const std::vector<float> in_values = {0.25f, 0.5f, 0.75f, 1.f};
    auto w = engine.allocate_memory(l);
    auto k1 = engine.allocate_memory(l);
    auto k2 = engine.allocate_memory(l);
    set_values(w, w_values);
    set_values(k1, k1_values);
    set_values(k2, k2_values);

    auto topo = std::make_shared<topology>(input_layout("input", l),
                                           data("w", w),
                                           data("k1", k1),
                                           data("k2", k2),
                                           eltwise("w_x", input_info("w"), input_info("k1"), eltwise_mode::prod),
                                           eltwise("w_p", input_info("w"), input_info("k2"), eltwise_mode::sum),
                                           eltwise("out1", input_info("input"), input_info("w_x"), eltwise_mode::sum),
                                           eltwise("out2", input_info("input"), input_info("w_p"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, std::move(topo), config, nullptr, nullptr, false, false, false);

    ASSERT_FALSE(prog->has_node("w"));
    ASSERT_EQ(w.use_count(), 1);
    ASSERT_TRUE(prog->get_node("w_x").is_type<data>());
    ASSERT_TRUE(prog->get_node("w_p").is_type<data>());

    network network(prog);

    auto input = engine.allocate_memory(l);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto out1 = get_output_values_to_float(network, outputs.at("out1"));
    auto out2 = get_output_values_to_float(network, outputs.at("out2"));
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out1[i], in_values[i] + w_values[i] * k1_values[i]) << "i=" << i;
        ASSERT_FLOAT_EQ(out2[i], in_values[i] + w_values[i] + k2_values[i]) << "i=" << i;
    }
}

// Verifies that a reshape the main program runs in place (can_be_optimized) inside a constant subgraph reads the
// buffer of its input when the subgraph is executed.
//
// Topology:
//   data("w", 1x2x2x2) --> reshape("w_r", 1x8x1x1) --> eltwise("w_2", w_r + w_r) --> eltwise("out", sum with input)
TEST(propagate_constants, in_place_reshape_in_subgraph) {
    auto& engine = get_test_engine();

    const auto w_layout = layout{{1, 2, 2, 2}, data_types::f32, format::bfyx};
    const auto in_layout = layout{{1, 8, 1, 1}, data_types::f32, format::bfyx};
    const std::vector<float> w_values = {1.f, 2.f, 3.f, 4.f, -1.f, -2.f, -3.f, -4.f};
    const std::vector<float> in_values = {0.5f, 0.5f, 0.5f, 0.5f, 1.f, 1.f, 1.f, 1.f};
    auto w = engine.allocate_memory(w_layout);
    set_values(w, w_values);

    topology topology(input_layout("input", in_layout),
                      data("w", w),
                      reshape("w_r", input_info("w"), tensor(1, 8, 1, 1)),
                      eltwise("w_2", input_info("w_r"), input_info("w_r"), eltwise_mode::sum),
                      eltwise("out", input_info("input"), input_info("w_2"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    ASSERT_TRUE(network.get_program()->get_node("w_2").is_type<data>());

    auto input = engine.allocate_memory(in_layout);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto out = get_output_values_to_float(network, outputs.at("out"));
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out[i], in_values[i] + 2.f * w_values[i]) << "i=" << i;
    }
}

// Verifies that custom outputs, which name nodes of the main program (as Loop and If bodies set them), do not stop the
// constant subgraphs from being executed.
//
// Topology:
//   data("a") --+--> eltwise("w_sum", a + b) --> eltwise("out", sum with input), custom output "out"
//   data("b") --+
TEST(propagate_constants, custom_outputs_of_the_main_program) {
    auto& engine = get_test_engine();

    const auto l = layout{{1, 1, 2, 2}, data_types::f32, format::bfyx};
    const std::vector<float> a_values = {1.f, 2.f, 3.f, 4.f};
    const std::vector<float> b_values = {0.5f, -1.f, 2.f, 0.25f};
    const std::vector<float> in_values = {10.f, 20.f, 30.f, 40.f};
    auto a = engine.allocate_memory(l);
    auto b = engine.allocate_memory(l);
    set_values(a, a_values);
    set_values(b, b_values);

    topology topology(input_layout("input", l),
                      data("a", a),
                      data("b", b),
                      eltwise("w_sum", input_info("a"), input_info("b"), eltwise_mode::sum),
                      eltwise("out", input_info("input"), input_info("w_sum"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"out"}));
    network network(engine, topology, config);

    ASSERT_TRUE(network.get_program()->get_node("w_sum").is_type<data>());

    auto input = engine.allocate_memory(l);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto out = get_output_values_to_float(network, outputs.at("out"));
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out[i], in_values[i] + a_values[i] + b_values[i]) << "i=" << i;
    }
}

// Verifies that a concat inside a constant subgraph is computed and not left to run in place: the subgraph is executed
// without the in-place buffers of the main program, so an in-place concat would read buffers its inputs never wrote.
//
// Topology:
//   data("a") --+--> eltwise("w_sum", a + b)  --+
//   data("b") --+--> eltwise("w_prod", a * b) --+--> concatenation("w_cat", feature) --> eltwise("out", sum with input)
TEST(propagate_constants, concat_in_subgraph) {
    auto& engine = get_test_engine();

    const auto l = layout{{1, 2, 2, 2}, data_types::f32, format::bfyx};
    const auto out_layout = layout{{1, 4, 2, 2}, data_types::f32, format::bfyx};
    const std::vector<float> a_values = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    const std::vector<float> b_values = {0.5f, -1.f, 2.f, 0.25f, -0.5f, 1.5f, 3.f, -2.f};
    std::vector<float> in_values(out_layout.count());
    for (size_t i = 0; i < in_values.size(); ++i) {
        in_values[i] = 100.f + static_cast<float>(i);
    }
    auto a = engine.allocate_memory(l);
    auto b = engine.allocate_memory(l);
    set_values(a, a_values);
    set_values(b, b_values);

    topology topology(input_layout("input", out_layout),
                      data("a", a),
                      data("b", b),
                      eltwise("w_sum", input_info("a"), input_info("b"), eltwise_mode::sum),
                      eltwise("w_prod", input_info("a"), input_info("b"), eltwise_mode::prod),
                      concatenation("w_cat", {input_info("w_sum"), input_info("w_prod")}, 1),
                      eltwise("out", input_info("input"), input_info("w_cat"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    ASSERT_TRUE(network.get_program()->get_node("w_cat").is_type<data>());

    auto input = engine.allocate_memory(out_layout);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto out = get_output_values_to_float(network, outputs.at("out"));
    ASSERT_EQ(out.size(), in_values.size());
    for (size_t i = 0; i < a_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out[i], in_values[i] + a_values[i] + b_values[i]) << "i=" << i;
        ASSERT_FLOAT_EQ(out[a_values.size() + i], in_values[a_values.size() + i] + a_values[i] * b_values[i]) << "i=" << i;
    }
}

// Verifies that a concat with a computed constant input is not optimized in place: propagate_constants replaces the
// constant by data, which keeps its own buffer, so an in-place concat would not read it.
//
// Topology:
//   data("a") --+--> eltwise("w_sum", a + b) ----------+
//   data("b") --+                                      +--> concatenation("cat", feature) --> activation("out", 2x)
//   input_layout("input") --> activation("in_1", x + 1) --+
TEST(propagate_constants, constant_input_of_concat) {
    auto& engine = get_test_engine();

    const auto l = layout{{1, 2, 2, 2}, data_types::f32, format::bfyx};
    const std::vector<float> a_values = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    const std::vector<float> b_values = {0.5f, -1.f, 2.f, 0.25f, -0.5f, 1.5f, 3.f, -2.f};
    const std::vector<float> in_values = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f, 70.f, 80.f};
    auto a = engine.allocate_memory(l);
    auto b = engine.allocate_memory(l);
    set_values(a, a_values);
    set_values(b, b_values);

    topology topology(input_layout("input", l),
                      data("a", a),
                      data("b", b),
                      eltwise("w_sum", input_info("a"), input_info("b"), eltwise_mode::sum),
                      activation("in_1", input_info("input"), activation_func::linear, {1.f, 1.f}),
                      concatenation("cat", {input_info("w_sum"), input_info("in_1")}, 1),
                      activation("out", input_info("cat"), activation_func::linear, {2.f, 0.f}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto prog = network.get_program();
    ASSERT_TRUE(prog->get_node("w_sum").is_type<data>());
    ASSERT_FALSE(prog->get_node("cat").can_be_optimized());

    auto input = engine.allocate_memory(l);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto out = get_output_values_to_float(network, outputs.at("out"));
    ASSERT_EQ(out.size(), 2 * a_values.size());
    for (size_t i = 0; i < a_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out[i], 2.f * (a_values[i] + b_values[i])) << "i=" << i;
        ASSERT_FLOAT_EQ(out[a_values.size() + i], 2.f * (in_values[i] + 1.f)) << "i=" << i;
    }
}

// Verifies a subgraph with two outputs where one reads the other: the first is replaced by data while the second, a
// constant user that is replaced after it, is disconnected from it on both sides.
//
// Topology:
//   data("a") --+--> eltwise("w_sum", a + b) --+--> eltwise("out1", sum with input)
//   data("b") --+                              +--> eltwise("w_prod", w_sum * b) --> eltwise("out2", sum with input)
TEST(propagate_constants, output_read_by_another_output) {
    auto& engine = get_test_engine();

    const auto l = layout{{1, 1, 2, 2}, data_types::f32, format::bfyx};
    const std::vector<float> a_values = {1.f, 2.f, 3.f, 4.f};
    const std::vector<float> b_values = {0.5f, -1.f, 2.f, 0.25f};
    const std::vector<float> in_values = {10.f, 20.f, 30.f, 40.f};
    auto a = engine.allocate_memory(l);
    auto b = engine.allocate_memory(l);
    set_values(a, a_values);
    set_values(b, b_values);

    topology topology(input_layout("input", l),
                      data("a", a),
                      data("b", b),
                      eltwise("w_sum", input_info("a"), input_info("b"), eltwise_mode::sum),
                      eltwise("w_prod", input_info("w_sum"), input_info("b"), eltwise_mode::prod),
                      eltwise("out1", input_info("input"), input_info("w_sum"), eltwise_mode::sum),
                      eltwise("out2", input_info("input"), input_info("w_prod"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto prog = network.get_program();
    for (const std::string id : {"w_sum", "w_prod"}) {
        auto& node = prog->get_node(id);
        ASSERT_TRUE(node.is_type<data>()) << id;
        ASSERT_TRUE(node.get_dependencies().empty()) << id;
        for (auto* user : node.get_users()) {
            ASSERT_FALSE(user->is_constant()) << id << " -> " << user->id();
        }
    }

    auto input = engine.allocate_memory(l);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    auto out1 = get_output_values_to_float(network, outputs.at("out1"));
    auto out2 = get_output_values_to_float(network, outputs.at("out2"));
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out1[i], in_values[i] + a_values[i] + b_values[i]) << "i=" << i;
        ASSERT_FLOAT_EQ(out2[i], in_values[i] + (a_values[i] + b_values[i]) * b_values[i]) << "i=" << i;
    }
}

// Verifies that subgraphs of different sizes give correct results when the small ones run together in one batch
// (a batch allocates no more than the largest subgraph).
//
// Topology: for k = 0..3, data("w<k>") * data("c<k>") --> eltwise("e<k>") --> eltwise("out<k>", sum with input<k>);
// subgraph 0 is 16 times larger than the others.
TEST(propagate_constants, small_subgraphs_batched_next_to_a_large_one) {
    auto& engine = get_test_engine();

    const std::vector<layout> layouts = {layout{{1, 16, 4, 4}, data_types::f32, format::bfyx},
                                         layout{{1, 1, 4, 4}, data_types::f32, format::bfyx},
                                         layout{{1, 1, 4, 4}, data_types::f32, format::bfyx},
                                         layout{{1, 1, 4, 4}, data_types::f32, format::bfyx}};
    // The same graph for the probe program below, which must not be built from the topology of the network: on a device
    // with a separate cache, program::transfer_memory_to_device resets the memory of the data primitives it is built from.
    topology topology, probe_topology;
    std::vector<std::vector<float>> w_values, c_values, in_values;
    for (size_t k = 0; k < layouts.size(); ++k) {
        const auto n = layouts[k].count();
        std::vector<float> w(n), c(n), in(n);
        for (size_t i = 0; i < n; ++i) {
            w[i] = static_cast<float>(k + 1) * 0.5f + static_cast<float>(i % 7);
            c[i] = static_cast<float>(i % 5) - 2.f;
            in[i] = 10.f * static_cast<float>(k) + static_cast<float>(i % 3);
        }
        auto w_mem = engine.allocate_memory(layouts[k]);
        auto c_mem = engine.allocate_memory(layouts[k]);
        set_values(w_mem, w);
        set_values(c_mem, c);
        const auto s = std::to_string(k);
        for (auto* t : {&topology, &probe_topology}) {
            t->add(input_layout("input" + s, layouts[k]),
                   data("w" + s, w_mem),
                   data("c" + s, c_mem),
                   eltwise("e" + s, input_info("w" + s), input_info("c" + s), eltwise_mode::prod),
                   eltwise("out" + s, input_info("input" + s), input_info("e" + s), eltwise_mode::sum));
        }
        w_values.push_back(std::move(w));
        c_values.push_back(std::move(c));
        in_values.push_back(std::move(in));
    }

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    // Assert on the subgraphs of the real pipeline rather than on a hand-built list, whose order differs from the
    // processing order (it gave {0,1},{1,4} where the pass makes {0,3},{3,4}). `partial_build_program` builds the
    // program without running `propagate_constants`, so its constant subgraphs are left for `find_constant_subgraphs`.
    // The passes after it still run; for this graph they keep the processing order the pass sees.
    auto probe_config = config.clone();
    probe_config.set_property(ov::intel_gpu::partial_build_program(true));
    auto probe_program = program::build_program(engine, probe_topology, probe_config, false, false);
    const auto subgraphs = PropagateConstantsTestHelper::find_constant_subgraphs(*probe_program);
    ASSERT_EQ(subgraphs.size(), layouts.size());
    for (const auto& subgraph : subgraphs) {
        ASSERT_EQ(subgraph.size(), 1);
    }

    // Map subgraph id -> its index in the real processing order, and record the size of each subgraph.
    std::map<std::string, size_t> index_of;
    for (size_t i = 0; i < subgraphs.size(); ++i) {
        index_of.emplace(subgraphs[i].front()->id(), i);
    }
    for (size_t k = 0; k < layouts.size(); ++k) {
        ASSERT_EQ(index_of.count("e" + std::to_string(k)), 1u) << "e" << k;
    }

    // The pass must split into exactly two batches: the three small subgraphs together and the 16x one alone.
    const auto batches = PropagateConstantsTestHelper::make_batches(subgraphs);
    ASSERT_EQ(batches.size(), 2);

    // Resolve the batch that contains a given subgraph index.
    const auto batch_containing = [&](size_t idx) -> std::pair<size_t, size_t> {
        for (const auto& batch : batches) {
            if (batch.first <= idx && idx < batch.second) {
                return batch;
            }
        }
        ADD_FAILURE() << "subgraph index " << idx << " is not covered by the plan";
        return {0, 0};
    };
    const auto batch_count = [](const std::pair<size_t, size_t>& b) { return b.second - b.first; };

    const auto large_batch = batch_containing(index_of.at("e0"));
    EXPECT_EQ(batch_count(large_batch), 1) << "the 16x larger subgraph must run in its own batch";
    const auto small_batch = batch_containing(index_of.at("e1"));
    EXPECT_EQ(batch_count(small_batch), 3) << "the three small subgraphs must run together";
    EXPECT_EQ(batch_containing(index_of.at("e2")), small_batch);
    EXPECT_EQ(batch_containing(index_of.at("e3")), small_batch);
    EXPECT_NE(large_batch, small_batch);

    // The plan must cover every subgraph exactly once, in order.
    EXPECT_EQ(batches.front().first, 0u);
    EXPECT_EQ(batches.back().second, subgraphs.size());
    EXPECT_EQ(batches.front().second, batches.back().first);

    network network(engine, topology, config);

    for (size_t k = 0; k < layouts.size(); ++k) {
        const auto s = std::to_string(k);
        ASSERT_TRUE(network.get_program()->get_node("e" + s).is_type<data>()) << k;
        auto input = engine.allocate_memory(layouts[k]);
        set_values(input, in_values[k]);
        network.set_input_data("input" + s, input);
    }
    auto outputs = network.execute();
    for (size_t k = 0; k < layouts.size(); ++k) {
        auto out = get_output_values_to_float(network, outputs.at("out" + std::to_string(k)));
        ASSERT_EQ(out.size(), in_values[k].size());
        for (size_t i = 0; i < out.size(); ++i) {
            ASSERT_FLOAT_EQ(out[i], in_values[k][i] + w_values[k][i] * c_values[k][i]) << "k=" << k << " i=" << i;
        }
    }
}

// Same batching property as `small_subgraphs_batched_next_to_a_large_one`, but with a different subgraph count so a
// regression cannot be hidden behind a hard-coded count and the real processing order is exercised again.
TEST(propagate_constants, batching_plan_from_real_subgraphs_six_subgraphs) {
    auto& engine = get_test_engine();

    constexpr size_t num_subgraphs = 6;
    constexpr size_t large_index = 2;
    std::vector<layout> layouts;
    for (size_t k = 0; k < num_subgraphs; ++k) {
        const int64_t batch = (k == large_index) ? 32 : 1;
        layouts.push_back(layout{{batch, 1, 4, 4}, data_types::f32, format::bfyx});
    }

    topology topology;
    for (size_t k = 0; k < num_subgraphs; ++k) {
        auto w_mem = engine.allocate_memory(layouts[k]);
        auto c_mem = engine.allocate_memory(layouts[k]);
        set_values(w_mem, std::vector<float>(layouts[k].count(), 2.f));
        set_values(c_mem, std::vector<float>(layouts[k].count(), 3.f));
        const auto id = std::to_string(k);
        topology.add(input_layout("input" + id, layouts[k]),
                     data("w" + id, w_mem),
                     data("c" + id, c_mem),
                     eltwise("e" + id, input_info("w" + id), input_info("c" + id), eltwise_mode::prod),
                     eltwise("out" + id, input_info("input" + id), input_info("e" + id), eltwise_mode::sum));
    }

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto probe_config = config.clone();
    probe_config.set_property(ov::intel_gpu::partial_build_program(true));
    auto probe_program = program::build_program(engine, topology, probe_config, false, false);

    const auto subgraphs = PropagateConstantsTestHelper::find_constant_subgraphs(*probe_program);
    ASSERT_EQ(subgraphs.size(), num_subgraphs);

    std::map<std::string, size_t> index_of;
    for (size_t i = 0; i < subgraphs.size(); ++i) {
        ASSERT_EQ(subgraphs[i].size(), 1);
        index_of.emplace(subgraphs[i].front()->id(), i);
    }
    for (size_t k = 0; k < num_subgraphs; ++k) {
        ASSERT_EQ(index_of.count("e" + std::to_string(k)), 1u) << "e" << k;
    }

    const auto batches = PropagateConstantsTestHelper::make_batches(subgraphs);

    // The contract documented on `make_batches`: a batch allocates no more than the largest subgraph does on its own.
    size_t largest = 0;
    for (const auto& subgraph : subgraphs) {
        largest = std::max(largest, PropagateConstantsTestHelper::allocation_size(subgraph).value_or(0));
    }
    ASSERT_GT(largest, 0u);

    // Coverage: contiguous, ordered, no gaps.
    ASSERT_FALSE(batches.empty());
    EXPECT_EQ(batches.front().first, 0u);
    EXPECT_EQ(batches.back().second, subgraphs.size());
    for (size_t i = 1; i < batches.size(); ++i) {
        EXPECT_EQ(batches[i - 1].second, batches[i].first) << "plan has a gap at batch " << i;
    }

    const auto batch_containing = [&](size_t idx) -> std::pair<size_t, size_t> {
        for (const auto& batch : batches) {
            if (batch.first <= idx && idx < batch.second) {
                return batch;
            }
        }
        ADD_FAILURE() << "subgraph index " << idx << " is not covered by the plan";
        return {0, 0};
    };

    // Property 1: the largest subgraph is never batched with anything else (it defines the peak on its own).
    const auto large_batch = batch_containing(index_of.at("e" + std::to_string(large_index)));
    EXPECT_EQ(large_batch.second - large_batch.first, 1u)
        << "the largest subgraph must run in its own batch";

    // Property 2: every batch stays within the largest subgraph's own footprint.
    for (const auto& batch : batches) {
        size_t bytes = 0;
        for (size_t i = batch.first; i < batch.second; ++i) {
            bytes += PropagateConstantsTestHelper::allocation_size(subgraphs[i]).value_or(0);
        }
        EXPECT_LE(bytes, largest) << "batch [" << batch.first << "," << batch.second << ") exceeds the largest subgraph";
    }

    // Property 3: batching actually happened (fewer batches than subgraphs, otherwise the optimization is lost).
    EXPECT_LT(batches.size(), num_subgraphs) << "every subgraph was run in its own batch";
}

// Verifies a folded TopK whose kernel uses internal (scratch) buffers: the indices of the 4 largest of 2048 values.
//
// Topology: data("values") --> arg_max_min("topk", max, k = 4) --> eltwise("out", sum with input)
TEST(propagate_constants, topk_with_internal_buffers) {
    auto& engine = get_test_engine();

    constexpr size_t n = 2048, k = 4;
    std::vector<float> values(n);
    for (size_t i = 0; i < n; ++i) {
        values[i] = static_cast<float>((i * 37) % n);
    }
    auto values_mem = engine.allocate_memory(layout{{1, 1, 1, n}, data_types::f32, format::bfyx});
    set_values(values_mem, values);
    const auto out_layout = layout{{1, 1, 1, k}, data_types::f32, format::bfyx};
    topology topology(input_layout("input", out_layout),
                      data("values", values_mem),
                      arg_max_min("topk", {input_info("values")}, ov::op::TopKMode::MAX, k, 3),
                      eltwise("out", input_info("input"), input_info("topk"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    ASSERT_TRUE(network.get_program()->get_node("topk").is_type<data>());

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return values[a] > values[b];
    });
    const std::vector<float> in_values = {100.f, 200.f, 300.f, 400.f};
    auto input = engine.allocate_memory(out_layout);
    set_values(input, in_values);
    network.set_input_data("input", input);
    auto out = get_output_values_to_float(network, network.execute().at("out"));
    ASSERT_EQ(out.size(), k);
    for (size_t i = 0; i < k; ++i) {
        ASSERT_FLOAT_EQ(out[i], in_values[i] + static_cast<float>(order[i])) << "i=" << i;
    }
}

// A constant that is itself the network output must bind its internal buffers before prepare_primitive() binds
// kernel arguments.
TEST(propagate_constants, direct_output_topk_with_internal_buffers) {
    auto& engine = get_test_engine();

    const auto input_layout = layout{{1, 1, 1, 2048}, data_types::f32, format::bfyx};
    std::vector<float> values(input_layout.count());
    std::iota(values.rbegin(), values.rend(), 1.f);
    auto weights = engine.allocate_memory(input_layout);
    set_values(weights, values);

    topology topology(data("values", weights), arg_max_min("topk", {input_info("values")}, ov::op::TopKMode::MAX, 8, 3));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto output = get_output_values_to_float(network, network.execute().at("topk"));
    ASSERT_EQ(output.size(), 8);
    for (size_t i = 0; i < output.size(); ++i) {
        ASSERT_FLOAT_EQ(output[i], static_cast<float>(i)) << "i=" << i;
    }
}

// Chunked-radix TopK uses three internal buffers with the same primitive user. A node must not reuse any of its own
// scratch buffers for another internal-buffer request.
TEST(propagate_constants, chunked_radix_topk_scratch_buffers_do_not_alias) {
    auto& engine = get_test_engine();

    constexpr size_t n = 32768;
    constexpr size_t k = 64;
    const auto values_layout = layout{{1, 1, 1, n}, data_types::f32, format::bfyx};
    const auto output_layout = layout{{1, 1, 1, k}, data_types::f32, format::bfyx};
    std::vector<float> values(n);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = 1000000.f - static_cast<float>(i);
    }
    auto weights = engine.allocate_memory(values_layout);
    set_values(weights, values);

    topology topology(data("values", weights),
                      input_layout("input", output_layout),
                      arg_max_min("topk", {input_info("values")}, ov::op::TopKMode::MAX, k, 3),
                      eltwise("out", input_info("input"), input_info("topk"), eltwise_mode::sum));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto input = engine.allocate_memory(output_layout);
    set_values(input, std::vector<float>(k, 0.f));
    network.set_input_data("input", input);
    auto output = get_output_values_to_float(network, network.execute().at("out"));
    ASSERT_EQ(output.size(), k);
    for (size_t i = 0; i < output.size(); ++i) {
        ASSERT_FLOAT_EQ(output[i], static_cast<float>(i)) << "i=" << i;
    }
}

// Independent scratch-holding instances in one connected constant subgraph execute on the same out-of-order queue,
// so an instance may not reuse the scratch buffers of a predecessor before the batch finishes.
TEST(propagate_constants, connected_topk_nodes_do_not_share_scratch_buffers) {
    auto& engine = get_test_engine();

    constexpr size_t n = 32768;
    constexpr size_t k = 64;
    const auto values_layout = layout{{1, 1, 1, n}, data_types::f32, format::bfyx};
    const auto output_layout = layout{{1, 1, 1, k}, data_types::f32, format::bfyx};
    std::vector<float> a_values(n), b_values(n);
    for (size_t i = 0; i < n; ++i) {
        a_values[i] = 1000000.f - static_cast<float>(i);
        b_values[i] = 1000000.f - static_cast<float>((i * 7919) % n);
    }
    auto a = engine.allocate_memory(values_layout);
    auto b = engine.allocate_memory(values_layout);
    set_values(a, a_values);
    set_values(b, b_values);

    topology topology(data("a", a),
                      data("b", b),
                      input_layout("input", output_layout),
                      arg_max_min("topk_a", {input_info("a")}, ov::op::TopKMode::MAX, k, 3),
                      arg_max_min("topk_b", {input_info("b")}, ov::op::TopKMode::MAX, k, 3),
                      eltwise("joined", input_info("topk_a"), input_info("topk_b"), eltwise_mode::sum),
                      eltwise("out", input_info("input"), input_info("joined"), eltwise_mode::sum));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto expected_indices = [&](const std::vector<float>& values) {
        std::vector<size_t> indices(values.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(), [&](size_t lhs, size_t rhs) {
            return values[lhs] > values[rhs];
        });
        indices.resize(k);
        return indices;
    };
    const auto a_indices = expected_indices(a_values);
    const auto b_indices = expected_indices(b_values);

    auto input = engine.allocate_memory(output_layout);
    set_values(input, std::vector<float>(k, 0.f));
    network.set_input_data("input", input);
    auto output = get_output_values_to_float(network, network.execute().at("out"));
    ASSERT_EQ(output.size(), k);
    for (size_t i = 0; i < output.size(); ++i) {
        ASSERT_FLOAT_EQ(output[i], static_cast<float>(a_indices[i] + b_indices[i])) << "i=" << i;
    }
}

// As above, with enough scratch-holding instances in one subgraph that the restriction set of the later ones grows past
// 64 ids, where memory_dependency_set turns into a bitmap and empties the vector the instance reads its restrictions
// from until it is materialized again.
//
// Topology: data("v<j>") --> arg_max_min("topk<j>") for j = 0..67, summed in a chain --> eltwise("out", sum with input)
TEST(propagate_constants, many_topk_nodes_in_one_subgraph_do_not_share_scratch_buffers) {
    auto& engine = get_test_engine();

    constexpr size_t count = 68;
    constexpr size_t n = 32768;
    constexpr size_t k = 64;
    const auto values_layout = layout{{1, 1, 1, n}, data_types::f32, format::bfyx};
    const auto output_layout = layout{{1, 1, 1, k}, data_types::f32, format::bfyx};

    topology topology(input_layout("input", output_layout));
    std::vector<float> expected(k, 0.f);
    for (size_t j = 0; j < count; ++j) {
        // A different permutation of distinct values for every TopK; the multiplier is odd, so coprime with n
        const size_t multiplier = 2 * j + 1;
        std::vector<float> values(n);
        for (size_t i = 0; i < n; ++i) {
            values[i] = 1000000.f - static_cast<float>((i * multiplier) % n);
        }
        std::vector<size_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(), [&](size_t lhs, size_t rhs) {
            return values[lhs] > values[rhs];
        });
        for (size_t i = 0; i < k; ++i) {
            expected[i] += static_cast<float>(indices[i]);
        }

        auto mem = engine.allocate_memory(values_layout);
        set_values(mem, values);
        const auto s = std::to_string(j);
        topology.add(data("v" + s, mem), arg_max_min("topk" + s, {input_info("v" + s)}, ov::op::TopKMode::MAX, k, 3));
        if (j > 0) {
            const auto previous = j == 1 ? std::string("topk0") : "sum" + std::to_string(j - 1);
            topology.add(eltwise("sum" + s, input_info(previous), input_info("topk" + s), eltwise_mode::sum));
        }
    }
    topology.add(eltwise("out", input_info("input"), input_info("sum" + std::to_string(count - 1)), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    auto input = engine.allocate_memory(output_layout);
    set_values(input, std::vector<float>(k, 0.f));
    network.set_input_data("input", input);
    auto output = get_output_values_to_float(network, network.execute().at("out"));
    ASSERT_EQ(output.size(), k);
    for (size_t i = 0; i < output.size(); ++i) {
        ASSERT_FLOAT_EQ(output[i], expected[i]) << "i=" << i;
    }
}

TEST(propagate_constants, shape_of_constant_tolerates_missing_detached_users) {
    auto& engine = get_test_engine();
    const auto tensor_layout = layout{{1, 3, 4, 4}, data_types::f32, format::bfyx};
    auto weights = engine.allocate_memory(tensor_layout);
    set_values(weights, std::vector<float>(tensor_layout.count(), 1.f));

    topology topology(input_layout("input", tensor_layout),
                      data("weights", weights),
                      shape_of("shape", input_info("weights"), data_types::i32),
                      reorder("shape_i32", input_info("shape"), format::bfyx, data_types::i32),
                      eltwise("out", input_info("input"), input_info("shape_i32"), eltwise_mode::sum));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    auto input = engine.allocate_memory(tensor_layout);
    set_values(input, std::vector<float>(tensor_layout.count(), 1.f));
    network.set_input_data("input", input);
    auto output = get_output_values_to_float(network, network.execute().at("out"));
    ASSERT_EQ(output.size(), tensor_layout.count());
    const std::vector<float> shape{1.f, 3.f, 4.f, 4.f};
    for (size_t i = 0; i < output.size(); ++i) {
        ASSERT_FLOAT_EQ(output[i], 1.f + shape[i % shape.size()]) << "i=" << i;
    }
}

TEST(propagate_constants, detached_internal_buffers_are_released_after_batch) {
    auto& engine = get_test_engine();

    constexpr size_t n = 32768;
    constexpr size_t k = 64;
    const auto input_layout = layout{{1, 1, 1, n}, data_types::f32, format::bfyx};
    std::vector<float> values(n);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = 1000000.f - static_cast<float>(i);
    }
    auto weights = engine.allocate_memory(input_layout);
    set_values(weights, values);

    topology topology(data("values", weights), arg_max_min("topk", {input_info("values")}, ov::op::TopKMode::MAX, k, 3));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(false));
    auto main_program = program::build_program(engine, topology, config, false, true);
    program_wrapper::apply_opt_pass<compile_graph>(*main_program);
    auto subgraphs = PropagateConstantsTestHelper::find_constant_subgraphs(*main_program);
    ASSERT_EQ(subgraphs.size(), 1);

    auto context_config = config.clone();
    context_config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{}));
    auto context = program::build_program(engine, cldnn::topology(), context_config, main_program->get_task_executor(), true);
    PropagateConstantsTestHelper::build_kernels(subgraphs, context->get_kernels_cache());
    auto net = network::allocate_network(engine, context, true, true);

    const auto memory_in_use = [&engine] {
        const auto stats = engine.get_memory_statistics();
        return std::accumulate(stats.begin(), stats.end(), uint64_t{0}, [](uint64_t total, const auto& stat) {
            return total + stat.second;
        });
    };
    const auto memory_before = memory_in_use();
    auto outputs = PropagateConstantsTestHelper::execute_subgraphs(*net, {&main_program->get_node("values")}, subgraphs, 0, subgraphs.size());
    ASSERT_EQ(outputs.size(), 1);
    {
        mem_lock<float, mem_lock_type::read> output(outputs.front().second, net->get_stream());
        for (size_t i = 0; i < k; ++i) {
            ASSERT_FLOAT_EQ(output[i], static_cast<float>(i)) << "i=" << i;
        }
    }
    outputs.clear();
    EXPECT_EQ(memory_in_use(), memory_before);
}

// Verifies that a CPU implementation in a constant subgraph reads its input only after the GPU kernel computing it is done,
// on an out-of-order queue.
//
// Topology: data("a") + data("b") --> 8 x eltwise("sum<i>", + data("b"), GPU) --> activation("relu", CPU)
//           --> eltwise("out", sum with input). The GPU chain is long enough that a CPU read without a wait sees zeros.
TEST(propagate_constants, cpu_impl_reads_gpu_constant_on_out_of_order_queue) {
    auto& engine = get_test_engine();

    constexpr size_t steps = 8;
    const auto l = layout{{1, 64, 512, 512}, data_types::f32, format::bfyx};
    const size_t n = l.count();
    std::vector<float> a_values(n), b_values(n);
    for (size_t i = 0; i < n; ++i) {
        a_values[i] = static_cast<float>(i % 101);
        b_values[i] = 1.f + static_cast<float>(i % 7);
    }
    auto a = engine.allocate_memory(l);
    auto b = engine.allocate_memory(l);
    set_values(a, a_values);
    set_values(b, b_values);
    topology topology(input_layout("input", l),
                      data("a", a),
                      data("b", b),
                      eltwise("sum0", input_info("a"), input_info("b"), eltwise_mode::sum));
    for (size_t i = 1; i < steps; ++i) {
        topology.add(eltwise("sum" + std::to_string(i), input_info("sum" + std::to_string(i - 1)), input_info("b"), eltwise_mode::sum));
    }
    topology.add(activation("relu", input_info("sum" + std::to_string(steps - 1)), activation_func::relu),
                 eltwise("out", input_info("input"), input_info("relu"), eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_user_property(ov::intel_gpu::use_onednn(false));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"relu", {format::bfyx, "", impl_types::cpu}}}));
    network network(engine, topology, config);
    if (network.get_stream().get_queue_type() != QueueTypes::out_of_order) {
        GTEST_SKIP() << "The queue is not out of order";
    }
    ASSERT_TRUE(network.get_program()->get_node("relu").is_type<data>());

    auto input = engine.allocate_memory(l);
    set_values(input, std::vector<float>(n, 0.f));
    network.set_input_data("input", input);
    auto out = get_output_values_to_float(network, network.execute().at("out"));
    ASSERT_EQ(out.size(), n);
    for (size_t i = 0; i < n; ++i) {
        ASSERT_FLOAT_EQ(out[i], a_values[i] + static_cast<float>(steps) * b_values[i]) << "i=" << i;
    }
}
