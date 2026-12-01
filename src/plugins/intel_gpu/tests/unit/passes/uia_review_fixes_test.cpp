// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA review fixes:
//   C1 (F2): G-R3 protects only the output ports that really are network outputs (per-port mask).
//   C2 (F3): scatter nocopy follows the real stream queue type and only skips the copy stage while the output really is the dep(0) buffer.
//   C3 (F8): import of a unified_pool blob throws when the rebuilt storage graph is not unified_active (guard in plugin/graph.cpp; the valid
//            import path is covered by unified_inplace_uia4.N20_*; the failing path cannot be forced from a unit test: not covered).
//   C4 (F1) / C5 (F4): DISABLED characterisation tests (no fix in src).

#include "test_utils.h"

#include <cmath>
#include <iostream>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/primitives/pooling.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/scatter_nd_update.hpp"
#include "intel_gpu/primitives/scatter_update.hpp"
#include "intel_gpu/primitives/selective_ssm.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "inplace_proposal_guard.h"
#include "primitive_inst.h"
#include "program_node.h"
#include "runtime/ocl/ocl_engine.hpp"
#include "runtime/ocl/ocl_stream.hpp"
#include "scatter_update_inst.h"

#include "openvino/op/topk.hpp"

using namespace cldnn;
using namespace ::tests;

namespace {

// ---------------------------------------------------------------------------------------------------------------------------------
// C1
// ---------------------------------------------------------------------------------------------------------------------------------
ExecutionConfig mo_cfg(engine& eng) {
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    return cfg;
}

topology arg_max_port1_result_topology(engine& eng) {
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    topology t;
    t.add(input_layout("input", {data_types::f32, format::bfyx, {2, 4, 2, 2}}));
    t.add(cldnn::data("const", {top_k_input}));
    auto arg = arg_max_min("arg_max", {input_info("input"), input_info("const")}, ov::op::TopKMode::MAX, 2, 0, ov::op::TopKSortType::SORT_VALUES, false, false,
                           data_types::f32, 2);
    arg.output_paddings = {padding(), padding()};
    arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(arg);
    t.add(reorder("R1", input_info("arg_max", 1), format::bfyx, data_types::f32));
    return t;
}

}  // namespace

// G-R3 must protect the output PORT, not port 0 of any node that has an output port. Only port 1 of arg_max is a Result.
TEST(uia_review_c1_f2, GR3_protects_only_the_output_port) {
    auto& eng = get_test_engine();
    network net(eng, arg_max_port1_result_topology(eng), mo_cfg(eng));
    auto prog = net.get_program();
    const auto& am = prog->get_node("arg_max");
    const auto& in = prog->get_node("input");
    ASSERT_TRUE(am.is_output());
    ASSERT_FALSE(am.is_output_port(0));
    ASSERT_TRUE(am.is_output_port(1));

    using P = inplace_proposal_guard;
    // port 0 is not a network output: the output-port rules do not apply (before the fix every port 0 of an output node was rejected here)
    EXPECT_TRUE(P::can_propose_alias(am, 0, in, 0, alias_relation::slice_write));
    EXPECT_TRUE(P::can_propose_alias(am, 0, in, 0, alias_relation::overwrite_mandatory));
    EXPECT_TRUE(P::can_propose_alias(am, 0, in, 0, alias_relation::view));
    // port 1 is the Result: a writer or a non-zero-offset / un-chained view is rejected
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::slice_write));
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::overwrite_mandatory));
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::view));
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::overwrite_optional));
}

// single-output output node (mask populated through set_output): port 0 stays protected
TEST(uia_review_c1_f2, GR3_single_output_node_port0_is_protected) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("input", {data_types::f32, format::bfyx, {1, 2, 2, 2}}));
    t.add(activation("a", input_info("input"), activation_func::relu));
    t.add(activation("res", input_info("a"), activation_func::abs));
    network net(eng, t, mo_cfg(eng));
    auto prog = net.get_program();
    const auto& res = prog->get_node("res");
    ASSERT_TRUE(res.is_output());
    EXPECT_TRUE(res.is_output_port(0));
    EXPECT_FALSE(inplace_proposal_guard::can_propose_alias(res, 0, prog->get_node("a"), 0, alias_relation::slice_write));
    EXPECT_FALSE(inplace_proposal_guard::can_propose_alias(res, 0, prog->get_node("a"), 0, alias_relation::overwrite_mandatory));
}

