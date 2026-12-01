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

// ---------------------------------------------------------------------------------------------------------------------------------
// C2 / C4 helpers: dynamic ScatterUpdate / ScatterNDUpdate
// ---------------------------------------------------------------------------------------------------------------------------------
namespace {
enum class SK { su, nd };
constexpr int64_t kCols = 16;

const char* sk_name(SK k) {
    return k == SK::su ? "ScatterUpdate" : "ScatterNDUpdate";
}

layout dyn_l(std::initializer_list<int64_t> d, data_types dt = data_types::f32) {
    return layout{ov::PartialShape(std::vector<ov::Dimension>(d.begin(), d.end())), dt, format::bfyx};
}

ExecutionConfig scatter_cfg(engine& eng) {
    ExecutionConfig cfg = mo_cfg(eng);
    cfg.set_property(ov::intel_gpu::enable_scatter_inplace_nocopy(true));
    return cfg;
}

// in -> abs(src) -> scatter(sc) -> [reorder(out) f32 same layout]
topology scatter_topology(SK k, bool out_reorder) {
    topology t;
    t.add(input_layout("in", dyn_l({-1, kCols})));
    t.add(input_layout("idx", k == SK::su ? dyn_l({-1}, data_types::i32) : dyn_l({-1, 1}, data_types::i32)));
    t.add(input_layout("upd", dyn_l({-1, kCols})));
    t.add(activation("src", input_info("in"), activation_func::abs));
    if (k == SK::su) {
        t.add(scatter_update("sc", input_info("src"), input_info("idx"), input_info("upd"), 0));
    } else {
        t.add(scatter_nd_update("sc", input_info("src"), input_info("idx"), input_info("upd"), 2));
    }
    if (out_reorder) {
        t.add(reorder("out", input_info("sc"), format::bfyx, data_types::f32));
    } else {
        t.add(reorder("out16", input_info("sc"), format::bfyx, data_types::f16));
    }
    return t;
}

struct SData {
    std::vector<float> in, upd;
    std::vector<int32_t> idx;
    int64_t rows, n;
    std::vector<float> ref;
};

SData make_sdata(int64_t rows, int64_t n, int seed) {
    SData d;
    d.rows = rows;
    d.n = n;
    d.in.resize(static_cast<size_t>(rows * kCols));
    for (size_t i = 0; i < d.in.size(); ++i) {
        d.in[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 3) % 11) - 5);
    }
    d.upd.resize(static_cast<size_t>(n * kCols));
    for (size_t i = 0; i < d.upd.size(); ++i) {
        d.upd[i] = static_cast<float>(static_cast<int>((i * 5 + seed) % 13) + 20);
    }
    for (int64_t i = 0; i < n; ++i) {
        d.idx.push_back(static_cast<int32_t>((i + seed) % rows));
    }
    d.ref = d.in;
    for (auto& v : d.ref) {
        v = std::fabs(v);
    }
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < kCols; ++j) {
            d.ref[static_cast<size_t>(d.idx[static_cast<size_t>(i)] * kCols + j)] = d.upd[static_cast<size_t>(i * kCols + j)];
        }
    }
    return d;
}

memory::ptr alloc_filled(engine& eng, stream& s, const layout& l, const std::vector<float>& v) {
    auto m = eng.allocate_memory(l);
    mem_lock<float> lock(m, s);
    for (size_t i = 0; i < v.size(); ++i) {
        lock[i] = v[i];
    }
    return m;
}

memory::ptr alloc_idx(engine& eng, stream& s, SK k, const std::vector<int32_t>& v) {
    auto m = eng.allocate_memory(k == SK::su ? layout{ov::PartialShape{static_cast<int64_t>(v.size())}, data_types::i32, format::bfyx}
                                             : layout{ov::PartialShape{static_cast<int64_t>(v.size()), 1}, data_types::i32, format::bfyx});
    mem_lock<int32_t> lock(m, s);
    for (size_t i = 0; i < v.size(); ++i) {
        lock[i] = v[i];
    }
    return m;
}

void feed(network& net, engine& eng, stream& s, SK k, const SData& d) {
    net.set_input_data("in", alloc_filled(eng, s, layout{ov::PartialShape{d.rows, kCols}, data_types::f32, format::bfyx}, d.in));
    net.set_input_data("idx", alloc_idx(eng, s, k, d.idx));
    net.set_input_data("upd", alloc_filled(eng, s, layout{ov::PartialShape{d.n, kCols}, data_types::f32, format::bfyx}, d.upd));
}

std::vector<float> read_f16(memory::ptr m, stream& s) {
    mem_lock<ov::float16, mem_lock_type::read> l(m, s);
    std::vector<float> r;
    for (size_t i = 0; i < l.size(); ++i) {
        r.push_back(static_cast<float>(l[i]));
    }
    return r;
}

std::vector<float> read_all(memory::ptr m, stream& s) {
    mem_lock<float, mem_lock_type::read> l(m, s);
    return std::vector<float>(l.begin(), l.end());
}

size_t executed_kernels(network& net, const std::string& id) {
    auto inst = net.get_primitive(id);
    const auto info = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params());
    const auto& e = info.get_entries();
    return e.empty() ? 0 : static_cast<size_t>(std::count(e.begin(), e.end(), ' ')) + 1;
}

class review_scatter : public ::testing::TestWithParam<SK> {};
INSTANTIATE_TEST_SUITE_P(uia_review,
                         review_scatter,
                         ::testing::Values(SK::su, SK::nd),
                         [](const ::testing::TestParamInfo<SK>& i) { return std::string(sk_name(i.param)); });
}  // namespace

// Sanity: with the real in-order queue the nocopy path is taken (otherwise the OOO test below proves nothing).
TEST_P(review_scatter, C2_sanity_inorder_queue_aliases_and_skips_copy) {
    auto& eng = get_test_engine();
    auto& s = get_test_stream();
    auto topo = scatter_topology(GetParam(), false);
    auto net_ptr = get_network(eng, topo, scatter_cfg(eng), get_test_stream_ptr(), false);
    auto& net = *net_ptr;
    ASSERT_EQ(net.get_program()->get_node("sc").get_port_binding(0).relation, alias_relation::overwrite_optional);
    for (int r = 0; r < 3; ++r) {
        const auto d = make_sdata(8, 3, r + 1);
        feed(net, eng, s, GetParam(), d);
        auto outs = net.execute();
        EXPECT_EQ(read_f16(outs.at("out16").get_memory(), s), d.ref);
        auto inst = net.get_primitive("sc");
        EXPECT_TRUE(eng.is_the_same_buffer(inst->dep_memory(0), inst->output_memory(0)));
        EXPECT_TRUE(scatter_nocopy::skip_copy(*inst));
        EXPECT_EQ(executed_kernels(net, "sc"), 1u);
    }
}

// F3 (queue): wanted() additionally requires the real stream queue type to be in_order. The scenario "config in_order + external out-of-order queue" can no
// longer reach it: since UIA-0a-ii the ocl_stream constructor taking an external queue rejects the combination (sync method none). This test pins that
// guard; the queue check in wanted() is defense in depth and has no discriminating unit test (not covered).
TEST_P(review_scatter, C2_external_out_of_order_stream_with_in_order_config_is_rejected_upstream) {
    auto& eng = get_test_engine();
    auto* ocl_eng = dynamic_cast<ocl::ocl_engine*>(&eng);
    if (!ocl_eng) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto cfg = scatter_cfg(eng);
    cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
    cl_int err = CL_SUCCESS;
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ocl_eng->get_cl_context().get(), ocl_eng->get_cl_device().get(), props, &err);
    ASSERT_EQ(err, CL_SUCCESS);
    EXPECT_ANY_THROW(eng.create_stream(cfg, q));
    clReleaseCommandQueue(q);
}

// F3 (same buffer): the copy stage may only be skipped while the output really is the dep(0) buffer. A state in which the contract wants the alias but the
// output was rebound elsewhere (white-box: set_output_memory on the instance) must keep the copy.
TEST_P(review_scatter, C2_skip_copy_requires_same_buffer) {
    auto& eng = get_test_engine();
    auto& s = get_test_stream();
    auto topo = scatter_topology(GetParam(), false);
    auto net_ptr = get_network(eng, topo, scatter_cfg(eng), get_test_stream_ptr(), false);
    auto& net = *net_ptr;
    const auto d = make_sdata(8, 3, 1);
    feed(net, eng, s, GetParam(), d);
    net.execute();
    auto inst = net.get_primitive("sc");
    ASSERT_TRUE(scatter_nocopy::wanted(*inst));
    ASSERT_TRUE(scatter_nocopy::skip_copy(*inst));
    auto fresh = eng.allocate_memory(inst->output_memory(0).get_layout());
    inst->set_output_memory(fresh, false, 0);
    EXPECT_TRUE(scatter_nocopy::wanted(*inst));
    EXPECT_FALSE(scatter_nocopy::skip_copy(*inst)) << "output is not the dep(0) buffer: the copy stage must not be skipped";
}

