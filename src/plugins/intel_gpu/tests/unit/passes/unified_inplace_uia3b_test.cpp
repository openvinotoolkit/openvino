// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-3b: storage_graph based class admission under memory_optimization_mode=unified_pool, C11 deferral, runtime_requirements_version 6.
//
//   V1  blob version 6, a v5 blob is rejected, roundtrip works
//   U1  unified_pool alone (the old P1 switches stay off, finalize forces them off) promotes a static in-place concat holder; outputs equal legacy
//   U2  legacy mode (default) is unchanged: nothing promoted without the old switch
//   U3  sum_root_pool_active is selected by the mode (unified) or by the old switch (legacy), not by anything else
//   C11a  static holder + dynamic reader: fb_needs_interval_protection on the storage class, in legacy mode too (unconditional); not promoted in unified
//   C11b  static holder + static reader: no bit
//   C11c  mul (onednn_mul edge) class: bit set (real graph, SKIP when the mul does not form)
//   P21   C-P2-1 lock: output view class of a pooled producer keeps the bidirectional restrictions with the nodes after the output in unified_pool
//   G1    the storage gate is the identity outside unified_pool
#include "test_utils.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "alias_analysis.h"
#include "class_level_memory_dependencies.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "primitive_inst.h"
#include "program_node.h"
#include "program_wrapper.h"

using namespace cldnn;
using namespace ::tests;

// On devices without supports_immad (e.g. UHD 770, no oneDNN) prepare_primitive_fusing keeps its legacy rule and fuses a single-user activation into
// the concatenation (the oneDNN-attribute path returns early). A concat with fused primitives is never an in-place concat, so the topologies of the
// tests below cannot form the in-place holder there: SKIP (counted as "not covered").
#define SKIP_IF_CONCAT_ACTIVATION_FUSED_LEGACY()                                                                                 \
    do {                                                                                                                         \
        if (!get_test_engine().get_device_info().supports_immad) {                                                               \
            GTEST_SKIP() << "legacy concat+activation fusion (no supports_immad) prevents the in-place concat premise (NOT covered)"; \
        }                                                                                                                        \
    } while (0)
using ov::intel_gpu::MemoryOptMode;

namespace {

layout f32_l(const ov::PartialShape& s = ov::PartialShape{1, 16, 32, 32}) {
    return layout{s, data_types::f32, format::bfyx};
}

ExecutionConfig cfg_of(engine& eng, MemoryOptMode mode, bool optimize = true, const std::vector<std::string>& outs = {}) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(optimize));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::memory_optimization_mode(mode));
    if (!outs.empty()) {
        config.set_property(ov::intel_gpu::custom_outputs(outs));
    }
    return config;
}

program::ptr make_hand(engine& eng, const topology& t, MemoryOptMode mode, const std::vector<std::string>& outs = {}) {
    auto prog = program::build_program(eng, t, cfg_of(eng, mode, false, outs), false, /*no_optimizations=*/true, false);
    for (auto* n : prog->get_processing_order()) {
        n->get_output_layouts(false);
        n->set_unique_id();
    }
    return prog;
}

void force_order(program& prog, const std::vector<primitive_id>& ids) {
    auto& po = prog.get_processing_order();
    for (size_t i = ids.size() - 1; i-- > 0;) {
        auto& node = prog.get_node(ids[i]);
        auto& next = prog.get_node(ids[i + 1]);
        po.erase(&node);
        po.insert(&next, &node);
    }
}

memory::ptr const_mem(engine& eng, size_t f, float v) {
    auto m = eng.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(f), 32, 32}, data_types::f16, format::bfyx});
    set_values(m, std::vector<ov::float16>(m->count(), ov::float16(v)));
    return m;
}

// in1 -> P1 (reorder f16) --+
//                           C (axis 1) -> A (relu) -> B (sum with const) -> out (reorder f32, network output)
// in2 -> P2 (reorder f16) --+
topology topo_chain(engine& eng) {
    topology t;
    t.add(input_layout("in1", f32_l()));
    t.add(input_layout("in2", f32_l()));
    t.add(reorder("P1", input_info("in1"), format::bfyx, data_types::f16));
    t.add(reorder("P2", input_info("in2"), format::bfyx, data_types::f16));
    t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
    t.add(activation("A", input_info("C"), activation_func::relu));
    t.add(cldnn::data("kb", const_mem(eng, 32, 1.f)));
    t.add(eltwise("B", {input_info("A"), input_info("kb")}, eltwise_mode::sum));
    t.add(reorder("out", input_info("B"), format::bfyx, data_types::f32));
    return t;
}

std::map<std::string, std::vector<float>> run_chain(network& net, engine& eng) {
    for (auto [name, seed] : {std::pair<std::string, int>{"in1", 1}, {"in2", 2}}) {
        auto m = eng.allocate_memory(f32_l());
        std::vector<float> v(m->count());
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<float>((static_cast<int>(i) * 5 + seed * 11) % 13) - 6.f;
        }
        set_values(m, v);
        net.set_input_data(name, m);
    }
    std::map<std::string, std::vector<float>> res;
    for (auto& o : net.execute()) {
        auto mem = o.second.get_memory();
        mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
        res[o.first] = std::vector<float>(lock.begin(), lock.end());
    }
    return res;
}

size_t count_roots(program& p) {
    size_t c = 0;
    for (auto* n : p.get_processing_order()) {
        c += n->is_pool_class_root() ? 1 : 0;
    }
    return c;
}

std::shared_ptr<ov::Model> make_relu_model() {
    auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 4});
    auto r = std::make_shared<ov::op::v0::Relu>(p);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(r)}, ov::ParameterVector{p});
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// V1
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b, BLOB_v6_version_gate_old_blob_rejected_and_roundtrip_works) {
    EXPECT_GE(ov::intel_gpu::CompiledModel::runtime_requirements_version, 6u);   // introduced at v6; later bumps keep the gate

    ov::Core core;
    auto compiled = core.compile_model(make_relu_model(), "GPU");
    std::stringstream blob_ss;
    compiled.export_model(blob_ss);
    const std::string blob = blob_ss.str();

    {
        std::stringstream in(blob);
        auto imported = core.import_model(in, "GPU");
        auto req = imported.create_infer_request();
        ov::Tensor t(ov::element::f32, ov::Shape{2, 4});
        const float v[8] = {-1.f, 2.f, -3.f, 4.f, -5.f, 6.f, -7.f, 8.f};
        std::memcpy(t.data(), v, sizeof(v));
        req.set_input_tensor(t);
        req.infer();
        auto o = req.get_output_tensor(0);
        for (size_t i = 0; i < 8; ++i) {
            EXPECT_EQ(o.data<float>()[i], std::max(v[i], 0.f)) << "@" << i;
        }
    }

    bool rejected = false;
    for (size_t off = 0; off + sizeof(uint32_t) <= std::min<size_t>(blob.size(), 512) && !rejected; ++off) {
        uint32_t val = 0;
        std::memcpy(&val, blob.data() + off, sizeof(uint32_t));
        if (val != ov::intel_gpu::CompiledModel::runtime_requirements_version) {
            continue;
        }
        std::string patched = blob;
        const uint32_t previous = ov::intel_gpu::CompiledModel::runtime_requirements_version - 1;
        std::memcpy(patched.data() + off, &previous, sizeof(uint32_t));
        std::stringstream in(patched);
        try {
            auto imp = core.import_model(in, "GPU");
            (void)imp;
        } catch (const std::exception& e) {
            const std::string what = e.what();
            rejected = what.find("incompatible") != std::string::npos || what.find("version") != std::string::npos;
        }
    }
    EXPECT_TRUE(rejected) << "the previous descriptor version must be rejected by the current runtime";
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// U1 / U2
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b, U1_unified_mode_alone_promotes_a_static_concat_holder_and_outputs_equal_legacy) {
    SKIP_IF_CONCAT_ACTIVATION_FUSED_LEGACY();
    auto& eng = get_test_engine();
    auto t_leg = topo_chain(eng);
    auto t_uni = topo_chain(eng);
    auto leg = get_network(eng, t_leg, cfg_of(eng, MemoryOptMode::legacy), get_test_stream_ptr(), false);
    auto uni = get_network(eng, t_uni, cfg_of(eng, MemoryOptMode::unified_pool), get_test_stream_ptr(), false);

    // U2: legacy keeps the holder outside the pool
    EXPECT_EQ(count_roots(*leg->get_program()), 0u);
    EXPECT_EQ(primitive_inst::allocation_route(leg->get_program()->get_node("C"), 0, true), primitive_inst::alloc_route::DIRECT);

    auto& prog = *uni->get_program();
    ASSERT_TRUE(prog.get_node("C").can_be_optimized());
    EXPECT_TRUE(prog.get_node("C").is_pool_class_root());
    EXPECT_EQ(primitive_inst::allocation_route(prog.get_node("C"), 0, true), primitive_inst::alloc_route::POOL_AS_ROOT);
    const uint32_t c_uid = static_cast<uint32_t>(prog.get_node("C").get_unique_id());
    for (auto id : {"P1", "P2"}) {
        EXPECT_EQ(prog.get_node(id).get_alias_pool_root_uid(), c_uid) << id;
        EXPECT_EQ(primitive_inst::allocation_route(prog.get_node(id), 0, true), primitive_inst::alloc_route::ZERO_ALLOC_MEMBER) << id;
    }
    EXPECT_EQ(count_roots(prog), 1u);

    const auto out_leg = run_chain(*leg, eng);
    const auto out_uni = run_chain(*uni, eng);
    ASSERT_FALSE(out_leg.empty());
    EXPECT_EQ(out_leg, out_uni);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// U3 / G1
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b, U3_sum_pool_predicate_follows_mode) {
    auto& eng = get_test_engine();
    {
        ExecutionConfig def = get_test_default_config(eng);   // the default mode is unified_pool
        EXPECT_TRUE(class_level::unified_pool_mode(def));
        ExecutionConfig plain = get_test_default_config(eng);
        plain.set_property(ov::intel_gpu::memory_optimization_mode(MemoryOptMode::legacy));
        EXPECT_FALSE(class_level::sum_pool_enabled(plain));
        EXPECT_FALSE(class_level::concat_pool_enabled(plain));
        EXPECT_FALSE(class_level::dynamic_concat_pool_enabled(plain));
        EXPECT_FALSE(class_level::unified_pool_mode(plain));
    }
    {
        ExecutionConfig uni = get_test_default_config(eng);
        uni.set_property(ov::intel_gpu::memory_optimization_mode(MemoryOptMode::unified_pool));
        EXPECT_TRUE(class_level::sum_pool_enabled(uni));
        EXPECT_TRUE(class_level::concat_pool_enabled(uni));
        EXPECT_TRUE(class_level::dynamic_concat_pool_enabled(uni));
        EXPECT_TRUE(class_level::unified_pool_mode(uni));
    }
}

TEST(unified_inplace_uia3b, G1_storage_gate_is_identity_outside_unified_pool) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", f32_l()));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(activation("O", input_info("P"), activation_func::abs));
    auto prog = make_hand(eng, t, MemoryOptMode::legacy, {"O"});
    EXPECT_EQ(class_level::unified_storage_gate(*prog, &prog->get_node("P"), 0), 0u);
    EXPECT_EQ(class_level::unified_storage_gate(*prog, nullptr, 0), 0u);
    auto prog_u = make_hand(eng, t, MemoryOptMode::unified_pool, {"O"});
    // unified_pool without a storage graph (hand graph): fail closed
    EXPECT_EQ(prog_u->get_storage_graph(), nullptr);
    EXPECT_EQ(class_level::unified_storage_gate(*prog_u, &prog_u->get_node("P"), 0), class_level::rj_storage_class);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// C11
// ---------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
topology holder_with_reader(bool dynamic_reader) {
    topology t;
    t.add(input_layout("in1", f32_l()));
    t.add(input_layout("in2", f32_l()));
    t.add(activation("P1", input_info("in1"), activation_func::relu));
    t.add(activation("P2", input_info("in2"), activation_func::abs));
    t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
    if (dynamic_reader) {
        t.add(input_layout("din", f32_l(ov::PartialShape{-1, 32, 32, 32})));
        t.add(eltwise("R", {input_info("C"), input_info("din")}, eltwise_mode::sum));
    } else {
        t.add(activation("R", input_info("C"), activation_func::relu));
    }
    return t;
}
}  // namespace

TEST(unified_inplace_uia3b, C11a_static_holder_with_dynamic_reader_carries_the_bit_outside_unified_active) {
    auto& eng = get_test_engine();
    for (auto mode : {MemoryOptMode::legacy, MemoryOptMode::unified_pool}) {
        SCOPED_TRACE(mode == MemoryOptMode::legacy ? "legacy" : "unified_pool");
        auto t = holder_with_reader(true);
        auto prog = program::build_program(eng, t, cfg_of(eng, mode));
        const auto* sg = prog->get_storage_graph();
        ASSERT_NE(sg, nullptr);
        ASSERT_TRUE(prog->get_node("R").is_dynamic());
        ASSERT_FALSE(prog->get_node("C").is_dynamic());
        if (!prog->get_node("C").can_be_optimized()) {
            GTEST_SKIP() << "the concat did not become in-place in this pipeline (not covered)";
        }
        const auto* c = sg->class_of(prog->get_node("C"), 0);
        ASSERT_NE(c, nullptr);
        ASSERT_EQ(c->root_node, &prog->get_node("C"));
        EXPECT_GE(c->members.size(), 3u) << "holder and both slots";
        if (mode == MemoryOptMode::legacy) {
            EXPECT_NE(c->fallback & fb_needs_interval_protection, 0u);
            EXPECT_EQ(c->get_placement(), placement::LEGACY);
        } else {
            // UIA-4 (C11): unified_active replaces the unconditional rejection; the class is judged by the interval pool
            EXPECT_EQ(c->fallback & fb_needs_interval_protection, 0u);
            EXPECT_EQ(c->get_placement(), placement::POOL);
        }
    }
}

TEST(unified_inplace_uia3b, C11b_static_holder_with_static_reader_has_no_bit) {
    auto& eng = get_test_engine();
    auto t = holder_with_reader(false);
    auto prog = program::build_program(eng, t, cfg_of(eng, MemoryOptMode::unified_pool));
    const auto* sg = prog->get_storage_graph();
    ASSERT_NE(sg, nullptr);
    if (!prog->get_node("C").can_be_optimized()) {
        GTEST_SKIP() << "the concat did not become in-place in this pipeline (not covered)";
    }
    const auto* c = sg->class_of(prog->get_node("C"), 0);
    ASSERT_NE(c, nullptr);
    ASSERT_GE(c->members.size(), 3u);
    EXPECT_EQ(c->fallback & fb_needs_interval_protection, 0u);
    EXPECT_TRUE(prog->get_node("C").is_pool_class_root()) << "the same graph without the dynamic reader is admitted";
}

TEST(unified_inplace_uia3b, C11a_pipeline_unified_mode_does_not_promote_a_holder_with_a_dynamic_reader) {
    auto& eng = get_test_engine();
    auto t = holder_with_reader(true);
    auto cfg = cfg_of(eng, MemoryOptMode::unified_pool);
    auto prog = program::build_program(eng, t, cfg);
    auto& C = prog->get_node("C");
    if (!C.can_be_optimized()) {
        GTEST_SKIP() << "the concat did not become in-place in this pipeline (not covered)";
    }
    EXPECT_FALSE(C.is_pool_class_root());
    EXPECT_NE(primitive_inst::allocation_route(C, 0, true), primitive_inst::alloc_route::POOL_AS_ROOT);
}

TEST(unified_inplace_uia3b, C11c_class_with_a_mul_edge_carries_the_bit) {
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "no oneDNN device (not covered)";
    }
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 64}, data_types::f16, format::bfyx}));
    t.add(input_layout("other", layout{ov::PartialShape{-1, 64}, data_types::f16, format::bfyx}));
    auto w = eng.allocate_memory(layout{ov::PartialShape{64, 64}, data_types::f16, format::bfyx});
    set_values(w, std::vector<ov::float16>(w->count(), ov::float16(0.01f)));
    t.add(cldnn::data("w", w));
    t.add(fully_connected("fc", input_info("in"), "w", "", 2));
    t.add(eltwise("mul", {input_info("fc"), input_info("other")}, eltwise_mode::prod));
    t.add(reorder("out", input_info("mul"), format::bfyx, data_types::f32));
    auto cfg = cfg_of(eng, MemoryOptMode::legacy);
    auto prog = program::build_program(eng, t, cfg);
    const auto* sg = prog->get_storage_graph();
    if (sg == nullptr) {
        GTEST_SKIP() << "no storage graph (not covered)";
    }
    bool seen_mul = false;
    for (const auto& e : sg->edges()) {
        if (e.origin != edge_origin::onednn_mul) {
            continue;
        }
        seen_mul = true;
        const auto* c = sg->class_of(*e.member_node, e.member_port);
        ASSERT_NE(c, nullptr);
        EXPECT_NE(c->fallback & fb_needs_interval_protection, 0u);
        EXPECT_EQ(c->get_placement(), placement::LEGACY);
    }
    if (!seen_mul) {
        GTEST_SKIP() << "binary_mul_inplace did not form in this pipeline (not covered)";
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// P21: C-P2-1 lock in unified_pool
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b, P21_output_view_class_stays_bidirectionally_restricted_with_later_nodes_in_unified_pool) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", f32_l()));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(reorder("R", input_info("P"), format::bfyx, data_types::f32));
    t.add(input_layout("in2", f32_l()));
    t.add(activation("Z", input_info("in2"), activation_func::relu));
    t.add(activation("Y", input_info("Z"), activation_func::abs));
    auto prog = make_hand(eng, t, MemoryOptMode::unified_pool, {"R", "Y"});
    prog->get_node("R").can_be_optimized(true);
    ASSERT_TRUE(prog->get_node("R").is_output());
    force_order(*prog, {"in", "P", "R", "in2", "Z", "Y"});
    program_wrapper::prepare_memory_dependencies(*prog);
    ASSERT_NE(prog->get_alias_analysis(), nullptr);
    auto contains = [](const program_node& n, const program_node& other) {
        const auto& r = n.get_memory_dependencies();
        return std::find(r.begin(), r.end(), static_cast<uint32_t>(other.get_unique_id())) != r.end();
    };
    auto& P = prog->get_node("P");
    EXPECT_FALSE(P.is_pool_class_root());
    size_t checked = 0;
    for (const char* id : {"Z", "Y"}) {
        auto& X = prog->get_node(id);
        EXPECT_TRUE(contains(P, X)) << "producer must restrict " << id;
        EXPECT_TRUE(contains(X, P)) << id << " must restrict the producer";
        ++checked;
    }
    EXPECT_EQ(checked, 2u);
}
