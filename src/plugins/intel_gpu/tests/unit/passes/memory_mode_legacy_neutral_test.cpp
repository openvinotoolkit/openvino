// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// memory_optimization_mode=legacy (explicitly selected; unified_pool is the default) must leave the in-place memory management exactly as it was before the mode existed: no alias
// engine, no class flags, no in-place conflict resolution, restrictions and allocation routes of the base.
//
// In-binary checks (memory_mode_legacy_neutral.*): the default mode is unified_pool, the explicit legacy configuration builds no alias engine, every route equals
// the pre-mode predicate (`!can_share_buffer || can_be_optimized || is_output` -> DIRECT, else LEGACY_POOL) and no class flag is set.

#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "program_node.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

layout in_l(int64_t f = 16) {
    return layout{ov::PartialShape{1, f, 32, 32}, data_types::f32, format::bfyx};
}

memory::ptr const_f16(engine& eng, int64_t f, float v) {
    auto m = eng.allocate_memory(layout{ov::PartialShape{1, f, 32, 32}, data_types::f16, format::bfyx});
    set_values(m, std::vector<ov::float16>(m->count(), ov::float16(v)));
    return m;
}

topology static_concat_topology(engine& eng) {
    topology t;
    t.add(input_layout("in1", in_l()));
    t.add(input_layout("in2", in_l()));
    t.add(reorder("pred1", input_info("in1"), format::bfyx, data_types::f16));
    t.add(reorder("pred2", input_info("in2"), format::bfyx, data_types::f16));
    t.add(concatenation("C", {input_info("pred1"), input_info("pred2")}, 1));
    t.add(activation("A", input_info("C"), activation_func::relu));
    t.add(cldnn::data("kb", const_f16(eng, 32, 1.f)));
    t.add(eltwise("B", {input_info("A"), input_info("kb")}, eltwise_mode::sum));
    t.add(reorder("out", input_info("B"), format::bfyx, data_types::f32));
    return t;
}

topology dynamic_concat_topology() {
    const layout dyn{ov::PartialShape{-1, 16, 32, 32}, data_types::f32, format::bfyx};
    topology t;
    t.add(input_layout("in1", dyn));
    t.add(input_layout("in2", dyn));
    t.add(reorder("pred1", input_info("in1"), format::bfyx, data_types::f16));
    t.add(reorder("pred2", input_info("in2"), format::bfyx, data_types::f16));
    t.add(concatenation("C", {input_info("pred1"), input_info("pred2")}, 1));
    t.add(activation("A", input_info("C"), activation_func::relu));
    t.add(reorder("out", input_info("A"), format::bfyx, data_types::f32));
    return t;
}

// two chained FC with an eltwise sum: the oneDNN in-place sum candidate (formed only with oneDNN on a device with immad)
topology fc_sum_topology(engine& eng) {
    auto weights = [&](int seed) {
        auto w = eng.allocate_memory(layout{ov::PartialShape{16, 16}, data_types::f16, format::bfyx});
        std::vector<ov::float16> v(w->count());
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = ov::float16(static_cast<float>((i * (3 + seed)) % 7) * 0.03125f - 0.0625f);
        }
        set_values(w, v);
        return w;
    };
    const layout l{ov::PartialShape{32, 16}, data_types::f16, format::bfyx};
    topology t;
    t.add(input_layout("x", l));
    t.add(cldnn::data("w1", weights(0)));
    t.add(cldnn::data("w2", weights(1)));
    t.add(cldnn::data("w3", weights(2)));
    t.add(fully_connected("P", input_info("x"), "w1"));
    t.add(fully_connected("W", input_info("P"), "w2"));
    t.add(eltwise("S", {input_info("W"), input_info("P")}, eltwise_mode::sum));
    t.add(fully_connected("Z", input_info("S"), "w3"));
    t.add(reorder("out", input_info("Z"), format::bfyx, data_types::f32));
    return t;
}

ov::intel_gpu::ImplForcingMap fc_sum_forced() {
    return {{"P", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}},
            {"W", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn}},
            {"Z", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}}};
}

ExecutionConfig base_cfg(engine& eng, const ov::intel_gpu::ImplForcingMap& forced = {}) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    if (!forced.empty()) {
        config.set_property(ov::intel_gpu::force_implementations(forced));
    }
    return config;
}

void check_neutral(const std::string& name, engine& eng, const std::function<topology()>& make_topology, const ov::intel_gpu::ImplForcingMap& forced = {}) {
    auto t_legacy = make_topology();
    auto cfg_legacy = base_cfg(eng, forced);
    cfg_legacy.set_property(ov::intel_gpu::memory_optimization_mode(ov::intel_gpu::MemoryOptMode::legacy));
    auto p_legacy = program::build_program(eng, t_legacy, cfg_legacy, false, false);
    ASSERT_EQ(p_legacy->get_config().get_memory_optimization_mode(), ov::intel_gpu::MemoryOptMode::legacy) << name;
    EXPECT_EQ(p_legacy->get_alias_analysis(), nullptr) << name << ": legacy does not build the alias engine";
    for (auto* n : p_legacy->get_processing_order()) {
        EXPECT_FALSE(n->is_pool_class_root()) << name << " " << n->id();
        EXPECT_FALSE(n->has_alias_pool_root()) << name << " " << n->id();
        const bool legacy_direct = !n->can_share_buffer() || n->can_be_optimized() || n->is_output();
        for (size_t port = 0; port < n->get_outputs_count(); ++port) {
            EXPECT_EQ(primitive_inst::allocation_route(*n, port, n->can_be_optimized()),
                      legacy_direct ? primitive_inst::alloc_route::DIRECT : primitive_inst::alloc_route::LEGACY_POOL)
                << name << " " << n->id() << " port " << port;
        }
    }
}

}  // namespace

TEST(memory_mode_legacy_neutral, static_in_place_concat) {
    auto& eng = get_test_engine();
    check_neutral("static_concat", eng, [&]() { return static_concat_topology(eng); });
}

TEST(memory_mode_legacy_neutral, dynamic_in_place_concat) {
    auto& eng = get_test_engine();
    check_neutral("dynamic_concat", eng, []() { return dynamic_concat_topology(); });
}

TEST(memory_mode_legacy_neutral, onednn_sum_chain) {
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN (immad) is not available on this device: the in-place sum cannot form (not covered)";
    }
    check_neutral("fc_sum_chain", eng, [&]() { return fc_sum_topology(eng); }, fc_sum_forced());
}

// unified_pool is the opposite of the above: the alias engine exists and the class flags are set for the in-place concat holder
TEST(memory_mode_legacy_neutral, unified_pool_builds_the_engine) {
    auto& eng = get_test_engine();
    auto t = static_concat_topology(eng);
    auto cfg = base_cfg(eng);
    cfg.set_property(ov::intel_gpu::memory_optimization_mode(ov::intel_gpu::MemoryOptMode::unified_pool));
    auto prog = program::build_program(eng, t, cfg, false, false);
    ASSERT_NE(prog->get_alias_analysis(), nullptr);
    if (!prog->get_node("C").can_be_optimized()) {
        GTEST_SKIP() << "the concat is not in place in this pipeline (not covered)";
    }
    EXPECT_TRUE(prog->get_node("C").is_pool_class_root());
}

// The default mode is unified_pool: a configuration that does not set the option builds the alias engine.
TEST(memory_mode_legacy_neutral, default_mode_is_unified_pool) {
    auto& eng = get_test_engine();
    auto t = static_concat_topology(eng);
    auto prog = program::build_program(eng, t, base_cfg(eng), false, false);
    EXPECT_EQ(prog->get_config().get_memory_optimization_mode(), ov::intel_gpu::MemoryOptMode::unified_pool);
    EXPECT_NE(prog->get_alias_analysis(), nullptr);
}
