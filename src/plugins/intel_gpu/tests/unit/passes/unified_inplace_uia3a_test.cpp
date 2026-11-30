// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-3a-i: multi-output program and plugin endpoints (MO-a / MO-b / MO-c / MO-g), `memory_optimization_mode` and runtime_requirements_version 5.
//
// The multi-output producer is arg_max_min with two outputs (port 0 values, port 1 indices): a pseudo custom operator, no model environment needed.
//   R1  both ports feed a Result reorder: outputs are correct (and, after the fix, both reorders are removed through the port-aware guard, MO-a).
//   R3  only port 1 feeds a Result: after extract the network must return the data of port 1 under the Result name (MO-g, MO-b).
//   R4  an external buffer bound to the endpoint of port 1 receives port 1 data and port 0 is not clobbered (MO-d).
// Reference for every comparison is the same topology with optimize_data=false (all reorders stay, nothing is extracted).

#include "test_utils.h"

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/topk.hpp"
#include <cstdlib>
#include <cstring>

#include "program_node.h"
#include "primitive_inst.h"
#include "intel_gpu/plugin/compiled_model.hpp"

#include "openvino/runtime/core.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/core/model.hpp"

#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::MemoryOptMode;

namespace {

const layout in_layout() {
    return {data_types::f32, format::bfyx, {2, 4, 2, 2}};
}

std::vector<float> make_input(float shift) {
    std::vector<float> v(2 * 4 * 2 * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = 0.1f * static_cast<float>((i * 7) % 23) + shift;
    }
    return v;
}

// `r0` / `r1`: a Result reorder behind port 0 / port 1.
topology make_topology(bool r0, bool r1) {
    auto& eng = get_test_engine();
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    topology t;
    t.add(input_layout("input", in_layout()));
    t.add(cldnn::data("const", {top_k_input}));
    auto arg = arg_max_min("arg_max", {input_info("input"), input_info("const")}, ov::op::TopKMode::MAX, 2, 0, ov::op::TopKSortType::SORT_VALUES, false, false,
                           data_types::f32, 2);
    arg.output_paddings = {padding(), padding()};
    arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(arg);
    if (r0) {
        t.add(reorder("R0", input_info("arg_max", 0), format::bfyx, data_types::f32));
    }
    if (r1) {
        t.add(reorder("R1", input_info("arg_max", 1), format::bfyx, data_types::f32));
    }
    return t;
}

ExecutionConfig make_cfg(bool optimize, QueueTypes q = QueueTypes::in_order) {
    auto& eng = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::optimize_data(optimize));
    if (q == QueueTypes::out_of_order) {
        cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
    }
    cfg.set_property(ov::intel_gpu::queue_type(q));
    return cfg;
}

std::vector<float> to_vec(memory::ptr m) {
    cldnn::mem_lock<float, mem_lock_type::read> p(m, get_test_stream());
    return std::vector<float>(p.begin(), p.end());
}

using results = std::map<std::string, std::vector<float>>;

results run_once(network& net, float shift) {
    auto& eng = get_test_engine();
    auto in = eng.allocate_memory(in_layout());
    set_values(in, make_input(shift));
    net.set_input_data("input", in);
    auto outs = net.execute();
    results r;
    for (auto& kv : outs) {
        r[kv.first] = to_vec(kv.second.get_memory());
    }
    return r;
}

void expect_same(const results& got, const results& ref) {
    ASSERT_EQ(got.size(), ref.size());
    for (const auto& kv : ref) {
        auto it = got.find(kv.first);
        ASSERT_NE(it, got.end()) << "missing output " << kv.first;
        ASSERT_EQ(it->second.size(), kv.second.size()) << kv.first;
        for (size_t i = 0; i < kv.second.size(); ++i) {
            ASSERT_EQ(it->second[i], kv.second[i]) << kv.first << " @" << i;
        }
    }
}

}  // namespace

// R1: both ports to a Result. The values must match the unoptimized reference; with the port-aware guard (MO-a) both output reorders are removed.
TEST(unified_inplace_uia3a, MO_R1_both_ports_to_result_match_reference_and_reorders_are_removed) {
    auto& eng = get_test_engine();
    network ref_net(eng, make_topology(true, true), make_cfg(false));
    const auto ref = run_once(ref_net, 0.f);
    ASSERT_EQ(ref.count("R0"), 1u);
    ASSERT_EQ(ref.count("R1"), 1u);

    network net(eng, make_topology(true, true), make_cfg(true));
    ASSERT_NE(net.get_program(), nullptr);
    EXPECT_FALSE(net.get_program()->has_node("R0")) << "port-aware guard: each port of arg_max has exactly one reader";
    EXPECT_FALSE(net.get_program()->has_node("R1"));
    const auto ids = net.get_output_ids();
    EXPECT_NE(std::find(ids.begin(), ids.end(), "R0"), ids.end());
    EXPECT_NE(std::find(ids.begin(), ids.end(), "R1"), ids.end());
    expect_same(run_once(net, 0.f), ref);
    expect_same(run_once(net, 1.5f), run_once(ref_net, 1.5f));
}

// R3: only port 1 feeds a Result (MO-g): the returned data under "R1" must be the data of port 1, not of port 0.
TEST(unified_inplace_uia3a, MO_R3_only_port1_result_returns_port1_data) {
    auto& eng = get_test_engine();
    network ref_net(eng, make_topology(false, true), make_cfg(false));
    const auto ref = run_once(ref_net, 0.f);
    ASSERT_EQ(ref.count("R1"), 1u);

    network net(eng, make_topology(false, true), make_cfg(true));
    const auto ids = net.get_output_ids();
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(ids[0], "R1");
    expect_same(run_once(net, 0.f), ref);
    expect_same(run_once(net, 2.0f), run_once(ref_net, 2.0f));
}

// R3 in the opposite direction: only port 0 feeds a Result. The old single-output rename path must keep working for port 0.
TEST(unified_inplace_uia3a, MO_R3b_only_port0_result_returns_port0_data) {
    auto& eng = get_test_engine();
    network ref_net(eng, make_topology(true, false), make_cfg(false));
    const auto ref = run_once(ref_net, 0.f);
    network net(eng, make_topology(true, false), make_cfg(true));
    expect_same(run_once(net, 0.f), ref);
}

// R4: an external buffer bound to the endpoint of port 1 receives the port-1 data (MO-d); port 0 data stays intact.
TEST(unified_inplace_uia3a, MO_R4_set_output_memory_on_port1_endpoint) {
    auto& eng = get_test_engine();
    network ref_net(eng, make_topology(true, true), make_cfg(false));
    network net(eng, make_topology(true, true), make_cfg(true));

    for (float shift : {0.f, 3.f}) {
        const auto ref = run_once(ref_net, shift);
        auto ext = eng.allocate_memory(in_layout());
        net.set_output_memory("R1", ext, false);
        auto got = run_once(net, shift);
        expect_same(got, ref);
        EXPECT_EQ(to_vec(ext), ref.at("R1")) << "the buffer bound to the port-1 endpoint holds port-1 data";
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Endpoint table, per-port output mask, serialization (blob v5), custom outputs "<id>.<port>".
// ---------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
const output_endpoint* find_ep(const std::vector<output_endpoint>& eps, const std::string& id) {
    for (const auto& e : eps) {
        if (e.endpoint_id == id) {
            return &e;
        }
    }
    return nullptr;
}
}  // namespace

// Single-output producer: the legacy rename path is unchanged and the endpoint is {R, R, 0}.
TEST(unified_inplace_uia3a, EP_single_output_producer_keeps_rename_path) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("input", in_layout()));
    t.add(activation("act", input_info("input"), activation_func::relu));
    t.add(reorder("RES", input_info("act"), format::bfyx, data_types::f32));
    network net(eng, t, make_cfg(true));
    const auto& eps = net.get_program()->get_output_endpoints();
    ASSERT_EQ(eps.size(), 1u);
    EXPECT_EQ(eps[0].endpoint_id, "RES");
    EXPECT_EQ(eps[0].target_id, "RES");  // the producer was renamed to the Result name
    EXPECT_EQ(eps[0].target_port, 0);
    EXPECT_FALSE(net.get_program()->has_node("act"));
    EXPECT_TRUE(net.get_program()->get_node("RES").is_output_port(0));
}

// Multi-output producer, two ports to Results: the producer keeps its name; endpoints point at its ports.
TEST(unified_inplace_uia3a, EP_multi_output_producer_is_not_renamed_and_endpoints_name_the_ports) {
    auto& eng = get_test_engine();
    network net(eng, make_topology(true, true), make_cfg(true));
    auto prog = net.get_program();
    ASSERT_TRUE(prog->has_node("arg_max"));
    const auto& am = prog->get_node("arg_max");
    EXPECT_TRUE(am.is_output());
    EXPECT_TRUE(am.is_output_port(0));
    EXPECT_TRUE(am.is_output_port(1));
    const auto& eps = prog->get_output_endpoints();
    const auto* e0 = find_ep(eps, "R0");
    const auto* e1 = find_ep(eps, "R1");
    ASSERT_NE(e0, nullptr);
    ASSERT_NE(e1, nullptr);
    EXPECT_EQ(e0->target_id, "arg_max");
    EXPECT_EQ(e0->target_port, 0);
    EXPECT_EQ(e1->target_id, "arg_max");
    EXPECT_EQ(e1->target_port, 1);
    // the network resolves the endpoint names to (instance, port)
    const auto& slots = net.get_output_slots();
    ASSERT_EQ(slots.size(), 2u);
    for (const auto& sl : slots) {
        EXPECT_EQ(sl.inst->id(), "arg_max");
        EXPECT_EQ(sl.port, sl.endpoint_id == "R1" ? 1 : 0);
    }
}

TEST(unified_inplace_uia3a, EP_only_port1_result_marks_only_port1) {
    auto& eng = get_test_engine();
    network net(eng, make_topology(false, true), make_cfg(true));
    const auto& am = net.get_program()->get_node("arg_max");
    EXPECT_TRUE(am.is_output());
    EXPECT_FALSE(am.is_output_port(0));
    EXPECT_TRUE(am.is_output_port(1));
    ASSERT_EQ(net.get_program()->get_output_endpoints().size(), 1u);
    EXPECT_EQ(net.get_program()->get_output_endpoints()[0].target_port, 1);
}

// The per-port mask API: set_output() keeps the node-level meaning, set_output_port() is per port, replace keeps the mask.
TEST(unified_inplace_uia3a, MASK_set_output_and_set_output_port_semantics) {
    auto& eng = get_test_engine();
    network net(eng, make_topology(true, true), make_cfg(false));
    auto prog = net.get_program();
    auto& am = prog->get_node("arg_max");
    EXPECT_FALSE(am.is_output());
    EXPECT_FALSE(am.is_output_port(0));
    am.set_output(true);
    EXPECT_TRUE(am.is_output());
    EXPECT_TRUE(am.is_output_port(0));
    EXPECT_FALSE(am.is_output_port(1));
    am.set_output_port(1, true);
    EXPECT_TRUE(am.is_output_port(1));
    am.set_output_port(0, false);
    EXPECT_TRUE(am.is_output()) << "any port keeps the node-level flag";
    am.set_output_port(1, false);
    EXPECT_FALSE(am.is_output());
    am.set_output_port(1, true);
    am.set_output(false);
    EXPECT_FALSE(am.is_output());
    EXPECT_FALSE(am.is_output_port(1));
    // port user counts
    EXPECT_EQ(am.get_port_users_count(0), 1u);
    EXPECT_EQ(am.get_port_users_count(1), 1u);
    EXPECT_EQ(am.get_port_users_count(2), 0u);
}

// custom outputs "<node>.<port>": the whole string is a node id -> that node; otherwise <id>.<port>.
TEST(unified_inplace_uia3a, EP_custom_output_with_port_suffix) {
    auto& eng = get_test_engine();
    auto cfg = make_cfg(false);
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"arg_max.1"}));
    network ref_net(eng, make_topology(false, true), make_cfg(false));
    const auto ref = run_once(ref_net, 0.f);

    network net(eng, make_topology(false, false), cfg);
    const auto ids = net.get_output_ids();
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(ids[0], "arg_max.1");
    const auto got = run_once(net, 0.f);
    ASSERT_EQ(got.count("arg_max.1"), 1u);
    EXPECT_EQ(got.at("arg_max.1"), ref.at("R1")) << "the endpoint 'arg_max.1' returns the data of port 1";
}

// Blob v5: output_ports_mask and the endpoint table survive program save/load.
TEST(unified_inplace_uia3a, SER_program_roundtrip_keeps_endpoints_and_port_mask) {
    auto& eng = get_test_engine();
    auto cfg = make_cfg(true);
    auto prog = program::build_program(eng, make_topology(true, true), cfg);
    ASSERT_TRUE(prog->has_node("arg_max"));
    const auto eps_before = prog->get_output_endpoints();
    ASSERT_EQ(eps_before.size(), 2u);

    membuf mem_buf;
    {
        std::ostream out_s(&mem_buf);
        BinaryOutputBuffer ob(out_s);
        ob.set_stream(&prog->get_stream());
        prog->save(ob);
    }
    auto loaded = std::make_shared<program>(eng, cfg);
    {
        std::istream in_s(&mem_buf);
        BinaryInputBuffer ib(in_s, eng);
        loaded->load(ib);
    }
    const auto& eps_after = loaded->get_output_endpoints();
    ASSERT_EQ(eps_after.size(), eps_before.size());
    for (size_t i = 0; i < eps_before.size(); ++i) {
        EXPECT_EQ(eps_after[i].endpoint_id, eps_before[i].endpoint_id);
        EXPECT_EQ(eps_after[i].target_id, eps_before[i].target_id);
        EXPECT_EQ(eps_after[i].target_port, eps_before[i].target_port);
    }
    const auto& am = loaded->get_node("arg_max");
    EXPECT_TRUE(am.is_output_port(0));
    EXPECT_TRUE(am.is_output_port(1));
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Plugin level: TopK with Results on both outputs / on the indices only; version gate and import roundtrip.
// ---------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
std::shared_ptr<ov::Model> make_topk_model(bool values_result, bool indices_result) {
    auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 4});
    auto k = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    auto topk = std::make_shared<ov::op::v11::TopK>(p, k, 0, ov::op::TopKMode::MAX, ov::op::TopKSortType::SORT_VALUES, ov::element::i32);
    ov::ResultVector res;
    if (values_result) {
        res.push_back(std::make_shared<ov::op::v0::Result>(topk->output(0)));
    }
    if (indices_result) {
        res.push_back(std::make_shared<ov::op::v0::Result>(topk->output(1)));
    }
    return std::make_shared<ov::Model>(res, ov::ParameterVector{p});
}

ov::Tensor topk_input() {
    ov::Tensor t(ov::element::f32, ov::Shape{2, 4});
    const float v[8] = {1.f, 9.f, 3.f, 4.f, 5.f, 2.f, 8.f, 7.f};
    std::memcpy(t.data(), v, sizeof(v));
    return t;
}

// expected for k=1 along axis 0 of the input above: row 0 vs row 1 per column
const float kTopkValues[4] = {5.f, 9.f, 8.f, 7.f};
const int32_t kTopkIndices[4] = {1, 0, 1, 1};
}  // namespace

TEST(unified_inplace_uia3a, PLUGIN_topk_results_on_each_port_return_the_data_of_that_port) {
    ov::Core core;
    for (const auto& [vres, ires] : std::vector<std::pair<bool, bool>>{{true, true}, {false, true}, {true, false}}) {
        auto compiled = core.compile_model(make_topk_model(vres, ires), "GPU");
        auto req = compiled.create_infer_request();
        req.set_input_tensor(topk_input());
        req.infer();
        size_t idx = 0;
        if (vres) {
            auto t = req.get_output_tensor(idx++);
            ASSERT_EQ(t.get_size(), 4u);
            for (size_t i = 0; i < 4; ++i) {
                EXPECT_EQ(t.data<float>()[i], kTopkValues[i]) << "values @" << i << " (values=" << vres << " indices=" << ires << ")";
            }
        }
        if (ires) {
            auto t = req.get_output_tensor(idx++);
            ASSERT_EQ(t.get_size(), 4u);
            for (size_t i = 0; i < 4; ++i) {
                EXPECT_EQ(t.data<int32_t>()[i], kTopkIndices[i]) << "indices @" << i << " (values=" << vres << " indices=" << ires << ")";
            }
        }
    }
}

TEST(unified_inplace_uia3a, BLOB_v5_version_gate_old_blob_rejected_and_roundtrip_works) {
    EXPECT_GE(ov::intel_gpu::CompiledModel::runtime_requirements_version, 5u);  // UIA-3b raised it to 6; the v6 gate lives in unified_inplace_uia3b

    ov::Core core;
    auto compiled = core.compile_model(make_topk_model(false, true), "GPU");
    std::stringstream blob_ss;
    compiled.export_model(blob_ss);
    const std::string blob = blob_ss.str();

    // roundtrip: import and infer; indices result of the multi-output node still returns port 1
    {
        std::stringstream in(blob);
        auto imported = core.import_model(in, "GPU");
        auto req = imported.create_infer_request();
        req.set_input_tensor(topk_input());
        req.infer();
        auto t = req.get_output_tensor(0);
        ASSERT_EQ(t.get_size(), 4u);
        for (size_t i = 0; i < 4; ++i) {
            EXPECT_EQ(t.data<int32_t>()[i], kTopkIndices[i]) << "@" << i;
        }
    }

    // a blob that carries the previous descriptor version (4) is rejected
    bool rejected = false;
    for (size_t off = 0; off + sizeof(uint32_t) <= std::min<size_t>(blob.size(), 512) && !rejected; ++off) {
        uint32_t val = 0;
        std::memcpy(&val, blob.data() + off, sizeof(uint32_t));
        if (val != ov::intel_gpu::CompiledModel::runtime_requirements_version) {
            continue;
        }
        std::string patched = blob;
        const uint32_t old_version = 4;   // the previous descriptor of UIA-3a-i's predecessor (any older version must be rejected)
        std::memcpy(patched.data() + off, &old_version, sizeof(uint32_t));
        std::stringstream in(patched);
        try {
            auto imp = core.import_model(in, "GPU");
            (void)imp;
        } catch (const std::exception& e) {
            const std::string what = e.what();
            rejected = what.find("incompatible") != std::string::npos || what.find("version") != std::string::npos;
        }
    }
    EXPECT_TRUE(rejected) << "a v4 descriptor must be rejected by the v5 runtime";
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// memory_optimization_mode.
// ---------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
ExecutionConfig cfg_with_old_switches(MemoryOptMode mode) {
    auto& eng = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::memory_optimization_mode(mode));
    cfg.set_property(ov::intel_gpu::enable_concat_holder_pool(true));
    cfg.set_property(ov::intel_gpu::enable_dynamic_concat_holder_pool(true));
    cfg.set_property(ov::intel_gpu::enable_sum_root_pool(true));
    cfg.set_property(ov::intel_gpu::enable_inorder_lifetime_restrictions(true));
    cfg.set_property(ov::intel_gpu::enable_inplace_conflict_resolution(true));
    cfg.set_property(ov::intel_gpu::enable_unbounded_onednn_sum_chain(true));
    cfg.set_property(ov::intel_gpu::enable_scatter_inplace_nocopy(true));
    return cfg;
}
}  // namespace

TEST(unified_inplace_uia3a, MODE_default_is_legacy_and_old_switches_keep_their_meaning) {
    auto& eng = get_test_engine();
    ExecutionConfig plain = get_test_default_config(eng);
    plain.finalize(eng);
    EXPECT_EQ(plain.get_memory_optimization_mode(), MemoryOptMode::legacy);

    auto cfg = cfg_with_old_switches(MemoryOptMode::legacy);
    cfg.finalize(eng);
    EXPECT_TRUE(cfg.get_enable_concat_holder_pool());
    EXPECT_TRUE(cfg.get_enable_dynamic_concat_holder_pool());
    EXPECT_TRUE(cfg.get_enable_sum_root_pool());
    EXPECT_TRUE(cfg.get_enable_inorder_lifetime_restrictions());
}

TEST(unified_inplace_uia3a, MODE_unified_pool_forces_the_four_old_switches_off_and_leaves_the_others) {
    auto& eng = get_test_engine();
    auto cfg = cfg_with_old_switches(MemoryOptMode::unified_pool);
    cfg.finalize(eng);
    EXPECT_EQ(cfg.get_memory_optimization_mode(), MemoryOptMode::unified_pool);
    EXPECT_FALSE(cfg.get_enable_concat_holder_pool());
    EXPECT_FALSE(cfg.get_enable_dynamic_concat_holder_pool());
    EXPECT_FALSE(cfg.get_enable_sum_root_pool());
    EXPECT_FALSE(cfg.get_enable_inorder_lifetime_restrictions());
    // not affected (N-14)
    EXPECT_TRUE(cfg.get_enable_inplace_conflict_resolution());
    EXPECT_TRUE(cfg.get_enable_unbounded_onednn_sum_chain());
    EXPECT_TRUE(cfg.get_enable_scatter_inplace_nocopy());
}

// An environment variable that turns an old switch on is ignored too: the exclusion runs after the environment overrides.
TEST(unified_inplace_uia3a, MODE_unified_pool_ignores_environment_set_old_switch) {
    auto& eng = get_test_engine();
    ASSERT_EQ(setenv("OV_GPU_ENABLE_SUM_ROOT_POOL", "1", 1), 0);
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::memory_optimization_mode(MemoryOptMode::unified_pool));
    cfg.finalize(eng);
    unsetenv("OV_GPU_ENABLE_SUM_ROOT_POOL");
    EXPECT_FALSE(cfg.get_enable_sum_root_pool());

    ASSERT_EQ(setenv("OV_GPU_ENABLE_SUM_ROOT_POOL", "1", 1), 0);
    ExecutionConfig legacy = get_test_default_config(eng);
    legacy.finalize(eng);
    unsetenv("OV_GPU_ENABLE_SUM_ROOT_POOL");
    EXPECT_TRUE(legacy.get_enable_sum_root_pool()) << "control: legacy honours the environment";
}

// The mode is not a caching property (release-internal switches stay out of the cache key).
TEST(unified_inplace_uia3a, MODE_is_not_part_of_the_cache_key) {
    ov::Core core;
    auto compiled = core.compile_model(make_topk_model(true, true), "GPU");
    const auto caching = core.get_property("GPU", ov::internal::caching_properties);
    EXPECT_EQ(std::find(caching.begin(), caching.end(), ov::intel_gpu::memory_optimization_mode.name()), caching.end());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// UIA-3a-ii: runtime per-port handling of multi-output nodes (MO-d / MO-e / MO-f / MO-h) and the strict input/output alias query.
//
// Producer: dynamic arg_max_min (axis 1, top_k 2, two outputs: values and indices). Results hang behind either port. The reference of every comparison is
// the same topology with optimize_data=false and the memory pool disabled.
// ---------------------------------------------------------------------------------------------------------------------------------------------------
#include "intel_gpu/plugin/output_memory_block.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/permute.hpp"

namespace {

layout dyn_in_layout() {
    return {ov::PartialShape{-1, 4, 2, 2}, data_types::f32, format::bfyx};
}

layout dyn_in_actual(int64_t b) {
    return {ov::PartialShape{b, 4, 2, 2}, data_types::f32, format::bfyx};
}

std::vector<float> make_dyn_input(int64_t b, float shift) {
    std::vector<float> v(static_cast<size_t>(b) * 4 * 2 * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = 0.1f * static_cast<float>((i * 7 + 3 * (i / 16)) % 29) + shift;
    }
    return v;
}

topology make_dyn_topology(bool r0, bool r1) {
    auto& eng = get_test_engine();
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    topology t;
    t.add(input_layout("input", dyn_in_layout()));
    t.add(cldnn::data("const", {top_k_input}));
    auto arg = arg_max_min("arg_max", {input_info("input"), input_info("const")}, ov::op::TopKMode::MAX, 2, 1, ov::op::TopKSortType::SORT_VALUES, false, false,
                           data_types::f32, 2);
    arg.output_paddings = {padding(), padding()};
    arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(arg);
    if (r0) {
        t.add(reorder("R0", input_info("arg_max", 0), format::bfyx, data_types::f32));
    }
    if (r1) {
        t.add(reorder("R1", input_info("arg_max", 1), format::bfyx, data_types::f32));
    }
    return t;
}

ExecutionConfig make_dyn_cfg(bool optimize, bool pool, MemoryOptMode mode = MemoryOptMode::legacy) {
    auto& eng = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::optimize_data(optimize));
    cfg.set_property(ov::intel_gpu::enable_memory_pool(pool));
    cfg.set_property(ov::intel_gpu::memory_optimization_mode(mode));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    return cfg;
}

results run_dyn(network& net, int64_t b, float shift) {
    auto& eng = get_test_engine();
    auto in = eng.allocate_memory(dyn_in_actual(b));
    set_values(in, make_dyn_input(b, shift));
    net.set_input_data("input", in);
    auto outs = net.execute();
    results r;
    for (auto& kv : outs) {
        r[kv.first] = to_vec(kv.second.get_memory());
    }
    return r;
}

// output memory of an endpoint, after an execute()
memory::ptr out_mem(network& net, const std::string& ep) {
    return net.get_output_memory(ep);
}

}  // namespace

// MO-f: only port 1 is a Result and a block is registered for it. The block must be used by port 1 (zero copy); port 0 (not a Result) must not borrow it.
TEST(unified_inplace_uia3a, DYN_ext_block_on_port1_endpoint_is_bound_to_port1_only) {
    auto& eng = get_test_engine();
    if (!eng.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "OutputMemoryBlock needs usm_host";
    }
    network ref_net(eng, make_dyn_topology(false, true), make_dyn_cfg(false, false));
    network net(eng, make_dyn_topology(false, true), make_dyn_cfg(true, true));
    ASSERT_EQ(net.get_output_ids().size(), 1u);
    ASSERT_EQ(net.get_output_ids()[0], "R1");

    ov::intel_gpu::OutputMemoryBlock block(eng);
    net.register_output_memory_block("R1", &block);
    for (int64_t b : {2, 3, 5, 2}) {
        const auto ref = run_dyn(ref_net, b, 0.5f * static_cast<float>(b));
        const auto got = run_dyn(net, b, 0.5f * static_cast<float>(b));
        expect_same(got, ref);
        ASSERT_NE(block.memory(), nullptr);
        EXPECT_EQ(out_mem(net, "R1")->buffer_ptr(), block.memory()->buffer_ptr()) << "batch " << b << ": port 1 writes into its ext block";
        auto inst = net.get_primitive("arg_max");
        EXPECT_NE(inst->output_memory_ptr(0)->buffer_ptr(), block.memory()->buffer_ptr()) << "batch " << b << ": port 0 is not a Result and must not use the block";
    }
    net.clear_output_memory_blocks();
}

// MO-f: both ports are Results with their own block. Neither block may be shared by the other port.
TEST(unified_inplace_uia3a, DYN_ext_blocks_on_both_ports_are_isolated) {
    auto& eng = get_test_engine();
    if (!eng.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "OutputMemoryBlock needs usm_host";
    }
    network ref_net(eng, make_dyn_topology(true, true), make_dyn_cfg(false, false));
    network net(eng, make_dyn_topology(true, true), make_dyn_cfg(true, true));
    ov::intel_gpu::OutputMemoryBlock b0(eng), b1(eng);
    net.register_output_memory_block("R0", &b0);
    net.register_output_memory_block("R1", &b1);
    for (int64_t b : {2, 4, 3}) {
        const auto ref = run_dyn(ref_net, b, 0.25f * static_cast<float>(b));
        const auto got = run_dyn(net, b, 0.25f * static_cast<float>(b));
        expect_same(got, ref);
        EXPECT_EQ(out_mem(net, "R0")->buffer_ptr(), b0.memory()->buffer_ptr()) << "batch " << b;
        EXPECT_EQ(out_mem(net, "R1")->buffer_ptr(), b1.memory()->buffer_ptr()) << "batch " << b;
        EXPECT_NE(b0.memory()->buffer_ptr(), b1.memory()->buffer_ptr());
    }
    net.clear_output_memory_blocks();
}

// MO-f flip: switching the block of port 1 re-points port 1 only; port 0 keeps its block.
TEST(unified_inplace_uia3a, DYN_ext_block_flip_on_port1_leaves_port0_alone) {
    auto& eng = get_test_engine();
    if (!eng.supports_allocation(allocation_type::usm_host)) {
        GTEST_SKIP() << "OutputMemoryBlock needs usm_host";
    }
    network ref_net(eng, make_dyn_topology(true, true), make_dyn_cfg(false, false));
    network net(eng, make_dyn_topology(true, true), make_dyn_cfg(true, true));
    ov::intel_gpu::OutputMemoryBlock b0(eng), b1(eng);
    net.register_output_memory_block("R0", &b0);
    net.register_output_memory_block("R1", &b1);
    (void)run_dyn(net, 3, 1.f);
    const void* p0 = out_mem(net, "R0")->buffer_ptr();
    const void* p1_before = out_mem(net, "R1")->buffer_ptr();
    b1.nextMemory();
    net.register_output_memory_block("R1", &b1);  // same block object: invalidation only happens when the registration changes; force it
    net.unregister_output_memory_block("R1");
    net.register_output_memory_block("R1", &b1);
    const auto ref = run_dyn(ref_net, 3, 1.f);
    const auto got = run_dyn(net, 3, 1.f);
    expect_same(got, ref);
    EXPECT_EQ(out_mem(net, "R0")->buffer_ptr(), p0);
    (void)p1_before;
    ASSERT_NE(b1.memory(), nullptr);
    EXPECT_EQ(out_mem(net, "R1")->buffer_ptr(), b1.memory()->buffer_ptr());
    net.clear_output_memory_blocks();
}

// MO-d dynamic: a RemoteTensor-style external buffer bound to port 1 of a dynamic node.
TEST(unified_inplace_uia3a, DYN_remote_set_output_memory_on_port1) {
    auto& eng = get_test_engine();
    network ref_net(eng, make_dyn_topology(true, true), make_dyn_cfg(false, false));
    network net(eng, make_dyn_topology(true, true), make_dyn_cfg(true, true));
    for (int64_t b : {2, 3, 2}) {
        const auto ref = run_dyn(ref_net, b, 0.1f * static_cast<float>(b));
        auto ext = eng.allocate_memory({data_types::f32, format::bfyx, {b, 2, 2, 2}});
        net.set_output_memory("R1", ext, true);
        const auto got = run_dyn(net, b, 0.1f * static_cast<float>(b));
        expect_same(got, ref);
        EXPECT_EQ(to_vec(ext), ref.at("R1")) << "batch " << b << ": the bound buffer holds the port-1 data";
    }
}

// Dynamic outputs match the reference for every Result combination, also with the unified pool mode.
TEST(unified_inplace_uia3a, DYN_outputs_match_reference_in_both_modes) {
    auto& eng = get_test_engine();
    for (const auto& [r0, r1] : std::vector<std::pair<bool, bool>>{{true, true}, {false, true}, {true, false}}) {
        for (auto mode : {MemoryOptMode::legacy, MemoryOptMode::unified_pool}) {
            SCOPED_TRACE(std::string("r0=") + (r0 ? "1" : "0") + " r1=" + (r1 ? "1" : "0") + " mode=" + (mode == MemoryOptMode::legacy ? "legacy" : "unified"));
            network ref_net(eng, make_dyn_topology(r0, r1), make_dyn_cfg(false, false));
            network net(eng, make_dyn_topology(r0, r1), make_dyn_cfg(true, true, mode));
            for (int64_t b : {2, 5, 3, 2, 4}) {
                expect_same(run_dyn(net, b, 0.3f * static_cast<float>(b)), run_dyn(ref_net, b, 0.3f * static_cast<float>(b)));
            }
        }
    }
}

namespace {
// Static variant of the topology above: a consumer of the NON-Result port 0 makes its pooled storage observable.
topology make_static_with_port0_reader(bool port1_result) {
    auto top = make_topology(false, false);
    top.add(activation("act0", input_info("arg_max", 0), activation_func::relu));
    top.add(activation("act0b", input_info("act0"), activation_func::abs));
    if (port1_result) {
        top.add(reorder("R1", input_info("arg_max", 1), format::bfyx, data_types::f32));
    }
    return top;
}
}  // namespace

// MO-e: port 0 of an output node is not a Result. Legacy keeps the whole node out of the pool; unified_pool pools only the non-Result port.
TEST(unified_inplace_uia3a, ALLOC_non_result_port_of_output_node_is_pooled_only_in_unified_mode) {
    auto& eng = get_test_engine();
    for (auto mode : {MemoryOptMode::legacy, MemoryOptMode::unified_pool}) {
        auto cfg = make_cfg(true);
        cfg.set_property(ov::intel_gpu::memory_optimization_mode(mode));
        network net(eng, make_static_with_port0_reader(true), cfg);
        auto inst = net.get_primitive("arg_max");
        ASSERT_TRUE(inst->get_node().is_output());
        ASSERT_TRUE(inst->get_node().is_output_port(1));
        ASSERT_FALSE(inst->get_node().is_output_port(0));
        // from_memory_pool is only set on a reuse hit, so ask the pool whether the node is a user of the block that holds the buffer
        const auto in_pool = [&](size_t port) {
            const auto users = net.get_memory_pool().get_user_uids(*inst->output_memory_ptr(port), net.get_id());
            return std::find(users.begin(), users.end(), static_cast<size_t>(inst->get_node().get_unique_id())) != users.end();
        };
        const bool pooled0 = in_pool(0);
        const bool pooled1 = in_pool(1);
        EXPECT_FALSE(pooled1) << "a Result port never lives in the pool";
        if (mode == MemoryOptMode::legacy) {
            EXPECT_FALSE(pooled0) << "legacy: node level is_output bypasses the pool for every port";
        } else {
            EXPECT_TRUE(pooled0) << "unified_pool: only Result ports bypass the pool";
        }
    }
}

// Static outputs in unified mode (non-Result port pooled) equal the pool-less reference, over repeated runs and changing inputs.
TEST(unified_inplace_uia3a, ALLOC_unified_static_output_equals_reference) {
    auto& eng = get_test_engine();
    for (bool p1 : {true, false}) {
        auto ref_cfg = make_cfg(false);
        ref_cfg.set_property(ov::intel_gpu::enable_memory_pool(false));
        network ref_net(eng, make_static_with_port0_reader(p1), ref_cfg);
        auto cfg = make_cfg(true);
        cfg.set_property(ov::intel_gpu::memory_optimization_mode(MemoryOptMode::unified_pool));
        network net(eng, make_static_with_port0_reader(p1), cfg);
        for (float shift : {0.f, 1.25f, -2.f}) {
            expect_same(run_once(net, shift), run_once(ref_net, shift));
        }
    }
}

// MO-h: a Result behind a kept (optimized) view of port 1: a view of a non-zero port, set_output_memory must bind port 1 of the producer and not port 0.
TEST(unified_inplace_uia3a, VIEW_set_output_memory_through_view_of_port1_binds_port1) {
    auto& eng = get_test_engine();
    auto build = [&]() {
        auto top = make_topology(false, false);
        top.add(reshape("view1", input_info("arg_max", 1), false, std::vector<int64_t>{2, 4, 4, 1}, ov::PartialShape{2, 4, 4, 1}));
        top.add(reorder("R1", input_info("view1"), format::bfyx, data_types::f32));
        return top;
    };
    network ref_net(eng, build(), make_cfg(false));
    const auto ref = run_once(ref_net, 0.f);
    ASSERT_EQ(ref.count("R1"), 1u);
    network net(eng, build(), make_cfg(true));
    expect_same(run_once(net, 0.f), ref);
    auto ext = eng.allocate_memory({data_types::f32, format::bfyx, {2, 4, 4, 1}});
    net.set_output_memory(net.get_output_ids().at(0), ext, false);
    auto got = run_once(net, 0.f);
    expect_same(got, ref);
    EXPECT_EQ(to_vec(ext), ref.at("R1"));
}

// Strict alias query: the output writer reads the input in the same step (carry_out = conv(carry_in)).
TEST(unified_inplace_uia3a, MAYALIAS_writer_reading_the_input_is_rejected_strictly) {
    auto& eng = get_test_engine();
    topology topo{
        input_layout("carry_in", {data_types::f32, format::bfyx, {1, 4, 4, 4}}),
        activation("carry_out", input_info("carry_in"), activation_func::relu),
    };
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network net(eng, topo, cfg);
    EXPECT_FALSE(net.may_alias("carry_out", "carry_in"));
}

// ... and a legal later writer is accepted: the input is only read by `first`, which precedes the writer.
TEST(unified_inplace_uia3a, MAYALIAS_later_writer_without_input_read_is_accepted) {
    auto& eng = get_test_engine();
    topology topo{
        input_layout("carry_in", {data_types::f32, format::bfyx, {1, 4, 4, 4}}),
        activation("first", input_info("carry_in"), activation_func::relu),
        activation("carry_out", input_info("first"), activation_func::abs),
    };
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network net(eng, topo, cfg);
    EXPECT_TRUE(net.may_alias("carry_out", "carry_in"));
}

// A multi-output producer behind a view of port 1 that is a network output: the previous blanket rejection of non-zero dependency ports is gone, the
// same per-node restriction proof applies. The producer runs after the only reader of the input.
TEST(unified_inplace_uia3a, MAYALIAS_view_of_port1_after_last_input_reader_is_accepted) {
    auto& eng = get_test_engine();
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    auto build = [&](bool producer_reads_input) {
        topology t;
        t.add(input_layout("carry_in", dyn_in_layout()));
        t.add(cldnn::data("const", {top_k_input}));
        t.add(activation("first", input_info("carry_in"), activation_func::relu));
        auto arg = arg_max_min("arg_max", {input_info(producer_reads_input ? "carry_in" : "first"), input_info("const")}, ov::op::TopKMode::MAX, 2, 1,
                               ov::op::TopKSortType::SORT_VALUES, false, false, data_types::f32, 2);
        arg.output_paddings = {padding(), padding()};
        arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
        t.add(arg);
        // a second reader keeps the output reorder from being merged into the producer; the reorder is a no-op view of port 1
        t.add(activation("other_reader", input_info("arg_max", 1), activation_func::abs));
        t.add(reorder("carry_out", input_info("arg_max", 1), format::bfyx, data_types::f32));
        return t;
    };
    ExecutionConfig cfg = make_dyn_cfg(true, true);
    for (bool reads : {false, true}) {
        network net(eng, build(reads), cfg);
        const auto& out = net.get_primitive("carry_out");
        if (!out->get_node().can_be_optimized() && !out->get_node().is_runtime_skippable()) {
            GTEST_SKIP() << "the output reorder is neither optimized nor runtime-skippable here: the view path is not exercised";
        }
        if (reads) {
            EXPECT_FALSE(net.may_alias("carry_out", "carry_in")) << "the producer reads the input itself";
        } else {
            EXPECT_TRUE(net.may_alias("carry_out", "carry_in")) << "the producer runs after the last reader of the input";
        }
    }
}

// One port feeding two Result reorders: binding an external buffer to one of them must not lock the producer onto it for the other Result.
TEST(unified_inplace_uia3a, DYN_remote_binding_of_one_of_two_results_on_the_same_port_keeps_the_other_correct) {
    auto& eng = get_test_engine();
    auto build = [&]() {
        auto t = make_dyn_topology(false, false);
        t.add(reorder("R1a", input_info("arg_max", 1), format::bfyx, data_types::f32));
        t.add(reorder("R1b", input_info("arg_max", 1), format::bfyx, data_types::f32));
        return t;
    };
    network ref_net(eng, build(), make_dyn_cfg(false, false));
    network net(eng, build(), make_dyn_cfg(true, true));
    for (int64_t b : {2, 4, 3, 2}) {
        const auto ref = run_dyn(ref_net, b, 0.2f * static_cast<float>(b));
        auto ext = eng.allocate_memory({data_types::f32, format::bfyx, {b, 2, 2, 2}});
        net.set_output_memory("R1a", ext, true);
        const auto got = run_dyn(net, b, 0.2f * static_cast<float>(b));
        expect_same(got, ref);
        EXPECT_NE(net.get_primitive("arg_max")->output_memory_ptr(1)->buffer_ptr(), ext->buffer_ptr())
            << "batch " << b << ": the shared producer must not be locked onto the buffer of one of its two Results";
        // the bound buffer is honoured only when the network really wrote into it; either way every Result carries the right data
        if (out_mem(net, "R1a")->buffer_ptr() == ext->buffer_ptr()) {
            EXPECT_EQ(to_vec(ext), ref.at("R1a")) << "batch " << b;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Plugin level (dynamic): Results behind port 0 / port 1 / both of a dynamic TopK, with host tensors, USM host tensors and the default output tensors.
// ---------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
std::shared_ptr<ov::Model> make_dyn_topk_model(bool dynamic, size_t rows, bool values_result, bool indices_result) {
    auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, dynamic ? ov::PartialShape{-1, 6} : ov::PartialShape{static_cast<int64_t>(rows), 6});
    auto k = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
    auto topk = std::make_shared<ov::op::v11::TopK>(p, k, 1, ov::op::TopKMode::MAX, ov::op::TopKSortType::SORT_VALUES, ov::element::i32);
    ov::ResultVector res;
    if (values_result) {
        res.push_back(std::make_shared<ov::op::v0::Result>(topk->output(0)));
    }
    if (indices_result) {
        res.push_back(std::make_shared<ov::op::v0::Result>(topk->output(1)));
    }
    return std::make_shared<ov::Model>(res, ov::ParameterVector{p});
}

ov::Tensor dyn_topk_input(size_t rows, float shift) {
    ov::Tensor t(ov::element::f32, ov::Shape{rows, 6});
    for (size_t i = 0; i < rows * 6; ++i) {
        t.data<float>()[i] = 0.37f * static_cast<float>((i * 11 + 5 * (i / 6)) % 31) + shift;
    }
    return t;
}
}  // namespace

TEST(unified_inplace_uia3a, PLUGIN_dynamic_topk_results_on_each_port_match_static_reference) {
    ov::Core core;
    for (const auto& [vres, ires] : std::vector<std::pair<bool, bool>>{{true, true}, {false, true}, {true, false}}) {
        auto dyn = core.compile_model(make_dyn_topk_model(true, 0, vres, ires), "GPU");
        auto req = dyn.create_infer_request();
        for (size_t rows : {2u, 5u, 3u, 5u, 2u}) {
            SCOPED_TRACE("rows=" + std::to_string(rows) + " values=" + std::to_string(vres) + " indices=" + std::to_string(ires));
            auto ref_compiled = core.compile_model(make_dyn_topk_model(false, rows, vres, ires), "GPU");
            auto ref_req = ref_compiled.create_infer_request();
            const auto input = dyn_topk_input(rows, 0.1f * static_cast<float>(rows));
            ref_req.set_input_tensor(input);
            ref_req.infer();
            req.set_input_tensor(input);
            req.infer();
            for (size_t o = 0; o < dyn.outputs().size(); ++o) {
                auto got = req.get_output_tensor(o);
                auto ref = ref_req.get_output_tensor(o);
                ASSERT_EQ(got.get_shape(), ref.get_shape());
                ASSERT_EQ(got.get_element_type(), ref.get_element_type());
                ASSERT_EQ(std::memcmp(got.data(), ref.data(), ref.get_byte_size()), 0) << "output " << o;
            }
        }
    }
}

// User-provided output tensors on port 1 (and on both ports), host and USM host memory, across shape changes.
TEST(unified_inplace_uia3a, PLUGIN_dynamic_topk_user_output_tensors_on_port1) {
    ov::Core core;
    auto dyn = core.compile_model(make_dyn_topk_model(true, 0, true, true), "GPU");
    auto context = dyn.get_context();
    for (bool usm_host : {false, true}) {
        auto req = dyn.create_infer_request();
        for (size_t rows : {2u, 4u, 3u}) {
            SCOPED_TRACE("rows=" + std::to_string(rows) + " usm_host=" + std::to_string(usm_host));
            auto ref_compiled = core.compile_model(make_dyn_topk_model(false, rows, true, true), "GPU");
            auto ref_req = ref_compiled.create_infer_request();
            const auto input = dyn_topk_input(rows, 0.3f * static_cast<float>(rows));
            ref_req.set_input_tensor(input);
            ref_req.infer();

            ov::Tensor idx_out = usm_host ? context.create_host_tensor(ov::element::i32, ov::Shape{rows, 2}) : ov::Tensor(ov::element::i32, ov::Shape{rows, 2});
            req.set_input_tensor(input);
            req.set_output_tensor(1, idx_out);
            req.infer();
            auto ref_idx = ref_req.get_output_tensor(1);
            ASSERT_EQ(std::memcmp(idx_out.data(), ref_idx.data(), ref_idx.get_byte_size()), 0) << "user tensor of port 1";
            auto vals = req.get_output_tensor(0);
            auto ref_vals = ref_req.get_output_tensor(0);
            ASSERT_EQ(vals.get_shape(), ref_vals.get_shape());
            ASSERT_EQ(std::memcmp(vals.data(), ref_vals.data(), ref_vals.get_byte_size()), 0) << "port 0 must be untouched by the port 1 binding";
        }
    }
}

// alias_analysis: a Result on port 1 marks the storage class of port 1 as a user output (port 0 is not a Result and stays unmarked).
#include "alias_analysis.h"
TEST(unified_inplace_uia3a, ALIAS_storage_class_of_port1_result_is_a_user_output) {
    auto& eng = get_test_engine();
    network net(eng, make_topology(false, true), make_cfg(true));
    const auto* sg = net.get_program()->get_storage_graph();
    if (sg == nullptr) {
        GTEST_SKIP() << "no storage graph built for this configuration";
    }
    const auto& node = net.get_program()->get_node("arg_max");
    ASSERT_TRUE(node.is_output_port(1));
    const auto* c1 = sg->class_of(node, 1);
    ASSERT_NE(c1, nullptr);
    EXPECT_NE(c1->domain & dm_user_output, 0u);
}
