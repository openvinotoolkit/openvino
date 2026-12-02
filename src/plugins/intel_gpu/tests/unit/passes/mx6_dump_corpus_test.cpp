// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-3b-rem S-B4 MX6 (design 25 r2 section 4.6, item 2): cross-binary neutrality corpus for the admission merge. DISABLED by default (a data producer).
//     OV_GPU_MX6_DUMP_DIR=<dir> ov_gpu_unit_tests --gtest_also_run_disabled_tests --gtest_filter='mx6_dump.DISABLED_corpus'
// Run it in the binary under test and in a binary built before S-B4 (the file only uses APIs of the baseline). For every (graph, configuration) it
// writes <dir>/<tag>.memdeps.txt (restriction lists), <tag>.flags.txt ((is_pool_class_root, alias_pool_root_uid, can_share_buffer, cbo) per node),
// <tag>.out.txt (output values) and <tag>.trace.txt (allocation trace, debug caps). Compare with `diff -r`.
//
// The graphs are the oneDNN sum graphs of concat_holder_pool_test.cpp (TB12 topology, with and without the sum into the holder) and of
// sum_root_pool_test.cpp (FC chain, downgraded chain, sum class intersecting a concat class), copied here because their builders are file-static.
// Configurations: legacy (all P1 switches off), P1-B-S only (enable_concat_holder_pool), P1-B-S + P1-B-D + P1-C (all three switches).
// Without a oneDNN device (supports_immad) the file writes a marker and nothing else (not covered).

#include "test_utils.h"

#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/strided_slice.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

namespace {

struct graph_item {
    std::string name;
    topology t;
    ov::intel_gpu::ImplForcingMap forced;
    std::vector<std::pair<std::string, layout>> inputs;
    std::vector<std::string> outs;
};

layout conv_lay(size_t f) {
    return layout{ov::PartialShape{1, static_cast<int64_t>(f), 32, 32}, data_types::f16, format::bfyx};
}
layout fc_lay() {
    return layout{ov::PartialShape{32, 16}, data_types::f16, format::bfyx};
}

memory::ptr conv_weights(engine& eng, size_t O, size_t I, size_t K) {
    auto mem = eng.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(O), static_cast<int64_t>(I), static_cast<int64_t>(K), static_cast<int64_t>(K)},
                                          data_types::f16, format::bfyx});
    std::vector<ov::float16> w(O * I * K * K);
    for (size_t o = 0; o < O; o++) {
        for (size_t i = 0; i < I; i++) {
            for (size_t ky = 0; ky < K; ky++) {
                for (size_t kx = 0; kx < K; kx++) {
                    const bool centre = (ky == K / 2) && (kx == K / 2);
                    w[((o * I + i) * K + ky) * K + kx] = ov::float16((o == i && centre) ? 0.5f : (((o + 2 * i + ky + kx) % 7 == 0) ? 0.125f : 0.f));
                }
            }
        }
    }
    set_values(mem, w);
    return mem;
}

memory::ptr fc_weights(engine& eng, int64_t o, int64_t i, int variant) {
    layout l{ov::PartialShape{o, i}, data_types::f16, format::bfyx};
    auto mem = eng.allocate_memory(l);
    std::vector<ov::float16> v(l.count());
    for (size_t k = 0; k < v.size(); k++) {
        v[k] = ov::float16(static_cast<float>((k * (5 + variant)) % 7) * 0.03125f - 0.0625f);
    }
    set_values(mem, v);
    return mem;
}

ov::intel_gpu::ImplementationDesc impl(format f, impl_types t) {
    return ov::intel_gpu::ImplementationDesc{f, "", t};
}

void add_conv(topology& t, const primitive_id& id, const primitive_id& in, const primitive_id& w, int pad) {
    t.add(convolution(id, input_info(in), w, "", 1, {1, 1}, {1, 1}, {pad, pad}, {pad, pad}, false));
}

// concat_holder_pool_test.cpp topo_onednn_sum
graph_item tb12_graph(engine& eng, bool sum_into_concat) {
    graph_item g;
    g.name = sum_into_concat ? "tb12_sum_into_holder" : "tb11_unrelated_sum";
    auto& t = g.t;
    t.add(input_layout("in1", conv_lay(16)));
    t.add(input_layout("in3", conv_lay(32)));
    t.add(cldnn::data("w_pq", conv_weights(eng, 16, 16, 1)));
    add_conv(t, "P", "in1", "w_pq", 0);
    add_conv(t, "Q", "in1", "w_pq", 0);
    t.add(concatenation("C", {input_info("P"), input_info("Q")}, 1));
    t.add(cldnn::data("w_w", conv_weights(eng, 32, 32, 3)));
    add_conv(t, "W", "in3", "w_w", 1);
    g.inputs = {{"in1", conv_lay(16)}, {"in3", conv_lay(32)}};
    const auto fsv = format::b_fs_yx_fsv16;
    g.forced = {{"P", impl(fsv, impl_types::ocl)}, {"Q", impl(fsv, impl_types::ocl)}, {"C", impl(fsv, impl_types::ocl)}, {"W", impl(fsv, impl_types::onednn)}};
    if (sum_into_concat) {
        t.add(eltwise("S", {input_info("W"), input_info("C")}, eltwise_mode::sum));
    } else {
        t.add(input_layout("in2", conv_lay(32)));
        t.add(activation("X", input_info("in2"), activation_func::relu));
        t.add(eltwise("S", {input_info("W"), input_info("X")}, eltwise_mode::sum));
        t.add(reorder("out_C", input_info("C"), format::bfyx, data_types::f32));
        g.forced.emplace("X", impl(fsv, impl_types::ocl));
        g.inputs.push_back({"in2", conv_lay(32)});
        g.outs.push_back("out_C");
    }
    t.add(reorder("out_S", input_info("S"), format::bfyx, data_types::f32));
    g.outs.push_back("out_S");
    return g;
}

// sum_root_pool_test.cpp C_21: a sum class rooted at X and a concat class C intersect (both alive until M)
graph_item intersect_graph(engine& eng) {
    graph_item g;
    g.name = "c21_sum_and_concat_classes_intersect";
    auto& t = g.t;
    t.add(input_layout("in1", conv_lay(16)));
    t.add(input_layout("in3", conv_lay(32)));
    t.add(input_layout("in2", conv_lay(32)));
    t.add(cldnn::data("w_pq", conv_weights(eng, 16, 16, 1)));
    add_conv(t, "P", "in1", "w_pq", 0);
    add_conv(t, "Q", "in1", "w_pq", 0);
    t.add(concatenation("C", {input_info("P"), input_info("Q")}, 1));
    t.add(cldnn::data("w_w", conv_weights(eng, 32, 32, 3)));
    add_conv(t, "W", "in3", "w_w", 1);
    t.add(activation("X", input_info("in2"), activation_func::relu));
    t.add(eltwise("S", {input_info("W"), input_info("X")}, eltwise_mode::sum));
    t.add(eltwise("M", {input_info("S"), input_info("C")}, eltwise_mode::prod));
    t.add(reorder("out_M", input_info("M"), format::bfyx, data_types::f32));
    const auto fsv = format::b_fs_yx_fsv16;
    g.forced = {{"P", impl(fsv, impl_types::ocl)}, {"Q", impl(fsv, impl_types::ocl)}, {"C", impl(fsv, impl_types::ocl)},
                {"X", impl(fsv, impl_types::ocl)}, {"W", impl(fsv, impl_types::onednn)}};
    g.inputs = {{"in1", conv_lay(16)}, {"in3", conv_lay(32)}, {"in2", conv_lay(32)}};
    g.outs = {"out_M"};
    return g;
}

void add_fc(graph_item& g, engine& eng, const std::string& id, const std::string& in, int variant, impl_types t) {
    g.t.add(cldnn::data(id + "_w", fc_weights(eng, 16, 16, variant)));
    g.t.add(fully_connected(id, input_info(in), id + "_w"));
    g.forced[id] = impl(format::bfyx, t);
}

graph_item fc_chain_graph(engine& eng) {
    graph_item g;
    g.name = "fc_chain";
    g.t.add(input_layout("in", fc_lay()));
    g.inputs = {{"in", fc_lay()}};
    add_fc(g, eng, "x_proj", "in", 1, impl_types::ocl);
    add_fc(g, eng, "f1", "x_proj", 2, impl_types::ocl);
    add_fc(g, eng, "f2", "f1", 3, impl_types::ocl);
    add_fc(g, eng, "p", "f2", 0, impl_types::onednn);
    g.t.add(eltwise("res", {input_info("p"), input_info("x_proj")}, eltwise_mode::sum));
    add_fc(g, eng, "Z", "res", 9, impl_types::ocl);
    g.t.add(reorder("out_Z", input_info("Z"), format::bfyx, data_types::f32));
    g.outs = {"out_Z"};
    return g;
}

graph_item fc_chain_mid_graph(engine& eng) {
    graph_item g;
    g.name = "fc_chain_downgraded_mid";
    g.t.add(input_layout("in3", fc_lay()));
    g.t.add(input_layout("in1", fc_lay()));
    g.inputs = {{"in3", fc_lay()}, {"in1", fc_lay()}};
    add_fc(g, eng, "O", "in3", 1, impl_types::ocl);
    g.t.add(strided_slice("V", input_info("O"), {0, 0}, {32, 16}, {1, 1}, {}, {1, 1}, {}, {}, {}, ov::Shape{32, 16}));
    add_fc(g, eng, "W1", "in1", 0, impl_types::onednn);
    g.t.add(eltwise("S1", {input_info("W1"), input_info("V")}, eltwise_mode::sum));
    g.t.add(activation("a1", input_info("S1"), activation_func::abs));
    add_fc(g, eng, "W2", "a1", 4, impl_types::onednn);
    g.t.add(eltwise("S2", {input_info("W2"), input_info("S1")}, eltwise_mode::sum));
    g.t.add(eltwise("Zp", {input_info("O"), input_info("S2")}, eltwise_mode::prod));
    add_fc(g, eng, "Zb", "S2", 5, impl_types::ocl);
    g.t.add(reorder("out_Zb", input_info("Zb"), format::bfyx, data_types::f32));
    add_fc(g, eng, "Z", "Zp", 2, impl_types::ocl);
    g.t.add(reorder("out_Z", input_info("Z"), format::bfyx, data_types::f32));
    g.outs = {"out_Z", "out_Zb"};
    return g;
}

void write(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}

memory::ptr fill_f16(engine& eng, const layout& l, int variant) {
    auto mem = eng.allocate_memory(l);
    std::vector<ov::float16> v(l.count());
    for (size_t i = 0; i < v.size(); i++) {
        v[i] = ov::float16(static_cast<float>(((i * (3 + variant)) % 13)) * 0.0625f + 0.125f * variant - 0.25f);
    }
    set_values(mem, v);
    return mem;
}

void dump_one(engine& eng, const std::string& dir, const std::string& tag, graph_item& g, bool concat, bool dynamic_concat, bool sum, bool unified = false) {
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::force_implementations(g.forced));
    cfg.set_property(ov::intel_gpu::enable_concat_holder_pool(concat));
    cfg.set_property(ov::intel_gpu::enable_dynamic_concat_holder_pool(dynamic_concat));
    cfg.set_property(ov::intel_gpu::enable_sum_root_pool(sum));
    if (unified) {   // dev3 corpus dimension (finalize forces the P1 switches off in this mode)
        cfg.set_property(ov::intel_gpu::memory_optimization_mode(ov::intel_gpu::MemoryOptMode::unified_pool));
    }
#ifdef GPU_DEBUG_CONFIG
    cfg.set_user_property({ov::intel_gpu::dump_alloc_trace(2)});
#endif
    try {
        auto prog = program::build_program(eng, g.t, cfg, false, false);
        std::ostringstream md, fl;
        for (auto* n : prog->get_processing_order()) {
            md << "primitive: " << n->id() << "(unique_id:" << n->get_unique_id() << ") restricted list: ";
            for (auto uid : n->get_memory_dependencies()) {
                md << uid << ",";
            }
            md << "\n";
            fl << n->id() << " pool_root=" << n->is_pool_class_root() << " alias_root_uid=" << (n->has_alias_pool_root() ? n->get_alias_pool_root_uid() : 0u)
               << " has_alias_root=" << n->has_alias_pool_root() << " share=" << n->can_share_buffer() << " cbo=" << n->can_be_optimized() << "\n";
        }
        write(dir + "/" + tag + ".memdeps.txt", md.str());
        write(dir + "/" + tag + ".flags.txt", fl.str());
        network net(prog, 0);
        int variant = 1;
        for (const auto& in : g.inputs) {
            net.set_input_data(in.first, fill_f16(eng, in.second, variant++));
        }
        auto outs = net.execute();
        std::ostringstream out;
        for (const auto& id : g.outs) {
            auto mem = outs.at(id).get_memory();
            mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
            out << id << ":";
            for (size_t i = 0; i < lock.size(); ++i) {
                out << " " << lock[i];
            }
            out << "\n";
        }
        write(dir + "/" + tag + ".out.txt", out.str());
#ifdef GPU_DEBUG_CONFIG
        std::ostringstream tr;
        for (const auto& rec : net.get_alloc_trace_records()) {
            tr << rec.node_id << ":" << rec.port << " " << rec.bytes << " pooled=" << rec.pooled << " " << rec.reason << "\n";
        }
        write(dir + "/" + tag + ".trace.txt", tr.str());
#endif
    } catch (const std::exception& e) {
        write(dir + "/" + tag + ".memdeps.txt", std::string("build_or_run_failed: ") + e.what() + "\n");
    }
}

}  // namespace

TEST(mx6_dump, DISABLED_corpus) {
    const char* dir = std::getenv("OV_GPU_MX6_DUMP_DIR");
    ASSERT_NE(dir, nullptr) << "set OV_GPU_MX6_DUMP_DIR";
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        write(std::string(dir) + "/NO_IMMAD.txt", "no oneDNN device: not covered\n");
        GTEST_SKIP() << "the oneDNN in-place sum needs a oneDNN device (not covered)";
    }
    struct config_item {
        const char* tag;
        bool concat, dyn, sum, unified;
    };
    const std::vector<config_item> configs = {{"legacy", false, false, false, false}, {"p1bs", true, false, false, false}, {"p1all", true, true, true, false}, {"uni", false, false, false, true}};
    const std::vector<std::function<graph_item(engine&)>> makers = {
        [](engine& e) { return tb12_graph(e, true); }, [](engine& e) { return tb12_graph(e, false); }, intersect_graph, fc_chain_graph, fc_chain_mid_graph};
    for (const auto& mk : makers) {
        for (const auto& c : configs) {
            auto g = mk(eng);   // the optimizer rewrites the topology in place: a fresh one per run
            dump_one(eng, dir, g.name + "." + c.tag, g, c.concat, c.dyn, c.sum, c.unified);
        }
    }
}
