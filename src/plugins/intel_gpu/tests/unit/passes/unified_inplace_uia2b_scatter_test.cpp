// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-2b-scatter: sub-switch enable_scatter_inplace_nocopy. With it on (and enable_inplace_conflict_resolution, in_order, non-body program) a DYNAMIC
// ScatterUpdate / ScatterElementsUpdate(NONE) / ScatterNDUpdate writes in place into the buffer of dep(0) and skips its copy stage when war_safe proves
// that dep(0) has no later reader. The conditional-skip view of the empty-update round is kept (allow_empty_noop_view). With the switch off the HEAD
// behaviour is untouched.
//
// Static scatter nodes and SliceScatter are NOT part of this slice: they are not runtime-skippable envelope members, so the legacy pool restrictions
// would need a pass_manager.h hook outside the slice whitelist (follow-up).

#include "test_utils.h"

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/scatter_update.hpp"
#include "intel_gpu/primitives/scatter_elements_update.hpp"
#include "intel_gpu/primitives/scatter_nd_update.hpp"

#include "program_node.h"
#include "primitive_inst.h"
#include "inplace_contract.h"
#include "scatter_update_inst.h"
#include "alias_validation.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cldnn;
using namespace ::tests;

namespace {

enum class Kind { su, se, nd };

const char* kind_name(Kind k) {
    switch (k) {
    case Kind::su: return "ScatterUpdate";
    case Kind::se: return "ScatterElementsUpdate";
    case Kind::nd: return "ScatterNDUpdate";
    }
    return "?";
}

constexpr int64_t kCols = 16;

struct Opts {
    bool nocopy = true;
    bool oooq = false;
    bool src_is_input = false;
    bool sc_is_output = false;
    bool sum_reduction = false;
    std::vector<bool> late_reader{false};  // per chain: a reader of dep(0) that runs after the scatter
};

ExecutionConfig make_cfg(engine& eng, const Opts& o) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    if (o.nocopy) {
        config.set_property(ov::intel_gpu::enable_scatter_inplace_nocopy(true));
    }
    if (o.oooq) {
        config.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
        config.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
    } else {
        config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    }
    return config;
}

layout dyn_in() { return layout{ov::PartialShape{-1, kCols}, data_types::f32, format::bfyx}; }
layout dyn_upd() { return layout{ov::PartialShape{-1, kCols}, data_types::f32, format::bfyx}; }
layout dyn_idx(Kind k) {
    switch (k) {
    case Kind::su: return layout{ov::PartialShape{-1}, data_types::i32, format::bfyx};
    case Kind::se: return layout{ov::PartialShape{-1, kCols}, data_types::i32, format::bfyx};
    case Kind::nd: return layout{ov::PartialShape{-1, 1}, data_types::i32, format::bfyx};
    }
    return {};
}

void add_scatter(topology& t, Kind k, const Opts& o, const std::string& id, const std::string& src, const std::string& idx, const std::string& upd) {
    switch (k) {
    case Kind::su:
        t.add(scatter_update(id, input_info(src), input_info(idx), input_info(upd), 0));
        break;
    case Kind::se:
        t.add(scatter_elements_update(id, input_info(src), input_info(idx), input_info(upd), 0,
                                      o.sum_reduction ? ov::op::v12::ScatterElementsUpdate::Reduction::SUM : ov::op::v12::ScatterElementsUpdate::Reduction::NONE,
                                      true));
        break;
    case Kind::nd:
        t.add(scatter_nd_update(id, input_info(src), input_info(idx), input_info(upd), 2));
        break;
    }
}

topology make_topology(Kind k, const Opts& o) {
    topology t;
    for (size_t c = 0; c < o.late_reader.size(); ++c) {
        const auto s = std::to_string(c);
        t.add(input_layout("in" + s, dyn_in()));
        t.add(input_layout("idx" + s, dyn_idx(k)));
        t.add(input_layout("upd" + s, dyn_upd()));
        std::string src = "in" + s;
        if (!o.src_is_input) {
            t.add(activation("src" + s, input_info("in" + s), activation_func::abs));
            src = "src" + s;
        }
        add_scatter(t, k, o, "sc" + s, src, "idx" + s, "upd" + s);
        if (!o.sc_is_output) {
            t.add(reorder("out" + s, input_info("sc" + s), format::bfyx, data_types::f16));
        }
        if (o.late_reader[c]) {
            t.add(eltwise("late" + s, {input_info(src), input_info("sc" + s)}, eltwise_mode::sum));
        }
    }
    return t;
}

struct Round {
    int64_t rows = 8;
    int64_t k = 3;
    int seed = 1;
    bool duplicates = false;
};

struct Data {
    std::vector<float> in;
    std::vector<int32_t> idx;
    std::vector<float> upd;
    int64_t rows = 0;
    int64_t k = 0;
};

Data make_data(Kind kind, const Round& r) {
    Data d;
    d.rows = r.rows;
    d.k = r.k;
    d.in.resize(static_cast<size_t>(r.rows * kCols));
    for (size_t i = 0; i < d.in.size(); ++i) {
        d.in[i] = static_cast<float>(static_cast<int>((i * 7 + r.seed * 3) % 11) - 5);
    }
    d.upd.resize(static_cast<size_t>(r.k * kCols));
    for (size_t i = 0; i < d.upd.size(); ++i) {
        d.upd[i] = static_cast<float>(static_cast<int>((i * 5 + r.seed) % 13) + 20);
    }
    if (kind == Kind::se) {
        d.idx.resize(static_cast<size_t>(r.k * kCols));
        for (int64_t kk = 0; kk < r.k; ++kk) {
            for (int64_t j = 0; j < kCols; ++j) {
                d.idx[static_cast<size_t>(kk * kCols + j)] = static_cast<int32_t>((kk + j + r.seed) % r.rows);
            }
        }
        if (r.duplicates && r.k >= 2) {
            for (int64_t j = 0; j < kCols; ++j) {
                d.idx[static_cast<size_t>(kCols + j)] = d.idx[static_cast<size_t>(j)];
                d.upd[static_cast<size_t>(kCols + j)] = d.upd[static_cast<size_t>(j)];
            }
        }
    } else {
        d.idx.resize(static_cast<size_t>(r.k));
        for (int64_t kk = 0; kk < r.k; ++kk) {
            d.idx[static_cast<size_t>(kk)] = static_cast<int32_t>((kk + r.seed) % r.rows);
        }
        if (r.duplicates && r.k >= 2) {
            d.idx[1] = d.idx[0];
            for (int64_t j = 0; j < kCols; ++j) {
                d.upd[static_cast<size_t>(kCols + j)] = d.upd[static_cast<size_t>(j)];
            }
        }
    }
    return d;
}

std::vector<float> reference(Kind kind, const Data& d, bool abs_src) {
    std::vector<float> out = d.in;
    if (abs_src) {
        for (auto& v : out) {
            v = std::fabs(v);
        }
    }
    for (int64_t kk = 0; kk < d.k; ++kk) {
        for (int64_t j = 0; j < kCols; ++j) {
            const auto row = kind == Kind::se ? d.idx[static_cast<size_t>(kk * kCols + j)] : d.idx[static_cast<size_t>(kk)];
            out[static_cast<size_t>(row * kCols + j)] = d.upd[static_cast<size_t>(kk * kCols + j)];
        }
    }
    return out;
}

layout idx_layout(Kind kind, int64_t k) {
    switch (kind) {
    case Kind::su: return layout{ov::PartialShape{k}, data_types::i32, format::bfyx};
    case Kind::se: return layout{ov::PartialShape{k, kCols}, data_types::i32, format::bfyx};
    case Kind::nd: return layout{ov::PartialShape{k, 1}, data_types::i32, format::bfyx};
    }
    return {};
}

memory::ptr make_mem(engine& eng, const layout& l) {
    if (l.count() == 0) {
        auto big = eng.allocate_memory(layout{ov::PartialShape{16}, l.data_type, format::bfyx});
        return eng.reinterpret_buffer(*big, l);
    }
    return eng.allocate_memory(l);
}

template <typename T>
void fill(memory::ptr m, const std::vector<T>& v) {
    if (m->get_layout().count() == 0) {
        return;
    }
    mem_lock<T> l(m, get_test_stream());
    ASSERT_EQ(l.size(), v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        l[i] = v[i];
    }
}

void set_inputs(network& net, engine& eng, Kind kind, size_t chain, const Data& d, memory::ptr* in_mem_out = nullptr) {
    const auto s = std::to_string(chain);
    auto in = eng.allocate_memory(layout{ov::PartialShape{d.rows, kCols}, data_types::f32, format::bfyx});
    fill<float>(in, d.in);
    auto idx = make_mem(eng, idx_layout(kind, d.k));
    fill<int32_t>(idx, d.idx);
    auto upd = make_mem(eng, layout{ov::PartialShape{d.k, kCols}, data_types::f32, format::bfyx});
    fill<float>(upd, d.upd);
    net.set_input_data("in" + s, in);
    net.set_input_data("idx" + s, idx);
    net.set_input_data("upd" + s, upd);
    if (in_mem_out) {
        *in_mem_out = in;
    }
}

std::vector<float> read_f16(memory::ptr m) {
    std::vector<float> r;
    mem_lock<ov::float16> l(m, get_test_stream());
    for (size_t i = 0; i < l.size(); ++i) {
        r.push_back(static_cast<float>(l[i]));
    }
    return r;
}
std::vector<float> read_f32(memory::ptr m) {
    std::vector<float> r;
    mem_lock<float> l(m, get_test_stream());
    for (size_t i = 0; i < l.size(); ++i) {
        r.push_back(l[i]);
    }
    return r;
}

bool aliased(network& net, engine& eng, const std::string& id) {
    auto inst = net.get_primitive(id);
    return eng.is_the_same_buffer(inst->dep_memory(0), inst->output_memory(0));
}

// number of kernels the last execute() of the instance enqueued
size_t executed_kernels(network& net, const std::string& id) {
    auto inst = net.get_primitive(id);
    const auto info = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params());
    const auto& e = info.get_entries();
    if (e.empty()) {
        return 0;
    }
    return static_cast<size_t>(std::count(e.begin(), e.end(), ' ')) + 1;
}

const port_binding_spec& spec_of(network& net, const std::string& id) {
    return net.get_program()->get_node(id).get_port_binding(0);
}

network::ptr build(engine& eng, Kind kind, const Opts& o) {
    auto t = make_topology(kind, o);
    return get_network(eng, t, make_cfg(eng, o), get_test_stream_ptr(), false);
}

// Runs the rounds for all chains, checks every output against the host reference; alias/kernel-count expectations per chain are given by `alias_of`.
void run_rounds(network& net, engine& eng, Kind kind, const Opts& o, const std::vector<Round>& rounds, const std::vector<bool>& alias_of) {
    for (size_t ri = 0; ri < rounds.size(); ++ri) {
        const auto& r = rounds[ri];
        std::vector<Data> ds;
        memory::ptr in_mem;
        for (size_t c = 0; c < o.late_reader.size(); ++c) {
            Round rc = r;
            rc.seed += static_cast<int>(c) * 5;
            ds.push_back(make_data(kind, rc));
            set_inputs(net, eng, kind, c, ds.back(), c == 0 ? &in_mem : nullptr);
        }
        const auto before_in = o.src_is_input ? read_f32(in_mem) : std::vector<float>{};
        auto outs = net.execute();
        for (size_t c = 0; c < o.late_reader.size(); ++c) {
            const auto s = std::to_string(c);
            const auto ref = reference(kind, ds[c], !o.src_is_input);
            const auto got = o.sc_is_output ? read_f32(outs.at("sc" + s).get_memory()) : read_f16(outs.at("out" + s).get_memory());
            ASSERT_EQ(got.size(), ref.size()) << kind_name(kind) << " round " << ri;
            for (size_t i = 0; i < ref.size(); ++i) {
                ASSERT_EQ(got[i], ref[i]) << kind_name(kind) << " chain " << c << " round " << ri << " at " << i;
            }
            if (o.late_reader[c]) {
                const auto late = read_f32(outs.at("late" + s).get_memory());
                ASSERT_EQ(late.size(), ref.size());
                for (size_t i = 0; i < ref.size(); ++i) {
                    const float src_v = o.src_is_input ? ds[c].in[i] : std::fabs(ds[c].in[i]);
                    ASSERT_EQ(late[i], src_v + ref[i]) << kind_name(kind) << " late reader chain " << c << " round " << ri << " at " << i;
                }
            }
            if (r.k > 0 && c < alias_of.size()) {
                EXPECT_EQ(aliased(net, eng, "sc" + s), alias_of[c]) << kind_name(kind) << " chain " << c << " round " << ri;
                EXPECT_EQ(executed_kernels(net, "sc" + s), alias_of[c] ? 1u : 2u) << kind_name(kind) << " chain " << c << " round " << ri;
            }
        }
        if (o.src_is_input) {
            EXPECT_EQ(read_f32(in_mem), before_in) << "the user visible input must never be written";
        }
    }
}

const std::vector<Round> kStable = {{8, 3, 1, false}, {8, 3, 2, false}, {8, 3, 3, false}};
const std::vector<Round> kGrowShrink = {{8, 3, 1, false}, {16, 5, 2, false}, {8, 3, 3, false}, {4, 2, 4, false}, {16, 6, 5, false}};
const std::vector<Round> kEmptyAlternation = {{8, 3, 1, false}, {8, 0, 2, false}, {8, 3, 3, false}, {8, 0, 4, false}, {8, 0, 5, false}, {12, 4, 6, false}};

class scatter_nocopy_kinds : public ::testing::TestWithParam<Kind> {};
INSTANTIATE_TEST_SUITE_P(uia2b_scatter,
                         scatter_nocopy_kinds,
                         ::testing::Values(Kind::su, Kind::se, Kind::nd),
                         [](const ::testing::TestParamInfo<Kind>& i) { return std::string(kind_name(i.param)); });

std::string vetoed_why(network& net) {
    const auto* rep = net.get_program()->get_inplace_conflict_report();
    return rep ? rep->summary() : std::string("no report");
}

}  // namespace

// T1: switch off = HEAD
TEST_P(scatter_nocopy_kinds, T1_switch_off_is_head_behaviour) {
    auto& eng = get_test_engine();
    Opts o;
    o.nocopy = false;
    auto net = build(eng, GetParam(), o);
    EXPECT_EQ(spec_of(*net, "sc0").relation, alias_relation::view);
    run_rounds(*net, eng, GetParam(), o, kStable, {false});
}

// T2: war_safe keeps the overwrite, the output aliases dep(0), the copy kernel is not enqueued, result equals the reference
TEST_P(scatter_nocopy_kinds, T2_nocopy_binding_skips_copy_and_is_correct) {
    auto& eng = get_test_engine();
    Opts o;
    auto net = build(eng, GetParam(), o);
    ASSERT_EQ(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional) << vetoed_why(*net);
    EXPECT_TRUE(net->get_program()->get_node("sc0").is_runtime_skippable());
    EXPECT_TRUE(spec_of(*net, "sc0").allow_empty_noop_view);
    run_rounds(*net, eng, GetParam(), o, kStable, {true});
}

// T3: shapes growing and shrinking between rounds
TEST_P(scatter_nocopy_kinds, T3_dynamic_shape_rounds_rebind_alias) {
    auto& eng = get_test_engine();
    Opts o;
    auto net = build(eng, GetParam(), o);
    ASSERT_EQ(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional) << vetoed_why(*net);
    run_rounds(*net, eng, GetParam(), o, kGrowShrink, {true});
}

// T4: empty-update rounds stay a view, non-empty rounds in between are in place again
TEST_P(scatter_nocopy_kinds, T4_empty_and_non_empty_rounds_alternate) {
    auto& eng = get_test_engine();
    Opts o;
    auto net = build(eng, GetParam(), o);
    ASSERT_EQ(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional) << vetoed_why(*net);
    run_rounds(*net, eng, GetParam(), o, kEmptyAlternation, {true});
    EXPECT_FALSE(net->get_primitive("sc0")->can_be_optimized());
}

// T5: a later reader of dep(0) vetoes the overwrite; the late reader still sees the original dep(0)
TEST_P(scatter_nocopy_kinds, T5_late_reader_of_dep0_vetoes_inplace) {
    auto& eng = get_test_engine();
    Opts o;
    o.late_reader = {true};
    auto net = build(eng, GetParam(), o);
    EXPECT_EQ(spec_of(*net, "sc0").relation, alias_relation::view) << "a vetoed proposal falls back to the conditional-skip view";
    EXPECT_TRUE(net->get_program()->get_node("sc0").is_runtime_skippable());
    run_rounds(*net, eng, GetParam(), o, kEmptyAlternation, {false});
}

// T6: dep(0) is the input_layout (external root): never written
TEST_P(scatter_nocopy_kinds, T6_external_root_dep0_vetoes_inplace_and_input_is_untouched) {
    auto& eng = get_test_engine();
    Opts o;
    o.src_is_input = true;
    auto net = build(eng, GetParam(), o);
    EXPECT_NE(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional);
    run_rounds(*net, eng, GetParam(), o, kStable, {false});
}

// T7: scatters with identical parameters, some in place and some vetoed, share the static impl cache
TEST_P(scatter_nocopy_kinds, T7_same_params_inplace_and_not_inplace_share_impl_cache) {
    auto& eng = get_test_engine();
    Opts o;
    o.late_reader = {false, true, false, true};
    auto net = build(eng, GetParam(), o);
    ASSERT_EQ(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional) << vetoed_why(*net);
    EXPECT_NE(spec_of(*net, "sc1").relation, alias_relation::overwrite_optional);
    EXPECT_EQ(spec_of(*net, "sc2").relation, alias_relation::overwrite_optional);
    EXPECT_NE(spec_of(*net, "sc3").relation, alias_relation::overwrite_optional);
    run_rounds(*net, eng, GetParam(), o, kGrowShrink, {true, false, true, false});
}

// T8: switch on and off give identical outputs (duplicate updates of equal value included)
TEST_P(scatter_nocopy_kinds, T8_on_off_outputs_are_identical_including_duplicate_updates) {
    auto& eng = get_test_engine();
    const std::vector<Round> rounds = {{8, 4, 1, true}, {8, 0, 2, false}, {16, 5, 3, true}, {8, 4, 4, true}};
    std::vector<std::vector<float>> outs_by_mode[2];
    for (int mode = 0; mode < 2; ++mode) {
        Opts o;
        o.nocopy = mode == 1;
        auto net = build(eng, GetParam(), o);
        for (const auto& r : rounds) {
            const auto d = make_data(GetParam(), r);
            set_inputs(*net, eng, GetParam(), 0, d);
            auto outs = net->execute();
            outs_by_mode[mode].push_back(read_f16(outs.at("out0").get_memory()));
            EXPECT_EQ(outs_by_mode[mode].back(), reference(GetParam(), d, true));
        }
    }
    EXPECT_EQ(outs_by_mode[0], outs_by_mode[1]);
}

// T9: network output scatter: no proposal
TEST_P(scatter_nocopy_kinds, T9_network_output_is_never_inplace) {
    auto& eng = get_test_engine();
    Opts o;
    o.sc_is_output = true;
    auto net = build(eng, GetParam(), o);
    EXPECT_NE(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional);
    run_rounds(*net, eng, GetParam(), o, kStable, {false});
}

// T10: out_of_order queue: no proposal
TEST_P(scatter_nocopy_kinds, T10_out_of_order_queue_has_no_proposal) {
    auto& eng = get_test_engine();
    Opts o;
    o.oooq = true;
    auto net = build(eng, GetParam(), o);
    if (net->get_program()->get_config().get_queue_type() != QueueTypes::out_of_order) {
        GTEST_SKIP() << "the queue was forced to in_order; the out_of_order variant does not exist here";
    }
    EXPECT_NE(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional);
    run_rounds(*net, eng, GetParam(), o, kStable, {false});
}

// T11: enable_inplace_conflict_resolution off: the sub-switch is ignored
TEST_P(scatter_nocopy_kinds, T11_conflict_resolution_off_ignores_the_sub_switch) {
    auto& eng = get_test_engine();
    Opts o;
    auto cfg = make_cfg(eng, o);
    cfg.set_property(ov::intel_gpu::enable_inplace_conflict_resolution(false));
    auto t = make_topology(GetParam(), o);
    auto net = get_network(eng, t, cfg, get_test_stream_ptr(), false);
    EXPECT_NE(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional);
    run_rounds(*net, eng, GetParam(), o, kStable, {false});
}

// T12: a reduction reads the destination, only Reduction::NONE is a pure overwrite
TEST(unified_inplace_uia2b_scatter, T12_scatter_elements_reduction_is_not_inplace) {
    auto& eng = get_test_engine();
    Opts o;
    o.sum_reduction = true;
    auto net = build(eng, Kind::se, o);
    EXPECT_NE(spec_of(*net, "sc0").relation, alias_relation::overwrite_optional);
    EXPECT_FALSE(scatter_nocopy::spec_active(net->get_program()->get_node("sc0")));
}

// T13: a static scatter is not part of this slice (follow-up: needs a pass_manager.h restriction hook)
TEST(unified_inplace_uia2b_scatter, T13_static_scatter_is_unchanged) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{8, kCols}, data_types::f32, format::bfyx}));
    t.add(input_layout("idx", layout{ov::PartialShape{3}, data_types::i32, format::bfyx}));
    t.add(input_layout("upd", layout{ov::PartialShape{3, kCols}, data_types::f32, format::bfyx}));
    t.add(activation("src", input_info("in"), activation_func::abs));
    t.add(scatter_update("sc", input_info("src"), input_info("idx"), input_info("upd"), 0));
    t.add(reorder("out", input_info("sc"), format::bfyx, data_types::f16));
    Opts o;
    auto net = get_network(eng, t, make_cfg(eng, o), get_test_stream_ptr(), false);
    EXPECT_NE(net->get_program()->get_node("sc").get_port_binding(0).relation, alias_relation::overwrite_optional);
    EXPECT_FALSE(scatter_nocopy::spec_active(net->get_program()->get_node("sc")));
}
