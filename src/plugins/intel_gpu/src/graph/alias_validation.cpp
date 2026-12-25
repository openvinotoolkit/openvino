// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "alias_validation.h"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <sstream>

#include "assign_inst.h"
#include "concatenation_inst.h"
#include "condition_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "kv_cache_inst.h"
#include "loop_inst.h"
#include "lora_inst.h"
#include "program_helpers.h"
#include "program_node.h"
#include "read_value_inst.h"
#include "shape_of_inst.h"
#include "stateless_kv_inst.h"

namespace cldnn {

namespace {

using tkey = std::pair<const program_node*, uint16_t>;

bool is_inplace_kind(alias_kind k) {
    return k == alias_kind::MUST_INPLACE || k == alias_kind::MAY_INPLACE;
}

// Storage identity written by a persistent / external member (the key of persistent_binding).
storage_key storage_key_of(const program_node& n) {
    storage_key k;
    if (n.is_type<read_value>()) {
        k.k = storage_key::kind::variable;
        k.variable_id = n.as<read_value>().get_primitive()->variable_id;
    } else if (n.is_type<assign>()) {
        k.k = storage_key::kind::variable;
        k.variable_id = n.as<assign>().get_primitive()->variable_id;
    } else if (n.is_type<kv_cache>()) {
        k.k = storage_key::kind::variable;
        k.variable_id = n.as<kv_cache>().get_primitive()->variable_info.variable_id;
    } else if (n.is_type<stateless_kv>() && !n.get_dependencies().empty()) {
        k.k = storage_key::kind::external_node;
        k.node = program_helpers::resolve_buffer_owner(*n.get_dependency_with_port(0).first, program_helpers::view_resolution::settled_only).owner;
    } else {
        k.k = storage_key::kind::external_node;
        k.node = &n;
    }
    return k;
}

bool registered_writer(const alias_analysis& aa, const storage_key& key, const program_node& w) {
    for (const auto& b : aa.persistent_bindings()) {
        if (!(b.key == key)) {
            continue;
        }
        for (const auto& pw : b.writers) {
            if (pw.writer == &w) {
                return true;
            }
        }
    }
    return false;
}

// ------------------------------------------------------------------------------------------------------------------------------
// version set BFS
// ------------------------------------------------------------------------------------------------------------------------------
enum class vstate : uint8_t { EQUAL, CONTAINED, COVERING, COVERING_VIA_SLOT, OVERLAP };

struct vnode {
    tkey t;
    vstate st;
    int32_t parent;
};

}  // namespace

war_result war_safe(const alias_analysis& aa, const exec_axis& axis, const war_query& q) {
    war_result res;
    uint32_t& reasons = res.reasons;
    auto finish = [&]() {
        if (reasons & war_unsafe_mask) {
            res.verdict = war_verdict::Unsafe;
        } else if (reasons & war_unknown_mask) {
            res.verdict = war_verdict::Unknown;
        } else {
            res.verdict = war_verdict::Safe;
        }
        return res;
    };
    if (q.writer == nullptr) {
        reasons |= wr_bad_query;
        return finish();
    }
    const program_node& W = *q.writer;
    const program& prog = W.get_program();

    // the tensors overwritten by W: the dependency it reads in place, or (persistent copy writers) the aliases of the variable storage
    std::vector<tkey> starts;
    const persistent_binding* copy_binding = nullptr;
    if (const auto* b = aa.binding_written_by(W)) {
        for (const auto& w : b->writers) {
            if (w.writer == &W && w.kind == persistent_writer_kind::assign_copy) {
                copy_binding = b;
            }
        }
    }
    if (copy_binding != nullptr) {
        for (const auto& a : copy_binding->aliases) {
            starts.emplace_back(a.first, a.second);
        }
    } else {
        if (q.dep_index < 0 || static_cast<size_t>(q.dep_index) >= W.get_dependencies().size()) {
            reasons |= wr_bad_query;
            return finish();
        }
        const auto dep = W.get_dependency_with_port(static_cast<size_t>(q.dep_index));
        starts.emplace_back(dep.first, static_cast<uint16_t>(std::max(0, dep.second)));
        if (aa.class_of(*dep.first, std::max(0, dep.second)) == nullptr) {
            reasons |= wr_bad_query;
            return finish();
        }
    }

    // 0. program level: the order checks are skipped (not the order independent evidence) when there is no usable axis
    bool order_ok = axis.valid();
    if (prog.get_config().get_queue_type() != QueueTypes::in_order) {
        reasons |= wr_oooq;
        order_ok = false;
    } else if (!axis.valid()) {
        reasons |= wr_no_axis;
    }
    if (prog.is_internal_program() || prog.is_body_program()) {
        reasons |= wr_body_or_internal;
        order_ok = false;
    }

    // 1. writer level
    if (cpu_state(W) != cpu_none) {
        reasons |= wr_cpu_writer;
    }
    if (W.is_in_shape_of_subgraph()) {
        reasons |= wr_shape_of_member;
    }
    if (W.is_type<stateless_kv>()) {
        reasons |= wr_runtime_guarded;   // primitive_inst.cpp keeps a runtime private copy guard
    }
    if (W.is_type<lora>() || aa.tensor_is_opaque(W, q.out_port)) {
        reasons |= wr_opaque;
    }
    const auto wpos = axis.position(W);
    res.writer_pos = wpos ? static_cast<int64_t>(*wpos) : -1;
    if (order_ok && !wpos) {
        reasons |= wr_writer_off_axis;   // no position for the writer: lateness of readers cannot be judged, never Safe
        order_ok = false;
    }

    // 3. version set. A version boundary is an in-place edge or an edge whose member is a registered in-place writer (kv cbo view edge).
    auto is_boundary = [&](const alias_edge& e) {
        if (e.origin == edge_origin::lora) {
            // With empty adapters lora is an identity alias of its input (lora.cpp: _outputs[0] = input_memory_ptr()), not a write: its output
            // is the same version as the input. Keep it in the version set; it is opaque, so the writer is judged Unknown (and downgraded).
            return false;
        }
        if (is_inplace_kind(e.kind)) {
            return true;
        }
        if (const auto* b = aa.binding_written_by(*e.member_node)) {
            for (const auto& w : b->writers) {
                if (w.writer == e.member_node && w.kind == persistent_writer_kind::kv_cache_inplace) {
                    return true;
                }
            }
        }
        return false;
    };
    std::vector<vnode> nodes;
    std::set<std::pair<tkey, vstate>> seen;
    std::vector<size_t> bfs;
    auto push = [&](const tkey& t, vstate st, int32_t parent) {
        if (t.first == &W) {
            return;   // the output of W is the new version
        }
        if (!seen.insert({t, st}).second) {
            return;
        }
        nodes.push_back({t, st, parent});
        bfs.push_back(nodes.size() - 1);
    };
    auto on_path = [&](int32_t from, const tkey& t) {
        for (int32_t i = from; i >= 0; i = nodes[static_cast<size_t>(i)].parent) {
            if (nodes[static_cast<size_t>(i)].t == t) {
                return true;
            }
        }
        return false;
    };
    for (const auto& s : starts) {
        push(s, vstate::EQUAL, -1);
    }
    for (size_t qi = 0; qi < bfs.size(); ++qi) {
        const size_t cur = bfs[qi];
        const tkey t = nodes[cur].t;
        const vstate st = nodes[cur].st;
        // up: t is a member, go to its providers
        for (size_t ei : aa.edges_from(*t.first, t.second)) {
            const auto& e = aa.edges()[ei];
            if (is_boundary(e)) {
                continue;
            }
            vstate nst;
            const bool static_slot = e.origin == edge_origin::concat_slot && e.off == offset_tag::LAYOUT_PADDING && e.act == edge_activity::ALWAYS;
            if (st == vstate::EQUAL || st == vstate::COVERING || st == vstate::COVERING_VIA_SLOT) {
                // COVERING_VIA_SLOT (the only state that allows sibling pruning) is reached only through a static concat slot edge going up;
                // any other edge (view, crop, runtime slot) gives plain COVERING, whose relation to the siblings of a holder is unknown.
                if (static_slot) {
                    nst = vstate::COVERING_VIA_SLOT;
                } else if (st == vstate::COVERING_VIA_SLOT) {
                    nst = vstate::COVERING;
                } else {
                    nst = e.off == offset_tag::ZERO ? st : vstate::COVERING;
                }
            } else {
                nst = vstate::OVERLAP;
            }
            const tkey pt{e.provider_node, e.provider_port};
            if (on_path(static_cast<int32_t>(cur), pt)) {
                continue;   // the provider is where this walk came from (or an ancestor on it); re-entering it as OVERLAP would defeat sibling pruning
            }
            push(pt, nst, static_cast<int32_t>(cur));
        }
        // down: t is a provider, go to its members
        for (size_t ei : aa.edges_into(*t.first, t.second)) {
            const auto& e = aa.edges()[ei];
            if (is_boundary(e)) {
                continue;
            }
            const tkey m{e.member_node, e.member_port};
            if (on_path(static_cast<int32_t>(cur), m)) {
                continue;   // reached already, through the chain that led here
            }
            if (st == vstate::COVERING_VIA_SLOT && e.origin == edge_origin::concat_slot && e.off == offset_tag::LAYOUT_PADDING && e.act == edge_activity::ALWAYS) {
                continue;   // static sibling slots do not intersect the slot the walk came from
            }
            push(m, (st == vstate::COVERING || st == vstate::COVERING_VIA_SLOT || st == vstate::OVERLAP) ? vstate::OVERLAP : vstate::CONTAINED, static_cast<int32_t>(cur));
        }
    }
    std::set<tkey> version;
    for (const auto& n : nodes) {
        version.insert(n.t);
    }

    // 2. External / persistent roots the overwritten tensor depends on (upstream closure, crosses in-place edges)
    {
        std::set<const program_node*> done;
        auto check_root = [&](const program_node& rn) {
            if (!done.insert(&rn).second || !program_helpers::is_external_buffer_root(rn)) {
                return;
            }
            if (registered_writer(aa, storage_key_of(rn), W)) {
                return;
            }
            reasons |= is_persistent_type(rn) ? wr_persistent_unregistered : wr_external_root;
            bool in_version = false;
            for (const auto& vt : version) {
                if (vt.first == &rn) {
                    in_version = true;
                    break;
                }
            }
            if (!in_version) {
                reasons |= wr_via_upstream_inplace;
            }
        };
        // only what the overwritten tensor physically depends on counts: allocators / external roots reached by walking UP the provider
        // edges from every start (in-place edges and version boundaries are crossed on purpose: an upstream in-place chain still ends in
        // that root), plus external-root members of the version set. Members that are only downstream of P (views / slots of P) do not.
        std::set<tkey> up_seen;
        std::vector<tkey> up_queue;
        for (const auto& s : starts) {
            if (up_seen.insert(s).second) {
                up_queue.push_back(s);
            }
        }
        for (size_t i = 0; i < up_queue.size(); ++i) {
            const tkey t = up_queue[i];
            if (program_helpers::is_external_buffer_root(*t.first)) {
                check_root(*t.first);
            } else if (const alias_class* k = aa.class_of(*t.first, t.second)) {
                for (const auto& m : k->members) {
                    if (m.node == t.first && m.id.space == tensor_space::OUTPUT && m.id.index == t.second && m.role == alias_role::allocator) {
                        check_root(*m.node);
                        break;
                    }
                }
            }
            for (size_t ei : aa.edges_from(*t.first, t.second)) {
                const auto& e = aa.edges()[ei];
                const tkey pt{e.provider_node, e.provider_port};
                if (up_seen.insert(pt).second) {
                    up_queue.push_back(pt);
                }
            }
        }
        for (const auto& vt : version) {
            if (program_helpers::is_external_buffer_root(*vt.first)) {
                check_root(*vt.first);
            }
        }
    }

    // member checks
    for (const auto& vt : version) {
        const program_node& n = *vt.first;
        if (aa.tensor_is_opaque(n, vt.second)) {
            reasons |= wr_opaque;
        }
        if (cpu_state(n) != cpu_none) {
            reasons |= wr_cpu_member;
        }
        if (n.is_in_shape_of_subgraph()) {
            reasons |= wr_shape_of_member;
        }
        if (program_helpers::is_or_becomes_output(n)) {
            reasons |= wr_visible_version;   // virtual last reader
        }
    }

    // 4. readers
    bool any_reader = false;
    auto witness = [&](const program_node& u, std::optional<uint32_t> pu, const tkey& via) {
        if (res.witnesses.size() < 4) {
            res.witnesses.push_back({&u, pu ? static_cast<int64_t>(*pu) : -1, via.first, via.second});
        }
    };
    for (const auto& vt : version) {
        aa.for_each_tensor_user(*vt.first, vt.second, [&](const program_node& u, size_t d) {
            if (u.is_type<shape_of>()) {
                return;
            }
            if (&u == &W) {
                const bool is_the_inplace_read = copy_binding != nullptr || (starts.size() == 1 && vt.first == starts[0].first &&
                                                                              vt.second == starts[0].second && static_cast<int32_t>(d) == q.dep_index);
                if (is_the_inplace_read) {
                    return;
                }
                reasons |= wr_self_read_other_port;   // the writer also reads the class through another port
                witness(u, wpos, vt);
                return;
            }
            any_reader = true;
            if (cpu_state(u) != cpu_none) {
                reasons |= wr_cpu_reader;
                return;
            }
            if (u.is_in_shape_of_subgraph()) {
                reasons |= wr_shape_of_subgraph_reader;
                return;
            }
            if (u.is_type<loop>() || u.is_type<condition>()) {
                reasons |= wr_ctrl_flow_reader;
                return;
            }
            if (!order_ok) {
                return;
            }
            const auto pu = axis.position(u);
            if (!pu) {
                reasons |= wr_reader_off_axis;
                return;
            }
            if (wpos && *pu > *wpos) {
                reasons |= wr_late_reader;
                witness(u, pu, vt);
            }
        });
    }
    if (!any_reader && !(reasons & (war_unsafe_mask | war_unknown_mask))) {
        reasons |= wr_no_other_reader;
    }
    return finish();
}

std::vector<war_query> enumerate_inplace_writers(const alias_analysis& aa) {
    std::vector<war_query> out;
    std::set<std::pair<const program_node*, int32_t>> seen;
    for (const auto& e : aa.edges()) {
        if (!is_inplace_kind(e.kind) || e.dep_index < 0) {
            continue;
        }
        if (seen.insert({e.member_node, e.dep_index}).second) {
            out.push_back(war_query{e.member_node, e.dep_index, e.member_port});
        }
    }
    for (const auto& b : aa.persistent_bindings()) {
        for (const auto& w : b.writers) {
            // assign (copy writer) and kv_cache (always counted as in place, also when it is a cbo node with only a view edge)
            const bool counted = w.kind == persistent_writer_kind::assign_copy || w.kind == persistent_writer_kind::kv_cache_inplace;
            if (counted && seen.insert({w.writer, 0}).second) {
                out.push_back(war_query{w.writer, 0, w.port});
            }
        }
    }
    return out;
}

const alias_edge* inplace_edge_of(const alias_analysis& aa, const war_query& q) {
    if (q.writer == nullptr) {
        return nullptr;
    }
    for (size_t ei : aa.edges_from(*q.writer, q.out_port)) {
        const auto& e = aa.edges()[ei];
        if (is_inplace_kind(e.kind) && e.dep_index == q.dep_index) {
            return &e;
        }
    }
    return nullptr;
}

const char* to_string(war_verdict v) {
    switch (v) {
    case war_verdict::Safe:
        return "Safe";
    case war_verdict::Unsafe:
        return "Unsafe";
    case war_verdict::Unknown:
        return "Unknown";
    }
    return "?";
}

namespace {

// covers onednn_mul as well as onednn_sum (the executor vetoes mul_inplace).
constexpr bool k_mul_actions_executed = true;

struct planned_writer {
    war_query q;
    edge_origin origin;
    uint32_t pos;
};

std::vector<planned_writer> collect_planned_writers(const alias_analysis& aa, const exec_axis& axis, bool include_hypothetical, bool with_mul) {
    std::vector<planned_writer> w;
    for (const auto& q : enumerate_inplace_writers(aa)) {
        const alias_edge* e = inplace_edge_of(aa, q);
        if (e == nullptr || q.writer == nullptr) {
            continue;   // persistent copy writers (assign) are not handled
        }
        const bool ok = e->origin == edge_origin::onednn_sum || (with_mul && e->origin == edge_origin::onednn_mul) ||
                        (include_hypothetical && e->origin == edge_origin::hypothetical);
        // a dynamic node: its sum is always not_supported; a dynamic mul_inplace is out of scope
        if (!ok || q.writer->is_dynamic()) {
            continue;
        }
        const auto pos = axis.position(*q.writer);
        w.push_back({q, e->origin, pos ? *pos : std::numeric_limits<uint32_t>::max()});
    }
    std::sort(w.begin(), w.end(), [](const planned_writer& a, const planned_writer& b) {
        if (a.pos != b.pos) {
            return a.pos < b.pos;
        }
        if (a.q.writer->get_unique_id() != b.q.writer->get_unique_id()) {
            return a.q.writer->get_unique_id() < b.q.writer->get_unique_id();
        }
        return a.q.dep_index < b.q.dep_index;
    });
    return w;
}

}  // namespace

inplace_conflict_plan plan_inplace_conflict_resolution(const alias_analysis& aa, const exec_axis& axis, bool include_hypothetical) {
    inplace_conflict_plan plan;
    // Origin-based filtering: mul actions are planned (and counted) in every slice; whether they are executed is the executor's business.
    const auto writers = collect_planned_writers(aa, axis, include_hypothetical, /*with_mul=*/true);
    uint32_t first_downgrade_pos = std::numeric_limits<uint32_t>::max();
    bool any_downgrade = false;
    for (const auto& w : writers) {
        inplace_conflict_action a;
        a.writer = w.q.writer;
        a.mem_dep = w.q.dep_index;
        a.origin = w.origin;
        a.r = war_safe(aa, axis, w.q);
        if (a.r.verdict == war_verdict::Safe) {
            a.why = war_downgrade_reason::none;
        } else if (a.r.verdict == war_verdict::Unsafe) {
            a.why = war_downgrade_reason::unsafe;
        } else {
            // The caller excludes the program-level causes; seeing one (or a malformed query) here is an implementation defect (Debug assert).
            // A writer without a position on a valid axis is a legitimate node-level Unknown: downgraded, no assert.
            OPENVINO_DEBUG_ASSERT((a.r.reasons & (war_program_level_mask | wr_bad_query)) == 0,
                                  "[GPU] in-place conflict planner: program-level or malformed verdict for ", a.writer->id(), " reasons (decimal) ", a.r.reasons);
            a.why = war_downgrade_reason::node_unknown;
        }
        // An Unsafe verdict that only rests on the external / persistent root reached through an upstream in-place edge, with an
        // earlier downgrade in the plan (upper bound: the crossed edge is not checked to belong to that writer)
        if (a.why == war_downgrade_reason::unsafe && (a.r.reasons & war_unsafe_mask & ~(wr_external_root | wr_persistent_unregistered)) == 0 &&
            (a.r.reasons & wr_via_upstream_inplace) != 0 && any_downgrade && first_downgrade_pos < w.pos) {
            ++plan.via_upstream_after_downgrade;
        }
        if (a.why != war_downgrade_reason::none) {
            any_downgrade = true;
            first_downgrade_pos = std::min(first_downgrade_pos, w.pos);
        }
        plan.actions.push_back(std::move(a));
    }
    return plan;
}

std::vector<inplace_conflict_action> find_unsafe_surviving_inplace_writers(const alias_analysis& aa, const exec_axis& axis, bool include_hypothetical) {
    std::vector<inplace_conflict_action> out;
    for (const auto& w : collect_planned_writers(aa, axis, include_hypothetical, /*with_mul=*/k_mul_actions_executed)) {
        auto r = war_safe(aa, axis, w.q);
        if (r.verdict == war_verdict::Safe) {
            continue;
        }
        inplace_conflict_action a;
        a.writer = w.q.writer;
        a.mem_dep = w.q.dep_index;
        a.origin = w.origin;
        a.why = r.verdict == war_verdict::Unsafe ? war_downgrade_reason::unsafe : war_downgrade_reason::node_unknown;
        a.r = std::move(r);
        out.push_back(std::move(a));
    }
    return out;
}

const char* to_string(war_downgrade_reason r) {
    switch (r) {
    case war_downgrade_reason::none:
        return "none";
    case war_downgrade_reason::unsafe:
        return "unsafe";
    case war_downgrade_reason::node_unknown:
        return "node_unknown";
    case war_downgrade_reason::no_axis:
        return "no_axis";
    }
    return "?";
}

const char* to_string(edge_origin o) {
    switch (o) {
    case edge_origin::concat_slot:
        return "concat_slot";
    case edge_origin::view:
        return "view";
    case edge_origin::onednn_sum:
        return "onednn_sum";
    case edge_origin::onednn_mul:
        return "onednn_mul";
    case edge_origin::kv_cache:
        return "kv_cache";
    case edge_origin::stateless_kv:
        return "stateless_kv";
    case edge_origin::lora:
        return "lora";
    case edge_origin::hypothetical:
        return "hypothetical";
    }
    return "?";
}

const char* to_string(program_skip_reason r) {
    switch (r) {
    case program_skip_reason::none:
        return "none";
    case program_skip_reason::legacy_mode:
        return "legacy_mode";
    case program_skip_reason::no_candidates:
        return "no_candidates";
    case program_skip_reason::internal:
        return "internal";
    case program_skip_reason::body:
        return "body";
    case program_skip_reason::oooq:
        return "oooq";
    }
    return "?";
}

std::string inplace_conflict_report::summary() const {
    std::ostringstream os;
    os << "[inplace_conflict] skipped=" << (skipped_reason == program_skip_reason::none ? "-" : to_string(skipped_reason)) << " candidates=" << candidates << " kept=" << kept
       << " downgraded=" << entries.size() << " program_level_skipped=" << program_level_skipped
       << " via_upstream_after_downgrade=" << via_upstream_after_downgrade << " no_edge=" << no_edge
       << " unsafe_all_witnesses_cbo=" << unsafe_all_witnesses_cbo;
    for (const auto& kv : downgrade_bits) {
        int bit = 0;
        while (bit < 31 && !((kv.first >> bit) & 1U)) {
            ++bit;
        }
        os << " bit" << bit << "=" << kv.second;
    }
    for (const auto& e : entries) {
        os << "\n  downgrade " << e.writer_id << " dep " << e.mem_dep << " " << to_string(e.origin) << " " << to_string(e.why) << " reasons=0x"
           << std::hex << e.reasons << std::dec;
    }
    return os.str();
}

}  // namespace cldnn
