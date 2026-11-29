// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "alias_validation.h"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <unordered_set>

#include "assign_inst.h"
#include "concatenation_inst.h"
#include "condition_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "kv_cache_inst.h"
#include "loop_inst.h"
#include "lora_inst.h"
#include "mutable_data_inst.h"
#include "primitive_type.h"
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

bool is_must_kind(alias_kind k) {
    return k == alias_kind::MUST_VIEW || k == alias_kind::MUST_INPLACE || k == alias_kind::MUST_SUBREGION;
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
// version set BFS (Appendix B2)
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

    // the tensors overwritten by W: the dependency it reads in place, or (persistent copy writers, N1) the aliases of the variable storage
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
                continue;   // P-2: the provider is where this walk came from (or an ancestor on it); re-entering it as OVERLAP would defeat sibling pruning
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

    // 2. R4: external / persistent roots the overwritten tensor depends on (upstream closure, crosses in-place edges)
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
        // N2: only what the overwritten tensor physically depends on counts: allocators / external roots reached by walking UP the provider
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
            reasons |= wr_visible_version;   // R5a: virtual last reader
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
                reasons |= wr_self_read_other_port;   // F11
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

const char* to_string(rule_id id) {
    switch (id) {
    case rule_id::R1:
        return "R1";
    case rule_id::R2:
        return "R2";
    case rule_id::R5b:
        return "R5b";
    case rule_id::R5c:
        return "R5c";
    case rule_id::V0:
        return "V0";
    case rule_id::V1:
        return "V1";
    case rule_id::V2:
        return "V2";
    case rule_id::V3:
        return "V3";
    }
    return "?";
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

size_t alias_validation_report::defect_count() const {
    size_t n = 0;
    for (const auto& kv : counts) {
        if (kv.first.second == severity::defect) {
            n += kv.second;
        }
    }
    return n;
}

size_t alias_validation_report::war_count(war_verdict v) const {
    size_t n = 0;
    for (const auto& w : war) {
        n += w.r.verdict == v ? 1 : 0;
    }
    return n;
}

std::string alias_validation_report::summary() const {
    std::ostringstream os;
    os << "[alias_validation] ran=" << ran;
    if (!skipped_reason.empty()) {
        os << " skipped=" << skipped_reason;
    }
    os << " axis=" << static_cast<int>(axis.get_status()) << " writers=" << war.size() << " (safe=" << war_count(war_verdict::Safe)
       << " unsafe=" << war_count(war_verdict::Unsafe) << " unknown=" << war_count(war_verdict::Unknown) << ")";
    for (const auto& kv : counts) {
        os << " " << to_string(kv.first.first) << (kv.first.second == severity::defect ? "/D=" : kv.first.second == severity::war ? "/W=" : "/I=")
           << kv.second;
    }
    return os.str();
}

// ------------------------------------------------------------------------------------------------------------------------------
// compile-time rules
// ------------------------------------------------------------------------------------------------------------------------------
namespace {

struct role_flags {
    bool view = false, slot = false, holder = false, inplace_w = false, inplace_t = false, out = false, ext = false, persist = false, soc = false,
         soc_shape_of = false;
    bool view_static = true, slot_static = true;
};

size_t tensor_bytes(const program_node& n, size_t port, bool& known) {
    if (!n.is_all_valid_output_layouts()) {
        known = false;
        return 0;
    }
    const auto& layouts = n.get_output_layouts();
    if (port >= layouts.size() || layouts[port].is_dynamic() || layouts[port].data_padding.is_dynamic() || layouts[port].format == format::any) {
        known = false;
        return 0;
    }
    return layouts[port].bytes_count();
}

}  // namespace

alias_validation_report validate_alias_rules(const program& p, const alias_analysis& aa) {
    alias_validation_report rep;
    if (p.is_internal_program()) {
        rep.skipped_reason = "internal";
        return rep;
    }
    if (p.is_body_program()) {
        rep.skipped_reason = "body";
        return rep;
    }
    rep.ran = true;
    rep.axis = exec_axis::build(p);

    auto add_hit = [&](rule_id id, severity sev, const program_node* a, const program_node* b, uint16_t port, std::string cell) {
        rep.hits.push_back(rule_hit{id, sev, a, b, port, std::move(cell)});
        ++rep.counts[{id, sev}];
    };

    // ---- war report of every in-place writer ----
    for (const auto& q : enumerate_inplace_writers(aa)) {
        alias_validation_report::war_entry we;
        we.q = q;
        alias_kind kind = alias_kind::NONE;
        edge_origin origin = edge_origin::view;
        if (const alias_edge* e = inplace_edge_of(aa, q)) {
            kind = e->kind;
            origin = e->origin;
        }
        we.kind = kind;
        we.origin = origin;
        we.r = war_safe(aa, rep.axis, q);
        rep.war.push_back(std::move(we));
    }

    // ---- R1 role matrix, R2, R5b, R5c, V1 ----
    for (const auto& cls : aa.classes()) {
        // per class statistics (R2)
        if (cls.role_conflict_causes != 0) {
            std::string cell;
            const struct {
                uint32_t bit;
                const char* name;
            } names[] = {{rc_allocators_not_one, "allocators_not_one"}, {rc_opaque, "opaque"}, {rc_member_exceeds_root, "member_exceeds_root"},
                         {rc_view_slot_pred, "view_slot_pred"}};
            for (const auto& nm : names) {
                if (cls.role_conflict_causes & nm.bit) {
                    cell += (cell.empty() ? "" : "|");
                    cell += nm.name;
                }
            }
            add_hit(rule_id::R2, severity::info, cls.root_node, nullptr, cls.root.index, cell);
        }

        bool all_must = true;
        for (const auto& m : cls.members) {
            if (m.edge_count > 1) {
                add_hit(rule_id::R2, severity::info, m.node, nullptr, m.id.index, "multi_edge");
            }
            if (!m.node->is_output() && program_helpers::is_or_becomes_output(*m.node)) {
                add_hit(rule_id::R5c, severity::info, m.node, nullptr, m.id.index, "mutable_data_propagated_output");
            }
            const program_node& n = *m.node;
            const uint16_t port = m.id.index;
            role_flags f;
            const alias_edge* first_slot = nullptr;
            for (size_t ei : aa.edges_from(n, port)) {
                const auto& e = aa.edges()[ei];
                all_must = all_must && is_must_kind(e.kind);
                if (e.origin == edge_origin::view) {
                    f.view = true;
                    f.view_static = f.view_static && is_must_kind(e.kind);
                }
                if (e.origin == edge_origin::concat_slot) {
                    f.slot = true;
                    f.slot_static = f.slot_static && is_must_kind(e.kind) && e.act == edge_activity::ALWAYS;
                    first_slot = first_slot ? first_slot : &e;
                }
                if (is_inplace_kind(e.kind)) {
                    f.inplace_w = true;
                }
            }
            for (size_t ei : aa.edges_into(n, port)) {
                const auto& e = aa.edges()[ei];
                if (e.origin == edge_origin::concat_slot) {
                    f.holder = true;
                }
                if (is_inplace_kind(e.kind)) {
                    f.inplace_t = true;
                }
            }
            f.out = program_helpers::is_or_becomes_output(n);
            f.ext = program_helpers::is_external_buffer_root(n) && !is_persistent_type(n);
            f.persist = is_persistent_type(n);
            f.soc_shape_of = n.is_in_shape_of_subgraph();
            f.soc = f.soc_shape_of || cpu_state(n) != cpu_none;
            (void)f.inplace_t;

            auto D = [&](const char* cell) { add_hit(rule_id::R1, severity::defect, &n, nullptr, port, cell); };
            auto I = [&](const char* cell) { add_hit(rule_id::R1, severity::info, &n, nullptr, port, cell); };

            // VIEW x *
            if (f.view && f.slot) {
                (f.view_static && f.slot_static) ? D("VIEW x SLOT") : I("VIEW x SLOT (MAY)");
            }
            if (f.view && f.holder) {
                D("VIEW x HOLDER");
            }
            if (f.view && f.inplace_w) {
                D("VIEW x INPLACE_W");
            }
            if (f.view && f.ext) {
                I("VIEW x EXT");
            }
            if (f.view && f.persist) {
                n.is_type<kv_cache>() ? I("VIEW x PERSIST (kv_cache)") : D("VIEW x PERSIST");
            }
            if (f.view && f.out) {
                I("VIEW x OUT");
            }
            if (f.view && f.soc) {
                I("VIEW x SOC");
            }
            // SLOT x *
            if (f.slot && f.holder) {
                bool legal = f.slot_static && first_slot != nullptr && n.is_type<concatenation>() && first_slot->provider_node->is_type<concatenation>() &&
                             n.as<concatenation>().get_primitive()->axis == first_slot->provider_node->as<concatenation>().get_primitive()->axis;
                if (!legal) {
                    D("SLOT x HOLDER");
                }
            }
            if (f.slot && f.inplace_w) {
                D("SLOT x INPLACE_W");
            }
            if (f.slot && f.out) {
                D("SLOT x OUT");
            }
            if (f.slot && f.ext) {
                D("SLOT x EXT");
            }
            if (f.slot && f.persist) {
                D("SLOT x PERSIST");
            }
            if (f.slot && f.soc) {
                f.soc_shape_of ? D("SLOT x SOC (shape_of)") : I("SLOT x SOC (cpu)");
            }
            // HOLDER x *
            if (f.holder && f.inplace_w) {
                D("HOLDER x INPLACE_W");
            }
            if (f.holder && f.out) {
                D("HOLDER x OUT");
            }
            if (f.holder && (f.ext || f.persist)) {
                D("HOLDER x EXT/PERSIST");
            }
            if (f.holder && f.soc) {
                f.soc_shape_of ? D("HOLDER x SOC (shape_of)") : I("HOLDER x SOC (cpu)");
            }
            // INPLACE_W x *
            if (f.inplace_w) {
                bool must_inplace = false;
                bool sum_origin = false;
                for (size_t ei : aa.edges_from(n, port)) {
                    const auto& e = aa.edges()[ei];
                    must_inplace = must_inplace || e.kind == alias_kind::MUST_INPLACE;
                    sum_origin = sum_origin || e.origin == edge_origin::onednn_sum;
                }
                if (f.persist && aa.binding_written_by(n) == nullptr) {
                    D("INPLACE_W x PERSIST (unregistered)");
                }
                if (f.soc) {
                    sum_origin ? D("INPLACE_W x SOC (sum)") : I("INPLACE_W x SOC");
                }
                // R5b: INPLACE_W x OUT (static MUST) and the forward view chain of the written tensor
                if (must_inplace) {
                    bool visible = f.out;
                    std::string cell = "INPLACE_W x OUT";
                    if (!visible) {
                        std::set<tkey> seen_fw;
                        std::vector<tkey> stack{{&n, port}};
                        while (!stack.empty() && !visible) {
                            const tkey cur = stack.back();
                            stack.pop_back();
                            for (size_t ei : aa.edges_into(*cur.first, cur.second)) {
                                const auto& e = aa.edges()[ei];
                                if (e.origin != edge_origin::view) {
                                    continue;
                                }
                                const tkey mt{e.member_node, e.member_port};
                                if (!seen_fw.insert(mt).second) {
                                    continue;
                                }
                                if (program_helpers::is_or_becomes_output(*e.member_node)) {
                                    visible = true;
                                    cell = "INPLACE_W forward view chain x OUT";
                                    break;
                                }
                                stack.push_back(mt);
                            }
                        }
                    }
                    if (visible) {
                        add_hit(rule_id::R5b, severity::defect, &n, nullptr, port, cell);
                    }
                } else if (f.out) {
                    I("INPLACE_W x OUT (MAY)");
                }
            }
            // OUT x EXT / PERSIST
            if (f.out && f.ext) {
                I("OUT x EXT");
            }
            if (f.out && f.persist) {
                I("OUT x PERSIST");
            }
        }

        // V1: member bytes must fit the root allocation. Defect only when every edge of the class is a MUST edge.
        bool root_known = true;
        const size_t root_bytes = cls.root_node ? tensor_bytes(*cls.root_node, cls.root.index, root_known) : 0;
        if (root_known && cls.root_node != nullptr) {
            bool all_known = true;
            const program_node* biggest = nullptr;
            size_t biggest_bytes = 0;
            for (const auto& m : cls.members) {
                bool known = true;
                const size_t bytes = tensor_bytes(*m.node, m.id.index, known);
                all_known = all_known && known;
                if (known && bytes > biggest_bytes) {
                    biggest_bytes = bytes;
                    biggest = m.node;
                }
            }
            if (all_known && biggest_bytes > root_bytes) {
                add_hit(rule_id::V1, (all_must && !is_persistent_type(*biggest)) ? severity::defect : severity::info, biggest, cls.root_node, 0, "member bytes > root bytes");
            }
        }
    }
    return rep;
}

// ------------------------------------------------------------------------------------------------------------------------------
// Phase 1a planner (design 17 §5.2)
// ------------------------------------------------------------------------------------------------------------------------------
namespace {

std::atomic<bool> g_inplace_conflict_fault{false};

// 1a-2: D6 covers onednn_mul as well as onednn_sum (the executor vetoes mul_inplace).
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
            continue;   // persistent copy writers (assign) are not handled in 1a-1/1a-2
        }
        const bool ok = e->origin == edge_origin::onednn_sum || (with_mul && e->origin == edge_origin::onednn_mul) ||
                        (include_hypothetical && e->origin == edge_origin::hypothetical);
        // a dynamic node: its sum is always not_supported; a dynamic mul_inplace is out of scope (1a-DYN-MUL)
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
                                  "[GPU] 1a planner: program-level or malformed verdict for ", a.writer->id(), " reasons (decimal) ", a.r.reasons);
            a.why = war_downgrade_reason::node_unknown;
        }
        // P-3: an Unsafe verdict that only rests on the external / persistent root reached through an upstream in-place edge, with an
        // earlier downgrade in the plan (upper bound: the crossed edge is not checked to belong to that writer, audit N5)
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
    case war_downgrade_reason::analysis_exception:
        return "analysis_exception";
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

std::string inplace_conflict_report::summary() const {
    std::ostringstream os;
    os << "[inplace_conflict] skipped=" << (skipped_reason.empty() ? "-" : skipped_reason) << " candidates=" << candidates << " kept=" << kept
       << " downgraded=" << entries.size() << " program_level_skipped=" << program_level_skipped
       << " via_upstream_after_downgrade=" << via_upstream_after_downgrade << " no_edge=" << no_edge
       << " unsafe_all_witnesses_cbo=" << unsafe_all_witnesses_cbo;
    for (const auto& kv : downgrade_bits) {
        int bit = 0;
        while (bit < 31 && !((kv.first >> bit) & 1u)) {
            ++bit;
        }
        os << " bit" << bit << "=" << kv.second;
    }
    if (kv_scatter_unknown != 0) {
        os << " kv_scatter_unknown=" << kv_scatter_unknown;
    }
    if (analysis_exception != 0) {
        os << " analysis_exception=" << analysis_exception;
    }
    for (const auto& e : entries) {
        os << "\n  downgrade " << e.writer_id << " dep " << e.mem_dep << " " << to_string(e.origin) << " " << to_string(e.why) << " reasons=0x"
           << std::hex << e.reasons << std::dec;
    }
    return os.str();
}

void set_inplace_conflict_fault_for_test(bool inject) {
    g_inplace_conflict_fault.store(inject);
}

bool take_inplace_conflict_fault_for_test() {
    return g_inplace_conflict_fault.exchange(false);
}

// ==============================================================================================================================
// UIA-2a: war_safe_on_graph & two-pass resolve_all_inplace_conflicts
// ==============================================================================================================================

namespace {

bool registered_writer_on_graph(const mutable_alias_graph& g, const storage_key& key, const program_node& w) {
    for (const auto& b : g.persistent_bindings()) {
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

bool is_mutable_boundary_edge(const mutable_alias_graph& g, const mutable_alias_edge& e) {
    if (e.origin == edge_origin::lora && e.relation == alias_relation::view) {
        return false;
    }
    if (e.relation == alias_relation::overwrite_mandatory || e.relation == alias_relation::overwrite_optional) {
        return true;
    }
    if (e.origin == edge_origin::kv_cache) {
        return true;
    }
    if (const auto* b = g.binding_written_by(*e.member_node)) {
        for (const auto& w : b->writers) {
            if (w.writer == e.member_node && w.kind == persistent_writer_kind::kv_cache_inplace) {
                return true;
            }
        }
    }
    return false;
}

// Collects the version set starting at `starts` over active non-boundary edges of `g` using the 5-state BFS machine.
std::vector<vnode> build_version_nodes_on_graph(const mutable_alias_graph& g,
                                                const std::vector<tkey>& starts,
                                                const program_node* exclude_writer) {
    std::vector<vnode> nodes;
    std::set<std::pair<tkey, vstate>> seen;
    std::vector<size_t> bfs;

    auto push = [&](const tkey& t, vstate st, int32_t parent) {
        if (exclude_writer != nullptr && t.first == exclude_writer) {
            return;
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

        // Up: member -> provider
        for (size_t ei : g.edges_from(*t.first, t.second)) {
            const auto& e = g.edges()[ei];
            if (!e.active || is_mutable_boundary_edge(g, e)) {
                continue;
            }
            const bool static_slot = e.origin == edge_origin::concat_slot &&
                                     e.off_mode == offset_mode::layout_padding &&
                                     e.certainty == binding_certainty::must_alias;
            vstate nst;
            if (st == vstate::EQUAL || st == vstate::COVERING || st == vstate::COVERING_VIA_SLOT) {
                if (static_slot) {
                    nst = vstate::COVERING_VIA_SLOT;
                } else if (st == vstate::COVERING_VIA_SLOT) {
                    nst = vstate::COVERING;
                } else {
                    nst = (e.off_mode == offset_mode::zero) ? st : vstate::COVERING;
                }
            } else {
                nst = vstate::OVERLAP;
            }
            const tkey pt{e.provider_node, e.provider_port};
            if (on_path(static_cast<int32_t>(cur), pt)) {
                continue;  // P-2: prevent re-entering provider chain as OVERLAP
            }
            push(pt, nst, static_cast<int32_t>(cur));
        }

        // Down: provider -> member
        for (size_t ei : g.edges_into(*t.first, t.second)) {
            const auto& e = g.edges()[ei];
            if (!e.active || is_mutable_boundary_edge(g, e)) {
                continue;
            }
            const tkey m{e.member_node, e.member_port};
            if (on_path(static_cast<int32_t>(cur), m)) {
                continue;
            }
            const bool sibling_static_slot = e.origin == edge_origin::concat_slot &&
                                             e.off_mode == offset_mode::layout_padding &&
                                             e.certainty == binding_certainty::must_alias;
            if (st == vstate::COVERING_VIA_SLOT && sibling_static_slot) {
                continue;  // Static sibling concat slots are disjoint
            }
            push(m,
                 (st == vstate::COVERING || st == vstate::COVERING_VIA_SLOT || st == vstate::OVERLAP) ? vstate::OVERLAP : vstate::CONTAINED,
                 static_cast<int32_t>(cur));
        }
    }
    return nodes;
}

}  // namespace

war_result war_safe_on_graph(const mutable_alias_graph& g,
                             const exec_axis& axis,
                             const program_node& W,
                             int32_t dep_index,
                             uint16_t out_port) {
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

    const program& prog = W.get_program();
    if (dep_index < 0 || static_cast<size_t>(dep_index) >= W.get_dependencies().size()) {
        reasons |= wr_bad_query;
        return finish();
    }
    const auto dep = W.get_dependency_with_port(static_cast<size_t>(dep_index));
    const uint16_t dep_port = static_cast<uint16_t>(std::max(0, dep.second));
    if (dep.first == nullptr || !g.part_of_graph(*dep.first, dep_port)) {
        reasons |= wr_bad_query;
        return finish();
    }

    // 0. Program-level checks (return Unknown per candidate, never throw)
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

    // 1. Writer-level checks
    if (cpu_state(W) != cpu_none) {
        reasons |= wr_cpu_writer;
    }
    if (W.is_in_shape_of_subgraph()) {
        reasons |= wr_shape_of_member;
    }
    if (W.is_type<stateless_kv>()) {
        reasons |= wr_runtime_guarded;
    }
    if (g.tensor_is_opaque(W, out_port)) {
        reasons |= wr_opaque;
    }
    const auto wpos = axis.position(W);
    res.writer_pos = wpos ? static_cast<int64_t>(*wpos) : -1;
    if (order_ok && !wpos) {
        reasons |= wr_writer_off_axis;
        order_ok = false;
    }

    const std::vector<tkey> starts{{dep.first, dep_port}};
    const auto vnodes = build_version_nodes_on_graph(g, starts, &W);
    std::set<tkey> version;
    for (const auto& vn : vnodes) {
        version.insert(vn.t);
    }

    // 2. RootClosure: walk UP active provider edges only (N2), checking external/persistent roots & C_cf control-flow borrow classes.
    {
        std::set<const program_node*> done;
        auto check_root = [&](const program_node& rn, uint16_t rp) {
            if (!done.insert(&rn).second) {
                return;
            }
            if (rn.is_type<condition>() || rn.is_type<loop>() || g.has_borrow_sources(rn, rp)) {
                reasons |= wr_ctrl_flow_reader;
                return;
            }
            if (!program_helpers::is_external_buffer_root(rn)) {
                return;
            }
            if (registered_writer_on_graph(g, storage_key_of(rn), W)) {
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

        std::set<tkey> up_seen;
        std::vector<tkey> up_queue;
        for (const auto& s : starts) {
            if (up_seen.insert(s).second) {
                up_queue.push_back(s);
            }
        }
        for (size_t i = 0; i < up_queue.size(); ++i) {
            const tkey cur = up_queue[i];
            bool has_active_prov = false;
            for (size_t ei : g.edges_from(*cur.first, cur.second)) {
                const auto& e = g.edges()[ei];
                if (!e.active) {
                    continue;
                }
                has_active_prov = true;
                const tkey pt{e.provider_node, e.provider_port};
                if (up_seen.insert(pt).second) {
                    up_queue.push_back(pt);
                }
            }
            if (!has_active_prov || program_helpers::is_external_buffer_root(*cur.first)) {
                check_root(*cur.first, cur.second);
            }
        }
        for (const auto& vt : version) {
            if (program_helpers::is_external_buffer_root(*vt.first)) {
                check_root(*vt.first, vt.second);
            }
        }
    }

    // 3. Version member checks
    for (const auto& vt : version) {
        const program_node& n = *vt.first;
        if (g.tensor_is_opaque(n, vt.second) || (n.is_type<lora>() && &n != &W)) {
            reasons |= wr_opaque;
        }
        if (cpu_state(n) != cpu_none) {
            reasons |= wr_cpu_member;
        }
        if (n.is_in_shape_of_subgraph()) {
            reasons |= wr_shape_of_member;
        }
        if (vt.second == 0 && program_helpers::is_or_becomes_output(n)) {
            reasons |= wr_visible_version;
        }
        if (n.is_type<condition>() || n.is_type<loop>() || g.has_borrow_sources(n, vt.second)) {
            reasons |= wr_ctrl_flow_reader;
        }
    }

    // 4. ReaderClosure (skips pure metadata shape_of; checks control-flow readers, CPU readers, shape_of_subgraph readers, and late positions)
    bool any_reader = false;
    auto witness = [&](const program_node& u, std::optional<uint32_t> pu, const tkey& via) {
        if (res.witnesses.size() < 4) {
            res.witnesses.push_back({&u, pu ? static_cast<int64_t>(*pu) : -1, via.first, via.second});
        }
    };
    for (const auto& vt : version) {
        g.for_each_tensor_user(*vt.first, vt.second, [&](const program_node& u, size_t d) {
            if (u.is_type<shape_of>()) {
                return;
            }
            if (&u == &W) {
                const bool is_the_inplace_read =
                    (vt.first == starts[0].first && vt.second == starts[0].second && static_cast<int32_t>(d) == dep_index);
                if (is_the_inplace_read) {
                    return;
                }
                reasons |= wr_self_read_other_port;  // F11
                witness(u, wpos, vt);
                return;
            }
            any_reader = true;
            if (u.is_type<loop>() || u.is_type<condition>()) {
                reasons |= wr_ctrl_flow_reader;
                return;
            }
            if (cpu_state(u) != cpu_none) {
                reasons |= wr_cpu_reader;
                return;
            }
            if (u.is_in_shape_of_subgraph()) {
                reasons |= wr_shape_of_subgraph_reader;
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

namespace {

struct alias_conflict_candidate {
    enum class category : uint8_t {
        port_overwrite = 0,       // overwrite_mandatory / overwrite_optional (sum, mul, lora+fused, Scatter*, etc.)
        state_read_zero_copy = 1, // read_value zero-copy view against same-variable writers
        input_write_effect = 2    // paged_* / kv_cache::scatter_update / assign / aux_mutable_data_out
    };
    category cat = category::port_overwrite;
    program_node* node = nullptr;
    uint16_t out_port = 0;
    int32_t dep_index = -1;
    write_effect_kind effect_kind = write_effect_kind::paged_cache_update;
    edge_origin origin = edge_origin::onednn_sum;
    uint32_t exec_pos = std::numeric_limits<uint32_t>::max();
};

struct veto_action {
    program_node* node = nullptr;
    uint16_t out_port = 0;
    int32_t dep_index = -1;
    edge_origin origin = edge_origin::view;
    war_downgrade_reason why = war_downgrade_reason::unsafe;
    war_result r;
    bool count_in_report = true;
};

veto_action make_veto_action(program_node* node,
                             uint16_t out_port,
                             int32_t dep_index,
                             edge_origin origin,
                             war_downgrade_reason why,
                             const war_result& r,
                             bool count_in_report) {
    veto_action v;
    v.node = node;
    v.out_port = out_port;
    v.dep_index = dep_index;
    v.origin = origin;
    v.why = why;
    v.r = r;
    v.count_in_report = count_in_report;
    return v;
}

struct unreachable_aux_violation {
    const program_node* writer = nullptr;
    const program_node* md_node = nullptr;
    const program_node* rogue_reader = nullptr;
};

struct conflict_resolution_plan {
    std::vector<veto_action> vetoes;
    std::vector<veto_action> upstream_view_downgrades;
    std::vector<unreachable_aux_violation> aux_violations;
    size_t kept = 0;
    size_t kv_scatter_unknown = 0;
    bool downgraded_all_by_exception = false;
};

bool read_value_safe_against_all_state_writers(const program& p,
                                               const mutable_alias_graph& g,
                                               const exec_axis& axis,
                                               const program_node& rv_node,
                                               war_result& out_r) {
    out_r = war_result{};
    if (!rv_node.is_type<read_value>()) {
        out_r.verdict = war_verdict::Safe;
        return true;
    }
    const auto& var_id = rv_node.as<read_value>().get_primitive()->variable_id;

    // Collect all same-variable state writers: assign / kv_cache registered in persistent_bindings + paged_*/kv_scatter effects on rv.
    std::vector<const program_node*> writers;
    auto add_writer = [&](const program_node* w) {
        if (w != nullptr && std::find(writers.begin(), writers.end(), w) == writers.end()) {
            writers.push_back(w);
        }
    };
    for (const auto& b : g.persistent_bindings()) {
        if (b.key.k == storage_key::kind::variable && b.key.variable_id == var_id) {
            for (const auto& pw : b.writers) {
                add_writer(pw.writer);
            }
        }
    }

    const auto vnodes = build_version_nodes_on_graph(g, {{&rv_node, uint16_t{0}}}, nullptr);
    std::set<tkey> version;
    for (const auto& vn : vnodes) {
        version.insert(vn.t);
    }

    for (const auto* n : g.nodes()) {
        for (const auto& eff : g.write_effects_of(*n)) {
            if (eff.dep_index < n->get_dependencies().size()) {
                const auto dep = n->get_dependency_with_port(eff.dep_index);
                const tkey dt{dep.first, static_cast<uint16_t>(std::max(0, dep.second))};
                if (version.count(dt) != 0) {
                    add_writer(n);
                }
            }
        }
    }

    if (writers.empty()) {
        out_r.verdict = war_verdict::Safe;
        return true;
    }

    const bool order_ok = axis.valid() &&
                          p.get_config().get_queue_type() == QueueTypes::in_order &&
                          !p.is_internal_program() &&
                          !p.is_body_program();

    for (const auto* w : writers) {
        const auto wpos = axis.position(*w);
        bool conflict = false;
        // If rv or a view of rv becomes a network output and there is an assign/state writer before network exit, check if writer overwrites rv:
        // Note: assign output IS the assigned value (permitted if assign reads rv directly and finishes before rv output? No: if rv itself is an
        // output and assign writes a DIFFERENT value to var_id, rv's zero-copy output would observe the new value!).
        for (const auto& vt : version) {
            if (vt.second == 0 && program_helpers::is_or_becomes_output(*vt.first) && vt.first != w) {
                // Allow assign(rv) identity self-copy, veto otherwise.
                const bool self_assign = w->is_type<assign>() && !w->get_dependencies().empty() &&
                                         version.count({w->get_dependency_with_port(0).first,
                                                        static_cast<uint16_t>(std::max(0, w->get_dependency_with_port(0).second))}) != 0;
                if (!self_assign) {
                    conflict = true;
                }
            }
            g.for_each_tensor_user(*vt.first, vt.second, [&](const program_node& u, size_t) {
                if (u.is_type<shape_of>() || &u == w) {
                    return;
                }
                if (!order_ok || !wpos || u.is_type<condition>() || u.is_type<loop>()) {
                    conflict = true;
                    return;
                }
                const auto upos = axis.position(u);
                if (!upos || *upos > *wpos) {
                    conflict = true;
                    if (out_r.witnesses.size() < 4) {
                        out_r.witnesses.push_back({&u, upos ? static_cast<int64_t>(*upos) : -1, vt.first, vt.second});
                    }
                }
            });
        }
        if (conflict) {
            out_r.verdict = war_verdict::Unsafe;
            out_r.reasons = wr_state_writer_war;
            out_r.writer_pos = wpos ? static_cast<int64_t>(*wpos) : -1;
            return false;
        }
    }

    out_r.verdict = war_verdict::Safe;
    return true;
}

struct effect_war_check {
    std::vector<veto_action> downgrades;
    std::vector<unreachable_aux_violation> aux_violations;
    bool kv_scatter_has_undowngradable_late_reader = false;
};

effect_war_check plan_input_write_effect_war(program& p,
                                             const mutable_alias_graph& g,
                                             const exec_axis& axis,
                                             const alias_conflict_candidate& c) {
    effect_war_check out;
    if (c.node == nullptr) {
        return out;
    }
    const program_node& W = *c.node;
    const auto wpos = axis.position(W);
    const bool order_ok = axis.valid() &&
                          p.get_config().get_queue_type() == QueueTypes::in_order &&
                          !p.is_internal_program() &&
                          !p.is_body_program() &&
                          wpos.has_value();

    if (c.effect_kind == write_effect_kind::persistent_var_write) {
        // Handled symmetrically via state_read_zero_copy; also check here in case rv ran after assign in candidate sort.
        if (const auto* b = g.binding_written_by(W)) {
            for (const auto& al : b->aliases) {
                if (!g.is_state_zero_copy_active(*al.first, al.second)) {
                    continue;
                }
                war_result r;
                if (!read_value_safe_against_all_state_writers(p, g, axis, *al.first, r)) {
                    auto& rv_mut = p.get_node(al.first->id());
                    out.downgrades.push_back(
                        make_veto_action(&rv_mut, al.second, -1, edge_origin::view, war_downgrade_reason::unsafe, r, false));
                }
            }
        }
        return out;
    }

    if (c.dep_index < 0 || static_cast<size_t>(c.dep_index) >= W.get_dependencies().size()) {
        return out;
    }
    const auto dep = W.get_dependency_with_port(static_cast<size_t>(c.dep_index));
    const uint16_t dep_port = static_cast<uint16_t>(std::max(0, dep.second));
    if (dep.first == nullptr || !g.part_of_graph(*dep.first, dep_port)) {
        return out;
    }

    if (c.effect_kind == write_effect_kind::aux_mutable_data_out) {
        // 2) aux_mutable_data_out: exempt all legal RAW readers directed-reachable from W (W -> md_r -> ...);
        //    assert ONLY on unreachable side-branches with pos(r) >= pos(W).
        if (!dep.first->is_type<mutable_data>() || !order_ok) {
            return out;
        }
        std::unordered_set<const program_node*> reachable_from_w;
        std::vector<const program_node*> q{&W};
        reachable_from_w.insert(&W);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            for (const auto* u : q[qi]->get_users()) {
                if (u != nullptr && reachable_from_w.insert(u).second) {
                    q.push_back(u);
                }
            }
        }

        const auto vnodes = build_version_nodes_on_graph(g, {{dep.first, dep_port}}, &W);
        for (const auto& vn : vnodes) {
            g.for_each_tensor_user(*vn.t.first, vn.t.second, [&](const program_node& u, size_t) {
                if (u.is_type<shape_of>() || &u == &W || reachable_from_w.count(&u) != 0) {
                    return;
                }
                if (u.is_type<mutable_data>() && reachable_from_w.count(&u) != 0) {
                    return;
                }
                const auto upos = axis.position(u);
                if (upos && *upos >= *wpos) {
                    out.aux_violations.push_back({&W, dep.first, &u});
                }
            });
        }
        return out;
    }

    // 1) kv_scatter_in0 & 3) paged_cache_update:
    // Downgrade any may_alias view in the version set whose position > pos(W) (or when order is unknown).
    const auto vnodes = build_version_nodes_on_graph(g, {{dep.first, dep_port}}, &W);
    std::set<std::pair<const program_node*, uint16_t>> scheduled_downgrades;
    for (const auto& vn : vnodes) {
        for (size_t ei : g.edges_from(*vn.t.first, vn.t.second)) {
            const auto& e = g.edges()[ei];
            if (!e.active || e.certainty != binding_certainty::may_alias || e.relation != alias_relation::view ||
                e.anchor != provider_anchor::input_dep) {
                continue;
            }
            const auto mpos = axis.position(*e.member_node);
            if (!order_ok || !mpos || *mpos > *wpos) {
                if (scheduled_downgrades.insert({e.member_node, e.member_port}).second) {
                    auto& mut_v = p.get_node(e.member_node->id());
                    war_result r;
                    r.verdict = war_verdict::Unsafe;
                    r.reasons = wr_late_reader;
                    out.downgrades.push_back(
                        make_veto_action(&mut_v, e.member_port, e.dep_index, edge_origin::view, war_downgrade_reason::unsafe, r, false));
                }
            }
        }
    }

    if (c.effect_kind == write_effect_kind::kv_scatter_in0) {
        // Re-evaluate version set ignoring the just-scheduled may_alias view downgrades to see if any un-downgradable late reader remains (E-KV1).
        std::vector<vnode> rem_nodes;
        std::set<std::pair<tkey, vstate>> seen;
        std::vector<size_t> bfs;
        auto push = [&](const tkey& t, vstate st, int32_t parent) {
            if (t.first == &W || scheduled_downgrades.count(t) != 0) {
                return;
            }
            if (!seen.insert({t, st}).second) {
                return;
            }
            rem_nodes.push_back({t, st, parent});
            bfs.push_back(rem_nodes.size() - 1);
        };
        push({dep.first, dep_port}, vstate::EQUAL, -1);
        for (size_t qi = 0; qi < bfs.size(); ++qi) {
            const tkey t = rem_nodes[qi].t;
            for (size_t ei : g.edges_from(*t.first, t.second)) {
                const auto& e = g.edges()[ei];
                if (e.active && !is_mutable_boundary_edge(g, e) && scheduled_downgrades.count({e.member_node, e.member_port}) == 0) {
                    push({e.provider_node, e.provider_port}, vstate::COVERING, static_cast<int32_t>(qi));
                }
            }
            for (size_t ei : g.edges_into(*t.first, t.second)) {
                const auto& e = g.edges()[ei];
                if (e.active && !is_mutable_boundary_edge(g, e) && scheduled_downgrades.count({e.member_node, e.member_port}) == 0) {
                    push({e.member_node, e.member_port}, vstate::CONTAINED, static_cast<int32_t>(qi));
                }
            }
        }
        for (const auto& rn : rem_nodes) {
            g.for_each_tensor_user(*rn.t.first, rn.t.second, [&](const program_node& u, size_t d) {
                if (u.is_type<shape_of>()) {
                    return;
                }
                if (&u == &W && rn.t.first == dep.first && rn.t.second == dep_port && static_cast<int32_t>(d) == c.dep_index) {
                    return;
                }
                const auto upos = axis.position(u);
                if (!order_ok || !upos || *upos > *wpos) {
                    out.kv_scatter_has_undowngradable_late_reader = true;
                }
            });
        }
    }

    return out;
}

std::vector<alias_conflict_candidate> collect_all_conflict_candidates(program& p,
                                                                      const mutable_alias_graph& g,
                                                                      const exec_axis& axis) {
    std::vector<alias_conflict_candidate> out;
    for (auto* node : p.get_processing_order()) {
        const auto pos = axis.position(*node);
        const uint32_t exec_pos = pos ? *pos : std::numeric_limits<uint32_t>::max();

        // 1) port_overwrite candidates (stateless_kv is runtime-guarded and never vetoed at compile time)
        if (!node->is_type<stateless_kv>()) {
            const size_t nports = std::max<size_t>(1, g.port_count_of(*node));
            for (size_t k = 0; k < nports; ++k) {
                for (size_t ei : g.edges_from(*node, static_cast<uint16_t>(k))) {
                    const auto& e = g.edges()[ei];
                    if (!e.active || e.dep_index < 0) {
                        continue;
                    }
                    if (e.relation == alias_relation::overwrite_mandatory || e.relation == alias_relation::overwrite_optional) {
                        alias_conflict_candidate c;
                        c.cat = alias_conflict_candidate::category::port_overwrite;
                        c.node = node;
                        c.out_port = static_cast<uint16_t>(k);
                        c.dep_index = e.dep_index;
                        c.origin = e.origin;
                        c.exec_pos = exec_pos;
                        out.push_back(c);
                    }
                }
            }
        }

        // 2) state_read_zero_copy candidates (only when at least one state writer exists for the variable)
        if (node->is_type<read_value>() && g.is_state_zero_copy_active(*node, 0)) {
            const auto& var_id = node->as<read_value>().get_primitive()->variable_id;
            bool has_writer = false;
            for (const auto& b : g.persistent_bindings()) {
                if (b.key.k == storage_key::kind::variable && b.key.variable_id == var_id && !b.writers.empty()) {
                    has_writer = true;
                    break;
                }
            }
            if (!has_writer) {
                for (const auto* w : g.nodes()) {
                    if (!g.write_effects_of(*w).empty()) {
                        has_writer = true;
                        break;
                    }
                }
            }
            if (has_writer) {
                alias_conflict_candidate c;
                c.cat = alias_conflict_candidate::category::state_read_zero_copy;
                c.node = node;
                c.out_port = 0;
                c.dep_index = -1;
                c.origin = edge_origin::view;
                c.exec_pos = exec_pos;
                out.push_back(c);
            }
        }

        // 3) input_write_effect candidates
        for (const auto& eff : g.write_effects_of(*node)) {
            alias_conflict_candidate c;
            c.cat = alias_conflict_candidate::category::input_write_effect;
            c.node = node;
            c.out_port = 0;
            c.dep_index = static_cast<int32_t>(eff.dep_index);
            c.effect_kind = eff.kind;
            c.origin = edge_origin::view;
            c.exec_pos = exec_pos;
            out.push_back(c);
        }
    }

    std::sort(out.begin(), out.end(), [](const alias_conflict_candidate& a, const alias_conflict_candidate& b) {
        if (a.exec_pos != b.exec_pos) {
            return a.exec_pos < b.exec_pos;
        }
        if (a.node->get_unique_id() != b.node->get_unique_id()) {
            return a.node->get_unique_id() < b.node->get_unique_id();
        }
        if (a.cat != b.cat) {
            return static_cast<uint8_t>(a.cat) < static_cast<uint8_t>(b.cat);
        }
        return a.dep_index < b.dep_index;
    });
    return out;
}

conflict_resolution_plan downgrade_all_candidates(const std::vector<alias_conflict_candidate>& candidates,
                                                  war_downgrade_reason why) {
    conflict_resolution_plan plan;
    plan.downgraded_all_by_exception = (why == war_downgrade_reason::analysis_exception);
    for (const auto& c : candidates) {
        if (c.cat == alias_conflict_candidate::category::input_write_effect) {
            continue;
        }
        veto_action v;
        v.node = c.node;
        v.out_port = c.out_port;
        v.dep_index = c.dep_index;
        v.origin = c.origin;
        v.why = why;
        v.count_in_report = true;
        plan.vetoes.push_back(std::move(v));
    }
    return plan;
}

void apply_single_veto(program& p, const veto_action& v, inplace_conflict_report& rep, std::unordered_set<const program_node*>& seen_veto_ports) {
    if (v.node == nullptr) {
        return;
    }
    program_node& n = *v.node;
    auto& spec = n.get_port_binding_specs();
    if (v.out_port < spec.size()) {
        const bool keep_empty = spec[v.out_port].allow_empty_noop_view;
        if (keep_empty) {
            // UIA-2b Scatter*: clear overwrite_optional while preserving 0-element conditional_skip + view.
            spec[v.out_port].certainty = binding_certainty::may_alias;
            spec[v.out_port].relation = alias_relation::view;
            spec[v.out_port].off_mode = offset_mode::zero;
            n.set_exec_mode(exec_mode::conditional_skip);
        } else {
            spec[v.out_port].reset_to_own_storage(false);
            if (n.get_exec_mode() == exec_mode::conditional_skip && v.origin == edge_origin::view) {
                n.can_be_optimized(false);
            }
        }
    }
    if (n.type() != nullptr) {
        n.type()->on_inplace_veto(p, n, v.out_port, v.dep_index);
    }

    if (!v.count_in_report || !seen_veto_ports.insert(&n).second) {
        return;
    }
    if (!v.r.witnesses.empty() &&
        std::all_of(v.r.witnesses.begin(), v.r.witnesses.end(), [](const war_witness& w) {
            return w.reader != nullptr && w.reader->can_be_optimized();
        })) {
        ++rep.unsafe_all_witnesses_cbo;
    }
    inplace_conflict_report::entry e;
    e.writer_id = n.id();
    e.mem_dep = v.dep_index;
    e.origin = v.origin;
    e.why = v.why;
    e.reasons = v.r.reasons;
    rep.entries.push_back(std::move(e));
    for (uint32_t bit = 1; bit != 0 && bit <= wr_no_other_reader; bit <<= 1) {
        if (v.r.reasons & bit) {
            ++rep.downgrade_bits[bit];
        }
    }
    GPU_DEBUG_LOG << "[UIA-2a] veto " << n.id() << " port " << v.out_port << " dep " << v.dep_index
                  << " origin " << to_string(v.origin) << " why " << to_string(v.why)
                  << " reasons 0x" << std::hex << v.r.reasons << std::dec << std::endl;
}

void apply_conflict_resolution_plan(program& p, const conflict_resolution_plan& plan, inplace_conflict_report& rep) {
    rep.kept += plan.kept;
    rep.kv_scatter_unknown += plan.kv_scatter_unknown;

    for (const auto& av : plan.aux_violations) {
        OPENVINO_ASSERT(false,
                        "[GPU] aux_mutable_data_out WAR violation: writer ",
                        av.writer ? av.writer->id() : "?",
                        " writes mutable_data ",
                        av.md_node ? av.md_node->id() : "?",
                        " which has an unreachable late reader ",
                        av.rogue_reader ? av.rogue_reader->id() : "?");
    }

    std::unordered_set<const program_node*> seen_veto_ports;
    for (const auto& uv : plan.upstream_view_downgrades) {
        apply_single_veto(p, uv, rep, seen_veto_ports);
    }
    for (const auto& v : plan.vetoes) {
        apply_single_veto(p, v, rep, seen_veto_ports);
    }
}

}  // namespace

void resolve_all_inplace_conflicts(program& p,
                                   mutable_alias_graph& g,
                                   const exec_axis& axis,
                                   size_t pre_counted_no_edge) {
    auto report = std::make_unique<inplace_conflict_report>();
    report->no_edge = pre_counted_no_edge;

    const auto all_candidates = collect_all_conflict_candidates(p, g, axis);
    size_t vetoable_candidates = pre_counted_no_edge;
    for (const auto& c : all_candidates) {
        if (c.cat != alias_conflict_candidate::category::input_write_effect) {
            ++vetoable_candidates;
        }
    }
    report->candidates = vetoable_candidates;

    if (!p.get_config().get_enable_inplace_conflict_resolution()) {
        report->skipped_reason = "disabled";
        GPU_DEBUG_LOG << report->summary() << std::endl;
        p.set_inplace_conflict_report(std::move(report));
        return;
    }
    if (all_candidates.empty() && pre_counted_no_edge == 0) {
        report->skipped_reason = "no_candidates";
        GPU_DEBUG_LOG << report->summary() << std::endl;
        p.set_inplace_conflict_report(std::move(report));
        return;
    }
    if (p.is_internal_program()) {
        report->skipped_reason = "internal";
        report->program_level_skipped = vetoable_candidates;
        GPU_DEBUG_LOG << report->summary() << std::endl;
        p.set_inplace_conflict_report(std::move(report));
        return;
    }
    if (p.is_body_program()) {
        report->skipped_reason = "body";
        report->program_level_skipped = vetoable_candidates;
        GPU_DEBUG_LOG << report->summary() << std::endl;
        p.set_inplace_conflict_report(std::move(report));
        return;
    }
    if (p.get_config().get_queue_type() != QueueTypes::in_order) {
        report->skipped_reason = "oooq";
        report->program_level_skipped = vetoable_candidates;
        GPU_DEBUG_LOG << report->summary() << std::endl;
        p.set_inplace_conflict_report(std::move(report));
        return;
    }

    conflict_resolution_plan plan;
    bool force_release_fallback = false;
    const bool prog_fault = p.take_inplace_conflict_fault_for_test(&force_release_fallback);
    const bool global_fault = (vetoable_candidates > 0) ? take_inplace_conflict_fault_for_test() : false;

    // Pass 1: Pure planning inside try (mutates ONLY local in-memory `g`, NEVER mutates any program_node or impl).
    try {
        OPENVINO_ASSERT(!(prog_fault || global_fault), "[GPU] UIA-2a: injected analysis failure (test hook)");
        if (!axis.valid()) {
            OPENVINO_DEBUG_ASSERT(false, "[GPU] UIA-2a: in_order program without a normalized exec axis after F9");
            plan = downgrade_all_candidates(all_candidates, war_downgrade_reason::no_axis);
            g.clear_all_overwrite_and_state_view_edges();
        } else {
            for (const auto& c : all_candidates) {
                if (c.cat == alias_conflict_candidate::category::state_read_zero_copy) {
                    if (!g.is_state_zero_copy_active(*c.node, c.out_port)) {
                        continue;  // already severed by an earlier state writer
                    }
                    war_result r;
                    if (!read_value_safe_against_all_state_writers(p, g, axis, *c.node, r)) {
                        plan.vetoes.push_back(
                            make_veto_action(c.node, c.out_port, c.dep_index, edge_origin::view, war_downgrade_reason::unsafe, r, true));
                        g.remove_edge(*c.node, c.out_port, c.dep_index);
                    } else {
                        ++plan.kept;
                    }
                    continue;
                }

                if (c.cat == alias_conflict_candidate::category::input_write_effect) {
                    auto check = plan_input_write_effect_war(p, g, axis, c);
                    for (const auto& d : check.downgrades) {
                        g.remove_edge(*d.node, d.out_port, d.dep_index);
                        plan.upstream_view_downgrades.push_back(d);
                    }
                    for (const auto& av : check.aux_violations) {
                        plan.aux_violations.push_back(av);
                    }
                    if (check.kv_scatter_has_undowngradable_late_reader) {
                        ++plan.kv_scatter_unknown;
                    }
                    continue;
                }

                // port_overwrite (overwrite_mandatory / overwrite_optional)
                const auto vr = war_safe_on_graph(g, axis, *c.node, c.dep_index, c.out_port);
                if (vr.verdict != war_verdict::Safe) {
                    const war_downgrade_reason why =
                        (vr.verdict == war_verdict::Unsafe) ? war_downgrade_reason::unsafe : war_downgrade_reason::node_unknown;
                    plan.vetoes.push_back(make_veto_action(c.node, c.out_port, c.dep_index, c.origin, why, vr, true));
                    // Sever edge immediately in `g` to eliminate P-3 cascading false downgrades downstream!
                    g.remove_edge(*c.node, c.out_port, c.dep_index);
                } else {
                    ++plan.kept;
                }
            }
        }
    } catch (const std::exception& e) {
#ifndef NDEBUG
        if (!force_release_fallback) {
            throw;
        }
#endif
        ++report->analysis_exception;
        p.increment_inplace_analysis_exception_count();
        report->exception_message = e.what();
        static std::once_flag warn_once;
        std::call_once(warn_once, [&] {
            std::cerr << "[GPU] inplace conflict planner internal exception (" << vetoable_candidates
                      << " candidates downgraded): " << e.what() << std::endl;
        });
        plan = downgrade_all_candidates(all_candidates, war_downgrade_reason::analysis_exception);
        g.clear_all_overwrite_and_state_view_edges();
    } catch (...) {
#ifndef NDEBUG
        if (!force_release_fallback) {
            throw;
        }
#endif
        ++report->analysis_exception;
        p.increment_inplace_analysis_exception_count();
        static std::once_flag warn_once_unknown;
        std::call_once(warn_once_unknown, [&] {
            std::cerr << "[GPU] inplace conflict planner unknown exception (" << vetoable_candidates
                      << " candidates downgraded)" << std::endl;
        });
        plan = downgrade_all_candidates(all_candidates, war_downgrade_reason::analysis_exception);
        g.clear_all_overwrite_and_state_view_edges();
    }

    // Pass 2: Atomic application outside try (resets single-truth port_binding_spec + invokes on_inplace_veto).
    apply_conflict_resolution_plan(p, plan, *report);
    GPU_DEBUG_LOG << report->summary() << std::endl;
    p.set_inplace_conflict_report(std::move(report));
}

}  // namespace cldnn
