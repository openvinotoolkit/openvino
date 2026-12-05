// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "alias_analysis.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <unordered_set>

#include "assign_inst.h"
#include "concatenation_inst.h"
#include "crop_inst.h"
#include "data_inst.h"
#include "input_layout_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "kv_cache_inst.h"
#include "lora_inst.h"
#include "primitive_type.h"
#include "program_helpers.h"
#include "program_node.h"
#include "read_value_inst.h"
#include "selective_ssm_inst.h"
#include "shape_of_inst.h"
#include "stateless_kv_inst.h"

namespace cldnn {

namespace {

alias_kind to_may(alias_kind k) {
    switch (k) {
    case alias_kind::MUST_VIEW:
        return alias_kind::MAY_VIEW;
    case alias_kind::MUST_INPLACE:
        return alias_kind::MAY_INPLACE;
    case alias_kind::MUST_SUBREGION:
        return alias_kind::MAY_SUBREGION;
    default:
        return k;
    }
}

bool is_may(alias_kind k) {
    return k == alias_kind::MAY_VIEW || k == alias_kind::MAY_INPLACE || k == alias_kind::MAY_SUBREGION;
}

uint32_t to_uid32(const program_node& n) {
    const size_t uid = n.get_unique_id();
    OPENVINO_ASSERT(uid <= std::numeric_limits<uint32_t>::max(), "[GPU] alias_analysis: unique id of node ", n.id(), " does not fit uint32");
    return static_cast<uint32_t>(uid);
}

uint16_t checked_port(int64_t port) {
    OPENVINO_ASSERT(port >= 0 && port <= std::numeric_limits<uint16_t>::max(), "[GPU] alias_analysis: output port ", port, " out of range");
    return static_cast<uint16_t>(port);
}

struct dsu {
    std::vector<size_t> parent;
    explicit dsu(size_t n) : parent(n) {
        std::iota(parent.begin(), parent.end(), size_t{0});
    }
    size_t find(size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(size_t a, size_t b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            parent[std::max(a, b)] = std::min(a, b);
        }
    }
};

}  // namespace

bool is_user_visible_tensor(const program_node& n, uint16_t port) {
    return (port == 0 && program_helpers::is_or_becomes_output(n)) || n.is_output_port(static_cast<size_t>(port));
}

bool is_persistent_type(const program_node& n) {
    return n.is_type<read_value>() || n.is_type<assign>() || n.is_type<kv_cache>() || n.is_type<stateless_kv>();
}

// Same rule the allocator uses (primitive_inst.cpp: selected_impl ? is_cpu() : preferred == cpu); dynamic nodes whose supported
// implementation set contains a CPU one are "maybe CPU".
int8_t cpu_state(const program_node& n) {
    if (n.is_dynamic()) {
        if (n.is_type<input_layout>() || n.is_type<data>()) {
            return cpu_none;
        }
        // Request only the impl type (any shape type): a primitive with a static-only CPU impl (e.g. non_max_suppression) can still land on
        // CPU for a dynamic node, because ImplementationsFactory picks a static impl from the supported set per concrete shape. Requesting
        // only cpu also keeps validate() away from the oneDNN lazy init (get_kernel_impl_params).
        return n.type()->has_impl_for(n, impl_types::cpu) ? cpu_maybe : cpu_none;
    }
    const bool is_cpu = n.get_selected_impl() ? n.get_selected_impl()->is_cpu() : n.get_preferred_impl_type() == impl_types::cpu;
    return is_cpu ? cpu_sure : cpu_none;
}

edge_activity compile_time_envelope::active(const alias_member& m) const {
    const program_node& n = *m.node;
    switch (m.kind) {
    case alias_kind::MUST_SUBREGION: {
        const auto* holder = program_helpers::in_place_concat_holder_of(n);
        return (holder && (holder->is_dynamic() || holder->is_runtime_skippable())) ? edge_activity::MAYBE : edge_activity::ALWAYS;
    }
    case alias_kind::MUST_VIEW:
        return (n.is_dynamic() || n.is_runtime_skippable()) ? edge_activity::MAYBE : edge_activity::ALWAYS;
    case alias_kind::MUST_INPLACE:
        return n.is_dynamic() ? edge_activity::MAYBE : edge_activity::ALWAYS;
    default:
        return edge_activity::ALWAYS;
    }
}

size_t alias_analysis::tensor_index(const program_node& n, uint16_t port) const {
    auto it = m_tensor_base.find(&n);
    if (it == m_tensor_base.end() || port >= it->second.second) {
        return std::numeric_limits<size_t>::max();
    }
    return it->second.first + port;
}

const std::vector<size_t>& alias_analysis::edges_into(const program_node& provider, uint16_t port) const {
    static const std::vector<size_t> empty;
    const size_t t = tensor_index(provider, port);
    return t == std::numeric_limits<size_t>::max() ? empty : m_edges_into[t];
}

const std::vector<size_t>& alias_analysis::edges_from(const program_node& member, uint16_t port) const {
    static const std::vector<size_t> empty;
    const size_t t = tensor_index(member, port);
    return t == std::numeric_limits<size_t>::max() ? empty : m_edges_from[t];
}

bool alias_analysis::tensor_is_opaque(const program_node& n, uint16_t port) const {
    const size_t t = tensor_index(n, port);
    return t != std::numeric_limits<size_t>::max() && m_opaque[t] != 0;
}

const persistent_binding* alias_analysis::binding_written_by(const program_node& writer) const {
    for (const auto& b : m_bindings) {
        for (const auto& w : b.writers) {
            if (w.writer == &writer) {
                return &b;
            }
        }
    }
    return nullptr;
}

void alias_analysis::for_each_tensor_user(const program_node& n, uint16_t port, const std::function<void(const program_node&, size_t)>& fn) const {
    std::unordered_set<const program_node*> visited;   // a node that reads the tensor twice can be listed twice among the users
    for (const auto* u : n.get_users()) {
        if (m_tensor_base.find(u) == m_tensor_base.end() || !visited.insert(u).second) {
            continue;  // not part of the analysed graph, or already enumerated
        }
        const auto& deps = u->get_dependencies();
        for (size_t d = 0; d < deps.size(); ++d) {
            if (deps[d].first == &n && std::max(0, deps[d].second) == static_cast<int32_t>(port)) {
                fn(*u, d);
            }
        }
    }
}

size_t alias_analysis::debug_po_rank(const program_node& n) const {
    auto it = m_po_rank.find(&n);
    return it == m_po_rank.end() ? std::numeric_limits<size_t>::max() : it->second;
}

const alias_class* alias_analysis::class_of(const program_node& n, int32_t port) const {
    OPENVINO_ASSERT(port >= 0, "[GPU] alias_analysis::class_of: negative port ", port);
    auto it = m_class_of_node.find(&n);
    if (it == m_class_of_node.end() || static_cast<size_t>(port) >= it->second.size() ||
        it->second[static_cast<size_t>(port)] == std::numeric_limits<size_t>::max()) {
        return nullptr;
    }
    return &m_classes[it->second[static_cast<size_t>(port)]];
}

const alias_class* alias_analysis::class_of(const tensor_id& id) const {
    if (m_colliding_keys.count(key_of(id)) != 0) {
        return nullptr;  // ambiguous uid projection: callers must use node identity
    }
    auto it = m_class_of_tensor.find(key_of(id));
    return it == m_class_of_tensor.end() ? nullptr : &m_classes[it->second];
}

bool alias_analysis::uid_is_ambiguous(uint32_t uid) const {
    return std::any_of(m_colliding_keys.begin(), m_colliding_keys.end(), [uid](const auto k) {
        return static_cast<uint32_t>(k >> 32) == uid;
    });
}

size_t alias_analysis::ambiguous_uid_count() const {
    std::unordered_set<uint32_t> uids;
    for (const auto k : m_colliding_keys) {
        uids.insert(static_cast<uint32_t>(k >> 32));
    }
    return uids.size();
}

tensor_id alias_analysis::root_of(const tensor_id& id) const {
    const auto* c = class_of(id);
    return c ? c->root : id;
}

alias_analysis alias_analysis::build(const program& p, const decision_source& src, const std::vector<hypothetical_inplace>* extra) {
    alias_analysis res;

    // 1. Snapshot of the processing order. Only used to order members and classes deterministically (not a time axis).
    std::vector<const program_node*> nodes;
    for (const auto* n : p.get_processing_order()) {
        nodes.push_back(n);
    }
    std::unordered_map<const program_node*, size_t> idx_of;
    idx_of.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        idx_of.emplace(nodes[i], i);
        res.m_po_rank.emplace(nodes[i], i);
    }

    // Output ports per node: declared count, raised by whatever port a user reads.
    std::vector<size_t> nports(nodes.size(), 1);
    for (size_t i = 0; i < nodes.size(); ++i) {
        nports[i] = std::max<size_t>(nports[i], nodes[i]->get_outputs_count());
    }
    for (const auto* n : nodes) {
        for (const auto& d : n->get_dependencies()) {
            auto it = idx_of.find(d.first);
            if (it != idx_of.end()) {
                nports[it->second] = std::max<size_t>(nports[it->second], static_cast<size_t>(std::max(0, d.second)) + 1);
            }
        }
    }
    std::vector<size_t> base(nodes.size() + 1, 0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        base[i + 1] = base[i] + nports[i];
    }
    const size_t tensor_count = base.back();
    auto tensor_of = [&](size_t node_idx, int32_t port) {
        return base[node_idx] + static_cast<size_t>(std::max(0, port));
    };

    std::vector<size_t> tensor_node(tensor_count);
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (size_t k = 0; k < nports[i]; ++k) {
            tensor_node[base[i] + k] = i;
        }
        res.m_tensor_base.emplace(nodes[i], std::make_pair(base[i], nports[i]));
    }
    res.m_edges_from.resize(tensor_count);
    res.m_edges_into.resize(tensor_count);

    struct tensor_info {
        alias_kind kind = alias_kind::NONE;
        offset_tag off = offset_tag::ZERO;
        uint32_t providers = 0;
        bool opaque = false;
        bool slot_pred = false;   // has a slot (in-place concat) provider
        int32_t first_edge = -1;
    };
    std::vector<tensor_info> info(tensor_count);
    dsu sets(tensor_count);

    auto add_edge = [&](size_t member_node, int32_t member_port, alias_kind must_kind, offset_tag off, size_t provider_tensor, edge_origin origin,
                        int32_t dep_index) {
        const program_node& n = *nodes[member_node];
        alias_member probe;
        probe.id = tensor_id{to_uid32(n), tensor_space::OUTPUT, checked_port(member_port)};
        probe.kind = must_kind;
        probe.node = &n;
        const edge_activity act = src.active(probe);
        if (act == edge_activity::NEVER) {
            return;
        }
        alias_kind kind = must_kind;
        if (act == edge_activity::MAYBE) {
            kind = to_may(must_kind);
            if (off != offset_tag::ZERO) {
                off = offset_tag::RUNTIME;
            }
        }
        const size_t t = tensor_of(member_node, member_port);
        sets.unite(t, provider_tensor);
        const size_t edge_idx = res.m_edges.size();
        alias_edge e;
        e.member_node = &n;
        e.member_port = probe.id.index;
        e.provider_node = nodes[tensor_node[provider_tensor]];
        e.provider_port = static_cast<uint16_t>(provider_tensor - base[tensor_node[provider_tensor]]);
        e.kind = kind;
        e.off = off;
        e.act = act;
        e.dep_index = dep_index;
        e.origin = origin;
        res.m_edges.push_back(e);
        res.m_edges_from[t].push_back(edge_idx);
        res.m_edges_into[provider_tensor].push_back(edge_idx);
        if (info[t].providers++ == 0) {
            info[t].kind = kind;
            info[t].off = off;
            info[t].first_edge = static_cast<int32_t>(edge_idx);
        }
    };

    auto find_binding = [&](const storage_key& key) -> persistent_binding& {
        for (auto& b : res.m_bindings) {
            if (b.key == key) {
                return b;
            }
        }
        res.m_bindings.push_back(persistent_binding{});
        res.m_bindings.back().key = key;
        return res.m_bindings.back();
    };
    auto variable_key = [](const std::string& id) {
        storage_key k;
        k.k = storage_key::kind::variable;
        k.variable_id = id;
        return k;
    };

    // 2. Alias edges.
    for (size_t i = 0; i < nodes.size(); ++i) {
        const program_node& n = *nodes[i];

        // Phase 0.5b persistent registry: read_value outputs alias the variable storage, assign is a copy writer.
        if (n.is_type<read_value>()) {
            find_binding(variable_key(n.as<read_value>().get_primitive()->variable_id)).aliases.emplace_back(&n, uint16_t{0});
        } else if (n.is_type<assign>()) {
            find_binding(variable_key(n.as<assign>().get_primitive()->variable_id)).writers.push_back({&n, uint16_t{0}, persistent_writer_kind::assign_copy});
        }

        // slot of an in-place concat: the consumer is the holder (allocator), this node is a region of it.
        for (const auto* u : n.get_users()) {
            if (!u->is_type<concatenation>() || !u->can_be_optimized()) {
                continue;
            }
            auto h = idx_of.find(u);
            if (h == idx_of.end()) {
                continue;
            }
            for (const auto& d : u->get_dependencies()) {
                if (d.first != &n) {
                    continue;
                }
                add_edge(i, d.second, alias_kind::MUST_SUBREGION, offset_tag::LAYOUT_PADDING, tensor_of(h->second, 0), edge_origin::concat_slot, -1);
                info[tensor_of(i, d.second)].slot_pred = true;
            }
        }

        // view of an input (settled flags only): output port k aliases input view_source_of_port(n, k)
        for (size_t k = 0; k < nports[i]; ++k) {
            const int32_t src = program_helpers::view_source_of_port(n, static_cast<int32_t>(k), program_helpers::view_resolution::settled_only);
            if (src < 0) {
                continue;
            }
            const auto dep = n.get_dependency_with_port(static_cast<size_t>(src));
            auto d = idx_of.find(dep.first);
            if (d != idx_of.end()) {
                const offset_tag off = (n.is_type<crop>() && n.can_be_optimized()) ? offset_tag::STATIC_BYTES : offset_tag::ZERO;
                add_edge(i, static_cast<int32_t>(k), alias_kind::MUST_VIEW, off, tensor_of(d->second, dep.second), edge_origin::view, src);
            }
        }

        // oneDNN in-place writer: output lives in the buffer of the reused eltwise input. A sum is final (F5) so it is a MUST edge
        // for static nodes; a mul may still be vetoed by the impl binding (F17 G-impl), hence MAY.
        if (const int32_t reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(n); reused != -1) {
            bool is_sum = false;
            for (const auto& fused_op : n.get_fused_primitives()) {
                if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1 && fused_op.has_outer_dep() &&
                    fused_op.outer_dep_start_idx == reused && fused_op.typed_desc<eltwise>()->mode == eltwise_mode::sum) {
                    is_sum = true;
                    break;
                }
            }
            const auto dep = n.get_dependency_with_port(static_cast<size_t>(reused));
            auto d = idx_of.find(dep.first);
            if (d != idx_of.end()) {
                add_edge(i, 0, is_sum ? alias_kind::MUST_INPLACE : alias_kind::MAY_INPLACE, offset_tag::ZERO, tensor_of(d->second, dep.second),
                         is_sum ? edge_origin::onednn_sum : edge_origin::onednn_mul, reused);
            }
        }

        // stateful in-place aliases. Decision (user, 2026-11-20; errata of design 08 B.2 step 3, which only listed a cbo kv_cache):
        // EVERY kv_cache gets a MAY_INPLACE edge, because primitive_inst::do_runtime_in_place_kv_cache() (primitive_inst.cpp:2045-2112,
        // called at :2741) runs for every kv_cache and does not look at can_be_optimized.
        // The runtime target is the VARIABLE memory, not "dependency 0" as such: realloc_if_needed sets _outputs[0] = variable.get_memory()
        // on the cbo path (primitive_inst.cpp:~1239) and on the non-cbo, !is_reuse_variable_mem path (~1268-1271), and the in-place update
        // writes variable.set_layout (~2090-2092). Dependency 0 is that memory only when it resolves to the read_value of the SAME
        // variable_id (directly or through settled views); otherwise no edge is built and the node's class is a role conflict (opaque).
        // stateless_kv has no variable: its in-place target is `past`, dependency 0 (primitive_inst.cpp:~871-889).
        // A cbo kv_cache already has a settled-view edge to dependency 0; the in-place edge is added only if the two tensors are not in the
        // same class yet (union-find test), so an earlier provider (e.g. an in-place concat slot) never hides the kv alias.
        // The classes are persistent (dm_persistent, is_persistent_type()). NOTE for Phase 0.5b / 1a: in practice a kv class also contains the
        // read_value, which only has CPU implementations, so it carries fb_cpu_impl / fb_maybe_cpu and is LEGACY; STATE would only be reached
        // if that rule were lifted. war_safe must treat persistent kv classes (STATE or CPU-fallback) as an external root that only
        // registered persistent writers may write, or return Unknown.
        if (!n.get_dependencies().empty() && (n.is_type<stateless_kv>() || n.is_type<kv_cache>())) {
            const auto dep = n.get_dependency_with_port(0);
            auto d = idx_of.find(dep.first);
            bool target_ok = true;
            if (n.is_type<kv_cache>()) {
                const auto* owner = program_helpers::resolve_buffer_owner(*dep.first, program_helpers::view_resolution::settled_only).owner;
                target_ok = owner->is_type<read_value>() && owner->as<read_value>().get_primitive()->variable_id ==
                                                                n.as<kv_cache>().get_primitive()->variable_info.variable_id;
            }
            if (!target_ok) {
                for (size_t k = 0; k < nports[i]; ++k) {
                    info[tensor_of(i, static_cast<int32_t>(k))].opaque = true;  // alias target not statically known: conservative fallback
                }
            } else if (n.is_type<kv_cache>()) {
                // registered even when no edge is added (already in the same class): the writer is a persistent writer of the variable
                find_binding(variable_key(n.as<kv_cache>().get_primitive()->variable_info.variable_id))
                    .writers.push_back({&n, uint16_t{0}, persistent_writer_kind::kv_cache_inplace});
            } else {
                storage_key key;
                key.k = storage_key::kind::external_node;
                key.node = program_helpers::resolve_buffer_owner(*dep.first, program_helpers::view_resolution::settled_only).owner;
                find_binding(key).writers.push_back({&n, uint16_t{0}, persistent_writer_kind::stateless_kv_past});
            }
            if (target_ok && d != idx_of.end()) {
                const size_t target = tensor_of(d->second, dep.second);
                if (sets.find(tensor_of(i, 0)) != sets.find(target)) {
                    add_edge(i, 0, alias_kind::MAY_INPLACE, offset_tag::ZERO, target, n.is_type<kv_cache>() ? edge_origin::kv_cache : edge_origin::stateless_kv, 0);
                }
            }
        }
        // Multi-output state aliases that are not statically resolvable (Phase 0.5b gap, conservative fallback instead of a guess):
        //  * compressed kv_cache: _outputs[2] / _outputs[3] are the compression scale / zero-point STATE memories of the variable
        //    (primitive_inst.cpp:~1246/1249, ~1274/1277, ~1689-1695); which dependency (if any) is the matching read_value depends on
        //    the compression configuration (get_compression_scales_inputs_num / zp inputs num), which this analysis does not model;
        //  * stateless_kv with a second output: _outputs[1] is reinterpret_buffer(kv_present) (primitive_inst.cpp:~1088), where kv_present is
        //    _outputs[0] or a node-private buffer depending on the rolling/private-present decision taken at runtime.
        // All ports of such a node get fb_role_conflict (class not promotable) until 0.5b models these edges.
        if ((n.is_type<kv_cache>() && n.as<kv_cache>().get_primitive()->compressed) || (n.is_type<stateless_kv>() && nports[i] > 1)) {
            for (size_t k = 0; k < nports[i]; ++k) {
                info[tensor_of(i, static_cast<int32_t>(k))].opaque = true;
            }
        }
        // Phase 0.5b: state ports of a kv_cache are persistent writer ports of its variable (they stay opaque / edge-less)
        if (n.is_type<kv_cache>()) {
            const auto* kvp = n.as<kv_cache>().get_primitive().get();
            auto& b = find_binding(variable_key(kvp->variable_info.variable_id));
            if (kvp->indirect && nports[i] > 1) {
                b.writers.push_back({&n, uint16_t{1}, persistent_writer_kind::kv_cache_state_port});
            }
            if (kvp->compressed) {
                for (size_t k = 2; k < nports[i]; ++k) {
                    b.writers.push_back({&n, checked_port(static_cast<int64_t>(k)), persistent_writer_kind::kv_cache_state_port});
                }
            }
        }
        if (n.is_type<lora>() && !n.get_dependencies().empty()) {
            // LoRA may reuse the memory of its input (pass_manager.h memory_dependency_pass): opaque, class is not promotable.
            const auto dep = n.get_dependency_with_port(0);
            auto d = idx_of.find(dep.first);
            if (d != idx_of.end()) {
                add_edge(i, 0, alias_kind::MAY_INPLACE, offset_tag::ZERO, tensor_of(d->second, dep.second), edge_origin::lora, 0);
            }
            info[tensor_of(i, 0)].opaque = true;
        }
    }

    // 2b. Hypothetical in-place writers (tests, Phase 1a): MUST_INPLACE edges from the writer to dependency `dep_index`.
    if (extra != nullptr) {
        for (const auto& h : *extra) {
            auto w = h.writer != nullptr ? idx_of.find(h.writer) : idx_of.end();
            if (w == idx_of.end() || h.dep_index < 0 || static_cast<size_t>(h.dep_index) >= h.writer->get_dependencies().size()) {
                res.m_rejected_hypotheticals.push_back(h.writer);
                continue;
            }
            const auto dep = h.writer->get_dependency_with_port(static_cast<size_t>(h.dep_index));
            auto d = idx_of.find(dep.first);
            if (d == idx_of.end()) {
                res.m_rejected_hypotheticals.push_back(h.writer);
                continue;
            }
            // N13: the writer output must have exactly the layout (padding included) of the overwritten tensor
            const bool layouts_ok = h.writer->is_all_valid_output_layouts() && dep.first->is_all_valid_output_layouts() &&
                                    !h.writer->get_output_layouts().empty() &&
                                    dep.first->get_output_layouts().size() > static_cast<size_t>(std::max(0, dep.second)) &&
                                    h.writer->get_output_layouts()[0] == dep.first->get_output_layouts()[static_cast<size_t>(std::max(0, dep.second))];
            if (!layouts_ok) {
                res.m_rejected_hypotheticals.push_back(h.writer);
                continue;
            }
            add_edge(w->second, 0, alias_kind::MUST_INPLACE, offset_tag::ZERO, tensor_of(d->second, dep.second), edge_origin::hypothetical, h.dep_index);
        }
    }

    // 3. Classes: group by DSU representative, order by the PO rank of the first member.
    std::vector<size_t> rep_to_class(tensor_count, std::numeric_limits<size_t>::max());
    std::vector<std::vector<size_t>> class_tensors;
    for (size_t t = 0; t < tensor_count; ++t) {  // tensors are laid out in PO order, so classes come out ordered by first member
        const size_t rep = sets.find(t);
        if (rep_to_class[rep] == std::numeric_limits<size_t>::max()) {
            rep_to_class[rep] = class_tensors.size();
            class_tensors.emplace_back();
        }
        class_tensors[rep_to_class[rep]].push_back(t);
    }

    // program-level reasons
    uint32_t program_fallback = 0;
    if (p.get_config().get_queue_type() != QueueTypes::in_order) {
        program_fallback |= fb_oooq;
    }
    if (p.is_internal_program()) {
        program_fallback |= fb_internal_net;
    }
    if (p.is_body_program()) {
        program_fallback |= fb_body_ctrl_flow;
    }

    std::vector<int8_t> cpu_cache(nodes.size(), -1);
    auto node_cpu = [&](size_t node_idx) {
        if (cpu_cache[node_idx] < 0) {
            cpu_cache[node_idx] = cpu_state(*nodes[node_idx]);
        }
        return cpu_cache[node_idx];
    };
    auto cpu_bits = [](int8_t s) -> uint32_t {
        if (s == cpu_sure) {
            return fb_cpu_impl;
        }
        if (s == cpu_maybe) {
            return fb_maybe_cpu;
        }
        return 0U;
    };
    auto tensor_bytes = [&](size_t t, bool& known) -> size_t {
        const program_node& n = *nodes[tensor_node[t]];
        const size_t port = t - base[tensor_node[t]];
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
    };

    res.m_opaque.resize(tensor_count, 0);
    for (size_t t = 0; t < tensor_count; ++t) {
        res.m_opaque[t] = info[t].opaque ? 1 : 0;
    }
    res.m_classes.reserve(class_tensors.size());
    for (const auto& tensors : class_tensors) {
        alias_class cls;
        cls.fallback = program_fallback;

        // members sorted by (PO rank, port): tensors are already in that order
        std::unordered_set<size_t> member_nodes;
        std::vector<size_t> allocators;
        for (size_t t : tensors) {
            const size_t ni = tensor_node[t];
            member_nodes.insert(ni);
            if (info[t].providers == 0) {
                allocators.push_back(t);
            }
        }
        size_t root_t = tensors.front();
        if (allocators.size() == 1) {
            root_t = allocators.front();
        } else {
            cls.fallback |= fb_role_conflict;
            cls.role_conflict_causes |= rc_allocators_not_one;
            if (!allocators.empty()) {
                root_t = allocators.front();
            }
        }

        bool sizes_known = true;
        const size_t root_bytes = tensor_bytes(root_t, sizes_known);
        size_t max_bytes = 0;

        for (size_t t : tensors) {
            const size_t ni = tensor_node[t];
            const program_node& n = *nodes[ni];
            alias_member m;
            m.id = tensor_id{to_uid32(n), tensor_space::OUTPUT, checked_port(static_cast<int64_t>(t - base[ni]))};
            m.node = &n;
            if (info[t].providers == 0) {
                m.kind = alias_kind::NONE;
                m.role = alias_role::allocator;
            } else {
                m.kind = info[t].kind;
                m.off = info[t].off;
                m.role = is_may(m.kind) ? alias_role::may_allocate_member : alias_role::zero_alloc_member;
            }
            m.first_edge = info[t].first_edge;
            m.edge_count = static_cast<uint8_t>(std::min<size_t>(res.m_edges_from[t].size(), 255));
            if (info[t].first_edge >= 0) {
                m.provider_node = res.m_edges[static_cast<size_t>(info[t].first_edge)].provider_node;
                m.provider_port = res.m_edges[static_cast<size_t>(info[t].first_edge)].provider_port;
            }
            m.opaque = info[t].opaque;
            cls.members.push_back(m);
            if (t == root_t) {
                cls.root = m.id;
                cls.root_node = &n;
            }

            cls.fallback |= cpu_bits(node_cpu(ni));
            if (n.is_in_shape_of_subgraph()) {
                cls.fallback |= fb_shape_of;
            }
            if (info[t].opaque) {
                cls.fallback |= fb_role_conflict;
                cls.role_conflict_causes |= rc_opaque;
            }
            // a concat predecessor that is itself a view / skippable node has two providers (cascaded concat is allowed)
            if (info[t].slot_pred && (n.can_be_optimized() || n.is_runtime_skippable()) && !n.is_type<concatenation>()) {
                cls.fallback |= fb_role_conflict;
                cls.role_conflict_causes |= rc_view_slot_pred;
            }
            if (is_persistent_type(n)) {
                cls.domain |= dm_persistent;
            }
            if (program_helpers::is_or_becomes_output(n)) {
                cls.domain |= dm_user_output;
            }
            bool known = true;
            const size_t bytes = tensor_bytes(t, known);
            if (!known) {
                sizes_known = false;
            } else {
                max_bytes = std::max(max_bytes, bytes);
            }
        }
        if (sizes_known && max_bytes > root_bytes) {
            cls.fallback |= fb_role_conflict;  // a member does not fit the root allocation
            cls.role_conflict_causes |= rc_member_exceeds_root;
        }
        if (cls.root_node != nullptr) {
            if (cls.root.index != 0) {
                cls.fallback |= fb_nonzero_port_root;
            }
            if (program_helpers::is_external_buffer_root(*cls.root_node) && !is_persistent_type(*cls.root_node)) {
                cls.domain |= dm_external_root;
            }
        }

        // readers: users that read a member tensor and are not members themselves
        std::unordered_set<const program_node*> seen;
        for (size_t t : tensors) {
            const size_t ni = tensor_node[t];
            const program_node& n = *nodes[ni];
            const int32_t port = static_cast<int32_t>(t - base[ni]);
            for (const auto* u : n.get_users()) {
                auto ui = idx_of.find(u);
                if (ui == idx_of.end() || (member_nodes.count(ui->second) != 0U)) {
                    continue;
                }
                bool reads = false;
                for (const auto& d : u->get_dependencies()) {
                    if (d.first == &n && std::max(0, d.second) == port) {
                        reads = true;
                        break;
                    }
                }
                if (!reads) {
                    continue;
                }
                if (u->is_type<shape_of>()) {
                    cls.fallback |= fb_shape_of;
                    continue;
                }
                if (seen.insert(u).second) {
                    cls.readers.push_back(u);
                    cls.fallback |= cpu_bits(node_cpu(ui->second));
                }
            }
        }
        std::sort(cls.readers.begin(), cls.readers.end(), [&](const program_node* a, const program_node* b) {
            return res.debug_po_rank(*a) < res.debug_po_rank(*b);
        });

        const size_t class_idx = res.m_classes.size();
        for (const auto& m : cls.members) {
            if (!res.m_class_of_tensor.emplace(key_of(m.id), class_idx).second) {
                ++res.m_duplicate_uids;
                res.m_colliding_keys.insert(key_of(m.id));
            }
            auto& per_port = res.m_class_of_node[m.node];
            if (per_port.size() <= m.id.index) {
                per_port.resize(static_cast<size_t>(m.id.index) + 1, std::numeric_limits<size_t>::max());
            }
            per_port[m.id.index] = class_idx;
        }
        res.m_classes.push_back(std::move(cls));
    }

#ifndef NDEBUG
    // The class partition must contain every owner the settled walk of program_helpers finds (single-port nodes; multi-port
    // consumers of a slot read a specific port and are covered by the per-port edges above). The walk is port-aware
    // (program_helpers::view_source_of_port), matching the per-port view edges built above.
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nports[i] != 1) {
            continue;
        }
        const auto owner = program_helpers::resolve_buffer_owner(*nodes[i], program_helpers::view_resolution::settled_only);
        auto oi = idx_of.find(owner.owner);
        if (oi == idx_of.end()) {
            continue;
        }
        const auto* a = res.class_of(*nodes[i], 0);
        const auto* b = res.class_of(*owner.owner, owner.owner_port);
        OPENVINO_ASSERT(a != nullptr && a == b, "[GPU] alias_analysis: node ", nodes[i]->id(), " is not in the class of its buffer owner ", owner.owner->id());
    }
#endif
    return res;
}

// ==============================================================================================================================
// UIA-2a: mutable_alias_graph & storage_graph
// ==============================================================================================================================

namespace {

alias_kind to_alias_kind(binding_certainty cert, alias_relation rel) {
    const bool may = (cert == binding_certainty::may_alias);
    switch (rel) {
    case alias_relation::view:
        return may ? alias_kind::MAY_VIEW : alias_kind::MUST_VIEW;
    case alias_relation::slice_write:
        return may ? alias_kind::MAY_SUBREGION : alias_kind::MUST_SUBREGION;
    case alias_relation::overwrite_mandatory:
    case alias_relation::overwrite_optional:
        return may ? alias_kind::MAY_INPLACE : alias_kind::MUST_INPLACE;
    case alias_relation::none:
        return alias_kind::NONE;
    }
    return alias_kind::NONE;
}

offset_tag to_offset_tag(offset_mode m) {
    switch (m) {
    case offset_mode::zero:
        return offset_tag::ZERO;
    case offset_mode::layout_padding:
        return offset_tag::LAYOUT_PADDING;
    case offset_mode::static_bytes:
        return offset_tag::STATIC_BYTES;
    case offset_mode::runtime_dynamic:
        return offset_tag::RUNTIME;
    }
    return offset_tag::ZERO;
}

}  // namespace

size_t mutable_alias_graph::tensor_index(const program_node& n, uint16_t port) const {
    auto it = m_tensor_base.find(&n);
    if (it == m_tensor_base.end() || port >= it->second.second) {
        return std::numeric_limits<size_t>::max();
    }
    return it->second.first + port;
}

const std::vector<size_t>& mutable_alias_graph::edges_from(const program_node& member, uint16_t port) const {
    static const std::vector<size_t> empty;
    const size_t t = tensor_index(member, port);
    return t == std::numeric_limits<size_t>::max() ? empty : m_edges_from[t];
}

const std::vector<size_t>& mutable_alias_graph::edges_into(const program_node& provider, uint16_t port) const {
    static const std::vector<size_t> empty;
    const size_t t = tensor_index(provider, port);
    return t == std::numeric_limits<size_t>::max() ? empty : m_edges_into[t];
}

bool mutable_alias_graph::tensor_is_opaque(const program_node& n, uint16_t port) const {
    const size_t t = tensor_index(n, port);
    return t != std::numeric_limits<size_t>::max() && m_opaque[t] != 0;
}

bool mutable_alias_graph::is_state_zero_copy_active(const program_node& rv_node, uint16_t port) const {
    const size_t t = tensor_index(rv_node, port);
    return t != std::numeric_limits<size_t>::max() && m_state_zero_copy[t] != 0;
}

const persistent_binding* mutable_alias_graph::binding_written_by(const program_node& writer) const {
    for (const auto& b : m_bindings) {
        for (const auto& w : b.writers) {
            if (w.writer == &writer) {
                return &b;
            }
        }
    }
    return nullptr;
}

const std::vector<input_write_effect>& mutable_alias_graph::write_effects_of(const program_node& n) const {
    static const std::vector<input_write_effect> empty;
    auto it = m_write_effects.find(&n);
    return it == m_write_effects.end() ? empty : it->second;
}

const std::vector<borrow_source_ref>& mutable_alias_graph::borrow_sources_of(const program_node& n, uint16_t out_port) const {
    static const std::vector<borrow_source_ref> empty;
    const size_t t = tensor_index(n, out_port);
    return t == std::numeric_limits<size_t>::max() ? empty : m_borrow_sources[t];
}

bool mutable_alias_graph::has_borrow_sources(const program_node& n, uint16_t out_port) const {
    const size_t t = tensor_index(n, out_port);
    return t != std::numeric_limits<size_t>::max() && (!m_borrow_sources[t].empty() || m_borrowed_by_ctrl_flow[t] != 0);
}

bool mutable_alias_graph::has_downstream_borrow_consumer(const program_node& n, uint16_t out_port) const {
    const size_t t = tensor_index(n, out_port);
    return t != std::numeric_limits<size_t>::max() && m_borrowed_by_ctrl_flow[t] != 0;
}

void mutable_alias_graph::for_each_tensor_user(const program_node& n,
                                               uint16_t port,
                                               const std::function<void(const program_node&, size_t)>& fn) const {
    std::unordered_set<const program_node*> visited;
    for (const auto* u : n.get_users()) {
        if (m_tensor_base.find(u) == m_tensor_base.end() || !visited.insert(u).second) {
            continue;
        }
        const auto& deps = u->get_dependencies();
        for (size_t d = 0; d < deps.size(); ++d) {
            if (deps[d].first == &n && std::max(0, deps[d].second) == static_cast<int32_t>(port)) {
                fn(*u, d);
            }
        }
    }
}

bool mutable_alias_graph::part_of_graph(const program_node& n, uint16_t port) const {
    return tensor_index(n, port) != std::numeric_limits<size_t>::max();
}

size_t mutable_alias_graph::po_rank(const program_node& n) const {
    auto it = m_po_rank.find(&n);
    return it == m_po_rank.end() ? std::numeric_limits<size_t>::max() : it->second;
}

size_t mutable_alias_graph::port_count_of(const program_node& n) const {
    auto it = m_tensor_base.find(&n);
    return it == m_tensor_base.end() ? 0 : it->second.second;
}

void mutable_alias_graph::remove_edge(const program_node& member, uint16_t port, int32_t dep_index) {
    const size_t t = tensor_index(member, port);
    if (t == std::numeric_limits<size_t>::max()) {
        return;
    }
    if (dep_index < 0 && member.is_type<read_value>()) {
        m_state_zero_copy[t] = 0;
        return;
    }
    for (size_t ei : m_edges_from[t]) {
        auto& e = m_edges[ei];
        if (!e.active) {
            continue;
        }
        if (dep_index < 0 || e.dep_index == dep_index) {
            e.active = false;
        }
    }
}

void mutable_alias_graph::clear_all_overwrite_and_state_view_edges() {
    std::fill(m_state_zero_copy.begin(), m_state_zero_copy.end(), char{0});
    for (auto& e : m_edges) {
        if (!e.active) {
            continue;
        }
        if ((e.relation == alias_relation::overwrite_mandatory || e.relation == alias_relation::overwrite_optional) &&
            !e.member_node->is_type<stateless_kv>()) {
            e.active = false;
        }
    }
}

mutable_alias_graph mutable_alias_graph::build(const program& p) {
    mutable_alias_graph g;
    for (const auto* n : p.get_processing_order()) {
        g.m_nodes.push_back(n);
    }

    std::unordered_map<uint32_t, const program_node*> node_by_uid;
    node_by_uid.reserve(g.m_nodes.size());
    for (size_t i = 0; i < g.m_nodes.size(); ++i) {
        g.m_po_rank.emplace(g.m_nodes[i], i);
        if (g.m_nodes[i]->get_unique_id() != 0) {
            node_by_uid.emplace(static_cast<uint32_t>(g.m_nodes[i]->get_unique_id()), g.m_nodes[i]);
        }
    }

    std::vector<size_t> nports(g.m_nodes.size(), 1);
    for (size_t i = 0; i < g.m_nodes.size(); ++i) {
        nports[i] = std::max<size_t>(nports[i], g.m_nodes[i]->get_outputs_count());
        nports[i] = std::max<size_t>(nports[i], g.m_nodes[i]->get_port_binding_specs().size());
    }
    for (const auto* n : g.m_nodes) {
        for (const auto& d : n->get_dependencies()) {
            auto it = g.m_po_rank.find(d.first);
            if (it != g.m_po_rank.end()) {
                nports[it->second] = std::max<size_t>(nports[it->second], static_cast<size_t>(std::max(0, d.second)) + 1);
            }
        }
    }

    std::vector<size_t> base(g.m_nodes.size() + 1, 0);
    for (size_t i = 0; i < g.m_nodes.size(); ++i) {
        base[i + 1] = base[i] + nports[i];
        g.m_tensor_base.emplace(g.m_nodes[i], std::make_pair(base[i], nports[i]));
    }
    const size_t tensor_count = base.back();
    auto tensor_of = [&](size_t ni, size_t port) {
        return base[ni] + port;
    };

    g.m_edges_from.resize(tensor_count);
    g.m_edges_into.resize(tensor_count);
    g.m_opaque.assign(tensor_count, 0);
    g.m_state_zero_copy.assign(tensor_count, 0);
    g.m_borrow_sources.resize(tensor_count);
    g.m_borrowed_by_ctrl_flow.assign(tensor_count, 0);

    auto find_binding = [&](const storage_key& key) -> persistent_binding& {
        for (auto& b : g.m_bindings) {
            if (b.key == key) {
                return b;
            }
        }
        g.m_bindings.push_back(persistent_binding{});
        g.m_bindings.back().key = key;
        return g.m_bindings.back();
    };
    auto variable_key = [](const std::string& id) {
        storage_key k;
        k.k = storage_key::kind::variable;
        k.variable_id = id;
        return k;
    };

    for (size_t i = 0; i < g.m_nodes.size(); ++i) {
        const program_node& n = *g.m_nodes[i];

        if (n.is_type<read_value>()) {
            find_binding(variable_key(n.as<read_value>().get_primitive()->variable_id)).aliases.emplace_back(&n, uint16_t{0});
            const auto& rv_spec = n.get_port_binding(0);
            if (!rv_spec.is_own_storage() || n.can_be_optimized()) {
                g.m_state_zero_copy[tensor_of(i, 0)] = 1;
            }
        } else if (n.is_type<assign>()) {
            find_binding(variable_key(n.as<assign>().get_primitive()->variable_id))
                .writers.push_back({&n, uint16_t{0}, persistent_writer_kind::assign_copy});
        }

        if (!n.get_dependencies().empty() && (n.is_type<stateless_kv>() || n.is_type<kv_cache>())) {
            const auto dep = n.get_dependency_with_port(0);
            bool target_ok = true;
            if (n.is_type<kv_cache>()) {
                const auto* owner = program_helpers::resolve_buffer_owner(*dep.first, program_helpers::view_resolution::settled_only).owner;
                target_ok = owner->is_type<read_value>() &&
                            owner->as<read_value>().get_primitive()->variable_id == n.as<kv_cache>().get_primitive()->variable_info.variable_id;
            }
            if (!target_ok) {
                for (size_t k = 0; k < nports[i]; ++k) {
                    g.m_opaque[tensor_of(i, k)] = 1;
                }
            } else if (n.is_type<kv_cache>()) {
                find_binding(variable_key(n.as<kv_cache>().get_primitive()->variable_info.variable_id))
                    .writers.push_back({&n, uint16_t{0}, persistent_writer_kind::kv_cache_inplace});
            } else {
                storage_key key;
                key.k = storage_key::kind::external_node;
                key.node = program_helpers::resolve_buffer_owner(*dep.first, program_helpers::view_resolution::settled_only).owner;
                find_binding(key).writers.push_back({&n, uint16_t{0}, persistent_writer_kind::stateless_kv_past});
            }
        }
        if (n.is_type<kv_cache>()) {
            const auto* kvp = n.as<kv_cache>().get_primitive().get();
            auto& b = find_binding(variable_key(kvp->variable_info.variable_id));
            if (kvp->indirect && nports[i] > 1) {
                b.writers.push_back({&n, uint16_t{1}, persistent_writer_kind::kv_cache_state_port});
                g.m_opaque[tensor_of(i, 1)] = 1;
            }
            if (kvp->compressed) {
                for (size_t k = 0; k < nports[i]; ++k) {
                    g.m_opaque[tensor_of(i, k)] = 1;
                }
                for (size_t k = 2; k < nports[i]; ++k) {
                    b.writers.push_back({&n, checked_port(static_cast<int64_t>(k)), persistent_writer_kind::kv_cache_state_port});
                }
            }
        }

        if (n.type()) {
            auto effects = n.type()->get_input_write_effects(n);
            if (!effects.empty()) {
                g.m_write_effects.emplace(&n, std::move(effects));
            }
        }

        for (size_t k = 0; k < nports[i]; ++k) {
            if (n.type()) {
                auto bsrcs = n.type()->get_port_borrow_sources(n, static_cast<uint16_t>(k));
                if (!bsrcs.empty()) {
                    auto& dst = g.m_borrow_sources[tensor_of(i, k)];
                    for (const auto& bs : bsrcs) {
                        if (bs.dep_idx >= 0 && static_cast<size_t>(bs.dep_idx) < n.get_dependencies().size()) {
                            const auto dep = n.get_dependency_with_port(static_cast<size_t>(bs.dep_idx));
                            if (g.m_po_rank.count(dep.first) != 0 && std::find(dst.begin(), dst.end(), bs) == dst.end()) {
                                dst.push_back(bs);
                            }
                        }
                    }
                }
            }

            const auto& spec = n.get_port_binding(k);
            if (spec.is_own_storage() || spec.relation == alias_relation::none) {
                continue;
            }

            const program_node* prov_node = nullptr;
            uint16_t prov_port = 0;
            int32_t dep_idx = -1;
            switch (spec.anchor) {
            case provider_anchor::none:
                break;
            case provider_anchor::input_dep:
                if (spec.edge_idx >= 0 && static_cast<size_t>(spec.edge_idx) < n.get_dependencies().size()) {
                    const auto dep = n.get_dependency_with_port(static_cast<size_t>(spec.edge_idx));
                    prov_node = dep.first;
                    prov_port = static_cast<uint16_t>(std::max(0, dep.second));
                    dep_idx = spec.edge_idx;
                }
                break;
            case provider_anchor::downstream_holder:
                if (spec.transient_holder != nullptr) {
                    prov_node = spec.transient_holder;
                } else if (spec.holder_uid != 0) {
                    auto hit = node_by_uid.find(spec.holder_uid);
                    if (hit != node_by_uid.end()) {
                        prov_node = hit->second;
                    }
                }
                prov_port = spec.provider_port;
                dep_idx = -1;
                break;
            case provider_anchor::self_output:
                prov_node = &n;
                prov_port = spec.provider_port;
                dep_idx = -1;
                break;
            }

            if (prov_node == nullptr) {
                continue;
            }
            const size_t member_t = tensor_of(i, k);
            const size_t prov_t = g.tensor_index(*prov_node, prov_port);
            if (prov_t == std::numeric_limits<size_t>::max() || prov_t == member_t) {
                continue;
            }
            // kv_cache whose dep(0) did not resolve to same-variable read_value is marked opaque above and gets no edge.
            if (n.is_type<kv_cache>() && g.m_opaque[member_t] != 0) {
                continue;
            }

            edge_origin origin = edge_origin::view;
            if (spec.anchor == provider_anchor::downstream_holder) {
                origin = edge_origin::concat_slot;
            } else if (n.is_type<kv_cache>()) {
                origin = edge_origin::kv_cache;
            } else if (n.is_type<stateless_kv>() && k == 0) {
                origin = edge_origin::stateless_kv;
            } else if (n.is_type<lora>()) {
                origin = edge_origin::lora;
            } else if (spec.relation == alias_relation::overwrite_mandatory) {
                origin = edge_origin::onednn_sum;
            } else if (spec.relation == alias_relation::overwrite_optional && n.get_preferred_impl_type() == impl_types::onednn) {
                origin = edge_origin::onednn_mul;
            }

            mutable_alias_edge e;
            e.member_node = &n;
            e.member_port = static_cast<uint16_t>(k);
            e.provider_node = prov_node;
            e.provider_port = prov_port;
            e.certainty = spec.certainty;
            e.relation = spec.relation;
            e.off_mode = spec.off_mode;
            e.anchor = spec.anchor;
            e.dep_index = dep_idx;
            e.static_byte_offset = spec.static_byte_offset;
            e.origin = origin;
            e.active = true;

            const size_t ei = g.m_edges.size();
            g.m_edges.push_back(e);
            g.m_edges_from[member_t].push_back(ei);
            g.m_edges_into[prov_t].push_back(ei);
        }
    }

    // Mark C_cf tensors (control-flow outputs with borrow_sources and their forward view closure).
    std::vector<size_t> cf_queue;
    for (size_t t = 0; t < tensor_count; ++t) {
        if (!g.m_borrow_sources[t].empty()) {
            g.m_borrowed_by_ctrl_flow[t] = 1;
            cf_queue.push_back(t);
        }
    }
    for (size_t qi = 0; qi < cf_queue.size(); ++qi) {
        const size_t cur = cf_queue[qi];
        for (size_t ei : g.m_edges_into[cur]) {
            const auto& e = g.m_edges[ei];
            if (!e.active) {
                continue;
            }
            const size_t mt = g.tensor_index(*e.member_node, e.member_port);
            if (mt != std::numeric_limits<size_t>::max() && g.m_borrowed_by_ctrl_flow[mt] == 0) {
                g.m_borrowed_by_ctrl_flow[mt] = 1;
                cf_queue.push_back(mt);
            }
        }
    }

    return g;
}

size_t storage_graph::tensor_index(const program_node& n, uint16_t port) const {
    auto it = m_tensor_base.find(&n);
    if (it == m_tensor_base.end() || port >= it->second.second) {
        return std::numeric_limits<size_t>::max();
    }
    return it->second.first + port;
}

const storage_class* storage_graph::class_of(const program_node& n, int32_t port) const {
    OPENVINO_ASSERT(port >= 0, "[GPU] storage_graph::class_of: negative port ", port);
    auto it = m_class_of_node.find(&n);
    if (it == m_class_of_node.end() || static_cast<size_t>(port) >= it->second.size()) {
        return nullptr;
    }
    const size_t idx = it->second[static_cast<size_t>(port)];
    return idx == std::numeric_limits<size_t>::max() ? nullptr : &m_classes[idx];
}

const storage_class* storage_graph::class_of(tensor_key key) const {
    auto it = m_class_of_key.find(key);
    return it == m_class_of_key.end() ? nullptr : &m_classes[it->second];
}

const std::vector<size_t>& storage_graph::edges_into(const program_node& provider, uint16_t port) const {
    static const std::vector<size_t> empty;
    const size_t t = tensor_index(provider, port);
    return t == std::numeric_limits<size_t>::max() ? empty : m_edges_into[t];
}

const std::vector<size_t>& storage_graph::edges_from(const program_node& member, uint16_t port) const {
    static const std::vector<size_t> empty;
    const size_t t = tensor_index(member, port);
    return t == std::numeric_limits<size_t>::max() ? empty : m_edges_from[t];
}

void storage_graph::for_each_tensor_user(const program_node& n,
                                         uint16_t port,
                                         const std::function<void(const program_node&, size_t)>& fn) const {
    std::unordered_set<const program_node*> visited;
    for (const auto* u : n.get_users()) {
        if (m_tensor_base.find(u) == m_tensor_base.end() || !visited.insert(u).second) {
            continue;
        }
        const auto& deps = u->get_dependencies();
        for (size_t d = 0; d < deps.size(); ++d) {
            if (deps[d].first == &n && std::max(0, deps[d].second) == static_cast<int32_t>(port)) {
                fn(*u, d);
            }
        }
    }
}

storage_graph storage_graph::build(const program& p, const mutable_alias_graph& g, const exec_axis& axis) {
    storage_graph sg;
    sg.m_axis = axis;
    sg.m_unified_active = ::cldnn::unified_active(p, axis);
    const auto& nodes = g.nodes();

    std::vector<size_t> nports(nodes.size(), 1);
    std::vector<size_t> base(nodes.size() + 1, 0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        nports[i] = std::max<size_t>(1, g.port_count_of(*nodes[i]));
        base[i + 1] = base[i] + nports[i];
        sg.m_tensor_base.emplace(nodes[i], std::make_pair(base[i], nports[i]));
    }
    const size_t tensor_count = base.back();
    std::vector<size_t> tensor_node(tensor_count);
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (size_t k = 0; k < nports[i]; ++k) {
            tensor_node[base[i] + k] = i;
        }
    }
    sg.m_edges_from.resize(tensor_count);
    sg.m_edges_into.resize(tensor_count);

    struct sg_tensor_info {
        alias_kind kind = alias_kind::NONE;
        offset_tag off = offset_tag::ZERO;
        uint32_t providers = 0;
        int32_t first_edge = -1;
        bool opaque = false;
    };
    std::vector<sg_tensor_info> info(tensor_count);
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (size_t k = 0; k < nports[i]; ++k) {
            info[base[i] + k].opaque = g.tensor_is_opaque(*nodes[i], static_cast<uint16_t>(k)) || nodes[i]->is_type<lora>();
        }
    }

    dsu sets(tensor_count);
    for (const auto& me : g.edges()) {
        if (!me.active) {
            continue;
        }
        const size_t mt = sg.tensor_index(*me.member_node, me.member_port);
        const size_t pt = sg.tensor_index(*me.provider_node, me.provider_port);
        if (mt == std::numeric_limits<size_t>::max() || pt == std::numeric_limits<size_t>::max() || mt == pt) {
            continue;
        }
        sets.unite(mt, pt);

        alias_edge ae;
        ae.member_node = me.member_node;
        ae.member_port = me.member_port;
        ae.provider_node = me.provider_node;
        ae.provider_port = me.provider_port;
        ae.kind = to_alias_kind(me.certainty, me.relation);
        ae.off = to_offset_tag(me.off_mode);
        ae.act = (me.certainty == binding_certainty::may_alias) ? edge_activity::MAYBE : edge_activity::ALWAYS;
        ae.dep_index = me.dep_index;
        ae.origin = me.origin;

        const size_t ei = sg.m_edges.size();
        sg.m_edges.push_back(ae);
        sg.m_edges_from[mt].push_back(ei);
        sg.m_edges_into[pt].push_back(ei);
        if (info[mt].providers++ == 0) {
            info[mt].kind = ae.kind;
            info[mt].off = ae.off;
            info[mt].first_edge = static_cast<int32_t>(ei);
        }
    }

#ifndef NDEBUG
    for (size_t t = 0; t < tensor_count; ++t) {
        OPENVINO_ASSERT(sg.m_edges_from[t].size() <= 1,
                        "[GPU] storage_graph I-U1 violation: tensor (",
                        nodes[tensor_node[t]]->id(),
                        ", port ",
                        t - base[tensor_node[t]],
                        ") has ",
                        sg.m_edges_from[t].size(),
                        " active provider edges");
    }
#endif

    std::vector<size_t> rep_to_class(tensor_count, std::numeric_limits<size_t>::max());
    std::vector<std::vector<size_t>> class_tensors;
    for (size_t t = 0; t < tensor_count; ++t) {
        const size_t rep = sets.find(t);
        if (rep_to_class[rep] == std::numeric_limits<size_t>::max()) {
            rep_to_class[rep] = class_tensors.size();
            class_tensors.emplace_back();
        }
        class_tensors[rep_to_class[rep]].push_back(t);
    }

    uint32_t program_fallback = 0;
    if (p.get_config().get_queue_type() != QueueTypes::in_order) {
        program_fallback |= fb_oooq;
    }
    if (p.is_internal_program()) {
        program_fallback |= fb_internal_net;
    }
    if (p.is_body_program()) {
        program_fallback |= fb_body_ctrl_flow;
    }

    std::vector<int8_t> cpu_cache(nodes.size(), -1);
    auto node_cpu = [&](size_t ni) {
        if (cpu_cache[ni] < 0) {
            cpu_cache[ni] = cpu_state(*nodes[ni]);
        }
        return cpu_cache[ni];
    };
    auto cpu_bits = [](int8_t s) -> uint32_t {
        if (s == cpu_sure) {
            return fb_cpu_impl;
        }
        if (s == cpu_maybe) {
            return fb_maybe_cpu;
        }
        return 0U;
    };
    auto tensor_bytes = [&](size_t t, bool& known) -> size_t {
        const program_node& n = *nodes[tensor_node[t]];
        const size_t port = t - base[tensor_node[t]];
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
    };

    sg.m_classes.reserve(class_tensors.size());
    for (const auto& tensors : class_tensors) {
        storage_class cls;
        cls.fallback = program_fallback;

        std::unordered_set<size_t> member_tensors(tensors.begin(), tensors.end());
        std::vector<size_t> allocators;
        for (size_t t : tensors) {
            if (info[t].providers == 0) {
                allocators.push_back(t);
            }
        }
        size_t root_t = tensors.front();
        if (allocators.size() == 1) {
            root_t = allocators.front();
        } else {
            cls.fallback |= fb_role_conflict;
            cls.role_conflict_causes |= rc_allocators_not_one;
            if (!allocators.empty()) {
                root_t = allocators.front();
            }
        }

        bool root_known = true;
        const size_t root_bytes = tensor_bytes(root_t, root_known);
        size_t max_must_bytes = 0;
        bool must_sizes_known = root_known;

        for (size_t t : tensors) {
            const size_t ni = tensor_node[t];
            const program_node& n = *nodes[ni];
            const uint16_t port = checked_port(static_cast<int64_t>(t - base[ni]));

            alias_member m;
            m.id = tensor_id{to_uid32(n), tensor_space::OUTPUT, port};
            m.node = &n;
            if (info[t].providers == 0) {
                m.kind = alias_kind::NONE;
                m.role = alias_role::allocator;
            } else {
                m.kind = info[t].kind;
                m.off = info[t].off;
                m.role = is_may(m.kind) ? alias_role::may_allocate_member : alias_role::zero_alloc_member;
            }
            m.first_edge = info[t].first_edge;
            m.edge_count = static_cast<uint8_t>(std::min<size_t>(sg.m_edges_from[t].size(), 255));
            if (info[t].first_edge >= 0) {
                m.provider_node = sg.m_edges[static_cast<size_t>(info[t].first_edge)].provider_node;
                m.provider_port = sg.m_edges[static_cast<size_t>(info[t].first_edge)].provider_port;
            }
            m.opaque = info[t].opaque;
            cls.members.push_back(m);

            if (t == root_t) {
                cls.root = tensor_key::make(to_uid32(n), tensor_space::output, port);
                cls.root_node = &n;
                cls.root_port = port;
            }

            cls.fallback |= cpu_bits(node_cpu(ni));
            if (n.is_in_shape_of_subgraph()) {
                cls.fallback |= fb_shape_of;
            }
            if (info[t].opaque) {
                cls.fallback |= fb_role_conflict;
                cls.role_conflict_causes |= rc_opaque;
            }
            if (is_persistent_type(n)) {
                cls.domain |= dm_persistent;
            }
            // UIA-3a-ii: a Result on port k > 0 marks the class of that port (union with the previous port-0 reading, so only more conservative)
            if (is_user_visible_tensor(n, port)) {
                cls.domain |= dm_user_output;
            }

            if (m.role != alias_role::may_allocate_member) {
                bool known = true;
                const size_t bytes = tensor_bytes(t, known);
                if (!known) {
                    must_sizes_known = false;
                } else {
                    max_must_bytes = std::max(max_must_bytes, bytes);
                }
            }
        }

        if (must_sizes_known && max_must_bytes > root_bytes) {
            cls.fallback |= fb_role_conflict;
            cls.role_conflict_causes |= rc_member_exceeds_root;
        }
        if (cls.root_node != nullptr && program_helpers::is_external_buffer_root(*cls.root_node) && !is_persistent_type(*cls.root_node)) {
            cls.domain |= dm_external_root;
        }

        // Direct readers: skip pure metadata shape_of; retain shape_of_subgraph_root & CPU/ctrl-flow readers.
        std::unordered_set<const program_node*> seen_readers;
        for (size_t t : tensors) {
            const size_t ni = tensor_node[t];
            const program_node& n = *nodes[ni];
            const uint16_t port = static_cast<uint16_t>(t - base[ni]);
            sg.for_each_tensor_user(n, port, [&](const program_node& u, size_t d) {
                if (u.is_type<shape_of>()) {
                    return;  // Pure host shape metadata reader: never pollutes V_inelig or readers
                }
                // Skip if u's only usage on this dep is an active intra-class alias edge from u to (n, port).
                bool is_intra_class_alias = false;
                const size_t up_cnt = sg.m_tensor_base.at(&u).second;
                for (size_t up = 0; up < up_cnt; ++up) {
                    const size_t ut = sg.tensor_index(u, static_cast<uint16_t>(up));
                    if (member_tensors.count(ut) == 0) {
                        continue;
                    }
                    for (size_t ei : sg.m_edges_from[ut]) {
                        const auto& ae = sg.m_edges[ei];
                        if (ae.provider_node == &n && ae.provider_port == port && ae.dep_index == static_cast<int32_t>(d)) {
                            is_intra_class_alias = true;
                            break;
                        }
                    }
                    if (is_intra_class_alias) {
                        break;
                    }
                }
                if (is_intra_class_alias) {
                    return;
                }
                const size_t ui = g.po_rank(u);
                if (u.is_in_shape_of_subgraph()) {
                    cls.fallback |= fb_shape_of;
                }
                cls.fallback |= cpu_bits(node_cpu(ui));
                if (seen_readers.insert(&u).second) {
                    cls.readers.push_back(&u);
                }
            });
        }

        const size_t class_idx = sg.m_classes.size();
        for (const auto& m : cls.members) {
            const tensor_key tk = tensor_key::make(m.id.uid, m.id.space, m.id.index);
            sg.m_class_of_key.emplace(tk, class_idx);
            auto& per_port = sg.m_class_of_node[m.node];
            if (per_port.size() <= m.id.index) {
                per_port.resize(static_cast<size_t>(m.id.index) + 1, std::numeric_limits<size_t>::max());
            }
            per_port[m.id.index] = class_idx;
        }
        sg.m_classes.push_back(std::move(cls));
    }

    // Register input_write_effects into target classes' effect_writers & lock EXTERNAL/STATE domains.
    for (const auto* w : nodes) {
        for (const auto& eff : g.write_effects_of(*w)) {
            if (eff.kind == write_effect_kind::persistent_var_write) {
                if (const auto* b = g.binding_written_by(*w)) {
                    for (const auto& al : b->aliases) {
                        if (!g.is_state_zero_copy_active(*al.first, al.second)) {
                            continue;
                        }
                        auto it = sg.m_class_of_node.find(al.first);
                        if (it != sg.m_class_of_node.end() && al.second < it->second.size()) {
                            auto& target_cls = sg.m_classes[it->second[al.second]];
                            target_cls.domain |= dm_persistent;
                            if (std::find(target_cls.effect_writers.begin(), target_cls.effect_writers.end(), w) ==
                                target_cls.effect_writers.end()) {
                                target_cls.effect_writers.push_back(w);
                            }
                        }
                    }
                }
                continue;
            }
            if (eff.dep_index >= w->get_dependencies().size()) {
                continue;
            }
            const auto dep = w->get_dependency_with_port(eff.dep_index);
            auto it = sg.m_class_of_node.find(dep.first);
            const size_t dp = static_cast<size_t>(std::max(0, dep.second));
            if (it == sg.m_class_of_node.end() || dp >= it->second.size()) {
                continue;
            }
            auto& target_cls = sg.m_classes[it->second[dp]];
            if (std::find(target_cls.effect_writers.begin(), target_cls.effect_writers.end(), w) == target_cls.effect_writers.end()) {
                target_cls.effect_writers.push_back(w);
            }
            if (eff.kind == write_effect_kind::paged_cache_update || eff.kind == write_effect_kind::aux_mutable_data_out) {
                target_cls.domain |= dm_external_root;
            }
        }
    }

    // Reverse-PO unidirectional borrow_sources propagation (sink -> source):
    // Propagates C_cf.readers (and non-cf view members of C_cf) plus dm_user_output into each candidate source class,
    // WITHOUT propagating dm_external_root and WITHOUT symmetric StorageUF union.
    for (size_t ri = nodes.size(); ri-- > 0;) {
        const program_node& cf = *nodes[ri];
        for (size_t out_p = 0; out_p < nports[ri]; ++out_p) {
            const auto& bsrcs = g.borrow_sources_of(cf, static_cast<uint16_t>(out_p));
            if (bsrcs.empty()) {
                continue;
            }
            const size_t cf_cls_idx = sg.m_class_of_node[&cf][out_p];
            const auto cf_readers = sg.m_classes[cf_cls_idx].readers;
            const auto cf_members = sg.m_classes[cf_cls_idx].members;
            const bool cf_is_output = (sg.m_classes[cf_cls_idx].domain & dm_user_output) != 0;

            for (const auto& bs : bsrcs) {
                if (bs.dep_idx < 0 || static_cast<size_t>(bs.dep_idx) >= cf.get_dependencies().size()) {
                    continue;
                }
                const auto dep = cf.get_dependency_with_port(static_cast<size_t>(bs.dep_idx));
                auto sit = sg.m_class_of_node.find(dep.first);
                if (sit == sg.m_class_of_node.end() || bs.dep_port >= sit->second.size()) {
                    continue;
                }
                const size_t src_cls_idx = sit->second[bs.dep_port];
                if (src_cls_idx == cf_cls_idx) {
                    continue;
                }
                auto& src_cls = sg.m_classes[src_cls_idx];
                // Source class has a Condition/Loop reader (CPU impl) -> rigorously in V_inelig (P0-7).
                src_cls.fallback |= fb_cpu_impl;
                if (cf_is_output) {
                    src_cls.domain |= dm_user_output;
                }
                auto append_reader = [&](const program_node* rd) {
                    if (rd == nullptr || rd == &cf || rd->is_type<shape_of>()) {
                        return;
                    }
                    if (std::find(src_cls.readers.begin(), src_cls.readers.end(), rd) == src_cls.readers.end()) {
                        src_cls.readers.push_back(rd);
                        const size_t rdi = g.po_rank(*rd);
                        if (rdi < nodes.size()) {
                            src_cls.fallback |= cpu_bits(node_cpu(rdi));
                        }
                        if (rd->is_in_shape_of_subgraph()) {
                            src_cls.fallback |= fb_shape_of;
                        }
                    }
                };
                for (const auto* rd : cf_readers) {
                    append_reader(rd);
                }
                for (const auto& cm : cf_members) {
                    if (cm.node != &cf) {
                        append_reader(cm.node);
                    }
                }
            }
        }
    }

    // Finalize deterministic ordering & class_iv for every storage_class.
    for (auto& cls : sg.m_classes) {
        std::sort(cls.readers.begin(), cls.readers.end(), [&](const program_node* a, const program_node* b) {
            return g.po_rank(*a) < g.po_rank(*b);
        });
        std::sort(cls.effect_writers.begin(), cls.effect_writers.end(), [&](const program_node* a, const program_node* b) {
            return g.po_rank(*a) < g.po_rank(*b);
        });

        // UIA-3b C11 (unconditional, does not read unified_active): before the interval pool (UIA-4) the pool has no protection for a static holder
        // whose readers or other members are dynamic (P1-B-X), nor for a class with a mul (overwrite_optional edge, decided per round).
        {
            const bool root_static = cls.root_node != nullptr && !cls.root_node->is_dynamic();
            bool dynamic_other = false;
            bool has_mul = false;
            for (const auto& m : cls.members) {
                if (m.node != cls.root_node && m.node->is_dynamic()) {
                    dynamic_other = true;
                }
                const size_t mt = sg.tensor_index(*m.node, m.id.index);
                if (mt != std::numeric_limits<size_t>::max()) {
                    for (size_t ei : sg.m_edges_from[mt]) {
                        has_mul = has_mul || sg.m_edges[ei].origin == edge_origin::onednn_mul;
                    }
                }
            }
            for (const auto* rd : cls.readers) {
                dynamic_other = dynamic_other || rd->is_dynamic();
            }
            // UIA-4 (C11): with the interval pool authoritative (unified_active) the pool judges the lifetimes of these classes; everywhere else the
            // bit stays and the class is rejected as before.
            if (((root_static && dynamic_other) || has_mul) && !sg.m_unified_active) {
                cls.fallback |= fb_needs_interval_protection;
            }
        }

        if (axis.valid()) {
            bool known = true;
            bool any_pos = false;
            bool inf = cls.user_visible();
            uint32_t lo = std::numeric_limits<uint32_t>::max();
            uint32_t hi = 0;
            auto touch = [&](const program_node* n, bool is_member) {
                const auto pos = axis.position(*n);
                if (!pos) {
                    if (is_member && (n->is_type<data>() || n->is_constant())) {
                        return;
                    }
                    known = false;
                    return;
                }
                any_pos = true;
                if (is_member) {
                    lo = std::min(lo, *pos);
                }
                hi = std::max(hi, *pos);
            };
            for (const auto& m : cls.members) {
                touch(m.node, true);
            }
            for (const auto* rd : cls.readers) {
                touch(rd, false);
            }
            for (const auto* ew : cls.effect_writers) {
                touch(ew, false);
            }
            if (any_pos && known) {
                if (lo == std::numeric_limits<uint32_t>::max()) {
                    lo = hi;
                }
                cls.class_iv.birth = lo;
                cls.class_iv.death = hi;
                cls.class_iv.death_inf = inf;
                cls.class_iv.valid = true;
            }
        }
    }

    if (sg.m_unified_active) {
        sg.build_pool_tables();
        sg.build_unmodeled_classes(p);
    }
    sg.fill_pool_info_cache(p);
    return sg;
}

void storage_graph::build_unmodeled_classes(const program& p) {
    // F27 / li_unmodeled_alias: selective_ssm re-points an output to input 5 without an alias edge: its output classes and the whole class of
    // input 5 are ineligible.
    m_unmodeled.clear();
    for (const auto* n : p.get_processing_order()) {
        if (!n->is_type<selective_ssm>()) {
            continue;
        }
        for (size_t port = 0; port < n->get_outputs_count(); ++port) {
            if (const auto* k = class_of(*n, static_cast<int32_t>(port))) {
                m_unmodeled.insert(k);
            }
        }
        if (n->get_dependencies().size() > 5) {
            const auto dep = n->get_dependency_with_port(5);
            if (const auto* k = class_of(*dep.first, dep.second)) {
                m_unmodeled.insert(k);
            }
        }
    }
}

storage_graph::node_pool_info storage_graph::compute_pool_info(const program_node& n) const {
    node_pool_info r;
    bool ok = m_axis.position(n).has_value();
    const size_t ports = std::max<size_t>(1, n.get_outputs_count());
    for (size_t port = 0; port < ports && ok; ++port) {
        const auto* k = class_of(n, static_cast<int32_t>(port));
        if (k == nullptr || k->has_fallback() || (k->domain & (dm_external_root | dm_persistent)) != 0 || !k->class_iv.valid ||
            m_unmodeled.count(k) != 0) {
            ok = false;
            break;
        }
        r.classes.push_back(k);
    }
    r.eligible = ok;
    return r;
}

void storage_graph::fill_pool_info_cache(const program& p) {
    // B-1: the cache is filled eagerly at the end of build() and is read-only afterwards (the runtime may call pool_info() from several streams that
    // share one program).
    m_pool_info_cache.clear();
    for (const auto* n : p.get_processing_order()) {
        m_pool_info_cache.emplace(n, compute_pool_info(*n));
    }
}

const storage_graph::node_pool_info& storage_graph::pool_info(const program_node& n) const {
    // Never writes the cache. A node that was not part of the processing order at build() time gets the safe default (eligible=false, no classes).
    static const node_pool_info k_unknown_node{};
    auto it = m_pool_info_cache.find(&n);
    return it != m_pool_info_cache.end() ? it->second : k_unknown_node;
}

bool storage_graph::interval_eligible(const program_node& n) const {
    return pool_info(n).eligible;
}

const std::vector<const storage_class*>& storage_graph::node_classes(const program_node& n) const {
    return pool_info(n).classes;
}

bool unified_active(const program& p, const exec_axis& axis) {
    const auto& cfg = p.get_config();
    return cfg.get_memory_optimization_mode() == ov::intel_gpu::MemoryOptMode::unified_pool && cfg.get_queue_type() == QueueTypes::in_order &&
           p.get_engine().type() == engine_types::ocl && p.get_engine().runtime_type() == runtime_types::ocl && !p.is_internal_program() &&
           !p.is_body_program() && axis.valid();
}

void storage_graph::build_pool_tables() {
    m_total_exec_len = static_cast<uint32_t>(m_axis.size());
    struct acc {
        int64_t lo = std::numeric_limits<int64_t>::max();
        int64_t hi = -1;
        bool known = true;
        bool inf = false;
    };
    std::unordered_map<tensor_key, acc, tensor_key_hasher> memo;
    const auto key_of = [](const program_node& n, uint16_t port) {
        return tensor_key::make(to_uid32(n), tensor_space::output, port);
    };
    // own contribution of one tensor: the position of its node, the positions of its readers (pure shape_of readers are skipped), the output mark
    const auto own = [&](const program_node& n, uint16_t port) {
        acc a;
        if (const auto pos = m_axis.position(n)) {
            a.lo = std::min<int64_t>(a.lo, *pos);
            a.hi = std::max<int64_t>(a.hi, *pos);
        } else if (!n.is_type<data>() && !n.is_constant()) {
            a.known = false;
        }
        if (is_user_visible_tensor(n, port)) {
            a.inf = true;
        }
        for_each_tensor_user(n, port, [&](const program_node& u, size_t) {
            if (u.is_type<shape_of>()) {
                return;
            }
            if (const auto up = m_axis.position(u)) {
                a.hi = std::max<int64_t>(a.hi, *up);
            } else {
                a.known = false;
            }
        });
        return a;
    };
    const auto merge = [](acc& into, const acc& from) {
        into.lo = std::min(into.lo, from.lo);
        into.hi = std::max(into.hi, from.hi);
        into.known = into.known && from.known;
        into.inf = into.inf || from.inf;
    };
    // closure(t) = own(t) united with closure(m) of every member m that aliases t (edges are a forest: one provider per tensor, I-U1).
    // Iterative post-order walk: view / sum chains can be deep.
    struct frame {
        const program_node* n;
        uint16_t port;
        size_t next_edge;
        acc a;
    };
    const auto closure = [&](const program_node& n0, uint16_t port0) -> acc {
        if (auto it = memo.find(key_of(n0, port0)); it != memo.end()) {
            return it->second;
        }
        std::vector<frame> stack;
        stack.push_back({&n0, port0, 0, own(n0, port0)});
        std::unordered_set<tensor_key, tensor_key_hasher> on_stack{key_of(n0, port0)};
        while (!stack.empty()) {
            auto& f = stack.back();
            const auto& into = edges_into(*f.n, f.port);
            if (f.next_edge < into.size()) {
                const auto& e = m_edges[into[f.next_edge++]];
                const auto child = key_of(*e.member_node, e.member_port);
                if (const auto it = memo.find(child); it != memo.end()) {
                    merge(f.a, it->second);
                } else if (on_stack.insert(child).second) {
                    stack.push_back({e.member_node, e.member_port, 0, own(*e.member_node, e.member_port)});
                } else {
                    f.a.known = false;  // cycle: cannot happen in a forest, fail closed
                }
                continue;
            }
            const auto done = f.a;
            const auto kdone = key_of(*f.n, f.port);
            memo[kdone] = done;
            on_stack.erase(kdone);
            stack.pop_back();
            if (!stack.empty()) {
                merge(stack.back().a, done);
            }
        }
        return memo.at(key_of(n0, port0));
    };

    for (const auto& cls : m_classes) {
        for (const auto& m : cls.members) {
            const auto tk = tensor_key::make(m.id.uid, m.id.space, m.id.index);
            pool_interval iv;  // invalid
            if (cls.class_iv.valid) {
                iv = cls.class_iv;
                const bool is_root = cls.root == tk;
                if (!is_root && cls.effect_writers.empty()) {
                    const auto c = closure(*m.node, m.id.index);
                    // contained in the class interval, otherwise the class interval stays (never drop the member)
                    if (c.known && c.hi >= 0 && c.lo >= static_cast<int64_t>(cls.class_iv.birth) &&
                        (cls.class_iv.death_inf || c.hi <= static_cast<int64_t>(cls.class_iv.death))) {
                        iv.birth = static_cast<uint32_t>(c.lo);
                        iv.death = static_cast<uint32_t>(c.hi);
                        iv.death_inf = c.inf;
                        iv.valid = true;
                    }
                }
            }
            m_tensor_iv[tk] = iv;
        }
    }
}

pool_request storage_graph::make_output_request(const program_node& n, uint16_t port) const {
    pool_request r;
    r.tkey = tensor_key::make(to_uid32(n), tensor_space::output, port);
    r.total_exec_len = m_total_exec_len;
    r.eligible = m_unified_active && interval_eligible(n);
    if (const auto* k = class_of(n, port)) {
        // The same-class exclusion in the pool only protects a root that is itself a pool user (members may alias the root's block). A root
        // that never lives in the pool (constant/data, shape_of subgraph, persistent variable) cannot be overwritten through a pool block; members
        // that allocate on their own are then ordered by their intervals and the oooq restriction alone. Such classes are interval-ineligible
        // (dm_external_root / dm_persistent / fb_shape_of, compute_pool_info) and their same-class pairs and rows keep the oooq entries
        // (fallback_boundary leaf filter, S1' extraction, Debug check verify_fallback_boundary_superset). Forward constraint: if P2-b / Phase 4s /
        // a linear boundary pass stops producing those same-class entries, re-audit this condition.
        if (k->root_node != nullptr && k->root_node->may_use_mempool() && !k->root_node->is_in_shape_of_subgraph()) {
            r.class_root = k->root;
        }
        r.interval = tensor_interval(n, port);
    }
    return r;
}

pool_interval storage_graph::tensor_interval(const program_node& n, uint16_t port) const {
    if (!m_unified_active) {
        return {};
    }
    const auto it = m_tensor_iv.find(tensor_key::make(to_uid32(n), tensor_space::output, port));
    return it != m_tensor_iv.end() ? it->second : pool_interval{};
}

pool_request storage_graph::make_internal_request(const program_node& n, uint16_t index) const {
    pool_request r;
    r.tkey = tensor_key::make(to_uid32(n), tensor_space::internal_buf, index);
    r.total_exec_len = m_total_exec_len;
    r.eligible = m_unified_active && interval_eligible(n);
    if (const auto pos = m_axis.position(n)) {
        r.interval.birth = *pos;
        r.interval.death = *pos;
        r.interval.valid = true;
    }
    return r;
}

}  // namespace cldnn
