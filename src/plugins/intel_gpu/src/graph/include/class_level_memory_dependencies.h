// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// Class-level memory pool identity for in-place Concat holders and oneDNN in-place sum classes.
//
// The alias_analysis engine partitions the output tensors into alias classes. For an admitted class the holder (the in-place concat) is the
// only allocator: it becomes the single pool user of the class under its own uid ("class root"), the slot predecessors allocate nothing,
// and the restriction sets are rewritten so that the root conflicts with everything any member conflicts with (both directions).
// Members keep their own uid (their internal buffers still use it) and gain the root uid.
//
// Layers:
//   pool_admission_reject_mask(): which classes may be promoted (0 == admitted).
//   materialize_class_restrictions(): pure function over a restriction_store, directly testable.
//   class_level_memory_dependencies: the pass that wires both to a program (runs at the end of prepare_memory_dependencies).

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "alias_analysis.h"
#include "pass_manager.h"

namespace cldnn {

namespace class_level {

enum pool_reject : uint32_t {
    rj_program_level = 1u << 0,      // legacy mode / out_of_order / internal / body / memory pool disabled
    rj_placement = 1u << 1,          // class placement is not POOL (fallback or domain reasons)
    rj_root_kind = 1u << 2,          // root is not an in-place concat holder on port 0
    rj_root_not_shareable = 1u << 3, // root can_share_buffer()==false (owner marking of a sum chain) or is an output
    rj_member_kind = 1u << 4,        // a member is not a plain slot / view of the class
    rj_dynamic = 1u << 5,            // dynamic or runtime skippable member, dynamic reader
    rj_no_mempool = 1u << 6,         // member does not use the memory pool
    rj_multi_output = 1u << 7,       // multi output member or member on a port != 0
    rj_reused_eltw = 1u << 8,        // oneDNN in-place writer in the class or writing into a class tensor
    rj_ambiguous_uid = 1u << 9,      // uid shared by several nodes
    rj_external_root = 1u << 10,     // member is an external buffer root
    rj_shape_of_reader = 1u << 11,   // reader in a shape_of subgraph
    rj_duplicate_root_dep = 1u << 12, // the same producer node feeds the root on several edges (any port); one slot cannot hold both
    rj_holder_padding = 1u << 13,    // dynamic holder or slot predecessor carries padding or a blocked format
    rj_mixed_dynamic = 1u << 14,     // static member or reader in a dynamic holder class
    // sum classes
    rj_sum_provenance = 1u << 15,    // the basic_memory_dependencies marks of the writers do not form a single owner chain rooted at the class root
    rj_sum_writer = 1u << 16,        // a writer is not a plain static frozen in-place sum writer (flags / layout / frozen entry)
    rj_sum_root_padded = 1u << 17,   // the root layout carries padding
};

std::string to_string(uint32_t reject_mask);

// 0 if the class is admitted. uid_is_ambiguous is injectable (alias_analysis::uid_is_ambiguous in production).
// deferred_sum_marks: nodes basic_memory_dependencies did not mark non-shareable because the sum root pool defers the mark of
// the chain root / owner of an in-place sum writer. Such a root is non-shareable exactly like in the legacy mode (concat roots keep the
// the behaviour without sum classes). nullptr == nothing deferred.
uint32_t pool_admission_reject_mask(const alias_class& k, const program& p, const std::function<bool(uint32_t)>& uid_is_ambiguous,
                                    const std::unordered_set<const program_node*>* deferred_sum_marks = nullptr);

// Restriction sets indexed by node position. Implemented over program nodes by the pass and over plain vectors by unit tests.
class restriction_store {
public:
    virtual ~restriction_store() = default;
    virtual size_t size() const = 0;
    virtual uint32_t uid(size_t node) const = 0;
    // sorted ascending, no duplicates. The reference is invalidated by insert().
    virtual const std::vector<uint32_t>& values(size_t node) const = 0;
    virtual void insert(size_t node, uint32_t uid) = 0;
};

struct simple_restriction_store : restriction_store {
    std::vector<uint32_t> uids;
    std::vector<std::vector<uint32_t>> sets;
    size_t size() const override {
        return uids.size();
    }
    uint32_t uid(size_t node) const override {
        return uids[node];
    }
    const std::vector<uint32_t>& values(size_t node) const override {
        return sets[node];
    }
    void insert(size_t node, uint32_t id) override;
    bool contains(size_t node, uint32_t id) const;
};

struct promoted_class {
    size_t root = 0;                // node index of the holder
    std::vector<size_t> members;    // node indices, includes the root
};

// View-owner closure step: the buffer owners of the views in the restriction set of a root. Given the uid u of a node, appends the uid of the owner
// of every output port k of u (resolve_buffer_owner(node, settled_only, false, k).owner) for which that owner is not the node itself. A uid shared by
// several nodes yields the union. Production: built over the program nodes by class_level_memory_dependencies::run.
using view_owner_fn = std::function<void(uint32_t u, std::vector<uint32_t>& owner_uids)>;

// The production callback: resolve_buffer_owner over the nodes of a program (memoised per uid; the settled flags must not change while it lives).
// `nodes` must outlive the callback only for the duration of this call (the callback keeps its own copy of the pointers).
view_owner_fn make_program_view_owner_fn(const std::vector<program_node*>& nodes);

// Union step: the restriction set of the root gains the union of the original restriction sets of its members; member symmetrisation step: a node X that is restricted against a member gets the root uid and the root gets X's uid; root symmetrisation step: the restriction set of the root is symmetrised;
// view-owner closure step (only with view_owners != nullptr): for every promoted root r and every u in its restriction set (snapshot), every owner o of u that is not a node of r's own class
// enters the restriction set of r, and every node with uid o gets uid(r) (single pass: o is a non-view node or a concat holder, so there is no cascade).
// The input must be the restriction state before this function (the original restrictions). Returns the number of (r, o) closures that added something in the view-owner closure step.
size_t materialize_class_restrictions(restriction_store& store, const std::vector<promoted_class>& classes, const view_owner_fn* view_owners = nullptr);

// Debug verifier of the view-owner closure step: for every promoted root r, every u in its restriction set and every owner o of u outside r's class: uid(o) in that set and every
// node with uid o carries uid(r). Empty string == ok.
std::string check_view_owner_closure(const restriction_store& after, const std::vector<promoted_class>& classes, const view_owner_fn& view_owners);

std::vector<std::vector<uint32_t>> snapshot_restrictions(const restriction_store& store);

// Debug verifier of the class restriction invariants (both directions, symmetry, growth only by root uids) for a store after materialize_class_restrictions() given the snapshot of the original restrictions. Empty string == ok.
std::string check_class_invariants(const restriction_store& after, const std::vector<std::vector<uint32_t>>& r0, const std::vector<promoted_class>& classes);

// Routes of in-place writers: no in-place writer, its reused dependency or the buffer owner of that dependency
// may carry a class route (POOL_AS_ROOT / ZERO_ALLOC_MEMBER); every promoted root is shareable and no promoted class has an in-place member.
// An in-place sum writer may have a POOL_AS_ROOT dependency / owner only if that node is the promoted root of the sum class of the writer;
// MUST_INPLACE members are only allowed in a promoted sum class (never in a concat class), MAY_INPLACE members never.
// Evaluated after the flags were set. Empty string == ok.
std::string check_promoted_class_state(const program& p);

// =================================================================================================================================
// Census of the oneDNN in-place sum classes. Read-only: nothing here writes a node flag, a restriction set or a pool field. The pass uses
// the census to decide which sum classes are promoted: a class whose reject mask is 0 becomes a pool class with the sum root as its root.
// =================================================================================================================================

// Program-level predicate (single implementation for the census and the promotion). Optional `why` receives the first reason that makes it
// false: legacy_mode / memory_pool_off / oooq / internal / body / no_report / conflict_resolution_skipped:<reason>.
bool sum_root_pool_active(const program& p, std::string* why = nullptr);

// What basic_memory_dependencies marked for every surviving static sum writer W: (legacy_root, owner), and the inverse index.
struct sum_root_marks_index {
    std::unordered_map<const program_node*, std::pair<const program_node*, const program_node*>> of_writer;   // W -> (legacy_root, owner)
    std::unordered_map<const program_node*, std::vector<const program_node*>> writers_marking;               // n -> writers that mark n (legacy_root or owner)
};
// marked_nodes: receives the writable union of {legacy_root, owner} over all writers (what basic_memory_dependencies defers), de-duplicated.
sum_root_marks_index collect_sum_root_marks(const program& p, std::vector<program_node*>* marked_nodes = nullptr);

// With the sum root pool active basic_memory_dependencies marks only the sum writers; the chain roots / owners
// ("marked") are written non-shareable here, for every node except the promoted sum roots, on EVERY exit of the pass (RAII), so the flags of a
// rejected class equal the ones of the legacy mode. apply() is idempotent and may be called early; it never throws.
struct sum_root_backfill {
    std::vector<program_node*> marked;
    std::unordered_set<const program_node*> promoted;
    bool applied = false;
    void apply();
    sum_root_backfill() = default;
    explicit sum_root_backfill(std::vector<program_node*> m) : marked(std::move(m)) {}
    sum_root_backfill(const sum_root_backfill&) = delete;
    sum_root_backfill& operator=(const sum_root_backfill&) = delete;
    ~sum_root_backfill() {
        apply();
    }
};

// A class with at least one onednn_sum member edge (hypothetical edges count when include_hypothetical; tests only).
bool is_sum_candidate_class(const alias_class& k, const alias_analysis& aa, bool include_hypothetical = false);

// Reject mask of a sum class (0 == the class could be promoted). Pure: every input is a parameter (marks and uid ambiguity are
// injectable). include_hypothetical: hypothetical edges are treated like onednn_sum and the frozen-entry check of the writers is skipped (hand graphs).
// The root shareability check must be evaluated in the deferred state (unified_pool mode: basic_memory_dependencies did not mark the chain root / owner), where
// can_share_buffer()==false can only come from a non-sum source; the rule is the exact `!can_share_buffer() || is_output()`.
uint32_t sum_class_reject_mask(const alias_class& k, const alias_analysis& aa, const program& p, const sum_root_marks_index& marks,
                               const std::function<bool(uint32_t)>& uid_is_ambiguous, bool include_hypothetical = false);

struct sum_class_info {
    const alias_class* cls = nullptr;   // valid while the alias_analysis lives
    std::string root_id;
    size_t members = 0, writers = 0, views = 0, readers = 0;
    uint64_t root_bytes = 0;
    bool root_padded = false;
    bool downgraded_by_conflict_resolution = false;   // the root is a writer that resolve_inplace_conflicts downgraded
    bool mixed_concat = false;       // some member is a concat slot (MUST_SUBREGION)
    uint32_t mask = 0;
};

struct sum_census {
    size_t candidates = 0, would_promote = 0, rejected = 0, promoted = 0;
    uint64_t would_promote_root_bytes = 0;
    size_t downgraded_roots = 0, mixed_concat = 0, padded_roots = 0, no_edge_sum = 0;
    size_t view_owner_closures = 0;   // (r, o) closures of the view-owner closure step (concat and sum classes together); filled by the pass
    std::map<uint32_t, size_t> reasons;   // reject bit -> number of classes
    std::vector<sum_class_info> classes;
    int64_t us = 0;
    std::string summary() const;
};

// Walks the alias classes of `p` and reports. Needs p.get_alias_analysis() (nullptr -> empty census). Never throws on a well formed program.
// marks: precomputed collect_sum_root_marks(p) (nullptr: computed here). The census does not know which classes were promoted (the pass sets
// `promoted` and `view_owner_closures`).
sum_census run_sum_census(const program& p, const sum_root_marks_index* marks = nullptr);

}  // namespace class_level

class class_level_memory_dependencies : public base_pass {
public:
    class_level_memory_dependencies() : base_pass("class_level_memory_dependencies") {}
    void run(program& p) override;
};

}  // namespace cldnn
