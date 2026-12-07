// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>

#include <fstream>
#include <list>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "concatenation_inst.h"
#include "condition_inst.h"
#include "convolution_inst.h"
#include "eltwise_inst.h"
#include "fully_connected_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "layout_optimizer.h"
#include "lora_inst.h"
#include "program_helpers.h"
#include "quantize_inst.h"
#include "read_value_inst.h"

#define GPU_DEBUG_LOG_PASS GPU_DEBUG_LOG << "[" << get_name() << "] "

namespace cldnn {
class base_pass {
    friend class pass_manager;

public:
    explicit base_pass(const std::string& pass_name) : name(pass_name) {}
    virtual void run(program& p) = 0;
    std::string get_name() {
        return name;
    }

private:
    const std::string name;
};

// Reorders grouped FC decompression scale/zp for OCL/oneDNN; returns the inserted reorder nodes.
std::vector<program_node*> reorder_fc_decompression_params_if_needed(fully_connected_node& fc_node, program& p);

// u2 FCs whose scale/zp reorder waits for implementation selection (CM keeps them bfyx). A scalar zero point never
// reaches CM (it needs a per-group tensor), so those, e.g. TernOCL, reorder in prepare_quantization as before.
inline bool defer_u2_decompression_reorder(const fully_connected_node& fc_node) {
    const auto& prim = fc_node.get_primitive();
    return prim->compressed_weights && fc_node.get_input_layout(1).data_type == data_types::u2 && !prim->decompression_zero_point_scalar.has_value();
}

class pass_manager {
public:
    explicit pass_manager(program& p);
    void run(program& p, base_pass& pass);
    uint32_t get_pass_count() const {
        return pass_count;
    }
    uint32_t inc_pass_count() { return ++pass_count; }
    ~pass_manager() = default;

private:
    uint32_t pass_count;
    std::ofstream graph_opt_log;
};

class add_required_reorders : public base_pass {
public:
    add_required_reorders() : base_pass("add_required_reorders") {}

private:
    void run(program& p) override;
    static void add_reorder(program& p, program_node* node, program_node* usr, bool keep_original_dt = false);
    static bool test_format(cldnn::program_node& node, format requested_format);
};

class compile_graph : public base_pass {
public:
    compile_graph() : base_pass("compile_graph") {}

private:
    void run(program& p) override;
};

class graph_initializations : public base_pass {
public:
    graph_initializations() : base_pass("init") {}

private:
    void run(program& p) override;
    static void set_outputs(program& p);
};

class handle_reshape : public base_pass {
public:
    handle_reshape() : base_pass("handle_reshape") {}

private:
    void run(program& p) override;
};

class mark_nodes : public base_pass {
public:
    mark_nodes() : base_pass("analyzed_graph") {}

private:
    void run(program& p) override;
};

class mark_state_init_subgraphs : public base_pass {
    // This optimization pass aggregates nodes into state initializer subgraphs
public:
    mark_state_init_subgraphs() : base_pass("mark_state_init_subgraphs") {}

private:
    void run(program& p) override;
    static void mark_init_subgraph(program& p, read_value_node& node);
};

// F9: in_order only, moves the predecessors of every runtime-optimizable concat right before it (the same move network::build_exec_order
// performs), so that processing order == exec order. In all queue types, cancels concats whose predecessors cannot be re-issued safely.
class order_runtime_concat_predecessors : public base_pass {
public:
    order_runtime_concat_predecessors() : base_pass("order_runtime_concat_predecessors") {}

private:
    void run(program& p) override;
};

// in_order only: moves tensor-expanding producers that do not depend on the main data path (e.g. the AdaLN Gather) and the cheap
// view/eltwise nodes depending only on them to right before their first user, so their (otherwise overlapping) lifetimes get short and
// the memory pool can reuse their outputs. Keeps the processing order topological.
class sink_expanding_producers : public base_pass {
public:
    sink_expanding_producers() : base_pass("sink_expanding_producers") {}

private:
    void run(program& p) override;
};

class mark_shape_of_subgraphs : public base_pass {
    // This optimization pass aggregates nodes into shape_of subgraphs for further optimizations.
    // There are few key requirements to decide if node belongs to shape_of subgraph or not:
    // - Node type is shape_of OR
    // - All node's dependencies are marked as members of shape_of subgraphs OR
    // - Node is a shape infer dependency of any user
public:
    mark_shape_of_subgraphs() : base_pass("mark_shape_of_subgraphs") {}

private:
    void run(program& p) override;
    static void look_for_shape_of_subgraph(program_node& node);
    static bool can_mark_node(const program_node& node);
    static void mark_node(program_node& node);
};

class prepare_buffer_fusing : public base_pass {
public:
    prepare_buffer_fusing() : base_pass("prepare_buffer_fusing") {}

private:
    void run(program& p) override;
};

class prepare_quantization : public base_pass {
public:
    prepare_quantization() : base_pass("prepare_quantization") {}

private:
    void run(program& p) override;
    static void handle_quantize_node(program& p, quantize_node& quantize_node);
    static void prepare_dequantize_merge(program& p, eltwise_node& eltwise_node);
    static void remove_fake_reorders(program& p, reorder_node& reorder_node);
    static void prepare_scale_shift_opt(program& p, quantize_node& quantize_node);
    static bool optimize_quantize(program& p, quantize_node& quantize_node);
};

// TODO: Remove this pass once no unexpected reshapes/reorders are added during ov::Model -> cldnn::topology conversion
class prepare_primitive_fusing_through : public base_pass {
public:
    prepare_primitive_fusing_through() : base_pass("prepare_primitive_fusing_through") {}
    void run(program& p) override;
};

class prepare_primitive_fusing : public base_pass {
public:
    explicit prepare_primitive_fusing() : base_pass("prepare_primitive_fusing") {}

private:
    void run(program& p) override;
    static void fuse_bias(program& p);
    static void fuse_swiglu(program& p);
    static void fuse_reorders(program& p);
    static void fuse_simple_primitives(program& p);
    static void fuse_constant_transposes(program& p);
    static void optimize_fused_ops(program& p);
    static void remove_redundant_reshape(program& p);
};

class pre_replace_deconv : public base_pass {
public:
    explicit pre_replace_deconv() : base_pass("pre_replace_deconv") {}

private:
    void run(program& p) override;
};

class prepare_padding : public base_pass {
public:
    explicit prepare_padding(bool output_size_handling_enabled_switch)
        : base_pass("prepare_padding"),
          output_size_handling_enabled(output_size_handling_enabled_switch) {}
    static cldnn::padding get_needed_padding_for_convolution(convolution_node& node);

private:
    void run(program& p) override;
    bool output_size_handling_enabled;
};

class post_input_reorder : public base_pass {
public:
    post_input_reorder() : base_pass("post_input_reorder") {}

private:
    void run(program& p) override;
    static program_node& add_reorder(program& p, program_node* node, program_node* usr, const layout& reorder_layout);
};

class post_optimize_weights : public base_pass {
public:
    explicit post_optimize_weights(reorder_factory& rf_ref);

private:
    struct weights_bias_offset {
        size_t weights_offset;
        size_t bias_offset;

        // When using this ctor weights offset is added to the bias_offset
        weights_bias_offset(const size_t w_offset, const size_t b_offset) : weights_offset(w_offset), bias_offset(weights_offset + b_offset) {}
    };

    void run(program& p) override;
    template <typename T>
    weights_bias_offset get_weights_bias_offset(const T& node);
    template <typename T>
    void optimize_weights(T& node, program& p);
    static void select_implementation(program& p, program_node& node);
    static void add_weights_rotation(program& p, program_node& weights_reorder_node);
    void add_lstm_weights_reorder(primitive_id input_id,
                                  std::shared_ptr<WeightsReorderParams> reorder_params,
                                  program& p,
                                  cldnn::program_node& /*prev*/,
                                  cldnn::program_node& /*node*/,
                                  size_t /*i*/);
    static void add_gru_weights_reorder(primitive_id input_id, program& p, cldnn::program_node& /*prev*/, cldnn::program_node& /*node*/, size_t /*i*/);
    void add_lstm_bias_reorder(primitive_id input_id,
                               std::shared_ptr<WeightsReorderParams> reorder_params,
                               program& p,
                               cldnn::program_node& /*prev*/,
                               cldnn::program_node& /*node*/,
                               size_t /*i*/);
    reorder_factory& _rf;

    std::map<reorder_cache_key, program_node*> _cached_lstm_weights_reorder;
    std::map<reorder_cache_key, program_node*> _cached_lstm_bias_reorder;
};

class propagate_constants : public base_pass {
public:
    propagate_constants() : base_pass("propagate_constants") {}

private:
    void run(program& p) override;
    std::list<std::tuple<primitive_id, memory::ptr, std::tuple<std::shared_ptr<weightless_cache_manager>, std::shared_ptr<layout>, std::shared_ptr<reorder>>>>
    calculate(engine& engine, const ExecutionConfig& config, std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
              const std::map<primitive_type_id, bool>& onednn_impls);
    static bool has_non_const_user(program_node& node);
    void handle_constant(program& prog, program_node& node);
    void add_constant(program& prog, program_node& node);
    void add_deps_to_tpl(program& prog, const std::vector<std::pair<program_node*, int32_t>>& deps);

    bool has_non_trivial_constants = false;
    std::list<typed_program_node<data>*> const_inputs;
    std::vector<primitive_id> const_outputs;
    std::set<std::shared_ptr<program_node>> nodes;
};

class remove_redundant_reorders : public base_pass {
public:
    explicit remove_redundant_reorders(bool enable_reorder_fusing = false, bool update_implementations = false, bool remove_output_reorders = false);
    void run(program& p) override;

private:
    bool enable_reorder_fusing;
    bool update_implementations;
    bool remove_output_reorders;
};

class reorder_inputs : public base_pass {
public:
    reorder_inputs(reorder_factory& rf_ref);

private:
    void run(program& p) override;
    virtual void run(program& p, reorder_factory& rf);
    reorder_factory& _rf;
};

class select_preferred_formats : public base_pass {
public:
    explicit select_preferred_formats() : base_pass("select_preferred_formats") {}

private:
    void run(program& p) override;
};

class trim_to_outputs : public base_pass {
public:
    trim_to_outputs() : base_pass("trimmed") {}

private:
    void run(program& p) override;
};

class concat_input_order : public base_pass {
    // This optimization changes order of inputs for concatenation to provide
    // better alignment for execution and allow for optimizing out in some cases.
    // For example concatenation along features with inputs [13, 1024] in format fsv16
    // has only first input aligned to feature blocks, blocking performant implementation
    // for second one.
    // This can be fixed by chaning order to [1024, 13] and fusing reshuffling of those features
    // into following layers, such as convolution or fully connected, where it can be
    // implemented as compile-time weights shuffling.
    //
    // Requirements - may work incorrectly if not fullfiled:
    // - formats are selected
    // - implementations aren't selected
    //
    // Soft requirements - reduce applicability if not fullfiled:
    // - constant primitives are reduced to data nodes
    // - no fused primitives
public:
    concat_input_order() : base_pass("concat_input_order") {}
    void run(program& p) override;
};

// Decides, for one actual restriction insertion `x.add_memory_dependency(y)` done by an in-order oooq pass, whether the insertion is skipped
// (the interval pool of unified_pool judges the pair instead). Passes are constructed with nullptr outside unified_active programs.
struct inorder_leaf_filter {
    virtual ~inorder_leaf_filter() = default;
    virtual bool skip_insert(const program_node& x, const program_node& y) const = 0;
};

class memory_dependency_pass : public base_pass {
public:
    explicit memory_dependency_pass(const std::string& pass_name) : base_pass(pass_name) {}

    // Program node with can_be_optimized true could also allocate from memory pool during runtime, if it cannot be
    // optimized out (with inst_impl.can_be_optimized false).
    // If it is optimized out, alternatively, it could reuse the memory from its parent (e.g. reshape) or children (e.g. concat).
    // The memory dependency pass need consider both situations, by iteratively referencing to all nodes that can_be_optimized until
    // it meets the first node with can_be_optimize==false along the searching path.
    // For example, in such a subgraph like -
    // Node1 (can_be_optimized false) -> Node2 (can_be_optimized false) -> Reshape (skippable true) -> Permute (skippable true)
    // -> Node3 (can_be_optimized false).
    // Since Reshape MAY or MAY NOT be optimized out in runtime, Permute should be memory-dependent to all of its two predecessors. Otherwise
    // Permute may allocate from the same block of Node2 and override its input; Similarly, since Reshape and Permute MAY or MAY NOT be optimized
    // out in runtime, Node3 should be memory-dependent to all of its three predecessors, to avoid memory conflicting.
    // SYNC (S1'): the semantics of this recursion (expansion entries, truncation by has_memory_dependency / skipped edges, blocked and kappa tests,
    // the places that write a restriction) have a second implementation: oooq_fixpoint::solve (oooq_memory_dependencies.cpp,
    // fallback_boundary_memory_dependencies.cpp). Any change here (new expansion entry, new truncation, new write point, new blocked/kappa condition)
    // must be mirrored in the solver. Guards: the Debug equality assertion (verify_recorded) and the oooq_unified_fixpoint tests.
    void add_memory_dependency(program_node* node, program_node* dep) {
        ++m_add_calls;
        if (node->get_unique_id() == dep->get_unique_id()) {
            return;
        }

        // If this dependency is already there, exit early
        if (node->has_memory_dependency(static_cast<uint32_t>(dep->get_unique_id()))) {
            return;
        }
        // P2-a (C2): an insertion that the leaf filter skipped leaves no edge, so the early return above cannot protect against repeated recursion
        if (m_leaf_filter != nullptr && m_skipped_edges.count({node, dep}) != 0) {
            return;
        }

        // Concat can be optimized out by in-place concat, so in this case, the output buffer
        // of this concat node must not overlap with its dependencies' input buffers.
        const bool dep_is_direct_pred =
            std::any_of(node->get_dependencies().begin(), node->get_dependencies().end(), [&](const std::pair<program_node*, int32_t>& d) {
                return d.first == dep;
            });

        if (node->is_type<concatenation>() && node->can_be_optimized() && node->is_runtime_skippable() && dep_is_direct_pred) {
            for (const auto& subdep : dep->get_dependencies()) {
                add_memory_dependency(node, subdep.first);
                add_memory_dependency(subdep.first, node);
            }
        }

        // LoRA can reuse the memory of the previous node, but not be optimized
        // Therefore, the dependency of LoRA must also be the dependency of the current node
        if (dep->is_type<lora>()) {
            insert_edge(node, &dep->get_dependency(0));
            insert_edge(&dep->get_dependency(0), node);
        }

        // oneDNN in-place post-op (sum or binary_mul_inplace): dep's output aliases the buffer of its eltwise input
        if (auto idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*dep); idx != -1) {
            add_memory_dependency(node, &dep->get_dependency(idx));
            add_memory_dependency(&dep->get_dependency(idx), node);
        }

        // Condition may pass an input buffer through as its output at runtime (e.g. when the executed body is an identity)
        if (dep->is_type<condition>()) {
            for (auto* forwarded : dep->as<condition>().get_inputs_forwarded_to_outputs()) {
                add_memory_dependency(node, forwarded);
                add_memory_dependency(forwarded, node);
            }
        }

        if ((!dep->can_be_optimized() || !dep->is_runtime_skippable()) &&
            ((node->can_be_optimized() && !node->is_runtime_skippable()) || !dep->can_be_optimized())) {
            insert_edge(node, dep);
        } else {
            if (node->is_runtime_skippable() || dep->is_runtime_skippable() || dep->can_be_optimized()) {
                insert_edge(node, dep);
            }

            for (const auto& subdep : dep->get_dependencies()) {
                add_memory_dependency(node, subdep.first);
                add_memory_dependency(subdep.first, node);
            }
        }
    }

protected:
    // P2-a: only oooq_memory_dependencies sets it; basic / skipped_branch keep nullptr (then insert_edge is exactly node->add_memory_dependency).
    const inorder_leaf_filter* m_leaf_filter = nullptr;
    // number of add_memory_dependency invocations of this pass object (recursive calls included), reported in oooq_prune_stats::add_calls
    size_t m_add_calls = 0;
    // (node, dep) pairs whose actual insertion was skipped by the filter in this pass
    std::set<std::pair<const program_node*, const program_node*>> m_skipped_edges;

    // The four real insertion points of add_memory_dependency go through here (C2): lora x2 and the two of the final branch. Only the
    // insertion is replaced, the recursion around it is untouched.
    void insert_edge(program_node* node, program_node* dep) {
        if (m_leaf_filter != nullptr && m_leaf_filter->skip_insert(*node, *dep)) {
            m_skipped_edges.insert({node, dep});
            return;
        }
        node->add_memory_dependency(*dep);
    }
};

class basic_memory_dependencies : public memory_dependency_pass {
public:
    basic_memory_dependencies() : memory_dependency_pass("basic_memory_dependencies") {}
    void run(program& p) override;
};

class skipped_branch_memory_dependencies : public memory_dependency_pass {
public:
    skipped_branch_memory_dependencies() : memory_dependency_pass("skipped_branch_memory_dependencies") {}
    void run(program& p) override;
};

// dev3 (deviation 3): equivalence preserving pruning of the oooq pair enumeration under unified_pool (design 29). The oooq pass asks the pruner
// which (a, b) pairs of the PO-indexed node vector can still produce a restriction that survives the unified leaf filter; every other pair is not
// visited. Indices are positions in the non-data processing order, exactly the oooq user_map indices.
struct oooq_prune_stats {
    size_t nodes = 0;               // N: non-data nodes of the program
    size_t top_level_calls = 0;     // calls of add_memory_dependency issued by the oooq loop (both directions counted)
    size_t pairs_visited = 0;       // (a, b) pairs of the main loop that were processed
    size_t inelig = 0;              // |I|
    size_t tainted = 0;             // |T|
    size_t sum_m = 0;               // sum_K |M(K)|
    size_t sum_m2 = 0;              // sum_K |M(K)|^2
    bool pruned = false;            // the pruner took effect in this run
    std::string detail;             // census: type histograms of I and T (debug log only)
    std::string why_not;            // reason for the fallback to the full enumeration (empty when pruned or no pruner)
    // S1' (fixpoint solver)
    size_t add_calls = 0;           // add_memory_dependency invocations (0 when the solver took effect)
    size_t solver_applied = 0;      // expansions (x, y) executed by the fixpoint
    size_t solver_g_pairs = 0;      // unordered pairs of G after the fixpoint
    size_t solver_written = 0;      // restriction insertions issued by the extraction
    int64_t us_anc = 0, us_init = 0, us_prop = 0, us_extract = 0;  // solver segments, microseconds
};
// Stats of the last oooq_memory_dependencies::run on this thread (reset at the start of each run).
const oooq_prune_stats& last_oooq_prune_stats();

#ifndef NDEBUG
// Test hooks (Debug builds only), see oooq_unified_fixpoint_test.cpp.
// force_full_path: the oooq pass never uses the pair solver of unified_pool and runs the full enumeration (the baseline of the differential tests).
void set_oooq_force_full_path_for_test(bool force);
bool oooq_force_full_path_for_test();
// pre_pass_hook: called at the very beginning of every oooq_memory_dependencies::run (also of the recording trial run), e.g. to inject restrictions
// that exist before oooq (P0). The hook must be idempotent.
using oooq_pre_pass_hook = std::function<void(program&)>;
void set_oooq_pre_pass_hook_for_test(oooq_pre_pass_hook fn);
#endif

// S1' (design 30): the oooq closure as an exact least fixpoint over ordered pairs. The core works on plain arrays so that it can be tested against a
// literal transcription of the recursion of memory_dependency_pass::add_memory_dependency.
namespace oooq_fixpoint {
using blocked_fn = std::function<bool(unsigned, unsigned)>;

// Nodes are indexed by their position in the non-data processing order (the oooq user_map index). Data nodes are not part of the graph: a pair with a
// data node is never written (a data node cannot use the pool), so the children of an expansion that are data nodes are dropped.
struct graph {
    size_t n = 0;
    std::vector<uint8_t> cbo, rs, concat_cbo_rs, suspect;
    std::vector<int32_t> reused;                       // index of the oneDNN in-place eltwise dependency of y, -1 if none
    std::vector<std::vector<unsigned>> deps;           // non-data dependencies
    std::vector<std::vector<unsigned>> users;          // every user
    std::vector<std::vector<unsigned>> closure_users;  // users that are an edge of the user bitmap (no shape_of user)
    size_t words = 0;                                  // words per bitmap row: n / 64 + 1
    std::vector<const uint64_t*> desc;                 // desc[a] bit b: a reaches b (the user bitmap of the oooq pass)
};

struct solve_stats {
    size_t applied = 0;
    int64_t us_anc = 0, us_init = 0, us_prop = 0;
};

// G: unordered pairs {a, b} (lower triangle). (x, y) of V <=> {x, y} in G and not blocked(x, y).
struct solution {
    size_t n = 0;
    std::vector<size_t> off;
    std::vector<uint64_t> bits;
    const uint64_t* row(size_t m) const {
        return bits.data() + off[m];
    }
    static size_t row_words(size_t m) {
        return (m + 63) / 64;
    }
    bool has(unsigned a, unsigned b) const {
        if (a == b) {
            return false;
        }
        const unsigned hi = a > b ? a : b;
        const unsigned lo = a > b ? b : a;
        return ((bits[off[hi] + (lo >> 6)] >> (lo & 63U)) & 1ULL) != 0U;
    }
};

// Returns false (and sets `why`) when the dependencies or users are not in topological order: then the full enumeration has to run.
// `blocked(x, y)` is the state of the restrictions before the pass (P0): it must not change while solve() runs.
bool solve(const graph& g, const blocked_fn& blocked, solution& sol, solve_stats& st, std::string& why);

// Memory the solver allocates beyond the oooq user bitmap for n nodes: the ancestor bitmap (n x (n / 64 + 1) words) and the lower triangle G.
size_t solver_matrix_bytes(size_t n);
// true iff solver_matrix_bytes(n) is above `budget_bytes`: the oooq pass then keeps the full enumeration (S1' review I-3).
bool solver_exceeds_budget(size_t n, size_t budget_bytes);
// Budget used by the pruner: a file-local constant (256 MiB); Debug builds can lower it through the test hook below (0 restores the default).
size_t solver_budget_bytes();
#ifndef NDEBUG
void set_solver_budget_for_test(size_t budget_bytes);
#endif
}  // namespace oooq_fixpoint

class oooq_pair_pruner {
public:
    virtual ~oooq_pair_pruner() = default;
    // S1': computes the oooq restrictions with the fixpoint and writes them. Returns false (nothing written, `why` set) when the full enumeration has to
    // run. `desc` are the rows of the user bitmap (closure), `suspect` flags the nodes with several non-constant dependencies.
    virtual bool solve(program& p,
                       const std::vector<program_node*>& order,
                       const std::vector<const uint64_t*>& desc,
                       size_t words,
                       const std::vector<uint8_t>& suspect,
                       oooq_prune_stats& st,
                       std::string& why) = 0;
#ifndef NDEBUG
    // Debug: dedup(recorded calls of the full enumeration that touch two pool users) must equal the pairs of the last solve(); throws otherwise. No-op
    // when the last solve() did not take effect.
    virtual void verify_recorded(const std::vector<std::pair<const program_node*, const program_node*>>& recorded) const = 0;
#endif
    // Builds the tables for the program. `order` = the non-data processing order. Returns false (and sets `why`) when the full enumeration must run.
    virtual bool prepare(const program& p, const std::vector<program_node*>& order, std::string& why) = 0;
    // a is in T: every partner b > a has to be visited
    virtual bool tainted(unsigned a) const = 0;
    // The pair (x, y) of the suspect loop may produce a surviving restriction
    virtual bool keep(unsigned x, unsigned y) const = 0;
    // Ascending, unique partners b > a of a (a is not tainted)
    virtual void partners_after(unsigned a, std::vector<unsigned>& out) const = 0;
    // Number of pairs of the main loop that partners_after / tainted would visit (census; O(visited))
    virtual size_t count_kept_pairs() const = 0;
    virtual void fill_census(oooq_prune_stats& st) const = 0;
};

class oooq_memory_dependencies : public memory_dependency_pass {
public:
    explicit oooq_memory_dependencies(const inorder_leaf_filter* leaf_filter = nullptr, oooq_pair_pruner* pruner = nullptr)
        : memory_dependency_pass("oooq_memory_dependencies"),
          m_pruner(pruner) {
        m_leaf_filter = leaf_filter;
    }
    void run(program& p) override;

private:
    oooq_pair_pruner* m_pruner = nullptr;
};

class storage_graph;
// UIA-4: the leaf filter of the interval pool (unified_active(p)): same skip rule as above, with eligibility and classes taken from the
// storage_graph. See fallback_boundary_memory_dependencies.cpp. Lifetime of the returned object: until the oooq pass has run.
std::unique_ptr<inorder_leaf_filter> make_unified_leaf_filter(const program& p, const storage_graph& sg);
// dev3: the pair pruner matching make_unified_leaf_filter (same eligibility and classes). Lifetime: until the oooq pass has run.
std::unique_ptr<oooq_pair_pruner> make_unified_oooq_pair_pruner(const storage_graph& sg);

// UIA-4 (S-A3b, A2): a filter that skips EVERY insertion and records the skipped pairs. Running oooq_memory_dependencies with it leaves the restrictions
// untouched (insert_edge is the only writer, see add_memory_dependency) and yields the set S of entries an unfiltered oooq pass would insert.
class recording_leaf_filter final : public inorder_leaf_filter {
public:
    bool skip_insert(const program_node& x, const program_node& y) const override {
        m_pairs.emplace_back(&x, &y);
        return true;
    }
    const std::vector<std::pair<const program_node*, const program_node*>>& pairs() const {
        return m_pairs;
    }

private:
    mutable std::vector<std::pair<const program_node*, const program_node*>> m_pairs;
};

// A2 check (Debug only, throws): every (x, y) of `recorded` is either a restriction of the finished (filtered) oooq pass or a pair of eligible nodes
// without a common output class (the only pairs the unified filter may drop). Call after the filtered oooq pass.
void verify_fallback_boundary_superset(const storage_graph& sg, const recording_leaf_filter& recorded);

// Test hook (Debug builds only): replaces the skip decision of the unified leaf filter (nullptr restores it). Used to prove that A2 detects a wrong filter.
#ifndef NDEBUG
using unified_leaf_filter_override = bool (*)(const program_node&, const program_node&);
void set_unified_leaf_filter_override_for_test(unified_leaf_filter_override fn);
#endif

class update_inner_program_io_map : public base_pass {
public:
    update_inner_program_io_map() : base_pass("update_inner_program_io_map") {}

private:
    void run(program& p) override;
};

class add_onednn_optimization_attributes : public base_pass {
public:
    add_onednn_optimization_attributes() : base_pass("add_onednn_optimization_attributes") {}
    void run(program& p) override;
};

// F5: the single point after which the oneDNN in-place post-ops of a static node are final. Every frozen in-place sum that the live graph
// no longer supports (or whose impl cannot honour it) is downgraded in place to a binary_add and the oneDNN impl is rebuilt; it never
// upgrades. Runs at the very end of post_optimize_graph, outside the dry_run gate, for every program (internal and body included).
//
// Phase 1a (resolve_inplace_conflicts, design 17): after the F5 structural downgrade the same pass plans (alias_validation.h, pure over
// war_safe + exec_axis) and applies the WAR downgrade of the surviving oneDNN sum writers.
struct inplace_conflict_plan;
struct inplace_conflict_report;
class refreeze_onednn_inplace_post_ops : public base_pass {
public:
    refreeze_onednn_inplace_post_ops() : base_pass("refreeze_onednn_inplace_post_ops") {}
    void run(program& p) override;
    // Executor: applies the downgrade actions of `plan` (each downgraded oneDNN node gets its impl rebuilt once) and fills `rep`. Public so
    // that tests can feed a hand-written plan.
    static void apply_inplace_conflict_plan(program& p, const inplace_conflict_plan& plan, inplace_conflict_report& rep);
};

class build_implementations : public base_pass {
public:
    build_implementations() : base_pass("build_implementations") {}
    void run(program& p) override;
};

class reorder_transfer : public base_pass {
public:
    reorder_transfer() : base_pass("reorder_transfer") {}

private:
    void run(program& p) override;
};

class mark_runtime_skippable_nodes : public base_pass {
public:
    mark_runtime_skippable_nodes() : base_pass("mark_runtime_skippable_nodes") {}

private:
    void run(program& p) override;
};

class fuse_primitives_with_layout : public base_pass {
public:
    explicit fuse_primitives_with_layout() : base_pass("fuse_primitives_with_layout") {}

private:
    void run(program& p) override;
};

}  // namespace cldnn
