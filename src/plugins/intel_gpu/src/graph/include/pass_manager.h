// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <fstream>
#include <list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>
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
    friend class PropagateConstantsTestHelper;
    using cache_tuple = std::tuple<std::shared_ptr<weightless_cache_manager>, std::shared_ptr<layout>, std::shared_ptr<reorder>>;

    void run(program& p) override;
    static bool has_non_const_user(program_node& node);
    static bool is_read_at_inference(program_node& node);
    static std::vector<std::vector<program_node*>> find_constant_subgraphs(program& p);
    static void add_weights_rotation(program& p, program_node& node);
    static void build_kernels(const std::vector<std::vector<program_node*>>& subgraphs, kernels_cache& cache);
    static std::optional<size_t> allocation_size(const std::vector<program_node*>& subgraph);
    static std::vector<std::pair<size_t, size_t>> make_batches(const std::vector<std::vector<program_node*>>& subgraphs);
    static std::vector<std::pair<program_node*, memory::ptr>> execute_subgraphs(network& net,
                                                                                const std::vector<program_node*>& inputs,
                                                                                const std::vector<std::vector<program_node*>>& subgraphs,
                                                                                size_t begin,
                                                                                size_t end);
    static cache_tuple get_weightless_cache_info(program_node& node);
    static void replace_with_data(program& p,
                                  program_node& node,
                                  memory::ptr mem,
                                  const cache_tuple& cache_info,
                                  bool was_dynamic,
                                  std::unordered_set<program_node*>& reselection_targets);
    static void remove_node(program& p, program_node& node);
    static void remove_unused_constants(program& p);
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
    void add_memory_dependency(program_node* node, program_node* dep) {
        if (node->get_unique_id() == dep->get_unique_id()) {
            return;
        }

        // If this dependency is already there, exit early
        if (node->has_memory_dependency(static_cast<uint32_t>(dep->get_unique_id()))) {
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
            node->add_memory_dependency(dep->get_dependency(0));
            dep->get_dependency(0).add_memory_dependency(*node);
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
            node->add_memory_dependency(*dep);
        } else {
            if (node->is_runtime_skippable() || dep->is_runtime_skippable() || dep->can_be_optimized()) {
                node->add_memory_dependency(*dep);
            }

            for (const auto& subdep : dep->get_dependencies()) {
                add_memory_dependency(node, subdep.first);
                add_memory_dependency(subdep.first, node);
            }
        }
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

class oooq_memory_dependencies : public memory_dependency_pass {
public:
    oooq_memory_dependencies() : memory_dependency_pass("oooq_memory_dependencies") {}
    void run(program& p) override;
};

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
// war_safe + exec_axis) and applies the WAR downgrade of the surviving oneDNN sum writers. Runs only for memory_optimization_mode=unified_pool.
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
