// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/threading/istreams_executor.hpp"

#include "intel_gpu/graph/topology.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/graph/record_replay_session.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "intel_gpu/runtime/shape_predictor.hpp"
#include "intel_gpu/plugin/variable_state.hpp"

#include <map>
#include <vector>
#include <unordered_map>
#include <string>
#include <memory>
#include <list>
#include <set>

namespace ov::intel_gpu {
class OutputMemoryBlock;
namespace mlir {
struct MLIRGpuRuntime;
}  // namespace mlir
}  // namespace ov::intel_gpu

namespace cldnn {

/// @brief Represents network output returned by @ref network::get_output().
struct network_output {
    /// @brief Returns @ref event associated with the output.
    event::ptr get_event() const { return _event; }

    /// @brief Returns @ref memory object of the output. Blocked until associated @ref event is not complete.
    memory::ptr get_memory(bool do_sync = true) const {
        // TODO: in_order queue doesn't create proper output event in some cases which leads to syncronization issues with user app
        // So call finish for associated stream to enusre that the output data is ready.
        if (do_sync) {
            if (_stream->get_queue_type() == QueueTypes::in_order || !_event) {
                _stream->finish();
            } else {
                _event->wait();
            }
        }
        return _result;
    }

    layout get_layout() const { // Last tensor memory might be null (e.g., {N, 0} shape) but we should be able to get the layout
        return _layout;
    }

private:
    event::ptr _event;
    memory::ptr _result;
    stream::ptr _stream;
    layout _layout;
    network_output(event::ptr evt, memory::ptr mem, stream::ptr stream, const layout& layout) : _event(evt), _result(mem), _stream(stream), _layout(layout) {}
    friend struct network;
};

class primitive_inst;
class ICompilationContext;
#ifdef GPU_DEBUG_CONFIG
class buffer_inspect_gpu_context;
#endif

struct network {
public:
    using ptr = std::shared_ptr<network>;

    network(program::ptr program, stream::ptr stream, bool is_internal, bool is_primary_stream);
    network(program::ptr program, bool is_internal, bool is_primary_stream);
    network(engine& engine,
            const topology& topo,
            const ExecutionConfig& config = {},
            bool is_internal = false,
            std::shared_ptr<ov::threading::IStreamsExecutor> task_executor = nullptr);

    network(program::ptr program, uint16_t stream_id = 0);

    network(program::ptr program, stream::ptr stream, uint16_t stream_id);

    ~network();

    static ptr build_network(engine& engine,
                             const topology& topology,
                             const ExecutionConfig& config = {},
                             std::shared_ptr<ov::threading::IStreamsExecutor> task_executor = nullptr,
                             bool is_internal = false);

    static ptr allocate_network(stream::ptr stream,
                                program::ptr program,
                                bool is_internal = false,
                                bool is_primary_stream = false);

    static ptr allocate_network(engine& engine,
                                program::ptr program,
                                bool is_internal = false,
                                bool is_primary_stream = false);
    program::cptr get_program() const { return _program; }
    program::ptr get_program() { return _program; }
    engine& get_engine() const { return _engine; }

    /// @brief Called when @p trigger has to create its static impl synchronously. Predicts the layouts of the following nodes from
    /// the current ones the way update_shape() computes them and, if at least two of those that
    /// primitive_inst::can_create_static_impl_ahead() need a new static impl, creates them on a few threads and waits for them.
    /// The impls are kept for take_static_impl_created_ahead() until the next execution starts.
    void create_static_impls_ahead(const primitive_inst& trigger);
    /// @brief Returns the impl that create_static_impls_ahead() created in the current execution for @p params, or nullptr
    std::unique_ptr<primitive_impl> take_static_impl_created_ahead(const kernel_impl_params& params);
    /// @brief Number of impls that create_static_impls_ahead() has created so far
    size_t get_static_impls_created_ahead() const {
        return _static_impls_created_ahead;
    }
    /// @brief Number of impls created ahead that execution has taken so far
    size_t get_static_impls_used_ahead() const {
        return _static_impls_used_ahead;
    }

    void reset_execution(bool wait = true) const;
    event::ptr set_input_data(const primitive_id& id, memory::ptr data, bool need_to_check_memory_to_set = true);
    std::vector<event::ptr> set_output_memory(const primitive_id& id, memory::ptr mem, bool is_remote = false);

    std::vector<std::shared_ptr<primitive_inst>> const& get_outputs() { return _outputs; }

    memory::ptr get_output_memory(const primitive_id& output_id);
    layout get_output_layout(const primitive_id& output_id) const;
    std::vector<layout> get_input_layouts() const;

    /// @brief Returns the list of @ref event for the primitives that were executed in network.
    std::map<primitive_id, event::ptr> get_executed_primitives() const {
        auto primitive_ids = get_executed_primitive_ids();
        auto all_primitive_ids = get_all_primitive_ids();
        auto all_primitive_org_ids = get_all_primitive_org_ids();
        // Get list of optimized prmitives
        std::vector<primitive_id> optimized_primitives;
        for (decltype(all_primitive_org_ids.size()) i = 0; i < all_primitive_org_ids.size(); i++) {
            if (all_primitive_ids[i] == "_optimized_") {
                optimized_primitives.push_back(all_primitive_org_ids[i]);
            }
        }
        std::map<primitive_id, event::ptr> result;
        for (auto& id : primitive_ids) {
            if (std::find(optimized_primitives.begin(), optimized_primitives.end(), id) == optimized_primitives.end()) {
                if (has_event(id)) {
                    result.emplace(id, get_primitive_event(id));
                } else {
                    result.emplace(id, nullptr);
                }
            }
        }
        return result;
    }

    std::vector<primitive_id> get_output_ids() const;
    std::vector<primitive_id> get_input_ids() const;
    std::vector<primitive_id> get_executed_primitive_ids() const;
    std::vector<primitive_id> get_all_primitive_ids() const;
    std::vector<primitive_id> get_all_primitive_org_ids() const;
    const program::primitives_info& get_primitives_info() const;
    const program::graph_optimizer_info& get_optimizer_passes_info() const;
    std::map<primitive_id, primitive_id> get_ext_id_mapping() const;
    void execute_impl(const std::vector<event::ptr>& events);

    /// @brief Executes network and returns the list of @ref network_output.
    /// @param dependencies List of @ref event objects to be waited before network execution.
    /// @note User should call set_input_data() for every @ref input_layout defined in source @ref topology
    /// before network execution.
    std::map<primitive_id, network_output> execute(const std::vector<event::ptr>& dependencies = {});

    void validate_primitives();
    void preallocate_shape_info_buffers();
    void set_arguments();
    /// @brief Number of primitives that skipped prepare_primitive() via the Frozen fast path in the last execute_impl() call.
    size_t get_last_frozen_prepare_skips() const {
        return _last_frozen_prepare_skips;
    }
    /// @brief Whether the Frozen prepare-skip is active in this network, i.e. OV_GPU_DISABLE_FROZEN_PREPARE is off and the previous
    /// execution did not fail. A pending full-prepare request is deliberately not consumed here.
    bool is_frozen_prepare_enabled() const {
        return is_frozen_prepare_supported() && get_stream().get_queue_type() == QueueTypes::in_order && !_enable_profiling && !is_debug_dump_enabled() &&
               !_force_full_prepare;
    }
    // Implementation specific calls
    bool does_node_need_lockable_output(const primitive_id& id) const;
    // Returns whether the buffer of network output `output_id` may be the buffer of network input `input_id`.
    bool may_alias(const primitive_id& output_id, const primitive_id& input_id) const;
    std::shared_ptr<primitive_inst> get_primitive(const primitive_id& id);
    std::shared_ptr<const primitive_inst> get_primitive(const primitive_id& id) const;
    std::string get_primitive_info(const primitive_id& id) const;
    std::string get_implementation_info(const primitive_id& id) const;
    const event::ptr& get_primitive_event(const primitive_id& id) const;
    bool has_event(const primitive_id& id) const;
    std::vector<primitive_inst*> get_primitives(const std::vector<primitive_id>& ids);
    std::vector<std::pair<primitive_inst*, int>> get_primitives(const std::vector<std::pair<program_node*, int>>& nodes);
    void allocate_primitives();
    void configure_primitives_second_output();
    void build_insts_deps();
    uint32_t get_id() const { return net_id; }
    stream& get_stream() const { return *_stream; }
    stream::ptr get_stream_ptr() const { return _stream; }
#ifdef ENABLE_MLIR_FOR_GPU
    ov::intel_gpu::mlir::MLIRGpuRuntime* gc_runtime() const {
        return _gc_runtime.get();
    }
#endif
    bool is_internal() const { return _internal; }
    bool is_primary_stream() const { return _is_primary_stream; }
    bool is_dynamic() const { return _is_dynamic; }
    size_t get_weights_cache_capacity() const { return _weights_cache_capacity; }
    bool contains_state(const std::string& variable_id);
    memory& get_output_remote_memory(const primitive_id& id) const;
    bool has_output_remote_memory_ptr(const primitive_id& id) const;
    bool is_output_remote_memory(const memory& mem) const;
    void reset_output_remote_memory_ptrs();

    /// @brief Register an externally-owned output memory block for a network output primitive.
    /// The block is owned by the infer request; the network holds a non-owning pointer.
    void register_output_memory_block(const primitive_id& id, ov::intel_gpu::OutputMemoryBlock* block);

    /// @brief Unregister a previously registered output memory block for a primitive.
    /// Invalidates cached output memory so the graph falls back to its normal memory pool.
    void unregister_output_memory_block(const primitive_id& id);

    /// @brief Detach output `id` from memory bound by an earlier set_output_memory(..., is_remote=true),
    /// e.g. by another infer request sharing this network, so its writers re-acquire their memory.
    void release_user_output_memory(const primitive_id& id);

    /// @brief Get the registered output memory block for a primitive, or nullptr if none.
    ov::intel_gpu::OutputMemoryBlock* get_output_memory_block(const primitive_id& id) const;

    /// @brief Clear all registered output memory blocks (called on infer request destruction
    /// or when switching to a different graph).
    void clear_output_memory_blocks();

    /// @brief Walk backward from an output node through optimized predecessors
    /// to find the compute node(s) whose output memory aliases the ext_block,
    /// and clear their _outputs[0].
    void invalidate_ext_block_compute_nodes(const primitive_id& output_id);

    memory_pool& get_memory_pool() const {
        return *_memory_pool;
    }

    void set_variable(const std::string& name, const std::shared_ptr<ov::intel_gpu::VariableStateBase>& variable);
    bool has_variable(const std::string &variable_id) const;
    ov::intel_gpu::VariableStateBase& get_variable(const std::string &variable_id) const;
    const ov::intel_gpu::VariableStateInfo& get_variable_info(const std::string &variable_id) const;
    const ov::intel_gpu::VariablesMap& get_variables() const;
    const ov::intel_gpu::VariablesInfoMap& get_variables_info() const;
    void set_reuse_variable_mem(bool reuse = false);
    bool is_reuse_variable_mem() const {
        return _reuse_variable_mem;
    }

    const ExecutionConfig& get_config() const { return _program->get_config(); }

    std::shared_ptr<ShapePredictor> get_shape_predictor() { return _shape_predictor; }
    void set_shape_predictor(std::shared_ptr<ShapePredictor> shape_predictor) { _shape_predictor = shape_predictor; }

#ifdef GPU_DEBUG_CONFIG
    int64_t get_current_iteration_num() const { return iteration; }
#else
    int64_t get_current_iteration_num() const { const int64_t NOT_AVAILABLE=-112233; return NOT_AVAILABLE; }
#endif

private:
    using output_chains_map = std::map<primitive_id, std::vector<primitive_inst*>>;
    uint32_t net_id = 0;
    program::ptr _program;
    engine& _engine;
    stream::ptr _stream;
    record_replay_session::ptr _record_replay_session = nullptr;
    std::unique_ptr<memory_pool> _memory_pool;
    bool _internal;
    bool _is_primary_stream;
    bool _is_dynamic = false;
    bool _enable_profiling = false;
    bool _reset_arguments;
    bool _reuse_variable_mem = false;
    // The prepare-skip is enabled only from the second execution of the same graph state, see execute_impl(). invalidate_recording() requests
    // a full prepare by setting it (thus breaking the record & replay too); consume_full_prepare_request() clears it again.
    mutable bool _force_full_prepare = true;
    bool _frozen_verify = false;
    bool _disable_frozen_prepare = false;
    size_t _last_frozen_prepare_skips = 0;

    /* Common memory pointer for shape_info */
    memory::ptr _shape_info_ptr;

    std::unordered_map<primitive_id, memory::ptr> _output_remote_mem_ptrs;
    // Unlike _output_remote_mem_ptrs, kept after wait(): primitives still hold this memory until released.
    std::unordered_map<primitive_id, memory::ptr> _bound_user_output_memory;
    // Non-owning pointers to OutputMemoryBlocks, keyed by Result node's primitive_id.
    // Owned by SyncInferRequest::m_output_memory_blocks. One entry per OV model output.
    std::unordered_map<primitive_id, ov::intel_gpu::OutputMemoryBlock*> _output_memory_blocks;

    std::unordered_map<primitive_id, std::shared_ptr<primitive_inst>> _primitives;
    std::vector<shared_mem_type> _in_out_shared_mem_types;
    std::vector<std::shared_ptr<primitive_inst>> _inputs;
    std::vector<std::shared_ptr<primitive_inst>> _outputs;
    std::list<std::shared_ptr<primitive_inst>> _exec_order;
    // First position of each primitive in _exec_order.
    std::unordered_map<const primitive_inst*, size_t> _exec_positions;
    // Set when create_static_impls_ahead() is enabled and some primitive can_create_static_impl_ahead()
    bool _create_static_impls_ahead = false;
    // Primitives whose layouts create_static_impls_ahead() predicted in the current execution: a cache miss among them does
    // not predict again
    std::set<const primitive_inst*> _static_impls_ahead_predicted;
    // Impls created ahead in the current execution and not taken yet. They are kept out of the implementations cache, so it
    // can neither evict them before use nor keep the ones of wrongly predicted params.
    std::unordered_map<kernel_impl_params, std::unique_ptr<primitive_impl>, kernel_impl_params::Hasher> _static_impls_ahead;
    size_t _static_impls_created_ahead = 0;
    size_t _static_impls_used_ahead = 0;
    std::list<std::shared_ptr<primitive_inst>> _data_outputs;

    ov::intel_gpu::VariablesMap _variables_states;
    ov::intel_gpu::VariablesInfoMap _variables_state_info;
    std::vector<std::shared_ptr<primitive_inst>> _read_values;
    std::unordered_map<primitive_id, std::vector<std::shared_ptr<primitive_inst>>> _state_initializers;

    program::primitives_info _prims_info;
    size_t _weights_cache_capacity = 1;

    output_chains_map _output_chains;
    output_chains_map _remote_output_chains;

    std::shared_ptr<ShapePredictor> _shape_predictor;

    /// @brief Invalidate the recording of the previous iteration
    void invalidate_recording();
    /// @brief True when the debug caps which inspect primitives' state need the full prepare on each iteration
    bool is_debug_dump_enabled() const;
    // OV_GPU_DISABLE_FROZEN_PREPARE is gated here, not only in is_frozen_prepare_enabled(): execute_impl() must not reach the gate
    // below either, or the environment switch would only silence the accessor while the fast path keeps running.
    bool is_frozen_prepare_supported() const {
        return !_disable_frozen_prepare;
    }
    // The per-execution part of the Frozen prepare-skip gate: unchanged by OV_GPU_DISABLE_FROZEN_PREPARE and it consumes a pending
    // full-prepare request, so it may be called only by the execution that is about to run.
    bool is_frozen_prepare_allowed() const;
    // Returns and clears the pending full-prepare request, so it forces exactly the next execution to be a full prepare.
    bool consume_full_prepare_request() const;
    /// @brief Prepares record and replay session
    /// @note expects that exec_order is constructed
    void prepare_record_replay();
    void build_exec_order();
    void allocate_primitive_instance(program_node const& node);
    // A temporary instance of a node that may belong to another program, outside the execution order, and its removal.
    // Only propagate_constants runs such instances.
    std::shared_ptr<primitive_inst> add_detached_instance(const program_node& node);
    void remove_detached_instance(const primitive_id& id);
    friend class propagate_constants;
    void transfer_memory_to_device(std::shared_ptr<primitive_inst> instance, program_node const& node);
    void add_to_exec_order(const primitive_id& id);
    std::shared_ptr<primitive_inst> find_primitive(const primitive_id& id) const;
    void add_default_output_chains();
    void calculate_weights_cache_capacity();
    std::vector<primitive_inst*> build_output_chain(std::shared_ptr<primitive_inst>& p_inst, bool is_remote);
    void set_variables_state_info(const std::string& variable_id,
                                  const layout& variable_layout,
                                  ov::element::Type user_specified_type,
                                  const primitive* p,
                                  const std::shared_ptr<memory_state::releasable_variable>& releasable_var,
                                  bool transpose_required);
    void dump_memory_pool(std::string dump_path, int64_t curr_iter);

#ifdef GPU_DEBUG_CONFIG
    mutable int64_t iteration = 0;
    // State of the GPU statistics kernel of OV_GPU_VALIDATE_OUTPUT_BUFFER (kernel objects and params / partials buffers of this network)
    mutable std::shared_ptr<buffer_inspect_gpu_context> _buffer_inspect_gpu_ctx;
    friend class NetworkDebugHelper;
    friend class NodeDebugHelper;
#endif

#ifdef ENABLE_MLIR_FOR_GPU
    std::unique_ptr<ov::intel_gpu::mlir::MLIRGpuRuntime> _gc_runtime;
#endif
};
}  // namespace cldnn
