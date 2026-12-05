// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>

#include "impls/ocl/kernels_cache.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/cl_kernel_data_serializer.hpp"
#include "intel_gpu/graph/serialization/helpers.hpp"
#include "intel_gpu/graph/serialization/layout_serializer.hpp"
#include "intel_gpu/graph/serialization/polymorphic_serializer.hpp"
#include "intel_gpu/graph/serialization/string_serializer.hpp"
#include "intel_gpu/graph/serialization/vector_serializer.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/primitive.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/lru_cache.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/tensor_accessor.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "inplace_contract.h"
#include "kernel_dump_info.hpp"
#include "openvino/core/partial_shape.hpp"
#include "primitive_type.h"
#include "program_node.h"

// TODO: add generic interface for weights_reorder_params and get rid of this dependency
#include "impls/ocl/kernel_selector_helper.h"

#include <memory>
#include <optional>
#include <initializer_list>
#include <vector>
#include <string>

namespace cldnn {

// checks if any user in a list is a cpu primitive
bool is_any_user_cpu(const std::list<const program_node*>& users);

class primitive_inst;

template <class PType>
class typed_primitive_inst;

class PrimitiveInstTestHelper;
struct ImplementationManager;

// UIA-1b: per output port memory state (spec 3.6.1). The state is bookkeeping next to the legacy _mem_allocated flag in this slice; the
// only writers are bind_output_tensor() / detach_output_tensor() / adopt_allocated_output() and the few sites that assign _outputs directly
// and then call note_output_state().
enum class port_mem_state : uint8_t {
    unbound = 0,           // _outputs[port] == nullptr
    pool_owned = 1,        // obtained from memory_pool by this port
    direct_owned = 2,      // private engine allocation
    aliased_borrowed = 3,  // borrowed from a provider (input/holder/variable/ext block), never returned to the pool
    external_locked = 4    // set by the host API (network::set_output_memory) only
};

// Where an aliased_borrowed port got its buffer: used to detect that the provider swapped its block since binding.
struct port_provider_ref {
    const class primitive_inst* provider = nullptr;
    uint16_t provider_port = 0;
    const MemoryTracker* bound_tracker = nullptr;
    size_t bound_offset = 0;
};

struct BufferDescriptor {
    explicit BufferDescriptor(const layout& l, bool lockable = false, bool shareable = true)
        : m_lockable(lockable), m_shareable(shareable), m_layout(l) {}
    BufferDescriptor(const ov::PartialShape& shape, ov::element::Type type, bool lockable = false, bool shareable = true)
        : BufferDescriptor(layout(shape, type, format::bfyx), lockable, shareable) {}
    BufferDescriptor(size_t elements_count, ov::element::Type type, bool lockable = false, bool shareable = true)
        : BufferDescriptor(layout({static_cast<int64_t>(elements_count)}, type, format::bfyx), lockable, shareable) {}
    bool m_lockable = false;
    bool m_shareable = true;  // Whether this buffer can be shared via memory pool across primitives
    layout m_layout;
};

// F17: structural kind of one compiled oneDNN post-op slot, derived from the node-side fused_desc_onednn list so that an impl
// can verify its compiled attrs really correspond to that list before trusting an index into it.
enum class post_op_kind : uint8_t { eltwise, binary, prelu, sum, unsupported };

#ifdef ENABLE_ONEDNN_FOR_GPU
// F5: the node-side description of the compiled oneDNN post-op chain. `kinds` has one entry per compiled slot of `list` (entries of type
// `optimized` occupy no slot; a type without a compiled kind maps to post_op_kind::unsupported). `slot` is the compiled slot of the entry
// whose mem_dep is `mem_dep` and whose type is one of `wanted` (empty if there is none). Shared by the F17 mul guard, the F5 sum guard
// and the cache-import check, so that all of them index the compiled chain identically.
struct compiled_post_op_slots {
    std::vector<post_op_kind> kinds;
    std::optional<size_t> slot;
};
compiled_post_op_slots get_compiled_post_op_slots(const std::vector<fused_primitive_desc_onednn>& list,
                                                  size_t mem_dep,
                                                  std::initializer_list<onednn_post_op_type> wanted);
#endif  // ENABLE_ONEDNN_FOR_GPU

/*
    Base class for all implementations.
*/
struct primitive_impl {
    primitive_impl() = default;
    explicit primitive_impl(const std::shared_ptr<WeightsReorderParams>& params, std::string kernel_name = "", bool is_dynamic = false)
        : _weights_reorder_params(params), _kernel_name(kernel_name), _is_dynamic(is_dynamic) {
    }
    explicit primitive_impl(std::string kernel_name, bool is_dynamic = false) :
        primitive_impl(nullptr, std::move(kernel_name), is_dynamic) {}
    virtual ~primitive_impl() = default;

    virtual std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& impl_params) const = 0;
    virtual void set_node_params(const program_node& /*unused*/) {}
    virtual const std::string& get_type_info() const = 0;
    virtual void set_arguments(primitive_inst& instance) = 0;
    virtual void set_arguments(primitive_inst& instance, kernel_arguments_data& args) = 0;
    virtual event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) = 0;
    const std::string& get_kernel_name() const { return _kernel_name; }

    // class typed_primitive_gpu_impl override this with return false;
    virtual bool is_cpu() const { return true; }
    virtual bool is_onednn() const { return false; }
    // F17: true only if this impl was compiled with a binary_mul_inplace post-op at oneDNN post-op slot `onednn_idx`, and the compiled
    // post-op chain has exactly the structure `expected` (one entry per compiled slot). Fail-safe: any mismatch or out-of-range index
    // answers false. Non-oneDNN impls never alias dst onto a post-op source.
    virtual bool is_binary_mul_inplace_post_op(const std::vector<post_op_kind>& expected, size_t onednn_idx) const {
        (void)expected;
        (void)onednn_idx;
        return false;
    }
    // F5: true only if the compiled post-op chain has exactly the structure `expected` (one entry per compiled slot, every kind known).
    // Meaningful for oneDNN impls only; other impls have no compiled chain and answer true.
    virtual bool post_op_structure_matches(const std::vector<post_op_kind>& expected) const {
        (void)expected;
        return true;
    }
    // F5: true only if the compiled chain has the structure `expected` and slot `onednn_idx` is an in-place sum (dst already holds the
    // addend). Fail-safe like is_binary_mul_inplace_post_op; non-oneDNN impls answer false.
    virtual bool is_sum_post_op(const std::vector<post_op_kind>& expected, size_t onednn_idx) const {
        (void)expected;
        (void)onednn_idx;
        return false;
    }

    // Recording captures GPU API calls made during execute()
    // Implementation supports replay only when captured calls remain valid and host side logic can be skipped.
    // This function should return false when:
    //  * Kernel dispatch logic depends on the tensor data instead of tensor shape
    //  * Results are calculated on the CPU
    // By default non-cpu implementations are considered to support replay.
    virtual bool supports_replay() const { return !is_cpu(); }

    // Whether this impl needs its inputs to be in host-accessible (lockable) memory.
    // Defaults to is_cpu(), because CPU impls typically read/write tensor data from the host.
    // Impls whose execute path only performs GPU-side USM operations (e.g. an enqueue_memcpy
    // between USM buffers) or that never touch tensor data (e.g. shape_of) should override
    // this to return false so their input producers are not forced to allocate lockable memory.
    virtual bool requires_lockable_input() const { return is_cpu(); }
    virtual void init_kernels(const kernels_cache& kernels_cache, const kernel_impl_params& params) = 0;
    virtual void init_by_cached_kernels(const kernels_cache& /*unused*/, std::vector<std::string>& cached_kernel_ids) {}
    virtual std::vector<std::string> get_cached_kernel_ids(const kernels_cache& /*unused*/) {
        return {};
    }
    virtual std::unique_ptr<primitive_impl> clone() const = 0;
    virtual std::vector<std::shared_ptr<cldnn::kernel_string>> get_kernels_source() { return {}; }
    virtual void reset_kernels_source() {}
    virtual std::vector<kernel::ptr> get_kernels() const { return {}; }
    virtual void save(cldnn::BinaryOutputBuffer& ob) const {
        ob << can_reuse_memory;
        ob << _kernel_name;
        ob << _is_dynamic;
        if (_weights_reorder_params == nullptr) {
            ob << false;
            ob << false;
        } else {
            ob << true;
#ifdef ENABLE_ONEDNN_FOR_GPU
            if (std::dynamic_pointer_cast<onednn::WeightsReorderParamsOneDNN>(_weights_reorder_params)) {
                ob << true;
            } else
#endif
            {
                ob << false;
            }
            _weights_reorder_params->save(ob);
        }
    }
    virtual void load(cldnn::BinaryInputBuffer& ib) {
        ib >> can_reuse_memory;
        ib >> _kernel_name;
        ib >> _is_dynamic;
        bool has_weights_reorder_params;
        ib >> has_weights_reorder_params;
        if (has_weights_reorder_params) {
            bool has_onednn_weights_reorder = false;
            ib >> has_onednn_weights_reorder;
            if (has_onednn_weights_reorder) {
#ifdef ENABLE_ONEDNN_FOR_GPU
                _weights_reorder_params = std::make_shared<onednn::WeightsReorderParamsOneDNN>();
#endif
            } else {
                _weights_reorder_params = std::make_shared<WeightsReorderParams>();
            }
            _weights_reorder_params->load(ib);
        } else {
            bool dummy;
            ib >> dummy;
        }
    }
    // Returns a KernelDumpInfo object that contains a batch program hash and a kernel entry of each ocl impl. Returns empty object for other impl types.
    // If static impl_params is provided, then only actually executed kernel entries are returned.
    virtual KernelDumpInfo get_kernels_dump_info(const cldnn::kernel_impl_params& impl_params) const {
        return KernelDumpInfo{};
    }

    // If this flag is set as false, the memory allocated for this primitive is not allowed to be reused
    bool can_reuse_memory = true;
    bool can_share_kernels = false;

    void set_dynamic(bool val) { _is_dynamic = val; }
    bool is_dynamic() const { return _is_dynamic; }

    virtual void update(primitive_inst& inst, const kernel_impl_params& impl_params) { }

    virtual bool requires_update(primitive_inst& inst, const kernel_impl_params& impl_params) const {
        OPENVINO_ASSERT(_is_dynamic, "[GPU] requires_update() is called for static shape implementation ", _kernel_name);
        return false;
    }

    static kernel_impl_params static_canonicalize_shapes(const kernel_impl_params& impl_params);

    virtual kernel_impl_params canonicalize_shapes(const kernel_impl_params& impl_params) const {
        return primitive_impl::static_canonicalize_shapes(impl_params);
    }

    virtual void set_kernels(cldnn::kernels_cache::compiled_kernels kernels) {}

    bool need_weights_reorder() const { return _weights_reorder_params != nullptr; }
    std::shared_ptr<WeightsReorderParams> get_weights_reorder_params() const { return _weights_reorder_params; }

    std::shared_ptr<kernel_impl_params> get_weights_reorder_kernel_params() const;

    const ImplementationManager* m_manager = nullptr;

protected:
    std::shared_ptr<WeightsReorderParams> _weights_reorder_params = nullptr;
    std::string _kernel_name;
    bool _is_dynamic = false;
};

struct ImplementationsFactory {
    ImplementationsFactory(const program_node* node);

    const program_node* m_node;
    std::vector<std::shared_ptr<ImplementationManager>> m_available_impls;
    program::ImplementationsCache& m_static_impls_cache;
    std::vector<std::shared_ptr<primitive_impl>> m_dynamic_impls_cache;

    std::shared_ptr<primitive_impl> get_primitive_impl_for_params(primitive_inst& inst, const kernel_impl_params& params, bool use_async_compilation);
    bool has(impl_types impl_type) const;
};

/*
    Base class for all primitive instances.
    It's main responsibility is to allocate memory required to run single, specified in ctor,
    program_node. It also contains informations about it's predecessor in network graph and checks (<<-- TODO)
    if output should be recalculated between network runs.
*/
class primitive_inst {
    template <class PType>
    friend class typed_primitive_inst;
    friend class PrimitiveInstTestHelper;

public:
    primitive_inst(network& network);
    virtual ~primitive_inst() = default;

    const std::vector<std::pair<const primitive_inst*, int32_t>>& dependencies() const {
        return reinterpret_cast<std::vector<std::pair<const primitive_inst*, int32_t>> const&>(_deps);
    }

    memory& dep_memory(size_t index) const {
        auto dep = dependencies().at(index);
        return dep.first->output_memory(dep.second);
    }
    memory::ptr dep_memory_ptr(size_t index) const {
        auto dep = dependencies().at(index);
        return dep.first->output_memory_ptr(dep.second);
    }
    memory& output_memory(size_t index = 0) const { return *_outputs[index]; }
    memory::ptr output_memory_ptr(size_t index = 0) const { return _outputs[index]; }
    size_t inputs_memory_count() const { return _inputs_memory_count; }
    size_t outputs_memory_count() const { return _outputs_memory_count; }
    bool outputs_allocated() const {
        return !_outputs.empty() && std::all_of(_outputs.begin(), _outputs.end(), [](const auto& output) {
            return output != nullptr;
        });
    }
    primitive_type_id type() const { return _type; }
    const primitive_id& id() const { return _id; }
    const primitive_id& org_id() const { return _org_id; }
    // UIA-1a: the instance level "optimized out" state is the per-round exec mode ({run_kernel, noop_skip} only; conditional_skip collapses to noop_skip,
    // exactly like the bool this replaces). set_can_be_optimized() is its only writer. kernel_impl_params::_can_be_optimized is a one-way derived copy
    // (noop_skip || _kv_inplace_this_round) that only sync_impl_params_cbo() writes at runtime. Neither value is ever reset at round or exception
    // boundaries: the getter stays bit-identical to the bool of HEAD at every read point.
    bool can_be_optimized() const { return _round_exec_mode == exec_mode::noop_skip; }
    void set_can_be_optimized(bool optimized) {
        // kv_cache keeps its runtime in-place state in _kv_inplace_this_round (it must stay run_kernel while the kernel's concat stage is skipped)
#ifndef NDEBUG
        OPENVINO_ASSERT(!_is_kv_cache_inst, "[GPU] UIA-1a: set_can_be_optimized() must not be called on kv_cache ", _id, ", use the kv in-place state");
#endif
        _round_exec_mode = optimized ? exec_mode::noop_skip : exec_mode::run_kernel;
        sync_impl_params_cbo();
    }
    void sync_impl_params_cbo() {
        _impl_params->_can_be_optimized = (_round_exec_mode == exec_mode::noop_skip) || _kv_inplace_this_round;
    }
    exec_mode get_round_exec_mode() const { return _round_exec_mode; }
    bool is_kv_inplace_this_round() const { return _kv_inplace_this_round; }
    std::shared_ptr<const primitive> desc() const { return _impl_params->desc; }
    program_node const& get_node() const {
        OPENVINO_ASSERT(_node != nullptr, "_node should not be nullptr for build_deps.");
        return *_node;
    }
    network& get_network() const { return _network; }
    uint32_t get_network_id() const;
    const ExecutionConfig& get_config() const { return get_network().get_config(); }

    virtual event::ptr set_output_memory(memory::ptr mem, bool check = true, size_t idx = 0);
    // F19: static oneDNN sum writer only. Index of the reused (outer) dependency recorded by the constructor, or -1.
    int32_t get_reused_eltw_dep_idx() const { return _reused_eltw_dep_idx; }
    // Re-points dst to the (possibly re-bound) output of the reused dependency. No-op unless dst is still the ctor-bound buffer.
    // Returns false only when a pending rebind could not run (dst bound externally, or the addend buffer is not allocated yet); the
    // F5 D5 Debug assertion applies to the other outcomes.
    bool rebind_reused_eltw_output();
    // F17: may dst alias the reused (outer) dependency `idx` of the fused eltwise sum/prod? A sum is always allowed (its legality is the
    // F5 predicate); a prod needs the CURRENT impl to be a oneDNN impl whose compiled post-op at that slot is binary_mul_inplace.
    bool reused_eltw_alias_allowed(int32_t idx) const;
    // Binds dst to `mem` (a view of the reused dependency's buffer) and records that dst now aliases it.
    void bind_output_as_reused_eltw_alias(memory::ptr mem);
    bool output_aliases_reused_eltw() const { return _output_aliases_reused_eltw; }
    /**
    * Validates whether the provided memory object can be set for a primitive.
    * This function checks that:
    * - The memory layout matches the layout.
    * - The memory is allocated by the same engine as the network.
    * - Shared memory types (e.g., image, buffer, DX buffer, USM) are correctly matched with layout formats
    *
    * Throws an assertion or exception if any of these conditions are not met.
    */
    void check_memory_compatibility(const memory& mem, const layout& layout) const;
    const std::list<const cldnn::program_node *>& get_users() const { return get_node().get_users(); }
    const std::vector<primitive_inst*>& get_user_insts() const { return _users; }
    void init_users() {
        std::vector<primitive_id> users;
        for (const auto* u : get_users()) {
            users.push_back(u->id());
        }
        _users = get_network().get_primitives(users);
    }

    const memory_restricter<uint32_t>& get_runtime_memory_dependencies() const { return _runtime_memory_dependencies; }

    const kernel_impl_params* get_impl_params() const { return _impl_params.get(); }
    // return pointer to const to prevent arbitrary 'execute' call -> use primitive_inst.execute() instead
    const primitive_impl* get_impl() const { return _impl.get(); }
    primitive_impl* get_impl() { return _impl.get(); }
    void set_impl(std::unique_ptr<primitive_impl> impl) { _impl = std::move(impl); }

    memory& input_memory(size_t index = 0) const {
        if (index >= inputs_memory_count()) {
            throw std::range_error("input offset too big");
        }
        return dep_memory(index);
    }

    memory::ptr input_memory_ptr(size_t index = 0) const {
        if (index >= inputs_memory_count()) {
            throw std::range_error("input offset too big");
        }
        return dep_memory_ptr(index);
    }

    memory::ptr shape_info_memory_ptr() const { return _shape_info_memory; }
    void set_shape_info_memory(memory::ptr addr);

    void add_dep_events(const std::vector<event::ptr>& events);
    void add_dep_event(event::ptr ev);
    void set_out_event(event::ptr&& ev);

    void set_flag(size_t flag, bool value = true);
    void unset_flag(size_t flag);
    bool get_flag(size_t flag) const;
    void reset_flags();
    void reset_round_entry_state();
    void reset_after_exception();
    // Test hooks (process wide, one shot): the next pass of the armed site of the node with this id throws. Disarmed by passing an empty id.
    enum class fault_site { prepare_entry, after_update_shape, in_update_impl_after_attrs, pool_get_after_release, weights_before_enqueue, before_kernel_enqueue };
    static void arm_fault_for_test(const primitive_id& id, fault_site site);
    static void arm_prepare_fault_for_test(const primitive_id& id);
    // Defers output memory invalidation until prepare_primitive(), after runtime shapes are known.
    void request_output_reallocation() { _output_reallocation_requested = true; }

    void clear_events();
    void reset_out_event();

    void prepare_primitive();
    void execute();
    void init_kernels(const kernels_cache& kernels_cache) {
        _impl->init_kernels(kernels_cache, *_impl_params);
    }

    void set_arguments();

    void validate() const {
        OPENVINO_ASSERT(_impl != nullptr || is_dynamic(), "[GPU] Invalid impl object for ", id(), " primitive");
    }

    void build_deps();

    void configure_shape_of_dependencies();

    memory::ptr fused_memory(size_t dep_id) const {
        return dep_memory_ptr(get_fused_mem_offset() + dep_id);
    }

    bool has_fused_primitives() const { return _impl_params->has_fused_primitives(); }
    size_t get_fused_mem_count() const { return _fused_mem_count; }
    size_t get_fused_mem_offset() const { return _fused_mem_offset; }
    bool has_mutable_input() const { return _has_mutable_input; }
    void set_mutable_input(bool val) { _has_mutable_input = val; }
    bool is_input() const { return _is_input; }
    bool is_output() const { return _is_output; }
    bool mem_allocated() const { return _mem_allocated; }
    bool is_dynamic() const { return _is_dynamic; }
    bool can_share_buffer() const { return _can_share_buffer; }
    bool is_constant() const { return _is_constant; }
    bool needs_completion_event() const { return _needs_completion_event; }
    bool has_unfused_subgraph() const { return (_unfused_subgraph != nullptr); }
    bool use_unfused_subgraph() const { return _use_unfused_subgraph; }
    bool has_node() const { return _node != nullptr; }
    bool has_inner_networks() const;
    void allocate_internal_buffers(bool reset = true);

    // P1-B-S: where the output buffer of (node, port) comes from. POOL_AS_ROOT / ZERO_ALLOC_MEMBER are decided by the serialized class-level
    // flags only; DIRECT / LEGACY_POOL keep the pre-existing runtime predicate (`!can_share_buffer || runtime_cbo || is_output`), where
    // runtime_cbo is impl_params.can_be_optimized() (it flips per iteration for dynamic nodes). With default flags the result is identical
    // to the old inline predicate.
    enum class alloc_route { LEGACY_POOL, DIRECT, POOL_AS_ROOT, ZERO_ALLOC_MEMBER };
    static alloc_route allocation_route(const program_node& node, size_t port, bool runtime_cbo);
    // P1-B-D: a layout a pooled dynamic holder (and its slot predecessors) may have: no padding in any dimension and a non-blocked format.
    // `_dynamic_dims_mask` alone is not padding.
    static bool holder_layout_is_plain(const layout& l);

    static memory::ptr allocate_output(engine& engine,
                                       memory_pool& pool,
                                       const program_node& node,
                                       const kernel_impl_params& impl_params,
                                       const memory_restricter<uint32_t>& memory_dependencies,
                                       uint32_t net_id,
                                       bool is_internal,
                                       size_t idx = 0,
                                       bool reset_mem = true,
                                       bool is_output_buffer = false,
                                       memory* curr_memory = nullptr,
                                       bool runtime_alloc = false);

    const std::vector<memory::ptr>& get_intermediates_memories() const { return _intermediates_memory; }
    size_t get_max_output_layout_count(size_t idx = 0) const { return _max_output_layout_count[idx]; }

    std::string get_implementation_name() const;

    void add_profiling_data(instrumentation::pipeline_stage stage, bool cache_hit, std::string memalloc_info, int64_t time, bool per_iter_mode = false);
    const std::unordered_map<size_t, std::tuple<int64_t, size_t>>& get_profiling_data() const { return _profiling_data; }
    const std::unordered_map<size_t, instrumentation::perf_counter_key>& get_profiling_info() const { return _profiling_info; }

    const layout& get_input_layout(size_t idx = 0) const { return _impl_params->get_input_layout(idx); }
    const layout& get_output_layout(size_t idx = 0) const { return _impl_params->get_output_layout(idx); }
    layout get_node_output_layout() const { return _node_output_layout; }
    void set_output_layout(const layout& new_out_lay, size_t idx = 0) {
        _impl_params->output_layouts[idx] = new_out_lay;
    }
    void set_inner_networks(const std::vector<network::ptr> inner_nets) {
        _impl_params->inner_nets = inner_nets;
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    std::vector<cldnn::fused_primitive_desc_onednn>& get_fused_primitives_onednn() const { return _impl_params->fused_desc_onednn; }
#endif // ENABLE_ONEDNN_FOR_GPU
    template <class PType>
    std::shared_ptr<const PType> get_typed_desc() const { return _impl_params->typed_desc<PType>(); }

    virtual void update_output_memory() {}

    // UIA-1b: the single primitive that re-points an output port. Releases pool memory the port owned when it is replaced (legacy
    // _mem_allocated condition, unchanged), re-interprets the target to target_layout (reinterpret=false keeps the target object, used by
    // reorder when it does not require reinterpretation), refreshes state/provider, and when the buffer really changed marks the direct
    // users with the persistent ARG_UPDATE_REQUIRED and invalidates record/replay. Returns true when something changed.
    bool bind_output_tensor(size_t port, memory::ptr target_mem, const layout& target_layout, port_mem_state new_state,
                            const primitive_inst* provider = nullptr, size_t provider_port = 0, bool reinterpret = true);
    // Alias idiom of the in-place nodes: output `port` becomes a (re-interpreted) view of dependency `dep_idx`; provider = that dependency.
    bool bind_output_alias_of_input(size_t port, size_t dep_idx, const layout& target_layout, bool reinterpret = true) {
        const auto& dep = dependencies().at(dep_idx);
        return bind_output_tensor(port, dep.first->output_memory_ptr(static_cast<size_t>(dep.second)), target_layout, port_mem_state::aliased_borrowed,
                                  dep.first, static_cast<size_t>(dep.second), reinterpret);
    }
    // Returns pool memory (when owned) and unbinds the port.
    void detach_output_tensor(size_t port);
    // Records the state of a port whose _outputs[port] was assigned by one of the legacy direct writers.
    void note_output_state(size_t port, port_mem_state state, const primitive_inst* provider = nullptr, size_t provider_port = 0);
    // State of a freshly allocated output: pool_owned when the memory came from the pool, direct_owned otherwise.
    void note_allocated_output(size_t port);
    port_mem_state get_output_mem_state(size_t port = 0) const {
        return port < _output_mem_states.size() ? _output_mem_states[port] : port_mem_state::unbound;
    }
    const port_provider_ref& get_output_provider(size_t port = 0) const {
        static const port_provider_ref none{};
        return port < _output_providers.size() ? _output_providers[port] : none;
    }
    // True when the port borrows from a provider whose buffer (tracker or offset) is no longer the one bound.
    bool output_provider_swapped(size_t port = 0) const;
    void clear_output_memory();
    // Unlike clear_output_memory(), also returns pool-owned output memory so the next allocation can reuse it.
    void release_and_clear_output_memory();

    virtual int32_t get_prealloc_iter_num() { return -1; }
    virtual void update_shape_info_tensor(const kernel_impl_params& params);
    kernel_impl_params get_fake_aligned_params_if_possible(program_node const& node, kernel_impl_params const& orig_impl_param);
    bool all_dependencies_cpu_impl() const;

protected:
    friend class PrimitiveInstTestHelper;

    primitive_inst(network& network, program_node const& node, bool allocate_memory);

    network& _network;
    program_node const* _node;
    layout _node_output_layout;

    bool _update_shape_done_by_other = false;
    bool _allocation_done_by_other = false;
    bool _output_reallocation_requested = false;
    bool _use_shared_kernels = false;
    std::unique_ptr<kernel_impl_params> _impl_params;
    std::shared_ptr<primitive_impl> _impl;
    std::shared_ptr<ImplementationsFactory> _impls_factory = nullptr;

    // this is a set of dependencies in terms of memory, if execution of this primitive requires data from another one,
    // it should be added to this set
    std::vector<std::pair<primitive_inst*, int32_t>> _deps;

    // List of dependant shape_of primitives for shape_of subgraphs
    std::vector<primitive_inst*> _dependant_shape_of_insts;

    std::vector<primitive_inst*> _users;
    // this is a set of dependencies in terms of execution
    // execution of all primitives from this set should be enough to guarantee that all memory deps (see _deps)
    // will be valid when executing this primitive. Most of the time this set will be equal to the _deps minus all
    // cldnn::data (which don't need to be execued) -- this is default, but it is also possible to have, for example,
    // only one fused primitive which will calculate multiple outputs (for example device enqueue can work in such
    // manner) in general - this member is introduced to relax logical connection between primitives which have to be
    // executed and memories which are used by this primitive
    std::vector<primitive_inst*> _exec_deps;

    // List of primitive ids that this primitive can't share memory buffers with
    memory_restricter<uint32_t> _runtime_memory_dependencies;

    // This is sub-network generated on demand to execute unfused primitives sequence instead of single fused primitive
    // Needed for dynamic path only, as fusion in some cases may be illegal, but it can't be checked on program build phase,
    // thus we do less restrictive fusion with runtime sanity check and unfusion when needed.
    cldnn::network::ptr _unfused_subgraph = nullptr;
    // Fusion validity depends on runtime shapes, so the cached subgraph is used only when the current execution needs it.
    bool _use_unfused_subgraph = false;

    // _output is optional because its initialization might be postponed (reshape_inst may either allocate it's own
    // buffer or attach input as output
    // depending on reshape_node.is_in_place())
    std::vector<memory::ptr> _outputs;
    std::vector<port_mem_state> _output_mem_states;
    std::vector<port_provider_ref> _output_providers;
    void ensure_port_state_size() {
        if (_output_mem_states.size() < _outputs.size()) {
            _output_mem_states.resize(_outputs.size(), port_mem_state::unbound);
            _output_providers.resize(_outputs.size());
        }
    }
    // Borrowed view of a remote output tensor while a runtime-skippable permute stays optimized out.
    memory::ptr _remote_permute_output_alias;

    std::vector<memory::ptr> _intermediates_memory;
    // Small internal buffers beyond the current descriptor count: kept held (pool records stay, as before the descriptor-count shrink was
    // introduced) so alternating shapes (prefill <-> decode) do not free and re-create tiny pool blocks. Not visible to impls
    // (get_intermediates_memories() returns only the live prefix); indexed by absolute buffer index, nullptr = nothing parked.
    std::vector<memory::ptr> _parked_intermediates;

    mutable LruCache<layout, memory::ptr, layout::Hasher> _reordered_weights_cache;

    // Buffer to store actual shapes of dynamic tensor which is automatically asigned as 1st argument to shape agnostic kernels
    memory::ptr _shape_info_memory = nullptr;

    bool _has_valid_input = true;  // by default all primitives has valid inputs, exception is input_layout (see input_layout_inst)
    bool _has_mutable_input = false;
    bool _mem_allocated = false;
    int32_t _reused_eltw_dep_idx = -1;
    bool _output_aliases_reused_eltw = false;   // F17: _outputs[0] was bound as a view of the reused eltwise dependency (not owned)
    bool _reused_eltw_rebind_pending = false;   // one-shot: consumed by rebind_reused_eltw_output()
    void* _reused_eltw_ctor_dst_ptr = nullptr;  // raw pointer on purpose: must not keep the ctor-bound buffer alive
    bool _is_dynamic = false;
    primitive_type_id _type;
    primitive_id _id;
    primitive_id _org_id;
    bool _is_input = false;
    bool _is_output = false;
    size_t _inputs_memory_count = 0;
    size_t _outputs_memory_count = 0;
    size_t _fused_mem_count = 0;
    size_t _fused_mem_offset = 0;
    exec_mode _round_exec_mode = exec_mode::run_kernel;
    bool _kv_inplace_this_round = false;
    bool _is_kv_cache_inst = false;
    bool _can_share_buffer = true;
    bool _is_constant = false;
    bool _needs_completion_event = false;

    std::vector<size_t> _max_output_layout_count;
    std::vector<size_t> _max_intermediates_memory_sizes;

    std::vector<memory::ptr> allocate_outputs(kernel_impl_params* updated_params = nullptr,
                                              bool reset_mem = true,
                                              bool runtime_alloc = false);
    memory::ptr allocate_internal_buffer(const layout& layout, size_t idx, bool reset = true, bool lockable = false, bool shareable = true);
    void allocate_shape_info_memory();
    static std::vector<primitive_inst*> build_exec_deps(
        std::vector<std::pair<primitive_inst*, int32_t>> const& mem_deps);
    int32_t get_index_in_deps(memory::cptr arg) const;

    // event function called by primitive_inst::execute after checking if primitive should rerun and before calling
    // _impl->execute() mainly for reshape (to update output memory if reshape_node.is_in_place() == true)
    virtual void on_execute() {}

    virtual void update_shape();
    virtual void update_weights();

    static void fill_shape_info_data(const layout& runtime_layout, const layout& node_layout, int32_t* shape_info_ptr, size_t& offset);
    bool use_async_compilation();
    // if primitive_inst doesn't replace impl to new impl(static impl with opt kerenl or dynamic impl), return false
    void update_impl(bool use_async_compilation);
    bool try_bind_remote_permute_output(const layout& actual_layout);
    void realloc_if_needed(bool prev_execution_skipped = false);
    // P1-B-D: true for a promoted dynamic in-place concat holder (concatenation && is_dynamic && is_pool_class_root && can_share_buffer && !is_output).
    bool is_dynamic_pool_class_holder() const;
    // P1-B-D: restore the slot binding of every predecessor after the holder output buffer may have changed. old_block: _outputs[0] before
    // realloc_outputs() ran (may be null).
    void rebind_concat_slots(const memory::ptr& old_block);
    // UIA-fix B-1 (not serialized): set by reset_after_exception() on the instances of a network whose round threw. The layout comparison of
    // update_shape() and the SHAPE_CHANGED gate of the impl/realloc update cannot tell that a previous attempt wrote the new layouts but did not
    // finish its impl/memory work, so the retry has to redo both. _redo_layouts is cleared when update_shape() runs to its end, _redo_resources when
    // the preparation of the round has passed the argument update.
    bool _redo_layouts = false;
    bool _redo_resources = false;
    bool _enqueued_this_round = false;  // set in execute() when a kernel is enqueued, cleared in reset_flags(); read by rebind_concat_slots (A4)
    void realloc_outputs(bool prev_execution_skipped = false);
    void realloc_outputs_for_stateless_kv();
    void realloc_intermediates();

    cldnn::network::ptr get_unfused_subgraph();

    // This method checks if fusion applied to current primitive is valid.
    // Needed for dynamic case only, and basically tracks single problematic case at the moment:
    // eltwise primitive in dynamic case may be expressed as follows:
    // input1 (dynamic_shape_in1)    input2 (dynamic_shape_in2)
    //       \                 /
    //            eltwise (dynamic_shape_out)
    // Consider that eltwise is fused into primitive that produces input1 tensor. Then
    // this pattern may lead to the one of the following cases:
    // 1. dynamic_shape_in1 == dynamic_shape_in2 => supported fusion
    // 2. dynamic_shape_in1 > dynamic_shape_in2 => supported fusion with additional input broadcast
    // 3. dynamic_shape_in1 < dynamic_shape_in2 => illegal fusion pattern
    // If input2 is not constant, then we can't really understand which case it actuall is,
    // thus for performance reasons we allow fusions for dynamic shape regardless the actual case
    // and then using this method in runtime we check if the fusion was valid or not
    bool is_valid_fusion() const;

    static std::string generic_to_string(program_node const& node, const char* type_name);

    template<typename ShapeType>
    static std::vector<layout> forward_input0_shape(const kernel_impl_params& impl_param) {
        auto in_layout = impl_param.get_input_layout(0);
        auto output_type = impl_param.desc->output_data_types[0].value_or(in_layout.data_type);

        if (impl_param.has_fused_primitives()) {
            output_type = impl_param.get_output_element_type();
        }

        return { layout(in_layout.get<ShapeType>(), output_type, in_layout.format) };
    }

    virtual bool need_reset_input_memory(size_t /*unused*/) const {
        return false;
    }

    virtual bool need_reset_output_memory() const;

    // This could be implemented via single map std::unordered_map<instrumentation::perf_counter_key, std::tuple<int64_t, size_t>>
    // but the overhead on using perf_counter_key as map key is too big, thus we use hash as map key
    // and store mapping onto original perf_clounter_key for further data analysis and dumps
    std::unordered_map<size_t, std::tuple<int64_t, size_t>> _profiling_data;
    std::unordered_map<size_t, instrumentation::perf_counter_key> _profiling_info;

private:
    void update_paddings();
    void do_runtime_skip_reorder();
    void do_runtime_skip_gather();
    void do_runtime_skip_permute();
    void do_runtime_skip_strided_slice();
    void do_runtime_skip_broadcast();
    void do_runtime_in_place_concat() const;
    void do_runtime_in_place_kv_cache();
    void do_runtime_in_place_crop();
    void do_runtime_skip_scatter_update();
    void do_runtime_skip_lora();
    void do_runtime_skip_resample();
};

/*
Base class for all implementation of specified primitive type.
For example, all cpu convolution implementations should derive directly from typed_primitive_impl<convolution>.
GPU implementations should derive from typed_primitive_gpu_impl<convolution>;
*/
template <class PType>
struct typed_primitive_impl : public primitive_impl {
    static_assert(meta::is_primitive<PType>::value,
                  "PType should be a non-const, non-volatile class derived from primitive");

    using primitive_impl::primitive_impl;

    event::ptr execute(const std::vector<event::ptr>& event, primitive_inst& instance) override {
        if (instance.type() != PType::type_id()) {
            throw std::invalid_argument("Implementation type does not match primitive type");
        }
        if (instance.get_impl() != this) {
            throw std::invalid_argument(
                "Trying to execute primitive implementation with mismatching primitive instance");
        }

        return execute_impl(event, reinterpret_cast<typed_primitive_inst<PType>&>(instance));
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& impl_params) const override {
        return {};
    }

    void set_arguments(primitive_inst& instance) override {
        if (instance.type() != PType::type_id()) {
            throw std::invalid_argument("Implementation type does not match primitive type");
        }
        if (instance.get_impl() != this) {
            throw std::invalid_argument(
                "Trying to set_arguments for primitive implementation with mismatching primitive instance");
        }

        return set_arguments_impl(reinterpret_cast<typed_primitive_inst<PType>&>(instance));
    }

    void set_arguments(primitive_inst& instance, kernel_arguments_data& args) override {
        OPENVINO_ASSERT(instance.type() == PType::type_id(), "[GPU] Implementation type ", instance.type(),
                                                             " does not match primitive type ", PType::type_id());
        if (instance.get_impl() != this) {
            throw std::invalid_argument(
                "Trying to set_arguments for primitive implementation with mismatching primitive instance");
        }

        return set_arguments_impl(reinterpret_cast<typed_primitive_inst<PType>&>(instance), args);
    }

    virtual void set_arguments_impl(typed_primitive_inst<PType>& /*instance*/) {}
    virtual void set_arguments_impl(typed_primitive_inst<PType>& /*instance*/, kernel_arguments_data& /*args*/) {}
    virtual event::ptr execute_impl(const std::vector<event::ptr>& event, typed_primitive_inst<PType>& instance) = 0;
};

template <class PType>
class typed_primitive_inst_base : public primitive_inst {
public:
    using typed_node = typed_program_node<PType>;
    using typed_impl = typed_primitive_impl<PType>;

    std::shared_ptr<const PType> argument;

    template<typename T>
    static std::vector<layout> calc_output_layouts(const typed_node& node, const kernel_impl_params& impl_param) { return {}; }

    static kernel_impl_params get_fake_aligned_params(kernel_impl_params const& orig_impl_param) {
        return std::move(orig_impl_param);
    }
    // Must return true in every type that overrides get_fake_aligned_params(), otherwise realloc_outputs() allocates
    // its outputs without the fake alignment
    static bool has_fake_alignment() { return false; }

    typed_primitive_inst_base(network& network, typed_node const& node)
        : typed_primitive_inst_base(network, node, do_allocate_memory(node)) {}

    typed_primitive_inst_base(network& network)
        : primitive_inst(network), argument(nullptr) {}

protected:
    typed_primitive_inst_base(network& network, typed_node const& node, bool allocate_memory)
        : primitive_inst(network, node, allocate_memory), argument(node.get_primitive()) {}

    typed_primitive_inst_base(network& network, typed_node const& node, memory::ptr buffer)
        : typed_primitive_inst_base(network, node, false) {
        _outputs[0] = std::move(buffer);
    }

    // Reads only typ_node (no this): usable by derived constructors to decide the allocation before the base is constructed.
    static bool do_allocate_memory(typed_node const& typ_node) {
        if (typ_node.get_output_layout().is_dynamic() && !typ_node.get_output_layout().has_upper_bound()) {
                return false;
        }

        // check if the only user is concat
        return !(typ_node.template have_user_with_type<concatenation>() && typ_node.get_users().size() == 1 &&
                 typ_node.get_users().front()->can_be_optimized());
    }
};

/*
    Template class which represents instance of primitive 'PType'.
    Each new primitive should explicitly specialize this class.
    The pattern is as follows:
        struct new_primitive {}; // C++ API layer
        template <>
        class typed_primitive_inst<new_primitive> : public typed_primitive_inst_base<new_primitive> {}; // network
   instance specialization using new_primitive_inst = typed_primitive_inst<new_primitive>; //to simplify usage

    Using template specialization instead of dedicated classes for each primitive comes in hand
    when writing other template methods/classes which would like to use primitive_inst.
    As alternative to this, one could use some kind of type traits to translate primitive type
    to related primitive_inst implementation but this approach does the same with less code/classes.
*/
template <class PType>
class typed_primitive_inst : public typed_primitive_inst_base<PType> {
    static_assert(meta::always_false<PType>::value, "Missing typed_primitive_inst specialization");
};

#ifdef GPU_DEBUG_CONFIG
// B0/D0 allocation trace (GPU_DEBUG statistics): category of an allocation that did not come from the memory pool, by the fixed priority
// shape_of > kv_variable > network_output > [internal_buffer] > inplace_concat_group > sum_root > multi_output_port > constant > other.
// Exposed so that unit tests can pin the priority order.
alloc_category classify_off_pool_allocation(const program_node& node, bool can_be_optimized, size_t idx, bool is_internal_buffer);
#endif  // GPU_DEBUG_CONFIG

}  // namespace cldnn
