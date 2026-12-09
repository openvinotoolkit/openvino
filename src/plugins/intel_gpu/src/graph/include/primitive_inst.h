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
#include "kernel_dump_info.hpp"
#include "openvino/core/partial_shape.hpp"
#include "primitive_type.h"
#include "program_node.h"

// TODO: add generic interface for weights_reorder_params and get rid of this dependency
#include "impls/ocl/kernel_selector_helper.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <vector>
#include <string>

namespace cldnn {

static constexpr size_t kShapeInfoStagingSlots = 32;
static constexpr size_t kShapeInfoDeviceSlots = 8;
static constexpr int64_t kShapeInfoElementAlignment = 128;

inline bool fast_partial_shape_equal(const ov::PartialShape& sa, const ov::PartialShape& sb) {
    const auto ra = sa.rank();
    const auto rb = sb.rank();
    if (ra != rb) {
        return false;
    }
    if (!ra.is_static()) {
        return true;
    }
    auto ita = sa.cbegin();
    const auto enda = sa.cend();
    auto itb = sb.cbegin();
    for (; ita != enda; ++ita, ++itb) {
        if (*ita != *itb) {
            return false;
        }
    }
    return true;
}

inline bool fast_layout_equal(const layout& a, const layout& b) {
    return a.data_type == b.data_type &&
           a.format.value == b.format.value &&
           fast_partial_shape_equal(a.get_partial_shape(), b.get_partial_shape()) &&
           a.data_padding == b.data_padding;
}

inline bool fast_layouts_equal(const std::vector<layout>& a, const std::vector<layout>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!fast_layout_equal(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

inline bool fast_indexed_layouts_equal(const std::vector<layout>& cached_dyn_layouts,
                                       const std::vector<layout>& full_layouts,
                                       const std::vector<size_t>& indices) {
    if (cached_dyn_layouts.size() != indices.size()) {
        return false;
    }
    for (size_t k = 0; k < indices.size(); ++k) {
        const size_t idx = indices[k];
        if (idx >= full_layouts.size() || !fast_layout_equal(cached_dyn_layouts[k], full_layouts[idx])) {
            return false;
        }
    }
    return true;
}

inline size_t fast_static_count(const layout& l) {
    const auto& ps = l.get_partial_shape();
    OPENVINO_ASSERT(ps.is_static(), "[GPU] fast_static_count is called for dynamic shape");
    size_t prod = 1;
    for (auto it = ps.cbegin(), end = ps.cend(); it != end; ++it) {
        prod *= static_cast<size_t>(it->get_min_length());
    }
    return prod;
}

inline bool should_stage_shape_info_to_device(const engine& eng, const stream& strm) {
    return eng.get_device_info().dev_type == device_type::discrete_gpu &&
           eng.supports_allocation(allocation_type::usm_device) &&
           eng.supports_allocation(allocation_type::usm_host) &&
           strm.get_queue_type() == QueueTypes::in_order;
}

// checks if any user in a list is a cpu primitive
bool is_any_user_cpu(const std::list<const program_node*>& users);

class primitive_inst;

template <class PType>
class typed_primitive_inst;

class PrimitiveInstTestHelper;
struct ImplementationManager;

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
    friend struct ImplementationsFactory;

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
    const memory* dep_memory_raw(size_t index) const {
        const auto& dep = _deps[index];
        return dep.first->_outputs[static_cast<size_t>(dep.second)].get();
    }
    memory& output_memory(size_t index = 0) const { return *_outputs[index]; }
    memory::ptr output_memory_ptr(size_t index = 0) const { return _outputs[index]; }
    const memory* output_memory_raw(size_t index = 0) const { return _outputs[index].get(); }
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
    bool can_be_optimized() const { return _can_be_optimized; }
    void set_can_be_optimized(bool optimized) {
        // TODO: consolidate to _impl_param in the future
        _impl_params->_can_be_optimized = optimized;
         this->_can_be_optimized = optimized;
    }
    std::shared_ptr<const primitive> desc() const { return _impl_params->desc; }
    program_node const& get_node() const {
        OPENVINO_ASSERT(_node != nullptr, "_node should not be nullptr for build_deps.");
        return *_node;
    }
    network& get_network() const { return _network; }
    uint32_t get_network_id() const;
    const ExecutionConfig& get_config() const { return get_network().get_config(); }

    virtual event::ptr set_output_memory(memory::ptr mem, bool check = true, size_t idx = 0);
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
    void set_impl(std::unique_ptr<primitive_impl> impl) {
        _impl = std::move(impl);
        clear_inst_impl_lru();
    }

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
    void set_shape_info_memory(memory::ptr addr, memory::ptr staging_addr = nullptr);
    void set_shape_info_memory(const std::array<memory::ptr, kShapeInfoDeviceSlots>& dev_slots, memory::ptr staging_addr);
    void apply_cached_shape_info(const std::vector<int32_t>& cached_words) {
        commit_shape_info_words(cached_words);
    }
    const std::vector<int32_t>& last_written_shape_info() const {
        return _shape_info_scratch;
    }

    const std::vector<size_t>& get_dynamic_dep_indices() const { return _dynamic_dep_indices; }
    bool has_non_constant_weights_flag() const { return _has_non_constant_weights; }
    bool can_use_dynamic_dep_layouts(const std::vector<layout>& in_layouts) const {
        return !_has_non_constant_weights && (_deps.size() == in_layouts.size());
    }

    void add_dep_events(const std::vector<event::ptr>& events);
    void add_dep_event(event::ptr ev);
    void set_out_event(event::ptr&& ev);

    void set_flag(size_t flag, bool value = true);
    void unset_flag(size_t flag);
    bool get_flag(size_t flag) const;
    void reset_flags();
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

    void classify_pure_shape_dataflow();

    void configure_runtime_caches();

    bool is_runtime_caches_configured() const { return _runtime_caches_configured; }

    void set_exec_order_idx(size_t idx) { _exec_order_idx = idx; }
    size_t get_exec_order_idx() const { return _exec_order_idx; }

    bool use_shared_kernels() const { return _use_shared_kernels; }

    const layout& get_shape_root_input_layout() const {
        if (!_deps.empty()) {
            return _deps[0].first->_impl_params->get_output_layout(_deps[0].second);
        }
        return _impl_params->get_input_layout(0);
    }

    bool matches_reordered_weights_sig(bool expected_has_sole,
                                       const std::weak_ptr<MemoryTracker>& expected_tracker,
                                       const void* expected_raw_ptr) const {
        const size_t sz = _reordered_weights_cache.size();
        if (sz == 0) {
            return !expected_has_sole;
        }
        if (sz == 1) {
            if (!expected_has_sole || expected_raw_ptr == nullptr) {
                return false;
            }
            const auto* sole = _reordered_weights_cache.sole_entry();
            if (sole == nullptr || sole->second == nullptr || sole->second->buffer_ptr() != expected_raw_ptr) {
                return false;
            }
            const auto& tr = sole->second->get_mem_tracker();
            return tr != nullptr && !expected_tracker.owner_before(tr) && !tr.owner_before(expected_tracker);
        }
        return false;
    }

    bool capture_reordered_weights_sig(bool& out_has_sole,
                                       std::weak_ptr<MemoryTracker>& out_tracker,
                                       const void*& out_raw_ptr) const {
        const size_t sz = _reordered_weights_cache.size();
        if (sz == 0) {
            out_has_sole = false;
            out_tracker.reset();
            out_raw_ptr = nullptr;
            return true;
        }
        if (sz == 1) {
            const auto* sole = _reordered_weights_cache.sole_entry();
            if (sole == nullptr || sole->second == nullptr || sole->second->buffer_ptr() == nullptr ||
                sole->second->get_mem_tracker() == nullptr) {
                return false;
            }
            out_has_sole = true;
            out_tracker = sole->second->get_mem_tracker();
            out_raw_ptr = sole->second->buffer_ptr();
            return true;
        }
        return false;
    }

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
        _active_output_layouts_slot = -1;
        clear_in_place_crop_lru();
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
    // Borrowed view of a remote output tensor while a runtime-skippable permute stays optimized out.
    memory::ptr _remote_permute_output_alias;

    std::vector<memory::ptr> _intermediates_memory;
    struct IntermediateBufferCacheEntry {
        memory::ptr backing = nullptr;
        memory::ptr reinterpreted = nullptr;
        size_t max_bytes = 0;
    };
    std::vector<IntermediateBufferCacheEntry> _intermediates_lockable_cache;
    std::vector<IntermediateBufferCacheEntry> _intermediates_device_cache;

    mutable LruCache<layout, memory::ptr, layout::Hasher> _reordered_weights_cache;

    // Buffer to store actual shapes of dynamic tensor which is automatically asigned as 1st argument to shape agnostic kernels
    struct ShapeInfoSlot {
        std::vector<int32_t> data;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    memory::ptr _shape_info_memory = nullptr;
    memory::ptr _shape_info_staging_memory = nullptr;
    std::array<memory::ptr, kShapeInfoDeviceSlots> _shape_info_device_slots{};
    std::array<ShapeInfoSlot, kShapeInfoDeviceSlots> _shape_info_slots{};
    uint64_t _shape_info_lru_clock = 0;
    size_t _active_shape_info_slot = 0;
    size_t _shape_info_staging_slot = 0;
    std::vector<int32_t> _shape_info_scratch;

    static constexpr size_t kInstImplLruCapacity = 8;
    struct InstImplCacheEntry {
        std::vector<layout> input_layouts;
        std::vector<layout> output_layouts;
        optional_layout dynamic_weights_layout;
        size_t fc_required_dep0_count = 0;
        bool fc_rolled_back = false;
        bool indexed_inputs = false;
        std::shared_ptr<primitive_impl> impl = nullptr;
#ifdef ENABLE_ONEDNN_FOR_GPU
        std::shared_ptr<dnnl::primitive_attr> attrs_onednn = nullptr;
        std::vector<cldnn::fused_primitive_desc_onednn> fused_desc_onednn;
#endif
        optional_layout cached_weights_layout;
        std::weak_ptr<memory> cached_weights_mem;
        bool is_final = false;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    std::array<InstImplCacheEntry, kInstImplLruCapacity> _inst_impl_lru{};
    uint64_t _inst_impl_lru_clock = 0;
    int32_t _active_inst_impl_slot = -1;

    void clear_inst_impl_lru() {
        for (auto& entry : _inst_impl_lru) {
            entry = InstImplCacheEntry{};
        }
        _inst_impl_lru_clock = 0;
        _active_inst_impl_slot = -1;
    }

    static constexpr size_t kMaxShapeRoots = 4;
    static constexpr size_t kOutputLayoutsLruCapacity = 8;
    struct OutputLayoutsCacheEntry {
        std::vector<layout> input_layouts;
        std::array<layout, kMaxShapeRoots> root_layouts{};
        uint8_t num_root_layouts = 0;
        std::vector<layout> raw_output_layouts;
        std::vector<tensor> input_offsets;
        bool indexed_inputs = false;
        bool fusion_validated = false;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    std::array<OutputLayoutsCacheEntry, kOutputLayoutsLruCapacity> _output_layouts_lru{};
    uint64_t _output_layouts_lru_clock = 0;
    int32_t _active_output_layouts_slot = -1;

    static constexpr size_t kShapeSubgraphMemoCapacity = 8;
    struct ShapeSubgraphMemoSlot {
        std::array<layout, kMaxShapeRoots> root_layouts{};
        uint8_t num_root_layouts = 0;
        std::vector<layout> output_layouts;
        memory::ptr saved_mem = nullptr;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    std::array<ShapeSubgraphMemoSlot, kShapeSubgraphMemoCapacity> _shape_subgraph_memo{};
    uint64_t _shape_memo_lru_clock = 0;
    uint64_t _shape_memo_hit_count = 0;
    int32_t _active_shape_memo_slot = -1;
    int32_t _pending_shape_memo_slot = -1;
    memory::ptr _shape_memo_scratch_output = nullptr;
    size_t _shape_memo_scratch_max_count = 0;

    static constexpr size_t kReallocOutputsCacheCapacity = 8;
    struct ReallocOutputsCacheEntry {
        std::vector<layout> output_layouts_key;
        layout fc_self_in0_layout;
        size_t fc_self_req_dep0_count = 0;
        bool fc_self_rolled_back = false;
        std::vector<layout> fc_outer_dep_layouts;
        std::vector<size_t> required_counts;
        std::vector<size_t> actual_bitwidths;
        std::vector<std::weak_ptr<MemoryTracker>> trackers;
        std::vector<const void*> raw_ptrs;
        std::vector<memory::ptr> reinterpreted_outputs;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    std::array<ReallocOutputsCacheEntry, kReallocOutputsCacheCapacity> _realloc_outputs_lru{};
    uint64_t _realloc_outputs_lru_clock = 0;
    bool _can_use_realloc_outputs_cache = false;
    size_t _cached_reclaim_min_size = 0;
    std::vector<std::pair<primitive_inst*, int32_t>> _fc_outer_deps_for_realloc_cache;
    std::vector<primitive_inst*> _fc_users_where_this_is_fused_dep;

    void clear_realloc_outputs_lru() {
        for (auto& entry : _realloc_outputs_lru) {
            entry = ReallocOutputsCacheEntry{};
        }
        _realloc_outputs_lru_clock = 0;
    }

    static constexpr size_t kInPlaceCropLruCapacity = 8;
    struct InPlaceCropUserDesc {
        primitive_inst* crop = nullptr;
        primitive_inst* reshape = nullptr;
    };
    struct InPlaceCropUserState {
        layout crop_in0;
        layout crop_out0;
        tensor crop_offset{};
        bool has_crop_offset = false;
        bool crop_can_be_optimized = false;
        layout reshape_in0;
        layout reshape_out0;
    };
    struct InPlaceCropCacheEntry {
        std::vector<layout> pred_output_layouts;
        std::vector<InPlaceCropUserState> user_states;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    std::array<InPlaceCropCacheEntry, kInPlaceCropLruCapacity> _in_place_crop_lru{};
    uint64_t _in_place_crop_lru_clock = 0;
    bool _can_use_in_place_crop_cache = false;
    std::vector<InPlaceCropUserDesc> _in_place_crop_users;

    void clear_in_place_crop_lru() {
        for (auto& entry : _in_place_crop_lru) {
            entry = InPlaceCropCacheEntry{};
        }
        _in_place_crop_lru_clock = 0;
    }

    int32_t find_in_place_crop_cache_slot() const {
        if (!_can_use_in_place_crop_cache) {
            return -1;
        }
        for (size_t s = 0; s < kInPlaceCropLruCapacity; ++s) {
            const auto& entry = _in_place_crop_lru[s];
            if (entry.valid &&
                entry.user_states.size() == _in_place_crop_users.size() &&
                fast_layouts_equal(entry.pred_output_layouts, _impl_params->output_layouts)) {
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    size_t _exec_order_idx = SIZE_MAX;
    std::vector<size_t> _dynamic_dep_indices;
    std::vector<size_t> _shape_infer_deps;
    std::map<size_t, memory::ptr> _const_memory_deps;
    std::array<const primitive_inst*, kMaxShapeRoots> _shape_roots{};
    std::array<const primitive_inst*, kMaxShapeRoots> _output_layout_shape_roots{};
    uint8_t _num_shape_roots = 0;
    uint8_t _num_output_layout_shape_roots = 0;
    bool _value_purely_from_shapes = false;
    bool _all_shape_infer_deps_const = false;
    bool _can_memoize_shape_subgraph = false;
    bool _runtime_caches_configured = false;
    bool _never_uses_async_compilation = false;
    bool _fusion_shapes_initialized = false;
    bool _has_non_constant_weights = false;
    bool _can_cache_output_layouts = false;
    bool _has_skippable_concat_user = false;
    bool _has_runtime_skip_or_pad_ops = false;
    bool _needs_fusion_check = false;
    bool _fusion_validated_once = false;
    bool _may_need_reset_output_memory = true;

    bool _has_valid_input = true;  // by default all primitives has valid inputs, exception is input_layout (see input_layout_inst)
    bool _has_mutable_input = false;
    bool _mem_allocated = false;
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
    bool _can_be_optimized = false;
    bool _can_share_buffer = true;
    bool _is_constant = false;
    bool _needs_completion_event = false;

    std::vector<size_t> _max_output_layout_count;
    std::vector<size_t> _max_intermediates_memory_sizes;

    std::vector<memory::ptr> allocate_outputs(kernel_impl_params* updated_params = nullptr,
                                              bool reset_mem = true,
                                              bool runtime_alloc = false);
    memory::ptr allocate_internal_buffer(const layout& layout,
                                         size_t idx,
                                         bool reset = true,
                                         bool lockable = false,
                                         bool shareable = true,
                                         memory* curr_memory = nullptr);
    void allocate_shape_info_memory();
    void reset_shape_info_slots() {
        for (auto& slot : _shape_info_slots) {
            slot.data.clear();
            slot.lru_tick = 0;
            slot.valid = false;
        }
        _shape_info_lru_clock = 0;
        _active_shape_info_slot = 0;
        _shape_info_staging_slot = 0;
        clear_in_place_crop_lru();
    }

    void commit_shape_info_words(const std::vector<int32_t>& words) {
        if (!_shape_info_memory) {
            allocate_shape_info_memory();
        }
        const size_t total_elems = _shape_info_memory->size() / sizeof(int32_t);
        if (total_elems == 0 || words.empty()) {
            return;
        }
        OPENVINO_ASSERT(words.size() == total_elems, "[GPU] shape_info words size mismatch");

        if (_shape_info_staging_memory != nullptr) {
            // Fast Path A: active device slot already holds identical shape_info words.
            if (_active_shape_info_slot < kShapeInfoDeviceSlots &&
                _shape_info_slots[_active_shape_info_slot].valid &&
                _shape_info_slots[_active_shape_info_slot].data == words) {
                _shape_info_slots[_active_shape_info_slot].lru_tick = ++_shape_info_lru_clock;
                return;
            }

            auto& stream = get_network().get_stream();

            // Fast Path B: another cached device slot already holds these shape_info words (0 HtoD).
            for (size_t s = 0; s < kShapeInfoDeviceSlots; ++s) {
                if (s == _active_shape_info_slot || !_shape_info_device_slots[s] || !_shape_info_slots[s].valid) {
                    continue;
                }
                if (_shape_info_slots[s].data == words) {
                    _shape_info_slots[s].lru_tick = ++_shape_info_lru_clock;
                    _active_shape_info_slot = s;
                    _shape_info_memory = _shape_info_device_slots[s];
                    set_flag(ExecutionFlags::MEMORY_CHANGED);
                    set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
                    if (auto recorder = stream.get_recorder()) {
                        recorder->stop_recording();
                    }
                    return;
                }
            }

            // Slow Path: miss or LRU eviction when > kShapeInfoDeviceSlots distinct shapes occur.
            size_t target_slot = 0;
            uint64_t min_tick = UINT64_MAX;
            for (size_t s = 0; s < kShapeInfoDeviceSlots; ++s) {
                if (!_shape_info_device_slots[s]) {
                    continue;
                }
                if (!_shape_info_slots[s].valid) {
                    target_slot = s;
                    break;
                }
                if (_shape_info_slots[s].lru_tick < min_tick) {
                    min_tick = _shape_info_slots[s].lru_tick;
                    target_slot = s;
                }
            }

            _shape_info_slots[target_slot].valid = true;
            _shape_info_slots[target_slot].data = words;
            _shape_info_slots[target_slot].lru_tick = ++_shape_info_lru_clock;

            if (_shape_info_device_slots[target_slot] && _active_shape_info_slot != target_slot) {
                _active_shape_info_slot = target_slot;
                _shape_info_memory = _shape_info_device_slots[target_slot];
                set_flag(ExecutionFlags::MEMORY_CHANGED);
                set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
            }

            if (auto recorder = stream.get_recorder()) {
                recorder->stop_recording();
            }

            const size_t slot = (_shape_info_staging_slot++) % kShapeInfoStagingSlots;
            const size_t byte_size = total_elems * sizeof(int32_t);
            const size_t slot_byte_offset = slot * byte_size;
            auto* staging_base = reinterpret_cast<char*>(_shape_info_staging_memory->buffer_ptr());
            OPENVINO_ASSERT(staging_base != nullptr, "[GPU] Invalid staging buffer pointer for shape_info");
            std::memcpy(staging_base + slot_byte_offset, words.data(), byte_size);
            _shape_info_memory->copy_from(stream, *_shape_info_staging_memory, slot_byte_offset, 0, byte_size, false);
        } else {
            mem_lock<int32_t> lock(_shape_info_memory, get_network().get_stream());
            std::memcpy(lock.data(), words.data(), total_elems * sizeof(int32_t));
        }
    }

    template <typename FillFn>
    void write_shape_info_with(FillFn&& fill_fn) {
        if (!_shape_info_memory) {
            allocate_shape_info_memory();
        }

        const size_t total_elems = _shape_info_memory->size() / sizeof(int32_t);
        if (total_elems == 0) {
            _shape_info_scratch.clear();
            return;
        }
        _shape_info_scratch.assign(total_elems, 0);
        fill_fn(_shape_info_scratch.data());
        commit_shape_info_words(_shape_info_scratch);
    }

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
    void collect_and_sync_shape_infer_memory_deps();
    bool can_skip_runtime_in_place_crop_update(const primitive_inst& crop_inst) const;
    void update_paddings();
    void do_runtime_skip_reorder();
    void do_runtime_skip_gather();
    void do_runtime_skip_permute();
    void do_runtime_skip_strided_slice();
    void do_runtime_skip_broadcast();
    void do_runtime_in_place_concat() const;
    void do_runtime_in_place_kv_cache();
    void do_runtime_in_place_crop();
    void do_runtime_skip_contiguous_crop();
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

private:
    bool do_allocate_memory(typed_node const& typ_node) {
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

}  // namespace cldnn
