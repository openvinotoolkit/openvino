// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstdint>
#include <list>
#include <type_traits>
#include <utility>
#include <vector>

#include "broadcast_inst.h"
#include "concatenation_inst.h"
#include "gather_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/cl_kernel_data_serializer.hpp"
#include "intel_gpu/graph/serialization/helpers.hpp"
#include "intel_gpu/graph/serialization/set_serializer.hpp"
#include "intel_gpu/graph/serialization/string_serializer.hpp"
#include "intel_gpu/graph/serialization/vector_serializer.hpp"
#include "kernel_selector_helper.h"
#include "permute_inst.h"
#include "primitive_inst.h"
#include "register.hpp"
#include "registry/implementation_map.hpp"
#include "scatter_elements_update_inst.h"
#include "scatter_nd_update_inst.h"
#include "scatter_update_inst.h"
#include "strided_slice_inst.h"

namespace cldnn {
struct broadcast;
struct concatenation;
struct crop;
struct dynamic_quantize;
struct mvn;
struct permute;
struct reduce;
struct reshape;
struct rms;
struct scatter_elements_update;
struct scatter_nd_update;
struct scatter_update;
struct select;
struct softmax;
struct strided_slice;
struct swiglu;
struct tile;

namespace ocl {

template <typename PType>
inline constexpr bool uses_base_ocl_arguments_v =
    std::is_same_v<PType, rms> || std::is_same_v<PType, swiglu> || std::is_same_v<PType, permute> || std::is_same_v<PType, softmax> ||
    std::is_same_v<PType, mvn> || std::is_same_v<PType, reduce> || std::is_same_v<PType, dynamic_quantize> || std::is_same_v<PType, concatenation> ||
    std::is_same_v<PType, crop> || std::is_same_v<PType, broadcast> || std::is_same_v<PType, strided_slice> || std::is_same_v<PType, reshape> ||
    std::is_same_v<PType, tile> || std::is_same_v<PType, select> || std::is_same_v<PType, scatter_update> || std::is_same_v<PType, scatter_elements_update> ||
    std::is_same_v<PType, scatter_nd_update>;

inline void validate_f4e2m1_packed_output(const layout& output_layout, const char* primitive_name) {
    if (output_layout.data_type != ov::element::f4e2m1 || output_layout.is_dynamic()) {
        return;
    }

    OPENVINO_ASSERT(output_layout.get_linear_size() % 8 == 0,
                    "[GPU] ", primitive_name, ": f4e2m1 output size must be a multiple of 8 elements "
                    "(32-bit atomic write granularity), but got: ",
                    output_layout.get_linear_size());
}

/*
Base class for all GPU implementation of specified primitive type.
For example, all gpu convolution implementations should derive from typed_primitive_impl_ocl<convolution>.
*/
template <class PType>
struct typed_primitive_impl_ocl : public typed_primitive_impl<PType> {
    kernel_selector::kernel_data _kernel_data;
    std::vector<kernel::ptr> _kernels;

    mutable KernelDumpInfo kernel_dump_info;
    mutable kernel_arguments_data _args_scratch;

    static constexpr size_t kOclDispatchCacheCapacity = 8;
    struct PerKernelSnap {
        work_group_sizes workGroups;
        arguments_desc arguments;
        scalars_desc scalars;
        local_memory_args_desc local_memory_args;
        bool skip_execution = false;
    };
    struct OclDispatchCacheEntry {
        std::vector<layout> input_layouts;
        std::vector<layout> output_layouts;
        std::vector<tensor> input_offsets;
        bool indexed_inputs = false;
        std::vector<PerKernelSnap> kernels_snap;
        std::vector<kernel_selector::InternalBuffer> internal_buffers;
        kernel_selector::Datatype internal_buffer_dt = kernel_selector::Datatype::UNSUPPORTED;
        bool needs_sub_kernels_sync = true;
        std::vector<int32_t> shape_info_words;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    std::array<OclDispatchCacheEntry, kOclDispatchCacheCapacity> _dispatch_lru{};
    uint64_t _dispatch_lru_clock = 0;

    void clear_dispatch_lru() {
        for (auto& entry : _dispatch_lru) {
            entry = OclDispatchCacheEntry{};
        }
        _dispatch_lru_clock = 0;
    }

    typed_primitive_impl_ocl() : _kernel_data({}), _kernels({}) {}

    typed_primitive_impl_ocl(const typed_primitive_impl_ocl<PType>& other)
    : typed_primitive_impl<PType>(other._weights_reorder_params, other._kernel_name, other._is_dynamic)
    , _kernel_data(other._kernel_data)
    , _kernels({}) {
        _kernels.reserve(other._kernels.size());
        for (size_t k = 0; k < other._kernels.size(); ++k) {
            _kernels.emplace_back(other._kernels[k]->clone(other.can_share_kernels));
        }
        this->can_reuse_memory = _kernel_data.can_reuse_memory;
        this->can_share_kernels = other.can_share_kernels;
        this->m_manager = other.m_manager;
    }

    typed_primitive_impl_ocl(const kernel_selector::kernel_data& kd)
        : typed_primitive_impl<PType>(create_weights_reorder_params(kd.weightsReorderParams), kd.kernelName),
          _kernel_data(kd) {
        this->can_reuse_memory = _kernel_data.can_reuse_memory;
    }

    bool is_cpu() const override { return false; }

    // Cache blob format:
    //     [ kernel_selector::kernel_data ]
    //     [ kernel_ids ]
    void save(BinaryOutputBuffer& ob) const override {
        primitive_impl::save(ob);
        ob << make_data(&_kernel_data.internalBufferDataType, sizeof(kernel_selector::Datatype));
        ob << _kernel_data.internalBuffers;
        ob << _kernel_data.kernels;
        ob << _kernel_data.kernelName;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_impl::load(ib);
        clear_dispatch_lru();
        ib >> make_data(&_kernel_data.internalBufferDataType, sizeof(kernel_selector::Datatype));
        ib >> _kernel_data.internalBuffers;
        ib >> _kernel_data.kernels;
        ib >> _kernel_data.kernelName;
    }

    template<typename ImplType>
    static std::unique_ptr<primitive_impl> create(const typed_program_node<PType>& arg, const kernel_impl_params& impl_param) {
        // concat buffer fusing for dynamic shape is adaptively applied at runtime. So we need to build dynamic impl at build time.
        if (impl_param.can_be_optimized() &&
            ((!impl_param.is_type<concatenation>() &&
               !impl_param.is_type<crop>() &&
               !impl_param.runtime_skippable()) || !impl_param.is_dynamic())) {
            return std::make_unique<ImplType>(kernel_selector::kernel_data{});
        }
        auto kernel_params = ImplType::get_kernel_params(ImplType::static_canonicalize_shapes(impl_param));
        kernel_params.is_shape_agnostic = impl_param.is_dynamic();
        kernel_params.set_dynamic_shape_offsets();
        auto& kernel_selector = ImplType::kernel_selector_t::Instance();
        auto best_kernel = kernel_selector.get_best_kernel(kernel_params);

        return std::make_unique<ImplType>(best_kernel);
    }

    void update(primitive_inst& inst, const kernel_impl_params& impl_params) override {
        if (impl_params.memory_deps.empty() && !inst.has_non_constant_weights_flag()) {
            const bool use_dynamic_deps = inst.can_use_dynamic_dep_layouts(impl_params.input_layouts);
            for (size_t slot_idx = 0; slot_idx < kOclDispatchCacheCapacity; ++slot_idx) {
                auto& entry = _dispatch_lru[slot_idx];
                if (!entry.valid || entry.indexed_inputs != use_dynamic_deps || entry.kernels_snap.size() != _kernel_data.kernels.size()) {
                    continue;
                }
                const bool inputs_match = use_dynamic_deps
                                              ? fast_indexed_layouts_equal(entry.input_layouts, impl_params.input_layouts, inst.get_dynamic_dep_indices())
                                              : fast_layouts_equal(entry.input_layouts, impl_params.input_layouts);
                if (!inputs_match || !fast_layouts_equal(entry.output_layouts, impl_params.output_layouts) ||
                    entry.input_offsets != impl_params.input_offsets) {
                    continue;
                }

                entry.lru_tick = ++_dispatch_lru_clock;
                if (!entry.internal_buffers.empty() || !_kernel_data.internalBuffers.empty()) {
                    _kernel_data.internalBuffers = entry.internal_buffers;
                }
                _kernel_data.internalBufferDataType = entry.internal_buffer_dt;
                _kernel_data.needs_sub_kernels_sync = entry.needs_sub_kernels_sync;
                for (size_t kernel_idx = 0; kernel_idx < _kernel_data.kernels.size(); ++kernel_idx) {
                    auto& kernel_data = _kernel_data.kernels[kernel_idx];
                    const auto& snapshot = entry.kernels_snap[kernel_idx];
                    kernel_data.params.workGroups = snapshot.workGroups;
                    if (kernel_data.params.arguments != snapshot.arguments) {
                        kernel_data.params.arguments = snapshot.arguments;
                    }
                    if (!snapshot.scalars.empty() || !kernel_data.params.scalars.empty()) {
                        kernel_data.params.scalars = snapshot.scalars;
                    }
                    if (!snapshot.local_memory_args.empty() || !kernel_data.params.local_memory_args.empty()) {
                        kernel_data.params.local_memory_args = snapshot.local_memory_args;
                    }
                    kernel_data.skip_execution = snapshot.skip_execution;
                }
                inst.apply_cached_shape_info(entry.shape_info_words);
                return;
            }

            auto new_impl_params = this->canonicalize_shapes(impl_params);
            update_dispatch_data(new_impl_params);
            inst.update_shape_info_tensor(new_impl_params);

            size_t target_slot = 0;
            uint64_t min_tick = UINT64_MAX;
            for (size_t slot_idx = 0; slot_idx < kOclDispatchCacheCapacity; ++slot_idx) {
                if (!_dispatch_lru[slot_idx].valid) {
                    target_slot = slot_idx;
                    break;
                }
                if (_dispatch_lru[slot_idx].lru_tick < min_tick) {
                    min_tick = _dispatch_lru[slot_idx].lru_tick;
                    target_slot = slot_idx;
                }
            }

            auto& entry = _dispatch_lru[target_slot];
            entry.valid = true;
            entry.indexed_inputs = use_dynamic_deps;
            if (use_dynamic_deps) {
                const auto& dynamic_indices = inst.get_dynamic_dep_indices();
                entry.input_layouts.resize(dynamic_indices.size());
                for (size_t idx = 0; idx < dynamic_indices.size(); ++idx) {
                    entry.input_layouts[idx] = impl_params.input_layouts[dynamic_indices[idx]];
                }
            } else {
                entry.input_layouts = impl_params.input_layouts;
            }
            entry.output_layouts = impl_params.output_layouts;
            entry.input_offsets = impl_params.input_offsets;
            entry.internal_buffers = _kernel_data.internalBuffers;
            entry.internal_buffer_dt = _kernel_data.internalBufferDataType;
            entry.needs_sub_kernels_sync = _kernel_data.needs_sub_kernels_sync;
            entry.kernels_snap.resize(_kernel_data.kernels.size());
            for (size_t kernel_idx = 0; kernel_idx < _kernel_data.kernels.size(); ++kernel_idx) {
                const auto& kernel_data = _kernel_data.kernels[kernel_idx];
                entry.kernels_snap[kernel_idx] = PerKernelSnap{kernel_data.params.workGroups,
                                                               kernel_data.params.arguments,
                                                               kernel_data.params.scalars,
                                                               kernel_data.params.local_memory_args,
                                                               kernel_data.skip_execution};
            }
            entry.shape_info_words = inst.last_written_shape_info();
            entry.lru_tick = ++_dispatch_lru_clock;
            return;
        }

        auto new_impl_params = this->canonicalize_shapes(impl_params);
        update_dispatch_data(new_impl_params);
        inst.update_shape_info_tensor(new_impl_params);
    }

protected:
    static void reset_arguments_data(kernel_arguments_data& args) {
        args.inputs.clear();
        args.intermediates.clear();
        args.outputs.clear();
        args.fused_op_inputs.clear();
        args.weights.reset();
        args.recurrent.reset();
        args.hidden.reset();
        args.cell.reset();
        args.bias.reset();
        args.weights_zero_points.reset();
        args.activations_zero_points.reset();
        args.compensation.reset();
        args.lookup_table.reset();
        args.scale_table.reset();
        args.slope.reset();
        args.shape_info.reset();
        args.scalars = nullptr;
        args.local_memory_args = nullptr;
    }

    void fill_base_arguments(const typed_primitive_inst<PType>& instance, kernel_arguments_data& args) const {
        reset_arguments_data(args);
        const size_t input_count = instance.inputs_memory_count();
        args.inputs.reserve(input_count);
        for (size_t input_idx = 0; input_idx < input_count; ++input_idx) {
            args.inputs.push_back(instance.input_memory_ptr(input_idx));
        }
        if (instance.has_fused_primitives()) {
            const size_t fused_count = instance.get_fused_mem_count();
            args.fused_op_inputs.reserve(fused_count);
            for (size_t fused_idx = 0; fused_idx < fused_count; ++fused_idx) {
                args.fused_op_inputs.push_back(instance.fused_memory(fused_idx));
            }
        }
        const size_t output_count = instance.outputs_memory_count();
        args.outputs.reserve(output_count);
        for (size_t output_idx = 0; output_idx < output_count; ++output_idx) {
            args.outputs.push_back(instance.output_memory_ptr(output_idx));
        }
        args.shape_info = instance.shape_info_memory_ptr();
    }

    virtual bool fill_arguments_inplace(const typed_primitive_inst<PType>& instance, kernel_arguments_data& args) const {
        if constexpr (uses_base_ocl_arguments_v<PType>) {
            fill_base_arguments(instance, args);
            return true;
        }
        return false;
    }

    virtual kernel_arguments_data get_arguments(const typed_primitive_inst<PType>& instance) const {
        kernel_arguments_data args;
        fill_base_arguments(instance, args);
        return args;
    }

    void init_kernels(const kernels_cache& kernels_cache, const kernel_impl_params& params) override {
        if (is_cpu()) {
            return;
        }
        _kernels.clear();
        if (!_kernel_data.kernels.empty()) {
            auto compiled_kernels = kernels_cache.get_kernels(params);
            _kernels.insert(_kernels.begin(), compiled_kernels.begin(), compiled_kernels.end());
            kernel_dump_info.set_batch_hash(std::to_string(kernels_cache.get_kernel_batch_hash(params)));
        }
        this->can_share_kernels = kernels_cache.get_kernels_reuse();
    }

    void init_by_cached_kernels(const kernels_cache& kernels_cache, std::vector<std::string>& cached_kernel_ids) override {
        if (is_cpu()) {
            return;
        }
        _kernels.clear();

        _kernels.reserve(cached_kernel_ids.size());
        for (size_t k = 0; k < cached_kernel_ids.size(); ++k) {
            _kernels.emplace_back(kernels_cache.get_kernel_from_cached_kernels(cached_kernel_ids[k]));
        }
        this->can_share_kernels = kernels_cache.get_kernels_reuse();
    }

    std::vector<std::string> get_cached_kernel_ids(const kernels_cache& kernels_cache) override {
        return {kernels_cache.get_cached_kernel_ids(_kernels)};
    }

    template<typename ImplType, typename KernelParamsType>
    static std::unique_ptr<primitive_impl> make_deep_copy(const ImplType& impl_ocl) {
        auto prim_impl = std::make_unique<ImplType>(impl_ocl);
        KernelParamsType* params_ptr = dynamic_cast<KernelParamsType*>((*prim_impl)._kernel_data.params.get());
        if (params_ptr != nullptr) {
            (*prim_impl)._kernel_data.params = std::make_unique<KernelParamsType>(*params_ptr);
        }
        return prim_impl;
    }

    std::vector<kernel::ptr> get_kernels() const override {
        return _kernels;
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& /*unused*/) const override {
        if (_kernel_data.internalBuffers.empty()) {
            return {};
        }

        std::vector<BufferDescriptor> internal_buffers;
        auto dtype = from_data_type(_kernel_data.internalBufferDataType);
        const auto bpp = data_type_traits::size_of(dtype);
        for (const auto& buffer : _kernel_data.internalBuffers) {
            internal_buffers.emplace_back(buffer.byte_count / bpp, dtype, buffer.lockable);
        }
        return internal_buffers;
    }

    void set_arguments_impl(typed_primitive_inst<PType>& instance) override {
        if (instance.can_be_optimized() || is_cpu()) {
            return;
        }

        OPENVINO_ASSERT(_kernels.size() == _kernel_data.kernels.size(), "[GPU] Mismatch between compiled kernels count and expected kernels data\n",
                                                                        "[GPU] Compiled kernels count: ", _kernels.size(), "\n",
                                                                        "[GPU] KernelData count: ", _kernel_data.kernels.size(), "\n",
                                                                        "[GPU] Likely some issue with empty tensor handling happened");

        stream& stream = instance.get_network().get_stream();
        bool args_prepared = false;
        kernel_arguments_data fallback_args;
        kernel_arguments_data* active_args = nullptr;
        for (size_t kernel_idx = 0; kernel_idx < _kernel_data.kernels.size(); ++kernel_idx) {
            if (_kernel_data.kernels[kernel_idx].skip_execution) {
                continue;
            }
            if (!args_prepared) {
                if (fill_arguments_inplace(instance, _args_scratch)) {
                    active_args = &_args_scratch;
                } else {
                    fallback_args = get_arguments(instance);
                    active_args = &fallback_args;
                }
                const auto& intermediates = instance.get_intermediates_memories();
                active_args->intermediates.insert(active_args->intermediates.end(), intermediates.begin(), intermediates.end());
                args_prepared = true;
            }
            active_args->scalars = &_kernel_data.kernels[kernel_idx].params.scalars;
            active_args->local_memory_args = &_kernel_data.kernels[kernel_idx].params.local_memory_args;
            stream.set_arguments(*_kernels[kernel_idx], _kernel_data.kernels[kernel_idx].params, *active_args);
        }
        // The kernels hold the bindings. A reference kept here would keep a buffer alive after the instance releases it.
        release_memory_references(_args_scratch);
    }

    // Drops all memory references and keeps the vector capacity
    static void release_memory_references(kernel_arguments_data& args) {
        args.inputs.clear();
        args.intermediates.clear();
        args.outputs.clear();
        args.fused_op_inputs.clear();
        for (auto* memory : {&args.weights, &args.recurrent, &args.hidden, &args.cell, &args.bias, &args.weights_zero_points,
                             &args.activations_zero_points, &args.compensation, &args.lookup_table, &args.scale_table, &args.slope,
                             &args.shape_info}) {
            memory->reset();
        }
    }

    void set_arguments_impl(typed_primitive_inst<PType>& instance, kernel_arguments_data& args) override {
        if (instance.can_be_optimized()) {
            return;
        }

        stream& stream = instance.get_network().get_stream();

        for (size_t k = 0; k < _kernels.size(); ++k) {
            if (_kernel_data.kernels[k].skip_execution) {
                continue;
            }

            stream.set_arguments(*_kernels[k], _kernel_data.kernels[k].params, args);
        }
    }

    event::ptr execute_impl(const std::vector<event::ptr>& events,
                            typed_primitive_inst<PType>& instance) override {
        stream& stream = instance.get_network().get_stream();
        kernel_dump_info.clear_entries();
        if (instance.can_be_optimized()) {
            return stream.aggregate_events(events, events.size() > 1, instance.is_output());
        }
        static const kernel_arguments_data empty_args{};
        std::vector<event::ptr> tmp_events(events);
        std::vector<event::ptr> all_events;
        OPENVINO_ASSERT(_kernels.size() == _kernel_data.kernels.size(), "[GPU] Mismatch between compiled kernels count and expected kernels data\n",
                                                                        "[GPU] Compiled kernels count: ", _kernels.size(), "\n",
                                                                        "[GPU] KernelData count: ", _kernel_data.kernels.size(), "\n",
                                                                        "[GPU] Likely some issue with empty tensor handling happened");
        for (size_t kd_idx = 0; kd_idx < _kernel_data.kernels.size(); ++kd_idx) {
            if (_kernel_data.kernels[kd_idx].skip_execution) {
                continue;
            }
            // If any user of the prim's users is CPU implementation or network's output, set prim as a output event (event won't be nullptr)
            bool needs_completion_event = instance.needs_completion_event();

            auto& params = _kernel_data.kernels[kd_idx].params;
            const auto& gws = params.workGroups.global;
            const auto& lws = params.workGroups.local;

            GPU_DEBUG_TRACE_DETAIL << "Enqueue kernel " << kd_idx << ": gws=[" << gws[0] << ", " << gws[1] << ", " << gws[2] << "] "
                                   << "lws=[" << lws[0] << ", " << lws[1] << ", " << lws[2] << "]"
                                   << (needs_completion_event ? " has_completion_event=true" : "") << std::endl;

            auto ev = stream.enqueue_kernel(*_kernels[kd_idx], params, empty_args, tmp_events, needs_completion_event);
            if (_kernel_data.needs_sub_kernels_sync) {
                tmp_events = {ev};
            }
            all_events.push_back(ev);

            kernel_dump_info.add_entry_point(_kernels[kd_idx]->get_id());
        }

        if ((all_events.empty()) && (!tmp_events.empty())) {
            return stream.aggregate_events(tmp_events);
        }

        bool group_events = (all_events.size() > 1);
        return stream.aggregate_events(all_events, group_events);
    }

    std::vector<std::shared_ptr<cldnn::kernel_string>> get_kernels_source() override {
        std::vector<std::shared_ptr<cldnn::kernel_string>> kernel_strings;
        for (size_t i = 0; i < _kernel_data.kernels.size(); ++i) {
            kernel_strings.push_back(_kernel_data.kernels[i].code.kernelString);
        }
        return kernel_strings;
    }

    void reset_kernels_source() override {
        for (size_t i = 0; i < _kernel_data.kernels.size(); ++i) {
            _kernel_data.kernels[i].code.kernelString.reset();
        }
    }

    void set_kernels(cldnn::kernels_cache::compiled_kernels kernels) override {
        if (is_cpu()) {
            return;
        }
        OPENVINO_ASSERT(kernels.size() == 1, "Only the kernels of the single primitive should be allowed.");
        auto& kernel_vec = kernels.begin()->second;
        _kernels.clear();
        _kernels.resize(kernel_vec.size());
        for (auto& k : kernel_vec) {
            auto sub_kernel_idx = k.second;
            _kernels[sub_kernel_idx] = k.first;
        }
    }

    // Regardless of the model's dynamism, the compile time graph will rely on the skip_execution mechanism to determine which kernels will be executed
    // The runtime graph relies on the actual execution of the kernel in execute_impl(..)
    KernelDumpInfo get_kernels_dump_info(const cldnn::kernel_impl_params& impl_params) const override {
        if (kernel_dump_info.has_entries()) {
            return kernel_dump_info;
        }

        for (size_t i = 0; i < _kernel_data.kernels.size(); ++i) {
            if (_kernel_data.kernels[i].skip_execution) {
                continue;
            }

            if (_kernel_data.kernels[i].code.kernelString) {
                kernel_dump_info.add_entry_point(_kernel_data.kernels[i].code.kernelString->entry_point);
            } else if (i < _kernels.size() && _kernels[i]) {
                kernel_dump_info.add_entry_point(_kernels[i]->get_id());
            }
        }

        return kernel_dump_info;
    }

    virtual void update_dispatch_data(const kernel_impl_params& impl_params) {
        OPENVINO_ASSERT(this->_is_dynamic, "[GPU] update_dispatch_data() is called for static shape implementation ", this-> _kernel_name);
        OPENVINO_ASSERT(false, "[GPU] update_dispatch_data() is not implemented for dynamic implemenation ", this->_kernel_name);
    }
};

}  // namespace ocl
}  // namespace cldnn
