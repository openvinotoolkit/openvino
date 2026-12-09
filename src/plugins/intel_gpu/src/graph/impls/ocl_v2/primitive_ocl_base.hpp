// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "common_utils/kernel_generator_base.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/helpers.hpp"
#include "intel_gpu/graph/serialization/set_serializer.hpp"
#include "intel_gpu/graph/serialization/string_serializer.hpp"
#include "intel_gpu/graph/serialization/vector_serializer.hpp"
#include "openvino/core/except.hpp"
#include "primitive_inst.h"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {

class Stage {
public:
    using Ptr = std::unique_ptr<Stage>;
    struct BoundMemEntry {
        std::weak_ptr<cldnn::MemoryTracker> tracker;
        const void* raw_ptr = nullptr;
    };
    struct BoundMemSignature {
        uint32_t net_id = 0;
        const cldnn::primitive_inst* inst_ptr = nullptr;
        std::weak_ptr<cldnn::MemoryTracker> weights_tracker;
        const void* weights_raw_ptr = nullptr;
        bool has_reordered_weights = false;
        std::vector<BoundMemEntry> entries;
        bool initialized = false;
    };

    explicit Stage(std::shared_ptr<KernelGeneratorBase>&& ptr) : codegen(std::move(ptr)) {}
    std::shared_ptr<KernelGeneratorBase> codegen;
    KernelData kd{};
    Kernel::ptr kernel = nullptr;
    bool dispatch_data_initialized = false;
    mutable int8_t uses_shape_info_cached = -1;
    mutable BoundMemSignature bound_sig{};

    void reset_bound_signature() const {
        bound_sig.initialized = false;
        bound_sig.entries.clear();
        bound_sig.weights_tracker.reset();
        bound_sig.weights_raw_ptr = nullptr;
        bound_sig.has_reordered_weights = false;
        uses_shape_info_cached = -1;
    }
};

// Base class for all GPU implementation of specified primitive type.
// For example, all gpu convolution implementations should derive from primitive_impl_ocl<convolution>.
// Derived classes are supposed to define Stage-s as members of the class
// and ensure that default constructor initializes all of them to automatically set-up update_dispatch_data_func
// for each stage on primitive load from the cache.
// Stage registration doesn't mean that it's actually compiled and exectued - it's mainly a holder for stage-related objects.
// In order to activate a stage, add_stage method must be called explicitly for each stage required to execute a particular set
// of parameters. Note: if execute() method is not overriden, then stages are executed in the order of activation (not order of construction)
struct PrimitiveImplOCL : public cldnn::primitive_impl {
    std::vector<Stage*> _stages;
    std::vector<size_t> _order;
    std::unique_ptr<ImplRuntimeParams> m_rt_params = nullptr;

    // a pair of batch program hash and kernel entry hash of each ocl impl.
    mutable cldnn::KernelDumpInfo kernel_dump_info;
    mutable cldnn::kernel_arguments_data _args_scratch;

    static constexpr size_t kDynamicDispatchCacheCapacity = 8;
    struct StageDispatchSnap {
        WorkGroupSizes workGroups;
        Scalars scalars;
        cldnn::local_memory_args_desc local_memory_args;
    };
    struct DynamicDispatchCacheEntry {
        std::vector<cldnn::layout> input_layouts;
        std::vector<cldnn::layout> output_layouts;
        std::vector<cldnn::tensor> input_offsets;
        bool indexed_inputs = false;
        std::vector<int32_t> shape_info_words;
        bool has_shape_info = false;
        std::vector<StageDispatchSnap> stages_snap;
        std::vector<uint8_t> stage_snap_valid;
        uint64_t lru_tick = 0;
        bool valid = false;
    };
    mutable std::array<DynamicDispatchCacheEntry, kDynamicDispatchCacheCapacity> _dyn_dispatch_lru{};
    mutable uint64_t _dyn_dispatch_lru_clock = 0;
    mutable int32_t _active_dyn_dispatch_slot = -1;

    void clear_dyn_dispatch_lru() const {
        for (auto& entry : _dyn_dispatch_lru) {
            entry = DynamicDispatchCacheEntry{};
        }
        _dyn_dispatch_lru_clock = 0;
        _active_dyn_dispatch_slot = -1;
    }

    bool matches_dyn_dispatch_entry(const DynamicDispatchCacheEntry& entry,
                                    const cldnn::primitive_inst& inst,
                                    const RuntimeParams& impl_params,
                                    bool use_dyn_deps) const {
        if (!entry.valid || entry.indexed_inputs != use_dyn_deps) {
            return false;
        }
        const bool inputs_match =
            use_dyn_deps ? cldnn::fast_indexed_layouts_equal(entry.input_layouts, impl_params.input_layouts, inst.get_dynamic_dep_indices())
                         : cldnn::fast_layouts_equal(entry.input_layouts, impl_params.input_layouts);
        return inputs_match &&
               cldnn::fast_layouts_equal(entry.output_layouts, impl_params.output_layouts) &&
               entry.input_offsets == impl_params.input_offsets;
    }

    size_t get_or_create_dyn_dispatch_slot(const cldnn::primitive_inst& inst, const RuntimeParams& impl_params) const {
        const bool use_dyn_deps = inst.can_use_dynamic_dep_layouts(impl_params.input_layouts);
        if (_active_dyn_dispatch_slot >= 0 &&
            matches_dyn_dispatch_entry(_dyn_dispatch_lru[static_cast<size_t>(_active_dyn_dispatch_slot)], inst, impl_params, use_dyn_deps)) {
            auto& active_entry = _dyn_dispatch_lru[static_cast<size_t>(_active_dyn_dispatch_slot)];
            active_entry.lru_tick = ++_dyn_dispatch_lru_clock;
            return static_cast<size_t>(_active_dyn_dispatch_slot);
        }

        for (size_t s = 0; s < kDynamicDispatchCacheCapacity; ++s) {
            if (matches_dyn_dispatch_entry(_dyn_dispatch_lru[s], inst, impl_params, use_dyn_deps)) {
                _dyn_dispatch_lru[s].lru_tick = ++_dyn_dispatch_lru_clock;
                _active_dyn_dispatch_slot = static_cast<int32_t>(s);
                return s;
            }
        }

        size_t target_slot = 0;
        uint64_t min_tick = UINT64_MAX;
        for (size_t s = 0; s < kDynamicDispatchCacheCapacity; ++s) {
            if (!_dyn_dispatch_lru[s].valid) {
                target_slot = s;
                break;
            }
            if (_dyn_dispatch_lru[s].lru_tick < min_tick) {
                min_tick = _dyn_dispatch_lru[s].lru_tick;
                target_slot = s;
            }
        }

        auto& entry = _dyn_dispatch_lru[target_slot];
        entry.valid = true;
        entry.indexed_inputs = use_dyn_deps;
        if (use_dyn_deps) {
            const auto& dyn_indices = inst.get_dynamic_dep_indices();
            entry.input_layouts.resize(dyn_indices.size());
            for (size_t k = 0; k < dyn_indices.size(); ++k) {
                entry.input_layouts[k] = impl_params.input_layouts[dyn_indices[k]];
            }
        } else {
            entry.input_layouts = impl_params.input_layouts;
        }
        entry.output_layouts = impl_params.output_layouts;
        entry.input_offsets = impl_params.input_offsets;
        entry.shape_info_words.clear();
        entry.has_shape_info = false;
        entry.stages_snap.resize(_stages.size());
        entry.stage_snap_valid.assign(_stages.size(), 0);
        entry.lru_tick = ++_dyn_dispatch_lru_clock;
        _active_dyn_dispatch_slot = static_cast<int32_t>(target_slot);
        return target_slot;
    }

    template <typename CodeGenType, typename... Args>
    Stage::Ptr make_stage(Args&&... args) {
        auto stage = std::make_unique<Stage>(std::make_shared<CodeGenType>(std::forward<Args>(args)...));
        _stages.push_back(stage.get());
        return stage;
    }

    void add_stage(Stage::Ptr& stage, const RuntimeParams& params) {
        for (size_t i = 0; i < _stages.size(); i++) {
            if (stage.get() == _stages[i]) {
                try {
                    stage->kd = stage->codegen->get_kernel_data(params);
                    stage->reset_bound_signature();
                    _order.push_back(i);
                } catch (const std::exception& e) {
                    GPU_DEBUG_TRACE_DETAIL << "Failed to get kernel data for stage: " << e.what() << "\n";
                }
                break;
            }
        }
    }

    template <typename ImplType>
    static std::unique_ptr<ImplType> make_deep_copy(const ImplType* impl) {
        auto copy = std::make_unique<ImplType>();  // Use default c-tor to initialize stages
        copy->_order = impl->_order;
        copy->m_rt_params = nullptr;  // don't copy RT params
        copy->m_manager = impl->m_manager;
        copy->can_reuse_memory = impl->can_reuse_memory;
        copy->can_share_kernels = impl->can_share_kernels;
        copy->_weights_reorder_params = impl->_weights_reorder_params;
        copy->_kernel_name = impl->_kernel_name;
        copy->_is_dynamic = impl->_is_dynamic;

        for (size_t i = 0; i < copy->_stages.size(); i++) {
            copy->_stages[i]->kd = impl->_stages[i]->kd;
            copy->_stages[i]->dispatch_data_initialized = impl->_stages[i]->dispatch_data_initialized;
            if (impl->_stages[i]->kernel) {
                copy->_stages[i]->kernel = impl->_stages[i]->kernel->clone();
            }
        }

        return copy;
    }

    PrimitiveImplOCL() = default;
    PrimitiveImplOCL(PrimitiveImplOCL&&) = delete;
    PrimitiveImplOCL& operator=(PrimitiveImplOCL&&) = delete;

    // Copy should be done by make_deep_copy method
    PrimitiveImplOCL(const PrimitiveImplOCL& other) = delete;
    PrimitiveImplOCL& operator=(const PrimitiveImplOCL&) = delete;

    explicit PrimitiveImplOCL(const std::string& impl_name) : primitive_impl(nullptr, impl_name) {}
    ~PrimitiveImplOCL() override = default;

    [[nodiscard]] bool is_cpu() const override {
        return false;
    }

    void save(cldnn::BinaryOutputBuffer& ob) const override {
        primitive_impl::save(ob);
        ob << _order;
        for (const auto& i : _order) {
            ob << _stages[i]->kd;
        }
    }

    void load(cldnn::BinaryInputBuffer& ib) override {
        primitive_impl::load(ib);
        ib >> _order;
        for (auto* stage : _stages) {
            stage->dispatch_data_initialized = false;
            stage->reset_bound_signature();
        }
        clear_dyn_dispatch_lru();
        for (const auto& i : _order) {
            ib >> _stages[i]->kd;
            _stages[i]->kd.update_dispatch_data_func = _stages[i]->codegen->get_dispatch_data_func();
        }
    }

    void update(cldnn::primitive_inst& inst, const RuntimeParams& impl_params) override {
        if (is_dynamic() && m_rt_params == nullptr && impl_params.memory_deps.empty()) {
            const size_t slot = get_or_create_dyn_dispatch_slot(inst, impl_params);
            auto& entry = _dyn_dispatch_lru[slot];
            if (entry.has_shape_info) {
                inst.apply_cached_shape_info(entry.shape_info_words);
                return;
            }
            inst.update_shape_info_tensor(impl_params);
            entry.shape_info_words = inst.last_written_shape_info();
            entry.has_shape_info = true;
            return;
        }
        _active_dyn_dispatch_slot = -1;
        inst.update_shape_info_tensor(impl_params);
    }

    std::vector<cldnn::BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        return {};
    }

    void init_kernels(const cldnn::kernels_cache& kernels_cache, const RuntimeParams& params) override {
        auto compiled_kernels = kernels_cache.get_kernels(params);
        kernel_dump_info.set_batch_hash(std::to_string(kernels_cache.get_kernel_batch_hash(params)));
        for (size_t i = 0; i < _order.size(); i++) {
            _stages[_order[i]]->kernel = compiled_kernels[i];
            _stages[_order[i]]->reset_bound_signature();
        }
    }

    void init_by_cached_kernels(const cldnn::kernels_cache& kernels_cache, std::vector<std::string>& cached_kernel_ids) override {
        OPENVINO_ASSERT(cached_kernel_ids.size() == _order.size());
        for (size_t i = 0; i < cached_kernel_ids.size(); ++i) {
            _stages[_order[i]]->kernel = kernels_cache.get_kernel_from_cached_kernels(cached_kernel_ids[i]);
            _stages[_order[i]]->reset_bound_signature();
        }
        this->can_share_kernels = kernels_cache.get_kernels_reuse();
    }

    std::vector<std::string> get_cached_kernel_ids(const cldnn::kernels_cache& kernels_cache) override {
        std::vector<Kernel::ptr> kernels;
        for (const auto& i : _order) {
            kernels.push_back(_stages[i]->kernel);
            OPENVINO_ASSERT(kernels.back() != nullptr);
        }
        return {kernels_cache.get_cached_kernel_ids(kernels)};
    }

    std::vector<Kernel::ptr> get_kernels() const override {
        std::vector<Kernel::ptr> kernels;
        for (size_t i = 0; i < _order.size(); i++) {
            kernels.push_back(_stages[_order[i]]->kernel);
        }
        return kernels;
    }

    static void reset_arguments_data(cldnn::kernel_arguments_data& args) {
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

    virtual void fill_arguments(const cldnn::primitive_inst& instance, cldnn::kernel_arguments_data& args) const {
        reset_arguments_data(args);

        const size_t n_in = instance.inputs_memory_count();
        args.inputs.reserve(n_in);
        for (size_t i = 0; i < n_in; i++) {
            args.inputs.push_back(instance.input_memory_ptr(i));
        }

        if (instance.has_fused_primitives()) {
            const size_t count = instance.get_fused_mem_count();
            args.fused_op_inputs.reserve(count);
            for (size_t i = 0; i < count; i++) {
                args.fused_op_inputs.push_back(instance.fused_memory(i));
            }
        }

        const size_t n_out = instance.outputs_memory_count();
        args.outputs.reserve(n_out);
        for (size_t i = 0; i < n_out; i++) {
            args.outputs.push_back(instance.output_memory_ptr(i));
        }

        args.shape_info = instance.shape_info_memory_ptr();

        const auto& intermediates = instance.get_intermediates_memories();
        args.intermediates.assign(intermediates.begin(), intermediates.end());
    }

    [[nodiscard]] virtual cldnn::kernel_arguments_data get_arguments(const cldnn::primitive_inst& instance) const {
        cldnn::kernel_arguments_data args;
        fill_arguments(instance, args);
        return args;
    }

    void set_arguments(cldnn::primitive_inst& instance) override {}
    void set_arguments(cldnn::primitive_inst& instance, cldnn::kernel_arguments_data& args) override {}

    [[nodiscard]] bool has_stage(const Stage::Ptr& stage) const {
        for (size_t i = 0; i < _stages.size(); i++) {
            if (_stages[i] == stage.get()) {
                return std::find(_order.begin(), _order.end(), i) != _order.end();
            }
        }

        return false;
    }

    void update_stages_flags(const cldnn::primitive_inst& instance) {
        const auto current_flags = instance.get_impl_params()->flags.to_ulong();
        constexpr size_t mask_args = (1 << cldnn::ExecutionFlags::ARG_UPDATE_REQUIRED) | (1 << cldnn::ExecutionFlags::IMPL_CHANGED);
        // A cached static impl taking over for an unchanged shape (IMPL_CHANGED without SHAPE_CHANGED) has never run its
        // dispatch data function, so its dispatch data and scalars must be refreshed as well.
        constexpr size_t mask_dispatch = (1 << cldnn::ExecutionFlags::SHAPE_CHANGED) | (1 << cldnn::ExecutionFlags::IMPL_CHANGED);
        for (auto& stage : _stages) {
            stage->kd.need_args_update = (current_flags & mask_args) != 0;
            stage->kd.need_dispatch_data_update = (current_flags & mask_dispatch) != 0;
        }
    }

    virtual void update_rt_params(const cldnn::primitive_inst& instance) {
        update_stages_flags(instance);
    }

    cldnn::event::ptr execute_stage(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance, Stage::Ptr& stage) const {
        return execute_stage(events, instance, *stage);
    }

    cldnn::event::ptr execute_stage(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance, Stage& stage) const {
        cldnn::stream& stream = instance.get_network().get_stream();
        // If any user of the desc's users is CPU implementation or network's output, set desc as a output event (event
        // won't be nullptr)
        bool needs_completion_event = instance.needs_completion_event();

        auto& kd = stage.kd;
        auto& params = kd.params;
        bool did_update_dispatch_data = false;

        if (kd.need_dispatch_data_update) {
            const auto& impl_params = *instance.get_impl_params();
            if (!is_dynamic() && m_rt_params == nullptr && impl_params.memory_deps.empty()) {
                if (!stage.dispatch_data_initialized) {
                    kd.update_dispatch_data_func(impl_params, kd, m_rt_params.get());
                    stage.dispatch_data_initialized = true;
                    did_update_dispatch_data = true;
                }
                kd.need_dispatch_data_update = false;
            } else if (is_dynamic() && m_rt_params == nullptr && impl_params.memory_deps.empty()) {
                size_t stage_idx = _stages.size();
                for (size_t i = 0; i < _stages.size(); ++i) {
                    if (_stages[i] == &stage) {
                        stage_idx = i;
                        break;
                    }
                }
                if (stage_idx < _stages.size()) {
                    const size_t slot = get_or_create_dyn_dispatch_slot(instance, impl_params);
                    auto& entry = _dyn_dispatch_lru[slot];
                    if (entry.stages_snap.size() != _stages.size()) {
                        entry.stages_snap.resize(_stages.size());
                        entry.stage_snap_valid.assign(_stages.size(), 0);
                    }
                    if (entry.stage_snap_valid[stage_idx]) {
                        const auto& snap = entry.stages_snap[stage_idx];
                        params.workGroups = snap.workGroups;
                        if (!snap.scalars.empty() || !params.scalars.empty()) {
                            params.scalars = snap.scalars;
                        }
                        if (!snap.local_memory_args.empty() || !params.local_memory_args.empty()) {
                            params.local_memory_args = snap.local_memory_args;
                        }
                        if (!snap.scalars.empty() || !snap.local_memory_args.empty()) {
                            kd.need_args_update = true;
                            did_update_dispatch_data = true;
                        }
                        kd.need_dispatch_data_update = false;
                    } else {
                        kd.update_dispatch_data_func(impl_params, kd, m_rt_params.get());
                        kd.need_dispatch_data_update = false;
                        did_update_dispatch_data = true;
                        entry.stages_snap[stage_idx] = StageDispatchSnap{params.workGroups, params.scalars, params.local_memory_args};
                        entry.stage_snap_valid[stage_idx] = 1;
                    }
                } else {
                    kd.update_dispatch_data_func(impl_params, kd, m_rt_params.get());
                    kd.need_dispatch_data_update = false;
                    did_update_dispatch_data = true;
                }
            } else {
                kd.update_dispatch_data_func(impl_params, kd, m_rt_params.get());
                kd.need_dispatch_data_update = false;
                did_update_dispatch_data = true;
            }
        }

        if (kd.need_args_update) {
            const bool can_use_static_arg_sig =
                !is_dynamic() &&
                m_rt_params == nullptr &&
                !did_update_dispatch_data &&
                stage.dispatch_data_initialized &&
                !this->can_share_kernels &&
                !instance.use_shared_kernels() &&
                !instance.has_non_constant_weights_flag() &&
                stream.get_recorder() == nullptr;

            auto stage_uses_shape_info = [&]() -> bool {
                if (stage.uses_shape_info_cached < 0) {
                    bool uses = false;
                    for (const auto& arg_d : params.arguments) {
                        if (arg_d.t == cldnn::argument_desc::Types::SHAPE_INFO) {
                            uses = true;
                            break;
                        }
                    }
                    stage.uses_shape_info_cached = uses ? 1 : 0;
                }
                return stage.uses_shape_info_cached != 0;
            };

            auto same_usm_mem = [](const Stage::BoundMemEntry& e, const cldnn::memory* m) -> bool {
                if (m == nullptr) {
                    return false;
                }
                const void* ptr = m->buffer_ptr();
                if (ptr == nullptr || ptr != e.raw_ptr) {
                    return false;
                }
                const auto& tr = m->get_mem_tracker();
                return tr != nullptr && !e.tracker.owner_before(tr) && !tr.owner_before(e.tracker);
            };

            bool sig_matched = false;
            if (can_use_static_arg_sig && stage.bound_sig.initialized &&
                stage.bound_sig.net_id == instance.get_network_id() &&
                stage.bound_sig.inst_ptr == &instance &&
                instance.matches_reordered_weights_sig(stage.bound_sig.has_reordered_weights,
                                                       stage.bound_sig.weights_tracker,
                                                       stage.bound_sig.weights_raw_ptr)) {
                const bool check_shape_info = stage_uses_shape_info();
                const auto& dyn_deps = instance.get_dynamic_dep_indices();
                const auto& inters = instance.get_intermediates_memories();
                const size_t n_out = instance.outputs_memory_count();
                const size_t expected_cnt = dyn_deps.size() + n_out + inters.size() + (check_shape_info ? 1 : 0);
                if (stage.bound_sig.entries.size() == expected_cnt) {
                    sig_matched = true;
                    size_t pos = 0;
                    for (size_t k = 0; k < dyn_deps.size(); ++k) {
                        if (!same_usm_mem(stage.bound_sig.entries[pos++], instance.dep_memory_raw(dyn_deps[k]))) {
                            sig_matched = false;
                            break;
                        }
                    }
                    for (size_t i = 0; sig_matched && i < n_out; ++i) {
                        if (!same_usm_mem(stage.bound_sig.entries[pos++], instance.output_memory_raw(i))) {
                            sig_matched = false;
                        }
                    }
                    for (size_t i = 0; sig_matched && i < inters.size(); ++i) {
                        if (!same_usm_mem(stage.bound_sig.entries[pos++], inters[i].get())) {
                            sig_matched = false;
                        }
                    }
                    if (sig_matched && check_shape_info) {
                        if (!same_usm_mem(stage.bound_sig.entries[pos++], instance.shape_info_memory_ptr().get())) {
                            sig_matched = false;
                        }
                    }
                }
            }

            if (sig_matched) {
                kd.need_args_update = false;
            } else {
                fill_arguments(instance, _args_scratch);
                _args_scratch.scalars = &params.scalars;
                _args_scratch.local_memory_args = &params.local_memory_args;

                GPU_DEBUG_TRACE_DETAIL << "\nExecute stage = " << stage.kernel->get_id() << '\n';
                GPU_DEBUG_TRACE_DETAIL << "Configured kernel arguments:" << params.arguments.size() << '\n';
                for (size_t i = 0; i < params.arguments.size(); i++) {
                    GPU_DEBUG_TRACE_DETAIL << "\t" << i << ": type = " << static_cast<size_t>(params.arguments[i].t) << ", index = " << params.arguments[i].index
                                           << '\n';
                }
                GPU_DEBUG_TRACE_DETAIL << "Memory buffers:" << "shape_info=" << _args_scratch.shape_info << " " << "inputs=" << _args_scratch.inputs.size() << " "
                                       << "outputs=" << _args_scratch.outputs.size() << " " << "intermediates=" << _args_scratch.intermediates.size() << " "
                                       << "weights=" << _args_scratch.weights << " "
                                       << "scalars=" << (_args_scratch.scalars ? _args_scratch.scalars->size() : 0) << "\n";
                stream.set_arguments(*stage.kernel, params, _args_scratch);
                kd.need_args_update = false;

                if (can_use_static_arg_sig) {
                    auto record_usm_mem = [](Stage::BoundMemEntry& dst, const cldnn::memory* m) -> bool {
                        if (m == nullptr || m->buffer_ptr() == nullptr || m->get_mem_tracker() == nullptr) {
                            return false;
                        }
                        dst.tracker = m->get_mem_tracker();
                        dst.raw_ptr = m->buffer_ptr();
                        return true;
                    };
                    bool ok = instance.capture_reordered_weights_sig(stage.bound_sig.has_reordered_weights,
                                                                     stage.bound_sig.weights_tracker,
                                                                     stage.bound_sig.weights_raw_ptr);
                    if (ok) {
                        const bool check_shape_info = stage_uses_shape_info();
                        const auto& dyn_deps = instance.get_dynamic_dep_indices();
                        const auto& inters = instance.get_intermediates_memories();
                        const size_t n_out = instance.outputs_memory_count();
                        const size_t expected_cnt = dyn_deps.size() + n_out + inters.size() + (check_shape_info ? 1 : 0);
                        stage.bound_sig.entries.resize(expected_cnt);
                        size_t pos = 0;
                        for (size_t k = 0; ok && k < dyn_deps.size(); ++k) {
                            ok = record_usm_mem(stage.bound_sig.entries[pos++], instance.dep_memory_raw(dyn_deps[k]));
                        }
                        for (size_t i = 0; ok && i < n_out; ++i) {
                            ok = record_usm_mem(stage.bound_sig.entries[pos++], instance.output_memory_raw(i));
                        }
                        for (size_t i = 0; ok && i < inters.size(); ++i) {
                            ok = record_usm_mem(stage.bound_sig.entries[pos++], inters[i].get());
                        }
                        if (ok && check_shape_info) {
                            ok = record_usm_mem(stage.bound_sig.entries[pos++], instance.shape_info_memory_ptr().get());
                        }
                    }
                    stage.bound_sig.net_id = instance.get_network_id();
                    stage.bound_sig.inst_ptr = &instance;
                    stage.bound_sig.initialized = ok;
                } else {
                    stage.bound_sig.initialized = false;
                }
            }
        }

        const auto& gws = params.workGroups.global;
        const auto& lws = params.workGroups.local;

        GPU_DEBUG_TRACE_DETAIL << "Enqueue stage " << stage.kernel->get_id() << " : gws=[" << gws[0] << ", " << gws[1] << ", " << gws[2] << "] " << "lws=["
                               << lws[0] << ", " << lws[1] << ", " << lws[2] << "]" << (needs_completion_event ? " has_completion_event=true" : "") << '\n';

        kernel_dump_info.add_entry_point(stage.kernel->get_id());

        return stream.enqueue_kernel(*stage.kernel, params, {}, events, needs_completion_event);
    }

    virtual std::vector<size_t> get_stages_execution_order(const cldnn::kernel_impl_params& impl_params) const {
        return _order;
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        kernel_dump_info.clear_entries();

        cldnn::stream& stream = instance.get_network().get_stream();
        if (instance.can_be_optimized()) {
            return stream.aggregate_events(events, events.size() > 1, instance.is_output());
        }

        update_rt_params(instance);

        const auto& exec_stages = get_stages_execution_order(*instance.get_impl_params());

        if (exec_stages.size() == 1) {
            return execute_stage(events, instance, *_stages[exec_stages[0]]);
        }

        std::vector<cldnn::event::ptr> tmp_events(events);
        std::vector<cldnn::event::ptr> all_events;
        // Default impl just runs each stage in registration order
        for (const auto& stage_id : exec_stages) {
            tmp_events = {execute_stage(tmp_events, instance, *_stages[stage_id])};
            all_events.push_back(tmp_events[0]);
        }

        return stream.aggregate_events(all_events, true, instance.is_output());
    }

    std::vector<std::shared_ptr<cldnn::kernel_string>> get_kernels_source() override {
        std::vector<std::shared_ptr<cldnn::kernel_string>> kernel_strings;
        for (const auto& i : _order) {
            kernel_strings.push_back(_stages[i]->kd.code);
            OPENVINO_ASSERT(kernel_strings.back() != nullptr);
        }
        return kernel_strings;
    }

    void reset_kernels_source() override {
        for (auto& stage : _stages) {
            stage->kd.code.reset();
            stage->codegen.reset();
        }
    }

    void set_kernels(cldnn::kernels_cache::compiled_kernels kernels) override {
        OPENVINO_ASSERT(kernels.size() == 1, "Only the kernels of the single primitive should be allowed.");
        auto& kernel_vec = kernels.begin()->second;
        for (auto& [kernel, sub_kernel_idx] : kernel_vec) {
            // sub_kernel_idx is a LOCAL index (0..get_kernels_source().size()-1), i.e. a position
            // within the source list returned by get_kernels_source(), which iterates `_order` -
            // it is NOT a global `_stages` index. Multi-stage impls (any node whose add_stage()
            // calls registered more than one stage, or a single-stage node whose stage isn't at
            // _stages[0]) need
            // the same local->global translation init_kernels()/init_by_cached_kernels() already do
            // via `_order[i]`, otherwise this silently binds the compiled kernel to the wrong Stage
            // object (or leaves the real stage's kernel null) - a guaranteed crash on execute().
            _stages[_order[sub_kernel_idx]]->kernel = kernel;
        }
    }

    // The compile graph relies entirely on stages execution order, for a dynamic model it cannot be calculated and will contain all compiled kernels
    // As well as if complex logic is introduced for the impl execution without a corresponding overload of the get_stages_execution_order() method
    // The runtime graph relies on the actual execution of the kernel in execute_stage(..)
    cldnn::KernelDumpInfo get_kernels_dump_info(const cldnn::kernel_impl_params& impl_params) const override {
        if (kernel_dump_info.has_entries()) {
            return kernel_dump_info;
        }

        const auto& updated_order = !impl_params.is_dynamic() ? get_stages_execution_order(impl_params) : _order;

        for (size_t i = 0; i < updated_order.size(); ++i) {
            const auto& stage = _stages[updated_order[i]];

            if (stage->kd.code) {
                kernel_dump_info.add_entry_point(stage->kd.code->entry_point);
            } else if (stage->kernel) {
                kernel_dump_info.add_entry_point(stage->kernel->get_id());
            }
        }
        return kernel_dump_info;
    }
};

}  // namespace ov::intel_gpu::ocl
