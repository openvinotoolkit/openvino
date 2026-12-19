// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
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

/// The kernel arguments last set on a kernel object: lets a caller skip setting exactly the same arguments again.
/// The record does not hold the bound memory, so it never keeps a buffer alive; a recorded memory object or allocation is
/// trusted only while it is still alive, so one released and replaced by another at the same address never matches.
class BoundKernelArgs {
public:
    /// True when binding `data` by `descs` would set the same values on `kernel` as the recorded binding.
    [[nodiscard]] bool matches(const Kernel::ptr& kernel, const cldnn::arguments_desc& descs, const cldnn::kernel_arguments_data& data) const {
        if (m_kernel == nullptr || m_kernel != kernel || m_args.size() != descs.size()) {
            return false;
        }
        for (size_t i = 0; i < descs.size(); i++) {
            const auto& d = descs[i];
            const auto& bound = m_args[i];
            if (d.t != bound.desc.t || d.index != bound.desc.index) {
                return false;
            }
            Value v;
            if (!read(d, data, v) || v.value != bound.value || v.scalar_type != bound.scalar_type) {
                return false;
            }
            if (v.memory != nullptr && !same_binding(**v.memory, bound)) {
                return false;
            }
        }
        return true;
    }

    /// Records the binding of `data` by `descs` to `kernel`; a binding which can not be read (missing argument data) is not
    /// recorded, so it never matches.
    void record(const Kernel::ptr& kernel, const cldnn::arguments_desc& descs, const cldnn::kernel_arguments_data& data) {
        m_args.resize(descs.size());
        for (size_t i = 0; i < descs.size(); i++) {
            auto& arg = m_args[i];
            Value v;
            if (!read(descs[i], data, v)) {
                reset();
                return;
            }
            arg.desc = descs[i];
            arg.value = v.value;
            arg.scalar_type = v.scalar_type;
            arg.memory = nullptr;
            arg.memory_ref.reset();
            arg.tracker = nullptr;
            arg.tracker_ref.reset();
            arg.type = cldnn::allocation_type::unknown;
            arg.address = nullptr;
            if (v.memory != nullptr) {
                const auto& m = *v.memory;
                arg.memory = m.get();
                arg.memory_ref = m;
                // A USM buffer is bound by its address; views of the same allocation share its tracker. User memory has none.
                if (cldnn::memory_capabilities::is_usm_type(m->get_allocation_type())) {
                    if (auto tracker = m->get_mem_tracker()) {
                        arg.tracker = tracker.get();
                        arg.tracker_ref = tracker;
                        arg.type = m->get_allocation_type();
                        arg.address = m->buffer_ptr();
                    }
                }
            }
        }
        m_kernel = kernel;
    }

    void reset() {
        m_kernel.reset();
        m_args.clear();
    }

private:
    struct Arg {
        cldnn::argument_desc desc{};
        uint64_t value = 0;    ///< scalars: the value bits; local memory: the size
        int scalar_type = -1;  ///< scalars: cldnn::scalar_desc::Types (the same bits of another width are another value)
        // Buffer arguments: the memory object, and for a USM buffer of this engine also its allocation and address
        const cldnn::memory* memory = nullptr;
        std::weak_ptr<const cldnn::memory> memory_ref;
        const cldnn::MemoryTracker* tracker = nullptr;
        std::weak_ptr<cldnn::MemoryTracker> tracker_ref;
        cldnn::allocation_type type = cldnn::allocation_type::unknown;
        void* address = nullptr;
    };

    /// What set_arguments() binds for one argument: a buffer (`memory`), or a scalar / local memory size (`value`)
    struct Value {
        const cldnn::memory::cptr* memory = nullptr;
        uint64_t value = 0;
        int scalar_type = -1;
    };

    /// Whether binding `m` sets the same kernel argument as the recorded one: the same live memory object, or a view of the
    /// same live allocation at the same address. A network input is bound through a new view of its buffer on every inference
    /// (RemoteTensorImpl::get_memory()).
    static bool same_binding(const cldnn::memory& m, const Arg& bound) {
        if (&m == bound.memory && !bound.memory_ref.expired()) {
            return true;
        }
        if (bound.tracker == nullptr || bound.tracker_ref.expired() || m.get_allocation_type() != bound.type || m.buffer_ptr() != bound.address) {
            return false;
        }
        return m.get_mem_tracker().get() == bound.tracker;
    }

    /// The value set_arguments() binds for argument `d`; false if `data` does not provide it.
    static bool read(const cldnn::argument_desc& d, const cldnn::kernel_arguments_data& data, Value& v) {
        using Types = cldnn::argument_desc::Types;
        const auto from = [&](const std::vector<cldnn::memory::cptr>& vec) {
            v.memory = d.index < vec.size() && vec[d.index] != nullptr ? &vec[d.index] : nullptr;
            return v.memory != nullptr;
        };
        const auto single = [&](const cldnn::memory::cptr& m) {
            v.memory = m != nullptr ? &m : nullptr;
            return v.memory != nullptr;
        };
        switch (d.t) {
        case Types::INPUT:
            return from(data.inputs);
        case Types::INPUT_OF_FUSED_PRIMITIVE:
            return from(data.fused_op_inputs);
        case Types::INTERNAL_BUFFER:
            return from(data.intermediates);
        case Types::OUTPUT:
            return from(data.outputs);
        case Types::WEIGHTS:
            return single(data.weights);
        case Types::BIAS:
            return single(data.bias);
        case Types::WEIGHTS_ZERO_POINTS:
            return single(data.weights_zero_points);
        case Types::ACTIVATIONS_ZERO_POINTS:
            return single(data.activations_zero_points);
        case Types::COMPENSATION:
            return single(data.compensation);
        case Types::SCALE_TABLE:
            return single(data.scale_table);
        case Types::SLOPE:
            return single(data.slope);
        case Types::CELL:
            return single(data.cell);
        case Types::SHAPE_INFO:
            return single(data.shape_info);
        case Types::SCALAR: {
            if (data.scalars == nullptr || d.index >= data.scalars->size()) {
                return false;
            }
            const auto& s = (*data.scalars)[d.index];
            using S = cldnn::scalar_desc::Types;
            switch (s.t) {
            case S::UINT8:
                v.value = s.v.u8;
                break;
            case S::UINT16:
                v.value = s.v.u16;
                break;
            case S::UINT32:
                v.value = s.v.u32;
                break;
            case S::UINT64:
                v.value = s.v.u64;
                break;
            case S::INT8:
                v.value = static_cast<uint8_t>(s.v.s8);
                break;
            case S::INT16:
                v.value = static_cast<uint16_t>(s.v.s16);
                break;
            case S::INT32:
                v.value = static_cast<uint32_t>(s.v.s32);
                break;
            case S::INT64:
                v.value = static_cast<uint64_t>(s.v.s64);
                break;
            case S::FLOAT32: {
                uint32_t f = 0;
                std::memcpy(&f, &s.v.f32, sizeof(f));
                v.value = f;
                break;
            }
            case S::FLOAT64:
                std::memcpy(&v.value, &s.v.f64, sizeof(v.value));
                break;
            default:
                return false;
            }
            v.scalar_type = static_cast<int>(s.t);
            return true;
        }
        case Types::LOCAL_MEMORY_SIZE:
            if (data.local_memory_args == nullptr || d.index >= data.local_memory_args->size()) {
                return false;
            }
            v.value = (*data.local_memory_args)[d.index];
            return true;
        }
        return false;
    }

    Kernel::ptr m_kernel;
    std::vector<Arg> m_args;
};

class Stage {
public:
    using Ptr = std::unique_ptr<Stage>;
    explicit Stage(std::shared_ptr<KernelGeneratorBase>&& ptr) : codegen(std::move(ptr)) {}
    std::shared_ptr<KernelGeneratorBase> codegen;
    KernelData kd{};
    Kernel::ptr kernel = nullptr;
    /// What PrimitiveImplOCL::bind_arguments() last set on `kernel`
    BoundKernelArgs bound_args;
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
        for (const auto& i : _order) {
            ib >> _stages[i]->kd;
            _stages[i]->kd.update_dispatch_data_func = _stages[i]->codegen->get_dispatch_data_func();
        }
    }

    void update(cldnn::primitive_inst& inst, const RuntimeParams& impl_params) override {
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
        }
    }

    void init_by_cached_kernels(const cldnn::kernels_cache& kernels_cache, std::vector<std::string>& cached_kernel_ids) override {
        OPENVINO_ASSERT(cached_kernel_ids.size() == _order.size());
        for (size_t i = 0; i < cached_kernel_ids.size(); ++i) {
            _stages[_order[i]]->kernel = kernels_cache.get_kernel_from_cached_kernels(cached_kernel_ids[i]);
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

    [[nodiscard]] virtual cldnn::kernel_arguments_data get_arguments(const cldnn::primitive_inst& instance) const {
        cldnn::kernel_arguments_data args;

        args.inputs.reserve(instance.inputs_memory_count());
        for (size_t i = 0; i < instance.inputs_memory_count(); i++) {
            args.inputs.push_back(instance.input_memory_ptr(i));
        }

        if (instance.has_fused_primitives()) {
            size_t count = instance.get_fused_mem_count();
            args.fused_op_inputs.reserve(count);
            for (size_t i = 0; i < count; i++) {
                args.fused_op_inputs.push_back(instance.fused_memory(i));
            }
        }

        args.outputs.reserve(instance.outputs_memory_count());
        for (size_t i = 0; i < instance.outputs_memory_count(); i++) {
            args.outputs.push_back(instance.output_memory_ptr(i));
        }

        args.shape_info = instance.shape_info_memory_ptr();

        auto intermediates = instance.get_intermediates_memories();
        args.intermediates = {intermediates.begin(), intermediates.end()};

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

    /// Sets the kernel arguments of `stage`, unless exactly these are already set on its kernel: a primitive which reads a
    /// network input gets ARG_UPDATE_REQUIRED on every execution (primitive_inst::prepare_primitive()), mostly with the same
    /// buffers. A kernel shared with other primitives (kernels reuse) may have been bound by one of them in between, so it is
    /// always bound.
    void bind_arguments(cldnn::stream& stream, Stage& stage, const cldnn::kernel_arguments_desc& desc, const cldnn::kernel_arguments_data& args) const {
        if (!can_share_kernels && stage.bound_args.matches(stage.kernel, desc.arguments, args)) {
            return;
        }
        stage.bound_args.reset();
        stream.set_arguments(*stage.kernel, desc, args);
        if (!can_share_kernels) {
            stage.bound_args.record(stage.kernel, desc.arguments, args);
        }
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

        if (kd.need_dispatch_data_update) {
            kd.update_dispatch_data_func(*instance.get_impl_params(), kd, m_rt_params.get());
            kd.need_dispatch_data_update = false;
        }

        if (kd.need_args_update) {
            auto args = get_arguments(instance);
            args.scalars = &params.scalars;
            args.local_memory_args = &params.local_memory_args;

            GPU_DEBUG_TRACE_DETAIL << "\nExecute stage = " << stage.kernel->get_id() << '\n';
            GPU_DEBUG_TRACE_DETAIL << "Configured kernel arguments:" << params.arguments.size() << '\n';
            for (size_t i = 0; i < params.arguments.size(); i++) {
                GPU_DEBUG_TRACE_DETAIL << "\t" << i << ": type = " << static_cast<size_t>(params.arguments[i].t) << ", index = " << params.arguments[i].index
                                       << '\n';
            }
            GPU_DEBUG_TRACE_DETAIL << "Memory buffers:" << "shape_info=" << args.shape_info << " " << "inputs=" << args.inputs.size() << " "
                                   << "outputs=" << args.outputs.size() << " " << "intermediates=" << args.intermediates.size() << " "
                                   << "weights=" << args.weights << " " << "scalars=" << (args.scalars ? args.scalars->size() : 0) << "\n";
            bind_arguments(stream, stage, params, args);
            kd.need_args_update = false;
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
