// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/primitives/external_op.hpp"
#include "external_op.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <set>

#include "external_op_inst.h"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "primitive_ocl_base.hpp"

namespace ov::intel_gpu::ocl {
namespace {

namespace gpu_ext = ov::intel_gpu::ext;

// State shared by the implementation and its stage generators.
struct ExternalContext {
    std::shared_ptr<const gpu_ext::IGpuKernelProvider> provider;
    std::string provider_id;
    std::string content_hash;
    gpu_ext::DeviceCaps caps;
    std::vector<uint32_t> host_read_inputs;
};
using ExternalContextPtr = std::shared_ptr<const ExternalContext>;

// Trivially destructible on purpose (owned through std::unique_ptr<ImplRuntimeParams>).
struct ExternalRtParams : public ImplRuntimeParams {
    const std::vector<gpu_ext::HostValue>* host_values = nullptr;
};

const std::vector<gpu_ext::HostValue> kNoHostValues;

gpu_ext::TensorDesc to_tensor_desc(const cldnn::layout& l) {
    const auto& ps = l.get_partial_shape();
    std::vector<int64_t> dims;
    dims.reserve(ps.size());
    for (const auto& d : ps) {
        dims.push_back(d.is_static() ? d.get_length() : -1);
    }
    return gpu_ext::TensorDesc{l.data_type, std::move(dims)};
}

gpu_ext::HostValue read_host_value(uint32_t idx, const memory::ptr& mem, stream& strm) {
    OPENVINO_ASSERT(mem != nullptr, "[GPU] external_op: host read input ", idx, " has no memory");
    const auto& l = mem->get_layout();
    gpu_ext::HostValue value;
    value.input_idx = idx;
    value.type = l.data_type;
    const size_t bytes = l.bytes_count();
    if (bytes > 0) {
        mem_lock<uint8_t, mem_lock_type::read> lock(mem, strm);
        value.bytes.assign(lock.data(), lock.data() + bytes);
    }
    return value;
}

gpu_ext::RuntimeView make_runtime_view(const RuntimeParams& params, const ExternalContext& ctx, const std::vector<gpu_ext::HostValue>* host_values) {
    const auto desc = params.typed_desc<external_op>();
    gpu_ext::RuntimeView view;
    view.provider_id = ctx.provider_id;
    view.attrs = desc->attrs;
    for (const auto& l : params.input_layouts) {
        view.inputs.push_back(to_tensor_desc(l));
    }
    for (const auto& l : params.output_layouts) {
        view.outputs.push_back(to_tensor_desc(l));
    }
    view.device = ctx.caps;
    if (host_values) {
        view.host_inputs = *host_values;
    } else {
        for (auto idx : ctx.host_read_inputs) {
            auto it = params.memory_deps.find(idx);
            if (it != params.memory_deps.end()) {
                view.host_inputs.push_back(read_host_value(idx, it->second, params.get_stream()));
            }
        }
    }
    return view;
}

std::string sanitize(const std::string& s) {
    std::string r = s;
    std::replace_if(
        r.begin(),
        r.end(),
        [](char c) {
            return !std::isalnum(static_cast<unsigned char>(c));
        },
        '_');
    return r;
}

ArgumentDescriptor::Types to_arg_type(gpu_ext::ArgKind kind) {
    switch (kind) {
    case gpu_ext::ArgKind::INPUT:
    case gpu_ext::ArgKind::INOUT:  // written in place by the kernel, but bound like any other input
        return ArgumentDescriptor::Types::INPUT;
    case gpu_ext::ArgKind::OUTPUT:
        return ArgumentDescriptor::Types::OUTPUT;
    case gpu_ext::ArgKind::INTERNAL:
        return ArgumentDescriptor::Types::INTERNAL_BUFFER;
    case gpu_ext::ArgKind::SCALAR:
        return ArgumentDescriptor::Types::SCALAR;
    }
    OPENVINO_THROW("[GPU] external_op: unknown argument kind");
}

ScalarDescriptor to_scalar(const gpu_ext::Scalar& s) {
    ScalarDescriptor d{};
    switch (s.type) {
    case gpu_ext::Scalar::Type::i32:
        d.t = ScalarDescriptor::Types::INT32;
        d.v.s32 = s.v.i32;
        break;
    case gpu_ext::Scalar::Type::u32:
        d.t = ScalarDescriptor::Types::UINT32;
        d.v.u32 = s.v.u32;
        break;
    case gpu_ext::Scalar::Type::f32:
        d.t = ScalarDescriptor::Types::FLOAT32;
        d.v.f32 = s.v.f32;
        break;
    case gpu_ext::Scalar::Type::i64:
        d.t = ScalarDescriptor::Types::INT64;
        d.v.s64 = s.v.i64;
        break;
    case gpu_ext::Scalar::Type::u64:
        d.t = ScalarDescriptor::Types::UINT64;
        d.v.u64 = s.v.u64;
        break;
    default:
        OPENVINO_THROW("[GPU] external_op: unknown scalar type");
    }
    return d;
}

class ExternalStageGenerator : public KernelGeneratorBase {
public:
    ExternalStageGenerator(ExternalContextPtr ctx, uint32_t stage_idx, std::optional<gpu_ext::StageSpec> spec)
        : m_ctx(std::move(ctx)),
          m_stage_idx(stage_idx),
          m_spec(std::move(spec)) {}

    [[nodiscard]] KernelData get_kernel_data(const RuntimeParams& params) const override {
        OPENVINO_ASSERT(m_spec.has_value(), "[GPU] external_op: stage specification is not available");
        const auto& spec = *m_spec;
        OPENVINO_ASSERT(spec.language == gpu_ext::KernelLanguage::OCL || spec.language == gpu_ext::KernelLanguage::CM,
                        "[GPU] external_op ",
                        m_ctx->provider_id,
                        ": stage '",
                        spec.name,
                        "' uses an unsupported kernel language ",
                        static_cast<uint32_t>(spec.language));
        const bool is_cm = spec.language == gpu_ext::KernelLanguage::CM;

        const std::string entry_point = "ext_" + sanitize(m_ctx->provider_id) + "_" + sanitize(spec.name) + "_s" + std::to_string(m_stage_idx) + "_" +
                                        std::to_string(params.hash()) + (params.is_dynamic() ? "__sa" : "");

        std::string code;
        code += "\n// Runtime extension kernel: " + m_ctx->provider_id + " stage " + spec.name + "\n";
        code += "#define KERNEL_NAME " + entry_point + "\n";
        for (const auto& [name, value] : spec.defines) {
            code += "#define " + name + " " + value + "\n";
        }
        code += spec.source;
        code += "\n";
        for (const auto& define : spec.defines) {
            code += "#undef " + define.first + "\n";
        }
        code += "#undef KERNEL_NAME\n";

        KernelData kd;
        kd.code = std::make_shared<KernelString>();
        kd.code->language = is_cm ? KernelLanguage::CM : KernelLanguage::OCLC_V2;
        kd.code->entry_point = entry_point;
        kd.code->jit = "";
        kd.code->undefs = "";
        kd.code->options = spec.build_options;
        // The plugin is the single source of truth for the CM front-end switch: providers do not have to pass it.
        if (is_cm && kd.code->options.find("-cmc") == std::string::npos) {
            kd.code->options += " -cmc";
        }
        // Extension sources may define helper functions with arbitrary names: compile each stage as a separate program
        kd.code->batch_compilation = false;
        kd.code->has_microkernels = false;
        kd.code->str = std::move(code);

        for (const auto& arg : spec.args) {
            kd.params.arguments.push_back({to_arg_type(arg.kind), arg.index});
        }
        kd.params.layerID = params.desc->id;
        kd.update_dispatch_data_func = get_dispatch_data_func();
        kd.need_args_update = true;
        kd.need_dispatch_data_update = true;
        return kd;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[ctx = m_ctx, stage_idx = m_stage_idx](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            const auto* rt = static_cast<ExternalRtParams*>(rt_params);
            const auto view = make_runtime_view(params, *ctx, rt ? rt->host_values : nullptr);

            gpu_ext::DispatchSpec ds;
            ctx->provider->dispatch(stage_idx, view, ds);

            for (size_t i = 0; i < 3; i++) {
                OPENVINO_ASSERT(ds.lws[i] != 0 && ds.gws[i] % ds.lws[i] == 0,
                                "[GPU] external_op ",
                                ctx->provider_id,
                                " stage ",
                                stage_idx,
                                ": global work size must be a multiple of the local work size");
            }
            auto& wgs = kd.params.workGroups;
            wgs.global = {ds.gws[0], ds.gws[1], ds.gws[2]};
            wgs.local = {ds.lws[0], ds.lws[1], ds.lws[2]};

            kd.params.scalars.clear();
            for (const auto& s : ds.scalars) {
                kd.params.scalars.push_back(to_scalar(s));
            }
        }};
    }

private:
    ExternalContextPtr m_ctx;
    uint32_t m_stage_idx;
    std::optional<gpu_ext::StageSpec> m_spec;
};

ExternalContextPtr make_context(const RuntimeParams& params, std::shared_ptr<const gpu_ext::IGpuKernelProvider> provider) {
    auto ctx = std::make_shared<ExternalContext>();
    ctx->provider = std::move(provider);
    ctx->provider_id = cldnn::derive_provider_id(params.typed_desc<external_op>()->op_type());
    ctx->content_hash = ctx->provider->content_hash();
    ctx->caps = external_op_inst::get_device_caps(params);
    ctx->host_read_inputs = params.typed_desc<external_op>()->host_read_inputs;
    return ctx;
}

class ExternalImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::ExternalImpl)

    ExternalImpl() : PrimitiveImplOCL(ExternalOpImpl::get_type_info_static()) {}

    ExternalImpl(ExternalContextPtr ctx, const std::vector<gpu_ext::StageSpec>& specs, const RuntimeParams& params) : ExternalImpl() {
        m_ctx = std::move(ctx);
        for (uint32_t i = 0; i < specs.size(); i++) {
            m_stage_holders.push_back(make_stage<ExternalStageGenerator>(m_ctx, i, specs[i]));
        }
        // Errors are propagated (unlike add_stage) so that broken extension kernels are reported explicitly
        for (size_t i = 0; i < _stages.size(); i++) {
            _stages[i]->kd = _stages[i]->codegen->get_kernel_data(params);
            _order.push_back(i);
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        auto copy = std::make_unique<ExternalImpl>();
        copy->init_stages(m_ctx, _stages.size());
        copy->_order = _order;
        copy->m_manager = m_manager;
        copy->can_reuse_memory = can_reuse_memory;
        copy->can_share_kernels = can_share_kernels;
        copy->_weights_reorder_params = _weights_reorder_params;
        copy->_kernel_name = _kernel_name;
        copy->_is_dynamic = _is_dynamic;
        for (size_t i = 0; i < _stages.size(); i++) {
            copy->_stages[i]->kd = _stages[i]->kd;
            if (_stages[i]->kernel) {
                copy->_stages[i]->kernel = _stages[i]->kernel->clone();
            }
        }
        return copy;
    }

    void save(cldnn::BinaryOutputBuffer& ob) const override {
        ob << m_ctx->content_hash;
        ob << _stages.size();
        PrimitiveImplOCL::save(ob);
    }

    void load(cldnn::BinaryInputBuffer& ib) override {
        std::string content_hash;
        size_t n_stages = 0;
        ib >> content_hash;
        ib >> n_stages;

        const auto* params = static_cast<const kernel_impl_params*>(ib.getKernelImplParams());
        OPENVINO_ASSERT(params != nullptr, "[GPU] external_op: kernel impl params are not available on import");
        auto provider = external_op_inst::get_provider(*params);
        OPENVINO_ASSERT(provider->content_hash() == content_hash,
                        "[GPU] external_op: kernel provider ",
                        cldnn::derive_provider_id(params->typed_desc<external_op>()->op_type()),
                        " changed since the model was exported (content hash mismatch)");

        init_stages(make_context(*params, std::move(provider)), n_stages);
        PrimitiveImplOCL::load(ib);
    }

    std::vector<cldnn::BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (params.is_dynamic()) {
            return {};
        }
        // Internal buffer sizes must depend on shapes only (see IGpuKernelProvider::internal_buffers): host values are
        // not read here, which avoids an extra device -> host transfer before every execution.
        auto view = make_runtime_view(params, *m_ctx, &kNoHostValues);
        std::vector<cldnn::BufferDescriptor> descs;
        for (const auto& b : m_ctx->provider->internal_buffers(view)) {
            descs.emplace_back(std::max<size_t>(b.elements, 1), b.type);
        }
        return descs;
    }

    void update_rt_params(const cldnn::primitive_inst& instance) override {
        // The graph optimizer must keep every input and output dense: fail instead of computing with a wrong layout.
        const auto& impl_params = *instance.get_impl_params();
        for (const auto& l : impl_params.input_layouts) {
            OPENVINO_ASSERT(cldnn::external_op_inst::check_dense(l),
                            "[GPU] external_op ",
                            m_ctx->provider_id,
                            ": non-dense input is not supported: ",
                            l.to_string());
        }
        for (const auto& l : impl_params.output_layouts) {
            OPENVINO_ASSERT(cldnn::external_op_inst::check_dense(l),
                            "[GPU] external_op ",
                            m_ctx->provider_id,
                            ": non-dense output is not supported: ",
                            l.to_string());
        }

        // update_stages_flags() overwrites the flags of every stage, but a stage skipped by execution_order() has not
        // consumed its pending updates yet (execute_stage() clears them): keep them until the stage actually runs.
        std::vector<std::pair<bool, bool>> pending;
        pending.reserve(_stages.size());
        for (const auto* stage : _stages) {
            pending.emplace_back(stage->kd.need_args_update, stage->kd.need_dispatch_data_update);
        }
        update_stages_flags(instance);
        for (size_t i = 0; i < _stages.size(); i++) {
            _stages[i]->kd.need_args_update |= pending[i].first;
            _stages[i]->kd.need_dispatch_data_update |= pending[i].second;
        }

        if (!m_ctx->host_read_inputs.empty()) {
            const auto& params = *instance.get_impl_params();
            auto& strm = instance.get_network().get_stream();
            m_host_values.clear();
            for (auto idx : m_ctx->host_read_inputs) {
                auto it = params.memory_deps.find(idx);
                if (it != params.memory_deps.end()) {
                    m_host_values.push_back(read_host_value(idx, it->second, strm));
                } else {
                    const auto mem = instance.dep_memory_ptr(idx);
                    // Locking usm_device memory performs a blocking copy which, on an in-order queue, waits for the
                    // producers. Other allocations are mapped directly, so the producer must be waited for explicitly:
                    // on an out-of-order queue only for the event of this input (no event means no pending work); on an
                    // in-order queue there are no per-dependency events, so enqueue_marker({}) plus wait_for_events() is
                    // the explicit wait point: the marker completes after everything already submitted to that queue,
                    // which covers this input's producer (as primitive_inst does for shape infer deps).
                    const bool in_order = strm.get_queue_type() == QueueTypes::in_order;
                    const bool blocking_copy = mem && mem->get_allocation_type() == allocation_type::usm_device && in_order;
                    if (!blocking_copy) {
                        if (in_order) {
                            strm.wait_for_events({strm.enqueue_marker({})});
                        } else if (const auto& producer_event = instance.dependencies().at(idx).first->get_impl_params()->out_event) {
                            strm.wait_for_events({producer_event});
                        }
                    }
                    m_host_values.push_back(read_host_value(idx, mem, strm));
                }
            }
            if (!m_rt_params) {
                m_rt_params = std::make_unique<ExternalRtParams>();
            }
            static_cast<ExternalRtParams*>(m_rt_params.get())->host_values = &m_host_values;
        }

        for (auto* stage : _stages) {
            // Host values are readable in dispatch() only: a provider that reads inputs on the host gets its dispatch
            // parameters recomputed on every execution, not only when the shapes change.
            if (!m_ctx->host_read_inputs.empty()) {
                stage->kd.need_dispatch_data_update = true;
            }
            // Scalars are bound together with the other arguments
            if (stage->kd.need_dispatch_data_update) {
                stage->kd.need_args_update = true;
            }
        }
    }

    std::vector<size_t> get_stages_execution_order(const cldnn::kernel_impl_params& params) const override {
        if (params.is_dynamic()) {
            return _order;
        }
        const auto* rt = static_cast<const ExternalRtParams*>(m_rt_params.get());
        const auto view = make_runtime_view(params, *m_ctx, rt ? rt->host_values : nullptr);
        // Before the first execution (e.g. kernels dump info at compile time) values of non-constant host-read inputs
        // are not available: providers are only called with all host_read_inputs() present.
        if (view.host_inputs.size() != m_ctx->host_read_inputs.size()) {
            return _order;
        }
        const auto order = m_ctx->provider->execution_order(view, _stages.size());
        OPENVINO_ASSERT(!order.empty(), "[GPU] external_op ", m_ctx->provider_id, ": execution order must contain at least one stage");
        std::vector<size_t> result;
        result.reserve(order.size());
        for (auto idx : order) {
            OPENVINO_ASSERT(std::find(_order.begin(), _order.end(), idx) != _order.end(),
                            "[GPU] external_op ",
                            m_ctx->provider_id,
                            ": invalid stage index ",
                            idx,
                            " in execution order");
            result.push_back(idx);
        }
        return result;
    }

private:
    void init_stages(ExternalContextPtr ctx, size_t n_stages) {
        m_ctx = std::move(ctx);
        for (uint32_t i = 0; i < n_stages; i++) {
            m_stage_holders.push_back(make_stage<ExternalStageGenerator>(m_ctx, i, std::nullopt));
        }
    }

    ExternalContextPtr m_ctx;
    std::vector<Stage::Ptr> m_stage_holders;
    std::vector<gpu_ext::HostValue> m_host_values;
};

}  // namespace

bool ExternalOpImpl::validate_impl(const program_node& node) const {
    if (!node.is_type<external_op>() || node.has_fused_primitives()) {
        return false;
    }
    for (const auto& l : node.get_input_layouts()) {
        if (!cldnn::external_op_inst::check_dense(l)) {
            return false;
        }
    }
    for (size_t i = 0; i < node.get_outputs_count(); i++) {
        if (!cldnn::external_op_inst::check_dense(node.get_output_layout(i))) {
            return false;
        }
    }
    const auto params = node.get_kernel_impl_params();
    auto provider = external_op_inst::get_provider(*params);
    return provider->validate(external_op_inst::make_node_view(*params));
}

std::unique_ptr<primitive_impl> ExternalOpImpl::create_impl(const program_node& node, const RuntimeParams& params) const {
    OPENVINO_ASSERT(node.is_type<external_op>());
    auto provider = external_op_inst::get_provider(params);
    auto ctx = make_context(params, provider);
    const auto specs = provider->make_stages(external_op_inst::make_node_view(params));
    OPENVINO_ASSERT(!specs.empty(), "[GPU] external_op ", ctx->provider_id, ": provider returned no stages");
    std::set<std::string> stage_names;
    for (const auto& spec : specs) {
        OPENVINO_ASSERT(!spec.name.empty() && stage_names.insert(spec.name).second,
                        "[GPU] external_op ",
                        ctx->provider_id,
                        ": stage names must be non-empty and unique, got '",
                        spec.name,
                        "'");
    }
    for (const auto& spec : specs) {
        OPENVINO_ASSERT(spec.language != gpu_ext::KernelLanguage::CM || (ctx->caps.use_cm && ctx->caps.cm_jit_supported),
                        "[GPU] external_op ",
                        ctx->provider_id,
                        ": stage '",
                        spec.name,
                        "' uses KernelLanguage::CM, but CM is not available on this device (use_cm=",
                        ctx->caps.use_cm,
                        ", cm_jit_supported=",
                        ctx->caps.cm_jit_supported,
                        ")");
    }
    // The in-place writes are only routed to the caller for the inputs declared by inout_inputs() (the declaration is
    // fixed at compilation, the bindings are created here): an undeclared binding would write a buffer nobody reads.
    const auto inout_inputs = params.typed_desc<external_op>()->inout_inputs;
    for (const auto& spec : specs) {
        for (const auto& arg : spec.args) {
            if (arg.kind != gpu_ext::ArgKind::INOUT) {
                continue;
            }
            OPENVINO_ASSERT(std::find(inout_inputs.begin(), inout_inputs.end(), arg.index) != inout_inputs.end(),
                            "[GPU] external_op ",
                            ctx->provider_id,
                            ": stage '",
                            spec.name,
                            "' binds input ",
                            arg.index,
                            " as ArgKind::INOUT, but IGpuKernelProvider::inout_inputs() does not declare it: the in-place "
                            "write would not reach the caller's buffer");
        }
    }
    return std::make_unique<ExternalImpl>(std::move(ctx), specs, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::external_op)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::ExternalImpl)
