#pragma once

#include <string>
#include <vector>

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "../utils/kernels_db.hpp"

namespace ov::intel_gpu::ocl {

class GgufActivationQuantizeKernel {
public:
    GgufActivationQuantizeKernel(cldnn::engine& engine, size_t width, size_t group_size)
        : m_width(width),
          m_group(group_size == 0 ? width : group_size),
          m_work_group(group_size == 0 ? 256 : 32) {
        OPENVINO_ASSERT(engine.runtime_type() == cldnn::runtime_types::ocl && engine.get_device_info().supports_fp16 &&
                            engine.get_device_info().max_work_group_size >= m_work_group,
                        "GGUF activation quantization requires an FP16 OpenCL device with sufficient work-group size");
        OPENVINO_ASSERT(m_width > 0 && m_group > 0 && m_width % m_group == 0,
                        "GGUF activation quantization requires complete groups");
        const auto source = SourcesDB::get_kernel_template("gguf_activation_quantize");
        const auto options = "-cl-std=CL1.2 -DGGUF_DQ_WIDTH=" + std::to_string(m_width) +
                             " -DGGUF_DQ_GROUP=" + std::to_string(m_group) +
                             " -DGGUF_DQ_WG=" + std::to_string(m_work_group);
        std::vector<cldnn::kernel::ptr> kernels;
        engine.create_kernel_builder()->build_kernels(source.data(), source.size(), cldnn::KernelFormat::SOURCE, options, kernels);
        OPENVINO_ASSERT(kernels.size() == 1, "Expected one GGUF activation quantization kernel");
        m_kernel = kernels.front();
    }

    cldnn::event::ptr enqueue(cldnn::stream& stream,
                              const cldnn::memory::ptr& input,
                              const cldnn::memory::ptr& quantized,
                              const cldnn::memory::ptr& scales,
                              const std::vector<cldnn::event::ptr>& deps) {
        OPENVINO_ASSERT(input && quantized && scales, "Missing GGUF activation quantization buffers");
        const auto& layout = input->get_layout();
        OPENVINO_ASSERT(layout.is_static() && layout.get_partial_shape().rank() == 2 && !layout.data_padding &&
                            layout.format == cldnn::format::bfyx && layout.data_type == element::f16,
                        "GGUF activation quantization requires a contiguous FP16 matrix");
        const auto shape = layout.get_shape();
        const auto groups = m_width / m_group;
        OPENVINO_ASSERT(shape[0] > 0 && shape[1] == m_width &&
                            quantized->get_layout() == cldnn::layout(shape, element::i8, cldnn::format::bfyx) &&
                            scales->get_layout() == cldnn::layout(Shape{shape[0], groups}, element::f16, cldnn::format::bfyx),
                        "GGUF activation quantization requires matching contiguous quant and scale outputs");
        cldnn::kernel_arguments_desc descriptor;
        descriptor.workGroups.global = {m_work_group * groups, shape[0], 1};
        descriptor.workGroups.local = {m_work_group, 1, 1};
        using Arg = cldnn::argument_desc::Types;
        descriptor.arguments = {{Arg::INPUT, 0}, {Arg::OUTPUT, 0}, {Arg::OUTPUT, 1}};
        cldnn::kernel_arguments_data arguments;
        arguments.inputs = {input};
        arguments.outputs = {quantized, scales};
        stream.set_arguments(*m_kernel, descriptor, arguments);
        return stream.enqueue_kernel(*m_kernel, descriptor, arguments, deps, true);
    }

private:
    size_t m_width;
    size_t m_group;
    size_t m_work_group;
    cldnn::kernel::ptr m_kernel;
};

}  // namespace ov::intel_gpu::ocl