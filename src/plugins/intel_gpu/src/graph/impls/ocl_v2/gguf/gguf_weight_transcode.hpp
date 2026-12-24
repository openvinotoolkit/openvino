#pragma once

#include <string>
#include <vector>

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "openvino/core/type/element_type_info.hpp"
#include "../utils/kernels_db.hpp"

namespace ov::intel_gpu::ocl {

class GgufFp16TranscodeKernel {
public:
    GgufFp16TranscodeKernel(cldnn::engine& engine, element::Type type, bool shuffled = false)
        : m_type(type), m_shuffled(shuffled) {
        OPENVINO_ASSERT(engine.runtime_type() == cldnn::runtime_types::ocl && engine.get_device_info().supports_fp16,
                        "GGUF FP16 transcode requires an FP16 OpenCL device");
        const char* format = type == element::ggufq4k ? "GGUF_Q4_K"
                             : type == element::ggufq5k ? "GGUF_Q5_K"
                             : type == element::ggufq6k ? "GGUF_Q6_K"
                             : type == element::ggufq80 ? "GGUF_Q8_0"
                                                        : nullptr;
        OPENVINO_ASSERT(format, "Unsupported GGUF FP16 transcode weight type: ", type);
        const auto source = SourcesDB::get_kernel_template("gguf_weight_transcode");
        const auto options = std::string("-cl-std=CL1.2 -D") + format +
                             " -DGGUF_BLOCK_ELEMS=" + std::to_string(element::gguf_block_elem_count(type)) +
                             " -DGGUF_BLOCK_BYTES=" + std::to_string(element::gguf_block_byte_size(type)) +
                             (m_shuffled ? " -DGGUF_SHUFFLED" : "");
        std::vector<cldnn::kernel::ptr> kernels;
        engine.create_kernel_builder()->build_kernels(source.data(), source.size(), cldnn::KernelFormat::SOURCE, options, kernels);
        OPENVINO_ASSERT(kernels.size() == 1, "Expected one GGUF FP16 transcode kernel");
        m_kernel = kernels.front();
    }

    cldnn::event::ptr enqueue(cldnn::stream& stream,
                              const cldnn::memory::ptr& packed_weights,
                              const cldnn::memory::ptr& weights,
                              const std::vector<cldnn::event::ptr>& deps) {
        OPENVINO_ASSERT(packed_weights && weights, "Missing GGUF transcode buffers");
        const auto& layout = packed_weights->get_layout();
        OPENVINO_ASSERT(layout.is_static() && layout.get_partial_shape().rank() == 2 && !layout.data_padding &&
                            layout.format == cldnn::format::bfyx && layout.data_type == m_type,
                        "GGUF FP16 transcode requires contiguous weights of the compiled type");
        const auto shape = layout.get_shape();
        const auto block_elems = m_shuffled ? 256 : element::gguf_block_elem_count(m_type);
        OPENVINO_ASSERT(shape[0] > 0 && shape[1] > 0 && shape[1] % block_elems == 0 && (!m_shuffled || shape[0] % 16 == 0),
                        "GGUF FP16 transcode requires complete blocks");
        OPENVINO_ASSERT((weights->get_layout() == cldnn::layout{shape, element::f16, cldnn::format::bfyx}),
                        "GGUF FP16 transcode requires a matching contiguous FP16 output");

        const auto blocks_per_row = shape[1] / block_elems;
        const auto blocks = shape[0] * blocks_per_row;
        cldnn::kernel_arguments_desc descriptor;
        descriptor.workGroups.global = {blocks, 1, 1};
        descriptor.workGroups.local = {1, 1, 1};
        descriptor.arguments = {{cldnn::argument_desc::Types::INPUT, 0}, {cldnn::argument_desc::Types::OUTPUT, 0}};
        cldnn::kernel_arguments_data arguments;
        arguments.inputs = {packed_weights};
        arguments.outputs = {weights};
        if (m_shuffled) {
            cldnn::scalar_desc columns{};
            columns.t = cldnn::scalar_desc::Types::UINT64;
            columns.v.u64 = blocks_per_row;
            descriptor.arguments.push_back({cldnn::argument_desc::Types::SCALAR, 0});
            descriptor.scalars.push_back(columns);
            arguments.scalars = &descriptor.scalars;
        }
        stream.set_arguments(*m_kernel, descriptor, arguments);
        return stream.enqueue_kernel(*m_kernel, descriptor, arguments, deps, true);
    }

private:
    element::Type m_type;
    bool m_shuffled;
    cldnn::kernel::ptr m_kernel;
};

}  // namespace ov::intel_gpu::ocl