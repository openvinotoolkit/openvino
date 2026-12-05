// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "lstm_seq_inst.h"
#include "openvino/op/util/rnn_cell_base.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

// LSTMSequence split into one input projection GEMM over all time steps and a recurrence kernel launched once per time step.
// Supports a single direction with the default activations and no clip, which is the form LSTMSequence keeps in the plugin.
// Used on Xe-LP, where oneDNN has no optimized GEMM for its LSTM since v3.14, for LSTMs with enough GEMM work per time step.
struct LSTMSeqOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::lstm_seq::opt")
    explicit LSTMSeqOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    static constexpr size_t subgroup_size = 8;
    // Multiply-adds of one time step, batch * 4 * hidden_size * (input_size + hidden_size), below which the launch per
    // time step makes this impl slower than oneDNN (measured on Xe-LP), so smaller LSTMs keep using oneDNN.
    static constexpr size_t min_macs_per_step = 128 * 1024;

    // Internal buffer with the gates x * W^T + B of all time steps in f32: [batch * seq_length, 4 * hidden_size].
    static BufferDescriptor get_gates_buffer_desc(size_t batch, size_t seq_length, size_t hidden_size) {
        return BufferDescriptor{batch * seq_length * 4 * hidden_size, ov::element::f32};
    }

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        OPENVINO_ASSERT(node.is_type<lstm_seq>(), "[GPU] lstm_seq opt: expects an lstm_seq node");
        const auto& desc = node.as<lstm_seq>().get_primitive();
        const auto& info = node.get_program().get_engine().get_device_info();

        if (info.arch != gpu_arch::xe_lp || !info.supports_intel_subgroups || !info.supports_intel_subgroups_short ||
            !info.supports_intel_required_subgroup_size) {
            return false;
        }

        if (node.is_dynamic() || desc->num_directions() != 1 || desc->input_forget || node.has_fused_primitives()) {
            return false;
        }

        if (ov::op::util::classify_rnn_clip(desc->clip) == ov::op::util::RNNClipMode::CLAMP) {
            return false;
        }

        static const std::vector<activation_func> default_activations = {activation_func::logistic,
                                                                         activation_func::hyperbolic_tan,
                                                                         activation_func::hyperbolic_tan};
        if (!desc->activations.empty() && desc->activations != default_activations) {
            return false;
        }

        // x, initial hidden state, initial cell state, W, R, B, sequence lengths -> hidden states, last hidden state, last cell state
        constexpr size_t inputs_count = 7;
        constexpr size_t outputs_count = 3;
        if (node.get_dependencies().size() != inputs_count || node.get_outputs_count() != outputs_count) {
            return false;
        }

        static constexpr std::array supported_types = {ov::element::f16, ov::element::f32};
        const auto data_type = node.get_input_layout(0).data_type;
        if (!one_of(data_type, supported_types)) {
            return false;
        }

        auto is_plain = [](const layout& l) {
            return l.format == format::bfyx && !l.data_padding;
        };
        // The kernels compute element offsets in 32 bits. With enable_large_allocations, buffers can exceed that range.
        auto fits_offsets = [](const layout& l) {
            return l.count() <= std::numeric_limits<uint32_t>::max();
        };

        for (size_t i = 0; i < inputs_count - 1; i++) {
            const auto& in_layout = node.get_input_layout(i);
            if (!is_plain(in_layout) || !fits_offsets(in_layout) || in_layout.data_type != data_type) {
                return false;
            }
        }

        const auto& seq_lengths_layout = node.get_input_layout(inputs_count - 1);
        if (!is_plain(seq_lengths_layout) || !one_of(seq_lengths_layout.data_type, {ov::element::i32, ov::element::i64})) {
            return false;
        }

        const auto& output_layouts = node.get_output_layouts();
        if (!std::all_of(output_layouts.begin(), output_layouts.end(), [&](const layout& l) {
                return is_plain(l) && fits_offsets(l) && l.data_type == data_type;
            })) {
            return false;
        }

        if (node.get_input_layout(0).count() == 0 || node.get_input_layout(4).count() == 0) {
            return false;
        }

        // The kernels read the rows of x, W, R and the hidden state with sub-group block reads of subgroup_size elements.
        const auto& x_shape = node.get_input_layout(0).get_shape();
        const auto hidden_size = node.get_input_layout(4).get_shape()[2];
        if (x_shape[2] % subgroup_size != 0 || hidden_size % subgroup_size != 0) {
            return false;
        }

        if (x_shape[0] * 4 * hidden_size * (x_shape[2] + hidden_size) < min_macs_per_step) {
            return false;
        }

        // The gates of all time steps must also fit in a single allocation, see engine::check_allocatable.
        const auto gates = get_gates_buffer_desc(x_shape[0], x_shape[1], hidden_size).m_layout;
        return fits_offsets(gates) && gates.bytes_count() <= info.max_alloc_mem_size;
    }
};

}  // namespace ov::intel_gpu::ocl
