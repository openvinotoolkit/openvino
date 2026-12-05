// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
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
// Used on Xe-LP, where oneDNN has no optimized GEMM for its LSTM since v3.14.
struct LSTMSeqOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::lstm_seq::opt")
    explicit LSTMSeqOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    static constexpr size_t subgroup_size = 8;

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        assert(node.is_type<lstm_seq>());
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

        for (size_t i = 0; i < inputs_count - 1; i++) {
            const auto& in_layout = node.get_input_layout(i);
            if (!is_plain(in_layout) || in_layout.data_type != data_type) {
                return false;
            }
        }

        const auto& seq_lengths_layout = node.get_input_layout(inputs_count - 1);
        if (!is_plain(seq_lengths_layout) || !one_of(seq_lengths_layout.data_type, {ov::element::i32, ov::element::i64})) {
            return false;
        }

        const auto& output_layouts = node.get_output_layouts();
        if (!std::all_of(output_layouts.begin(), output_layouts.end(), [&](const layout& l) {
                return is_plain(l) && l.data_type == data_type;
            })) {
            return false;
        }

        if (node.get_input_layout(0).count() == 0 || node.get_input_layout(4).count() == 0) {
            return false;
        }

        // The kernels read the rows of x, W, R and the hidden state with sub-group block reads of subgroup_size elements.
        const auto input_size = node.get_input_layout(0).get_shape()[2];
        const auto hidden_size = node.get_input_layout(4).get_shape()[2];
        return input_size % subgroup_size == 0 && hidden_size % subgroup_size == 0;
    }
};

}  // namespace ov::intel_gpu::ocl
