// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "resolve_paged_attn_inference_precision.hpp"

#include <memory>
#include <utility>

#include "openvino/core/model.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"

namespace ov::intel_gpu {

namespace {

// Type of the activation input of a paged op, dynamic for any other op.
ov::element::Type activation_type(const std::shared_ptr<ov::Node>& op) {
    if (ov::is_type<ov::op::PagedAttentionExtension>(op)) {
        return op->get_input_element_type(1);  // key
    }
    if (ov::is_type<ov::op::internal::PagedCausalConv1D>(op) || ov::is_type<ov::op::internal::PagedGatedDeltaNet>(op)) {
        return op->get_input_element_type(0);  // input_embeds / query
    }
    if (ov::is_type<ov::op::internal::PagedSelectiveSSM>(op)) {
        return op->get_input_element_type(3);  // x
    }
    return ov::element::dynamic;
}

}  // namespace

ResolvePagedAttnInferencePrecision::ResolvePagedAttnInferencePrecision(std::function<void(const ov::element::Type&)> on_resolved)
    : m_on_resolved(std::move(on_resolved)) {}

ov::element::Type get_paged_ops_activation_type(const ov::Model& model) {
    for (const auto& op : model.get_ordered_ops()) {
        const auto type = activation_type(op);
        if (type.is_static()) {
            return type;
        }
    }
    return ov::element::dynamic;
}

bool ResolvePagedAttnInferencePrecision::run_on_model(const std::shared_ptr<ov::Model>& model) {
    const auto type = get_paged_ops_activation_type(*model);
    if (type.is_static()) {
        m_on_resolved(type);
    }
    return false;
}

}  // namespace ov::intel_gpu
