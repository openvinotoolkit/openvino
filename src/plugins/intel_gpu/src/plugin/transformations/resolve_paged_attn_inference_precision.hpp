// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>

#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/pass.hpp"

namespace ov {
class Model;
}  // namespace ov

namespace ov::intel_gpu {

/// The activation type the paged ops of a model run in: the key of PagedAttentionExtension, input_embeds of
/// PagedCausalConv1D, the query of PagedGatedDeltaNet or x of PagedSelectiveSSM. The first paged op with a static type
/// wins (a hybrid model has one activation type). Returns `dynamic` when the model has no such op.
ov::element::Type get_paged_ops_activation_type(const ov::Model& model);

/// Finds the activation type the paged ops of a model run in, once the model has its final types.
///
/// In ACCURACY execution mode the inference precision is `dynamic` (element size 0): the model keeps its own
/// activation types. ConvertPagedAttnInputs sizes the per-token scale/zp of a compressed KV cache, and types the
/// conv/GDN/SSM state tables, by the inference precision, while the kernels use the type of their activation input.
/// This pass reports that type to `on_resolved`, so that both agree. It runs right before ConvertPagedAttnInputs,
/// after ConvertPrecision, so unsupported types are already converted.
///
/// The type is get_paged_ops_activation_type(). The model is not changed; `on_resolved` is not called when no such op is
/// found.
class ResolvePagedAttnInferencePrecision : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ResolvePagedAttnInferencePrecision");
    explicit ResolvePagedAttnInferencePrecision(std::function<void(const ov::element::Type&)> on_resolved);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    std::function<void(const ov::element::Type&)> m_on_resolved;
};

}  // namespace ov::intel_gpu
