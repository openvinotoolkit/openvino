// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/primitives/hyper_connection_post.hpp"
#include "openvino/op/gated_residual.hpp"

namespace ov::intel_gpu {

// ov::op::internal::GatedResidual with kind MANIFOLD (mHC). The GATED kind runs through the GPU's own GatedResidual
// op (intel_gpu/op/gated_residual.hpp), which GatedResidualFusion produces, so it is rejected here.
static void CreateGatedResidualManifoldOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::GatedResidual>& op) {
    using GatedResidual = ov::op::internal::GatedResidual;
    const auto& config = op->get_config();
    OPENVINO_ASSERT(config.kind == GatedResidual::Kind::MANIFOLD,
                    "[GPU] ",
                    op->get_friendly_name(),
                    ": GatedResidual of kind ",
                    static_cast<int>(config.kind),
                    " is not supported");
    const auto inputs = p.GetInputInfo(op);
    const auto c = static_cast<int64_t>(config.hc_count);
    const auto d = static_cast<int64_t>(config.hidden_size);

    OPENVINO_ASSERT(config.mode == GatedResidual::Mode::WRITE,
                    "[GPU] ",
                    op->get_friendly_name(),
                    ": GatedResidual (MANIFOLD) mode ",
                    static_cast<int>(config.mode),
                    " is not supported");
    validate_inputs_count(op, {4});
    using Input = GatedResidual::ManifoldWriteInput;
    // The kernel takes y first.
    cldnn::hyper_connection_post prim(layer_type_name_ID(op),
                                      {inputs[Input::SUBLAYER_Y], inputs[Input::RESIDUAL], inputs[Input::POST], inputs[Input::COMB]},
                                      c,
                                      d);
    p.add_primitive(*op, prim);
}

// Registered by hand: REGISTER_FACTORY_IMPL(internal, GatedResidual) already maps the GPU's own GatedResidual op.
void __register_GatedResidualManifold_internal();
void __register_GatedResidualManifold_internal() {
    ProgramBuilder::RegisterFactory<ov::op::internal::GatedResidual>([](ProgramBuilder& p, const std::shared_ptr<ov::Node>& op) {
        auto op_casted = std::dynamic_pointer_cast<ov::op::internal::GatedResidual>(op);
        OPENVINO_ASSERT(op_casted, "[GPU] Invalid ov Node type passed into ", __PRETTY_FUNCTION__);
        CreateGatedResidualManifoldOp(p, op_casted);
    });
}

}  // namespace ov::intel_gpu
