// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <vector>

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/hyper_connection_post.hpp"
#include "intel_gpu/primitives/hyper_connection_pre.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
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

    if (config.mode == GatedResidual::Mode::WRITE) {
        validate_inputs_count(op, {4});
        using Input = GatedResidual::ManifoldWriteInput;
        // The kernel takes y first.
        cldnn::hyper_connection_post prim(layer_type_name_ID(op),
                                          {inputs[Input::SUBLAYER_Y], inputs[Input::RESIDUAL], inputs[Input::POST], inputs[Input::COMB]},
                                          c,
                                          d);
        p.add_primitive(*op, prim);
        return;
    }

    OPENVINO_ASSERT(config.mode == GatedResidual::Mode::READ,
                    "[GPU] ",
                    op->get_friendly_name(),
                    ": GatedResidual (MANIFOLD) mode ",
                    static_cast<int>(config.mode),
                    " is not supported");
    validate_inputs_count(op, {5});
    // The kernel maps the C x C Sinkhorn matrix onto one 16-lane subgroup, so it covers C == 4 only.
    OPENVINO_ASSERT(c == 4, "[GPU] ", op->get_friendly_name(), ": GatedResidual (MANIFOLD READ) supports C == 4 only, got ", c);
    using Input = GatedResidual::ManifoldReadInput;

    // The kernel has no gain input. xbar * gain feeds fn only, so the gain folds into the columns of fn:
    // fn * (xbar (*) gain) = (fn (*) gain) * xbar. A gain of ones (the common case) is dropped.
    std::vector<cldnn::input_info> read_inputs{inputs[Input::RESIDUAL], inputs[Input::FN], inputs[Input::SCALE], inputs[Input::BASE]};
    const auto gain = ov::util::get_constant_from_source(op->input_value(Input::NORM_WEIGHT));
    const auto gain_is_one = [&gain]() {
        if (!gain) {
            return false;
        }
        const auto values = gain->cast_vector<float>();
        return std::all_of(values.begin(), values.end(), [](float v) {
            return v == 1.0F;
        });
    };
    if (!gain_is_one()) {
        // Both operands must be promoted before multiplication. For example, 256 * 256 overflows FP16.
        const auto promote = [&](size_t index, const std::string& suffix) {
            if (op->get_input_element_type(index) == ov::element::f32) {
                return inputs[index];
            }
            const auto id = layer_type_name_ID(op) + suffix;
            cldnn::reorder cast(id, inputs[index], cldnn::format::any, cldnn::data_types::f32);
            p.add_primitive(*op, cast);
            return cldnn::input_info(id);
        };
        const auto fn_gain_id = layer_type_name_ID(op) + "_fn_gain";
        const auto weights = promote(Input::FN, "_fn_fp32");
        const auto norm = promote(Input::NORM_WEIGHT, "_norm_fp32");
        cldnn::eltwise fn_gain(fn_gain_id, {weights, norm}, cldnn::eltwise_mode::prod, cldnn::data_types::f32);
        p.add_primitive(*op, fn_gain);
        read_inputs[1] = cldnn::input_info(fn_gain_id);
        // A singleton gain or FN width can broadcast to a valid product. Retain both
        // original layouts for shape inference when either width is unknown at compile time.
        if (op->get_input_partial_shape(Input::NORM_WEIGHT).is_dynamic() || op->get_input_partial_shape(Input::FN).is_dynamic()) {
            read_inputs.push_back(norm);
            read_inputs.push_back(weights);
        }
    }

    cldnn::hyper_connection_pre
        prim(layer_type_name_ID(op), read_inputs, c, d, static_cast<int64_t>(config.sinkhorn_iterations), config.mix_eps, config.epsilon);
    prim.num_outputs = op->get_output_size();
    prim.output_data_types = get_output_data_types(op);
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
