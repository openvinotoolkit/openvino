// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/fully_connected.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "openvino/op/constant.hpp"
#include "plugin/transformations/fuse_hadamard_fc.hpp"

namespace ov {
namespace op {
namespace internal {
using FullyConnected = ov::intel_gpu::op::FullyConnected;
using FullyConnectedCompressed = ov::intel_gpu::op::FullyConnectedCompressed;
}  // namespace internal
}  // namespace op
}  // namespace ov

namespace ov::intel_gpu {

static void CreateFullyConnectedCompressedOp(ProgramBuilder& p, const std::shared_ptr<op::FullyConnectedCompressed>& op) {
    validate_inputs_count(op, {4, 5, 6, 8});
    auto inputs = p.GetInputInfo(op);
    std::string primitive_name = layer_type_name_ID(op);
    auto supports_immad = p.get_engine().get_device_info().supports_immad;

    auto input_name = inputs[0].pid;
    auto weights_name = inputs[1].pid;
    auto bias_name = inputs[2].pid;
    auto scale_name = inputs[3].pid;
    size_t input_idx = 4;
    const size_t W_ZP_IDX = input_idx;
    std::string zp_name = op->get_input_size() > input_idx ? inputs[input_idx++].pid : "";
    auto activation_scale_input = op->get_input_size() > input_idx ? inputs[input_idx++] : cldnn::input_info();
    auto activation_zero_point_input = op->get_input_size() > input_idx ? inputs[input_idx++] : cldnn::input_info();
    auto activation_precomputed_reduction = op->get_input_size() > input_idx ? inputs[input_idx++] : cldnn::input_info();

    const auto zp_const = zp_name.empty() ? nullptr : ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(W_ZP_IDX));
    const auto zp_size = zp_const ? ov::shape_size(zp_const->get_shape()) : 0;
    const bool has_scalar_zp = zp_size == 1;

    auto fc = cldnn::fully_connected(primitive_name,
                                     cldnn::input_info(input_name),
                                     weights_name,
                                     bias_name,
                                     scale_name,
                                     has_scalar_zp && !supports_immad ? "" : zp_name,
                                     activation_scale_input,
                                     activation_zero_point_input,
                                     activation_precomputed_reduction,
                                     cldnn::element_type_to_data_type(op->get_output_element_type(0)),
                                     op->get_input_partial_shape(0).size(),
                                     op->get_input_partial_shape(1).size(),
                                     op->get_transpose_b(),
                                     op->get_transpose_b_scale(),
                                     op->get_transpose_b_zp(),
                                     op->get_weights_layout());

    if (has_scalar_zp) {
        fc.decompression_zero_point_scalar = zp_const->cast_vector<float>()[0];
    }
    if (zp_size > 1 && op->get_input_element_type(1) == ov::element::u4 && zp_const->get_element_type() == ov::element::f16) {
        // The FC primitive can receive U4 zero points as FP16 values.
        // FP16 can also contain fractions, so check the values.
        // Keep the INT8 path if every value fits in INT8 without rounding.
        const auto* values = zp_const->get_data_ptr<ov::float16>();
        fc.decompression_zero_point_is_integral = std::all_of(values, values + zp_size, [](ov::float16 zp) {
            const auto value = static_cast<float>(zp);
            return value >= std::numeric_limits<int8_t>::min() && value <= std::numeric_limits<int8_t>::max() && value == std::trunc(value);
        });
        if (!fc.decompression_zero_point_is_integral) {
            float max_delta = 0.f;
            for (size_t i = 0; i < zp_size; ++i) {
                const auto zp = static_cast<float>(values[i]);
                if (!std::isfinite(zp)) {
                    max_delta = std::numeric_limits<float>::infinity();
                    break;
                }
                max_delta = std::max({max_delta, std::abs(zp), std::abs(15.f - zp)});
            }
            fc.max_u4_weight_delta = max_delta;
        }
    }

    // Input rotation absorbed by FuseHadamardIntoFC.
    const auto& rt = op->get_rt_info();
    if (auto it = rt.find(int2_hadamard_block_key); it != rt.end()) {
        fc.hadamard_block = static_cast<size_t>(it->second.as<int64_t>());
        if (auto st = rt.find(int2_hadamard_signs_key); st != rt.end()) {
            fc.hadamard_signs = st->second.as<std::vector<int8_t>>();
        }
    }

    p.add_primitive(*op, fc);

    if (op->get_input_partial_shape(0).size() > 3 && !p.use_new_shape_infer()) {
        auto lastLayerName = primitive_name;
        auto outReshapeName = primitive_name + "_cldnn_out_reshape";

        // add reorder
        auto outDims = op->get_output_shape(0);
        auto outTensor = tensor_from_dims(outDims);

        if (outDims.size() > 4) {
            cldnn::format outputFormat = cldnn::format::bfyx;
            switch (outDims.size()) {
                case 5: outputFormat = cldnn::format::bfzyx; break;
                case 6: outputFormat = cldnn::format::bfwzyx; break;
                default: break;
            }

            cldnn::primitive_id reorderId = "reorder:" + outReshapeName + "_reorder";
            cldnn::layout outputLayout(cldnn::element_type_to_data_type(op->get_output_element_type(0)), outputFormat, outTensor);
            auto reorder_prim = cldnn::reorder(reorderId, cldnn::input_info(primitive_name), outputLayout);
            p.add_primitive(*op, reorder_prim);
            lastLayerName = reorderId;
        }

        // add reshape
        auto outReshapePrim = cldnn::reshape(outReshapeName, cldnn::input_info(lastLayerName), outTensor);
        p.add_primitive(*op, outReshapePrim);
    }
}

static void CreateFullyConnectedOp(ProgramBuilder& p, const std::shared_ptr<op::FullyConnected>& op) {
    validate_inputs_count(op, {3});
    auto inputs = p.GetInputInfo(op);
    std::string layerName = layer_type_name_ID(op);

    auto input_name = inputs[0].pid;
    auto weights_name = inputs[1].pid;
    auto bias_name = inputs[2].pid;

    auto shape_a = op->get_input_partial_shape(0);
    auto shape_b = op->get_input_partial_shape(1);

    auto rank_a = shape_a.rank().get_length();
    auto rank_b = shape_b.rank().get_length();

    auto fcPrim = cldnn::fully_connected(layerName,
                                         cldnn::input_info(input_name),
                                         weights_name,
                                         bias_name,
                                         cldnn::element_type_to_data_type(op->get_output_element_type(0)),
                                         rank_a,
                                         rank_b,
                                         op->get_transpose_b(),
                                         op->get_weights_layout());
    p.add_primitive(*op, fcPrim);

    if (shape_a.size() > 3 && !p.use_new_shape_infer()) {
        auto lastLayerName = layerName;
        auto outReshapeName = layerName + "_cldnn_out_reshape";

        // add reorder
        auto outDims = op->get_output_shape(0);
        auto outTensor = tensor_from_dims(outDims);

        if (outDims.size() > 4) {
            cldnn::format outputFormat = cldnn::format::bfyx;
            switch (outDims.size()) {
                case 5: outputFormat = cldnn::format::bfzyx; break;
                case 6: outputFormat = cldnn::format::bfwzyx; break;
                default: break;
            }

            cldnn::primitive_id reorderId = "reorder:" + outReshapeName + "_reorder";
            cldnn::layout outputLayout(cldnn::element_type_to_data_type(op->get_output_element_type(0)), outputFormat, outTensor);
            auto reorder_prim = cldnn::reorder(reorderId, cldnn::input_info(layerName), outputLayout);
            p.add_primitive(*op, reorder_prim);
            lastLayerName = reorderId;
        }

        // add reshape
        auto outReshapePrim = cldnn::reshape(outReshapeName, cldnn::input_info(lastLayerName), outTensor);
        p.add_primitive(*op, outReshapePrim);
    }
}

REGISTER_FACTORY_IMPL(internal, FullyConnected);
REGISTER_FACTORY_IMPL(internal, FullyConnectedCompressed);

}  // namespace ov::intel_gpu
