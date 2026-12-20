// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/bgr_to_nv12.hpp"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "itt.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/itt.hpp"
#include "rgb_bgr_to_nv12_shape_inference.hpp"

ov::op::v17::BGRtoNV12::BGRtoNV12(const Output<Node>& arg) : util::ConvertColorToNV12Base(arg) {
    constructor_validate_and_infer_types();
}
ov::op::v17::BGRtoNV12::BGRtoNV12(const Output<Node>& arg, bool single_plane)
    : util::ConvertColorToNV12Base(arg, single_plane) {
    constructor_validate_and_infer_types();
}
std::shared_ptr<ov::Node> ov::op::v17::BGRtoNV12::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(v17_BGRtoNV12_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<BGRtoNV12>(new_args.at(0), m_single_plane);
}

namespace {
bool is_type_supported(const ov::element::Type& type) {
    return type.is_dynamic() || (type.is_real() && !type.is_quantized()) || type == ov::element::u8;
}
}  // namespace

void ov::op::v17::BGRtoNV12::validate_and_infer_types() {
    OV_OP_SCOPE(v17_BGRtoNV12_validate_and_infer_types);

    const auto input_shapes = ov::util::get_node_input_partial_shapes(*this);
    const auto output_shapes = shape_infer(this, input_shapes);

    const auto& out_type = get_input_element_type(0);
    NODE_VALIDATION_CHECK(this,
                          is_type_supported(out_type),
                          "Input type shall have u8 or floating-point precision, got ",
                          out_type);

    for (size_t i = 0; i < output_shapes.size(); i++) {
        set_output_type(i, out_type, output_shapes[i]);
    }
}
