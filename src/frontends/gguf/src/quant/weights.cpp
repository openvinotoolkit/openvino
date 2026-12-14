// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights.hpp"

#include <functional>
#include <numeric>

#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"

namespace ov::frontend::gguf {

std::shared_ptr<ov::Node> make_weight_node(const GgufWeight& source) {
    if (source.native)
        return make_weight_node(unpack_gguf_weight(source), source.qtype, source.source_name);
    const auto& shape = source.shape;
    if (shape.size() > 2 && source.qtype == GGUF_TYPE_MXFP4) {
        const auto packed_shape = mxfp4_packed_shape(shape);
        OPENVINO_ASSERT(source.data.get_byte_size() == ov::shape_size(packed_shape), "MXFP4 packed byte size mismatch");
        return std::make_shared<ov::op::v0::Constant>(ov::element::u8, packed_shape, source.data.data());
    }
    if (shape.size() > 2) {
        const auto rows = std::accumulate(shape.begin(), shape.end() - 1, size_t{1}, std::multiplies<size_t>());
        auto node = make_weight_node(source.data, source.qtype, {rows, shape.back()}, source.source_name);
        auto target = ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape);
        return std::make_shared<ov::op::v1::Reshape>(node, target, false);
    }
    return make_weight_node(source.data, source.qtype, shape, source.source_name);
}

}  // namespace ov::frontend::gguf
