// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scatter_elements_update_utils.hpp"

#include <cstddef>

#include "openvino/core/partial_shape.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/util/broadcast_base.hpp"

namespace ov::intel_gpu {
namespace {
bool are_non_scatter_dims_unit(const ov::PartialShape& shape, int64_t rank, int64_t axis) {
    for (int64_t d = 0; d < rank; ++d) {
        if (d != axis && shape[d] != 1) {
            return false;
        }
    }
    return true;
}
}  // namespace

bool has_uniform_indices_along_non_scatter_axes(const ov::Output<ov::Node>& indices, int64_t axis) {
    auto node = indices.get_node_shared_ptr();
    while (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
        if (convert->get_input_size() < 1) {
            return false;
        }
        node = convert->get_input_node_shared_ptr(0);
    }
    if (!node || node->get_input_size() < 1 || node->get_output_size() < 1) {
        return false;
    }

    const auto& src_shape = node->get_input_partial_shape(0);
    const auto& dst_shape = node->get_output_partial_shape(0);
    if (src_shape.is_dynamic() || dst_shape.is_dynamic()) {
        return false;
    }

    const int64_t dst_rank = dst_shape.rank().get_length();
    if (dst_rank == 0 || axis < 0 || axis >= dst_rank) {
        return false;
    }

    if (const auto broadcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(node)) {
        // Except for PDPD, broadcast mappings preserve dimension order, so equal ranks imply an identity mapping.
        if (src_shape.rank() == dst_shape.rank() && broadcast->get_broadcast_spec().m_type != ov::op::BroadcastType::PDPD) {
            return are_non_scatter_dims_unit(src_shape, dst_rank, axis);
        }

        const auto [axes_known, broadcast_axes] = broadcast->get_broadcast_axes();
        if (!axes_known) {
            return false;
        }

        if (broadcast->get_broadcast_spec().m_type == ov::op::BroadcastType::NONE) {
            size_t src_idx = 0;
            for (int64_t d = 0; d < dst_rank; ++d) {
                if (broadcast_axes.count(static_cast<size_t>(d)) != 0) {
                    continue;
                }
                if (src_idx >= src_shape.size()) {
                    return false;
                }
                const auto& src_dim = src_shape[src_idx++];
                if (d != axis && src_dim != 1) {
                    return false;
                }
            }
            return src_idx == src_shape.size();
        }

        for (int64_t d = 0; d < dst_rank; ++d) {
            if (d == axis) {
                continue;
            }
            if (broadcast_axes.count(static_cast<size_t>(d)) == 0 && dst_shape[d] != 1) {
                return false;
            }
        }
        return true;
    }

    if (ov::is_type<ov::op::v0::Tile>(node)) {
        if (src_shape.rank() != dst_shape.rank()) {
            return false;
        }
        return are_non_scatter_dims_unit(src_shape, dst_rank, axis);
    }

    return false;
}

}  // namespace ov::intel_gpu
