// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/rank_passes.hpp"

#include <algorithm>
#include <cstring>

#include "itt.hpp"
#include "mp_transformations/annotations.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/type/element_iterator.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/tp_all_reduce.hpp"
#include "openvino/op/tp_gather.hpp"
#include "openvino/op/util/mp_collective_base.hpp"
#include "openvino/runtime/aligned_buffer.hpp"

namespace ov::mp::tp {

namespace {

/// The rank's ranges of `c` along `axis`, concatenated. One contiguous byte-aligned range is a view
/// into the original buffer; anything else is copied into the buffer the new constant adopts,
/// 4-bit elements one by one where a range starts or ends inside a byte.
std::shared_ptr<ov::op::v0::Constant> slice_constant(const std::shared_ptr<ov::op::v0::Constant>& c,
                                                     int64_t axis,
                                                     const std::vector<Range>& ranges,
                                                     TPShardingStats& stats) {
    const auto& shape = c->get_shape();
    const auto et = c->get_element_type();
    OPENVINO_ASSERT(axis >= 0 && axis < static_cast<int64_t>(shape.size()),
                    "[MP][TP] '",
                    c->get_friendly_name(),
                    "': axis ",
                    axis,
                    " out of range for ",
                    shape);
    OPENVINO_ASSERT(et.bitwidth() >= 8 || ov::element::is_nibble_type(et),
                    "[MP][TP] '",
                    c->get_friendly_name(),
                    "': cannot cut elements of type ",
                    et);

    size_t outer = 1;
    for (int64_t d = 0; d < axis; ++d)
        outer *= shape[d];
    size_t inner = 1;
    for (size_t d = static_cast<size_t>(axis) + 1; d < shape.size(); ++d)
        inner *= shape[d];

    const size_t bitwidth = et.bitwidth();
    auto byte_aligned = [&](size_t elems) {
        return bitwidth >= 8 || elems % (8 / bitwidth) == 0;
    };
    auto elems_to_bytes = [&](size_t elems) -> size_t {
        if (bitwidth >= 8)
            return elems * (bitwidth / 8);
        const size_t per_byte = 8 / bitwidth;
        OPENVINO_ASSERT(elems % per_byte == 0, "[MP][TP] Element count ", elems, " not byte-aligned for ", et);
        return elems / per_byte;
    };

    ov::Shape out_shape = shape;
    out_shape[axis] = 0;
    for (const auto& range : ranges) {
        OPENVINO_ASSERT(range.offset + range.length <= shape[axis],
                        "[MP][TP] '",
                        c->get_friendly_name(),
                        "': range [",
                        range.offset,
                        ", ",
                        range.offset + range.length,
                        ") out of bounds for ",
                        shape[axis]);
        out_shape[axis] += range.length;
    }

    bool aligned = byte_aligned(shape[axis] * inner) && byte_aligned(out_shape[axis] * inner);
    for (const auto& range : ranges)
        aligned = aligned && byte_aligned(range.offset * inner) && byte_aligned(range.length * inner);

    std::shared_ptr<ov::op::v0::Constant> sliced;
    const bool view = outer == 1 && ranges.size() == 1 && aligned;
    if (view) {
        const auto* data = static_cast<const char*>(c->get_data_ptr()) + elems_to_bytes(ranges[0].offset * inner);
        sliced = std::make_shared<ov::op::v0::Constant>(et,
                                                        out_shape,
                                                        static_cast<const void*>(data),
                                                        std::shared_ptr<void>(c));
    } else if (aligned) {
        const size_t row_bytes = elems_to_bytes(shape[axis] * inner);
        const size_t out_row_bytes = elems_to_bytes(out_shape[axis] * inner);
        auto buffer = std::make_shared<ov::AlignedBuffer>(outer * out_row_bytes);
        auto* dst = reinterpret_cast<uint8_t*>(buffer->data());
        const auto* src = static_cast<const uint8_t*>(c->get_data_ptr());
        for (size_t o = 0; o < outer; ++o) {
            size_t written = 0;
            for (const auto& range : ranges) {
                const size_t bytes = elems_to_bytes(range.length * inner);
                std::memcpy(dst + o * out_row_bytes + written,
                            src + o * row_bytes + elems_to_bytes(range.offset * inner),
                            bytes);
                written += bytes;
            }
        }
        sliced = std::make_shared<ov::op::v0::Constant>(et, out_shape, buffer);
        ++stats.copies;
        stats.copied_bytes += buffer->size();
    } else {
        // Two elements per byte, the first in the low nibble.
        auto buffer = std::make_shared<ov::AlignedBuffer>((outer * out_shape[axis] * inner + 1) / 2);
        auto* bytes = reinterpret_cast<uint8_t*>(buffer->data());
        std::memset(bytes, 0, buffer->size());
        const auto* src = static_cast<const uint8_t*>(c->get_data_ptr());
        size_t dst = 0;
        for (size_t o = 0; o < outer; ++o) {
            for (const auto& range : ranges) {
                const size_t first = (o * shape[axis] + range.offset) * inner;
                for (size_t s = first; s < first + range.length * inner; ++s, ++dst) {
                    const auto value = static_cast<uint8_t>((src[s / 2] >> (s % 2 * 4)) & 0xF);
                    bytes[dst / 2] |= static_cast<uint8_t>(value << (dst % 2 * 4));
                }
            }
        }
        sliced = std::make_shared<ov::op::v0::Constant>(et, out_shape, buffer);
        ++stats.copies;
        stats.copied_bytes += buffer->size();
    }
    if (view)
        ++stats.views;

    sliced->get_rt_info() = c->get_rt_info();  // decompression markers
    // The weightless cache reads a constant back from the model's .bin, where only a contiguous
    // slice of an unconverted constant is found as it is.
    auto& rt_info = sliced->get_rt_info();
    if (const auto it = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static()); it != rt_info.end()) {
        const auto attr = it->second.as<ov::WeightlessCacheAttribute>();
        if (view && attr.original_dtype == et && attr.original_size == c->get_byte_size()) {
            it->second = ov::WeightlessCacheAttribute(elems_to_bytes(ranges[0].length * inner),
                                                      attr.bin_offset + elems_to_bytes(ranges[0].offset * inner),
                                                      et);
        } else {
            rt_info.erase(it);
        }
    }
    sliced->set_friendly_name(c->get_friendly_name() + "_shard");
    return sliced;
}

}  // namespace

bool TPWeightShardingPass::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(TPWeightShardingPass);
    OV_ITT_SCOPED_TASK_BASE(itt::domains::tp_transforms, "TPWeightShardingPass");
    TPShardingStats stats;
    bool changed = false;
    for (const auto& node : model->get_ordered_ops()) {
        const auto* annotation = get_shard(*node);
        if (!annotation)
            continue;
        changed = true;
        const auto local = static_cast<int64_t>(rank_length(annotation->segments, m_rank, m_world_size));

        for (const auto& key : annotation->rt_keys) {
            auto& rt_info = node->get_rt_info();
            const auto it = rt_info.find(key);
            OPENVINO_ASSERT(it != rt_info.end(),
                            "[MP][TP] '",
                            node->get_friendly_name(),
                            "' has no rt_info '",
                            key,
                            "'");
            it->second = static_cast<size_t>(local);
        }

        if (auto read = ov::as_type_ptr<ov::op::v6::ReadValue>(node)) {
            auto info = read->get_variable()->get_info();
            info.data_shape[annotation->axis] = local;
            read->get_variable()->update(info);
            continue;
        }

        auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (!constant)
            continue;
        std::shared_ptr<ov::op::v0::Constant> replacement;
        if (!annotation->elements.empty()) {
            auto data = constant->cast_vector<int64_t>();
            for (size_t i = 0; i < annotation->elements.size(); ++i) {
                auto& value = data.at(annotation->elements[i]);
                value = localize(*annotation, i, value, m_rank, m_world_size);
            }
            replacement = ov::op::v0::Constant::create(constant->get_element_type(), constant->get_shape(), data);
            ov::copy_runtime_info(constant, replacement);
            replacement->set_friendly_name(constant->get_friendly_name() + "_shard");
        } else {
            replacement = slice_constant(constant,
                                         annotation->axis,
                                         rank_ranges(annotation->segments, m_rank, m_world_size),
                                         stats);
        }
        replacement->get_rt_info().erase(ShardAnnotation::get_type_info_static());
        constant->output(0).replace(replacement->output(0));
    }
    if (changed)
        model->validate_nodes_and_infer_types();
    if (m_stats)
        *m_stats = stats;
    return changed;
}

bool TPInsertCollectives::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(TPInsertCollectives);
    OV_ITT_SCOPED_TASK_BASE(itt::domains::tp_transforms, "TPInsertCollectives");
    bool inserted = false;
    for (const auto& node : model->get_ordered_ops()) {
        const auto* role = get_role(*node);
        if (!role || role->collective == Collective::NONE)
            continue;
        const auto targets = node->output(0).get_target_inputs();
        const bool done = std::any_of(targets.begin(), targets.end(), [&](const ov::Input<ov::Node>& target) {
            const auto* existing = ov::as_type<ov::op::util::MPCollectiveBase>(target.get_node());
            return existing && existing->get_collective_id() == role->collective_id;
        });
        if (done)
            continue;

        std::shared_ptr<ov::Node> collective;
        if (role->collective == Collective::ALL_REDUCE) {
            collective = std::make_shared<ov::op::internal::TPAllReduce>(node->output(0),
                                                                         m_rank,
                                                                         m_world_size,
                                                                         role->group_id,
                                                                         role->collective_id,
                                                                         ov::op::internal::ReduceOp::SUM);
            collective->set_friendly_name("tp_allreduce/" + node->get_friendly_name());
        } else {
            collective = std::make_shared<ov::op::internal::TPGather>(node->output(0),
                                                                      m_rank,
                                                                      m_world_size,
                                                                      role->group_id,
                                                                      role->collective_id,
                                                                      /*axis=*/-1);
            collective->set_friendly_name("tp_gather/" + node->get_friendly_name());
        }
        // The collective takes over the projection's output: its rt_info (precision markers among
        // it) and tensor names, so a Result keeps its names.
        ov::copy_runtime_info(node, collective);
        collective->get_rt_info().erase(ProjectionRole::get_type_info_static());
        collective->output(0).set_names(node->output(0).get_names());
        node->output(0).set_names({});
        for (const auto& target : targets)
            target.replace_source_output(collective->output(0));
        inserted = true;
    }
    if (inserted)
        model->validate_nodes_and_infer_types();
    return inserted;
}

}  // namespace ov::mp::tp
