// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "op_translation_utils.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

using namespace ov::op;

namespace ov::frontend::tensorflow_lite::op {

namespace {

using Reduction = v15::ScatterNDUpdate::Reduction;

// Index arithmetic is done in i32. Before window offsets are added, start indices are clamped to
// +-kIndexLimit: operand and window sizes are below kIndexLimit, so out-of-bounds starts stay out of
// bounds and start + offset cannot overflow.
constexpr int64_t kIndexLimit = int64_t{1} << 30;

std::shared_ptr<v0::Constant> i32_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(element::i32, Shape{values.size()}, values);
}

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(element::i64, Shape{values.size()}, values);
}

bool contains(const std::vector<int64_t>& dims, int64_t dim) {
    return std::find(dims.begin(), dims.end(), dim) != dims.end();
}

void check_dims(const std::vector<int64_t>& dims, int64_t bound, bool sorted, const char* name) {
    for (size_t i = 0; i < dims.size(); ++i) {
        FRONT_END_OP_CONVERSION_CHECK(dims[i] >= 0 && dims[i] < bound,
                                      "STABLEHLO_SCATTER: ",
                                      name,
                                      " entry ",
                                      dims[i],
                                      " is out of range [0, ",
                                      bound,
                                      ")");
        for (size_t k = 0; k < i; ++k) {
            FRONT_END_OP_CONVERSION_CHECK(dims[k] != dims[i], "STABLEHLO_SCATTER: ", name, " has duplicate entries");
            FRONT_END_OP_CONVERSION_CHECK(!sorted || dims[k] < dims[i], "STABLEHLO_SCATTER: ", name, " must be sorted");
        }
    }
}

}  // namespace

/// \brief Translate STABLEHLO_SCATTER (stablehlo.scatter) with StablehloScatterOptions and an update
/// region that assigns, keeps the operand value or applies one ADD/MUL/MAXIMUM/MINIMUM.
/// Lowered to ScatterNDUpdate-15 with the reduction of the region. For booleans add/mul/max/min are
/// or/and/or/and, so add and mul use MAX and MIN, which do not accumulate duplicate updates. Trailing dims that
/// every update window covers are left to the slice part of ScatterNDUpdate.
/// Out-of-bounds updates are skipped, as in the TFLite kernel, by redirecting them into an extra slice removed
/// afterwards.
OutputVector stablehlo_scatter(const ov::frontend::tensorflow_lite::NodeContext& node) {
    FRONT_END_OP_CONVERSION_CHECK(node.get_input_size() == 3,
                                  "STABLEHLO_SCATTER: only the single-operand form (operand, scatter_indices, "
                                  "updates) is supported, got ",
                                  node.get_input_size(),
                                  " inputs");
    auto operand = node.get_input(0);
    auto indices = node.get_input(1);
    auto updates = node.get_input(2);

    const auto region_any = node.get_attribute_as_any("update_computation");
    FRONT_END_OP_CONVERSION_CHECK(!region_any.empty(),
                                  "STABLEHLO_SCATTER: update_computation_subgraph_index is missing");
    const auto region = region_any.as<std::string>();
    const bool is_boolean = operand.get_element_type() == element::boolean;
    Reduction reduction = Reduction::NONE;
    if (region == "ADD") {
        reduction = is_boolean ? Reduction::MAX : Reduction::SUM;
    } else if (region == "MUL") {
        reduction = is_boolean ? Reduction::MIN : Reduction::PROD;
    } else if (region == "MAX") {
        reduction = Reduction::MAX;
    } else if (region == "MIN") {
        reduction = Reduction::MIN;
    } else {
        FRONT_END_OP_CONVERSION_CHECK(region == "ASSIGN" || region == "KEEP",
                                      "STABLEHLO_SCATTER: unsupported update_computation region (",
                                      region,
                                      "). Supported regions return the update value or apply one ADD, MULTIPLY, "
                                      "MAXIMUM or MINIMUM to (operand value, update value)");
    }

    const auto uwd = node.get_attribute<std::vector<int64_t>>("update_window_dims");
    const auto iwd = node.get_attribute<std::vector<int64_t>>("inserted_window_dims");
    const auto sdod = node.get_attribute<std::vector<int64_t>>("scatter_dims_to_operand_dims");
    const auto ivd = node.get_attribute<int64_t>("index_vector_dim");

    const auto data_type = operand.get_element_type();
    FRONT_END_OP_CONVERSION_CHECK(updates.get_element_type() == data_type,
                                  "STABLEHLO_SCATTER: operand and updates element types differ: ",
                                  data_type,
                                  " vs ",
                                  updates.get_element_type());
    const auto index_type = indices.get_element_type();
    FRONT_END_OP_CONVERSION_CHECK(index_type == element::i32 || index_type == element::i64,
                                  "STABLEHLO_SCATTER: scatter_indices must be i32 or i64, got ",
                                  index_type);

    const auto& data_pshape = operand.get_partial_shape();
    const auto& indices_pshape = indices.get_partial_shape();
    const auto& updates_pshape = updates.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(data_pshape.is_static(),
                                  "STABLEHLO_SCATTER: the operand must have a static shape, got ",
                                  data_pshape);
    FRONT_END_OP_CONVERSION_CHECK(indices_pshape.rank().is_static() && updates_pshape.rank().is_static(),
                                  "STABLEHLO_SCATTER: scatter_indices and updates must have static ranks");
    const auto data_shape = data_pshape.to_shape();
    const auto rank = static_cast<int64_t>(data_shape.size());
    const auto indices_rank = indices_pshape.rank().get_length();
    const auto updates_rank = updates_pshape.rank().get_length();
    const auto num_index = static_cast<int64_t>(sdod.size());

    check_dims(uwd, updates_rank, true, "update_window_dims");
    check_dims(iwd, rank, true, "inserted_window_dims");
    check_dims(sdod, rank, false, "scatter_dims_to_operand_dims");
    FRONT_END_OP_CONVERSION_CHECK(static_cast<int64_t>(uwd.size() + iwd.size()) == rank,
                                  "STABLEHLO_SCATTER: size(update_window_dims) + size(inserted_window_dims) must equal "
                                  "the operand rank ",
                                  rank);
    FRONT_END_OP_CONVERSION_CHECK(ivd >= 0 && ivd <= indices_rank,
                                  "STABLEHLO_SCATTER: index_vector_dim ",
                                  ivd,
                                  " is out of range [0, ",
                                  indices_rank,
                                  "]");
    FRONT_END_OP_CONVERSION_CHECK(num_index > 0,
                                  "STABLEHLO_SCATTER: empty scatter_dims_to_operand_dims is not supported");
    const auto index_vector_size = ivd < indices_rank ? indices_pshape[ivd] : Dimension(1);
    FRONT_END_OP_CONVERSION_CHECK(index_vector_size.compatible(num_index),
                                  "STABLEHLO_SCATTER: index vector size ",
                                  index_vector_size,
                                  " does not match size(scatter_dims_to_operand_dims) = ",
                                  num_index);
    const int64_t num_batch = indices_rank - (ivd < indices_rank ? 1 : 0);
    FRONT_END_OP_CONVERSION_CHECK(updates_rank == num_batch + static_cast<int64_t>(uwd.size()),
                                  "STABLEHLO_SCATTER: updates rank ",
                                  updates_rank,
                                  " does not match the ",
                                  num_batch,
                                  " scatter dims plus ",
                                  uwd.size(),
                                  " update window dims");

    // Empty operands or updates leave the operand unchanged (checked per dimension: the element count of large
    // static shapes can overflow).
    const auto has_zero_dim = [](const PartialShape& shape) {
        return std::any_of(shape.begin(), shape.end(), [](const Dimension& dim) {
            return dim.is_static() && dim.get_length() == 0;
        });
    };
    if (region == "KEEP" || has_zero_dim(data_pshape) || has_zero_dim(updates_pshape)) {
        return {operand};
    }

    // Window size and window axis (position in update_window_dims) of every operand dim.
    std::vector<int64_t> window(rank, 1), window_axis(rank, -1);
    for (int64_t d = 0, j = 0; d < rank; ++d) {
        FRONT_END_OP_CONVERSION_CHECK(static_cast<int64_t>(data_shape[d]) < kIndexLimit,
                                      "STABLEHLO_SCATTER: operand dimensions of 2^30 or more are not supported");
        if (contains(iwd, d))
            continue;
        const auto& dim = updates_pshape[uwd[j]];
        FRONT_END_OP_CONVERSION_CHECK(dim.is_static() && dim.get_length() < kIndexLimit,
                                      "STABLEHLO_SCATTER: update window dims must be static and smaller than 2^30");
        window[d] = dim.get_length();
        window_axis[d] = j++;
    }

    // Trailing operand dims that are not indexed and that every window covers completely need no index.
    int64_t depth = rank;
    while (depth > 0 && !contains(sdod, depth - 1) && window_axis[depth - 1] >= 0 &&
           window[depth - 1] == static_cast<int64_t>(data_shape[depth - 1])) {
        --depth;
    }
    // Window axes of the leading dims come first in update_window_dims.
    std::vector<int64_t> lead_window_shape;
    for (int64_t d = 0; d < depth; ++d) {
        if (window_axis[d] >= 0)
            lead_window_shape.push_back(window[d]);
    }
    const auto num_lead_windows = static_cast<int64_t>(lead_window_shape.size());

    // Updates: [scatter dims..., window dims...].
    std::vector<int64_t> updates_perm;
    for (int64_t d = 0; d < updates_rank; ++d) {
        if (!contains(uwd, d))
            updates_perm.push_back(d);
    }
    updates_perm.insert(updates_perm.end(), uwd.begin(), uwd.end());
    std::vector<int64_t> identity_perm(updates_rank);
    std::iota(identity_perm.begin(), identity_perm.end(), 0);
    if (updates_perm != identity_perm) {
        updates = std::make_shared<v1::Transpose>(updates, i64_const(updates_perm));
    }

    // Indices: [scatter dims..., index vector] in i32. i64 indices are bounded to +-kIndexLimit before narrowing,
    // so out-of-range values stay out of bounds.
    if (ivd == indices_rank) {
        indices = std::make_shared<v0::Unsqueeze>(indices, i64_const({indices_rank}));
    } else if (ivd != indices_rank - 1) {
        std::vector<int64_t> perm;
        for (int64_t d = 0; d < indices_rank; ++d) {
            if (d != ivd)
                perm.push_back(d);
        }
        perm.push_back(ivd);
        indices = std::make_shared<v1::Transpose>(indices, i64_const(perm));
    }
    if (index_type != element::i32) {
        // Bound i64 indices before narrowing to i32, so out-of-range values stay out of bounds (and are
        // skipped) instead of wrapping into range. Operand dims are below kIndexLimit.
        indices = std::make_shared<v1::Minimum>(
            std::make_shared<v1::Maximum>(indices, v0::Constant::create(index_type, Shape{}, {-kIndexLimit})),
            v0::Constant::create(index_type, Shape{}, {kIndexLimit}));
        indices = std::make_shared<v0::Convert>(indices, element::i32);
    }

    // Start position in the leading operand dims: [scatter dims..., depth].
    Output<Node> start = indices;
    std::vector<int64_t> select(depth, 0), mask(depth, 0);
    bool direct = num_index == depth;
    for (int64_t k = 0; k < num_index; ++k) {
        select[sdod[k]] = k;
        mask[sdod[k]] = 1;
        direct = direct && sdod[k] == k;
    }
    if (!direct) {
        start = std::make_shared<v8::Gather>(start, i32_const(select), i32_const({-1}), 0);
        if (num_index < depth) {
            start = std::make_shared<v1::Multiply>(start, i32_const(mask));
        }
    }

    // Expand every start position over the window positions of the leading dims:
    // [scatter dims..., leading window dims..., depth].
    Output<Node> full_index = start;
    if (num_lead_windows > 0) {
        std::vector<int64_t> axes(num_lead_windows);
        std::iota(axes.begin(), axes.end(), num_batch);
        full_index = std::make_shared<v0::Clamp>(full_index,
                                                 static_cast<double>(-kIndexLimit),
                                                 static_cast<double>(kIndexLimit));
        full_index = std::make_shared<v0::Unsqueeze>(full_index, i64_const(axes));
        const auto lead_window_shape_const = i64_const(lead_window_shape);
        const auto zero = v0::Constant::create(element::i32, Shape{}, {0});
        const auto one = v0::Constant::create(element::i32, Shape{}, {1});
        OutputVector offsets;
        for (int64_t d = 0; d < depth; ++d) {
            Output<Node> offset = zero;
            if (window_axis[d] >= 0) {
                std::vector<int64_t> range_shape(num_lead_windows, 1);
                range_shape[window_axis[d]] = window[d];
                auto range = std::make_shared<v4::Range>(zero,
                                                         v0::Constant::create(element::i32, Shape{}, {window[d]}),
                                                         one,
                                                         element::i32)
                                 ->output(0);
                offset = std::make_shared<v1::Reshape>(range, i64_const(range_shape), false);
            }
            offset = std::make_shared<v3::Broadcast>(offset, lead_window_shape_const);
            offsets.push_back(std::make_shared<v0::Unsqueeze>(offset, i64_const({-1})));
        }
        full_index = std::make_shared<v1::Add>(full_index, std::make_shared<v0::Concat>(offsets, -1));
    }

    // In-bounds mask per index row: [scatter dims..., leading window dims...]. Trailing dims are always
    // in bounds, so this is exact per element. No guard is needed if it folds to all-true constants.
    std::vector<int64_t> lead_dims(data_shape.begin(), data_shape.begin() + depth);
    const auto in_bounds =
        std::make_shared<v1::LogicalAnd>(std::make_shared<v1::GreaterEqual>(full_index, i32_const({0})),
                                         std::make_shared<v1::Less>(full_index, i32_const(lead_dims)));
    const auto valid = std::make_shared<v1::ReduceLogicalAnd>(in_bounds, i64_const({-1}), false);
    bool guard = true;
    if (const auto valid_const = ov::util::get_constant_from_source(valid)) {
        const auto values = valid_const->cast_vector<int32_t>();
        guard = !std::all_of(values.begin(), values.end(), [](int32_t v) {
            return v != 0;
        });
    }

    Output<Node> data = operand;
    // Out-of-bounds rows are redirected into one extra slice appended to the operand, which is sliced off after
    // the scatter. The slice is added along the largest indexed dimension to keep it small (e.g. not along a
    // batch dimension of size 1).
    const auto pad_axis = static_cast<int64_t>(
        std::distance(data_shape.begin(), std::max_element(data_shape.begin(), data_shape.begin() + depth)));
    if (guard) {
        std::vector<int64_t> pads_end(rank, 0), trash(depth, 0);
        pads_end[pad_axis] = 1;
        trash[pad_axis] = static_cast<int64_t>(data_shape[pad_axis]);
        data = std::make_shared<v12::Pad>(data,
                                          i64_const(std::vector<int64_t>(rank, 0)),
                                          i64_const(pads_end),
                                          PadMode::CONSTANT);
        full_index = std::make_shared<v1::Select>(std::make_shared<v0::Unsqueeze>(valid, i64_const({-1})),
                                                  full_index,
                                                  i32_const(trash));
    }

    // The out-of-bounds rows redirected into the extra slice may repeat: ScatterNDUpdate-15 allows duplicate
    // indices (only their order is undefined), ScatterNDUpdate-3 does not.
    Output<Node> result = std::make_shared<v15::ScatterNDUpdate>(data, full_index, updates, reduction);
    if (guard) {
        result = std::make_shared<v8::Slice>(result,
                                             i64_const({0}),
                                             i64_const({static_cast<int64_t>(data_shape[pad_axis])}),
                                             i64_const({1}),
                                             i64_const({pad_axis}));
    }
    result.get_node()->set_friendly_name(node.get_name());
    return {result};
}

}  // namespace ov::frontend::tensorflow_lite::op
