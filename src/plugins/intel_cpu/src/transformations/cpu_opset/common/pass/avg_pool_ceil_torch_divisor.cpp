// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "avg_pool_ceil_torch_divisor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/interval.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/strides.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace {

using ov::op::RoundingType;

// Pooling attributes of one spatial axis.
struct Axis {
    int64_t kernel;
    int64_t stride;
    int64_t dilation;
    int64_t pad_begin;
    int64_t pad_end;
};

// Distance from the first to the last tap of a window, plus one.
int64_t dilated_span(const Axis& axis) {
    return (axis.kernel - 1) * axis.dilation + 1;
}

// Number of CEIL_TORCH windows along an axis: ceil rounding, minus a last window that would start in the
// right padding.
int64_t ceil_torch_outputs(int64_t size, const Axis& axis) {
    const int64_t room = size + axis.pad_begin + axis.pad_end - dilated_span(axis);
    const int64_t outputs = (room + axis.stride - 1) / axis.stride + 1;
    const bool last_starts_in_right_padding =
        size + axis.pad_begin > 0 && (outputs - 1) * axis.stride >= size + axis.pad_begin;
    return last_starts_in_right_padding ? outputs - 1 : outputs;
}

// Only the last window can reach past the explicit padding (into the ceil overhang); windows start in order.
bool last_window_overhangs(int64_t size, const Axis& axis) {
    const int64_t last_start = (ceil_torch_outputs(size, axis) - 1) * axis.stride - axis.pad_begin;
    return last_start + dilated_span(axis) > size + axis.pad_end;
}

// Whether some input size the dimension allows (static, bounded or unbounded) gives a last window that reaches
// past the explicit padding.
bool axis_can_overhang(const ov::Dimension& size, const Axis& axis) {
    // The last kept window starts at or before the last input position, so it ends at or before
    // size - 1 + span. Explicit padding of span - 1 or more then covers it for every input size.
    if (axis.pad_end >= dilated_span(axis) - 1) {
        return false;
    }
    // Smaller inputs leave no room for a single window and are rejected by shape inference.
    const int64_t smallest_valid = dilated_span(axis) - axis.pad_begin - axis.pad_end;
    const int64_t first = std::max(size.get_interval().get_min_val(), smallest_valid);
    const int64_t last = size.get_interval().get_max_val();
    // Growing the input by `stride` adds one window and leaves the last one in the same place relative to the
    // end of the padding, so the cases repeat every `stride` sizes. A range holding `stride` sizes meets all of
    // them: with stride 1 the last window always ends exactly at the padding, above 1 some size overhangs.
    if (last - first >= axis.stride - 1) {
        return axis.stride > 1;
    }
    // Fewer sizes than that (a static size included): check each one.
    for (int64_t candidate = first; candidate <= last; candidate++) {
        if (last_window_overhangs(candidate, axis)) {
            return true;
        }
    }
    return false;
}

// Real input positions / padded positions covered by the window starting at `start`.
// Positions beyond `size + pad_end` (the ceil overhang) belong to neither.
float window_ratio(int64_t start, int64_t size, const Axis& axis) {
    int64_t real = 0;
    int64_t padded = 0;
    for (int64_t tap = 0; tap < axis.kernel; tap++) {
        const int64_t position = start + tap * axis.dilation;
        real += (position >= 0 && position < size) ? 1 : 0;
        padded += (position < size + axis.pad_end) ? 1 : 0;
    }
    return static_cast<float>(real) / static_cast<float>(padded);
}

// Ratio of every window along one static axis.
std::vector<float> axis_ratios(int64_t size, const Axis& axis) {
    const int64_t outputs = ceil_torch_outputs(size, axis);
    std::vector<float> ratios;
    ratios.reserve(static_cast<size_t>(outputs));
    for (int64_t index = 0; index < outputs; index++) {
        ratios.push_back(window_ratio(index * axis.stride - axis.pad_begin, size, axis));
    }
    return ratios;
}

bool all_ones(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return value == 1.0F;
    });
}

bool contains_zero(const std::vector<float>& values) {
    return std::find(values.begin(), values.end(), 0.0F) != values.end();
}

// Empty dilations are valid for AvgPool-16 and mean "no dilation"; AvgPool-14 has none.
ov::Strides dilations_of(const ov::op::util::AvgPoolBase& pool) {
    const auto* pool_v16 = ov::as_type<const ov::op::v16::AvgPool>(&pool);
    ov::Strides dilations = pool_v16 ? pool_v16->get_dilations() : ov::Strides{};
    dilations.resize(pool.get_kernel().size(), 1);
    return dilations;
}

std::vector<Axis> pooling_axes(const ov::op::util::AvgPoolBase& pool) {
    const auto dilations = dilations_of(pool);
    std::vector<Axis> axes;
    axes.reserve(pool.get_kernel().size());
    for (size_t axis = 0; axis < pool.get_kernel().size(); axis++) {
        axes.push_back(Axis{static_cast<int64_t>(pool.get_kernel()[axis]),
                            static_cast<int64_t>(pool.get_strides()[axis]),
                            static_cast<int64_t>(dilations[axis]),
                            static_cast<int64_t>(pool.get_pads_begin()[axis]),
                            static_cast<int64_t>(pool.get_pads_end()[axis])});
    }
    return axes;
}

bool has_non_zero_padding(const ov::op::util::AvgPoolBase& pool) {
    const auto non_zero = [](size_t pad) {
        return pad != 0;
    };
    return std::any_of(pool.get_pads_begin().begin(), pool.get_pads_begin().end(), non_zero) ||
           std::any_of(pool.get_pads_end().begin(), pool.get_pads_end().end(), non_zero);
}

// AvgPool with exclude_pad requires every padding to be smaller than the dilated kernel span, so the rewrite
// is only valid when it holds.
// AvgPoolCeilTorchLargePadding handles larger padding before this pass runs.
bool padding_smaller_than_kernel(const std::vector<Axis>& axes) {
    return std::all_of(axes.begin(), axes.end(), [](const Axis& axis) {
        return dilated_span(axis) > axis.pad_begin && dilated_span(axis) > axis.pad_end;
    });
}

// Pattern predicate for the pool geometry: the rewrite is valid (padding smaller than the kernel) and needed
// (explicit padding is counted and some window can reach past it).
bool divisor_needs_correction(const ov::Output<ov::Node>& output) {
    const auto pool = ov::as_type_ptr<ov::op::util::AvgPoolBase>(output.get_node_shared_ptr());
    // the matcher checks a node's predicate before its inputs' predicates, so the input rank is not known here yet
    if (!pool || pool->get_input_partial_shape(0).rank().is_dynamic() || !has_non_zero_padding(*pool)) {
        return false;
    }
    const auto axes = pooling_axes(*pool);
    if (!padding_smaller_than_kernel(axes)) {
        return false;
    }
    const auto& data_shape = pool->get_input_partial_shape(0);
    for (size_t axis = 0; axis < axes.size(); axis++) {
        if (axis_can_overhang(data_shape[axis + 2], axes[axis])) {
            return true;
        }
    }
    return false;
}

bool spatial_dims_static(const ov::PartialShape& shape) {
    return std::all_of(shape.begin() + 2, shape.end(), [](const ov::Dimension& dim) {
        return dim.is_static();
    });
}

std::vector<int64_t> with_batch_and_channel(const ov::Shape& spatial) {
    std::vector<int64_t> values{0, 0};
    values.insert(values.end(), spatial.begin(), spatial.end());
    return values;
}

// A window whose taps all land in explicit padding (possible only with dilation) has no real positions. The
// exclude_pad pool computes 0/0 = NaN for it and multiplying by its ratio 0 keeps the NaN, but its include-pad
// average is 0: select 0 wherever the ratio is 0.
ov::Output<ov::Node> zero_empty_windows(const ov::Output<ov::Node>& value,
                                        const ov::Output<ov::Node>& ratio,
                                        ov::NodeVector& new_nodes) {
    const auto zero = ov::op::v0::Constant::create(value.get_element_type(), {}, {0.0F});
    const auto has_real_positions = std::make_shared<ov::op::v1::Greater>(ratio, zero);
    const auto selected = std::make_shared<ov::op::v1::Select>(has_real_positions, value, zero);
    new_nodes.insert(new_nodes.end(), {has_real_positions, selected});
    return selected;
}

// Static spatial shape: the ratio of a window is the product of its per-axis ratios, so multiply by one small
// constant per axis, shaped [1, 1, ..., outputs on this axis, ..., 1]. Axes whose ratios are all 1 are skipped,
// and no constant of the full output size is built.
ov::Output<ov::Node> apply_static_ratios(const ov::Output<ov::Node>& exclude_pad_pool,
                                         const ov::PartialShape& data_shape,
                                         const std::vector<Axis>& axes,
                                         ov::NodeVector& new_nodes) {
    const auto rank = static_cast<size_t>(data_shape.rank().get_length());
    ov::Output<ov::Node> result = exclude_pad_pool;
    for (size_t axis = 0; axis < axes.size(); axis++) {
        const auto ratios = axis_ratios(data_shape[axis + 2].get_length(), axes[axis]);
        if (all_ones(ratios)) {
            continue;
        }
        ov::Shape factor_shape(rank, 1);
        factor_shape[axis + 2] = ratios.size();
        const auto factor = ov::op::v0::Constant::create(result.get_element_type(), factor_shape, ratios);
        const auto multiply = std::make_shared<ov::op::v1::Multiply>(result, factor);
        new_nodes.insert(new_nodes.end(), {factor, multiply});
        result = contains_zero(ratios) ? zero_empty_windows(multiply, factor, new_nodes) : multiply;
    }
    return result;
}

// Dynamic spatial shape: compute the ratio in the graph by pooling a [1, 1, spatial] tensor of ones that is
// zero-padded by the explicit pads, with exclude_pad (so only the ceil overhang is left out of the divisor).
ov::Output<ov::Node> apply_dynamic_ratio(const ov::Output<ov::Node>& exclude_pad_pool,
                                         const ov::op::util::AvgPoolBase& pool,
                                         const std::vector<Axis>& axes,
                                         ov::NodeVector& new_nodes) {
    using ov::op::v0::Constant;
    const auto i64 = ov::element::i64;
    const auto data = pool.input_value(0);
    const auto rank = static_cast<int64_t>(data.get_partial_shape().rank().get_length());
    const ov::Shape no_pads(pool.get_kernel().size(), 0);

    const auto data_shape = std::make_shared<ov::op::v3::ShapeOf>(data, i64);
    const auto spatial_shape = std::make_shared<ov::op::v8::Slice>(data_shape,
                                                                   Constant::create(i64, {1}, {2}),
                                                                   Constant::create(i64, {1}, {rank}),
                                                                   Constant::create(i64, {1}, {1}));
    const auto ones_shape =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{Constant::create(i64, {2}, {1, 1}), spatial_shape}, 0);
    const auto ones =
        std::make_shared<ov::op::v3::Broadcast>(Constant::create(ov::element::f32, {}, {1.0F}), ones_shape);
    const auto pads_begin = with_batch_and_channel(pool.get_pads_begin());
    const auto pads_end = with_batch_and_channel(pool.get_pads_end());
    const auto padded_ones = std::make_shared<ov::op::v1::Pad>(ones,
                                                               Constant::create(i64, {pads_begin.size()}, pads_begin),
                                                               Constant::create(i64, {pads_end.size()}, pads_end),
                                                               Constant::create(ov::element::f32, {}, {0.0F}),
                                                               ov::op::PadMode::CONSTANT);
    const auto ratio_pool = std::make_shared<ov::op::v16::AvgPool>(padded_ones,
                                                                   pool.get_strides(),
                                                                   dilations_of(pool),
                                                                   no_pads,
                                                                   no_pads,
                                                                   pool.get_kernel(),
                                                                   true,
                                                                   RoundingType::CEIL_TORCH,
                                                                   ov::op::PadType::EXPLICIT);
    // on the padded tensor CEIL_TORCH may keep one extra last window; cut to the real output size
    const auto output_shape = std::make_shared<ov::op::v3::ShapeOf>(exclude_pad_pool, i64);
    const auto ratio_f32 = std::make_shared<ov::op::v8::Slice>(
        ratio_pool,
        Constant::create(i64, {static_cast<size_t>(rank)}, std::vector<int64_t>(rank, 0)),
        output_shape,
        Constant::create(i64, {static_cast<size_t>(rank)}, std::vector<int64_t>(rank, 1)));
    // plain Convert: ConvertLike is lowered earlier in the pipeline and has no CPU implementation
    const auto ratio = std::make_shared<ov::op::v0::Convert>(ratio_f32, exclude_pad_pool.get_element_type());
    const auto multiply = std::make_shared<ov::op::v1::Multiply>(exclude_pad_pool, ratio);
    new_nodes.insert(new_nodes.end(),
                     {data_shape,
                      spatial_shape,
                      ones_shape,
                      ones,
                      padded_ones,
                      ratio_pool,
                      output_shape,
                      ratio_f32,
                      ratio,
                      multiply});

    // without dilation every window touches the input (padding is smaller than the kernel), so none is empty
    const bool dilated = std::any_of(axes.begin(), axes.end(), [](const Axis& axis) {
        return axis.dilation > 1;
    });
    return dilated ? zero_empty_windows(multiply, ratio, new_nodes) : multiply;
}

}  // namespace

ov::intel_cpu::AvgPoolCeilTorchDivisor::AvgPoolCeilTorchDivisor() {
    MATCHER_SCOPE(AvgPoolCeilTorchDivisor);
    namespace pattern = ov::pass::pattern;
    auto data_m = pattern::any_input(pattern::has_static_rank());
    // f64 too: this pass runs before ConvertPrecision lowers f64 to f32, and the nodes it adds take the pool's
    // type, so they are lowered with it
    auto pool_m = pattern::wrap_type<ov::op::v14::AvgPool, ov::op::v16::AvgPool>(
        {data_m},
        pattern::type_matches_any({ov::element::f64, ov::element::f32, ov::element::f16, ov::element::bf16}) &&
            pattern::attrs_match({{"exclude-pad", false}, {"rounding_type", "ceil_torch"}, {"auto_pad", "explicit"}}) &&
            pattern::op::Predicate(&divisor_needs_correction, "divisor_needs_correction"));

    ov::matcher_pass_callback callback = [pool_m](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto pool = ov::as_type_ptr<ov::op::util::AvgPoolBase>(pattern_map.at(pool_m).get_node_shared_ptr());
        OPENVINO_ASSERT(pool, "AvgPoolCeilTorchDivisor matched a node that is not an AvgPool");
        const auto& data_shape = pool->get_input_partial_shape(0);
        const auto axes = pooling_axes(*pool);

        // average over real input positions only: every executor agrees on exclude_pad semantics
        const auto exclude_pad_pool = std::make_shared<ov::op::v16::AvgPool>(pool->input_value(0),
                                                                             pool->get_strides(),
                                                                             dilations_of(*pool),
                                                                             pool->get_pads_begin(),
                                                                             pool->get_pads_end(),
                                                                             pool->get_kernel(),
                                                                             true,
                                                                             RoundingType::CEIL_TORCH,
                                                                             ov::op::PadType::EXPLICIT);
        ov::NodeVector new_nodes{exclude_pad_pool};
        const auto result = spatial_dims_static(data_shape)
                                ? apply_static_ratios(exclude_pad_pool, data_shape, axes, new_nodes)
                                : apply_dynamic_ratio(exclude_pad_pool, *pool, axes, new_nodes);

        result.get_node_shared_ptr()->set_friendly_name(pool->get_friendly_name());
        ov::copy_runtime_info(pool, new_nodes);
        ov::replace_node(pool, result.get_node_shared_ptr());
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(pool_m, matcher_name);
    this->register_matcher(m, callback);
}

ov::intel_cpu::AvgPoolCeilTorchLargePadding::AvgPoolCeilTorchLargePadding() {
    MATCHER_SCOPE(AvgPoolCeilTorchLargePadding);
    namespace pattern = ov::pass::pattern;
    auto pool_m = pattern::wrap_type<ov::op::v14::AvgPool, ov::op::v16::AvgPool>(
        {pattern::any_input(pattern::has_static_rank())},
        pattern::type_matches_any({ov::element::f64, ov::element::f32, ov::element::f16, ov::element::bf16}) &&
            pattern::attrs_match({{"exclude-pad", false}, {"rounding_type", "ceil_torch"}, {"auto_pad", "explicit"}}) &&
            pattern::op::Predicate(
                [](const ov::Output<ov::Node>& output) {
                    const auto pool = ov::as_type_ptr<ov::op::util::AvgPoolBase>(output.get_node_shared_ptr());
                    const auto& shape = pool->get_input_partial_shape(0);
                    if (shape.rank().is_dynamic()) {
                        return false;
                    }
                    const auto axes = pooling_axes(*pool);
                    if (padding_smaller_than_kernel(axes)) {
                        return false;
                    }
                    for (size_t axis = 0; axis < axes.size(); ++axis) {
                        if (axis_can_overhang(shape[axis + 2], axes[axis])) {
                            return true;
                        }
                    }
                    return false;
                },
                "large_padding_overhang"));
    ov::matcher_pass_callback callback = [pool_m](pattern::Matcher& matcher) {
        using ov::op::v0::Constant;
        const auto pool = ov::as_type_ptr<ov::op::util::AvgPoolBase>(
            matcher.get_pattern_value_map().at(pool_m).get_node_shared_ptr());
        OPENVINO_ASSERT(pool, "Expected AvgPool");
        const auto axes = pooling_axes(*pool);
        const auto rank = static_cast<size_t>(pool->get_input_partial_shape(0).rank().get_length());
        const auto i64 = ov::element::i64;
        const auto begin = with_batch_and_channel(pool->get_pads_begin());
        const auto end = with_batch_and_channel(pool->get_pads_end());
        const auto padded =
            std::make_shared<ov::op::v1::Pad>(pool->input_value(0),
                                              Constant::create(i64, {rank}, begin),
                                              Constant::create(i64, {rank}, end),
                                              Constant::create(pool->get_output_element_type(0), {}, {0}),
                                              ov::op::PadMode::CONSTANT);
        const ov::Shape no_pads(axes.size(), 0);
        const auto average = std::make_shared<ov::op::v16::AvgPool>(padded,
                                                                    pool->get_strides(),
                                                                    dilations_of(*pool),
                                                                    no_pads,
                                                                    no_pads,
                                                                    pool->get_kernel(),
                                                                    true,
                                                                    RoundingType::CEIL_TORCH,
                                                                    ov::op::PadType::EXPLICIT);

        const auto shape = std::make_shared<ov::op::v3::ShapeOf>(pool->input_value(0), i64);
        const auto spatial = std::make_shared<ov::op::v8::Slice>(shape,
                                                                 Constant::create(i64, {1}, {2}),
                                                                 Constant::create(i64, {1}, {rank}),
                                                                 Constant::create(i64, {1}, {1}));
        std::vector<int64_t> offsets;
        offsets.reserve(axes.size());
        for (const auto& axis : axes) {
            offsets.push_back(axis.pad_begin + axis.pad_end - dilated_span(axis) + axis.stride - 1);
        }
        const auto one = Constant::create(i64, {}, {1});
        const auto strides = Constant::create(i64, {axes.size()}, pool->get_strides());
        const auto numerator =
            std::make_shared<ov::op::v1::Add>(spatial, Constant::create(i64, {axes.size()}, offsets));
        const auto quotient = std::make_shared<ov::op::v1::Divide>(numerator, strides, true);
        const auto ceil_outputs = std::make_shared<ov::op::v1::Add>(quotient, one);
        const auto last_index = std::make_shared<ov::op::v1::Subtract>(ceil_outputs, one);
        const auto last_start = std::make_shared<ov::op::v1::Multiply>(last_index, strides);
        const auto input_end =
            std::make_shared<ov::op::v1::Add>(spatial, Constant::create(i64, {axes.size()}, pool->get_pads_begin()));
        // Core shape inference retains the ceil dimension when input + pad_begin is zero.
        const auto positive_input_end =
            std::make_shared<ov::op::v1::Greater>(input_end, Constant::create(i64, {}, {0}));
        const auto starts_in_padding = std::make_shared<ov::op::v1::GreaterEqual>(last_start, input_end);
        const auto drop_last = std::make_shared<ov::op::v1::LogicalAnd>(positive_input_end, starts_in_padding);
        const auto drop_count = std::make_shared<ov::op::v0::Convert>(drop_last, i64);
        const auto outputs = std::make_shared<ov::op::v1::Subtract>(ceil_outputs, drop_count);
        const auto batch_channel = std::make_shared<ov::op::v8::Slice>(shape,
                                                                       Constant::create(i64, {1}, {0}),
                                                                       Constant::create(i64, {1}, {2}),
                                                                       Constant::create(i64, {1}, {1}));
        const auto output_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch_channel, outputs}, 0);
        const auto result =
            std::make_shared<ov::op::v8::Slice>(average,
                                                Constant::create(i64, {rank}, std::vector<int64_t>(rank, 0)),
                                                output_shape,
                                                Constant::create(i64, {rank}, std::vector<int64_t>(rank, 1)));
        result->set_friendly_name(pool->get_friendly_name());
        ov::copy_runtime_info(pool,
                              ov::NodeVector{padded,
                                             average,
                                             shape,
                                             spatial,
                                             numerator,
                                             quotient,
                                             ceil_outputs,
                                             last_index,
                                             last_start,
                                             input_end,
                                             positive_input_end,
                                             starts_in_padding,
                                             drop_last,
                                             drop_count,
                                             outputs,
                                             batch_channel,
                                             output_shape,
                                             result});
        ov::replace_node(pool, result);
        return true;
    };
    register_matcher(std::make_shared<pattern::Matcher>(pool_m, matcher_name), callback);
}
