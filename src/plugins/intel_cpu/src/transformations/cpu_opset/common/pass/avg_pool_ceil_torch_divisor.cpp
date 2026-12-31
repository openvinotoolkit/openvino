// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "avg_pool_ceil_torch_divisor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/interval.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/strides.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/node_registry.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/math_util.hpp"
#include "transformations/utils/utils.hpp"

namespace {

using ov::op::RoundingType;
using ov::op::util::AvgPoolBase;

// Attributes, dilated kernel spans and input sizes the pass works with are at most this value. The geometry below
// adds up to five of them, which stays inside int64_t. Larger values are far beyond any real tensor; pools with
// them are left unchanged.
constexpr int64_t max_geometry_value = int64_t{1} << 60;

// A range of input sizes wider than this is not checked size by size (see axis_can_overhang).
constexpr int64_t max_checked_sizes = 1024;

// Pooling attributes of one spatial axis, and the span of its dilated kernel: the distance from the first to the
// last tap of a window, plus one.
struct Axis {
    int64_t kernel;
    int64_t stride;
    int64_t dilation;
    int64_t pad_begin;
    int64_t pad_end;
    int64_t span;
};

// The attributes of one spatial axis, or nothing when the kernel, stride or dilation is 0, or an attribute or the
// dilated kernel span is above max_geometry_value.
std::optional<Axis> make_axis(size_t kernel, size_t stride, size_t dilation, size_t pad_begin, size_t pad_end) {
    // compared as 64-bit values: the limit does not fit in a 32-bit size_t
    const auto in_range = [](uint64_t value) {
        return value <= static_cast<uint64_t>(max_geometry_value);
    };
    const std::array<size_t, 5> values{kernel, stride, dilation, pad_begin, pad_end};
    if (kernel == 0 || stride == 0 || dilation == 0 || !std::all_of(values.begin(), values.end(), in_range)) {
        return std::nullopt;
    }
    Axis axis{static_cast<int64_t>(kernel),
              static_cast<int64_t>(stride),
              static_cast<int64_t>(dilation),
              static_cast<int64_t>(pad_begin),
              static_cast<int64_t>(pad_end),
              0};
    // span = (kernel - 1) * dilation + 1; the product of two values up to the limit can overflow
    if (ov::util::mul_overflow(axis.kernel - 1, axis.dilation, axis.span) ||
        ov::util::add_overflow(axis.span, int64_t{1}, axis.span) || axis.span > max_geometry_value) {
        return std::nullopt;
    }
    return axis;
}

// Number of CEIL_TORCH windows along an axis: ceil rounding, minus a last window that would start in the
// right padding.
int64_t ceil_torch_outputs(int64_t size, const Axis& axis) {
    const int64_t room = size + axis.pad_begin + axis.pad_end - axis.span;
    const int64_t outputs = (room + axis.stride - 1) / axis.stride + 1;
    const bool last_starts_in_right_padding = (outputs - 1) * axis.stride >= size + axis.pad_begin;
    return last_starts_in_right_padding ? outputs - 1 : outputs;
}

// Only the last window can reach past the explicit padding (into the ceil overhang); windows start in order.
bool last_window_overhangs(int64_t size, const Axis& axis) {
    const int64_t last_start = (ceil_torch_outputs(size, axis) - 1) * axis.stride - axis.pad_begin;
    return last_start + axis.span > size + axis.pad_end;
}

// Whether some input size the dimension allows (static, bounded or unbounded) gives a last window that reaches
// past the explicit padding.
bool axis_can_overhang(const ov::Dimension& size, const Axis& axis) {
    // The last kept window starts at or before the last input position, so it ends at or before
    // size - 1 + span. Explicit padding of span - 1 or more then covers it for every input size.
    if (axis.pad_end >= axis.span - 1) {
        return false;
    }
    // Smaller inputs leave no room for a single window and are rejected by shape inference.
    const int64_t smallest_valid = axis.span - axis.pad_begin - axis.pad_end;
    const int64_t first = std::max(size.get_interval().get_min_val(), smallest_valid);
    const int64_t last = size.get_interval().get_max_val();
    // Growing the input by `stride` adds one window and leaves the last one in the same place relative to the
    // end of the padding, so the cases repeat every `stride` sizes. A range holding `stride` sizes meets all of
    // them: with stride 1 the last window always ends exactly at the padding, above 1 some size overhangs.
    if (last - first >= axis.stride - 1) {
        return axis.stride > 1;
    }
    // A range this wide with fewer sizes than the stride needs a very large stride. Rather than check each size,
    // assume one overhangs: the range is dynamic, and the dynamic rewrite is right for every size.
    if (last - first >= max_checked_sizes) {
        return true;
    }
    // Fewer sizes than that (a static size included): check each one.
    for (int64_t candidate = first; candidate <= last; candidate++) {
        if (last_window_overhangs(candidate, axis)) {
            return true;
        }
    }
    return false;
}

// Number of taps at positions below `limit` in the window starting at `start`. Taps are `dilation` apart, so they
// are counted with a division; visiting each one would cost outputs * kernel steps at model compilation.
int64_t taps_below(int64_t limit, int64_t start, const Axis& axis) {
    if (limit <= start) {
        return 0;
    }
    return std::min(axis.kernel, (limit - start - 1) / axis.dilation + 1);
}

// Real input positions / padded positions covered by the window starting at `start`.
// Positions beyond `size + pad_end` (the ceil overhang) belong to neither.
float window_ratio(int64_t start, int64_t size, const Axis& axis) {
    const int64_t real = taps_below(size, start, axis) - taps_below(0, start, axis);
    const int64_t padded = taps_below(size + axis.pad_end, start, axis);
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
ov::Strides dilations_of(const AvgPoolBase& pool) {
    const auto* pool_v16 = ov::as_type<const ov::op::v16::AvgPool>(&pool);
    ov::Strides dilations = pool_v16 ? pool_v16->get_dilations() : ov::Strides{};
    dilations.resize(pool.get_kernel().size(), 1);
    return dilations;
}

// Attributes of every spatial axis, or nothing when one of them is out of range (see make_axis).
std::optional<std::vector<Axis>> pooling_axes(const AvgPoolBase& pool) {
    const auto dilations = dilations_of(pool);
    std::vector<Axis> axes;
    axes.reserve(pool.get_kernel().size());
    for (size_t index = 0; index < pool.get_kernel().size(); index++) {
        const auto axis = make_axis(pool.get_kernel()[index],
                                    pool.get_strides()[index],
                                    dilations[index],
                                    pool.get_pads_begin()[index],
                                    pool.get_pads_end()[index]);
        if (!axis) {
            return std::nullopt;
        }
        axes.push_back(*axis);
    }
    return axes;
}

bool has_non_zero_padding(const AvgPoolBase& pool) {
    const auto non_zero = [](size_t pad) {
        return pad != 0;
    };
    return std::any_of(pool.get_pads_begin().begin(), pool.get_pads_begin().end(), non_zero) ||
           std::any_of(pool.get_pads_end().begin(), pool.get_pads_end().end(), non_zero);
}

// The smallest size each spatial dimension allows is at most max_geometry_value.
bool spatial_sizes_in_range(const ov::PartialShape& shape) {
    return std::all_of(shape.begin() + 2, shape.end(), [](const ov::Dimension& dim) {
        return dim.get_min_length() <= max_geometry_value;
    });
}

// AvgPool with exclude_pad requires every padding to be smaller than the dilated kernel span, so the rewrite
// is only valid when it holds. Pools with larger padding keep their divisor (see #39847): ONNX Runtime and
// PyTorch reject such padding, so models made for them do not have it.
bool padding_smaller_than_kernel(const std::vector<Axis>& axes) {
    return std::all_of(axes.begin(), axes.end(), [](const Axis& axis) {
        return axis.span > axis.pad_begin && axis.span > axis.pad_end;
    });
}

// Pattern predicate for the pool geometry: the rewrite is valid (padding smaller than the kernel, values in
// range) and needed (explicit padding is counted and some window can reach past it).
bool divisor_needs_correction(const ov::Output<ov::Node>& output) {
    const auto pool = ov::as_type_ptr<AvgPoolBase>(output.get_node_shared_ptr());
    if (!pool) {
        return false;
    }
    // the matcher checks a node's predicate before its inputs' predicates, so the input rank is not known here yet
    const auto& data_shape = pool->get_input_partial_shape(0);
    if (data_shape.rank().is_dynamic() || !has_non_zero_padding(*pool) || !spatial_sizes_in_range(data_shape)) {
        return false;
    }
    const auto axes = pooling_axes(*pool);
    if (!axes || !padding_smaller_than_kernel(*axes)) {
        return false;
    }
    for (size_t axis = 0; axis < axes->size(); axis++) {
        if (axis_can_overhang(data_shape[axis + 2], (*axes)[axis])) {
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

// Pattern predicates that send a pool to the static or the dynamic matcher.
bool input_spatial_dims_static(const ov::Output<ov::Node>& output) {
    const auto& shape = output.get_node()->get_input_partial_shape(0);
    return shape.rank().is_static() && spatial_dims_static(shape);
}

bool input_spatial_dims_dynamic(const ov::Output<ov::Node>& output) {
    const auto& shape = output.get_node()->get_input_partial_shape(0);
    return shape.rank().is_static() && !spatial_dims_static(shape);
}

// The pools both matchers rewrite; `spatial_kind` picks static or dynamic spatial dims.
std::shared_ptr<ov::Node> ceil_torch_include_pad_pool(const ov::pass::pattern::op::Predicate& spatial_kind) {
    namespace pattern = ov::pass::pattern;
    auto data_m = pattern::any_input(pattern::has_static_rank());
    // f64 too: this pass runs before ConvertPrecision lowers f64 to f32, and the nodes it adds take the pool's
    // type, so they are lowered with it
    return pattern::wrap_type<ov::op::v14::AvgPool, ov::op::v16::AvgPool>(
        {data_m},
        pattern::type_matches_any({ov::element::f64, ov::element::f32, ov::element::f16, ov::element::bf16}) &&
            pattern::attrs_match({{"exclude-pad", false}, {"rounding_type", "ceil_torch"}, {"auto_pad", "explicit"}}) &&
            pattern::op::Predicate(&divisor_needs_correction, "divisor_needs_correction") && spatial_kind);
}

// The matched pool; the pattern only matches AvgPools.
std::shared_ptr<AvgPoolBase> matched_pool(ov::pass::pattern::Matcher& m, const std::shared_ptr<ov::Node>& pool_m) {
    const auto pool = ov::as_type_ptr<AvgPoolBase>(m.get_pattern_value_map().at(pool_m).get_node_shared_ptr());
    OPENVINO_ASSERT(pool, "AvgPoolCeilTorchDivisor matched a node that is not an AvgPool");
    return pool;
}

// The axes of the matched pool; the pattern only matches pools whose attributes are in range.
std::vector<Axis> matched_axes(const AvgPoolBase& pool) {
    auto axes = pooling_axes(pool);
    OPENVINO_ASSERT(axes, "AvgPoolCeilTorchDivisor matched a pool with out-of-range attributes");
    return *axes;
}

// The same pool with exclude_pad: it averages over real input positions only, and every executor agrees on that.
ov::Output<ov::Node> make_exclude_pad_pool(const AvgPoolBase& pool, ov::pass::NodeRegistry& registry) {
    return registry.make<ov::op::v16::AvgPool>(pool.input_value(0),
                                               pool.get_strides(),
                                               dilations_of(pool),
                                               pool.get_pads_begin(),
                                               pool.get_pads_end(),
                                               pool.get_kernel(),
                                               true,
                                               RoundingType::CEIL_TORCH,
                                               ov::op::PadType::EXPLICIT);
}

// Puts `result` in place of the pool. The nodes the matcher created take the pool's runtime info.
void replace_pool(const std::shared_ptr<AvgPoolBase>& pool,
                  const ov::Output<ov::Node>& result,
                  const ov::pass::NodeRegistry& registry) {
    result.get_node_shared_ptr()->set_friendly_name(pool->get_friendly_name());
    ov::copy_runtime_info(pool, registry.get());
    ov::replace_node(pool, result.get_node_shared_ptr());
}

std::vector<int64_t> with_batch_and_channel(const ov::Shape& spatial) {
    std::vector<int64_t> values{0, 0};
    values.insert(values.end(), spatial.begin(), spatial.end());
    return values;
}

// A window whose taps all land in explicit padding (possible only with dilation) has no real positions. The
// exclude_pad pool computes 0/0 = NaN for it and multiplying by its ratio 0 keeps the NaN, but its include-pad
// average is 0: select 0 wherever the ratio is 0. With a constant ratio the mask folds into a constant.
ov::Output<ov::Node> zero_empty_windows(const ov::Output<ov::Node>& value,
                                        const ov::Output<ov::Node>& ratio,
                                        ov::pass::NodeRegistry& registry) {
    const auto zero = registry.add(ov::op::v0::Constant::create(value.get_element_type(), {}, {0.0F}));
    const auto has_real_positions = registry.add(ov::op::util::make_try_fold<ov::op::v1::Greater>(ratio, zero));
    return registry.make<ov::op::v1::Select>(has_real_positions, value, zero);
}

// Static spatial shape: the ratio of a window is the product of its per-axis ratios, so multiply by one small
// constant per axis, shaped [1, 1, ..., outputs on this axis, ..., 1]. Axes whose ratios are all 1 are skipped,
// and no constant of the full output size is built.
ov::Output<ov::Node> apply_static_ratios(const ov::Output<ov::Node>& exclude_pad_pool,
                                         const ov::PartialShape& data_shape,
                                         const std::vector<Axis>& axes,
                                         ov::pass::NodeRegistry& registry) {
    const auto rank = static_cast<size_t>(data_shape.rank().get_length());
    ov::Output<ov::Node> result = exclude_pad_pool;
    for (size_t axis = 0; axis < axes.size(); axis++) {
        const auto ratios = axis_ratios(data_shape[axis + 2].get_length(), axes[axis]);
        if (all_ones(ratios)) {
            continue;
        }
        ov::Shape factor_shape(rank, 1);
        factor_shape[axis + 2] = ratios.size();
        const auto factor = registry.add(ov::op::v0::Constant::create(result.get_element_type(), factor_shape, ratios));
        const auto multiply = registry.make<ov::op::v1::Multiply>(result, factor);
        result = contains_zero(ratios) ? zero_empty_windows(multiply, factor, registry) : multiply;
    }
    return result;
}

// Dynamic spatial shape: compute the ratio in the graph by pooling a [1, 1, spatial] tensor of ones that is
// zero-padded by the explicit pads, with exclude_pad (so only the ceil overhang is left out of the divisor).
ov::Output<ov::Node> apply_dynamic_ratio(const ov::Output<ov::Node>& exclude_pad_pool,
                                         const AvgPoolBase& pool,
                                         const std::vector<Axis>& axes,
                                         ov::pass::NodeRegistry& registry) {
    using ov::op::v0::Constant;
    const auto i64 = ov::element::i64;
    const auto data = pool.input_value(0);
    const auto rank = static_cast<int64_t>(data.get_partial_shape().rank().get_length());
    const ov::Shape no_pads(pool.get_kernel().size(), 0);

    const auto data_shape = registry.make<ov::op::v3::ShapeOf>(data, i64);
    const auto spatial_shape = registry.make<ov::op::v8::Slice>(data_shape,
                                                                registry.add(Constant::create(i64, {1}, {2})),
                                                                registry.add(Constant::create(i64, {1}, {rank})),
                                                                registry.add(Constant::create(i64, {1}, {1})));
    const auto ones_shape = registry.make<ov::op::v0::Concat>(
        ov::OutputVector{registry.add(Constant::create(i64, {2}, {1, 1})), spatial_shape},
        0);
    const auto ones =
        registry.make<ov::op::v3::Broadcast>(registry.add(Constant::create(ov::element::f32, {}, {1.0F})), ones_shape);
    const auto pads_begin = with_batch_and_channel(pool.get_pads_begin());
    const auto pads_end = with_batch_and_channel(pool.get_pads_end());
    const auto padded_ones =
        registry.make<ov::op::v12::Pad>(ones,
                                        registry.add(Constant::create(i64, {pads_begin.size()}, pads_begin)),
                                        registry.add(Constant::create(i64, {pads_end.size()}, pads_end)),
                                        registry.add(Constant::create(ov::element::f32, {}, {0.0F})),
                                        ov::op::PadMode::CONSTANT);
    const auto ratio_pool = registry.make<ov::op::v16::AvgPool>(padded_ones,
                                                                pool.get_strides(),
                                                                dilations_of(pool),
                                                                no_pads,
                                                                no_pads,
                                                                pool.get_kernel(),
                                                                true,
                                                                RoundingType::CEIL_TORCH,
                                                                ov::op::PadType::EXPLICIT);
    // on the padded tensor CEIL_TORCH may keep one extra last window; cut to the real output size
    const auto output_shape = registry.make<ov::op::v3::ShapeOf>(exclude_pad_pool, i64);
    const auto ratio_f32 = registry.make<ov::op::v8::Slice>(
        ratio_pool,
        registry.add(Constant::create(i64, {static_cast<size_t>(rank)}, std::vector<int64_t>(rank, 0))),
        output_shape,
        registry.add(Constant::create(i64, {static_cast<size_t>(rank)}, std::vector<int64_t>(rank, 1))));
    // plain Convert: ConvertLike is lowered earlier in the pipeline and has no CPU implementation
    const auto ratio = registry.make<ov::op::v0::Convert>(ratio_f32, exclude_pad_pool.get_element_type());
    const auto multiply = registry.make<ov::op::v1::Multiply>(exclude_pad_pool, ratio);

    // without dilation every window touches the input (padding is smaller than the kernel), so none is empty
    const bool dilated = std::any_of(axes.begin(), axes.end(), [](const Axis& axis) {
        return axis.dilation > 1;
    });
    return dilated ? zero_empty_windows(multiply, ratio, registry) : multiply;
}

}  // namespace

ov::intel_cpu::AvgPoolCeilTorchDivisorStatic::AvgPoolCeilTorchDivisorStatic() {
    MATCHER_SCOPE(AvgPoolCeilTorchDivisorStatic);
    const auto pool_m =
        ceil_torch_include_pad_pool(ov::pass::pattern::op::Predicate(&input_spatial_dims_static, "static_spatial"));

    ov::matcher_pass_callback callback = [pool_m](ov::pass::pattern::Matcher& m) {
        const auto pool = matched_pool(m, pool_m);
        ov::pass::NodeRegistry registry;
        const auto result = apply_static_ratios(make_exclude_pad_pool(*pool, registry),
                                                pool->get_input_partial_shape(0),
                                                matched_axes(*pool),
                                                registry);
        replace_pool(pool, result, registry);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(pool_m, matcher_name);
    this->register_matcher(m, callback);
}

ov::intel_cpu::AvgPoolCeilTorchDivisorDynamic::AvgPoolCeilTorchDivisorDynamic() {
    MATCHER_SCOPE(AvgPoolCeilTorchDivisorDynamic);
    const auto pool_m =
        ceil_torch_include_pad_pool(ov::pass::pattern::op::Predicate(&input_spatial_dims_dynamic, "dynamic_spatial"));

    ov::matcher_pass_callback callback = [pool_m](ov::pass::pattern::Matcher& m) {
        const auto pool = matched_pool(m, pool_m);
        ov::pass::NodeRegistry registry;
        const auto result =
            apply_dynamic_ratio(make_exclude_pad_pool(*pool, registry), *pool, matched_axes(*pool), registry);
        replace_pool(pool, result, registry);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(pool_m, matcher_name);
    this->register_matcher(m, callback);
}
