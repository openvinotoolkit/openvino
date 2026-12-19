// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "deconv_1d_decomposition.hpp"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/reverse.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_cpu {
namespace {

// The decomposition computes in i32, so output lengths and everything it adds up from the attributes have to stay
// below this. It is 2^30 and not INT32_MAX because the pass adds two such values (unpadded length + padding,
// begin + output_size), and two of them below 2^30 can't overflow i32.
constexpr int64_t max_length = int64_t{1} << 30;

bool attributes_in_range(const ov::Output<ov::Node>& output) {
    const auto deconv = ov::as_type_ptr<ov::op::v1::ConvolutionBackpropData>(output.get_node_shared_ptr());
    OPENVINO_ASSERT(deconv, "Deconv1DDecomposition: predicate is expected to get a ConvolutionBackpropData");
    const auto& data = deconv->get_input_partial_shape(0);
    const auto& weights = deconv->get_input_partial_shape(1);
    if (data.rank() != 3 || weights.rank() != 3) {
        return true;  // not a 1D one, the rank predicates on the inputs reject it
    }
    const auto stride = static_cast<int64_t>(deconv->get_strides()[0]);
    const auto dilation = static_cast<int64_t>(deconv->get_dilations()[0]);
    const auto pad_begin = static_cast<int64_t>(deconv->get_pads_begin()[0]);
    const auto pad_end = static_cast<int64_t>(deconv->get_pads_end()[0]);
    const auto output_padding = deconv->get_output_padding();
    const auto out_pad = output_padding.empty() ? 0 : static_cast<int64_t>(output_padding[0]);

    const auto is_size = [](int64_t value) {
        return value >= 0 && value < max_length;
    };
    const auto is_pad = [](int64_t value) {
        return value > -max_length && value < max_length;
    };
    if (!is_size(stride) || !is_size(dilation) || !is_size(out_pad) || !is_pad(pad_begin) || !is_pad(pad_end)) {
        return false;
    }
    // The output length is the unpadded one plus output_padding - pads_begin - pads_end
    if (std::abs(pad_begin) + std::abs(pad_end) + out_pad >= max_length) {
        return false;
    }
    // Unpadded length (L - 1) * stride + 1 + (K - 1) * dilation. A dynamic L or K counts as 1, so it isn't bounded.
    const auto length = data[2].is_static() ? data[2].get_length() : 1;
    const auto kernel = weights[2].is_static() ? weights[2].get_length() : 1;
    if (length >= max_length || kernel >= max_length) {
        return false;  // the products below could overflow int64
    }
    return (length - 1) * stride + 1 + (kernel - 1) * dilation < max_length;
}

// Static input and kernel lengths without a static output length mean that the pads make it negative. The
// Deconvolution node fails to compile then. Runs before the inputs are matched, so their rank isn't known yet.
bool static_length_is_not_negative(const ov::Output<ov::Node>& output) {
    const auto* deconv = output.get_node();
    const auto& data = deconv->get_input_partial_shape(0);
    const auto& weights = deconv->get_input_partial_shape(1);
    if (data.rank() != 3 || weights.rank() != 3) {
        return true;
    }
    return data[2].is_dynamic() || weights[2].is_dynamic() || output.get_partial_shape()[2].is_static();
}

// The plugin narrows i64 to i32 before this pass runs, this returns the value from before that
ov::Output<ov::Node> before_narrowing(ov::Output<ov::Node> value) {
    while (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(value.get_node_shared_ptr())) {
        if (!convert->get_input_element_type(0).is_integral_number()) {
            break;
        }
        value = convert->input_value(0);
    }
    return value;
}

}  // namespace

Deconv1DDecomposition::Deconv1DDecomposition() {
    MATCHER_SCOPE(Deconv1DDecomposition);
    using ov::pass::pattern::op::Predicate;
    using ov::pass::operator|;

    auto input_pattern = ov::pass::pattern::any_input(ov::pass::pattern::rank_equals(3));
    auto weights_pattern = ov::pass::pattern::any_input(ov::pass::pattern::rank_equals(3));
    // ConvolutionBackpropData may have 2 or 3 inputs; rank_equals(3) on inputs ensures 1D case
    const Predicate attributes(attributes_in_range, "attributes_in_range");
    auto deconv_2_inputs = ov::pass::pattern::wrap_type<ov::op::v1::ConvolutionBackpropData>(
        {input_pattern, weights_pattern},
        attributes && Predicate(static_length_is_not_negative, "static_length_is_not_negative"));
    auto deconv_3_inputs = ov::pass::pattern::wrap_type<ov::op::v1::ConvolutionBackpropData>(
        {input_pattern, weights_pattern, ov::pass::pattern::any_input()},
        attributes);
    auto deconv_1d = deconv_2_inputs | deconv_3_inputs;

    ov::matcher_pass_callback callback = [=](ov::pass::pattern::Matcher& m) {
        auto node = m.get_match_root();
        auto deconv = ov::as_type_ptr<ov::op::v1::ConvolutionBackpropData>(node);
        OPENVINO_ASSERT(deconv, "Deconv1DDecomposition: matched node is expected to be ConvolutionBackpropData");

        const bool has_output_shape = deconv->get_input_size() > 2;
        // Core's lower bound for the output length is 0 whenever it can't rule out an empty output. It drops that
        // dimension altogether when the length of output_shape is unknown.
        const auto& core_output_shape = deconv->get_output_partial_shape(0);
        const bool output_may_be_empty = core_output_shape.rank().is_dynamic() || core_output_shape.size() != 3 ||
                                         core_output_shape[2].get_min_length() == 0;

        auto input = deconv->input_value(0);
        auto weights = deconv->input_value(1);

        auto strides = deconv->get_strides();
        auto pads_begin = deconv->get_pads_begin();
        auto pads_end = deconv->get_pads_end();
        auto dilations = deconv->get_dilations();
        const auto auto_pad = deconv->get_auto_pad();
        const bool is_explicit = auto_pad == ov::op::PadType::EXPLICIT || auto_pad == ov::op::PadType::NOTSET;
        const auto output_padding = deconv->get_output_padding();

        OPENVINO_ASSERT(strides.size() == 1 && pads_begin.size() == 1 && pads_end.size() == 1 && dilations.size() == 1,
                        "Deconv1DDecomposition: a 1D ConvolutionBackpropData is expected to have 1D attributes");
        auto stride = strides[0];
        auto dilation = dilations[0];
        // pads_begin and pads_end are ignored with auto_pad
        auto pad_begin = is_explicit ? static_cast<int32_t>(pads_begin[0]) : 0;
        auto pad_end = is_explicit ? static_cast<int32_t>(pads_end[0]) : 0;
        auto out_pad = output_padding.empty() ? 0 : static_cast<int32_t>(output_padding[0]);

        auto result = input;
        std::vector<std::shared_ptr<ov::Node>> decomp_nodes;
        // length of the result, only set if it may be empty
        ov::Output<ov::Node> slice_stop;

        auto zero_scalar = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
        auto one_scalar = ov::op::v0::Constant::create(ov::element::i32, {}, {1});
        auto two_scalar = ov::op::v0::Constant::create(ov::element::i32, {}, {2});
        auto minus_one = ov::op::v0::Constant::create(ov::element::i32, {}, {-1});

        auto one_const = ov::op::v0::Constant::create(ov::element::i32, {1}, {1});
        auto zero_1d = ov::op::v0::Constant::create(ov::element::i32, {1}, {0});
        auto three_1d = ov::op::v0::Constant::create(ov::element::i32, {1}, {3});
        auto minus_one_1d = ov::op::v0::Constant::create(ov::element::i32, {1}, {-1});

        auto create_shape_pattern = [&](const std::vector<ov::Output<ov::Node>>& dims) -> ov::Output<ov::Node> {
            if (dims.size() == 1) {
                return dims[0];
            }
            return ov::op::util::make_try_fold<ov::op::v0::Concat>(dims, 0);
        };

        auto make_1d = [&](const ov::Output<ov::Node>& scalar) -> ov::Output<ov::Node> {
            return ov::op::util::make_try_fold<ov::op::v0::Unsqueeze>(scalar, zero_scalar);
        };

        std::shared_ptr<ov::Node> shape_of_weights;

        auto shape_of_input = ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(input, ov::element::i32);
        decomp_nodes.push_back(shape_of_input);
        auto gather_n = ov::op::util::make_try_fold<ov::op::v8::Gather>(shape_of_input, zero_scalar, zero_scalar);
        auto gather_c = ov::op::util::make_try_fold<ov::op::v8::Gather>(shape_of_input, one_scalar, zero_scalar);
        auto gather_l = ov::op::util::make_try_fold<ov::op::v8::Gather>(shape_of_input, two_scalar, zero_scalar);
        decomp_nodes.push_back(gather_n);
        decomp_nodes.push_back(gather_c);
        decomp_nodes.push_back(gather_l);

        auto N_node = make_1d(gather_n);
        auto C_in_node = make_1d(gather_c);
        auto L_node = make_1d(gather_l);
        decomp_nodes.push_back(N_node.get_node_shared_ptr());
        decomp_nodes.push_back(C_in_node.get_node_shared_ptr());
        decomp_nodes.push_back(L_node.get_node_shared_ptr());
        auto input_4d_pattern = create_shape_pattern({N_node, C_in_node, L_node, one_const});
        decomp_nodes.push_back(input_4d_pattern.get_node_shared_ptr());
        auto input_4d = std::make_shared<ov::op::v1::Reshape>(input, input_4d_pattern, false);
        result = input_4d;
        decomp_nodes.push_back(input_4d);

        if (stride > 1) {
            auto stride_const = ov::op::v0::Constant::create(ov::element::i32, {}, {stride});
            auto stride_const_1d = ov::op::v0::Constant::create(ov::element::i32, {1}, {stride});

            auto L_minus_1 = ov::op::util::make_try_fold<ov::op::v1::Add>(L_node, minus_one_1d);
            decomp_nodes.push_back(L_minus_1);
            auto L_minus_1_times_stride = ov::op::util::make_try_fold<ov::op::v1::Multiply>(L_minus_1, stride_const_1d);
            decomp_nodes.push_back(L_minus_1_times_stride);
            auto upsampled_L_node = ov::op::util::make_try_fold<ov::op::v1::Add>(L_minus_1_times_stride, one_const);
            decomp_nodes.push_back(upsampled_L_node);

            auto zero_shape = create_shape_pattern({N_node, C_in_node, upsampled_L_node, one_const});
            decomp_nodes.push_back(zero_shape.get_node_shared_ptr());
            auto zero_value = ov::op::v0::Constant::create(result.get_element_type(), {}, {0});
            auto zero_tensor = std::make_shared<ov::op::v3::Broadcast>(zero_value, zero_shape);
            decomp_nodes.push_back(zero_tensor);

            auto L_scalar = ov::op::util::make_try_fold<ov::op::v0::Squeeze>(L_node, zero_scalar);
            decomp_nodes.push_back(L_scalar);
            auto range =
                ov::op::util::make_try_fold<ov::op::v4::Range>(zero_scalar, L_scalar, one_scalar, ov::element::i32);
            decomp_nodes.push_back(range);
            auto indices = ov::op::util::make_try_fold<ov::op::v1::Multiply>(range, stride_const);
            decomp_nodes.push_back(indices);

            auto N_times_C_in = ov::op::util::make_try_fold<ov::op::v1::Multiply>(N_node, C_in_node);
            decomp_nodes.push_back(N_times_C_in);
            auto input_3d_shape = create_shape_pattern({N_times_C_in, L_node, one_const});
            decomp_nodes.push_back(input_3d_shape.get_node_shared_ptr());
            auto input_3d = std::make_shared<ov::op::v1::Reshape>(result, input_3d_shape, true);

            // Reshape zero tensors to [N*C_in, upsampled_L, 1] using the subgraph
            auto zero_3d_shape = create_shape_pattern({N_times_C_in, upsampled_L_node, one_const});
            decomp_nodes.push_back(zero_3d_shape.get_node_shared_ptr());
            auto zero_3d = std::make_shared<ov::op::v1::Reshape>(zero_tensor, zero_3d_shape, true);

            // Scatter update along axis 1
            auto scatter = std::make_shared<ov::op::v3::ScatterUpdate>(zero_3d, indices, input_3d, one_scalar);

            // Reshape back to 4D using subgraph
            auto upsampled_4d_shape = create_shape_pattern({N_node, C_in_node, upsampled_L_node, one_const});
            decomp_nodes.push_back(upsampled_4d_shape.get_node_shared_ptr());
            auto upsampled = std::make_shared<ov::op::v1::Reshape>(scatter, upsampled_4d_shape, false);

            result = upsampled;
            decomp_nodes.push_back(input_3d);
            decomp_nodes.push_back(zero_3d);
            decomp_nodes.push_back(scatter);
            decomp_nodes.push_back(upsampled);
        }

        {
            if (!shape_of_weights) {
                shape_of_weights = ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(weights, ov::element::i32);
                decomp_nodes.push_back(shape_of_weights);
            }
            auto K_dyn = ov::op::util::make_try_fold<ov::op::v8::Gather>(shape_of_weights, two_scalar, zero_scalar);
            decomp_nodes.push_back(K_dyn);

            auto i32_scalar = [](int32_t value) {
                return ov::op::v0::Constant::create(ov::element::i32, {}, {value});
            };
            auto add_node = [&](const ov::Output<ov::Node>& output) {
                decomp_nodes.push_back(output.get_node_shared_ptr());
                return output;
            };

            auto K_minus_1 = add_node(ov::op::util::make_try_fold<ov::op::v1::Add>(K_dyn, minus_one));
            // Distance between the first and the last tap of the dilated kernel
            auto kernel_span =
                add_node(ov::op::util::make_try_fold<ov::op::v1::Multiply>(K_minus_1,
                                                                           i32_scalar(static_cast<int32_t>(dilation))));

            // The output is full[begin : begin + output_size], where full is the unpadded transposed convolution.
            // Negative paddings below crop the input.
            ov::Output<ov::Node> begin = i32_scalar(pad_begin);
            ov::Output<ov::Node> output_size;
            auto L_minus_1 = add_node(ov::op::util::make_try_fold<ov::op::v1::Add>(gather_l, minus_one));
            auto L_minus_1_times_stride = add_node(
                ov::op::util::make_try_fold<ov::op::v1::Multiply>(L_minus_1, i32_scalar(static_cast<int32_t>(stride))));
            auto upsampled_L =
                add_node(ov::op::util::make_try_fold<ov::op::v1::Add>(L_minus_1_times_stride, one_scalar));
            auto full_size = add_node(ov::op::util::make_try_fold<ov::op::v1::Add>(upsampled_L, kernel_span));

            if (has_output_shape) {
                auto output_shape_i32 = add_node(
                    ov::op::util::make_try_fold<ov::op::v0::Convert>(deconv->input_value(2), ov::element::i32));
                // fails at inference time unless output_shape has exactly one element
                auto output_shape_1d =
                    add_node(ov::op::util::make_try_fold<ov::op::v1::Reshape>(output_shape_i32, one_const, false));
                // Compare as f32. The plugin lowers i64 ops to i32 before this pass, and an i64 compare added here
                // still runs in i32, so an integer compare would see a narrowed value (2^32 + 9 as 9). f32 keeps the
                // magnitude; the last 32 values below max_length round up to it and are rejected too.
                // A negative Broadcast size fails the inference for anything outside [0, max_length).
                const auto length = before_narrowing(deconv->input_value(2));
                if (const auto constant = ov::util::get_constant_from_source(length)) {
                    // Fail here: the Deconvolution node would try to allocate such an output
                    const auto value = constant->cast_vector<int64_t>().at(0);
                    OPENVINO_ASSERT(value >= 0 && value < max_length,
                                    "Deconv1DDecomposition: output_shape of ",
                                    deconv->get_friendly_name(),
                                    " is outside [0, ",
                                    max_length,
                                    "): ",
                                    value,
                                    " (the plugin saturates i64 constants to i32 before this pass)");
                } else {
                    // convert first: nothing may run on the i64 value itself
                    auto as_float =
                        add_node(ov::op::util::make_try_fold<ov::op::v0::Convert>(length, ov::element::f32));
                    auto value = add_node(ov::op::util::make_try_fold<ov::op::v1::Reshape>(as_float, one_const, false));
                    auto lower = ov::op::v0::Constant::create(ov::element::f32, {}, {0.f});
                    auto upper = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(max_length)});
                    auto too_small = add_node(ov::op::util::make_try_fold<ov::op::v1::Less>(value, lower));
                    auto too_large = add_node(ov::op::util::make_try_fold<ov::op::v1::GreaterEqual>(value, upper));
                    auto out_of_range =
                        add_node(ov::op::util::make_try_fold<ov::op::v1::LogicalOr>(too_small, too_large));
                    auto flag =
                        add_node(ov::op::util::make_try_fold<ov::op::v0::Convert>(out_of_range, ov::element::i32));
                    auto size = add_node(ov::op::util::make_try_fold<ov::op::v1::Multiply>(flag, minus_one));
                    auto checked = add_node(ov::op::util::make_try_fold<ov::op::v3::Broadcast>(zero_scalar, size));
                    checked.get_node()->set_friendly_name(deconv->get_friendly_name() + "/output_shape_range_check");
                    auto zero = add_node(ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(checked, ov::element::i32));
                    output_shape_1d = add_node(ov::op::util::make_try_fold<ov::op::v1::Add>(output_shape_1d, zero));
                }
                output_size = add_node(
                    ov::op::util::make_try_fold<ov::op::v8::Gather>(output_shape_1d, zero_scalar, zero_scalar));

                if (auto_pad == ov::op::PadType::SAME_UPPER || auto_pad == ov::op::PadType::SAME_LOWER) {
                    auto full_size_padded =
                        add_node(ov::op::util::make_try_fold<ov::op::v1::Add>(full_size, i32_scalar(out_pad)));
                    auto excess =
                        add_node(ov::op::util::make_try_fold<ov::op::v1::Subtract>(full_size_padded, output_size));
                    auto total = add_node(ov::op::util::make_try_fold<ov::op::v1::Maximum>(excess, zero_scalar));
                    begin = add_node(ov::op::util::make_try_fold<ov::op::v1::Divide>(total, two_scalar, true));
                    if (auto_pad == ov::op::PadType::SAME_UPPER) {
                        begin = add_node(ov::op::util::make_try_fold<ov::op::v1::Subtract>(total, begin));
                    }
                }
            } else {
                output_size = add_node(
                    ov::op::util::make_try_fold<ov::op::v1::Add>(full_size, i32_scalar(out_pad - pad_begin - pad_end)));
            }

            // The CPU Pad can't crop more than its input has. Everything from full_size on is zero, so the output can
            // start there.
            begin = add_node(ov::op::util::make_try_fold<ov::op::v1::Minimum>(begin, full_size));

            // Convolution can't produce an empty output: compute one element and slice it off at the end
            auto conv_output_size = output_size;
            if (output_may_be_empty) {
                conv_output_size = add_node(ov::op::util::make_try_fold<ov::op::v1::Maximum>(output_size, one_scalar));
                // This is output_size again, but the Broadcast fails for a negative one (invalid pads or output_shape),
                // which the Slice below would turn into an empty output.
                auto output_size_1d = add_node(make_1d(output_size));
                auto checked =
                    add_node(ov::op::util::make_try_fold<ov::op::v3::Broadcast>(zero_scalar, output_size_1d));
                checked.get_node()->set_friendly_name(deconv->get_friendly_name() + "/negative_output_shape_check");
                slice_stop = add_node(ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(checked, ov::element::i32));
            }
            // Same on the other side: with negative pads the output can end before the input starts
            if (pad_begin < 0) {
                auto lowest =
                    add_node(ov::op::util::make_try_fold<ov::op::v1::Subtract>(zero_scalar, conv_output_size));
                begin = add_node(ov::op::util::make_try_fold<ov::op::v1::Maximum>(begin, lowest));
            }
            auto end = add_node(ov::op::util::make_try_fold<ov::op::v1::Add>(begin, conv_output_size));
            auto pad_right_dyn = add_node(ov::op::util::make_try_fold<ov::op::v1::Subtract>(end, upsampled_L));
            auto pad_left_dyn = add_node(ov::op::util::make_try_fold<ov::op::v1::Subtract>(kernel_span, begin));

            // Create padding vectors [0, 0, pad_left, 0] and [0, 0, pad_right, 0]
            auto pad_left_1d = make_1d(pad_left_dyn);
            auto pad_right_1d = make_1d(pad_right_dyn);
            decomp_nodes.push_back(pad_left_1d.get_node_shared_ptr());
            decomp_nodes.push_back(pad_right_1d.get_node_shared_ptr());

            auto pads_begin_dyn = create_shape_pattern({zero_1d, zero_1d, pad_left_1d, zero_1d});
            auto pads_end_dyn = create_shape_pattern({zero_1d, zero_1d, pad_right_1d, zero_1d});
            decomp_nodes.push_back(pads_begin_dyn.get_node_shared_ptr());
            decomp_nodes.push_back(pads_end_dyn.get_node_shared_ptr());

            auto pad_value = ov::op::v0::Constant::create(result.get_element_type(), {}, {0});
            auto pad_op = std::make_shared<ov::op::v12::Pad>(result,
                                                             pads_begin_dyn,
                                                             pads_end_dyn,
                                                             pad_value,
                                                             ov::op::PadMode::CONSTANT);
            result = pad_op;
            decomp_nodes.push_back(pad_op);
        }

        if (!shape_of_weights) {
            shape_of_weights = ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(weights, ov::element::i32);
            decomp_nodes.push_back(shape_of_weights);
        }
        auto weights_4d_shape = create_shape_pattern({shape_of_weights, one_const});
        decomp_nodes.push_back(weights_4d_shape.get_node_shared_ptr());
        ov::Output<ov::Node> weights_4d = std::make_shared<ov::op::v1::Reshape>(weights, weights_4d_shape, false);

        std::vector<int32_t> transpose_order = {1, 0, 2, 3};
        auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, {4}, transpose_order);
        auto weights_transposed = std::make_shared<ov::op::v1::Transpose>(weights_4d, transpose_const);
        auto reverse_axes = ov::op::v0::Constant::create(ov::element::i32, {1}, {2});
        ov::Output<ov::Node> weights_reversed =
            std::make_shared<ov::op::v1::Reverse>(weights_transposed, reverse_axes, ov::op::v1::Reverse::Mode::INDEX);
        if (const auto folded_weights = ov::util::get_constant_from_source(weights_reversed)) {
            weights_reversed = folded_weights;
        }
        decomp_nodes.push_back(weights_4d.get_node_shared_ptr());
        decomp_nodes.push_back(weights_transposed);
        decomp_nodes.push_back(reverse_axes);
        decomp_nodes.push_back(weights_reversed.get_node_shared_ptr());

        ov::Strides conv_strides = {1, 1};
        ov::CoordinateDiff conv_pads_begin = {0, 0};
        ov::CoordinateDiff conv_pads_end = {0, 0};
        ov::Strides conv_dilations = {dilation, 1};

        auto conv = std::make_shared<ov::op::v1::Convolution>(result,
                                                              weights_reversed,
                                                              conv_strides,
                                                              conv_pads_begin,
                                                              conv_pads_end,
                                                              conv_dilations,
                                                              ov::op::PadType::EXPLICIT);

        result = conv;
        decomp_nodes.push_back(conv);

        auto conv_shape = ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(result, ov::element::i32);
        decomp_nodes.push_back(conv_shape);
        auto output_3d_shape = ov::op::util::make_try_fold<ov::op::v8::Slice>(conv_shape, zero_1d, three_1d, one_const);
        decomp_nodes.push_back(output_3d_shape);

        auto output_3d = std::make_shared<ov::op::v1::Reshape>(result, output_3d_shape, false);

        result = output_3d;
        decomp_nodes.push_back(output_3d);

        if (output_may_be_empty) {
            auto length_axis = ov::op::v0::Constant::create(ov::element::i32, {1}, {2});
            result = std::make_shared<ov::op::v8::Slice>(result, zero_1d, slice_stop, one_const, length_axis);
            decomp_nodes.push_back(result.get_node_shared_ptr());
        }

        result.get_node()->set_friendly_name(deconv->get_friendly_name());
        ov::copy_runtime_info(deconv, decomp_nodes);
        ov::replace_node(deconv, result.get_node_shared_ptr());

        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(deconv_1d, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::intel_cpu
