// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pass/ggml_fusions.hpp"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/extractimagepatches.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::frontend::gguf::pass {

namespace {

std::vector<int64_t> constant_values(const ov::Node* node, size_t input) {
    const auto constant = ov::as_type<const ov::op::v0::Constant>(node->get_input_node_ptr(input));
    return constant ? constant->cast_vector<int64_t>() : std::vector<int64_t>{};
}

// The k of a Slice that keeps [0, k) on `axis` with step 1 and leaves every other axis whole.
int64_t prefix_length(const ov::op::v8::Slice& slice, const ov::PartialShape& shape, int64_t axis) {
    if (slice.get_input_size() != 5)
        return -1;
    const auto starts = constant_values(&slice, 1);
    const auto stops = constant_values(&slice, 2);
    const auto steps = constant_values(&slice, 3);
    const auto axes = constant_values(&slice, 4);
    const auto rank = shape.rank().get_length();
    if (axes.empty() || starts.size() != axes.size() || stops.size() != axes.size() || steps.size() != axes.size())
        return -1;
    int64_t prefix = -1;
    for (size_t i = 0; i < axes.size(); ++i) {
        const int64_t a = axes[i] < 0 ? axes[i] + rank : axes[i];
        if (a < 0 || a >= rank || !shape[a].is_static() || starts[i] != 0 || steps[i] != 1)
            return -1;
        const int64_t dim = shape[a].get_length();
        if (a != axis) {
            if (stops[i] < dim)
                return -1;
        } else {
            if (prefix != -1 || stops[i] <= 0 || stops[i] >= dim)
                return -1;
            prefix = stops[i];
        }
    }
    return prefix;
}

}  // namespace

FuseArgsortTopK::FuseArgsortTopK() {
    MATCHER_SCOPE(FuseArgsortTopK);
    using namespace ov::pass::pattern;
    auto is_fusible_topk = [](const ov::Output<ov::Node>& output) {
        const auto topk = ov::as_type_ptr<ov::op::v11::TopK>(output.get_node_shared_ptr());
        OPENVINO_ASSERT(topk, "FuseArgsortTopK: matched node is expected to be TopK");
        if (!topk->output(0).get_target_inputs().empty() || topk->output(1).get_target_inputs().empty() ||
            topk->get_sort_type() != ov::op::v11::TopK::SortType::SORT_VALUES)
            return false;
        const auto shape = topk->get_output_partial_shape(1);
        if (shape.rank().is_dynamic())
            return false;
        const auto axis = static_cast<int64_t>(topk->get_axis());
        int64_t prefix = -1;
        for (const auto& input : topk->output(1).get_target_inputs()) {
            const auto slice = ov::as_type<ov::op::v8::Slice>(input.get_node());
            if (!slice || input.get_index() != 0)
                return false;
            const auto k = prefix_length(*slice, shape, axis);
            if (k < 0 || (prefix != -1 && k != prefix))
                return false;
            prefix = k;
        }
        return true;
    };
    auto topk_pattern = wrap_type<ov::op::v11::TopK>({any_input(), any_input()}, is_fusible_topk);
    const auto callback = [](ov::pass::pattern::Matcher& m) {
        const auto topk = ov::as_type_ptr<ov::op::v11::TopK>(m.get_match_root());
        OPENVINO_ASSERT(topk, "FuseArgsortTopK: matched node is expected to be TopK");
        const auto shape = topk->get_output_partial_shape(1);
        const auto axis = static_cast<int64_t>(topk->get_axis());
        int64_t prefix = -1;
        for (const auto& input : topk->output(1).get_target_inputs()) {
            const auto slice = ov::as_type<ov::op::v8::Slice>(input.get_node());
            OPENVINO_ASSERT(slice && input.get_index() == 0, "FuseArgsortTopK: matcher accepted a non-Slice consumer");
            const auto k = prefix_length(*slice, shape, axis);
            OPENVINO_ASSERT(k > 0 && (prefix == -1 || k == prefix),
                            "FuseArgsortTopK: matcher accepted incompatible prefix Slices");
            prefix = k;
        }
        // Each Slice now spans its whole input, and the sorted prefix is the same.
        auto k = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {prefix});
        ov::copy_runtime_info(topk->input_value(1).get_node_shared_ptr(), k);
        topk->set_argument(1, k);
        topk->validate_and_infer_types();
        return true;
    };
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(topk_pattern, matcher_name), callback);
}

namespace {

class FuseIm2colMatMulToConvolutionMatcher : public ov::pass::MatcherPass {
public:
    FuseIm2colMatMulToConvolutionMatcher(bool kernel_first) {
        MATCHER_SCOPE(FuseIm2colMatMulToConvolution);
        using namespace ov::pass::pattern;
        const auto has_values = [](std::vector<int64_t> expected) {
            return [expected = std::move(expected)](const ov::Output<ov::Node>& output) {
                const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
                return constant && constant->cast_vector<int64_t>() == expected;
            };
        };
        auto valid_pad = [](const ov::Output<ov::Node>& output) {
            const auto pad = ov::as_type_ptr<ov::op::v1::Pad>(output.get_node_shared_ptr());
            if (!pad || pad->get_pad_mode() != ov::op::PadMode::CONSTANT)
                return false;
            const auto image = pad->get_input_partial_shape(0);
            const auto begin = constant_values(pad.get(), 1);
            const auto end = constant_values(pad.get(), 2);
            return image.rank() == 4 && image[1].is_static() && begin.size() == 4 && end.size() == 4 && begin[0] == 0 &&
                   begin[1] == 0 && end[0] == 0 && end[1] == 0 &&
                   (pad->get_input_size() <= 3 || constant_values(pad.get(), 3) == std::vector<int64_t>{0});
        };
        auto pad_pattern = wrap_type<ov::op::v1::Pad>(valid_pad);
        auto valid_patches = [](const ov::Output<ov::Node>& output) {
            const auto patches = ov::as_type_ptr<ov::op::v3::ExtractImagePatches>(output.get_node_shared_ptr());
            return patches && patches->get_auto_pad() == ov::op::PadType::VALID;
        };
        auto patches_pattern = wrap_type<ov::op::v3::ExtractImagePatches>({pad_pattern}, valid_patches);
        auto valid_t1 = [](const ov::Output<ov::Node>& output) {
            const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(output.get_node_shared_ptr());
            return transpose && constant_values(transpose.get(), 1) == std::vector<int64_t>{0, 2, 3, 1};
        };
        auto t1_pattern = wrap_type<ov::op::v1::Transpose>({patches_pattern, any_input()}, valid_t1);
        auto split_pattern =
            wrap_type<ov::op::v1::Reshape>({t1_pattern, wrap_const()}, [](const ov::Output<ov::Node>& output) {
                const auto split = ov::as_type_ptr<ov::op::v1::Reshape>(output.get_node_shared_ptr());
                if (!split || !split->get_special_zero())
                    return false;
                const auto t1 = ov::as_type_ptr<ov::op::v1::Transpose>(split->get_input_node_shared_ptr(0));
                if (!t1)
                    return false;
                const auto patches = ov::as_type_ptr<ov::op::v3::ExtractImagePatches>(t1->get_input_node_shared_ptr(0));
                if (!patches)
                    return false;
                const auto image = patches->get_input_partial_shape(0);
                const auto shape = constant_values(split.get(), 1);
                const auto sizes = patches->get_sizes();
                return image.rank() == 4 && image[1].is_static() &&
                       shape == std::vector<int64_t>{0,
                                                     0,
                                                     0,
                                                     static_cast<int64_t>(sizes[0] * sizes[1]),
                                                     image[1].get_length()};
            });
        auto t2_order = wrap_type<ov::op::v0::Constant>(has_values({0, 1, 2, 4, 3}));
        auto t2_pattern = wrap_type<ov::op::v1::Transpose>({split_pattern, t2_order});
        auto reshape_shape = wrap_const();
        auto valid_unfold = [](const ov::Output<ov::Node>& output) {
            const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(output.get_node_shared_ptr());
            if (!reshape || !reshape->get_special_zero())
                return false;
            const auto t2 = ov::as_type_ptr<ov::op::v1::Transpose>(reshape->get_input_node_shared_ptr(0));
            if (!t2)
                return false;
            const auto split = ov::as_type_ptr<ov::op::v1::Reshape>(t2->get_input_node_shared_ptr(0));
            if (!split)
                return false;
            const auto t1 = ov::as_type_ptr<ov::op::v1::Transpose>(split->get_input_node_shared_ptr(0));
            if (!t1)
                return false;
            const auto patches = ov::as_type_ptr<ov::op::v3::ExtractImagePatches>(t1->get_input_node_shared_ptr(0));
            if (!patches)
                return false;
            const auto image = patches->get_input_partial_shape(0);
            if (image.rank() != 4 || !image[1].is_static())
                return false;
            const auto patch = patches->get_sizes();
            const auto split_dims = constant_values(split.get(), 1);
            const auto output_dims = constant_values(reshape.get(), 1);
            const auto channels = image[1].get_length();
            const auto kernel = static_cast<int64_t>(patch[0] * patch[1]);
            const auto flattened = channels * kernel;
            return split_dims == std::vector<int64_t>{0, 0, 0, kernel, channels} &&
                   output_dims == std::vector<int64_t>{0, 0, 0, flattened};
        };
        auto unfold_output_pattern = wrap_type<ov::op::v1::Reshape>({t2_pattern, reshape_shape}, valid_unfold);
        auto preserves_last_dim = [](const ov::Output<ov::Node>& output) {
            const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(output.get_node_shared_ptr());
            if (!reshape)
                return false;
            const auto input_shape = reshape->get_input_partial_shape(0);
            const auto output_shape = reshape->get_output_partial_shape(0);
            return input_shape.rank().is_static() && input_shape.rank().get_length() > 0 &&
                   output_shape.rank().is_static() && output_shape.rank().get_length() > 0 &&
                   input_shape[input_shape.rank().get_length() - 1].is_static() &&
                   output_shape[output_shape.rank().get_length() - 1].is_static() &&
                   input_shape[input_shape.rank().get_length() - 1] ==
                       output_shape[output_shape.rank().get_length() - 1];
        };
        auto optional_convert_before_reshape = optional<ov::op::v0::Convert>({unfold_output_pattern});
        auto optional_reshape1 =
            optional<ov::op::v1::Reshape>({optional_convert_before_reshape, any_input()}, preserves_last_dim);
        auto optional_convert_after_reshape = optional<ov::op::v0::Convert>({optional_reshape1});
        auto optional_reshape2 =
            optional<ov::op::v1::Reshape>({optional_convert_after_reshape, any_input()}, preserves_last_dim);
        auto optional_convert_after_reshape2 = optional<ov::op::v0::Convert>({optional_reshape2});
        auto valid_kernel = [](const ov::Output<ov::Node>& output) {
            const auto shape = output.get_partial_shape();
            if (!shape.is_static() || shape.size() < 2)
                return false;
            const auto dims = shape.to_shape();
            return std::all_of(dims.begin(),
                               dims.end() - 2,
                               [](size_t d) {
                                   return d == 1;
                               }) &&
                   dims[dims.size() - 1] > 0 && dims[dims.size() - 2] > 0;
        };
        auto kernel_pattern = any_input(valid_kernel);
        auto is_matmul = [](const ov::Output<ov::Node>& output) {
            const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(output.get_node_shared_ptr());
            if (!matmul)
                return false;
            if (matmul->get_transpose_a() || !matmul->get_transpose_b())
                return false;
            const auto shape = matmul->get_output_partial_shape(0);
            if (shape.rank().is_dynamic())
                return false;
            for (int64_t i = 0; i + 2 < shape.rank().get_length(); ++i) {
                if (shape[i] != 1)
                    return false;
            }
            return true;
        };

        auto matmul_pattern =
            kernel_first ? wrap_type<ov::op::v0::MatMul>({kernel_pattern, optional_convert_after_reshape2}, is_matmul)
                         : wrap_type<ov::op::v0::MatMul>({optional_convert_after_reshape2, kernel_pattern}, is_matmul);

        const auto callback = [=, this](ov::pass::pattern::Matcher& matcher) {
            const auto& pattern_map = matcher.get_pattern_value_map();
            const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(matcher.get_match_root());
            const auto eip =
                ov::as_type_ptr<ov::op::v3::ExtractImagePatches>(pattern_map.at(patches_pattern).get_node_shared_ptr());
            const auto pad = ov::as_type_ptr<ov::op::v1::Pad>(pattern_map.at(pad_pattern).get_node_shared_ptr());
            const auto kernel = pattern_map.at(kernel_pattern);
            OPENVINO_ASSERT(matmul && eip && pad,
                            "FuseIm2colMatMulToConvolution: typed pattern did not match expected ops");

            const auto image = pad->input_value(0);
            const auto image_shape = image.get_partial_shape();
            const auto channels = image_shape[1].get_length();
            const auto kernel_h = static_cast<int64_t>(eip->get_sizes()[0]);
            const auto kernel_w = static_cast<int64_t>(eip->get_sizes()[1]);
            const auto kernel_shape = kernel.get_partial_shape().to_shape();
            const auto output_channels = static_cast<int64_t>(kernel_shape[kernel_shape.size() - 2]);

            const auto weights = register_new_node<ov::op::v1::Reshape>(
                kernel,
                ov::op::v0::Constant::create(ov::element::i64,
                                             {4},
                                             std::vector<int64_t>{output_channels, channels, kernel_h, kernel_w}),
                false);

            ov::Output<ov::Node> input = image;
            for (const auto& pattern :
                 {optional_convert_before_reshape, optional_convert_after_reshape, optional_convert_after_reshape2}) {
                if (!pattern_map.count(pattern))
                    continue;
                const auto convert =
                    ov::as_type_ptr<ov::op::v0::Convert>(pattern_map.at(pattern).get_node_shared_ptr());
                OPENVINO_ASSERT(convert, "FuseIm2colMatMulToConvolution: matched conversion has unexpected type");
                auto rounded = register_new_node<ov::op::v0::Convert>(input, convert->get_output_element_type(0));
                ov::copy_runtime_info(convert, rounded);
                const auto& key = ov::DisablePrecisionConversion::get_type_info_static();
                const auto& source = convert->get_rt_info();
                if (const auto found = source.find(key); found != source.end())
                    rounded->get_rt_info()[key] = found->second;
                input = rounded;
            }
            if (input.get_element_type() != kernel.get_element_type())
                input = register_new_node<ov::op::v0::Convert>(input, kernel.get_element_type());

            const auto pads_begin = constant_values(pad.get(), 1);
            const auto pads_end = constant_values(pad.get(), 2);
            const auto conv = register_new_node<ov::op::v1::Convolution>(
                input,
                weights,
                eip->get_strides(),
                ov::CoordinateDiff{static_cast<std::ptrdiff_t>(pads_begin[2]),
                                   static_cast<std::ptrdiff_t>(pads_begin[3])},
                ov::CoordinateDiff{static_cast<std::ptrdiff_t>(pads_end[2]), static_cast<std::ptrdiff_t>(pads_end[3])},
                ov::Strides{eip->get_rates()[0], eip->get_rates()[1]},
                ov::op::PadType::EXPLICIT);
            const auto transposed = register_new_node<ov::op::v1::Transpose>(
                conv,
                ov::op::v0::Constant::create(
                    ov::element::i64,
                    {4},
                    kernel_first ? std::vector<int64_t>{1, 0, 2, 3} : std::vector<int64_t>{0, 2, 3, 1}));
            const auto output_rank = matmul->get_output_partial_shape(0).rank().get_length();
            std::vector<int64_t> target(static_cast<size_t>(output_rank), 1);
            target[static_cast<size_t>(output_rank - 2)] = kernel_first ? output_channels : -1;
            target[static_cast<size_t>(output_rank - 1)] = kernel_first ? -1 : output_channels;
            std::shared_ptr<ov::Node> result = register_new_node<ov::op::v1::Reshape>(
                transposed,
                ov::op::v0::Constant::create(ov::element::i64, {target.size()}, target),
                false);
            if (result->get_output_element_type(0) != matmul->get_output_element_type(0))
                result = register_new_node<ov::op::v0::Convert>(result, matmul->get_output_element_type(0));

            result->set_friendly_name(matmul->get_friendly_name());
            ov::copy_runtime_info(matmul, ov::NodeVector{weights, conv, transposed, result});
            const auto& precision_key = ov::DisablePrecisionConversion::get_type_info_static();
            if (const auto found = matmul->get_rt_info().find(precision_key); found != matmul->get_rt_info().end())
                conv->get_rt_info()[precision_key] = found->second;
            ov::replace_node(matmul, result);
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(matmul_pattern, matcher_name), callback);
    }
};

}  // namespace

FuseIm2colMatMulToConvolution::FuseIm2colMatMulToConvolution() {
    add_matcher<FuseIm2colMatMulToConvolutionMatcher>(true);
    add_matcher<FuseIm2colMatMulToConvolutionMatcher>(false);
}

}  // namespace ov::frontend::gguf::pass
