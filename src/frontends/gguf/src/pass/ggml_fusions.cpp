// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pass/ggml_fusions.hpp"

#include <memory>
#include <vector>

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

// The Pad and ExtractImagePatches of the IM2COL translator's unfold, whose [N, OH, OW, IC*KH*KW]
// output orders each patch (ic, kh, kw) like the ggml kernel. `converts` receives the element-wise
// Converts (the IM2COL destination type rounding) between the unfold and `output`, nearest first.
std::shared_ptr<ov::op::v3::ExtractImagePatches> im2col_patches(ov::Output<ov::Node> output, ov::NodeVector& converts) {
    converts.clear();
    while (ov::is_type<ov::op::v0::Convert>(output.get_node()) || ov::is_type<ov::op::v1::Reshape>(output.get_node())) {
        if (ov::is_type<ov::op::v0::Convert>(output.get_node()))
            converts.push_back(output.get_node_shared_ptr());
        output = output.get_node()->input_value(0);
    }
    const auto t2 = ov::as_type_ptr<ov::op::v1::Transpose>(output.get_node_shared_ptr());
    const auto r1 = t2 ? ov::as_type_ptr<ov::op::v1::Reshape>(t2->get_input_node_shared_ptr(0)) : nullptr;
    const auto t1 = r1 ? ov::as_type_ptr<ov::op::v1::Transpose>(r1->get_input_node_shared_ptr(0)) : nullptr;
    const auto eip = t1 ? ov::as_type_ptr<ov::op::v3::ExtractImagePatches>(t1->get_input_node_shared_ptr(0)) : nullptr;
    if (!eip || !ov::is_type<ov::op::v1::Pad>(eip->get_input_node_ptr(0)) ||
        eip->get_auto_pad() != ov::op::PadType::VALID ||
        constant_values(t2.get(), 1) != std::vector<int64_t>{0, 1, 2, 4, 3} ||
        constant_values(t1.get(), 1) != std::vector<int64_t>{0, 2, 3, 1})
        return nullptr;
    const auto patch = eip->get_sizes();
    const auto split = constant_values(r1.get(), 1);
    const auto image = eip->get_input_partial_shape(0);
    if (split.size() != 5 || image.rank() != 4 || !image[1].is_static() ||
        split[3] != static_cast<int64_t>(patch[0] * patch[1]) || split[4] != image[1].get_length())
        return nullptr;
    return eip;
}

}  // namespace

FuseArgsortTopK::FuseArgsortTopK() {
    const auto callback = [](ov::pass::pattern::Matcher& m) {
        const auto topk = ov::as_type_ptr<ov::op::v11::TopK>(m.get_match_root());
        if (!topk || !topk->output(0).get_target_inputs().empty() || topk->output(1).get_target_inputs().empty() ||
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
        // Each Slice now spans its whole input, and the sorted prefix is the same.
        topk->set_argument(1, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {prefix}));
        topk->validate_and_infer_types();
        return true;
    };
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(ov::pass::pattern::wrap_type<ov::op::v11::TopK>(),
                                                                  "FuseArgsortTopK"),
                     callback);
}

FuseIm2colMatMulToConvolution::FuseIm2colMatMulToConvolution() {
    const auto callback = [this](ov::pass::pattern::Matcher& m) {
        const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(m.get_match_root());
        if (!matmul || matmul->get_transpose_a() || !matmul->get_transpose_b())
            return false;
        // MatMul(kernel, patches^T) -> [.., OC, P] (ggml mul_mat(im2col, kernel)), or
        // MatMul(patches, kernel^T) -> [.., P, OC].
        bool kernel_first = true;
        ov::NodeVector converts;
        auto eip = im2col_patches(matmul->input_value(1), converts);
        if (!eip) {
            eip = im2col_patches(matmul->input_value(0), converts);
            kernel_first = false;
        }
        if (!eip)
            return false;
        const auto pad = ov::as_type_ptr<ov::op::v1::Pad>(eip->get_input_node_shared_ptr(0));
        const auto pads_begin = constant_values(pad.get(), 1);
        const auto pads_end = constant_values(pad.get(), 2);
        if (pad->get_pad_mode() != ov::op::PadMode::CONSTANT || pads_begin.size() != 4 || pads_end.size() != 4 ||
            pads_begin[0] != 0 || pads_begin[1] != 0 || pads_end[0] != 0 || pads_end[1] != 0 ||
            (pad->get_input_size() > 3 && constant_values(pad.get(), 3) != std::vector<int64_t>{0}))
            return false;

        const auto image = pad->input_value(0);
        const auto IC = image.get_partial_shape()[1].get_length();
        const auto KH = static_cast<int64_t>(eip->get_sizes()[0]);
        const auto KW = static_cast<int64_t>(eip->get_sizes()[1]);
        const int64_t K = IC * KH * KW;
        const auto kernel = matmul->input_value(kernel_first ? 0 : 1);
        const auto kernel_shape = kernel.get_partial_shape();
        const auto out_shape = matmul->get_output_partial_shape(0);
        if (!kernel_shape.is_static() || kernel_shape.rank().get_length() < 2 || out_shape.rank().is_dynamic())
            return false;
        const auto ks = kernel_shape.to_shape();
        const auto OC = static_cast<int64_t>(ks[ks.size() - 2]);
        if (static_cast<int64_t>(ks.back()) != K || static_cast<int64_t>(ov::shape_size(ks)) != OC * K)
            return false;
        // MatMul batch axes must be ones so the output is the flat [OC, P] or [P, OC] product.
        const auto out_rank = out_shape.rank().get_length();
        for (int64_t i = 0; i + 2 < out_rank; ++i) {
            if (out_shape[i] != 1)
                return false;
        }

        const auto weights = register_new_node<ov::op::v1::Reshape>(
            kernel,
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{OC, IC, KH, KW}),
            false);
        // Rounding commutes with the unfold and its zero padding, so round the image instead.
        ov::Output<ov::Node> input = image;
        for (auto it = converts.rbegin(); it != converts.rend(); ++it) {
            auto rounded = register_new_node<ov::op::v0::Convert>(input, (*it)->get_output_element_type(0));
            ov::copy_runtime_info(*it, rounded);
            // Not copied by copy_runtime_info, but it is what keeps the rounding from being folded.
            const auto& key = ov::DisablePrecisionConversion::get_type_info_static();
            const auto& source = (*it)->get_rt_info();
            if (const auto found = source.find(key); found != source.end())
                rounded->get_rt_info()[key] = found->second;
            input = rounded;
        }
        if (input.get_element_type() != kernel.get_element_type())
            input = register_new_node<ov::op::v0::Convert>(input, kernel.get_element_type());
        const auto conv =
            register_new_node<ov::op::v1::Convolution>(input,
                                                       weights,
                                                       eip->get_strides(),
                                                       ov::CoordinateDiff{pads_begin[2], pads_begin[3]},
                                                       ov::CoordinateDiff{pads_end[2], pads_end[3]},
                                                       ov::Strides{eip->get_rates()[0], eip->get_rates()[1]},
                                                       ov::op::PadType::EXPLICIT);
        // [N, OC, OH, OW] -> [OC, N, OH, OW] or [N, OH, OW, OC], then the MatMul's flat layout.
        const auto transposed = register_new_node<ov::op::v1::Transpose>(
            conv,
            ov::op::v0::Constant::create(
                ov::element::i64,
                {4},
                kernel_first ? std::vector<int64_t>{1, 0, 2, 3} : std::vector<int64_t>{0, 2, 3, 1}));
        std::vector<int64_t> target(static_cast<size_t>(out_rank), 1);
        target[out_rank - 2] = kernel_first ? OC : -1;
        target[out_rank - 1] = kernel_first ? -1 : OC;
        std::shared_ptr<ov::Node> result = register_new_node<ov::op::v1::Reshape>(
            transposed,
            ov::op::v0::Constant::create(ov::element::i64, {target.size()}, target),
            false);
        if (result->get_output_element_type(0) != matmul->get_output_element_type(0))
            result = register_new_node<ov::op::v0::Convert>(result, matmul->get_output_element_type(0));

        result->set_friendly_name(matmul->get_friendly_name());
        ov::copy_runtime_info(matmul, ov::NodeVector{weights, conv, transposed, result});
        ov::replace_node(matmul, result);
        return true;
    };
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(ov::pass::pattern::wrap_type<ov::op::v0::MatMul>(),
                                                                  "FuseIm2colMatMulToConvolution"),
                     callback);
}

}  // namespace ov::frontend::gguf::pass
