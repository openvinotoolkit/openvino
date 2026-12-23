// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/mean_pooling_f16.hpp"

#include <algorithm>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace test {

namespace {

constexpr size_t BATCH = 2;
constexpr size_t HIDDEN = 128;
// the valid tokens of the second sequence, the rest is padding: 1537 for 2048 (the masked sum still exceeds the f16
// range) and 2049 for 4096 (the first count that is not exact in f16, 2048 in f16)
size_t valid_tokens(size_t length) {
    return std::min(length / 4 * 3 + 1, size_t{2049});
}

std::string form_name(MeanPoolingForm form) {
    switch (form) {
    case MeanPoolingForm::MASKED:
        return "masked";
    case MeanPoolingForm::MASKED_F32:
        return "masked_f32";
    case MeanPoolingForm::MASKED_F32_CLAMPED:
        return "masked_f32_clamped";
    case MeanPoolingForm::STATIC:
        return "static";
    }
    OPENVINO_THROW("Unexpected MeanPoolingForm");
}

std::shared_ptr<ov::Model> make_static_mean(size_t length) {
    // all tokens, 1 / length as an f32 Constant (exact for powers of 2)
    auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{BATCH, length, HIDDEN});
    auto sequence_axis = utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
    auto inv_length = utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{1.f / length});
    auto mean =
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v1::ReduceSum>(hidden, sequence_axis, false),
                                               inv_length);
    return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden}, "MeanPooling");
}

std::shared_ptr<ov::Model> make_masked_mean(size_t length, const ov::element::Type& mask_type, bool clamped = false) {
    auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{BATCH, length, HIDDEN});
    auto mask = std::make_shared<ov::op::v0::Parameter>(mask_type, ov::Shape{BATCH, length});
    auto sequence_axis = utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});

    std::shared_ptr<ov::Node> expanded_mask = std::make_shared<ov::op::v0::Unsqueeze>(
        mask,
        utils::make_constant(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}));
    std::shared_ptr<ov::Node> count = std::make_shared<ov::op::v1::ReduceSum>(mask, sequence_axis, true);
    if (mask_type != ov::element::f32) {
        expanded_mask = std::make_shared<ov::op::v0::Convert>(expanded_mask, ov::element::f32);
        count = std::make_shared<ov::op::v0::Convert>(count, ov::element::f32);
    }
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(hidden, expanded_mask),
                                                       sequence_axis,
                                                       false);
    if (clamped) {
        // count.clamp(min=1): the count under the guard must keep f32 as well, an f16 count gives 2048 for 2049
        count = std::make_shared<ov::op::v1::Maximum>(
            count,
            utils::make_constant(ov::element::f32, ov::Shape{}, std::vector<float>{1.f}));
    }
    auto mean = std::make_shared<ov::op::v1::Divide>(sum, count);
    // the mean is the only Result: a count Result keeps its f16 precision as on master (2049 -> 2048, by design: only
    // the mean edge of the count is f32), which one abs_threshold for all Results can't accept; the unit test
    // MarkSumDivCountTest.F32MaskCountWithOtherConsumers covers a count with other consumers
    return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden, mask}, "MeanPooling");
}

std::shared_ptr<ov::Model> make_mean(MeanPoolingForm form, size_t length) {
    switch (form) {
    case MeanPoolingForm::MASKED:
        return make_masked_mean(length, ov::element::i64);
    case MeanPoolingForm::MASKED_F32:
        return make_masked_mean(length, ov::element::f32);
    case MeanPoolingForm::MASKED_F32_CLAMPED:
        return make_masked_mean(length, ov::element::f32, true);
    case MeanPoolingForm::STATIC:
        return make_static_mean(length);
    }
    OPENVINO_THROW("Unexpected MeanPoolingForm");
}

}  // namespace

std::string MeanPoolingF16Test::getTestCaseName(const testing::TestParamInfo<MeanPoolingF16Params>& obj) {
    const auto& [length, form, device] = obj.param;
    return "length=" + std::to_string(length) + "_mean=" + form_name(form) + "_device=" + device;
}

void MeanPoolingF16Test::SetUp() {
    const auto& [length, form, device] = GetParam();
    targetDevice = device;
    configuration.insert(ov::hint::inference_precision(ov::element::f16));
    // the inputs are exact in f16: an f32 sum and count give errors far below this threshold, which stays above the f16
    // rounding of the mean (1/64 at 55) so that a mean returned in f16 passes; an f16 sum overflows (inf), and an f16
    // count (2049 -> 2048) with the mean in f16 gives about 0.027 (55 / 2048)
    abs_threshold = 0.02;
    rel_threshold = 0;

    function = make_mean(form, length);
}

void MeanPoolingF16Test::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto& model_inputs = function->inputs();
    // values in [54, 56) with step 1/32, exact in f16: the sum of about 1200 tokens exceeds the f16 range
    utils::InputGenerateData hidden_data(54, 2, 32);
    inputs.insert({model_inputs[0].get_node_shared_ptr(),
                   utils::create_and_fill_tensor(ov::element::f32, targetInputStaticShapes[0], hidden_data)});
    if (model_inputs.size() == 1) {
        return;  // static length: no mask
    }
    const auto& mask_shape = targetInputStaticShapes[1];
    // the mask in the type of its Parameter: i64 (MASKED) or f32 (MASKED_F32, MASKED_F32_CLAMPED)
    ov::Tensor mask(model_inputs[1].get_element_type(), mask_shape);
    const bool f32_mask = mask.get_element_type() == ov::element::f32;
    const auto length = mask_shape[1];
    for (size_t b = 0; b < mask_shape[0]; b++) {
        const auto valid = b == 0 ? length : valid_tokens(length);
        for (size_t i = 0; i < length; i++) {
            if (f32_mask) {
                mask.data<float>()[b * length + i] = i < valid ? 1.f : 0.f;
            } else {
                mask.data<int64_t>()[b * length + i] = i < valid ? 1 : 0;
            }
        }
    }
    inputs.insert({model_inputs[1].get_node_shared_ptr(), mask});
}

}  // namespace test
}  // namespace ov
