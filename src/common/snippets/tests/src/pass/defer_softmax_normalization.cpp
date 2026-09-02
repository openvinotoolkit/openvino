// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/pass/defer_softmax_normalization.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/subtract.hpp"
#include "snippets/lowered/port_descriptor.hpp"
#include "snippets/op/brgemm.hpp"
#include "snippets/op/convert_saturation.hpp"
#include "snippets/op/powerstatic.hpp"
#include "snippets/op/reduce.hpp"
#include "snippets/utils/utils.hpp"

using namespace ov;

namespace {

// The inputs of DeferSoftmaxNormalization: what SoftmaxDecomposition and CommonFakeQuantizeDecomposition leave in front
// of an int8 Brgemm. Each declining test changes one field.
struct Chain {
    PartialShape scores{1, 2, 8, 8};
    PartialShape values{1, 2, 8, 4};
    size_t max_axis = 3;
    size_t sum_axis = 3;
    float power = -1.F;
    bool shift_by_row_max = true;
    bool row_max_of_other_tensor = false;
    float clamp_low = 0.F;
    float clamp_high = 1.F;
    float scale = 255.F;
    bool round = false;
    bool convert_saturation = true;
    element::Type quantize_to = element::u8;
    std::vector<size_t> a_layout;
    std::vector<size_t> c_layout;
};

// A second consumer of one of the values between the normalized probabilities and the Brgemm output.
enum class Tap : uint8_t { normalized, clamp_low, clamp_high, scaled, rounded, quantized, brgemm };

std::shared_ptr<Node> scalar(float value) {
    return op::v0::Constant::create(element::f32, Shape{}, {value});
}

struct DecomposedSoftmax {
    std::shared_ptr<op::v0::Parameter> scores;
    std::shared_ptr<Node> exp;
    std::shared_ptr<Node> row_sum_reciprocal;
    std::shared_ptr<Node> normalized;
};

DecomposedSoftmax decompose_softmax(const Chain& chain) {
    DecomposedSoftmax softmax;
    softmax.scores = std::make_shared<op::v0::Parameter>(element::f32, chain.scores);
    Output<Node> exp_input = softmax.scores;
    if (chain.shift_by_row_max) {
        Output<Node> max_input = softmax.scores;
        if (chain.row_max_of_other_tensor) {
            max_input = std::make_shared<op::v0::Relu>(softmax.scores);
        }
        const auto reduce_max = std::make_shared<snippets::op::ReduceMax>(max_input, chain.max_axis);
        snippets::op::ReduceBase::compute_and_set_reduce_subtensors(reduce_max);
        exp_input = std::make_shared<op::v1::Subtract>(softmax.scores, reduce_max);
    }
    softmax.exp = std::make_shared<op::v0::Exp>(exp_input);
    const auto reduce_sum = std::make_shared<snippets::op::ReduceSum>(softmax.exp, chain.sum_axis);
    snippets::op::ReduceBase::compute_and_set_reduce_subtensors(reduce_sum);
    softmax.row_sum_reciprocal = std::make_shared<snippets::op::PowerStatic>(reduce_sum, chain.power);
    softmax.normalized = std::make_shared<op::v1::Multiply>(softmax.exp, softmax.row_sum_reciprocal);
    return softmax;
}

struct Quantizer {
    std::shared_ptr<Node> clamp_low;
    std::shared_ptr<Node> clamp_high;
    std::shared_ptr<Node> scaled;
    std::shared_ptr<Node> rounded;
    std::shared_ptr<Node> quantized;
};

Quantizer quantize(const Output<Node>& probabilities, const Chain& chain) {
    Quantizer quantizer;
    quantizer.clamp_low = std::make_shared<op::v1::Maximum>(probabilities, scalar(chain.clamp_low));
    quantizer.clamp_high = std::make_shared<op::v1::Minimum>(quantizer.clamp_low, scalar(chain.clamp_high));
    quantizer.scaled = std::make_shared<op::v1::Multiply>(quantizer.clamp_high, scalar(chain.scale));
    Output<Node> rounded = quantizer.scaled;
    if (chain.round) {
        quantizer.rounded = std::make_shared<op::v5::Round>(rounded, op::v5::Round::RoundMode::HALF_TO_EVEN);
        rounded = quantizer.rounded;
    }
    if (chain.convert_saturation) {
        quantizer.quantized = std::make_shared<snippets::op::ConvertSaturation>(rounded, chain.quantize_to);
    } else {
        quantizer.quantized = std::make_shared<op::v0::Convert>(rounded, chain.quantize_to);
    }
    return quantizer;
}

std::shared_ptr<Node> make_brgemm(const Output<Node>& a, const Output<Node>& b, const Chain& chain) {
    const auto brgemm = std::make_shared<snippets::op::Brgemm>(a, b);
    const std::vector<size_t> subtensor(2, snippets::utils::get_full_dim_value());
    snippets::lowered::PortDescriptorUtils::set_port_descriptor(brgemm->input(0), subtensor, chain.a_layout);
    snippets::lowered::PortDescriptorUtils::set_port_descriptor(brgemm->output(0), subtensor, chain.c_layout);
    brgemm->validate_and_infer_types();
    return brgemm;
}

std::shared_ptr<Model> getModel(const Chain& chain, const std::vector<Tap>& taps = {}) {
    const auto softmax = decompose_softmax(chain);
    const auto values = std::make_shared<op::v0::Parameter>(element::i8, chain.values);
    const auto quantizer = quantize(softmax.normalized, chain);
    const auto brgemm = make_brgemm(quantizer.quantized, values, chain);
    const auto dequantized = std::make_shared<snippets::op::ConvertSaturation>(brgemm, element::f32);

    OutputVector outputs{std::make_shared<op::v1::Multiply>(dequantized, scalar(1.F / 255.F))};
    for (const auto tap : taps) {
        switch (tap) {
        case Tap::normalized:
            outputs.emplace_back(softmax.normalized);
            break;
        case Tap::clamp_low:
            outputs.emplace_back(quantizer.clamp_low);
            break;
        case Tap::clamp_high:
            outputs.emplace_back(quantizer.clamp_high);
            break;
        case Tap::scaled:
            outputs.emplace_back(quantizer.scaled);
            break;
        case Tap::rounded:
            outputs.emplace_back(quantizer.rounded);
            break;
        case Tap::quantized:
            outputs.emplace_back(quantizer.quantized);
            break;
        case Tap::brgemm:
            outputs.emplace_back(brgemm);
            break;
        }
    }
    return std::make_shared<Model>(outputs, ParameterVector{softmax.scores, values});
}

std::shared_ptr<Model> getModelRef(const Chain& chain) {
    const auto softmax = decompose_softmax(chain);
    const auto values = std::make_shared<op::v0::Parameter>(element::i8, chain.values);
    const auto brgemm = make_brgemm(quantize(softmax.exp, chain).quantized, values, chain);
    brgemm->add_control_dependency(softmax.row_sum_reciprocal);
    const auto dequantized = std::make_shared<snippets::op::ConvertSaturation>(brgemm, element::f32);
    const auto rescaled = std::make_shared<op::v1::Multiply>(dequantized, softmax.row_sum_reciprocal);

    const auto result = std::make_shared<op::v1::Multiply>(rescaled, scalar(1.F / 255.F));
    return std::make_shared<Model>(OutputVector{result}, ParameterVector{softmax.scores, values});
}

}  // namespace

class DeferSoftmaxNormalizationTests : public TransformationTestsF {
public:
    DeferSoftmaxNormalizationTests() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<snippets::pass::DeferSoftmaxNormalization>();
    }
};

TEST_F(DeferSoftmaxNormalizationTests, Deferred) {
    model = getModel(Chain{});
    model_ref = getModelRef(Chain{});
}

TEST_F(DeferSoftmaxNormalizationTests, DeferredWithRound) {
    Chain chain;
    chain.round = true;
    model = getModel(chain);
    model_ref = getModelRef(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, DeferredWithConvert) {
    Chain chain;
    chain.convert_saturation = false;
    model = getModel(chain);
    model_ref = getModelRef(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, DeferredWithWideClamp) {
    Chain chain;
    chain.clamp_low = -1.F;
    chain.clamp_high = 2.F;
    chain.scale = 127.F;
    model = getModel(chain);
    model_ref = getModelRef(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, DeferredWithDynamicRows) {
    Chain chain;
    chain.scores = PartialShape{-1, 2, -1, 8};
    chain.values = PartialShape{-1, 2, 8, 4};
    model = getModel(chain);
    model_ref = getModelRef(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenExpIsNotShiftedByRowMax) {
    Chain chain;
    chain.shift_by_row_max = false;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenRowMaxIsOfAnotherTensor) {
    Chain chain;
    chain.row_max_of_other_tensor = true;
    model = getModel(chain);
}

// A range calibrated on the normalized probabilities stops below 1.0 and would clip the row maximum of exp.
TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenClampStopsBelowOne) {
    Chain chain;
    chain.clamp_high = 0.820726F;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenClampRaisesTheFloor) {
    Chain chain;
    chain.clamp_low = 0.01F;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenScaleOverflowsU8) {
    Chain chain;
    chain.scale = 256.F;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenScaleIsNegative) {
    Chain chain;
    chain.scale = -255.F;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenQuantizedToI8) {
    Chain chain;
    chain.quantize_to = element::i8;
    chain.scale = 127.F;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenRowMaxReducesAnotherAxis) {
    Chain chain;
    chain.max_axis = 2;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenRowSumsReduceAnotherAxis) {
    Chain chain;
    chain.sum_axis = 2;
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenRowSumsAreNotInverted) {
    Chain chain;
    chain.power = -0.5F;
    model = getModel(chain);
}

// A transpose folded into a Brgemm port makes its rows something else than the softmax rows.
TEST_F(DeferSoftmaxNormalizationTests, NotDeferredPastFoldedOperandTranspose) {
    Chain chain;
    chain.scores = PartialShape{1, 8, 8, 8};
    chain.values = PartialShape{1, 8, 8, 4};
    chain.a_layout = {0, 2, 1, 3};
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredPastFoldedOutputTranspose) {
    Chain chain;
    chain.scores = PartialShape{1, 8, 8, 8};
    chain.values = PartialShape{1, 8, 8, 4};
    chain.c_layout = {0, 2, 1, 3};
    model = getModel(chain);
}

TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenReducedDimensionIsDynamic) {
    Chain chain;
    chain.scores = PartialShape{1, 2, 8, -1};
    chain.values = PartialShape{1, 2, -1, 4};
    model = getModel(chain);
}

// 255 * 128 * 65794 > INT32_MAX: the i32 accumulator could wrap on a deferred row.
TEST_F(DeferSoftmaxNormalizationTests, NotDeferredWhenAccumulatorCannotHoldDeferredRow) {
    Chain chain;
    chain.scores = PartialShape{1, 1, 2, 65794};
    chain.values = PartialShape{1, 1, 65794, 4};
    model = getModel(chain);
}

class DeferSoftmaxNormalizationSecondConsumerTests : public DeferSoftmaxNormalizationTests,
                                                     public testing::WithParamInterface<Tap> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<Tap>& info) {
        const std::vector<std::string>
            names{"normalized", "clamp_low", "clamp_high", "scaled", "rounded", "quantized", "brgemm"};
        return names[static_cast<size_t>(info.param)];
    }
};

TEST_P(DeferSoftmaxNormalizationSecondConsumerTests, NotDeferred) {
    Chain chain;
    chain.round = GetParam() == Tap::rounded;
    model = getModel(chain, {GetParam()});
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_DeferSoftmaxNormalization,
                         DeferSoftmaxNormalizationSecondConsumerTests,
                         testing::Values(Tap::normalized,
                                         Tap::clamp_low,
                                         Tap::clamp_high,
                                         Tap::scaled,
                                         Tap::rounded,
                                         Tap::quantized,
                                         Tap::brgemm),
                         DeferSoftmaxNormalizationSecondConsumerTests::getTestCaseName);
