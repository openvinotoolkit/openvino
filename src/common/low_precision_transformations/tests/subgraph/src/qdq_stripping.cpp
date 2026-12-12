// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "low_precision/qdq_stripping.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "ov_lpt_models/qdq_stripping.hpp"

using namespace testing;
using namespace ov::builder::subgraph;

using QDQStrippingTestParams = std::tuple<bool, ov::element::Type>;

class QDQStrippingTest : public TransformationTestsF, public WithParamInterface<QDQStrippingTestParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<QDQStrippingTestParams>& info) {
        const auto& [need_weights_adjustment, quantization_precision] = info.param;
        return std::string(need_weights_adjustment ? "WeightsAdjusted" : "WeightsOriginal") + "_" +
               quantization_precision.get_type_name();
    }

    QDQStrippingTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

    void SetUp() override {
        using namespace ov::element;
        TransformationTestsF::SetUp();
        const auto& [need_weights_adjustment, quantization_precision] = GetParam();
        manager.register_pass<ov::pass::low_precision::QDQStripping>(TypeVector{i16, u16},
                                                                     std::set<size_t>{65536},
                                                                     need_weights_adjustment);
    }
};

TEST_P(QDQStrippingTest, smoke_LPT_SharedDQ) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_shared_dq_pattern(input_shape, quantization_precision);
    model_ref =
        QDQStrippingFunction::build_shared_dq_pattern_ref(input_shape, quantization_precision, need_weights_adjustment);
}

TEST_P(QDQStrippingTest, NeedScalingMulMatMul) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_mul_matmul_pattern(input_shape, quantization_precision);
    model_ref = QDQStrippingFunction::build_mul_matmul_pattern_ref(input_shape,
                                                                   quantization_precision,
                                                                   need_weights_adjustment);
}

TEST_P(QDQStrippingTest, NeedScalingMatMulWithBias) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 128};
    model = QDQStrippingFunction::build_matmul_with_bias_pattern(input_shape, quantization_precision);
    model_ref = QDQStrippingFunction::build_matmul_with_bias_pattern_ref(input_shape,
                                                                         quantization_precision,
                                                                         need_weights_adjustment);
}

TEST_P(QDQStrippingTest, NeedScalingResidualBlock) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_residual_block_pattern(input_shape, quantization_precision);
    model_ref = QDQStrippingFunction::build_residual_block_pattern_ref(input_shape,
                                                                       quantization_precision,
                                                                       need_weights_adjustment);
}

TEST_P(QDQStrippingTest, NeedScalingResidualBlockNoFinalMVN) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_residual_block_pattern(input_shape,
                                                               quantization_precision,
                                                               /*skip_final_mvn=*/true);
    model_ref = QDQStrippingFunction::build_residual_block_pattern_ref(input_shape,
                                                                       quantization_precision,
                                                                       need_weights_adjustment,
                                                                       true);
}

TEST_P(QDQStrippingTest, NeedScalingForwardBias) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 128};
    model = QDQStrippingFunction::build_forward_bias_pattern(input_shape, quantization_precision);
    model_ref = QDQStrippingFunction::build_forward_bias_pattern_ref(input_shape,
                                                                     quantization_precision,
                                                                     need_weights_adjustment);
}

// No scale-invariant layers: stripped FQs must keep their ranges with Clamp, otherwise the
// saturation (e.g. the ReLU folded into QuantizeLinear with zero point 0) is lost.
TEST_P(QDQStrippingTest, ConvChainNoScaleInvariant) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_conv_chain_pattern(input_shape, quantization_precision);
    model_ref = QDQStrippingFunction::build_conv_chain_pattern_ref(input_shape,
                                                                   quantization_precision,
                                                                   need_weights_adjustment);
}

TEST_P(QDQStrippingTest, FQOnModelOutputIsReplacedWithClamp) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_fq_on_model_output_pattern(input_shape, quantization_precision);
    model_ref = QDQStrippingFunction::build_fq_on_model_output_pattern_ref(input_shape, quantization_precision);
    // Other consumers of the replaced FQ (Relu) must use the same Clamp as well
    comparator.enable(FunctionsComparator::CmpValues::CONSUMERS_COUNT);
}

// Identical QDQs must be fused before SharedOpOptimization merges them up to the DQ Multiply
TEST_P(QDQStrippingTest, IdenticalSiblingQDQsOnModelOutputs) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_identical_sibling_qdqs_on_model_outputs_pattern(input_shape,
                                                                                        quantization_precision);
    model_ref = QDQStrippingFunction::build_identical_sibling_qdqs_on_model_outputs_pattern_ref(input_shape,
                                                                                                quantization_precision);
    comparator.enable(FunctionsComparator::CmpValues::CONSUMERS_COUNT);
}

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         QDQStrippingTest,
                         Combine(Bool(), Values(ov::element::u16, ov::element::i16)),
                         QDQStrippingTest::getTestCaseName);

class QDQStrippingTestMixed : public TransformationTestsF, public WithParamInterface<QDQStrippingTestParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<QDQStrippingTestParams>& info) {
        const auto& [need_weights_adjustment, quantization_precision] = info.param;
        return std::string(need_weights_adjustment ? "WeightsAdjusted" : "WeightsOriginal") + "_" +
               quantization_precision.get_type_name();
    }

    QDQStrippingTestMixed() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

    void SetUp() override {
        using namespace ov::element;
        TransformationTestsF::SetUp();
        const auto& [need_weights_adjustment, quantization_precision] = GetParam();
        manager.register_pass<ov::pass::low_precision::QDQStripping>(TypeVector{i8, u8},
                                                                     std::set<size_t>{256},
                                                                     need_weights_adjustment);
    }
};

TEST_P(QDQStrippingTestMixed, MixedPrecision) {
    const auto& [need_weights_adjustment, quantization_precision] = GetParam();
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_mixed_precision_pattern(input_shape, quantization_precision);
    model_ref = QDQStrippingFunction::build_mixed_precision_pattern_ref(input_shape,
                                                                        quantization_precision,
                                                                        need_weights_adjustment);
}

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         QDQStrippingTestMixed,
                         Combine(Bool(), Values(ov::element::u8, ov::element::i8)),
                         QDQStrippingTestMixed::getTestCaseName);

// A u16 QDQ with zero point 0 saturates negatives to 0. The saturation must survive stripping,
// otherwise the ReLU folded into QuantizeLinear is silently removed.
class QDQStrippingClampTest : public TransformationTestsF {
public:
    QDQStrippingClampTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::low_precision::QDQStripping>(ov::element::TypeVector{ov::element::u16},
                                                                     std::set<size_t>{65536},
                                                                     false);
    }
};

TEST_F(QDQStrippingClampTest, KeepsSaturationAtZero) {
    const auto input_shape = ov::PartialShape{1, 3, 8, 8};
    model = QDQStrippingFunction::build_negative_clamp_pattern(input_shape, ov::element::u16);
    model_ref = QDQStrippingFunction::build_negative_clamp_pattern_ref(input_shape, ov::element::u16);
}
