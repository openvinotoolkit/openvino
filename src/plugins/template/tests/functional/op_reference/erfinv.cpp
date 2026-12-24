// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/erfinv.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "base_reference_test.hpp"

namespace {
struct ErfInvParams {
    template <class IT>
    ErfInvParams(const ov::PartialShape& shape,
                 const ov::element::Type& iType,
                 const std::vector<IT>& iValues,
                 const std::vector<IT>& oValues)
        : pshape(shape),
          inType(iType),
          outType(iType),
          inputData(reference_tests::CreateTensor(iType, iValues)),
          refData(reference_tests::CreateTensor(iType, oValues)) {}

    ov::PartialShape pshape;
    ov::element::Type inType;
    ov::element::Type outType;
    ov::Tensor inputData;
    ov::Tensor refData;
};

class ReferenceErfInvLayerTest : public testing::TestWithParam<ErfInvParams>,
                                 public reference_tests::CommonReferenceTest {
public:
    void SetUp() override {
        auto params = GetParam();
        function = CreateFunction(params.pshape, params.inType);
        inputData = {params.inputData};
        refOutData = {params.refData};
        if (params.inType == ov::element::f32 || params.inType == ov::element::f64) {
            threshold = 2e-5f;
        }
    }
    static std::string getTestCaseName(const testing::TestParamInfo<ErfInvParams>& obj) {
        auto param = obj.param;
        std::ostringstream result;
        result << "shape=" << param.pshape << "_";
        result << "iType=" << param.inType << "_";
        result << "oType=" << param.outType;
        result << "_case=" << obj.index;
        return result.str();
    }

private:
    static std::shared_ptr<ov::Model> CreateFunction(const ov::PartialShape& input_shape,
                                                     const ov::element::Type& input_type) {
        const auto in = std::make_shared<ov::op::v0::Parameter>(input_type, input_shape);
        const auto erfinv = std::make_shared<ov::op::v17::ErfInv>(in);
        return std::make_shared<ov::Model>(ov::OutputVector{erfinv}, ov::ParameterVector{in});
    }
};

TEST_P(ReferenceErfInvLayerTest, CompareWithRefs) {
    Exec();
}

template <ov::element::Type_t IN_ET>
std::vector<ErfInvParams> generateErfInvFloatParams() {
    using T = typename ov::element_type_traits<IN_ET>::value_type;

    // Expected values computed from the Giles (2010) approximation at float32 precision.
    // The symmetric property erfinv(-x) = -erfinv(x) is verified across the full domain.
    std::vector<ErfInvParams> params{
        // Zero — must be exactly 0
        ErfInvParams(ov::PartialShape{1}, IN_ET, std::vector<T>{T(0.0f)}, std::vector<T>{T(0.0f)}),
        // Small-to-mid domain: ±0.1, ±0.3, ±0.5
        ErfInvParams(ov::PartialShape{6},
                     IN_ET,
                     std::vector<T>{T(0.1f), T(-0.1f), T(0.3f), T(-0.3f), T(0.5f), T(-0.5f)},
                     std::vector<T>{T(0.08885599f),
                                    T(-0.08885599f),
                                    T(0.27246271f),
                                    T(-0.27246271f),
                                    T(0.47693628f),
                                    T(-0.47693628f)}),
        // Mid-to-large domain: ±0.7, ±0.9
        ErfInvParams(ov::PartialShape{4},
                     IN_ET,
                     std::vector<T>{T(0.7f), T(-0.7f), T(0.9f), T(-0.9f)},
                     std::vector<T>{T(0.73286909f), T(-0.73286909f), T(1.16308725f), T(-1.16308725f)}),
    };

    // High domain (w >= 5, |x| >= 0.9966): ±0.999, ±0.9999
    // Skip for bf16 (rounds to ±1 → ±inf) and f16 (0.9999 rounds to 1.0)
    if (IN_ET == ov::element::Type_t::f32) {
        params.emplace_back(
            ErfInvParams(ov::PartialShape{4},
                         IN_ET,
                         std::vector<T>{T(0.999f), T(-0.999f), T(0.9999f), T(-0.9999f)},
                         std::vector<T>{T(2.32675376f), T(-2.32675376f), T(2.75106397f), T(-2.75106397f)}));
    } else if (IN_ET == ov::element::Type_t::f16) {
        // 0.999 is stored as 0.9990234375 in f16; expected values are erfinv of that input
        params.emplace_back(ErfInvParams(ov::PartialShape{2},
                                         IN_ET,
                                         std::vector<T>{T(0.9990234375f), T(-0.9990234375f)},
                                         std::vector<T>{T(2.33203125f), T(-2.33203125f)}));
    }
    // bf16: skip finite high-domain test entirely

    // Boundary: x=±1 → ±inf
    params.emplace_back(
        ErfInvParams(
            ov::PartialShape{2},
            IN_ET,
            std::vector<T>{T(1.0f), T(-1.0f)},
            std::vector<T>{T(std::numeric_limits<float>::infinity()), T(-std::numeric_limits<float>::infinity())}));

    return params;
}

// f64 uses higher-precision expected values from the Giles double-precision path.
std::vector<ErfInvParams> generateErfInvF64Params() {
    std::vector<ErfInvParams> params{
        ErfInvParams(ov::PartialShape{7},
                     ov::element::f64,
                     std::vector<double>{0.0, 0.1, -0.1, 0.5, -0.5, 0.9, -0.9},
                     std::vector<double>{0.0,
                                         0.08885599049425768,
                                         -0.08885599049425768,
                                         0.4769362762044699,
                                         -0.4769362762044699,
                                         1.1630871536766741,
                                         -1.1630871536766741}),
        // High domain (w >= 5, |x| >= 0.9966): ±0.999, ±0.9999
        ErfInvParams(ov::PartialShape{4},
                     ov::element::f64,
                     std::vector<double>{0.999, -0.999, 0.9999, -0.9999},
                     std::vector<double>{2.3267537568654619,
                                         -2.3267537568654619,
                                         2.7510639731551110,
                                         -2.7510639731551110}),
        ErfInvParams(
            ov::PartialShape{2},
            ov::element::f64,
            std::vector<double>{1.0, -1.0},
            std::vector<double>{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}),
    };
    return params;
}

std::vector<ErfInvParams> generateErfInvCombinedParams() {
    const std::vector<std::vector<ErfInvParams>> typeParams{generateErfInvFloatParams<ov::element::Type_t::f32>(),
                                                            generateErfInvFloatParams<ov::element::Type_t::f16>(),
                                                            generateErfInvFloatParams<ov::element::Type_t::bf16>(),
                                                            generateErfInvF64Params()};
    std::vector<ErfInvParams> combinedParams;
    for (const auto& p : typeParams) {
        combinedParams.insert(combinedParams.end(), p.begin(), p.end());
    }
    return combinedParams;
}

INSTANTIATE_TEST_SUITE_P(smoke_ErfInv_With_Hardcoded_Refs,
                         ReferenceErfInvLayerTest,
                         testing::ValuesIn(generateErfInvCombinedParams()),
                         ReferenceErfInvLayerTest::getTestCaseName);

// Dedicated edge-case test: |x|>1 must produce NaN, x=±1 must produce ±inf.
class ReferenceErfInvEdgeCaseTest : public reference_tests::CommonReferenceTest {
public:
    void SetUp() {
        const auto in = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4});
        function = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v17::ErfInv>(in)},
                                               ov::ParameterVector{in});
        // inputs: two out-of-domain values, then the two boundary values
        inputData = {reference_tests::CreateTensor(ov::element::f32, std::vector<float>{2.0f, -1.5f, 1.0f, -1.0f})};
    }

    void Validate() override {
        const auto* data = inferRequest.get_tensor(executableNetwork.output(0)).data<float>();
        EXPECT_TRUE(std::isnan(data[0])) << "erfinv(2) expected NaN, got " << data[0];
        EXPECT_TRUE(std::isnan(data[1])) << "erfinv(-1.5) expected NaN, got " << data[1];
        EXPECT_TRUE(std::isinf(data[2]) && data[2] > 0) << "erfinv(1) expected +inf, got " << data[2];
        EXPECT_TRUE(std::isinf(data[3]) && data[3] < 0) << "erfinv(-1) expected -inf, got " << data[3];
    }
};

TEST(ErfInvEdgeCases, OutOfDomainAndBoundary) {
    ReferenceErfInvEdgeCaseTest test;
    test.SetUp();
    test.Exec();
}

}  // namespace
