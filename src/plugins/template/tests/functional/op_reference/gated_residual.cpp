// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/gated_residual.hpp"

#include <gtest/gtest.h>

#include "base_reference_test.hpp"
#include "openvino/op/parameter.hpp"

using namespace reference_tests;
using namespace ov;

namespace {

using GatedResidual = op::internal::GatedResidual;

// Expected values are computed independently in float64 (numpy) from the formulas in gated_residual.hpp.
struct GatedResidualManifoldParams {
    GatedResidual::Config config;
    std::vector<reference_tests::Tensor> inputs;
    std::vector<reference_tests::Tensor> expected;
    std::string name;
};

class ReferenceGatedResidualManifoldTest : public testing::TestWithParam<GatedResidualManifoldParams>,
                                           public CommonReferenceTest {
public:
    void SetUp() override {
        const auto& params = GetParam();
        ParameterVector parameters;
        OutputVector args;
        for (const auto& input : params.inputs) {
            parameters.push_back(std::make_shared<op::v0::Parameter>(input.type, input.shape));
            args.push_back(parameters.back());
            inputData.push_back(input.data);
        }
        const auto op = std::make_shared<GatedResidual>(args, params.config);
        function = std::make_shared<Model>(op->outputs(), parameters);
        for (const auto& expected : params.expected) {
            refOutData.push_back(expected.data);
        }
        threshold = 1e-5f;
        abs_threshold = 1e-5f;
    }

    static std::string getTestCaseName(const testing::TestParamInfo<GatedResidualManifoldParams>& obj) {
        std::ostringstream result;
        result << "type=" << obj.param.inputs[0].type << "_" << obj.param.name;
        return result.str();
    }
};

TEST_P(ReferenceGatedResidualManifoldTest, CompareWithHardcodedRefs) {
    Exec();
}

GatedResidual::Config manifold_config(GatedResidual::Mode mode) {
    // C = 4 branches of D = 3 channels
    GatedResidual::Config config{mode, 4, 3, 0, 1e-6F, false};
    config.kind = GatedResidual::Kind::MANIFOLD;
    return config;
}

reference_tests::Tensor f32(const Shape& shape, const std::vector<float>& values) {
    return reference_tests::Tensor(element::f32, shape, values);
}

std::vector<GatedResidualManifoldParams> generate_params() {
    std::vector<GatedResidualManifoldParams> params;
    // WRITE: out[d] = post[d] * Y + sum_s comb[s][d] * R_s
    params.push_back(GatedResidualManifoldParams{
        manifold_config(GatedResidual::Mode::WRITE),
        {f32({1, 2, 12}, {0.7043f, -0.4834f, 0.6322f,  -0.6993f, -0.4538f, 0.495f,  0.5873f,  -0.5253f,
                          0.5557f, -0.508f,  -0.8027f, 0.4408f,  -0.4242f, 0.8373f, 0.4327f,  0.4865f,
                          0.1476f, -0.8432f, -0.1398f, 0.7458f,  -0.1392f, 0.4681f, -0.2341f, -0.4936f}),
         f32({1, 2, 3}, {0.4589f, 0.2165f, -0.2462f, -0.6689f, -0.2166f, 0.7394f}),
         f32({1, 2, 4}, {1.864f, 0.2661f, 1.497f, 0.3151f, 1.0052f, 0.8421f, 0.4957f, 1.1176f}),
         f32({1, 2, 4, 4},
             {0.035f,  0.4998f, 0.0646f, 0.3998f, 0.0169f, 0.2649f, 0.2213f, 0.447f,  0.1538f, 0.5016f, 0.1741f,
              0.4725f, 0.3935f, 0.4267f, 0.0825f, 0.535f,  0.5563f, 0.2416f, 0.0893f, 0.0711f, 0.0018f, 0.0464f,
              0.393f,  0.2992f, 0.5947f, 0.2027f, 0.1001f, 0.2478f, 0.2484f, 0.4793f, 0.1542f, 0.4472f})},
        {f32({1, 2, 12}, {0.75865067f,  -0.01768581f, -0.16950284f, 0.36670394f,  -0.91020686f, 0.84841372f,
                          0.63805492f,  0.03476944f,  -0.08506441f, 0.11931068f,  -1.0055415f,  0.89483719f,
                          -0.87434806f, 0.63370617f,  0.77704565f,  -0.44717094f, 0.06571099f,  0.42326626f,
                          -0.12007325f, 0.06396543f,  -0.01626395f, -0.45747058f, -0.05825849f, 0.34960129f})},
        "manifold_write"});
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_GatedResidual_With_Hardcoded_Refs,
                         ReferenceGatedResidualManifoldTest,
                         testing::ValuesIn(generate_params()),
                         ReferenceGatedResidualManifoldTest::getTestCaseName);

}  // namespace
