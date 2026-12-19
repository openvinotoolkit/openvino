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

GatedResidual::Config manifold_read_config(size_t sinkhorn_iterations) {
    auto config = manifold_config(GatedResidual::Mode::READ);
    config.produce_write_gate = true;
    config.sinkhorn_iterations = sinkhorn_iterations;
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

    // RMS denominator sqrt(1 + 3) = 2. A unit projection yields sigmoid(0.5).
    // Uniform mixing logits give (1/4 + 1/8) / (4 * 3/8 + 1/8) = 3/13.
    auto distinct_eps = manifold_read_config(1);
    distinct_eps.epsilon = 3.f;
    distinct_eps.mix_eps = 0.125f;
    std::vector<float16> projection(24 * 12, float16(0.f));
    projection[0] = float16(1.f);
    params.push_back(GatedResidualManifoldParams{distinct_eps,
                                                 {f32({1, 12}, std::vector<float>(12, 1.f)),
                                                  f32({12}, std::vector<float>(12, 1.f)),
                                                  reference_tests::Tensor(element::f16, Shape{24, 12}, projection),
                                                  f32({3}, {1.f, 1.f, 1.f}),
                                                  f32({24}, std::vector<float>(24, 0.f))},
                                                 {f32({1, 3}, std::vector<float>(3, 2.62245933f)),
                                                  f32({1, 4}, std::vector<float>(4, 1.f)),
                                                  f32({1, 4, 4}, std::vector<float>(16, 3.f / 13.f))},
                                                 "manifold_read_distinct_eps_mixed_precision"});

    // READ inputs: C = 4 branches of D = 3, a gain that is not all ones
    const auto read_inputs = std::vector<reference_tests::Tensor>{
        f32({1, 2, 12}, {1.4087f, -0.9668f, 1.2644f,  -1.3985f, -0.9077f, 0.99f,   1.1746f,  -1.0507f,
                         1.1114f, -1.0161f, -1.6054f, 0.8815f,  -0.8484f, 1.6747f, 0.8654f,  0.9731f,
                         0.2952f, -1.6865f, -0.2797f, 1.4916f,  -0.2784f, 0.9361f, -0.4682f, -0.9872f}),
        f32({12},
            {1.2294f, 1.1082f, 0.8769f, 0.6655f, 0.8917f, 1.3697f, 1.48f, 0.5923f, 1.2761f, 0.6195f, 1.0029f, 0.9123f}),
        f32({24, 12},
            {-0.2802f, 0.0653f,  -0.4417f, 0.3331f,  -0.3923f, 0.1664f,  -0.4719f, -0.0586f, -0.1312f, 0.245f,
             -0.2437f, 0.336f,   -0.2098f, 0.2875f,  0.1559f,  0.2112f,  -0.3625f, 0.3917f,  0.4272f,  -0.0973f,
             -0.3512f, -0.3815f, -0.4969f, -0.4227f, 0.155f,   -0.0013f, 0.4912f,  -0.1622f, -0.3332f, -0.087f,
             -0.0861f, 0.2988f,  -0.243f,  0.2454f,  0.1511f,  0.031f,   -0.4236f, -0.0199f, -0.022f,  0.1246f,
             -0.2313f, -0.418f,  0.3722f,  -0.2511f, 0.3311f,  0.4781f,  -0.297f,  -0.2665f, -0.2786f, -0.2272f,
             -0.0639f, 0.2468f,  0.0788f,  0.4102f,  0.2361f,  -0.0755f, -0.3156f, -0.428f,  -0.4716f, -0.3319f,
             -0.4453f, -0.394f,  0.1071f,  0.4072f,  0.2482f,  -0.4279f, 0.2528f,  0.2888f,  -0.1635f, -0.2966f,
             0.0649f,  0.2526f,  -0.2307f, 0.4966f,  0.1456f,  0.1805f,  0.3464f,  -0.2187f, -0.0806f, 0.4515f,
             -0.1932f, 0.1793f,  -0.0266f, -0.0508f, -0.3306f, 0.2625f,  0.4076f,  0.0931f,  0.2705f,  0.3934f,
             0.0354f,  0.0348f,  0.0374f,  -0.3852f, 0.4022f,  0.4695f,  0.4864f,  -0.2683f, -0.2365f, 0.4384f,
             -0.4363f, -0.1891f, -0.3179f, -0.2387f, -0.157f,  -0.2289f, 0.1702f,  -0.2284f, 0.1492f,  -0.0674f,
             -0.2593f, 0.1319f,  0.116f,   0.0021f,  -0.3265f, 0.3473f,  -0.3243f, -0.1795f, 0.3983f,  0.1289f,
             -0.171f,  -0.0499f, -0.4367f, 0.2042f,  0.0796f,  -0.2279f, -0.2633f, 0.1365f,  -0.0406f, 0.045f,
             -0.4993f, 0.2655f,  -0.2758f, -0.3516f, 0.0268f,  -0.3971f, 0.1114f,  -0.4154f, -0.1668f, -0.4809f,
             0.2429f,  0.392f,   0.481f,   -0.1414f, -0.4097f, -0.1025f, -0.0829f, -0.2207f, -0.015f,  -0.3628f,
             0.3436f,  0.2388f,  -0.2639f, 0.4104f,  0.089f,   0.0641f,  0.3714f,  -0.2785f, 0.2447f,  -0.3806f,
             -0.2552f, 0.2468f,  0.232f,   -0.3139f, 0.0306f,  -0.0952f, -0.1516f, -0.215f,  0.2866f,  0.2904f,
             0.4448f,  0.4666f,  -0.4937f, -0.2536f, 0.0239f,  0.4272f,  0.0962f,  -0.4126f, 0.184f,   -0.1878f,
             -0.4413f, -0.3809f, 0.4693f,  0.2088f,  -0.2508f, -0.1526f, -0.4491f, 0.122f,   0.2265f,  0.0822f,
             0.4088f,  0.4284f,  -0.3583f, -0.0533f, 0.1548f,  0.4054f,  -0.0843f, -0.0619f, 0.051f,   -0.2829f,
             0.099f,   -0.2659f, -0.1653f, 0.3272f,  0.368f,   -0.4174f, -0.328f,  0.0493f,  -0.3256f, -0.4546f,
             -0.1041f, 0.3884f,  -0.335f,  0.2695f,  0.2635f,  0.0542f,  -0.0158f, -0.4889f, 0.4766f,  -0.106f,
             0.4401f,  0.323f,   0.329f,   -0.2479f, 0.332f,   -0.097f,  0.1381f,  -0.0665f, 0.1707f,  0.3074f,
             -0.4785f, 0.2036f,  0.4017f,  -0.1248f, -0.4298f, 0.4888f,  -0.1806f, -0.4019f, 0.0134f,  -0.0737f,
             -0.1654f, 0.2147f,  -0.3347f, -0.1695f, -0.4967f, 0.2446f,  -0.4296f, 0.2292f,  -0.197f,  -0.0866f,
             0.0849f,  0.0694f,  -0.484f,  -0.4342f, 0.4118f,  0.3983f,  0.4309f,  0.2994f,  0.0148f,  0.3369f,
             0.1768f,  0.046f,   0.1482f,  0.2806f,  0.0951f,  -0.2587f, 0.0325f,  -0.0945f, -0.0148f, 0.3917f,
             -0.2539f, 0.4108f,  0.2919f,  -0.4975f, 0.3401f,  0.168f,   0.2099f,  -0.378f,  -0.4763f, -0.1342f,
             -0.2624f, 0.4732f,  0.0834f,  -0.2074f, 0.2109f,  -0.1578f, 0.0597f,  0.0971f}),
        f32({3}, {0.7311f, 1.3127f, 0.9173f}),
        f32({24}, {-0.0834f, -0.1534f, 0.0315f, -0.2618f, -0.0833f, -0.2206f, 0.0347f,  -0.049f,
                   -0.1405f, 0.1778f,  0.0998f, -0.0612f, 0.2576f,  -0.2152f, -0.2769f, 0.1096f,
                   -0.231f,  -0.1711f, 0.2598f, 0.1684f,  0.1095f,  -0.0087f, -0.2337f, 0.101f})};
    const auto read_mixed =
        f32({1, 2, 3}, {-0.31022242f, -2.1036621f, 1.9594169f, 0.57480811f, 1.5371233f, -1.3115399f});
    const auto read_post =
        f32({1, 2, 4},
            {1.3498732f, 0.38594754f, 0.14180225f, 0.91470192f, 0.5323236f, 1.4405524f, 1.9371427f, 0.68653454f});
    // READ: comb after 20 Sinkhorn iterations
    params.push_back(GatedResidualManifoldParams{
        manifold_read_config(20),
        read_inputs,
        {read_mixed, read_post, f32({1, 2, 4, 4}, {0.53147801f,  0.10688305f,  0.16051717f, 0.20112077f,  0.10493841f,
                                                   0.76317721f,  0.059235873f, 0.07264749f, 0.26321158f,  0.04126454f,
                                                   0.66580374f,  0.029719156f, 0.100371f,   0.088674202f, 0.11444222f,
                                                   0.69651159f,  0.083335006f, 0.2640487f,  0.44835749f,  0.20425781f,
                                                   0.38886266f,  0.028195393f, 0.40725303f, 0.17568792f,  0.13490173f,
                                                   0.22806507f,  0.054645157f, 0.58238705f, 0.39289961f,  0.47968984f,
                                                   0.089743328f, 0.037666225f})},
        "manifold_read_sinkhorn20"});
    // READ: one Sinkhorn iteration is the softmax and one column normalization
    params.push_back(GatedResidualManifoldParams{
        manifold_read_config(1),
        read_inputs,
        {read_mixed, read_post, f32({1, 2, 4, 4}, {0.60566778f,  0.13623596f,  0.2119889f,   0.2242093f,  0.089415684f,
                                                   0.72734144f,  0.058493345f, 0.060554632f, 0.20285411f, 0.035570468f,
                                                   0.59465835f,  0.022405923f, 0.10206068f,  0.10085124f, 0.13485869f,
                                                   0.69282906f,  0.089671431f, 0.27347414f,  0.47510767f, 0.21508397f,
                                                   0.36711635f,  0.025620716f, 0.37862806f,  0.16231257f, 0.13838186f,
                                                   0.22517804f,  0.055201938f, 0.58462331f,  0.40482954f, 0.47572583f,
                                                   0.091061281f, 0.037979169f})},
        "manifold_read_sinkhorn1"});
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_GatedResidual_With_Hardcoded_Refs,
                         ReferenceGatedResidualManifoldTest,
                         testing::ValuesIn(generate_params()),
                         ReferenceGatedResidualManifoldTest::getTestCaseName);

}  // namespace
