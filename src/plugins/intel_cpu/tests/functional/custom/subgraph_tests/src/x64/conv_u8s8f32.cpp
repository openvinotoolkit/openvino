// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

/* Verify simple quantized convolution subgraph.
   No reference implementations are expected to be used.

       Param1
         |
       FQ_U8
         |
       Conv1
         |
       PreLU
         |
      Result

*/

typedef std::tuple<CPUSpecificParams, fusingSpecificParams> ConvU8I8FP32Params;

class ConvU8I8FP32 : public testing::WithParamInterface<ConvU8I8FP32Params>,
                     virtual public SubgraphBaseStaticTest,
                     public CpuTestWithFusing {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvU8I8FP32Params>& obj) {
        const auto& [cpuParams, fusingParams] = obj.param;
        std::ostringstream result;
        result << "CPU_";
        result << CPUTestsBase::getTestCaseName(cpuParams);
        result << CpuTestWithFusing::getTestCaseName(fusingParams);
        return result.str();
    }

    void SetUp() override {
        const auto& [cpuParams, fusingParams] = this->GetParam();

        std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
        std::tie(postOpMgrPtr, fusedOps) = fusingParams;

        ov::element::Type netPrecision = ov::element::f32;

        targetDevice = ov::test::utils::DEVICE_CPU;

        auto make_i8_fake_quantize = [&](std::shared_ptr<ov::Node> input, ov::element::Type dataType) {
            return ov::test::utils::make_fake_quantize(input, dataType, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
        };

        auto make_u8_fake_quantize = [&](std::shared_ptr<ov::Node> input, ov::element::Type dataType) {
            return ov::test::utils::make_fake_quantize(input, dataType, 256, {}, {0.0f}, {2.55f}, {0.0f}, {2.55f});
        };

        auto make_quantized_weights = [&make_i8_fake_quantize](const Shape& shape, ov::element::Type dataType) {
            auto weights = ov::op::v0::Constant::create(dataType, shape, std::vector<float>{-0.0512377955019474});
            return make_i8_fake_quantize(weights, dataType);
        };

        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(netPrecision, ov::Shape{1, 3, 8, 8})};

        auto fq_input = make_u8_fake_quantize(params[0], netPrecision);
        auto fq_weights = make_quantized_weights({3, 3, 4, 4}, netPrecision);

        auto conv = std::make_shared<ov::op::v1::Convolution>(fq_input,
                                                              fq_weights,
                                                              Strides{1, 1},
                                                              CoordinateDiff{0, 0},
                                                              CoordinateDiff{0, 0},
                                                              Strides{1, 1},
                                                              ov::op::PadType::SAME_UPPER);

        auto result = std::make_shared<ov::op::v0::Result>(conv);

        function = create_ov_model(netPrecision, params, conv, "Convolution");
    }
};

TEST_P(ConvU8I8FP32, smoke_CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
}

INSTANTIATE_TEST_SUITE_P(
    smoke_Conv,
    ConvU8I8FP32,
    ::testing::Combine(
        ::testing::ValuesIn(filterCPUInfo({CPUSpecificParams{{}, {}, {"jit_avx2"}, {"jit_avx2_I8"}},
                                           CPUSpecificParams{{}, {}, {"brgconv_avx512"}, {"brgconv_avx512_I8"}}})),
        ::testing::Values(fusingPReluPerTensor)),
    ConvU8I8FP32::getTestCaseName);

/* Verify AVX2 INT8 saturation protection (issue #38972).
   When full 8-bit weights outside [-64, 63] are executed on pure AVX2 (non-VNNI),
   vpmaddubsw intermediate sums can saturate to 32767 (positive) or -32768 (negative).
   LPT callback must ensure accurate execution (falling back to FP32 on pre-VNNI AVX2).
   Safe weights within [-64, 63] must continue using optimized INT8 execution. */
class ConvU8I8AVX2Base : public testing::WithParamInterface<CPUSpecificParams>,
                         virtual public SubgraphBaseStaticTest,
                         public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CPUSpecificParams>& obj) {
        std::ostringstream result;
        result << "CPU_" << CPUTestsBase::getTestCaseName(obj.param);
        return result.str();
    }

    void buildGraph(const std::vector<float>& weightValues, const std::string& modelName) {
        targetDevice = ov::test::utils::DEVICE_CPU;
        std::tie(inFmts, outFmts, priority, selectedType) = this->GetParam();

        ov::element::Type netPrecision = ov::element::f32;

        auto make_i8_fake_quantize = [&](std::shared_ptr<ov::Node> input, ov::element::Type dataType) {
            return ov::test::utils::make_fake_quantize(input, dataType, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
        };

        auto make_u8_fake_quantize = [&](std::shared_ptr<ov::Node> input, ov::element::Type dataType) {
            return ov::test::utils::make_fake_quantize(input, dataType, 256, {}, {0.0f}, {2.55f}, {0.0f}, {2.55f});
        };

        // 2 input channels, 1 output channel, 1x1 kernel
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(netPrecision, ov::Shape{1, 2, 4, 4})};
        auto fq_input = make_u8_fake_quantize(params[0], netPrecision);

        auto weights = ov::op::v0::Constant::create(netPrecision, ov::Shape{1, 2, 1, 1}, weightValues);
        auto fq_weights = make_i8_fake_quantize(weights, netPrecision);

        auto conv = std::make_shared<ov::op::v1::Convolution>(fq_input,
                                                              fq_weights,
                                                              Strides{1, 1},
                                                              CoordinateDiff{0, 0},
                                                              CoordinateDiff{0, 0},
                                                              Strides{1, 1},
                                                              ov::op::PadType::SAME_UPPER);

        function = create_ov_model(netPrecision, params, conv, modelName);
    }
};

class ConvU8I8AVX2PositiveSaturation : public ConvU8I8AVX2Base {
public:
    void SetUp() override {
        buildGraph({1.27f, 1.27f}, "ConvolutionAVX2PositiveSaturation");
    }
};

TEST_P(ConvU8I8AVX2PositiveSaturation, smoke_CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
}

class ConvU8I8AVX2NegativeSaturation : public ConvU8I8AVX2Base {
public:
    void SetUp() override {
        buildGraph({-1.28f, -1.28f}, "ConvolutionAVX2NegativeSaturation");
    }
};

TEST_P(ConvU8I8AVX2NegativeSaturation, smoke_CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
}

class ConvU8I8AVX2SafeWeights : public ConvU8I8AVX2Base {
public:
    void SetUp() override {
        buildGraph({0.63f, -0.64f}, "ConvolutionAVX2SafeWeights");
    }
};

TEST_P(ConvU8I8AVX2SafeWeights, smoke_CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
}

namespace {
bool is_avx2_vnni_supported() {
    auto is_isa_capped_without_vnni = [](const char* env_var_name) {
        const char* val = std::getenv(env_var_name);
        if (!val)
            return false;
        std::string s(val);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return s == "avx2" || s == "avx" || s == "sse41" || s == "sse42" || s == "avx512_core";
    };
    if (is_isa_capped_without_vnni("ONEDNN_MAX_CPU_ISA") || is_isa_capped_without_vnni("DNNL_MAX_CPU_ISA")) {
        return false;
    }
    return ov::with_cpu_x86_avx2_vnni();
}

const auto unsafeParams = []() {
    const bool has_avx2_vnni = is_avx2_vnni_supported();
    return filterCPUInfo(
        {CPUSpecificParams{{}, {}, {"jit_avx2"}, has_avx2_vnni ? "jit_avx2.*_I8" : "jit_avx2.*_FP32"}});
}();

const auto safeParams = []() {
    return filterCPUInfo({CPUSpecificParams{{}, {}, {"jit_avx2"}, "jit_avx2.*_I8"}});
}();

const auto fp32Params = []() {
    return filterCPUInfo({CPUSpecificParams{{}, {}, {"jit_avx2"}, "jit_avx2.*_FP32"}});
}();

const auto groupedUnsafeParams = []() {
    const bool has_avx2_vnni = is_avx2_vnni_supported();
    // Planar FP32 GroupConvolution may dispatch jit_gemm_f32 (see smoke_GroupConv_2D_Gemm_FP32).
    const char* expectedType = has_avx2_vnni ? "jit_avx2.*_I8" : "(jit_avx2.*_FP32|jit_gemm_f32)";
    return filterCPUInfo({CPUSpecificParams{{}, {}, {"jit_avx2"}, expectedType}});
}();
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_ConvAVX2PositiveSaturation,
                         ConvU8I8AVX2PositiveSaturation,
                         ::testing::ValuesIn(unsafeParams),
                         ConvU8I8AVX2PositiveSaturation::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAVX2NegativeSaturation,
                         ConvU8I8AVX2NegativeSaturation,
                         ::testing::ValuesIn(unsafeParams),
                         ConvU8I8AVX2NegativeSaturation::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAVX2SafeWeights,
                         ConvU8I8AVX2SafeWeights,
                         ::testing::ValuesIn(safeParams),
                         ConvU8I8AVX2SafeWeights::getTestCaseName);

class ConvU8I8AVX2DepthwiseFullRange : public testing::WithParamInterface<CPUSpecificParams>,
                                       virtual public SubgraphBaseStaticTest,
                                       public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CPUSpecificParams>& obj) {
        return "CPU_" + CPUTestsBase::getTestCaseName(obj.param);
    }
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        std::tie(inFmts, outFmts, priority, selectedType) = this->GetParam();
        const ov::element::Type netPrecision = ov::element::f32;
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(netPrecision, ov::Shape{1, 4, 4, 4})};
        auto fq_input =
            ov::test::utils::make_fake_quantize(params[0], netPrecision, 256, {}, {0.0f}, {2.55f}, {0.0f}, {2.55f});
        // Depthwise: [groups=4, c_out=1, c_in=1, kh=3, kw=3]
        auto weights =
            ov::op::v0::Constant::create(netPrecision, ov::Shape{4, 1, 1, 3, 3}, std::vector<float>(36, 1.27f));
        auto fq_weights =
            ov::test::utils::make_fake_quantize(weights, netPrecision, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
        auto gconv = std::make_shared<ov::op::v1::GroupConvolution>(fq_input,
                                                                    fq_weights,
                                                                    Strides{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    Strides{1, 1});
        function = create_ov_model(netPrecision, params, gconv, "GroupConvAVX2DepthwiseFullRange");
    }
};

TEST_P(ConvU8I8AVX2DepthwiseFullRange, smoke_CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
}

class ConvU8I8AVX2GroupedNonDepthwise : public testing::WithParamInterface<CPUSpecificParams>,
                                        virtual public SubgraphBaseStaticTest,
                                        public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CPUSpecificParams>& obj) {
        return "CPU_" + CPUTestsBase::getTestCaseName(obj.param);
    }
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        std::tie(inFmts, outFmts, priority, selectedType) = this->GetParam();
        const ov::element::Type netPrecision = ov::element::f32;
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(netPrecision, ov::Shape{1, 16, 4, 4})};
        auto fq_input =
            ov::test::utils::make_fake_quantize(params[0], netPrecision, 256, {}, {0.0f}, {2.55f}, {0.0f}, {2.55f});
        // Non-depthwise grouped: [groups=2, c_out=8, c_in=8, kh=3, kw=3]
        auto weights =
            ov::op::v0::Constant::create(netPrecision, ov::Shape{2, 8, 8, 3, 3}, std::vector<float>(1152, 1.27f));
        auto fq_weights =
            ov::test::utils::make_fake_quantize(weights, netPrecision, 256, {}, {-1.28f}, {1.27f}, {-1.28f}, {1.27f});
        auto gconv = std::make_shared<ov::op::v1::GroupConvolution>(fq_input,
                                                                    fq_weights,
                                                                    Strides{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    CoordinateDiff{1, 1},
                                                                    Strides{1, 1});
        function = create_ov_model(netPrecision, params, gconv, "GroupConvAVX2NonDepthwise");
    }
};

TEST_P(ConvU8I8AVX2GroupedNonDepthwise, smoke_CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
}

class ConvU8I8AVX2MismatchedFQOutputRanges : public testing::WithParamInterface<std::tuple<CPUSpecificParams, bool>>,
                                             virtual public SubgraphBaseStaticTest,
                                             public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::tuple<CPUSpecificParams, bool>>& obj) {
        const auto& [cpuParams, scalarLow] = obj.param;
        return "CPU_" + CPUTestsBase::getTestCaseName(cpuParams) +
               (scalarLow ? "_ScalarOL_PerChOH" : "_PerChOL_ScalarOH");
    }
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        bool scalarLow = false;
        CPUSpecificParams cpuParams;
        std::tie(cpuParams, scalarLow) = this->GetParam();
        std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;

        const ov::element::Type netPrecision = ov::element::f32;
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(netPrecision, ov::Shape{1, 2, 4, 4})};
        auto fq_input =
            ov::test::utils::make_fake_quantize(params[0], netPrecision, 256, {}, {0.0f}, {2.55f}, {0.0f}, {2.55f});

        auto weights = ov::op::v0::Constant::create(netPrecision, ov::Shape{2, 2, 1, 1}, {0.5f, -0.5f, 1.0f, -1.0f});
        auto in_low = ov::op::v0::Constant::create(netPrecision, ov::Shape{}, {-1.28f});
        auto in_high = ov::op::v0::Constant::create(netPrecision, ov::Shape{}, {1.27f});
        auto out_low = scalarLow ? ov::op::v0::Constant::create(netPrecision, ov::Shape{}, {-1.28f})
                                 : ov::op::v0::Constant::create(netPrecision, ov::Shape{2, 1, 1, 1}, {-1.28f, -1.28f});
        auto out_high = scalarLow ? ov::op::v0::Constant::create(netPrecision, ov::Shape{2, 1, 1, 1}, {1.27f, 1.27f})
                                  : ov::op::v0::Constant::create(netPrecision, ov::Shape{}, {1.27f});
        auto fq_weights = std::make_shared<ov::op::v0::FakeQuantize>(weights, in_low, in_high, out_low, out_high, 256);

        auto conv = std::make_shared<ov::op::v1::Convolution>(fq_input,
                                                              fq_weights,
                                                              Strides{1, 1},
                                                              CoordinateDiff{0, 0},
                                                              CoordinateDiff{0, 0},
                                                              Strides{1, 1},
                                                              ov::op::PadType::SAME_UPPER);
        function = create_ov_model(netPrecision, params, conv, "ConvAVX2MismatchedFQOutputRanges");
    }
};

TEST_P(ConvU8I8AVX2MismatchedFQOutputRanges, smoke_CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Convolution");
}

INSTANTIATE_TEST_SUITE_P(smoke_ConvAVX2DepthwiseFullRange,
                         ConvU8I8AVX2DepthwiseFullRange,
                         ::testing::ValuesIn(safeParams),
                         ConvU8I8AVX2DepthwiseFullRange::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAVX2GroupedNonDepthwise,
                         ConvU8I8AVX2GroupedNonDepthwise,
                         ::testing::ValuesIn(groupedUnsafeParams),
                         ConvU8I8AVX2GroupedNonDepthwise::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ConvAVX2MismatchedFQOutputRanges,
                         ConvU8I8AVX2MismatchedFQOutputRanges,
                         ::testing::Combine(::testing::ValuesIn(fp32Params), ::testing::Bool()),
                         ConvU8I8AVX2MismatchedFQOutputRanges::getTestCaseName);

}  // namespace test
}  // namespace ov
