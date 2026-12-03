// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reduce.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <string>

#include "common_test_utils/node_builders/reduce.hpp"
#include "common_test_utils/test_enums.hpp"
#include "gtest/gtest.h"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

std::string ReduceCPULayerTest::getTestCaseName(const testing::TestParamInfo<ReduceLayerCPUTestParamSet>& obj) {
    const auto& [basicParams, cpuParams, fusingParams, additionalConfig] = obj.param;
    const auto& [axes, opType, keepDims, reductionType, netPrecision, inPrc, outPrc, inputShapes] = basicParams;
    std::ostringstream result;
    result << "IS=(";
    for (const auto& shape : inputShapes) {
        result << ov::test::utils::partialShape2str({shape.first}) << "_";
    }
    result << ")_TS=(";
    for (const auto& shape : inputShapes) {
        for (const auto& item : shape.second) {
            result << ov::test::utils::vec2str(item) << "_";
        }
    }
    result << ")_axes=" << ov::test::utils::vec2str(axes) << "_";
    result << "opType=" << opType << "_";
    result << "type=" << reductionType << "_";
    if (keepDims)
        result << "KeepDims=true_";
    else
        result << "KeepDims=false_";
    result << "netPRC=" << netPrecision << "_";
    result << "inPRC=" << inPrc << "_";
    result << "outPRC=" << outPrc << "_";

    if (!additionalConfig.empty()) {
        result << "PluginConf";
        for (auto& item : additionalConfig) {
            result << "_" << item.first << "=" << item.second.get_type_name();
        }
    }

    result << CPUTestsBase::getTestCaseName(cpuParams);
    result << CpuTestWithFusing::getTestCaseName(fusingParams);

    return result.str();
}

#if defined(OV_CPU_WITH_ACL)
bool ReduceCPULayerTest::runsOnF16Executor(std::vector<int> axes, const ov::PartialShape& shape) const {
#    if defined(OPENVINO_ARCH_ARM64)
    const auto rank = static_cast<int>(shape.size());
    for (auto& axis : axes) {
        if (axis < 0) {
            axis += rank;
        }
    }
    // The f16 executor needs the reduced axes adjacent in memory (axes of size 1 take no room).
    const auto adjacentIn = [&](const std::vector<int>& order) {
        bool inRun = false;
        bool afterRun = false;
        for (const int axis : order) {
            if (shape[axis].get_max_length() == 1) {
                continue;
            }
            if (std::find(axes.begin(), axes.end(), axis) != axes.end()) {
                if (afterRun) {
                    return false;
                }
                inRun = true;
            } else if (inRun) {
                afterRun = true;
            }
        }
        return true;
    };
    std::vector<int> planar(rank);
    std::iota(planar.begin(), planar.end(), 0);
    std::vector<int> channelsLast = planar;
    if (rank > 2) {
        std::rotate(channelsLast.begin() + 1, channelsLast.begin() + 2, channelsLast.end());
    }
    // A ReduceL2 the f16 executor takes in both layouts stays whole (isReduceF16SupportedOperation); the others are
    // decomposed (DecomposeReduceL2F16) and the ReduceSum of the squares runs on f32 tensors.
    if (reductionType == utils::ReductionType::L2) {
        return adjacentIn(planar) && adjacentIn(channelsLast);
    }
    // ConvertReduceMultiAxis splits a Sum or a Prod (and the ReduceSum of a decomposed L1) over static axes into
    // single-axis reductions, unless the f16 executor takes it whole.
    const bool split = (reductionType == utils::ReductionType::Sum || reductionType == utils::ReductionType::Prod ||
                        reductionType == utils::ReductionType::L1) &&
                       std::all_of(axes.begin(), axes.end(), [&](int axis) {
                           return shape[axis].is_static();
                       });
    if (axes.size() <= 1 || split) {
        return true;
    }
    // The Reduce reads the planar f32 Parameter, so the planar layout is selected unless the test forces channels-last.
    const bool forcedChannelsLast = !inFmts.empty() && (inFmts[0] == nwc || inFmts[0] == nhwc || inFmts[0] == ndhwc);
    return adjacentIn(forcedChannelsLast ? channelsLast : planar);
#    else
    return false;
#    endif
}
#endif

void ReduceCPULayerTest::SetUp() {
    targetDevice = ov::test::utils::DEVICE_CPU;
    const auto& [basicParams, cpuParams, fusingParams, additionalConfig] = this->GetParam();
    std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
    std::tie(postOpMgrPtr, fusedOps) = fusingParams;
    const auto& [axes, opType, keepDims, _reductionType, _netPrecision, inPrc, outPrc, inputShapes] = basicParams;
    reductionType = _reductionType;
    netPrecision = _netPrecision;
    configuration.insert(additionalConfig.begin(), additionalConfig.end());
    updateSelectedType(getPrimitiveType(), netPrecision == ElementType::boolean ? ElementType::i8 : netPrecision, configuration);
#if defined(OV_CPU_WITH_ACL)
    // Under f16, the accumulating reductions (and the ReduceSum of the decomposed L1/L2) do not run on the ACL f16
    // kernels, which accumulate in f16 (see Reduce::initSupportedPrimitiveDescriptors).
    const auto& accumulating_types = Reduce::reductionTypesArithmetic();
    const bool accumulating =
        std::find(accumulating_types.begin(), accumulating_types.end(), reductionType) != accumulating_types.end();
    if (accumulating && selectedType == makeSelectedTypeStr(getPrimitiveType(), ElementType::f16)) {
        // a static input is given by its target shape only
        const auto& [dynamicShape, targetShapes] = inputShapes.front();
        const auto shape = dynamicShape.rank().is_static() && dynamicShape.size() != 0
                               ? dynamicShape
                               : ov::PartialShape(targetShapes.front());
        selectedType = runsOnF16Executor(axes, shape) ? makeSelectedTypeStr("asimd", ElementType::f16)
                                                      : makeSelectedTypeStr(getPrimitiveType(), ElementType::f32);
    }
#endif

    init_input_shapes(inputShapes);

    ov::ParameterVector params;
    for (auto&& shape : inputDynamicShapes)
        params.push_back(std::make_shared<ov::op::v0::Parameter>(netPrecision, shape));

    std::vector<size_t> shapeAxes;
    switch (opType) {
    case ov::test::utils::OpType::SCALAR:
        if (axes.size() > 1)
            FAIL() << "In reduce op if op type is scalar, 'axis' input's must contain 1 element";
        break;
    case ov::test::utils::OpType::VECTOR:
        shapeAxes.push_back(axes.size());
        break;
    default:
        FAIL() << "Reduce op doesn't support operation type: " << opType;
    }
    auto reductionAxesNode = std::dynamic_pointer_cast<ov::Node>(
        std::make_shared<ov::op::v0::Constant>(ov::element::Type_t::i64, ov::Shape(shapeAxes), axes));

    const auto reduce = utils::make_reduce(params[0], reductionAxesNode, keepDims, reductionType);

    // hybrid layouts
    if (inFmts.size() != 0 && outFmts.size() == 0) {
        size_t outShapeSize = inputDynamicShapes[0].size() - axes.size();
        switch (outShapeSize) {
        case 0:
        case 1:
            outFmts.push_back(x);
            break;
        case 2:
            outFmts.push_back(nc);
            break;
        case 3:
            outFmts.push_back(tnc);
            break;
        case 4:
            outFmts.push_back(nchw);
            break;
        default:
            FAIL() << "Invaid outShapeSize: " << outShapeSize;
        }
    }

    function = create_ov_model(netPrecision, params, reduce, "Reduce");

    if (netPrecision == ov::element::f32 && configuration.count(ov::hint::inference_precision.name()) &&
        configuration.at(ov::hint::inference_precision.name()) == ov::element::f16) {
        abs_threshold = 5e-3;
    }
}

void ReduceCPULayerTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto& funcInputs = function->inputs();
    for (size_t i = 0; i < funcInputs.size(); ++i) {
        const auto& funcInput = funcInputs[i];
        ov::Tensor tensor;
        if (reductionType == ov::test::utils::ReductionType::Prod) {
            ov::test::utils::InputGenerateData in_data;
            in_data.start_from = 5;
            in_data.range = 10;
            tensor = ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[i], in_data);
            if (netPrecision == ElementType::f32) {
                auto* rawBlobDataPtr = static_cast<float*>(tensor.data());
                for (size_t i = 0; i < tensor.get_size(); ++i) {
                    rawBlobDataPtr[i] /= 10.f;
                }
            } else if (netPrecision == ElementType::f16) {
                auto *rawBlobDataPtr = static_cast<ov::float16 *>(tensor.data());
                for (size_t i = 0; i < tensor.get_size(); ++i) {
                    rawBlobDataPtr[i] /= 10.f;
                }
            } else if (netPrecision == ElementType::bf16) {
                auto* rawBlobDataPtr = static_cast<ov::bfloat16*>(tensor.data());
                for (size_t i = 0; i < tensor.get_size(); ++i) {
                    rawBlobDataPtr[i] /= 10.f;
                }
            }
        } else {
            tensor = ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[i]);
        }

        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }
}

TEST_P(ReduceCPULayerTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Reduce");
}

namespace Reduce {

void ReduceNaNLayerTest::runAndCheck() {
    ASSERT_NO_FATAL_FAILURE(run());
    const auto nodes = compiledModel.get_runtime_model()->get_ops();
    ASSERT_TRUE(std::any_of(nodes.begin(), nodes.end(), [](const auto& node) {
        const auto& info = node->get_rt_info();
        const auto layerType = info.find(ov::exec_model_info::LAYER_TYPE);
        return layerType != info.end() && layerType->second.template as<std::string>() == "Reduce";
    })) << "Reduce node is missing from the runtime model";
    CheckPluginRelatedResults(compiledModel, "Reduce");
}

void ReduceNaNLayerTest::generate_inputs(const std::vector<ov::Shape>& shapes) {
    auto input = ov::Tensor(ov::element::f32, shapes.at(0));
    auto* data = input.data<float>();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    if (shapes[0].size() == 6) {
        // Along axes {0, 2}, the first group is {8, NaN, NaN, 5} and the second is all NaN.
        const float values[] = {8.0F, nan, nan, nan, nan, 5.0F, nan, nan};
        ASSERT_EQ(input.get_size(), 8U);
        std::copy_n(values, input.get_size(), data);
    } else {
        const float values[] = {2.0F, 8.0F, nan, 5.0F, 6.0F};
        for (size_t i = 0; i < input.get_size(); ++i) {
            data[i] = values[i % 5];
        }
    }
    inputs = {{function->get_parameters().front(), input}};
}

void ReduceNaNLayerTest::compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) {
    ASSERT_EQ(expected.size(), 1U);
    ASSERT_EQ(actual.size(), 1U);
    ASSERT_EQ(actual[0].get_shape(), expected[0].get_shape());
    for (size_t i = 0; i < actual[0].get_size(); ++i) {
        EXPECT_EQ(actual[0].data<const float>()[i], expected[0].data<const float>()[i]) << "Output index: " << i;
    }
}

void ReduceNonFiniteLayerTest::generate_inputs(const std::vector<ov::Shape>& shapes) {
    auto input = ov::Tensor(ov::element::f32, shapes.at(0));
    auto* data = input.data<float>();
    std::fill_n(data, input.get_size(), std::numeric_limits<float>::quiet_NaN());
    // Only the second reduction group contains an infinity.
    constexpr float inf = std::numeric_limits<float>::infinity();
    data[input.get_size() - 1] = reductionType == utils::ReductionType::Min ? inf : -inf;
    inputs = {{function->get_parameters().front(), input}};
}

const std::vector<bool>& keepDims() {
    static const std::vector<bool> keepDims = {
            true,
            false,
    };
    return keepDims;
}

const std::vector<std::vector<int>>& axes() {
    static const std::vector<std::vector<int>> axes = {
            {0},
            {1},
            {2},
            {3}
    };
    return axes;
}

const std::vector<std::vector<int>>& axesND() {
    static const std::vector<std::vector<int>> axesND = {
            {0, 1},
            {0, 2},
            {0, 3},
            {1, 2},
            {1, 3},
            {2, 3},
            {0, 1, 2},
            {0, 1, 3},
            {0, 2, 3},
            {1, 2, 3},
            {0, 1, 2, 3}
    };
    return axesND;
}

const std::vector<ov::test::utils::OpType>& opTypes() {
    static const std::vector<ov::test::utils::OpType> opTypes = {
            ov::test::utils::OpType::SCALAR,
            ov::test::utils::OpType::VECTOR,
    };
    return opTypes;
}

const std::vector<ov::test::utils::ReductionType>& reductionTypes() {
    static const std::vector<ov::test::utils::ReductionType> reductionTypes = {
            ov::test::utils::ReductionType::Mean,
            ov::test::utils::ReductionType::Max,
            ov::test::utils::ReductionType::Sum,
            ov::test::utils::ReductionType::Min,
            ov::test::utils::ReductionType::Prod,
            ov::test::utils::ReductionType::L1,
            ov::test::utils::ReductionType::L2,
    };
    return reductionTypes;
}

const std::vector<ov::test::utils::ReductionType>& reductionTypesArithmetic() {
    static const std::vector<ov::test::utils::ReductionType> reductionTypesArithmetic = {
            ov::test::utils::ReductionType::Mean,
            ov::test::utils::ReductionType::Sum,
            ov::test::utils::ReductionType::Prod,
            ov::test::utils::ReductionType::L1,
            ov::test::utils::ReductionType::L2,
    };
    return reductionTypesArithmetic;
}

const std::vector<ov::test::utils::ReductionType>& reductionTypesCompare() {
    static const std::vector<ov::test::utils::ReductionType> reductionTypesCompare = {
            ov::test::utils::ReductionType::Max,
            ov::test::utils::ReductionType::Min,
    };
    return reductionTypesCompare;
}

const std::vector<ElementType>& inpOutPrc() {
    static const std::vector<ElementType> inpOutPrc = {ElementType::f32};
    return inpOutPrc;
}

const std::vector<std::map<std::string, ov::element::Type>> additionalConfig() {
    static const std::vector<std::map<std::string, ov::element::Type>> additionalConfig = {
        {{ov::hint::inference_precision.name(), ov::element::f32}},
        {{ov::hint::inference_precision.name(), ov::element::bf16}},
        {{ov::hint::inference_precision.name(), ov::element::f16}},
    };
    return additionalConfig;
}

const std::vector<std::map<std::string, ov::element::Type>> additionalConfigFP32() {
    static const std::vector<std::map<std::string, ov::element::Type>> additionalConfig = {
        {{ov::hint::inference_precision.name(), ov::element::f32}}
    };
    return additionalConfig;
}

const std::vector<ov::test::utils::ReductionType>& reductionTypesInt32() {
    static const std::vector<ov::test::utils::ReductionType> reductionTypesInt32 = {
            ov::test::utils::ReductionType::Sum,
            ov::test::utils::ReductionType::Min,
            ov::test::utils::ReductionType::Max,
            ov::test::utils::ReductionType::L1,
    };
    return reductionTypesInt32;
}

const std::vector<ov::test::utils::ReductionType>& reductionTypesNativeInt32() {
    static const std::vector<ov::test::utils::ReductionType> reductionTypesNativeInt32 = {
            ov::test::utils::ReductionType::Prod,
    };
    return reductionTypesNativeInt32;
}

}  // namespace Reduce
}  // namespace test
}  // namespace ov
