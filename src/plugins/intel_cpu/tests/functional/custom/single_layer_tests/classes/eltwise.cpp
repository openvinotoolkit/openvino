// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "eltwise.hpp"

#include "common_test_utils/node_builders/eltwise.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "gtest/gtest.h"
#include "internal_properties.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_RISCV64)
#   include "nodes/kernels/riscv64/cpu_isa_traits.hpp"
#endif

using namespace CPUTestUtils;

namespace ov {
namespace test {

std::string EltwiseLayerCPUTest::getTestCaseName(const testing::TestParamInfo<EltwiseLayerCPUTestParamsSet>& obj) {
    const auto& [basicParamsSet, cpuParams, fusingParams, enforceSnippets] = obj.param;
    std::ostringstream result;
    result << EltwiseLayerTest::getTestCaseName(testing::TestParamInfo<EltwiseTestParams>(
                                                              basicParamsSet, 0));
    result << CPUTestsBase::getTestCaseName(cpuParams);
    result << CpuTestWithFusing::getTestCaseName(fusingParams);
    result << "_enforceSnippets=" << enforceSnippets;

    return result.str();
}

// If adopt_intervals is true then:
// 1) the generated tensor value range is limited by operation result value (especially for multiply)
// which has to be in signed/unsigned int8 type range,
// 2) start value is defined by type sign: for signed int8 it's zero to have symmetric interval.
ov::Tensor EltwiseLayerCPUTest::generate_eltwise_input(const ov::element::Type& type, const ov::Shape& shape, const bool adopt_intervals) {
    struct gen_params {
        uint32_t range;
        int32_t start_from;
        int32_t resolution;

        gen_params(uint32_t range = 10, int32_t start_from = 0, int32_t resolution = 1)
            : range(range), start_from(start_from), resolution(resolution) {}
    };

    gen_params params = gen_params();
    if (type.is_real()) {
        switch (eltwiseType) {
        case utils::EltwiseTypes::POWER:
            params = gen_params(6, -3);
            break;
        case utils::EltwiseTypes::MOD:
        case utils::EltwiseTypes::FLOOR_MOD:
            params = gen_params(2, 2, 8);
            break;
        case utils::EltwiseTypes::DIVIDE:
            params = gen_params(2, 2, 8);
            break;
        case utils::EltwiseTypes::ERF:
            params = gen_params(6, -3);
            break;
        default:
            params = gen_params(80, 0, 8);
            break;
        }
    } else {
        switch (type) {
            case ov::element::i8:
                if (adopt_intervals) {
                    params = gen_params(11 * 2, -11);
                } else {
                    params = gen_params(INT8_MAX, INT8_MIN);
                }
                break;
            case ov::element::u8:
                if (adopt_intervals) {
                    params = gen_params(15, 0);
                } else {
                    params = gen_params(UINT8_MAX, 0);
                }
                break;
            case ov::element::i16:
                params = gen_params(INT16_MAX, INT16_MIN);
                break;
            case ov::element::u16:
                params = gen_params(UINT16_MAX, 0);
                break;
            case ov::element::u32:
                if (adopt_intervals) {
                    params = gen_params(INT8_MAX, 0);
                } else {
                    // testing::internal::Random::random limitation
                    params = gen_params(INT32_MAX, 0);
                }
                break;
            default:
                if (adopt_intervals) {
                    params = gen_params(INT8_MAX, INT8_MIN);
                } else {
                    params = gen_params(INT32_MAX, INT32_MIN);
                }
                break;
        }
    }

    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = params.start_from;
    in_data.range = params.range;
    in_data.resolution = params.resolution;
    return ov::test::utils::create_and_fill_tensor(type, shape, in_data);
}

void EltwiseLayerCPUTest::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto& funcInputs = function->inputs();
    for (size_t i = 0; i < funcInputs.size(); ++i) {
        const auto& funcInput = funcInputs[i];
        inputs.insert({funcInput.get_node_shared_ptr(), generate_eltwise_input(
            funcInput.get_element_type(),
            targetInputStaticShapes[i],
            (funcInput.get_element_type() == element::i32) || (funcInput.get_element_type() == element::u32) ||
            (funcInput.get_element_type() == element::i8) || (funcInput.get_element_type() == element::u8))});
    }
}

void EltwiseLayerCPUTest::validate() {
    SubgraphBaseTest::validate();
#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::with_cpu_x86_avx2()) {
        auto runtimeModel = compiledModel.get_runtime_model()->clone();
        std::shared_ptr<ov::Node> originalNode;
        for (const auto& node : function->get_ops()) {
            if (node->get_friendly_name() == eltwiseNodeName) {
                originalNode = node;
                break;
            }
        }
        ASSERT_NE(originalNode, nullptr);
        auto expectedInputFormats = inFmts;
        bool originalNodeFound = false;
        for (const auto& node : runtimeModel->get_ops()) {
            auto& info = node->get_rt_info();
            auto& layerType = info.at(ov::exec_model_info::LAYER_TYPE);
            if (layerType.as<std::string>() != "Eltwise") {
                continue;
            }
            const auto names = info.at(ov::exec_model_info::ORIGINAL_NAMES).as<std::string>();
            if (names.find(eltwiseNodeName) != std::string::npos) {
                ASSERT_FALSE(originalNodeFound);
                originalNodeFound = true;
                if (originalNode->get_input_size() == 2 && node->get_input_size() == 1) {
                    ASSERT_TRUE(ov::intel_cpu::any_of(eltwiseType,
                                                     utils::EltwiseTypes::ADD,
                                                     utils::EltwiseTypes::SUBTRACT,
                                                     utils::EltwiseTypes::MULTIPLY,
                                                     utils::EltwiseTypes::POWER));
                    const auto firstConst = ov::as_type_ptr<ov::op::v0::Constant>(originalNode->get_input_node_shared_ptr(0));
                    const auto secondConst = ov::as_type_ptr<ov::op::v0::Constant>(originalNode->get_input_node_shared_ptr(1));
                    ASSERT_NE(static_cast<bool>(firstConst), static_cast<bool>(secondConst));
                    const auto constant = firstConst ? firstConst : secondConst;
                    ASSERT_EQ(ov::shape_size(constant->get_shape()), 1);
                    ASSERT_FALSE(eltwiseType == utils::EltwiseTypes::POWER && firstConst);
                    const size_t dataPort = firstConst ? 1 : 0;
                    inFmts.clear();
                    if (dataPort < expectedInputFormats.size()) {
                        inFmts.push_back(expectedInputFormats[dataPort]);
                    }
                } else {
                    ASSERT_EQ(originalNode->get_input_size(), node->get_input_size());
                }
            } else {
                // Change only the validation clone, never the compiled runtime graph.
                layerType = std::string("EltwisePostOp");
            }
        }
        ASSERT_TRUE(originalNodeFound) << "Original Eltwise operation was not found: " << eltwiseNodeName;
        CheckPluginRelatedResultsImpl(runtimeModel, {"Eltwise"});
        inFmts = std::move(expectedInputFormats);
        return;
    }
#endif
    CheckPluginRelatedResults(compiledModel, std::set<std::string>{"Eltwise", "Subgraph"});
}

void EltwiseLayerCPUTest::SetUp() {
    const auto& [basicParamsSet, cpuParams, fusingParams, enforceSnippets] = this->GetParam();
    const auto& [_shapes, _eltwiseType, secondaryInputType, opType, _netType, _inType, _outType, _targetDevice,
                 additionalConfig] = basicParamsSet;
    auto shapes = _shapes;
    eltwiseType = _eltwiseType;
    inType = _inType;
    outType = _outType;
    targetDevice = _targetDevice;
    auto netType = _netType;
    // we have to change model precision as well, otherwise inference precision won't affect single-node graph
    // due to enforce inference precision optimization for the eltwise as first node of the model
    if (ov::element::Type(netType).is_real() && additionalConfig.count(ov::hint::inference_precision.name())) {
        netType = additionalConfig.at(ov::hint::inference_precision.name()).as<ov::element::Type>();
    }

    if (ElementType::bf16 == netType) {
        rel_threshold = 2e-2f;
    } else if (ElementType::i32 == netType) {
        abs_threshold = 0;
    }

    std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;
    std::tie(postOpMgrPtr, fusedOps) = fusingParams;
#if defined(OPENVINO_ARCH_X86_64)
    expectPostOpsToBeFused = ov::with_cpu_x86_avx2();
#endif

    // issue 163147
    if (ElementType::f16 == netType && enforceSnippets) {
        auto fusedOpsNames = postOpMgrPtr ? postOpMgrPtr->getFusedOpsNames() : "";
        if (fusedOpsNames.find("PerChannel") != std::string::npos) {
            rel_threshold = 0.01f;
            abs_threshold = 0.0078125f;
        }
    }

    if (postOpMgrPtr &&
        (postOpMgrPtr->getFusedOpsNames().find("SoftSign") != std::string::npos ||
         postOpMgrPtr->getFusedOpsNames().find("FloorMod") != std::string::npos)) {
        rel_threshold = 0.05f;
    }

#if defined(OPENVINO_ARCH_ARM)
    // ARM32-only: Sub/Div may be decomposed or routed to different implementations
    // causing variability (binary->unary or ACL/ref). Keep tests stable but localized here.
    if (ov::intel_cpu::any_of(eltwiseType, utils::EltwiseTypes::SUBTRACT, utils::EltwiseTypes::DIVIDE)) {
        // If format expectations specify two inputs, but transforms reduce arity, limit to single input.
        if (inFmts.size() > 1) {
            inFmts.resize(1);
        }
        // Do not enforce specific primType (ACL vs REF) for Sub/Div on ARM32.
        selectedType = CPUTestsBase::any_type;
    }
#endif

    shapes.resize(2);
    switch (opType) {
    case ov::test::utils::OpType::SCALAR: {
        std::vector<ov::Shape> identityShapes(shapes[0].second.size(), {1});
        shapes[1] = {{}, identityShapes};
        break;
    }
    case ov::test::utils::OpType::VECTOR:
        if (shapes[1].second.empty()) {
            shapes[1] = shapes[0];
        }
        break;
    default:
        FAIL() << "Unsupported Secondary operation type";
    }

    init_input_shapes(shapes);
    configuration.insert(additionalConfig.begin(), additionalConfig.end());
    updateSelectedType(
        getPrimitiveType(netType, shapes),
        netType,
        configuration);
    // selectedType = makeSelectedTypeStr(getPrimitiveType(), netType);
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    if (eltwiseType == utils::POWER) {
        selectedType = std::regex_replace(selectedType, std::regex("acl"), "ref");
    }
#endif

    if (enforceSnippets) {
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK));
    } else {
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
    }
    ov::ParameterVector parameters{std::make_shared<ov::op::v0::Parameter>(netType, inputDynamicShapes.front())};
    std::shared_ptr<ov::Node> secondaryInput;
    if (eltwiseType != utils::EltwiseTypes::BITWISE_NOT) {
        switch (secondaryInputType) {
            case utils::InputLayerType::PARAMETER: {
                auto param = std::make_shared<ov::op::v0::Parameter>(netType, inputDynamicShapes.back());
                secondaryInput = param;
                parameters.push_back(param);
                break;
            }
            case utils::InputLayerType::CONSTANT: {
                auto pShape = inputDynamicShapes.back();
                ov::Shape shape;
                if (pShape.is_static()) {
                    shape = pShape.get_shape();
                } else {
                    ASSERT_TRUE(pShape.rank().is_static());
                    shape = std::vector<size_t>(pShape.rank().get_length(), 1);
                    for (size_t i = 0; i < pShape.size(); ++i) {
                        if (pShape[i].is_static()) {
                            shape[i] = pShape[i].get_length();
                        }
                    }
                }

                auto data_tensor = generate_eltwise_input(
                    netType,
                    shape,
                    (netType == element::i32) || (netType == element::u32) ||
                    (netType == element::i8) || (netType == element::u8));
                secondaryInput = std::make_shared<ov::op::v0::Constant>(data_tensor);
                break;
            }
            default: {
                FAIL() << "Unsupported InputLayerType";
            }
        }
    }
    auto eltwise = utils::make_eltwise(parameters[0], secondaryInput, eltwiseType);
#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::with_cpu_x86_avx2()) {
        eltwise->set_friendly_name("original_eltwise");
    }
#endif
    eltwiseNodeName = eltwise->get_friendly_name();
    function = create_ov_model(netType, parameters, eltwise, "Eltwise");
#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::with_cpu_x86_avx2()) {
        function->add_results({std::make_shared<ov::op::v0::Result>(eltwise)});
    }
#endif
}

std::string EltwiseLayerCPUTest::getPrimitiveType(const ov::element::Type_t& element_type,
                                                  const std::vector<std::pair<ov::PartialShape, std::vector<ov::Shape>>>& input_shapes) const {
#if defined(OV_CPU_WITH_ACL)
#if defined(OPENVINO_ARCH_ARM64)
    if ((eltwiseType == utils::EltwiseTypes::ADD) ||
       (eltwiseType == utils::EltwiseTypes::MULTIPLY) ||
       (eltwiseType == utils::EltwiseTypes::SUBTRACT) ||
       (eltwiseType == utils::EltwiseTypes::DIVIDE) ||
       (eltwiseType == utils::EltwiseTypes::FLOOR_MOD) ||
       (eltwiseType == utils::EltwiseTypes::MOD) ||
       (eltwiseType == utils::EltwiseTypes::POWER) ||
       (eltwiseType == utils::EltwiseTypes::SQUARED_DIFF)) {
        return "jit";
    }
#endif
    if (eltwiseType == utils::EltwiseTypes::BITWISE_AND ||
        eltwiseType == utils::EltwiseTypes::BITWISE_OR ||
        eltwiseType == utils::EltwiseTypes::BITWISE_XOR ||
        eltwiseType == utils::EltwiseTypes::BITWISE_NOT) {
        return "ref";
    }
    if (eltwiseType == utils::EltwiseTypes::FLOOR_MOD ||
        eltwiseType == utils::EltwiseTypes::MOD) {
        return "ref";
    } else {
        return "acl";
    }
#endif

#if defined(OPENVINO_ARCH_RISCV64)
    if (ov::intel_cpu::riscv64::mayiuse(ov::intel_cpu::riscv64::gv)) {
        if ((eltwiseType == utils::EltwiseTypes::ADD) ||
            (eltwiseType == utils::EltwiseTypes::SUBTRACT) ||
            (eltwiseType == utils::EltwiseTypes::MULTIPLY) ||
            (eltwiseType == utils::EltwiseTypes::DIVIDE) ||
            (eltwiseType == utils::EltwiseTypes::POWER) ||
            (eltwiseType == utils::EltwiseTypes::MOD) ||
            (eltwiseType == utils::EltwiseTypes::FLOOR_MOD) ||
            (eltwiseType == utils::EltwiseTypes::SQUARED_DIFF)) {
            return "jit";
        }
    }
#endif
    return CPUTestsBase::getPrimitiveType();
}

TEST_P(EltwiseLayerCPUTest, CompareWithRefs) {
    run();
}

namespace Eltwise {
const std::vector<ov::AnyMap>& additional_config() {
    static const std::vector<ov::AnyMap> additionalConfig = {
        {{ov::hint::inference_precision.name(), ov::element::f32}},
        {{ov::hint::inference_precision.name(), ov::element::f16}}
    };
    return additionalConfig;
}

const std::vector<ElementType>& netType() {
    static const std::vector<ElementType> netType = {
        ElementType::f32};
    return netType;
}

const std::vector<ov::test::utils::OpType>& opTypes() {
    static const std::vector<ov::test::utils::OpType> opTypes = {
        ov::test::utils::OpType::VECTOR,
    };
    return opTypes;
}

const std::vector<utils::EltwiseTypes>& eltwiseOpTypesBinInp() {
    static const std::vector<utils::EltwiseTypes> eltwiseOpTypesBinInp = {
        utils::EltwiseTypes::ADD,
        utils::EltwiseTypes::MULTIPLY,
        utils::EltwiseTypes::SUBTRACT,
        utils::EltwiseTypes::DIVIDE,
        utils::EltwiseTypes::FLOOR_MOD,
        utils::EltwiseTypes::SQUARED_DIFF,
        utils::EltwiseTypes::MOD,
    };
    return eltwiseOpTypesBinInp;
}

const std::vector<utils::EltwiseTypes>& eltwiseOpTypesBinInpSnippets() {
    static const std::vector<utils::EltwiseTypes> eltwiseOpTypesBinInp = {
        utils::EltwiseTypes::ADD,
        utils::EltwiseTypes::MULTIPLY,
        utils::EltwiseTypes::SUBTRACT,
        utils::EltwiseTypes::DIVIDE,
        utils::EltwiseTypes::FLOOR_MOD,
        utils::EltwiseTypes::MOD,
        utils::EltwiseTypes::POWER,
        utils::EltwiseTypes::SQUARED_DIFF,
    };
    return eltwiseOpTypesBinInp;
}

const std::vector<utils::EltwiseTypes>& eltwiseOpTypesDiffInp() {
    static const std::vector<utils::EltwiseTypes> eltwiseOpTypesDiffInp = { // Different number of input nodes depending on optimizations
        utils::EltwiseTypes::POWER,
        // utils::EltwiseTypes::MOD // Does not execute because of transformations
    };
    return eltwiseOpTypesDiffInp;
}

const std::vector<utils::EltwiseTypes>& eltwiseOpTypesBinDyn() {
    static const std::vector<utils::EltwiseTypes> eltwiseOpTypesBinDyn = {
        utils::EltwiseTypes::ADD,
        utils::EltwiseTypes::MULTIPLY,
        utils::EltwiseTypes::SUBTRACT,
        utils::EltwiseTypes::SQUARED_DIFF,
    };
    return eltwiseOpTypesBinDyn;
}

const std::vector<CPUSpecificParams>& cpuParams_4D() {
    static const std::vector<CPUSpecificParams> cpuParams_4D = {
        CPUSpecificParams({nhwc, nhwc}, {nhwc}, {}, {}),
        CPUSpecificParams({nchw, nchw}, {nchw}, {}, {})
    };
    return cpuParams_4D;
}

const std::vector<CPUSpecificParams>& cpuParams_4D_Planar() {
    static const std::vector<CPUSpecificParams> cpuParams_4D = {
        CPUSpecificParams({nchw, nchw}, {nchw}, {}, {})
    };
    return cpuParams_4D;
}

const std::vector<CPUSpecificParams>& cpuParams_4D_PerChannel() {
    static const std::vector<CPUSpecificParams> cpuParams_4D = {
        CPUSpecificParams({nhwc, nhwc}, {nhwc}, {}, {}),
    };
    return cpuParams_4D;
}

const std::vector<CPUSpecificParams>& cpuParams_5D() {
    static const std::vector<CPUSpecificParams> cpuParams_5D = {
        CPUSpecificParams({ndhwc, ndhwc}, {ndhwc}, {}, {}),
        CPUSpecificParams({ncdhw, ncdhw}, {ncdhw}, {}, {})
    };
    return cpuParams_5D;
}

const std::vector<CPUSpecificParams>& cpuParams_5D_Planar() {
    static const std::vector<CPUSpecificParams> cpuParams_5D = {
        CPUSpecificParams({ncdhw, ncdhw}, {ncdhw}, {}, {})
    };
    return cpuParams_5D;
}

const std::vector<CPUSpecificParams>& cpuParams_5D_PerChannel() {
    static const std::vector<CPUSpecificParams> cpuParams_5D = {
        CPUSpecificParams({ndhwc, ndhwc}, {ndhwc}, {}, {}),
    };
    return cpuParams_5D;
}

const std::vector<std::vector<ov::Shape>>& inShapes_4D() {
    static const std::vector<std::vector<ov::Shape>> inShapes_4D = {
        {{2, 4, 4, 1}},
        {{2, 17, 5, 4}},
        {{2, 17, 5, 4}, {1, 17, 1, 1}},
        {{2, 17, 5, 1}, {1, 17, 1, 4}},
    };
    return inShapes_4D;
}

const std::vector<std::vector<ov::Shape>>& inShapes_5D() {
    static const std::vector<std::vector<ov::Shape>> inShapes_5D = {
        {{2, 4, 3, 4, 1}},
        {{2, 17, 7, 5, 4}},
        {{2, 17, 6, 5, 4}, {1, 17, 6, 1, 1}},
        {{2, 17, 6, 5, 1}, {1, 17, 1, 1, 4}},
    };
    return inShapes_5D;
}

const std::vector<utils::EltwiseTypes>& eltwiseOpTypesI32() {
    static const std::vector<utils::EltwiseTypes> eltwiseOpTypesI32 = {
        utils::EltwiseTypes::ADD,
        utils::EltwiseTypes::MULTIPLY,
        utils::EltwiseTypes::SUBTRACT,
        utils::EltwiseTypes::DIVIDE,
        utils::EltwiseTypes::SQUARED_DIFF,
    };
    return eltwiseOpTypesI32;
}

const std::vector<utils::InputLayerType>& secondaryInputTypes() {
    static const std::vector<utils::InputLayerType> secondaryInputTypes = {
        utils::InputLayerType::CONSTANT,
        utils::InputLayerType::PARAMETER,
    };
    return secondaryInputTypes;
}

const std::vector<std::vector<ov::Shape>>& inShapes_4D_1D() {
    static const std::vector<std::vector<ov::Shape>> inShapes_4D_1D = {
        {{2, 17, 5, 4}, {4}},
        {{1, 3, 3, 3}, {3}},
    };
    return inShapes_4D_1D;
}

const std::vector<CPUSpecificParams> & cpuParams_4D_1D_Constant_mode() {
    static const std::vector<CPUSpecificParams> cpuParams_4D_1D_Constant_mode = {
        CPUSpecificParams({nhwc, nhwc}, {nhwc}, {}, {}),
        CPUSpecificParams({nchw, nchw}, {nchw}, {}, {})
    };
    return cpuParams_4D_1D_Constant_mode;
}

const std::vector<CPUSpecificParams>& cpuParams_4D_1D_Parameter_mode() {
    static const std::vector<CPUSpecificParams> cpuParams_4D_1D_Parameter_mode = {
        CPUSpecificParams({nchw, x}, {nchw}, {}, {})
    };
    return cpuParams_4D_1D_Parameter_mode;
}

const std::vector<std::vector<ov::Shape>>& inShapes_5D_1D() {
    static const std::vector<std::vector<ov::Shape>> inShapes_5D_1D = {
        {{2, 17, 5, 4, 10}, {10}},
        {{1, 3, 3, 3, 3}, {3}},
    };
    return inShapes_5D_1D;
}

const std::vector<CPUSpecificParams>& cpuParams_5D_1D_parameter() {
    static const std::vector<CPUSpecificParams> cpuParams_5D_1D_parameter = {
        CPUSpecificParams({ncdhw, x}, {ncdhw}, {}, {})
    };
    return cpuParams_5D_1D_parameter;
}

const std::vector<InputShape>& inShapes_4D_dyn_param() {
    static const std::vector<InputShape> inShapes_4D_dyn_param = {
        {
            // dynamic
            {-1, {2, 15}, -1, -1},
            // target
            {
                {3, 2, 1, 1},
                {1, 7, 5, 1},
                {3, 3, 4, 11},
            }
        },
        {
            // dynamic
            {-1, {2, 25}, -1, -1},
            // target
            {
                {1, 2, 5, 1},
                {3, 7, 1, 10},
                {3, 3, 4, 11}
            }
        }
    };
    return inShapes_4D_dyn_param;
}

const std::vector<InputShape>& inShapes_5D_dyn_param() {
    static const std::vector<InputShape> inShapes_5D_dyn_param = {
        {
            // dynamic
            {-1, {2, 15}, -1, -1, -1},
            // target
            {
                {3, 2, 1, 1, 1},
                {1, 7, 5, 1, 12},
                {3, 3, 4, 11, 6},
            }
        },
        {
            // dynamic
            {-1, {2, 25}, -1, -1, -1},
            // target
            {
                {1, 2, 5, 1, 5},
                {3, 7, 1, 10, 1},
                {3, 3, 4, 11, 6}
            }
        }
    };
    return inShapes_5D_dyn_param;
}

const std::vector<InputShape>& inShapes_5D_dyn_const() {
    static const std::vector<InputShape> inShapes_5D_dyn_const = {
        {
            // dynamic
            {3, 2, -1, -1, -1},
            // target
            {
                {3, 2, 1, 1, 1},
                {3, 2, 5, 1, 7},
                {3, 2, 1, 6, 1},
                {3, 2, 4, 11, 2},
            }
        },
    };
    return inShapes_5D_dyn_const;
}

const std::vector<std::vector<InputShape>>& inShapes_4D_dyn_const() {
    static const std::vector<std::vector<InputShape>> inShapes_4D_dyn_const = {
        {
            {
                // dynamic
                {3, 2, -1, -1},
                // target
                {
                    {3, 2, 1, 1},
                    {3, 2, 5, 1},
                    {3, 2, 1, 6},
                    {3, 2, 4, 11},
                }
            }
        },
        {
            {
                // dynamic
                {{1, 10}, 2, 5, 6},
                // target
                {
                    {3, 2, 5, 6},
                    {1, 2, 5, 6},
                    {2, 2, 5, 6},
                }
            }
        },
    };
    return inShapes_4D_dyn_const;
}

const std::vector<std::vector<ov::Shape>>& inShapes_fusing_4D() {
        static const std::vector<std::vector<ov::Shape>> inShapes_4D_fusing = {
                {{1, 3, 16, 16}, {1}},
        };
        return inShapes_4D_fusing;
}

const std::vector<std::vector<ov::Shape>>& inShapes_fusing_5D() {
        static const std::vector<std::vector<ov::Shape>> inShapes_5D_fusing = {
                {{1, 3, 16, 16, 16}, {1}},
        };
        return inShapes_5D_fusing;
}

const std::vector<CPUSpecificParams>& cpuParams_5D_1D_constant() {
    static const std::vector<CPUSpecificParams> cpuParams_5D_1D_constant = {
        CPUSpecificParams({ndhwc, ndhwc}, {ndhwc}, {}, {}),
        CPUSpecificParams({ncdhw, ncdhw}, {ncdhw}, {}, {})
    };
    return cpuParams_5D_1D_constant;
}

const std::vector<bool>& enforceSnippets() {
    static const std::vector<bool> enforceSnippets = { false, true };
    return enforceSnippets;
}

}  // namespace Eltwise
}  // namespace test
}  // namespace ov
