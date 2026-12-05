// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <tuple>
#include <utility>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/matmul.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/precision_support.h"

using namespace CPUTestUtils;

namespace ov {
namespace test {

using MatMulPerChannelAddParams = std::tuple<std::pair<ov::Shape, ov::Shape>, ov::element::Type>;

class MatMulPerChannelAddTest : public testing::WithParamInterface<MatMulPerChannelAddParams>,
                               public CPUTestsBase,
                               virtual public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MatMulPerChannelAddParams>& obj) {
        const auto& [shapes, infPrec] = obj.param;
        std::ostringstream result;
        result << "IS_A=" << shapes.first << "_IS_B=" << shapes.second << "_infPRC=" << infPrec.to_string();
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [shapes, infPrec] = this->GetParam();
        if (infPrec == ov::element::f16 && !ov::intel_cpu::hasHardwareSupport(ov::element::f16)) {
            GTEST_SKIP() << "Host does not support f16.";
        }
        configuration.insert({ov::hint::inference_precision(infPrec)});

        if (infPrec == ov::element::f16) {
            rel_threshold = 0.01f;
            abs_threshold = 0.05f;
        }

        m_expectBiasFused = shapes.first.size() > 4;
#if defined(OV_CPU_WITH_ACL)
        if (!m_expectBiasFused) {
            selectedType = makeSelectedTypeStr("gemm_acl", infPrec);
        }
#endif

        ov::ParameterVector inputParams{
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shapes.first),
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shapes.second)};
        const auto matMul = std::make_shared<ov::op::v0::MatMul>(inputParams[0], inputParams[1], false, false);
        const auto bias = ov::test::utils::make_constant(ov::element::f32, {shapes.second.back()});
        const auto add = std::make_shared<ov::op::v1::Add>(matMul, bias);

        function = std::make_shared<ov::Model>(ov::OutputVector{add}, inputParams, "MatMulPerChannelAdd");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();
        for (size_t i = 0; i < funcInputs.size(); ++i) {
            const auto& funcInput = funcInputs[i];
            ov::test::utils::InputGenerateData in_data(-1.0, 2, 1);
            auto tensor =
                ov::test::utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[i], in_data);
            inputs.insert({funcInput.get_node_shared_ptr(), tensor});
        }
    }

    bool m_expectBiasFused = false;
};

TEST_P(MatMulPerChannelAddTest, smoke_CompareWithRefs) {
    run();
    if (m_expectBiasFused) {
        CheckNumberOfNodesWithType(compiledModel, "Eltwise", 0);
    } else {
#if defined(OV_CPU_WITH_ACL)
        CheckPluginRelatedResults(compiledModel, "MatMul");
        CheckNumberOfNodesWithType(compiledModel, "Eltwise", 1);
#endif
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke_MatMulPerChannelAdd,
    MatMulPerChannelAddTest,
    ::testing::Values(
        MatMulPerChannelAddParams{{ov::Shape{2, 4, 24, 32}, ov::Shape{2, 4, 32, 40}}, ov::element::f32},
        MatMulPerChannelAddParams{{ov::Shape{2, 4, 24, 32}, ov::Shape{2, 4, 32, 40}}, ov::element::f16},
        MatMulPerChannelAddParams{{ov::Shape{2, 2, 4, 24, 32}, ov::Shape{2, 2, 4, 32, 40}}, ov::element::f32}),
    MatMulPerChannelAddTest::getTestCaseName);

}  // namespace test
}  // namespace ov
