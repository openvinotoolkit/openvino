// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>
#include <tuple>
#include <utility>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/precision_support.h"

using namespace CPUTestUtils;

namespace ov {
namespace test {

using MatMulPerChannelAddParams = std::tuple<std::pair<ov::Shape, ov::Shape>,  // input shapes
                                             ov::element::Type,                // inference precision
                                             bool>;  // keep the bias Add separate on ACL builds

class MatMulPerChannelAddTest : public testing::WithParamInterface<MatMulPerChannelAddParams>,
                                public CPUTestsBase,
                                virtual public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MatMulPerChannelAddParams>& obj) {
        const auto& [shapes, infPrec, biasSeparate] = obj.param;
        std::ostringstream result;
        result << "IS_A=" << shapes.first << "_IS_B=" << shapes.second << "_infPRC=" << infPrec.to_string()
               << "_biasSeparate=" << biasSeparate;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [shapes, infPrec, biasSeparate] = this->GetParam();
        m_shapes = shapes;
        if (infPrec == ov::element::f16 && !ov::intel_cpu::hasHardwareSupport(ov::element::f16)) {
            GTEST_SKIP() << "Host does not support f16.";
        }
        configuration.insert({ov::hint::inference_precision(infPrec)});

        if (infPrec == ov::element::f16) {
            rel_threshold = 0.01f;
            abs_threshold = 0.05f;
        }

#if defined(OV_CPU_WITH_ACL)
        m_expectBiasFused = !biasSeparate;
#else
        (void)biasSeparate;
        // Without ACL the MatMul bias is always fused.
        m_expectBiasFused = true;
#endif

        ov::ParameterVector inputParams{std::make_shared<ov::op::v0::Parameter>(ov::element::f32, m_shapes.first),
                                        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, m_shapes.second)};
        const auto matMul = std::make_shared<ov::op::v0::MatMul>(inputParams[0], inputParams[1], false, false);
        const auto bias = ov::test::utils::make_constant(ov::element::f32, {m_shapes.second.back()});
        const auto add = std::make_shared<ov::op::v1::Add>(matMul, bias);

        function = std::make_shared<ov::Model>(ov::OutputVector{add}, inputParams, "MatMulPerChannelAdd");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();
        for (size_t i = 0; i < funcInputs.size(); ++i) {
            const auto& funcInput = funcInputs[i];
            auto tensor = ov::Tensor(funcInput.get_element_type(), targetInputStaticShapes[i]);
            fillDeterministic(tensor, i);
            inputs.insert({funcInput.get_node_shared_ptr(), tensor});
        }
    }

    static void fillDeterministic(ov::Tensor& tensor, size_t inputIdx) {
        auto* data = tensor.data<float>();
        const auto size = tensor.get_size();
        // Small deterministic values that vary across rows and batches, and differ between the two inputs.
        // This avoids the degenerate pattern produced by a tiny generator range, where every row and batch
        // matrix would be identical and a kernel that reuses one batch could pass the reference comparison.
        const float offset = inputIdx == 0 ? 0.0f : 0.25f;
        for (size_t i = 0; i < size; ++i) {
            data[i] = offset + (static_cast<float>(i % 13) - 6.0f) * 0.0625f;
        }
    }

#if defined(OV_CPU_WITH_ACL)
    std::shared_ptr<ov::Model> makeMatMulOnlyModel() const {
        ov::ParameterVector inputParams{std::make_shared<ov::op::v0::Parameter>(ov::element::f32, m_shapes.first),
                                        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, m_shapes.second)};
        const auto matMul = std::make_shared<ov::op::v0::MatMul>(inputParams[0], inputParams[1], false, false);
        return std::make_shared<ov::Model>(ov::OutputVector{matMul}, inputParams, "MatMulOnly");
    }

    static std::string getMatMulImplType(const ov::CompiledModel& model) {
        std::vector<std::string> implTypes;
        for (const auto& op : model.get_runtime_model()->get_ops()) {
            const auto& rt = op->get_rt_info();
            const auto layerIt = rt.find(ov::exec_model_info::LAYER_TYPE);
            if (layerIt == rt.end() || layerIt->second.as<std::string>() != "MatMul") {
                continue;
            }
            implTypes.push_back(rt.at(ov::exec_model_info::IMPL_TYPE).as<std::string>());
        }
        EXPECT_EQ(implTypes.size(), 1U) << "Expected exactly one MatMul in the runtime model";
        return implTypes.empty() ? std::string{} : implTypes.front();
    }
#endif

    std::pair<ov::Shape, ov::Shape> m_shapes;
    bool m_expectBiasFused = false;
};

TEST_P(MatMulPerChannelAddTest, smoke_CompareWithRefs) {
    run();

#if defined(OV_CPU_WITH_ACL)
    if (m_expectBiasFused) {
        CheckNumberOfNodesWithType(compiledModel, "Eltwise", 0);
        return;
    }

    CheckNumberOfNodesWithType(compiledModel, "MatMul", 1);
    CheckNumberOfNodesWithType(compiledModel, "Eltwise", 1);

    // Some ACL kernels are reported as `unknown_*` (for example brg:sve_512 on SVE-512 hosts), so
    // derive the expected implementation from the same MatMul without the bias Add instead of hardcoding it.
    const auto refModel = makeMatMulOnlyModel();
    auto refCompiledModel = core->compile_model(refModel, targetDevice, configuration);
    auto refRequest = refCompiledModel.create_infer_request();
    const auto& refParams = refModel->get_parameters();
    for (size_t i = 0; i < refParams.size(); ++i) {
        ov::Tensor tensor(refParams[i]->get_element_type(), refParams[i]->get_shape());
        fillDeterministic(tensor, i);
        refRequest.set_input_tensor(i, tensor);
    }
    refRequest.infer();

    EXPECT_EQ(getMatMulImplType(compiledModel), getMatMulImplType(refCompiledModel));
#else
    CheckNumberOfNodesWithType(compiledModel, "Eltwise", 0);
#endif
}

INSTANTIATE_TEST_SUITE_P(
    smoke_MatMulPerChannelAdd,
    MatMulPerChannelAddTest,
    ::testing::Values(
        // ACL-eligible rank-4 batch MatMul: the bias Add must stay separate so MatMul can use the ACL kernel.
        MatMulPerChannelAddParams{{ov::Shape{2, 4, 24, 32}, ov::Shape{2, 4, 32, 40}}, ov::element::f32, true},
        MatMulPerChannelAddParams{{ov::Shape{2, 4, 24, 32}, ov::Shape{2, 4, 32, 40}}, ov::element::f16, true},
        // Rank-4 one-sided batch broadcast is still ACL-eligible.
        MatMulPerChannelAddParams{{ov::Shape{2, 1, 24, 32}, ov::Shape{1, 1, 32, 40}}, ov::element::f32, true},
        // Rank-4 two-sided batch broadcast is ACL-ineligible: keep the bias fused.
        MatMulPerChannelAddParams{{ov::Shape{2, 1, 24, 32}, ov::Shape{1, 4, 32, 40}}, ov::element::f32, false},
        // Rank-5 is ACL-ineligible: keep the bias fused.
        MatMulPerChannelAddParams{{ov::Shape{2, 2, 4, 24, 32}, ov::Shape{2, 2, 4, 32, 40}}, ov::element::f32, false}),
    MatMulPerChannelAddTest::getTestCaseName);

TEST(smoke_MatMulPerChannelAdd, SVEGemvKeepsBiasFused) {
    if (!ov::with_cpu_sve()) {
        GTEST_SKIP() << "Host does not support SVE.";
    }
    auto a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 32});
    auto b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{32, 40});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(a, b, false, false);
    auto bias = ov::test::utils::make_constant(ov::element::f32, {40});
    auto add = std::make_shared<ov::op::v1::Add>(matmul, bias);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{a, b});

    auto compiled = ov::Core().compile_model(model, utils::DEVICE_CPU, {ov::hint::inference_precision(ov::element::f32)});
    const auto runtime_model = compiled.get_runtime_model();
    for (const auto& op : runtime_model->get_ops()) {
        EXPECT_NE(op->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>(), "Eltwise");
    }
}

}  // namespace test
}  // namespace ov
