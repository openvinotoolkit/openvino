// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <string>

#include "internal_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/split.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

namespace ov {
namespace test {

#if defined(OPENVINO_ARCH_ARM64)
// Grouped-query attention P x V, [1, Hk, G, M, K] x [1, Hk, 1, K, N], which the CPU plugin folds to
// [Hk, G * M, K] x [Hk, K, N] so that oneDNN's ACL matmul takes it, with its src read from an in-place Split
// output, a view into a larger buffer. The MatMul is pinned to ACL, as in the MatMul layer tests: ACL rejects the
// unfolded problem, so ACL being chosen shows that the batch dimensions were folded when the implementation was chosen
// (on SVE512, oneDNN would otherwise offer its BRGEMM first).
class MatMulBatchFoldSplitSrcCPUTest : public testing::WithParamInterface<element::Type>,
                                       virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<element::Type>& obj) {
        return obj.param.get_type_name();
    }

protected:
    void SetUp() override {
        const auto precision = GetParam();
        if (precision == element::f16 && !ov::with_cpu_neon_fp16()) {
            GTEST_SKIP() << "Host has no f16 vector arithmetic.";
        }
        targetDevice = utils::DEVICE_CPU;
        configuration.insert(ov::hint::inference_precision(precision));
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::DISABLE));
        if (precision == element::f16) {
            abs_threshold = 3e-1;
            rel_threshold = 3e-1;
        }

        init_input_shapes(static_shapes_to_test_representation({{2, 2, 4, 24, 32}, {1, 2, 1, 32, 40}}));
        const auto src = std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes[0]);
        const auto wei = std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes[1]);
        const auto split = std::make_shared<op::v1::Split>(src, op::v0::Constant::create(element::i64, {}, {0}), 2);
        const auto matmul = std::make_shared<op::v0::MatMul>(split->output(1), wei);
        matmul->get_rt_info() = CPUTestUtils::CPUTestsBase::makeCPUInfo({}, {}, {"gemm_acl"});
        function = std::make_shared<Model>(ResultVector{std::make_shared<op::v0::Result>(matmul)},
                                           ParameterVector{src, wei},
                                           "MatMulBatchFoldSplitSrc");
    }
};

TEST_P(MatMulBatchFoldSplitSrcCPUTest, CompareWithRefs) {
    run();
    size_t matmuls = 0;
    for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
        const auto& info = node->get_rt_info();
        if (info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>() == "MatMul") {
            ++matmuls;
            // ACL was chosen, so the batch dimensions were folded when the implementation was chosen
            EXPECT_EQ(info.at(ov::exec_model_info::IMPL_TYPE).as<std::string>(),
                      "gemm_acl_" + GetParam().get_type_name());
        }
    }
    EXPECT_EQ(matmuls, 1U);
}

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_MatMulBatchFold,
                         MatMulBatchFoldSplitSrcCPUTest,
                         ::testing::Values(element::f32, element::f16),
                         MatMulBatchFoldSplitSrcCPUTest::getTestCaseName);

}  // namespace
#endif  // OPENVINO_ARCH_ARM64
}  // namespace test
}  // namespace ov
