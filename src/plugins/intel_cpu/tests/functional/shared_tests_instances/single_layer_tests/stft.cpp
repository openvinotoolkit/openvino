// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/stft.hpp"

#include <cstdint>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_constants.hpp"

namespace ov {
namespace test {

INSTANTIATE_TEST_SUITE_P(smoke_STFT_static,
                         STFTLayerTest,
                         STFTLayerTest::GetTestDataForDevice(ov::test::utils::DEVICE_CPU),
                         STFTLayerTest::getTestCaseName);

// Long sums leave near-zero bins with a large relative error, so compare by absolute difference in f32.
class STFTNonPowerOfTwoTest : public STFTLayerTest {
protected:
    void SetUp() override {
        STFTLayerTest::SetUp();
        configuration.insert(ov::hint::inference_precision(ov::element::f32));
        abs_threshold = 1e-2;
    }
};

TEST_P(STFTNonPowerOfTwoTest, CompareWithRefs) {
    run();
}

// Frame sizes that are not powers of two use the DFT path with a precomputed N x (N / 2 + 1) twiddle table.
INSTANTIATE_TEST_SUITE_P(smoke_STFT_non_power_of_two,
                         STFTNonPowerOfTwoTest,
                         ::testing::Combine(::testing::Values(std::vector<InputShape>{
                                                {{-1, -1}, {{1, 4000}, {2, 2600}}},
                                                {{}, {{400}}},
                                                {{}, {{}}},
                                                {{}, {{}}}}),
                                            ::testing::Values<int64_t>(400, 1000),
                                            ::testing::Values<int64_t>(160),
                                            ::testing::Bool(),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         STFTLayerTest::getTestCaseName);

// Changes the frame size between inferences of one compiled model, so twiddles of the previous size must not be reused.
// The frame size is taken from the window length.
class STFTFrameSizeChangeTest : public STFTNonPowerOfTwoTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        STFTNonPowerOfTwoTest::generate_inputs(targetInputStaticShapes);
        const auto& params = function->inputs();
        for (const auto& [idx, value] :
             {std::pair<size_t, int32_t>{2, targetInputStaticShapes[1][0]}, std::pair<size_t, int32_t>{3, 160}}) {
            ov::Tensor tensor(ov::element::i32, ov::Shape{});
            tensor.data<int32_t>()[0] = value;
            inputs[params[idx].get_node_shared_ptr()] = tensor;
        }
    }
};

TEST_P(STFTFrameSizeChangeTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_STFT_frame_size_change,
                         STFTFrameSizeChangeTest,
                         ::testing::Combine(::testing::Values(std::vector<InputShape>{
                                                {{-1}, {{4000}, {4000}, {4000}, {4000}}},
                                                {{-1}, {{400}, {1000}, {512}, {400}}},
                                                {{}, {{}}},
                                                {{}, {{}}}}),
                                            ::testing::Values<int64_t>(400),  // unused, set from the window length
                                            ::testing::Values<int64_t>(160),  // unused
                                            ::testing::Values(false),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         STFTLayerTest::getTestCaseName);
}  // namespace test
}  // namespace ov
