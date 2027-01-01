// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/openvino.hpp"

namespace ov::test {

enum class SharedWith { Nothing, MatMul, Add };
using ReleaseDecompressedWeightsParams = std::tuple<element::Type, SharedWith, int32_t>;  // weights, sharing, streams

/*
 * On ARM the weights are decompressed once in compile_model(), then ACL packs its own copy and the decompressed one is
 * freed. Two layers have weights of the same shape but with different values, so a mix-up between the layers or the
 * streams changes the result. All the values are exactly representable in f16, so the results are compared exactly.
 */
class ReleaseDecompressedWeightsTest : public testing::TestWithParam<ReleaseDecompressedWeightsParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReleaseDecompressedWeightsParams>& obj) {
        const auto& [type, shared, streams] = obj.param;
        const std::string name = shared == SharedWith::Nothing  ? "NotShared"
                                 : shared == SharedWith::MatMul ? "SharedWithMatMul"
                                                                : "SharedWithAdd";
        return type.get_type_name() + "_" + name + "_streams_" + std::to_string(streams);
    }

protected:
    static constexpr size_t IC = 64;
    static constexpr size_t OC = 48;

    static int weight(size_t layer, size_t i) {
        return static_cast<int>((i * 7 + i / IC * 3 + layer * 5) % 16) - 8;
    }
    static float scale(size_t oc) {
        return oc % 2 ? 0.25F : 0.5F;
    }

    static std::shared_ptr<ov::Node> makeWeights(element::Type type, size_t layer) {
        const int zeroPoint = type.is_signed() ? 0 : 8;
        std::vector<int> values(OC * IC);
        for (size_t i = 0; i < values.size(); i++) {
            values[i] = weight(layer, i) + zeroPoint;
        }
        std::vector<float> scales(OC);
        for (size_t i = 0; i < OC; i++) {
            scales[i] = scale(i);
        }
        std::shared_ptr<ov::Node> node =
            std::make_shared<op::v0::Convert>(op::v0::Constant::create(type, Shape{OC, IC}, values), element::f32);
        if (zeroPoint != 0) {
            const auto zp = op::v0::Constant::create(type, Shape{OC, 1}, std::vector<int>(OC, zeroPoint));
            node = std::make_shared<op::v1::Subtract>(node, std::make_shared<op::v0::Convert>(zp, element::f32));
        }
        return std::make_shared<op::v1::Multiply>(node, op::v0::Constant::create(element::f32, Shape{OC, 1}, scales));
    }

    static Tensor makeInput(const Shape& shape, size_t seed) {
        Tensor tensor(element::f32, shape);
        for (size_t i = 0; i < tensor.get_size(); i++) {
            tensor.data<float>()[i] = static_cast<float>((i * 5 + seed) % 3) - 1.F;
        }
        return tensor;
    }

    static void checkMatMul(const Tensor& input, size_t layer, const Tensor& output) {
        const size_t rows = input.get_shape()[0];
        ASSERT_EQ(output.get_shape(), (Shape{rows, OC}));
        for (size_t row = 0; row < rows; row++) {
            for (size_t oc = 0; oc < OC; oc++) {
                float expected = 0.F;
                for (size_t ic = 0; ic < IC; ic++) {
                    expected += input.data<float>()[row * IC + ic] * weight(layer, oc * IC + ic) * scale(oc);
                }
                ASSERT_EQ(output.data<float>()[row * OC + oc], expected)
                    << "layer " << layer << ", row " << row << ", channel " << oc;
            }
        }
    }
};

TEST_P(ReleaseDecompressedWeightsTest, ResultsAreExact) {
    const auto& [type, shared, streams] = GetParam();
    const auto data = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    const auto extra = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, IC});
    const auto weights = makeWeights(type, 0);
    OutputVector outputs{std::make_shared<op::v0::MatMul>(data, weights, false, true),
                         std::make_shared<op::v0::MatMul>(data, makeWeights(type, 1), false, true)};
    ParameterVector params{data};
    if (shared != SharedWith::Nothing) {
        params.push_back(extra);
        if (shared == SharedWith::MatMul) {
            outputs.push_back(std::make_shared<op::v0::MatMul>(extra, weights, false, true));
        } else {
            outputs.push_back(std::make_shared<op::v1::Add>(extra, weights));
        }
    }
    const auto model = std::make_shared<Model>(outputs, params, "ReleaseDecompressedWeights");
    auto compiled = Core().compile_model(model, "CPU", num_streams(streams));

    std::vector<InferRequest> requests(2 * streams);
    for (auto& request : requests) {
        request = compiled.create_infer_request();
    }
    for (const size_t rows : {5, 1, 33}) {
        for (size_t i = 0; i < requests.size(); i++) {
            requests[i].set_input_tensor(0, makeInput({rows, IC}, i));
            if (shared != SharedWith::Nothing) {
                requests[i].set_input_tensor(1, makeInput({shared == SharedWith::Add ? OC : rows, IC}, i + 1));
            }
            requests[i].start_async();
        }
        for (auto& request : requests) {
            request.wait();
        }
        for (auto& request : requests) {
            checkMatMul(request.get_input_tensor(0), 0, request.get_output_tensor(0));
            checkMatMul(request.get_input_tensor(0), 1, request.get_output_tensor(1));
            if (shared == SharedWith::MatMul) {
                checkMatMul(request.get_input_tensor(1), 0, request.get_output_tensor(2));
            } else if (shared == SharedWith::Add) {
                const auto input = request.get_input_tensor(1);
                const auto output = request.get_output_tensor(2);
                for (size_t i = 0; i < OC * IC; i++) {
                    ASSERT_EQ(output.data<float>()[i], input.data<float>()[i] + weight(0, i) * scale(i / IC)) << i;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_FC,
                         ReleaseDecompressedWeightsTest,
                         testing::Combine(testing::Values(element::i4, element::i8, element::u4),
                                          testing::Values(SharedWith::Nothing, SharedWith::MatMul, SharedWith::Add),
                                          testing::Values(1, 2, 4)),
                         ReleaseDecompressedWeightsTest::getTestCaseName);

}  // namespace ov::test
