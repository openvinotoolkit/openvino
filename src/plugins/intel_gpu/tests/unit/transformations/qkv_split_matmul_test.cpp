// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/qkv_split_matmul.hpp"

#include <sstream>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"

namespace ov::test::intel_gpu {
namespace {

constexpr int64_t L = 5, K = 4, P = 3, H = 2, D = 2, N = P * H * D, NP = H * D;

std::vector<int8_t> weight_values(int64_t first_col, int64_t cols) {
    std::vector<int8_t> values;
    for (int64_t k = 0; k < K; ++k)
        for (int64_t n = first_col; n < first_col + cols; ++n)
            values.push_back(static_cast<int8_t>((k * N + n) % 7 - 3));
    return values;
}

std::vector<int8_t> zp_values(int64_t first_col, int64_t cols) {
    std::vector<int8_t> values;
    for (int64_t n = first_col; n < first_col + cols; ++n)
        values.push_back(static_cast<int8_t>(n % 3 - 1));
    return values;
}

std::vector<float> scale_values(int64_t first_col, int64_t cols) {
    std::vector<float> values;
    for (int64_t n = first_col; n < first_col + cols; ++n)
        values.push_back(0.01f * static_cast<float>(n + 1));
    return values;
}

// Multiply(Subtract(Convert(w_i8), Reshape(Convert(zp_i8), [1, cols])), scale[1, cols]) for columns [first_col, first_col + cols)
ov::Output<ov::Node> dequantized_weight(int64_t first_col, int64_t cols) {
    const auto n = static_cast<size_t>(cols);
    auto weight = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{K, n}, weight_values(first_col, cols));
    auto zp = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{n}, zp_values(first_col, cols));
    auto zp_2d = std::make_shared<ov::op::v1::Reshape>(std::make_shared<ov::op::v0::Convert>(zp, ov::element::f32),
                                                       ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, cols}),
                                                       false);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, n}, scale_values(first_col, cols));
    auto shifted = std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32), zp_2d);
    return std::make_shared<ov::op::v1::Multiply>(shifted, scale);
}

std::shared_ptr<ov::Node> gather_part(const ov::Output<ov::Node>& data, int64_t index) {
    return std::make_shared<ov::op::v8::Gather>(data,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {index}),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
}

// x[1, L, K] -> MatMul(W[K, P*H*D]) -> Reshape [1, L, P, H, D] -> Transpose(order) -> Gather(k) for k in `parts`
std::shared_ptr<ov::Model> getModel(const std::vector<int64_t>& parts,
                                    const ov::Output<ov::Node>& weight = dequantized_weight(0, N),
                                    const std::vector<int64_t>& order = {2, 0, 3, 1, 4},
                                    const ov::PartialShape& input_shape = {1, L, K}) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    ov::ParameterVector params{x};
    if (auto weight_param = ov::as_type_ptr<ov::op::v0::Parameter>(weight.get_node_shared_ptr()))
        params.push_back(weight_param);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight);
    auto split =
        std::make_shared<ov::op::v1::Reshape>(matmul, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, std::vector<int64_t>{0, 0, P, H, D}), true);
    auto transpose = std::make_shared<ov::op::v1::Transpose>(split, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, order));
    ov::OutputVector outputs;
    for (auto k : parts)
        outputs.push_back(gather_part(transpose, k));
    return std::make_shared<ov::Model>(outputs, params);
}

std::shared_ptr<ov::Model> getModelRef(const std::vector<int64_t>& parts) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, L, K});
    ov::OutputVector outputs;
    for (auto k : parts) {
        const auto part = k < 0 ? k + P : k;
        auto matmul = std::make_shared<ov::op::v0::MatMul>(x, dequantized_weight(part * NP, NP));
        auto heads = std::make_shared<ov::op::v1::Reshape>(matmul,
                                                           ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, L, H, D}),
                                                           false);
        outputs.push_back(std::make_shared<ov::op::v1::Transpose>(heads, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3})));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{x});
}

// x[1, L, K] -> MatMul(weight[K, p*h*d]) -> Reshape [1, L, p, h, d] -> Transpose [2, 0, 3, 1, 4] -> Gather(k) for every part
std::shared_ptr<ov::Model> getPartsModel(const ov::Output<ov::Node>& weight, int64_t p, int64_t h, int64_t d) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, L, K});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight);
    auto split =
        std::make_shared<ov::op::v1::Reshape>(matmul, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, std::vector<int64_t>{1, L, p, h, d}), false);
    auto transpose = std::make_shared<ov::op::v1::Transpose>(split, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {2, 0, 3, 1, 4}));
    ov::OutputVector outputs;
    for (int64_t k = 0; k < p; ++k)
        outputs.push_back(gather_part(transpose, k));
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{x});
}

// Reference of getPartsModel: x -> MatMul(part_weights[k]) -> Reshape [1, L, h, d] -> Transpose [0, 2, 1, 3] for every part
std::shared_ptr<ov::Model> getPartsModelRef(const ov::OutputVector& part_weights, int64_t h, int64_t d) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, L, K});
    ov::OutputVector outputs;
    for (const auto& weight : part_weights) {
        auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight);
        auto heads = std::make_shared<ov::op::v1::Reshape>(matmul,
                                                           ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, L, h, d}),
                                                           false);
        outputs.push_back(std::make_shared<ov::op::v1::Transpose>(heads, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3})));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{x});
}

class QKVSplitMatMulTests : public TransformationTestsF {
public:
    QKVSplitMatMulTests() {
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_gpu::QKVSplitMatMul>();
    }
};

class QKVSplitMatMulPartsTests : public QKVSplitMatMulTests, public testing::WithParamInterface<std::vector<int64_t>> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::vector<int64_t>>& info) {
        std::ostringstream name;
        name << "parts";
        for (auto k : info.param)
            name << "_" << (k < 0 ? "m" : "") << std::abs(k);
        return name.str();
    }
};

}  // namespace

TEST_P(QKVSplitMatMulPartsTests, Split) {
    model = getModel(GetParam());
    model_ref = getModelRef(GetParam());
}

INSTANTIATE_TEST_SUITE_P(smoke_QKVSplitMatMul,
                         QKVSplitMatMulPartsTests,
                         testing::Values(std::vector<int64_t>{0, 1, 2}, std::vector<int64_t>{0, 2}, std::vector<int64_t>{-3, -1}),
                         QKVSplitMatMulPartsTests::getTestCaseName);

TEST_F(QKVSplitMatMulTests, OtherTransposeOrderNotSplit) {
    model = getModel({0, 1, 2}, dequantized_weight(0, N), {0, 2, 3, 1, 4});
}

// 0 and -3 are the same part, so it would be computed twice
TEST_F(QKVSplitMatMulTests, DuplicatePartsNotSplit) {
    model = getModel({0, -3});
}

// FullyConnectedHorizontalFusion merges the per-part projections back for a dynamic input
TEST_F(QKVSplitMatMulTests, DynamicInputNotSplit) {
    model = getModel({0, 1, 2}, dequantized_weight(0, N), {2, 0, 3, 1, 4}, {-1, -1, K});
}

// The Reshape adds the sliced axis, so the weight data and the Reshape target can't be sliced consistently
TEST_F(QKVSplitMatMulTests, ReshapeAddingSlicedAxisNotSplit) {
    auto grouped = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{K, P, NP}, weight_values(0, N));
    auto weight = std::make_shared<ov::op::v1::Reshape>(std::make_shared<ov::op::v0::Convert>(grouped, ov::element::f32),
                                                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{K, N}),
                                                        false);
    model = getModel({0, 1, 2}, weight);
}

// A sub-byte weight can't be sliced into a Constant
TEST_F(QKVSplitMatMulTests, U4WeightNotSplit) {
    auto weight = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{K, N}, std::vector<uint8_t>(K * N, 1));
    model = getModel({0, 1, 2}, std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32));
}

// PDPD broadcast aligns the scale with the first weight axis, which has the same size as the sliced one
TEST_F(QKVSplitMatMulTests, PdpdBroadcastNotSplit) {
    auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{N, N}, std::vector<float>(N * N, 1.f));
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{N}, scale_values(0, N));
    auto scaled = std::make_shared<ov::op::v1::Multiply>(weight, scale, ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::PDPD, 0));
    model = getModel({0, 1, 2}, scaled, {2, 0, 3, 1, 4}, {1, L, N});
}

// The Reshape target [K, 2] has as many elements as the sliced axis (P = 2, H = D = 1); it must not be sliced as data
TEST_F(QKVSplitMatMulTests, ReshapeTargetOfSlicedAxisLength) {
    const std::vector<int8_t> values{1, 2, 3, 4, 5, 6, 7, 8};  // [1, K, 2]: part 0 = {1, 3, 5, 7}, part 1 = {2, 4, 6, 8}
    auto make_weight = [](const std::vector<int8_t>& data, int64_t cols) {
        auto weight = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{1, K, static_cast<size_t>(cols)}, data);
        return std::make_shared<ov::op::v1::Reshape>(std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32),
                                                     ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{K, cols}),
                                                     false);
    };
    model = getPartsModel(make_weight(values, 2), 2, 1, 1);
    model_ref = getPartsModelRef({make_weight({1, 3, 5, 7}, 1), make_weight({2, 4, 6, 8}, 1)}, 1, 1);
}

// With a zero head_size the per-part Reshape must not take its last dimension from the MatMul output
TEST_F(QKVSplitMatMulTests, ZeroHeadSize) {
    auto make_weight = [] {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{K, 0}, std::vector<float>{});
    };
    model = getPartsModel(make_weight(), P, H, 0);
    model_ref = getPartsModelRef({make_weight(), make_weight(), make_weight()}, H, 0);
    // The attribute comparison checks the byte size of the Constant buffers, which can differ for empty Constants;
    // CONST_VALUES still compares all Constant values (including the Reshape targets) and the shapes are always compared
    comparator.disable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Gather-7 doesn't support negative indices, so -1 is not the last part there
TEST_F(QKVSplitMatMulTests, NegativeIndexGather7NotSplit) {
    model = getModel({0, 1});
    auto transpose = model->get_results()[0]->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
    auto gather = std::make_shared<ov::op::v7::Gather>(transpose,
                                                       ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {-1}),
                                                       ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    model->add_results({std::make_shared<ov::op::v0::Result>(gather)});
}

TEST_F(QKVSplitMatMulTests, NonConstantWeightNotSplit) {
    model = getModel({0, 1, 2}, std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{K, N}));
}

// The fused MatMul would still be computed for the non-Gather consumer
TEST_F(QKVSplitMatMulTests, NonGatherConsumerNotSplit) {
    model = getModel({0, 1, 2});
    auto transpose = model->get_results()[0]->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
    model->add_results({std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v0::Relu>(transpose))});
}

}  // namespace ov::test::intel_gpu