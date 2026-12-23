// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/common/pass/keep_grouped_matmul_in_fp32.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <unordered_set>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace keep_grouped_matmul_test {
namespace {

const std::string name_gmm = "gmm";
const std::string name_gmm2 = "gmm2";
const std::string name_matmul = "matmul";

// Parameter[3,4,64] -> GroupedMatMul(weights[3,128,64]) -> Result   (3D x 3D, no offsets)
std::shared_ptr<ov::Model> getModelGroupedMatMul() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{3, 4, 64});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{3, 128, 64}, {0.1f});
    auto gmm = std::make_shared<ov::op::v17::GroupedMatMul>(data, weights);
    gmm->set_friendly_name(name_gmm);
    return std::make_shared<ov::Model>(ov::OutputVector{gmm}, ov::ParameterVector{data});
}

// Parameter[16,64] -> GroupedMatMul(weights[3,128,64], offsets[3]) -> Result   (2D x 3D with offsets)
std::shared_ptr<ov::Model> getModelGroupedMatMulWithOffsets() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{16, 64});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{3, 128, 64}, {0.1f});
    auto offsets = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {4, 8, 16});
    auto gmm = std::make_shared<ov::op::v17::GroupedMatMul>(data, weights, offsets);
    gmm->set_friendly_name(name_gmm);
    return std::make_shared<ov::Model>(ov::OutputVector{gmm}, ov::ParameterVector{data});
}

// Two independent GroupedMatMul ops sharing the input; both must be marked.
std::shared_ptr<ov::Model> getModelTwoGroupedMatMul() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{3, 4, 64});
    auto w1 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{3, 128, 64}, {0.1f});
    auto w2 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{3, 32, 64}, {0.2f});
    auto gmm = std::make_shared<ov::op::v17::GroupedMatMul>(data, w1);
    gmm->set_friendly_name(name_gmm);
    auto gmm2 = std::make_shared<ov::op::v17::GroupedMatMul>(data, w2);
    gmm2->set_friendly_name(name_gmm2);
    return std::make_shared<ov::Model>(ov::OutputVector{gmm, gmm2}, ov::ParameterVector{data});
}

// Plain MatMul, not GroupedMatMul: the pass must not touch it.
std::shared_ptr<ov::Model> getModelPlainMatMul() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{4, 64});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{64, 128}, {0.1f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(data, weights);
    matmul->set_friendly_name(name_matmul);
    return std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
}

}  // namespace

class KeepGroupedMatMulInFP32Test : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_cpu::KeepGroupedMatMulInFP32>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (HasFatalFailure()) {
            return;
        }
        for (const auto& op : model->get_ops()) {
            EXPECT_EQ(ov::is_conversion_disabled(op, ov::element::f16),
                      expected_marked.count(op->get_friendly_name()) > 0)
                << "Unexpected precision conversion mark on node: " << op->get_friendly_name();
        }
    }

    // Record which friendly names should carry the disable-f16 mark and apply the same marks to
    // model_ref, so the structural comparator sees matching runtime info.
    void expect_marked(const std::unordered_set<std::string>& names) {
        expected_marked = names;
        for (const auto& op : model_ref->get_ops()) {
            if (names.count(op->get_friendly_name())) {
                ov::disable_conversion(op, ov::element::f16);
            }
        }
    }

    std::unordered_set<std::string> expected_marked;
};

TEST_F(KeepGroupedMatMulInFP32Test, GroupedMatMul3Dx3D) {
    model = getModelGroupedMatMul();
    model_ref = getModelGroupedMatMul();
    expect_marked({name_gmm});
}

TEST_F(KeepGroupedMatMulInFP32Test, GroupedMatMul2Dx3DWithOffsets) {
    model = getModelGroupedMatMulWithOffsets();
    model_ref = getModelGroupedMatMulWithOffsets();
    expect_marked({name_gmm});
}

TEST_F(KeepGroupedMatMulInFP32Test, TwoGroupedMatMulBothMarked) {
    model = getModelTwoGroupedMatMul();
    model_ref = getModelTwoGroupedMatMul();
    expect_marked({name_gmm, name_gmm2});
}

TEST_F(KeepGroupedMatMulInFP32Test, PlainMatMul_NoOp) {
    model = getModelPlainMatMul();
    model_ref = getModelPlainMatMul();
    expect_marked({});
}

}  // namespace keep_grouped_matmul_test
