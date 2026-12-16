// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/disable_fp16_comp_ctc_timestamp_head.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/parameter.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_gpu {
namespace {

class DisableFP16CompForCTCTimestampHeadTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<DisableFP16CompForCTCTimestampHead>();
    }

    void build_model(const std::string& name, size_t kernel_size, bool compressed_weights, bool expected) {
        auto data = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 2, -1});
        const auto storage_type = compressed_weights ? element::f16 : element::f32;
        std::shared_ptr<Node> weights = ov::op::v0::Constant::create(storage_type, Shape{2, 2, kernel_size}, {250.f});
        if (compressed_weights) {
            weights = std::make_shared<ov::op::v0::Convert>(weights, element::f32);
        }
        projection = std::make_shared<ov::op::v1::Convolution>(data, weights, Strides{1}, CoordinateDiff{0}, CoordinateDiff{0}, Strides{1});
        projection->set_friendly_name(name);
        auto bias = ov::op::v0::Constant::create(element::f32, Shape{1, 2, 1}, {10.f});
        auto logits = std::make_shared<ov::op::v1::Add>(projection, bias);
        model = std::make_shared<Model>(OutputVector{logits}, ParameterVector{data});
        expected_mark = expected;
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        ASSERT_EQ(ov::is_conversion_disabled(projection, element::f16), expected_mark);
    }

    std::shared_ptr<Node> projection;
    bool expected_mark = false;
};

constexpr auto timestamp_conv = "__module.alignment_head.word_timestamp_head.8/aten::_convolution/Convolution";

TEST_F(DisableFP16CompForCTCTimestampHeadTest, TimestampProjection) {
    build_model(timestamp_conv, 1, false, true);
}

TEST_F(DisableFP16CompForCTCTimestampHeadTest, TimestampProjectionWithCompressedWeights) {
    build_model(timestamp_conv, 1, true, true);
}

TEST_F(DisableFP16CompForCTCTimestampHeadTest, WordBoundaryProjectionNotMarked) {
    build_model("__module.alignment_head.word_boundary_head.classifier/aten::_convolution/Convolution", 1, false, false);
}

TEST_F(DisableFP16CompForCTCTimestampHeadTest, NonPointwiseConvolutionNotMarked) {
    build_model(timestamp_conv, 3, false, false);
}

}  // namespace
}  // namespace ov::intel_gpu
