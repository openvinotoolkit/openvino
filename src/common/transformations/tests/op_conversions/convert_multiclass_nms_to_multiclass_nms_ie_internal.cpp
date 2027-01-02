// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <queue>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiclass_nms.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/multiclass_nms_ie_internal.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/op_conversions/convert_multiclass_nms_to_multiclass_nms_ie.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;

TEST_F(TransformationTestsF, ConvertMulticlassNmsToMulticlassNmsIE) {
    {
        auto boxes = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 1000, 4});
        auto scores = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 1, 1000});

        auto nms = std::make_shared<ov::op::v9::MulticlassNms>(boxes, scores, ov::op::v9::MulticlassNms::Attributes());

        model = std::make_shared<Model>(OutputVector{nms}, ParameterVector{boxes, scores});

        manager.register_pass<ov::pass::ConvertMulticlassNmsToMulticlassNmsIE>();
        manager.register_pass<ov::pass::ConstantFolding>();
    }

    {
        auto boxes = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 1000, 4});
        auto scores = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 1, 1000});
        auto nms = std::make_shared<ov::op::internal::MulticlassNmsIEInternal>(boxes,
                                                                               scores,
                                                                               ov::op::v9::MulticlassNms::Attributes());

        model_ref = std::make_shared<Model>(OutputVector{nms}, ParameterVector{boxes, scores});
    }
}

namespace {
// The pass forces i32 indices in the internal op and converts them back to the original i64 type
std::shared_ptr<Model> make_multiclass_nms_ie_ref(const PartialShape& boxes_shape,
                                                  const PartialShape& scores_shape,
                                                  const std::function<void(const Node&)>& check_internal_nms) {
    auto boxes = std::make_shared<ov::op::v0::Parameter>(element::f32, boxes_shape);
    auto scores = std::make_shared<ov::op::v0::Parameter>(element::f32, scores_shape);
    auto attrs = ov::op::v9::MulticlassNms::Attributes();
    attrs.output_type = element::i32;
    auto nms = std::make_shared<ov::op::internal::MulticlassNmsIEInternal>(boxes, scores, attrs);
    nms->set_friendly_name("nms");
    check_internal_nms(*nms);

    auto selected_indices = std::make_shared<ov::op::v0::Convert>(nms->output(1), element::i64);
    selected_indices->set_friendly_name("nms:1");
    auto selected_num = std::make_shared<ov::op::v0::Convert>(nms->output(2), element::i64);
    selected_num->set_friendly_name("nms:2");
    return std::make_shared<Model>(OutputVector{nms->output(0), selected_indices, selected_num},
                                   ParameterVector{boxes, scores});
}

std::shared_ptr<Model> make_multiclass_nms(const PartialShape& boxes_shape, const PartialShape& scores_shape) {
    auto boxes = std::make_shared<ov::op::v0::Parameter>(element::f32, boxes_shape);
    auto scores = std::make_shared<ov::op::v0::Parameter>(element::f32, scores_shape);
    auto nms = std::make_shared<ov::op::v9::MulticlassNms>(boxes, scores, ov::op::v9::MulticlassNms::Attributes());
    nms->set_friendly_name("nms");
    return std::make_shared<Model>(nms->outputs(), ParameterVector{boxes, scores});
}
}  // namespace

TEST_F(TransformationTestsF, ConvertMulticlassNmsToMulticlassNmsIE_StaticShape) {
    comparator.enable(FunctionsComparator::NAMES);
    model = make_multiclass_nms(Shape{1, 1000, 4}, Shape{1, 1, 1000});
    manager.register_pass<ov::pass::ConvertMulticlassNmsToMulticlassNmsIE>();

    model_ref = make_multiclass_nms_ie_ref(Shape{1, 1000, 4}, Shape{1, 1, 1000}, [](const Node& nms) {
        EXPECT_EQ(nms.get_output_partial_shape(0), (PartialShape{1000, 6}));
        EXPECT_EQ(nms.get_output_partial_shape(1), (PartialShape{1000, 1}));
        EXPECT_EQ(nms.get_output_partial_shape(2), (PartialShape{1}));
    });
}

// Dynamic inputs are converted, and the outputs keep a dynamic number of boxes instead of the upper-bound shape.
TEST_F(TransformationTestsF, ConvertMulticlassNmsToMulticlassNmsIE_DynamicShape) {
    comparator.enable(FunctionsComparator::NAMES);
    model = make_multiclass_nms(PartialShape{DYN, DYN, 4}, PartialShape{DYN, 1, DYN});
    manager.register_pass<ov::pass::ConvertMulticlassNmsToMulticlassNmsIE>();

    model_ref = make_multiclass_nms_ie_ref(PartialShape{DYN, DYN, 4}, PartialShape{DYN, 1, DYN}, [](const Node& nms) {
        for (size_t i = 0; i < nms.get_output_size(); ++i) {
            const auto& out_pshape = nms.get_output_partial_shape(i);
            ASSERT_TRUE(out_pshape.rank().is_static());
            EXPECT_TRUE(out_pshape[0].is_dynamic()) << "output " << i << " is unexpectedly static: " << out_pshape;
        }
    });
}
