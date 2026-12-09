// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/convert_precision.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/bucketize.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/gru_cell.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/logical_xor.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/matrix_nms.hpp"
#include "openvino/op/multiclass_nms.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/non_max_suppression.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/search_sorted.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tensor_iterator.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/unique.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/opsets/opset10_decl.hpp"
#include "openvino/opsets/opset15_decl.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/opsets/opset3_decl.hpp"
#include "openvino/opsets/opset4_decl.hpp"
#include "openvino/opsets/opset5_decl.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/opsets/opset9_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/visualize_tree.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "transformations/common_optimizations/disable_shapeof_constant_folding.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/rt_info/original_precision_attribute.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;
using namespace std;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace op_util = ov::op::util;
template <element::Type_t T>
bool has_type(std::shared_ptr<Model> f) {
    for (auto& node : f->get_ordered_ops()) {
        for (auto& input : node->inputs()) {
            if (input.get_element_type() == element::Type(T)) {
                return true;
            }
        }
        for (auto& output : node->outputs()) {
            if (output.get_element_type() == element::Type(T)) {
                return true;
            }
        }
    }
    return false;
}

TEST(TransformationTests, ConvertPrecision_NMS3) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto boxes = std::make_shared<opset3::Parameter>(element::f16, Shape{1, 1000, 4});
        auto scores = std::make_shared<opset3::Parameter>(element::f16, Shape{1, 1, 1000});
        auto max_output_boxes_per_class = opset3::Constant::create(element::i64, Shape{}, {10});
        auto iou_threshold = opset3::Constant::create(element::f16, Shape{}, {0.75});
        auto score_threshold = opset3::Constant::create(element::f16, Shape{}, {0.7});
        auto nms = std::make_shared<opset3::NonMaxSuppression>(boxes,
                                                               scores,
                                                               max_output_boxes_per_class,
                                                               iou_threshold,
                                                               score_threshold,
                                                               opset3::NonMaxSuppression::BoxEncodingType::CORNER,
                                                               true);

        f = std::make_shared<Model>(OutputVector{nms}, ParameterVector{boxes, scores});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }

    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_NMS4) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto boxes = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 4});
        auto scores = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1, 1000});
        auto max_output_boxes_per_class = opset4::Constant::create(element::i64, Shape{}, {10});
        auto iou_threshold = opset4::Constant::create(element::f16, Shape{}, {0.75});
        auto score_threshold = opset4::Constant::create(element::f16, Shape{}, {0.7});
        auto nms = std::make_shared<opset4::NonMaxSuppression>(boxes,
                                                               scores,
                                                               max_output_boxes_per_class,
                                                               iou_threshold,
                                                               score_threshold,
                                                               opset4::NonMaxSuppression::BoxEncodingType::CORNER,
                                                               true);

        f = std::make_shared<Model>(OutputVector{nms}, ParameterVector{boxes, scores});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_NMS5) {
    std::shared_ptr<Model> f;
    {
        auto boxes = std::make_shared<opset5::Parameter>(element::f32, Shape{1, 1000, 4});
        auto scores = std::make_shared<opset5::Parameter>(element::f32, Shape{1, 1, 1000});
        auto max_output_boxes_per_class = opset5::Constant::create(element::i64, Shape{}, {10});
        auto iou_threshold = opset5::Constant::create(element::f32, Shape{}, {0.75});
        auto score_threshold = opset5::Constant::create(element::f32, Shape{}, {0.7});
        auto nms = std::make_shared<opset5::NonMaxSuppression>(boxes,
                                                               scores,
                                                               max_output_boxes_per_class,
                                                               iou_threshold,
                                                               score_threshold,
                                                               opset5::NonMaxSuppression::BoxEncodingType::CORNER,
                                                               true);

        auto result1 = std::make_shared<opset5::Result>(nms->output(0));
        auto result2 = std::make_shared<opset5::Result>(nms->output(1));
        auto result3 = std::make_shared<opset5::Result>(nms->output(2));
        f = std::make_shared<Model>(ResultVector{result1, result2, result3}, ParameterVector{boxes, scores});
    }

    pass::Manager manager;
    static const precisions_map precisions = {{element::i64, element::i32}, {element::f32, element::f16}};
    manager.register_pass<pass::InitNodeInfo>();
    manager.register_pass<pass::ConvertPrecision>(precisions);
    manager.run_passes(f);
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f32>(f));
}

TEST(TransformationTests, DoubleConvertPrecision_NMS5) {
    std::shared_ptr<Model> f;
    {
        auto boxes = std::make_shared<opset5::Parameter>(element::f32, Shape{1, 1000, 4});
        auto scores = std::make_shared<opset5::Parameter>(element::f32, Shape{1, 1, 1000});
        auto max_output_boxes_per_class = opset5::Constant::create(element::i64, Shape{}, {10});
        auto iou_threshold = opset5::Constant::create(element::f32, Shape{}, {0.75});
        auto score_threshold = opset5::Constant::create(element::f32, Shape{}, {0.7});
        auto nms = std::make_shared<opset5::NonMaxSuppression>(boxes,
                                                               scores,
                                                               max_output_boxes_per_class,
                                                               iou_threshold,
                                                               score_threshold,
                                                               opset5::NonMaxSuppression::BoxEncodingType::CORNER,
                                                               true);

        auto result1 = std::make_shared<opset5::Result>(nms->output(0));
        auto result2 = std::make_shared<opset5::Result>(nms->output(1));
        auto result3 = std::make_shared<opset5::Result>(nms->output(2));
        f = std::make_shared<Model>(ResultVector{result1, result2, result3}, ParameterVector{boxes, scores});
    }

    pass::Manager manager;
    static const precisions_map precisions1 = {{element::f32, element::f16}};
    static const precisions_map precisions2 = {{element::i64, element::i32}};
    manager.register_pass<pass::InitNodeInfo>();
    manager.register_pass<pass::ConvertPrecision>(precisions1);
    manager.register_pass<pass::ConvertPrecision>(precisions2);
    manager.run_passes(f);
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f32>(f));
}

TEST(TransformationTests, DoubleConvertPrecision_NMS9) {
    std::shared_ptr<Model> f;
    {
        auto boxes = std::make_shared<opset9::Parameter>(element::f32, Shape{1, 1000, 4});
        auto scores = std::make_shared<opset9::Parameter>(element::f32, Shape{1, 1, 1000});
        auto max_output_boxes_per_class = opset9::Constant::create(element::i64, Shape{}, {10});
        auto iou_threshold = opset9::Constant::create(element::f32, Shape{}, {0.75});
        auto score_threshold = opset9::Constant::create(element::f32, Shape{}, {0.7});
        auto nms = std::make_shared<opset9::NonMaxSuppression>(boxes,
                                                               scores,
                                                               max_output_boxes_per_class,
                                                               iou_threshold,
                                                               score_threshold,
                                                               opset9::NonMaxSuppression::BoxEncodingType::CORNER,
                                                               true);

        auto result1 = std::make_shared<opset9::Result>(nms->output(0));
        auto result2 = std::make_shared<opset9::Result>(nms->output(1));
        auto result3 = std::make_shared<opset9::Result>(nms->output(2));
        f = std::make_shared<Model>(ResultVector{result1, result2, result3}, ParameterVector{boxes, scores});
    }

    pass::Manager manager;
    static const precisions_map precisions1 = {{element::f32, element::f16}};
    static const precisions_map precisions2 = {{element::i64, element::i32}};
    manager.register_pass<pass::InitNodeInfo>();
    manager.register_pass<pass::ConvertPrecision>(precisions1);
    manager.register_pass<pass::ConvertPrecision>(precisions2);
    manager.run_passes(f);
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f32>(f));
}

TEST(TransformationTests, ConvertPrecision_MatrixNms) {
    std::shared_ptr<Model> f;
    {
        auto boxes = std::make_shared<opset8::Parameter>(element::f16, Shape{1, 1000, 4});
        auto scores = std::make_shared<opset8::Parameter>(element::f16, Shape{1, 1, 1000});
        op::v8::MatrixNms::Attributes attrs;
        attrs.output_type = element::i64;
        auto nms = std::make_shared<opset8::MatrixNms>(boxes, scores, attrs);

        auto result1 = std::make_shared<opset8::Result>(nms->output(0));
        auto result2 = std::make_shared<opset8::Result>(nms->output(1));
        auto result3 = std::make_shared<opset8::Result>(nms->output(2));
        f = std::make_shared<Model>(ResultVector{result1, result2, result3}, ParameterVector{boxes, scores});
    }

    pass::Manager manager;
    static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};
    manager.register_pass<pass::InitNodeInfo>();
    manager.register_pass<pass::ConvertPrecision>(precisions);
    manager.run_passes(f);
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_MulticlassNms) {
    std::shared_ptr<Model> f;
    {
        auto boxes = std::make_shared<opset8::Parameter>(element::f16, Shape{1, 1000, 4});
        auto scores = std::make_shared<opset8::Parameter>(element::f16, Shape{1, 1, 1000});
        op::v8::MulticlassNms::Attributes attrs;
        attrs.output_type = element::i64;
        auto nms = std::make_shared<opset8::MulticlassNms>(boxes, scores, attrs);

        auto result1 = std::make_shared<opset8::Result>(nms->output(0));
        auto result2 = std::make_shared<opset8::Result>(nms->output(1));
        auto result3 = std::make_shared<opset8::Result>(nms->output(2));
        f = std::make_shared<Model>(ResultVector{result1, result2, result3}, ParameterVector{boxes, scores});
    }

    pass::Manager manager;
    static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};
    manager.register_pass<pass::InitNodeInfo>();
    manager.register_pass<pass::ConvertPrecision>(precisions);
    manager.run_passes(f);
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_ShapeOf) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 4});
        auto shape_of = std::make_shared<opset4::ShapeOf>(input);

        f = std::make_shared<Model>(OutputVector{shape_of}, ParameterVector{input});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_Range) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto start = std::make_shared<opset4::Parameter>(element::f16, Shape{});
        auto stop = std::make_shared<opset4::Parameter>(element::f16, Shape{});
        auto shift = std::make_shared<opset4::Parameter>(element::f16, Shape{});
        auto range = std::make_shared<opset4::Range>(start, stop, shift, element::i64);

        f = std::make_shared<Model>(OutputVector{range}, ParameterVector{start, stop, shift});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_Range_i32_to_i64) {
    std::shared_ptr<Model> model;
    {
        auto param = std::make_shared<v0::Parameter>(element::i64, Shape{1});
        auto reduction_axes = v0::Constant::create(element::i32, {1}, {0});
        auto stop = std::make_shared<v1::ReduceMax>(param, reduction_axes);
        auto start = v0::Constant::create(element::i32, Shape{}, {0});
        auto step = v0::Constant::create(element::i32, {}, {1});
        auto range = std::make_shared<v4::Range>(start, stop, step, element::i64);
        auto target_shape = v0::Constant::create(element::i64, {2}, {1, -1});
        auto reshape = std::make_shared<v1::Reshape>(range, target_shape, false);
        auto add_const = v0::Constant::create(element::i64, {1, 1}, {1});
        auto add = std::make_shared<v1::Add>(reshape, add_const);
        auto res = std::make_shared<v0::Result>(add);

        disable_conversion(start, ov::element::f16);
        disable_conversion(reduction_axes, ov::element::f16);
        disable_conversion(stop, ov::element::f16);
        disable_conversion(step, ov::element::f16);
        disable_conversion(range, ov::element::f16);
        disable_conversion(add_const, ov::element::f16);
        disable_conversion(add, ov::element::f16);

        model = std::make_shared<Model>(OutputVector{res}, ParameterVector{param});

        pass::Manager manager;

        const precisions_map precisions = {{element::i64, element::i32}};

        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(model);
    }

    std::shared_ptr<Model> model_ref;
    {
        auto param = std::make_shared<v0::Parameter>(element::i32, Shape{1});
        auto reduction_axes = v0::Constant::create(element::i32, {1}, {0});
        auto stop = std::make_shared<v1::ReduceMax>(param, reduction_axes);
        auto start = v0::Constant::create(element::i32, Shape{}, {0});
        auto step = v0::Constant::create(element::i32, {}, {1});
        auto range = std::make_shared<v4::Range>(start, stop, step, element::i32);
        auto target_shape = v0::Constant::create(element::i32, {2}, {1, -1});
        auto reshape = std::make_shared<v1::Reshape>(range, target_shape, false);
        auto add_const = v0::Constant::create(element::i32, {1, 1}, {1});
        auto add = std::make_shared<v1::Add>(reshape, add_const);
        auto res = std::make_shared<v0::Result>(add);
        model_ref = std::make_shared<Model>(OutputVector{res}, ParameterVector{param});
    }
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

TEST(TransformationTests, ConvertPrecision_ConstantRelu) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input = opset4::Constant::create(element::f16, Shape{1, 1000, 4}, {0});
        auto relu1 = std::make_shared<opset4::Relu>(input);
        auto relu2 = std::make_shared<opset4::Relu>(relu1);

        f = std::make_shared<Model>(OutputVector{relu2}, ParameterVector{});

        pass::Manager manager;

        static const precisions_map precisions = {{element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_Convert) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 4});
        auto convert = std::make_shared<opset4::Convert>(input, element::i64);

        f = std::make_shared<Model>(OutputVector{convert}, ParameterVector{input});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
}

TEST(TransformationTests, ConvertPrecision_Convert_clamp_1) {
    //  Similar to const compression test CompressConstants_compress_to_f16_max_out_of_range_val
    // fp16 out of range should be clamped to [fp16_min, fp16_max]
    std::shared_ptr<Model> model(nullptr), model_ref(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 2});
        auto const_node = opset10::Constant::create(element::f32, Shape{2}, {100000.0f, -100000.0f});
        auto convert = std::make_shared<opset4::Convert>(const_node, element::f16);
        auto add_1 = make_shared<opset10::Add>(input, convert);
        model = std::make_shared<Model>(OutputVector{add_1}, ParameterVector{input});

        pass::Manager manager;
        static const precisions_map precisions = {{element::f32, element::f16}};
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(model);
    }

    {
        auto max_fp16 = static_cast<float>(std::numeric_limits<ov::float16>::max());
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 2});
        auto const_node = opset10::Constant::create(element::f16, Shape{2}, {max_fp16, -max_fp16});
        auto add_1 = make_shared<opset10::Add>(input, const_node);

        model_ref = std::make_shared<Model>(OutputVector{add_1}, ParameterVector{input});
    }
    ASSERT_NO_THROW(check_rt_info(model));
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

TEST(TransformationTests, ConvertPrecision_Convert_clamp_bf16_f16) {
    // fp16 out of range should be clamped to [fp16_min, fp16_max]
    std::shared_ptr<Model> model(nullptr), model_ref(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 3});
        auto const_node = opset10::Constant::create(element::bf16, Shape{3}, {100000.0f, -100000.0f, 10.0f});
        auto convert = std::make_shared<opset4::Convert>(const_node, element::f16);
        auto add_1 = make_shared<opset10::Add>(input, convert);
        model = std::make_shared<Model>(OutputVector{add_1}, ParameterVector{input});

        pass::Manager manager;
        static const precisions_map precisions = {{element::bf16, element::f16}};
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(model);
    }

    {
        auto max_fp16 = static_cast<float>(std::numeric_limits<ov::float16>::max());
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 3});
        auto const_node = opset10::Constant::create(element::f16, Shape{3}, {max_fp16, -max_fp16, 10.0f});
        auto add_1 = make_shared<opset10::Add>(input, const_node);

        model_ref = std::make_shared<Model>(OutputVector{add_1}, ParameterVector{input});
    }
    ASSERT_NO_THROW(check_rt_info(model));
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
TEST(TransformationTests, ConvertPrecision_Convert_clamp_2) {
#else
// Ticket: CVS-122397
TEST(TransformationTests, DISABLED_ConvertPrecision_Convert_clamp_2) {
#endif
    //  Similar to const compression test CompressConstants_compress_to_f16_max_out_of_range_val
    // fp16 out of range should be clamped to [fp16_min, fp16_max]
    std::shared_ptr<Model> model(nullptr), model_ref(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f32, Shape{1, 1000, 2});
        auto const_node_1 = opset10::Constant::create(element::i32, Shape{2}, {100000, -100000});
        auto convert_f32 = std::make_shared<opset4::Convert>(const_node_1, element::f32);
        auto const_node_2 = opset10::Constant::create(element::f32, Shape{1}, {1.0f});

        auto add_1 = make_shared<opset10::Add>(convert_f32, const_node_2);
        auto add_2 = make_shared<opset10::Add>(input, add_1);
        model = std::make_shared<Model>(OutputVector{add_2}, ParameterVector{input});

        pass::Manager manager;
        static const precisions_map precisions = {{element::f32, element::f16}};
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.register_pass<pass::ConstantFolding>();
        manager.run_passes(model);
    }

    {
        auto max_fp16 = static_cast<float>(std::numeric_limits<ov::float16>::max());
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 2});
        auto const_node = opset10::Constant::create(element::f16, Shape{2}, {max_fp16, -max_fp16});
        auto add_1 = make_shared<opset10::Add>(input, const_node);

        model_ref = std::make_shared<Model>(OutputVector{add_1}, ParameterVector{input});
    }

    ASSERT_NO_THROW(check_rt_info(model));
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
TEST(TransformationTests, ConvertPrecision_Convert_clamp_int32) {
#else
// Ticket: CVS-122397
TEST(TransformationTests, DISABLED_ConvertPrecision_Convert_clamp_int32) {
#endif
    // int32 values will be converted to float16, but during CF evaluate is calculated in float32
    // const_1[i32] -> convert_to_f16[f16] -> some_foldable_op[f16] -> ...
    // cont_1_converted_to_f16[f16] -> some_foldable_op[f16] -> ...
    // but during CF the subgraph above is evaluated in f32 and then again is cast to f16.
    // therefore we should ensure that clamp still takes place if in intermediate calculation overflow happens

    std::shared_ptr<Model> model(nullptr), model_ref(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f32, Shape{1, 1000, 2});
        auto const_node_1 = opset10::Constant::create(element::i32, Shape{2}, {100000, -100000});
        auto convert_f32 = std::make_shared<opset4::Convert>(const_node_1, element::f32);
        auto const_node_2 = opset10::Constant::create(element::f32, Shape{1}, {1.0f});

        auto add_1 = make_shared<opset10::Add>(convert_f32, const_node_2);
        auto add_2 = make_shared<opset10::Add>(input, add_1);
        model = std::make_shared<Model>(OutputVector{add_2}, ParameterVector{input});

        pass::Manager manager;
        static const precisions_map precisions = {{element::f32, element::f16}};
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.register_pass<pass::ConstantFolding>();
        manager.run_passes(model);
    }

    {
        auto max_fp16 = static_cast<float>(std::numeric_limits<ov::float16>::max());
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 2});
        auto const_node = opset10::Constant::create(element::f16, Shape{2}, {max_fp16, -max_fp16});
        auto add_1 = make_shared<opset10::Add>(input, const_node);

        model_ref = std::make_shared<Model>(OutputVector{add_1}, ParameterVector{input});
    }

    ASSERT_NO_THROW(check_rt_info(model));
    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

TEST(TransformationTests, ConvertPrecision_ConvertElimination) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1000, 4});
        auto relu = std::make_shared<opset4::Relu>(input);
        auto convert = std::make_shared<opset4::Convert>(relu, element::f32);

        f = std::make_shared<Model>(OutputVector{convert}, ParameterVector{input});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f16, element::f32}});
        manager.run_passes(f);
        ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    }

    {
        auto input = std::make_shared<opset4::Parameter>(element::f32, Shape{1, 1000, 4});
        auto relu = std::make_shared<opset4::Relu>(input);

        f_ref = std::make_shared<Model>(OutputVector{relu}, ParameterVector{input});
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    auto res = compare_functions(f, f_ref);
    ASSERT_TRUE(res.first) << res.second;
}

TEST(TransformationTests, ConvertPrecision_TopK) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input = std::make_shared<opset3::Parameter>(element::f16, Shape{15, 20, 3});
        auto k = opset3::Constant::create(element::i64, Shape{}, {10});
        auto topk = std::make_shared<opset3::TopK>(input, k, 1, "min", "value", element::i64);

        f = std::make_shared<Model>(OutputVector{topk->output(0), topk->output(1)}, ParameterVector{input});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
}

TEST(TransformationTests, ConvertPrecision_Unique10) {
    std::shared_ptr<Model> model(nullptr);
    {
        auto input = std::make_shared<opset10::Parameter>(element::f16, Shape{15, 20, 3});
        auto unique = std::make_shared<opset10::Unique>(input);

        model = std::make_shared<Model>(unique->outputs(), ParameterVector{input});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<ov::pass::ConvertPrecision>(precisions);
        manager.run_passes(model);
    }
    OV_ASSERT_NO_THROW(check_rt_info(model));
    ASSERT_EQ(model->outputs().size(), 4);
    EXPECT_EQ(model->outputs()[0].get_element_type(), element::f32);
    EXPECT_EQ(model->outputs()[1].get_element_type(), element::i32);
    EXPECT_EQ(model->outputs()[2].get_element_type(), element::i32);
    EXPECT_EQ(model->outputs()[3].get_element_type(), element::i32);

    EXPECT_EQ(model->get_results().size(), 4);

    EXPECT_FALSE(has_type<element::Type_t::f16>(model));
    EXPECT_FALSE(has_type<element::Type_t::i64>(model));
}

TEST(TransformationTests, ConvertPrecision_NonZero) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto non_zero = std::make_shared<opset4::NonZero>(input, element::i64);

        f = std::make_shared<Model>(OutputVector{non_zero}, ParameterVector{input});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
}

TEST(TransformationTests, ConvertPrecision_Bucketize) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input = std::make_shared<opset4::Parameter>(element::f16, Shape{20});
        auto k = opset4::Constant::create(element::i64, Shape{1}, {10});
        auto b = std::make_shared<opset4::Bucketize>(input, k);

        f = std::make_shared<Model>(OutputVector{b}, ParameterVector{input});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
}

TEST(TransformationTests, ConvertPrecision_Roundings) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto max_int64 = std::numeric_limits<int64_t>::max();
        auto max_int32 = std::numeric_limits<int32_t>::max();

        auto input = std::make_shared<opset1::Parameter>(element::f16, Shape{5, 5, 5, 5});
        auto begin = opset1::Constant::create(element::i64, Shape{4}, {0, 0, 0, 0});
        auto end = opset1::Constant::create(element::i64, Shape{4}, {max_int64, max_int64, max_int64, max_int64});
        auto stride = opset1::Constant::create(element::i64, Shape{4}, {1});

        std::vector<int64_t> begin_mask = {0, 0, 0, 0};
        std::vector<int64_t> end_mask = {0, 0, 0, 0};

        auto ss = std::make_shared<opset1::StridedSlice>(input, begin, end, stride, begin_mask, end_mask);

        f = std::make_shared<Model>(OutputVector{ss}, ParameterVector{input});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);

        auto casted_end = ov::as_type_ptr<opset1::Constant>(ss->input_value(2).get_node_shared_ptr());
        ASSERT_TRUE(casted_end != nullptr);
        ASSERT_EQ(casted_end->get_element_type(), element::i32);
        ASSERT_EQ(casted_end->cast_vector<int32_t>(),
                  std::vector<int32_t>({max_int32, max_int32, max_int32, max_int32}));
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
}

TEST(TransformationTests, ConvertPrecision_TIBody) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    {
        auto X = std::make_shared<opset4::Parameter>(element::f16, Shape{2, 1, 16});
        auto Y = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 128});

        auto Xi = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 1, 16});
        auto Yi = std::make_shared<opset4::Parameter>(element::f16, Shape{1, 128});

        // Body
        auto axis = opset4::Constant::create(element::i64, Shape{}, {0});
        auto squeeze = std::make_shared<opset4::Squeeze>(Xi, axis);

        auto w_val = std::vector<float>(384 * 16, 0);
        auto r_val = std::vector<float>(384 * 128, 0);
        auto b_val = std::vector<float>(384, 0);
        auto W = opset4::Constant::create(element::f16, Shape{384, 16}, w_val);
        auto R = opset4::Constant::create(element::f16, Shape{384, 128}, r_val);
        auto B = opset4::Constant::create(element::f16, Shape{384}, b_val);

        auto gru_cell = std::make_shared<opset4::GRUCell>(squeeze, Yi, W, R, B, 128);
        auto res_1 = std::make_shared<opset4::Result>(gru_cell);
        auto unsqueeze = std::make_shared<opset4::Unsqueeze>(gru_cell, axis);
        auto res_2 = std::make_shared<opset4::Result>(unsqueeze);
        auto body = std::make_shared<Model>(OutputVector{res_1, res_2}, ParameterVector{Xi, Yi});

        auto tensor_iterator = std::make_shared<opset4::TensorIterator>();
        tensor_iterator->set_body(body);

        tensor_iterator->set_sliced_input(Xi, X, 0, 1, 1, -1, 0);
        tensor_iterator->set_merged_input(Yi, Y, res_1);

        auto out0 = tensor_iterator->get_iter_value(res_1, -1);
        auto out1 = tensor_iterator->get_concatenated_slices(res_2, 0, 1, 1, -1, 0);

        auto res_ti_1 = std::make_shared<opset4::Result>(tensor_iterator->output(1));
        // auto res_ti_2 = std::make_shared<opset4::Result>(tensor_iterator->output(0));
        f = std::make_shared<Model>(OutputVector{res_ti_1}, ParameterVector{X, Y});

        pass::Manager manager;

        static const precisions_map precisions = {{element::i64, element::i32}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);

        OV_ASSERT_NO_THROW(check_rt_info(f));
        ASSERT_FALSE(has_type<element::Type_t::f16>(f));
        ASSERT_FALSE(has_type<element::Type_t::i64>(f));
        ASSERT_FALSE(has_type<element::Type_t::f16>(tensor_iterator->get_body()));
        ASSERT_FALSE(has_type<element::Type_t::i64>(tensor_iterator->get_body()));
    }
}

TEST(TransformationTests, ConvertPrecision_Equal) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::Equal>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;

        static const precisions_map precisions = {{element::boolean, element::u8}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_NotEqual) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::NotEqual>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;

        static const precisions_map precisions = {{element::boolean, element::u8}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_Greater) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::Greater>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;

        static const precisions_map precisions = {{element::boolean, element::u8}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_GreaterEqual) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::GreaterEqual>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;

        static const precisions_map precisions = {{element::boolean, element::u8}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_Less) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::Less>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;

        static const precisions_map precisions = {{element::boolean, element::u8}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_LessEqual) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::f16, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LessEqual>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;

        static const precisions_map precisions = {{element::boolean, element::u8}, {element::f16, element::f32}};

        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions);
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_LogicalAnd) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LogicalAnd>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::boolean, element::u8}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_LogicalOr) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LogicalOr>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::boolean, element::u8}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_LogicalXor) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto input2 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LogicalXor>(input1, input2);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1, input2});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::boolean, element::u8}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_LogicalNot) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LogicalNot>(input1);

        f = std::make_shared<Model>(OutputVector{node}, ParameterVector{input1});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::boolean, element::u8}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));

    std::shared_ptr<ov::op::TypeRelaxedBase> tr;
    for (const auto& node : f->get_ordered_ops())
        if (auto op = std::dynamic_pointer_cast<ov::op::TypeRelaxedBase>(node))
            tr = op;
    ASSERT_TRUE(tr != nullptr);
    ASSERT_EQ(tr->get_origin_input_type(0), element::boolean);
    ASSERT_EQ(tr->get_origin_input_type(1), element::dynamic);
}

TEST(TransformationTests, ConvertPrecision_Select) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LogicalNot>(input1);
        auto select = std::make_shared<opset4::Select>(node, input1, input1);

        f = std::make_shared<Model>(OutputVector{select}, ParameterVector{input1});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::boolean, element::u8}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_TRUE(has_type<element::Type_t::u8>(f));
}

TEST(TransformationTests, ConvertPrecision_Select_Relaxed) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LogicalNot>(input1);
        auto select = std::make_shared<opset4::Select>(node, input1, input1);

        f = std::make_shared<Model>(OutputVector{select}, ParameterVector{input1});

        // Explicitly setting the element type of a node to a different one to
        // test the appearance of TypeRelaxed within Select
        node->set_output_type(0, ov::element::u8, node->get_output_partial_shape(0));

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::u8, element::boolean}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::u8>(f));
    ASSERT_TRUE(has_type<element::Type_t::boolean>(f));
    int counter = 0;
    for (const auto& node : f->get_ordered_ops())
        if (std::dynamic_pointer_cast<ov::op::TypeRelaxedBase>(node))
            ++counter;
    ASSERT_EQ(counter, 1);
}

TEST(TransformationTests, ConvertPrecision_TypeRelaxedWithSelect) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto node = std::make_shared<opset4::LogicalNot>(input1);
        auto select = std::make_shared<opset4::Select>(node, input1, input1);

        f = std::make_shared<Model>(OutputVector{select}, ParameterVector{input1});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::boolean, element::i32}});
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::i32, element::i64}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
    ASSERT_FALSE(has_type<element::Type_t::i32>(f));
    ASSERT_TRUE(has_type<element::Type_t::i64>(f));
}

TEST(TransformationTests, ConvertPrecision_TypeRelaxed) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto input1 = std::make_shared<opset4::Parameter>(element::boolean, Shape{15, 20, 3});
        auto select = std::make_shared<opset4::Select>(input1, input1, input1);
        auto type_relaxed = std::make_shared<op::TypeRelaxed<opset4::Select>>(*select,
                                                                              element::TypeVector{},
                                                                              element::TypeVector{element::i64});

        f = std::make_shared<Model>(OutputVector{type_relaxed}, ParameterVector{input1});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::boolean, element::i32}});
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::i32, element::i64}});
        manager.run_passes(f);

        OV_ASSERT_NO_THROW(check_rt_info(f));
        ASSERT_FALSE(has_type<element::Type_t::boolean>(f));
        ASSERT_FALSE(has_type<element::Type_t::i32>(f));
        ASSERT_TRUE(has_type<element::Type_t::i64>(f));
    }
}

TEST(TransformationTests, ConvertPrecision_SearchSorted) {
    std::shared_ptr<Model> f(nullptr);
    {
        auto search_sorted_input = opset15::Constant::create(ov::element::i64, {5}, {1, 2, 3, 4, 5});
        auto indices = std::make_shared<opset15::Parameter>(ov::element::i64, Shape{3});
        auto search_sorted = std::make_shared<opset15::SearchSorted>(search_sorted_input, indices);

        auto less_input = opset15::Constant::create(ov::element::i64, {3}, {4, 5, 6});
        auto less = std::make_shared<opset15::Less>(search_sorted, less_input);

        f = std::make_shared<Model>(OutputVector{less}, ParameterVector{indices});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::i64, element::i32}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::i64>(f));
    ASSERT_TRUE(has_type<element::Type_t::i32>(f));
}

TEST(TransformationTests, ConvertPrecision_Variables) {
    std::shared_ptr<Model> f(nullptr);
    {
        Shape shape{1, 10, 2};
        auto inp = std::make_shared<opset4::Parameter>(element::f16, shape);
        auto m_i = std::make_shared<opset4::Constant>(element::f16, shape, 1);
        auto m_r = std::make_shared<opset4::ReadValue>(m_i, "ID");
        auto sum = std::make_shared<opset4::Add>(inp, m_r);
        auto m_w = std::make_shared<opset4::Assign>(sum, "ID");
        auto mul = std::make_shared<opset4::Multiply>(inp, sum);

        mul->add_control_dependency(m_w);

        f = std::make_shared<Model>(OutputVector{mul}, ParameterVector{inp});

        pass::Manager manager;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f16, element::f32}});
        manager.run_passes(f);
    }
    OV_ASSERT_NO_THROW(check_rt_info(f));
    ASSERT_FALSE(has_type<element::Type_t::f16>(f));
}

TEST(TransformationTests, ConvertPrecision_skip_precision_sensitive) {
    std::shared_ptr<Model> model(nullptr);
    std::shared_ptr<opset10::Interpolate> interpolate(nullptr);
    {
        auto input = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 720, 1280});
        auto sizes = opset10::Constant::create(element::i64, Shape{4}, {1, 3, 288, 512});
        auto scales = opset10::Constant::create(element::f32, Shape{4}, {1.0f, 1.0f, 0.4f, 0.4f});
        opset10::Interpolate::InterpolateAttrs attrs;

        attrs.mode = opset10::Interpolate::InterpolateMode::LINEAR_ONNX;
        attrs.shape_calculation_mode = opset10::Interpolate::ShapeCalcMode::SCALES;
        attrs.nearest_mode = opset10::Interpolate::NearestMode::FLOOR;
        attrs.pads_begin = std::vector<size_t>{0};
        attrs.pads_end = std::vector<size_t>{0};
        attrs.antialias = false;
        attrs.coordinate_transformation_mode = opset10::Interpolate::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
        attrs.cube_coeff = -0.75f;

        interpolate = std::make_shared<opset10::Interpolate>(input, sizes, scales, attrs);
        model = std::make_shared<Model>(OutputVector{interpolate}, ParameterVector{input});

        pass::Manager manager;
        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }
    OV_ASSERT_NO_THROW(check_rt_info(model));
    ASSERT_TRUE(has_type<element::Type_t::f32>(model));
    ASSERT_TRUE(interpolate->input_value(2).get_element_type() == element::Type_t::f32);
}

TEST(TransformationTests, ConvertPrecision_without_keep_precision_sensitive_in_fp32) {
    // with keep_precision_sensitive_in_fp32 = false all nodes should be converted to f16 even they are marked
    std::shared_ptr<Model> model(nullptr);
    std::shared_ptr<opset10::Interpolate> interpolate(nullptr);
    {
        auto input = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 720, 1280});
        auto sizes = opset10::Constant::create(element::i64, Shape{4}, {1, 3, 288, 512});
        auto scales = opset10::Constant::create(element::f32, Shape{4}, {1.0f, 1.0f, 0.4f, 0.4f});
        opset10::Interpolate::InterpolateAttrs attrs;

        attrs.mode = opset10::Interpolate::InterpolateMode::LINEAR_ONNX;
        attrs.shape_calculation_mode = opset10::Interpolate::ShapeCalcMode::SCALES;
        attrs.nearest_mode = opset10::Interpolate::NearestMode::FLOOR;
        attrs.pads_begin = std::vector<size_t>{0};
        attrs.pads_end = std::vector<size_t>{0};
        attrs.antialias = false;
        attrs.coordinate_transformation_mode = opset10::Interpolate::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
        attrs.cube_coeff = -0.75f;

        interpolate = std::make_shared<opset10::Interpolate>(input, sizes, scales, attrs);
        model = std::make_shared<Model>(OutputVector{interpolate}, ParameterVector{input});
        pass::Manager manager;
        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }
    OV_ASSERT_NO_THROW(check_rt_info(model));
    ASSERT_FALSE(has_type<element::Type_t::f32>(model));
    ASSERT_TRUE(interpolate->input_value(2).get_element_type() == element::Type_t::f16);
}

TEST(TransformationTests, ConvertPrecision_check_marking_does_not_leak_in_trivial_case) {
    std::shared_ptr<Model> model(nullptr), model_ref(nullptr);
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 720, 1280});
        auto input_2 = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 720, 1280});
        auto new_shape = std::make_shared<opset10::ShapeOf>(input_2);
        auto reshape = std::make_shared<opset10::Reshape>(input_1, new_shape, false);
        model = std::make_shared<Model>(OutputVector{reshape}, ParameterVector{input_1, input_2});

        pass::Manager manager;
        manager.register_pass<pass::DisableShapeOfConstantFolding>();

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 720, 1280});
        auto input_2 = std::make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 720, 1280});
        auto new_shape = std::make_shared<opset10::ShapeOf>(input_2);
        auto reshape = std::make_shared<opset10::Reshape>(input_1, new_shape, false);

        model_ref = std::make_shared<Model>(OutputVector{reshape}, ParameterVector{input_1, input_2});
    }

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

TEST(TransformationTests, ConvertPrecision_whole_shape_subgraph_is_marked_1) {
    std::shared_ptr<Model> model(nullptr), model_ref(nullptr);
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f32, Shape{360, 640});
        auto input_2 = std::make_shared<opset10::Parameter>(element::f32, Shape{720, 1280});
        auto shapeof = std::make_shared<opset10::ShapeOf>(input_2);

        auto convert_to_float = std::make_shared<opset10::Convert>(shapeof, element::f32);
        auto const_denominator = opset10::Constant::create(element::f32, Shape{}, {2.0f});
        auto div = std::make_shared<opset10::Divide>(convert_to_float, const_denominator);
        auto new_shape = std::make_shared<opset10::Convert>(div, element::i64);

        auto reshape = std::make_shared<opset10::Reshape>(input_1, new_shape, false);
        model = std::make_shared<Model>(OutputVector{reshape}, ParameterVector{input_1, input_2});

        pass::Manager manager;
        manager.register_pass<pass::DisableShapeOfConstantFolding>();

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f16, Shape{360, 640});
        auto input_2 = std::make_shared<opset10::Parameter>(element::f16, Shape{720, 1280});
        auto shapeof_1 = std::make_shared<opset10::ShapeOf>(input_2);

        auto convert_to_float = std::make_shared<opset10::Convert>(shapeof_1, element::f32);
        auto const_denominator = opset10::Constant::create(element::f32, Shape{}, {2.0f});
        auto div = std::make_shared<opset10::Divide>(convert_to_float, const_denominator);
        auto new_shape = std::make_shared<opset10::Convert>(div, element::i64);

        auto reshape = std::make_shared<opset10::Reshape>(input_1, new_shape, false);
        model_ref = std::make_shared<Model>(OutputVector{reshape}, ParameterVector{input_1, input_2});
    }

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

TEST(TransformationTests, ConvertPrecision_whole_shape_subgraph_is_marked_2) {
    std::shared_ptr<Model> model(nullptr), model_ref(nullptr);
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 1, 720, 1280});
        auto shapeof_1 = std::make_shared<opset10::ShapeOf>(input_1);
        auto indices = opset10::Constant::create(element::i64, Shape{1}, {3});
        auto gather_axis = opset10::Constant::create(element::i64, Shape{}, {0});
        auto gather_1 = std::make_shared<opset10::Gather>(shapeof_1, indices, gather_axis);

        auto convert_to_float = std::make_shared<opset10::Convert>(gather_1, element::f32);
        auto const_denominator = opset10::Constant::create(element::f32, Shape{}, {2.0f});
        auto div = std::make_shared<opset10::Divide>(convert_to_float, const_denominator);
        auto new_dim_size = std::make_shared<opset10::Convert>(div, element::i64);

        auto const_ends = opset10::Constant::create(element::i64, Shape{3}, {-1, -1, -1});
        auto concat_with_ends = std::make_shared<opset10::Concat>(OutputVector{const_ends, new_dim_size}, 0);  // scales

        auto begin = opset10::Constant::create(element::i64, Shape{4}, {0, 0, 0, 0});
        std::vector<int64_t> begin_mask = {0, 0, 0, 0};
        std::vector<int64_t> end_mask = {0, 0, 0, 0};
        auto slice = std::make_shared<opset10::StridedSlice>(input_1, begin, concat_with_ends, begin_mask, end_mask);
        auto result = std::make_shared<opset10::Result>(slice);
        model = std::make_shared<Model>(OutputVector{result}, ParameterVector{input_1});

        pass::Manager manager;
        manager.register_pass<pass::DisableShapeOfConstantFolding>();

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f16, Shape{1, 1, 720, 1280});
        auto shapeof_1 = std::make_shared<opset10::ShapeOf>(input_1);
        auto indices = opset10::Constant::create(element::i64, Shape{1}, {3});
        auto gather_axis = opset10::Constant::create(element::i64, Shape{}, {0});
        auto gather_1 = std::make_shared<opset10::Gather>(shapeof_1, indices, gather_axis);

        auto convert_to_float = std::make_shared<opset10::Convert>(gather_1, element::f32);
        auto const_denominator = opset10::Constant::create(element::f32, Shape{}, {2.0f});
        auto div = std::make_shared<opset10::Divide>(convert_to_float, const_denominator);
        auto new_dim_size = std::make_shared<opset10::Convert>(div, element::i64);

        auto const_ends = opset10::Constant::create(element::i64, Shape{3}, {-1, -1, -1});
        auto concat_with_ends = std::make_shared<opset10::Concat>(OutputVector{const_ends, new_dim_size}, 0);  // scales

        auto begin = opset10::Constant::create(element::i64, Shape{4}, {0, 0, 0, 0});
        std::vector<int64_t> begin_mask = {0, 0, 0, 0};
        std::vector<int64_t> end_mask = {0, 0, 0, 0};
        auto slice = std::make_shared<opset10::StridedSlice>(input_1, begin, concat_with_ends, begin_mask, end_mask);
        auto result = std::make_shared<opset10::Result>(slice);
        model_ref = std::make_shared<Model>(OutputVector{result}, ParameterVector{input_1});
    }

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

TEST(TransformationTests, ConvertPrecision_whole_shape_subgraph_is_marked_3) {
    std::shared_ptr<Model> model(nullptr);
    std::shared_ptr<Model> model_ref(nullptr);
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 720, 1280});
        auto input_2 = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 720, 1280});
        auto shapeof_1 = std::make_shared<opset10::ShapeOf>(input_1);
        auto shapeof_2 = std::make_shared<opset10::ShapeOf>(input_2);

        auto const_1 = opset10::Constant::create(element::i64, Shape{2}, {2, 3});
        auto axis_const = opset10::Constant::create(element::i64, Shape{}, {0});
        auto gather_1 = std::make_shared<opset10::Gather>(shapeof_2, const_1, axis_const);
        auto convert_1 = std::make_shared<opset10::Convert>(shapeof_1, element::f32);

        auto convert_2 = std::make_shared<opset10::Convert>(gather_1, element::f32);
        auto const_2 = opset10::Constant::create(element::f32, Shape{2}, {512, 512});
        auto div_1 = std::make_shared<opset10::Divide>(const_2, convert_2);
        auto const_3 = opset10::Constant::create(element::f32, Shape{2}, {1, 1});
        auto concat = std::make_shared<opset10::Concat>(OutputVector{const_3, div_1}, 0);  // scales

        auto mul_1 = std::make_shared<opset10::Multiply>(convert_1, concat);
        auto convert_3 = std::make_shared<opset10::Convert>(mul_1, element::i64);  // sizes

        opset10::Interpolate::InterpolateAttrs attrs;
        attrs.mode = opset10::Interpolate::InterpolateMode::LINEAR_ONNX;
        attrs.shape_calculation_mode = opset10::Interpolate::ShapeCalcMode::SIZES;
        attrs.nearest_mode = opset10::Interpolate::NearestMode::FLOOR;
        attrs.pads_begin = std::vector<size_t>{0};
        attrs.pads_end = std::vector<size_t>{0};
        attrs.antialias = false;
        attrs.coordinate_transformation_mode = opset10::Interpolate::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
        attrs.cube_coeff = -0.75f;

        auto interpolate = std::make_shared<opset10::Interpolate>(input_1, convert_3, concat, attrs);

        auto const_4 = opset10::Constant::create(element::f32, Shape{}, {0.1f});
        auto add_1 = std::make_shared<opset10::Add>(input_1, const_4);
        auto result_1 = std::make_shared<opset10::Result>(add_1);
        auto result_2 = std::make_shared<opset10::Result>(interpolate);
        model = std::make_shared<Model>(OutputVector{result_1, result_2}, ParameterVector{input_1, input_2});

        pass::Manager manager;
        manager.register_pass<pass::DisableShapeOfConstantFolding>();

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 720, 1280});
        auto input_2 = std::make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 720, 1280});
        auto shapeof_1 = std::make_shared<opset10::ShapeOf>(input_1);
        auto shapeof_2 = std::make_shared<opset10::ShapeOf>(input_2);

        auto const_1 = opset10::Constant::create(element::i64, Shape{2}, {2, 3});
        auto axis_const = opset10::Constant::create(element::i64, Shape{}, {0});
        auto gather_1 = std::make_shared<opset10::Gather>(shapeof_2, const_1, axis_const);
        auto convert_1 = std::make_shared<opset10::Convert>(shapeof_1, element::f32);

        auto convert_2 = std::make_shared<opset10::Convert>(gather_1, element::f32);
        auto const_2 = opset10::Constant::create(element::f32, Shape{2}, {512, 512});
        auto div_1 = std::make_shared<opset10::Divide>(const_2, convert_2);
        auto const_3 = opset10::Constant::create(element::f32, Shape{2}, {1, 1});
        auto concat = std::make_shared<opset10::Concat>(OutputVector{const_3, div_1}, 0);  // scales

        auto mul_1 = std::make_shared<opset10::Multiply>(convert_1, concat);
        auto convert_3 = std::make_shared<opset10::Convert>(mul_1, element::i64);  // sizes

        opset10::Interpolate::InterpolateAttrs attrs;
        attrs.mode = opset10::Interpolate::InterpolateMode::LINEAR_ONNX;
        attrs.shape_calculation_mode = opset10::Interpolate::ShapeCalcMode::SIZES;
        attrs.nearest_mode = opset10::Interpolate::NearestMode::FLOOR;
        attrs.pads_begin = std::vector<size_t>{0};
        attrs.pads_end = std::vector<size_t>{0};
        attrs.antialias = false;
        attrs.coordinate_transformation_mode = opset10::Interpolate::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
        attrs.cube_coeff = -0.75f;

        auto interpolate = std::make_shared<opset10::Interpolate>(input_1, convert_3, concat, attrs);

        auto const_4 = opset10::Constant::create(element::f16, Shape{}, {0.1f});
        auto add_1 = std::make_shared<opset10::Add>(input_1, const_4);
        auto result_1 = std::make_shared<opset10::Result>(add_1);
        auto result_2 = std::make_shared<opset10::Result>(interpolate);
        model_ref = std::make_shared<Model>(OutputVector{result_1, result_2}, ParameterVector{input_1, input_2});
    }

    const auto fc = FunctionsComparator::with_default()
                        .enable(FunctionsComparator::PRECISIONS)
                        .enable(FunctionsComparator::CONST_VALUES)
                        .enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    const auto res = fc.compare(model, model_ref);
    ASSERT_TRUE(res.valid) << res.message;
}

TEST(TransformationTests, ConvertCompressedToMixedPrecission_do_not_keep_in_fp32) {
    // negative test: check that without keeping sensitive nodes in FP32 the whole Model is converted to f16
    // including ShapeOf subgraph and we get wrong output shape [1, 3, 287, 511] instead of correct one [1, 3, 288, 512]
    std::shared_ptr<Model> model(nullptr);
    std::shared_ptr<opset10::Interpolate> interpolate(nullptr);
    {
        auto input = std::make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 720, 1280});
        auto sizes = opset10::Constant::create(element::i64, Shape{4}, {1, 3, 288, 512});
        auto scales_const = opset10::Constant::create(element::f32, Shape{4}, {1.0f, 1.0f, 0.4f, 0.4f});

        opset10::Interpolate::InterpolateAttrs attrs;
        attrs.mode = opset10::Interpolate::InterpolateMode::LINEAR_ONNX;
        attrs.shape_calculation_mode = opset10::Interpolate::ShapeCalcMode::SCALES;
        attrs.nearest_mode = opset10::Interpolate::NearestMode::FLOOR;
        attrs.pads_begin = std::vector<size_t>{0};
        attrs.pads_end = std::vector<size_t>{0};
        attrs.antialias = false;
        attrs.coordinate_transformation_mode = opset10::Interpolate::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
        attrs.cube_coeff = -0.75f;

        interpolate = std::make_shared<opset10::Interpolate>(input, sizes, scales_const, attrs);
        model = std::make_shared<Model>(OutputVector{interpolate}, ParameterVector{input});

        pass::Manager manager;
        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;  // didn't keep in FP32 intentionally
        manager.register_pass<pass::InitNodeInfo>();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }
    OV_ASSERT_NO_THROW(check_rt_info(model));
    ASSERT_FALSE(has_type<element::Type_t::f32>(model));
    ASSERT_TRUE(interpolate->input_value(2).get_element_type() == element::Type_t::f16);
    ASSERT_TRUE(interpolate->output(0).get_partial_shape() == PartialShape({1, 3, 287, 511}));
}

template <typename From, typename To>
void constant_convert_test(element::Type type_from,
                           element::Type type_to,
                           const std::vector<From>& value,
                           const std::vector<To>& expected) {
    std::shared_ptr<Model> f(nullptr);
    std::string expected_friendly_name;
    size_t size = value.size() * sizeof(From) * 8 / type_from.bitwidth();
    {
        auto c = std::make_shared<opset4::Constant>(type_from, Shape{size}, value.data());
        expected_friendly_name = c->get_friendly_name();
        f = std::make_shared<Model>(OutputVector{c}, ParameterVector{});

        pass::Manager manager;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{type_from, type_to}});
        manager.run_passes(f);
    }
    auto ops = f->get_ordered_ops();
    auto c = ov::as_type_ptr<opset4::Constant>(ops[0]);
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->get_friendly_name(), expected_friendly_name);
    std::vector<To> actual;
    try {
        actual = c->cast_vector<To>();
    } catch (...) {
        size_t dst_size = (type_to.bitwidth() * size + 7) / 8;
        actual.assign(c->get_data_ptr<uint8_t>(), c->get_data_ptr<uint8_t>() + dst_size);
    }
    ASSERT_TRUE(actual.size() >= expected.size());
    for (size_t i = 0; i < expected.size(); i++) {
        EXPECT_EQ(expected[i], actual[i]) << "Elements with index " << i << " are not equal.";
    }
}

template <typename From, typename To>
void constant_convert_test(element::Type_t type_from, element::Type_t type_to, From value, To expected) {
    std::shared_ptr<Model> f(nullptr);
    std::string expected_friendly_name;
    {
        auto c = std::make_shared<opset4::Constant>(type_from, Shape{}, &value);
        expected_friendly_name = c->get_friendly_name();
        f = std::make_shared<Model>(OutputVector{c}, ParameterVector{});

        pass::Manager manager;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{type_from, type_to}});
        manager.run_passes(f);
    }
    auto ops = f->get_ordered_ops();
    auto c = ov::as_type_ptr<opset4::Constant>(ops[0]);
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->get_friendly_name(), expected_friendly_name);

    auto actual = c->cast_vector<To>()[0];
    ASSERT_EQ(expected, actual);
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I64MinToI32) {
    constant_convert_test(element::Type_t::i64,
                          element::Type_t::i32,
                          std::numeric_limits<int64_t>::min(),
                          std::numeric_limits<int32_t>::min());
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I64MaxToI32) {
    constant_convert_test(element::Type_t::i64,
                          element::Type_t::i32,
                          std::numeric_limits<int64_t>::max(),
                          std::numeric_limits<int32_t>::max());
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U64MinToI32) {
    constant_convert_test(element::Type_t::u64, element::Type_t::i32, std::numeric_limits<uint64_t>::min(), 0);
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U64MaxToI32) {
    constant_convert_test(element::Type_t::u64,
                          element::Type_t::i32,
                          std::numeric_limits<uint64_t>::max(),
                          std::numeric_limits<int32_t>::max());
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U64ToI32) {
    constant_convert_test<uint64_t, int32_t>(element::Type_t::u64, element::Type_t::i32, 42, 42);
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U32MinToI32) {
    constant_convert_test(element::Type_t::u32, element::Type_t::i32, std::numeric_limits<uint32_t>::min(), 0);
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U32MaxToI32) {
    constant_convert_test(element::Type_t::u32,
                          element::Type_t::i32,
                          std::numeric_limits<uint32_t>::max(),
                          std::numeric_limits<int32_t>::max());
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U32ToI32) {
    constant_convert_test(element::Type_t::u32, element::Type_t::i32, 42, 42);
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_BoolToU8) {
    constant_convert_test(element::Type_t::boolean, element::Type_t::u8, true, 1);
    constant_convert_test(element::Type_t::boolean, element::Type_t::u8, false, 0);
}

namespace {
// Runs ConvertPrecision on a bare Constant and returns the Constant left in the function. The
// caller validates the element type as well: cast_vector<> casts the stored bytes on the fly, so a
// values-only comparison cannot tell a converted constant from one left in its original precision.
std::shared_ptr<opset4::Constant> run_convert_precision(element::Type_t type_from,
                                                        element::Type_t type_to,
                                                        const std::shared_ptr<opset4::Constant>& c) {
    const auto original_friendly_name = c->get_friendly_name();
    auto f = std::make_shared<Model>(OutputVector{c}, ParameterVector{});

    pass::Manager manager;
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{type_from, type_to}});
    manager.run_passes(f);

    const auto ops = f->get_ordered_ops();
    const auto constant = ov::as_type_ptr<opset4::Constant>(ops[0]);
    // the conversion is folded into the Constant, which keeps its friendly name
    EXPECT_EQ(constant ? constant->get_friendly_name() : std::string{}, original_friendly_name);
    return constant;
}

std::shared_ptr<opset4::Constant> convert_constant_precision(element::Type_t type_from,
                                                             element::Type_t type_to,
                                                             const std::vector<float>& values) {
    // Constant::create casts `values` to type_from (and range-checks them), so the source constant
    // really holds type_from data instead of a reinterpretation of the float payload.
    return run_convert_precision(type_from, type_to, opset4::Constant::create(type_from, Shape{values.size()}, values));
}

// For payloads Constant::create rejects, because its range check fails on infinities.
template <typename T>
std::shared_ptr<opset4::Constant> convert_constant_precision_raw(element::Type_t type_from,
                                                                 element::Type_t type_to,
                                                                 const std::vector<T>& values) {
    auto c = std::make_shared<opset4::Constant>(type_from, Shape{values.size()}, values.data());
    return run_convert_precision(type_from, type_to, c);
}

void constant_convert_float_test(element::Type_t type_from,
                                 element::Type_t type_to,
                                 const std::vector<float>& values,
                                 const std::vector<float>& expected) {
    const auto constant = convert_constant_precision(type_from, type_to, values);
    ASSERT_NE(constant, nullptr) << "the constant is not a Constant node after ConvertPrecision";
    ASSERT_EQ(constant->get_element_type(), type_to);

    const auto actual = constant->cast_vector<float>();
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); i++) {
        EXPECT_EQ(actual[i], expected[i]) << "Elements with index " << i << " are not equal.";
    }
}
}  // namespace

// 1.001f has no bf16 representation (7 stored mantissa bits) and rounds to 1.0f, while f16 keeps
// 1.00097656f - that difference tells the bf16 and f16 conversions apart. 1.0126953125f and 65504.f
// sit above the bf16 midpoint so they must round up, which plain truncation would get wrong.
TEST(TransformationTests, ConvertPrecision_ConstantConversion_F32ToBF16) {
    constant_convert_float_test(element::f32,
                                element::bf16,
                                {1.0f, -3.5f, 2.25f, 100.0f, 1.001f, 1.0126953125f, 65504.0f},
                                {1.0f, -3.5f, 2.25f, 100.0f, 1.0f, 1.015625f, 65536.0f});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_F32ToF16) {
    constant_convert_float_test(element::f32,
                                element::f16,
                                {1.0f, -3.5f, 2.25f, 100.0f, 1.001f},
                                {1.0f, -3.5f, 2.25f, 100.0f, 1.00097656f});
}

// Compressed models keep weights in f16, so f16 constants must convert to bf16 as well. Both extra
// values are exactly representable in f16, so they exercise the same bf16 rounding as above.
TEST(TransformationTests, ConvertPrecision_ConstantConversion_F16ToBF16) {
    constant_convert_float_test(element::f16,
                                element::bf16,
                                {1.0f, -3.5f, 2.25f, 100.0f, 1.001f, 1.0126953125f, 65504.0f},
                                {1.0f, -3.5f, 2.25f, 100.0f, 1.0f, 1.015625f, 65536.0f});
}

// Infinities clamp to the bf16 range instead of overflowing, matching the existing f32 -> f16 path.
TEST(TransformationTests, ConvertPrecision_ConstantConversion_ToBF16_Infinities) {
    const auto inf = std::numeric_limits<float>::infinity();
    const std::vector<float> f32_values{inf, -inf};
    const std::vector<ov::float16> f16_values{std::numeric_limits<ov::float16>::infinity(),
                                              -std::numeric_limits<ov::float16>::infinity()};

    const auto check = [](const std::shared_ptr<opset4::Constant>& constant, const char* source) {
        ASSERT_NE(constant, nullptr) << source;
        ASSERT_EQ(constant->get_element_type(), element::bf16) << source;
        const auto actual = constant->cast_vector<float>();
        ASSERT_EQ(actual.size(), 2u) << source;
        EXPECT_EQ(actual[0], std::numeric_limits<ov::bfloat16>::max()) << source;
        EXPECT_EQ(actual[1], std::numeric_limits<ov::bfloat16>::lowest()) << source;
    };

    check(convert_constant_precision_raw(element::f32, element::bf16, f32_values), "f32");
    check(convert_constant_precision_raw(element::f16, element::bf16, f16_values), "f16");
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToI8) {
    constant_convert_test<uint8_t, int8_t>(element::u4, element::i8, std::vector<uint8_t>{171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToU8) {
    constant_convert_test<uint8_t, uint8_t>(element::u4, element::u8, {171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToI8_2) {
    constant_convert_test<uint8_t, int8_t>(element::u4, element::i8, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToU8_96) {
    constant_convert_test<uint8_t, uint8_t>(element::u4, element::u8, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU8) {
    constant_convert_test<uint8_t, uint8_t>(element::i4, element::u8, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI8) {
    constant_convert_test<uint8_t, int8_t>(element::i4, element::i8, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU8_neg) {
    constant_convert_test<uint8_t, uint8_t>(element::i4, element::u8, {171}, {251, 250});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI8_neg) {
    constant_convert_test<uint8_t, int8_t>(element::i4, element::i8, {171}, {-5, -6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToI32) {
    constant_convert_test<uint8_t, int32_t>(element::u4, element::i32, {171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToU32) {
    constant_convert_test<uint8_t, uint32_t>(element::u4, element::u32, {171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU32) {
    constant_convert_test<uint8_t, uint32_t>(element::i4, element::u32, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI32) {
    constant_convert_test<uint8_t, int32_t>(element::i4, element::i32, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU32_neg) {
    constant_convert_test<uint8_t, uint32_t>(element::i4, element::u32, {171}, {4294967291, 4294967290});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI32_neg) {
    constant_convert_test<uint8_t, int32_t>(element::i4, element::i32, {171}, {-5, -6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToI16) {
    constant_convert_test<uint8_t, int16_t>(element::u4, element::i16, {171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToU16) {
    constant_convert_test<uint8_t, uint16_t>(element::u4, element::u16, {171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU16) {
    constant_convert_test<uint8_t, uint16_t>(element::i4, element::u16, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI16) {
    constant_convert_test<uint8_t, int16_t>(element::i4, element::i16, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU16_neg) {
    constant_convert_test<uint8_t, uint16_t>(element::i4, element::u16, {171}, {65531, 65530});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI16_neg) {
    constant_convert_test<uint8_t, int16_t>(element::i4, element::i16, {171}, {-5, -6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToI64) {
    constant_convert_test<uint8_t, int64_t>(element::u4, element::i64, {171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U4ToU64) {
    constant_convert_test<uint8_t, int64_t>(element::u4, element::u64, {171}, {11, 10});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU64) {
    constant_convert_test<uint8_t, uint64_t>(element::i4, element::u64, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI64) {
    constant_convert_test<uint8_t, int64_t>(element::i4, element::i64, {96}, {0, 6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToU64_neg) {
    constant_convert_test<uint8_t, uint64_t>(element::i4,
                                             element::u64,
                                             {171},
                                             {18446744073709551611u, 18446744073709551610u});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_I4ToI64_neg) {
    constant_convert_test<uint8_t, int64_t>(element::i4, element::i64, {171}, {-5, -6});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U1ToU8) {
    constant_convert_test<uint8_t, uint8_t>(element::u1, element::u8, {171}, {1, 0, 1, 0, 1, 0, 1, 1});
}

TEST(TransformationTests, ConvertPrecision_ConstantConversion_U1ToU4) {
    constant_convert_test<uint8_t, uint8_t>(element::u1,
                                            element::u4,
                                            std::vector<uint8_t>{171},
                                            {1, 0, 1, 0, 1, 0, 1, 1});
}

TEST(TransformationTests, ConvertPrecision_keep_precission_sensitive_fp32_with_exp) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<opset10::Exp>(input_1);
        auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(exp_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<opset10::Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<opset10::Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto input_1_decompressed = make_shared<opset10::Convert>(input_1, element::f32);
        auto exp_1 = make_shared<opset10::Exp>(input_1_decompressed);
        auto input_2 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(exp_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f32, Shape{1}, {-1});
        auto mul_1 = make_shared<opset10::Multiply>(reduce_sum_1, factor_const);
        auto mul_1_compressed = make_shared<opset10::Convert>(mul_1, element::f16);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1_compressed, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_keep_precission_sensitive_fp32_with_reducemean) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<opset10::Exp>(input_1);
        auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(exp_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<opset10::Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<opset10::Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto input_1_decompressed = make_shared<opset10::Convert>(input_1, element::f32);
        auto exp_1 = make_shared<opset10::Exp>(input_1_decompressed);
        auto input_2 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_mean_1 = make_shared<opset10::ReduceMean>(exp_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f32, Shape{1}, {-1});
        auto mul_1 = make_shared<opset10::Multiply>(reduce_mean_1, factor_const);
        auto mul_1_compressed = make_shared<opset10::Convert>(mul_1, element::f16);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1_compressed, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_reducesum_without_exp) {
    // ReduceSum without Exp is not a precision sensitive case, the whole Model should be cast into f16,
    // no nodes should be marked and no Converts should be added
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(input_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f32, Shape{1}, {-1});
        auto mul_1 = make_shared<opset10::Multiply>(reduce_sum_1, factor_const);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto input_2 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(input_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f16, Shape{1}, {-1});
        auto mul_1 = make_shared<opset10::Multiply>(reduce_sum_1, factor_const);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_keep_precission_sensitive_fp32_t2t_subgraph) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    // subgraph from t2t-vit-7
    {
        auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3136, 32});
        auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3136, 32});
        auto input_3 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3136, 64, 1});
        auto input_4 = make_shared<opset10::Parameter>(element::f32, Shape{128, 64});
        auto exp_1 = make_shared<opset10::Exp>(input_1);
        auto exp_2 = make_shared<opset10::Exp>(input_2);

        auto factor_1 = opset10::Constant::create(element::f32, Shape{1}, {0.5});  // add decompression
        auto mul_1 = make_shared<opset10::Multiply>(exp_1, factor_1);
        auto factor_2 = opset10::Constant::create(element::f32, Shape{1}, {0.5});
        auto mul_2 = make_shared<opset10::Multiply>(exp_2, factor_2);

        auto const_unsqueeze_1 = opset10::Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_1 = make_shared<opset10::Reshape>(mul_1, const_unsqueeze_1, false);

        auto const_unsqueeze_2 = opset10::Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_2 = make_shared<opset10::Reshape>(mul_2, const_unsqueeze_1, false);
        auto reduction_axes_1 = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(mul_2, reduction_axes_1, true);
        auto mul_3 = make_shared<opset10::Multiply>(reduce_sum_1, mul_1);
        auto mul_4 = make_shared<opset10::Multiply>(input_3, unsqueeze_2);

        auto reduction_axes_2 = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_2 = make_shared<opset10::ReduceSum>(mul_4, reduction_axes_2);
        auto reduction_axes_3 = opset10::Constant::create(element::i64, Shape{1}, {2});
        auto reduce_sum_3 = make_shared<opset10::ReduceSum>(mul_3, reduction_axes_3, true);

        auto broadcast_to_shape = opset10::Constant::create(element::i64, Shape{3}, {1, 1, 1});
        auto broadcast =
            make_shared<opset10::Broadcast>(reduce_sum_3, broadcast_to_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto tile_shape = opset10::Constant::create(element::i64, Shape{3}, {1, 1, 64});
        auto tile = make_shared<opset10::Tile>(broadcast, tile_shape);
        auto eps_const = opset10::Constant::create(element::f32, Shape{1}, {1.e-10});
        auto add_1 = make_shared<opset10::Add>(tile, eps_const);

        auto const_unsqueeze_3 = opset10::Constant::create(element::i64, Shape{4}, {1, 1, 64, 32});
        auto unsqueeze_3 = make_shared<opset10::Reshape>(reduce_sum_2, const_unsqueeze_3, false);
        auto mul_5 = make_shared<opset10::Multiply>(unsqueeze_1, unsqueeze_3);

        auto reduction_axes_4 = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_4 = make_shared<opset10::ReduceSum>(mul_5, reduction_axes_4);

        auto div_1 = make_shared<opset10::Divide>(reduce_sum_4, add_1);
        auto matmul_1 = make_shared<opset10::MatMul>(div_1, input_4, false, true);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2, input_3, input_4});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3136, 32});
        auto input_2 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3136, 32});
        auto input_3 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3136, 64, 1});
        auto input_4 = make_shared<opset10::Parameter>(element::f16, Shape{128, 64});
        auto input_1_decompressed = make_shared<opset10::Convert>(input_1, element::f32);
        auto input_2_decompressed = make_shared<opset10::Convert>(input_2, element::f32);
        auto input_3_decompressed = make_shared<opset10::Convert>(input_3, element::f32);

        auto exp_1 = make_shared<opset10::Exp>(input_1_decompressed);
        auto exp_2 = make_shared<opset10::Exp>(input_2_decompressed);

        auto factor_1 = opset10::Constant::create(element::f32, Shape{1}, {0.5});
        auto mul_1 = make_shared<opset10::Multiply>(exp_1, factor_1);
        auto factor_2 = opset10::Constant::create(element::f32, Shape{1}, {0.5});
        auto mul_2 = make_shared<opset10::Multiply>(exp_2, factor_2);

        auto const_unsqueeze_1 = opset10::Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_1 = make_shared<opset10::Reshape>(mul_1, const_unsqueeze_1, false);

        auto const_unsqueeze_2 = opset10::Constant::create(element::i64, Shape{4}, {1, 3136, 1, 32});
        auto unsqueeze_2 = make_shared<opset10::Reshape>(mul_2, const_unsqueeze_2, false);
        auto reduction_axes_1 = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(mul_2, reduction_axes_1, true);
        auto mul_3 = make_shared<opset10::Multiply>(reduce_sum_1, mul_1);
        auto mul_4 = make_shared<opset10::Multiply>(input_3_decompressed, unsqueeze_2);

        auto reduction_axes_2 = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto reduce_sum_2 = make_shared<opset10::ReduceSum>(mul_4, reduction_axes_2);
        auto reduction_axes_3 = opset10::Constant::create(element::i64, Shape{1}, {2});
        auto reduce_sum_3 = make_shared<opset10::ReduceSum>(mul_3, reduction_axes_3, true);

        auto broadcast_to_shape = opset10::Constant::create(element::i64, Shape{3}, {1, 1, 1});
        auto broadcast =
            make_shared<opset10::Broadcast>(reduce_sum_3, broadcast_to_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        auto tile_shape = opset10::Constant::create(element::i64, Shape{3}, {1, 1, 64});
        auto tile = make_shared<opset10::Tile>(broadcast, tile_shape);
        auto eps_const = opset10::Constant::create(element::f32, Shape{1}, {1.e-10});
        auto add_1 = make_shared<opset10::Add>(tile, eps_const);

        auto const_unsqueeze_3 = opset10::Constant::create(element::i64, Shape{4}, {1, 1, 64, 32});
        auto unsqueeze_3 = make_shared<opset10::Reshape>(reduce_sum_2, const_unsqueeze_3, false);
        auto mul_5 = make_shared<opset10::Multiply>(unsqueeze_1, unsqueeze_3);

        auto reduction_axes_4 = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_4 = make_shared<opset10::ReduceSum>(mul_5, reduction_axes_4);

        auto div_1 = make_shared<opset10::Divide>(reduce_sum_4, add_1);
        auto div_compressed = make_shared<opset10::Convert>(div_1, element::f16);
        auto matmul_1 = make_shared<opset10::MatMul>(div_compressed, input_4, false, true);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2, input_3, input_4});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_DivisionByZeroMinimalPattern) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    const float eps_value = 1.0e-12f;
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<opset10::Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = opset10::Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<opset10::Add>(input_2, eps_const);
        auto divide = std::make_shared<opset10::Divide>(input_1, add);
        model = std::make_shared<Model>(OutputVector{divide}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f16, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<opset10::Parameter>(element::f16, PartialShape::dynamic(3));
        auto input_1_decompressed = make_shared<opset10::Convert>(input_1, element::f32);
        auto input_2_decompressed = make_shared<opset10::Convert>(input_2, element::f32);

        auto eps_const = opset10::Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<opset10::Add>(input_2_decompressed, eps_const);
        auto divide = std::make_shared<opset10::Divide>(input_1_decompressed, add);
        auto conv = std::make_shared<opset10::Convert>(divide, element::f16);

        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

static std::shared_ptr<ov::Model> make_then_body(bool ref) {
    auto el_type = ref ? element::f16 : element::f32;

    auto then_param = std::make_shared<opset10::Parameter>(el_type, PartialShape{1, 112, 112, 24});
    auto opt_conv =
        ref ? std::make_shared<opset10::Convert>(then_param, element::f32)->output(0) : then_param->output(0);
    auto red_mean_const = opset10::Constant::create(element::i32, Shape{3}, {0, 1, 2});
    auto red_mean = std::make_shared<opset10::ReduceMean>(opt_conv, red_mean_const);

    auto opt_conv_sub =
        ref ? std::make_shared<opset10::Convert>(then_param, element::f32)->output(0) : then_param->output(0);
    auto subtract = std::make_shared<opset10::Subtract>(opt_conv_sub, red_mean);

    auto power_const = opset10::Constant::create(el_type, Shape{1}, {2});
    auto opt_conv_1 =
        ref ? std::make_shared<opset10::Convert>(power_const, element::f32)->output(0) : power_const->output(0);
    auto power = std::make_shared<opset10::Power>(subtract, opt_conv_1);

    auto red_mean_const_1 = opset10::Constant::create(element::i32, Shape{3}, {0, 1, 2});
    auto reduce_mean_1 = std::make_shared<opset10::ReduceMean>(power, red_mean_const_1);

    auto add_const = opset10::Constant::create(el_type, Shape{1}, {1.001e-05});
    auto opt_conv_2 =
        ref ? std::make_shared<opset10::Convert>(add_const, element::f32)->output(0) : add_const->output(0);
    auto add = std::make_shared<opset10::Add>(reduce_mean_1, opt_conv_2);

    auto sqrt = std::make_shared<opset10::Sqrt>(add);

    auto divide = std::make_shared<opset10::Divide>(subtract, sqrt);

    auto mul_const =
        opset10::Constant::create(element::f16, Shape{1, 1, 1, 24}, std::vector<float16>(24, 1));  // stub values
    auto mul_conv = std::make_shared<opset10::Convert>(mul_const, element::f32);
    auto mul = std::make_shared<opset10::Multiply>(divide, mul_conv);

    auto add_const_1 =
        opset10::Constant::create(element::f16, Shape{1, 1, 1, 24}, std::vector<float16>(24, 1));  // stub values
    auto add_conv = std::make_shared<opset10::Convert>(add_const_1, element::f32);
    auto add_1 = std::make_shared<opset10::Multiply>(mul, add_conv);

    auto res_conv = ref ? std::make_shared<opset10::Convert>(add_1, element::f16)->output(0) : add_1->output(0);

    auto then_res = std::make_shared<opset10::Result>(res_conv);

    return std::make_shared<ov::Model>(OutputVector{then_res}, ParameterVector{then_param});
}

static std::shared_ptr<ov::Model> make_else_body(bool ref) {
    auto el_type = ref ? element::f16 : element::f32;
    auto else_param = std::make_shared<opset10::Parameter>(el_type, ov::Shape{1, 112, 112, 24});
    auto else_res = std::make_shared<opset10::Result>(else_param);

    return std::make_shared<ov::Model>(OutputVector{else_res}, ParameterVector{else_param});
}

TEST(TransformationTests, Convert_Precision_If_Body) {
    shared_ptr<Model> main_model, main_model_ref;
    pass::Manager manager;
    {
        auto then_body = make_then_body(false);
        auto then_param = then_body->get_parameters()[0];
        auto then_res = then_body->get_results()[0];

        auto else_body = make_else_body(false);
        auto else_param = else_body->get_parameters()[0];
        auto else_res = else_body->get_results()[0];

        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f32, ov::Shape{1, 112, 112, 24});
        auto cond = std::make_shared<v0::Constant>(element::boolean, Shape{1}, true);
        auto if_op = std::make_shared<ov::opset8::If>(cond);
        auto if_result = std::make_shared<v0::Result>(if_op);

        if_op->set_then_body(then_body);
        if_op->set_else_body(else_body);
        if_op->set_input(input, then_param, else_param);
        if_op->set_output(then_res, else_res);

        main_model = std::make_shared<Model>(OutputVector{if_result}, ParameterVector{input});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(main_model);
    }

    {
        auto then_body = make_then_body(true);
        auto then_param = then_body->get_parameters()[0];
        auto then_res = then_body->get_results()[0];

        auto else_body = make_else_body(true);
        auto else_param = else_body->get_parameters()[0];
        auto else_res = else_body->get_results()[0];

        auto input = std::make_shared<ov::opset8::Parameter>(ov::element::f16, ov::Shape{1, 112, 112, 24});
        auto cond = std::make_shared<v0::Constant>(element::boolean, Shape{1}, true);
        auto if_op = std::make_shared<ov::opset8::If>(cond);
        auto if_result = std::make_shared<v0::Result>(if_op);

        if_op->set_then_body(then_body);
        if_op->set_else_body(else_body);
        if_op->set_input(input, then_param, else_param);
        if_op->set_output(then_res, else_res);

        main_model_ref = std::make_shared<Model>(OutputVector{if_result}, ParameterVector{input});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(main_model_ref, main_model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_PowWithNegativeExponent) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    const float eps_value = 1.0e-12f;
    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f32, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<opset10::Parameter>(element::f32, PartialShape::dynamic(3));
        auto eps_const = opset10::Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<opset10::Add>(input_2, eps_const);
        auto pow_exp_const = opset10::Constant::create(element::f32, Shape{1}, {-1.77});
        auto pow = std::make_shared<opset10::Power>(add, pow_exp_const);
        auto mul = std::make_shared<opset10::Multiply>(input_1, pow);

        model = std::make_shared<Model>(OutputVector{mul}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = std::make_shared<opset10::Parameter>(element::f16, PartialShape::dynamic(3));
        auto input_2 = std::make_shared<opset10::Parameter>(element::f16, PartialShape::dynamic(3));
        auto input_1_decompressed = make_shared<opset10::Convert>(input_1, element::f32);
        auto input_2_decompressed = make_shared<opset10::Convert>(input_2, element::f32);

        auto eps_const = opset10::Constant::create(element::f32, Shape{1}, {eps_value});
        auto add = std::make_shared<opset10::Add>(input_2_decompressed, eps_const);
        auto pow_exp_const = opset10::Constant::create(element::f32, Shape{1}, {-1.77});
        auto pow = std::make_shared<opset10::Power>(add, pow_exp_const);
        auto mul = std::make_shared<opset10::Multiply>(input_1_decompressed, pow);
        auto conv = std::make_shared<opset10::Convert>(mul, element::f16);

        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_exp_through_unsqueeze) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<opset10::Exp>(input_1);
        auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});

        auto unsqueeze_axes = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<opset10::Unsqueeze>(exp_1, unsqueeze_axes);
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(unsqueeze_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f16, Shape{1}, {-1});
        auto factor_const_decompressed = make_shared<opset10::Convert>(factor_const, element::f32);
        auto mul_1 = make_shared<opset10::Multiply>(reduce_sum_1, factor_const_decompressed);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto input_1_decompressed = make_shared<opset10::Convert>(input_1, element::f32);
        auto exp_1 = make_shared<opset10::Exp>(input_1_decompressed);
        auto input_2 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});

        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});

        auto unsqueeze_axes = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<opset10::Unsqueeze>(exp_1, unsqueeze_axes);
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(unsqueeze_1, reduction_axes);

        auto factor_const = opset10::Constant::create(element::f32, Shape{1}, {-1});
        auto mul_1 = make_shared<opset10::Multiply>(reduce_sum_1, factor_const);
        auto mul_1_compressed = make_shared<opset10::Convert>(mul_1, element::f16);
        auto matmul_1 = make_shared<opset10::MatMul>(mul_1_compressed, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_disable_for_quantized_nodes_1) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<opset10::Exp>(input_1);

        auto in_low = op::v0::Constant::create(element::f32, Shape{}, {0.f});
        auto in_high = op::v0::Constant::create(element::f32, Shape{}, {5.f});
        auto out_low = op::v0::Constant::create(element::f32, Shape{}, {2.f});
        auto out_high = op::v0::Constant::create(element::f32, Shape{}, {4.f});
        auto fq_1 = make_shared<opset10::FakeQuantize>(exp_1, in_low, in_high, out_low, out_high, 256);

        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(fq_1, reduction_axes);

        auto fq_2 = make_shared<opset10::FakeQuantize>(reduce_sum_1, in_low, in_high, out_low, out_high, 256);
        auto matmul_1 = make_shared<opset10::MatMul>(fq_2, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto input_2 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<opset10::Exp>(input_1);

        auto in_low = op::v0::Constant::create(element::f16, Shape{}, {0.f});
        auto in_high = op::v0::Constant::create(element::f16, Shape{}, {5.f});
        auto out_low = op::v0::Constant::create(element::f16, Shape{}, {2.f});
        auto out_high = op::v0::Constant::create(element::f16, Shape{}, {4.f});
        auto fq_1 = make_shared<opset10::FakeQuantize>(exp_1, in_low, in_high, out_low, out_high, 256);

        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(fq_1, reduction_axes);

        auto fq_2 = make_shared<opset10::FakeQuantize>(reduce_sum_1, in_low, in_high, out_low, out_high, 256);
        auto matmul_1 = make_shared<opset10::MatMul>(fq_2, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_disable_for_quantized_nodes_2) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto input_2 = make_shared<opset10::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<opset10::Exp>(input_1);

        auto in_low = op::v0::Constant::create(element::f32, Shape{}, {0.f});
        auto in_high = op::v0::Constant::create(element::f32, Shape{}, {5.f});
        auto out_low = op::v0::Constant::create(element::f32, Shape{}, {2.f});
        auto out_high = op::v0::Constant::create(element::f32, Shape{}, {4.f});
        auto fq_1 = make_shared<opset10::FakeQuantize>(exp_1, in_low, in_high, out_low, out_high, 256);

        auto unsqueeze_axes = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<opset10::Unsqueeze>(fq_1, unsqueeze_axes);

        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(unsqueeze_1, reduction_axes);

        auto fq_2 = make_shared<opset10::FakeQuantize>(reduce_sum_1, in_low, in_high, out_low, out_high, 256);
        auto matmul_1 = make_shared<opset10::MatMul>(fq_2, input_2);

        model = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto input_2 = make_shared<opset10::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto exp_1 = make_shared<opset10::Exp>(input_1);

        auto in_low = op::v0::Constant::create(element::f16, Shape{}, {0.f});
        auto in_high = op::v0::Constant::create(element::f16, Shape{}, {5.f});
        auto out_low = op::v0::Constant::create(element::f16, Shape{}, {2.f});
        auto out_high = op::v0::Constant::create(element::f16, Shape{}, {4.f});
        auto fq_1 = make_shared<opset10::FakeQuantize>(exp_1, in_low, in_high, out_low, out_high, 256);

        auto unsqueeze_axes = opset10::Constant::create(element::i64, Shape{1}, {1});
        auto unsqueeze_1 = make_shared<opset10::Unsqueeze>(fq_1, unsqueeze_axes);

        auto reduction_axes = opset10::Constant::create(element::i64, Shape{1}, {-1});
        auto reduce_sum_1 = make_shared<opset10::ReduceSum>(unsqueeze_1, reduction_axes);

        auto fq_2 = make_shared<opset10::FakeQuantize>(reduce_sum_1, in_low, in_high, out_low, out_high, 256);
        auto matmul_1 = make_shared<opset10::MatMul>(fq_2, input_2);

        model_ref = make_shared<Model>(OutputVector{matmul_1}, ParameterVector{input_1, input_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecisionExplicitConvertsForParameterAndResult) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto sin = make_shared<opset10::Sin>(param_1);
        sin->set_friendly_name("sine");
        sin->get_output_tensor(0).add_names({"sine:0"});
        auto result_sin = make_shared<opset10::Result>(sin);
        model = make_shared<Model>(result_sin, ParameterVector{param_1});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;
        bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f64, element::f32}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto converted_param = make_shared<opset10::Convert>(param_1, element::f32);
        auto sin = make_shared<opset10::Sin>(converted_param);
        sin->get_output_tensor(0).add_names({"sine:0"});
        auto converted_sin = make_shared<opset10::Convert>(sin, element::f64);
        converted_sin->set_friendly_name("sine.0");
        auto result_sin = make_shared<opset10::Result>(converted_sin);
        model_ref = make_shared<Model>(result_sin, ParameterVector{param_1});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;

    const auto& results = model->get_results();
    ASSERT_EQ("sine.0", results[0]->get_input_node_ptr(0)->get_friendly_name());
}

TEST(TransformationTests, ConvertPrecisionSkipsParameterWithKeepConstPrecision) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto marked_param = std::make_shared<opset10::Parameter>(element::f16, Shape{2, 2});
        enable_keep_const_precision(marked_param);
        auto relu = std::make_shared<opset10::Relu>(marked_param);
        auto result = std::make_shared<opset10::Result>(relu);
        model = std::make_shared<Model>(result, ParameterVector{marked_param});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;
        bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f16, element::f32}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto marked_param = std::make_shared<opset10::Parameter>(element::f16, Shape{2, 2});
        enable_keep_const_precision(marked_param);
        auto relu = std::make_shared<opset10::Relu>(marked_param);
        auto result = std::make_shared<opset10::Result>(relu);
        model_ref = std::make_shared<Model>(result, ParameterVector{marked_param});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecisionConvertsUnmarkedParameters) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto param = std::make_shared<opset10::Parameter>(element::f16, Shape{2, 2});
        auto relu = std::make_shared<opset10::Relu>(param);
        auto result = std::make_shared<opset10::Result>(relu);
        model = std::make_shared<Model>(result, ParameterVector{param});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;
        bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f16, element::f32}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto param = std::make_shared<opset10::Parameter>(element::f16, Shape{2, 2});
        auto convert_before = std::make_shared<opset10::Convert>(param, element::f32);
        auto relu = std::make_shared<opset10::Relu>(convert_before);
        auto convert_after = std::make_shared<opset10::Convert>(relu, element::f16);
        auto result = std::make_shared<opset10::Result>(convert_after);
        model_ref = std::make_shared<Model>(result, ParameterVector{param});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecisionExplicitConvertsMultiParam) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto convert_1 = make_shared<opset10::Convert>(param_1, element::f32);

        auto param_2 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto convert_2 = make_shared<opset10::Convert>(param_2, element::i64);

        auto param_3 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto param_4 = make_shared<opset10::Parameter>(element::i64, Shape{3});

        auto add = make_shared<opset10::Add>(convert_2, param_4);
        auto mul = make_shared<opset10::Multiply>(param_1, param_3);
        auto sin = make_shared<opset10::Sin>(convert_1);

        add->set_friendly_name("add");
        add->get_output_tensor(0).add_names({"add:0"});
        mul->set_friendly_name("mul");
        mul->get_output_tensor(0).add_names({"mul:0"});
        sin->set_friendly_name("sine");
        sin->get_output_tensor(0).add_names({"sine:0"});

        auto result_add = make_shared<opset10::Result>(add);
        auto result_mul = make_shared<opset10::Result>(mul);
        auto result_sin = make_shared<opset10::Result>(sin);

        model = make_shared<Model>(ResultVector{result_add, result_mul, result_sin},
                                   ParameterVector{param_1, param_2, param_3, param_4});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;
        bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(
            precisions_map{{element::f64, element::f32}, {element::i64, element::i32}},
            empty_type_to_fuse_map,
            keep_precision_sensitive_in_fp32,
            convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto convert_1 = make_shared<opset10::Convert>(param_1, element::f32);

        auto param_2 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto convert_2 = make_shared<opset10::Convert>(param_2, element::i32);

        auto param_3 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto convert_3 = make_shared<opset10::Convert>(param_3, element::f32);
        auto param_4 = make_shared<opset10::Parameter>(element::i64, Shape{3});
        auto convert_4 = make_shared<opset10::Convert>(param_4, element::i32);

        auto add = make_shared<opset10::Add>(convert_2, convert_4);
        auto converted_add = make_shared<opset10::Convert>(add, element::i64);
        auto convert_1_2 = make_shared<opset10::Convert>(param_1, element::f32);
        auto mul = make_shared<opset10::Multiply>(convert_1_2, convert_3);
        auto converted_mul = make_shared<opset10::Convert>(mul, element::f64);
        auto sin = make_shared<opset10::Sin>(convert_1);

        add->get_output_tensor(0).add_names({"add:0"});
        mul->get_output_tensor(0).add_names({"mul:0"});
        sin->get_output_tensor(0).add_names({"sine:0"});

        auto result_add = make_shared<opset10::Result>(converted_add);
        auto result_mul = make_shared<opset10::Result>(converted_mul);
        auto result_sin = make_shared<opset10::Result>(sin);

        model_ref = make_shared<Model>(ResultVector{result_add, result_mul, result_sin},
                                       ParameterVector{param_1, param_2, param_3, param_4});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;

    const auto& results = model->get_results();
    ASSERT_EQ("add.0", results[0]->get_input_node_ptr(0)->get_friendly_name());
    ASSERT_EQ("mul.0", results[1]->get_input_node_ptr(0)->get_friendly_name());
    ASSERT_EQ("sine", results[2]->get_input_node_ptr(0)->get_friendly_name());
}

TEST(TransformationTests, ConvertPrecisionExplicitConvertsSingleNodeMultipleOutputs) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto axis = opset10::Constant::create(element::i32, Shape{}, {0});
        auto split = make_shared<opset10::Split>(param_1, axis, 3);
        split->set_friendly_name("split");
        split->get_output_tensor(0).add_names({"split:0"});
        split->get_output_tensor(1).add_names({"split:1"});
        split->get_output_tensor(2).add_names({"split:2"});
        model = make_shared<Model>(split->outputs(), ParameterVector{param_1});
        // set version 10 to use names compatibility mode
        model->get_rt_info()["version"] = static_cast<int64_t>(10);

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;
        bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f64, element::f32}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto convert_1 = make_shared<opset10::Convert>(param_1, element::f32);
        auto axis = opset10::Constant::create(element::i32, Shape{}, {0});
        auto split = make_shared<opset10::Split>(convert_1, axis, 3);

        auto convert_split_0 = make_shared<opset10::Convert>(split->output(0), element::f64);
        auto convert_split_1 = make_shared<opset10::Convert>(split->output(1), element::f64);
        auto convert_split_2 = make_shared<opset10::Convert>(split->output(2), element::f64);
        convert_split_0->get_output_tensor(0).add_names({"split:0"});
        convert_split_1->get_output_tensor(0).add_names({"split:1"});
        convert_split_2->get_output_tensor(0).add_names({"split:2"});
        model_ref = make_shared<Model>(OutputVector{convert_split_0, convert_split_1, convert_split_2},
                                       ParameterVector{param_1});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;

    const auto& results = model->get_results();
    ASSERT_EQ("split.0", results[0]->get_input_node_ptr(0)->get_friendly_name());
    ASSERT_EQ("split.1", results[1]->get_input_node_ptr(0)->get_friendly_name());
    ASSERT_EQ("split.2", results[2]->get_input_node_ptr(0)->get_friendly_name());
}

TEST(TransformationTests, ConvertPrecisionExplicitConvertsMultiSubgraphs) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto cond = make_shared<opset10::Parameter>(element::boolean, Shape{});
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto param_2 = make_shared<opset10::Parameter>(element::f64, Shape{3});

        auto if_op = make_shared<opset10::If>(cond);

        auto param_1_then = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto param_2_then = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto add = make_shared<opset10::Add>(param_1_then, param_2_then);
        auto result_then = make_shared<opset10::Result>(add);
        auto then_body = make_shared<Model>(result_then, ParameterVector{param_1_then, param_2_then});

        auto param_1_else = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto param_2_else = make_shared<opset10::Parameter>(element::f64, Shape{3});

        auto trip_count = op::v0::Constant::create(element::i32, Shape{}, {2});
        auto term_cond = op::v0::Constant::create(element::boolean, Shape{}, {true});
        auto loop = make_shared<opset10::Loop>(trip_count, term_cond);

        auto param_1_loop = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto param_2_loop = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto mul = make_shared<opset10::Multiply>(param_1_loop, param_2_loop);
        auto result_mul = make_shared<opset10::Result>(mul);
        auto result_cond = make_shared<opset10::Result>(term_cond);
        auto loop_body =
            make_shared<Model>(ResultVector{result_cond, result_mul}, ParameterVector{param_1_loop, param_2_loop});

        loop->set_function(loop_body);
        loop->set_special_body_ports({-1, 0});
        loop->set_merged_input(param_1_loop, param_1_else, result_mul);

        auto result_else = make_shared<opset10::Result>(loop->get_iter_value(result_mul));
        auto else_body = make_shared<Model>(result_else, ParameterVector{param_1_else, param_2_else});

        if_op->set_then_body(then_body);
        if_op->set_else_body(else_body);
        if_op->set_input(param_1, param_1_then, param_1_else);
        if_op->set_input(param_2, param_2_then, param_2_else);
        auto result = if_op->set_output(result_then, result_else);

        result.get_node()->set_friendly_name("if_result");
        result.add_names({"if_result:0"});
        model = make_shared<Model>(OutputVector{result}, ParameterVector{cond, param_1, param_2});
        // set version 10 to use names compatibility mode
        model->get_rt_info()["version"] = static_cast<int64_t>(10);

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = false;
        bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f64, element::f32}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto cond = make_shared<opset10::Parameter>(element::boolean, Shape{});
        auto param_1 = make_shared<opset10::Parameter>(element::f64, Shape{3});
        auto param_2 = make_shared<opset10::Parameter>(element::f64, Shape{3});

        auto if_op = make_shared<opset10::If>(cond);

        auto param_1_then = make_shared<opset10::Parameter>(element::f32, Shape{3});
        auto param_2_then = make_shared<opset10::Parameter>(element::f32, Shape{3});
        auto add = make_shared<opset10::Add>(param_1_then, param_2_then);
        auto result_then = make_shared<opset10::Result>(add);
        auto then_body = make_shared<Model>(result_then, ParameterVector{param_1_then, param_2_then});

        auto param_1_else = make_shared<opset10::Parameter>(element::f32, Shape{3});
        auto param_2_else = make_shared<opset10::Parameter>(element::f32, Shape{3});

        auto trip_count = op::v0::Constant::create(element::i32, Shape{}, {2});
        auto term_cond = op::v0::Constant::create(element::boolean, Shape{}, {true});
        auto loop = make_shared<opset10::Loop>(trip_count, term_cond);

        auto param_1_loop = make_shared<opset10::Parameter>(element::f32, Shape{3});
        auto param_2_loop = make_shared<opset10::Parameter>(element::f32, Shape{3});
        auto mul = make_shared<opset10::Multiply>(param_1_loop, param_2_loop);
        auto result_mul = make_shared<opset10::Result>(mul);
        auto result_cond = make_shared<opset10::Result>(term_cond);
        auto loop_body =
            make_shared<Model>(ResultVector{result_cond, result_mul}, ParameterVector{param_1_loop, param_2_loop});

        loop->set_function(loop_body);
        loop->set_special_body_ports({-1, 0});
        loop->set_merged_input(param_1_loop, param_1_else, result_mul);

        auto result_else = make_shared<opset10::Result>(loop->get_iter_value(result_mul));
        auto else_body = make_shared<Model>(result_else, ParameterVector{param_1_else, param_2_else});

        if_op->set_then_body(then_body);
        if_op->set_else_body(else_body);
        auto convert_1 = make_shared<opset10::Convert>(param_1, element::f32);
        auto convert_2 = make_shared<opset10::Convert>(param_2, element::f32);
        if_op->set_input(convert_1, param_1_then, param_1_else);
        if_op->set_input(convert_2, param_2_then, param_2_else);
        auto result = if_op->set_output(result_then, result_else);
        auto converted_result = make_shared<opset10::Convert>(result, element::f64);
        converted_result->get_output_tensor(0).add_names({"if_result:0"});

        model_ref = make_shared<Model>(converted_result, ParameterVector{cond, param_1, param_2});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;

    const auto& results = model->get_results();
    ASSERT_EQ("if_result", results[0]->get_input_node_ptr(0)->get_friendly_name());
}

TEST(TransformationTests, align_mixed_fp16_fp32_with_parameter_for_shape_1) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<v0::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto shape_input = make_shared<v0::Parameter>(element::f32, Shape{2});

        auto upscale_const = v0::Constant::create(element::f32, Shape{1}, {2.0f});
        auto mul_1 = make_shared<v1::Multiply>(shape_input, upscale_const);
        auto axis_const = v0::Constant::create(element::i64, Shape{1}, {0});
        auto final_float_shape = make_shared<v1::ReduceProd>(mul_1, axis_const, true);
        auto final_int_shape = make_shared<v0::Convert>(final_float_shape, element::i64);
        auto reshape_1 = make_shared<v1::Reshape>(input_1, final_int_shape, false);

        model = make_shared<Model>(OutputVector{reshape_1}, ParameterVector{input_1, shape_input});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<v0::Parameter>(element::f16, Shape{1, 3, 224, 224});
        auto shape_input = make_shared<v0::Parameter>(element::f32, Shape{2});

        // even for FP16 compressed model shape subgraph should be kept in fp32
        auto upscale_const = v0::Constant::create(element::f32, Shape{1}, {2.0f});
        auto mul_1 = make_shared<v1::Multiply>(shape_input, upscale_const);
        auto axis_const = v0::Constant::create(element::i64, Shape{1}, {0});
        auto final_float_shape = make_shared<v1::ReduceProd>(mul_1, axis_const, true);
        auto final_int_shape = make_shared<v0::Convert>(final_float_shape, element::i64);
        auto reshape_1 = make_shared<v1::Reshape>(input_1, final_int_shape, false);

        model_ref = make_shared<Model>(OutputVector{reshape_1}, ParameterVector{input_1, shape_input});
    }
    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, align_mixed_fp16_fp32_with_parameter_for_shape_2) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;
    {
        auto input_1 = make_shared<v0::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto shape_input = make_shared<v0::Parameter>(element::f32, Shape{2});

        auto upscale_const = v0::Constant::create(element::f32, Shape{1}, {2.0f});
        auto mul_1 = make_shared<v1::Multiply>(shape_input, upscale_const);
        auto axis_const = v0::Constant::create(element::i64, Shape{1}, {0});
        auto final_float_shape = make_shared<v1::ReduceProd>(mul_1, axis_const, true);
        auto final_int_shape = make_shared<v0::Convert>(final_float_shape, element::i64);
        auto reshape_1 = make_shared<v1::Reshape>(input_1, final_int_shape, false);

        model = make_shared<Model>(OutputVector{reshape_1}, ParameterVector{input_1, shape_input});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        const bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto input_1 = make_shared<v0::Parameter>(element::f32, Shape{1, 3, 224, 224});
        auto convert_to_f16 = make_shared<v0::Convert>(input_1, element::f16);
        auto shape_input = make_shared<v0::Parameter>(element::f32, Shape{2});

        // even for FP16 compressed model shape subgraph should be kept in fp32
        auto upscale_const = v0::Constant::create(element::f32, Shape{1}, {2.0f});
        auto mul_1 = make_shared<v1::Multiply>(shape_input, upscale_const);
        auto axis_const = v0::Constant::create(element::i64, Shape{1}, {0});
        auto final_float_shape = make_shared<v1::ReduceProd>(mul_1, axis_const, true);
        auto final_int_shape = make_shared<v0::Convert>(final_float_shape, element::i64);
        auto reshape_1 = make_shared<v1::Reshape>(convert_to_f16, final_int_shape, false);
        auto convert_to_f32 = make_shared<v0::Convert>(reshape_1, element::f32);

        model_ref = make_shared<Model>(OutputVector{convert_to_f32}, ParameterVector{input_1, shape_input});
    }
    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_assign_read_value_preserve_orig_types) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    {
        auto variable = std::make_shared<op_util::Variable>(
            op_util::VariableInfo{ov::PartialShape{10, 10}, ov::element::f32, "variable_name"});

        auto input = make_shared<opset10::Parameter>(element::f32, Shape{10, 10});
        auto read_value = make_shared<opset10::ReadValue>(input, variable);

        auto some_value = opset10::Constant::create(element::f32, Shape{1}, {2});
        auto mul = make_shared<opset10::Multiply>(read_value, some_value);
        auto res = make_shared<opset10::Result>(mul);
        auto assign = make_shared<opset10::Assign>(mul, variable);

        model = make_shared<Model>(ResultVector{res}, SinkVector{assign}, ParameterVector{input});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        bool convert_input_output_precision = false;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto variable = std::make_shared<op_util::Variable>(
            op_util::VariableInfo{ov::PartialShape{10, 10}, ov::element::f32, "variable_name"});

        auto input = make_shared<opset10::Parameter>(element::f32, Shape{10, 10});
        auto convert_1 = make_shared<opset10::Convert>(input, element::f16);
        auto convert_2 = make_shared<opset10::Convert>(convert_1, element::f32);

        auto read_value = make_shared<opset10::ReadValue>(convert_2, variable);
        auto convert_3 = make_shared<opset10::Convert>(read_value, element::f16);

        auto some_value = opset10::Constant::create(element::f16, Shape{1}, {2});
        auto mul = make_shared<opset10::Multiply>(convert_3, some_value);
        auto convert_4 = make_shared<opset10::Convert>(mul, element::f32);
        auto res = make_shared<opset10::Result>(convert_4);

        auto convert_5 = make_shared<opset10::Convert>(mul, element::f32);
        auto assign = make_shared<opset10::Assign>(convert_5, variable);

        model_ref = make_shared<Model>(ResultVector{res}, SinkVector{assign}, ParameterVector{input});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_assign_read_value_change_variable_type) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    {
        auto variable = std::make_shared<op_util::Variable>(
            op_util::VariableInfo{ov::PartialShape{10, 10}, ov::element::f32, "variable_name"});

        auto input = make_shared<opset10::Parameter>(element::f32, Shape{10, 10});
        auto read_value = make_shared<opset10::ReadValue>(input, variable);

        auto some_value = opset10::Constant::create(element::f32, Shape{1}, {2});
        auto mul = make_shared<opset10::Multiply>(read_value, some_value);
        auto res = make_shared<opset10::Result>(mul);
        auto assign = make_shared<opset10::Assign>(mul, variable);

        model = make_shared<Model>(ResultVector{res}, SinkVector{assign}, ParameterVector{input});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        bool convert_input_output_precision = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
        manager.run_passes(model);
    }

    {
        auto variable = std::make_shared<op_util::Variable>(
            op_util::VariableInfo{ov::PartialShape{10, 10}, ov::element::f16, "variable_name"});

        auto input = make_shared<opset10::Parameter>(element::f16, Shape{10, 10});
        auto read_value = make_shared<opset10::ReadValue>(input, variable);

        auto some_value = opset10::Constant::create(element::f16, Shape{1}, {2});
        auto mul = make_shared<opset10::Multiply>(read_value, some_value);
        auto res = make_shared<opset10::Result>(mul);
        auto assign = make_shared<opset10::Assign>(mul, variable);

        model_ref = make_shared<Model>(ResultVector{res}, SinkVector{assign}, ParameterVector{input});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_assign_read_value_preserve_orig_types_as_rt_attribute) {
    shared_ptr<Model> model, model_ref;
    pass::Manager manager;

    {
        auto variable = std::make_shared<op_util::Variable>(
            op_util::VariableInfo{ov::PartialShape{10, 10}, ov::element::f32, "variable_name"});

        auto input = make_shared<opset10::Parameter>(element::f32, Shape{10, 10});
        auto read_value = make_shared<opset10::ReadValue>(input, variable);

        auto some_value = opset10::Constant::create(element::f32, Shape{1}, {2});
        auto mul = make_shared<opset10::Multiply>(read_value, some_value);
        auto res = make_shared<opset10::Result>(mul);
        auto assign = make_shared<opset10::Assign>(mul, variable);

        model = make_shared<Model>(ResultVector{res}, SinkVector{assign}, ParameterVector{input});

        type_to_fuse_map empty_type_to_fuse_map = {};
        bool keep_precision_sensitive_in_fp32 = true;
        bool convert_input_output_precision = false;
        bool store_original_precision_as_rt_attribute = true;
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      empty_type_to_fuse_map,
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision,
                                                      store_original_precision_as_rt_attribute);
        manager.run_passes(model);
        EXPECT_EQ(ov::get_original_precision(read_value), element::f32);
        EXPECT_EQ(ov::get_original_precision(assign), element::f32);
    }

    {
        auto variable = std::make_shared<op_util::Variable>(
            op_util::VariableInfo{ov::PartialShape{10, 10}, ov::element::f16, "variable_name"});

        auto input = make_shared<opset10::Parameter>(element::f32, Shape{10, 10});
        auto convert_1 = make_shared<opset10::Convert>(input, element::f16);
        auto read_value = make_shared<opset10::ReadValue>(convert_1, variable);

        auto some_value = opset10::Constant::create(element::f16, Shape{1}, {2});
        auto mul = make_shared<opset10::Multiply>(read_value, some_value);
        auto convert_2 = make_shared<opset10::Convert>(mul, element::f32);
        auto res = make_shared<opset10::Result>(convert_2);
        auto assign = make_shared<opset10::Assign>(mul, variable);

        model_ref = make_shared<Model>(ResultVector{res}, SinkVector{assign}, ParameterVector{input});
    }

    const FunctionsComparator func_comparator = FunctionsComparator::with_default();
    FunctionsComparator::Result result = func_comparator(model_ref, model);
    ASSERT_TRUE(result.valid) << result.message;
}

TEST(TransformationTests, ConvertPrecision_assign_read_value_preserve_weightless_cache_info_as_rt_attribute) {
    pass::Manager manager;

    auto some_value = opset10::Constant::create(element::f32, Shape{1}, {2});
    auto& node_rt_info = some_value->get_rt_info();
    ov::WeightlessCacheAttribute attr(element::f32.size(), 0, element::f32);
    node_rt_info[ov::WeightlessCacheAttribute::get_type_info_static()] = attr;

    ov::ParameterVector inputParams;
    ov::ResultVector results;
    results.push_back(std::make_shared<v0::Result>(some_value->output(0)));
    auto model = std::make_shared<ov::Model>(results, inputParams);

    type_to_fuse_map empty_type_to_fuse_map = {};
    bool keep_precision_sensitive_in_fp32 = false;
    bool convert_input_output_precision = false;
    bool store_original_precision_as_rt_attribute = true;
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  empty_type_to_fuse_map,
                                                  keep_precision_sensitive_in_fp32,
                                                  convert_input_output_precision,
                                                  store_original_precision_as_rt_attribute);
    manager.run_passes(model);

    const auto& ops = model->get_ops();
    auto it = std::find_if(ops.begin(), ops.end(), [](const std::shared_ptr<Node>& node) {
        return op_util::is_constant(node);
    });

    ASSERT_TRUE(it != ops.end());
    const auto& new_rt_info = (*it)->get_rt_info();
    auto weightless_caching_attr_it = new_rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
    ASSERT_TRUE(weightless_caching_attr_it != new_rt_info.end());
}

// ConvertPrecision must release each old constant as soon as its consumers
// have been rewired to the freshly allocated replacement, instead of keeping
// all originals alive until the end of the constant-replacement loop.
//
// Detection strategy: build a chain
//     param -> Add(c0) -> Add(c1) -> Add(c2) -> Add(c3) -> Result
// and register an additional type_to_fuse handler for Add. The pass walks
// nodes in topological order, which yields
//     param, c0, Add0, c1, Add1, c2, Add2, c3, Add3, Result
// so by the time the loop reaches Add#i it has already visited (and tried to
// replace) c0..ci. With the fix in place every old constant c0..ci has been
// destroyed already, so only the not-yet-visited constants c_{i+1}..c_{N-1}
// (i.e. N-1-i of them) are still alive when the Add handler fires. Without
// the fix the local `ops` vector inside ConvertPrecision still owns every
// original constant for the entire pass, so the handler would observe all N
// constants alive at every Add visit.
TEST(TransformationTests, ConvertPrecision_ReleasesOldConstantsDuringLoop) {
    constexpr size_t kNumConsts = 4;

    auto param = std::make_shared<opset10::Parameter>(element::f32, Shape{4});
    std::vector<std::weak_ptr<ov::Node>> weak_consts;
    weak_consts.reserve(kNumConsts);

    std::shared_ptr<Node> chain = param;
    for (size_t i = 0; i < kNumConsts; ++i) {
        auto c = opset10::Constant::create(element::f32, Shape{4}, {1.0f + static_cast<float>(i), 2.0f, 3.0f, 4.0f});
        weak_consts.push_back(c);
        chain = std::make_shared<opset10::Add>(chain, c);
    }
    auto model = std::make_shared<Model>(OutputVector{chain}, ParameterVector{param});

    // Drop test-side strong refs from `chain` so the only owners of the
    // original constants are the model itself and, transitively,
    // ConvertPrecision's local `ops` vector while the pass is running.
    chain.reset();

    std::vector<size_t> alive_when_add_visited;
    alive_when_add_visited.reserve(kNumConsts);

    type_to_fuse_map handlers;
    handlers[opset10::Add::get_type_info_static()] =
        [&weak_consts, &alive_when_add_visited](const std::shared_ptr<Node>&, const precisions_map&) {
            size_t alive = 0;
            for (const auto& w : weak_consts) {
                if (!w.expired()) {
                    ++alive;
                }
            }
            alive_when_add_visited.push_back(alive);
            return false;
        };

    pass::Manager manager;
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}}, handlers);
    manager.run_passes(model);

    ASSERT_EQ(alive_when_add_visited.size(), kNumConsts);
    for (size_t i = 0; i < alive_when_add_visited.size(); ++i) {
        const size_t expected_alive = kNumConsts - 1 - i;
        EXPECT_EQ(alive_when_add_visited[i], expected_alive)
            << "At Add #" << i << " the test expected exactly " << expected_alive
            << " original f32 constant(s) still alive (the not-yet-visited ones), " << "but observed "
            << alive_when_add_visited[i] << ". A larger value means "
            << "ConvertPrecision is keeping already-replaced constants alive and " << "doubling peak memory.";
    }

    // Sanity: after the pass no f32 outputs remain in the converted model.
    ASSERT_FALSE(has_type<element::Type_t::f32>(model));
}

namespace {

DisabledPrecisionMap disabled_conversions_of(const std::shared_ptr<Node>& node) {
    const auto& rt_info = node->get_rt_info();
    const auto it = rt_info.find(DisablePrecisionConversion::get_type_info_static());
    return it == rt_info.end() ? DisabledPrecisionMap{}
                               : it->second.as<DisablePrecisionConversion>().m_disabled_precisions;
}

// ConvertPrecision(f32 -> f16) keeping the precision sensitive subgraphs in f32, so with AlignMixedFP32FP16Types. The
// comparator checks the presence of the rt_info keys of the reference only (DisablePrecisionConversion and
// DisableConstantFolding have no equality), and the names of the nodes feeding the Results only: the disabled
// conversions and constant folding are compared both ways, node by node, and so are the friendly names set on the
// reference.
class ConvertPrecisionNodeLocalKeptTest : public TransformationTestsF {
public:
    ConvertPrecisionNodeLocalKeptTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                      type_to_fuse_map{},
                                                      true);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        const auto ops = model->get_ordered_ops();
        const auto ref_ops = model_ref->get_ordered_ops();
        ASSERT_EQ(ops.size(), ref_ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            EXPECT_EQ(disabled_conversions_of(ops[i]), disabled_conversions_of(ref_ops[i])) << *ops[i];
            EXPECT_EQ(pass::constant_folding_is_disabled(ops[i]), pass::constant_folding_is_disabled(ref_ops[i]))
                << *ops[i];
            // a friendly name that is set differs from the unique name (as in UniqueNamesHolder::init_names)
            if (ref_ops[i]->get_friendly_name() != ref_ops[i]->get_name()) {
                EXPECT_EQ(ops[i]->get_friendly_name(), ref_ops[i]->get_friendly_name());
            }
        }
    }
};

}  // namespace

// A Constant kept in f32 with the node-local disable_conversion(node, f32, f16) mark, shared by a kept node and an
// unmarked one: it stays f32, the kept node reads it directly, and the unmarked one through an f32 -> f16 Convert.
TEST_F(ConvertPrecisionNodeLocalKeptTest, ConstantSharedWithUnmarkedConsumer) {
    {
        auto x = std::make_shared<v0::Parameter>(element::f32, Shape{1, 4});
        x->set_friendly_name("x");
        auto y = std::make_shared<v0::Parameter>(element::f32, Shape{1, 4});
        y->set_friendly_name("y");
        auto constant = v0::Constant::create(element::f32, Shape{4}, {1.0f, 2.0f, 3.0f, 4.0f});
        constant->set_friendly_name("constant");
        disable_conversion(constant, element::f32, element::f16);
        auto kept = std::make_shared<v1::Multiply>(x, constant);
        kept->set_friendly_name("kept");
        disable_conversion(kept, element::f32, element::f16);
        // an unmarked consumer of the kept node: a model output read through the inserted Convert would lose its
        // tensor names
        auto relu = std::make_shared<v0::Relu>(kept);
        relu->set_friendly_name("relu");
        auto unmarked = std::make_shared<v1::Add>(y, constant);
        unmarked->set_friendly_name("unmarked");
        model = std::make_shared<Model>(OutputVector{relu, unmarked}, ParameterVector{x, y});
    }
    {
        auto x = std::make_shared<v0::Parameter>(element::f16, Shape{1, 4});
        x->set_friendly_name("x");
        auto y = std::make_shared<v0::Parameter>(element::f16, Shape{1, 4});
        y->set_friendly_name("y");
        auto constant = v0::Constant::create(element::f32, Shape{4}, {1.0f, 2.0f, 3.0f, 4.0f});
        constant->set_friendly_name("constant");
        disable_conversion(constant, element::f32, element::f16);
        auto x_decompressed = std::make_shared<v0::Convert>(x, element::f32);
        x_decompressed->set_friendly_name("x_decompressed_to_f32");
        disable_conversion(x_decompressed, element::f32, element::f16);
        pass::disable_constant_folding(x_decompressed);
        auto kept = std::make_shared<v1::Multiply>(x_decompressed, constant);
        kept->set_friendly_name("kept");
        disable_conversion(kept, element::f32, element::f16);
        auto kept_compressed = std::make_shared<v0::Convert>(kept, element::f16);
        kept_compressed->set_friendly_name("kept_compressed_to_f16");
        pass::disable_constant_folding(kept_compressed);
        auto relu = std::make_shared<v0::Relu>(kept_compressed);
        relu->set_friendly_name("relu");
        auto constant_compressed = std::make_shared<v0::Convert>(constant, element::f16);
        constant_compressed->set_friendly_name("constant_compressed_to_f16");
        pass::disable_constant_folding(constant_compressed);
        auto unmarked = std::make_shared<v1::Add>(y, constant_compressed);
        unmarked->set_friendly_name("unmarked");
        model_ref = std::make_shared<Model>(OutputVector{relu, unmarked}, ParameterVector{x, y});
    }
}

// A node kept with the node-local mark feeding an unmarked node: AlignMixedFP32FP16Types inserts the Convert to f16
// between them, so that the model is valid; the kept node stays f32.
TEST_F(ConvertPrecisionNodeLocalKeptTest, NodeFeedsConvertedNode) {
    {
        auto x = std::make_shared<v0::Parameter>(element::f32, Shape{1, 4});
        x->set_friendly_name("x");
        auto q = std::make_shared<v0::Parameter>(element::f32, Shape{1, 4});
        q->set_friendly_name("q");
        auto relu = std::make_shared<v0::Relu>(x);
        relu->set_friendly_name("relu");
        disable_conversion(relu, element::f32, element::f16);
        auto multiply = std::make_shared<v1::Multiply>(q, relu);
        multiply->set_friendly_name("multiply");
        model = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{x, q});
    }
    {
        auto x = std::make_shared<v0::Parameter>(element::f16, Shape{1, 4});
        x->set_friendly_name("x");
        auto q = std::make_shared<v0::Parameter>(element::f16, Shape{1, 4});
        q->set_friendly_name("q");
        auto x_decompressed = std::make_shared<v0::Convert>(x, element::f32);
        x_decompressed->set_friendly_name("x_decompressed_to_f32");
        disable_conversion(x_decompressed, element::f32, element::f16);
        pass::disable_constant_folding(x_decompressed);
        auto relu = std::make_shared<v0::Relu>(x_decompressed);
        relu->set_friendly_name("relu");
        disable_conversion(relu, element::f32, element::f16);
        auto relu_compressed = std::make_shared<v0::Convert>(relu, element::f16);
        relu_compressed->set_friendly_name("relu_compressed_to_f16");
        pass::disable_constant_folding(relu_compressed);
        auto multiply = std::make_shared<v1::Multiply>(q, relu_compressed);
        multiply->set_friendly_name("multiply");
        model_ref = std::make_shared<Model>(OutputVector{multiply}, ParameterVector{x, q});
    }
}

namespace {

// The nodes of make_state that carry the node-local disable_conversion(node, f32, f16) mark, as
// DisableFP16CompForRopeAngles sets it
enum class KeptStateNodes {
    None,
    All,         // the initializer, the ReadValue, the update and the Assign
    AssignOnly,  // the consumers of the ReadValue (the update, the Multiply) and the Assign; no initializer
    ReadOnly,    // the initializer and the ReadValue, with no update nor Assign (a read-only state)
};

struct StateNodes {
    std::shared_ptr<op::util::Variable> variable;
    std::shared_ptr<Node> read_value;
    std::shared_ptr<Node> assign;  // null for a read-only state
};

// ReadValue(Constant 2049) -> Multiply(0.75), Assign(ReadValue + 1), with the kept nodes marked
StateNodes make_state(const std::string& id, KeptStateNodes kept, OutputVector& outputs, SinkVector& sinks) {
    StateNodes state;
    state.variable = std::make_shared<op::util::Variable>(op::util::VariableInfo{PartialShape{1}, element::f32, id});
    NodeVector marked;
    if (kept == KeptStateNodes::AssignOnly) {
        state.read_value = std::make_shared<op::v6::ReadValue>(state.variable);
    } else {
        auto initializer = v0::Constant::create(element::f32, Shape{1}, {2049.0f});
        state.read_value = std::make_shared<op::v6::ReadValue>(initializer, state.variable);
        marked.insert(marked.end(), {initializer, state.read_value});
    }
    if (kept != KeptStateNodes::ReadOnly) {
        auto one = v0::Constant::create(element::f32, Shape{}, {1.0f});
        auto next = std::make_shared<v1::Add>(state.read_value, one);
        state.assign = std::make_shared<op::v6::Assign>(next, state.variable);
        sinks.push_back(std::dynamic_pointer_cast<op::Sink>(state.assign));
        marked.insert(marked.end(), {one, next, state.assign});
    }
    auto scale = v0::Constant::create(element::f32, Shape{}, {0.75f});
    auto output = std::make_shared<v1::Multiply>(state.read_value, scale);
    outputs.push_back(output);
    if (kept == KeptStateNodes::AssignOnly) {
        // a ReadValue that is not kept gets no Convert to f16 in front of its consumers
        marked.insert(marked.end(), {scale, output});
    }
    if (kept != KeptStateNodes::None) {
        for (const auto& node : marked) {
            disable_conversion(node, element::f32, element::f16);
        }
    }
    return state;
}

// ConvertPrecision(f32 -> f16, or to another type) with the inputs and outputs converted, so the variables too
void convert_with_variables(const std::shared_ptr<Model>& model, element::Type type = element::f16) {
    pass::Manager manager;
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, type}}, type_to_fuse_map{}, true, true);
    manager.run_passes(model);
}

}  // namespace

// With the inputs and outputs converted, ConvertPrecision converts the variables too. A variable whose ReadValue and
// Assign are kept in f32 keeps its f32 type, as they do (an f16 variable read by an f32 ReadValue with an f32
// initializer fails validation); another variable is converted as before.
TEST(TransformationTests, ConvertPrecision_KeepsVariableOfKeptReadValueAndAssign) {
    OutputVector outputs;
    SinkVector sinks;
    const auto kept = make_state("kept", KeptStateNodes::All, outputs, sinks);
    const auto converted = make_state("converted", KeptStateNodes::None, outputs, sinks);
    auto model = std::make_shared<Model>(outputs, sinks, ParameterVector{});

    OV_ASSERT_NO_THROW(convert_with_variables(model));
    OV_ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    EXPECT_EQ(kept.variable->get_info().data_type, element::f32);
    EXPECT_EQ(kept.read_value->get_output_element_type(0), element::f32);
    EXPECT_EQ(kept.assign->get_input_element_type(0), element::f32);
    const auto initializer = ov::as_type_ptr<v0::Constant>(kept.read_value->get_input_node_shared_ptr(0));
    ASSERT_NE(initializer, nullptr);
    EXPECT_EQ(initializer->get_element_type(), element::f32);
    EXPECT_EQ(initializer->cast_vector<float>(), std::vector<float>{2049.0f});

    EXPECT_EQ(converted.variable->get_info().data_type, element::f16);
    EXPECT_EQ(converted.read_value->get_output_element_type(0), element::f16);
}

// One kept node of the variable is enough: the Assign, or the ReadValue of a read-only state. These are the forms that
// convert: a ReadValue that is not kept must not have an initializer or consumers that are not kept (they would be
// converted to f16, and it reads f32), and an Assign that is not kept would write f16 to the f32 variable.
TEST(TransformationTests, ConvertPrecision_KeepsVariableOfKeptReadValueOrAssign) {
    for (const auto kept_nodes : {KeptStateNodes::AssignOnly, KeptStateNodes::ReadOnly}) {
        SCOPED_TRACE(kept_nodes == KeptStateNodes::AssignOnly ? "Assign only" : "ReadValue of a read-only state");
        OutputVector outputs;
        SinkVector sinks;
        const auto kept = make_state("kept", kept_nodes, outputs, sinks);
        auto model = std::make_shared<Model>(outputs, sinks, ParameterVector{});

        OV_ASSERT_NO_THROW(convert_with_variables(model));
        OV_ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

        EXPECT_EQ(kept.variable->get_info().data_type, element::f32);
        EXPECT_EQ(kept.read_value->get_output_element_type(0), element::f32);
        if (kept.assign) {
            EXPECT_EQ(kept.assign->get_input_element_type(0), element::f32);
        }
    }
}

// The variable rule matches only the (f32, f16) entry that DisableFP16CompForRopeAngles sets: a ReadValue that carries
// only the disable_conversion(node, f16) mark (e.g. set by MarkSugraphsToKeepInMixedPrecision on a precision sensitive
// path) leaves its variable converted to f16 as before that rule, written by the f16 update of the unmarked Assign.
// Kept f32 for that mark, the variable would be written by an f16 update: the model would not validate.
TEST(TransformationTests, ConvertPrecision_ConvertsVariableOfReadValueWithoutF32ToF16Mark) {
    auto variable =
        std::make_shared<op::util::Variable>(op::util::VariableInfo{PartialShape{1}, element::f32, "state"});
    auto read_value = std::make_shared<op::v6::ReadValue>(variable);
    disable_conversion(read_value, element::f16);
    auto start = std::make_shared<v0::Parameter>(element::f32, PartialShape{1});
    auto next = std::make_shared<v1::Multiply>(start, v0::Constant::create(element::f32, Shape{}, {2.0f}));
    auto assign = std::make_shared<op::v6::Assign>(next, variable);
    auto model = std::make_shared<Model>(OutputVector{read_value}, SinkVector{assign}, ParameterVector{start});

    OV_ASSERT_NO_THROW(convert_with_variables(model));
    OV_ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    EXPECT_EQ(variable->get_info().data_type, element::f16);
    EXPECT_EQ(read_value->get_output_element_type(0), element::f16);
    EXPECT_EQ(assign->get_input_element_type(0), element::f16);
}

// The variable rule applies to f32 -> f16 only: under f32 -> bf16, the (f32, f16) mark does not keep the ReadValue and
// the Assign in f32 (the node filter removes only the f32 -> f16 entry), so their variable is converted to bf16 as an
// unmarked one. Kept f32, it would be read by a bf16 ReadValue and written by a bf16 update: the model would not
// validate.
TEST(TransformationTests, ConvertPrecision_ConvertsVariableOfKeptStateToBF16) {
    OutputVector outputs;
    SinkVector sinks;
    const auto kept = make_state("kept", KeptStateNodes::All, outputs, sinks);
    const auto converted = make_state("converted", KeptStateNodes::None, outputs, sinks);
    auto model = std::make_shared<Model>(outputs, sinks, ParameterVector{});

    OV_ASSERT_NO_THROW(convert_with_variables(model, element::bf16));
    OV_ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    for (const auto& state : {kept, converted}) {
        SCOPED_TRACE(state.variable->get_info().variable_id);
        EXPECT_EQ(state.variable->get_info().data_type, element::bf16);
        EXPECT_EQ(state.read_value->get_output_element_type(0), element::bf16);
        EXPECT_EQ(state.assign->get_input_element_type(0), element::bf16);
    }
}

// The variable rule keeps only an f32 variable: under {f32: f16, f64: f32}, an f64 variable whose ReadValue and Assign
// carry the (f32, f16) mark is converted to f32 as an unmarked one, since the mark removes only the f32 -> f16 entry of
// their map and they are converted to f32. Kept f64, it would be written by an f32 update: the model would not
// validate.
TEST(TransformationTests, ConvertPrecision_ConvertsNonF32VariableOfKeptState) {
    auto variable =
        std::make_shared<op::util::Variable>(op::util::VariableInfo{PartialShape{1}, element::f64, "state"});
    auto read_value = std::make_shared<op::v6::ReadValue>(variable);
    auto next = std::make_shared<v1::Multiply>(read_value, v0::Constant::create(element::f64, Shape{}, {2.0}));
    auto assign = std::make_shared<op::v6::Assign>(next, variable);
    disable_conversion(read_value, element::f32, element::f16);
    disable_conversion(assign, element::f32, element::f16);
    // An f32 tensor, so that the f32 -> f16 entry is used (ConvertPrecision drops the entries of unused types)
    auto input = std::make_shared<v0::Parameter>(element::f32, PartialShape{1});
    auto model = std::make_shared<Model>(OutputVector{next, input}, SinkVector{assign}, ParameterVector{input});

    pass::Manager manager;
    manager.register_pass<pass::ConvertPrecision>(
        precisions_map{{element::f32, element::f16}, {element::f64, element::f32}},
        type_to_fuse_map{},
        true,
        true);
    OV_ASSERT_NO_THROW(manager.run_passes(model));
    OV_ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    EXPECT_EQ(variable->get_info().data_type, element::f32);
    EXPECT_EQ(read_value->get_output_element_type(0), element::f32);
    EXPECT_EQ(assign->get_input_element_type(0), element::f32);
}
