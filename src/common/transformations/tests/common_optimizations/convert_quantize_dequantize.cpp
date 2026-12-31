// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/convert_quantize_dequantize.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <queue>
#include <string>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;

template <typename LowPrecision, typename T>
std::shared_ptr<Model> create_q_dq_function(const Shape& data_shape,
                                            float in_low,
                                            float in_high,
                                            float out_low,
                                            float out_high,
                                            const Shape& zero_point_shape,
                                            std::vector<T> zero_point_values, /*const bool zero_point_in_f32,*/
                                            const Shape& scale_shape,
                                            std::vector<float> scale_values,
                                            size_t levels,
                                            element::Type data_type,
                                            element::Type fq_type) {
    auto data = std::make_shared<opset1::Parameter>(data_type, data_shape);
    auto input_low = opset1::Constant::create(data_type, Shape{}, {in_low});
    auto input_high = opset1::Constant::create(data_type, Shape{}, {in_high});
    auto output_low = opset1::Constant::create(fq_type, Shape{}, {out_low});
    auto output_high = opset1::Constant::create(fq_type, Shape{}, {out_high});
    auto fq = std::make_shared<opset1::FakeQuantize>(data, input_low, input_high, output_low, output_high, levels);
    auto convert1 = std::make_shared<opset1::Convert>(fq, ov::element::from<LowPrecision>());
    auto convert2 = std::make_shared<opset1::Convert>(convert1, fq_type);
    const std::shared_ptr<Node> zero_point =
        ov::element::from<T>() == fq_type
            ? opset1::Constant::create(ov::element::from<T>(), zero_point_shape, zero_point_values)
            : std::dynamic_pointer_cast<Node>(std::make_shared<opset1::Convert>(
                  opset1::Constant::create(ov::element::from<T>(), zero_point_shape, zero_point_values),
                  fq_type));
    auto sub = std::make_shared<opset1::Subtract>(convert2, zero_point);
    auto scale = opset1::Constant::create(fq_type, scale_shape, scale_values);
    auto mul = std::make_shared<opset1::Multiply>(sub, scale);

    return std::make_shared<Model>(OutputVector{mul}, ParameterVector{data});
}

template <typename LowPrecision, typename T>
void positive_test(const Shape& data_shape,
                   float in_low,
                   float in_high,
                   float out_low,
                   float out_high,
                   const Shape& zero_point_shape,
                   std::vector<T> zero_point_values,
                   const Shape& scale_shape,
                   std::vector<float> scale_values,
                   size_t levels,
                   element::Type data_type,
                   element::Type fq_type) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    {
        f = create_q_dq_function<LowPrecision>(data_shape,
                                               in_low,
                                               in_high,
                                               out_low,
                                               out_high,
                                               zero_point_shape,
                                               zero_point_values,
                                               scale_shape,
                                               scale_values,
                                               levels,
                                               data_type,
                                               fq_type);

        pass::Manager m;
        m.register_pass<ov::pass::InitNodeInfo>();
        m.register_pass<ov::pass::ConvertQuantizeDequantize>();
        m.register_pass<ov::pass::ConstantFolding>();
        m.run_passes(f);

        OV_ASSERT_NO_THROW(check_rt_info(f));
    }

    {
        auto data = std::make_shared<opset1::Parameter>(data_type, data_shape);
        auto input_low = opset1::Constant::create(data_type, Shape{}, {in_low});
        auto input_high = opset1::Constant::create(data_type, Shape{}, {in_high});
        auto output_low =
            opset1::Constant::create(fq_type, Shape{}, {(out_low - zero_point_values[0]) * scale_values[0]});
        auto output_high =
            opset1::Constant::create(fq_type, Shape{}, {(out_high - zero_point_values[0]) * scale_values[0]});
        auto fq = std::make_shared<opset1::FakeQuantize>(data, input_low, input_high, output_low, output_high, levels);
        if (data_type == fq_type) {
            f_ref = std::make_shared<Model>(OutputVector{fq}, ParameterVector{data});
        } else {
            auto convert_out = std::make_shared<opset1::Convert>(fq, fq_type);
            f_ref = std::make_shared<Model>(OutputVector{convert_out}, ParameterVector{data});
        }
    }

    auto res = compare_functions(f, f_ref);
    ASSERT_TRUE(res.first) << res.second;
}

TEST(TransformationTests, ConvertQuantizeDequantizeINT8WithINT8ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<int8_t> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    positive_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeINT8WithFP32ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<float> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    positive_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeUINT8WithUINT8ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = 0;
    float out_high = 255;
    Shape zero_point_shape{};
    std::vector<uint8_t> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    positive_test<uint8_t>(data_shape,
                           in_low,
                           in_high,
                           out_low,
                           out_high,
                           zero_point_shape,
                           zero_point_values,
                           scale_shape,
                           scale_values,
                           levels,
                           element::f32,
                           element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeUINT8WithFP32ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = 0;
    float out_high = 255;
    Shape zero_point_shape{};
    std::vector<float> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    positive_test<uint8_t>(data_shape,
                           in_low,
                           in_high,
                           out_low,
                           out_high,
                           zero_point_shape,
                           zero_point_values,
                           scale_shape,
                           scale_values,
                           levels,
                           element::f32,
                           element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeINT8WithINT8ZeroPointMixedFP16) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<int8_t> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    positive_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f16,
                          element::f32);
}

template <typename LowPrecision, typename T>
void negative_test(const Shape& data_shape,
                   float in_low,
                   float in_high,
                   float out_low,
                   float out_high,
                   const Shape& zero_point_shape,
                   std::vector<T> zero_point_values,
                   const Shape& scale_shape,
                   std::vector<float> scale_values,
                   size_t levels,
                   element::Type data_type,
                   element::Type fq_type) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    {
        f = create_q_dq_function<LowPrecision>(data_shape,
                                               in_low,
                                               in_high,
                                               out_low,
                                               out_high,
                                               zero_point_shape,
                                               zero_point_values,
                                               scale_shape,
                                               scale_values,
                                               levels,
                                               data_type,
                                               fq_type);
        pass::Manager m;
        m.register_pass<ov::pass::InitNodeInfo>();
        m.register_pass<ov::pass::ConvertQuantizeDequantize>();
        m.run_passes(f);
        OV_ASSERT_NO_THROW(check_rt_info(f));
    }

    {
        // negative test so the transformation does not fire and reference is the same graph as original
        f_ref = create_q_dq_function<LowPrecision>(data_shape,
                                                   in_low,
                                                   in_high,
                                                   out_low,
                                                   out_high,
                                                   zero_point_shape,
                                                   zero_point_values,
                                                   scale_shape,
                                                   scale_values,
                                                   levels,
                                                   data_type,
                                                   fq_type);
    }
    auto res = compare_functions(f, f_ref);
    ASSERT_TRUE(res.first) << res.second;
}

TEST(TransformationTests, ConvertQuantizeDequantizeZeroPointNotBroadcastableWithINT8ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{1, 1, 1, 1};
    std::vector<int8_t> zero_point_values{2};
    Shape scale_shape{1};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    negative_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeZeroPointNotBroadcastableWithFP32ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{1, 1, 1, 1};
    std::vector<float> zero_point_values{2};
    Shape scale_shape{1};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    negative_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeScaleNotBroadcastableWithINT8ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<int8_t> zero_point_values{2};
    Shape scale_shape{1, 1, 1, 1};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    negative_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeScaleNotBroadcastableWithFP32ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<float> zero_point_values{2};
    Shape scale_shape{1, 1, 1, 1};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    negative_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeInvalidLevelsWithINT8ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<int8_t> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 127;

    negative_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeInvalidLevelsWithFP32ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<float> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 127;

    negative_test<int8_t>(data_shape,
                          in_low,
                          in_high,
                          out_low,
                          out_high,
                          zero_point_shape,
                          zero_point_values,
                          scale_shape,
                          scale_values,
                          levels,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeInvalidOutLowOutHighWithUINT8ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    // (-128, 127) are invalid for uin8_t data type
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<uint8_t> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    negative_test<uint8_t>(data_shape,
                           in_low,
                           in_high,
                           out_low,
                           out_high,
                           zero_point_shape,
                           zero_point_values,
                           scale_shape,
                           scale_values,
                           levels,
                           element::f32,
                           element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeInvalidOutLowOutHighWithFP32ZeroPoint) {
    std::shared_ptr<Model> f(nullptr), f_ref(nullptr);
    Shape data_shape{3, 1, 2};
    float in_low = 0;
    float in_high = 5;
    // (-128, 127) are invalid for uin8_t data type
    float out_low = -128;
    float out_high = 127;
    Shape zero_point_shape{};
    std::vector<float> zero_point_values{2};
    Shape scale_shape{};
    std::vector<float> scale_values{3};
    size_t levels = 256;

    negative_test<uint8_t>(data_shape,
                           in_low,
                           in_high,
                           out_low,
                           out_high,
                           zero_point_shape,
                           zero_point_values,
                           scale_shape,
                           scale_values,
                           levels,
                           element::f32,
                           element::f32);
}

// The scale broadcasts the data up ([7, 1] -> [7, 4]); folding it into the FakeQuantize ranges would drop the
// broadcast.
TEST(TransformationTests, ConvertQuantizeDequantizeScaleBroadcastsDataUp) {
    negative_test<int8_t>(Shape{7, 1},
                          0,
                          5,
                          -128,
                          127,
                          Shape{},
                          std::vector<float>{2},
                          Shape{4},
                          std::vector<float>{3, 3, 3, 3},
                          256,
                          element::f32,
                          element::f32);
}

TEST(TransformationTests, ConvertQuantizeDequantizeZeroPointBroadcastsDataUp) {
    negative_test<int8_t>(Shape{7, 1},
                          0,
                          5,
                          -128,
                          127,
                          Shape{4},
                          std::vector<float>{1, 2, 3, 4},
                          Shape{},
                          std::vector<float>{3},
                          256,
                          element::f32,
                          element::f32);
}

// Same rank, the scale broadcasts the dimension of size 1.
TEST(TransformationTests, ConvertQuantizeDequantizeScaleBroadcastsDataUpSameRank) {
    negative_test<int8_t>(Shape{7, 1},
                          0,
                          5,
                          -128,
                          127,
                          Shape{},
                          std::vector<float>{2},
                          Shape{1, 4},
                          std::vector<float>{3, 3, 3, 3},
                          256,
                          element::f32,
                          element::f32);
}

class ConvertQuantizeDequantizeBroadcastTests : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::ConvertQuantizeDequantize>();
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::shared_ptr<Node> make_fq(const Output<Node>& data,
                                         const std::shared_ptr<Node>& out_low,
                                         const std::shared_ptr<Node>& out_high) {
        return std::make_shared<opset1::FakeQuantize>(data,
                                                      opset1::Constant::create(element::f32, Shape{}, {0.f}),
                                                      opset1::Constant::create(element::f32, Shape{}, {5.f}),
                                                      out_low,
                                                      out_high,
                                                      256);
    }

    static std::shared_ptr<Node> make_q_dq(const Output<Node>& data, const Output<Node>& scale) {
        auto fq = make_fq(data,
                          opset1::Constant::create(element::f32, Shape{}, {-128.f}),
                          opset1::Constant::create(element::f32, Shape{}, {127.f}));
        auto convert1 = std::make_shared<opset1::Convert>(fq, element::i8);
        auto convert2 = std::make_shared<opset1::Convert>(convert1, element::f32);
        return std::make_shared<opset1::Multiply>(convert2, scale);
    }
};

// Equal partial shapes do not prove that the data is not broadcast up when the scale has a dynamic dimension:
// data [1, 4] and scale [7, 1] give [7, 4] at runtime. The transformation must not fire (model_ref stays the model).
TEST_F(ConvertQuantizeDequantizeBroadcastTests, DynamicScaleIsNotConverted) {
    auto data = std::make_shared<opset1::Parameter>(element::f32, PartialShape{{1, 7}, 4});
    auto scale = std::make_shared<opset1::Parameter>(element::f32, PartialShape{{1, 7}, 1});
    model = std::make_shared<Model>(OutputVector{make_q_dq(data, scale)}, ParameterVector{data, scale});
}

// Positive control: the data shape is kept, so the scale is folded into the FakeQuantize output ranges.
TEST_F(ConvertQuantizeDequantizeBroadcastTests, ScaleMatchesTrailingDataDim) {
    const Shape data_shape{7, 4};
    const std::vector<float> scale_values{1, 2, 3, 4};
    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, data_shape);
        auto scale = opset1::Constant::create(element::f32, Shape{4}, scale_values);
        model = std::make_shared<Model>(OutputVector{make_q_dq(data, scale)}, ParameterVector{data});
    }
    {
        auto data = std::make_shared<opset1::Parameter>(element::f32, data_shape);
        std::vector<float> out_low, out_high;
        for (const auto value : scale_values) {
            out_low.push_back(-128.f * value);
            out_high.push_back(127.f * value);
        }
        auto fq = make_fq(data,
                          opset1::Constant::create(element::f32, Shape{4}, out_low),
                          opset1::Constant::create(element::f32, Shape{4}, out_high));
        model_ref = std::make_shared<Model>(OutputVector{fq}, ParameterVector{data});
    }
}
