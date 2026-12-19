// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/arm/pass/deconv_1d_decomposition.hpp"

#include <gtest/gtest.h>
#include <sstream>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"

// extra ops used to build explicit expected graph
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/reverse.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/reference/convolution.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov::intel_cpu;

namespace ov::test {
namespace {
// Small helpers to keep expected-graph construction concise
inline std::shared_ptr<ov::op::v0::Constant> c0_i32() { return ov::op::v0::Constant::create(ov::element::i32, {}, {0}); }
inline std::shared_ptr<ov::op::v0::Constant> c1_i32() { return ov::op::v0::Constant::create(ov::element::i32, {}, {1}); }
inline std::shared_ptr<ov::op::v0::Constant> c2_i32() { return ov::op::v0::Constant::create(ov::element::i32, {}, {2}); }
inline std::shared_ptr<ov::op::v0::Constant> c_1_i32() { return ov::op::v0::Constant::create(ov::element::i32, {}, {-1}); }
inline std::shared_ptr<ov::op::v0::Constant> c1_1d() { return ov::op::v0::Constant::create(ov::element::i32, {1}, {1}); }
inline std::shared_ptr<ov::op::v0::Constant> c0_1d() { return ov::op::v0::Constant::create(ov::element::i32, {1}, {0}); }
inline std::shared_ptr<ov::op::v0::Constant> c3_1d() { return ov::op::v0::Constant::create(ov::element::i32, {1}, {3}); }
inline std::shared_ptr<ov::op::v0::Constant> c_1_1d() { return ov::op::v0::Constant::create(ov::element::i32, {1}, {-1}); }
inline ov::Output<ov::Node> make1d(const ov::Output<ov::Node>& scalar) {
    return ov::op::util::make_try_fold<ov::op::v0::Unsqueeze>(scalar, c0_i32());
}
inline ov::Output<ov::Node> concat0(const std::vector<ov::Output<ov::Node>>& dims) {
    if (dims.size() == 1) return dims[0];
    return ov::op::util::make_try_fold<ov::op::v0::Concat>(dims, 0);
}
inline ov::Output<ov::Node> shape_of_i32(const ov::Output<ov::Node>& node) {
    return ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(node, ov::element::i32);
}
inline ov::Output<ov::Node> gather_dim(const ov::Output<ov::Node>& shape, int idx) {
    auto idx_c = ov::op::v0::Constant::create(ov::element::i32, {}, {idx});
    return ov::op::util::make_try_fold<ov::op::v8::Gather>(shape, idx_c, c0_i32());
}
}  // namespace

struct DeconvTestParams {
    ov::PartialShape input_shape;
    ov::Shape weights_shape;
    size_t stride = 1;
    ov::op::PadType pad_type = ov::op::PadType::EXPLICIT;
    bool expect_transformation = true;
    bool with_output_shape = false;  // Test 3-input variant
    std::vector<float> weight_values{1.0f};
    bool check_accuracy = false;
    bool dynamic_weights = false;
    int64_t output_size = 0;  // value of output_shape, -1 makes it a parameter
    ptrdiff_t pad = 0;        // pads_begin and pads_end
    bool dynamic_output_shape_length = false;
    bool dynamic_output_shape_rank = false;
    // give the deconvolution an output of dynamic rank, which core doesn't infer by itself
    bool dynamic_output_rank = false;
    // the plugin narrows an i64 output_shape to i32 before the pass runs
    bool narrowed_output_shape = false;
};

class DeconvDecomposition1DTest : public TransformationTestsF, public ::testing::WithParamInterface<DeconvTestParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<DeconvTestParams>& obj) {
        const auto& p = obj.param;
        std::ostringstream result;
        result << "IS=" << p.input_shape << "_WS=" << p.weights_shape << "_S=" << p.stride << "_PT=" << p.pad_type
               << "_WithOS=" << p.with_output_shape << "_OS=" << p.output_size << "_Pad=" << p.pad
               << "_DynamicOSLength=" << p.dynamic_output_shape_length
               << "_DynamicOSRank=" << p.dynamic_output_shape_rank << "_DynamicOutputRank=" << p.dynamic_output_rank
               << "_NarrowedOS=" << p.narrowed_output_shape << "_DynamicWeights=" << p.dynamic_weights
               << "_ExpectTransf=" << p.expect_transformation;
        return result.str();
    }
    static ov::PartialShape output_shape_of_parameter(const DeconvTestParams& p) {
        if (p.dynamic_output_shape_rank) {
            return ov::PartialShape::dynamic();
        }
        return ov::PartialShape{p.dynamic_output_shape_length ? ov::Dimension::dynamic() : ov::Dimension(1)};
    }
    static std::shared_ptr<ov::Model> buildExpectedModel(const DeconvTestParams& p) {
        // Only 1D (rank-3) cases are expected to transform
        if (p.input_shape.size() != 3)
            return nullptr;

        auto input_e = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, p.input_shape);
        ov::Output<ov::Node> weights_e;
        ov::ParameterVector parameters{input_e};
        if (p.dynamic_weights) {
            auto weights_parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, p.weights_shape);
            weights_e = weights_parameter;
            parameters.push_back(weights_parameter);
        } else {
            weights_e = ov::op::v0::Constant::create(ov::element::f32, p.weights_shape, p.weight_values);
        }

        auto zero_scalar = c0_i32();
        auto one_scalar = c1_i32();
        auto two_scalar = c2_i32();
        auto minus_one = c_1_i32();

        auto one_const = c1_1d();
        auto zero_1d = c0_1d();
        auto three_1d = c3_1d();

        // Reshape input [N, C, L] -> [N, C, L, 1]
        auto shape_of_input = shape_of_i32(input_e);
        auto N_node = make1d(gather_dim(shape_of_input, 0));
        auto C_in_node = make1d(gather_dim(shape_of_input, 1));
        auto L_node = make1d(gather_dim(shape_of_input, 2));
        auto input_4d_pattern = concat0({N_node, C_in_node, L_node, one_const});
        ov::Output<ov::Node> result = std::make_shared<ov::op::v1::Reshape>(input_e, input_4d_pattern, false);

        // Optional upsampling for stride > 1
        if (p.stride > 1) {
            auto stride_const = ov::op::v0::Constant::create(ov::element::i32, {}, {static_cast<int32_t>(p.stride)});
            auto stride_const_1d = ov::op::v0::Constant::create(ov::element::i32, {1}, {static_cast<int32_t>(p.stride)});

            auto L_minus_1 = ov::op::util::make_try_fold<ov::op::v1::Add>(L_node, c_1_1d());
            auto L_minus_1_times_stride = ov::op::util::make_try_fold<ov::op::v1::Multiply>(L_minus_1, stride_const_1d);
            auto upsampled_L_node = ov::op::util::make_try_fold<ov::op::v1::Add>(L_minus_1_times_stride, one_const);

            auto zero_shape = concat0({N_node, C_in_node, upsampled_L_node, one_const});
            auto zero_value = ov::op::v0::Constant::create(result.get_element_type(), {}, {0});
            auto zero_tensor = std::make_shared<ov::op::v3::Broadcast>(zero_value, zero_shape);

            auto L_scalar = ov::op::util::make_try_fold<ov::op::v0::Squeeze>(L_node, c0_i32());
            auto range = ov::op::util::make_try_fold<ov::op::v4::Range>(c0_i32(), L_scalar, c1_i32(), ov::element::i32);
            auto indices = ov::op::util::make_try_fold<ov::op::v1::Multiply>(range, stride_const);

            auto N_times_C_in = ov::op::util::make_try_fold<ov::op::v1::Multiply>(N_node, C_in_node);
            auto input_3d_shape = concat0({N_times_C_in, L_node, one_const});
            auto input_3d = std::make_shared<ov::op::v1::Reshape>(result, input_3d_shape, true);

            auto zero_3d_shape = concat0({N_times_C_in, upsampled_L_node, one_const});
            auto zero_3d = std::make_shared<ov::op::v1::Reshape>(zero_tensor, zero_3d_shape, true);
            auto scatter = std::make_shared<ov::op::v3::ScatterUpdate>(zero_3d, indices, input_3d, one_scalar);

            auto upsampled_4d_shape = concat0({N_node, C_in_node, upsampled_L_node, one_const});
            result = std::make_shared<ov::op::v1::Reshape>(scatter, upsampled_4d_shape, false);
        }

        // Padding computation mirrors the pass for tested cases (symmetric pads from p.pad, dilation 1, no
        // output_padding)
        auto i32_scalar = [](int32_t value) {
            return ov::op::v0::Constant::create(ov::element::i32, {}, {value});
        };
        auto shape_of_weights = shape_of_i32(weights_e);
        auto K_dyn = ov::op::util::make_try_fold<ov::op::v8::Gather>(shape_of_weights, c2_i32(), c0_i32());
        auto K_minus_1 = ov::op::util::make_try_fold<ov::op::v1::Add>(K_dyn, minus_one);
        auto kernel_span = ov::op::util::make_try_fold<ov::op::v1::Multiply>(K_minus_1, i32_scalar(1));

        ov::Output<ov::Node> begin = zero_scalar;
        ov::Output<ov::Node> pad_right_dyn;
        ov::Output<ov::Node> output_size;
        // output_shape is a parameter (-1) or a constant 0, or the pads can remove the whole output
        const bool output_may_be_empty = p.with_output_shape ? p.output_size <= 0 : p.pad > 0;

        auto L_minus_1 = ov::op::util::make_try_fold<ov::op::v1::Add>(gather_dim(shape_of_input, 2), minus_one);
        auto L_minus_1_times_stride =
            ov::op::util::make_try_fold<ov::op::v1::Multiply>(L_minus_1, i32_scalar(static_cast<int32_t>(p.stride)));
        auto upsampled_L = ov::op::util::make_try_fold<ov::op::v1::Add>(L_minus_1_times_stride, one_scalar);
        const auto pad = static_cast<int32_t>(p.pad);
        auto full_size = ov::op::util::make_try_fold<ov::op::v1::Add>(upsampled_L, kernel_span);

        if (p.with_output_shape) {
            ov::Output<ov::Node> output_shape_e;
            if (p.output_size < 0) {
                const auto shape = output_shape_of_parameter(p);
                parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i64, shape));
                output_shape_e = parameters.back();
            } else {
                output_shape_e = ov::op::v0::Constant::create(ov::element::i64, {1}, {p.output_size});
            }
            auto narrowed = output_shape_e;
            if (p.narrowed_output_shape) {
                narrowed = std::make_shared<ov::op::v0::Convert>(output_shape_e, ov::element::i32);
            }
            auto output_shape_i32 = ov::op::util::make_try_fold<ov::op::v0::Convert>(narrowed, ov::element::i32);
            ov::Output<ov::Node> one_element =
                ov::op::util::make_try_fold<ov::op::v1::Reshape>(output_shape_i32, c1_1d(), false);
            if (p.output_size < 0) {
                // range check on the value from before the narrowing
                auto as_float = std::make_shared<ov::op::v0::Convert>(output_shape_e, ov::element::f32);
                auto value = std::make_shared<ov::op::v1::Reshape>(as_float, c1_1d(), false);
                auto lower = ov::op::v0::Constant::create(ov::element::f32, {}, {0.f});
                auto upper = ov::op::v0::Constant::create(ov::element::f32, {}, {1073741824.f});
                auto out_of_range =
                    std::make_shared<ov::op::v1::LogicalOr>(std::make_shared<ov::op::v1::Less>(value, lower),
                                                            std::make_shared<ov::op::v1::GreaterEqual>(value, upper));
                auto size = std::make_shared<ov::op::v1::Multiply>(
                    std::make_shared<ov::op::v0::Convert>(out_of_range, ov::element::i32),
                    minus_one);
                auto checked = std::make_shared<ov::op::v3::Broadcast>(c0_i32(), size);
                one_element = std::make_shared<ov::op::v1::Add>(one_element, shape_of_i32(checked));
            }
            output_size = gather_dim(one_element, 0);

            if (p.pad_type == ov::op::PadType::SAME_UPPER || p.pad_type == ov::op::PadType::SAME_LOWER) {
                auto full_size_padded = ov::op::util::make_try_fold<ov::op::v1::Add>(full_size, i32_scalar(0));
                auto excess = ov::op::util::make_try_fold<ov::op::v1::Subtract>(full_size_padded, output_size);
                auto total = ov::op::util::make_try_fold<ov::op::v1::Maximum>(excess, zero_scalar);
                begin = ov::op::util::make_try_fold<ov::op::v1::Divide>(total, two_scalar, true);
                if (p.pad_type == ov::op::PadType::SAME_UPPER) {
                    begin = ov::op::util::make_try_fold<ov::op::v1::Subtract>(total, begin);
                }
            }

        } else {
            begin = i32_scalar(pad);
            output_size = ov::op::util::make_try_fold<ov::op::v1::Add>(full_size, i32_scalar(-2 * pad));
        }
        begin = ov::op::util::make_try_fold<ov::op::v1::Minimum>(begin, full_size);
        auto conv_output_size = output_size;
        if (output_may_be_empty) {
            conv_output_size = ov::op::util::make_try_fold<ov::op::v1::Maximum>(output_size, one_scalar);
        }
        auto end = ov::op::util::make_try_fold<ov::op::v1::Add>(begin, conv_output_size);
        pad_right_dyn = ov::op::util::make_try_fold<ov::op::v1::Subtract>(end, upsampled_L);
        auto pad_left_dyn = ov::op::util::make_try_fold<ov::op::v1::Subtract>(kernel_span, begin);

        auto pad_left_1d = make1d(pad_left_dyn);
        auto pad_right_1d = make1d(pad_right_dyn);
        auto pads_begin_dyn = concat0({zero_1d, zero_1d, pad_left_1d, zero_1d});
        auto pads_end_dyn = concat0({zero_1d, zero_1d, pad_right_1d, zero_1d});

        auto pad_value = ov::op::v0::Constant::create(result.get_element_type(), {}, {0});
        result = std::make_shared<ov::op::v12::Pad>(result,
                                                    pads_begin_dyn,
                                                    pads_end_dyn,
                                                    pad_value,
                                                    ov::op::PadMode::CONSTANT);

        ov::Output<ov::Node> weights_reversed;
        if (p.dynamic_weights) {
            auto weights_4d_shape = concat0({shape_of_weights, c1_1d()});
            auto weights_4d = std::make_shared<ov::op::v1::Reshape>(weights_e, weights_4d_shape, false);
            auto transpose_order = ov::op::v0::Constant::create(ov::element::i32, {4}, {1, 0, 2, 3});
            auto weights_transposed = std::make_shared<ov::op::v1::Transpose>(weights_4d, transpose_order);
            auto reverse_axes = ov::op::v0::Constant::create(ov::element::i32, {1}, {2});
            weights_reversed = std::make_shared<ov::op::v1::Reverse>(weights_transposed,
                                                                     reverse_axes,
                                                                     ov::op::v1::Reverse::Mode::INDEX);
        } else {
            const auto in_channels = p.weights_shape[0];
            const auto out_channels = p.weights_shape[1];
            const auto kernel_size = p.weights_shape[2];
            std::vector<float> expected_weights(in_channels * out_channels * kernel_size);
            for (size_t in = 0; in < in_channels; ++in) {
                for (size_t out = 0; out < out_channels; ++out) {
                    for (size_t k = 0; k < kernel_size; ++k) {
                        const auto src = (in * out_channels + out) * kernel_size + (kernel_size - 1 - k);
                        const auto dst = (out * in_channels + in) * kernel_size + k;
                        expected_weights[dst] = p.weight_values.size() == 1 ? p.weight_values[0] : p.weight_values[src];
                    }
                }
            }
            weights_reversed = ov::op::v0::Constant::create(ov::element::f32,
                                                            ov::Shape{out_channels, in_channels, kernel_size, 1},
                                                            expected_weights);
        }

        // 2D Convolution
        ov::Strides conv_strides{1, 1};
        ov::CoordinateDiff conv_pads_begin{0, 0};
        ov::CoordinateDiff conv_pads_end{0, 0};
        ov::Strides conv_dilations{1, 1};
        auto conv = std::make_shared<ov::op::v1::Convolution>(result,
                                                              weights_reversed,
                                                              conv_strides,
                                                              conv_pads_begin,
                                                              conv_pads_end,
                                                              conv_dilations,
                                                              ov::op::PadType::EXPLICIT);

        // Reshape back to 3D using first 3 dims of conv shape
        auto conv_shape = ov::op::util::make_try_fold<ov::op::v3::ShapeOf>(conv, ov::element::i32);
        auto output_3d_shape = ov::op::util::make_try_fold<ov::op::v8::Slice>(conv_shape, zero_1d, three_1d, one_const);
        ov::Output<ov::Node> output_3d = std::make_shared<ov::op::v1::Reshape>(conv, output_3d_shape, false);
        if (output_may_be_empty) {
            auto length_axis = ov::op::v0::Constant::create(ov::element::i32, {1}, {2});
            // fails for a negative output_size
            auto checked = ov::op::util::make_try_fold<ov::op::v3::Broadcast>(c0_i32(), make1d(output_size));
            output_3d =
                std::make_shared<ov::op::v8::Slice>(output_3d, zero_1d, shape_of_i32(checked), one_const, length_axis);
        }

        return std::make_shared<ov::Model>(ov::OutputVector{output_3d}, parameters);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& p = GetParam();
        const auto rank = p.input_shape.size();

        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, p.input_shape);
        std::shared_ptr<ov::Node> weights;
        ov::ParameterVector parameters{input};
        if (p.dynamic_weights) {
            auto weights_parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, p.weights_shape);
            weights = weights_parameter;
            parameters.push_back(weights_parameter);
        } else {
            weights = ov::op::v0::Constant::create(ov::element::f32, p.weights_shape, p.weight_values);
        }

        // Create strides/pads based on dimensionality (3D vs 4D)
        ov::Strides strides = (rank == 3) ? ov::Strides{p.stride} : ov::Strides{1, 1};
        ov::CoordinateDiff pads = (rank == 3) ? ov::CoordinateDiff{p.pad} : ov::CoordinateDiff{0, 0};
        ov::Strides dilations = (rank == 3) ? ov::Strides{1} : ov::Strides{1, 1};

        std::shared_ptr<ov::Node> deconv;
        if (p.with_output_shape) {
            // Test 3-input variant with explicit output shape (only spatial dimensions)
            std::shared_ptr<ov::Node> output_shape;
            if (p.output_size < 0) {
                const auto shape = output_shape_of_parameter(p);
                parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i64, shape));
                output_shape = parameters.back();
            } else {
                output_shape = ov::op::v0::Constant::create(ov::element::i64, {1}, {p.output_size});
            }
            if (p.narrowed_output_shape) {
                output_shape = std::make_shared<ov::op::v0::Convert>(output_shape, ov::element::i32);
            }
            deconv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(input,
                                                                           weights,
                                                                           output_shape,
                                                                           strides,
                                                                           pads,
                                                                           pads,
                                                                           dilations,
                                                                           p.pad_type);
        } else {
            // Test 2-input variant
            deconv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(input,
                                                                           weights,
                                                                           strides,
                                                                           pads,
                                                                           pads,
                                                                           dilations,
                                                                           p.pad_type);
        }

        if (p.dynamic_output_rank) {
            deconv->set_output_type(0, ov::element::f32, ov::PartialShape::dynamic());
        }

        model = std::make_shared<ov::Model>(ov::OutputVector{deconv}, parameters);

        if (p.expect_transformation && rank == 3) {
            model_ref = buildExpectedModel(p);
        }

        if (p.expect_transformation) {
            comparator.enable(FunctionsComparator::CONST_VALUES);
            comparator.enable(FunctionsComparator::ATTRIBUTES);
        }
        manager.register_pass<Deconv1DDecomposition>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        const auto& p = GetParam();
        if (!p.check_accuracy || HasFailure()) {
            return;
        }

        std::shared_ptr<ov::op::v1::Convolution> conv;
        for (const auto& op : model->get_ordered_ops()) {
            if (const auto candidate = ov::as_type_ptr<ov::op::v1::Convolution>(op)) {
                ASSERT_EQ(conv, nullptr);
                conv = candidate;
            }
        }
        ASSERT_NE(conv, nullptr);
        auto inputs_model = std::make_shared<ov::Model>(ov::OutputVector{conv->input_value(0), conv->input_value(1)},
                                                        model->get_parameters());
        ov::Tensor input(ov::element::f32, p.input_shape.to_shape());
        for (size_t i = 0; i < input.get_size(); ++i) {
            input.data<float>()[i] = static_cast<float>(i + 1);
        }
        ov::TensorVector conv_inputs{ov::Tensor(ov::element::f32, conv->get_input_shape(0)),
                                     ov::Tensor(ov::element::f32, conv->get_input_shape(1))};
        ASSERT_TRUE(inputs_model->evaluate(conv_inputs, {input}));

        const auto output_shape = model->get_output_shape(0);
        const auto conv_shape = conv->get_output_shape(0);
        ASSERT_EQ(conv_shape.size(), 4);
        ASSERT_EQ(conv_shape.back(), 1);
        ASSERT_EQ(ov::shape_size(output_shape), ov::shape_size(conv_shape));
        ASSERT_EQ(p.weight_values.size(), ov::shape_size(p.weights_shape));
        std::vector<float> actual(ov::shape_size(conv_shape));
        std::vector<float> expected(ov::shape_size(output_shape));
        ov::reference::convolution(conv_inputs[0].data<float>(),
                                   conv_inputs[1].data<float>(),
                                   actual.data(),
                                   conv_inputs[0].get_shape(),
                                   conv_inputs[1].get_shape(),
                                   conv_shape,
                                   conv->get_strides(),
                                   conv->get_dilations(),
                                   conv->get_pads_begin(),
                                   conv->get_pads_end());
        ov::reference::convolution_backprop_in(input.data<float>(),
                                               p.weight_values.data(),
                                               expected.data(),
                                               input.get_shape(),
                                               p.weights_shape,
                                               output_shape,
                                               ov::Strides{1},
                                               ov::Strides{1},
                                               ov::CoordinateDiff{0},
                                               ov::CoordinateDiff{0},
                                               ov::Strides{p.stride},
                                               ov::CoordinateDiff{0});
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-5f) << "output index " << i;
        }
    }
};

TEST_P(DeconvDecomposition1DTest, CompareFunctions) {}

INSTANTIATE_TEST_SUITE_P(
    DeconvDecomposition1DTests,
    DeconvDecomposition1DTest,
    ::testing::Values(
        // 3D Static tests (2-input variant)
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         false},
        // 3D Static tests (3-input variant), output shape larger and smaller than natural (104)
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         110},
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         90},
        // 3D Dynamic tests
        DeconvTestParams{ov::PartialShape{1, 2, -1}, ov::Shape{2, 2, 3}, 1, ov::op::PadType::EXPLICIT, true, false},
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         false},
        DeconvTestParams{ov::PartialShape{1, 128, ov::Dimension::dynamic()},
                         ov::Shape{128, 64, 5},
                         2,
                         ov::op::PadType::SAME_UPPER,
                         true,
                         false},
        // 3D Dynamic tests (3-input variant)
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         2,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         205},
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         2,
                         ov::op::PadType::SAME_UPPER,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         200},
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         2,
                         ov::op::PadType::SAME_LOWER,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         200},
        // empty output
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         0},
        // empty output from the pads, without output_shape
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         false,
                         {1.0f},
                         false,
                         false,
                         0,
                         52},
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         false,
                         {1.0f},
                         false,
                         false,
                         0,
                         52},
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         -1,
                         0,
                         true},
        // output_shape known only at inference time
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         -1},
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         -1},
        DeconvTestParams{ov::PartialShape{1, 128, ov::Dimension(3, 8)},
                         ov::Shape{128, 64, 5},
                         2,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         -1},
        // output_shape of dynamic rank, then also with a dynamic output rank
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         -1,
                         0,
                         false,
                         true},
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         -1,
                         0,
                         false,
                         true,
                         true},
        // pads that make a static output length negative are left to the node
        DeconvTestParams{ov::PartialShape{1, 128, 100},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         false,
                         false,
                         {1.0f},
                         false,
                         false,
                         0,
                         53},
        // output_shape narrowed by the plugin: the range check has to read the value from before that
        DeconvTestParams{ov::PartialShape{1, 128, -1},
                         ov::Shape{128, 64, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         true,
                         true,
                         {1.0f},
                         false,
                         false,
                         -1,
                         0,
                         false,
                         false,
                         false,
                         true},
        // 4D Negative test
        DeconvTestParams{ov::PartialShape{1, 128, 100, 100},
                         ov::Shape{128, 64, 5, 5},
                         1,
                         ov::op::PadType::EXPLICIT,
                         false,  // Should NOT transform
                         false}),
    DeconvDecomposition1DTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(AsymmetricKernel,
                         DeconvDecomposition1DTest,
                         ::testing::Values(DeconvTestParams{ov::PartialShape{1, 1, 2},
                                                            ov::Shape{1, 1, 2},
                                                            2,
                                                            ov::op::PadType::EXPLICIT,
                                                            true,
                                                            false,
                                                            {1.0f, 10.0f},
                                                            true},
                                           DeconvTestParams{ov::PartialShape{1, 2, 4},
                                                            ov::Shape{2, 3, 3},
                                                            1,
                                                            ov::op::PadType::EXPLICIT,
                                                            true,
                                                            false,
                                                            {1.0f,
                                                             2.0f,
                                                             3.0f,
                                                             4.0f,
                                                             5.0f,
                                                             6.0f,
                                                             7.0f,
                                                             8.0f,
                                                             9.0f,
                                                             10.0f,
                                                             11.0f,
                                                             12.0f,
                                                             13.0f,
                                                             14.0f,
                                                             15.0f,
                                                             16.0f,
                                                             17.0f,
                                                             18.0f},
                                                            true},
                                           DeconvTestParams{ov::PartialShape{1, 1, 2},
                                                            ov::Shape{1, 1, 2},
                                                            1,
                                                            ov::op::PadType::EXPLICIT,
                                                            true,
                                                            false,
                                                            {1.0f},
                                                            false,
                                                            true}),
                         DeconvDecomposition1DTest::getTestCaseName);

namespace {
struct MatcherCase {
    std::string name;
    ov::PartialShape input_shape;
    int64_t pad_begin;
    bool with_output_shape;
    int64_t pad_end = 0;
    size_t dilation = 1;
    size_t stride = 2;
};

std::shared_ptr<ov::Model> make_matcher_model(const MatcherCase& c) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, c.input_shape);
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2, 2, 3}, {1.0f});
    const ov::Strides strides{c.stride};
    const ov::Strides dilations{c.dilation};
    const ov::CoordinateDiff pads_begin{static_cast<std::ptrdiff_t>(c.pad_begin)};
    const ov::CoordinateDiff pads_end{static_cast<std::ptrdiff_t>(c.pad_end)};
    std::shared_ptr<ov::Node> deconv;
    if (c.with_output_shape) {
        auto output_shape = ov::op::v0::Constant::create(ov::element::i64, {1}, {9});
        deconv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(input,
                                                                       weights,
                                                                       output_shape,
                                                                       strides,
                                                                       pads_begin,
                                                                       pads_end,
                                                                       dilations);
    } else {
        deconv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(input,
                                                                       weights,
                                                                       strides,
                                                                       pads_begin,
                                                                       pads_end,
                                                                       dilations);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{deconv}, ov::ParameterVector{input});
}

const ov::PartialShape static_shape{1, 2, 4};  // the full output has 9 elements
const ov::PartialShape dynamic_shape{1, 2, -1};
constexpr int64_t near_limit = (int64_t{1} << 30) - 1;
constexpr size_t half_limit = size_t{1} << 29;

const std::vector<MatcherCase> rejected_cases = {
    {"static_negative_length", static_shape, 10, false},
#ifndef OPENVINO_ARCH_ARM  // pads can't hold 2^32 on 32-bit ARM
    {"pads_wrap_in_i32", dynamic_shape, int64_t{1} << 32, false},
    {"pads_wrap_in_i32_with_output_shape", dynamic_shape, int64_t{1} << 32, true},
#endif
    // each value is in range, but not what the pass adds up from them
    {"padding_sum", dynamic_shape, -near_limit, false, -near_limit},
    {"padding_sum_with_output_shape", dynamic_shape, -near_limit, true, -near_limit},
    {"kernel_span", dynamic_shape, 0, false, 0, half_limit},
    {"upsampled_length", static_shape, 0, false, 0, 1, half_limit},
};
}  // namespace

class DeconvDecomposition1DRejectTest : public TransformationTestsF,
                                        public ::testing::WithParamInterface<MatcherCase> {};

TEST_P(DeconvDecomposition1DRejectTest, KeepsTheModel) {
    model = make_matcher_model(GetParam());
    manager.register_pass<Deconv1DDecomposition>();
}

INSTANTIATE_TEST_SUITE_P(DeconvDecomposition1DRejects,
                         DeconvDecomposition1DRejectTest,
                         ::testing::ValuesIn(rejected_cases),
                         [](const auto& info) {
                             return info.param.name;
                         });

TEST(DeconvDecomposition1DMatcher, AcceptsUpToTheLimits) {
    const std::vector<MatcherCase> accepted_cases = {
        {"full_output", static_shape, 0, false},
        {"empty_output", static_shape, 9, false},
        {"negative_only_for_some_inputs", dynamic_shape, 10, false},
        {"length_from_output_shape", static_shape, 10, true},
        {"largest_padding", dynamic_shape, -near_limit, false},
    };
    for (const auto& c : accepted_cases) {
        const auto model = make_matcher_model(c);
        const auto deconv = model->get_results().at(0)->input_value(0);
        EXPECT_TRUE(Deconv1DDecomposition().get_matcher()->match(deconv)) << c.name;
    }
}
}  // namespace ov::test
