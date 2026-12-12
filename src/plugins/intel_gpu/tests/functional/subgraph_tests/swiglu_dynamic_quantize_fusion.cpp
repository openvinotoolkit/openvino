// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/base/ov_subgraph.hpp"

#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/core.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "ov_ops/glu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace {

using GluType = ov::op::internal::GLU::GluType;
using DQ = ov::op::internal::DynamicQuantize;

size_t count_dynamic_quantize(const ov::CompiledModel& compiled_model) {
    size_t count = 0U;
    for (const auto& node : compiled_model.get_runtime_model()->get_ordered_ops()) {
        const auto& rt_info = node->get_rt_info();
        const auto& layer_type = rt_info.find("layerType");
        if (layer_type != rt_info.end() && layer_type->second.as<std::string>() == "DynamicQuantize") {
            count++;
        }
    }
    return count;
}

DQ::Attributes make_sym_i8_dq_attrs(size_t rank, size_t group_size, bool precomputed_reduction) {
    DQ::Attributes attributes;
    attributes.quantization_type = DQ::QuantizationType::Symmetric;
    attributes.quantization_dt = ov::element::i8;
    attributes.scale_dt = ov::element::f16;
    attributes.group_sizes.assign(rank, 1U);
    attributes.group_sizes.back() = group_size;
    attributes.scales_zp_output_order.resize(rank);
    for (size_t i = 0U; i < rank; ++i) {
        attributes.scales_zp_output_order[i] = static_cast<uint64_t>(i);
    }
    attributes.output_storage_type = DQ::OutputStorageType::Planar;
    attributes.precomputed_reduction = precomputed_reduction;
    if (precomputed_reduction) {
        attributes.precomputed_reduction_dt = ov::element::i32;
    }
    return attributes;
}

double apply_glu_ref(double gate, double value, GluType glu_type) {
    if (glu_type == GluType::Swish) {
        gate = gate / (1.0 + std::exp(-gate));
    } else if (glu_type == GluType::Gelu) {
        gate = 0.5 * gate * (1.0 + std::erf(gate * 0.7071067811865475));
    } else {
        constexpr double kSqrt2OverPi = 0.79788458347320556640625;
        gate = 0.5 * gate * (1.0 + std::tanh(kSqrt2OverPi * gate * (1.0 + 0.044715 * gate * gate)));
    }
    return value * gate;
}

struct CacheDirGuard {
    std::string dir;

    explicit CacheDirGuard(std::string path) : dir(std::move(path)) {
        cleanup();
    }

    ~CacheDirGuard() {
        cleanup();
    }

    void cleanup() const {
        ov::test::utils::removeFilesWithExt(dir, "blob");
        ov::test::utils::removeFilesWithExt(dir, "cl_cache");
        ov::test::utils::removeDir(dir);
    }
};

using SwiGLUDynamicQuantizeFusionParams = std::tuple<ov::Shape,          // GLU input shape (2 * row on axis)
                                                     size_t,             // group size of the last axis
                                                     GluType,            // Swish / Gelu / Gelu_Tanh
                                                     size_t,             // gate_idx (0 or 1)
                                                     bool,               // precomputed reduction
                                                     bool,               // crop prefix via VariadicSplit (padded view)
                                                     bool,               // fusion expected
                                                     bool,               // dynamic shapes
                                                     ov::element::Type>; // input type

class SwiGLUDynamicQuantizeFusion : public testing::WithParamInterface<SwiGLUDynamicQuantizeFusionParams>,
                                    virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SwiGLUDynamicQuantizeFusionParams>& info) {
        const auto& [shape, group_size, glu_type, gate_idx, precomputed_reduction, padded_crop, fusion_expected, dynamic, input_type] = info.param;
        const char* type_name = (glu_type == GluType::Swish) ? "swish" : (glu_type == GluType::Gelu ? "gelu" : "gelu_tanh");
        std::string res = "shape=" + ov::test::utils::partialShape2str({ov::PartialShape{shape}}) +
                          "_gs=" + std::to_string(group_size) +
                          "_glu=" + type_name +
                          "_gate=" + std::to_string(gate_idx) +
                          "_dt=" + input_type.get_type_name() +
                          (precomputed_reduction ? "_precomputed_reduction" : "") +
                          (padded_crop ? "_padded_crop" : "") +
                          (fusion_expected ? "_fused" : "_unfused") +
                          (dynamic ? "_dynamic" : "");
        return res;
    }

protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& func_inputs = function->inputs();
        ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
        auto tensor = ov::test::utils::create_and_fill_tensor(func_inputs[0].get_element_type(),
                                                              targetInputStaticShapes[0],
                                                              in_data);
        inputs.insert({func_inputs[0].get_node_shared_ptr(), tensor});
    }

    void validate() override {
        const auto group_size = std::get<1>(GetParam());
        const auto glu_type = std::get<2>(GetParam());
        const auto gate_idx = std::get<3>(GetParam());
        const auto precomputed_reduction = std::get<4>(GetParam());
        const auto padded_crop = std::get<5>(GetParam());
        const auto fusion_expected = std::get<6>(GetParam());
        const auto input_type = std::get<8>(GetParam());

        const auto outputs = get_plugin_outputs();
        ASSERT_EQ(outputs.size(), precomputed_reduction ? 3U : 2U);
        EXPECT_EQ(count_dynamic_quantize(compiledModel), fusion_expected ? 0U : 1U);

        const auto& input_tensor = inputs.at(function->get_parameters().at(0));
        const auto& param_shape = input_tensor.get_shape();
        const size_t crop_prefix = padded_crop ? kCropPrefix : 0U;
        const size_t param_row = param_shape.back();
        const size_t glu_in_row = param_row - crop_prefix;
        const size_t out_row = glu_in_row / 2U;
        const size_t rows = input_tensor.get_size() / param_row;
        const size_t groups = out_row / group_size;

        auto expected_out_shape = param_shape;
        expected_out_shape.back() = out_row;
        auto expected_scale_shape = expected_out_shape;
        expected_scale_shape.back() /= group_size;

        EXPECT_EQ(outputs[0].get_element_type(), ov::element::i8);
        EXPECT_EQ(outputs[1].get_element_type(), ov::element::f16);
        EXPECT_EQ(outputs[0].get_shape(), expected_out_shape);
        EXPECT_EQ(outputs[1].get_shape(), expected_scale_shape);

        const auto value_at = [&input_tensor, input_type](size_t i) -> double {
            if (input_type == ov::element::bf16) {
                return static_cast<double>(input_tensor.data<const ov::bfloat16>()[i]);
            }
            if (input_type == ov::element::f32) {
                return static_cast<double>(input_tensor.data<const float>()[i]);
            }
            return static_cast<double>(input_tensor.data<const ov::float16>()[i]);
        };

        const auto* payload = outputs[0].data<const int8_t>();
        const auto* scale = outputs[1].data<const ov::float16>();
        const double scale_slack = (input_type == ov::element::bf16) ? 1.5e-2 : 5e-3;
        size_t mismatched = 0U;

        for (size_t r = 0U; r < rows; ++r) {
            const size_t row_base = r * param_row + crop_prefix;
            std::vector<double> values(out_row);
            for (size_t i = 0U; i < out_row; ++i) {
                const double a = value_at(row_base + i);
                const double b = value_at(row_base + out_row + i);
                const double gate = (gate_idx == 0U) ? a : b;
                const double up = (gate_idx == 0U) ? b : a;
                double res = apply_glu_ref(gate, up, glu_type);
                if (input_type == ov::element::bf16) {
                    res = static_cast<double>(ov::bfloat16(static_cast<float>(res)));
                } else if (input_type == ov::element::f16) {
                    res = static_cast<double>(ov::float16(static_cast<float>(res)));
                }
                values[i] = res;
            }

            for (size_t g = 0U; g < groups; ++g) {
                double amax = 0.003;
                for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                    amax = std::max(amax, std::fabs(values[i]));
                }
                const double reference_scale = amax / 127.0;
                EXPECT_NEAR(static_cast<double>(scale[r * groups + g]), reference_scale, reference_scale * scale_slack)
                    << "row " << r << " group " << g;
                for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                    int64_t expected = std::lround(values[i] / reference_scale);
                    expected = std::min<int64_t>(127, std::max<int64_t>(-127, expected));
                    if (std::labs(expected - static_cast<int64_t>(payload[r * out_row + i])) > 1) {
                        mismatched++;
                    }
                }
            }
        }
        EXPECT_EQ(mismatched, 0U) << "payload differs from the reference GLU + DynamicQuantize";

        if (!precomputed_reduction) {
            return;
        }
        EXPECT_EQ(outputs[2].get_element_type(), ov::element::i32);
        const auto* reduction = outputs[2].data<const int32_t>();
        EXPECT_EQ(outputs[2].get_shape(), expected_scale_shape);
        for (size_t r = 0U; r < rows; ++r) {
            for (size_t g = 0U; g < groups; ++g) {
                int32_t expected = 0;
                for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                    expected += static_cast<int32_t>(payload[r * out_row + i]);
                }
                EXPECT_EQ(expected, reduction[r * groups + g]) << "row " << r << " group " << g;
            }
        }
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& glu_in_shape = std::get<0>(GetParam());
        const bool padded_crop = std::get<5>(GetParam());
        const bool dynamic = std::get<7>(GetParam());
        const auto input_type = std::get<8>(GetParam());

        if (input_type == ov::element::bf16) {
            const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
            if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::BF16) == capabilities.end()) {
                GTEST_SKIP() << "Device does not support BF16";
            }
            configuration.insert(ov::hint::inference_precision(ov::element::bf16));
        } else if (input_type == ov::element::f32) {
            configuration.insert(ov::hint::inference_precision(ov::element::f32));
        } else if (input_type == ov::element::f16) {
            configuration.insert(ov::hint::inference_precision(ov::element::f16));
        }

        auto param_shape = glu_in_shape;
        if (padded_crop) {
            param_shape.back() += kCropPrefix;
        }

        if (dynamic) {
            std::vector<ov::Dimension> dims(param_shape.size(), ov::Dimension(-1));
            dims.back() = ov::Dimension(static_cast<int64_t>(param_shape.back()));
            const ov::PartialShape partial(dims);
            ov::Shape small_shape(param_shape.size(), 1U);
            small_shape.back() = param_shape.back();
            init_input_shapes({{partial, {small_shape, param_shape}}});
        } else {
            init_input_shapes({ov::test::InputShape{ov::PartialShape(param_shape), {param_shape}}});
        }
        function = create_model();
    }

private:
    static constexpr size_t kCropPrefix = 128U;

    std::shared_ptr<ov::Model> create_model() const {
        const auto& glu_in_shape = std::get<0>(GetParam());
        const size_t group_size = std::get<1>(GetParam());
        const auto glu_type = std::get<2>(GetParam());
        const size_t gate_idx = std::get<3>(GetParam());
        const bool precomputed_reduction = std::get<4>(GetParam());
        const bool padded_crop = std::get<5>(GetParam());
        const auto input_type = std::get<8>(GetParam());

        auto input = std::make_shared<ov::op::v0::Parameter>(input_type, inputDynamicShapes[0]);
        ov::Output<ov::Node> glu_input = input;
        if (padded_crop) {
            auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
            auto split_lens = ov::op::v0::Constant::create(
                ov::element::i64,
                ov::Shape{2},
                {static_cast<int64_t>(kCropPrefix), static_cast<int64_t>(glu_in_shape.back())});
            auto split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis, split_lens);
            glu_input = split->output(1);
        }

        const int64_t split_len = static_cast<int64_t>(glu_in_shape.back() / 2U);
        auto glu = std::make_shared<ov::op::internal::GLU>(glu_input, -1, split_len, glu_type, gate_idx, input_type);

        const auto attributes = make_sym_i8_dq_attrs(glu_in_shape.size(), group_size, precomputed_reduction);
        auto dq = std::make_shared<DQ>(glu, attributes);
        ov::OutputVector results{dq->output(0), dq->output(1)};
        if (precomputed_reduction) {
            results.push_back(dq->output(2));
        }
        return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
};

TEST_P(SwiGLUDynamicQuantizeFusion, Inference) {
    run();
}

const std::vector<SwiGLUDynamicQuantizeFusionParams> swiglu_dq_cases = {
    // Rank 3, f16, group sizes 128 / 64 / 48 / 32 and multi-iteration 256 / 1024
    {ov::Shape{1, 16, 2048},    128, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1, 16, 1024},     64, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1, 16,  384},     48, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1, 16,  512},     32, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1,  4, 2048},    256, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1,  4, 2048},   1024, GluType::Swish,     0, true,  false, true,  false, ov::element::f16},
    // Rank 2, Rank 4, and Rank 5 (bfzyx)
    {ov::Shape{8, 1024},        128, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{2, 3, 5, 512},   128, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1, 2, 2, 4, 256}, 64, GluType::Swish,     0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1, 2, 2, 4, 256}, 64, GluType::Swish,     0, true,  false, true,  false, ov::element::f16},
    // gate_idx = 1, Gelu, Gelu_Tanh
    {ov::Shape{1, 8, 1024},     128, GluType::Swish,     1, false, false, true,  false, ov::element::f16},
    {ov::Shape{1, 8, 1024},     128, GluType::Gelu,      0, false, false, true,  false, ov::element::f16},
    {ov::Shape{1, 8, 1024},     128, GluType::Gelu_Tanh, 0, false, false, true,  false, ov::element::f16},
    // Precomputed reduction (3 outputs) and padded Crop-view input (denoise pattern)
    {ov::Shape{1, 16, 2048},    128, GluType::Swish,     0, true,  false, true,  false, ov::element::f16},
    {ov::Shape{1, 16, 1024},    128, GluType::Swish,     0, false, true,  true,  false, ov::element::f16},
    {ov::Shape{1, 16, 1024},    128, GluType::Swish,     0, true,  true,  true,  false, ov::element::f16},
    // bf16 and f32 inputs
    {ov::Shape{1, 16, 1024},    128, GluType::Swish,     0, false, false, true,  false, ov::element::bf16},
    {ov::Shape{1, 16, 1024},    128, GluType::Swish,     0, true,  false, true,  false, ov::element::bf16},
    {ov::Shape{1,  8,  512},    128, GluType::Swish,     0, false, false, true,  false, ov::element::f32},
    // Negative cases: dynamic shape, oversized group (> 1024), < 32, and non-multiple of 16 must stay unfused
    {ov::Shape{2, 7, 1024},     128, GluType::Swish,     0, false, false, false, true,  ov::element::f16},
    {ov::Shape{1, 4, 4096},    2048, GluType::Swish,     0, false, false, false, false, ov::element::f16},
    {ov::Shape{1, 4,  256},      16, GluType::Swish,     0, false, false, false, false, ov::element::f16},
    {ov::Shape{1, 4,  480},      40, GluType::Swish,     0, false, false, false, false, ov::element::f16},
};

INSTANTIATE_TEST_SUITE_P(smoke_SwiGLUDynamicQuantizeFusion,
                         SwiGLUDynamicQuantizeFusion,
                         ::testing::ValuesIn(swiglu_dq_cases),
                         SwiGLUDynamicQuantizeFusion::getTestCaseName);

TEST(SwiGLUDynamicQuantizeFusionEdge, ZeroAndTinyInputs) {
    const ov::Shape in_shape{1, 4, 256};
    constexpr size_t group_size = 64U;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
    auto glu = std::make_shared<ov::op::internal::GLU>(input, -1, 128, GluType::Swish, 0, ov::element::f16);
    auto dq = std::make_shared<DQ>(glu, make_sym_i8_dq_attrs(in_shape.size(), group_size, true));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1), dq->output(2)},
                                             ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {ov::hint::inference_precision(ov::element::f16)});
    EXPECT_EQ(count_dynamic_quantize(compiled), 0U);

    constexpr double expected_scale = 0.003 / 127.0;
    for (float fill_val : {0.0F, 1e-4F}) {
        auto request = compiled.create_infer_request();
        ov::Tensor in_tensor(ov::element::f16, in_shape);
        auto* in_ptr = in_tensor.data<ov::float16>();
        std::fill(in_ptr, in_ptr + in_tensor.get_size(), ov::float16(fill_val));
        request.set_input_tensor(0, in_tensor);
        request.infer();

        const auto payload = request.get_output_tensor(0);
        const auto scale = request.get_output_tensor(1);
        const auto reduction = request.get_output_tensor(2);
        ASSERT_EQ(payload.get_element_type(), ov::element::i8);
        ASSERT_EQ(scale.get_element_type(), ov::element::f16);
        ASSERT_EQ(reduction.get_element_type(), ov::element::i32);

        const auto* payload_ptr = payload.data<const int8_t>();
        for (size_t i = 0U; i < payload.get_size(); ++i) {
            EXPECT_EQ(payload_ptr[i], 0) << "fill=" << fill_val << " idx=" << i;
        }
        const auto* scale_ptr = scale.data<const ov::float16>();
        const auto* red_ptr = reduction.data<const int32_t>();
        for (size_t i = 0U; i < scale.get_size(); ++i) {
            EXPECT_NEAR(static_cast<double>(scale_ptr[i]), expected_scale, expected_scale * 5e-3)
                << "fill=" << fill_val << " group=" << i;
            EXPECT_EQ(red_ptr[i], 0) << "fill=" << fill_val << " group=" << i;
        }
    }
}

TEST(SwiGLUDynamicQuantizeFusionEdge, ModelCacheRoundTrip) {
    const ov::Shape in_shape{1, 4, 256};
    constexpr size_t group_size = 64U;
    ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
    const auto in_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, in_shape, in_data);

    for (bool precomputed_reduction : {false, true}) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
        auto glu = std::make_shared<ov::op::internal::GLU>(input, -1, 128, GluType::Swish, 0, ov::element::f16);
        auto dq = std::make_shared<DQ>(glu, make_sym_i8_dq_attrs(in_shape.size(), group_size, precomputed_reduction));
        ov::OutputVector results{dq->output(0), dq->output(1)};
        if (precomputed_reduction) {
            results.push_back(dq->output(2));
        }
        auto model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});

        const std::string cache_dir =
            ov::test::utils::generateTestFilePrefix() + "_swiglu_dq_cache_" + (precomputed_reduction ? "3out" : "2out");
        CacheDirGuard guard(cache_dir);

        std::vector<std::vector<uint8_t>> first_outputs(results.size());
        {
            ov::Core core;
            core.set_property(ov::cache_dir(cache_dir));
            auto compiled = core.compile_model(model,
                                               ov::test::utils::DEVICE_GPU,
                                               {ov::hint::inference_precision(ov::element::f16)});
            EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
            EXPECT_EQ(count_dynamic_quantize(compiled), 0U);
            auto req = compiled.create_infer_request();
            req.set_input_tensor(0, in_tensor);
            req.infer();
            for (size_t i = 0U; i < results.size(); ++i) {
                const auto out = req.get_output_tensor(i);
                first_outputs[i].resize(out.get_byte_size());
                std::memcpy(first_outputs[i].data(), out.data(), out.get_byte_size());
            }
        }
        {
            ov::Core core;
            core.set_property(ov::cache_dir(cache_dir));
            auto compiled = core.compile_model(model,
                                               ov::test::utils::DEVICE_GPU,
                                               {ov::hint::inference_precision(ov::element::f16)});
            EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
            EXPECT_EQ(count_dynamic_quantize(compiled), 0U);
            auto req = compiled.create_infer_request();
            req.set_input_tensor(0, in_tensor);
            req.infer();
            for (size_t i = 0U; i < results.size(); ++i) {
                const auto out = req.get_output_tensor(i);
                ASSERT_EQ(out.get_byte_size(), first_outputs[i].size());
                EXPECT_EQ(std::memcmp(out.data(), first_outputs[i].data(), out.get_byte_size()), 0)
                    << "precomputed_reduction=" << precomputed_reduction << " output=" << i;
            }
        }
    }
}

// The fused SwiGLU scale output (port 1) is consumed by Concat; padded scale & reduction outputs
// are covered by swiglu_gpu_test.cpp::swiglu_dq_padded_scale_and_reduction_outputs.
TEST(SwiGLUDynamicQuantizeFusionEdge, ScaleOutputConsumedByConcat) {
    const ov::Shape in_shape{1, 4, 256};
    const ov::Shape extra_shape{1, 4, 2};
    constexpr size_t out_row = 128U;
    constexpr size_t group_size = 64U;
    constexpr size_t groups = out_row / group_size;

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
    auto extra_scales = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, extra_shape);
    auto glu = std::make_shared<ov::op::internal::GLU>(input, -1, 128, GluType::Swish, 0, ov::element::f16);
    auto dq = std::make_shared<DQ>(glu, make_sym_i8_dq_attrs(in_shape.size(), group_size, true));
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{extra_scales, dq->output(1)}, -1);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), concat->output(0), dq->output(2)},
                                             ov::ParameterVector{input, extra_scales});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {ov::hint::inference_precision(ov::element::f16)});
    EXPECT_EQ(count_dynamic_quantize(compiled), 0U);

    ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
    auto in_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, in_shape, in_data);
    ov::Tensor extra_tensor(ov::element::f16, extra_shape);
    auto* extra_ptr = extra_tensor.data<ov::float16>();
    for (size_t i = 0U; i < extra_tensor.get_size(); ++i) {
        extra_ptr[i] = ov::float16(1.25F + 0.125F * static_cast<float>(i));
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, in_tensor);
    req.set_input_tensor(1, extra_tensor);
    req.infer();

    const auto payload = req.get_output_tensor(0);
    const auto concat_scales = req.get_output_tensor(1);
    const auto reduction = req.get_output_tensor(2);
    ASSERT_EQ(payload.get_shape(), (ov::Shape{1, 4, out_row}));
    ASSERT_EQ(concat_scales.get_shape(), (ov::Shape{1, 4, 4}));
    ASSERT_EQ(reduction.get_shape(), (ov::Shape{1, 4, groups}));

    const auto* in_ptr = in_tensor.data<const ov::float16>();
    const auto* payload_ptr = payload.data<const int8_t>();
    const auto* concat_ptr = concat_scales.data<const ov::float16>();
    const auto* red_ptr = reduction.data<const int32_t>();

    for (size_t r = 0U; r < 4U; ++r) {
        std::vector<double> vals(out_row);
        for (size_t i = 0U; i < out_row; ++i) {
            const double gate = static_cast<double>(in_ptr[r * 256U + i]);
            const double up = static_cast<double>(in_ptr[r * 256U + out_row + i]);
            vals[i] = static_cast<double>(ov::float16(static_cast<float>(apply_glu_ref(gate, up, GluType::Swish))));
        }
        for (size_t j = 0U; j < 2U; ++j) {
            EXPECT_EQ(concat_ptr[r * 4U + j], extra_ptr[r * 2U + j]) << "row " << r << " prefix " << j;
        }
        for (size_t g = 0U; g < groups; ++g) {
            double amax = 0.003;
            for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const double ref_scale = amax / 127.0;
            EXPECT_NEAR(static_cast<double>(concat_ptr[r * 4U + 2U + g]), ref_scale, ref_scale * 5e-3)
                << "row " << r << " group " << g;
            int32_t sum = 0;
            for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                int64_t expected = std::lround(vals[i] / ref_scale);
                expected = std::min<int64_t>(127, std::max<int64_t>(-127, expected));
                EXPECT_LE(std::labs(expected - static_cast<int64_t>(payload_ptr[r * out_row + i])), 1);
                sum += static_cast<int32_t>(payload_ptr[r * out_row + i]);
            }
            EXPECT_EQ(sum, red_ptr[r * groups + g]) << "row " << r << " group " << g;
        }
    }
}

TEST(SwiGLUDynamicQuantizeFusionNegative, NonIdentityScalesOrder) {
    const ov::Shape in_shape{1, 2, 4, 256};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
    auto glu = std::make_shared<ov::op::internal::GLU>(input, -1, 128, GluType::Swish, 0, ov::element::f16);
    auto attrs = make_sym_i8_dq_attrs(in_shape.size(), 128U, false);
    attrs.scales_zp_output_order = {0U, 2U, 1U, 3U};
    auto dq = std::make_shared<DQ>(glu, attrs);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1)}, ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {ov::hint::inference_precision(ov::element::f16)});
    EXPECT_EQ(count_dynamic_quantize(compiled), 1U);

    ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
    auto in_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, in_shape, in_data);
    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, in_tensor);
    req.infer();
    EXPECT_EQ(req.get_output_tensor(0).get_shape(), (ov::Shape{1, 2, 4, 128}));
    EXPECT_EQ(req.get_output_tensor(1).get_shape(), (ov::Shape{1, 4, 2, 1}));
}

TEST(SwiGLUDynamicQuantizeFusionNegative, AsymmetricDynamicQuantize) {
    const ov::Shape in_shape{1, 4, 256};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
    auto glu = std::make_shared<ov::op::internal::GLU>(input, -1, 128, GluType::Swish, 0, ov::element::f16);
    DQ::Attributes attrs;
    attrs.quantization_type = DQ::QuantizationType::Asymmetric;
    attrs.quantization_dt = ov::element::u8;
    attrs.scale_dt = ov::element::f16;
    attrs.zp_dt = ov::element::u8;
    attrs.group_sizes = {1U, 1U, 64U};
    attrs.scales_zp_output_order = {0U, 1U, 2U};
    attrs.output_storage_type = DQ::OutputStorageType::Planar;
    auto dq = std::make_shared<DQ>(glu, attrs);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1), dq->output(2)},
                                             ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {ov::hint::inference_precision(ov::element::f16)});
    EXPECT_EQ(count_dynamic_quantize(compiled), 1U);

    ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
    auto in_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, in_shape, in_data);
    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, in_tensor);
    req.infer();
    EXPECT_EQ(req.get_output_tensor(0).get_element_type(), ov::element::u8);
    EXPECT_EQ(req.get_output_tensor(1).get_element_type(), ov::element::f16);
    EXPECT_EQ(req.get_output_tensor(2).get_element_type(), ov::element::u8);
}

TEST(SwiGLUDynamicQuantizeFusionNegative, NonLastGluAxis) {
    const ov::Shape in_shape{1, 256, 64};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
    auto glu = std::make_shared<ov::op::internal::GLU>(input, 1, 128, GluType::Swish, 0, ov::element::f16);
    auto dq = std::make_shared<DQ>(glu, make_sym_i8_dq_attrs(in_shape.size(), 64U, false));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1)}, ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {ov::hint::inference_precision(ov::element::f16)});
    EXPECT_EQ(count_dynamic_quantize(compiled), 1U);

    ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
    auto in_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, in_shape, in_data);
    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, in_tensor);
    req.infer();
    EXPECT_EQ(req.get_output_tensor(0).get_shape(), (ov::Shape{1, 128, 64}));
    EXPECT_EQ(req.get_output_tensor(1).get_shape(), (ov::Shape{1, 128, 1}));
}

TEST(SwiGLUDynamicQuantizeFusionNegative, MultiUserGlu) {
    const ov::Shape in_shape{1, 4, 256};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
    auto glu = std::make_shared<ov::op::internal::GLU>(input, -1, 128, GluType::Swish, 0, ov::element::f16);
    auto dq = std::make_shared<DQ>(glu, make_sym_i8_dq_attrs(in_shape.size(), 64U, false));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1), glu->output(0)},
                                             ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {ov::hint::inference_precision(ov::element::f16)});
    EXPECT_EQ(count_dynamic_quantize(compiled), 1U);

    ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
    auto in_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, in_shape, in_data);
    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, in_tensor);
    req.infer();
    EXPECT_EQ(req.get_output_tensor(0).get_shape(), (ov::Shape{1, 4, 128}));
    EXPECT_EQ(req.get_output_tensor(1).get_shape(), (ov::Shape{1, 4, 2}));
    EXPECT_EQ(req.get_output_tensor(2).get_shape(), (ov::Shape{1, 4, 128}));
}

TEST(SwiGLUDynamicQuantizeFusionNegative, NonOneOuterGroupSizes) {
    const ov::Shape in_shape{1, 4, 256};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, in_shape);
    auto glu = std::make_shared<ov::op::internal::GLU>(input, -1, 128, GluType::Swish, 0, ov::element::f16);
    auto attrs = make_sym_i8_dq_attrs(in_shape.size(), 64U, false);
    attrs.group_sizes = {1U, 4U, 64U};
    auto dq = std::make_shared<DQ>(glu, attrs);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dq->output(0), dq->output(1)}, ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {ov::hint::inference_precision(ov::element::f16)});
    EXPECT_EQ(count_dynamic_quantize(compiled), 1U);

    ov::test::utils::InputGenerateData in_data(-2, 4, 1000, 1);
    auto in_tensor = ov::test::utils::create_and_fill_tensor(ov::element::f16, in_shape, in_data);
    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, in_tensor);
    req.infer();
    EXPECT_EQ(req.get_output_tensor(0).get_shape(), (ov::Shape{1, 4, 128}));
    EXPECT_EQ(req.get_output_tensor(1).get_shape(), (ov::Shape{1, 1, 2}));
}

}  // namespace
