#include "plugin/transformations/prepare_gguf_weights.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace ov::intel_gpu {
namespace {

namespace gguf = ov::frontend::gguf;
using ov::op::internal::GGUFFileWeight;
using ov::op::v0::Constant;
using Types = std::vector<int64_t>;

std::shared_ptr<GGUFFileWeight> make_weight(gguf::GgufTensorType type) {
    const Shape shape{2, 256};
    std::vector<uint8_t> bytes(gguf::gguf_packed_byte_size(type, shape));
    if (type == gguf::GGUF_TYPE_Q8_0) {
        const auto block_size = gguf::gguf_block_layout(type).bytes_per_block;
        const auto row_size = bytes.size() / shape.front();
        for (size_t offset = 0; offset < bytes.size(); offset += block_size) {
            bytes[offset + 1] = 0x3c;
            std::fill_n(bytes.begin() + offset + 2, block_size - 2, static_cast<uint8_t>(1 + offset / row_size));
        }
    }
    const auto packed = std::make_shared<Constant>(gguf::gguf_native_element_type(type), shape, bytes.data());
    return std::make_shared<GGUFFileWeight>(packed, shape, type, "test.weight");
}

std::shared_ptr<Model> make_model(int64_t gather_axis = 0,
                                  gguf::GgufTensorType projection_type = gguf::GGUF_TYPE_Q4_K,
                                  gguf::GgufTensorType gather_type = gguf::GGUF_TYPE_Q8_0,
                                  const PartialShape& activation_shape = {1, 256}) {
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, activation_shape);
    const auto projection = std::make_shared<ov::op::v0::MatMul>(activation, make_weight(projection_type), false, true);
    const auto indices = Constant::create(element::i32, Shape{1}, {0});
    const auto axis = Constant::create(element::i64, Shape{}, {gather_axis});
    const auto gather = std::make_shared<ov::op::v8::Gather>(make_weight(gather_type), indices, axis);
    projection->set_friendly_name("gguf_projection");
    gather->set_friendly_name("gguf_gather");
    return std::make_shared<Model>(OutputVector{projection, gather}, ParameterVector{activation});
}

TEST(PrepareGGUFWeights, CrossChecksFileMetadataAgainstVisibleBlocks) {
    const auto model = make_model();
    EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::NativeCandidate);
    const auto set_types = [&](const Any& info) {
        model->set_rt_info(info, "quantized_types");
        return get_gguf_weight_eligibility(*model);
    };
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q6_K}),
              GgufWeightEligibility::NativeCandidate);
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K}), GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(Types{}), GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, gguf::GGUF_TYPE_Q2_K}),
              GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, -1}), GgufWeightEligibility::Compatibility);
    EXPECT_EQ(set_types(std::string("12 8")), GgufWeightEligibility::Compatibility);
}

TEST(PrepareGGUFWeights, AppliesWholeModelCompatibilityWhileNativeIsDisabled) {
    for (const int64_t axis : {0, 1}) {
        SCOPED_TRACE(axis);
        const auto model = make_model(axis);
        EXPECT_EQ(get_gguf_weight_eligibility(*model),
                  axis == 0 ? GgufWeightEligibility::NativeCandidate : GgufWeightEligibility::Compatibility);
        const auto before = model->get_ordered_ops();
        EXPECT_EQ(get_gguf_weight_eligibility(*model),
                  axis == 0 ? GgufWeightEligibility::NativeCandidate : GgufWeightEligibility::Compatibility);
        EXPECT_EQ(model->get_ordered_ops(), before);
        const auto expected = model->clone();
        ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(expected));
        prepare_gguf_weights(model);
        EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::NoWeights);
        ASSERT_EQ(model->get_output_size(), expected->get_output_size());
        for (size_t port = 0; port < model->get_output_size(); ++port) {
            EXPECT_EQ(model->get_output_shape(port), expected->get_output_shape(port));
            EXPECT_EQ(model->get_output_element_type(port), expected->get_output_element_type(port));
        }
        const auto lowered = model->get_ordered_ops();
        prepare_gguf_weights(model);
        EXPECT_EQ(model->get_ordered_ops(), lowered);
    }
}

TEST(PrepareGGUFWeights, NativeLoweringReusesPackedConstants) {
    for (const auto type : {gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q5_K, gguf::GGUF_TYPE_Q6_K, gguf::GGUF_TYPE_Q8_0}) {
        SCOPED_TRACE(type);
        const auto model = make_model(0, type, type);
        const auto projection = model->get_results()[0]->get_input_node_shared_ptr(0);
        const auto gather = model->get_results()[1]->get_input_node_shared_ptr(0);
        const auto projection_payload = projection->get_input_node_ptr(1)->get_input_node_ptr(0);
        const auto gather_payload = gather->get_input_node_ptr(0)->get_input_node_ptr(0);
        const auto shared_projection =
            std::make_shared<ov::op::v0::MatMul>(projection->input_value(0), projection->input_value(1), false, true);
        model->add_results({std::make_shared<ov::op::v0::Result>(shared_projection)});
        projection->output(0).set_names({"projection_out"});
        const auto reference = model->clone();

        ASSERT_TRUE(lower_native_gguf_weights(model));
        const auto lowered_projection = model->get_results()[0]->get_input_node_shared_ptr(0);
        const auto lowered_shared_projection = model->get_results()[2]->get_input_node_shared_ptr(0);
        const auto converted_gather = model->get_results()[1]->get_input_node_shared_ptr(0);
        const auto lowered_gather = converted_gather->get_input_node_shared_ptr(0);
        ASSERT_TRUE(is_type<op::FullyConnectedCompressed>(lowered_projection));
        ASSERT_TRUE(is_type<op::FullyConnectedCompressed>(lowered_shared_projection));
        ASSERT_TRUE(is_type<ov::op::internal::GatherCompressed>(lowered_gather));
        EXPECT_EQ(lowered_projection->get_input_node_ptr(1), projection_payload);
        EXPECT_EQ(lowered_shared_projection->get_input_node_ptr(1), projection_payload);
        EXPECT_EQ(lowered_gather->get_input_node_ptr(0), gather_payload);
        EXPECT_EQ(lowered_projection->output(0).get_names(), projection->output(0).get_names());
        EXPECT_EQ(converted_gather->get_friendly_name(), gather->get_friendly_name());
        EXPECT_EQ(get_gguf_weight_eligibility(*model), GgufWeightEligibility::NoWeights);
        for (size_t port = 0; port < model->get_output_size(); ++port) {
            EXPECT_EQ(model->get_output_shape(port), reference->get_output_shape(port));
            EXPECT_EQ(model->get_output_element_type(port), reference->get_output_element_type(port));
        }
    }
}

TEST(PrepareGGUFWeights, NativeLoweringDoesNotModifyIneligibleModels) {
    const auto model = make_model(1);
    const auto before = model->get_ordered_ops();
    EXPECT_FALSE(lower_native_gguf_weights(model));
    EXPECT_EQ(model->get_ordered_ops(), before);
}

TEST(PrepareGGUFWeights, NativeRankFourFcBindsRawBlockInputsAndRestoresShape) {
    for (const PartialShape shape : {PartialShape{2, 1, 3, 256}, PartialShape{-1, 1, -1, 256}}) {
        SCOPED_TRACE(shape);
        const auto model = make_model(0, gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0, shape);
        const auto expected = model->get_output_partial_shape(0);
        ASSERT_TRUE(lower_native_gguf_weights(model));
        const auto restore = as_type_ptr<ov::op::v1::Reshape>(model->get_results()[0]->get_input_node_shared_ptr(0));
        ASSERT_TRUE(restore);
        const auto fc = as_type_ptr<op::FullyConnectedCompressed>(restore->get_input_node_shared_ptr(0));
        ASSERT_TRUE(fc);
        EXPECT_EQ(fc->get_input_partial_shape(0).rank(), 2);
        EXPECT_EQ(fc->get_weights_layout(), op::FcWeightsLayout::NK);
        EXPECT_EQ(fc->get_input_element_type(1), gguf::gguf_native_element_type(gguf::GGUF_TYPE_Q4_K));
        EXPECT_TRUE(is_type<op::Placeholder>(fc->get_input_node_shared_ptr(2)));
        const auto scale = as_type_ptr<Constant>(fc->get_input_node_shared_ptr(3));
        ASSERT_TRUE(scale);
        EXPECT_EQ(scale->get_element_type(), element::f16);
        EXPECT_EQ(scale->cast_vector<float>(), std::vector<float>{1.f});
        EXPECT_TRUE(is_type<op::Placeholder>(fc->get_input_node_shared_ptr(4)));
        EXPECT_EQ(model->get_output_partial_shape(0), expected);
    }
}

TEST(PrepareGGUFWeights, GpuCompileAndQueryPreserveCompatibility) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    for (const int64_t axis : {0, 1}) {
        SCOPED_TRACE(axis);
        const auto model = make_model(axis);
        model->set_rt_info(Types{gguf::GGUF_TYPE_Q4_K, gguf::GGUF_TYPE_Q8_0}, "quantized_types");
        const auto original = model->get_ordered_ops();
        const auto supported = core.query_model(model, "GPU");
        EXPECT_EQ(supported.count("gguf_projection"), 1);
        EXPECT_EQ(supported.count("gguf_gather"), 1);

        const auto compatible = model->clone();
        ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(compatible));
        auto actual = core.compile_model(model, "GPU").create_infer_request();
        auto expected = core.compile_model(compatible, "GPU").create_infer_request();
        EXPECT_EQ(model->get_ordered_ops(), original);

        Tensor input(element::f32, {1, 256});
        std::fill_n(input.data<float>(), input.get_size(), 1.f);
        actual.set_input_tensor(input);
        expected.set_input_tensor(input);
        actual.infer();
        expected.infer();
        for (size_t port = 0; port < model->get_output_size(); ++port) {
            const auto output = actual.get_output_tensor(port);
            const auto reference = expected.get_output_tensor(port);
            ASSERT_EQ(output.get_shape(), reference.get_shape());
            const auto* values = output.data<const float>();
            EXPECT_TRUE(std::equal(values, values + output.get_size(), reference.data<const float>()));
        }
        EXPECT_FLOAT_EQ(actual.get_output_tensor(1).data<const float>()[0], 1.f);
    }
}

TEST(PrepareGGUFWeights, NativeGatherCompilesPackedConstantAndMatchesCompatibility) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    const auto indices = std::make_shared<ov::op::v0::Parameter>(element::i32, PartialShape{-1});
    const auto axis = Constant::create(element::i64, Shape{}, {0});
    const auto gather = std::make_shared<ov::op::v8::Gather>(make_weight(gguf::GGUF_TYPE_Q8_0), indices, axis);
    gather->set_friendly_name("native_gguf_embedding");
    const auto model = std::make_shared<Model>(OutputVector{gather}, ParameterVector{indices});
    const auto compatible = model->clone();
    ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(compatible));
    ASSERT_TRUE(lower_native_gguf_weights(model));

    auto actual = core.compile_model(model, "GPU", ov::enable_profiling(true)).create_infer_request();
    auto expected = core.compile_model(compatible, "GPU").create_infer_request();
    Tensor input(element::i32, {2});
    input.data<int32_t>()[0] = 1;
    input.data<int32_t>()[1] = 0;
    actual.set_input_tensor(input);
    expected.set_input_tensor(input);
    actual.infer();
    expected.infer();

    const auto profile = actual.get_profiling_info();
    EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
        return entry.status == ProfilingInfo::Status::EXECUTED &&
               entry.exec_type.find("gather_gguf") != std::string::npos;
    }));
    const auto output = actual.get_output_tensor();
    const auto reference = expected.get_output_tensor();
    ASSERT_EQ(output.get_element_type(), element::f32);
    ASSERT_EQ(reference.get_element_type(), output.get_element_type());
    ASSERT_EQ(output.get_shape(), (Shape{2, 256}));
    ASSERT_EQ(reference.get_shape(), output.get_shape());
    const auto* values = output.data<const float>();
    EXPECT_TRUE(std::equal(values, values + output.get_size(), reference.data<const float>()));
    EXPECT_FLOAT_EQ(values[0], 2.f);
    EXPECT_FLOAT_EQ(values[256], 1.f);

    Tensor repeated(element::i32, {3});
    std::fill_n(repeated.data<int32_t>(), repeated.get_size(), -1);
    actual.set_input_tensor(repeated);
    expected.set_input_tensor(repeated);
    actual.infer();
    expected.infer();
    const auto second_output = actual.get_output_tensor();
    const auto second_reference = expected.get_output_tensor();
    ASSERT_EQ(second_output.get_shape(), (Shape{3, 256}));
    ASSERT_EQ(second_reference.get_shape(), second_output.get_shape());
    const auto* second_values = second_output.data<const float>();
    EXPECT_TRUE(std::equal(second_values,
                           second_values + second_output.get_size(),
                           second_reference.data<const float>()));
    EXPECT_FLOAT_EQ(second_values[512], 2.f);
}

TEST(PrepareGGUFWeights, NativeFcCompilesPackedConstantAndMatchesCompatibility) {
    Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.rfind("GPU", 0) == 0; })) {
        GTEST_SKIP() << "No OpenVINO GPU device";
    }
    const auto activation = std::make_shared<ov::op::v0::Parameter>(element::f32, Shape{1, 256});
    const auto projection = std::make_shared<ov::op::v0::MatMul>(activation,
                                                               make_weight(gguf::GGUF_TYPE_Q8_0),
                                                               false,
                                                               true);
    const auto model = std::make_shared<Model>(OutputVector{projection}, ParameterVector{activation});
    const auto compatible = model->clone();
    ASSERT_TRUE(pass::ConvertGGUFFileWeights().run_on_model(compatible));
    ASSERT_TRUE(lower_native_gguf_weights(model));

    InferRequest actual;
    InferRequest expected;
    ASSERT_NO_THROW(actual = core.compile_model(model, "GPU", ov::enable_profiling(true),
                                                ov::hint::inference_precision(element::f32)).create_infer_request());
    ASSERT_NO_THROW(expected = core.compile_model(compatible, "GPU", ov::hint::inference_precision(element::f32))
                                   .create_infer_request());
    Tensor input(element::f32, {1, 256});
    std::fill_n(input.data<float>(), input.get_size(), 1.f);
    actual.set_input_tensor(input);
    expected.set_input_tensor(input);
    actual.infer();
    expected.infer();

    const auto profile = actual.get_profiling_info();
    EXPECT_TRUE(std::any_of(profile.begin(), profile.end(), [](const auto& entry) {
        return entry.status == ProfilingInfo::Status::EXECUTED && entry.exec_type.find("gguf") != std::string::npos;
    }));
    const auto output = actual.get_output_tensor();
    const auto reference = expected.get_output_tensor();
    ASSERT_EQ(output.get_element_type(), element::f32);
    ASSERT_EQ(reference.get_element_type(), output.get_element_type());
    ASSERT_EQ(output.get_shape(), (Shape{1, 2}));
    ASSERT_EQ(reference.get_shape(), output.get_shape());
    const auto* values = output.data<const float>();
    EXPECT_TRUE(std::equal(values, values + output.get_size(), reference.data<const float>()));
    EXPECT_FLOAT_EQ(values[0], 256.f);
    EXPECT_FLOAT_EQ(values[1], 512.f);

    const auto unsupported = model->clone();
    const auto fc = as_type_ptr<op::FullyConnectedCompressed>(unsupported->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_TRUE(fc);
    fc->set_argument(3, Constant::create(element::f16, Shape{1}, {2.f}));
    EXPECT_THROW(core.compile_model(unsupported, "GPU"), ov::Exception);
}

}  // namespace
}  // namespace ov::intel_gpu