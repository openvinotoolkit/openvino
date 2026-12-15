#include "plugin/transformations/prepare_gguf_weights.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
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
        for (size_t offset = 0; offset < bytes.size(); offset += block_size) {
            bytes[offset + 1] = 0x3c;
            std::fill_n(bytes.begin() + offset + 2, block_size - 2, 1);
        }
    }
    const auto packed = std::make_shared<Constant>(gguf::gguf_native_element_type(type), shape, bytes.data());
    return std::make_shared<GGUFFileWeight>(packed, shape, type, "test.weight");
}

std::shared_ptr<Model> make_model(int64_t gather_axis = 0) {
    const auto activation = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 256});
    const auto projection = std::make_shared<op::v0::MatMul>(activation, make_weight(gguf::GGUF_TYPE_Q4_K), false, true);
    const auto indices = Constant::create(element::i32, Shape{1}, {0});
    const auto axis = Constant::create(element::i64, Shape{}, {gather_axis});
    const auto gather = std::make_shared<op::v8::Gather>(make_weight(gguf::GGUF_TYPE_Q8_0), indices, axis);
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

}  // namespace
}  // namespace ov::intel_gpu