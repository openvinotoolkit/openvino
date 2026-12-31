// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/core/op_extension.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/atan.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/lstm_cell.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sign.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

using namespace ::testing;

namespace ov {
namespace test {
namespace intel_gpu {

class CacheConcat : public ov::op::Op {
public:
    OPENVINO_OP("CacheConcat", "cache_test_extension");

    CacheConcat() = default;
    CacheConcat(const ov::OutputVector& inputs, int64_t axis) : Op(inputs), m_axis(axis) {
        constructor_validate_and_infer_types();
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("axis", m_axis);
        return true;
    }

    void validate_and_infer_types() override {
        ov::op::v0::Concat concat(input_values(), m_axis);
        set_output_type(0, concat.get_output_element_type(0), concat.get_output_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<CacheConcat>(inputs, m_axis);
    }

private:
    int64_t m_axis = 1;
};

class StaticInputWorkSize : public ov::op::Op {
public:
    OPENVINO_OP("StaticInputWorkSize", "cache_test_extension");

    StaticInputWorkSize() = default;
    explicit StaticInputWorkSize(const ov::Output<ov::Node>& input) : Op({input}) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), ov::Shape{1, 1, 1, 4});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<StaticInputWorkSize>(inputs.at(0));
    }
};

class CacheBoundary : public ov::op::Op {
public:
    OPENVINO_OP("CacheBoundary", "cache_test_extension");

    CacheBoundary() = default;
    CacheBoundary(const ov::OutputVector& inputs, bool two_outputs) : Op(inputs), m_two_outputs(two_outputs) {
        constructor_validate_and_infer_types();
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("two_outputs", m_two_outputs);
        return true;
    }

    void validate_and_infer_types() override {
        set_output_size(m_two_outputs ? 2 : 1);
        for (size_t i = 0; i < get_output_size(); ++i) {
            set_output_type(i, get_input_element_type(i), get_input_partial_shape(i));
        }
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override {
        return std::make_shared<CacheBoundary>(inputs, m_two_outputs);
    }

private:
    bool m_two_outputs = false;
};

namespace {

enum class CacheCase { Path, Precision, Axis, If, Loop, LoopInvariant, LoopTripProducer, Extension };

class CustomCacheFiles : public ::testing::Test {
protected:
    void SetUp() override {
        auto path = ov::test::utils::generateTestFilePrefix() + "_dynamic_custom_cache";
        ASSERT_TRUE(std::filesystem::create_directory(path));
        directory = std::move(path);
    }

    void TearDown() override {
        if (!directory.empty()) {
            std::error_code error;
            std::filesystem::remove_all(directory, error);
            EXPECT_FALSE(error);
        }
    }

    std::filesystem::path directory;
};

class CustomCacheBoundary : public CustomCacheFiles {
protected:
    void write_custom_config(const char* layer,
                             const char* source,
                             size_t num_inputs,
                             size_t num_outputs,
                             const char* work_sizes = R"(global="B*F*Y*X,1,1" local="1,1,1")") {
        std::ofstream kernel(directory / "custom.cl");
        kernel << source;
        ASSERT_TRUE(kernel.good());
        std::ofstream xml(directory / "custom.xml");
        xml << "<CustomLayer name=\"" << layer << R"(" type="SimpleGPU" version="1"><Kernel entry="custom"><Source filename="custom.cl"/></Kernel><Buffers>)";
        for (size_t i = 0; i < num_inputs; ++i) {
            xml << "<Tensor arg-index=\"" << i << "\" type=\"input\" port-index=\"" << i << "\" format=\"BFYX\"/>";
        }
        for (size_t i = 0; i < num_outputs; ++i) {
            xml << "<Tensor arg-index=\"" << num_inputs + i << "\" type=\"output\" port-index=\"" << i << "\" format=\"BFYX\"/>";
        }
        xml << "</Buffers><WorkSizes " << work_sizes << "/></CustomLayer>";
        ASSERT_TRUE(xml.good());
    }

    template <typename Check>
    void check_round_trip(ov::Core& core, const std::shared_ptr<ov::Model>& model, Check check) {
        const auto* device = ov::test::utils::DEVICE_GPU;
        const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32), {"CONFIG_FILE", (directory / "custom.xml").string()}};
        auto cache_config = config;
        cache_config.insert(ov::cache_dir((directory / "cache").string()));
        auto cold = core.compile_model(model, device, cache_config);
        ASSERT_FALSE(cold.get_property(ov::loaded_from_cache));
        ASSERT_NO_FATAL_FAILURE(check(cold.create_infer_request()));
        std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
        cold.export_model(blob);
        blob.seekg(0);
        auto imported = core.import_model(blob, device, config);
        ASSERT_NO_FATAL_FAILURE(check(imported.create_infer_request()));
        auto warm = core.compile_model(model, device, cache_config);
        ASSERT_TRUE(warm.get_property(ov::loaded_from_cache));
        ASSERT_NO_FATAL_FAILURE(check(warm.create_infer_request()));
    }

    static ov::Tensor make_input(const ov::Shape& shape, float start) {
        ov::Tensor input(ov::element::f32, shape);
        auto* values = input.data<float>();
        std::iota(values, values + input.get_size(), start);
        return input;
    }

    static void check_output(const ov::Tensor& output, const ov::Tensor& input, float offset = 0.f) {
        ASSERT_EQ(output.get_shape(), input.get_shape());
        ASSERT_EQ(output.get_element_type(), ov::element::f32);
        for (size_t i = 0; i < output.get_size(); ++i) {
            EXPECT_FLOAT_EQ(output.data<const float>()[i], input.data<const float>()[i] + offset) << "index " << i;
        }
    }
};

TEST_F(CustomCacheBoundary, smoke_KeepsSelectedStaticInputForDynamicOutput) {
    ASSERT_NO_FATAL_FAILURE(write_custom_config("CacheBoundary",
                                                R"(
__kernel void custom(__global const float* values, __global const float* fixed, __global float* output) {
    for (size_t i = get_global_id(0); i < OUTPUT0_DIMS[3]; i += get_global_size(0)) {
        output[i] = values[i] + get_global_size(0);
    }
})",
                                                2,
                                                1,
                                                R"(dim="input,1" global="X,1,1" local="1,1,1")"));
    auto values = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, -1});
    auto fixed = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto custom = std::make_shared<CacheBoundary>(ov::OutputVector{values, fixed}, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{custom}, ov::ParameterVector{values, fixed});
    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<CacheBoundary>>());
    check_round_trip(core, model, [](ov::InferRequest request) {
        for (const size_t width : {8, 12}) {
            const auto input = make_input({1, 1, 1, width}, 0.f);
            request.set_input_tensor(0, input);
            request.set_input_tensor(1, make_input({1, 4}, 0.f));
            request.infer();
            ASSERT_NO_FATAL_FAILURE(check_output(request.get_output_tensor(), input, 4.f));
        }
    });
}

TEST_F(CustomCacheBoundary, smoke_RestoresIndependentMixedShapeOutputs) {
    ASSERT_NO_FATAL_FAILURE(write_custom_config("CacheBoundary",
                                                R"(
__kernel void custom(__global const float* values, __global const float* fixed,
                     __global float* dynamic_output, __global float* fixed_output) {
    const size_t i = get_global_id(0);
    dynamic_output[i] = values[i];
    if (i < 4) {
        fixed_output[i] = fixed[i];
    }
})",
                                                2,
                                                2));
    ov::ParameterVector parameters;
    ov::OutputVector outputs;
    for (size_t i = 0; i < 2; ++i) {
        auto values = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
        auto fixed = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4});
        auto custom = std::make_shared<CacheBoundary>(ov::OutputVector{values, fixed}, true);
        parameters.insert(parameters.end(), {values, fixed});
        outputs.insert(outputs.end(), {custom->output(0), custom->output(1)});
    }
    auto model = std::make_shared<ov::Model>(outputs, parameters);
    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<CacheBoundary>>());
    check_round_trip(core, model, [](ov::InferRequest request) {
        for (const size_t batch : {1, 3, 2}) {
            const ov::TensorVector inputs{make_input({batch, 4}, 0.f), make_input({4}, 20.f), make_input({4 - batch, 4}, 40.f), make_input({4}, 60.f)};
            for (size_t i = 0; i < inputs.size(); ++i) {
                request.set_input_tensor(i, inputs[i]);
            }
            request.infer();
            for (size_t i = 0; i < inputs.size(); ++i) {
                ASSERT_NO_FATAL_FAILURE(check_output(request.get_output_tensor(i), inputs[i]));
            }
        }
    });
}

// A dynamic custom primitive restores its shape-inference operation through the importing Core, so that Core
// must have the user extension. These tests cover a Core that doesn't.
class CustomCacheExtensionAtImport : public CustomCacheBoundary {
protected:
    void SetUp() override {
        ASSERT_NO_FATAL_FAILURE(CustomCacheBoundary::SetUp());
        ASSERT_NO_FATAL_FAILURE(write_custom_config("CacheBoundary",
                                                    R"(
__kernel void custom(__global const float* values, __global float* output) {
    const size_t i = get_global_id(0);
    output[i] = values[i] + 1.0f;
})",
                                                    1,
                                                    1));
        auto values = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
        auto custom = std::make_shared<CacheBoundary>(ov::OutputVector{values}, false);
        model = std::make_shared<ov::Model>(ov::OutputVector{custom}, ov::ParameterVector{values});
    }

    ov::AnyMap compile_config() const {
        return {ov::hint::inference_precision(ov::element::f32), {"CONFIG_FILE", (directory / "custom.xml").string()}};
    }

    ov::AnyMap cache_config() const {
        auto config = compile_config();
        config.insert(ov::cache_dir((directory / "cache").string()));
        return config;
    }

    // Exports from a Core that is destroyed before the caller imports
    std::stringstream export_from_separate_core() const {
        std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
        ov::Core compiler;
        compiler.add_extension(std::make_shared<ov::OpExtension<CacheBoundary>>());
        compiler.compile_model(model, ov::test::utils::DEVICE_GPU, compile_config()).export_model(blob);
        blob.seekg(0);
        return blob;
    }

    // The output shape follows the input batch only through CacheBoundary::validate_and_infer_types()
    static void check_batches(ov::InferRequest request) {
        for (const size_t batch : {1, 3, 2}) {
            const auto input = make_input({batch, 4}, 0.f);
            request.set_input_tensor(input);
            request.infer();
            ASSERT_NO_FATAL_FAILURE(check_output(request.get_output_tensor(), input, 1.f));
        }
    }

    std::shared_ptr<ov::Model> model;
};

TEST_F(CustomCacheExtensionAtImport, smoke_ImportWithoutExtensionThrows) {
    auto blob = export_from_separate_core();
    ov::Core importer;
    // ov::Core wraps every failure in ov::Exception, so match the reason: the shape IR names an unknown opset
    OV_EXPECT_THROW_HAS_SUBSTRING(importer.import_model(blob, ov::test::utils::DEVICE_GPU, {ov::hint::inference_precision(ov::element::f32)}),
                                  ov::Exception,
                                  std::string("unsupported opset: cache_test_extension"));
}

TEST_F(CustomCacheExtensionAtImport, smoke_CacheWithoutExtensionFallsBackToCompilation) {
    {
        ov::Core writer;
        writer.add_extension(std::make_shared<ov::OpExtension<CacheBoundary>>());
        auto cold = writer.compile_model(model, ov::test::utils::DEVICE_GPU, cache_config());
        ASSERT_FALSE(cold.get_property(ov::loaded_from_cache));
    }
    {
        // Positive control: the entry exists and is importable by another Core that has the extension, so a
        // cache miss can't make the check below pass
        ov::Core verifier;
        verifier.add_extension(std::make_shared<ov::OpExtension<CacheBoundary>>());
        ASSERT_TRUE(verifier.compile_model(model, ov::test::utils::DEVICE_GPU, cache_config()).get_property(ov::loaded_from_cache));
    }
    // The model object already holds CacheBoundary nodes, so compiling it needs no registration; the cached blob
    // can't be imported without one, and the Core recompiles instead of failing (CoreImpl::load_model_from_cache
    // swallows import errors; see the TODO referencing #54335 there)
    ov::Core reader;
    auto compiled = reader.compile_model(model, ov::test::utils::DEVICE_GPU, cache_config());
    EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
    ASSERT_NO_FATAL_FAILURE(check_batches(compiled.create_infer_request()));
}

TEST_F(CustomCacheBoundary, smoke_RestoresPrivateAtan2) {
    ASSERT_NO_FATAL_FAILURE(write_custom_config("Atan2",
                                                R"(
__kernel void custom(__global const float* y, __global const float* x, __global float* output) {
    const size_t i = get_global_id(0);
    output[i] = atan2(y[i], x[i]) + 1.0f;
})",
                                                2,
                                                1));
    using namespace ov::op;
    auto y = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    const auto pi_value = std::acos(-1.f);
    auto zero = v0::Constant::create(ov::element::f32, {}, {0.f});
    auto pi = v0::Constant::create(ov::element::f32, {}, {pi_value});
    auto half_pi = v0::Constant::create(ov::element::f32, {}, {pi_value / 2.f});
    auto angle = std::make_shared<v0::Atan>(std::make_shared<v1::Divide>(y, x));
    auto negative = std::make_shared<v1::Select>(std::make_shared<v1::GreaterEqual>(y, zero),
                                                 std::make_shared<v1::Add>(angle, pi),
                                                 std::make_shared<v1::Subtract>(angle, pi));
    auto nonzero = std::make_shared<v1::Select>(std::make_shared<v1::Greater>(x, zero), angle, negative);
    auto result =
        std::make_shared<v1::Select>(std::make_shared<v1::Equal>(x, zero), std::make_shared<v1::Multiply>(std::make_shared<v0::Sign>(y), half_pi), nonzero);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{y, x});
    ov::Core core;
    ASSERT_NO_FATAL_FAILURE(check_round_trip(core, model, [](ov::InferRequest request) {
        auto y = make_input({3, 4}, -5.f);
        auto x = make_input({3, 4}, -5.5f);
        request.set_input_tensor(0, y);
        request.set_input_tensor(1, x);
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), y.get_shape());
        // The offset distinguishes the custom kernel from ordinary Atan2 execution.
        for (size_t i = 0; i < output.get_size(); ++i) {
            EXPECT_NEAR(output.data<const float>()[i], std::atan2(y.data<float>()[i], x.data<float>()[i]) + 1.f, 1e-6f);
        }
    }));

    std::ostringstream ir;
    std::ostringstream weights;
    ov::pass::Serialize(ir, weights).run_on_model(model);
    auto xml = ir.str();
    auto weights_data = weights.str();
    const ov::Tensor weights_tensor(ov::element::u8, {weights_data.size()}, weights_data.data());
    ASSERT_NO_THROW(core.read_model(xml, weights_tensor));
    const std::string public_op = "type=\"Add\" version=\"opset1\"";
    const auto offset = xml.find(public_op);
    ASSERT_NE(offset, std::string::npos);
    xml.replace(offset, public_op.size(), "type=\"Atan2\" version=\"ie_internal_opset\"");
    EXPECT_THROW(core.read_model(xml, weights_tensor), ov::Exception);
}

TEST_F(CustomCacheBoundary, smoke_RestoresPrivateSwoosh) {
    ASSERT_NO_FATAL_FAILURE(write_custom_config("Swoosh",
                                                R"(
__kernel void custom(__global const float* input, __global float* output) {
    const size_t i = get_global_id(0);
    output[i] = input[i] + 1.0f;
})",
                                                1,
                                                1));
    using namespace ov::op;
    auto input = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto shift = v0::Constant::create(ov::element::f32, {}, {-4.f});
    auto limit = v0::Constant::create(ov::element::f32, {}, {std::numeric_limits<float>::infinity()});
    auto slope = v0::Constant::create(ov::element::f32, {}, {0.08f});
    auto bias = v0::Constant::create(ov::element::f32, {}, {-0.035f});
    auto shifted = std::make_shared<v1::Add>(input, shift);
    auto softplus = std::make_shared<v4::SoftPlus>(shifted);
    auto selected = std::make_shared<v1::Select>(std::make_shared<v1::Equal>(softplus, limit), shifted, softplus);
    auto scaled = std::make_shared<v1::Multiply>(input, slope);
    auto result = std::make_shared<v1::Add>(std::make_shared<v1::Subtract>(selected, scaled), bias);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input});
    ov::Core core;
    check_round_trip(core, model, [](ov::InferRequest request) {
        for (const size_t batch : {1, 3}) {
            const auto input = make_input({batch, 4}, 0.f);
            request.set_input_tensor(input);
            request.infer();
            ASSERT_NO_FATAL_FAILURE(check_output(request.get_output_tensor(), input, 1.f));
        }
    });
}

TEST_F(CustomCacheBoundary, smoke_RestoresLstmPeepholeInput) {
    ASSERT_NO_FATAL_FAILURE(write_custom_config("LSTMCell",
                                                R"(
__kernel void custom(__global const float* x, __global const float* h, __global const float* c,
                     __global const float* w, __global const float* r, __global const float* b,
                     __global const float* p, __global float* output_h, __global float* output_c) {
    const size_t i = get_global_id(0);
    output_h[i] = x[i] + p[0];
    output_c[i] = c[i] + p[1];
})",
                                                7,
                                                2));
    const std::vector<ov::PartialShape> shapes{{-1, 2}, {-1, 2}, {-1, 2}, {8, 2}, {8, 2}, {8}, {6}};
    ov::ParameterVector inputs;
    for (const auto& shape : shapes) {
        inputs.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape));
    }
    auto lstm = std::make_shared<ov::op::v0::LSTMCell>(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], 2);
    auto model = std::make_shared<ov::Model>(lstm->outputs(), inputs);
    ov::Core core;
    check_round_trip(core, model, [&](ov::InferRequest request) {
        for (const size_t batch : {1, 3}) {
            for (size_t i = 0; i < shapes.size(); ++i) {
                const auto shape = shapes[i].is_dynamic() ? ov::Shape{batch, 2} : shapes[i].to_shape();
                request.set_input_tensor(i, make_input(shape, 5.f));
            }
            request.infer();
            ASSERT_NO_FATAL_FAILURE(check_output(request.get_output_tensor(0), request.get_input_tensor(0), 5.f));
            ASSERT_NO_FATAL_FAILURE(check_output(request.get_output_tensor(1), request.get_input_tensor(2), 6.f));
        }
    });
}

TEST_F(CustomCacheFiles, smoke_StaticInputWorkSizesKeepLogicalAxis) {
    {
        std::ofstream kernel(directory / "custom.cl");
        kernel << R"(
__kernel void copy_input(__global const float* input, __global float* output) {
    const size_t index = get_global_id(0);
    output[index] = input[index];
})";
        ASSERT_TRUE(kernel.good());
        std::ofstream xml(directory / "custom.xml");
        xml << R"(
<CustomLayer name="StaticInputWorkSize" type="SimpleGPU" version="1">
    <Kernel entry="copy_input"><Source filename="custom.cl"/></Kernel>
    <Buffers>
        <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
        <Tensor arg-index="1" type="output" port-index="0" format="BFYX"/>
    </Buffers>
    <WorkSizes dim="input" global="X,1,1" local="X,1,1"/>
</CustomLayer>)";
        ASSERT_TRUE(xml.good());
    }

    const ov::Shape input_shape{1, 4};
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
    const auto custom = std::make_shared<StaticInputWorkSize>(parameter);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{custom}, ov::ParameterVector{parameter});
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       ov::test::utils::DEVICE_GPU,
                                       {{"CONFIG_FILE", (directory / "custom.xml").string()}});
    auto request = compiled.create_infer_request();
    ov::Tensor input(ov::element::f32, input_shape);
    const std::vector<float> expected{1.f, 2.f, 3.f, 4.f};
    std::copy(expected.begin(), expected.end(), input.data<float>());
    request.set_input_tensor(input);
    request.infer();

    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_shape(), (ov::Shape{1, 1, 1, 4}));
    const auto* data = output.data<const float>();
    EXPECT_EQ(std::vector<float>(data, data + output.get_size()), expected);
}

class DynamicCustomCache : public CustomCacheFiles, public ::testing::WithParamInterface<CacheCase> {
protected:
    void write_kernel_config(const char* layer, bool concat, bool half) {
        std::ofstream kernel(directory / "custom.cl");
        if (concat) {
            kernel << R"(
__kernel void custom(__global const float* x, __global const float* y, __global float* z) {
    const size_t index = get_global_id(0);
    const size_t width = get_global_size(0) / 2;
    z[index] = index < width ? x[index] : y[index - width];
})";
        } else {
            if (half) {
                kernel << "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
            }
            const char* type = half ? "half" : "float";
            kernel << "__kernel void custom(__global const " << type << "* x, __global " << type
                   << "* y) { size_t i = get_global_id(0); y[i] = fmax(x[i], (" << type << ")0); }\n";
        }
        ASSERT_TRUE(kernel.good());
        std::ofstream xml(directory / "custom.xml");
        xml << "<CustomLayer name=\"" << layer
            << R"(" type="SimpleGPU" version="1">
    <Kernel entry="custom"><Source filename="custom.cl"/></Kernel>
    <Buffers><Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>)";
        if (concat) {
            xml << R"(<Tensor arg-index="1" type="input" port-index="1" format="BFYX"/>
             <Tensor arg-index="2" type="output" port-index="0" format="BFYX"/>)";
        } else {
            xml << R"(<Tensor arg-index="1" type="output" port-index="0" format="BFYX"/>)";
        }
        xml << R"(</Buffers>
    <WorkSizes global="B*F*Y*X,1,1" local="1,1,1"/>
</CustomLayer>)";
        ASSERT_TRUE(xml.good());
    }
};

TEST_P(DynamicCustomCache, RestoresCachedAndExportedPrograms) {
    const auto mode = GetParam();
    const bool concat = mode == CacheCase::Axis || mode == CacheCase::Extension;
    const bool half = mode == CacheCase::Precision;
    const bool loop = mode == CacheCase::Loop || mode == CacheCase::LoopInvariant || mode == CacheCase::LoopTripProducer;
    const auto* device = ov::test::utils::DEVICE_GPU;
    ov::Core core;
    if (half) {
        const auto capabilities = core.get_property(device, ov::device::capabilities);
        if (std::find(capabilities.begin(), capabilities.end(), "FP16") == capabilities.end()) {
            GTEST_SKIP() << "The precision cache case requires FP16 support";
        }
    }
    const char* layer = mode == CacheCase::Extension ? "CacheConcat" : (concat ? "Concat" : "Relu");
    ASSERT_NO_FATAL_FAILURE(write_kernel_config(layer, concat, half));

    const ov::PartialShape shape{-1, concat ? -1 : 4};
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    ov::ParameterVector parameters{input};
    ov::Output<ov::Node> result;
    const auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
    const auto relu = [](const ov::Output<ov::Node>& value) {
        auto node = std::make_shared<ov::op::v0::Relu>(value);
        node->set_friendly_name("custom_op");
        return node;
    };
    const auto concat_op = [&](int64_t axis) -> std::shared_ptr<ov::Node> {
        ov::OutputVector values{parameters[0], parameters[1]};
        std::shared_ptr<ov::Node> node;
        if (mode == CacheCase::Extension) {
            node = std::make_shared<CacheConcat>(values, axis);
        } else {
            node = std::make_shared<ov::op::v0::Concat>(values, axis);
        }
        node->set_friendly_name("custom_op");
        return node;
    };

    if (concat) {
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape));
        result = concat_op(0);
    } else if (mode == CacheCase::If) {
        auto condition = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{});
        parameters.push_back(condition);
        auto then_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto else_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto then_body = std::make_shared<ov::Model>(ov::OutputVector{relu(then_input)}, ov::ParameterVector{then_input});
        auto else_body = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Negative>(else_input)},
                                                    ov::ParameterVector{else_input});
        auto branch = std::make_shared<ov::op::v8::If>(condition);
        branch->set_then_body(then_body);
        branch->set_else_body(else_body);
        branch->set_input(input, then_input, else_input);
        result = branch->set_output(then_body->get_results().at(0), else_body->get_results().at(0));
        branch->validate_and_infer_types();
    } else if (loop) {
        auto trip = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{});
        parameters.push_back(trip);
        auto body_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        ov::Output<ov::Node> activation = relu(body_input);
        ov::Output<ov::Node> trip_count = trip;
        if (mode == CacheCase::LoopTripProducer) {
            activation = std::make_shared<ov::op::v1::Add>(activation, one);
            auto increment = ov::op::v0::Constant::create(ov::element::i64, {}, {int64_t{1}});
            trip_count = std::make_shared<ov::op::v1::Add>(trip_count, increment);
        }
        auto condition = ov::op::v0::Constant::create(ov::element::boolean, {}, {true});
        auto body = std::make_shared<ov::Model>(ov::OutputVector{condition, activation}, ov::ParameterVector{body_input});
        auto operation = std::make_shared<ov::op::v5::Loop>(trip_count, condition);
        operation->set_function(body);
        if (mode == CacheCase::LoopInvariant) {
            operation->set_invariant_input(body_input, input);
        } else {
            operation->set_merged_input(body_input, input, activation);
        }
        operation->set_special_body_ports({-1, 0});
        result = operation->get_iter_value(activation, -1);
        operation->validate_and_infer_types();
    } else if (half) {
        auto shifted = std::make_shared<ov::op::v1::Add>(input, one);
        auto two = ov::op::v0::Constant::create(ov::element::f32, {}, {2.0f});
        result = std::make_shared<ov::op::v1::Multiply>(relu(shifted), two);
    } else {
        result = relu(input);
    }

    const auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, parameters, "CustomLayerCacheRestoration");
    const auto xml = directory / "model.xml";
    ov::pass::Serialize(xml, directory / "model.bin").run_on_model(model);
    ov::AnyMap config{ov::cache_dir((directory / "cache").string()),
                      ov::hint::inference_precision(half ? ov::element::f16 : ov::element::f32),
                      ov::num_streams(1),
                      {"CONFIG_FILE", (directory / "custom.xml").string()}};
    const auto compile = [&](ov::Core& compiler) {
        if (mode == CacheCase::Extension) {
            compiler.add_extension(std::make_shared<ov::OpExtension<CacheConcat>>());
        }
        return mode == CacheCase::Path ? compiler.compile_model(xml, device, config)
                                       : compiler.compile_model(model, device, config);
    };

    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    {
        ov::Core cold_core;
        auto cold = compile(cold_core);
        ASSERT_FALSE(cold.get_property(ov::loaded_from_cache));
        cold.export_model(blob);
    }
    const auto warm = compile(core);
    ASSERT_TRUE(warm.get_property(ov::loaded_from_cache));
    config.erase(ov::cache_dir.name());
    if (concat) {
        const auto conflicting_model = std::make_shared<ov::Model>(ov::OutputVector{concat_op(1)}, parameters);
        config.insert(ov::hint::model(conflicting_model));
    }
    blob.seekg(0);
    const auto imported = core.import_model(blob, device, config);

    for (auto compiled : {warm, imported}) {
        auto request = compiled.create_infer_request();
        for (const size_t batch : {1, 3, 2}) {
            const size_t width = concat ? 3 : 4;
            ov::Tensor values(ov::element::f32, {batch, width});
            for (size_t i = 0; i < values.get_size(); ++i) {
                values.data<float>()[i] = static_cast<float>(i) - 4.0f;
            }
            request.set_input_tensor(0, values);
            if (concat) {
                ov::Tensor second(ov::element::f32, {batch, width});
                for (size_t i = 0; i < values.get_size(); ++i) {
                    second.data<float>()[i] = values.data<const float>()[i] + 20.0f;
                }
                request.set_input_tensor(1, second);
            } else if (loop) {
                ov::Tensor trip(ov::element::i64, {});
                *trip.data<int64_t>() = 3;
                request.set_input_tensor(1, trip);
            }
            const auto check = [&](bool then_branch) {
                if (mode == CacheCase::If) {
                    ov::Tensor condition(ov::element::boolean, {});
                    *condition.data<bool>() = then_branch;
                    request.set_input_tensor(1, condition);
                }
                request.infer();
                const auto output = request.get_output_tensor();
                ASSERT_EQ(output.get_shape(), (ov::Shape{concat ? batch * 2 : batch, width}));
                ASSERT_EQ(output.get_element_type(), ov::element::f32);
                for (size_t i = 0; i < output.get_size(); ++i) {
                    const float value = values.data<const float>()[i % values.get_size()];
                    float expected = std::max(value, 0.0f);
                    if (concat) {
                        expected = value + (i < values.get_size() ? 0.0f : 20.0f);
                    } else if (!then_branch) {
                        expected = -value;
                    } else if (half) {
                        expected = std::max(value + 1.0f, 0.0f) * 2.0f;
                    } else if (mode == CacheCase::LoopTripProducer) {
                        expected += 4.0f;
                    }
                    EXPECT_EQ(std::memcmp(output.data<const float>() + i, &expected, sizeof(float)), 0)
                        << "batch=" << batch << ", i=" << i;
                }
            };
            ASSERT_NO_FATAL_FAILURE(check(true));
            if (mode == CacheCase::If) {
                ASSERT_NO_FATAL_FAILURE(check(false));
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_GPU,
                         DynamicCustomCache,
                         ::testing::Values(CacheCase::Path,
                                           CacheCase::Precision,
                                           CacheCase::Axis,
                                           CacheCase::If,
                                           CacheCase::Loop,
                                           CacheCase::LoopInvariant,
                                           CacheCase::LoopTripProducer,
                                           CacheCase::Extension));

}  // namespace

class CustomAddOp : public ov::op::Op {
private:
    float m_alpha;
    float m_beta;

public:
    OPENVINO_OP("CustomAddOp", "gpu_opset");

    CustomAddOp() = default;

    CustomAddOp(const ov::Output<ov::Node>& input, float alpha, float beta) : Op({input}), m_alpha(alpha), m_beta(beta) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_size(1);
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("alpha", m_alpha);
        visitor.on_attribute("beta", m_beta);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        OPENVINO_ASSERT(new_args.size() == 1, "Incorrect number of new arguments");
        return std::make_shared<CustomAddOp>(new_args[0], m_alpha, m_beta);
    }

    bool has_evaluate() const override {
        return true;
    }

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
        auto in = inputs[0];
        auto out = outputs[0];
        out.set_shape(in.get_shape());
        for (size_t i = 0; i < out.get_size(); i++) {
            out.data<float>()[i] = in.data<float>()[i] * m_alpha + m_beta;
        }
        return true;
    }
};

class CustomAdd2OutputsOp : public ov::op::Op {
public:
    OPENVINO_OP("CustomAdd2OutputsOp", "gpu_opset");

    CustomAdd2OutputsOp() = default;

    CustomAdd2OutputsOp(const ov::OutputVector& inputs) : Op(inputs) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_size(2);
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
        set_output_type(1, get_input_element_type(0), get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        OPENVINO_ASSERT(new_args.size() == 3, "Incorrect number of new arguments");
        return std::make_shared<CustomAdd2OutputsOp>(new_args);
    }

    bool has_evaluate() const override {
        return true;
    }

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
        const float* pBias0 = inputs[1].data<float>();
        const float* pBias1 = inputs[2].data<float>();

        const auto& in = inputs[0];
        auto& out0 = outputs[0];
        auto& out1 = outputs[1];

        out0.set_shape(in.get_shape());
        out1.set_shape(in.get_shape());

        auto total = in.get_size();
        if (in.get_element_type() == ov::element::f32) {
            auto* ptr_in = in.data<float>();
            auto* ptr_out1 = out0.data<float>();
            auto* ptr_out2 = out1.data<float>();
            for (size_t i = 0; i < total; i++) {
                ptr_out1[i] = ptr_in[i] + pBias0[0];
                ptr_out2[i] = ptr_in[i] + pBias1[0];
            }
        }

        return true;
    }
};

const float CONST_BIAS[2] = {0.1f, 0.2f};

using CustomOpDynamicTestParams = std::tuple<std::vector<ov::Shape>,            // input shape
                                             std::vector<std::vector<float>>>;  // input data
class CustomOpDynamic : public ov::test::TestsCommon, public testing::WithParamInterface<CustomOpDynamicTestParams> {
    void SetUp() override {
        generate_config_files();
    };

    void TearDown() override {
        ov::test::utils::removeFile(config_cl);
        ov::test::utils::removeFile(config_cl_2);
        ov::test::utils::removeFile(config_xml);
    }

public:
    static std::string getTestCaseName(const testing::TestParamInfo<CustomOpDynamicTestParams>& obj) {
        std::vector<ov::Shape> input_shapes;
        std::vector<std::vector<float>> input_datas;
        std::tie(input_shapes, input_datas) = obj.param;

        std::ostringstream result;
        result << "input_shape=";
        for (auto shape : input_shapes) {
            result << shape;
        }
        return result.str();
    }

    static const size_t dim1 = 1;
    void run() {
        std::vector<ov::Shape> input_shapes;
        std::vector<std::vector<float>> input_datas;
        std::tie(input_shapes, input_datas) = GetParam();
        ASSERT_TRUE(input_shapes.size() == input_datas.size());

        ov::Core core;
        float alpha = 1.0, beta = 0.1;
        const size_t output_num = 2; // dynamic model has 2 outputs.
        auto model = generate_model_with_custom_add_op(alpha, beta, ov::PartialShape{-1, dim1, -1}, "dynamic");

        ov::AnyMap config = {ov::hint::inference_precision(ov::element::f32), {"CONFIG_FILE", config_xml}};
        auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, config);

        check_custom_op_num(compiled_model, output_num);

        auto ireq = compiled_model.create_infer_request();
        for (size_t i = 0; i < input_datas.size(); i++) {
            auto input = ov::Tensor({ov::element::f32}, input_shapes[i], input_datas[i].data());
            ireq.set_input_tensor(0, input);
            ireq.infer();
            check_output(ireq, input, alpha, beta, output_num);
        }
    }

    void check_custom_op_num(ov::CompiledModel& compiled_model, int expected_output_num) {
        auto runtime_graph = compiled_model.get_runtime_model();
        auto ops = runtime_graph->get_ordered_ops();

        int found_custom_op_num = 0;
        for (auto op : ops) {
            if (op->get_rt_info()[ov::exec_model_info::LAYER_TYPE].as<std::string>() == "CustomGPUPrimitive") {
                found_custom_op_num++;
            }
        }
        ASSERT_EQ(found_custom_op_num, expected_output_num);
    }

    void check_output(ov::InferRequest ireq, ov::Tensor& input, float alpha, float beta, size_t output_num) {
        for (size_t j = 0; j < output_num; j++) {
            auto output = ireq.get_output_tensor(j);
            std::vector<float> actual(output.data<float>(), output.data<float>() + output.get_size());

            ASSERT_EQ(output.get_element_type(), element::f32);

            float* inp_data = input.data<float>();
            for (size_t i = 0; i < output.get_size(); i++) {
                ASSERT_FLOAT_EQ(actual[i], inp_data[i] * alpha + beta + (output_num == 1u ? 0 : CONST_BIAS[j]));
            }
        }
    }

protected:
    std::string config_cl;
    std::string config_cl_2;
    std::string config_xml;

    void generate_config_files() {
        config_cl = ov::test::utils::generateTestFilePrefix() + "_custom_op_dynamic.cl";
        config_cl_2 = ov::test::utils::generateTestFilePrefix() + "_custom_op_dynamic_2.cl";
        config_xml = ov::test::utils::generateTestFilePrefix() + "_custom_op_dynamic.xml";

        std::string content_cl = R"(
        __kernel void custom_add_kernel(
            __global const INPUT0_TYPE* inp0,
            __global OUTPUT0_TYPE* outp) {
            const uint b = (uint)get_global_id(0);
            const uint f = (uint)get_global_id(1);
            const uint y = (uint)get_global_id(2);
            #if INPUT0_DIMS_SIZE == 4
                const uint x = 0;
            #endif
    
            const unsigned src_index = b*INPUT0_DIMS[1]*INPUT0_DIMS[2]*INPUT0_DIMS[3] + f*INPUT0_DIMS[2]*INPUT0_DIMS[3] + y*INPUT0_DIMS[3] + x;
            const unsigned dst_index = src_index;
    
            outp[dst_index] = inp0[src_index] * alpha + beta;
        })";

        std::string content_cl_2 = R"(
        __kernel void custom_add_with_2_outputs_kernel(
            __global const INPUT0_TYPE* inp0,
            __global const INPUT1_TYPE* inp1,
            __global const INPUT2_TYPE* inp2,
            __global OUTPUT0_TYPE* outp0,
            __global OUTPUT1_TYPE* outp1) {
            int b = get_global_id(0);
            int f = get_global_id(1);
            int y = get_global_id(2);
            const unsigned id = b*INPUT0_DIMS[1]*INPUT0_DIMS[2]*INPUT0_DIMS[3] + f*INPUT0_DIMS[2]*INPUT0_DIMS[3] + y*INPUT0_DIMS[3];
            outp0[id] = inp0[id] + inp1[0];
            outp1[id] = inp0[id] + inp2[0];
        })";

        std::string content_xml = R"(
            <CustomLayer name="CustomAddOp" type="SimpleGPU" version="1">
                <Kernel entry="custom_add_kernel">
                    <Source filename=")" + config_cl + R"("/>
                    <Define name="alpha" type="float" param="alpha" default="1.0"/>
                    <Define name="beta" type="float" param="beta" default="0.1"/>
                </Kernel>
                <Buffers>
                    <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
                    <Tensor arg-index="1" type="output" port-index="0" format="BFYX"/>
                </Buffers>
                <CompilerOptions options="-cl-mad-enable"/>
                <WorkSizes global="B,F,Y"/>
            </CustomLayer>)";

        std::string content_xml_2 = R"(
            <CustomLayer name="CustomAdd2OutputsOp" type="SimpleGPU" version="1">
            <Kernel entry="custom_add_with_2_outputs_kernel">
                <Source filename=")" + config_cl_2 + R"("/>
            </Kernel>
            <Buffers>
                <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
                <Tensor arg-index="1" type="input" port-index="1" format="BFYX"/>
                <Tensor arg-index="2" type="input" port-index="2" format="BFYX"/>
                <Tensor arg-index="3" type="output" port-index="0" format="BFYX"/>
                <Tensor arg-index="4" type="output" port-index="1" format="BFYX"/>
            </Buffers>
            <CompilerOptions options="-cl-mad-enable"/>
            <WorkSizes global="B,F,Y"/>
            </CustomLayer>
        )";

        ov::test::utils::createFile(config_cl, content_cl);
        ov::test::utils::createFile(config_cl_2, content_cl_2);
        ov::test::utils::createFile(config_xml, content_xml + content_xml_2);
    }

    std::shared_ptr<ov::Model> generate_model_with_custom_add_op(float alpha, float beta, ov::PartialShape inp_shape, const std::string& model_name_suffix ) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inp_shape);
        auto op_custom_1 = std::make_shared<CustomAddOp>(input, alpha, beta);

        if (model_name_suffix == "static") {
            auto result = std::make_shared<ov::op::v0::Result>(op_custom_1->output(0));
            return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "model_with_custom_op_" + model_name_suffix);
        }

        auto const1 = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, std::vector<size_t>{1});
        const1->set_friendly_name("Const_1");
        const1->fill_data(ov::element::f32, CONST_BIAS[0]);
        auto const2 = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, std::vector<size_t>{1});
        const2->set_friendly_name("Const_2");
        const2->fill_data(ov::element::f32, CONST_BIAS[1]);

        auto op_custom_2 = std::make_shared<CustomAdd2OutputsOp>(ov::OutputVector{op_custom_1->output(0), const1->output(0), const2->output(0)});

        auto result_1 = std::make_shared<ov::op::v0::Result>(op_custom_2->output(0));
        auto result_2 = std::make_shared<ov::op::v0::Result>(op_custom_2->output(1));
        return std::make_shared<ov::Model>(ov::ResultVector{result_1, result_2}, ov::ParameterVector{input}, "model_with_custom_op_" + model_name_suffix);
    }
};

class CustomOpStatic : public CustomOpDynamic {
public:
    void run() {
        std::vector<ov::Shape> input_shapes;
        std::vector<std::vector<float>> input_datas;
        std::tie(input_shapes, input_datas) = GetParam();
        ASSERT_EQ(input_shapes.size(), input_datas.size());
        ASSERT_EQ(input_shapes.size(), 1u);

        ov::Core core;
        float alpha = 1.0, beta = 0.1;
        const size_t output_num = 1; // static model has 1 outputs.
        auto model = generate_model_with_custom_add_op(alpha, beta, ov::PartialShape(input_shapes[0]), "static");

        ov::AnyMap config = {ov::hint::inference_precision(ov::element::f32), {"CONFIG_FILE", config_xml}};
        auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, config);

        check_custom_op_num(compiled_model, output_num);

        auto ireq = compiled_model.create_infer_request();
        auto input = ov::Tensor({ov::element::f32}, input_shapes[0], input_datas[0].data());
        ireq.set_input_tensor(0, input);
        ireq.infer();

        check_output(ireq, input, alpha, beta, output_num);
    }
};

TEST_P(CustomOpDynamic, Accuracy) {
    run();
}

TEST_P(CustomOpStatic, Accuracy) {
    run();
}

const std::vector<ov::Shape> input_shapes{{1, CustomOpDynamic::dim1, 2}, {2, CustomOpDynamic::dim1, 3}};
const std::vector<std::vector<float>> input_datas{{0.2, 0.4}, {0.2, 0.4, 0.3, 0.5, 0.7, 0.9}};

INSTANTIATE_TEST_SUITE_P(smoke_GPU_Accuracy,
                         CustomOpDynamic,
                         ::testing::Combine(::testing::Values(input_shapes), ::testing::Values(input_datas)),
                         CustomOpDynamic::getTestCaseName);

const std::vector<ov::Shape> input_static_shapes{{2, 2, 3}};
const std::vector<std::vector<float>> input_static_datas{{0.2, 0.4, 0.3, 0.5, 0.7, 0.9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6}};

INSTANTIATE_TEST_SUITE_P(smoke_GPU_Accuracy,
                         CustomOpStatic,
                         ::testing::Combine(::testing::Values(input_static_shapes), ::testing::Values(input_static_datas)),
                         CustomOpStatic::getTestCaseName);

class CustomTwoOutputsOp : public ov::op::Op {
public:
    OPENVINO_OP("CustomTwoOutputsOp", "gpu_opset");

    CustomTwoOutputsOp() = default;

    explicit CustomTwoOutputsOp(const ov::OutputVector& inputs) : Op(inputs) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_size(2);
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
        set_output_type(1, get_input_element_type(0), get_input_partial_shape(0));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        return std::make_shared<CustomTwoOutputsOp>(new_args);
    }
};

class CustomTakeSecondOp : public ov::op::Op {
public:
    OPENVINO_OP("CustomTakeSecondOp", "gpu_opset");

    CustomTakeSecondOp() = default;

    CustomTakeSecondOp(const ov::Output<ov::Node>& first, const ov::Output<ov::Node>& second) : Op({first, second}) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        set_output_size(1);
        set_output_type(0, get_input_element_type(1), get_input_partial_shape(1));
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        OPENVINO_ASSERT(new_args.size() == 2, "Incorrect number of new arguments");
        return std::make_shared<CustomTakeSecondOp>(new_args[0], new_args[1]);
    }
};

class CustomOpOutputPort : public ov::test::TestsCommon {
protected:
    void SetUp() override {
        const auto prefix = ov::test::utils::generateTestFilePrefix() + "_custom_op_output_port";
        producer_cl = prefix + "_producer.cl";
        consumer_cl = prefix + "_consumer.cl";
        config_xml = prefix + ".xml";
    }

    void TearDown() override {
        ov::test::utils::removeFile(producer_cl);
        ov::test::utils::removeFile(consumer_cl);
        ov::test::utils::removeFile(config_xml);
    }

    ov::InferRequest create_infer_request(const std::shared_ptr<ov::Model>& model) {
        ov::AnyMap config = {ov::hint::inference_precision(ov::element::f32), {"CONFIG_FILE", config_xml}};
        return core.compile_model(model, ov::test::utils::DEVICE_GPU, config).create_infer_request();
    }

    static ov::Tensor make_input(const ov::Shape& shape, float start) {
        ov::Tensor tensor(ov::element::f32, shape);
        for (size_t i = 0; i < tensor.get_size(); i++) {
            tensor.data<float>()[i] = start + static_cast<float>(i);
        }
        return tensor;
    }

    const ov::PartialShape dynamic_shape{-1, 1, -1};
    const std::vector<ov::Shape> infer_shapes{{1, 1, 2}, {2, 1, 3}};

    ov::Core core;
    std::string producer_cl;
    std::string consumer_cl;
    std::string config_xml;
};

// The producer has more outputs than inputs, so output port 1 is not a valid input port index.
TEST_F(CustomOpOutputPort, smoke_MoreOutputsThanInputs) {
    ov::test::utils::createFile(producer_cl, R"(
        __kernel void two_outputs(__global const INPUT0_TYPE* input, __global OUTPUT0_TYPE* output0, __global OUTPUT1_TYPE* output1) {
            const uint id = get_global_id(0);
            output0[id] = input[id] + 1;
            output1[id] = input[id] * 2;
        })");
    ov::test::utils::createFile(config_xml, R"(
        <CustomLayer name="CustomTwoOutputsOp" type="SimpleGPU" version="1">
            <Kernel entry="two_outputs">
                <Source filename=")" + producer_cl + R"("/>
            </Kernel>
            <Buffers>
                <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
                <Tensor arg-index="1" type="output" port-index="0" format="BFYX"/>
                <Tensor arg-index="2" type="output" port-index="1" format="BFYX"/>
            </Buffers>
            <WorkSizes global="B*F*Y*X,1,1"/>
        </CustomLayer>)");

    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, dynamic_shape);
    auto producer = std::make_shared<CustomTwoOutputsOp>(ov::OutputVector{param});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{producer->output(0), producer->output(1)}, ov::ParameterVector{param});

    auto infer_request = create_infer_request(model);
    for (const auto& shape : infer_shapes) {
        const auto input = make_input(shape, 3.f);
        infer_request.set_input_tensor(input);
        infer_request.infer();

        const auto output0 = infer_request.get_output_tensor(0);
        const auto output1 = infer_request.get_output_tensor(1);
        ASSERT_EQ(output0.get_shape(), shape);
        ASSERT_EQ(output1.get_shape(), shape);
        for (size_t i = 0; i < input.get_size(); i++) {
            const auto value = input.data<const float>()[i];
            EXPECT_FLOAT_EQ(output0.data<const float>()[i], value + 1) << "shape " << shape << " index " << i;
            EXPECT_FLOAT_EQ(output1.data<const float>()[i], value * 2) << "shape " << shape << " index " << i;
        }
    }
}

// format="ANY" adds no reorder between the custom layers, so the consumer is bound directly to the producer's output port 1.
TEST_F(CustomOpOutputPort, smoke_ConsumerReadsConnectedOutputPort) {
    ov::test::utils::createFile(producer_cl, R"(
        __kernel void two_outputs(__global const INPUT0_TYPE* input0, __global const INPUT1_TYPE* input1,
                                  __global OUTPUT0_TYPE* output0, __global OUTPUT1_TYPE* output1) {
            const uint id = get_global_id(0);
            output0[id] = input0[id] + input1[id];
            output1[id] = input0[id] * input1[id];
        })");
    ov::test::utils::createFile(consumer_cl, R"(
        __kernel void take_second(__global const INPUT0_TYPE* first, __global const INPUT1_TYPE* second, __global OUTPUT0_TYPE* output) {
            const uint id = get_global_id(0);
            output[id] = second[id];
        })");
    ov::test::utils::createFile(config_xml, R"(
        <CustomLayer name="CustomTwoOutputsOp" type="SimpleGPU" version="1">
            <Kernel entry="two_outputs">
                <Source filename=")" + producer_cl + R"("/>
            </Kernel>
            <Buffers>
                <Tensor arg-index="0" type="input" port-index="0" format="BFYX"/>
                <Tensor arg-index="1" type="input" port-index="1" format="BFYX"/>
                <Tensor arg-index="2" type="output" port-index="0" format="BFYX"/>
                <Tensor arg-index="3" type="output" port-index="1" format="BFYX"/>
            </Buffers>
            <WorkSizes global="B*F*Y*X,1,1"/>
        </CustomLayer>
        <CustomLayer name="CustomTakeSecondOp" type="SimpleGPU" version="1">
            <Kernel entry="take_second">
                <Source filename=")" + consumer_cl + R"("/>
            </Kernel>
            <Buffers>
                <Tensor arg-index="0" type="input" port-index="0" format="ANY"/>
                <Tensor arg-index="1" type="input" port-index="1" format="ANY"/>
                <Tensor arg-index="2" type="output" port-index="0" format="BFYX"/>
            </Buffers>
            <WorkSizes global="B*F*Y*X,1,1"/>
        </CustomLayer>)");

    auto param0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, dynamic_shape);
    auto param1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, dynamic_shape);
    auto producer = std::make_shared<CustomTwoOutputsOp>(ov::OutputVector{param0, param1});
    auto consumer = std::make_shared<CustomTakeSecondOp>(producer->output(0), producer->output(1));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{consumer}, ov::ParameterVector{param0, param1});

    auto infer_request = create_infer_request(model);
    for (const auto& shape : infer_shapes) {
        const auto input0 = make_input(shape, 10.f);
        const auto input1 = make_input(shape, 1.f);
        infer_request.set_input_tensor(0, input0);
        infer_request.set_input_tensor(1, input1);
        infer_request.infer();

        const auto output = infer_request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), shape);
        for (size_t i = 0; i < output.get_size(); i++) {
            const auto expected = input0.data<const float>()[i] * input1.data<const float>()[i];
            EXPECT_FLOAT_EQ(output.data<const float>()[i], expected) << "shape " << shape << " index " << i;
        }
    }
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
