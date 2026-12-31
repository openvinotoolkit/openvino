// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// An operation that derives from a built-in operation is matched as its ancestor by the GPU plugin. When a runtime
// extension kernel provider exists for such an operation, the plugin must reject it with a clear error instead of
// silently running the built-in implementation (extension operations derive directly from ov::op::Op).
// The operation and the provider are defined in this test and registered in-process with ov::Core::add_extension().

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

using namespace ov::intel_gpu::ext;

// Deliberately wrong: it derives from a built-in operation.
class DerivedRelu : public ov::op::v0::Relu {
public:
    OPENVINO_OP("DerivedRelu", "test", ov::op::v0::Relu);
    DerivedRelu() = default;
    explicit DerivedRelu(const ov::Output<ov::Node>& arg) : ov::op::v0::Relu(arg) {}
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        check_new_args_count(this, new_args);
        return std::make_shared<DerivedRelu>(new_args.at(0));
    }
};

// y = -x: differs from the built-in Relu, so that a silent fallback to the inherited implementation is visible.
class NegateProvider final : public IGpuKernelProvider {
public:
    std::string content_hash() const override {
        return "derived-op-test-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 1 && view.inputs[0].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "negate";
        stage.language = KernelLanguage::OCL;
        stage.source = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict y, uint n) {\n"
                       "    const uint i = get_global_id(0);\n"
                       "    if (i < n) {\n"
                       "        y[i] = -x[i];\n"
                       "    }\n"
                       "}\n";
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const size_t n = view.inputs.at(0).element_count();
        out.lws = {16, 1, 1};
        out.gws = {(n + 15) / 16 * 16, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class TestExtension final : public GpuExtension {
public:
    explicit TestExtension(ov::DiscreteTypeInfo provider_type) : m_type(provider_type) {}
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(m_type, std::make_shared<NegateProvider>(), error);
    }

private:
    ov::DiscreteTypeInfo m_type;
};

bool has_gpu(ov::Core& core) {
    const auto devices = core.get_available_devices();
    return std::any_of(devices.begin(), devices.end(), [](const std::string& d) {
        return d.rfind("GPU", 0) == 0;
    });
}

// x -> Relu (built-in, "plain_relu") -> DerivedRelu ("derived_relu") -> Result
std::shared_ptr<ov::Model> make_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});
    auto plain = std::make_shared<ov::op::v0::Relu>(x);
    plain->set_friendly_name("plain_relu");
    auto derived = std::make_shared<DerivedRelu>(plain);
    derived->set_friendly_name("derived_relu");
    return std::make_shared<ov::Model>(std::make_shared<ov::op::v0::Result>(derived), ov::ParameterVector{x});
}

class DerivedOpGpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!has_gpu(m_core)) {
            GTEST_SKIP() << "No GPU device available";
        }
    }

    ov::Core m_core;
};

}  // namespace

// The provider is registered for the exact type of an operation that derives from the built-in Relu: query_model must
// not claim support and compile_model must fail loudly.
TEST_F(DerivedOpGpu, derived_from_builtin_with_provider_is_rejected) {
    m_core.add_extension(std::make_shared<TestExtension>(DerivedRelu::get_type_info_static()));
    const auto model = make_model();

    const auto supported = m_core.query_model(model, "GPU");
    EXPECT_NE(supported.find("plain_relu"), supported.end());
    EXPECT_EQ(supported.find("derived_relu"), supported.end());

    try {
        m_core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        FAIL() << "compile_model must reject an extension operation that derives from a built-in operation";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("derives from built-in operation"), std::string::npos) << message;
        EXPECT_NE(message.find("derived_relu"), std::string::npos) << message;
    }
}

// Without a provider for its type the same operation is an ordinary Relu for the plugin (models without extension
// operations are not affected by a loaded extension).
TEST_F(DerivedOpGpu, derived_from_builtin_without_provider_uses_builtin_factory) {
    m_core.add_extension(std::make_shared<TestExtension>(ov::DiscreteTypeInfo{"UnrelatedOp", "test"}));
    const auto model = make_model();

    const auto supported = m_core.query_model(model, "GPU");
    EXPECT_NE(supported.find("derived_relu"), supported.end());

    auto compiled = m_core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    auto request = compiled.create_infer_request();
    ov::Tensor input(ov::element::f32, ov::Shape{1, 16});
    auto* in = input.data<float>();
    for (size_t i = 0; i < input.get_size(); ++i) {
        in[i] = static_cast<float>(i) - 8.0f;
    }
    request.set_input_tensor(input);
    request.infer();
    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_size(), input.get_size());
    for (size_t i = 0; i < output.get_size(); ++i) {
        EXPECT_FLOAT_EQ(output.data<float>()[i], std::max(in[i], 0.0f)) << "index " << i;
    }
}
