// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Test-only runtime extension with GPU operations that the shipped extension does not provide: two inputs, two
// outputs, several stages and attributes of different types. It exercises the generic plugin support of
// multi-input / multi-output operations (padding, nested programs, model cache) through the public API.
//
//   ExtPair  : out0 = a + b, out1 = a - b, one stage
//   ExtPair2 : same result, two stages whose names are equal after sanitizing ("s-1" / "s_1")
//   ExtHostScale : out = x * s, where the scalar s (input 1) is read on the host before every execution
//
// The extension also registers a PRE_GPU pass that replaces a Subtract carrying rt_info["ov_ext_test_pair_subtract"]
// by output 1 of ExtPair: a multi-output extension operation that only exists after the plugin transformations. Like
// every extension pass it runs only for a compilation with ov::internal::enable_runtime_extension_passes.

#include <cstdlib>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace {

using namespace ov::intel_gpu::ext;

// Attributes of the canonical types that the model cache has to serialize: the kernel provider checks them in
// dispatch() after a compile -> export -> import round trip.
const std::vector<std::string> kNames{"first", "second"};
const std::vector<float> kScales{0.5f, 2.0f};

class PairBase : public ov::op::Op {
public:
    PairBase() = default;
    PairBase(const ov::Output<ov::Node>& a, const ov::Output<ov::Node>& b) : ov::op::Op({a, b}) {}

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 2, "expects two inputs");
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
        set_output_type(1, get_input_element_type(0), get_input_partial_shape(0));
    }
    bool has_evaluate() const override {
        return false;
    }

protected:
    void visit_provider_attributes(ov::AttributeVisitor& visitor) {
        visitor.on_attribute("names", m_names);
        visitor.on_attribute("scales", m_scales);
    }

private:
    std::vector<std::string> m_names = kNames;
    std::vector<float> m_scales = kScales;  // read as the canonical std::vector<double>
};

class ExtPair : public PairBase {
public:
    OPENVINO_OP("ExtPair", "test");
    ExtPair() = default;
    ExtPair(const ov::Output<ov::Node>& a, const ov::Output<ov::Node>& b) : PairBase(a, b) {
        constructor_validate_and_infer_types();
    }
    // dtype, u32, count and shape only exercise the attribute handling of the tests, the kernel does not use them.
    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visit_provider_attributes(visitor);
        visitor.on_attribute("dtype", m_dtype);
        visitor.on_attribute("u32", m_u32);
        visitor.on_attribute("count", m_count);
        visitor.on_attribute("shape", m_shape);
        return true;
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        check_new_args_count(this, new_args);
        auto op = std::make_shared<ExtPair>(new_args.at(0), new_args.at(1));
        op->m_dtype = m_dtype;
        op->m_u32 = m_u32;
        op->m_count = m_count;
        op->m_shape = m_shape;
        return op;
    }

private:
    ov::element::Type m_dtype = ov::element::f32;
    uint32_t m_u32 = 0;
    size_t m_count = 0;
    ov::Shape m_shape;
};

class ExtPair2 : public PairBase {
public:
    OPENVINO_OP("ExtPair2", "test");
    ExtPair2() = default;
    ExtPair2(const ov::Output<ov::Node>& a, const ov::Output<ov::Node>& b) : PairBase(a, b) {
        constructor_validate_and_infer_types();
    }
    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visit_provider_attributes(visitor);
        return true;
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        check_new_args_count(this, new_args);
        return std::make_shared<ExtPair2>(new_args.at(0), new_args.at(1));
    }
};

constexpr const char* kPairSubtractFlag = "ov_ext_test_pair_subtract";

// out = x * s with a one element input s that the kernel provider reads on the host (host_read_inputs).
class ExtHostScale : public ov::op::Op {
public:
    OPENVINO_OP("ExtHostScale", "test");
    ExtHostScale() = default;
    ExtHostScale(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& s) : ov::op::Op({x, s}) {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 2, "expects two inputs");
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }
    bool visit_attributes(ov::AttributeVisitor&) override {
        return true;
    }
    bool has_evaluate() const override {
        return false;
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        check_new_args_count(this, new_args);
        return std::make_shared<ExtHostScale>(new_args.at(0), new_args.at(1));
    }
};

// Subtract(a, b) with the rt_info flag -> output 1 of ExtPair(a, b)
class FusePairSubtract : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FusePairSubtract");
    FusePairSubtract() {
        auto subtract = ov::pass::pattern::wrap_type<ov::op::v1::Subtract>();
        ov::matcher_pass_callback callback = [](ov::pass::pattern::Matcher& m) {
            auto node = m.get_match_root();
            if (!node->get_rt_info().count(kPairSubtractFlag)) {
                return false;
            }
            auto pair = std::make_shared<ExtPair>(node->input_value(0), node->input_value(1));
            pair->set_friendly_name(node->get_friendly_name() + "_pair");
            ov::copy_runtime_info(node, pair);
            ov::replace_node(node, ov::OutputVector{pair->output(1)});
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(subtract, "FusePairSubtract"), callback);
    }
};

const char* kBothOutputs = R"CL(
__kernel void KERNEL_NAME(const __global float* a, const __global float* b, __global float* o0, __global float* o1, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        o0[i] = a[i] + b[i];
        o1[i] = a[i] - b[i];
    }
}
)CL";
const char* kFirstOutput = R"CL(
__kernel void KERNEL_NAME(const __global float* a, const __global float* b, __global float* o0, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        o0[i] = a[i] + b[i];
    }
}
)CL";
const char* kSecondOutput = R"CL(
__kernel void KERNEL_NAME(const __global float* a, const __global float* b, __global float* o1, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        o1[i] = a[i] - b[i];
    }
}
)CL";

class PairProvider : public IGpuKernelProvider {
public:
    explicit PairProvider(bool two_stages) : m_two_stages(two_stages) {}

    std::string content_hash() const override {
        return "test-pair-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 2 && view.outputs.size() == 2 && view.inputs[0].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0), view.inputs.at(0)};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.language = KernelLanguage::OCL;
        if (!m_two_stages) {
            stage.name = "main";
            stage.source = kBothOutputs;
            stage.args = {{ArgKind::INPUT, 0},
                          {ArgKind::INPUT, 1},
                          {ArgKind::OUTPUT, 0},
                          {ArgKind::OUTPUT, 1},
                          {ArgKind::SCALAR, 0}};
            return {stage};
        }
        StageSpec first = stage;
        first.name = "s-1";
        first.source = kFirstOutput;
        first.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        StageSpec second = stage;
        second.name = "s_1";
        second.source = kSecondOutput;
        second.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::OUTPUT, 1}, {ArgKind::SCALAR, 0}};
        return {first, second};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        // Attributes must survive the compile -> export -> import round trip unchanged
        OPENVINO_ASSERT(view.attrs.at("names").as<std::vector<std::string>>() == kNames,
                        "attribute 'names' is corrupted");
        OPENVINO_ASSERT(view.attrs.at("scales").as<std::vector<double>>() == (std::vector<double>{0.5, 2.0}),
                        "attribute 'scales' is corrupted");
        const size_t n = view.inputs.at(0).element_count();
        const size_t rounded = ((n + 63) / 64) * 64;
        out.gws = {rounded == 0 ? 64 : rounded, 1, 1};
        out.lws = {64, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }

private:
    bool m_two_stages;
};

const char* kHostScale = R"CL(
__kernel void KERNEL_NAME(const __global float* x, __global float* y, uint n, float s) {
    const uint i = get_global_id(0);
    if (i < n) {
        y[i] = x[i] * s;
    }
}
)CL";

class HostScaleProvider : public IGpuKernelProvider {
public:
    std::string content_hash() const override {
        return "test-host-scale-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 2 && view.outputs.size() == 1 && view.inputs[0].type == ov::element::f32 &&
               view.inputs[1].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<uint32_t> host_read_inputs(const NodeView&) const override {
        return {1};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.language = KernelLanguage::OCL;
        stage.name = "main";
        stage.source = kHostScale;
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}, {ArgKind::SCALAR, 1}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const auto* scale = view.host_input(1);
        OPENVINO_ASSERT(scale != nullptr, "the host value of input 1 is missing");
        const size_t n = view.inputs.at(0).element_count();
        const size_t rounded = ((n + 63) / 64) * 64;
        out.gws = {rounded == 0 ? 64 : rounded, 1, 1};
        out.lws = {64, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n)), Scalar::make_f32(scale->as_scalar<float>())};
    }
};

class PairGpuExtension final : public GpuExtension {
public:
    const char* content_hash() const noexcept override {
        return "test.PairExtension.passes";
    }
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        bool ok = registry.register_provider(ExtPair::get_type_info_static(), std::make_shared<PairProvider>(false), error);
        ok &= registry.register_provider(ExtPair2::get_type_info_static(), std::make_shared<PairProvider>(true), error);
        ok &= registry.register_provider(ExtHostScale::get_type_info_static(), std::make_shared<HostScaleProvider>(), error);
        ok &= registry.register_pass(GpuPassDescriptor{"test.FusePairSubtract",
                                                       GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                                       0,
                                                       [](ov::pass::Manager& manager, const GpuPassContext&) {
                                                           manager.register_pass<FusePairSubtract>();
                                                       }},
                                     error);
        return ok;
    }
};

std::vector<ov::Extension::Ptr> make_extensions() {
    return {std::make_shared<ov::OpExtension<ExtPair>>(),
            std::make_shared<ov::OpExtension<ExtPair2>>(),
            std::make_shared<ov::OpExtension<ExtHostScale>>(),
            std::make_shared<PairGpuExtension>()};
}

}  // namespace

OPENVINO_RUNTIME_EXTENSION_ENTRY("test_pair_extension",
                                 "0.0.0",
                                 make_extensions)
