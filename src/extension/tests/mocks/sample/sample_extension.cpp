// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// The sample runtime extension: the reference every extension in this directory is modelled on. It is a test artifact
// only (a MODULE in the test directory of the package, never in the runtime_extension component): the shipped
// libopenvino_runtime_extension keeps a pure framework skeleton (src/extension/src/) and ships no operation.
//
//   ve1::SampleScaleAdd : y = x * alpha + beta, optionally followed by ReLU (GPU only, has_evaluate() == false)
//   FuseSampleScaleAdd       Add(Multiply(x, alpha), beta) -> ve1::SampleScaleAdd   (PRE_GPU_TRANSFORMATIONS)
//   FuseSampleScaleAddRelu   Relu(ve1::SampleScaleAdd) -> ve1::SampleScaleAdd(relu) (PRE_GPU_TRANSFORMATIONS)
//
// Layout: one file, one MODULE, like tests/mocks/complex/pair_extension.cpp. The kernel source is an inline string and
// the content hash is a literal, so the sample depends neither on generated headers nor on the sources of the library.
//
// The same source is compiled twice (tests/CMakeLists.txt): as ov_ext_sample_extension (the MODULE the functional tests
// load) and, compiled into the unit tests, as the implementation of the tests of the SPI. It is built against the single
// SPI of this tree and carries no version conditional.
//
// Two compile-time macros build the order-sensitive variants of the pass fingerprint (tests/CMakeLists.txt):
//   OV_EXT_SAMPLE_EXT_NAME          the extension_name of the MODULE (default "ov_ext_sample_extension");
//   OV_EXT_SAMPLE_REVERSE_PASS_ORDER  register FuseSampleScaleAddRelu before FuseSampleScaleAdd.
// Every other byte of the two libraries is identical, so only the registration order distinguishes them.

#ifndef OV_EXT_SAMPLE_EXT_NAME
#    define OV_EXT_SAMPLE_EXT_NAME "ov_ext_sample_extension"
#endif

#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::op::extension::ve1 {

/**
 * @brief y = x * alpha + beta (element-wise), optionally followed by ReLU.
 *
 * The namespace is the `ve1` one of the developer API operations, but the class deliberately carries no
 * OV_RUNTIME_EXTENSION_API, is not listed in ops.yaml and is not exported by the library, so a `ve1::Sample*` type can
 * never collide with a production `ve1::` operation. GPU only: there is no evaluate(), CPU reports it as unsupported.
 */
class SampleScaleAdd : public ov::op::Op {
public:
    OPENVINO_OP("SampleScaleAdd", "ve1");

    SampleScaleAdd() = default;
    SampleScaleAdd(const ov::Output<ov::Node>& x, float alpha, float beta, bool relu = false)
        : ov::op::Op({x}),
          m_alpha(alpha),
          m_beta(beta),
          m_relu(relu) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 1, "SampleScaleAdd expects exactly one input");
        const auto& et = get_input_element_type(0);
        NODE_VALIDATION_CHECK(this,
                              et == ov::element::f32 || et == ov::element::f16 || et.is_dynamic(),
                              "SampleScaleAdd supports f32 and f16 inputs only, got ",
                              et);
        set_output_type(0, et, get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("alpha", m_alpha);
        visitor.on_attribute("beta", m_beta);
        visitor.on_attribute("relu", m_relu);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        check_new_args_count(this, new_args);
        return std::make_shared<SampleScaleAdd>(new_args.at(0), m_alpha, m_beta, m_relu);
    }

    bool has_evaluate() const override {
        return false;
    }

    float get_alpha() const {
        return m_alpha;
    }
    float get_beta() const {
        return m_beta;
    }
    bool get_relu() const {
        return m_relu;
    }

private:
    float m_alpha = 1.0f;
    float m_beta = 0.0f;
    bool m_relu = false;
};

}  // namespace ov::op::extension::ve1

namespace ov::op::extension::pass {
namespace {

float scalar_value(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    OPENVINO_ASSERT(constant, "FuseSampleScaleAdd: matched node is expected to be v0::Constant");
    return constant->cast_vector<float>()[0];
}

}  // namespace

/// @brief Add(Multiply(x, scalar_alpha), scalar_beta) -> ve1::SampleScaleAdd(x, alpha, beta).
class FuseSampleScaleAdd : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseSampleScaleAdd");
    FuseSampleScaleAdd() {
        using namespace ov::pass::pattern;
        const auto is_scalar_constant = [](const ov::Output<ov::Node>& output) {
            return ov::shape_size(output.get_shape()) == 1;
        };
        auto x = any_input(type_matches_any({ov::element::f32, ov::element::f16}));
        auto alpha = wrap_type<ov::op::v0::Constant>(is_scalar_constant);
        auto mul = wrap_type<ov::op::v1::Multiply>({x, alpha}, consumers_count(1));
        auto beta = wrap_type<ov::op::v0::Constant>(is_scalar_constant);
        auto add = wrap_type<ov::op::v1::Add>({mul, beta});

        ov::matcher_pass_callback callback = [=](ov::pass::pattern::Matcher& m) {
            const auto& map = m.get_pattern_value_map();
            const auto add_node = map.at(add).get_node_shared_ptr();
            const auto x_out = map.at(x);
            // The scalars must not broadcast x. This compares the shapes of two matched nodes, so the pattern cannot
            // express it.
            if (add_node->get_output_partial_shape(0) != x_out.get_partial_shape()) {
                return false;
            }
            auto fused =
                std::make_shared<ve1::SampleScaleAdd>(x_out, scalar_value(map.at(alpha)), scalar_value(map.at(beta)));
            fused->set_friendly_name(add_node->get_friendly_name());
            ov::copy_runtime_info({map.at(mul).get_node_shared_ptr(), add_node}, fused);
            ov::replace_node(add_node, fused);
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(add, "FuseSampleScaleAdd"), callback);
    }
};

/// @brief Relu(ve1::SampleScaleAdd(x)) -> ve1::SampleScaleAdd(x, relu=true).
/// @details Registered right after FuseSampleScaleAdd (both PRE_GPU_TRANSFORMATIONS), so it also fuses the
/// SampleScaleAdd that pass produces (D4). The SampleScaleAdd must have the Relu as its only consumer.
class FuseSampleScaleAddRelu : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseSampleScaleAddRelu");
    FuseSampleScaleAddRelu() {
        using namespace ov::pass::pattern;
        auto scale_add = wrap_type<ve1::SampleScaleAdd>(consumers_count(1) && [](const ov::Output<ov::Node>& output) {
            return !ov::as_type_ptr<ve1::SampleScaleAdd>(output.get_node_shared_ptr())->get_relu();
        });
        auto relu = wrap_type<ov::op::v0::Relu>({scale_add});

        ov::matcher_pass_callback callback = [=](ov::pass::pattern::Matcher& m) {
            const auto& map = m.get_pattern_value_map();
            auto relu_node = map.at(relu).get_node_shared_ptr();
            auto sa = ov::as_type_ptr<ve1::SampleScaleAdd>(map.at(scale_add).get_node_shared_ptr());
            OPENVINO_ASSERT(sa, "FuseSampleScaleAddRelu: matched node is expected to be ve1::SampleScaleAdd");
            auto fused = std::make_shared<ve1::SampleScaleAdd>(sa->input_value(0), sa->get_alpha(), sa->get_beta(), true);
            // The fused operation keeps the name of the main operation (SampleScaleAdd); the Relu name is kept in the
            // fused names (copy_runtime_info) and its output tensor names stay on the model output.
            fused->set_friendly_name(sa->get_friendly_name());
            fused->output(0).set_names(relu_node->output(0).get_names());
            ov::copy_runtime_info({sa, relu_node}, fused);
            ov::replace_node(relu_node, fused);
            return true;
        };
        register_matcher(std::make_shared<ov::pass::pattern::Matcher>(relu, "FuseSampleScaleAddRelu"), callback);
    }
};

}  // namespace ov::op::extension::pass

namespace {

using namespace ov::intel_gpu::ext;

constexpr size_t kLocalSize = 64;

constexpr const char* kScaleAddKernel = R"CL(
// y = x * ALPHA + BETA, followed by ReLU when RELU == 1. T, ALPHA, BETA and RELU are JIT constants of the provider.
__kernel void KERNEL_NAME(const __global T* restrict x, __global T* restrict y, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        float v = (float)x[i] * (float)(ALPHA) + (float)(BETA);
#if RELU
        v = fmax(v, 0.0f);
#endif
        y[i] = (T)v;
    }
}
)CL";

// An attribute as an OpenCL C float literal with enough precision.
std::string float_literal(double v) {
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss << std::setprecision(9) << std::showpoint << static_cast<float>(v) << "f";
    return ss.str();
}

void fill_dispatch(const RuntimeView& view, DispatchSpec& out) {
    const size_t n = view.inputs.at(0).element_count();
    const size_t rounded = ((n + kLocalSize - 1) / kLocalSize) * kLocalSize;
    out.gws = {rounded == 0 ? kLocalSize : rounded, 1, 1};
    out.lws = {kLocalSize, 1, 1};
    out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
}

/// @brief Single stage OpenCL provider of ve1::SampleScaleAdd.
class SampleScaleAddProvider final : public IGpuKernelProvider {
public:
    std::string provider_id() const override {
        return "SampleScaleAdd@ve1";
    }
    std::string content_hash() const override {
        // A literal: the sample is not built from the sources of the library, so there is no generated sources_hash.
        return "ov-ext-sample-scale-add-v1";
    }
    bool validate(const NodeView& view) const override {
        if (view.inputs.size() != 1 || view.outputs.size() != 1) {
            return false;
        }
        const auto& et = view.inputs[0].type;
        if (et == ov::element::f16) {
            return view.device.supports_fp16;
        }
        return et == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<StageSpec> make_stages(const NodeView& view) const override {
        StageSpec stage;
        stage.name = "main";
        stage.language = KernelLanguage::OCL;
        stage.source = kScaleAddKernel;
        const bool f16 = view.inputs.at(0).type == ov::element::f16;
        // A compiled model captured before the attribute existed has no "relu" entry.
        const auto relu_it = view.attrs.find("relu");
        const bool relu = relu_it != view.attrs.end() && relu_it->second.as<bool>();
        stage.defines = {{"T", f16 ? "half" : "float"},
                         {"RELU", relu ? "1" : "0"},
                         {"ALPHA", float_literal(view.attrs.at("alpha").as<double>())},
                         {"BETA", float_literal(view.attrs.at("beta").as<double>())}};
        if (f16) {
            stage.source = "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" + stage.source;
        }
        stage.build_options = "-cl-mad-enable";
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t /*stage_idx*/, const RuntimeView& view, DispatchSpec& out) const override {
        fill_dispatch(view, out);
    }
};

class SampleGpuExtension final : public GpuExtension {
public:
    const char* content_hash() const noexcept override {
        return "ov-ext-sample-passes-v1";
    }
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        using ov::op::extension::pass::FuseSampleScaleAdd;
        using ov::op::extension::pass::FuseSampleScaleAddRelu;
        if (!registry.register_provider(ov::op::extension::ve1::SampleScaleAdd::get_type_info_static(),
                                        std::make_shared<SampleScaleAddProvider>(),
                                        error)) {
            return false;
        }
        // The pass order is the (priority, name) order. The default order runs FuseSampleScaleAddRelu right after
        // FuseSampleScaleAdd, so it also fuses the SampleScaleAdd that pass produces. The reverse variant keeps the same
        // passes with the opposite order: a compilation cached under it must not be served to the default one.
#if defined(OV_EXT_SAMPLE_REVERSE_PASS_ORDER)
        constexpr int32_t kFuseScaleAddPriority = 1;
        constexpr int32_t kFuseScaleAddReluPriority = 0;
#else
        constexpr int32_t kFuseScaleAddPriority = 0;
        constexpr int32_t kFuseScaleAddReluPriority = 1;
#endif
        return registry.register_pass({"ov_ext_sample.FuseSampleScaleAdd",
                                       GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                       kFuseScaleAddPriority,
                                       [](ov::pass::Manager& manager, const GpuPassContext&) {
                                           manager.register_pass<FuseSampleScaleAdd>();
                                       }},
                                      error) &&
               registry.register_pass({"ov_ext_sample.FuseSampleScaleAddRelu",
                                       GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                       kFuseScaleAddReluPriority,
                                       [](ov::pass::Manager& manager, const GpuPassContext&) {
                                           manager.register_pass<FuseSampleScaleAddRelu>();
                                       }},
                                      error);
    }
};

// The extension objects of the sample.
#if defined(OV_EXT_SAMPLE_NO_ENTRY)
// Only the unit tests, which check the binders directly, compile this file in: nothing calls the factory there.
[[maybe_unused]]
#endif
std::vector<ov::Extension::Ptr> make_sample_extensions() {
    return {std::make_shared<ov::OpExtension<ov::op::extension::ve1::SampleScaleAdd>>(),
            std::make_shared<SampleGpuExtension>()};
}

}  // namespace

// The entry point exists only in the sample MODULE: the unit tests compile this file in as well (one copy of the
// providers and passes), and the two C entry points would then be defined twice in one executable.
#if !defined(OV_EXT_SAMPLE_NO_ENTRY)
OPENVINO_RUNTIME_EXTENSION_ENTRY(OV_EXT_SAMPLE_EXT_NAME,
                                 "0.0.0",
                                 make_sample_extensions)
#endif
