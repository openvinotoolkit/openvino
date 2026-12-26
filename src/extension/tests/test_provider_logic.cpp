// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1.5: GPU provider logic and plugin-side pass logic of the sample extension (mocks/sample), no GPU required.
// mocks/sample/sample_extension.cpp is compiled into this binary as a whole (sample_extension_under_test.cpp), so the
// providers and passes it declares in its anonymous namespace are the very objects the sample MODULE ships.

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"

namespace {

using namespace ov::intel_gpu::ext;
using ov::op::extension::pass::FuseSampleScaleAdd;
using ov::op::extension::pass::FuseSampleScaleAddRelu;
using ov::op::extension::ve1::SampleScaleAdd;

NodeView make_view(ov::element::Type et, std::vector<int64_t> dims, bool fp16 = true) {
    NodeView v;
    v.provider_id = "SampleScaleAdd@ve1";
    v.attrs = {{"alpha", 2.5}, {"beta", -1.0}};
    v.inputs = {TensorDesc{et, dims}};
    v.outputs = {TensorDesc{et, dims}};
    v.device.supports_fp16 = fp16;
    return v;
}

std::shared_ptr<ov::Model> make_mul_add_model(float alpha_v = 3.0f, float beta_v = -0.5f) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 4, 4});
    auto alpha = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {alpha_v});
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {beta_v});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, alpha);
    auto add = std::make_shared<ov::op::v1::Add>(mul, beta);
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
}

size_t count_sample_ops(const std::shared_ptr<ov::Model>& model) {
    size_t n = 0;
    for (const auto& op : model->get_ordered_ops()) {
        n += ov::is_type<SampleScaleAdd>(op) ? 1 : 0;
    }
    return n;
}

const char* define_value(const std::vector<StageSpec>& stages, const std::string& name) {
    for (const auto& d : stages.at(0).defines) {
        if (d.first == name) {
            return d.second.c_str();
        }
    }
    return "<missing>";
}

}  // namespace

//
// Operation class (shared with the developer API layout, but not exported and not listed in ops.yaml).
//

TEST(SampleScaleAddOp, IsGpuOnlyAndVisitsItsAttributes) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2});
    SampleScaleAdd op(x, 1.5f, 0.25f);
    EXPECT_FALSE(op.has_evaluate());
    EXPECT_STREQ(op.get_type_info().name, "SampleScaleAdd");
    EXPECT_STREQ(op.get_type_info().version_id, "ve1");
    EXPECT_EQ(op.get_output_partial_shape(0), (ov::PartialShape{2}));

    auto attrs = ov::read_attributes(op);
    EXPECT_DOUBLE_EQ(attrs.at("alpha").as<double>(), 1.5);
    EXPECT_DOUBLE_EQ(attrs.at("beta").as<double>(), 0.25);
    EXPECT_FALSE(attrs.at("relu").as<bool>());

    SampleScaleAdd relu_op(x, 1.5f, 0.25f, true);
    EXPECT_TRUE(ov::read_attributes(relu_op).at("relu").as<bool>());
}

TEST(SampleScaleAddOp, RejectsUnsupportedElementType) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{2});
    EXPECT_THROW(SampleScaleAdd(x, 1.0f, 0.0f), ov::Exception);
}

//
// Kernel provider.
//

TEST(SampleScaleAddProviderLogic, Validate) {
    SampleScaleAddProvider provider;
    EXPECT_TRUE(provider.validate(make_view(ov::element::f32, {1, 3, 8, 8})));
    EXPECT_TRUE(provider.validate(make_view(ov::element::f16, {1, 3, 8, 8})));
    EXPECT_FALSE(provider.validate(make_view(ov::element::f16, {1, 3, 8, 8}, false)));
    EXPECT_FALSE(provider.validate(make_view(ov::element::i32, {1, 3, 8, 8})));

    NodeView two_outputs = make_view(ov::element::f32, {1, 3, 8, 8});
    two_outputs.outputs.push_back(two_outputs.outputs.front());
    EXPECT_FALSE(provider.validate(two_outputs));
}

TEST(SampleScaleAddProviderLogic, InferOutputsEqualsInput) {
    SampleScaleAddProvider provider;
    const auto view = make_view(ov::element::f16, {-1, 3, -1, 8});
    const auto outputs = provider.infer_outputs(view);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].type, ov::element::f16);
    EXPECT_EQ(outputs[0].rank(), 4u);
    EXPECT_EQ(outputs[0].static_dim(1), 3);
    EXPECT_EQ(outputs[0].static_dim(3), 8);
    EXPECT_TRUE(outputs[0].is_dynamic(0));
    EXPECT_TRUE(outputs[0].is_dynamic(2));
    EXPECT_FALSE(outputs[0].is_dynamic(1));
    EXPECT_FALSE(outputs[0].is_static());
}

// A dynamic dimension is never read as a value: static_dim() and element_count() throw instead of yielding -1 or 0,
// and is_dynamic() is the query that tells the two cases apart.
TEST(SampleScaleAddProviderLogic, DynamicDimensionIsNeverRead) {
    const TensorDesc desc{ov::element::f32, {1, -1, 4}};
    EXPECT_EQ(desc.rank(), 3u);
    EXPECT_FALSE(desc.is_dynamic(0));
    EXPECT_TRUE(desc.is_dynamic(1));
    EXPECT_THROW(desc.static_dim(1), ov::Exception);
    EXPECT_THROW(desc.static_dim(3), ov::Exception);
    EXPECT_THROW(desc.element_count(), ov::Exception);

    const TensorDesc scalar{ov::element::f32, {}};
    EXPECT_EQ(scalar.rank(), 0u);
    EXPECT_TRUE(scalar.is_static());
    EXPECT_EQ(scalar.element_count(), 1u);

    const TensorDesc static_desc{ov::element::f32, {1, 3, 8, 8}};
    EXPECT_EQ(static_desc.element_count(), 192u);
}

TEST(SampleScaleAddProviderLogic, StagesAndDispatch) {
    SampleScaleAddProvider provider;
    const auto view = make_view(ov::element::f32, {1, 3, 8, 8});
    const auto stages = provider.make_stages(view);
    ASSERT_EQ(stages.size(), 1u);
    const auto& s = stages[0];
    EXPECT_EQ(s.name, "main");
    EXPECT_EQ(s.language, KernelLanguage::OCL);
    EXPECT_NE(s.source.find("KERNEL_NAME"), std::string::npos);
    ASSERT_EQ(s.args.size(), 3u);
    EXPECT_EQ(s.args[0].kind, ArgKind::INPUT);
    EXPECT_EQ(s.args[1].kind, ArgKind::OUTPUT);
    EXPECT_EQ(s.args[2].kind, ArgKind::SCALAR);
    EXPECT_STREQ(define_value(stages, "T"), "float");
    EXPECT_STREQ(define_value(stages, "RELU"), "0");
    // The attributes are JIT constants: alpha comes from the canonical double, beta keeps its sign.
    EXPECT_NE(std::string(define_value(stages, "ALPHA")).find("2.5"), std::string::npos);
    EXPECT_NE(std::string(define_value(stages, "BETA")).find("-1"), std::string::npos);

    RuntimeView rv;
    static_cast<NodeView&>(rv) = view;
    DispatchSpec d;
    provider.dispatch(0, rv, d);
    EXPECT_EQ(d.gws[0], 192u);  // 1*3*8*8 = 192 is a multiple of 64
    EXPECT_EQ(d.lws[0], 64u);
    ASSERT_EQ(d.scalars.size(), 1u);
    EXPECT_EQ(d.scalars[0].v.u32, 192u);

    rv.inputs[0] = TensorDesc{ov::element::f32, {1, 1, 1, 65}};
    provider.dispatch(0, rv, d);
    EXPECT_EQ(d.gws[0], 128u);
    EXPECT_EQ(d.scalars[0].v.u32, 65u);
}

TEST(SampleScaleAddProviderLogic, Fp16UsesTheHalfTypeAndTheExtensionPragma) {
    SampleScaleAddProvider provider;
    const auto stages = provider.make_stages(make_view(ov::element::f16, {1, 4}));
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_STREQ(define_value(stages, "T"), "half");
    EXPECT_EQ(stages[0].source.rfind("#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n", 0), 0u);
}

TEST(SampleScaleAddProviderLogic, ReluIsAJitConstant) {
    SampleScaleAddProvider provider;
    auto view = make_view(ov::element::f32, {1, 3, 8, 8});
    EXPECT_STREQ(define_value(provider.make_stages(view), "RELU"), "0");  // attribute absent
    view.attrs["relu"] = false;
    EXPECT_STREQ(define_value(provider.make_stages(view), "RELU"), "0");
    view.attrs["relu"] = true;
    EXPECT_STREQ(define_value(provider.make_stages(view), "RELU"), "1");
}

TEST(SampleScaleAddProviderLogic, ContentHashIsAStableLiteral) {
    SampleScaleAddProvider a, b;
    EXPECT_EQ(a.content_hash(), b.content_hash());
    EXPECT_EQ(a.content_hash(), std::string("ov-ext-sample-scale-add-v1"));
}

//
// HostValue::as_scalar: the host read path of a half precision scalar (a Constant of f16 / bf16 read on the host).
//

namespace {

template <typename Elem>
HostValue make_host_value(ov::element::Type type, const std::vector<Elem>& values) {
    HostValue v;
    v.type = type;
    v.bytes.resize(values.size() * sizeof(Elem));
    std::memcpy(v.bytes.data(), values.data(), v.bytes.size());
    return v;
}

}  // namespace

TEST(HostValueAsScalar, ReadsFp16AsFloatAndAsBothHalves) {
    const std::vector<ov::float16> values{ov::float16(2.5f), ov::float16(-1.25f), ov::float16(0.0f)};
    const auto v = make_host_value(ov::element::f16, values);

    EXPECT_FLOAT_EQ(v.as_scalar<float>(0), 2.5f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(1), -1.25f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(2), 0.0f);
    // The same type is returned bit-exactly.
    EXPECT_EQ(v.as_scalar<ov::float16>(0).to_bits(), values[0].to_bits());
    EXPECT_EQ(v.as_scalar<ov::float16>(1).to_bits(), values[1].to_bits());
    // Widening to bf16 goes through the value, not through the storage bits.
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::bfloat16>(0)), 2.5f);
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::bfloat16>(1)), -1.25f);
    // Out of range element of the same buffer.
    EXPECT_THROW(v.as_scalar<float>(3), ov::Exception);
}

TEST(HostValueAsScalar, ReadsBf16AsFloatAndAsBothHalves) {
    const std::vector<ov::bfloat16> values{ov::bfloat16(3.0f), ov::bfloat16(-0.5f), ov::bfloat16(1.0f)};
    const auto v = make_host_value(ov::element::bf16, values);

    EXPECT_FLOAT_EQ(v.as_scalar<float>(0), 3.0f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(1), -0.5f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(2), 1.0f);
    EXPECT_EQ(v.as_scalar<ov::bfloat16>(0).to_bits(), values[0].to_bits());
    EXPECT_EQ(v.as_scalar<ov::bfloat16>(1).to_bits(), values[1].to_bits());
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::float16>(0)), 3.0f);
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::float16>(1)), -0.5f);
    EXPECT_THROW(v.as_scalar<float>(3), ov::Exception);
}

// The two throw branches of HostValue::as_scalar: the index is out of range of the buffer, and the element type of the
// buffer is not one the host read path supports (f64: the storage of the f16 buffer below is two bytes per element, so
// reading it must never silently succeed either).
TEST(HostValueAsScalar, OutOfRangeAndUnsupportedElementTypeThrow) {
    const std::vector<ov::float16> values{ov::float16(1.0f), ov::float16(2.0f)};
    const auto v = make_host_value(ov::element::f16, values);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(0), 1.0f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(1), 2.0f);
    // Out of range index of a supported type.
    EXPECT_THROW(v.as_scalar<float>(2), ov::Exception);

    HostValue wrong;
    wrong.type = ov::element::f32;  // the bytes below are f16 pairs, the type says f32
    wrong.bytes = v.bytes;
    EXPECT_THROW(wrong.as_scalar<float>(1), ov::Exception);

    // f64 is not in the supported type list: the unsupported-element-type branch is taken even though the index is valid.
    const std::vector<double> doubles{1.5, 2.5};
    const auto f64 = make_host_value(ov::element::f64, doubles);
    ASSERT_EQ(f64.bytes.size(), 2u * sizeof(double));
    EXPECT_THROW(f64.as_scalar<double>(0), ov::Exception);
    EXPECT_THROW(f64.as_scalar<float>(1), ov::Exception);
}

//
// Plugin-side passes (PRE_GPU_TRANSFORMATIONS, in the order the binder registers them).
//

TEST(FuseSampleScaleAddPass, FusesMulAdd) {
    auto model = make_mul_add_model();
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.run_passes(model);
    EXPECT_EQ(count_sample_ops(model), 1u);
    auto fused = ov::as_type_ptr<SampleScaleAdd>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(fused, nullptr);
    EXPECT_FLOAT_EQ(fused->get_alpha(), 3.0f);
    EXPECT_FLOAT_EQ(fused->get_beta(), -0.5f);
    EXPECT_FALSE(fused->get_relu());
}

TEST(FuseSampleScaleAddPass, DoesNotFuseWhenTheMultiplyIsShared) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto alpha = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f});
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, alpha);
    auto add = std::make_shared<ov::op::v1::Add>(mul, beta);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add, mul}, ov::ParameterVector{x});
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.run_passes(model);
    EXPECT_EQ(count_sample_ops(model), 0u);
}

TEST(FuseSampleScaleAddPass, DoesNotFuseWhenTheScalarBroadcasts) {
    // beta has one element per row: the Add output ([2, 4]) does not have the shape of x ([1, 4]).
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto alpha = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f});
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2, 1}, {1.0f, 2.0f});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, alpha);
    auto add = std::make_shared<ov::op::v1::Add>(mul, beta);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.run_passes(model);
    EXPECT_EQ(count_sample_ops(model), 0u);
}

TEST(FuseSampleScaleAddReluPass, FusesReluIntoScaleAdd) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<SampleScaleAdd>(x, 2.0f, -1.0f);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    relu->set_friendly_name("relu_out");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_sample_ops(model), 1u);
    size_t relus = 0;
    for (const auto& op : model->get_ordered_ops()) {
        relus += ov::is_type<ov::op::v0::Relu>(op) ? 1 : 0;
    }
    EXPECT_EQ(relus, 0u);
    auto fused = ov::as_type_ptr<SampleScaleAdd>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(fused->get_relu());
    EXPECT_FLOAT_EQ(fused->get_alpha(), 2.0f);
    EXPECT_FLOAT_EQ(fused->get_beta(), -1.0f);
    // The fused operation keeps the name of the SampleScaleAdd; the Relu name stays in the fused names.
    EXPECT_EQ(fused->get_friendly_name(), sa->get_friendly_name());
}

TEST(FuseSampleScaleAddReluPass, DoesNotFuseSharedScaleAddOrOtherRelus) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<SampleScaleAdd>(x, 2.0f, -1.0f);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    auto plain_relu = std::make_shared<ov::op::v0::Relu>(x);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu, sa, plain_relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    size_t relus = 0;
    for (const auto& op : model->get_ordered_ops()) {
        relus += ov::is_type<ov::op::v0::Relu>(op) ? 1 : 0;
    }
    EXPECT_EQ(relus, 2u);
    EXPECT_FALSE(ov::as_type_ptr<SampleScaleAdd>(sa)->get_relu());
}

TEST(FuseSampleScaleAddReluPass, DoesNotFuseTwice) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<SampleScaleAdd>(x, 2.0f, -1.0f, true);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_sample_ops(model), 1u);
    EXPECT_TRUE(ov::is_type<ov::op::v0::Relu>(model->get_results().at(0)->input_value(0).get_node_shared_ptr()));
}

// The two passes in the order the binder registers them: the Relu pass also fuses the SampleScaleAdd of the first one.
TEST(SamplePasses, ChainedInRegistrationOrder) {
    auto model = make_mul_add_model();
    auto relu = std::make_shared<ov::op::v0::Relu>(model->get_results().at(0)->input_value(0));
    model = std::make_shared<ov::Model>(ov::OutputVector{relu}, model->get_parameters());
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_sample_ops(model), 1u);
    auto fused = ov::as_type_ptr<SampleScaleAdd>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(fused->get_relu());
}
