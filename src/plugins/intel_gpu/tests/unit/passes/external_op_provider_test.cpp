// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// The kernel provider of a runtime extension operation is resolved by the two entries that create a graph - the
// ProgramBuilder (including the bodies of If / Loop) and the deserialization of a compiled model - and held by the
// external_op primitive itself:
//  * a primitive without a provider is rejected by the implementation selection instead of being looked up again;
//  * a deserialization into a buffer that carries no extension context fails immediately, so an import without the
//    registry can never half-build a graph;
//  * an imported primitive resolves its provider in the registry of the import (same provider and content hash), and
//    the identity the provider derives from it (derived provider id + content hash) takes part in hashing and
//    comparison, so that a changed provider is never confused with the one a cache was built for.

#include <gtest/gtest.h>

#include <memory>
#include <sstream>

#include "external_op_inst.h"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/string_serializer.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/device_query.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

// The operation is declared outside of an anonymous namespace: OPENVINO_OP needs external linkage.
namespace provider_test {

class CopyOp : public ov::op::Op {
public:
    OPENVINO_OP("ProviderTestCopyOp", "test");

    CopyOp() = default;
    explicit CopyOp(const ov::Output<ov::Node>& input) : Op({input}) {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& args) const override {
        return std::make_shared<CopyOp>(args.at(0));
    }
    bool has_evaluate() const override {
        return false;
    }
};

static const ov::DiscreteTypeInfo& op_type() {
    static const ov::DiscreteTypeInfo type = CopyOp::get_type_info_static();
    return type;
}

/// The content hash of the provider every CopyExtension of the fixture registers.
static constexpr const char* kCopyHash = "provider-test-copy-1";

class CopyProvider final : public ov::intel_gpu::ext::IGpuKernelProvider {
public:
    explicit CopyProvider(const std::string& hash) : m_hash(hash) {}
    std::string content_hash() const override {
        return m_hash;
    }
    bool validate(const ov::intel_gpu::ext::NodeView&) const override {
        return true;
    }
    std::vector<ov::intel_gpu::ext::TensorDesc> infer_outputs(const ov::intel_gpu::ext::NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<ov::intel_gpu::ext::StageSpec> make_stages(const ov::intel_gpu::ext::NodeView&) const override {
        ov::intel_gpu::ext::StageSpec stage;
        stage.name = "copy";
        stage.language = ov::intel_gpu::ext::KernelLanguage::OCL;
        stage.source = "__kernel void KERNEL_NAME(const __global float* x, __global float* y, uint n) {\n"
                       "    const uint i = get_global_id(0);\n"
                       "    if (i < n) { y[i] = x[i]; }\n"
                       "}\n";
        stage.args = {{ov::intel_gpu::ext::ArgKind::INPUT, 0}, {ov::intel_gpu::ext::ArgKind::OUTPUT, 0}, {ov::intel_gpu::ext::ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const ov::intel_gpu::ext::RuntimeView& view, ov::intel_gpu::ext::DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {64, 1, 1};
        out.gws = {(n + 63) / 64 * 64, 1, 1};
        out.scalars = {ov::intel_gpu::ext::Scalar::make_u32(static_cast<uint32_t>(n))};
    }
private:
    std::string m_hash;
};

class CopyExtension final : public ov::intel_gpu::ext::GpuExtension {
public:
    /// @param hash content hash the registered provider reports; see content_hash().
    explicit CopyExtension(std::string hash) : m_hash(std::move(hash)), m_provider(std::make_shared<CopyProvider>(m_hash)) {}
    bool bind(ov::intel_gpu::ext::IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(op_type(), m_provider, error);
    }
    /// The hash the registry records for this extension (e.g. in the extension pass fingerprint).
    const char* content_hash() const noexcept override {
        return m_hash.c_str();
    }
    std::shared_ptr<const CopyProvider> provider() const {
        return m_provider;
    }
private:
    std::string m_hash;
    std::shared_ptr<CopyProvider> m_provider;
};

/// Parameter -> CopyOp -> Result, optionally wrapped in the then-branch of an If.
static std::shared_ptr<ov::Model> make_body() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto copy = std::make_shared<CopyOp>(input);
    return std::make_shared<ov::Model>(ov::OutputVector{copy}, ov::ParameterVector{input}, "provider_test_body");
}

static std::shared_ptr<ov::Model> make_if_model() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto cond = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{});
    auto if_op = std::make_shared<ov::op::v8::If>(cond);

    auto body_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto copy = std::make_shared<CopyOp>(body_input);
    auto then_result = std::make_shared<ov::op::v0::Result>(copy);
    auto then_body = std::make_shared<ov::Model>(ov::ResultVector{then_result}, ov::ParameterVector{body_input}, "provider_test_then");
    auto else_result = std::make_shared<ov::op::v0::Result>(body_input);
    auto else_body = std::make_shared<ov::Model>(ov::ResultVector{else_result}, ov::ParameterVector{body_input}, "provider_test_else");

    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    if_op->set_input(input, body_input, body_input);
    auto output = if_op->set_output(then_result, else_result);
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input, cond}, "provider_test_if");
}

static ov::AnyMap f32_config() {
    return {ov::hint::inference_precision(ov::element::f32)};
}

/// The device of the test engine (--device_suffix), like the other ov::Core tests of the plugin.
static std::string test_device_name() {
    const int id = cldnn::device_query::device_id;
    return id >= 0 ? "GPU." + std::to_string(id) : "GPU";
}

/// Parameter -> CopyOp -> Result executed `iterations` times by a Loop: the body hosts the runtime extension operation.
/// The last body result is the execution condition (scalar true), because only one IterationNumberInput tensor is
/// involved: the model stays valid whether or not the device enables the dynamic path.
static std::shared_ptr<ov::Model> make_loop_model(int64_t iterations) {
    auto trip_count = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {iterations});
    auto execution_condition = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
    auto loop = std::make_shared<ov::op::v5::Loop>(trip_count, execution_condition);

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto body_x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto body_condition = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
    auto body = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(std::make_shared<CopyOp>(body_x)),
                                                             std::make_shared<ov::op::v0::Result>(body_condition)},
                                            ov::ParameterVector{body_x},
                                            "provider_test_loop_body");

    loop->set_function(body);
    loop->set_special_body_ports({-1, 1});
    loop->set_invariant_input(body_x, x);
    auto result = std::make_shared<ov::op::v0::Result>(loop->get_iter_value(body->output(0), -1));
    result->output(0).set_names({"loop_out"});
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{x}, "provider_test_loop");
}

class RuntimeExtensionContext : public ::testing::Test {
protected:
    void SetUp() override {
        m_extension = std::make_shared<CopyExtension>(kCopyHash);
        m_registry = ov::intel_gpu::GpuExtensionRegistry::create({m_extension});
        ASSERT_NE(m_registry, nullptr);
    }

    ov::intel_gpu::ExtensionContext ext_ctx() const {
        return {m_registry, {}, {}};
    }

    std::shared_ptr<CopyExtension> m_extension;
    ov::intel_gpu::GpuExtensionRegistry::Ptr m_registry;
};

}  // namespace provider_test

using namespace provider_test;

// A deserialized primitive resolves its provider in the context of the importing buffer.
TEST_F(RuntimeExtensionContext, import_resolves_the_provider_from_the_context) {
    auto& engine = get_test_engine();
    external_op source("ext", {input_info("x")}, op_type(), m_extension->provider(), {}, 1, {data_types::f32}, {});

    std::stringstream stream;
    BinaryOutputBuffer ob(stream);
    source.save(ob);

    BinaryInputBuffer ib(stream, engine, false, ext_ctx());
    external_op loaded;
    loaded.load(ib);
    ASSERT_NE(loaded.provider, nullptr);
    EXPECT_EQ(loaded.provider.get(), m_extension->provider().get());
    EXPECT_EQ(loaded.provider->content_hash(), "provider-test-copy-1");
    // The blob only carries the operation type, the attributes and the argument indices: the identity the import derives
    // from the resolved provider is the one the exporting primitive has, so the two primitives hash and compare equal.
    EXPECT_TRUE(loaded == source);
    EXPECT_EQ(loaded.hash(), source.hash());
}

// An import that carries no extension context fails on the primitive instead of building a graph without providers.
TEST_F(RuntimeExtensionContext, import_without_context_is_rejected) {
    auto& engine = get_test_engine();
    external_op source("ext", {input_info("x")}, op_type(), m_extension->provider(), {}, 1, {data_types::f32}, {});

    std::stringstream stream;
    BinaryOutputBuffer ob(stream);
    source.save(ob);

    BinaryInputBuffer ib(stream, engine);
    external_op loaded;
    try {
        loaded.load(ib);
        ADD_FAILURE() << "an external_op was deserialized without an extension context";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("no runtime extension context"), std::string::npos) << message;
        EXPECT_NE(message.find("ProviderTestCopyOp@test"), std::string::npos) << message;
    }
}

// A context without a registry (nothing loaded, or every extension failed to bind) cannot serve the operation either.
TEST_F(RuntimeExtensionContext, import_without_a_registry_is_rejected) {
    auto& engine = get_test_engine();
    external_op source("ext", {input_info("x")}, op_type(), m_extension->provider(), {}, 1, {data_types::f32}, {});

    std::stringstream stream;
    BinaryOutputBuffer ob(stream);
    source.save(ob);

    ov::intel_gpu::ExtensionContext failed_binding{nullptr, "extension failed to bind", {}};
    BinaryInputBuffer ib(stream, engine, false, failed_binding);
    external_op loaded;
    EXPECT_THROW(loaded.load(ib), ov::Exception);
}

// The primitive holds the resolved provider: nothing looks it up again.
TEST(RuntimeExtensionProvider, primitive_without_a_provider_is_rejected) {
    external_op prim("ext", {input_info("x")}, op_type(), nullptr, {}, 1, {data_types::f32}, {});
    kernel_impl_params params;
    params.desc = std::shared_ptr<primitive>(std::make_shared<external_op>(prim));
    try {
        external_op_inst::get_provider(params);
        ADD_FAILURE() << "a primitive without a provider is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("no kernel provider was resolved"), std::string::npos) << message;
        EXPECT_NE(message.find("ProviderTestCopyOp@test"), std::string::npos) << message;
    }
}

// The ProgramBuilder resolves the provider of an operation inside an If body in the same context as the outer graph.
TEST_F(RuntimeExtensionContext, extension_operation_inside_an_if_body_is_resolved) {
    ov::Core core;
    core.add_extension(std::make_shared<CopyExtension>(kCopyHash));
    EXPECT_NO_THROW(core.compile_model(make_if_model(), test_device_name(), f32_config()));
}

// Without the extension the operation of the If body is not supported: the body resolves its own providers.
TEST_F(RuntimeExtensionContext, extension_operation_inside_an_if_body_needs_the_context) {
    ov::Core core;
    try {
        core.compile_model(make_if_model(), test_device_name(), f32_config());
        ADD_FAILURE() << "an If body with an unresolved runtime extension operation is compiled";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("ProviderTestCopyOp"), std::string::npos) << message;
        EXPECT_NE(message.find("is not supported"), std::string::npos) << message;
    }
}

namespace {

/// Exports the compiled form of make_body() from a Core that owns the extension of `export_hash`.
std::stringstream export_model_with(const std::string& export_hash) {
    ov::Core core;
    core.add_extension(std::make_shared<CopyExtension>(export_hash));
    auto compiled = core.compile_model(make_body(), test_device_name(), f32_config());

    std::stringstream blob;
    compiled.export_model(blob);
    return blob;
}

}  // namespace

// The provider of an imported graph comes from the registry of the import. A blob exported with one provider content
// and imported into a Core that owns a provider of the same operation with a different content is rejected when the
// implementation is imported, instead of executing the kernels of a provider the blob was not built for.
TEST_F(RuntimeExtensionContext, import_rejects_a_changed_provider_content_hash) {
    auto blob = export_model_with(kCopyHash);

    ov::Core importing_core;
    importing_core.add_extension(std::make_shared<CopyExtension>("provider-changed-2"));
    try {
        importing_core.import_model(blob, test_device_name(), f32_config());
        ADD_FAILURE() << "a compiled model exported with another provider content was imported";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("content hash mismatch"), std::string::npos) << message;
        EXPECT_NE(message.find("ProviderTestCopyOp@test"), std::string::npos) << message;
    }
}

// Control: the same blob imported where the provider content is unchanged resolves the importing provider and is
// accepted, so the rejection above comes from the content hash check alone.
TEST_F(RuntimeExtensionContext, import_accepts_the_same_provider_content_hash) {
    auto blob = export_model_with(kCopyHash);

    ov::Core importing_core;
    importing_core.add_extension(std::make_shared<CopyExtension>(kCopyHash));
    EXPECT_NO_THROW(importing_core.import_model(blob, test_device_name(), f32_config()));
}

// The identity of the primitive includes the provider content hash: the same operation with changed provider content is
// a different node for hashing and comparison, so a compiled-model cache built for one provider cannot serve the other.
TEST(RuntimeExtensionProviderIdentity, hash_and_equality_follow_the_provider_content_hash) {
    const auto provider = std::make_shared<CopyProvider>("provider-content-a");
    const auto other_provider = std::make_shared<CopyProvider>("provider-content-b");
    const external_op prim("ext", {input_info("x")}, op_type(), provider, {}, 1, {data_types::f32}, {});
    const external_op same_content("ext", {input_info("x")}, op_type(), std::make_shared<CopyProvider>("provider-content-a"), {}, 1, {data_types::f32}, {});
    const external_op changed_content("ext", {input_info("x")}, op_type(), other_provider, {}, 1, {data_types::f32}, {});

    // Same derived provider id and same content hash: equal, even though the provider instance differs.
    EXPECT_EQ(prim.provider_identity(), "ProviderTestCopyOp@test#provider-content-a");
    EXPECT_EQ(prim.provider_identity(), same_content.provider_identity());
    EXPECT_EQ(prim.hash(), same_content.hash());
    EXPECT_TRUE(prim == same_content);

    // Same operation type, different content hash: a different node.
    EXPECT_NE(prim.provider_identity(), changed_content.provider_identity());
    EXPECT_NE(prim.hash(), changed_content.hash());
    EXPECT_FALSE(prim == changed_content);
}

// A primitive that carries no provider (not compiled yet, or cloned before its provider is resolved) is safe to hash and
// compare: it compares by its serialized fields only.
TEST(RuntimeExtensionProviderIdentity, primitive_without_a_provider_hashes_and_compares_safely) {
    const external_op no_provider("ext", {input_info("x")}, op_type(), nullptr, {}, 1, {data_types::f32}, {});
    const external_op another_no_provider("ext", {input_info("x")}, op_type(), nullptr, {}, 1, {data_types::f32}, {});
    const external_op with_provider("ext", {input_info("x")}, op_type(), std::make_shared<CopyProvider>("provider-content-a"), {}, 1, {data_types::f32}, {});

    EXPECT_TRUE(no_provider.provider_identity().empty());
    EXPECT_NO_THROW(no_provider.hash());
    EXPECT_EQ(no_provider.hash(), another_no_provider.hash());
    EXPECT_TRUE(no_provider == another_no_provider);
    // A resolved provider always adds to the identity, so a primitive built by a compiler never equals an empty one.
    EXPECT_FALSE(no_provider == with_provider);
    EXPECT_FALSE(with_provider == no_provider);
    EXPECT_NE(no_provider.hash(), with_provider.hash());
}

// The kernel provider of a runtime extension operation inside a Loop body is resolved in the context of the compile:
// the body is compiled by the ProgramBuilder of the outer graph, so nothing looks the provider up again.
TEST_F(RuntimeExtensionContext, extension_operation_inside_a_loop_body_is_compiled) {
    ov::Core core;
    core.add_extension(std::make_shared<CopyExtension>(kCopyHash));
    EXPECT_NO_THROW(core.compile_model(make_loop_model(3), test_device_name(), f32_config()));
}

// Without the extension the operation of the Loop body is not supported: the body resolves its own providers.
TEST_F(RuntimeExtensionContext, extension_operation_inside_a_loop_body_needs_the_context) {
    ov::Core core;
    try {
        core.compile_model(make_loop_model(3), test_device_name(), f32_config());
        ADD_FAILURE() << "a Loop body with an unresolved runtime extension operation is compiled";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("ProviderTestCopyOp"), std::string::npos) << message;
        EXPECT_NE(message.find("is not supported"), std::string::npos) << message;
    }
}

// The body operation of a compiled model is the primitive the provider is resolved into once: serializing it and
// importing it again (as the body of an If is serialized and imported) gives the very same provider instance.
TEST_F(RuntimeExtensionContext, body_operation_round_trip_keeps_the_provider) {
    auto& engine = get_test_engine();
    // The provider identity is process-local (it is only compared inside one runtime), so the import must resolve the
    // very instance the primitive was created with.
    external_op body_op("ext", {input_info("x")}, op_type(), m_extension->provider(), {}, 1, {data_types::f32}, {});
    std::stringstream stream;
    BinaryOutputBuffer ob(stream);
    body_op.save(ob);

    BinaryInputBuffer ib(stream, engine, false, ext_ctx());
    external_op loaded;
    ASSERT_NO_THROW(loaded.load(ib));
    EXPECT_EQ(loaded.provider.get(), m_extension->provider().get());
    EXPECT_TRUE(loaded == body_op);
}

// The rejection does not depend on the operation living in an If body: a Core that owns an extension with another
// provider content rejects the compiled blob of make_body() the same way.
TEST_F(RuntimeExtensionContext, import_of_a_model_with_an_if_body_rejects_a_changed_provider) {
    std::stringstream blob;
    {
        ov::Core exporting_core;
        exporting_core.add_extension(std::make_shared<CopyExtension>(kCopyHash));
        auto compiled = exporting_core.compile_model(make_body(), test_device_name(), f32_config());
        compiled.export_model(blob);
    }

    ov::Core importing_core;
    importing_core.add_extension(std::make_shared<CopyExtension>("provider-changed-loop"));
    try {
        importing_core.import_model(blob, test_device_name(), f32_config());
        ADD_FAILURE() << "a compiled model with another provider content was imported";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("content hash mismatch"), std::string::npos) << message;
    }
}

namespace {

/// Supports (and copies) only nodes whose input shape is fully static: it declines every dynamic dimension through
/// TensorDesc::is_dynamic(), the query a provider must use instead of reading a dimension.
class StaticOnlyProvider final : public ov::intel_gpu::ext::IGpuKernelProvider {
public:
    std::string content_hash() const override {
        return "provider-test-static-only-1";
    }
    bool validate(const ov::intel_gpu::ext::NodeView& view) const override {
        for (const auto& d : view.inputs) {
            for (size_t i = 0; i < d.rank(); i++) {
                if (d.is_dynamic(i)) {
                    return false;
                }
            }
        }
        return view.inputs.size() == 1;
    }
    std::vector<ov::intel_gpu::ext::TensorDesc> infer_outputs(const ov::intel_gpu::ext::NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<ov::intel_gpu::ext::StageSpec> make_stages(const ov::intel_gpu::ext::NodeView&) const override {
        ov::intel_gpu::ext::StageSpec stage;
        stage.name = "copy";
        stage.language = ov::intel_gpu::ext::KernelLanguage::OCL;
        stage.source = "__kernel void KERNEL_NAME(const __global float* x, __global float* y, uint n) {\n"
                       "    const uint i = get_global_id(0);\n"
                       "    if (i < n) { y[i] = x[i]; }\n"
                       "}\n";
        stage.args = {{ov::intel_gpu::ext::ArgKind::INPUT, 0}, {ov::intel_gpu::ext::ArgKind::OUTPUT, 0}, {ov::intel_gpu::ext::ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const ov::intel_gpu::ext::RuntimeView& view, ov::intel_gpu::ext::DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {64, 1, 1};
        out.gws = {(n + 63) / 64 * 64, 1, 1};
        out.scalars = {ov::intel_gpu::ext::Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class StaticOnlyExtension final : public ov::intel_gpu::ext::GpuExtension {
public:
    bool bind(ov::intel_gpu::ext::IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(op_type(), std::make_shared<StaticOnlyProvider>(), error);
    }
};

/// Parameter(dynamic last dimension) -> CopyOp -> Result.
std::shared_ptr<ov::Model> make_dynamic_body() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1});
    auto copy = std::make_shared<CopyOp>(input);
    return std::make_shared<ov::Model>(ov::OutputVector{copy}, ov::ParameterVector{input}, "provider_test_dynamic_body");
}

}  // namespace

// The negative half of the dynamic shape contract: a provider that does not support dynamic dimensions rejects the node
// in validate(), and the rejection reaches compile_model() instead of surfacing as a wrong kernel at run time.
TEST(RuntimeExtensionProvider, dynamic_dimension_rejected_by_validate_fails_compile_model) {
    ov::Core core;
    core.add_extension(std::make_shared<StaticOnlyExtension>());
    const auto model = make_dynamic_body();

    try {
        core.compile_model(model, test_device_name(), f32_config());
        ADD_FAILURE() << "an extension operation with a dynamic dimension was compiled by a provider that rejects it";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("ProviderTestCopyOp@test"), std::string::npos) << message;
        EXPECT_NE(message.find("does not support this node on the current device"), std::string::npos) << message;
    }
}

// The same provider and model with a static shape: the rejection is about the dynamic dimension, not about the provider.
TEST(RuntimeExtensionProvider, static_dimension_is_accepted_by_validate) {
    ov::Core core;
    core.add_extension(std::make_shared<StaticOnlyExtension>());
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto copy = std::make_shared<CopyOp>(input);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{copy}, ov::ParameterVector{input}, "provider_test_static");

    EXPECT_NO_THROW(core.compile_model(model, test_device_name(), f32_config()));
}
