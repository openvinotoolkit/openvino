// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-REG: the GPU extension registry binds every extension on its own, transactionally: a failing extension or a pass name
// clash rejects that extension only (no partial residue, R30-7) while the healthy ones are committed; an operation type
// (the only registry key) claimed by several extensions is conflicted for all of them (no silent first-wins). The pass
// order and the pass fingerprint follow (priority, name), independent of the registration order. No GPU device is used by
// most tests: the extensions are in-process mocks.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define ov_gpu_getpid _getpid
#else
#include <unistd.h>
#define ov_gpu_getpid getpid
#endif

#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.h"

namespace {

using namespace ov::intel_gpu::ext;
using ov::intel_gpu::GpuExtensionRegistry;

class NamedProvider final : public IGpuKernelProvider {
public:
    NamedProvider(std::string id, std::string salt) : m_id(std::move(id)), m_salt(std::move(salt)) {}
    std::string content_hash() const override {
        return "hash:" + m_id + m_salt;
    }
    bool validate(const NodeView&) const override {
        return true;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView&) const override {
        return {};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        return {};
    }
    void dispatch(uint32_t, const RuntimeView&, DispatchSpec&) const override {}

private:
    std::string m_id, m_salt;
};

struct Counters {
    int binds = 0;
    int passes_registered = 0;                 // incremented by every pass callback run by register_passes()
    std::vector<std::string> executed_passes;  // names of the pass callbacks run by register_passes(), in order
};

// Registers one provider (content hash salted with `provider_id`, operation type `op_name` in version `op_version`) and
// the passes `pass_names` (all at PRE_GPU_TRANSFORMATIONS, with the priorities `priorities`, 0 where none is given).
class MockExtension : public GpuExtension {
public:
    MockExtension(std::string provider_id,
                  std::string op_name,
                  std::vector<std::string> pass_names,
                  Counters& counters,
                  std::string salt = "",
                  std::string op_version = "test")
        : m_provider_id(std::move(provider_id)),
          m_op_name(std::move(op_name)),
          m_op_version(std::move(op_version)),
          m_pass_names(std::move(pass_names)),
          m_content_hash("content:" + salt),
          m_salt(std::move(salt)),
          m_counters(counters) {}

    const char* content_hash() const noexcept override {
        return empty_content_hash ? "" : m_content_hash.c_str();
    }

    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        ++m_counters.binds;
        if (throw_on_bind) {
            throw std::runtime_error("injected binder exception");
        }
        if (provide_kernel &&
            !registry.register_provider(ov::DiscreteTypeInfo{m_op_name.c_str(), m_op_version.c_str()},
                                        std::make_shared<NamedProvider>(m_provider_id, m_salt),
                                        error)) {
            return false;
        }
        if (fail_after_provider) {
            // The provider above is already staged: the registry must not keep it.
            error = "injected kernel binding failure";
            return false;
        }
        auto* counters = &m_counters;
        for (size_t i = 0; i < m_pass_names.size(); ++i) {
            const auto& name = m_pass_names[i];
            if (!registry.register_pass(GpuPassDescriptor{name,
                                                          GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                                          i < priorities.size() ? priorities[i] : 0,
                                                          [counters, name](ov::pass::Manager&, const GpuPassContext&) {
                                                              ++counters->passes_registered;
                                                              counters->executed_passes.push_back(name);
                                                          }},
                                        error)) {
                return false;
            }
        }
        if (fail_after_passes) {
            error = "injected pass binding failure";
            return false;
        }
        return true;
    }

    bool provide_kernel = true;
    bool fail_after_provider = false;
    bool fail_after_passes = false;
    bool throw_on_bind = false;
    bool empty_content_hash = false;
    std::vector<int32_t> priorities;

private:
    std::string m_provider_id, m_op_name, m_op_version;
    std::vector<std::string> m_pass_names;
    std::string m_content_hash, m_salt;
    Counters& m_counters;
};

// Three distinct GpuExtension classes: the type info name of an extension is the name its diagnostics use, so a
// conflict among them can only name all three claimants if the claimant list of the key is complete.
#define OV_GPU_TEST_EXTENSION_TYPE_INFO(CLASS, NAME)                                         \
public:                                                                                      \
    static const ov::DiscreteTypeInfo& get_type_info_static() {                              \
        static const ov::DiscreteTypeInfo type_info{NAME, "gpu_spi_1",                       \
                                                    &MockExtension::get_type_info_static()}; \
        return type_info;                                                                    \
    }                                                                                        \
    const ov::DiscreteTypeInfo& get_type_info() const override {                             \
        return get_type_info_static();                                                       \
    }

class MockExtAlpha final : public MockExtension {
    OV_GPU_TEST_EXTENSION_TYPE_INFO(MockExtAlpha, "MockExtAlpha")
public:
    using MockExtension::MockExtension;
};

class MockExtBeta final : public MockExtension {
    OV_GPU_TEST_EXTENSION_TYPE_INFO(MockExtBeta, "MockExtBeta")
public:
    using MockExtension::MockExtension;
};

class MockExtGamma final : public MockExtension {
    OV_GPU_TEST_EXTENSION_TYPE_INFO(MockExtGamma, "MockExtGamma")
public:
    using MockExtension::MockExtension;
};

#undef OV_GPU_TEST_EXTENSION_TYPE_INFO

// A cache directory unique to the process that runs the test, removed on every exit path (RAII): two test runs must never
// share a compiled blob.
struct TempCacheDir {
    explicit TempCacheDir(std::string name)
        : path(std::filesystem::temp_directory_path() / (std::move(name) + "_" + std::to_string(ov_gpu_getpid()))) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempCacheDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempCacheDir(const TempCacheDir&) = delete;
    TempCacheDir& operator=(const TempCacheDir&) = delete;
    std::filesystem::path path;
};

bool has_gpu(ov::Core& core) {
    for (const auto& device : core.get_available_devices()) {
        if (device.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

std::shared_ptr<ov::Model> make_identity_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1024});
    return std::make_shared<ov::Model>(ov::OutputVector{x}, ov::ParameterVector{x});
}

int run_registered_passes(const GpuExtensionRegistry::Ptr& registry, Counters& counters) {
    counters.passes_registered = 0;
    ov::pass::Manager manager;
    registry->register_passes(GpuPassStage::PRE_GPU_TRANSFORMATIONS, manager, GpuPassContext{});
    return counters.passes_registered;
}

}  // namespace

// No extension at all: there is nothing to bind and no error.
TEST(extension_registry, no_extensions_means_no_registry) {
    std::string error = "untouched";
    EXPECT_EQ(GpuExtensionRegistry::create({}, &error), nullptr);
    EXPECT_EQ(error, "untouched");
}

// Objects that are not GpuExtension are ignored: no registry, no error.
TEST(extension_registry, foreign_extensions_are_ignored) {
    class ForeignExtension final : public ov::Extension {};
    std::string error = "untouched";
    EXPECT_EQ(GpuExtensionRegistry::create({std::make_shared<ForeignExtension>()}, &error), nullptr);
    EXPECT_EQ(error, "untouched");
}

// The same operation type registered by two extensions: the type is the only registry key, so it is conflicted: no
// extension serves it, and the diagnostic names both claimants.
TEST(extension_registry, same_op_type_conflicts_for_both_extensions) {
    Counters c1, c2, c3;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "Op", std::vector<std::string>{}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "Op", std::vector<std::string>{}, c2);
    auto healthy = std::make_shared<MockExtension>("OpC@ve1", "OpC", std::vector<std::string>{}, c3);

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, b, healthy}, &error);
    ASSERT_NE(registry, nullptr) << error;
    const ov::DiscreteTypeInfo conflicted_type{"Op", "test"};
    EXPECT_EQ(registry->find_provider(conflicted_type), nullptr);
    // MockExtension does not override the type info: both claimants are named by the base class, one entry each.
    const std::string expected = "operation type 'Op@test' is registered by runtime extensions ov::intel_gpu::ext::GpuExtension and "
                                 "ov::intel_gpu::ext::GpuExtension";
    EXPECT_EQ(registry->conflict_error(conflicted_type), expected) << registry->conflict_error(conflicted_type);
    EXPECT_EQ(error, expected) << error;
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpC", "test"}), nullptr);
    EXPECT_TRUE(registry->conflict_error(ov::DiscreteTypeInfo{"OpC", "test"}).empty());
}

// Operation types are distinct keys even when the providers share a content hash: distinct operation types do not
// conflict, the provider id (derived from the type) is never a second key.
TEST(extension_registry, distinct_op_types_with_equal_content_hash_do_not_conflict) {
    Counters c1, c2, c3;
    auto a = std::make_shared<MockExtension>("Shared@ve1", "OpT1", std::vector<std::string>{"pass.A"}, c1, "same");
    auto b = std::make_shared<MockExtension>("Shared@ve1", "OpT2", std::vector<std::string>{"pass.B"}, c2, "same");
    auto healthy = std::make_shared<MockExtension>("OpC@ve1", "OpC", std::vector<std::string>{"pass.C"}, c3);

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, b, healthy}, &error);
    ASSERT_NE(registry, nullptr) << error;
    const ov::DiscreteTypeInfo type1{"OpT1", "test"};
    const ov::DiscreteTypeInfo type2{"OpT2", "test"};
    EXPECT_NE(registry->find_provider(type1), nullptr);
    EXPECT_NE(registry->find_provider(type2), nullptr);
    EXPECT_TRUE(registry->conflict_error(type1).empty());
    EXPECT_TRUE(registry->conflict_error(type2).empty());
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpC", "test"}), nullptr);
    EXPECT_EQ(run_registered_passes(registry, c1), 1);
    EXPECT_EQ(c1.executed_passes, std::vector<std::string>{"pass.A"});
    EXPECT_EQ(c2.passes_registered, 1);
    EXPECT_EQ(c3.passes_registered, 1);
}

// The version is part of the operation type: the same operation name in two versions is two keys, each served by its own
// provider, so the diagnostic is the only place where the version has to be spelled out.
TEST(extension_registry, same_op_name_in_different_versions_coexist) {
    Counters c1, c2;
    auto v1 = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{}, c1, "", "ve1");
    auto v2 = std::make_shared<MockExtension>("Op@ve2", "Op", std::vector<std::string>{}, c2, "", "ve2");

    std::string error;
    const auto registry = GpuExtensionRegistry::create({v1, v2}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_TRUE(error.empty()) << error;
    const ov::DiscreteTypeInfo type_v1{"Op", "ve1"};
    const ov::DiscreteTypeInfo type_v2{"Op", "ve2"};
    const auto provider_v1 = registry->find_provider(type_v1);
    const auto provider_v2 = registry->find_provider(type_v2);
    ASSERT_NE(provider_v1, nullptr) << "version ve1 is not served although no other extension claims it";
    ASSERT_NE(provider_v2, nullptr) << "version ve2 is not served although no other extension claims it";
    EXPECT_EQ(provider_v1->content_hash(), "hash:Op@ve1");
    EXPECT_EQ(provider_v2->content_hash(), "hash:Op@ve2");
    EXPECT_TRUE(registry->conflict_error(type_v1).empty());
    EXPECT_TRUE(registry->conflict_error(type_v2).empty());
}

// Three distinct extension classes claim the same operation type: the diagnostic names all three claimants, not only
// the first two, and the conflict is reported once.
TEST(extension_registry, three_way_conflict_names_every_claimant) {
    // Three distinct GpuExtension classes: the diagnostic names the classes, so the assertion proves that every
    // claimant is collected, not only the one the first two entries of one parameterised class would expose.
    Counters alpha_counters, beta_counters, gamma_counters;
    auto alpha = std::make_shared<MockExtAlpha>("Op@alpha", "Op", std::vector<std::string>{}, alpha_counters);
    auto beta = std::make_shared<MockExtBeta>("Op@beta", "Op", std::vector<std::string>{}, beta_counters);
    auto gamma = std::make_shared<MockExtGamma>("Op@gamma", "Op", std::vector<std::string>{}, gamma_counters);
    Counters healthy_counters;
    auto healthy = std::make_shared<MockExtension>("OpHealthy@ve1", "OpHealthy", std::vector<std::string>{}, healthy_counters);
    std::string error;
    const auto registry = GpuExtensionRegistry::create({alpha, beta, gamma, healthy}, &error);
    ASSERT_NE(registry, nullptr) << error;
    // The same operation type is claimed by the three extensions: none of them resolves any more.
    const ov::DiscreteTypeInfo conflicted_type{"Op", "test"};
    EXPECT_EQ(registry->find_provider(conflicted_type), nullptr);
    const auto message = registry->conflict_error(conflicted_type);
    EXPECT_NE(message.find("'Op@test'"), std::string::npos) << message;
    // Every claimant is named in the diagnostic, in load order, and the conflict is reported exactly once: `error` holds
    // the single root cause, which is why the per-key diagnostic matches it.
    const std::string expected = "operation type 'Op@test' is registered by runtime extensions MockExtAlpha, MockExtBeta and MockExtGamma";
    EXPECT_EQ(message, expected) << message;
    EXPECT_EQ(error, expected) << error;
    // The healthy extension is unaffected.
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpHealthy", "test"}), nullptr);
}

// The same pass name claimed by two extensions: neither claims it. Every pass of both extensions is dropped (the passes of
// one extension may depend on each other), their kernels stay usable, and the outcome does not depend on the load order.
TEST(extension_registry, same_pass_name_disables_the_passes_of_both_and_keeps_their_kernels) {
    for (const bool reversed : {false, true}) {
        Counters c1, c2, c3;
        std::vector<ov::Extension::Ptr> exts{
            std::make_shared<MockExtAlpha>("OpA@ve1", "OpA", std::vector<std::string>{"pass.same"}, c1),
            std::make_shared<MockExtBeta>("OpB@ve1", "OpB", std::vector<std::string>{"pass.same", "pass.b"}, c2)};
        if (reversed) {
            std::swap(exts[0], exts[1]);
        }
        exts.push_back(std::make_shared<MockExtGamma>("OpC@ve1", "OpC", std::vector<std::string>{"pass.c"}, c3));

        std::string error;
        const auto registry = GpuExtensionRegistry::create(exts, &error);
        ASSERT_NE(registry, nullptr) << error;
        EXPECT_NE(error.find("pass.same"), std::string::npos) << error;
        EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpA", "test"}), nullptr);
        EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpB", "test"}), nullptr);
        // The counters of the dropped passes are reset as well: no pass of either extension may run.
        c1.passes_registered = c2.passes_registered = 0;
        run_registered_passes(registry, c3);
        EXPECT_EQ(c1.passes_registered + c2.passes_registered, 0);
        EXPECT_EQ(c3.passes_registered, 1);
    }
}

// A kernel conflict is a kernel-only diagnostic: it never affects the passes of the extensions involved, so a compilation
// that enables the extension passes is not rejected because of it (the kernels are unavailable and fail where they are
// used, with the conflict message).
TEST(extension_registry, kernel_conflict_keeps_the_passes_of_the_extensions_involved) {
    Counters c1, c2, c3;
    auto a = std::make_shared<MockExtension>("Op@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("Op@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);
    auto healthy = std::make_shared<MockExtension>("OpC@ve1", "OpC", std::vector<std::string>{"pass.C"}, c3);

    std::string error, pass_error = "untouched";
    const auto registry = GpuExtensionRegistry::create({a, b, healthy}, &error, &pass_error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_EQ(registry->find_provider(ov::DiscreteTypeInfo{"Op", "test"}), nullptr);
    EXPECT_EQ(pass_error, "untouched") << "a kernel conflict is not a pass conflict: " << pass_error;
    EXPECT_EQ(run_registered_passes(registry, c1), 1);
    EXPECT_EQ(c2.passes_registered, 1);
    EXPECT_EQ(c3.passes_registered, 1);
}

// A pass name clash leaves the registered pass set incomplete: `pass_error` reports it, so that a compilation that
// enables the extension passes fails fast instead of running with unintended semantics.
TEST(extension_registry, pass_name_clash_is_reported_as_a_pass_error) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.same"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.same"}, c2);

    std::string error, pass_error;
    const auto registry = GpuExtensionRegistry::create({a, b}, &error, &pass_error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_NE(pass_error.find("pass.same"), std::string::npos) << pass_error;
    EXPECT_NE(error.find(pass_error), std::string::npos) << "the pass error is part of the binding diagnostics: " << error;
}

// The extension passes are enabled: a kernel conflict does not stop a compilation (the healthy passes run and the
// conflicted kernels fail where they are used), while a pass conflict fails it fast with the reason.
TEST(extension_registry, pass_enabled_compilation_ignores_a_kernel_conflict) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    Counters c1, c2, c3;
    core.add_extension(std::make_shared<MockExtAlpha>("Op@ve1", "Op", std::vector<std::string>{}, c1));
    core.add_extension(std::make_shared<MockExtBeta>("Op@ve1", "Op", std::vector<std::string>{}, c2));
    core.add_extension(std::make_shared<MockExtGamma>("P@ve1", "P", std::vector<std::string>{"pass.P"}, c3));

    const std::string device = tests::get_engine_gpu_device_name();
    EXPECT_NO_THROW(core.compile_model(make_identity_model(),
                                       device,
                                       ov::AnyMap{ov::hint::inference_precision(ov::element::f32),
                                                  ov::internal::enable_runtime_extension_passes(true)}));
    EXPECT_GT(c3.passes_registered, 0);
}

// An extension that cannot be bound may have declared passes: the registered pass set is then incomplete as well.
TEST(extension_registry, failed_binding_is_reported_as_a_pass_error) {
    Counters c1, c2;
    auto thrower = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    thrower->throw_on_bind = true;
    auto healthy = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);

    std::string error, pass_error;
    const auto registry = GpuExtensionRegistry::create({thrower, healthy}, &error, &pass_error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_NE(pass_error.find("injected binder exception"), std::string::npos) << pass_error;
    EXPECT_NE(run_registered_passes(registry, c2), 0);
}

// The operation is declared outside of an anonymous namespace: OPENVINO_OP needs external linkage.
namespace registry_test {

/// An operation type that two extensions claim in the compile-level conflict test.
class ConflictedOp : public ov::op::Op {
public:
    OPENVINO_OP("ConflictedOp", "test");
    ConflictedOp() = default;
    explicit ConflictedOp(const ov::Output<ov::Node>& arg) : ov::op::Op({arg}) {
        set_output_size(1);
        set_output_type(0, arg.get_element_type(), arg.get_partial_shape());
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        return std::make_shared<ConflictedOp>(new_args.at(0));
    }
    bool visit_attributes(ov::AttributeVisitor&) override {
        return true;
    }
};

static std::shared_ptr<ov::Model> make_conflicted_op_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1024});
    auto op = std::make_shared<ConflictedOp>(x);
    return std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{x});
}

}  // namespace registry_test

using registry_test::ConflictedOp;
using registry_test::make_conflicted_op_model;

// A model that contains the conflicted operation type is rejected at compile time with the names of the claimants: the
// load order never decides silently which extension serves the type. A standard model on the same Core still compiles.
TEST(extension_registry, conflicted_op_type_fails_compilation_with_the_claimants) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    // The actual type info of the operation: a conflicting registration for another version would stay separate.
    const std::string op_version = ConflictedOp::get_type_info_static().version_id;
    Counters alpha_counters, beta_counters;
    core.add_extension(std::make_shared<MockExtAlpha>("Op@ve1", std::string(ConflictedOp::get_type_info_static().name),
                                                      std::vector<std::string>{}, alpha_counters, "", op_version));
    core.add_extension(std::make_shared<MockExtBeta>("Op@ve1", std::string(ConflictedOp::get_type_info_static().name),
                                                     std::vector<std::string>{}, beta_counters, "", op_version));

    const std::string device = tests::get_engine_gpu_device_name();
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32)};
    try {
        core.compile_model(make_conflicted_op_model(), device, config);
        ADD_FAILURE() << "a model whose operation type is claimed by two extensions was compiled";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("ConflictedOp"), std::string::npos) << message;
        EXPECT_NE(message.find("MockExtAlpha"), std::string::npos) << message;
        EXPECT_NE(message.find("MockExtBeta"), std::string::npos) << message;
    }
    // The operation is reported as unsupported by query_model, not only rejected by compile_model.
    EXPECT_TRUE(core.query_model(make_conflicted_op_model(), device, config).empty())
        << "query_model reports the conflicted operation type as supported";
    // The conflict does not touch models that do not use the type.
    EXPECT_NO_THROW(core.compile_model(make_identity_model(), device, config));
}

// R30-7: an extension that fails after registering entries leaves no partial residue and does not stop the others.
TEST(extension_registry, failing_extension_leaves_no_partial_residue) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);
    a->fail_after_provider = true;

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, b}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_NE(error.find("injected kernel binding failure"), std::string::npos) << error;
    EXPECT_EQ(registry->find_provider(ov::DiscreteTypeInfo{"OpA", "test"}), nullptr) << "a rejected extension must not be bound";
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpB", "test"}), nullptr);
}

// R30-7: an extension that fails after registering a pass discards that pass and its own kernels, not the healthy ones.
TEST(extension_registry, failing_pass_registration_discards_passes_and_kernels) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);
    b->fail_after_passes = true;

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, b}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_NE(error.find("injected pass binding failure"), std::string::npos) << error;

    EXPECT_TRUE(registry->has_passes());
    EXPECT_EQ(run_registered_passes(registry, c1), 1);
    EXPECT_EQ(c2.passes_registered, 0);
    EXPECT_EQ(registry->find_provider(ov::DiscreteTypeInfo{"OpB", "test"}), nullptr);
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpA", "test"}), nullptr);
}

// B-3: extensions are foreign code: an exception thrown by one is caught inside create() and reported as an error, it
// never escapes, and a healthy extension is committed whatever its position relative to the broken one.
TEST(extension_registry, throwing_extension_does_not_block_a_healthy_one) {
    Counters c1, c2;
    auto thrower = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    thrower->throw_on_bind = true;
    auto healthy = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);

    for (const bool broken_first : {true, false}) {
        GpuExtensionRegistry::Ptr registry;
        std::string error;
        const std::vector<ov::Extension::Ptr> extensions =
            broken_first ? std::vector<ov::Extension::Ptr>{thrower, healthy} : std::vector<ov::Extension::Ptr>{healthy, thrower};
        EXPECT_NO_THROW(registry = GpuExtensionRegistry::create(extensions, &error));
        ASSERT_NE(registry, nullptr) << error;
        EXPECT_NE(error.find("injected binder exception"), std::string::npos) << error;
        EXPECT_EQ(registry->find_provider(ov::DiscreteTypeInfo{"OpA", "test"}), nullptr);
        EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpB", "test"}), nullptr);
        EXPECT_EQ(run_registered_passes(registry, c2), 1);
        EXPECT_EQ(c2.executed_passes.back(), "pass.B");
    }
}

// B-3: an unknown (non std::exception) throw is isolated as well.
TEST(extension_registry, unknown_exception_is_isolated) {
    class IntThrower final : public GpuExtension {
    public:
        bool bind(IGpuExtensionRegistry&, std::string&) const override {
            throw 42;
        }
    };
    Counters c1;
    auto healthy = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{}, c1);

    std::string error;
    const auto registry = GpuExtensionRegistry::create({std::make_shared<IntThrower>(), healthy}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_NE(error.find("unknown exception"), std::string::npos) << error;
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpB", "test"}), nullptr);
}

// B-3: when every extension fails nothing is committed: no registry, the errors of all of them are reported.
TEST(extension_registry, no_registry_when_every_extension_fails) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    a->throw_on_bind = true;
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);
    b->fail_after_passes = true;

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a, b}, &error), nullptr);
    EXPECT_NE(error.find("injected binder exception"), std::string::npos) << error;
    EXPECT_NE(error.find("injected pass binding failure"), std::string::npos) << error;
}

// The same plain (not SOExtension) extension object reported twice is bound once: no false conflict, healthy registry.
TEST(extension_registry, same_extension_pointer_twice_is_bound_once) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, a}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_EQ(c1.binds, 1);
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpA", "test"}), nullptr);
    EXPECT_EQ(run_registered_passes(registry, c1), 1);
}

// A duplicate inside one extension rejects that extension before anything is committed.
TEST(extension_registry, duplicate_inside_one_extension_is_rejected) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.dup", "pass.dup"}, c1);

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a}, &error), nullptr);
    EXPECT_NE(error.find("pass.dup"), std::string::npos) << error;
}

// Different extensions coexist.
TEST(extension_registry, different_extensions_coexist) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, b}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_TRUE(error.empty());
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpA", "test"}), nullptr);
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpB", "test"}), nullptr);
    // each extension registers its own pass, counted in its own counters
    run_registered_passes(registry, c1);
    EXPECT_EQ(c1.passes_registered, 1);
    EXPECT_EQ(c2.passes_registered, 1);
}

// A kernel-only extension is valid and needs no pass hash (the default content_hash() is empty).
TEST(extension_registry, kernel_only_extension_is_valid) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{}, c1);
    a->empty_content_hash = true;

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"Op", "test"}), nullptr);
    EXPECT_TRUE(registry->pass_fingerprint().empty());
}

// An empty content hash would make the pass fingerprint meaningless: an extension with passes is rejected on its own.
TEST(extension_registry, empty_pass_content_hash_is_an_error) {
    Counters c1, c2;
    auto bad = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    bad->empty_content_hash = true;
    auto healthy = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({bad}, &error), nullptr);
    EXPECT_NE(error.find("hash"), std::string::npos) << error;

    error.clear();
    const auto registry = GpuExtensionRegistry::create({bad, healthy}, &error);
    ASSERT_NE(registry, nullptr);
    EXPECT_NE(error.find("hash"), std::string::npos) << error;
    EXPECT_EQ(registry->find_provider(ov::DiscreteTypeInfo{"OpA", "test"}), nullptr);
    EXPECT_NE(registry->find_provider(ov::DiscreteTypeInfo{"OpB", "test"}), nullptr);
}

// The pass fingerprint is empty when no pass is bound.
TEST(extension_registry, pass_fingerprint_is_empty_without_passes) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{}, c1);
    const auto registry = GpuExtensionRegistry::create({a});
    ASSERT_NE(registry, nullptr);
    EXPECT_TRUE(registry->pass_fingerprint().empty());
}

// B-4: the execution order is (priority, name), independent of the extension load order and of the registration order.
TEST(extension_registry, pass_order_is_independent_of_registration_order) {
    Counters c1, c2;
    // Registered as late(5), b(0), a(0) in the first extension and as early(-5), mid(0) in the second one.
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.late", "pass.b", "pass.a"}, c1, "a");
    a->priorities = {5, 0, 0};
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.mid", "pass.early"}, c2, "b");
    b->priorities = {0, -5};

    const auto first = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(first, nullptr);
    c1.executed_passes.clear();
    c2.executed_passes.clear();
    EXPECT_EQ(run_registered_passes(first, c1), 3);
    EXPECT_EQ(c1.executed_passes, (std::vector<std::string>{"pass.a", "pass.b", "pass.late"}));
    EXPECT_EQ(c2.executed_passes, (std::vector<std::string>{"pass.early", "pass.mid"}));

    // The interleaving across extensions follows the same total order, whichever extension is loaded first.
    Counters order_a, order_b;
    auto a2 = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.late", "pass.b", "pass.a"}, order_a, "a");
    a2->priorities = {5, 0, 0};
    auto b2 = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.mid", "pass.early"}, order_b, "b");
    b2->priorities = {0, -5};
    const auto swapped = GpuExtensionRegistry::create({b2, a2});
    ASSERT_NE(swapped, nullptr);
    run_registered_passes(swapped, order_a);
    EXPECT_EQ(order_a.executed_passes, (std::vector<std::string>{"pass.a", "pass.b", "pass.late"}));
    EXPECT_EQ(order_b.executed_passes, (std::vector<std::string>{"pass.early", "pass.mid"}));
    EXPECT_EQ(first->pass_fingerprint(), swapped->pass_fingerprint());
}

// B-4: the interleaved global order of passes of different extensions is (priority, name) as well.
TEST(extension_registry, pass_order_is_global_across_extensions) {
    // One shared counter records the executed order of the passes of both extensions.
    Counters shared;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A1", "pass.A2"}, shared, "a");
    a->priorities = {10, -1};
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B1", "pass.B2"}, shared, "b");
    b->priorities = {0, 10};

    for (const auto& extensions : {std::vector<ov::Extension::Ptr>{a, b}, std::vector<ov::Extension::Ptr>{b, a}}) {
        const auto registry = GpuExtensionRegistry::create(extensions);
        ASSERT_NE(registry, nullptr);
        shared.executed_passes.clear();
        run_registered_passes(registry, shared);
        // -1: A2, 0: B1, 10: A1 and B2 (ties broken by name)
        EXPECT_EQ(shared.executed_passes, (std::vector<std::string>{"pass.A2", "pass.B1", "pass.A1", "pass.B2"}));
    }
}

// The fingerprint covers the extension content hash, the pass names and the priorities.
TEST(extension_registry, pass_fingerprint_depends_on_priority) {
    Counters c1, c2;
    auto first = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.1", "pass.2"}, c1, "x");
    auto second = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.1", "pass.2"}, c2, "x");
    second->priorities = {1, 0};  // pass.2 now runs before pass.1

    const auto r1 = GpuExtensionRegistry::create({first});
    const auto r2 = GpuExtensionRegistry::create({second});
    ASSERT_TRUE(r1 && r2);
    EXPECT_FALSE(r1->pass_fingerprint().empty());
    EXPECT_EQ(r1->pass_fingerprint().size(), 16u);
    EXPECT_NE(r1->pass_fingerprint(), r2->pass_fingerprint());
    EXPECT_EQ(r1->pass_fingerprint(), GpuExtensionRegistry::create({first})->pass_fingerprint());
}

// The fingerprint changes with the pass content hash and with the pass set.
TEST(extension_registry, pass_fingerprint_changes_with_content_hash_and_pass_set) {
    Counters c1, c2, c3, c4;
    auto v1 = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, c1, "v1");
    auto v2 = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, c2, "v2");
    auto other = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Other"}, c3, "v1");
    auto more = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op", "pass.More"}, c4, "v1");

    const auto r1 = GpuExtensionRegistry::create({v1});
    const auto r2 = GpuExtensionRegistry::create({v2});
    const auto r3 = GpuExtensionRegistry::create({other});
    const auto r4 = GpuExtensionRegistry::create({more});
    ASSERT_TRUE(r1 && r2 && r3 && r4);
    EXPECT_NE(r1->pass_fingerprint(), r2->pass_fingerprint());
    EXPECT_NE(r1->pass_fingerprint(), r3->pass_fingerprint());
    EXPECT_NE(r1->pass_fingerprint(), r4->pass_fingerprint());
}

// The tuple encoding is unambiguous: the pass sequence ("ab", "c") must not hash like ("a", "bc").
TEST(extension_registry, pass_fingerprint_has_no_concatenation_collision) {
    Counters c1, c2;
    auto ab_c = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"ab", "c"}, c1, "");
    auto a_bc = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"a", "bc"}, c2, "");
    const auto first = GpuExtensionRegistry::create({ab_c});
    const auto second = GpuExtensionRegistry::create({a_bc});
    ASSERT_TRUE(first && second);
    EXPECT_NE(first->pass_fingerprint(), second->pass_fingerprint());
}

namespace {

// Version of the compatibility descriptor in the serialized blob written by CompiledModel::export_model():
// ov::CacheMode, then the magic-guarded descriptor.
uint32_t read_blob_version(const std::string& blob) {
    std::istringstream in(blob);
    ov::CacheMode cache_mode = ov::CacheMode::OPTIMIZE_SPEED;
    in.read(reinterpret_cast<char*>(&cache_mode), sizeof(cache_mode));
    uint64_t magic = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    EXPECT_EQ(magic, ov::intel_gpu::CompiledModel::runtime_requirements_magic) << "the blob has no compatibility descriptor";
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    EXPECT_TRUE(in.good()) << "the blob ends inside the compatibility descriptor header";
    return version;
}

std::string pass_fingerprint_property(ov::Core& core, const std::string& device, const ov::AnyMap& config) {
    return core.get_property(device, ov::intel_gpu::runtime_extension_pass_fingerprint.name(), config).as<std::string>();
}

size_t count_blobs(const std::filesystem::path& dir) {
    size_t blobs = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
        blobs += entry.is_regular_file() && entry.path().extension() == ".blob" ? 1 : 0;
    }
    return blobs;
}

}  // namespace

// The pass fingerprint is a plugin-computed caching property: empty unless the extension passes are enabled and a loaded
// extension provides some, so a compilation without the passes keeps its cache key. The blob layout never changes: it is
// always v2, with or without the passes.
TEST(extension_registry, pass_fingerprint_is_a_caching_property_and_the_blob_stays_v2) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }

    Counters counters;
    auto extension = std::make_shared<MockExtension>(
        "Op@ve1",
        "Op",
        std::vector<std::string>{"pass.first.PRE_GPU_TRANSFORMATIONS"},
        counters);
    core.add_extension(extension);
    const auto registry = GpuExtensionRegistry::create({extension});
    ASSERT_NE(registry, nullptr);
    const std::string registered_fingerprint = registry->pass_fingerprint();
    ASSERT_FALSE(registered_fingerprint.empty()) << "the mock extension does not make the pass fingerprint non-empty";

    const std::string device = tests::get_engine_gpu_device_name();
    const auto caching_properties = core.get_property(device, ov::internal::caching_properties);
    EXPECT_NE(std::find(caching_properties.begin(), caching_properties.end(), ov::intel_gpu::runtime_extension_pass_fingerprint.name()),
              caching_properties.end());

    const ov::AnyMap default_config{ov::hint::inference_precision(ov::element::f32)};
    const ov::AnyMap passes_config{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)};
    EXPECT_EQ(pass_fingerprint_property(core, device, default_config), "");
    EXPECT_EQ(pass_fingerprint_property(core, device, passes_config), registered_fingerprint);

    const auto model = make_identity_model();
    for (const auto& config : {default_config, passes_config}) {
        std::stringstream blob;
        core.compile_model(model, device, config).export_model(blob);
        EXPECT_EQ(read_blob_version(blob.str()), ov::intel_gpu::CompiledModel::runtime_requirements_version);
        std::istringstream in(blob.str());
        EXPECT_NO_THROW(core.import_model(in, device, config));
    }
}

// The opt-in with a kernel-only extension (no pass, empty fingerprint) leaves the caching property empty.
TEST(extension_registry, pass_fingerprint_is_empty_for_a_kernel_only_extension) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    Counters counters;
    core.add_extension(std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{}, counters));

    const std::string device = tests::get_engine_gpu_device_name();
    const ov::AnyMap passes_config{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)};
    EXPECT_EQ(pass_fingerprint_property(core, device, passes_config), "");
}

// Two pass sets that differ only in the pass priorities (Variant A / Variant B) get distinct cache keys through the
// fingerprint caching property: each variant caches its own blob in one cache_dir and hits it on reload without
// replacing the blob of the other variant.
TEST(extension_registry, cache_dir_keeps_pass_variants_under_distinct_keys) {
    {
        ov::Core probe;
        if (!has_gpu(probe)) {
            GTEST_SKIP() << "No GPU device available";
        }
    }
    TempCacheDir cache_dir("ov_gpu_pass_variants");
    const std::string device = tests::get_engine_gpu_device_name();
    const auto model = make_identity_model();
    const ov::AnyMap config{ov::cache_dir(cache_dir.path.string()),
                            ov::hint::inference_precision(ov::element::f32),
                            ov::internal::enable_runtime_extension_passes(true)};

    // A fresh Core per compilation: only the pass priorities differ between the variants.
    auto compile_variant = [&](const std::vector<int>& priorities) {
        Counters counters;
        auto extension = std::make_shared<MockExtension>(
            "Op@ve1",
            "Op",
            std::vector<std::string>{"pass.first.PRE_GPU_TRANSFORMATIONS", "pass.second.PRE_GPU_TRANSFORMATIONS"},
            counters);
        extension->priorities = priorities;
        ov::Core core;
        core.add_extension(extension);
        return core.compile_model(model, device, config).get_property(ov::loaded_from_cache);
    };

    EXPECT_FALSE(compile_variant({0, 1}));
    EXPECT_FALSE(compile_variant({1, 0})) << "variant B reused the blob of variant A";
    EXPECT_EQ(count_blobs(cache_dir.path), 2u);
    EXPECT_TRUE(compile_variant({0, 1}));
    EXPECT_TRUE(compile_variant({1, 0}));
    EXPECT_EQ(count_blobs(cache_dir.path), 2u) << "a variant replaced the blob of the other one";
}

// A throwing third-party extension only affects a compilation that asks for the extension passes: a standard model
// compiles on the same Core without them, and the pass-enabled compilation fails fast with the reason.
TEST(extension_registry, throwing_binder_fails_only_the_pass_enabled_compilation) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    Counters counters;
    auto thrower = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, counters);
    thrower->throw_on_bind = true;
    core.add_extension(thrower);

    const std::string device = tests::get_engine_gpu_device_name();
    const auto model = make_identity_model();
    EXPECT_NO_THROW(core.compile_model(model, device, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)}));
    try {
        core.compile_model(
            model,
            device,
            ov::AnyMap{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)});
        ADD_FAILURE() << "a compilation with the extension passes succeeded although the extension failed to bind";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("injected binder exception"), std::string::npos) << msg;
    }
    // A failed bind registers no pass.
    EXPECT_EQ(counters.passes_registered, 0);
}

// The same plain extension object added twice to one Core behaves like a single registration.
TEST(extension_registry, duplicate_plain_extension_in_core_keeps_the_registry_healthy) {
    ov::Core probe;
    if (!has_gpu(probe)) {
        GTEST_SKIP() << "No GPU device available";
    }
    const std::string device = tests::get_engine_gpu_device_name();
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)};
    const auto model = make_identity_model();
    const auto passes_run_with_extension_added = [&](int times) {
        ov::Core core;
        Counters counters;
        auto extension = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, counters);
        for (int i = 0; i < times; ++i) {
            EXPECT_NO_THROW(core.add_extension(extension));
        }
        EXPECT_NO_THROW(core.compile_model(model, device, config));
        return counters.passes_registered;
    };
    const int once = passes_run_with_extension_added(1);
    EXPECT_GE(once, 1) << "the extension pass did not run";
    EXPECT_EQ(passes_run_with_extension_added(2), once);
}

// Without the opt-in the extension passes stay out of a standard model's way: the pass is never registered and
// query_model reports the same supported operations as a Core without any extension.
TEST(extension_registry, standard_model_is_unaffected_without_the_pass_opt_in) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    Counters counters;
    core.add_extension(std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, counters));
    ov::Core plain;

    const std::string device = tests::get_engine_gpu_device_name();
    const auto model = make_identity_model();
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32)};
    EXPECT_EQ(core.query_model(model, device, config), plain.query_model(model, device, config));
    EXPECT_NO_THROW(core.compile_model(model, device, config));
    EXPECT_EQ(counters.passes_registered, 0);
}
