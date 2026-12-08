// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "intel_npu/utils/stable_tensor_view.hpp"
#include "lazy_tensor.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "transformations/convert_precision.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "weights_bank.hpp"

namespace {

using ov::npuw::weights::Bank;
using ov::npuw::weights::LazyTensor;

std::vector<uint8_t> make_bytes(const ov::Shape& shape) {
    std::vector<uint8_t> bytes(ov::shape_size(shape));
    std::iota(bytes.begin(), bytes.end(), uint8_t{1});
    return bytes;
}

// Owns a fresh buffer
std::shared_ptr<ov::op::v0::Constant> make_u8_const(const ov::Shape& shape) {
    return std::make_shared<ov::op::v0::Constant>(ov::element::u8, shape, make_bytes(shape));
}

// Same buffer, different shape - what group merging leaves behind
std::shared_ptr<ov::op::v0::Constant> reshape_const(const std::shared_ptr<ov::op::v0::Constant>& source,
                                                    const ov::Shape& shape) {
    return std::make_shared<ov::op::v0::Constant>(*source, shape);
}

bool wc_weights_enabled() {
    const auto* env = std::getenv("OPENVINO_NPUW_WC_WEIGHTS");
    if (!env) {
        return true;
    }
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return std::tolower(c);
    });
    return value.empty() || value == "1" || value == "true" || value == "yes";
}

ov::AnyMap npu_input_params() {
    return {ov::intel_npu::tensor_type(ov::intel_npu::TensorType::INPUT)};
}

class CountingRemoteContext final : public ov::IRemoteContext {
public:
    const std::string& get_device_name() const override {
        return m_name;
    }
    const ov::AnyMap& get_property() const override {
        return m_properties;
    }
    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type&, const ov::Shape&, const ov::AnyMap&) override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ITensor> create_host_tensor(const ov::element::Type type, const ov::Shape& shape) override {
        if (m_failures_left > 0) {
            --m_failures_left;
            OPENVINO_THROW("injected allocation failure");
        }
        ++m_host_allocations;
        return ov::SoPtr<ov::ITensor>(ov::make_tensor(type, shape), nullptr);
    }

    // The next `count` allocations throw; they are not counted as allocations
    void fail_next_allocations(std::size_t count) {
        m_failures_left = count;
    }

    std::size_t host_allocations() const {
        return m_host_allocations;
    }

private:
    std::string m_name = "NPU";
    ov::AnyMap m_properties;
    std::size_t m_host_allocations = 0;
    std::size_t m_failures_left = 0;
};

struct EmbeddedConstPayload {
    std::string type;
    ov::Shape shape;
    std::size_t offset = 0;
    std::size_t byte_size;
    bool contains_weight = true;
    ov::Tensor weight;

    void serialize(ov::npuw::orc::Stream& stream) {
        stream & type & shape & offset & byte_size & contains_weight;
        if (contains_weight) {
            stream & weight;
        }
    }
};

struct ReshapePayload {
    EmbeddedConstPayload source;
    ov::Shape shape;
    bool canonical_offset = false;

    void serialize(ov::npuw::orc::Stream& stream) {
        const bool initialized = true;
        const std::size_t hash = 42;
        auto source_section = ov::npuw::orc::make_payload_section(1, 0, source);
        stream & initialized & hash & source_section & shape & canonical_offset;
    }
};

std::string serialize_embedded_const(const EmbeddedConstPayload& source, bool reshape) {
    const bool initialized = true;
    const std::size_t hash = 42;
    auto shape = source.shape;
    shape.insert(shape.begin(), 1);
    auto section = reshape ? ov::npuw::orc::make_payload_section(8, 0, ReshapePayload{source, shape})
                           : ov::npuw::orc::make_payload_section(1, 0, source);
    std::stringstream output;
    auto stream = ov::npuw::orc::Stream::writer(output);
    stream & initialized & hash & section;
    return output.str();
}

}  // namespace

TEST(LazyTensorConstDataPtrTest, ReshapedViewsOfOneBufferShareThePointer) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto view = reshape_const(base, ov::Shape{2, 16});

    const auto* base_ptr = LazyTensor(base).const_data_ptr();
    ASSERT_NE(base_ptr, nullptr);
    EXPECT_EQ(base_ptr, LazyTensor(view).const_data_ptr());
    // The tensors themselves stay distinct, which is why the bank has to alias them explicitly
    EXPECT_NE(LazyTensor(base), LazyTensor(view));
}

TEST(LazyTensorConstDataPtrTest, SeparateBuffersHaveDifferentPointers) {
    const auto first = make_u8_const(ov::Shape{4, 8});
    const auto second = make_u8_const(ov::Shape{4, 8});

    EXPECT_NE(LazyTensor(first).const_data_ptr(), LazyTensor(second).const_data_ptr());
}

TEST(LazyTensorConstDataPtrTest, HasNoPointerForEmptyTransformedOrDetachedTensors) {
    EXPECT_EQ(LazyTensor().const_data_ptr(), nullptr);

    const auto base =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2, 4}, std::vector<float>(8, 1.0f));
    EXPECT_EQ(LazyTensor(base).convert(ov::element::f16).const_data_ptr(), nullptr);

    LazyTensor detached(make_u8_const(ov::Shape{4, 8}));
    ASSERT_NE(detached.const_data_ptr(), nullptr);
    detached.detach();
    EXPECT_EQ(detached.const_data_ptr(), nullptr);
}

TEST(LazyTensorConstDataPtrTest, DetachedTensorRetainsItsMetadata) {
    LazyTensor detached(make_u8_const(ov::Shape{4, 8}));
    detached.detach();
    EXPECT_EQ(detached.eval_meta().shape, (ov::Shape{4, 8}));
    EXPECT_EQ(detached.eval_meta().type, ov::element::u8);
    EXPECT_THROW(detached.eval(), ov::Exception);
}

TEST(LazyTensorReshapeTest, ReshapePreservesDataAndRejectsDifferentElementCounts) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const LazyTensor source(base);
    auto reshaped = source.reshape(ov::Shape{2, 16});
    auto reshaped_again = source.reshape(ov::Shape{2, 16});
    EXPECT_EQ(reshaped, reshaped_again);
    EXPECT_EQ(reshaped.get_hash(), reshaped_again.get_hash());
    EXPECT_NE(reshaped, source.reshape(ov::Shape{8, 4}));
    EXPECT_THROW(source.reshape(ov::Shape{31}), ov::Exception);

    auto result = reshaped.eval();
    EXPECT_EQ(result.get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(result.get_element_type(), ov::element::u8);
    const auto expected = make_bytes(ov::Shape{4, 8});
    EXPECT_EQ(std::memcmp(result.data(), expected.data(), expected.size()), 0);
}

TEST(LazyTensorReshapeTest, DeserializationRejectsInvalidTargetShape) {
    const EmbeddedConstPayload source{"u8", {4}, 0, 4, true, ov::Tensor(ov::element::u8, {4})};
    auto section = ov::npuw::orc::make_payload_section(8, 0, ReshapePayload{source, {5}});
    const bool initialized = true;
    const std::size_t hash = 42;
    std::stringstream input;
    auto writer = ov::npuw::orc::Stream::writer(input);
    writer & initialized & hash & section;

    LazyTensor imported;
    EXPECT_THROW(ov::npuw::s11n::read(input, imported), ov::Exception);
}

TEST(StableTensorViewTest, NestedViewsRetainTheOriginalOwner) {
    auto root = ov::make_tensor(ov::element::u8, ov::Shape{32});
    std::weak_ptr<ov::ITensor> root_ref = root;
    auto first = std::make_shared<intel_npu::StableTensorView>(ov::SoPtr<ov::ITensor>(root), ov::Shape{4, 8});
    first->set_shape(ov::Shape{16});
    auto nested = std::make_shared<intel_npu::StableTensorView>(ov::SoPtr<ov::ITensor>(first), ov::Shape{4, 4});
    EXPECT_EQ(nested->owner()._ptr, root);
    EXPECT_EQ(nested->data(), root->data());
    EXPECT_EQ(nested->get_shape(), (ov::Shape{4, 4}));
    EXPECT_EQ(nested->get_byte_size(), 16u);
    root.reset();
    first.reset();
    EXPECT_FALSE(root_ref.expired());
    nested.reset();
    EXPECT_TRUE(root_ref.expired());
}

class WeightsBankAliasTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_context = std::make_shared<CountingRemoteContext>();
        m_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
        ON_CALL(*m_core, get_default_context(testing::_))
            .WillByDefault(testing::Return(ov::SoPtr<ov::IRemoteContext>(m_context, nullptr)));
        ON_CALL(*m_core, create_context(testing::_, testing::_))
            .WillByDefault(testing::Return(ov::SoPtr<ov::IRemoteContext>(m_context, nullptr)));
        // Empty allocation device: every tensor is allocated on the device it was registered for
        m_bank = std::make_shared<Bank>(m_core, "", "weights_bank_alias_test");
    }

    std::shared_ptr<CountingRemoteContext> m_context;
    std::shared_ptr<testing::NiceMock<ov::MockICore>> m_core;
    std::shared_ptr<Bank> m_bank;
};

TEST_F(WeightsBankAliasTest, ReshapeViewPolicyUsesTheBanksAllocationDevice) {
    Bank cpu_bank(m_core, "CPU", "cpu-allocation");
    Bank npu_bank(m_core, "NPU", "npu-allocation");
    EXPECT_FALSE(cpu_bank.supports_reshape_views("NPU"));
    EXPECT_TRUE(npu_bank.supports_reshape_views("CPU"));
    EXPECT_FALSE(m_bank->supports_reshape_views("CPU"));
    EXPECT_TRUE(m_bank->supports_reshape_views("NPU"));
}

TEST_F(WeightsBankAliasTest, BankCompatibilityVersionControlsReshapePreparation) {
    const auto tensor = LazyTensor(make_u8_const(ov::Shape{4, 8}));
    EXPECT_EQ(Bank::serialization_version(-1, false), 1u);
    EXPECT_EQ(Bank::serialization_version(-1, true), 0u);
    EXPECT_EQ(Bank::serialization_version(0, false), 0u);
    EXPECT_EQ(Bank::serialization_version(0, true), 0u);
    EXPECT_EQ(Bank::serialization_version(1, false), 1u);
    EXPECT_THROW(Bank::serialization_version(1, true), ov::Exception);
    EXPECT_THROW(Bank::serialization_version(-2, false), ov::Exception);
    EXPECT_THROW(Bank::serialization_version(2, false), ov::Exception);
    Bank legacy(m_core, "", "legacy-policy", nullptr, 0);
    Bank phase0(m_core, "", "phase0-policy", nullptr, -1, true);
    EXPECT_EQ(legacy.get_version(), 0u);
    EXPECT_EQ(phase0.get_version(), 0u);
    EXPECT_EQ(m_bank->get_version(), 1u);
    EXPECT_FALSE(legacy.supports_reshape_views("NPU"));
    EXPECT_EQ(legacy.prepare_tensor(tensor, "NPU"), tensor);
    EXPECT_NE(m_bank->prepare_tensor(tensor, "NPU"), tensor);
    EXPECT_EQ(m_bank->prepare_tensor(tensor, "CPU"), tensor);
    EXPECT_THROW(Bank(m_core, "", "invalid-policy", nullptr, 2), ov::Exception);
    EXPECT_THROW(Bank(m_core, "", "invalid-phase0", nullptr, 1, true), ov::Exception);
}

TEST_F(WeightsBankAliasTest, LegacyBankDoesNotShareReshapedAllocations) {
    Bank bank(m_core, "", "legacy-no-views", nullptr, 0);
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto first = bank.registerLT(LazyTensor(base), "NPU");
    const auto second = bank.registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
    bank.evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(bank.get(first, "NPU").data(), bank.get(second, "NPU").data());

    const auto third = bank.registerLT(LazyTensor(reshape_const(base, {32})), "NPU");
    bank.evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 3u);
    EXPECT_NE(bank.get(first, "NPU").data(), bank.get(third, "NPU").data());
    EXPECT_EQ(bank.get(third, "NPU").get_shape(), (ov::Shape{32}));
}

TEST_F(WeightsBankAliasTest, LegacyBankEvaluatesExplicitReshapesIndependently) {
    Bank bank(m_core, "", "legacy-explicit-reshapes", nullptr, 0);
    const LazyTensor source(make_u8_const({32}));
    const auto first = bank.registerLT(source.reshape({4, 8}), "NPU");
    const auto second = bank.registerLT(source.reshape({2, 16}), "NPU");
    bank.evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(bank.get(first, "NPU").data(), bank.get(second, "NPU").data());
}

TEST_F(WeightsBankAliasTest, NamedBankRejectsDifferentCompatibilityVersions) {
    const auto first = ov::npuw::weights::bank("version-policy-test", m_core, "", nullptr, 0);
    const auto same = ov::npuw::weights::bank("version-policy-test", m_core, "", nullptr, -1, true);
    EXPECT_EQ(first, same);
    EXPECT_THROW(ov::npuw::weights::bank("version-policy-test", m_core, "", nullptr, 1), ov::Exception);
    EXPECT_THROW(ov::npuw::weights::bank("version-policy-test", m_core, "", nullptr, 2), ov::Exception);
}

TEST_F(WeightsBankAliasTest, LegacyBankSerializesAndRestoresLegacyPayload) {
    for (const bool with_context : {false, true}) {
        SCOPED_TRACE(with_context ? "with context" : "without context");
        auto context = with_context ? std::make_shared<ov::weight_sharing::Context>() : nullptr;
        Bank bank(m_core, "", "legacy-write", context, 0);
        const auto uid = bank.registerLT(LazyTensor(make_u8_const({4})), "NPU");
        bank.evaluate_and_allocate();
        std::stringstream serialized;
        ov::npuw::s11n::write(serialized, bank);
        std::size_t bank_count = 0;
        ov::npuw::s11n::read(serialized, bank_count);
        EXPECT_EQ(bank_count, 1u);
        serialized.seekg(0);
        auto restored_context = with_context ? std::make_shared<ov::weight_sharing::Context>() : nullptr;
        Bank restored(m_core, "", "legacy-read", restored_context, 0);
        ov::npuw::s11n::read(serialized, restored);
        EXPECT_EQ(restored.get(uid, "NPU").get_shape(), (ov::Shape{4}));
        EXPECT_EQ(static_cast<const uint8_t*>(restored.get(uid, "NPU").data())[0], 1);
        if (restored_context) {
            EXPECT_EQ(restored_context->m_runtime_sources.size(), 1u);
        }
    }
}

TEST_F(WeightsBankAliasTest, RejectMalformedEmbeddedConstantsBeforeRegistration) {
    struct TestCase {
        const char* name;
        EmbeddedConstPayload payload;
        const char* error;
    };

    const std::vector<TestCase> cases = {
        {"short payload",
         {"u8", {1024}, 0, 1024, true, ov::Tensor(ov::element::u8, {1})},
         "embedded weight shape does not match its metadata"},
        {"different shape",
         {"u8", {2, 2}, 0, 4, true, ov::Tensor(ov::element::u8, {4})},
         "embedded weight shape does not match its metadata"},
        {"different type",
         {"u8", {4}, 0, 4, true, ov::Tensor(ov::element::i8, {4})},
         "embedded weight type does not match its metadata"},
        {"different byte size",
         {"u8", {4}, 0, 5, true, ov::Tensor(ov::element::u8, {4})},
         "embedded weight byte size does not match its type and shape"},
        {"short packed payload",
         {"u4", {3}, 0, 2, true, ov::Tensor(ov::element::u4, {1})},
         "embedded weight shape does not match its metadata"},
        {"incorrect packed byte size",
         {"u4", {3}, 0, 1, true, ov::Tensor(ov::element::u4, {3})},
         "embedded weight byte size does not match its type and shape"},
        {"dynamic type",
         {"dynamic", {4}, 0, 4, true, ov::Tensor(ov::element::u8, {4})},
         "embedded weight has unsupported element type"},
        {"string type", {"string", {1}, 0, 0, true, ov::Tensor()}, "embedded weight has unsupported element type"},
        {"shape overflow",
         {"u8", {std::numeric_limits<std::size_t>::max(), 2}, 0, 0, true, ov::Tensor(ov::element::u8, {1})},
         "embedded weight byte size does not match its type and shape"},
        {"uninitialized payload", {"u8", {4}, 0, 4, true, ov::Tensor()}, "embedded weight is not initialized"},
    };

    for (const bool reshape : {false, true}) {
        for (const auto& test : cases) {
            SCOPED_TRACE(test.name);
            SCOPED_TRACE(reshape ? "Reshape source" : "Const root");
            std::stringstream input(serialize_embedded_const(test.payload, reshape));
            LazyTensor imported;
            try {
                ov::npuw::s11n::read(input, imported);
                ADD_FAILURE() << "Malformed embedded weight was accepted";
            } catch (const ov::Exception& ex) {
                EXPECT_THAT(std::string(ex.what()), testing::HasSubstr(test.error));
            }
        }
    }
    EXPECT_EQ(m_context->host_allocations(), 0u);
}

TEST_F(WeightsBankAliasTest, EmbeddedPackedWeightReshapeRemainsShareable) {
    ov::Tensor weight(ov::element::u4, {3});
    std::memset(weight.data(), 0x21, weight.get_byte_size());
    const EmbeddedConstPayload payload{"u4", {3}, 0, 2, true, weight};
    std::stringstream source_input(serialize_embedded_const(payload, false));
    std::stringstream reshape_input(serialize_embedded_const(payload, true));
    std::stringstream duplicate_input(serialize_embedded_const(payload, true));
    LazyTensor source;
    LazyTensor reshaped;
    LazyTensor duplicate;
    ASSERT_NO_THROW(ov::npuw::s11n::read(source_input, source));
    ASSERT_NO_THROW(ov::npuw::s11n::read(reshape_input, reshaped));
    ASSERT_NO_THROW(ov::npuw::s11n::read(duplicate_input, duplicate));

    const auto source_uid = m_bank->registerLT(source, "NPU");
    const auto reshape_uid = m_bank->registerLT(reshaped, "NPU");
    EXPECT_EQ(m_bank->registerLT(duplicate, "NPU"), reshape_uid);
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(source_uid, "NPU").data(), m_bank->get(reshape_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(reshape_uid, "NPU").get_byte_size(), 2u);
    EXPECT_EQ(std::memcmp(m_bank->get(reshape_uid, "NPU").data(), weight.data(), 2), 0);
}

TEST(WeightsBankAliasSerializationTest, ValidEmptyEmbeddedWeightsAreAccepted) {
    const EmbeddedConstPayload payload{"u8", {0}, 0, 0, true, ov::Tensor(ov::element::u8, {0})};
    for (const bool reshape : {false, true}) {
        std::stringstream input(serialize_embedded_const(payload, reshape));
        LazyTensor imported;
        ASSERT_NO_THROW(ov::npuw::s11n::read(input, imported));
        const auto evaluated = imported.eval();
        EXPECT_EQ(evaluated.get_element_type(), ov::element::u8);
        EXPECT_EQ(evaluated.get_byte_size(), 0u);
        EXPECT_EQ(evaluated.get_shape(), reshape ? (ov::Shape{1, 0}) : (ov::Shape{0}));
    }
}

TEST_F(WeightsBankAliasTest, RepeatedRegistrationOfTheSameLazyTensorRemainsEvaluable) {
    const LazyTensor tensor(make_u8_const(ov::Shape{4, 8}));
    const auto first_uid = m_bank->registerLT(tensor, "NPU");
    const auto second_uid = m_bank->registerLT(tensor, "NPU");
    ASSERT_EQ(first_uid, second_uid);
    ASSERT_NO_THROW(m_bank->evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(first_uid, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, ReshapedViewsShareOneAllocation) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto expected = make_bytes(ov::Shape{4, 8});

    const auto base_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto view_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})), "NPU");
    const auto flat_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{32})), "NPU");
    ASSERT_NE(base_uid, view_uid);
    ASSERT_NE(base_uid, flat_uid);

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);

    auto base_tensor = m_bank->get(base_uid, "NPU");
    auto view_tensor = m_bank->get(view_uid, "NPU");
    auto flat_tensor = m_bank->get(flat_uid, "NPU");

    EXPECT_EQ(base_tensor.get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(view_tensor.get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(flat_tensor.get_shape(), (ov::Shape{32}));
    EXPECT_EQ(base_tensor.get_element_type(), ov::element::u8);
    EXPECT_EQ(view_tensor.get_element_type(), ov::element::u8);

    EXPECT_EQ(view_tensor.data(), base_tensor.data());
    EXPECT_EQ(flat_tensor.data(), base_tensor.data());
    EXPECT_EQ(std::memcmp(view_tensor.data(), expected.data(), expected.size()), 0);
    EXPECT_EQ(std::memcmp(flat_tensor.data(), expected.data(), expected.size()), 0);
    const auto view_impl =
        std::dynamic_pointer_cast<intel_npu::StableTensorView>(ov::get_tensor_impl(view_tensor)._ptr);
    ASSERT_TRUE(view_impl);
    EXPECT_EQ(view_impl->owner()->data(), base_tensor.data());
}

TEST_F(WeightsBankAliasTest, RawViewReregistersAndSurvivesFullBankRoundTrip) {
    const auto base = make_u8_const({4, 8});
    const auto view = reshape_const(base, {2, 16});
    const auto owner_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto view_uid = m_bank->registerLT(LazyTensor(view), "NPU");
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_bank->registerLT(LazyTensor(view), "NPU"), view_uid);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);

    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, *m_bank);
    Bank restored(m_core, "", "raw-view-restored");
    ov::npuw::s11n::read(serialized, restored);
    EXPECT_EQ(restored.get(owner_uid, "NPU").data(), restored.get(view_uid, "NPU").data());
    EXPECT_EQ(restored.get(view_uid, "NPU").get_shape(), (ov::Shape{2, 16}));
}

TEST_F(WeightsBankAliasTest, ResizedViewIsSerializedIndependently) {
    const auto base = make_u8_const({4, 8});
    const auto owner_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto view_uid = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
    m_bank->evaluate_and_allocate();
    auto view = m_bank->get(view_uid, "NPU");
    view.set_shape({16});

    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, *m_bank);
    Bank restored(m_core, "", "resized-view-restored");
    ov::npuw::s11n::read(serialized, restored);
    const auto owner = restored.get(owner_uid, "NPU");
    const auto resized = restored.get(view_uid, "NPU");
    EXPECT_EQ(resized.get_shape(), (ov::Shape{16}));
    EXPECT_NE(resized.data(), owner.data());
    EXPECT_EQ(std::memcmp(resized.data(), owner.data(), resized.get_byte_size()), 0);
}

TEST_F(WeightsBankAliasTest, ResizedOwnerPreservesSharingAmongViewsAfterRoundTrip) {
    const auto base = make_u8_const({4, 8});
    const auto owner_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto first_uid = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
    const auto second_uid = m_bank->registerLT(LazyTensor(reshape_const(base, {8, 4})), "NPU");
    m_bank->evaluate_and_allocate();
    auto owner = m_bank->get(owner_uid, "NPU");
    owner.set_shape({16});

    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, *m_bank);
    Bank restored(m_core, "", "resized-owner-restored");
    ov::npuw::s11n::read(serialized, restored);
    const auto first = restored.get(first_uid, "NPU");
    const auto second = restored.get(second_uid, "NPU");
    EXPECT_EQ(first.get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(second.get_shape(), (ov::Shape{8, 4}));
    EXPECT_EQ(first.data(), second.data());
    const auto expected = make_bytes({4, 8});
    EXPECT_EQ(std::memcmp(first.data(), expected.data(), expected.size()), 0);
}

TEST_F(WeightsBankAliasTest, RankOneOwnerHasOneUidAndLaterReshapeSharesIt) {
    for (const bool with_offset : {false, true}) {
        SCOPED_TRACE(with_offset ? "with offset" : "without offset");
        auto context = std::make_shared<ov::weight_sharing::Context>();
        Bank bank(m_core, "", "rank-one-owner", context);
        const auto base = make_u8_const({32});
        if (with_offset) {
            base->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
                ov::WeightlessCacheAttribute(32, 0, ov::element::u8);
        }
        const auto initial_allocations = m_context->host_allocations();
        const auto first_tensor = bank.prepare_tensor(LazyTensor(base), "NPU");
        ASSERT_EQ(first_tensor.get_transformations().size(), 1u);
        const auto first = bank.registerLT(first_tensor, "NPU");
        bank.evaluate_and_allocate();
        EXPECT_EQ(m_context->host_allocations(), initial_allocations + 1);
        EXPECT_EQ(context->m_runtime_sources.size(), 1u);

        auto reshaped = reshape_const(base, {4, 8});
        reshaped->get_rt_info() = base->get_rt_info();
        const auto second = bank.registerLT(bank.prepare_tensor(LazyTensor(reshaped), "NPU"), "NPU");
        bank.evaluate_and_allocate();
        EXPECT_EQ(m_context->host_allocations(), initial_allocations + 1);
        EXPECT_EQ(context->m_runtime_sources.size(), 2u);
        EXPECT_EQ(bank.get(first, "NPU").data(), bank.get(second, "NPU").data());
        EXPECT_EQ(bank.get(second, "NPU").get_shape(), (ov::Shape{4, 8}));
    }
}

TEST_F(WeightsBankAliasTest, NpuOnlyReshapedViewsUseOneNonCoherentAllocation) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS disables non-coherent allocations";
    }
    EXPECT_CALL(*m_core, create_context("NPU", testing::Truly([](const ov::AnyMap& params) {
                                            const auto it = params.find(ov::intel_npu::tensor_type.name());
                                            return it != params.end() && it->second.as<ov::intel_npu::TensorType>() ==
                                                                             ov::intel_npu::TensorType::INPUT;
                                        })))
        .Times(1);
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(0);
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params());
    const auto second = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU", npu_input_params());
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
}

TEST_F(WeightsBankAliasTest, DisablingNonCoherentMemoryKeepsReshapeSharing) {
    if (wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS enables non-coherent allocations";
    }
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params());
    const auto second = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU", npu_input_params());
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
    EXPECT_CALL(*m_core, create_context(testing::_, testing::_)).Times(0);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
}

TEST_F(WeightsBankAliasTest, HostReadReshapedViewMakesPendingOwnerCoherent) {
    for (const bool host_first : {false, true}) {
        SCOPED_TRACE(host_first ? "host first" : "NPU first");
        auto bank = std::make_shared<Bank>(m_core, "", "mixed-view-policy");
        const auto base = make_u8_const({4, 8});
        const LazyTensor first(base);
        const LazyTensor second(reshape_const(base, {2, 16}));
        const auto first_uid = bank->registerLT(first, "NPU", host_first ? ov::AnyMap{} : npu_input_params());
        const auto second_uid = bank->registerLT(second, "NPU", host_first ? npu_input_params() : ov::AnyMap{});
        EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
        EXPECT_CALL(*m_core, create_context(testing::_, testing::_)).Times(0);
        bank->evaluate_and_allocate();
        EXPECT_EQ(bank->get(first_uid, "NPU").data(), bank->get(second_uid, "NPU").data());
        testing::Mock::VerifyAndClearExpectations(m_core.get());
    }
}

TEST_F(WeightsBankAliasTest, HostReadCanonicalViewMakesSharedSourceCoherent) {
    const auto base = make_u8_const({4, 8});
    const auto first = LazyTensor(base).canonicalize_constant_shape();
    const auto second = LazyTensor(reshape_const(base, {2, 16})).canonicalize_constant_shape();
    const auto first_uid = m_bank->registerLT(first, "NPU", npu_input_params());
    const auto second_uid = m_bank->registerLT(second, "NPU", {});
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
    EXPECT_CALL(*m_core, create_context(testing::_, testing::_)).Times(0);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
}

TEST_F(WeightsBankAliasTest, DuplicateConsumersMergeMemoryRequirementsBeforeAllocation) {
    for (const bool host_first : {false, true}) {
        SCOPED_TRACE(host_first ? "host first" : "NPU first");
        auto bank = std::make_shared<Bank>(m_core, "", "mixed-duplicate-policy");
        const LazyTensor tensor(make_u8_const({4, 8}));
        const auto first = bank->registerLT(tensor, "NPU", host_first ? ov::AnyMap{} : npu_input_params());
        const auto second = bank->registerLT(tensor, "NPU", host_first ? npu_input_params() : ov::AnyMap{});
        ASSERT_EQ(first, second);
        EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
        EXPECT_CALL(*m_core, create_context(testing::_, testing::_)).Times(0);
        bank->evaluate_and_allocate();
        EXPECT_EQ(static_cast<const uint8_t*>(bank->get(first, "NPU").data())[0], 1);
        testing::Mock::VerifyAndClearExpectations(m_core.get());
    }
}

TEST_F(WeightsBankAliasTest, LateHostReadDoesNotReuseNonCoherentPointerOwner) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS disables non-coherent allocations";
    }
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params());
    EXPECT_CALL(*m_core, create_context("NPU", testing::_)).Times(1);
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
    m_bank->evaluate_and_allocate();
    const auto second = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU", {});
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second, "NPU").data())[0], 1);
    const auto third = m_bank->registerLT(LazyTensor(reshape_const(base, {8, 4})), "NPU", npu_input_params());
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(m_bank->get(second, "NPU").data(), m_bank->get(third, "NPU").data());
}

TEST_F(WeightsBankAliasTest, LateHostReadDoesNotReuseNonCoherentCanonicalOwner) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS disables non-coherent allocations";
    }
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base).canonicalize_constant_shape(), "NPU", npu_input_params());
    EXPECT_CALL(*m_core, create_context("NPU", testing::_)).Times(1);
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
    m_bank->evaluate_and_allocate();
    const auto second =
        m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})).canonicalize_constant_shape(), "NPU", {});
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, LateHostReadOfDetachedDuplicateCopiesExistingAllocation) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS disables non-coherent allocations";
    }
    const LazyTensor tensor(make_u8_const({4, 8}));
    const auto first = m_bank->registerLT(tensor, "NPU", npu_input_params());
    EXPECT_CALL(*m_core, create_context("NPU", testing::_)).Times(1);
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
    m_bank->evaluate_and_allocate();
    EXPECT_THROW(tensor.eval(), ov::Exception);
    const auto second = m_bank->registerLT(tensor, "NPU", {});
    EXPECT_NE(first, second);
    ASSERT_NO_THROW(m_bank->evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, CanonicalNonCoherentViewsShareAcrossPasses) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS disables non-coherent allocations";
    }
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base).canonicalize_constant_shape(), "NPU", npu_input_params());
    EXPECT_CALL(*m_core, create_context("NPU", testing::_)).Times(1);
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(0);
    m_bank->evaluate_and_allocate();
    const auto second = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})).canonicalize_constant_shape(),
                                           "NPU",
                                           npu_input_params());
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
}

TEST_F(WeightsBankAliasTest, MissingNonCoherentContextFailsAndCanBeRetried) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS disables non-coherent allocations";
    }
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    Bank bank(m_core, "", "context-retry", shared_context);
    const auto base = make_u8_const({4, 8});
    const auto first = bank.registerLT(LazyTensor(base), "NPU", npu_input_params());
    const auto second = bank.registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU", npu_input_params());
    EXPECT_CALL(*m_core, create_context("NPU", testing::_))
        .WillOnce(testing::Return(ov::SoPtr<ov::IRemoteContext>{}))
        .WillOnce(testing::Return(ov::SoPtr<ov::IRemoteContext>(m_context, nullptr)));
    EXPECT_THROW(bank.evaluate_and_allocate(), ov::Exception);
    EXPECT_TRUE(shared_context->m_runtime_sources.empty());
    EXPECT_NO_THROW(bank.evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(bank.get(first, "NPU").data(), bank.get(second, "NPU").data());
}

TEST_F(WeightsBankAliasTest, LegacyBankKeepsDistinctAllocationPolicies) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "OPENVINO_NPUW_WC_WEIGHTS disables non-coherent allocations";
    }
    Bank bank(m_core, "", "legacy-memory-policy", nullptr, 0);
    const auto base = make_u8_const({4, 8});
    const auto first = bank.registerLT(LazyTensor(base), "NPU", npu_input_params());
    const auto second = bank.registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU", {});
    EXPECT_CALL(*m_core, create_context("NPU", testing::_)).Times(1);
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
    bank.evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(bank.get(first, "NPU").data(), bank.get(second, "NPU").data());
}

TEST_F(WeightsBankAliasTest, ExplicitReshapesShareOneAllocation) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto first = LazyTensor(base).canonicalize_constant_shape();
    const auto second = LazyTensor(reshape_const(base, ov::Shape{2, 16})).canonicalize_constant_shape();
    const auto first_uid = m_bank->registerLT(first, "NPU");
    const auto second_uid = m_bank->registerLT(second, "NPU");

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(first_uid, "NPU").get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(m_bank->get(second_uid, "NPU").get_shape(), (ov::Shape{2, 16}));
}

TEST_F(WeightsBankAliasTest, ExplicitReshapesShareAcrossAllocationPasses) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto first_uid = m_bank->registerLT(LazyTensor(base).canonicalize_constant_shape(), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);

    const auto second_uid =
        m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})).canonicalize_constant_shape(), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
}

TEST_F(WeightsBankAliasTest, SameReshapeUsesSeparateAllocationsPerDevice) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto tensor = LazyTensor(base).canonicalize_constant_shape();
    const auto cpu_uid = m_bank->registerLT(tensor, "CPU");
    const auto npu_uid = m_bank->registerLT(tensor, "NPU");
    m_bank->evaluate_and_allocate();

    const auto cpu = m_bank->get(cpu_uid, "CPU");
    const auto npu = m_bank->get(npu_uid, "NPU");
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_NE(cpu.data(), npu.data());
    EXPECT_EQ(cpu.get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(npu.get_shape(), (ov::Shape{4, 8}));
    const auto expected = make_bytes(ov::Shape{4, 8});
    EXPECT_EQ(std::memcmp(cpu.data(), expected.data(), expected.size()), 0);
    EXPECT_EQ(std::memcmp(npu.data(), expected.data(), expected.size()), 0);
}

TEST_F(WeightsBankAliasTest, SameWeightlessOffsetSharesDifferentSourceAddresses) {
    const auto first = make_u8_const(ov::Shape{4, 8});
    const auto second = make_u8_const(ov::Shape{2, 16});
    ASSERT_NE(first->get_data_ptr(), second->get_data_ptr());
    for (const auto& constant : {first, second}) {
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(32, 128, ov::element::u8);
    }
    const auto first_uid = m_bank->registerLT(LazyTensor(first).canonicalize_constant_shape(), "NPU");
    const auto second_uid = m_bank->registerLT(LazyTensor(second).canonicalize_constant_shape(), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
}

TEST_F(WeightsBankAliasTest, DifferentBytesAtSameWeightlessOffsetRemainSeparate) {
    const auto first = make_u8_const(ov::Shape{4, 8});
    const auto second = make_u8_const(ov::Shape{2, 16});
    auto* raw = static_cast<uint8_t*>(const_cast<void*>(second->get_data_ptr()));
    std::fill(raw, raw + 32, uint8_t{0xAB});
    for (const auto& constant : {first, second}) {
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(32, 128, ov::element::u8);
    }
    const auto first_uid = m_bank->registerLT(LazyTensor(first).canonicalize_constant_shape(), "NPU");
    const auto second_uid = m_bank->registerLT(LazyTensor(second).canonicalize_constant_shape(), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(first_uid, "NPU").data())[0], 1);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second_uid, "NPU").data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, ChangedWeightlessOffsetContentsAreNotReusedAcrossPasses) {
    const auto first = make_u8_const(ov::Shape{4, 8});
    first->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(32, 128, ov::element::u8);
    const auto first_uid = m_bank->registerLT(LazyTensor(first).canonicalize_constant_shape(), "NPU");
    m_bank->evaluate_and_allocate();

    auto* raw = static_cast<uint8_t*>(const_cast<void*>(first->get_data_ptr()));
    std::fill(raw, raw + 32, uint8_t{0xAB});
    const auto second = reshape_const(first, ov::Shape{2, 16});
    second->get_rt_info() = first->get_rt_info();
    const auto second_uid = m_bank->registerLT(LazyTensor(second).canonicalize_constant_shape(), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(first_uid, "NPU").data())[0], 1);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second_uid, "NPU").data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, WeightlessReshapesShareAfterSerialization) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    base->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(base->get_byte_size(), 0, ov::element::u8);
    const auto second_const = make_u8_const(ov::Shape{2, 16});
    ASSERT_NE(base->get_data_ptr(), second_const->get_data_ptr());
    second_const->get_rt_info() = base->get_rt_info();
    auto first = LazyTensor(base).canonicalize_constant_shape();
    auto second = LazyTensor(second_const).canonicalize_constant_shape();

    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, first);
    ov::npuw::s11n::write(serialized, second);
    LazyTensor imported_first;
    LazyTensor imported_second;
    ov::npuw::s11n::read(serialized, imported_first);
    ov::npuw::s11n::read(serialized, imported_second);
    ov::npuw::s11n::WeightsContext::ConstsCache cache;
    cache[{0, base->get_byte_size()}] = {base, second_const};
    const ov::npuw::s11n::WeightsContext ctx(nullptr, "", cache, {});
    imported_first.read_weight(ctx);
    imported_second.read_weight(ctx);

    const auto first_uid = m_bank->registerLT(imported_first, "NPU");
    m_bank->evaluate_and_allocate();
    const auto second_uid = m_bank->registerLT(imported_second, "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(first_uid, "NPU").get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(m_bank->get(second_uid, "NPU").get_shape(), (ov::Shape{2, 16}));
}

TEST_F(WeightsBankAliasTest, WeightlessCacheSupportsDifferentTypesAtOneOffset) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(buffer->data(), 42, 32);
    const auto u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32}, buffer);
    const auto i8 = std::make_shared<ov::op::v0::Constant>(ov::element::i8, ov::Shape{4, 8}, buffer);
    for (const auto& constant : {u8, i8}) {
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(32, 0, constant->get_element_type());
    }
    auto first = LazyTensor(u8).canonicalize_constant_shape();
    auto second = LazyTensor(i8).canonicalize_constant_shape();
    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, first);
    ov::npuw::s11n::write(serialized, second);
    LazyTensor imported_first;
    LazyTensor imported_second;
    ov::npuw::s11n::read(serialized, imported_first);
    ov::npuw::s11n::read(serialized, imported_second);
    ov::npuw::s11n::WeightsContext::ConstsCache cache;
    cache[{0, 32}] = {u8, i8};
    const ov::npuw::s11n::WeightsContext ctx(nullptr, "", cache, {});
    imported_first.read_weight(ctx);
    imported_second.read_weight(ctx);
    const auto first_uid = m_bank->registerLT(imported_first, "NPU");
    const auto second_uid = m_bank->registerLT(imported_second, "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(m_bank->get(first_uid, "NPU").get_element_type(), ov::element::u8);
    EXPECT_EQ(m_bank->get(second_uid, "NPU").get_element_type(), ov::element::i8);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(first_uid, "NPU").data())[0], 42);
}

TEST_F(WeightsBankAliasTest, WeightlessModelCachePreservesOriginalInterpretationsAtOneOffset) {
    auto storage = std::make_shared<ov::AlignedBuffer>(2);
    auto* bytes = reinterpret_cast<uint8_t*>(storage->data());
    bytes[0] = 0x80;
    bytes[1] = 0x3f;
    const auto bf16 = std::make_shared<ov::op::v0::Constant>(ov::element::bf16, ov::Shape{1}, storage);
    const auto f16 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1}, storage);
    const auto u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{2}, storage);
    for (const auto& constant : {bf16, f16, u8}) {
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(2, 0, constant->get_element_type());
    }
    auto model = std::make_shared<ov::Model>(ov::OutputVector{bf16, f16, u8}, ov::ParameterVector{});
    ov::pass::ConvertPrecision(ov::element::bf16, ov::element::f16).run_on_model(model);
    std::vector<std::shared_ptr<ov::op::v0::Constant>> constants;
    for (const auto& result : model->get_results()) {
        auto constant = ov::as_type_ptr<ov::op::v0::Constant>(result->input_value(0).get_node_shared_ptr());
        ASSERT_TRUE(constant);
        constants.push_back(constant);
    }
    ASSERT_EQ(constants.size(), 3u);
    ASSERT_NE(std::memcmp(constants[0]->get_data_ptr(), constants[1]->get_data_ptr(), 2), 0);

    for (const bool reverse : {false, true}) {
        SCOPED_TRACE(reverse ? "reverse cache order" : "forward cache order");
        ov::npuw::s11n::WeightsContext::ConstsCache cache;
        auto& candidates = cache[{0, 2}];
        if (reverse) {
            candidates.assign(constants.rbegin(), constants.rend());
        } else {
            candidates.assign(constants.begin(), constants.end());
        }
        const ov::npuw::s11n::WeightsContext ctx(nullptr, "", cache, {});
        Bank bank(m_core, "", "mixed-interpretations");
        std::vector<int64_t> uids;
        for (const auto& constant : constants) {
            auto source = LazyTensor(constant).canonicalize_constant_shape();
            std::stringstream stream;
            ov::npuw::s11n::write(stream, source);
            LazyTensor restored;
            ov::npuw::s11n::read(stream, restored);
            restored.read_weight(ctx);
            uids.push_back(bank.registerLT(restored, "NPU"));
        }
        bank.evaluate_and_allocate();
        for (std::size_t i = 0; i < constants.size(); ++i) {
            auto actual = bank.get(uids[i], "NPU");
            EXPECT_EQ(actual.get_element_type(), constants[i]->get_element_type());
            EXPECT_EQ(actual.get_shape(), constants[i]->get_shape());
            EXPECT_EQ(std::memcmp(actual.data(), constants[i]->get_data_ptr(), 2), 0);
        }
        EXPECT_NE(bank.get(uids[0], "NPU").data(), bank.get(uids[1], "NPU").data());
    }

    ov::npuw::s11n::WeightsContext::ConstsCache ambiguous;
    ambiguous[{0, 2}] = {constants[0], constants[1]};
    const ov::npuw::s11n::WeightsContext legacy_ctx(nullptr, "", ambiguous, {});
    auto legacy_source = LazyTensor(constants[0]);
    std::stringstream legacy_stream;
    ov::npuw::s11n::write(legacy_stream, legacy_source);
    LazyTensor legacy_restored;
    ov::npuw::s11n::read(legacy_stream, legacy_restored);
    EXPECT_THROW(legacy_restored.read_weight(legacy_ctx), ov::Exception);
}

TEST_F(WeightsBankAliasTest, BankV1AllocatesWeightlessPermutedBf16Source) {
    const std::vector<ov::float16> values{ov::float16(1.0f), ov::float16(-2.0f), ov::float16(3.0f), ov::float16(4.0f)};
    const auto source = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 2, 2}, values);
    source->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(source->get_byte_size(), 0, ov::element::bf16);
    auto original = LazyTensor(source).permute({0, 2, 1});
    const auto expected = original.eval();
    auto prepared = m_bank->prepare_tensor(original, "NPU");
    const ov::npuw::s11n::BF16Cache bf16_offsets{{0, source->get_byte_size()}};
    ASSERT_NO_THROW(prepared.validate_weightless_serialization(bf16_offsets));
    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, prepared);
    LazyTensor restored;
    ov::npuw::s11n::read(serialized, restored);
    ov::npuw::s11n::WeightsContext::ConstsCache cache;
    cache[{0, source->get_byte_size()}] = {source};
    const ov::npuw::s11n::WeightsContext ctx(nullptr, "", cache, bf16_offsets);
    restored.read_weight(ctx);
    const auto uid = m_bank->registerLT(restored, "NPU");
    m_bank->evaluate_and_allocate();
    const auto actual = m_bank->get(uid, "NPU");
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(actual.get_shape(), expected.get_shape());
    EXPECT_EQ(actual.get_element_type(), expected.get_element_type());
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.get_byte_size()), 0);
}

TEST_F(WeightsBankAliasTest, ImportedReshapeRejectsReusedSourceIdentityWithDifferentData) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    auto first = LazyTensor(base).canonicalize_constant_shape();
    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, first);
    auto* raw = static_cast<uint8_t*>(const_cast<void*>(base->get_data_ptr()));
    std::fill(raw, raw + 32, uint8_t{0xAB});
    auto second = LazyTensor(reshape_const(base, ov::Shape{2, 16})).canonicalize_constant_shape();
    ov::npuw::s11n::write(serialized, second);

    LazyTensor imported_first;
    LazyTensor imported_second;
    ov::npuw::s11n::read(serialized, imported_first);
    ov::npuw::s11n::read(serialized, imported_second);
    const auto first_uid = m_bank->registerLT(imported_first, "NPU");
    m_bank->evaluate_and_allocate();
    const auto second_uid = m_bank->registerLT(imported_second, "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(first_uid, "NPU").data())[0], 1);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second_uid, "NPU").data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, EmbeddedSourceCanBeSerializedForMultipleReshapes) {
    const LazyTensor source(make_u8_const(ov::Shape{32}));
    auto first = source.reshape(ov::Shape{4, 8});
    auto second = source.reshape(ov::Shape{2, 16});
    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, first);
    ov::npuw::s11n::write(serialized, second);

    LazyTensor imported_first;
    LazyTensor imported_second;
    ov::npuw::s11n::read(serialized, imported_first);
    ov::npuw::s11n::read(serialized, imported_second);
    const auto first_uid = m_bank->registerLT(imported_first, "NPU");
    const auto second_uid = m_bank->registerLT(imported_second, "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second_uid, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, EmbeddedFingerprintsIndexDistinctWeightsAndFindDuplicates) {
    constexpr std::size_t count = 64;
    constexpr std::size_t size = 8192;
    std::unordered_set<std::size_t> fingerprints;
    std::vector<int64_t> uids;
    std::string duplicate;
    for (std::size_t i = 0; i < count; ++i) {
        ov::Tensor weight(ov::element::u8, {size});
        auto* data = static_cast<uint8_t*>(weight.data());
        std::memset(data, 0x5a, size);
        data[size - 1] = static_cast<uint8_t>(i);
        const EmbeddedConstPayload payload{"u8", {size}, 0, size, true, weight};
        const auto serialized = serialize_embedded_const(payload, false);
        if (i == 7) {
            duplicate = serialized;
        }
        std::stringstream stream(serialized);
        LazyTensor restored;
        ov::npuw::s11n::read(stream, restored);
        fingerprints.insert(restored.get_hash());
        uids.push_back(m_bank->registerLT(restored, "NPU"));
    }
    EXPECT_EQ(fingerprints.size(), count);
    std::stringstream duplicate_stream(duplicate);
    LazyTensor duplicate_tensor;
    ov::npuw::s11n::read(duplicate_stream, duplicate_tensor);
    EXPECT_EQ(m_bank->registerLT(duplicate_tensor, "NPU"), uids[7]);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto tensor = m_bank->get(uids[i], "NPU");
        EXPECT_EQ(static_cast<const uint8_t*>(tensor.data())[size - 1], static_cast<uint8_t>(i));
    }
}

TEST_F(WeightsBankAliasTest, TransformedEmbeddedWeightsCompareTheirValues) {
    auto make_restored = [](uint8_t value) {
        ov::Tensor weight(ov::element::u8, {2, 2});
        std::memset(weight.data(), value, weight.get_byte_size());
        const EmbeddedConstPayload payload{"u8", {2, 2}, 0, 4, true, weight};
        std::stringstream stream(serialize_embedded_const(payload, false));
        LazyTensor restored;
        ov::npuw::s11n::read(stream, restored);
        return restored.subtract_128();
    };
    const auto first = m_bank->registerLT(make_restored(1), "NPU");
    const auto second = m_bank->registerLT(make_restored(2), "NPU");
    const auto duplicate = m_bank->registerLT(make_restored(1), "NPU");
    EXPECT_NE(first, second);
    EXPECT_EQ(first, duplicate);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(static_cast<const int8_t*>(m_bank->get(first, "NPU").data())[0], -127);
    EXPECT_EQ(static_cast<const int8_t*>(m_bank->get(second, "NPU").data())[0], -126);
}

TEST_F(WeightsBankAliasTest, TransformsSharingDetachedEmbeddedSourceRemainReusable) {
    ov::Tensor weight(ov::element::u8, {4});
    std::memset(weight.data(), 3, weight.get_byte_size());
    const EmbeddedConstPayload payload{"u8", {4}, 0, 4, true, weight};
    std::stringstream stream(serialize_embedded_const(payload, false));
    LazyTensor source;
    ov::npuw::s11n::read(stream, source);
    auto first = source.subtract_128();
    auto second = source.subtract_128();
    const auto uid = m_bank->registerLT(first, "NPU");
    m_bank->evaluate_and_allocate();
    EXPECT_THROW(source.eval(), ov::Exception);
    EXPECT_EQ(m_bank->registerLT(second, "NPU"), uid);
    EXPECT_NO_THROW(m_bank->evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(static_cast<const int8_t*>(m_bank->get(uid, "NPU").data())[0], -125);
}

TEST_F(WeightsBankAliasTest, FullBankRoundTripPreservesReshapedViews) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto first_uid = m_bank->registerLT(LazyTensor(base).canonicalize_constant_shape(), "NPU");
    const auto second_uid =
        m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})).canonicalize_constant_shape(), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);

    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, *m_bank);
    Bank restored(m_core, "", "restored_weights_bank");
    ov::npuw::s11n::read(serialized, restored);

    EXPECT_EQ(m_context->host_allocations(), 2u);
    const auto first = restored.get(first_uid, "NPU");
    const auto second = restored.get(second_uid, "NPU");
    EXPECT_EQ(first.data(), second.data());
    EXPECT_EQ(first.get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(second.get_shape(), (ov::Shape{2, 16}));
    const auto expected = make_bytes(ov::Shape{4, 8});
    EXPECT_EQ(std::memcmp(second.data(), expected.data(), expected.size()), 0);
}

TEST_F(WeightsBankAliasTest, SharedContextRoundTripPreservesReshapedViews) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    Bank original(m_core, "", "context-bank", context);
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto first_uid = original.registerLT(LazyTensor(base).canonicalize_constant_shape(), "NPU");
    const auto second_uid =
        original.registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})).canonicalize_constant_shape(), "NPU");
    original.evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);
    ASSERT_EQ(original.get(first_uid, "NPU").data(), original.get(second_uid, "NPU").data());
    ASSERT_EQ(context->m_runtime_sources.size(), 3u);
    const auto first_buffer = original.request_shared_weight_source_buffer(first_uid, ov::element::u8, {4, 8}, "NPU");
    const auto second_buffer =
        original.request_shared_weight_source_buffer(second_uid, ov::element::u8, {2, 16}, "NPU");
    ASSERT_TRUE(first_buffer);
    ASSERT_TRUE(second_buffer);
    EXPECT_EQ(first_buffer->data(), original.get(first_uid, "NPU").data());
    EXPECT_EQ(second_buffer->data(), first_buffer->data());
    EXPECT_EQ(original.get(second_uid, "NPU").get_shape(), (ov::Shape{2, 16}));

    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, original);
    auto restored_context = std::make_shared<ov::weight_sharing::Context>();
    Bank restored(m_core, "", "restored-context-bank", restored_context);
    ov::npuw::s11n::read(serialized, restored);

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(restored.get(first_uid, "NPU").data(), restored.get(second_uid, "NPU").data());
    EXPECT_EQ(restored.get(first_uid, "NPU").get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(restored.get(second_uid, "NPU").get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(restored_context->m_runtime_sources.size(), 3u);
    const auto restored_first = restored.request_shared_weight_source_buffer(first_uid, ov::element::u8, {4, 8}, "NPU");
    const auto restored_second =
        restored.request_shared_weight_source_buffer(second_uid, ov::element::u8, {2, 16}, "NPU");
    ASSERT_TRUE(restored_first);
    ASSERT_TRUE(restored_second);
    EXPECT_EQ(restored_first->data(), restored.get(first_uid, "NPU").data());
    EXPECT_EQ(restored_second->data(), restored_first->data());
    const auto expected = make_bytes(ov::Shape{4, 8});
    EXPECT_EQ(std::memcmp(restored.get(second_uid, "NPU").data(), expected.data(), expected.size()), 0);
}

TEST_F(WeightsBankAliasTest, SharedContextRecoversAfterAllocationFailure) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    Bank bank(m_core, "", "retry-context-bank", context);
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto first_uid = bank.registerLT(LazyTensor(base).canonicalize_constant_shape(), "NPU");
    const auto second_uid =
        bank.registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})).canonicalize_constant_shape(), "NPU");
    m_context->fail_next_allocations(1);
    EXPECT_THROW(bank.evaluate_and_allocate(), ov::Exception);
    EXPECT_TRUE(context->m_runtime_sources.empty());

    ASSERT_NO_THROW(bank.evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(bank.get(first_uid, "NPU").data(), bank.get(second_uid, "NPU").data());
    EXPECT_EQ(context->m_runtime_sources.size(), 3u);
}

TEST_F(WeightsBankAliasTest, FailedEvaluationDoesNotPublishSharedContextOwners) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    Bank bank(m_core, "", "failed-context-bank", context);
    LazyTensor valid(make_u8_const(ov::Shape{4, 8}));
    LazyTensor broken(make_u8_const(ov::Shape{4, 8}));
    const auto valid_uid = bank.registerLT(valid, "NPU");
    bank.registerLT(broken, "NPU");
    broken.detach();

    EXPECT_THROW(bank.evaluate_and_allocate(), ov::Exception);
    EXPECT_TRUE(context->m_runtime_sources.empty());
    EXPECT_THROW(bank.get(valid_uid, "NPU"), ov::Exception);
}

TEST_F(WeightsBankAliasTest, LegacyFullBankStillImports) {
    std::stringstream serialized;
    auto stream = ov::npuw::orc::Stream::writer(serialized);
    const std::size_t bank_size = 1;
    const std::size_t storage_size = 2;
    const std::string device = "NPU";
    const int64_t first_uid = 0;
    const int64_t second_uid = 1;
    auto first = ov::Tensor(ov::element::u8, ov::Shape{4, 8});
    auto second = ov::Tensor(ov::element::u8, ov::Shape{2, 16});
    std::memset(first.data(), 7, first.get_byte_size());
    std::memset(second.data(), 9, second.get_byte_size());
    stream & bank_size & device & storage_size & first_uid;
    ov::npuw::orc::transfer_tensor(stream, first);
    stream & second_uid;
    ov::npuw::orc::transfer_tensor(stream, second);

    Bank restored(m_core, "", "legacy_weights_bank");
    ov::npuw::s11n::read(serialized, restored);

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(static_cast<const uint8_t*>(restored.get(first_uid, "NPU").data())[0], 7);
    EXPECT_EQ(static_cast<const uint8_t*>(restored.get(second_uid, "NPU").data())[0], 9);
}

TEST_F(WeightsBankAliasTest, LegacyFullBankImportsIntoSharedContext) {
    std::stringstream serialized;
    auto stream = ov::npuw::orc::Stream::writer(serialized);
    const std::size_t bank_size = 1;
    const std::size_t storage_size = 1;
    const std::string device = "NPU";
    const int64_t uid = 0;
    auto weight = ov::Tensor(ov::element::u8, ov::Shape{4});
    std::memset(weight.data(), 7, weight.get_byte_size());
    stream & bank_size & device & storage_size & uid;
    ov::npuw::orc::transfer_tensor(stream, weight);

    auto context = std::make_shared<ov::weight_sharing::Context>();
    Bank restored(m_core, "", "legacy-context-bank", context);
    ov::npuw::s11n::read(serialized, restored);

    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(context->m_runtime_sources.size(), 1u);
    EXPECT_EQ(static_cast<const uint8_t*>(restored.get(uid, "NPU").data())[0], 7);
}

TEST_F(WeightsBankAliasTest, NativeContextFormatRemainsImportable) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    Bank original(m_core, "", "native-context-bank", context);
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto first_uid = original.registerLT(LazyTensor(base).canonicalize_constant_shape(), "NPU");
    const auto second_uid =
        original.registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})).canonicalize_constant_shape(), "NPU");
    original.evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);

    std::stringstream serialized;
    auto stream = ov::npuw::orc::Stream::writer(serialized);
    ASSERT_TRUE(original.serialize_native_format(stream));
    auto restored_context = std::make_shared<ov::weight_sharing::Context>();
    Bank restored(m_core, "", "restored-native-context", restored_context);
    ov::npuw::s11n::read(serialized, restored);

    EXPECT_EQ(restored_context->m_runtime_sources.size(), 3u);
    EXPECT_EQ(restored.get(first_uid, "NPU").get_shape(), (ov::Shape{4, 8}));
    EXPECT_EQ(restored.get(second_uid, "NPU").get_shape(), (ov::Shape{2, 16}));
    const auto expected = make_bytes(ov::Shape{4, 8});
    EXPECT_EQ(std::memcmp(restored.get(first_uid, "NPU").data(), expected.data(), expected.size()), 0);
    EXPECT_EQ(std::memcmp(restored.get(second_uid, "NPU").data(), expected.data(), expected.size()), 0);
}

TEST_F(WeightsBankAliasTest, FullBankRejectsInvalidViewOwnerAndShape) {
    for (const bool invalid_owner : {true, false}) {
        std::stringstream serialized;
        auto stream = ov::npuw::orc::Stream::writer(serialized);
        const std::size_t marker = std::numeric_limits<std::size_t>::max();
        const std::uint16_t version = 1;
        const std::size_t bank_size = 1;
        const std::size_t storage_size = 2;
        const std::string device = "NPU";
        const int64_t first_uid = 0;
        const int64_t second_uid = 1;
        const bool owner_is_view = false;
        const bool is_view = true;
        const int64_t owner_uid = invalid_owner ? 2 : 0;
        const ov::Shape bad_shape{31};
        auto owner = ov::Tensor(ov::element::u8, ov::Shape{32});
        stream & marker & version & bank_size & device & storage_size & first_uid & owner_is_view;
        ov::npuw::orc::transfer_tensor(stream, owner);
        stream & second_uid & is_view & owner_uid & bad_shape;
        Bank restored(m_core, "", "invalid_view_bank");
        EXPECT_THROW(ov::npuw::s11n::read(serialized, restored), ov::Exception);
    }
}

TEST_F(WeightsBankAliasTest, SeparateBuffersAreAllocatedSeparately) {
    // Equal shape and contents, but not the same buffer: nothing to share
    const auto first_uid = m_bank->registerLT(LazyTensor(make_u8_const(ov::Shape{4, 8})), "NPU");
    const auto second_uid = m_bank->registerLT(LazyTensor(make_u8_const(ov::Shape{4, 8})), "NPU");
    ASSERT_NE(first_uid, second_uid);

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
}

TEST_F(WeightsBankAliasTest, SameAddressWithAnotherTypeOrSizeIsAllocatedSeparately) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(buffer->data(), 7, 32);
    const auto u8_full = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32}, buffer);
    const auto i8_full = std::make_shared<ov::op::v0::Constant>(ov::element::i8, ov::Shape{32}, buffer);
    // A Constant needs a buffer of its exact size: wrap the first half of the same memory
    auto half = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(buffer->data(), 16, buffer);
    const auto u8_half = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{16}, half);
    ASSERT_EQ(LazyTensor(u8_full).const_data_ptr(), LazyTensor(i8_full).const_data_ptr());
    ASSERT_EQ(LazyTensor(u8_full).const_data_ptr(), LazyTensor(u8_half).const_data_ptr());

    const auto u8_uid = m_bank->registerLT(LazyTensor(u8_full), "NPU");
    const auto i8_uid = m_bank->registerLT(LazyTensor(i8_full), "NPU");
    const auto half_uid = m_bank->registerLT(LazyTensor(u8_half), "NPU");

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 3u);
    EXPECT_EQ(m_bank->get(i8_uid, "NPU").get_element_type(), ov::element::i8);
    EXPECT_EQ(m_bank->get(half_uid, "NPU").get_byte_size(), 16u);
    EXPECT_NE(m_bank->get(u8_uid, "NPU").data(), m_bank->get(i8_uid, "NPU").data());
    EXPECT_NE(m_bank->get(u8_uid, "NPU").data(), m_bank->get(half_uid, "NPU").data());
}

TEST_F(WeightsBankAliasTest, SameAddressWithMultipleLayoutsSharesEachLayoutInOnePass) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(buffer->data(), 7, 32);
    const auto u8_full = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32}, buffer);
    const auto i8_full = std::make_shared<ov::op::v0::Constant>(ov::element::i8, ov::Shape{4, 8}, buffer);
    auto half = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(buffer->data(), 16, buffer);
    const auto u8_half = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{16}, half);
    const auto u8_uid = m_bank->registerLT(LazyTensor(u8_full), "NPU");
    const auto i8_uid = m_bank->registerLT(LazyTensor(i8_full), "NPU");
    const auto half_uid = m_bank->registerLT(LazyTensor(u8_half), "NPU");
    const auto i8_view_uid = m_bank->registerLT(LazyTensor(reshape_const(i8_full, ov::Shape{2, 16})), "NPU");
    const auto half_view_uid = m_bank->registerLT(LazyTensor(reshape_const(u8_half, ov::Shape{4, 4})), "NPU");

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 3u);
    EXPECT_NE(m_bank->get(u8_uid, "NPU").data(), m_bank->get(i8_uid, "NPU").data());
    EXPECT_NE(m_bank->get(u8_uid, "NPU").data(), m_bank->get(half_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(i8_uid, "NPU").data(), m_bank->get(i8_view_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(half_uid, "NPU").data(), m_bank->get(half_view_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(i8_view_uid, "NPU").get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(m_bank->get(half_view_uid, "NPU").get_shape(), (ov::Shape{4, 4}));
}

TEST_F(WeightsBankAliasTest, SameAddressWithMultipleLayoutsSharesEachLayoutAcrossPasses) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(buffer->data(), 7, 32);
    const auto u8_full = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32}, buffer);
    const auto i8_full = std::make_shared<ov::op::v0::Constant>(ov::element::i8, ov::Shape{4, 8}, buffer);
    auto half = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(buffer->data(), 16, buffer);
    const auto u8_half = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{16}, half);
    const auto u8_uid = m_bank->registerLT(LazyTensor(u8_full), "NPU");
    const auto i8_uid = m_bank->registerLT(LazyTensor(i8_full), "NPU");
    const auto half_uid = m_bank->registerLT(LazyTensor(u8_half), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 3u);

    const auto u8_view_uid = m_bank->registerLT(LazyTensor(reshape_const(u8_full, ov::Shape{2, 16})), "NPU");
    const auto i8_view_uid = m_bank->registerLT(LazyTensor(reshape_const(i8_full, ov::Shape{2, 16})), "NPU");
    const auto half_view_uid = m_bank->registerLT(LazyTensor(reshape_const(u8_half, ov::Shape{4, 4})), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 3u);
    EXPECT_EQ(m_bank->get(u8_uid, "NPU").data(), m_bank->get(u8_view_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(i8_uid, "NPU").data(), m_bank->get(i8_view_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(half_uid, "NPU").data(), m_bank->get(half_view_uid, "NPU").data());
}

TEST_F(WeightsBankAliasTest, PackedAndByteLayoutsShareOnlyWithinTheirOwnType) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(buffer->data(), 0x42, 32);
    const auto u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32}, buffer);
    const auto u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{64}, buffer);
    const auto u8_uid = m_bank->registerLT(LazyTensor(u8), "NPU");
    const auto u4_uid = m_bank->registerLT(LazyTensor(u4), "NPU");
    const auto u4_view_uid = m_bank->registerLT(LazyTensor(reshape_const(u4, ov::Shape{8, 8})), "NPU");

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(u8_uid, "NPU").data(), m_bank->get(u4_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(u4_uid, "NPU").data(), m_bank->get(u4_view_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(u4_view_uid, "NPU").get_element_type(), ov::element::u4);
    EXPECT_EQ(m_bank->get(u4_view_uid, "NPU").get_byte_size(), 32u);
}

TEST_F(WeightsBankAliasTest, ReplacingStaleOwnerPreservesOtherLayouts) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(buffer->data(), 7, 32);
    const auto u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32}, buffer);
    const auto i8 = std::make_shared<ov::op::v0::Constant>(ov::element::i8, ov::Shape{32}, buffer);
    const auto old_u8 = m_bank->registerLT(LazyTensor(u8), "NPU");
    const auto old_i8 = m_bank->registerLT(LazyTensor(i8), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 2u);

    std::memset(buffer->data(), 42, 32);
    const auto new_i8 = m_bank->registerLT(LazyTensor(reshape_const(i8, ov::Shape{4, 8})), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 3u);
    const auto new_u8 = m_bank->registerLT(LazyTensor(reshape_const(u8, ov::Shape{4, 8})), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 4u);

    const auto i8_view = m_bank->registerLT(LazyTensor(reshape_const(i8, ov::Shape{2, 16})), "NPU");
    const auto u8_view = m_bank->registerLT(LazyTensor(reshape_const(u8, ov::Shape{2, 16})), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 4u);
    EXPECT_NE(m_bank->get(old_u8, "NPU").data(), m_bank->get(new_u8, "NPU").data());
    EXPECT_NE(m_bank->get(old_i8, "NPU").data(), m_bank->get(new_i8, "NPU").data());
    EXPECT_EQ(m_bank->get(i8_view, "NPU").data(), m_bank->get(new_i8, "NPU").data());
    EXPECT_EQ(m_bank->get(u8_view, "NPU").data(), m_bank->get(new_u8, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(u8_view, "NPU").data())[0], 42);
}

TEST_F(WeightsBankAliasTest, ViewKeepsItsOwnerAliveAfterBankIsDestroyed) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto base_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto view_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})), "NPU");
    m_bank->evaluate_and_allocate();

    auto owner = m_bank->get(base_uid, "NPU");
    auto view = m_bank->get(view_uid, "NPU");
    std::weak_ptr<ov::ITensor> owner_impl = ov::get_tensor_impl(owner)._ptr;
    owner = ov::Tensor();
    m_bank.reset();
    EXPECT_FALSE(owner_impl.expired());
    EXPECT_EQ(static_cast<const uint8_t*>(view.data())[0], 1);
    view = ov::Tensor();
    EXPECT_TRUE(owner_impl.expired());
}

TEST_F(WeightsBankAliasTest, TransformedTensorsAreNotAliasedToTheirSource) {
    const auto base =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2, 4}, std::vector<float>(8, 1.0f));

    const auto plain_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto converted_uid = m_bank->registerLT(LazyTensor(base).convert(ov::element::f16), "NPU");
    ASSERT_NE(plain_uid, converted_uid);

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(m_bank->get(plain_uid, "NPU").get_element_type(), ov::element::f32);
    EXPECT_EQ(m_bank->get(converted_uid, "NPU").get_element_type(), ov::element::f16);
}

TEST_F(WeightsBankAliasTest, ViewsRegisteredInALaterPassShareTheEarlierAllocation) {
    // Prefill and kvcache models are finalized in separate passes on one bank
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto expected = make_bytes(ov::Shape{4, 8});
    const auto base_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);

    const auto view_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    auto view_tensor = m_bank->get(view_uid, "NPU");
    EXPECT_EQ(view_tensor.data(), m_bank->get(base_uid, "NPU").data());
    EXPECT_EQ(view_tensor.get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(std::memcmp(view_tensor.data(), expected.data(), expected.size()), 0);
}

TEST_F(WeightsBankAliasTest, StaleEarlierOwnerIsNotReusedWhenTheSourceAddressHoldsOtherData) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto base_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);

    // Same address, type and size, new contents: what a freed and reallocated source buffer looks like
    auto* raw = static_cast<uint8_t*>(const_cast<void*>(base->get_data_ptr()));
    std::fill(raw, raw + 32, uint8_t{0xAB});
    const auto view_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    auto view_tensor = m_bank->get(view_uid, "NPU");
    EXPECT_NE(view_tensor.data(), m_bank->get(base_uid, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(view_tensor.data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, SameShapeWithReusedSourceAddressDoesNotReuseStaleWeights) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto old_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);

    auto* raw = static_cast<uint8_t*>(const_cast<void*>(base->get_data_ptr()));
    std::fill(raw, raw + 32, uint8_t{0xAB});
    const auto new_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{4, 8})), "NPU");
    ASSERT_NE(old_uid, new_uid);
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(old_uid, "NPU").data(), m_bank->get(new_uid, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(old_uid, "NPU").data())[0], 1);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(new_uid, "NPU").data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, BankRecoversWhenTheFirstAllocationThrows) {
    const auto base = make_u8_const(ov::Shape{4, 8});
    const auto expected = make_bytes(ov::Shape{4, 8});
    const auto base_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto view_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 16})), "NPU");

    m_context->fail_next_allocations(1);
    EXPECT_THROW(m_bank->evaluate_and_allocate(), ov::Exception);
    EXPECT_EQ(m_context->host_allocations(), 0u);

    // The owner must be allocated on retry, not mistaken for a view of itself
    ASSERT_NO_THROW(m_bank->evaluate_and_allocate());

    EXPECT_EQ(m_context->host_allocations(), 1u);
    auto base_tensor = m_bank->get(base_uid, "NPU");
    auto view_tensor = m_bank->get(view_uid, "NPU");
    EXPECT_EQ(view_tensor.data(), base_tensor.data());
    EXPECT_EQ(view_tensor.get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(std::memcmp(base_tensor.data(), expected.data(), expected.size()), 0);
}
