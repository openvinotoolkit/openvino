// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights_bank.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fake_npu_remote_context.hpp"
#include "lazy_tensor.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "serialization.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "weight_sharing_context_adapter.hpp"

namespace {

using ov::npuw::weights::TransformationWeightContextIDMapper;
using UID_Type = TransformationWeightContextIDMapper::UID_Type;
using ov::test::npuw::FakeNpuRemoteContext;
using ov::test::npuw::tensor_data_ptr;

class TestBank : public ov::npuw::weights::Bank {
public:
    using Bank::Bank;

    const TransformationWeightContextIDMapper& get_ids_mapper() const {
        return ids_mapper;
    }
};

std::vector<float> read_f32(const ov::Tensor& tensor) {
    ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(host);
    return {host.data<float>(), host.data<float>() + host.get_size()};
}

// Holds 1, 2, 3, ...
std::shared_ptr<ov::op::v0::Constant> make_f32_constant(const ov::Shape& shape) {
    std::vector<float> values(ov::shape_size(shape));
    std::iota(values.begin(), values.end(), 1.0f);
    return std::make_shared<ov::op::v0::Constant>(ov::element::f32, shape, values);
}

void expect_runtime_weight_sources(const TestBank& bank_instance,
                                   const std::set<UID_Type>& uids,
                                   const ov::weight_sharing::WeightSourceRegistry& sources,
                                   const std::string& device) {
    for (const auto uid : uids) {
        const auto context_ids = bank_instance.get_ids_mapper().get_ov_context_ids(uid);
        ASSERT_TRUE(context_ids.has_value());
        const auto source_it = sources.find(context_ids->first);
        ASSERT_NE(source_it, sources.end());
        const auto& source = source_it->second;
        EXPECT_EQ(source.m_device, device);
        EXPECT_FALSE(source.m_weights.expired());
    }
}

void expect_weight_sources_equal(const ov::weight_sharing::WeightSourceRegistry& expected,
                                 const ov::weight_sharing::WeightSourceRegistry& actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (const auto& [source_id, expected_source] : expected) {
        const auto actual_source_it = actual.find(source_id);
        ASSERT_NE(actual_source_it, actual.end());
        const auto& actual_source = actual_source_it->second;
        EXPECT_EQ(expected_source.m_device, actual_source.m_device);

        const auto expected_weights = expected_source.m_weights.lock();
        const auto actual_weights = actual_source.m_weights.lock();
        ASSERT_EQ(static_cast<bool>(expected_weights), static_cast<bool>(actual_weights));
        if (!expected_weights) {
            continue;
        }
        ASSERT_EQ(expected_weights->size(), actual_weights->size());
        EXPECT_EQ(std::memcmp(expected_weights->data(), actual_weights->data(), expected_weights->size()), 0);
    }
}

void expect_weight_sharing_contexts_equal(const ov::weight_sharing::Context& expected,
                                          const ov::weight_sharing::Context& actual) {
    ASSERT_EQ(expected.m_weight_registry.size(), actual.m_weight_registry.size());
    for (const auto& [source_id, expected_constants] : expected.m_weight_registry) {
        const auto actual_constants_it = actual.m_weight_registry.find(source_id);
        ASSERT_NE(actual_constants_it, actual.m_weight_registry.end());
        const auto& actual_constants = actual_constants_it->second;
        ASSERT_EQ(expected_constants.size(), actual_constants.size());
        for (const auto& [constant_id, expected_metadata] : expected_constants) {
            const auto actual_metadata_it = actual_constants.find(constant_id);
            ASSERT_NE(actual_metadata_it, actual_constants.end());
            const auto& actual_metadata = actual_metadata_it->second;
            EXPECT_EQ(expected_metadata.m_offset, actual_metadata.m_offset);
            EXPECT_EQ(expected_metadata.m_size, actual_metadata.m_size);
            EXPECT_EQ(expected_metadata.m_type, actual_metadata.m_type);
        }
    }

    expect_weight_sources_equal(expected.m_cache_sources, actual.m_cache_sources);
    expect_weight_sources_equal(expected.m_runtime_sources, actual.m_runtime_sources);
}

class WeightsBankTest : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        m_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
        m_remote_context = std::make_shared<FakeNpuRemoteContext>();
        ON_CALL(*m_core, get_default_context(testing::_))
            .WillByDefault(testing::Return(ov::SoPtr<ov::IRemoteContext>{m_remote_context, nullptr}));
    }

    std::shared_ptr<testing::NiceMock<ov::MockICore>> m_core;
    std::shared_ptr<FakeNpuRemoteContext> m_remote_context;
};

}  // namespace

TEST(TransformationWeightContextIDMapperTest, RegistersUIDsInBothDirections) {
    TransformationWeightContextIDMapper mapper;
    for (const UID_Type uid : {UID_Type{0}, UID_Type{42}, std::numeric_limits<UID_Type>::max()}) {
        const auto expected =
            std::make_pair(static_cast<ov::weight_sharing::DataID>(uid) + 1, ov::weight_sharing::DataID{0});
        EXPECT_EQ(mapper.set_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.set_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.get_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.get_transformation_uid(expected), uid);
    }
}

TEST(TransformationWeightContextIDMapperTest, GetsOrCreatesContextIDs) {
    TransformationWeightContextIDMapper mapper;
    for (const UID_Type uid : {UID_Type{0}, UID_Type{42}, std::numeric_limits<UID_Type>::max()}) {
        const auto expected =
            std::make_pair(static_cast<ov::weight_sharing::DataID>(uid) + 1, ov::weight_sharing::DataID{0});
        EXPECT_EQ(mapper.get_or_create_ov_context_ids(uid), std::make_tuple(false, expected));
        EXPECT_EQ(mapper.get_or_create_ov_context_ids(uid), std::make_tuple(true, expected));
        EXPECT_EQ(mapper.get_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.get_transformation_uid(expected), uid);
    }
    EXPECT_THROW(mapper.get_or_create_ov_context_ids(-1), ov::Exception);
    EXPECT_FALSE(mapper.get_ov_context_ids(-1).has_value());
    EXPECT_TRUE(std::get<0>(mapper.get_or_create_ov_context_ids(42)));
}

TEST(TransformationWeightContextIDMapperTest, RegistersContextIDsInBothDirections) {
    TransformationWeightContextIDMapper mapper;
    const TransformationWeightContextIDMapper::WSContextIDs context_ids{43, 7};
    EXPECT_EQ(mapper.set_transformation_uid(context_ids), 42);
    EXPECT_EQ(mapper.set_transformation_uid(context_ids), 42);
    EXPECT_EQ(mapper.get_transformation_uid(context_ids), 42);
    EXPECT_EQ(mapper.get_ov_context_ids(42), context_ids);
    EXPECT_EQ(mapper.get_or_create_ov_context_ids(42), std::make_tuple(true, context_ids));
    EXPECT_THROW(mapper.set_ov_context_ids(42), ov::Exception);
    EXPECT_EQ(mapper.get_ov_context_ids(42), context_ids);
    EXPECT_THROW(mapper.get_transformation_uid({43, 0}), std::out_of_range);
}

TEST(TransformationWeightContextIDMapperTest, RejectsUnknownIDsAndInvalidConversions) {
    TransformationWeightContextIDMapper mapper;
    EXPECT_FALSE(mapper.get_ov_context_ids(42).has_value());
    EXPECT_THROW(mapper.get_transformation_uid({43, 0}), std::out_of_range);
    EXPECT_THROW(mapper.set_ov_context_ids(-1), ov::Exception);
    EXPECT_THROW(mapper.set_transformation_uid({0, 0}), ov::Exception);
    EXPECT_THROW(mapper.set_transformation_uid({std::numeric_limits<ov::weight_sharing::DataID>::max(), 0}),
                 ov::Exception);
    EXPECT_FALSE(mapper.get_ov_context_ids(42).has_value());
}

TEST(WeightSharingContextAccessorTest, HasNoTransformationBufferWithoutContext) {
    ov::npuw::weights::WeightSharingContextAccessor accessor(nullptr);
    EXPECT_FALSE(accessor.has_transformation_buffer(42));
}

TEST(WeightSharingContextAccessorTest, HasNoTransformationBufferWithoutMapping) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    ov::npuw::weights::WeightSharingContextAccessor accessor(context);
    EXPECT_FALSE(accessor.has_transformation_buffer(42));
    EXPECT_TRUE(context->m_runtime_sources.empty());
}

TEST_P(WeightsBankTest, EvaluationUpdatesRuntimeWeightSources) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "first-bank", shared_context);

    std::vector<std::shared_ptr<ov::op::v0::Constant>> constants;
    constants.push_back(
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.0f, 2.0f}));
    constants.push_back(
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{3.0f, 4.0f}));
    // Collect LazyTensor UIDs:
    // either a shared "constant" or a shared "transformation" of such constants.
    // At this point, NPUW doesn't discern shared "constant" and shared "transformation" of constants.
    // Let's interpret it as "shared transformation"(LazyTensor) as the broader concept.
    std::set<UID_Type> uids;
    for (const auto& constant : constants) {
        uids.insert(bank_instance.registerLT(LazyTensor(constant), device));
    }

    // Evaluate and allocate memory for the "shared transformation" and register it in ov::weight_sharing::Context.
    // The memory for the "shared transformation" is allocated and registered in the shared context
    // under the context IDs associated with its UID by the bank's mapper.
    auto statBeforeEvaluate = this->m_remote_context->get_statistics_snapshot();
    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: Each registered UID must have a runtime source under its mapped source ID.
    ASSERT_EQ(shared_context->m_runtime_sources.size(), uids.size());
    const auto sources_after_first_evaluate = shared_context->m_runtime_sources;
    ASSERT_NO_FATAL_FAILURE(expect_runtime_weight_sources(bank_instance, uids, sources_after_first_evaluate, device));
    auto statAfterFirstEvaluate = this->m_remote_context->get_statistics_snapshot();
    if (device != "CPU") {
        // The number of imported remote tensors must stay the same as the implementation falls back to host tensors.
        // That may be improved in later implementations to achieve the purpose of weight sharing across devices.
        // See CVS-199076, and CVS-189489
        ASSERT_EQ(statAfterFirstEvaluate.imported_remote_tensors, statBeforeEvaluate.imported_remote_tensors);
        // The number of created host tensors must increase by the number of registered UIDs after the first
        // evaluation.
        ASSERT_EQ(statAfterFirstEvaluate.created_host_tensors - statBeforeEvaluate.created_host_tensors, uids.size());
    }

    // Add one more "shared transformation" (aka constant) to the bank
    constants.push_back(
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{5.0f, 6.0f}));
    for (const auto& constant : constants) {
        uids.insert(bank_instance.registerLT(LazyTensor(constant), device));
    }
    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: Double registration of the same "shared transformation" in ov::weight_sharing::Context
    // is forbidden as well as the double registration in NPUW Bank.
    ASSERT_EQ(shared_context->m_runtime_sources.size(), uids.size());
    const auto sources_after_second_evaluate = shared_context->m_runtime_sources;
    ASSERT_NO_FATAL_FAILURE(expect_runtime_weight_sources(bank_instance, uids, sources_after_second_evaluate, device));
    auto statAfterSecondEvaluate = this->m_remote_context->get_statistics_snapshot();
    if (device != "CPU") {
        // The number of imported remote tensors must stay the same as the implementation falls back to host tensors.
        // That may be improved in later implementations to achieve the purpose of weight sharing across devices.
        // See CVS-199076, and CVS-189489
        ASSERT_EQ(statAfterSecondEvaluate.imported_remote_tensors, statBeforeEvaluate.imported_remote_tensors);
        // The number of created host tensors must increase by the number of registered UIDs after the first
        // evaluation.
        ASSERT_EQ(statAfterSecondEvaluate.created_host_tensors - statBeforeEvaluate.created_host_tensors, uids.size());
    }
}

TEST_P(WeightsBankTest, EvaluationFallsBackWithoutWeightSharingContext) {
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto constant =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{5.0f, 6.0f});
    Bank bank(m_core, device, "bank-without-context");
    const auto uid = bank.registerLT(LazyTensor(constant), device);

    EXPECT_NO_THROW(bank.evaluate_and_allocate());
    const auto values = read_f32(bank.get(uid, device));
    EXPECT_EQ(values[0], 5.0f);
    EXPECT_EQ(values[1], 6.0f);
}

TEST_P(WeightsBankTest, WeightSharingAndLegacyFormatsMatchAndRoundtrip) {
    using ov::npuw::s11n::read;
    using ov::npuw::s11n::write;
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto first = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.0f, 2.0f});
    auto second =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{3.0f, 4.0f});

    Bank original(m_core, device, "original-bank");
    auto orig_weight_sharing_context = std::make_shared<ov::weight_sharing::Context>();
    Bank weight_sharing(m_core, device, "weight-sharing-bank", orig_weight_sharing_context);

    const auto original_uid0 = original.registerLT(LazyTensor(first), device);
    const auto original_uid1 = original.registerLT(LazyTensor(second), device);
    const auto weight_sharing_uid0 = weight_sharing.registerLT(LazyTensor(first), device);
    const auto weight_sharing_uid1 = weight_sharing.registerLT(LazyTensor(second), device);
    ASSERT_EQ(original_uid0, weight_sharing_uid0);
    ASSERT_EQ(original_uid1, weight_sharing_uid1);

    original.evaluate_and_allocate();
    weight_sharing.evaluate_and_allocate();

    std::stringstream stream_orig;
    std::stringstream stream_ov_ws;
    write(stream_orig, original);
    write(stream_ov_ws, weight_sharing);
    ASSERT_EQ(stream_orig.str(), stream_ov_ws.str());

    Bank restored_original_from_ov_ws(m_core, device, "restored-ov-ws");
    read(stream_ov_ws, restored_original_from_ov_ws);

    auto restored_weight_sharing_context = std::make_shared<ov::weight_sharing::Context>();
    Bank restored_weight_sharing_from_orig(m_core, device, "restored-orig", restored_weight_sharing_context);
    read(stream_orig, restored_weight_sharing_from_orig);
    expect_weight_sharing_contexts_equal(*orig_weight_sharing_context, *restored_weight_sharing_context);

    const auto expect_banks_equal = [&](Bank& expected, Bank& actual) {
        EXPECT_EQ(read_f32(expected.get(original_uid0, device)), read_f32(actual.get(original_uid0, device)));
        EXPECT_EQ(read_f32(expected.get(original_uid1, device)), read_f32(actual.get(original_uid1, device)));
    };
    expect_banks_equal(restored_original_from_ov_ws, restored_weight_sharing_from_orig);
    expect_banks_equal(original, restored_weight_sharing_from_orig);
    expect_banks_equal(weight_sharing, restored_original_from_ov_ws);
}

// Off-device (offline compile) weights stay in host memory under an in-memory key and reach the blob as the
// un-indexed "NPU" bank, in both the legacy and the weight-sharing serializer. NPUW_WEIGHTS_BANK_ALLOC (the
// parameter) must not capture them.
TEST_P(WeightsBankTest, OffDeviceWeightsAreWrittenAsNpuInBothFormats) {
    using ov::npuw::s11n::read;
    using ov::npuw::s11n::write;
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::kOffDeviceBank;
    using ov::npuw::weights::LazyTensor;

    const auto& alloc_device = GetParam();
    auto first = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.0f, 2.0f});
    auto second =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{3.0f, 4.0f});

    auto context = std::make_shared<ov::weight_sharing::Context>();
    TestBank legacy(m_core, alloc_device, "legacy-offline");
    TestBank shared(m_core, alloc_device, "shared-offline", context);

    EXPECT_CALL(*m_core, get_default_context(testing::_)).Times(0);  // no remote context for host memory
    std::set<UID_Type> uids;
    for (const auto& constant : {first, second}) {
        const auto uid = legacy.registerLT(LazyTensor(constant), kOffDeviceBank);
        ASSERT_EQ(uid, shared.registerLT(LazyTensor(constant), kOffDeviceBank));
        uids.insert(uid);
    }
    legacy.evaluate_and_allocate();
    shared.evaluate_and_allocate();
    testing::Mock::VerifyAndClearExpectations(m_core.get());

    for (const auto uid : uids) {
        EXPECT_FALSE(legacy.is_remote(uid));
        EXPECT_FALSE(shared.is_remote(uid));
    }
    // the shared weight sources carry the wire key ("NPU"), not "CPU" and not the alloc override
    ASSERT_NO_FATAL_FAILURE(expect_runtime_weight_sources(shared, uids, context->m_runtime_sources, "NPU"));

    std::stringstream legacy_stream;
    std::stringstream shared_stream;
    write(legacy_stream, legacy);
    write(shared_stream, shared);
    ASSERT_EQ(legacy_stream.str(), shared_stream.str());  // both serializers agree
    EXPECT_EQ(std::string::npos, shared_stream.str().find("OFF_DEVICE"));
    EXPECT_NE(std::string::npos, shared_stream.str().find("NPU"));

    // Any reader resolves the un-indexed "NPU" bank for NPU.<n>, never for CPU
    Bank restored(m_core, "", "restored");
    auto restored_context = std::make_shared<ov::weight_sharing::Context>();
    Bank restored_shared(m_core, "", "restored-shared", restored_context);
    std::stringstream for_restored(shared_stream.str());
    std::stringstream for_restored_shared(shared_stream.str());
    read(for_restored, restored);
    read(for_restored_shared, restored_shared);
    for (const auto uid : uids) {
        for (const std::string dev : {"NPU", "NPU.0", "NPU.5010"}) {
            const auto expected = read_f32(legacy.get(uid, kOffDeviceBank));
            EXPECT_EQ(expected, read_f32(restored.get(uid, dev)));
            EXPECT_EQ(expected, read_f32(restored_shared.get(uid, dev)));
        }
        EXPECT_ANY_THROW(restored.get(uid, "CPU"));
        EXPECT_ANY_THROW(restored_shared.get(uid, "CPU"));
    }
}

// A Reshape is never allocated: it views the allocation of its source, which the bank registers on its own
// (here, before the source is registered explicitly).
TEST_P(WeightsBankTest, ReshapeViewsItsSourceAllocation) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank(m_core, device, "reshape-bank", context);
    auto constant = make_f32_constant({2, 4});

    const auto before = m_remote_context->get_statistics_snapshot();
    const auto view_uid = bank.registerLT(LazyTensor(constant).reshape({4, 2}), device);
    const auto source_uid = bank.registerLT(LazyTensor(constant), device);
    ASSERT_NE(view_uid, source_uid);
    bank.evaluate_and_allocate();

    const auto source = bank.get(source_uid, device);
    const auto view = bank.get(view_uid, device);
    EXPECT_EQ(view.get_shape(), (ov::Shape{4, 2}));
    EXPECT_EQ(tensor_data_ptr(view), tensor_data_ptr(source));
    EXPECT_EQ(read_f32(view), read_f32(source));
    EXPECT_EQ(bank.is_remote(view_uid), bank.is_remote(source_uid));
    EXPECT_EQ(context->m_runtime_sources.size(), 1u);
    if (device != "CPU") {
        EXPECT_EQ(m_remote_context->get_statistics_snapshot().created_host_tensors - before.created_host_tensors, 1u);
    }
}

// Sharing does not depend on the registration order, nor on evaluating the two in different passes.
TEST_P(WeightsBankTest, ReshapeSharesWithSourceAcrossEvaluationPasses) {
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    for (const bool view_first : {false, true}) {
        SCOPED_TRACE(view_first ? "view first" : "source first");
        Bank bank(m_core, device, "two-pass-bank");
        auto constant = make_f32_constant({2, 4});
        const auto register_source = [&] {
            return bank.registerLT(LazyTensor(constant), device);
        };
        const auto register_view = [&] {
            return bank.registerLT(LazyTensor(constant).reshape({8}), device);
        };

        const auto before = m_remote_context->get_statistics_snapshot();
        const auto first = view_first ? register_view() : register_source();
        bank.evaluate_and_allocate();
        const auto second = view_first ? register_source() : register_view();
        bank.evaluate_and_allocate();

        EXPECT_EQ(tensor_data_ptr(bank.get(first, device)), tensor_data_ptr(bank.get(second, device)));
        if (device != "CPU") {
            EXPECT_EQ(m_remote_context->get_statistics_snapshot().created_host_tensors - before.created_host_tensors,
                      1u);
        }
    }
}

// The same LazyTensor object may be registered both on its own and as the source of a Reshape: the bank must
// not detach it before it is evaluated.
TEST_P(WeightsBankTest, ReshapeOfARegisteredObjectKeepsItAttached) {
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    for (const bool view_first : {false, true}) {
        SCOPED_TRACE(view_first ? "view first" : "source first");
        Bank bank(m_core, device, "same-object-bank");
        const LazyTensor source(make_f32_constant({2, 4}));
        const auto view = source.reshape({4, 2});

        const auto first = bank.registerLT(view_first ? view : source, device);
        const auto second = bank.registerLT(view_first ? source : view, device);
        ASSERT_NO_THROW(bank.evaluate_and_allocate());

        EXPECT_EQ(read_f32(bank.get(first, device)), (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}));
        EXPECT_EQ(tensor_data_ptr(bank.get(first, device)), tensor_data_ptr(bank.get(second, device)));
    }
}

// What the MoE fusion produces: a Constant re-created over the original buffer with another shape, tagged with the
// original shape. It shares the allocation with the original Constant.
TEST_P(WeightsBankTest, TaggedReshapedConstantSharesWithOriginal) {
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto original = make_f32_constant({2, 4});
    auto reshaped = std::make_shared<ov::op::v0::Constant>(*original, ov::Shape{8});
    reshaped->get_rt_info()[ov::npuw::weights::kOriginalShapeRtInfo] = original->get_shape();

    Bank bank(m_core, device, "tagged-bank");
    const auto before = m_remote_context->get_statistics_snapshot();
    const auto original_uid = bank.registerLT(LazyTensor(original), device);
    const auto reshaped_uid = bank.registerLT(LazyTensor(reshaped), device);
    bank.evaluate_and_allocate();

    EXPECT_EQ(bank.get(reshaped_uid, device).get_shape(), (ov::Shape{8}));
    EXPECT_EQ(tensor_data_ptr(bank.get(original_uid, device)), tensor_data_ptr(bank.get(reshaped_uid, device)));
    if (device != "CPU") {
        EXPECT_EQ(m_remote_context->get_statistics_snapshot().created_host_tensors - before.created_host_tensors, 1u);
    }
}

// Views are not written as tensors: both serializers write the same table, and every reader restores the views
// over the restored source.
TEST_P(WeightsBankTest, ViewsSurviveBankRoundtripInBothFormats) {
    using ov::npuw::s11n::read;
    using ov::npuw::s11n::write;
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto constant = make_f32_constant({2, 4});
    Bank legacy(m_core, device, "legacy-views");
    Bank shared(m_core, device, "shared-views", std::make_shared<ov::weight_sharing::Context>());
    UID_Type source_uid = -1;
    UID_Type view_uid = -1;
    for (Bank* bank : {&legacy, &shared}) {
        source_uid = bank->registerLT(LazyTensor(constant), device);
        view_uid = bank->registerLT(LazyTensor(constant).reshape({4, 2}), device);
        bank->evaluate_and_allocate();
    }

    std::stringstream legacy_stream;
    std::stringstream shared_stream;
    write(legacy_stream, legacy);
    write(shared_stream, shared);
    ASSERT_EQ(legacy_stream.str(), shared_stream.str());

    for (const bool with_context : {false, true}) {
        SCOPED_TRACE(with_context ? "weight sharing reader" : "legacy reader");
        Bank restored(m_core,
                      device,
                      "restored-views",
                      with_context ? std::make_shared<ov::weight_sharing::Context>() : nullptr);
        std::stringstream input(shared_stream.str());
        read(input, restored);

        const auto view = restored.get(view_uid, device);
        EXPECT_EQ(view.get_shape(), (ov::Shape{4, 2}));
        EXPECT_EQ(tensor_data_ptr(view), tensor_data_ptr(restored.get(source_uid, device)));
        EXPECT_EQ(read_f32(view), read_f32(legacy.get(view_uid, device)));
    }
}

INSTANTIATE_TEST_SUITE_P(Devices,
                         WeightsBankTest,
                         ::testing::Values("CPU", "NPU"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });

// A bank keeps the first allocation of every weight, so models that disagree on NPUW_WEIGHTS_BANK_NONCOHERENT
// get a warning (either compile order) and the first policy is kept; models that agree share silently.
TEST(WeightsBankNoncoherentPolicyTest, ConflictingPolicyWarnsAndKeepsFirst) {
    for (const bool first : {true, false}) {
        SCOPED_TRACE(first ? "YES then NO" : "NO then YES");
        ov::npuw::weights::Bank bank(nullptr, "", "shared");
        EXPECT_NO_THROW(bank.claim_noncoherent_policy(first));
        EXPECT_NO_THROW(bank.claim_noncoherent_policy(first));   // same value: sharing is fine
        EXPECT_NO_THROW(bank.claim_noncoherent_policy(!first));  // only a warning
        EXPECT_NO_THROW(bank.claim_noncoherent_policy(first));   // the original policy is kept
    }
}

// The view table comes from an untrusted blob: a view of a uid the bank does not hold is rejected.
TEST(WeightsBankViewsTest, RejectsViewOfMissingSource) {
    std::stringstream blob;
    {
        auto stream = ov::npuw::s11n::Stream::writer(blob);
        std::size_t bank_size = 0;  // no tensors
        std::size_t num_views = 1;
        int64_t view_uid = 1;
        int64_t source_uid = 0;
        ov::Shape shape{8};
        stream & bank_size & num_views & view_uid & source_uid & shape;
    }
    ov::npuw::weights::Bank bank(nullptr, "", "malformed-views");
    EXPECT_ANY_THROW(ov::npuw::s11n::read(blob, bank));
}
