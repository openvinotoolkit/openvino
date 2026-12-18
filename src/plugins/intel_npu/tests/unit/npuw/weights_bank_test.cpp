// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights_bank.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fake_npu_remote_context.hpp"
#include "lazy_tensor.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "serialization.hpp"
#include "shared_weights_producer.hpp"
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

// A weights file mapped like the IR frontend does with mmap: the model constants view regions of the mapping.
class MappedWeightsFile {
public:
    explicit MappedWeightsFile(size_t size) {
        const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string name = std::string("npuw_bank_") + test_info->test_suite_name() + "_" + test_info->name() + ".bin";
        std::replace(name.begin(), name.end(), '/', '_');
        m_path = std::filesystem::temp_directory_path() / name;
        {
            std::vector<uint8_t> content(size);
            for (size_t i = 0; i < size; ++i) {
                content[i] = static_cast<uint8_t>(i % 251);
            }
            std::ofstream file(m_path, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(content.data()), static_cast<std::streamsize>(content.size()));
        }
        m_mapped = ov::load_mmap_object(m_path);
        m_weights = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(m_mapped->data(),
                                                                                          m_mapped->size(),
                                                                                          m_mapped);
    }

    ~MappedWeightsFile() {
        m_weights.reset();
        m_mapped.reset();
        std::error_code error;
        std::filesystem::remove(m_path, error);
    }

    // A constant viewing [offset, offset + byte size) of the mapping, as the IR frontend creates it
    std::shared_ptr<ov::op::v0::Constant> make_constant(const ov::Shape& shape, size_t offset) const {
        auto region =
            std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(m_weights->data_as<char>() + offset,
                                                                                   ov::shape_size(shape),
                                                                                   m_weights);
        return std::make_shared<ov::op::v0::Constant>(ov::element::u8, shape, region);
    }

    ov::weight_sharing::DataID get_source_id() const {
        return m_mapped->get_id().value_or(ov::weight_sharing::invalid_source_id);
    }

private:
    std::filesystem::path m_path;
    std::shared_ptr<ov::MappedMemory> m_mapped;
    std::shared_ptr<ov::AlignedBuffer> m_weights;
};

// A mapped model mutated by SHARED_WEIGHTS like LLMCompiledModel does: a page-aligned mapped constant (shared as it
// is), an unaligned mapped constant and a heap constant (both copied into shared sources).
// in_weights_file: the constants have a weightless cache attribute (their offset in the weights file), as the
// constants of a model read from IR.
struct SharedWeightsModel {
    explicit SharedWeightsModel(size_t page_size, bool in_weights_file = true) : file(4 * page_size) {
        // 3D: the Concat transformation (util::concat) works on 3D tensors
        const ov::Shape shape{1, 1, page_size};
        auto aligned = file.make_constant(shape, page_size);
        auto unaligned = file.make_constant(shape, 2 * page_size + 2);
        auto heap = ov::op::v0::Constant::create(ov::element::u8, shape, std::vector<uint8_t>(page_size, 7));
        aligned->set_friendly_name("aligned");
        unaligned->set_friendly_name("unaligned");
        heap->set_friendly_name("heap");
        if (in_weights_file) {
            for (const auto& [constant, offset] : {std::make_pair(aligned, page_size),
                                                   std::make_pair(unaligned, 2 * page_size + 2),
                                                   std::make_pair(heap, size_t{0})}) {
                constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
                    ov::WeightlessCacheAttribute(constant->get_byte_size(), offset, constant->get_element_type());
            }
        }

        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, shape);
        auto add1 = std::make_shared<ov::op::v1::Add>(input, aligned);
        auto add2 = std::make_shared<ov::op::v1::Add>(add1, unaligned);
        auto add3 = std::make_shared<ov::op::v1::Add>(add2, heap);
        model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(add3)},
                                            ov::ParameterVector{input});
        // Expected data of the constants, before the mutation
        for (const auto& constant : {aligned, unaligned, heap}) {
            const auto data = static_cast<const uint8_t*>(constant->get_data_ptr());
            expected_data[constant->get_friendly_name()].assign(data, data + constant->get_byte_size());
        }

        shared_weights =
            ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(model, std::string("NPU,GPU"));
    }

    std::shared_ptr<ov::op::v0::Constant> constant(const std::string& name) const {
        return get_constant(model, name);
    }

    static std::shared_ptr<ov::op::v0::Constant> get_constant(const std::shared_ptr<ov::Model>& model,
                                                              const std::string& name) {
        for (const auto& op : model->get_ops()) {
            if (op->get_friendly_name() == name) {
                return std::dynamic_pointer_cast<ov::op::v0::Constant>(op);
            }
        }
        return nullptr;
    }

    MappedWeightsFile file;
    std::shared_ptr<ov::Model> model;
    std::map<std::string, std::vector<uint8_t>> expected_data;
    ov::intel_npu::transformations::SharedWeightsResult shared_weights;
};

// The source buffer of each shared constant of the model, observed weakly
std::map<std::string, std::weak_ptr<ov::AlignedBuffer>> observe_sources(const SharedWeightsModel& shared) {
    std::map<std::string, std::weak_ptr<ov::AlignedBuffer>> sources;
    for (const auto& name : {"aligned", "unaligned", "heap"}) {
        sources[name] = ov::weight_sharing::Extension::get_constant_source_buffer(*shared.constant(name));
    }
    return sources;
}

const std::vector<std::string> shared_constant_names{"aligned", "unaligned", "heap"};

// Sizes of the maps of a context, to check that it is left unchanged
std::vector<size_t> context_sizes(const ov::weight_sharing::Context& context) {
    size_t registered_constants = 0;
    for (const auto& [source_id, constants] : context.m_weight_registry) {
        registered_constants += constants.size();
    }
    return {context.m_cache_sources.size(), context.m_runtime_sources.size(), registered_constants};
}

std::vector<uint8_t> read_u8(const ov::Tensor& tensor) {
    ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(host);
    return {host.data<uint8_t>(), host.data<uint8_t>() + host.get_size()};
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

TEST(TransformationWeightContextIDMapperTest, SetsExplicitMapping) {
    TransformationWeightContextIDMapper mapper;
    const TransformationWeightContextIDMapper::WSContextIDs shared_weight_ids{777, 4096};

    // REQUIREMENT: a uid can be mapped to the IDs of a shared weight, not derived from the uid
    mapper.set_mapping(5, shared_weight_ids);
    EXPECT_EQ(mapper.get_ov_context_ids(5), shared_weight_ids);
    EXPECT_EQ(mapper.get_transformation_uid(shared_weight_ids), 5);
    EXPECT_EQ(mapper.get_or_create_ov_context_ids(5), std::make_tuple(true, shared_weight_ids));
    EXPECT_NO_THROW(mapper.set_mapping(5, shared_weight_ids));

    // REQUIREMENT: the mapping stays one-to-one
    EXPECT_THROW(mapper.set_mapping(6, shared_weight_ids), ov::Exception);
    EXPECT_FALSE(mapper.get_ov_context_ids(6).has_value());
    EXPECT_THROW(mapper.set_mapping(5, {777, 0}), ov::Exception);
    EXPECT_EQ(mapper.get_ov_context_ids(5), shared_weight_ids);

    EXPECT_THROW(mapper.set_mapping(-1, {778, 0}), ov::Exception);
    EXPECT_THROW(mapper.set_mapping(7, {ov::weight_sharing::invalid_source_id, 4096}), ov::Exception);
    EXPECT_FALSE(mapper.get_ov_context_ids(7).has_value());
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

TEST(SharedWeightLazyTensorTest, SharedConstEvaluatesToViewOverItsSource) {
    using ov::npuw::weights::LazyTensor;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    ASSERT_NE(context, nullptr);

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto constant = shared.constant(name);
        ASSERT_NE(constant, nullptr);
        LazyTensor lt(constant, context);

        // REQUIREMENT: a Const registered in the context is shared and evaluates to a view, no copy
        const auto weight_ctx = lt.get_weight_sharing_ctx();
        ASSERT_NE(weight_ctx, nullptr);
        const auto view = lt.eval();
        EXPECT_EQ(view.data(), constant->get_data_ptr());
        EXPECT_EQ(read_u8(view), shared.expected_data.at(name));
        EXPECT_EQ(lt.eval_meta().shape, constant->get_shape());
        EXPECT_EQ(lt.eval_meta().type, constant->get_element_type());

        // REQUIREMENT: its context holds only its own source and its own (source_id, constant_id) meta
        const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*constant);
        const auto constant_id = ov::weight_sharing::Extension::get_constant_id(*constant);
        ASSERT_EQ(weight_ctx->m_weight_registry.size(), 1u);
        ASSERT_EQ(weight_ctx->m_weight_registry.at(source_id).size(), 1u);
        EXPECT_EQ(weight_ctx->m_weight_registry.at(source_id).at(constant_id).m_size, constant->get_byte_size());
        EXPECT_EQ(weight_ctx->m_cache_sources.size() + weight_ctx->m_runtime_sources.size(), 1u);
        if (name == "aligned") {
            // The page-aligned mapped constant keeps its mapping as a cache source
            EXPECT_EQ(source_id, shared.file.get_source_id());
            EXPECT_EQ(weight_ctx->m_cache_sources.count(source_id), 1u);
        } else {
            // The copied constants keep their sources as runtime sources
            EXPECT_EQ(weight_ctx->m_runtime_sources.count(source_id), 1u);
        }

        // REQUIREMENT: a shared Const stays evaluable after detach while its source is alive
        lt.detach();
        EXPECT_EQ(lt.eval().data(), constant->get_data_ptr());
    }
}

TEST(SharedWeightLazyTensorTest, SharedConstViewOwnsItsSource) {
    using ov::npuw::weights::LazyTensor;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    auto shared = std::make_unique<SharedWeightsModel>(page_size);
    const auto expected_data = shared->expected_data;
    auto sources = observe_sources(*shared);

    std::map<std::string, ov::Tensor> views;
    for (const auto& name : shared_constant_names) {
        LazyTensor lt(shared->constant(name), shared->shared_weights.context);
        views[name] = lt.eval();
        lt.detach();
    }
    // The model, the copies and the mapping helper are gone: only the views remain
    shared.reset();

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        // REQUIREMENT: a view keeps its source alive and valid
        EXPECT_FALSE(sources.at(name).expired());
        EXPECT_EQ(read_u8(views.at(name)), expected_data.at(name));
    }
    views.clear();
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        // REQUIREMENT: the source is released with its last view
        EXPECT_TRUE(sources.at(name).expired());
    }
}

TEST(SharedWeightLazyTensorTest, SharedConstNotInWeightsFileKeepsSourceForExport) {
    using ov::npuw::weights::LazyTensor;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    for (const bool in_weights_file : {true, false}) {
        SCOPED_TRACE(in_weights_file ? "in weights file" : "not in weights file");
        auto shared = std::make_unique<SharedWeightsModel>(page_size, in_weights_file);
        const auto expected = shared->expected_data.at("heap");
        const auto sources = observe_sources(*shared);
        LazyTensor lt(shared->constant("heap"), shared->shared_weights.context);
        shared.reset();
        lt.detach();

        if (in_weights_file) {
            // REQUIREMENT: a constant with an offset in the weights file needs no data for export: released
            EXPECT_TRUE(sources.at("heap").expired());
        } else {
            // REQUIREMENT: a constant not in the weights file keeps its source for export (instead of a copy)
            ASSERT_FALSE(sources.at("heap").expired());
            EXPECT_EQ(read_u8(lt.eval()), expected);
        }
    }
}

TEST(SharedWeightLazyTensorTest, NotRegisteredConstAndTransformationsAreNotShared) {
    using ov::npuw::weights::LazyTensor;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;

    // A constant not registered in the context is not shared: it is evaluated to a copy as before
    auto foreign =
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{page_size}, std::vector<uint8_t>(page_size, 3));
    LazyTensor foreign_lt(foreign, context);
    EXPECT_EQ(foreign_lt.get_weight_sharing_ctx(), nullptr);
    EXPECT_NE(foreign_lt.eval().data(), foreign->get_data_ptr());

    // A shared constant without a context is not shared either
    LazyTensor without_context(shared.constant("aligned"));
    EXPECT_EQ(without_context.get_weight_sharing_ctx(), nullptr);

    // REQUIREMENT: a transformation of shared Consts is a new tensor: it is not shared, it reads from the views
    LazyTensor aligned_lt(shared.constant("aligned"), context);
    LazyTensor heap_lt(shared.constant("heap"), context);
    LazyTensor concat({aligned_lt, heap_lt}, 0);
    EXPECT_EQ(concat.get_weight_sharing_ctx(), nullptr);
    auto expected = shared.expected_data.at("aligned");
    const auto& heap_data = shared.expected_data.at("heap");
    expected.insert(expected.end(), heap_data.begin(), heap_data.end());
    EXPECT_EQ(read_u8(concat.eval()), expected);
}

TEST_P(WeightsBankTest, SharedConstantsAreAdoptedWithoutAllocation) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    // As LLMCompiledModel: the bank has its own context, separate from the context of the shared weights
    auto bank_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "shared-weights-bank", bank_context);
    const auto shared_context_before = context_sizes(*context);

    std::map<std::string, UID_Type> uids;
    for (const auto& name : shared_constant_names) {
        uids[name] = bank_instance.registerLT(LazyTensor(shared.constant(name), context), device);
    }
    const auto stat_before = m_remote_context->get_statistics_snapshot();
    bank_instance.evaluate_and_allocate();
    const auto stat_after = m_remote_context->get_statistics_snapshot();

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto stored = bank_instance.get(uids.at(name), device);
        EXPECT_EQ(read_u8(stored), shared.expected_data.at(name));
        if (device == "CPU") {
            // REQUIREMENT: the CPU bank stores the view of the shared weight: same memory, no allocation
            EXPECT_EQ(stored.data(), shared.constant(name)->get_data_ptr());
        } else {
            // TODO/REVIEW: the device bank still copies the shared weight until the IRemoteTensor import exists
            EXPECT_NE(tensor_data_ptr(stored), shared.constant(name)->get_data_ptr());
        }
    }
    // REQUIREMENT: the bank evaluation does not modify the context of the shared weights (read concurrently by the
    // shared Consts): the bank writes its own context only
    EXPECT_EQ(context_sizes(*context), shared_context_before);
    if (device == "CPU") {
        // REQUIREMENT: no bank source is allocated for a shared weight: the bank context only holds the merged sources
        // of the shared weights (the two copied ones as runtime sources, the mapping as a cache source)
        EXPECT_EQ(bank_context->m_runtime_sources.size(), 2u);
        for (const auto& [source_id, source] : bank_context->m_runtime_sources) {
            EXPECT_EQ(context->m_runtime_sources.count(source_id), 1u);
        }
        EXPECT_EQ(bank_context->m_cache_sources.size(), 1u);
    } else {
        // The device bank allocates its own copies, in addition to the merged sources
        EXPECT_EQ(bank_context->m_runtime_sources.size(), 2u + uids.size());
        EXPECT_EQ(stat_after.created_host_tensors - stat_before.created_host_tensors, uids.size());
    }
}

TEST_P(WeightsBankTest, CopiesAreReleasedWhenNoBankTensorViewsThem) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    auto shared = std::make_unique<SharedWeightsModel>(page_size);
    const auto context = shared->shared_weights.context;
    const auto expected_data = shared->expected_data;
    const auto sources = observe_sources(*shared);
    TestBank bank_instance(m_core, device, "release-bank", std::make_shared<ov::weight_sharing::Context>());

    // "heap" is stored as it is, "aligned" and "unaligned" only through a transformation
    const auto heap_uid = bank_instance.registerLT(LazyTensor(shared->constant("heap"), context), device);
    const auto concat_uid = bank_instance.registerLT(LazyTensor({LazyTensor(shared->constant("aligned"), context),
                                                                 LazyTensor(shared->constant("unaligned"), context)},
                                                                0),
                                                     device);
    // As after the construction of LLMCompiledModel: the models and the copies are released, the registered
    // LazyTensors hold their constants until they are evaluated
    shared.reset();
    for (const auto& [name, source] : sources) {
        EXPECT_FALSE(source.expired()) << name;
    }

    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: a shared source used only through a transformation is released once the transformation is evaluated
    EXPECT_TRUE(sources.at("aligned").expired());
    EXPECT_TRUE(sources.at("unaligned").expired());
    if (device == "CPU") {
        // REQUIREMENT: a shared source stored as it is lives as long as the bank keeps its view
        EXPECT_FALSE(sources.at("heap").expired());
    } else {
        // The device bank stores a copy in the device memory: the shared source is released
        EXPECT_TRUE(sources.at("heap").expired());
    }

    EXPECT_EQ(read_u8(bank_instance.get(heap_uid, device)), expected_data.at("heap"));
    auto expected_concat = expected_data.at("aligned");
    expected_concat.insert(expected_concat.end(),
                           expected_data.at("unaligned").begin(),
                           expected_data.at("unaligned").end());
    EXPECT_EQ(read_u8(bank_instance.get(concat_uid, device)), expected_concat);
}

TEST_P(WeightsBankTest, SharedWeightContextIsMergedIntoBankContext) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    // A bank created with its own context (e.g. a preexisting bank): the shared weights are merged into it
    auto bank_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "preexisting-bank", bank_context);

    for (const auto& name : shared_constant_names) {
        bank_instance.registerLT(LazyTensor(shared.constant(name), context), device);
    }
    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: every shared weight is registered in the bank context with its source, in the same registry
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto constant = shared.constant(name);
        const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*constant);
        const auto constant_id = ov::weight_sharing::Extension::get_constant_id(*constant);
        ASSERT_EQ(bank_context->m_weight_registry.count(source_id), 1u);
        EXPECT_EQ(bank_context->m_weight_registry.at(source_id).count(constant_id), 1u);
        const auto& sources = name == "aligned" ? bank_context->m_cache_sources : bank_context->m_runtime_sources;
        ASSERT_EQ(sources.count(source_id), 1u);
        EXPECT_FALSE(sources.at(source_id).m_weights.expired());
    }
    EXPECT_EQ(bank_context->m_cache_sources.size(), 1u);
    if (device == "CPU") {
        // Only the sources of the copied constants: the bank allocated nothing
        EXPECT_EQ(bank_context->m_runtime_sources.size(), 2u);
    }
}

TEST_P(WeightsBankTest, SharedConstantsOfStageClonesAreRegisteredOnce) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    TestBank bank_instance(m_core, device, "stages-bank", std::make_shared<ov::weight_sharing::Context>());

    // The stage models are cloned from the mutated model: their constants share the data of the mutated model
    const auto prefill = shared.model->clone();
    const auto generate = shared.model->clone();
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto prefill_constant = SharedWeightsModel::get_constant(prefill, name);
        const auto generate_constant = SharedWeightsModel::get_constant(generate, name);
        ASSERT_NE(prefill_constant, generate_constant);
        LazyTensor prefill_lt(prefill_constant, context);
        LazyTensor generate_lt(generate_constant, context);
        EXPECT_NE(prefill_lt.get_weight_sharing_ctx(), nullptr);
        EXPECT_NE(generate_lt.get_weight_sharing_ctx(), nullptr);
        // REQUIREMENT: the same shared weight of every stage gets the same uid
        EXPECT_EQ(bank_instance.registerLT(prefill_lt, device), bank_instance.registerLT(generate_lt, device));
    }
    EXPECT_NO_THROW(bank_instance.evaluate_and_allocate());
}

TEST_P(WeightsBankTest, TransformationOfSharedConstantsIsAllocatedFromViews) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    auto bank_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "transformation-bank", bank_context);
    const auto shared_context_before = context_sizes(*context);

    LazyTensor aligned_lt(shared.constant("aligned"), context);
    LazyTensor unaligned_lt(shared.constant("unaligned"), context);
    const auto uid = bank_instance.registerLT(LazyTensor({aligned_lt, unaligned_lt}, 0), device);
    bank_instance.evaluate_and_allocate();

    auto expected = shared.expected_data.at("aligned");
    const auto& unaligned_data = shared.expected_data.at("unaligned");
    expected.insert(expected.end(), unaligned_data.begin(), unaligned_data.end());
    EXPECT_EQ(read_u8(bank_instance.get(uid, device)), expected);
    // REQUIREMENT: the transformation gets its own bank source, as before
    // (only the transformation is a bank tensor: the Consts inside it are not stored, hence not merged)
    EXPECT_EQ(bank_context->m_runtime_sources.size(), 1u);
    EXPECT_TRUE(bank_context->m_cache_sources.empty());
    ASSERT_NO_FATAL_FAILURE(
        expect_runtime_weight_sources(bank_instance, {uid}, bank_context->m_runtime_sources, device));
    EXPECT_EQ(context_sizes(*context), shared_context_before);
    // The shared sources are left untouched
    EXPECT_EQ(read_u8(LazyTensor(shared.constant("aligned"), context).eval()), shared.expected_data.at("aligned"));
}

TEST_P(WeightsBankTest, ExportOfSharedWeightsMatchesLegacyFormat) {
    using ov::npuw::s11n::write;
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    auto own = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.0f, 2.0f});

    // The bank of the stages: with its own context; the context of the shared weights also holds the shared constants
    // the bank does not use (here: "unaligned")
    Bank shared_bank(m_core, device, "shared-bank", std::make_shared<ov::weight_sharing::Context>());
    // The reference: a bank without weight sharing holding copies of the same weights (legacy format)
    Bank legacy_bank(m_core, device, "legacy-bank");
    for (const auto& name : {"aligned", "heap"}) {
        const auto shared_uid = shared_bank.registerLT(LazyTensor(shared.constant(name), context), device);
        const auto legacy_uid = legacy_bank.registerLT(LazyTensor(shared.constant(name)), device);
        ASSERT_EQ(shared_uid, legacy_uid);
    }
    ASSERT_EQ(shared_bank.registerLT(LazyTensor(own, context), device),
              legacy_bank.registerLT(LazyTensor(own), device));
    shared_bank.evaluate_and_allocate();
    legacy_bank.evaluate_and_allocate();

    // REQUIREMENT: the export of a bank storing views of shared weights writes exactly the bank's weights, as the
    // legacy format does: same uids, types, shapes and data; the other weights of the context are not written
    std::stringstream shared_stream;
    std::stringstream legacy_stream;
    write(shared_stream, shared_bank);
    write(legacy_stream, legacy_bank);
    EXPECT_EQ(shared_stream.str(), legacy_stream.str());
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
