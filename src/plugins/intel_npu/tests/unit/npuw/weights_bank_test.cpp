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
#include "moe/moe_infer_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "serialization.hpp"
#include "shared_weights_producer.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "weight_sharing_context_adapter.hpp"
#include "weight_sharing_tensor_view.hpp"

namespace {

using ov::npuw::weights::TransformationWeightContextIDMapper;
using UID_Type = TransformationWeightContextIDMapper::UID_Type;
using ov::npuw::weights::as_weight_sharing_tensor_view;
using ov::npuw::weights::has_device_tensor;
using ov::npuw::weights::select_tensor_for_device;
using ov::npuw::weights::WeightSharingContextAccessor;
using ov::npuw::weights::WeightSharingTensorView;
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
    // constant_size: the byte size of every constant (u8), a page by default; less than two pages
    explicit SharedWeightsModel(size_t page_size, bool in_weights_file = true, size_t constant_size = 0)
        : file(6 * page_size) {
        if (constant_size == 0) {
            constant_size = page_size;
        }
        // 3D: the Concat transformation (util::concat) works on 3D tensors
        const ov::Shape shape{1, 1, constant_size};
        auto aligned = file.make_constant(shape, page_size);
        auto unaligned = file.make_constant(shape, 3 * page_size + 2);
        auto heap = ov::op::v0::Constant::create(ov::element::u8, shape, std::vector<uint8_t>(constant_size, 7));
        aligned->set_friendly_name("aligned");
        unaligned->set_friendly_name("unaligned");
        heap->set_friendly_name("heap");
        if (in_weights_file) {
            for (const auto& [constant, offset] : {std::make_pair(aligned, page_size),
                                                   std::make_pair(unaligned, 3 * page_size + 2),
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

// The parameters of the shared view of a shared weight imported by the weights bank: the IDs of the shared weight
ov::AnyMap shared_view_params(const WeightSharingContextAccessor::SharedWeight& shared_weight) {
    return {{ov::npuw::weights::shared_view_source_id_key, shared_weight.context_ids.first},
            {ov::npuw::weights::shared_view_constant_id_key, shared_weight.context_ids.second}};
}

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

// An NPU context whose device refuses to import memory (e.g. a driver without the import support)
class ImportRefusingNpuRemoteContext : public FakeNpuRemoteContext {
public:
    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type,
                                               const ov::Shape& shape,
                                               const ov::AnyMap& params) override {
        if (params.count(ov::intel_npu::mem_handle.name())) {
            ++refused_imports;
            OPENVINO_THROW("Importing standard allocation is not supported with this driver version");
        }
        return FakeNpuRemoteContext::create_tensor(type, shape, params);
    }
    std::size_t refused_imports = 0;
};

// An NPU context importing memory as Level Zero does: only whole standard pages (page-aligned address and imported
// size, the imported size being ov::intel_npu::import_size if given, the tensor size otherwise)
class PageGranularImportNpuRemoteContext : public FakeNpuRemoteContext {
public:
    static constexpr std::size_t standard_page_size = 4096;

    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type,
                                               const ov::Shape& shape,
                                               const ov::AnyMap& params) override {
        if (const auto handle = params.find(ov::intel_npu::mem_handle.name()); handle != params.end()) {
            const auto byte_size = ov::shape_size(shape) * type.size();
            const auto it = params.find(ov::intel_npu::import_size.name());
            const auto size = it != params.end() ? it->second.as<std::size_t>() : byte_size;
            import_sizes.push_back(size);
            const auto address = reinterpret_cast<std::uintptr_t>(handle->second.as<void*>());
            if (address % standard_page_size != 0 || size % standard_page_size != 0 || size < byte_size) {
                OPENVINO_THROW("Importing standard allocation is not supported if memory is not aligned to standard "
                               "page size");
            }
        }
        return FakeNpuRemoteContext::create_tensor(type, shape, params);
    }
    std::vector<std::size_t> import_sizes;
};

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

TEST(SharedWeightLazyTensorTest, ConstViewingItsSourceEvaluatesToViewWithoutContext) {
    using ov::npuw::weights::LazyTensor;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto constant = shared.constant(name);
        ASSERT_NE(constant, nullptr);
        LazyTensor lt(constant);
        EXPECT_EQ(lt.get_constant(), constant);

        // REQUIREMENT: a constant viewing its source (here: every shared weight) evaluates to a view, no copy. No
        // context is needed: the source is the constant's own.
        const auto view = lt.eval();
        EXPECT_EQ(view.data(), constant->get_data_ptr());
        EXPECT_EQ(read_u8(view), shared.expected_data.at(name));
        EXPECT_EQ(lt.eval_meta().shape, constant->get_shape());
        EXPECT_EQ(lt.eval_meta().type, constant->get_element_type());

        // REQUIREMENT: detach() releases the constant
        lt.detach();
        EXPECT_EQ(lt.get_constant(), nullptr);
    }

    // REQUIREMENT: a constant without a source buffer is evaluated to a copy, as before
    const std::vector<uint8_t> data(page_size, 3);
    auto plain = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{page_size}, data);
    LazyTensor plain_lt(plain);
    EXPECT_NE(plain_lt.eval().data(), plain->get_data_ptr());
    EXPECT_EQ(read_u8(plain_lt.eval()), data);
}

TEST(SharedWeightLazyTensorTest, SharedConstViewOwnsItsSource) {
    using ov::npuw::weights::LazyTensor;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    auto shared = std::make_unique<SharedWeightsModel>(page_size);
    const auto expected_data = shared->expected_data;
    auto sources = observe_sources(*shared);

    std::map<std::string, ov::Tensor> views;
    for (const auto& name : shared_constant_names) {
        LazyTensor lt(shared->constant(name));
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
        LazyTensor lt(shared->constant("heap"));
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

TEST(SharedWeightLazyTensorTest, TransformationOfSharedConstsReadsTheirViews) {
    using ov::npuw::weights::LazyTensor;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);

    // REQUIREMENT: a transformation of constants is a new tensor (it has no constant), computed from the views
    LazyTensor concat({LazyTensor(shared.constant("aligned")), LazyTensor(shared.constant("heap"))}, 0);
    EXPECT_EQ(concat.get_constant(), nullptr);
    auto expected = shared.expected_data.at("aligned");
    const auto& heap_data = shared.expected_data.at("heap");
    expected.insert(expected.end(), heap_data.begin(), heap_data.end());
    EXPECT_EQ(read_u8(concat.eval()), expected);
}

TEST(WeightSharingContextAccessorTest, FindsTheConstantsRegisteredInItsContext) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    ASSERT_NE(context, nullptr);
    const WeightSharingContextAccessor accessor(context);

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto constant = shared.constant(name);
        const auto shared_weight = accessor.find_shared_weight(constant);
        ASSERT_TRUE(shared_weight.has_value());
        // REQUIREMENT: the IDs of the constant, and a buffer over exactly its memory owning its source
        const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*constant);
        EXPECT_EQ(shared_weight->context_ids.first, source_id);
        EXPECT_EQ(shared_weight->context_ids.second, ov::weight_sharing::Extension::get_constant_id(*constant));
        EXPECT_EQ(shared_weight->buffer->data(), constant->get_data_ptr());
        EXPECT_EQ(shared_weight->buffer->size(), constant->get_byte_size());
        ASSERT_NE(shared_weight->source, nullptr);
        if (name == "aligned") {
            // The page-aligned mapped constant is registered with its mapping as a cache source
            EXPECT_EQ(source_id, shared.file.get_source_id());
            EXPECT_EQ(context->m_cache_sources.count(source_id), 1u);
        } else {
            // The copied constants are registered with their copies as runtime sources
            EXPECT_EQ(context->m_runtime_sources.count(source_id), 1u);
        }
    }
}

TEST(WeightSharingContextAccessorTest, FindsNoSharedWeightForOtherConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    const WeightSharingContextAccessor accessor(context);
    const auto aligned = shared.constant("aligned");

    // REQUIREMENT: not a shared weight: a constant without a source buffer, no constant (e.g. a transformation)
    auto plain =
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{page_size}, std::vector<uint8_t>(page_size, 3));
    EXPECT_FALSE(accessor.find_shared_weight(plain).has_value());
    EXPECT_FALSE(accessor.find_shared_weight(nullptr).has_value());
    // REQUIREMENT: not a shared weight: a constant registered in another context, or an accessor without a context
    EXPECT_FALSE(WeightSharingContextAccessor(std::make_shared<ov::weight_sharing::Context>())
                     .find_shared_weight(aligned)
                     .has_value());
    EXPECT_FALSE(WeightSharingContextAccessor(nullptr).find_shared_weight(aligned).has_value());

    // REQUIREMENT: the IDs are not enough: the constant must view exactly the registered region of its source
    const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*aligned);
    const auto constant_id = ov::weight_sharing::Extension::get_constant_id(*aligned);
    {
        auto moved = std::make_shared<ov::weight_sharing::Context>(*context);
        moved->m_weight_registry.at(source_id).at(constant_id).m_offset += 1;
        EXPECT_FALSE(WeightSharingContextAccessor(moved).find_shared_weight(aligned).has_value());
    }
    {
        auto smaller = std::make_shared<ov::weight_sharing::Context>(*context);
        smaller->m_weight_registry.at(source_id).at(constant_id).m_size -= 1;
        EXPECT_FALSE(WeightSharingContextAccessor(smaller).find_shared_weight(aligned).has_value());
    }
    {
        // A registered constant whose source is not registered
        auto without_source = std::make_shared<ov::weight_sharing::Context>(*context);
        without_source->m_cache_sources.erase(source_id);
        EXPECT_FALSE(WeightSharingContextAccessor(without_source).find_shared_weight(aligned).has_value());
    }
    EXPECT_TRUE(accessor.find_shared_weight(aligned).has_value());
}

TEST(SharedWeightTensorFactoryTest, ImportsTheSharedWeightIntoNpuInsteadOfAllocating) {
    using ov::npuw::weights::tensor_factory;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    auto shared = std::make_unique<SharedWeightsModel>(page_size);
    const auto expected_data = shared->expected_data;
    const auto sources = observe_sources(*shared);
    auto remote_context = std::make_shared<FakeNpuRemoteContext>();
    const WeightSharingContextAccessor accessor(shared->shared_weights.context);

    std::map<std::string, ov::Tensor> created;
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto constant = shared->constant(name);
        const auto shared_weight = accessor.find_shared_weight(constant);
        ASSERT_TRUE(shared_weight.has_value());

        // REQUIREMENT: the buffer of a shared weight given as the staging buffer is imported into the device, no
        // allocation, and the caller must not copy into it. The created tensor is a WeightSharingTensorView: the
        // shared view (host) and the remote tensor (device) over the same memory.
        const auto stat_before = remote_context->get_statistics_snapshot();
        created[name] = tensor_factory(remote_context,
                                       constant->get_element_type(),
                                       constant->get_shape(),
                                       shared_weight->buffer,
                                       shared_view_params(*shared_weight));
        const auto stat_after = remote_context->get_statistics_snapshot();
        EXPECT_EQ(stat_after.imported_remote_tensors - stat_before.imported_remote_tensors, 1u);
        EXPECT_EQ(stat_after.created_host_tensors, stat_before.created_host_tensors);
        EXPECT_EQ(stat_after.allocated_remote_tensors, stat_before.allocated_remote_tensors);
        const auto view = as_weight_sharing_tensor_view(ov::get_tensor_impl(created[name]));
        ASSERT_NE(view, nullptr);
        ASSERT_TRUE(view->has_remote_tensor());
        // REQUIREMENT: the remote tensor is given to the NPU only (it is not accessible otherwise)
        const auto remote = select_tensor_for_device(ov::get_tensor_impl(created[name]), "NPU");
        EXPECT_NE(remote._ptr, view);
        EXPECT_EQ(select_tensor_for_device(ov::get_tensor_impl(created[name]), "CPU")._ptr, view);
        EXPECT_FALSE(created[name].is<ov::RemoteTensor>());
        EXPECT_TRUE(ov::make_tensor(remote).is<ov::RemoteTensor>());
        // data() is the shared view, the remote tensor imports the same memory
        EXPECT_EQ(created[name].data(), constant->get_data_ptr());
        EXPECT_EQ(tensor_data_ptr(ov::make_tensor(remote)), constant->get_data_ptr());
        EXPECT_EQ(created[name].get_shape(), constant->get_shape());
        // The parameters: the IDs of the shared weight for the shared view, the import parameters for the remote one
        EXPECT_EQ(view->get_shared_view_params().at(ov::npuw::weights::shared_view_source_id_key).as<uint64_t>(),
                  ov::weight_sharing::Extension::get_constant_source_id(*constant));
        EXPECT_EQ(view->get_shared_view_params().at(ov::npuw::weights::shared_view_constant_id_key).as<uint64_t>(),
                  ov::weight_sharing::Extension::get_constant_id(*constant));
        EXPECT_EQ(view->get_remote_tensor_params().at(ov::intel_npu::mem_handle.name()).as<void*>(),
                  constant->get_data_ptr());
        EXPECT_EQ(view->get_remote_tensor_params().count(ov::intel_npu::import_size.name()), 1u);
    }
    shared.reset();

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        // REQUIREMENT: the imported tensor owns its source (the remote tensor itself does not own imported memory)
        EXPECT_FALSE(sources.at(name).expired());
        EXPECT_EQ(read_u8(created.at(name)), expected_data.at(name));
    }
    // REQUIREMENT: the remote tensor alone (e.g. kept by a device after set_tensor()) owns its source too
    std::map<std::string, ov::SoPtr<ov::ITensor>> remote_tensors;
    for (const auto& name : shared_constant_names) {
        remote_tensors[name] = select_tensor_for_device(ov::get_tensor_impl(created.at(name)), "NPU");
    }
    created.clear();
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        EXPECT_FALSE(sources.at(name).expired());
        EXPECT_EQ(read_u8(ov::make_tensor(remote_tensors.at(name))), expected_data.at(name));
    }
    remote_tensors.clear();
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        EXPECT_TRUE(sources.at(name).expired());
    }
}

TEST(WeightSharingTensorViewTest, DispatchesDataToSharedViewAndCopyToRemoteTensor) {
    const ov::Shape shape{2, 8};
    std::vector<uint8_t> host_memory(16, 1);
    // A distinct "imported" memory to observe the dispatch (in reality both view the same memory)
    std::vector<uint8_t> remote_memory(16, 2);
    auto shared_view = ov::get_tensor_impl(ov::Tensor(ov::element::u8, shape, host_memory.data()));
    auto remote_context = std::make_shared<FakeNpuRemoteContext>();
    const ov::AnyMap remote_params = {{ov::intel_npu::mem_handle.name(), static_cast<void*>(remote_memory.data())}};
    auto remote = remote_context->create_tensor(ov::element::u8, shape, remote_params);
    const ov::AnyMap view_params = {{ov::npuw::weights::shared_view_source_id_key, uint64_t{7}}};

    auto hybrid = std::make_shared<WeightSharingTensorView>(shared_view, view_params, remote, remote_params);
    const ov::Tensor tensor = ov::make_tensor(ov::SoPtr<ov::ITensor>{hybrid, nullptr});
    // REQUIREMENT: it is a host tensor for its consumers: data() and the metadata are the shared view
    EXPECT_FALSE(tensor.is<ov::RemoteTensor>());
    EXPECT_EQ(tensor.data(), host_memory.data());
    EXPECT_EQ(tensor.get_shape(), shape);
    EXPECT_EQ(tensor.get_element_type(), ov::element::u8);
    EXPECT_EQ(tensor.get_strides(), shared_view->get_strides());
    // REQUIREMENT: copy_to() is dispatched to the remote tensor
    EXPECT_EQ(read_u8(tensor), remote_memory);
    // REQUIREMENT: set_tensor() gets the remote tensor
    EXPECT_TRUE(has_device_tensor(ov::get_tensor_impl(tensor)));
    EXPECT_EQ(select_tensor_for_device(ov::get_tensor_impl(tensor), "NPU")._ptr, remote._ptr);
    EXPECT_EQ(hybrid->get_shared_view_params().at(ov::npuw::weights::shared_view_source_id_key).as<uint64_t>(), 7u);
    // REQUIREMENT: the shape of a weight is fixed
    EXPECT_NO_THROW(hybrid->set_shape(shape));
    EXPECT_THROW(hybrid->set_shape(ov::Shape{4, 4}), ov::Exception);

    // Without a remote tensor: copy_to() and set_tensor() use the shared view
    auto view_only = std::make_shared<WeightSharingTensorView>(shared_view, view_params);
    const ov::Tensor view_only_tensor = ov::make_tensor(ov::SoPtr<ov::ITensor>{view_only, nullptr});
    EXPECT_FALSE(view_only->has_remote_tensor());
    EXPECT_FALSE(has_device_tensor(ov::get_tensor_impl(view_only_tensor)));
    EXPECT_EQ(read_u8(view_only_tensor), host_memory);
    EXPECT_EQ(select_tensor_for_device(ov::get_tensor_impl(view_only_tensor), "NPU")._ptr, view_only);

    // Any other tensor is given to the device as it is
    EXPECT_FALSE(has_device_tensor(shared_view));
    EXPECT_FALSE(has_device_tensor(ov::SoPtr<ov::ITensor>{}));
    EXPECT_EQ(select_tensor_for_device(shared_view, "NPU")._ptr, shared_view._ptr);
    EXPECT_EQ(as_weight_sharing_tensor_view(shared_view), nullptr);
}

TEST(WeightSharingTensorViewTest, RejectsRemoteTensorNotDescribingTheSharedView) {
    std::vector<uint8_t> memory(16, 1);
    auto shared_view = ov::get_tensor_impl(ov::Tensor(ov::element::u8, ov::Shape{2, 8}, memory.data()));
    auto remote_context = std::make_shared<FakeNpuRemoteContext>();
    auto remote =
        remote_context->create_tensor(ov::element::u8,
                                      ov::Shape{16},
                                      {{ov::intel_npu::mem_handle.name(), static_cast<void*>(memory.data())}});
    EXPECT_THROW(WeightSharingTensorView(shared_view, {}, remote, {}), ov::Exception);
    EXPECT_THROW(WeightSharingTensorView(ov::SoPtr<ov::ITensor>{}, {}), ov::Exception);
}

TEST(WeightSharingTensorViewTest, MoEExpertSliceOfSharedWeightIsAWeightSharingTensorView) {
    const size_t num_experts = 4;
    const ov::Shape shape{num_experts, 2, 8};
    std::vector<uint8_t> memory(ov::shape_size(shape));
    for (size_t i = 0; i < memory.size(); ++i) {
        memory[i] = static_cast<uint8_t>(i);
    }
    auto shared_view = ov::get_tensor_impl(ov::Tensor(ov::element::u8, shape, memory.data()));
    auto remote_context = std::make_shared<FakeNpuRemoteContext>();
    const ov::AnyMap remote_params = {{ov::intel_npu::mem_handle.name(), static_cast<void*>(memory.data())}};
    auto remote = remote_context->create_tensor(ov::element::u8, shape, remote_params);
    const ov::Tensor batched = ov::make_tensor(ov::SoPtr<ov::ITensor>{
        std::make_shared<WeightSharingTensorView>(shared_view, ov::AnyMap{}, remote, remote_params),
        nullptr});

    const size_t expert_id = 2;
    const auto expert = ov::npuw::moe::slice_expert_weight(batched, expert_id, num_experts);
    // REQUIREMENT: the slice of a shared weight is a WeightSharingTensorView: the host readers get the slice of the
    // shared view, set_tensor() the slice of the remote tensor (a zero-copy remote view)
    const auto view = as_weight_sharing_tensor_view(ov::get_tensor_impl(expert));
    ASSERT_NE(view, nullptr);
    ASSERT_TRUE(view->has_remote_tensor());
    const ov::Shape expert_shape{1, 2, 8};
    const size_t expert_offset = expert_id * ov::shape_size(expert_shape);
    EXPECT_EQ(expert.get_shape(), expert_shape);
    EXPECT_EQ(expert.data(), memory.data() + expert_offset);
    const auto device_tensor = select_tensor_for_device(ov::get_tensor_impl(expert), "NPU");
    EXPECT_NE(std::dynamic_pointer_cast<ov::IRemoteTensor>(device_tensor._ptr), nullptr);
    EXPECT_EQ(device_tensor->get_shape(), expert_shape);
    EXPECT_EQ(ov::get_tensor_data_offset(*device_tensor), expert_offset);
}

TEST(SharedWeightTensorFactoryTest, ImportsSharedWeightsOfAnySize) {
    using ov::npuw::weights::tensor_factory;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    constexpr auto standard_page_size = PageGranularImportNpuRemoteContext::standard_page_size;
    // Constants smaller than a page are not shared (the assigner does not relocate them)
    for (const size_t constant_size : {page_size, page_size + 100, 2 * page_size - 1}) {
        SCOPED_TRACE(constant_size);
        SharedWeightsModel shared(page_size, true, constant_size);
        const WeightSharingContextAccessor accessor(shared.shared_weights.context);
        auto remote_context = std::make_shared<PageGranularImportNpuRemoteContext>();
        for (const auto& name : shared_constant_names) {
            SCOPED_TRACE(name);
            const auto constant = shared.constant(name);
            const auto shared_weight = accessor.find_shared_weight(constant);
            ASSERT_TRUE(shared_weight.has_value());

            // REQUIREMENT: a shared weight of any size is imported: the imported size is the size of the weight
            // rounded up to whole standard pages, as Level Zero requires
            const auto stat_before = remote_context->get_statistics_snapshot();
            const auto tensor = tensor_factory(remote_context,
                                               constant->get_element_type(),
                                               constant->get_shape(),
                                               shared_weight->buffer,
                                               shared_view_params(*shared_weight));
            const auto stat_after = remote_context->get_statistics_snapshot();
            EXPECT_EQ(stat_after.imported_remote_tensors - stat_before.imported_remote_tensors, 1u);
            EXPECT_EQ(stat_after.created_host_tensors, stat_before.created_host_tensors);
            const auto view = as_weight_sharing_tensor_view(ov::get_tensor_impl(tensor));
            ASSERT_NE(view, nullptr);
            EXPECT_TRUE(view->has_remote_tensor());
            EXPECT_EQ(tensor.get_shape(), constant->get_shape());
            EXPECT_EQ(tensor.data(), constant->get_data_ptr());
            ASSERT_FALSE(remote_context->import_sizes.empty());
            const auto import_size = remote_context->import_sizes.back();
            EXPECT_EQ(import_size % standard_page_size, 0u);
            EXPECT_GE(import_size, constant->get_byte_size());
            EXPECT_LT(import_size - constant->get_byte_size(), standard_page_size);
            EXPECT_EQ(read_u8(tensor), shared.expected_data.at(name));
        }
    }
}

TEST(SharedWeightTensorFactoryTest, FallsBackToHostTensorAllocationWhenImportIsRefused) {
    using ov::npuw::weights::tensor_factory;

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const WeightSharingContextAccessor accessor(shared.shared_weights.context);
    auto remote_context = std::make_shared<ImportRefusingNpuRemoteContext>();

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto constant = shared.constant(name);
        const auto shared_weight = accessor.find_shared_weight(constant);
        ASSERT_TRUE(shared_weight.has_value());
        const auto stat_before = remote_context->get_statistics_snapshot();
        const auto tensor = tensor_factory(remote_context,
                                           constant->get_element_type(),
                                           constant->get_shape(),
                                           shared_weight->buffer,
                                           shared_view_params(*shared_weight));
        const auto stat_after = remote_context->get_statistics_snapshot();
        // REQUIREMENT: a refused import is not an error: a new host tensor, as without a staging buffer (not a
        // WeightSharingTensorView, no device tensor). The factory does not copy the weight: the caller handles it as
        // any host allocation (the weights bank copies the evaluated weight into it).
        EXPECT_EQ(stat_after.created_host_tensors - stat_before.created_host_tensors, 1u);
        EXPECT_EQ(stat_after.imported_remote_tensors, stat_before.imported_remote_tensors);
        EXPECT_FALSE(tensor.is<ov::RemoteTensor>());
        EXPECT_EQ(as_weight_sharing_tensor_view(ov::get_tensor_impl(tensor)), nullptr);
        EXPECT_FALSE(has_device_tensor(ov::get_tensor_impl(tensor)));
        EXPECT_EQ(tensor.get_shape(), constant->get_shape());
        EXPECT_EQ(tensor.get_element_type(), constant->get_element_type());
        EXPECT_NE(tensor.data(), constant->get_data_ptr());
    }
    EXPECT_EQ(remote_context->refused_imports, shared_constant_names.size());
}

TEST(SharedWeightTensorFactoryTest, AllocatesAHostTensorWithoutStagingBuffer) {
    using ov::npuw::weights::tensor_factory;

    auto remote_context = std::make_shared<FakeNpuRemoteContext>();
    // REQUIREMENT: without a staging buffer the factory allocates a host tensor of the remote context, as before
    const auto stat_before = remote_context->get_statistics_snapshot();
    const auto tensor = tensor_factory(remote_context, ov::element::f32, ov::Shape{2, 3});
    const auto stat_after = remote_context->get_statistics_snapshot();
    EXPECT_EQ(stat_after.created_host_tensors - stat_before.created_host_tensors, 1u);
    EXPECT_EQ(stat_after.imported_remote_tensors, stat_before.imported_remote_tensors);
    EXPECT_EQ(tensor.get_shape(), (ov::Shape{2, 3}));
    EXPECT_EQ(as_weight_sharing_tensor_view(ov::get_tensor_impl(tensor)), nullptr);
}

TEST_P(WeightsBankTest, SharedConstantsAreAdoptedWithoutAllocation) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    // As LLMCompiledModel: the context of the bank is the context of the shared weights
    TestBank bank_instance(m_core, device, "shared-weights-bank", context);
    const auto context_before = context_sizes(*context);

    std::map<std::string, UID_Type> uids;
    for (const auto& name : shared_constant_names) {
        uids[name] = bank_instance.registerLT(LazyTensor(shared.constant(name)), device);
    }
    const auto stat_before = m_remote_context->get_statistics_snapshot();
    bank_instance.evaluate_and_allocate();
    const auto stat_after = m_remote_context->get_statistics_snapshot();

    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto constant = shared.constant(name);
        const auto stored = bank_instance.get(uids.at(name), device);
        EXPECT_EQ(read_u8(stored), shared.expected_data.at(name));
        // REQUIREMENT: the bank stores the shared weight itself: same memory, no allocation. The device bank gets it
        // imported into the device (a remote tensor).
        EXPECT_EQ(tensor_data_ptr(stored), constant->get_data_ptr());
        // The device bank stores a WeightSharingTensorView: set_tensor() gets its remote tensor
        const auto view = as_weight_sharing_tensor_view(ov::get_tensor_impl(stored));
        if (device == "CPU") {
            EXPECT_EQ(view, nullptr);
        } else {
            ASSERT_NE(view, nullptr);
            EXPECT_TRUE(view->has_remote_tensor());
            EXPECT_TRUE(
                ov::make_tensor(select_tensor_for_device(ov::get_tensor_impl(stored), "NPU")).is<ov::RemoteTensor>());
        }
        // REQUIREMENT: the bank tensor is mapped to the IDs of its shared weight (the export writes it as its own)
        const auto context_ids = bank_instance.get_ids_mapper().get_ov_context_ids(uids.at(name));
        ASSERT_TRUE(context_ids.has_value());
        EXPECT_EQ(context_ids->first, ov::weight_sharing::Extension::get_constant_source_id(*constant));
        EXPECT_EQ(context_ids->second, ov::weight_sharing::Extension::get_constant_id(*constant));
    }
    // REQUIREMENT: no bank source is allocated for a shared weight: the context is left unchanged
    EXPECT_EQ(context_sizes(*context), context_before);
    if (device != "CPU") {
        // The device bank imports every shared weight and allocates nothing
        EXPECT_EQ(stat_after.imported_remote_tensors - stat_before.imported_remote_tensors, uids.size());
        EXPECT_EQ(stat_after.created_host_tensors, stat_before.created_host_tensors);
        EXPECT_EQ(stat_after.allocated_remote_tensors, stat_before.allocated_remote_tensors);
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
    TestBank bank_instance(m_core, device, "release-bank", context);

    // "heap" is stored as it is, "aligned" and "unaligned" only through a transformation
    const auto heap_uid = bank_instance.registerLT(LazyTensor(shared->constant("heap")), device);
    const auto concat_uid = bank_instance.registerLT(
        LazyTensor({LazyTensor(shared->constant("aligned")), LazyTensor(shared->constant("unaligned"))}, 0),
        device);
    // As after the construction of LLMCompiledModel: the models and the copies are released, the registered
    // LazyTensors hold their constants until they are evaluated
    shared.reset();
    for (const auto& [name, source] : sources) {
        EXPECT_FALSE(source.expired()) << name;
    }

    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: a shared source used only through a transformation is released once the transformation is evaluated
    // (the context holds its sources weakly)
    EXPECT_TRUE(sources.at("aligned").expired());
    EXPECT_TRUE(sources.at("unaligned").expired());
    // REQUIREMENT: a shared source stored as it is lives as long as the bank keeps its view (CPU and device banks)
    EXPECT_FALSE(sources.at("heap").expired());

    EXPECT_EQ(read_u8(bank_instance.get(heap_uid, device)), expected_data.at("heap"));
    auto expected_concat = expected_data.at("aligned");
    expected_concat.insert(expected_concat.end(),
                           expected_data.at("unaligned").begin(),
                           expected_data.at("unaligned").end());
    EXPECT_EQ(read_u8(bank_instance.get(concat_uid, device)), expected_concat);
}

TEST_P(WeightsBankTest, ExpiredContextSourceOfSharedWeightIsRefreshedForExport) {
    using ov::npuw::s11n::write;
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    const auto aligned = shared.constant("aligned");
    const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*aligned);
    // The context holds its sources weakly: e.g. the mapping of a weights file nobody else holds has expired
    ASSERT_EQ(context->m_cache_sources.count(source_id), 1u);
    context->m_cache_sources.at(source_id).m_weights = {};

    TestBank bank_instance(m_core, device, "refresh-bank", context);
    Bank legacy_bank(m_core, device, "legacy-bank");
    ASSERT_EQ(bank_instance.registerLT(LazyTensor(aligned), device),
              legacy_bank.registerLT(LazyTensor(aligned), device));
    bank_instance.evaluate_and_allocate();
    legacy_bank.evaluate_and_allocate();

    // REQUIREMENT: the entry is refreshed with the source of the constant (owned by the bank tensor)
    EXPECT_FALSE(context->m_cache_sources.at(source_id).m_weights.expired());
    // REQUIREMENT: so that the export finds it and writes the weight, as the legacy format does
    std::stringstream shared_stream;
    std::stringstream legacy_stream;
    write(shared_stream, static_cast<Bank&>(bank_instance));
    write(legacy_stream, legacy_bank);
    EXPECT_EQ(shared_stream.str(), legacy_stream.str());
}

TEST_P(WeightsBankTest, SharedConstantsOfStageClonesAreRegisteredOnce) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    TestBank bank_instance(m_core, device, "stages-bank", context);
    const WeightSharingContextAccessor accessor(context);

    // The stage models are cloned from the mutated model: their constants share the data of the mutated model
    const auto prefill = shared.model->clone();
    const auto generate = shared.model->clone();
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto prefill_constant = SharedWeightsModel::get_constant(prefill, name);
        const auto generate_constant = SharedWeightsModel::get_constant(generate, name);
        ASSERT_NE(prefill_constant, generate_constant);
        // REQUIREMENT: the constants of every stage are the shared weights of the context
        EXPECT_TRUE(accessor.find_shared_weight(prefill_constant).has_value());
        EXPECT_TRUE(accessor.find_shared_weight(generate_constant).has_value());
        // REQUIREMENT: the same shared weight of every stage gets the same uid
        EXPECT_EQ(bank_instance.registerLT(LazyTensor(prefill_constant), device),
                  bank_instance.registerLT(LazyTensor(generate_constant), device));
    }
    EXPECT_NO_THROW(bank_instance.evaluate_and_allocate());
}

TEST_P(WeightsBankTest, TransformationOfSharedConstantsIsAllocatedFromViews) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    SharedWeightsModel shared(page_size);
    const auto& context = shared.shared_weights.context;
    TestBank bank_instance(m_core, device, "transformation-bank", context);
    const auto context_before = context_sizes(*context);

    LazyTensor aligned_lt(shared.constant("aligned"));
    LazyTensor unaligned_lt(shared.constant("unaligned"));
    const auto uid = bank_instance.registerLT(LazyTensor({aligned_lt, unaligned_lt}, 0), device);
    bank_instance.evaluate_and_allocate();

    auto expected = shared.expected_data.at("aligned");
    const auto& unaligned_data = shared.expected_data.at("unaligned");
    expected.insert(expected.end(), unaligned_data.begin(), unaligned_data.end());
    EXPECT_EQ(read_u8(bank_instance.get(uid, device)), expected);
    // REQUIREMENT: the transformation gets its own bank source in the context, as before (one runtime source and one
    // registered constant more)
    const auto context_after = context_sizes(*context);
    EXPECT_EQ(context_after[0], context_before[0]);
    EXPECT_EQ(context_after[1], context_before[1] + 1);
    EXPECT_EQ(context_after[2], context_before[2] + 1);
    ASSERT_NO_FATAL_FAILURE(expect_runtime_weight_sources(bank_instance, {uid}, context->m_runtime_sources, device));
    // The shared weights are left untouched
    EXPECT_EQ(read_u8(LazyTensor(shared.constant("aligned")).eval()), shared.expected_data.at("aligned"));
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

    // The bank of the stages, with the context of the shared weights. It also holds the shared constants the bank does
    // not use (here: "unaligned").
    Bank shared_bank(m_core, device, "shared-bank", context);
    // The reference: a bank without weight sharing holding copies of the same weights (legacy format)
    Bank legacy_bank(m_core, device, "legacy-bank");
    for (const auto& name : {"aligned", "heap"}) {
        const auto shared_uid = shared_bank.registerLT(LazyTensor(shared.constant(name)), device);
        const auto legacy_uid = legacy_bank.registerLT(LazyTensor(shared.constant(name)), device);
        ASSERT_EQ(shared_uid, legacy_uid);
    }
    ASSERT_EQ(shared_bank.registerLT(LazyTensor(own), device), legacy_bank.registerLT(LazyTensor(own), device));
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

TEST(WeightsBankImportTest, RefusedImportOfSharedWeightsFallsBackToBankCopies) {
    using ov::npuw::s11n::write;
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto remote_context = std::make_shared<ImportRefusingNpuRemoteContext>();
    ON_CALL(*core, get_default_context(testing::_))
        .WillByDefault(testing::Return(ov::SoPtr<ov::IRemoteContext>{remote_context, nullptr}));

    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    auto shared = std::make_unique<SharedWeightsModel>(page_size);
    const auto context = shared->shared_weights.context;
    const auto expected_data = shared->expected_data;
    const auto sources = observe_sources(*shared);
    const auto context_before = context_sizes(*context);
    TestBank bank_instance(core, "NPU", "refused-import-bank", context);
    Bank legacy_bank(core, "NPU", "legacy-bank");

    std::map<std::string, UID_Type> uids;
    for (const auto& name : shared_constant_names) {
        uids[name] = bank_instance.registerLT(LazyTensor(shared->constant(name)), "NPU");
        ASSERT_EQ(legacy_bank.registerLT(LazyTensor(shared->constant(name)), "NPU"), uids[name]);
    }
    const auto stat_before = remote_context->get_statistics_snapshot();
    bank_instance.evaluate_and_allocate();
    const auto stat_after = remote_context->get_statistics_snapshot();
    legacy_bank.evaluate_and_allocate();
    shared.reset();

    EXPECT_EQ(remote_context->refused_imports, shared_constant_names.size());
    // REQUIREMENT: a refused import is handled as any host allocation: one host tensor per weight
    EXPECT_EQ(stat_after.created_host_tensors - stat_before.created_host_tensors, shared_constant_names.size());
    for (const auto& name : shared_constant_names) {
        SCOPED_TRACE(name);
        const auto stored = bank_instance.get(uids.at(name), "NPU");
        // REQUIREMENT: the bank copies the evaluated weight into the host tensor (as for any host allocation) and
        // releases the shared source
        EXPECT_FALSE(stored.is<ov::RemoteTensor>());
        EXPECT_EQ(as_weight_sharing_tensor_view(ov::get_tensor_impl(stored)), nullptr);
        EXPECT_EQ(read_u8(stored), expected_data.at(name));
        EXPECT_TRUE(sources.at(name).expired());
    }
    // REQUIREMENT: the copies are bank tensors: registered as the bank's own runtime sources
    const auto context_after = context_sizes(*context);
    EXPECT_EQ(context_after[0], context_before[0]);
    EXPECT_EQ(context_after[1], context_before[1] + shared_constant_names.size());
    ASSERT_NO_FATAL_FAILURE(expect_runtime_weight_sources(bank_instance,
                                                          {uids.at("aligned"), uids.at("unaligned"), uids.at("heap")},
                                                          context->m_runtime_sources,
                                                          "NPU"));
    // REQUIREMENT: the export writes the copies, as the legacy format does
    std::stringstream shared_stream;
    std::stringstream legacy_stream;
    write(shared_stream, static_cast<Bank&>(bank_instance));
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
