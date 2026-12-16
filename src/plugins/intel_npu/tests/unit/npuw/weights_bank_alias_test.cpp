// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "lazy_tensor.hpp"
#include "logging.hpp"
#include "openvino/core/log_util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "serialization.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "util.hpp"
#include "weights_bank.hpp"

namespace ov::npuw::weights {
struct LazyTensorTestAccess {
    static std::weak_ptr<ov::ITensor> export_buffer(const LazyTensor& tensor) {
        const auto transforms = tensor.get_transformations();
        const auto& constant = std::get<op::Const>(transforms.at(0));
        return ov::get_tensor_impl(constant.m_copied_if_not_in_model)._ptr;
    }
};
}  // namespace ov::npuw::weights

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

class ObservedTensor final : public ov::ITensor {
public:
    ObservedTensor(std::shared_ptr<ov::ITensor> tensor, std::shared_ptr<std::atomic_size_t> data_accesses)
        : m_tensor(std::move(tensor)),
          m_data_accesses(std::move(data_accesses)) {}

    void set_shape(ov::Shape shape) override {
        m_tensor->set_shape(std::move(shape));
    }
    const ov::element::Type& get_element_type() const override {
        return m_tensor->get_element_type();
    }
    const ov::Shape& get_shape() const override {
        return m_tensor->get_shape();
    }
    const ov::Strides& get_strides() const override {
        return m_tensor->get_strides();
    }
    void* data() override {
        ++*m_data_accesses;
        return m_tensor->data();
    }
    const void* data() const override {
        ++*m_data_accesses;
        return m_tensor->data();
    }
    void* data(const ov::element::Type& type) override {
        ++*m_data_accesses;
        return m_tensor->data(type);
    }
    const void* data(const ov::element::Type& type) const override {
        ++*m_data_accesses;
        return m_tensor->data(type);
    }
    void* data_rw() override {
        ++*m_data_accesses;
        return m_tensor->data_rw();
    }
    void* data_rw(const ov::element::Type& type) override {
        ++*m_data_accesses;
        return m_tensor->data_rw(type);
    }

private:
    std::shared_ptr<ov::ITensor> m_tensor;
    std::shared_ptr<std::atomic_size_t> m_data_accesses;
};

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
        if (m_allocations_before_failure) {
            if (*m_allocations_before_failure == 0) {
                m_allocations_before_failure.reset();
                OPENVINO_THROW("injected allocation failure");
            }
            --*m_allocations_before_failure;
        }
        ++m_host_allocations;
        auto tensor = ov::make_tensor(type, shape);
        if (m_data_accesses) {
            tensor = std::make_shared<ObservedTensor>(std::move(tensor), m_data_accesses);
        }
        return ov::SoPtr<ov::ITensor>(tensor, nullptr);
    }

    // The next `count` allocations throw; they are not counted as allocations
    void fail_next_allocations(std::size_t count) {
        m_failures_left = count;
    }

    void fail_after_allocations(std::size_t count) {
        m_allocations_before_failure = count;
    }

    std::size_t host_allocations() const {
        return m_host_allocations;
    }

    void observe_data_accesses() {
        m_data_accesses = std::make_shared<std::atomic_size_t>(0);
    }

    std::size_t data_accesses() const {
        return m_data_accesses->load();
    }

private:
    std::string m_name = "NPU";
    ov::AnyMap m_properties;
    std::size_t m_host_allocations = 0;
    std::size_t m_failures_left = 0;
    std::optional<std::size_t> m_allocations_before_failure;
    std::shared_ptr<std::atomic_size_t> m_data_accesses;
};

class InspectableWeightsBank final : public Bank {
public:
    using Bank::Bank;

    auto context_ids(int64_t uid) const {
        return ids_mapper.get_ov_context_ids(uid);
    }
};

}  // namespace

TEST(LazyTensorReshapeTest, CreatesViewWithoutCopyingOwner) {
    const LazyTensor source(make_u8_const({4, 8}));
    const auto reshape = source.reshape({2, 16});
    EXPECT_EQ(reshape, source.reshape({2, 16}));
    EXPECT_EQ(reshape.get_hash(), source.reshape({2, 16}).get_hash());
    EXPECT_THROW(source.reshape({31}), ov::Exception);
    std::stringstream serialized;
    EXPECT_THROW(ov::npuw::s11n::write(serialized, reshape), ov::Exception);
    EXPECT_TRUE(serialized.str().empty());

    ov::Tensor owner(ov::element::u8, {4, 8});
    auto view = reshape.get_reshaped_view_tensor(owner);
    EXPECT_EQ(view.get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(view.data(), owner.data());
    owner = {};
    EXPECT_NE(view.data(), nullptr);
}

TEST(LazyTensorReshapeTest, SourceComparisonDistinguishesLayoutAndContent) {
    const LazyTensor source(make_u8_const({4, 8}));
    EXPECT_TRUE(source.has_same_source_as(source, {}));

    ov::Tensor other_type(ov::element::i8, {4, 8});
    EXPECT_FALSE(source.has_same_source_as(source, other_type));

    ov::Tensor same_address(ov::element::u8, {4, 8}, const_cast<void*>(source.const_data_ptr()));
    EXPECT_TRUE(source.has_same_source_as(source, same_address));

    ov::Tensor copy(ov::element::u8, {4, 8});
    std::memcpy(copy.data(), source.const_data_ptr(), copy.get_byte_size());
    EXPECT_TRUE(source.has_same_source_as(source, copy));
    static_cast<uint8_t*>(copy.data())[0] ^= 0xFF;
    EXPECT_FALSE(source.has_same_source_as(source, copy));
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
}

TEST_F(WeightsBankAliasTest, SharedViewStatisticsCountAvoidedAllocationsAcrossPasses) {
    if (ov::npuw::get_log_level() < ov::npuw::LogLevel::Info) {
        GTEST_SKIP() << "requires OPENVINO_NPUW_LOG_LEVEL=INFO";
    }

    std::mutex log_mutex;
    std::vector<std::string> summaries;
    ov::util::set_log_callback([&](std::string_view message) {
        if (message.find("[NPUW_WC_WEIGHTS]") != std::string_view::npos) {
            std::lock_guard<std::mutex> guard(log_mutex);
            summaries.emplace_back(message);
        }
    });
    struct ResetLogCallback {
        ~ResetLogCallback() {
            ov::util::reset_log_callback();
        }
    } reset_log_callback;
    const auto expect_stats = [&](std::size_t count, std::size_t weights, std::size_t mebibytes) {
        std::lock_guard<std::mutex> guard(log_mutex);
        ASSERT_EQ(summaries.size(), count);
        EXPECT_NE(summaries.back().find("shared_mem_weights: " + std::to_string(weights) + "\n"), std::string::npos);
        EXPECT_NE(summaries.back().find("shared_mem_bytes: " + std::to_string(mebibytes) + " MiB\n"),
                  std::string::npos);
    };

    const auto base = make_u8_const({1024, 1024});
    const LazyTensor first_view(reshape_const(base, {512, 2048}));
    const auto owner_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto first_uid = m_bank->registerLT(first_view, "NPU");
    m_bank->evaluate_and_allocate();
    expect_stats(1, 1, 1);

    EXPECT_EQ(m_bank->registerLT(first_view, "NPU"), first_uid);
    m_bank->evaluate_and_allocate();
    expect_stats(2, 1, 1);

    const auto second_uid = m_bank->registerLT(LazyTensor(reshape_const(base, {256, 4096})), "NPU");
    m_bank->evaluate_and_allocate();
    expect_stats(3, 2, 2);
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(owner_uid, "NPU").data(), m_bank->get(first_uid, "NPU").data());
    EXPECT_EQ(m_bank->get(owner_uid, "NPU").data(), m_bank->get(second_uid, "NPU").data());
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
    std::memset(buffer->data_as<char>(), 7, 32);
    const auto u8_full = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32}, buffer);
    const auto i8_full = std::make_shared<ov::op::v0::Constant>(ov::element::i8, ov::Shape{32}, buffer);
    // A Constant needs a buffer of its exact size: wrap the first half of the same memory
    auto half =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(buffer->data_as<char>(), 16, buffer);
    const auto u8_half = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{16}, half);
    ASSERT_EQ(LazyTensor(u8_full).const_data_ptr(), LazyTensor(i8_full).const_data_ptr());
    ASSERT_EQ(LazyTensor(u8_full).const_data_ptr(), LazyTensor(u8_half).const_data_ptr());

    const auto u8_uid = m_bank->registerLT(LazyTensor(u8_full), "NPU");
    const auto i8_uid = m_bank->registerLT(LazyTensor(i8_full), "NPU");
    const auto i8_view_uid = m_bank->registerLT(LazyTensor(reshape_const(i8_full, {2, 16})), "NPU");
    const auto half_uid = m_bank->registerLT(LazyTensor(u8_half), "NPU");

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 3u);
    EXPECT_EQ(m_bank->get(i8_uid, "NPU").get_element_type(), ov::element::i8);
    EXPECT_EQ(m_bank->get(half_uid, "NPU").get_byte_size(), 16u);
    EXPECT_EQ(m_bank->get(i8_uid, "NPU").data(), m_bank->get(i8_view_uid, "NPU").data());
    EXPECT_NE(m_bank->get(u8_uid, "NPU").data(), m_bank->get(i8_uid, "NPU").data());
    EXPECT_NE(m_bank->get(u8_uid, "NPU").data(), m_bank->get(half_uid, "NPU").data());

    const auto later_uid = m_bank->registerLT(LazyTensor(reshape_const(i8_full, {4, 8})), "NPU");
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 3u);
    EXPECT_EQ(m_bank->get(i8_uid, "NPU").data(), m_bank->get(later_uid, "NPU").data());
}

TEST_F(WeightsBankAliasTest, TransformedTensorsAreNotAliasedToTheirSource) {
    const auto base =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2, 4}, std::vector<float>(8, 1.0f));

    LazyTensor source(base);
    const auto plain_uid = m_bank->registerLT(source, "NPU");
    const auto converted_uid = m_bank->registerLT(source.convert(ov::element::f16), "NPU");
    ASSERT_NE(plain_uid, converted_uid);

    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(m_bank->get(plain_uid, "NPU").get_element_type(), ov::element::f32);
    EXPECT_EQ(m_bank->get(converted_uid, "NPU").get_element_type(), ov::element::f16);
}

TEST_F(WeightsBankAliasTest, ViewsRegisteredInALaterPassShareTheEarlierAllocation) {
    // Prefill and kvcache models are finalized in separate passes on one bank
    const ov::Shape grouped{2, 3, 2, 128};
    std::vector<int8_t> values(ov::shape_size(grouped));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int8_t>(static_cast<int>(i % 16) - 8);
    }
    const auto base = ov::op::v0::Constant::create(ov::element::i4, grouped, values);
    std::vector<uint8_t> expected(base->get_byte_size());
    std::memcpy(expected.data(), base->get_data_ptr(), expected.size());
    ASSERT_EQ(expected.size(), values.size() / 2);
    const auto base_uid = m_bank->registerLT(LazyTensor(base), "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_EQ(m_context->host_allocations(), 1u);

    const auto view_uid = m_bank->registerLT(LazyTensor(reshape_const(base, ov::Shape{2, 3, 256})), "NPU");
    m_bank->evaluate_and_allocate();

    EXPECT_EQ(m_context->host_allocations(), 1u);
    auto view_tensor = m_bank->get(view_uid, "NPU");
    EXPECT_EQ(view_tensor.data(), m_bank->get(base_uid, "NPU").data());
    EXPECT_EQ(view_tensor.get_shape(), (ov::Shape{2, 3, 256}));
    EXPECT_EQ(view_tensor.get_element_type(), ov::element::i4);
    EXPECT_EQ(view_tensor.get_byte_size(), expected.size());
    EXPECT_EQ(std::memcmp(view_tensor.data(), expected.data(), expected.size()), 0);
}

TEST_F(WeightsBankAliasTest, ReadOnlyMappedSourceDoesNotReadOwnerWhenRegisteredAgain) {
    const auto path =
        std::filesystem::temp_directory_path() / ("npuw_source_" + ov::npuw::util::generate_random_string() + ".bin");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{path};
    constexpr std::size_t count = 282;
    const ov::Shape grouped{2, 3, 2, 128};
    const auto weight_bytes = ov::shape_size(grouped) / 2;
    auto expected = make_bytes({count * weight_bytes});
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<uint8_t>(expected[i] + i / weight_bytes);
    }
    {
        std::ofstream file(path, std::ios::binary);
        ASSERT_TRUE(file);
        file.write(reinterpret_cast<const char*>(expected.data()), static_cast<std::streamsize>(expected.size()));
        ASSERT_TRUE(file);
    }

    auto mapped = ov::load_mmap_object(path);
    ASSERT_TRUE(mapped->get_id());
    auto buffer =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped->data(), mapped->size(), mapped);
    std::vector<std::shared_ptr<ov::op::v0::Constant>> bases;
    std::vector<std::shared_ptr<ov::op::v0::Constant>> views;
    for (std::size_t i = 0; i < count; ++i) {
        auto region =
            std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(buffer->data() + i * weight_bytes,
                                                                                   weight_bytes,
                                                                                   buffer);
        auto base = std::make_shared<ov::op::v0::Constant>(ov::element::i4, grouped, region);
        base->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(weight_bytes, i * weight_bytes, ov::element::i4);
        auto reshaped = reshape_const(base, {2, 3, 256});
        reshaped->get_rt_info() = base->get_rt_info();
        bases.push_back(std::move(base));
        views.push_back(std::move(reshaped));
    }
    auto source_buffer = ov::weight_sharing::Extension::get_constant_source_buffer(*bases.front());
    ASSERT_TRUE(source_buffer);
    const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*bases.front());
    ASSERT_NE(source_id, ov::weight_sharing::invalid_source_id);
    ASSERT_TRUE(source_buffer->get_id());
    EXPECT_EQ(*source_buffer->get_id(), source_id);
    std::weak_ptr<ov::AlignedBuffer> source_lifetime = source_buffer;
    source_buffer.reset();

    m_context->observe_data_accesses();
    std::vector<int64_t> owner_uids;
    std::vector<int64_t> view_uids;
    for (const auto& base : bases) {
        owner_uids.push_back(m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params()));
    }
    m_bank->evaluate_and_allocate();
    const auto accesses_before = m_context->data_accesses();
    for (const auto& view : views) {
        view_uids.push_back(m_bank->registerLT(LazyTensor(view), "NPU", npu_input_params()));
    }
    EXPECT_EQ(m_context->data_accesses(), accesses_before);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto owner = m_bank->get(owner_uids[i], "NPU");
        const auto view = m_bank->get(view_uids[i], "NPU");
        EXPECT_EQ(view.get_element_type(), ov::element::i4);
        EXPECT_EQ(view.get_shape(), (ov::Shape{2, 3, 256}));
        EXPECT_EQ(owner.data(), view.data());
        EXPECT_EQ(std::memcmp(view.data(), expected.data() + i * weight_bytes, weight_bytes), 0);
    }

    bases.clear();
    views.clear();
    buffer.reset();
    mapped.reset();
    EXPECT_TRUE(source_lifetime.expired());
}

TEST_F(WeightsBankAliasTest, MutableDescribedSourceStillChecksChangedContents) {
    auto source = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(source->data_as<char>(), 1, source->size());
    auto buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        source->data(),
        source->size(),
        source,
        ov::create_base_descriptor(42, 0, source));
    const auto base = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4, 8}, buffer);
    EXPECT_EQ(ov::weight_sharing::Extension::get_constant_source_id(*base), 42u);
    EXPECT_FALSE(source->get_id());
    m_context->observe_data_accesses();
    const auto owner = m_bank->registerLT(LazyTensor(base), "NPU");
    m_bank->evaluate_and_allocate();

    std::memset(source->data_as<char>(), 0xAB, source->size());
    const auto accesses_before = m_context->data_accesses();
    const auto changed = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
    EXPECT_GT(m_context->data_accesses(), accesses_before);
    m_bank->evaluate_and_allocate();
    EXPECT_NE(m_bank->get(owner, "NPU").data(), m_bank->get(changed, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(changed, "NPU").data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, WritableMappedSourceStillChecksChangedContents) {
    const auto path =
        std::filesystem::temp_directory_path() / ("npuw_writable_" + ov::npuw::util::generate_random_string() + ".bin");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{path};
    {
        std::ofstream file(path, std::ios::binary);
        ASSERT_TRUE(file);
        const auto initial = make_bytes({4, 8});
        file.write(reinterpret_cast<const char*>(initial.data()), static_cast<std::streamsize>(initial.size()));
        ASSERT_TRUE(file);
    }

    auto mapped = ov::load_mmap_object(path, 0, std::dynamic_extent, ov::MmapMode::READ_WRITE);
    ASSERT_FALSE(mapped->get_id());
    auto buffer =
        std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapped->data(), mapped->size(), mapped);
    const auto base = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4, 8}, buffer);
    m_context->observe_data_accesses();
    const auto owner = m_bank->registerLT(LazyTensor(base), "NPU");
    m_bank->evaluate_and_allocate();

    std::memset(mapped->data(), 0xAB, mapped->size());
    const auto accesses_before = m_context->data_accesses();
    const auto changed = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
    EXPECT_GT(m_context->data_accesses(), accesses_before);
    m_bank->evaluate_and_allocate();
    EXPECT_NE(m_bank->get(owner, "NPU").data(), m_bank->get(changed, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(changed, "NPU").data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, ReusedSourceIdAndAddressDoNotIdentifyDifferentBuffers) {
    m_context->observe_data_accesses();
    for (const bool keep_first_source : {false, true}) {
        SCOPED_TRACE(keep_first_source);
        Bank bank(m_core, "", "source-id-reuse");
        auto backing = std::make_shared<ov::AlignedBuffer>(32);
        std::memset(backing->data_as<char>(), 1, backing->size());
        const auto make_region = [&] {
            auto root =
                std::make_shared<ov::SharedBuffer<std::shared_ptr<void>>>(backing->data(),
                                                                          backing->size(),
                                                                          backing,
                                                                          ov::create_base_descriptor(42, 0, nullptr));
            auto region = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
                backing->data(),
                backing->size(),
                root,
                ov::create_base_descriptor(42, 0, root));
            return std::make_pair(root, region);
        };
        auto [first_root, first_region] = make_region();
        std::weak_ptr<ov::AlignedBuffer> first_lifetime = first_root;
        auto first_constant = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4, 8}, first_region);
        const auto first = bank.registerLT(LazyTensor(first_constant), "NPU");
        bank.evaluate_and_allocate();
        first_constant.reset();
        first_region.reset();
        if (!keep_first_source) {
            first_root.reset();
        }
        EXPECT_EQ(first_lifetime.expired(), !keep_first_source);

        std::memset(backing->data_as<char>(), 0xAB, backing->size());
        auto [second_root, second_region] = make_region();
        auto second_constant = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{2, 16}, second_region);
        const auto accesses_before = m_context->data_accesses();
        const auto second = bank.registerLT(LazyTensor(second_constant), "NPU");
        EXPECT_GT(m_context->data_accesses(), accesses_before);
        EXPECT_NE(first, second);
        bank.evaluate_and_allocate();
        EXPECT_EQ(static_cast<const uint8_t*>(bank.get(first, "NPU").data())[0], 1);
        EXPECT_EQ(static_cast<const uint8_t*>(bank.get(second, "NPU").data())[0], 0xAB);
    }
}

TEST_F(WeightsBankAliasTest, ExplicitReshapeReusesAnEarlierOwner) {
    const LazyTensor source(make_u8_const({4, 8}));
    const auto owner = m_bank->registerLT(source, "NPU");
    m_bank->evaluate_and_allocate();
    const auto reshape = source.reshape({2, 16});
    const auto view = m_bank->registerLT(reshape, "NPU");
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(view, "NPU").get_shape(), (ov::Shape{2, 16}));
    EXPECT_EQ(m_bank->get(view, "NPU").data(), m_bank->get(owner, "NPU").data());
    const auto nested = m_bank->registerLT(reshape.reshape({8, 4}), "NPU");
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(nested, "NPU").get_shape(), (ov::Shape{8, 4}));
    EXPECT_EQ(m_bank->get(nested, "NPU").data(), m_bank->get(owner, "NPU").data());
}

TEST_F(WeightsBankAliasTest, ReshapeSharingDoesNotChangeOriginalLazyTensorPayload) {
    const auto base = make_u8_const({4, 8});
    base->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(base->get_byte_size(), 0, ov::element::u8);
    const LazyTensor original(base);
    std::stringstream before;
    ov::npuw::s11n::write(before, original);
    const auto owner = m_bank->registerLT(original, "NPU");
    const auto view = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_bank->get(owner, "NPU").data(), m_bank->get(view, "NPU").data());
    std::stringstream after;
    ov::npuw::s11n::write(after, original);
    EXPECT_EQ(before.str(), after.str());
}

TEST_F(WeightsBankAliasTest, ReshapeSharingReleasesOriginalWeightBuffer) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(32);
    std::memset(buffer->data_as<char>(), 7, 32);
    std::weak_ptr<ov::AlignedBuffer> source_lifetime = buffer;
    auto base = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4, 8}, buffer);
    base->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(base->get_byte_size(), 0, ov::element::u8);
    auto reshaped = reshape_const(base, {2, 16});
    reshaped->get_rt_info() = base->get_rt_info();
    const auto owner = m_bank->registerLT(LazyTensor(base), "NPU");
    const auto view = m_bank->registerLT(LazyTensor(reshaped), "NPU");
    m_bank->evaluate_and_allocate();
    base.reset();
    reshaped.reset();
    buffer.reset();
    EXPECT_TRUE(source_lifetime.expired());
    EXPECT_EQ(m_bank->get(owner, "NPU").data(), m_bank->get(view, "NPU").data());
}

TEST_F(WeightsBankAliasTest, ExportReleasesGeneratedWeightBackupWhileBankLives) {
    for (const bool with_reshape : {false, true}) {
        SCOPED_TRACE(with_reshape);
        Bank bank(m_core, "", "generated-weight");
        const auto base = make_u8_const({4, 8});
        const LazyTensor original(base);
        const auto backup = ov::npuw::weights::LazyTensorTestAccess::export_buffer(original);
        ASSERT_FALSE(backup.expired());
        const auto owner = bank.registerLT(original, "NPU");
        if (with_reshape) {
            std::ignore = bank.registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
        }
        bank.evaluate_and_allocate();
        ASSERT_FALSE(backup.expired());

        std::stringstream serialized;
        ov::npuw::s11n::write(serialized, original);
        EXPECT_TRUE(backup.expired());
        LazyTensor restored;
        ov::npuw::s11n::read(serialized, restored);
        EXPECT_EQ(static_cast<const uint8_t*>(restored.eval().data())[0], 1);
        EXPECT_EQ(static_cast<const uint8_t*>(bank.get(owner, "NPU").data())[0], 1);
    }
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

TEST_F(WeightsBankAliasTest, PartialContextRegistrationCanBeRetried) {
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    Bank bank(m_core, "", "context-retry", shared_context);
    const auto base = make_u8_const({4, 8});
    const auto first = bank.registerLT(LazyTensor(base), "NPU");
    const auto view = bank.registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
    const auto second = bank.registerLT(LazyTensor(make_u8_const({4, 8})), "NPU");
    m_context->fail_after_allocations(1);
    EXPECT_THROW(bank.evaluate_and_allocate(), ov::Exception);
    EXPECT_EQ(shared_context->m_runtime_sources.size(), 1u);

    ASSERT_NO_THROW(bank.evaluate_and_allocate());
    EXPECT_EQ(shared_context->m_runtime_sources.size(), 2u);
    EXPECT_EQ(bank.get(first, "NPU").data(), bank.get(view, "NPU").data());
    EXPECT_NE(bank.get(first, "NPU").data(), bank.get(second, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(bank.get(second, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, DuplicateRegistrationDoesNotDetachPendingTensor) {
    const LazyTensor tensor(make_u8_const({4, 8}));
    const auto uid = m_bank->registerLT(tensor, "NPU");
    EXPECT_EQ(m_bank->registerLT(tensor, "NPU"), uid);
    ASSERT_NO_THROW(m_bank->evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(uid, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, SharedSourceRemainsValidAcrossDeviceBanks) {
    const LazyTensor tensor(make_u8_const({4, 8}));
    const auto first = m_bank->registerLT(tensor, "NPU.0");
    const auto second = m_bank->registerLT(tensor, "NPU.1");
    ASSERT_NO_THROW(m_bank->evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first, "NPU.0").data(), m_bank->get(second, "NPU.1").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second, "NPU.1").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, SameShapeWithReusedSourceAddressDoesNotReuseOldWeights) {
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base), "NPU");
    m_bank->evaluate_and_allocate();
    auto* raw = static_cast<uint8_t*>(const_cast<void*>(base->get_data_ptr()));
    std::fill(raw, raw + 32, uint8_t{0xAB});
    const auto second = m_bank->registerLT(LazyTensor(base), "NPU");
    EXPECT_NE(first, second);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(first, "NPU").data())[0], 1);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second, "NPU").data())[0], 0xAB);
}

TEST_F(WeightsBankAliasTest, DetachedHandlesKeepTheirOwnersAfterSourceAddressReuse) {
    const auto base = make_u8_const({4, 8});
    const LazyTensor first(base);
    const auto first_uid = m_bank->registerLT(first, "NPU");
    m_bank->evaluate_and_allocate();

    auto* raw = static_cast<uint8_t*>(const_cast<void*>(base->get_data_ptr()));
    std::fill(raw, raw + 32, uint8_t{0xAB});
    const LazyTensor second(reshape_const(base, {2, 16}));
    const LazyTensor duplicate(reshape_const(base, {2, 16}));
    const LazyTensor view(reshape_const(base, {8, 4}));
    const auto second_uid = m_bank->registerLT(second, "NPU");
    EXPECT_EQ(m_bank->registerLT(duplicate, "NPU"), second_uid);
    const auto view_uid = m_bank->registerLT(view, "NPU");
    m_bank->evaluate_and_allocate();
    ASSERT_NE(first_uid, second_uid);
    ASSERT_NE(second_uid, view_uid);

    const auto first_again = m_bank->registerLT(first, "NPU");
    const auto second_again = m_bank->registerLT(second, "NPU");
    const auto duplicate_again = m_bank->registerLT(duplicate, "NPU");
    const auto view_again = m_bank->registerLT(view, "NPU");
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(first_again, first_uid);
    EXPECT_EQ(second_again, second_uid);
    EXPECT_EQ(duplicate_again, second_uid);
    EXPECT_EQ(view_again, view_uid);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(first_again, "NPU").data())[0], 1);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second_again, "NPU").data())[0], 0xAB);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(duplicate_again, "NPU").data())[0], 0xAB);
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(view_again, "NPU").data())[0], 0xAB);
    EXPECT_EQ(m_context->host_allocations(), 2u);
}

TEST_F(WeightsBankAliasTest, UnregisteredDetachedSourceIsRejected) {
    LazyTensor detached(make_u8_const({4, 8}));
    detached.detach();
    EXPECT_THROW(m_bank->registerLT(detached, "NPU"), ov::Exception);
}

TEST_F(WeightsBankAliasTest, PendingViewsMergeHostReadRequirements) {
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params());
    const auto second = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU", {});
    EXPECT_CALL(*m_core, get_default_context("NPU")).Times(1);
    EXPECT_CALL(*m_core, create_context(testing::_, testing::_)).Times(0);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
}

TEST_F(WeightsBankAliasTest, CoherentViewUsesOwnerAllocationParamsForLaterHostRead) {
    const auto base = make_u8_const({4, 8});
    const auto reshaped = reshape_const(base, {2, 16});
    const auto owner = m_bank->registerLT(LazyTensor(base), "NPU", {});
    const auto view = m_bank->registerLT(LazyTensor(reshaped), "NPU", npu_input_params());
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_bank->registerLT(LazyTensor(reshaped), "NPU", {}), view);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(owner, "NPU").data(), m_bank->get(view, "NPU").data());
}

TEST_F(WeightsBankAliasTest, DisablingWriteCombinedIsReflectedInViewParams) {
    if (wc_weights_enabled()) {
        GTEST_SKIP() << "write-combined weights are enabled";
    }
    const auto base = make_u8_const({4, 8});
    const auto reshaped = reshape_const(base, {2, 16});
    const auto owner = m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params());
    const auto view = m_bank->registerLT(LazyTensor(reshaped), "NPU", npu_input_params());
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_bank->registerLT(LazyTensor(reshaped), "NPU", {}), view);
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 1u);
    EXPECT_EQ(m_bank->get(owner, "NPU").data(), m_bank->get(view, "NPU").data());
}

TEST_F(WeightsBankAliasTest, LateHostReadDoesNotReuseWriteCombinedViewOwner) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "write-combined weights are disabled";
    }
    const auto base = make_u8_const({4, 8});
    const auto first = m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params());
    m_bank->evaluate_and_allocate();
    const auto second = m_bank->registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU", {});
    m_bank->evaluate_and_allocate();
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, LateHostReadOfWriteCombinedViewCopiesOwner) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "write-combined weights are disabled";
    }
    const auto base = make_u8_const({4, 8});
    const LazyTensor reshaped(reshape_const(base, {2, 16}));
    const auto owner = m_bank->registerLT(LazyTensor(base), "NPU", npu_input_params());
    const auto view = m_bank->registerLT(reshaped, "NPU", npu_input_params());
    m_bank->evaluate_and_allocate();
    const auto host = m_bank->registerLT(reshaped, "NPU", {});
    ASSERT_NE(host, view);
    ASSERT_NO_THROW(m_bank->evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_EQ(m_bank->get(owner, "NPU").data(), m_bank->get(view, "NPU").data());
    EXPECT_NE(m_bank->get(host, "NPU").data(), m_bank->get(view, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(host, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, LateHostReadOfDetachedDuplicateCopiesOwner) {
    if (!wc_weights_enabled()) {
        GTEST_SKIP() << "write-combined weights are disabled";
    }
    const LazyTensor tensor(make_u8_const({4, 8}));
    const auto first = m_bank->registerLT(tensor, "NPU", npu_input_params());
    m_bank->evaluate_and_allocate();
    const auto second = m_bank->registerLT(tensor, "NPU", {});
    ASSERT_NE(first, second);
    ASSERT_NO_THROW(m_bank->evaluate_and_allocate());
    EXPECT_EQ(m_context->host_allocations(), 2u);
    EXPECT_NE(m_bank->get(first, "NPU").data(), m_bank->get(second, "NPU").data());
    EXPECT_EQ(static_cast<const uint8_t*>(m_bank->get(second, "NPU").data())[0], 1);
}

TEST_F(WeightsBankAliasTest, FullBankRoundTripPreservesValuesWithOrWithoutSharingContext) {
    std::string legacy_payload;
    for (const bool with_context : {false, true}) {
        SCOPED_TRACE(with_context);
        auto context = with_context ? std::make_shared<ov::weight_sharing::Context>() : nullptr;
        InspectableWeightsBank original(m_core, "", "round-trip-original", context);
        const auto base = make_u8_const({4, 8});
        const auto owner_uid = original.registerLT(LazyTensor(base), "NPU");
        const auto view_uid = original.registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");
        const auto allocations_before = m_context->host_allocations();
        original.evaluate_and_allocate();
        const auto owner_tensor = original.get(owner_uid, "NPU");
        const auto view_tensor = original.get(view_uid, "NPU");
        ASSERT_EQ(m_context->host_allocations(), allocations_before + 1);
        ASSERT_EQ(owner_tensor.data(), view_tensor.data());
        if (context) {
            ASSERT_EQ(context->m_runtime_sources.size(), 1u);
            const auto owner_ids = original.context_ids(owner_uid);
            const auto view_ids = original.context_ids(view_uid);
            ASSERT_TRUE(owner_ids);
            ASSERT_TRUE(view_ids);
            ASSERT_EQ(*owner_ids, *view_ids);
            const auto owner_source = context->m_runtime_sources.find(owner_ids->first);
            const auto view_source = context->m_runtime_sources.find(view_ids->first);
            ASSERT_NE(owner_source, context->m_runtime_sources.end());
            ASSERT_NE(view_source, context->m_runtime_sources.end());
            const auto owner_buffer = owner_source->second.m_weights.lock();
            const auto view_buffer = view_source->second.m_weights.lock();
            ASSERT_TRUE(owner_buffer);
            ASSERT_TRUE(view_buffer);
            EXPECT_EQ(owner_buffer, view_buffer);
            EXPECT_EQ(owner_buffer->data(), view_buffer->data());
            EXPECT_EQ(static_cast<const void*>(owner_buffer->data()), owner_tensor.data());
            EXPECT_EQ(owner_buffer->size(), owner_tensor.get_byte_size());
            EXPECT_EQ(view_buffer->size(), view_tensor.get_byte_size());
            EXPECT_EQ(original.request_shared_weight_source_buffer(view_uid, ov::element::u8, {2, 16}, "NPU"),
                      owner_buffer);
            EXPECT_EQ(m_context->host_allocations(), allocations_before + 1);
        }

        std::stringstream stream;
        ov::npuw::s11n::write(stream, original);
        if (with_context) {
            EXPECT_EQ(stream.str(), legacy_payload);
        } else {
            legacy_payload = stream.str();
        }
        auto restored_context = with_context ? std::make_shared<ov::weight_sharing::Context>() : nullptr;
        Bank restored(m_core, "", "round-trip-restored", restored_context);
        ov::npuw::s11n::read(stream, restored);
        const auto owner = restored.get(owner_uid, "NPU");
        const auto view = restored.get(view_uid, "NPU");
        const auto expected = make_bytes({4, 8});
        EXPECT_EQ(owner.get_shape(), (ov::Shape{4, 8}));
        EXPECT_EQ(view.get_shape(), (ov::Shape{2, 16}));
        EXPECT_EQ(std::memcmp(owner.data(), expected.data(), expected.size()), 0);
        EXPECT_EQ(std::memcmp(view.data(), expected.data(), expected.size()), 0);
        if (context) {
            const auto context_ids = original.context_ids(owner_uid);
            ASSERT_TRUE(context_ids);
            auto& metadata = context->m_weight_registry.at(context_ids->first);
            const auto saved_metadata = metadata;
            metadata.clear();
            std::stringstream missing_metadata;
            EXPECT_THROW(ov::npuw::s11n::write(missing_metadata, original), ov::Exception);
            metadata = saved_metadata;
            context->m_runtime_sources.erase(context_ids->first);
            std::stringstream invalid;
            EXPECT_THROW(ov::npuw::s11n::write(invalid, original), ov::Exception);
        }
    }
}

TEST_F(WeightsBankAliasTest, SharedSourcesPreserveInterleavedUIDsInLegacyPayload) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    InspectableWeightsBank shared(m_core, "", "shared", context);
    Bank legacy(m_core, "", "legacy");
    const auto first = make_u8_const({4, 8});
    const auto second = make_u8_const({4, 8});
    std::memset(const_cast<void*>(second->get_data_ptr()), 0xAB, second->get_byte_size());
    const std::vector<std::shared_ptr<ov::op::v0::Constant>> constants{
        first,
        second,
        reshape_const(first, {2, 16}),
        reshape_const(second, {8, 4}),
    };
    std::vector<int64_t> uids;
    for (const auto& constant : constants) {
        const auto uid = shared.registerLT(LazyTensor(constant), "NPU");
        EXPECT_EQ(legacy.registerLT(LazyTensor(constant), "NPU"), uid);
        uids.push_back(uid);
    }
    shared.evaluate_and_allocate();
    legacy.evaluate_and_allocate();
    ASSERT_EQ(context->m_runtime_sources.size(), 2u);
    EXPECT_EQ(shared.context_ids(uids[0]), shared.context_ids(uids[2]));
    EXPECT_EQ(shared.context_ids(uids[1]), shared.context_ids(uids[3]));
    EXPECT_NE(shared.context_ids(uids[0]), shared.context_ids(uids[1]));

    std::stringstream shared_payload;
    std::stringstream legacy_payload;
    ov::npuw::s11n::write(shared_payload, shared);
    ov::npuw::s11n::write(legacy_payload, legacy);
    EXPECT_EQ(shared_payload.str(), legacy_payload.str());
    for (const bool with_context : {false, true}) {
        SCOPED_TRACE(with_context);
        auto restored_context = with_context ? std::make_shared<ov::weight_sharing::Context>() : nullptr;
        Bank restored(m_core, "", "restored", restored_context);
        std::stringstream input(shared_payload.str());
        ov::npuw::s11n::read(input, restored);
        for (std::size_t i = 0; i < uids.size(); ++i) {
            const auto tensor = restored.get(uids[i], "NPU");
            EXPECT_EQ(tensor.get_shape(), constants[i]->get_shape());
            EXPECT_EQ(std::memcmp(tensor.data(), constants[i]->get_data_ptr(), tensor.get_byte_size()), 0);
        }
    }
}

TEST_F(WeightsBankAliasTest, ContextSerializationSortsDevicesAndSharedUIDs) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    InspectableWeightsBank bank(m_core, "", "sorted-context", context);
    const auto first = make_u8_const({4, 8});
    const auto second = make_u8_const({4, 8});
    const auto first_uid = bank.registerLT(LazyTensor(first), "NPU.1");
    const auto second_uid = bank.registerLT(LazyTensor(second), "NPU.0");
    const auto first_view_uid = bank.registerLT(LazyTensor(reshape_const(first, {2, 16})), "NPU.1");
    const auto second_view_uid = bank.registerLT(LazyTensor(reshape_const(second, {8, 4})), "NPU.0");
    bank.evaluate_and_allocate();
    ASSERT_EQ(context->m_runtime_sources.size(), 2u);

    std::stringstream serialized;
    ov::npuw::s11n::write(serialized, bank);
    auto stream = ov::npuw::orc::Stream::reader(serialized);
    std::size_t device_count = 0;
    stream & device_count;
    ASSERT_EQ(device_count, 2u);
    for (const auto& expected :
         {std::make_pair(std::string("NPU.0"), std::vector<int64_t>{second_uid, second_view_uid}),
          std::make_pair(std::string("NPU.1"), std::vector<int64_t>{first_uid, first_view_uid})}) {
        std::string device;
        std::size_t count = 0;
        stream & device & count;
        EXPECT_EQ(device, expected.first);
        ASSERT_EQ(count, expected.second.size());
        for (const auto expected_uid : expected.second) {
            int64_t uid = -1;
            ov::Tensor tensor;
            stream & uid & tensor;
            EXPECT_EQ(uid, expected_uid);
            EXPECT_EQ(tensor.get_shape(), bank.get(uid, device).get_shape());
            EXPECT_EQ(std::memcmp(tensor.data(), bank.get(uid, device).data(), tensor.get_byte_size()), 0);
        }
    }
}

TEST_F(WeightsBankAliasTest, PendingViewIsNotSerializedUntilItIsRegisteredInContext) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    Bank bank(m_core, "", "pending-view", context);
    const auto base = make_u8_const({4, 8});
    const auto owner_uid = bank.registerLT(LazyTensor(base), "NPU");
    bank.evaluate_and_allocate();
    const auto view_uid = bank.registerLT(LazyTensor(reshape_const(base, {2, 16})), "NPU");

    const auto serialized_count = [&] {
        std::stringstream serialized;
        ov::npuw::s11n::write(serialized, bank);
        auto stream = ov::npuw::orc::Stream::reader(serialized);
        std::size_t devices = 0;
        std::string device;
        std::size_t count = 0;
        stream & devices & device & count;
        EXPECT_EQ(devices, 1u);
        EXPECT_EQ(device, "NPU");
        return count;
    };
    EXPECT_EQ(serialized_count(), 1u);
    bank.evaluate_and_allocate();
    EXPECT_EQ(serialized_count(), 2u);
    EXPECT_EQ(bank.get(owner_uid, "NPU").data(), bank.get(view_uid, "NPU").data());
}
