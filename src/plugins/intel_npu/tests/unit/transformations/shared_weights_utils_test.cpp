// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "shared_weights_assigner.hpp"
#include "shared_weights_context_extractor.hpp"
#include "shared_weights_producer.hpp"

namespace {

using SharedConstant = ov::intel_npu::transformations::SharedConstant;
using PartitionedConstants = ov::intel_npu::transformations::PartitionedConstants;
using SharedSourcesWithConstants = ov::intel_npu::transformations::SharedSourcesWithConstants;

std::shared_ptr<ov::Model> make_test_model(
    size_t element_count,
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>>& by_name) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{element_count});

    std::vector<uint8_t> data_a(element_count, 1);
    std::vector<uint8_t> data_b(element_count, 2);
    std::vector<uint8_t> data_c(element_count, 3);

    auto c1 = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{element_count}, data_a);
    auto c2 = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{element_count}, data_b);
    auto c3 = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{element_count}, data_c);

    c1->set_friendly_name("c1");
    c2->set_friendly_name("c2");
    c3->set_friendly_name("c3");

    by_name["c1"] = c1;
    by_name["c2"] = c2;
    by_name["c3"] = c3;

    auto add1 = std::make_shared<ov::op::v1::Add>(input, c1);
    auto add2 = std::make_shared<ov::op::v1::Add>(add1, c2);
    auto mul = std::make_shared<ov::op::v1::Multiply>(add2, c3);

    auto result = std::make_shared<ov::op::v0::Result>(mul);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> collect_named_constants(
    const std::shared_ptr<ov::Model>& model) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> result;
    for (const auto& op : model->get_ops()) {
        auto constant = std::dynamic_pointer_cast<ov::op::v0::Constant>(op);
        if (!constant) {
            continue;
        }
        result[constant->get_friendly_name()] = constant;
    }
    return result;
}

ov::intel_npu::transformations::SharedWeightsAssigner::Options make_options(
    std::optional<size_t> max_source_size = std::nullopt) {
    ov::intel_npu::transformations::SharedWeightsAssigner::Options options;
    options.single_weight_shared_source_size_max = max_source_size;
    options.preserve_weightless_cache_attr = true;
    options.source_id_generator = [id = static_cast<ov::weight_sharing::DataID>(100)]() mutable {
        return id++;
    };
    return options;
}

// A weights file mapped like the IR frontend does with mmap: the model constants view regions of the mapping.
class MappedWeightsFile {
public:
    // suffix distinguishes the files of a test which maps more than one
    explicit MappedWeightsFile(const std::vector<uint8_t>& content, const std::string& suffix = "") {
        const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_path = std::filesystem::temp_directory_path() /
                 (std::string("npu_shared_weights_") + test_info->test_suite_name() + "_" + test_info->name() + suffix +
                  ".bin");
        {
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
    std::shared_ptr<ov::op::v0::Constant> make_constant(const ov::element::Type& type,
                                                        const ov::Shape& shape,
                                                        size_t offset,
                                                        const std::string& name) const {
        const auto byte_size = ov::shape_size(shape) * type.size();
        auto region =
            std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(m_weights->data_as<char>() + offset,
                                                                                   byte_size,
                                                                                   m_weights);
        auto constant = std::make_shared<ov::op::v0::Constant>(type, shape, region);
        constant->set_friendly_name(name);
        return constant;
    }

    ov::weight_sharing::DataID get_source_id() const {
        return m_mapped->get_id().value_or(ov::weight_sharing::invalid_source_id);
    }

    const char* data() const {
        return m_weights->data_as<char>();
    }

private:
    std::filesystem::path m_path;
    std::shared_ptr<ov::MappedMemory> m_mapped;
    std::shared_ptr<ov::AlignedBuffer> m_weights;
};

std::vector<uint8_t> make_file_content(size_t size) {
    std::vector<uint8_t> content(size);
    for (size_t i = 0; i < size; ++i) {
        content[i] = static_cast<uint8_t>(i % 251);
    }
    return content;
}

// input -> Add(c) for each constant -> Result
std::shared_ptr<ov::Model> make_model_with_constants(
    const std::vector<std::shared_ptr<ov::op::v0::Constant>>& constants) {
    auto input =
        std::make_shared<ov::op::v0::Parameter>(constants.front()->get_element_type(), constants.front()->get_shape());
    std::shared_ptr<ov::Node> last = input;
    for (const auto& constant : constants) {
        last = std::make_shared<ov::op::v1::Add>(last, constant);
    }
    auto result = std::make_shared<ov::op::v0::Result>(last);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

// The mapped model: two page-aligned constants and one unaligned constant of a page each, and one heap constant
struct MappedModel {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::op::v0::Constant> aligned_first;
    std::shared_ptr<ov::op::v0::Constant> aligned_second;
    std::shared_ptr<ov::op::v0::Constant> unaligned;
    std::shared_ptr<ov::op::v0::Constant> heap;
};

MappedModel make_mapped_model(const MappedWeightsFile& file, size_t page_size) {
    MappedModel mapped;
    const ov::Shape shape{page_size};
    mapped.aligned_first = file.make_constant(ov::element::u8, shape, 0, "aligned_first");
    mapped.aligned_second = file.make_constant(ov::element::u8, shape, page_size, "aligned_second");
    mapped.unaligned = file.make_constant(ov::element::u8, shape, 2 * page_size + 2, "unaligned");
    mapped.heap = ov::op::v0::Constant::create(ov::element::u8, shape, std::vector<uint8_t>(page_size, 7));
    mapped.heap->set_friendly_name("heap");
    mapped.model =
        make_model_with_constants({mapped.aligned_first, mapped.aligned_second, mapped.unaligned, mapped.heap});
    return mapped;
}

TEST(SharedWeightsAssignerTest, OptionsDefaultToNoSharedSourceSizeLimit) {
    const ov::intel_npu::transformations::SharedWeightsAssigner::Options options{};
    EXPECT_FALSE(options.single_weight_shared_source_size_max.has_value());
}

TEST(SharedWeightsAssignerTest, EmptySourceSizeLimitUsesOneSourcePerConstant) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    const size_t model_constants_count = original_by_name.size();

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);

    ASSERT_EQ(collect_result.partitioned_constants.size(), model_constants_count);
    ASSERT_EQ(collect_result.statistic.partition_constant_counts.size(), model_constants_count);
    for (const auto count : collect_result.statistic.partition_constant_counts) {
        EXPECT_EQ(count, 1u);
    }

    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));
    ASSERT_EQ(shared_sources_with_constants.size(), model_constants_count);
    for (const auto& [source, constants] : shared_sources_with_constants) {
        EXPECT_EQ(source->size(), page_size);
        ASSERT_EQ(constants.size(), 1u);
        // Single constant per source: its offset (constant ID) is always 0.
        EXPECT_EQ(constants.front()->get_data_ptr(), source->data_as<char>());
        EXPECT_EQ(ov::weight_sharing::Extension::get_constant_source_buffer(*constants.front()), source);
    }
}

TEST(SharedWeightsAssignerTest, EmptySourceSizeLimitSharesLargeConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    // A constant bigger than any small explicit limit is still shared when no limit is set.
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size * 4, original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner limited(make_options(page_size));
    EXPECT_EQ(limited.collect_and_partition(model).statistic.constant_cannot_be_shared_count, original_by_name.size());

    ov::intel_npu::transformations::SharedWeightsAssigner unlimited(make_options());
    auto result = unlimited.collect_and_partition(model);
    EXPECT_EQ(result.statistic.constant_cannot_be_shared_count, 0u);
    EXPECT_EQ(result.partitioned_constants.size(), original_by_name.size());
}

TEST(SharedWeightsAssignerTest, ExplicitMaxLimitPacksAllConstantsIntoOneSource) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options(std::numeric_limits<size_t>::max()));
    auto collect_result = assigner.collect_and_partition(model);
    ASSERT_EQ(collect_result.partitioned_constants.size(), 1u);
    EXPECT_EQ(collect_result.partitioned_constants.front().size(), original_by_name.size());
}

TEST(SharedWeightsAssignerTest, ZeroSourceSizeLimitIsRejected) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(static_cast<size_t>(ov::util::get_system_page_size()), original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options(0));
    EXPECT_THROW(assigner.collect_and_partition(model), ov::Exception);
}

TEST(SharedWeightsAssignerTest, OriginalConstantsAreReleasedAfterMutation) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    std::vector<std::weak_ptr<ov::op::v0::Constant>> originals;
    for (const auto& [name, constant] : original_by_name) {
        originals.push_back(constant);
    }
    original_by_name.clear();

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);
    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));

    EXPECT_TRUE(collect_result.partitioned_constants.empty());
    for (const auto& original : originals) {
        EXPECT_TRUE(original.expired());
    }
}

TEST(SharedWeightsAssignerTest, CollectAndPartitionProvidesStatsWithoutMutation) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    const size_t model_constants_count = original_by_name.size();

    size_t expected_constant_partition_count = (model_constants_count - 1);
    ov::intel_npu::transformations::SharedWeightsAssigner assigner(
        make_options(expected_constant_partition_count * page_size));
    auto collect_result = assigner.collect_and_partition(model);

    ASSERT_EQ(collect_result.statistic.collected_constants_count, model_constants_count);
    ASSERT_EQ(collect_result.statistic.partition_constant_counts.size(), expected_constant_partition_count);
    ASSERT_EQ(collect_result.statistic.partition_constant_counts[0], (model_constants_count - 1));
    ASSERT_EQ(collect_result.statistic.partition_constant_counts[1], 1u);
    ASSERT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 0u);
    ASSERT_EQ(collect_result.statistic.total_shared_constant_bytes, model_constants_count * page_size);
    ASSERT_EQ(collect_result.statistic.total_non_shared_constant_bytes_released, model_constants_count * page_size);

    auto current_by_name = collect_named_constants(model);
    ASSERT_EQ(current_by_name.size(), model_constants_count);
    for (auto& [name, constant] : current_by_name) {
        ASSERT_EQ(constant.get(), original_by_name.at(name).get());
    }
}

TEST(SharedWeightsAssignerTest, StatisticViewNamesValuesAfterVariables) {
    ov::intel_npu::transformations::SharedWeightsAssigner::Statistic statistic;
    statistic.partition_constant_counts = {2, 1};
    statistic.collected_constants_count = 3;
    statistic.constant_cannot_be_shared_count = 4;
    statistic.total_shared_constant_bytes = 5u << 20;
    statistic.total_non_shared_constant_bytes_released = 6u << 20;
    statistic.already_shared_constants_count = 7;
    statistic.total_already_shared_constant_bytes = 8u << 20;

    const auto view = statistic.make_view();

    const std::unordered_map<std::string, size_t> expected = {
        {"partition_constant_counts.size", 2},
        {"collected_constants_count", 3},
        {"constant_cannot_be_shared_count", 4},
        {"total_shared_constant_bytes", 5u << 20},
        {"total_non_shared_constant_bytes_released", 6u << 20},
        {"already_shared_constants_count", 7},
        {"total_already_shared_constant_bytes", 8u << 20}};
    EXPECT_EQ(view.values, expected);
    // Sorted by name, the byte totals in MiB
    EXPECT_EQ(view.to_string(),
              "already_shared_constants_count: 7\n"
              "collected_constants_count: 3\n"
              "constant_cannot_be_shared_count: 4\n"
              "partition_constant_counts.size: 2\n"
              "total_already_shared_constant_bytes: 8 MiB\n"
              "total_non_shared_constant_bytes_released: 6 MiB\n"
              "total_shared_constant_bytes: 5 MiB\n");
}

TEST(SharedWeightsAssignerTest, MutateModelWithConstantSharingReturnsExpectedBuffers) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    const size_t model_constants_count = original_by_name.size();

    const size_t expected_constant_partition_count = model_constants_count - 1;
    ov::intel_npu::transformations::SharedWeightsAssigner assigner(
        make_options(expected_constant_partition_count * page_size));
    auto collect_result = assigner.collect_and_partition(model);
    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));

    ASSERT_EQ(shared_sources_with_constants.size(), expected_constant_partition_count);
    EXPECT_EQ(shared_sources_with_constants[0].first->size(), (model_constants_count - 1) * page_size);
    EXPECT_EQ(shared_sources_with_constants[1].first->size(), page_size);
    EXPECT_EQ(shared_sources_with_constants[0].second.size(), model_constants_count - 1);
    EXPECT_EQ(shared_sources_with_constants[1].second.size(), 1u);

    // All returned constants should point inside their partition buffer ranges.
    for (const auto& [source, shared_constants] : shared_sources_with_constants) {
        const auto source_begin = reinterpret_cast<uintptr_t>(source->data_as<char>());
        const auto source_end = source_begin + source->size();
        for (const auto& shared_constant : shared_constants) {
            const auto data_begin = reinterpret_cast<uintptr_t>(shared_constant->get_data_ptr());
            const auto data_end = data_begin + shared_constant->get_byte_size();
            EXPECT_GE(data_begin, source_begin);
            EXPECT_LE(data_end, source_end);
        }
    }

    auto mutated_by_name = collect_named_constants(model);
    ASSERT_EQ(mutated_by_name.size(), model_constants_count);
    for (auto& [name, constant] : mutated_by_name) {
        ASSERT_NE(constant.get(), original_by_name.at(name).get());
    }

    auto model_context =
        ov::intel_npu::transformations::SharedWeightsContextExtractor::extract_weight_sharing_context(model);
    ASSERT_EQ(model_context->m_runtime_sources.size(), expected_constant_partition_count);
    EXPECT_TRUE(model_context->m_cache_sources.empty());
    size_t model_context_constant_count = 0;
    for (const auto& registry_entry : model_context->m_weight_registry) {
        model_context_constant_count += registry_entry.second.size();
    }
    EXPECT_EQ(model_context_constant_count, model_constants_count);

    auto shared_sources_context =
        ov::intel_npu::transformations::SharedWeightsContextExtractor::extract_weight_sharing_context(
            shared_sources_with_constants,
            ov::intel_npu::transformations::AlreadySharedConstants{});
    ASSERT_EQ(shared_sources_context->m_runtime_sources.size(), expected_constant_partition_count);
    EXPECT_TRUE(shared_sources_context->m_cache_sources.empty());
    size_t shared_sources_constant_count = 0;
    for (const auto& registry_entry : shared_sources_context->m_weight_registry) {
        shared_sources_constant_count += registry_entry.second.size();
    }
    EXPECT_EQ(shared_sources_constant_count, model_constants_count);
}

TEST(SharedWeightsAssignerTest, StringConstantsAreNotShared) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    // Enough strings for the constant's byte size to reach a full page, so only the type can reject it.
    const size_t string_count = page_size / sizeof(std::string) + 1;
    auto string_constant = ov::op::v0::Constant::create(ov::element::string,
                                                        ov::Shape{string_count},
                                                        std::vector<std::string>(string_count, "text"));
    auto result = std::make_shared<ov::op::v0::Result>(string_constant);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{});

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options(std::numeric_limits<size_t>::max()));
    auto collect_result = assigner.collect_and_partition(model);

    EXPECT_EQ(collect_result.statistic.collected_constants_count, 0u);
    EXPECT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 1u);
    EXPECT_TRUE(collect_result.partitioned_constants.empty());
}

TEST(SharedWeightsProducerTest, EmptyPropertyDoesNotMutateModel) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(static_cast<size_t>(ov::util::get_system_page_size()), original_by_name);

    auto [sources, context, statistics] =
        ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(model, ov::Any{});

    EXPECT_TRUE(sources.empty());
    EXPECT_EQ(context, nullptr);
    EXPECT_TRUE(statistics.values.empty());
    auto current_by_name = collect_named_constants(model);
    for (const auto& [name, constant] : original_by_name) {
        EXPECT_EQ(current_by_name.at(name), constant);
    }
}

TEST(SharedWeightsProducerTest, ReturnsSourcesAndContextForSharedConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);

    auto [sources, context, statistics] =
        ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(model, std::string("NPU"));

    // The producer does not set a per-source limit, so every constant gets its own source.
    ASSERT_EQ(sources.size(), original_by_name.size());
    // REQUIREMENT: the result reports the statistics of the assignment
    EXPECT_EQ(statistics.values.at("collected_constants_count"), original_by_name.size());
    EXPECT_EQ(statistics.values.at("partition_constant_counts.size"), sources.size());
    EXPECT_EQ(statistics.values.at("already_shared_constants_count"), 0u);
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->m_runtime_sources.size(), sources.size());
    for (const auto& source : sources) {
        EXPECT_EQ(source->size(), page_size);
        const auto source_id = source->get_descriptor()->get_id();
        EXPECT_EQ(context->m_runtime_sources.at(source_id).m_weights.lock(), source);
        ASSERT_EQ(context->m_weight_registry.count(source_id), 1u);
        EXPECT_EQ(context->m_weight_registry.at(source_id).size(), 1u);
    }

    auto current_by_name = collect_named_constants(model);
    ASSERT_EQ(current_by_name.size(), original_by_name.size());
    for (const auto& [name, original] : original_by_name) {
        const auto& constant = current_by_name.at(name);
        EXPECT_NE(constant, original);
        const auto source_buffer = ov::weight_sharing::Extension::get_constant_source_buffer(*constant);
        EXPECT_NE(std::find(sources.begin(), sources.end(), source_buffer), sources.end());
    }
}

TEST(SharedWeightsProducerTest, RejectsNonStringProperty) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(static_cast<size_t>(ov::util::get_system_page_size()), original_by_name);

    EXPECT_THROW(ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(model, 123), ov::Exception);
}

TEST(SharedWeightsAssignerTest, PageAlignedMappedConstantsAreSharedWithoutCopy) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(4 * page_size));
    ASSERT_NE(file.get_source_id(), ov::weight_sharing::invalid_source_id);
    auto mapped = make_mapped_model(file, page_size);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(mapped.model);

    // REQUIREMENT: the page-aligned mapped constants are reported with their mapping, its ID and their offset in it
    ASSERT_EQ(collect_result.already_shared_constants.size(), 2u);
    std::unordered_map<std::string, ov::intel_npu::transformations::AlreadySharedConstant> already_shared_by_name;
    for (const auto& already_shared : collect_result.already_shared_constants) {
        already_shared_by_name[already_shared.constant->get_friendly_name()] = already_shared;
    }
    const auto& first = already_shared_by_name.at("aligned_first");
    const auto& second = already_shared_by_name.at("aligned_second");
    EXPECT_EQ(first.constant, mapped.aligned_first);
    EXPECT_EQ(second.constant, mapped.aligned_second);
    EXPECT_EQ(first.source_id, file.get_source_id());
    EXPECT_EQ(second.source_id, file.get_source_id());
    EXPECT_EQ(first.constant_id, 0u);
    EXPECT_EQ(second.constant_id, page_size);
    ASSERT_NE(first.source, nullptr);
    ASSERT_NE(second.source, nullptr);
    EXPECT_EQ(first.source->data_as<char>(), file.data());
    EXPECT_EQ(second.source->data_as<char>(), file.data());

    // REQUIREMENT: the unaligned mapped constant and the heap constant are copied
    std::vector<std::string> copied_names;
    for (const auto& partition : collect_result.partitioned_constants) {
        for (const auto& constant : partition) {
            copied_names.push_back(constant->get_friendly_name());
        }
    }
    std::sort(copied_names.begin(), copied_names.end());
    EXPECT_EQ(copied_names, (std::vector<std::string>{"heap", "unaligned"}));

    EXPECT_EQ(collect_result.statistic.collected_constants_count, 4u);
    EXPECT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 0u);
    EXPECT_EQ(collect_result.statistic.already_shared_constants_count, 2u);
    EXPECT_EQ(collect_result.statistic.total_already_shared_constant_bytes, 2 * page_size);
    EXPECT_EQ(collect_result.statistic.total_shared_constant_bytes, 2 * page_size);
}

TEST(SharedWeightsAssignerTest, SourceSizeLimitDoesNotApplyToPageAlignedMappedConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(4 * page_size));
    // Two pages, page-aligned: not copied, so a one-page source limit does not reject it
    auto big_aligned = file.make_constant(ov::element::u8, ov::Shape{2 * page_size}, page_size, "big_aligned");
    auto big_unaligned = file.make_constant(ov::element::u8, ov::Shape{2 * page_size}, 1, "big_unaligned");
    auto model = make_model_with_constants({big_aligned, big_unaligned});

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options(page_size));
    auto collect_result = assigner.collect_and_partition(model);

    ASSERT_EQ(collect_result.already_shared_constants.size(), 1u);
    EXPECT_EQ(collect_result.already_shared_constants.front().constant, big_aligned);
    EXPECT_TRUE(collect_result.partitioned_constants.empty());
    EXPECT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 1u);
}

TEST(SharedWeightsAssignerTest, HeapConstantsAreNeverAlreadyShared) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);

    EXPECT_TRUE(collect_result.already_shared_constants.empty());
    EXPECT_EQ(collect_result.statistic.already_shared_constants_count, 0u);
    EXPECT_EQ(collect_result.partitioned_constants.size(), original_by_name.size());
}

TEST(SharedWeightsAssignerTest, MutationKeepsPageAlignedMappedConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(4 * page_size));
    auto mapped = make_mapped_model(file, page_size);
    const std::vector<uint8_t> unaligned_data(
        static_cast<const uint8_t*>(mapped.unaligned->get_data_ptr()),
        static_cast<const uint8_t*>(mapped.unaligned->get_data_ptr()) + page_size);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(mapped.model);
    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));
    ASSERT_EQ(shared_sources_with_constants.size(), 2u);

    // REQUIREMENT: the page-aligned mapped constants stay in the model as they are, viewing the mapping
    auto current_by_name = collect_named_constants(mapped.model);
    EXPECT_EQ(current_by_name.at("aligned_first"), mapped.aligned_first);
    EXPECT_EQ(current_by_name.at("aligned_second"), mapped.aligned_second);
    EXPECT_EQ(current_by_name.at("aligned_first")->get_data_ptr(), file.data());
    EXPECT_EQ(current_by_name.at("aligned_second")->get_data_ptr(), file.data() + page_size);

    // REQUIREMENT: the unaligned mapped constant is replaced by a page-aligned copy outside of the mapping
    const auto& unaligned_copy = current_by_name.at("unaligned");
    EXPECT_NE(unaligned_copy, mapped.unaligned);
    const auto copy_ptr = reinterpret_cast<std::uintptr_t>(unaligned_copy->get_data_ptr());
    EXPECT_EQ(copy_ptr % page_size, 0u);
    EXPECT_EQ(std::memcmp(unaligned_copy->get_data_ptr(), unaligned_data.data(), page_size), 0);
    EXPECT_NE(current_by_name.at("heap"), mapped.heap);
}

TEST(SharedWeightsAssignerTest, ContextRegistersCopiedAndPageAlignedMappedConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(4 * page_size));
    auto mapped = make_mapped_model(file, page_size);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(mapped.model);
    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));
    auto context = ov::intel_npu::transformations::SharedWeightsContextExtractor::extract_weight_sharing_context(
        shared_sources_with_constants,
        collect_result.already_shared_constants);
    ASSERT_NE(context, nullptr);

    // REQUIREMENT: the copied constants' sources are runtime sources, as without mapped constants
    ASSERT_EQ(context->m_runtime_sources.size(), shared_sources_with_constants.size());
    for (const auto& [source, constants] : shared_sources_with_constants) {
        const auto source_id = source->get_descriptor()->get_id();
        EXPECT_EQ(context->m_runtime_sources.at(source_id).m_weights.lock(), source);
        EXPECT_EQ(context->m_weight_registry.at(source_id).size(), constants.size());
    }

    // REQUIREMENT: the mapping is the single cache source, both page-aligned constants are registered in it
    ASSERT_EQ(context->m_cache_sources.size(), 1u);
    const auto mapping = ov::weight_sharing::get_source_buffer(*context, file.get_source_id());
    ASSERT_NE(mapping, nullptr);
    EXPECT_EQ(mapping->data_as<char>(), file.data());
    const auto& mapped_constants = context->m_weight_registry.at(file.get_source_id());
    ASSERT_EQ(mapped_constants.size(), 2u);
    EXPECT_EQ(mapped_constants.at(0).m_offset, 0u);
    EXPECT_EQ(mapped_constants.at(page_size).m_offset, page_size);
    EXPECT_EQ(mapped_constants.at(page_size).m_size, page_size);
    EXPECT_EQ(mapped_constants.at(page_size).m_type, ov::element::u8);

    // REQUIREMENT: a page-aligned constant resolves through the context to its own data, no copy
    const auto second = ov::weight_sharing::get_buffer(*context, file.get_source_id(), page_size);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->data_as<char>(), mapped.aligned_second->get_data_ptr());
}

TEST(SharedWeightsAssignerTest, Bf16ConstantsAreNotSharedWithNpu) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    const size_t element_count = page_size / ov::element::bf16.size();
    auto bf16_constant = ov::op::v0::Constant::create(ov::element::bf16,
                                                      ov::Shape{element_count},
                                                      std::vector<float>(element_count, 1.0f));
    auto model = make_model_with_constants({bf16_constant});

    auto options = make_options();
    options.shared_device_contexts = {"GPU"};
    ov::intel_npu::transformations::SharedWeightsAssigner gpu_only(options);
    EXPECT_EQ(gpu_only.collect_and_partition(model).statistic.collected_constants_count, 1u);

    // NPUW converts bf16 weights to f16: sharing them with the NPU would be useless
    options.shared_device_contexts = {"NPU", " GPU"};
    ov::intel_npu::transformations::SharedWeightsAssigner with_npu(options);
    auto collect_result = with_npu.collect_and_partition(model);
    EXPECT_EQ(collect_result.statistic.collected_constants_count, 0u);
    EXPECT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 1u);
}

TEST(SharedWeightsProducerTest, RegistersPageAlignedMappedConstantsInContext) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(4 * page_size));
    auto mapped = make_mapped_model(file, page_size);

    auto [sources, context, statistics] =
        ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(mapped.model, std::string("NPU,GPU"));

    // REQUIREMENT: only the unaligned and the heap constants are copied
    ASSERT_EQ(sources.size(), 2u);
    EXPECT_EQ(statistics.values.at("partition_constant_counts.size"), sources.size());
    EXPECT_GT(statistics.values.at("already_shared_constants_count"), 0u);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(context->m_runtime_sources.size(), sources.size());

    // REQUIREMENT: the mapping is registered in the context while the model holds its constants
    ASSERT_EQ(context->m_cache_sources.size(), 1u);
    const auto mapping = ov::weight_sharing::get_source_buffer(*context, file.get_source_id());
    ASSERT_NE(mapping, nullptr);
    EXPECT_EQ(mapping->data_as<char>(), file.data());
    EXPECT_EQ(context->m_weight_registry.at(file.get_source_id()).size(), 2u);

    auto current_by_name = collect_named_constants(mapped.model);
    EXPECT_EQ(current_by_name.at("aligned_first"), mapped.aligned_first);
    EXPECT_EQ(current_by_name.at("aligned_second"), mapped.aligned_second);
    EXPECT_NE(current_by_name.at("unaligned"), mapped.unaligned);
    EXPECT_NE(current_by_name.at("heap"), mapped.heap);
}

TEST(SharedWeightsAssignerTest, PageAlignedMappedConstantsBelowPageSizeAreNotShared) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(2 * page_size));
    // Page-aligned in the mapping but smaller than a page: not eligible for sharing at all
    auto small_aligned = file.make_constant(ov::element::u8, ov::Shape{page_size / 2}, page_size, "small_aligned");
    auto model = make_model_with_constants({small_aligned});

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);

    // REQUIREMENT: the alignment does not bypass the eligibility rules: the constant is neither shared nor copied
    EXPECT_TRUE(collect_result.already_shared_constants.empty());
    EXPECT_TRUE(collect_result.partitioned_constants.empty());
    EXPECT_EQ(collect_result.statistic.collected_constants_count, 0u);
    EXPECT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 1u);
    EXPECT_EQ(collect_result.statistic.already_shared_constants_count, 0u);
    EXPECT_EQ(collect_result.statistic.total_already_shared_constant_bytes, 0u);
}

TEST(SharedWeightsAssignerTest, PageAlignedMappedBf16ConstantsAreNotSharedWithNpu) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(2 * page_size));
    const ov::Shape shape{page_size / ov::element::bf16.size()};
    auto bf16_aligned = file.make_constant(ov::element::bf16, shape, page_size, "bf16_aligned");
    auto model = make_model_with_constants({bf16_aligned});

    // REQUIREMENT: without the NPU the page-aligned bf16 constant is shared as it is
    auto options = make_options();
    options.shared_device_contexts = {"GPU"};
    ov::intel_npu::transformations::SharedWeightsAssigner gpu_only(options);
    auto gpu_result = gpu_only.collect_and_partition(model);
    ASSERT_EQ(gpu_result.already_shared_constants.size(), 1u);
    EXPECT_EQ(gpu_result.already_shared_constants.front().constant, bf16_aligned);
    EXPECT_EQ(gpu_result.already_shared_constants.front().constant_id, page_size);

    // REQUIREMENT: with the NPU it is not shared at all, although it is page-aligned (NPUW converts it to f16)
    options.shared_device_contexts = {"NPU", "GPU"};
    ov::intel_npu::transformations::SharedWeightsAssigner with_npu(options);
    auto npu_result = with_npu.collect_and_partition(model);
    EXPECT_TRUE(npu_result.already_shared_constants.empty());
    EXPECT_TRUE(npu_result.partitioned_constants.empty());
    EXPECT_EQ(npu_result.statistic.constant_cannot_be_shared_count, 1u);
}

TEST(SharedWeightsAssignerTest, PageAlignedMappedConstantEndingAtMappingEndIsSharedWithoutCopy) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    const size_t file_size = 3 * page_size;
    MappedWeightsFile file(make_file_content(file_size));
    // The last two pages of the mapping: the constant ends exactly at the end of the mapping
    auto tail_aligned = file.make_constant(ov::element::u8, ov::Shape{2 * page_size}, page_size, "tail_aligned");
    auto model = make_model_with_constants({tail_aligned});

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);

    // REQUIREMENT: a constant reaching the end of the mapping is within it and shared without a copy
    ASSERT_EQ(collect_result.already_shared_constants.size(), 1u);
    const auto& already_shared = collect_result.already_shared_constants.front();
    EXPECT_EQ(already_shared.constant, tail_aligned);
    EXPECT_EQ(already_shared.constant_id, page_size);
    ASSERT_NE(already_shared.source, nullptr);
    EXPECT_EQ(already_shared.source->size(), file_size);
    EXPECT_TRUE(collect_result.partitioned_constants.empty());
    EXPECT_EQ(collect_result.statistic.total_already_shared_constant_bytes, 2 * page_size);
}

TEST(SharedWeightsAssignerTest, ContextRegistersEachMappingAsSeparateCacheSource) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile first_file(make_file_content(2 * page_size), "_first");
    MappedWeightsFile second_file(make_file_content(2 * page_size), "_second");
    ASSERT_NE(first_file.get_source_id(), ov::weight_sharing::invalid_source_id);
    ASSERT_NE(second_file.get_source_id(), ov::weight_sharing::invalid_source_id);
    ASSERT_NE(first_file.get_source_id(), second_file.get_source_id());
    const ov::Shape shape{page_size};
    auto from_first = first_file.make_constant(ov::element::u8, shape, page_size, "from_first");
    auto from_second = second_file.make_constant(ov::element::u8, shape, 0, "from_second");
    auto model = make_model_with_constants({from_first, from_second});

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);
    ASSERT_EQ(collect_result.already_shared_constants.size(), 2u);
    ASSERT_TRUE(collect_result.partitioned_constants.empty());
    auto context = ov::intel_npu::transformations::SharedWeightsContextExtractor::extract_weight_sharing_context(
        SharedSourcesWithConstants{},
        collect_result.already_shared_constants);
    ASSERT_NE(context, nullptr);

    // REQUIREMENT: nothing is copied, so there is no runtime source
    EXPECT_TRUE(context->m_runtime_sources.empty());

    // REQUIREMENT: each mapping is its own cache source, registering only the constant viewing it
    ASSERT_EQ(context->m_cache_sources.size(), 2u);
    const auto first_mapping = ov::weight_sharing::get_source_buffer(*context, first_file.get_source_id());
    const auto second_mapping = ov::weight_sharing::get_source_buffer(*context, second_file.get_source_id());
    ASSERT_NE(first_mapping, nullptr);
    ASSERT_NE(second_mapping, nullptr);
    EXPECT_EQ(first_mapping->data_as<char>(), first_file.data());
    EXPECT_EQ(second_mapping->data_as<char>(), second_file.data());
    const auto& first_constants = context->m_weight_registry.at(first_file.get_source_id());
    const auto& second_constants = context->m_weight_registry.at(second_file.get_source_id());
    ASSERT_EQ(first_constants.size(), 1u);
    ASSERT_EQ(second_constants.size(), 1u);
    EXPECT_EQ(first_constants.at(page_size).m_offset, page_size);
    EXPECT_EQ(second_constants.at(0).m_offset, 0u);

    // REQUIREMENT: each constant resolves through the context to its own data in its own mapping
    const auto first_buffer = ov::weight_sharing::get_buffer(*context, first_file.get_source_id(), page_size);
    const auto second_buffer = ov::weight_sharing::get_buffer(*context, second_file.get_source_id(), 0);
    ASSERT_NE(first_buffer, nullptr);
    ASSERT_NE(second_buffer, nullptr);
    EXPECT_EQ(first_buffer->data_as<char>(), from_first->get_data_ptr());
    EXPECT_EQ(second_buffer->data_as<char>(), from_second->get_data_ptr());
}

TEST(SharedWeightsProducerTest, EmptyPropertyKeepsPageAlignedMappedConstantsUnregistered) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    MappedWeightsFile file(make_file_content(4 * page_size));
    auto mapped = make_mapped_model(file, page_size);

    auto [sources, context, statistics] =
        ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(mapped.model, ov::Any{});

    // REQUIREMENT: sharing disabled: nothing is copied or registered, the mapped constants stay as they are
    EXPECT_TRUE(sources.empty());
    EXPECT_TRUE(statistics.values.empty());
    EXPECT_EQ(context, nullptr);
    auto current_by_name = collect_named_constants(mapped.model);
    EXPECT_EQ(current_by_name.at("aligned_first"), mapped.aligned_first);
    EXPECT_EQ(current_by_name.at("aligned_second"), mapped.aligned_second);
    EXPECT_EQ(current_by_name.at("unaligned"), mapped.unaligned);
    EXPECT_EQ(current_by_name.at("heap"), mapped.heap);
}

}  // namespace
