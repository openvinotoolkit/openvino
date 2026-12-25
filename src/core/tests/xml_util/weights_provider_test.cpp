// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/xml_util/weights_provider.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/util/mmap_object.hpp"

namespace ov::test {

namespace {
std::vector<uint8_t> make_sequence(size_t size) {
    std::vector<uint8_t> data(size);
    std::iota(data.begin(), data.end(), uint8_t{0});
    return data;
}

std::shared_ptr<ov::AlignedBuffer> make_aligned_buffer(size_t size) {
    auto buffer = std::make_shared<ov::AlignedBuffer>(size);
    std::iota(buffer->data_as<uint8_t>(), buffer->data_as<uint8_t>() + size, uint8_t{0});
    return buffer;
}

std::filesystem::path write_weights_file(size_t size) {
    const auto path = std::filesystem::path(ov::test::utils::generateTestFilePrefix() + "_weights_provider.bin");
    const auto data = make_sequence(size);
    std::ofstream os(path, std::ios::binary);
    os.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return path;
}
}  // namespace

TEST(WeightsProviderTest, buffer_provider_without_origin_has_empty_path) {
    const ov::util::BufferWeightsProvider provider(std::make_shared<ov::AlignedBuffer>(16));

    EXPECT_TRUE(provider.path().empty());
    EXPECT_EQ(provider.size(), 16u);
}

TEST(WeightsProviderTest, buffer_provider_keeps_origin_path) {
    const std::filesystem::path origin{"model.bin"};
    const ov::util::BufferWeightsProvider provider(std::make_shared<ov::AlignedBuffer>(16), origin);

    EXPECT_EQ(provider.path(), origin);
    EXPECT_EQ(provider.size(), 16u);
}

TEST(WeightsProviderTest, buffer_provider_origin_path_is_visible_through_the_interface) {
    const std::filesystem::path origin{"model.bin"};
    const std::shared_ptr<ov::util::WeightsProvider> provider =
        std::make_shared<ov::util::BufferWeightsProvider>(std::make_shared<ov::AlignedBuffer>(16), origin);

    EXPECT_EQ(provider->path(), origin);
}

TEST(WeightsProviderTest, buffer_provider_region_shares_memory_with_source) {
    auto buffer = make_aligned_buffer(16);
    ov::util::BufferWeightsProvider provider(buffer);

    const auto region = provider.make_region(4, 8);

    ASSERT_NE(region, nullptr);
    EXPECT_EQ(provider.size(), 16u);
    EXPECT_EQ(region->size(), 8u);
    EXPECT_EQ(region->data(), buffer->data() + 4);
}

TEST(WeightsProviderTest, buffer_provider_region_keeps_source_alive) {
    auto buffer = make_aligned_buffer(16);
    std::weak_ptr<ov::AlignedBuffer> weak_buffer = buffer;
    std::shared_ptr<ov::util::IMutableBuffer> region;
    {
        ov::util::BufferWeightsProvider provider(buffer);
        region = provider.make_region(0, 16);
    }

    buffer.reset();

    EXPECT_FALSE(weak_buffer.expired());
    EXPECT_EQ(region->data_as<uint8_t>()[15], 15);

    region.reset();
    EXPECT_TRUE(weak_buffer.expired());
}

TEST(WeightsProviderTest, buffer_provider_region_out_of_range_throws) {
    ov::util::BufferWeightsProvider provider(make_aligned_buffer(16));

    EXPECT_THROW(std::ignore = provider.make_region(17, 0), ov::Exception);
    EXPECT_THROW(std::ignore = provider.make_region(8, 9), ov::Exception);
}

TEST(WeightsProviderTest, buffer_provider_without_buffer_throws) {
    ov::util::BufferWeightsProvider provider(std::shared_ptr<ov::util::IMutableBuffer>{});

    EXPECT_THROW(std::ignore = provider.size(), ov::Exception);
    EXPECT_THROW(std::ignore = provider.make_region(0, 0), ov::Exception);
}

TEST(WeightsProviderTest, buffer_provider_over_non_aligned_buffer) {
    const auto path = write_weights_file(32);
    {
        const auto mapped = ov::load_mmap_object(path);
        ov::util::BufferWeightsProvider provider(mapped);

        const auto region = provider.make_region(8, 16);

        EXPECT_EQ(provider.size(), 32u);
        EXPECT_EQ(region->size(), 16u);
        EXPECT_EQ(region->data(), mapped->data() + 8);
        EXPECT_EQ(region->data_as<uint8_t>()[0], 8);
    }
    std::filesystem::remove(path);
}

TEST(WeightsProviderTest, constant_over_provider_region_shares_memory) {
    auto buffer = make_aligned_buffer(16);
    ov::util::BufferWeightsProvider provider(buffer);
    const auto region = provider.make_region(4, 8);

    const ov::op::v0::Constant constant(ov::element::u8, ov::Shape{8}, region);

    EXPECT_EQ(constant.get_data_ptr(), buffer->data() + 4);
    EXPECT_EQ(constant.get_vector<uint8_t>(), (std::vector<uint8_t>{4, 5, 6, 7, 8, 9, 10, 11}));
}

TEST(WeightsProviderTest, file_provider_reads_requested_region) {
    const auto path = write_weights_file(64);
    {
        ov::util::FileWeightsProvider provider(path);

        const auto region = provider.make_region(8, 16);

        EXPECT_EQ(provider.size(), 64u);
        EXPECT_EQ(provider.path(), path);
        ASSERT_EQ(region->size(), 16u);
        EXPECT_EQ(region->data_as<uint8_t>()[0], 8);
        EXPECT_EQ(region->data_as<uint8_t>()[15], 23);
    }
    std::filesystem::remove(path);
}

TEST(WeightsProviderTest, file_provider_reuses_loaded_region) {
    const auto path = write_weights_file(64);
    {
        ov::util::FileWeightsProvider provider(path);

        const auto first = provider.make_region(8, 16);
        const auto second = provider.make_region(8, 16);
        const auto other = provider.make_region(24, 16);

        EXPECT_EQ(first, second);
        EXPECT_NE(first->data(), other->data());
    }
    std::filesystem::remove(path);
}

TEST(WeightsProviderTest, file_provider_region_out_of_range_throws) {
    const auto path = write_weights_file(64);
    {
        ov::util::FileWeightsProvider provider(path);

        EXPECT_THROW(std::ignore = provider.make_region(65, 0), ov::Exception);
        EXPECT_THROW(std::ignore = provider.make_region(32, 33), ov::Exception);
    }
    std::filesystem::remove(path);
}

TEST(WeightsProviderTest, file_provider_missing_file_throws) {
    EXPECT_THROW(ov::util::FileWeightsProvider(ov::test::utils::generateTestFilePrefix() + "_missing.bin"),
                 ov::Exception);
}

}  // namespace ov::test
