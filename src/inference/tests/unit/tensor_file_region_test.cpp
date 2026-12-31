// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <numeric>
#include <vector>

#include "common_test_utils/file_utils.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::test {

class TensorFileRegionTest : public ::testing::Test {
protected:
    static constexpr size_t file_size = 4096;

    void SetUp() override {
        m_path = utils::generateTestFilePrefix() + "_tensor_file_region";
        std::vector<uint8_t> data(file_size);
        std::iota(data.begin(), data.end(), uint8_t{0});
        std::ofstream os(m_path, std::ios::binary);
        os.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }

    void TearDown() override {
        std::filesystem::remove(m_path);
    }

    std::filesystem::path m_path;
};

TEST_F(TensorFileRegionTest, whole_file_tensor_starts_at_zero) {
    const auto tensor = read_tensor_data(m_path);
    const auto region = get_tensor_file_region(tensor);
    ASSERT_TRUE(region.has_value());
    EXPECT_EQ(region->path, m_path);
    EXPECT_EQ(region->offset, 0u);
}

TEST_F(TensorFileRegionTest, offset_of_the_read_is_the_file_offset) {
    constexpr size_t offset = 100;
    const auto tensor = read_tensor_data(m_path, element::u8, PartialShape::dynamic(1), offset);
    const auto region = get_tensor_file_region(tensor);
    ASSERT_TRUE(region.has_value());
    EXPECT_EQ(region->path, m_path);
    EXPECT_EQ(region->offset, offset);
    EXPECT_EQ(tensor.data<uint8_t>()[0], static_cast<uint8_t>(offset));
}

TEST_F(TensorFileRegionTest, roi_adds_its_offset) {
    constexpr size_t map_offset = 64;
    constexpr size_t roi_begin = 200;
    const auto tensor = read_tensor_data(m_path, element::u8, PartialShape::dynamic(1), map_offset);
    const Tensor roi(tensor, {roi_begin}, {roi_begin + 16});
    const auto region = get_tensor_file_region(roi);
    ASSERT_TRUE(region.has_value());
    EXPECT_EQ(region->path, m_path);
    EXPECT_EQ(region->offset, map_offset + roi_begin);
    EXPECT_EQ(roi.data<uint8_t>()[0], static_cast<uint8_t>(map_offset + roi_begin));
}

TEST_F(TensorFileRegionTest, non_continuous_roi_has_no_region) {
    const auto tensor = read_tensor_data(m_path, element::u8, Shape{16, 16});
    const Tensor column(tensor, {0, 0}, {16, 8});
    ASSERT_FALSE(column.is_continuous());
    EXPECT_FALSE(get_tensor_file_region(column).has_value());
}

TEST_F(TensorFileRegionTest, tensor_in_memory_has_no_region) {
    const Tensor tensor(element::f32, Shape{4, 4});
    EXPECT_FALSE(get_tensor_file_region(tensor).has_value());
}

TEST_F(TensorFileRegionTest, tensor_read_without_mmap_has_no_region) {
    const auto tensor = read_tensor_data(m_path, element::u8, PartialShape::dynamic(1), 0, false);
    EXPECT_FALSE(get_tensor_file_region(tensor).has_value());
}

TEST_F(TensorFileRegionTest, tensor_from_a_file_handle_has_no_region) {
    const auto tensor = read_tensor_data(utils::open_ro_file(m_path));
    EXPECT_FALSE(get_tensor_file_region(tensor).has_value());
}

}  // namespace ov::test
