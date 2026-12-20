// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/type/element_iterator.hpp"

#include <gmock/gmock.h>

#include <array>
#include <utility>
#include <vector>

#include "openvino/core/type/element_type_info.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov {
namespace test {

using testing::ElementsAre;
using testing::ElementsAreArray;

namespace {
constexpr size_t get_buffer_size(const size_t bit_width, const size_t num_of_elements) {
    return (num_of_elements * bit_width + 7) / 8;
}
}  // namespace

TEST(ElementIteratorTest, gguf_block_types_are_not_byte_types) {
    constexpr std::array gguf_types{element::ggufq40,
                                    element::ggufq41,
                                    element::ggufq50,
                                    element::ggufq51,
                                    element::ggufq80,
                                    element::ggufq81,
                                    element::ggufq2k,
                                    element::ggufq3k,
                                    element::ggufq4k,
                                    element::ggufq5k,
                                    element::ggufq6k,
                                    element::ggufq8k,
                                    element::ggufq10,
                                    element::ggufq20,
                                    element::ggufpq20,
                                    element::ggufptq10,
                                    element::ggufmxfp4};
    for (const auto type : gguf_types) {
        SCOPED_TRACE(type);
        EXPECT_FALSE(element::is_byte_type(type));
        EXPECT_FALSE(type.is_integral());
        EXPECT_FALSE(type.is_signed());
        const auto block_elems = element::gguf_block_elem_count(type);
        const auto block_bytes = element::gguf_block_byte_size(type);
        ASSERT_GT(block_elems, 0);
        EXPECT_EQ(type.size(), block_bytes);
        EXPECT_EQ(type.bitwidth(), block_bytes * 8);
    }
}

TEST(ElementIteratorTest, gguf_tensor_access_preserves_block_type) {
    Tensor tensor(element::ggufq40, Shape{32});
    ASSERT_EQ(tensor.get_byte_size(), 18);
    EXPECT_NE(tensor.data(), nullptr);
    EXPECT_EQ(tensor.data(element::ggufq40), tensor.data());
    EXPECT_ANY_THROW(tensor.data<uint8_t>());
    EXPECT_ANY_THROW(tensor.data(element::ggufq41));
}

// bits number in comments are counted [b7, b6, ..., b0]
// ---- u1
TEST(ElementIteratorTest, write_u1_data) {
    constexpr auto elements_count = 16;
    auto input = std::array<int8_t, elements_count>{0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1};
    auto output = std::array<int8_t, get_buffer_size(1, elements_count)>{};
    auto iter = element::iterator<element::u1>(output.data());

    std::copy(input.begin(), input.end(), iter);
    EXPECT_THAT(output, ElementsAre(0x16, 0xB3));
}

TEST(ElementIteratorTest, read_const_u1_data) {
    constexpr auto elements_count = 16;
    constexpr auto input = std::array<int8_t, get_buffer_size(1, elements_count)>{0x21, static_cast<int8_t>(0xa3)};
    auto iter = element::iterator<element::u1>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1));
}

TEST(ElementIteratorTest, read_non_const_u1_data) {
    constexpr auto elements_count = 16;
    auto input = std::array<int8_t, get_buffer_size(1, elements_count)>{0x21, static_cast<int8_t>(0xa3)};
    auto iter = element::iterator<element::u1>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1));
}

TEST(ElementIteratorTest, read_u1_data_increment_decrement_iterator) {
    auto input = std::array<int8_t, 3>{0x32, static_cast<int8_t>(0xa3), 0x55};
    auto iter = element::iterator<element::u1>(input.data() + 1);

    EXPECT_EQ(*iter--, 1);  // 2nd byte bit7
    EXPECT_EQ(*iter++, 0);  // 1st byte bit0
    EXPECT_EQ(*++iter, 0);  // 2nd byte bit6
    EXPECT_EQ(*iter--, 0);  // 2nd byte bit6
    EXPECT_EQ(*iter, 1);    // 2nd byte bit7
}

TEST(ElementIteratorTest, read_u1_data_iterator_with_offset) {
    auto input = std::array<int8_t, 3>{0x32, static_cast<int8_t>(0xa3), 0x41};
    auto iter = element::iterator<element::u1>(input.data() + 1);

    EXPECT_EQ(*iter, 1);                // 2nd byte bit7
    EXPECT_EQ(*(iter - 2), 1);          // 1st byte bit1
    EXPECT_EQ(*(iter - 5), 1);          // 1st byte bit4
    EXPECT_EQ(*(iter + 1), 0);          // 2nd byte bit6
    EXPECT_EQ(*(iter + 8), 0);          // 3rd byte bit7
    EXPECT_EQ(*(iter + 9), 1);          // 3rd byte bit6
    EXPECT_EQ(*std::prev(iter, 1), 0);  // 1st byte bit0
    EXPECT_EQ(*std::next(iter, 2), 1);  // 2nd byte bit5
}

TEST(ElementIteratorTest, read_u1_from_tensor) {
    auto input = std::array<int8_t, 4>{0x32, static_cast<int8_t>(0xa3), 0x41, 0x11};
    auto t = ov::Tensor(element::u1, Shape{2, 16}, input.data());
    auto iter = element::iterator<element::u1>(static_cast<int8_t*>(t.data(element::u1)));

    EXPECT_THAT(
        std::vector<int8_t>(iter, iter + t.get_size()),
        ElementsAre(0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1));
}

TEST(ElementIteratorTest, u1_value_to_output_stream) {
    constexpr auto value = static_cast<int8_t>(0x80);
    auto iter = element::iterator<element::u1>(&value);

    std::stringstream s;
    s << *iter;

    EXPECT_EQ(s.str(), "1");
}

// ---- u2
TEST(ElementIteratorTest, write_u2_data) {
    constexpr auto elements_count = 16;
    auto input = std::array<int8_t, elements_count>{2, 0, 1, 3, 0, 0, 3, 3, 1, 2, 1, 2, 3, 2, 1, 0};
    auto output = std::array<int8_t, get_buffer_size(2, elements_count)>{};
    auto iter = element::iterator<element::u2>(output.data());

    std::copy(input.begin(), input.end(), iter);

    EXPECT_THAT(output, ElementsAre(0b11010010, 0b11110000, 0b10011001, 0b00011011));
}

TEST(ElementIteratorTest, read_const_u2_data) {
    constexpr auto elements_count = 16;
    constexpr auto input = std::array<int8_t, get_buffer_size(2, elements_count)>{static_cast<int8_t>(0b11010010),
                                                                                  static_cast<int8_t>(0b11110000),
                                                                                  static_cast<int8_t>(0b10011001),
                                                                                  static_cast<int8_t>(0b00011011)};
    auto iter = element::iterator<element::u2>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(2, 0, 1, 3, 0, 0, 3, 3, 1, 2, 1, 2, 3, 2, 1, 0));
}

TEST(ElementIteratorTest, read_non_const_u2_data) {
    constexpr auto elements_count = 16;
    auto input = std::array<int8_t, get_buffer_size(2, elements_count)>{static_cast<int8_t>(0b11010010),
                                                                        static_cast<int8_t>(0b11110000),
                                                                        static_cast<int8_t>(0b10011001),
                                                                        static_cast<int8_t>(0b00011011)};
    auto iter = element::iterator<element::u2>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(2, 0, 1, 3, 0, 0, 3, 3, 1, 2, 1, 2, 3, 2, 1, 0));
}

TEST(ElementIteratorTest, read_u2_data_increment_decrement_iterator) {
    auto input = std::array<int8_t, 2>{static_cast<int8_t>(0b00100111), static_cast<int8_t>(0b10011011)};
    auto iter = element::iterator<element::u2>(input.data() + 1);

    EXPECT_EQ(*iter--, 3);  // 2nd byte 4th half-nibble
    EXPECT_EQ(*iter++, 0);  // 1st byte 1st half-nibble
    EXPECT_EQ(*++iter, 2);  // 2nd byte 3rd half-nibble
    EXPECT_EQ(*iter--, 2);  // 2nd byte 3rdt half-nibble
    EXPECT_EQ(*--iter, 0);  // 1st byte 1st half-nibble
    EXPECT_EQ(*--iter, 2);  // 1st byte 2nd half-nibble
}

TEST(ElementIteratorTest, read_u2_data_iterator_with_offset) {
    auto input = std::array<int8_t, 3>{0b01000011, static_cast<int8_t>(0b100010011), 0b01000001};
    auto iter = element::iterator<element::u2>(input.data() + 1);

    EXPECT_EQ(*iter, 3);                // 2nd byte 4th half-nibble
    EXPECT_EQ(*(iter - 0), 3);          // 2nd byte 4th half-nibble
    EXPECT_EQ(*(iter - 1), 1);          // 1st byte 1st half-nibble
    EXPECT_EQ(*(iter - 2), 0);          // 1st byte 2nd half-nibble
    EXPECT_EQ(*(iter - 3), 0);          // 1st byte 3rd half-nibble
    EXPECT_EQ(*(iter - 4), 3);          // 1st byte 4th half-nibble
    EXPECT_EQ(*(iter + 0), 3);          // 2nd byte 4th half-nibble
    EXPECT_EQ(*(iter + 1), 0);          // 2nd byte 3rd half-nibble
    EXPECT_EQ(*(iter + 7), 1);          // 3rd byte 1st half-nibble
    EXPECT_EQ(*std::prev(iter, 1), 1);  // 1st byte 4th half-nibble
    EXPECT_EQ(*std::next(iter, 2), 1);  // 2nd byte 2nd half-nibble

    --iter;
    EXPECT_EQ(*(iter - 1), 0);  // 1st byte 2nd half-nibble
}

TEST(ElementIteratorTest, u2_value_to_output_stream) {
    constexpr auto value = static_cast<int8_t>(0x02);
    auto iter = element::iterator<element::u2>(&value);

    std::stringstream s;
    s << *iter;

    EXPECT_EQ(s.str(), "2");
}

TEST(ElementIteratorTest, read_u2_from_tensor) {
    const auto input =
        std::array<int8_t, 4>{static_cast<int8_t>(0b10001100), static_cast<int8_t>(0b11001010), 0b01000001, 0b01000100};
    auto t = ov::Tensor(element::u2, Shape{4, 4}, input.data());
    auto iter = element::iterator<element::u2>(static_cast<const int8_t*>(std::as_const(t).data(element::u2)));

    EXPECT_THAT(std::vector<int8_t>(iter, iter + t.get_size()),
                ElementsAre(0, 3, 0, 2, 2, 2, 0, 3, 1, 0, 0, 1, 0, 1, 0, 1));
}

// --- u3
TEST(ElementIteratorTest, write_u3_data) {
    constexpr auto elements_count = 8;
    auto input = std::array<int8_t, elements_count>{2, 3, 0, 1, 4, 5, 6, 7};
    auto output = std::array<int8_t, 3>{};
    auto iter = element::iterator<element::u3>(output.data());

    std::copy(input.begin(), input.end(), iter);

    EXPECT_THAT(output, ElementsAre(0x1a, 0xc2, 0xfa));
}

TEST(ElementIteratorTest, read_non_const_u3_data) {
    constexpr auto elements_count = 16;
    auto input = std::array<int8_t, 6>{static_cast<int8_t>(0xb9),
                                       0x1c,
                                       static_cast<int8_t>(0xef),
                                       0x1a,
                                       static_cast<int8_t>(0xc2),
                                       static_cast<int8_t>(0xfa)};
    auto iter = element::iterator<element::u3>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(1, 7, 2, 6, 1, 6, 3, 7, 2, 3, 0, 1, 4, 5, 6, 7));
}

TEST(ElementIteratorTest, read_const_u3_data) {
    constexpr auto elements_count = 8;
    constexpr auto input = std::array<int8_t, 3>{0x1a, static_cast<int8_t>(0xc2), static_cast<int8_t>(0xfa)};
    auto iter = element::iterator<element::u3>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count), ElementsAre(2, 3, 0, 1, 4, 5, 6, 7));
}

TEST(ElementIteratorTest, read_u3_data_iterator_with_offset) {
    // Has values {1, 7, 2, 6, 1, 6, 3, 7, [2], 3, 0, 1, 4, 5, 6, 7}
    auto input = std::array<int8_t, 6>{static_cast<int8_t>(0xb9),
                                       0x1c,
                                       static_cast<int8_t>(0xef),
                                       0x1a,
                                       static_cast<int8_t>(0xc2),
                                       static_cast<int8_t>(0xfa)};
    auto iter = element::iterator<element::u3>(input.data() + 3);

    EXPECT_EQ(*iter, 2);
    EXPECT_EQ(*(iter - 0), 2);
    EXPECT_EQ(*(iter - 3), 6);
    EXPECT_EQ(*(iter - 4), 1);
    EXPECT_EQ(*(iter - 5), 6);
    EXPECT_EQ(*(iter + 0), 2);
    EXPECT_EQ(*(iter + 1), 3);
    EXPECT_EQ(*(iter + 5), 5);
    EXPECT_EQ(*(iter + 7), 7);
    EXPECT_EQ(*std::prev(iter, 1), 7);
    EXPECT_EQ(*std::next(iter, 2), 0);
}

TEST(ElementIteratorTest, read_u3_data_increment_decrement_iterator) {
    // Has values {1, 7, 2, 6, 1, 6, 3, 7, [2], 3, 0, 1, 4, 5, 6, 7}
    auto input = std::array<int8_t, 6>{static_cast<int8_t>(0xb9),
                                       0x1c,
                                       static_cast<int8_t>(0xef),
                                       0x1a,
                                       static_cast<int8_t>(0xc2),
                                       static_cast<int8_t>(0xfa)};
    auto iter = element::iterator<element::u3>(input.data() + 3);

    EXPECT_EQ(*iter--, 2);
    EXPECT_EQ(*iter++, 7);
    EXPECT_EQ(*++iter, 3);
    EXPECT_EQ(*iter--, 3);
    EXPECT_EQ(*--iter, 7);
}

TEST(ElementIteratorTest, u3_last_value_straddles_byte_boundary) {
    // 3 values * 3 bits = 9 bits -> 2 bytes, the last value spans both bytes.
    auto buffer = std::vector<int8_t>(2, 0);
    auto iter = element::iterator<element::u3>(buffer.data());

    *iter = 1;
    *(iter + 1) = 2;
    *(iter + 2) = 7;

    EXPECT_THAT(buffer, ElementsAre(static_cast<int8_t>(0b11010001), 0b00000001));

    auto const_iter = element::iterator<element::u3>(std::as_const(buffer).data());
    EXPECT_THAT(std::vector<int8_t>(const_iter, const_iter + 3), ElementsAre(1, 2, 7));
}

TEST(ElementIteratorTest, read_u3_from_tensor) {
    // Has values {1, 7, 2, 6, 1, 6, 3, 7, [2], 3, 0, 1, 4, 5, 6, 7}
    auto input = std::array<int8_t, 6>{static_cast<int8_t>(0xb9),
                                       0x1c,
                                       static_cast<int8_t>(0xef),
                                       0x1a,
                                       static_cast<int8_t>(0xc2),
                                       static_cast<int8_t>(0xfa)};
    auto t = ov::Tensor(element::u3, Shape{4, 2, 2}, input.data());
    auto iter = element::iterator<element::u3>(static_cast<int8_t*>(t.data(element::u3)));

    EXPECT_THAT(std::vector<int8_t>(iter, iter + t.get_size()),
                ElementsAre(1, 7, 2, 6, 1, 6, 3, 7, 2, 3, 0, 1, 4, 5, 6, 7));
}

// --- u4
// nibbles are counted as [n1, n0]
TEST(ElementIteratorTest, write_u4_data) {
    constexpr auto elements_count = 16;
    auto input = std::array<int8_t, elements_count>{1, 2, 3, 10, 12, 15, 14, 4, 7, 9, 11, 13, 8, 0, 5, 6};
    auto output = std::array<int8_t, get_buffer_size(4, elements_count)>{};
    auto iter = element::iterator<element::u4>(output.data());

    std::copy(input.begin(), input.end(), iter);

    EXPECT_THAT(output, ElementsAre(0x21, 0xa3, 0xfc, 0x4e, 0x97, 0xdb, 0x08, 0x65));
}

TEST(ElementIteratorTest, read_const_u4_data) {
    constexpr auto elements_count = 16;
    constexpr auto byte_size = get_buffer_size(4, elements_count);
    constexpr auto input = std::array<int8_t, byte_size>{0x12,
                                                         0x3a,
                                                         static_cast<int8_t>(0xcf),
                                                         static_cast<int8_t>(0xe4),
                                                         0x79,
                                                         static_cast<int8_t>(0xbd),
                                                         0x08,
                                                         0x56};
    auto iter = element::iterator<element::u4>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(2, 1, 10, 3, 15, 12, 4, 14, 9, 7, 13, 11, 8, 0, 6, 5));
}

TEST(ElementIteratorTest, read_non_const_u4_data) {
    constexpr auto elements_count = 16;
    constexpr auto byte_size = get_buffer_size(4, elements_count);
    auto input = std::array<int8_t, byte_size>{0x12,
                                               0x3a,
                                               static_cast<int8_t>(0xcf),
                                               static_cast<int8_t>(0xe4),
                                               0x79,
                                               static_cast<int8_t>(0xbd),
                                               0x08,
                                               0x56};
    auto iter = element::iterator<element::u4>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(2, 1, 10, 3, 15, 12, 4, 14, 9, 7, 13, 11, 8, 0, 6, 5));
}

TEST(ElementIteratorTest, read_u4_data_increment_decrement_iterator) {
    auto input = std::array<int8_t, 3>{0x12, 0x3a};
    auto iter = element::iterator<element::u4>(input.data() + 1);

    EXPECT_EQ(*iter--, 10);  // 2nd byte 1st nibble
    EXPECT_EQ(*iter++, 1);   // 1st byte 2nd nibble
    EXPECT_EQ(*++iter, 3);   // 2nd byte 2nd nibble
    EXPECT_EQ(*iter--, 3);   // 2nd byte 2nd nibble
    EXPECT_EQ(*--iter, 1);   // 1st byte 2nd nibble
}

TEST(ElementIteratorTest, read_u4_data_iterator_with_offset) {
    auto input = std::array<int8_t, 5>{0x42, 0x3a, 0x61, 0x79, 0x5b};
    auto iter = element::iterator<element::u4>(input.data() + 1);

    EXPECT_EQ(*iter, 10);               // 2nd byte 1st nibble
    EXPECT_EQ(*(iter - 2), 2);          // 1st byte 1st nibble
    EXPECT_EQ(*(iter + 7), 5);          // 5th byte 2nd nibble
    EXPECT_EQ(*(iter + 6), 11);         // 2nd byte 1st nibble
    EXPECT_EQ(*(iter - 1), 4);          // 1st byte 2nd nibble
    EXPECT_EQ(*std::prev(iter, 1), 4);  // 1st byte 2nd nibble
    EXPECT_EQ(*std::next(iter, 2), 1);  // 3rd byte 1st nibble
}

TEST(ElementIteratorTest, read_u4_from_tensor) {
    auto input = std::array<int8_t, 5>{0x42, 0x3a, 0x61, 0x79, 0x5b};
    auto t = ov::Tensor(element::u4, Shape{5, 2}, input.data());
    auto iter = element::iterator<element::u4>(static_cast<int8_t*>(t.data(element::u4)));

    EXPECT_THAT(std::vector<int8_t>(iter, iter + t.get_size()), ElementsAre(2, 4, 10, 3, 1, 6, 9, 7, 11, 5));
}

// --- i4
// nibbles are counted as [n1, n0]
TEST(ElementIteratorTest, write_i4_data) {
    constexpr auto elements_count = 16;
    auto input = std::array<int8_t, elements_count>{1, 2, 3, -6, -4, -1, -2, 4, 7, -7, -5, -3, -8, 0, 5, 6};
    auto output = std::array<int8_t, get_buffer_size(4, elements_count)>{};
    auto iter = element::iterator<element::i4>(output.data());

    std::copy(input.begin(), input.end(), iter);

    EXPECT_THAT(output, ElementsAre(0x21, 0xa3, 0xfc, 0x4e, 0x97, 0xdb, 0x08, 0x65));
}

TEST(ElementIteratorTest, read_const_i4_data) {
    constexpr auto elements_count = 16;
    constexpr auto byte_size = get_buffer_size(4, elements_count);
    constexpr auto input = std::array<int8_t, byte_size>{0x12,
                                                         0x3a,
                                                         static_cast<int8_t>(0xcf),
                                                         static_cast<int8_t>(0xe4),
                                                         0x79,
                                                         static_cast<int8_t>(0xbd),
                                                         0x08,
                                                         0x56};
    auto iter = element::iterator<element::i4>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(2, 1, -6, 3, -1, -4, 4, -2, -7, 7, -3, -5, -8, 0, 6, 5));
}

TEST(ElementIteratorTest, read_non_const_i4_data) {
    constexpr auto elements_count = 16;
    constexpr auto byte_size = get_buffer_size(4, elements_count);
    auto input = std::array<int8_t, byte_size>{0x12,
                                               0x3a,
                                               static_cast<int8_t>(0xcf),
                                               static_cast<int8_t>(0xe4),
                                               0x79,
                                               static_cast<int8_t>(0xbd),
                                               0x08,
                                               0x56};
    auto iter = element::iterator<element::i4>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count),
                ElementsAre(2, 1, -6, 3, -1, -4, 4, -2, -7, 7, -3, -5, -8, 0, 6, 5));
}

TEST(ElementIteratorTest, read_i4_data_increment_decrement_iterator) {
    auto input = std::array<int8_t, 2>{0x12, 0x3a};
    auto iter = element::iterator<element::i4>(input.data() + 1);

    EXPECT_EQ(*iter--, -6);  // 2nd byte 1st nibble
    EXPECT_EQ(*iter++, 1);   // 1st byte 2nd nibble
    EXPECT_EQ(*++iter, 3);   // 2nd byte 2nd nibble
    EXPECT_EQ(*iter--, 3);   // 2nd byte 2nd nibble
    EXPECT_EQ(*--iter, 1);   // 1st byte 2nd nibble
}

TEST(ElementIteratorTest, read_i4_data_iterator_with_offset) {
    auto input = std::array<int8_t, 5>{0x42, 0x3a, 0x61, 0x79, 0x5b};
    auto iter = element::iterator<element::i4>(input.data() + 1);

    EXPECT_EQ(*iter, -6);               // 2nd byte 1st nibble
    EXPECT_EQ(*(iter - 2), 2);          // 1st byte 1st nibble
    EXPECT_EQ(*(iter + 7), 5);          // 5th byte 2nd nibble
    EXPECT_EQ(*(iter + 6), -5);         // 2nd byte 1st nibble
    EXPECT_EQ(*(iter - 1), 4);          // 1st byte 2nd nibble
    EXPECT_EQ(*std::prev(iter, 1), 4);  // 1st byte 2nd nibble
    EXPECT_EQ(*std::next(iter, 2), 1);  // 3rd byte 1st nibble
}

TEST(ElementIteratorTest, i4_value_to_output_stream) {
    constexpr auto value = static_cast<int8_t>(0x19);
    auto iter = element::iterator<element::i4>(&value);

    std::stringstream s;
    s << *iter;

    EXPECT_EQ(s.str(), "-7");
}

TEST(ElementIteratorTest, read_i4_from_tensor) {
    auto input = std::array<int8_t, 5>{0x42, 0x3a, 0x61, 0x79, 0x5b};
    auto t = ov::Tensor(element::i4, Shape{10, 1, 1}, input.data());
    auto iter = element::iterator<element::i4>(static_cast<int8_t*>(t.data(element::i4)));

    EXPECT_THAT(std::vector<int8_t>(iter, iter + t.get_size()), ElementsAre(2, 4, -6, 3, 1, 6, -7, 7, -5, 5));
}

// --- u6
TEST(ElementIteratorTest, write_u6_data) {
    constexpr auto elements_count = 8;
    auto input = std::array<int8_t, elements_count>{2, 1, 0, 3, 18, 49, 35, 16};
    auto output = std::array<int8_t, 6>{};
    auto iter = element::iterator<element::u6>(output.data());

    std::copy(input.begin(), input.end(), iter);

    EXPECT_THAT(output, ElementsAre(0x42, 0x00, 0x0c, 0x52, 0x3c, 0x42));
}

TEST(ElementIteratorTest, read_non_const_u6_data) {
    constexpr auto elements_count = 8;
    auto input = std::array<int8_t, 6>{0x42, 0x00, 0x0c, 0x52, 0x3c, 0x42};
    auto iter = element::iterator<element::u6>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count), ElementsAre(2, 1, 0, 3, 18, 49, 35, 16));
}

TEST(ElementIteratorTest, read_const_u6_data) {
    constexpr auto elements_count = 8;
    constexpr auto input = std::array<int8_t, 6>{0x42, 0x00, 0x0c, 0x52, 0x3c, 0x42};
    auto iter = element::iterator<element::u6>(input.data());

    EXPECT_THAT(std::vector<int8_t>(iter, iter + elements_count), ElementsAre(2, 1, 0, 3, 18, 49, 35, 16));
}

TEST(ElementIteratorTest, read_u6_data_increment_decrement_iterator) {
    // Has values {1, 2, 3, 10, [3], 8, 7, 2}
    auto input = std::array<int8_t, 6>{static_cast<int8_t>(0x81), 0x30, 0x28, 0x03, 0x72, 0x08};
    auto iter = element::iterator<element::u6>(input.data() + 3);

    EXPECT_EQ(*iter--, 3);
    EXPECT_EQ(*iter++, 10);
    EXPECT_EQ(*++iter, 8);
    EXPECT_EQ(*iter--, 8);
    EXPECT_EQ(*--iter, 10);
}

TEST(ElementIteratorTest, read_u6_data_iterator_with_offset) {
    // Has values {1, 2, 3, 10, [3], 8, 7, 2, 1, 42, 4, 20}
    auto input =
        std::array<int8_t,
                   9>{static_cast<int8_t>(0x81), 0x30, 0x28, 0x03, 0x72, 0x08, static_cast<int8_t>(0x81), 0x4a, 0x50};
    auto iter = element::iterator<element::u6>(input.data() + 3);

    EXPECT_EQ(*iter, 3);
    EXPECT_EQ(*(iter - 3), 2);
    EXPECT_EQ(*(iter - 4), 1);
    EXPECT_EQ(*(iter - 2), 3);
    EXPECT_EQ(*(iter + 1), 8);
    EXPECT_EQ(*(iter + 5), 42);
    EXPECT_EQ(*(iter + 7), 20);
    EXPECT_EQ(*std::prev(iter, 1), 10);
    EXPECT_EQ(*std::next(iter, 2), 7);
}

TEST(ElementIteratorTest, u6_value_to_output_stream) {
    auto input = std::array<int8_t, 3>{0x01, 0x00, 0x00};
    auto iter = element::iterator<element::u6>(input.data());

    std::stringstream s;
    s << *iter;

    EXPECT_EQ(s.str(), "1");
}

TEST(ElementIteratorTest, u6_last_value_straddles_byte_boundary) {
    // 3 values * 6 bits = 18 bits -> 3 bytes, the last value spans bytes 1 and 2.
    auto buffer = std::vector<int8_t>(3, 0);
    auto iter = element::iterator<element::u6>(buffer.data());

    *iter = 1;
    *(iter + 1) = 2;
    *(iter + 2) = 63;

    EXPECT_THAT(buffer, ElementsAre(static_cast<int8_t>(0b10000001), static_cast<int8_t>(0b11110000), 0b00000011));

    auto const_iter = element::iterator<element::u6>(std::as_const(buffer).data());
    EXPECT_THAT(std::vector<int8_t>(const_iter, const_iter + 3), ElementsAre(1, 2, 63));
}

TEST(ElementIteratorTest, read_u6_from_tensor) {
    // Has values {1, 2, 3, 10, 3, 8, 7, 2, 1, 42, 4, 20}
    auto input =
        std::array<int8_t,
                   9>{static_cast<int8_t>(0x81), 0x30, 0x28, 0x03, 0x72, 0x08, static_cast<int8_t>(0x81), 0x4a, 0x50};
    auto t = ov::Tensor(element::u6, Shape{4, 1, 3}, input.data());
    auto iter = element::iterator<element::u6>(static_cast<int8_t*>(t.data(element::u6)));

    EXPECT_THAT(std::vector<int8_t>(iter, iter + t.get_size()), ElementsAre(1, 2, 3, 10, 3, 8, 7, 2, 1, 42, 4, 20));
}

// --- f4e2m1
// nibbles are counted as [n1, n0]
TEST(ElementIteratorTest, write_f4e2m1_data) {
    constexpr auto elements_count = 16;
    auto input_unpacked =
        std::array<float4_e2m1, elements_count>{-0.5f, 0.0f, 0, 0, 1.0f, 6.0f, -1.0f, -4.0f, 0, 0, 0, 0, 0, 0, 0, 0};
    auto output_packed = std::array<float4_e2m1, get_buffer_size(4, elements_count)>{};
    auto iter = element::iterator<element::f4e2m1>(output_packed.data());

    std::copy_n(input_unpacked.begin(), elements_count, iter);

    EXPECT_EQ(std::vector<float4_e2m1>(iter, iter + elements_count),
              std::vector<float4_e2m1>(
                  {-.5f, 0.0f, 0.0f, 0.0f, 1.0f, 6.0f, -1.0f, -4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
}

TEST(ElementIteratorTest, read_const_f4e2m1_data) {
    constexpr auto elements_count = 16;
    constexpr auto byte_size = get_buffer_size(4, elements_count);
    constexpr auto input = std::array<int8_t, byte_size>{0x12,
                                                         0x3a,
                                                         static_cast<int8_t>(0xcf),
                                                         static_cast<int8_t>(0xe4),
                                                         0x79,
                                                         static_cast<int8_t>(0xbd),
                                                         0x08,
                                                         0x56};
    auto iter = element::iterator<element::f4e2m1>(input.data());

    EXPECT_EQ(
        std::vector<float4_e2m1>(iter, iter + elements_count),
        std::vector<float4_e2m1>(
            {1.0f, 0.5f, -1.0f, 1.5f, -6.0f, -2.0f, 2.0f, -4.0f, -0.5f, 6.0f, -3.0f, -1.5f, -0.0f, 0.0f, 4.0f, 3.0f}));
}

TEST(ElementIteratorTest, read_non_const_f4e2m1_data) {
    constexpr auto elements_count = 16;
    constexpr auto byte_size = get_buffer_size(4, elements_count);
    auto input = std::array<int8_t, byte_size>{0x12,
                                               0x3a,
                                               static_cast<int8_t>(0xcf),
                                               static_cast<int8_t>(0xe4),
                                               0x79,
                                               static_cast<int8_t>(0xbd),
                                               0x08,
                                               0x56};
    auto iter = element::iterator<element::f4e2m1>(input.data());

    EXPECT_EQ(
        std::vector<float4_e2m1>(iter, iter + elements_count),
        std::vector<float4_e2m1>(
            {1.0f, 0.5f, -1.0f, 1.5f, -6.0f, -2.0f, 2.0f, -4.0f, -0.5f, 6.0f, -3.0f, -1.5f, -0.0f, 0.0f, 4.0f, 3.0f}));
}

TEST(ElementIteratorTest, read_f4e2m1_data_increment_decrement_iterator) {
    auto input_packed = std::array<int8_t, 2>{0x12, 0x3a};
    auto iter = element::iterator<element::f4e2m1>(input_packed.data() + 1);

    EXPECT_EQ(*iter--, -1.0f);  // 2nd byte 1st nibble
    EXPECT_EQ(*iter++, 0.5f);   // 1st byte 2nd nibble
    EXPECT_EQ(*++iter, 1.5f);   // 2nd byte 2nd nibble
    EXPECT_EQ(*iter--, 1.5f);   // 2nd byte 2nd nibble
    EXPECT_EQ(*--iter, 0.5f);   // 1st byte 2nd nibble
    EXPECT_EQ(*--iter, 1.0f);   // 1st byte 1st nibble
}

TEST(ElementIteratorTest, read_f4e2m1_data_iterator_with_offset) {
    auto input = std::array<int8_t, 5>{0x42, 0x3a, 0x61, 0x79, 0x5b};
    auto iter = element::iterator<element::f4e2m1>(input.data() + 1);

    EXPECT_EQ(*iter, -1.0f);               // 2nd byte 1st nibble
    EXPECT_EQ(*(iter - 2), 1.0f);          // 1st byte 1st nibble
    EXPECT_EQ(*(iter + 7), 3.0f);          // 5th byte 2nd nibble
    EXPECT_EQ(*(iter + 6), -1.5f);         // 5th byte 1st nibble
    EXPECT_EQ(*(iter - 1), 2.0f);          // 1st byte 2nd nibble
    EXPECT_EQ(*std::prev(iter, 1), 2.0f);  // 1st byte 2nd nibble
    EXPECT_EQ(*std::next(iter, 2), 0.5f);  // 3rd byte 1st nibble
}

TEST(ElementIteratorTest, f4e2m1_value_to_output_stream) {
    constexpr auto value = static_cast<int8_t>(0x19);
    auto iter = element::iterator<element::f4e2m1>(&value);

    std::stringstream s;
    s << *iter;

    EXPECT_EQ(s.str(), "-0.5");
}

TEST(ElementIteratorTest, read_f4e2m1_from_tensor) {
    auto input = std::array<int8_t, 5>{0x42, 0x3a, 0x61, 0x79, 0x5b};
    auto t = ov::Tensor(element::f4e2m1, Shape{10, 1, 1}, input.data());
    auto iter = element::iterator<element::f4e2m1>(t.data<float4_e2m1>());

    EXPECT_EQ(std::vector<float4_e2m1>(iter, iter + t.get_size()),
              std::vector<float4_e2m1>({1.0f, 2.0f, -1.0f, 1.5f, 0.5f, 4.0f, -0.5f, 6.0f, -1.5f, 3.0f}));
}

}  // namespace test
}  // namespace ov
