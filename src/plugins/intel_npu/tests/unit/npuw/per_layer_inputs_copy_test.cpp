// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <numeric>

#include "infer_request_utils.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "util.hpp"

namespace {

// Helper: create an ov::SoPtr<ov::ITensor> with shape [1, seq_len, num_layers, proj_dim]
// and fill with sequential float values starting from `start_val`.
ov::SoPtr<ov::ITensor> make_per_layer_tensor(size_t seq_len,
                                             size_t num_layers,
                                             size_t proj_dim,
                                             float start_val = 0.f) {
    ov::Shape shape{1, seq_len, num_layers, proj_dim};
    auto tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f32, shape));
    auto* data = reinterpret_cast<float*>(tensor->data());
    for (size_t i = 0; i < tensor->get_size(); ++i) {
        data[i] = start_val + static_cast<float>(i);
    }
    return tensor;
}

// Helper: read all floats from a tensor into a vector.
std::vector<float> to_vec(const ov::SoPtr<ov::ITensor>& t) {
    const auto* data = reinterpret_cast<const float*>(t->data());
    return std::vector<float>(data, data + t->get_size());
}

// --- copy_per_layer_inputs_chunk_to_left tests ----------------------------------

// Test 1: copy the first chunk of src to dst.
// src shape [1,4,2,2], dst shape [1,2,2,2].
// Copy chunk_tokens=2 starting at src_offset=0 -> dst should equal src[0:2].
TEST(PerLayerInputsCopyTest, ChunkAtOffsetZeroCopiesToLeft) {
    // src: [1, 4, 2, 2], values 0..15
    auto src = make_per_layer_tensor(/*seq_len=*/4, /*num_layers=*/2, /*proj_dim=*/2, /*start_val=*/0.f);
    // dst: [1, 2, 2, 2]
    auto dst = make_per_layer_tensor(/*seq_len=*/2, /*num_layers=*/2, /*proj_dim=*/2, /*start_val=*/99.f);

    ASSERT_NO_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, /*offset=*/0, /*chunk=*/2));

    // src tokens 0,1 -> values [0..7]
    const auto result = to_vec(dst);
    // dst is left-aligned; since chunk==dst_seq_len the entire dst is overwritten
    std::vector<float> expected = {0.f,
                                   1.f,
                                   2.f,
                                   3.f,  // token 0
                                   4.f,
                                   5.f,
                                   6.f,
                                   7.f};  // token 1
    EXPECT_EQ(result, expected);
}

// Test 2: copy a middle chunk (offset=2, chunk=2) from a src with 6 tokens.
// dst has 4 token slots; chunk fills the left 2 slots and leaves the trailing slots unchanged.
TEST(PerLayerInputsCopyTest, ChunkAtOffsetCopiesLeftAligned) {
    // src: [1, 6, 2, 2], values 0..23
    auto src = make_per_layer_tensor(6, 2, 2, 0.f);
    // dst: [1, 4, 2, 2], sequential values starting from 99 (99, 100, 101, ...)
    auto dst = make_per_layer_tensor(4, 2, 2, 99.f);

    ASSERT_NO_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, /*offset=*/2, /*chunk=*/2));

    // src tokens at offset 2,3 -> src flat indices [8..15]
    const auto result = to_vec(dst);
    // Left-aligned: dst tokens 0,1 hold src[2],src[3].
    std::vector<float> expected = {8.f,
                                   9.f,
                                   10.f,
                                   11.f,  // token 0
                                   12.f,
                                   13.f,
                                   14.f,
                                   15.f,  // token 1
                                   107.f,
                                   108.f,
                                   109.f,
                                   110.f,  // unchanged token 2
                                   111.f,
                                   112.f,
                                   113.f,
                                   114.f};  // unchanged token 3
    EXPECT_EQ(result, expected);
}

// Test 3: chunk_tokens == 1 (generate step).
TEST(PerLayerInputsCopyTest, SingleTokenChunkCopiesToFirstSlot) {
    // src: [1, 3, 2, 2], values 0..11
    auto src = make_per_layer_tensor(3, 2, 2, 0.f);
    // dst: [1, 1, 2, 2]
    auto dst = make_per_layer_tensor(1, 2, 2, 99.f);

    ASSERT_NO_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, /*offset=*/0, /*chunk=*/1));

    const auto result = to_vec(dst);
    // src token 0 -> values [0,1,2,3]
    std::vector<float> expected = {0.f, 1.f, 2.f, 3.f};
    EXPECT_EQ(result, expected);
}

// Test 4: chunk_tokens == 0 must throw.
TEST(PerLayerInputsCopyTest, ZeroChunkTokensThrows) {
    auto src = make_per_layer_tensor(4, 2, 2);
    auto dst = make_per_layer_tensor(4, 2, 2);
    EXPECT_ANY_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, 0, 0));
}

// Test 5: offset beyond src seq_len must throw.
TEST(PerLayerInputsCopyTest, OffsetExceedsSrcSeqLenThrows) {
    auto src = make_per_layer_tensor(4, 2, 2);
    auto dst = make_per_layer_tensor(4, 2, 2);
    EXPECT_ANY_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, /*offset=*/5, /*chunk=*/1));
}

// Test 6: offset+chunk exceeds src seq_len must throw.
TEST(PerLayerInputsCopyTest, ChunkRangeExceedsSrcSeqLenThrows) {
    auto src = make_per_layer_tensor(4, 2, 2);
    auto dst = make_per_layer_tensor(4, 2, 2);
    EXPECT_ANY_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, /*offset=*/3, /*chunk=*/2));
}

// Test 7: chunk_tokens > dst_seq_len must throw.
TEST(PerLayerInputsCopyTest, ChunkExceedsDstSeqLenThrows) {
    auto src = make_per_layer_tensor(8, 2, 2);
    auto dst = make_per_layer_tensor(2, 2, 2);
    EXPECT_ANY_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, /*offset=*/0, /*chunk=*/4));
}

// Test 8: src and dst have different per-token byte sizes (different num_layers) must throw.
TEST(PerLayerInputsCopyTest, PerTokenByteMismatchThrows) {
    auto src = make_per_layer_tensor(4, /*num_layers=*/2, 2);
    auto dst = make_per_layer_tensor(4, /*num_layers=*/3, 2);  // different num_layers
    EXPECT_ANY_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, /*offset=*/0, /*chunk=*/2));
}

// --- copy_to_left for whole-prefill/generate paths ------------------------------

// Test 9: copy_to_left writes src into the left end of dst; trailing bytes are left unchanged.
TEST(PerLayerInputsCopyTest, CopyToLeftLeavesTrailingBytesUnchanged) {
    // src: [1, 2, 2, 2], values 0..7
    auto src = make_per_layer_tensor(2, 2, 2, 0.f);
    // dst: [1, 4, 2, 2], sequential values starting from 99 (99, 100, 101, ...)
    auto dst = make_per_layer_tensor(4, 2, 2, 99.f);

    ASSERT_NO_THROW(ov::npuw::util::copy_to_left(src, dst));

    const auto result = to_vec(dst);
    std::vector<float> expected = {0.f,
                                   1.f,
                                   2.f,
                                   3.f,  // src token 0
                                   4.f,
                                   5.f,
                                   6.f,
                                   7.f,  // src token 1
                                   107.f,
                                   108.f,
                                   109.f,
                                   110.f,  // unchanged (token 2)
                                   111.f,
                                   112.f,
                                   113.f,
                                   114.f};  // unchanged (token 3)
    EXPECT_EQ(result, expected);
}

// Test 10: copy_to_left when src size == dst size copies everything.
TEST(PerLayerInputsCopyTest, CopyToLeftSameSizeCopiesAll) {
    auto src = make_per_layer_tensor(2, 2, 2, 1.f);
    auto dst = make_per_layer_tensor(2, 2, 2, 0.f);

    ASSERT_NO_THROW(ov::npuw::util::copy_to_left(src, dst));

    EXPECT_EQ(to_vec(dst), to_vec(src));
}

TEST(InferRequestUtilsTest, PositionIdsAreLeftAlignedForEveryPlane) {
    ov::Tensor source(ov::element::i64, ov::Shape{3, 1, 2});
    ov::Tensor destination(ov::element::i64, ov::Shape{3, 1, 4});
    std::iota(source.data<int64_t>(), source.data<int64_t>() + source.get_size(), 1);
    std::fill_n(destination.data<int64_t>(), destination.get_size(), 99);

    ov::npuw::util::pad_position_ids(ov::get_tensor_impl(destination), ov::get_tensor_impl(source));

    const std::vector<int64_t> expected{1, 2, 99, 99, 3, 4, 99, 99, 5, 6, 99, 99};
    EXPECT_EQ(std::vector<int64_t>(destination.data<int64_t>(), destination.data<int64_t>() + destination.get_size()),
              expected);
}

TEST(PerLayerInputsCopyTest, CopyToRightConvertsF32ToF16) {
    auto src = make_per_layer_tensor(3, 2, 4, 0.1234f);
    auto dst = ov::get_tensor_impl(ov::Tensor(ov::element::f16, ov::Shape{1, 5, 2, 4}));
    std::fill_n(dst->data<ov::float16>(), dst->get_size(), ov::float16(-7.f));

    ASSERT_NO_THROW(ov::npuw::util::copy_to_right(src, dst));
    for (size_t i = 0; i < dst->get_size(); ++i) {
        const auto expected = i < 16 ? ov::float16(-7.f) : ov::float16(src->data<float>()[i - 16]);
        EXPECT_EQ(dst->data<ov::float16>()[i].to_bits(), expected.to_bits()) << i;
    }
}

TEST(PerLayerInputsCopyTest, CopyToLeftConvertsF32ToF16) {
    auto src = make_per_layer_tensor(3, 2, 4, 0.1234f);
    auto dst = ov::get_tensor_impl(ov::Tensor(ov::element::f16, ov::Shape{1, 5, 2, 4}));
    std::fill_n(dst->data<ov::float16>(), dst->get_size(), ov::float16(-7.f));

    ASSERT_NO_THROW(ov::npuw::util::copy_to_left(src, dst));
    for (size_t i = 0; i < dst->get_size(); ++i) {
        const auto expected = i < src->get_size() ? ov::float16(src->data<float>()[i]) : ov::float16(-7.f);
        EXPECT_EQ(dst->data<ov::float16>()[i].to_bits(), expected.to_bits()) << i;
    }
}

TEST(PerLayerInputsCopyTest, ChunkConvertsF32ToF16WithOffsetsAndPartialTail) {
    auto src = make_per_layer_tensor(5, 2, 4, 0.1234f);
    auto dst = ov::get_tensor_impl(ov::Tensor(ov::element::f16, ov::Shape{1, 3, 2, 4}));
    for (const auto& chunk : {std::pair<uint32_t, uint32_t>{0, 3}, {3, 2}}) {
        std::fill_n(dst->data<ov::float16>(), dst->get_size(), ov::float16(-7.f));
        ASSERT_NO_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, chunk.first, chunk.second));
        const size_t chunk_elements = chunk.second * 8;
        for (size_t i = 0; i < dst->get_size(); ++i) {
            const auto expected = i < chunk_elements ? ov::float16(src->data<float>()[chunk.first * 8 + i])
                                                     : ov::float16(-7.f);
            EXPECT_EQ(dst->data<ov::float16>()[i].to_bits(), expected.to_bits()) << i;
        }
    }
}

TEST(PerLayerInputsCopyTest, ElementRangeConversionHandlesVectorTailAndOffsets) {
    const std::array<float, 9>
        values{0.f, -0.f, 0.1234f, -0.3333f, 1.00048828125f, 1.00146484375f, 17.12345f, -42.76543f, 65504.f};
    constexpr size_t src_offset = 3;
    constexpr size_t dst_offset = 5;
    for (const size_t count : {size_t{5}, size_t{21}, size_t{8197}}) {
        SCOPED_TRACE(count);
        auto src = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {src_offset + count + 2}));
        auto dst = ov::get_tensor_impl(ov::Tensor(ov::element::f16, {dst_offset + count + 7}));
        for (size_t i = 0; i < src->get_size(); ++i) {
            src->data<float>()[i] = values[i % values.size()];
        }
        std::fill_n(dst->data<ov::float16>(), dst->get_size(), ov::float16(-7.f));
        ASSERT_NO_THROW(ov::npuw::util::copy_tensor_elements(src, dst, src_offset, dst_offset, count));
        for (size_t i = 0; i < dst->get_size(); ++i) {
            const auto expected = i < dst_offset || i >= dst_offset + count
                                      ? ov::float16(-7.f)
                                      : ov::float16(src->data<float>()[src_offset + i - dst_offset]);
            EXPECT_EQ(dst->data<ov::float16>()[i].to_bits(), expected.to_bits()) << i;
        }
    }
}

TEST(PerLayerInputsCopyTest, EqualTypesCopyBytesWithoutConversion) {
    for (const auto& type : {ov::element::f32, ov::element::f16, ov::element::i64}) {
        auto src = ov::get_tensor_impl(ov::Tensor(type, ov::Shape{1, 3, 2, 4}));
        auto dst = ov::get_tensor_impl(ov::Tensor(type, ov::Shape{1, 5, 2, 4}));
        std::memset(src->data(), 0xa5, src->get_byte_size());
        std::memset(dst->data(), 0x7b, dst->get_byte_size());
        ov::npuw::util::copy_to_right(src, dst);
        const size_t leading_bytes = dst->get_byte_size() - src->get_byte_size();
        EXPECT_EQ(std::memcmp(static_cast<uint8_t*>(dst->data()) + leading_bytes, src->data(), src->get_byte_size()),
                  0);
        EXPECT_TRUE(std::all_of(static_cast<uint8_t*>(dst->data()),
                                static_cast<uint8_t*>(dst->data()) + leading_bytes,
                                [](uint8_t value) {
                                    return value == 0x7b;
                                }));
        ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, 1, 2);
        EXPECT_EQ(std::memcmp(static_cast<uint8_t*>(dst->data()),
                              static_cast<uint8_t*>(src->data()) + 8 * type.size(),
                              16 * type.size()),
                  0);
    }
}

TEST(PerLayerInputsCopyTest, PackedU4ChunkCopiesLeftAlignedWithoutChangingGuards) {
    constexpr size_t guard_bytes = 64;
    constexpr size_t src_bytes = 24;
    constexpr size_t dst_bytes = 32;
    constexpr uint8_t sentinel = 0x7b;
    std::vector<uint8_t> src_buffer(guard_bytes + src_bytes + guard_bytes, sentinel);
    std::vector<uint8_t> dst_buffer(guard_bytes + dst_bytes + guard_bytes, sentinel);
    for (size_t i = 0; i < src_bytes; ++i) {
        src_buffer[guard_bytes + i] = static_cast<uint8_t>(0x10 + i);
    }
    const auto original_src = src_buffer;
    auto expected_dst = dst_buffer;
    std::copy_n(src_buffer.data() + guard_bytes + 8, 8, expected_dst.data() + guard_bytes);
    auto src = ov::get_tensor_impl(ov::Tensor(ov::element::u4, {1, 6, 2, 4}, src_buffer.data() + guard_bytes));
    auto dst = ov::get_tensor_impl(ov::Tensor(ov::element::u4, {1, 8, 2, 4}, dst_buffer.data() + guard_bytes));

    ASSERT_NO_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, 2, 2));

    EXPECT_EQ(dst_buffer, expected_dst);
    EXPECT_EQ(src_buffer, original_src);
}

TEST(PerLayerInputsCopyTest, PackedU4ChunkRejectsMisalignedElementRanges) {
    struct Case {
        size_t dst_seq_len;
        uint32_t src_offset;
        uint32_t chunk_tokens;
    };
    for (const auto& test : {Case{8, 1, 2}, Case{8, 0, 1}}) {
        SCOPED_TRACE(test.dst_seq_len);
        SCOPED_TRACE(test.src_offset);
        SCOPED_TRACE(test.chunk_tokens);
        std::array<uint8_t, 64> src_buffer{};
        std::array<uint8_t, 64> dst_buffer{};
        auto src = ov::get_tensor_impl(ov::Tensor(ov::element::u4, {1, 6, 1, 3}, src_buffer.data()));
        auto dst = ov::get_tensor_impl(ov::Tensor(ov::element::u4, {1, test.dst_seq_len, 1, 3}, dst_buffer.data()));
        EXPECT_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(src, dst, test.src_offset, test.chunk_tokens),
                     ov::Exception);
    }
}

TEST(PerLayerInputsCopyTest, UnsupportedTypePairsThrow) {
    auto f32 = make_per_layer_tensor(3, 2, 4);
    auto f16 = ov::get_tensor_impl(ov::Tensor(ov::element::f16, ov::Shape{1, 5, 2, 4}));
    auto i64 = ov::get_tensor_impl(ov::Tensor(ov::element::i64, ov::Shape{1, 5, 2, 4}));
    EXPECT_THROW(ov::npuw::util::copy_to_right(f32, i64), ov::Exception);
    EXPECT_THROW(ov::npuw::util::copy_to_right(f16, f32), ov::Exception);
    EXPECT_THROW(ov::npuw::util::copy_to_left(f32, i64), ov::Exception);
    EXPECT_THROW(ov::npuw::util::copy_to_left(f16, f32), ov::Exception);
    EXPECT_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(f32, i64, 0, 2), ov::Exception);
    EXPECT_THROW(ov::npuw::util::copy_per_layer_inputs_chunk_to_left(f16, f32, 0, 2), ov::Exception);
}

}  // namespace
