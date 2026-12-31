// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/test_common.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "transformations/common_optimizations/compress_float_constants.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

class SerializationConstantCompressionTest : public ov::test::TestsCommon {
protected:
    std::string m_out_xml_path_1;
    std::string m_out_bin_path_1;

    void SetUp() override {
        std::string filePrefix = ov::test::utils::generateTestFilePrefix();
        m_out_xml_path_1 = filePrefix + ".xml";
        m_out_bin_path_1 = filePrefix + ".bin";
    }

    void TearDown() override {
        std::remove(m_out_xml_path_1.c_str());
        std::remove(m_out_bin_path_1.c_str());
    }

    std::uintmax_t file_size(std::ifstream& f) {
        // get length of file:
        const auto pos_to_restore = f.tellg();
        f.seekg(0, f.end);
        std::uintmax_t length = f.tellg();
        f.seekg(pos_to_restore, f.beg);
        return length;
    }
};

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsI32) {
    constexpr int unique_const_count = 1;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int32_t));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsI64) {
    constexpr int unique_const_count = 1;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::i64, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::i64, shape, {1, 2, 3, 4, 5, 6, 7, 8});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int64_t));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsFP32_COMPRESSED_TO_F16) {
    constexpr int unique_const_count = 1;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});
    ov::pass::CompressFloatConstants(/*postponed=*/true).run_on_model(model);
    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(ov::float16));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsFP16) {
    constexpr int unique_const_count = 1;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::f16, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::f16, shape, {1, 2, 3, 4, 5, 6, 7, 8});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(ov::float16));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsFP32) {
    constexpr int unique_const_count = 1;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(float));
}

TEST_F(SerializationConstantCompressionTest, NonIdenticalConstantsI64) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2};

    // hash_combine returns the same hash for this two constants so we also check the content of arrays
    auto A = ov::op::v0::Constant::create(ov::element::i64, shape, {2, 2});
    auto B = ov::op::v0::Constant::create(ov::element::i64, shape, {0, 128});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int64_t));
}

TEST_F(SerializationConstantCompressionTest, NonIdenticalConstantsI64_CHECK_MULTIMAP) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2};

    // hash_combine returns the same hash for this two constants so we also check the content of arrays
    auto A = ov::op::v0::Constant::create(ov::element::i64, shape, {2, 2});
    auto B = ov::op::v0::Constant::create(ov::element::i64, shape, {0, 128});
    auto C = ov::op::v0::Constant::create(ov::element::i64, shape, {2, 2});
    auto D = ov::op::v0::Constant::create(ov::element::i64, shape, {0, 128});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B, C, D}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int64_t));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsTimesTwo) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto C = ov::op::v0::Constant::create(ov::element::i32, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto D = ov::op::v0::Constant::create(ov::element::i32, shape, {0, 3, 1, 2, 5, 6, 25, 3});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B, C, D}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int32_t));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsTimesTwo_FP32_COMPRESSED_TO_FP16) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto C = ov::op::v0::Constant::create(ov::element::f32, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto D = ov::op::v0::Constant::create(ov::element::f32, shape, {0, 3, 1, 2, 5, 6, 25, 3});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B, C, D}, ov::ParameterVector{});
    ov::pass::CompressFloatConstants(/*postponed=*/true).run_on_model(model);
    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(ov::float16));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsTimesTwoMultipleOccurrences) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::i32, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto C = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto D = ov::op::v0::Constant::create(ov::element::i32, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto E = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto F = ov::op::v0::Constant::create(ov::element::i32, shape, {0, 3, 1, 2, 5, 6, 25, 3});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B, C, D, E, F}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int32_t));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsTimesTwoMultipleOccurrences_FP32_COMPRESSED_TO_FP16) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::f32, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto C = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto D = ov::op::v0::Constant::create(ov::element::f32, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto E = ov::op::v0::Constant::create(ov::element::f32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto F = ov::op::v0::Constant::create(ov::element::f32, shape, {0, 3, 1, 2, 5, 6, 25, 3});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B, C, D, E, F}, ov::ParameterVector{});
    ov::pass::CompressFloatConstants(/*postponed=*/true).run_on_model(model);
    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(ov::float16));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsTimesTwoMultipleOccurrences_FP64_COMPRESSED_TO_FP16) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::f64, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::f64, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto C = ov::op::v0::Constant::create(ov::element::f64, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto D = ov::op::v0::Constant::create(ov::element::f64, shape, {0, 3, 1, 2, 5, 6, 25, 3});
    auto E = ov::op::v0::Constant::create(ov::element::f64, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto F = ov::op::v0::Constant::create(ov::element::f64, shape, {0, 3, 1, 2, 5, 6, 25, 3});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B, C, D, E, F}, ov::ParameterVector{});
    ov::pass::CompressFloatConstants(/*postponed=*/true).run_on_model(model);
    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(ov::float16));
}

TEST_F(SerializationConstantCompressionTest, NonIdenticalConstants) {
    constexpr int unique_const_count = 2;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2, 3, 4, 5, 6, 7, 8});
    auto B = ov::op::v0::Constant::create(ov::element::i32, shape, {2, 2, 3, 4, 5, 6, 7, 8});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int32_t));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsDifferentTypesI32I64) {
    constexpr int unique_const_count = 1;
    const ov::Shape shape{2, 2, 2};

    auto A = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 0, 2, 0, 3, 0, 4, 0});
    auto B = ov::op::v0::Constant::create(ov::element::i64, ov::Shape({1, 2, 2}), {1, 2, 3, 4});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int32_t));
}

TEST_F(SerializationConstantCompressionTest, IdenticalConstantsDifferentTypesI32I8) {
    constexpr int unique_const_count = 1;
    const ov::Shape shape{1, 1, 2};

    auto A = ov::op::v0::Constant::create(ov::element::i32, shape, {1, 2});
    auto B = ov::op::v0::Constant::create(ov::element::i8, ov::Shape({1, 2, 4}), {1, 0, 0, 0, 2, 0, 0, 0});

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * ov::shape_size(shape) * sizeof(int32_t));
}

TEST_F(SerializationConstantCompressionTest, EmptyConstants) {
    constexpr int unique_const_count = 1;
    auto A = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    auto B = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});

    auto model_initial = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model_initial);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * sizeof(int8_t));

    ov::Core core;
    auto model_imported = core.read_model(m_out_xml_path_1, m_out_bin_path_1);

    const auto& [success, message] = compare_functions(model_initial, model_imported, true, true, false, true, true);
    ASSERT_TRUE(success) << message;
}

TEST_F(SerializationConstantCompressionTest, EmptyAndNotEmptyConstantSameValues) {
    constexpr int unique_const_count = 1;
    auto A = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    auto B = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{1}, std::vector<int8_t>{0});

    auto model_initial = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model_initial);

    std::ifstream xml_1(m_out_xml_path_1, std::ios::binary);
    std::ifstream bin_1(m_out_bin_path_1, std::ios::binary);

    ASSERT_EQ(file_size(bin_1), unique_const_count * sizeof(int8_t));

    ov::Core core;
    auto model_imported = core.read_model(m_out_xml_path_1, m_out_bin_path_1);

    const auto& [success, message] = compare_functions(model_initial, model_imported, true, true, false, true, true);
    ASSERT_TRUE(success) << message;
}

TEST_F(SerializationConstantCompressionTest, EmptyAndNotEmptyConstantsDifferentValues) {
    auto A = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    auto B = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{1}, std::vector<int8_t>{1});

    auto model_initial = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model_initial);

    // No exact .bin size assertion: A is an empty i32 constant with a 1 B placeholder allocation
    // (see Constant::allocate_buffer), so its alignment padding can vary with traversal order.
    ov::Core core;
    auto model_imported = core.read_model(m_out_xml_path_1, m_out_bin_path_1);

    // Verify the two constants were not deduplicated (different data, different pointers)
    std::vector<const void*> ptrs;
    for (auto& node : model_imported->get_ops()) {
        if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(node))
            ptrs.push_back(c->get_data_ptr());
    }
    ASSERT_EQ(ptrs.size(), 2);
    ASSERT_NE(ptrs[0], ptrs[1]);

    const auto& [success, message] = compare_functions(model_initial, model_imported, true, true, false, true, true);
    ASSERT_TRUE(success) << message;
}

TEST_F(SerializationConstantCompressionTest, StringConstantsRoundTrip) {
    // Three distinct string constant tensors: verify each one round-trips with exact string content.
    auto vocab_A = ov::op::v0::Constant::create(ov::element::string,
                                                ov::Shape{4},
                                                std::vector<std::string>{"UNKNOWN", "cat", "dog", "fish"});

    auto vocab_B = ov::op::v0::Constant::create(ov::element::string,
                                                ov::Shape{4},
                                                std::vector<std::string>{"UNKNOWN", "red", "green", "blue"});

    auto vocab_C = ov::op::v0::Constant::create(ov::element::string,
                                                ov::Shape{3},
                                                std::vector<std::string>{"sports", "politics", "tech"});

    auto model_initial =
        std::make_shared<ov::Model>(ov::OutputVector{vocab_A, vocab_B, vocab_C}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model_initial);

    ov::Core core;
    auto model_imported = core.read_model(m_out_xml_path_1, m_out_bin_path_1);

    std::vector<std::shared_ptr<ov::op::v0::Constant>> consts;
    for (const auto& result : model_imported->get_results()) {
        if (const auto c = std::dynamic_pointer_cast<ov::op::v0::Constant>(result->get_input_node_shared_ptr(0))) {
            if (c->get_element_type() == ov::element::string) {
                consts.push_back(c);
            }
        }
    }
    ASSERT_EQ(consts.size(), 3u);

    std::vector<std::vector<std::string>> actual;
    for (const auto& c : consts) {
        actual.push_back(c->get_vector<std::string>());
    }

    std::vector<std::vector<std::string>> expected{
        {"UNKNOWN", "cat", "dog", "fish"},
        {"UNKNOWN", "red", "green", "blue"},
        {"sports", "politics", "tech"},
    };

    EXPECT_EQ(actual, expected);
}

TEST_F(SerializationConstantCompressionTest, IdenticalStringConstantsRoundTrip) {
    const std::vector<std::string> vocab{"UNKNOWN", "cat", "dog", "fish"};

    auto A = ov::op::v0::Constant::create(ov::element::string, ov::Shape{4}, vocab);
    auto B = ov::op::v0::Constant::create(ov::element::string, ov::Shape{4}, vocab);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{A, B}, ov::ParameterVector{});

    ov::pass::Serialize(m_out_xml_path_1, m_out_bin_path_1).run_on_model(model);

    ov::Core core;
    auto model_imported = core.read_model(m_out_xml_path_1, m_out_bin_path_1);

    for (const auto& result : model_imported->get_results()) {
        if (const auto c = std::dynamic_pointer_cast<ov::op::v0::Constant>(result->get_input_node_shared_ptr(0))) {
            if (c->get_element_type() == ov::element::string) {
                EXPECT_EQ(c->get_vector<std::string>(), vocab);
            }
        }
    }
}

TEST_F(SerializationConstantCompressionTest, SaveModelCompressToFp16PreservesBitExactF32RoPEInvFreq) {
    constexpr size_t half_dim = 64;
    std::vector<float> inv_freq_vals(half_dim);
    for (size_t i = 0; i < half_dim; ++i) {
        inv_freq_vals[i] = 1.0f / std::pow(1000000.0f, static_cast<float>(2 * i) / static_cast<float>(2 * half_dim));
    }
    const std::vector<float> weight_vals(half_dim * half_dim, 0.5f);

    auto pos_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto pos_f32 = std::make_shared<ov::op::v0::Convert>(pos_ids, ov::element::f32);
    auto pos_3d =
        std::make_shared<ov::op::v0::Unsqueeze>(pos_f32,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
    auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim, 1}, inv_freq_vals);
    inv_freq->set_friendly_name("rope_inv_freq");
    auto freqs = std::make_shared<ov::op::v0::MatMul>(inv_freq, pos_3d);
    auto sin_out = std::make_shared<ov::op::v0::Sin>(freqs);
    auto cos_out = std::make_shared<ov::op::v0::Cos>(freqs);

    auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{half_dim, half_dim}, weight_vals);
    weight->set_friendly_name("linear_weight");
    auto proj = std::make_shared<ov::op::v0::MatMul>(hidden, weight);

    auto model =
        std::make_shared<ov::Model>(ov::OutputVector{sin_out, cos_out, proj}, ov::ParameterVector{pos_ids, hidden});

    ov::save_model(model, m_out_xml_path_1, /*compress_to_fp16=*/true);

    ov::Core core;
    auto reloaded = core.read_model(m_out_xml_path_1);

    std::shared_ptr<ov::op::v0::Constant> reloaded_inv_freq;
    std::shared_ptr<ov::op::v0::Constant> reloaded_weight;
    for (const auto& op : reloaded->get_ordered_ops()) {
        if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(op)) {
            if (c->get_friendly_name() == "rope_inv_freq" || c->get_friendly_name() == "rope_inv_freq_compressed") {
                reloaded_inv_freq = c;
            } else if (c->get_friendly_name() == "linear_weight" ||
                       c->get_friendly_name() == "linear_weight_compressed") {
                reloaded_weight = c;
            }
        }
    }

    ASSERT_NE(reloaded_inv_freq, nullptr);
    EXPECT_EQ(reloaded_inv_freq->get_element_type(), ov::element::f32);
    EXPECT_TRUE(ov::is_conversion_disabled(reloaded_inv_freq, ov::element::f16));
    EXPECT_EQ(reloaded_inv_freq->get_vector<float>(), inv_freq_vals);

    ASSERT_NE(reloaded_weight, nullptr);
    EXPECT_EQ(reloaded_weight->get_element_type(), ov::element::f16);
}

TEST_F(SerializationConstantCompressionTest, SaveModelCompressToFp16PreservesBitExactF32Gather2DAngleTable) {
    // Pixtral / Mistral 3 vision tower shape: [12100, 64] (110x110 spatial patches, head_dim=64).
    constexpr size_t grid_side = 110;
    constexpr size_t num_positions = grid_side * grid_side;
    constexpr size_t angle_dim = 64;

    std::vector<float> inv_freq(angle_dim);
    for (size_t c = 0; c < angle_dim; ++c) {
        inv_freq[c] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * (c / 2)) / static_cast<float>(angle_dim));
    }
    std::vector<float> angle_table_vals(num_positions * angle_dim);
    for (size_t pos = 0; pos < num_positions; ++pos) {
        const float h = static_cast<float>(pos / grid_side);
        const float w = static_cast<float>(pos % grid_side);
        for (size_t c = 0; c < angle_dim; ++c) {
            const float coord = (c % 2 == 0) ? h : w;
            angle_table_vals[pos * angle_dim + c] = coord * inv_freq[c];
        }
    }
    const std::vector<float> embed_vals(128 * angle_dim, 0.25f);

    auto patch_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
    auto token_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});

    auto angle_table =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{num_positions, angle_dim}, angle_table_vals);
    angle_table->set_friendly_name("vision_rope_table");
    auto gathered_angles =
        std::make_shared<ov::op::v8::Gather>(angle_table,
                                             patch_ids,
                                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    auto sin_out = std::make_shared<ov::op::v0::Sin>(gathered_angles);
    auto cos_out = std::make_shared<ov::op::v0::Cos>(gathered_angles);

    auto embed_table = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128, angle_dim}, embed_vals);
    embed_table->set_friendly_name("token_embedding_table");
    auto gathered_embed =
        std::make_shared<ov::op::v8::Gather>(embed_table,
                                             token_ids,
                                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));

    auto model = std::make_shared<ov::Model>(ov::OutputVector{sin_out, cos_out, gathered_embed},
                                             ov::ParameterVector{patch_ids, token_ids});

    ov::save_model(model, m_out_xml_path_1, /*compress_to_fp16=*/true);

    ov::Core core;
    auto reloaded = core.read_model(m_out_xml_path_1);

    std::shared_ptr<ov::op::v0::Constant> reloaded_angle_table;
    std::shared_ptr<ov::op::v0::Constant> reloaded_embed_table;
    for (const auto& op : reloaded->get_ordered_ops()) {
        if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(op)) {
            if (c->get_friendly_name() == "vision_rope_table" ||
                c->get_friendly_name() == "vision_rope_table_compressed") {
                reloaded_angle_table = c;
            } else if (c->get_friendly_name() == "token_embedding_table" ||
                       c->get_friendly_name() == "token_embedding_table_compressed") {
                reloaded_embed_table = c;
            }
        }
    }

    ASSERT_NE(reloaded_angle_table, nullptr);
    EXPECT_EQ(reloaded_angle_table->get_element_type(), ov::element::f32);
    EXPECT_TRUE(ov::is_conversion_disabled(reloaded_angle_table, ov::element::f16));
    EXPECT_EQ(reloaded_angle_table->get_vector<float>(), angle_table_vals);

    ASSERT_NE(reloaded_embed_table, nullptr);
    EXPECT_EQ(reloaded_embed_table->get_element_type(), ov::element::f16);
}
