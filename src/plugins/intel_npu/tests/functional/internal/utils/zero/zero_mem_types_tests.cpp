// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <array>
#include <regex>
#include <string>

#include "common/utils.hpp"
#include "intel_npu/utils/zero/zero_mem_types.hpp"
#include "intel_npu/utils/zero/zero_tensor.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"

using ::intel_npu::AllocationInfo;
using ::intel_npu::AllocationName;
using ::intel_npu::memory_purpose;
using ::intel_npu::name_origin;

namespace {

constexpr std::array<name_origin, 10> all_origins = {name_origin::port,
                                                     name_origin::port_list,
                                                     name_origin::variable_state,
                                                     name_origin::weightless_init,
                                                     name_origin::remote_l0,
                                                     name_origin::remote_shared,
                                                     name_origin::remote_mmap,
                                                     name_origin::remote_cpu_va,
                                                     name_origin::remote_file,
                                                     name_origin::other};

// the grammar of every allocation name: <origin>:<label>[:<dtype>[<d0,d1,...>]][#<index>]
const std::regex name_regex(R"(^([a-z_0-9]+):([^:#\[]*)(?::(\w+)\[([\d,]*)\])?(?:#(\d+))?$)");

class ZeroMemTypesTests : public ::testing::Test {
protected:
    // the names are only built if the info logs are printed
    ov::test::utils::LoggerLevelGuard logger_level_guard{ov::log::Level::INFO};
};

}  // namespace

TEST_F(ZeroMemTypesTests, DefaultNameIsOtherDash) {
    const AllocationName name;
    EXPECT_EQ(name.str(), "other:-");
    EXPECT_FALSE(name.empty());
}

TEST_F(ZeroMemTypesTests, EveryOriginMatchesTheGrammar) {
    for (const auto origin : all_origins) {
        const std::string prefix = std::string(::intel_npu::name_origin_to_string(origin)) + ":";

        const auto label_only = AllocationName::make(origin, "label");
        EXPECT_EQ(label_only.str(), prefix + "label");

        const auto with_type_and_shape = make_allocation_name(origin, "label", ov::element::f32, ov::Shape{1, 3});
        EXPECT_EQ(with_type_and_shape.str(), prefix + "label:f32[1,3]");

        const auto with_index = make_allocation_name(origin, "label", ov::element::u8, ov::Shape{7}, 5);
        EXPECT_EQ(with_index.str(), prefix + "label:u8[7]#5");

        const auto index_only = AllocationName::make(origin, "label", 2);
        EXPECT_EQ(index_only.str(), prefix + "label#2");

        for (const auto* name : {&label_only, &with_type_and_shape, &with_index, &index_only}) {
            std::smatch match;
            EXPECT_TRUE(std::regex_match(name->str(), match, name_regex)) << name->str();
        }
    }
}

TEST_F(ZeroMemTypesTests, ExamplesOfTheNamingScheme) {
    EXPECT_EQ(make_allocation_name(name_origin::port, "result.1", ov::element::u8, ov::Shape{1, 3, 224, 224}).str(),
              "port:result.1:u8[1,3,224,224]");
    EXPECT_EQ(make_allocation_name(name_origin::port, "495", ov::element::f32, ov::Shape{1, 1000}).str(),
              "port:495:f32[1,1000]");
    EXPECT_EQ(make_allocation_name(name_origin::port_list, "input_ids", ov::element::i64, ov::Shape{1, 128}, 3).str(),
              "port_list:input_ids:i64[1,128]#3");
    EXPECT_EQ(make_allocation_name(name_origin::variable_state,
                                   "past_key_values.0.key",
                                   ov::element::f16,
                                   ov::Shape{1, 8, 0, 128})
                  .str(),
              "variable_state:past_key_values.0.key:f16[1,8,0,128]");
    EXPECT_EQ(make_allocation_name(name_origin::weightless_init, "inputs", ov::element::u8, ov::Shape{123456}, 3).str(),
              "weightless_init:inputs:u8[123456]#3");
    EXPECT_EQ(make_allocation_name(name_origin::remote_l0, "", ov::element::f32, ov::Shape{1, 3, 224, 224}).str(),
              "remote_l0:-:f32[1,3,224,224]");
    EXPECT_EQ(AllocationName::make(name_origin::other, "file_staging").str(), "other:file_staging");
    EXPECT_EQ(AllocationName::make(name_origin::other, "").str(), "other:-");
}

TEST_F(ZeroMemTypesTests, ScalarShapeIsReportedAsEmptyBrackets) {
    EXPECT_EQ(make_allocation_name(name_origin::port, "scalar", ov::element::i32, ov::Shape{}).str(),
              "port:scalar:i32[]");
}

TEST_F(ZeroMemTypesTests, LabelIsSanitized) {
    // allowed characters are kept
    EXPECT_EQ(AllocationName::make(name_origin::port, "aZ09_./-").str(), "port:aZ09_./-");
    // everything else is replaced, including the characters used by the grammar
    EXPECT_EQ(AllocationName::make(name_origin::port, "a b:c#d[e]\"f").str(), "port:a_b_c_d_e__f");
    EXPECT_EQ(AllocationName::make(name_origin::port, "tensor\nname\t1").str(), "port:tensor_name_1");

    std::smatch match;
    const auto name = make_allocation_name(name_origin::port, "a b:c#d[e]", ov::element::f32, ov::Shape{2});
    EXPECT_TRUE(std::regex_match(name.str(), match, name_regex)) << name.str();
    EXPECT_EQ(match[2].str(), "a_b_c_d_e_");
}

TEST_F(ZeroMemTypesTests, LabelIsTruncated) {
    const std::string long_label(AllocationName::MAX_LABEL_LENGTH * 2, 'a');
    EXPECT_EQ(AllocationName::make(name_origin::other, long_label).str(),
              "other:" + std::string(AllocationName::MAX_LABEL_LENGTH, 'a'));

    // the type, the shape and the index are not truncated
    EXPECT_EQ(make_allocation_name(name_origin::other, long_label, ov::element::u8, ov::Shape{4}, 1).str(),
              "other:" + std::string(AllocationName::MAX_LABEL_LENGTH, 'a') + ":u8[4]#1");
}

TEST_F(ZeroMemTypesTests, NameIsNotBuiltIfInfoLogsAreNotPrinted) {
    {
        ov::test::utils::LoggerLevelGuard warning_level_guard(ov::log::Level::WARNING);

        EXPECT_FALSE(AllocationName::is_enabled());
        EXPECT_TRUE(AllocationName::make(name_origin::port, "label").empty());
        EXPECT_TRUE(make_allocation_name(name_origin::port, "label", ov::element::f32, ov::Shape{1}).empty());
        EXPECT_TRUE(make_allocation_name(name_origin::port_list, "label", ov::element::f32, ov::Shape{1}, 1).empty());

        // a name which was not given is still the default one
        EXPECT_EQ(AllocationName().str(), "other:-");
    }

    EXPECT_TRUE(AllocationName::is_enabled());
    EXPECT_FALSE(AllocationName::make(name_origin::port, "label").empty());
}

TEST_F(ZeroMemTypesTests, AllocationInfoConstructors) {
    const AllocationInfo default_info;
    EXPECT_EQ(default_info.purpose, memory_purpose::unknown);
    EXPECT_EQ(default_info.name.str(), "other:-");

    const AllocationInfo purpose_and_name(memory_purpose::user_tensor,
                                          AllocationName::make(name_origin::variable_state, "state"));
    EXPECT_EQ(purpose_and_name.purpose, memory_purpose::user_tensor);
    EXPECT_EQ(purpose_and_name.name.str(), "variable_state:state");
}

TEST(ZeroMemTypesPurposeTests, PurposeToString) {
    using ::intel_npu::memory_purpose_to_string;

    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::unknown), "unknown");
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::input), "input");
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::output), "output");
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::input_output), "input_output");
    EXPECT_STREQ(memory_purpose_to_string(memory_purpose::user_tensor), "user_tensor");
    // out of range values must not crash the logger
    EXPECT_STREQ(memory_purpose_to_string(static_cast<memory_purpose>(255)), "unknown");
}

TEST_F(ZeroMemTypesTests, SetTypeAndShapeReplacesTheShapeOnly) {
    auto name = make_allocation_name(name_origin::weightless_init, "inputs", ov::element::u8, ov::Shape{4096}, 3);
    name.set_type_and_shape(ov::element::u8, ov::Shape{8192});
    EXPECT_EQ(name.str(), "weightless_init:inputs:u8[8192]#3");

    auto without_index = make_allocation_name(name_origin::port, "input", ov::element::f32, ov::Shape{1, 3});
    without_index.set_type_and_shape(ov::element::f16, ov::Shape{});
    EXPECT_EQ(without_index.str(), "port:input:f16[]");
}

TEST_F(ZeroMemTypesTests, SetTypeAndShapeKeepsTheNamesWithoutThem) {
    auto label_only = AllocationName::make(name_origin::other, "user_buffer", 2);
    label_only.set_type_and_shape(ov::element::f32, ov::Shape{4});
    EXPECT_EQ(label_only.str(), "other:user_buffer#2");

    AllocationName default_name;
    default_name.set_type_and_shape(ov::element::f32, ov::Shape{4});
    EXPECT_EQ(default_name.str(), "other:-");

    AllocationName empty_name;
    {
        ov::test::utils::LoggerLevelGuard warning_level_guard(ov::log::Level::WARNING);
        empty_name = make_allocation_name(name_origin::port, "label", ov::element::f32, ov::Shape{1});
    }
    ASSERT_TRUE(empty_name.empty());
    empty_name.set_type_and_shape(ov::element::f32, ov::Shape{4});
    EXPECT_TRUE(empty_name.empty());
}

TEST_F(ZeroMemTypesTests, TypeAndShapeCanBeGivenWithoutOpenVINOTypes) {
    const std::array<size_t, 2> shape = {2, 3};
    EXPECT_EQ(AllocationName::make(name_origin::port, "p", "f32", shape).str(), "port:p:f32[2,3]");

    auto name = AllocationName::make(name_origin::port_list, "p", "f32", shape, 1);
    name.set_type_and_shape("i8", std::array<size_t, 1>{7});
    EXPECT_EQ(name.str(), "port_list:p:i8[7]#1");
}
