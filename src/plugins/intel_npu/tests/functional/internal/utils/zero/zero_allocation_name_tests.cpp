// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <array>
#include <regex>
#include <string>

#include "common/utils.hpp"
#include "intel_npu/utils/zero/zero_tensor.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"

using ::intel_npu::make_allocation_name;
using ::intel_npu::MAX_ALLOCATION_LABEL_LENGTH;
using ::intel_npu::name_origin;
using ::intel_npu::update_allocation_name;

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

// the grammar of every allocation name: <origin>:<label>:<dtype>[<d0,d1,...>][#<index>]
const std::regex name_regex(R"(^([a-z_0-9]+):([^:#\[]*)(?::(\w+)\[([\d,]*)\])(?:#(\d+))?$)");

class ZeroAllocationNameTests : public ::testing::Test {
protected:
    // the names are only built if the info logs are printed
    ov::test::utils::LoggerLevelGuard logger_level_guard{ov::log::Level::INFO};
};

}  // namespace

TEST_F(ZeroAllocationNameTests, EveryOriginMatchesTheGrammar) {
    for (const auto origin : all_origins) {
        const std::string prefix = std::string(::intel_npu::name_origin_to_string(origin)) + ":";

        const auto with_type_and_shape = make_allocation_name(origin, "label", ov::element::f32, ov::Shape{1, 3});
        EXPECT_EQ(with_type_and_shape, prefix + "label:f32[1,3]");

        const auto with_index = make_allocation_name(origin, "label", ov::element::u8, ov::Shape{7}, 5);
        EXPECT_EQ(with_index, prefix + "label:u8[7]#5");

        for (const auto* name : {&with_type_and_shape, &with_index}) {
            std::smatch match;
            EXPECT_TRUE(std::regex_match(*name, match, name_regex)) << *name;
        }
    }
}

TEST_F(ZeroAllocationNameTests, ExamplesOfTheNamingScheme) {
    EXPECT_EQ(make_allocation_name(name_origin::port, "result.1", ov::element::u8, ov::Shape{1, 3, 224, 224}),
              "port:result.1:u8[1,3,224,224]");
    EXPECT_EQ(make_allocation_name(name_origin::port, "495", ov::element::f32, ov::Shape{1, 1000}),
              "port:495:f32[1,1000]");
    EXPECT_EQ(make_allocation_name(name_origin::port_list, "input_ids", ov::element::i64, ov::Shape{1, 128}, 3),
              "port_list:input_ids:i64[1,128]#3");
    EXPECT_EQ(make_allocation_name(name_origin::variable_state,
                                   "past_key_values.0.key",
                                   ov::element::f16,
                                   ov::Shape{1, 8, 0, 128}),
              "variable_state:past_key_values.0.key:f16[1,8,0,128]");
    EXPECT_EQ(make_allocation_name(name_origin::weightless_init, "inputs", ov::element::u8, ov::Shape{123456}),
              "weightless_init:inputs:u8[123456]");
    EXPECT_EQ(make_allocation_name(name_origin::remote_l0, "", ov::element::f32, ov::Shape{1, 3, 224, 224}),
              "remote_l0:-:f32[1,3,224,224]");
}

TEST_F(ZeroAllocationNameTests, ScalarShapeIsReportedAsEmptyBrackets) {
    EXPECT_EQ(make_allocation_name(name_origin::port, "scalar", ov::element::i32, ov::Shape{}), "port:scalar:i32[]");
}

TEST_F(ZeroAllocationNameTests, LabelIsSanitized) {
    // allowed characters are kept
    EXPECT_EQ(make_allocation_name(name_origin::port, "aZ09_./-", ov::element::f32, ov::Shape{1}),
              "port:aZ09_./-:f32[1]");
    // everything else is replaced, including the characters used by the grammar
    EXPECT_EQ(make_allocation_name(name_origin::port, "a b:c#d[e]\"f", ov::element::f32, ov::Shape{1}),
              "port:a_b_c_d_e__f:f32[1]");
    EXPECT_EQ(make_allocation_name(name_origin::port, "tensor\nname\t1", ov::element::f32, ov::Shape{1}),
              "port:tensor_name_1:f32[1]");

    std::smatch match;
    const auto name = make_allocation_name(name_origin::port, "a b:c#d[e]", ov::element::f32, ov::Shape{2});
    EXPECT_TRUE(std::regex_match(name, match, name_regex)) << name;
    EXPECT_EQ(match[2].str(), "a_b_c_d_e_");
}

TEST_F(ZeroAllocationNameTests, LabelIsTruncated) {
    const std::string long_label(MAX_ALLOCATION_LABEL_LENGTH * 2, 'a');

    // the type, the shape and the index are not truncated
    EXPECT_EQ(make_allocation_name(name_origin::other, long_label, ov::element::u8, ov::Shape{4}, 1),
              "other:" + std::string(MAX_ALLOCATION_LABEL_LENGTH, 'a') + ":u8[4]#1");
}

TEST_F(ZeroAllocationNameTests, NameIsNotBuiltIfInfoLogsAreNotPrinted) {
    {
        ov::test::utils::LoggerLevelGuard warning_level_guard(ov::log::Level::WARNING);

        EXPECT_TRUE(make_allocation_name(name_origin::port, "label", ov::element::f32, ov::Shape{1}).empty());
        EXPECT_TRUE(make_allocation_name(name_origin::port_list, "label", ov::element::f32, ov::Shape{1}, 1).empty());
    }

    EXPECT_FALSE(make_allocation_name(name_origin::port, "label", ov::element::f32, ov::Shape{1}).empty());
}

TEST_F(ZeroAllocationNameTests, UpdateReplacesTheTypeAndTheShapeOnly) {
    auto name = make_allocation_name(name_origin::port_list, "inputs", ov::element::u8, ov::Shape{4096}, 3);
    update_allocation_name(name, ov::element::u8, ov::Shape{8192});
    EXPECT_EQ(name, "port_list:inputs:u8[8192]#3");

    auto without_index = make_allocation_name(name_origin::port, "input", ov::element::f32, ov::Shape{1, 3});
    update_allocation_name(without_index, ov::element::f16, ov::Shape{});
    EXPECT_EQ(without_index, "port:input:f16[]");
}

TEST_F(ZeroAllocationNameTests, UpdateKeepsTheNamesWithoutTypeAndShape) {
    std::string default_name = "other:-";
    update_allocation_name(default_name, ov::element::f32, ov::Shape{4});
    EXPECT_EQ(default_name, "other:-");

    std::string empty_name;
    update_allocation_name(empty_name, ov::element::f32, ov::Shape{4});
    EXPECT_TRUE(empty_name.empty());
}
