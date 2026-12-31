// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <limits>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"

namespace {

// Operation with an attribute of every kind that ov::AttributeVisitor offers. Defaults are zero values, so that an
// attribute that is not read is detected.
class AttributeKindsOp : public ov::op::Op {
public:
    OPENVINO_OP("AttributeKindsOp", "read_attributes_test");

    AttributeKindsOp() = default;

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("flag", m_flag);
        visitor.on_attribute("i8", m_i8);
        visitor.on_attribute("u16", m_u16);
        visitor.on_attribute("i32", m_i32);
        visitor.on_attribute("u32", m_u32);
        visitor.on_attribute("i64", m_i64);
        visitor.on_attribute("u64", m_u64);
        visitor.on_attribute("f32", m_f32);
        visitor.on_attribute("f64", m_f64);
        visitor.on_attribute("text", m_text);
        visitor.on_attribute("type", m_type);
        visitor.on_attribute("mode", m_mode);
        visitor.on_attribute("shape", m_shape);
        visitor.on_attribute("strides", m_strides);
        visitor.on_attribute("i8s", m_i8s);
        visitor.on_attribute("i32s", m_i32s);
        visitor.on_attribute("u32s", m_u32s);
        visitor.on_attribute("i64s", m_i64s);
        visitor.on_attribute("u64s", m_u64s);
        visitor.on_attribute("f32s", m_f32s);
        visitor.on_attribute("f64s", m_f64s);
        visitor.on_attribute("texts", m_texts);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        auto op = std::make_shared<AttributeKindsOp>(*this);
        op->set_arguments(new_args);
        return op;
    }

    void set_non_default_values() {
        m_flag = true;
        m_i8 = -5;
        m_u16 = 65000;
        m_i32 = -2000000000;
        m_u32 = 4000000000u;
        m_i64 = -9000000000LL;
        m_u64 = 9000000000ULL;
        m_f32 = 0.5f;
        m_f64 = 1.25;
        m_text = "abc";
        m_type = ov::element::f16;
        m_mode = ov::op::PadMode::REFLECT;
        m_shape = ov::Shape{2, 3};
        m_strides = ov::Strides{1, 2};
        m_i8s = {-1, 7};
        m_i32s = {-1, 7};
        m_u32s = {4000000000u, 6};
        m_i64s = {-9000000000LL, 7};
        m_u64s = {5, 9000000000ULL};
        m_f32s = {0.25f, 0.5f};
        m_f64s = {1.5, 2.5};
        m_texts = {"x", "yz"};
    }

    bool m_flag = false;
    int8_t m_i8 = 0;
    uint16_t m_u16 = 0;
    int32_t m_i32 = 0;
    uint32_t m_u32 = 0;
    int64_t m_i64 = 0;
    uint64_t m_u64 = 0;
    float m_f32 = 0.0f;
    double m_f64 = 0.0;
    std::string m_text;
    ov::element::Type m_type = ov::element::dynamic;
    ov::op::PadMode m_mode = ov::op::PadMode::CONSTANT;
    ov::Shape m_shape;
    ov::Strides m_strides;
    std::vector<int8_t> m_i8s;
    std::vector<int32_t> m_i32s;
    std::vector<uint32_t> m_u32s;
    std::vector<int64_t> m_i64s;
    std::vector<uint64_t> m_u64s;
    std::vector<float> m_f32s;
    std::vector<double> m_f64s;
    std::vector<std::string> m_texts;
};

// Operation with an attribute that has no canonical representation
class UnsupportedAttributeOp : public ov::op::Op {
public:
    OPENVINO_OP("UnsupportedAttributeOp", "read_attributes_test");

    UnsupportedAttributeOp() = default;

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("partial_shape", m_partial_shape);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector&) const override {
        return std::make_shared<UnsupportedAttributeOp>();
    }

    ov::PartialShape m_partial_shape{2, -1};
};

}  // namespace

// The canonical attribute types are the only ones that ov::read_attributes() produces.
TEST(ReadAttributes, ReturnsCanonicalTypes) {
    AttributeKindsOp op;
    op.set_non_default_values();
    const auto attrs = ov::read_attributes(op);
    EXPECT_EQ(attrs.size(), 22u);
    EXPECT_EQ(attrs.at("flag").as<bool>(), true);
    for (const auto& name : {"i8", "u16", "i32", "u32", "i64", "u64"}) {
        EXPECT_TRUE(attrs.at(name).is<int64_t>()) << name;
    }
    EXPECT_EQ(attrs.at("u32").as<int64_t>(), 4000000000);
    EXPECT_DOUBLE_EQ(attrs.at("f32").as<double>(), 0.5);
    EXPECT_DOUBLE_EQ(attrs.at("f64").as<double>(), 1.25);
    EXPECT_EQ(attrs.at("text").as<std::string>(), "abc");
    EXPECT_EQ(attrs.at("type").as<std::string>(), "f16");
    EXPECT_EQ(attrs.at("mode").as<std::string>(), "reflect");
    EXPECT_EQ(attrs.at("shape").as<std::vector<int64_t>>(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(attrs.at("strides").as<std::vector<int64_t>>(), (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(attrs.at("i8s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-1, 7}));
    EXPECT_EQ(attrs.at("i32s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-1, 7}));
    EXPECT_EQ(attrs.at("u32s").as<std::vector<int64_t>>(), (std::vector<int64_t>{4000000000, 6}));
    EXPECT_EQ(attrs.at("i64s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-9000000000, 7}));
    EXPECT_EQ(attrs.at("u64s").as<std::vector<int64_t>>(), (std::vector<int64_t>{5, 9000000000}));
    EXPECT_EQ(attrs.at("f32s").as<std::vector<double>>(), (std::vector<double>{0.25, 0.5}));
    EXPECT_EQ(attrs.at("f64s").as<std::vector<double>>(), (std::vector<double>{1.5, 2.5}));
    EXPECT_EQ(attrs.at("texts").as<std::vector<std::string>>(), (std::vector<std::string>{"x", "yz"}));
}

TEST(ReadAttributes, RejectsAttributeWithoutCanonicalType) {
    UnsupportedAttributeOp op;
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::read_attributes(op), ov::Exception, "partial_shape");
}

TEST(ReadAttributes, RejectsIntegerThatDoesNotFitInt64) {
    AttributeKindsOp op;
    op.m_u64s = {std::numeric_limits<uint64_t>::max()};
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::read_attributes(op), ov::Exception, "u64s");
}
