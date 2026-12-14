// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::test {

TEST(DisablePrecisionConversionAPITest, no_attribute_returns_false) {
    auto data_1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 10});
    auto data_2 = std::make_shared<op::v0::Parameter>(element::f32, Shape{10, 1});
    auto node = std::make_shared<op::v0::MatMul>(data_1, data_2);

    // Node with no DisablePrecisionConversion at all
    ASSERT_FALSE(is_conversion_disabled(node, element::f16));
    ASSERT_FALSE(is_conversion_disabled(node, element::f32, element::f16));
    ASSERT_FALSE(is_conversion_disabled(node, element::dynamic, element::f16));
}

TEST(DisablePrecisionConversionAPITest, specific_from_to_without_dynamic_entry) {
    auto data_1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 10});
    auto data_2 = std::make_shared<op::v0::Parameter>(element::f32, Shape{10, 1});
    auto node = std::make_shared<op::v0::MatMul>(data_1, data_2);

    // Only f32->f16, no dynamic entry
    disable_conversion(node, element::f32, element::f16);

    ASSERT_FALSE(is_conversion_disabled(node, element::f16));
    ASSERT_TRUE(is_conversion_disabled(node, element::f32, element::f16));
    ASSERT_FALSE(is_conversion_disabled(node, element::f32, element::bf16));
    ASSERT_FALSE(is_conversion_disabled(node, element::f64, element::f16));
}

TEST(DisablePrecisionConversionAPITest, enable_erases_dynamic_entry) {
    auto data_1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 10});
    auto data_2 = std::make_shared<op::v0::Parameter>(element::f32, Shape{10, 1});
    auto node = std::make_shared<op::v0::MatMul>(data_1, data_2);

    // Add dynamic->f16, then remove it. dynamic entry should be erased
    disable_conversion(node, element::f16);

    ASSERT_TRUE(is_conversion_disabled(node, element::f16));
    ASSERT_TRUE(node->get_rt_info().count(DisablePrecisionConversion::get_type_info_static()));

    const auto& attr_before =
        node->get_rt_info().at(DisablePrecisionConversion::get_type_info_static()).as<DisablePrecisionConversion>();
    ASSERT_EQ(attr_before.m_disabled_precisions.count(element::dynamic), 1);

    enable_conversion(node, element::f16);

    const auto& attr_after =
        node->get_rt_info().at(DisablePrecisionConversion::get_type_info_static()).as<DisablePrecisionConversion>();
    ASSERT_EQ(attr_after.m_disabled_precisions.count(element::dynamic), 0);

    ASSERT_FALSE(is_conversion_disabled(node, element::f16));
}

TEST(DisablePrecisionConversionAPITest, specific_from_dynamic_to_blocks_all_targets) {
    auto data_1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 10});
    auto data_2 = std::make_shared<op::v0::Parameter>(element::f32, Shape{10, 1});
    auto node = std::make_shared<op::v0::MatMul>(data_1, data_2);

    // f32->dynamic means block f32 to anything
    disable_conversion(node, element::f32, element::dynamic);

    ASSERT_TRUE(is_conversion_disabled(node, element::f32, element::f16));
    ASSERT_TRUE(is_conversion_disabled(node, element::f32, element::bf16));
    ASSERT_TRUE(is_conversion_disabled(node, element::f32, element::i8));

    // Other source types are not blocked
    ASSERT_FALSE(is_conversion_disabled(node, element::f64, element::f16));
    ASSERT_FALSE(is_conversion_disabled(node, element::f16));
}

TEST(DisablePrecisionConversionAPITest, dynamic_to_dynamic_blocks_everything) {
    auto data_1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 10});
    auto data_2 = std::make_shared<op::v0::Parameter>(element::f32, Shape{10, 1});
    auto node = std::make_shared<op::v0::MatMul>(data_1, data_2);

    // dynamic->dynamic means block all conversions
    disable_conversion(node, element::dynamic, element::dynamic);

    ASSERT_TRUE(is_conversion_disabled(node, element::f16));
    ASSERT_TRUE(is_conversion_disabled(node, element::bf16));
    ASSERT_TRUE(is_conversion_disabled(node, element::f32, element::f16));
    ASSERT_TRUE(is_conversion_disabled(node, element::f64, element::bf16));
    ASSERT_TRUE(is_conversion_disabled(node, element::f32, element::i8));
}

TEST(DisablePrecisionConversionAPITest, adapter_roundtrip) {
    DisabledPrecisionMap original = {{element::dynamic, {element::f16}}, {element::f32, {element::bf16, element::f16}}};

    AttributeAdapter<DisabledPrecisionMap> serializing_adapter(original);
    const std::string& serialized = serializing_adapter.get();

    DisabledPrecisionMap restored;
    AttributeAdapter<DisabledPrecisionMap> deserializing_adapter(restored);
    deserializing_adapter.set(serialized);

    // Verify the restored map matches the original
    ASSERT_EQ(restored.size(), original.size());

    auto it_dynamic = restored.find(element::dynamic);
    ASSERT_NE(it_dynamic, restored.end());
    ASSERT_EQ(it_dynamic->second.size(), 1);
    ASSERT_TRUE(it_dynamic->second.count(element::f16));

    auto it_f32 = restored.find(element::f32);
    ASSERT_NE(it_f32, restored.end());
    ASSERT_EQ(it_f32->second.size(), 2);
    ASSERT_TRUE(it_f32->second.count(element::bf16));
    ASSERT_TRUE(it_f32->second.count(element::f16));
}

TEST(DisablePrecisionConversionAPITest, adapter_empty_roundtrip) {
    // Empty map roundtrip
    DisabledPrecisionMap original;
    AttributeAdapter<DisabledPrecisionMap> adapter(original);
    const std::string& serialized = adapter.get();
    ASSERT_TRUE(serialized.empty());

    DisabledPrecisionMap restored;
    AttributeAdapter<DisabledPrecisionMap> deserializing_adapter(restored);
    deserializing_adapter.set(serialized);
    ASSERT_TRUE(restored.empty());
}

namespace {
const DisabledPrecisionMap& disabled_conversions_of(const std::shared_ptr<Node>& node) {
    return node->get_rt_info()
        .at(DisablePrecisionConversion::get_type_info_static())
        .as<DisablePrecisionConversion>()
        .m_disabled_precisions;
}
}  // namespace

TEST(DisablePrecisionConversionAPITest, copy_disabled_conversion_copies_the_explicit_entry_only) {
    auto data_1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 10});
    auto data_2 = std::make_shared<op::v0::Parameter>(element::f32, Shape{10, 1});
    auto marked = std::make_shared<op::v0::MatMul>(data_1, data_2);
    auto unmarked = std::make_shared<op::v0::MatMul>(data_1, data_2);
    auto target_1 = std::make_shared<op::v0::MatMul>(data_1, data_2);
    auto target_2 = std::make_shared<op::v0::MatMul>(data_1, data_2);
    disable_conversion(marked, element::f32, element::f16);
    disable_conversion(marked, element::f16);
    disable_conversion(marked, element::f32, element::bf16);
    disable_conversion(target_1, element::f32, element::i8);

    copy_disabled_conversion({unmarked, marked}, {target_1, target_2}, element::f32, element::f16);

    // the (f32, f16) entry is added to the targets, next to their own entries
    const DisabledPrecisionMap expected_1{{element::f32, {element::f16, element::i8}}};
    const DisabledPrecisionMap expected_2{{element::f32, {element::f16}}};
    ASSERT_EQ(disabled_conversions_of(target_1), expected_1);
    ASSERT_EQ(disabled_conversions_of(target_2), expected_2);
    // the sources are left unchanged
    ASSERT_FALSE(is_conversion_disabled(unmarked, element::f32, element::f16));
}

TEST(DisablePrecisionConversionAPITest, copy_disabled_conversion_ignores_the_other_forms) {
    auto data_1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 10});
    auto data_2 = std::make_shared<op::v0::Parameter>(element::f32, Shape{10, 1});
    auto two_arg = std::make_shared<op::v0::MatMul>(data_1, data_2);
    auto any_to_any = std::make_shared<op::v0::MatMul>(data_1, data_2);
    auto f32_to_any = std::make_shared<op::v0::MatMul>(data_1, data_2);
    auto f32_to_bf16 = std::make_shared<op::v0::MatMul>(data_1, data_2);
    auto target = std::make_shared<op::v0::MatMul>(data_1, data_2);
    disable_conversion(two_arg, element::f16);
    disable_conversion(any_to_any, element::dynamic);
    disable_conversion(f32_to_any, element::f32, element::dynamic);
    disable_conversion(f32_to_bf16, element::f32, element::bf16);

    // the 2-arg mark (and the other entries that also disable (f32, f16)) are not copied
    copy_disabled_conversion({two_arg, any_to_any, f32_to_any, f32_to_bf16}, {target}, element::f32, element::f16);

    ASSERT_EQ(target->get_rt_info().count(DisablePrecisionConversion::get_type_info_static()), 0);
}

}  // namespace ov::test