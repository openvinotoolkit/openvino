// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/schedule_variants.hpp"

#include <gtest/gtest.h>

#include <unordered_set>

#include "common_test_utils/test_assertions.hpp"
#include "hsm_format/compiler_schedules_sections.hpp"
#include "hsm_format/hsm_sections_registry.hpp"
#include "hsm_format/runtime_requirements.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "openvino/util/memory.hpp"
#include "utils.hpp"

using namespace intel_npu;
using testing::_;

namespace {

static_assert(
    std::is_convertible_v<decltype(&ScheduleVariantsSection::decode),
                          ov::runtime::hsm::SectionDecoder<std::optional<std::shared_ptr<ISection>>>>,
    "ScheduleVariantsSection::decode must be convertible to SectionDecoder<std::optional<std::shared_ptr<ISection>>>");

const ScheduleVariant WEIGHTLESS_VARIANT_A{SectionID(1), SectionID(0)};
const ScheduleVariant WEIGHTLESS_VARIANT_B{SectionID(3), SectionID(2)};
const ScheduleVariant WEIGHTLESS_VARIANT_C{SectionID(5), SectionID(4)};
const ScheduleVariant WEIGHTFUL_VARIANT_A{SectionID(1), std::nullopt};
const ScheduleVariant WEIGHTFUL_VARIANT_B{SectionID(2), std::nullopt};
const SectionID VARIANTS_SECTION_ID(9);

std::shared_ptr<ELFMainScheduleSection> create_main_schedule_section() {
    return std::make_shared<ELFMainScheduleSection>(ov::Tensor(ov::element::Type_t::u8, ov::Shape({4})));
}

std::shared_ptr<ELFInitSchedulesSection> create_init_schedules_section() {
    return std::make_shared<ELFInitSchedulesSection>(
        std::vector<ov::Tensor>{ov::Tensor(ov::element::Type_t::u8, ov::Shape({4}))});
}

/**
 * @brief Registers the sections of the given variants under their IDs, then the schedule variants section, the way a
 * parsed blob would.
 * @param missing_sections Sections of the variants that are not registered, e.g. evaluated as unsupported.
 */
HSMSectionsRegistry create_registry(const std::vector<ScheduleVariant>& variants,
                                    const std::unordered_set<SectionID>& missing_sections = {}) {
    HSMSectionsRegistry registry;
    for (const ScheduleVariant& variant : variants) {
        if (variant.init_schedules_id.has_value() && !missing_sections.contains(variant.init_schedules_id.value())) {
            registry.register_section(create_init_schedules_section(), variant.init_schedules_id);
        }
        if (!missing_sections.contains(variant.main_schedule_id)) {
            registry.register_section(create_main_schedule_section(), variant.main_schedule_id);
        }
    }
    registry.register_section(std::make_shared<ScheduleVariantsSection>(variants), VARIANTS_SECTION_ID);
    return registry;
}

RuntimeRequirementsEvaluationResult create_evaluation_result(
    const std::unordered_map<SectionID, ov::CompatibilityCheck>& instance_evaluations) {
    return {ov::CompatibilityCheck::SUPPORTED, {}, instance_evaluations};
}

/**
 * @brief Decodes the given payload as a schedule variants section.
 */
std::optional<std::shared_ptr<ISection>> decode(const std::string& payload, const bool is_inline = false) {
    ov::runtime::hsm::ManifestEntry manifest_entry =
        create_manifest_entry_of_type(SectionTypeCode::SCHEDULE_VARIANTS, is_inline);
    manifest_entry.size = payload.size();
    const ov::runtime::hsm::Section section(manifest_entry, ov::util::as_memory_view(payload));
    return ScheduleVariantsSection::decode(section);
}

std::string encode(const std::vector<ScheduleVariant>& variants) {
    std::ostringstream stream;
    ScheduleVariantsSection(variants).encode(create_generic_section_sink(stream));
    return stream.str();
}

std::string serialize(const std::vector<uint16_t>& values) {
    return std::string(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(uint16_t));
}

}  // namespace

using ScheduleVariantsTest = ::testing::Test;

TEST_F(ScheduleVariantsTest, SectionProperties) {
    const ScheduleVariantsSection section({WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B});
    ASSERT_EQ(section.get_type(), SectionType(SectionTypeCode::SCHEDULE_VARIANTS));
    ASSERT_FALSE(section.is_inline());
    ASSERT_EQ(section.get_variants(), (std::vector<ScheduleVariant>{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B}));
    ASSERT_TRUE(section.has_main_schedule(WEIGHTLESS_VARIANT_B.main_schedule_id));
    ASSERT_FALSE(section.has_main_schedule(WEIGHTLESS_VARIANT_B.init_schedules_id.value()));
}

/**
 * @brief The variants are related by an "OR" of their main schedules, in order of preference.
 */
TEST_F(ScheduleVariantsTest, CRETokens) {
    const ScheduleVariantsSection weightless_section({WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B});
    ASSERT_TRUE(CRE(weightless_section.get_cre_tokens({})) ==
                CRE::from_string("OPEN.ELF_MAIN_SCHEDULE_1.OR.ELF_MAIN_SCHEDULE_3.CLOSE"));

    const ScheduleVariantsSection weightful_section({WEIGHTFUL_VARIANT_B, WEIGHTFUL_VARIANT_A});
    ASSERT_TRUE(CRE(weightful_section.get_cre_tokens({})) ==
                CRE::from_string("OPEN.ELF_MAIN_SCHEDULE_2.OR.ELF_MAIN_SCHEDULE_1.CLOSE"));

    ASSERT_TRUE(ScheduleVariantsSection(std::vector<ScheduleVariant>{}).get_cre_tokens({}).empty());
}

/**
 * @brief The main schedules of the variants leave their requirements to the schedule variants section. The init
 * schedules keep the base behavior.
 */
TEST_F(ScheduleVariantsTest, RegistryRuntimeRequirements) {
    const HSMSectionsRegistry weightless_registry = create_registry({WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B});
    const auto weightless_requirements = std::dynamic_pointer_cast<RuntimeRequirementsSection>(
        weightless_registry.build_runtime_requirements_section());
    ASSERT_TRUE(weightless_requirements);
    ASSERT_TRUE(weightless_requirements->get_runtime_requirements().get_cre() ==
                CRE::from_string("ELF_INIT_SCHEDULES.AND.OPEN.OPEN.ELF_MAIN_SCHEDULE_1.OR.ELF_MAIN_SCHEDULE_3."
                                 "CLOSE.CLOSE"));

    const HSMSectionsRegistry weightful_registry = create_registry({WEIGHTFUL_VARIANT_A, WEIGHTFUL_VARIANT_B});
    const auto weightful_requirements = std::dynamic_pointer_cast<RuntimeRequirementsSection>(
        weightful_registry.build_runtime_requirements_section());
    ASSERT_TRUE(weightful_requirements);
    ASSERT_TRUE(weightful_requirements->get_runtime_requirements().get_cre() ==
                CRE::from_string("OPEN.ELF_MAIN_SCHEDULE_1.OR.ELF_MAIN_SCHEDULE_2.CLOSE"));
}

TEST_F(ScheduleVariantsTest, EncodeDecode) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_B, WEIGHTFUL_VARIANT_A, WEIGHTLESS_VARIANT_C};
    const std::string payload = encode(variants);
    ASSERT_EQ(payload, serialize({3, 3, 1, 2, 1, 0, 0, 5, 1, 4}));

    const std::optional<std::shared_ptr<ISection>> decoded = decode(payload);
    ASSERT_TRUE(decoded.has_value());
    const auto decoded_section = std::dynamic_pointer_cast<ScheduleVariantsSection>(decoded.value());
    ASSERT_TRUE(decoded_section);
    ASSERT_EQ(decoded_section->get_variants(), variants);
}

TEST_F(ScheduleVariantsTest, DecodeMalformed) {
    // Inline tag
    ASSERT_FALSE(decode(serialize({1, 1, 0, 0}), true).has_value());
    // Too short
    ASSERT_FALSE(decode(std::string(1, 0)).has_value());
    // The size does not match the number of variants
    ASSERT_FALSE(decode(serialize({2, 1, 0, 0})).has_value());
    ASSERT_FALSE(decode(serialize({1, 1, 0, 0, 0})).has_value());
    // Invalid init schedules flag
    ASSERT_FALSE(decode(serialize({1, 1, 2, 0})).has_value());
    // The same main schedule in two variants
    ASSERT_FALSE(decode(serialize({2, 1, 0, 0, 1, 1, 2})).has_value());
}

TEST_F(ScheduleVariantsTest, FindSection) {
    ASSERT_EQ(find_schedule_variants_section(HSMSectionsRegistry()), nullptr);

    const HSMSectionsRegistry registry = create_registry({WEIGHTFUL_VARIANT_A, WEIGHTFUL_VARIANT_B});
    const std::shared_ptr<ScheduleVariantsSection> section = find_schedule_variants_section(registry);
    ASSERT_NE(section, nullptr);
    ASSERT_EQ(section->get_id(), VARIANTS_SECTION_ID);
}

TEST_F(ScheduleVariantsTest, DropNothingIfComplete) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    HSMSectionsRegistry registry = create_registry(variants);

    ASSERT_EQ(drop_incomplete_schedule_variants(registry), variants);
    ASSERT_EQ(registry.count_sections_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE), 2);
    ASSERT_EQ(registry.count_sections_of_type(SectionTypeCode::ELF_INIT_SCHEDULES), 2);
    ASSERT_EQ(find_schedule_variants_section(registry)->get_variants(), variants);
}

TEST_F(ScheduleVariantsTest, DropNothingWithoutVariantsSection) {
    HSMSectionsRegistry registry;
    registry.register_section(create_main_schedule_section());

    ASSERT_TRUE(drop_incomplete_schedule_variants(registry).empty());
    ASSERT_EQ(registry.count_sections_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE), 1);
}

/**
 * @brief A variant whose main schedule is missing (e.g. evaluated as unsupported) is dropped along with its init
 * schedules. With a single variant left, the schedule variants section is dropped too.
 */
TEST_F(ScheduleVariantsTest, DropVariantWithoutMainSchedule) {
    HSMSectionsRegistry registry =
        create_registry({WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B}, {WEIGHTLESS_VARIANT_A.main_schedule_id});

    ASSERT_EQ(drop_incomplete_schedule_variants(registry), std::vector<ScheduleVariant>{WEIGHTLESS_VARIANT_B});
    ASSERT_EQ(registry.retrieve_section(WEIGHTLESS_VARIANT_A.init_schedules_id.value()), nullptr);
    ASSERT_NE(registry.retrieve_section(WEIGHTLESS_VARIANT_B.main_schedule_id), nullptr);
    ASSERT_NE(registry.retrieve_section(WEIGHTLESS_VARIANT_B.init_schedules_id.value()), nullptr);
    ASSERT_EQ(find_schedule_variants_section(registry), nullptr);
}

/**
 * @brief A variant whose init schedules are missing (e.g. they could not be decoded) is dropped along with its main
 * schedule. The remaining variants keep being linked.
 */
TEST_F(ScheduleVariantsTest, DropVariantWithoutInitSchedules) {
    HSMSectionsRegistry registry =
        create_registry({WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B, WEIGHTLESS_VARIANT_C},
                        {WEIGHTLESS_VARIANT_B.init_schedules_id.value()});

    const std::vector<ScheduleVariant> expected{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_C};
    ASSERT_EQ(drop_incomplete_schedule_variants(registry), expected);
    ASSERT_EQ(registry.retrieve_section(WEIGHTLESS_VARIANT_B.main_schedule_id), nullptr);
    ASSERT_EQ(registry.count_sections_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE), 2);
    ASSERT_EQ(registry.count_sections_of_type(SectionTypeCode::ELF_INIT_SCHEDULES), 2);
    ASSERT_EQ(find_schedule_variants_section(registry)->get_variants(), expected);
}

TEST_F(ScheduleVariantsTest, DropAllVariants) {
    HSMSectionsRegistry registry =
        create_registry({WEIGHTFUL_VARIANT_A, WEIGHTFUL_VARIANT_B},
                        {WEIGHTFUL_VARIANT_A.main_schedule_id, WEIGHTFUL_VARIANT_B.main_schedule_id});

    ASSERT_TRUE(drop_incomplete_schedule_variants(registry).empty());
    ASSERT_FALSE(registry.has_section_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE));
    ASSERT_EQ(find_schedule_variants_section(registry), nullptr);
}

TEST_F(ScheduleVariantsTest, PickSupportedVariant) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    ASSERT_EQ(pick_schedule_variant(variants,
                                    create_evaluation_result({{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                               ov::CompatibilityCheck::NOT_APPLICABLE},
                                                              {WEIGHTLESS_VARIANT_B.main_schedule_id,
                                                               ov::CompatibilityCheck::SUPPORTED}})),
              size_t{1});
    ASSERT_EQ(pick_schedule_variant(variants,
                                    create_evaluation_result({{WEIGHTLESS_VARIANT_A.main_schedule_id,
                                                               ov::CompatibilityCheck::SUPPORTED}})),
              size_t{0});
}

TEST_F(ScheduleVariantsTest, PickPreferredVariantIfNoneSupported) {
    const std::vector<ScheduleVariant> variants{WEIGHTLESS_VARIANT_A, WEIGHTLESS_VARIANT_B};
    ASSERT_EQ(pick_schedule_variant(variants, std::nullopt), size_t{0});
    ASSERT_EQ(pick_schedule_variant(variants, create_evaluation_result({})), size_t{0});
    ASSERT_EQ(pick_schedule_variant(variants,
                                    create_evaluation_result({{WEIGHTLESS_VARIANT_B.main_schedule_id,
                                                               ov::CompatibilityCheck::NOT_APPLICABLE}})),
              size_t{0});
}

TEST_F(ScheduleVariantsTest, PickNoVariant) {
    OV_EXPECT_THROW(pick_schedule_variant({}, std::nullopt), ov::Exception, _);
}
