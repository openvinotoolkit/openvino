// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "hsm_format/cre.hpp"
#include "hsm_format/hsm_sections_registry.hpp"
#include "hsm_format/isection.hpp"
#include "intel_npu/common/igraph.hpp"
#include "intel_npu/utils/logger/logger.hpp"

namespace intel_npu {

/**
 * @brief The schedules of one variant of a compiled model: an ELF main schedule and, if the model is weightless, the
 * ELF init schedules that go with it.
 * @details A compiled model may hold several variants of its schedules, e.g. one per device variant (such as the tile
 * count) of the platform it was compiled for. Only one of them is needed to run the model. The variants are listed, in
 * order of preference, by a @ref ScheduleVariantsSection.
 */
struct ScheduleVariant {
    SectionID main_schedule_id;
    /**
     * @note Present only if the compiled model is weightless.
     */
    std::optional<SectionID> init_schedules_id;

    bool operator==(const ScheduleVariant& other) const = default;
};

/**
 * @brief Section linking the ELF main and init schedules of every schedule variant of a compiled model, in order of
 * preference: the first variant is preferred.
 * @details Registered only if the compiled model holds at least two schedule variants. The ELF main schedules of the
 * variants then leave their requirements to this section, which relates them as a disjunction:
 *
 * (ELF_MAIN_SCHEDULE_a OR ELF_MAIN_SCHEDULE_c OR ...)
 *
 * The compiled model is therefore supported if any of its variants is. Since the evaluation of an "OR" stops at its
 * first supported operand, the variant to import is the first one whose main schedule has been evaluated as supported.
 */
class ScheduleVariantsSection final : public ISection {
public:
    /**
     * @param variants The schedule variants, in order of preference.
     */
    explicit ScheduleVariantsSection(std::vector<ScheduleVariant> variants);

    /**
     * @return The schedule variants, in order of preference.
     */
    const std::vector<ScheduleVariant>& get_variants() const;

    /**
     * @brief Replaces the schedule variants, e.g. to drop the ones whose sections are missing from an imported model.
     */
    void set_variants(std::vector<ScheduleVariant> variants);

    /**
     * @return Whether one of the variants has the given section as its ELF main schedule.
     */
    bool has_main_schedule(const SectionID& id) const;

    /**
     * @return The subexpression relating the ELF main schedules of all variants, see @ref ScheduleVariantsSection.
     */
    std::vector<std::shared_ptr<CREToken>> get_cre_tokens(
        const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const override;

    /**
     * @brief Writes the variants using the following format:
     * <number of variants> (<main schedule ID> <has init schedules> <init schedules ID>) ...
     * @details All values are 16 bit unsigned integers. "has init schedules" is either 0 or 1. If 0, the init
     * schedules ID that follows is meaningless.
     */
    void encode(const ov::runtime::hsm::SectionSink& sink) const override;

    /**
     * @brief Reads the variants written by @ref encode.
     */
    static std::optional<std::shared_ptr<ISection>> decode(const ov::runtime::hsm::Section& section);

private:
    std::vector<ScheduleVariant> m_variants;

    Logger m_logger;
};

/**
 * @brief Registers the schedules of each graph as one schedule variant (the ELF init schedules section of weightless
 * graphs, followed by the ELF main schedule section), then the @ref ScheduleVariantsSection linking them.
 * @param graphs At least two weightful or weightless graphs, in order of preference: the first one is preferred.
 * @throws ov::Exception if fewer than two graphs are given, or if a graph is null or dynamic.
 */
void register_schedule_variants(HSMSectionsRegistry& registry, const std::vector<std::shared_ptr<IGraph>>& graphs);

/**
 * @return The schedule variants section found among the given sections, or nullptr if there is none.
 * @throws ov::Exception if there are several.
 */
std::shared_ptr<ScheduleVariantsSection> find_schedule_variants_section(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& sections);

/**
 * @return The schedule variants section of the registry, or nullptr if there is none.
 * @throws ov::Exception if there are several.
 */
std::shared_ptr<ScheduleVariantsSection> find_schedule_variants_section(const HSMSectionsRegistry& registry);

/**
 * @brief Removes from an imported compiled model the schedule variants it cannot run, so that they are not exported
 * again.
 * @details A variant cannot run if one of its sections is missing: it was evaluated as unsupported by the device, or it
 * could not be decoded. The remaining sections of such a variant are removed from the registry. If fewer than two
 * variants remain, the schedule variants section is removed as well, and the compiled model looks the same as if it
 * had been compiled with a single variant.
 * @return The variants that remain, in order of preference. Empty if the registry holds no schedule variants section.
 */
std::vector<ScheduleVariant> drop_incomplete_schedule_variants(HSMSectionsRegistry& registry);

/**
 * @brief Picks the schedule variant to import.
 * @details The preferred variant whose main schedule has been evaluated as supported is picked. If none has (e.g. the
 * runtime requirements could not be evaluated), the preferred variant is picked.
 * @param variants The variants of the compiled model, in order of preference. All of them are assumed to be complete,
 * see @ref drop_incomplete_schedule_variants.
 * @param evaluation_result The evaluation of the runtime requirements of the compiled model, if any.
 * @return The index of the variant to import.
 * @throws ov::Exception if no variant is given.
 */
size_t pick_schedule_variant(const std::vector<ScheduleVariant>& variants,
                             const std::optional<RuntimeRequirementsEvaluationResult>& evaluation_result);

}  // namespace intel_npu
