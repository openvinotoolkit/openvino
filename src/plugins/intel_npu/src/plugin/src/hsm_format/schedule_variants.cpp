// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/schedule_variants.hpp"

#include <algorithm>
#include <limits>
#include <unordered_set>

#include "hsm_format/compiler_schedules_sections.hpp"

namespace {

using namespace intel_npu;

/**
 * @brief How a schedule variant is written: 16 bit unsigned integers, see @ref ScheduleVariantsSection::encode.
 */
struct SerializedScheduleVariant {
    uint16_t main_schedule_id;
    uint16_t has_init_schedules;
    uint16_t init_schedules_id;
};
static_assert(sizeof(SerializedScheduleVariant) == 3 * sizeof(uint16_t));

using NumberOfVariants = uint16_t;

std::string debug_name_of(const SectionTypeCode type, const SectionID& id) {
    return section_type_and_id_to_string(type, id);
}

}  // namespace

namespace intel_npu {

ScheduleVariantsSection::ScheduleVariantsSection(std::vector<ScheduleVariant> variants)
    : ISection(SectionTypeCode::SCHEDULE_VARIANTS),
      m_variants(std::move(variants)),
      m_logger("ScheduleVariantsSection", Logger::global().level()) {}

const std::vector<ScheduleVariant>& ScheduleVariantsSection::get_variants() const {
    return m_variants;
}

void ScheduleVariantsSection::set_variants(std::vector<ScheduleVariant> variants) {
    m_variants = std::move(variants);
}

bool ScheduleVariantsSection::has_main_schedule(const SectionID& id) const {
    return std::any_of(m_variants.begin(), m_variants.end(), [&id](const ScheduleVariant& variant) {
        return variant.main_schedule_id == id;
    });
}

std::vector<std::shared_ptr<CREToken>> ScheduleVariantsSection::get_cre_tokens(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& /*all_registered_sections*/) const {
    if (m_variants.empty()) {
        return {};
    }

    // Enclosed in brackets, so that the subexpression keeps its meaning regardless of the ones it gets tied to
    std::vector<std::shared_ptr<CREToken>> subexpression{CRE::OPEN_PTR};
    for (size_t index = 0; index < m_variants.size(); ++index) {
        if (index > 0) {
            subexpression.push_back(CRE::OR_PTR);
        }
        subexpression.push_back(std::make_shared<SectionType>(SectionTypeCode::ELF_MAIN_SCHEDULE));
        subexpression.push_back(std::make_shared<SectionID>(m_variants.at(index).main_schedule_id));
    }
    subexpression.push_back(CRE::CLOSE_PTR);

    m_logger.debug("Returned the %zu schedule variants for CRE registration", m_variants.size());
    return subexpression;
}

void ScheduleVariantsSection::encode(const ov::runtime::hsm::SectionSink& sink) const {
    OPENVINO_ASSERT(m_variants.size() <= std::numeric_limits<NumberOfVariants>::max(), "Too many schedule variants");
    const auto number_of_variants = static_cast<NumberOfVariants>(m_variants.size());
    m_logger.debug("Writing %u schedule variants", number_of_variants);

    std::vector<SerializedScheduleVariant> serialized_variants;
    serialized_variants.reserve(m_variants.size());
    for (const ScheduleVariant& variant : m_variants) {
        serialized_variants.push_back(
            {variant.main_schedule_id.get_value(),
             static_cast<uint16_t>(variant.init_schedules_id.has_value() ? 1 : 0),
             variant.init_schedules_id.has_value() ? variant.init_schedules_id->get_value() : uint16_t{0}});
    }

    sink({reinterpret_cast<const std::byte*>(&number_of_variants), sizeof(number_of_variants)});
    sink({reinterpret_cast<const std::byte*>(serialized_variants.data()),
          serialized_variants.size() * sizeof(SerializedScheduleVariant)});
}

std::optional<std::shared_ptr<ISection>> ScheduleVariantsSection::decode(const ov::runtime::hsm::Section& section) {
    const Logger logger("ScheduleVariantsSection", Logger::global().level());
    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::SCHEDULE_VARIANTS),
                    "Logic error: the decoder received a section of the wrong type");
    if (section.tag().is_inline()) {
        logger.warning("Malformed section tag: the received tag has inline type instead of pointer");
        return std::nullopt;
    }

    NumberOfVariants number_of_variants;
    if (section.size() < sizeof(number_of_variants) ||
        !section.read(0, sizeof(number_of_variants), &number_of_variants)) {
        logger.warning("Failed to read the number of schedule variants");
        return std::nullopt;
    }
    if (section.size() != sizeof(number_of_variants) + number_of_variants * sizeof(SerializedScheduleVariant)) {
        logger.warning("Malformed payload: the size of the section does not match its %u schedule variants",
                       number_of_variants);
        return std::nullopt;
    }

    std::vector<SerializedScheduleVariant> serialized_variants(number_of_variants);
    if (number_of_variants > 0 && !section.read(sizeof(number_of_variants),
                                                serialized_variants.size() * sizeof(SerializedScheduleVariant),
                                                serialized_variants.data())) {
        return std::nullopt;
    }

    std::vector<ScheduleVariant> variants;
    variants.reserve(serialized_variants.size());
    std::unordered_set<uint16_t> main_schedule_ids;
    for (const SerializedScheduleVariant& serialized_variant : serialized_variants) {
        if (serialized_variant.has_init_schedules > 1) {
            logger.warning("Malformed payload: invalid init schedules flag %u", serialized_variant.has_init_schedules);
            return std::nullopt;
        }
        if (!main_schedule_ids.insert(serialized_variant.main_schedule_id).second) {
            logger.warning("Malformed payload: the main schedule %u belongs to several schedule variants",
                           serialized_variant.main_schedule_id);
            return std::nullopt;
        }

        variants.push_back({SectionID(serialized_variant.main_schedule_id),
                            serialized_variant.has_init_schedules
                                ? std::make_optional(SectionID(serialized_variant.init_schedules_id))
                                : std::nullopt});
    }
    logger.debug("Read %zu schedule variants", variants.size());

    return std::make_shared<ScheduleVariantsSection>(std::move(variants));
}

void register_schedule_variants(HSMSectionsRegistry& registry, const std::vector<std::shared_ptr<IGraph>>& graphs) {
    OPENVINO_ASSERT(graphs.size() > 1, "At least two graphs are required to register schedule variants");

    std::vector<ScheduleVariant> variants;
    variants.reserve(graphs.size());
    for (const std::shared_ptr<IGraph>& graph : graphs) {
        OPENVINO_ASSERT(graph, "Cannot register the schedules of a null graph");
        std::optional<SectionID> init_schedules_id;
        switch (graph->get_kind()) {
        case GraphKind::Weightless:
            init_schedules_id = registry.register_section(std::make_shared<ELFInitSchedulesSection>(graph));
            [[fallthrough]];
        case GraphKind::Weightful:
            variants.push_back(
                {registry.register_section(std::make_shared<ELFMainScheduleSection>(graph)), init_schedules_id});
            break;
        default:
            OPENVINO_THROW("Only the schedules of weightful and weightless graphs can be registered as variants");
        }
    }

    registry.register_section(std::make_shared<ScheduleVariantsSection>(std::move(variants)));
}

std::shared_ptr<ScheduleVariantsSection> find_schedule_variants_section(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& sections) {
    std::shared_ptr<ScheduleVariantsSection> result;
    for (const auto& [section_id, section] : sections) {
        if (section->get_type() != SectionTypeCode::SCHEDULE_VARIANTS) {
            continue;
        }
        OPENVINO_ASSERT(result == nullptr, "Found several schedule variants sections");
        result = std::dynamic_pointer_cast<ScheduleVariantsSection>(section);
        OPENVINO_ASSERT(result, "Unexpected class for a schedule variants section");
    }
    return result;
}

std::shared_ptr<ScheduleVariantsSection> find_schedule_variants_section(const HSMSectionsRegistry& registry) {
    const std::shared_ptr<ISection> section =
        registry.retrieve_unique_section_of_type(SectionTypeCode::SCHEDULE_VARIANTS);
    if (section == nullptr) {
        return nullptr;
    }
    auto result = std::dynamic_pointer_cast<ScheduleVariantsSection>(section);
    OPENVINO_ASSERT(result, "Unexpected class for a schedule variants section");
    return result;
}

std::vector<ScheduleVariant> drop_incomplete_schedule_variants(HSMSectionsRegistry& registry) {
    const std::shared_ptr<ScheduleVariantsSection> variants_section = find_schedule_variants_section(registry);
    if (variants_section == nullptr) {
        return {};
    }
    const Logger logger("ScheduleVariants", Logger::global().level());

    const auto is_registered = [&registry](const SectionTypeCode type, const SectionID& id) {
        const std::shared_ptr<ISection> section = registry.retrieve_section(id);
        return section != nullptr && section->get_type() == type;
    };

    std::vector<ScheduleVariant> complete_variants;
    std::vector<ScheduleVariant> incomplete_variants;
    for (const ScheduleVariant& variant : variants_section->get_variants()) {
        const bool has_init_schedules =
            !variant.init_schedules_id.has_value() ||
            is_registered(SectionTypeCode::ELF_INIT_SCHEDULES, variant.init_schedules_id.value());
        const bool is_complete =
            is_registered(SectionTypeCode::ELF_MAIN_SCHEDULE, variant.main_schedule_id) && has_init_schedules;
        (is_complete ? complete_variants : incomplete_variants).push_back(variant);
    }

    // The remaining sections of an incomplete variant are dropped, unless a complete variant uses them as well
    std::unordered_set<SectionID> used_section_ids;
    for (const ScheduleVariant& variant : complete_variants) {
        used_section_ids.insert(variant.main_schedule_id);
        if (variant.init_schedules_id.has_value()) {
            used_section_ids.insert(variant.init_schedules_id.value());
        }
    }
    const auto drop_section = [&](const SectionTypeCode type, const SectionID& id) {
        if (!used_section_ids.contains(id) && is_registered(type, id)) {
            logger.debug("Dropping section %s, which belongs to an incomplete schedule variant",
                         debug_name_of(type, id).c_str());
            registry.remove_section(id);
        }
    };
    for (const ScheduleVariant& variant : incomplete_variants) {
        logger.info("Dropping the schedule variant of %s: some of its sections are not supported by the device or "
                    "could not be read",
                    debug_name_of(SectionTypeCode::ELF_MAIN_SCHEDULE, variant.main_schedule_id).c_str());
        drop_section(SectionTypeCode::ELF_MAIN_SCHEDULE, variant.main_schedule_id);
        if (variant.init_schedules_id.has_value()) {
            drop_section(SectionTypeCode::ELF_INIT_SCHEDULES, variant.init_schedules_id.value());
        }
    }

    if (complete_variants.size() < 2) {
        // A single variant does not need to be linked to anything
        registry.remove_section(variants_section->get_id().value());
    } else {
        variants_section->set_variants(complete_variants);
    }

    return complete_variants;
}

size_t pick_schedule_variant(const std::vector<ScheduleVariant>& variants,
                             const std::optional<RuntimeRequirementsEvaluationResult>& evaluation_result) {
    OPENVINO_ASSERT(!variants.empty(), "No schedule variant to pick from");
    if (!evaluation_result.has_value()) {
        return 0;
    }

    for (size_t index = 0; index < variants.size(); ++index) {
        const auto evaluation = evaluation_result->instance_evaluations.find(variants.at(index).main_schedule_id);
        if (evaluation != evaluation_result->instance_evaluations.end() &&
            evaluation->second == ov::CompatibilityCheck::SUPPORTED) {
            return index;
        }
    }

    return 0;
}

}  // namespace intel_npu
