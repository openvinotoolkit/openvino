// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/compiler_schedules_pack_info_section.hpp"

#include <cinttypes>
#include <unordered_set>

#include "hsm_format/cre.hpp"
#include "openvino/util/memory.hpp"

namespace {

using namespace intel_npu;

const auto ELF_MAIN_SCHEDULE_TYPE = std::make_shared<SectionType>(SectionTypeCode::ELF_MAIN_SCHEDULE);
const auto ELF_INIT_SCHEDULES_TYPE = std::make_shared<SectionType>(SectionTypeCode::ELF_INIT_SCHEDULES);
const auto DYNAMIC_SCHEDULE_TYPE = std::make_shared<SectionType>(SectionTypeCode::DYNAMIC_SCHEDULE);

// Priority queue size + main to inits size. Both 0 in this corner case.
constexpr size_t MINIMUM_SECTION_SIZE = 2 * sizeof(uint16_t);

}  // namespace

namespace intel_npu {

CompilerSchedulesPackInfoSection::CompilerSchedulesPackInfoSection(
    std::vector<SectionID> priority_queue,
    std::map<SectionID, std::set<SectionID>> main_to_inits)
    : ISection(SectionTypeCode::COMPILER_SCHEDULES_PACK_INFO),
      m_priority_queue(std::move(priority_queue)),
      m_main_to_inits(std::move(main_to_inits)),
      m_logger("CompilerSchedulesPackInfoSection", Logger::global().level()) {
    m_logger.trace("Section created");
}

std::vector<std::shared_ptr<CREToken>> CompilerSchedulesPackInfoSection::get_cre_tokens(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const {
    std::vector<std::shared_ptr<CREToken>> subexpression;

    for (auto priority_queue_it = m_priority_queue.begin(); priority_queue_it != m_priority_queue.end();
         ++priority_queue_it) {
        OPENVINO_ASSERT(all_registered_sections.contains(*priority_queue_it));

        switch (all_registered_sections.at(*priority_queue_it)->get_type().get_code()) {
        case SectionTypeCode::ELF_MAIN_SCHEDULE: {
            subexpression.push_back(ELF_MAIN_SCHEDULE_TYPE);
            subexpression.push_back(std::make_shared<SectionID>(*priority_queue_it));

            if (!m_main_to_inits.contains(*priority_queue_it)) {
                break;
            }

            for (const SectionID& init_schedule_section_id : m_main_to_inits.at(*priority_queue_it)) {
                OPENVINO_ASSERT(all_registered_sections.contains(init_schedule_section_id));
                OPENVINO_ASSERT(all_registered_sections.at(init_schedule_section_id)->get_type() ==
                                *ELF_INIT_SCHEDULES_TYPE);

                subexpression.push_back(CRE::AND_PTR);
                subexpression.push_back(ELF_INIT_SCHEDULES_TYPE);
                subexpression.push_back(std::make_shared<SectionID>(init_schedule_section_id));
            }
            break;
        }
        case SectionTypeCode::DYNAMIC_SCHEDULE: {
            subexpression.push_back(DYNAMIC_SCHEDULE_TYPE);
            subexpression.push_back(std::make_shared<SectionID>(*priority_queue_it));
            break;
        }
        default:
            OPENVINO_THROW("Found an ID within the compiler schedules priority queue that does not correspond to a "
                           "compiler schedule");
        }

        if (priority_queue_it != m_priority_queue.end() - 1) {
            subexpression.push_back(CRE::OR_PTR);
        }
    }

    if (m_priority_queue.size() > 1) {
        // Avoid adding the current section within the CRE unless necessary. This should facilitate compatibility
        subexpression.push_back(CRE::AND_PTR);
        OPENVINO_ASSERT(get_id().has_value());
        return {std::make_shared<SectionType>(get_type()), std::make_shared<SectionID>(get_id().value())};
    }

    return subexpression;
}

void CompilerSchedulesPackInfoSection::encode(const ov::runtime::hsm::SectionSink& sink) const {
    OPENVINO_ASSERT(m_priority_queue.size() <= std::numeric_limits<uint16_t>::max(),
                    "Too many schedules registered in the priority queue");
    const uint16_t priority_queue_size = m_priority_queue.size();
    sink(ov::util::as_memory_view(priority_queue_size));

    for (const auto& section_id : m_priority_queue) {
        const uint16_t section_id_value = section_id.get_value();
        sink(ov::util::as_memory_view(section_id_value));
    }

    OPENVINO_ASSERT(m_main_to_inits.size() <= std::numeric_limits<uint16_t>::max(),
                    "Too many schedules registered within the main-to-inits schedules mapping");
    const uint16_t main_to_inits_size = m_main_to_inits.size();
    sink(ov::util::as_memory_view(main_to_inits_size));

    for (const auto& [main_section_id, inits_section_ids] : m_main_to_inits) {
        const uint16_t main_section_id_value = main_section_id.get_value();
        sink(ov::util::as_memory_view(main_section_id_value));

        OPENVINO_ASSERT(inits_section_ids.size() <= std::numeric_limits<uint16_t>::max(),
                        "Too many init schedules associated to a single main schedule");
        const uint16_t inits_section_ids_size = inits_section_ids.size();
        sink(ov::util::as_memory_view(inits_section_ids_size));

        for (const auto& init_section_id : inits_section_ids) {
            const uint16_t init_section_id_value = init_section_id.get_value();
            sink(ov::util::as_memory_view(init_section_id_value));
        }
    }
}

std::optional<std::shared_ptr<ISection>> CompilerSchedulesPackInfoSection::decode(
    const ov::runtime::hsm::Section& section) {
    Logger logger("CompilerSchedulesPackInfoSection", Logger::global().level());

    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::COMPILER_SCHEDULES_PACK_INFO),
                    "Logic error: the decoder received a section of the wrong type");
    if (section.tag().is_inline()) {
        logger.error("Malformed section tag: the received tag has inline type instead of pointer");
        return std::nullopt;
    }

    const size_t section_length = section.size();
    if (section_length < MINIMUM_SECTION_SIZE) {
        // TODO why error?
        logger.error("The given section is too short");
        return std::nullopt;
    }

    size_t offset = 0;
    uint16_t priority_queue_size, main_to_inits_size, section_id_value;
    if (!section.read(offset, sizeof(priority_queue_size), &priority_queue_size)) {
        return std::nullopt;
    }
    offset += sizeof(priority_queue_size);
    if (priority_queue_size * sizeof(section_id_value) > section_length - offset - sizeof(main_to_inits_size)) {
        logger.error("The size of the priority queue exceeds the remaining section size");
        return std::nullopt;
    }

    std::unordered_set<uint16_t> main_ids_in_queue;
    std::vector<SectionID> priority_queue;
    priority_queue.reserve(priority_queue_size);

    while (priority_queue_size--) {
        if (!section.read(offset, sizeof(section_id_value), &section_id_value)) {
            return std::nullopt;
        }
        if (main_ids_in_queue.contains(section_id_value)) {
            logger.error("Duplicate main schedule ID found within the priority queue");
            return std::nullopt;
        }

        main_ids_in_queue.emplace(section_id_value);
        priority_queue.push_back(section_id_value);
        offset += sizeof(section_id_value);
    }

    if (!section.read(offset, sizeof(main_to_inits_size), &main_to_inits_size)) {
        return std::nullopt;
    }
    offset += sizeof(main_to_inits_size);
    // Every entry should have at least one main schedule ID and a size (the number of init schedules). Thus 2 *
    // sizeof(uint16_t)
    if (main_to_inits_size * (2 * sizeof(uint16_t)) > section_length - offset) {
        logger.error("The size of the main to inits schedules mapping exceeds the remaining section size");
        return std::nullopt;
    }

    std::map<SectionID, std::set<SectionID>> main_to_inits;

    while (main_to_inits_size--) {
        uint16_t main_section_id_value, inits_section_ids_size;
        std::set<SectionID> inits_section_ids;

        if (!section.read(offset, sizeof(main_section_id_value), &main_section_id_value)) {
            return std::nullopt;
        }
        if (main_to_inits.contains(main_section_id_value)) {
            logger.error("Duplicate main schedule section ID found within the main-to-inits mapping");
            return std::nullopt;
        }
        if (!main_ids_in_queue.contains(main_section_id_value)) {
            logger.error("Found a main schedule section ID that is not found within the priority queue");
            return std::nullopt;
        }

        offset += sizeof(main_section_id_value);
        if (!section.read(offset, sizeof(inits_section_ids_size), &inits_section_ids_size)) {
            return std::nullopt;
        }
        offset += sizeof(inits_section_ids_size);
        if (inits_section_ids_size * sizeof(section_id_value) > section_length - offset) {
            logger.error("The number of init schedules IDs exceeds the remaining section size");
            return std::nullopt;
        }

        while (inits_section_ids_size--) {
            if (!section.read(offset, sizeof(section_id_value), &section_id_value)) {
                return std::nullopt;
            }
            if (inits_section_ids.contains(section_id_value)) {
                logger.error("The same init schedules section ID was used more than once for a single main schedule");
                return std::nullopt;
            }
            if (main_ids_in_queue.contains(section_id_value)) {
                logger.error("The ID %" PRIu16 "was used as both main and init schedule ID", section_id_value);
                return std::nullopt;
            }

            offset += sizeof(section_id_value);
            inits_section_ids.emplace(section_id_value);
        }

        main_to_inits.emplace(main_section_id_value, std::move(inits_section_ids));
    }

    if (offset != section_length) {
        logger.error("The section was not parsed until its end");
        return std::nullopt;
    }

    return std::make_shared<CompilerSchedulesPackInfoSection>(std::move(priority_queue), std::move(main_to_inits));
}

}  // namespace intel_npu
