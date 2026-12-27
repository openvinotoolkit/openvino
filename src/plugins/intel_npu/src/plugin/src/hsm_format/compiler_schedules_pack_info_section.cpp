// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/compiler_schedules_pack_info_section.hpp"

#include "hsm_format/cre.hpp"

namespace {

using namespace intel_npu;

const auto ELF_MAIN_SCHEDULE_TYPE = std::make_shared<SectionType>(SectionTypeCode::ELF_MAIN_SCHEDULE);
const auto ELF_INIT_SCHEDULES_TYPE = std::make_shared<SectionType>(SectionTypeCode::ELF_INIT_SCHEDULES);
const auto DYNAMIC_SCHEDULE_TYPE = std::make_shared<SectionType>(SectionTypeCode::DYNAMIC_SCHEDULE);

}  // namespace

namespace intel_npu {

CompilerSchedulesPackInfoSection::CompilerSchedulesPackInfoSection(
    std::vector<SectionID> priority_queue,
    std::map<SectionID, std::vector<SectionID>> main_to_inits)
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
}

void CompilerSchedulesPackInfoSection::encode(const ov::runtime::hsm::SectionSink& sink) const {}

std::optional<std::shared_ptr<ISection>> CompilerSchedulesPackInfoSection::decode(
    const ov::runtime::hsm::Section& section) {}

}  // namespace intel_npu
