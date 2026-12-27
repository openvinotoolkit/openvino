// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/compiler_schedules_pack_info_section.hpp"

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
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const {}

void CompilerSchedulesPackInfoSection::encode(const ov::runtime::hsm::SectionSink& sink) const {}

std::optional<std::shared_ptr<ISection>> CompilerSchedulesPackInfoSection::decode(
    const ov::runtime::hsm::Section& section) {}

}  // namespace intel_npu
