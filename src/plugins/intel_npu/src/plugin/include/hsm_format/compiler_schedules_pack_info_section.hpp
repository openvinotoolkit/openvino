// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <vector>

#include "hsm_format/isection.hpp"
#include "intel_npu/utils/logger/logger.hpp"

namespace intel_npu {

class CompilerSchedulesPackInfoSection final : public ISection {
public:
    explicit CompilerSchedulesPackInfoSection(std::vector<SectionID> priority_queue,
                                              std::map<SectionID, SectionID> main_to_inits);

    std::vector<std::shared_ptr<CREToken>> get_cre_tokens(
        const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const override;

    void encode(const ov::runtime::hsm::SectionSink& sink) const override;

    static std::optional<std::shared_ptr<ISection>> decode(const ov::runtime::hsm::Section& section);

    std::vector<SectionID> get_priority_queue() const;

    std::map<SectionID, SectionID> get_main_to_inits() const;

private:
    std::vector<SectionID> m_priority_queue;
    std::map<SectionID, SectionID> m_main_to_inits;

    Logger m_logger;
};

}  // namespace intel_npu
