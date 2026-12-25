// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "constant_eviction.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "openvino/core/model.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/util/env_util.hpp"
#include "openvino/util/mmap_object.hpp"
#include "snippets/op/subgraph.hpp"

namespace ov::intel_cpu {

bool ConstantEvictionPlan::isEnabled() {
    return ov::util::getenv_string("OV_CPU_ENABLE_CONSTANT_EVICTION") == "1";
}

void ConstantEvictionPlan::registerMappings(const ov::Model& model) {
    for (const auto& op : model.get_ops()) {
        if (const auto* constant = ov::as_type<ov::op::v0::Constant>(op.get())) {
            if (constant->get_byte_size() && constant->get_data_ptr()) {
                addSource(*constant, reinterpret_cast<uintptr_t>(constant->get_data_ptr()));
            }
        } else if (const auto* subgraph = ov::as_type<ov::op::util::MultiSubGraphOp>(op.get())) {
            for (const auto& body : subgraph->get_functions()) {
                if (body) {
                    registerMappings(*body);
                }
            }
        }
    }
}

void ConstantEvictionPlan::init(const ov::Model& model) {
    struct Range {
        uintptr_t begin;
        uintptr_t end;
        std::shared_ptr<ov::op::v0::Constant> constant;
    };
    // Used to check for overlaps when choosing post-repack eviction candidates, not to track live ranges.
    std::vector<Range> ranges;
    AddressRanges snippetsBodyRanges;
    const auto page = static_cast<uintptr_t>(ov::util::get_system_page_size());
    bool hasNestedGraph = false;
    const auto addRange = [&](std::shared_ptr<ov::op::v0::Constant> constant, bool inBody, bool inNestedGraph) {
        if (!constant || !constant->get_byte_size() || !constant->get_data_ptr()) {
            return;
        }
        const auto begin = reinterpret_cast<uintptr_t>(constant->get_data_ptr());
        const auto end = begin + constant->get_byte_size();
        if (!hasNestedGraph) {
            addSource(*constant, begin);
        }
        if (inNestedGraph) {
            ranges.push_back({begin - begin % page, end + (page - end % page) % page, nullptr});
            return;
        }
        if (inBody) {
            snippetsBodyRanges.emplace_back(begin, end);
        }
        ranges.push_back({begin, end, inBody ? nullptr : std::move(constant)});
    };
    const auto collectRanges =
        [&](const auto& self, const ov::Model& current, bool inBody, bool inNestedGraph) -> void {
        for (const auto& op : current.get_ordered_ops()) {
            if (const auto subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
                const bool nestedGraph = inNestedGraph || !ov::is_type<ov::snippets::op::Subgraph>(op);
                hasNestedGraph |= nestedGraph;
                for (const auto& body : subgraph->get_functions()) {
                    if (body) {
                        self(self, *body, true, nestedGraph);
                    }
                }
            } else {
                addRange(ov::as_type_ptr<ov::op::v0::Constant>(op), inBody, inNestedGraph);
            }
        }
    };
    collectRanges(collectRanges, model, false, false);
    if (hasNestedGraph) {
        m_sources.clear();
    } else {
        coalesce(snippetsBodyRanges);
        m_snippetsBodyRanges = std::move(snippetsBodyRanges);
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& lhs, const Range& rhs) {
        return lhs.begin < rhs.begin;
    });
    uintptr_t precedingEnd = 0;
    // Post-repack eviction candidates are mapped constants with one consumer, no overlaps, and at least one page.
    for (size_t index = 0; index < ranges.size(); ++index) {
        const auto& range = ranges[index];
        const bool overlaps =
            precedingEnd > range.begin || (index + 1 < ranges.size() && ranges[index + 1].begin < range.end);
        precedingEnd = std::max(precedingEnd, range.end);
        if (range.constant && !overlaps && range.end - range.begin >= page &&
            range.constant->output(0).get_target_inputs().size() == 1 &&
            ov::wsh::Extension::get_constant_source_id(*range.constant) != ov::wsh::invalid_source_id) {
            m_postRepackEvictionCandidates.emplace(range.constant.get(), Candidate{range.constant});
        }
    }
}

void ConstantEvictionPlan::onInputReleased(const ov::op::v0::Constant& constant, const IMemory& memory) {
    const auto candidate = m_postRepackEvictionCandidates.find(&constant);
    if (candidate != m_postRepackEvictionCandidates.end() && memory.getData() == constant.get_data_ptr() &&
        memory.getSize() == constant.get_byte_size()) {
        ov::wsh::Extension::hint_evict(*candidate->second.constant);
        m_postRepackEvictionCandidates.erase(candidate);
    }
}

void ConstantEvictionPlan::deferInput(const ov::op::v0::Constant& constant, const IMemory& memory) {
    const auto candidate = m_postRepackEvictionCandidates.find(&constant);
    if (candidate != m_postRepackEvictionCandidates.end() && memory.getData() == constant.get_data_ptr() &&
        memory.getSize() == constant.get_byte_size()) {
        candidate->second.deferred = true;
    }
}

void ConstantEvictionPlan::finishInference() {
    for (auto candidate = m_postRepackEvictionCandidates.begin(); candidate != m_postRepackEvictionCandidates.end();) {
        if (std::exchange(candidate->second.deferred, false)) {
            ++candidate;
        } else {
            candidate = m_postRepackEvictionCandidates.erase(candidate);
        }
    }
}

bool ConstantEvictionPlan::done() const {
    return m_postRepackEvictionCandidates.empty() && m_sources.empty();
}

bool ConstantEvictionPlan::hasMappingsToSweep() const {
    return !m_sources.empty();
}

void ConstantEvictionPlan::coalesce(AddressRanges& ranges) {
    std::sort(ranges.begin(), ranges.end());
    coalesceSorted(ranges);
}

void ConstantEvictionPlan::evictUnread(AddressRanges live) {
    const auto liveSize = static_cast<std::ptrdiff_t>(live.size());
    live.insert(live.end(), m_snippetsBodyRanges.begin(), m_snippetsBodyRanges.end());
    std::inplace_merge(live.begin(), live.begin() + liveSize, live.end());
    coalesceSorted(live);
    // The ranges are disjoint, so their ends are sorted too and each source binary-searches its first range.
    for (const auto& entry : m_sources) {
        const auto& source = entry.second;
        const auto sourceEnd = source.begin + source.size;
        auto cursor = source.begin;
        const auto evictUpTo = [&](uintptr_t end) {
            if (end > cursor) {
                source.buffer->hint_evict(cursor - source.begin, end - cursor);
            }
        };
        const auto first = std::lower_bound(live.begin(), live.end(), source.begin, [](const auto& range, auto value) {
            return range.second <= value;
        });
        for (auto it = first; it != live.end() && it->first < sourceEnd; ++it) {
            evictUpTo(it->first);
            cursor = std::min(it->second, sourceEnd);
        }
        evictUpTo(sourceEnd);
    }
    m_sources.clear();
    m_snippetsBodyRanges.clear();
}

void ConstantEvictionPlan::addSource(const ov::op::v0::Constant& constant, uintptr_t begin) {
    if (ov::wsh::Extension::get_constant_source_id(constant) != ov::wsh::invalid_source_id) {
        const auto base = begin - static_cast<size_t>(ov::wsh::Extension::get_constant_id(constant));
        if (!m_sources.count(base)) {
            if (const std::shared_ptr<ov::AlignedBuffer> buffer =
                    ov::wsh::Extension::get_constant_source_buffer(constant)) {
                m_sources.emplace(base, Source{buffer, base, buffer->size()});
            }
        }
    }
}

void ConstantEvictionPlan::coalesceSorted(AddressRanges& ranges) {
    const auto page = static_cast<uintptr_t>(ov::util::get_system_page_size());
    auto merged = ranges.begin();
    for (auto it = ranges.begin(); it != ranges.end(); ++it) {
        if (merged != ranges.begin() && it->first < std::prev(merged)->second + page) {
            std::prev(merged)->second = std::max(std::prev(merged)->second, it->second);
        } else {
            *merged++ = *it;
        }
    }
    ranges.erase(merged, ranges.end());
}

}  // namespace ov::intel_cpu