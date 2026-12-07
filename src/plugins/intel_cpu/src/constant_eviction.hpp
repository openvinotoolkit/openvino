// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "openvino/core/model.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "snippets/op/subgraph.hpp"

namespace ov::intel_cpu {

// Used only by the single execution graph, under its existing graph guard.
class ConstantEvictionPlan {
    struct Source {
        std::shared_ptr<ov::op::v0::Constant> view;
        uintptr_t begin = 0;
        size_t size = 0;
    };
    using Sources = std::unordered_map<ov::wsh::DataID, Source>;

public:
    using AddressRanges = std::vector<std::pair<uintptr_t, uintptr_t>>;

    explicit ConstantEvictionPlan(const ov::Model& model) {
        struct Range {
            uintptr_t begin;
            uintptr_t end;
            std::shared_ptr<ov::op::v0::Constant> constant;
        };
        std::vector<Range> ranges;
        Sources sources;
        AddressRanges bodyRanges;
        // A body constant has no Input node: it blocks the constants it overlaps and stays read.
        const auto addRange = [&](std::shared_ptr<ov::op::v0::Constant> constant, bool body) {
            if (!constant || !constant->get_byte_size() || !constant->get_data_ptr()) {
                return;
            }
            const auto begin = reinterpret_cast<uintptr_t>(constant->get_data_ptr());
            const auto end = begin + constant->get_byte_size();
            const auto id = ov::wsh::Extension::get_constant_source_id(*constant);
            if (id != ov::wsh::invalid_source_id && !sources.count(id)) {
                if (const auto buffer = ov::wsh::Extension::get_constant_source_buffer(*constant)) {
                    const auto offset = static_cast<size_t>(ov::wsh::Extension::get_constant_id(*constant));
                    sources.emplace(id, Source{constant, begin - offset, buffer->size()});
                }
            }
            if (body) {
                bodyRanges.emplace_back(begin, end);
            }
            ranges.push_back({begin, end, body ? nullptr : std::move(constant)});
        };
        for (const auto& op : model.get_ordered_ops()) {
            if (const auto subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
                // Nested CPU graphs share this plan; Snippets subgraphs compile to kernels and create none.
                if (!ov::is_type<ov::snippets::op::Subgraph>(op)) {
                    return;
                }
                for (const auto& body : subgraph->get_functions()) {
                    for (const auto& bodyOp : body->get_ordered_ops()) {
                        addRange(ov::as_type_ptr<ov::op::v0::Constant>(bodyOp), true);
                    }
                }
                continue;
            }
            addRange(ov::as_type_ptr<ov::op::v0::Constant>(op), false);
        }
        std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
            return a.begin < b.begin;
        });
        uintptr_t precedingEnd = 0;
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto& range = ranges[i];
            const bool overlaps =
                precedingEnd > range.begin || (i + 1 < ranges.size() && ranges[i + 1].begin < range.end);
            precedingEnd = std::max(precedingEnd, range.end);
            if (range.constant && !overlaps && range.end - range.begin >= minRepackBytes &&
                range.constant->output(0).get_target_inputs().size() == 1 &&
                ov::wsh::Extension::get_constant_source_id(*range.constant) != ov::wsh::invalid_source_id) {
                m_candidates.emplace(range.constant.get(), range.constant);
            }
        }
        m_sources = std::move(sources);
        m_bodyRanges = std::move(bodyRanges);
    }

    // Binds a candidate to the graph memory whose weights repack will be reported.
    void bind(const ov::op::v0::Constant& constant, const MemoryCPtr& memory) {
        const auto candidate = m_candidates.find(&constant);
        if (candidate != m_candidates.end() && memory->getData() == constant.get_data_ptr() &&
            memory->getSize() == constant.get_byte_size()) {
            m_pending.emplace(memory.get(), Pending{memory, candidate->second});
        }
    }

    void finishBinding() {
        m_candidates.clear();
    }

    void onSourceReadComplete(const MemoryCPtr& memory) {
        const auto it = m_pending.find(memory.get());
        if (it != m_pending.end() && it->second.memory.lock() == memory &&
            memory->getData() == it->second.constant->get_data_ptr() &&
            memory->getSize() == it->second.constant->get_byte_size()) {
            ov::wsh::Extension::hint_evict_full_pages(*it->second.constant);
            m_pending.erase(it);
        }
    }

    // Evicts, once, the complete pages of every source outside the ranges the graph still reads.
    void evictUnread(AddressRanges live) {
        live.insert(live.end(), m_bodyRanges.begin(), m_bodyRanges.end());
        std::sort(live.begin(), live.end());
        for (const auto& entry : m_sources) {
            const auto& source = entry.second;
            const auto sourceEnd = source.begin + source.size;
            auto cursor = source.begin;
            const auto evictUpTo = [&](uintptr_t end) {
                if (end > cursor) {
                    ov::wsh::Extension::hint_evict_full_pages(*source.view, cursor - source.begin, end - cursor);
                }
            };
            for (const auto& [begin, end] : live) {
                if (begin >= sourceEnd) {
                    break;
                }
                if (end > cursor) {
                    evictUpTo(begin);
                    cursor = std::min(end, sourceEnd);
                }
            }
            evictUpTo(sourceEnd);
        }
        m_sources.clear();
        m_bodyRanges.clear();
    }

private:
    // A layout miss rereads a repacked source, so only large constants are worth it.
    static constexpr size_t minRepackBytes = 1U << 20;
    struct Pending {
        std::weak_ptr<const IMemory> memory;
        std::shared_ptr<ov::op::v0::Constant> constant;
    };
    Sources m_sources;
    AddressRanges m_bodyRanges;
    std::unordered_map<const ov::op::v0::Constant*, std::shared_ptr<ov::op::v0::Constant>> m_candidates;
    std::unordered_map<const IMemory*, Pending> m_pending;
};

}  // namespace ov::intel_cpu