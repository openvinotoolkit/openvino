// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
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
#include "openvino/util/mmap_object.hpp"
#include "snippets/op/subgraph.hpp"

namespace ov::intel_cpu {

// Used only by the single execution graph, under its existing graph guard.
class ConstantEvictionPlan {
    struct Source {
        std::shared_ptr<ov::AlignedBuffer> buffer;
        uintptr_t begin = 0;
        size_t size = 0;
    };
    // Keyed by the mapping base address: a source ID names a file range, so two mappings of one file share it.
    using Sources = std::unordered_map<uintptr_t, Source>;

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
        AddressRanges snippetsBodyRanges;
        // A snippets body constant has no Input node: it blocks the constants it overlaps and stays read.
        const auto addRange = [&](std::shared_ptr<ov::op::v0::Constant> constant, bool snippetsBody) {
            if (!constant || !constant->get_byte_size() || !constant->get_data_ptr()) {
                return;
            }
            const auto begin = reinterpret_cast<uintptr_t>(constant->get_data_ptr());
            const auto end = begin + constant->get_byte_size();
            const auto id = ov::wsh::Extension::get_constant_source_id(*constant);
            if (id != ov::wsh::invalid_source_id) {
                const auto base = begin - static_cast<size_t>(ov::wsh::Extension::get_constant_id(*constant));
                if (!sources.count(base)) {
                    if (const auto buffer = ov::wsh::Extension::get_constant_source_buffer(*constant)) {
                        sources.emplace(base, Source{buffer, base, buffer->size()});
                    }
                }
            }
            if (snippetsBody) {
                snippetsBodyRanges.emplace_back(begin, end);
            }
            ranges.push_back({begin, end, snippetsBody ? nullptr : std::move(constant)});
        };
        for (const auto& op : model.get_ordered_ops()) {
            if (const auto subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
                // A nested CPU graph would share this single-graph plan and evict what the others still read;
                // a Snippets subgraph compiles to a kernel and creates no nested graph, so it is safe.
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
        // Candidates: a mapped constant with one consumer that overlaps no other constant and spans at least a page
        const auto page = static_cast<uintptr_t>(ov::util::get_system_page_size());
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto& range = ranges[i];
            const bool overlaps =
                precedingEnd > range.begin || (i + 1 < ranges.size() && ranges[i + 1].begin < range.end);
            precedingEnd = std::max(precedingEnd, range.end);
            if (range.constant && !overlaps && range.end - range.begin >= page &&
                range.constant->output(0).get_target_inputs().size() == 1 &&
                ov::wsh::Extension::get_constant_source_id(*range.constant) != ov::wsh::invalid_source_id) {
                m_candidates.emplace(range.constant.get(), range.constant);
            }
        }
        coalesce(snippetsBodyRanges);
        m_sources = std::move(sources);
        m_snippetsBodyRanges = std::move(snippetsBodyRanges);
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
            ov::wsh::Extension::hint_evict(*it->second.constant);
            m_pending.erase(it);
        }
    }

    // Sorts and merges overlapping ranges and ranges less than a page apart: such a gap holds no page to evict.
    static void coalesce(AddressRanges& ranges) {
        std::sort(ranges.begin(), ranges.end());
        coalesceSorted(ranges);
    }

    // Evicts, once, every source in the gaps between the ranges the graph still reads; hint_evict skips gaps below a
    // page. `live` must be coalesced.
    void evictUnread(AddressRanges live) {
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
            const auto first =
                std::lower_bound(live.begin(), live.end(), source.begin, [](const auto& range, auto value) {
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

private:
    static void coalesceSorted(AddressRanges& ranges) {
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

    struct Pending {
        std::weak_ptr<const IMemory> memory;
        std::shared_ptr<ov::op::v0::Constant> constant;
    };
    Sources m_sources;
    AddressRanges m_snippetsBodyRanges;
    std::unordered_map<const ov::op::v0::Constant*, std::shared_ptr<ov::op::v0::Constant>> m_candidates;
    std::unordered_map<const IMemory*, Pending> m_pending;
};

}  // namespace ov::intel_cpu