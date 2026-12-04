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
        size_t size = 0;
        std::vector<std::pair<size_t, size_t>> referenced;
    };
    using Sources = std::unordered_map<ov::wsh::DataID, Source>;

    static void addReferenced(Sources& sources, const std::shared_ptr<ov::op::v0::Constant>& constant) {
        if (!constant || !constant->get_byte_size()) {
            return;
        }
        const auto id = ov::wsh::Extension::get_constant_source_id(*constant);
        if (id == ov::wsh::invalid_source_id) {
            return;
        }
        auto& source = sources[id];
        if (!source.view) {
            if (const auto buffer = ov::wsh::Extension::get_constant_source_buffer(*constant)) {
                source.view = constant;
                source.size = buffer->size();
            }
        }
        const auto offset = static_cast<size_t>(ov::wsh::Extension::get_constant_id(*constant));
        source.referenced.emplace_back(offset, offset + constant->get_byte_size());
    }

    // Ranges of a weights source no constant refers to were replaced by transformations and are not read again.
    static void evictUnreferenced(Sources& sources) {
        for (auto& [id, source] : sources) {
            if (!source.view) {
                continue;
            }
            std::sort(source.referenced.begin(), source.referenced.end());
            size_t cursor = 0;
            for (const auto& [begin, end] : source.referenced) {
                if (begin > cursor) {
                    ov::wsh::Extension::hint_evict_full_pages(*source.view, cursor, begin - cursor);
                }
                cursor = std::max(cursor, end);
            }
            if (source.size > cursor) {
                ov::wsh::Extension::hint_evict_full_pages(*source.view, cursor, source.size - cursor);
            }
        }
    }

public:
    enum class ReadKind { WeightRepack, ConstantTransform };

    explicit ConstantEvictionPlan(const ov::Model& model) {
        struct Range {
            uintptr_t begin;
            uintptr_t end;
            std::shared_ptr<ov::op::v0::Constant> constant;
        };
        std::vector<Range> ranges;
        Sources sources;
        for (const auto& op : model.get_ordered_ops()) {
            if (const auto subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
                // Nested CPU graphs share this plan; Snippets subgraphs compile to kernels and create none.
                if (!ov::is_type<ov::snippets::op::Subgraph>(op)) {
                    return;
                }
                for (const auto& body : subgraph->get_functions()) {
                    for (const auto& bodyOp : body->get_ordered_ops()) {
                        addReferenced(sources, ov::as_type_ptr<ov::op::v0::Constant>(bodyOp));
                    }
                }
                continue;
            }
            auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op);
            if (!constant || !constant->get_byte_size()) {
                continue;
            }
            addReferenced(sources, constant);
            const auto begin = reinterpret_cast<uintptr_t>(constant->get_data_ptr());
            if (begin) {
                ranges.push_back({begin, begin + constant->get_byte_size(), std::move(constant)});
            }
        }
        evictUnreferenced(sources);
        std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
            return a.begin < b.begin;
        });
        uintptr_t precedingEnd = 0;
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto& range = ranges[i];
            const bool overlaps =
                precedingEnd > range.begin || (i + 1 < ranges.size() && ranges[i + 1].begin < range.end);
            precedingEnd = std::max(precedingEnd, range.end);
            if (!overlaps && range.end - range.begin >= minBytes &&
                range.constant->output(0).get_target_inputs().size() == 1 &&
                ov::wsh::Extension::get_constant_source_id(*range.constant) != ov::wsh::invalid_source_id) {
                m_candidates.emplace(range.constant.get(), range.constant);
            }
        }
    }

    void bind(const ov::op::v0::Constant& constant, const MemoryCPtr& memory, ReadKind kind) {
        const auto candidate = m_candidates.find(&constant);
        if (candidate != m_candidates.end() && memory->getData() == constant.get_data_ptr() &&
            memory->getSize() == constant.get_byte_size()) {
            m_pending.emplace(memory.get(), Pending{memory, candidate->second, kind});
        }
    }

    void finishBinding() {
        m_candidates.clear();
    }

    void onSourceReadComplete(const MemoryCPtr& memory, ReadKind kind) {
        const auto it = m_pending.find(memory.get());
        if (it != m_pending.end() && it->second.kind == kind && it->second.memory.lock() == memory &&
            memory->getData() == it->second.constant->get_data_ptr() &&
            memory->getSize() == it->second.constant->get_byte_size()) {
            ov::wsh::Extension::hint_evict_full_pages(*it->second.constant);
            m_pending.erase(it);
        }
    }

private:
    static constexpr size_t minBytes = 1U << 20;
    struct Pending {
        std::weak_ptr<const IMemory> memory;
        std::shared_ptr<ov::op::v0::Constant> constant;
        ReadKind kind;
    };
    std::unordered_map<const ov::op::v0::Constant*, std::shared_ptr<ov::op::v0::Constant>> m_candidates;
    std::unordered_map<const IMemory*, Pending> m_pending;
};

}  // namespace ov::intel_cpu