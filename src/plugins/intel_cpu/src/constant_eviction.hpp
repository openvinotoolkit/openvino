// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ov {
class AlignedBuffer;
class Model;
}  // namespace ov

namespace ov::op::v0 {
class Constant;
}  // namespace ov::op::v0

namespace ov::intel_cpu {

class IMemory;

// Owned by the single execution graph and driven from its node loops, under its existing graph guard.
class ConstantEvictionPlan {
public:
    using AddressRanges = std::vector<std::pair<uintptr_t, uintptr_t>>;

    // Returns true only when OV_CPU_ENABLE_CONSTANT_EVICTION is set to "1".
    static bool isEnabled();

    // Register each memory mapping referenced by the model's constants by its virtual base address.
    // Separate mappings of the same file range are registered independently.
    void registerMappings(const ov::Model& model);

    // Selects candidates for eviction after weight repacking, and records live Snippets body ranges.
    // For nested CPU graphs, only outer-graph post-repack eviction is enabled.
    void init(const ov::Model& model);

    // After a node releases its input, evicts the original weights once if the constant is a post-repack
    // eviction candidate and `memory` still points to those weights rather than a copy.
    void onInputReleased(const ov::op::v0::Constant& constant, const IMemory& memory);

    void deferInput(const ov::op::v0::Constant& constant, const IMemory& memory);
    void finishInference();

    // Nothing is left to evict.
    [[nodiscard]] bool done() const;

    // Returns whether any registered mappings remain eligible for the unread sweep.
    [[nodiscard]] bool hasMappingsToSweep() const;

    // Sorts and merges overlapping ranges and ranges less than a page apart: such a gap holds no page to evict.
    static void coalesce(AddressRanges& ranges);

    // Evicts, once, every source in the gaps between the ranges the graph still reads; hint_evict skips gaps below a
    // page. `live` is coalesced.
    void evictUnread(AddressRanges live);

private:
    struct Source {
        std::shared_ptr<ov::AlignedBuffer> buffer;
        uintptr_t begin = 0;
        size_t size = 0;
    };
    using Sources = std::unordered_map<uintptr_t, Source>;

    struct Candidate {
        std::shared_ptr<ov::op::v0::Constant> constant;
        bool deferred = false;
    };

    // Adds the constant's source buffer if available, using its mapping base address to avoid duplicates.
    void addSource(const ov::op::v0::Constant& constant, uintptr_t begin);

    // Merges overlapping ranges and gaps smaller than a page in place. Ranges must be sorted by start address.
    static void coalesceSorted(AddressRanges& ranges);

    Sources m_sources;
    AddressRanges m_snippetsBodyRanges;
    std::unordered_map<const ov::op::v0::Constant*, Candidate> m_postRepackEvictionCandidates;
};

}  // namespace ov::intel_cpu