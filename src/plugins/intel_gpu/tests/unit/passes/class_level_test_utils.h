// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "class_level_memory_dependencies.h"

namespace cldnn {
namespace class_level {

// Restriction tables on plain vectors for the unit tests of the class-level restriction core (the production store is built over program nodes).
struct simple_restriction_store : restriction_store {
    std::vector<uint32_t> uids;
    std::vector<std::vector<uint32_t>> sets;
    size_t size() const override {
        return uids.size();
    }
    uint32_t uid(size_t node) const override {
        return uids[node];
    }
    const std::vector<uint32_t>& values(size_t node) const override {
        return sets[node];
    }
    void insert(size_t node, uint32_t id) override {
        auto& v = sets[node];
        auto it = std::lower_bound(v.begin(), v.end(), id);
        if (it == v.end() || *it != id) {
            v.insert(it, id);
        }
    }
    bool contains(size_t node, uint32_t id) const {
        return std::binary_search(sets[node].begin(), sets[node].end(), id);
    }
};

}  // namespace class_level
}  // namespace cldnn
