// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <gtest/gtest.h>

#include <utility>
#include <vector>

namespace ov {
namespace test {

// Splits parameters of a shared test into the part run on every PR (smoke_ instance) and the rest (instance without smoke_).
// The first vector holds the params for which is_smoke() is true.
template <class Param, class Generator, class IsSmoke>
std::pair<std::vector<Param>, std::vector<Param>> split_smoke_nightly(const Generator& generator, IsSmoke is_smoke) {
    const ::testing::internal::ParamGenerator<Param> params = generator;
    std::pair<std::vector<Param>, std::vector<Param>> result;
    for (const auto& param : params) {
        (is_smoke(param) ? result.first : result.second).push_back(param);
    }
    return result;
}

}  // namespace test
}  // namespace ov
