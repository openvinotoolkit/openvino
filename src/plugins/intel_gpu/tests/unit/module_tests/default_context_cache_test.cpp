// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "openvino/runtime/core.hpp"
#include "openvino/runtime/internal_properties.hpp"

namespace {

struct TestContext : ov::RemoteContext {
    explicit TestContext(const ov::RemoteContext& context) : ov::RemoteContext(context) {}

    bool shares_context_with(const TestContext& other) const {
        return _impl == other._impl;
    }
};

TEST(DefaultContextCacheTest, does_not_reuse_context_after_device_id_remapping) {
    ov::Core original;
    const auto ids = original.get_property("GPU", ov::available_devices);
    if (ids.size() < 2) {
        GTEST_SKIP() << "Requires two GPU device IDs";
    }

    const auto name = "GPU." + ids[0];
    const TestContext first(original.get_default_context(name));
    ov::Core unchanged;
    ASSERT_TRUE(first.shares_context_with(TestContext(unchanged.get_default_context(name))));

    std::map<std::string, std::string> id_map;
    for (const auto& id : ids) {
        id_map.emplace(id, id);
    }
    std::swap(id_map.at(ids[0]), id_map.at(ids[1]));

    ov::Core remapped;
    remapped.set_property("GPU", {ov::internal::device_id_map(id_map)});
    const TestContext context(remapped.get_default_context(name));
    EXPECT_EQ(context.get_device_name(), name);
    EXPECT_FALSE(first.shares_context_with(context));
}

}  // namespace
