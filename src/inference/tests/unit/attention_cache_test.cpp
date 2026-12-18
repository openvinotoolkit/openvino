// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/attention_cache.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/any.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/iattention_cache.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icompiled_model.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_iplugin.hpp"

namespace {

using ::testing::HasSubstr;

/// One KEY_VALUE group over a block counter; records the calls.
class FakeCache : public ov::IAttentionCache {
public:
    ~FakeCache() override {
        if (on_destroyed)
            on_destroyed();
    }
    std::vector<ov::AttentionCache::GroupInfo> get_groups() const override {
        ov::AttentionCache::GroupInfo group;
        group.kind = ov::AttentionCache::GroupInfo::Kind::KEY_VALUE;
        group.tensors = {{"key_cache.0", 0, ov::element::u8, ov::PartialShape{-1, 8, 16, 64}},
                         {"value_cache.0", 0, ov::element::u8, ov::PartialShape{-1, 8, 16, 64}}};
        group.block_size = 16;
        group.block_size_in_bytes = 2 * 8 * 16 * 64;
        return {group};
    }
    size_t get_available_memory() const override {
        return 1u << 20;
    }
    void allocate(size_t group, size_t num_blocks, bool zero) override {
        check(group);
        OPENVINO_ASSERT(blocks == 0, "already allocated");
        blocks = num_blocks;
        zeroed = zero;
    }
    void reallocate(size_t group, size_t num_blocks, bool zero) override {
        check(group);
        blocks = num_blocks;
        zeroed = zero;
    }
    void deallocate(size_t group) override {
        check(group);
        blocks = 0;
    }
    size_t get_num_allocated_blocks(size_t group) const override {
        check(group);
        return blocks;
    }
    void copy_blocks(size_t group, const std::vector<std::pair<size_t, size_t>>& block_copies) override {
        check(group);
        copies = block_copies;
    }
    void zero_blocks(size_t group, const std::vector<size_t>& indices) override {
        check(group);
        zeroed_blocks = indices;
    }

    size_t blocks = 0;
    bool zeroed = false;
    std::vector<std::pair<size_t, size_t>> copies;
    std::vector<size_t> zeroed_blocks;
    std::function<void()> on_destroyed;

private:
    static void check(size_t group) {
        OPENVINO_ASSERT(group == 0, "no cache group ", group);
    }
};

/// Only the core creates an ov::CompiledModel: a test sets its implementation and library itself.
struct CompiledModel_Impl {
    typedef std::shared_ptr<ov::ICompiledModel> ov::CompiledModel::*type;
    friend type get(CompiledModel_Impl);
};

struct CompiledModel_So {
    typedef std::shared_ptr<void> ov::CompiledModel::*type;
    friend type get(CompiledModel_So);
};

template <typename Tag, typename Tag::type M>
struct Rob {
    friend typename Tag::type get(Tag) {
        return M;
    }
};

template struct Rob<CompiledModel_Impl, &ov::CompiledModel::_impl>;
template struct Rob<CompiledModel_So, &ov::CompiledModel::_so>;

/// A compiled model of a plugin held by `library`, answering get_property() with `get_property`.
ov::CompiledModel compiled_model(std::function<ov::Any(const std::string&)> get_property,
                                 std::shared_ptr<void> library = {}) {
    auto impl =
        std::make_shared<::testing::NiceMock<ov::MockICompiledModel>>(nullptr, std::make_shared<ov::MockIPlugin>());
    ON_CALL(*impl, get_property(::testing::_)).WillByDefault(std::move(get_property));
    ov::CompiledModel compiled;
    compiled.*get(CompiledModel_Impl()) = impl;
    compiled.*get(CompiledModel_So()) = std::move(library);
    return compiled;
}

/// get_property() of a compiled model whose plugin manages `impl` and lists it among its internal properties.
std::function<ov::Any(const std::string&)> listing(std::shared_ptr<ov::IAttentionCache> impl) {
    return [impl](const std::string& name) -> ov::Any {
        if (name == ov::internal::supported_properties.name())
            return std::vector<ov::PropertyName>{ov::internal::attention_cache.name()};
        OPENVINO_ASSERT(name == ov::internal::attention_cache.name(), "unexpected property ", name);
        return impl;
    };
}

/// What AttentionCache::from() makes of a compiled model whose plugin manages `impl`.
ov::AttentionCache cache_of(std::shared_ptr<ov::IAttentionCache> impl, std::shared_ptr<void> library = {}) {
    return ov::AttentionCache::from(compiled_model(listing(std::move(impl)), std::move(library)));
}

TEST(AttentionCacheTest, ForwardsEveryCallToTheImplementation) {
    auto impl = std::make_shared<FakeCache>();
    auto cache = cache_of(impl);
    ASSERT_TRUE(static_cast<bool>(cache));

    const auto groups = cache.get_groups();
    ASSERT_EQ(groups.size(), 1u);
    EXPECT_EQ(groups[0].kind, ov::AttentionCache::GroupInfo::Kind::KEY_VALUE);
    EXPECT_EQ(groups[0].tensors.at(1).name, "value_cache.0");
    EXPECT_EQ(cache.get_available_memory(), 1u << 20);

    cache.allocate(0, 4, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(0), 4u);
    EXPECT_TRUE(impl->zeroed);
    cache.reallocate(0, 9, false);
    EXPECT_EQ(cache.get_num_allocated_blocks(0), 9u);
    cache.copy_blocks(0, {{1, 2}, {1, 3}});
    EXPECT_EQ(impl->copies, (std::vector<std::pair<size_t, size_t>>{{1, 2}, {1, 3}}));
    cache.zero_blocks(0, {5, 6});
    EXPECT_EQ(impl->zeroed_blocks, (std::vector<size_t>{5, 6}));
    cache.deallocate(0);
    EXPECT_EQ(cache.get_num_allocated_blocks(0), 0u);
}

TEST(AttentionCacheTest, ReportsImplementationErrorsAsOvExceptions) {
    auto cache = cache_of(std::make_shared<FakeCache>());
    cache.allocate(0, 4, false);
    OV_EXPECT_THROW(cache.allocate(0, 4, false), ov::Exception, HasSubstr("already allocated"));
    OV_EXPECT_THROW(cache.get_num_allocated_blocks(1), ov::Exception, HasSubstr("no cache group 1"));
}

TEST(AttentionCacheTest, AnEmptyObjectRefusesEveryCall) {
    ov::AttentionCache cache;
    EXPECT_FALSE(static_cast<bool>(cache));
    OV_EXPECT_THROW(cache.get_groups(), ov::Exception, HasSubstr("AttentionCache was not initialized"));
    OV_EXPECT_THROW(cache.deallocate(0), ov::Exception, HasSubstr("AttentionCache was not initialized"));
}

TEST(AttentionCacheTest, FromTakesTheCacheThePluginLists) {
    const auto cache = cache_of(std::make_shared<FakeCache>());
    ASSERT_TRUE(static_cast<bool>(cache));
    EXPECT_EQ(cache.get_available_memory(), 1u << 20);
}

TEST(AttentionCacheTest, FromIsEmptyWhenThePluginListsNoCache) {
    EXPECT_FALSE(ov::AttentionCache::from(compiled_model([](const std::string& name) -> ov::Any {
        OPENVINO_ASSERT(name == ov::internal::supported_properties.name(), "unexpected property ", name);
        return std::vector<ov::PropertyName>{ov::internal::caching_properties.name()};
    })));
}

// A compiled model that reports no internal properties at all has no cache either.
TEST(AttentionCacheTest, FromIsEmptyWhenSupportedPropertiesThrows) {
    EXPECT_FALSE(ov::AttentionCache::from(compiled_model([](const std::string& name) -> ov::Any {
        OPENVINO_THROW("unsupported property ", name);
    })));
}

TEST(AttentionCacheTest, FromRejectsAListedCacheWithoutAnImplementation) {
    OV_EXPECT_THROW(cache_of(nullptr), ov::Exception, HasSubstr("AttentionCache was not initialized"));
}

// No device involved: the object keeps the implementation and the plugin's library once the compiled model is gone.
TEST(AttentionCacheTest, WorksAfterItsCompiledModelIsGone) {
    bool library_released = false;
    std::weak_ptr<FakeCache> weak_impl;
    ov::AttentionCache cache;
    {
        auto impl = std::make_shared<FakeCache>();
        weak_impl = impl;
        std::shared_ptr<void> library(&library_released, [&library_released](void*) {
            library_released = true;
        });
        const auto compiled = compiled_model(listing(impl), library);
        cache = ov::AttentionCache::from(compiled);
    }
    EXPECT_FALSE(library_released);
    ASSERT_FALSE(weak_impl.expired());

    cache.allocate(0, 4, true);
    EXPECT_EQ(cache.get_num_allocated_blocks(0), 4u);
    EXPECT_EQ(cache.get_groups().size(), 1u);
    cache.deallocate(0);

    cache = ov::AttentionCache{};
    EXPECT_TRUE(weak_impl.expired());
    EXPECT_TRUE(library_released);
}

// The implementation goes before the library that holds its code, also when the object is assigned to.
TEST(AttentionCacheTest, ReleasesTheImplementationBeforeItsLibrary) {
    std::vector<std::string> released;
    const auto cache_from = [&released](const std::string& plugin) {
        auto impl = std::make_shared<FakeCache>();
        impl->on_destroyed = [&released, plugin] {
            released.push_back(plugin + " implementation");
        };
        std::shared_ptr<void> library(&released, [&released, plugin](void*) {
            released.push_back(plugin + " library");
        });
        return cache_of(std::move(impl), std::move(library));
    };
    const auto in_order = [](const std::string& plugin) {
        return std::vector<std::string>{plugin + " implementation", plugin + " library"};
    };

    auto cache = cache_from("first");
    cache = cache_from("second");
    EXPECT_EQ(released, in_order("first"));

    released.clear();
    const ov::AttentionCache empty;
    cache = empty;
    EXPECT_EQ(released, in_order("second"));

    released.clear();
    cache = cache_from("third");
    cache = ov::AttentionCache{};
    EXPECT_EQ(released, in_order("third"));

    released.clear();
    { auto last = cache_from("fourth"); }
    EXPECT_EQ(released, in_order("fourth"));
}

TEST(AttentionCacheTest, NeedsAnInitializedCompiledModel) {
    OV_EXPECT_THROW(ov::AttentionCache::from(ov::CompiledModel{}),
                    ov::Exception,
                    HasSubstr("needs an initialized CompiledModel"));
}

// The kinds cross the library boundary as their values.
TEST(AttentionCacheTest, GroupKindsKeepTheirValues) {
    EXPECT_EQ(static_cast<uint8_t>(ov::AttentionCache::GroupInfo::Kind::KEY_VALUE), 0);
    EXPECT_EQ(static_cast<uint8_t>(ov::AttentionCache::GroupInfo::Kind::LINEAR_ATTENTION_STATE), 1);
    EXPECT_EQ(std::string(ov::internal::attention_cache.name()), "ATTENTION_CACHE");
}

}  // namespace
