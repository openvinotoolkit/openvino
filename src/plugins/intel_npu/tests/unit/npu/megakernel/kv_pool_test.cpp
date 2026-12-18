// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// The paged KV memory (KvPool) and the directory the kernels find its pages through (PageDirectory). These tests run
// on the host with no NPU.

#include "megakernel/contracts/table/kv_pool.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "megakernel/contracts/table/kv_directory.hpp"
#include "megakernel_test_utils.hpp"

namespace intel_npu::megakernel::test {
namespace {

using ::testing::HasSubstr;

constexpr std::uint32_t kPageSize = 4;
constexpr std::uint32_t kMax = 4;
constexpr std::uint64_t kK = 16;
constexpr std::uint64_t kV = 16;
constexpr std::uint64_t kBase = 0x100000000ull;

// A pool over host memory; the "device address" of a pointer is kBase + the pointer.
struct PoolFixture {
    struct Added {
        std::size_t layer;
        std::uint64_t page;
        std::uint64_t address;
    };

    std::vector<std::unique_ptr<std::uint8_t[]>> memory;
    std::vector<std::pair<std::uint8_t*, std::uint64_t>> runs;  // each allocation
    std::vector<Added> added;
    bool brokenView = false;  // a view in which the V of a page does not follow its K
    KvPool pool{[this](std::uint64_t bytes) -> void* {
                    memory.push_back(std::make_unique<std::uint8_t[]>(bytes));
                    std::memset(memory.back().get(), 0, bytes);
                    runs.emplace_back(memory.back().get(), bytes);
                    return memory.back().get();
                },
                [this](void* host) -> std::uint64_t {
                    const auto p = reinterpret_cast<std::uint64_t>(host);
                    return brokenView ? p * 2 : kBase + p;
                },
                [this](std::size_t layer, std::uint64_t page, std::uint64_t address) {
                    added.push_back({layer, page, address});
                },
                kPageSize,
                kMax,
                kK,
                kV};
};

TEST(MegakernelKvPool, EnsureAddsThePagesCoveringThePositions) {
    PoolFixture f;
    EXPECT_EQ(f.pool.addLayer(), 0u);
    EXPECT_EQ(f.pool.addLayer(), 1u);

    f.pool.ensure(0);
    EXPECT_TRUE(f.added.empty());

    f.pool.ensure(1);  // position 0 is in page 0
    ASSERT_EQ(f.added.size(), 2u);
    EXPECT_EQ(f.added[0].layer, 0u);
    EXPECT_EQ(f.added[0].page, 0u);
    EXPECT_EQ(f.added[1].layer, 1u);
    EXPECT_EQ(f.added[1].page, 0u);

    f.pool.ensure(kPageSize);  // positions 0..3 are still page 0
    EXPECT_EQ(f.added.size(), 2u);

    f.pool.ensure(kPageSize + 1);  // position 4 needs page 1
    ASSERT_EQ(f.added.size(), 4u);
    EXPECT_EQ(f.added[2].page, 1u);
    EXPECT_EQ(f.added[3].page, 1u);

    f.pool.ensure(3);  // a pool does not shrink
    EXPECT_EQ(f.added.size(), 4u);
}

TEST(MegakernelKvPool, AddressesAreThoseOfTheViewAndPagesOfARunFollowEachOther) {
    PoolFixture f;
    f.pool.addLayer();
    f.pool.ensure(3 * kPageSize);  // three pages of the layer in one allocation
    ASSERT_EQ(f.runs.size(), 1u);
    EXPECT_EQ(f.runs[0].second, 3 * (kK + kV));
    ASSERT_EQ(f.added.size(), 3u);
    for (std::uint64_t page = 0; page < 3; ++page) {
        EXPECT_EQ(f.added[page].page, page);
        EXPECT_EQ(f.added[page].address, kBase + reinterpret_cast<std::uint64_t>(f.runs[0].first) + page * (kK + kV));
    }
    EXPECT_GT(f.added[0].address, 0xFFFFFFFFull) << "the high word of an address is carried";
}

TEST(MegakernelKvPool, TheLimitIsRefusedBeforeAnythingIsAdded) {
    PoolFixture f;
    f.pool.addLayer();
    f.pool.ensure(kPageSize * kMax);  // the last position that fits
    EXPECT_EQ(f.added.size(), kMax);
    const auto message = refusal([&] {
        f.pool.ensure(kPageSize * kMax + 1);
    });
    EXPECT_THAT(message, HasSubstr("need 5 pages, the kernels' directory holds 4"));
    EXPECT_EQ(f.added.size(), kMax) << "the failed call added nothing";

    PoolFixture g;
    g.pool.addLayer();
    EXPECT_THAT(refusal([&] {
                    g.pool.ensure(1000);
                }),
                HasSubstr("pages"));
    EXPECT_TRUE(g.added.empty());
    EXPECT_TRUE(g.runs.empty());
}

TEST(MegakernelKvPool, AViewThatSplitsAPageIsRefused) {
    PoolFixture f;
    f.brokenView = true;
    f.pool.addLayer();
    EXPECT_THAT(refusal([&] {
                    f.pool.ensure(1);
                }),
                HasSubstr("no contiguous device view of a page"));
    EXPECT_TRUE(f.added.empty());

    PoolFixture ok;  // the control: the same call with a good view works
    ok.pool.addLayer();
    ok.pool.ensure(1);
    EXPECT_EQ(ok.added.size(), 1u);
}

TEST(MegakernelKvPool, ZeroPagesClearsEveryRunAndKeepsThePagesWhereTheyAre) {
    PoolFixture f;
    f.pool.addLayer();
    f.pool.addLayer();
    f.pool.ensure(1);              // one run per layer
    f.pool.ensure(2 * kPageSize);  // one more run per layer
    ASSERT_EQ(f.runs.size(), 4u);
    const auto before = f.added;
    for (const auto& run : f.runs) {
        std::memset(run.first, 0xAB, run.second);
    }
    f.pool.zeroPages();
    for (const auto& run : f.runs) {
        for (std::uint64_t i = 0; i < run.second; ++i) {
            ASSERT_EQ(run.first[i], 0) << "byte " << i;
        }
    }
    ASSERT_EQ(f.added.size(), before.size());
    f.pool.ensure(2 * kPageSize);  // nothing to add again: the pages are still there
    EXPECT_EQ(f.added.size(), before.size());
}

TEST(MegakernelKvPool, ALayerAddedLaterGetsItsPagesOnTheNextEnsure) {
    PoolFixture f;
    f.pool.addLayer();
    f.pool.ensure(2 * kPageSize);
    ASSERT_EQ(f.added.size(), 2u);
    f.pool.addLayer();
    f.pool.ensure(2 * kPageSize);
    ASSERT_EQ(f.added.size(), 4u);
    EXPECT_EQ(f.added[2].layer, 1u);
    EXPECT_EQ(f.added[3].layer, 1u);
}

TEST(MegakernelPageDirectory, WritesTheAddressAsLowWordFirst) {
    std::vector<std::uint32_t> layer0(kMax * 2, 0), layer1(kMax * 2, 0);
    PageDirectory directory;
    EXPECT_EQ(directory.addLayer(layer0.data()), 0u);
    EXPECT_EQ(directory.addLayer(layer1.data()), 1u);

    directory.set(1, 2, 0x1'2345'6789ull);
    EXPECT_EQ(layer1[4], 0x23456789u);
    EXPECT_EQ(layer1[5], 1u);
    for (std::size_t i = 0; i < layer1.size(); ++i) {
        if (i != 4 && i != 5) {
            EXPECT_EQ(layer1[i], 0u) << "an entry of a page that was not added stays 0 (index " << i << ")";
        }
    }
    for (const auto word : layer0) {
        EXPECT_EQ(word, 0u) << "another layer's directory is not touched";
    }
}

}  // namespace
}  // namespace intel_npu::megakernel::test
