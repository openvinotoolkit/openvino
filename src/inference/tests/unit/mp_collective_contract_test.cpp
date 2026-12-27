// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>
#include <thread>

#include "openvino/core/any.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"

using ov::mp::InProcessExchange;
using ov::mp::Payload;

namespace {
Payload payload_of(uint32_t rank, uint32_t round) {
    return Payload{static_cast<std::byte>(rank), static_cast<std::byte>(round)};
}

/// The world size of the group.
class MPCollectiveExchangeTest : public ::testing::TestWithParam<uint32_t> {};
}  // namespace

TEST_P(MPCollectiveExchangeTest, EndpointsKnowTheirRank) {
    const uint32_t world_size = GetParam();
    const auto group = InProcessExchange::create_group(world_size, std::chrono::milliseconds{1000});
    ASSERT_EQ(group.size(), world_size);
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        EXPECT_EQ(group[rank]->rank(), rank);
        EXPECT_EQ(group[rank]->world_size(), world_size);
    }
}

// One thread publishes for every rank first and collects afterwards: the way the MP plugin creates contexts.
TEST_P(MPCollectiveExchangeTest, PublishAllThenCollectOnOneThread) {
    const uint32_t world_size = GetParam();
    const auto group = InProcessExchange::create_group(world_size, std::chrono::milliseconds{1000});
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        group[rank]->publish(payload_of(rank, 0));
    }
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        const auto payloads = group[rank]->collect();
        ASSERT_EQ(payloads.size(), world_size);
        for (uint32_t peer = 0; peer < world_size; ++peer) {
            EXPECT_EQ(payloads[peer], payload_of(peer, 0)) << "rank " << rank << " peer " << peer;
        }
    }
}

TEST_P(MPCollectiveExchangeTest, ConcurrentRanksExchangeManyRounds) {
    const uint32_t world_size = GetParam();
    constexpr uint32_t rounds = 50;
    const auto group = InProcessExchange::create_group(world_size, std::chrono::milliseconds{10000});
    std::vector<std::thread> threads;
    std::vector<uint32_t> mismatches(world_size, 0);
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        threads.emplace_back([&, rank] {
            for (uint32_t round = 0; round < rounds; ++round) {
                group[rank]->publish(payload_of(rank, round));
                const auto payloads = group[rank]->collect();
                for (uint32_t peer = 0; peer < world_size; ++peer) {
                    mismatches[rank] += payloads[peer] != payload_of(peer, round) ? 1 : 0;
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        EXPECT_EQ(mismatches[rank], 0u) << "rank " << rank;
    }
}

INSTANTIATE_TEST_SUITE_P(MP,
                         MPCollectiveExchangeTest,
                         ::testing::Values(1u, 2u, 3u, 4u, 8u),
                         [](const ::testing::TestParamInfo<uint32_t>& info) {
                             return "world" + std::to_string(info.param);
                         });

// A rank may run a round ahead of a peer that has not collected yet.
TEST(MPCollectiveContractTest, RoundsStaySeparateWhenRanksRunAhead) {
    const auto group = InProcessExchange::create_group(2, std::chrono::milliseconds{1000});
    group[0]->publish(payload_of(0, 0));
    group[1]->publish(payload_of(1, 0));
    EXPECT_EQ(group[0]->collect(), (std::vector<Payload>{payload_of(0, 0), payload_of(1, 0)}));
    group[0]->publish(payload_of(0, 1));
    EXPECT_EQ(group[1]->collect(), (std::vector<Payload>{payload_of(0, 0), payload_of(1, 0)}));
    group[1]->publish(payload_of(1, 1));
    EXPECT_EQ(group[0]->collect(), (std::vector<Payload>{payload_of(0, 1), payload_of(1, 1)}));
    EXPECT_EQ(group[1]->collect(), (std::vector<Payload>{payload_of(0, 1), payload_of(1, 1)}));
}

TEST(MPCollectiveContractTest, CollectTimesOutWhenARankNeverPublishes) {
    const auto group = InProcessExchange::create_group(2, std::chrono::milliseconds{50});
    group[0]->publish({});
    EXPECT_THROW(group[0]->collect(), ov::Exception);
}

TEST(MPCollectiveContractTest, RejectsCallsOutOfOrder) {
    const auto group = InProcessExchange::create_group(2, std::chrono::milliseconds{50});
    EXPECT_THROW(group[0]->collect(), ov::Exception);
    group[0]->publish({});
    EXPECT_THROW(group[0]->publish({}), ov::Exception);
}

TEST(MPCollectiveContractTest, RejectsInvalidGroups) {
    EXPECT_THROW(InProcessExchange::create_group(0, std::chrono::milliseconds{50}), ov::Exception);
    EXPECT_THROW(InProcessExchange::create_group(2, std::chrono::milliseconds{-1}), ov::Exception);
}

TEST(MPCollectiveContractTest, PayloadHeaderLayout) {
    ov::mp::PayloadHeader header;
    EXPECT_EQ(header.magic, 0x504D564Fu);
    EXPECT_EQ(header.backend, (std::array<char, 32>{}));
    EXPECT_EQ(header.version, 0u);
}

// The groups travel through an ov::AnyMap and may end up printed in a log.
TEST(MPCollectiveContractTest, GroupsSurviveAnAnyMap) {
    const auto endpoints = InProcessExchange::create_group(2, std::chrono::milliseconds{50});
    const std::map<uint32_t, ov::mp::CollectiveGroup> groups{{0, {endpoints[1], "L0_P2P"}}};
    const ov::AnyMap params{ov::mp::internal::groups(groups), ov::mp::internal::channels(1u)};

    const auto restored = params.at(ov::mp::internal::groups.name()).as<std::map<uint32_t, ov::mp::CollectiveGroup>>();
    ASSERT_EQ(restored.count(0), 1u);
    EXPECT_EQ(restored.at(0).exchange, endpoints[1]);
    EXPECT_EQ(restored.at(0).backend, "L0_P2P");
    EXPECT_EQ(ov::Any(params).as<std::string>().find("L0_P2P") != std::string::npos, true);
    EXPECT_EQ(ov::mp::CollectiveGroup{}.backend, ov::mp::auto_backend);
}
