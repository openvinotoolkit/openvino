// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// What the pipeline asks of the launches (step_planner.hpp): how a step is cut, which kernel a launch takes and the
// long-rope bookkeeping. Pure host code.

#include "megakernel/step_planner.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace intel_npu::megakernel {
namespace {

TEST(MegakernelStepPlanner, OneLaunchWhenThePrefillKernelWritesLogits) {
    const auto plan = planStep(7, true, false);
    ASSERT_EQ(plan.size, 1u);
    EXPECT_EQ(plan.parts[0].first, 0u);
    EXPECT_EQ(plan.parts[0].count, 7u);
    EXPECT_TRUE(plan.parts[0].logits);
}

TEST(MegakernelStepPlanner, StateOnlyStepHasNoLogits) {
    const auto plan = planStep(7, false, true);
    ASSERT_EQ(plan.size, 1u);
    EXPECT_EQ(plan.parts[0].count, 7u);
    EXPECT_FALSE(plan.parts[0].logits);
}

TEST(MegakernelStepPlanner, ARequestIsCutIntoChunksAndOnlyTheLastMayHaveLogits) {
    struct Chunk {
        std::size_t first, count;
        bool last;
    };
    const auto chunks = [](std::size_t n, std::size_t chunk) {
        std::vector<std::vector<std::size_t>> out;
        forEachChunk(n, chunk, [&](std::size_t first, std::size_t count, bool last) {
            out.push_back({first, count, last});
        });
        return out;
    };
    using V = std::vector<std::vector<std::size_t>>;
    EXPECT_EQ(chunks(10, 4), (V{{0, 4, 0}, {4, 4, 0}, {8, 2, 1}}));
    EXPECT_EQ(chunks(8, 4), (V{{0, 4, 0}, {4, 4, 1}})) << "a request of whole chunks ends with a full one";
    EXPECT_EQ(chunks(3, 4), (V{{0, 3, 1}}));
    EXPECT_EQ(chunks(1, 4), (V{{0, 1, 1}}));
    EXPECT_TRUE(chunks(0, 4).empty());
}

TEST(MegakernelStepPlanner, PrefillKvOnlySendsTheLastTokenThroughDecode) {
    const auto plan = planStep(7, true, true);
    ASSERT_EQ(plan.size, 2u);
    EXPECT_EQ(plan.parts[0].first, 0u);
    EXPECT_EQ(plan.parts[0].count, 6u);
    EXPECT_FALSE(plan.parts[0].logits);
    EXPECT_EQ(plan.parts[1].first, 6u);
    EXPECT_EQ(plan.parts[1].count, 1u);
    EXPECT_TRUE(plan.parts[1].logits);
}

TEST(MegakernelStepPlanner, PrefillKvOnlyKeepsASingleTokenStepWhole) {
    const auto plan = planStep(1, true, true);
    ASSERT_EQ(plan.size, 1u);
    EXPECT_EQ(plan.parts[0].count, 1u);
    EXPECT_TRUE(plan.parts[0].logits);
}

TEST(MegakernelStepPlanner, PicksDecodeForOneTokenAndPrefillForMore) {
    Manifest m;
    EXPECT_EQ(pickKernel(m, 1, 0), kDecodeKernel);
    EXPECT_EQ(pickKernel(m, 1, 5000), kDecodeKernel);
    EXPECT_EQ(pickKernel(m, 2, 0), kPrefillKernel);
}

TEST(MegakernelStepPlanner, DecodeAltTakesOverFromItsPosition) {
    Manifest m;
    Manifest::DecodeAlt alt;
    alt.from = 100;
    m.decodeAlt = alt;
    EXPECT_EQ(pickKernel(m, 1, 99), kDecodeKernel);
    EXPECT_EQ(pickKernel(m, 1, 100), kDecodeAltKernel);
    EXPECT_EQ(pickKernel(m, 2, 100), kPrefillKernel);
}

TEST(MegakernelStepPlanner, LongRopeTrackerIsInertWithoutLongRope) {
    Manifest m;
    LongRopeTracker tracker(m);
    EXPECT_FALSE(tracker.enabled());
    EXPECT_FALSE(tracker.needsSwitch(1u << 20));
    const std::uint32_t tokens[] = {1, 2, 3};
    tracker.append(tokens, 3);
    tracker.truncate(1);
    EXPECT_FALSE(tracker.active());
}

TEST(MegakernelStepPlanner, LongRopeTrackerSwitchesOnceAndKeepsTheTokens) {
    Manifest m;
    Manifest::LongRope lr;
    lr.from = 4;
    m.longRope = lr;
    LongRopeTracker tracker(m);
    ASSERT_TRUE(tracker.enabled());
    EXPECT_FALSE(tracker.needsSwitch(4));
    EXPECT_TRUE(tracker.needsSwitch(5));

    const std::uint32_t first[] = {10, 11, 12};
    const std::uint32_t second[] = {13, 14};
    tracker.append(first, 3);
    tracker.append(second, 2);
    tracker.enter();
    EXPECT_TRUE(tracker.active());
    EXPECT_FALSE(tracker.needsSwitch(100));
    EXPECT_EQ(std::vector<std::uint32_t>(tracker.tokens(), tracker.tokens() + 5),
              (std::vector<std::uint32_t>{10, 11, 12, 13, 14}));

    tracker.truncate(2);
    tracker.append(second, 2);
    EXPECT_EQ(std::vector<std::uint32_t>(tracker.tokens(), tracker.tokens() + 4),
              (std::vector<std::uint32_t>{10, 11, 13, 14}));

    tracker.reset();
    EXPECT_FALSE(tracker.active());
    EXPECT_TRUE(tracker.needsSwitch(5));
}

}  // namespace
}  // namespace intel_npu::megakernel
