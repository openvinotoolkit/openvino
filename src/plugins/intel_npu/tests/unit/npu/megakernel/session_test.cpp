// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A Session on a Package whose device is not the NPU: the layer table and the KV pages it builds, the kernel and the
// config words each step asks for, position, seek and reset, and what happens after a device error. These tests run on
// the host with no NPU.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "megakernel_test_utils.hpp"

namespace intel_npu::megakernel::test {
namespace {

using ::testing::HasSubstr;

constexpr const char* kNoException = "<no exception>";

class MegakernelSession : public ::testing::Test {
protected:
    void SetUp() override {
        loaded = load(dir);
        baseline = device().liveAllocations();  // the package's own memory
        session = std::make_unique<Session>(loaded.package);
    }

    MockDevice& device() {
        return *loaded.device;
    }
    const LaunchRecord& lastLaunch() {
        return device().launches.back();
    }
    // The page directory of a layer, found through the layer table a launch saw.
    const std::uint32_t* directory(std::size_t layer, const LaunchRecord& launch) {
        const auto& table = launch.table;
        const std::uint64_t address = table.at(layer * 5 + 3) | (std::uint64_t(table.at(layer * 5 + 4)) << 32);
        return reinterpret_cast<const std::uint32_t*>(device().hostPointer(address));
    }
    static std::uint64_t pageAddress(const std::uint32_t* directory, std::size_t page) {
        return directory[page * 2] | (std::uint64_t(directory[page * 2 + 1]) << 32);
    }
    void step(std::size_t n, std::size_t pos) {
        const auto tokens = ids(static_cast<std::uint32_t>(pos), n);
        runStep(*session, tokens.data(), n, pos);
    }

    TempPackage dir;
    Loaded loaded;
    std::size_t baseline = 0;
    std::unique_ptr<Session> session;  // last: it goes before the package
};

// ---- what the session builds

TEST_F(MegakernelSession, StartsAtPositionZero) {
    EXPECT_EQ(session->position(), 0u);
    EXPECT_TRUE(session->canRewindTo(0));
    EXPECT_FALSE(session->canRewindTo(1));
    EXPECT_TRUE(device().launches.empty()) << "creating a session launches nothing";
}

TEST_F(MegakernelSession, TheLayerTablePointsAtTheWeightsAndTheStateOfEveryLayer) {
    step(1, 0);
    const auto& table = lastLaunch().table;
    ASSERT_EQ(table.size(), kTableWords);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        EXPECT_EQ(table[layer * 5], kKindId);
        const std::uint64_t wq = table[layer * 5 + 1] | (std::uint64_t(table[layer * 5 + 2]) << 32);
        EXPECT_EQ(wq, device().deviceAddress(weightOf(*loaded.package, static_cast<int>(layer), "wq")))
            << "layer " << layer;
        EXPECT_GT(wq, 0xFFFFFFFFull) << "the high word is written";
        const std::uint64_t kv = table[layer * 5 + 3] | (std::uint64_t(table[layer * 5 + 4]) << 32);
        EXPECT_NE(kv, 0u);
        EXPECT_NE(kv, wq);
    }
    EXPECT_NE(table[3] | (std::uint64_t(table[4]) << 32), table[8] | (std::uint64_t(table[9]) << 32))
        << "each layer has its own page directory";
}

TEST_F(MegakernelSession, TheKernelParametersAreTheConfigBlockThenTheManifestOrderThenTheStatus) {
    // the mock reads params 0, 1, 4 (tokens, prefill) and the last two: a launch with another layout would read garbage
    step(1, 0);
    step(3, 1);
    ASSERT_EQ(device().launches.size(), 2u);
    EXPECT_EQ(device().launches[0].config.size(), kConfigWords);
    EXPECT_EQ(std::vector<std::uint32_t>(device().launches[1].tokens.begin(), device().launches[1].tokens.begin() + 4),
              (std::vector<std::uint32_t>{1, 2, 3, 0}));
}

// ---- steps

TEST_F(MegakernelSession, OneTokenGoesThroughTheDecodeKernelAndSeveralThroughThePrefillKernel) {
    step(1, 0);
    EXPECT_EQ(lastLaunch().kernel, "decode");
    step(4, 1);
    EXPECT_EQ(lastLaunch().kernel, "prefill");
    step(2, 5);
    EXPECT_EQ(lastLaunch().kernel, "prefill");
    step(1, 7);
    EXPECT_EQ(lastLaunch().kernel, "decode");
    EXPECT_EQ(session->position(), 8u);
}

TEST_F(MegakernelSession, TheConfigWordsCarryTheStep) {
    const std::vector<std::uint32_t> one{5};
    runStep(*session, one.data(), 1, 0);
    auto config = lastLaunch().config;
    EXPECT_EQ(config[kNLayersWord], kLayers);
    EXPECT_EQ(config[kPositionWord], 0u);
    EXPECT_EQ(config[kTokenWord], 5u);
    EXPECT_EQ(config[kModeWord], 1u) << "a constant of the decode kernel";

    std::vector<float> logits(kVocab);
    session->eval(one.data(), 1, 1, logits.data());
    config = lastLaunch().config;
    EXPECT_EQ(config[kPositionWord], 1u);
    EXPECT_EQ(config[kWantLogitsWord], 1u) << "an eval asks for the logits";

    const auto four = ids(2, 4);
    runStep(*session, four.data(), 4, 2);
    config = lastLaunch().config;
    EXPECT_EQ(config[kNLayersWord], kLayers);
    EXPECT_EQ(config[kPositionWord], 2u);
    EXPECT_EQ(config[kNTokensWord], 4u);
    EXPECT_EQ(config[kModeWord], 2u) << "a constant of the prefill kernel";
}

TEST_F(MegakernelSession, EvalReturnsTheLogitsTheKernelWrote) {
    std::vector<float> logits(kVocab, -1.0f);
    const std::vector<std::uint32_t> one{3};
    session->eval(one.data(), 1, 0, logits.data());
    EXPECT_EQ(logits, device().logits);
    EXPECT_EQ(session->position(), 1u);
}

TEST(MegakernelSessionLogits, AnInfiniteLogitIsNamedByItsIndex) {
    TempPackage dir(fixtureJson());
    auto loaded = load(dir);
    loaded.device->logits[5] = -std::numeric_limits<float>::infinity();
    Session session(loaded.package);
    std::vector<float> logits(kVocab);
    const std::vector<std::uint32_t> one{3};
    EXPECT_THAT(refusal([&] {
                    session.eval(one.data(), 1, 0, logits.data());
                }),
                HasSubstr("nonfinite logit at index 5"));
}

TEST_F(MegakernelSession, TheTokenBufferHoldsTheTokensOfThePrefillStep) {
    const std::vector<std::uint32_t> tokens{7, 6, 5};
    runStep(*session, tokens.data(), 3, 0);
    EXPECT_EQ(std::vector<std::uint32_t>(lastLaunch().tokens.begin(), lastLaunch().tokens.begin() + 4),
              (std::vector<std::uint32_t>{7, 6, 5, 0}));
}

// ---- the KV cache

TEST_F(MegakernelSession, KvPagesAreAddedAsTheContextGrows) {
    step(4, 0);  // positions 0..3: page 0
    const auto first = lastLaunch();
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const auto* dirOfLayer = directory(layer, first);
        EXPECT_NE(pageAddress(dirOfLayer, 0), 0u) << "layer " << layer;
        EXPECT_EQ(pageAddress(dirOfLayer, 1), 0u) << "a page that was not added is 0";
    }
    step(1, 4);  // position 4: page 1
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const auto* dirOfLayer = directory(layer, first);
        EXPECT_NE(pageAddress(dirOfLayer, 1), 0u) << "layer " << layer;
        EXPECT_EQ(pageAddress(dirOfLayer, 2), 0u);
    }
    EXPECT_NE(pageAddress(directory(0, first), 0), pageAddress(directory(1, first), 0)) << "layers do not share pages";
    EXPECT_NE(pageAddress(directory(0, first), 0), pageAddress(directory(0, first), 1));
}

TEST_F(MegakernelSession, APageIsZeroedAndItsKAndVAreOneBlock) {
    step(1, 0);
    const auto* dirOfLayer = directory(0, lastLaunch());
    const auto k = pageAddress(dirOfLayer, 0);
    const auto* host = device().hostPointer(k);
    for (std::uint32_t i = 0; i < kPageBytes; ++i) {
        ASSERT_EQ(host[i], 0) << "byte " << i << " (the device memory was not zero when allocated)";
    }
    EXPECT_EQ(device().hostPointer(k + 16), host + 16) << "the V of a page follows its K";
}

TEST_F(MegakernelSession, TheContextEndsWhereTheDirectoryEnds) {
    for (std::size_t pos = 0; pos < kMaxSeq; pos += 4) {
        step(4, pos);
    }
    EXPECT_EQ(session->position(), kMaxSeq);
    const auto launches = device().launches.size();
    EXPECT_THAT(refusal([&] {
                    step(1, kMaxSeq);
                }),
                HasSubstr("at most 16 positions"));
    EXPECT_EQ(device().launches.size(), launches) << "nothing was launched";
    const auto* dirOfLayer = directory(0, lastLaunch());
    for (std::size_t page = 0; page < kMaxPages; ++page) {
        EXPECT_NE(pageAddress(dirOfLayer, page), 0u) << "page " << page;
    }
}

TEST_F(MegakernelSession, AFailedAllocationOfPagesCanBeRetried) {
    device().failAllocationAfter(1);  // the pages of the first layer are allocated, those of the second are not
    EXPECT_THAT(refusal([&] {
                    step(4, 0);
                }),
                HasSubstr("out of memory"));
    EXPECT_EQ(session->position(), 0u);
    EXPECT_TRUE(device().launches.empty());

    device().failAllocationAfter(-1);
    step(4, 0);
    EXPECT_EQ(session->position(), 4u);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        EXPECT_NE(pageAddress(directory(layer, lastLaunch()), 0), 0u) << "layer " << layer;
    }
}

// ---- position, seek, reset

TEST_F(MegakernelSession, PositionFollowsTheTokensTheSessionHolds) {
    step(4, 0);
    EXPECT_EQ(session->position(), 4u);
    step(1, 4);
    EXPECT_EQ(session->position(), 5u);
}

TEST_F(MegakernelSession, SeekGoesBackToAPositionTheSessionHolds) {
    step(4, 0);
    step(2, 4);
    EXPECT_TRUE(session->canRewindTo(6));
    EXPECT_TRUE(session->canRewindTo(3));
    EXPECT_TRUE(session->canRewindTo(0));
    EXPECT_FALSE(session->canRewindTo(7));

    session->seek(3);
    EXPECT_EQ(session->position(), 3u);
    step(1, 3);  // the next token is written at the position it seeked to
    EXPECT_EQ(lastLaunch().config[kPositionWord], 3u);
    EXPECT_EQ(session->position(), 4u);
}

TEST_F(MegakernelSession, SeekDoesNotGoForward) {
    step(2, 0);
    EXPECT_THAT(refusal([&] {
                    session->seek(3);
                }),
                HasSubstr("a seek only goes back"));
    EXPECT_EQ(session->position(), 2u);
    session->seek(2);  // to where it is: allowed
    EXPECT_EQ(session->position(), 2u);
}

TEST_F(MegakernelSession, ResetStartsANewConversationAndZeroesThePages) {
    step(4, 0);
    step(2, 4);
    const auto launch = lastLaunch();
    const std::uint64_t page0 = pageAddress(directory(0, launch), 0);
    const std::uint64_t page1 = pageAddress(directory(1, launch), 1);
    std::memset(device().hostPointer(page0), 0xAB, kPageBytes);
    std::memset(device().hostPointer(page1), 0xCD, kPageBytes);

    session->reset();
    EXPECT_EQ(session->position(), 0u);
    for (std::uint32_t i = 0; i < kPageBytes; ++i) {
        ASSERT_EQ(device().hostPointer(page0)[i], 0) << "K/V byte " << i;
        ASSERT_EQ(device().hostPointer(page1)[i], 0) << "K/V byte " << i;
    }
    EXPECT_EQ(pageAddress(directory(0, launch), 0), page0) << "the pages stay where they are";

    step(4, 0);  // a new conversation runs from position 0 again
    EXPECT_EQ(lastLaunch().config[kPositionWord], 0u);
}

TEST_F(MegakernelSession, TwoSessionsOfOnePackageShareTheWeightsAndNothingElse) {
    Session other(loaded.package);
    step(4, 0);
    const std::vector<std::uint32_t> one{1};
    runStep(other, one.data(), 1, 0);
    EXPECT_EQ(session->position(), 4u);
    EXPECT_EQ(other.position(), 1u);
    const auto& mine = device().launches[0].table;
    const auto& theirs = device().launches[1].table;
    EXPECT_EQ(mine[1], theirs[1]) << "the weights are the package's";
    EXPECT_EQ(mine[2], theirs[2]);
    EXPECT_NE(mine[3] | (std::uint64_t(mine[4]) << 32), theirs[3] | (std::uint64_t(theirs[4]) << 32))
        << "the KV cache is the session's";
}

// ---- a request

TEST_F(MegakernelSession, ARequestIsOneLaunchWhateverItsLength) {
    const auto tokens = ids(0, 10);
    std::vector<float> logits(kVocab);
    session->process(StepInput(tokens.data()), 10, 0, logits.data(), kVocab);

    ASSERT_EQ(device().launches.size(), 1u);
    EXPECT_EQ(device().launches[0].config.at(kPositionWord), 0u);
    EXPECT_EQ(device().launches[0].config.at(kNTokensWord), 10u);
    EXPECT_EQ(session->position(), 10u);
}

TEST_F(MegakernelSession, ARequestThatContinuesBeforeThePositionOfTheSessionGoesBackToIt) {
    step(4, 0);
    step(2, 4);
    const auto tokens = ids(3, 1);
    std::vector<float> logits(kVocab);
    session->process(
        StepInput(tokens.data()),
        1,
        3,
        logits.data(),
        kVocab);
    EXPECT_EQ(lastLaunch().config.at(kPositionWord), 3u);
    EXPECT_EQ(session->position(), 4u);
}

TEST_F(MegakernelSession, ARequestBeyondThePositionOfTheSessionIsRefused) {
    step(2, 0);
    const auto tokens = ids(5, 1);
    std::vector<float> logits(kVocab);
    try {
        session->process(
            StepInput(tokens.data()),
            1,
            5,
            logits.data(),
            kVocab);
        FAIL() << "no exception";
    } catch (const std::exception& e) {
        EXPECT_THAT(e.what(), HasSubstr("the request continues at position 5"));
    }
}

// ---- what a step refuses

TEST_F(MegakernelSession, AStepThatCannotBeAskedForIsRefusedAndLaunchesNothing) {
    const std::vector<std::uint32_t> good{1, 2};
    const std::vector<std::uint32_t> outside{kVocab, 1};
    const std::vector<std::uint32_t> tooMany(kMaxSeq + 1, 1);
    EXPECT_THAT(refusal([&] {
                    runStep(*session, good.data(), 2, 1);
                }),
                HasSubstr("expected position 0"));
    EXPECT_THAT(refusal([&] {
                    runStep(*session, nullptr, 1, 0);
                }),
                HasSubstr("no tokens"));
    EXPECT_THAT(refusal([&] {
                    runStep(*session, good.data(), 0, 0);
                }),
                HasSubstr("no tokens"));
    EXPECT_THAT(refusal([&] {
                    runStep(*session, outside.data(), 2, 0);
                }),
                HasSubstr("outside the vocabulary"));
    EXPECT_THAT(refusal([&] {
                    runStep(*session, tooMany.data(), kMaxSeq + 1, 0);
                }),
                HasSubstr("positions"));
    EXPECT_THAT(refusal([&] {
                    session->eval(good.data(), 1, 0, nullptr);
                }),
                HasSubstr("no logits buffer"));
    EXPECT_TRUE(device().launches.empty());
    EXPECT_EQ(session->position(), 0u);

    // none of these poisoned the session: the same session still works
    EXPECT_EQ(refusal([&] {
                  runStep(*session, good.data(), 2, 0);
              }),
              kNoException);
    EXPECT_EQ(session->position(), 2u);
}

// ---- after a device error

TEST_F(MegakernelSession, ALaunchThatThrowsPoisonsTheSessionAndThePackage) {
    step(2, 0);
    device().launchThrows = true;
    EXPECT_THAT(refusal([&] {
                    step(1, 2);
                }),
                HasSubstr("the launch failed"));
    EXPECT_EQ(session->position(), 2u) << "the failed step did not move the session";
    EXPECT_TRUE(loaded.package->unsafe().load()) << "its completion is unknown";

    device().launchThrows = false;
    const auto launches = device().launches.size();
    EXPECT_THAT(refusal([&] {
                    step(1, 2);
                }),
                HasSubstr("poisoned by an earlier device error"));
    EXPECT_THAT(refusal([&] {
                    session->reset();
                }),
                HasSubstr("after a device error"));

    Session fresh(loaded.package);  // another session of the package is refused too: the shared scratch may be in use
    const std::vector<std::uint32_t> one{1};
    EXPECT_THAT(refusal([&] {
                    runStep(fresh, one.data(), 1, 0);
                }),
                HasSubstr("poisoned"));
    EXPECT_EQ(device().launches.size(), launches) << "nothing was launched after the error";
}

TEST_F(MegakernelSession, ASHAVEThatDoesNotReportSuccessPoisonsTheSessionOnly) {
    device().failingShave = 1;
    EXPECT_THAT(refusal([&] {
                    step(1, 0);
                }),
                HasSubstr("SHAVE 1 status 3"));
    EXPECT_EQ(session->position(), 0u);
    EXPECT_THAT(refusal([&] {
                    step(1, 0);
                }),
                HasSubstr("poisoned"));
    EXPECT_THAT(refusal([&] {
                    session->reset();
                }),
                HasSubstr("after a device error"));
    EXPECT_FALSE(loaded.package->unsafe().load()) << "the launch ended: the device is not in use";

    device().failingShave = -1;
    Session fresh(loaded.package);
    const std::vector<std::uint32_t> one{1};
    EXPECT_EQ(refusal([&] {
                  runStep(fresh, one.data(), 1, 0);
              }),
              kNoException)
        << "another session still runs";
}

TEST_F(MegakernelSession, OnlyTheLogitsTheModelHasAreReadAndChecked) {
    device().logits[7] = std::numeric_limits<float>::quiet_NaN();  // a row of padding
    std::vector<float> logits(kVocab, -1.0f);
    const std::vector<std::uint32_t> one{1};
    EXPECT_EQ(refusal([&] {
                  session->eval(one.data(), 1, 0, logits.data(), kVocab - 2);
              }),
              kNoException);
    for (std::size_t i = 0; i + 2 < kVocab; ++i) {
        EXPECT_EQ(logits[i], device().logits[i]) << i;
    }
    EXPECT_EQ(logits[kVocab - 2], -1.0f) << "nothing is written past the count";
    EXPECT_EQ(logits[kVocab - 1], -1.0f);
}

TEST_F(MegakernelSession, ANonFiniteLogitPoisonsTheSession) {
    device().logits[3] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> logits(kVocab);
    const std::vector<std::uint32_t> one{1};
    EXPECT_THAT(refusal([&] {
                    session->eval(one.data(), 1, 0, logits.data());
                }),
                HasSubstr("nonfinite logit at index 3"));
    EXPECT_EQ(session->position(), 0u)
        << "the state moved on on the device but the session is not told it holds the token";
    EXPECT_THAT(refusal([&] {
                    step(1, 0);
                }),
                HasSubstr("poisoned"));
}

// ---- memory

TEST_F(MegakernelSession, ASessionReleasesItsMemory) {
    step(4, 0);
    step(1, 4);  // KV pages in two runs
    EXPECT_GT(device().liveAllocations(), baseline);
    session.reset();
    EXPECT_EQ(device().liveAllocations(), baseline);
}

TEST_F(MegakernelSession, ASessionThatCannotBeCreatedReleasesWhatItAllocated) {
    session.reset();
    ASSERT_EQ(device().liveAllocations(), baseline);
    int failures = 0;
    std::unique_ptr<Session> created;
    for (long n = 0; n < 200 && !created; ++n) {
        device().failAllocationAfter(n);
        try {
            created = std::make_unique<Session>(loaded.package);
        } catch (const std::exception&) {
            ++failures;
            EXPECT_EQ(device().liveAllocations(), baseline)
                << "a session that failed after " << n << " allocations leaked";
        }
    }
    device().failAllocationAfter(-1);
    EXPECT_GT(failures, 3) << "the control: the allocations of a session can fail at many points";
    ASSERT_NE(created, nullptr) << "the control: with enough memory the session is created";
    created.reset();
    EXPECT_EQ(device().liveAllocations(), baseline);
}

// ---- a model with layer kinds that have a table each, state that is not paged and is shared, and the pipeline options

class MegakernelKinds : public ::testing::Test {
protected:
    void SetUp() override {
        build(kindsFixtureJson());
    }
    void build(const std::string& json) {
        session.reset();
        loaded = {};
        dir = std::make_unique<TempPackage>(json, false);
        dir->writeKindsFiles();
        loaded = load(*dir);
        baseline = device().liveAllocations();
        session = std::make_unique<Session>(loaded.package);
    }

    MockDevice& device() {
        return *loaded.device;
    }
    const LaunchRecord& lastLaunch() {
        return device().launches.back();
    }
    // The device address a row of a layer table holds at word `first` (low word, high word).
    static std::uint64_t address(const std::uint32_t* row, std::size_t first) {
        return row[first] | (std::uint64_t(row[first + 1]) << 32);
    }
    std::uint64_t weightAddress(int layer, const char* name) {
        return device().deviceAddress(weightOf(*loaded.package, layer, name));
    }
    void fill(std::size_t n, std::size_t pos) {
        const auto tokens = ids(static_cast<std::uint32_t>(pos), n);
        runStep(*session, tokens.data(), n, pos);
    }

    std::unique_ptr<TempPackage> dir;
    Loaded loaded;
    std::size_t baseline = 0;
    std::unique_ptr<Session> session;  // last: it goes before the package
};

TEST_F(MegakernelKinds, EachKindHasATableWithARowForEachOfItsLayers) {
    fill(1, 0);
    const auto& launch = lastLaunch();
    ASSERT_EQ(launch.kernel, "decode");
    const auto* tableA = static_cast<const std::uint32_t*>(launch.params.at(1));
    const auto* tableB = static_cast<const std::uint32_t*>(launch.params.at(2));
    // kind A has layers 0 and 2: header, wq, k
    EXPECT_EQ(tableA[0], 0u) << "a table of a kind has no kind id";
    EXPECT_EQ(address(tableA, 1), weightAddress(0, "wq"));
    EXPECT_EQ(address(tableA + kTableAWords, 1), weightAddress(2, "wq"));
    // kind B has layer 1: header, wq, nb, k
    EXPECT_EQ(address(tableB, 1), weightAddress(1, "wq"));
    EXPECT_EQ(address(tableB, 3), weightAddress(1, "nb"));
    EXPECT_NE(address(tableA, 1), address(tableB, 1));
}

TEST_F(MegakernelKinds, ALayerThatSharesStateUsesTheStateOfItsSource) {
    fill(1, 0);
    const auto* tableA = static_cast<const std::uint32_t*>(lastLaunch().params.at(1));
    const auto* tableB = static_cast<const std::uint32_t*>(lastLaunch().params.at(2));
    const auto k0 = address(tableA, 3);
    const auto k2 = address(tableA + kTableAWords, 3);
    const auto k1 = address(tableB, 5);
    EXPECT_NE(k0, 0u);
    EXPECT_EQ(k2, k0) << "layer 2 uses the k of layer 0";
    EXPECT_NE(k1, k0);
}

TEST_F(MegakernelKinds, TheOnesAreF16OneAndOneBufferOfTheSession) {
    std::vector<float> logits(kVocab);
    const auto one = ids(0, 1);
    session->eval(one.data(), 1, 0, logits.data());
    const auto* decodeOnes = static_cast<const std::uint16_t*>(device().launches.at(0).params.at(5));
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(decodeOnes[i], 0x3C00) << i;
    }
    const auto three = ids(1, 3);
    session->eval(three.data(), 3, 1, logits.data());
    ASSERT_EQ(device().launches.at(1).kernel, "prefill");
    EXPECT_EQ(static_cast<const void*>(decodeOnes), device().launches.at(1).params.at(6))
        << "both kernels get the same buffer";
}

TEST_F(MegakernelKinds, TheLogitsOfALaunchThatReturnsNoneAreNotRead) {
    device().prefillLogits.assign(kVocab, std::numeric_limits<float>::infinity());
    std::vector<float> logits(kVocab);
    const auto tokens = ids(0, 3);
    EXPECT_EQ(refusal([&] {
                  session->eval(tokens.data(), 3, 0, logits.data());
              }),
              kNoException);
    EXPECT_EQ(session->position(), 3u);
}

TEST_F(MegakernelKinds, ThePrefillThatOnlyFillsTheStateLeavesTheLastTokenToDecode) {
    std::vector<float> logits(kVocab);
    const auto tokens = ids(0, 3);
    session->eval(tokens.data(), 3, 0, logits.data());
    ASSERT_EQ(device().launches.size(), 2u);
    const auto& first = device().launches[0];
    EXPECT_EQ(first.kernel, "prefill");
    EXPECT_EQ(first.config.at(kNTokensWord), 2u);
    EXPECT_EQ(first.config.at(kWantLogitsWord), 0u);
    const auto& second = device().launches[1];
    EXPECT_EQ(second.kernel, "decode");
    EXPECT_EQ(second.config.at(kPositionWord), 2u);
    EXPECT_EQ(second.config.at(kTokenWord), tokens[2]);
    EXPECT_EQ(second.config.at(kWantLogitsWord), 1u);
    EXPECT_EQ(session->position(), 3u);
}

TEST_F(MegakernelKinds, ResetZeroesTheStateThatIsNotPaged) {
    fill(1, 0);
    const auto* tableA = static_cast<const std::uint32_t*>(lastLaunch().params.at(1));
    const auto* tableB = static_cast<const std::uint32_t*>(lastLaunch().params.at(2));
    auto* k0 = device().hostPointer(address(tableA, 3));
    auto* k1 = device().hostPointer(address(tableB, 5));
    std::fill(k0, k0 + 16, std::uint8_t{0xAB});
    std::fill(k1, k1 + 32, std::uint8_t{0xCD});
    session->reset();
    for (std::size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(k0[i], 0u) << i;
    }
    for (std::size_t i = 0; i < 32; ++i) {
        EXPECT_EQ(k1[i], 0u) << i;
    }
    EXPECT_EQ(session->position(), 0u);
}

TEST_F(MegakernelKinds, ARingStateGoesBackWhileNoLaterPositionOverwroteTheWindow) {
    fill(4, 0);
    EXPECT_TRUE(session->canRewindTo(2));  // the ring (8 positions) has not wrapped
    fill(4, 4);
    fill(2, 8);                              // 10 positions written: the ring of 8 wrapped
    EXPECT_TRUE(session->canRewindTo(10));   // where it is
    EXPECT_TRUE(session->canRewindTo(8));    // the window before 8 is positions 4..7, still there
    EXPECT_FALSE(session->canRewindTo(4));   // the window before 4 is 0..3, overwritten
    EXPECT_TRUE(session->canRewindTo(0));    // nothing before position 0 is read
    EXPECT_FALSE(session->canRewindTo(11));  // never forward
    session->seek(8);
    EXPECT_EQ(session->position(), 8u);
    EXPECT_THAT(refusal([&] {
                    session->seek(4);
                }),
                HasSubstr("cannot be rewound"));
}

TEST_F(MegakernelKinds, AStateThatIsNotARingCannotBeRewound) {
    build(replaceAll(kindsFixtureJson(), R"("rewind":"ring","ring":{"length":8,"window":4})", R"("rewind":"none")"));
    fill(2, 0);
    EXPECT_FALSE(session->canRewindTo(1));
    EXPECT_FALSE(session->canRewindTo(0));
    EXPECT_TRUE(session->canRewindTo(2));
}

TEST_F(MegakernelKinds, ASHAVEThatRunsOutOfCMXIsNamedSo) {
    device().failingShave = 1;
    EXPECT_THAT(refusal([&] {
                    fill(1, 0);
                }),
                HasSubstr("SHAVE 1 is out of CMX"));
}

TEST_F(MegakernelKinds, ASessionReleasesItsMemoryAndTheSharedStateOnlyOnce) {
    fill(2, 0);
    EXPECT_GT(device().liveAllocations(), baseline);
    session.reset();
    EXPECT_EQ(device().liveAllocations(), baseline);
}

// ---- a paged state column in several kinds: one pool, a directory for each layer that owns its state

class MegakernelPagedKinds : public MegakernelKinds {
protected:
    void SetUp() override {
        build(pagedKindsFixtureJson());
    }
    // The directory of the k column, from the row of a layer of a kind (table A: layers 0 and 2, table B: layer 1).
    const std::uint32_t* directoryOf(const std::uint32_t* row, std::size_t first) {
        return reinterpret_cast<const std::uint32_t*>(device().hostPointer(address(row, first)));
    }
};

TEST_F(MegakernelPagedKinds, EveryLayerThatOwnsItsStateGetsADirectoryWithPages) {
    fill(1, 0);
    const auto* tableA = static_cast<const std::uint32_t*>(lastLaunch().params.at(1));
    const auto* tableB = static_cast<const std::uint32_t*>(lastLaunch().params.at(2));
    const auto* dir0 = directoryOf(tableA, 3);
    const auto* dir1 = directoryOf(tableB, 5);
    EXPECT_NE(dir0, dir1);
    EXPECT_EQ(directoryOf(tableA + kTableAWords, 3), dir0) << "layer 2 uses the directory of layer 0";
    const auto page0 = dir0[0] | (std::uint64_t(dir0[1]) << 32);
    const auto page1 = dir1[0] | (std::uint64_t(dir1[1]) << 32);
    EXPECT_NE(page0, 0u);
    EXPECT_NE(page1, 0u);
    EXPECT_NE(page0, page1) << "the layers do not share pages";
}

TEST_F(MegakernelPagedKinds, TheContextGrowsByPagesForBothKinds) {
    fill(kPage, 0);
    fill(1, kPage);
    const auto* tableA = static_cast<const std::uint32_t*>(lastLaunch().params.at(1));
    const auto* tableB = static_cast<const std::uint32_t*>(lastLaunch().params.at(2));
    for (const auto* dir : {directoryOf(tableA, 3), directoryOf(tableB, 5)}) {
        EXPECT_NE(dir[0] | dir[1], 0u);
        EXPECT_NE(dir[2] | dir[3], 0u) << "position kPage is in the second page";
    }
}

TEST(MegakernelSessionHeader, AKindWithAHeaderWritesItsWordsInsteadOfTheKindId) {
    TempPackage dir(headerKindFixtureJson());
    auto loaded = load(dir);
    Session session(loaded.package);
    const std::vector<std::uint32_t> one{3};
    runStep(session, one.data(), 1, 0);
    const auto& table = loaded.device->launches.back().table;
    constexpr std::size_t kRow = 5;  // header word, wq (2 words), kv (2 words)
    EXPECT_EQ(table.at(0), kKindId) << "a kind without a header: its id";
    EXPECT_EQ(table.at(kRow), 9u) << "a kind with a header: its header words";
}

TEST(MegakernelSessionDecodeAlt, ADecodeStepFromThePositionOnRunsTheAlternativeKernel) {
    TempPackage dir(decodeAltFixtureJson());
    dir.write("npu5010_decode_alt.elf", "alt-elf");
    auto loaded = load(dir);
    Session session(loaded.package);
    const auto step = [&](std::size_t n, std::size_t pos) {
        const auto tokens = ids(static_cast<std::uint32_t>(pos), n);
        runStep(session, tokens.data(), n, pos);
        return loaded.device->launches.back().kernel;
    };
    EXPECT_EQ(step(1, 0), "decode");
    EXPECT_EQ(step(4, 1), "prefill");
    EXPECT_EQ(step(3, 5), "prefill");
    EXPECT_EQ(step(1, 8), "decode_alt") << "position 8 is where decode_alt starts";
    EXPECT_EQ(step(4, 9), "prefill") << "a prefill step is not a decode step";
    EXPECT_EQ(step(1, 13), "decode_alt");
}

TEST(MegakernelSessionDecodeAlt, TheLastTokenOfAStepThatOnlyFillsTheStateIsDecodedByThePositionOfThatToken) {
    TempPackage dir(
        replaceFirst(decodeAltFixtureJson(), R"("type":"llm",)", R"("type":"llm","prefill_kv_only":true,)"));
    dir.write("npu5010_decode_alt.elf", "alt-elf");
    auto loaded = load(dir);
    Session session(loaded.package);
    std::vector<float> logits(kVocab);
    const auto tokens = ids(0, 4);
    session.eval(tokens.data(), 4, 0, logits.data());  // positions 0..3, the last through decode: before from
    EXPECT_EQ(loaded.device->launches.back().kernel, "decode");
    session.eval(ids(4, 4).data(), 4, 4, logits.data());
    session.eval(ids(8, 2).data(), 2, 8, logits.data());  // the last token is at position 9
    EXPECT_EQ(loaded.device->launches.back().kernel, "decode_alt");
}

// ---- pipeline.long_rope: from position 6 on the kernels read rope_long.bin (every byte 0x5A) in place of the global
// embed

class MegakernelLongRope : public ::testing::Test {
protected:
    void SetUp() override {
        dir = std::make_unique<TempPackage>(longRopeFixtureJson());
        dir->write("rope_long.bin", std::string(64, static_cast<char>(0x5A)));
        loaded = load(*dir);
        session = std::make_unique<Session>(loaded.package);
    }
    MockDevice& device() {
        return *loaded.device;
    }
    void fill(std::size_t n, std::size_t pos) {
        const auto tokens = ids(static_cast<std::uint32_t>(pos), n);
        runStep(*session, tokens.data(), n, pos);
    }
    // Whether launch `i` was given the long table (params: the config, the layer table, then the global embed).
    bool longTable(std::size_t i) {
        return static_cast<const std::uint8_t*>(device().launches.at(i).params.at(2))[0] == 0x5A;
    }

    std::unique_ptr<TempPackage> dir;
    Loaded loaded;
    std::unique_ptr<Session> session;  // last: it goes before the package
};

TEST_F(MegakernelLongRope, ASequenceThatStaysShortReadsTheTableOfTheWeights) {
    fill(4, 0);
    fill(2, 4);  // 6 tokens: not more than `from`
    ASSERT_EQ(device().launches.size(), 2u);
    EXPECT_FALSE(longTable(0));
    EXPECT_FALSE(longTable(1));
}

TEST_F(MegakernelLongRope, ALengthKnownUpFrontSwitchesTheTableBeforeTheFirstToken) {
    session->expectLength(8);
    fill(4, 0);
    ASSERT_EQ(device().launches.size(), 1u) << "nothing to run again";
    EXPECT_TRUE(longTable(0));
}

TEST_F(MegakernelLongRope, ASequenceThatGrowsPastItRunsTheTokensHeldAgainWithTheLongTable) {
    fill(4, 0);
    fill(4, 4);  // 8 tokens: past 6
    ASSERT_EQ(device().launches.size(), 3u);
    EXPECT_FALSE(longTable(0));
    EXPECT_TRUE(longTable(1)) << "the run again";
    EXPECT_EQ(device().launches[1].config.at(kPositionWord), 0u);
    EXPECT_EQ(device().launches[1].config.at(kNTokensWord), 4u);
    EXPECT_EQ(std::vector<std::uint32_t>(device().launches[1].tokens.begin(), device().launches[1].tokens.begin() + 4),
              ids(0, 4))
        << "the tokens of the first step";
    EXPECT_TRUE(longTable(2));
    EXPECT_EQ(device().launches[2].config.at(kPositionWord), 4u);
    EXPECT_EQ(session->position(), 8u);
}

TEST_F(MegakernelLongRope, TheTokensHeldAreRunAgainInOneLaunch) {
    fill(4, 0);
    fill(2, 4);
    fill(1, 6);  // 7 tokens: past 6, six held
    ASSERT_EQ(device().launches.size(), 4u);
    EXPECT_EQ(device().launches[2].config.at(kPositionWord), 0u);
    EXPECT_EQ(device().launches[2].config.at(kNTokensWord), 6u);
    EXPECT_EQ(device().launches[3].kernel, "decode");
    EXPECT_EQ(device().launches[3].config.at(kPositionWord), 6u);
    EXPECT_TRUE(longTable(3));
}

TEST_F(MegakernelLongRope, ASeekBackKeepsTheLongTableAndAResetGoesBackToTheShortOne) {
    session->expectLength(8);
    fill(4, 0);
    fill(4, 4);
    session->seek(2);
    fill(1, 2);
    EXPECT_TRUE(longTable(device().launches.size() - 1))
        << "the cache of the first 2 tokens was made with the long table";
    session->reset();
    fill(1, 0);
    EXPECT_FALSE(longTable(device().launches.size() - 1));
    fill(4, 1);
    fill(2, 5);  // 7 tokens: crosses again, from a fresh history
    const auto& last = device().launches.back();
    EXPECT_EQ(last.config.at(kPositionWord), 5u);
    EXPECT_TRUE(longTable(device().launches.size() - 1));
}

// ---- model inputs beside the ids (io "input:<port>")

class MegakernelSessionInputs : public ::testing::Test {
protected:
    void SetUp() override {
        loaded = load(dir);
        session = std::make_unique<Session>(loaded.package);
    }
    // `n` rows of the input, each byte of row r set to its index + 1
    static std::vector<std::uint8_t> rows(std::size_t n) {
        std::vector<std::uint8_t> bytes(n * kInputWidth * 2);
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::uint8_t>(i + 1);
        }
        return bytes;
    }
    static StepInput withRows(const std::vector<std::uint32_t>& tokens, const std::vector<std::uint8_t>& block) {
        StepInput step(tokens.data());
        step.rows.push_back(block.data());
        return step;
    }

    TempPackage dir{inputFixtureJson()};
    Loaded loaded;
    std::unique_ptr<Session> session;  // last: it goes before the package
};

TEST_F(MegakernelSessionInputs, ADecodeStepWritesTheRowOfItsToken) {
    const auto block = rows(1);
    const auto tokens = ids(0, 1);
    runStep(*session, withRows(tokens, block), 1, 0);
    const auto& launch = loaded.device->launches.back();
    ASSERT_EQ(launch.kernel, "decode");
    EXPECT_EQ(std::memcmp(launch.params.at(kDecodeInputParam), block.data(), block.size()), 0);
}

TEST_F(MegakernelSessionInputs, APrefillStepWritesTheRowsOfEveryToken) {
    const auto block = rows(4);
    const auto tokens = ids(0, 4);
    runStep(*session, withRows(tokens, block), 4, 0);
    const auto& launch = loaded.device->launches.back();
    ASSERT_EQ(launch.kernel, "prefill");
    EXPECT_EQ(std::memcmp(launch.params.at(kPrefillInputParam), block.data(), block.size()), 0);
}

TEST_F(MegakernelSessionInputs, AStepWithoutTheRowsIsRefusedAndLaunchesNothing) {
    const auto tokens = ids(0, 1);
    EXPECT_THAT(refusal([&] {
                    runStep(*session, tokens.data(), 1, 0);
                }),
                HasSubstr("the step has 0 model inputs, the package takes 1"));
    EXPECT_TRUE(loaded.device->launches.empty());
}

TEST_F(MegakernelSessionInputs, AStepAsksForTheRowsFromItsTokenOn) {
    const auto block = rows(4);
    const auto tokens = ids(0, 4);
    const auto tail = withRows(tokens, block).from(3, loaded.package->manifest());
    EXPECT_EQ(tail.tokens, tokens.data() + 3);
    ASSERT_EQ(tail.rows.size(), 1u);
    EXPECT_EQ(tail.rows[0], block.data() + 3 * kInputWidth * 2);
}

TEST(MegakernelSessionNoIds, AStepOfRowsOnlyRunsWithoutTokens) {
    TempPackage dir{noIdsFixtureJson()};
    auto loaded = load(dir);
    Session session(loaded.package);
    std::vector<std::uint8_t> block(4 * kInputWidth * 2);
    for (std::size_t i = 0; i < block.size(); ++i) {
        block[i] = static_cast<std::uint8_t>(i + 1);
    }
    StepInput prefill(nullptr);
    prefill.rows.push_back(block.data());
    runStep(session, prefill, 4, 0);
    auto* launch = &loaded.device->launches.back();
    ASSERT_EQ(launch->kernel, "prefill");
    EXPECT_EQ(std::memcmp(launch->params.at(kDecodeInputParam), block.data(), block.size()), 0);
    StepInput decode(nullptr);
    decode.rows.push_back(block.data() + 3 * kInputWidth * 2);
    runStep(session, decode, 1, 4);
    launch = &loaded.device->launches.back();
    ASSERT_EQ(launch->kernel, "decode");
    EXPECT_EQ(std::memcmp(launch->params.at(kDecodeInputParam), block.data() + 3 * kInputWidth * 2, kInputWidth * 2), 0);
    EXPECT_EQ(session.position(), 5u);
}

TEST(MegakernelSessionInputsAlt, TheDecodeAltKernelGetsTheRowToo) {
    TempPackage dir{decodeAltFixtureJson(inputFixtureJson())};
    dir.write("npu5010_decode_alt.elf", "alt-elf");
    auto loaded = load(dir);
    Session session(loaded.package);
    const auto first = ids(0, 8);
    std::vector<std::uint8_t> prefillRows(8 * kInputWidth * 2, 0x11);
    StepInput prefill(first.data());
    prefill.rows.push_back(prefillRows.data());
    runStep(session, prefill, 8, 0);
    const auto next = ids(8, 1);
    const std::vector<std::uint8_t> row(kInputWidth * 2, 0x22);
    StepInput decode(next.data());
    decode.rows.push_back(row.data());
    runStep(session, decode, 1, 8);
    const auto& launch = loaded.device->launches.back();
    ASSERT_EQ(launch.kernel, "decode_alt");
    EXPECT_EQ(std::memcmp(launch.params.at(kDecodeInputParam), row.data(), row.size()), 0);
}

}  // namespace
}  // namespace intel_npu::megakernel::test
