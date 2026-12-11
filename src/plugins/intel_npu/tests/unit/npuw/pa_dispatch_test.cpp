// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Unit tests for the PA dispatch-contract validation (ov::npuw::pa). The
// contract is a pure function over the parsed control tensors, so the tests
// construct Dispatch values directly and assert on the specific violation
// each malformed dispatch must report.

#include "pa_dispatch.hpp"

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"

namespace {

using ov::npuw::pa::ChunkRun;
using ov::npuw::pa::Dispatch;
using ov::npuw::pa::plan_chunks;
using ov::npuw::pa::validate_dispatch;

// A well-formed two-subsequence dispatch: 4 + 2 scheduled tokens on top of
// 0 / 6 past tokens, a covering block table (block_size 4) and one sampled
// token per subsequence.
Dispatch make_valid_dispatch() {
    Dispatch d;
    d.past_lens = {0, 6};
    d.subsequence_begins = {0, 4, 6};
    d.block_indices = {0, 1, 2};
    d.block_indices_begins = {0, 1, 3};
    d.sampled_tokens_indices = {3, 5};
    d.max_context_len = 8;
    d.input_ids_size = 6;
    d.position_ids_token_count = 6;
    d.has_block_table = true;
    d.has_sampled_tokens = true;
    return d;
}

constexpr std::size_t kBlockSize = 4u;

void expect_violation(const Dispatch& d, const std::string& what, std::size_t block_size = kBlockSize) {
    try {
        validate_dispatch(d, block_size, 0u);
        FAIL() << "expected a dispatch-contract violation: " << what;
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find(what), std::string::npos) << ex.what();
    }
}

TEST(PADispatchContract, ValidDispatchPasses) {
    EXPECT_NO_THROW(validate_dispatch(make_valid_dispatch(), kBlockSize, 0u));
}

TEST(PADispatchContract, TokenAndSequenceCountsDerive) {
    const auto d = make_valid_dispatch();
    EXPECT_EQ(d.tokens(), 6);
    EXPECT_EQ(d.sequences(), 2);
}

// input_ids is absent on embedding-input models; -1 skips the cross-check.
TEST(PADispatchContract, AbsentInputIdsIsLegal) {
    auto d = make_valid_dispatch();
    d.input_ids_size = -1;
    EXPECT_NO_THROW(validate_dispatch(d, kBlockSize, 0u));
}

TEST(PADispatchContract, InputIdsSizeMismatchRejected) {
    auto d = make_valid_dispatch();
    d.input_ids_size = 5;
    expect_violation(d, "input_ids size != subsequence_begins token count");
}

TEST(PADispatchContract, PositionIdsCountMismatchRejected) {
    auto d = make_valid_dispatch();
    d.position_ids_token_count = 7;
    expect_violation(d, "position_ids last dim != subsequence_begins token count");
}

TEST(PADispatchContract, SubsequenceBeginsSizeMismatchRejected) {
    auto d = make_valid_dispatch();
    d.past_lens = {0};  // now sub.size() != past.size() + 1
    expect_violation(d, "subsequence_begins size != past_lens size + 1");
}

TEST(PADispatchContract, SubsequenceBeginsMustStartAtZero) {
    auto d = make_valid_dispatch();
    d.subsequence_begins = {1, 4, 6};
    expect_violation(d, "subsequence_begins does not start at 0");
}

TEST(PADispatchContract, SubsequenceBeginsMustStrictlyIncrease) {
    auto d = make_valid_dispatch();
    d.subsequence_begins = {0, 4, 4};
    d.input_ids_size = 4;
    d.position_ids_token_count = 4;
    d.sampled_tokens_indices = {3, 3};
    expect_violation(d, "subsequence_begins is not strictly increasing");
}

TEST(PADispatchContract, NegativePastLenRejected) {
    auto d = make_valid_dispatch();
    d.past_lens = {0, -1};
    expect_violation(d, "negative past_lens entry");
}

TEST(PADispatchContract, MaxContextLenMustBoundEveryContext) {
    auto d = make_valid_dispatch();
    d.max_context_len = 7;  // subsequence 1 context is 6 past + 2 scheduled = 8
    expect_violation(d, "max_context_len < a subsequence's context length");
}

TEST(PADispatchContract, BlockIndicesBeginsMustBePrefixSum) {
    auto d = make_valid_dispatch();
    d.block_indices_begins = {0, 1, 2};  // back() != block_indices.size()
    expect_violation(d, "block_indices_begins is not a prefix-sum over block_indices");
}

TEST(PADispatchContract, BlocksMustCoverEachContext) {
    auto d = make_valid_dispatch();
    d.block_indices = {0, 1};
    d.block_indices_begins = {0, 1, 2};  // one block (4 slots) for a context of 8
    expect_violation(d, "block_indices do not cover a subsequence's context");
}

// A block_size of 0 means the cache geometry is still dynamic; coverage is
// not checked, everything else still is.
TEST(PADispatchContract, DynamicBlockSizeSkipsCoverageOnly) {
    auto d = make_valid_dispatch();
    d.block_indices = {0};
    d.block_indices_begins = {0, 0, 1};
    EXPECT_NO_THROW(validate_dispatch(d, 0u, 0u));
    d.max_context_len = 7;
    expect_violation(d, "max_context_len < a subsequence's context length", 0u);
}

TEST(PADispatchContract, AbsentBlockTableSkipsBlockChecks) {
    auto d = make_valid_dispatch();
    d.has_block_table = false;
    d.block_indices.clear();
    d.block_indices_begins.clear();
    EXPECT_NO_THROW(validate_dispatch(d, kBlockSize, 0u));
}

// An empty selection is legal (intermediate prefill chunks gather nothing).
TEST(PADispatchContract, EmptySampledTokensIsLegal) {
    auto d = make_valid_dispatch();
    d.sampled_tokens_indices.clear();
    EXPECT_NO_THROW(validate_dispatch(d, kBlockSize, 0u));
}

TEST(PADispatchContract, SampledTokensOutOfRangeRejected) {
    auto d = make_valid_dispatch();
    d.sampled_tokens_indices = {6};
    expect_violation(d, "sampled_tokens_indices out of token range");
}

TEST(PADispatchContract, TokenTypesCountMismatchRejected) {
    auto d = make_valid_dispatch();
    d.token_type_ids.assign(static_cast<std::size_t>(d.tokens() + 1), 0);
    EXPECT_THROW(validate_dispatch(d, kBlockSize, 0u), ov::Exception);
}

TEST(PADispatchContract, ViolationNamesTheDispatch) {
    auto d = make_valid_dispatch();
    d.past_lens = {0, -1};
    try {
        validate_dispatch(d, kBlockSize, 7u);
        FAIL() << "expected a dispatch-contract violation";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("PA dispatch #7"), std::string::npos) << ex.what();
    }
}

// A dispatch shaped as N subsequences of the given scheduled lengths; only the
// fields plan_chunks reads are populated.
Dispatch make_dispatch_of(const std::vector<int32_t>& seq_lens) {
    Dispatch d;
    d.subsequence_begins = {0};
    for (const auto len : seq_lens) {
        d.past_lens.push_back(0);
        d.subsequence_begins.push_back(d.subsequence_begins.back() + len);
    }
    return d;
}

// The variants of the front-end.
const std::vector<std::size_t> kChunkSizes = {1024u, 128u, 8u, 4u, 1u};

// The runs as {first token, size} pairs, for comparison.
std::vector<std::pair<int64_t, std::size_t>> runs_of(const std::vector<int32_t>& seq_lens,
                                                     const std::vector<std::size_t>& chunk_sizes = kChunkSizes) {
    std::vector<std::pair<int64_t, std::size_t>> runs;
    for (const auto& run : plan_chunks(make_dispatch_of(seq_lens), chunk_sizes)) {
        runs.emplace_back(run.first, run.size);
    }
    return runs;
}

using Runs = std::vector<std::pair<int64_t, std::size_t>>;

TEST(PAChunkPlan, SingleSequenceDecodeIsOneRunOfOneToken) {
    EXPECT_EQ(runs_of({1}), (Runs{{0, 1}}));
}

// A decode batch is one run of tokens: 13 one-token sequences go 8 + 4 + 1.
TEST(PAChunkPlan, DecodeBatchRunsTheLargestVariantsThatFit) {
    EXPECT_EQ(runs_of(std::vector<int32_t>(13, 1)), (Runs{{0, 8}, {8, 4}, {12, 1}}));
}

TEST(PAChunkPlan, PrefillEndsWithTheSmallerVariants) {
    EXPECT_EQ(runs_of({130}), (Runs{{0, 128}, {128, 1}, {129, 1}}));
    EXPECT_EQ(runs_of({1036}), (Runs{{0, 1024}, {1024, 8}, {1032, 4}}));
}

// A prefill splits the decode batches around it, which run apart.
TEST(PAChunkPlan, PrefillAndDecodeBatchesRunApart) {
    EXPECT_EQ(runs_of({1, 1, 5, 1}), (Runs{{0, 1}, {1, 1}, {2, 4}, {6, 1}, {7, 1}}));
}

TEST(PAChunkPlan, NoTokensNoRuns) {
    EXPECT_TRUE(runs_of({}).empty());
}

TEST(PAChunkPlan, NeedsAOneTokenVariant) {
    EXPECT_THROW(plan_chunks(make_dispatch_of({3}), {8u, 4u}), ov::Exception);
}

// A dispatch of `seq_lens` text tokens, with image runs as [begin, end) token pairs.
Dispatch make_dispatch_with_images(const std::vector<int32_t>& seq_lens,
                                   const std::vector<std::pair<int64_t, int64_t>>& image_runs) {
    auto d = make_dispatch_of(seq_lens);
    d.token_type_ids.assign(static_cast<std::size_t>(d.tokens()), 0);
    for (const auto& [begin, end] : image_runs) {
        std::fill(d.token_type_ids.begin() + begin, d.token_type_ids.begin() + end, 1);
    }
    return d;
}

const std::vector<std::size_t> kImageChunkSizes = {16u, 4u, 1u};

Runs runs_with_images(const std::vector<int32_t>& seq_lens,
                      const std::vector<std::pair<int64_t, int64_t>>& image_runs,
                      const std::vector<std::size_t>& chunk_sizes = kImageChunkSizes) {
    Runs runs;
    for (const auto& run : plan_chunks(make_dispatch_with_images(seq_lens, image_runs), chunk_sizes)) {
        EXPECT_FALSE(run.splits_image_run) << "the run at " << run.first << " splits an image run";
        runs.emplace_back(run.first, run.size);
    }
    return runs;
}

// The 16-token run would end inside [14, 18). From 14, a 4-token run holds the image run.
TEST(PAChunkPlan, EndsARunBeforeAnImageRunAVariantHolds) {
    EXPECT_EQ(runs_with_images({20}, {{14, 18}}), (Runs{{0, 4}, {4, 16}}));
}

// Ending the first run before [7, 10) lands it inside [3, 5), so it ends before that image run too.
TEST(PAChunkPlan, EndsARunBeforeAnEarlierImageRunAsWell) {
    const auto d = make_dispatch_with_images({16}, {{3, 5}, {7, 10}});
    int64_t end = 0;
    for (const auto& run : plan_chunks(d, {8u, 4u, 1u})) {
        EXPECT_FALSE(run.splits_image_run);
        EXPECT_EQ(run.first, end);
        end += static_cast<int64_t>(run.size);
        EXPECT_FALSE(end < 16 && d.token_type_ids[end - 1] != 0 && d.token_type_ids[end] != 0)
            << "a run ends inside an image run at " << end;
    }
    EXPECT_EQ(end, 16);
}

TEST(PAChunkPlan, SplitsAnImageRunNoVariantHolds) {
    const auto runs = plan_chunks(make_dispatch_with_images({20}, {{2, 20}}), kImageChunkSizes);
    ASSERT_EQ(runs.size(), 2u);
    EXPECT_EQ(runs[0].size, 16u);
    EXPECT_TRUE(runs[0].splits_image_run);
    EXPECT_EQ(runs[1].size, 4u);
}

// The image run [34, 38) of the second subsequence is [14, 18) within it.
TEST(PAChunkPlan, ReadsTheTokenTypesOfItsSubsequence) {
    EXPECT_EQ(runs_with_images({20, 20}, {{34, 38}}), (Runs{{0, 16}, {16, 4}, {20, 4}, {24, 16}}));
}

}  // namespace
