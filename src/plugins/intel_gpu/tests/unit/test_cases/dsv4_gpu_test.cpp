// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <random>
#include <vector>

#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_compressor.hpp"
#include "openvino/op/dsv4_indexer.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/reference/dsv4.hpp"
#include "openvino/runtime/core.hpp"
#include "test_utils.h"

using namespace ov::op::internal;
using namespace ::tests;

namespace {

using Mode = DSV4IndexerConfig::CandidateMode;

std::vector<float> random_values(size_t n, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v)
        x = dist(gen);
    return v;
}

ov::Tensor f32(const ov::Shape& shape, const std::vector<float>& v) {
    ov::Tensor t(ov::element::f32, shape);
    OPENVINO_ASSERT(t.get_size() == v.size());
    std::copy(v.begin(), v.end(), t.data<float>());
    return t;
}

ov::Tensor i32(const ov::Shape& shape, const std::vector<int32_t>& v) {
    ov::Tensor t(ov::element::i32, shape);
    OPENVINO_ASSERT(t.get_size() == v.size());
    std::copy(v.begin(), v.end(), t.data<int32_t>());
    return t;
}

std::vector<ov::Tensor> run(const std::shared_ptr<ov::Node>& op, const std::vector<ov::Tensor>& inputs) {
    ov::ParameterVector params;
    ov::OutputVector args;
    for (const auto& t : inputs) {
        ov::PartialShape shape(t.get_shape());
        for (size_t d = 0; d + 1 < shape.size(); ++d)
            shape[d] = ov::Dimension::dynamic();
        params.push_back(std::make_shared<ov::op::v0::Parameter>(t.get_element_type(), shape));
        args.push_back(params.back());
    }
    const auto node = op->clone_with_new_inputs(args);
    auto model = std::make_shared<ov::Model>(node->outputs(), params);
    ov::Core core;
    auto compiled = core.compile_model(model, get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32));
    auto request = compiled.create_infer_request();
    for (size_t i = 0; i < inputs.size(); ++i)
        request.set_input_tensor(i, inputs[i]);
    request.infer();
    std::vector<ov::Tensor> outputs;
    for (size_t i = 0; i < node->get_output_size(); ++i) {
        const auto out = request.get_output_tensor(i);
        ov::Tensor copy(out.get_element_type(), out.get_shape());
        out.copy_to(copy);
        outputs.push_back(copy);
    }
    return outputs;
}

// Placeholder inputs of the right rank for clone_with_new_inputs.
ov::OutputVector placeholders(const std::vector<ov::Tensor>& inputs) {
    ov::OutputVector args;
    for (const auto& t : inputs)
        args.push_back(std::make_shared<ov::op::v0::Parameter>(t.get_element_type(), t.get_shape()));
    return args;
}

void expect_near(const ov::Tensor& actual, const std::vector<float>& expected, float tolerance = 1e-4f) {
    ASSERT_EQ(actual.get_size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        ASSERT_NEAR(actual.data<float>()[i], expected[i], tolerance) << "at " << i;
}

void expect_equal(const ov::Tensor& actual, const std::vector<int32_t>& expected) {
    ASSERT_EQ(actual.get_size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        ASSERT_EQ(actual.data<int32_t>()[i], expected[i]) << "at " << i;
}

// Two sequences, past 29 + 5 tokens and 0 + 3 tokens, over scrambled pages of 16 tokens (the GPU page).
struct Paging {
    std::vector<int32_t> past{29, 0}, tokens{5, 3}, begins{0, 5, 8};
    std::vector<std::vector<int32_t>> tables{{2, 0, 4}, {1}};
    size_t page = 16, blocks = 5;

    size_t total_tokens() const {
        return static_cast<size_t>(begins.back());
    }
    std::vector<ov::Tensor> tensors() const {
        std::vector<int32_t> flat, flat_begins{0};
        for (const auto& t : tables) {
            flat.insert(flat.end(), t.begin(), t.end());
            flat_begins.push_back(static_cast<int32_t>(flat.size()));
        }
        return {i32({past.size()}, past), i32({begins.size()}, begins), i32({flat.size()}, flat), i32({flat_begins.size()}, flat_begins)};
    }
    // Row of a cache with `per_page` rows per page that holds the token `position` of sequence s.
    size_t row(size_t s, int64_t position, size_t per_page) const {
        const auto p = static_cast<size_t>(position);
        return static_cast<size_t>(tables[s][p / page]) * per_page + (p % page) * per_page / page;
    }
    size_t rows_of(size_t s, int64_t ratio) const {
        return static_cast<size_t>((past[s] + tokens[s]) / ratio);
    }
    size_t new_rows_of(size_t s, int64_t ratio) const {
        return rows_of(s, ratio) - static_cast<size_t>(past[s] / ratio);
    }
};

}  // namespace

static void check_compressor(size_t tokens, size_t carried) {
    const size_t batch = 2, width = 3;
    const int64_t ratio = 2;
    const auto kv = random_values(batch * tokens * width, 1), score = random_values(batch * tokens * width, 2),
               carry = random_values(batch * carried * 2 * width, 3);
    std::vector<int32_t> positions;
    for (size_t b = 0; b < batch; ++b)
        for (size_t t = 0; t < tokens; ++t)
            positions.push_back(static_cast<int32_t>(7 + 3 * b + t));
    const std::vector<ov::Tensor> inputs{f32({batch, tokens, width}, kv),
                                         f32({batch, tokens, width}, score),
                                         i32({batch, tokens}, positions),
                                         f32({batch, carried, 2 * width}, carry)};
    const auto out = run(std::make_shared<DSV4Compressor>(placeholders(inputs), ratio), inputs);
    std::vector<float> rows, rest;
    std::vector<int32_t> row_positions;
    for (size_t b = 0; b < batch; ++b) {
        std::vector<float> r, c;
        std::vector<int32_t> p;
        ov::reference::dsv4::compress(kv.data() + b * tokens * width,
                                      score.data() + b * tokens * width,
                                      tokens,
                                      width,
                                      positions[b * tokens],
                                      carry.data() + b * carried * 2 * width,
                                      carried,
                                      ratio,
                                      r,
                                      p,
                                      c);
        rows.insert(rows.end(), r.begin(), r.end());
        row_positions.insert(row_positions.end(), p.begin(), p.end());
        rest.insert(rest.end(), c.begin(), c.end());
    }
    expect_near(out[0], rows);
    expect_equal(out[1], row_positions);
    expect_near(out[2], rest);
}

TEST(dsv4_gpu_test, compressor_pools_rows_and_carries_the_rest) {
    check_compressor(5, 1);
}

TEST(dsv4_gpu_test, compressor_without_rows_still_carries) {
    check_compressor(1, 0);
}

TEST(dsv4_gpu_test, paged_compressor_pools_rows_completed_in_the_cache) {
    const Paging paging;
    const size_t width = 3, n = paging.total_tokens();
    const int64_t ratio = 2;
    const auto kv = random_values(n * width, 4), score = random_values(n * width, 5);
    auto cache = random_values(paging.blocks * paging.page * 2 * width, 6);
    std::vector<float> rows;
    std::vector<int32_t> row_positions;
    for (size_t s = 0; s < 2; ++s) {
        const auto past = paging.past[s];
        const size_t carried = static_cast<size_t>(past % ratio);
        std::vector<float> carry;
        for (int64_t p = past - static_cast<int64_t>(carried); p < past; ++p) {
            const auto* row = cache.data() + paging.row(s, p, paging.page) * 2 * width;
            carry.insert(carry.end(), row, row + 2 * width);
        }
        std::vector<float> r, c;
        std::vector<int32_t> p;
        const auto first = static_cast<size_t>(paging.begins[s]) * width;
        ov::reference::dsv4::compress(kv.data() + first,
                                      score.data() + first,
                                      static_cast<size_t>(paging.tokens[s]),
                                      width,
                                      past,
                                      carry.data(),
                                      carried,
                                      ratio,
                                      r,
                                      p,
                                      c);
        rows.insert(rows.end(), r.begin(), r.end());
        row_positions.insert(row_positions.end(), p.begin(), p.end());
    }
    std::vector<ov::Tensor> inputs{f32({n, width}, kv), f32({n, width}, score)};
    for (auto& t : paging.tensors())
        inputs.push_back(t);
    inputs.push_back(f32({paging.blocks, 1, paging.page, 2 * width}, cache));
    const auto out = run(std::make_shared<PagedDSV4Compressor>(placeholders(inputs), ratio), inputs);
    expect_near(out[0], rows);
    expect_equal(out[1], row_positions);
}

class dsv4_indexer_gpu_test : public ::testing::TestWithParam<Mode> {};

TEST_P(dsv4_indexer_gpu_test, dense_selects_top_visible_rows) {
    const size_t tokens = 3, heads = 2, dim = 4, rows = 6, width = 1 + dim;
    DSV4IndexerConfig config;
    config.key_offset = 1;
    config.ratio = 2;
    config.top_k = 3;
    config.candidate_mode = GetParam();
    config.candidate_block = 2;
    config.candidate_top_k = 2;
    const auto q = random_values(tokens * heads * dim, 7), w = random_values(tokens * heads, 8), comp = random_values(rows * width, 9);
    const std::vector<int32_t> positions{6, 9, 11}, candidates{2, 0, 1, -1, 0, 2};
    std::vector<ov::Tensor> inputs{f32({1, tokens, heads, dim}, q), f32({1, tokens, heads}, w), f32({1, rows, width}, comp), i32({1, tokens}, positions)};
    if (config.candidate_mode == Mode::restrict)
        inputs.push_back(i32({1, tokens, 2}, candidates));
    const auto out = run(std::make_shared<DSV4Indexer>(placeholders(inputs), config), inputs);
    ov::reference::dsv4::IndexerParams p{config.key_offset, config.ratio, config.top_k, static_cast<int>(config.candidate_mode), 2, 2};
    std::vector<int32_t> selected, picked;
    ov::reference::dsv4::indexer(q.data(), w.data(), tokens, heads, dim, comp.data(), rows, width, positions.data(), candidates.data(), p, selected, picked);
    expect_equal(out[0], selected);
    if (config.candidate_mode == Mode::select)
        expect_equal(out[1], picked);
}

TEST_P(dsv4_indexer_gpu_test, paged_reads_cached_and_new_rows) {
    const Paging paging;
    const size_t heads = 2, dim = 4, width = 1 + dim, n = paging.total_tokens();
    DSV4IndexerConfig config;
    config.key_offset = 1;
    config.ratio = 2;
    config.top_k = 3;
    config.candidate_mode = GetParam();
    config.candidate_block = 2;
    config.candidate_top_k = 2;
    const size_t per_page = paging.page / 2;
    for (const bool with_new_rows : {true, false}) {
        const auto q = random_values(n * heads * dim, 10), w = random_values(n * heads, 11);
        auto cache = random_values(paging.blocks * per_page * width, 12);
        std::vector<float> fresh;
        std::vector<std::vector<float>> all_rows(2);
        for (size_t s = 0; s < 2; ++s) {
            const auto cached = static_cast<size_t>(paging.past[s] / config.ratio);
            const auto extra = random_values(paging.new_rows_of(s, config.ratio) * width, 13 + static_cast<uint32_t>(s));
            for (size_t c = 0; c < paging.rows_of(s, config.ratio); ++c) {
                float* slot = cache.data() + paging.row(s, static_cast<int64_t>(c) * config.ratio, per_page) * width;
                if (c >= cached) {
                    const float* row = extra.data() + (c - cached) * width;
                    if (!with_new_rows)
                        std::copy(row, row + width, slot);
                    all_rows[s].insert(all_rows[s].end(), row, row + width);
                } else {
                    all_rows[s].insert(all_rows[s].end(), slot, slot + width);
                }
            }
            if (with_new_rows)
                fresh.insert(fresh.end(), extra.begin(), extra.end());
        }
        std::vector<int32_t> candidates;
        for (size_t i = 0; i < n; ++i)
            candidates.insert(candidates.end(), {static_cast<int32_t>(i % 3), i % 2 ? -1 : 0});
        std::vector<ov::Tensor> inputs{f32({n, heads, dim}, q), f32({n, heads}, w)};
        for (auto& t : paging.tensors())
            inputs.push_back(t);
        inputs.push_back(f32({paging.blocks, 1, per_page, width}, cache));
        inputs.push_back(f32({fresh.size() / width, width}, fresh));
        if (config.candidate_mode == Mode::restrict)
            inputs.push_back(i32({n, 2}, candidates));
        const auto out = run(std::make_shared<PagedDSV4Indexer>(placeholders(inputs), config), inputs);
        ov::reference::dsv4::IndexerParams p{config.key_offset, config.ratio, config.top_k, static_cast<int>(config.candidate_mode), 2, 2};
        std::vector<int32_t> selected, picked;
        for (size_t s = 0; s < 2; ++s) {
            const auto first = static_cast<size_t>(paging.begins[s]);
            const auto t = static_cast<size_t>(paging.tokens[s]);
            std::vector<int32_t> positions(t);
            for (size_t i = 0; i < t; ++i)
                positions[i] = paging.past[s] + static_cast<int32_t>(i);
            std::vector<int32_t> sel, cand;
            ov::reference::dsv4::indexer(q.data() + first * heads * dim,
                                         w.data() + first * heads,
                                         t,
                                         heads,
                                         dim,
                                         all_rows[s].data(),
                                         paging.rows_of(s, config.ratio),
                                         width,
                                         positions.data(),
                                         candidates.data() + first * 2,
                                         p,
                                         sel,
                                         cand);
            selected.insert(selected.end(), sel.begin(), sel.end());
            picked.insert(picked.end(), cand.begin(), cand.end());
        }
        expect_equal(out[0], selected);
        if (config.candidate_mode == Mode::select)
            expect_equal(out[1], picked);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, dsv4_indexer_gpu_test, ::testing::Values(Mode::none, Mode::select, Mode::restrict));

class dsv4_attention_gpu_test : public ::testing::TestWithParam<int64_t> {};

TEST_P(dsv4_attention_gpu_test, dense_attends_window_selected_rows_and_sink) {
    const int64_t ratio = GetParam();
    const size_t heads = 2, dim = 4, past = 3, tokens = 2, width = dim + 2;
    const size_t rows = ratio ? 2 : 0, picks = ratio ? 3 : 0;
    DSV4AttentionConfig config;
    config.scale = 0.7f;
    config.window = 2;
    config.ratio = ratio;
    const auto q = random_values(tokens * heads * dim, 20), kv = random_values(tokens * dim, 21), raw = random_values(past * dim, 22),
               comp = random_values(rows * width, 23), sinks = random_values(heads, 24);
    const std::vector<int32_t> positions{3, 4};
    std::vector<int32_t> selected = ratio ? std::vector<int32_t>{1, 0, 1, -1, 1, 0} : std::vector<int32_t>{};
    const std::vector<ov::Tensor> inputs{f32({1, tokens, heads, dim}, q),
                                         f32({1, tokens, dim}, kv),
                                         f32({1, past, dim}, raw),
                                         f32({1, rows, width}, comp),
                                         i32({1, tokens, picks}, selected),
                                         f32({heads}, sinks),
                                         i32({1, tokens}, positions)};
    const auto out = run(std::make_shared<DSV4Attention>(placeholders(inputs), config), inputs);
    std::vector<float> all_raw(raw);
    all_raw.insert(all_raw.end(), kv.begin(), kv.end());
    std::vector<float> expected(tokens * heads * dim);
    ov::reference::dsv4::attention(q.data(),
                                   tokens,
                                   heads,
                                   dim,
                                   all_raw.data(),
                                   past + tokens,
                                   comp.data(),
                                   rows,
                                   width,
                                   selected.data(),
                                   picks,
                                   sinks.data(),
                                   positions.data(),
                                   config.scale,
                                   config.window,
                                   ratio,
                                   expected.data());
    expect_near(out[0], expected);
    expect_near(out[1], all_raw);
}

TEST_P(dsv4_attention_gpu_test, paged_attends_cached_and_new_keys) {
    const int64_t ratio = GetParam();
    const Paging paging;
    const size_t heads = 2, dim = 4, width = dim + 2, n = paging.total_tokens(), picks = ratio ? 3 : 0;
    const size_t per_page = ratio ? paging.page / static_cast<size_t>(ratio) : 1;
    DSV4AttentionConfig config;
    config.scale = 0.6f;
    config.window = 3;
    config.ratio = ratio;
    const auto q = random_values(n * heads * dim, 30), kv = random_values(n * dim, 31), sinks = random_values(heads, 32);
    auto raw = random_values(paging.blocks * paging.page * dim, 33);
    auto comp = ratio ? random_values(paging.blocks * per_page * width, 34) : std::vector<float>{};
    std::vector<float> fresh;
    std::vector<std::vector<float>> all_raw(2), all_rows(2);
    std::vector<int32_t> selected;
    for (size_t s = 0; s < 2; ++s) {
        for (int32_t p = 0; p < paging.past[s]; ++p) {
            const float* row = raw.data() + paging.row(s, p, paging.page) * dim;
            all_raw[s].insert(all_raw[s].end(), row, row + dim);
        }
        const float* own = kv.data() + static_cast<size_t>(paging.begins[s]) * dim;
        all_raw[s].insert(all_raw[s].end(), own, own + static_cast<size_t>(paging.tokens[s]) * dim);
        if (ratio) {
            const auto cached = static_cast<size_t>(paging.past[s] / ratio);
            for (size_t c = 0; c < cached; ++c) {
                const float* row = comp.data() + paging.row(s, static_cast<int64_t>(c) * ratio, per_page) * width;
                all_rows[s].insert(all_rows[s].end(), row, row + width);
            }
            const auto extra = random_values(paging.new_rows_of(s, ratio) * width, 35 + static_cast<uint32_t>(s));
            fresh.insert(fresh.end(), extra.begin(), extra.end());
            all_rows[s].insert(all_rows[s].end(), extra.begin(), extra.end());
            for (int32_t t = 0; t < paging.tokens[s]; ++t)
                selected.insert(selected.end(), {static_cast<int32_t>(t % 4), -1, 0});
        }
    }
    std::vector<ov::Tensor> inputs{f32({n, heads, dim}, q), f32({n, dim}, kv)};
    for (auto& t : paging.tensors())
        inputs.push_back(t);
    inputs.push_back(f32({paging.blocks, 1, paging.page, dim}, raw));
    inputs.push_back(ratio ? f32({paging.blocks, 1, per_page, width}, comp) : f32({0, 1, paging.page, width}, {}));
    inputs.push_back(f32({fresh.size() / width, width}, fresh));
    inputs.push_back(i32({n, picks}, selected));
    inputs.push_back(f32({heads}, sinks));
    const auto out = run(std::make_shared<PagedDSV4Attention>(placeholders(inputs), config), inputs);
    std::vector<float> expected;
    for (size_t s = 0; s < 2; ++s) {
        const auto t = static_cast<size_t>(paging.tokens[s]);
        const auto first = static_cast<size_t>(paging.begins[s]);
        std::vector<int32_t> positions(t);
        for (size_t i = 0; i < t; ++i)
            positions[i] = paging.past[s] + static_cast<int32_t>(i);
        std::vector<float> o(t * heads * dim);
        ov::reference::dsv4::attention(q.data() + first * heads * dim,
                                       t,
                                       heads,
                                       dim,
                                       all_raw[s].data(),
                                       all_raw[s].size() / dim,
                                       all_rows[s].data(),
                                       all_rows[s].size() / width,
                                       width,
                                       selected.data() + first * picks,
                                       picks,
                                       sinks.data(),
                                       positions.data(),
                                       config.scale,
                                       config.window,
                                       ratio,
                                       o.data());
        expected.insert(expected.end(), o.begin(), o.end());
    }
    expect_near(out[0], expected);
}

INSTANTIATE_TEST_SUITE_P(smoke, dsv4_attention_gpu_test, ::testing::Values(int64_t{0}, int64_t{2}));
