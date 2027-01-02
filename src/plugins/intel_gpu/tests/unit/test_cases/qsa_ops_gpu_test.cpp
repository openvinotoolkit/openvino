// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Unit tests for the split PagedQSAIndexer/SparsePA and QSAIndexer/SparseSDPA primitives.
// Topologies are built directly at the cldnn primitive level.
//
// Covered:
//  - Paged and dense indexer + attention pairs against a CPU reference, both with toy
//    dims and with a large GQA shape: H_iq=4, D_idx=128,
//    H_ik=1, r=4, budget 2048 tokens (block_topk=512), rotary 64, Hq=24, Hkv=2, Dh=256,
//    page 16. The GPU's top-k selection is validated against the reference scores with
//    an fp16 tolerance, and the attention output is then compared using that selection,
//    so near-tied top-k boundaries cannot make the test flaky.
//  - Non-sequential (mRoPE-like) positions, which exercise index_block_rope_cache.
//  - Dedicated precision/numerical-stability stress tests: large-magnitude activations,
//    a single dominant-outlier channel (stresses RMSNorm's sum-of-squares reduction),
//    and long-context accumulation (many blocks/softmax terms). The CPU reference
//    quantizes every input through the SAME f16 round-trip the GPU sees (`make_f16`),
//    so the measured error reflects kernel compute precision, not input quantization
//    noise; every comparison asserts finiteness and prints a `QSA_PRECISION` line
//    (max/mean absolute and relative error) for inspection.
//  - Host-level op validation and plugin-level rejection of unsupported configs.
//  - DISABLED_ performance tests that print per-op timings, run with:
//      ov_gpu_unit_tests --gtest_also_run_disabled_tests --gtest_filter='*qsa_ops_perf*'

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/paged_qsa_indexer.hpp>
#include <intel_gpu/primitives/qsa_indexer.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/sparse_pa.hpp>
#include <intel_gpu/primitives/sparse_sdpa.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <openvino/op/add.hpp>
#include <openvino/op/assign.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/paged_sparse_attention.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/power.hpp>
#include <openvino/op/qsa_prepare.hpp>
#include <openvino/op/read_value.hpp>
#include <openvino/op/reduce_mean.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/sparse_attention.hpp>
#include <openvino/op/sparse_attention_indexer.hpp>
#include <openvino/op/sqrt.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <openvino/op/util/variable.hpp>
#include <openvino/op/variadic_split.hpp>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/paged_qsa_indexer.hpp"
#include "openvino/op/qsa_indexer.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "primitive_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

using PagedIn = ov::op::internal::PagedQSAIndexer::InputIdx;
using DenseIdxIn = ov::op::internal::QSAIndexer::InputIdx;
using SparsePAIn = cldnn::sparse_pa::InputIdx;
using SparseSDPAIn = ov::intel_gpu::op::SparseSDPA::InputIdx;

/// The QSA ops run on the OpenCL implementation, which needs the Intel subgroup extensions.
bool qsa_ops_available() {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    return info.supports_intel_subgroups && info.supports_intel_subgroups_short;
}

int64_t I(size_t v) {
    return static_cast<int64_t>(v);
}

struct split_dims {
    size_t Hiq = 2;  // index-query heads (H_ik == 1 fixed in v1)
    size_t Di = 16;  // indexer head dim
    size_t rotary = 8;
    size_t r = 4;  // key_block_size
    size_t block_topk = 2;
    size_t page_size = 16;
    size_t max_positions = 64;
    float eps = 1e-6f;

    size_t Hq = 2;
    size_t Hkv = 1;
    size_t Dh = 16;
    size_t Dv = 16;
};

/// Large GQA configuration. The indexer reuses the attention RoPE, so
/// rotary = head_dim (256) * partial_rotary_factor (0.25); block_topk = indexer_budget / r.
split_dims gqa_dims() {
    split_dims d;
    d.Hiq = 4;
    d.Di = 128;
    d.rotary = 64;
    d.r = 4;
    d.block_topk = 2048 / 4;
    d.page_size = 16;
    d.eps = 1e-6f;
    d.Hq = 24;
    d.Hkv = 2;
    d.Dh = 256;
    d.Dv = 256;
    return d;
}

/// Plain DPAS attention with one worker and 4 heads per tile; GQA-DPAS needs Dh % 128 == 0.
split_dims non_gqa_dpas_dims() {
    auto d = gqa_dims();
    d.Dh = 64;
    d.Dv = 64;
    return d;
}

/// n_rep = 32 exceeds GQA-DPAS's limit of 16; plain DPAS needs 4 workers and 8 heads per tile.
split_dims wide_group_dims() {
    auto d = gqa_dims();
    d.Hq = 32;
    d.Hkv = 1;
    return d;
}

/// n_rep = 1: plain DPAS with one head per tile.
split_dims mha_dpas_dims() {
    auto d = non_gqa_dpas_dims();
    d.Hq = 4;
    d.Hkv = 4;
    return d;
}

std::vector<ov::float16> to_f16(const std::vector<float>& src) {
    std::vector<ov::float16> dst(src.size());
    for (size_t i = 0; i < src.size(); i++) {
        dst[i] = ov::float16(src[i]);
    }
    return dst;
}

/// Rounds every element through f16, in place: used so the CPU reference computes from
/// the EXACT same values the GPU reads back (every f16 input below goes through this
/// same round-trip via `make_f16`), isolating kernel compute error from input-quantization
/// noise in the precision comparisons.
void quantize_f16(std::vector<float>& v) {
    for (auto& x : v) {
        x = static_cast<float>(ov::float16(x));
    }
}

/// Device-resident like real model tensors; the default lockable allocation is usm_shared on dGPU.
template <typename T>
memory::ptr make_device(engine& eng, const ov::PartialShape& shape, data_types dt, const std::vector<T>& data) {
    auto mem = eng.allocate_memory(layout{shape, dt, format::bfyx}, allocation_type::usm_device);
    if (!data.empty()) {
        mem->copy_from(get_test_stream(), data.data(), true);
    }
    return mem;
}

memory::ptr make_f16(engine& eng, const ov::PartialShape& shape, const std::vector<float>& data) {
    return make_device(eng, shape, data_types::f16, to_f16(data));
}

memory::ptr make_i32(engine& eng, const ov::PartialShape& shape, const std::vector<int32_t>& data) {
    return make_device(eng, shape, data_types::i32, data);
}

std::vector<int32_t> read_i32(const memory::ptr& mem) {
    mem_lock<int32_t, mem_lock_type::read> lock(mem, get_test_stream());
    return {lock.begin(), lock.end()};
}

std::vector<float> read_f16(const memory::ptr& mem) {
    mem_lock<ov::float16, mem_lock_type::read> lock(mem, get_test_stream());
    std::vector<float> out(lock.size());
    for (size_t i = 0; i < lock.size(); i++) {
        out[i] = static_cast<float>(lock[i]);
    }
    return out;
}

std::vector<float> random_vec(tests::random_generator& rg, size_t count, float scale, float bias = 0.0f) {
    auto v = rg.generate_random_1d<float>(count, -1, 1, 16);
    std::vector<float> out(v.begin(), v.end());
    for (auto& x : out) {
        x = x * scale + bias;
    }
    return out;
}

/// Cheap deterministic filler for the large perf buffers.
std::vector<float> lcg_vec(size_t count, uint32_t seed, float scale = 1.0f) {
    std::vector<float> out(count);
    uint32_t s = seed * 2654435761u + 1u;
    for (auto& x : out) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * scale;
    }
    return out;
}

void rms_norm(std::vector<float>& v, const std::vector<float>& gain, float eps) {
    double sumsq = 0.0;
    for (float x : v) {
        sumsq += static_cast<double>(x) * x;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sumsq / v.size()) + eps);
    for (size_t i = 0; i < v.size(); i++) {
        v[i] = v[i] * inv * gain[i];
    }
}

/// NEOX (rotate-half) partial RoPE using the kernel's interleaved (cos_j, sin_j) table.
void apply_rope(std::vector<float>& v, const std::vector<float>& table, size_t rotary, size_t position) {
    const size_t half = rotary / 2;
    for (size_t j = 0; j < half; j++) {
        const float c = table[position * rotary + 2 * j];
        const float s = table[position * rotary + 2 * j + 1];
        const float x0 = v[j];
        const float x1 = v[j + half];
        v[j] = x0 * c - x1 * s;
        v[j + half] = x1 * c + x0 * s;
    }
}

std::vector<float> make_rotary_table(size_t max_positions, size_t rotary) {
    std::vector<float> table(max_positions * rotary, 0.0f);
    for (size_t p = 0; p < max_positions; p++) {
        for (size_t j = 0; j < rotary / 2; j++) {
            const float freq = 1.0f / std::pow(10000.0f, static_cast<float>(2 * j) / static_cast<float>(rotary));
            const float angle = static_cast<float>(p) * freq;
            table[p * rotary + 2 * j] = std::cos(angle);
            table[p * rotary + 2 * j + 1] = std::sin(angle);
        }
    }
    return table;
}

/// The op's per-token `rope_cos`/`rope_sin` rows ([n, rotary] each, Hugging Face
/// `cat(freqs, freqs)` layout): what the producer gathers from the interleaved `table` at
/// each token's `positions` entry.
std::pair<std::vector<float>, std::vector<float>> rope_rows(const std::vector<float>& table, size_t rotary, const std::vector<int32_t>& positions) {
    const size_t half = rotary / 2;
    std::vector<float> cos(positions.size() * rotary), sin(positions.size() * rotary);
    for (size_t t = 0; t < positions.size(); t++) {
        const size_t row = static_cast<size_t>(positions[t]) * rotary;
        for (size_t j = 0; j < rotary; j++) {
            cos[t * rotary + j] = table[row + 2 * (j % half)];
            sin[t * rotary + j] = table[row + 2 * (j % half) + 1];
        }
    }
    return {cos, sin};
}

/// One RoPE state/cache row: the full-width cos/sin rows of `position` interleaved as
/// (cos_0, sin_0, cos_1, sin_1, ...), 2 * rotary values.
std::vector<float> rope_state_row(const std::vector<float>& table, size_t rotary, int32_t position) {
    const auto [cos, sin] = rope_rows(table, rotary, {position});
    std::vector<float> row(2 * rotary);
    for (size_t j = 0; j < rotary; j++) {
        row[2 * j] = cos[j];
        row[2 * j + 1] = sin[j];
    }
    return row;
}

/// `index_block_rope_cache` content: each block slot holds the interleaved row of its first
/// token, i.e. rope_state_row() of the slot's recorded position.
std::vector<float> rope_cache_rows(const std::vector<float>& table, size_t rotary, const std::vector<int32_t>& slot_positions) {
    std::vector<float> rows;
    rows.reserve(slot_positions.size() * 2 * rotary);
    for (int32_t position : slot_positions) {
        const auto row = rope_state_row(table, rotary, position);
        rows.insert(rows.end(), row.begin(), row.end());
    }
    return rows;
}

/// CPU reference for the split Indexer + Attention pair (H_ik == 1, num_selection_heads == 1,
/// query_block_size == 1). `positions[p]` is the RoPE position of absolute token p: query
/// RoPE uses its own position, a block summary uses the position of the block's first
/// token, whose row is what index_block_rope_cache records.
struct split_reference {
    split_dims d;
    size_t past_len = 0;
    size_t q_len = 0;

    std::vector<int32_t> positions;         // [total_len]
    std::vector<float> raw_index_keys_all;  // [total_len, Di]
    std::vector<float> index_query_cur;     // [q_len, Hiq, Di]
    std::vector<float> key_all;             // [total_len, Hkv*Dh]
    std::vector<float> value_all;           // [total_len, Hkv*Dv]
    std::vector<float> query_cur;           // [q_len, Hq*Dh]
    std::vector<float> q_norm, k_norm;
    std::vector<float> rotary;  // [max_positions, rotary], interleaved (cos_j, sin_j)

    mutable std::map<size_t, std::vector<float>> summary_memo;

    size_t total_len() const {
        return past_len + q_len;
    }

    std::vector<float> summary(size_t block_id) const {
        const auto it = summary_memo.find(block_id);
        if (it != summary_memo.end()) {
            return it->second;
        }
        std::vector<float> pooled(d.Di, 0.0f);
        for (size_t s = 0; s < d.r; s++) {
            const size_t p = block_id * d.r + s;
            for (size_t k = 0; k < d.Di; k++) {
                pooled[k] += raw_index_keys_all[p * d.Di + k];
            }
        }
        for (float& x : pooled) {
            // The pooled mean is rounded to T before RMSNorm (qsa-indexer.rst numerics).
            x = static_cast<float>(ov::float16(x / static_cast<float>(d.r)));
        }
        rms_norm(pooled, k_norm, d.eps);
        apply_rope(pooled, rotary, d.rotary, static_cast<size_t>(positions[block_id * d.r]));
        summary_memo.emplace(block_id, pooled);
        return pooled;
    }

    /// (score, block) pairs of every complete block visible to query `t`, best first.
    std::vector<std::pair<float, size_t>> scored_blocks(size_t t) const {
        const size_t abs_pos = past_len + t;
        const size_t n_complete = (abs_pos + 1) / d.r;

        std::vector<std::vector<float>> heads(d.Hiq);
        for (size_t h = 0; h < d.Hiq; h++) {
            heads[h].assign(index_query_cur.begin() + (t * d.Hiq + h) * d.Di, index_query_cur.begin() + (t * d.Hiq + h + 1) * d.Di);
            rms_norm(heads[h], q_norm, d.eps);
            apply_rope(heads[h], rotary, d.rotary, static_cast<size_t>(positions[abs_pos]));
        }

        std::vector<std::pair<float, size_t>> scored;
        scored.reserve(n_complete);
        for (size_t b = 0; b < n_complete; b++) {
            const auto k = summary(b);
            float total = 0.0f;
            for (size_t h = 0; h < d.Hiq; h++) {
                double dot = 0.0;
                for (size_t j = 0; j < d.Di; j++) {
                    dot += static_cast<double>(heads[h][j]) * k[j];
                }
                total += std::max(0.0f, static_cast<float>(dot));
            }
            scored.emplace_back(total / std::sqrt(static_cast<float>(d.Di)), b);
        }
        std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });
        return scored;
    }

    /// Selected-block attention plus the causal tail, token-major [q_len, Hq*Dv].
    std::vector<float> attention(const std::vector<std::vector<size_t>>& selections) const {
        std::vector<float> out(q_len * d.Hq * d.Dv, 0.0f);
        const size_t group = d.Hq / d.Hkv;
        const size_t k_stride = d.Hkv * d.Dh;
        const size_t v_stride = d.Hkv * d.Dv;
        const size_t q_stride = d.Hq * d.Dh;
        const float inv_norm = std::sqrt(static_cast<float>(d.Dh));
        std::vector<size_t> tokens;
        std::vector<float> logits;
        std::vector<double> acc(d.Dv);
        for (size_t t = 0; t < q_len; t++) {
            const size_t abs_pos = past_len + t;
            const size_t q_row = t * q_stride;
            tokens.clear();
            for (size_t b : selections[t]) {
                for (size_t s = 0; s < d.r; s++) {
                    tokens.push_back(b * d.r + s);
                }
            }
            for (size_t p = ((abs_pos + 1) / d.r) * d.r; p <= abs_pos; p++) {
                tokens.push_back(p);
            }
            const size_t n = tokens.size();
            if (n == 0) {
                continue;  // nothing to attend to: output stays zero
            }
            logits.resize(n);

            for (size_t h = 0; h < d.Hq; h++) {
                const size_t kv_head = h / group;
                const float* q = &query_cur[q_row + h * d.Dh];
                const size_t k_off = kv_head * d.Dh;
                const size_t v_off = kv_head * d.Dv;

                for (size_t i = 0; i < n; i++) {
                    const auto* k = &key_all[tokens[i] * k_stride + k_off];
                    double dot = 0.0;
                    for (size_t j = 0; j < d.Dh; j++) {
                        dot += static_cast<double>(q[j]) * k[j];
                    }
                    logits[i] = static_cast<float>(dot) / inv_norm;
                }
                const float m = *std::max_element(logits.begin(), logits.end());
                double sum = 0.0;
                for (float& x : logits) {
                    x = std::exp(x - m);
                    sum += x;
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                for (size_t i = 0; i < n; i++) {
                    const auto* v = &value_all[tokens[i] * v_stride + v_off];
                    const double w = logits[i];
                    for (size_t j = 0; j < d.Dv; j++) {
                        acc[j] += w * v[j];
                    }
                }
                float* o = &out[(t * d.Hq + h) * d.Dv];
                for (size_t j = 0; j < d.Dv; j++) {
                    o[j] = static_cast<float>(acc[j] / sum);
                }
            }
        }
        return out;
    }
};

enum class Positions { Sequential, MRoPELike };

std::vector<int32_t> make_positions(size_t total, Positions kind) {
    std::vector<int32_t> pos(total);
    for (size_t p = 0; p < total; p++) {
        // Non-monotonic with duplicates, as an image span under mRoPE would produce.
        pos[p] = kind == Positions::Sequential ? static_cast<int32_t>(p) : static_cast<int32_t>(p / 2 + (p % 3 == 0 ? 3 : 0));
    }
    return pos;
}

split_reference make_split_reference(tests::random_generator& rg, const split_dims& dims, size_t past_len, size_t q_len, Positions kind, float scale = 1.0f) {
    split_reference ref;
    ref.d = dims;
    ref.past_len = past_len;
    ref.q_len = q_len;
    const size_t total = past_len + q_len;

    ref.positions = make_positions(total, kind);
    ref.d.max_positions = static_cast<size_t>(*std::max_element(ref.positions.begin(), ref.positions.end())) + 1;
    const auto& d = ref.d;

    ref.raw_index_keys_all = random_vec(rg, total * d.Di, scale);
    ref.index_query_cur = random_vec(rg, q_len * d.Hiq * d.Di, scale);
    ref.key_all = random_vec(rg, total * d.Hkv * d.Dh, scale);
    ref.value_all = random_vec(rg, total * d.Hkv * d.Dv, scale);
    ref.query_cur = random_vec(rg, q_len * d.Hq * d.Dh, scale);
    ref.q_norm = random_vec(rg, d.Di, 0.5f, 1.0f);
    ref.k_norm = random_vec(rg, d.Di, 0.5f, 1.0f);
    ref.rotary = make_rotary_table(d.max_positions, d.rotary);
    // Quantize every GPU-bound buffer through the same f16 round-trip `make_f16` applies,
    // so the reference and the GPU start from identical values (see quantize_f16's doc).
    for (auto* v : {&ref.raw_index_keys_all, &ref.index_query_cur, &ref.key_all, &ref.value_all, &ref.query_cur, &ref.q_norm, &ref.k_norm, &ref.rotary}) {
        quantize_f16(*v);
    }
    return ref;
}

/// Flat selection plan shared by both address modes: sel [q_len, K], count [q_len].
struct selection_plan {
    std::vector<int32_t> sel;
    std::vector<int32_t> count;
};

/// Synthetic plan for perf runs: `min(K, n_complete)` evenly spread complete blocks.
selection_plan synthetic_plan(const split_dims& d, size_t past_len, size_t q_len) {
    selection_plan plan;
    plan.sel.assign(q_len * d.block_topk, 0);
    plan.count.assign(q_len, 0);
    for (size_t t = 0; t < q_len; t++) {
        const size_t n_complete = (past_len + t + 1) / d.r;
        const size_t count = std::min(d.block_topk, n_complete);
        for (size_t i = 0; i < count; i++) {
            plan.sel[t * d.block_topk + i] = static_cast<int32_t>(i * n_complete / count);
        }
        plan.count[t] = static_cast<int32_t>(count);
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Paged pair (PagedQSAIndexer + SparsePA)
// ---------------------------------------------------------------------------

struct paged_inputs {
    split_dims d;
    size_t past_len = 0;
    size_t q_len = 0;
    size_t num_pages = 0;
    size_t spp = 0;  // summaries per page

    std::vector<float> index_query, raw_index_keys, query, key, value, rotary, q_norm, k_norm;
    std::vector<float> key_cache, value_cache, raw_k_cache, block_index_keys_cache;
    std::vector<int32_t> position_ids, position_cache, block_indices, block_indices_begins, subsequence_begins, past_lens, qb_start;
    selection_plan plan;  // only used when the attention runs without the indexer
};

void init_paged_metadata(paged_inputs& in, const split_dims& d, size_t past_len, size_t q_len) {
    in.d = d;
    in.past_len = past_len;
    in.q_len = q_len;
    const size_t total = past_len + q_len;
    in.num_pages = (total + d.page_size - 1) / d.page_size;
    in.spp = d.page_size / d.r;
    in.block_indices.resize(in.num_pages);
    std::iota(in.block_indices.begin(), in.block_indices.end(), 0);
    in.block_indices_begins = {0, static_cast<int32_t>(in.num_pages)};
    in.past_lens = {static_cast<int32_t>(past_len)};
    in.subsequence_begins = {0, static_cast<int32_t>(q_len)};
    in.qb_start = {0, static_cast<int32_t>(q_len)};
}

paged_inputs paged_inputs_from_reference(const split_reference& ref) {
    const auto& d = ref.d;
    paged_inputs in;
    init_paged_metadata(in, d, ref.past_len, ref.q_len);
    const size_t past_len = ref.past_len;

    in.key_cache.assign(in.num_pages * d.Hkv * d.page_size * d.Dh, 0.0f);
    in.value_cache.assign(in.num_pages * d.Hkv * d.page_size * d.Dv, 0.0f);
    in.raw_k_cache.assign(in.num_pages * d.page_size * d.Di, 0.0f);
    in.block_index_keys_cache.assign(in.num_pages * in.spp * d.Di, 0.0f);
    in.position_cache.assign(in.num_pages * in.spp, 0);

    for (size_t p = 0; p < past_len; p++) {
        const size_t page = p / d.page_size;
        const size_t slot = p % d.page_size;
        for (size_t h = 0; h < d.Hkv; h++) {
            for (size_t j = 0; j < d.Dh; j++) {
                in.key_cache[((page * d.Hkv + h) * d.page_size + slot) * d.Dh + j] = ref.key_all[p * d.Hkv * d.Dh + h * d.Dh + j];
            }
            for (size_t j = 0; j < d.Dv; j++) {
                in.value_cache[((page * d.Hkv + h) * d.page_size + slot) * d.Dv + j] = ref.value_all[p * d.Hkv * d.Dv + h * d.Dv + j];
            }
        }
        for (size_t j = 0; j < d.Di; j++) {
            in.raw_k_cache[(page * d.page_size + slot) * d.Di + j] = ref.raw_index_keys_all[p * d.Di + j];
        }
    }
    // Every block whose first token is history has its position recorded, including a
    // partial block that this call completes.
    for (size_t b = 0; b * d.r < past_len; b++) {
        const size_t page = b / in.spp;
        const size_t slot = b % in.spp;
        in.position_cache[page * in.spp + slot] = ref.positions[b * d.r];
        if (b * d.r + d.r <= past_len) {
            const auto s = ref.summary(b);
            std::copy(s.begin(), s.end(), in.block_index_keys_cache.begin() + (page * in.spp + slot) * d.Di);
        }
    }

    in.position_ids.assign(ref.positions.begin() + past_len, ref.positions.end());
    in.index_query = ref.index_query_cur;
    in.raw_index_keys.assign(ref.raw_index_keys_all.begin() + past_len * d.Di, ref.raw_index_keys_all.end());
    in.query = ref.query_cur;
    in.key.assign(ref.key_all.begin() + past_len * d.Hkv * d.Dh, ref.key_all.end());
    in.value.assign(ref.value_all.begin() + past_len * d.Hkv * d.Dv, ref.value_all.end());
    in.rotary = ref.rotary;
    in.q_norm = ref.q_norm;
    in.k_norm = ref.k_norm;
    return in;
}

paged_inputs paged_inputs_synthetic(const split_dims& dims, size_t past_len, size_t q_len, size_t batch = 1) {
    paged_inputs in;
    split_dims d = dims;
    d.max_positions = past_len + q_len;
    init_paged_metadata(in, d, past_len, q_len);
    in.key_cache = lcg_vec(in.num_pages * d.Hkv * d.page_size * d.Dh, 1);
    in.value_cache = lcg_vec(in.num_pages * d.Hkv * d.page_size * d.Dv, 2);
    in.raw_k_cache = lcg_vec(in.num_pages * d.page_size * d.Di, 3);
    in.block_index_keys_cache = lcg_vec(in.num_pages * in.spp * d.Di, 4);
    in.position_cache.resize(in.num_pages * in.spp);
    for (size_t b = 0; b < in.position_cache.size(); b++) {
        in.position_cache[b] = static_cast<int32_t>(std::min(b * d.r, d.max_positions - 1));
    }
    in.position_ids.resize(q_len);
    std::iota(in.position_ids.begin(), in.position_ids.end(), static_cast<int32_t>(past_len));
    in.index_query = lcg_vec(q_len * d.Hiq * d.Di, 5);
    in.raw_index_keys = lcg_vec(q_len * d.Di, 6);
    in.query = lcg_vec(q_len * d.Hq * d.Dh, 7);
    in.key = lcg_vec(q_len * d.Hkv * d.Dh, 8);
    in.value = lcg_vec(q_len * d.Hkv * d.Dv, 9);
    in.rotary = make_rotary_table(d.max_positions, d.rotary);
    in.q_norm = lcg_vec(d.Di, 10, 0.5f);
    in.k_norm = lcg_vec(d.Di, 11, 0.5f);
    in.plan = synthetic_plan(d, past_len, q_len);
    // `batch` sequences, each with its own copy of the pages and a contiguous page run.
    const size_t pages = in.num_pages;
    auto tile = [batch](auto& v) {
        const auto one = v;
        v.reserve(one.size() * batch);
        for (size_t b = 1; b < batch; b++) {
            v.insert(v.end(), one.begin(), one.end());
        }
    };
    tile(in.key_cache);
    tile(in.value_cache);
    tile(in.raw_k_cache);
    tile(in.block_index_keys_cache);
    tile(in.index_query);
    tile(in.raw_index_keys);
    tile(in.query);
    tile(in.key);
    tile(in.value);
    tile(in.position_cache);
    tile(in.position_ids);
    tile(in.plan.sel);
    tile(in.plan.count);
    in.block_indices.resize(pages * batch);
    std::iota(in.block_indices.begin(), in.block_indices.end(), 0);
    in.block_indices_begins.assign(batch + 1, 0);
    in.subsequence_begins.assign(batch + 1, 0);
    in.past_lens.assign(batch, static_cast<int32_t>(past_len));
    for (size_t b = 0; b < batch; b++) {
        in.block_indices_begins[b + 1] = static_cast<int32_t>((b + 1) * pages);
        in.subsequence_begins[b + 1] = static_cast<int32_t>((b + 1) * q_len);
    }
    in.qb_start = in.subsequence_begins;
    in.num_pages = pages * batch;
    in.q_len = q_len * batch;
    return in;
}

enum class Stage { Pair, IndexerOnly, AttentionOnly };

/// BLOCK_SCORES scratch budget applied to every network built by the tests; 0 keeps the default.
int& test_score_budget_bytes() {
    static int bytes = 0;
    return bytes;
}

ExecutionConfig make_config(engine& engine) {
    ExecutionConfig cfg = get_test_default_config(engine);
    if (test_score_budget_bytes() > 0) {
        cfg.set_property(ov::intel_gpu::qsa_score_budget_bytes(test_score_budget_bytes()));
    }
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return cfg;
}

/// `caching`: the program is exported to a blob and the network runs the imported program (model cache round trip).
std::unique_ptr<network> make_network(engine& engine, topology& topo, bool caching) {
    if (!caching) {
        return std::make_unique<network>(engine, topo, make_config(engine));
    }
    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        ob.set_stream(get_test_stream_ptr().get());
        program::build_program(engine, topo, make_config(engine))->save(ob);
    }
    std::istream in_mem(&mem_buf);
    BinaryInputBuffer ib(in_mem, engine);
    auto imported = std::make_shared<program>(engine, make_config(engine));
    imported->load(ib);
    return std::make_unique<network>(imported);
}

/// Adds a per-call tensor: a constant in a static topology, a network input (with the given
/// dynamic shape) in a dynamic one, where set_*_inputs() feeds it on every call.
void add_call_tensor(topology& topo, bool dynamic, const primitive_id& id, const ov::PartialShape& dyn_shape, const memory::ptr& mem) {
    if (dynamic) {
        topo.add(input_layout(id, layout{dyn_shape, mem->get_layout().data_type, format::bfyx}));
    } else {
        topo.add(data(id, mem));
    }
}

void set_paged_inputs(engine& engine, network& net, const paged_inputs& in, Stage stage, bool dynamic, bool split_qkv = false) {
    const auto& d = in.d;
    const auto q = I(in.q_len);
    const auto np = I(in.num_pages);
    if (dynamic) {
        net.set_input_data("block_indices", make_i32(engine, {np}, in.block_indices));
        net.set_input_data("block_indices_begins", make_i32(engine, {I(in.block_indices_begins.size())}, in.block_indices_begins));
        net.set_input_data("subsequence_begins", make_i32(engine, {I(in.subsequence_begins.size())}, in.subsequence_begins));
        net.set_input_data("past_lens", make_i32(engine, {I(in.past_lens.size())}, in.past_lens));
    }
    if (stage != Stage::AttentionOnly) {
        if (dynamic) {
            net.set_input_data("q_norm", make_f16(engine, {I(d.Di)}, in.q_norm));
            net.set_input_data("k_norm", make_f16(engine, {I(d.Di)}, in.k_norm));
        }
        const auto [rope_cos, rope_sin] = rope_rows(in.rotary, d.rotary, in.position_ids);
        net.set_input_data("index_query", make_f16(engine, {q, I(d.Hiq * d.Di)}, in.index_query));
        net.set_input_data("raw_index_keys", make_f16(engine, {q, I(d.Di)}, in.raw_index_keys));
        net.set_input_data("rope_cos", make_f16(engine, {q, I(d.rotary)}, rope_cos));
        net.set_input_data("rope_sin", make_f16(engine, {q, I(d.rotary)}, rope_sin));
        net.set_input_data("block_index_keys_cache", make_f16(engine, {np, 1, I(in.spp), I(d.Di)}, in.block_index_keys_cache));
        net.set_input_data("raw_k_cache", make_f16(engine, {np, 1, I(d.page_size), I(d.Di)}, in.raw_k_cache));
        net.set_input_data("rope_cache", make_f16(engine, {np, I(in.spp), I(2 * d.rotary)}, rope_cache_rows(in.rotary, d.rotary, in.position_cache)));
    }
    if (stage != Stage::IndexerOnly) {
        if (split_qkv) {
            // One fused row per token: query | key | value.
            const size_t wq = d.Hq * d.Dh, wk = d.Hkv * d.Dh, wv = d.Hkv * d.Dv;
            std::vector<float> qkv;
            for (size_t t = 0; t < in.q_len; t++) {
                qkv.insert(qkv.end(), in.query.begin() + t * wq, in.query.begin() + (t + 1) * wq);
                qkv.insert(qkv.end(), in.key.begin() + t * wk, in.key.begin() + (t + 1) * wk);
                qkv.insert(qkv.end(), in.value.begin() + t * wv, in.value.begin() + (t + 1) * wv);
            }
            net.set_input_data("qkv", make_f16(engine, {q, I(wq + wk + wv)}, qkv));
        } else {
            net.set_input_data("query", make_f16(engine, {q, I(d.Hq * d.Dh)}, in.query));
            net.set_input_data("key", make_f16(engine, {q, I(d.Hkv * d.Dh)}, in.key));
            net.set_input_data("value", make_f16(engine, {q, I(d.Hkv * d.Dv)}, in.value));
        }
        net.set_input_data("key_cache", make_f16(engine, {np, I(d.Hkv), I(d.page_size), I(d.Dh)}, in.key_cache));
        net.set_input_data("value_cache", make_f16(engine, {np, I(d.Hkv), I(d.page_size), I(d.Dv)}, in.value_cache));
    }
}

/// `dynamic`: token/page/sequence extents are dynamic and every per-call tensor is an input,
/// so ONE network serves any (past_len, q_len) through the shape-agnostic impls.
/// `split_qkv` (attention stages, static only): query / key / value are the three VariadicSplit outputs of one fused
/// projection input "qkv" instead of three inputs, the layout a split of a fused QKV projection hands to sparse_pa.
std::unique_ptr<network> build_paged_network(engine& engine, const paged_inputs& in, Stage stage, bool dynamic = false, bool caching = false, bool split_qkv = false) {
    const auto& d = in.d;
    const auto dyn = [dynamic](int64_t v) {
        return dynamic ? int64_t{-1} : v;
    };
    const auto q = dyn(I(in.q_len));
    const auto np = dyn(I(in.num_pages));
    topology topo;
    add_call_tensor(topo, dynamic, "block_indices", {-1}, make_i32(engine, {I(in.num_pages)}, in.block_indices));
    add_call_tensor(topo, dynamic, "block_indices_begins", {-1}, make_i32(engine, {I(in.block_indices_begins.size())}, in.block_indices_begins));
    add_call_tensor(topo, dynamic, "subsequence_begins", {-1}, make_i32(engine, {I(in.subsequence_begins.size())}, in.subsequence_begins));
    add_call_tensor(topo, dynamic, "past_lens", {-1}, make_i32(engine, {I(in.past_lens.size())}, in.past_lens));

    if (stage != Stage::AttentionOnly) {
        ov::op::internal::PagedQSAIndexer::Config cfg;
        cfg.key_block_size = d.r;
        cfg.block_topk = d.block_topk;
        cfg.num_selection_heads = 1;
        cfg.indexer_rotary_dim = d.rotary;
        cfg.indexer_head_dim = d.Di;
        cfg.epsilon = d.eps;
        cfg.scale = 1.0f / std::sqrt(static_cast<float>(d.Di));

        topo.add(input_layout("index_query", layout{{q, I(d.Hiq * d.Di)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("raw_index_keys", layout{{q, I(d.Di)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("rope_cos", layout{{q, I(d.rotary)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("rope_sin", layout{{q, I(d.rotary)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("block_index_keys_cache", layout{{np, 1, I(in.spp), I(d.Di)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("raw_k_cache", layout{{np, 1, I(d.page_size), I(d.Di)}, data_types::f16, format::bfyx}));
        add_call_tensor(topo, dynamic, "q_norm", {I(d.Di)}, make_f16(engine, {I(d.Di)}, in.q_norm));
        add_call_tensor(topo, dynamic, "k_norm", {I(d.Di)}, make_f16(engine, {I(d.Di)}, in.k_norm));
        topo.add(input_layout("rope_cache", layout{{np, I(in.spp), I(2 * d.rotary)}, data_types::f16, format::bfyx}));
        static_assert(PagedIn::COUNT == 13, "keep the test input order in sync with PagedQSAIndexer::InputIdx");
        topo.add(paged_qsa_indexer("indexer",
                                   {input_info("index_query"),
                                    input_info("raw_index_keys"),
                                    input_info("rope_cos"),
                                    input_info("rope_sin"),
                                    input_info("q_norm"),
                                    input_info("k_norm"),
                                    input_info("past_lens"),
                                    input_info("subsequence_begins"),
                                    input_info("block_indices"),
                                    input_info("block_indices_begins"),
                                    input_info("raw_k_cache"),
                                    input_info("rope_cache"),
                                    input_info("block_index_keys_cache")},
                                   cfg));
    }

    if (stage != Stage::IndexerOnly) {
        cldnn::sparse_pa::Config cfg;
        cfg.num_heads = d.Hq;
        cfg.num_kv_heads = d.Hkv;
        cfg.num_selection_heads = 1;
        cfg.k_head_size = d.Dh;
        cfg.v_head_size = d.Dv;
        cfg.key_block_size = d.r;
        cfg.query_block_size = 1;
        cfg.causal = true;
        const float scale = 1.0f / std::sqrt(static_cast<float>(d.Dh));

        if (split_qkv) {
            OPENVINO_ASSERT(!dynamic, "split_qkv is only built for static shapes");
            const int64_t axis = 1;
            auto axis_mem = engine.allocate_memory(layout{ov::PartialShape{}, data_types::i64, format::bfyx});
            set_values<int64_t>(axis_mem, {axis});
            auto lengths_mem = engine.allocate_memory(layout{ov::PartialShape{3}, data_types::i64, format::bfyx});
            set_values<int64_t>(lengths_mem, {I(d.Hq * d.Dh), I(d.Hkv * d.Dh), I(d.Hkv * d.Dv)});
            topo.add(input_layout("qkv", layout{{q, I(d.Hq * d.Dh + d.Hkv * d.Dh + d.Hkv * d.Dv)}, data_types::f16, format::bfyx}));
            topo.add(data("qkv_axis", axis_mem));
            topo.add(data("qkv_lengths", lengths_mem));
            const std::vector<input_info> split_in{input_info("qkv"), input_info("qkv_axis"), input_info("qkv_lengths")};
            // Like CreateSplitOp: every output carries its own offset along the split axis.
            const int64_t starts[3] = {0, I(d.Hq * d.Dh), I(d.Hq * d.Dh + d.Hkv * d.Dh)};
            for (int i = 0; i < 3; i++) {
                const char* id = i == 0 ? "query" : (i == 1 ? "key" : "value");
                topo.add(crop(id, split_in, cldnn::tensor(1), cldnn::tensor(0, static_cast<int>(starts[i]), 0, 0), cldnn::crop_ngraph_op_mode::variadic_split, i, axis));
                topo.add(reorder(std::string(id) + "_f32", input_info(id), format::bfyx, data_types::f32));  // observable copy of the crop
            }
        } else {
            topo.add(input_layout("query", layout{{q, I(d.Hq * d.Dh)}, data_types::f16, format::bfyx}));
            topo.add(input_layout("key", layout{{q, I(d.Hkv * d.Dh)}, data_types::f16, format::bfyx}));
            topo.add(input_layout("value", layout{{q, I(d.Hkv * d.Dv)}, data_types::f16, format::bfyx}));
        }
        topo.add(input_layout("key_cache", layout{{np, I(d.Hkv), I(d.page_size), I(d.Dh)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("value_cache", layout{{np, I(d.Hkv), I(d.page_size), I(d.Dv)}, data_types::f16, format::bfyx}));
        input_info sel("indexer", 0), count("indexer", 1);
        if (stage == Stage::AttentionOnly) {
            topo.add(data("sel", make_i32(engine, {I(in.q_len), 1, I(d.block_topk)}, in.plan.sel)));
            topo.add(data("count", make_i32(engine, {I(in.q_len), 1}, in.plan.count)));
            sel = input_info("sel");
            count = input_info("count");
        }
        // The primitive takes QUERY..SELECTED_BLOCK_COUNT only: scale is folded in, sinks are unsupported, qb_start is unused.
        static_assert(SparsePAIn::SELECTED_BLOCK_COUNT == 10 && SparsePAIn::PAST_LENS == 5, "keep the test input order in sync with PagedSparseAttention");
        topo.add(sparse_pa("attn",
                           {input_info("query"),
                            input_info("key"),
                            input_info("value"),
                            input_info("key_cache"),
                            input_info("value_cache"),
                            input_info("past_lens"),
                            input_info("subsequence_begins"),
                            input_info("block_indices"),
                            input_info("block_indices_begins"),
                            sel,
                            count},
                           cfg,
                           scale));
    }

    auto net = make_network(engine, topo, caching);
    set_paged_inputs(engine, *net, in, stage, dynamic, split_qkv);
    return net;
}

// ---------------------------------------------------------------------------
// Dense pair (QSAIndexer + SparseSDPA). Every batch row has its own reference; a row
// shorter than the shared query length L is a fresh sequence, left-padded to L, and its
// K/V are left-padded to the longest row's length S (SparseSDPA's key_length contract).
// ---------------------------------------------------------------------------

template <typename T>
void append(std::vector<T>& dst, const std::vector<T>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

/// Storage the ops must never read (left padding, unused state slots): any read poisons
/// the output with NaN.
const float poison = std::numeric_limits<float>::quiet_NaN();

struct dense_inputs {
    split_dims d;
    size_t batch = 0;
    size_t q_len = 0;        // L, shared by every row
    size_t kv_len = 0;       // S, the longest row; shorter rows are left-padded
    size_t summary_cap = 1;  // floor(S_cap / r) summary entries, uniform across rows

    std::vector<int32_t> key_length;  // [B], valid tokens after the call
    std::vector<float> index_query, raw_index_keys, rope_cos, rope_sin, q_norm, k_norm;
    std::vector<float> block_index_keys_cache;  // [B, 1, summary_cap, Di]
    std::vector<float> raw_state;               // [B, 1, r - 1, Di], slot p % r of the incomplete block
    std::vector<float> rope_state;              // [B, 2 * rotary], first-token row of the incomplete block
    std::vector<float> query_bhld, key_bhsd, value_bhsd;
    selection_plan plan;  // only used when the attention runs without the indexer
};

/// Left-padding rows of batch row `b`.
size_t dense_pad(const dense_inputs& in, size_t b) {
    return in.q_len - std::min(in.q_len, static_cast<size_t>(in.key_length[b]));
}

/// Appends batch row `ref`: inputs left-padded to `in.q_len`, K/V left-padded to `in.kv_len`,
/// and the state a previous call would have returned after `ref.past_len` tokens.
void append_dense_row(dense_inputs& in, const split_reference& ref) {
    const auto& d = in.d;
    const size_t L = in.q_len;
    const size_t S = in.kv_len;
    const size_t past = ref.past_len;
    const size_t total = ref.total_len();
    ASSERT_TRUE(ref.q_len <= L && total <= S && (ref.q_len == L || past == 0)) << "only a new sequence can be left-padded";
    const size_t pad = L - ref.q_len;
    const size_t pad_k = S - total;
    in.key_length.push_back(static_cast<int32_t>(total));

    auto left_padded = [pad](const std::vector<float>& rows, size_t width) {
        std::vector<float> out(pad * width, poison);
        append(out, rows);
        return out;
    };
    append(in.index_query, left_padded(ref.index_query_cur, d.Hiq * d.Di));
    append(in.raw_index_keys, left_padded(std::vector<float>(ref.raw_index_keys_all.begin() + past * d.Di, ref.raw_index_keys_all.end()), d.Di));
    const auto [cos, sin] = rope_rows(ref.rotary, d.rotary, std::vector<int32_t>(ref.positions.begin() + past, ref.positions.end()));
    append(in.rope_cos, left_padded(cos, d.rotary));
    append(in.rope_sin, left_padded(sin, d.rotary));

    std::vector<float> summary(in.summary_cap * d.Di, 0.0f);
    for (size_t b = 0; b < past / d.r; b++) {
        const auto s = ref.summary(b);
        std::copy(s.begin(), s.end(), summary.begin() + b * d.Di);
    }
    append(in.block_index_keys_cache, summary);
    const size_t staged = past % d.r;
    const size_t first = past - staged;
    std::vector<float> raw((d.r - 1) * d.Di, poison);
    std::copy(ref.raw_index_keys_all.begin() + first * d.Di, ref.raw_index_keys_all.begin() + past * d.Di, raw.begin());
    append(in.raw_state, raw);
    append(in.rope_state, staged ? rope_state_row(ref.rotary, d.rotary, ref.positions[first]) : std::vector<float>(2 * d.rotary, poison));

    std::vector<float> query(d.Hq * L * d.Dh, poison);
    for (size_t t = 0; t < ref.q_len; t++) {
        for (size_t h = 0; h < d.Hq; h++) {
            for (size_t j = 0; j < d.Dh; j++) {
                query[(h * L + pad + t) * d.Dh + j] = ref.query_cur[(t * d.Hq + h) * d.Dh + j];
            }
        }
    }
    append(in.query_bhld, query);
    std::vector<float> key(d.Hkv * S * d.Dh, poison);
    std::vector<float> value(d.Hkv * S * d.Dv, poison);
    for (size_t p = 0; p < total; p++) {
        for (size_t h = 0; h < d.Hkv; h++) {
            for (size_t j = 0; j < d.Dh; j++) {
                key[(h * S + pad_k + p) * d.Dh + j] = ref.key_all[p * d.Hkv * d.Dh + h * d.Dh + j];
            }
            for (size_t j = 0; j < d.Dv; j++) {
                value[(h * S + pad_k + p) * d.Dv + j] = ref.value_all[p * d.Hkv * d.Dv + h * d.Dv + j];
            }
        }
    }
    append(in.key_bhsd, key);
    append(in.value_bhsd, value);
}

dense_inputs dense_inputs_from_references(const std::vector<split_reference>& refs) {
    dense_inputs in;
    in.d = refs.front().d;
    in.batch = refs.size();
    size_t blocks = 0;
    for (const auto& ref : refs) {
        in.q_len = std::max(in.q_len, ref.q_len);
        in.kv_len = std::max(in.kv_len, ref.total_len());
        blocks = std::max(blocks, ref.total_len() / in.d.r);
    }
    in.summary_cap = std::max<size_t>(1, blocks);
    in.q_norm = refs.front().q_norm;
    in.k_norm = refs.front().k_norm;
    for (const auto& ref : refs) {
        append_dense_row(in, ref);
    }
    return in;
}

dense_inputs dense_inputs_from_reference(const split_reference& ref) {
    return dense_inputs_from_references({ref});
}

dense_inputs dense_inputs_synthetic(const split_dims& dims, size_t past_len, size_t q_len, size_t batch = 1) {
    dense_inputs in;
    in.d = dims;
    const auto& d = in.d;
    const size_t total = past_len + q_len;
    in.batch = 1;
    in.q_len = q_len;
    in.kv_len = total;
    in.summary_cap = std::max<size_t>(1, total / d.r);
    in.key_length = {static_cast<int32_t>(total)};
    const auto rotary = make_rotary_table(total, d.rotary);
    std::vector<int32_t> positions(q_len);
    std::iota(positions.begin(), positions.end(), static_cast<int32_t>(past_len));
    std::tie(in.rope_cos, in.rope_sin) = rope_rows(rotary, d.rotary, positions);
    in.block_index_keys_cache = lcg_vec(in.summary_cap * d.Di, 4);
    in.raw_state = lcg_vec((d.r - 1) * d.Di, 3);
    in.rope_state = rope_state_row(rotary, d.rotary, static_cast<int32_t>(past_len - past_len % d.r));
    in.index_query = lcg_vec(q_len * d.Hiq * d.Di, 5);
    in.raw_index_keys = lcg_vec(q_len * d.Di, 6);
    in.query_bhld = lcg_vec(d.Hq * q_len * d.Dh, 7);
    in.key_bhsd = lcg_vec(d.Hkv * total * d.Dh, 8);
    in.value_bhsd = lcg_vec(d.Hkv * total * d.Dv, 9);
    in.q_norm = lcg_vec(d.Di, 10, 0.5f);
    in.k_norm = lcg_vec(d.Di, 11, 0.5f);
    in.plan = synthetic_plan(d, past_len, q_len);
    // Every batch row repeats row 0's content (all tensors are batch-major).
    in.batch = batch;
    for (auto* v : {&in.index_query,
                    &in.raw_index_keys,
                    &in.rope_cos,
                    &in.rope_sin,
                    &in.block_index_keys_cache,
                    &in.raw_state,
                    &in.rope_state,
                    &in.query_bhld,
                    &in.key_bhsd,
                    &in.value_bhsd}) {
        const auto row = *v;
        v->reserve(row.size() * batch);
        for (size_t b = 1; b < batch; b++) {
            append(*v, row);
        }
    }
    in.key_length.assign(batch, static_cast<int32_t>(total));
    return in;
}

void set_dense_inputs(engine& engine, network& net, const dense_inputs& in, Stage stage, bool dynamic) {
    const auto& d = in.d;
    const auto B = I(in.batch);
    const auto q = I(in.q_len);
    const auto S = I(in.kv_len);
    if (dynamic) {
        net.set_input_data("key_length", make_i32(engine, {B}, in.key_length));
    }
    if (stage != Stage::AttentionOnly) {
        if (dynamic) {
            net.set_input_data("q_norm", make_f16(engine, {I(d.Di)}, in.q_norm));
            net.set_input_data("k_norm", make_f16(engine, {I(d.Di)}, in.k_norm));
        }
        net.set_input_data("index_query", make_f16(engine, {B, q, I(d.Hiq), I(d.Di)}, in.index_query));
        net.set_input_data("raw_index_keys", make_f16(engine, {B, q, 1, I(d.Di)}, in.raw_index_keys));
        net.set_input_data("rope_cos", make_f16(engine, {B, q, I(d.rotary)}, in.rope_cos));
        net.set_input_data("rope_sin", make_f16(engine, {B, q, I(d.rotary)}, in.rope_sin));
        net.set_input_data("block_index_keys_cache", make_f16(engine, {B, 1, I(in.summary_cap), I(d.Di)}, in.block_index_keys_cache));
        net.set_input_data("raw_state", make_f16(engine, {B, 1, I(d.r - 1), I(d.Di)}, in.raw_state));
        net.set_input_data("rope_state", make_f16(engine, {B, I(2 * d.rotary)}, in.rope_state));
    }
    if (stage != Stage::IndexerOnly) {
        net.set_input_data("query", make_f16(engine, {B, I(d.Hq), q, I(d.Dh)}, in.query_bhld));
        net.set_input_data("key", make_f16(engine, {B, I(d.Hkv), S, I(d.Dh)}, in.key_bhsd));
        net.set_input_data("value", make_f16(engine, {B, I(d.Hkv), S, I(d.Dv)}, in.value_bhsd));
    }
}

/// `dynamic`: B/L/S and the summary capacity are dynamic and every per-call tensor is an
/// input, so ONE network serves any (batch, key_length, q_len) through the shape-agnostic impls.
std::unique_ptr<network> build_dense_network(engine& engine, const dense_inputs& in, Stage stage, bool dynamic = false, bool caching = false) {
    const auto& d = in.d;
    const auto dyn = [dynamic](int64_t v) {
        return dynamic ? int64_t{-1} : v;
    };
    const auto B = dyn(I(in.batch));
    const auto q = dyn(I(in.q_len));
    const auto S = dyn(I(in.kv_len));
    const auto summary_cap = dyn(I(in.summary_cap));
    topology topo;
    add_call_tensor(topo, dynamic, "key_length", {-1}, make_i32(engine, {I(in.batch)}, in.key_length));

    if (stage != Stage::AttentionOnly) {
        ov::op::internal::QSAIndexer::Config cfg;
        cfg.key_block_size = d.r;
        cfg.block_topk = d.block_topk;
        cfg.num_selection_heads = 1;
        cfg.indexer_rotary_dim = d.rotary;
        cfg.indexer_head_dim = d.Di;
        cfg.epsilon = d.eps;
        cfg.scale = 1.0f / std::sqrt(static_cast<float>(d.Di));

        topo.add(input_layout("index_query", layout{{B, q, I(d.Hiq), I(d.Di)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("raw_index_keys", layout{{B, q, 1, I(d.Di)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("rope_cos", layout{{B, q, I(d.rotary)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("rope_sin", layout{{B, q, I(d.rotary)}, data_types::f16, format::bfyx}));
        add_call_tensor(topo, dynamic, "q_norm", {I(d.Di)}, make_f16(engine, {I(d.Di)}, in.q_norm));
        add_call_tensor(topo, dynamic, "k_norm", {I(d.Di)}, make_f16(engine, {I(d.Di)}, in.k_norm));
        topo.add(input_layout("block_index_keys_cache", layout{{B, 1, summary_cap, I(d.Di)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("raw_state", layout{{B, 1, I(d.r - 1), I(d.Di)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("rope_state", layout{{B, I(2 * d.rotary)}, data_types::f16, format::bfyx}));
        static_assert(DenseIdxIn::COUNT == 10, "keep the test input order in sync with QSAIndexer::InputIdx");
        topo.add(qsa_indexer("indexer",
                             {input_info("index_query"),
                              input_info("raw_index_keys"),
                              input_info("rope_cos"),
                              input_info("rope_sin"),
                              input_info("key_length"),
                              input_info("q_norm"),
                              input_info("k_norm"),
                              input_info("block_index_keys_cache"),
                              input_info("raw_state"),
                              input_info("rope_state")},
                             cfg));
    }

    if (stage != Stage::IndexerOnly) {
        ov::intel_gpu::op::SparseSDPA::Config cfg;
        cfg.num_heads = d.Hq;
        cfg.num_kv_heads = d.Hkv;
        cfg.num_selection_heads = 1;
        cfg.k_head_size = d.Dh;
        cfg.v_head_size = d.Dv;
        cfg.key_block_size = d.r;
        cfg.query_block_size = 1;
        cfg.causal = true;

        topo.add(input_layout("query", layout{{B, I(d.Hq), q, I(d.Dh)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("key", layout{{B, I(d.Hkv), S, I(d.Dh)}, data_types::f16, format::bfyx}));
        topo.add(input_layout("value", layout{{B, I(d.Hkv), S, I(d.Dv)}, data_types::f16, format::bfyx}));
        input_info sel("indexer", 0), count("indexer", 1);
        if (stage == Stage::AttentionOnly) {
            topo.add(data("sel", make_i32(engine, {1, 1, I(in.q_len), I(d.block_topk)}, in.plan.sel)));
            topo.add(data("count", make_i32(engine, {1, 1, I(in.q_len)}, in.plan.count)));
            sel = input_info("sel");
            count = input_info("count");
        }
        static_assert(SparseSDPAIn::COUNT_CORE == 6, "keep the test input order in sync with SparseSDPA::InputIdx");
        topo.add(sparse_sdpa("attn",
                             {input_info("query"), input_info("key"), input_info("value"), sel, count, input_info("key_length")},
                             cfg,
                             1.0f / std::sqrt(static_cast<float>(d.Dh))));
    }

    auto net = make_network(engine, topo, caching);
    set_dense_inputs(engine, *net, in, stage, dynamic);
    return net;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

struct pair_outputs {
    selection_plan plan;      // GPU indexer outputs, flat
    std::vector<float> attn;  // token-major [q_len, Hq*Dv]
    std::vector<std::string> indexer_kernels, attention_kernels;
    size_t score_scratch_bytes = 0;  // BLOCK_SCORES of the indexer
};

/// Kernels the primitive's last execute() enqueued, in order, without the `_ocl_<hash>` suffix.
std::vector<std::string> executed_kernels(network& net, const primitive_id& id) {
    auto inst = net.get_primitive(id);
    std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
    std::vector<std::string> names;
    for (std::string entry; entries >> entry;) {
        names.push_back(entry.substr(0, entry.rfind("_ocl_")));
    }
    return names;
}

/// Size the indexer asks for BLOCK_SCORES (its second internal buffer); the memory pool may hand out a larger shared buffer.
size_t block_scores_bytes(primitive_inst& indexer) {
    const auto bufs = indexer.get_impl()->get_internal_buffer_descs(*indexer.get_impl_params());
    return bufs.size() > 1 ? bufs[1].m_layout.bytes_count() : 0;
}

void read_pair_outputs(network& net, pair_outputs& out) {
    auto indexer = net.get_primitive("indexer");
    out.plan.sel = read_i32(indexer->output_memory_ptr(0));
    out.plan.count = read_i32(indexer->output_memory_ptr(1));
    // Dynamic networks may keep a larger buffer from an earlier call.
    out.plan.sel.resize(indexer->get_output_layout(0).count());
    out.plan.count.resize(indexer->get_output_layout(1).count());
    out.indexer_kernels = executed_kernels(net, "indexer");
    out.attention_kernels = executed_kernels(net, "attn");
    out.score_scratch_bytes = block_scores_bytes(*indexer);
}

enum class IndexerPath { Decode, Dpas, Fused };
enum class AttnPath { Scalar, Dpas, GqaDpas, GqaSplit, Split };

/// Expected kernel routing of one pair execution; `score_chunks` counts BLOCK_SCORES row chunks and
/// `score_scratch_bytes` (0: not checked) is the size of the BLOCK_SCORES buffer.
struct route {
    IndexerPath indexer;
    AttnPath attention;
    size_t score_chunks = 1;
    size_t score_scratch_bytes = 0;
};

std::vector<std::string> expected_indexer_kernels(bool paged, const route& r) {
    std::vector<std::string> k = {paged ? "qsa_indexer_prepare_paged" : "qsa_indexer_prepare_dense"};
    for (size_t i = 0; i < r.score_chunks; i++) {
        switch (r.indexer) {
        case IndexerPath::Decode:
            k.insert(k.end(), {"qsa_indexer_score_partition", "qsa_indexer_topk_decode"});
            break;
        case IndexerPath::Dpas:
            k.insert(k.end(), {"qsa_indexer_score_dpas", "qsa_indexer_topk"});
            break;
        case IndexerPath::Fused:
            // There is no single-thread fused kernel: partition scorer + prefill top-k.
            k.insert(k.end(), {"qsa_indexer_score_partition", "qsa_indexer_topk"});
            break;
        }
    }
    return k;
}

std::vector<std::string> expected_attention_kernels(bool paged, const route& r) {
    const std::string base = paged ? "sparse_attention_paged" : "sparse_attention_dense";
    std::vector<std::string> k;
    if (paged) {
        k.push_back("sparse_attention_kv_write");
    }
    switch (r.attention) {
    case AttnPath::Scalar:
        k.push_back(base);
        break;
    case AttnPath::Dpas:
        k.push_back(base + "_dpas");
        break;
    case AttnPath::GqaDpas:
        k.push_back(base + "_gqa_dpas");
        break;
    case AttnPath::GqaSplit:
        k.insert(k.end(), {base + "_gqa_dpas_split", base + "_split_reduce"});
        break;
    case AttnPath::Split:
        k.insert(k.end(), {base + "_split", base + "_split_reduce"});
        break;
    }
    return k;
}

/// Mirrors qsa::xmx_allowed(): the systolic kernels are only routed on Xe2+ (so not on DG2) and can be switched off by
/// the QSA_OCL_DISABLE_XMX debug option (env OV_GPU_QSA_OCL_DISABLE_XMX).
bool xmx_routes_enabled() {
    auto& engine = get_test_engine();
    ExecutionConfig config = get_test_default_config(engine);
    config.finalize(engine);
    if (GPU_DEBUG_VALUE_OR(config.get_qsa_ocl_disable_xmx(), false)) {
        return false;
    }
    const auto& info = engine.get_device_info();
    return info.arch >= gpu_arch::xe2 && info.supports_immad;
}

/// Route the plugin takes without XMX; `kv_len` is the dense key length (SparseSDPA splits decode from 2048 on).
route resolve_route(const route& r, bool paged, size_t kv_len) {
    if (xmx_routes_enabled()) {
        return r;
    }
    constexpr size_t dense_split_min_kv = 2048;
    route out = r;
    if (out.indexer == IndexerPath::Dpas) {
        out.indexer = IndexerPath::Fused;
    }
    if (out.attention == AttnPath::Dpas || out.attention == AttnPath::GqaDpas) {
        out.attention = AttnPath::Scalar;
    } else if (out.attention == AttnPath::GqaSplit) {
        out.attention = (paged || kv_len >= dense_split_min_kv) ? AttnPath::Split : AttnPath::Scalar;
    }
    return out;
}

void expect_route(bool paged, const pair_outputs& gpu, const route& expected, size_t kv_len = 0) {
    const auto r = resolve_route(expected, paged, kv_len);
    EXPECT_EQ(gpu.indexer_kernels, expected_indexer_kernels(paged, r));
    EXPECT_EQ(gpu.attention_kernels, expected_attention_kernels(paged, r));
    if (r.score_scratch_bytes != 0) {
        EXPECT_EQ(gpu.score_scratch_bytes, r.score_scratch_bytes);
    }
}

pair_outputs run_paged_pair(engine& engine, const split_reference& ref) {
    auto net = build_paged_network(engine, paged_inputs_from_reference(ref), Stage::Pair);
    auto outputs = net->execute();
    pair_outputs out;
    out.attn = read_f16(outputs.at("attn").get_memory());
    read_pair_outputs(*net, out);
    return out;
}

/// [Hq, L, Dv] (B == 1) -> token-major [L, Hq*Dv], the reference's layout.
std::vector<float> bhld_to_token_major(const std::vector<float>& bhld, const split_dims& d, size_t q_len) {
    std::vector<float> out(bhld.size());
    for (size_t t = 0; t < q_len; t++) {
        for (size_t h = 0; h < d.Hq; h++) {
            for (size_t j = 0; j < d.Dv; j++) {
                out[(t * d.Hq + h) * d.Dv + j] = bhld[(h * q_len + t) * d.Dv + j];
            }
        }
    }
    return out;
}

/// Combined absolute+relative error summary (numpy-`allclose`-style), plus a non-finite
/// count so a corrupted/overflowing kernel output fails loudly instead of silently
/// skewing the mean.
struct error_stats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double mean_abs = 0.0;
    size_t count = 0;
    size_t non_finite = 0;
};

error_stats compute_error_stats(const std::vector<float>& actual, const std::vector<float>& expected) {
    error_stats s;
    double sum_abs = 0.0;
    for (size_t i = 0; i < expected.size(); i++) {
        if (!std::isfinite(actual[i])) {
            s.non_finite++;
            continue;
        }
        const double err = std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        sum_abs += err;
        s.max_abs = std::max(s.max_abs, err);
        s.max_rel = std::max(s.max_rel, err / std::max(1e-6, std::fabs(static_cast<double>(expected[i]))));
        s.count++;
    }
    s.mean_abs = s.count ? sum_abs / static_cast<double>(s.count) : 0.0;
    return s;
}

void print_error_stats(const char* label, const error_stats& s) {
    std::cout << "QSA_PRECISION " << label << " n=" << s.count << " non_finite=" << s.non_finite << " max_abs=" << s.max_abs << " mean_abs=" << s.mean_abs
              << " max_rel=" << s.max_rel << std::endl;
}

/// Expects `gpu` to be finite and within atol + rtol * |expected| of `expected`.
void expect_attention_close(const char* label, const std::vector<float>& gpu, const std::vector<float>& expected, float rtol, float atol) {
    const auto stats = compute_error_stats(gpu, expected);
    print_error_stats(label, stats);
    EXPECT_EQ(stats.non_finite, 0u);
    size_t mismatches = 0;
    for (size_t i = 0; i < expected.size(); i++) {
        if (std::fabs(gpu[i] - expected[i]) > atol + rtol * std::fabs(expected[i]) && mismatches++ < 8) {
            ADD_FAILURE() << "attn[" << i << "] gpu=" << gpu[i] << " ref=" << expected[i];
        }
    }
    EXPECT_EQ(mismatches, 0u);
}

/// Token-major [L, H*D] -> [H, L, D] (B == 1), the layout of the dense attention inputs.
std::vector<float> token_major_to_bhld(const std::vector<float>& token_major, size_t q_len, size_t heads, size_t dim) {
    std::vector<float> out(token_major.size());
    for (size_t l = 0; l < q_len; l++) {
        for (size_t h = 0; h < heads; h++) {
            for (size_t j = 0; j < dim; j++) {
                out[(h * q_len + l) * dim + j] = token_major[(l * heads + h) * dim + j];
            }
        }
    }
    return out;
}

/// An f16 or f32 tensor of `shape` holding `data`.
ov::Tensor make_tensor(ov::element::Type type, const ov::Shape& shape, const std::vector<float>& data) {
    OPENVINO_ASSERT(type == ov::element::f16 || type == ov::element::f32);
    ov::Tensor tensor(type, shape);
    if (type == ov::element::f16) {
        std::transform(data.begin(), data.end(), tensor.data<ov::float16>(), [](float v) {
            return ov::float16(v);
        });
    } else {
        std::copy(data.begin(), data.end(), tensor.data<float>());
    }
    return tensor;
}

ov::Tensor make_i32_tensor(const ov::Shape& shape, const std::vector<int32_t>& data) {
    ov::Tensor tensor(ov::element::i32, shape);
    std::copy(data.begin(), data.end(), tensor.data<int32_t>());
    return tensor;
}

/// With QSA_DUMP_DIR set, writes the GPU attention output and selection plan of every validated pair so that two runs
/// can be diffed directly.
void dump_pair_outputs(const pair_outputs& gpu) {
    const char* dir = std::getenv("QSA_DUMP_DIR");
    if (dir == nullptr) {
        return;
    }
    static int counter = 0;
    const std::string base = std::string(dir) + "/" + ::testing::UnitTest::GetInstance()->current_test_info()->name() + "_" + std::to_string(counter++);
    auto write = [&](const std::string& suffix, const auto& v) {
        std::ofstream f(base + suffix, std::ios::binary);
        f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
    };
    write(".attn.f32", gpu.attn);
    write(".sel.i32", gpu.plan.sel);
    write(".count.i32", gpu.plan.count);
}

void validate_selection(const split_reference& ref, const selection_plan& plan, std::vector<std::vector<size_t>>& selections) {
    const auto& d = ref.d;
    ASSERT_EQ(plan.count.size(), ref.q_len);
    ASSERT_EQ(plan.sel.size(), ref.q_len * d.block_topk);
    selections.resize(ref.q_len);
    for (size_t t = 0; t < ref.q_len; t++) {
        const auto scored = ref.scored_blocks(t);
        const size_t expected_count = std::min(d.block_topk, scored.size());
        ASSERT_EQ(static_cast<size_t>(plan.count[t]), expected_count) << "t=" << t;
        if (expected_count == 0) {
            continue;
        }
        std::vector<float> score_of(scored.size());
        for (const auto& [score, block] : scored) {
            score_of[block] = score;
        }
        const float kth = scored[expected_count - 1].first;
        const float tol = 1e-2f * std::max(1.0f, std::fabs(kth));
        std::set<size_t> seen;
        for (size_t i = 0; i < expected_count; i++) {
            const int32_t b = plan.sel[t * d.block_topk + i];
            ASSERT_GE(b, 0) << "t=" << t << " i=" << i;
            ASSERT_LT(static_cast<size_t>(b), scored.size()) << "t=" << t << " selected an incomplete block";
            ASSERT_TRUE(seen.insert(static_cast<size_t>(b)).second) << "t=" << t << " selected block " << b << " twice";
            EXPECT_GE(score_of[b], kth - tol) << "t=" << t << " block " << b << " is not in the top-" << expected_count;
        }
        selections[t].assign(seen.begin(), seen.end());
    }
}

/// Checks the GPU plan against the reference scores, then compares attention computed
/// over that same plan using a combined absolute+relative tolerance.
void validate_pair(const split_reference& ref, const pair_outputs& gpu, float atol, float rtol) {
    dump_pair_outputs(gpu);
    const auto& d = ref.d;
    std::vector<std::vector<size_t>> selections;
    validate_selection(ref, gpu.plan, selections);
    if (::testing::Test::HasFatalFailure()) {
        return;
    }

    const auto expected = ref.attention(selections);
    ASSERT_EQ(gpu.attn.size(), expected.size());
    const auto stats = compute_error_stats(gpu.attn, expected);
    print_error_stats("attention", stats);
    EXPECT_EQ(stats.non_finite, 0u) << "attention output contains non-finite values";

    size_t mismatches = 0;
    for (size_t i = 0; i < expected.size(); i++) {
        const float tol = atol + rtol * std::fabs(expected[i]);
        if (std::isfinite(gpu.attn[i]) && std::fabs(gpu.attn[i] - expected[i]) > tol && mismatches++ < 8) {
            ADD_FAILURE() << "attn[" << i << "] (t=" << i / (d.Hq * d.Dv) << ") gpu=" << gpu.attn[i] << " ref=" << expected[i] << " tol=" << tol;
        }
    }
    EXPECT_EQ(mismatches, 0u);
}

/// Checks the dense state outputs against `refs`: the summary of every complete block, and
/// the staged raw keys and first-token RoPE row of the new incomplete block.
void validate_dense_state(network& net, const dense_inputs& in, const std::vector<split_reference>& refs) {
    using Out = ov::op::internal::QSAIndexer::OutputIdx;
    const auto& d = in.d;
    auto indexer = net.get_primitive("indexer");
    const auto summary = read_f16(indexer->output_memory_ptr(Out::BLOCK_INDEX_KEYS_CACHE));
    const auto raw = read_f16(indexer->output_memory_ptr(Out::PAST_INCOMPLETE_RAW_K));
    const auto rope = read_f16(indexer->output_memory_ptr(Out::PAST_INCOMPLETE_ROPE));
    ASSERT_EQ(indexer->get_output_layout(Out::BLOCK_INDEX_KEYS_CACHE).count(), in.batch * in.summary_cap * d.Di);
    ASSERT_EQ(indexer->get_output_layout(Out::PAST_INCOMPLETE_RAW_K).count(), in.batch * (d.r - 1) * d.Di);
    ASSERT_EQ(indexer->get_output_layout(Out::PAST_INCOMPLETE_ROPE).count(), in.batch * 2 * d.rotary);
    for (size_t b = 0; b < refs.size(); b++) {
        const auto& ref = refs[b];
        const size_t total = ref.total_len();
        SCOPED_TRACE("state of row " + std::to_string(b) + " key_length=" + std::to_string(total));
        size_t mismatches = 0;
        for (size_t blk = 0; blk < total / d.r; blk++) {
            const auto expected = ref.summary(blk);
            for (size_t j = 0; j < d.Di; j++) {
                const float got = summary[(b * in.summary_cap + blk) * d.Di + j];
                if (!(std::fabs(got - expected[j]) <= 1e-2f + 1e-2f * std::fabs(expected[j])) && mismatches++ < 8) {
                    ADD_FAILURE() << "summary[" << blk << "][" << j << "] gpu=" << got << " ref=" << expected[j];
                }
            }
        }
        const size_t staged = total % d.r;
        const size_t first = total - staged;
        for (size_t i = 0; i < staged * d.Di; i++) {
            if (raw[b * (d.r - 1) * d.Di + i] != ref.raw_index_keys_all[first * d.Di + i] && mismatches++ < 8) {
                ADD_FAILURE() << "staged key " << i / d.Di << "[" << i % d.Di << "] gpu=" << raw[b * (d.r - 1) * d.Di + i]
                              << " ref=" << ref.raw_index_keys_all[first * d.Di + i];
            }
        }
        if (staged != 0) {
            const auto expected = rope_state_row(ref.rotary, d.rotary, ref.positions[first]);
            for (size_t j = 0; j < expected.size(); j++) {
                if (rope[b * 2 * d.rotary + j] != static_cast<float>(ov::float16(expected[j])) && mismatches++ < 8) {
                    ADD_FAILURE() << "rope state[" << j << "] gpu=" << rope[b * 2 * d.rotary + j] << " ref=" << expected[j];
                }
            }
        }
        EXPECT_EQ(mismatches, 0u);
    }
}

/// Validates a dense network execution row by row: the real rows of each batch row against
/// its reference, the left-padding rows (no selection, zero attention), and the state.
void validate_dense_outputs(network& net, const dense_inputs& in, const std::vector<split_reference>& refs, const route* r, float atol, float rtol) {
    const auto& d = in.d;
    const size_t L = in.q_len;
    const size_t K = d.block_topk;
    // The test config may use an out-of-order queue: wait for every kernel before reading back.
    net.get_stream().finish();
    pair_outputs all;
    auto attn_inst = net.get_primitive("attn");
    auto attn = read_f16(attn_inst->output_memory_ptr(0));
    attn.resize(attn_inst->get_output_layout().count());
    read_pair_outputs(net, all);
    if (r != nullptr) {
        expect_route(false, all, *r, in.kv_len);
    }
    ASSERT_EQ(all.plan.count.size(), in.batch * L);
    ASSERT_EQ(attn.size(), in.batch * d.Hq * L * d.Dv);
    for (size_t b = 0; b < refs.size(); b++) {
        const auto& ref = refs[b];
        const size_t pad = dense_pad(in, b);
        SCOPED_TRACE("row " + std::to_string(b) + " past_len=" + std::to_string(ref.past_len) + " q_len=" + std::to_string(ref.q_len));
        size_t bad_padding = 0;
        for (size_t l = 0; l < pad; l++) {
            bad_padding += static_cast<size_t>(all.plan.count[b * L + l] != 0);
            for (size_t i = 0; i < K; i++) {
                bad_padding += static_cast<size_t>(all.plan.sel[(b * L + l) * K + i] != -1);
            }
            for (size_t h = 0; h < d.Hq; h++) {
                for (size_t j = 0; j < d.Dv; j++) {
                    bad_padding += static_cast<size_t>(attn[((b * d.Hq + h) * L + l) * d.Dv + j] != 0.0f);
                }
            }
        }
        EXPECT_EQ(bad_padding, 0u) << "left-padding rows must select nothing and output zeros";

        pair_outputs one;
        one.plan.sel.assign(all.plan.sel.begin() + (b * L + pad) * K, all.plan.sel.begin() + (b + 1) * L * K);
        one.plan.count.assign(all.plan.count.begin() + b * L + pad, all.plan.count.begin() + (b + 1) * L);
        one.attn.resize(ref.q_len * d.Hq * d.Dv);
        for (size_t t = 0; t < ref.q_len; t++) {
            for (size_t h = 0; h < d.Hq; h++) {
                for (size_t j = 0; j < d.Dv; j++) {
                    one.attn[(t * d.Hq + h) * d.Dv + j] = attn[((b * d.Hq + h) * L + pad + t) * d.Dv + j];
                }
            }
        }
        validate_pair(ref, one, atol, rtol);
    }
    validate_dense_state(net, in, refs);
}

/// One static dense network over `refs` (one batch row each), validated row by row.
void run_dense_rows(engine& engine, const std::vector<split_reference>& refs, const route& r, float atol, float rtol, bool caching = false) {
    const auto in = dense_inputs_from_references(refs);
    auto net = build_dense_network(engine, in, Stage::Pair, false, caching);
    net->execute();
    validate_dense_outputs(*net, in, refs, &r, atol, rtol);
}

void validate_and_run_pair(bool paged, engine& engine, const split_reference& ref, const route& r, float atol, float rtol) {
    if (!paged) {
        run_dense_rows(engine, {ref}, r, atol, rtol);
        return;
    }
    const auto gpu = run_paged_pair(engine, ref);
    expect_route(paged, gpu, r);
    validate_pair(ref, gpu, atol, rtol);
}

void run_pair_case(bool paged, const split_dims& d, size_t past_len, size_t q_len, Positions kind, const route& r, float rtol, float atol, float scale) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const auto ref = make_split_reference(rg, d, past_len, q_len, kind, scale);
    validate_and_run_pair(paged, engine, ref, r, atol, rtol);
}

void run_pair_test(bool paged,
                   const split_dims& d,
                   size_t past_len,
                   size_t q_len,
                   Positions kind,
                   const route& r,
                   float rtol,
                   float atol = 2e-3f,
                   float scale = 1.0f) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    ASSERT_GT((past_len + q_len) / d.r, d.block_topk) << "the selection must drop some complete blocks to be meaningful";
    run_pair_case(paged, d, past_len, q_len, kind, r, rtol, atol, scale);
}

/// Short context: every query sees at most block_topk complete blocks, so top-k selects all of them.
void run_full_selection_pair_test(bool paged, const split_dims& d, size_t past_len, size_t q_len, const route& r, float rtol, float atol = 2e-3f) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    ASSERT_LE((past_len + q_len) / d.r, d.block_topk);
    run_pair_case(paged, d, past_len, q_len, Positions::Sequential, r, rtol, atol, 1.0f);
}

/// Independent references sharing the norm gains the network takes as single constants.
std::vector<split_reference> make_batch_references(const split_dims& d, const std::vector<std::pair<size_t, size_t>>& seqs) {
    tests::random_generator rg(GET_SUITE_NAME);
    std::vector<split_reference> refs;
    for (const auto& [past_len, q_len] : seqs) {
        refs.push_back(make_split_reference(rg, d, past_len, q_len, Positions::Sequential));
        refs.back().q_norm = refs.front().q_norm;
        refs.back().k_norm = refs.front().k_norm;
    }
    return refs;
}

/// One paged batch: each sequence gets its own contiguous run of pages.
paged_inputs pack_paged_inputs(const std::vector<split_reference>& refs) {
    paged_inputs in;
    in.block_indices_begins = {0};
    in.subsequence_begins = {0};
    for (size_t i = 0; i < refs.size(); i++) {
        auto one = paged_inputs_from_reference(refs[i]);
        if (i == 0 || one.d.max_positions > in.d.max_positions) {
            in.d = one.d;  // sequential positions: a longer rotary table is a superset
            in.rotary = one.rotary;
        }
        in.spp = one.spp;
        for (int32_t page : one.block_indices) {
            in.block_indices.push_back(page + static_cast<int32_t>(in.num_pages));
        }
        in.num_pages += one.num_pages;
        in.block_indices_begins.push_back(static_cast<int32_t>(in.num_pages));
        in.q_len += one.q_len;
        in.subsequence_begins.push_back(static_cast<int32_t>(in.q_len));
        in.past_lens.push_back(one.past_lens[0]);
        in.q_norm = one.q_norm;
        in.k_norm = one.k_norm;
        for (auto [dst, src] : {std::pair{&in.index_query, &one.index_query},
                                {&in.raw_index_keys, &one.raw_index_keys},
                                {&in.query, &one.query},
                                {&in.key, &one.key},
                                {&in.value, &one.value},
                                {&in.key_cache, &one.key_cache},
                                {&in.value_cache, &one.value_cache},
                                {&in.raw_k_cache, &one.raw_k_cache},
                                {&in.block_index_keys_cache, &one.block_index_keys_cache}}) {
            append(*dst, *src);
        }
        append(in.position_ids, one.position_ids);
        append(in.position_cache, one.position_cache);
    }
    in.qb_start = in.subsequence_begins;
    return in;
}

void validate_slices(bool paged, const std::vector<split_reference>& refs, const pair_outputs& all, const route& r, float atol, float rtol) {
    expect_route(paged, all, r);
    const auto& d = refs.front().d;
    size_t t0 = 0;
    for (const auto& ref : refs) {
        pair_outputs one;
        one.plan.sel.assign(all.plan.sel.begin() + t0 * d.block_topk, all.plan.sel.begin() + (t0 + ref.q_len) * d.block_topk);
        one.plan.count.assign(all.plan.count.begin() + t0, all.plan.count.begin() + t0 + ref.q_len);
        one.attn.assign(all.attn.begin() + t0 * d.Hq * d.Dv, all.attn.begin() + (t0 + ref.q_len) * d.Hq * d.Dv);
        SCOPED_TRACE("sequence past_len=" + std::to_string(ref.past_len) + " q_len=" + std::to_string(ref.q_len));
        validate_pair(ref, one, atol, rtol);
        t0 += ref.q_len;
    }
}

/// Multi-sequence paged batch: all decode (q_len == 1 each) or mixed decode/prefill.
void run_paged_batch_test(const split_dims& d,
                          const std::vector<std::pair<size_t, size_t>>& seqs,
                          const route& r,
                          float rtol,
                          float atol = 2e-3f,
                          bool caching = false) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    auto& engine = get_test_engine();
    const auto refs = make_batch_references(d, seqs);
    auto net = build_paged_network(engine, pack_paged_inputs(refs), Stage::Pair, false, caching);
    auto outputs = net->execute();
    pair_outputs all;
    all.attn = read_f16(outputs.at("attn").get_memory());
    read_pair_outputs(*net, all);
    validate_slices(true, refs, all, r, atol, rtol);
}

/// Dense batch, one row per (past_len, q_len). Rows may differ in key length (their K/V
/// are left-padded to the longest row); a row with q_len below the longest q_len must have
/// past_len == 0 and is left-padded.
void run_dense_batch_test(const split_dims& d,
                          const std::vector<std::pair<size_t, size_t>>& rows,
                          const route& r,
                          float rtol,
                          float atol = 2e-3f,
                          bool caching = false) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    run_dense_rows(get_test_engine(), make_batch_references(d, rows), r, atol, rtol, caching);
}

/// Dense batch of `batch` identical-length rows.
void run_dense_batch_test(const split_dims& d, size_t batch, size_t past_len, size_t q_len, const route& r, float rtol, float atol = 2e-3f) {
    run_dense_batch_test(d, std::vector<std::pair<size_t, size_t>>(batch, {past_len, q_len}), r, rtol, atol);
}

/// `full` restricted to its first `past_len + q_len` tokens, the last `q_len` being queries.
/// `full` must have been built with past_len == 0, so it holds every token's query.
split_reference slice_reference(const split_reference& full, size_t past_len, size_t q_len) {
    const auto& d = full.d;
    const size_t total = past_len + q_len;
    split_reference ref;
    ref.d = d;
    ref.past_len = past_len;
    ref.q_len = q_len;
    ref.positions.assign(full.positions.begin(), full.positions.begin() + total);
    ref.raw_index_keys_all.assign(full.raw_index_keys_all.begin(), full.raw_index_keys_all.begin() + total * d.Di);
    ref.index_query_cur.assign(full.index_query_cur.begin() + past_len * d.Hiq * d.Di, full.index_query_cur.begin() + total * d.Hiq * d.Di);
    ref.key_all.assign(full.key_all.begin(), full.key_all.begin() + total * d.Hkv * d.Dh);
    ref.value_all.assign(full.value_all.begin(), full.value_all.begin() + total * d.Hkv * d.Dv);
    ref.query_cur.assign(full.query_cur.begin() + past_len * d.Hq * d.Dh, full.query_cur.begin() + total * d.Hq * d.Dh);
    ref.q_norm = full.q_norm;
    ref.k_norm = full.k_norm;
    ref.rotary = full.rotary;
    return ref;
}

/// Functional state across calls: ONE dynamic dense network runs a sequence chunk by chunk,
/// and every call after the first consumes the state outputs (block_index_keys_cache, staged raw keys,
/// RoPE row) the previous call returned, as ReadValue/Assign would carry them.
void run_dense_state_chain_test(const split_dims& d, const std::vector<size_t>& q_lens, float rtol, float atol = 2e-3f) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    using Out = ov::op::internal::QSAIndexer::OutputIdx;
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const auto full = make_split_reference(rg, d, 0, std::accumulate(q_lens.begin(), q_lens.end(), size_t{0}), Positions::MRoPELike);
    std::unique_ptr<network> net;
    std::vector<float> summary, raw, rope;
    size_t summary_cap = 0;
    size_t past_len = 0;
    for (size_t q_len : q_lens) {
        SCOPED_TRACE("past_len=" + std::to_string(past_len) + " q_len=" + std::to_string(q_len));
        const auto ref = slice_reference(full, past_len, q_len);
        auto in = dense_inputs_from_reference(ref);
        if (net) {
            // Previous state, summary grown to this call's capacity (zero-filled tail).
            in.block_index_keys_cache.assign(in.summary_cap * d.Di, 0.0f);
            std::copy_n(summary.begin(), summary_cap * d.Di, in.block_index_keys_cache.begin());
            in.raw_state = raw;
            in.rope_state = rope;
            set_dense_inputs(engine, *net, in, Stage::Pair, true);
        } else {
            net = build_dense_network(engine, in, Stage::Pair, true);
        }
        net->execute();
        validate_dense_outputs(*net, in, {ref}, nullptr, atol, rtol);

        auto indexer = net->get_primitive("indexer");
        auto read_state = [&](size_t out) {
            auto values = read_f16(indexer->output_memory_ptr(out));
            values.resize(indexer->get_output_layout(out).count());
            return values;
        };
        summary = read_state(Out::BLOCK_INDEX_KEYS_CACHE);
        raw = read_state(Out::PAST_INCOMPLETE_RAW_K);
        rope = read_state(Out::PAST_INCOMPLETE_ROPE);
        summary_cap = in.summary_cap;
        past_len += q_len;
    }
}

/// Caps the BLOCK_SCORES scratch of every network built by the tests, so the score chunk loop runs several times.
struct scoped_score_budget {
    explicit scoped_score_budget(size_t bytes) {
        test_score_budget_bytes() = static_cast<int>(bytes);
    }
    ~scoped_score_budget() {
        test_score_budget_bytes() = 0;
    }
};

const route decode_gqa{IndexerPath::Decode, AttnPath::GqaSplit};
const route dpas_gqa{IndexerPath::Dpas, AttnPath::GqaDpas};
const route dpas_dpas{IndexerPath::Dpas, AttnPath::Dpas};
const route decode_scalar{IndexerPath::Decode, AttnPath::Scalar};
const route decode_split{IndexerPath::Decode, AttnPath::Split};
const route fused_scalar{IndexerPath::Fused, AttnPath::Scalar};

// Decode batches: Q2 score_partition + top-k, Q3 GQA-DPAS (GQA dims).
// query / key / value cropped from one fused projection: the crops must not be turned into padded in-place views, because
// sparse_pa steps its token rows by the logical width. The result must equal the one with three separate inputs.
TEST(qsa_ops_gpu_test, paged_sparse_attention_reads_split_qkv_inputs) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    auto& engine = get_test_engine();
    const auto d = gqa_dims();
    const auto in = paged_inputs_synthetic(d, 0, 48);

    auto plain = build_paged_network(engine, in, Stage::AttentionOnly);
    const auto expected = read_f16(plain->execute().at("attn").get_memory());

    auto split = build_paged_network(engine, in, Stage::AttentionOnly, false, false, true);
    for (const char* id : {"query", "key", "value"}) {
        EXPECT_FALSE(split->get_primitive(id)->can_be_optimized()) << id << " must stay a real copy: sparse_pa reads dense rows";
    }
    auto outputs = split->execute();
    const std::pair<const char*, const std::vector<float>*> parts[] = {{"query", &in.query}, {"key", &in.key}, {"value", &in.value}};
    for (const auto& [id, ref] : parts) {
        mem_lock<float, mem_lock_type::read> lock(outputs.at(std::string(id) + "_f32").get_memory(), get_test_stream());
        ASSERT_EQ(lock.size(), ref->size()) << id;
        size_t bad = 0;
        for (size_t i = 0; i < ref->size(); i++) {
            bad += static_cast<float>(ov::float16((*ref)[i])) != lock[i] ? 1 : 0;
        }
        EXPECT_EQ(bad, 0u) << id << " crop output differs from the fused projection slice";
    }
    const auto actual = read_f16(outputs.at("attn").get_memory());

    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); i++) {
        ASSERT_EQ(actual[i], expected[i]) << "at " << i;
    }
}

TEST(qsa_ops_gpu_test, gqa_paged_batch_decode_matches_reference) {
    run_paged_batch_test(gqa_dims(), {{2051, 1}, {2100, 1}, {2300, 1}}, decode_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_batch_decode_matches_reference) {
    run_dense_batch_test(gqa_dims(), 3, 2051, 1, decode_gqa, 3e-3f);
}

// Same, with a one-row BLOCK_SCORES budget. The paged scratch row is sized from the page table
// (past_lens stay in GPU memory), i.e. the whole page pool, so only one row fits per
// chunk: 3 chunks of one sequence each.
TEST(qsa_ops_gpu_test, gqa_paged_batch_decode_chunked_scores_match_reference) {
    scoped_score_budget budget(1);
    run_paged_batch_test(gqa_dims(), {{2051, 1}, {2100, 1}, {2300, 1}}, {IndexerPath::Decode, AttnPath::GqaSplit, 3}, 3e-3f);
}

// Budget of two rows: a full chunk followed by a partial one.
TEST(qsa_ops_gpu_test, gqa_dense_batch_decode_partial_last_chunk_matches_reference) {
    scoped_score_budget budget(6144);
    run_dense_batch_test(gqa_dims(), 3, 2051, 1, {IndexerPath::Decode, AttnPath::GqaSplit, 2}, 3e-3f);
}

// The systolic scorer chunks whole 16-query tiles: 96 tokens in 6 chunks, with sequence starts (20, 65) inside a tile.
TEST(qsa_ops_gpu_test, gqa_paged_batch_prefill_chunked_scores_match_reference) {
    if (qsa_ops_available() && !xmx_routes_enabled()) {
        GTEST_SKIP() << "The chunked systolic scorer needs XMX";
    }
    scoped_score_budget budget(1);
    run_paged_batch_test(gqa_dims(), {{2040, 20}, {1990, 45}, {2060, 31}}, {IndexerPath::Dpas, AttnPath::GqaDpas, 6}, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_batch_prefill_chunked_scores_match_reference) {
    if (qsa_ops_available() && !xmx_routes_enabled()) {
        GTEST_SKIP() << "The chunked systolic scorer needs XMX";
    }
    scoped_score_budget budget(1);
    run_dense_batch_test(gqa_dims(), {{2044, 64}, {0, 40}, {0, 64}}, {IndexerPath::Dpas, AttnPath::GqaDpas, 12}, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_paged_batch_mixed_model_cache_round_trip_matches_reference) {
    run_paged_batch_test(gqa_dims(), {{2100, 1}, {1990, 64}, {2060, 1}}, dpas_gqa, 3e-3f, 2e-3f, true);
}

TEST(qsa_ops_gpu_test, gqa_dense_batch_prefill_model_cache_round_trip_matches_reference) {
    run_dense_batch_test(gqa_dims(), {{2044, 64}, {0, 40}, {0, 64}}, dpas_gqa, 3e-3f, 2e-3f, true);
}

// Mixed batches (decode + prefill sequences in one call): dpas Q2 with GQA dims, the
// fused non-dpas Q2 with the toy dims (Di = 16 fails the dpas score gate).
TEST(qsa_ops_gpu_test, gqa_paged_batch_mixed_matches_reference) {
    run_paged_batch_test(gqa_dims(), {{2100, 1}, {1990, 64}, {2060, 1}}, dpas_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, paged_batch_mixed_fused_score_topk_matches_reference) {
    run_paged_batch_test(split_dims{}, {{20, 1}, {22, 42}, {30, 1}}, fused_scalar, 2e-2f);
}

TEST(qsa_ops_gpu_test, paged_batch_decode_toy_dims_matches_reference) {
    run_paged_batch_test(split_dims{}, {{20, 1}, {37, 1}, {63, 1}}, decode_split, 2e-2f);
}

// ---------------------------------------------------------------------------
// Multi-batch dense rows of different key lengths: K/V of shorter rows are left-padded
// (logical key j at S - key_length + j), and rows shorter than L are fresh, left-padded
// sequences whose padding queries select nothing and output zeros. Padding storage is
// NaN, so any read of it fails the comparison.
// ---------------------------------------------------------------------------

TEST(qsa_ops_gpu_test, dense_batch_left_padding_fused_scalar_matches_reference) {
    run_dense_batch_test(split_dims{}, {{20, 44}, {0, 30}, {0, 44}, {0, 3}}, fused_scalar, 2e-2f);
}

TEST(qsa_ops_gpu_test, dense_batch_ragged_decode_scalar_matches_reference) {
    run_dense_batch_test(split_dims{}, {{63, 1}, {20, 1}, {37, 1}}, decode_scalar, 2e-2f);
}

TEST(qsa_ops_gpu_test, dense_batch_ragged_long_decode_split_matches_reference) {
    run_dense_batch_test(split_dims{}, {{2051, 1}, {15, 1}}, decode_split, 2e-2f);
}

// Padding spans whole and partial 16-query tiles of the plain DPAS kernel.
TEST(qsa_ops_gpu_test, dense_batch_left_padding_plain_dpas_matches_reference) {
    run_dense_batch_test(non_gqa_dpas_dims(), {{2051, 33}, {0, 9}, {0, 20}}, dpas_dpas, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_batch_left_padding_prefill_matches_reference) {
    run_dense_batch_test(gqa_dims(), {{2044, 64}, {0, 40}, {0, 64}}, dpas_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_batch_ragged_decode_matches_reference) {
    run_dense_batch_test(gqa_dims(), {{2100, 1}, {15, 1}, {2051, 1}}, decode_gqa, 3e-3f);
}

// ---------------------------------------------------------------------------
// Functional state across calls: each call consumes the state the previous call returned,
// including staged keys of an incomplete block that a later call completes.
// ---------------------------------------------------------------------------

TEST(qsa_ops_gpu_test, dense_state_carries_across_calls) {
    run_dense_state_chain_test(split_dims{}, {37, 1, 1, 6, 1, 3, 2}, 2e-2f);
}

// The first call leaves an incomplete block (130 % 4 == 2) that the following calls complete; the top-k boundary of the
// GQA kernels is covered by the gqa_*_crossing_topk_boundary tests.
TEST(qsa_ops_gpu_test, gqa_dense_state_carries_across_calls) {
    run_dense_state_chain_test(gqa_dims(), {130, 1, 1, 17, 1}, 3e-3f);
}

// Toy Dh = 16 is below the 64-byte DPAS row minimum, so prefill takes the scalar Q3 kernel.
TEST(qsa_ops_gpu_test, paged_pair_mrope_positions_match_reference) {
    run_pair_test(true, split_dims{}, 22, 42, Positions::MRoPELike, fused_scalar, 2e-2f);
}

TEST(qsa_ops_gpu_test, dense_pair_mrope_positions_match_reference) {
    run_pair_test(false, split_dims{}, 22, 42, Positions::MRoPELike, fused_scalar, 2e-2f);
}

// Large GQA shapes: decode one token over a long history (partial last block
// completed by this call), and a 64-token prefill chunk on top of a cached prefix.
TEST(qsa_ops_gpu_test, gqa_paged_decode_matches_reference) {
    run_pair_test(true, gqa_dims(), 2103, 1, Positions::Sequential, decode_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_paged_prefill_mrope_matches_reference) {
    run_pair_test(true, gqa_dims(), 2046, 66, Positions::MRoPELike, dpas_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_decode_matches_reference) {
    run_pair_test(false, gqa_dims(), 2103, 1, Positions::Sequential, decode_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_prefill_matches_reference) {
    run_pair_test(false, gqa_dims(), 2044, 64, Positions::Sequential, dpas_gqa, 3e-3f);
}

// Prefill rows on both sides of the top-k boundary (510..514 complete blocks vs K = 512):
// one top-k dispatch mixes select-all rows with real selections.
TEST(qsa_ops_gpu_test, gqa_paged_prefill_crossing_topk_boundary_matches_reference) {
    run_pair_test(true, gqa_dims(), 2040, 17, Positions::Sequential, dpas_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_prefill_crossing_topk_boundary_matches_reference) {
    run_pair_test(false, gqa_dims(), 2040, 17, Positions::Sequential, dpas_gqa, 3e-3f);
}

// ---------------------------------------------------------------------------
// Short context: at most block_topk complete blocks, so the top-k selects every block
// without reading scores and early tokens attend to the causal tail only.
// ---------------------------------------------------------------------------

TEST(qsa_ops_gpu_test, gqa_paged_short_prefill_selects_every_block) {
    run_full_selection_pair_test(true, gqa_dims(), 0, 17, dpas_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_short_prefill_selects_every_block) {
    run_full_selection_pair_test(false, gqa_dims(), 0, 17, dpas_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_paged_short_decode_selects_every_block) {
    run_full_selection_pair_test(true, gqa_dims(), 15, 1, decode_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_short_decode_selects_every_block) {
    run_full_selection_pair_test(false, gqa_dims(), 15, 1, decode_gqa, 3e-3f);
}

// One decode batch with 4, exactly 512 (score bypass) and 513 (scored) complete blocks.
TEST(qsa_ops_gpu_test, gqa_paged_batch_decode_around_topk_boundary_matches_reference) {
    run_paged_batch_test(gqa_dims(), {{15, 1}, {2047, 1}, {2051, 1}}, decode_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_batch_decode_at_topk_boundary_matches_reference) {
    run_dense_batch_test(gqa_dims(), 2, 2047, 1, decode_gqa, 3e-3f);
}

// Short decode, a long decode and a fresh prefill sequence in one call.
TEST(qsa_ops_gpu_test, gqa_paged_batch_mixed_short_and_long_matches_reference) {
    run_paged_batch_test(gqa_dims(), {{15, 1}, {2051, 1}, {0, 17}}, dpas_gqa, 3e-3f);
}

// ---------------------------------------------------------------------------
// Plain (non-GQA) DPAS attention: dims that fail the GQA-DPAS gate but fit plain DPAS.
// q_len = 17 leaves a one-token last query tile; q_len = 16 is exactly one tile.
// ---------------------------------------------------------------------------

TEST(qsa_ops_gpu_test, paged_pair_plain_dpas_attention_matches_reference) {
    run_pair_test(true, non_gqa_dpas_dims(), 2051, 17, Positions::Sequential, dpas_dpas, 3e-3f);
}

TEST(qsa_ops_gpu_test, dense_pair_plain_dpas_attention_matches_reference) {
    run_pair_test(false, non_gqa_dpas_dims(), 2051, 17, Positions::Sequential, dpas_dpas, 3e-3f);
}

TEST(qsa_ops_gpu_test, paged_pair_plain_dpas_four_workers_matches_reference) {
    run_pair_test(true, wide_group_dims(), 2051, 16, Positions::Sequential, dpas_dpas, 3e-3f);
}

TEST(qsa_ops_gpu_test, paged_pair_plain_dpas_one_head_per_tile_matches_reference) {
    run_pair_test(true, mha_dpas_dims(), 2051, 17, Positions::Sequential, dpas_dpas, 3e-3f);
}

// Per-sequence query tiles: two single-token decode tiles plus a 16 + 1 prefill.
TEST(qsa_ops_gpu_test, paged_batch_mixed_plain_dpas_attention_matches_reference) {
    run_paged_batch_test(non_gqa_dpas_dims(), {{15, 1}, {2051, 1}, {2040, 17}}, dpas_dpas, 3e-3f);
}

// ---------------------------------------------------------------------------
// Decode split-KV threshold for non-GQA dims. Paged past_lens are GPU-resident, so it always
// splits; dense compares the whole K length (past_len + 1) with 2048.
// ---------------------------------------------------------------------------

TEST(qsa_ops_gpu_test, paged_batch_decode_uses_split) {
    run_paged_batch_test(non_gqa_dpas_dims(), {{2048, 1}, {3000, 1}}, decode_split, 3e-3f);
}

TEST(qsa_ops_gpu_test, dense_batch_decode_below_split_threshold_uses_scalar) {
    run_dense_batch_test(non_gqa_dpas_dims(), 2, 2046, 1, decode_scalar, 3e-3f);
}

TEST(qsa_ops_gpu_test, dense_batch_decode_at_split_threshold_uses_split) {
    run_dense_batch_test(non_gqa_dpas_dims(), 2, 2047, 1, decode_split, 3e-3f);
}

// ---------------------------------------------------------------------------
// Dedicated numerical-precision stress tests. `validate_pair()` always reports
// max_abs/max_rel error via a `QSA_PRECISION` log line (grep the test output) and
// asserts finiteness, in addition to the combined absolute+relative bound below.
// ---------------------------------------------------------------------------

TEST(qsa_ops_gpu_test, paged_pair_large_magnitude_inputs_stay_finite_and_accurate) {
    // Activations scaled to +-3 (vs. the usual +-1): dot products over Dh=256/Di=128
    // stay well inside the fp16 range (max 65504), exercising RMSNorm/RoPE/softmax at
    // several times the usual magnitude. The looser bound (vs. the other pair tests) is
    // deliberate: softmax is EXPONENTIALLY sensitive to logit differences, so at a larger
    // scale (bigger typical logits) the same small fp32-vs-double accumulation-order
    // difference between the GPU's DPAS reduction and this reference's summation gets
    // amplified into a visibly larger, but still small, output difference for a minority
    // of elements with closely competing logits -- this is expected floating-point
    // behavior, not a kernel bug, and a tighter bound here would be testing summation
    // order, not correctness.
    run_pair_test(true, gqa_dims(), 2044, 64, Positions::Sequential, dpas_gqa, /*rtol=*/1e-2f, /*atol=*/1e-2f, /*scale=*/3.0f);
}

TEST(qsa_ops_gpu_test, paged_pair_dominant_outlier_component_stays_accurate) {
    // One channel 40x the scale of the rest in both the first query token's index head
    // and the earliest historical index key: stresses RMSNorm's sum-of-squares reduction
    // (a single term dominating the accumulation) rather than merely scaling everything.
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    const auto d = gqa_dims();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    auto ref = make_split_reference(rg, d, 2044, 64, Positions::Sequential);
    ref.index_query_cur[0] = static_cast<float>(ov::float16(40.0f));
    ref.raw_index_keys_all[0] = static_cast<float>(ov::float16(40.0f));
    ref.summary_memo.clear();
    validate_and_run_pair(true, engine, ref, dpas_gqa, /*atol=*/4e-3f, /*rtol=*/5e-3f);
}

TEST(qsa_ops_gpu_test, dense_pair_dominant_outlier_component_stays_accurate) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    const auto d = gqa_dims();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    auto ref = make_split_reference(rg, d, 2044, 64, Positions::Sequential);
    ref.index_query_cur[0] = static_cast<float>(ov::float16(40.0f));
    ref.raw_index_keys_all[0] = static_cast<float>(ov::float16(40.0f));
    ref.summary_memo.clear();
    validate_and_run_pair(false, engine, ref, dpas_gqa, /*atol=*/4e-3f, /*rtol=*/5e-3f);
}

// Many more blocks than the prefill cases above: checks that per-block summary error and
// online-softmax accumulation error do not grow with the number of terms summed.
// More than 2048 complete blocks: the prefill top-k uses its widest work-group (16 subgroups), and
// per-block summary / online-softmax accumulation error must not grow with the number of terms.
TEST(qsa_ops_gpu_test, gqa_paged_long_context_accumulation_matches_reference) {
    run_pair_test(true, gqa_dims(), 8192, 17, Positions::Sequential, dpas_gqa, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_long_context_accumulation_matches_reference) {
    run_pair_test(false, gqa_dims(), 8192, 17, Positions::Sequential, dpas_gqa, 3e-3f);
}

// ---------------------------------------------------------------------------
// Dynamic shapes: ONE network built with dynamic layouts is executed for several
// (past_len, q_len). Every call must reuse the same shape-agnostic impls (no per-shape
// recompilation), pick its route at runtime and match the reference.
// ---------------------------------------------------------------------------

struct dynamic_step {
    size_t past_len;
    size_t q_len;
    route r;
};

std::map<std::string, memory::ptr> input_buffers(network& net) {
    std::map<std::string, memory::ptr> buffers;
    for (const auto& id : net.get_input_ids()) {
        buffers[id] = net.get_primitive(id)->output_memory_ptr();
    }
    return buffers;
}

/// Copies the inputs just set on `net` into the buffers of `prev` where the layout is unchanged and binds those buffers
/// again, as the plugin binds the same buffers on every inference. It binds a new view of each, as
/// RemoteTensorImpl::get_memory() does.
size_t rebind_previous_buffers(network& net, const std::map<std::string, memory::ptr>& prev) {
    size_t rebound = 0;
    for (const auto& [id, old_mem] : prev) {
        auto new_mem = net.get_primitive(id)->output_memory_ptr();
        if (!old_mem || !new_mem || old_mem == new_mem || old_mem->get_layout() != new_mem->get_layout()) {
            continue;
        }
        old_mem->copy_from(net.get_stream(), *new_mem, true);
        net.set_input_data(id, net.get_engine().reinterpret_buffer(*old_mem, old_mem->get_layout()));
        rebound++;
    }
    return rebound;
}

enum class InputBuffers {
    Fresh,      ///< new buffers on every call
    Reuse,      ///< the buffers of the previous call wherever the layout is unchanged
    Alternate,  ///< the buffers of the call before the previous one: two live buffer sets of one layout take turns
};

void run_dynamic_pair_test(bool paged,
                           const split_dims& d,
                           const std::vector<dynamic_step>& steps,
                           float rtol,
                           float atol = 2e-3f,
                           bool caching = false,
                           InputBuffers buffers = InputBuffers::Fresh) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    std::unique_ptr<network> net;
    const primitive_impl* indexer_impl = nullptr;
    const primitive_impl* attn_impl = nullptr;
    // The buffers of the last two calls, oldest first: holding them keeps both sets alive
    std::deque<std::map<std::string, memory::ptr>> bound_history;
    size_t rebound_total = 0;
    for (const auto& step : steps) {
        SCOPED_TRACE("past_len=" + std::to_string(step.past_len) + " q_len=" + std::to_string(step.q_len));
        const auto ref = make_split_reference(rg, d, step.past_len, step.q_len, Positions::Sequential);
        dense_inputs dense_in;
        if (paged) {
            const auto in = paged_inputs_from_reference(ref);
            if (net) {
                std::map<std::string, memory::ptr> prev;
                if (buffers == InputBuffers::Reuse) {
                    prev = input_buffers(*net);
                } else if (buffers == InputBuffers::Alternate && bound_history.size() == 2) {
                    prev = bound_history.front();
                }
                set_paged_inputs(engine, *net, in, Stage::Pair, true);
                rebound_total += rebind_previous_buffers(*net, prev);
            } else {
                net = build_paged_network(engine, in, Stage::Pair, true, caching);
            }
            if (buffers == InputBuffers::Alternate) {
                bound_history.push_back(input_buffers(*net));
                if (bound_history.size() > 2) {
                    bound_history.pop_front();
                }
            }
        } else {
            dense_in = dense_inputs_from_reference(ref);
            if (net) {
                set_dense_inputs(engine, *net, dense_in, Stage::Pair, true);
            } else {
                net = build_dense_network(engine, dense_in, Stage::Pair, true, caching);
            }
        }
        auto outputs = net->execute();
        pair_outputs gpu;
        auto attn = read_f16(outputs.at("attn").get_memory());
        attn.resize(net->get_primitive("attn")->get_output_layout().count());
        gpu.attn = paged ? attn : bhld_to_token_major(attn, ref.d, ref.q_len);
        read_pair_outputs(*net, gpu);

        const auto* indexer = net->get_primitive("indexer")->get_impl();
        const auto* attention = net->get_primitive("attn")->get_impl();
        ASSERT_TRUE(indexer->is_dynamic());
        ASSERT_TRUE(attention->is_dynamic());
        if (indexer_impl == nullptr) {
            indexer_impl = indexer;
            attn_impl = attention;
        }
        EXPECT_EQ(indexer, indexer_impl) << "a new shape must reuse the shape-agnostic indexer impl";
        EXPECT_EQ(attention, attn_impl) << "a new shape must reuse the shape-agnostic attention impl";
        if (!paged) {
            validate_dense_outputs(*net, dense_in, {ref}, &step.r, atol, rtol);
            continue;
        }
        expect_route(paged, gpu, step.r);
        validate_pair(ref, gpu, atol, rtol);
    }
    if (buffers == InputBuffers::Reuse) {
        EXPECT_GT(rebound_total, 0U) << "no call bound the input buffers of the previous call again";
    } else if (buffers == InputBuffers::Alternate) {
        EXPECT_GT(rebound_total, 0U) << "no call bound the input buffers of the call before the previous one";
    }
}

// Paged past_lens live in GPU memory, so its non-GQA decode always takes split + reduce;
// dense gates the split on the (shape-known) K length instead.
std::vector<dynamic_step> toy_dynamic_steps(bool paged) {
    const route decode = paged ? decode_split : decode_scalar;
    return {{0, 37, fused_scalar}, {37, 1, decode}, {38, 1, decode}, {39, 6, fused_scalar}, {45, 1, decode}};
}
const std::vector<dynamic_step> gqa_dynamic_steps = {{2051, 17, dpas_gqa}, {2068, 1, decode_gqa}, {2069, 1, decode_gqa}, {40, 9, dpas_gqa}};

TEST(qsa_ops_gpu_test, paged_pair_dynamic_shapes_reuse_one_network) {
    run_dynamic_pair_test(true, split_dims{}, toy_dynamic_steps(true), 2e-3f);
}

TEST(qsa_ops_gpu_test, dense_pair_dynamic_shapes_reuse_one_network) {
    run_dynamic_pair_test(false, split_dims{}, toy_dynamic_steps(false), 2e-3f);
}

TEST(qsa_ops_gpu_test, gqa_paged_pair_dynamic_shapes_reuse_one_network) {
    run_dynamic_pair_test(true, gqa_dims(), gqa_dynamic_steps, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_pair_dynamic_shapes_reuse_one_network) {
    run_dynamic_pair_test(false, gqa_dims(), gqa_dynamic_steps, 3e-3f);
}

// The plugin binds the same input buffers on every inference. Decode steps with the shapes of the previous step keep the
// dispatch data of the QSA stages; they must still read the new values (past_lens, caches) from them.
TEST(qsa_ops_gpu_test, paged_pair_decode_steps_reuse_input_buffers) {
    run_dynamic_pair_test(true,
                          split_dims{},
                          {{0, 37, fused_scalar}, {37, 1, decode_split}, {38, 1, decode_split}, {39, 1, decode_split}},
                          2e-3F,
                          2e-3F,
                          false,
                          InputBuffers::Reuse);
}

TEST(qsa_ops_gpu_test, gqa_paged_pair_decode_steps_reuse_input_buffers) {
    run_dynamic_pair_test(true,
                          gqa_dims(),
                          {{2051, 17, dpas_gqa}, {2068, 1, decode_gqa}, {2069, 1, decode_gqa}, {2070, 1, decode_gqa}},
                          3e-3F,
                          2e-3F,
                          false,
                          InputBuffers::Reuse);
}

// Decode steps with the same shapes which bind another live buffer of the same layout, then the first one again: the stages
// must read the buffers bound for each step.
TEST(qsa_ops_gpu_test, paged_pair_decode_steps_alternate_input_buffers) {
    run_dynamic_pair_test(
        true,
        split_dims{},
        {{0, 37, fused_scalar}, {37, 1, decode_split}, {38, 1, decode_split}, {39, 1, decode_split}, {40, 1, decode_split}, {41, 1, decode_split}},
        2e-3F,
        2e-3F,
        false,
        InputBuffers::Alternate);
}

TEST(qsa_ops_gpu_test, gqa_paged_pair_decode_steps_alternate_input_buffers) {
    run_dynamic_pair_test(true,
                          gqa_dims(),
                          {{2051, 17, dpas_gqa}, {2068, 1, decode_gqa}, {2069, 1, decode_gqa}, {2070, 1, decode_gqa}, {2071, 1, decode_gqa}},
                          3e-3F,
                          2e-3F,
                          false,
                          InputBuffers::Alternate);
}

// ---------------------------------------------------------------------------
// SparseSDPA over K/V buffers whose sequence axis is padded past the logical history,
// as a KVCache producer hands them over: the kernels must step by the allocated pitch.
// ---------------------------------------------------------------------------

/// [1, Hkv, S + pad, D] f16 memory holding token-major `src` ([S, Hkv*D]); padded rows are NaN
/// so any read through the logical (unpadded) pitch poisons the output.
memory::ptr make_seq_padded_f16(engine& eng, const std::vector<float>& src, size_t hkv, size_t s, size_t dim, size_t pad) {
    const layout l{ov::PartialShape{1, I(hkv), I(s), I(dim)}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, static_cast<int32_t>(pad), 0})};
    std::vector<ov::float16> host(hkv * (s + pad) * dim, ov::float16(std::numeric_limits<float>::quiet_NaN()));
    for (size_t h = 0; h < hkv; h++) {
        for (size_t p = 0; p < s; p++) {
            for (size_t j = 0; j < dim; j++) {
                host[(h * (s + pad) + p) * dim + j] = ov::float16(src[p * hkv * dim + h * dim + j]);
            }
        }
    }
    auto mem = eng.allocate_memory(l, allocation_type::usm_device);
    mem->copy_from(get_test_stream(), host.data(), true);
    return mem;
}

std::vector<std::vector<size_t>> plan_selections(const selection_plan& plan, size_t q_len, size_t topk) {
    std::vector<std::vector<size_t>> out(q_len);
    for (size_t t = 0; t < q_len; t++) {
        for (int32_t i = 0; i < plan.count[t]; i++) {
            out[t].push_back(static_cast<size_t>(plan.sel[t * topk + i]));
        }
    }
    return out;
}

void run_padded_kv_attention_test(const split_dims& d,
                                  size_t past_len,
                                  size_t q_len,
                                  size_t k_pad,
                                  size_t v_pad,
                                  AttnPath path,
                                  float rtol,
                                  float atol = 2e-3f) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const auto ref = make_split_reference(rg, d, past_len, q_len, Positions::Sequential);
    const auto total = ref.total_len();
    const auto plan = synthetic_plan(d, past_len, q_len);
    const auto in = dense_inputs_from_reference(ref);

    auto key = make_seq_padded_f16(engine, ref.key_all, d.Hkv, total, d.Dh, k_pad);
    auto value = make_seq_padded_f16(engine, ref.value_all, d.Hkv, total, d.Dv, v_pad);

    ov::intel_gpu::op::SparseSDPA::Config cfg;
    cfg.num_heads = d.Hq;
    cfg.num_kv_heads = d.Hkv;
    cfg.num_selection_heads = 1;
    cfg.k_head_size = d.Dh;
    cfg.v_head_size = d.Dv;
    cfg.key_block_size = d.r;
    cfg.query_block_size = 1;
    cfg.causal = true;

    topology topo;
    topo.add(input_layout("query", layout{{1, I(d.Hq), I(q_len), I(d.Dh)}, data_types::f16, format::bfyx}));
    topo.add(input_layout("key", key->get_layout()));
    topo.add(input_layout("value", value->get_layout()));
    topo.add(data("sel", make_i32(engine, {1, 1, I(q_len), I(d.block_topk)}, plan.sel)));
    topo.add(data("count", make_i32(engine, {1, 1, I(q_len)}, plan.count)));
    topo.add(data("key_length", make_i32(engine, {1}, {static_cast<int32_t>(total)})));
    topo.add(sparse_sdpa("attn",
                         {input_info("query"), input_info("key"), input_info("value"), input_info("sel"), input_info("count"), input_info("key_length")},
                         cfg,
                         1.0f / std::sqrt(static_cast<float>(d.Dh))));
    network net(engine, topo, make_config(engine));
    net.set_input_data("query", make_f16(engine, {1, I(d.Hq), I(q_len), I(d.Dh)}, in.query_bhld));
    net.set_input_data("key", key);
    net.set_input_data("value", value);
    auto outputs = net.execute();

    const auto* const attn_params = net.get_primitive("attn")->get_impl_params();
    ASSERT_TRUE(static_cast<bool>(attn_params->get_input_layout(SparseSDPAIn::KEY).data_padding)) << "SparseSDPA must see the padded key buffer";
    EXPECT_EQ(executed_kernels(net, "attn"), expected_attention_kernels(false, resolve_route(route{IndexerPath::Decode, path}, false, total)));
    const auto gpu = bhld_to_token_major(read_f16(outputs.at("attn").get_memory()), d, q_len);
    const auto expected = ref.attention(plan_selections(plan, q_len, d.block_topk));
    const auto stats = compute_error_stats(gpu, expected);
    print_error_stats("padded_kv_attention", stats);
    ASSERT_EQ(stats.non_finite, 0u) << "a padded K/V row was read: the kernel ignored the allocated sequence pitch";
    size_t mismatches = 0;
    for (size_t i = 0; i < expected.size(); i++) {
        if (std::fabs(gpu[i] - expected[i]) > atol + rtol * std::fabs(expected[i]) && mismatches++ < 8) {
            ADD_FAILURE() << "attn[" << i << "] gpu=" << gpu[i] << " ref=" << expected[i];
        }
    }
    EXPECT_EQ(mismatches, 0u);
}

/// Two KV heads, so a wrong per-head pitch lands in another head's (or padded) rows.
split_dims two_kv_head_dims() {
    split_dims d;
    d.Hq = 4;
    d.Hkv = 2;
    return d;
}

TEST(qsa_ops_gpu_test, dense_attention_scalar_reads_padded_kv) {
    run_padded_kv_attention_test(two_kv_head_dims(), 37, 5, 11, 7, AttnPath::Scalar, 2e-3f);
}

TEST(qsa_ops_gpu_test, dense_attention_split_reads_padded_kv) {
    run_padded_kv_attention_test(two_kv_head_dims(), 2050, 1, 128, 64, AttnPath::Split, 2e-3f);
}

TEST(qsa_ops_gpu_test, dense_attention_plain_dpas_reads_padded_kv) {
    auto d = non_gqa_dpas_dims();
    d.Hq = 8;
    d.Hkv = 2;
    run_padded_kv_attention_test(d, 37, 20, 13, 5, AttnPath::Dpas, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_attention_gqa_dpas_reads_padded_kv) {
    run_padded_kv_attention_test(gqa_dims(), 37, 5, 9, 17, AttnPath::GqaDpas, 3e-3f);
}

TEST(qsa_ops_gpu_test, gqa_dense_attention_gqa_split_reads_padded_kv) {
    run_padded_kv_attention_test(gqa_dims(), 40, 1, 9, 17, AttnPath::GqaSplit, 3e-3f);
}

// ---------------------------------------------------------------------------
// End to end through ov::Core: SparseSDPA reads K/V straight from KVCache nodes
// (ReadValue -> Concat -> Assign), one compiled model, several infer() calls with growing
// history. KVCache pre-allocates ahead on the sequence axis, i.e. hands over padded K/V.
// ---------------------------------------------------------------------------

// How the KV-cache model expresses the sparse attention.
enum class KVCacheModelOp {
    SparseSDPA,                 // the GPU op, built directly
    SparseAttention,            // the public op with an i64 key_length, converted by ConvertSparseAttentionToInternal
    SparseAttentionBeamGather,  // the same, with the past K / V gathered by beam_idx as exported stateful models do
    SparseAttentionNoKeyLength  // the public op without key_length: every row holds the whole key sequence
};

void run_sparse_sdpa_kv_cache_model_test(const split_dims& d,
                                         const std::vector<size_t>& q_lens,
                                         float rtol,
                                         float atol = 2e-3f,
                                         KVCacheModelOp model_op = KVCacheModelOp::SparseSDPA,
                                         ov::element::Type kv_cache_precision = ov::element::f16) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    ov::Core core;
    const auto f16 = ov::element::f16;
    const bool public_op = model_op != KVCacheModelOp::SparseSDPA;
    const auto key_length_type = public_op ? ov::element::i64 : ov::element::i32;
    auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
    auto query = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{1, I(d.Hq), -1, I(d.Dh)});
    auto key_new = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{1, I(d.Hkv), -1, I(d.Dh)});
    auto value_new = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{1, I(d.Hkv), -1, I(d.Dv)});
    auto sel = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, 1, -1, I(d.block_topk)});
    auto count = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, 1, -1});
    auto key_length = std::make_shared<ov::op::v0::Parameter>(key_length_type, ov::PartialShape{1});

    ov::SinkVector sinks;
    auto kv_cache = [&](const std::shared_ptr<ov::op::v0::Parameter>& fresh, size_t head_size, const std::string& name) {
        auto var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, I(d.Hkv), -1, I(head_size)}, f16, name});
        ov::Output<ov::Node> past = std::make_shared<ov::op::v6::ReadValue>(var);
        if (model_op == KVCacheModelOp::SparseAttentionBeamGather) {
            past = std::make_shared<ov::op::v8::Gather>(past, beam_idx, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        }
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, fresh}, 2);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(concat, var));
        return concat;
    };

    ov::intel_gpu::op::SparseSDPA::Config cfg;
    cfg.num_heads = d.Hq;
    cfg.num_kv_heads = d.Hkv;
    cfg.num_selection_heads = 1;
    cfg.k_head_size = d.Dh;
    cfg.v_head_size = d.Dv;
    cfg.key_block_size = d.r;
    cfg.query_block_size = 1;
    cfg.causal = true;
    const bool has_key_length = model_op != KVCacheModelOp::SparseAttentionNoKeyLength;
    ov::OutputVector attn_args{query, kv_cache(key_new, d.Dh, "k_cache"), kv_cache(value_new, d.Dv, "v_cache"), sel, count};
    if (has_key_length) {
        attn_args.push_back(key_length);
    }
    std::shared_ptr<ov::Node> attn;
    if (public_op) {
        attn = std::make_shared<ov::op::v17::SparseAttention>(attn_args, static_cast<int64_t>(d.r));
    } else {
        attn = std::make_shared<ov::intel_gpu::op::SparseSDPA>(attn_args, cfg);
    }
    ov::ParameterVector params{query, key_new, value_new, sel, count};
    if (has_key_length) {
        params.push_back(key_length);
    }
    if (model_op == KVCacheModelOp::SparseAttentionBeamGather) {
        params.push_back(beam_idx);
    }
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(attn)}, sinks, params);
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(f16), ov::hint::kv_cache_precision(kv_cache_precision));
    auto request = compiled.create_infer_request();

    tests::random_generator rg(GET_SUITE_NAME);
    split_reference ref;
    ref.d = d;
    for (size_t q_len : q_lens) {
        SCOPED_TRACE("past_len=" + std::to_string(ref.total_len()) + " q_len=" + std::to_string(q_len));
        ref.past_len = ref.total_len();
        ref.q_len = q_len;
        ref.query_cur = random_vec(rg, q_len * d.Hq * d.Dh, 1.0f);
        auto key_cur = random_vec(rg, q_len * d.Hkv * d.Dh, 1.0f);
        auto value_cur = random_vec(rg, q_len * d.Hkv * d.Dv, 1.0f);
        for (auto* v : {&ref.query_cur, &key_cur, &value_cur}) {
            quantize_f16(*v);
        }
        append(ref.key_all, key_cur);
        append(ref.value_all, value_cur);
        const auto plan = synthetic_plan(d, ref.past_len, q_len);

        const auto bhld_tensor = [&](const std::vector<float>& token_major, size_t heads, size_t dim) {
            return make_tensor(f16, {1, heads, q_len, dim}, token_major_to_bhld(token_major, q_len, heads, dim));
        };
        request.set_tensor(query, bhld_tensor(ref.query_cur, d.Hq, d.Dh));
        request.set_tensor(key_new, bhld_tensor(key_cur, d.Hkv, d.Dh));
        request.set_tensor(value_new, bhld_tensor(value_cur, d.Hkv, d.Dv));
        request.set_tensor(sel, make_i32_tensor({1, 1, q_len, d.block_topk}, plan.sel));
        request.set_tensor(count, make_i32_tensor({1, 1, q_len}, plan.count));
        ov::Tensor key_length_t(key_length_type, ov::Shape{1});
        if (public_op) {
            key_length_t.data<int64_t>()[0] = static_cast<int64_t>(ref.total_len());
        } else {
            key_length_t.data<int32_t>()[0] = static_cast<int32_t>(ref.total_len());
        }
        if (has_key_length) {
            request.set_tensor(key_length, key_length_t);
        }
        if (model_op == KVCacheModelOp::SparseAttentionBeamGather) {
            request.set_tensor(beam_idx, make_i32_tensor({1}, {0}));
        }
        request.infer();

        const auto out = request.get_output_tensor(0);
        ASSERT_EQ(out.get_shape(), (ov::Shape{1, d.Hq, q_len, d.Dv}));
        const auto* out_data = out.data<ov::float16>();
        const auto gpu = bhld_to_token_major(std::vector<float>(out_data, out_data + out.get_size()), d, q_len);
        const auto expected = ref.attention(plan_selections(plan, q_len, d.block_topk));
        expect_attention_close("kv_cache_model_attention", gpu, expected, rtol, atol);
    }
}

TEST(qsa_ops_gpu_test, sparse_sdpa_reads_kv_cache_across_infer_calls) {
    run_sparse_sdpa_kv_cache_model_test(two_kv_head_dims(), {37, 1, 1, 6, 1, 2003, 1}, 2e-3f);
}

TEST(qsa_ops_gpu_test, gqa_sparse_sdpa_reads_kv_cache_across_infer_calls) {
    run_sparse_sdpa_kv_cache_model_test(gqa_dims(), {37, 1, 1, 9, 1}, 3e-3f);
}

// The public SparseAttention op is converted to SparseSDPA (i64 key_length converted to i32), then lowered to sparse_sdpa.
TEST(qsa_ops_gpu_test, sparse_attention_op_reads_kv_cache_across_infer_calls) {
    run_sparse_sdpa_kv_cache_model_test(two_kv_head_dims(), {37, 1, 1, 6, 1, 2003, 1, 1}, 2e-3f, 2e-3f, KVCacheModelOp::SparseAttention);
}

// The lowering of the beam gather does not depend on the kernel dimensions (the GQA kernels are covered above and by the
// compressed case below).
TEST(qsa_ops_gpu_test, sparse_attention_op_reads_beam_gathered_kv_cache) {
    run_sparse_sdpa_kv_cache_model_test(two_kv_head_dims(), {37, 1, 1, 6, 1}, 2e-3f, 2e-3f, KVCacheModelOp::SparseAttentionBeamGather);
}

// Without key_length the lowering gives every row the whole key sequence.
TEST(qsa_ops_gpu_test, sparse_attention_op_without_key_length_reads_kv_cache) {
    run_sparse_sdpa_kv_cache_model_test(two_kv_head_dims(), {37, 1, 1, 6, 1}, 2e-3f, 2e-3f, KVCacheModelOp::SparseAttentionNoKeyLength);
}

// With an 8-bit KV cache precision the beam-gathered caches are compressed per token on systolic platforms (and kept
// uncompressed elsewhere); the tolerance covers the quantization error.
TEST(qsa_ops_gpu_test, gqa_sparse_attention_op_reads_compressed_kv_cache) {
    run_sparse_sdpa_kv_cache_model_test(gqa_dims(), {37, 1, 1, 9, 1}, 3e-2f, 3e-2f, KVCacheModelOp::SparseAttentionBeamGather, ov::element::i8);
}

// The sparse attention reads its indirect KV caches without the beam table: beam search (a beam_idx that reorders the
// rows) is rejected instead of computed on stale rows, whether beam_idx is a host tensor, a remote one (read back) or a
// batch of one-row tensors (checked once merged).
TEST(qsa_ops_gpu_test, sparse_attention_op_rejects_beam_search) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    const auto d = two_kv_head_dims();
    const auto f16 = ov::element::f16;
    const auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->set_layout("N");  // allows set_tensors()
    const auto query = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{-1, I(d.Hq), -1, I(d.Dh)});
    const auto key_new = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{-1, I(d.Hkv), -1, I(d.Dh)});
    const auto value_new = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{-1, I(d.Hkv), -1, I(d.Dv)});
    const auto sel = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, 1, -1, I(d.block_topk)});
    const auto count = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, 1, -1});
    ov::SinkVector sinks;
    const auto kv_cache = [&](const std::shared_ptr<ov::op::v0::Parameter>& fresh, size_t head_size, const std::string& name) {
        auto var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{-1, I(d.Hkv), -1, I(head_size)}, f16, name});
        auto past = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v6::ReadValue>(var),
                                                         beam_idx,
                                                         ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, fresh}, 2);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(concat, var));
        return concat;
    };
    const auto attention = std::make_shared<ov::op::v17::SparseAttention>(
        ov::OutputVector{query, kv_cache(key_new, d.Dh, "k_cache"), kv_cache(value_new, d.Dv, "v_cache"), sel, count},
        static_cast<int64_t>(d.r));
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(attention)},
                                                   sinks,
                                                   ov::ParameterVector{query, key_new, value_new, sel, count, beam_idx});
    ov::Core core;
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(f16));
    auto context = compiled.get_context();

    constexpr size_t batch = 2;
    constexpr size_t q_len = 4;
    const auto zeros = [](size_t size) {
        return std::vector<float>(size, 0.0f);
    };
    // Sets beam_idx to `rows` in one of the forms an application can use.
    using SetBeamIdx = std::function<void(ov::InferRequest&, const std::vector<int32_t>&)>;
    const SetBeamIdx host = [&](ov::InferRequest& request, const std::vector<int32_t>& rows) {
        request.set_tensor(beam_idx, make_i32_tensor({batch}, rows));
    };
    const SetBeamIdx remote = [&](ov::InferRequest& request, const std::vector<int32_t>& rows) {
        auto tensor = context.create_tensor(ov::element::i32, {batch});
        tensor.copy_from(make_i32_tensor({batch}, rows));
        request.set_tensor(beam_idx, tensor);
    };
    const SetBeamIdx batched = [&](ov::InferRequest& request, const std::vector<int32_t>& rows) {
        std::vector<ov::Tensor> tensors;
        for (const auto row : rows) {
            tensors.push_back(make_i32_tensor({1}, {row}));
        }
        request.set_tensors(compiled.input(5), tensors);
    };
    const std::vector<std::pair<const char*, SetBeamIdx>> forms{{"host", host}, {"remote", remote}, {"batched", batched}};
    // One request runs every call (the requests of a compiled model share the kv_cache primitive state, see
    // run_stateful_indexer_chain); a rejected call leaves the caches as they are.
    auto request = compiled.create_infer_request();
    const auto infer = [&](const SetBeamIdx& set_beam_idx, const std::vector<int32_t>& rows) {
        request.set_tensor(query, make_tensor(f16, {batch, d.Hq, q_len, d.Dh}, zeros(batch * d.Hq * q_len * d.Dh)));
        request.set_tensor(key_new, make_tensor(f16, {batch, d.Hkv, q_len, d.Dh}, zeros(batch * d.Hkv * q_len * d.Dh)));
        request.set_tensor(value_new, make_tensor(f16, {batch, d.Hkv, q_len, d.Dv}, zeros(batch * d.Hkv * q_len * d.Dv)));
        request.set_tensor(sel, make_i32_tensor({batch, 1, q_len, d.block_topk}, std::vector<int32_t>(batch * q_len * d.block_topk, 0)));
        request.set_tensor(count, make_i32_tensor({batch, 1, q_len}, std::vector<int32_t>(batch * q_len, 0)));
        set_beam_idx(request, rows);
        request.infer();
    };
    for (const auto& [form, set_beam_idx] : forms) {
        SCOPED_TRACE(form);
        EXPECT_NO_THROW(infer(set_beam_idx, {0, 1}));
        EXPECT_THROW(infer(set_beam_idx, {1, 0}), ov::Exception);
    }
}

// ---------------------------------------------------------------------------
// Host-level op validation (no GPU required)
// ---------------------------------------------------------------------------

std::shared_ptr<ov::op::v0::Parameter> make_param(const ov::PartialShape& shape, ov::element::Type_t et = ov::element::f16) {
    return std::make_shared<ov::op::v0::Parameter>(et, shape);
}

ov::Output<ov::Node> i64_const(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

ov::OutputVector make_paged_indexer_args(const split_dims& d, size_t num_pages, size_t summaries_per_page) {
    return {make_param({-1, I(d.Hiq * d.Di)}),
            make_param({-1, I(d.Di)}),
            make_param({-1, I(d.rotary)}),
            make_param({-1, I(d.rotary)}),
            make_param({I(d.Di)}),
            make_param({I(d.Di)}),
            make_param({-1}, ov::element::i32),
            make_param({-1}, ov::element::i32),
            make_param({-1}, ov::element::i32),
            make_param({-1}, ov::element::i32),
            make_param({I(num_pages), 1, I(d.page_size), I(d.Di)}),
            make_param({I(num_pages), I(summaries_per_page), I(2 * d.rotary)}),
            make_param({I(num_pages), 1, I(summaries_per_page), I(d.Di)})};
}

ov::OutputVector make_dense_indexer_args(const split_dims& d, size_t h_ik = 1) {
    return {make_param({1, -1, I(d.Hiq), I(d.Di)}),
            make_param({1, -1, I(h_ik), I(d.Di)}),
            make_param({1, -1, I(d.rotary)}),
            make_param({1, -1, I(d.rotary)}),
            make_param({1}, ov::element::i32),
            make_param({I(d.Di)}),
            make_param({I(d.Di)}),
            make_param({1, I(h_ik), -1, I(d.Di)}),
            make_param({1, I(h_ik), I(d.r - 1), I(d.Di)}),
            make_param({1, I(2 * d.rotary)})};
}

ov::op::internal::PagedQSAIndexer::Config make_paged_indexer_config(const split_dims& d) {
    ov::op::internal::PagedQSAIndexer::Config c;
    c.key_block_size = d.r;
    c.block_topk = d.block_topk;
    c.num_selection_heads = 1;
    c.indexer_rotary_dim = d.rotary;
    c.indexer_head_dim = d.Di;
    c.epsilon = d.eps;
    c.scale = 1.0f / std::sqrt(static_cast<float>(d.Di));
    return c;
}

ov::op::internal::QSAIndexer::Config make_dense_indexer_config(const split_dims& d) {
    ov::op::internal::QSAIndexer::Config c;
    c.key_block_size = d.r;
    c.block_topk = d.block_topk;
    c.num_selection_heads = 1;
    c.indexer_rotary_dim = d.rotary;
    c.indexer_head_dim = d.Di;
    c.epsilon = d.eps;
    c.scale = 1.0f / std::sqrt(static_cast<float>(d.Di));
    return c;
}

class QSAIndexerPluginTest : public ::testing::TestWithParam<bool> {};

TEST_P(QSAIndexerPluginTest, LowersFusionOutputAndImportsCompiledModel) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }

    const auto paged = GetParam();
    split_dims dims;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto ref = make_split_reference(rg, dims, 20, 7, Positions::MRoPELike);
    const auto paged_in = paged_inputs_from_reference(ref);
    const auto dense_in = dense_inputs_from_reference(ref);
    const auto args = paged ? make_paged_indexer_args(dims, paged_in.num_pages, paged_in.spp) : make_dense_indexer_args(dims);
    std::shared_ptr<ov::Node> indexer;
    if (paged) {
        auto config = make_paged_indexer_config(dims);
        indexer = std::make_shared<ov::op::internal::PagedQSAIndexer>(args, config);
    } else {
        ov::op::internal::QSAIndexer::Config config;
        config.key_block_size = dims.r;
        config.block_topk = dims.block_topk;
        config.num_selection_heads = 1;
        config.indexer_rotary_dim = dims.rotary;
        config.indexer_head_dim = dims.Di;
        config.epsilon = dims.eps;
        indexer = std::make_shared<ov::op::internal::QSAIndexer>(args, config);
    }
    ov::ParameterVector parameters;
    for (const auto& arg : args) {
        const auto parameter = ov::as_type_ptr<ov::op::v0::Parameter>(arg.get_node_shared_ptr());
        ASSERT_NE(parameter, nullptr);
        parameters.push_back(parameter);
    }
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{indexer->output(0), indexer->output(1)}, parameters);
    ov::Core core;
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16));

    const auto run = [&](ov::CompiledModel& compiled_model) {
        auto request = compiled_model.create_infer_request();
        const auto set_f16 = [&](size_t i, const ov::Shape& shape, const std::vector<float>& values) {
            ov::Tensor tensor(ov::element::f16, shape);
            ASSERT_EQ(tensor.get_size(), values.size());
            auto* data = tensor.data<ov::float16>();
            std::transform(values.begin(), values.end(), data, [](float value) {
                return ov::float16(value);
            });
            request.set_input_tensor(i, tensor);
        };
        const auto set_i32 = [&](size_t i, const std::vector<int32_t>& values) {
            ov::Tensor tensor(ov::element::i32, ov::Shape{values.size()});
            std::copy(values.begin(), values.end(), tensor.data<int32_t>());
            request.set_input_tensor(i, tensor);
        };
        if (paged) {
            const auto [cos, sin] = rope_rows(ref.rotary, dims.rotary, paged_in.position_ids);
            set_f16(PagedIn::INDEX_QUERY, {ref.q_len, dims.Hiq * dims.Di}, paged_in.index_query);
            set_f16(PagedIn::RAW_INDEX_KEYS, {ref.q_len, dims.Di}, paged_in.raw_index_keys);
            set_f16(PagedIn::ROPE_COS, {ref.q_len, dims.rotary}, cos);
            set_f16(PagedIn::ROPE_SIN, {ref.q_len, dims.rotary}, sin);
            set_f16(PagedIn::Q_NORM_WEIGHT, {dims.Di}, paged_in.q_norm);
            set_f16(PagedIn::K_NORM_WEIGHT, {dims.Di}, paged_in.k_norm);
            set_i32(PagedIn::PAST_LENS, paged_in.past_lens);
            set_i32(PagedIn::SUBSEQUENCE_BEGINS, paged_in.subsequence_begins);
            set_i32(PagedIn::BLOCK_INDICES, paged_in.block_indices);
            set_i32(PagedIn::BLOCK_INDICES_BEGINS, paged_in.block_indices_begins);
            set_f16(PagedIn::INDEX_KEY_CACHE, {paged_in.num_pages, 1, dims.page_size, dims.Di}, paged_in.raw_k_cache);
            set_f16(PagedIn::INDEX_BLOCK_ROPE_CACHE,
                    {paged_in.num_pages, paged_in.spp, 2 * dims.rotary},
                    rope_cache_rows(ref.rotary, dims.rotary, paged_in.position_cache));
            set_f16(PagedIn::BLOCK_INDEX_KEYS_CACHE, {paged_in.num_pages, 1, paged_in.spp, dims.Di}, paged_in.block_index_keys_cache);
        } else {
            set_f16(DenseIdxIn::INDEX_QUERY, {1, ref.q_len, dims.Hiq, dims.Di}, dense_in.index_query);
            set_f16(DenseIdxIn::RAW_INDEX_KEYS, {1, ref.q_len, 1, dims.Di}, dense_in.raw_index_keys);
            set_f16(DenseIdxIn::ROPE_COS, {1, ref.q_len, dims.rotary}, dense_in.rope_cos);
            set_f16(DenseIdxIn::ROPE_SIN, {1, ref.q_len, dims.rotary}, dense_in.rope_sin);
            set_i32(DenseIdxIn::KEY_LENGTH, dense_in.key_length);
            set_f16(DenseIdxIn::Q_NORM_WEIGHT, {dims.Di}, dense_in.q_norm);
            set_f16(DenseIdxIn::K_NORM_WEIGHT, {dims.Di}, dense_in.k_norm);
            set_f16(DenseIdxIn::BLOCK_INDEX_KEYS_CACHE, {1, 1, dense_in.summary_cap, dims.Di}, dense_in.block_index_keys_cache);
            set_f16(DenseIdxIn::PAST_INCOMPLETE_RAW_K, {1, 1, dims.r - 1, dims.Di}, dense_in.raw_state);
            set_f16(DenseIdxIn::PAST_INCOMPLETE_ROPE, {1, 2 * dims.rotary}, dense_in.rope_state);
        }
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        request.infer();
        const auto indices = request.get_output_tensor(0);
        const auto counts = request.get_output_tensor(1);
        const auto* indices_data = indices.data<int32_t>();
        const auto* counts_data = counts.data<int32_t>();
        selection_plan plan{std::vector<int32_t>(indices_data, indices_data + indices.get_size()),
                            std::vector<int32_t>(counts_data, counts_data + counts.get_size())};
        std::vector<std::vector<size_t>> selections;
        validate_selection(ref, plan, selections);
    };

    run(compiled);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    std::stringstream cache;
    compiled.export_model(cache);
    cache.seekg(0);
    auto restored = core.import_model(cache, "GPU");
    run(restored);
}

using QueryPreprocessing =
    std::function<ov::Output<ov::Node>(const ov::Output<ov::Node>& query, const ov::Output<ov::Node>& cos, const ov::Output<ov::Node>& sin)>;

/// A dense or paged QSA indexer with its query RMSNorm and RoPE left outside the op (query_norm and query_rope disabled):
/// `preprocess` turns the [B, L, H, D] query and the cos / sin rows into the [B, H, L, D] indexer query.
std::shared_ptr<ov::Model> make_indexer_model_with_query_preprocessing(bool paged, const split_dims& d, const QueryPreprocessing& preprocess) {
    const auto query = make_param({1, 2, I(d.Hiq), I(d.Di)});
    const auto cos = make_param({1, 2, I(d.rotary)});
    const auto sin = make_param({1, 2, I(d.rotary)});
    const auto query_blhd = std::make_shared<ov::op::v1::Transpose>(preprocess(query, cos, sin), i64_const({0, 2, 1, 3}));
    auto args = paged ? make_paged_indexer_args(d, 8, d.page_size / d.r) : make_dense_indexer_args(d);
    std::shared_ptr<ov::Node> indexer;
    if (paged) {
        args[PagedIn::INDEX_QUERY] = std::make_shared<ov::op::v1::Reshape>(query_blhd, i64_const({-1, I(d.Hiq * d.Di)}), false);
        args[PagedIn::ROPE_COS] = std::make_shared<ov::op::v1::Reshape>(cos, i64_const({-1, I(d.rotary)}), false);
        args[PagedIn::ROPE_SIN] = std::make_shared<ov::op::v1::Reshape>(sin, i64_const({-1, I(d.rotary)}), false);
        auto config = make_paged_indexer_config(d);
        config.query_norm = config.query_rope = false;
        indexer = std::make_shared<ov::op::internal::PagedQSAIndexer>(args, config);
    } else {
        args[DenseIdxIn::INDEX_QUERY] = query_blhd;
        args[DenseIdxIn::ROPE_COS] = cos;
        args[DenseIdxIn::ROPE_SIN] = sin;
        auto config = make_dense_indexer_config(d);
        config.query_norm = config.query_rope = false;
        indexer = std::make_shared<ov::op::internal::QSAIndexer>(args, config);
    }
    ov::ParameterVector parameters{query, cos, sin};
    for (size_t i = 0; i < args.size(); ++i) {
        if (i == DenseIdxIn::INDEX_QUERY || i == DenseIdxIn::ROPE_COS || i == DenseIdxIn::ROPE_SIN) {
            continue;
        }
        parameters.push_back(ov::as_type_ptr<ov::op::v0::Parameter>(args[i].get_node_shared_ptr()));
    }
    return std::make_shared<ov::Model>(ov::OutputVector{indexer->output(0), indexer->output(1)}, parameters);
}

TEST_P(QSAIndexerPluginTest, AbsorbsQueryPreprocessingBeforeLowering) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }

    const split_dims d;
    const auto model = make_indexer_model_with_query_preprocessing(GetParam(), d, [&d](const auto& query, const auto& cos, const auto& sin) {
        const auto rms = std::make_shared<ov::op::internal::RMS>(query, d.eps, ov::element::f16, -1);
        ov::op::internal::RoPE::Config rope_config;
        rope_config.rotary_ndims = d.rotary;
        rope_config.input_trans0213 = true;
        return std::make_shared<ov::op::internal::RoPE>(
            ov::OutputVector{rms, std::make_shared<ov::op::v0::Unsqueeze>(cos, i64_const({1})), std::make_shared<ov::op::v0::Unsqueeze>(sin, i64_const({1}))},
            rope_config);
    });
    ov::Core core;
    EXPECT_NO_THROW(core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16)));
}

/// The query preprocessing as exported: the RMSNorm x * 1 / sqrt(mean(x ^ 2) + eps) * gamma of the
/// [B, L, H, D] query, transposed to [B, H, L, D], then the rotate-half RoPE of its first `rotary` channels concatenated
/// with the others. Returns the [B, H, L, D] result.
ov::Output<ov::Node> exported_query_preprocessing(const ov::Output<ov::Node>& query,
                                                  const ov::Output<ov::Node>& cos,
                                                  const ov::Output<ov::Node>& sin,
                                                  size_t head_size,
                                                  size_t rotary,
                                                  float eps) {
    const auto type = query.get_element_type();
    const auto scalar = [type](float value) {
        return ov::op::v0::Constant::create(type, ov::Shape{}, {value});
    };
    const auto last_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {3});
    const auto square = std::make_shared<ov::op::v1::Power>(query, scalar(2.0f));
    const auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, i64_const({-1}), true);
    const auto inv =
        std::make_shared<ov::op::v1::Divide>(scalar(1.0f), std::make_shared<ov::op::v0::Sqrt>(std::make_shared<ov::op::v1::Add>(mean, scalar(eps))));
    std::vector<float> gamma(head_size);
    for (size_t i = 0; i < head_size; i++) {
        gamma[i] = 0.5f + 0.25f * static_cast<float>(i % 5);
    }
    const auto normed = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v1::Multiply>(query, inv),
                                                               ov::op::v0::Constant::create(type, ov::Shape{1, 1, 1, head_size}, gamma));
    const auto head_first = std::make_shared<ov::op::v1::Transpose>(normed, i64_const({0, 2, 1, 3}));
    const auto split = std::make_shared<ov::op::v1::VariadicSplit>(head_first, last_axis, i64_const({I(rotary), I(head_size - rotary)}));
    const auto halves = std::make_shared<ov::op::v1::VariadicSplit>(split->output(0), last_axis, i64_const({I(rotary / 2), I(rotary / 2)}));
    const auto rotated =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{std::make_shared<ov::op::v1::Multiply>(halves->output(1), scalar(-1.0f)), halves->output(0)}, -1);
    const auto with_heads = [](const ov::Output<ov::Node>& rows) {
        return std::make_shared<ov::op::v0::Unsqueeze>(rows, i64_const({1}));
    };
    const auto rope = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(split->output(0), with_heads(cos)),
                                                        std::make_shared<ov::op::v1::Multiply>(rotated, with_heads(sin)));
    return std::make_shared<ov::op::v0::Concat>(ov::OutputVector{rope, split->output(1)}, -1);
}

/// The GPU plugin disables RoPEFusionIOSlicing, so the partial rotary embedding of an exported query stays a RoPE over the
/// rotary slice and a Concat, which FuseQSAIndexerQuery must still absorb, with the query RMSNorm, as the indexer lowering
/// requires.
TEST_P(QSAIndexerPluginTest, AbsorbsDecomposedQueryPreprocessingBeforeLowering) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }

    split_dims d;
    // The f16 RMSNorm epsilon is rounded to f16: it equals the indexer one only if it is exactly representable.
    d.eps = std::ldexp(1.0f, -14);
    ASSERT_LT(d.rotary, d.Di);
    const auto model = make_indexer_model_with_query_preprocessing(GetParam(), d, [&d](const auto& query, const auto& cos, const auto& sin) {
        return exported_query_preprocessing(query, cos, sin, d.Di, d.rotary, d.eps);
    });
    ov::Core core;
    EXPECT_NO_THROW(core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16)));
}

INSTANTIATE_TEST_SUITE_P(QSA, QSAIndexerPluginTest, ::testing::Bool(), ([](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "Paged" : "Dense";
                         }));

/// One QSA attention layer as exported (f32): QSAPrepare + SparseAttentionIndexer over the decomposed query RMSNorm and
/// partial RoPE, then SparseAttention over beam-gathered K / V caches with key_length = ReduceSum(attention_mask). The GPU
/// plugin fuses the indexer with its query preprocessing and lowers SparseAttention to sparse_sdpa. The prefill is short
/// enough for the indexer to select every complete block, so the attention equals the reference over all of them.
TEST(qsa_ops_gpu_test, exported_qsa_attention_layer_matches_reference) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    const split_dims d;
    ASSERT_LT(d.rotary, d.Di);
    const auto f32 = ov::element::f32;
    const auto param = [](ov::element::Type type, const ov::PartialShape& shape) {
        return std::make_shared<ov::op::v0::Parameter>(type, shape);
    };
    const auto index_query = param(f32, {1, -1, I(d.Hiq), I(d.Di)});
    const auto raw_keys = param(f32, {1, -1, I(d.Di)});
    const auto cos = param(f32, {1, -1, I(d.rotary)});
    const auto sin = param(f32, {1, -1, I(d.rotary)});
    const auto block_keys = param(f32, {1, -1, I(d.Di)});
    const auto incomplete_keys = param(f32, {1, I(d.r - 1), I(d.Di)});
    const auto incomplete_rope = param(f32, {1, I(2 * d.rotary)});
    const auto query = param(f32, {1, I(d.Hq), -1, I(d.Dh)});
    const auto key = param(f32, {1, I(d.Hkv), -1, I(d.Dh)});
    const auto value = param(f32, {1, I(d.Hkv), -1, I(d.Dv)});
    const auto attention_mask = param(ov::element::i64, {1, -1});
    const auto beam_idx = param(ov::element::i32, {1});

    const auto key_length = std::make_shared<ov::op::v1::ReduceSum>(attention_mask, i64_const({1}), false);
    const auto prepare = std::make_shared<ov::op::v17::QSAPrepare>(raw_keys,
                                                                   block_keys,
                                                                   key_length,
                                                                   cos,
                                                                   sin,
                                                                   ov::op::v0::Constant::create(f32, ov::Shape{d.Di}, std::vector<float>(d.Di, 1.0f)),
                                                                   incomplete_keys,
                                                                   incomplete_rope,
                                                                   static_cast<int64_t>(d.r),
                                                                   d.eps);
    const auto indexer = std::make_shared<ov::op::v17::SparseAttentionIndexer>(exported_query_preprocessing(index_query, cos, sin, d.Di, d.rotary, d.eps),
                                                                               prepare->output(0),
                                                                               key_length,
                                                                               static_cast<int64_t>(d.r),
                                                                               static_cast<int64_t>(d.block_topk * d.r),
                                                                               1);
    ov::SinkVector sinks;
    const auto kv_cache = [&](const std::shared_ptr<ov::op::v0::Parameter>& fresh, size_t head_size, const std::string& name) {
        auto var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{-1, I(d.Hkv), -1, I(head_size)}, f32, name});
        auto past = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v6::ReadValue>(var),
                                                         beam_idx,
                                                         ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, fresh}, 2);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(concat, var));
        return concat;
    };
    const auto attention = std::make_shared<ov::op::v17::SparseAttention>(query,
                                                                          kv_cache(key, d.Dh, "k_cache"),
                                                                          kv_cache(value, d.Dv, "v_cache"),
                                                                          indexer->output(0),
                                                                          indexer->output(1),
                                                                          key_length,
                                                                          static_cast<int64_t>(d.r));
    // The incomplete-block states of QSAPrepare are consumed by cache updates in an exported model.
    const auto model = std::make_shared<ov::Model>(
        ov::OutputVector{attention, prepare->output(0), prepare->output(1), prepare->output(2)},
        sinks,
        ov::ParameterVector{index_query, raw_keys, cos, sin, block_keys, incomplete_keys, incomplete_rope, query, key, value, attention_mask, beam_idx});
    ov::Core core;
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16)));

    constexpr size_t L = 9;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto ref = make_split_reference(rg, d, 0, L, Positions::Sequential);
    const auto [rope_cos, rope_sin] = rope_rows(ref.rotary, d.rotary, ref.positions);
    const auto zeros = [&](const ov::Shape& shape) {
        return make_tensor(f32, shape, std::vector<float>(ov::shape_size(shape)));
    };
    ov::Tensor mask(ov::element::i64, {1, L});
    std::fill_n(mask.data<int64_t>(), L, int64_t{1});

    auto request = compiled.create_infer_request();
    request.set_tensor(index_query, make_tensor(f32, {1, L, d.Hiq, d.Di}, ref.index_query_cur));
    request.set_tensor(raw_keys, make_tensor(f32, {1, L, d.Di}, ref.raw_index_keys_all));
    request.set_tensor(cos, make_tensor(f32, {1, L, d.rotary}, rope_cos));
    request.set_tensor(sin, make_tensor(f32, {1, L, d.rotary}, rope_sin));
    request.set_tensor(block_keys, zeros({1, (L + d.r - 1) / d.r, d.Di}));
    request.set_tensor(incomplete_keys, zeros({1, d.r - 1, d.Di}));
    request.set_tensor(incomplete_rope, zeros({1, 2 * d.rotary}));
    request.set_tensor(query, make_tensor(f32, {1, d.Hq, L, d.Dh}, token_major_to_bhld(ref.query_cur, L, d.Hq, d.Dh)));
    request.set_tensor(key, make_tensor(f32, {1, d.Hkv, L, d.Dh}, token_major_to_bhld(ref.key_all, L, d.Hkv, d.Dh)));
    request.set_tensor(value, make_tensor(f32, {1, d.Hkv, L, d.Dv}, token_major_to_bhld(ref.value_all, L, d.Hkv, d.Dv)));
    request.set_tensor(attention_mask, mask);
    request.set_tensor(beam_idx, make_i32_tensor({1}, {0}));
    ASSERT_NO_THROW(request.infer());

    const auto out = request.get_output_tensor(0);
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, d.Hq, L, d.Dv}));
    const auto* out_data = out.data<float>();
    const auto gpu = bhld_to_token_major(std::vector<float>(out_data, out_data + out.get_size()), d, L);
    expect_attention_close("exported_qsa_attention_layer", gpu, ref.attention(plan_selections(synthetic_plan(d, 0, L), L, d.block_topk)), 2e-3f, 2e-3f);
}

/// An exported QSA indexer (f32): QSAPrepare + SparseAttentionIndexer over the decomposed query preprocessing, with
/// key_length = ReduceSum(attention_mask). With `stateful`, the three QSAPrepare states are carried by beam-gathered
/// ReadValue / Assign, and the index query and keys are split from one projection [B, L, (H_iq + 1) * D_idx] as exported;
/// otherwise the query, the keys and the states are inputs, and the updated states follow the selection in the outputs.
std::shared_ptr<ov::Model> make_exported_indexer_model(const split_dims& d, bool stateful) {
    const auto f32 = ov::element::f32;
    const auto param = [](ov::element::Type type, const ov::PartialShape& shape) {
        return std::make_shared<ov::op::v0::Parameter>(type, shape);
    };
    ov::ParameterVector params;
    ov::Output<ov::Node> index_query, raw_keys;
    if (stateful) {
        params.push_back(param(f32, {-1, -1, I((d.Hiq + 1) * d.Di)}));
        const auto split = std::make_shared<ov::op::v1::VariadicSplit>(params.back(), i64_const({2}), i64_const({I(d.Hiq * d.Di), I(d.Di)}));
        index_query = std::make_shared<ov::op::v1::Reshape>(split->output(0), i64_const({0, 0, I(d.Hiq), I(d.Di)}), true);
        raw_keys = std::make_shared<ov::op::v1::Reshape>(split->output(1), i64_const({0, 0, I(d.Di)}), true);
    } else {
        params.push_back(param(f32, {-1, -1, I(d.Hiq), I(d.Di)}));
        index_query = params.back();
        params.push_back(param(f32, {-1, -1, I(d.Di)}));
        raw_keys = params.back();
    }
    const auto cos = param(f32, {-1, -1, I(d.rotary)});
    const auto sin = param(f32, {-1, -1, I(d.rotary)});
    const auto attention_mask = param(ov::element::i64, {-1, -1});
    params.insert(params.end(), {cos, sin, attention_mask});
    const auto beam_idx = param(ov::element::i32, {-1});
    if (stateful) {
        params.push_back(beam_idx);
    }

    ov::SinkVector sinks;
    std::vector<std::shared_ptr<ov::op::util::Variable>> variables;
    const auto state = [&](const ov::PartialShape& shape, const std::string& name) -> ov::Output<ov::Node> {
        if (!stateful) {
            params.push_back(param(f32, shape));
            params.back()->set_friendly_name(name);
            return params.back();
        }
        variables.push_back(std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, f32, name}));
        return std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v6::ReadValue>(variables.back()),
                                                    beam_idx,
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    };
    const auto block_keys = state({-1, -1, I(d.Di)}, "block_keys");
    const auto incomplete_keys = state({-1, I(d.r - 1), I(d.Di)}, "incomplete_keys");
    const auto incomplete_rope = state({-1, I(2 * d.rotary)}, "incomplete_rope");

    const auto key_length = std::make_shared<ov::op::v1::ReduceSum>(attention_mask, i64_const({1}), false);
    const auto prepare = std::make_shared<ov::op::v17::QSAPrepare>(raw_keys,
                                                                   block_keys,
                                                                   key_length,
                                                                   cos,
                                                                   sin,
                                                                   ov::op::v0::Constant::create(f32, ov::Shape{d.Di}, std::vector<float>(d.Di, 1.0f)),
                                                                   incomplete_keys,
                                                                   incomplete_rope,
                                                                   static_cast<int64_t>(d.r),
                                                                   d.eps);
    const auto indexer = std::make_shared<ov::op::v17::SparseAttentionIndexer>(exported_query_preprocessing(index_query, cos, sin, d.Di, d.rotary, d.eps),
                                                                               prepare->output(0),
                                                                               key_length,
                                                                               static_cast<int64_t>(d.r),
                                                                               static_cast<int64_t>(d.block_topk * d.r),
                                                                               1);
    ov::OutputVector results{indexer->output(0), indexer->output(1)};
    for (size_t i = 0; i < 3; i++) {
        if (stateful) {
            sinks.push_back(std::make_shared<ov::op::v6::Assign>(prepare->output(i), variables[i]));
        } else {
            results.push_back(prepare->output(i));
        }
    }
    return std::make_shared<ov::Model>(results, sinks, params);
}

/// The block index key cache of a stateful indexer is a kv_cache the indexer updates in place
/// (QSAIndexerBlockCacheFusionMatcher), and its query and keys are in-place crops of one projection, which must reach the
/// indexer unpadded. Runs `q_lens` (0: reset) over `batch` rows of equal length: every call must select what the functional
/// indexer (separate inputs, states fed back by hand) selects, and the states must hold what the functional ones hold.
/// Then the states are restored into a new request by set_state, which must continue as the original one would. The
/// restored request runs alone: requests of one compiled model that run stateful steps in turn share the kv_cache
/// primitive state, which the GPU plugin does not support yet for any KV cache.
/// `rollbacks` maps a step to the past length it starts from instead (key_length shrinks, the states are kept): the block
/// cache variable keeps its capacity of max(past, needed) blocks, whose leading blocks must be the reference's cache.
void run_stateful_indexer_chain(size_t batch, const std::vector<size_t>& q_lens, const std::map<size_t, size_t>& rollbacks = {}) {
    const split_dims d;
    const auto f32 = ov::element::f32;
    ov::Core core;
    const auto config = ov::AnyMap{ov::hint::inference_precision(ov::element::f16)};
    auto stateful = core.compile_model(make_exported_indexer_model(d, true), "GPU", config);
    auto functional = core.compile_model(make_exported_indexer_model(d, false), "GPU", config);

    std::map<std::string, size_t> layers;
    for (const auto& op : stateful.get_runtime_model()->get_ordered_ops()) {
        layers[op->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>()]++;
    }
    EXPECT_EQ(layers["kv_cache"], 1u) << "the block index key cache should be a kv_cache";

    auto request = stateful.create_infer_request();
    auto reference = functional.create_infer_request();
    const auto& ref_inputs = functional.inputs();
    const auto zeros = [&](const ov::Shape& shape) {
        return make_tensor(f32, shape, std::vector<float>(ov::shape_size(shape)));
    };
    std::vector<ov::Tensor> ref_states;
    const auto reset_reference = [&] {
        ref_states = {zeros({batch, 0, d.Di}), zeros({batch, d.r - 1, d.Di}), zeros({batch, 2 * d.rotary})};
    };
    reset_reference();

    constexpr size_t max_positions = 2048;
    const auto table = make_rotary_table(max_positions, d.rotary);
    std::vector<int32_t> identity(batch);
    std::iota(identity.begin(), identity.end(), 0);
    uint32_t seed = 1;
    const std::vector<std::string> state_names{"block_keys", "incomplete_keys", "incomplete_rope"};
    // Blocks held by the block cache variable of the stateful requests.
    size_t cache_blocks = 0;

    // Feeds one call of L new tokens after `past` to the stateful requests and the reference, then checks them.
    const auto run_step = [&](const std::vector<ov::InferRequest*>& requests, size_t past, size_t L, const std::string& tag) {
        const size_t total = past + L;
        ASSERT_LE(total, max_positions);
        std::vector<int32_t> positions;
        for (size_t b = 0; b < batch; b++) {
            for (size_t t = past; t < total; t++) {
                positions.push_back(static_cast<int32_t>(t));
            }
        }
        const auto [rope_cos, rope_sin] = rope_rows(table, d.rotary, positions);
        ov::Tensor mask(ov::element::i64, {batch, total});
        std::fill_n(mask.data<int64_t>(), batch * total, int64_t{1});
        const auto query = lcg_vec(batch * L * d.Hiq * d.Di, seed++);
        const auto keys = lcg_vec(batch * L * d.Di, seed++);
        std::vector<float> projection;
        for (size_t t = 0; t < batch * L; t++) {
            projection.insert(projection.end(), query.begin() + t * d.Hiq * d.Di, query.begin() + (t + 1) * d.Hiq * d.Di);
            projection.insert(projection.end(), keys.begin() + t * d.Di, keys.begin() + (t + 1) * d.Di);
        }
        const std::vector<ov::Tensor> shared{make_tensor(f32, {batch, L, d.rotary}, rope_cos), make_tensor(f32, {batch, L, d.rotary}, rope_sin), mask};
        for (auto* req : requests) {
            req->set_tensor(stateful.input(0), make_tensor(f32, {batch, L, (d.Hiq + 1) * d.Di}, projection));
            for (size_t i = 0; i < shared.size(); i++) {
                req->set_tensor(stateful.input(1 + i), shared[i]);
            }
            req->set_tensor(stateful.input(1 + shared.size()), make_i32_tensor({batch}, identity));
            ASSERT_NO_THROW(req->infer()) << tag;
        }
        reference.set_tensor(ref_inputs[0], make_tensor(f32, {batch, L, d.Hiq, d.Di}, query));
        reference.set_tensor(ref_inputs[1], make_tensor(f32, {batch, L, d.Di}, keys));
        for (size_t i = 0; i < shared.size(); i++) {
            reference.set_tensor(ref_inputs[2 + i], shared[i]);
        }
        for (size_t i = 0; i < ref_states.size(); i++) {
            reference.set_tensor(ref_inputs[2 + shared.size() + i], ref_states[i]);
        }
        ASSERT_NO_THROW(reference.infer()) << tag;
        for (size_t i = 0; i < ref_states.size(); i++) {
            const auto out = reference.get_output_tensor(2 + i);
            ref_states[i] = ov::Tensor(out.get_element_type(), out.get_shape());
            out.copy_to(ref_states[i]);
        }

        const auto ref_count = reference.get_output_tensor(1);
        const auto ref_selected = reference.get_output_tensor(0);
        const auto blocks = total / d.r;
        cache_blocks = std::max(cache_blocks, blocks);
        for (auto* req : requests) {
            const auto count = req->get_output_tensor(1);
            const auto selected = req->get_output_tensor(0);
            ASSERT_EQ(count.get_shape(), (ov::Shape{batch, 1, L})) << tag;
            ASSERT_EQ(ref_count.get_shape(), count.get_shape()) << tag;
            for (size_t row = 0; row < batch * L; row++) {
                const auto n = count.data<int32_t>()[row];
                ASSERT_EQ(n, ref_count.data<int32_t>()[row]) << tag << " row " << row;
                for (int32_t k = 0; k < n; k++) {
                    ASSERT_EQ(selected.data<int32_t>()[row * d.block_topk + k], ref_selected.data<int32_t>()[row * d.block_topk + k])
                        << tag << " row " << row << " slot " << k;
                }
            }
            for (auto& variable : req->query_state()) {
                const auto it = std::find(state_names.begin(), state_names.end(), variable.get_name());
                ASSERT_NE(it, state_names.end()) << variable.get_name();
                const auto& ref_state = ref_states[static_cast<size_t>(it - state_names.begin())];
                const auto state = variable.get_state();
                if (it == state_names.begin() && cache_blocks == 0) {
                    // No block was appended yet: the cache variable is still unset.
                    EXPECT_EQ(state.get_size(), 0u) << tag;
                    continue;
                }
                const size_t row_size = state.get_size() / batch;
                const size_t ref_row_size = ref_state.get_size() / batch;
                size_t compared = ref_row_size;
                if (it == state_names.begin()) {
                    // The variable keeps its capacity, while the reference is sliced to the complete blocks: they share
                    // the leading blocks.
                    ASSERT_EQ(state.get_shape(), (ov::Shape{batch, cache_blocks, d.Di})) << tag;
                    ASSERT_EQ(ref_state.get_shape(), (ov::Shape{batch, blocks, d.Di})) << tag;
                } else {
                    ASSERT_EQ(ref_state.get_shape(), state.get_shape()) << tag << " " << *it;
                }
                // Only the staged keys and, with an incomplete block, its RoPE row are read again: the other rows are left
                // as they come, which after a reset is the Gather of an empty state.
                if (*it == "incomplete_keys") {
                    compared = (total % d.r) * d.Di;
                } else if (*it == "incomplete_rope" && total % d.r == 0) {
                    compared = 0;
                }
                for (size_t b = 0; b < batch; b++) {
                    for (size_t i = 0; i < compared; i++) {
                        ASSERT_EQ(state.data<float>()[b * row_size + i], ref_state.data<float>()[b * ref_row_size + i])
                            << tag << " " << *it << " row " << b << " element " << i;
                    }
                }
            }
        }
    };

    size_t past = 0;
    for (size_t step = 0; step < q_lens.size(); step++) {
        const size_t L = q_lens[step];
        if (L == 0) {
            request.reset_state();
            reset_reference();
            past = 0;
            cache_blocks = 0;
            continue;
        }
        if (const auto rollback = rollbacks.find(step); rollback != rollbacks.end()) {
            // At a block boundary, so that the incomplete-block states, whose unused rows may differ, are not read.
            ASSERT_LE(rollback->second, past);
            ASSERT_EQ(rollback->second % d.r, 0u);
            past = rollback->second;
        }
        run_step({&request}, past, L, "step " + std::to_string(step));
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
        past += L;
    }

    // A request restored by set_state continues as the original one would.
    auto restored = stateful.create_infer_request();
    for (auto& variable : request.query_state()) {
        const auto state = variable.get_state();
        for (auto& target : restored.query_state()) {
            if (target.get_name() == variable.get_name()) {
                target.set_state(state);
            }
        }
    }
    for (size_t step = 0; step < 6; step++) {
        run_step({&restored}, past, 1, "restored step " + std::to_string(step));
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
        past += 1;
    }
}

TEST(qsa_ops_gpu_test, stateful_indexer_block_cache_is_updated_in_place) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    // Prompts shorter than a block, block-boundary-crossing decodes, prefills that outgrow the preallocated cache, a decode
    // long enough to fill it up block by block, and a reset.
    std::vector<size_t> q_lens{3, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 600, 700};
    q_lens.insert(q_lens.end(), 600, 1);
    // key_length shrinks without a reset (a rollback to a block boundary) and the cache keeps its capacity, then a reset.
    const size_t rollback_step = q_lens.size();
    q_lens.insert(q_lens.end(), {4, 1, 0, 9, 1});
    run_stateful_indexer_chain(1, q_lens, {{rollback_step, 800}});
}

TEST(qsa_ops_gpu_test, batched_stateful_indexer_block_cache_is_updated_in_place) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    // 600 single-token decodes follow the two prefills; built with one resize to avoid a GCC 15 -Wstringop-overflow false positive.
    std::vector<size_t> q_lens{5, 300};
    q_lens.resize(q_lens.size() + 600, 1);
    // Rolled back to a block boundary: the rank-3 cache of several rows keeps its capacity too.
    const size_t rollback_step = q_lens.size();
    q_lens.resize(q_lens.size() + 2, 1);
    run_stateful_indexer_chain(2, q_lens, {{rollback_step, 400}});
}

/// The block index key cache is read without its beam table, so beam search is rejected.
TEST(qsa_ops_gpu_test, stateful_indexer_rejects_beam_search) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    const split_dims d;
    const auto f32 = ov::element::f32;
    ov::Core core;
    auto stateful = core.compile_model(make_exported_indexer_model(d, true), "GPU", ov::hint::inference_precision(ov::element::f16));
    auto batched = stateful.create_infer_request();
    constexpr size_t batch = 2;
    constexpr size_t L = 4;
    const auto [rope_cos, rope_sin] = rope_rows(make_rotary_table(L, d.rotary), d.rotary, {0, 1, 2, 3, 0, 1, 2, 3});
    ov::Tensor mask(ov::element::i64, {batch, L});
    std::fill_n(mask.data<int64_t>(), batch * L, int64_t{1});
    batched.set_tensor(stateful.input(0), make_tensor(f32, {batch, L, (d.Hiq + 1) * d.Di}, lcg_vec(batch * L * (d.Hiq + 1) * d.Di, 1)));
    batched.set_tensor(stateful.input(1), make_tensor(f32, {batch, L, d.rotary}, rope_cos));
    batched.set_tensor(stateful.input(2), make_tensor(f32, {batch, L, d.rotary}, rope_sin));
    batched.set_tensor(stateful.input(3), mask);
    batched.set_tensor(stateful.input(4), make_i32_tensor({batch}, {0, 1}));
    ASSERT_NO_THROW(batched.infer());
    batched.set_tensor(stateful.input(4), make_i32_tensor({batch}, {1, 0}));
    EXPECT_THROW(batched.infer(), ov::Exception);
}

/// PagedSparseAttention as the paged-attention conversion emits it (open cache shapes, head geometry in the runtime info)
/// has its caches laid out as f16 [blocks, Hkv, 16, D] pages by ConvertPagedSparseAttnInputs and is lowered to sparse_pa by
/// CreatePagedSparseAttentionOp; the attention over a synthetic selection matches the reference.
void run_paged_sparse_attention_op_test(const split_dims& d, const std::vector<std::pair<size_t, size_t>>& cases, float rtol, float atol = 2e-3f) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    ASSERT_EQ(d.page_size, 16u) << "the GPU plugin lays the caches out in pages of 16 tokens";
    const auto f16 = ov::element::f16;
    const auto i32 = ov::element::i32;
    ov::ParameterVector params;
    const auto param = [&params](ov::element::Type type, const ov::PartialShape& shape) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(type, shape));
        return params.back();
    };
    const auto query = param(f16, {-1, I(d.Hq * d.Dh)});
    const auto key = param(f16, {-1, I(d.Hkv * d.Dh)});
    const auto value = param(f16, {-1, I(d.Hkv * d.Dv)});
    const auto key_cache = param(f16, ov::PartialShape::dynamic(4));
    const auto value_cache = param(f16, ov::PartialShape::dynamic(4));
    const auto past_lens = param(i32, {-1});
    const auto subsequence_begins = param(i32, {-1});
    const auto block_indices = param(i32, {-1});
    const auto block_indices_begins = param(i32, {-1});
    const auto sel = param(i32, {-1, 1, I(d.block_topk)});
    const auto count = param(i32, {-1, 1});
    const auto attention = std::make_shared<ov::op::internal::PagedSparseAttention>(
        ov::OutputVector{query,
                         key,
                         value,
                         key_cache,
                         value_cache,
                         past_lens,
                         subsequence_begins,
                         block_indices,
                         block_indices_begins,
                         sel,
                         count,
                         ov::op::v0::Constant::create(f16, ov::Shape{}, {1.0f / std::sqrt(static_cast<float>(d.Dh))}),
                         ov::op::v0::Constant::create(f16, ov::Shape{0}, std::vector<float>{})},
        static_cast<int64_t>(d.r));
    auto& rt = attention->get_rt_info();
    rt["num_k_heads"] = d.Hkv;
    rt["k_head_size"] = d.Dh;
    rt["num_v_heads"] = d.Hkv;
    rt["v_head_size"] = d.Dv;
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{attention}, params);

    ov::Core core;
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(f16), ov::hint::kv_cache_precision(f16)));
    EXPECT_EQ(compiled.input(3).get_partial_shape(), (ov::PartialShape{-1, I(d.Hkv), 16, I(d.Dh)}));
    EXPECT_EQ(compiled.input(4).get_partial_shape(), (ov::PartialShape{-1, I(d.Hkv), 16, I(d.Dv)}));
    auto request = compiled.create_infer_request();

    tests::random_generator rg(GET_SUITE_NAME);
    for (const auto& [past_len, q_len] : cases) {
        SCOPED_TRACE("past_len=" + std::to_string(past_len) + " q_len=" + std::to_string(q_len));
        const auto ref = make_split_reference(rg, d, past_len, q_len, Positions::Sequential);
        const auto in = paged_inputs_from_reference(ref);
        const auto plan = synthetic_plan(d, past_len, q_len);
        request.set_tensor(query, make_tensor(f16, {q_len, d.Hq * d.Dh}, in.query));
        request.set_tensor(key, make_tensor(f16, {q_len, d.Hkv * d.Dh}, in.key));
        request.set_tensor(value, make_tensor(f16, {q_len, d.Hkv * d.Dv}, in.value));
        request.set_tensor(key_cache, make_tensor(f16, {in.num_pages, d.Hkv, d.page_size, d.Dh}, in.key_cache));
        request.set_tensor(value_cache, make_tensor(f16, {in.num_pages, d.Hkv, d.page_size, d.Dv}, in.value_cache));
        request.set_tensor(past_lens, make_i32_tensor({in.past_lens.size()}, in.past_lens));
        request.set_tensor(subsequence_begins, make_i32_tensor({in.subsequence_begins.size()}, in.subsequence_begins));
        request.set_tensor(block_indices, make_i32_tensor({in.block_indices.size()}, in.block_indices));
        request.set_tensor(block_indices_begins, make_i32_tensor({in.block_indices_begins.size()}, in.block_indices_begins));
        request.set_tensor(sel, make_i32_tensor({q_len, 1, d.block_topk}, plan.sel));
        request.set_tensor(count, make_i32_tensor({q_len, 1}, plan.count));
        request.infer();

        const auto out = request.get_output_tensor(0);
        ASSERT_EQ(out.get_shape(), (ov::Shape{q_len, d.Hq * d.Dv}));
        const auto* out_data = out.data<ov::float16>();
        expect_attention_close("paged_sparse_attention_op",
                               std::vector<float>(out_data, out_data + out.get_size()),
                               ref.attention(plan_selections(plan, q_len, d.block_topk)),
                               rtol,
                               atol);
    }
}

TEST(qsa_ops_gpu_test, paged_sparse_attention_op_matches_reference) {
    run_paged_sparse_attention_op_test(two_kv_head_dims(), {{0, 37}, {37, 1}, {38, 6}, {2003, 1}}, 2e-3f);
}

TEST(qsa_ops_gpu_test, gqa_paged_sparse_attention_op_matches_reference) {
    run_paged_sparse_attention_op_test(gqa_dims(), {{0, 37}, {37, 1}, {38, 6}}, 3e-3f);
}

TEST(qsa_ops_gpu_test, paged_qsa_indexer_config_validation_rejects_illegal_attributes) {
    std::string reason;
    split_dims d;
    auto base = make_paged_indexer_config(d);
    ASSERT_TRUE(ov::op::internal::PagedQSAIndexer::validate_config(base, reason)) << reason;

    auto c = base;
    c.key_block_size = 0;
    ASSERT_FALSE(ov::op::internal::PagedQSAIndexer::validate_config(c, reason));

    c = base;
    c.block_topk = 0;
    ASSERT_FALSE(ov::op::internal::PagedQSAIndexer::validate_config(c, reason));

    c = base;
    c.indexer_rotary_dim = c.indexer_head_dim + 2;
    ASSERT_FALSE(ov::op::internal::PagedQSAIndexer::validate_config(c, reason));

    c = base;
    c.scale = -1.0f;
    ASSERT_FALSE(ov::op::internal::PagedQSAIndexer::validate_config(c, reason));

    // scale == 0 selects the 1 / sqrt(indexer_head_dim) default.
    c = base;
    c.scale = 0.0f;
    ASSERT_TRUE(ov::op::internal::PagedQSAIndexer::validate_config(c, reason)) << reason;
    EXPECT_FLOAT_EQ(ov::op::internal::PagedQSAIndexer::effective_scale(c), 1.0f / std::sqrt(static_cast<float>(d.Di)));
}

TEST(qsa_ops_gpu_test, paged_qsa_indexer_rejects_page_size_not_divisible_by_key_block_size) {
    split_dims d;
    using In = ov::op::internal::PagedQSAIndexer::InputIdx;
    auto args = make_paged_indexer_args(d, 8, d.page_size / d.r);
    args[In::INDEX_KEY_CACHE] = make_param({8, 1, I(d.page_size + 1), I(d.Di)});  // page_size is read from this cache
    EXPECT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception);
}

TEST(qsa_ops_gpu_test, paged_qsa_indexer_output_shapes_and_clone) {
    split_dims d;
    const size_t num_pages = 8;
    const size_t summaries_per_page = d.page_size / d.r;
    auto node = std::make_shared<ov::op::internal::PagedQSAIndexer>(make_paged_indexer_args(d, num_pages, summaries_per_page), make_paged_indexer_config(d));

    ASSERT_EQ(node->get_output_size(), 2u);
    const auto& selected_block_indices_ps = node->get_output_partial_shape(0);
    ASSERT_EQ(selected_block_indices_ps.size(), 3u);
    ASSERT_EQ(selected_block_indices_ps[1].get_length(), 1);  // num_selection_heads == 1
    ASSERT_EQ(selected_block_indices_ps[2].get_length(), I(d.block_topk));
    ASSERT_EQ(node->get_output_element_type(0), ov::element::i32);
    ASSERT_EQ(node->get_output_element_type(1), ov::element::i32);

    auto clone = node->clone_with_new_inputs(node->input_values());
    ASSERT_NE(std::dynamic_pointer_cast<ov::op::internal::PagedQSAIndexer>(clone), nullptr)
        << "clone_with_new_inputs() must not silently downgrade to the base ov::op::internal::PagedQSAIndexer type";
}

TEST(qsa_ops_gpu_test, paged_qsa_indexer_resolves_default_scale) {
    split_dims d;
    auto cfg = make_paged_indexer_config(d);
    cfg.scale = 0.0f;
    auto node = std::make_shared<ov::op::internal::PagedQSAIndexer>(make_paged_indexer_args(d, 8, d.page_size / d.r), cfg);
    EXPECT_FLOAT_EQ(node->get_config().scale, 0.0f);  // sentinel stays in the IR; consumers resolve it
    EXPECT_FLOAT_EQ(ov::op::internal::PagedQSAIndexer::effective_scale(node->get_config()), 1.0f / std::sqrt(static_cast<float>(d.Di)));
}

TEST(qsa_ops_gpu_test, paged_qsa_indexer_rejects_wrong_input_count) {
    split_dims d;
    auto args = make_paged_indexer_args(d, 8, d.page_size / d.r);
    args.pop_back();
    ASSERT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception);
}

TEST(qsa_ops_gpu_test, paged_qsa_indexer_rejects_bad_rope_shapes) {
    split_dims d;
    using In = ov::op::internal::PagedQSAIndexer::InputIdx;
    const size_t spp = d.page_size / d.r;
    auto args = make_paged_indexer_args(d, 8, spp);
    args[In::ROPE_COS] = make_param({-1, I(d.rotary / 2)});  // a half-width row, not rotary
    EXPECT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception) << "rope_cos width";

    args = make_paged_indexer_args(d, 8, spp);
    args[In::ROPE_SIN] = make_param({3, I(d.rotary)});
    args[In::INDEX_QUERY] = make_param({4, I(d.Hiq * d.Di)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception) << "rope_sin tokens";

    args = make_paged_indexer_args(d, 8, spp);
    args[In::INDEX_BLOCK_ROPE_CACHE] = make_param({8, I(spp), I(d.rotary)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception) << "rope cache row width";

    args = make_paged_indexer_args(d, 8, spp);
    args[In::INDEX_BLOCK_ROPE_CACHE] = make_param({9, I(spp), I(2 * d.rotary)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception) << "rope cache num_blocks";

    args = make_paged_indexer_args(d, 8, spp);
    args[In::INDEX_BLOCK_ROPE_CACHE] = make_param({8, I(spp), I(2 * d.rotary)}, ov::element::f32);
    EXPECT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception) << "rope cache type";
}

TEST(qsa_ops_gpu_test, paged_qsa_indexer_requires_i32_integer_inputs) {
    split_dims d;
    using In = ov::op::internal::PagedQSAIndexer::InputIdx;
    for (size_t idx : {In::BLOCK_INDICES, In::BLOCK_INDICES_BEGINS, In::SUBSEQUENCE_BEGINS, In::PAST_LENS}) {
        auto args = make_paged_indexer_args(d, 8, d.page_size / d.r);
        args[idx] = make_param({-1}, ov::element::i64);
        EXPECT_THROW((void)std::make_shared<ov::op::internal::PagedQSAIndexer>(args, make_paged_indexer_config(d)), ov::Exception) << "input " << idx;
    }
}

TEST(qsa_ops_gpu_test, dense_qsa_indexer_validates_state_rope_and_key_length) {
    split_dims d;
    using In = ov::op::internal::QSAIndexer::InputIdx;
    using Out = ov::op::internal::QSAIndexer::OutputIdx;
    std::shared_ptr<ov::op::internal::QSAIndexer> node;
    ASSERT_NO_THROW(node = std::make_shared<ov::op::internal::QSAIndexer>(make_dense_indexer_args(d), make_dense_indexer_config(d)));
    // Outputs: selection plus the updated state, shaped and typed like the state inputs.
    ASSERT_EQ(node->get_output_size(), Out::COUNT);
    EXPECT_EQ(node->get_output_partial_shape(Out::SELECTED_BLOCK_INDICES), (ov::PartialShape{1, 1, -1, I(d.block_topk)}));
    for (auto [out, in] : {std::pair{Out::BLOCK_INDEX_KEYS_CACHE, In::BLOCK_INDEX_KEYS_CACHE},
                           std::pair{Out::PAST_INCOMPLETE_RAW_K, In::PAST_INCOMPLETE_RAW_K},
                           std::pair{Out::PAST_INCOMPLETE_ROPE, In::PAST_INCOMPLETE_ROPE}}) {
        EXPECT_EQ(node->get_output_partial_shape(out), node->get_input_partial_shape(in));
        EXPECT_EQ(node->get_output_element_type(out), ov::element::f16);
    }

    auto args = make_dense_indexer_args(d);
    args[In::ROPE_COS] = make_param({1, -1, I(d.rotary)}, ov::element::f32);
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "rope_cos type";

    args = make_dense_indexer_args(d);
    args[In::ROPE_COS] = make_param({1, -1, I(d.rotary / 2)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "half-width rope_cos";

    args = make_dense_indexer_args(d);
    args[In::ROPE_COS] = make_param({-1, I(d.rotary)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "rank-2 rope_cos";

    args = make_dense_indexer_args(d);
    args[In::ROPE_SIN] = make_param({2, -1, I(d.rotary)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "batch mismatch";

    args = make_dense_indexer_args(d);
    args[In::KEY_LENGTH] = make_param({1}, ov::element::i64);
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "i64 key_length";

    args = make_dense_indexer_args(d);
    args[In::PAST_INCOMPLETE_RAW_K] = make_param({1, 1, I(d.r), I(d.Di)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "r raw-key slots";

    args = make_dense_indexer_args(d);
    args[In::PAST_INCOMPLETE_ROPE] = make_param({1, I(d.rotary)});
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "non-interleaved rope state";

    args = make_dense_indexer_args(d);
    args[In::BLOCK_INDEX_KEYS_CACHE] = make_param({1, 1, -1, I(d.Di)}, ov::element::f32);
    EXPECT_THROW((void)std::make_shared<ov::op::internal::QSAIndexer>(args, make_dense_indexer_config(d)), ov::Exception) << "summary type";
}

cldnn::sparse_pa::Config make_sparse_pa_config(const split_dims& d) {
    cldnn::sparse_pa::Config c;
    c.num_heads = d.Hq;
    c.num_kv_heads = d.Hkv;
    c.num_selection_heads = 1;
    c.k_head_size = d.Dh;
    c.v_head_size = d.Dv;
    c.key_block_size = d.r;
    c.query_block_size = 1;
    c.causal = true;
    return c;
}

TEST(qsa_ops_gpu_test, sparse_pa_config_validation_rejects_illegal_attributes) {
    std::string reason;
    split_dims d;
    auto base = make_sparse_pa_config(d);
    ASSERT_TRUE(cldnn::sparse_pa::validate_config(base, reason)) << reason;

    auto c = base;
    c.num_kv_heads = 2;
    c.num_heads = 3;  // not a multiple of num_kv_heads
    ASSERT_FALSE(cldnn::sparse_pa::validate_config(c, reason));

    c = base;
    c.num_selection_heads = 3;  // not 1, num_kv_heads, or num_heads
    ASSERT_FALSE(cldnn::sparse_pa::validate_config(c, reason));

    c = base;
    c.query_block_size = 2;  // not implemented in this pass
    ASSERT_FALSE(cldnn::sparse_pa::validate_config(c, reason));
}

ov::intel_gpu::op::SparseSDPA::Config make_sparse_sdpa_config(const split_dims& d) {
    ov::intel_gpu::op::SparseSDPA::Config c;
    c.num_heads = d.Hq;
    c.num_kv_heads = d.Hkv;
    c.num_selection_heads = 1;
    c.k_head_size = d.Dh;
    c.v_head_size = d.Dv;
    c.key_block_size = d.r;
    c.query_block_size = 1;
    c.causal = true;
    return c;
}

TEST(qsa_ops_gpu_test, sparse_sdpa_config_validation_rejects_illegal_attributes) {
    std::string reason;
    split_dims d;
    auto base = make_sparse_sdpa_config(d);
    ASSERT_TRUE(ov::intel_gpu::op::SparseSDPA::validate_config(base, reason)) << reason;

    auto c = base;
    c.num_selection_heads = 3;
    ASSERT_FALSE(ov::intel_gpu::op::SparseSDPA::validate_config(c, reason));

    c = base;
    c.query_block_size = 2;
    ASSERT_FALSE(ov::intel_gpu::op::SparseSDPA::validate_config(c, reason));
}

ov::OutputVector make_sparse_sdpa_args(const split_dims& d, ov::element::Type_t et = ov::element::f16) {
    return {make_param({1, I(d.Hq), -1, I(d.Dh)}, et),
            make_param({1, I(d.Hkv), -1, I(d.Dh)}, et),
            make_param({1, I(d.Hkv), -1, I(d.Dv)}, et),
            make_param({1, 1, -1, I(d.block_topk)}, ov::element::i32),
            make_param({1, 1, -1}, ov::element::i32),
            make_param({1}, ov::element::i32)};
}

TEST(qsa_ops_gpu_test, sparse_sdpa_output_shape_and_optional_inputs) {
    split_dims d;
    auto args = make_sparse_sdpa_args(d);
    auto node = std::make_shared<ov::intel_gpu::op::SparseSDPA>(args, make_sparse_sdpa_config(d));
    ASSERT_FALSE(node->has_scale_input());
    ASSERT_FALSE(node->has_sinks());

    const auto& out_ps = node->get_output_partial_shape(0);
    ASSERT_EQ(out_ps.size(), 4u);
    ASSERT_EQ(out_ps[1].get_length(), I(d.Hq));
    ASSERT_EQ(out_ps[3].get_length(), I(d.Dv));

    args.push_back(make_param({}));  // scale
    auto node_with_scale = std::make_shared<ov::intel_gpu::op::SparseSDPA>(args, make_sparse_sdpa_config(d));
    ASSERT_TRUE(node_with_scale->has_scale_input());
    ASSERT_FALSE(node_with_scale->has_sinks());

    args.push_back(make_param({I(d.Hq)}));  // sinks
    auto node_with_sinks = std::make_shared<ov::intel_gpu::op::SparseSDPA>(args, make_sparse_sdpa_config(d));
    ASSERT_TRUE(node_with_sinks->has_sinks());

    auto clone = node->clone_with_new_inputs(node->input_values());
    ASSERT_NE(std::dynamic_pointer_cast<ov::intel_gpu::op::SparseSDPA>(clone), nullptr);

    args = make_sparse_sdpa_args(d);
    args[SparseSDPAIn::SELECTED_BLOCK_INDICES] = make_param({1, 1, -1, I(d.block_topk)}, ov::element::i64);
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::SparseSDPA>(args, make_sparse_sdpa_config(d)), ov::Exception);

    args = make_sparse_sdpa_args(d);
    args[SparseSDPAIn::KEY_LENGTH] = make_param({1}, ov::element::i64);
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::SparseSDPA>(args, make_sparse_sdpa_config(d)), ov::Exception) << "i64 key_length";

    args = make_sparse_sdpa_args(d);
    args[SparseSDPAIn::KEY_LENGTH] = make_param({2}, ov::element::i32);
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::SparseSDPA>(args, make_sparse_sdpa_config(d)), ov::Exception) << "key_length batch";

    args = make_sparse_sdpa_args(d);
    args.pop_back();
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::SparseSDPA>(args, make_sparse_sdpa_config(d)), ov::Exception) << "key_length is required";
}

// ---------------------------------------------------------------------------
// Plugin-level rejection of configurations outside the v1 GPU scope
// (H_ik == 1, num_selection_heads == 1, f16 data). Goes through ov::Core so the ProgramBuilder
// factories are exercised; no device support is needed since lowering fails first.
// ---------------------------------------------------------------------------

bool gpu_in_core(ov::Core& core) {
    std::vector<std::string> devices;
    try {
        devices = core.get_available_devices();
    } catch (...) {
    }
    return std::any_of(devices.begin(), devices.end(), [](const std::string& dev) {
        return dev.rfind("GPU", 0) == 0;
    });
}

void expect_compile_error(ov::Core& core, const std::shared_ptr<ov::Node>& op, const ov::AnyMap& props, const std::string& needle) {
    ov::ParameterVector params;
    for (const auto& input : op->input_values()) {
        if (auto p = ov::as_type_ptr<ov::op::v0::Parameter>(input.get_node_shared_ptr())) {
            params.push_back(p);
        }
    }
    ov::ResultVector results;
    for (const auto& output : op->outputs()) {
        results.push_back(std::make_shared<ov::op::v0::Result>(output));
    }
    auto model = std::make_shared<ov::Model>(results, params);
    try {
        core.compile_model(model, get_engine_gpu_device_name(), props);
        ADD_FAILURE() << "compile_model unexpectedly succeeded; expected an error containing '" << needle << "'";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
    }
}

TEST(qsa_ops_gpu_test, plugin_rejects_incomplete_query_fusion) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }
    const split_dims d;
    for (const bool paged : {false, true}) {
        for (const auto& [norm, rope] : {std::pair{false, false}, std::pair{false, true}, std::pair{true, false}}) {
            SCOPED_TRACE(::testing::Message() << "paged=" << paged << " norm=" << norm << " rope=" << rope);
            std::shared_ptr<ov::Node> indexer;
            if (paged) {
                auto config = make_paged_indexer_config(d);
                config.query_norm = norm;
                config.query_rope = rope;
                indexer = std::make_shared<ov::op::internal::PagedQSAIndexer>(make_paged_indexer_args(d, 8, d.page_size / d.r), config);
            } else {
                auto config = make_dense_indexer_config(d);
                config.query_norm = norm;
                config.query_rope = rope;
                indexer = std::make_shared<ov::op::internal::QSAIndexer>(make_dense_indexer_args(d), config);
            }
            expect_compile_error(core, indexer, {}, "only query_norm == true and query_rope == true are supported");
        }
    }
}

TEST(qsa_ops_gpu_test, plugin_rejects_unsupported_indexer_heads_and_precision) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }
    split_dims d;
    d.Hiq = 2;

    auto make_dense = [&](size_t h_ik, size_t num_selection_heads) {
        auto args = make_dense_indexer_args(d, h_ik);
        args[DenseIdxIn::Q_NORM_WEIGHT] = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{d.Di}, std::vector<float>(d.Di, 1.0f));
        args[DenseIdxIn::K_NORM_WEIGHT] = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{d.Di}, std::vector<float>(d.Di, 1.0f));
        auto cfg = make_dense_indexer_config(d);
        cfg.num_selection_heads = num_selection_heads;
        return std::make_shared<ov::op::internal::QSAIndexer>(args, cfg);
    };
    expect_compile_error(core, make_dense(2, 1), {}, "only H_ik == 1 is supported");
    expect_compile_error(core, make_dense(2, 2), {}, "only num_selection_heads == 1 is supported");

    auto sdpa = std::make_shared<ov::intel_gpu::op::SparseSDPA>(make_sparse_sdpa_args(d, ov::element::f32), make_sparse_sdpa_config(d));
    expect_compile_error(core, sdpa, {ov::hint::inference_precision(ov::element::f32)}, "must be f16");

    auto sink_args = make_sparse_sdpa_args(d);
    sink_args.push_back(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.25f}));
    sink_args.push_back(make_param({I(d.Hq)}));
    auto sdpa_sinks = std::make_shared<ov::intel_gpu::op::SparseSDPA>(sink_args, make_sparse_sdpa_config(d));
    expect_compile_error(core, sdpa_sinks, {}, "sinks input is not supported");
}

}  // namespace

// ---------------------------------------------------------------------------
// Performance (DISABLED_ by default). Wall-clock per synchronous execute(), which
// includes host dispatch and plan uploads, with Large GQA shapes. The traffic
// estimate assumes no cache reuse across query tokens, so prefill GB/s is an upper bound.
// ---------------------------------------------------------------------------

namespace {

struct perf_case {
    bool paged;
    size_t past_len;
    size_t q_len;
    bool no_dpas_score = false;  // Di=16 fails the Q2 dpas gate, forcing the non-dpas Q2 path
};

struct perf_timing {
    double avg_ms = 0.0;
    double min_ms = 0.0;
};

perf_timing time_network(network& net, const primitive_id& out_id, int warmup, int iterations) {
    auto run_once = [&]() {
        auto outputs = net.execute();
        outputs.at(out_id).get_memory();
        net.get_stream().finish();
    };
    for (int i = 0; i < warmup; i++) {
        run_once();
    }
    perf_timing t;
    t.min_ms = std::numeric_limits<double>::max();
    double total = 0.0;
    for (int i = 0; i < iterations; i++) {
        const auto start = std::chrono::steady_clock::now();
        run_once();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        total += ms;
        t.min_ms = std::min(t.min_ms, ms);
    }
    t.avg_ms = total / iterations;
    return t;
}

double indexer_bytes(const split_dims& d, size_t past_len, size_t q_len) {
    const double n_blocks = static_cast<double>((past_len + q_len) / d.r);
    const double tiles = static_cast<double>((q_len + 15) / 16);
    return q_len * (d.Hiq + 1) * d.Di * 2.0 + tiles * n_blocks * d.Di * 2.0 + q_len * n_blocks * 4.0 * 2.0 + q_len * d.block_topk * 4.0;
}

double attention_bytes(const split_dims& d, size_t past_len, size_t q_len) {
    double bytes = q_len * d.Hq * (d.Dh + d.Dv) * 2.0;
    for (size_t t = 0; t < q_len; t++) {
        const size_t n_complete = (past_len + t + 1) / d.r;
        const double tokens = static_cast<double>(std::min(d.block_topk, n_complete) * d.r + d.r);
        bytes += tokens * d.Hkv * (d.Dh + d.Dv) * 2.0;
    }
    return bytes;
}

void print_perf(const char* op, const perf_case& c, const perf_timing& t, double bytes) {
    const double gbps = bytes / (t.avg_ms * 1e-3) / 1e9;
    std::cout << "QSA_PERF " << std::left << std::setw(16) << op << " mode=" << std::setw(7) << (c.q_len == 1 ? "decode" : "prefill") << " ctx=" << std::setw(6)
              << (c.past_len + c.q_len) << " q=" << std::setw(5) << c.q_len << std::right << std::fixed << std::setprecision(3) << " avg_ms=" << std::setw(8)
              << t.avg_ms << " min_ms=" << std::setw(8) << t.min_ms << std::setprecision(1) << " est_MB=" << std::setw(7) << bytes / 1e6
              << " eff_GB/s=" << std::setw(6) << gbps << " (BMG peak 456)" << std::endl;
}

class qsa_ops_perf : public ::testing::TestWithParam<perf_case> {};

TEST_P(qsa_ops_perf, gqa) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    const auto c = GetParam();
    auto d = gqa_dims();
    if (c.no_dpas_score) {
        d.Di = 16;
        d.rotary = 8;
    }
    auto& engine = get_test_engine();
    // Microsecond kernels never ramp the GPU clock in 3 warmups: QSA_PERF_WARMUP / QSA_PERF_ITERS settle it.
    auto env_int = [](const char* name, int fallback) {
        const char* v = std::getenv(name);
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : fallback;
    };
    const int warmup = env_int("QSA_PERF_WARMUP", 3);
    const int iterations = env_int("QSA_PERF_ITERS", 20);

    const char* indexer_name = c.paged ? "PagedQSAIndexer" : "QSAIndexer";
    const char* attention_name = c.paged ? "SparsePA" : "SparseSDPA";
    const double idx_bytes = indexer_bytes(d, c.past_len, c.q_len);
    const double attn_bytes = attention_bytes(d, c.past_len, c.q_len);

    std::unique_ptr<network> idx_net, attn_net, pair_net;
    if (c.paged) {
        const auto in = paged_inputs_synthetic(d, c.past_len, c.q_len);
        idx_net = build_paged_network(engine, in, Stage::IndexerOnly);
        attn_net = build_paged_network(engine, in, Stage::AttentionOnly);
        pair_net = build_paged_network(engine, in, Stage::Pair);
    } else {
        const auto in = dense_inputs_synthetic(d, c.past_len, c.q_len);
        idx_net = build_dense_network(engine, in, Stage::IndexerOnly);
        attn_net = build_dense_network(engine, in, Stage::AttentionOnly);
        pair_net = build_dense_network(engine, in, Stage::Pair);
    }
    print_perf(indexer_name, c, time_network(*idx_net, "indexer", warmup, iterations), idx_bytes);
    print_perf(attention_name, c, time_network(*attn_net, "attn", warmup, iterations), attn_bytes);
    print_perf(c.paged ? "Paged pair" : "Dense pair", c, time_network(*pair_net, "attn", warmup, iterations), idx_bytes + attn_bytes);
}

INSTANTIATE_TEST_SUITE_P(DISABLED_qsa_ops_perf,
                         qsa_ops_perf,
                         ::testing::Values(perf_case{true, 511, 1},
                                           perf_case{true, 1023, 1},
                                           perf_case{true, 2047, 1},
                                           perf_case{true, 4095, 1},
                                           perf_case{true, 16383, 1},
                                           perf_case{true, 32767, 1},
                                           perf_case{true, 3072, 1024},
                                           perf_case{true, 0, 4096},
                                           perf_case{true, 3072, 1024, true},
                                           perf_case{true, 0, 4096, true},
                                           perf_case{false, 511, 1},
                                           perf_case{false, 1023, 1},
                                           perf_case{false, 2047, 1},
                                           perf_case{false, 4095, 1},
                                           perf_case{false, 16383, 1},
                                           perf_case{false, 32767, 1},
                                           perf_case{false, 3072, 1024},
                                           perf_case{false, 0, 4096},
                                           perf_case{false, 3072, 1024, true},
                                           perf_case{false, 0, 4096, true}),
                         [](const ::testing::TestParamInfo<perf_case>& info) {
                             const auto& c = info.param;
                             return std::string(c.paged ? "paged" : "dense") + "_ctx" + std::to_string(c.past_len + c.q_len) + "_q" + std::to_string(c.q_len) +
                                    (c.no_dpas_score ? "_nodpasq2" : "");
                         });

// Per-kernel sweep driver for external GPU tracing (e.g. onetrace -d): one dense (QSAIndexer +
// SparseSDPA) or paged (PagedQSAIndexer + SparsePA) pair with large-GQA dims, configured via the
// environment: QSA_PERF_IMPL=dense|paged, QSA_PERF_PHASE=prefill|decode, QSA_PERF_B, QSA_PERF_LEN
// (prompt length / history length), QSA_PERF_PAST (history before a prefill chunk), QSA_PERF_ITERS, QSA_PERF_WARMUP,
// QSA_PERF_SCORE_BUDGET (BLOCK_SCORES budget in bytes, forces chunked scoring), QSA_PERF_FLUSH_MB (writes
// that many MiB between iterations to evict L2), QSA_PERF_STAGES (comma list of pair|indexer|attention, default pair).
TEST(qsa_ops_perf_sweep, DISABLED_pair) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    auto env_size = [](const char* name, size_t fallback) {
        const char* v = std::getenv(name);
        return v ? static_cast<size_t>(std::strtoull(v, nullptr, 10)) : fallback;
    };
    const char* phase_env = std::getenv("QSA_PERF_PHASE");
    const std::string phase = phase_env ? phase_env : "prefill";
    ASSERT_TRUE(phase == "prefill" || phase == "decode") << phase;
    const size_t batch = env_size("QSA_PERF_B", 1);
    const size_t len = env_size("QSA_PERF_LEN", 1024);
    const int iterations = static_cast<int>(env_size("QSA_PERF_ITERS", 30));
    const size_t flush_mb = env_size("QSA_PERF_FLUSH_MB", 0);
    const int warmup = static_cast<int>(env_size("QSA_PERF_WARMUP", 5));
    scoped_score_budget budget(env_size("QSA_PERF_SCORE_BUDGET", 0));

    auto& engine = get_test_engine();
    const char* impl_env = std::getenv("QSA_PERF_IMPL");
    const std::string impl = impl_env ? impl_env : "dense";
    ASSERT_TRUE(impl == "dense" || impl == "paged") << impl;
    const size_t past = phase == "prefill" ? env_size("QSA_PERF_PAST", 0) : len;
    const size_t q_len = phase == "prefill" ? len : 1;
    const char* stages_env = std::getenv("QSA_PERF_STAGES");
    std::stringstream stages(stages_env ? stages_env : "pair");
    memory::ptr flush;
    if (flush_mb != 0) {
        flush = engine.allocate_memory(layout{ov::PartialShape{I(flush_mb << 20)}, data_types::u8, format::bfyx}, allocation_type::usm_device);
    }
    std::string stage_name;
    while (std::getline(stages, stage_name, ',')) {
        ASSERT_TRUE(stage_name == "pair" || stage_name == "indexer" || stage_name == "attention") << stage_name;
        const Stage stage = stage_name == "pair" ? Stage::Pair : (stage_name == "indexer" ? Stage::IndexerOnly : Stage::AttentionOnly);
        const std::string out_id = stage == Stage::IndexerOnly ? "indexer" : "attn";
        std::unique_ptr<network> net;
        if (impl == "paged") {
            net = build_paged_network(engine, paged_inputs_synthetic(gqa_dims(), past, q_len, batch), stage);
        } else {
            net = build_dense_network(engine, dense_inputs_synthetic(gqa_dims(), past, q_len, batch), stage);
        }
        auto run_once = [&]() {
            if (flush) {
                flush->fill(get_test_stream(), static_cast<unsigned char>(0), {}, true);
            }
            const auto start = std::chrono::steady_clock::now();
            auto outputs = net->execute();
            outputs.at(out_id).get_memory();
            net->get_stream().finish();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        for (int i = 0; i < warmup; i++) {
            run_once();
        }
        double total = 0.0;
        double best = std::numeric_limits<double>::max();
        for (int i = 0; i < iterations; i++) {
            const double ms = run_once();
            total += ms;
            best = std::min(best, ms);
        }
        const double scores_mb = stage == Stage::AttentionOnly ? 0.0 : static_cast<double>(block_scores_bytes(*net->get_primitive("indexer"))) / (1 << 20);
        std::cout << "QSA_SWEEP impl=" << impl << " phase=" << phase << " B=" << batch << " past=" << past << " len=" << len << " calls=" << warmup + iterations
                  << " wall_avg_ms=" << total / iterations << " wall_min_ms=" << best << " flush_mb=" << flush_mb << " stage=" << stage_name
                  << " block_scores_mb=" << scores_mb << std::endl;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// DSA k-pool mode of the dense indexer (QSAIndexer::Config::dsa_kpool)
// ---------------------------------------------------------------------------
namespace {

/// One batch row of a DSA call: `past` tokens are already in the state, `q_len` tokens are new.
struct dsa_row {
    size_t past = 0;
    std::vector<float> query;        // [q_len, Hiq, Di], used as given
    std::vector<float> raw;          // [q_len, 2 * Di], rows [key | gate]
    std::vector<float> weights;      // [q_len, Hiq]
    std::vector<float> past_blocks;  // [past / r, Di], keys of the cached complete blocks
    std::vector<float> past_raw;     // [past % r, 2 * Di], staged rows of the incomplete block
};

/// Reference of the gated pooling: per channel c, sum_s softmax_s(gate[s][c] + ape[c][s]) * key[s][c].
std::vector<float> dsa_pool(const std::vector<const float*>& rows, const std::vector<float>& ape, size_t Di, size_t r) {
    std::vector<float> out(Di);
    for (size_t c = 0; c < Di; c++) {
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t s = 0; s < r; s++) {
            mx = std::max(mx, static_cast<double>(rows[s][Di + c]) + ape[c * r + s]);
        }
        double num = 0.0, den = 0.0;
        for (size_t s = 0; s < r; s++) {
            const double e = std::exp(static_cast<double>(rows[s][Di + c]) + ape[c * r + s] - mx);
            num += e * rows[s][c];
            den += e;
        }
        out[c] = static_cast<float>(ov::float16(static_cast<float>(num / den)));
    }
    return out;
}

/// Runs one dense DSA call of rows with a common `q_len` and checks the block keys, the staged rows and the
/// selections against the reference: score(block) = sum_h weights[h] * max(0, q[h] . key(block)).
void run_dsa_dense_test(size_t Hiq, size_t Di, size_t block_topk, const std::vector<size_t>& pasts, size_t q_len) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    using Out = ov::op::internal::QSAIndexer::OutputIdx;
    constexpr size_t r = 4;
    const size_t batch = pasts.size();
    const size_t W = 2 * Di;
    auto& engine = get_test_engine();

    const auto values = [](size_t count, uint32_t seed, float scale) {
        auto v = lcg_vec(count, seed, scale);
        quantize_f16(v);
        return v;
    };
    const auto ape = values(Di * r, 11, 2.0f);
    std::vector<dsa_row> rows(batch);
    size_t cap = 1;
    for (size_t b = 0; b < batch; b++) {
        auto& row = rows[b];
        const auto seed = static_cast<uint32_t>(100 * (b + 1));
        row.past = pasts[b];
        row.query = values(q_len * Hiq * Di, seed + 1, 1.0f);
        row.raw = values(q_len * W, seed + 2, 2.0f);
        row.weights = values(q_len * Hiq, seed + 3, 1.0f);  // both signs
        row.past_blocks = values((row.past / r) * Di, seed + 4, 1.0f);
        row.past_raw = values((row.past % r) * W, seed + 5, 2.0f);
        cap = std::max(cap, (row.past + q_len) / r);
    }

    std::vector<float> index_query, raw_keys, weights, cache(batch * cap * Di, 0.0f), raw_state(batch * (r - 1) * W, 0.0f);
    std::vector<int32_t> key_length;
    for (size_t b = 0; b < batch; b++) {
        const auto& row = rows[b];
        append(index_query, row.query);
        append(raw_keys, row.raw);
        append(weights, row.weights);
        std::copy(row.past_blocks.begin(), row.past_blocks.end(), cache.begin() + b * cap * Di);
        std::copy(row.past_raw.begin(), row.past_raw.end(), raw_state.begin() + b * (r - 1) * W);
        key_length.push_back(static_cast<int32_t>(row.past + q_len));
    }

    ov::op::internal::QSAIndexer::Config cfg;
    cfg.key_block_size = r;
    cfg.block_topk = block_topk;
    cfg.num_selection_heads = 1;
    cfg.indexer_rotary_dim = 0;
    cfg.indexer_head_dim = Di;
    cfg.scale = 1.0f;
    cfg.query_norm = false;
    cfg.query_rope = false;
    cfg.dsa_kpool = true;

    const auto B = I(batch);
    const auto q = I(q_len);
    const std::vector<float> ones(Di, 1.0f);
    topology topo;
    topo.add(input_layout("index_query", layout{{B, q, I(Hiq), I(Di)}, data_types::f16, format::bfyx}));
    topo.add(input_layout("raw_index_keys", layout{{B, q, 1, I(W)}, data_types::f16, format::bfyx}));
    // DSA has no RoPE: the cos / sin rows and the incomplete RoPE row are zero-size.
    topo.add(input_layout("rope_cos", layout{{B, q, 0}, data_types::f16, format::bfyx}));
    topo.add(input_layout("rope_sin", layout{{B, q, 0}, data_types::f16, format::bfyx}));
    topo.add(data("key_length", make_i32(engine, {B}, key_length)));
    topo.add(data("q_norm", make_f16(engine, {I(Di)}, ones)));
    topo.add(data("k_norm", make_f16(engine, {I(Di)}, ones)));
    topo.add(input_layout("block_index_keys_cache", layout{{B, 1, I(cap), I(Di)}, data_types::f16, format::bfyx}));
    topo.add(input_layout("raw_state", layout{{B, 1, I(r - 1), I(W)}, data_types::f16, format::bfyx}));
    topo.add(input_layout("rope_state", layout{{B, 0}, data_types::f16, format::bfyx}));
    topo.add(data("pool_ape", make_f16(engine, {I(Di), I(r)}, ape)));
    topo.add(input_layout("head_weights", layout{{B, q, I(Hiq)}, data_types::f16, format::bfyx}));
    static_assert(DenseIdxIn::COUNT_DSA == 12, "keep the test input order in sync with QSAIndexer::InputIdx");
    topo.add(qsa_indexer("indexer",
                         {input_info("index_query"),
                          input_info("raw_index_keys"),
                          input_info("rope_cos"),
                          input_info("rope_sin"),
                          input_info("key_length"),
                          input_info("q_norm"),
                          input_info("k_norm"),
                          input_info("block_index_keys_cache"),
                          input_info("raw_state"),
                          input_info("rope_state"),
                          input_info("pool_ape"),
                          input_info("head_weights")},
                         cfg));
    auto net = make_network(engine, topo, false);
    const auto empty = [&](const ov::PartialShape& shape) {
        return engine.allocate_memory(layout{shape, data_types::f16, format::bfyx});
    };
    net->set_input_data("index_query", make_f16(engine, {B, q, I(Hiq), I(Di)}, index_query));
    net->set_input_data("raw_index_keys", make_f16(engine, {B, q, 1, I(W)}, raw_keys));
    net->set_input_data("rope_cos", empty({B, q, 0}));
    net->set_input_data("rope_sin", empty({B, q, 0}));
    net->set_input_data("block_index_keys_cache", make_f16(engine, {B, 1, I(cap), I(Di)}, cache));
    net->set_input_data("raw_state", make_f16(engine, {B, 1, I(r - 1), I(W)}, raw_state));
    net->set_input_data("rope_state", empty({B, 0}));
    net->set_input_data("head_weights", make_f16(engine, {B, q, I(Hiq)}, weights));
    net->execute();
    // The test config may use an out-of-order queue: wait for every kernel before reading back.
    net->get_stream().finish();

    auto indexer = net->get_primitive("indexer");
    const auto sel = read_i32(indexer->output_memory_ptr(Out::SELECTED_BLOCK_INDICES));
    const auto count = read_i32(indexer->output_memory_ptr(Out::SELECTED_BLOCK_COUNT));
    const auto summary = read_f16(indexer->output_memory_ptr(Out::BLOCK_INDEX_KEYS_CACHE));
    const auto staged = read_f16(indexer->output_memory_ptr(Out::PAST_INCOMPLETE_RAW_K));
    ASSERT_GE(sel.size(), batch * q_len * block_topk);
    ASSERT_GE(count.size(), batch * q_len);
    ASSERT_GE(summary.size(), batch * cap * Di);
    ASSERT_GE(staged.size(), batch * (r - 1) * W);

    for (size_t b = 0; b < batch; b++) {
        const auto& row = rows[b];
        const size_t total = row.past + q_len;
        const size_t past_blocks = row.past / r;
        SCOPED_TRACE("row " + std::to_string(b) + " past=" + std::to_string(row.past) + " q_len=" + std::to_string(q_len));
        // Token p: a staged row of the incomplete past block, or a new row.
        const auto token = [&](size_t p) {
            return p < row.past ? row.past_raw.data() + (p - past_blocks * r) * W : row.raw.data() + (p - row.past) * W;
        };

        // Block keys: the cached ones are kept as they are, the ones completed by this call are pooled.
        std::vector<std::vector<float>> keys(total / r);
        size_t mismatches = 0;
        for (size_t blk = 0; blk < total / r; blk++) {
            if (blk < past_blocks) {
                keys[blk].assign(row.past_blocks.begin() + blk * Di, row.past_blocks.begin() + (blk + 1) * Di);
            } else {
                keys[blk] = dsa_pool({token(blk * r), token(blk * r + 1), token(blk * r + 2), token(blk * r + 3)}, ape, Di, r);
            }
            for (size_t c = 0; c < Di; c++) {
                const float got = summary[(b * cap + blk) * Di + c];
                const float expected = keys[blk][c];
                const bool ok = blk < past_blocks ? got == expected : std::fabs(got - expected) <= 1e-2f + 1e-2f * std::fabs(expected);
                if (!ok && mismatches++ < 8) {
                    ADD_FAILURE() << "block key[" << blk << "][" << c << "] gpu=" << got << " ref=" << expected;
                }
            }
        }

        // The incomplete block: every token of it, key and gate halves, at slot p % r.
        for (size_t p = (total / r) * r; p < total; p++) {
            for (size_t i = 0; i < W; i++) {
                const float got = staged[(b * (r - 1) + p % r) * W + i];
                if (got != token(p)[i] && mismatches++ < 8) {
                    ADD_FAILURE() << "staged token " << p << "[" << i << "] gpu=" << got << " ref=" << token(p)[i];
                }
            }
        }
        EXPECT_EQ(mismatches, 0u);

        // Selections: the top blocks among the complete ones up to each query position, by the weighted ReLU score.
        for (size_t l = 0; l < q_len; l++) {
            const size_t visible = (row.past + l + 1) / r;
            const size_t expected_count = std::min(block_topk, visible);
            ASSERT_EQ(static_cast<size_t>(count[b * q_len + l]), expected_count) << "l=" << l;
            if (expected_count == 0) {
                continue;
            }
            std::vector<float> score(visible, 0.0f);
            for (size_t blk = 0; blk < visible; blk++) {
                double total_score = 0.0;
                for (size_t h = 0; h < Hiq; h++) {
                    double dot = 0.0;
                    for (size_t c = 0; c < Di; c++) {
                        dot += static_cast<double>(row.query[(l * Hiq + h) * Di + c]) * keys[blk][c];
                    }
                    total_score += dot > 0.0 ? dot * row.weights[l * Hiq + h] : 0.0;
                }
                score[blk] = static_cast<float>(total_score);
            }
            auto sorted = score;
            std::sort(sorted.begin(), sorted.end(), std::greater<float>());
            const float kth = sorted[expected_count - 1];
            const float tol = 1e-2f * std::max(1.0f, std::fabs(kth));
            std::set<int32_t> seen;
            for (size_t i = 0; i < expected_count; i++) {
                const int32_t blk = sel[(b * q_len + l) * block_topk + i];
                ASSERT_GE(blk, 0) << "l=" << l << " i=" << i;
                ASSERT_LT(static_cast<size_t>(blk), visible) << "l=" << l << " selected a block that is not complete yet";
                ASSERT_TRUE(seen.insert(blk).second) << "l=" << l << " selected block " << blk << " twice";
                EXPECT_GE(score[blk], kth - tol) << "l=" << l << " block " << blk << " is not in the top-" << expected_count;
            }
        }
    }
}

}  // namespace

TEST(qsa_ops_gpu_test, dsa_paged_decode_completes_partial_block_on_remapped_page) {
    if (!qsa_ops_available()) {
        GTEST_SKIP() << "Intel subgroup extensions are not supported on this device";
    }
    auto& engine = get_test_engine();
    constexpr size_t D = 16, W = 2 * D, H = 4, r = 4, page = 16, spp = page / r, tokens = page + r;
    const std::vector<int32_t> pages{1, 0};
    auto raw_cache = make_f16(engine, {2, 1, page, W}, std::vector<float>(2 * page * W, -1.f));
    auto summaries = make_f16(engine, {2, 1, spp, D}, std::vector<float>(2 * spp * D, -1.f));
    std::vector<float> raw(tokens * W), ape(D * r);
    for (size_t c = 0; c < D; ++c) {
        ape[c * r + 1] = 0.5f;
        for (size_t p = 0; p < tokens; ++p) {
            // Opposite slopes on the two scored channels. Every input is exactly representable in f16.
            raw[p * W + c] = static_cast<float>(c == 1 ? tokens - p : p) / 8.f;
            raw[p * W + D + c] = static_cast<float>((p + c) % r) / 2.f;
        }
    }
    ov::op::internal::PagedQSAIndexer::Config cfg;
    cfg.key_block_size = r;
    cfg.block_topk = 2;
    cfg.indexer_head_dim = D;
    cfg.scale = 1.f;
    cfg.query_norm = false;
    cfg.query_rope = false;
    cfg.dsa_kpool = true;

    // Reuse the same device caches. Decode must read the last three prefill rows from physical page zero.
    for (const size_t past : {size_t{0}, tokens - 1}) {
        const size_t n = past ? 1 : tokens - 1;
        const auto q = I(n);
        std::vector<float> query(n * H * D), weights(n * H);
        for (size_t i = 0; i < n; ++i) {
            query[i * H * D] = query[(i * H + 1) * D + 1] = 1.f;
            weights[i * H] = past ? 2.f : 0.25f;
            weights[i * H + 1] = past ? 0.25f : 2.f;
        }
        topology topo;
        std::vector<input_info> args;
        std::vector<std::pair<primitive_id, memory::ptr>> bindings;
        const auto bind_input = [&](const primitive_id& id, const memory::ptr& mem) {
            topo.add(input_layout(id, mem->get_layout()));
            args.emplace_back(id);
            bindings.emplace_back(id, mem);
        };
        const auto empty = [&](const ov::PartialShape& shape) {
            return engine.allocate_memory(layout{shape, data_types::f16, format::bfyx});
        };
        bind_input("index_query", make_f16(engine, {q, H * D}, query));
        bind_input("raw_index_keys", make_f16(engine, {q, W}, std::vector<float>(raw.begin() + past * W, raw.begin() + (past + n) * W)));
        bind_input("rope_cos", empty({q, 0}));
        bind_input("rope_sin", empty({q, 0}));
        bind_input("q_norm", make_f16(engine, {D}, std::vector<float>(D, 1.f)));
        bind_input("k_norm", make_f16(engine, {D}, std::vector<float>(D, 1.f)));
        bind_input("past_lens", make_i32(engine, {1}, {static_cast<int32_t>(past)}));
        bind_input("subsequence_begins", make_i32(engine, {2}, {0, static_cast<int32_t>(n)}));
        bind_input("block_indices", make_i32(engine, {2}, pages));
        bind_input("block_indices_begins", make_i32(engine, {2}, {0, 2}));
        bind_input("raw_k_cache", raw_cache);
        bind_input("rope_cache", empty({2, spp, 0}));
        bind_input("block_index_keys_cache", summaries);
        bind_input("pool_ape", make_f16(engine, {D, r}, ape));
        bind_input("head_weights", make_f16(engine, {q, H}, weights));
        ASSERT_EQ(args.size(), PagedIn::COUNT_DSA);
        topo.add(paged_qsa_indexer("indexer", args, cfg));
        auto net = make_network(engine, topo, false);
        for (const auto& [id, mem] : bindings) {
            net->set_input_data(id, mem);
        }
        net->execute();
        net->get_stream().finish();
        const auto cached = read_f16(raw_cache);
        const auto pooled = read_f16(summaries);
        const auto indexer = net->get_primitive("indexer");
        const auto sel = read_i32(indexer->output_memory_ptr(0));
        const auto counts = read_i32(indexer->output_memory_ptr(1));
        ASSERT_GE(cached.size(), 2 * page * W);
        ASSERT_GE(pooled.size(), 2 * spp * D);
        ASSERT_GE(sel.size(), n * cfg.block_topk);
        ASSERT_GE(counts.size(), n);
        for (size_t p = 0; p < past + n; ++p) {
            const size_t slot = pages[p / page] * page + p % page;
            for (size_t c = 0; c < W; ++c) {
                ASSERT_EQ(cached[slot * W + c], raw[p * W + c]) << "token " << p << " channel " << c;
            }
        }
        for (size_t b = 0; b < (past + n) / r; ++b) {
            const auto row = raw.data() + b * r * W;
            const auto expected = dsa_pool({row, row + W, row + 2 * W, row + 3 * W}, ape, D, r);
            const size_t slot = pages[b / spp] * spp + b % spp;
            for (size_t c = 0; c < D; ++c) {
                EXPECT_NEAR(pooled[slot * D + c], expected[c], 0.003f) << "block " << b << " channel " << c;
            }
        }
        // Prefill favors the decreasing channel (earliest blocks), decode the increasing one (latest blocks).
        for (size_t i = 0; i < n; ++i) {
            const size_t visible = (past + i + 1) / r;
            const auto count = std::min(visible, cfg.block_topk);
            ASSERT_EQ(counts[i], static_cast<int32_t>(count));
            std::set<int32_t> expected;
            for (size_t j = 0; j < count; ++j) {
                expected.insert(static_cast<int32_t>(past ? visible - 1 - j : j));
            }
            const auto first = sel.begin() + i * cfg.block_topk;
            EXPECT_EQ(std::set<int32_t>(first, first + count), expected) << "token " << past + i;
        }
    }
}

// A decode step that completes a block from three staged rows and the new one, next to a row that only stages.
TEST(qsa_ops_gpu_test, dsa_dense_decode_pools_staged_and_new_rows) {
    run_dsa_dense_test(4, 16, 2, {11, 13}, 1);
}

// A prefill from an empty state: every block is pooled from new rows, the tail is staged.
TEST(qsa_ops_gpu_test, dsa_dense_prefill_matches_reference) {
    run_dsa_dense_test(4, 16, 2, {0}, 22);
}

// A continuation that keeps cached block keys, completes the staged block and stages a new tail; wide heads.
TEST(qsa_ops_gpu_test, dsa_dense_continuation_wide_heads_matches_reference) {
    run_dsa_dense_test(4, 128, 3, {9, 18}, 9);
}
