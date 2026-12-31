// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsv4.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cpu_memory.h"
#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "nodes/common/cpu_convert.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_compressor.hpp"
#include "openvino/op/dsv4_indexer.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "shape_inference/shape_inference_status.hpp"

namespace ov::intel_cpu::node {
namespace {

using ov::op::internal::DSV4IndexerConfig;
using Mode = DSV4IndexerConfig::CandidateMode;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();

// Rows of a tensor in its own precision.
struct Rows {
    uint8_t* data = nullptr;
    ov::element::Type type;
    size_t stride = 0;  // elements

    Rows() = default;
    Rows(const MemoryPtr& memory, size_t row_stride)
        : data(memory->getDataAs<uint8_t>()),
          type(memory->getDesc().getPrecision()),
          stride(row_stride) {}

    void load(size_t row, size_t offset, size_t n, float* dst) const {
        cpu_convert(data + (row * stride + offset) * type.size(), dst, type, ov::element::f32, n);
    }

    void store(size_t row, size_t offset, size_t n, const float* src) const {
        cpu_convert(src, data + (row * stride + offset) * type.size(), ov::element::f32, type, n);
    }
};

// Paging of one sequence: logical token position -> physical page and slot.
struct Pages {
    const int32_t* blocks = nullptr;
    size_t page = 1;  // tokens per page

    // Row of a cache with `per_page` rows per page that holds the token `position` (per_page = page / ratio).
    [[nodiscard]] size_t row(int64_t position, size_t per_page) const {
        const auto p = static_cast<size_t>(position);
        return static_cast<size_t>(blocks[p / page]) * per_page + (p % page) * per_page / page;
    }
};

struct Sequences {
    const int32_t* past = nullptr;
    const int32_t* begins = nullptr;
    const int32_t* blocks = nullptr;
    const int32_t* block_begins = nullptr;
    size_t count = 0;

    Sequences(const Node& node, size_t first) {
        const auto past_memory = node.getSrcMemoryAtPort(first);
        past = past_memory->getDataAs<const int32_t>();
        begins = node.getSrcMemoryAtPort(first + 1)->getDataAs<const int32_t>();
        blocks = node.getSrcMemoryAtPort(first + 2)->getDataAs<const int32_t>();
        block_begins = node.getSrcMemoryAtPort(first + 3)->getDataAs<const int32_t>();
        count = past_memory->getStaticDims()[0];
    }

    [[nodiscard]] Pages pages(size_t s, size_t page) const {
        return {blocks + block_begins[s], page};
    }
    [[nodiscard]] size_t tokens(size_t s) const {
        return static_cast<size_t>(begins[s + 1] - begins[s]);
    }
    [[nodiscard]] size_t total_tokens() const {
        return static_cast<size_t>(begins[count]);
    }
    [[nodiscard]] size_t of(size_t token) const {
        return static_cast<size_t>(std::upper_bound(begins, begins + count + 1, static_cast<int32_t>(token)) - begins -
                                   1);
    }
};

// Rows completed by the tokens of each sequence and the prefix offsets into the new rows.
std::vector<size_t> new_row_begins(const Sequences& seq, int64_t ratio) {
    std::vector<size_t> begins(seq.count + 1, 0);
    for (size_t s = 0; s < seq.count; ++s) {
        const int64_t past = seq.past[s];
        const int64_t total = past + static_cast<int64_t>(seq.tokens(s));
        begins[s + 1] = begins[s] + static_cast<size_t>(ratio > 0 ? total / ratio - past / ratio : 0);
    }
    return begins;
}

bool row_visible(int64_t row, int64_t ratio, int64_t position) {
    return (row + 1) * ratio - 1 <= position;
}

// Indices of the k largest finite scores, largest first, -1 padded.
void top_k(const std::vector<float>& scores, int64_t k, int32_t* out) {
    std::vector<int32_t> order;
    order.reserve(scores.size());
    for (size_t i = 0; i < scores.size(); ++i)
        if (scores[i] > neg_inf)
            order.push_back(static_cast<int32_t>(i));
    const size_t keep = std::min(order.size(), static_cast<size_t>(k));
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int32_t a, int32_t b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    });
    for (int64_t i = 0; i < k; ++i)
        out[i] = static_cast<size_t>(i) < keep ? order[i] : -1;
}

// Rows of the candidate blocks of one query in restrict mode; empty (every row) otherwise.
std::vector<bool> candidate_rows(const DSV4IndexerConfig& c, size_t rows, const int32_t* candidates_in) {
    std::vector<bool> keep;
    if (c.candidate_mode != Mode::restrict)
        return keep;
    keep.assign(rows, false);
    for (int64_t i = 0; i < c.candidate_top_k; ++i) {
        const int64_t block = candidates_in[i];
        if (block < 0)
            continue;
        for (int64_t r = block * c.candidate_block; r < (block + 1) * c.candidate_block; ++r)
            if (r < static_cast<int64_t>(rows))
                keep[r] = true;
    }
    return keep;
}

// Score of every visible kept row of one query; `row_key(c, dst)` loads the index key of row c.
template <typename RowKey>
std::vector<float> index_scores(const float* query,
                                const float* weights,
                                size_t heads,
                                size_t dim,
                                size_t rows,
                                int64_t ratio,
                                int64_t position,
                                const std::vector<bool>& keep,
                                const RowKey& row_key) {
    std::vector<float> score(rows, neg_inf);
    std::vector<float> key(dim);
    for (size_t c = 0; c < rows; ++c) {
        if (!row_visible(static_cast<int64_t>(c), ratio, position))
            break;
        if (!keep.empty() && !keep[c])
            continue;
        row_key(c, key.data());
        float s = 0.f;
        for (size_t h = 0; h < heads; ++h) {
            const float* q = query + h * dim;
            float dot = 0.f;
            for (size_t d = 0; d < dim; ++d)
                dot += q[d] * key[d];
            s += std::max(dot, 0.f) * weights[h];
        }
        score[c] = s;
    }
    return score;
}

void select_rows(const std::vector<float>& score,
                 const DSV4IndexerConfig& c,
                 int64_t position,
                 int32_t* candidates_out,
                 int32_t* selected) {
    if (c.candidate_mode == Mode::select) {
        const size_t rows = score.size();
        const auto bs = static_cast<size_t>(c.candidate_block);
        std::vector<float> block_score((rows + bs - 1) / bs, neg_inf);
        int64_t newest = -1;
        for (size_t r = 0; r < rows && row_visible(static_cast<int64_t>(r), c.ratio, position); ++r) {
            block_score[r / bs] = std::max(block_score[r / bs], score[r]);
            newest = static_cast<int64_t>(r / bs);
        }
        if (newest >= 0)
            block_score[newest] = std::numeric_limits<float>::infinity();
        top_k(block_score, c.candidate_top_k, candidates_out);
    }
    top_k(score, c.top_k, selected);
}

// Attention of one query [heads, dim] over gathered keys [n, dim]; the sink is part of the softmax denominator.
void attend_query(const float* query,
                  const std::vector<float>& keys,
                  size_t n,
                  size_t heads,
                  size_t dim,
                  const float* sinks,
                  float scale,
                  float* out) {
    std::vector<float> logits(n);
    for (size_t h = 0; h < heads; ++h) {
        const float* q = query + h * dim;
        float max_logit = sinks[h];
        for (size_t i = 0; i < n; ++i) {
            const float* k = keys.data() + i * dim;
            float dot = 0.f;
            for (size_t d = 0; d < dim; ++d)
                dot += q[d] * k[d];
            logits[i] = dot * scale;
            max_logit = std::max(max_logit, logits[i]);
        }
        float sum = std::exp(sinks[h] - max_logit);
        float* o = out + h * dim;
        std::fill(o, o + dim, 0.f);
        for (size_t i = 0; i < n; ++i) {
            const float w = std::exp(logits[i] - max_logit);
            sum += w;
            const float* k = keys.data() + i * dim;
            for (size_t d = 0; d < dim; ++d)
                o[d] += w * k[d];
        }
        for (size_t d = 0; d < dim; ++d)
            o[d] /= sum;
    }
}

// Compressed rows attended by the query at `position`: its visible selected rows, without duplicates.
std::vector<int32_t> attended_rows(const int32_t* selected, size_t k, size_t rows, int64_t ratio, int64_t position) {
    std::vector<int32_t> picks;
    if (ratio <= 0)
        return picks;
    for (size_t i = 0; i < k; ++i) {
        const auto c = selected[i];
        if (c >= 0 && static_cast<size_t>(c) < rows && row_visible(c, ratio, position))
            picks.push_back(c);
    }
    std::sort(picks.begin(), picks.end());
    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
    return picks;
}

class PagedCompressorShapeInfer : public ShapeInferEmptyPads {
public:
    explicit PagedCompressorShapeInfer(int64_t ratio) : m_ratio(ratio) {}

    Result infer(const std::vector<std::reference_wrapper<const VectorDims>>& input_shapes,
                 const std::unordered_map<size_t, MemoryPtr>& data_dependency) override {
        const auto* past = data_dependency.at(2)->getDataAs<const int32_t>();
        const auto* begins = data_dependency.at(3)->getDataAs<const int32_t>();
        const size_t count = input_shapes[2].get()[0];
        size_t rows = 0;
        for (size_t s = 0; s < count; ++s) {
            const int64_t total = past[s] + begins[s + 1] - begins[s];
            rows += static_cast<size_t>(total / m_ratio - past[s] / m_ratio);
        }
        return {{{rows, input_shapes[0].get()[1]}, {rows}}, ShapeInferStatus::success};
    }

    [[nodiscard]] port_mask_t get_port_mask() const override {
        return (1U << 2) | (1U << 3);
    }

private:
    int64_t m_ratio;
};

class DSV4ShapeInferFactory : public ShapeInferFactory {
public:
    explicit DSV4ShapeInferFactory(std::shared_ptr<ov::Node> op) : m_op(std::move(op)) {}

    [[nodiscard]] ShapeInferPtr makeShapeInfer() const override {
        if (const auto paged = ov::as_type_ptr<const ov::op::internal::PagedDSV4Compressor>(m_op))
            return std::make_shared<PagedCompressorShapeInfer>(paged->get_ratio());
        return NgraphShapeInferFactory(m_op).makeShapeInfer();
    }

private:
    std::shared_ptr<ov::Node> m_op;
};

Type type_of(const std::shared_ptr<const ov::Node>& op) {
    if (ov::is_type<ov::op::internal::DSV4Compressor>(op))
        return Type::DSV4Compressor;
    if (ov::is_type<ov::op::internal::PagedDSV4Compressor>(op))
        return Type::PagedDSV4Compressor;
    if (ov::is_type<ov::op::internal::DSV4Indexer>(op))
        return Type::DSV4Indexer;
    if (ov::is_type<ov::op::internal::PagedDSV4Indexer>(op))
        return Type::PagedDSV4Indexer;
    if (ov::is_type<ov::op::internal::DSV4Attention>(op))
        return Type::DSV4Attention;
    if (ov::is_type<ov::op::internal::PagedDSV4Attention>(op))
        return Type::PagedDSV4Attention;
    return Type::Unknown;
}

size_t last_dim(const MemoryPtr& memory) {
    const auto& dims = memory->getStaticDims();
    return dims.empty() ? 1 : dims.back();
}

// Rows per page of a paged cache [N_phys, 1, rows, width].
size_t page_rows(const MemoryPtr& memory) {
    const auto& dims = memory->getStaticDims();
    OPENVINO_ASSERT(dims.size() == 4 && dims[1] == 1, "DSV4: paged caches must be [blocks, 1, rows, width]");
    return dims[2];
}

}  // namespace

bool DSV4::is_cache_port(Type type, size_t port) {
    switch (type) {
    case Type::DSV4Indexer:
        return port == 2;
    case Type::DSV4Attention:
        return port == 2 || port == 3;
    case Type::PagedDSV4Compressor:
        return port == 6;
    case Type::PagedDSV4Indexer:
        return port == 6 || port == 7;
    case Type::PagedDSV4Attention:
        return port >= 6 && port <= 8;
    default:
        return false;
    }
}

DSV4::DSV4(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, DSV4ShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage))
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    using namespace ov::op::internal;
    switch (getType()) {
    case Type::DSV4Compressor:
        m_ratio = ov::as_type_ptr<const DSV4Compressor>(op)->get_ratio();
        break;
    case Type::PagedDSV4Compressor:
        m_ratio = ov::as_type_ptr<const PagedDSV4Compressor>(op)->get_ratio();
        break;
    case Type::DSV4Indexer:
        m_indexer = ov::as_type_ptr<const DSV4Indexer>(op)->get_config();
        break;
    case Type::PagedDSV4Indexer:
        m_indexer = ov::as_type_ptr<const PagedDSV4Indexer>(op)->get_config();
        break;
    case Type::DSV4Attention:
        m_attention = ov::as_type_ptr<const DSV4Attention>(op)->get_config();
        break;
    case Type::PagedDSV4Attention:
        m_attention = ov::as_type_ptr<const PagedDSV4Attention>(op)->get_config();
        break;
    default:
        break;
    }
}

bool DSV4::created() const {
    return any_of(getType(),
                  Type::DSV4Compressor,
                  Type::PagedDSV4Compressor,
                  Type::DSV4Indexer,
                  Type::PagedDSV4Indexer,
                  Type::DSV4Attention,
                  Type::PagedDSV4Attention);
}

bool DSV4::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    if (type_of(op) == Type::Unknown) {
        errorMessage = "Not a DeepSeek-V4 operation";
        return false;
    }
    return true;
}

void DSV4::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty())
        return;
    const auto type = getType();
    std::vector<PortConfigurator> inputs;
    for (size_t i = 0; i < getParentEdges().size(); ++i) {
        const auto original = getOriginalInputPrecisionAtPort(i);
        const auto precision = original == ov::element::i32 || is_cache_port(type, i) ? original : ov::element::f32;
        inputs.emplace_back(LayoutType::ncsp, precision, getInputShapeAtPort(i), false, -1);
    }
    std::vector<PortConfigurator> outputs;
    for (size_t i = 0; i < getOriginalOutputsNumber(); ++i) {
        const auto original = getOriginalOutputPrecisionAtPort(i);
        const bool keep = original == ov::element::i32 || (type == Type::DSV4Attention && i == 1);
        const auto precision = keep ? original : ov::element::f32;
        outputs.emplace_back(LayoutType::ncsp, precision, getOutputShapeAtPort(i), false, -1);
    }
    addSupportedPrimDesc(inputs, outputs, impl_desc_type::ref_any);
}

void DSV4::execute([[maybe_unused]] const dnnl::stream& strm) {
    switch (getType()) {
    case Type::DSV4Compressor:
        compress();
        break;
    case Type::PagedDSV4Compressor:
        paged_compress();
        break;
    case Type::DSV4Indexer:
        index();
        break;
    case Type::PagedDSV4Indexer:
        paged_index();
        break;
    case Type::DSV4Attention:
        attend();
        break;
    case Type::PagedDSV4Attention:
        paged_attend();
        break;
    default:
        CPU_NODE_THROW("unexpected type");
    }
}

// Softmax-weighted pooling of `ratio` rows of kv | score (row width 2 * width) into `out`.
static void pool(const std::vector<float>& block, size_t ratio, size_t width, float* out) {
    for (size_t d = 0; d < width; ++d) {
        float max_score = neg_inf;
        for (size_t i = 0; i < ratio; ++i)
            max_score = std::max(max_score, block[i * 2 * width + width + d]);
        float sum = 0.f, acc = 0.f;
        for (size_t i = 0; i < ratio; ++i) {
            const float w = std::exp(block[i * 2 * width + width + d] - max_score);
            sum += w;
            acc += w * block[i * 2 * width + d];
        }
        out[d] = acc / sum;
    }
}

void DSV4::compress() {
    const auto kv = getSrcMemoryAtPort(0);
    const auto& dims = kv->getStaticDims();
    const size_t batch = dims[0], tokens = dims[1], width = dims[2];
    const auto carry = getSrcMemoryAtPort(3);
    const size_t carried = carry->getStaticDims()[1];
    const auto* kv_p = kv->getDataAs<const float>();
    const auto* score_p = getSrcMemoryAtPort(1)->getDataAs<const float>();
    const auto* positions = getSrcMemoryAtPort(2)->getDataAs<const int32_t>();
    const auto* carry_p = carry->getDataAs<const float>();
    auto* rows = getDstDataAtPortAs<float>(0);
    auto* row_positions = getDstDataAtPortAs<int32_t>(1);
    auto* carry_out = getDstDataAtPortAs<float>(2);
    const auto r = static_cast<size_t>(m_ratio);
    const size_t total = carried + tokens, blocks = total / r, rest = total % r;
    for (size_t b = 0; b < batch; ++b) {
        const auto joined = [&](size_t i, float* dst) {
            if (i < carried) {
                std::memcpy(dst, carry_p + (b * carried + i) * 2 * width, 2 * width * sizeof(float));
            } else {
                const size_t t = b * tokens + i - carried;
                std::memcpy(dst, kv_p + t * width, width * sizeof(float));
                std::memcpy(dst + width, score_p + t * width, width * sizeof(float));
            }
        };
        std::vector<float> block(r * 2 * width);
        for (size_t c = 0; c < blocks; ++c) {
            for (size_t i = 0; i < r; ++i)
                joined(c * r + i, block.data() + i * 2 * width);
            pool(block, r, width, rows + (b * blocks + c) * width);
            row_positions[b * blocks + c] =
                (tokens ? positions[b * tokens] : 0) - static_cast<int32_t>(carried) + static_cast<int32_t>(c * r);
        }
        for (size_t i = 0; i < rest; ++i)
            joined(blocks * r + i, carry_out + (b * rest + i) * 2 * width);
    }
}

void DSV4::paged_compress() {
    const Sequences seq(*this, 2);
    const auto kv = getSrcMemoryAtPort(0);
    const size_t width = kv->getStaticDims()[1];
    const auto* kv_p = kv->getDataAs<const float>();
    const auto* score_p = getSrcMemoryAtPort(1)->getDataAs<const float>();
    const auto cache_memory = getSrcMemoryAtPort(6);
    const Rows cache(cache_memory, 2 * width);
    const size_t page = page_rows(cache_memory);
    auto* rows = getDstDataAtPortAs<float>(0);
    auto* row_positions = getDstDataAtPortAs<int32_t>(1);
    const auto begins = new_row_begins(seq, m_ratio);
    const auto r = static_cast<size_t>(m_ratio);
    context->getCpuParallel()->parallel_for(seq.count, [&](size_t s) {
        const auto pages = seq.pages(s, page);
        const int64_t past = seq.past[s];
        std::vector<float> joined(2 * width);
        for (size_t t = 0; t < seq.tokens(s); ++t) {
            const size_t i = seq.begins[s] + t;
            std::memcpy(joined.data(), kv_p + i * width, width * sizeof(float));
            std::memcpy(joined.data() + width, score_p + i * width, width * sizeof(float));
            cache.store(pages.row(past + static_cast<int64_t>(t), page), 0, 2 * width, joined.data());
        }
        std::vector<float> block(r * 2 * width);
        const auto first = static_cast<size_t>(past) / r;
        for (size_t c = first; c < first + (begins[s + 1] - begins[s]); ++c) {
            for (size_t i = 0; i < r; ++i)
                cache.load(pages.row(static_cast<int64_t>(c * r + i), page),
                           0,
                           2 * width,
                           block.data() + i * 2 * width);
            const size_t out = begins[s] + c - first;
            pool(block, r, width, rows + out * width);
            row_positions[out] = static_cast<int32_t>(c * r);
        }
    });
}

void DSV4::index() {
    const auto q = getSrcMemoryAtPort(0);
    const auto& q_dims = q->getStaticDims();
    const size_t batch = q_dims[0], tokens = q_dims[1], heads = q_dims[2], dim = q_dims[3];
    const auto comp_memory = getSrcMemoryAtPort(2);
    const auto& comp_dims = comp_memory->getStaticDims();
    const size_t rows = comp_dims[1];
    const Rows comp(comp_memory, comp_dims[2]);
    const auto* q_p = q->getDataAs<const float>();
    const auto* w_p = getSrcMemoryAtPort(1)->getDataAs<const float>();
    const auto* positions = getSrcMemoryAtPort(3)->getDataAs<const int32_t>();
    const auto& c = m_indexer;
    const int32_t* candidates_in =
        c.candidate_mode == Mode::restrict ? getSrcMemoryAtPort(4)->getDataAs<const int32_t>() : nullptr;
    auto* selected = getDstDataAtPortAs<int32_t>(0);
    int32_t* candidates_out = c.candidate_mode == Mode::select ? getDstDataAtPortAs<int32_t>(1) : nullptr;
    context->getCpuParallel()->parallel_for2d(batch, tokens, [&](size_t b, size_t t) {
        const size_t i = b * tokens + t;
        const auto keep = candidate_rows(c, rows, candidates_in ? candidates_in + i * c.candidate_top_k : nullptr);
        const auto score = index_scores(q_p + i * heads * dim,
                                        w_p + i * heads,
                                        heads,
                                        dim,
                                        rows,
                                        c.ratio,
                                        positions[i],
                                        keep,
                                        [&](size_t r, float* dst) {
                                            comp.load(b * rows + r, c.key_offset, dim, dst);
                                        });
        select_rows(score,
                    c,
                    positions[i],
                    candidates_out ? candidates_out + i * c.candidate_top_k : nullptr,
                    selected + i * c.top_k);
    });
}

void DSV4::paged_index() {
    const Sequences seq(*this, 2);
    const auto q = getSrcMemoryAtPort(0);
    const auto& q_dims = q->getStaticDims();
    const size_t heads = q_dims[1], dim = q_dims[2];
    const auto cache_memory = getSrcMemoryAtPort(6);
    const Rows cache(cache_memory, last_dim(cache_memory));
    const auto new_memory = getSrcMemoryAtPort(7);
    const Rows fresh(new_memory, last_dim(new_memory));
    const auto& c = m_indexer;
    const size_t per_page = page_rows(cache_memory), page = per_page * static_cast<size_t>(c.ratio);
    const auto* q_p = q->getDataAs<const float>();
    const auto* w_p = getSrcMemoryAtPort(1)->getDataAs<const float>();
    const int32_t* candidates_in =
        c.candidate_mode == Mode::restrict ? getSrcMemoryAtPort(8)->getDataAs<const int32_t>() : nullptr;
    auto* selected = getDstDataAtPortAs<int32_t>(0);
    int32_t* candidates_out = c.candidate_mode == Mode::select ? getDstDataAtPortAs<int32_t>(1) : nullptr;
    const auto begins = new_row_begins(seq, c.ratio);
    const bool has_new = new_memory->getStaticDims()[0] > 0;
    context->getCpuParallel()->parallel_for(seq.total_tokens(), [&](size_t i) {
        const size_t s = seq.of(i);
        const auto pages = seq.pages(s, page);
        const int64_t past = seq.past[s];
        // Without new rows, the rows of this call were already written by the attention of the source layer.
        const auto cached = has_new ? static_cast<size_t>(past / c.ratio) : std::numeric_limits<size_t>::max();
        const auto rows = static_cast<size_t>((past + static_cast<int64_t>(seq.tokens(s))) / c.ratio);
        const int64_t position = past + static_cast<int64_t>(i - seq.begins[s]);
        const auto keep = candidate_rows(c, rows, candidates_in ? candidates_in + i * c.candidate_top_k : nullptr);
        const auto score = index_scores(
            q_p + i * heads * dim,
            w_p + i * heads,
            heads,
            dim,
            rows,
            c.ratio,
            position,
            keep,
            [&](size_t r, float* dst) {
                if (r < cached)
                    cache.load(pages.row(static_cast<int64_t>(r) * c.ratio, per_page), c.key_offset, dim, dst);
                else
                    fresh.load(begins[s] + r - cached, c.key_offset, dim, dst);
            });
        select_rows(score,
                    c,
                    position,
                    candidates_out ? candidates_out + i * c.candidate_top_k : nullptr,
                    selected + i * c.top_k);
    });
}

void DSV4::attend() {
    const auto q = getSrcMemoryAtPort(0);
    const auto& q_dims = q->getStaticDims();
    const size_t batch = q_dims[0], tokens = q_dims[1], heads = q_dims[2], dim = q_dims[3];
    const auto raw_memory = getSrcMemoryAtPort(2);
    const size_t past = raw_memory->getStaticDims()[1];
    const Rows raw(raw_memory, dim);
    const auto raw_out_memory = getDstMemoryAtPort(1);
    const Rows raw_out(raw_out_memory, dim);
    const size_t total = past + tokens;
    const auto comp_memory = getSrcMemoryAtPort(3);
    const auto& comp_dims = comp_memory->getStaticDims();
    const size_t rows = comp_dims[1];
    const Rows comp(comp_memory, comp_dims[2]);
    const auto selected_memory = getSrcMemoryAtPort(4);
    const size_t k = selected_memory->getStaticDims()[2];
    const auto* selected = selected_memory->getDataAs<const int32_t>();
    const auto* kv_p = getSrcMemoryAtPort(1)->getDataAs<const float>();
    const auto* sinks = getSrcMemoryAtPort(5)->getDataAs<const float>();
    const auto* positions = getSrcMemoryAtPort(6)->getDataAs<const int32_t>();
    const auto* q_p = q->getDataAs<const float>();
    auto* out = getDstDataAtPortAs<float>(0);
    std::vector<float> row(dim);
    for (size_t b = 0; b < batch; ++b) {
        for (size_t j = 0; j < past; ++j) {
            raw.load(b * past + j, 0, dim, row.data());
            raw_out.store(b * total + j, 0, dim, row.data());
        }
        for (size_t t = 0; t < tokens; ++t)
            raw_out.store(b * total + past + t, 0, dim, kv_p + (b * tokens + t) * dim);
    }
    const auto& c = m_attention;
    context->getCpuParallel()->parallel_for2d(batch, tokens, [&](size_t b, size_t t) {
        const size_t i = b * tokens + t;
        const int64_t p = positions[i];
        const auto picks = attended_rows(selected + i * k, k, rows, c.ratio, p);
        const int64_t first = std::max<int64_t>(0, p - c.window + 1);
        const int64_t last = std::min<int64_t>(p, static_cast<int64_t>(total) - 1);
        const size_t n_raw = last >= first ? static_cast<size_t>(last - first + 1) : 0;
        std::vector<float> keys((n_raw + picks.size()) * dim);
        for (size_t j = 0; j < n_raw; ++j)
            raw_out.load(b * total + static_cast<size_t>(first) + j, 0, dim, keys.data() + j * dim);
        for (size_t j = 0; j < picks.size(); ++j)
            comp.load(b * rows + static_cast<size_t>(picks[j]), 0, dim, keys.data() + (n_raw + j) * dim);
        attend_query(q_p + i * heads * dim,
                     keys,
                     n_raw + picks.size(),
                     heads,
                     dim,
                     sinks,
                     c.scale,
                     out + i * heads * dim);
    });
}

void DSV4::paged_attend() {
    const Sequences seq(*this, 2);
    const auto q = getSrcMemoryAtPort(0);
    const auto& q_dims = q->getStaticDims();
    const size_t heads = q_dims[1], dim = q_dims[2];
    const auto raw_memory = getSrcMemoryAtPort(6);
    const Rows raw(raw_memory, dim);
    const size_t page = page_rows(raw_memory);
    const auto& c = m_attention;
    const auto comp_memory = getSrcMemoryAtPort(7);
    const bool compressed = c.ratio > 0;
    const Rows comp = compressed ? Rows(comp_memory, last_dim(comp_memory)) : Rows();
    const size_t per_page = compressed ? page_rows(comp_memory) : 0;
    const auto new_memory = getSrcMemoryAtPort(8);
    const Rows fresh(new_memory, last_dim(new_memory));
    const size_t new_width = last_dim(new_memory);
    const auto selected_memory = getSrcMemoryAtPort(9);
    const size_t k = selected_memory->getStaticDims()[1];
    const auto* selected = selected_memory->getDataAs<const int32_t>();
    const auto* kv_p = getSrcMemoryAtPort(1)->getDataAs<const float>();
    const auto* sinks = getSrcMemoryAtPort(10)->getDataAs<const float>();
    const auto* q_p = q->getDataAs<const float>();
    auto* out = getDstDataAtPortAs<float>(0);
    const auto begins = new_row_begins(seq, c.ratio);
    const bool has_new = compressed && new_memory->getStaticDims()[0] > 0;

    // The cache holds every key of the call before it is read.
    context->getCpuParallel()->parallel_for(seq.count, [&](size_t s) {
        const auto pages = seq.pages(s, page);
        for (size_t t = 0; t < seq.tokens(s); ++t)
            raw.store(pages.row(seq.past[s] + static_cast<int64_t>(t), page), 0, dim, kv_p + (seq.begins[s] + t) * dim);
        if (has_new) {
            const auto first = static_cast<size_t>(seq.past[s] / c.ratio);
            std::vector<float> row(new_width);
            for (size_t r = begins[s]; r < begins[s + 1]; ++r) {
                fresh.load(r, 0, new_width, row.data());
                comp.store(pages.row(static_cast<int64_t>((first + r - begins[s]) * c.ratio), per_page),
                           0,
                           new_width,
                           row.data());
            }
        }
    });

    context->getCpuParallel()->parallel_for(seq.total_tokens(), [&](size_t i) {
        const size_t s = seq.of(i);
        const auto pages = seq.pages(s, page);
        const int64_t past = seq.past[s];
        const size_t rows =
            compressed ? static_cast<size_t>((past + static_cast<int64_t>(seq.tokens(s))) / c.ratio) : 0;
        const int64_t p = past + static_cast<int64_t>(i - seq.begins[s]);
        const auto picks = attended_rows(selected + i * k, k, rows, c.ratio, p);
        const int64_t first = std::max<int64_t>(0, p - c.window + 1);
        const auto n_raw = static_cast<size_t>(p - first + 1);
        std::vector<float> keys((n_raw + picks.size()) * dim);
        for (size_t j = 0; j < n_raw; ++j)
            raw.load(pages.row(first + static_cast<int64_t>(j), page), 0, dim, keys.data() + j * dim);
        for (size_t j = 0; j < picks.size(); ++j)
            comp.load(pages.row(static_cast<int64_t>(picks[j]) * c.ratio, per_page),
                      0,
                      dim,
                      keys.data() + (n_raw + j) * dim);
        attend_query(q_p + i * heads * dim,
                     keys,
                     n_raw + picks.size(),
                     heads,
                     dim,
                     sinks,
                     c.scale,
                     out + i * heads * dim);
    });
}

}  // namespace ov::intel_cpu::node
