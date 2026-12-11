// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "cache_controller.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

#include "openvino/core/except.hpp"
#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"

namespace ov {
namespace mp {

namespace {

/// Dimension of a KEY_VALUE cache tensor that counts the KV heads, by the collective contract.
constexpr size_t kHeadsAxis = 1;

const char* cache_kind_name(ov::CacheKind kind) {
    switch (kind) {
    case ov::CacheKind::KEY_VALUE:
        return "KEY_VALUE";
    case ov::CacheKind::LINEAR_ATTENTION_STATE:
        return "LINEAR_ATTENTION_STATE";
    }
    return "UNKNOWN";
}

bool is_supported_kind(ov::CacheKind kind) {
    return kind == ov::CacheKind::KEY_VALUE || kind == ov::CacheKind::LINEAR_ATTENTION_STATE;
}

size_t bytes_of(const ov::element::Type& type, size_t elements) {
    return (elements * type.bitwidth() + 7) / 8;
}

/// Elements of one block: every dimension but the block count.
size_t block_elements(const ov::Shape& shape) {
    return ov::shape_size(shape.begin() + 1, shape.end());
}

ov::Output<const ov::Node> input_named(const ov::ICompiledModel& compiled, const std::string& name) {
    for (const auto& port : compiled.inputs()) {
        if (port.get_names().count(name) != 0)
            return port;
    }
    OPENVINO_THROW("[MP] The rank model reports the cache tensor '", name, "', which is none of its inputs");
}

/// Cache tensors live in device memory, and a device-to-device copy only works through the owning plugin's own
/// tensor type, so regions are expressed as byte offsets into the tensor.
ov::IRemoteTensor& as_remote(const ov::SoPtr<ov::ITensor>& tensor) {
    auto remote = std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor._ptr);
    OPENVINO_ASSERT(remote, "[MP] The plugin-managed cache is expected to live in device memory");
    return *remote;
}

ov::Shape with_blocks(ov::Shape shape, size_t blocks) {
    shape[0] = blocks;
    return shape;
}

}  // namespace

std::shared_ptr<CacheController> CacheController::create(const std::vector<ov::SoPtr<ov::ICompiledModel>>& rank_compiled,
                                                         const std::vector<std::string>& device_names,
                                                         std::shared_ptr<const ov::ICore> core,
                                                         size_t kv_replicas) {
    OPENVINO_ASSERT(!rank_compiled.empty(), "[MP] CacheController requires at least one rank compiled model");
    OPENVINO_ASSERT(rank_compiled.size() == device_names.size(),
                    "[MP] CacheController received ", rank_compiled.size(), " rank models against ",
                    device_names.size(), " device names");
    OPENVINO_ASSERT(kv_replicas > 0, "[MP] CacheController requires kv_replicas > 0");

    auto controller = std::shared_ptr<CacheController>(new CacheController());
    controller->m_core = std::move(core);

    // What every rank's device reports about the caches it reads; the layout is its business.
    std::vector<std::vector<ov::CacheGroupInfo>> all_rank_groups;
    all_rank_groups.reserve(rank_compiled.size());
    for (size_t r = 0; r < rank_compiled.size(); ++r) {
        auto groups =
            rank_compiled[r]->get_property(ov::mp::internal::cache_groups.name()).as<std::vector<ov::CacheGroupInfo>>();
        OPENVINO_ASSERT(r == 0 || groups.size() == all_rank_groups.front().size(),
                        "[MP] Rank models disagree on the number of plugin-managed cache groups: rank 0 reports ",
                        all_rank_groups.front().size(), ", ", device_names.at(r), " reports ", groups.size());
        all_rank_groups.push_back(std::move(groups));
    }

    const size_t num_groups = all_rank_groups.front().size();
    if (num_groups == 0) {
        return nullptr;
    }

    controller->m_ranks.reserve(rank_compiled.size());
    for (size_t r = 0; r < rank_compiled.size(); ++r) {
        RankDevice rank;
        rank.device = device_names.at(r);
        rank.context = rank_compiled[r]->get_context();
        // The device plugin's library, which ov::CompiledModel::get_context() would attach.
        if (!rank.context._so)
            rank.context._so = rank_compiled[r]._so;
        controller->m_ranks.push_back(std::move(rank));
    }

    std::unordered_set<std::string> seen_port_names;
    controller->m_groups.reserve(num_groups);

    for (size_t g = 0; g < num_groups; ++g) {
        const auto& first_group = all_rank_groups.front()[g];
        OPENVINO_ASSERT(is_supported_kind(first_group.kind),
                        "[MP] Unsupported plugin-managed cache group kind in group ", g);
        OPENVINO_ASSERT(first_group.block_size > 0,
                        "[MP] Plugin-managed cache group ", g, " (", cache_kind_name(first_group.kind),
                        ") must report block_size > 0");
        if (first_group.kind == ov::CacheKind::LINEAR_ATTENTION_STATE) {
            OPENVINO_ASSERT(first_group.block_size == 1,
                            "[MP] LINEAR_ATTENTION_STATE cache group ", g, " must have block_size == 1, got ",
                            first_group.block_size);
        }
        OPENVINO_ASSERT(!first_group.tensors.empty(),
                        "[MP] Plugin-managed cache group ", g, " (", cache_kind_name(first_group.kind),
                        ") reports no tensors");

        Group group;
        group.ranks.reserve(rank_compiled.size());

        for (size_t r = 0; r < rank_compiled.size(); ++r) {
            const auto& rank_group = all_rank_groups[r][g];
            OPENVINO_ASSERT(rank_group.kind == first_group.kind,
                            "[MP] Ranks disagree on cache group ", g, " kind: rank 0 reports ",
                            cache_kind_name(first_group.kind), ", ", device_names.at(r), " reports ",
                            cache_kind_name(rank_group.kind));
            OPENVINO_ASSERT(rank_group.block_size == first_group.block_size &&
                                rank_group.tensors.size() == first_group.tensors.size(),
                            "[MP] Ranks disagree on cache group ", g, " (", cache_kind_name(first_group.kind),
                            ") layout");
            if (first_group.kind == ov::CacheKind::LINEAR_ATTENTION_STATE) {
                OPENVINO_ASSERT(rank_group.block_size_in_bytes == first_group.block_size_in_bytes,
                                "[MP] Ranks disagree on LINEAR_ATTENTION_STATE cache group ", g,
                                " block_size_in_bytes");
            }

            RankGroup rg;
            rg.ports.reserve(rank_group.tensors.size());
            rg.precisions.reserve(rank_group.tensors.size());
            rg.shapes.reserve(rank_group.tensors.size());

            for (size_t i = 0; i < rank_group.tensors.size(); ++i) {
                const auto& tensor = rank_group.tensors[i];
                const auto& first = first_group.tensors[i];
                OPENVINO_ASSERT(tensor.name == first.name && tensor.element_type == first.element_type &&
                                    tensor.layer == first.layer,
                                "[MP] Ranks disagree on cache group ", g, " tensor ", i, " ('", first.name, "')");
                const auto& pshape = tensor.shape;
                OPENVINO_ASSERT(tensor.element_type.is_static() && pshape.rank().is_static() && pshape.size() >= 2,
                                "[MP] Cache tensor '", tensor.name, "' is reported as ", tensor.element_type, " ",
                                pshape, "; a cache tensor must be [blocks, ...] of a settled precision");
                ov::Shape shape(pshape.size(), 0);
                for (size_t d = 1; d < shape.size(); ++d) {
                    OPENVINO_ASSERT(pshape[d].is_static() && pshape[d].get_length() > 0,
                                    "[MP] Cache tensor '", tensor.name, "' has shape ", pshape,
                                    "; every dimension except the block count must be static and positive");
                    shape[d] = static_cast<size_t>(pshape[d].get_length());
                }

                if (r > 0) {
                    const auto& ref_shape = group.ranks.front().shapes[i];
                    OPENVINO_ASSERT(shape.size() == ref_shape.size(),
                                    "[MP] Ranks disagree on rank of cache tensor '", tensor.name, "'");
                    if (first_group.kind == ov::CacheKind::LINEAR_ATTENTION_STATE) {
                        OPENVINO_ASSERT(shape == ref_shape,
                                        "[MP] Ranks disagree on replicated LINEAR_ATTENTION_STATE tensor '",
                                        tensor.name, "' shape");
                    } else {
                        for (size_t d = 1; d < shape.size(); ++d) {
                            if (d == kHeadsAxis)
                                continue;
                            OPENVINO_ASSERT(shape[d] == ref_shape[d],
                                            "[MP] Ranks disagree on non-head dimensions of KEY_VALUE tensor '",
                                            tensor.name, "'");
                        }
                    }
                }

                const auto bytes = bytes_of(tensor.element_type, block_elements(shape));
                OPENVINO_ASSERT(bytes > 0, "[MP] Cache tensor '", tensor.name, "' has zero block size in bytes");
                rg.ports.push_back(input_named(*rank_compiled[r], tensor.name));
                rg.precisions.push_back(tensor.element_type);
                rg.shapes.push_back(shape);
                rg.block_bytes += bytes;
                rg.max_tensor_block_bytes = std::max(rg.max_tensor_block_bytes, bytes);
            }
            group.ranks.push_back(std::move(rg));
        }

        // Build model-level CacheGroupInfo.
        const auto& first_rank = group.ranks.front();
        group.info.kind = first_group.kind;
        group.info.block_size = first_group.block_size;
        group.info.block_size_in_bytes = 0;
        group.info.tensors.reserve(first_rank.ports.size());

        if (first_group.kind == ov::CacheKind::KEY_VALUE) {
            // Every rank's KV heads, each shared head counted once.
            for (size_t i = 0; i < first_rank.ports.size(); ++i) {
                size_t heads = 0;
                for (const auto& rank : group.ranks) {
                    heads += rank.shapes[i][kHeadsAxis];
                }
                OPENVINO_ASSERT(heads > 0 && heads % kv_replicas == 0,
                                "[MP] KEY_VALUE cache tensor '", first_group.tensors[i].name, "' total heads (", heads,
                                ") is not divisible by kv_replicas (", kv_replicas, ")");
                const auto& shape = first_rank.shapes[i];
                const size_t model_heads = heads / kv_replicas;
                ov::CacheTensorInfo tensor = first_group.tensors[i];
                tensor.shape[0] = ov::Dimension::dynamic();
                tensor.shape[kHeadsAxis] = static_cast<int64_t>(model_heads);
                group.info.block_size_in_bytes +=
                    bytes_of(tensor.element_type, model_heads * block_elements(shape) / shape[kHeadsAxis]);
                group.info.tensors.push_back(std::move(tensor));
            }
        } else {
            // Replicated LINEAR_ATTENTION_STATE: model-level shape and block bytes match every rank identically.
            for (size_t i = 0; i < first_rank.ports.size(); ++i) {
                ov::CacheTensorInfo tensor = first_group.tensors[i];
                tensor.shape[0] = ov::Dimension::dynamic();
                group.info.block_size_in_bytes += bytes_of(tensor.element_type, block_elements(first_rank.shapes[i]));
                group.info.tensors.push_back(std::move(tensor));
            }
            OPENVINO_ASSERT(first_group.block_size_in_bytes == 0 ||
                                first_group.block_size_in_bytes == group.info.block_size_in_bytes,
                            "[MP] LINEAR_ATTENTION_STATE cache group ", g, " reported block_size_in_bytes (",
                            first_group.block_size_in_bytes, ") does not match computed tensor block bytes (",
                            group.info.block_size_in_bytes, ")");
        }

        for (size_t i = 0; i < first_rank.ports.size(); ++i) {
            const auto& name = first_group.tensors[i].name;
            OPENVINO_ASSERT(seen_port_names.insert(name).second,
                            "[MP] Cache tensor '", name, "' appears in more than one cache group");
            controller->m_ports.push_back(first_rank.ports[i]);
        }

        controller->m_groups.push_back(std::move(group));
    }

    return controller;
}

void CacheController::check_group(size_t group) const {
    OPENVINO_ASSERT(group < m_groups.size(),
                    "[MP] The model has ", m_groups.size(), " plugin-managed cache group(s), not group ", group);
}

std::vector<ov::CacheGroupInfo> CacheController::get_groups() const {
    std::vector<ov::CacheGroupInfo> groups;
    groups.reserve(m_groups.size());
    for (const auto& group : m_groups) {
        groups.push_back(group.info);
    }
    return groups;
}

size_t CacheController::get_available_memory() const {
    // Unaccounted memory (kernels, pools) is kept out the way the application did on one device.
    constexpr double used_memory_threshold = 1.1;

    // Single KEY_VALUE group: cluster-scaled capacity so every rank fits the same block count.
    if (m_groups.size() == 1 && m_groups.front().info.kind == ov::CacheKind::KEY_VALUE) {
        const auto& kv = m_groups.front();
        size_t blocks = std::numeric_limits<size_t>::max();
        for (size_t r = 0; r < m_ranks.size(); ++r) {
            const auto memory = m_core->get_property(m_ranks[r].device, ov::mp::internal::device_memory.name(), {})
                                    .as<ov::mp::internal::DeviceMemory>();
            const auto used = static_cast<uint64_t>(static_cast<double>(memory.used) * used_memory_threshold);
            const uint64_t free = memory.total > used ? memory.total - used : 0;
            blocks = std::min<size_t>(blocks, free / kv.ranks[r].block_bytes);
            blocks = std::min<size_t>(blocks, memory.max_allocation / kv.ranks[r].max_tensor_block_bytes);
        }
        const size_t model_block_bytes = kv.info.block_size_in_bytes;
        if (model_block_bytes > 0 && blocks > std::numeric_limits<size_t>::max() / model_block_bytes)
            return std::numeric_limits<size_t>::max();
        return blocks * model_block_bytes;
    }

    // Hybrid cache or LINEAR_ATTENTION_STATE present (ADR 0003):
    // Keep model-level block_size_in_bytes for every group and return min_r(free_r) across ranks,
    // bounded per group by each rank's single-tensor max_allocation ceiling in model-level bytes.
    // Because rank_kv_bytes <= model_kv_bytes and rank_la_bytes == model_la_bytes, any allocation
    // satisfying sum_g(num_g * model_block_bytes_g) <= available fits safely on every rank.
    uint64_t available = std::numeric_limits<uint64_t>::max();
    for (size_t r = 0; r < m_ranks.size(); ++r) {
        const auto memory = m_core->get_property(m_ranks[r].device, ov::mp::internal::device_memory.name(), {})
                                .as<ov::mp::internal::DeviceMemory>();
        const auto used = static_cast<uint64_t>(static_cast<double>(memory.used) * used_memory_threshold);
        uint64_t rank_available = memory.total > used ? memory.total - used : 0;
        for (const auto& group : m_groups) {
            const auto& rank = group.ranks[r];
            const uint64_t max_blocks = memory.max_allocation / rank.max_tensor_block_bytes;
            const uint64_t model_block_bytes = group.info.block_size_in_bytes;
            const uint64_t max_group_bytes =
                max_blocks > std::numeric_limits<uint64_t>::max() / model_block_bytes
                    ? std::numeric_limits<uint64_t>::max()
                    : max_blocks * model_block_bytes;
            rank_available = std::min(rank_available, max_group_bytes);
        }
        available = std::min(available, rank_available);
    }
    return static_cast<size_t>(std::min<uint64_t>(available, std::numeric_limits<size_t>::max()));
}

size_t CacheController::get_num_allocated_blocks(size_t group) const {
    check_group(group);
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_groups[group].num_blocks;
}

void CacheController::check_allocated() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    for (size_t g = 0; g < m_groups.size(); ++g) {
        OPENVINO_ASSERT(m_groups[g].num_blocks > 0,
                        "[MP] Plugin-managed cache group ", g, " (", cache_kind_name(m_groups[g].info.kind),
                        ") has not been allocated. Allocate all cache groups through the compiled model's "
                        "ov::plugin_managed_cache before inferring.");
    }
}

void CacheController::zero(const ov::SoPtr<ov::ITensor>& tensor, size_t first_block, size_t num_blocks) const {
    constexpr size_t kMaxChunkBytes = 64u << 20;
    const size_t block_bytes = tensor->get_strides().front();
    const size_t chunk = std::max<size_t>(1, std::min(num_blocks, kMaxChunkBytes / block_bytes));
    const auto zeros = ov::make_tensor(tensor->get_element_type(), with_blocks(tensor->get_shape(), chunk));
    std::memset(zeros->data(), 0, zeros->get_byte_size());
    auto& remote = as_remote(tensor);
    for (size_t block = first_block; block < first_block + num_blocks; block += chunk) {
        const size_t count = std::min(chunk, first_block + num_blocks - block);
        remote.copy_from(zeros, 0, block * block_bytes, with_blocks(tensor->get_shape(), count));
    }
}

CacheController::RankTensors CacheController::build(const Group& group,
                                                    size_t num_blocks,
                                                    size_t keep,
                                                    bool zero_new) const {
    RankTensors tensors(m_ranks.size());
    for (size_t r = 0; r < m_ranks.size(); ++r) {
        const auto& rank = group.ranks[r];
        const auto& context = m_ranks[r].context;
        tensors[r].reserve(rank.ports.size());
        for (size_t i = 0; i < rank.ports.size(); ++i) {
            auto created = context->create_tensor(rank.precisions[i], with_blocks(rank.shapes[i], num_blocks), {});
            ov::SoPtr<ov::ITensor> tensor(created._ptr, created._so);
            if (keep > 0) {
                // Blocks are the outermost dimension: the kept blocks are a prefix of both tensors.
                as_remote(group.tensors[r][i]).copy_to(tensor._ptr, 0, 0, with_blocks(rank.shapes[i], keep));
            }
            if (zero_new && num_blocks > keep)
                zero(tensor, keep, num_blocks - keep);
            tensors[r].push_back(std::move(tensor));
        }
    }
    return tensors;
}

CacheController::RankTensors CacheController::placeholders(const Group& group) const {
    RankTensors tensors(m_ranks.size());
    for (size_t r = 0; r < m_ranks.size(); ++r) {
        const auto& rank = group.ranks[r];
        tensors[r].reserve(rank.ports.size());
        for (size_t i = 0; i < rank.ports.size(); ++i)
            tensors[r].push_back(ov::make_tensor(rank.precisions[i], rank.shapes[i]));
    }
    return tensors;
}

void CacheController::bind(const Group& group,
                           const std::vector<std::weak_ptr<ov::IAsyncInferRequest>>& request,
                           const RankTensors& tensors) const {
    for (size_t r = 0; r < m_ranks.size(); ++r) {
        const auto rank_request = request[r].lock();
        if (!rank_request)
            continue;
        const auto& rank = group.ranks[r];
        for (size_t i = 0; i < rank.ports.size(); ++i)
            rank_request->set_tensor(rank.ports[i], tensors[r][i]);
    }
}

void CacheController::bind_all(const Group& group, const RankTensors& tensors) {
    for (const auto& [id, request] : m_requests)
        bind(group, request, tensors);
}

void CacheController::allocate(size_t group, size_t num_blocks, bool zero_initialize) {
    check_group(group);
    OPENVINO_ASSERT(num_blocks > 0, "[MP] A cache of 0 blocks cannot be allocated; deallocate() frees the cache");
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& state = m_groups[group];
    OPENVINO_ASSERT(state.num_blocks == 0, "[MP] Cache group ", group, " is already allocated (", state.num_blocks,
                    " blocks); use reallocate()");
    auto tensors = build(state, num_blocks, 0, zero_initialize);
    try {
        bind_all(state, tensors);
    } catch (...) {
        bind_all(state, placeholders(state));
        throw;
    }
    state.tensors = std::move(tensors);
    state.num_blocks = num_blocks;
}

void CacheController::reallocate(size_t group, size_t num_blocks, bool zero_initialize_new_blocks) {
    check_group(group);
    OPENVINO_ASSERT(num_blocks > 0, "[MP] A cache of 0 blocks cannot be allocated; deallocate() frees the cache");
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& state = m_groups[group];
    OPENVINO_ASSERT(state.num_blocks > 0, "[MP] Cache group ", group, " is not allocated; use allocate()");
    // The complete new cache next to the old one: a failure leaves the old cache, its binding and size as they were.
    auto tensors = build(state, num_blocks, std::min(state.num_blocks, num_blocks), zero_initialize_new_blocks);
    try {
        bind_all(state, tensors);
    } catch (...) {
        bind_all(state, state.tensors);
        throw;
    }
    state.tensors = std::move(tensors);
    state.num_blocks = num_blocks;
}

void CacheController::deallocate(size_t group) {
    check_group(group);
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& state = m_groups[group];
    if (state.num_blocks == 0)
        return;
    // The rank requests hold the cache tensors too; the memory is freed only once they let go.
    bind_all(state, placeholders(state));
    state.tensors.clear();
    state.num_blocks = 0;
}

void CacheController::copy_blocks(size_t group, const std::map<size_t, std::list<size_t>>& block_copy_map) {
    check_group(group);
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& state = m_groups[group];
    if (block_copy_map.empty())
        return;
    OPENVINO_ASSERT(state.num_blocks > 0, "[MP] copy_blocks before cache group ", group, " was allocated");
    for (const auto& [source, destinations] : block_copy_map) {
        OPENVINO_ASSERT(source < state.num_blocks,
                        "[MP] copy_blocks source block ", source, " is outside the ", state.num_blocks,
                        " allocated blocks in cache group ", group);
        for (const auto destination : destinations)
            OPENVINO_ASSERT(destination < state.num_blocks,
                            "[MP] copy_blocks destination block ", destination, " is outside the ", state.num_blocks,
                            " allocated blocks in cache group ", group);
    }
    for (const auto& rank_tensors : state.tensors) {
        for (const auto& tensor : rank_tensors) {
            const size_t block_bytes = tensor->get_strides().front();
            const auto block_shape = with_blocks(tensor->get_shape(), 1);
            auto& remote = as_remote(tensor);
            for (const auto& [source, destinations] : block_copy_map) {
                for (const auto destination : destinations)
                    remote.copy_to(tensor._ptr, source * block_bytes, destination * block_bytes, block_shape);
            }
        }
    }
}

void CacheController::zero_blocks(size_t group, const std::set<size_t>& block_indices) {
    check_group(group);
    std::lock_guard<std::mutex> lock(m_mutex);
    auto& state = m_groups[group];
    if (block_indices.empty())
        return;
    OPENVINO_ASSERT(state.num_blocks > 0, "[MP] zero_blocks before cache group ", group, " was allocated");
    OPENVINO_ASSERT(*block_indices.rbegin() < state.num_blocks,
                    "[MP] zero_blocks block ", *block_indices.rbegin(), " is outside the ", state.num_blocks,
                    " allocated blocks in cache group ", group);
    for (const auto& rank_tensors : state.tensors) {
        for (const auto& tensor : rank_tensors) {
            // Runs of consecutive blocks in one copy each.
            for (auto it = block_indices.begin(); it != block_indices.end();) {
                const size_t first = *it;
                size_t count = 1;
                while (++it != block_indices.end() && *it == first + count)
                    ++count;
                zero(tensor, first, count);
            }
        }
    }
}

uint64_t CacheController::register_request(const std::vector<ov::SoPtr<ov::IAsyncInferRequest>>& rank_requests) {
    std::vector<std::weak_ptr<ov::IAsyncInferRequest>> request;
    request.reserve(rank_requests.size());
    for (const auto& rank_request : rank_requests)
        request.push_back(rank_request._ptr);
    std::lock_guard<std::mutex> lock(m_mutex);
    for (const auto& group : m_groups) {
        if (group.num_blocks > 0)
            bind(group, request, group.tensors);
    }
    const auto id = m_next_request++;
    m_requests.emplace(id, std::move(request));
    return id;
}

void CacheController::unregister_request(uint64_t id) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_requests.erase(id);
}

}  // namespace mp
}  // namespace ov
