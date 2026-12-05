// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <fstream>
#include <iostream>
#include <mutex>
#include <vector>

#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"

#include <list>
#include <string>
#include <utility>
#include <set>
#include <stdexcept>


#ifdef GPU_DEBUG_CONFIG
#define MEM_USER(uid, nid, pid, cnt) uid, nid, pid, cnt
#else
#define MEM_USER(uid, nid, pid, cnt) uid, nid, pid
#endif
namespace cldnn {
memory_record::memory_record(memory_set users,
                             std::shared_ptr<memory>& memory,
                             uint32_t net_id,
                             allocation_type type)
    : _users(users), _memory(memory), _network_id(net_id), _type(type) {}

memory::ptr memory_pool::alloc_memory(const layout& layout, allocation_type type, bool reset) {
    return _engine->allocate_memory(layout, type, reset);
}

memory_pool::~memory_pool() = default;

namespace {
// Release form of the UIA-4 assertions: print once per process and kind.
[[maybe_unused]] void uia_report_once(std::once_flag& flag, const char* what) {
    std::call_once(flag, [what]() {
        std::cerr << "[GPU] UIA-4 pool invariant violated (counted, safe direction taken): " << what << std::endl;
    });
}
}  // namespace

bool memory_pool::has_conflict(const memory_set& mem_cand,
                               const memory_restricter<uint32_t>& restrictions,
                               size_t req_uid,
                               const pool_request* req,
                               bool* mixed) {
    for (const auto& mem_usr : mem_cand) {
        if (restrictions.contains(static_cast<uint32_t>(mem_usr._unique_id))) {
            return true;
        }
        if (req == nullptr) {
            // A1b: a legacy request never shares a block with a user placed by an interval request (that user's lifetime is only known to the interval
            // logic): fail closed, like an invalid interval.
            if (mem_usr._unified) {
                if (mixed != nullptr) {
                    *mixed = true;
                }
                return true;
            }
            continue;
        }
        // UIA-4: same node (several ports / internal buffers) never shares a block, and neither do two tensors of the same storage class whose root is a
        // pool user (class_root is only set then, see storage_graph::make_output_request). Classes with a non-pool root (constant/data, persistent,
        // shape_of) are interval-ineligible and stay covered by the retained oooq restriction entries (fallback_boundary leaf filter, S1' extraction,
        // Debug check verify_fallback_boundary_superset), not by this test. Re-audit if those entries stop being produced.
        if (mem_usr._unique_id == req_uid) {
            return true;
        }
        if (req->class_root.valid() && mem_usr._class_root == req->class_root) {
            return true;
        }
        // an invalid interval of either side is [0, inf): conflicts with everything (fail closed). A user that was not inserted by a unified
        // request carries no interval at all.
        if (!mem_usr._unified || !mem_usr._interval.valid || !req->interval.valid) {
            return true;
        }
        if (req->interval.overlaps(mem_usr._interval)) {
            return true;
        }
    }
    return false;
}

bool memory_pool::check_conflict(const memory_set& users,
                                 const memory_restricter<uint32_t>& restrictions,
                                 size_t req_uid,
                                 const pool_request* req,
                                 bool& mixed_seen) {
    bool mixed = false;
    const bool conflict = has_conflict(users, restrictions, req_uid, req, &mixed);
    if (mixed && !mixed_seen) {
        mixed_seen = true;
#ifndef NDEBUG
        OPENVINO_THROW("[GPU] UIA-4 A1b: a request without interval information met a block that holds a unified (interval) user; a network must not mix both kinds");
#else
        static std::once_flag flag;
        ++_uia_diag.legacy_request_on_unified_block;
        uia_report_once(flag, "A1b legacy request on a unified block");
#endif
    }
    return conflict;
}

namespace {
memory_user make_pool_user(size_t unique_id, uint32_t network_id, const primitive_id& prim_id, size_t bytes, const pool_request* req) {
    memory_user u(MEM_USER(unique_id, network_id, prim_id, bytes));
    if (req != nullptr) {
        u._tkey = req->tkey;
        u._class_root = req->class_root;
        u._interval = req->interval;
        u._unified = true;
    }
    return u;
}

// UIA-4 pinning guard refinement (a HEURISTIC, not monotone). The guard refuses an oversized block because a long-lived tensor placed in it would
// extend the occupied span of the block to the end of its own lifetime and keep the block away from the short-lived tenants that follow. That harm is
// partly paid already when the block holds a tenant that is born AFTER the request has died (every tenant of the block is interval-disjoint from the
// request, the conflict check guarantees it): the request then sits in a hole between tenants and the block stays alive for the later tenant anyway.
// In the typical case (sd15unet skip connections: 5 refused blocks, +13.6 MB held, peak +9.8 MiB over unguarded) the refusal only adds a block of the
// request's size on top of the old one, so the exemption accepts the block. This is NOT always better: a refusal also keeps the hole
// [req.birth, req.death] of the big block free for LATER arriving short-lived big requests. Counter-example (pinned by test P10d, which characterises
// the current behaviour and is not a desired outcome): a 48 B block holds early[0,3] and late[95,99]; long[10,90] asks for 32 B; then t2[30,32] asks for 48 B.
// With the exemption long takes the block and t2 must create a new 48 B block: 96 B in total. Without the exemption long creates a 32 B block and
// t2 fits into the big block: 80 B in total. This is the same kind of greedy non-monotonicity as P2-a on SDPA 4K: whether holding a hole open pays off
// depends on the requests that arrive afterwards. A request placed after all existing tenants (Qwen3 SDPA 4K: a long tensor born after the users of the
// layers so far, with later layers still to come) has no later tenant and stays refused. An invalid / legacy interval of any tenant, or an infinite
// death of the request, never counts (fail closed: the guard stays in force). Evidence: pool-level tests P10a-d; sd15unet and Qwen3-8B SDPA 1K/4K/8K
// measurements in the commit message of df041ac6d1.
bool request_has_later_tenant_in_block(const memory_set& users, const pool_request& req) {
    if (!req.interval.valid || req.interval.death_inf) {
        return false;
    }
    bool later_tenant = false;
    for (const auto& u : users) {
        if (!u._unified || !u._interval.valid) {
            return false;
        }
        later_tenant = later_tenant || u._interval.birth > req.interval.death;
    }
    return later_tenant;
}
}  // namespace

namespace {
// UIA-4 A4 only applies to records that hold an interval (unified) user. Legacy records keep the pre-UIA behavior bit for bit.
template <class H>
bool record_has_unified_user(const H& h) {
    const memory_set& users = h.padded ? h.padded_rec->_users : h.non_padded->second._users;
    for (const auto& u : users) {
        if (u._unified) {
            return true;
        }
    }
    return false;
}
}  // namespace

void memory_pool::register_live(const memory_ptr& mem, pool_entry_handle h) {
    const auto tracker = mem->get_mem_tracker();
    OPENVINO_ASSERT(tracker != nullptr, "[GPU] memory_pool: a pooled memory must carry a memory tracker");
    // A4(i): the memory of a new record is a fresh allocation, so its tracker cannot be indexed yet. A hit means a sub-buffer (shares the tracker of
    // its parent) or a reinterpreted view entered the pool as a new block.
    if (!record_has_unified_user(h)) {
        _live_mem_index[tracker.get()] = h;  // legacy record: unchanged behavior
        return;
    }
    if (_live_mem_index.count(tracker.get()) != 0) {
#ifndef NDEBUG
        OPENVINO_THROW("[GPU] UIA-4 A4: a new pool record carries a memory tracker that is already indexed (sub-buffer or view entered the pool)");
#else
        static std::once_flag flag;
        ++_uia_diag.index_collision;
        uia_report_once(flag, "A4 index collision");
        return;  // keep the existing index entry
#endif
    }
    _live_mem_index.emplace(tracker.get(), h);
}

void memory_pool::unregister_live(const memory_ptr& mem) {
    if (const auto tracker = mem->get_mem_tracker()) {
        _live_mem_index.erase(tracker.get());
    }
}

size_t memory_pool::user_count(uint32_t net_id) const {
    size_t n = 0;
    for (const auto& kv : _non_padded_pool) {
        n += kv.second._network_id == net_id ? kv.second._users.size() : 0;
    }
    for (const auto& kv : _padded_pool) {
        for (const auto& rec : kv.second) {
            n += rec._network_id == net_id ? rec._users.size() : 0;
        }
    }
    return n;
}

std::vector<size_t> memory_pool::get_user_uids(const memory& mem, uint32_t net_id) const {
    std::vector<size_t> uids;
    const auto mem_handle = mem.get_internal_params().mem;
    auto collect = [&](const memory_record& rec) {
        if (rec._network_id != net_id || rec._memory->get_internal_params().mem != mem_handle) {
            return;
        }
        for (const auto& u : rec._users) {
            uids.push_back(u._unique_id);
        }
    };
    for (const auto& kv : _non_padded_pool) {
        collect(kv.second);
    }
    for (const auto& kv : _padded_pool) {
        for (const auto& rec : kv.second) {
            collect(rec);
        }
    }
    return uids;
}

size_t memory_pool::count_records_with_user(size_t uid, uint32_t net_id) const {
    size_t cnt = 0;
    auto has_user = [&](const memory_record& rec) {
        if (rec._network_id != net_id) {
            return false;
        }
        for (const auto& u : rec._users) {
            if (u._unique_id == uid && u._network_id == net_id) {
                return true;
            }
        }
        return false;
    };
    for (const auto& kv : _non_padded_pool) {
        cnt += has_user(kv.second) ? 1 : 0;
    }
    for (const auto& kv : _padded_pool) {
        for (const auto& rec : kv.second) {
            cnt += has_user(rec) ? 1 : 0;
        }
    }
    return cnt;
}

#ifdef GPU_DEBUG_CONFIG
std::vector<size_t> memory_pool::get_all_user_uids(uint32_t net_id) const {
    std::vector<size_t> uids;
    auto collect = [&](const memory_record& rec) {
        if (rec._network_id != net_id) {
            return;
        }
        for (const auto& u : rec._users) {
            uids.push_back(u._unique_id);
        }
    };
    for (const auto& kv : _non_padded_pool) {
        collect(kv.second);
    }
    for (const auto& kv : _padded_pool) {
        for (const auto& rec : kv.second) {
            collect(rec);
        }
    }
    return uids;
}

void memory_pool::record_alloc_trace(const alloc_trace_record& rec, bool keep_record) {
    std::lock_guard<std::mutex> lock(_alloc_trace_mutex);
    auto& s = _alloc_trace[rec.network_id];
    auto& e = s.by_category[static_cast<size_t>(rec.category)];
    e.count++;
    e.bytes += rec.bytes;
    s.total_count++;
    s.total_bytes += rec.bytes;
    if (rec.is_output_node) {
        s.network_output_bytes += rec.bytes;
    }
    if (rec.multi_output_node && !rec.is_internal_buffer) {
        s.multi_output_node_uids.insert(rec.unique_id);
        if (rec.port > 0) {
            s.non_first_port_count++;
            s.non_first_port_bytes += rec.bytes;
        }
    }
    s.generation++;
    if (keep_record) {
        auto& recs = _alloc_trace_records[rec.network_id];
        if (recs.size() < max_alloc_trace_records) {
            recs.push_back(rec);
        } else {
            s.dropped_records++;
        }
    }
}

std::vector<alloc_trace_record> memory_pool::get_alloc_trace_records(uint32_t net_id) const {
    std::lock_guard<std::mutex> lock(_alloc_trace_mutex);
    auto it = _alloc_trace_records.find(net_id);
    return it == _alloc_trace_records.end() ? std::vector<alloc_trace_record>{} : it->second;
}

alloc_trace_summary memory_pool::get_alloc_trace_summary(uint32_t net_id) const {
    std::lock_guard<std::mutex> lock(_alloc_trace_mutex);
    auto it = _alloc_trace.find(net_id);
    return it == _alloc_trace.end() ? alloc_trace_summary{} : it->second;
}

std::vector<pool_block_info> memory_pool::get_pool_blocks(uint32_t net_id) const {
    std::vector<pool_block_info> blocks;
    auto add = [&](const memory_record& rec) {
        if (rec._network_id != net_id || rec._users.empty()) {
            return;
        }
        pool_block_info b;
        b.handle = rec._memory->get_internal_params().mem;
        const auto tracker = rec._memory->get_mem_tracker();
        b.bytes = tracker ? tracker->size() : rec._memory->size();
        b.type = rec._memory->get_allocation_type();
        blocks.push_back(b);
    };
    for (const auto& kv : _non_padded_pool) {
        add(kv.second);
    }
    for (const auto& kv : _padded_pool) {
        for (const auto& rec : kv.second) {
            add(rec);
        }
    }
    return blocks;
}

bool memory_pool::consume_alloc_trace_changes(uint32_t net_id) {
    std::lock_guard<std::mutex> lock(_alloc_trace_mutex);
    auto it = _alloc_trace.find(net_id);
    if (it == _alloc_trace.end() || it->second.generation == it->second.printed_generation) {
        return false;
    }
    it->second.printed_generation = it->second.generation;
    return true;
}
#endif  // GPU_DEBUG_CONFIG

void memory_pool::release_pooled(memory* mem,
                                 std::unordered_map<const MemoryTracker*, pool_entry_handle>::iterator idx_it,
                                 [[maybe_unused]] allocation_type type,
                                 const memory_user& key,
                                 uint32_t network_id) {
    const auto h = idx_it->second;
    // A4(ii): the tracker is shared by every view of one allocation, so a pool record is only valid for memory that is the very buffer of the record.
    // A sub-buffer (cl_mem: another handle; USM: another pointer when the offset is not 0) shares the tracker of its parent but is not a pool user.
    {
        const memory& rec_mem = h.padded ? *h.padded_rec->_memory : *h.non_padded->second._memory;
        if (record_has_unified_user(h) && !_engine->is_the_same_buffer(*mem, rec_mem)) {
#ifndef NDEBUG
            OPENVINO_THROW("[GPU] UIA-4 A4: release of a memory that is not the buffer of the pool record found through its tracker (sub-buffer in the pool path)");
#else
            static std::once_flag flag;
            ++_uia_diag.foreign_buffer_release;
            uia_report_once(flag, "A4 foreign buffer release");
            return;  // leave the users untouched (ghost user: conservative)
#endif
        }
    }
    if (!h.padded) {
        auto& rec = h.non_padded->second;
        if (rec._network_id != network_id) {
            return;
        }
        auto user_it = rec._users.find(key);
        // normally there should be only one entry
        if (user_it != rec._users.end()) {
            rec._users.erase(user_it);
        }
        if (rec._users.empty()) {
#ifdef GPU_DEBUG_CONFIG
            GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                auto released_mem_size = h.non_padded->first;
                total_mem_size_non_padded_pool -= released_mem_size;
                if (type == allocation_type::usm_host) {
                    mem_size_non_padded_pool_host -= released_mem_size;
                }
            }
#endif
            // if this was the only user of the memory, then free it up
            _live_mem_index.erase(idx_it);
            _non_padded_pool.erase(h.non_padded);
        }
    } else {
        auto& list = h.padded_key->second;
        auto& rec = *h.padded_rec;
        if (rec._network_id != network_id) {
            return;
        }
        auto user_it = rec._users.find(key);
        if (user_it != rec._users.end()) {
            rec._users.erase(user_it);
        }
        if (rec._users.empty()) {
#ifdef GPU_DEBUG_CONFIG
            GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                auto released_mem_size = mem->size();
                total_mem_size_padded_pool -= released_mem_size;
                if (type == allocation_type::usm_host) {
                    mem_size_padded_pool_host -= released_mem_size;
                }
            }
#endif
            _live_mem_index.erase(idx_it);
            list.erase(h.padded_rec);
            if (list.empty()) {
                _padded_pool.erase(h.padded_key);
            }
        }
    }
}

namespace {
// Cheap identity of the backing allocation (USM pointer when available, otherwise the runtime handle).
[[maybe_unused]] void* get_mem_handle(const memory& buffer) {
    if (memory_capabilities::is_usm_type(buffer.get_allocation_type())) {
        if (auto* ptr = buffer.buffer_ptr()) {
            return ptr;
        }
    }
    return buffer.get_internal_params().mem;
}
}  // namespace

void memory_pool::release_memory(memory* mem, const size_t& unique_id, primitive_id prim_id, uint32_t network_id) {
    // UIA-4: the record is located through the tracker index in O(1). There is NO "from_memory_pool" guard here: that flag is only set on the reuse
    // branches of get_from_*_pool, so the first user of every freshly created block would never be released (ghost user).
    if (mem == nullptr) {
        return;
    }
    const auto tracker = mem->get_mem_tracker();
    const auto idx_it = tracker ? _live_mem_index.find(tracker.get()) : _live_mem_index.end();
    const auto type = mem->get_allocation_type();
    const memory_user key = memory_user(MEM_USER(unique_id, network_id, prim_id, 0));
    const bool pooled = idx_it != _live_mem_index.end();  // otherwise a direct allocation or user memory
    if (pooled) {
        release_pooled(mem, idx_it, type, key, network_id);
    }
#ifdef GPU_DEBUG_CONFIG
    GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
        auto iter = std::find_if(_no_reusable_mems.begin(), _no_reusable_mems.end(), [&](const cldnn::memory_record& r) {
            return (network_id == r._network_id && type == r._type && get_mem_handle(*mem) == get_mem_handle(*r._memory));
        });
        if (iter != _no_reusable_mems.end()) {
            auto released_mem_size = iter->_users.begin()->_mem_size;
            total_mem_size_no_reusable -= released_mem_size;
            if (type == allocation_type::usm_host) {
                mem_size_no_reusable_host -= released_mem_size;
            }
            iter->_users.clear();
            _no_reusable_mems.erase(iter);
        }
    }
#endif
}

#ifdef ENABLE_ONEDNN_FOR_GPU
static int get_feature_block_size(const cldnn::format& fmt) {
    const auto& order = cldnn::format::internal_order(fmt);
    int f_bs = 1;
    for (const auto& [dim, bs] : cldnn::format::block_sizes(fmt)) {
        if (dim < order.size() && order[dim] == 'f') {
            f_bs = static_cast<int>(bs);
            break;
        }
    }
    return f_bs;
}
#endif // ENABLE_ONEDNN_FOR_GPU

memory::ptr memory_pool::get_from_non_padded_pool(const layout& layout,
                                                  const primitive_id& prim_id,
                                                  size_t unique_id,
                                                  uint32_t network_id,
                                                  const memory_restricter<uint32_t>& restrictions,
                                                  allocation_type type,
                                                  bool reset,
                                                  bool is_dynamic,
                                                  const pool_request* request) {
    const auto layout_bytes_count = layout.bytes_count();
    // UIA-4 long-lived dynamic pinning guard (unconditional; only active when the caller passed a unified request): a tensor that lives longer than 1/8 of the execution axis (or forever) must not be placed
    // into a block that is more than 12.5% larger than itself, otherwise it pins a block that many short-lived users could share.
    const bool pinning_guard = is_dynamic && request != nullptr && request->interval.valid &&
                               (request->interval.death_inf || (request->interval.death - request->interval.birth) > request->total_exec_len / 8);
#ifdef ENABLE_ONEDNN_FOR_GPU
    const int f_block_size = get_feature_block_size(layout.format);
#endif // ENABLE_ONEDNN_FOR_GPU
    bool mixed_seen = false;
    auto it = _non_padded_pool.lower_bound(layout_bytes_count);
    while (it != _non_padded_pool.end()) {
        if (is_dynamic && !(layout_bytes_count > it->first * _mem_pool_util_threshold)) {
            break;
        }
        const auto& mem_layout = it->second._memory->get_layout();
        if (it->second._network_id == network_id && it->second._type == type && mem_layout.format != format::fs_b_yx_fsv32 &&
            layout.format != format::fs_b_yx_fsv32 &&
            ((layout.format != format::b_fs_yx_fsv32 && layout.format != format::b_fs_zyx_fsv32) || (layout.feature() % 32 == 0)) &&
#ifdef ENABLE_ONEDNN_FOR_GPU
            (!format::is_blocked(layout.format) || layout.feature() % f_block_size == 0 ||
             (mem_layout.format == layout.format && mem_layout.feature() % f_block_size == layout.feature() % f_block_size)) &&
#endif // ENABLE_ONEDNN_FOR_GPU
            (!pinning_guard || mem_layout.bytes_count() <= layout_bytes_count + (layout_bytes_count >> 3) ||
             request_has_later_tenant_in_block(it->second._users, *request)) &&
            !check_conflict(it->second._users, restrictions, unique_id, request, mixed_seen)) {
            it->second._users.insert(make_pool_user(unique_id, network_id, prim_id, layout_bytes_count, request));
            auto ret_mem = _engine->reinterpret_buffer(*it->second._memory, layout);
            ret_mem->from_memory_pool = true;
            return ret_mem;
        }
        ++it;
    }
    GPU_DEBUG_LOG << "[" << prim_id << "(" << unique_id << "): output]" << std::endl;
    // didn't find anything for you? create new resource
    auto mem = alloc_memory(layout, type, reset);
    {
        const auto new_it = _non_padded_pool.emplace(layout_bytes_count,
                                                     memory_record({make_pool_user(unique_id, network_id, prim_id, layout_bytes_count, request)}, mem, network_id, type));
        pool_entry_handle h;
        h.padded = false;
        h.non_padded = new_it;
        register_live(mem, h);
#ifdef GPU_DEBUG_CONFIG
        {
            GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                total_mem_size_non_padded_pool += layout_bytes_count;
                if (type == allocation_type::usm_host) {
                    mem_size_non_padded_pool_host += layout_bytes_count;
                }
            }
        }
#endif
    }
    return mem;
}

memory::ptr memory_pool::get_from_padded_pool(const layout& layout,
                                              const primitive_id& prim_id,
                                              size_t unique_id,
                                              uint32_t network_id,
                                              const memory_restricter<uint32_t>& restrictions,
                                              allocation_type type,
                                              const pool_request* request) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    const int f_block_size = get_feature_block_size(layout.format);
#endif // ENABLE_ONEDNN_FOR_GPU
    // UIA-4 (NEW-1): on an axis that carries padding the pitches depend on the axis size, so a block of another size on that axis would be addressed with
    // wrong pitches: sizes must be equal there. Batch is dimension 0 and feature dimension 1 of the padding vectors.
    const bool pad_on_batch = layout.data_padding._lower_size[0] != 0 || layout.data_padding._upper_size[0] != 0;
    const bool pad_on_feature = layout.data_padding._lower_size[1] != 0 || layout.data_padding._upper_size[1] != 0;
    bool mixed_seen = false;
    auto first_level_cache = _padded_pool.find(layout);
    if (first_level_cache != _padded_pool.end()) {
        for (auto& rec_list : first_level_cache->second) {
            const auto& mem_layout = rec_list._memory->get_layout();
            if (rec_list._network_id == network_id &&
                rec_list._type == type &&
                ((layout.format != format::b_fs_yx_fsv32 && layout.format != format::b_fs_zyx_fsv32) ||
                 (layout.feature() % 32 == 0)) &&
#ifdef ENABLE_ONEDNN_FOR_GPU
                (!format::is_blocked(layout.format) || layout.feature() % f_block_size == 0 ||
                 mem_layout.feature() % f_block_size == layout.feature() % f_block_size) &&
#endif // ENABLE_ONEDNN_FOR_GPU
                // TODO: check if this condition always correct
                layout.feature() <= mem_layout.feature() &&
                layout.batch() <= mem_layout.batch() &&
                (!pad_on_feature || layout.feature() == mem_layout.feature()) &&
                (!pad_on_batch || layout.batch() == mem_layout.batch()) &&
                layout.bytes_count() <= mem_layout.bytes_count() &&
                mem_layout.format != format::fs_b_yx_fsv32 &&
                layout.format != format::fs_b_yx_fsv32 &&
                !check_conflict(rec_list._users, restrictions, unique_id, request, mixed_seen)) {
                auto ret_mem = _engine->reinterpret_buffer(*(rec_list._memory), layout);
                rec_list._users.insert(make_pool_user(unique_id, network_id, prim_id, ret_mem->size(), request));
                ret_mem->from_memory_pool = true;
                return ret_mem;
            }
        }
        auto mem = alloc_memory(layout, type);
        first_level_cache->second.emplace_back(
            memory_record({make_pool_user(unique_id, network_id, prim_id, mem->size(), request)}, mem, network_id, type));
        {
            pool_entry_handle h;
            h.padded = true;
            h.padded_key = first_level_cache;
            h.padded_rec = std::prev(first_level_cache->second.end());
            register_live(mem, h);
        }
#ifdef GPU_DEBUG_CONFIG
        {
            GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                const auto allocated_mem_size = mem->size();
                total_mem_size_padded_pool += allocated_mem_size;
                if (type == allocation_type::usm_host) {
                    mem_size_padded_pool_host += allocated_mem_size;
                }
            }
        }
#endif
        return mem;
    }
    GPU_DEBUG_LOG << "[" << prim_id << "(" << unique_id << ")" << ": output]" << std::endl;
    auto mem = alloc_memory(layout, type);
    std::list<memory_record> list = {memory_record({make_pool_user(unique_id, network_id, prim_id, mem->size(), request)}, mem, network_id, type)};
    {
        const auto ins = _padded_pool.emplace(layout, std::move(list));
        pool_entry_handle h;
        h.padded = true;
        h.padded_key = ins.first;
        h.padded_rec = ins.first->second.begin();
        register_live(mem, h);
    }
#ifdef GPU_DEBUG_CONFIG
    {
        GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
            const auto allocated_mem_size = mem->size();
            total_mem_size_padded_pool += allocated_mem_size;
            if (type == allocation_type::usm_host) {
                mem_size_padded_pool_host += allocated_mem_size;
            }
        }
    }
#endif
    return mem;
}

memory::ptr memory_pool::get_memory(const layout& layout, allocation_type type, bool reset) {
    return alloc_memory(layout, type, reset);
}

memory::ptr memory_pool::get_memory(const layout& layout,
                                    const primitive_id& prim_id,
                                    const size_t unique_id,
                                    uint32_t network_id,
                                    const memory_restricter<uint32_t>& restrictions,
                                    allocation_type type,
                                    bool reusable_across_network,
                                    bool reset,
                                    bool is_dynamic,
                                    const pool_request* request) {
    bool do_reuse = reusable_across_network;
    GPU_DEBUG_IF(_config.get_disable_memory_reuse()) {
        do_reuse = false;
    }

    if (!do_reuse || layout.format.is_image()) {
        // images (reuse not yet implemented)
        auto mem = alloc_memory(layout, type, reset);
#ifdef GPU_DEBUG_CONFIG
        GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
            auto allocated_mem_size = mem->size();
            _no_reusable_mems.push_back(
                                    memory_record({{MEM_USER(unique_id, network_id, prim_id, allocated_mem_size)}}, mem, network_id, type));
            total_mem_size_no_reusable += allocated_mem_size;
            if (type == allocation_type::usm_host) {
                mem_size_no_reusable_host += allocated_mem_size;
            }
        }
#endif
        return mem;
    }
    if (request != nullptr && !request->interval.valid) {
        // Invalid interval of a unified request: placed as [0, inf) (fail closed in has_conflict). A1: an eligible node must always carry one.
        ++_uia_diag.fail_closed_requests;
        _uia_diag.fail_closed_bytes += layout.bytes_count();
        if (request->eligible) {
#ifndef NDEBUG
            OPENVINO_THROW("[GPU] UIA-4 A1: interval-eligible request of '", prim_id, "' (uid ", unique_id, ") carries no valid interval");
#else
            static std::once_flag flag;
            ++_uia_diag.eligible_without_interval;
            uia_report_once(flag, "A1 eligible request without interval");
#endif
        }
    }
    if (!layout.data_padding || is_dynamic) {
        // non-padded buffers. For dynamic shape, use non-padded pool even if it has padding because we will reset the buffer if it is reused
        return get_from_non_padded_pool(layout, prim_id, unique_id, network_id, restrictions, type, reset, is_dynamic, request);
    }  // padded buffers
        return get_from_padded_pool(layout, prim_id, unique_id, network_id, restrictions, type, request);
}

void memory_pool::clear_pool_for_network(uint32_t network_id) {
    // free up _non_padded_pool for this network
    {
        auto itr = _non_padded_pool.begin();

        while (itr != _non_padded_pool.end()) {
            auto& record = itr->second;

            if (record._network_id == network_id) {
#ifdef GPU_DEBUG_CONFIG
                GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                    auto released_mem_size = itr->first;
                    total_mem_size_non_padded_pool -= released_mem_size;
                    if (record._type == allocation_type::usm_host) {
                        mem_size_non_padded_pool_host -= released_mem_size;
                    }
                }
#endif
                unregister_live(record._memory);
                itr = _non_padded_pool.erase(itr);
            } else {
                itr++;
            }
        }
    }

    // free up _padded_pool for this network
    {
        auto itr = _padded_pool.begin();

        while (itr != _padded_pool.end()) {
            auto& list = itr->second;
            auto list_itr = list.begin();
#ifdef GPU_DEBUG_CONFIG
            auto type = list_itr->_type;
#endif
            while (list_itr != list.end()) {
                if (list_itr->_network_id == network_id) {
                    unregister_live(list_itr->_memory);
                    list_itr = list.erase(list_itr);
                } else {
                    list_itr++;
                }
            }

            if (list.empty()) {
#ifdef GPU_DEBUG_CONFIG
                GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                    auto released_mem_size = itr->first.bytes_count();
                    total_mem_size_padded_pool -= released_mem_size;
                    if (type == allocation_type::usm_host) {
                        mem_size_padded_pool_host -= released_mem_size;
                    }
                }
#endif
                itr = _padded_pool.erase(itr);
            } else {
                itr++;
            }
        }
    }

#ifdef GPU_DEBUG_CONFIG
    // free up _no_reusable_mems for this network
    GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
        auto itr = _no_reusable_mems.begin();
        while (itr != _no_reusable_mems.end()) {
            auto& record = *itr;
            if (itr->_network_id == network_id) {
                GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                    auto released_mem_size = itr->_users.begin()->_mem_size;
                    total_mem_size_no_reusable -= released_mem_size;
                    if (record._type == allocation_type::usm_host) {
                        mem_size_no_reusable_host -= released_mem_size;
                    }
                }
                itr = _no_reusable_mems.erase(itr);
            } else {
                itr++;
            }
        }
    }
#endif
}

memory_pool::memory_pool(engine& engine, const ExecutionConfig& config) : _engine(&engine), _config(config) {
    _mem_pool_util_threshold = _config.get_mem_pool_util_threshold();
    if (_mem_pool_util_threshold < 0.F || _mem_pool_util_threshold > 1.F) {
        _mem_pool_util_threshold = std::clamp(_mem_pool_util_threshold, 0.F, 1.F);
        GPU_DEBUG_INFO << "[WARNING] mem_pool_util_threshold should be in range [0.f, 1.f]. Reset to "
            << _mem_pool_util_threshold << std::endl;
    }
    GPU_DEBUG_TRACE_DETAIL << "mem_pool_util_threshold set to " << _mem_pool_util_threshold << std::endl;
}

#ifdef GPU_DEBUG_CONFIG
inline std::string get_mb_size(size_t size) {
    if (size == 0) {
        return "0 MB";
    }
    return std::to_string(static_cast<float>(size) / (1024.F * 1024.F)) + " MB";
}

inline float get_utilization(size_t size, size_t total_size) {
    return (static_cast<float>(size) * 100.0F / static_cast<float>(total_size));
}
#endif

size_t memory_pool::get_total_mem_pool_size(allocation_type type) const {
#ifdef GPU_DEBUG_CONFIG
    const auto host_mem_size = mem_size_no_reusable_host + mem_size_non_padded_pool_host + mem_size_padded_pool_host;
    const auto total_mem_size = total_mem_size_no_reusable + total_mem_size_non_padded_pool + total_mem_size_padded_pool;
    if (type == allocation_type::usm_host) {
        return host_mem_size;
    }
    return (total_mem_size - host_mem_size);

#else
    return 0;
#endif
}

void memory_pool::dump(uint32_t net_id, int64_t iter, std::string dump_dir_path) {
    dump_to_screen(net_id, iter);
    if (!dump_dir_path.empty()) {
        dump_to_file(net_id, iter, dump_dir_path);
    }
}

void memory_pool::dump_to_file(uint32_t net_id, int64_t iter, std::string dump_dir_path) {
#ifdef GPU_DEBUG_CONFIG
    const std::string dump_file_name = "dump_runtime_memory_pool_net_" + std::to_string(net_id) + "_iter_" + std::to_string(iter) + ".csv";
    const std::string desc = "pool_type,layout,mem_ptr,mem_type,mem_pool_size,prim_id,unique_id,mem_size";
    const std::string dump_path = dump_dir_path + dump_file_name;
    std::ofstream of(dump_path);
    if (of.is_open()) {
        of << desc << std::endl;
        for (auto mem : _non_padded_pool) {
            for (auto user : mem.second._users) {
                of << "non_padded_pool,," << mem.second._memory->buffer_ptr() << "," << mem.second._type << ","
                    << mem.first << "," << user._prim_id << "," << user._unique_id << "," << user._mem_size << std::endl;
            }
        }

        for (auto mem : _padded_pool) {
            for (auto record : mem.second) {
                const size_t mem_pool_size = record._memory->size();
                for (auto user : record._users) {
                    of << "padded_pool," << mem.first.to_short_string() << "," << record._memory->buffer_ptr() << "," << record._type << ","
                        << mem_pool_size << "," << user._prim_id << "," << user._unique_id << "," << user._mem_size << std::endl;
                }
            }
        }
        for (auto mem : _no_reusable_mems) {
            for (auto user : mem._users) {
                of << "no_reusable_pool,," << mem._memory->buffer_ptr() << "," << mem._type << ","
                    << user._mem_size << "," << user._prim_id << "," << user._unique_id << "," << user._mem_size << std::endl;
            }
        }
        std::cout << "Dump file to " << dump_path << std::endl;
    }
#endif
}

void memory_pool::dump_to_screen(uint32_t net_id, int64_t iter) {
#ifdef GPU_DEBUG_CONFIG
    GPU_DEBUG_COUT << "Dump memory pool of network (net_id : " << net_id << ", iter : " << iter << ")" << std::endl;
    size_t total_requested_mem_non_padded_pool    = 0;
    size_t total_requested_mem_padded_pool        = 0;

    {
        GPU_DEBUG_COUT << "========== non-padded pool ( " << _non_padded_pool.size() << " records) ==========" << std::endl;
        for (auto mem : _non_padded_pool) {
            GPU_DEBUG_COUT << mem.second._memory->buffer_ptr() << " (size: " << get_mb_size(mem.first)
                << ", type: " << mem.second._type << ")'s users: " << std::endl;
            float min_utilization = 100.0F;
            float max_utilization = 0.F;
            for (auto user : mem.second._users) {
                float utilization = get_utilization(user._mem_size, mem.first);
                min_utilization = std::min(utilization, min_utilization);
                max_utilization = std::max(utilization, max_utilization);
                total_requested_mem_non_padded_pool += user._mem_size;
                GPU_DEBUG_COUT << "    --- " << user._prim_id << " (" << user._unique_id << "), "
                    << get_mb_size(user._mem_size) << ", " << utilization << "%" << std::endl;
            }
            GPU_DEBUG_COUT <<  "   - min utilization of the memory pool entry: " << min_utilization << " %" << std::endl;
            GPU_DEBUG_COUT <<  "   - max utilization of the memory pool entry: " << max_utilization << " %" << std::endl;
        }
    }

    {
        GPU_DEBUG_COUT << "========== padded pool (" << _padded_pool.size() << " records) ==========" << std::endl;
        for (auto mem : _padded_pool) {
            GPU_DEBUG_COUT << " layout: " << mem.first.to_short_string() << ", records(" << mem.second.size() << ")" << std::endl;
            for (auto record : mem.second) {
                size_t mem_size = record._memory->size();
                GPU_DEBUG_COUT << "  " << record._memory->buffer_ptr() << " (size:" << get_mb_size(mem_size)
                                << "MB, type: " << record._type << ")'s users : " << std::endl;
                float min_utilization = 100.0F;
                float max_utilization = 0.F;
                for (auto user : record._users) {
                    float utilization = get_utilization(user._mem_size, mem_size);
                    min_utilization = std::min(utilization, min_utilization);
                    max_utilization = std::max(utilization, max_utilization);
                    total_requested_mem_padded_pool += user._mem_size;
                    GPU_DEBUG_COUT << "    --- " << user._prim_id << " (" << user._unique_id << "), "
                        << get_mb_size(user._mem_size) << ", " << utilization << "%" << std::endl;
                }
                GPU_DEBUG_COUT << "   - min of the memory pool entry: " << min_utilization << std::endl;
                GPU_DEBUG_COUT << "   - max of the memory pool entry: " << max_utilization << std::endl;
            }
        }
    }

    {
        GPU_DEBUG_COUT << "========== no reusable memory (" << _no_reusable_mems.size() << " records) ==========" << std::endl;
        for (auto mem : _no_reusable_mems) {
            GPU_DEBUG_COUT << mem._memory->buffer_ptr() << " (type: " << mem._type << ")'s user: " << std::endl;
            for (auto user : mem._users) {
                GPU_DEBUG_COUT << "    --- " << user._prim_id << " (" << user._unique_id << "), "
                    << get_mb_size(user._mem_size) << std::endl;
            }
        }
    }

    GPU_DEBUG_COUT << "************************************************************************" << std::endl;
    GPU_DEBUG_COUT << "Memory pool footprint of the network (net_id : " << net_id << ", iter : " << iter << ")" << std::endl;
    GPU_DEBUG_COUT << "Total memory size of non_padded_pool     : " << get_mb_size(total_mem_size_non_padded_pool) << std::endl;
    if (total_mem_size_non_padded_pool > 0) {
        GPU_DEBUG_COUT << " * Efficiency        : "
            << std::to_string(static_cast<float>(total_requested_mem_non_padded_pool) / static_cast<float>(total_mem_size_non_padded_pool))
            << " (total mem requested : " << get_mb_size(total_requested_mem_non_padded_pool)
            << " / total mem pool size : " << get_mb_size(total_mem_size_non_padded_pool) << ")" << std::endl;
        GPU_DEBUG_COUT << " * host mem size     : " << get_mb_size(mem_size_non_padded_pool_host) << std::endl;
        GPU_DEBUG_COUT << " * device mem size   : "
                            << get_mb_size(total_mem_size_non_padded_pool - mem_size_non_padded_pool_host) << std::endl;
    }
    GPU_DEBUG_COUT << "Total memory size of padded_pool memory  : " << get_mb_size(total_mem_size_padded_pool) << std::endl;
    if (total_mem_size_padded_pool > 0) {
        GPU_DEBUG_COUT << " * Efficiency        : "
            << std::to_string(static_cast<float>(total_requested_mem_padded_pool) / static_cast<float>(total_mem_size_padded_pool))
            << " (total mem requested : " << get_mb_size(total_requested_mem_padded_pool)
            << " / total mem pool size : " << get_mb_size(total_mem_size_padded_pool) << ")" << std::endl;
        GPU_DEBUG_COUT << " * host mem size     : " << get_mb_size(mem_size_padded_pool_host) << std::endl;
        GPU_DEBUG_COUT << " * device mem size   : " << get_mb_size((total_mem_size_padded_pool - mem_size_padded_pool_host)) << std::endl;
    }
    GPU_DEBUG_COUT << "Total memory size of no reusable memory  : " << get_mb_size(total_mem_size_no_reusable) << std::endl;
    if (total_mem_size_no_reusable > 0) {
        GPU_DEBUG_COUT << " * host mem size     : " << get_mb_size(mem_size_no_reusable_host) << std::endl;
        GPU_DEBUG_COUT << " * device mem size   : " << get_mb_size((total_mem_size_no_reusable - mem_size_no_reusable_host)) << std::endl;
    }
    GPU_DEBUG_COUT << "************************************************************************" << std::endl;
#endif
}
}  // namespace cldnn
