// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/memory_pool.hpp"

#include <algorithm>
#include <fstream>
#include <list>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"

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

bool memory_pool::has_conflict(const memory_set& mem_cand, const memory_restricter<uint32_t>& restrictions, uint32_t network_id) {
    // Users from other networks in a shared pool are idle while this network executes.
    return std::any_of(mem_cand.begin(), mem_cand.end(), [&restrictions, network_id](const auto& mem_usr) {
        return mem_usr._network_id == network_id && restrictions.contains(static_cast<uint32_t>(mem_usr._unique_id));
    });
}

void memory_pool::release_memory(memory* mem, const size_t& unique_id, primitive_id prim_id, uint32_t network_id) {
    std::unique_lock<std::mutex> lock(_pool_mutex, std::defer_lock);
    if (_shared) {
        lock.lock();
    }
    // check non padded pool first
    auto _layout = mem->get_layout();
    if (_layout.is_dynamic()) {
        const auto max_shape = _layout.get_partial_shape().get_max_shape();
        _layout = _layout.clone_with_other_shape(max_shape);
    }
    auto type = mem->get_allocation_type();
    const auto _layout_bytes_count = _layout.bytes_count();
    const auto get_mem_handle = [](const memory& buffer) {
        if (memory_capabilities::is_usm_type(buffer.get_allocation_type())) {
            if (auto* ptr = buffer.buffer_ptr()) {
                return ptr;
            }
        }
        return buffer.get_internal_params().mem;
    };
    auto* const mem_handle = get_mem_handle(*mem);

    {
        auto it = _non_padded_pool.lower_bound(_layout_bytes_count);
        const auto mem_tracker = mem->get_mem_tracker();

        while (it != _non_padded_pool.end() && (!mem_tracker || it->first <= mem_tracker->size())) {
            if (can_use_record(it->second, network_id) && it->second._type == type && get_mem_handle(*it->second._memory) == mem_handle) {
                auto user_it = it->second._users.find({MEM_USER(unique_id, network_id, prim_id, _layout_bytes_count)});
                // normally there should be only one entry
                if (user_it != it->second._users.end()) {
                    user_it = it->second._users.erase(user_it);
                }
                if (it->second._users.empty()) {
#ifdef GPU_DEBUG_CONFIG
                    GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                        auto released_mem_size = it->first;
                        total_mem_size_non_padded_pool -= released_mem_size;
                        if (type == allocation_type::usm_host) {
                            mem_size_non_padded_pool_host -= released_mem_size;
                        }
                    }
#endif
                    // if this was the only user of the memory, then free it up
                    it = _non_padded_pool.erase(it);
                }

                //entry found and processed - so return
                return;
            }
            ++it;
        }
    }
    {
        auto itr = _padded_pool.find(_layout);

        if (itr != _padded_pool.end()) {
            auto& list = itr->second;
            auto list_itr = list.begin();

            while (list_itr != list.end()) {
                if (get_mem_handle(*list_itr->_memory) == mem_handle && can_use_record(*list_itr, network_id) && list_itr->_type == type) {
                    auto user_it = list_itr->_users.find({MEM_USER(unique_id, network_id, prim_id, _layout_bytes_count)});

                    // normally there should be only one entry
                    if (user_it != list_itr->_users.end()) {
                        user_it = list_itr->_users.erase(user_it);
                    }
                    if (list_itr->_users.empty()) {
#ifdef GPU_DEBUG_CONFIG
                        GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                            auto released_mem_size = list_itr->_memory->size();
                            total_mem_size_padded_pool -= released_mem_size;
                            if (type == allocation_type::usm_host) {
                                mem_size_padded_pool_host -= released_mem_size;
                            }
                        }
#endif
                        // if this was the only user of the memory, then free it up
                        list.erase(list_itr);
                    }

                    //entry found and processed - so return
                    break;
                }
                list_itr++;
            }

            if (list.empty()) {
                _padded_pool.erase(itr);
            }
        }
    }
#ifdef GPU_DEBUG_CONFIG
    GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
        auto iter = std::find_if(_no_reusable_mems.begin(), _no_reusable_mems.end(), [&](const cldnn::memory_record& r) {
            return (network_id == r._network_id && type == r._type && mem_handle == get_mem_handle(*r._memory));
        });
        if (iter != _no_reusable_mems.end()) {
            GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                auto released_mem_size = iter->_users.begin()->_mem_size;
                total_mem_size_no_reusable -= released_mem_size;
                if (type == allocation_type::usm_host) {
                    mem_size_no_reusable_host -= released_mem_size;
                }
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
                                                  bool is_dynamic) {
    std::unique_lock<std::mutex> lock(_pool_mutex, std::defer_lock);
    if (_shared) {
        lock.lock();
    }
    return get_from_non_padded_pool_unlocked(layout, prim_id, unique_id, network_id, restrictions, type, reset, is_dynamic);
}

memory::ptr memory_pool::get_from_non_padded_pool_unlocked(const layout& layout,
                                                           const primitive_id& prim_id,
                                                           size_t unique_id,
                                                           uint32_t network_id,
                                                           const memory_restricter<uint32_t>& restrictions,
                                                           allocation_type type,
                                                           bool reset,
                                                           bool is_dynamic) {
    const auto layout_bytes_count = layout.bytes_count();
#ifdef ENABLE_ONEDNN_FOR_GPU
    const int f_block_size = get_feature_block_size(layout.format);
#endif // ENABLE_ONEDNN_FOR_GPU
    auto it = _non_padded_pool.lower_bound(layout_bytes_count);
    while (it != _non_padded_pool.end()) {
        if (is_dynamic && !(layout_bytes_count > it->first * _mem_pool_util_threshold)) {
            break;
        }
        const auto& mem_layout = it->second._memory->get_layout();
        if (can_use_record(it->second, network_id) && it->second._type == type && mem_layout.format != format::fs_b_yx_fsv32 &&
            layout.format != format::fs_b_yx_fsv32 &&
            ((layout.format != format::b_fs_yx_fsv32 && layout.format != format::b_fs_zyx_fsv32) || (layout.feature() % 32 == 0)) &&
#ifdef ENABLE_ONEDNN_FOR_GPU
            (!format::is_blocked(layout.format) || layout.feature() % f_block_size == 0 ||
             (mem_layout.format == layout.format && mem_layout.feature() % f_block_size == layout.feature() % f_block_size)) &&
#endif // ENABLE_ONEDNN_FOR_GPU
            !has_conflict(it->second._users, restrictions, network_id)) {
            it->second._users.insert(memory_user(MEM_USER(unique_id, network_id, prim_id, layout_bytes_count)));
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
        _non_padded_pool.emplace(layout_bytes_count,
                                 memory_record({{MEM_USER(unique_id, network_id, prim_id, layout_bytes_count)}}, mem, network_id, type));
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
                                              allocation_type type) {
    std::unique_lock<std::mutex> lock(_pool_mutex, std::defer_lock);
    if (_shared) {
        lock.lock();
    }
    return get_from_padded_pool_unlocked(layout, prim_id, unique_id, network_id, restrictions, type);
}

memory::ptr memory_pool::get_from_padded_pool_unlocked(const layout& layout,
                                                       const primitive_id& prim_id,
                                                       size_t unique_id,
                                                       uint32_t network_id,
                                                       const memory_restricter<uint32_t>& restrictions,
                                                       allocation_type type) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    const int f_block_size = get_feature_block_size(layout.format);
#endif // ENABLE_ONEDNN_FOR_GPU
    auto first_level_cache = _padded_pool.find(layout);
    if (first_level_cache != _padded_pool.end()) {
        for (auto& rec_list : first_level_cache->second) {
            const auto& mem_layout = rec_list._memory->get_layout();
            if (can_use_record(rec_list, network_id) && rec_list._type == type &&
                ((layout.format != format::b_fs_yx_fsv32 && layout.format != format::b_fs_zyx_fsv32) || (layout.feature() % 32 == 0)) &&
#ifdef ENABLE_ONEDNN_FOR_GPU
                (!format::is_blocked(layout.format) || layout.feature() % f_block_size == 0 ||
                 mem_layout.feature() % f_block_size == layout.feature() % f_block_size) &&
#endif // ENABLE_ONEDNN_FOR_GPU
                // TODO: check if this condition always correct
                layout.feature() <= mem_layout.feature() && layout.batch() <= mem_layout.batch() && mem_layout.format != format::fs_b_yx_fsv32 &&
                layout.format != format::fs_b_yx_fsv32 && !has_conflict(rec_list._users, restrictions, network_id)) {
                auto ret_mem = _engine->reinterpret_buffer(*(rec_list._memory), layout);
                rec_list._users.insert({MEM_USER(unique_id, network_id, prim_id, ret_mem->size())});
                ret_mem->from_memory_pool = true;
                return ret_mem;
            }
        }
        auto mem = alloc_memory(layout, type);
        first_level_cache->second.emplace_back(
            memory_record({{MEM_USER(unique_id, network_id, prim_id, mem->size())}}, mem, network_id, type));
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
    std::list<memory_record> list = {memory_record({{MEM_USER(unique_id, network_id, prim_id, mem->size())}}, mem, network_id, type)};
    _padded_pool.emplace(layout, std::move(list));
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
                                    bool is_dynamic) {
    std::unique_lock<std::mutex> lock(_pool_mutex, std::defer_lock);
    if (_shared) {
        lock.lock();
    }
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
    if (!layout.data_padding || is_dynamic) {
        // non-padded buffers. For dynamic shape, use non-padded pool even if it has padding because we will reset the buffer if it is reused
        return get_from_non_padded_pool_unlocked(layout, prim_id, unique_id, network_id, restrictions, type, reset, is_dynamic);
    }  // padded buffers
    return get_from_padded_pool_unlocked(layout, prim_id, unique_id, network_id, restrictions, type);
}

void memory_pool::clear_pool_for_network(uint32_t network_id) {
    std::unique_lock<std::mutex> lock(_pool_mutex, std::defer_lock);
    if (_shared) {
        lock.lock();
        // Records allocated by this network may still be used by other networks: drop only this network's users
        // and free a record only once no network references it.
        const auto drop_users = [network_id](memory_record& record) {
            for (auto user = record._users.begin(); user != record._users.end();) {
                user = user->_network_id == network_id ? record._users.erase(user) : std::next(user);
            }
            return record._users.empty();
        };
        for (auto it = _non_padded_pool.begin(); it != _non_padded_pool.end();) {
            if (drop_users(it->second)) {
#ifdef GPU_DEBUG_CONFIG
                GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                    const auto released_mem_size = it->first;
                    total_mem_size_non_padded_pool -= released_mem_size;
                    if (it->second._type == allocation_type::usm_host) {
                        mem_size_non_padded_pool_host -= released_mem_size;
                    }
                }
#endif
                it = _non_padded_pool.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = _padded_pool.begin(); it != _padded_pool.end();) {
            auto& records = it->second;
            for (auto rec = records.begin(); rec != records.end();) {
                if (drop_users(*rec)) {
#ifdef GPU_DEBUG_CONFIG
                    GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
                        const auto released_mem_size = rec->_memory->size();
                        total_mem_size_padded_pool -= released_mem_size;
                        if (rec->_type == allocation_type::usm_host) {
                            mem_size_padded_pool_host -= released_mem_size;
                        }
                    }
#endif
                    rec = records.erase(rec);
                } else {
                    ++rec;
                }
            }
            it = records.empty() ? _padded_pool.erase(it) : std::next(it);
        }
#ifdef GPU_DEBUG_CONFIG
        GPU_DEBUG_IF(_config.get_dump_memory_pool()) {
            for (auto itr = _no_reusable_mems.begin(); itr != _no_reusable_mems.end();) {
                if (itr->_network_id == network_id) {
                    const auto released_mem_size = itr->_users.begin()->_mem_size;
                    total_mem_size_no_reusable -= released_mem_size;
                    if (itr->_type == allocation_type::usm_host) {
                        mem_size_no_reusable_host -= released_mem_size;
                    }
                    itr = _no_reusable_mems.erase(itr);
                } else {
                    ++itr;
                }
            }
        }
#endif
        return;
    }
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

memory_pool::execution_guard::execution_guard(memory_pool& pool, uint32_t network_id, const std::shared_ptr<stream>& stream) : _lock(pool._exec_mutex) {
    _switched_network = (pool._last_network_id != network_id);
    if (_switched_network) {
        if (auto previous = pool._last_stream.lock()) {
            previous->finish();
        }
    }
    pool._last_network_id = network_id;
    pool._last_stream = stream;
}

memory_pool::memory_pool(engine& engine, const ExecutionConfig& config, bool shared)
    : _engine(&engine),
      _config_holder(shared ? std::make_shared<const ExecutionConfig>(config) : nullptr),
      _config(shared ? *_config_holder : config),
      _shared(shared) {
    _mem_pool_util_threshold = _config.get_mem_pool_util_threshold();
    if (_mem_pool_util_threshold < 0.F || _mem_pool_util_threshold > 1.F) {
        _mem_pool_util_threshold = std::clamp(_mem_pool_util_threshold, 0.F, 1.F);
        GPU_DEBUG_INFO << "[WARNING] mem_pool_util_threshold should be in range [0.f, 1.f]. Reset to "
            << _mem_pool_util_threshold << std::endl;
    }
    GPU_DEBUG_TRACE_DETAIL << "mem_pool_util_threshold set to " << _mem_pool_util_threshold << std::endl;
}

memory_pool::execution_guard memory_pool::acquire_execution_guard(uint32_t network_id, const std::shared_ptr<stream>& stream) {
    if (!_shared) {
        return {};
    }
    return execution_guard(*this, network_id, stream);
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
    std::unique_lock<std::mutex> lock(_pool_mutex, std::defer_lock);
    if (_shared) {
        lock.lock();
    }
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
    std::unique_lock<std::mutex> lock(_pool_mutex, std::defer_lock);
    if (_shared) {
        lock.lock();
    }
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
