// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "lru_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>

#include "openvino/core/except.hpp"

namespace ov::intel_gpu::ocl::moe {

std::vector<std::pair<size_t, size_t>> plan_expert_waves(const std::vector<uint32_t>& experts, size_t capacity) {
    OPENVINO_ASSERT(capacity > 0, "Expert wave requires at least one resident slot");
    std::vector<std::pair<size_t, size_t>> waves;
    std::unordered_set<uint32_t> unique;
    size_t first = 0;
    for (size_t index = 0; index < experts.size(); ++index) {
        if (!unique.count(experts[index]) && unique.size() == capacity) {
            waves.emplace_back(first, index);
            first = index;
            unique.clear();
        }
        unique.insert(experts[index]);
    }
    if (first < experts.size()) {
        waves.emplace_back(first, experts.size());
    }
    return waves;
}

LRUCache::LRUCache(size_t max_total_experts) : m_max_total_experts(max_total_experts), m_total_experts(0), m_to_filled_lru_expert_no(0) {
    m_filled_list.resize(max_total_experts, false);
    m_slot_last_use.resize(max_total_experts);
}

void LRUCache::move_to_end(std::list<Node>::iterator it) {
    if (std::next(it) == m_list.end()) {
        return;
    }
    m_list.splice(m_list.end(), m_list, it);
}

static bool metrics_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("OV_GPU_LES_CACHE_METRICS");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static uint64_t now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// Number of leading partition_3way() calls per cache to trace, 0 when disabled
static uint64_t step_trace_limit() {
    static const uint64_t limit = [] {
        const char* value = std::getenv("OV_GPU_LES_STEP_TRACE");
        return metrics_enabled() && value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
    }();
    return limit;
}

void LRUCache::DurationStats::add(uint64_t ns) {
    ++count;
    sum_ns += ns;
    max_ns = std::max(max_ns, ns);
    const auto bucket = std::upper_bound(bounds_us.begin(), bounds_us.end(), ns / 1000) - bounds_us.begin();
    ++histogram[static_cast<size_t>(bucket)];
}

static std::string format_stats(const char* name, const LRUCache::DurationStats& stats) {
    std::string text = std::string(name) + "_count=" + std::to_string(stats.count) + " " + name + "_sum_us=" + std::to_string(stats.sum_ns / 1000) + " " +
                       name + "_max_us=" + std::to_string(stats.max_ns / 1000) + " " + name + "_hist=";
    for (size_t bucket = 0; bucket < stats.histogram.size(); ++bucket) {
        text += (bucket ? "/" : "") + std::to_string(stats.histogram[bucket]);
    }
    return text;
}

LRUCache::~LRUCache() {
    if (metrics_enabled()) {
        std::ostringstream metrics;
        metrics << "LES_CACHE_METRICS prefetch_resident=" << prefetch_resident << " prefetch_loads=" << prefetch_loads << " prefetch_used=" << prefetch_used
                << " demand_ready=" << demand_ready << " demand_inflight=" << demand_inflight << " demand_missing=" << demand_missing << '\n';
        std::cerr << metrics.str();

        std::ostringstream timing;
        timing << "LES_PREFETCH_TIMING layer=" << (m_name.empty() ? "-" : m_name) << " need_resident=" << need_resident
               << " need_prefetch_ready=" << need_prefetch_ready << " need_prefetch_copying=" << need_prefetch_copying
               << " need_prefetch_queued=" << need_prefetch_queued << " need_demand_inflight=" << need_demand_inflight << " need_missing=" << need_missing
               << " prefetch_cancelled=" << prefetch_cancelled << " wrong_prefetch_done=" << wrong_prefetch_done
               << " wrong_prefetch_copying=" << wrong_prefetch_copying << " wrong_prefetch_queued=" << wrong_prefetch_queued
               << " wrong_prefetch_evicted=" << wrong_prefetch_evicted << ' ' << format_stats("prefetch_queue", prefetch_queue) << ' '
               << format_stats("prefetch_transfer", prefetch_transfer) << ' ' << format_stats("demand_queue", demand_queue) << ' '
               << format_stats("demand_transfer", demand_transfer) << ' ' << format_stats("prefetch_late", prefetch_late) << ' '
               << format_stats("prefetch_lead", prefetch_lead) << '\n';
        std::cerr << timing.str();
    }
}

std::optional<LRUCache::Partition> LRUCache::partition_3way(const std::vector<uint32_t>& topk_ids, const EventFactory& make_event, bool allow_pending_reuse) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::unordered_set<uint32_t> requested(topk_ids.begin(), topk_ids.end());
    if (requested.size() > m_max_total_experts) {
        return std::nullopt;
    }
    for (auto expert : requested) {
        auto found = m_map.find(Key{expert});
        OPENVINO_ASSERT(found == m_map.end() || found->second->state.loading || m_filled_list[found->second->lru_expert_no],
                        "Lookahead cannot consume an unfilled OTD slot");
    }
    Partition result;
    std::unordered_set<uint32_t> missing;
    std::vector<bool> occupied(m_max_total_experts, false);
    for (const auto& node : m_list) {
        occupied[node.lru_expert_no] = true;
    }
    std::vector<std::list<Node>::iterator> victims;
    for (auto expert : topk_ids) {
        if (m_map.count(Key{expert}) != 0 || !missing.insert(expert).second) {
            continue;
        }
        auto free_slot = std::find(occupied.begin(), occupied.end(), false);
        size_t slot = static_cast<size_t>(free_slot - occupied.begin());
        cldnn::event::ptr last_use;
        if (free_slot == occupied.end()) {
            auto victim = std::find_if(m_list.begin(), m_list.end(), [&](const Node& node) {
                return requested.count(static_cast<uint32_t>(node.expert)) == 0 &&
                       ((node.state.status == SlotStatus::READY && !node.state.loading) ||
                        (allow_pending_reuse && node.state.status == SlotStatus::PENDING_LOAD && node.state.demanded && node.state.copying &&
                         node.state.last_use_event)) &&
                       std::none_of(victims.begin(), victims.end(), [&](const auto& chosen) {
                           return &*chosen == &node;
                       });
            });
            if (victim == m_list.end()) {
                return std::nullopt;
            }
            victims.push_back(victim);
            slot = victim->lru_expert_no;
            last_use = victim->state.last_use_event;
        } else {
            occupied[slot] = true;
            last_use = m_slot_last_use[slot];
        }
        result.missing.push_back({expert, slot, 0, {}, last_use});
    }
    for (auto& load : result.missing) {
        load.ready_event = make_event();
        OPENVINO_ASSERT(load.ready_event, "Lookahead load requires a completion event");
    }
    for (auto victim : victims) {
        m_map.erase(Key{victim->expert});
        m_list.erase(victim);
        --m_total_experts;
    }
    const auto demand_ns = metrics_enabled() ? now_ns() : 0;
    for (auto& load : result.missing) {
        load.generation = ++m_generation;
        m_list.push_back(Node{load.expert_id, load.slot, {SlotStatus::PENDING_LOAD, load.ready_event, load.last_use_event, load.generation, true}});
        m_list.back().timing.reserve_ns = demand_ns;
        m_list.back().timing.demand_ns = demand_ns;
        m_map.emplace(Key{load.expert_id}, std::prev(m_list.end()));
        m_filled_list[load.slot] = false;
        ++m_total_experts;
    }
    std::unordered_set<uint32_t> waiting;
    std::unordered_set<uint32_t> classified;
    std::array<uint64_t, 6> step{};  // resident, prefetch ready, copying, queued, demand in flight, missing
    for (size_t pair = 0; pair < topk_ids.size(); ++pair) {
        const auto expert = topk_ids[pair];
        auto node = m_map.at(Key{expert});
        if (metrics_enabled() && classified.insert(expert).second) {
            auto& timing = node->timing;
            if (missing.count(expert)) {
                ++need_missing;
                ++step[5];
            } else if (node->state.loading) {
                if (!timing.prefetch) {
                    ++need_demand_inflight;
                    ++step[4];
                } else {
                    ++(node->state.copying ? need_prefetch_copying : need_prefetch_queued);
                    ++step[node->state.copying ? 2 : 3];
                }
                if (!timing.demand_ns) {
                    timing.demand_ns = demand_ns;
                }
            } else if (node->unused_prefetch) {
                ++need_prefetch_ready;
                ++step[1];
                if (timing.complete_ns) {
                    prefetch_lead.add(demand_ns - timing.complete_ns);
                }
            } else {
                ++need_resident;
                ++step[0];
            }
        }
        result.slots.push_back(node->lru_expert_no);
        if (missing.count(expert)) {
            result.missing_pairs.push_back(pair);
        } else if (node->state.loading) {
            result.inflight_pairs.push_back(pair);
        } else {
            OPENVINO_ASSERT(m_filled_list[node->lru_expert_no], "Lookahead cannot consume an unfilled OTD slot");
            result.ready_pairs.push_back(pair);
            if (node->state.ready_event && waiting.insert(expert).second) {
                result.ready_events.push_back(node->state.ready_event);
            }
        }
        if (node->state.loading && waiting.insert(expert).second) {
            result.wait_events.push_back(node->state.ready_event);
        }
        node->state.status = SlotStatus::PINNED;
        if (node->unused_prefetch) {
            ++prefetch_used;
            node->unused_prefetch = false;
        }
        node->state.demanded = true;
        move_to_end(node);
    }
    if (metrics_enabled()) {
        demand_ready += result.ready_pairs.size();
        demand_inflight += result.inflight_pairs.size();
        demand_missing += result.missing_pairs.size();
        std::array<uint64_t, 4> wrong{};  // done, copying, queued, evicted
        std::array<uint64_t, 5> used{};
        std::array<uint64_t, 5> unused{};
        for (const auto& [expert, state] : m_prediction_states) {
            const bool is_used = classified.count(expert) != 0;
            ++(is_used ? used : unused)[state];
            if (state != 2 || is_used) {
                continue;
            }
            const auto found = m_map.find(Key{expert});
            ++wrong[found == m_map.end() ? 3 : !found->second->state.loading ? 0 : found->second->state.copying ? 1 : 2];
        }
        wrong_prefetch_done += wrong[0];
        wrong_prefetch_copying += wrong[1];
        wrong_prefetch_queued += wrong[2];
        wrong_prefetch_evicted += wrong[3];
        if (++m_partition_calls <= step_trace_limit()) {
            std::ostringstream trace;
            trace << "LES_STEP_TRACE layer=" << (m_name.empty() ? "-" : m_name) << " step=" << m_partition_calls << " rows=" << topk_ids.size()
                  << " experts=" << classified.size() << " resident=" << step[0] << " prefetch_ready=" << step[1] << " prefetch_copying=" << step[2]
                  << " prefetch_queued=" << step[3] << " demand_inflight=" << step[4] << " missing=" << step[5]
                  << " prefetch_issued=" << prefetch_loads - m_traced_prefetch_loads
                  << " prefetch_cancelled=" << prefetch_cancelled - m_traced_prefetch_cancelled << " predicted_seen=" << m_prediction_states.size();
            static constexpr std::array<const char*, 5> names{"resident", "loading", "issued", "over_quota", "no_victim"};
            for (size_t state = 0; state < names.size(); ++state) {
                trace << " used_predicted_" << names[state] << '=' << used[state];
            }
            for (size_t state = 0; state < names.size(); ++state) {
                trace << " unused_predicted_" << names[state] << '=' << unused[state];
            }
            trace << " wrong_prefetch_done=" << wrong[0] << " wrong_prefetch_copying=" << wrong[1] << " wrong_prefetch_queued=" << wrong[2]
                  << " wrong_prefetch_evicted=" << wrong[3] << '\n';
            std::cerr << trace.str();
        }
        m_prediction_states.clear();
        m_traced_prefetch_loads = prefetch_loads;
        m_traced_prefetch_cancelled = prefetch_cancelled;
    }
    return result;
}

std::optional<LRUCache::Load> LRUCache::reserve_speculative(uint32_t expert_id,
                                                            size_t top_k,
                                                            const EventFactory& make_event,
                                                            const std::vector<uint32_t>& predicted_experts) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto existing = m_map.find(Key{expert_id});
    const auto note = [&](uint8_t state) {
        if (metrics_enabled()) {
            m_prediction_states.emplace(expert_id, state);
        }
    };
    if (metrics_enabled() && existing != m_map.end() && m_filled_list[existing->second->lru_expert_no]) {
        ++prefetch_resident;
    }
    if (existing != m_map.end()) {
        note(m_filled_list[existing->second->lru_expert_no] ? 0 : 1);
    }
    if (top_k >= m_max_total_experts || existing != m_map.end()) {
        return std::nullopt;
    }
    const auto quota = std::min({top_k, m_max_total_experts / 4, m_max_total_experts - top_k});
    const auto pending = static_cast<size_t>(std::count_if(m_list.begin(), m_list.end(), [](const Node& node) {
        return node.state.loading;
    }));
    if (pending >= quota) {
        note(3);
        return std::nullopt;
    }
    std::vector<bool> occupied(m_max_total_experts, false);
    for (const auto& node : m_list) {
        occupied[node.lru_expert_no] = true;
    }
    auto free_slot = std::find(occupied.begin(), occupied.end(), false);
    size_t slot = static_cast<size_t>(free_slot - occupied.begin());
    auto victim = m_list.end();
    cldnn::event::ptr last_use;
    if (free_slot == occupied.end()) {
        victim = std::find_if(m_list.begin(), m_list.end(), [&](const Node& node) {
            return node.state.status == SlotStatus::READY && !node.state.loading &&
                   std::find(predicted_experts.begin(), predicted_experts.end(), node.expert) == predicted_experts.end();
        });
        if (victim == m_list.end()) {
            note(4);
            return std::nullopt;
        }
        slot = victim->lru_expert_no;
        last_use = victim->state.last_use_event;
    }
    note(2);
    auto ready = make_event();
    if (victim == m_list.end()) {
        last_use = m_slot_last_use[slot];
    }
    OPENVINO_ASSERT(ready, "Lookahead load requires a completion event");
    if (victim != m_list.end()) {
        m_map.erase(Key{victim->expert});
        m_list.erase(victim);
        --m_total_experts;
    }
    Load load{expert_id, slot, ++m_generation, ready, last_use};
    m_list.push_back(Node{expert_id, slot, {SlotStatus::PENDING_LOAD, ready, last_use, load.generation, true}});
    if (metrics_enabled()) {
        ++prefetch_loads;
        m_list.back().unused_prefetch = true;
        m_list.back().timing.prefetch = true;
        m_list.back().timing.reserve_ns = now_ns();
    }
    m_map.emplace(Key{expert_id}, std::prev(m_list.end()));
    m_filled_list[slot] = false;
    ++m_total_experts;
    return load;
}

std::optional<LRUCache::Load> LRUCache::get_pending_load(uint32_t expert_id) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto found = m_map.find(Key{expert_id});
    if (found == m_map.end() || !found->second->state.loading) {
        return std::nullopt;
    }
    const auto& node = *found->second;
    return Load{expert_id, node.lru_expert_no, node.state.generation, node.state.ready_event, node.state.last_use_event};
}

bool LRUCache::start_load(const Load& load) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto found = m_map.find(Key{load.expert_id});
    if (found == m_map.end() || found->second->state.generation != load.generation || !found->second->state.loading || found->second->state.copying) {
        return false;
    }
    found->second->state.copying = true;
    if (metrics_enabled()) {
        found->second->timing.start_ns = now_ns();
    }
    return true;
}

bool LRUCache::fail_load(const Load& load) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto found = m_map.find(Key{load.expert_id});
    if (found == m_map.end() || found->second->state.generation != load.generation || !found->second->state.loading) {
        return false;
    }
    found->second->state.copying = false;
    return true;
}

bool LRUCache::complete_load(const Load& load) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto found = m_map.find(Key{load.expert_id});
    if (found == m_map.end() || found->second->state.generation != load.generation) {
        return false;
    }
    auto& node = *found->second;
    if (metrics_enabled() && node.state.loading && node.timing.start_ns) {
        auto& timing = node.timing;
        timing.complete_ns = now_ns();
        (timing.prefetch ? prefetch_queue : demand_queue).add(timing.start_ns - timing.reserve_ns);
        (timing.prefetch ? prefetch_transfer : demand_transfer).add(timing.complete_ns - timing.start_ns);
        if (timing.prefetch && timing.demand_ns) {
            prefetch_late.add(timing.complete_ns - timing.demand_ns);
        }
    }
    node.state.loading = false;
    node.state.copying = false;
    if (node.state.status != SlotStatus::PINNED) {
        node.state.status = SlotStatus::READY;
    }
    m_filled_list[node.lru_expert_no] = true;
    return true;
}

bool LRUCache::cancel_load(const Load& load) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto found = m_map.find(Key{load.expert_id});
    if (found == m_map.end() || found->second->state.generation != load.generation || found->second->state.demanded || found->second->state.copying ||
        !found->second->state.loading) {
        return false;
    }
    if (metrics_enabled() && found->second->timing.prefetch) {
        ++prefetch_cancelled;
    }
    m_filled_list[found->second->lru_expert_no] = false;
    m_list.erase(found->second);
    m_map.erase(found);
    --m_total_experts;
    return true;
}

void LRUCache::unpin_all(const cldnn::event::ptr& complete_event) {
    OPENVINO_ASSERT(complete_event, "Lookahead unpin requires a GPU consumer event");
    std::lock_guard<std::mutex> lock(m_mutex);
    for (auto& node : m_list) {
        if (node.state.status == SlotStatus::PINNED) {
            node.state.last_use_event = complete_event;
            m_slot_last_use[node.lru_expert_no] = complete_event;
            node.state.status = node.state.loading ? SlotStatus::PENDING_LOAD : SlotStatus::READY;
        }
    }
}

void LRUCache::reset() {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_map.clear();
    m_list.clear();
    std::fill(m_filled_list.begin(), m_filled_list.end(), false);
    std::fill(m_slot_last_use.begin(), m_slot_last_use.end(), nullptr);
    m_total_experts = 0;
    m_to_filled_lru_expert_no = 0;
}

void LRUCache::evict_one_unlocked() {
    if (m_list.empty()) {
        return;
    }

    auto candidate = std::find_if(m_list.begin(), m_list.end(), [](const Node& node) {
        return node.state.status == SlotStatus::READY && !node.state.loading;
    });
    OPENVINO_ASSERT(candidate != m_list.end(), "Cannot evict a pinned or pending lookahead slot");
    auto& oldest = *candidate;

    m_filled_list[oldest.lru_expert_no] = false;
    m_to_filled_lru_expert_no = oldest.lru_expert_no;
    Key key{oldest.expert};
    m_map.erase(key);
    m_list.erase(candidate);
    --m_total_experts;
}

void LRUCache::evict_one() {
    std::lock_guard<std::mutex> lock(m_mutex);
    evict_one_unlocked();
}

std::pair<size_t, bool> LRUCache::get_lru_item(size_t expert) {
    std::lock_guard<std::mutex> lock(m_mutex);

    Key key{expert};
    auto it = m_map.find(key);
    if (it == m_map.end()) {
        size_t to_filled_no = 0;
        if (m_total_experts >= m_max_total_experts) {
            evict_one_unlocked();
            to_filled_no = m_to_filled_lru_expert_no;
        } else {
            std::vector<bool> occupied(m_max_total_experts, false);
            for (const auto& node : m_list) {
                occupied[node.lru_expert_no] = true;
            }
            to_filled_no = static_cast<size_t>(std::find(occupied.begin(), occupied.end(), false) - occupied.begin());
        }
        m_list.push_back(Node{expert, to_filled_no});
        auto new_it = std::prev(m_list.end());
        m_map[key] = new_it;
        ++m_total_experts;
        if (metrics_enabled()) {
            ++demand_missing;
        }
        return {to_filled_no, false};
    }
    OPENVINO_ASSERT(!it->second->state.loading && it->second->state.status != SlotStatus::PINNED, "Synchronous OTD cannot acquire an active lookahead slot");
    move_to_end(it->second);
    const bool is_hit = m_filled_list[it->second->lru_expert_no];
    if (metrics_enabled()) {
        is_hit ? ++demand_ready : ++demand_missing;
        if (is_hit && it->second->unused_prefetch) {
            ++prefetch_used;
            it->second->unused_prefetch = false;
        }
    }
    return {it->second->lru_expert_no, is_hit};
}

}  // namespace ov::intel_gpu::ocl::moe
