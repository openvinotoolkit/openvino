// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_streaming.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>

#include "data_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/except.hpp"
#include "program_node.h"
#include "weight_streaming_file.hpp"

namespace cldnn::weight_streaming {

namespace {

using data_node = typed_program_node<data>;

constexpr size_t slot_alignment = 4096;

// Data node that only this consumer reads and that is not needed on the host, i.e. a candidate for a streamed module.
data_node* exclusive_constant(program_node* dep) {
    if (!dep->is_type<data>() || dep->get_users().size() != 1 || dep->is_shape_infer_dep() || dep->need_lockable_memory()) {
        return nullptr;
    }
    auto& node = dep->as<data>();
    const auto mem = node.get_attached_memory_ptr();
    return mem && mem->size() > 0 ? &node : nullptr;
}

// Integrated GPUs keep constants in host-visible memory by default; with a budget they take the discrete GPU placement.
bool streams_on_integrated(engine& engine, const ExecutionConfig& config) {
    return requested(config) && engine.get_device_info().dev_type == device_type::integrated_gpu && engine.supports_allocation(allocation_type::usm_device);
}

// A model matched by weights_streaming_host_model_match has all larger constants in host memory and reads them in place,
// so its decoder layers must not be taken for streamed modules.
bool reads_constants_from_host(program& p) {
    if (p.get_config().get_weights_streaming_host_model_match().empty()) {
        return false;
    }
    bool host = false;
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>()) {
            continue;
        }
        const auto mem = node->as<data>().get_attached_memory_ptr();
        if (!mem || mem->size() < min_host_model_constant_bytes) {
            continue;
        }
        if (mem->get_allocation_type() == allocation_type::usm_device) {
            return false;
        }
        host = host || mem->get_allocation_type() == allocation_type::usm_host || is_host_view(*mem);
    }
    return host;
}

}  // namespace


bool is_supported(engine& engine, const ExecutionConfig& config) {
    if (engine.type() != engine_types::ocl) {
        return false;
    }
    const bool discrete = engine.get_device_info().dev_type == device_type::discrete_gpu && engine.keeps_constants_in_device_memory();
    return discrete || streams_on_integrated(engine, config);
}

bool device_constants(engine& engine, const ExecutionConfig& config) {
    return engine.keeps_constants_in_device_memory() || (engine.type() == engine_types::ocl && streams_on_integrated(engine, config));
}

selection select_modules(const std::vector<candidate>& eligible, size_t total, uint64_t budget) {
    selection best;
    const size_t target = budget - budget / 100;
    std::set<size_t> size_limits;
    for (const auto& unit : eligible) {
        size_limits.insert(unit.bytes);
    }
    size_t best_copy = SIZE_MAX;
    size_t min_estimate = SIZE_MAX;
    for (const size_t limit : size_limits) {
        std::vector<const candidate*> pool;
        size_t pool_bytes = 0;
        for (const auto& unit : eligible) {
            if (unit.bytes <= limit) {
                pool.push_back(&unit);
                pool_bytes += unit.bytes;
            }
        }
        // Streaming the whole pool leaves the least on the device for this slot size.
        min_estimate = std::min(min_estimate, device_bytes_with(total, pool_bytes, limit, pool.size()));
        for (size_t count = 1; count <= pool.size(); ++count) {
            size_t streamed = 0;
            size_t largest = 0;
            for (size_t i = 0; i < count; ++i) {
                const auto& unit = *pool[i * pool.size() / count];
                streamed += unit.bytes;
                largest = std::max(largest, unit.bytes);
            }
            const size_t estimate = device_bytes_with(total, streamed, largest, count);
            if (estimate > target) {
                continue;
            }
            if (streamed < best_copy) {
                best_copy = streamed;
                best.streamed_bytes = streamed;
                best.slot_bytes = largest;
                best.device_bytes = estimate;
                best.modules.clear();
                for (size_t i = 0; i < count; ++i) {
                    best.modules.insert(pool[i * pool.size() / count]->key);
                }
            }
            break;
        }
    }
    if (min_estimate != SIZE_MAX) {
        best.min_budget = min_estimate + min_estimate / 99;
        while (best.min_budget - best.min_budget / 100 < min_estimate) {
            ++best.min_budget;
        }
    }
    return best;
}

size_t min_budget(const std::vector<candidate>& eligible, size_t total) {
    return eligible.empty() ? total : select_modules(eligible, total, std::numeric_limits<uint64_t>::max()).min_budget;
}

uint64_t resolve_budget(const ExecutionConfig& config, const std::vector<candidate>& eligible, size_t total) {
    const uint64_t bytes = config.get_weights_streaming_budget();
    const uint32_t percent = config.get_weights_streaming_budget_percent();
    OPENVINO_ASSERT(bytes == 0 || percent == 100,
                    "[GPU] ",
                    ov::intel_gpu::weights_streaming_budget.name(),
                    " and ",
                    ov::intel_gpu::weights_streaming_budget_percent.name(),
                    " cannot be set together");
    if (percent == 100) {
        return bytes;
    }
    size_t streamable = 0;
    for (const auto& unit : eligible) {
        streamable += unit.bytes;
    }
    const uint64_t budget = total - streamable + streamable * percent / 100;
    return std::max<uint64_t>(budget, min_budget(eligible, total));
}

std::set<std::string> streamed_modules(program& p) {
    std::set<std::string> modules;
    if (!is_supported(p.get_engine(), p.get_config()) || reads_constants_from_host(p)) {
        return modules;
    }
    for (auto* node : p.get_processing_order()) {
        auto* data = exclusive_constant(node);
        if (data == nullptr) {
            continue;
        }
        const auto& mem = *data->get_attached_memory_ptr();
        if (mem.get_allocation_type() != allocation_type::usm_host && !is_host_view(mem)) {
            continue;
        }
        for (const auto* user : data->get_users()) {
            if (const auto key = module_key(user->id()); !key.empty()) {
                modules.insert(key);
            }
        }
    }
    return modules;
}

memory::ptr materialize(engine& engine, stream& stream, memory& source, allocation_type type) {
    auto mem = engine.allocate_memory(source.get_layout(), type, false);
    const void* bytes = source.lock(stream, mem_lock_type::read);
    mem->copy_from(stream, bytes, 0, 0, source.size(), true);
    if (is_host_view(source)) {
        release_pages(bytes, source.size());
    }
    source.unlock(stream);
    return mem;
}

namespace {

void pack_modules(program& p);

// Host views that pack_modules() did not write to the file get device memory, or lockable memory when read on the host.
void materialize_host_views(program& p) {
    auto& engine = p.get_engine();
    const bool device = device_constants(engine, p.get_config());
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>()) {
            continue;
        }
        auto& constant = node->as<data>();
        const auto mem = constant.get_attached_memory_ptr();
        if (!mem || !is_host_view(*mem)) {
            continue;
        }
        const bool host_read = node->is_shape_infer_dep() || node->need_lockable_memory();
        const auto type = device && !host_read ? allocation_type::usm_device : engine.get_lockable_preferred_memory_allocation_type(false);
        constant.attach_memory(materialize(engine, p.get_stream(), *mem, type), false);
        const_cast<memory::ptr&>(constant.get_primitive()->mem).reset();
    }
}

}  // namespace

void pack(program& p) {
    pack_modules(p);
    materialize_host_views(p);
}

namespace {

void pack_modules(program& p) {
    auto& engine = p.get_engine();
    if (p.get_weight_streaming() || !is_supported(engine, p.get_config()) || reads_constants_from_host(p)) {
        return;
    }

    struct entry {
        data_node* node;
        memory::ptr mem;
    };
    std::map<std::string, std::vector<entry>> by_module;
    std::vector<std::string> module_order;
    std::set<std::string> host_modules;
    std::set<data_node*> visited;
    for (auto* consumer : p.get_processing_order()) {
        const auto key = module_key(consumer->id());
        if (key.empty()) {
            continue;
        }
        for (const auto& dep : consumer->get_dependencies()) {
            auto* data = exclusive_constant(dep.first);
            if (data == nullptr || !visited.insert(data).second) {
                continue;
            }
            auto memory = data->get_attached_memory_ptr();
            // Imported blobs may hold constants as sub-buffers of the mapped cache file; anything not on the device is a host source.
            const bool host = memory->get_allocation_type() != allocation_type::usm_device;
            auto& entries = by_module[key];
            if (entries.empty()) {
                module_order.push_back(key);
            }
            if (host) {
                host_modules.insert(key);
            }
            entries.push_back({data, std::move(memory)});
        }
    }

    const auto& config = p.get_config();
    const bool verbose = config.get_weights_streaming_verbose();

    std::map<std::string, size_t> module_bytes;
    std::vector<candidate> eligible;
    size_t total = 0;
    size_t streamable = 0;
    for (const auto& key : module_order) {
        size_t bytes = 0;
        for (const auto& e : by_module[key]) {
            bytes = (bytes + slot_alignment - 1) / slot_alignment * slot_alignment;
            bytes += e.mem->size();
        }
        module_bytes[key] = bytes;
        total += bytes;
        if (bytes >= min_unit_bytes) {
            eligible.push_back({key, bytes});
            streamable += bytes;
        }
    }
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>() || visited.count(&node->as<data>()) != 0) {
            continue;
        }
        const auto mem = node->as<data>().get_attached_memory_ptr();
        if (mem && (mem->get_allocation_type() == allocation_type::usm_device || is_host_view(*mem))) {
            total += mem->size();
        }
    }
    p.set_weight_streaming_sizes(streamable, min_budget(eligible, total));
    const uint64_t budget = resolve_budget(config, eligible, total);

    // A blob is reused with any budget and a percentage applies to the actual sizes, so the modules are chosen again.
    std::set<std::string> streamed_keys = host_modules;
    if (budget != 0 && (p.is_loaded_from_cache() || config.get_weights_streaming_budget() == 0)) {
        size_t current_streamed = 0;
        size_t current_largest = 0;
        for (const auto& key : host_modules) {
            current_streamed += module_bytes[key];
            current_largest = std::max(current_largest, module_bytes[key]);
        }
        if (total <= budget) {
            streamed_keys.clear();
        } else if (!eligible.empty()) {
            const auto best = select_modules(eligible, total, budget);
            OPENVINO_ASSERT(!best.modules.empty(),
                            "[GPU] ",
                            ov::intel_gpu::weights_streaming_budget.name(),
                            " of ",
                            budget,
                            " bytes is too small for the ",
                            total,
                            " bytes of constants, even streaming all ",
                            eligible.size(),
                            " modules needs a budget of at least ",
                            best.min_budget,
                            " bytes");
            const bool current_fits = !host_modules.empty() && device_bytes_with(total, current_streamed, current_largest, host_modules.size()) <= budget;
            if (!current_fits || current_streamed > best.streamed_bytes) {
                streamed_keys = best.modules;
            }
        }
        if (verbose) {
            std::cerr << "[GPU] weight streaming replan: constants=" << total << " budget=" << budget << " blob_units=" << host_modules.size()
                      << " streamed_units=" << streamed_keys.size() << std::endl;
        }
    }

    // Modules that are not streamed under the current budget go to device memory.
    bool moved = false;
    for (const auto& key : host_modules) {
        if (streamed_keys.count(key) != 0) {
            continue;
        }
        for (auto& e : by_module[key]) {
            if (is_host_view(*e.mem)) {
                e.mem = materialize(engine, p.get_stream(), *e.mem, allocation_type::usm_device);
                e.node->attach_memory(e.mem, false);
                const_cast<memory::ptr&>(e.node->get_primitive()->mem).reset();
                continue;
            }
            if (e.mem->get_allocation_type() != allocation_type::usm_host) {
                continue;
            }
            auto device = engine.allocate_memory(e.mem->get_layout(), allocation_type::usm_device, false);
            device->copy_from(p.get_stream(), *e.mem, 0, 0, e.mem->size(), false);
            e.node->attach_memory(device, false);
            const_cast<memory::ptr&>(e.node->get_primitive()->mem).reset();
            e.mem = device;
            moved = true;
        }
    }
    if (moved) {
        p.get_stream().finish();
    }

    auto streaming = std::make_shared<state>();
    std::vector<std::vector<entry>> modules;
    for (const auto& key : module_order) {
        if (streamed_keys.count(key) == 0) {
            continue;
        }
        modules.push_back(std::move(by_module[key]));
        streaming->units.push_back({key, {}, 0});
    }
    if (modules.empty()) {
        return;
    }

    OPENVINO_ASSERT(config.get_num_streams() == 1 && !config.get_record_replay(), "[GPU] Weight streaming requires one stream and no record/replay");

    // With weights_streaming_ssd_dir the units are read from a file there for every pass. Integrated GPUs (or
    // weights_streaming_ssd_direct) read into six host slots that the kernels use in place; discrete GPUs read
    // into pinned staging and copy to two device slots.
    const auto& ssd_dir = config.get_weights_streaming_ssd_dir();
    const char* file_dir = ssd_dir.empty() ? nullptr : ssd_dir.c_str();
    const bool direct = file_dir != nullptr && (engine.get_device_info().dev_type == device_type::integrated_gpu || config.get_weights_streaming_ssd_direct());

    std::vector<std::vector<size_t>> offsets(modules.size());
    size_t slot_bytes = 0;
    size_t streamed_bytes = 0;
    for (size_t u = 0; u < modules.size(); ++u) {
        auto& unit = streaming->units[u];
        for (auto& e : modules[u]) {
            unit.bytes = (unit.bytes + slot_alignment - 1) / slot_alignment * slot_alignment;
            offsets[u].push_back(unit.bytes);
            unit.bytes += e.mem->size();

            // Constants that are not in host memory yet get a host copy, so that the slot holds the only device copy.
            // The file is written from any memory, and the copies would only raise the peak.
            auto source = e.mem;
            if (file_dir == nullptr && source->get_allocation_type() != allocation_type::usm_host) {
                source = engine.allocate_memory(source->get_layout(), allocation_type::usm_host, false);
                source->copy_from(p.get_stream(), *e.mem, 0, 0, e.mem->size(), true);
            }
            unit.segments.push_back({source, offsets[u].back()});
            streaming->host_sources[e.node->id()] = source;
            streaming->unit_of_constant[e.node->id()] = u;
            streaming->offset_of_constant[e.node->id()] = offsets[u].back();
        }
        slot_bytes = std::max(slot_bytes, unit.bytes);
        streamed_bytes += unit.bytes;
    }
    p.get_stream().finish();

    size_t slot_count = modules.size() > 1 ? 2 : 1;
    if (file_dir != nullptr) {
        slot_bytes = (slot_bytes + slot_alignment - 1) / slot_alignment * slot_alignment;
        // Six direct slots let the reads of the next pass cover the tail of this one (lm_head); three left the SSD idle.
        slot_count = std::min<size_t>(modules.size(), direct ? 6 : 2);
    }
    const layout slot_layout{ov::PartialShape{static_cast<int64_t>(slot_bytes)}, data_types::u8, format::bfyx};
    for (size_t i = 0; i < slot_count; ++i) {
        streaming->slots.push_back(engine.allocate_memory(slot_layout, direct ? allocation_type::usm_host : allocation_type::usm_device, false));
    }
    if (slot_count == 2 && file_dir == nullptr) {
        ExecutionConfig copy_config;
        copy_config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        streaming->copy_stream = engine.create_stream(copy_config);
    }

    // Binding to the slots drops the device copies; the state keeps the slots and the host sources alive.
    for (size_t u = 0; u < modules.size(); ++u) {
        for (size_t i = 0; i < modules[u].size(); ++i) {
            auto& e = modules[u][i];
            auto view = engine.create_subbuffer(*streaming->slots[u % slot_count], e.mem->get_layout(), offsets[u][i]);
            streaming->views.push_back(view);
            e.node->attach_memory(memory::ptr(streaming, view.get()), false);
            const_cast<memory::ptr&>(e.node->get_primitive()->mem).reset();
        }
    }
    modules.clear();
    if (file_dir != nullptr) {
        streaming->file = make_file_source(p, *streaming, file_dir, direct, slot_bytes, config.get_weights_streaming_host_budget());
        const layout flag_layout{ov::PartialShape{64}, data_types::u8, format::bfyx};
        for (size_t i = 0; i < slot_count; ++i) {
            streaming->slot_done.push_back(engine.allocate_memory(flag_layout, allocation_type::usm_host, false));
            std::memset(streaming->slot_done.back()->buffer_ptr(), 0, 64);
        }
        streaming->slot_generation.assign(slot_count, 0);
    }

    size_t resident_bytes = 0;
    for (auto* node : p.get_processing_order()) {
        if (!node->is_type<data>() || streaming->unit_of_constant.count(node->id()) != 0) {
            continue;
        }
        const auto mem = node->as<data>().get_attached_memory_ptr();
        if (mem && mem->get_allocation_type() == allocation_type::usm_device) {
            resident_bytes += mem->size();
        }
    }
    const size_t device_bytes = resident_bytes + (direct ? 0 : slot_bytes * slot_count);
    if (verbose) {
        std::cerr << "[GPU] weight streaming packed: units=" << streaming->units.size() << " streamed_bytes=" << streamed_bytes << " slots=" << slot_count
                  << " slot_bytes=" << slot_bytes << " resident_bytes=" << resident_bytes << " device_bytes=" << device_bytes << " budget=" << budget
                  << " source="
                  << (file_dir == nullptr ? "host"
                      : direct            ? "file->host slots"
                                          : "file->staging->device slots")
                  << std::endl;
    }
    OPENVINO_ASSERT(budget == 0 || device_bytes <= budget,
                    "[GPU] Weight streaming needs ",
                    device_bytes,
                    " bytes of device memory for the constants, more than the budget of ",
                    budget);
    p.set_weight_streaming(std::move(streaming));
}

}  // namespace

memory::ptr state::export_source(const std::string& id, const layout& layout, engine& engine) {
    if (const auto it = host_sources.find(id); it != host_sources.end()) {
        return it->second;
    }
    const auto unit = unit_of_constant.find(id);
    if (!file || unit == unit_of_constant.end()) {
        return nullptr;
    }
    auto mem = engine.allocate_memory(layout, allocation_type::usm_host, false);
    const auto* src = file_exported_bytes(*file, unit->second, offset_of_constant.at(id));
    OPENVINO_ASSERT(src != nullptr, "[GPU] Weight streaming: no exported bytes for constant ", id);
    std::memcpy(mem->buffer_ptr(), src, mem->size());
    return mem;
}

void state::prepare(const std::vector<exec_node>& exec_order) {
    last_use.resize(slots.size());
    ready.resize(slots.size());
    prefetched.assign(slots.size(), false);
    std::map<size_t, std::string> last_user;
    std::vector<bool> seen(units.size(), false);
    std::optional<size_t> current;
    for (const auto& node : exec_order) {
        std::optional<size_t> unit;
        for (const auto& dep : node.dependencies) {
            const auto it = unit_of_constant.find(dep);
            if (it == unit_of_constant.end()) {
                continue;
            }
            OPENVINO_ASSERT(!unit || *unit == it->second, "[GPU] Weight streaming: node ", node.id, " uses constants of two streamed modules");
            unit = it->second;
        }
        if (!unit) {
            continue;
        }
        last_user[*unit] = node.id;
        if (unit == current) {
            continue;
        }
        // Slots are reused in order, so each module has to run as one contiguous block, in the order of the units.
        OPENVINO_ASSERT(!seen[*unit] && std::count(seen.begin(), seen.end(), true) == static_cast<std::ptrdiff_t>(*unit),
                        "[GPU] Weight streaming: module ",
                        units[*unit].key,
                        " is not executed as one block in order at node ",
                        node.id);
        seen[*unit] = true;
        triggers[node.id] = *unit;
        current = unit;
    }
    OPENVINO_ASSERT(std::all_of(seen.begin(),
                                seen.end(),
                                [](bool v) {
                                    return v;
                                }),
                    "[GPU] Weight streaming: not all streamed modules are used by the execution order");
    for (const auto& [unit, id] : last_user) {
        finals[id] = unit;
    }
}

event::ptr state::upload(size_t unit_index, memory& slot, stream& target) const {
    // The queue is in-order, so the event of the last copy covers the earlier ones.
    event::ptr last;
    for (const auto& s : units[unit_index].segments) {
        last = slot.copy_from(target, *s.host, 0, s.offset, s.host->size(), false);
    }
    return last;
}

void state::submit(size_t unit_index, stream& compute) {
    const auto slot = unit_index % slots.size();
    compute.flush();
    if (file) {
        ready[slot] = make_ready_event(compute);
        post_unit(*file, unit_index, slot, last_use[slot], ready[slot]);
        return;
    }
    if (last_use[slot]) {
        copy_stream->enqueue_barrier({last_use[slot]});
    }
    ready[slot] = upload(unit_index, *slots[slot], *copy_stream);
    OPENVINO_ASSERT(ready[slot], "[GPU] Weight streaming copy returned no event");
    copy_stream->flush();
}

void state::begin_pass(stream& compute) {
    OPENVINO_ASSERT(compute.get_queue_type() == QueueTypes::in_order, "[GPU] Weight streaming requires an in-order queue");
    if (asynchronous()) {
        for (size_t u = 0; u < std::min(slots.size(), units.size()); ++u) {
            if (prefetched[u]) {
                prefetched[u] = false;
            } else {
                submit(u, compute);
            }
        }
    }
}

void state::before_exec(const std::string& node_id, stream& compute) {
    const auto it = triggers.find(node_id);
    if (it == triggers.end()) {
        return;
    }
    if (file) {
        // The host waits instead of the queue: kernels queued behind an unset user event make the driver hold memory.
        wait_unit(*file, ready[it->second % slots.size()]);
    } else if (copy_stream) {
        compute.enqueue_barrier({ready[it->second % slots.size()]});
    } else {
        // The in-order compute queue puts the copy after the previous kernels.
        upload(it->second, *slots[0], compute);
    }
}

void state::after_exec(const std::string& node_id, stream& compute) {
    if (!asynchronous()) {
        return;
    }
    const auto it = finals.find(node_id);
    if (it == finals.end()) {
        return;
    }
    const auto unit_index = it->second;
    const auto slot = unit_index % slots.size();
    if (file) {
        auto& generation = slot_generation[slot];
        generation = generation == 255 ? 1 : generation + 1;
        slot_done[slot]->fill(compute, generation, {}, false);
        last_use[slot] = make_flag_event(slot_done[slot], generation);
    } else {
        last_use[slot] = compute.enqueue_marker({}, true);
    }
    OPENVINO_ASSERT(last_use[slot], "[GPU] Weight streaming: no compute marker");
    if (unit_index + slots.size() < units.size()) {
        submit(unit_index + slots.size(), compute);
    } else if (file && slots[0]->get_allocation_type() == allocation_type::usm_device) {
        // The staging reader has read ahead into the next pass; posting its first units now lets their copies overlap the
        // tail of this pass. The reader takes the units in post order, so they are posted in unit order after the last one.
        if (unit_index + 1 == units.size()) {
            for (size_t next = 0; next < std::min(slots.size(), units.size()); ++next) {
                submit(next, compute);
                prefetched[next] = true;
            }
        }
    } else if (!prefetched[slot]) {
        // Unit `slot` of the next pass maps to this slot; constants do not change between passes. Direct file reads take
        // posts in any order, so this keeps the SSD busy through the tail of the pass.
        submit(slot, compute);
        prefetched[slot] = true;
    }
}

}  // namespace cldnn::weight_streaming
