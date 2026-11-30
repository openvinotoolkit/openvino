// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"

namespace cldnn {

struct program;

// Weight streaming keeps the weights of selected decoder layer modules in pinned host memory and copies each module into
// a shared device slot right before its first use. With more than one module the copies run on a separate in-order queue
// into two alternating slots, so module i + 2 is loaded while modules i and i + 1 compute.
namespace weight_streaming {

// Modules smaller than this stay resident; below ~1 MiB the host to device copy no longer reaches the full bandwidth.
inline constexpr size_t min_unit_bytes = 1024 * 1024;

// Module part of an id such as "...language_model.layers.3.mlp.up_proj/aten::linear/MatMul" -> "3.mlp.up_proj".
// Returns an empty string for ids outside decoder layers.
inline std::string module_key(const std::string& id) {
    constexpr char tag[] = "language_model.layers.";
    const auto pos = id.find(tag);
    if (pos == std::string::npos) {
        return {};
    }
    const auto begin = pos + sizeof(tag) - 1;
    const auto end = id.find('/', begin);
    return id.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
}

// Streaming needs constants in device memory and the cross-queue events of the OpenCL runtime. Integrated GPUs take the
// same flow when a budget is set, although device and host memory are the same there.
bool is_supported(engine& engine, const ExecutionConfig& config);

// Constants go to usm_device: on engines that keep them there anyway, and on an integrated GPU with a budget.
bool device_constants(engine& engine, const ExecutionConfig& config);

struct candidate {
    std::string key;
    size_t bytes = 0;
};

struct selection {
    std::set<std::string> modules;  // empty when no choice fits the budget
    size_t streamed_bytes = 0;
    size_t slot_bytes = 0;    // size of the largest streamed module
    size_t device_bytes = 0;  // estimated device memory of all constants including the slots
    size_t min_budget = 0;    // smallest budget for which any choice of modules fits; 0 without candidates
};

// Device bytes of all constants when the given modules (their sizes in `streamed`) are streamed through shared slots.
inline size_t device_bytes_with(size_t total, size_t streamed_bytes, size_t largest, size_t count) {
    return total - streamed_bytes + largest * (count > 1 ? 2 : 1);
}

// Chooses the modules to stream so that `total` bytes of constants fit into the budget (1% headroom): the plan that copies
// the fewest bytes per pass, with the streamed modules spread evenly over the execution order of `eligible`.
selection select_modules(const std::vector<candidate>& eligible, size_t total, uint64_t budget);

struct state {
    struct segment {
        memory::ptr host;
        size_t offset = 0;
    };
    struct unit {
        std::string key;
        std::vector<segment> segments;
        size_t bytes = 0;
    };
    struct exec_node {
        std::string id;
        std::vector<std::string> dependencies;
    };

    std::vector<unit> units;
    std::map<std::string, size_t> unit_of_constant;   // data node id -> index in units
    std::map<std::string, memory::ptr> host_sources;  // data node id -> host memory with the original bytes
    std::array<memory::ptr, 2> slots;                 // slots[1] is empty when there is a single unit
    std::vector<memory::ptr> views;                   // sub-buffers of the slots bound to the data nodes
    stream::ptr copy_stream;

    // Finds the first and the last node that uses each unit; must be called once before the first pass.
    void prepare(const std::vector<exec_node>& exec_order);
    bool is_prepared() const {
        return !triggers.empty();
    }
    // The three calls below bracket one execution of the network on the compute stream.
    void begin_pass(stream& compute);
    void before_exec(const std::string& node_id, stream& compute);
    void after_exec(const std::string& node_id, stream& compute);

private:
    void submit(size_t unit_index, stream& compute);
    event::ptr upload(size_t unit_index, memory& slot, stream& target) const;

    std::map<std::string, size_t> triggers;  // node id -> unit that must be resident before the node runs
    std::map<std::string, size_t> finals;    // node id -> unit that is no longer read after the node
    std::array<event::ptr, 2> last_use;
    std::array<event::ptr, 2> ready;
};

// Decoder modules whose constants are placed in host memory; their folded constants have to stay there too.
std::set<std::string> streamed_modules(program& p);

// Binds every streamed module to the shared slots. Does nothing when no decoder module has constants in host memory.
void pack(program& p);

}  // namespace weight_streaming
}  // namespace cldnn
