// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

// Constants of a model matched by weights_streaming_host_model_match from this size on are read in place from host memory.
inline constexpr size_t min_host_model_constant_bytes = 4096;

// Internal, for comparing unit granularities: OV_GPU_WEIGHTS_STREAMING_LAYER_UNITS=1 streams whole decoder layers.
inline bool layer_units() {
    static const bool enabled = [] {
        const char* value = std::getenv("OV_GPU_WEIGHTS_STREAMING_LAYER_UNITS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

// Module part of an id, from the path component before the decoder layer list up to the first '/', e.g.
// "fc:self.model.language_model.layers.3.mlp.up_proj/aten::linear/MatMul" -> "language_model.layers.3.mlp.up_proj".
// Layer lists: layers.<N> (Llama, Qwen, Mistral, Phi, OPT, ChatGLM), h.<N> (GPT-2, Falcon, Bloom), blocks.<N> (MPT),
// blk.<N> (GGUF frontend, e.g. "MatMul_174_blk.0.ffn_gate" -> "blk.0.ffn_gate").
// Returns an empty string for ids outside decoder layers.
inline std::string module_key(const std::string& id) {
    const size_t end = std::min(id.find('/'), id.size());
    size_t layer = std::string::npos;
    size_t layer_end = end;
    for (const std::string tag : {"layers.", "h.", "blocks.", "blk."}) {
        for (size_t pos = id.find(tag); pos < end; pos = id.find(tag, pos + 1)) {
            const bool starts_component = pos == 0 || id[pos - 1] == '.' || id[pos - 1] == ':' || id[pos - 1] == '_';
            size_t digits = pos + tag.size();
            while (digits < end && std::isdigit(static_cast<unsigned char>(id[digits]))) {
                ++digits;
            }
            if (starts_component && digits > pos + tag.size() && (digits == end || id[digits] == '.')) {
                if (pos < layer) {
                    layer = pos;
                    layer_end = digits;
                }
                break;
            }
        }
    }
    if (layer == std::string::npos) {
        return {};
    }
    size_t begin = layer;
    if (layer > 1 && id[layer - 1] == '.') {
        const auto separator = id.find_last_of(".:", layer - 2);
        begin = separator == std::string::npos ? 0 : separator + 1;
    }
    return id.substr(begin, (layer_units() ? layer_end : end) - begin);
}

// A budget is set in bytes or as a percentage below 100.
inline bool requested(const ExecutionConfig& config) {
    return config.get_weights_streaming_budget() != 0 || config.get_weights_streaming_budget_percent() < 100;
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

// Smallest budget that fits `total` bytes of constants; `total` itself without candidates.
size_t min_budget(const std::vector<candidate>& eligible, size_t total);

// Budget in bytes for `total` bytes of constants, 0 when streaming is not requested. A percentage keeps that share of the
// streamable modules in device memory, but never less than the minimal working set.
uint64_t resolve_budget(const ExecutionConfig& config, const std::vector<candidate>& eligible, size_t total);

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

    // Streamed units live in a file and are read from the SSD every pass (weights_streaming_ssd_dir).
    struct file_source;

    std::vector<unit> units;
    std::map<std::string, size_t> unit_of_constant;   // data node id -> index in units
    std::map<std::string, size_t> offset_of_constant;  // data node id -> offset in its unit
    std::map<std::string, memory::ptr> host_sources;  // data node id -> host memory with the original bytes
    std::vector<memory::ptr> slots;
    std::vector<memory::ptr> views;  // sub-buffers of the slots bound to the data nodes
    stream::ptr copy_stream;
    std::shared_ptr<file_source> file;
    // Per slot: host byte that the compute queue fills with slot_generation once the slot is no longer read (file mode).
    std::vector<memory::ptr> slot_done;
    std::vector<uint8_t> slot_generation;
    // The streamed units are read from the imported blob file; nothing refers to the blob mapping any more.
    bool reads_blob_file = false;

    // Finds the first and the last node that uses each unit; must be called once before the first pass.
    void prepare(const std::vector<exec_node>& exec_order);
    // Host memory with the bytes of a streamed constant for export; nullptr for constants that are not streamed.
    memory::ptr export_source(const std::string& id, const layout& layout, engine& engine);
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

    bool asynchronous() const {
        return copy_stream != nullptr || file != nullptr;
    }

    std::map<std::string, size_t> triggers;  // node id -> unit that must be resident before the node runs
    std::map<std::string, size_t> finals;    // node id -> unit that is no longer read after the node
    std::vector<event::ptr> last_use;
    std::vector<event::ptr> ready;
    std::vector<bool> prefetched;  // unit of the next pass already submitted at the end of this one
};

// Decoder modules whose constants are placed in host memory; their folded constants have to stay there too.
std::set<std::string> streamed_modules(program& p);

// Binds every streamed module to the shared slots. Does nothing when no decoder module has constants in host memory.
void pack(program& p);

// PoC file mode: streamed constants reference the model data on the host until pack() writes them to the file.
inline bool is_host_view(const memory& mem) {
    return mem.get_allocation_type() == allocation_type::unknown && mem.size() > 0;
}

// New memory of the given type with the bytes of `source`, which may be a host view.
memory::ptr materialize(engine& engine, stream& stream, memory& source, allocation_type type);

}  // namespace weight_streaming
}  // namespace cldnn
