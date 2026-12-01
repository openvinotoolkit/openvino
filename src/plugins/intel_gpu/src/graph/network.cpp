// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/graph/network.hpp"
#include <iostream>
#include <mutex>

#include "alias_oracle.h"
#include "class_lifetime.h"
#include "exec_axis.h"

#include <algorithm>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stack>
#include <string>
#ifndef NDEBUG
#include <unordered_map>
#endif
#include <unordered_set>
#include <utility>
#include <vector>

#include "condition_inst.h"
#include "convolution_inst.h"
#include "debug_helper.hpp"
#include "deconvolution_inst.h"
#include "fully_connected_inst.h"
#include "assign_inst.h"
#ifdef GPU_DEBUG_CONFIG
#include "concatenation_inst.h"
#include "data_inst.h"
#endif
#include "input_layout_inst.h"
#include "runtime_concat_order.h"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/graph/serialization/map_serializer.hpp"
#include "intel_gpu/plugin/output_memory_block.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/lora.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/primitives/permute.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/error_handler.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "kv_cache_inst.h"
#include "mutable_data_inst.h"
#include "openvino/util/env_util.hpp"
#include "paged_attention_inst.h"
#include "primitive_inst.h"
#include "program_dump_graph.h"
#include "program_helpers.h"
#include "read_value_inst.h"
#include "reshape_inst.h"
#include "stateless_kv_inst.h"
#include "to_string_utils.h"
#ifdef ENABLE_MLIR_FOR_GPU
#    include "plugin/transformations/mlir/interface/gpu_runtime.hpp"
#endif
#ifdef GPU_DEBUG_CONFIG
#    include <sys/stat.h>

#    include <chrono>
#    include <filesystem>
#    include <fstream>
#    include <thread>
#endif

namespace cldnn {
namespace {

// Check if layouts are the same after expanding the lower-rank shape with ones
bool compare_expanded_layout(layout left, layout right) {
    auto left_shape = left.get_partial_shape();
    auto right_shape = right.get_partial_shape();

    // Fall back to strict equality for dynamic shapes
    if (left_shape.rank().is_dynamic() || right_shape.rank().is_dynamic()) {
        return left == right;
    }

    const size_t max_rank = std::max(left_shape.size(), right_shape.size());
    auto expand_with_trailing_ones = [max_rank](ov::PartialShape& shape) {
        while (shape.size() < max_rank) {
            shape.push_back(ov::Dimension(1));
        }
    };
    expand_with_trailing_ones(left_shape);
    expand_with_trailing_ones(right_shape);

    left.set_partial_shape(left_shape);
    right.set_partial_shape(right_shape);

    return left == right;
}

#ifdef GPU_DEBUG_CONFIG
void dump_perf_data_raw(std::string dump_path, bool per_iter_mode, const std::list<std::shared_ptr<primitive_inst>>& exec_order) {
    auto layouts_to_str = [](const std::vector<layout>& layouts) -> std::string {
        std::stringstream s;
        for (size_t i = 0; i < layouts.size(); i++) {
            s << layouts[i].to_short_string();
            if (i != layouts.size() - 1) {
                s << ";";
            }
        }
        return s.str();
    };

    const std::string perf_raw_csv_header = per_iter_mode ? "prim_id,prim_type,stage,net_in_shapes,in_shapes,out_shapes,impl,iter,time_usec\n"
                                                          : "prim_id,prim_type,stage,net_in_shapes,in_shapes,out_shapes,impl,iters,time_usec\n";
    std::ofstream of(dump_path);
    if (of.is_open()) {
        of << perf_raw_csv_header;
        for (const auto& inst : exec_order) {
            auto prim_id = inst->id();
            const auto& perf_data = inst->get_profiling_data();
            const auto& perf_info = inst->get_profiling_info();
            std::vector<size_t> sorted_entries;
            std::transform(perf_data.begin(), perf_data.end(), std::back_inserter(sorted_entries), [](const std::pair<size_t, std::tuple<int64_t, size_t>>& e) {
                return e.first;
            });
            std::sort(sorted_entries.begin(), sorted_entries.end(), [&](size_t a, size_t b) -> bool {
                const auto& a_info = perf_info.at(a);
                const auto& b_info = perf_info.at(b);

                if (a_info.stage != b_info.stage) {
                    return static_cast<std::underlying_type<instrumentation::pipeline_stage>::type>(a_info.stage) <
                           static_cast<std::underlying_type<instrumentation::pipeline_stage>::type>(b_info.stage);
                }

                if (a_info.cache_hit != b_info.cache_hit) {
                    return a_info.cache_hit;
                }

                if (a_info.memalloc_info != b_info.memalloc_info) {
                    return a_info.memalloc_info.length() < b_info.memalloc_info.length();
                }

                size_t total_out_size_a = 0;
                size_t total_out_size_b = 0;
                for (const auto& ol : a_info.output_layouts) {
                    total_out_size_a += ol.count();
                }
                for (const auto& ol : b_info.output_layouts) {
                    total_out_size_b += ol.count();
                }
                return total_out_size_a < total_out_size_b;
            });
            for (auto& hash : sorted_entries) {
                const auto& key = perf_info.at(hash);
                const auto& entry = perf_data.at(hash);
                const auto& time = std::get<0>(entry);
                auto num_iters = per_iter_mode ? key.iteration_num : std::get<1>(entry);
                int64_t time_avg = per_iter_mode ? time : time / num_iters;
                std::string net_in_l_str = layouts_to_str(key.network_input_layouts);
                std::string in_l_str = layouts_to_str(key.input_layouts);
                std::string out_l_str = layouts_to_str(key.output_layouts);
                std::string stage_suffix;
                if (key.cache_hit) {
                    stage_suffix += " (cache_hit) ";
                }
                if (!key.memalloc_info.empty()) {
                    stage_suffix += " (" + key.memalloc_info + ") ";
                }
                of << prim_id << "," << inst->desc()->type_string() << "," << key.stage << stage_suffix << "," << net_in_l_str << "," << in_l_str << ","
                   << out_l_str << "," << (key.stage == instrumentation::pipeline_stage::inference ? key.impl_name : "undef") << "," << num_iters << ","
                   << time_avg << "\n";
            }
        }
    }
}

// Dumps a per-primitive averaged execution time CSV with the same schema as
// benchmark_app --report_type average_counters and the CPU plugin's
// OV_CPU_AVERAGE_COUNTERS feature, so that aggregate-average-counters.py and
// other tooling can be reused across plugins.
void dump_average_counters(std::string dump_path, uint32_t net_id, const std::list<std::shared_ptr<primitive_inst>>& exec_order) {
    if (dump_path.empty()) {
        return;
    }

    std::filesystem::path file_name{dump_path};
    file_name += "_" + std::to_string(net_id) + ".csv";
    std::ofstream file(file_name);
    if (!file.is_open()) {
        return;
    }

    const std::string header = "layerName;execStatus;layerType;execType;realTime (ms);cpuTime (ms);";
    file << header << "\n";

    auto to_ms = [](uint64_t value_us) {
        return static_cast<double>(std::chrono::microseconds(value_us).count()) / 1000.0;
    };

    uint64_t total_us = 0;

    for (const auto& inst : exec_order) {
        if (inst->is_constant()) {
            continue;
        }

        // Aggregate inference-stage entries only, mirroring the CPU plugin which
        // reports just the executed-kernel time. Other GPU pipeline stages
        // (shape_inference, set_arguments, memory_allocation, ...) are host-side
        // overhead that has no CPU-plugin counterpart.
        const auto& perf_data = inst->get_profiling_data();
        const auto& perf_info = inst->get_profiling_info();
        uint64_t prim_total_us = 0;
        size_t prim_total_iters = 0;
        std::string impl_name;
        size_t max_iters_for_impl = 0;
        for (const auto& kv : perf_data) {
            const auto& key = perf_info.at(kv.first);
            if (key.stage != instrumentation::pipeline_stage::inference) {
                continue;
            }
            const auto cur_time = static_cast<uint64_t>(std::get<0>(kv.second));
            const auto cur_iters = std::get<1>(kv.second);
            prim_total_us += cur_time;
            prim_total_iters += cur_iters;
            // For dynamic shapes a primitive may have multiple inference entries
            // (one per shape). Pick the impl_name that ran the most iterations
            // as the representative execType.
            if (cur_iters > max_iters_for_impl) {
                max_iters_for_impl = cur_iters;
                impl_name = key.impl_name;
            }
        }

        const uint64_t avg_us = prim_total_iters > 0 ? prim_total_us / prim_total_iters : 0;
        const std::string status = avg_us > 0 ? "EXECUTED" : "NOT_RUN";
        const auto cpu_time = to_ms(avg_us);
        const auto real_time = cpu_time;

        file << inst->id() << ";" << status << ";" << inst->desc()->type_string() << ";" << impl_name << ";" << real_time << ";" << cpu_time << ";" << "\n";

        total_us += avg_us;
    }

    const auto total_ms = to_ms(total_us);
    file << "Total;;;;" << total_ms << ";" << total_ms << ";\n";
}

#else
void dump_perf_data_raw(std::string, bool per_iter_mode, const std::list<std::shared_ptr<primitive_inst>>&) {}
void dump_average_counters(std::string, uint32_t, const std::list<std::shared_ptr<primitive_inst>>&) {}
#endif
}  // namespace

static uint32_t get_unique_net_id() {
    static std::atomic<uint32_t> id_gen{0};
    return ++id_gen;
}

/*
Network will always have net_id = 0 when it will be cldnn internal micronetwork (created i.e by propagate_constants
opt pass).
*/
network::network(program::ptr program, stream::ptr stream, bool is_internal, bool is_primary_stream)
    : _program(program),
      _engine(program->get_engine()),
      _stream(stream),
      _memory_pool(new memory_pool(program->get_engine(), program->get_config())),
      _internal(is_internal),
      _is_primary_stream(is_primary_stream),
      _enable_profiling(program->get_config().get_enable_profiling()),
      _reset_arguments(true),
      _shape_predictor(new ShapePredictor(&program->get_engine(), program->get_config().get_shape_predictor_settings())) {
    if (!_internal) {
        net_id = get_unique_net_id();
    }

    calculate_weights_cache_capacity();
    allocate_primitives();
    configure_primitives_second_output();
    build_insts_deps();
    build_exec_order();
    validate_primitives();
    preallocate_shape_info_buffers();
    add_default_output_chains();
    prepare_record_replay();
#ifdef ENABLE_MLIR_FOR_GPU
    if (ov::intel_gpu::mlir::MLIRGpuRuntime::create) {
        _gc_runtime = ov::intel_gpu::mlir::MLIRGpuRuntime::create(*_stream, _engine);
    }
#endif
    // Phase 0.5b: arm the runtime alias oracle (report only). Imported programs have no analysis and are skipped with a reason.
    if (_program->get_config().get_enable_alias_shadow_validation()) {
        _alias_oracle_report = std::make_unique<alias_oracle_report>();
        const auto* vr = _program->get_alias_validation_report();
        if (_internal) {
            _alias_oracle_report->skipped_reason = "internal";
        } else if (_program->is_body_program()) {
            _alias_oracle_report->skipped_reason = "body";
        } else if (_program->get_alias_analysis() == nullptr || vr == nullptr || !vr->ran) {
            _alias_oracle_report->skipped_reason = "no_analysis";
        } else {
            _alias_oracle_pending = true;
        }
    }
}

network::network(program::ptr program, bool is_internal, bool is_primary_stream)
    : network(program, program->get_engine().create_stream(program->get_config()), is_internal, is_primary_stream) {}

network::network(engine& engine,
                 const topology& topo,
                 const ExecutionConfig& config,
                 bool is_internal,
                 std::shared_ptr<ov::threading::IStreamsExecutor> task_executor)
    : network(program::build_program(engine, topo, config, task_executor, is_internal), is_internal, true) {}

network::network(engine& engine,
                 const std::set<std::shared_ptr<program_node>>& nodes,
                 const ExecutionConfig& config,
                 std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                 bool is_internal)
    : network(program::build_program(engine, nodes, config, task_executor, is_internal), is_internal, true) {}

network::network(program::ptr program, uint16_t stream_id)
    : network(program, program->get_engine().create_stream(program->get_config()), false, stream_id == 0) {}

network::network(program::ptr program, stream::ptr stream, uint16_t stream_id) : network(program, stream, false, stream_id == 0) {}

network::~network() {
    if (_program != nullptr) {
        _program->cancel_compilation_context();
    }

    // Clear the command queue to prevent errors caused by remaining tasks.
    if (_stream != nullptr) {
        _stream->finish();
    }

    _memory_pool->clear_pool_for_network(net_id);
    std::string dump_path = GPU_DEBUG_VALUE_OR(get_config().get_dump_profiling_data_path(), "");

    GPU_DEBUG_IF(!dump_path.empty()) {
        dump_perf_data_raw(dump_path + "/perf_raw" + std::to_string(net_id) + ".csv", false, _exec_order);
    }
    std::string avg_counters_path = GPU_DEBUG_VALUE_OR(get_config().get_average_counters(), "");
    GPU_DEBUG_IF(!avg_counters_path.empty()) {
        dump_average_counters(avg_counters_path, net_id, _exec_order);
    }
}

network::ptr network::allocate_network(stream::ptr stream, program::ptr program, bool is_internal, bool is_primary_stream) {
    return std::make_shared<network>(program, stream, is_internal, is_primary_stream);
}

network::ptr network::allocate_network(engine& engine, program::ptr program, bool is_internal, bool is_primary_stream) {
    auto stream = engine.create_stream(program->get_config());
    return std::make_shared<network>(program, stream, is_internal, is_primary_stream);
}

network::ptr network::build_network(engine& engine,
                                    const topology& topology,
                                    const ExecutionConfig& config,
                                    std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                                    bool is_internal) {
    return std::make_shared<network>(engine, topology, config, is_internal, task_executor);
}

network::ptr network::build_network(engine& engine,
                                    const std::set<std::shared_ptr<program_node>>& nodes,
                                    const ExecutionConfig& config,
                                    std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                                    bool is_internal) {
    return std::make_shared<network>(engine, nodes, config, task_executor, is_internal);
}

void network::validate_primitives() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("validate_primitives");
    for (const auto& prim : _exec_order) {
        prim->validate();
    }
}

void network::preallocate_shape_info_buffers() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("preallocate_shape_info_buffers");
    int64_t sum = 0;

    /* Use 512 byte alignment for performance */
    const int alignment = 512;

    for (const auto& prim : _exec_order) {
        const auto& node = prim->get_node();
        int64_t shape_elements = align_to(node.get_total_shape_info_size(), alignment);
        sum += shape_elements;
    }

    if (sum == 0) {
        return;
    }

    auto& engine = get_engine();
    _shape_info_ptr = engine.allocate_memory(layout{{sum}, data_types::i32, format::bfyx}, false);
    size_t offset = 0;
    for (const auto& prim : _exec_order) {
        const auto& node = prim->get_node();
        const int64_t shape_elements = node.get_total_shape_info_size();

        if (shape_elements == 0) {
            continue;
        }

        auto new_mem = engine.create_subbuffer(*_shape_info_ptr, layout{{shape_elements}, data_types::i32, format::bfyx}, offset);
        prim->set_shape_info_memory(new_mem);

        offset += align_to(shape_elements, alignment) * sizeof(int32_t);
    }
}

void network::set_arguments() {
    if (!_reset_arguments) {
        return;
    }

    for (const auto& prim : _exec_order) {
        if (!prim->is_dynamic()) {
            bool can_set_args = true;
            for (const auto& dep : prim->dependencies()) {
                if (prim->is_output() && prim->type() == reorder::type_id() && dep.first->type() == stateless_kv::type_id()) {
                    can_set_args = false;
                    break;
                }
                // Skip set args for nodes with dynamic & optimized_out dependency
                // This is needed to handle dynamic -> static cases like
                // (dynamic) -> reshape -> (static) -> some_op
                // In that case some_op is static and we may want to set arguments once,
                // but dynamic optimized out reshape means that output buffer of reshape is unavailable
                // and attempt to set args will fail.

                // (dynamic) -> static optimizable reshape -> static optimizable reshape -> some_op
                // In that case, it is a limit about second reshape.
                auto prim = dep.first->get_impl_params()->desc;
                if (dep.first->can_be_optimized() &&
                    (dep.first->is_dynamic() || dep.first->output_memory_ptr() == nullptr || prim->type == read_value::type_id())) {
                    can_set_args = false;
                }
            }

            if (can_set_args) {
                prim->set_arguments();
            }
        }
    }
    _reset_arguments = false;
}

void network::reset_execution(bool wait) {
    if (wait) {
        get_stream().finish();
    }
}

event::ptr network::set_input_data(const primitive_id& id, memory::ptr data, bool need_to_check_memory_to_set) {
    GPU_DEBUG_TRACE_DETAIL << "Set input " << id << " " << data->get_layout().to_short_string() << std::endl;
    auto primitive_inst = find_primitive(id);

    if (primitive_inst->type() != input_layout::type_id()) {
        CLDNN_ERROR_MESSAGE(id, "primitive " + id + " is not an input");
    }
    auto input = std::static_pointer_cast<input_layout_inst>(primitive_inst);
    const auto prev_mem = input->output_memory_ptr();
    const bool was_unallocated = !prev_mem;
    auto ev = input->set_data(data, need_to_check_memory_to_set);

    const auto new_mem = input->output_memory_ptr();
    const bool same_buffer = prev_mem && new_mem &&
                             get_engine().is_the_same_buffer(*prev_mem, *new_mem) &&
                             compare_expanded_layout(prev_mem->get_layout(), new_mem->get_layout());
    if (!same_buffer)
        invalidate_recording();

    if (was_unallocated) {
        // The initial set_arguments() skipped nodes whose dep buffer was null —
        // force a fresh rebind now that the buffer is available.
        _reset_arguments = true;
    }

    // Update the shared mem type hint for the surfaces lock fast-path in execute().
    // We deduplicate by type value to prevent unbounded growth across inferences.
    // Note: this vector is a conservative hint - false positives (stale surface types
    // after input memory switches back to non-surface) are harmless since execute()
    // re-checks live memory state when building in_out_mem.
    // TODO: possibly remove or redesign _in_out_shared_mem_types solution
    if (input->output_memory_ptr()) {
        const auto in_mem_type = input->output_memory_ptr()->get_internal_params().mem_type;
        if (std::find(_in_out_shared_mem_types.begin(), _in_out_shared_mem_types.end(), in_mem_type) == _in_out_shared_mem_types.end()) {
            _in_out_shared_mem_types.push_back(in_mem_type);
        }
    }

    return ev;
}

void network::add_default_output_chains() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("add_default_output_chains");
    for (const auto& slot : get_output_slots()) {
        auto inst = slot.inst;
        _output_chains.emplace(slot.endpoint_id, build_output_chain(inst, false, slot.port, &_output_chain_ports[slot.endpoint_id]));
    }
}

const std::vector<network_output_slot>& network::get_output_slots() const {
    if (_output_slots_built_for == _outputs.size()) {
        return _output_slots;
    }
    _output_slots.clear();
    if (_program != nullptr) {
        for (const auto& ep : _program->get_effective_output_endpoints()) {
            auto it = _primitives.find(ep.target_id);
            if (it != _primitives.end()) {
                _output_slots.push_back({ep.endpoint_id, it->second, ep.target_port});
            }
        }
    }
    // output instances that no endpoint describes (e.g. outputs propagated through mutable_data) keep the legacy contract: id of the node, port 0
    for (const auto& inst : _outputs) {
        const bool covered = std::any_of(_output_slots.begin(), _output_slots.end(), [&](const network_output_slot& s) {
            return s.inst == inst;
        });
        if (!covered) {
            _output_slots.push_back({inst->id(), inst, 0});
        }
    }
    _output_slots_built_for = _outputs.size();
    return _output_slots;
}

std::shared_ptr<primitive_inst> network::find_output_instance(const primitive_id& id) const {
    for (const auto& slot : get_output_slots()) {
        if (slot.endpoint_id == id) {
            return slot.inst;
        }
    }
    return find_primitive(id);
}

void network::calculate_weights_cache_capacity() {
    auto get_buffer_size = [](const program_node& node) {
        size_t weights_size = 0;
        auto get_size = [](const layout& layout) {
            return layout.is_dynamic() ? 0 : layout.bytes_count();
        };

#define is_weightable(T) node.is_type<T>() && node.as<T>().weights().is_constant()
        if (node.is_type<data>()) {
            weights_size = get_size(node.get_output_layout());
        } else if (is_weightable(fully_connected)) {
            weights_size = get_size(node.as<fully_connected>().weights().get_output_layout());
        } else if (is_weightable(convolution)) {
            weights_size = get_size(node.as<convolution>().weights().get_output_layout());
        } else if (is_weightable(deconvolution)) {
            weights_size = get_size(node.as<deconvolution>().weights().get_output_layout());
        }
#undef is_weightable

        return weights_size;
    };

    size_t total_const_size = 0;
    size_t weights_const_size = 0;
    size_t required_mem_size = 0;
    for (auto* node : _program->get_processing_order()) {
        if (node->is_type<fully_connected>() || node->is_type<convolution>() || node->is_type<deconvolution>()) {
            weights_const_size += get_buffer_size(*node);
        } else if (node->is_type<data>()) {
            total_const_size += get_buffer_size(*node);
        }
    }

    // Sum all weights constants for each stream
    required_mem_size += weights_const_size * get_config().get_num_streams();
    // Add all other constants (shared between streams)
    required_mem_size += total_const_size - weights_const_size;

    if (required_mem_size != 0) {
        const size_t required_weights_cache_capacity = 3;
        const size_t max_device_mem_size = _engine.get_device_info().max_global_mem_size;
        const size_t max_weights_cache_capacity = max_device_mem_size / required_mem_size;

        if (max_weights_cache_capacity > 1) {
            _weights_cache_capacity = std::min(max_weights_cache_capacity, required_weights_cache_capacity);
        }
    }
}

std::vector<primitive_inst*> network::build_output_chain(std::shared_ptr<primitive_inst>& p_inst,
                                                         bool is_remote,
                                                         size_t port,
                                                         std::unordered_map<const primitive_inst*, size_t>* chain_ports) {
    std::vector<primitive_inst*> chain;
    // UIA-3a-ii: every candidate carries the output port that is followed through it (the data dependency edge names the port of its producer), so a Result
    // behind a view of port k of a multi-output producer binds port k of that producer and not port 0. Single-output chains follow port 0 as before.
    std::unordered_map<const primitive_inst*, size_t> local_ports;
    auto& ports = chain_ports != nullptr ? *chain_ports : local_ports;
    auto note_port = [&](const primitive_inst* inst, size_t p) {
        if (p != 0) {
            ports.emplace(inst, p);
        }
    };
    std::stack<std::pair<const primitive_inst*, size_t>> candidates;
    auto& eng = get_engine();

    // UIA-3b-rem (S-A2, deviation 10): shadow check only. The chain is built from the runtime buffers (is_the_same_buffer) and stays that way; in a
    // unified_active program every member the main traversal adds (mutable_data chains excluded) is expected to live in the storage class of the
    // output tensor. A foreign member is counted (Debug only), never thrown: OC-1 (an unallocated dynamic output pulls in shape dependencies) makes
    // the count non-zero on legitimate graphs.
    const storage_graph* shadow_sg = nullptr;
    const storage_class* shadow_cls = nullptr;
#ifndef NDEBUG
    if (_program != nullptr) {
        shadow_sg = _program->get_storage_graph();
        if (shadow_sg != nullptr && shadow_sg->unified_active()) {
            shadow_cls = shadow_sg->class_of(p_inst->get_node(), static_cast<int32_t>(port));
        } else {
            shadow_sg = nullptr;
        }
    }
#endif
    auto shadow_check = [&](const primitive_inst* inst, size_t inst_port) {
        if (shadow_sg == nullptr || shadow_cls == nullptr) {
            return;
        }
        if (shadow_sg->class_of(inst->get_node(), static_cast<int32_t>(inst_port)) != shadow_cls) {
            ++_output_chain_foreign_members;
            GPU_DEBUG_LOG << "[UIA-3b-rem] output chain member " << inst->id() << " port " << inst_port
                          << " is not in the storage class of the output tensor" << std::endl;
        }
    };

    const auto& mem_orig = p_inst->output_memory_ptr(port);

    auto add_mdata_chain = [&](primitive_inst* p_inst) {
        auto* mdata_ptr = dynamic_cast<mutable_data_inst*>(p_inst);
        if (!mdata_ptr) {
            return;
        }
        // special handling for mutable data, which can share
        // its attached memory with both its inputs and outputs
        for (const auto& dep : p_inst->dependencies()) {
            // check dependencies
            if (dep.first->outputs_allocated() && mem_orig && eng.is_the_same_buffer(*mem_orig, dep.first->output_memory())) {
                chain.push_back(const_cast<primitive_inst*>(dep.first));
            }
            // then second order dependencies
            for (const auto& second_dep : dep.first->dependencies()) {
                if (second_dep.first->outputs_allocated() && mem_orig && eng.is_the_same_buffer(*mem_orig, second_dep.first->output_memory())) {
                    chain.push_back(const_cast<primitive_inst*>(second_dep.first));
                }
            }
        }

        // then users
        const auto& user_ids = mdata_ptr->get_user_ids();
        for (const auto& id : user_ids) {
            auto* usr_prim = get_primitive(id).get();
            if (usr_prim->outputs_allocated() && mem_orig && eng.is_the_same_buffer(*mem_orig, usr_prim->output_memory())) {
                chain.push_back(usr_prim);
            }
        }
    };

    if (p_inst->can_be_optimized()) {
        candidates.push({p_inst.get(), port});
    } else {
        chain.push_back(p_inst.get());
        note_port(p_inst.get(), port);
    }
    add_mdata_chain(p_inst.get());

    // find all dependencies that are 'optimized'
    while (!candidates.empty()) {
        const auto [cand, cand_port] = candidates.top();
        candidates.pop();
        // Add cand inst to the chain when cand's output is not allocated yet.
        if (!p_inst->outputs_allocated() || (cand->outputs_allocated() && eng.is_the_same_buffer(*mem_orig, cand->output_memory(cand_port)))) {
            auto* nc_cand = const_cast<primitive_inst*>(cand);
            chain.push_back(nc_cand);
            note_port(nc_cand, cand_port);
            shadow_check(nc_cand, cand_port);
            add_mdata_chain(nc_cand);
        }

        // A runtime-skippable permute may need to execute after its concrete shape is known.
        // Keep a remote output bound to the permute without aliasing its input producer.
        if (is_remote && cand->get_node().is_type<permute>() && cand->get_node().is_runtime_skippable())
            continue;

        for (const auto& dep : cand->dependencies()) {
            const size_t dep_port = static_cast<size_t>(std::max<int32_t>(dep.second, 0));
            // UIA-3a-ii: a dynamic remote output locks only the Result itself. An upstream dynamic node whose port is also read by another user
            // (e.g. two Result reorders behind one port) is not pulled onto the user's buffer; it borrows it at runtime when that is provably safe.
            if (is_remote && dep.first->is_dynamic() && dep.first->get_node().get_port_users_count(dep_port) != 1) {
                continue;
            }
            if (dep.first->can_be_optimized()) {
                candidates.push({dep.first, dep_port});
            } else {
                if (dep.first->outputs_allocated()) {
                    const auto& mem_dep = dep.first->output_memory(dep_port);
                    // Add dep inst to the chain when dep's output is not allocated yet.
                    if (!p_inst->outputs_allocated() || eng.is_the_same_buffer(*mem_orig, mem_dep)) {
                        auto* nc_dep = const_cast<primitive_inst*>(dep.first);
                        chain.push_back(nc_dep);
                        note_port(nc_dep, dep_port);
                        shadow_check(nc_dep, dep_port);
                        add_mdata_chain(nc_dep);
                    }
                }
            }
        }
    }

    std::sort(chain.begin(), chain.end());
    chain.erase(std::unique(chain.begin(), chain.end()), chain.end());
    return chain;
}

std::vector<event::ptr> network::set_output_memory(const primitive_id& id, memory::ptr mem_new, bool is_remote) {
    OPENVINO_ASSERT(mem_new != nullptr, "[GPU] Cannot set null output memory for ", id);
    GPU_DEBUG_TRACE_DETAIL << "Set output " << id << " " << mem_new->get_layout().to_short_string() << std::endl;
    std::vector<event::ptr> ret_ev;
    std::shared_ptr<primitive_inst> p_inst = find_output_instance(id);
    size_t out_port = 0;
    for (const auto& slot : get_output_slots()) {
        if (slot.endpoint_id == id) {
            out_port = slot.port;
            break;
        }
    }

    const auto prev_out = p_inst->output_memory_ptr(out_port);
    const bool same_buffer =
        prev_out && get_engine().is_the_same_buffer(*prev_out, *mem_new) && compare_expanded_layout(prev_out->get_layout(), mem_new->get_layout());
    if (!same_buffer)
        invalidate_recording();

    auto iter = std::find(_outputs.begin(), _outputs.end(), p_inst);
    if (iter == _outputs.end()) {
        throw std::runtime_error("primitive: " + id + " is not a network output");
    }

    auto& eng = get_engine();
    // Remote outputs need a conservative chain because a runtime-skippable
    // permute may become executable after shape inference.
    // Build before invalidation: the chain is filtered by the output's current buffer.
    auto& output_chains = is_remote ? _remote_output_chains : _output_chains;
    auto& output_chain_ports = is_remote ? _remote_output_chain_ports : _output_chain_ports;
    auto o_iter = output_chains.find(id);
    if (o_iter == output_chains.end()) {
        o_iter = output_chains.emplace(id, build_output_chain(p_inst, is_remote, out_port, &output_chain_ports[id])).first;
    }
    const auto chain_port_of = [&](const primitive_inst* prim) -> size_t {
        const auto ports_it = output_chain_ports.find(id);
        if (ports_it == output_chain_ports.end()) {
            return prim == p_inst.get() ? out_port : 0;
        }
        const auto port_it = ports_it->second.find(prim);
        return port_it != ports_it->second.end() ? port_it->second : 0;
    };

    if (is_remote && p_inst->is_dynamic()) {
        const auto bound_it = _bound_user_output_memory.find(id);
        if (bound_it == _bound_user_output_memory.end() || !bound_it->second) {
            invalidate_ext_block_compute_nodes(id);
        } else if (!eng.is_the_same_buffer(*bound_it->second, *mem_new) || bound_it->second->size() != mem_new->size()) {
            release_user_output_memory(id);
        }
    }
    if (is_remote) {
        _output_remote_mem_ptrs[id] = mem_new;
        _bound_user_output_memory[id] = mem_new;
    } else {
        _output_remote_mem_ptrs.erase(id);
        _bound_user_output_memory.erase(id);
    }

    for (auto& prim : o_iter->second) {
        auto mem = mem_new;
        const size_t prim_port = chain_port_of(prim);
        if (!prim->is_dynamic() && prim->output_memory_ptr(prim_port)) {
            mem = eng.reinterpret_buffer(*mem_new, prim->output_memory(prim_port).get_layout());
        }

        ret_ev.push_back(prim->set_output_memory(mem, (!prim->is_dynamic() || !is_remote), prim_port));
        // UIA-3a-ii: binding one port of a dynamic multi-output node right after its other ports were released leaves them unallocated; the kernel
        // arguments are then set by the next execute() (realloc re-acquires every cleared port), not here.
        if (!_reset_arguments && prim->outputs_allocated() &&
            (prim->type() != cldnn::data::type_id() && (prim->type() != cldnn::mutable_data::type_id() || !prim->dependencies().empty()))) {
            prim->set_arguments();
        }
    }

    if (is_remote) {
        for (auto* prim : o_iter->second) {
            if (!prim->get_node().is_type<permute>() || !prim->get_node().is_runtime_skippable() || prim->dependencies().empty())
                continue;

            // A remote-bound permute may later execute instead of skip after concrete shape inference.
            // Invalidate its producer's current output lazily so realloc_outputs() can either borrow
            // the new remote destination or allocate separate producer memory with the final layout.
            auto producer = find_primitive(prim->dependencies().front().first->id());
            if (producer->is_dynamic() && !producer->can_be_optimized() && !producer->has_inner_networks() &&
                (!producer->output_memory_ptr() || !eng.is_the_same_buffer(*producer->output_memory_ptr(), *mem_new))) {
                producer->request_output_reallocation();
            }
        }
    }

    // UIA-1b: the host API pins the memory of the output instance (state external_locked; informational, internal code paths still follow the
    // legacy is_output() rules)
    if (p_inst->output_memory_ptr(out_port))
        p_inst->note_output_state(out_port, port_mem_state::external_locked);
    return ret_ev;
}

std::shared_ptr<primitive_inst> cldnn::network::find_primitive(const primitive_id& id) const {
    auto it = _primitives.find(id);
    OPENVINO_ASSERT(it != _primitives.end(), "[GPU] Network doesn't contain primitive ", id);
    return it->second;
}

std::string network::get_primitive_info(const primitive_id& id) const {
    const auto& node = _program->get_node(id);
    return node.type()->to_string(node);
}

bool network::does_node_need_lockable_output(const primitive_id& id) const {
    auto prim_inst = find_output_instance(id);

    const auto& node = prim_inst->get_node();
    if (node.is_type<input_layout>()) {
        for (const auto& user : node.get_users()) {
            const auto& lockable_input_ids = user->get_lockable_input_ids();
            if (lockable_input_ids.count(user->get_dependency_index(node)) != 0u) {
                return true;
            }
        }

        return false;
    }
    return prim_inst->get_impl() ? prim_inst->get_impl()->is_cpu() : true;
}

bool network::may_alias(const primitive_id& output_id, const primitive_id& input_id) const {
    const auto output = find_output_instance(output_id);
    const auto input = find_primitive(input_id);
    // UIA-3a-ii: the endpoint is served by one port of the output instance; it must really be a network output port
    size_t out_port = 0;
    for (const auto& slot : get_output_slots()) {
        if (slot.endpoint_id == output_id) {
            out_port = slot.port;
            break;
        }
    }
    if (!output->is_output() || !output->get_node().is_output_port(out_port) || !input->is_input())
        return false;

    // Processing order doesn't serialize independent readers of the input with the writer on an out-of-order queue.
    if (get_stream().get_queue_type() == QueueTypes::out_of_order)
        return false;

    const auto input_pos_it = _exec_positions.find(input.get());
    if (input_pos_it == _exec_positions.end())
        return false;

    // Walk back from the output to the primitives that actually write its buffer; none of them
    // may be restricted from sharing a buffer with the input.
    const auto input_uid = static_cast<uint32_t>(input->get_node().get_unique_id());
    // UIA-3b-rem (S-A2): in a unified_active program the interval of every writer tensor is compared with the class interval of the input as well.
    // The interval term only adds reasons to answer false (it is OR-ed with the restriction term), so the true set is a subset of the legacy one. It
    // also covers the first node gap of oooq_memory_dependencies. Outside unified_active nothing below is evaluated differently from before.
    const storage_graph* storage = _program != nullptr ? _program->get_storage_graph() : nullptr;
    if (storage != nullptr && !storage->unified_active()) {
        storage = nullptr;
    }
    const storage_class* input_class = storage != nullptr ? storage->class_of(input->get_node(), 0) : nullptr;
    // (inst, port): the same instance reached through different ports is a different tensor and is checked once per port
    std::set<std::pair<const primitive_inst*, size_t>> visited;
    std::stack<std::pair<const primitive_inst*, size_t>> pending;
    pending.push({output.get(), out_port});
    while (!pending.empty()) {
        const auto [inst, inst_port] = pending.top();
        pending.pop();
        if (!visited.insert({inst, inst_port}).second)
            continue;
        // A pure pass-through of the input is conservatively rejected.
        if (inst == input.get())
            return false;
        // Relies on oooq_memory_dependencies to mark primitives that must not share memory with the input.
        // Known gap: that pass skips the first non-constant node in processing order (usually an input). Will be fixed later.
        if (inst->get_runtime_memory_dependencies().contains(input_uid))
            return false;
        // The input holds data from the start of execution, so anything running before it would
        // overwrite data that its readers still need; restrictions only cover the range after it.
        // UIA-3a-ii: strict ordering. A writer at the input's own position can only be the input itself (rejected above) or a node that reads it in
        // the same step; the carry_out = op(carry_in) shape must never alias, so equality is rejected as well.
        const auto pos_it = _exec_positions.find(inst);
        if (pos_it == _exec_positions.end() || pos_it->second <= input_pos_it->second)
            return false;
        const auto& node = inst->get_node();
        if (storage != nullptr) {
            const auto iv = storage->tensor_interval(node, static_cast<uint16_t>(inst_port));
            if (input_class == nullptr || !input_class->class_iv.valid || !iv.valid || input_class->class_iv.overlaps(iv))
                return false;
        }
        if (!node.can_be_optimized() && !node.is_runtime_skippable())
            continue;
        // May borrow its buffer from a producer; if it still executes, it was already checked as a writer above.
        const auto shape_deps = node.get_shape_infer_dependencies();
        const auto& deps = inst->dependencies();
        bool has_data_dep = false;
        for (size_t i = 0; i < deps.size(); ++i) {
            if (std::find(shape_deps.begin(), shape_deps.end(), i) != shape_deps.end())
                continue;
            // UIA-3a-ii: restrictions are per node uid and cover every output port of an ordinary producer (a node never shares a block with a node
            // it is restricted against, on any port), so the walk may continue through a non-zero dependency port of such a producer. Stateful
            // in-place writers (kv/variable nodes) update an input in place without a restriction on it, so their non-zero ports stay rejected.
            if (deps[i].second != 0) {
                const auto& producer_node = deps[i].first->get_node();
                if (producer_node.is_type<stateless_kv>() || producer_node.is_type<kv_cache>() || producer_node.is_type<read_value>() ||
                    producer_node.is_type<assign>())
                    return false;
            }
            pending.push({deps[i].first, static_cast<size_t>(std::max<int32_t>(deps[i].second, 0))});
            has_data_dep = true;
        }
        if (!has_data_dep)
            return false;
    }
    return true;
}

std::string network::get_implementation_info(const primitive_id& id) const {
    try {
        auto it = _primitives.find(id);
        if (it != _primitives.end()) {
            auto* impl = it->second->get_impl();
            auto kernel_name = impl ? impl->get_kernel_name() : "";
            if (!kernel_name.empty()) {
                if (_program != nullptr) {
                    const auto& node = it->second->get_node();
                    return kernel_name + "__" + dt_to_str(_program->get_inference_precision(node));
                }
                return kernel_name;
            }
        }
    } catch (...) {
    }

    if (_program == nullptr) {
        return "undef";
    }

    return _program->get_implementation_info(id);
}

memory::ptr network::get_output_memory(const primitive_id& output_id) {
    for (const auto& slot : get_output_slots()) {
        if (slot.endpoint_id == output_id) {
            return slot.inst->output_memory_ptr(slot.port);
        }
    }
    return get_primitive(output_id)->output_memory_ptr();
}

layout network::get_output_layout(const primitive_id& output_id) const {
    for (const auto& slot : get_output_slots()) {
        if (slot.endpoint_id == output_id) {
            return slot.inst->get_output_layout(slot.port);
        }
    }
    return get_primitive(output_id)->get_output_layout();
}

void network::allocate_primitives() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("allocate_primitives");
    const auto& ao = _program->get_allocating_order();
    for (const auto& node_id : ao) {
        allocate_primitive_instance(_program->get_node(node_id));
    }

    auto& po = _program->get_processing_order();

    // UIA-1b-ii Pass 2a: in-place concat holders bind their slot predecessors (moved out of the concatenation constructor).
    for (const auto& node : po) {
        if (node->is_type<concatenation>() && !node->is_dynamic() && node->can_be_optimized()) {
            static_cast<concatenation_inst&>(*_primitives.at(node->id())).bind_slot_predecessors();
        }
    }

    // Update the output memory address of optimized-out layer if it is not valid.
    for (const auto& node : po) {
        if (node->can_be_optimized() && !node->is_dynamic() && (node->get_dependencies().empty() || !node->get_dependency(0).is_type<read_value>())) {
            auto opt_inst = _primitives.at(node->id());
            // build deps when prim_inst does not update dependencies yet.
            if (!node->get_dependencies().empty() && opt_inst->dependencies().empty()) {
                opt_inst->build_deps();
            }
            // Skip if the dependency's memory is not yet allocated (e.g. lazy input_layout).
            // The output memory will be set up at runtime when the input becomes available.
            if (!opt_inst->dependencies().empty() && opt_inst->dep_memory_ptr(0) == nullptr) {
                continue;
            }
            opt_inst->update_output_memory();
        }
        // F19: a oneDNN sum writer whose reused dep was an optimized view bound its dst at construction time to the view's
        // private buffer; re-point it now (PO is topological, so writer chains converge in one pass).
        if (!node->is_dynamic()) {
            [[maybe_unused]] const bool rebind_ok = _primitives.at(node->id())->rebind_reused_eltw_output();
            // UIA-1b-ii: a deferred writer whose dst could not be bound would otherwise run on a null output (fail at construction)
            OPENVINO_ASSERT(rebind_ok || _primitives.at(node->id())->outputs_allocated() || node->get_dependencies().empty(),
                            "[GPU] UIA-1b-ii: the dst of in-place writer ", node->id(), " is not bound after allocate_primitives");
#ifndef NDEBUG
            // F5 D5: after the rebind every static in-place sum writer shares its addend's buffer (the dst must hold the addend)
            const auto& inst = _primitives.at(node->id());
            if (rebind_ok && inst->output_aliases_reused_eltw() && inst->outputs_allocated() && !node->get_dependencies().empty()) {
                const auto idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*node);
                if (idx >= 0 && onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(*node, idx, eltwise_mode::sum)) {
                    const auto& dep_inst = _primitives.at(node->get_dependency(static_cast<size_t>(idx)).id());
                    if (dep_inst->outputs_allocated() && !dep_inst->get_node().can_be_optimized()) {
                        OPENVINO_ASSERT(get_engine().is_the_same_buffer(inst->output_memory(0), dep_inst->output_memory(0)),
                                        "[GPU] F5 D5: in-place sum dst of ", node->id(), " is not the buffer of its addend ", dep_inst->id());
                    }
                }
            }
#endif
        }
    }

#ifndef NDEBUG
    // P1-B-S (read-only, deviation from design 11 section 3.7 approved by the user): a zero-allocation member of a promoted in-place concat class
    // must have been bound to the buffer of its class root by the holder constructor, before the internal buffers are allocated (their
    // allocation returns early for nodes without output memory). The root instance is looked up by uid; its _outputs may also come from
    // the attached memory of a mutable_data user (primitive_inst ctor), the comparison is on the instances' actual buffers either way.
    {
        std::unordered_map<uint32_t, const program_node*> node_of_uid;
        bool has_zero_alloc = false;
        for (const auto& node : po) {
            node_of_uid.emplace(static_cast<uint32_t>(node->get_unique_id()), node);
            has_zero_alloc = has_zero_alloc || (primitive_inst::allocation_route(*node, 0, node->can_be_optimized()) == primitive_inst::alloc_route::ZERO_ALLOC_MEMBER);
        }
        if (has_zero_alloc) {
            for (const auto& node : po) {
                if (primitive_inst::allocation_route(*node, 0, node->can_be_optimized()) != primitive_inst::alloc_route::ZERO_ALLOC_MEMBER) {
                    continue;
                }
                const auto root_it = node_of_uid.find(node->get_alias_pool_root_uid());
                OPENVINO_ASSERT(root_it != node_of_uid.end(), "[GPU] P1-B-S: root uid ", node->get_alias_pool_root_uid(), " of ", node->id(), " is not a node of the program");
                const auto& inst = _primitives.at(node->id());
                const auto& root_inst = _primitives.at(root_it->second->id());
                OPENVINO_ASSERT(inst->outputs_allocated() && root_inst->outputs_allocated() &&
                                    get_engine().is_the_same_buffer(inst->output_memory(0), root_inst->output_memory(0)),
                                "[GPU] P1-B-S: zero-allocation member ", node->id(), " is not bound to the buffer of its class root ", root_it->second->id());
            }
        }
    }
#endif

    // allocate intermediate buffers
    for (const auto& node : po) {
        auto prim = _primitives[node->id()];
        prim->allocate_internal_buffers();
    }
}

void network::configure_primitives_second_output() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("configure_primitives_second_output");
    std::map<cldnn::memory::ptr, std::vector<const cldnn::program_node*>> mutable_datas_ptrs;
    for (auto& inst : _primitives) {
        const auto& node = inst.second->get_node();

        if (!node.is_type<mutable_data>()) {
            continue;
        }

        mutable_datas_ptrs[node.as<mutable_data>().get_attached_memory_ptr()].push_back(&node);
    }

    for (auto item : mutable_datas_ptrs) {
        if (item.second.size() != 2) {
            continue;
        }

        auto is_first_node_input_md = [&](const cldnn::program_node* first, const cldnn::program_node* second) {
            for (const auto* user : first->get_users()) {
                for (const auto* next_user : user->get_users()) {
                    if (next_user == second) {
                        return true;
                    }
                }
            }
            return false;
        };

        auto is_first_node_input = is_first_node_input_md(item.second[0], item.second[1]);

        auto input_md_inst = is_first_node_input ? _primitives[item.second[0]->id()] : _primitives[item.second[1]->id()];
        auto output_md_inst = is_first_node_input ? _primitives[item.second[1]->id()] : _primitives[item.second[0]->id()];

        output_md_inst->set_output_memory(input_md_inst->output_memory_ptr(), false);
    }
}

void network::build_insts_deps() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("build_insts_deps");
    for (auto& inst : _primitives) {
        inst.second->build_deps();
        inst.second->init_users();
        inst.second->configure_shape_of_dependencies();
    }
}

void network::build_exec_order() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("build_exec_order");
    if (!_is_dynamic) {
        for (const auto& node : _program->get_processing_order()) {
            if (!node->is_type<data>() && (!node->is_type<mutable_data>() || !node->get_dependencies().empty())) {
                add_to_exec_order(node->id());
            }
        }
    } else {
        using runtime_concat_order::is_allowed_pred;
        using runtime_concat_order::is_runtime_optimized_concat;
        for (const auto& node : _program->get_processing_order()) {
            if (!node->is_type<data>() && (!node->is_type<mutable_data>() || !node->get_dependencies().empty())) {
                if (is_allowed_pred(node)) {
                    continue;
                }
                if (is_runtime_optimized_concat(node)) {
                    // For in-place concat applied at runtime, we need to do update_shape for all other predecessors of the concat user.
                    // i.e., We need to make sure that all the preds of them are already updated too.
                    for (auto dep : node->get_dependencies()) {
                        if (!dep.first->is_type<data>()) {
                            add_to_exec_order(dep.first->id());
                        }
                    }
                }
                add_to_exec_order(node->id());
            }
        }
    }
#ifndef NDEBUG
    // F9 Debug assertions A1 (no duplicates) and A2 (_exec_order == filter(PO) when the PO is normalized). The check itself is
    // runtime_concat_order::check_exec_order() so that tests can also call it in Release builds.
    {
        OPENVINO_ASSERT(_exec_positions.size() == _exec_order.size(), "[GPU] F9: a primitive is present twice in the exec order");
        const auto exec_ids = get_executed_primitive_ids();
        const auto res = runtime_concat_order::check_exec_order(_program->get_processing_order(), exec_ids);
        OPENVINO_ASSERT(res.ok(), "[GPU] F9: ", res.message);
    }
#endif
    // P2-a G1 (all builds): the G+ lifetimes were computed at compile time on exec_axis; they are only valid if the network executes exactly
    // in that order. Cost with the switch off: one boolean test.
    // UIA-4: the interval pool reads the same axis (unified_active), so the same consistency check applies to it.
    const auto* storage = _program->get_storage_graph();
    const bool unified_pool_active = storage != nullptr && storage->unified_active();
    if (_program->get_config().get_enable_inorder_lifetime_restrictions() || unified_pool_active) {
        const auto axis = exec_axis::build(*_program);
        if (unified_pool_active || evaluate_inorder_lifetime_gate(*_program, axis).open) {
            std::vector<const program_node*> order;
            order.reserve(_exec_order.size());
            for (const auto& inst : _exec_order) {
                order.push_back(&inst->get_node());
            }
            const auto diff = axis.verify_order(order);
            OPENVINO_ASSERT(diff.empty(), "[GPU] P2-a G1: network exec order differs from the execution axis used for in-order lifetime restrictions (", diff,
                            "); disable enable_inorder_lifetime_restrictions / memory_optimization_mode=unified_pool or recompile the model");
        }
    }
}

bool network::contains_state(const std::string& variable_id) {
    auto it = _state_initializers.find(variable_id);
    return it != _state_initializers.end();
}

memory& network::get_output_remote_memory(const primitive_id& id) const {
    OPENVINO_ASSERT(_output_remote_mem_ptrs.count(id) == 1, "[GPU] Can't get output remote memory with ", id);
    return *_output_remote_mem_ptrs.at(id);
}

bool network::has_output_remote_memory_ptr(const primitive_id& id) const {
    auto it = _output_remote_mem_ptrs.find(id);
    return it != _output_remote_mem_ptrs.end();
}

bool network::is_output_remote_memory(const memory& mem) const {
    return std::any_of(_output_remote_mem_ptrs.begin(), _output_remote_mem_ptrs.end(), [&](const auto& output) {
        return output.second && get_engine().is_the_same_buffer(mem, *output.second);
    });
}

void network::reset_output_remote_memory_ptrs() {
    if (!_output_remote_mem_ptrs.empty()) {
        _output_remote_mem_ptrs.clear();
    }
}

void network::invalidate_ext_block_compute_nodes(const primitive_id& output_id) {
    // Walk backward from the output node through optimized single-dependency
    // predecessors until we reach the compute node (the first non-optimized one).
    // Clear its _outputs[0] so that prepare_primitive's null-check triggers
    // realloc_if_needed, which will re-probe forward and pick up the new ext_block
    // buffer after a double-buffer flip.
    //
    // Stop at runtime-skippable nodes: they may have had can_be_optimized flipped
    // to false by do_runtime_skip_*() and should not participate in the ext_block chain.
    auto cursor = find_output_instance(output_id);
    while (cursor->can_be_optimized() && !cursor->dependencies().empty()) {
        cursor->clear_output_memory();
        GPU_DEBUG_TRACE_DETAIL << "[double-buffer] cleared output memory on optimized node " << cursor->id() << std::endl;
        auto dep_id = cursor->dependencies().front().first->id();
        auto dep = find_primitive(dep_id);
        // Stop before runtime-skippable nodes: their can_be_optimized() may
        // have been re-evaluated at runtime — they are the compute boundary.
        if (dep->get_node().is_runtime_skippable()) {
            break;
        }
        cursor = dep;
    }
    // cursor is now the compute node — clear its output so it re-acquires from ext_block
    if (!cursor->is_input() && !cursor->has_inner_networks() && !cursor->can_be_optimized()) {
        cursor->release_and_clear_output_memory();
        GPU_DEBUG_TRACE_DETAIL << "[double-buffer] cleared output memory on compute node " << cursor->id() << std::endl;
    }
}

#ifdef GPU_DEBUG_CONFIG
// Forward limitation (Phase 4s): dedup by handle with tracker size counts a sub-buffer as the whole parent block, because sub-buffers share the
// parent's memory tracker (ocl_engine.cpp ~226/~232) while USM/cl_mem sub-buffers have their own handles. Slicing an Arena with
// create_subbuffer would multiply-count; rework before Phase 4s. Today graph-layer outputs do not use sub-buffers (only shape_info ~397 and MoE).
// Ghost limit: only pool blocks without any live referencing node are reported as ghost; P1-L1/L2 leaks are guarded by B0-T1/B0-T2.
held_bytes_snapshot network::get_held_bytes_snapshot() const {
    struct ref {
        const primitive_inst* inst;
        size_t port;
        bool intermediate;
        memory::ptr mem;
    };
    std::map<const void*, std::vector<ref>> by_handle;
    for (const auto& kv : _primitives) {
        const primitive_inst* inst = kv.second.get();
        for (size_t i = 0; i < inst->outputs_memory_count(); ++i) {
            if (auto m = inst->output_memory_ptr(i)) {
                by_handle[m->get_internal_params().mem].push_back({inst, i, false, m});
            }
        }
        const auto& inter = inst->get_intermediates_memories();
        for (size_t i = 0; i < inter.size(); ++i) {
            if (inter[i]) {
                by_handle[inter[i]->get_internal_params().mem].push_back({inst, i, true, inter[i]});
            }
        }
    }

    held_bytes_snapshot snap;
    const auto blocks = _memory_pool->get_pool_blocks(net_id);
    std::map<const void*, pool_block_info> pool_by_handle;
    for (const auto& b : blocks) {
        pool_by_handle.emplace(b.handle, b);
    }

    auto add = [&](held_bytes_snapshot::entry& e, uint64_t bytes) {
        e.blocks++;
        e.bytes += bytes;
        snap.total_blocks++;
        snap.total_bytes += bytes;
    };
    auto is_device = [](allocation_type t) {
        return t == allocation_type::usm_device || t == allocation_type::cl_mem;
    };

    for (const auto& kv : by_handle) {
        const auto& refs = kv.second;
        // owner rule, see held_bytes_snapshot
        auto rank = [](const ref& r) {
            const auto& node = r.inst->get_node();
            if (!r.intermediate && node.is_type<concatenation>() && r.inst->can_be_optimized()) {
                return 0;
            }
            return (r.intermediate || !r.inst->can_be_optimized()) ? 1 : 2;
        };
        const ref* owner = &refs.front();
        for (const auto& r : refs) {
            const auto rr = rank(r), ro = rank(*owner);
            if (rr < ro || (rr == ro && r.inst->get_node().get_unique_id() < owner->inst->get_node().get_unique_id())) {
                owner = &r;
            }
        }
        const auto& node = owner->inst->get_node();
        bool any_output = false;
        bool ext_block = false;
        for (const auto& r : refs) {
            if (r.inst->get_node().is_output()) {
                any_output = true;
                if (auto* blk = r.intermediate ? nullptr : get_output_memory_block(*r.inst, r.port)) {
                    if (blk->memory() && blk->memory()->get_internal_params().mem == kv.first) {
                        ext_block = true;
                    }
                }
            }
        }

        held_buffer hb;
        hb.handle = kv.first;
        hb.owner = node.id();
        hb.referenced_by_output = any_output;
        hb.owner_uid = node.get_unique_id();
        hb.owner_port = owner->port;
        hb.owner_intermediate = owner->intermediate;
        hb.owner_type = node.get_primitive()->type_string();
        if (!owner->intermediate) {
            const auto& ol = owner->inst->get_output_layout(owner->port);
            if (ol.is_static()) {
                hb.layout_bytes = static_cast<int64_t>(ol.bytes_count());
            }
        }
        auto pit = pool_by_handle.find(kv.first);
        if (pit != pool_by_handle.end()) {
            hb.bytes = pit->second.bytes;
            hb.type = pit->second.type;
            hb.bucket = "pooled";
            add(snap.pooled, hb.bytes);
            pool_by_handle.erase(pit);
        } else {
            const auto tracker = owner->mem->get_mem_tracker();
            hb.bytes = tracker ? tracker->size() : owner->mem->size();
            hb.type = owner->mem->get_allocation_type();
            if (node.is_type<kv_cache>() || node.is_type<read_value>() || node.is_type<assign>() || node.is_type<stateless_kv>()) {
                hb.bucket = "variable";
                add(snap.variable, hb.bytes);
            } else if (node.is_type<data>() || node.is_type<mutable_data>() || node.is_constant()) {
                hb.bucket = "constant";
                add(snap.constant, hb.bytes);
            } else if (node.is_type<input_layout>() || ext_block || is_output_remote_memory(*owner->mem)) {
                hb.bucket = "external";
                add(snap.external, hb.bytes);
            } else {
                const auto cat = classify_off_pool_allocation(node, owner->inst->can_be_optimized(), owner->port, owner->intermediate);
                hb.bucket = to_string(cat);
                add(snap.off_pool[static_cast<size_t>(cat)], hb.bytes);
            }
        }
        if (is_device(hb.type)) {
            snap.device_bytes += hb.bytes;
        }
        if (any_output) {
            snap.network_output_bytes += hb.bytes;
        }
        snap.buffers.push_back(std::move(hb));
    }
    // pool records nobody references
    for (const auto& kv : pool_by_handle) {
        held_buffer hb;
        hb.handle = kv.first;
        hb.bytes = kv.second.bytes;
        hb.type = kv.second.type;
        hb.bucket = "ghost";
        add(snap.ghost, hb.bytes);
        if (is_device(hb.type)) {
            snap.device_bytes += hb.bytes;
        }
        snap.buffers.push_back(std::move(hb));
    }
    return snap;
}
#endif  // GPU_DEBUG_CONFIG

void network::register_output_memory_block(const primitive_id& id, ov::intel_gpu::OutputMemoryBlock* block) {
    OPENVINO_ASSERT(block != nullptr, "[GPU] Use unregister path (nullptr) via clear_output_memory_blocks or erase");

    auto [it, inserted] = _output_memory_blocks.emplace(id, block);
    if (!inserted) {
        if (it->second == block) {
            return;  // Same block already registered — nothing to do
        }
        it->second = block;
    }
    // Writers may still hold another request's memory; with unchanged shapes nothing else reallocates them.
    invalidate_ext_block_compute_nodes(id);
	
    invalidate_recording();
}

void network::unregister_output_memory_block(const primitive_id& id) {
    auto it = _output_memory_blocks.find(id);
    if (it != _output_memory_blocks.end()) {
        invalidate_recording();
        _output_memory_blocks.erase(it);
        invalidate_ext_block_compute_nodes(id);
    }
}

void network::release_user_output_memory(const primitive_id& id) {
    auto bound_it = _bound_user_output_memory.find(id);
    if (bound_it == _bound_user_output_memory.end())
        return;
    const auto bound = std::move(bound_it->second);
    _bound_user_output_memory.erase(bound_it);

    auto chain_it = _remote_output_chains.find(id);
    if (chain_it != _remote_output_chains.end()) {
        const auto ports_it = _remote_output_chain_ports.find(id);
        for (auto* prim : chain_it->second) {
            // Only dynamic primitives re-acquire a cleared output; inputs keep their own binding.
            if (!prim->is_dynamic() || prim->is_input() || prim->has_inner_networks())
                continue;
            // UIA-3a-ii: compare the port that the chain follows through this primitive (port k of a multi-output producer), not always port 0
            size_t prim_port = 0;
            if (ports_it != _remote_output_chain_ports.end()) {
                if (const auto port_it = ports_it->second.find(prim); port_it != ports_it->second.end())
                    prim_port = port_it->second;
            }
            if (prim_port < prim->outputs_memory_count() && prim->output_memory_ptr(prim_port) &&
                get_engine().is_the_same_buffer(*prim->output_memory_ptr(prim_port), *bound))
                prim->clear_output_memory();
        }
    }
    // Also covers a producer that borrowed the bound memory in realloc_outputs().
    invalidate_ext_block_compute_nodes(id);
}

ov::intel_gpu::OutputMemoryBlock* network::get_output_memory_block(const primitive_id& id) const {
    auto it = _output_memory_blocks.find(id);
    return (it != _output_memory_blocks.end()) ? it->second : nullptr;
}

ov::intel_gpu::OutputMemoryBlock* network::get_output_memory_block(const primitive_inst& inst, size_t port) const {
    if (_output_memory_blocks.empty()) {
        return nullptr;
    }
    for (const auto& slot : get_output_slots()) {
        if (slot.inst.get() != &inst || slot.port != port) {
            continue;
        }
        if (auto it = _output_memory_blocks.find(slot.endpoint_id); it != _output_memory_blocks.end()) {
            return it->second;
        }
    }
    return nullptr;
}

void network::clear_output_memory_blocks() {
    if (!_output_memory_blocks.empty()) {
        invalidate_recording();
    }
    // Move map out first so _output_memory_blocks is empty even if invalidation throws.
    auto blocks = std::move(_output_memory_blocks);
    for (auto& [prim_id, block_ptr] : blocks) {
        invalidate_ext_block_compute_nodes(prim_id);
    }
}

void network::add_to_exec_order(const primitive_id& id) {
    auto inst = get_primitive(id);
    _exec_positions.emplace(inst.get(), _exec_order.size());
    _exec_order.push_back(inst);
}

std::map<primitive_id, network_output> network::execute(const std::vector<event::ptr>& dependencies) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, "NetworkImpl::Execute");
    NETWORK_DEBUG(*this);

    // UIA-1a (I-U7): round entry resets only the per-round markers, before anything of this round can set them (the state initializer SKIP below
    // included). Flags, _round_exec_mode, _kv_inplace_this_round and _allocation_done_by_other are cross-round state and are not touched here.
    for (auto& inst : _exec_order) {
        inst->reset_round_entry_state();
    }

    // Wait for previous execution completion
    reset_execution(false);

    std::vector<memory::ptr> in_out_mem;
    bool shared_mem_found = std::any_of(_in_out_shared_mem_types.begin(), _in_out_shared_mem_types.end(), surfaces_lock::is_lock_needed);

    if (shared_mem_found) {
        for (auto& inst : _inputs) {
            if (inst->output_memory_ptr() && surfaces_lock::is_lock_needed(inst->output_memory_ptr()->get_internal_params().mem_type)) {
                in_out_mem.push_back(inst->output_memory_ptr());
            }
        }

        for (auto& inst : _outputs) {
            if (inst->output_memory_ptr() && surfaces_lock::is_lock_needed(inst->output_memory_ptr()->get_internal_params().mem_type)) {
                in_out_mem.push_back(inst->output_memory_ptr());
            }
        }
    }

    for (auto& inst : _read_values) {
        const auto& prim = inst->get_node().as<read_value>().get_primitive();
        auto it = _state_initializers.find(prim->variable_id);
        if (it != _state_initializers.end()) {
            const auto& variable = get_variable(prim->variable_id);
            if (variable.is_set()) {
                for (auto& init_inst : it->second) {
                    init_inst->set_flag(ExecutionFlags::SKIP);
                }
            }
        }
    }

    // We shouldn't call create_surfaces_lock function constantly here, but due to
    // some changes in assembler code, performance drops in case if we move it under
    // `shared_mem_found` condition (it somehow connected with get_cl_queue() - this function call
    // makes asm faster for some reasons). So, as WA we keep this create_surfaces_lock here
    // with empty memory vector and do nothing inside this function for saving performance
    // in some cases.
    auto surf_lock = get_stream().create_surfaces_lock(in_out_mem);

    // UIA-1a (I-U7): exception path of the round. The end-of-round reset_flags() of execute_impl() is not reached when a prepare/execute throws,
    // so flags (ARG_UPDATE_REQUIRED excepted) and the shape-update markers would leak into the next round. Nothing else is restored.
    struct round_exception_guard {
        network& net;
        bool armed = true;
        ~round_exception_guard() noexcept {
            if (!armed)
                return;
            for (auto& inst : net._exec_order) {
                inst->reset_after_exception();
            }
            net._reset_arguments = true;  // UIA-fix B-1: static nodes re-set their arguments in the retry
        }
    } round_guard{*this};
    execute_impl(dependencies);
    round_guard.armed = false;
    // UIA-4 A3 (S-F): judged after the guard is disarmed, a Debug throw must not make the successful round look like a failed one
    if (_oracle_verdict_pending) {
        _oracle_verdict_pending = false;
        if (_alias_oracle_report) {
            const auto* sg = _program ? _program->get_storage_graph() : nullptr;
            enforce_unified_oracle_verdict(*_alias_oracle_report, sg != nullptr && sg->unified_active(), &_unified_oracle_violations);
        }
    }

    std::map<primitive_id, network_output> result;
    for (const auto& slot : get_output_slots()) {
        const auto& inst = slot.inst;
        event::ptr ev = nullptr;
        if (get_stream().get_queue_type() == QueueTypes::out_of_order || _enable_profiling) {
            ev = inst->get_impl_params()->out_event;
        }

        result.emplace(slot.endpoint_id, network_output(ev, inst->output_memory_ptr(slot.port), get_stream_ptr(), inst->get_output_layout(slot.port)));
    }

    return result;
}

const event::ptr& network::get_primitive_event(const primitive_id& id) const {
    return get_primitive(id)->get_impl_params()->out_event;
}

bool network::has_event(const primitive_id& id) const {
    auto it = _primitives.find(id);
    if (it == _primitives.end()) {
        return false;
    }

    return it->second->get_impl_params()->out_event != nullptr;
}

void network::execute_impl(const std::vector<event::ptr>& events) {
    bool is_recording = false;
    if (_record_replay_session) {
        if (_record_replay_session->replay(events, _exec_order)) {
            return;
        }
        _record_replay_session->begin_recording(events);
        is_recording = true;
    }
    try {
        set_arguments();

        // This extra flush command is needed for dynamic models in both cases of out_of_order / in_order operating mode
        // since it reduces `bubbles` number in pipeline and GPU's idle time by timely flushing new kernels to device.
        // The freqency of flushing (16) is selected empirically, see details in tickets 116365, 116287, 139931.
        const bool needs_flushing = _is_dynamic;
        const size_t flush_frequency = needs_flushing ? 16 : 0;
        size_t executed_prims = 0;

        for (auto& inst : _exec_order) {
            NODE_DEBUG(*inst);
            OV_ITT_SCOPED_TASK_BASE(ov::intel_gpu::itt::domains::intel_gpu_op, openvino::itt::handle(inst->id()));

            inst->clear_events();

            // Dependency events should not be recorded to the command list
            // As they could propagate to the subsequent replay iteration
            // Instead events were passed to begin_recording()
            if (!is_recording && inst->is_input()) {
                inst->add_dep_events(events);
            }

            inst->prepare_primitive();
            inst->execute();

            executed_prims++;
            if (needs_flushing && executed_prims % flush_frequency == 0) {
                get_stream().flush();
            }
        }
    } catch (...) {
        if (is_recording) {
            _record_replay_session->end_recording();
            _record_replay_session->invalidate();
        }
        throw;
    }
    if (is_recording) {
        _record_replay_session->end_recording();
    }

    // Using output of previous network as input to another one may cause hazard (in OOOQ mode) if user would not
    // provide proper event to execution. Flushing pipeline should prevent this kind of issues.
    // In scenarios with a big number of very small networks it can provide performance drop.
    get_stream().flush();

    // Phase 0.5b: alias oracle, once, here: the SKIP flags of this round are still set. The pending flag is cleared first, so an oracle that
    // fails is not retried, and nothing may leave this block: the flags below have to be reset (B1).
    bool oracle_sampled_now = false;
    if (_alias_oracle_pending) {
        _alias_oracle_pending = false;
        oracle_sampled_now = true;
        try {
            run_alias_oracle(nullptr);
        } catch (const std::exception& e) {
            // nothing in here may throw (an allocation failure included): reset_flags below must run
            try {
                _alias_oracle_report = std::make_unique<alias_oracle_report>();
                _alias_oracle_report->skipped_reason = std::string("exception: ") + e.what();
                GPU_DEBUG_LOG << "[alias_oracle] " << _alias_oracle_report->skipped_reason << std::endl;
            } catch (...) {
            }
        } catch (...) {
            try {
                _alias_oracle_report = std::make_unique<alias_oracle_report>();
                _alias_oracle_report->skipped_reason = "exception: unknown";
            } catch (...) {
            }
        }
    }

    // Reset all flags for the next execution
    for (auto& inst : _exec_order) {
        inst->reset_flags();
    }

    // UIA-4 A3: the verdict is judged by execute() after the round guard is disarmed
    if (oracle_sampled_now && _alias_oracle_report) {
        _oracle_verdict_pending = true;
    }
}

#ifndef NDEBUG
void network::inject_oracle_report_for_test(const alias_oracle_report& report) {
    _alias_oracle_report = std::make_unique<alias_oracle_report>(report);
    _oracle_verdict_pending = true;
}
#endif

void network::enforce_unified_oracle_verdict(const alias_oracle_report& report, bool unified_active, uint64_t* violations) {
    if (!unified_active || !report.ran) {
        return;
    }
    const size_t defects = report.v2b_defect_count();
    if (defects == 0) {
        return;
    }
    [[maybe_unused]] std::string first_defect;
    for (const auto& h : report.v2b_hits) {
        if (h.sev == severity::defect) {
            first_defect = h.a + " / " + h.b + ": " + h.detail;
            break;
        }
    }
#ifndef NDEBUG
    if (violations != nullptr) {
        *violations += defects;
    }
    OPENVINO_THROW("[GPU] UIA-4 A3: the runtime oracle found ", defects, " V2b defect(s) in a unified_active program (first: ",
                   first_defect, ")");
#else
    static std::once_flag flag;
    if (violations != nullptr) {
        *violations += defects;
    }
    std::call_once(flag, [defects]() {
        std::cerr << "[GPU] UIA-4 A3 violated (counted): the runtime oracle found " << defects << " V2b defect(s) in a unified_active program" << std::endl;
    });
#endif
}

void network::invalidate_recording() {
    if (_record_replay_session) {
        _record_replay_session->invalidate();
    }
}

void network::prepare_record_replay() {
    bool use_record_replay = get_config().get_record_replay();
    bool skip_model_check = GPU_DEBUG_VALUE_OR(get_config().get_record_replay_dynamic(), false);
    bool should_use_record_replay = !_internal && (use_record_replay || skip_model_check);
    if (!should_use_record_replay) {
        return;
    }
    OPENVINO_ASSERT(_stream->get_recorder() != nullptr, "[GPU] Stream recording is not supported by the current stream implementation");
    auto check_model_support = [this]() {
        // Record & replay re-submits a fixed sequence of GPU commands.
        // Only safe when recording iteration produces self-contained GPU command stream that remains valid across iterations.

        // Event/barrier based synchronization can cause hangs during replay
        if (_stream->get_queue_type() != QueueTypes::in_order || _stream->get_sync_method() != cldnn::SyncMethods::none)
            return false;

        // When model is dynamic it is not safe to fully skip prepare_primitive and execute logic on replay iterations
        if (_is_dynamic)
            return false;
        // Variable state might invalidate recording when updated
        if (!_variables_state_info.empty())
            return false;
        for (const auto& inst : _exec_order) {
            // Inner network execution (loop/condition primitives) is based on host-side logic
            if (inst->has_inner_networks())
                return false;
            // Check for any implementations that are not replay safe
            const auto* impl = inst->get_impl();
            if (impl == nullptr)
                return false;
            if (!impl->supports_replay())
                return false;
        }
        return true;
    };
    if (!skip_model_check) {
        OPENVINO_ASSERT(check_model_support(), "[GPU] Record and replay is not supported on the provided model");
    }
    _record_replay_session = std::make_shared<record_replay_session>(*_stream);
}

std::vector<primitive_id> network::get_input_ids() const {
    std::vector<primitive_id> ret;
    ret.reserve(_inputs.size());
    for (const auto& input : _inputs)
        ret.push_back(input->id());
    return ret;
}

std::vector<layout> network::get_input_layouts() const {
    std::vector<layout> ret;
    ret.reserve(_inputs.size());
    for (const auto& input : _inputs) {
        ret.push_back(input->output_memory_ptr() ? input->output_memory_ptr()->get_layout() : input->get_output_layout());
    }
    return ret;
}

std::vector<primitive_id> network::get_output_ids() const {
    std::vector<primitive_id> ret;
    const auto& slots = get_output_slots();
    ret.reserve(slots.size());
    for (const auto& slot : slots)
        ret.push_back(slot.endpoint_id);
    return ret;
}

std::vector<primitive_id> network::get_executed_primitive_ids() const {
    std::vector<primitive_id> ret;
    ret.reserve(_exec_order.size());
    for (const auto& executed_primitive : _exec_order) {
        ret.push_back(executed_primitive->id());
    }
    return ret;
}

std::vector<primitive_id> network::get_all_primitive_ids() const {
    std::vector<primitive_id> ret;
    ret.reserve(_primitives.size());
    for (const auto& primitive : _primitives) {
        if (primitive.second->can_be_optimized()) {
            ret.push_back("_optimized_");
        } else {
            ret.push_back(primitive.second->id());
        }
    }
    return ret;
}

std::vector<primitive_id> network::get_all_primitive_org_ids() const {
    std::vector<primitive_id> ret;
    ret.reserve(_primitives.size());
    for (const auto& primitive : _primitives)
        ret.push_back(primitive.second->org_id());
    return ret;
}

const program::primitives_info& network::get_primitives_info() const {
    return (_program == nullptr) ? _prims_info : _program->get_primitives_info();
}

const program::graph_optimizer_info& network::get_optimizer_passes_info() const {
    return _program->get_optimizer_passes_info();
}

std::map<primitive_id, primitive_id> network::get_ext_id_mapping() const {
    std::map<primitive_id, primitive_id> result;
    for (const auto& prim : _primitives) {
        result.emplace(prim.first, prim.second->get_node().get_primitive()->origin_op_name);
    }
    for (const auto& opt_id : _program->get_optimized_out()) {
        std::string ext_id = opt_id;
        if (opt_id.find(":") != std::string::npos) {
            ext_id = opt_id.substr(opt_id.find(":") + 1, opt_id.length());
        }
        result.emplace(opt_id, ext_id);
    }
    return result;
}

std::shared_ptr<primitive_inst> network::get_primitive(const primitive_id& id) {
    if (!_primitives.count(id)) {
        allocate_primitive_instance(_program->get_node(id));
    }

    return _primitives.at(id);
}

std::shared_ptr<const primitive_inst> network::get_primitive(const primitive_id& id) const {
    OPENVINO_ASSERT(_primitives.count(id) == 1, "[GPU] Can't get primitive with ", id, " id: primitive with such name hasn't been found in processing order");
    return _primitives.at(id);
}

std::vector<primitive_inst*> network::get_primitives(const std::vector<primitive_id>& ids) {
    std::vector<primitive_inst*> result(ids.size());
    std::transform(std::begin(ids), std::end(ids), std::begin(result), [&](const primitive_id& id) {
        return get_primitive(id).get();
    });
    return result;
}

std::vector<std::pair<primitive_inst*, int>> network::get_primitives(const std::vector<std::pair<program_node*, int>>& nodes) {
    std::vector<std::pair<primitive_inst*, int>> result(nodes.size());
    std::transform(std::begin(nodes), std::end(nodes), std::begin(result), [&](const std::pair<program_node*, int>& node) {
        return std::make_pair(get_primitive(node.first->id()).get(), node.second);
    });
    return result;
}

void network::allocate_primitive_instance(const program_node& node) {
    if (_primitives.count(node.id())) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << node.id() << ": allocate primitive instance" << std::endl;

    auto inst = node.type()->create_instance(*this, node);

    std::function<bool(const program_node&)> is_mutable_input = [&is_mutable_input](const program_node& node) {
        for (const auto& dep : node.get_dependencies()) {
            auto* const dep_node = dep.first;
            if (dep_node->is_type<input_layout>() || dep_node->is_type<mutable_data>() || (dep_node->is_type<read_value>() && !dep_node->can_be_optimized())) {
                return true;
            }
            if (dep_node->can_be_optimized()) {
                if (is_mutable_input(*dep_node)) {
                    return true;
                }
            }
        }
        return false;
    };

    if (is_mutable_input(node)) {
        inst->set_mutable_input(true);
    }

    if (inst->is_dynamic()) {
        _is_dynamic = true;
    }

    if (!node.is_type<data>()) {
        inst->set_flag(ExecutionFlags::IMPL_CHANGED);
        inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
        inst->set_flag(ExecutionFlags::MEMORY_CHANGED);
    }

    _primitives[node.id()] = inst;
    if (node.is_type<input_layout>()) {
        if (inst->output_memory_ptr()) {
            _in_out_shared_mem_types.push_back(inst->output_memory_ptr()->get_internal_params().mem_type);
        }
        _inputs.push_back(inst);
    }

    if (node.is_output()) {
        if (inst->output_memory_ptr()) {
            _in_out_shared_mem_types.push_back(inst->output_memory_ptr()->get_internal_params().mem_type);
        }
        _outputs.push_back(inst);
        if (node.is_type<data>()) {
            _data_outputs.push_back(inst);
        }
    }

    bool is_lora_state = false;
    if (node.is_type<read_value>()) {
        _read_values.push_back(inst);
        const auto& variable_id = node.as<read_value>().get_primitive()->variable_id;
        if (_program->contains_state(variable_id)) {
            for (const auto& id : _program->get_initializers(variable_id)) {
                _state_initializers[variable_id].push_back(get_primitive(id));
            }
        }
        const auto& users = node.get_users();
        if (!users.empty()) {
            is_lora_state = users.front()->is_type<lora>();
        }
    }

    if (auto state_prim = std::dynamic_pointer_cast<memory_state::variable>(inst)) {
        auto prim = inst->get_node().get_primitive();

        bool transpose_required = false;
        if (is_lora_state) {
            const auto& lora_prim = node.get_users().front()->as<lora>().get_primitive();
            for (size_t state_idx : {2, 4, 5, 7, 8, 10}) {
                if (state_idx < lora_prim->input.size() && lora_prim->input[state_idx].pid == node.id()) {
                    transpose_required = lora_prim->transposed_states;
                }
            }
        }
        set_variables_state_info(state_prim->variable_id(),
                                 node.get_output_layout(0),
                                 state_prim->get_user_specified_type(),
                                 prim.get(),
                                 std::dynamic_pointer_cast<memory_state::releasable_variable>(inst),
                                 transpose_required);
    }

    if (node.is_constant()) {
        transfer_memory_to_device(inst, node);
    }
}

void network::transfer_memory_to_device(std::shared_ptr<primitive_inst> instance, const program_node& node) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, "NetworkImpl::TransferMemory");
    auto& inst_mem = instance->output_memory();
    auto alloc_type = inst_mem.get_allocation_type();

    const auto& users = node.get_users();
    if (users.size() == 1 && users.front()->is_type<reshape>() && users.front()->is_dynamic()) {
        return;
    }
    if (node.is_type<data>() && node.as<data>().get_primitive()->skip_device_transfer()) {
        return;
    }
    // Do not transfer memory if a user requires lockable memory.
    // If memory is used in both gpu and cpu implementations, primitive itself is responsible for correct allocation type
    if (node.need_lockable_memory()) {
        return;
    }

    if (!get_engine().supports_allocation(allocation_type::usm_device)) {
        return;
    }

    if (!get_engine().get_device_info().has_separate_cache) {
        return;
    }

    if (node.is_shape_infer_dep()) {
        return;
    }

    if (inst_mem.count() == 0) {
        return;
    }

    if (alloc_type == allocation_type::usm_host || alloc_type == allocation_type::usm_shared) {
        // usm_device memory does not provide performance benefits on the integrated Xe2+ platforms
        if (get_engine().get_device_info().arch >= gpu_arch::xe2 && get_engine().get_device_info().dev_type == device_type::integrated_gpu) {
            return;
        }

        // Allocate and transfer memory
        auto device_mem = inst_mem.get_engine()->allocate_memory(inst_mem.get_layout(), allocation_type::usm_device, false);
        device_mem->copy_from(get_stream(), inst_mem);
        GPU_DEBUG_LOG << "[" << node.id() << ": constant]" << std::endl;
        _memory_pool->release_memory(&inst_mem, node.get_unique_id(), node.id(), get_id());
        instance->set_output_memory(device_mem);
    }
}

void network::set_variable(const std::string& name, const std::shared_ptr<ov::intel_gpu::VariableStateBase>& variable) {
    GPU_DEBUG_TRACE_DETAIL << "Set variable " << name << " " << variable->get_layout().to_short_string() << std::endl;
    _variables_states[name] = variable;
}

bool network::has_variable(const std::string& variable_id) const {
    return _variables_states.find(variable_id) != _variables_states.end();
}

ov::intel_gpu::VariableStateBase& network::get_variable(const std::string& variable_id) const {
    auto it = _variables_states.find(variable_id);
    OPENVINO_ASSERT(it != _variables_states.end(), "[GPU] ", variable_id, " variable not found");
    return *it->second;
}

const ov::intel_gpu::VariableStateInfo& network::get_variable_info(const std::string& variable_id) const {
    auto it = _variables_state_info.find(variable_id);
    OPENVINO_ASSERT(it != _variables_state_info.end(), "[GPU] ", variable_id, " variable info not found");
    return it->second;
}

const ov::intel_gpu::VariablesMap& network::get_variables() const {
    return _variables_states;
}

const ov::intel_gpu::VariablesInfoMap& network::get_variables_info() const {
    return _variables_state_info;
}

void network::set_variables_state_info(const std::string& variable_id,
                                       const layout& variable_layout,
                                       ov::element::Type user_specified_type,
                                       const primitive* p,
                                       const std::shared_ptr<memory_state::releasable_variable>& releasable_var,
                                       bool transpose_required) {
    auto& info = _variables_state_info.emplace(variable_id, ov::intel_gpu::VariableStateInfo{variable_id, variable_layout, user_specified_type}).first->second;

    [[maybe_unused]] const auto [_, inserted] = info.m_primitives.insert(p);
    if (inserted && releasable_var) {
        info.m_release_variable_inst.emplace_back(releasable_var);
    }
    info.transpose_required = transpose_required;
}

void network::set_reuse_variable_mem(bool reuse) {
    _reuse_variable_mem = reuse;
}

}  // namespace cldnn
