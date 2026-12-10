// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/graph/network.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stack>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "assign_inst.h"
#include "condition_inst.h"
#include "convolution_inst.h"
#include "debug_helper.hpp"
#include "deconvolution_inst.h"
#include "fully_connected_inst.h"
#include "input_layout_inst.h"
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
#include "intel_gpu/primitives/scatter_elements_update.hpp"
#include "intel_gpu/primitives/scatter_nd_update.hpp"
#include "intel_gpu/primitives/scatter_update.hpp"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/error_handler.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "kv_cache_inst.h"
#include "loop_inst.h"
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
#    include <thread>
#endif

namespace cldnn {
namespace {

// A runtime-skippable permute or scatter update may still execute once its concrete shape is known (a scatter update does
// whenever it has updates). It then reads its input while writing its output, so a remote output is bound to the node,
// not through it to its input producer.
bool stops_remote_output_chain(const program_node& node) {
    return node.is_runtime_skippable() && (node.is_type<permute>() || node.is_type<scatter_update>() ||
                                           node.is_type<scatter_elements_update>() || node.is_type<scatter_nd_update>());
}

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

                // count() throws for dynamic layouts, which the entries of dynamic loop bodies can have
                size_t total_out_size_a = 0;
                size_t total_out_size_b = 0;
                for (const auto& ol : a_info.output_layouts) {
                    total_out_size_a += ol.is_static() ? ol.count() : 0;
                }
                for (const auto& ol : b_info.output_layouts) {
                    total_out_size_b += ol.is_static() ? ol.count() : 0;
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
    // Impls are created ahead only when at least two are created at once, which needs two streams in the task executor
    _create_static_impls_ahead = _is_dynamic && get_config().get_runtime_impl_creation_threads() >= 2 && _program->get_task_executor() != nullptr &&
                                 _program->get_task_executor()->get_streams_num() >= 2 &&
                                 std::any_of(_exec_order.begin(), _exec_order.end(), [](const std::shared_ptr<primitive_inst>& inst) {
                                     return inst->can_create_static_impl_ahead();
                                 });
    validate_primitives();
    preallocate_shape_info_buffers();
    add_default_output_chains();
    prepare_record_replay();
#ifdef ENABLE_MLIR_FOR_GPU
    if (ov::intel_gpu::mlir::MLIRGpuRuntime::create) {
        _gc_runtime = ov::intel_gpu::mlir::MLIRGpuRuntime::create(*_stream, _engine);
    }
#endif
}

network::network(program::ptr program, bool is_internal, bool is_primary_stream)
    : network(program, program->get_engine().create_stream(program->get_config()), is_internal, is_primary_stream) {}

network::network(engine& engine,
                 const topology& topo,
                 const ExecutionConfig& config,
                 bool is_internal,
                 std::shared_ptr<ov::threading::IStreamsExecutor> task_executor)
    : network(program::build_program(engine, topo, config, task_executor, is_internal), is_internal, true) {}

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

void network::reset_execution(bool wait) const {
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
    if (!same_buffer) {
        // A dynamic replay needs no invalidation: users of the input see MEMORY_CHANGED, cannot skip prepare and so are
        // not replayed
        if (_record_replay_session) {
            _record_replay_session->invalidate();
        }
        // Users that skip prepare_primitive() rebind their arguments only after a memory change of their inputs
        input->set_flag(ExecutionFlags::MEMORY_CHANGED);
    }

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
    for (auto& output : _outputs) {
        _output_chains.emplace(output->id(), build_output_chain(output, false));
    }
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

std::vector<primitive_inst*> network::build_output_chain(std::shared_ptr<primitive_inst>& p_inst, bool is_remote) {
    std::vector<primitive_inst*> chain;
    std::stack<const primitive_inst*> candidates;
    auto& eng = get_engine();

    const auto& mem_orig = p_inst->output_memory_ptr();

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
        candidates.push(p_inst.get());
    } else {
        chain.push_back(p_inst.get());
    }
    add_mdata_chain(p_inst.get());

    // find all dependencies that are 'optimized'
    while (!candidates.empty()) {
        const auto* cand = candidates.top();
        candidates.pop();
        // Add cand inst to the chain when cand's output is not allocated yet.
        if (!p_inst->outputs_allocated() || (cand->outputs_allocated() && eng.is_the_same_buffer(*mem_orig, cand->output_memory()))) {
            auto* nc_cand = const_cast<primitive_inst*>(cand);
            chain.push_back(nc_cand);
            add_mdata_chain(nc_cand);
        }

        if (is_remote && stops_remote_output_chain(cand->get_node())) {
            continue;
        }

        for (const auto& dep : cand->dependencies()) {
            if (dep.first->can_be_optimized()) {
                candidates.push(dep.first);
            } else {
                if (dep.first->outputs_allocated()) {
                    const auto& mem_dep = dep.first->output_memory();
                    // Add dep inst to the chain when dep's output is not allocated yet.
                    if (!p_inst->outputs_allocated() || eng.is_the_same_buffer(*mem_orig, mem_dep)) {
                        auto* nc_dep = const_cast<primitive_inst*>(dep.first);
                        chain.push_back(nc_dep);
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
    std::shared_ptr<primitive_inst> p_inst = find_primitive(id);

    const auto prev_out = p_inst->output_memory_ptr();
    const bool same_buffer =
        prev_out && get_engine().is_the_same_buffer(*prev_out, *mem_new) && compare_expanded_layout(prev_out->get_layout(), mem_new->get_layout());
    if (!same_buffer) {
        invalidate_recording();
    }

    auto iter = std::find(_outputs.begin(), _outputs.end(), p_inst);
    if (iter == _outputs.end()) {
        throw std::runtime_error("primitive: " + id + " is not a network output");
    }

    auto& eng = get_engine();
    // Remote outputs need a conservative chain because a runtime-skippable
    // permute or scatter update may become executable after shape inference.
    // Build before invalidation: the chain is filtered by the output's current buffer.
    auto& output_chains = is_remote ? _remote_output_chains : _output_chains;
    auto o_iter = output_chains.find(id);
    if (o_iter == output_chains.end()) {
        o_iter = output_chains.emplace(id, build_output_chain(p_inst, is_remote)).first;
    }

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
        if (!prim->is_dynamic() && prim->output_memory_ptr()) {
            mem = eng.reinterpret_buffer(*mem_new, prim->output_memory().get_layout());
        }

        ret_ev.push_back(prim->set_output_memory(mem, (!prim->is_dynamic() || !is_remote)));
        // Dynamic output changes are marked by set_output_memory; bind arguments once input memory is ready.
        if (!_reset_arguments && !prim->is_dynamic() &&
            (prim->type() != cldnn::data::type_id() && (prim->type() != cldnn::mutable_data::type_id() || !prim->dependencies().empty()))) {
            prim->set_arguments();
        }
    }

    if (is_remote) {
        for (auto* prim : o_iter->second) {
            if (!prim->get_node().is_type<permute>() || !prim->get_node().is_runtime_skippable() || prim->dependencies().empty()) {
                continue;
            }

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
    auto prim_inst = find_primitive(id);

    const auto& node = prim_inst->get_node();
    if (node.is_type<input_layout>()) {
        const auto& users = node.get_users();
        return std::any_of(users.begin(), users.end(), [&node](const auto& user) {
            const auto& lockable_input_ids = user->get_lockable_input_ids();
            return lockable_input_ids.count(user->get_dependency_index(node)) != 0U;
        });
    }
    return prim_inst->get_impl() ? prim_inst->get_impl()->is_cpu() : true;
}

bool network::may_alias(const primitive_id& output_id, const primitive_id& input_id) const {
    const auto output = find_primitive(output_id);
    const auto input = find_primitive(input_id);
    if (!output->is_output() || !input->is_input()) {
        return false;
    }

    // Processing order doesn't serialize independent readers of the input with the writer on an out-of-order queue.
    if (get_stream().get_queue_type() == QueueTypes::out_of_order) {
        return false;
    }

    const auto input_pos_it = _exec_positions.find(input.get());
    if (input_pos_it == _exec_positions.end()) {
        return false;
    }

    // Walk back from the output to the primitives that actually write its buffer; none of them
    // may be restricted from sharing a buffer with the input.
    const auto input_uid = static_cast<uint32_t>(input->get_node().get_unique_id());
    std::unordered_set<const primitive_inst*> visited;
    std::stack<const primitive_inst*> pending;
    pending.push(output.get());
    while (!pending.empty()) {
        const auto* inst = pending.top();
        pending.pop();
        if (!visited.insert(inst).second) {
            continue;
        }
        // A pure pass-through of the input is conservatively rejected.
        if (inst == input.get()) {
            return false;
        }
        // Relies on oooq_memory_dependencies to mark primitives that must not share memory with the input.
        // Known gap: that pass skips the first non-constant node in processing order (usually an input). Will be fixed later.
        if (inst->get_runtime_memory_dependencies().contains(input_uid)) {
            return false;
        }
        // The input holds data from the start of execution, so anything running before it would
        // overwrite data that its readers still need; restrictions only cover the range after it.
        const auto pos_it = _exec_positions.find(inst);
        if (pos_it == _exec_positions.end() || pos_it->second < input_pos_it->second) {
            return false;
        }
        const auto& node = inst->get_node();
        if (!node.can_be_optimized() && !node.is_runtime_skippable()) {
            continue;
        }
        // May borrow its buffer from a producer; if it still executes, it was already checked as a writer above.
        const auto shape_deps = node.get_shape_infer_dependencies();
        const auto& deps = inst->dependencies();
        bool has_data_dep = false;
        for (size_t i = 0; i < deps.size(); ++i) {
            if (std::find(shape_deps.begin(), shape_deps.end(), i) != shape_deps.end()) {
                continue;
            }
            // Restrictions are per node, so a buffer coming from a non-primary output can't be proven.
            if (deps[i].second != 0) {
                return false;
            }
            pending.push(deps[i].first);
            has_data_dep = true;
        }
        if (!has_data_dep) {
            return false;
        }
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
    return get_primitive(output_id)->output_memory_ptr();
}

layout network::get_output_layout(const primitive_id& output_id) const {
    return get_primitive(output_id)->get_output_layout();
}

void network::allocate_primitives() {
    GPU_DEBUG_DEFINE_MEM_LOGGER("allocate_primitives");
    const auto& ao = _program->get_allocating_order();
    for (const auto& node_id : ao) {
        allocate_primitive_instance(_program->get_node(node_id));
    }

    auto& po = _program->get_processing_order();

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
    }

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
        auto is_runtime_optimized_concat = [&](const program_node* node) {
            return (node->is_dynamic() && node->is_type<concatenation>() && node->can_be_optimized());
        };
        auto is_allowed_pred_for_runtime_optimized_concat = [&](const program_node* node) {
            return (!node->is_type<data>() && (!node->is_type<mutable_data>() || !node->get_dependencies().empty()) && node->get_users().size() == 1 &&
                    is_runtime_optimized_concat(node->get_users().front()));
        };
        for (const auto& node : _program->get_processing_order()) {
            if (!node->is_type<data>() && (!node->is_type<mutable_data>() || !node->get_dependencies().empty())) {
                if (is_allowed_pred_for_runtime_optimized_concat(node)) {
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
    auto cursor = find_primitive(output_id);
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
    if (bound_it == _bound_user_output_memory.end()) {
        return;
    }
    const auto bound = std::move(bound_it->second);
    _bound_user_output_memory.erase(bound_it);

    auto chain_it = _remote_output_chains.find(id);
    if (chain_it != _remote_output_chains.end()) {
        for (auto* prim : chain_it->second) {
            // Only dynamic primitives re-acquire a cleared output; inputs keep their own binding.
            if (!prim->is_dynamic() || prim->is_input() || prim->has_inner_networks()) {
                continue;
            }
            if (prim->output_memory_ptr() && get_engine().is_the_same_buffer(*prim->output_memory_ptr(), *bound)) {
                prim->clear_output_memory();
            }
        }
    }
    // Also covers a producer that borrowed the bound memory in realloc_outputs().
    invalidate_ext_block_compute_nodes(id);
}

ov::intel_gpu::OutputMemoryBlock* network::get_output_memory_block(const primitive_id& id) const {
    auto it = _output_memory_blocks.find(id);
    return (it != _output_memory_blocks.end()) ? it->second : nullptr;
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

    execute_impl(dependencies);

    std::map<primitive_id, network_output> result;
    for (auto& inst : _outputs) {
        event::ptr ev = nullptr;
        const auto& id = inst->id();
        if (get_stream().get_queue_type() == QueueTypes::out_of_order || _enable_profiling) {
            ev = inst->get_impl_params()->out_event;
        }

        result.emplace(id, network_output(ev, inst->output_memory_ptr(0), get_stream_ptr(), inst->get_output_layout(0)));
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

namespace {
bool skip_prepare_disabled_by_env() {
    static const bool disabled = [] {
        const char* v = std::getenv("OV_GPU_DISABLE_SKIP_PREPARE");
        return v != nullptr && std::string(v) != "0";
    }();
    return disabled;
}
}  // namespace

void network::execute_dynamic_replay(const std::vector<event::ptr>& events) {
    static const int stats = [] {
        const char* v = std::getenv("OV_GPU_DYNAMIC_REPLAY_STATS");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    auto& session = *_dynamic_replay_session;
    _skip_prepare_enabled = !skip_prepare_disabled_by_env();
    set_arguments();
    _static_impls_ahead_predicted.clear();
    _static_impls_ahead.clear();

    // Replay the segments of the previous recording, or record new ones while executing as usual. After a fragmented
    // recording the network executes without recording for a while.
    const bool replaying = session.valid();
    const bool recording = !replaying && _dynamic_replay_backoff == 0;
    if (recording) {
        session.start_recording();
    } else if (!replaying) {
        _dynamic_replay_backoff--;
    }
    const auto& segments = session.segments();
    size_t next_segment = 0;
    bool replay_broken = false;
    size_t replayed_prims = 0;
    size_t replayed_segments = 0;
    // Primitives executed one by one although they could have been recorded
    size_t missed_prims = 0;
    size_t pos = 0;
    auto it = _exec_order.begin();
    try {
        while (it != _exec_order.end()) {
            if (replaying && !replay_broken && next_segment < segments.size() && segments[next_segment].begin == pos) {
                const auto& seg = segments[next_segment];
                // Primitives of a segment are not prepared, so their own flags stay clear; only primitives executed
                // before them in this iteration can have changed their inputs
                auto seg_end = it;
                bool stable = true;
                for (size_t p = seg.begin; p < seg.end; ++p, ++seg_end) {
                    if (!(_skip_prepare_enabled && (*seg_end)->can_skip_prepare() && (*seg_end)->is_replayable())) {
                        stable = false;
                        break;
                    }
                }
                if (stable) {
                    for (auto p = it; p != seg_end; ++p) {
                        (*p)->clear_events();
                    }
                    session.replay(seg);
                    replayed_prims += seg.end - seg.begin;
                    replayed_segments++;
                    it = seg_end;
                    pos = seg.end;
                    next_segment++;
                    continue;
                }
                // The rest of this iteration executes as usual, the next one records again
                replay_broken = true;
                session.invalidate();
            }

            auto& inst = **it;
            NODE_DEBUG(inst);
            inst.clear_events();
            if (inst.is_input()) {
                inst.add_dep_events(events);
            }
            const bool skip_prepare = _skip_prepare_enabled && inst.can_skip_prepare();
            if (replaying && !replay_broken && skip_prepare && inst.is_replayable()) {
                missed_prims++;
            }
            if (recording) {
                const bool record = skip_prepare && inst.is_replayable();
                if (record && !session.in_segment()) {
                    session.begin_segment(pos);
                } else if (!record && session.in_segment()) {
                    session.end_segment(pos);
                }
            }
            if (skip_prepare) {
                inst.prepare_primitive_skipped();
            } else {
                inst.prepare_primitive();
            }
            inst.execute();
            ++it;
            ++pos;
        }
        if (recording) {
            session.finish_recording(pos);
            if (session.fragmented()) {
                _dynamic_replay_backoff = dynamic_replay_backoff_iterations;
            }
        } else if (replaying && !replay_broken && missed_prims > replayed_prims) {
            // A recording made while the shapes were still settling (e.g. the first decode step after a prefill) covers
            // fewer primitives than are stable now: record again
            session.invalidate();
        }
    } catch (...) {
        if (session.in_segment()) {
            session.end_segment(pos);
        }
        session.invalidate();
        throw;
    }

    if (stats > 0 && (++_dynamic_replay_iter % 32 == 0 || stats > 1)) {
        std::cerr << "[GPU] dynamic replay: iteration " << _dynamic_replay_iter << ", "
                  << (replaying ? (replay_broken ? "replay broken" : "replayed")
                                : (!recording ? "not recording" : (session.valid() ? "recorded" : (session.fragmented() ? "fragmented" : "recording failed"))))
                  << ", "
                  << (replaying ? replayed_segments : segments.size()) << " segments, " << replayed_prims << " of " << _exec_order.size()
                  << " primitives replayed, " << missed_prims << " missed" << std::endl;
    }
}

namespace {
struct predicted_static_impl {
    const primitive_inst* inst;
    kernel_impl_params params;
};

// Shape data is read through a lock, as in update_shape(). The host reads usm_host, usm_shared and attached host memory in
// place; locking cl_mem or usm_device memory maps or copies it on the in-order queue, which waits for the commands before it.
bool is_on_host(const memory::ptr& mem) {
    if (mem == nullptr) {
        return false;
    }
    const auto type = mem->get_allocation_type();
    return type == allocation_type::usm_host || type == allocation_type::usm_shared || type == allocation_type::unknown;
}

// Static impl lookup params as in get_primitive_impl_for_params(): no fake alignment for convolution/deconvolution, weights with the
// layout of their memory, no dynamic padding masks
void set_static_lookup_params(const primitive_inst& inst, kernel_impl_params& params) {
    params.weights_layout = optional_layout(inst.dep_memory_ptr(inst.get_node().get_primitive()->input.size())->get_layout());
    for (auto& l : params.input_layouts) {
        l.data_padding._dynamic_dims_mask = padding::EMPTY_MASK;
    }
    for (auto& l : params.output_layouts) {
        l.data_padding._dynamic_dims_mask = padding::EMPTY_MASK;
    }
}

// Walks the nodes after `from` in `exec_order` and computes their output layouts as primitive_inst::update_shape() would, from the
// current layouts of the nodes up to `from`. Returns the static impl lookup params of the nodes that can_create_static_impl_ahead(),
// and adds every node whose layouts it computed to `predicted_nodes`. A node is skipped, and so are its users, when its shape needs
// data that is not final or not in host memory, or update_shape() handles it specially.
std::vector<predicted_static_impl> predict_static_impls(const std::list<std::shared_ptr<primitive_inst>>& exec_order,
                                                        const primitive_inst& from,
                                                        std::set<const primitive_inst*>& predicted_nodes) {
    std::vector<predicted_static_impl> predicted;
    auto it = std::find_if(exec_order.begin(), exec_order.end(), [&from](const std::shared_ptr<primitive_inst>& inst) {
        return inst.get() == &from;
    });
    if (it == exec_order.end()) {
        return predicted;
    }

    std::unordered_map<const primitive_inst*, std::vector<layout>> output_layouts;
    std::unordered_set<const primitive_inst*> unknown;
    for (++it; it != exec_order.end(); ++it) {
        const auto* inst = it->get();
        const auto& node = inst->get_node();
        const auto& deps = inst->dependencies();
        const bool special = node.is_type<loop>() || node.is_type<condition>() || node.is_type<read_value>() || node.is_type<assign>() ||
                             node.is_type<kv_cache>() || node.is_type<stateless_kv>() || node.is_type<paged_attention>();
        if (special || std::any_of(deps.begin(), deps.end(), [&unknown](const std::pair<const primitive_inst*, int32_t>& dep) {
                return unknown.count(dep.first) > 0;
            })) {
            unknown.insert(inst);
            continue;
        }

        auto params = *inst->get_impl_params();
        for (size_t i = 0; i < deps.size() && i < params.input_layouts.size(); ++i) {
            const auto* dep = deps[i].first;
            const auto port = static_cast<size_t>(deps[i].second);
            auto dep_layouts = output_layouts.find(dep);
            params.input_layouts[i] = dep_layouts != output_layouts.end() ? dep_layouts->second.at(port) : dep->get_impl_params()->get_output_layout(port);
        }
        if (params.weights_layout.has_value() && (node.is_type<convolution>() || node.is_type<deconvolution>())) {
            const auto& weights_pshape = params.get_input_layout(node.get_primitive()->input.size()).get_partial_shape();
            if (params.weights_layout->get_partial_shape() != weights_pshape) {
                params.weights_layout = params.weights_layout->clone_with_other_shape(weights_pshape);
            }
        }

        bool known = true;
        auto memory_deps = node.get_const_memory_deps();
        for (auto i : node.get_shape_infer_dependencies()) {
            if (memory_deps.count(i) > 0 || i >= deps.size()) {
                continue;
            }
            if (node.is_fused_dep(i)) {
                break;
            }
            // Only the outputs of CPU impls that already ran are on the host: `from` has not run yet, and reading the output of
            // a GPU impl would need a sync
            const auto* dep = deps[i].first;
            if (dep == &from || output_layouts.count(dep) > 0 || dep->get_impl() == nullptr || !dep->get_impl()->is_cpu()) {
                known = false;
                break;
            }
            memory_deps.insert({i, dep->output_memory_ptr(static_cast<size_t>(deps[i].second))});
        }
        // A constant or a CPU output can still be in device memory, e.g. cl_mem without USM
        known = known && std::all_of(memory_deps.begin(), memory_deps.end(), [](const std::pair<const size_t, memory::ptr>& dep) {
                    return is_on_host(dep.second);
                });
        params.memory_deps = memory_deps;

        try {
            if (known) {
                auto new_layouts = node.type()->calc_output_layouts(node, params);
                for (size_t idx = 0; idx < new_layouts.size() && idx < params.output_layouts.size(); ++idx) {
                    auto& new_layout = new_layouts[idx];
                    if (!node.is_type<reshape>() || (!node.get_input_layout(0).data_padding.is_dynamic() && !node.can_be_optimized())) {
                        auto data_padding = padding::max(params.output_layouts[idx].data_padding, new_layout.data_padding);
                        new_layout.data_padding = padding::max(node.get_primitive()->get_output_padding(idx), data_padding);
                    }
                    params.output_layouts[idx].data_padding = new_layout.data_padding;
                    params.output_layouts[idx].set_partial_shape(new_layout.get_partial_shape());
                    params.output_layouts[idx].data_type = new_layout.data_type;
                }
            }
        } catch (const std::exception&) {
            known = false;
        }
        if (!known || std::any_of(params.output_layouts.begin(), params.output_layouts.end(), [](const layout& l) {
                return l.is_dynamic();
            })) {
            unknown.insert(inst);
            continue;
        }
        for (auto& fused_prim : params.fused_desc) {
            for (size_t i = 0; i < fused_prim.output_layouts.size(); ++i) {
                fused_prim.output_layouts[i].set_partial_shape(params.get_output_layout(i).get_partial_shape());
            }
        }
        output_layouts[inst] = params.output_layouts;
        predicted_nodes.insert(inst);

        if (!inst->can_create_static_impl_ahead()) {
            continue;
        }
        set_static_lookup_params(*inst, params);
        // As long as its params, the key of its live static impl, do not change, a primitive keeps that impl without looking for
        // another one (primitive_inst::prepare_primitive()), even if the implementations cache has evicted it. An impl created
        // ahead for it would not be used.
        if (inst->get_impl() != nullptr && !inst->get_impl()->is_dynamic()) {
            auto live_params = *inst->get_impl_params();
            set_static_lookup_params(*inst, live_params);
            if (live_params == params) {
                GPU_DEBUG_TRACE_DETAIL << inst->id() << ": keeps its static impl, none is created ahead" << std::endl;
                continue;
            }
        }
        predicted.push_back({inst, std::move(params)});
    }
    return predicted;
}
}  // namespace

void network::create_static_impls_ahead(const primitive_inst& trigger) {
    if (!_create_static_impls_ahead || _static_impls_ahead_predicted.count(&trigger) > 0) {
        return;
    }

    auto& cache = _program->get_implementations_cache();
    std::vector<predicted_static_impl> to_create;
    for (auto& p : predict_static_impls(_exec_order, trigger, _static_impls_ahead_predicted)) {
        // Nodes with equal params share one impl through the cache, as in get_primitive_impl_for_params()
        if (cache.has(p.params) || _static_impls_ahead.count(p.params) > 0 ||
            std::any_of(to_create.begin(), to_create.end(), [&p](const predicted_static_impl& c) {
                return c.params == p.params;
            })) {
            continue;
        }
        to_create.push_back(std::move(p));
    }
    // A single impl would be created alone while the inference thread waits, so it is left to its primitive: creating it here
    // only delays the trigger
    if (to_create.size() < 2) {
        return;
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    for (auto& item : to_create) {
        // create() modifies attrs_onednn, so every creation gets its own, built as in primitive_inst::update_impl()
        auto attrs = std::make_shared<dnnl::primitive_attr>();
        std::vector<fused_primitive_desc_onednn> fused_desc_onednn;
        item.inst->get_node().create_onednn_primitive_attributes(item.params.fused_desc, attrs, fused_desc_onednn, &item.params);
        item.params.attrs_onednn = attrs;
        item.params.fused_desc_onednn = fused_desc_onednn;
    }
#endif

    // The inference thread waits until all are done, so nothing runs behind it and nothing outlives this call. Each task
    // writes only the slots of the items it took.
    std::vector<std::unique_ptr<primitive_impl>> impls(to_create.size());
    std::atomic<size_t> next{0};
    auto create = [&]() {
        for (size_t i = next++; i < to_create.size(); i = next++) {
            const auto& item = to_create[i];
            const auto& node = item.inst->get_node();
            try {
                auto impl = item.inst->get_impls_factory().find_impl(&node, item.params, shape_types::static_shape);
                // A oneDNN impl has no OCL kernels to compile; any other impl is left to the inference thread
                if (impl != nullptr && impl->is_onednn()) {
                    impls[i] = std::move(impl);
                }
            } catch (const std::exception& e) {
                // The inference thread creates this impl itself and reports a real error there
                GPU_DEBUG_TRACE_DETAIL << node.id() << ": static impl creation ahead failed: " << e.what() << std::endl;
            } catch (...) {
                GPU_DEBUG_TRACE_DETAIL << node.id() << ": static impl creation ahead failed" << std::endl;
            }
        }
    };
    const size_t num_threads = std::min(get_config().get_runtime_impl_creation_threads(), to_create.size());
    _program->get_task_executor()->run_and_wait(std::vector<ov::threading::Task>(num_threads, create));

    size_t created = 0;
    for (size_t i = 0; i < to_create.size(); ++i) {
        if (impls[i] != nullptr) {
            _static_impls_ahead.emplace(to_create[i].params, std::move(impls[i]));
            ++created;
        }
    }
    _static_impls_created_ahead += created;
    GPU_DEBUG_TRACE_DETAIL << trigger.id() << ": created " << created << " of " << to_create.size() << " predicted static impls ahead" << std::endl;
}

std::unique_ptr<primitive_impl> network::take_static_impl_created_ahead(const kernel_impl_params& params) {
    if (_static_impls_ahead.empty()) {
        return nullptr;
    }
    auto it = _static_impls_ahead.find(params);
    if (it == _static_impls_ahead.end()) {
        return nullptr;
    }
    auto impl = std::move(it->second);
    _static_impls_ahead.erase(it);
    ++_static_impls_used_ahead;
    return impl;
}

void network::execute_impl(const std::vector<event::ptr>& events) {
    if (_dynamic_replay_session) {
        execute_dynamic_replay(events);
        get_stream().flush();
        for (auto& inst : _exec_order) {
            inst->reset_flags();
        }
        return;
    }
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
        _static_impls_ahead_predicted.clear();
        _static_impls_ahead.clear();

        // This extra flush command is needed for dynamic models in both cases of out_of_order / in_order operating mode
        // since it reduces `bubbles` number in pipeline and GPU's idle time by timely flushing new kernels to device.
        // The freqency of flushing (16) is selected empirically, see details in tickets 116365, 116287, 139931.
        const bool needs_flushing = _is_dynamic;
        const size_t flush_frequency = needs_flushing ? 16 : 0;
        size_t executed_prims = 0;

        // In a dynamic network most primitives keep the same shapes from one iteration to the next (e.g. everything but the
        // attention / KV cache / mask cone of an LLM decode step). Those reuse the result of their previous prepare_primitive().
        const bool skip_prepare_disabled = skip_prepare_disabled_by_env();
        static const int skip_prepare_stats = [] {
            const char* v = std::getenv("OV_GPU_SKIP_PREPARE_STATS");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        // Internal networks (loop bodies, unfused subgraphs) rebind their inputs and outputs on every execution
        _skip_prepare_enabled = _is_dynamic && !_internal && !skip_prepare_disabled && !is_recording;
        const bool print_stats = skip_prepare_stats > 0 && _skip_prepare_enabled && (++_skip_prepare_stats_iter % 32 == 0);
        size_t skipped_prepares = 0;
        std::map<std::string, size_t> prepared_types;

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

            if (_skip_prepare_enabled && inst->can_skip_prepare()) {
                inst->prepare_primitive_skipped();
                skipped_prepares++;
            } else {
                if (print_stats && skip_prepare_stats > 1) {
                    prepared_types[inst->get_node().get_primitive()->type_string()]++;
                }
                inst->prepare_primitive();
            }
            inst->execute();

            executed_prims++;
            if (needs_flushing && executed_prims % flush_frequency == 0) {
                get_stream().flush();
            }
        }
        if (print_stats) {
            std::cerr << "[GPU] skip prepare: iteration " << _skip_prepare_stats_iter << ", " << skipped_prepares << " of " << executed_prims
                      << " primitives reused their previous preparation" << std::endl;
            for (const auto& [type, count] : prepared_types) {
                std::cerr << "[GPU]   prepared " << type << ": " << count << std::endl;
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

    // Reset all flags for the next execution
    for (auto& inst : _exec_order) {
        inst->reset_flags();
    }
}

void network::invalidate_recording() {
    if (_record_replay_session) {
        _record_replay_session->invalidate();
    }
    if (_dynamic_replay_session) {
        _dynamic_replay_session->invalidate();
    }
}

void network::prepare_record_replay() {
    // Dynamic record & replay of the primitives that skip prepare, for dynamic networks on streams that can record
    static const bool dynamic_replay_requested = [] {
        const char* v = std::getenv("OV_GPU_DYNAMIC_REPLAY");
        return v != nullptr && std::string(v) != "0";
    }();
    if (dynamic_replay_requested && !_internal && _is_dynamic && _stream->get_recorder() != nullptr &&
        _stream->get_queue_type() == QueueTypes::in_order && _stream->get_sync_method() == cldnn::SyncMethods::none) {
        _dynamic_replay_session = std::make_shared<dynamic_replay_session>(*_stream);
        return;
    }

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
        if (_stream->get_queue_type() != QueueTypes::in_order || _stream->get_sync_method() != cldnn::SyncMethods::none) {
            return false;
        }

        // When model is dynamic it is not safe to fully skip prepare_primitive and execute logic on replay iterations
        if (_is_dynamic) {
            return false;
        }
        // Variable state might invalidate recording when updated
        if (!_variables_state_info.empty()) {
            return false;
        }
        return std::all_of(_exec_order.begin(), _exec_order.end(), [](const auto& inst) {
            // Inner network execution (loop/condition primitives) is based on host-side logic
            if (inst->has_inner_networks()) {
                return false;
            }
            // Check for any implementations that are not replay safe
            const auto* impl = inst->get_impl();
            return impl != nullptr && impl->supports_replay();
        });
    };
    if (!skip_model_check) {
        OPENVINO_ASSERT(check_model_support(), "[GPU] Record and replay is not supported on the provided model");
    }
    _record_replay_session = std::make_shared<record_replay_session>(*_stream);
}

std::vector<primitive_id> network::get_input_ids() const {
    std::vector<primitive_id> ret;
    ret.reserve(_inputs.size());
    for (const auto& input : _inputs) {
        ret.push_back(input->id());
    }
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
    ret.reserve(_outputs.size());
    for (const auto& output : _outputs) {
        ret.push_back(output->id());
    }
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
    for (const auto& primitive : _primitives) {
        ret.push_back(primitive.second->org_id());
    }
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

std::shared_ptr<primitive_inst> network::add_detached_instance(const program_node& node) {
    // Not allocate_primitive_instance: the instance is temporary, so it is neither an input or output of the network nor
    // transferred to the device
    auto inst = node.type()->create_instance(*this, node);
    if (!node.is_type<data>()) {
        inst->set_flag(ExecutionFlags::IMPL_CHANGED);
        inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
        inst->set_flag(ExecutionFlags::MEMORY_CHANGED);
    }
    OPENVINO_ASSERT(_primitives.emplace(node.id(), inst).second, "[GPU] Primitive instance ", node.id(), " already exists");
    inst->build_deps();
    inst->configure_shape_of_dependencies();
    return inst;
}

void network::remove_detached_instance(const primitive_id& id) {
    auto it = _primitives.find(id);
    OPENVINO_ASSERT(it != _primitives.end(), "[GPU] No primitive instance ", id, " to remove");
    // The memory pool holds every internal buffer until its record is released, which a network does for all of its
    // instances only when it is destroyed (clear_pool_for_network). Release those of a detached instance with it, so
    // they do not accumulate over the batches of propagate_constants.
    const auto& inst = it->second;
    for (const auto& memory : inst->get_intermediates_memories()) {
        if (memory) {
            get_memory_pool().release_memory(memory.get(), inst->get_node().get_unique_id(), id, get_id());
        }
    }
    _primitives.erase(it);
}

void network::allocate_primitive_instance(const program_node& node) {
    if (_primitives.count(node.id())) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << node.id() << ": allocate primitive instance" << std::endl;

    auto inst = node.type()->create_instance(*this, node);

    std::function<bool(const program_node&)> is_mutable_input = [&is_mutable_input](const program_node& node) {
        const auto& dependencies = node.get_dependencies();
        return std::any_of(dependencies.begin(), dependencies.end(), [&is_mutable_input](const auto& dep) {
            auto* const dep_node = dep.first;
            if (dep_node->template is_type<input_layout>() || dep_node->template is_type<mutable_data>() ||
                (dep_node->template is_type<read_value>() && !dep_node->can_be_optimized())) {
                return true;
            }
            if (dep_node->can_be_optimized()) {
                if (is_mutable_input(*dep_node)) {
                    return true;
                }
            }
            return false;
        });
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

    if (!get_engine().keeps_constants_in_device_memory()) {
        return;
    }

    if (node.is_shape_infer_dep()) {
        return;
    }

    if (inst_mem.count() == 0) {
        return;
    }

    if (alloc_type == allocation_type::usm_host || alloc_type == allocation_type::usm_shared) {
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
