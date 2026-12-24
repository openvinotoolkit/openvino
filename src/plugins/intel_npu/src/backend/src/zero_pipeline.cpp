// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "zero_pipeline.hpp"

#include <algorithm>
#include <exception>

#include "intel_npu/common/itt.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/profiling.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_cmd_queue_pool.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "openvino/core/memory_util.hpp"

namespace {

uint32_t get_graph_unique_id_or_throw(const std::shared_ptr<intel_npu::IGraph>& graph) {
    OPENVINO_ASSERT(graph != nullptr, "Failed to create pipeline: graph is null");
    return graph->get_unique_id();
}

// Gives the layer statistics of a query. The decoder of the graph reads the raw data of the query when the graph has
// one, otherwise (or when the decoder fails) the statistics come from level zero through the query. The query is
// missing when the profiling was not enabled or could not be created.
std::vector<ov::ProfilingInfo> get_model_layer_statistics(const intel_npu::IGraph& graph,
                                                          const intel_npu::zeroProfiling::ProfilingQuery* query) {
    OPENVINO_ASSERT(query != nullptr, "Profiling query is unavailable for model-level profiling");

    if (!graph.has_profiling_decoder()) {
        return intel_npu::profiling::convertLayersToIeProfilingInfo(query->getLayerInfo());
    }

    try {
        // Level Zero provides raw profiling bytes; the graph's decoder converts them to layer statistics.
        return graph.process_profiling_output(query->getData<uint8_t>());
    } catch (const std::exception& ex) {
        intel_npu::Logger::global().warning(
            "get_model_layer_statistics - graph profiling decoder failed, falling back to level-zero layer "
            "statistics: %s",
            ex.what());
        return intel_npu::profiling::convertLayersToIeProfilingInfo(query->getLayerInfo());
    }
}

}  // namespace

namespace intel_npu {

std::vector<size_t> IPipeline::get_strides(const ov::ITensor& tensor, bool reverse_order) {
    auto element_strides = zeroUtils::byte_strides_to_element_strides(tensor.get_strides(), tensor.get_element_type());

    if (reverse_order) {
        std::reverse(element_strides.begin(), element_strides.end());
    }

    return element_strides;
}

IPipeline::IPipeline(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                     const std::shared_ptr<IGraph>& graph,
                     size_t batch_size,
                     const Config& config,
                     const char* logName)
    : _init_structs(init_structs),
      _context(init_structs->getZeroContext()),
      _device(init_structs->getZeroDevice()),
      _graph(graph),
      _config(config),
      _batch_size(batch_size),
      _run_inferences_sequentially(!init_structs->isCommandQueueDeviceSyncSupported() &&
                                   _config.get<RUN_INFERENCES_SEQUENTIALLY>()),
      _pipeline_unique_id_per_graph(get_graph_unique_id_or_throw(graph)),
      _logger(logName, _config.get<LOG_LEVEL>()) {
    _command_queue =
        ZeroCmdQueuePool::getInstance().getCommandQueue(_context, _device, _graph->get_command_queue_desc());
}

void Pipeline::configure_profiling() {
    const auto enable_profiling = [this]() {
        // A dynamic graph has no level zero graph handle, casting it is not supported, so there is no profiling pool
        // for it.
        if (_graph->get_kind() != GraphKind::Dynamic) {
            const auto profiling_ext = _device->getDriver()->getExtTables()->getProfilingExt();
            auto profiling_pool = std::make_shared<zeroProfiling::ProfilingPool>(_context,
                                                                                 profiling_ext,
                                                                                 _graph->get_handle(),
                                                                                 zeroProfiling::POOL_SIZE);
            if (profiling_pool->create()) {
                // the query exists only when the profiling pool was created, otherwise there is no profiling
                _profiling_query = std::make_unique<zeroProfiling::ProfilingQuery>(_context, _device, 0);
                _profiling_query->create(profiling_pool);
                return;
            }
        }
        _logger.warning("enable_profiling - failed to create profiling pool, profiling will not be available");
    };

    bool perf_count_enabled = _config.has<PERF_COUNT>() && _config.get<PERF_COUNT>();
    std::optional<bool> compiled_with_profiling = _graph->is_profiling_blob();

    if (_config.get<PROFILING_TYPE>() == ov::intel_npu::ProfilingType::INFER) {
        if (perf_count_enabled) {
            _logger.debug("IPipeline - profiling type == ov::intel_npu::ProfilingType::INFER");
            _npu_profiling =
                std::make_shared<zeroProfiling::NpuInferProfiling>(_context, _device, _config.get<LOG_LEVEL>());
            if (compiled_with_profiling.value_or(false)) {
                _logger.warning("IPipeline - model was compiled with layer profiling enabled, but the current "
                                "profiling type is 'INFER'");
                enable_profiling();
            }
        } else {
            _logger.warning("IPipeline - PROFILING_TYPE=INFER requires PERF_COUNT=ON; inference profiling is disabled");
            if (compiled_with_profiling.value_or(false)) {
                _logger.warning("IPipeline - model was compiled with layer profiling enabled, PERF_COUNT is NOT set "
                                "and timestamps will not be extracted");
                enable_profiling();
            }
        }
    } else {
        if (compiled_with_profiling.has_value()) {
            if (perf_count_enabled && !compiled_with_profiling.value()) {
                OPENVINO_THROW("Model was not compiled with profiling enabled");
            }

            if (compiled_with_profiling.value()) {
                if (!perf_count_enabled) {
                    _logger.warning(
                        "IPipeline - model was compiled with layer profiling enabled, PERF_COUNT is NOT set and "
                        "statistics will not be extracted");
                }
                enable_profiling();
            }
        } else if (perf_count_enabled) {  // unable to determine if it was compiled with profiling enabled
            enable_profiling();
        }  // else appendGraphExecute will fail in case the model was compiled with profiling enabled
    }
}

std::vector<ov::ProfilingInfo> Pipeline::get_profiling_info() const {
    _logger.debug("get_profiling_info - started");
    if (!_config.has<PERF_COUNT>() || !_config.get<PERF_COUNT>()) {
        _logger.warning("get_profiling_info - completed with empty result");
        return {};
    }

    if (_config.get<PROFILING_TYPE>() == ov::intel_npu::ProfilingType::INFER) {
        _logger.debug("get_profiling_info - completed with _npu_profiling->getNpuInferStatistics()");
        return _npu_profiling->getNpuInferStatistics();
    }

    /// PROFILING_TYPE = MODEL or undefined = fallback to model profiling
    return get_model_layer_statistics(*_graph, _profiling_query.get());
}

Pipeline::Pipeline(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                   const std::shared_ptr<IGraph>& graph,
                   const Config& config,
                   const std::vector<std::vector<std::shared_ptr<ZeroTensor>>>& input_tensors,
                   const std::vector<std::shared_ptr<ZeroTensor>>& output_tensors,
                   size_t batch_size)
    : IPipeline(init_structs, graph, batch_size, config, "Pipeline") {
    OV_ITT_SCOPED_TASK(itt::domains::LevelZeroBackend, "Zero_infer_request::Pipeline::Pipeline");

    _logger.debug("Pipeline - initialization started, batch size: %i", _batch_size);

    // must run before the command lists are built below: populates _npu_profiling/_profiling_query
    configure_profiling();

    if (_run_inferences_sequentially) {
        _graph->resize_last_submitted_event(_batch_size);
    }

    OPENVINO_ASSERT(_sync_output_with_fences || !_run_inferences_sequentially,
                    "In-order execution doesn't work in case synchronization of the inferences is done using events");

    if (!_sync_output_with_fences || _run_inferences_sequentially) {
        _event_pool =
            std::make_shared<EventPool>(_context, _device, _batch_size ? static_cast<uint32_t>(_batch_size) : 1);

        _events.reserve(_batch_size);
        for (size_t i = 0; i < _batch_size; i++) {
            _events.emplace_back(std::make_shared<Event>(_event_pool, static_cast<uint32_t>(i)));
        }
    }

    if (_sync_output_with_fences) {
        _fences.reserve(_batch_size);
        for (size_t i = 0; i < _batch_size; i++) {
            _fences.emplace_back(std::make_unique<Fence>(_command_queue));
        }
    }

    _command_lists.reserve(_batch_size);
    for (size_t i = 0; i < _batch_size; i++) {
        _command_lists.emplace_back(std::make_unique<CommandList>(_context, _device));
    }

    for (size_t i = 0; i < _batch_size; i++) {
        _logger.debug("Pipeline - set args for command list number: %zu", i);
        size_t io_index = 0;
        for (const auto& desc : _graph->get_metadata().inputs) {
            if (desc.isMainInputWeights) {
                // These values were set while running the "WeightlessGraph::init" method
                continue;
            }

            if (input_tensors.at(io_index).size() > 1) {
                _logger.debug("Pipeline - set args for input index: %zu", io_index);
                const auto& tensor = input_tensors.at(io_index).at(i);

                if (!ov::util::can_compute_byte_strides(tensor->get_element_type(), tensor->get_shape()) ||
                    tensor->is_continuous() || tensor->get_strides().empty()) {
                    _graph->set_argument_value(desc.indexUsedByDriver, tensor->data());
                } else {
                    _graph->set_argument_value_with_strides(desc.indexUsedByDriver,
                                                            tensor->data(),
                                                            get_strides(*tensor, true));
                }
                ++io_index;
                continue;
            }

            const auto& tensor = input_tensors.at(io_index).at(0);
            if (!ov::util::can_compute_byte_strides(tensor->get_element_type(), tensor->get_shape()) ||
                tensor->is_continuous() || tensor->get_strides().empty()) {
                _graph->set_argument_value(
                    desc.indexUsedByDriver,
                    static_cast<unsigned char*>(tensor->data()) + (i * tensor->get_byte_size()) / _batch_size);
            } else {
                _graph->set_argument_value_with_strides(
                    desc.indexUsedByDriver,
                    static_cast<unsigned char*>(tensor->data()) + (i * tensor->get_strides()[0]),
                    get_strides(*tensor, true));
            }

            ++io_index;
        }

        io_index = 0;
        for (const auto& desc : _graph->get_metadata().outputs) {
            const auto& tensor = output_tensors.at(io_index);
            if (!ov::util::can_compute_byte_strides(tensor->get_element_type(), tensor->get_shape()) ||
                tensor->is_continuous() || tensor->get_strides().empty()) {
                _graph->set_argument_value(
                    desc.indexUsedByDriver,
                    static_cast<unsigned char*>(tensor->data()) + (i * tensor->get_byte_size()) / _batch_size);
            } else {
                _graph->set_argument_value_with_strides(
                    desc.indexUsedByDriver,
                    static_cast<unsigned char*>(tensor->data()) + (i * tensor->get_strides()[0]),
                    get_strides(*tensor, true));
            }
            ++io_index;
        }

        if (_run_inferences_sequentially) {
            if (_graph->get_last_submitted_event(i)) {
                _graph->get_last_submitted_event(i)->AppendWaitOnEvent(*_command_lists.at(i));
            }
        }

        /// append timestamp command if feature was activated
        if (_npu_profiling != nullptr) {
            _command_lists.at(i)->appendBarrier();
            _command_lists.at(i)->appendNpuTimestamp(reinterpret_cast<uint64_t*>(_npu_profiling->npu_ts_infer_start));
        }

        _command_lists.at(i)->appendGraphExecute(_graph->get_handle(),
                                                 _profiling_query ? _profiling_query->getHandle() : nullptr);

        /// append timestamp command if feature was activated
        if (_npu_profiling != nullptr) {
            _command_lists.at(i)->appendBarrier();
            _command_lists.at(i)->appendNpuTimestamp(reinterpret_cast<uint64_t*>(_npu_profiling->npu_ts_infer_end));
        }

        if (_run_inferences_sequentially) {
            if (_graph->get_last_submitted_event(i)) {
                _graph->get_last_submitted_event(i)->AppendEventReset(*_command_lists.at(i));
            }

            _events.at(i)->AppendSignalEvent(*_command_lists.at(i));
            _graph->set_last_submitted_event(_events.at(i), i);
        }

        // appendBarrier used in L0 as well
        if (!_sync_output_with_fences) {
            _command_lists.at(i)->appendBarrier();
            _events.at(i)->AppendSignalEvent(*_command_lists.at(i));
        }
    }
    _logger.debug("Pipeline - initialization completed");
}

void Pipeline::push() {
    _logger.debug("push - started");

    if (_run_inferences_sequentially) {
        if (_pipeline_unique_id_per_graph) {
            auto previousIndex = _graph->get_last_submitted_id();

            if (_pipeline_unique_id_per_graph != ++previousIndex) {
                OPENVINO_THROW("Inferences should be called in the same order they were called the first time!");
            }
        }

        _graph->set_last_submitted_id(_pipeline_unique_id_per_graph);
    }

    const auto command_queue_desc = _graph->get_command_queue_desc();
    const bool command_queue_version_changed = (command_queue_desc.key() != _command_queue->desc().key());
    if (command_queue_version_changed) {
        _command_queue = ZeroCmdQueuePool::getInstance().getCommandQueue(_context, _device, command_queue_desc);

        if (_sync_output_with_fences) {
            for (size_t i = 0; i < _fences.size(); i++) {
                _fences[i] = std::make_unique<Fence>(_command_queue);
            }
        }
    }

    for (size_t i = 0; i < _command_lists.size(); ++i) {
        _command_lists.at(i)->close();
        // Emit a marker for pipeline::push() with the command list handle as the metadata
        OV_ITT_SCOPED_TASK_BASE(itt::domains::InferenceNPU,
                                "Pipeline::push",
                                "CommandListID",
                                (uintptr_t)_command_lists.at(i)->handle());
        OV_ITT_TASK_CHAIN(ZERO_PIPELINE_IP_PUSH, itt::domains::LevelZeroBackend, "Pipeline", "push");
        if (_sync_output_with_fences) {
            _command_queue->executeCommandList(*_command_lists.at(i), *_fences.at(i));
        } else {
            _command_queue->executeCommandList(*_command_lists.at(i));
        }
    }

    _logger.debug("push - completed");
};

void Pipeline::pull() {
    _logger.debug("pull - started");
    OV_ITT_TASK_CHAIN(ZERO_PIPELINE_IP_PULL, itt::domains::LevelZeroBackend, "Pipeline", "pull");

    for (size_t i = 0; i < _command_lists.size(); ++i) {
        // Emit a marker for pipeline::pull() with the command list handle as the metadata
        // so it can be correlated with the corresponding push() marker in the timeline
        OV_ITT_SCOPED_TASK_BASE(itt::domains::InferenceNPU,
                                "Pipeline::pull",
                                "CommandListID",
                                (uintptr_t)_command_lists.at(i)->handle());
        if (_sync_output_with_fences) {
            _fences.at(i)->hostSynchronize();
        } else {
            _events.at(i)->hostSynchronize();
        }
        /// sample npu timestamps if feature was activated
        if (_npu_profiling != nullptr) {
            _npu_profiling->sampleNpuTimestamps();
        }
    }

    _logger.debug("pull - completed");
};

void Pipeline::reset() const {
    OV_ITT_SCOPED_TASK_BASE(itt::domains::InferenceNPU, "Pipeline::reset");
    _logger.debug("reset - started");

    for (size_t i = 0; i < _command_lists.size(); ++i) {
        if (_sync_output_with_fences) {
            _fences.at(i)->reset();
        } else {
            _events.at(i)->reset();
        }
    }

    _logger.debug("reset - completed");
};

void Pipeline::update_graph_arguments(uint32_t index,
                                      const std::shared_ptr<ZeroTensor>& tensor,
                                      const std::shared_ptr<ov::ITensor>&) {
    OV_ITT_TASK_CHAIN(ZERO_EXECUTOR_IP_UMCL, itt::domains::LevelZeroBackend, "Pipeline", "updateCommandList");
    _logger.debug("update_graph_arguments - update command list");

    const size_t number_of_command_lists = _command_lists.size();

    for (size_t i = 0; i < number_of_command_lists; i++) {
        if (!ov::util::can_compute_byte_strides(tensor->get_element_type(), tensor->get_shape()) ||
            tensor->is_continuous() || tensor->get_strides().empty()) {
            _command_lists.at(i)->updateMutableCommandList(index,
                                                           static_cast<const unsigned char*>(tensor->data()) +
                                                               (i * tensor->get_byte_size()) / number_of_command_lists);
        } else {
            _command_lists.at(i)->updateMutableCommandListWithStrides(
                index,
                static_cast<const unsigned char*>(tensor->data()) + (i * tensor->get_strides()[0]),
                get_strides(*tensor, true));
        }
    }
};

void Pipeline::update_graph_arguments(uint32_t index,
                                      const std::shared_ptr<ZeroTensor>& tensor,
                                      size_t batch_index,
                                      const std::shared_ptr<ov::ITensor>&) {
    OV_ITT_TASK_CHAIN(ZERO_EXECUTOR_IP_UMCL, itt::domains::LevelZeroBackend, "Pipeline", "updateCommandListIndex");
    _logger.debug("update_graph_arguments - update command list by index");

    const size_t number_of_command_lists = _command_lists.size();

    OPENVINO_ASSERT(batch_index < number_of_command_lists,
                    "Command list index is higher than the number of Command lists ",
                    batch_index);

    if (!ov::util::can_compute_byte_strides(tensor->get_element_type(), tensor->get_shape()) ||
        tensor->is_continuous() || tensor->get_strides().empty()) {
        _command_lists.at(batch_index)->updateMutableCommandList(index, tensor->data());
    } else {
        _command_lists.at(batch_index)
            ->updateMutableCommandListWithStrides(index, tensor->data(), get_strides(*tensor, true));
    }
};

}  // namespace intel_npu
