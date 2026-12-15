// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/threading/istreams_executor.hpp"

#include <algorithm>
#include <array>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "openvino/core/parallel.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/threading/cpu_streams_info.hpp"
#include "openvino/util/log.hpp"
#include "parallel_custom_arena.hpp"

namespace ov {
namespace threading {

IStreamsExecutor::~IStreamsExecutor() {}

void IStreamsExecutor::Config::set_property(const std::string& key, const ov::Any& value) {
    set_property({{key, value}});
}

void IStreamsExecutor::Config::set_property(const ov::AnyMap& property) {
    for (const auto& it : property) {
        const auto& key = it.first;
        const auto& value = it.second;
        if (key == ov::num_streams) {
            auto streams = value.as<ov::streams::Num>();
            if (streams == ov::streams::NUMA) {
                _streams = get_num_numa_nodes();
            } else if (streams == ov::streams::AUTO) {
                // bare minimum of streams (that evenly divides available number of cores)
                _streams = get_default_num_streams();
            } else if (streams.num >= 0) {
                _streams = streams.num;
            } else {
                OPENVINO_THROW("Wrong value for property key ",
                               ov::num_streams.name(),
                               ". Expected non negative numbers (#streams) or ",
                               "ov::streams::NUMA|ov::streams::AUTO, Got: ",
                               streams);
            }
        } else if (key == ov::inference_num_threads) {
            int val_i;
            try {
                val_i = value.as<int>();
            } catch (const std::exception&) {
                OPENVINO_THROW("Wrong value for property key ",
                               ov::inference_num_threads.name(),
                               ". Expected only non negative integer numbers.");
            }
            OPENVINO_ASSERT(val_i >= 0,
                            "Wrong value for property key ",
                            ov::inference_num_threads.name(),
                            ". Expected only non negative integer numbers. Got: ",
                            val_i);
            _threads = val_i;
        } else if (key == ov::internal::threads_per_stream) {
            _threads_per_stream = static_cast<int>(value.as<size_t>());
        } else {
            OPENVINO_THROW("Not recognized property key ", key);
        }
    }
}

ov::Any IStreamsExecutor::Config::get_property(const std::string& key) const {
    if (key == ov::supported_properties) {
        std::vector<std::string> properties{
            ov::num_streams.name(),
            ov::inference_num_threads.name(),
            ov::internal::threads_per_stream.name(),
        };
        return properties;
    } else if (key == ov::num_streams) {
        return decltype(ov::num_streams)::value_type{_streams};
    } else if (key == ov::inference_num_threads) {
        return decltype(ov::inference_num_threads)::value_type{_threads};
    } else if (key == ov::internal::threads_per_stream) {
        return decltype(ov::internal::threads_per_stream)::value_type{_threads_per_stream};
    } else {
        OPENVINO_THROW("Wrong value for property key ", key);
    }
    return {};
}

int IStreamsExecutor::Config::get_default_num_streams() {
    // bare minimum of streams (that evenly divides available number of core)
    const auto proc_type_table = get_proc_type_table();
    if (proc_type_table.empty()) {
        return 1;
    }
    const auto num_cores = proc_type_table[0][MAIN_CORE_PROC] + proc_type_table[0][EFFICIENT_CORE_PROC] +
                           proc_type_table[0][LP_EFFICIENT_CORE_PROC];
    if (0 == num_cores % 4)
        return std::max(4, num_cores / 4);
    else if (0 == num_cores % 5)
        return std::max(5, num_cores / 5);
    else if (0 == num_cores % 3)
        return std::max(3, num_cores / 3);
    else  // if user disables some cores say in BIOS, so we got weird #cores which is not easy to divide
        return 1;
}

IStreamsExecutor::Config IStreamsExecutor::Config::make_default_multi_threaded(
    const IStreamsExecutor::Config& initial) {
    const auto proc_type_table = get_proc_type_table();
    auto streamConfig = initial;

    if (proc_type_table.empty()) {
        return streamConfig;
    }

    int num_cores = proc_type_table[0][ALL_PROC];

    if ((proc_type_table[0][EFFICIENT_CORE_PROC] > 0 || proc_type_table[0][LP_EFFICIENT_CORE_PROC] > 0) &&
        proc_type_table[0][MAIN_CORE_PROC] > 0) {
        if (streamConfig._thread_preferred_core_type == ov::hint::SchedulingCoreType::ANY_CORE) {
            num_cores = proc_type_table[0][ALL_PROC];
        } else if (streamConfig._thread_preferred_core_type == ov::hint::SchedulingCoreType::PCORE_ONLY) {
            num_cores = proc_type_table[0][MAIN_CORE_PROC];
        } else if (streamConfig._thread_preferred_core_type == ov::hint::SchedulingCoreType::ECORE_ONLY) {
            num_cores = proc_type_table[0][EFFICIENT_CORE_PROC] + proc_type_table[0][LP_EFFICIENT_CORE_PROC];
        }
    }

    const auto threads = streamConfig._threads ? streamConfig._threads : num_cores;
    int threads_per_stream = streamConfig._streams ? std::max(1, threads / streamConfig._streams) : threads;
    if ((proc_type_table[0][EFFICIENT_CORE_PROC] > 0 || proc_type_table[0][LP_EFFICIENT_CORE_PROC] > 0) &&
        proc_type_table[0][MAIN_CORE_PROC] > 0 &&
        streamConfig._thread_preferred_core_type == ov::hint::SchedulingCoreType::ANY_CORE) {
        if (streamConfig._streams > 1) {
            threads_per_stream =
                std::min(std::min(proc_type_table[0][MAIN_CORE_PROC],
                                  proc_type_table[0][EFFICIENT_CORE_PROC] + proc_type_table[0][LP_EFFICIENT_CORE_PROC]),
                         threads_per_stream);
            while (1) {
                int streams_num = proc_type_table[0][MAIN_CORE_PROC] / threads_per_stream +
                                  proc_type_table[0][HYPER_THREADING_PROC] / threads_per_stream +
                                  proc_type_table[0][EFFICIENT_CORE_PROC] / threads_per_stream +
                                  proc_type_table[0][LP_EFFICIENT_CORE_PROC] / threads_per_stream;
                if (streams_num >= streamConfig._streams) {
                    break;
                } else if (threads_per_stream > 1) {
                    threads_per_stream--;
                } else {
                    // No further reduction can increase the number of streams.
                    break;
                }
            }
        }
    }
    streamConfig._threads_per_stream = threads_per_stream;
    streamConfig._threads = streamConfig._threads_per_stream * streamConfig._streams;
    streamConfig.update_executor_config();
    return streamConfig;
}

void IStreamsExecutor::Config::update_executor_config() {
    const auto proc_type_table = get_proc_type_table();
    bool streams_info_available = false;

    if (proc_type_table.empty() || proc_type_table[0][ALL_PROC] == 0) {
        if (_cpu_reservation) {
            OPENVINO_THROW("No CPU resources available for reservation. All available CPUs may already be reserved "
                           "by previously compiled models. Release those models or recompile them with a lower "
                           "INFERENCE_NUM_THREADS value to reserve fewer CPUs, then retry.");
        } else {
            return;
        }
    }

    if (!_streams_info_table.empty()) {
        streams_info_available = true;
        std::vector<int> threads_proc_type(HYPER_THREADING_PROC + 1, 0);
        int threads_all = 0;
        for (size_t i = 0; i < _streams_info_table.size(); i++) {
            if (_streams_info_table[i][NUMBER_OF_STREAMS] > 0) {
                int num_threads =
                    _streams_info_table[i][THREADS_PER_STREAM] * _streams_info_table[i][NUMBER_OF_STREAMS];
                threads_proc_type[_streams_info_table[i][PROC_TYPE]] += num_threads;
                threads_all += num_threads;
            }
        }
        if (threads_all == 0) {
            OPENVINO_THROW("streams_info_table is invalid!");
        }
        for (size_t i = ALL_PROC; i < threads_proc_type.size(); i++) {
            if (threads_proc_type[i] > proc_type_table[0][i]) {
                OPENVINO_THROW("Not enough CPU resources!");
            }
        }
    }

    if (!streams_info_available) {
        _streams_info_table.clear();

        const auto total_num_cores = proc_type_table[0][ALL_PROC];
        const auto total_num_big_cores = proc_type_table[0][MAIN_CORE_PROC] + proc_type_table[0][HYPER_THREADING_PROC];
        const auto total_num_little_cores =
            proc_type_table[0][EFFICIENT_CORE_PROC] + proc_type_table[0][LP_EFFICIENT_CORE_PROC];

        if ((total_num_little_cores == 0 && _thread_preferred_core_type == ov::hint::SchedulingCoreType::ECORE_ONLY) ||
            (total_num_big_cores == 0 && _thread_preferred_core_type == ov::hint::SchedulingCoreType::PCORE_ONLY) ||
            (proc_type_table.size() > 1 && _thread_preferred_core_type == ov::hint::SchedulingCoreType::PCORE_ONLY)) {
            _thread_preferred_core_type = ov::hint::SchedulingCoreType::ANY_CORE;
        }

        int num_cores = total_num_cores;
        if (_thread_preferred_core_type == ov::hint::SchedulingCoreType::PCORE_ONLY) {
            num_cores = total_num_big_cores;
        } else if (_thread_preferred_core_type == ov::hint::SchedulingCoreType::ECORE_ONLY) {
            num_cores = total_num_little_cores;
        }

        _streams = _streams > 0 ? (_cores_limit == true ? std::min(_streams, num_cores) : _streams) : _streams;
        if (_streams == 0) {
            set_config_zero_stream();
            return;
        }

        _threads_per_stream = (_threads_per_stream > 0 && _cores_limit)
                                  ? std::min(num_cores, _streams * _threads_per_stream) / _streams
                                  : 0;
        // _threads_per_stream = 0: not use tbb to create threads
        if (_threads_per_stream == 0) {
            _cpu_reservation = false;
            _cpu_pinning = false;
            return;
        }

        // create stream_info_table based on core type
        std::vector<int> stream_info(CPU_STREAMS_TABLE_SIZE, 0);
        stream_info[THREADS_PER_STREAM] = _threads_per_stream;
        stream_info[STREAM_NUMA_NODE_ID] = 0;
        stream_info[STREAM_SOCKET_ID] = 0;
        int cur_threads = _streams * _threads_per_stream;
        const int start = proc_type_table.size() > 1 ? 1 : 0;
        if (_thread_preferred_core_type == ov::hint::SchedulingCoreType::ECORE_ONLY) {
            const std::array<int, 2> ecore_types{EFFICIENT_CORE_PROC, LP_EFFICIENT_CORE_PROC};
            auto stream_slots = [&](int threads_per_stream) {
                int slots = 0;
                for (int core_type : ecore_types) {
                    for (size_t i = start; i < proc_type_table.size(); ++i) {
                        slots += proc_type_table[i][core_type] / threads_per_stream;
                    }
                }
                return slots;
            };
            int available_slots = stream_slots(_threads_per_stream);
            if (available_slots == 0) {
                int largest_pool = 0;
                for (int core_type : ecore_types) {
                    for (size_t i = start; i < proc_type_table.size(); ++i) {
                        largest_pool = std::max(largest_pool, proc_type_table[i][core_type]);
                    }
                }
                if (largest_pool == 0) {
                    set_config_zero_stream();
                    return;
                }
                _threads_per_stream = largest_pool;
                available_slots = stream_slots(_threads_per_stream);
            }
            _streams = std::min(_streams, available_slots);
            cur_threads = _streams * _threads_per_stream;
            int streams_remaining = _streams;
            int slots_remaining = available_slots;
            for (const int core_type : ecore_types) {
                int type_slots = 0;
                for (size_t i = start; i < proc_type_table.size(); ++i) {
                    type_slots += proc_type_table[i][core_type] / _threads_per_stream;
                }
                if (type_slots == 0 || streams_remaining == 0 || slots_remaining == 0) {
                    continue;
                }
                int type_streams = std::min(streams_remaining,
                                            (streams_remaining * type_slots + slots_remaining / 2) / slots_remaining);
                if (type_streams == 0) {
                    type_streams = 1;
                }
                int type_streams_remaining = type_streams;
                for (size_t i = start; i < proc_type_table.size() && type_streams_remaining > 0; ++i) {
                    const int capacity = proc_type_table[i][core_type];
                    const int row_slots = capacity / _threads_per_stream;
                    if (row_slots == 0) {
                        continue;
                    }
                    auto row_info = stream_info;
                    row_info[THREADS_PER_STREAM] = _threads_per_stream;
                    row_info[NUMBER_OF_STREAMS] = std::min(type_streams_remaining, row_slots);
                    row_info[PROC_TYPE] = core_type;
                    row_info[STREAM_NUMA_NODE_ID] = proc_type_table[i][PROC_NUMA_NODE_ID];
                    row_info[STREAM_SOCKET_ID] = proc_type_table[i][PROC_SOCKET_ID];
                    const int allocated_streams = row_info[NUMBER_OF_STREAMS];
                    cur_threads -= allocated_streams * _threads_per_stream;
                    type_streams_remaining -= allocated_streams;
                    _streams_info_table.push_back(std::move(row_info));
                }
                const int allocated_streams = type_streams - type_streams_remaining;
                streams_remaining -= allocated_streams;
                slots_remaining -= type_slots;
            }
        } else {
            std::vector<int> core_types;
            // A composite stream is needed when its first available pool cannot cover it alone.
            int first_pool_capacity = 0;
            for (size_t i = start; i < proc_type_table.size() && first_pool_capacity == 0; ++i) {
                for (const int core_type :
                     {MAIN_CORE_PROC, EFFICIENT_CORE_PROC, LP_EFFICIENT_CORE_PROC, HYPER_THREADING_PROC}) {
                    if (proc_type_table[i][core_type] > 0) {
                        first_pool_capacity = proc_type_table[i][core_type];
                        break;
                    }
                }
            }
            const bool has_all_proc_composite = _streams == 1 && _threads_per_stream > first_pool_capacity;
            if (has_all_proc_composite) {
                stream_info[NUMBER_OF_STREAMS] = _streams;
                stream_info[PROC_TYPE] = ALL_PROC;
                stream_info[STREAM_NUMA_NODE_ID] = proc_type_table.size() > 1 ? -1 : 0;
                stream_info[STREAM_SOCKET_ID] = proc_type_table.size() > 1 ? -1 : 0;
                _streams_info_table.push_back(stream_info);
            }
            if (_thread_preferred_core_type == ov::hint::SchedulingCoreType::PCORE_ONLY &&
                (proc_type_table[0][EFFICIENT_CORE_PROC] > 0 || proc_type_table[0][LP_EFFICIENT_CORE_PROC] > 0)) {
                core_types = {MAIN_CORE_PROC, HYPER_THREADING_PROC};
            } else {
                core_types = {MAIN_CORE_PROC, EFFICIENT_CORE_PROC, LP_EFFICIENT_CORE_PROC, HYPER_THREADING_PROC};
            }
            for (int j : core_types) {
                for (size_t i = start; i < proc_type_table.size(); i++) {
                    const int capacity = proc_type_table[i][j];
                    if (capacity <= 0 || cur_threads <= 0) {
                        continue;
                    }
                    auto row_info = stream_info;
                    row_info[NUMBER_OF_STREAMS] = 0;
                    row_info[THREADS_PER_STREAM] = _threads_per_stream;
                    if (has_all_proc_composite) {
                        row_info[THREADS_PER_STREAM] = std::min(capacity, cur_threads);
                    } else if (_threads_per_stream > capacity || cur_threads < _threads_per_stream) {
                        row_info[NUMBER_OF_STREAMS] = 1;
                        row_info[THREADS_PER_STREAM] = std::min(capacity, cur_threads);
                    } else {
                        row_info[NUMBER_OF_STREAMS] = std::min(capacity, cur_threads) / _threads_per_stream;
                    }
                    cur_threads -= row_info[NUMBER_OF_STREAMS] > 0
                                       ? row_info[NUMBER_OF_STREAMS] * row_info[THREADS_PER_STREAM]
                                       : row_info[THREADS_PER_STREAM];
                    row_info[PROC_TYPE] = j;
                    row_info[STREAM_NUMA_NODE_ID] = proc_type_table[i][PROC_NUMA_NODE_ID];
                    row_info[STREAM_SOCKET_ID] = proc_type_table[i][PROC_SOCKET_ID];
                    if (row_info[NUMBER_OF_STREAMS] > 0 || has_all_proc_composite) {
                        _streams_info_table.push_back(std::move(row_info));
                    }
                }
            }
        }
    }

    if (_cpu_pinning || _cpu_reservation) {
        reserve_available_cpus(_streams_info_table, _stream_processor_ids, _cpu_reservation ? CPU_USED : NOT_USED);
    }

    // Recaculate _streams, _threads and _threads_per_stream by _streams_info_table
    int num_streams = 0;
    _threads = 0;
    _sub_streams = 0;
    for (size_t i = 0; i < _streams_info_table.size(); i++) {
        if (_streams_info_table[i][NUMBER_OF_STREAMS] > 0) {
            num_streams += _streams_info_table[i][NUMBER_OF_STREAMS];
            _threads += _streams_info_table[i][NUMBER_OF_STREAMS] * _streams_info_table[i][THREADS_PER_STREAM];
        } else if (_streams_info_table[i][NUMBER_OF_STREAMS] == -1) {
            _sub_streams += 1;
        }
    }
    _threads_per_stream = _streams_info_table[0][THREADS_PER_STREAM];
    _streams = _streams > 0 ? num_streams : _streams;

#ifdef ENABLE_OPENVINO_DEBUG
    OPENVINO_DEBUG("[ threading ] proc_type_table:");
    for (size_t i = 0; i < proc_type_table.size(); i++) {
        OPENVINO_DEBUG(proc_type_table[i][ALL_PROC],
                       proc_type_table[i][MAIN_CORE_PROC],
                       " ",
                       proc_type_table[i][EFFICIENT_CORE_PROC],
                       " ",
                       proc_type_table[i][HYPER_THREADING_PROC],
                       " ",
                       proc_type_table[i][PROC_NUMA_NODE_ID],
                       " ",
                       proc_type_table[i][PROC_SOCKET_ID]);
    }

    OPENVINO_DEBUG("[ threading ] streams_info_table:");
    for (size_t i = 0; i < _streams_info_table.size(); i++) {
        OPENVINO_DEBUG(_streams_info_table[i][NUMBER_OF_STREAMS],
                       " ",
                       _streams_info_table[i][PROC_TYPE],
                       " ",
                       _streams_info_table[i][THREADS_PER_STREAM],
                       " ",
                       _streams_info_table[i][STREAM_NUMA_NODE_ID],
                       " ",
                       _streams_info_table[i][STREAM_SOCKET_ID]);
    }
    OPENVINO_DEBUG("[ threading ] )", _name, ": ", _streams, "(", _threads, ")");
#endif
}

void IStreamsExecutor::Config::update_executor_config(bool lock) {
    if (lock) {
        {
            std::lock_guard<std::mutex> lock{_streams_executor_mutex};
            update_executor_config();
        }
    } else {
        update_executor_config();
    }
}

void IStreamsExecutor::Config::set_config_zero_stream() {
    std::vector<std::vector<int>> proc_type_table = get_proc_type_table();
    int core_type = MAIN_CORE_PROC;
    int numa_id = 0;
    int socket_id = 0;

    if (proc_type_table.size() > 0) {
        core_type = proc_type_table[0][MAIN_CORE_PROC] > 0
                        ? MAIN_CORE_PROC
                        : (proc_type_table[0][EFFICIENT_CORE_PROC] > 0
                               ? EFFICIENT_CORE_PROC
                               : (proc_type_table[0][LP_EFFICIENT_CORE_PROC] > 0 ? LP_EFFICIENT_CORE_PROC
                                                                                 : HYPER_THREADING_PROC));
        numa_id = std::max(0, proc_type_table[0][PROC_NUMA_NODE_ID]);
        socket_id = std::max(0, proc_type_table[0][PROC_SOCKET_ID]);
    }
    _streams_info_table.push_back({1, core_type, 1, numa_id, socket_id});
    _cpu_reservation = false;
    _cpu_pinning = false;
}

}  // namespace threading
}  // namespace ov
