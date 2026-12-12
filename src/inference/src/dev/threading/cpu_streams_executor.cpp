// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/threading/cpu_streams_executor.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <thread>
#include <vector>

#include "dev/threading/parallel_custom_arena.hpp"
#include "dev/threading/thread_affinity.hpp"
#include "openvino/itt.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/runtime/threading/cpu_streams_executor_internal.hpp"
#include "openvino/runtime/threading/cpu_streams_info.hpp"
#include "openvino/runtime/threading/executor_manager.hpp"
#include "openvino/runtime/threading/thread_local.hpp"

namespace ov {
namespace threading {
struct CPUStreamsExecutor::Impl {
    struct StreamIdPool {
        std::mutex _mutex;
        int _nextId = 0;
        std::queue<int> _availableIds;
    };

    struct Stream {
#if OV_THREAD == OV_THREAD_TBB || OV_THREAD == OV_THREAD_TBB_AUTO || OV_THREAD == OV_THREAD_TBB_ADAPTIVE
        struct Observer : public custom::task_scheduler_observer {
            CpuSet _mask;
            int _ncpus = 0;
            int _threadBindingStep = 0;
            std::vector<int> _cpu_ids;
            Observer(custom::task_arena& arena, CpuSet mask, int ncpus, const std::vector<int> cpu_ids = {})
                : custom::task_scheduler_observer(arena),
                  _mask{std::move(mask)},
                  _ncpus(ncpus),
                  _cpu_ids(cpu_ids) {}
            void on_scheduler_entry(bool) override {
                pin_thread_to_vacant_core(tbb::this_task_arena::current_thread_index(),
                                          _threadBindingStep,
                                          _ncpus,
                                          _mask,
                                          _cpu_ids);
            }
            void on_scheduler_exit(bool) override {
                pin_current_thread_by_mask(_ncpus, _mask);
            }
            ~Observer() override = default;
        };
#endif
        explicit Stream(Impl* impl) : _streamIdPool(impl->_streamIdPool) {
            {
                std::lock_guard<std::mutex> lock{_streamIdPool->_mutex};
                if (_streamIdPool->_availableIds.empty()) {
                    _streamId = _streamIdPool->_nextId++;
                } else {
                    _streamId = _streamIdPool->_availableIds.front();
                    _streamIdPool->_availableIds.pop();
                }
            }
            _numaNodeId =
                impl->_config.get_streams()
                    ? impl->_usedNumaNodes.at((_streamId % impl->_config.get_streams()) /
                                              ((impl->_config.get_streams() + impl->_usedNumaNodes.size() - 1) /
                                               impl->_usedNumaNodes.size()))
                    : impl->_usedNumaNodes.at(_streamId % impl->_usedNumaNodes.size());
#if OV_THREAD == OV_THREAD_TBB || OV_THREAD == OV_THREAD_TBB_AUTO || OV_THREAD == OV_THREAD_TBB_ADAPTIVE
            if (impl->_config.get_streams_info_table().size() > 0) {
                init_stream(impl);
            }
#elif OV_THREAD == OV_THREAD_OMP
            omp_set_num_threads(impl->_config.get_threads_per_stream());
            if (!check_open_mp_env_vars(false) && impl->_config.get_cpu_pinning()) {
                CpuSet processMask;
                int ncpus = 0;
                std::tie(processMask, ncpus) = get_process_mask();
                if (nullptr != processMask) {
                    parallel_nt(impl->_config.get_threads_per_stream(), [&](int threadIndex, int threadsPerStream) {
                        int thrIdx = _streamId * impl->_config.get_threads_per_stream() + threadIndex +
                                     impl->_config.get_thread_binding_offset();
                        pin_thread_to_vacant_core(thrIdx, impl->_config.get_thread_binding_step(), ncpus, processMask);
                    });
                }
            }
#endif
        }
        ~Stream() {
            {
                std::lock_guard<std::mutex> lock{_streamIdPool->_mutex};
                _streamIdPool->_availableIds.push(_streamId);
            }
#if OV_THREAD == OV_THREAD_TBB || OV_THREAD == OV_THREAD_TBB_AUTO || OV_THREAD == OV_THREAD_TBB_ADAPTIVE
            if (nullptr != _observer) {
                _observer->observe(false);
            }
#endif
        }

#if OV_THREAD == OV_THREAD_TBB || OV_THREAD == OV_THREAD_TBB_AUTO || OV_THREAD == OV_THREAD_TBB_ADAPTIVE
        custom::core_type_id map_proc_kind_to_tbb_core_type(const std::vector<custom::core_type_id>& sys_core_types,
                                                            const int proc_kind) {
            if (sys_core_types.empty()) {
                return custom::task_arena::automatic;
            }

            switch (proc_kind) {
            case MAIN_CORE_PROC:
            case HYPER_THREADING_PROC:
                return sys_core_types.back();
            case EFFICIENT_CORE_PROC:
                return sys_core_types.size() >= 2 ? *(sys_core_types.end() - 2) : sys_core_types.back();
            case LP_EFFICIENT_CORE_PROC:
                return sys_core_types.front();
            default:
                return sys_core_types.back();
            }
        }

        std::vector<custom::core_type_id> map_proc_kinds_to_tbb_core_types(
            const std::vector<custom::core_type_id>& sys_core_types,
            const std::vector<int>& proc_kinds) {
            std::vector<custom::core_type_id> mapped_core_types;
            mapped_core_types.reserve(proc_kinds.size());

            for (const auto proc_kind : proc_kinds) {
                const auto core_type = map_proc_kind_to_tbb_core_type(sys_core_types, proc_kind);
                if (core_type != custom::task_arena::automatic &&
                    std::find(mapped_core_types.begin(), mapped_core_types.end(), core_type) ==
                        mapped_core_types.end()) {
                    mapped_core_types.push_back(core_type);
                }
            }

            return mapped_core_types;
        }

        void create_tbb_task_arena(Impl* impl,
                                   const int stream_id,
                                   const StreamCreateType stream_type,
                                   const int concurrency,
                                   const std::vector<int>& core_types,
                                   const int numa_node_id,
                                   const int socket_id,
                                   const int max_threads_per_core) {
            auto stream_processors = impl->_config.get_stream_processor_ids();
            _numaNodeId = numa_node_id;
            _socketId = socket_id;
            auto _stream_type = stream_type;
#    if (TBB_INTERFACE_VERSION < 12000)
            const auto tbb_version = tbb::TBB_runtime_interface_version();
#    else
            const auto tbb_version = TBB_runtime_interface_version();
#    endif
            if (_stream_type == STREAM_WITH_CORE_TYPE) {
                int version_major = tbb_version / 10;
                int version_patch = tbb_version % 10;
                bool support_core_types = false;
                if ((version_major == TBB_VERSION_MAJOR_CORE_TYPES_WINDOWS &&
                     version_patch >= TBB_VERSION_PATCH_CORE_TYPES_WINDOWS) ||
                    (version_major == TBB_VERSION_MAJOR_CORE_TYPES_LINUX &&
                     version_patch >= TBB_VERSION_PATCH_CORE_TYPES_LINUX)) {
                    support_core_types = true;
                }
                if (core_types.size() == 1 || (core_types.size() > 1 && support_core_types)) {
                    _stream_type = STREAM_WITH_CORE_TYPE;
                } else {
                    _stream_type = STREAM_WITHOUT_PARAM;
                }
            }
            const int group_base = get_num_processor_groups() > 1 ? stream_id : -1;
            if (_stream_type == STREAM_WITHOUT_PARAM) {
                // On multi-group Windows (group_base >= 0) distribute the arena's threads across processor
                // groups; max_threads_per_core is dropped so tbbbind does not confine it to one group.
                if (group_base >= 0) {
                    _taskArena.reset(new custom::task_arena{custom::task_arena::constraints{}
                                                                .set_max_concurrency(concurrency)
                                                                .set_processor_group_base(group_base)});
                } else {
                    _taskArena.reset(new custom::task_arena{custom::task_arena::constraints{}
                                                                .set_max_concurrency(concurrency)
                                                                .set_max_threads_per_core(max_threads_per_core)});
                }
            } else if (_stream_type == STREAM_WITH_NUMA_ID) {
                // Numa node id has used different mapping methods in TBBBind since oneTBB 2021.4.0
#    if USE_TBBBIND_2_5
                auto real_numa_node_id = _numaNodeId;
#    else
                auto real_numa_node_id = get_org_numa_id(_numaNodeId);
                if (tbb_version >= 12040) {
                    real_numa_node_id = _numaNodeId;
                }
#    endif
                // On multi-group Windows (group_base >= 0) distribute the arena's threads across processor
                // groups; max_threads_per_core is dropped so tbbbind does not confine it to one group.
                if (group_base >= 0) {
                    _taskArena.reset(new custom::task_arena{custom::task_arena::constraints{}
                                                                .set_max_concurrency(concurrency)
                                                                .set_processor_group_base(group_base)});
                } else {
                    _taskArena.reset(new custom::task_arena{custom::task_arena::constraints{}
                                                                .set_numa_id(real_numa_node_id)
                                                                .set_max_concurrency(concurrency)
                                                                .set_max_threads_per_core(max_threads_per_core)});
                }
            } else if (_stream_type == STREAM_WITH_CORE_TYPE) {
                // sys_core_types = [LPECore, Ecore, Pcore]
                const auto sys_core_types = custom::info::core_types();
                const auto mapped_core_types = map_proc_kinds_to_tbb_core_types(sys_core_types, core_types);
                auto constraints = custom::task_arena::constraints{}
                                       .set_max_concurrency(concurrency)
                                       .set_max_threads_per_core(max_threads_per_core);

                if (mapped_core_types.empty()) {
                    _taskArena.reset(new custom::task_arena{constraints});
                } else if (mapped_core_types.size() == 1) {
                    _taskArena.reset(new custom::task_arena{constraints.set_core_type(mapped_core_types.front())});
                } else {
                    _taskArena.reset(new custom::task_arena{constraints.set_core_types(mapped_core_types)});
                }
            } else {
                _taskArena.reset(new custom::task_arena{concurrency});
                _cpu_ids =
                    stream_id < static_cast<int>(stream_processors.size()) ? stream_processors[stream_id] : _cpu_ids;
                if (_cpu_ids.size() > 0) {
                    CpuSet processMask;
                    int ncpus = 0;
                    std::tie(processMask, ncpus) = get_process_mask();
                    if (nullptr != processMask) {
                        _observer.reset(new Observer{*_taskArena, std::move(processMask), ncpus, _cpu_ids});
                        _observer->observe(true);
                    }
                }
            }
        }
        void init_stream(Impl* impl) {
            int concurrency;
            std::vector<int> cpu_core_types;
            int numa_node_id;
            int socket_id;
            int max_threads_per_core;
            StreamCreateType stream_type;
            const auto org_proc_type_table = get_org_proc_type_table();
            int streams_num = impl->_config.get_streams();
            const auto stream_id = streams_num == 0 ? 0 : _streamId % streams_num;
            _rank = impl->_config.get_rank();
            get_cur_stream_info(stream_id,
                                impl->_config.get_cpu_pinning(),
                                org_proc_type_table,
                                impl->_config.get_streams_info_table(),
                                stream_type,
                                concurrency,
                                cpu_core_types,
                                numa_node_id,
                                socket_id,
                                max_threads_per_core);
            if (concurrency <= 0) {
                return;
            }
            create_tbb_task_arena(impl,
                                  stream_id,
                                  stream_type,
                                  concurrency,
                                  cpu_core_types,
                                  numa_node_id,
                                  socket_id,
                                  max_threads_per_core);
        }
#endif

        // Shared with Impl: keeps the pool alive even if this Stream outlives Impl,
        // so ~Stream() never dereferences a dangling Impl*.
        std::shared_ptr<StreamIdPool> _streamIdPool;
        int _streamId = 0;
        int _numaNodeId = 0;
        int _socketId = 0;
        bool _execute = false;
        std::vector<int> _rank;
        std::queue<Task> _taskQueue;
#if OV_THREAD == OV_THREAD_TBB || OV_THREAD == OV_THREAD_TBB_AUTO || OV_THREAD == OV_THREAD_TBB_ADAPTIVE
        std::unique_ptr<custom::task_arena> _taskArena;
        std::unique_ptr<Observer> _observer;
        std::vector<int> _cpu_ids;
#endif
    };
    // if the thread is created by CPUStreamsExecutor, the Impl::Stream of the thread is stored by tbb Class
    // enumerable_thread_specific, the alias is ThreadLocal, the limitations of ThreadLocal please refer to
    // https://spec.oneapi.io/versions/latest/elements/oneTBB/source/thread_local_storage/enumerable_thread_specific_cls.html
    // if the thread is created by customer, the Impl::Stream of the thread will be stored in variable _stream_map, and
    // will be counted by thread_local t_stream_count_map.
    // when the customer's thread is destoryed, the stream's count will became 1,
    // Call local() will reuse one of them, and release others.
    // it's only a workaround for ticket CVS-111490, please be carefully when need to modify
    // CustomeThreadLocal::local(), especially like operations that will affect the count of
    // CustomThreadLocal::ThreadId
    class CustomThreadLocal : public ThreadLocal<std::shared_ptr<Stream>>,
                              public std::enable_shared_from_this<CustomThreadLocal> {
    public:
        CustomThreadLocal(std::function<std::shared_ptr<Stream>()> callback_construct, Impl* impl)
            : ThreadLocal<std::shared_ptr<Stream>>(std::move(callback_construct)),
              _impl(impl) {
            _executor_thread_id = std::this_thread::get_id();
        }
        void cleanup(std::thread::id thread_id) {
            std::lock_guard<std::mutex> guard(_stream_map_mutex);
            auto item = _stream_map.find(thread_id);
            if (item != _stream_map.end()) {
                _stream_map.erase(item);
            }
        }
        struct ThreadCleaner {
            struct ResourceKeeper {
                // The crt call the atexit released the global variable before thread exit
                // Need to call the map's clear to set the size to 0
                // Or the thread exit callback will double free the map's content
                ~ResourceKeeper() {
                    std::lock_guard<std::mutex> lock(_mutex);
                    _mapdata.clear();
                }
                std::mutex _mutex;
                std::multimap<std::thread::id, std::weak_ptr<CustomThreadLocal>> _mapdata;
            };
            static ResourceKeeper global_resource_holder;

            ThreadCleaner(std::thread::id thread_id) : _thread_id(thread_id) {}
            void add(std::weak_ptr<CustomThreadLocal> parent) {
                std::lock_guard<std::mutex> lock(global_resource_holder._mutex);
                global_resource_holder._mapdata.insert({_thread_id, parent});
            }
            ~ThreadCleaner() {
                std::vector<std::shared_ptr<CustomThreadLocal>> parent_ptr;
                {
                    // Releaese the global lock as soon as possible
                    std::lock_guard<std::mutex> lock(global_resource_holder._mutex);
                    auto range = global_resource_holder._mapdata.equal_range(_thread_id);
                    for (auto it = range.first; it != range.second; ++it) {
                        parent_ptr.push_back(it->second.lock());
                    }
                    if (!parent_ptr.empty()) {
                        global_resource_holder._mapdata.erase(range.first, range.second);
                    }
                }
                for (auto& parent : parent_ptr) {
                    if (parent) {
                        parent->cleanup(_thread_id);
                    }
                }
            }

        private:
            std::thread::id _thread_id;
        };
        std::shared_ptr<Stream> local() {
            auto id = std::this_thread::get_id();
            if (id == _executor_thread_id) {
                return ThreadLocal<std::shared_ptr<Stream>>::local();
            }

            // ensure ThreadCleaner is created only once per thread exit
            thread_local ThreadCleaner t_cleaner(id);
            {
                std::lock_guard<std::mutex> guard(_stream_map_mutex);
                auto search = _stream_map.find(id);
                if (search != _stream_map.end()) {
                    return search->second;
                }
            }
            std::shared_ptr<Impl::Stream> stream = std::make_shared<Impl::Stream>(_impl);
            t_cleaner.add(this->shared_from_this());
            {
                std::lock_guard<std::mutex> guard(_stream_map_mutex);
                _stream_map[id] = stream;
            }
            return stream;
        }

        bool find_thread_id() {
            auto id = std::this_thread::get_id();
            if (id == _executor_thread_id) {
                return true;
            }
            std::lock_guard<std::mutex> guard(_stream_map_mutex);
            auto item = _stream_map.find(id);
            return item != _stream_map.end();
        }

    private:
        Impl* _impl;
        std::map<std::thread::id, std::shared_ptr<Impl::Stream>> _stream_map;
        std::mutex _stream_map_mutex;
        std::thread::id _executor_thread_id;
    };

    explicit Impl(const Config& config) : _config{config} {
        _streams = std::make_shared<CustomThreadLocal>(
            [this] {
                return std::make_shared<Impl::Stream>(this);
            },
            this);
        auto numaNodes = get_available_numa_nodes();
        int streams_num = _config.get_streams();
        auto processor_ids = _config.get_stream_processor_ids();
        if (streams_num != 0) {
            std::copy_n(std::begin(numaNodes),
                        std::min<std::size_t>(streams_num, numaNodes.size()),
                        std::back_inserter(_usedNumaNodes));
        } else {
            _usedNumaNodes = std::move(numaNodes);
        }
        for (auto streamId = 0; streamId < streams_num; ++streamId) {
            if (_config.get_cpu_reservation()) {
                std::lock_guard<std::mutex> lock(_cpu_ids_mutex);
                _cpu_ids_all.insert(_cpu_ids_all.end(), processor_ids[streamId].begin(), processor_ids[streamId].end());
            }
            _threads.emplace_back([this, streamId] {
                openvino::itt::threadName(_config.get_name() + "_" + std::to_string(streamId));
                for (bool stopped = false; !stopped;) {
                    Task task;
                    {
                        std::unique_lock<std::mutex> lock(_mutex);
                        _queueCondVar.wait(lock, [&] {
                            return !_taskQueue.empty() || (stopped = _isStopped);
                        });
                        if (!_taskQueue.empty()) {
                            task = std::move(_taskQueue.front());
                            _taskQueue.pop();
                        }
                    }
                    if (task) {
                        Execute(task, *(_streams->local()));
                    }
                }
            });
        }
    }

    void Enqueue(Task task) {
        {
            std::lock_guard<std::mutex> lock(_mutex);
            _taskQueue.emplace(std::move(task));
        }
        _queueCondVar.notify_one();
    }

    void Execute(const Task& task, Stream& stream) {
#if OV_THREAD == OV_THREAD_TBB || OV_THREAD == OV_THREAD_TBB_AUTO || OV_THREAD == OV_THREAD_TBB_ADAPTIVE
        auto& arena = stream._taskArena;
        if (nullptr != arena) {
            arena->execute(task);
        } else {
            task();
        }
#elif OV_THREAD == OV_THREAD_SEQ
        if (_config.get_cpu_pinning()) {
            ScopedThreadAffinity affinity_guard;
            pin_stream_to_cpus(stream);
            task();
        } else {
            task();
        }
#else
        task();
#endif
    }

    void pin_stream_to_cpus(Stream& stream) {
#if OV_THREAD == OV_THREAD_SEQ
        auto proc_type_table = get_org_proc_type_table();
        // Use the process baseline mask for choosing a vacant core to pin to.
        CpuSet process_mask;
        int process_ncpus = 0;
        std::tie(process_mask, process_ncpus) = get_process_mask();
        if (get_num_numa_nodes() > 1) {
            pin_current_thread_to_socket(stream._numaNodeId);
        } else if (proc_type_table.size() == 1 && proc_type_table[0][EFFICIENT_CORE_PROC] == 0) {
            if (nullptr != process_mask) {
                pin_thread_to_vacant_core(stream._streamId + _config.get_thread_binding_offset(),
                                          _config.get_thread_binding_step(),
                                          process_ncpus,
                                          process_mask);
            }
        }
#endif
    }

    void Defer(Task task) {
        auto& stream = *(_streams->local());
        stream._taskQueue.push(std::move(task));
        if (!stream._execute) {
            stream._execute = true;
            std::exception_ptr failure;
            while (!stream._taskQueue.empty()) {
                auto current = std::move(stream._taskQueue.front());
                stream._taskQueue.pop();
                try {
                    Execute(current, stream);
                } catch (...) {
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            }
            stream._execute = false;
            if (failure) {
                std::rethrow_exception(failure);
            }
        }
    }

    Config _config;
    std::shared_ptr<StreamIdPool> _streamIdPool = std::make_shared<StreamIdPool>();
    std::vector<std::thread> _threads;
    std::mutex _mutex;
    std::condition_variable _queueCondVar;
    std::queue<Task> _taskQueue;
    bool _isStopped = false;
    std::vector<int> _usedNumaNodes;
    std::shared_ptr<CustomThreadLocal> _streams;
    std::vector<int> _cpu_ids_all;
    std::mutex _cpu_ids_mutex;
};

CPUStreamsExecutor::Impl::CustomThreadLocal::ThreadCleaner::ResourceKeeper
    CPUStreamsExecutor::Impl::CustomThreadLocal::ThreadCleaner::global_resource_holder;

int CPUStreamsExecutor::get_stream_id() {
    if (!_impl->_streams->find_thread_id()) {
        return 0;
    }
    auto stream = _impl->_streams->local();
    return stream->_streamId;
}

int CPUStreamsExecutor::get_streams_num() {
    return _impl->_config.get_streams();
}

int CPUStreamsExecutor::get_numa_node_id() {
    if (!_impl->_streams->find_thread_id()) {
        return 0;
    }
    auto stream = _impl->_streams->local();
    return stream->_numaNodeId;
}

int CPUStreamsExecutor::get_socket_id() {
    if (!_impl->_streams->find_thread_id()) {
        return 0;
    }
    auto stream = _impl->_streams->local();
    return stream->_socketId;
}

std::vector<int> CPUStreamsExecutor::get_rank() {
    auto stream = _impl->_streams->local();
    return stream->_rank;
}

void CPUStreamsExecutor::cpu_reset() {
    {
        std::lock_guard<std::mutex> lock(_impl->_cpu_ids_mutex);
        if (!_impl->_cpu_ids_all.empty()) {
            set_cpu_used(_impl->_cpu_ids_all, NOT_USED);
            _impl->_cpu_ids_all.clear();
        }
    }
}

CPUStreamsExecutor::CPUStreamsExecutor(const IStreamsExecutor::Config& config) : _impl{new Impl{config}} {}

CPUStreamsExecutor::~CPUStreamsExecutor() {
    {
        std::lock_guard<std::mutex> lock(_impl->_mutex);
        _impl->_isStopped = true;
    }
    _impl->_queueCondVar.notify_all();
    for (auto& thread : _impl->_threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
}

void CPUStreamsExecutor::execute(Task task) {
    _impl->Defer(std::move(task));
}

void CPUStreamsExecutor::run(Task task) {
    if (0 == _impl->_config.get_streams()) {
        _impl->Defer(std::move(task));
    } else {
        _impl->Enqueue(std::move(task));
    }
}

}  // namespace threading
}  // namespace ov
