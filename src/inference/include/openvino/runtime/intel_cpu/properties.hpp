// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief A header for advanced hardware related properties for CPU device
 *        To use in set_property, compile_model, import_model, get_property methods
 *
 * @file openvino/runtime/intel_cpu/properties.hpp
 */
#pragma once

#include "openvino/runtime/properties.hpp"

namespace ov {

/**
 * @defgroup ov_runtime_cpu_prop_cpp_api Intel CPU specific properties
 * @ingroup ov_runtime_cpp_api
 * Set of Intel CPU specific properties.
 */

/**
 * @brief Namespace with Intel CPU specific properties
 */
namespace intel_cpu {

/**
 * @enum       TbbPartitioner
 * @brief      This enum contains definition of the type of TBB partitioner.
 */
enum class TbbPartitioner {
    NONE = 0,    //!<  None value
    STATIC = 1,  //!<  Static partitioner
    AUTO = 2     //!<  Auto partitioner
};

/** @cond INTERNAL */
inline std::ostream& operator<<(std::ostream& os, const TbbPartitioner& tbb_partitioner) {
    switch (tbb_partitioner) {
    case TbbPartitioner::STATIC:
        return os << "STATIC";
    case TbbPartitioner::AUTO:
        return os << "AUTO";
    case TbbPartitioner::NONE:
        return os << "NONE";
    default:
        OPENVINO_THROW("Unsupported tbb partitioner!");
    }
}

inline std::istream& operator>>(std::istream& is, TbbPartitioner& tbb_partitioner) {
    std::string str;
    is >> str;
    if (str == "STATIC") {
        tbb_partitioner = TbbPartitioner::STATIC;
    } else if (str == "AUTO") {
        tbb_partitioner = TbbPartitioner::AUTO;
    } else if (str == "NONE") {
        tbb_partitioner = TbbPartitioner::NONE;
    } else {
        OPENVINO_THROW("Unsupported tbb partitioner: ", str);
    }
    return is;
}
/** @endcond */

/**
 * @brief This property defines the type of TBB partitioner in parallel.
 * @ingroup ov_runtime_cpp_prop_api
 *
 * Developer can use this property to select the type of TBB partitioner.
 *
 * The following code is an example to set auto partitioner. It is STATIC by default.
 *
 * @code
 * ie.set_property(ov::intel_cpu::tbb_partitioner(ov::intel_cpu::TbbPartitioner::AUTO));
 * @endcode
 */
static constexpr Property<TbbPartitioner> tbb_partitioner{"TBB_PARTITIONER"};

/**
 * @brief This property define whether to perform denormals optimization.
 * @ingroup ov_runtime_cpu_prop_cpp_api
 *
 * Computation with denormals is very time consuming. FTZ(Flushing denormals to zero) and DAZ(Denormals as zero)
 * could significantly improve the performance, but it does not comply with IEEE standard. In most cases, this behavior
 * has little impact on model accuracy. Users could enable this optimization if no or acceptable accuracy drop is seen.
 * The following code enables denormals optimization
 *
 * @code
 * ie.set_property(ov::denormals_optimization(true)); // enable denormals optimization
 * @endcode
 *
 * The following code disables denormals optimization
 *
 * @code
 * ie.set_property(ov::denormals_optimization(false)); // disable denormals optimization
 * @endcode
 */
static constexpr Property<bool> denormals_optimization{"CPU_DENORMALS_OPTIMIZATION"};

/**
 * @brief This property defines threshold for sparse weights decompression feature activation
 * @ingroup ov_runtime_cpu_prop_cpp_api
 *
 * Sparse weights decompression feature allows to pack weights for Matrix Multiplication operations directly in the CPU
 * plugin at the model compilation stage and store non-zero values in a special packed format. Then, during the
 * execution of the model, the weights are unpacked and used in the computational kernel. Since the weights are loaded
 * from DDR/L3 cache in the packed format this significantly decreases memory consumption and as a consequence improve
 * inference performance. The following code allows to set the sparse rate value.
 *
 * @code
 * core.set_property(ov::intel_cpu::sparse_weights_decompression_rate(0.8));
 * @endcode
 */
static constexpr Property<float> sparse_weights_decompression_rate{"CPU_SPARSE_WEIGHTS_DECOMPRESSION_RATE"};

/**
 * @brief This CPU-specific opt-in property runs synchronous inference directly on the calling
 * application thread instead of dispatching to a worker thread.
 * @ingroup ov_runtime_cpu_prop_cpp_api
 *
 * Intended for workloads where multiple application threads share one compiled model, each
 * driving its own synchronous request. Set ov::num_streams to the number of application threads that
 * run inference concurrently; each stream provides one internal graph slot.
 *
 * @code
 * const int num_app_threads = 4;
 * core.compile_model(model,
 *                    "CPU",
 *                    ov::AnyMap{{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
 *                               {ov::num_streams.name(), num_app_threads}});
 * @endcode
 *
 * @note Without ov::num_streams, the default ov::hint::performance_mode(LATENCY) resolves to a single
 * stream, so all application threads share one graph slot and run one at a time. ov::num_streams(0)
 * also resolves to a single stream with this property. Check get_property(ov::num_streams) on the
 * compiled model for the effective stream count.
 *
 * @note Falls back to the regular async pipeline when exclusive async requests are enabled or
 * ov::hint::model_distribution_policy contains TENSOR_PARALLEL (with or without
 * ov::intel_cpu::enable_tensor_parallel). The fallback is reported only by this property's own
 * get_property() on the compiled model, which returns the effective value (false); a log line is
 * emitted in debug builds only.
 * @note CPU pinning defaults to false with this property, since inline inference would otherwise
 * change the caller thread's own affinity. Explicitly passing ov::hint::enable_cpu_pinning(true)
 * together with this property is rejected with an exception at compile_model() time.
 * @note Denormals (FTZ/DAZ) isolation of the calling thread is x86-64 only. On other architectures the
 * calling thread's floating-point state is neither modified nor restored, which matches the platform
 * scope of ov::intel_cpu::denormals_optimization.
 * @note Each call runs on a free internal graph slot. Up to NUM_STREAMS concurrent application threads
 * run in parallel. Beyond that, extra threads wait for a slot to free up. Results stay correct, but
 * parallelism is capped at NUM_STREAMS.
 * @note On multi-socket (NUMA) systems, CPU pinning is disabled, so the OS can schedule caller threads
 * on any NUMA node. Each internal graph's memory, however, stays on the NUMA node of its stream.
 * This includes memory migrated under ov::hint::performance_mode(LATENCY). Callers running on a
 * different node therefore see remote memory access latency and reduced NUMA locality. To keep
 * locality, bind each application thread to the node of the stream it is expected to use, or limit
 * the model to one NUMA node.
 * @note Every stream runs exactly one thread: there is no intra-op parallelism inside an inference.
 * ov::inference_num_threads therefore does not set threads per stream. It is ignored under
 * ov::hint::performance_mode(LATENCY) and otherwise only caps the number of streams, e.g.
 * ov::inference_num_threads(8) yields up to 8 streams of 1 thread. get_property(ov::inference_num_threads)
 * on the compiled model reports the resolved total thread count (equal to the stream count), not the
 * requested value.
 * @note Only infer() runs on the calling thread. start_async() still dispatches to the internal worker
 * threads, but those workers now run one thread per stream, unpinned, with the stream count planned
 * for this property, so asynchronous throughput and latency can differ from a model compiled without
 * it. Callbacks still run on the CPU callback executor.
 * @note cancel() is observed at node boundaries, not inside a running kernel. A cancelled infer()
 * returns to its calling thread (throwing ov::Cancelled) after the currently executing node finishes.
 */
static constexpr Property<bool> multi_app_thread_sync_execution{"CPU_MULTI_APP_THREAD_SYNC_EXECUTION"};

}  // namespace intel_cpu
}  // namespace ov
