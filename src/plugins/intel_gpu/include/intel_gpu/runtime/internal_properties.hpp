// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/runtime/shape_predictor.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"

#include "intel_gpu/primitives/implementation_desc.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"

namespace ov::intel_gpu {

// Internal transition switch, intentionally absent from the installed public GPU properties.
static constexpr Property<bool> export_hsm_format{"GPU_EXPORT_HSM_FORMAT"};

/**
 * @brief Read-only property to get GPU driver version
 */
static constexpr Property<std::string, PropertyMutability::RO> driver_version{"GPU_DRIVER_VERSION"};

/**
 * @brief Read-only property to get GPU device_id
 */
static constexpr Property<std::string, PropertyMutability::RO> device_id{"GPU_DEVICE_ID"};

/**
 * @brief Read-only property carrying the compile-time GPU runtime tag ("OCL"/"ZE"/"SYCL").
 * Folded into the model cache key so OCL and ZE builds never share a cache blob.
 * The key string is a cache-compatibility constant - do not rename across releases.
 */
static constexpr Property<std::string, PropertyMutability::RO> runtime_type{"GPU_RUNTIME_TYPE"};

enum class QueueTypes : int16_t {
    in_order,
    out_of_order
};

inline std::ostream& operator<<(std::ostream& os, const QueueTypes& val) {
    switch (val) {
        case QueueTypes::in_order: os << "in-order"; break;
        case QueueTypes::out_of_order: os << "out-of-order"; break;
        default: os << "unknown";
    }

    return os;
}

inline std::istream& operator>>(std::istream& is, QueueTypes& val) {
    std::string str;
    is >> str;
    if (str == "in-order") {
        val = QueueTypes::in_order;
    } else if (str == "out-of-order") {
        val = QueueTypes::out_of_order;
    } else {
        OPENVINO_THROW("Unsupported QueueTypes value: ", str);
    }
    return is;
}

enum class DumpFormat : uint8_t {
    binary = 0,
    text = 1,
    text_raw = 2,
};

inline std::ostream& operator<<(std::ostream& os, const DumpFormat& val) {
    switch (val) {
        case DumpFormat::binary: os << "binary"; break;
        case DumpFormat::text: os << "text"; break;
        case DumpFormat::text_raw: os << "text_raw"; break;
        default: os << "unknown";
    }

    return os;
}

inline std::istream& operator>>(std::istream& is, DumpFormat& val) {
    std::string str;
    is >> str;
    if (str == "binary") {
        val = DumpFormat::binary;
    } else if (str == "text") {
        val = DumpFormat::text;
    } else if (str == "text_raw") {
        val = DumpFormat::text_raw;
    } else {
        OPENVINO_THROW("Unsupported DumpFormat value: ", str);
    }
    return is;
}

enum class DumpTensors : uint8_t {
    all = 0,
    in = 1,
    out = 2,
};

inline std::ostream& operator<<(std::ostream& os, const DumpTensors& val) {
    switch (val) {
        case DumpTensors::all: os << "all"; break;
        case DumpTensors::in: os << "in"; break;
        case DumpTensors::out: os << "out"; break;
        default: os << "unknown";
    }

    return os;
}

inline std::istream& operator>>(std::istream& is, DumpTensors& val) {
    std::string str;
    is >> str;
    if (str == "all") {
        val = DumpTensors::all;
    } else if (str == "in") {
        val = DumpTensors::in;
    } else if (str == "out") {
        val = DumpTensors::out;
    } else {
        OPENVINO_THROW("Unsupported DumpTensors value: ", str);
    }
    return is;
}

using GpuWeightlessCacheMap = std::unordered_map<size_t, ov::WeightlessCacheAttribute>;
static constexpr Property<std::shared_ptr<GpuWeightlessCacheMap>, PropertyMutability::RW> weightless_attr{"GPU_WEIGHTLESS_ATTR"};

/**
 * @brief Defines queue type that must be used for model execution
 */
static constexpr Property<QueueTypes, PropertyMutability::RW> queue_type{"GPU_QUEUE_TYPE"};

static constexpr Property<bool, PropertyMutability::RW> enable_memory_pool{"GPU_ENABLE_MEMORY_POOL"};
static constexpr Property<bool, PropertyMutability::RW> optimize_data{"GPU_OPTIMIZE_DATA"};
static constexpr Property<bool, PropertyMutability::RW> allow_static_input_reorder{"GPU_ALLOW_STATIC_INPUT_REORDER"};
static constexpr Property<bool, PropertyMutability::RW> partial_build_program{"GPU_PARTIAL_BUILD"};
static constexpr Property<bool, PropertyMutability::RW> allow_new_shape_infer{"GPU_ALLOW_NEW_SHAPE_INFER"};
static constexpr Property<std::vector<std::string>, PropertyMutability::RW> custom_outputs{"GPU_CUSTOM_OUTPUTS"};
static constexpr Property<ImplForcingMap, PropertyMutability::RW> force_implementations{"GPU_FORCE_IMPLEMENTATIONS"};
static constexpr Property<std::string, PropertyMutability::RW> config_file{"CONFIG_FILE"};
static constexpr Property<float, PropertyMutability::RW> buffers_preallocation_ratio{"GPU_BUFFERS_PREALLOCATION_RATIO"};
static constexpr Property<size_t, PropertyMutability::RW> max_kernels_per_batch{"GPU_MAX_KERNELS_PER_BATCH"};
static constexpr Property<bool, PropertyMutability::RW> use_onednn{"GPU_USE_ONEDNN"};
static constexpr Property<bool, PropertyMutability::RW> enable_sdpa_micro{"GPU_ENABLE_SDPA_MICRO"};
static constexpr Property<bool, PropertyMutability::RW> use_cm{"GPU_USE_CM"};
static constexpr Property<bool, PropertyMutability::RW> enable_zero_copy_cache_load{"GPU_ENABLE_ZERO_COPY_CACHE_LOAD"};
static constexpr Property<bool, PropertyMutability::RW> record_replay{"GPU_RECORD_REPLAY"};

/**
 * @brief [EXPERIMENTAL] Weight streaming for GPUs with the OpenCL runtime. The budget and host placement properties can be
 * passed to compile_model; weights_streaming_verbose is a debug aid that can only be set through the environment (OV_<name>).
 * - weights_streaming_budget: device memory in bytes available for model constants, including the streaming slots.
 *   When the constants do not fit, weights of decoder layer modules are kept in pinned host memory and copied to a
 *   shared device slot right before use. 0 disables streaming. Integrated GPUs follow the same flow, but there device
 *   and host memory are the same, so streaming saves no memory.
 * - weights_streaming_budget_percent: alternative to weights_streaming_budget, the percentage (0-100) of the streamable
 *   weights kept in device memory. 100 (default) disables streaming, 0 keeps only the minimal working set. Cannot be
 *   combined with weights_streaming_budget.
 * - weights_streaming_host_gather: keep large tables read only by Gather (embeddings) in pinned host memory and let the GPU
 *   read the gathered rows in place.
 * - weights_streaming_host_model_match: keep all constants of a model that has a constant whose name contains this text
 *   in pinned host memory, read in place by the GPU. Meant for rarely executed sub-models, e.g. a vision encoder.
 * - weights_streaming_ssd_dir: directory on a fast local drive (NVMe SSD) for a temporary file with the streamed weights.
 *   The weights are read from it for every inference instead of being kept in pinned host memory, so neither device nor
 *   host memory holds them. Empty (default) keeps them in pinned host memory. Windows only. The directory must exist and
 *   have room for all streamed weights, otherwise compile_model throws. With ov::cache_dir the exported blob stores the
 *   streamed weights 4 KiB aligned, and a model loaded from the cache reads them from the blob instead of writing the file.
 * - weights_streaming_host_budget: with weights_streaming_ssd_dir on a discrete GPU, bytes of the streamed weights that
 *   stay in pinned host memory; the rest is read from the file. Ignored on integrated GPUs, where the budget itself is
 *   the memory that holds weights.
 * - weights_streaming_ssd_direct: read the file straight into host slots that the kernels use in place, as on integrated
 *   GPUs, also on a discrete GPU. A test aid that can only be set through the environment.
 * - weights_streaming_verbose: print the streaming plan and the packed layout to stderr.
 * Read-only properties of a compiled model, 0 when the device cannot stream weights:
 * - weights_streaming_streamable_bytes: total size of the decoder layer modules that can be streamed.
 * - weights_streaming_min_budget: smallest weights_streaming_budget that the compiled model accepts.
 */
static constexpr Property<uint64_t, PropertyMutability::RW> weights_streaming_budget{"GPU_WEIGHTS_STREAMING_BUDGET"};
static constexpr Property<uint32_t, PropertyMutability::RW> weights_streaming_budget_percent{"GPU_WEIGHTS_STREAMING_BUDGET_PERCENT"};
static constexpr Property<uint64_t, PropertyMutability::RO> weights_streaming_streamable_bytes{"GPU_WEIGHTS_STREAMING_STREAMABLE_BYTES"};
static constexpr Property<uint64_t, PropertyMutability::RO> weights_streaming_min_budget{"GPU_WEIGHTS_STREAMING_MIN_BUDGET"};
static constexpr Property<bool, PropertyMutability::RW> weights_streaming_host_gather{"GPU_WEIGHTS_STREAMING_HOST_GATHER"};
static constexpr Property<std::string, PropertyMutability::RW> weights_streaming_host_model_match{"GPU_WEIGHTS_STREAMING_HOST_MODEL_MATCH"};
static constexpr Property<std::string, PropertyMutability::RW> weights_streaming_ssd_dir{"GPU_WEIGHTS_STREAMING_SSD_DIR"};
static constexpr Property<uint64_t, PropertyMutability::RW> weights_streaming_host_budget{"GPU_WEIGHTS_STREAMING_HOST_BUDGET"};
static constexpr Property<bool, PropertyMutability::RW> weights_streaming_ssd_direct{"GPU_WEIGHTS_STREAMING_SSD_DIRECT"};
static constexpr Property<bool, PropertyMutability::RW> weights_streaming_verbose{"GPU_WEIGHTS_STREAMING_VERBOSE"};

/**
 * @brief [EXPERIMENTAL] Enables MLIR-based Graph Compiler execution for supported subgraphs.
 * When on, matching subgraphs (matmul, elementwise, SDPA, reduction, etc.) are compiled through the
 * MLIR/Graph-Compiler pipeline and executed as a single fused GPU kernel via cldnn::mlir_primitive.
 * Requires the plugin to be built with -DENABLE_MLIR_FOR_GPU=ON; enabling this option on a plugin
 * built without Graph Compiler support raises an exception at compile_model() time.
 * The option is RELEASE_INTERNAL: it can be set via the OV_GPU_ENABLE_MLIR env variable only.
 *
 * This is an experimental, not production-ready feature: the set of supported subgraphs, the
 * property itself and the resulting accuracy/performance are all subject to change, so it must
 * not be enabled in production scenarios.
 */
static constexpr Property<bool, PropertyMutability::RW> enable_mlir{"GPU_ENABLE_MLIR"};

/**
 * @brief Overrides the set of subgraph patterns compiled through the MLIR/Graph-Compiler pipeline.
 * Format is "name1=Type1,Type2;name2=Type3,Type4", where each entry describes a chain of op types
 * to be matched and the name of the resulting MLIR function. Empty value keeps the built-in default
 * set, "*" matches every operation supported by the MLIR pipeline.
 * Only has an effect together with ov::intel_gpu::enable_mlir.
 */
static constexpr Property<std::string, PropertyMutability::RW> mlir_patterns{"GPU_MLIR_PATTERNS"};

/**
 * @brief Enables verbose logging of the MLIR/Graph-Compiler pipeline: matched subgraphs, generated
 * MLIR modules and the lowering steps are printed to stderr. Available in builds with debug caps only.
 */
static constexpr Property<bool, PropertyMutability::RW> mlir_debug{"GPU_MLIR_DEBUG"};

static constexpr Property<bool, ov::PropertyMutability::RW> help{"HELP"};
static constexpr Property<size_t, ov::PropertyMutability::RW> verbose{"VERBOSE"};
static constexpr Property<bool, ov::PropertyMutability::RW> verbose_color{"VERBOSE_COLOR"};
static constexpr Property<std::string, ov::PropertyMutability::RW> debug_config{"GPU_DEBUG_CONFIG"};
static constexpr Property<std::string, ov::PropertyMutability::RW> log_to_file{"GPU_LOG_TO_FILE"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_usm{"GPU_DISABLE_USM"};
static constexpr Property<bool, ov::PropertyMutability::RW> use_onednn_sdpa{"GPU_USE_ONEDNN_SDPA"};
static constexpr Property<bool, ov::PropertyMutability::RW> finish_after_enqueue{"GPU_FINISH_AFTER_ENQUEUE"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_onednn_post_ops_opt{"GPU_DISABLE_ONEDNN_POST_OPS_OPT"};
static constexpr Property<std::string, PropertyMutability::RW> dump_graphs_path{"GPU_DUMP_GRAPHS_PATH"};
static constexpr Property<std::string, ov::PropertyMutability::RW> dump_profiling_data_path{"GPU_DUMP_PROFILING_DATA_PATH"};
static constexpr Property<bool, ov::PropertyMutability::RW> dump_profiling_data_per_iter{"GPU_DUMP_PROFILING_DATA_PER_ITER"};
static constexpr Property<std::string, ov::PropertyMutability::RW> average_counters{"GPU_AVERAGE_COUNTERS"};
static constexpr Property<std::string, ov::PropertyMutability::RW> dump_sources_path{"GPU_DUMP_SOURCES_PATH"};
static constexpr Property<std::string, ov::PropertyMutability::RW> dump_tensors_path{"GPU_DUMP_TENSORS_PATH"};
static constexpr Property<std::string, ov::PropertyMutability::RW> dump_sincos_path{"GPU_DUMP_SINCOS_PATH"};
static constexpr Property<std::string, ov::PropertyMutability::RW> dry_run_path{"GPU_DRY_RUN_PATH"};
static constexpr Property<DumpTensors, ov::PropertyMutability::RW> dump_tensors{"GPU_DUMP_TENSORS"};
static constexpr Property<std::vector<std::string>, ov::PropertyMutability::RW> dump_layer_names{"GPU_DUMP_LAYER_NAMES"};
static constexpr Property<DumpFormat, ov::PropertyMutability::RW> dump_tensors_format{"GPU_DUMP_TENSORS_FORMAT"};
static constexpr Property<std::string, ov::PropertyMutability::RW> dump_memory_pool_path{"GPU_DUMP_MEMORY_POOL_PATH"};
static constexpr Property<size_t, ov::PropertyMutability::RW> dump_memory_pool{"GPU_DUMP_MEMORY_POOL"};
static constexpr Property<int32_t, ov::PropertyMutability::RW> dump_batch_limit{"GPU_DUMP_BATCH_LIMIT"};
static constexpr Property<std::set<int64_t>, ov::PropertyMutability::RW> dump_iterations{"GPU_DUMP_ITERATIONS"};
static constexpr Property<size_t, ov::PropertyMutability::RW> host_time_profiling{"GPU_HOST_TIME_PROFILING"};
static constexpr Property<size_t, ov::PropertyMutability::RW> impls_cache_capacity{"GPU_IMPLS_CACHE_CAPACITY"};
static constexpr Property<size_t, ov::PropertyMutability::RW> runtime_impl_creation_threads{"GPU_RUNTIME_IMPL_CREATION_THREADS"};
static constexpr Property<size_t, ov::PropertyMutability::RW> output_reclaim_min_size{"GPU_OUTPUT_RECLAIM_MIN_SIZE"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_async_compilation{"GPU_DISABLE_ASYNC_COMPILATION"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_runtime_buffer_fusing{"GPU_DISABLE_RUNTIME_BUFFER_FUSING"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_memory_reuse{"GPU_DISABLE_MEMORY_REUSE"};
static constexpr Property<size_t, ov::PropertyMutability::RW> disable_post_ops_fusions{"GPU_DISABLE_POST_OPS_FUSIONS"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_horizontal_fc_fusion{"GPU_DISABLE_HORIZONTAL_FC_FUSION"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_fc_swiglu_fusion{"GPU_DISABLE_FC_SWIGLU_FUSION"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_fake_alignment{"GPU_DISABLE_FAKE_ALIGNMENT"};
static constexpr Property<bool, ov::PropertyMutability::RW> moe_disable_fusion{"GPU_MOE_DISABLE_FUSION"};
static constexpr Property<bool, ov::PropertyMutability::RW> enable_ternocl_int2{"GPU_ENABLE_TERNOCL_INT2"};
static constexpr Property<bool, ov::PropertyMutability::RW> ternocl_int2_int8_prefill{"GPU_TERNOCL_INT2_INT8_PREFILL"};
static constexpr Property<bool, ov::PropertyMutability::RW> enable_hadamard_fc_fusion{"GPU_ENABLE_HADAMARD_FC_FUSION"};
static constexpr Property<bool, ov::PropertyMutability::RW> enable_rms_rope_fusion{"GPU_ENABLE_RMS_ROPE_FUSION"};
static constexpr Property<bool, ov::PropertyMutability::RW> moe_use_gpu_mask_gen_prefill{"GPU_MOE_USE_GPU_MASK_GEN_PREFILL"};
static constexpr Property<bool, ov::PropertyMutability::RW> moe_use_grouped_gemm_prefill{"GPU_MOE_USE_GROUPED_GEMM_PREFILL"};
static constexpr Property<size_t, ov::PropertyMutability::RW> moe_batched_gemv_threshold{"GPU_MOE_BATCHED_GEMV_THRESHOLD"};
static constexpr Property<size_t, ov::PropertyMutability::RW> moe_dynamic_quantization_threshold{"GPU_MOE_DYNAMIC_QUANTIZATION_THRESHOLD"};
static constexpr Property<bool, ov::PropertyMutability::RW> disable_runtime_skip_reorder{"GPU_DISABLE_RUNTIME_SKIP_REORDER"};
static constexpr Property<bool, ov::PropertyMutability::RW> asym_dynamic_quantization{"GPU_ASYM_DYNAMIC_QUANTIZATION"};
static constexpr Property<size_t, ov::PropertyMutability::RW> dynamic_quantization_threshold{"GPU_DYNAMIC_QUANTIZATION_THRESHOLD"};
static constexpr Property<size_t, ov::PropertyMutability::RW> dynamic_quantization_precomputed_reduction{"GPU_DYNAMIC_QUANTIZATION_PRECOMPUTED_REDUCTION"};
static constexpr Property<bool, ov::PropertyMutability::RW> dynamic_quantization_fp4_activations{"GPU_DYNAMIC_QUANTIZATION_FP4_ACTIVATIONS"};
static constexpr Property<uint64_t, PropertyMutability::RW> dynamic_quantization_group_size_max{"GPU_DYNAMIC_QUANTIZATION_GROUP_SIZE_MAX"};
static constexpr Property<int64_t, PropertyMutability::RW> dynamic_quantization_bisect{"GPU_DYNAMIC_QUANTIZATION_BISECT"};
static constexpr Property<int64_t, PropertyMutability::RW> dynamic_quantization_single{"GPU_DYNAMIC_QUANTIZATION_SINGLE"};
static constexpr Property<size_t, ov::PropertyMutability::RW> usm_policy{"GPU_USM_POLICY"};
static constexpr Property<ShapePredictor::Settings, ov::PropertyMutability::RW> shape_predictor_settings{"GPU_SHAPE_PREDICTOR_SETTINGS"};
static constexpr Property<std::vector<std::string>, ov::PropertyMutability::RW> load_dump_raw_binary{"GPU_LOAD_DUMP_RAW_BINARY"};
static constexpr Property<bool, ov::PropertyMutability::RW> could_use_flashattn_v2{"GPU_COULD_USE_FLASHATTN_V2"};
static constexpr Property<int, ov::PropertyMutability::RW> validate_output_buffer{"GPU_VALIDATE_OUTPUT_BUFFER"};
static constexpr Property<float, ov::PropertyMutability::RW> mem_pool_util_threshold{"GPU_MEM_POOL_UTIL_THRESHOLD"};
static constexpr Property<bool, ov::PropertyMutability::RW> dump_src_after_exec{"GPU_DUMP_SRC_TENSORS_AFTER_EXEC"};
static constexpr Property<bool, ov::PropertyMutability::RW> allow_bypass_xattn{"GPU_ALLOW_BYPASS_XATTN_EXEC"};
static constexpr Property<bool, ov::PropertyMutability::RW> network_marker{"GPU_NETWORK_MARKER"};
static constexpr Property<bool, ov::PropertyMutability::RW> list_layers{"GPU_LIST_LAYERS"};
static constexpr Property<bool, ov::PropertyMutability::RW> print_input_data_shapes{"GPU_PRINT_INPUT_DATA_SHAPES"};
static constexpr Property<std::string, ov::PropertyMutability::RW> pa_mixed_route_mode{"GPU_PA_MIXED_ROUTE_MODE"};
static constexpr Property<bool, PropertyMutability::RW> record_replay_dynamic{"GPU_RECORD_REPLAY_DYNAMIC"};
static constexpr Property<int64_t, ov::PropertyMutability::RW> gr_pd_row_threshold{"GPU_GR_PD_ROW_THRESHOLD"};
static constexpr Property<size_t, ov::PropertyMutability::RW> gr_scratch_limit_mb{"GPU_GR_SCRATCH_LIMIT_MB"};
static constexpr Property<std::string, ov::PropertyMutability::RW> gr_kernel_selection{"GPU_GR_KERNEL_SELECTION"};
static constexpr Property<std::vector<std::string>, ov::PropertyMutability::RW> force_fp32_layer_types{"GPU_FORCE_FP32_LAYER_TYPES"};
static constexpr Property<std::vector<std::string>, ov::PropertyMutability::RW> force_fp32_layer_names{"GPU_FORCE_FP32_LAYER_NAMES"};
static constexpr Property<bool, ov::PropertyMutability::RW> qsa_ocl_disable_xmx{"GPU_QSA_OCL_DISABLE_XMX"};
static constexpr Property<int, ov::PropertyMutability::RW> qsa_score_budget_bytes{"GPU_QSA_SCORE_BUDGET_BYTES"};

// ---- Model parallel: collectives of the ranks of an MP compiled model ----
//
// Read when an MP context is created (create_context with ov::mp::internal parameters), from the device's
// configuration, the context parameters and the environment.

/// What the collectives measure and report.
enum class MPProfilingMode : uint8_t {
    NONE = 0,
    HOST = 1,
    DEVICE = 2,
    ALL = 3,
};

inline std::ostream& operator<<(std::ostream& os, const MPProfilingMode& val) {
    switch (val) {
        case MPProfilingMode::NONE: os << "NONE"; break;
        case MPProfilingMode::HOST: os << "HOST"; break;
        case MPProfilingMode::DEVICE: os << "DEVICE"; break;
        case MPProfilingMode::ALL: os << "ALL"; break;
        default: os << "unknown";
    }
    return os;
}

inline std::istream& operator>>(std::istream& is, MPProfilingMode& val) {
    std::string str;
    is >> str;
    if (str == "NONE") {
        val = MPProfilingMode::NONE;
    } else if (str == "HOST") {
        val = MPProfilingMode::HOST;
    } else if (str == "DEVICE") {
        val = MPProfilingMode::DEVICE;
    } else if (str == "ALL") {
        val = MPProfilingMode::ALL;
    } else {
        OPENVINO_THROW("Unsupported MPProfilingMode value: ", str);
    }
    return is;
}

static constexpr Property<bool, ov::PropertyMutability::RW> mp_tp_enable_halving{"GPU_MP_TP_ENABLE_HALVING"};
static constexpr Property<uint64_t, ov::PropertyMutability::RW> mp_tp_halving_max_bytes{"GPU_MP_TP_HALVING_MAX_BYTES"};
static constexpr Property<std::string, ov::PropertyMutability::RW> mp_communication_backend{"GPU_MP_COMMUNICATION_BACKEND"};
static constexpr Property<MPProfilingMode, ov::PropertyMutability::RW> mp_profiling{"GPU_MP_PROFILING"};
static constexpr Property<uint64_t, ov::PropertyMutability::RW> mp_dump_period{"GPU_MP_DUMP_PERIOD"};
static constexpr Property<std::string, ov::PropertyMutability::RW> mp_dump_profiling_data_path{"GPU_MP_DUMP_PROFILING_DATA_PATH"};
static constexpr Property<bool, ov::PropertyMutability::RW> mp_force_sync_collective{"GPU_MP_FORCE_SYNC_COLLECTIVE"};
static constexpr Property<bool, ov::PropertyMutability::RW> mp_skip_collective{"GPU_MP_SKIP_COLLECTIVE"};
static constexpr Property<bool, ov::PropertyMutability::RW> mp_tp_validate_allreduce_output{"GPU_MP_TP_VALIDATE_ALLREDUCE_OUTPUT"};
}  // namespace ov::intel_gpu

namespace cldnn {
using ov::intel_gpu::QueueTypes;
}  // namespace cldnn
