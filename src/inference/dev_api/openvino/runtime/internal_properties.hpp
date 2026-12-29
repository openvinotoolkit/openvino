// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief A header for internal properties that are passed from one plugin to another
 * @file openvino/runtime/internal_properties.hpp
 */

#pragma once

#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/threading/istreams_executor.hpp"

namespace ov::weight_sharing {
struct Context;
}

namespace ov {

class IAttentionCache;

namespace internal {
/**
 * @brief Read-only property to get a std::vector<PropertyName> of supported internal properties.
 * @ingroup ov_runtime_cpp_prop_api
 */
static constexpr Property<std::vector<PropertyName>, PropertyMutability::RO> supported_properties{
    "INTERNAL_SUPPORTED_PROPERTIES"};

/**
 * @brief Read-only property to get a std::vector<PropertyName> of properties
 * which should affect the hash calculation for model cache
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<std::vector<PropertyName>, PropertyMutability::RO> caching_properties{"CACHING_PROPERTIES"};

/**
 * @brief Read-only property to get a std::vector<PropertyName> of properties
 * which should affect the loading time from cache
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<bool, PropertyMutability::RO> caching_with_mmap{"CACHING_WITH_MMAP"};

/**
 * @brief Allow to create exclusive_async_requests with one executor
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<bool, PropertyMutability::RW> exclusive_async_requests{"EXCLUSIVE_ASYNC_REQUESTS"};

/**
 * @brief the property for setting of required device for which config to be updated
 * values: device id starts from "0" - first device, "1" - second device, etc
 * note: plugin may have different devices naming convention
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<std::string, PropertyMutability::WO> config_device_id{"CONFIG_DEVICE_ID"};

/**
 * @brief Renames a plugin's devices to the ids Core exposes for them, as {plugin id -> Core id}.
 *
 * Several libraries may be registered under one device name (a "dispatch group"), in which case
 * Core owns the numbering: it merges what the candidates enumerate and assigns the ".N" ids users
 * address. A candidate's own enumeration order may differ, so Core pushes this mapping to each
 * group member before any other property, and the member must address those devices by the given
 * ids from then on - including in the names it reports back (remote contexts, execution devices).
 *
 * The map covers every device the member enumerated, so its id set stays as dense as its own
 * enumeration; it is not necessarily zero-based. Members must report support for this property in
 * ov::internal::supported_properties - Core refuses to put a library that does not into a group.
 * It is never set for a device name served by a single library, whose ids Core does not rename.
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<std::map<std::string, std::string>, PropertyMutability::WO> device_id_map{
    "DISPATCH_DEVICE_ID_MAP"};

/**
 * @brief Limit \#threads that are used by IStreamsExecutor to execute `parallel_for` calls
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<int32_t, PropertyMutability::RW> threads_per_stream{"THREADS_PER_STREAM"};

/**
 * @brief It contains compiled_model_runtime_properties information to make plugin runtime can check whether it is
 * compatible with the cached compiled model, the result is returned by get_property() calling.
 *
 * The information details are defined by plugin itself, each plugin may require different runtime contents.
 * For example, CPU plugin will contain OV version, while GPU plugin will contain OV and GPU driver version, etc.
 * Core doesn't understand its content and only read it from plugin and write it into blob header.
 *
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<std::string, PropertyMutability::RO> compiled_model_runtime_properties{
    "COMPILED_MODEL_RUNTIME_PROPERTIES"};

/**
 * @brief Check whether the attached compiled_model_runtime_properties is supported by this device runtime.
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<bool, PropertyMutability::RO> compiled_model_runtime_properties_supported{
    "COMPILED_MODEL_RUNTIME_PROPERTIES_SUPPORTED"};

/**
 * @brief Read-write property to set the percentage of the estimated model size which is used to determine the query
 * model results for further processing
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<float, PropertyMutability::RW> query_model_ratio{"QUERY_MODEL_RATIO"};

/**
 * @brief Allow execution of low precision transformations in plugin's pipelines
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<bool, PropertyMutability::RW> enable_lp_transformations{"LP_TRANSFORMS_MODE"};

/**
 * @brief Allow a plugin to run the transformation passes provided by runtime extensions (default: false).
 *
 * Only the plugin passes are gated by this property. Operations and kernel providers of a runtime extension are always
 * available once the extension is loaded in an ov::Core. Passes rewrite models, so they run only for a compilation
 * that asks for them with this property. The value is part of the compiled model cache key.
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<bool, PropertyMutability::RW> enable_runtime_extension_passes{
    "ENABLE_RUNTIME_EXTENSION_PASSES"};

/**
 * @brief Read-only property to get plugin specific needed alignment for cache header
 * @ingroup ov_runtime_cpp_prop_api
 */
static constexpr Property<uint32_t, PropertyMutability::RO> cache_header_alignment{"CACHE_HEADER_ALIGNMENT"};

/**
 * @brief Read-only property reporting whether a plugin's export_model() emits the HSM container format
 * (see openvino/runtime/hsm_format.hpp) instead of the legacy format Core itself prepends
 * ov::CompiledBlobHeader for. true = HSM, false/unreported = legacy - existing plugins need no change.
 *
 * @note Temporary, transition-only property: remove once all in-tree plugins emit HSM and Core drops
 * the legacy ov::CompiledBlobHeader write/read path.
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<bool, PropertyMutability::RO> emit_hsm_format{"EMIT_HSM_FORMAT"};

/**
 * @brief Enum to define possible cache quant schema hints.
 */
enum class CacheQuantMode { AUTO = 0, BY_CHANNEL = 1, BY_TOKEN = 2 };

/** @cond INTERNAL */
inline std::ostream& operator<<(std::ostream& os, const CacheQuantMode& mode) {
    switch (mode) {
    case CacheQuantMode::AUTO:
        return os << "AUTO";
    case CacheQuantMode::BY_CHANNEL:
        return os << "BY_CHANNEL";
    case CacheQuantMode::BY_TOKEN:
        return os << "BY_TOKEN";
    default:
        OPENVINO_THROW("Unsupported cache quant mode");
    }
}

inline std::istream& operator>>(std::istream& is, CacheQuantMode& mode) {
    std::string str;
    is >> str;
    if (str == "AUTO") {
        mode = CacheQuantMode::AUTO;
    } else if (str == "BY_CHANNEL") {
        mode = CacheQuantMode::BY_CHANNEL;
    } else if (str == "BY_TOKEN") {
        mode = CacheQuantMode::BY_TOKEN;
    } else {
        OPENVINO_THROW("Unsupported cache quant mode: ", str);
    }
    return is;
}
/** @endcond */

/**
 * @brief Define quantization mode for key cache. Group size decision policy may be different per plugin.
 * @param AUTO - Default mode decided by plugin.
 * @param BY_CHANNEL - Quantize key cache by channel dimension.
 * @param BY_TOKEN - Quantize key cache by token dimension.

    By channel: Quantize along with tokens in each channel
    ┌──┬──┬─────────────────────────┐
    │  │  │                         │ token[0]
    │  │  │                         │ token[1]
    │  │  │  ...                    │ token[2]
    │  │  │                         │ ..
    │  │  │                         │ token[seq_len - 1]
    └──┴──┴─────────────────────────┘
    c[0] c[1] ...    c[head_size - 1]

    By token: Quantize along with channel dim per each token
    ┌───────────────────────────────┐
    ├───────────────────────────────┤ token[0]
    ├───────────────────────────────┤ token[1]
    │                               │ ...
    │                               │
    │                               │
    │                               │ token[seq_len - 1]
    └───────────────────────────────┘
    c[0] c[1] ...    c[head_size - 1]
 */

static constexpr Property<CacheQuantMode, PropertyMutability::RW> key_cache_quant_mode{"KEY_CACHE_QUANT_MODE"};

/**
 * @brief Define quantization mode for value cache. Group size decision policy may be different per plugin.
 * @param AUTO - Default mode decided by plugin
 * @param BY_CHANNEL - Quantize value cache by channel dimension.
 * @param BY_TOKEN - Quantize key cache by token dimension.
 */

static constexpr Property<CacheQuantMode, PropertyMutability::RW> value_cache_quant_mode{"VALUE_CACHE_QUANT_MODE"};

/**
 * @brief KV cache quantization algorithm.
 * Selects SCALAR vs TURBO for integer cache precision (u8/u4); defaults to SCALAR when unset.
 * No effect for floating-point cache precision.
 */
enum class CacheQuantAlgorithm {
    SCALAR = 0,  // Per-group affine scale/zero-point (metadata in k_scale_zp / v_scale_zp)
    TURBO = 1,   // TurboQuant: random orthogonal rotation + Lloyd-Max codebook + per-head norm
};

/** @cond INTERNAL */
inline std::ostream& operator<<(std::ostream& os, const CacheQuantAlgorithm& alg) {
    switch (alg) {
    case CacheQuantAlgorithm::SCALAR:
        return os << "SCALAR";
    case CacheQuantAlgorithm::TURBO:
        return os << "TURBO";
    default:
        OPENVINO_THROW("Unsupported cache quant algorithm");
    }
}

inline std::istream& operator>>(std::istream& is, CacheQuantAlgorithm& alg) {
    std::string str;
    is >> str;
    if (str == "SCALAR") {
        alg = CacheQuantAlgorithm::SCALAR;
    } else if (str == "TURBO") {
        alg = CacheQuantAlgorithm::TURBO;
    } else {
        OPENVINO_THROW("Unsupported cache quant algorithm: ", str);
    }
    return is;
}
/** @endcond */

/**
 * @brief Define quantization algorithm for key cache.
 * Set both key_cache_quant_alg and value_cache_quant_alg to the same value
 * for symmetric K/V; differ them for asymmetric configs.
 */
static constexpr Property<CacheQuantAlgorithm, PropertyMutability::RW> key_cache_quant_alg{"KEY_CACHE_QUANT_ALG"};

/**
 * @brief Define quantization algorithm for value cache. See key_cache_quant_alg.
 */
static constexpr Property<CacheQuantAlgorithm, PropertyMutability::RW> value_cache_quant_alg{"VALUE_CACHE_QUANT_ALG"};

using WeightSharingCtxPtr = std::shared_ptr<const weight_sharing::Context>;

/**
 * @brief Property to pass weight sharing context.
 *
 * The property is used to pass weight sharing context to plugins on model compile/import.
 * The property can be retrieved from a compiled model to get the weight sharing context
 * for further sharing of weights between models.
 */
inline constexpr Property<WeightSharingCtxPtr, PropertyMutability::RW> model_sharing_context{"MODEL_SHARING_CONTEXT"};

/**
 * @brief Read-only compiled-model property: the attention cache the plugin manages (ov::IAttentionCache).
 * A plugin that manages one lists it in ov::internal::supported_properties; ov::AttentionCache::from_compiled_model()
 * wraps it.
 * @ingroup ov_dev_api_plugin_api
 */
static constexpr Property<std::shared_ptr<IAttentionCache>, PropertyMutability::RO> attention_cache{"ATTENTION_CACHE"};
}  // namespace internal
}  // namespace ov
