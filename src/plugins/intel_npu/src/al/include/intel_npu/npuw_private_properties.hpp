// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>

#include "intel_npu/config/npuw.hpp"
#include "openvino/runtime/file_handle.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::intel_npu::detail {

template <typename Option>
using NPUWProperty = ov::Property<typename ::intel_npu::NPUWOptionMeta<Option>::PropertyValueType>;

template <typename Option>
inline constexpr NPUWProperty<Option> npuw_property{::intel_npu::NPUWOptionMeta<Option>::key().data()};

}  // namespace ov::intel_npu::detail

namespace ov::intel_npu::npuw {

inline constexpr ov::Property<ov::FileHandleProvider> weights_handle_provider{"NPUW_WEIGHTS_HANDLE_PROVIDER"};
// Experimental. An NPU remote tensor that already holds the weights file (created by the caller from an externally
// allocated buffer). NPUW uses the weights in place: no mmap of the file and no copy into NPUW allocated memory.
inline constexpr ov::Property<ov::Tensor> weights_pool{"NPUW_WEIGHTS_POOL"};

// Experimental. Same as NPUW_WEIGHTS_POOL, but the memory can be reclaimed behind NPUW's back (NpuManager evicts the
// buffer under memory pressure), and NPUW recovers by itself. The caller gives a callback that returns the current pool
// as an NPU remote tensor:
//  - while the memory was not reclaimed it returns the same remote tensor every time;
//  - after a reclaim it restores the buffer's content and returns a new remote tensor over it.
// NPUW calls it once at import, and again after an inference failed. If it returns a different tensor than before, the
// pool was replaced: NPUW makes the in-place weights views of the new pool, binds them again in every infer request and
// runs the failed inference again. If it returns the same tensor, the failure has another cause and is rethrown.
using WeightsPoolProviderFn = std::function<ov::Tensor()>;
inline constexpr ov::Property<WeightsPoolProviderFn> weights_pool_provider{"NPUW_WEIGHTS_POOL_PROVIDER"};

}  // namespace ov::intel_npu::npuw

#define INTEL_NPU_NPUW_DECLARE_PROPERTY_ALIAS(OPT, NS_PATH, NAME)                                 \
    namespace NS_PATH {                                                                           \
    inline constexpr const auto& NAME = ::ov::intel_npu::detail::npuw_property<::intel_npu::OPT>; \
    }

#define INTEL_NPU_NPUW_IF_BUILD_ALL(OPT, NS_PATH, NAME) INTEL_NPU_NPUW_DECLARE_PROPERTY_ALIAS(OPT, NS_PATH, NAME)
#ifdef NPU_PLUGIN_DEVELOPER_BUILD
#    define INTEL_NPU_NPUW_IF_BUILD_DEV(OPT, NS_PATH, NAME) INTEL_NPU_NPUW_DECLARE_PROPERTY_ALIAS(OPT, NS_PATH, NAME)
#else
#    define INTEL_NPU_NPUW_IF_BUILD_DEV(OPT, NS_PATH, NAME)
#endif

#define INTEL_NPU_NPUW_SIMPLE_OPT(OPT, TYPE, DEFAULT, NS_PATH, NAME, KEY, GROUP, SURFACE, CACHING, BUILD) \
    INTEL_NPU_NPUW_IF_BUILD_##BUILD(OPT, NS_PATH, NAME)
#define INTEL_NPU_NPUW_STRING_ENUM_OPT(OPT, TYPE, TRAITS, NS_PATH, NAME, KEY, GROUP, SURFACE, CACHING, BUILD) \
    INTEL_NPU_NPUW_IF_BUILD_##BUILD(OPT, NS_PATH, NAME)
#define INTEL_NPU_NPUW_ANYMAP_OPT(OPT, NS_PATH, NAME, KEY, GROUP, SURFACE, CACHING, BUILD) \
    INTEL_NPU_NPUW_IF_BUILD_##BUILD(OPT, NS_PATH, NAME)
#include "intel_npu/config/npuw_option_defs.inc"
#undef INTEL_NPU_NPUW_ANYMAP_OPT
#undef INTEL_NPU_NPUW_STRING_ENUM_OPT
#undef INTEL_NPU_NPUW_SIMPLE_OPT
#undef INTEL_NPU_NPUW_IF_BUILD_DEV
#undef INTEL_NPU_NPUW_IF_BUILD_ALL
#undef INTEL_NPU_NPUW_DECLARE_PROPERTY_ALIAS
