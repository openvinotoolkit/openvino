// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "device_queries.hpp"

#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "impls/ocl/kernels_cache.hpp"
#include "intel_gpu/runtime/device.hpp"
#include "intel_gpu/runtime/kernel_args.hpp"

namespace cldnn {

bool query_register_file_size_option_supported(cldnn::engine& e, const cldnn::ExecutionConfig& config) {
    auto* device = e.get_device().get();
    if (device->get_info().arch < gpu_arch::xe3) {
        return false;
    }

    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    static std::map<cldnn::device*, bool> cache;
    if (cache.find(device) != cache.end()) {
        return cache.at(device);
    }

    auto kernel_string = std::make_shared<cldnn::kernel_string>();
    kernel_string->str = "kernel void reg_file_size_check() {}";
    kernel_string->options = "-ze-exp-register-file-size 128";
    kernel_string->entry_point = "reg_file_size_check";
    kernel_string->batch_compilation = true;

    try {
        cldnn::kernel_impl_params dummy_params;
        auto kernels_cache_device_query = std::make_unique<cldnn::kernels_cache>(e, config, 0);
        kernels_cache_device_query->add_kernels_source(dummy_params, {kernel_string}, false);
        kernels_cache_device_query->build_all();
        cache[device] = true;
    } catch (std::exception&) {
        cache[device] = false;
    }

    return cache.at(device);
}

bool check_cm_jit_support(cldnn::engine& e, const cldnn::ExecutionConfig& config) {
#ifndef ENABLE_CM_FOR_GPU
    // Without CM support compiled in there are no CM kernels to run, so there is nothing to probe. This also keeps
    // the CM probe kernel away from kernel builders that cannot compile CM at all, such as the NVIDIA one.
    (void)e;
    (void)config;
    return false;
#else
    // Even though CM frontend is a component of Intel GPU driver on Windows, the version
    // may still be incompatible to existing CM kernels.
    auto* device = e.get_device().get();

    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);

    static std::map<cldnn::device*, bool> cache;
    if (cache.find(device) != cache.end()) {
        return cache.at(device);
    }

    auto kernel_string = std::make_shared<cldnn::kernel_string>();
    // This program checks if cm sources can be jitted by current IGC version
    const char* kernel_code = R""""(
        static_assert(__cplusplus >= 201703L);
        static_assert(CM_HAS_DPAS);
        CM_INLINE uint64_t dummy() {
            return ((uint64_t)0L);
        }
        extern "C" _GENX_MAIN_ void cm_check(half *x [[type("svmptr_t")]]) {
            unsigned int id = cm_linear_global_id();
        }
        )"""";

    kernel_string->str = kernel_code;
    kernel_string->options = " -cmc ";
    kernel_string->entry_point = "cm_check";
    kernel_string->batch_compilation = true;
    kernel_string->language = kernel_language::CM;

    if (device->get_info().arch >= gpu_arch::xe2) {
        const char* check_lsc_code = R""""(
            static_assert(CM_HAS_LSC_UNTYPED_2D);
            lsc::block_2d_desc<uint,1,1,1> b((uint64_t)0UL, 8, 8, 8, 0, 0);
            )"""";
        kernel_string->str.append(check_lsc_code);
    }

    // Add timestamp to avoid IGC uses a cached cm_check kernel.
    auto timestamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    kernel_string->options += " -DSEED=" + std::to_string(timestamp);

    try {
        cldnn::kernel_impl_params dummy_params;
        auto _kernels_cache_device_query = std::unique_ptr<cldnn::kernels_cache>(new cldnn::kernels_cache(e, config, 0));
        _kernels_cache_device_query->add_kernels_source(dummy_params, {kernel_string}, false);
        _kernels_cache_device_query->build_all();
        cache[device] = true;
    } catch (std::exception&) {
        cache[device] = false;
    }
    return cache.at(device);
#endif  // ENABLE_CM_FOR_GPU
}

}  // namespace cldnn
