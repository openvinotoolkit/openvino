// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "device_info.hpp"

namespace cldnn::onednn {

// Whether oneDNN, as built for this plugin, supports the device.
// This is a backend capability, not a hardware property or a use_onednn setting.
inline bool is_device_supported([[maybe_unused]] const device_info& info) {
#if defined(OV_GPU_ONEDNN_NVIDIA)
    return true;
#elif defined(OV_GPU_ONEDNN_INTEL)
    return info.supports_immad && info.arch != gpu_arch::unknown;
#else
    return false;
#endif
}

// Whether oneDNN layout selection is enabled for programs built without optimize_data (mostly unit tests).
// NVIDIA builds have no OpenCL kernels to fall back to; remove this once they do.
inline bool is_enabled_without_optimize_data() {
#if defined(OV_GPU_ONEDNN_NVIDIA)
    return true;
#else
    return false;
#endif
}

}  // namespace cldnn::onednn
