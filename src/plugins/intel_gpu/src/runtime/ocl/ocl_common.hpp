// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <sstream>
#include <string>

#include "CL/cl.h"
#include "CL/cl_platform.h"
#include "CL/opencl.hpp"
#include "intel_gpu/runtime/device_info.hpp"
#include "ocl/ocl_device_detector.hpp"
#include "ocl_wrapper.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"

namespace cldnn {
namespace ocl {

using ocl_queue_type = cl::CommandQueue;
using ocl_kernel_type = cl::KernelIntel;

class ocl_error : public ov::Exception {
public:
    explicit ocl_error(cl::Error const& err);
};

#define OCL_ERR_MSG_FMT(error) ("[GPU] " + std::string(error.what()) + std::string(", error code: ") + \
                                std::to_string(error.err()) + " " + std::string(cldnn::ocl::convert_cl_err_to_str(error.err())))

inline bool is_device_available(const device_info& info) {
    auto devices = ocl_device_detector::get_available_devices(nullptr, nullptr);
    return std::any_of(devices.begin(), devices.end(), [&info](const auto& device) {
        return device.second->get_info().uuid.uuid == info.uuid.uuid;
    });
}

inline void rethrow(std::string message, cl_int error, const device_info& info) {
    if (error != CL_OUT_OF_RESOURCES) {
        OPENVINO_THROW(message);
    }
    // For CL_OUT_OF_RESOURCES exception there are 2 possible cases:
    // 1. Real out of resource
    // 2. Device is lost during application run, plugin may throw an exception
    if (is_device_available(info)) {
        std::stringstream ss;
        ss << "[GPU] CL_OUT_OF_RESOURCES exception.\n"
           << "\tDue to a driver bug, any subsequent OpenCL API call may cause the application to hang, "
           << "so the GPU plugin may be unable to finish correctly.\n"
           << "\tThe CL_OUT_OF_RESOURCES error typically occurs in two cases:\n"
           << "\t1. Insufficient memory for the current inference.\n"
           << "\t2. An out-of-bounds access to GPU memory from a kernel.\n"
           << "\tFor case 1 (Insufficient Memory)"
           << "\t  - Try adjusting some model parameters (e.g., using a smaller batch size, lower inference precision, fewer streams, etc.) to \n"
           << "\t    reduce the required memory size.\n"
           << "\t  - Alternatively, for Intel integrated Arc GPUs on Microsoft Windows 10 or 11 host systems with more than 10 GB of system memory, the \n"
           << "\t    shared memory allocation can be increased via the Intel Graphics Software tool: 'Graphics > General > Shared GPU Memory Override', \n"
           << "\t    as long as it is not already at its software-defined upper limit.\n"
           << "\tFor case 2 (Out-of-Bounds Access):\n"
           << "\t  - Please submit a bug report to the OpenVINO team.\n"
           << "\tAdditionally, please try updating the driver to the latest version.\n";
        OPENVINO_THROW(ss.str());
    } else {
        OPENVINO_THROW(message);
    }
}

const char *convert_cl_err_to_str(cl_int cl_status);

inline void rethrow(const cl::Error& error, const device_info& info) {
    rethrow(OCL_ERR_MSG_FMT(error), error.err(), info);
}

}  // namespace ocl
}  // namespace cldnn
