// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "sycl_kernel_builder.hpp"

#include <string>
#include <utility>
#include <vector>

#include "ocl/ocl_device.hpp"
#include "ocl/ocl_kernel_builder.hpp"
#include "openvino/core/except.hpp"
#include "sycl_ptx_kernel.hpp"

namespace cldnn {
namespace sycl {
namespace nvidia {

namespace {

// The PTX that clBuildProgram on the NVIDIA OpenCL runtime produces is meant for that runtime. ptx_program makes it
// loadable and launchable through the CUDA driver API (cuModuleLoadData / cuLaunchKernel) instead (see
// sycl_ptx_kernel.cpp), in the text it loads, every time it loads a module. The binary the kernel cache stores is the
// PTX as clBuildProgram produced it, which the cache key (the source, the options, the driver and the device) fully
// determines, so a change to what ptx_program does reaches cached binaries and exported models as well. An option added
// here is not in that key, so build_kernels adds none that changes the PTX.

// Build sycl_ptx_kernel objects from a compiled PTX string, one per entry point. Every entry point of the PTX is a
// kernel of the program: clBuildProgram on the NVIDIA OpenCL runtime emits exactly the program's kernels, whatever
// their names (copy_with_offset included). The global work offset is not a separate entry point but read from
// %envreg0-5, which ptx_program rewrites to 0 in the text it loads. A cached binary is the same PTX, so the same holds
// when it is loaded. The kernels share one ptx_program, so the PTX is parsed once and JIT-compiled into a module once
// for the whole batch, into the primary context of `device`, the context the SYCL CUDA backend runs the device's queues
// in.
//
// The module is loaded here, not at the first launch (sycl_ptx_kernel::prepare()): a PTX the JIT rejects then fails
// the build with the JIT's error log, before kernels_cache stores it in the kernel cache, and the JIT time is spent
// while the model compiles rather than in its first inference. `out` is left unchanged if that fails.
void create_ptx_kernels(std::string ptx, const ::sycl::device& device, std::vector<kernel::ptr>& out) {
    const auto cu_device = ::sycl::get_native<::sycl::backend::ext_oneapi_cuda>(device);
    const auto program = std::make_shared<ptx_program>(std::move(ptx), static_cast<int>(cu_device));
    if (program->entry_points().empty()) {
        OPENVINO_THROW("[GPU] No entry points found in PTX");
    }

    std::vector<kernel::ptr> kernels;
    kernels.reserve(program->entry_points().size());
    for (const auto& ep : program->entry_points()) {
        auto kern = std::make_shared<sycl_ptx_kernel>(program, ep, ep);
        // The first call loads the module for the whole batch; the others only look their entry point up in it.
        kern->prepare();
        kernels.push_back(std::move(kern));
    }
    out.insert(out.end(), kernels.begin(), kernels.end());
}

}  // namespace

sycl_kernel_builder::sycl_kernel_builder(const sycl_device& device) : _device(device) {}

void sycl_kernel_builder::init_ocl_builder() const {
    // The matching OpenCL device is looked up once per SYCL device (see sycl_device::get_ocl_device()).
    auto ocl_dev = _device.get_ocl_device();
    OPENVINO_ASSERT(ocl_dev != nullptr,
                    "[GPU] Could not find a matching OCL device for the NVIDIA SYCL device ",
                    _device.get_info().dev_name,
                    ": ",
                    _device.get_ocl_device_error());
    _ocl_builder = std::make_shared<::cldnn::ocl::ocl_kernel_builder>(*ocl_dev);
}

void sycl_kernel_builder::build_kernels(const void* src,
                                        size_t src_bytes,
                                        KernelFormat src_format,
                                        const std::string& options,
                                        std::vector<kernel::ptr>& out) const {
    if (!src || src_bytes == 0) {
        OPENVINO_THROW("[GPU] sycl::nvidia::sycl_kernel_builder: empty kernel source");
    }

    if (src_format == KernelFormat::NATIVE_BIN) {
        // A cached binary is the PTX as clBuildProgram produced it, which ptx_program rewrites for CUDA as below.
        create_ptx_kernels(std::string(static_cast<const char*>(src), src_bytes), _device.get_device(), out);
        return;
    }

    // Should the initialization throw (no matching OpenCL device), the next call tries again: call_once only records a
    // call that returns.
    std::call_once(_ocl_builder_once, [this]() {
        init_ocl_builder();
    });
    std::vector<kernel::ptr> tmp;
    // -w: the NVIDIA OpenCL compiler prints only a "N warnings generated." summary to stderr (the build log stays
    // empty), so the warnings cannot be acted on from here; suppress them. It leaves the PTX as it is.
    _ocl_builder->build_kernels(src, src_bytes, src_format, options + " -w", tmp);
    OPENVINO_ASSERT(!tmp.empty(), "[GPU] OCL builder returned no kernels");
    // NVIDIA OCL runtime returns PTX as the device binary; ptx_program rewrites it for CUDA.
    const auto binary = tmp[0]->get_binary();
    create_ptx_kernels(std::string(binary.begin(), binary.end()), _device.get_device(), out);
}

}  // namespace nvidia
}  // namespace sycl
}  // namespace cldnn
