// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//
// Common base of the NVIDIA compatibility prelude, the nvidia/compat_*.cl files that kernels_cache.cpp prepends to
// every batch built for the NVIDIA SYCL backend, ahead of the batch headers. This file holds the extension pragmas
// the later files share and the notes on the work-item built-ins, which every kernel uses; code and macros used by a
// single feature belong in that feature's file.
//
// The prelude is emitted in the order of nvidia_prelude_names:
//     nvidia/compat_common.cl   this file
//     nvidia/compat_half.cl     cl_khr_fp16 macro and the half built-ins the compiler lacks
//     nvidia/compat_wg.cl       work-group collectives
// Each file relies only on the ones before it, and lists them instead of #including them: primitive_db_gen.py strips
// #include from batch headers, and its dependency sort fails on include graphs that reach a header along two paths.
//
// Minimum compute capability: sm_53. The prelude emits fma.rn.f16 (sm_53+, PTX ISA "Half Precision Floating Point
// Instructions: fma"); everything else it emits (shfl.sync, bar.sync, %laneid) is older.
// sycl_device_detector.cpp does not list devices that cannot run it: update both together.
//
// Driver workarounds: the half8 -> float8 conversion (compat_half.cl) and work_group_reduce_max / min (compat_wg.cl)
// work around behaviour seen on A100 (sm_80) with driver 590.48.01 and on B300 (sm_103) with driver 595.91.07. No
// public NVIDIA bug report was found for them; each comment states how to reproduce it and when the workaround can go.

#ifdef __NV_CL_C_VERSION

// half needs this pragma: without it the compiler rejects the type. compat_half.cl and compat_wg.cl both declare half
// code, so it lives here; the cl_khr_fp16 macro is defined in compat_half.cl, whose built-ins it relies on.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Work-item ids.
// The work-item built-ins are used as the compiler provides them. NVVM expands each call into reads of %tid, %ntid,
// %ctaid and the %envreg registers the NVIDIA OpenCL runtime fills in. cuLaunchKernel never sets the latter, so they
// are replaced before the PTX runs: %envreg0-8 by sycl_kernel_builder.cpp, and %envreg9, the work dimension, by 3 in
// sycl_ptx_kernel.cpp, which runs a kernel calling get_work_dim() with three-dimensional NDRanges only. When a
// work-group count above CUDA's 65535 along y or z makes sycl_ptx_kernel.cpp move that dimension to x, it renames
// %ctaid / %nctaid in the PTX, which the built-ins follow. OpenVINO always launches with a zero global offset.
// NVVM multiplies %envreg6-8 by %ntid in 32 bits to form the global size of a dimension, so get_global_size() and
// get_global_linear_id(), which uses it, are wrong for a dimension of 2^31 work-items or more; sycl_ptx_kernel.cpp
// refuses such launches. get_global_id() and the products get_global_linear_id() forms across dimensions are 64-bit, so
// the total number of work-items is not limited. get_global_linear_id() also reads %envreg9 to pick the work dimension,
// so a kernel calling it runs with three-dimensional NDRanges only, as one calling get_work_dim() does.

#endif // __NV_CL_C_VERSION
