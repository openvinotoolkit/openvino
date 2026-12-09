// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//
// Common base of the NVIDIA compatibility prelude: extension pragmas and feature macros the later compat_*.cl files
// share; code used by a single feature belongs in that feature's file.
//
// kernels_cache.cpp puts the prelude ahead of the batch headers, in the order of nvidia_prelude_names:
//     nvidia/compat_common.cl   this file
//     nvidia/compat_half.cl     half limits, math, conversions, reinterprets, vload/vstore, relational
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

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// The NVIDIA compiler accepts half once the pragma enables it, but does not define the cl_khr_fp16 macro, which the
// common batch headers test to declare their half code (common.cl, int2_utils.cl, int4_utils.cl,
// sub_group_shuffle.cl); sycl_device_detector.cpp lists only devices with aspect::fp16.
#ifndef cl_khr_fp16
#define cl_khr_fp16 1
#endif
// Work-item ids.
// The work-item built-ins are used as the compiler provides them. NVVM expands each call into reads of %tid, %ntid,
// %ctaid and the %envreg registers the NVIDIA OpenCL runtime fills in. cuLaunchKernel never sets the latter, so they
// are replaced before the PTX runs: %envreg0-8 by sycl_kernel_builder.cpp, and %envreg9, the work dimension, by 3 in
// sycl_ptx_kernel.cpp, which runs a kernel calling get_work_dim() with three-dimensional NDRanges only. When a
// work-group count above CUDA's 65535 along y or z makes sycl_ptx_kernel.cpp move that dimension to x, it renames
// %ctaid / %nctaid in the PTX, which the built-ins follow. OpenVINO always launches with a zero global offset. NVVM forms
// get_global_size() and get_global_linear_id() in 32 bits, so they are wrong for a dimension of 2^31 work-items or
// more; sycl_ptx_kernel.cpp refuses such launches.

#endif // __NV_CL_C_VERSION
