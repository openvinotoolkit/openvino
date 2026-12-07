// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//
// Common base of the NVIDIA compatibility prelude: extension pragmas, feature macros and the work-item id helpers the
// later compat_*.cl files share; code used by a single feature belongs in that feature's file.
//
// kernels_cache.cpp puts the prelude ahead of the batch headers, in the order of nvidia_prelude_names:
//     nvidia/compat_common.cl   this file
//     nvidia/compat_half.cl     half limits, math, conversions, reinterprets, vload/vstore, relational, atomics
//     nvidia/compat_wg.cl       work-group collectives
// Each file relies only on the ones before it, and lists them instead of #including them: primitive_db_gen.py strips
// #include from batch headers, and its dependency sort fails on include graphs that reach a header along two paths.
//
// Minimum compute capability: sm_70. The prelude emits fma.rn.f16 (sm_53+, PTX ISA "Half Precision Floating Point
// Instructions: fma"), atom.cas.b16 and fence.sc.gpu (sm_70+, PTX ISA "atom" and "membar / fence").
//
// Driver workarounds: the half8 -> float8 conversion and pow (compat_half.cl), half fma (compat_half.cl) and
// work_group_reduce_max / min (compat_wg.cl) work around behaviour seen on A100 (sm_80) with driver 590.48.01. No public
// NVIDIA bug report was found for them; each comment states how to reproduce it and when the workaround can go.

#ifdef __NV_CL_C_VERSION

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef cl_khr_fp16
#define cl_khr_fp16 1
#endif
// Work-item ids.
// The work-item built-ins are used as the compiler provides them. NVVM expands each call into reads of %tid, %ntid,
// %ctaid and the %envreg registers the NVIDIA OpenCL runtime fills in. cuLaunchKernel never sets the latter, so they
// are replaced before the PTX runs: %envreg0-8 by sycl_kernel_builder.cpp, and %envreg9, the work dimension, by 3 in
// sycl_ptx_kernel.cpp, which runs a kernel calling get_work_dim() with three-dimensional NDRanges only. When CUDA's
// launch limits make sycl_ptx_kernel.cpp move a dimension to another axis, it renames %tid / %ntid / %ctaid / %nctaid
// in the PTX, which the built-ins and the helpers below follow alike. OpenVINO always launches with a zero global
// offset. NVVM forms get_global_size() and get_global_linear_id() in 32 bits, so they are wrong for a dimension of 2^31
// work-items or more.
//
// The asm is not volatile, here and for ov_nv_laneid in compat_wg.cl: these registers do not change while a work-item
// runs, so repeated reads may be folded. Kernels whose SLM accesses are not synchronised can change behaviour with it.
static inline uint ov_nv_hw_tid_x(void)  { uint v; __asm__("mov.u32 %0, %%tid.x;"  : "=r"(v)); return v; }
static inline uint ov_nv_hw_tid_y(void)  { uint v; __asm__("mov.u32 %0, %%tid.y;"  : "=r"(v)); return v; }
static inline uint ov_nv_hw_tid_z(void)  { uint v; __asm__("mov.u32 %0, %%tid.z;"  : "=r"(v)); return v; }
static inline uint ov_nv_hw_ntid_x(void) { uint v; __asm__("mov.u32 %0, %%ntid.x;" : "=r"(v)); return v; }
static inline uint ov_nv_hw_ntid_y(void) { uint v; __asm__("mov.u32 %0, %%ntid.y;" : "=r"(v)); return v; }
static inline uint ov_nv_hw_ntid_z(void) { uint v; __asm__("mov.u32 %0, %%ntid.z;" : "=r"(v)); return v; }

// Linear id of the work-item inside its work-group, dim 0 fastest, as get_local_linear_id() gives it. compat_wg.cl
// also takes it as the hardware thread order, which groups the work-items into warps: the only block axis exchange
// sycl_ptx_kernel.cpp makes, of dimensions 1 and 2 when dimension 1 holds one work-item, keeps that order.
static inline uint ov_nv_get_linear_tid(void){
    return ov_nv_hw_tid_x() + ov_nv_hw_ntid_x() * (ov_nv_hw_tid_y() + ov_nv_hw_ntid_y() * ov_nv_hw_tid_z());
}

// Number of work-items in the work-group.
static inline uint ov_nv_get_total_threads(void){
    return ov_nv_hw_ntid_x() * ov_nv_hw_ntid_y() * ov_nv_hw_ntid_z();
}

#endif // __NV_CL_C_VERSION
