// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//
// Work-group collectives for the native NVIDIA OpenCL compiler: work_group_reduce_add / max / min for float,
// work_group_reduce_max / min for int and uint, and half overloads of the six collectives the kernels call. The other
// collectives are the runtime's.
//
// The device reports no work-group collectives (CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT is CL_FALSE and
// __opencl_c_work_group_collective_functions is absent), but under -cl-std=CL2.0, which OpenVINO passes, the compiler
// declares them for int, uint, long, ulong, float and double and expands them into the PTX, keeping their state in an
// 8-byte shared variable, wg_local_store. On A100 (sm_80, driver 590.48.01) and B300 (sm_103, driver 595.91.07) its
// reduce_add, scan_inclusive_add, scan_exclusive_add, scan_inclusive_max / min and broadcast return correct results
// for float, int and uint, so the kernels use them as they are; its reduce_max / min do not (see below).
//
// Every batch carries this file, but ptxas allocates the 128 bytes of shared memory below (one 32-bit word per warp of
// a 1024-wide work-group) only to the kernels that reach a collective defined here.
//
// The reduce_add / max / min defined here are named ov_nv_work_group_reduce_* and are static inline like the rest of
// the prelude, and the end of this file points the built-in names at them with macros, as compat_half.cl does for
// convert_float8. Reusing the names the runtime declares for float, int and uint would depend on how the driver's
// headers declare them. The ov_nv_ overloads cover every type the runtime declares: the types without a definition
// here forward to the runtime's, so every other call reaches the same implementation as without this file. The scan
// and broadcast half overloads add a type the runtime lacks and keep the built-in names. As OpenCL requires, every
// work-item of the work-group has to call a collective; each call ends with a barrier, so consecutive calls can reuse
// the shared buffer.
//
// Depends on:
//     nvidia/compat_common.cl   the cl_khr_fp16 pragma (the half overloads; they need no compat_half.cl built-in)
//
// OpenCL C 2.0 and later only. Below it the compiler declares no work_group_* built-ins, so the forwarding overloads
// would call them through implicit declarations, which it accepts only with a warning ("is invalid in OpenCL") and
// rejects under -Werror. OpenVINO's own kernels are built with -cl-std=CL2.0 or later, but a custom kernel is built with
// the options it gives, and without -cl-std the compiler uses OpenCL C 1.2. Such a kernel cannot call the collectives
// anyway. The NVIDIA compiler declares them under -cl-std=CL3.0 too, without __opencl_c_work_group_collective_functions,
// so OpenCL C 3.0 keeps this file.

#if defined(__NV_CL_C_VERSION) && __OPENCL_C_VERSION__ >= 200

// %laneid does not change while a work-item runs, so this asm is not volatile and repeated reads may be folded.
static inline uint ov_nv_laneid(void){
    uint lane;
    __asm__("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}

// Linear id of the work-item inside its work-group, dim 0 fastest, and the number of work-items in it. The collectives
// also take the linear id as the hardware thread order that groups the work-items into warps for %laneid and
// shfl.sync: CUDA numbers the threads x fastest, and sycl_ptx_kernel.cpp runs dimension d of a work-group on block
// axis d. They are formed from get_local_id and get_local_size rather than get_local_linear_id(), which NVVM forms
// from %envreg9, the work dimension: sycl_ptx_kernel.cpp runs a kernel that reads it with three-dimensional NDRanges
// only.
static inline uint ov_nv_get_linear_tid(void){
    return (uint)get_local_id(0) +
           (uint)get_local_size(0) * ((uint)get_local_id(1) + (uint)get_local_size(1) * (uint)get_local_id(2));
}

static inline uint ov_nv_get_total_threads(void){
    return (uint)get_local_size(0) * (uint)get_local_size(1) * (uint)get_local_size(2);
}

// sycl_device.cpp keeps this buffer out of max_local_mem_size (nvidia_reserved_local_mem_size): update both together.
__asm__(".shared .align 4 .b8 ov_nv_wg_collective_smem[128];");

static inline uint ov_nv_wg_smem_base(void){
    uint r;
    __asm__ volatile("mov.u32 %0,ov_nv_wg_collective_smem;" : "=r"(r));
    return r;
}

// work_group_reduce_add / max / min (float) and work_group_reduce_max / min (int, uint): a butterfly in each warp,
// then one over the per-warp results in ov_nv_wg_collective_smem. A lane folds in its partner only when the partner
// exists, so short warps stay correct. The values move between lanes and through shared memory as 32-bit words, so one
// macro serves the three types.
//
// The runtime's reduce_max / min are wrong in two ways on both devices above:
// - reduce_max (float) seeds its result with FLT_MIN (0x00800000, the smallest positive normal float), so it returns
//   1.17549e-38 for all-negative inputs at every work-group size. softmax_gpu_bf subtracts the row maximum before
//   exp(), so a row of large negative logits comes out as NaN.
// - The in-warp step shuffles with the full mask 0xffffffff even in a partial last warp and folds in the value the
//   absent lanes yield (0), so when the work-group size is not a multiple of 32, reduce_min (float, int, uint) of
//   all-positive inputs and reduce_max (int) of all-negative inputs return 0. pa_tt_bounds calls the int ones.
// The float reduce_add is defined here although the runtime's is correct: the runtime adds the per-warp sums into
// wg_local_store with atom.shared.add.f32, so the order of the float additions, and with it the low bits of the
// result, depends on the order the warps arrive in; the version here adds them in a fixed order. The int / uint
// reduce_add stay the runtime's: they are correct, and integer addition does not depend on the order.
// Reproduce with work_group_reduce_max over all-negative floats (returns 1.17549e-38) and work_group_reduce_min over
// all-positive ints with 33 work-items (returns 0); remove the max / min overrides once the built-ins return the true
// extremum on the supported drivers. No public NVIDIA bug report was found.
#define OV_NV_WG_REDUCE(T, name, combine)                                                                             \
static inline T __attribute__((overloadable)) ov_nv_##name(T x){                                                      \
    const uint total = ov_nv_get_total_threads();                                                                     \
    const uint wid = ov_nv_get_linear_tid() >> 5u;                                                                    \
    const uint laneid = ov_nv_laneid();                                                                               \
    uint wn = total - wid * 32u;                                                                                      \
    if (wn > 32u) wn = 32u;                                                                                           \
    const uint mask = (wn >= 32u) ? 0xffffffffu : ((1u << wn) - 1u);                                                  \
    T v = x;                                                                                                          \
    for (uint off = 16u; off > 0u; off >>= 1u) {                                                                      \
        uint t;                                                                                                       \
        __asm__ volatile("shfl.sync.bfly.b32 %0,%1,%2,31,%3;" : "=r"(t) : "r"(as_uint(v)), "r"(off), "r"(mask));      \
        if ((laneid ^ off) < wn) v = combine(v, as_##T(t));                                                           \
    }                                                                                                                 \
    const uint smem = ov_nv_wg_smem_base();                                                                           \
    if (laneid == 0u) { __asm__ volatile("st.shared.b32 [%0],%1;" :: "r"(smem + wid * 4u), "r"(as_uint(v))); }        \
    __asm__ volatile("bar.sync 0;");                                                                                  \
    if (wid == 0u) {                                                                                                  \
        const uint nw = (total + 31u) >> 5u;                                                                          \
        const uint mask0 = (total >= 32u) ? 0xffffffffu : ((1u << total) - 1u);                                       \
        uint u = 0u;                                                                                                  \
        if (laneid < nw) { __asm__ volatile("ld.shared.b32 %0,[%1];" : "=r"(u) : "r"(smem + laneid * 4u)); }          \
        T w = as_##T(u);                                                                                              \
        for (uint off = 16u; off > 0u; off >>= 1u) {                                                                  \
            uint t;                                                                                                   \
            __asm__ volatile("shfl.sync.bfly.b32 %0,%1,%2,31,%3;" : "=r"(t) : "r"(as_uint(w)), "r"(off), "r"(mask0)); \
            if ((laneid ^ off) < nw) w = combine(w, as_##T(t));                                                       \
        }                                                                                                             \
        if (laneid == 0u) { __asm__ volatile("st.shared.b32 [%0],%1;" :: "r"(smem), "r"(as_uint(w))); }               \
    }                                                                                                                 \
    __asm__ volatile("bar.sync 0;");                                                                                  \
    uint r;                                                                                                           \
    __asm__ volatile("ld.shared.b32 %0,[%1];" : "=r"(r) : "r"(smem));                                                 \
    __asm__ volatile("bar.sync 0;");                                                                                  \
    return as_##T(r);                                                                                                 \
}
#define OV_NV_WG_ADD(a, b) ((a) + (b))
OV_NV_WG_REDUCE(float, work_group_reduce_add, OV_NV_WG_ADD)
OV_NV_WG_REDUCE(float, work_group_reduce_max, fmax)
OV_NV_WG_REDUCE(float, work_group_reduce_min, fmin)
OV_NV_WG_REDUCE(int, work_group_reduce_max, max)
OV_NV_WG_REDUCE(int, work_group_reduce_min, min)
OV_NV_WG_REDUCE(uint, work_group_reduce_max, max)
OV_NV_WG_REDUCE(uint, work_group_reduce_min, min)
#undef OV_NV_WG_ADD
#undef OV_NV_WG_REDUCE

// The other types the runtime declares the reductions for forward to the runtime's: the int / uint reduce_add (see
// above), and the long, ulong and double ones, which the kernels do not call. The built-in names are not yet macros
// here, so `name` is the runtime's function.
#define OV_NV_WG_FORWARD(T, name) \
static inline T __attribute__((overloadable)) ov_nv_##name(T x){return name(x);}
OV_NV_WG_FORWARD(int, work_group_reduce_add)
OV_NV_WG_FORWARD(uint, work_group_reduce_add)
OV_NV_WG_FORWARD(long, work_group_reduce_add)
OV_NV_WG_FORWARD(ulong, work_group_reduce_add)
OV_NV_WG_FORWARD(long, work_group_reduce_max)
OV_NV_WG_FORWARD(ulong, work_group_reduce_max)
OV_NV_WG_FORWARD(long, work_group_reduce_min)
OV_NV_WG_FORWARD(ulong, work_group_reduce_min)
#ifdef cl_khr_fp64
OV_NV_WG_FORWARD(double, work_group_reduce_add)
OV_NV_WG_FORWARD(double, work_group_reduce_max)
OV_NV_WG_FORWARD(double, work_group_reduce_min)
#endif
#undef OV_NV_WG_FORWARD

// The runtime declares the collectives for int, uint, long, ulong, float and double but not half, so a half argument
// is ambiguous between float and double; these exact overloads resolve that and compute in float. reduce_add / max /
// min go to the float definitions above, scan_inclusive_add, scan_exclusive_add and broadcast to the runtime's.
static inline half __attribute__((overloadable)) ov_nv_work_group_reduce_add(half x){
    return (half)ov_nv_work_group_reduce_add((float)x);
}
static inline half __attribute__((overloadable)) ov_nv_work_group_reduce_max(half x){
    return (half)ov_nv_work_group_reduce_max((float)x);
}
static inline half __attribute__((overloadable)) ov_nv_work_group_reduce_min(half x){
    return (half)ov_nv_work_group_reduce_min((float)x);
}
static inline half __attribute__((overloadable)) work_group_scan_inclusive_add(half x){
    return (half)work_group_scan_inclusive_add((float)x);
}
static inline half __attribute__((overloadable)) work_group_scan_exclusive_add(half x){
    return (half)work_group_scan_exclusive_add((float)x);
}
static inline half __attribute__((overloadable)) work_group_broadcast(half x, size_t id){
    return (half)work_group_broadcast((float)x, id);
}

// Point the built-in names at the overloads above. The macros are object-like, so they also catch a name that a
// kernel forms by token pasting.
#undef work_group_reduce_add
#define work_group_reduce_add ov_nv_work_group_reduce_add
#undef work_group_reduce_max
#define work_group_reduce_max ov_nv_work_group_reduce_max
#undef work_group_reduce_min
#define work_group_reduce_min ov_nv_work_group_reduce_min

#endif // defined(__NV_CL_C_VERSION) && __OPENCL_C_VERSION__ >= 200
