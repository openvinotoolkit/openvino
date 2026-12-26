// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//
// half support for the native NVIDIA OpenCL compiler, which accepts half once the cl_khr_fp16 pragma enables it but
// leaves most of the half built-ins out: the HALF_* limits, math overloads, convert_* families, as_* reinterprets,
// vloadN / vstoreN, prefetch and the relational built-ins. It also defines the cl_khr_fp16 macro (see below).
//
// The file covers the forms the kernels are known to call, not the whole of cl_khr_fp16. Among those left out:
// - vloadN from __private memory, and vstoreN to __local or __private memory
// - convert_ulong_sat and the vector _sat conversions of half, the _rtz and _rtn conversions of half, the half to float
//   conversions with a rounding suffix, and the float to half conversions with a rounding suffix
// - convert_float8 of a double8, which the native compiler converts: the convert_float8 workaround below takes over
//   the name and has no double8 overload
// - the half pown, fract, sign and ldexp, and the M_*_H constants
// - select() on a half scalar with an unsigned mask (uchar, ushort, uint, ulong)
// - the scalar isgreater and islessequal, and the relational built-ins other than isgreater, islessequal, isinf,
//   isnan, isfinite, signbit and select
// - clamp() on halfN with half scalar bounds, and mix() on halfN with a half scalar weight
// - the half atomics of cl_ext_float_atomics
// A kernel that calls one fails to build rather than running another overload: as an ambiguous call, a call with no
// matching function or an undeclared identifier, or, for the float to half conversions (convert_half_rte and the
// like), as an unresolved function in ptxas.
//
// Depends on:
//     nvidia/compat_common.cl   the cl_khr_fp16 pragma

#ifdef __NV_CL_C_VERSION

// --------------------------------------------------------------------------------------------------------------------
// cl_khr_fp16 macro
// --------------------------------------------------------------------------------------------------------------------
// NVIDIA ships cl_khr_fp16 as experimental: the pragma enables half and its arithmetic, but the driver does not report
// the extension in CL_DEVICE_EXTENSIONS, the compiler does not define the cl_khr_fp16 macro, and most half built-ins
// are missing (NVIDIA OpenCL release notes, e.g. 536.67). This file supplies the built-ins the kernels use and
// sycl_device_detector.cpp lists only devices with aspect::fp16, so the macro is defined here for the common batch
// headers that test it to declare their half code (common.cl, int2_utils.cl, int4_utils.cl, sub_group_shuffle.cl).
// This does not make the compiler conform to cl_khr_fp16. A driver that defines the macro itself skips this #define;
// the overloads below may then collide with the driver's own half built-ins and must be revisited. They are not put
// under #ifndef cl_khr_fp16 either, as two of them would drop out silently while still needed: the half8 -> float8
// workaround fixes compiler behaviour, not a missing built-in, and the half fma has to round once, which nothing
// guarantees of a half fma the driver might add.
#ifndef cl_khr_fp16
#define cl_khr_fp16 1
#endif

// --------------------------------------------------------------------------------------------------------------------
// Limits
// --------------------------------------------------------------------------------------------------------------------

#ifndef HALF_MAX
#define HALF_MAX 0x1.ffcp15h
#endif
#ifndef HALF_MIN
#define HALF_MIN 0x1.0p-14h
#endif
#ifndef HALF_EPSILON
#define HALF_EPSILON 0x1.0p-10h
#endif
#ifndef HALF_DIG
#define HALF_DIG 3
#endif
#ifndef HALF_MANT_DIG
#define HALF_MANT_DIG 11
#endif
#ifndef HALF_MAX_10_EXP
#define HALF_MAX_10_EXP +4
#endif
#ifndef HALF_MAX_EXP
#define HALF_MAX_EXP +16
#endif
#ifndef HALF_MIN_10_EXP
#define HALF_MIN_10_EXP -4
#endif
#ifndef HALF_MIN_EXP
#define HALF_MIN_EXP -13
#endif
#ifndef HALF_RADIX
#define HALF_RADIX 2
#endif

// --------------------------------------------------------------------------------------------------------------------
// half <-> float conversions
// --------------------------------------------------------------------------------------------------------------------
// The NVIDIA compiler (A100 / sm_80 with driver 590.48.01, B300 / sm_103 with driver 595.91.07) miscompiles a
// half8 -> float8 __builtin_convertvector whose operand is a <8 x half> vector load (a half8 pointer dereference, or
// a ushort8 load through as_half8; vload8 below reads scalars and is not affected): the PTX loads lanes 0-5 with
// ld.v4.b16 / ld.v2.b16 straight into f32 registers without cvt.f32.f16, so they hold the raw half bits. This is the
// v8f16 EXTLOAD bug fixed in upstream LLVM NVPTX by https://github.com/llvm/llvm-project/pull/72672 (LLVM 18); no
// NVIDIA report found. convert_float8 therefore widens lane by lane (one ld.v4.b32 and eight cvt.f32.f16, no slower
// than the builtin), and the helpers below widen half vectors through convert_float<w>; the other widths convert
// correctly on the builtin. Remove the workaround once __builtin_convertvector(*(__global const half8*)p, float8)
// converts all eight lanes.

#undef convert_float
#define convert_float(x)   ((float)(x))
#undef convert_half
#define convert_half(x)    ((half)(x))
#undef convert_float2
#define convert_float2(x)  __builtin_convertvector((x), float2)
#undef convert_float3
#define convert_float3(x)  __builtin_convertvector((x), float3)
#undef convert_float4
#define convert_float4(x)  __builtin_convertvector((x), float4)
#undef convert_float8
static inline float8 __attribute__((overloadable)) ov_nv_convert_float8(half8 x) {
    return (float8)((float)x.s0, (float)x.s1, (float)x.s2, (float)x.s3,
                    (float)x.s4, (float)x.s5, (float)x.s6, (float)x.s7);
}
static inline float8 __attribute__((overloadable)) ov_nv_convert_float8(float8 x) {
    return x;
}
#define OV_NV_CONVERT_FLOAT8(type) \
static inline float8 __attribute__((overloadable)) ov_nv_convert_float8(type##8 x) { \
    return __builtin_convertvector(x, float8); \
}
OV_NV_CONVERT_FLOAT8(char)
OV_NV_CONVERT_FLOAT8(uchar)
OV_NV_CONVERT_FLOAT8(short)
OV_NV_CONVERT_FLOAT8(ushort)
OV_NV_CONVERT_FLOAT8(int)
OV_NV_CONVERT_FLOAT8(uint)
OV_NV_CONVERT_FLOAT8(long)
OV_NV_CONVERT_FLOAT8(ulong)
#undef OV_NV_CONVERT_FLOAT8
#define convert_float8(x) ov_nv_convert_float8(x)
#undef convert_float16
#define convert_float16(x) __builtin_convertvector((x), float16)
// Narrowing does not share that problem, so it stays on the builtin.
#undef convert_half2
#define convert_half2(x)   __builtin_convertvector((x), half2)
#undef convert_half3
#define convert_half3(x)   __builtin_convertvector((x), half3)
#undef convert_half4
#define convert_half4(x)   __builtin_convertvector((x), half4)
#undef convert_half8
#define convert_half8(x)   __builtin_convertvector((x), half8)
#undef convert_half16
#define convert_half16(x)  __builtin_convertvector((x), half16)

// --------------------------------------------------------------------------------------------------------------------
// Math built-ins
// --------------------------------------------------------------------------------------------------------------------
// Every overload computes in float and rounds the result back to half, except fma (see below). Each arity has a
// per-width helper (_VEC) and a front macro that adds the scalar form and instantiates the helper for widths 2, 3, 4,
// 8 and 16.

#define OV_NV_H_UNARY_VEC(fn,w) \
static inline half##w __attribute__((overloadable)) fn(half##w x){return __builtin_convertvector(fn(convert_float##w(x)),half##w);}
#define OV_NV_H_UNARY(fn) \
static inline half __attribute__((overloadable)) fn(half x){return (half)fn((float)x);} \
OV_NV_H_UNARY_VEC(fn,2) OV_NV_H_UNARY_VEC(fn,3) OV_NV_H_UNARY_VEC(fn,4) OV_NV_H_UNARY_VEC(fn,8) OV_NV_H_UNARY_VEC(fn,16)

#define OV_NV_H_BINARY_VEC(fn,impl,w) \
static inline half##w __attribute__((overloadable)) fn(half##w a,half##w b){return __builtin_convertvector(impl(convert_float##w(a),convert_float##w(b)),half##w);}
// Mixed vector / scalar forms broadcast the scalar and reuse the vector overload.
#define OV_NV_H_BINARY_BCAST(fn,w) \
static inline half##w __attribute__((overloadable)) fn(half##w a,half b){return fn(a,(half##w)b);} \
static inline half##w __attribute__((overloadable)) fn(half a,half##w b){return fn((half##w)a,b);}
// OV_NV_H_BINARY_IMPL defines the half overloads of fn on top of the float function impl; OV_NV_H_BINARY uses fn itself.
#define OV_NV_H_BINARY_IMPL(fn,impl) \
static inline half __attribute__((overloadable)) fn(half a,half b){return (half)impl((float)a,(float)b);} \
OV_NV_H_BINARY_VEC(fn,impl,2) OV_NV_H_BINARY_VEC(fn,impl,3) OV_NV_H_BINARY_VEC(fn,impl,4) OV_NV_H_BINARY_VEC(fn,impl,8) \
OV_NV_H_BINARY_VEC(fn,impl,16) \
OV_NV_H_BINARY_BCAST(fn,2) OV_NV_H_BINARY_BCAST(fn,3) OV_NV_H_BINARY_BCAST(fn,4) OV_NV_H_BINARY_BCAST(fn,8) OV_NV_H_BINARY_BCAST(fn,16)
#define OV_NV_H_BINARY(fn) OV_NV_H_BINARY_IMPL(fn,fn)

#define OV_NV_H_TERNARY_VEC(fn,w) \
static inline half##w __attribute__((overloadable)) fn(half##w a,half##w b,half##w c){return __builtin_convertvector(fn(convert_float##w(a),convert_float##w(b),convert_float##w(c)),half##w);}
#define OV_NV_H_TERNARY(fn) \
static inline half __attribute__((overloadable)) fn(half a,half b,half c){return (half)fn((float)a,(float)b,(float)c);} \
OV_NV_H_TERNARY_VEC(fn,2) OV_NV_H_TERNARY_VEC(fn,3) OV_NV_H_TERNARY_VEC(fn,4) OV_NV_H_TERNARY_VEC(fn,8) OV_NV_H_TERNARY_VEC(fn,16)

OV_NV_H_UNARY(acos)   OV_NV_H_UNARY(acosh)  OV_NV_H_UNARY(asin)   OV_NV_H_UNARY(asinh)
OV_NV_H_UNARY(atan)   OV_NV_H_UNARY(atanh)  OV_NV_H_UNARY(cbrt)   OV_NV_H_UNARY(ceil)
OV_NV_H_UNARY(cos)    OV_NV_H_UNARY(cosh)   OV_NV_H_UNARY(erf)    OV_NV_H_UNARY(erfc)
OV_NV_H_UNARY(exp)    OV_NV_H_UNARY(exp2)   OV_NV_H_UNARY(exp10)  OV_NV_H_UNARY(expm1)
OV_NV_H_UNARY(fabs)   OV_NV_H_UNARY(floor)  OV_NV_H_UNARY(lgamma) OV_NV_H_UNARY(log)
OV_NV_H_UNARY(log2)   OV_NV_H_UNARY(log10)  OV_NV_H_UNARY(log1p)  OV_NV_H_UNARY(rint)
OV_NV_H_UNARY(round)  OV_NV_H_UNARY(rsqrt)  OV_NV_H_UNARY(sin)    OV_NV_H_UNARY(sinh)
OV_NV_H_UNARY(sqrt)   OV_NV_H_UNARY(tan)    OV_NV_H_UNARY(tanh)   OV_NV_H_UNARY(tgamma)
OV_NV_H_UNARY(trunc)  OV_NV_H_UNARY(degrees) OV_NV_H_UNARY(radians)
OV_NV_H_UNARY(native_cos)  OV_NV_H_UNARY(native_exp)  OV_NV_H_UNARY(native_exp2)
OV_NV_H_UNARY(native_exp10) OV_NV_H_UNARY(native_log) OV_NV_H_UNARY(native_log2)
OV_NV_H_UNARY(native_log10) OV_NV_H_UNARY(native_recip) OV_NV_H_UNARY(native_rsqrt)
OV_NV_H_UNARY(native_sin)  OV_NV_H_UNARY(native_sqrt) OV_NV_H_UNARY(native_tan)
OV_NV_H_BINARY(atan2)     OV_NV_H_BINARY(copysign) OV_NV_H_BINARY(fdim)
OV_NV_H_BINARY(fmax)      OV_NV_H_BINARY(fmin)     OV_NV_H_BINARY(fmod)
OV_NV_H_BINARY(hypot)     OV_NV_H_BINARY(max)      OV_NV_H_BINARY(min)
OV_NV_H_BINARY(maxmag)    OV_NV_H_BINARY(minmag)
OV_NV_H_BINARY(pow)       OV_NV_H_BINARY(powr)     OV_NV_H_BINARY(remainder)
OV_NV_H_BINARY(step)      OV_NV_H_BINARY(native_divide) OV_NV_H_BINARY(native_powr)
OV_NV_H_TERNARY(mad)
OV_NV_H_TERNARY(clamp)
OV_NV_H_TERNARY(mix)

// cl_khr_fp16 ("Relative Error as ULPs") requires half fma to be correctly rounded, i.e. to round once.
// cl_kernel.h declares fma for float and double only, so a half call is ambiguous, and the float route the other
// overloads take rounds twice: rounding to float first can make the second rounding pick the other half neighbour
// (fma(48, 64.0625, -2^-13) gives 3076 instead of 3074). fma.rn.f16 (sm_53 and later) rounds once; vectors apply it
// lane by lane. The compiler has no builtin for it (__builtin_fmaf16 is unknown) and contracting a half a * b + c
// into fma.rn.f16 is not guaranteed. Drop this overload once cl_kernel.h declares a half fma that lowers to
// fma.rn.f16.
static inline half __attribute__((overloadable)) fma(half a, half b, half c) {
    ushort r;
    __asm__("fma.rn.f16 %0, %1, %2, %3;"
            : "=h"(r) : "h"(__builtin_astype(a, ushort)), "h"(__builtin_astype(b, ushort)), "h"(__builtin_astype(c, ushort)));
    return __builtin_astype(r, half);
}
static inline half2  __attribute__((overloadable)) fma(half2  a, half2  b, half2  c){return (half2)(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y));}
static inline half3  __attribute__((overloadable)) fma(half3  a, half3  b, half3  c){return (half3)(fma(a.xy, b.xy, c.xy), fma(a.z, b.z, c.z));}
static inline half4  __attribute__((overloadable)) fma(half4  a, half4  b, half4  c){return (half4)(fma(a.lo, b.lo, c.lo), fma(a.hi, b.hi, c.hi));}
static inline half8  __attribute__((overloadable)) fma(half8  a, half8  b, half8  c){return (half8)(fma(a.lo, b.lo, c.lo), fma(a.hi, b.hi, c.hi));}
static inline half16 __attribute__((overloadable)) fma(half16 a, half16 b, half16 c){return (half16)(fma(a.lo, b.lo, c.lo), fma(a.hi, b.hi, c.hi));}

#undef OV_NV_H_UNARY_VEC
#undef OV_NV_H_UNARY
#undef OV_NV_H_BINARY_VEC
#undef OV_NV_H_BINARY_BCAST
#undef OV_NV_H_BINARY
#undef OV_NV_H_BINARY_IMPL
#undef OV_NV_H_TERNARY_VEC
#undef OV_NV_H_TERNARY

// --------------------------------------------------------------------------------------------------------------------
// Integer conversions
// --------------------------------------------------------------------------------------------------------------------

// Scalar half to integer conversions go through float. The _sat forms serve the jitters' TO_<name>_TYPE_SAT, which
// covers char to long (no ulong); reorder_data.cl applies it to its CALC_TYPE, half for an f16 input, when it converts
// to an integer type without truncation. They return what the runtime's float conversions return, as an f32 input
// gets: with driver 590.48.01 that includes LONG_MIN rather than 0 from convert_long_sat of a NaN.
static inline char   __attribute__((overloadable)) convert_char    (half x){return (char  )(float)(x);}
static inline uchar  __attribute__((overloadable)) convert_uchar   (half x){return (uchar )(float)(x);}
static inline short  __attribute__((overloadable)) convert_short   (half x){return (short )(float)(x);}
static inline ushort __attribute__((overloadable)) convert_ushort  (half x){return (ushort)(float)(x);}
static inline int    __attribute__((overloadable)) convert_int     (half x){return (int   )(float)(x);}
static inline uint   __attribute__((overloadable)) convert_uint    (half x){return (uint  )(float)(x);}
static inline long   __attribute__((overloadable)) convert_long    (half x){return (long  )(float)(x);}
static inline ulong  __attribute__((overloadable)) convert_ulong   (half x){return (ulong )(float)(x);}
static inline char   __attribute__((overloadable)) convert_char_sat  (half x){return convert_char_sat  ((float)x);}
static inline uchar  __attribute__((overloadable)) convert_uchar_sat (half x){return convert_uchar_sat ((float)x);}
static inline short  __attribute__((overloadable)) convert_short_sat (half x){return convert_short_sat ((float)x);}
static inline ushort __attribute__((overloadable)) convert_ushort_sat(half x){return convert_ushort_sat((float)x);}
static inline int    __attribute__((overloadable)) convert_int_sat   (half x){return convert_int_sat   ((float)x);}
static inline uint   __attribute__((overloadable)) convert_uint_sat  (half x){return convert_uint_sat  ((float)x);}
static inline long   __attribute__((overloadable)) convert_long_sat  (half x){return convert_long_sat  ((float)x);}

// Half vectors reach the integer types through float, widened by convert_float<w> (see the half <-> float section).
#define OV_NV_CONV_INT_VEC(fn, type, w) \
static inline type##w __attribute__((overloadable)) fn##w(half##w x){return __builtin_convertvector(convert_float##w(x),type##w);}
#define OV_NV_CONV_INT(fn, type) \
OV_NV_CONV_INT_VEC(fn, type, 2) OV_NV_CONV_INT_VEC(fn, type, 3) OV_NV_CONV_INT_VEC(fn, type, 4) \
OV_NV_CONV_INT_VEC(fn, type, 8) OV_NV_CONV_INT_VEC(fn, type, 16)
// The rounding families (_rte, _rtp, _sat_rte) differ only in the suffix, which is passed as sfx. Each converts to
// float and hands off to the float overload of the same name.
#define OV_NV_CONV_INT_SFX_VEC(fn, type, sfx, w) \
static inline type##w __attribute__((overloadable)) fn##w##sfx(half##w x){return fn##w##sfx(convert_float##w(x));}
#define OV_NV_CONV_INT_SFX(fn, type, sfx) \
static inline type __attribute__((overloadable)) fn##sfx(half x){return fn##sfx((float)x);} \
OV_NV_CONV_INT_SFX_VEC(fn, type, sfx, 2) OV_NV_CONV_INT_SFX_VEC(fn, type, sfx, 3) \
OV_NV_CONV_INT_SFX_VEC(fn, type, sfx, 4) OV_NV_CONV_INT_SFX_VEC(fn, type, sfx, 8) \
OV_NV_CONV_INT_SFX_VEC(fn, type, sfx, 16)
#define OV_NV_CONV_INT_ROUNDING(fn, type) \
OV_NV_CONV_INT_SFX(fn, type, _rte) OV_NV_CONV_INT_SFX(fn, type, _rtp) OV_NV_CONV_INT_SFX(fn, type, _sat_rte)
#define OV_NV_CONV_INT_ALL(fn, type) \
OV_NV_CONV_INT(fn, type) OV_NV_CONV_INT_ROUNDING(fn, type)
// cl_kernel.h declares convert_<type>[_rte|_rtp|_sat_rte] for every source type except half, so each rounding family
// and the plain family are filled in for all eight integer destinations.
OV_NV_CONV_INT_ALL(convert_char,   char)
OV_NV_CONV_INT_ALL(convert_uchar,  uchar)
OV_NV_CONV_INT_ALL(convert_short,  short)
OV_NV_CONV_INT_ALL(convert_ushort, ushort)
OV_NV_CONV_INT_ALL(convert_int,    int)
OV_NV_CONV_INT_ALL(convert_uint,   uint)
OV_NV_CONV_INT_ALL(convert_long,   long)
OV_NV_CONV_INT_ALL(convert_ulong,  ulong)
#undef OV_NV_CONV_INT_VEC
#undef OV_NV_CONV_INT
#undef OV_NV_CONV_INT_SFX_VEC
#undef OV_NV_CONV_INT_SFX
#undef OV_NV_CONV_INT_ROUNDING
#undef OV_NV_CONV_INT_ALL

// --------------------------------------------------------------------------------------------------------------------
// Reinterpretation (as_*)
// --------------------------------------------------------------------------------------------------------------------

#define OV_NV_ASHALF(w) \
static inline half##w   __attribute__((overloadable)) as_half##w  (ushort##w x){return __builtin_astype(x, half##w  );} \
static inline half##w   __attribute__((overloadable)) as_half##w  (short##w  x){return __builtin_astype(x, half##w  );} \
static inline half##w   __attribute__((overloadable)) as_half##w  (half##w   x){return x;} \
static inline ushort##w __attribute__((overloadable)) as_ushort##w(half##w   x){return __builtin_astype(x, ushort##w);} \
static inline short##w  __attribute__((overloadable)) as_short##w (half##w   x){return __builtin_astype(x, short##w );}
static inline half   __attribute__((overloadable)) as_half  (ushort x){return __builtin_astype(x, half  );}
static inline half   __attribute__((overloadable)) as_half  (short  x){return __builtin_astype(x, half  );}
static inline half   __attribute__((overloadable)) as_half  (half   x){return x;}
static inline ushort __attribute__((overloadable)) as_ushort(half   x){return __builtin_astype(x, ushort);}
static inline short  __attribute__((overloadable)) as_short (half   x){return __builtin_astype(x, short );}
OV_NV_ASHALF(2) OV_NV_ASHALF(3) OV_NV_ASHALF(4) OV_NV_ASHALF(8) OV_NV_ASHALF(16)
#undef OV_NV_ASHALF

// Packed reinterprets between half vectors and 32-bit words: as_float / as_uint / as_int of a half2, as_half2 of a uint
// or int and as_half16 of a uint8. The device is little-endian, so the halves of each word are its low 16 bits first.
// depth_to_space_block2_opt.cl calls as_float(half2). Only sub-group kernels call as_half2(uint) and as_half16(uint8)
// (sub_group.cl, gen9_common_conv_fwd_data_f16.cl and others), and NVIDIA does not select them while sycl_device.cpp
// reports no sub-group support.
static inline float  __attribute__((overloadable)) as_float (half2 x){return __builtin_astype(x, float );}
static inline uint   __attribute__((overloadable)) as_uint  (half2 x){return __builtin_astype(x, uint  );}
static inline int    __attribute__((overloadable)) as_int   (half2 x){return __builtin_astype(x, int   );}
static inline half2  __attribute__((overloadable)) as_half2 (uint  x){return __builtin_astype(x, half2 );}
static inline half2  __attribute__((overloadable)) as_half2 (int   x){return __builtin_astype(x, half2 );}
static inline half16 __attribute__((overloadable)) as_half16(uint8 x){return __builtin_astype(x, half16);}

// --------------------------------------------------------------------------------------------------------------------
// vloadN / vstoreN
// --------------------------------------------------------------------------------------------------------------------

#define OV_NV_VLOAD(as) \
static inline half2  __attribute__((overloadable)) vload2 (size_t o,const as half* p){return (half2 )(p[o*2+0],p[o*2+1]);} \
static inline half3  __attribute__((overloadable)) vload3 (size_t o,const as half* p){return (half3 )(p[o*3+0],p[o*3+1],p[o*3+2]);} \
static inline half4  __attribute__((overloadable)) vload4 (size_t o,const as half* p){return (half4 )(p[o*4+0],p[o*4+1],p[o*4+2],p[o*4+3]);} \
static inline half8  __attribute__((overloadable)) vload8 (size_t o,const as half* p){return (half8 )(p[o*8+0],p[o*8+1],p[o*8+2],p[o*8+3],p[o*8+4],p[o*8+5],p[o*8+6],p[o*8+7]);} \
static inline half16 __attribute__((overloadable)) vload16(size_t o,const as half* p){return (half16)(p[o*16+0],p[o*16+1],p[o*16+2],p[o*16+3],p[o*16+4],p[o*16+5],p[o*16+6],p[o*16+7],p[o*16+8],p[o*16+9],p[o*16+10],p[o*16+11],p[o*16+12],p[o*16+13],p[o*16+14],p[o*16+15]);}
OV_NV_VLOAD(__global)
OV_NV_VLOAD(__constant)
OV_NV_VLOAD(__local)
#undef OV_NV_VLOAD

#define OV_NV_VSTORE(as) \
static inline void __attribute__((overloadable)) vstore2 (half2  v,size_t o,as half* p){p[o*2+0]=v.s0;p[o*2+1]=v.s1;} \
static inline void __attribute__((overloadable)) vstore3 (half3  v,size_t o,as half* p){p[o*3+0]=v.s0;p[o*3+1]=v.s1;p[o*3+2]=v.s2;} \
static inline void __attribute__((overloadable)) vstore4 (half4  v,size_t o,as half* p){p[o*4+0]=v.s0;p[o*4+1]=v.s1;p[o*4+2]=v.s2;p[o*4+3]=v.s3;} \
static inline void __attribute__((overloadable)) vstore8 (half8  v,size_t o,as half* p){p[o*8+0]=v.s0;p[o*8+1]=v.s1;p[o*8+2]=v.s2;p[o*8+3]=v.s3;p[o*8+4]=v.s4;p[o*8+5]=v.s5;p[o*8+6]=v.s6;p[o*8+7]=v.s7;} \
static inline void __attribute__((overloadable)) vstore16(half16 v,size_t o,as half* p){p[o*16+0]=v.s0;p[o*16+1]=v.s1;p[o*16+2]=v.s2;p[o*16+3]=v.s3;p[o*16+4]=v.s4;p[o*16+5]=v.s5;p[o*16+6]=v.s6;p[o*16+7]=v.s7;p[o*16+8]=v.s8;p[o*16+9]=v.s9;p[o*16+10]=v.sa;p[o*16+11]=v.sb;p[o*16+12]=v.sc;p[o*16+13]=v.sd;p[o*16+14]=v.se;p[o*16+15]=v.sf;}
OV_NV_VSTORE(__global)
#undef OV_NV_VSTORE

// --------------------------------------------------------------------------------------------------------------------
// prefetch
// --------------------------------------------------------------------------------------------------------------------
// The NVIDIA headers have no halfN overloads of prefetch, so a call on a half pointer is ambiguous. Each one prefetches
// the same bytes through the uchar overload.

#define OV_NV_H_PREFETCH(w) \
static inline void __attribute__((overloadable)) prefetch(const __global half##w* p, size_t n){prefetch((const __global uchar*)p, n*sizeof(half##w));}
OV_NV_H_PREFETCH()
OV_NV_H_PREFETCH(2)
OV_NV_H_PREFETCH(3)
OV_NV_H_PREFETCH(4)
OV_NV_H_PREFETCH(8)
OV_NV_H_PREFETCH(16)
#undef OV_NV_H_PREFETCH

// --------------------------------------------------------------------------------------------------------------------
// Relational built-ins
// --------------------------------------------------------------------------------------------------------------------
// The NVIDIA headers declare the relational built-ins for float and double only. Those taking halfN return shortN:
// select() and the vector ?: need the condition's element size to match the operands.
#define OV_NV_H_RELATIONAL_VEC(fn,w) \
static inline short##w __attribute__((overloadable)) fn(half##w a,half##w b){return convert_short##w(fn(convert_float##w(a),convert_float##w(b)));}
#define OV_NV_H_RELATIONAL(fn) \
OV_NV_H_RELATIONAL_VEC(fn,2) OV_NV_H_RELATIONAL_VEC(fn,3) OV_NV_H_RELATIONAL_VEC(fn,4) OV_NV_H_RELATIONAL_VEC(fn,8) OV_NV_H_RELATIONAL_VEC(fn,16)
OV_NV_H_RELATIONAL(isgreater)
OV_NV_H_RELATIONAL(islessequal)
#undef OV_NV_H_RELATIONAL_VEC
#undef OV_NV_H_RELATIONAL

// select(): a half scalar takes b where its mask is nonzero and a vector lane where the MSB of its mask lane is set,
// as the OpenCL C specification requires. A vector mask has the operands' element size (shortN or ushortN), so the
// lanes go through the integer select as their bits. detection_output_common.cl selects half4 scores with the short4
// that isgreater returns.
#define OV_NV_H_SELECT(mask_type) \
static inline half __attribute__((overloadable)) select(half a, half b, mask_type c){return c ? b : a;}
OV_NV_H_SELECT(char)
OV_NV_H_SELECT(short)
OV_NV_H_SELECT(int)
OV_NV_H_SELECT(long)
#undef OV_NV_H_SELECT
#define OV_NV_H_SELECT_VEC(w, mask_type) \
static inline half##w __attribute__((overloadable)) select(half##w a, half##w b, mask_type##w c){return as_half##w(select(as_short##w(a), as_short##w(b), c));}
#define OV_NV_H_SELECT_VEC_ALL(w) OV_NV_H_SELECT_VEC(w, short) OV_NV_H_SELECT_VEC(w, ushort)
OV_NV_H_SELECT_VEC_ALL(2) OV_NV_H_SELECT_VEC_ALL(3) OV_NV_H_SELECT_VEC_ALL(4) OV_NV_H_SELECT_VEC_ALL(8)
OV_NV_H_SELECT_VEC_ALL(16)
#undef OV_NV_H_SELECT_VEC_ALL
#undef OV_NV_H_SELECT_VEC

// isinf, isnan, isfinite and signbit test the bits: the low 15 bits of a half are 0x7C00 for an infinity, above that
// for a NaN and below it for a finite value, and bit 15 is the sign, so signbit also reports the sign of -0 and of a
// NaN. The scalar forms return int (1 where true) as the OpenCL C specification requires, the vector forms shortN (-1
// where true) as above. Without them a half argument is ambiguous; the kernels reach them through the activation jit
// (isinf, RELU_NEGATIVE_SLOPE), the eltwise jit (isnan for MIN / MAX and IsNaN, isfinite for IsFinite, isinf and
// signbit for IsInf) and group_normalization_ref.cl (isfinite on INPUT0_TYPE).
#define OV_NV_H_CLASSIFY_VEC(fn, op, w) \
static inline short##w __attribute__((overloadable)) fn(half##w x){return (as_ushort##w(x) & (ushort##w)0x7FFF) op (ushort##w)0x7C00;}
#define OV_NV_H_CLASSIFY(fn, op) \
static inline int __attribute__((overloadable)) fn(half x){return (as_ushort(x) & (ushort)0x7FFF) op (ushort)0x7C00;} \
OV_NV_H_CLASSIFY_VEC(fn, op, 2) OV_NV_H_CLASSIFY_VEC(fn, op, 3) OV_NV_H_CLASSIFY_VEC(fn, op, 4) \
OV_NV_H_CLASSIFY_VEC(fn, op, 8) OV_NV_H_CLASSIFY_VEC(fn, op, 16)
OV_NV_H_CLASSIFY(isinf, ==)
OV_NV_H_CLASSIFY(isnan, >)
OV_NV_H_CLASSIFY(isfinite, <)
#undef OV_NV_H_CLASSIFY
#undef OV_NV_H_CLASSIFY_VEC
static inline int __attribute__((overloadable)) signbit(half x){return as_ushort(x) >> 15;}
#define OV_NV_H_SIGNBIT(w) \
static inline short##w __attribute__((overloadable)) signbit(half##w x){return as_short##w(x) >> (short##w)15;}
OV_NV_H_SIGNBIT(2) OV_NV_H_SIGNBIT(3) OV_NV_H_SIGNBIT(4) OV_NV_H_SIGNBIT(8) OV_NV_H_SIGNBIT(16)
#undef OV_NV_H_SIGNBIT

#endif // __NV_CL_C_VERSION
