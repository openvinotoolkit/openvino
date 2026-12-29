// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reduce.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <common/c_types_map.hpp>
#include <common/memory_desc_wrapper.hpp>
#include <common/primitive_attr.hpp>
#include <common/utils.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "common/primitive_hashing_utils.hpp"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "eltwise.h"
#include "fake_quantize.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "node.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/node_config.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reduce_l1.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/util/arithmetic_reductions_keep_dims.hpp"
#include "openvino/op/util/logical_reduction_keep_dims.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/bfloat16.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <xbyak/xbyak.h>

#    include <type_traits>

#    include "cpu/x64/cpu_isa_traits.hpp"
#    include "cpu/x64/injectors/jit_uni_depthwise_injector.hpp"
#    include "cpu/x64/injectors/jit_uni_eltwise_injector.hpp"
#    include "cpu/x64/injectors/jit_uni_quantization_injector.hpp"
#    include "cpu/x64/jit_generator.hpp"
#    include "emitters/plugin/x64/jit_bf16_emitters.hpp"
#    include "utils/cpu_utils.hpp"
#endif

#if defined(OV_CPU_WITH_ACL)
#    include "cpu_memory.h"
#    include "nodes/executors/executor.hpp"
#    include "nodes/executors/reduce_list.hpp"
#endif

using namespace dnnl;

using namespace dnnl::impl;
using namespace dnnl::impl::utils;
#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
using namespace dnnl::impl::cpu::x64;
using namespace Xbyak;
#endif

#define SET_SRC_DIM_VALUE(batch, channel, depth, height, width) \
    IB = batch;                                                 \
    IC = channel;                                               \
    ID = depth;                                                 \
    IH = height;                                                \
    IW = width;
#define SET_DST_DIM_VALUE(batch, channel, depth, height, width) \
    OB = batch;                                                 \
    OC = channel;                                               \
    OD = depth;                                                 \
    OH = height;                                                \
    OW = width;

#define GET_OFF(field)      offsetof(jit_reduce_call_args, field)
#define GET_OFF_POST(field) offsetof(jit_reduce_post_call_args, field)

#define GET_PTR_N_PLN                                                          \
    const uint8_t* in_ptr_n = in_ptr + src_data_size * ib * IC * ID * IH * IW; \
    uint8_t* out_ptr_n = out_ptr + dst_data_size * ob * OC * OD * OH * OW;
#define GET_PTR_NC_PLN                                                       \
    const uint8_t* in_ptr_nc = in_ptr_n + src_data_size * ic * ID * IH * IW; \
    uint8_t* out_ptr_nc = out_ptr_n + dst_data_size * oc * OD * OH * OW;
#define GET_PTR_NCD_PLN                                                   \
    const uint8_t* in_ptr_ncd = in_ptr_nc + src_data_size * id * IH * IW; \
    uint8_t* out_ptr_ncd = out_ptr_nc + dst_data_size * od * OH * OW;
#define GET_PTR_NCDH_PLN                                               \
    const uint8_t* in_ptr_ncdh = in_ptr_ncd + src_data_size * ih * IW; \
    uint8_t* out_ptr_ncdh = out_ptr_ncd + dst_data_size * oh * OW;
#define GET_PTR_NCD_BASE_PTR_N_PLN                                                   \
    const uint8_t* in_ptr_ncd = in_ptr_n + src_data_size * (ic * ID + id) * IH * IW; \
    uint8_t* out_ptr_ncd = out_ptr_n + dst_data_size * (oc * OD + od) * OH * OW;
#define GET_PTR_N_BLK                                                                      \
    const uint8_t* in_ptr_n = in_ptr + src_data_size * ib * ICB * ID * IH * IW * blk_size; \
    uint8_t* out_ptr_n = out_ptr + dst_data_size * ob * OCB * OD * OH * OW * blk_size;
#define GET_PTR_NC_BLK                                                                   \
    const uint8_t* in_ptr_nc = in_ptr_n + src_data_size * icb * ID * IH * IW * blk_size; \
    uint8_t* out_ptr_nc = out_ptr_n + dst_data_size * ocb * OD * OH * OW * blk_size;
#define GET_PTR_NCD_BLK                                                              \
    const uint8_t* in_ptr_ncd = in_ptr_nc + src_data_size * id * IH * IW * blk_size; \
    uint8_t* out_ptr_ncd = out_ptr_nc + dst_data_size * od * OH * OW * blk_size;
#define GET_PTR_NCDH_BLK                                                          \
    const uint8_t* in_ptr_ncdh = in_ptr_ncd + src_data_size * ih * IW * blk_size; \
    uint8_t* out_ptr_ncdh = out_ptr_ncd + dst_data_size * oh * OW * blk_size;
#define GET_PTR_NCDHW_BLK                                                      \
    const uint8_t* in_ptr_ncdhw = in_ptr_ncdh + src_data_size * iw * blk_size; \
    uint8_t* out_ptr_ncdhw = out_ptr_ncdh + dst_data_size * ow * blk_size;
#define GET_PTR_NCD_BASE_PTR_N_BLK                                                               \
    const uint8_t* in_ptr_ncd = in_ptr_n + src_data_size * (icb * ID + id) * IH * IW * blk_size; \
    uint8_t* out_ptr_ncd = out_ptr_n + dst_data_size * (ocb * OD + od) * OH * OW * blk_size;

namespace ov::intel_cpu::node {
namespace {

struct ReduceKey {
    jit_reduce_config_params jcp;
    dnnl::post_ops postOps;

    [[nodiscard]] size_t hash() const;
    bool operator==(const ReduceKey& rhs) const;
};

size_t ReduceKey::hash() const {
    using namespace dnnl::impl;
    using namespace dnnl::impl::primitive_hashing;

    size_t seed = 0;
    seed = hash_combine(seed, jcp.layout);
    seed = hash_combine(seed, jcp.reduce_mode);
    seed = hash_combine(seed, jcp.fuse_low_precision);
    seed = hash_combine(seed, jcp.fuse_broadcast);
    seed = hash_combine(seed, jcp.round_to_zero);
    seed = hash_combine(seed, jcp.src_dt);
    seed = hash_combine(seed, jcp.dst_dt);
    seed = get_post_op_hash(seed, *postOps.get());

    return seed;
}

bool ReduceKey::operator==(const ReduceKey& rhs) const {
    return jcp.layout == rhs.jcp.layout && jcp.reduce_mode == rhs.jcp.reduce_mode &&
           jcp.fuse_low_precision == rhs.jcp.fuse_low_precision && jcp.fuse_broadcast == rhs.jcp.fuse_broadcast &&
           jcp.round_to_zero == rhs.jcp.round_to_zero && jcp.src_dt == rhs.jcp.src_dt && jcp.dst_dt == rhs.jcp.dst_dt &&
           *postOps.get() == *rhs.postOps.get();
}
}  // namespace

// some utility functions
static inline bool isFloatCompatible(memory::data_type type) {
    return memory::data_type::f32 == type || memory::data_type::bf16 == type || memory::data_type::f16 == type;
}

#if defined(OPENVINO_ARCH_X86_64)

template <cpu_isa_t isa>
struct jit_uni_reduce_kernel_f32 : public jit_uni_reduce_kernel, public jit_generator_t {
    DECLARE_CPU_JIT_AUX_FUNCTIONS(jit_uni_reduce_kernel_f32)

    explicit jit_uni_reduce_kernel_f32(jit_reduce_config_params jcp)
        : jit_uni_reduce_kernel(jcp),
          jit_generator_t(jit_name()) {}

    void create_ker() override {
        jit_generator_t::create_kernel();
        ker_ = jit_kernel_cast<decltype(ker_)>(jit_ker());
    }

    void generate() override {
        if (jcp_.reduce_mode == Algorithm::ReduceLogSumExp) {
            exp_injector = std::make_shared<jit_uni_eltwise_injector_t<isa>>(this,
                                                                             alg_kind::eltwise_exp,
                                                                             0.F,
                                                                             0.F,
                                                                             1.F,
                                                                             data_type::f32);
        }

        uni_vcvtneps2bf16 = std::make_shared<jit_uni_vcvtneps2bf16>(this, isa);

        this->preamble();

        planar_layout = jcp_.layout == ReduceLayoutType::reduce_ncsp || jcp_.layout == ReduceLayoutType::reduce_nspc;
        support_intermediate_int = jcp_.reduce_mode == Algorithm::ReduceProd;

        mov(reg_src, ptr[reg_params + GET_OFF(src)]);
        mov(reg_dst, ptr[reg_params + GET_OFF(dst)]);
        mov(reg_work_amount, ptr[reg_params + GET_OFF(work_amount)]);
        mov(reg_work_batch, ptr[reg_params + GET_OFF(work_batch)]);
        if (planar_layout) {
            mov(reg_reduce_w, ptr[reg_params + GET_OFF(reduce_w)]);
        }

        if (jcp_.reduce_mode == Algorithm::ReduceAnd || jcp_.reduce_mode == Algorithm::ReduceL1 ||
            jcp_.reduce_mode == Algorithm::ReduceMax || jcp_.reduce_mode == Algorithm::ReduceMin ||
            jcp_.reduce_mode == Algorithm::ReduceProd || jcp_.reduce_mode == Algorithm::ReduceOr) {
            mov(reg_table, l_table);
        }

        if (isa == cpu::x64::avx512_core || jcp_.reduce_mode == Algorithm::ReduceAnd ||
            jcp_.reduce_mode == Algorithm::ReduceOr) {
            uni_vpxor(vmm_zero, vmm_zero, vmm_zero);
        }

        if ((isa == cpu::x64::avx512_core && jcp_.reduce_mode == Algorithm::ReduceAnd) ||
            jcp_.reduce_mode == Algorithm::ReduceOr) {
            uni_vmovups(vmm_aux, table_val(0));
        }

        reduce_main();
        reduce_tail();

        this->postamble();

        uni_vcvtneps2bf16->emit_data();

        if (jcp_.reduce_mode == Algorithm::ReduceAnd || jcp_.reduce_mode == Algorithm::ReduceL1 ||
            jcp_.reduce_mode == Algorithm::ReduceMax || jcp_.reduce_mode == Algorithm::ReduceMin ||
            jcp_.reduce_mode == Algorithm::ReduceProd || jcp_.reduce_mode == Algorithm::ReduceOr) {
            prepare_aux_table();
        } else if (jcp_.reduce_mode == Algorithm::ReduceLogSumExp) {
            exp_injector->prepare_table();
        }
    }

private:
    static_assert(isa == cpu::x64::avx2 || isa == cpu::x64::avx512_core);
    using Vmm = std::conditional_t<isa == cpu::x64::avx2, Xbyak::Ymm, Xbyak::Zmm>;
    size_t vlen = cpu_isa_traits_t<isa>::vlen;
    bool planar_layout = false;
    bool support_intermediate_int = false;

    Xbyak::Address table_val(int index) {
        return ptr[reg_table + index * vlen];
    }

    Xbyak::Reg64 reg_src = r8;
    Xbyak::Reg64 reg_dst = r9;
    Xbyak::Reg64 reg_idx = rdx;
    Xbyak::Reg64 reg_work_amount = r10;
    Xbyak::Reg64 reg_reduce_w = r11;
    Xbyak::Reg64 reg_reduce_stride = r12;
    Xbyak::Reg64 reg_work_batch = r13;
    Xbyak::Reg64 reg_table = r14;
    Xbyak::Reg64 reg_params = abi_param1;

    Xbyak::Reg8 reg_tmp_8 = r15b;
    Xbyak::Reg16 reg_tmp_16 = r15w;
    Xbyak::Reg32 reg_tmp_32 = r15d;
    Xbyak::Reg64 reg_tmp_64 = r15;

    Xbyak::Reg64 reg_src_aux = rax;
    Xbyak::Reg64 reg_work_batch_aux = rbx;
    Xbyak::Reg64 reg_can_divide = rbp;
    Xbyak::Reg64 reg_divisor = reg_can_divide;

    Vmm vmm_aux = Vmm(0);
    Xmm xmm_aux = Xmm(0);
    Vmm vmm_src = Vmm(1);
    Xmm xmm_src = Xmm(1);
    Vmm vmm_dst = Vmm(2);
    Xmm xmm_dst = Xmm(2);
    Vmm vmm_zero = Vmm(3);
    Xmm xmm_zero = Xmm(3);
    Xmm xmm_aux1 = Xmm(5);
    Xmm xmm_aux2 = Xmm(6);
    Xmm xmm_aux3 = Xmm(7);
    Vmm vmm_idx = Vmm(8);
    Vmm vmm_mask = Vmm(9);

    const Xbyak::Opmask k_mask = Xbyak::Opmask(1);

    Xbyak::Label l_table;

    std::shared_ptr<jit_uni_vcvtneps2bf16> uni_vcvtneps2bf16;
    std::shared_ptr<jit_uni_eltwise_injector_t<isa>> exp_injector;

    void reduce_main() {
        // ================================================================
        // ***isa: AVX512***
        // ReduceAnd (Logical And)
        // step 1: init dst 0x3f800000 (1.0f)
        //              aux 0x3f800000 (1.0f)
        //             zero 0x00000000 (0.0f)
        // step 2: if src equals 0, set mask bit 0, else set mask bit 1
        // step 3: src = mask bit == 0 ? zero : aux
        // step 4: dst = dst & src
        //                  src    mask_bit    new_src    dst    new_dst
        //         case 1    ~0        1         1.0f     1.0f     1.0f
        //         case 2     0        0         0.0f     1.0f     0.0f
        //         case 3    ~0        1         1.0f     0.0f     0.0f
        //         case 4     0        0         0.0f     0.0f     0.0f
        // step 5: loop: offset src, and do step 2 and step 3
        //
        // ReduceOr (Logical Or)
        // step 1: init dst 0x00000000 (0.0f)
        //              aux 0x3f800000 (1.0f)
        //             zero 0x00000000 (0.0f)
        // step 2: if src equals 0, set mask bit 0, else set mask bit 1
        // step 3: src = mask bit == 0 ? zero : aux
        // step 4: dst = dst | src
        //                  src    mask_bit    new_src    dst    new_dst
        //         case 1     0        0         0.0f     0.0f     0.0f
        //         case 2    ~0        1         1.0f     0.0f     1.0f
        //         case 3     0        0         0.0f     1.0f     1.0f
        //         case 4    ~0        1         1.0f     1.0f     1.0f
        // step 5: loop: offset src, and do step 2 and step 3
        // ================================================================
        // ***isa: AVX2***
        // ReduceAnd (Logical And)
        // step 1: init dst 0x3f800000 (1.0f)
        // step 2: if src equals 0, set it 0x00000000, else set 0xffffffff
        // step 3: dst = dst & src
        //         0x3f800000 = 0x3f800000 & 0xffffffff (result: 1.0f)
        //         0x00000000 = 0x3f800000 & 0x00000000 (result: 0.0f)
        //         0x00000000 = 0x00000000 & 0xffffffff (result: 0.0f)
        //         0x00000000 = 0x00000000 & 0x00000000 (result: 0.0f)
        // step 4: loop: offset src, and do step 2 and step 3
        //
        // ReduceOr (Logical Or)
        // step 1: init dst 0x00000000 (0.0f)
        //              aux 0x3f800000 (1.0f)
        // step 2: dst = dst | src
        //         0x00000000 = 0x00000000 | 0x00000000
        //                  A = 0x00000000 | A
        //                  A =          A | 0x00000000
        //                  C =          A | B
        // (A, B stand for number other than 0x00000000)
        // step 3: loop: offset src, and do step 2
        // step 4: if dst equals 0, set it 0x00000000, else set 0xffffffff
        // step 5: dst = dst & aux
        //         0x00000000 = 0x00000000 & 0x3f800000 (result: 0.0f)
        //         0x3f800000 = 0xffffffff & 0x3f800000 (result: 1.0f)
        // ================================================================
        Xbyak::Label reduce_to_vector_label;
        Xbyak::Label reduce_to_scalar_label;
        Xbyak::Label reduce_to_gather_label;
        Xbyak::Label reduce_main_end_label;
        if (planar_layout) {
            cmp(reg_work_batch, 0);
            je(reduce_to_gather_label, T_NEAR);

            cmp(reg_reduce_w, 1);  // planar layout reducing W
            je(reduce_to_scalar_label, T_NEAR);
        }

        // store vmm_dst directly into memory after reducing
        // cases: [planar layout reducing other dimensions but W] [blocked layout]
        L(reduce_to_vector_label);
        {
            int step = vlen / sizeof(float);
            cmp(reg_work_amount, step);
            jl(reduce_main_end_label, T_NEAR);  // avoid illegal loading and storing

            if (jcp_.reduce_mode == Algorithm::ReduceL1) {
                uni_vmovups(vmm_aux, table_val(1));
            }

            // load
            load_dst_vector();

            // reduce
            reduce_kernel();

            if (jcp_.reduce_mode == Algorithm::ReduceMean) {
                Xbyak::Label reduce_divide_end_label;
                mov(reg_can_divide, ptr[reg_params + GET_OFF(can_divide)]);
                cmp(reg_can_divide, 0);
                je(reduce_divide_end_label, T_NEAR);
                {
                    mov(reg_divisor, ptr[reg_params + GET_OFF(divisor)]);
                    uni_vbroadcastss(vmm_aux, ptr[reg_divisor]);
                    uni_vdivps(vmm_dst, vmm_dst, vmm_aux);
                }
                L(reduce_divide_end_label);
            }

            // store
            store_dst_vector();

            jmp(reduce_main_end_label, T_NEAR);
        }

        // reduce vector in vmm_dst to be a scalar before store into memory
        // cases: [planar layout reducing W]
        L(reduce_to_scalar_label);
        {
            // init dst, dst loading is embedded in horiz_reduce_store
            switch (jcp_.reduce_mode) {
            case Algorithm::ReduceAnd:
                uni_vmovups(vmm_dst, table_val(0));
                break;
            case Algorithm::ReduceProd:
                if (isFloatCompatible(jcp_.src_dt)) {
                    uni_vmovups(vmm_dst, table_val(0));
                } else {
                    uni_vmovups(vmm_dst, table_val(6));
                }
                break;
            case Algorithm::ReduceL1:
                uni_vmovups(vmm_aux, table_val(1));
                uni_vpxor(vmm_dst, vmm_dst, vmm_dst);
                break;
            case Algorithm::ReduceL2:
            case Algorithm::ReduceLogSum:
            case Algorithm::ReduceLogSumExp:
            case Algorithm::ReduceMean:
            case Algorithm::ReduceOr:
            case Algorithm::ReduceSum:
            case Algorithm::ReduceSumSquare:
                uni_vpxor(vmm_dst, vmm_dst, vmm_dst);
                break;
            case Algorithm::ReduceMax:
                if (isFloatCompatible(jcp_.dst_dt)) {
                    uni_vmovups(vmm_dst, table_val(2));
                } else {
                    uni_vmovups(vmm_dst, table_val(4));
                }
                break;
            case Algorithm::ReduceMin:
                if (isFloatCompatible(jcp_.dst_dt)) {
                    uni_vmovups(vmm_dst, table_val(3));
                } else {
                    uni_vmovups(vmm_dst, table_val(5));
                }
                break;
            default:
                assert(!"unsupported reduce mode");
            }
            // reduce
            reduce_main_loop();
            if (jcp_.reduce_mode == Algorithm::ReduceOr && isa != cpu::x64::avx512_core) {
                uni_cmpneqps(vmm_dst, vmm_dst, vmm_zero);
                uni_vandps(vmm_dst, vmm_dst, vmm_aux);
            }
            // store
            // store after horizontal calculation and calculation with loaded original ptr[reg_dst]
            horiz_reduce_store(vmm_dst, jcp_.dst_dt, true);

            jmp(reduce_main_end_label, T_NEAR);
        }

        // load vmm_src with gather, then store vmm_dst directly into memory after reducing
        // cases: [planar layout reducing small W]
        L(reduce_to_gather_label);
        {
            int step = 1;
            cmp(reg_work_amount, step);
            jl(reduce_main_end_label, T_NEAR);  // avoid illegal loading and storing

            mov(reg_idx, ptr[reg_params + GET_OFF(idx)]);
            uni_vmovdqu(vmm_idx, ptr[reg_idx]);

            if (jcp_.reduce_mode == Algorithm::ReduceL1) {
                uni_vmovups(vmm_aux, table_val(1));
            }

            // load
            load_dst_vector();

            // reduce
            Xbyak::Label reduce_loop_label;
            Xbyak::Label reduce_loop_end_label;
            L(reduce_loop_label);
            {
                cmp(reg_work_amount, step);
                jl(reduce_loop_end_label, T_NEAR);

                reduce_gather(vmm_dst, 0);

                add(reg_src, step * jcp_.src_data_size);
                sub(reg_work_amount, step);
                jmp(reduce_loop_label, T_NEAR);
            }
            L(reduce_loop_end_label);

            // store
            store_dst_vector();

            jmp(reduce_main_end_label, T_NEAR);
        }

        L(reduce_main_end_label);
    }

    void reduce_tail() {
        if (jcp_.reduce_mode == Algorithm::ReduceL1) {
            uni_vmovups(xmm_aux, table_val(1));
        }

        Xbyak::Label tail_dst_shifted_label;
        Xbyak::Label tail_dst_fixed_label;
        Xbyak::Label reduce_tail_end_label;
        if (planar_layout) {
            cmp(reg_reduce_w, 1);  // planar layout reducing W
            je(tail_dst_fixed_label, T_NEAR);
        }

        // each src scalar reduce to each dst scalar (X1, X2, X3, ...) -> (Y1, Y2, Y3, ...)
        // cases: [planar layout reducing other dimensions but W] [blocked layout concern padding]
        L(tail_dst_shifted_label);
        {
            reduce_kernel_tail();

            jmp(reduce_tail_end_label, T_NEAR);
        }

        // each src scalar reduce to the same dst scalar (X1, X2, X3, ...) -> (Y1)
        // cases: [planar layout reducing W]
        L(tail_dst_fixed_label);
        {
            // load
            load_scalar(xmm_dst, ptr[reg_dst], jcp_.dst_dt);

            Xbyak::Label reduce_loop_label;
            Xbyak::Label reduce_loop_end_label;

            // reduce
            int step = 1;
            L(reduce_loop_label);
            {
                cmp(reg_work_amount, step);
                jl(reduce_loop_end_label, T_NEAR);

                load_scalar(xmm_src, ptr[reg_src], jcp_.src_dt);

                reduce_kernel_scalar(xmm_src, xmm_dst);
                if (jcp_.reduce_mode == Algorithm::ReduceOr) {
                    uni_cmpneqps(xmm_dst, xmm_dst, xmm_zero);
                    uni_vandps(xmm_dst, xmm_dst, xmm_aux);
                }

                add(reg_src, step * jcp_.src_data_size);
                sub(reg_work_amount, step);

                jmp(reduce_loop_label, T_NEAR);
            }
            L(reduce_loop_end_label);

            // store
            store_scalar(ptr[reg_dst], xmm_dst, jcp_.dst_dt);
        }

        L(reduce_tail_end_label);
    }

    void init_reg_reduce_stride() {
        mov(reg_reduce_stride, ptr[reg_params + GET_OFF(reduce_stride)]);
        mul_by_const(reg_reduce_stride, reg_tmp_64, jcp_.src_data_size);
    }

    void reduce_kernel() {
        Xbyak::Label reduce_label;
        Xbyak::Label reduce_end_label;
        Xbyak::Label reduce_batch_label;
        Xbyak::Label reduce_batch_end_label;

        int step = vlen / sizeof(float);
        cmp(reg_work_batch, 1);
        je(reduce_label, T_NEAR);

        init_reg_reduce_stride();

        L(reduce_batch_label);
        {
            cmp(reg_work_amount, step);
            jl(reduce_end_label, T_NEAR);

            reduce_batch();

            add(reg_src, step * jcp_.src_data_size);
            sub(reg_work_amount, step);
            jmp(reduce_batch_label, T_NEAR);
        }
        L(reduce_batch_end_label);

        L(reduce_label);
        {
            cmp(reg_work_amount, step);
            jl(reduce_end_label, T_NEAR);

            reduce_once();

            add(reg_src, step * jcp_.src_data_size);
            sub(reg_work_amount, step);
            jmp(reduce_label, T_NEAR);
        }
        L(reduce_end_label);
    }

    void reduce_once() {
        load_vector(vmm_src, ptr[reg_src], jcp_.src_dt);
        reduce_kernel(vmm_src, vmm_dst);
    }

    void reduce_batch() {
        mov(reg_src_aux, reg_src);
        mov(reg_work_batch_aux, reg_work_batch);

        Xbyak::Label reduce_batch_loop_label;
        Xbyak::Label reduce_batch_loop_end_label;
        L(reduce_batch_loop_label);
        {
            cmp(reg_work_batch_aux, 1);
            jl(reduce_batch_loop_end_label, T_NEAR);

            load_vector(vmm_src, ptr[reg_src_aux], jcp_.src_dt);
            reduce_kernel(vmm_src, vmm_dst);

            add(reg_src_aux, reg_reduce_stride);
            sub(reg_work_batch_aux, 1);
            jmp(reduce_batch_loop_label, T_NEAR);
        }
        L(reduce_batch_loop_end_label);
    }

    void reduce_gather(Vmm vmm_dst, int offset) {
        switch (jcp_.src_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            if (isa == cpu::x64::avx512_core) {
                kxnord(k_mask, k_mask, k_mask);
                if (jcp_.src_dt == memory::data_type::f32) {
                    vgatherdps(vmm_src | k_mask, ptr[reg_src + offset + vmm_idx]);
                } else {
                    vpgatherdd(vmm_src | k_mask, ptr[reg_src + offset + vmm_idx]);
                    if (!support_intermediate_int) {
                        uni_vcvtdq2ps(vmm_src, vmm_src);
                    }
                }
            } else {
                uni_vpcmpeqd(vmm_mask, vmm_mask, vmm_mask);
                if (jcp_.src_dt == memory::data_type::f32) {
                    vgatherdps(vmm_src, ptr[reg_src + offset + vmm_idx], vmm_mask);
                } else {
                    vpgatherdd(vmm_src, ptr[reg_src + offset + vmm_idx], vmm_mask);
                    if (!support_intermediate_int) {
                        uni_vcvtdq2ps(vmm_src, vmm_src);
                    }
                }
            }
            break;
        case memory::data_type::bf16:
        case memory::data_type::f16:
        case memory::data_type::s8:
        case memory::data_type::u8:
            pack_gathered_vector(vmm_src, vmm_idx, offset, jcp_.src_dt);
            break;
        default:
            assert(!"unknown src_dt");
        }
        reduce_kernel(vmm_src, vmm_dst);
    }

    void pack_gathered_vector(Vmm vmm_val, Vmm vmm_index, int offset, memory::data_type src_dt) {
        sub(rsp, vlen);
        uni_vmovdqu(ptr[rsp], vmm_index);
        size_t repeats = vlen / sizeof(float);
        for (size_t i = 0; i < repeats; i++) {
            mov(reg_tmp_64.cvt32(), ptr[rsp + i * sizeof(int)]);
            Xbyak::Address table_idx = ptr[reg_src + offset + reg_tmp_64];
            switch (src_dt) {
            case memory::data_type::f32:
            case memory::data_type::s32:
                mov(reg_tmp_64.cvt32(), table_idx);
                mov(ptr[rsp + i * sizeof(int)], reg_tmp_64.cvt32());
                break;
            case memory::data_type::bf16:
            case memory::data_type::f16:
                mov(reg_tmp_64.cvt16(), table_idx);
                mov(ptr[rsp + i * 2], reg_tmp_64.cvt16());
                break;
            case memory::data_type::s8:
            case memory::data_type::u8:
                mov(reg_tmp_64.cvt8(), table_idx);
                mov(ptr[rsp + i * sizeof(char)], reg_tmp_64.cvt8());
                break;
            default:
                assert(!"unknown src_dt");
            }
        }

        switch (src_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovups(vmm_val, ptr[rsp]);
            break;
        case memory::data_type::bf16:
            uni_vpmovzxwd(vmm_val, ptr[rsp]);
            uni_vpslld(vmm_val, vmm_val, 16);
            break;
        case memory::data_type::f16:
            vcvtph2ps(vmm_val, ptr[rsp]);
            break;
        case memory::data_type::s8:
            uni_vpmovsxbd(vmm_val, ptr[rsp]);
            break;
        case memory::data_type::u8:
            uni_vpmovzxbd(vmm_val, ptr[rsp]);
            break;
        default:
            assert(!"unknown src_dt");
        }

        if (convert_i32_to_f32(src_dt)) {
            uni_vcvtdq2ps(vmm_val, vmm_val);
        }
        add(rsp, vlen);
    }

    void reduce_kernel_tail() {
        Xbyak::Label reduce_label;
        Xbyak::Label reduce_end_label;
        Xbyak::Label reduce_batch_label;
        Xbyak::Label reduce_batch_end_label;

        int step = 1;
        cmp(reg_work_batch, 1);
        je(reduce_label, T_NEAR);

        init_reg_reduce_stride();

        L(reduce_batch_label);
        {
            cmp(reg_work_amount, step);
            jl(reduce_end_label, T_NEAR);

            // load
            load_scalar(xmm_dst, ptr[reg_dst], jcp_.dst_dt);

            // reduce
            reduce_batch_tail();

            // store
            store_scalar(ptr[reg_dst], xmm_dst, jcp_.dst_dt);

            add(reg_dst, step * jcp_.dst_data_size);
            add(reg_src, step * jcp_.src_data_size);
            sub(reg_work_amount, step);

            jmp(reduce_batch_label, T_NEAR);
        }
        L(reduce_batch_end_label);

        L(reduce_label);
        {
            cmp(reg_work_amount, step);
            jl(reduce_end_label, T_NEAR);

            // load
            load_scalar(xmm_dst, ptr[reg_dst], jcp_.dst_dt);

            // reduce
            reduce_batch_tail();

            // store
            store_scalar(ptr[reg_dst], xmm_dst, jcp_.dst_dt);

            add(reg_dst, step * jcp_.dst_data_size);
            add(reg_src, step * jcp_.src_data_size);
            sub(reg_work_amount, step);

            jmp(reduce_label, T_NEAR);
        }
        L(reduce_end_label);
    }

    void reduce_once_tail() {
        load_scalar(xmm_src, ptr[reg_src], jcp_.src_dt);
        reduce_kernel_scalar(xmm_src, xmm_dst);
        if (jcp_.reduce_mode == Algorithm::ReduceOr) {
            uni_cmpneqps(xmm_dst, xmm_dst, xmm_zero);
            uni_vandps(xmm_dst, xmm_dst, xmm_aux);
        }
    }

    void reduce_batch_tail() {
        mov(reg_src_aux, reg_src);
        mov(reg_work_batch_aux, reg_work_batch);

        Xbyak::Label reduce_batch_loop_label;
        Xbyak::Label reduce_batch_loop_end_label;
        L(reduce_batch_loop_label);
        {
            cmp(reg_work_batch_aux, 1);
            jl(reduce_batch_loop_end_label, T_NEAR);

            load_scalar(xmm_src, ptr[reg_src_aux], jcp_.src_dt);
            reduce_kernel_scalar(xmm_src, xmm_dst);
            if (jcp_.reduce_mode == Algorithm::ReduceOr) {
                uni_cmpneqps(xmm_dst, xmm_dst, xmm_zero);
                uni_vandps(xmm_dst, xmm_dst, xmm_aux);
            }

            add(reg_src_aux, reg_reduce_stride);
            sub(reg_work_batch_aux, 1);
            jmp(reduce_batch_loop_label, T_NEAR);
        }
        L(reduce_batch_loop_end_label);
    }

    void reduce_main_loop() {
        Xbyak::Label reduce_loop_label;
        Xbyak::Label reduce_loop_end_label;

        int step = vlen / sizeof(float);
        L(reduce_loop_label);
        {
            cmp(reg_work_amount, step);
            jl(reduce_loop_end_label, T_NEAR);

            load_vector(vmm_src, ptr[reg_src], jcp_.src_dt);
            reduce_kernel(vmm_src, vmm_dst);

            add(reg_src, step * jcp_.src_data_size);
            sub(reg_work_amount, step);

            jmp(reduce_loop_label, T_NEAR);
        }
        L(reduce_loop_end_label);
    }

    void reduce_kernel(Vmm vmm_src, Vmm vmm_dst) {
        switch (jcp_.reduce_mode) {
        case Algorithm::ReduceAnd:
            if (isa == cpu::x64::avx512_core) {
                vcmpps(k_mask, vmm_src, vmm_zero, _cmp_neq_uq);
                vblendmps(vmm_src | k_mask, vmm_zero, vmm_aux);
            } else {
                uni_cmpneqps(vmm_src, vmm_src, vmm_zero);
            }
            uni_vandps(vmm_dst, vmm_dst, vmm_src);
            break;
        case Algorithm::ReduceL1:
            uni_vandps(vmm_src, vmm_src, vmm_aux);
            uni_vaddps(vmm_dst, vmm_dst, vmm_src);
            break;
        case Algorithm::ReduceLogSum:
        case Algorithm::ReduceMean:
        case Algorithm::ReduceSum:
            uni_vaddps(vmm_dst, vmm_dst, vmm_src);
            break;
        case Algorithm::ReduceMax:
            // Keep the non-NaN accumulator when the input is NaN.
            uni_vmaxps(vmm_dst, vmm_src, vmm_dst);
            break;
        case Algorithm::ReduceMin:
            uni_vminps(vmm_dst, vmm_src, vmm_dst);
            break;
        case Algorithm::ReduceL2:
        case Algorithm::ReduceSumSquare:
            uni_vmulps(vmm_src, vmm_src, vmm_src);
            uni_vaddps(vmm_dst, vmm_dst, vmm_src);
            break;
        case Algorithm::ReduceLogSumExp:
            exp_injector->compute_vector_range(vmm_src.getIdx(), vmm_src.getIdx() + 1);
            uni_vaddps(vmm_dst, vmm_dst, vmm_src);
            break;
        case Algorithm::ReduceOr:
            if (isa == cpu::x64::avx512_core) {
                vcmpps(k_mask, vmm_src, vmm_zero, _cmp_neq_uq);
                vblendmps(vmm_src | k_mask, vmm_zero, vmm_aux);
            }
            uni_vorps(vmm_dst, vmm_dst, vmm_src);
            break;
        case Algorithm::ReduceProd:
            if (isFloatCompatible(jcp_.src_dt)) {
                uni_vmulps(vmm_dst, vmm_dst, vmm_src);
            } else {
                uni_vpmulld(vmm_dst, vmm_dst, vmm_src);
            }
            break;
        default:
            assert(!"unsupported reduce mode");
        }
    }

    void reduce_kernel_scalar(Xmm xmm_src, Xmm xmm_dst) {
        switch (jcp_.reduce_mode) {
        case Algorithm::ReduceAnd:
            uni_cmpneqps(xmm_src, xmm_src, xmm_zero);
            uni_vandps(xmm_dst, xmm_dst, xmm_src);
            break;
        case Algorithm::ReduceL1:
            uni_vandps(xmm_src, xmm_src, xmm_aux);
            uni_vaddps(xmm_dst, xmm_dst, xmm_src);
            break;
        case Algorithm::ReduceLogSum:
        case Algorithm::ReduceMean:
        case Algorithm::ReduceSum:
            uni_vaddps(xmm_dst, xmm_dst, xmm_src);
            break;
        case Algorithm::ReduceMax:
            uni_vmaxps(xmm_dst, xmm_src, xmm_dst);
            break;
        case Algorithm::ReduceMin:
            uni_vminps(xmm_dst, xmm_src, xmm_dst);
            break;
        case Algorithm::ReduceL2:
        case Algorithm::ReduceSumSquare:
            uni_vmulps(xmm_src, xmm_src, xmm_src);
            uni_vaddps(xmm_dst, xmm_dst, xmm_src);
            break;
        case Algorithm::ReduceLogSumExp:
            exp_injector->compute_vector_range(xmm_src.getIdx(), xmm_src.getIdx() + 1);
            uni_vaddps(xmm_dst, xmm_dst, xmm_src);
            break;
        case Algorithm::ReduceOr:
            uni_vorps(xmm_dst, xmm_dst, xmm_src);
            break;
        case Algorithm::ReduceProd:
            if (isFloatCompatible(jcp_.src_dt)) {
                uni_vmulps(xmm_dst, xmm_dst, xmm_src);
            } else {
                uni_vpmulld(xmm_dst, xmm_dst, xmm_src);
            }
            break;
        default:
            assert(!"unsupported reduce mode");
        }
    }

    void load_dst_vector() {
        load_vector(vmm_dst, ptr[reg_dst], jcp_.dst_dt);
    }

    void store_dst_vector() {
        if (jcp_.reduce_mode == Algorithm::ReduceOr && isa != cpu::x64::avx512_core) {
            uni_cmpneqps(vmm_dst, vmm_dst, vmm_zero);
            uni_vandps(vmm_dst, vmm_dst, vmm_aux);
        }
        store_vector(ptr[reg_dst], vmm_dst, jcp_.dst_dt);
    }

    void load_vector(Vmm vmm_src, const Xbyak::Address& op, memory::data_type src_dt) {
        switch (src_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovups(vmm_src, op);
            break;
        case memory::data_type::bf16:
            uni_vpmovzxwd(vmm_src, op);
            uni_vpslld(vmm_src, vmm_src, 16);
            break;
        case memory::data_type::f16:
            vcvtph2ps(vmm_src, op);
            break;
        case memory::data_type::s8:
            uni_vpmovsxbd(vmm_src, op);
            break;
        case memory::data_type::u8:
            uni_vpmovzxbd(vmm_src, op);
            break;
        default:
            assert(!"unknown src_dt");
        }

        if (convert_i32_to_f32(src_dt)) {
            uni_vcvtdq2ps(vmm_src, vmm_src);
        }
    }

    void load_scalar(Xmm xmm_src, const Xbyak::Address& op, memory::data_type src_dt) {
        switch (src_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovss(xmm_src, op);
            break;
        case memory::data_type::bf16:
            uni_vpinsrw(xmm_src, xmm_src, op, 0x0);
            uni_vpslld(xmm_src, xmm_src, 16);
            break;
        case memory::data_type::f16:
            vcvtph2ps(xmm_src, op);
            break;
        case memory::data_type::s8:
            movsx(reg_tmp_32, op);
            uni_vmovq(xmm_src, reg_tmp_64);
            break;
        case memory::data_type::u8:
            movzx(reg_tmp_32, op);
            uni_vmovq(xmm_src, reg_tmp_64);
            break;
        default:
            assert(!"unknown src_dt");
        }

        if (convert_i32_to_f32(src_dt)) {
            uni_vcvtdq2ps(xmm_src, xmm_src);
        }
    }

    void store_vector(const Xbyak::Address& op, Vmm vmm_dst, memory::data_type dst_dt) {
        auto xmm_dst = Xmm(vmm_dst.getIdx());
        auto ymm_dst = Ymm(vmm_dst.getIdx());
        if (jcp_.round_to_zero && !support_intermediate_int) {
            uni_vroundps(vmm_dst, vmm_dst, 3);  // rounding to zero
        }
        if (convert_f32_to_i32(dst_dt)) {
            uni_vcvtps2dq(vmm_dst, vmm_dst);
        }

        switch (dst_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovups(op, vmm_dst);
            break;
        case memory::data_type::bf16:
            if (isa == cpu::x64::avx512_core) {
                uni_vcvtneps2bf16->emit_code({static_cast<size_t>(vmm_dst.getIdx())},
                                             {static_cast<size_t>(ymm_dst.getIdx())});
                vmovdqu16(op, ymm_dst);
            } else {
                uni_vcvtneps2bf16->emit_code({static_cast<size_t>(vmm_dst.getIdx())},
                                             {static_cast<size_t>(xmm_dst.getIdx())});
                uni_vmovdqu(op, xmm_dst);
            }
            break;
        case memory::data_type::f16:
            vcvtps2ph(op, vmm_dst, 0x4);
            break;
        case memory::data_type::s8:
            if (isa == cpu::x64::avx512_core) {
                vpmovsdb(op, vmm_dst);
            } else {
                uni_vpackssdw(vmm_dst, vmm_dst, vmm_dst);
                vpermq(ymm_dst, ymm_dst, 0x08);
                uni_vpacksswb(vmm_dst, vmm_dst, vmm_dst);
                vmovq(op, xmm_dst);
            }
            break;
        case memory::data_type::u8:
            if (isa == cpu::x64::avx512_core) {
                vpmaxsd(vmm_dst, vmm_zero, vmm_dst);
                vpmovusdb(op, vmm_dst);
            } else {
                uni_vpackusdw(vmm_dst, vmm_dst, vmm_dst);
                vpermq(ymm_dst, ymm_dst, 0x08);
                uni_vpackuswb(vmm_dst, vmm_dst, vmm_dst);
                vmovq(op, xmm_dst);
            }
            break;
        default:
            assert(!"unknown dst_dt");
        }
    }

    void store_scalar(const Xbyak::Address& op, Xmm xmm_dst, memory::data_type dst_dt) {
        if (jcp_.round_to_zero && !support_intermediate_int) {
            uni_vroundps(xmm_dst, xmm_dst, 3);
        }
        if (convert_f32_to_i32(dst_dt)) {
            uni_vcvtps2dq(xmm_dst, xmm_dst);
        }

        switch (dst_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovss(op, xmm_dst);
            break;
        case memory::data_type::bf16:
            uni_vpsrld(xmm_dst, xmm_dst, 16);
            uni_vpextrw(op, xmm_dst, 0x0);
            break;
        case memory::data_type::f16:
            vcvtps2ph(xmm_dst, xmm_dst, 0x4);
            movq(reg_tmp_64, xmm_dst);
            mov(op, reg_tmp_16);
            break;
        case memory::data_type::s8:
            uni_vpackssdw(xmm_dst, xmm_dst, xmm_dst);
            uni_vpacksswb(xmm_dst, xmm_dst, xmm_dst);
            uni_vmovq(reg_tmp_64, xmm_dst);
            mov(op, reg_tmp_8);
            break;
        case memory::data_type::u8:
            uni_vpackusdw(xmm_dst, xmm_dst, xmm_dst);
            uni_vpackuswb(xmm_dst, xmm_dst, xmm_dst);
            uni_vmovq(reg_tmp_64, xmm_dst);
            mov(op, reg_tmp_8);
            break;
        default:
            assert(!"unknown dst_dt");
        }
    }

    void horiz_reduce_store(Vmm vmm_dst, memory::data_type dst_dt, bool load_embedded = false) {
        if (isa == cpu::x64::avx2) {
            auto ymm_dst = Xbyak::Ymm(vmm_dst.getIdx());
            vextractf128(xmm_aux1, ymm_dst, 0);
            vextractf128(xmm_aux2, ymm_dst, 1);
            horiz_ps(xmm_aux1, xmm_aux2);
            horiz_store(xmm_aux1, dst_dt, load_embedded);
        } else {
            auto zmm_dst = Xbyak::Zmm(vmm_dst.getIdx());
            vextractf32x4(xmm_aux1, zmm_dst, 0);
            vextractf32x4(xmm_aux2, zmm_dst, 1);
            horiz_ps(xmm_aux1, xmm_aux2);
            vextractf32x4(xmm_aux2, zmm_dst, 2);
            vextractf32x4(xmm_aux3, zmm_dst, 3);
            horiz_ps(xmm_aux2, xmm_aux3);
            horiz_ps(xmm_aux1, xmm_aux2);
            horiz_store(xmm_aux1, dst_dt, load_embedded);
        }
    }

    void horiz_store(Xbyak::Xmm xmm_dst, memory::data_type dst_dt, bool load_embedded) {
        uni_vmovshdup(xmm_aux3, xmm_dst);           // dst:1,2,3,4; aux3:2,2,4,4
        horiz_ps(xmm_dst, xmm_aux3);                // dst:f(1,2),f(2,2),f(3,4),f(4,4)
        uni_vmovhlps(xmm_aux3, xmm_aux3, xmm_dst);  // aux3:f(3,4),f(4,4),4,4
        horiz_ps(xmm_dst, xmm_aux3);                // dst:f(1,2,3,4),...
        if (load_embedded) {
            load_scalar(xmm_aux3, ptr[reg_dst], dst_dt);
            horiz_ps(xmm_dst, xmm_aux3);
        }
        store_scalar(ptr[reg_dst], xmm_dst, dst_dt);
    }

    void horiz_ps(const Xmm& xmm, const Xmm& op) {
        switch (jcp_.reduce_mode) {
        case Algorithm::ReduceAnd:
            uni_vandps(xmm, xmm, op);
            break;
        case Algorithm::ReduceL1:
        case Algorithm::ReduceL2:
        case Algorithm::ReduceLogSum:
        case Algorithm::ReduceMean:
        case Algorithm::ReduceSum:
        case Algorithm::ReduceSumSquare:
        case Algorithm::ReduceLogSumExp:
            uni_vaddps(xmm, xmm, op);
            break;
        case Algorithm::ReduceMax:
            uni_vmaxps(xmm, op, xmm);
            break;
        case Algorithm::ReduceMin:
            uni_vminps(xmm, op, xmm);
            break;
        case Algorithm::ReduceOr:
            uni_vorps(xmm, xmm, op);
            break;
        case Algorithm::ReduceProd:
            if (isFloatCompatible(jcp_.src_dt)) {
                uni_vmulps(xmm, xmm, op);
            } else {
                uni_vpmulld(xmm, xmm, op);
            }
            break;
        default:
            assert(!"unsupported reduce mode");
        }
    }

    bool convert_i32_to_f32(memory::data_type src_dt) {
        return !isFloatCompatible(src_dt) && !support_intermediate_int;
    }

    bool convert_f32_to_i32(memory::data_type dst_dt) {
        return !isFloatCompatible(dst_dt) && !support_intermediate_int;
    }

    void prepare_aux_table() {
        auto broadcast_int = [&](int val) {
            for (size_t d = 0; d < vlen / sizeof(float); ++d) {
                dd(val);
            }
        };

        align(64);
        L(l_table);

        broadcast_int(aux_vals.float_one);
        broadcast_int(aux_vals.float_abs);
        broadcast_int(aux_vals.float_min);
        broadcast_int(aux_vals.float_inf);
        broadcast_int(aux_vals.int32_min);
        broadcast_int(aux_vals.int32_max);
        broadcast_int(aux_vals.int32_one);
    }

    const struct aux_vals_type {
        int float_one = 0x3f800000;  // 1.0f
        int float_abs = 0x7fffffff;  // mask to make positive
        int float_min = 0xff7fffff;  // float minimum
        int float_inf = 0x7f800000;  // positive infinity
        int int32_min = 0xcf000000;  // -2^31 presented in float
        int int32_max = 0x4effffff;  // 2^31-1 presented in float
        int int32_one = 0x00000001;  // integer 1
    } aux_vals;
};

template <cpu_isa_t isa>
struct jit_uni_reduce_post_kernel_f32 : public jit_uni_reduce_post_kernel, public jit_generator_t {
    DECLARE_CPU_JIT_AUX_FUNCTIONS(jit_uni_reduce_post_kernel_f32)

    explicit jit_uni_reduce_post_kernel_f32(jit_reduce_config_params jcp, const dnnl_primitive_attr& attr)
        : jit_uni_reduce_post_kernel(jcp, attr),
          jit_generator_t(jit_name()) {}

    void create_ker() override {
        jit_generator_t::create_kernel();
        ker_ = jit_kernel_cast<decltype(ker_)>(jit_ker());
    }

    void generate() override {
        const auto& p = attr_.post_ops_;
        for (int i = 0; i < p.len(); i++) {
            auto& post_op = p.entry_[i];
            if (post_op.is_eltwise()) {
                eltwise_injectors.push_back(std::make_shared<jit_uni_eltwise_injector_t<isa>>(this,
                                                                                              post_op.eltwise.alg,
                                                                                              post_op.eltwise.alpha,
                                                                                              post_op.eltwise.beta,
                                                                                              post_op.eltwise.scale,
                                                                                              data_type::f32));
            } else if (post_op.is_depthwise()) {
                depthwise_injectors.push_back(std::make_shared<jit_uni_depthwise_injector_f32<isa>>(this, post_op));
            } else if (post_op.is_quantization()) {
                quantization_injectors.push_back(std::make_shared<jit_uni_quantization_injector_f32<isa>>(this,
                                                                                                          post_op,
                                                                                                          vmm_d_weights,
                                                                                                          vmm_d_bias,
                                                                                                          reg_d_weights,
                                                                                                          reg_d_bias));
            }
        }

        if (jcp_.reduce_mode == Algorithm::ReduceLogSum || jcp_.reduce_mode == Algorithm::ReduceLogSumExp) {
            log_injector = std::make_shared<jit_uni_eltwise_injector_t<isa>>(this,
                                                                             alg_kind::eltwise_log,
                                                                             0.F,
                                                                             0.F,
                                                                             1.F,
                                                                             data_type::f32);
        }

        uni_vcvtneps2bf16 = std::make_shared<jit_uni_vcvtneps2bf16>(this, isa);

        this->preamble();

        planar_layout = jcp_.layout == ReduceLayoutType::reduce_ncsp || jcp_.layout == ReduceLayoutType::reduce_nspc;
        post_reduce = jcp_.reduce_mode == Algorithm::ReduceL2 || jcp_.reduce_mode == Algorithm::ReduceMean ||
                      jcp_.reduce_mode == Algorithm::ReduceLogSum || jcp_.reduce_mode == Algorithm::ReduceLogSumExp;
        post_ops_fusing = attr_.post_ops_.len() != 0;
        increase_oc_off = !jcp_.fuse_broadcast && jcp_.layout != ReduceLayoutType::reduce_blocked;

        mov(reg_dst, ptr[reg_params + GET_OFF_POST(dst)]);
        mov(reg_work_amount, ptr[reg_params + GET_OFF_POST(work_amount)]);
        mov(reg_channel_size, ptr[reg_params + GET_OFF_POST(channel_size)]);
        mov(reg_divisor, ptr[reg_params + GET_OFF_POST(divisor)]);
        if (jcp_.fuse_low_precision) {
            mov(reg_src, ptr[reg_params + GET_OFF_POST(src)]);
        }
        if (!planar_layout) {
            mov(reg_reduce_c, ptr[reg_params + GET_OFF_POST(reduce_c)]);
        }
        if (post_ops_fusing) {
            mov(reg_post_ops_data, ptr[reg_params + GET_OFF_POST(post_op_data)]);
            mov(reg_oc_off, ptr[reg_params + GET_OFF_POST(oc_off)]);
        }

        if (isa == cpu::x64::avx512_core) {
            uni_vpxor(vmm_zero, vmm_zero, vmm_zero);
        }

        if (jcp_.layout == ReduceLayoutType::reduce_blocked) {
            reduce_post_main();
        } else if (jcp_.layout == ReduceLayoutType::reduce_nspc && post_ops_fusing) {
            // the tail of channel dimension should always be concerned during post ops fusing for nspc layout
            Xbyak::Label reduce_nspc_loop_label;
            Xbyak::Label reduce_nspc_loop_end_label;
            mov(reg_total_work_amount, reg_work_amount);
            L(reduce_nspc_loop_label);
            {
                cmp(reg_total_work_amount, 0);
                jle(reduce_nspc_loop_end_label, T_NEAR);

                mov(reg_oc_off, 0);
                mov(reg_work_amount, reg_channel_size);
                reduce_post_main();
                reduce_post_tail();

                sub(reg_total_work_amount, reg_channel_size);
                jmp(reduce_nspc_loop_label, T_NEAR);
            }
            L(reduce_nspc_loop_end_label);
        } else {
            reduce_post_main();
            reduce_post_tail();
        }

        this->postamble();

        uni_vcvtneps2bf16->emit_data();

        if (jcp_.reduce_mode == Algorithm::ReduceLogSum || jcp_.reduce_mode == Algorithm::ReduceLogSumExp) {
            log_injector->prepare_table();
        }

        for (auto& inj : eltwise_injectors) {
            inj->prepare_table();
        }
    }

private:
    static_assert(isa == cpu::x64::avx2 || isa == cpu::x64::avx512_core);
    using Vmm = std::conditional_t<isa == cpu::x64::avx2, Xbyak::Ymm, Xbyak::Zmm>;
    size_t vlen = cpu_isa_traits_t<isa>::vlen;
    bool planar_layout = false;
    bool post_reduce = true;
    bool post_ops_fusing = false;
    bool increase_oc_off = false;

    Xbyak::Reg64 reg_src = rbp;
    Xbyak::Reg64 reg_dst = r8;
    Xbyak::Reg64 reg_work_amount = r9;
    Xbyak::Reg64 reg_total_work_amount = r10;
    Xbyak::Reg64 reg_channel_size = r11;
    Xbyak::Reg64 reg_divisor = r12;
    Xbyak::Reg64 reg_reduce_c = r13;
    Xbyak::Reg64 reg_params = abi_param1;

    Xbyak::Reg8 reg_tmp_8 = r14b;
    Xbyak::Reg16 reg_tmp_16 = r14w;
    Xbyak::Reg32 reg_tmp_32 = r14d;
    Xbyak::Reg64 reg_tmp_64 = r14;

    Xbyak::Reg64 reg_oc_off = rax;
    Xbyak::Reg64 reg_d_weights = rbx;
    Xbyak::Reg64 reg_d_bias = rdx;
    Xbyak::Reg64 reg_post_ops_data = r15;

    Vmm vmm_aux = Vmm(0);
    Xmm xmm_aux = Xmm(0);
    Vmm vmm_dst = Vmm(1);
    Xmm xmm_dst = Xmm(1);
    Vmm vmm_zero = Vmm(2);
    Xbyak::Xmm xmm_aux1 = Xbyak::Xmm(4);
    Xbyak::Xmm xmm_aux2 = Xbyak::Xmm(5);
    Xbyak::Xmm xmm_aux3 = Xbyak::Xmm(6);

    Vmm vmm_d_weights = Vmm(7);
    Vmm vmm_d_bias = Vmm(8);

    std::shared_ptr<jit_uni_vcvtneps2bf16> uni_vcvtneps2bf16;
    std::shared_ptr<jit_uni_eltwise_injector_t<isa>> log_injector;

    std::vector<std::shared_ptr<jit_uni_eltwise_injector_t<isa>>> eltwise_injectors;
    std::vector<std::shared_ptr<jit_uni_depthwise_injector_f32<isa>>> depthwise_injectors;
    std::vector<std::shared_ptr<jit_uni_quantization_injector_f32<isa>>> quantization_injectors;

    void reduce_post_main() {
        Xbyak::Label reduce_channel_label;
        Xbyak::Label reduce_map_label;
        if (planar_layout) {
            jmp(reduce_map_label, T_NEAR);
        } else {
            cmp(reg_reduce_c, 1);
            jne(reduce_map_label, T_NEAR);
        }

        // further reduce channel block since reduce channel batch has already been reduced
        // (X1, X2, X3, X4, X5, X6, X7, X8) -> (Y1, N/A, N/A, N/A, N/A, N/A, N/A, N/A)
        // cases: [blocked layout reducing channel dimensions]
        L(reduce_channel_label);
        {
            Xbyak::Label reduce_loop_label;
            Xbyak::Label reduce_loop_end_label;

            int step = vlen / sizeof(float);
            L(reduce_loop_label);
            {
                cmp(reg_work_amount, step);
                jl(reduce_loop_end_label, T_NEAR);

                // load
                wrap_load_vector(vmm_dst, 0);

                // reduce and store
                horiz_reduce_store(vmm_dst, jcp_.dst_dt);

                add(reg_dst, step * jcp_.dst_data_size);
                if (jcp_.fuse_low_precision) {
                    add(reg_src, step * sizeof(float));
                }
                sub(reg_work_amount, step);

                jmp(reduce_loop_label, T_NEAR);
            }
            L(reduce_loop_end_label);

            if (post_reduce || post_ops_fusing) {
                mov(reg_dst, ptr[reg_params + GET_OFF_POST(dst)]);
                if (jcp_.fuse_low_precision) {
                    mov(reg_src, ptr[reg_params + GET_OFF_POST(src)]);
                }
                mov(reg_work_amount, ptr[reg_params + GET_OFF_POST(work_amount)]);
            }
        }

        // reduce map for value in dst memory
        // cases: [ReduceL2] [ReduceLogSum] [ReduceLogSumExp] [ReduceMean]
        L(reduce_map_label);
        {
            if (post_reduce) {
                if (jcp_.reduce_mode == Algorithm::ReduceMean) {
                    uni_vbroadcastss(vmm_aux, ptr[reg_divisor]);
                }

                Xbyak::Label reduce_loop_label;
                Xbyak::Label reduce_loop_end_label;

                int step = vlen / sizeof(float);
                L(reduce_loop_label);
                {
                    cmp(reg_work_amount, step);
                    jl(reduce_loop_end_label, T_NEAR);

                    wrap_load_vector(vmm_dst, 0);
                    reduce_map_kernel(vmm_dst);
                    if (post_ops_fusing) {
                        apply_post_ops(jcp_.dst_dt, jcp_.fuse_broadcast);
                    }
                    store_vector(ptr[reg_dst], vmm_dst, jcp_.dst_dt);

                    add(reg_dst, step * jcp_.dst_data_size);
                    if (jcp_.fuse_low_precision) {
                        add(reg_src, step * sizeof(float));
                    }
                    if (post_ops_fusing && increase_oc_off) {
                        add(reg_oc_off, step * sizeof(float));
                    }
                    sub(reg_work_amount, step);

                    jmp(reduce_loop_label, T_NEAR);
                }
                L(reduce_loop_end_label);
            } else {
                if (post_ops_fusing) {
                    Xbyak::Label reduce_loop_label;
                    Xbyak::Label reduce_loop_end_label;

                    int step = vlen / sizeof(float);
                    L(reduce_loop_label);
                    {
                        cmp(reg_work_amount, step);
                        jl(reduce_loop_end_label, T_NEAR);

                        wrap_load_vector(vmm_dst, 0);
                        apply_post_ops(jcp_.dst_dt, jcp_.fuse_broadcast);
                        store_vector(ptr[reg_dst], vmm_dst, jcp_.dst_dt);

                        add(reg_dst, step * jcp_.dst_data_size);
                        if (jcp_.fuse_low_precision) {
                            add(reg_src, step * sizeof(float));
                        }
                        if (post_ops_fusing && increase_oc_off) {
                            add(reg_oc_off, step * sizeof(float));
                        }
                        sub(reg_work_amount, step);

                        jmp(reduce_loop_label, T_NEAR);
                    }
                    L(reduce_loop_end_label);
                }
            }
        }
    }

    void reduce_post_tail() {
        // reduce map for tail in dst memory
        // cases: [ReduceL2] [ReduceLogSum] [ReduceLogSumExp] [ReduceMean] in planar layout
        if (post_reduce) {
            if (jcp_.reduce_mode == Algorithm::ReduceMean) {
                uni_vbroadcastss(xmm_aux, ptr[reg_divisor]);
            }

            Xbyak::Label reduce_loop_label;
            Xbyak::Label reduce_loop_end_label;

            int step = 1;
            L(reduce_loop_label);
            {
                cmp(reg_work_amount, step);
                jl(reduce_loop_end_label, T_NEAR);

                // load
                wrap_load_scalar(xmm_dst, 0);

                // reduce
                reduce_map_kernel_scalar(xmm_dst);

                // store
                if (post_ops_fusing) {
                    apply_post_ops(jcp_.dst_dt, jcp_.fuse_broadcast);
                }
                store_scalar(ptr[reg_dst], xmm_dst, jcp_.dst_dt);

                add(reg_dst, step * jcp_.dst_data_size);
                if (jcp_.fuse_low_precision) {
                    add(reg_src, step * sizeof(float));
                }
                if (post_ops_fusing && increase_oc_off) {
                    add(reg_oc_off, step * sizeof(float));
                }
                sub(reg_work_amount, step);

                jmp(reduce_loop_label, T_NEAR);
            }
            L(reduce_loop_end_label);
        } else {
            if (post_ops_fusing) {
                Xbyak::Label reduce_loop_label;
                Xbyak::Label reduce_loop_end_label;

                int step = 1;
                L(reduce_loop_label);
                {
                    cmp(reg_work_amount, step);
                    jl(reduce_loop_end_label, T_NEAR);

                    // load
                    wrap_load_scalar(xmm_dst, 0);

                    // store
                    apply_post_ops(jcp_.dst_dt, jcp_.fuse_broadcast);
                    store_scalar(ptr[reg_dst], xmm_dst, jcp_.dst_dt);

                    add(reg_dst, step * jcp_.dst_data_size);
                    if (jcp_.fuse_low_precision) {
                        add(reg_src, step * sizeof(float));
                    }
                    if (post_ops_fusing && increase_oc_off) {
                        add(reg_oc_off, step * sizeof(float));
                    }
                    sub(reg_work_amount, step);

                    jmp(reduce_loop_label, T_NEAR);
                }
                L(reduce_loop_end_label);
            }
        }
    }

    void apply_post_ops(memory::data_type dst_dt, bool is_broadcast) {
        const auto& p = attr_.post_ops_;
        int eltwise_inj_idx = 0;
        int depthwise_inj_idx = 0;
        int quantization_inj_idx = 0;
        int post_ops_data_offset = 0;
        if (jcp_.round_to_zero) {
            uni_vroundps(vmm_dst, vmm_dst, 3);  // rounding to zero
        }

        for (int i = 0; i < p.len(); i++) {
            auto& post_op = p.entry_[i];
            if (post_op.is_eltwise()) {
                eltwise_injectors[eltwise_inj_idx]->compute_vector_range(vmm_dst.getIdx(), vmm_dst.getIdx() + 1);
                eltwise_inj_idx++;
            } else if (post_op.is_depthwise()) {
                mov(reg_d_weights, ptr[reg_post_ops_data + post_ops_data_offset]);
                add(reg_d_weights, reg_oc_off);

                depthwise_injectors[depthwise_inj_idx]->compute_vector_range(vmm_dst.getIdx(),
                                                                             vmm_dst.getIdx() + 1,
                                                                             reg_d_weights,
                                                                             reg_d_weights,
                                                                             is_broadcast);

                post_ops_data_offset += depthwise_injectors[depthwise_inj_idx]->memoryStep();
                depthwise_inj_idx++;
            } else if (post_op.is_quantization()) {
                bool do_dequantization = post_op.quantization.alg == alg_kind::quantization_quantize_dequantize;
                bool do_rounding = do_dequantization || isFloatCompatible(dst_dt) || i != p.len() - 1;

                int s_idx = vmm_dst.getIdx();

                quantization_injectors[quantization_inj_idx]->init_crop_ptrs(reg_post_ops_data + post_ops_data_offset,
                                                                             reg_oc_off);
                quantization_injectors[quantization_inj_idx]->compute_crop(s_idx, s_idx + 1, 0, 0, is_broadcast);

                quantization_injectors[quantization_inj_idx]->init_input_scale_shift_ptrs(
                    reg_post_ops_data + post_ops_data_offset,
                    reg_oc_off);
                quantization_injectors[quantization_inj_idx]
                    ->compute_input_scale_shift(s_idx, s_idx + 1, 0, do_rounding, 0, is_broadcast);

                if (do_dequantization) {
                    quantization_injectors[quantization_inj_idx]->init_output_scale_shift_ptrs(
                        reg_post_ops_data + post_ops_data_offset,
                        reg_oc_off);
                    quantization_injectors[quantization_inj_idx]->compute_output_scale_shift(s_idx,
                                                                                             s_idx + 1,
                                                                                             0,
                                                                                             0,
                                                                                             is_broadcast);
                }

                post_ops_data_offset += quantization_injectors[quantization_inj_idx]->memoryStep();
                quantization_inj_idx++;
            }
        }
    }

    void reduce_map_kernel(Vmm vmm_dst) {
        if (jcp_.reduce_mode == Algorithm::ReduceMean) {
            uni_vdivps(vmm_dst, vmm_dst, vmm_aux);
        } else if (jcp_.reduce_mode == Algorithm::ReduceL2) {
            uni_vsqrtps(vmm_dst, vmm_dst);
        } else if (jcp_.reduce_mode == Algorithm::ReduceLogSum || jcp_.reduce_mode == Algorithm::ReduceLogSumExp) {
            log_injector->compute_vector_range(vmm_dst.getIdx(), vmm_dst.getIdx() + 1);
        }
    }

    void reduce_map_kernel_scalar(Xmm xmm_dst) {
        if (jcp_.reduce_mode == Algorithm::ReduceMean) {
            uni_vdivps(xmm_dst, xmm_dst, xmm_aux);
        } else if (jcp_.reduce_mode == Algorithm::ReduceL2) {
            uni_vsqrtps(xmm_dst, xmm_dst);
        } else if (jcp_.reduce_mode == Algorithm::ReduceLogSum || jcp_.reduce_mode == Algorithm::ReduceLogSumExp) {
            log_injector->compute_vector_range(xmm_dst.getIdx(), xmm_dst.getIdx() + 1);
        }
    }

    void wrap_load_vector(Vmm vmm_val, size_t offset) {
        if (jcp_.fuse_low_precision) {
            load_vector(vmm_val, ptr[reg_src + offset * sizeof(float)], memory::data_type::f32);
        } else {
            load_vector(vmm_val, ptr[reg_dst + offset * jcp_.dst_data_size], jcp_.dst_dt);
        }
    }

    void wrap_load_scalar(Xmm xmm_val, size_t offset) {
        if (jcp_.fuse_low_precision) {
            load_scalar(xmm_val, ptr[reg_src + offset * sizeof(float)], memory::data_type::f32);
        } else {
            load_scalar(xmm_val, ptr[reg_dst + offset * jcp_.dst_data_size], jcp_.dst_dt);
        }
    }

    void load_vector(Vmm vmm_src, const Xbyak::Address& op, memory::data_type src_dt) {
        switch (src_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovups(vmm_src, op);
            break;
        case memory::data_type::bf16:
            uni_vpmovzxwd(vmm_src, op);
            uni_vpslld(vmm_src, vmm_src, 16);
            break;
        case memory::data_type::f16:
            vcvtph2ps(vmm_src, op);
            break;
        case memory::data_type::s8:
            uni_vpmovsxbd(vmm_src, op);
            break;
        case memory::data_type::u8:
            uni_vpmovzxbd(vmm_src, op);
            break;
        default:
            assert(!"unknown src_dt");
        }

        if (!isFloatCompatible(src_dt)) {
            uni_vcvtdq2ps(vmm_src, vmm_src);
        }
    }

    void load_scalar(Xmm xmm_src, const Xbyak::Address& op, memory::data_type src_dt) {
        switch (src_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovss(xmm_src, op);
            break;
        case memory::data_type::bf16:
            uni_vpinsrw(xmm_src, xmm_src, op, 0x0);
            uni_vpslld(xmm_src, xmm_src, 16);
            break;
        case memory::data_type::f16:
            vcvtph2ps(xmm_src, op);
            break;
        case memory::data_type::s8:
            movsx(reg_tmp_32, op);
            uni_vmovq(xmm_src, reg_tmp_64);
            break;
        case memory::data_type::u8:
            movzx(reg_tmp_32, op);
            uni_vmovq(xmm_src, reg_tmp_64);
            break;
        default:
            assert(!"unknown src_dt");
        }

        if (!isFloatCompatible(src_dt)) {
            uni_vcvtdq2ps(xmm_src, xmm_src);
        }
    }

    void store_vector(const Xbyak::Address& op, Vmm vmm_dst, memory::data_type dst_dt) {
        auto xmm_dst = Xmm(vmm_dst.getIdx());
        auto ymm_dst = Ymm(vmm_dst.getIdx());
        // If there is post ops fusing, necessary rounding has ready been done, no need to do it again.
        if (!post_ops_fusing && jcp_.round_to_zero) {
            uni_vroundps(vmm_dst, vmm_dst, 3);
        }
        if (!isFloatCompatible(dst_dt)) {
            uni_vcvtps2dq(vmm_dst, vmm_dst);
        }

        switch (dst_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovups(op, vmm_dst);
            break;
        case memory::data_type::bf16:
            if (isa == cpu::x64::avx512_core) {
                uni_vcvtneps2bf16->emit_code({static_cast<size_t>(vmm_dst.getIdx())},
                                             {static_cast<size_t>(ymm_dst.getIdx())});
                vmovdqu16(op, ymm_dst);
            } else {
                uni_vcvtneps2bf16->emit_code({static_cast<size_t>(vmm_dst.getIdx())},
                                             {static_cast<size_t>(xmm_dst.getIdx())});
                uni_vmovdqu(op, xmm_dst);
            }
            break;
        case memory::data_type::f16:
            vcvtps2ph(op, vmm_dst, 0x4);
            break;
        case memory::data_type::s8:
            if (isa == cpu::x64::avx512_core) {
                vpmovsdb(op, vmm_dst);
            } else {
                uni_vpackssdw(vmm_dst, vmm_dst, vmm_dst);
                vpermq(ymm_dst, ymm_dst, 0x08);
                uni_vpacksswb(vmm_dst, vmm_dst, vmm_dst);
                vmovq(op, xmm_dst);
            }
            break;
        case memory::data_type::u8:
            if (isa == cpu::x64::avx512_core) {
                vpmaxsd(vmm_dst, vmm_zero, vmm_dst);
                vpmovusdb(op, vmm_dst);
            } else {
                uni_vpackusdw(vmm_dst, vmm_dst, vmm_dst);
                vpermq(ymm_dst, ymm_dst, 0x08);
                uni_vpackuswb(vmm_dst, vmm_dst, vmm_dst);
                vmovq(op, xmm_dst);
            }
            break;
        default:
            assert(!"unknown dst_dt");
        }
    }

    void store_scalar(const Xbyak::Address& op, Xmm xmm_dst, memory::data_type dst_dt) {
        if (!post_ops_fusing && jcp_.round_to_zero) {
            uni_vroundps(xmm_dst, xmm_dst, 3);
        }
        if (!isFloatCompatible(dst_dt)) {
            uni_vcvtps2dq(xmm_dst, xmm_dst);
        }

        switch (dst_dt) {
        case memory::data_type::f32:
        case memory::data_type::s32:
            uni_vmovss(op, xmm_dst);
            break;
        case memory::data_type::bf16:
            uni_vpsrld(xmm_dst, xmm_dst, 16);
            uni_vpextrw(op, xmm_dst, 0x0);
            break;
        case memory::data_type::f16:
            vcvtps2ph(xmm_dst, xmm_dst, 0x4);
            movq(reg_tmp_64, xmm_dst);
            mov(op, reg_tmp_16);
            break;
        case memory::data_type::s8:
            uni_vpackssdw(xmm_dst, xmm_dst, xmm_dst);
            uni_vpacksswb(xmm_dst, xmm_dst, xmm_dst);
            uni_vmovq(reg_tmp_64, xmm_dst);
            mov(op, reg_tmp_8);
            break;
        case memory::data_type::u8:
            uni_vpackusdw(xmm_dst, xmm_dst, xmm_dst);
            uni_vpackuswb(xmm_dst, xmm_dst, xmm_dst);
            uni_vmovq(reg_tmp_64, xmm_dst);
            mov(op, reg_tmp_8);
            break;
        default:
            assert(!"unknown dst_dt");
        }
    }

    void horiz_reduce_store(Vmm vmm_dst, memory::data_type dst_dt, bool load_embedded = false) {
        if (isa == cpu::x64::avx2) {
            auto ymm_dst = Xbyak::Ymm(vmm_dst.getIdx());
            vextractf128(xmm_aux1, ymm_dst, 0);
            vextractf128(xmm_aux2, ymm_dst, 1);
            horiz_ps(xmm_aux1, xmm_aux2);
            horiz_store(xmm_aux1, dst_dt, load_embedded);
        } else {
            auto zmm_dst = Xbyak::Zmm(vmm_dst.getIdx());
            vextractf32x4(xmm_aux1, zmm_dst, 0);
            vextractf32x4(xmm_aux2, zmm_dst, 1);
            horiz_ps(xmm_aux1, xmm_aux2);
            vextractf32x4(xmm_aux2, zmm_dst, 2);
            vextractf32x4(xmm_aux3, zmm_dst, 3);
            horiz_ps(xmm_aux2, xmm_aux3);
            horiz_ps(xmm_aux1, xmm_aux2);
            horiz_store(xmm_aux1, dst_dt, load_embedded);
        }
    }

    void horiz_store(Xbyak::Xmm xmm_dst, memory::data_type dst_dt, bool load_embedded) {
        uni_vmovshdup(xmm_aux3, xmm_dst);           // dst:1,2,3,4; aux3:2,2,4,4
        horiz_ps(xmm_dst, xmm_aux3);                // dst:f(1,2),f(2,2),f(3,4),f(4,4)
        uni_vmovhlps(xmm_aux3, xmm_aux3, xmm_dst);  // aux3:f(3,4),f(4,4),4,4
        horiz_ps(xmm_dst, xmm_aux3);                // dst:f(1,2,3,4),...
        if (jcp_.fuse_low_precision && (post_reduce || post_ops_fusing)) {
            if (load_embedded) {
                load_scalar(xmm_aux3, ptr[reg_src], memory::data_type::f32);
                horiz_ps(xmm_dst, xmm_aux3);
            }
            store_scalar(ptr[reg_src], xmm_dst, memory::data_type::f32);
        } else {
            if (load_embedded) {
                load_scalar(xmm_aux3, ptr[reg_dst], dst_dt);
                horiz_ps(xmm_dst, xmm_aux3);
            }
            store_scalar(ptr[reg_dst], xmm_dst, dst_dt);
        }
    }

    void horiz_ps(const Xmm& xmm, const Xmm& op) {
        switch (jcp_.reduce_mode) {
        case Algorithm::ReduceAnd:
            uni_vandps(xmm, xmm, op);
            break;
        case Algorithm::ReduceL1:
        case Algorithm::ReduceL2:
        case Algorithm::ReduceLogSum:
        case Algorithm::ReduceMean:
        case Algorithm::ReduceSum:
        case Algorithm::ReduceSumSquare:
        case Algorithm::ReduceLogSumExp:
            uni_vaddps(xmm, xmm, op);
            break;
        case Algorithm::ReduceMax:
            uni_vmaxps(xmm, op, xmm);
            break;
        case Algorithm::ReduceMin:
            uni_vminps(xmm, op, xmm);
            break;
        case Algorithm::ReduceOr:
            uni_vorps(xmm, xmm, op);
            break;
        case Algorithm::ReduceProd:
            uni_vmulps(xmm, xmm, op);
            break;
        default:
            assert(!"unsupported reduce mode");
        }
    }
};

#endif  // OPENVINO_ARCH_X86_64

const std::map<const ov::DiscreteTypeInfo, std::function<void(const std::shared_ptr<ov::Node>& op, Reduce& node)>>&
Reduce::getInitializers() {
    static const std::map<const ov::DiscreteTypeInfo, std::function<void(const std::shared_ptr<ov::Node>&, Reduce&)>>
        initializers = {{ov::op::v4::ReduceL1::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceL1;
                         }},
                        {ov::op::v4::ReduceL2::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceL2;
                         }},
                        {ov::op::v1::ReduceLogicalAnd::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceAnd;
                         }},
                        {ov::op::v1::ReduceLogicalOr::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceOr;
                         }},
                        {ov::op::v1::ReduceMax::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceMax;
                         }},
                        {ov::op::v1::ReduceMean::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceMean;
                         }},
                        {ov::op::v1::ReduceMin::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceMin;
                         }},
                        {ov::op::v1::ReduceProd::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceProd;
                         }},
                        {ov::op::v1::ReduceSum::get_type_info_static(),
                         []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Reduce& node) {
                             node.algorithm = Algorithm::ReduceSum;
                         }}};
    return initializers;
}

bool Reduce::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        if (ov::as_type_ptr<const ov::op::util::ArithmeticReductionKeepDims>(op) == nullptr &&
            ov::as_type_ptr<const ov::op::util::LogicalReductionKeepDims>(op) == nullptr) {
            errorMessage = "Reduce node with name " + op->get_friendly_name() +
                           " is not derived from ArithmeticReductionKeepDims or LogicalReductionKeepDims";
            return false;
        }
        if (const auto reduce = ov::as_type_ptr<const ov::op::util::ArithmeticReductionKeepDims>(op)) {
            auto reduceConst =
                ov::as_type_ptr<const ov::op::v0::Constant>(reduce->get_input_node_shared_ptr(REDUCE_INDEXES));
            if (!reduceConst) {
                errorMessage = "Second tensor is not constant";
                return false;
            }
        }
        if (const auto reduce = ov::as_type_ptr<const ov::op::util::LogicalReductionKeepDims>(op)) {
            auto reduceConst =
                ov::as_type_ptr<const ov::op::v0::Constant>(reduce->get_input_node_shared_ptr(REDUCE_INDEXES));
            if (!reduceConst) {
                errorMessage = "Second tensor is not constant";
                return false;
            }
        }
        if (getInitializers().find(op->get_type_info()) == getInitializers().end()) {
            errorMessage = "Doesn't support Reduce algorithm: " + std::string(op->get_type_info().name);
            return false;
        }
        if (ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(REDUCE_INDEXES)) == nullptr) {
            errorMessage = "Only const 'reduce_indexes' input is supported";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

Reduce::Reduce(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;
    if (isSupportedOperation(op, errorMessage)) {
        getInitializers().at(op->get_type_info())(op, *this);
        if (const auto reduce = ov::as_type_ptr<ov::op::util::ArithmeticReductionKeepDims>(op)) {
            keep_dims = reduce->get_keep_dims();
            auto reduceConst =
                ov::as_type_ptr<const ov::op::v0::Constant>(reduce->get_input_node_shared_ptr(REDUCE_INDEXES));
            CPU_NODE_ASSERT(reduceConst, "second tensor is not constant!");
            raw_axes = reduceConst->cast_vector<int>();
        } else if (const auto reduce = ov::as_type_ptr<ov::op::util::LogicalReductionKeepDims>(op)) {
            keep_dims = reduce->get_keep_dims();
            auto reduceConst =
                ov::as_type_ptr<const ov::op::v0::Constant>(reduce->get_input_node_shared_ptr(REDUCE_INDEXES));
            CPU_NODE_ASSERT(reduceConst, "second tensor is not constant!");
            raw_axes = reduceConst->cast_vector<int>();
        }
        set_use_aux_kernel = false;
        fuse_low_precision = false;
        round_to_zero = false;
        vec_reduceDH_prc.clear();
        vec_reduceCDW_prc.clear();
        setJITBeyond5D();
    } else {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
}

void Reduce::getSupportedDescriptors() {
    CPU_NODE_ASSERT(getParentEdges().size() == 2, "gets incorrect number of input edges!");
    CPU_NODE_ASSERT(!getChildEdges().empty(), "gets incorrect number of output edges!");

    CPU_NODE_ASSERT(getInputShapeAtPort(REDUCE_INDEXES).getRank() == 1,
                    "gets incorrect index vector dimension! Index vector should be 1 dimension.");

    if (keep_dims) {
        CPU_NODE_ASSERT(getInputShapeAtPort(REDUCE_DATA).getRank() == getOutputShapeAtPort(0).getRank(),
                        "gets incorrect number of input/output dimensions!");
    } else {
        // In fact, after the Reduce operation, the shape must be a scalar if the previous one was 1d.
        // But for now, 0d tensor (scalar) is emulated as 1d tensor. Skip checking in such cases.
        bool is_emulated_0d_as_1d =
            getInputShapeAtPort(REDUCE_DATA).getRank() == 1 && getOutputShapeAtPort(0).getRank() == 1;
        const bool rank_condition = getInputShapeAtPort(REDUCE_DATA).getRank() <= getOutputShapeAtPort(0).getRank();
        const bool invalid_config = rank_condition && !is_emulated_0d_as_1d && !raw_axes.empty();
        CPU_NODE_ASSERT(!invalid_config, "gets incorrect number of input/output dimensions!");
    }
}

void Reduce::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    input_prec = getOriginalInputPrecisionAtPort(REDUCE_DATA);
    output_prec = getOriginalOutputPrecisionAtPort(0);

    // oneDNN has no i64 data type: i64 is handled by the exact reference path only (see reduce_ref_i64)
    const bool is_i64 = any_of(ov::element::i64, input_prec, output_prec);
    if (!is_i64 && !isFloatCompatible(DnnlExtensionUtils::ElementTypeToDataType(input_prec)) &&
        !isFloatCompatible(DnnlExtensionUtils::ElementTypeToDataType(output_prec))) {
        round_to_zero = true;
    }

    jit_mode = canApplyJIT(input_prec, output_prec);

    auto is_precision_sensitive_reduce = [](const Algorithm& algorithm) {
        return algorithm != Algorithm::ReduceAnd && algorithm != Algorithm::ReduceOr &&
               algorithm != Algorithm::ReduceMin && algorithm != Algorithm::ReduceMax;
    };

    if (jit_mode) {
        // Since in jit mode we use the output memory as an intermediate accumulator for certain reduce modes, we can't
        // use BF16/FP16 output precision due to the possible accuracy loss. Therefore, for such mods, we will change
        // the output precision to FP32.
        if (ov::element::bf16 == output_prec) {
            if (!ov::with_cpu_x86_avx512_core() || is_precision_sensitive_reduce(algorithm)) {
                output_prec = ov::element::f32;
            }
        } else if (ov::element::f16 == output_prec) {
            if (!ov::with_cpu_x86_avx2() || is_precision_sensitive_reduce(algorithm)) {
                output_prec = ov::element::f32;
            }
        }

        if (!fusedWith.empty()) {
            // In jit mode we use the output memory as an intermediate accumulator for certain reduce modes.
            // If the post ops node has a lower precision for such modes, working buffer with original precision is
            // needed, in order to avoid accuracy loss.
            auto fused_prec = fusedWith[fusedWith.size() - 1]->getOriginalOutputPrecisionAtPort(0);
            if (output_prec == ov::element::f32 && fused_prec != ov::element::f32) {
                if (algorithm != Algorithm::ReduceAnd && algorithm != Algorithm::ReduceOr &&
                    algorithm != Algorithm::ReduceMin && algorithm != Algorithm::ReduceMax) {
                    fuse_low_precision = true;
                }
            }
            output_prec = fused_prec;
        }
    }

    intermediate_prec = fuse_low_precision ? ov::element::f32 : output_prec;
    precision_change = input_prec != intermediate_prec;
    support_split = algorithm != Algorithm::ReduceL2 && algorithm != Algorithm::ReduceLogSumExp &&
                    algorithm != Algorithm::ReduceSumSquare;

    src_data_size = input_prec.size();
    dst_data_size = output_prec.size();
    intermediate_data_size = intermediate_prec.size();

    NodeConfig config;
    config.inConfs.resize(2);
    config.outConfs.resize(1);
    config.inConfs[REDUCE_DATA].constant(false);
    config.inConfs[REDUCE_INDEXES].constant(false);
    config.outConfs[0].constant(false);
    config.inConfs[REDUCE_DATA].inPlace(-1);
    config.inConfs[REDUCE_INDEXES].inPlace(-1);
    config.outConfs[0].inPlace(-1);

    const auto& creatorsMap = BlockedDescCreator::getCommonCreators();

    auto pushDesc = [&](LayoutType inFormat,
                        LayoutType outFormat,
                        ov::element::Type inPrecision,
                        ov::element::Type outPrecision,
                        impl_desc_type impl_type,
                        bool useAclExecutor = false) -> bool {
        config.inConfs[REDUCE_DATA].setMemDesc(
            creatorsMap.at(inFormat)->createSharedDesc(inPrecision, getInputShapeAtPort(REDUCE_DATA)));
        config.inConfs[REDUCE_INDEXES].setMemDesc(
            creatorsMap.at(LayoutType::ncsp)->createSharedDesc(ov::element::i32, getInputShapeAtPort(REDUCE_INDEXES)));
        config.outConfs[0].setMemDesc(
            creatorsMap.at(outFormat)->createSharedDesc(outPrecision, getOutputShapeAtPort(0)));

        if (useAclExecutor) {
#if defined(OV_CPU_WITH_ACL)
            std::vector<MemoryDescPtr> srcMemoryDescs;
            srcMemoryDescs.reserve(config.inConfs.size());
            for (const auto& inConf : config.inConfs) {
                srcMemoryDescs.push_back(inConf.getMemDesc());
            }
            std::vector<MemoryDescPtr> dstMemoryDescs;
            dstMemoryDescs.reserve(config.outConfs.size());
            for (const auto& outConf : config.outConfs) {
                dstMemoryDescs.push_back(outConf.getMemDesc());
            }

            auto factory =
                std::make_shared<ReduceExecutorFactory>(reduceAttrs,
                                                        srcMemoryDescs,
                                                        dstMemoryDescs,
                                                        std::make_shared<ExecutorContext>(context, getImplPriority()));
            if (!factory->isEmpty()) {
                supportedPrimitiveDescriptors.emplace_back(config, impl_type, factory);
                return true;
            }
#endif
            return false;
        }
        supportedPrimitiveDescriptors.emplace_back(config, impl_type);
        return true;
    };

#if defined(OV_CPU_WITH_ACL)
    // acl doesn't support empty input
    if (!isDynamicNode() && shape_size(getInputShapeAtPort(REDUCE_DATA).getStaticDims()) == 0) {
        canUseAclExecutor = false;
    } else {
        reduceAttrs.operation = algorithm;
        reduceAttrs.keepDims = keep_dims;
        reduceAttrs.axes = raw_axes;
        for (auto& axis : reduceAttrs.axes) {
            if (axis < 0) {
                axis += static_cast<int>(getInputShapeAtPort(REDUCE_DATA).getRank());
            }
        }
        for (const auto layout : {LayoutType::nspc, LayoutType::ncsp}) {
            if (pushDesc(layout, layout, input_prec, output_prec, impl_desc_type::acl, true)) {
                continue;
            }
            // No executor reduces this f16 layout with f32 accumulation (the reduced axes are not adjacent in memory,
            // or the target has no such executor), and the ACL f16 kernels accumulate in f16: the layout runs on f32
            // tensors, behind a Reorder that converts the precision.
            if (input_prec == ov::element::f16 && is_precision_sensitive_reduce(algorithm)) {
                pushDesc(layout, layout, ov::element::f32, ov::element::f32, impl_desc_type::acl, true);
            }
        }
        canUseAclExecutor = !supportedPrimitiveDescriptors.empty();
    }

    if (canUseAclExecutor) {
        return;
    }
#endif

    if (jit_mode) {
        impl_desc_type impl_type = impl_desc_type::jit_avx2;
        if (ov::with_cpu_x86_avx512_core()) {
            impl_type = impl_desc_type::jit_avx512;
        }

        pushDesc(LayoutType::ncsp, LayoutType::ncsp, input_prec, output_prec, impl_type);
        if ((getInputShapeAtPort(REDUCE_DATA).getRank() == 4 || getInputShapeAtPort(REDUCE_DATA).getRank() == 5) &&
            getInputShapeAtPort(REDUCE_DATA).getMinDims()[1] > 1) {
            if (keep_dims) {
                if (ov::with_cpu_x86_avx512_core()) {
                    pushDesc(LayoutType::nspc, LayoutType::nspc, input_prec, output_prec, impl_type);
                    pushDesc(LayoutType::nCsp16c, LayoutType::nCsp16c, input_prec, output_prec, impl_type);
                } else if (ov::with_cpu_x86_avx2()) {
                    pushDesc(LayoutType::nspc, LayoutType::nspc, input_prec, output_prec, impl_type);
                    pushDesc(LayoutType::nCsp8c, LayoutType::nCsp8c, input_prec, output_prec, impl_type);
                }
            } else {
                if (ov::with_cpu_x86_avx512_core()) {
                    pushDesc(LayoutType::nspc, LayoutType::ncsp, input_prec, output_prec, impl_type);
                    pushDesc(LayoutType::nCsp16c, LayoutType::ncsp, input_prec, output_prec, impl_type);
                } else if (ov::with_cpu_x86_avx2()) {
                    pushDesc(LayoutType::nspc, LayoutType::ncsp, input_prec, output_prec, impl_type);
                    pushDesc(LayoutType::nCsp8c, LayoutType::ncsp, input_prec, output_prec, impl_type);
                }
            }
        }
    } else if (input_prec == ov::element::i64 && output_prec == ov::element::i64 &&
               any_of(algorithm,
                      Algorithm::ReduceProd,
                      Algorithm::ReduceSum,
                      Algorithm::ReduceMax,
                      Algorithm::ReduceMin)) {
        // exact integer reduction without lowering to i32 / f32 (keeps e.g. integer products beyond the i32 range)
        pushDesc(LayoutType::ncsp, LayoutType::ncsp, ov::element::i64, ov::element::i64, impl_desc_type::ref);
    } else {
        // The reference implementation is registered in f32 only: the precisions and data sizes follow, so that the
        // initial values written by init_dst_data() (e.g. the lowest value for ReduceMax, 1 for ReduceProd) are f32,
        // not the original precision (an empty i32 or f16 input would otherwise get i32 or f16 bit patterns in its f32
        // output).
        input_prec = ov::element::f32;
        output_prec = ov::element::f32;
        src_data_size = input_prec.size();
        dst_data_size = output_prec.size();
        pushDesc(LayoutType::ncsp, LayoutType::ncsp, ov::element::f32, ov::element::f32, impl_desc_type::ref);
        if (fusedWith.empty() &&
            (getInputShapeAtPort(REDUCE_DATA).getRank() == 4 || getInputShapeAtPort(REDUCE_DATA).getRank() == 5)) {
            // Reference reduction maps logical elements to physical offsets on both sides.
            for (const auto format : {LayoutType::nspc, LayoutType::nCsp8c, LayoutType::nCsp16c}) {
                pushDesc(format,
                         keep_dims ? format : LayoutType::ncsp,
                         ov::element::f32,
                         ov::element::f32,
                         impl_desc_type::ref);
            }
        }
    }
}

#if defined(OV_CPU_WITH_ACL)
void Reduce::selectOptimalPrimitiveDescriptor() {
    // When no executor descriptor matches the parent layout and precision, e.g. f16 Sum/Mean/Prod that run on f32
    // descriptors when their axes are not adjacent in memory (see initSupportedPrimitiveDescriptors), all descriptors
    // tie in the generic selection and the first (nspc) one wins. Keep the planar or channels-last layout of the parent
    // instead, so that the inserted Reorder only converts the precision.
    const auto& parentEdge = getParentEdgeAt(REDUCE_DATA);
    const auto* parentPD = parentEdge->getParent()->getSelectedPrimitiveDescriptor();
    if (canUseAclExecutor && parentPD != nullptr && !parentPD->getConfig().outConfs.empty()) {
        auto inNum = parentEdge->getInputNum();
        if (inNum < 0 || inNum >= static_cast<int>(parentPD->getConfig().outConfs.size())) {
            inNum = 0;
        }
        const auto& parentDesc = parentPD->getConfig().outConfs[inNum].getMemDesc();
        const auto& descs = getSupportedPrimitiveDescriptors();
        if (std::none_of(descs.begin(), descs.end(), [&](const NodeDesc& desc) {
                return desc.getConfig().inConfs[REDUCE_DATA].getMemDesc()->isCompatible(*parentDesc);
            })) {
            for (size_t i = 0; i < descs.size(); i++) {
                const auto& desc = descs[i].getConfig().inConfs[REDUCE_DATA].getMemDesc();
                for (const auto layout : {LayoutType::nspc, LayoutType::ncsp}) {
                    if (parentDesc->hasLayoutType(layout) && desc->hasLayoutType(layout)) {
                        selectPrimitiveDescriptorByIndex(static_cast<int>(i));
                        return;
                    }
                }
            }
        }
    }
    Node::selectOptimalPrimitiveDescriptor();
}
#endif

bool Reduce::neverExecute() const {
    return getSelectedPrimitiveDescriptor()->hasZeroOutputDimsAtPort(0);
}

bool Reduce::isExecutable() const {
    return !isOutputTensorAtPortEmpty(0);
}

void Reduce::prepareParams() {
    auto srcMemPtr = getSrcMemoryAtPort(REDUCE_DATA);
    auto dstMemPtr = getDstMemoryAtPort(0);
    const auto& src_shape = srcMemPtr->getStaticDims();
    dst_size = dstMemPtr->getSize();
    empty_input = shape_size(src_shape) == 0;
#if defined(OV_CPU_WITH_ACL)
    if (canUseAclExecutor) {
        std::vector<MemoryDescPtr> srcMemoryDescs;
        for (size_t i = 0; i < getParentEdges().size(); i++) {
            srcMemoryDescs.push_back(getSrcMemoryAtPort(i)->getDescPtr());
        }
        std::vector<MemoryDescPtr> dstMemoryDescs;
        dstMemoryDescs.push_back(getDstMemoryAtPort(0)->getDescPtr());

        auto* selectedPD = getSelectedPrimitiveDescriptor();
        if (!empty_input) {
            aclExecPtr = selectedPD->getExecutorFactoryAs<ReduceExecutorFactory>()->makeExecutor(reduceAttrs,
                                                                                                 srcMemoryDescs,
                                                                                                 dstMemoryDescs,
                                                                                                 {});
            selectedPD->setImplementationType(aclExecPtr->getImplType());
        } else {
            selectedPD->setImplementationType(acl);
        }
        return;
    }
#endif

    src_dims = getParentEdgeAt(REDUCE_DATA)->getMemory().getDesc().getShape().getDims();
    std::vector<int> reduce_axes;
    if (jit_mode && jit_beyond_5D) {
        reduce_axes = update_src_dims();
    } else {
        reduce_axes = raw_axes;
    }

    const VectorDims& dst_dims = dstMemPtr->getDesc().getShape().getDims();
    calc_process_dst_dims(reduce_axes, dst_dims);
    if (jit_mode) {
        set_reduce_dim_flags();
    }

    apply_post_kernel = true;
    apply_division = false;

    auto builder = [&]([[maybe_unused]] const ReduceKey& key) -> std::shared_ptr<jit_uni_reduce_post_kernel> {
        std::shared_ptr<jit_uni_reduce_post_kernel> post_kernel;
#if defined(OPENVINO_ARCH_X86_64)
        if (ov::with_cpu_x86_avx512_core()) {
            post_kernel = std::make_shared<jit_uni_reduce_post_kernel_f32<cpu::x64::avx512_core>>(key.jcp, *attr.get());
        } else if (ov::with_cpu_x86_avx2()) {
            post_kernel = std::make_shared<jit_uni_reduce_post_kernel_f32<cpu::x64::avx2>>(key.jcp, *attr.get());
        }
#endif  // OPENVINO_ARCH_X86_64
        if (post_kernel) {
            post_kernel->create_ker();
        }

        return post_kernel;
    };

    if (jit_mode && ov::with_cpu_x86_avx2() && compile_post_kernel) {
        setPostOps(attr, dst_dims, true);

        auto reduce_post_jcp = jcp;
        reduce_post_jcp.src_dt =
            fuse_low_precision ? DnnlExtensionUtils::ElementTypeToDataType(intermediate_prec) : jcp.src_dt;
        reduce_post_jcp.src_data_size = DnnlExtensionUtils::sizeOfDataType(reduce_post_jcp.src_dt);
        ReduceKey key = {reduce_post_jcp, attr.get_post_ops()};
        auto cache = context->getParamsCache();
        auto result = cache->getOrCreate(key, builder);
        CPU_NODE_ASSERT(result.first, "has not found jit_uni_reduce_post_kernel_f32.");

        reduce_post_kernel = result.first;
        jit_mode = jit_mode && reduce_post_kernel;

        if (!isDynamicNode()) {
            compile_post_kernel = false;
        }
    }
}

void Reduce::createPrimitive() {
    if (!isExecutable()) {
        return;
    }
    auto dstMemPtr = getDstMemoryAtPort(0);
    auto srcMemPtr = getSrcMemoryAtPort(REDUCE_DATA);
    CPU_NODE_ASSERT(dstMemPtr, "has null destination memory.");
    CPU_NODE_ASSERT(srcMemPtr, "has null input memory.");
    CPU_NODE_ASSERT(getSelectedPrimitiveDescriptor() != nullptr, "has nullable preferable primitive descriptor");

#if defined(OV_CPU_WITH_ACL)
    if (canUseAclExecutor) {
        // The executor descriptors are f16 or f32 depending on the layout (see initSupportedPrimitiveDescriptors):
        // follow the selected one, so that init_dst_data() writes an empty input's output in the right precision.
        const auto& selectedConfig = getSelectedPrimitiveDescriptor()->getConfig();
        input_prec = selectedConfig.inConfs[REDUCE_DATA].getMemDesc()->getPrecision();
        output_prec = selectedConfig.outConfs[0].getMemDesc()->getPrecision();
        src_data_size = input_prec.size();
        dst_data_size = output_prec.size();
    }
#endif

    if (srcMemPtr->getDesc().hasLayoutType(LayoutType::ncsp)) {
        layout = ReduceLayoutType::reduce_ncsp;
    } else if (srcMemPtr->getDesc().hasLayoutType(LayoutType::nspc)) {
        layout = ReduceLayoutType::reduce_nspc;
    } else {
        layout = ReduceLayoutType::reduce_blocked;
    }

    // hybrid layout: nspc/blocked layout for input and ncsp for output
    // !keep_dims is needed to avoid hybrid layout for cases eg. (A, B, C, D) reduce to (A, 1, 1, 1)
    if (!keep_dims && (layout == ReduceLayoutType::reduce_nspc || layout == ReduceLayoutType::reduce_blocked)) {
        is_hybrid_layout = dstMemPtr->getDesc().hasLayoutType(LayoutType::ncsp);
    }

    auto* selectedPD = getSelectedPrimitiveDescriptor();
    i64_ref_mode = selectedPD->getConfig().inConfs[REDUCE_DATA].getMemDesc()->getPrecision() == ov::element::i64;
    if (i64_ref_mode) {
        // the i64 reference path needs no JIT kernels (and oneDNN has no i64 data type)
        compile_post_kernel = false;
        if (inputShapesDefined()) {
            if (needPrepareParams()) {
                prepareParams();
            }
            updateLastInputDims();
        }
        return;
    }
    jcp = jit_reduce_config_params();
    jcp.src_dt = DnnlExtensionUtils::ElementTypeToDataType(
        selectedPD->getConfig().inConfs[REDUCE_DATA].getMemDesc()->getPrecision());
    jcp.dst_dt =
        DnnlExtensionUtils::ElementTypeToDataType(selectedPD->getConfig().outConfs[0].getMemDesc()->getPrecision());
    jcp.src_data_size = DnnlExtensionUtils::sizeOfDataType(jcp.src_dt);
    jcp.dst_data_size = DnnlExtensionUtils::sizeOfDataType(jcp.dst_dt);
    jcp.layout = layout;
    jcp.reduce_mode = getAlgorithm();
    jcp.fuse_low_precision = fuse_low_precision;
    jcp.round_to_zero = round_to_zero;

#if defined(OPENVINO_ARCH_X86_64)
    // The reference path performs its own post-processing and must not require an AVX2/AVX-512 kernel.
    compile_post_kernel = jit_mode && ov::with_cpu_x86_avx2();
#else
    compile_post_kernel = false;
#endif  // OPENVINO_ARCH_X86_64

    if (ov::with_cpu_x86_avx512_core()) {
        blk_size = 16;
    } else {
        blk_size = 8;
    }

    if (inputShapesDefined()) {
        if (needPrepareParams()) {
            prepareParams();
        }
        updateLastInputDims();
    }

    auto reduce_jcp = jcp;
    reduce_jcp.dst_dt = fuse_low_precision ? DnnlExtensionUtils::ElementTypeToDataType(intermediate_prec) : jcp.dst_dt;
    reduce_jcp.dst_data_size = DnnlExtensionUtils::sizeOfDataType(reduce_jcp.dst_dt);
    create_reduce_kernel(reduce_kernel, reduce_jcp);

    // set_use_aux_kernel being false means this is a dynamic case, and prepareParams() hasn't been invoked yet.
    // So set use_aux_kernel true if precision changes, in case ReduceDH_opt, ReduceCDW_opt or ReduceAll_opt
    // should be true when invoking prepareParams(), then aux kernel will be needed.
    if (!set_use_aux_kernel) {
        use_aux_kernel = precision_change;
        set_use_aux_kernel = true;
    }

    // For scenarios(e.g. when ReduceDH_opt or ReduceAll_opt is true) that apply two stages of kernel invocation
    // to improve parallelism, if the precision is asymmetrical, we apply the aux kernel on the second stage. For
    // example, if the original kernel is bf16-in-fp32-out, then this original kernel will be applied on first
    // stage to reduce some dimensions, and an extra fp32-in-fp32-out aux kernel will be applied on the second
    // stage to reduce the rest dimensions.
    if (use_aux_kernel) {
        aux_jcp = reduce_jcp;
        aux_jcp.src_dt = reduce_jcp.dst_dt;
        aux_jcp.src_data_size = reduce_jcp.dst_data_size;
        create_reduce_kernel(reduce_aux_kernel, aux_jcp);
    }
}

void Reduce::create_reduce_kernel(std::shared_ptr<jit_uni_reduce_kernel>& kernel,
                                  [[maybe_unused]] const jit_reduce_config_params& jcp) {
    if (!jit_mode || !ov::with_cpu_x86_avx2()) {
        kernel.reset();
        jit_mode = false;
        return;
    }
#if defined(OPENVINO_ARCH_X86_64)
    if (ov::with_cpu_x86_avx512_core()) {
        kernel = std::make_shared<jit_uni_reduce_kernel_f32<cpu::x64::avx512_core>>(jcp);
    } else if (ov::with_cpu_x86_avx2()) {
        kernel = std::make_shared<jit_uni_reduce_kernel_f32<cpu::x64::avx2>>(jcp);
    }
#endif  // OPENVINO_ARCH_X86_64
    if (kernel) {
        kernel->create_ker();
    }
    jit_mode = jit_mode && kernel;
}

void Reduce::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

void Reduce::execute([[maybe_unused]] const dnnl::stream& strm) {
    auto dstMemPtr = getDstMemoryAtPort(0);
    auto srcMemPtr = getSrcMemoryAtPort(REDUCE_DATA);

    const auto* src_data = srcMemPtr->getDataAs<const uint8_t>();
    auto* dst_data = dstMemPtr->getDataAs<uint8_t>();

    if (empty_input && dst_size > 0 && i64_ref_mode) {
        auto* out_ptr = reinterpret_cast<int64_t*>(dst_data);
        std::fill(out_ptr, out_ptr + dst_size / sizeof(int64_t), i64_init_value());
        return;
    }
    if (empty_input && dst_size > 0) {
#if defined(OPENVINO_ARCH_X86_64)
        output_info_reassign(&dst_data);
        init_dst_data(dst_data, dst_size);
        output_info_restore(&dst_data);
        if (attr.get()->post_ops_.len() != 0) {
            reduce_kernel_post_process(dst_data);
        }
#else
        init_dst_data(dst_data, dst_size);
#endif
        return;
    }

    if (jit_mode && ov::with_cpu_x86_avx2()) {
        if (is_hybrid_layout) {
            dst_data = reinterpret_cast<uint8_t*>(prc_mem.get_data_handle());
        }
        reduce_type(src_data, dst_data);
#if defined(OV_CPU_WITH_ACL)
    } else if (aclExecPtr) {
        std::vector<MemoryCPtr> srcMemory;
        for (size_t i = 0; i < getParentEdges().size(); i++) {
            srcMemory.push_back(getSrcMemoryAtPort(i));
        }
        std::vector<MemoryPtr> dstMemory;
        dstMemory.push_back(getDstMemoryAtPort(0));

        aclExecPtr->exec(srcMemory, dstMemory, reinterpret_cast<const void*>(postOpsDataPtrs.data()));
#endif
    } else {
        if (i64_ref_mode) {
            reduce_ref_i64(reinterpret_cast<const int64_t*>(src_data), reinterpret_cast<int64_t*>(dst_data));
        } else {
            // The other REF descriptors use f32 on both sides. reduce_ref maps logical indices through the
            // actual descriptors, including channel padding and plain outputs with removed axes.
            const auto* in_ptr = reinterpret_cast<const float*>(src_data);
            auto* out_ptr = reinterpret_cast<float*>(dst_data);
            reduce_ref(in_ptr, out_ptr);
        }
    }
}

void Reduce::reduce_type(const uint8_t* in_ptr, uint8_t* out_ptr) {
    reduce_stride = IW;

    if (layout == ReduceLayoutType::reduce_ncsp || layout == ReduceLayoutType::reduce_nspc) {
        reduce_PLN(in_ptr, out_ptr);
    } else {
        if (ReduceC && (IC % blk_size)) {
            reduce_BLK_concern_padding(in_ptr, out_ptr);
        } else {
            reduce_BLK(in_ptr, out_ptr);
        }
    }

    if (is_hybrid_layout) {
        uint8_t* proc_ptr = out_ptr;
        auto dstMemPtr = getDstMemoryAtPort(0);
        out_ptr = dstMemPtr->getDataAs<uint8_t>();
        if (layout == ReduceLayoutType::reduce_nspc) {
            nspc2ncsp(proc_ptr, out_ptr);
        } else {
            blocked2ncsp(proc_ptr, out_ptr);
        }
    }
}

void Reduce::reduce_PLN(const uint8_t* in_ptr, uint8_t* out_ptr) {
    const auto& cpu_parallel = context->getCpuParallel();
    output_info_reassign(&out_ptr);
    init_dst_data(out_ptr, dst_size);

    if (ReduceN && !ReduceC && !ReduceD && !ReduceH && !ReduceW) {
        size_t IA = IC * ID * IH * IW;
        reduce_stride = IA;
        cpu_parallel->parallel_for(IA / blk_size, [&](size_t iba) {
            size_t oba = iba;
            reduce_kernel_process(in_ptr + iba * blk_size * src_data_size,
                                  out_ptr + oba * blk_size * dst_data_size,
                                  blk_size,
                                  0,
                                  IB);
        });

        size_t tail_start = IA / blk_size * blk_size;
        reduce_kernel_process(in_ptr + tail_start * src_data_size,
                              out_ptr + tail_start * dst_data_size,
                              IA - tail_start,
                              0,
                              IB);
    } else {
        for (size_t ib = 0; ib < IB; ib++) {
            size_t ob = ReduceN ? 0 : ib;
            GET_PTR_N_PLN;
            if (!ReduceC && !ReduceD && ReduceW) {
                size_t work_amount = ReduceH ? IH * IW : IW;
                if (work_amount < blk_size && ov::with_cpu_x86_avx2()) {
                    size_t outer_size = ReduceH ? IC * ID : IC * ID * IH;
                    size_t inner_size = ReduceH ? IH * IW : IW;
                    size_t output_inner_size = ReduceH ? OH * OW : OW;
                    size_t IK = outer_size / blk_size;
                    std::vector<int> index_buf(blk_size);
                    for (size_t i = 0; i < blk_size; i++) {
                        index_buf[i] = i * work_amount * src_data_size;
                    }
                    cpu_parallel->parallel_for(IK, [&](size_t ik) {
                        size_t ok = ik;
                        reduce_kernel_process(in_ptr_n + ik * blk_size * inner_size * src_data_size,
                                              out_ptr_n + ok * blk_size * output_inner_size * dst_data_size,
                                              work_amount,
                                              1,
                                              0,
                                              static_cast<int*>(index_buf.data()));
                    });
                    size_t tail_start = IK * blk_size;
                    size_t IT = outer_size - tail_start;
                    cpu_parallel->parallel_for(IT, [&](size_t it) {
                        size_t ot = it;
                        reduce_kernel_process(in_ptr_n + (tail_start + it) * inner_size * src_data_size,
                                              out_ptr_n + (tail_start + ot) * output_inner_size * dst_data_size,
                                              work_amount,
                                              1);
                    });
                } else {
                    if (ReduceH) {
                        cpu_parallel->parallel_for2d(IC, ID, [&](size_t ic, size_t id) {
                            size_t oc = ic;
                            size_t od = id;
                            GET_PTR_NCD_BASE_PTR_N_PLN;
                            reduce_kernel_process(in_ptr_ncd, out_ptr_ncd, work_amount, 1);
                        });
                    } else {
                        cpu_parallel->parallel_for3d(IC, ID, IH, [&](size_t ic, size_t id, size_t ih) {
                            size_t oc = ic;
                            size_t od = id;
                            GET_PTR_NCD_BASE_PTR_N_PLN;
                            size_t oh = ih;
                            GET_PTR_NCDH_PLN;
                            reduce_kernel_process(in_ptr_ncdh, out_ptr_ncdh, work_amount, 1);
                        });
                    }
                }
            } else if (ReduceH && ReduceW) {
                for (size_t ic = 0; ic < IC; ic++) {
                    size_t oc = ReduceC ? 0 : ic;
                    GET_PTR_NC_PLN;
                    for (size_t id = 0; id < ID; id++) {
                        size_t od = ReduceD ? 0 : id;
                        GET_PTR_NCD_PLN;
                        reduce_kernel_process(in_ptr_ncd, out_ptr_ncd, IH * IW, 1);
                    }
                }
            } else if (!ReduceH && ReduceW) {
                if (ReduceCDW_opt) {
                    // reduce parallelly in HW dimensions
                    // step1: ReduceC && ReduceD && !ReduceH && !ReduceW
                    uint8_t* prc_ptr_n = vec_reduceCDW_prc.data();
                    init_dst_data(prc_ptr_n, prc_size);
                    size_t IS = IH * IW;
                    reduce_stride = IS;
                    cpu_parallel->parallel_for(IS / blk_size, [&](size_t ibs) {
                        size_t pbs = ibs;
                        reduce_kernel_process(in_ptr_n + ibs * blk_size * src_data_size,
                                              prc_ptr_n + pbs * blk_size * prc_data_size,
                                              blk_size,
                                              0,
                                              IC * ID);
                    });
                    size_t tail_start = IS / blk_size * blk_size;
                    reduce_kernel_process(in_ptr_n + tail_start * src_data_size,
                                          prc_ptr_n + tail_start * prc_data_size,
                                          IS - tail_start,
                                          0,
                                          IC * ID);
                    // step2: ReduceW
                    reduce_kernel_reassign();
                    cpu_parallel->parallel_for(PH, [&](size_t ph) {
                        size_t oh = ph;
                        reduce_kernel_process(prc_ptr_n + ph * PW * prc_data_size,
                                              out_ptr_n + oh * OW * dst_data_size,
                                              IW,
                                              1);
                    });
                    reduce_kernel_restore();
                } else {
                    for (size_t ic = 0; ic < IC; ic++) {
                        size_t oc = ReduceC ? 0 : ic;
                        GET_PTR_NC_PLN;
                        for (size_t id = 0; id < ID; id++) {
                            size_t od = ReduceD ? 0 : id;
                            GET_PTR_NCD_PLN;
                            cpu_parallel->parallel_for(IH, [&](size_t ih) {
                                size_t oh = ih;
                                GET_PTR_NCDH_PLN;
                                reduce_kernel_process(in_ptr_ncdh, out_ptr_ncdh, IW, 1);
                            });
                        }
                    }
                }
            } else if (ReduceW) {
                for (size_t ic = 0; ic < IC; ic++) {
                    size_t oc = ReduceC ? 0 : ic;
                    GET_PTR_NC_PLN;
                    for (size_t id = 0; id < ID; id++) {
                        size_t od = ReduceD ? 0 : id;
                        GET_PTR_NCD_PLN;
                        for (size_t ih = 0; ih < IH; ih++) {
                            size_t oh = ReduceH ? 0 : ih;
                            GET_PTR_NCDH_PLN;
                            reduce_kernel_process(in_ptr_ncdh, out_ptr_ncdh, IW, 1);
                        }
                    }
                }
            } else if (!ReduceC && !ReduceD && ReduceH && !ReduceW) {
                cpu_parallel->parallel_for2d(IC, ID, [&](size_t ic, size_t id) {
                    size_t oc = ic;
                    size_t od = id;
                    GET_PTR_NCD_BASE_PTR_N_PLN;
                    cpu_parallel->parallel_for(IW / blk_size, [&](size_t ibw) {
                        size_t obw = ibw;
                        reduce_kernel_process(in_ptr_ncd + ibw * blk_size * src_data_size,
                                              out_ptr_ncd + obw * blk_size * dst_data_size,
                                              blk_size,
                                              0,
                                              IH);
                    });
                    size_t tail_start = IW / blk_size * blk_size;
                    reduce_kernel_process(in_ptr_ncd + tail_start * src_data_size,
                                          out_ptr_ncd + tail_start * dst_data_size,
                                          IW - tail_start,
                                          0,
                                          IH);
                });
            } else if (!ReduceC && ReduceD && ReduceH && !ReduceW) {
                size_t IWB = IW / blk_size;
                if (ReduceDH_opt) {
                    if (IWB > 0) {
                        // reduce parallelly in D dimension
                        // step1: !ReduceD && ReduceH && !ReduceW
                        uint8_t* prc_ptr_n = vec_reduceDH_prc.data();
                        init_dst_data(prc_ptr_n, prc_size);
                        cpu_parallel->parallel_for2d(ID, IWB, [&](size_t id, size_t iwb) {
                            size_t pd = id;
                            size_t pwb = iwb;
                            reduce_kernel_process(in_ptr_n + (id * IH * IW + iwb * blk_size) * src_data_size,
                                                  prc_ptr_n + (pd * PW + pwb * blk_size) * prc_data_size,
                                                  blk_size,
                                                  0,
                                                  IH);
                        });
                        // step2: ReduceD
                        reduce_stride = PW;
                        reduce_kernel_reassign();
                        cpu_parallel->parallel_for(IWB, [&](size_t iwb) {
                            size_t pwb = iwb;
                            size_t owb = iwb;
                            reduce_kernel_process(prc_ptr_n + pwb * blk_size * prc_data_size,
                                                  out_ptr_n + owb * blk_size * dst_data_size,
                                                  blk_size,
                                                  0,
                                                  ID);
                        });
                        reduce_kernel_restore();
                    }
                    // reduce tail
                    reduce_stride = IW;
                    size_t tail_start = IWB * blk_size;
                    cpu_parallel->parallel_for(IW - tail_start, [&](size_t i_tail) {
                        reduce_kernel_process(in_ptr_n + (tail_start + i_tail) * src_data_size,
                                              out_ptr_n + (tail_start + i_tail) * dst_data_size,
                                              1,
                                              0,
                                              ID * IH);
                    });
                } else {
                    cpu_parallel->parallel_for(IC, [&](size_t ic) {
                        size_t oc = ic;
                        GET_PTR_NC_PLN;
                        cpu_parallel->parallel_for(IWB, [&](size_t iwb) {
                            size_t owb = iwb;
                            reduce_kernel_process(in_ptr_nc + iwb * blk_size * src_data_size,
                                                  out_ptr_nc + owb * blk_size * dst_data_size,
                                                  blk_size,
                                                  0,
                                                  ID * IH);
                        });
                        size_t tail_start = IWB * blk_size;
                        cpu_parallel->parallel_for(IW - tail_start, [&](size_t i_tail) {
                            reduce_kernel_process(in_ptr_nc + (tail_start + i_tail) * src_data_size,
                                                  out_ptr_nc + (tail_start + i_tail) * dst_data_size,
                                                  1,
                                                  0,
                                                  ID * IH);
                        });
                    });
                }
            } else if (ReduceC && ReduceD && ReduceH && !ReduceW) {
                cpu_parallel->parallel_for(IW / blk_size, [&](size_t ibw) {
                    size_t obw = ibw;
                    reduce_kernel_process(in_ptr_n + ibw * blk_size * src_data_size,
                                          out_ptr_n + obw * blk_size * dst_data_size,
                                          blk_size,
                                          0,
                                          IC * ID * IH);
                });

                size_t tail_start = IW / blk_size * blk_size;
                reduce_kernel_process(in_ptr_n + tail_start * src_data_size,
                                      out_ptr_n + tail_start * dst_data_size,
                                      IW - tail_start,
                                      0,
                                      IC * ID * IH);
            } else if (ReduceC && !ReduceD && !ReduceH && !ReduceW) {
                size_t IS = ID * IH * IW;
                reduce_stride = IS;
                cpu_parallel->parallel_for(IS / blk_size, [&](size_t ibs) {
                    size_t obs = ibs;
                    reduce_kernel_process(in_ptr_n + ibs * blk_size * src_data_size,
                                          out_ptr_n + obs * blk_size * dst_data_size,
                                          blk_size,
                                          0,
                                          IC);
                });

                size_t tail_start = IS / blk_size * blk_size;
                reduce_kernel_process(in_ptr_n + tail_start * src_data_size,
                                      out_ptr_n + tail_start * dst_data_size,
                                      IS - tail_start,
                                      0,
                                      IC);
            } else {
                for (size_t ic = 0; ic < IC; ic++) {
                    size_t oc = ReduceC ? 0 : ic;
                    GET_PTR_NC_PLN;
                    for (size_t id = 0; id < ID; id++) {
                        size_t od = ReduceD ? 0 : id;
                        GET_PTR_NCD_PLN;
                        for (size_t ih = 0; ih < IH; ih++) {
                            size_t oh = ReduceH ? 0 : ih;
                            GET_PTR_NCDH_PLN;
                            for (size_t ibw = 0; ibw < IW / blk_size; ibw++) {
                                size_t obw = ibw;
                                reduce_kernel_process(in_ptr_ncdh + ibw * blk_size * src_data_size,
                                                      out_ptr_ncdh + obw * blk_size * dst_data_size,
                                                      blk_size,
                                                      0);
                            }
                            size_t tail_start = IW / blk_size * blk_size;
                            reduce_kernel_process(in_ptr_ncdh + tail_start * src_data_size,
                                                  out_ptr_ncdh + tail_start * dst_data_size,
                                                  IW - tail_start,
                                                  0);
                        }
                    }
                }
            }
        }
    }

    output_info_restore(&out_ptr);
    reduce_kernel_post_process(out_ptr);
}

void Reduce::reduce_BLK(const uint8_t* in_ptr, uint8_t* out_ptr) {
    const auto& cpu_parallel = context->getCpuParallel();
    size_t ICB = div_up(IC, blk_size);
    size_t OCB = div_up(OC, blk_size);
    output_info_reassign(&out_ptr);
    init_dst_data(out_ptr, dst_size);

    for (size_t ib = 0; ib < IB; ib++) {
        size_t ob = ReduceN ? 0 : ib;
        GET_PTR_N_BLK;
        if (!ReduceC && !ReduceD && ReduceH && ReduceW) {
            if (!ReduceN || (ReduceN && ib == IB - 1)) {
                apply_division = getAlgorithm() == Algorithm::ReduceMean && attr.get()->post_ops_.len() == 0;
                apply_post_kernel = !apply_division;
            }
            cpu_parallel->parallel_for2d(ICB, ID, [&](size_t icb, size_t id) {
                size_t ocb = icb;
                size_t od = id;
                GET_PTR_NCD_BASE_PTR_N_BLK;
                reduce_kernel_process(in_ptr_ncd, out_ptr_ncd, IH * IW * blk_size);
            });
        } else if (ReduceC && ReduceD && ReduceH && ReduceW) {
            if (ReduceAll_opt) {
                // reduce parallelly
                // step1: !ReduceC && ReduceD && ReduceH && ReduceW
                size_t prc_size = ICB * blk_size * dst_data_size;
                std::vector<uint8_t> vec_prc(prc_size);
                init_dst_data(vec_prc.data(), prc_size);
                uint8_t* out_ptr_n_cp = out_ptr_n;
                out_ptr_n = vec_prc.data();
                cpu_parallel->parallel_for(ICB, [&](size_t icb) {
                    size_t ocb = icb;
                    GET_PTR_NC_BLK;
                    reduce_kernel_process(in_ptr_nc, out_ptr_nc, ID * IH * IW * blk_size);
                });
                // step2: ReduceC
                reduce_kernel_reassign();
                reduce_kernel_process(out_ptr_n, out_ptr_n_cp, ICB * blk_size);
                reduce_kernel_restore();
            } else {
                reduce_kernel_process(in_ptr_n, out_ptr_n, ICB * ID * IH * IW * blk_size);
            }
        } else if (ReduceW) {
            for (size_t icb = 0; icb < ICB; icb++) {
                size_t ocb = ReduceC ? 0 : icb;
                GET_PTR_NC_BLK;
                for (size_t id = 0; id < ID; id++) {
                    size_t od = ReduceD ? 0 : id;
                    GET_PTR_NCD_BLK;
                    for (size_t ih = 0; ih < IH; ih++) {
                        size_t oh = ReduceH ? 0 : ih;
                        GET_PTR_NCDH_BLK;
                        reduce_kernel_process(in_ptr_ncdh, out_ptr_ncdh, IW * blk_size);
                    }
                }
            }
        } else if (ReduceC && !ReduceD && !ReduceH && !ReduceW) {
            reduce_stride = ID * IH * IW * blk_size;
            cpu_parallel->parallel_for3d(ID, IH, IW, [&](size_t id, size_t ih, size_t iw) {
                size_t icb = 0;
                size_t ocb = 0;
                GET_PTR_NC_BLK;
                size_t od = id;
                GET_PTR_NCD_BLK;
                size_t oh = ih;
                GET_PTR_NCDH_BLK;
                size_t ow = iw;
                GET_PTR_NCDHW_BLK;
                reduce_kernel_process(in_ptr_ncdhw, out_ptr_ncdhw, blk_size, 0, ICB);
            });
        } else {
            for (size_t icb = 0; icb < ICB; icb++) {
                size_t ocb = ReduceC ? 0 : icb;
                GET_PTR_NC_BLK;
                for (size_t id = 0; id < ID; id++) {
                    size_t od = ReduceD ? 0 : id;
                    GET_PTR_NCD_BLK;
                    for (size_t ih = 0; ih < IH; ih++) {
                        size_t oh = ReduceH ? 0 : ih;
                        GET_PTR_NCDH_BLK;
                        cpu_parallel->parallel_for(IW, [&](size_t iw) {
                            size_t ow = iw;
                            GET_PTR_NCDHW_BLK;
                            reduce_kernel_process(in_ptr_ncdhw, out_ptr_ncdhw, blk_size);
                        });
                    }
                }
            }
        }
    }

    output_info_restore(&out_ptr);
    if (apply_post_kernel) {
        reduce_kernel_post_process(out_ptr);
    }
}

void Reduce::reduce_BLK_concern_padding(const uint8_t* in_ptr, uint8_t* out_ptr) {
    const auto& cpu_parallel = context->getCpuParallel();
    size_t ICB = div_up(IC, blk_size);
    size_t OCB = div_up(OC, blk_size);
    output_info_reassign(&out_ptr);
    init_dst_data(out_ptr, dst_size);

    auto reduceSkipPadding = [&](const uint8_t* in_ptr_ncd, uint8_t* out_ptr_ncd, size_t ic) {
        size_t blk_valid_size = IC - ic;
        for (size_t ih = 0; ih < IH; ih++) {
            size_t oh = ReduceH ? 0 : ih;
            GET_PTR_NCDH_BLK;
            for (size_t iw = 0; iw < IW; iw++) {
                size_t ow = ReduceW ? 0 : iw;
                GET_PTR_NCDHW_BLK;
                reduce_kernel_process(in_ptr_ncdhw, out_ptr_ncdhw, blk_valid_size);
            }
        }
    };

    for (size_t ib = 0; ib < IB; ib++) {
        size_t ob = ReduceN ? 0 : ib;
        GET_PTR_N_BLK;
        if (!ReduceD && ReduceH && ReduceW) {
            for (size_t icb = 0; icb < ICB; icb++) {
                size_t ocb = 0;
                ;
                size_t ic = icb * blk_size;
                cpu_parallel->parallel_for(ID, [&](size_t id) {
                    size_t od = id;
                    GET_PTR_NCD_BASE_PTR_N_BLK;
                    if (ic + blk_size <= IC) {
                        reduce_kernel_process(in_ptr_ncd, out_ptr_ncd, IH * IW * blk_size);
                    } else {
                        reduceSkipPadding(in_ptr_ncd, out_ptr_ncd, ic);
                    }
                });
            }
        } else if (ReduceD && ReduceH && ReduceW) {
            for (size_t icb = 0; icb < ICB; icb++) {
                size_t ocb = 0;
                GET_PTR_NC_BLK;
                size_t ic = icb * blk_size;
                if (ic + blk_size <= IC) {
                    reduce_kernel_process(in_ptr_nc, out_ptr_nc, ID * IH * IW * blk_size);
                } else {
                    for (size_t id = 0; id < ID; id++) {
                        size_t od = 0;
                        GET_PTR_NCD_BLK;
                        reduceSkipPadding(in_ptr_ncd, out_ptr_ncd, ic);
                    }
                }
            }
        } else if (ReduceW) {
            for (size_t icb = 0; icb < ICB; icb++) {
                size_t ocb = 0;
                GET_PTR_NC_BLK;
                size_t ic = icb * blk_size;
                for (size_t id = 0; id < ID; id++) {
                    size_t od = ReduceD ? 0 : id;
                    GET_PTR_NCD_BLK;
                    if (ic + blk_size <= IC) {
                        for (size_t ih = 0; ih < IH; ih++) {
                            size_t oh = ReduceH ? 0 : ih;
                            GET_PTR_NCDH_BLK;
                            reduce_kernel_process(in_ptr_ncdh, out_ptr_ncdh, IW * blk_size);
                        }
                    } else {
                        reduceSkipPadding(in_ptr_ncd, out_ptr_ncd, ic);
                    }
                }
            }
        } else {
            for (size_t icb = 0; icb < ICB; icb++) {
                size_t ocb = 0;
                GET_PTR_NC_BLK;
                size_t ic = icb * blk_size;
                for (size_t id = 0; id < ID; id++) {
                    size_t od = ReduceD ? 0 : id;
                    GET_PTR_NCD_BLK;
                    if (ic + blk_size <= IC) {
                        for (size_t ih = 0; ih < IH; ih++) {
                            size_t oh = ReduceH ? 0 : ih;
                            GET_PTR_NCDH_BLK;
                            cpu_parallel->parallel_for(IW, [&](size_t iw) {
                                size_t ow = iw;
                                GET_PTR_NCDHW_BLK;
                                reduce_kernel_process(in_ptr_ncdhw, out_ptr_ncdhw, blk_size);
                            });
                        }
                    } else {
                        reduceSkipPadding(in_ptr_ncd, out_ptr_ncd, ic);
                    }
                }
            }
        }
    }

    output_info_restore(&out_ptr);
    reduce_kernel_post_process(out_ptr);
}

inline void Reduce::reduce_kernel_process(const uint8_t* in_p,
                                          uint8_t* out_p,
                                          size_t work_amount,
                                          size_t reduce_w,
                                          size_t work_batch,
                                          const int* tab_idx) {
    const float divisor = apply_division ? static_cast<float>(IB * IC * ID * IH * IW) / (OB * OC * OD * OH * OW) : 1;
    auto arg = jit_reduce_call_args();
    arg.src = static_cast<const void*>(in_p);
    arg.idx = tab_idx;
    arg.dst = static_cast<void*>(out_p);
    arg.work_amount = work_amount;
    arg.work_batch = work_batch;
    arg.reduce_w = reduce_w;
    arg.reduce_stride = reduce_stride;
    arg.can_divide = apply_division ? 1 : 0;
    arg.divisor = &divisor;

    (*reduce_kernel)(&arg);
}

inline void Reduce::reduce_kernel_post_process(uint8_t* out_ptr) {
    const auto& cpu_parallel = context->getCpuParallel();
    const uint8_t* in_ptr = fuse_low_precision ? static_cast<uint8_t*>(intermediate_buf.data()) : nullptr;
    const size_t integerDivisor = empty_input ? 1 : IB * IC * ID * IH * IW / (OB * OC * OD * OH * OW);
    const auto divisor = static_cast<float>(integerDivisor);
    if (layout == ReduceLayoutType::reduce_ncsp) {
        cpu_parallel->parallel_for2d(OB, OC, [&](size_t ob, size_t oc) {
            const uint8_t* in_p = in_ptr + (ob * OC + oc) * OD * OH * OW * intermediate_data_size;
            uint8_t* out_p = out_ptr + (ob * OC + oc) * OD * OH * OW * dst_data_size;
            auto arg = jit_reduce_post_call_args();
            arg.src = static_cast<const void*>(in_p);
            arg.dst = static_cast<void*>(out_p);
            arg.oc_off = oc * sizeof(float);
            arg.channel_size = OC;
            arg.work_amount = OD * OH * OW;
            arg.divisor = &divisor;
            arg.post_op_data = postOpsDataPtrs.data();
            (*reduce_post_kernel)(&arg);
        });
    } else if (layout == ReduceLayoutType::reduce_nspc) {
        const auto num_threads = static_cast<size_t>(parallel_get_max_threads());
        size_t OP = OB * OC >= num_threads ? OB * OC : OB * OC * OD;
        if (OP < num_threads && OW > blk_size) {
            OP *= OH;
        }
        size_t work_amount = OB * OC * OD * OH * OW / OP;
        auto op_loop = [&](size_t op) {
            const uint8_t* in_p = in_ptr + op * work_amount * intermediate_data_size;
            uint8_t* out_p = out_ptr + op * work_amount * dst_data_size;
            auto arg = jit_reduce_post_call_args();
            arg.src = static_cast<const void*>(in_p);
            arg.dst = static_cast<void*>(out_p);
            arg.oc_off = 0;
            arg.channel_size = OW;  // OW is related to nspc-ncsp dimension reinterpret
            arg.work_amount = work_amount;
            arg.divisor = &divisor;
            arg.post_op_data = postOpsDataPtrs.data();
            (*reduce_post_kernel)(&arg);
        };

        parallel_nt_static(num_threads, [&](const int ithr, const int nthr) {
            for_1d(ithr, nthr, OP, op_loop);
        });
    } else {
        size_t OCB = div_up(OC, blk_size);
        cpu_parallel->parallel_for2d(OB, OCB, [&](size_t ob, size_t ocb) {
            const uint8_t* in_p = in_ptr + (ob * OCB + ocb) * OD * OH * OW * blk_size * intermediate_data_size;
            uint8_t* out_p = out_ptr + (ob * OCB + ocb) * OD * OH * OW * blk_size * dst_data_size;
            auto arg = jit_reduce_post_call_args();
            arg.src = static_cast<const void*>(in_p);
            arg.dst = static_cast<void*>(out_p);
            arg.reduce_c = ReduceC ? 1 : 0;
            arg.oc_off = ocb * blk_size * sizeof(float);
            arg.work_amount = OD * OH * OW * blk_size;
            arg.divisor = &divisor;
            arg.post_op_data = postOpsDataPtrs.data();
            (*reduce_post_kernel)(&arg);
        });
    }
}

inline void Reduce::reduce_kernel_reassign() {
    if (use_aux_kernel) {
        reduce_tmp_kernel = reduce_kernel;
        reduce_kernel = reduce_aux_kernel;
    }
}
inline void Reduce::reduce_kernel_restore() {
    if (use_aux_kernel) {
        reduce_kernel = reduce_tmp_kernel;
    }
}

inline void Reduce::output_info_reassign(uint8_t** out_ptr) {
    if (fuse_low_precision) {
        tmp_ptr = *out_ptr;
        *out_ptr = static_cast<uint8_t*>(intermediate_buf.data());
        tmp_prec = output_prec;
        output_prec = intermediate_prec;
        tmp_data_size = dst_data_size;
        dst_data_size = intermediate_data_size;
        tmp_size = dst_size;
        dst_size = intermediate_size;
    }
}
inline void Reduce::output_info_restore(uint8_t** out_ptr) {
    if (fuse_low_precision) {
        *out_ptr = tmp_ptr;
        output_prec = tmp_prec;
        dst_data_size = tmp_data_size;
        dst_size = tmp_size;
    }
}

void Reduce::nspc2ncsp(const uint8_t* proc_ptr, uint8_t* out_ptr) const {
    // dimension reinterpret after nspc reusing routine reduce_PLN
    // demote -- nspc -- ncsp
    //  DIM0  --   B  --  B
    //  DIM1  --   C  --  W
    //  DIM2  --   D  --  C
    //  DIM3  --   H  --  D
    //  DIM4  --   W  --  H
    const size_t DIM0 = OB;
    const size_t DIM1 = OW;
    const size_t DIM2 = OC;
    const size_t DIM3 = OD;
    const size_t DIM4 = OH;
    const size_t stride1 = DIM2 * DIM3 * DIM4;
    const size_t stride0 = stride1 * DIM1;
    const auto& cpu_parallel = context->getCpuParallel();

    if (dst_data_size == 4) {
        const auto* src_data = reinterpret_cast<const float*>(proc_ptr);
        auto* dst_data = reinterpret_cast<float*>(out_ptr);
        cpu_parallel->parallel_for2d(DIM0, stride1, [&](size_t b, size_t j) {
            auto src_off = b * stride0 + j * DIM1;
            auto dst_off = b * stride0 + j;
            for (size_t dim1 = 0; dim1 < DIM1; dim1++) {
                dst_data[dst_off] = src_data[src_off];
                src_off++;
                dst_off += stride1;
            }
        });
    } else if (dst_data_size == 2) {
        const auto* src_data = reinterpret_cast<const uint16_t*>(proc_ptr);
        auto* dst_data = reinterpret_cast<uint16_t*>(out_ptr);
        cpu_parallel->parallel_for2d(DIM0, stride1, [&](size_t b, size_t j) {
            auto src_off = b * stride0 + j * DIM1;
            auto dst_off = b * stride0 + j;
            for (size_t dim1 = 0; dim1 < DIM1; dim1++) {
                dst_data[dst_off] = src_data[src_off];
                src_off++;
                dst_off += stride1;
            }
        });
    } else {
        const auto* src_data = proc_ptr;
        auto* dst_data = out_ptr;
        cpu_parallel->parallel_for2d(DIM0, stride1, [&](size_t b, size_t j) {
            auto src_off = b * stride0 + j * DIM1;
            auto dst_off = b * stride0 + j;
            for (size_t dim1 = 0; dim1 < DIM1; dim1++) {
                dst_data[dst_off] = src_data[src_off];
                src_off++;
                dst_off += stride1;
            }
        });
    }
}

void Reduce::blocked2ncsp(const uint8_t* proc_ptr, uint8_t* out_ptr) const {
    const auto& cpu_parallel = context->getCpuParallel();
    const size_t DIM0 = OB;
    const size_t DIM1 = OC;
    const size_t DIM2 = OD;
    const size_t DIM3 = OH;
    const size_t DIM4 = OW;
    const size_t stride1 = DIM2 * DIM3 * DIM4;
    const size_t src_stride0 = stride1 * div_up(OC, blk_size) * blk_size;
    const size_t dst_stride0 = stride1 * DIM1;

    if (dst_data_size == 4) {
        const auto* src_data = reinterpret_cast<const float*>(proc_ptr);
        auto* dst_data = reinterpret_cast<float*>(out_ptr);
        cpu_parallel->parallel_for2d(DIM0, stride1, [&](size_t b, size_t j) {
            auto src_off = b * src_stride0 + j * blk_size;
            auto dst_off = b * dst_stride0 + j;
            for (size_t dim1 = 0; dim1 + blk_size <= DIM1; dim1 += blk_size) {
                for (size_t k = 0; k < blk_size; k++) {
                    dst_data[dst_off] = src_data[src_off];
                    src_off++;
                    dst_off += stride1;
                }
                src_off += (stride1 - 1) * blk_size;
            }
            size_t tail = DIM1 % blk_size;
            for (size_t k = 0; k < tail; k++) {
                dst_data[dst_off] = src_data[src_off];
                src_off++;
                dst_off += stride1;
            }
        });
    } else if (dst_data_size == 2) {
        const auto* src_data = reinterpret_cast<const uint16_t*>(proc_ptr);
        auto* dst_data = reinterpret_cast<uint16_t*>(out_ptr);
        cpu_parallel->parallel_for2d(DIM0, stride1, [&](size_t b, size_t j) {
            auto src_off = b * src_stride0 + j * blk_size;
            auto dst_off = b * dst_stride0 + j;
            for (size_t dim1 = 0; dim1 + blk_size <= DIM1; dim1 += blk_size) {
                for (size_t k = 0; k < blk_size; k++) {
                    dst_data[dst_off] = src_data[src_off];
                    src_off++;
                    dst_off += stride1;
                }
                src_off += (stride1 - 1) * blk_size;
            }
            size_t tail = DIM1 % blk_size;
            for (size_t k = 0; k < tail; k++) {
                dst_data[dst_off] = src_data[src_off];
                src_off++;
                dst_off += stride1;
            }
        });
    } else {
        const auto* src_data = proc_ptr;
        auto* dst_data = out_ptr;
        cpu_parallel->parallel_for2d(DIM0, stride1, [&](size_t b, size_t j) {
            auto src_off = b * src_stride0 + j * blk_size;
            auto dst_off = b * dst_stride0 + j;
            for (size_t dim1 = 0; dim1 + blk_size <= DIM1; dim1 += blk_size) {
                for (size_t k = 0; k < blk_size; k++) {
                    dst_data[dst_off] = src_data[src_off];
                    src_off++;
                    dst_off += stride1;
                }
                src_off += (stride1 - 1) * blk_size;
            }
            size_t tail = DIM1 % blk_size;
            for (size_t k = 0; k < tail; k++) {
                dst_data[dst_off] = src_data[src_off];
                src_off++;
                dst_off += stride1;
            }
        });
    }
}

inline void Reduce::init_dst_data(uint8_t* out_ptr, size_t dst_size) {
    const auto& cpu_parallel = context->getCpuParallel();
    switch (algorithm) {
    case Algorithm::ReduceL1:
    case Algorithm::ReduceL2:
    case Algorithm::ReduceLogSum:
    case Algorithm::ReduceLogSumExp:
    case Algorithm::ReduceMean:
    case Algorithm::ReduceOr:
    case Algorithm::ReduceSum:
    case Algorithm::ReduceSumSquare:
        memset(out_ptr, 0, dst_size);
        break;
    case Algorithm::ReduceAnd:
    case Algorithm::ReduceProd:
        if (output_prec == ov::element::f32) {
            auto* out_p = reinterpret_cast<float*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = static_cast<float>(1);
            });
        } else if (output_prec == ov::element::i32) {
            auto* out_p = reinterpret_cast<int32_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = static_cast<int32_t>(1);
            });
        } else if (output_prec == ov::element::bf16) {
            auto* out_p = reinterpret_cast<bfloat16_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = static_cast<bfloat16_t>(1);
            });
        } else if (output_prec == ov::element::f16) {
            auto* out_p = reinterpret_cast<ov::float16*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = static_cast<ov::float16>(1);
            });
        } else if (output_prec == ov::element::u8) {
            auto* out_p = out_ptr;
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = static_cast<uint8_t>(1);
            });
        } else if (output_prec == ov::element::i8) {
            auto* out_p = reinterpret_cast<int8_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = static_cast<int8_t>(1);
            });
        }
        break;
    case Algorithm::ReduceMax:
        if (output_prec == ov::element::f32) {
            auto* out_p = reinterpret_cast<float*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<float>::lowest();
            });
        } else if (output_prec == ov::element::i32) {
            auto* out_p = reinterpret_cast<int32_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<int32_t>::min();
            });
        } else if (output_prec == ov::element::bf16) {
            auto* out_p = reinterpret_cast<bfloat16_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<bfloat16_t>::lowest();
            });
        } else if (output_prec == ov::element::f16) {
            auto* out_p = reinterpret_cast<ov::float16*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<ov::float16>::lowest();
            });
        } else if (output_prec == ov::element::u8) {
            auto* out_p = out_ptr;
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<uint8_t>::min();
            });
        } else if (output_prec == ov::element::i8) {
            auto* out_p = reinterpret_cast<int8_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<int8_t>::min();
            });
        }
        break;
    case Algorithm::ReduceMin:
        if (output_prec == ov::element::f32) {
            auto* out_p = reinterpret_cast<float*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<float>::infinity();
            });
        } else if (output_prec == ov::element::i32) {
            auto* out_p = reinterpret_cast<int32_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<int32_t>::max();
            });
        } else if (output_prec == ov::element::bf16) {
            auto* out_p = reinterpret_cast<bfloat16_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<bfloat16_t>::infinity();
            });
        } else if (output_prec == ov::element::f16) {
            auto* out_p = reinterpret_cast<ov::float16*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<ov::float16>::infinity();
            });
        } else if (output_prec == ov::element::u8) {
            auto* out_p = out_ptr;
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<uint8_t>::max();
            });
        } else if (output_prec == ov::element::i8) {
            auto* out_p = reinterpret_cast<int8_t*>(out_ptr);
            cpu_parallel->parallel_for(dst_size / dst_data_size, [&](size_t i) {
                out_p[i] = std::numeric_limits<int8_t>::max();
            });
        }
        break;
    default:
        CPU_NODE_THROW("gets unsupported reduce mode.");
    }
}

inline void Reduce::create_hybrid_working_memory() {
    auto rank = getInputShapeAtPort(REDUCE_DATA).getRank();
    memory::format_tag format = [&]() {
        if (layout == ReduceLayoutType::reduce_nspc) {
            return (rank == 4) ? memory::format_tag::nhwc : memory::format_tag::ndhwc;
        }
        if (rank == 4) {
            return ov::with_cpu_x86_avx512_core() ? memory::format_tag::nChw16c : memory::format_tag::nChw8c;
        }
        return ov::with_cpu_x86_avx512_core() ? memory::format_tag::nCdhw16c : memory::format_tag::nCdhw8c;
    }();
    auto prc_dims = rank == 4 ? std::vector<size_t>{OB, OC, OH, OW} : std::vector<size_t>{OB, OC, OD, OH, OW};
    auto desc = dnnl::memory::desc(DnnlExtensionUtils::convertToDnnlDims(prc_dims),
                                   DnnlExtensionUtils::ElementTypeToDataType(output_prec),
                                   format);
    prc_mem = dnnl::memory(desc, getEngine());
    dst_size = desc.get_size();
}

inline void Reduce::create_opt_working_memory() {
    if (fuse_low_precision) {
        intermediate_size = dst_size * sizeof(float) / dst_data_size;
        if (intermediate_size > intermediate_buf.size()) {
            intermediate_buf.resize(intermediate_size);
        }
    }

    ReduceDH_opt = layout == ReduceLayoutType::reduce_nspc && support_split && !ReduceC && ReduceD && ReduceH &&
                   !ReduceW && IC == 1 && ID > 1;
    if (ReduceDH_opt) {
        PD = ID;
        PW = IW / blk_size * blk_size;
        prc_data_size = intermediate_data_size;
        prc_size = PD * PW * prc_data_size;
        if (prc_size > vec_reduceDH_prc.size()) {
            vec_reduceDH_prc.resize(prc_size);
        }
        return;
    }

    ReduceCDW_opt =
        layout == ReduceLayoutType::reduce_ncsp && support_split && ReduceC && ReduceD && !ReduceH && ReduceW;
    if (ReduceCDW_opt) {
        PH = IH;
        PW = IW;
        prc_data_size = intermediate_data_size;
        prc_size = PH * PW * prc_data_size;
        if (prc_size > vec_reduceCDW_prc.size()) {
            vec_reduceCDW_prc.resize(prc_size);
        }
    }
}

inline void Reduce::calc_process_dst_dims(std::vector<int>& reduce_axes, const VectorDims& dst_dims) {
    std::set<size_t> axes;
    VectorDims out_dims;
    process_dst_dims.clear();
    axes_for_reduction.clear();
    for (auto& axis : reduce_axes) {
        if (axis < 0) {
            axis += src_dims.size();
        }
        CPU_NODE_ASSERT(static_cast<size_t>(axis) <= src_dims.size(),
                        "exceeds data tensor dimension on index to reduce");
        axes.insert(static_cast<size_t>(axis));
    }
    for (size_t i = 0; i < src_dims.size(); i++) {
        bool found = false;
        for (auto axis : axes) {
            if (i == axis) {
                found = true;
                break;
            }
        }
        if (found) {
            if (keep_dims) {
                out_dims.push_back(1);
            }
            process_dst_dims.push_back(1);
            axes_for_reduction.push_back(i);
        } else {
            out_dims.push_back(src_dims[i]);
            process_dst_dims.push_back(src_dims[i]);
        }
    }
    if (jit_mode && jit_beyond_5D) {
        CPU_NODE_ASSERT(
            std::accumulate(out_dims.begin(), out_dims.end(), static_cast<size_t>(1), std::multiplies<>()) ==
                std::accumulate(dst_dims.begin(), dst_dims.end(), static_cast<size_t>(1), std::multiplies<>()),
            "gets incorrect number of output dimensions!");
    } else {
        for (size_t i = 0; i < std::min(out_dims.size(), dst_dims.size()); i++) {
            CPU_NODE_ASSERT(out_dims[i] == dst_dims[i], "gets incorrect number of output dimensions!");
        }
    }
}

inline void Reduce::set_reduce_dim_flags() {
    size_t dims_size = src_dims.size();
    if (dims_size == 5) {
        SET_SRC_DIM_VALUE(src_dims[0], src_dims[1], src_dims[2], src_dims[3], src_dims[4]);
        SET_DST_DIM_VALUE(process_dst_dims[0],
                          process_dst_dims[1],
                          process_dst_dims[2],
                          process_dst_dims[3],
                          process_dst_dims[4]);
    } else if (dims_size == 4) {
        SET_SRC_DIM_VALUE(src_dims[0], src_dims[1], 1, src_dims[2], src_dims[3]);
        SET_DST_DIM_VALUE(process_dst_dims[0], process_dst_dims[1], 1, process_dst_dims[2], process_dst_dims[3]);
    } else if (dims_size == 3) {
        SET_SRC_DIM_VALUE(1, src_dims[0], 1, src_dims[1], src_dims[2]);
        SET_DST_DIM_VALUE(1, process_dst_dims[0], 1, process_dst_dims[1], process_dst_dims[2]);
    } else if (dims_size == 2) {
        SET_SRC_DIM_VALUE(1, 1, 1, src_dims[0], src_dims[1]);
        SET_DST_DIM_VALUE(1, 1, 1, process_dst_dims[0], process_dst_dims[1]);
    } else {
        SET_SRC_DIM_VALUE(1, src_dims[0], 1, 1, 1);
        SET_DST_DIM_VALUE(1, process_dst_dims[0], 1, 1, 1);
    }

    // Depthwise fusion can be computed like eltwise fusion without broadcast, if is_depthwise_compatible is true.
    bool is_depthwise_compatible = dims_size > 1 && process_dst_dims[1] == OC * OD * OH * OW;
    jcp.fuse_broadcast = jcp.layout == ReduceLayoutType::reduce_ncsp && !is_depthwise_compatible;

    // must be done before the following dimension change
    if (is_hybrid_layout) {
        create_hybrid_working_memory();
    }

    // Reducing a dimesion in nspc layout can be treated as reducing another dimension in ncsp layout,
    // eg. reducing C in nspc can be treated as reducing W in ncsp layout, so that the routine reduce_PLN can be reused.
    // nspc -- ncsp
    //    D -- C
    //    H -- D
    //    W -- H
    //    C -- W
    if (layout == ReduceLayoutType::reduce_nspc) {
        size_t ITmp = IC;
        IC = ID;
        ID = IH;
        IH = IW;
        IW = ITmp;
        size_t OTmp = OC;
        OC = OD;
        OD = OH;
        OH = OW;
        OW = OTmp;
    }

    ReduceN = IB != OB && OB == 1;
    ReduceC = IC != OC && OC == 1;
    ReduceD = ID != OD && OD == 1;
    ReduceH = IH != OH && OH == 1;
    ReduceW = IW != OW && OW == 1;

    // suit for parallel
    if (ReduceH && IW == 1) {
        ReduceW = true;
    }
    if (ReduceC && ReduceH && ID == 1) {
        ReduceD = true;
    }

    // must be done after the above dimension change
    create_opt_working_memory();

    ReduceAll_opt =
        layout == ReduceLayoutType::reduce_blocked && support_split && ReduceC && ReduceD && ReduceH && ReduceW;
    if (!set_use_aux_kernel) {
        use_aux_kernel = (ReduceDH_opt || ReduceCDW_opt || ReduceAll_opt) && precision_change;
        set_use_aux_kernel = true;
    }
}

inline void Reduce::reduce_ref(const float* in_ptr, float* out_ptr) {
    switch (algorithm) {
    case Algorithm::ReduceAnd:
        reduce_ref_process(in_ptr, out_ptr, 1, [](float x, float y) -> float {
            return static_cast<float>((x != 0.0F) && (y) != 0.0F);
        });
        break;
    case Algorithm::ReduceL1:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float old, float y) -> float {
            return old + (y >= 0 ? y : -y);
        });
        break;
    case Algorithm::ReduceL2:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float old, float y) -> float {
            return old + y * y;
        });
        break;
    case Algorithm::ReduceLogSum:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float x, float y) -> float {
            return x + y;
        });
        break;
    case Algorithm::ReduceLogSumExp:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float old, float y) -> float {
            return old + expf(y);
        });
        break;
    case Algorithm::ReduceMax:
        reduce_ref_process(in_ptr, out_ptr, std::numeric_limits<float>::lowest(), [](float x, float y) -> float {
            return std::max(x, y);
        });
        break;
    case Algorithm::ReduceMean:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float x, float y) -> float {
            return x + y;
        });
        break;
    case Algorithm::ReduceMin:
        reduce_ref_process(in_ptr, out_ptr, std::numeric_limits<float>::infinity(), [](float x, float y) -> float {
            return std::min(x, y);
        });
        break;
    case Algorithm::ReduceOr:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float x, float y) -> float {
            return static_cast<float>((x != 0.0F) || (y) != 0.0F);
        });
        break;
    case Algorithm::ReduceProd:
        reduce_ref_process(in_ptr, out_ptr, 1, [](float x, float y) -> float {
            return x * y;
        });
        break;
    case Algorithm::ReduceSum:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float x, float y) -> float {
            return x + y;
        });
        break;
    case Algorithm::ReduceSumSquare:
        reduce_ref_process(in_ptr, out_ptr, 0, [](float old, float y) -> float {
            return old + y * y;
        });
        break;
    default:
        CPU_NODE_THROW("gets unsupported reduce mode.");
    }
}

int64_t Reduce::i64_init_value() const {
    switch (algorithm) {
    case Algorithm::ReduceProd:
        return 1;
    case Algorithm::ReduceSum:
        return 0;
    case Algorithm::ReduceMax:
        return std::numeric_limits<int64_t>::lowest();
    case Algorithm::ReduceMin:
        return std::numeric_limits<int64_t>::max();
    default:
        CPU_NODE_THROW("gets unsupported reduce mode for i64.");
    }
}

inline void Reduce::reduce_ref_i64(const int64_t* in_ptr, int64_t* out_ptr) {
    // Overflow wraps around (two's complement, as in PyTorch); computed in uint64 to avoid signed-overflow UB.
    const int64_t init = i64_init_value();
    switch (algorithm) {
    case Algorithm::ReduceProd:
        reduce_ref_process<int64_t>(in_ptr, out_ptr, init, [](int64_t x, int64_t y) {
            return static_cast<int64_t>(static_cast<uint64_t>(x) * static_cast<uint64_t>(y));
        });
        break;
    case Algorithm::ReduceSum:
        reduce_ref_process<int64_t>(in_ptr, out_ptr, init, [](int64_t x, int64_t y) {
            return static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y));
        });
        break;
    case Algorithm::ReduceMax:
        reduce_ref_process<int64_t>(in_ptr, out_ptr, init, [](int64_t x, int64_t y) {
            return std::max(x, y);
        });
        break;
    case Algorithm::ReduceMin:
        reduce_ref_process<int64_t>(in_ptr, out_ptr, init, [](int64_t x, int64_t y) {
            return std::min(x, y);
        });
        break;
    default:
        CPU_NODE_THROW("gets unsupported reduce mode for i64.");
    }
}

template <typename T>
void Reduce::reduce_ref_process(const T* in_ptr,
                                T* out_ptr,
                                std::type_identity_t<T> init_value,
                                std::type_identity_t<std::function<T(T, T)>> func) {
    size_t work_amount_dst = 1;
    size_t reduced_dims_work_amount = 1;
    for (size_t process_dst_dim : process_dst_dims) {
        work_amount_dst *= process_dst_dim;
    }
    for (size_t src_dim : src_dims) {
        reduced_dims_work_amount *= src_dim;
    }
    reduced_dims_work_amount /= work_amount_dst;

    VectorDims src_strides(src_dims.size(), 1);
    // The wrappers only map logical indices to element offsets, so the precision does not matter. Describe the data as
    // f32, because oneDNN has no i64 data type.
    const auto src_desc = MemoryDescUtils::convertToDnnlMemoryDesc(
        getSrcMemoryAtPort(REDUCE_DATA)->getDescPtr()->cloneWithNewPrecision(ov::element::f32));
    const dnnl::impl::memory_desc_wrapper src_wrapper(src_desc->getDnnlDesc().get());
    const auto dst_desc = MemoryDescUtils::convertToDnnlMemoryDesc(
        getDstMemoryAtPort(0)->getDescPtr()->cloneWithNewPrecision(ov::element::f32));
    const dnnl::impl::memory_desc_wrapper dst_wrapper(dst_desc->getDnnlDesc().get());
    // Iterate logical dimensions, excluding channel padding for blocked layouts.
    for (size_t axis = src_dims.size() - 1; axis > 0; --axis) {
        src_strides[axis - 1] = src_strides[axis] * src_dims[axis];
    }
    parallel_nt(0, [&](const int ithr, const int nthr) {
        int j = 0;
        size_t i = 0;
        size_t start = 0;
        size_t end = 0;
        VectorDims dst_counters(process_dst_dims.size(), 0);
        splitter(work_amount_dst, nthr, ithr, start, end);
        for (j = process_dst_dims.size() - 1, i = start; j >= 0; j--) {
            dst_counters[j] = i % process_dst_dims[j];
            i /= process_dst_dims[j];
        }
        for (size_t src_idx = 0, dst_idx = start; dst_idx < end; ++dst_idx) {
            T reduce_prod = init_value;
            bool update_idx = true;
            VectorDims src_counters = dst_counters;
            for (i = 0; i < reduced_dims_work_amount; ++i) {
                if (update_idx) {
                    src_idx = 0;
                    for (j = 0; j < static_cast<int>(src_dims.size()); ++j) {
                        src_idx += (src_counters[j] % src_dims[j]) * src_strides[j];
                    }
                    update_idx = false;
                }
                const size_t offset = src_wrapper.off_l(src_idx);
                reduce_prod = func(reduce_prod, in_ptr[offset]);
                for (j = axes_for_reduction.size() - 1; j >= 0; j--) {
                    src_counters[axes_for_reduction[j]]++;
                    if (src_counters[axes_for_reduction[j]] < src_dims[axes_for_reduction[j]]) {
                        src_idx += src_strides[axes_for_reduction[j]];
                        break;
                    }
                    src_counters[axes_for_reduction[j]] = 0;
                    update_idx = true;
                }
            }
            out_ptr[dst_wrapper.off_l(dst_idx)] = reduce_prod;
            for (j = process_dst_dims.size() - 1; j >= 0; j--) {
                dst_counters[j]++;
                if (dst_counters[j] < process_dst_dims[j]) {
                    break;
                }
                dst_counters[j] = 0;
            }
        }
    });

    if constexpr (std::is_same_v<T, float>) {
        reduce_ref_map(out_ptr, work_amount_dst, reduced_dims_work_amount);
    }
}

inline void Reduce::reduce_ref_map(float* out_ptr, size_t work_amount_dst, size_t reduced_dims_work_amount) {
    const auto& cpu_parallel = context->getCpuParallel();
    const auto dst_desc = MemoryDescUtils::convertToDnnlMemoryDesc(getDstMemoryAtPort(0)->getDescPtr());
    const dnnl::impl::memory_desc_wrapper dst_wrapper(dst_desc->getDnnlDesc().get());
    switch (algorithm) {
    case Algorithm::ReduceAnd:
    case Algorithm::ReduceL1:
    case Algorithm::ReduceMax:
    case Algorithm::ReduceMin:
    case Algorithm::ReduceOr:
    case Algorithm::ReduceProd:
    case Algorithm::ReduceSum:
    case Algorithm::ReduceSumSquare:
        break;
    case Algorithm::ReduceL2:
        cpu_parallel->parallel_for(work_amount_dst, [&](size_t i) {
            const auto offset = dst_wrapper.off_l(i);
            out_ptr[offset] = std::sqrt(out_ptr[offset]);
        });
        break;
    case Algorithm::ReduceLogSum:
    case Algorithm::ReduceLogSumExp:
        cpu_parallel->parallel_for(work_amount_dst, [&](size_t i) {
            const auto offset = dst_wrapper.off_l(i);
            out_ptr[offset] = logf(out_ptr[offset]);
        });
        break;
    case Algorithm::ReduceMean:
        cpu_parallel->parallel_for(work_amount_dst, [&](size_t i) {
            out_ptr[dst_wrapper.off_l(i)] /= reduced_dims_work_amount;
        });
        break;
    default:
        CPU_NODE_THROW("gets unsupported reduce mode.");
    }
}

void Reduce::setPostOps(dnnl::primitive_attr& attr, const VectorDims& postOpDims, [[maybe_unused]] bool initWeights) {
    dnnl::post_ops ops;
    postOpsDataPtrs.clear();
    for (auto& node : fusedWith) {
        int channelAxis = 1;

        auto* fakeQuantizeNode = dynamic_cast<FakeQuantize*>(node.get());
        if (fakeQuantizeNode) {
            fakeQuantizeNode->appendPostOps(ops, {}, postOpsDataPtrs, channelAxis);
            continue;
        }

        auto* eltwiseNode = dynamic_cast<Eltwise*>(node.get());
        if (eltwiseNode) {
            eltwiseNode->appendPostOps(ops, postOpDims, postOpsDataPtrs, getFusingAxis());
            continue;
        }
        CPU_NODE_THROW("Fusing of ",
                       NameFromType(node->getType()),
                       " operation to ",
                       NameFromType(this->getType()),
                       " node is not implemented");
    }

    attr.set_post_ops(ops);
}

void Reduce::setJITBeyond5D() {
    jit_beyond_5D = false;
    if (getInputShapeAtPort(REDUCE_DATA).getRank() > 5) {
        for (auto& axis : raw_axes) {
            if (axis < 0) {
                axis += static_cast<int>(getInputShapeAtPort(REDUCE_DATA).getRank());
            }
        }

        if (raw_axes.size() <= 1) {
            jit_beyond_5D = true;
        } else {
            for (size_t i = 1; i < raw_axes.size(); i++) {
                if (raw_axes[i] != raw_axes[i - 1] + 1) {
                    jit_beyond_5D = false;
                    break;
                }
                jit_beyond_5D = true;
            }
        }
    }
}

std::vector<int> Reduce::update_src_dims() {
    std::vector<int> reduce_axes = raw_axes;

    if (reduce_axes.empty()) {
        return reduce_axes;
    }

    size_t axis_dim = 1;
    size_t outer_dim = 1;
    size_t inner_dim = 1;
    int outer_end = reduce_axes[0];
    int inner_start = reduce_axes[reduce_axes.size() - 1];
    for (size_t i = 0; i < src_dims.size(); i++) {
        if (static_cast<int>(i) < outer_end) {
            outer_dim *= src_dims[i];
        } else if (static_cast<int>(i) > inner_start) {
            inner_dim *= src_dims[i];
        } else {
            axis_dim *= src_dims[i];
        }
    }

    reduce_axes.clear();
    reduce_axes.push_back(1);

    src_dims.clear();
    src_dims.push_back(outer_dim);
    src_dims.push_back(axis_dim);
    src_dims.push_back(inner_dim);

    return reduce_axes;
}

bool Reduce::canApplyJIT(const ov::element::Type& input_prec, const ov::element::Type& output_prec) const {
    static const ov::element::Type supportedPrecisions[] =
        {ov::element::f32, ov::element::f16, ov::element::bf16, ov::element::i32, ov::element::i8, ov::element::u8};

    return ov::with_cpu_x86_avx2() && (getInputShapeAtPort(REDUCE_DATA).getRank() <= 5 || jit_beyond_5D) &&
           std::find(std::begin(supportedPrecisions), std::end(supportedPrecisions), input_prec) !=
               std::end(supportedPrecisions) &&
           std::find(std::begin(supportedPrecisions), std::end(supportedPrecisions), output_prec) !=
               std::end(supportedPrecisions);
}

int Reduce::getFusingAxis() const {
    int channelAxis = 1;
    if (!keep_dims) {
        for (const auto& raw_axis : raw_axes) {
            int axis =
                raw_axis >= 0 ? raw_axis : raw_axis + static_cast<int>(getInputShapeAtPort(REDUCE_DATA).getRank());
            if (axis == 1) {
                // channel axis has been reduced and doesn't exist any more
                channelAxis = -1;
                break;
            }
            if (axis == 0) {
                channelAxis = 0;
            }
        }
    }
    return channelAxis;
}

bool Reduce::canFuse(const NodePtr& node) const {
    ov::element::Type input_prec = getOriginalInputPrecisionAtPort(REDUCE_DATA);
    ov::element::Type output_prec = getOriginalOutputPrecisionAtPort(0);
    if (!canApplyJIT(input_prec, output_prec) || jit_beyond_5D || algorithm == Algorithm::ReduceAnd ||
        algorithm == Algorithm::ReduceOr) {
        return false;
    }

    return canFuseSimpleOperation(node);
}

bool Reduce::created() const {
    return getType() == Type::Reduce;
}

}  // namespace ov::intel_cpu::node
