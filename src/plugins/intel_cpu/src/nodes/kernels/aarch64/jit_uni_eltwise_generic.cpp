// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "jit_uni_eltwise_generic.hpp"

#include <xbyak_aarch64/xbyak_aarch64_adr.h>
#include <xbyak_aarch64/xbyak_aarch64_gen.h>
#include <xbyak_aarch64/xbyak_aarch64_label.h>
#include <xbyak_aarch64/xbyak_aarch64_reg.h>

#include <cpu/aarch64/cpu_isa_traits.hpp>
#include <cpu/aarch64/jit_generator.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <set>
#include <utility>
#include <vector>

#include "cpu_types.h"
#include "emitters/plugin/aarch64/jit_eltwise_emitters.hpp"
#include "emitters/plugin/aarch64/jit_emitter.hpp"
#include "nodes/executors/eltwise_config.hpp"
#include "nodes/kernels/jit_eltwise_common.hpp"
#include "openvino/cc/selective_build.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "selective_build.h"

namespace ov::intel_cpu {
namespace aarch64 {

using namespace Xbyak_aarch64;
using namespace dnnl::impl::cpu;
using namespace dnnl::impl::cpu::aarch64;

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
jit_uni_eltwise_generic<isa>::jit_uni_eltwise_generic(jit_eltwise_params jep,
                                                      std::vector<EltwiseData> eltwise_data,
                                                      std::vector<ov::intel_cpu::Type> ops_list,
                                                      dnnl::post_ops post_ops)
    : jit_uni_eltwise_kernel(std::move(jep)),
      jit_generator_t(),
      eltwise_data_(std::move(eltwise_data)),
      ops_list_(std::move(ops_list)),
      post_ops_(std::move(post_ops)) {}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_uni_eltwise_generic<isa>::generate() {
    preamble();

    // The list is shared by all ARM64 eltwise algorithms
    // Operation specific restrictions are being checked by the executor
    static const std::vector<element::Type> exec_precisions_priority = {
        element::i8,
        element::u8,
        element::i32,
        element::f16,
        element::f32,
    };
    const auto exec_prc = eltwise_precision_helper::get_precision(jep_.inputs_number,
                                                                  jep_.src_prc,
                                                                  eltwise_data_,
                                                                  exec_precisions_priority);

    eltwise_emitter = create_eltwise_emitter(eltwise_data_.front(), exec_prc);
    for (size_t i = 1; i < eltwise_data_.size(); ++i) {
        post_op_emitters.push_back(create_eltwise_emitter(eltwise_data_[i], exec_prc));
    }

    const auto& jep = jep_;

    XReg param2 = abi_param2;
    const int offset_count = jep.input_size - 1;

    // ptrs initializing
    if (jep.use_runtime_ptrs) {
        for (size_t i = 0; i < jep.inputs_number; i++) {
            ldr(start_to_offsets,
                ptr(reg_const_params,
                    static_cast<int32_t>(offsetof(jit_eltwise_call_args_ptrs, src_offsets) + i * sizeof(size_t))));
            ldr(get_src_reg(i),
                ptr(reg_const_params,
                    static_cast<int32_t>(offsetof(jit_eltwise_call_args_ptrs, src_ptr[0]) + i * sizeof(size_t))));
            XReg offset_reg = get_aux_gpr(0);  // X_TMP_0;
            XReg index_reg = get_aux_gpr(1);   // X_TMP_1;
            for (int j = 0; j < offset_count; j++) {
                ldr(offset_reg, ptr(start_to_offsets, static_cast<int32_t>(j * sizeof(size_t))));
                ldr(index_reg, ptr(reg_indexes, static_cast<int32_t>(j * sizeof(size_t))));
                madd(get_src_reg(i), offset_reg, index_reg, get_src_reg(i));
            }
        }

        ldr(start_to_offsets,
            ptr(reg_const_params, static_cast<int32_t>(offsetof(jit_eltwise_call_args_ptrs, dst_offsets))));
        ldr(reg_dst, ptr(reg_const_params, static_cast<int32_t>(offsetof(jit_eltwise_call_args_ptrs, dst_ptr))));
        XReg offset_reg = get_aux_gpr(0);  // X_TMP_0;
        XReg index_reg = get_aux_gpr(1);   // X_TMP_1;
        for (int j = 0; j < offset_count; j++) {
            ldr(offset_reg, ptr(start_to_offsets, static_cast<int32_t>(j * sizeof(size_t))));
            ldr(index_reg, ptr(reg_indexes, static_cast<int32_t>(j * sizeof(size_t))));
            madd(reg_dst, offset_reg, index_reg, reg_dst);
        }

        mov(reg_oc_off, 0);

        ldr(reg_work_amount,
            ptr(reg_const_params, static_cast<int32_t>(offsetof(jit_eltwise_call_args_ptrs, work_amount))));
    } else {
        auto init_ptrs_with_offsets = [this, offset_count, param2](XReg pointer, const std::vector<size_t>& offsets) {
            for (int j = 0; j < offset_count; j++) {
                if (jep_.dims[j] != 1 && offsets[j] != 0) {
                    XReg offset_reg(get_aux_gpr(0));
                    mov(offset_reg, offsets[j]);

                    XReg index_reg(get_aux_gpr(1));
                    ldr(index_reg, ptr(param2, static_cast<int32_t>(j * sizeof(size_t))));
                    madd(pointer, offset_reg, index_reg, pointer);
                }
            }
        };

        for (size_t i = 0; i < jep.inputs_number; i++) {
            ldr(get_src_reg(i),
                ptr(param1, static_cast<int32_t>(offsetof(jit_eltwise_call_args_ptrs, src_ptr) + i * sizeof(size_t))));
            init_ptrs_with_offsets(get_src_reg(i), jep.src_offsets[i]);
        }

        ldr(reg_dst, ptr(reg_const_params, static_cast<int32_t>(offsetof(jit_eltwise_call_args_ptrs, dst_ptr))));
        init_ptrs_with_offsets(reg_dst, jep.dst_offsets);

        mov(reg_oc_off, 0);
        init_ptrs_with_offsets(reg_oc_off, jep.oc_offsets);

        mov(reg_work_amount, jep.work_amount);
    }

    Label unroll_loop_label;
    Label unroll_loop_end_label;
    Label main_loop_label;
    Label main_loop_end_label;
    Label tail_loop_label;
    Label tail_loop_end_label;

    for (size_t i = 0; i < jep.inputs_number; i++) {
        if (jep.src_size[i] == 1) {
            load_vector(get_vmm_reg(i), get_src_reg(i), jep.src_prc[i], exec_prc, true);
        }
    }

    size_t min_src_size = jep.dst_size;
    for (size_t i = 0; i < jep.inputs_number; i++) {
        if (jep.src_size[i] != 1) {
            min_src_size = std::min(min_src_size, jep.src_size[i]);
        }
    }
    if (jep_.oc_size > 1) {
        min_src_size = std::min(min_src_size, jep_.oc_size);
    }

    if (min_src_size != jep.dst_size) {
        bool is_valid_configuration = true;
        if (jep.dst_size % min_src_size != 0) {
            is_valid_configuration = false;
        }

        for (size_t i = 0; i < jep.inputs_number; i++) {
            if (jep.src_size[i] != 1 && jep.src_size[i] != min_src_size && jep.src_size[i] != jep.dst_size) {
                is_valid_configuration = false;
            }
        }

        if (jep.oc_size > 1 && jep.oc_size != min_src_size && jep.oc_size != jep.dst_size) {
            is_valid_configuration = false;
        }

        OPENVINO_ASSERT(is_valid_configuration, "Eltwise jitter has invalid configuration for Eltwise node");

        L(unroll_loop_label);
        {
            const size_t loop_step = min_src_size;
            const size_t vec_step = cpu_isa_traits<isa>::vlen / exec_prc.size();

            cmp(reg_work_amount, loop_step);
            b(LO, unroll_loop_end_label);

            for (size_t j = 0; j < min_src_size / vec_step; j++) {
                for (size_t i = 0; i < jep.inputs_number; i++) {
                    if (jep.src_size[i] != 1) {
                        load_vector(get_vmm_reg(i),
                                    get_src_reg(i),
                                    jep.src_prc[i],
                                    exec_prc,
                                    false,
                                    j * vec_step * jep.src_prc[i].size());
                    }
                }

                compute_eltwise_op();

                apply_post_ops();

                store_vector(reg_dst, vmm_dst, exec_prc, jep.dst_prc, j * vec_step * jep.dst_prc.size());
            }

            size_t tail_start = min_src_size - min_src_size % vec_step;
            for (size_t j = tail_start; j < min_src_size; j++) {
                for (size_t i = 0; i < jep.inputs_number; i++) {
                    if (jep.src_size[i] != 1) {
                        load_scalar(get_scl_reg(i),
                                    get_src_reg(i),
                                    jep.src_prc[i],
                                    exec_prc,
                                    j * jep.src_prc[i].size());
                    }
                }

                compute_eltwise_op();

                apply_post_ops();

                SReg sc_dst_reg{vmm_dst.getIdx()};
                store_scalar(reg_dst, sc_dst_reg, exec_prc, jep.dst_prc, j * jep.dst_prc.size());
            }

            for (size_t i = 0; i < jep.inputs_number; i++) {
                if (jep.src_size[i] == jep.dst_size) {
                    add(get_src_reg(i), get_src_reg(i), jep.src_prc[i].size() * loop_step);
                }
            }

            add(reg_dst, reg_dst, jep.dst_prc.size() * loop_step);
            sub(reg_work_amount, reg_work_amount, loop_step);
            if (jep_.oc_size > 1 && jep_.oc_size != min_src_size) {
                add(reg_oc_off, reg_oc_off, loop_step * sizeof(float));
            }

            b(AL, unroll_loop_label);
        }

        L(unroll_loop_end_label);
    }

    if (min_src_size == jep.dst_size) {
        L(main_loop_label);
        {
            const size_t vlen = cpu_isa_traits<isa>::vlen;
            const size_t exec_prc_size = exec_prc.size();
            const size_t loop_step = vlen / exec_prc_size;

            cmp(reg_work_amount, loop_step);
            b(LO, main_loop_end_label);

            for (size_t i = 0; i < jep.inputs_number; i++) {
                if (jep.src_size[i] != 1) {
                    load_vector(get_vmm_reg(i), get_src_reg(i), jep.src_prc[i], exec_prc, false);
                }
            }

            compute_eltwise_op();

            apply_post_ops();

            store_vector(reg_dst, vmm_dst, exec_prc, jep.dst_prc);

            for (size_t i = 0; i < jep.inputs_number; i++) {
                if (jep.src_size[i] != 1) {
                    add(get_src_reg(i), get_src_reg(i), jep.src_prc[i].size() * loop_step);
                }
            }

            add(reg_dst, reg_dst, jep.dst_prc.size() * loop_step);
            sub(reg_work_amount, reg_work_amount, loop_step);
            if (jep_.oc_size > 1) {
                add(reg_oc_off, reg_oc_off, loop_step * sizeof(float));
            }

            b(AL, main_loop_label);
        }
        L(main_loop_end_label);
    }

    L(tail_loop_label);
    {
        const size_t loop_step = 1;

        cmp(reg_work_amount, 0x0);
        b(EQ, tail_loop_end_label);

        for (size_t i = 0; i < jep.inputs_number; i++) {
            if (jep.src_size[i] != 1) {
                load_scalar(get_scl_reg(i), get_src_reg(i), jep.src_prc[i], exec_prc);
            }
        }

        compute_eltwise_op();

        apply_post_ops();

        SReg sc_dst_reg{vmm_dst.getIdx()};
        store_scalar(reg_dst, sc_dst_reg, exec_prc, jep.dst_prc);

        for (size_t i = 0; i < jep.inputs_number; i++) {
            if (jep.src_size[i] != 1) {
                add(get_src_reg(i), get_src_reg(i), jep.src_prc[i].size() * loop_step);
            }
        }

        add(reg_dst, reg_dst, jep.dst_prc.size() * loop_step);
        sub(reg_work_amount, reg_work_amount, loop_step);
        if (jep_.oc_size > 1) {
            add(reg_oc_off, reg_oc_off, loop_step * sizeof(float));
        }

        b(AL, tail_loop_label);
    }
    L(tail_loop_end_label);

    postamble();

    eltwise_emitter->emit_data();
    for (auto& post_op_emitter : post_op_emitters) {
        post_op_emitter->emit_data();
    }
}

namespace utils {
template <typename T1, typename T2>
void load_vector(const T1& data_lane,
                 const T2& data_lanes,
                 const Xbyak_aarch64::XReg& ptr_reg,
                 const int64_t offset,
                 const bool broadcast,
                 jit_generator_t* h,
                 const size_t lane_count = 0) {
    if (broadcast) {
        if (offset == 0) {
            h->ld1r(data_lane, ptr(ptr_reg));
        } else {
            h->add_imm(h->X_DEFAULT_ADDR, ptr_reg, offset, h->X_TMP_0);
            h->ld1r(data_lane, ptr(h->X_DEFAULT_ADDR));
        }
    } else {
        if (lane_count == 0) {
            if (offset == 0) {
                h->ld1(data_lanes, ptr(ptr_reg));
            } else {
                h->add_imm(h->X_DEFAULT_ADDR, ptr_reg, offset, h->X_TMP_0);
                h->ld1(data_lanes, ptr(h->X_DEFAULT_ADDR));
            }
        } else {
            for (size_t lane = 0; lane < lane_count; ++lane) {
                const auto lane_offset = offset + static_cast<int64_t>(lane);
                if (lane_offset == 0) {
                    h->ld1(data_lane[static_cast<int>(lane)], ptr(ptr_reg));
                } else {
                    h->add_imm(h->X_DEFAULT_ADDR, ptr_reg, lane_offset, h->X_TMP_0);
                    h->ld1(data_lane[static_cast<int>(lane)], ptr(h->X_DEFAULT_ADDR));
                }
            }
        }
    }
}

}  // namespace utils

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_uni_eltwise_generic<isa>::load_vector(const TReg& data,
                                               const XReg& ptr_reg,
                                               const ov::element::Type& src_prc,
                                               const ov::element::Type& dst_prc,
                                               const bool broadcast,
                                               const int32_t ptr_offset) {
    switch (src_prc) {
    case ov::element::f16: {
        utils::load_vector(data.h, data.h4, ptr_reg, ptr_offset, broadcast, this);
        break;
    }
    case ov::element::f32:
    case ov::element::i32: {
        if (broadcast) {
            jit_generator_t::uni_ld1rw(data.s, ptr_reg, ptr_offset);
        } else {
            jit_generator_t::uni_ldr(data, ptr_reg, ptr_offset);
        }
        break;
    }
    case ov::element::i8:
    case ov::element::u8: {
        if (src_prc == dst_prc) {
            utils::load_vector(data.b, data.b16, ptr_reg, ptr_offset, broadcast, this);
            break;
        }

        // Stability-first: always lane-wise for i8/u8 to avoid crossing boundaries in tails.
        const size_t lane_count = cpu_isa_traits<isa>::vlen / dst_prc.size();
        utils::load_vector(data.b, data.s, ptr_reg, ptr_offset, broadcast, this, lane_count);

        if (src_prc == ov::element::i8) {
            sshll(data.h8, data.b8, 0);
            sshll(data.s4, data.h4, 0);
        } else {
            ushll(data.h8, data.b8, 0);
            ushll(data.s4, data.h4, 0);
        }
        break;
    }
    default: {
        OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " + dst_prc.to_string());
    }
    }

    if (dst_prc != src_prc) {
        switch (dst_prc) {
        case ov::element::i32:
            switch (src_prc) {
            case ov::element::f16:
                fcvtl(data.s4, data.h4);
                fcvtzs(data.s, data.s);
                break;
            case ov::element::i8:
            case ov::element::u8:
                // Byte inputs have already been widened to i32 above.
                break;
            default:
                OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " +
                               dst_prc.to_string());
            }
            break;
        case ov::element::f32:
            switch (src_prc) {
            case ov::element::f16: {
                fcvtl(data.s4, data.h4);
                break;
            }
            case ov::element::i32:
            case ov::element::i8: {
                scvtf(data.s, data.s);
                break;
            }
            case ov::element::u8: {
                ucvtf(data.s, data.s);
                break;
            }
            default:
                OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " +
                               dst_prc.to_string());
            }
            break;
        default:
            OPENVINO_THROW("dst_prc " + dst_prc.to_string() + " is not supported, src_prc is " + src_prc.to_string());
        }
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_uni_eltwise_generic<isa>::load_scalar(const SReg& data,
                                               const XReg& ptr,
                                               const ov::element::Type& src_prc,
                                               const ov::element::Type& dst_prc,
                                               const int32_t ptr_offset) {
    switch (src_prc) {
    case ov::element::f16: {
        ldr(Xbyak_aarch64::HReg(data.getIdx()), Xbyak_aarch64::ptr(ptr, ptr_offset));
        break;
    }
    case ov::element::f32:
    case ov::element::i32: {
        ldr(data, Xbyak_aarch64::ptr(ptr, ptr_offset));
        break;
    }
    case ov::element::i8: {
        ldr(Xbyak_aarch64::BReg(data.getIdx()), Xbyak_aarch64::ptr(ptr, ptr_offset));

        if (src_prc == dst_prc) {
            break;
        }

        // scalar is loaded, operates with vector
        TReg vec(data.getIdx());
        sshll(vec.h8, vec.b8, 0);
        sshll(vec.s4, vec.h4, 0);
        break;
    }
    case ov::element::u8: {
        ldr(Xbyak_aarch64::BReg(data.getIdx()), Xbyak_aarch64::ptr(ptr, ptr_offset));

        if (src_prc == dst_prc) {
            break;
        }

        // scalar is loaded, operates with vector
        TReg vec(data.getIdx());
        ushll(vec.h8, vec.b8, 0);
        ushll(vec.s4, vec.h4, 0);
        break;
    }
    default: {
        OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " + dst_prc.to_string());
    }
    }

    if (dst_prc != src_prc) {
        switch (dst_prc) {
        case ov::element::i32:
            switch (src_prc) {
            case ov::element::f16:
                fcvt(Xbyak_aarch64::SReg(data.getIdx()), Xbyak_aarch64::HReg(data.getIdx()));
                fcvtzs(data, data);
                break;
            case ov::element::i8:
            case ov::element::u8:
                // Byte inputs have already been widened to i32 above.
                break;
            default:
                OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " +
                               dst_prc.to_string());
            }
            break;
        case ov::element::f32:
            switch (src_prc) {
            case ov::element::f16: {
                fcvt(Xbyak_aarch64::SReg(data.getIdx()), Xbyak_aarch64::HReg(data.getIdx()));
                break;
            }
            case ov::element::i32:
            case ov::element::i8: {
                scvtf(Xbyak_aarch64::SReg(data.getIdx()), Xbyak_aarch64::SReg(data.getIdx()));
                break;
            }
            case ov::element::u8: {
                ucvtf(Xbyak_aarch64::SReg(data.getIdx()), Xbyak_aarch64::SReg(data.getIdx()));
                break;
            }
            default:
                OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " +
                               dst_prc.to_string());
            }
            break;
        default:
            OPENVINO_THROW("dst_prc " + dst_prc.to_string() + " is not supported, src_prc is " + src_prc.to_string());
        }
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_uni_eltwise_generic<isa>::store_vector(const XReg& ptr,
                                                const TReg& data,
                                                const ov::element::Type& src_prc,
                                                const ov::element::Type& dst_prc,
                                                const int32_t ptr_offset) {
    if (src_prc != dst_prc) {
        auto convert_from_f32_to_dst = [&]() {
            switch (dst_prc) {
            case ov::element::f16: {
                fcvtn(data.h4, data.s4);
                break;
            }
            case ov::element::i32: {
                fcvtns(data.s, data.s);
                break;
            }
            case ov::element::i8: {
                fcvtms(data.s, data.s);
                xtn(data.h4, data.s4);
                xtn(data.b8, data.h8);
                break;
            }
            case ov::element::u8: {
                fcvtmu(data.s, data.s);
                xtn(data.h4, data.s4);
                xtn(data.b8, data.h8);
                break;
            }
            default: {
                OPENVINO_THROW("dst_prc " + dst_prc.to_string() + " is not supported, src_prc is " +
                               src_prc.to_string());
            }
            }
        };

        switch (src_prc) {
        case ov::element::i32: {
            if (dst_prc == ov::element::i8) {
                xtn(data.h4, data.s4);
                xtn(data.b8, data.h8);
                break;
            }
            scvtf(data.s, data.s);
            if (dst_prc != ov::element::f32) {
                convert_from_f32_to_dst();
            }
            break;
        }
        case ov::element::f32: {
            convert_from_f32_to_dst();
            break;
        }
        default: {
            OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " + dst_prc.to_string());
        }
        }
    }

    switch (dst_prc) {
    case ov::element::f16: {
        str(Xbyak_aarch64::DReg(data.getIdx()), Xbyak_aarch64::ptr(ptr, ptr_offset));
        break;
    }
    case ov::element::f32:
    case ov::element::i32: {
        str(Xbyak_aarch64::QReg(data.getIdx()), Xbyak_aarch64::ptr(ptr, ptr_offset));
        break;
    }
    case ov::element::i8:
    case ov::element::u8: {
        // Safe path: always lane-wise for i8/u8
        const size_t lane_count = cpu_isa_traits<isa>::vlen / src_prc.size();
        auto data_bytes = data;
        for (size_t lane = 0; lane < lane_count; ++lane) {
            const auto lane_offset = ptr_offset + static_cast<int32_t>(lane);
            if (lane_offset == 0) {
                st1(data_bytes.b[static_cast<int>(lane)], Xbyak_aarch64::ptr(ptr));
            } else {
                add_imm(X_DEFAULT_ADDR, ptr, lane_offset, X_TMP_0);
                st1(data_bytes.b[static_cast<int>(lane)], Xbyak_aarch64::ptr(X_DEFAULT_ADDR));
            }
        }
        break;
    }
    default: {
        OPENVINO_THROW("dst_prc " + dst_prc.to_string() + " is not supported, src_ptr is " + src_prc.to_string());
    }
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_uni_eltwise_generic<isa>::store_scalar(const XReg& ptr,
                                                const SReg& data,
                                                const ov::element::Type& src_prc,
                                                const ov::element::Type& dst_prc,
                                                const int32_t ptr_offset) {
    if (src_prc != dst_prc) {
        auto convert_from_f32_to_dst = [&]() {
            switch (dst_prc) {
            case ov::element::f16: {
                fcvt(Xbyak_aarch64::HReg(data.getIdx()), data);
                break;
            }
            case ov::element::i32: {
                fcvtns(data, data);
                break;
            }
            case ov::element::i8: {
                TReg vec_data(data.getIdx());
                fcvtms(vec_data.s, vec_data.s);
                xtn(vec_data.h4, vec_data.s4);
                xtn(vec_data.b8, vec_data.h8);
                break;
            }
            case ov::element::u8: {
                TReg vec_data(data.getIdx());
                fcvtmu(vec_data.s, vec_data.s);
                xtn(vec_data.h4, vec_data.s4);
                xtn(vec_data.b8, vec_data.h8);
                break;
            }
            default: {
                OPENVINO_THROW("dst_prc " + dst_prc.to_string() + " is not supported, src_prc is " +
                               src_prc.to_string());
            }
            }
        };

        switch (src_prc) {
        case ov::element::i32: {
            if (dst_prc == ov::element::i8) {
                TReg vec_data(data.getIdx());
                xtn(vec_data.h4, vec_data.s4);
                xtn(vec_data.b8, vec_data.h8);
                break;
            }
            scvtf(data, data);
            if (dst_prc != ov::element::f32) {
                convert_from_f32_to_dst();
            }
            break;
        }
        case ov::element::f32: {
            convert_from_f32_to_dst();
            break;
        }
        default: {
            OPENVINO_THROW("src_prc " + src_prc.to_string() + " is not supported, dst_prc is " + dst_prc.to_string());
        }
        }
    }

    switch (dst_prc) {
    case ov::element::f16: {
        str(Xbyak_aarch64::HReg(data.getIdx()), Xbyak_aarch64::ptr(ptr, ptr_offset));
        break;
    }
    case ov::element::i32:
    case ov::element::f32: {
        str(data, Xbyak_aarch64::ptr(ptr, ptr_offset));
        break;
    }
    case ov::element::i8:
    case ov::element::u8: {
        str(Xbyak_aarch64::BReg(data.getIdx()), Xbyak_aarch64::ptr(ptr, ptr_offset));
        break;
    }
    default: {
        OPENVINO_THROW("dst_prc " + src_prc.to_string() + " is not supported, src_prc is " + src_prc.to_string());
    }
    }
}

struct EltwiseEmitterContext {
    std::shared_ptr<jit_emitter> emitter;
    dnnl::impl::cpu::aarch64::jit_generator_t* host;
    dnnl::impl::cpu::aarch64::cpu_isa_t host_isa;
    const EltwiseData& opData;
    ov::element::Type exec_prc;
};

template <typename T>
struct EltwiseEmitter {
    void operator()(EltwiseEmitterContext& ctx) {
        ctx.emitter = std::make_shared<T>(ctx.host, ctx.host_isa, ctx.exec_prc);
    }
};

template <>
struct EltwiseEmitter<jit_swish_emitter> {
    void operator()(EltwiseEmitterContext& ctx) {
        ctx.emitter = std::make_shared<jit_swish_emitter>(ctx.host, ctx.host_isa, ctx.opData.alpha, ctx.exec_prc);
    }
};

template <>
struct EltwiseEmitter<jit_elu_emitter> {
    void operator()(EltwiseEmitterContext& ctx) {
        ctx.emitter = std::make_shared<jit_elu_emitter>(ctx.host, ctx.host_isa, ctx.opData.alpha, ctx.exec_prc);
    }
};

template <>
struct EltwiseEmitter<jit_relu_emitter> {
    void operator()(EltwiseEmitterContext& ctx) {
        ctx.emitter = std::make_shared<jit_relu_emitter>(ctx.host, ctx.host_isa, ctx.opData.alpha, ctx.exec_prc);
    }
};

template <>
struct EltwiseEmitter<jit_clamp_emitter> {
    void operator()(EltwiseEmitterContext& ctx) {
        ctx.emitter = std::make_shared<jit_clamp_emitter>(ctx.host,
                                                          ctx.host_isa,
                                                          ctx.opData.alpha,
                                                          ctx.opData.beta,
                                                          ctx.exec_prc);
    }
};

template <>
struct EltwiseEmitter<jit_power_static_emitter> {
    void operator()(EltwiseEmitterContext& ctx) {
        ctx.emitter = std::make_shared<jit_power_static_emitter>(ctx.host,
                                                                 ctx.host_isa,
                                                                 ctx.opData.alpha,
                                                                 ctx.opData.beta,
                                                                 ctx.opData.gamma,
                                                                 ctx.exec_prc);
    }
};

template <>
struct EltwiseEmitter<jit_is_inf_emitter> {
    void operator()(EltwiseEmitterContext& ctx) {
        ctx.emitter = std::make_shared<jit_is_inf_emitter>(ctx.host,
                                                           ctx.host_isa,
                                                           ctx.opData.alpha,
                                                           ctx.opData.beta,
                                                           ctx.exec_prc);
    }
};

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
std::shared_ptr<jit_emitter> jit_uni_eltwise_generic<isa>::create_eltwise_emitter(const EltwiseData& data,
                                                                                  const ov::element::Type& exec_prec) {
    EltwiseEmitterContext ctx = {nullptr, this, isa, data, exec_prec};

    OV_SWITCH(
        intel_cpu,
        EltwiseEmitter,
        ctx,
        data.algo,
        OV_CASE(Algorithm::EltwiseAbs, ov::intel_cpu::aarch64::jit_abs_emitter),
        OV_CASE(Algorithm::EltwiseAdd, ov::intel_cpu::aarch64::jit_add_emitter),
        OV_CASE(Algorithm::EltwiseClamp, ov::intel_cpu::aarch64::jit_clamp_emitter),
        OV_CASE(Algorithm::EltwiseDivide, ov::intel_cpu::aarch64::jit_divide_emitter),
        OV_CASE(Algorithm::EltwiseElu, ov::intel_cpu::aarch64::jit_elu_emitter),
        OV_CASE(Algorithm::EltwiseEqual, ov::intel_cpu::aarch64::jit_equal_emitter),
        OV_CASE(Algorithm::EltwiseErf, ov::intel_cpu::aarch64::jit_erf_emitter),
        OV_CASE(Algorithm::EltwiseExp, ov::intel_cpu::aarch64::jit_exp_emitter),
        OV_CASE(Algorithm::EltwiseFloor, ov::intel_cpu::aarch64::jit_floor_emitter),
        OV_CASE(Algorithm::EltwiseFloorMod, ov::intel_cpu::aarch64::jit_floor_mod_emitter),
        OV_CASE(Algorithm::EltwiseCeiling, ov::intel_cpu::aarch64::jit_ceiling_emitter),
        OV_CASE(Algorithm::EltwiseNegative, ov::intel_cpu::aarch64::jit_negative_emitter),
        OV_CASE(Algorithm::EltwiseHsigmoid, ov::intel_cpu::aarch64::jit_hsigmoid_emitter),
        OV_CASE(Algorithm::EltwiseHswish, ov::intel_cpu::aarch64::jit_hswish_emitter),
        OV_CASE(Algorithm::EltwiseIsFinite, ov::intel_cpu::aarch64::jit_is_finite_emitter),
        OV_CASE(Algorithm::EltwiseIsInf, ov::intel_cpu::aarch64::jit_is_inf_emitter),
        OV_CASE(Algorithm::EltwiseLess, ov::intel_cpu::aarch64::jit_less_emitter),
        OV_CASE(Algorithm::EltwiseLessEqual, ov::intel_cpu::aarch64::jit_less_equal_emitter),
        OV_CASE(Algorithm::EltwiseLogicalAnd, ov::intel_cpu::aarch64::jit_logical_and_emitter),
        OV_CASE(Algorithm::EltwiseLogicalOr, ov::intel_cpu::aarch64::jit_logical_or_emitter),
        OV_CASE(Algorithm::EltwiseLogicalNot, ov::intel_cpu::aarch64::jit_logical_not_emitter),
        OV_CASE(Algorithm::EltwiseLogicalXor, ov::intel_cpu::aarch64::jit_logical_xor_emitter),
        OV_CASE(Algorithm::EltwiseBitwiseAnd, ov::intel_cpu::aarch64::jit_bitwise_and_emitter),
        OV_CASE(Algorithm::EltwiseBitwiseNot, ov::intel_cpu::aarch64::jit_bitwise_not_emitter),
        OV_CASE(Algorithm::EltwiseBitwiseOr, ov::intel_cpu::aarch64::jit_bitwise_or_emitter),
        OV_CASE(Algorithm::EltwiseBitwiseXor, ov::intel_cpu::aarch64::jit_bitwise_xor_emitter),
        OV_CASE(Algorithm::EltwiseIsNaN, ov::intel_cpu::aarch64::jit_is_nan_emitter),
        OV_CASE(Algorithm::EltwiseMaximum, ov::intel_cpu::aarch64::jit_maximum_emitter),
        OV_CASE(Algorithm::EltwiseMinimum, ov::intel_cpu::aarch64::jit_minimum_emitter),
        OV_CASE(Algorithm::EltwiseMish, ov::intel_cpu::aarch64::jit_mish_emitter),
        OV_CASE(Algorithm::EltwiseGeluErf, ov::intel_cpu::aarch64::jit_gelu_erf_emitter),
        OV_CASE(Algorithm::EltwiseGeluTanh, ov::intel_cpu::aarch64::jit_gelu_tanh_emitter),
        OV_CASE(Algorithm::EltwiseGreater, ov::intel_cpu::aarch64::jit_greater_emitter),
        OV_CASE(Algorithm::EltwiseGreaterEqual, ov::intel_cpu::aarch64::jit_greater_equal_emitter),
        OV_CASE(Algorithm::EltwiseMulAdd, ov::intel_cpu::aarch64::jit_mul_add_emitter),
        OV_CASE(Algorithm::EltwiseNotEqual, ov::intel_cpu::aarch64::jit_not_equal_emitter),
        OV_CASE(Algorithm::EltwiseMod, ov::intel_cpu::aarch64::jit_mod_emitter),
        OV_CASE(Algorithm::EltwiseMultiply, ov::intel_cpu::aarch64::jit_multiply_emitter),
        OV_CASE(Algorithm::EltwisePowerDynamic, jit_power_dynamic_emitter),
        OV_CASE(Algorithm::EltwisePowerStatic, ov::intel_cpu::aarch64::jit_power_static_emitter),
        OV_CASE(Algorithm::EltwisePrelu, ov::intel_cpu::aarch64::jit_prelu_emitter),
        OV_CASE(Algorithm::EltwiseRelu, ov::intel_cpu::aarch64::jit_relu_emitter),
        OV_CASE(Algorithm::EltwiseRoundHalfAwayFromZero, ov::intel_cpu::aarch64::jit_round_half_away_from_zero_emitter),
        OV_CASE(Algorithm::EltwiseRoundHalfToEven, ov::intel_cpu::aarch64::jit_round_half_to_even_emitter),
        OV_CASE(Algorithm::EltwiseSelect, ov::intel_cpu::aarch64::jit_select_emitter),
        OV_CASE(Algorithm::EltwiseSigmoid, ov::intel_cpu::aarch64::jit_sigmoid_emitter),
        OV_CASE(Algorithm::EltwiseSoftRelu, ov::intel_cpu::aarch64::jit_softplus_emitter),
        OV_CASE(Algorithm::EltwiseSoftSign, ov::intel_cpu::aarch64::jit_soft_sign_emitter),
        OV_CASE(Algorithm::EltwiseErfInv, ov::intel_cpu::aarch64::jit_erfinv_emitter),
        OV_CASE(Algorithm::EltwiseSqrt, ov::intel_cpu::aarch64::jit_sqrt_emitter),
        OV_CASE(Algorithm::EltwiseSquaredDifference, ov::intel_cpu::aarch64::jit_squared_difference_emitter),
        OV_CASE(Algorithm::EltwiseSubtract, ov::intel_cpu::aarch64::jit_subtract_emitter),
        OV_CASE(Algorithm::EltwiseSwish, ov::intel_cpu::aarch64::jit_swish_emitter),
        OV_CASE(Algorithm::EltwiseTanh, ov::intel_cpu::aarch64::jit_tanh_emitter));

    OPENVINO_ASSERT(ctx.emitter, "Unsupported operation type '" + algToString(data.algo) + "' for Eltwise emitter");
    return ctx.emitter;
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_uni_eltwise_generic<isa>::compute_eltwise_op() {
    std::vector<size_t> in_idxs;
    for (size_t i = 0; i < eltwise_emitter->get_inputs_count(); i++) {
        in_idxs.push_back(get_vmm_reg(i).getIdx());
    }

    std::vector<size_t> aux_idxs;
    for (size_t i = 0; i < eltwise_emitter->get_aux_vecs_count(); i++) {
        aux_idxs.push_back(get_aux_vmm(i).getIdx());
    }

    std::vector<size_t> out_idxs;
    out_idxs.push_back(vmm_dst.getIdx());

    std::vector<size_t> gpr_idxs;
    for (size_t i = 0; i < eltwise_emitter->get_aux_gprs_count(); i++) {
        gpr_idxs.push_back(get_aux_gpr(i).getIdx());
    }

    eltwise_emitter->emit_code(in_idxs, out_idxs, aux_idxs, gpr_idxs);
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_uni_eltwise_generic<isa>::apply_post_ops() {
    int input_idx = eltwise_emitter->get_inputs_count();
    int eltwise_post_op_idx = 0;
    for (size_t i = 1; i < ops_list_.size(); i++) {
        if (ops_list_[i] == ov::intel_cpu::Type::Eltwise) {
            std::vector<size_t> in_idxs;
            in_idxs.push_back(vmm_dst.getIdx());
            for (size_t j = 1; j < post_op_emitters[eltwise_post_op_idx]->get_inputs_count(); j++) {
                in_idxs.push_back(get_vmm_reg(input_idx++).getIdx());
            }

            std::vector<size_t> out_idxs;
            out_idxs.push_back(vmm_dst.getIdx());

            std::vector<size_t> aux_vmm_idxs;
            for (size_t j = 0; j < post_op_emitters[eltwise_post_op_idx]->get_aux_vecs_count(); j++) {
                aux_vmm_idxs.push_back(get_aux_vmm(j).getIdx());
            }

            std::vector<size_t> aux_gpr_idxs;
            for (size_t j = 0; j < post_op_emitters[eltwise_post_op_idx]->get_aux_gprs_count(); j++) {
                aux_gpr_idxs.push_back(get_aux_gpr(j).getIdx());
            }

            post_op_emitters[eltwise_post_op_idx]->emit_code(in_idxs, out_idxs, aux_vmm_idxs, aux_gpr_idxs);

            eltwise_post_op_idx++;
        } else if (ops_list_[i] == ov::intel_cpu::Type::FakeQuantize) {
            OPENVINO_THROW("Eltwise jit kernel: FakeQuantize is not supported");
        } else {
            OPENVINO_THROW("Eltwise jit kernel: unexpected operation type");
        }
    }
}

template struct jit_uni_eltwise_generic<cpu_isa_t::asimd>;

}  // namespace aarch64

namespace {
template <typename T>
struct SupportedPrecisions {
    void operator()(std::set<std::vector<element::Type>>& precisions) {
        precisions = T::get_supported_precisions();
    }
};
}  // namespace

using namespace aarch64;

std::set<std::vector<element::Type>> eltwise_precision_helper::get_supported_precisions(const Algorithm& algo) {
    std::set<std::vector<element::Type>> precisions;

    OV_SWITCH(intel_cpu,
              SupportedPrecisions,
              precisions,
              algo,
              OV_CASE(Algorithm::EltwiseRelu, jit_relu_emitter),
              OV_CASE(Algorithm::EltwiseAbs, jit_abs_emitter),
              OV_CASE(Algorithm::EltwiseAdd, jit_add_emitter),
              OV_CASE(Algorithm::EltwiseClamp, jit_clamp_emitter),
              OV_CASE(Algorithm::EltwiseDivide, jit_divide_emitter),
              OV_CASE(Algorithm::EltwiseElu, jit_elu_emitter),
              OV_CASE(Algorithm::EltwiseEqual, jit_equal_emitter),
              OV_CASE(Algorithm::EltwiseErf, jit_erf_emitter),
              OV_CASE(Algorithm::EltwiseExp, jit_exp_emitter),
              OV_CASE(Algorithm::EltwiseFloor, jit_floor_emitter),
              OV_CASE(Algorithm::EltwiseFloorMod, jit_floor_mod_emitter),
              OV_CASE(Algorithm::EltwiseCeiling, jit_ceiling_emitter),
              OV_CASE(Algorithm::EltwiseNegative, jit_negative_emitter),
              OV_CASE(Algorithm::EltwiseGeluErf, jit_gelu_erf_emitter),
              OV_CASE(Algorithm::EltwiseGeluTanh, jit_gelu_tanh_emitter),
              OV_CASE(Algorithm::EltwiseGreater, jit_greater_emitter),
              OV_CASE(Algorithm::EltwiseGreaterEqual, jit_greater_equal_emitter),
              OV_CASE(Algorithm::EltwiseHsigmoid, jit_hsigmoid_emitter),
              OV_CASE(Algorithm::EltwiseHswish, jit_hswish_emitter),
              OV_CASE(Algorithm::EltwiseIsFinite, jit_is_finite_emitter),
              OV_CASE(Algorithm::EltwiseIsInf, jit_is_inf_emitter),
              OV_CASE(Algorithm::EltwiseIsNaN, jit_is_nan_emitter),
              OV_CASE(Algorithm::EltwiseLess, jit_less_emitter),
              OV_CASE(Algorithm::EltwiseLessEqual, jit_less_equal_emitter),
              OV_CASE(Algorithm::EltwiseLogicalAnd, jit_logical_and_emitter),
              OV_CASE(Algorithm::EltwiseLogicalOr, jit_logical_or_emitter),
              OV_CASE(Algorithm::EltwiseLogicalNot, jit_logical_not_emitter),
              OV_CASE(Algorithm::EltwiseLogicalXor, jit_logical_xor_emitter),
              OV_CASE(Algorithm::EltwiseBitwiseAnd, jit_bitwise_and_emitter),
              OV_CASE(Algorithm::EltwiseBitwiseNot, jit_bitwise_not_emitter),
              OV_CASE(Algorithm::EltwiseBitwiseOr, jit_bitwise_or_emitter),
              OV_CASE(Algorithm::EltwiseBitwiseXor, jit_bitwise_xor_emitter),
              OV_CASE(Algorithm::EltwiseMaximum, jit_maximum_emitter),
              OV_CASE(Algorithm::EltwiseMinimum, jit_minimum_emitter),
              OV_CASE(Algorithm::EltwiseMish, jit_mish_emitter),
              OV_CASE(Algorithm::EltwiseMod, jit_mod_emitter),
              OV_CASE(Algorithm::EltwiseMulAdd, jit_mul_add_emitter),
              OV_CASE(Algorithm::EltwiseNotEqual, jit_not_equal_emitter),
              OV_CASE(Algorithm::EltwiseMultiply, jit_multiply_emitter),
              OV_CASE(Algorithm::EltwisePrelu, jit_prelu_emitter),
              OV_CASE(Algorithm::EltwisePowerDynamic, jit_power_dynamic_emitter),
              OV_CASE(Algorithm::EltwisePowerStatic, jit_power_static_emitter),
              OV_CASE(Algorithm::EltwiseRoundHalfAwayFromZero, jit_round_half_away_from_zero_emitter),
              OV_CASE(Algorithm::EltwiseRoundHalfToEven, jit_round_half_to_even_emitter),
              OV_CASE(Algorithm::EltwiseSelect, jit_select_emitter),
              OV_CASE(Algorithm::EltwiseSigmoid, jit_sigmoid_emitter),
              OV_CASE(Algorithm::EltwiseSoftRelu, jit_softplus_emitter),
              OV_CASE(Algorithm::EltwiseSoftSign, jit_soft_sign_emitter),
              OV_CASE(Algorithm::EltwiseErfInv, jit_erfinv_emitter),
              OV_CASE(Algorithm::EltwiseSqrt, jit_sqrt_emitter),
              OV_CASE(Algorithm::EltwiseSquaredDifference, jit_squared_difference_emitter),
              OV_CASE(Algorithm::EltwiseSubtract, jit_subtract_emitter),
              OV_CASE(Algorithm::EltwiseSwish, jit_swish_emitter),
              OV_CASE(Algorithm::EltwiseTanh, jit_tanh_emitter));
    OPENVINO_ASSERT(!precisions.empty(), "Unsupported operation type for Eltwise emitter");

    return precisions;
}

}  // namespace ov::intel_cpu
