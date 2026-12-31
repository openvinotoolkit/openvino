// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "jit_eltwise_emitters.hpp"

#include <xbyak_aarch64/xbyak_aarch64_adr.h>
#include <xbyak_aarch64/xbyak_aarch64_reg.h>

#include <algorithm>
#include <cmath>
#include <cpu/aarch64/cpu_isa_traits.hpp>
#include <cpu/aarch64/jit_generator.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "common/utils.hpp"
#include "emitters/plugin/aarch64/jit_emitter.hpp"
#include "emitters/utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/elu.hpp"
#include "openvino/op/is_finite.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/relu.hpp"
#include "snippets/op/powerstatic.hpp"
#include "transformations/cpu_opset/common/op/leaky_relu.hpp"
#include "transformations/cpu_opset/common/op/swish_cpu.hpp"

namespace ov::intel_cpu::aarch64 {

using namespace dnnl::impl::utils;
using namespace dnnl::impl::cpu;
using namespace Xbyak_aarch64;

/// ABS ///
jit_abs_emitter::jit_abs_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_abs_emitter::jit_abs_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_abs_emitter::get_inputs_count() const {
    return 1;
}

void jit_abs_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_abs_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->abs(dst.s, src.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->fabs(dst.s, src.s);
    }
}

std::set<std::vector<element::Type>> jit_abs_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}, {element::i32}};
}

/// ADD ///
jit_add_emitter::jit_add_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_add_emitter::jit_add_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_add_emitter::get_inputs_count() const {
    return 2;
}

void jit_add_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_add_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src0 = TReg(in_vec_idxs[0]);
    auto src1 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->add(dst.s, src0.s, src1.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->uni_fadd(dst.s, src0.s, src1.s);
    }
}

std::set<std::vector<element::Type>> jit_add_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// CLAMP ///
jit_clamp_emitter::jit_clamp_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    const auto clamp = ov::as_type_ptr<ov::op::v0::Clamp>(node);
    if (clamp == nullptr) {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to ov::op::v0::Clamp");
    }
    std::tie(minimum, maximum) = get_clamp_min_max(clamp->get_min(), clamp->get_max(), exec_prc_);

    prepare_table();
}

jit_clamp_emitter::jit_clamp_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const double alpha,
                                     const double beta,
                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    std::tie(minimum, maximum) = get_clamp_min_max(alpha, beta, exec_prc_);
    prepare_table();
}

size_t jit_clamp_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_clamp_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_clamp_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_clamp_emitter::register_table_entries() {
    push_arg_entry_of("min", minimum, true);
    push_arg_entry_of("max", maximum, true);
}

void jit_clamp_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_clamp_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto aux = TReg(aux_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);

    switch (exec_prc_) {
    case element::f32:
        h->ld1r(aux.s, table_val2("min"));
        h->fmax(dst.s, src.s, aux.s);
        h->ld1r(aux.s, table_val2("max"));
        h->fmin(dst.s, dst.s, aux.s);
        break;
    case element::i32:
        h->ld1r(aux.s, table_val2("min"));
        h->smax(dst.s, src.s, aux.s);
        h->ld1r(aux.s, table_val2("max"));
        h->smin(dst.s, dst.s, aux.s);
        break;
    default:
        OV_CPU_JIT_EMITTER_THROW("unsupported precision: " + exec_prc_.to_string());
    }
}

std::set<std::vector<element::Type>> jit_clamp_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}, {element::i32}};
}

/// DIVIDE ///
jit_divide_emitter::jit_divide_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)),
      m_pythondiv(ov::as_type_ptr<ov::op::v1::Divide>(node)->is_pythondiv()) {}

jit_divide_emitter::jit_divide_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

jit_divide_emitter::jit_divide_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       bool pythondiv,
                                       const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc),
      m_pythondiv(pythondiv) {}

size_t jit_divide_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_divide_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 1 : 0;
}

void jit_divide_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_divide_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src0 = TReg(in_vec_idxs[0]);
    auto src1 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::f32) {
        h->uni_fdiv(dst.s, src0.s, src1.s);
    } else if (exec_prc_ == ov::element::i32) {
        const TReg aux = TReg(aux_vec_idxs[0]);
        h->mov(aux.b16, src1.b16);
        h->scvtf(dst.s, src0.s);
        h->scvtf(aux.s, aux.s);
        h->fdiv(dst.s, dst.s, aux.s);
        if (m_pythondiv) {
            h->frintm(dst.s, dst.s);
        } else {
            h->frintz(dst.s, dst.s);
        }
        h->fcvtzs(dst.s, dst.s);
    } else {
        OV_CPU_JIT_EMITTER_THROW("unsupported precision: " + exec_prc_.to_string());
    }
}

std::set<std::vector<element::Type>> jit_divide_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// EQUAL ///
jit_equal_emitter::jit_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}
jit_equal_emitter::jit_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_equal_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_equal_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

size_t jit_equal_emitter::get_aux_gprs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

std::set<std::vector<element::Type>> jit_equal_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

void jit_equal_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_equal_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->cmeq(dst.s, src1.s, src2.s);
        h->ushr(dst.s, dst.s, 31);
        return;
    }

    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->fcmeq(dst.s, src1.s, src2.s);

    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_equal_emitter::register_table_entries() {
    if (exec_prc_ == ov::element::f32) {
        push_arg_entry_of("one", 0x3f800000, true);
    }
}

/// NOTEQUAL ///
jit_not_equal_emitter::jit_not_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_not_equal_emitter::jit_not_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_not_equal_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_not_equal_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

size_t jit_not_equal_emitter::get_aux_gprs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

std::set<std::vector<element::Type>> jit_not_equal_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

void jit_not_equal_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}
template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_not_equal_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->cmeq(dst.s, src1.s, src2.s);
        h->not_(dst.b16, dst.b16);
        h->ushr(dst.s, dst.s, 31);
        return;
    }

    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->fcmeq(dst.s, src1.s, src2.s);

    h->not_(dst.b16, dst.b16);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}
void jit_not_equal_emitter::register_table_entries() {
    if (exec_prc_ == ov::element::f32) {
        push_arg_entry_of("one", 0x3f800000, true);
    }
}

/// ELU ///
jit_elu_emitter::jit_elu_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, get_arithmetic_binary_exec_precision(node)) {
    const auto elu = ov::as_type_ptr<ov::op::v0::Elu>(node);
    if (elu == nullptr) {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to ov::op::v0::Clamp");
    }
    alpha = static_cast<float>(elu->get_alpha());

    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, node);
}

jit_elu_emitter::jit_elu_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const float alpha,
                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc),
      alpha(alpha) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, exec_prc);
}

size_t jit_elu_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_elu_emitter::get_aux_vecs_count() const {
    return std::max(exp_emitter->get_aux_vecs_count() + 1ULL, 2ULL);
}

size_t jit_elu_emitter::get_aux_gprs_count() const {
    return exp_emitter->get_aux_gprs_count() + 1;
}

void jit_elu_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_elu_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);
    const TReg vmm_aux1(aux_vec_idxs[std::max<size_t>(exp_emitter->get_aux_vecs_count(), 1)]);

    h->mov(vmm_aux1.b16, vmm_src.b16);

    // compute exponent
    exp_emitter->emit_code({vmm_src.getIdx()}, out_vec_idxs, aux_vec_idxs, aux_gpr_idxs);

    // alpha * (exp(x) - 1)
    const TReg vmm_aux0(aux_vec_idxs[0]);
    h->ld1r(vmm_aux0.s, table_val2("one"));
    h->fsub(vmm_dst.s, vmm_dst.s, vmm_aux0.s);
    h->ld1r(vmm_aux0.s, table_val2("alpha"));
    h->fmul(vmm_aux0.s, vmm_dst.s, vmm_aux0.s);

    // combine with mask
    h->fcmgt(vmm_dst.s, vmm_aux1.s, 0.F);
    h->bsl(vmm_dst.b16, vmm_aux1.b16, vmm_aux0.b16);
}

void jit_elu_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("alpha", dnnl::impl::float2int(alpha), true);
}

void jit_elu_emitter::emit_data() const {
    jit_emitter::emit_data();
    exp_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_elu_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// EXPONENT ///
jit_exp_emitter::jit_exp_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_exp_emitter::jit_exp_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_exp_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_exp_emitter::get_aux_vecs_count() const {
    return 4;
}

size_t jit_exp_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_exp_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_exp_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    if (exec_prc_ != ov::element::f32) {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    }

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);
    const TReg vmm_aux1(aux_vec_idxs[0]);
    const TReg vmm_aux2(aux_vec_idxs[1]);
    const TReg vmm_aux0(aux_vec_idxs[2]);

    const TReg vmm_mask(aux_vec_idxs[3]);

    // source and destination registers can be the same:
    // use vmm_aux2 to store destination before get mask
    h->ld1r(vmm_aux0.s, table_val2("exp_ln_flt_max_f"));
    h->fmin(vmm_aux2.s, vmm_src.s, vmm_aux0.s);

    h->ld1r(vmm_aux0.s, table_val2("exp_ln_flt_min_f"));
    // get mask of values lower than log(FLT_MIN) (false for NaN and values >= log(FLT_MIN))
    h->fcmgt(vmm_mask.s, vmm_aux0.s, vmm_src.s);
    h->fmax(vmm_dst.s, vmm_aux2.s, vmm_aux0.s);

    h->mov(vmm_aux1.b16, vmm_dst.b16);

    // calculate exp(x)
    // fx = x * log2ef + 0.5
    h->ld1r(vmm_aux0.s, table_val2("exp_log2ef"));
    h->ld1r(vmm_aux2.s, table_val2("half"));
    h->fmla(vmm_aux2.s, vmm_dst.s, vmm_aux0.s);

    // tmp = floorf(fx)
    h->frintm(vmm_aux2.s, vmm_aux2.s);

    // keep vmm_src = fx for further computations
    h->mov(vmm_dst.b16, vmm_aux2.b16);

    // x = x - fx * ln2
    h->ld1r(vmm_aux0.s, table_val2("ln2f"));
    h->fmls(vmm_aux1.s, vmm_aux2.s, vmm_aux0.s);

    // compute polynomial y = exp(r) into vmm_aux2, freeing vmm_aux1 afterwards
    h->ld1r(vmm_aux0.s, table_val2("exp_pol5"));
    h->ld1r(vmm_aux2.s, table_val2("exp_pol4"));
    h->fmla(vmm_aux2.s, vmm_aux1.s, vmm_aux0.s);

    h->ld1r(vmm_aux0.s, table_val2("exp_pol3"));
    h->fmla(vmm_aux0.s, vmm_aux2.s, vmm_aux1.s);

    h->ld1r(vmm_aux2.s, table_val2("exp_pol2"));
    h->fmla(vmm_aux2.s, vmm_aux0.s, vmm_aux1.s);

    h->ld1r(vmm_aux0.s, table_val2("exp_pol1"));
    h->fmla(vmm_aux0.s, vmm_aux2.s, vmm_aux1.s);

    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->fmla(vmm_aux2.s, vmm_aux0.s, vmm_aux1.s);

    // Split 2^n = 2^n1 * 2^n2 (n1 = trunc(n / 2), n2 = n - n1) so both factors stay in normal fp32 range
    // for all n in [-126, 128], avoiding both 2^128 overflow and 2^-127 premature underflow.
    h->ld1r(vmm_aux0.s, table_val2("half"));
    h->fmul(vmm_aux1.s, vmm_dst.s, vmm_aux0.s);
    h->fcvtzs(vmm_aux1.s, vmm_aux1.s);         // n1
    h->fcvtzs(vmm_dst.s, vmm_dst.s);           // n
    h->sub(vmm_dst.s, vmm_dst.s, vmm_aux1.s);  // n2 = n - n1

    h->ld1r(vmm_aux0.s, table_val2("exponent_bias"));
    const int n_mantissa_bits = 23;
    h->add(vmm_aux1.s, vmm_aux1.s, vmm_aux0.s);
    h->sqshl(vmm_aux1.s, vmm_aux1.s, n_mantissa_bits);  // 2^n1
    h->add(vmm_dst.s, vmm_dst.s, vmm_aux0.s);
    h->sqshl(vmm_dst.s, vmm_dst.s, n_mantissa_bits);  // 2^n2

    // y = (y * 2^n2) * 2^n1
    h->fmul(vmm_dst.s, vmm_dst.s, vmm_aux2.s);
    h->fmul(vmm_dst.s, vmm_dst.s, vmm_aux1.s);

    // set zeroes at those points which were < log(FLT_MIN); NaN lanes have mask=0 so they stay NaN
    h->bic(vmm_dst.b16, vmm_dst.b16, vmm_mask.b16);
}

void jit_exp_emitter::register_table_entries() {
    push_arg_entry_of("exp_ln_flt_max_f", 0x42b17218, true);
    push_arg_entry_of("exp_ln_flt_min_f", 0xc2aeac50, true);
    push_arg_entry_of("exp_log2ef", 0x3fb8aa3b, true);
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("half", 0x3f000000, true);
    push_arg_entry_of("ln2f", 0x3f317218, true);
    push_arg_entry_of("exponent_bias", 0x0000007f, true);
    push_arg_entry_of("exp_pol1", 0x3f7ffffb, true);
    push_arg_entry_of("exp_pol2", 0x3efffee3, true);
    push_arg_entry_of("exp_pol3", 0x3e2aad40, true);
    push_arg_entry_of("exp_pol4", 0x3d2b9d0d, true);
    push_arg_entry_of("exp_pol5", 0x3c07cfce, true);
}

std::set<std::vector<element::Type>> jit_exp_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// Floor ///
jit_floor_emitter::jit_floor_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_floor_emitter::jit_floor_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_floor_emitter::get_inputs_count() const {
    return 1;
}

void jit_floor_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_floor_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::f32) {
        h->frintm(dst.s, src.s);
    } else if (exec_prc_ == ov::element::i32) {
        if (src.getIdx() != dst.getIdx()) {
            h->mov(dst.b16, src.b16);
        }
    } else {
        OV_CPU_JIT_EMITTER_THROW("unsupported precision: " + exec_prc_.to_string());
    }
}

std::set<std::vector<element::Type>> jit_floor_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}, {element::i32}};
}

/// ERF ///
jit_erf_emitter::jit_erf_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, node);
}

jit_erf_emitter::jit_erf_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, exec_prc);
}

size_t jit_erf_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_erf_emitter::get_aux_vecs_count() const {
    return std::max<size_t>(exp_emitter->get_aux_vecs_count(), 5);
}

size_t jit_erf_emitter::get_aux_gprs_count() const {
    return exp_emitter->get_aux_gprs_count() + 1;
}

void jit_erf_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_erf_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);

    const TReg vmm_aux0(aux_vec_idxs[0]);
    const TReg vmm_aux1(aux_vec_idxs[1]);
    const TReg vmm_aux2(aux_vec_idxs[2]);
    const TReg vmm_aux3(aux_vec_idxs[3]);
    const TReg vmm_aux4(aux_vec_idxs[4]);

    // IMPORTANT: we use vmm_aux4 to save `x` as exp_compute does not use it.
    h->mov(vmm_aux4.b16, vmm_src.b16);

    // -exp(-x*x)
    h->fmul(vmm_dst.s, vmm_src.s, vmm_src.s);
    h->ld1r(vmm_aux3.s, table_val2("sign_mask"));
    h->orr(vmm_dst.b16, vmm_dst.b16, vmm_aux3.b16);

    // pass the current `aux_vec_idxs` to `exp_emitter` excepting `vmm_aux4`
    auto exp_aux_vec_idxs = aux_vec_idxs;
    exp_aux_vec_idxs.erase(
        std::find(exp_aux_vec_idxs.begin(), exp_aux_vec_idxs.end(), static_cast<size_t>(vmm_aux4.getIdx())));
    exp_emitter->emit_code({vmm_dst.getIdx()}, {vmm_dst.getIdx()}, exp_aux_vec_idxs, aux_gpr_idxs);

    h->ld1r(vmm_aux3.s, table_val2("sign_mask"));
    h->orr(vmm_dst.b16, vmm_dst.b16, vmm_aux3.b16);

    // get sign
    h->and_(vmm_aux0.b16, vmm_aux4.b16, vmm_aux3.b16);

    // abs(x)
    h->fabs(vmm_aux1.s, vmm_aux4.s);

    // t = 1 / (p*x + 1)
    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->ld1r(vmm_aux3.s, table_val2("erf_approx_const"));
    h->fmla(vmm_aux2.s, vmm_aux3.s, vmm_aux1.s);
    h->ld1r(vmm_aux3.s, table_val2("one"));
    h->fdiv(vmm_aux1.s, vmm_aux3.s, vmm_aux2.s);

    // -exp(-x*x)*t
    h->fmul(vmm_dst.s, vmm_dst.s, vmm_aux1.s);

    // compute polynomialial r
    h->ld1r(vmm_aux3.s, table_val2("erf_pol5"));
    h->ld1r(vmm_aux4.s, table_val2("erf_pol4"));
    h->fmla(vmm_aux4.s, vmm_aux3.s, vmm_aux1.s);

    h->ld1r(vmm_aux3.s, table_val2("erf_pol3"));
    h->fmla(vmm_aux3.s, vmm_aux4.s, vmm_aux1.s);

    h->ld1r(vmm_aux4.s, table_val2("erf_pol2"));
    h->fmla(vmm_aux4.s, vmm_aux3.s, vmm_aux1.s);

    h->ld1r(vmm_aux3.s, table_val2("erf_pol1"));
    h->fmla(vmm_aux3.s, vmm_aux4.s, vmm_aux1.s);

    // erf = sign * (1 - r * t * exp(-x*x))
    h->ld1r(vmm_aux4.s, table_val2("one"));
    h->fmla(vmm_aux4.s, vmm_aux3.s, vmm_dst.s);
    h->orr(vmm_dst.b16, vmm_aux0.b16, vmm_aux4.b16);
}

void jit_erf_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("sign_mask", 0x80000000, true);
    push_arg_entry_of("erf_approx_const", 0x3ea7ba05, true);  // 0.3275911

    push_arg_entry_of("erf_pol1", 0x3e827906, true);  // p1 = 0.254829592f
    push_arg_entry_of("erf_pol2", 0xbe91a98e, true);  // p2 = -0.284496736f
    push_arg_entry_of("erf_pol3", 0x3fb5f0e3, true);  // p3 = 1.421413741f
    push_arg_entry_of("erf_pol4", 0xbfba00e3, true);  // p4 = -1.453152027f
    push_arg_entry_of("erf_pol5", 0x3f87dc22, true);  // p5 = 1.061405429f
}

void jit_erf_emitter::emit_data() const {
    jit_emitter::emit_data();
    exp_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_erf_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// FLOOR_MOD ///
jit_floor_mod_emitter::jit_floor_mod_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_floor_mod_emitter::jit_floor_mod_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_floor_mod_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_floor_mod_emitter::get_aux_vecs_count() const {
    return 1;
}

void jit_floor_mod_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_floor_mod_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto dividend = TReg(in_vec_idxs[0]);
    auto divisor = TReg(in_vec_idxs[1]);
    auto r = TReg(out_vec_idxs[0]);
    auto aux = TReg(aux_vec_idxs[0]);

    h->fdiv(aux.s, dividend.s, divisor.s);
    h->frintm(aux.s, aux.s);
    h->fmul(aux.s, aux.s, divisor.s);
    h->fsub(r.s, dividend.s, aux.s);
}

std::set<std::vector<element::Type>> jit_floor_mod_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}};
}

/// CEILING ///
// Initialization of the emitter, taking node as input
jit_ceiling_emitter::jit_ceiling_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

// Initialization of emitter, without taking node as input
jit_ceiling_emitter::jit_ceiling_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

// This will tell the JIT compiler that how many inputs the ceiling operation requires (here 1)
size_t jit_ceiling_emitter::get_inputs_count() const {
    return 1;
}

// Main implementation method that emits the JIT code
void jit_ceiling_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

// Template method that generates actual instruction sequence for ceiling operation
// The h->frintp() method rounds up the floating value to the nearest integer.
template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_ceiling_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);
    h->frintp(dst.s, src.s);
}

// Template method that generates actual instruction sequence for ceiling operation
// Currently only supports 32-bit floating point (f32)
std::set<std::vector<element::Type>> jit_ceiling_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// NEGATIVE ///
jit_negative_emitter::jit_negative_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_negative_emitter::jit_negative_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_negative_emitter::get_inputs_count() const {
    return 1;
}

void jit_negative_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_negative_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);
    if (exec_prc_ == ov::element::i32) {
        h->neg(dst.s, src.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->fneg(dst.s, src.s);
    }
}

std::set<std::vector<element::Type>> jit_negative_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}, {element::i32}};
}

/// GELU_ERF ///
jit_gelu_erf_emitter::jit_gelu_erf_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, node);
}

jit_gelu_erf_emitter::jit_gelu_erf_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, exec_prc);
}

size_t jit_gelu_erf_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_gelu_erf_emitter::get_aux_vecs_count() const {
    return std::max<size_t>(exp_emitter->get_aux_vecs_count() + 3, 7);
}

size_t jit_gelu_erf_emitter::get_aux_gprs_count() const {
    return exp_emitter->get_aux_gprs_count() + 1;
}

void jit_gelu_erf_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_gelu_erf_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);

    const TReg vmm_aux0(aux_vec_idxs[0]);
    const TReg vmm_aux1(aux_vec_idxs[1]);
    const TReg vmm_aux2(aux_vec_idxs[2]);
    const TReg vmm_aux3(aux_vec_idxs[3]);
    const TReg vmm_aux(aux_vec_idxs[std::max<size_t>(exp_emitter->get_aux_vecs_count(), 4)]);
    const TReg vmm_aux_t(aux_vec_idxs[std::max<size_t>(exp_emitter->get_aux_vecs_count() + 1, 5)]);
    const TReg vmm_aux_dst(aux_vec_idxs[std::max<size_t>(exp_emitter->get_aux_vecs_count() + 2, 6)]);

    // x = s / sqrt(2)
    h->ld1r(vmm_aux0.s, table_val2("gelu_erf_one_over_sqrt_two"));
    h->fmul(vmm_aux0.s, vmm_aux0.s, vmm_src.s);

    // abs(x)
    h->fabs(vmm_aux0.s, vmm_aux0.s);

    // t = 1 / (p*x + 1)
    h->ld1r(vmm_aux1.s, table_val2("gelu_erf_approx_const"));
    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->mov(vmm_aux3.b16, vmm_aux2.b16);
    h->fmla(vmm_aux2.s, vmm_aux1.s, vmm_aux0.s);
    h->fdiv(vmm_aux_t.s, vmm_aux3.s, vmm_aux2.s);

    // -exp(-x*x)
    h->fmul(vmm_aux.s, vmm_aux0.s, vmm_aux0.s);
    h->ld1r(vmm_aux2.s, table_val2("sign_mask"));
    h->orr(vmm_aux.b16, vmm_aux.b16, vmm_aux2.b16);
    exp_emitter->emit_code({vmm_aux.getIdx()}, {vmm_aux_dst.getIdx()}, aux_vec_idxs, aux_gpr_idxs);
    h->ld1r(vmm_aux2.s, table_val2("sign_mask"));
    // vmm_aux_dst = -exp(-x*x)
    h->orr(vmm_aux_dst.b16, vmm_aux_dst.b16, vmm_aux2.b16);

    // get sign
    h->and_(vmm_aux.b16, vmm_src.b16, vmm_aux2.b16);

    // -exp(-x*x)*t
    h->fmul(vmm_aux_dst.s, vmm_aux_dst.s, vmm_aux_t.s);

    // compute polynomialial r
    h->ld1r(vmm_aux0.s, table_val2("erf_pol5"));
    h->ld1r(vmm_aux1.s, table_val2("erf_pol4"));
    h->fmla(vmm_aux1.s, vmm_aux0.s, vmm_aux_t.s);

    h->ld1r(vmm_aux0.s, table_val2("erf_pol3"));
    h->fmla(vmm_aux0.s, vmm_aux1.s, vmm_aux_t.s);

    h->ld1r(vmm_aux1.s, table_val2("erf_pol2"));
    h->fmla(vmm_aux1.s, vmm_aux0.s, vmm_aux_t.s);

    h->ld1r(vmm_aux0.s, table_val2("erf_pol1"));
    h->fmla(vmm_aux0.s, vmm_aux1.s, vmm_aux_t.s);

    // erf = sign * (1 - r * t * exp(-x*x))
    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->fmla(vmm_aux2.s, vmm_aux0.s, vmm_aux_dst.s);
    h->orr(vmm_aux2.b16, vmm_aux.b16, vmm_aux2.b16);

    // S = 0.5 * s
    h->ld1r(vmm_aux3.s, table_val2("half"));
    h->fmul(vmm_dst.s, vmm_src.s, vmm_aux3.s);
    // GELU = 0.5 * s * (1 + erf) = S + S * erf
    h->fmla(vmm_dst.s, vmm_dst.s, vmm_aux2.s);
}

void jit_gelu_erf_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("half", 0x3f000000, true);
    push_arg_entry_of("sign_mask", 0x80000000, true);

    push_arg_entry_of("gelu_erf_approx_const", 0x3ea7ba05, true);
    push_arg_entry_of("gelu_erf_one_over_sqrt_two", 0x3f3504f3, true);
    push_arg_entry_of("gelu_erf_one_over_sqrt_pi", 0x3f106eba, true);

    push_arg_entry_of("erf_pol1", 0x3e827906, true);  // p1 = 0.254829592f
    push_arg_entry_of("erf_pol2", 0xbe91a98e, true);  // p2 = -0.284496736f
    push_arg_entry_of("erf_pol3", 0x3fb5f0e3, true);  // p3 = 1.421413741f
    push_arg_entry_of("erf_pol4", 0xbfba00e3, true);  // p4 = -1.453152027f
    push_arg_entry_of("erf_pol5", 0x3f87dc22, true);  // p5 = 1.061405429f
}

void jit_gelu_erf_emitter::emit_data() const {
    jit_emitter::emit_data();
    exp_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_gelu_erf_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// GELU_TANH ///
jit_gelu_tanh_emitter::jit_gelu_tanh_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
    tanh_emitter = std::make_unique<jit_tanh_emitter>(h, host_isa, node);
}

jit_gelu_tanh_emitter::jit_gelu_tanh_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
    tanh_emitter = std::make_unique<jit_tanh_emitter>(h, host_isa, exec_prc);
}

size_t jit_gelu_tanh_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_gelu_tanh_emitter::get_aux_vecs_count() const {
    return std::max<size_t>(tanh_emitter->get_aux_vecs_count() + 2, 3);
}

size_t jit_gelu_tanh_emitter::get_aux_gprs_count() const {
    return tanh_emitter->get_aux_gprs_count() + 1;
}

void jit_gelu_tanh_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_gelu_tanh_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);

    const TReg vmm_aux1(aux_vec_idxs[0]);
    const TReg vmm_aux0(aux_vec_idxs[std::max<size_t>(tanh_emitter->get_aux_vecs_count(), 1)]);
    const TReg vmm_aux2(aux_vec_idxs[std::max<size_t>(tanh_emitter->get_aux_vecs_count() + 1, 2)]);

    // compute G(x) = sqrt_root_two_over_pi * x * (1 + fitting_const * x * x)
    h->fmul(vmm_aux0.s, vmm_src.s, vmm_src.s);
    h->ld1r(vmm_aux1.s, table_val2("gelu_tanh_fitting_const"));
    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->fmla(vmm_aux2.s, vmm_aux1.s, vmm_aux0.s);
    h->fmul(vmm_aux2.s, vmm_src.s, vmm_aux2.s);
    h->ld1r(vmm_aux1.s, table_val2("gelu_tanh_sqrt_two_over_pi"));
    h->fmul(vmm_aux0.s, vmm_aux1.s, vmm_aux2.s);

    tanh_emitter->emit_code({vmm_aux0.getIdx()}, {vmm_aux2.getIdx()}, aux_vec_idxs, aux_gpr_idxs);

    // compute 0.5 * x * (1 + tanh(G(x)))
    h->ld1r(vmm_aux1.s, table_val2("one"));
    h->fadd(vmm_aux0.s, vmm_aux1.s, vmm_aux2.s);
    h->ld1r(vmm_aux1.s, table_val2("half"));
    h->fmul(vmm_aux0.s, vmm_aux1.s, vmm_aux0.s);
    h->fmul(vmm_dst.s, vmm_src.s, vmm_aux0.s);
}

void jit_gelu_tanh_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("half", 0x3f000000, true);
    push_arg_entry_of("gelu_tanh_fitting_const", 0x3d372713, true);
    push_arg_entry_of("gelu_tanh_fitting_const_times_three", 0x3e095d4f, true);
    push_arg_entry_of("gelu_tanh_sqrt_two_over_pi", 0x3f4c422a, true);
}

void jit_gelu_tanh_emitter::emit_data() const {
    jit_emitter::emit_data();
    tanh_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_gelu_tanh_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// GREATER ///
jit_greater_emitter::jit_greater_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_greater_emitter::jit_greater_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_greater_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_greater_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

size_t jit_greater_emitter::get_aux_gprs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

void jit_greater_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_greater_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->cmgt(dst.s, src1.s, src2.s);
        h->ushr(dst.s, dst.s, 31);
        return;
    }

    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->fcmgt(dst.s, src1.s, src2.s);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_greater_emitter::register_table_entries() {
    if (exec_prc_ == ov::element::f32) {
        push_arg_entry_of("one", 0x3f800000, true);
    }
}

std::set<std::vector<element::Type>> jit_greater_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// GREATER_EQUAL ///
jit_greater_equal_emitter::jit_greater_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                     const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_greater_equal_emitter::jit_greater_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_greater_equal_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_greater_equal_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

size_t jit_greater_equal_emitter::get_aux_gprs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

void jit_greater_equal_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                          const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_greater_equal_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                         const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->cmge(dst.s, src1.s, src2.s);
        h->ushr(dst.s, dst.s, 31);
        return;
    }

    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->fcmge(dst.s, src1.s, src2.s);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_greater_equal_emitter::register_table_entries() {
    if (exec_prc_ == ov::element::f32) {
        push_arg_entry_of("one", 0x3f800000, true);
    }
}

std::set<std::vector<element::Type>> jit_greater_equal_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// H_SIGMOID ///
jit_hsigmoid_emitter::jit_hsigmoid_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_hsigmoid_emitter::jit_hsigmoid_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_hsigmoid_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_hsigmoid_emitter::get_aux_vecs_count() const {
    return 2;
}

size_t jit_hsigmoid_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_hsigmoid_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_hsigmoid_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);
    auto aux0 = TReg(aux_vec_idxs[0]);
    auto aux1 = TReg(aux_vec_idxs[1]);

    // result = (min(max(x + 3, 0), 6)) / 6
    h->ld1r(aux0.s, table_val2("three"));
    h->fadd(aux0.s, src.s, aux0.s);
    // set 'aux1' with zeros (a eor a is 0)
    h->eor(aux1.b16, aux1.b16, aux1.b16);
    h->fmaxnm(aux0.s, aux0.s, aux1.s);
    h->ld1r(aux1.s, table_val2("six"));
    h->fminnm(aux0.s, aux0.s, aux1.s);
    h->ld1r(aux1.s, table_val2("one_sixth"));
    h->fmul(dst.s, aux0.s, aux1.s);
}

void jit_hsigmoid_emitter::register_table_entries() {
    push_arg_entry_of("three", 0x40400000, true);
    push_arg_entry_of("six", 0x40c00000, true);
    push_arg_entry_of("one_sixth", dnnl::impl::float2int(1.F / 6.F), true);
}

std::set<std::vector<element::Type>> jit_hsigmoid_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// HARD_SWISH ///
jit_hswish_emitter::jit_hswish_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_hswish_emitter::jit_hswish_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_hswish_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_hswish_emitter::get_aux_vecs_count() const {
    return 2;
}

size_t jit_hswish_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_hswish_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_hswish_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);
    auto aux0 = TReg(aux_vec_idxs[0]);
    auto aux1 = TReg(aux_vec_idxs[1]);

    // result = (x * min(max(x + 3, 0), 6)) / 6
    h->ld1r(aux0.s, table_val2("three"));
    h->fadd(aux0.s, src.s, aux0.s);
    h->ld1r(aux1.s, table_val2("zero"));
    h->fmaxnm(aux0.s, aux0.s, aux1.s);
    h->ld1r(aux1.s, table_val2("six"));
    h->fminnm(aux0.s, aux0.s, aux1.s);
    h->fmul(aux0.s, aux0.s, src.s);
    h->ld1r(aux1.s, table_val2("one_sixth"));
    h->fmul(dst.s, aux0.s, aux1.s);
}

void jit_hswish_emitter::register_table_entries() {
    push_arg_entry_of("zero", 0x00000000, true);
    push_arg_entry_of("three", 0x40400000, true);
    push_arg_entry_of("six", 0x40c00000, true);
    push_arg_entry_of("one_sixth", dnnl::impl::float2int(1.F / 6.F), true);
}

std::set<std::vector<element::Type>> jit_hswish_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// IS_FINITE ///
jit_is_finite_emitter::jit_is_finite_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    auto isFinite = ov::as_type_ptr<ov::op::v10::IsFinite>(node);
    if (isFinite == nullptr) {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to ov::op::v10::IsFinite");
    }

    prepare_table();
}

jit_is_finite_emitter::jit_is_finite_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_is_finite_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_is_finite_emitter::get_aux_vecs_count() const {
    return 2;
}

size_t jit_is_finite_emitter::get_aux_gprs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_is_finite_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_is_finite_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_is_finite_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);
    auto aux0 = TReg(aux_vec_idxs[0]);
    auto aux1 = TReg(aux_vec_idxs[1]);

    // According to the IEEE standard, NaN values have the odd property that comparisons involving them are always
    // false.
    h->fcmeq(aux0.s, src.s, src.s);
    h->not_(aux0.b16, aux0.b16);

    h->fabs(src.s, src.s);
    h->ld1r(aux1.s, table_val2("inf"));
    h->fcmeq(src.s, src.s, aux1.s);

    h->orr(dst.b16, aux0.b16, src.b16);

    h->not_(dst.b16, dst.b16);

    h->ld1r(aux0.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux0.b16);
}

void jit_is_finite_emitter::register_table_entries() {
    // Registers constant values that comply with the IEEE 754 standard.
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("zero", 0x00000000, true);
    push_arg_entry_of("inf", 0x7F800000, true);
}

/// IS_INF ///

jit_is_inf_emitter::jit_is_inf_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    auto isInf = ov::as_type_ptr<ov::op::v10::IsInf>(node);
    if (isInf == nullptr) {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to ov::op::v10::IsInf");
    }

    const auto& attributes = isInf->get_attributes();
    detect_negative = attributes.detect_negative;
    detect_positive = attributes.detect_positive;

    prepare_table();
}

jit_is_inf_emitter::jit_is_inf_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const bool detect_negative,
                                       const bool detect_positive,
                                       const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc),
      detect_negative{detect_negative},
      detect_positive{detect_positive} {
    prepare_table();
}

size_t jit_is_inf_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_is_inf_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_is_inf_emitter::get_aux_gprs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_is_inf_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_is_inf_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_is_inf_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src = TReg(in_vec_idxs[0]);
    const TReg dst = TReg(out_vec_idxs[0]);
    const TReg aux = TReg(aux_vec_idxs[0]);

    if (detect_negative || detect_positive) {
        if (detect_positive) {
            if (detect_negative) {
                // If both positive and negative infinity detection is requested
                // calculate the absolute value of 'src'.
                h->fabs(src.s, src.s);
            }
            // Load 'aux' with positive infinity.
            h->ld1r(aux.s, table_val2("inf"));
        } else if (detect_negative) {
            // Load 'aux' with negative infinity.
            h->ld1r(aux.s, table_val2("inf_neg"));
        }
        // Compare elements of 'src' with 'aux'.
        h->fcmeq(dst.s, src.s, aux.s);
        // Sets elements in 'dst' to 1.0 where the comparison was true.
        h->ld1r(aux.s, table_val2("one"));
        h->and_(dst.b16, dst.b16, aux.b16);

    } else {
        // If neither positive nor negative infinity detection is enabled,
        // set 'dst' with zeros (a eor a is 0)
        h->eor(dst.b16, dst.b16, dst.b16);
    }
}

void jit_is_inf_emitter::register_table_entries() {
    // Registers constant values that comply with the IEEE 754 standard.
    push_arg_entry_of("one", 0x3F800000, true);
    push_arg_entry_of("inf", 0x7F800000, true);
    push_arg_entry_of("inf_neg", 0xFF800000, true);
}

/// IS_NAN ///
jit_is_nan_emitter::jit_is_nan_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    auto isNaN = ov::as_type_ptr<ov::op::v10::IsNaN>(node);
    if (isNaN == nullptr) {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to ov::op::v10::IsNaN");
    }

    prepare_table();
}

jit_is_nan_emitter::jit_is_nan_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_is_nan_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_is_nan_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_is_nan_emitter::get_aux_gprs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_is_nan_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_is_nan_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_is_nan_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);
    auto aux = TReg(aux_vec_idxs[0]);

    // According to the IEEE standard, NaN values have the odd property that comparisons involving them are always
    // false.
    h->fcmeq(dst.s, src.s, src.s);
    h->ld1r(aux.s, table_val2("zero"));
    h->fcmeq(dst.s, dst.s, aux.s);
    // Sets elements in 'dst' to 1.0 where the comparison was true.
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_is_nan_emitter::register_table_entries() {
    // Registers constant values that comply with the IEEE 754 standard.
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("zero", 0x00000000, true);
}

/// LESS ///
jit_less_emitter::jit_less_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_less_emitter::jit_less_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_less_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_less_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

size_t jit_less_emitter::get_aux_gprs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

void jit_less_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_less_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->cmgt(dst.s, src2.s, src1.s);
        h->ushr(dst.s, dst.s, 31);
        return;
    }

    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->fcmgt(dst.s, src2.s, src1.s);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_less_emitter::register_table_entries() {
    if (exec_prc_ == ov::element::f32) {
        push_arg_entry_of("one", 0x3f800000, true);
    }
}

std::set<std::vector<element::Type>> jit_less_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// LESS_EQUAL ///
jit_less_equal_emitter::jit_less_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                               const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_less_equal_emitter::jit_less_equal_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                               const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_less_equal_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_less_equal_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

size_t jit_less_equal_emitter::get_aux_gprs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

void jit_less_equal_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_less_equal_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->cmge(dst.s, src2.s, src1.s);
        h->ushr(dst.s, dst.s, 31);
        return;
    }

    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->fcmgt(dst.s, src1.s, src2.s);
    h->not_(dst.b16, dst.b16);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_less_equal_emitter::register_table_entries() {
    if (exec_prc_ == ov::element::f32) {
        push_arg_entry_of("one", 0x3f800000, true);
    }
}

std::set<std::vector<element::Type>> jit_less_equal_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// LOGICAL_AND ///
jit_logical_and_emitter::jit_logical_and_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_logical_and_emitter::jit_logical_and_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_logical_and_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_logical_and_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_logical_and_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_logical_and_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                        const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_logical_and_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->and_(dst.b16, src1.b16, src2.b16);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_logical_and_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
}

std::set<std::vector<element::Type>> jit_logical_and_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}};
}

/// LOGICAL_OR ///
jit_logical_or_emitter::jit_logical_or_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                               const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_logical_or_emitter::jit_logical_or_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                               const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_logical_or_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_logical_or_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_logical_or_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_logical_or_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_logical_or_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->orr(dst.b16, src1.b16, src2.b16);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_logical_or_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
}

std::set<std::vector<element::Type>> jit_logical_or_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}};
}

/// LOGICAL_NOT ///
jit_logical_not_emitter::jit_logical_not_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_logical_not_emitter::jit_logical_not_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_logical_not_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_logical_not_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_logical_not_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_logical_not_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                        const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_logical_not_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);
    auto tmp1 = TReg(aux_vec_idxs[0]);

    h->eor(tmp1.b16, tmp1.b16, tmp1.b16);
    h->fcmeq(tmp1.s, tmp1.s, src.s);
    h->ld1r(dst.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, tmp1.b16);
}

void jit_logical_not_emitter::register_table_entries() {
    // Registers constant values that comply with the IEEE 754 standard.
    push_arg_entry_of("one", 0x3f800000, true);
}

std::set<std::vector<element::Type>> jit_logical_not_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// LOGICAL_XOR ///
jit_logical_xor_emitter::jit_logical_xor_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_logical_xor_emitter::jit_logical_xor_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_logical_xor_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_logical_xor_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_logical_xor_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_logical_xor_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                        const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_logical_xor_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->eor(dst.b16, src1.b16, src2.b16);
    h->ld1r(aux.s, table_val2("one"));
    h->and_(dst.b16, dst.b16, aux.b16);
}

void jit_logical_xor_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
}

std::set<std::vector<element::Type>> jit_logical_xor_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}};
}

/// BITWISE_AND ///
jit_bitwise_and_emitter::jit_bitwise_and_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

jit_bitwise_and_emitter::jit_bitwise_and_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

size_t jit_bitwise_and_emitter::get_inputs_count() const {
    return 2;
}

void jit_bitwise_and_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                        const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_bitwise_and_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(
        exec_prc_ == ov::element::i8 || exec_prc_ == ov::element::u8 || exec_prc_ == ov::element::i32,
        "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src0 = TReg(in_vec_idxs[0]);
    const TReg src1 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    h->and_(dst.b16, src0.b16, src1.b16);
}

std::set<std::vector<element::Type>> jit_bitwise_and_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::i8, element::i8}, {element::u8, element::u8}, {element::i32, element::i32}};
}

/// BITWISE_NOT ///
jit_bitwise_not_emitter::jit_bitwise_not_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

jit_bitwise_not_emitter::jit_bitwise_not_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

size_t jit_bitwise_not_emitter::get_inputs_count() const {
    return 1;
}

void jit_bitwise_not_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                        const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_bitwise_not_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(
        exec_prc_ == ov::element::i8 || exec_prc_ == ov::element::u8 || exec_prc_ == ov::element::i32,
        "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src = TReg(in_vec_idxs[0]);
    const TReg dst = TReg(out_vec_idxs[0]);

    h->not_(dst.b16, src.b16);
}

std::set<std::vector<element::Type>> jit_bitwise_not_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::i8}, {element::u8}, {element::i32}};
}

/// BITWISE_OR ///
jit_bitwise_or_emitter::jit_bitwise_or_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                               const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

jit_bitwise_or_emitter::jit_bitwise_or_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                               const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

size_t jit_bitwise_or_emitter::get_inputs_count() const {
    return 2;
}

void jit_bitwise_or_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_bitwise_or_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(
        exec_prc_ == ov::element::i8 || exec_prc_ == ov::element::u8 || exec_prc_ == ov::element::i32,
        "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src0 = TReg(in_vec_idxs[0]);
    const TReg src1 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    h->orr(dst.b16, src0.b16, src1.b16);
}

std::set<std::vector<element::Type>> jit_bitwise_or_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::i8, element::i8}, {element::u8, element::u8}, {element::i32, element::i32}};
}

/// BITWISE_XOR ///
jit_bitwise_xor_emitter::jit_bitwise_xor_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

jit_bitwise_xor_emitter::jit_bitwise_xor_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

size_t jit_bitwise_xor_emitter::get_inputs_count() const {
    return 2;
}

void jit_bitwise_xor_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                        const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_bitwise_xor_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                       const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(
        exec_prc_ == ov::element::i8 || exec_prc_ == ov::element::u8 || exec_prc_ == ov::element::i32,
        "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src0 = TReg(in_vec_idxs[0]);
    const TReg src1 = TReg(in_vec_idxs[1]);
    const TReg dst = TReg(out_vec_idxs[0]);

    h->eor(dst.b16, src0.b16, src1.b16);
}

std::set<std::vector<element::Type>> jit_bitwise_xor_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::i8, element::i8}, {element::u8, element::u8}, {element::i32, element::i32}};
}

/// MAX ///
jit_maximum_emitter::jit_maximum_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_maximum_emitter::jit_maximum_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_maximum_emitter::get_inputs_count() const {
    return 2;
}

void jit_maximum_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_maximum_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src1 = TReg(in_vec_idxs[0]);
    auto src2 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->smax(dst.s, src1.s, src2.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->fmaxnm(dst.s, src1.s, src2.s);
    }
}

std::set<std::vector<element::Type>> jit_maximum_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// MIN ///
jit_minimum_emitter::jit_minimum_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_minimum_emitter::jit_minimum_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_minimum_emitter::get_inputs_count() const {
    return 2;
}

void jit_minimum_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_minimum_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src1 = TReg(in_vec_idxs[0]);
    auto src2 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->smin(dst.s, src1.s, src2.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->fminnm(dst.s, src1.s, src2.s);
    }
}

std::set<std::vector<element::Type>> jit_minimum_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// MISH ///
jit_mish_emitter::jit_mish_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, node);
}

jit_mish_emitter::jit_mish_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, exec_prc);
}

size_t jit_mish_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_mish_emitter::get_aux_vecs_count() const {
    return std::max<size_t>(exp_emitter->get_aux_vecs_count() + 1, 2);
}

size_t jit_mish_emitter::get_aux_gprs_count() const {
    return exp_emitter->get_aux_gprs_count() + 1;
}

void jit_mish_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_mish_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    // An equation other than mish(x) = x*tanh(srelu(x)) was used
    // to calculate mish, but it should be remembered that it is equivalent
    // equation, it uses the following rule:
    // tanh(x) = (e^x - e^-x) / (e^x + e^-x),
    // hence the equation for mish can take the form:
    // mish(x) = x * ((e^x + 1)^2 - 1)/((e^x + 1)^2 + 1).
    // This option was chosen because computing tanh requires more registers
    // than exp, and also requires more constants to be stored in memory,
    // making the algorithm slower.

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);
    const TReg vmm_aux0(aux_vec_idxs[0]);
    const TReg vmm_aux2(aux_vec_idxs[std::max<size_t>(exp_emitter->get_aux_vecs_count(), 1)]);

    h->ld1r(vmm_aux0.s, table_val2("fwd_mish_max_x_for_equation_f"));
    h->fminnm(vmm_aux2.s, vmm_src.s, vmm_aux0.s);

    exp_emitter->emit_code({vmm_aux2.getIdx()}, {vmm_aux2.getIdx()}, aux_vec_idxs, aux_gpr_idxs);

    // (e^x+1)^2
    h->fmov(vmm_aux0.s, 1.F);
    h->fadd(vmm_aux2.s, vmm_aux2.s, vmm_aux0.s);
    h->fmul(vmm_dst.s, vmm_aux2.s, vmm_aux2.s);

    // save (e^x+1)^2 as it appears in both the denominator and the numerator
    const TReg vmm_aux_src(aux_vec_idxs[1]);
    h->mov(vmm_aux_src.b16, vmm_dst.b16);

    // x * ((e^x + 1)^2 - 1) / ((e^x + 1)^2 + 1)
    h->fsub(vmm_aux_src.s, vmm_aux_src.s, vmm_aux0.s);
    h->fadd(vmm_dst.s, vmm_dst.s, vmm_aux0.s);
    h->fdiv(vmm_dst.s, vmm_aux_src.s, vmm_dst.s);
    h->fmul(vmm_dst.s, vmm_dst.s, vmm_src.s);
}

void jit_mish_emitter::register_table_entries() {
    push_arg_entry_of("fwd_mish_max_x_for_equation_f", 0x42317217, true);
    push_arg_entry_of("bwd_mish_max_x_for_equation_f", 0x41b17217, true);
}

void jit_mish_emitter::emit_data() const {
    jit_emitter::emit_data();
    exp_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_mish_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// MOD ///
jit_mod_emitter::jit_mod_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_mod_emitter::jit_mod_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                 dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                 const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_mod_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_mod_emitter::get_aux_vecs_count() const {
    return 1;
}

void jit_mod_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_mod_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto dividend = TReg(in_vec_idxs[0]);
    auto divisor = TReg(in_vec_idxs[1]);
    auto r = TReg(out_vec_idxs[0]);
    auto aux = TReg(aux_vec_idxs[0]);

    h->fdiv(aux.s, dividend.s, divisor.s);
    h->frintz(aux.s, aux.s);
    h->fmul(aux.s, aux.s, divisor.s);
    h->fsub(r.s, dividend.s, aux.s);
}

std::set<std::vector<element::Type>> jit_mod_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}};
}

/// MUL_ADD ///
jit_mul_add_emitter::jit_mul_add_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_mul_add_emitter::jit_mul_add_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_mul_add_emitter::get_inputs_count() const {
    return 3;
}

size_t jit_mul_add_emitter::get_aux_vecs_count() const {
    return exec_prc_ == ov::element::i32 ? 0 : 1;
}

void jit_mul_add_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_mul_add_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        const TReg src0(in_vec_idxs[0]);
        const TReg src1(in_vec_idxs[1]);
        const TReg src2(in_vec_idxs[2]);
        if (dst.getIdx() == in_vec_idxs[2]) {
            h->mla(dst.s, src0.s, src1.s);
        } else {
            h->mul(dst.s, src0.s, src1.s);
            h->add(dst.s, dst.s, src2.s);
        }
        return;
    }

    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    TReg mul0(in_vec_idxs[0]);
    if (dst.getIdx() == in_vec_idxs[0]) {
        TReg aux(aux_vec_idxs[0]);
        TReg src0(in_vec_idxs[0]);
        h->mov(aux.b16, src0.b16);
        mul0 = aux;
    }

    TReg mul1(in_vec_idxs[1]);
    if (dst.getIdx() == in_vec_idxs[1]) {
        TReg aux(aux_vec_idxs[0]);
        TReg src1(in_vec_idxs[1]);
        h->mov(aux.b16, src1.b16);
        mul1 = aux;
    }

    if (dst.getIdx() != in_vec_idxs[2]) {
        TReg src2(in_vec_idxs[2]);
        h->mov(dst.b16, src2.b16);
    }

    h->fmla(dst.s, mul0.s, mul1.s);
}

std::set<std::vector<element::Type>> jit_mul_add_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32, element::f32}, {element::i32, element::i32, element::i32}};
}

/// MULTIPLY ///
jit_multiply_emitter::jit_multiply_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_multiply_emitter::jit_multiply_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_multiply_emitter::get_inputs_count() const {
    return 2;
}

void jit_multiply_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_multiply_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src0 = TReg(in_vec_idxs[0]);
    auto src1 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->mul(dst.s, src0.s, src1.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->uni_fmul(dst.s, src0.s, src1.s);
    }
}

std::set<std::vector<element::Type>> jit_multiply_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// POWER ///
jit_power_static_emitter::jit_power_static_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                   const std::shared_ptr<ov::Node>& node,
                                                   const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, node, exec_prc) {
    auto powerStaticNode = ov::as_type_ptr<ov::snippets::op::PowerStatic>(node);
    if (powerStaticNode == nullptr) {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to snippets::op::PowerStatic");
    }

    power = powerStaticNode->get_power();
    scale = 1.F;
    shift = 0.F;

    prepare_table();
}

jit_power_static_emitter::jit_power_static_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                   const float power,
                                                   const float scale,
                                                   const float shift,
                                                   const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc),
      power(power),
      scale(scale),
      shift(shift) {
    prepare_table();
}

size_t jit_power_static_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_power_static_emitter::get_aux_vecs_count() const {
    return 1;
}

size_t jit_power_static_emitter::get_aux_gprs_count() const {
    return 2;
}

void jit_power_static_emitter::register_table_entries() {
    push_arg_entry_of("power", dnnl::impl::float2int(power), true);
    push_arg_entry_of("scale", dnnl::impl::float2int(scale), true);
    push_arg_entry_of("shift", dnnl::impl::float2int(shift), true);
}

std::set<std::vector<element::Type>> jit_power_static_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_power_static_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                         const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_power_static_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                        const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto dst = TReg(out_vec_idxs[0]);

    if (power == 0.F) {
        h->fmov(dst.s, 1.);
        return;
    }

    bool get_from_dst = false;
    const auto src = [&in_vec_idxs, &out_vec_idxs, &get_from_dst]() -> TReg {
        return get_from_dst ? TReg(out_vec_idxs[0]) : TReg(in_vec_idxs[0]);
    };

    auto aux = TReg(aux_vec_idxs[0]);
    if (scale != 1.F) {
        auto adr = table_val2("scale");
        h->ld1r(aux.s, adr);
        h->fmul(dst.s, src().s, aux.s);
        get_from_dst = true;
    }

    if (shift != 0.F) {
        auto adr = table_val2("shift");
        h->ld1r(aux.s, adr);
        h->fadd(dst.s, src().s, aux.s);
        get_from_dst = true;
    }

    if (power == 1.F) {
        if (!get_from_dst && (in_vec_idxs[0] != dst.getIdx())) {
            h->mov(dst.b16, src().b16);
        }
        return;
    }

    if (std::floor(power) == power && power > 0) {
        h->mov(aux.b16, src().b16);
        h->fmov(dst.s, 1.);

        auto current_power = static_cast<size_t>(power);
        while (current_power > 0) {
            if (current_power & 1) {
                h->fmul(dst.s, dst.s, aux.s);
            }
            if (current_power > 1) {
                h->fmul(aux.s, aux.s, aux.s);
            }
            current_power = current_power >> 1;
        }
    } else {
        auto pow_f32_addr = reinterpret_cast<uintptr_t>(::powf);

        Xbyak_aarch64::XReg func_reg(aux_gpr_idxs[0]);

        Xbyak_aarch64::SReg s0(0);
        Xbyak_aarch64::SReg s1(1);

        const std::unordered_set<size_t> exclude = {src().getIdx(), dst.getIdx()};
        store_context(exclude);
        h->str(Xbyak_aarch64::QReg(src().getIdx()), pre_ptr(h->sp, -32));
        h->ldr(s1, table_val("power"));
        h->str(s1, pre_ptr(h->sp, -16));
        for (auto i = 0; i < 4; i++) {
            const int offset = i * sizeof(float);
            h->ldr(s1, ptr(h->sp));
            h->ldr(s0, ptr(h->sp, 16 + offset));
            h->mov(func_reg, pow_f32_addr);
            h->blr(func_reg);
            h->str(s0, ptr(h->sp, 32 + offset));
        }
        h->add(h->sp, h->sp, 16);
        h->ldr(Xbyak_aarch64::QReg(src().getIdx()), post_ptr(h->sp, 16));
        h->ldr(Xbyak_aarch64::QReg(dst.getIdx()), post_ptr(h->sp, 16));
        restore_context(exclude);
    }
}

/// POWER DYNAMIC ///
jit_power_dynamic_emitter::jit_power_dynamic_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                     const std::shared_ptr<ov::Node>& node,
                                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, node, exec_prc) {}

jit_power_dynamic_emitter::jit_power_dynamic_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_power_dynamic_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_power_dynamic_emitter::get_aux_gprs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_power_dynamic_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}};
}

void jit_power_dynamic_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                          const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_power_dynamic_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                         const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto src0 = TReg(in_vec_idxs[0]);
    auto src1 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    auto pow_f32_addr = reinterpret_cast<uintptr_t>(::powf);

    Xbyak_aarch64::XReg func_reg(aux_gpr_idxs[0]);

    Xbyak_aarch64::SReg s0(0);
    Xbyak_aarch64::SReg s1(1);

    const std::unordered_set<size_t> exclude = {src0.getIdx(), src1.getIdx(), dst.getIdx()};
    store_context(exclude);
    h->str(Xbyak_aarch64::QReg(src0.getIdx()), pre_ptr(h->sp, -32));
    h->str(Xbyak_aarch64::QReg(src1.getIdx()), pre_ptr(h->sp, -16));
    for (auto i = 0; i < 4; i++) {
        const int offset = i * sizeof(float);
        h->ldr(s1, ptr(h->sp, offset));
        h->ldr(s0, ptr(h->sp, 16 + offset));
        h->mov(func_reg, pow_f32_addr);
        h->blr(func_reg);
        h->str(s0, ptr(h->sp, 32 + offset));
    }
    h->ldr(Xbyak_aarch64::QReg(src1.getIdx()), post_ptr(h->sp, 16));
    h->ldr(Xbyak_aarch64::QReg(src0.getIdx()), post_ptr(h->sp, 16));
    h->ldr(Xbyak_aarch64::QReg(dst.getIdx()), post_ptr(h->sp, 16));
    restore_context(exclude);
}

/// PRELU ///
jit_prelu_emitter::jit_prelu_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_prelu_emitter::jit_prelu_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_prelu_emitter::get_inputs_count() const {
    return 2;
}

size_t jit_prelu_emitter::get_aux_vecs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_prelu_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}};
}

void jit_prelu_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_prelu_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto tmp = TReg(aux_vec_idxs[0]);
    auto src1 = TReg(in_vec_idxs[0]);
    auto src2 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    h->fcmge(dst.s, src1.s, 0.0);
    h->fmul(tmp.s, src1.s, src2.s);
    h->bsl(dst.b16, src1.b16, tmp.b16);
}

/// RELU ///
jit_relu_emitter::jit_relu_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    if (const auto leaky_relu = ov::as_type_ptr<LeakyReluNode>(node)) {
        alpha = leaky_relu->get_slope();
    } else if (ov::is_type<ov::op::v0::Relu>(node)) {
        alpha = 0.F;
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to LeakyReluNode or ReluNode");
    }
    prepare_table();
}

bool jit_relu_emitter::is_relu() const {
    return alpha == 0.F;
}

jit_relu_emitter::jit_relu_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   float alpha,
                                   const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc),
      alpha(alpha) {
    prepare_table();
}

size_t jit_relu_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_relu_emitter::get_aux_vecs_count() const {
    return (!is_relu()) ? 2 : 1;
}

size_t jit_relu_emitter::get_aux_gprs_count() const {
    return (!is_relu()) ? 1 : 0;
}

std::set<std::vector<element::Type>> jit_relu_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_relu_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_relu_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vsrc(in_vec_idxs[0]);
    const TReg vdst(out_vec_idxs[0]);

    if (is_relu()) {
        // ReLU case: dst = max(src, 0)
        const TReg vzero(aux_vec_idxs[0]);

        h->eor(vzero.b16, vzero.b16, vzero.b16);  // vzero = 0
        h->fmaxnm(vdst.s, vsrc.s, vzero.s);
    } else {
        // Leaky ReLU case: dst = (x > 0) ? x : alpha * x
        const TReg vtemp1(aux_vec_idxs[0]);
        const TReg vtemp2(aux_vec_idxs[1]);

        h->ld1r(vtemp1.s, table_val2("alpha"));    // load alpha
        h->fmul(vtemp2.s, vsrc.s, vtemp1.s);       // vtemp = alpha * x
        h->fcmle(vtemp1.s, vsrc.s, 0.0F);          // vmask = (x > 0) ? 1 : 0
        h->bif(vtemp2.b16, vsrc.b16, vtemp1.b16);  // vtemp2 = (x > 0) ? x : alpha * x
        h->mov(vdst.b16, vtemp2.b16);              // dst = (x > 0) ? x : alpha * x
    }
}

void jit_relu_emitter::register_table_entries() {
    if (!is_relu()) {
        push_arg_entry_of("alpha", dnnl::impl::float2int(alpha), true);
    }
}

/// ROUND_HALF_AWAY_FROM_ZERO ///
jit_round_half_away_from_zero_emitter::jit_round_half_away_from_zero_emitter(
    dnnl::impl::cpu::aarch64::jit_generator_t* host,
    dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
    const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_round_half_away_from_zero_emitter::jit_round_half_away_from_zero_emitter(
    dnnl::impl::cpu::aarch64::jit_generator_t* host,
    dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
    const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_round_half_away_from_zero_emitter::get_inputs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_round_half_away_from_zero_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_round_half_away_from_zero_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                                      const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_round_half_away_from_zero_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                                     const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);

    h->frinta(dst.s, src.s);
}

/// ROUND_HALF_TO_EVEN ///
jit_round_half_to_even_emitter::jit_round_half_to_even_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                               const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_round_half_to_even_emitter::jit_round_half_to_even_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                               const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_round_half_to_even_emitter::get_inputs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_round_half_to_even_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_round_half_to_even_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                               const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_round_half_to_even_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                              const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;

    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);

    h->frintn(dst.s, src.s);
}

/// SELECT ///
jit_select_emitter::jit_select_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, get_arithmetic_binary_exec_precision(node)) {}
jit_select_emitter::jit_select_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_select_emitter::get_inputs_count() const {
    return 3;
}

size_t jit_select_emitter::get_aux_vecs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_select_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32, element::f32}};
}

void jit_select_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_select_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src1 = TReg(in_vec_idxs[0]);
    const TReg src2 = TReg(in_vec_idxs[1]);
    const TReg src3 = TReg(in_vec_idxs[2]);
    const TReg dst = TReg(out_vec_idxs[0]);
    const TReg aux = TReg(aux_vec_idxs[0]);

    h->eor(aux.b16, aux.b16, aux.b16);
    h->fcmgt(aux.s, src1.s, aux.s);

    h->bsl(aux.b16, src2.b16, src3.b16);
    h->mov(dst.b16, aux.b16);
}

/// SIGMOID ///
jit_sigmoid_emitter::jit_sigmoid_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, node);
}

jit_sigmoid_emitter::jit_sigmoid_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                         dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                         const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, exec_prc);
}

size_t jit_sigmoid_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_sigmoid_emitter::get_aux_vecs_count() const {
    return exp_emitter->get_aux_vecs_count() + 2;
}

size_t jit_sigmoid_emitter::get_aux_gprs_count() const {
    return exp_emitter->get_aux_gprs_count() + 1;
}

void jit_sigmoid_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OPENVINO_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_sigmoid_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);

    const TReg vmm_aux0(aux_vec_idxs[exp_emitter->get_aux_vecs_count() + 1]);
    const TReg vmm_mask(aux_vec_idxs[exp_emitter->get_aux_vecs_count()]);

    // To avoid exp(x) overflow happened at x > logf(FLT_MAX), negate positive,
    // compute exp(x), where x <= 0 to get 0 <= exp(x) <= 1 and restore value
    // sign at the end. This is possible due to logistic is symmetric function.
    // IMPORTANT: we use vmm_mask for the mask as exp_compute does not use it.
    // we store the original sign and make x negative
    h->eor(vmm_aux0.b16, vmm_aux0.b16, vmm_aux0.b16);
    h->fcmgt(vmm_mask.s, vmm_src.s, vmm_aux0.s);

    h->ld1r(vmm_aux0.s, table_val2("sign_mask"));
    h->orr(vmm_aux0.b16, vmm_src.b16, vmm_aux0.b16);

    exp_emitter->emit_code({vmm_aux0.getIdx()}, out_vec_idxs, aux_vec_idxs, aux_gpr_idxs);

    const TReg vmm_aux1(aux_vec_idxs[0]);
    const TReg vmm_aux2(aux_vec_idxs[1]);
    // dup exp(x)
    h->mov(vmm_aux1.b16, vmm_dst.b16);
    // (exp(x) + 1)
    h->ld1r(vmm_aux0.s, table_val2("one"));
    h->fadd(vmm_aux1.s, vmm_aux1.s, vmm_aux0.s);
    // y = exp(x) / (exp(x) + 1)
    h->fdiv(vmm_dst.s, vmm_dst.s, vmm_aux1.s);

    // Now we have to apply the "symmetry" based on original sign
    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->fsub(vmm_aux2.s, vmm_aux2.s, vmm_dst.s);

    h->bsl(vmm_mask.b16, vmm_aux2.b16, vmm_dst.b16);
    h->mov(vmm_dst.b16, vmm_mask.b16);
}

void jit_sigmoid_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("sign_mask", 0x80000000, true);
}

void jit_sigmoid_emitter::emit_data() const {
    jit_emitter::emit_data();
    exp_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_sigmoid_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// SOFTPLUS ///
jit_softplus_emitter::jit_softplus_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, node);
}

jit_softplus_emitter::jit_softplus_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
    exp_emitter = std::make_unique<jit_exp_emitter>(h, host_isa, exec_prc);
}

size_t jit_softplus_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_softplus_emitter::get_aux_vecs_count() const {
    return std::max<size_t>(exp_emitter->get_aux_vecs_count() + 2, 6);
}

size_t jit_softplus_emitter::get_aux_gprs_count() const {
    return exp_emitter->get_aux_gprs_count() + 1;
}

void jit_softplus_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OPENVINO_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_softplus_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);

    const TReg vmm_mask(aux_vec_idxs[0]);
    const TReg vmm_aux1(aux_vec_idxs[1]);
    const TReg vmm_aux2(aux_vec_idxs[2]);
    const TReg vmm_aux3(aux_vec_idxs[3]);
    const TReg vmm_aux4(aux_vec_idxs[std::max<size_t>(exp_emitter->get_aux_vecs_count(), 4)]);
    const TReg vmm_aux0(aux_vec_idxs[std::max<size_t>(exp_emitter->get_aux_vecs_count() + 1, 5)]);

    // ln(1 + exp(x)) =
    // = ln(1 + exp(n * ln(2) + r)) // divide x by ln(2) and get quot and rem
    // = ln(1 + 2^n * exp(r)) // simplify the exp(n*ln(2)) expression
    // = ln(2 ^ 0 + 2^n * exp(r)) // note 1 = 2^0
    // = ln(2 ^ (n - n) + 2^n * exp(r)) // 2^0 = 2^(n-n)
    // = ln(2 ^ n * (2^-n + exp(r))) // factorize with 2^n
    // = n * ln(2) + ln(2^-n + exp(r)) // take the 2^n factor out of the ln

    // to prevent overflow for n = -128, which is not representable by fp32
    // we modify the above formula to
    // = n * ln(2) + ln((2^-(n-1) + 2 * exp(r))/2)

    h->ld1r(vmm_aux0.s, table_val2("exp_ln_flt_min_f"));  // load min allowed value
    h->mov(vmm_aux1.b16, vmm_src.b16);
    h->fmaxnm(vmm_dst.s, vmm_aux1.s, vmm_aux0.s);

    h->ld1r(vmm_aux0.s, table_val2("inv_ln2"));
    h->fmul(vmm_aux2.s, vmm_dst.s, vmm_aux0.s);
    h->frintm(vmm_aux3.s, vmm_aux2.s);
    h->fcvtzs(vmm_aux4.s, vmm_aux3.s);

    // Compute remainder r = x - n*ln2
    h->scvtf(vmm_aux2.s, vmm_aux4.s);
    h->ld1r(vmm_aux0.s, table_val2("ln2"));
    h->fmul(vmm_aux1.s, vmm_aux0.s, vmm_aux2.s);
    h->fsub(vmm_aux0.s, vmm_src.s, vmm_aux1.s);

    exp_emitter->emit_code({vmm_aux0.getIdx()}, out_vec_idxs, aux_vec_idxs, aux_gpr_idxs);

    h->scvtf(vmm_aux3.s, vmm_aux4.s);  // float n

    // For positive n: ln(1+e^r*2^n)
    // = n*ln2 + ln((2^-(n-1)+2e^r)*0.5)
    h->ld1r(vmm_aux4.s, table_val2("bias_float"));
    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->fsub(vmm_aux2.s, vmm_aux3.s, vmm_aux2.s);  // n-1
    h->fneg(vmm_aux2.s, vmm_aux2.s);
    h->fadd(vmm_aux2.s, vmm_aux2.s, vmm_aux4.s);
    h->fcvtzu(vmm_aux2.s, vmm_aux2.s);
    h->sqshl(vmm_aux2.d, vmm_aux2.d, 23);  // 2^-(n-1)

    h->fadd(vmm_aux0.s, vmm_dst.s, vmm_dst.s);
    h->fadd(vmm_aux0.s, vmm_aux0.s, vmm_aux2.s);
    h->ld1r(vmm_aux2.s, table_val2("half"));
    h->fmul(vmm_aux0.s, vmm_aux0.s, vmm_aux2.s);  // (2*exp(r) + 2^-(n-1))/2

    h->ushr(vmm_aux1.s, vmm_aux0.s, 23);  // exponent (k)
    h->scvtf(vmm_aux1.s, vmm_aux1.s);
    h->ld1r(vmm_aux2.s, table_val2("one"));
    h->fadd(vmm_aux1.s, vmm_aux1.s, vmm_aux2.s);  // k + 1
    h->ld1r(vmm_aux2.s, table_val2("bias_float"));
    h->fsub(vmm_aux1.s, vmm_aux1.s, vmm_aux2.s);  // unbiased exponent (k+1)

    h->ld1r(vmm_aux2.s, table_val2("mantissa_mask"));
    h->and_(vmm_aux0.b16, vmm_aux0.b16, vmm_aux2.b16);
    h->ld1r(vmm_aux2.s, table_val2("bias_mask"));
    h->orr(vmm_aux0.b16, vmm_aux0.b16, vmm_aux2.b16);  // normalized fraction y= 1.mantissa
    h->ld1r(vmm_aux2.s, table_val2("half"));           // y' = y/2, y' is between (1, 0.5)
    h->fmul(vmm_aux0.s, vmm_aux0.s, vmm_aux2.s);
    h->ld1r(vmm_aux2.s, table_val2("one"));
    // y'' = 1 - y' for log computation, y'' is between (0, -0.5)
    // for better log approximation with 8th degree polynomial
    h->fsub(vmm_aux0.s, vmm_aux0.s, vmm_aux2.s);

    // Log polynomial approximation: log(1+y'') using Taylor series
    h->ld1r(vmm_aux2.s, table_val2("log_pol6"));
    h->ld1r(vmm_aux4.s, table_val2("log_pol5"));
    h->fmla(vmm_aux4.s, vmm_aux2.s, vmm_aux0.s);
    h->mov(vmm_dst.b16, vmm_aux4.b16);
    h->ld1r(vmm_aux4.s, table_val2("log_pol4"));
    h->fmla(vmm_aux4.s, vmm_dst.s, vmm_aux0.s);
    h->mov(vmm_dst.b16, vmm_aux4.b16);
    h->ld1r(vmm_aux4.s, table_val2("log_pol3"));
    h->fmla(vmm_aux4.s, vmm_dst.s, vmm_aux0.s);
    h->mov(vmm_dst.b16, vmm_aux4.b16);
    h->ld1r(vmm_aux4.s, table_val2("log_pol2"));
    h->fmla(vmm_aux4.s, vmm_dst.s, vmm_aux0.s);
    h->mov(vmm_dst.b16, vmm_aux4.b16);
    h->ld1r(vmm_aux4.s, table_val2("log_pol1"));
    h->fmla(vmm_aux4.s, vmm_dst.s, vmm_aux0.s);
    h->mov(vmm_dst.b16, vmm_aux4.b16);
    h->ld1r(vmm_aux4.s, table_val2("log_pol0"));
    h->fmla(vmm_aux4.s, vmm_dst.s, vmm_aux0.s);
    h->mov(vmm_dst.b16, vmm_aux4.b16);
    h->ld1r(vmm_aux4.s, table_val2("one"));
    h->fmla(vmm_aux4.s, vmm_dst.s, vmm_aux0.s);
    h->mov(vmm_dst.b16, vmm_aux4.b16);
    h->fmul(vmm_dst.s, vmm_aux0.s, vmm_dst.s);

    h->ld1r(vmm_aux4.s, table_val2("ln2"));
    h->fadd(vmm_aux1.s, vmm_aux1.s, vmm_aux3.s);
    h->fmla(vmm_dst.s, vmm_aux1.s, vmm_aux4.s);

    // x > 20.0 returns x
    h->ld1r(vmm_aux0.s, table_val2("threshold"));
    h->fcmgt(vmm_mask.s, vmm_src.s, vmm_aux0.s);
    h->bsl(vmm_mask.b16, vmm_src.b16, vmm_dst.b16);
    h->mov(vmm_dst.b16, vmm_mask.b16);
}

void jit_softplus_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("zero", 0x00000000, true);
    push_arg_entry_of("half", 0x3f000000, true);
    push_arg_entry_of("bias_float", 0x42fe0000, true);
    push_arg_entry_of("ln2", 0x3f317218, true);
    push_arg_entry_of("inv_ln2", 0x3fb8aa3b, true);
    push_arg_entry_of("threshold", 0x41a00000, true);
    push_arg_entry_of("mantissa_mask", 0x007fffff, true);
    push_arg_entry_of("bias_mask", 0x3f800000, true);
    push_arg_entry_of("exp_ln_flt_min_f", 0xc2aeac50, true);
    push_arg_entry_of("log_pol0", 0xbf000000, true);
    push_arg_entry_of("log_pol1", 0x3eaaaa9f, true);
    push_arg_entry_of("log_pol2", 0xbe800000, true);
    push_arg_entry_of("log_pol3", 0x3e4ccccd, true);
    push_arg_entry_of("log_pol4", 0xbe2aaac1, true);
    push_arg_entry_of("log_pol5", 0x3e12491b, true);
    push_arg_entry_of("log_pol6", 0xbe000000, true);
}

void jit_softplus_emitter::emit_data() const {
    jit_emitter::emit_data();
    exp_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_softplus_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// SOFT_SIGN ///
jit_soft_sign_emitter::jit_soft_sign_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_soft_sign_emitter::jit_soft_sign_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                             dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                             const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_soft_sign_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_soft_sign_emitter::get_aux_vecs_count() const {
    return 2;
}

size_t jit_soft_sign_emitter::get_aux_gprs_count() const {
    return 1;
}

void jit_soft_sign_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                      const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OPENVINO_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_soft_sign_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg src(in_vec_idxs[0]);
    const TReg dst(out_vec_idxs[0]);
    const TReg aux1(aux_vec_idxs[0]);
    const TReg aux2(aux_vec_idxs[1]);

    h->fabs(aux1.s, src.s);
    h->ld1r(aux2.s, table_val2("one"));
    h->fadd(aux1.s, aux1.s, aux2.s);
    h->fdiv(dst.s, src.s, aux1.s);
}

void jit_soft_sign_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
}

std::set<std::vector<element::Type>> jit_soft_sign_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// ERFINV ///
jit_erfinv_emitter::jit_erfinv_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

jit_erfinv_emitter::jit_erfinv_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                       dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                       [[maybe_unused]] const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, ov::element::f32) {
    prepare_table();
}

size_t jit_erfinv_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_erfinv_emitter::get_aux_vecs_count() const {
    return 6;
}

size_t jit_erfinv_emitter::get_aux_gprs_count() const {
    return 1;
}

std::set<std::vector<element::Type>> jit_erfinv_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

void jit_erfinv_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                   const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OPENVINO_THROW("Can't create jit eltwise kernel for erfinv");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_erfinv_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);
    // Register assignments:
    //  aux0 = saved x (live until final multiply)
    //  aux1 = v bits (copy for exponent extraction) → e+1 int/float → log(v) → w
    //  aux2 = v bits (for mantissa extraction) → h_log → r1 → r2
    //  aux3 = log/branch1 poly accumulator → poly1
    //  aux4 = coeff temp / branch2 acc → poly2
    //  aux5 = branch2 running result temp
    const TReg aux0(aux_vec_idxs[0]);
    const TReg aux1(aux_vec_idxs[1]);
    const TReg aux2(aux_vec_idxs[2]);
    const TReg aux3(aux_vec_idxs[3]);
    const TReg aux4(aux_vec_idxs[4]);
    const TReg aux5(aux_vec_idxs[5]);

    // Save x for final sign-carry multiply
    h->mov(aux0.b16, vmm_src.b16);

    // v = 1 - x²: compute in aux2 (bit pattern preserved for mantissa extraction)
    h->fmul(aux2.s, vmm_src.s, vmm_src.s);  // x²
    h->fneg(aux2.s, aux2.s);                // -x²
    h->ld1r(aux4.s, table_val2("one"));
    h->fadd(aux2.s, aux2.s, aux4.s);  // v = 1 - x²

    // Copy v to aux1 for exponent extraction (aux2 keeps v bits for mantissa)
    h->mov(aux1.b16, aux2.b16);

    // Extract integer biased exponent k = v_bits >> 23, convert to float, subtract 126.0f
    h->ushr(aux1.s, aux1.s, 23);  // k (int32)
    h->scvtf(aux1.s, aux1.s);     // k as float
    h->ld1r(aux4.s, table_val2("float126"));
    h->fsub(aux1.s, aux1.s, aux4.s);  // (e+1) as float

    // Extract mantissa from aux2 (v bits) and compute h = f/2 - 1
    h->ld1r(aux4.s, table_val2("mantissa_mask"));
    h->and_(aux2.b16, aux2.b16, aux4.b16);  // mantissa bits
    h->ld1r(aux4.s, table_val2("one"));
    h->orr(aux2.b16, aux2.b16, aux4.b16);  // f = 1.mantissa ∈ [1, 2)
    h->ld1r(aux4.s, table_val2("half"));
    h->fmul(aux2.s, aux2.s, aux4.s);  // f/2 ∈ [0.5, 1)
    h->ld1r(aux4.s, table_val2("one"));
    h->fsub(aux2.s, aux2.s, aux4.s);  // h = f/2 - 1 ∈ [-0.5, 0)

    // Log polynomial Horner: log(1+h) = h*(1+h*(p0+h*(p1+...h*p6)))
    // Pattern: init aux3 with highest coeff, then for each lower coeff:
    //          load coeff into aux4, fmla(aux4, aux3, h) = aux4 += aux3*h, mov aux3=aux4
    h->ld1r(aux3.s, table_val2("log_pol6"));
    h->ld1r(aux4.s, table_val2("log_pol5"));
    h->fmla(aux4.s, aux3.s, aux2.s);  // aux4 = p5 + p6*h
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("log_pol4"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("log_pol3"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("log_pol2"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("log_pol1"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("log_pol0"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("one"));  // constant 1.0 factor
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->fmul(aux3.s, aux2.s, aux3.s);  // log(1+h) = h * poly; aux2 freed

    // Combine: log(v) = (e+1)*ln2 + log(y); then w = -log(v)
    h->ld1r(aux4.s, table_val2("ln2"));
    h->fmla(aux3.s, aux1.s, aux4.s);  // aux3 += (e+1)*ln2 = log(v); aux4 freed
    h->fneg(aux1.s, aux3.s);          // aux1 = w = -log(v); aux3 freed

    // Branch 1: poly1 = Giles poly(r1), r1 = w - 2.5
    h->ld1r(aux4.s, table_val2("two_point_five"));
    h->fsub(aux2.s, aux1.s, aux4.s);  // r2 = w - 2.5 in aux2
    h->ld1r(aux3.s, table_val2("e1_c8"));
    h->ld1r(aux4.s, table_val2("e1_c7"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("e1_c6"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("e1_c5"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("e1_c4"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("e1_c3"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("e1_c2"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("e1_c1"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);
    h->ld1r(aux4.s, table_val2("e1_c0"));
    h->fmla(aux4.s, aux3.s, aux2.s);
    h->mov(aux3.b16, aux4.b16);  // aux3 = poly1; aux2(r1) freed

    // Branch 2: poly2 = Giles poly(r2), r2 = sqrt(w) - 3.0
    h->fsqrt(aux2.s, aux1.s);  // sqrt(w)
    h->ld1r(aux4.s, table_val2("three"));
    h->fsub(aux2.s, aux2.s, aux4.s);  // r2 = sqrt(w) - 3.0
    h->ld1r(aux4.s, table_val2("e2_c8"));
    h->ld1r(aux5.s, table_val2("e2_c7"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);
    h->ld1r(aux5.s, table_val2("e2_c6"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);
    h->ld1r(aux5.s, table_val2("e2_c5"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);
    h->ld1r(aux5.s, table_val2("e2_c4"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);
    h->ld1r(aux5.s, table_val2("e2_c3"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);
    h->ld1r(aux5.s, table_val2("e2_c2"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);
    h->ld1r(aux5.s, table_val2("e2_c1"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);
    h->ld1r(aux5.s, table_val2("e2_c0"));
    h->fmla(aux5.s, aux4.s, aux2.s);
    h->mov(aux4.b16, aux5.b16);  // aux4 = poly2; aux2(r2), aux5 freed

    // Blend: select poly1 (aux3) where w<5, poly2 (aux4) otherwise; mask in aux2
    h->ld1r(aux2.s, table_val2("five"));
    h->fcmgt(aux2.s, aux2.s, aux1.s);      // aux2 = (5.0 > w) = (w < 5.0)
    h->bsl(aux2.b16, aux3.b16, aux4.b16);  // aux2 = mask ? poly1 : poly2
    h->fmul(vmm_dst.s, aux2.s, aux0.s);    // dst = blend * x

    // Special-case handling: |x| >= 1 → ±inf; |x| > 1 → NaN
    // Reuse aux1..aux5 (all free); aux0 holds saved x.
    // abs_x = |x|
    h->ld1r(aux3.s, table_val2("abs_mask"));
    h->and_(aux1.b16, aux0.b16, aux3.b16);  // aux1 = abs_x

    // inf_signed = copysign(+inf, x) = (x & sign_mask) | pos_inf
    h->ld1r(aux3.s, table_val2("sign_mask"));
    h->and_(aux2.b16, aux0.b16, aux3.b16);  // sign bit
    h->ld1r(aux3.s, table_val2("pos_inf"));
    h->orr(aux2.b16, aux2.b16, aux3.b16);  // aux2 = ±inf

    // ge1_mask = (abs_x >= 1.0): fcmge sets all-1s where abs_x >= 1
    h->ld1r(aux3.s, table_val2("one"));
    h->fcmge(aux4.s, aux1.s, aux3.s);         // aux4 = (abs_x >= 1.0) mask
    h->bsl(aux4.b16, aux2.b16, vmm_dst.b16);  // aux4 = (ge1) ? ±inf : dst
    h->mov(vmm_dst.b16, aux4.b16);

    // gt1_mask = (abs_x > 1.0): fcmgt
    h->fcmgt(aux4.s, aux1.s, aux3.s);  // aux4 = (abs_x > 1.0) mask
    h->ld1r(aux3.s, table_val2("qnan"));
    h->bsl(aux4.b16, aux3.b16, vmm_dst.b16);  // aux4 = (gt1) ? NaN : dst
    h->mov(vmm_dst.b16, aux4.b16);
}

void jit_erfinv_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("half", 0x3f000000, true);
    push_arg_entry_of("sign_mask", 0x80000000, true);
    push_arg_entry_of("abs_mask", 0x7fffffff, true);
    push_arg_entry_of("pos_inf", 0x7f800000, true);
    push_arg_entry_of("qnan", 0x7fc00000, true);
    push_arg_entry_of("mantissa_mask", 0x007fffff, true);
    push_arg_entry_of("float126", 0x42fc0000, true);  // 126.0f
    push_arg_entry_of("ln2", 0x3f317218, true);
    push_arg_entry_of("two_point_five", 0x40200000, true);
    push_arg_entry_of("three", 0x40400000, true);
    push_arg_entry_of("five", 0x40a00000, true);
    push_arg_entry_of("log_pol0", 0xbf000000, true);
    push_arg_entry_of("log_pol1", 0x3eaaaa9f, true);
    push_arg_entry_of("log_pol2", 0xbe800000, true);
    push_arg_entry_of("log_pol3", 0x3e4ccccd, true);
    push_arg_entry_of("log_pol4", 0xbe2aaac1, true);
    push_arg_entry_of("log_pol5", 0x3e12491b, true);
    push_arg_entry_of("log_pol6", 0xbe000000, true);
    push_arg_entry_of("e1_c8", 0x32f16588, true);
    push_arg_entry_of("e1_c7", 0x34b84b36, true);
    push_arg_entry_of("e1_c6", 0xb66c7357, true);
    push_arg_entry_of("e1_c5", 0xb6935ac1, true);
    push_arg_entry_of("e1_c4", 0x396532db, true);
    push_arg_entry_of("e1_c3", 0xbaa45408, true);
    push_arg_entry_of("e1_c2", 0xbb88e4ef, true);
    push_arg_entry_of("e1_c1", 0x3e7c8f63, true);
    push_arg_entry_of("e1_c0", 0x3fc02e2f, true);
    push_arg_entry_of("e2_c8", 0xb951f09b, true);
    push_arg_entry_of("e2_c7", 0x38d3b56b, true);
    push_arg_entry_of("e2_c6", 0x3ab0dc72, true);
    push_arg_entry_of("e2_c5", 0xbb70bde7, true);
    push_arg_entry_of("e2_c4", 0x3bbc127b, true);
    push_arg_entry_of("e2_c3", 0xbbf9c5d7, true);
    push_arg_entry_of("e2_c2", 0xbc1aa57e, true);
    push_arg_entry_of("e2_c1", 0x3f8036db, true);
    push_arg_entry_of("e2_c0", 0x40354f7e, true);
}

/// SQUARE_ROOT ///
jit_sqrt_emitter::jit_sqrt_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
}

jit_sqrt_emitter::jit_sqrt_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
}

size_t jit_sqrt_emitter::get_inputs_count() const {
    return 1;
}

void jit_sqrt_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_sqrt_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);

    h->fsqrt(dst.s, src.s);
}

std::set<std::vector<element::Type>> jit_sqrt_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// SQUARED DIFFERENCE ///
jit_squared_difference_emitter::jit_squared_difference_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                               const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_squared_difference_emitter::jit_squared_difference_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                                               dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                                               const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_squared_difference_emitter::get_inputs_count() const {
    return 2;
}

void jit_squared_difference_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                               const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_squared_difference_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                              const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src0 = TReg(in_vec_idxs[0]);
    auto src1 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->sub(dst.s, src0.s, src1.s);
        h->mul(dst.s, dst.s, dst.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->fsub(dst.s, src0.s, src1.s);
        h->fmul(dst.s, dst.s, dst.s);
    }
}

std::set<std::vector<element::Type>> jit_squared_difference_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// SUBTRACT ///
jit_subtract_emitter::jit_subtract_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {}

jit_subtract_emitter::jit_subtract_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                           dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                           const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {}

size_t jit_subtract_emitter::get_inputs_count() const {
    return 2;
}

void jit_subtract_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                     const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_subtract_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                    const std::vector<size_t>& out_vec_idxs) const {
    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src0 = TReg(in_vec_idxs[0]);
    auto src1 = TReg(in_vec_idxs[1]);
    auto dst = TReg(out_vec_idxs[0]);

    if (exec_prc_ == ov::element::i32) {
        h->sub(dst.s, src0.s, src1.s);
    } else {
        OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());
        h->uni_fsub(dst.s, src0.s, src1.s);
    }
}

std::set<std::vector<element::Type>> jit_subtract_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32, element::f32}, {element::i32, element::i32}};
}

/// SWISH ///
jit_swish_emitter::jit_swish_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    const auto swish = ov::as_type_ptr<SwishNode>(node);
    if (swish == nullptr) {
        OV_CPU_JIT_EMITTER_THROW("Can't cast to SwishNode");
    }
    beta = swish->get_alpha();

    prepare_table();
    sigmoid_emitter = std::make_unique<jit_sigmoid_emitter>(h, host_isa, node);
}

jit_swish_emitter::jit_swish_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                     dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                     const float beta,
                                     const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc),
      beta(beta) {
    prepare_table();
    sigmoid_emitter = std::make_unique<jit_sigmoid_emitter>(h, host_isa, exec_prc);
}

size_t jit_swish_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_swish_emitter::get_aux_vecs_count() const {
    return sigmoid_emitter->get_aux_vecs_count() + 2;
}

size_t jit_swish_emitter::get_aux_gprs_count() const {
    return sigmoid_emitter->get_aux_gprs_count() + 1;
}

void jit_swish_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                  const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_swish_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    const TReg vmm_src(in_vec_idxs[0]);
    const TReg vmm_dst(out_vec_idxs[0]);
    const TReg vmm_orig_src(aux_vec_idxs[sigmoid_emitter->get_aux_vecs_count()]);
    const TReg vmm_aux(aux_vec_idxs[sigmoid_emitter->get_aux_vecs_count() + 1]);

    h->mov(vmm_orig_src.b16, vmm_src.b16);

    // x*beta
    h->ld1r(vmm_aux.s, table_val2("beta"));
    h->fmul(vmm_aux.s, vmm_aux.s, vmm_src.s);

    // sigmoid(x*beta)
    sigmoid_emitter->emit_code({vmm_aux.getIdx()}, out_vec_idxs, aux_vec_idxs, aux_gpr_idxs);

    // x*sigmoid(x*beta)
    h->fmul(vmm_dst.s, vmm_dst.s, vmm_orig_src.s);
}

void jit_swish_emitter::register_table_entries() {
    push_arg_entry_of("beta", dnnl::impl::float2int(beta), true);
}

void jit_swish_emitter::emit_data() const {
    jit_emitter::emit_data();
    sigmoid_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_swish_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

/// TANH ///
jit_tanh_emitter::jit_tanh_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const std::shared_ptr<ov::Node>& node)
    : jit_emitter(host, host_isa, node, get_arithmetic_binary_exec_precision(node)) {
    prepare_table();
    sigmoid_emitter = std::make_unique<jit_sigmoid_emitter>(h, host_isa, node);
}

jit_tanh_emitter::jit_tanh_emitter(dnnl::impl::cpu::aarch64::jit_generator_t* host,
                                   dnnl::impl::cpu::aarch64::cpu_isa_t host_isa,
                                   const ov::element::Type exec_prc)
    : jit_emitter(host, host_isa, exec_prc) {
    prepare_table();
    sigmoid_emitter = std::make_unique<jit_sigmoid_emitter>(h, host_isa, exec_prc);
}

size_t jit_tanh_emitter::get_inputs_count() const {
    return 1;
}

size_t jit_tanh_emitter::get_aux_vecs_count() const {
    return sigmoid_emitter->get_aux_vecs_count() + 1;
}

size_t jit_tanh_emitter::get_aux_gprs_count() const {
    return sigmoid_emitter->get_aux_gprs_count() + 1;
}

void jit_tanh_emitter::emit_impl(const std::vector<size_t>& in_vec_idxs,
                                 const std::vector<size_t>& out_vec_idxs) const {
    if (host_isa_ == dnnl::impl::cpu::aarch64::asimd) {
        emit_isa<dnnl::impl::cpu::aarch64::asimd>(in_vec_idxs, out_vec_idxs);
    } else {
        OV_CPU_JIT_EMITTER_THROW("Can't create jit eltwise kernel");
    }
}

template <dnnl::impl::cpu::aarch64::cpu_isa_t isa>
void jit_tanh_emitter::emit_isa(const std::vector<size_t>& in_vec_idxs, const std::vector<size_t>& out_vec_idxs) const {
    OV_CPU_JIT_EMITTER_ASSERT(exec_prc_ == ov::element::f32, "unsupported precision: " + exec_prc_.to_string());

    using TReg = typename dnnl::impl::cpu::aarch64::cpu_isa_traits<isa>::TReg;
    auto src = TReg(in_vec_idxs[0]);
    auto dst = TReg(out_vec_idxs[0]);

    auto aux = TReg(aux_vec_idxs[0]);

    h->ld1r(aux.s, table_val2("two"));
    h->uni_fmul(aux.s, src.s, aux.s);

    sigmoid_emitter->emit_code({aux.getIdx()}, out_vec_idxs, aux_vec_idxs, aux_gpr_idxs);

    h->ld1r(aux.s, table_val2("two"));
    h->uni_fmul(dst.s, aux.s, dst.s);
    h->ld1r(aux.s, table_val2("one"));
    h->uni_fsub(dst.s, dst.s, aux.s);
}

void jit_tanh_emitter::register_table_entries() {
    push_arg_entry_of("one", 0x3f800000, true);
    push_arg_entry_of("two", 0x40000000, true);
}

void jit_tanh_emitter::emit_data() const {
    jit_emitter::emit_data();
    sigmoid_emitter->emit_data();
}

std::set<std::vector<element::Type>> jit_tanh_emitter::get_supported_precisions(
    [[maybe_unused]] const std::shared_ptr<ov::Node>& node) {
    return {{element::f32}};
}

}  // namespace ov::intel_cpu::aarch64
