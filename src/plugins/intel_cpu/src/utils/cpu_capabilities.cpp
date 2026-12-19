// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "cpu_capabilities.hpp"

#include <cstdint>
#include <functional>
#include <iomanip>
#include <ios>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>

#include "cpu/platform.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/precision_support.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include "cpu/x64/cpu_isa_traits.hpp"
#    include "openvino/runtime/system_conf.hpp"
#    include "transformations/snippets/x64/op/brgemm_utils.hpp"
#elif defined(OPENVINO_ARCH_ARM64)
#    include "cpu/aarch64/cpu_isa_traits.hpp"
#    include "openvino/runtime/system_conf.hpp"
#elif defined(OPENVINO_ARCH_RISCV64)
#    include "nodes/kernels/riscv64/cpu_isa_traits.hpp"
#endif

namespace ov::intel_cpu {

namespace {

using Predicate = bool (*)();

const std::map<std::string_view, Predicate, std::less<>>& predicates() {
    static const std::map<std::string_view, Predicate, std::less<>> table = {
        {capability::bf16,
         [] {
             return hasHardwareSupport(ov::element::bf16);
         }},
        {capability::f16,
         [] {
             return hasHardwareSupport(ov::element::f16);
         }},
#if defined(OPENVINO_ARCH_X86_64)
        {capability::ov_avx2, ov::with_cpu_x86_avx2},
        {capability::ov_avx512_core, ov::with_cpu_x86_avx512_core},
        {capability::ov_amx_bf16, ov::with_cpu_x86_avx512_core_amx},
        {capability::ov_amx_fp16, ov::with_cpu_x86_avx512_core_amx_fp16},
        {capability::dnnl_avx2,
         [] {
             return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2);
         }},
        {capability::brgemm_bf16, brgemm_utils::is_bf16_supported},
        {capability::brgemm_f16, brgemm_utils::is_fp16_supported},
        {capability::brgemm_i8, brgemm_utils::is_i8_supported},
        {capability::fp8_bf16,
         [] {
             return hasFp8WeightsDecompressionSupport(ov::element::bf16);
         }},
        {capability::fp8_f16,
         [] {
             return hasFp8WeightsDecompressionSupport(ov::element::f16);
         }},
#elif defined(OPENVINO_ARCH_ARM64)
        {capability::dnnl_asimd,
         [] {
             return dnnl::impl::cpu::aarch64::mayiuse(dnnl::impl::cpu::aarch64::asimd);
         }},
        {capability::ov_dotprod, ov::with_cpu_arm_dotprod},
        {capability::ov_sve, ov::with_cpu_sve},
#elif defined(OPENVINO_ARCH_RISCV64)
        {capability::ov_rvv,
         [] {
             return ov::intel_cpu::riscv64::mayiuse(ov::intel_cpu::riscv64::gv);
         }},
#endif
    };
    return table;
}

constexpr std::string_view exact_isa_prefix = "dnnl.exact_isa.";

}  // namespace

std::string exact_isa_capability() {
    // FNV-1a, stable across builds and platforms
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (const char c : std::string_view(dnnl::impl::cpu::platform::get_isa_info())) {
        hash = (hash ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
    }
    std::ostringstream ss;
    ss << exact_isa_prefix << std::hex << std::setw(16) << std::setfill('0') << hash;
    return ss.str();
}

std::optional<bool> has_capability(std::string_view name) {
    if (name.substr(0, exact_isa_prefix.size()) == exact_isa_prefix) {
        return name == exact_isa_capability();
    }
    const auto& table = predicates();
    const auto it = table.find(name);
    if (it == table.end()) {
        return std::nullopt;
    }
    return it->second();
}

std::string missing_capabilities(const Capabilities& required) {
    std::string missing;
    for (const auto& cap : required) {
        if (!has_capability(cap).value_or(false)) {
            missing += (missing.empty() ? "" : ",") + std::string(cap);
        }
    }
    return missing;
}

std::set<std::string> host_capabilities() {
    std::set<std::string> result;
    for (const auto& [name, predicate] : predicates()) {
        if (predicate()) {
            result.emplace(name);
        }
    }
    return result;
}

}  // namespace ov::intel_cpu
