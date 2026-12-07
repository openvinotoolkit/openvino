// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ref_convert.hpp"

#include <cassert>
#include <oneapi/dnnl/dnnl.hpp>
#include <vector>

#include "cpu_memory.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/common/cpu_convert.h"
#include "nodes/executors/convert.hpp"
#include "openvino/core/type/element_type.hpp"
#if defined(OPENVINO_ARCH_X86_64)
#    include <cstddef>
#    include <type_traits>
#    include <utility>

#    include "openvino/core/except.hpp"
#    include "openvino/core/type/element_type_traits.hpp"
#    include "openvino/reference/convert.hpp"
#    include "openvino/runtime/system_conf.hpp"
#    include "openvino/runtime/tensor.hpp"
#endif

namespace ov::intel_cpu {

#if defined(OPENVINO_ARCH_X86_64)
namespace {
template <typename Fn>
void dispatchElementType(ov::element::Type type, Fn&& fn) {
    using namespace ov::element;
    switch (type) {
#    define CASE(ET)                                                \
    case ET:                                                        \
        std::forward<Fn>(fn)(std::integral_constant<Type_t, ET>{}); \
        return;
        CASE(boolean)
        CASE(bf16)
        CASE(f16)
        CASE(f32)
        CASE(f64)
        CASE(i4)
        CASE(i8)
        CASE(i16)
        CASE(i32)
        CASE(i64)
        CASE(u1)
        CASE(u2)
        CASE(u3)
        CASE(u4)
        CASE(u6)
        CASE(u8)
        CASE(u16)
        CASE(u32)
        CASE(u64)
        CASE(nf4)
        CASE(f8e4m3)
        CASE(f8e5m2)
        CASE(f4e2m1)
        CASE(f8e8m0)
#    undef CASE
    default:
        OPENVINO_THROW("Unsupported reference convert precision: ", type);
    }
}

void referenceConvert(const void* src, void* dst, ov::element::Type srcPrc, ov::element::Type dstPrc, size_t size) {
    dispatchElementType(srcPrc, [&](auto srcType) {
        dispatchElementType(dstPrc, [&](auto dstType) {
            constexpr auto kSrc = decltype(srcType)::value;
            constexpr auto kDst = decltype(dstType)::value;
            using SrcT = ov::fundamental_type_for<kSrc>;
            using DstT = ov::fundamental_type_for<kDst>;
            ov::reference::convert(ov::element::iterator<kSrc>(static_cast<const SrcT*>(src)),
                                   ov::element::iterator<kDst>(static_cast<DstT*>(dst)),
                                   size);
        });
    });
}
}  // namespace
#endif

bool CommonConvertExecutor::isSupported(ov::element::Type srcPrc, ov::element::Type dstPrc) {
    return is_supported_convert(srcPrc, dstPrc);
}

bool CommonConvertExecutor::init(const ConvertParams& convertParams,
                                 [[maybe_unused]] const MemoryDescPtr& srcDesc,
                                 [[maybe_unused]] const MemoryDescPtr& dstDesc,
                                 [[maybe_unused]] const dnnl::primitive_attr& attr) {
    commonConvertParams = convertParams;
    return true;
}

void CommonConvertExecutor::exec(const std::vector<MemoryCPtr>& src, const std::vector<MemoryPtr>& dst) {
    assert(src.size() == 1);
    assert(dst.size() == 1);

#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::with_cpu_x86_avx2()) {
        if (commonConvertParams.size == 0) {
            return;
        }
        if (commonConvertParams.origPrc != commonConvertParams.dstPrc) {
            ov::Tensor tmp(commonConvertParams.origPrc, ov::Shape{commonConvertParams.size});
            referenceConvert(src[0]->getData(),
                             tmp.data(),
                             commonConvertParams.srcPrc,
                             commonConvertParams.origPrc,
                             commonConvertParams.size);
            referenceConvert(tmp.data(),
                             dst[0]->getData(),
                             commonConvertParams.origPrc,
                             commonConvertParams.dstPrc,
                             commonConvertParams.size);
        } else {
            referenceConvert(src[0]->getData(),
                             dst[0]->getData(),
                             commonConvertParams.srcPrc,
                             commonConvertParams.dstPrc,
                             commonConvertParams.size);
        }
        return;
    }
#endif
    cpu_parallel_convert(src[0]->getData(),
                         dst[0]->getData(),
                         commonConvertParams.srcPrc,
                         commonConvertParams.origPrc,
                         commonConvertParams.dstPrc,
                         commonConvertParams.size);
}

}  // namespace ov::intel_cpu
