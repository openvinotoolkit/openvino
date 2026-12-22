// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mathematics.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <shape_inference/shape_inference_pass_through.hpp>
#include <string>
#include <type_traits>
#include <vector>

#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/type/float4_e2m1.hpp"
#include "openvino/core/type/float8_e4m3.hpp"
#include "openvino/core/type/float8_e5m2.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/acos.hpp"
#include "openvino/op/acosh.hpp"
#include "openvino/op/asin.hpp"
#include "openvino/op/asinh.hpp"
#include "openvino/op/atan.hpp"
#include "openvino/op/atanh.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/cosh.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/hard_sigmoid.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/selu.hpp"
#include "openvino/op/sign.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/sinh.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/op/tan.hpp"
#include "selective_build.h"
#include "transformations/rt_info/original_precision_attribute.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu::node {

bool Math::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        if (getInitializers().find(op->get_type_info()) == getInitializers().end()) {
            errorMessage = "Unsupported Math layer type.";
            return false;
        }

        if (any_of(op->get_type_info(),
                   ov::op::v0::HardSigmoid::get_type_info_static(),
                   ov::op::v0::Selu::get_type_info_static())) {
            auto firstConst = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(1));
            auto secondConst = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(2));
            if (!firstConst || !secondConst) {
                errorMessage = "Constant expected as the second and third inputs.";
                return false;
            }
        }
    } catch (...) {
        return false;
    }
    return true;
}

Math::Math(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, PassThroughShapeInferFactory()) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }

    getInitializers()[op->get_type_info()](op, *this);
    outputPrec = ov::get_original_precision(op);
    if (outputPrec == ov::element::dynamic) {
        outputPrec = getOriginalOutputPrecisionAtPort(0);
    }
}

void Math::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    std::vector<PortConfigurator> inDataConf;
    inDataConf.reserve(inputShapes.size());
    for (size_t i = 0; i < inputShapes.size(); ++i) {
        inDataConf.emplace_back(LayoutType::ncsp, ov::element::f32);
    }

    // Keep f32 computation but round each Math result to the supported floating-point output types;
    // any other output precision falls back to f32.
    if (none_of(outputPrec,
                ov::element::f16,
                ov::element::bf16,
                ov::element::f32,
                ov::element::f8e4m3,
                ov::element::f8e5m2,
                ov::element::f4e2m1)) {
        outputPrec = ov::element::f32;
    }
    addSupportedPrimDesc(inDataConf, {{LayoutType::ncsp, outputPrec}}, impl_desc_type::ref_any);
}

void Math::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

template <typename OutputType>
struct Math::MathExecute {
    void operator()(MathContext& ctx) {
        ctx.node.executeImpl(ctx.src_data, ctx.node.getDstDataAtPortAs<OutputType>(0), ctx.dataSize);
        ctx.executed = true;
    }
};

void Math::execute([[maybe_unused]] const dnnl::stream& strm) {
    size_t dataSize = getChildEdgeAt(0)->getMemory().getShape().getElementsCount();
    const auto* src_data = getSrcDataAtPortAs<const float>(0);
    MathContext ctx{*this, src_data, dataSize};
    OV_SWITCH(intel_cpu,
              MathExecute,
              ctx,
              outputPrec,
              OV_CASE(ov::element::f16, ov::float16),
              OV_CASE(ov::element::bf16, ov::bfloat16),
              OV_CASE(ov::element::f32, float),
              OV_CASE(ov::element::f8e4m3, ov::float8_e4m3),
              OV_CASE(ov::element::f8e5m2, ov::float8_e5m2),
              OV_CASE(ov::element::f4e2m1, ov::float4_e2m1))
    CPU_NODE_ASSERT(ctx.executed, "Unsupported Math output precision: ", outputPrec);
}

template <typename OutputType>
void Math::executeImpl(const float* src_data, OutputType* dst_data, size_t dataSize) {
    const auto& cpu_parallel = context->getCpuParallel();
    auto parallel_for = [&](const auto& body) {
        if constexpr (std::is_same_v<OutputType, ov::float4_e2m1>) {
            // Each worker computes and packs both nibbles of its byte without a temporary buffer or shared writes.
            cpu_parallel->parallel_for((dataSize + 1) / 2, [&](size_t i) {
                body(2 * i);
                if (2 * i + 1 < dataSize) {
                    body(2 * i + 1);
                }
            });
        } else {
            cpu_parallel->parallel_for(dataSize, body);
        }
    };
    auto store = [&](size_t i, float result) {
        if constexpr (std::is_same_v<OutputType, ov::float4_e2m1>) {
            auto* packed_data = reinterpret_cast<uint8_t*>(dst_data);
            const auto bits = static_cast<ov::float4_e2m1>(result).to_bits();
            if (i % 2 == 0) {
                // Clear the high nibble as well, including the padding nibble of an odd-sized output.
                packed_data[i / 2] = bits;
            } else {
                // The paired parallel_for above always writes the even index first on the same worker,
                // so the low nibble is already initialized and the high nibble is cleared.
                packed_data[i / 2] |= static_cast<uint8_t>(bits << 4);
            }
        } else {
            dst_data[i] = static_cast<OutputType>(result);
        }
    };
    switch (getAlgorithm()) {
    case Algorithm::MathAbs:
        parallel_for([&](size_t i) {
            store(i, (std::abs)(src_data[i]));
        });
        break;
    case Algorithm::MathAcos:
        parallel_for([&](size_t i) {
            store(i, acosf(src_data[i]));
        });
        break;
    case Algorithm::MathAcosh:
        parallel_for([&](size_t i) {
            store(i, acoshf(src_data[i]));
        });
        break;
    case Algorithm::MathAsin:
        parallel_for([&](size_t i) {
            store(i, asinf(src_data[i]));
        });
        break;
    case Algorithm::MathAsinh:
        parallel_for([&](size_t i) {
            store(i, asinhf(src_data[i]));
        });
        break;
    case Algorithm::MathAtan:
        parallel_for([&](size_t i) {
            store(i, atanf(src_data[i]));
        });
        break;
    case Algorithm::MathAtanh:
        parallel_for([&](size_t i) {
            store(i, atanhf(src_data[i]));
        });
        break;
    case Algorithm::MathCeiling:
        parallel_for([&](size_t i) {
            store(i, ceilf(src_data[i]));
        });
        break;
    case Algorithm::MathCos:
        parallel_for([&](size_t i) {
            store(i, cosf(src_data[i]));
        });
        break;
    case Algorithm::MathCosh:
        parallel_for([&](size_t i) {
            store(i, coshf(src_data[i]));
        });
        break;
    case Algorithm::MathFloor:
        parallel_for([&](size_t i) {
            store(i, floorf(src_data[i]));
        });
        break;
    case Algorithm::MathHardSigmoid:
        alpha = (alpha == 0.0F) ? 0.2F : alpha;
        beta = (beta == 0.0F) ? 0.5F : beta;
        parallel_for([&](size_t i) {
            store(i, (std::max)(0.F, (std::min)(1.F, alpha * src_data[i] + beta)));
        });
        break;
    case Algorithm::MathNegative:
        parallel_for([&](size_t i) {
            store(i, -src_data[i]);
        });
        break;
    case Algorithm::MathReciprocal:
        parallel_for([&](size_t i) {
            store(i, 1.0F / src_data[i]);
        });
        break;
    case Algorithm::MathSelu:
        alpha = (alpha == 0.0F) ? 1.67326F : alpha;
        gamma = (gamma == 0.0F) ? 1.0507F : gamma;
        parallel_for([&](size_t i) {
            float x = src_data[i];
            store(i, (x > 0.0F) ? (gamma * x) : (gamma * alpha * (std::exp(x) - 1.0F)));
        });
        break;
    case Algorithm::MathSign:
        parallel_for([&](size_t i) {
            if (src_data[i] > 0.0F) {
                store(i, 1.0F);
            } else if (src_data[i] < 0.0F) {
                store(i, -1.0F);
            } else if (std::isnan(src_data[i])) {
                store(i, src_data[i]);
            } else {
                store(i, 0.0F);
            }
        });
        break;
    case Algorithm::MathSin:
        parallel_for([&](size_t i) {
            store(i, sinf(src_data[i]));
        });
        break;
    case Algorithm::MathSinh:
        parallel_for([&](size_t i) {
            store(i, sinhf(src_data[i]));
        });
        break;
    case Algorithm::MathSoftPlus:
        parallel_for([&](size_t i) {
            store(i, logf(expf(src_data[i]) + 1));
        });
        break;
    case Algorithm::MathSoftsign:
        parallel_for([&](size_t i) {
            float x = src_data[i];
            store(i, x / (1.F + (std::abs)(x)));
        });
        break;
    case Algorithm::MathTan:
        parallel_for([&](size_t i) {
            store(i, tanf(src_data[i]));
        });
        break;
    default:
        CPU_NODE_THROW("Incorrect Reduce layer type");
    }
}

bool Math::created() const {
    return getType() == Type::Math;
}

std::vector<ov::DiscreteTypeInfo> Math::getSupportedTypeInfos() {
    const auto& initializers = getInitializers();
    std::vector<ov::DiscreteTypeInfo> typeInfos;
    typeInfos.reserve(initializers.size());
    for (const auto& [type_info, _] : initializers) {
        typeInfos.push_back(type_info);
    }
    return typeInfos;
}

std::map<const ov::DiscreteTypeInfo, std::function<void(const std::shared_ptr<ov::Node>&, Math& node)>>&
Math::getInitializers() {
    static std::map<const ov::DiscreteTypeInfo, std::function<void(const std::shared_ptr<ov::Node>&, Math& node)>>
        initializers{
            {ov::op::v0::Abs::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathAbs;
             }},
            {ov::op::v0::Acos::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathAcos;
             }},
            {ov::op::v3::Acosh::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathAcosh;
             }},
            {ov::op::v0::Asin::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathAsin;
             }},
            {ov::op::v3::Asinh::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathAsinh;
             }},
            {ov::op::v0::Atan::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathAtan;
             }},
            {ov::op::v0::Ceiling::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathCeiling;
             }},
            {ov::op::v0::Cos::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathCos;
             }},
            {ov::op::v0::Cosh::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathCosh;
             }},
            {ov::op::v0::Floor::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathFloor;
             }},
            {ov::op::v0::HardSigmoid::get_type_info_static(),
             [](const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathHardSigmoid;
                 node.alpha =
                     ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(1))->cast_vector<float>()[0];
                 node.beta =
                     ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(2))->cast_vector<float>()[0];
             }},
            {ov::op::v0::Negative::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathNegative;
             }},
            {ov::op::v0::Selu::get_type_info_static(),
             [](const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathSelu;
                 node.alpha =
                     ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(1))->cast_vector<float>()[0];
                 node.gamma =
                     ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(2))->cast_vector<float>()[0];
             }},
            {ov::op::v0::Sign::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathSign;
             }},
            {ov::op::v0::Sin::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathSin;
             }},
            {ov::op::v0::Sinh::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathSinh;
             }},
            {ov::op::v4::SoftPlus::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathSoftPlus;
             }},
            {ov::op::v0::Tan::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathTan;
             }},
            {ov::op::v3::Atanh::get_type_info_static(),
             []([[maybe_unused]] const std::shared_ptr<ov::Node>& op, Math& node) {
                 node.algorithm = Algorithm::MathAtanh;
             }}};
    return initializers;
}

}  // namespace ov::intel_cpu::node
