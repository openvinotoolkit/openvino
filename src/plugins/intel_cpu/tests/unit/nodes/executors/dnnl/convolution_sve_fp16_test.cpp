// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifdef OV_CPU_WITH_ACL

#    include <gtest/gtest.h>

#    include <memory>
#    include <string_view>

#    include "config.h"
#    include "cpu_memory.h"
#    include "graph_context.h"
#    include "memory_desc/cpu_memory_desc_utils.h"
#    include "memory_desc/dnnl_blocked_memory_desc.h"
#    include "nodes/conv.h"
#    include "nodes/executors/dnnl/dnnl_convolution_primitive.hpp"
#    include "openvino/op/convolution.hpp"
#    include "openvino/op/parameter.hpp"
#    include "openvino/runtime/system_conf.hpp"
#    include "utils/arm_isa_support.h"

namespace ov::intel_cpu {
namespace {

class ConvolutionSveFP16Test : public ::testing::TestWithParam<bool> {};

class ConvolutionTestNode : public node::Convolution {
public:
    using node::Convolution::Convolution;
    using node::Convolution::getImplPriority;
};

TEST_P(ConvolutionSveFP16Test, UsesFP32SvePrimitive) {
    if (!hasOneDnnSveSupport() || !ov::with_cpu_neon_fp16()) {
        GTEST_SKIP() << "This test requires SVE and FP16 support";
    }

    using Format = dnnl::memory::format_tag;
    using DataType = dnnl::memory::data_type;
    const auto graph = std::make_shared<GraphContext>(Config{}, nullptr, false);
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 16, 80, 80});
    auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 16, 3, 3});
    auto op = std::make_shared<ov::op::v1::Convolution>(input,
                                                        weights,
                                                        ov::Strides{2, 2},
                                                        ov::CoordinateDiff{1, 1},
                                                        ov::CoordinateDiff{1, 1},
                                                        ov::Strides{1, 1});
    ConvolutionTestNode convolution(op, graph);
    const auto makeFP16Memory = [&](const Shape& shape, Format format) -> MemoryPtr {
        return std::make_shared<Memory>(graph->getEngine(), DnnlBlockedMemoryDesc(shape, DataType::f16, format));
    };

    ConvAttrs attrs;
    attrs.stride = convolution.getStride();
    attrs.dilation = convolution.getDilation();
    attrs.paddingL = convolution.getPaddingL();
    attrs.paddingR = convolution.getPaddingR();
    attrs.withBias = GetParam();
    const MemoryArgs memory{
        {ARG_SRC, makeFP16Memory(convolution.getInputShapeAtPort(0), Format::nhwc)},
        {ARG_WEI, makeFP16Memory(convolution.getInputShapeAtPort(1), Format::oihw)},
        {ARG_DST, makeFP16Memory(convolution.getOutputShapeAtPort(0), Format::nhwc)},
        {ARG_BIAS, attrs.withBias ? makeFP16Memory(Shape{32}, Format::x) : MemoryDescUtils::makeEmptyMemory(graph)},
    };

    const auto context = std::make_shared<ExecutorContext>(graph, convolution.getImplPriority());
    const auto selected = DnnlConvolutionPrimitive::createShapeAgnosticData(attrs, memory, context, false);
    const auto& desc = selected->m_preselectedPrimitive;
    ASSERT_TRUE(desc) << "Expected an SVE primitive, selected " << impl_type_to_string(selected->m_implType);
    const std::string_view implementation = desc.impl_info_str();
    EXPECT_NE(implementation.find(":sve_"), std::string_view::npos) << implementation;

    const auto primitive = DnnlConvolutionPrimitive::create(memory, attrs, context, selected);
    EXPECT_EQ(primitive->srcDesc()->getPrecision(), ov::element::f32);
    EXPECT_EQ(primitive->weightsDesc()->getPrecision(), ov::element::f32);
    EXPECT_EQ(primitive->dstDesc()->getPrecision(), ov::element::f32);
    const auto biasDesc = desc.query_md(dnnl::query::exec_arg_md, DNNL_ARG_BIAS);
    if (attrs.withBias) {
        EXPECT_EQ(biasDesc.get_data_type(), DataType::f32);
    } else {
        EXPECT_TRUE(biasDesc.is_zero());
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         ConvolutionSveFP16Test,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "WithBias" : "WithoutBias";
                         });

}  // namespace
}  // namespace ov::intel_cpu

#endif
