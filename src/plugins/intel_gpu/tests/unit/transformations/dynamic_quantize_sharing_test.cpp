// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "plugin/transformations/dynamic_quantize_fully_connected.hpp"
#include "transformations/common_optimizations/shared_ops_optimization.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

using DynamicQuantize = ov::op::internal::DynamicQuantize;

static DynamicQuantize::Attributes make_dq_attrs(uint64_t group_size, size_t input_rank = 3) {
    DynamicQuantize::Attributes attrs;
    attrs.quantization_type = DynamicQuantize::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.zp_dt = ov::element::dynamic;
    attrs.output_storage_type = DynamicQuantize::OutputStorageType::Planar;
    attrs.group_sizes = std::vector<uint64_t>(input_rank, 1);
    attrs.group_sizes.back() = group_size;
    return attrs;
}

// 2 identical DQ nodes sharing same input merged into 1
TEST_F(TransformationTestsF, DynamicQuantizeSharing_TwoConsumers) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto dq_attrs = make_dq_attrs(64);
        auto dq1 = std::make_shared<DynamicQuantize>(input, dq_attrs);
        auto dq2 = std::make_shared<DynamicQuantize>(input, dq_attrs);

        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq1->output(0), weight1, bias, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq2->output(0), weight2, bias, scale2);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc1);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc2);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::SharedOpOptimization>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto dq_attrs = make_dq_attrs(64);
        auto dq_shared = std::make_shared<DynamicQuantize>(input, dq_attrs);

        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0), weight1, bias, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0), weight2, bias, scale2);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc1);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc2);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
    }
}

// 5 identical DQ nodes sharing same input merged into 1
TEST_F(TransformationTestsF, DynamicQuantizeSharing_FiveConsumers) {
    const size_t num_consumers = 5;
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto dq_attrs = make_dq_attrs(64);

        ov::ResultVector results;
        for (size_t i = 0; i < num_consumers; i++) {
            auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
            auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
            auto dq = std::make_shared<DynamicQuantize>(input, dq_attrs);
            auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq->output(0), weight, bias, scale);
            results.push_back(std::make_shared<ov::op::v0::Result>(fc));
        }
        model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
        manager.register_pass<ov::pass::SharedOpOptimization>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto dq_attrs = make_dq_attrs(64);
        auto dq_shared = std::make_shared<DynamicQuantize>(input, dq_attrs);

        ov::ResultVector results;
        for (size_t i = 0; i < num_consumers; i++) {
            auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
            auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
            auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0), weight, bias, scale);
            results.push_back(std::make_shared<ov::op::v0::Result>(fc));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// DQ nodes with different group sizes should NOT be merged
TEST_F(TransformationTestsF, DynamicQuantizeSharing_DifferentGroupSize_NoMerge) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto dq1 = std::make_shared<DynamicQuantize>(input, make_dq_attrs(64));
        auto dq2 = std::make_shared<DynamicQuantize>(input, make_dq_attrs(128));

        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq1->output(0), weight1, bias, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq2->output(0), weight2, bias, scale2);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc1);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc2);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
        manager.register_pass<ov::pass::SharedOpOptimization>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto dq1 = std::make_shared<DynamicQuantize>(input, make_dq_attrs(64));
        auto dq2 = std::make_shared<DynamicQuantize>(input, make_dq_attrs(128));

        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq1->output(0), weight1, bias, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq2->output(0), weight2, bias, scale2);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc1);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc2);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
    }
}

// Mixed u4 (gs=64) + u8 (per-channel with static wzp) siblings sharing the same input:
// DynamicQuantizeFullyConnected aligns u4 sibling to gs=128 + precomputed_reduction attrs so
// SharedOpOptimization merges both DynamicQuantize ops into 1 node (u8 consumes output(2), u4 keeps Placeholder).
TEST_F(TransformationTestsF, DynamicQuantizeSharing_MixedU4AndU8Siblings) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto w_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto w_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 4096});
        auto s_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 1});
        auto zp_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 1});

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc_u4 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w_u4, bias1, s_u4, zp_u4);
        auto fc_u8 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w_u8, bias2, s_u8, zp_u8);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc_u4);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc_u8);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
        manager.register_pass<DynamicQuantizeFullyConnected>(UINT64_MAX, false, true, true);
        manager.register_pass<ov::pass::SharedOpOptimization>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto w_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto w_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 4096});
        auto s_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 1});
        auto zp_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 1});

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto a_zp1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto a_zp2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto precomp_none = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto dq_attrs = make_dq_attrs(128);
        dq_attrs.precomputed_reduction = true;
        dq_attrs.precomputed_reduction_dt = ov::element::i32;
        auto dq_shared = std::make_shared<DynamicQuantize>(input, dq_attrs);

        auto fc_u4 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0),
                                                                                   w_u4,
                                                                                   bias1,
                                                                                   s_u4,
                                                                                   zp_u4,
                                                                                   dq_shared->output(1),
                                                                                   a_zp1,
                                                                                   precomp_none,
                                                                                   ov::element::f16);
        auto fc_u8 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0),
                                                                                   w_u8,
                                                                                   bias2,
                                                                                   s_u8,
                                                                                   zp_u8,
                                                                                   dq_shared->output(1),
                                                                                   a_zp2,
                                                                                   dq_shared->output(2),
                                                                                   ov::element::f16);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc_u4);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc_u8);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Reverse topological order (u8 visited first, then two u4 siblings) also merges to 1 DynamicQuantize node.
TEST_F(TransformationTestsF, DynamicQuantizeSharing_MixedU8FirstThenTwoU4Siblings) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto w_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4096, 4096});
        auto s_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{4096, 1});
        auto zp_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4096, 1});

        auto w_u4_k = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4_k = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4_k = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto w_u4_v = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4_v = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4_v = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto b0 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto b1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto b2 = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc_q = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w_u8, b0, s_u8, zp_u8);
        auto fc_k = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w_u4_k, b1, s_u4_k, zp_u4_k);
        auto fc_v = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w_u4_v, b2, s_u4_v, zp_u4_v);

        model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(fc_q),
                                                             std::make_shared<ov::op::v0::Result>(fc_k),
                                                             std::make_shared<ov::op::v0::Result>(fc_v)},
                                            ov::ParameterVector{input});
        manager.register_pass<DynamicQuantizeFullyConnected>(UINT64_MAX, false, true, true);
        manager.register_pass<ov::pass::SharedOpOptimization>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto w_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4096, 4096});
        auto s_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{4096, 1});
        auto zp_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{4096, 1});

        auto w_u4_k = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4_k = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4_k = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto w_u4_v = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4_v = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4_v = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto b0 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto b1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto b2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto azp0 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto azp1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto azp2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto pre1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto pre2 = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto dq_attrs = make_dq_attrs(128);
        dq_attrs.precomputed_reduction = true;
        dq_attrs.precomputed_reduction_dt = ov::element::i32;
        auto dq_shared = std::make_shared<DynamicQuantize>(input, dq_attrs);

        auto fc_q = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0),
                                                                                  w_u8,
                                                                                  b0,
                                                                                  s_u8,
                                                                                  zp_u8,
                                                                                  dq_shared->output(1),
                                                                                  azp0,
                                                                                  dq_shared->output(2),
                                                                                  ov::element::f16);
        auto fc_k = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0),
                                                                                  w_u4_k,
                                                                                  b1,
                                                                                  s_u4_k,
                                                                                  zp_u4_k,
                                                                                  dq_shared->output(1),
                                                                                  azp1,
                                                                                  pre1,
                                                                                  ov::element::f16);
        auto fc_v = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0),
                                                                                  w_u4_v,
                                                                                  b2,
                                                                                  s_u4_v,
                                                                                  zp_u4_v,
                                                                                  dq_shared->output(1),
                                                                                  azp2,
                                                                                  pre2,
                                                                                  ov::element::f16);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(fc_q),
                                                                 std::make_shared<ov::op::v0::Result>(fc_k),
                                                                 std::make_shared<ov::op::v0::Result>(fc_v)},
                                                ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// When the u8 sibling uses grouped weights (wei_group_size=64 < 128), resolve_gs_and_precomp adjusts
// its group_size to 64 and the u4 sibling adopts gs=64 + precomputed_reduction so both merge cleanly.
TEST_F(TransformationTestsF, DynamicQuantizeSharing_MixedU4AndU8Grouped64) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto w_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto w_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 4096});
        auto s_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 64});

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc_u4 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w_u4, bias1, s_u4, zp_u4);
        auto fc_u8 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w_u8, bias2, s_u8, zp_u8);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc_u4);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc_u8);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
        manager.register_pass<DynamicQuantizeFullyConnected>(UINT64_MAX, false, true, true);
        manager.register_pass<ov::pass::SharedOpOptimization>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 4096});
        auto w_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto s_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u4 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 64});

        auto w_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 4096});
        auto s_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 64});
        auto zp_u8 = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1024, 64});

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto a_zp1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto a_zp2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto precomp_none = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto dq_attrs = make_dq_attrs(64);
        dq_attrs.precomputed_reduction = true;
        dq_attrs.precomputed_reduction_dt = ov::element::i32;
        auto dq_shared = std::make_shared<DynamicQuantize>(input, dq_attrs);

        auto fc_u4 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0),
                                                                                   w_u4,
                                                                                   bias1,
                                                                                   s_u4,
                                                                                   zp_u4,
                                                                                   dq_shared->output(1),
                                                                                   a_zp1,
                                                                                   precomp_none,
                                                                                   ov::element::f16);
        auto fc_u8 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq_shared->output(0),
                                                                                   w_u8,
                                                                                   bias2,
                                                                                   s_u8,
                                                                                   zp_u8,
                                                                                   dq_shared->output(1),
                                                                                   a_zp2,
                                                                                   dq_shared->output(2),
                                                                                   ov::element::f16);

        auto result1 = std::make_shared<ov::op::v0::Result>(fc_u4);
        auto result2 = std::make_shared<ov::op::v0::Result>(fc_u8);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
