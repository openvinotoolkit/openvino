// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_test_utils.hpp"

#include "openvino/core/model.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/glu.hpp"
#include "transformations/common_optimizations/glu_fusion.hpp"

#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"

#include "plugin/transformations/convert_stridedslices_to_variadicsplit.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

TEST_F(TransformationTestsF, ConvertStridedSlicesToVariadicSplit1) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{9216, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{9216, 24});
        auto zp_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_const, no_bias, scale_const, zp_const);
        auto begin_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 0});
        auto end_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 3072});
        auto strides_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice1 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const1,
                                                                         end_const1,
                                                                         strides_const1,
                                                                         std::vector<std::int64_t>{1, 1, 0},
                                                                         std::vector<std::int64_t>{1, 1, 0});
        auto begin_const2 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 3072});
        auto end_const2= ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 6144});
        auto strides_const2 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice2 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const2,
                                                                         end_const2,
                                                                         strides_const2,
                                                                         std::vector<std::int64_t>{1, 1, 0},
                                                                         std::vector<std::int64_t>{1, 1, 0});
        auto begin_const3 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 6144});
        auto end_const3 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 9216});
        auto strides_const3 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice3 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const3,
                                                                         end_const3,
                                                                         strides_const3,
                                                                         std::vector<std::int64_t>{1, 1, 0},
                                                                         std::vector<std::int64_t>{1, 1, 0});
        auto shape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 0, 32, 96});
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(strided_slice1, shape_const, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(strided_slice2, shape_const, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(strided_slice3, shape_const, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);

        model = std::make_shared<ov::Model>(ov::ResultVector{ result1, result2, result3 }, ov::ParameterVector{ input });
        manager.register_pass<ConvertStridedSlicesToVariadicSplit>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{9216, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{9216, 24});
        auto zp_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_const, no_bias, scale_const, zp_const);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto split_lengths_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{3072, 3072, 3072});
        auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(fc_compressed, axis_const, split_lengths_const);
        auto shape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 0, 32, 96});
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(variadic_split->output(0), shape_const, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(variadic_split->output(1), shape_const, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(variadic_split->output(2), shape_const, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{ result1, result2, result3 }, ov::ParameterVector{ input });
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ConvertStridedSlicesToVariadicSplit2) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{9216, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{9216, 24});
        auto zp_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_const, no_bias, scale_const, zp_const);
        auto begin_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 0});
        auto end_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 2, 3072});
        auto strides_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice1 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const1,
                                                                         end_const1,
                                                                         strides_const1,
                                                                         std::vector<std::int64_t>{1, 0, 0},
                                                                         std::vector<std::int64_t>{1, 0, 0});
        auto begin_const2 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 2, 3072});
        auto end_const2= ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 4, 6144});
        auto strides_const2 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice2 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const2,
                                                                         end_const2,
                                                                         strides_const2,
                                                                         std::vector<std::int64_t>{1, 0, 0},
                                                                         std::vector<std::int64_t>{1, 0, 0});
        auto begin_const3 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 4, 6144});
        auto end_const3 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 7, 9216});
        auto strides_const3 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice3 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const3,
                                                                         end_const3,
                                                                         strides_const3,
                                                                         std::vector<std::int64_t>{1, 0, 0},
                                                                         std::vector<std::int64_t>{1, 0, 0});
        auto shape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 0, 32, 96});
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(strided_slice1, shape_const, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(strided_slice2, shape_const, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(strided_slice3, shape_const, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);

        model = std::make_shared<ov::Model>(ov::ResultVector{ result1, result2, result3 }, ov::ParameterVector{ input });
        manager.register_pass<ConvertStridedSlicesToVariadicSplit>();
    }
    {
        model_ref = model->clone();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, ConvertStridedSlicesToVariadicSplit3) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{9216, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{9216, 24});
        auto zp_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_const, no_bias, scale_const, zp_const);
        auto begin_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 0});
        auto end_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 3072});
        auto strides_const1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice1 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const1,
                                                                         end_const1,
                                                                         strides_const1,
                                                                         std::vector<std::int64_t>{1, 1, 0},
                                                                         std::vector<std::int64_t>{1, 1, 0});
        auto begin_const2 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 3072});
        auto end_const2= ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 6144});
        auto strides_const2 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto strided_slice2 = std::make_shared<ov::op::v1::StridedSlice>(fc_compressed,
                                                                         begin_const2,
                                                                         end_const2,
                                                                         strides_const2,
                                                                         std::vector<std::int64_t>{1, 1, 0},
                                                                         std::vector<std::int64_t>{1, 1, 0});
        auto shape_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 0, 32, 96});
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(strided_slice1, shape_const, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(strided_slice2, shape_const, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(fc_compressed);

        model = std::make_shared<ov::Model>(ov::ResultVector{ result1, result2, result3 }, ov::ParameterVector{ input });
        manager.register_pass<ConvertStridedSlicesToVariadicSplit>();
    }
    {
        model_ref = model->clone();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// Phi-4 GQA unequal 3-way QKV split ([?, ?, 5120] -> Q=3072, K=1024, V=1024) with out-of-order
// StridedSlice user registration (V=4096..MAX, K=3072..4096, Q=0..3072) and 4-input symmetric FC.
TEST_F(TransformationTestsF, ConvertStridedSlicesToVariadicSplitGQAOutOfOrder) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::i4, ov::Shape{5120, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{5120, 48});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_const, no_bias, scale_const);

        // Register V first (4096..INT32_MAX), then K (3072..4096), then Q (0..3072).
        auto strides_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto slice_v = std::make_shared<ov::op::v1::StridedSlice>(
            fc_compressed,
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 4096}),
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, std::numeric_limits<int32_t>::max()}),
            strides_const,
            std::vector<int64_t>{1, 1, 0},
            std::vector<int64_t>{1, 1, 0});
        auto slice_k = std::make_shared<ov::op::v1::StridedSlice>(
            fc_compressed,
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 3072}),
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 4096}),
            strides_const,
            std::vector<int64_t>{1, 1, 0},
            std::vector<int64_t>{1, 1, 0});
        auto slice_q = std::make_shared<ov::op::v1::StridedSlice>(
            fc_compressed,
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 0}),
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 3072}),
            strides_const,
            std::vector<int64_t>{1, 1, 0},
            std::vector<int64_t>{1, 1, 0});

        auto reshape_q = std::make_shared<ov::op::v1::Reshape>(
            slice_q, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {-1, 24, 1, 128}), false);
        auto reshape_k = std::make_shared<ov::op::v1::Reshape>(
            slice_k, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {-1, 8, 1, 128}), false);
        auto reshape_v = std::make_shared<ov::op::v1::Reshape>(
            slice_v, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {-1, 1024}), false);

        auto res_q = std::make_shared<ov::op::v0::Result>(reshape_q);
        auto res_k = std::make_shared<ov::op::v0::Result>(reshape_k);
        auto res_v = std::make_shared<ov::op::v0::Result>(reshape_v);

        model = std::make_shared<ov::Model>(ov::ResultVector{res_q, res_k, res_v}, ov::ParameterVector{input});
        manager.register_pass<ConvertStridedSlicesToVariadicSplit>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::i4, ov::Shape{5120, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{5120, 48});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_const, no_bias, scale_const);

        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto split_lengths_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{3072, 1024, 1024});
        auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(fc_compressed, axis_const, split_lengths_const);

        auto reshape_q = std::make_shared<ov::op::v1::Reshape>(
            variadic_split->output(0), ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {-1, 24, 1, 128}), false);
        auto reshape_k = std::make_shared<ov::op::v1::Reshape>(
            variadic_split->output(1), ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {-1, 8, 1, 128}), false);
        auto reshape_v = std::make_shared<ov::op::v1::Reshape>(
            variadic_split->output(2), ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {-1, 1024}), false);

        auto res_q = std::make_shared<ov::op::v0::Result>(reshape_q);
        auto res_k = std::make_shared<ov::op::v0::Result>(reshape_k);
        auto res_v = std::make_shared<ov::op::v0::Result>(reshape_v);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{res_q, res_k, res_v}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// 2-way gate_up_proj split on uncompressed op::FullyConnected with an auxiliary ShapeOf consumer,
// followed by ov::pass::GLUFusion -> verifies 2-way VariadicSplit unlocks fused GLU (SwiGLU).
TEST_F(TransformationTestsF, ConvertStridedSlicesToVariadicSplitTwoWayGateUpWithGLUFusion) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{16384, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, weight_const, no_bias, ov::element::f16);

        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(fc, ov::element::i32);
        auto strides_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        // Register Up [8192:] (with end_mask=1) before Gate [0:8192] to verify sorting + end_mask handling.
        auto slice_up = std::make_shared<ov::op::v1::StridedSlice>(
            fc,
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 8192}),
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 0}),
            strides_const,
            std::vector<int64_t>{1, 1, 0},
            std::vector<int64_t>{1, 1, 1});
        auto slice_gate = std::make_shared<ov::op::v1::StridedSlice>(
            fc,
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 0}),
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 8192}),
            strides_const,
            std::vector<int64_t>{1, 1, 0},
            std::vector<int64_t>{1, 1, 0});

        auto swish = std::make_shared<ov::op::v4::Swish>(slice_gate);
        auto mul = std::make_shared<ov::op::v1::Multiply>(swish, slice_up);

        auto res_glu = std::make_shared<ov::op::v0::Result>(mul);
        auto res_shape = std::make_shared<ov::op::v0::Result>(shape_of);

        model = std::make_shared<ov::Model>(ov::ResultVector{res_glu, res_shape}, ov::ParameterVector{input});
        manager.register_pass<ConvertStridedSlicesToVariadicSplit>();
        manager.register_pass<ov::pass::GLUFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{16384, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, weight_const, no_bias, ov::element::f16);

        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(fc, ov::element::i32);
        auto glu = std::make_shared<ov::op::internal::GLU>(
            fc, 2, 8192, ov::op::internal::GLU::GluType::Swish, 0, ov::element::f16);

        auto res_glu = std::make_shared<ov::op::v0::Result>(glu);
        auto res_shape = std::make_shared<ov::op::v0::Result>(shape_of);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{res_glu, res_shape}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// Negative test: non-contiguous StridedSlices with a gap ([0:2048] and [3072:5120]) must not fuse.
TEST_F(TransformationTestsF, ConvertStridedSlicesToVariadicSplitNegativeGap) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 3072});
        auto weight_const = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{5120, 3072});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_const = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{5120, 48});
        auto zp_const = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{5120, 48});
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_const, no_bias, scale_const, zp_const);

        auto strides_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {1, 1, 1});
        auto slice1 = std::make_shared<ov::op::v1::StridedSlice>(
            fc_compressed,
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 0}),
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 2048}),
            strides_const,
            std::vector<int64_t>{1, 1, 0},
            std::vector<int64_t>{1, 1, 0});
        auto slice2 = std::make_shared<ov::op::v1::StridedSlice>(
            fc_compressed,
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 3072}),
            ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 0, 5120}),
            strides_const,
            std::vector<int64_t>{1, 1, 0},
            std::vector<int64_t>{1, 1, 0});

        model = std::make_shared<ov::Model>(
            ov::ResultVector{std::make_shared<ov::op::v0::Result>(slice1), std::make_shared<ov::op::v0::Result>(slice2)},
            ov::ParameterVector{input});
        manager.register_pass<ConvertStridedSlicesToVariadicSplit>();
    }
    {
        model_ref = model->clone();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
