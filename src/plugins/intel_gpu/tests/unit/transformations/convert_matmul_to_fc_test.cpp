// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>
#include <memory>

#include <openvino/core/model.hpp>
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/opsets/opset3_decl.hpp"
#include "openvino/opsets/opset7_decl.hpp"
#include <intel_gpu/op/fully_connected.hpp>
#include <intel_gpu/op/placeholder.hpp>
#include <plugin/transformations/convert_matmul_to_fc.hpp>
#include <plugin/transformations/convert_fc_to_compressed.hpp>
#include <transformations/init_node_info.hpp>
#include <transformations/utils/utils.hpp>
#include <openvino/pass/manager.hpp>
#include <openvino/pass/constant_folding.hpp>
#include <ov_ops/type_relaxed.hpp>

#include "common_test_utils/ov_test_utils.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/reshape.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace {

class ConvertMatMulToFullyConnectedPolicyTestsF : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

struct MediumF16MatMulPolicyParams {
    size_t m;
    size_t k;
    size_t n;
    bool expect_non_transposed;
    std::string test_name;
};

class ConvertMatMulToFullyConnectedMediumF16PolicyTestsF
    : public ConvertMatMulToFullyConnectedPolicyTestsF,
      public WithParamInterface<MediumF16MatMulPolicyParams> {};

}  // namespace

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest1) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 3, 2, 2 });
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 1, 2, 2 }, { 1 });
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, true, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 3, 2, 2 });
        auto transpose_constant1 = ov::opset1::Constant::create(ov::element::i32, ov::Shape{ 3 }, { 0, 2, 1 });
        auto transpose1 = std::make_shared<ov::opset1::Transpose>(input1, transpose_constant1);

        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 1, 2, 2 }, { 1 });
        auto transpose_constant2 = ov::opset1::Constant::create(ov::element::i32, ov::Shape{ 3 }, { 0, 2, 1 });
        auto transpose2 = std::make_shared<ov::opset1::Transpose>(input2, transpose_constant2);

        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto matmul = std::make_shared<op::FullyConnected>(transpose1, transpose2, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest2) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 1, 2});
        auto input2 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1, input2});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 1, 2});
        auto input2 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1, input2});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest3) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{2, 2}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{2, 2}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, input2, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest4) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{2, 2}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{2, 2}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, input2, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest5) {
    auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{ -1, -1, 2 });
    auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 3, 2, 2 }, { 1 });
    auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

    model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    manager.register_pass<ConvertMatMulToFullyConnected>();
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest6) {
    auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{ -1, -1, 2 });
    auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 3, 1, 2 }, { 1 });
    auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

    model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    manager.register_pass<ConvertMatMulToFullyConnected>();
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest7) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{3, 2}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{3, 2}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input1, input2, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest8) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{3, 2}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{3, 2}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto fc = std::make_shared<op::FullyConnected>(input1, input2, no_bias);
        auto a_shape = std::make_shared<ov::opset3::ShapeOf>(input1);

        auto I = ov::op::util::node_to_get_shape_value_of_indices_from_shape_node(a_shape, {0, 1});
        auto O = ov::opset1::Constant::create(ov::element::i64, { 1 }, { 3 });
        auto output_shape = std::make_shared<ov::opset1::Concat>(ov::OutputVector{I, O}, 0);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest9) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{2, 2}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{2, 2}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, input2, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest10) {
    auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 2, 2 }, { 1 });
    auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

    model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    manager.register_pass<ConvertMatMulToFullyConnected>();
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest11) {
    auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{18, -1, 1});
    auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{18, 80, 1}, {1});
    auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

    model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    manager.register_pass<ConvertMatMulToFullyConnected>();
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest12) {
    auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{2, 80, 1}, {1});
    auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

    model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    manager.register_pass<ConvertMatMulToFullyConnected>();
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest13) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 1});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 80, 1}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 1});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 80, 1}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, input2, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest14) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::u8, ov::PartialShape{-1, -1, 1});
        auto input2 = ov::opset1::Constant::create(ov::element::i8, ov::Shape{1, 80, 1}, {1});
        auto matmul = std::make_shared<ov::op::TypeRelaxed<ov::opset1::MatMul>>(
            ov::element::TypeVector{ov::element::f32, ov::element::f32},
            ov::element::TypeVector{ov::element::f32},
            ov::op::TemporaryReplaceOutputType(input1, ov::element::f32).get(),
            ov::op::TemporaryReplaceOutputType(input2, ov::element::f32).get(),
            false,
            true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::u8, ov::PartialShape{-1, -1, 1});
        auto input2 = ov::opset1::Constant::create(ov::element::i8, ov::Shape{1, 80, 1}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, input2, no_bias, ov::element::f32);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest15) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
        auto input2 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
        auto input3 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});

        auto convert = std::make_shared<ov::opset1::Convert>(input3, ov::element::f32);
        ov::mark_as_decompression(convert);

        auto matmul1 = std::make_shared<ov::opset1::MatMul>(input1, convert, false, false);
        auto matmul2 = std::make_shared<ov::opset1::MatMul>(input2, convert, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul1, matmul2}, ov::ParameterVector{input1, input2});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
        auto input2 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
        auto input3 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});

        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(input3, transpose_constant);
        auto convert = std::make_shared<ov::opset1::Convert>(transpose, ov::element::f32);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto matmul1 = std::make_shared<op::FullyConnected>(input1, convert, no_bias);
        auto matmul2 = std::make_shared<op::FullyConnected>(input2, convert, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul1, matmul2}, ov::ParameterVector{input1, input2});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_second_input_rank_adj_1) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{5, 2, 3});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 2, 3}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, input2, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{5, 2, 3});
        auto input2 = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 2, 3}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, input2, no_bias);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_second_input_rank_adj_2) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 2, 3 });
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 2, 3 }, { 1 });
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, weights, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 2, 3 });
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 2, 3 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, weights, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_second_input_rank_adj_3) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 5, 2, 3 });
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 1, 2, 3 }, { 1 });
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, weights, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 5, 2, 3 });

        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{ 1, 2, 3 }, { 1 });
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(input1, weights, no_bias);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_decompress_convert_0) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 3, 2, 2 });
        auto input2 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{ 1, 2, 2 }, { 1 });
        auto convert = std::make_shared<ov::opset1::Convert>(input2, ov::element::f32);
        ov::mark_as_decompression(convert);
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, convert, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 3, 2, 2 });

        auto input2 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{ 1, 2, 2 }, { 1 });
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{ 3 }, { 0, 2, 1 });
        auto transpose = std::make_shared<ov::opset1::Transpose>(input2, transpose_constant);
        auto convert = std::make_shared<ov::opset1::Convert>(transpose, ov::element::f32);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto matmul = std::make_shared<op::FullyConnected>(input1, convert, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_decompress_convert_1) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 3, 2, 2 });
        auto input2 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{ 1, 2, 2 }, { 1 });
        auto convert = std::make_shared<ov::opset1::Convert>(input2, ov::element::f32);
        ov::mark_as_decompression(convert);
        auto matmul = std::make_shared<ov::opset1::MatMul>(input1, convert, true, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{ 3, 2, 2 });
        auto transpose_constant1 = ov::opset1::Constant::create(ov::element::i32, ov::Shape{ 3 }, { 0, 2, 1 });
        auto transpose1 = std::make_shared<ov::opset1::Transpose>(input1, transpose_constant1);

        auto input2 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{ 1, 2, 2 }, { 1 });
        auto transpose_constant2 = ov::opset1::Constant::create(ov::element::i32, ov::Shape{ 3 }, { 0, 2, 1 });
        auto transpose2 = std::make_shared<ov::opset1::Transpose>(input2, transpose_constant2);
        auto convert = std::make_shared<ov::opset1::Convert>(transpose2, ov::element::f32);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto matmul = std::make_shared<op::FullyConnected>(transpose1, convert, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u8_weights) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{1, 2, 2}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
        auto sub_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, mul);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{1, 2, 2}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
        auto sub_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);

        auto transpose_const = ov::opset1::Constant::create(ov::element::i32, {3}, {0, 2, 1});
        auto transpose = std::make_shared<ov::opset1::Transpose>(mul, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(data, transpose, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u8_parameter_weights) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = std::make_shared<ov::opset1::Parameter>(ov::element::u8, ov::Shape{1, 2, 2});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
        auto sub_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, mul);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data, weights});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = std::make_shared<ov::opset1::Parameter>(ov::element::u8, ov::Shape{1, 2, 2});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
        auto sub_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);

        auto transpose_const = ov::opset1::Constant::create(ov::element::i32, {3}, {0, 2, 1});
        auto transpose = std::make_shared<ov::opset1::Transpose>(mul, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(data, transpose, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data, weights});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u8_weights_extra_multiply) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 4, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{1, 2, 32}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1, 32}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(convert, mul_const);
        auto reshape_const = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {2, 32});
        auto reshape = std::make_shared<ov::opset1::Reshape>(mul, reshape_const, false);
        auto extra_mul = std::make_shared<ov::opset1::Multiply>(reshape, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, extra_mul);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
        bool support_immad = true;
        manager.register_pass<ConvertMatMulToFullyConnected>(support_immad);
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 4, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{1, 2, 32}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1, 32}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(convert, mul_const);
        auto reshape_const = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {2, 32});
        auto reshape = std::make_shared<ov::opset1::Reshape>(mul, reshape_const, false);
        auto extra_mul = std::make_shared<ov::opset1::Multiply>(reshape, mul_const);

        auto transpose_const = ov::opset1::Constant::create(ov::element::i32, {3}, {0, 2, 1});
        auto transpose = std::make_shared<ov::opset1::Transpose>(extra_mul, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(data, transpose, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u8_weights_extra_multiply_non_trivial_batch_broadcast) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{8, 2, 32}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8, 1, 32}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(convert, mul_const);
        auto reshape_const = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::opset1::Reshape>(mul, reshape_const, false);
        auto extra_mul = std::make_shared<ov::opset1::Multiply>(reshape, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, extra_mul);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
        bool support_immad = true;
        manager.register_pass<ConvertMatMulToFullyConnected>(support_immad);
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{8, 2, 32}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8, 1, 32}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(convert, mul_const);
        auto reshape_const = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {16, 32});
        auto reshape = std::make_shared<ov::opset1::Reshape>(mul, reshape_const, false);
        auto extra_mul = std::make_shared<ov::opset1::Multiply>(reshape, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, extra_mul);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u4_weights_3D) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{3, 2, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u4, ov::Shape{3, 2, 2}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto sub_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, mul);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
        bool support_immad = true;
        manager.register_pass<ConvertMatMulToFullyConnected>(support_immad);
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{3, 2, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u4, ov::Shape{3, 2, 2}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto sub_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);

        auto transpose_const = ov::opset1::Constant::create(ov::element::i32, {3}, {0, 2, 1});
        auto transpose = std::make_shared<ov::opset1::Transpose>(mul, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(data, transpose, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u2_weights_3D) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{3, 2, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u2, ov::Shape{3, 2, 2}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto sub_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, mul);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
        bool support_immad = true;
        manager.register_pass<ConvertMatMulToFullyConnected>(support_immad);
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{3, 2, 2});
        auto weights = ov::opset1::Constant::create(ov::element::u2, ov::Shape{3, 2, 2}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto sub_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3, 1, 2}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);

        auto transpose_const = ov::opset1::Constant::create(ov::element::i32, {3}, {0, 2, 1});
        auto transpose = std::make_shared<ov::opset1::Transpose>(mul, transpose_const);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto matmul = std::make_shared<op::FullyConnected>(data, transpose, no_bias);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u4_weights_3D_scale_group) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{32, -1, 2880});

        auto weight = ov::opset1::Constant::create(ov::element::i4, ov::Shape{32, 2880, 90, 32}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weight, ov::element::f16);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{32, 2880, 90, 1}, {1});
        auto mul0 = std::make_shared<ov::opset1::Multiply>(convert, mul_const );
        auto reshape_const = ov::opset1::Constant::create(ov::element::i32, {3}, std::vector<int>{32, 2880, 2880});
        auto reshape = std::make_shared<ov::opset1::Reshape>(mul0, reshape_const, false);

        auto matmul = std::make_shared<ov::opset1::MatMul>(data, reshape, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data});
        bool support_immad = true;
        manager.register_pass<ConvertMatMulToFullyConnected>(support_immad);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{32, -1, 2880});
        auto weights = ov::opset1::Constant::create(ov::element::i4, ov::Shape{32, 2880, 2880}, {1});
        auto scales = ov::opset1::Constant::create(ov::element::f16, ov::Shape{32, 2880, 90}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(data, weights, no_bias, scales);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{data});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_compressed_u8_weights_static_scale_zp_parameters) {
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{32, 16}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto zp = std::make_shared<ov::opset1::Parameter>(ov::element::u8, ov::Shape{32, 1});
        auto zp_convert = std::make_shared<ov::opset1::Convert>(zp, ov::element::f16);
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, zp_convert);
        auto scale = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{32, 1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, scale);
        auto matmul = std::make_shared<ov::opset1::MatMul>(data, mul, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{data, zp, scale});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
        manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
    }
    {
        auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{32, 16}, {1});
        auto zp = std::make_shared<ov::opset1::Parameter>(ov::element::u8, ov::Shape{32, 1});
        auto scale = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{32, 1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_compressed = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(data,
                                                                                         weights,
                                                                                         no_bias,
                                                                                         scale,
                                                                                         zp,
                                                                                         ov::element::f16,
                                                                                         true,
                                                                                         true,
                                                                                         true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{data, zp, scale});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

enum class DynamicScaleZpInput { Scale, ZeroPoint };
enum class DynamicScaleZpSource { Parameter, ReshapeOfConvert, ConvertOfReshape };

struct DynamicScaleZpParams {
    DynamicScaleZpInput input;
    DynamicScaleZpSource source;
};

class ConvertMatMulToFullyConnectedDynamicScaleZpTest : public testing::WithParamInterface<DynamicScaleZpParams>,
                                                        public TransformationTestsF {
public:
    ConvertMatMulToFullyConnectedDynamicScaleZpTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<DynamicScaleZpParams>& info) {
        const auto& [input, source] = info.param;
        std::string name = input == DynamicScaleZpInput::Scale ? "Scale" : "ZeroPoint";
        switch (source) {
        case DynamicScaleZpSource::Parameter:
            return name + "_DynamicParameter";
        case DynamicScaleZpSource::ReshapeOfConvert:
            return name + "_ReshapeOfConvert_DynamicTarget";
        case DynamicScaleZpSource::ConvertOfReshape:
            return name + "_ConvertOfReshape_DynamicTarget";
        }
        return name;
    }
};

// The scale or zero point has a dynamic shape, either as a dynamic Parameter [?, 1] or as a static Parameter reshaped to a
// non-constant target shape. It broadcasts the decompressed weights to a dynamic shape, which FullyConnected can't take,
// so the MatMul must be left unchanged instead of failing on shape_b.is_static() in ConvertMatMulToFullyConnected.
TEST_P(ConvertMatMulToFullyConnectedDynamicScaleZpTest, KeepsMatMul) {
    const auto& [input_kind, source] = GetParam();
    const bool is_scale = input_kind == DynamicScaleZpInput::Scale;

    auto data = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::PartialShape{-1, 16});
    auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{1, 16}, {1});
    std::shared_ptr<ov::Node> dequantized = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
    ov::ParameterVector params{data};

    const auto param_type = is_scale ? ov::element::f32 : ov::element::u8;
    std::shared_ptr<ov::Node> value;
    if (source == DynamicScaleZpSource::Parameter) {
        auto param = std::make_shared<ov::opset1::Parameter>(param_type, ov::PartialShape{-1, 1});
        params.push_back(param);
        value = std::make_shared<ov::opset1::Convert>(param, ov::element::f16);
    } else {
        auto param = std::make_shared<ov::opset1::Parameter>(param_type, ov::Shape{1, 1, 1});
        auto target_shape = std::make_shared<ov::opset1::Parameter>(ov::element::i32, ov::Shape{2});
        params.push_back(param);
        params.push_back(target_shape);
        if (source == DynamicScaleZpSource::ReshapeOfConvert) {
            auto convert = std::make_shared<ov::opset1::Convert>(param, ov::element::f16);
            value = std::make_shared<ov::opset1::Reshape>(convert, target_shape, false);
        } else {
            auto reshape = std::make_shared<ov::opset1::Reshape>(param, target_shape, false);
            value = std::make_shared<ov::opset1::Convert>(reshape, ov::element::f16);
        }
    }

    if (is_scale) {
        dequantized = std::make_shared<ov::opset1::Multiply>(dequantized, value);
    } else {
        dequantized = std::make_shared<ov::opset1::Subtract>(dequantized, value);
        auto scale = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1}, {1});
        dequantized = std::make_shared<ov::opset1::Multiply>(dequantized, scale);
    }
    ASSERT_TRUE(dequantized->get_output_partial_shape(0).is_dynamic());
    auto matmul = std::make_shared<ov::opset1::MatMul>(data, dequantized, false, true);

    // No model_ref: the model is expected to be unchanged.
    model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, params);
    manager.register_pass<ConvertMatMulToFullyConnected>(true);
    manager.register_pass<ConvertFullyConnectedToFullyConnectedCompressed>();
}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    ConvertMatMulToFullyConnectedDynamicScaleZpTest,
    testing::Values(DynamicScaleZpParams{DynamicScaleZpInput::Scale, DynamicScaleZpSource::Parameter},
                    DynamicScaleZpParams{DynamicScaleZpInput::Scale, DynamicScaleZpSource::ReshapeOfConvert},
                    DynamicScaleZpParams{DynamicScaleZpInput::Scale, DynamicScaleZpSource::ConvertOfReshape},
                    DynamicScaleZpParams{DynamicScaleZpInput::ZeroPoint, DynamicScaleZpSource::Parameter},
                    DynamicScaleZpParams{DynamicScaleZpInput::ZeroPoint, DynamicScaleZpSource::ReshapeOfConvert},
                    DynamicScaleZpParams{DynamicScaleZpInput::ZeroPoint, DynamicScaleZpSource::ConvertOfReshape}),
    ConvertMatMulToFullyConnectedDynamicScaleZpTest::getTestCaseName);

// Checked blocked cases
TEST(TransformationTests, ConvertMatMulToFullyConnectedExceptionTest_sibling_matmul_no_convert) {
    auto CreateMatMul = [&](bool mat1_transpose_a, bool mat1_transpose_b,
                            bool mat2_transpose_a, bool mat2_transpose_b) {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{64, 32});
        auto input_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{64, 32}, {-1});

        auto matmul1 = std::make_shared<ov::opset1::MatMul>(input1, input_const, mat1_transpose_a, mat1_transpose_b);
        auto matmul2 = std::make_shared<ov::opset1::MatMul>(input_const, input_const, mat2_transpose_a, mat2_transpose_b);

        auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul2, matmul1}, ov::ParameterVector{input1});
        return model;
    };

    ov::pass::Manager manager;
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>();

    auto func = CreateMatMul(true, false, true, false);

    manager.run_passes(func);

    bool success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == true);

    func = CreateMatMul(true, false, false, true);
    manager.run_passes(func);
    success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == true);

    func = CreateMatMul(false, true, true, false);
    manager.run_passes(func);
    success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == true);
}

TEST(TransformationTests, ConvertMatMulToFullyConnectedExceptionTest_sibling_matmul) {
    auto CreateMatMul = [&](bool mat1_transpose_a, bool mat1_transpose_b,
                            bool mat2_transpose_a, bool mat2_transpose_b) {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{10, 64});
        auto input2 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{64, 32});
        auto input3 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});

        auto convert = std::make_shared<ov::opset1::Convert>(input3, ov::element::f32);
        ov::mark_as_decompression(convert);

        auto matmul1 = std::make_shared<ov::opset1::MatMul>(input1, convert, mat1_transpose_a, mat1_transpose_b);
        auto matmul2 = std::make_shared<ov::opset1::MatMul>(convert, input2, mat2_transpose_a, mat2_transpose_b);

        auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul1, matmul2}, ov::ParameterVector{input1, input2});
        return model;
    };

    ov::pass::Manager manager;
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>();

    auto func = CreateMatMul(false, false, true, false);

    manager.run_passes(func);

    bool success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == true);

    func = CreateMatMul(false, false, false, true);
    manager.run_passes(func);
    success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == true);
}

TEST(TransformationTests, ConvertMatMulToFullyConnectedExceptionTest_sibling_matmul_same_input) {
    auto CreateMatMul = [&](bool mat1_transpose_a, bool mat1_transpose_b,
                            bool mat2_transpose_a, bool mat2_transpose_b) {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{64, 32});
        auto input_const = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{64, 32}, {-1});

        auto convert = std::make_shared<ov::opset1::Convert>(input_const, ov::element::f32);
        ov::mark_as_decompression(convert);

        auto matmul1 = std::make_shared<ov::opset1::MatMul>(input1, convert, mat1_transpose_a, mat1_transpose_b);
        auto matmul2 = std::make_shared<ov::opset1::MatMul>(convert, convert, mat2_transpose_a, mat2_transpose_b);

        auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul2, matmul1}, ov::ParameterVector{input1});
        return model;
    };

    ov::pass::Manager manager;
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>();

    auto func = CreateMatMul(true, false, true, false);

    manager.run_passes(func);

    bool success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == false);

    func = CreateMatMul(true, false, false, true);
    manager.run_passes(func);
    success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == false);

    func = CreateMatMul(false, true, true, false);
    manager.run_passes(func);
    success = false;
    for (auto& ops : func->get_ops()) {
        std::string type_name(ops->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            success = true;
            break;
        }
    }
    ASSERT_TRUE(success == false);
}

TEST(TransformationTests, ConvertMatMulToFullyConnected_clone_shared_convert) {
    auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 32});
    auto input2 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
    auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});
    auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
    ov::mark_as_decompression(convert);

    auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto fc1 = std::make_shared<op::FullyConnected>(input1, convert, no_bias);
    auto matmul2 = std::make_shared<ov::opset1::MatMul>(input2, convert, false, false);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{fc1, matmul2},
                                             ov::ParameterVector{input1, input2});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>();
    // Without the fix, the pass mutates the shared Convert in-place and breaks fc1's
    // weight shape, causing validate_and_infer_types to throw inside run_passes.
    ASSERT_NO_THROW(manager.run_passes(model));

    size_t fc_count = 0;
    size_t matmul_count = 0;
    for (auto& op : model->get_ops()) {
        std::string type_name(op->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            ++fc_count;
        } else if (type_name == "MatMul") {
            ++matmul_count;
        }
    }
    ASSERT_EQ(fc_count, 2u);
    ASSERT_EQ(matmul_count, 0u);
}

TEST(TransformationTests, ConvertMatMulToFullyConnected_shared_convert_not_duplicated) {
    auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
    auto input2 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 20, 64});
    auto input3 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 30, 64});
    auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});
    auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
    ov::mark_as_decompression(convert);

    auto matmul1 = std::make_shared<ov::opset1::MatMul>(input1, convert, false, false);
    auto matmul2 = std::make_shared<ov::opset1::MatMul>(input2, convert, false, false);
    auto matmul3 = std::make_shared<ov::opset1::MatMul>(input3, convert, false, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul1, matmul2, matmul3},
                                             ov::ParameterVector{input1, input2, input3});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>();
    manager.run_passes(model);

    size_t fc_count = 0;
    size_t convert_count = 0;
    for (auto& op : model->get_ops()) {
        std::string type_name(op->get_type_name());
        if (type_name.find("FullyConnected") != std::string::npos) {
            ++fc_count;
        } else if (ov::is_type<ov::opset1::Convert>(op)) {
            ++convert_count;
            EXPECT_TRUE(ov::is_decompression(op));
        }
    }
    ASSERT_EQ(fc_count, 3u);
    ASSERT_EQ(convert_count, 1u);
}

TEST(TransformationTests, ConvertMatMulToFullyConnected_cloned_convert_keeps_no_fold) {
    auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
    auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});
    auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
    ov::disable_constant_folding(convert);

    // transpose_b == false forces the pass to insert a Transpose and clone the Convert.
    auto matmul = std::make_shared<ov::opset1::MatMul>(input, convert, false, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::ConvertMatMulToFullyConnected>();
    manager.run_passes(model);

    size_t convert_count = 0;
    for (auto& op : model->get_ops()) {
        if (ov::is_type<ov::opset1::Convert>(op)) {
            ++convert_count;
            ASSERT_TRUE(ov::pass::constant_folding_is_disabled(op))
                << "Cloned weights-path Convert lost its DisableConstantFolding marking";
        }
    }
    ASSERT_EQ(convert_count, 1u);
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedExceptionTest) {
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
        auto input2 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});

        auto convert = std::make_shared<ov::opset1::Convert>(input2, ov::element::f32);
        ov::mark_as_decompression(convert);

        auto matmul1 = std::make_shared<ov::opset1::MatMul>(input1, convert, false, false);
        auto matmul2 = std::make_shared<ov::opset1::MatMul>(convert, convert, true, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul1, matmul2}, ov::ParameterVector{input1});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input1 = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 10, 64});
        auto input2 = ov::opset1::Constant::create(ov::element::f16, ov::Shape{64, 32}, {1});

        auto convert = std::make_shared<ov::opset1::Convert>(input2, ov::element::f32);
        auto convert_2 = std::make_shared<ov::opset1::Convert>(input2, ov::element::f32);
        ov::mark_as_decompression(convert);

        auto matmul1 = std::make_shared<ov::opset1::MatMul>(input1, convert, false, false);
        auto matmul2 = std::make_shared<ov::opset1::MatMul>(convert_2, convert, true, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul1, matmul2}, ov::ParameterVector{input1});
    }
}

TEST_F(TransformationTestsF, ConvertMatMulToFullyConnectedTest_rank_a_less_than_rank_b) {
    {
        auto activation = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 128});
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 256, 128}, {1.0f});
        auto matmul = std::make_shared<ov::opset1::MatMul>(activation, weights, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{activation});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true
    }
    {
        // Expected: MatMul remains unchanged (rank_a=2 < rank_b=4 rejected by rank check)
        auto activation = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 128});
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 1, 256, 128}, {1.0f});
        auto matmul = std::make_shared<ov::opset1::MatMul>(activation, weights, false, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{activation});
    }
}

// Large f16 matmul K>=8192, M<=512: non-transposed path (transpose_b=false).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeF16_NonTransposed_M_Thin) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{512, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 4096}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{512, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 4096}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::f16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Large f16 matmul K>=8192, N<=4096: non-transposed path (transpose_b=false).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeF16_NonTransposed_N_Thin) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{4096, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 256}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{4096, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 256}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::f16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Medium f16 matmul matching visual MLP-down shape: non-transposed path (transpose_b=false).
TEST_F(ConvertMatMulToFullyConnectedPolicyTestsF,
       ConvertMatMulToFullyConnected_MediumF16_NonTransposed_VisualMlpDown) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 3420});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3420, 1280}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 3420});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3420, 1280}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::f16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Medium f16 matmul near the target range: non-transposed path (transpose_b=false).
TEST_F(ConvertMatMulToFullyConnectedPolicyTestsF,
       ConvertMatMulToFullyConnected_MediumF16_NonTransposed_Nearby) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 1280}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 1280}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::f16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Medium f16 language-side shape with small M and small N: transposed path (transpose_b=true).
TEST_F(ConvertMatMulToFullyConnectedPolicyTestsF,
       ConvertMatMulToFullyConnected_MediumF16_LanguageShape_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{92, 3584});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3584, 512}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{92, 3584});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{3584, 512}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Medium f16 shape below the M bound: transposed path (transpose_b=true).
TEST_F(ConvertMatMulToFullyConnectedPolicyTestsF,
       ConvertMatMulToFullyConnected_MediumF16_LowerM_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{64, 5120});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{5120, 3584}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{64, 5120});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{5120, 3584}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Medium non-f16 matmul matching target dimensions: transposed path (transpose_b=true).
TEST_F(ConvertMatMulToFullyConnectedPolicyTestsF, ConvertMatMulToFullyConnected_MediumF32_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{256, 3420});
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{3420, 1280}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{256, 3420});
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{3420, 1280}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f32, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Medium f16 target-like shape with compressed weights: transposed path (transpose_b=true).
TEST_F(ConvertMatMulToFullyConnectedPolicyTestsF,
       ConvertMatMulToFullyConnected_MediumF16_CompressedWeights_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 3420});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{3420, 1280}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto sub_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1280}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1280}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, mul, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 3420});
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{3420, 1280}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto sub_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1280}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1280}, {1});
        auto mul = std::make_shared<ov::opset1::Multiply>(sub, mul_const);
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(mul, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

TEST_P(ConvertMatMulToFullyConnectedMediumF16PolicyTestsF,
       ConvertMatMulToFullyConnected_MediumF16_BoundaryAndPredicateCases) {
    const auto& params = GetParam();

    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{params.m, params.k});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{params.k, params.n}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{params.m, params.k});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{params.k, params.n}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();

        if (params.expect_non_transposed) {
            auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::f16, false);
            model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
        } else {
            auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
            auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
            auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);
            model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    ConvertMatMulToFullyConnected_MediumF16Policy,
    ConvertMatMulToFullyConnectedMediumF16PolicyTestsF,
    Values(MediumF16MatMulPolicyParams{128, 2048, 1024, true, "LowerBoundsIncluded"},
           MediumF16MatMulPolicyParams{512, 4097, 4096, true, "UpperBoundsIncluded"},
           MediumF16MatMulPolicyParams{256, 2047, 1024, false, "BelowKLowerBound"},
           MediumF16MatMulPolicyParams{127, 3420, 1280, false, "BelowMLowerBound"},
           MediumF16MatMulPolicyParams{513, 3420, 1280, false, "AboveMUpperBound"},
           MediumF16MatMulPolicyParams{256, 3420, 1023, false, "BelowNLowerBound"},
           MediumF16MatMulPolicyParams{256, 4098, 4097, false, "AboveNUpperBound"},
           MediumF16MatMulPolicyParams{256, 2048, 2048, false, "KNotGreaterThanN"}),
    [](const TestParamInfo<MediumF16MatMulPolicyParams>& info) {
        return info.param.test_name;
    });

// Large f16 matmul K>=8192, N<=4096: transposed path (transpose_b=true) when supports_immad=false.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeF16_NoImmad_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 9216});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{9216, 4096}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(false);  // supports_immad=false
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 9216});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{9216, 4096}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Compute-bound large f16 matmul: M>512 and N>4096 → transposed path (transpose_b=true).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeF16_ComputeBound_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{4096, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 8192}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{4096, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 8192}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Small f16 matmul K<8192 → transposed path (transpose_b=true).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_SmallF16_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 512}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 512}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Large f16 matmul with matmul transpose_b=true → non-transposed FC inserts a reverse Transpose.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeF16_MatMulTransposeB_True_NonTransposedPath) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 8192}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, true);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);  // supports_immad=true (XMX available)
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{256, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 8192}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Large f32 matmul (not f16) → transposed path (transpose_b=true) regardless of dimensions.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeF32_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{256, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{8192, 4096}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{256, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f32, ov::Shape{8192, 4096}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f32, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Large f16 matmul on non-XMX hardware (supports_immad=false):
// K>=8192 and M<=512 would normally enable the non-transposed path, but without XMX
// the non-transposed path is unavailable, so the transposed path is used instead.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeF16_NoXMX_Transposed) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{512, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 4096}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>();  // supports_immad=false (no XMX)
    }
    {
        // Expected: weights transposed + FC with transpose_b=true
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{512, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{8192, 4096}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Verify that Parameter INT4 compressed weights skip the Transpose and produce FC with transpose_b=false
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_ParameterCompressedWeights_NoTranspose) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{128, 2048});
        auto weights = std::make_shared<ov::opset1::Parameter>(ov::element::u4, ov::Shape{2048, 8192});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
        auto scale = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 8192}, {0.1f});
        auto mul = std::make_shared<ov::opset1::Multiply>(convert, scale);
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, mul, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input, weights});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{128, 2048});
        auto weights = std::make_shared<ov::opset1::Parameter>(ov::element::u4, ov::Shape{2048, 8192});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f32);
        auto scale = ov::opset1::Constant::create(ov::element::f32, ov::Shape{1, 8192}, {0.1f});
        auto mul = std::make_shared<ov::opset1::Multiply>(convert, scale);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        // transpose_b=false: weights stay in [K, N] layout, no Transpose inserted
        auto fc = std::make_shared<op::FullyConnected>(input, mul, no_bias, ov::element::f32, /*transpose_b=*/false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input, weights});
    }
}

// A last-two-dims Transpose in front of the weights is skipped by the pass, so its input already has
// the [N, K] layout FullyConnected expects. Re-applying the transpose would undo that.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_ReusedTransposeOnWeights) {
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 5, 4});
        auto weights = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 3, 4});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{3}, {0, 2, 1});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, transpose, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input, weights});
        manager.register_pass<ConvertMatMulToFullyConnected>();
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 5, 4});
        auto weights = std::make_shared<ov::opset1::Parameter>(ov::element::f32, ov::Shape{1, 3, 4});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::f32, /*transpose_b=*/true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input, weights});
    }
}

// Large bf16 matmul K>=8192, M<=512: non-transposed path (transpose_b=false).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeBF16_NonTransposed_M_Thin) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::bf16, ov::Shape{512, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::bf16, ov::Shape{8192, 4096}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::bf16, ov::Shape{512, 8192});
        auto weights = ov::opset1::Constant::create(ov::element::bf16, ov::Shape{8192, 4096}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::bf16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Thin f16 matmul M<=512, K<=4096 on XMX: non-transposed path (transpose_b=false), even when N>4096.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_ThinF16_SmallK_NonTransposed) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 128, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 10240}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 128, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 10240}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::f16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Thin bf16 matmul M<=512, K<=4096 on XMX: non-transposed path (transpose_b=false).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_ThinBF16_SmallK_NonTransposed) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::bf16, ov::Shape{1, 128, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::bf16, ov::Shape{4096, 4096}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::bf16, ov::Shape{1, 128, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::bf16, ov::Shape{4096, 4096}, {1});
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, weights, no_bias, ov::element::bf16, false);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Medium K (4096 < K < 8192) f16 matmul on XMX: stays on the transposed path (transpose_b=true).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_MediumK_F16_Transposed) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{128, 6144});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{6144, 1024}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{128, 6144});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{6144, 1024}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Large M (M > 512) with K<=4096 f16 matmul on XMX: stays on the transposed path (transpose_b=true).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_LargeM_SmallK_F16_Transposed) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1024, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 1024}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1024, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 1024}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Thin f16 matmul with very wide N (N > 16384, e.g. a vocab projection) on XMX: stays on the
// transposed path (transpose_b=true).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_ThinF16_SmallK_WideN_Transposed) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 32, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 32768}, {1});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 32, 4096});
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{4096, 32768}, {1});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Thin f16 matmul with compressed (u8 + scale/zp) weights on XMX: the non-transposed heuristic only
// applies to uncompressed weights, so it stays on the transposed path (transpose_b=true).
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_ThinF16_CompressedWeights_Transposed) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    auto make_decompressed_weights = []() {
        auto weights = ov::opset1::Constant::create(ov::element::u8, ov::Shape{4096, 1024}, {1});
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::f16);
        auto sub_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1024}, {1});
        auto sub = std::make_shared<ov::opset1::Subtract>(convert, sub_const);
        auto mul_const = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1024}, {1});
        return std::make_shared<ov::opset1::Multiply>(sub, mul_const);
    };
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 128, 4096});
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, make_decompressed_weights(), false, false);

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 128, 4096});
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(make_decompressed_weights(), transpose_constant);
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, true);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Rank-3 [1, N, K] constant weights (e.g. after MatMulMultiplyFusion) on the non-transposed FC path
// with transpose_b=true are squeezed to 2D [N, K] before inserting the reverse Transpose{1, 0}, so that
// fuse_constant_transposes() can fold it into the weights format instead of creating a transposed copy.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_Rank3ConstantWeights_SqueezedBeforeTranspose) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::NAMES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 32, 8192});
        input->set_friendly_name("input");
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1024, 8192}, {1});
        weights->set_friendly_name("folded_weights");
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, true);
        matmul->set_friendly_name("matmul");

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 32, 8192});
        input->set_friendly_name("input");
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1024, 8192}, {1});
        weights->set_friendly_name("folded_weights");
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        transpose->set_friendly_name("matmul/transpose_b");
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, false);
        fc->set_friendly_name("matmul");

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Rank-4 [1, 1, N, K] constant weights on the non-transposed FC path with transpose_b=true are squeezed
// to 2D [N, K] as well.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_Rank4ConstantWeights_SqueezedBeforeTranspose) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::NAMES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 1, 32, 512});
        input->set_friendly_name("input");
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 1, 256, 512}, {1});
        weights->set_friendly_name("folded_weights");
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, weights, false, true);
        matmul->set_friendly_name("matmul");

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::f16, ov::Shape{1, 1, 32, 512});
        input->set_friendly_name("input");
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{256, 512}, {1});
        weights->set_friendly_name("folded_weights");
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        transpose->set_friendly_name("matmul/transpose_b");
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, transpose, no_bias, ov::element::f16, false);
        fc->set_friendly_name("matmul");

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Rank-3 [1, N, K] constant weights behind a Convert (e.g. f16 weights converted to bf16) on the
// non-transposed FC path with transpose_b=true are also squeezed to 2D [N, K] before Transpose{1, 0}.
TEST_F(TransformationTestsF, ConvertMatMulToFullyConnected_Rank3ConstantWeightsWithConvert_SqueezedBeforeTranspose) {
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::NAMES);
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::bf16, ov::Shape{1, 32, 512});
        input->set_friendly_name("input");
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{1, 256, 512}, {1});
        weights->set_friendly_name("folded_weights");
        auto convert = std::make_shared<ov::opset1::Convert>(weights, ov::element::bf16);
        convert->set_friendly_name("weights_convert");
        auto matmul = std::make_shared<ov::opset1::MatMul>(input, convert, false, true);
        matmul->set_friendly_name("matmul");

        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
        manager.register_pass<ConvertMatMulToFullyConnected>(true);
    }
    {
        auto input = std::make_shared<ov::opset1::Parameter>(ov::element::bf16, ov::Shape{1, 32, 512});
        input->set_friendly_name("input");
        auto weights = ov::opset1::Constant::create(ov::element::f16, ov::Shape{256, 512}, {1});
        weights->set_friendly_name("folded_weights");
        auto transpose_constant = ov::opset1::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::opset1::Transpose>(weights, transpose_constant);
        transpose->set_friendly_name("matmul/transpose_b");
        auto convert = std::make_shared<ov::opset1::Convert>(transpose, ov::element::bf16);
        convert->set_friendly_name("weights_convert");
        auto no_bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<op::FullyConnected>(input, convert, no_bias, ov::element::bf16, false);
        fc->set_friendly_name("matmul");

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}
