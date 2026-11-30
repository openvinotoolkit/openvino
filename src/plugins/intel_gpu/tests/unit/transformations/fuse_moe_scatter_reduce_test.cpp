// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_moe_scatter_reduce.hpp"

#include <gtest/gtest.h>

#include <sstream>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/moe_scatter_reduce.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/unsqueeze.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov::test::intel_gpu {

namespace {

using FuseMoEScatterReduceParams = std::tuple<ov::PartialShape,   // data shape
                                              ov::PartialShape,   // router weights shape
                                              ov::PartialShape,   // row_lut shape
                                              ov::element::Type,  // row_lut type
                                              bool,               // row_lut is the i64 argsort of the input, as exported for the inverse permutation
                                              int64_t,            // reduce axis
                                              bool,               // Multiply(weights, rows) instead of Multiply(rows, weights)
                                              bool,               // keep_dims of the ReduceSum
                                              bool,               // the weighted rows are also a model output
                                              bool>;              // the pass is expected to fuse

ov::ParameterVector make_params(const ov::PartialShape& data_shape,
                                const ov::PartialShape& weights_shape,
                                const ov::PartialShape& lut_shape,
                                const ov::element::Type& lut_input_type) {
    return {std::make_shared<ov::op::v0::Parameter>(ov::element::f16, data_shape),
            std::make_shared<ov::op::v0::Parameter>(ov::element::f16, weights_shape),
            std::make_shared<ov::op::v0::Parameter>(lut_input_type, lut_shape)};
}

ov::Output<ov::Node> make_row_lut(const ov::Output<ov::Node>& lut_input, const ov::element::Type& lut_type, bool argsort) {
    if (!argsort) {
        return lut_input;
    }
    auto len = std::make_shared<ov::op::v0::Squeeze>(std::make_shared<ov::op::v3::ShapeOf>(lut_input));
    ov::Output<ov::Node> lut =
        std::make_shared<ov::op::v11::TopK>(lut_input, len, -1, ov::op::v11::TopK::Mode::MIN, ov::op::v11::TopK::SortType::SORT_VALUES, ov::element::i64)
            ->output(1);
    if (lut_type != ov::element::i64) {
        lut = std::make_shared<ov::op::v0::Convert>(lut, lut_type);
    }
    return lut;
}

std::shared_ptr<ov::Model> build_model(const FuseMoEScatterReduceParams& params) {
    const auto& [data_shape, weights_shape, lut_shape, lut_type, argsort, reduce_axis, weights_first, keep_dims, mul_output, fused] = params;
    const auto inputs = make_params(data_shape, weights_shape, lut_shape, argsort ? ov::element::i64 : lut_type);
    const auto& [data, weights, lut_input] = std::tie(inputs[0], inputs[1], inputs[2]);

    auto rows = std::make_shared<ov::op::v8::Gather>(data, make_row_lut(lut_input, lut_type, argsort), ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
    auto flat_weights = std::make_shared<ov::op::v1::Reshape>(weights, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), false);
    auto col_weights = std::make_shared<ov::op::v0::Unsqueeze>(flat_weights, ov::op::v0::Constant::create(ov::element::i64, {}, {-1}));
    auto weighted = weights_first ? std::make_shared<ov::op::v1::Multiply>(col_weights, rows) : std::make_shared<ov::op::v1::Multiply>(rows, col_weights);
    const std::vector<int64_t> split_shape{-1, weights_shape[1].get_length(), data_shape[1].get_length()};
    auto split = std::make_shared<ov::op::v1::Reshape>(weighted, ov::op::v0::Constant::create(ov::element::i64, {3}, split_shape), false);
    auto reduce = std::make_shared<ov::op::v1::ReduceSum>(split, ov::op::v0::Constant::create(ov::element::i64, {1}, {reduce_axis}), keep_dims);
    reduce->set_friendly_name("moe_out");

    ov::OutputVector outputs{reduce};
    if (mul_output) {
        outputs.push_back(weighted);
    }
    return std::make_shared<ov::Model>(outputs, inputs);
}

std::shared_ptr<ov::Model> build_model_ref(const FuseMoEScatterReduceParams& params) {
    const auto& [data_shape, weights_shape, lut_shape, lut_type, argsort, reduce_axis, weights_first, keep_dims, mul_output, fused] = params;
    const auto inputs = make_params(data_shape, weights_shape, lut_shape, argsort ? ov::element::i64 : lut_type);
    auto combine = std::make_shared<ov::intel_gpu::op::MoEScatterReduce>(inputs[0], inputs[1], make_row_lut(inputs[2], lut_type, argsort));
    combine->set_friendly_name("moe_out");
    return std::make_shared<ov::Model>(ov::OutputVector{combine}, inputs);
}

}  // namespace

class FuseMoEScatterReduceTest : public TransformationTestsF, public WithParamInterface<FuseMoEScatterReduceParams> {
public:
    static std::string get_test_case_name(const TestParamInfo<FuseMoEScatterReduceParams>& info) {
        const auto& [data_shape, weights_shape, lut_shape, lut_type, argsort, reduce_axis, weights_first, keep_dims, mul_output, fused] = info.param;
        std::ostringstream name;
        name << "data_" << data_shape << "_weights_" << weights_shape << "_lut_" << lut_shape << "_" << lut_type.get_type_name()
             << (argsort ? "_Argsort" : "_Input") << "_axis" << reduce_axis << (weights_first ? "_WeightsFirst" : "_RowsFirst");
        if (keep_dims) {
            name << "_KeepDims";
        }
        if (mul_output) {
            name << "_WeightedRowsHaveOtherConsumer";
        }
        return name.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const bool fused = std::get<9>(GetParam());
        model = build_model(GetParam());
        if (fused) {
            model_ref = build_model_ref(GetParam());
        }
        manager.register_pass<FuseMoEScatterReduce>();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

TEST_P(FuseMoEScatterReduceTest, Transform) {}

INSTANTIATE_TEST_SUITE_P(smoke_Fused,
                         FuseMoEScatterReduceTest,
                         Combine(Values(ov::PartialShape{-1, 16}),
                                 Values(ov::PartialShape{-1, 2}),
                                 Values(ov::PartialShape{-1}),
                                 Values(ov::element::i32, ov::element::i64),
                                 Bool(),
                                 Values(1, -2),
                                 Bool(),
                                 Values(false),
                                 Values(false),
                                 Values(true)),
                         FuseMoEScatterReduceTest::get_test_case_name);

// With top_k = 1 the weights must have the rows of row_lut
INSTANTIATE_TEST_SUITE_P(smoke_FusedTopK1,
                         FuseMoEScatterReduceTest,
                         Values(FuseMoEScatterReduceParams{ov::PartialShape{-1, 16},
                                                           ov::PartialShape{4, 1},
                                                           ov::PartialShape{4},
                                                           ov::element::i64,
                                                           false,
                                                           1,
                                                           false,
                                                           false,
                                                           false,
                                                           true}),
                         FuseMoEScatterReduceTest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(smoke_NotFused,
                         FuseMoEScatterReduceTest,
                         Values(
                             // the ReduceSum keeps the reduced dimension
                             FuseMoEScatterReduceParams{ov::PartialShape{-1, 16},
                                                        ov::PartialShape{-1, 2},
                                                        ov::PartialShape{-1},
                                                        ov::element::i64,
                                                        true,
                                                        1,
                                                        false,
                                                        true,
                                                        false,
                                                        false},
                             // the ReduceSum reduces the hidden dimension
                             FuseMoEScatterReduceParams{ov::PartialShape{-1, 16},
                                                        ov::PartialShape{-1, 2},
                                                        ov::PartialShape{-1},
                                                        ov::element::i64,
                                                        true,
                                                        2,
                                                        false,
                                                        false,
                                                        false,
                                                        false},
                             // the weighted rows are also a model output
                             FuseMoEScatterReduceParams{ov::PartialShape{-1, 16},
                                                        ov::PartialShape{-1, 2},
                                                        ov::PartialShape{-1},
                                                        ov::element::i64,
                                                        true,
                                                        1,
                                                        false,
                                                        false,
                                                        true,
                                                        false},
                             // top_k = 1: the Multiply broadcasts the one weight to all the rows
                             FuseMoEScatterReduceParams{ov::PartialShape{-1, 16},
                                                        ov::PartialShape{1, 1},
                                                        ov::PartialShape{-1},
                                                        ov::element::i64,
                                                        false,
                                                        1,
                                                        false,
                                                        false,
                                                        false,
                                                        false}),
                         FuseMoEScatterReduceTest::get_test_case_name);

}  // namespace ov::test::intel_gpu
