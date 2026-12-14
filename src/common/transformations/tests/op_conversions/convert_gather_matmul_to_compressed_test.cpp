// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"

#include <memory>
#include <string>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"

namespace {
struct ConvertGatherMatmulZPParams {
    ov::element::Type weights_type;
    bool grouped;
    bool scalar_zp;
    ov::element::TypeVector convert_zp_types_to_u8;
    bool expect_converted_zp;
};

class ConvertGatherMatmulToCompressedZP : public testing::WithParamInterface<ConvertGatherMatmulZPParams>,
                                          public TransformationTestsF {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvertGatherMatmulZPParams>& info) {
        const auto& p = info.param;
        std::string convert_types;
        for (const auto& t : p.convert_zp_types_to_u8) {
            convert_types += "_" + t.get_type_name();
        }
        return p.weights_type.get_type_name() + (p.grouped ? "_Grouped" : "_PerOC") +
               (p.scalar_zp ? "_ScalarZP" : "_ZP") + "_ConvertZPToU8" +
               (convert_types.empty() ? "_none" : convert_types);
    }
};

TEST_P(ConvertGatherMatmulToCompressedZP, ZeroPointType) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    const auto& p = GetParam();
    const size_t E = 4, OC = 8, n_groups = 2, group_size = 32, IC = n_groups * group_size;
    const ov::Shape wei_shape = p.grouped ? ov::Shape{E, OC, n_groups, group_size} : ov::Shape{E, OC, IC};
    const ov::Shape scale_shape = p.grouped ? ov::Shape{E, OC, n_groups, 1} : ov::Shape{E, OC, 1};
    const ov::Shape zp_shape = p.scalar_zp ? ov::Shape{1} : scale_shape;

    manager.register_pass<ov::pass::ConvertGatherMatmulToGatherMatmulCompressed>(
        std::vector<ov::element::Type>{ov::element::f32},
        std::vector<ov::element::Type>{p.weights_type},
        nullptr,
        p.convert_zp_types_to_u8);

    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, IC});
        auto weights = ov::op::v0::Constant::create(p.weights_type, wei_shape, {1});
        auto weights_convert = std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32);
        auto zp = ov::op::v0::Constant::create(p.weights_type, zp_shape, {4});
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f32);
        auto subtract = std::make_shared<ov::op::v1::Subtract>(weights_convert, zp_convert);
        auto scale = ov::op::v0::Constant::create(ov::element::f32, scale_shape, {0.5f});
        std::shared_ptr<ov::Node> decompressed = std::make_shared<ov::op::v1::Multiply>(subtract, scale);
        if (p.grouped) {
            auto target_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {E, OC, IC});
            decompressed = std::make_shared<ov::op::v1::Reshape>(decompressed, target_shape, false);
        }
        auto indices = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3, 2}, {0, 1, 2, 3, 0, 1});
        // CONST_VALUES cannot compare the default dynamic-typed bias.
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{OC}, {0.f});
        auto gather_matmul = std::make_shared<ov::op::internal::GatherMatmul>(input, decompressed, indices, bias);
        model = std::make_shared<ov::Model>(ov::OutputVector{gather_matmul}, ov::ParameterVector{input});
    }
    {
        const ov::Shape ref_scale_shape = p.grouped ? ov::Shape{E, OC, n_groups} : scale_shape;
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, IC});
        auto weights = ov::op::v0::Constant::create(p.weights_type, ov::Shape{E, OC, IC}, {1});
        auto indices = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3, 2}, {0, 1, 2, 3, 0, 1});
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{OC}, {0.f});
        auto scale = ov::op::v0::Constant::create(ov::element::f32, ref_scale_shape, {0.5f});
        auto zp = ov::op::v0::Constant::create(p.expect_converted_zp ? ov::element::u8 : p.weights_type,
                                               p.scalar_zp ? ov::Shape{1} : ref_scale_shape,
                                               {4});
        auto gather_matmul =
            std::make_shared<ov::op::internal::GatherMatmulCompressed>(input, weights, indices, bias, scale, zp);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{gather_matmul}, ov::ParameterVector{input});
    }
}

using ov::element::u3;
using ov::element::u4;

const std::vector<ConvertGatherMatmulZPParams> params = {
    // zero points of a listed type are converted to u8 whatever their shape
    {u3, false, true, {u3}, true},
    {u3, false, false, {u3}, true},
    {u3, true, true, {u3}, true},
    {u3, true, false, {u3}, true},
    {u4, true, false, {u4}, true},
    {u4, false, true, {u3, u4}, true},
    // and are kept as is otherwise
    {u3, false, true, {}, false},
    {u3, true, false, {}, false},
    {u4, true, false, {u3}, false},
};

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertGatherMatmulToCompressedZP,
                         ::testing::ValuesIn(params),
                         ConvertGatherMatmulToCompressedZP::getTestCaseName);

}  // namespace
