// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_fc_to_compressed.hpp"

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
#include "openvino/op/transpose.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/fully_connected.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {
struct ConvertFCToCompressedParams {
    ov::element::Type compressed_type;
    bool with_zp;
    bool grouped;
    ov::PartialShape in_shape;
    ov::Shape wei_shape;
    ov::Shape scale_zp_shape;
    bool transposed;
    size_t expected_group_size;
};

class ConvertFCToCompressed : public testing::WithParamInterface<ConvertFCToCompressedParams>,
                              public TransformationTestsF {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConvertFCToCompressedParams>& info) {
        const auto& p = info.param;
        return p.compressed_type.get_type_name() + "_Weights_" + ov::test::utils::vec2str(p.wei_shape) + "_ScaleZP_" +
               ov::test::utils::vec2str(p.scale_zp_shape) + "_WithZP_" + std::to_string(p.with_zp) + "_Transposed_" +
               std::to_string(p.transposed) + "_GroupSize_" + std::to_string(p.expected_group_size);
    }

protected:
    void TearDown() override {
        TransformationTestsF::TearDown();
        ASSERT_EQ(received_group_size.size(), 1u);
        EXPECT_EQ(received_group_size[0], GetParam().expected_group_size);
    }

    std::vector<size_t> received_group_size;
};

TEST_P(ConvertFCToCompressed, ConvertFCToCompressedTest) {
    const auto& params = GetParam();
    ov::element::Type compressed_type_ = params.compressed_type;
    bool with_zp_ = params.with_zp;
    bool grouped_ = params.grouped;
    bool transposed_ = params.transposed;
    ov::PartialShape in_shape_ = params.in_shape;
    ov::Shape wei_shape_ = params.wei_shape;
    ov::Shape scale_zp_shape_ = params.scale_zp_shape;
    const std::vector<ov::element::Type> supported_activation_types{ov::element::f32};
    const std::vector<ov::element::Type> supported_weights_types{compressed_type_};

    manager.register_pass<ov::pass::ConvertFullyConnectedToFullyConnectedCompressed>(
        supported_activation_types,
        supported_weights_types,
        [this](const std::shared_ptr<ov::op::internal::FullyConnected>&, size_t, size_t, size_t group_size) {
            received_group_size.push_back(group_size);
            return true;
        });

    // Grouped [OC, G, IC / G] -> [OC, IC]; transposed grouped [G, IC / G, OC] -> [IC, OC]
    auto combine_groups = [&](const ov::Shape& shape) {
        if (!grouped_) {
            return shape;
        }
        return transposed_ ? ov::Shape{shape[0] * shape[1], shape[2]} : ov::Shape{shape[0], shape[1] * shape[2]};
    };
    auto perm = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{1, 0});
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, in_shape_);
        auto weights_const = ov::op::v0::Constant::create(compressed_type_, wei_shape_, {1});
        std::shared_ptr<ov::op::Op> wei_convert =
            std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);

        if (with_zp_) {
            auto zp_const = ov::op::v0::Constant::create(compressed_type_, scale_zp_shape_, {1});
            auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f32);
            wei_convert = std::make_shared<ov::op::v1::Subtract>(wei_convert, zp_convert);
        }

        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, scale_zp_shape_, {1});
        std::shared_ptr<ov::op::Op> wei_scale = std::make_shared<ov::op::v1::Multiply>(wei_convert, scale_const);

        if (grouped_) {
            const auto wei_reshaped = combine_groups(wei_shape_);
            auto reshape_pattern =
                ov::op::v0::Constant::create(ov::element::i32, ov::Shape{wei_reshaped.size()}, wei_reshaped);
            wei_scale = std::make_shared<ov::op::v1::Reshape>(wei_scale, reshape_pattern, false);
        }
        if (transposed_) {
            wei_scale = std::make_shared<ov::op::v1::Transpose>(wei_scale, perm);
        }
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(input, wei_scale, bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
    {
        // The pass applies the weights Transpose to non-scalar scale / zero point as well
        auto make_const = [&](ov::element::Type type, const ov::Shape& shape) -> std::shared_ptr<ov::Node> {
            std::shared_ptr<ov::Node> node = ov::op::v0::Constant::create(type, combine_groups(shape), {1});
            if (transposed_ && ov::shape_size(shape) > 1) {
                node = std::make_shared<ov::op::v1::Transpose>(node, perm);
            }
            return node;
        };
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, in_shape_);
        auto weights = make_const(compressed_type_, wei_shape_);
        auto scale = make_const(ov::element::f32, scale_zp_shape_);
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc_compressed = std::make_shared<ov::op::internal::FullyConnectedCompressed>(input, weights, bias, scale);
        if (with_zp_) {
            auto zp = make_const(compressed_type_, scale_zp_shape_);
            fc_compressed =
                std::make_shared<ov::op::internal::FullyConnectedCompressed>(input, weights, bias, scale, zp);
        }
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input});
    }
}

const auto params = std::vector<ConvertFCToCompressedParams>{
    {ov::element::u8, false, false, ov::PartialShape{10, 2048}, ov::Shape{5, 2048}, ov::Shape{5, 1}, false, 2048},
    {ov::element::u8, true, false, ov::PartialShape{10, 2048}, ov::Shape{5, 2048}, ov::Shape{5, 1}, false, 2048},
    // grouped
    {ov::element::u8, false, true, ov::PartialShape{10, 2048}, ov::Shape{5, 16, 128}, ov::Shape{5, 16, 1}, false, 128},
    {ov::element::u8, true, true, ov::PartialShape{10, 2048}, ov::Shape{5, 16, 128}, ov::Shape{5, 16, 1}, false, 128},
    // grouped with output channel 1
    {ov::element::u8, false, true, ov::PartialShape{10, 2048}, ov::Shape{1, 16, 128}, ov::Shape{1, 16, 1}, false, 128},
    {ov::element::u8, true, true, ov::PartialShape{10, 2048}, ov::Shape{1, 16, 128}, ov::Shape{1, 16, 1}, false, 128},

    {ov::element::u4, false, false, ov::PartialShape{-1, 512}, ov::Shape{3, 512}, ov::Shape{3, 1}, false, 512},
    {ov::element::u4, true, false, ov::PartialShape{-1, 512}, ov::Shape{3, 512}, ov::Shape{3, 1}, false, 512},
    // grouped
    {ov::element::u4, false, true, ov::PartialShape{-1, 512}, ov::Shape{3, 4, 128}, ov::Shape{3, 4, 1}, false, 128},
    {ov::element::u4, true, true, ov::PartialShape{-1, 512}, ov::Shape{3, 4, 128}, ov::Shape{3, 4, 1}, false, 128},
    // grouped with output channel 1
    {ov::element::u4, false, true, ov::PartialShape{-1, 512}, ov::Shape{1, 4, 128}, ov::Shape{1, 4, 1}, false, 128},
    {ov::element::u4, true, true, ov::PartialShape{-1, 512}, ov::Shape{1, 4, 128}, ov::Shape{1, 4, 1}, false, 128},

    // per-tensor
    {ov::element::u8, false, false, ov::PartialShape{10, 32}, ov::Shape{64, 32}, ov::Shape{}, false, 32},
    // per-OC with transposed weights
    {ov::element::u8, true, false, ov::PartialShape{10, 32}, ov::Shape{32, 64}, ov::Shape{1, 64}, true, 32},
    // grouped with transposed weights
    {ov::element::u8, false, true, ov::PartialShape{10, 32}, ov::Shape{4, 8, 64}, ov::Shape{4, 1, 64}, true, 8},
    {ov::element::u8, true, true, ov::PartialShape{10, 32}, ov::Shape{4, 8, 64}, ov::Shape{4, 1, 64}, true, 8},
    // per-IC
    {ov::element::u8, false, false, ov::PartialShape{10, 32}, ov::Shape{64, 32}, ov::Shape{1, 32}, false, 1},
    {ov::element::u8, true, false, ov::PartialShape{10, 32}, ov::Shape{64, 32}, ov::Shape{1, 32}, false, 1},
    // per-IC with transposed weights
    {ov::element::u8, false, false, ov::PartialShape{10, 32}, ov::Shape{32, 64}, ov::Shape{32, 1}, true, 1},
    {ov::element::u8, true, false, ov::PartialShape{10, 32}, ov::Shape{32, 64}, ov::Shape{32, 1}, true, 1},
    {ov::element::u8, false, false, ov::PartialShape{10, 768}, ov::Shape{768, 2304}, ov::Shape{768, 1}, true, 1},
};
}  // namespace

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertFCToCompressed,
                         ::testing::ValuesIn(params),
                         ConvertFCToCompressed::getTestCaseName);

// Regression test: when the matched Transpose acts on the weights tensor and
// scale / zero-point are rank-1 per-output-channel Constants, the old code
// path tried to apply the rank-2 weight perm to a rank-1 input, which
// crashes Transpose shape inference.  The fixed `apply_transpose` lambda
// promotes rank-1 per-channel Constants to rank-2 [N, 1] without inserting a
// runtime op, while still transposing the rank-2 weights.
TEST_F(TransformationTestsF, ConvertFCToCompressedRank1ScaleZpWithTranspose) {
    const size_t OC = 5;
    const size_t IC = 2048;
    const auto compressed_type = ov::element::u8;
    const std::vector<ov::element::Type> supported_activation_types{ov::element::f32};
    const std::vector<ov::element::Type> supported_weights_types{compressed_type};

    manager.register_pass<ov::pass::ConvertFullyConnectedToFullyConnectedCompressed>(supported_activation_types,
                                                                                     supported_weights_types);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{10, IC});
        // Weights laid out as [IC, OC] so that a Transpose([1, 0]) yields [OC, IC]
        // (matching the FullyConnected input layout convention).
        auto weights_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{IC, OC}, {1});
        auto wei_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        // Rank-1 per-output-channel zero-point.
        auto zp_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{OC}, {1});
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f32);
        auto wei_sub = std::make_shared<ov::op::v1::Subtract>(wei_convert, zp_convert);
        // Rank-1 per-output-channel scale.
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{OC}, {1});
        auto wei_scale = std::make_shared<ov::op::v1::Multiply>(wei_sub, scale_const);
        auto perm = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{1, 0});
        auto wei_t = std::make_shared<ov::op::v1::Transpose>(wei_scale, perm);
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(input, wei_t, bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{10, IC});
        // Weights Constant stays in its original [IC, OC] layout; the transformation
        // re-clones the rank-2 Transpose with the same perm.
        auto weights_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{IC, OC}, {1});
        auto perm = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{1, 0});
        auto weights_t = std::make_shared<ov::op::v1::Transpose>(weights_const, perm);
        // Rank-1 [OC] -> rank-2 [OC, 1] Constant reshape baked in (no runtime op).
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{OC, 1}, {1});
        auto zp_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{OC, 1}, {1});
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc_compressed =
            std::make_shared<ov::op::internal::FullyConnectedCompressed>(input, weights_t, bias, scale_const, zp_const);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input});
    }
}

// Regression test: rank-0 (scalar / per-tensor) scale and zero-point with weights
// Transpose. The old code path applied the rank-2 weight perm to a rank-0 input
// which crashes Transpose shape inference. The fixed `apply_transpose` returns
// rank-0 Constants unchanged while still transposing the rank-2 weights.
TEST_F(TransformationTestsF, ConvertFCToCompressedRank0ScaleZpWithTranspose) {
    const size_t OC = 5;
    const size_t IC = 2048;
    const auto compressed_type = ov::element::u8;
    const std::vector<ov::element::Type> supported_activation_types{ov::element::f32};
    const std::vector<ov::element::Type> supported_weights_types{compressed_type};

    manager.register_pass<ov::pass::ConvertFullyConnectedToFullyConnectedCompressed>(supported_activation_types,
                                                                                     supported_weights_types);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{10, IC});
        auto weights_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{IC, OC}, {1});
        auto wei_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        // Rank-0 (scalar) per-tensor zero-point.
        auto zp_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{}, {1});
        auto zp_convert = std::make_shared<ov::op::v0::Convert>(zp_const, ov::element::f32);
        auto wei_sub = std::make_shared<ov::op::v1::Subtract>(wei_convert, zp_convert);
        // Rank-0 (scalar) per-tensor scale.
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1});
        auto wei_scale = std::make_shared<ov::op::v1::Multiply>(wei_sub, scale_const);
        auto perm = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{1, 0});
        auto wei_t = std::make_shared<ov::op::v1::Transpose>(wei_scale, perm);
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(input, wei_t, bias);

        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{10, IC});
        auto weights_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{IC, OC}, {1});
        auto perm = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{1, 0});
        auto weights_t = std::make_shared<ov::op::v1::Transpose>(weights_const, perm);
        // Rank-0 scale / zp pass through apply_transpose unchanged.
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1});
        auto zp_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{}, {1});
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc_compressed =
            std::make_shared<ov::op::internal::FullyConnectedCompressed>(input, weights_t, bias, scale_const, zp_const);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input});
    }
}

namespace {

ov::DisabledPrecisionMap disabled_conversions_of(const std::shared_ptr<ov::Node>& node) {
    const auto& rt_info = node->get_rt_info();
    const auto it = rt_info.find(ov::DisablePrecisionConversion::get_type_info_static());
    return it == rt_info.end() ? ov::DisabledPrecisionMap{}
                               : it->second.as<ov::DisablePrecisionConversion>().m_disabled_precisions;
}

// The parameter is the form of the mark: the node-local disable_conversion(node, f32, f16) one, or not. The comparator
// checks the presence of the rt_info keys of the reference only (DisablePrecisionConversion and DisableConstantFolding
// have no equality): the disabled conversions and constant folding are compared both ways, node by node.
class ConvertFCToCompressedDisabledF16ConversionTest : public TransformationTestsF,
                                                       public testing::WithParamInterface<bool> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& info) {
        return info.param ? "NodeLocal" : "Propagated";
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        const auto ops = model->get_ordered_ops();
        const auto ref_ops = model_ref->get_ordered_ops();
        ASSERT_EQ(ops.size(), ref_ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            EXPECT_EQ(disabled_conversions_of(ops[i]), disabled_conversions_of(ref_ops[i])) << *ops[i];
            EXPECT_EQ(ov::pass::constant_folding_is_disabled(ops[i]),
                      ov::pass::constant_folding_is_disabled(ref_ops[i]))
                << *ops[i];
        }
    }
};

void mark_f16_conversion_disabled(const std::shared_ptr<ov::Node>& node, bool node_local) {
    if (node_local) {
        ov::disable_conversion(node, ov::element::f32, ov::element::f16);
    } else {
        ov::disable_conversion(node, ov::element::f16);
    }
}

}  // namespace

// The disabled f16 conversion of the FullyConnected, in either form, is set on the FullyConnectedCompressed in the same
// form (the flags are not copyable): the node-local disable_conversion(node, f32, f16) form is not turned into the
// disable_conversion(node, f16) one, which MarkSugraphsToKeepInMixedPrecision would propagate.
TEST_P(ConvertFCToCompressedDisabledF16ConversionTest, KeepsMarkForm) {
    const bool node_local = GetParam();
    const auto compressed_type = ov::element::u8;
    manager.register_pass<ov::pass::ConvertFullyConnectedToFullyConnectedCompressed>(
        std::vector<ov::element::Type>{ov::element::f32},
        std::vector<ov::element::Type>{compressed_type});
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{10, 16});
        auto weights_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{16, 5}, {1});
        auto wei_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto zp_convert =
            std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(compressed_type, ov::Shape{}, {1}),
                                                  ov::element::f32);
        auto wei_sub = std::make_shared<ov::op::v1::Subtract>(wei_convert, zp_convert);
        auto wei_scale =
            std::make_shared<ov::op::v1::Multiply>(wei_sub,
                                                   ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1}));
        auto perm = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{1, 0});
        auto wei_t = std::make_shared<ov::op::v1::Transpose>(wei_scale, perm);
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(input, wei_t, bias);
        mark_f16_conversion_disabled(fc, node_local);
        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{10, 16});
        auto weights_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{16, 5}, {1});
        auto perm = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{1, 0});
        auto weights_t = std::make_shared<ov::op::v1::Transpose>(weights_const, perm);
        ov::pass::disable_constant_folding(weights_t);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1});
        auto zp_const = ov::op::v0::Constant::create(compressed_type, ov::Shape{}, {1});
        ov::pass::disable_constant_folding(zp_const);
        auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        auto fc_compressed =
            std::make_shared<ov::op::internal::FullyConnectedCompressed>(input, weights_t, bias, scale_const, zp_const);
        mark_f16_conversion_disabled(fc_compressed, node_local);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc_compressed}, ov::ParameterVector{input});
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertFCToCompressedDisabledF16ConversionTest,
                         testing::Values(true, false),
                         ConvertFCToCompressedDisabledF16ConversionTest::getTestCaseName);
