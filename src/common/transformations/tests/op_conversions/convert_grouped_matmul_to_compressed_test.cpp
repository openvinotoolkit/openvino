// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_grouped_matmul_to_compressed.hpp"

#include <cstddef>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/grouped_matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/util/container_util.hpp"
#include "ov_ops/grouped_matmul_compressed.hpp"
#include "transformations/rt_info/disable_constant_folding.hpp"

using namespace testing;
using namespace ov::pass;

namespace {

using ov::test::utils::DecompressionType;

struct ConvertGMMToCompressedParams {
    ov::element::Type weights_type;
    int group_size;  // -1 for per-channel
    size_t K;
    size_t N;
    bool has_transpose;  // true: the Transpose node is kept on the weights branch
    bool with_offsets;   // 2D x 3D form when true, 3D x 3D otherwise
    bool dynamic_m;      // dynamic row count of mat_a (3D x 3D form only)
    DecompressionType multiply_type;
    DecompressionType subtract_type;
    bool expect_match = true;  // false: the pass is expected to leave the GroupedMatMul untouched
    ov::element::TypeVector convert_zp_types_to_u8 = {};
};

constexpr size_t G_EXPERTS = 4;

// Weights, scales and zero points are built by initMatMulDecompressionSubgraph, so scalar / empty
// scale and zero point, the Transpose branch and grouped [G, N, K/gs, gs] layouts are covered, as well as the
// G computation for each of them.
class ConvertGMMToCompressed : public testing::WithParamInterface<ConvertGMMToCompressedParams>,
                               public TransformationTestsF {
public:
    ConvertGMMToCompressed() {
        // The pass rewrites weights / scale / zero point constants (reshape, baked Transpose)
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

    static std::string get_test_case_name(const testing::TestParamInfo<ConvertGMMToCompressedParams>& obj) {
        const auto& p = obj.param;
        auto dt_name = [](DecompressionType t) {
            switch (t) {
            case DecompressionType::full:
                return "full";
            case DecompressionType::scalar:
                return "scalar";
            case DecompressionType::empty:
                return "empty";
            case DecompressionType::per_ic:
                return "per_ic";
            }
            return "unknown";
        };
        std::ostringstream result;
        result << "weights_type=" << p.weights_type << "_";
        result << "group_size=" << (p.group_size < 0 ? std::string("per_channel") : std::to_string(p.group_size))
               << "_";
        result << "K=" << p.K << "_N=" << p.N << "_";
        result << "transpose=" << p.has_transpose << "_";
        result << "with_offsets=" << p.with_offsets << "_";
        result << "dynamic_m=" << p.dynamic_m << "_";
        result << "multiply=" << dt_name(p.multiply_type) << "_";
        result << "subtract=" << dt_name(p.subtract_type) << "_";
        result << "expect_match=" << p.expect_match << "_";
        result << "zp_to_u8=";
        for (const auto& type : p.convert_zp_types_to_u8) {
            result << type << "_";
        }
        result << "idx=" << obj.index;
        return result.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& p = GetParam();

        auto weights_subgraph =
            ov::test::utils::initMatMulDecompressionSubgraph(ov::Shape{G_EXPERTS, p.K, p.N},
                                                             p.group_size,
                                                             ov::element::f32,
                                                             p.weights_type,
                                                             ov::element::f32,
                                                             ov::element::f32,
                                                             !p.has_transpose, /*transpose_weights=*/
                                                             p.multiply_type,
                                                             p.subtract_type,
                                                             false, /*reshape_on_decompression_constant=*/
                                                             p.has_transpose /*insert_transpose_node=*/);
        model = build_model(weights_subgraph);

        if (p.expect_match) {
            model_ref = build_model_ref(model);
        }
        // else: model_ref stays a copy of model, the pass must leave the GroupedMatMul untouched

        // Decompression group size along IC as defined by get_ic_group_size: IC for per-channel and for a scalar
        // (per-tensor) scale, even if the weights constant itself is split into sub-groups
        const bool scalar_scale = p.multiply_type == DecompressionType::scalar;
        const size_t expected_group_size =
            (p.group_size == -1 || scalar_scale) ? p.K : static_cast<size_t>(p.group_size);
        const bool expect_match = p.expect_match;
        manager.register_pass<ConvertGroupedMatMulToGroupedMatMulCompressed>(
            std::vector<ov::element::Type>{p.weights_type},
            [expected_group_size, expect_match](const std::shared_ptr<ov::op::internal::GroupedMatMulCompressed>&,
                                                size_t,
                                                size_t,
                                                size_t gs) {
                EXPECT_TRUE(expect_match) << "the supports-predicate must not be reached";
                // The predicate receives the IC group size (the whole IC for per-channel constants)
                EXPECT_EQ(gs, expected_group_size);
                return true;
            },
            p.convert_zp_types_to_u8);
    }

private:
    std::shared_ptr<ov::Model> build_model(const ov::Output<ov::Node>& weights) const {
        const auto& p = GetParam();
        ov::ParameterVector params;
        std::shared_ptr<ov::Node> gmm;
        if (p.with_offsets) {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                                 ov::PartialShape{-1, static_cast<int64_t>(p.K)});
            auto offsets = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{G_EXPERTS});
            params = {input, offsets};
            gmm = std::make_shared<ov::op::v17::GroupedMatMul>(input, weights, offsets);
        } else {
            const ov::Dimension m = p.dynamic_m ? ov::Dimension::dynamic() : ov::Dimension(10);
            auto input = std::make_shared<ov::op::v0::Parameter>(
                ov::element::f32,
                ov::PartialShape{ov::Dimension(G_EXPERTS), m, ov::Dimension(p.K)});
            params = {input};
            gmm = std::make_shared<ov::op::v17::GroupedMatMul>(input, weights);
        }
        return std::make_shared<ov::Model>(ov::OutputVector{gmm}, params);
    }

    // The constant behind a decompression branch. Convert nodes are skipped to keep the stored element type,
    // the values are taken from the input model as it is generated randomly by the builder.
    static std::shared_ptr<ov::op::v0::Constant> source_constant(ov::Output<ov::Node> value) {
        while (ov::is_type<ov::op::v0::Convert>(value.get_node())) {
            value = value.get_node()->input_value(0);
        }
        auto c = ov::util::get_constant_from_source(value);
        OPENVINO_ASSERT(c, "decompression branch is expected to be constant");
        return c;
    }

    std::shared_ptr<ov::Model> build_model_ref(const std::shared_ptr<ov::Model>& src_model) const {
        const auto& p = GetParam();

        // Walk the original decompression subgraph: [Transpose] <- Multiply(scale) <- [Subtract(zp)] <-
        // Convert(weights)
        auto gmm_src = src_model->get_results()[0]->input_value(0).get_node_shared_ptr();
        auto root = gmm_src->input_value(1);
        std::shared_ptr<ov::op::v0::Constant> perm_const;
        // Reshape (merging the group dimensions) and Transpose may follow the Multiply in any order
        while (!ov::is_type<ov::op::v1::Multiply>(root.get_node())) {
            if (auto t = ov::as_type_ptr<ov::op::v1::Transpose>(root.get_node_shared_ptr())) {
                perm_const = ov::as_type_ptr<ov::op::v0::Constant>(t->input_value(1).get_node_shared_ptr());
            } else {
                OPENVINO_ASSERT(ov::is_type<ov::op::v1::Reshape>(root.get_node()) ||
                                    ov::is_type<ov::op::v0::Convert>(root.get_node()),
                                "unexpected node on the weights branch: ",
                                root.get_node()->get_type_name());
            }
            root = root.get_node()->input_value(0);
        }
        auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(root.get_node_shared_ptr());
        OPENVINO_ASSERT(mul);
        auto sub = ov::as_type_ptr<ov::op::v1::Subtract>(mul->input_value(0).get_node_shared_ptr());

        auto src_wei = source_constant(sub ? sub->input_value(0) : mul->input_value(0));
        auto src_scale = source_constant(mul->input_value(1));
        auto src_zp = sub ? source_constant(sub->input_value(1)) : nullptr;
        if (src_zp && ov::util::contains(p.convert_zp_types_to_u8, src_zp->get_element_type())) {
            src_zp = ov::op::v0::Constant::create(ov::element::u8, src_zp->get_shape(), src_zp->cast_vector<uint8_t>());
        }
        OPENVINO_ASSERT(!p.has_transpose || perm_const);

        // Expected layout is derived from the test parameters, not from the pass logic:
        //   weights:             [G, N, K]
        //   scale / zero point:  [G, N, n_groups] (n_groups = 1 for per-channel), or kept as is if single-element
        // With the Transpose kept in the original graph the constants are stored as [G, K, N] / [G, n_groups, N]
        // and the pass must bake a Transpose over them.
        const size_t n_groups = p.group_size == -1 ? 1 : p.K / static_cast<size_t>(p.group_size);
        auto make_operand = [&](const std::shared_ptr<ov::op::v0::Constant>& c,
                                const ov::Shape& final_shape) -> std::shared_ptr<ov::Node> {
            if (!p.has_transpose) {
                return std::make_shared<ov::op::v0::Constant>(*c, final_shape);
            }
            const ov::Shape planar_shape{final_shape[0], final_shape[2], final_shape[1]};
            auto planar = std::make_shared<ov::op::v0::Constant>(*c, planar_shape);
            auto transposed =
                std::make_shared<ov::op::v1::Transpose>(planar, std::make_shared<ov::op::v0::Constant>(*perm_const));
            ov::disable_constant_folding(transposed);
            return transposed;
        };
        auto make_decompression = [&](const std::shared_ptr<ov::op::v0::Constant>& c) -> std::shared_ptr<ov::Node> {
            if (ov::shape_size(c->get_shape()) == 1) {
                return c;  // scalar constants are passed through untouched
            }
            return make_operand(c, ov::Shape{G_EXPERTS, p.N, n_groups});
        };

        auto wei = make_operand(src_wei, ov::Shape{G_EXPERTS, p.N, p.K});
        auto scale = make_decompression(src_scale);
        std::shared_ptr<ov::Node> zp = src_zp ? make_decompression(src_zp) : nullptr;

        ov::ParameterVector params;
        std::shared_ptr<ov::Node> new_gmm;
        if (p.with_offsets) {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                                 ov::PartialShape{-1, static_cast<int64_t>(p.K)});
            auto offsets = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{G_EXPERTS});
            params = {input, offsets};
            new_gmm = zp ? std::make_shared<ov::op::internal::GroupedMatMulCompressed>(input, wei, offsets, scale, zp)
                         : std::make_shared<ov::op::internal::GroupedMatMulCompressed>(input, wei, offsets, scale);
        } else {
            const ov::Dimension m = p.dynamic_m ? ov::Dimension::dynamic() : ov::Dimension(10);
            auto input = std::make_shared<ov::op::v0::Parameter>(
                ov::element::f32,
                ov::PartialShape{ov::Dimension(G_EXPERTS), m, ov::Dimension(p.K)});
            params = {input};
            new_gmm = zp ? ov::op::internal::GroupedMatMulCompressed::make_3d(input, wei, scale, zp)
                         : ov::op::internal::GroupedMatMulCompressed::make_3d(input, wei, scale);
        }
        return std::make_shared<ov::Model>(ov::OutputVector{new_gmm}, params);
    }
};

// Everything is built in SetUp(); the fixture runs the pass and compares with model_ref
TEST_P(ConvertGMMToCompressed, CompareWithRef) {}

using DT = DecompressionType;
const auto params = std::vector<ConvertGMMToCompressedParams>{
    // clang-format off
    // type            gs   K     N    transp offs   dyn_m  multiply   subtract
    // former hand-built cases
    {ov::element::u8,  -1,  2048, 128, false, false, false, DT::full, DT::full},
    {ov::element::u8,  128, 2048, 128, false, false, false, DT::full, DT::full},
    {ov::element::u4,  -1,  512,  32,  false, false, true,  DT::full, DT::full},
    {ov::element::u8,  -1,  2048, 128, false, true,  false, DT::full, DT::full},
    {ov::element::u8,  128, 2048, 128, false, true,  false, DT::full, DT::full},
    {ov::element::u4,  128, 512,  32,  false, true,  false, DT::full, DT::full},
    // zero point: scalar / empty
    {ov::element::u8,  -1,  256,  64,  false, true,  false, DT::full, DT::scalar},
    {ov::element::u8,  -1,  256,  64,  false, true,  false, DT::full, DT::empty},
    {ov::element::u4,  64,  256,  64,  false, false, false, DT::full, DT::scalar},
    {ov::element::u4,  64,  256,  64,  false, true,  false, DT::full, DT::empty},
    {ov::element::u3,  128, 256,  64,  false, true,  false, DT::full, DT::full},
    // scale: scalar / empty. A missing scale is not matched by CompressedWeightsBlock.
    {ov::element::u8,  -1,  256,  64,  false, true,  false, DT::scalar, DT::full},
    {ov::element::u4,  64,  256,  64,  false, true,  false, DT::scalar, DT::full},
    {ov::element::u4,  64,  256,  64,  false, false, false, DT::scalar, DT::scalar},
    {ov::element::u4,  64,  256,  64,  true,  true,  false, DT::scalar, DT::full},
    {ov::element::u4,  64,  256,  64,  false, true,  false, DT::empty,  DT::full, false},
    // Transpose kept on the weights branch
    {ov::element::u8,  -1,  256,  64,  true,  true,  false, DT::full, DT::full},
    {ov::element::u8,  -1,  256,  64,  true,  false, false, DT::full, DT::empty},
    {ov::element::u4,  64,  256,  64,  true,  true,  false, DT::full, DT::full},
    {ov::element::u4,  64,  256,  64,  true,  true,  false, DT::full, DT::scalar},
    {ov::element::u4,  64,  256,  64,  true,  false, true,  DT::full, DT::empty},
    // zero points of a listed type are converted to u8 whatever their shape, and are kept as is otherwise
    {ov::element::u3,  128, 256,  64,  false, true,  false, DT::full, DT::full,   true, {ov::element::u3}},
    {ov::element::u3,  128, 256,  64,  false, true,  false, DT::full, DT::scalar, true, {ov::element::u3}},
    {ov::element::u3,  -1,  256,  64,  false, true,  false, DT::full, DT::full,   true, {ov::element::u3}},
    {ov::element::u3,  128, 256,  64,  false, false, true,  DT::full, DT::full,   true, {ov::element::u3}},
    {ov::element::u3,  128, 256,  64,  false, false, false, DT::full, DT::scalar, true, {ov::element::u3}},
    {ov::element::u4,  128, 256,  64,  false, true,  false, DT::full, DT::full,   true, {ov::element::u3}},
    // clang-format on
};

}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke,
                         ConvertGMMToCompressed,
                         ::testing::ValuesIn(params),
                         ConvertGMMToCompressed::get_test_case_name);

// A supports-predicate returning false must leave the original GroupedMatMul untouched.
TEST_F(TransformationTestsF, ConvertGMMToCompressedVetoedByPredicate) {
    const auto compressed_type = ov::element::u8;
    const ov::Shape wei_shape{4, 128, 2048};
    const ov::Shape scale_zp_shape{4, 128, 1};
    const ov::PartialShape in_shape{4, 10, 2048};

    auto build = [&]() {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, in_shape);
        auto weights_const = ov::op::v0::Constant::create(compressed_type, wei_shape, {1});
        auto wei_convert = std::make_shared<ov::op::v0::Convert>(weights_const, ov::element::f32);
        auto scale_const = ov::op::v0::Constant::create(ov::element::f32, scale_zp_shape, {1});
        auto wei_scale = std::make_shared<ov::op::v1::Multiply>(wei_convert, scale_const);
        auto gmm = std::make_shared<ov::op::v17::GroupedMatMul>(input, wei_scale);
        return std::make_shared<ov::Model>(ov::OutputVector{gmm}, ov::ParameterVector{input});
    };

    manager.register_pass<ConvertGroupedMatMulToGroupedMatMulCompressed>(
        std::vector<ov::element::Type>{compressed_type},
        [](const std::shared_ptr<ov::op::internal::GroupedMatMulCompressed>&, size_t, size_t, size_t) {
            return false;
        });

    model = build();
}
