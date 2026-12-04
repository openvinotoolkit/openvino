// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_grouped_matmul_to_compressed.hpp"

#include <cstddef>
#include <memory>
#include <numeric>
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
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"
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

        const size_t expected_group_size = p.group_size == -1 ? p.K : static_cast<size_t>(p.group_size);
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
            });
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

    // Folded shape of the branch (the decompression constants may have size-1 dims)
    static ov::Shape folded_shape(const ov::Output<ov::Node>& value) {
        auto folded = ov::util::get_constant_from_source(value);
        OPENVINO_ASSERT(folded, "decompression branch is expected to be constant");
        return folded->get_shape();
    }

    // Mirrors how the pass merges the group dimensions of a decompression constant
    static std::shared_ptr<ov::op::v0::Constant> combine_groups(const std::shared_ptr<ov::op::v0::Constant>& c,
                                                                bool planar_layout) {
        const auto& shape = c->get_shape();
        if (shape.size() <= 3) {
            return c;
        }
        OPENVINO_ASSERT(shape.size() == 4);
        ov::Shape new_shape(shape.begin(), shape.begin() + 3);
        if (planar_layout) {
            // [G, n_groups, group_size, N] -> [G, IC, N]
            new_shape[1] = shape[1] * shape[2];
            new_shape[2] = shape[3];
        } else {
            // [G, N, n_groups, group_size] -> [G, N, IC]
            new_shape[1] = shape[1];
            new_shape[2] = shape[2] * shape[3];
        }
        return std::make_shared<ov::op::v0::Constant>(*c, new_shape);
    }

    std::shared_ptr<ov::Model> build_model_ref(const std::shared_ptr<ov::Model>& src_model) const {
        const auto& p = GetParam();

        std::shared_ptr<ov::op::v0::Constant> src_wei, src_zp, src_scale, perm_const;
        std::shared_ptr<ov::op::v1::Multiply> mul;
        std::shared_ptr<ov::op::v1::Subtract> sub;
        for (const auto& op : src_model->get_ops()) {
            if (auto m = ov::as_type_ptr<ov::op::v1::Multiply>(op)) {
                mul = m;
            } else if (auto s = ov::as_type_ptr<ov::op::v1::Subtract>(op)) {
                sub = s;
            } else if (auto t = ov::as_type_ptr<ov::op::v1::Transpose>(op)) {
                perm_const = ov::as_type_ptr<ov::op::v0::Constant>(t->input_value(1).get_node_shared_ptr());
            }
            auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
            if (!c) {
                continue;
            }
            if (c->get_element_type() == p.weights_type) {
                if (!src_wei || ov::shape_size(c->get_shape()) > ov::shape_size(src_wei->get_shape())) {
                    src_zp = src_wei;
                    src_wei = c;
                } else {
                    src_zp = c;
                }
            } else if (c->get_element_type() == ov::element::f32) {
                src_scale = c;
            }
        }
        OPENVINO_ASSERT(src_wei && mul && src_scale);
        const bool with_zp = sub != nullptr;
        OPENVINO_ASSERT(!with_zp || src_zp);

        const bool grouped = p.group_size != -1;
        const bool planar_layout = p.has_transpose || !grouped;

        // Constants as they are seen by the pass: weights as is, scale / zero point with restored shape
        auto prepare = [&](const std::shared_ptr<ov::op::v0::Constant>& c, const ov::Shape& restored_shape) {
            return combine_groups(std::make_shared<ov::op::v0::Constant>(*c, restored_shape), planar_layout);
        };
        auto align_and_transpose = [&](const std::shared_ptr<ov::op::v0::Constant>& c) -> std::shared_ptr<ov::Node> {
            if (!p.has_transpose) {
                return c;
            }
            const auto& shape = c->get_shape();
            const size_t rank = shape.size();
            if (rank == 0 || ov::shape_size(shape) == 1) {
                return c;
            }
            if (rank == 1) {
                return std::make_shared<ov::op::v0::Constant>(*c, ov::Shape{shape[0], 1});
            }
            std::shared_ptr<ov::Node> perm;
            if (ov::shape_size(perm_const->get_shape()) != rank) {
                std::vector<int32_t> order(rank);
                std::iota(order.begin(), order.end(), 0);
                std::swap(order[rank - 1], order[rank - 2]);
                perm = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{rank}, order);
            } else {
                perm = std::make_shared<ov::op::v0::Constant>(*perm_const);
            }
            auto transposed = std::make_shared<ov::op::v1::Transpose>(c, perm);
            ov::disable_constant_folding(transposed);
            return transposed;
        };

        auto wei = align_and_transpose(prepare(src_wei, src_wei->get_shape()));
        auto scale = align_and_transpose(prepare(src_scale, folded_shape(mul->input_value(1))));
        std::shared_ptr<ov::Node> zp;
        if (with_zp) {
            zp = align_and_transpose(prepare(src_zp, folded_shape(sub->input_value(1))));
        }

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
