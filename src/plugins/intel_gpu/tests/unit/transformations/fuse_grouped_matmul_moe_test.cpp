// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_grouped_matmul_moe.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <sstream>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/moe_expert_sort.hpp"
#include "intel_gpu/op/moe_scatter_reduce.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/grouped_matmul_compressed.hpp"
#include "ov_ops/moe_compressed.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov::test::intel_gpu {

namespace {

using MOECompressed = ov::op::internal::MOECompressed;
using GroupedMatMulCompressed = ov::op::internal::GroupedMatMulCompressed;

enum class Activation { Swish, GeluTanh, GeluErf };

enum class Defect {
    None,
    ActivationOnSecondHalf,  // the second half of the gate_up output is activated: not a plain chunk(2) GLU
    DownUsesOtherSort,       // the down GEMM has the offsets of another sort than the gate_up GEMM
    HiddenOtherTokens,       // the hidden states are not the tokens of the router ids
    DownGroupSizeDiffers,    // the gate_up and down GEMMs are quantized in groups of different size
    DownWithoutZeroPoint,    // only the gate_up GEMM has a zero point
};

struct GroupedMoEParams {
    ov::PartialShape hidden_shape;  // [T, H]
    ov::PartialShape ids_shape;     // [T, K]
    ov::element::Type activation_type;
    size_t num_experts;
    size_t inter_size;
    ov::element::Type weights_type;
    size_t group_size;  // 0 = per-channel
    bool zero_point;
    bool scalar_zero_point;  // one zero point for all the weights, only for u3
    Activation activation;
    Defect defect;
    size_t subgroup_size;  // SIMD size of the device: 16, 32 on Xe2 and newer
    bool fused;
};

// Values in the range of every supported weights type, independent of the shape
std::vector<int> make_values(size_t count, size_t seed) {
    std::vector<int> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = static_cast<int>((i * 7 + seed) % 8);
    }
    return values;
}

// Rows [begin, end) of dimension 1 of the [experts, rows, cols] values
template <class T>
std::vector<T> take_rows(const std::vector<T>& values, size_t experts, size_t rows, size_t cols, size_t begin, size_t end) {
    std::vector<T> part;
    for (size_t e = 0; e < experts; ++e) {
        part.insert(part.end(), values.begin() + (e * rows + begin) * cols, values.begin() + (e * rows + end) * cols);
    }
    return part;
}

std::vector<float> make_scale_values(size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = 0.25F * static_cast<float>(1 + i % 4);
    }
    return values;
}

// Shapes of the weights of the block
struct BlockWeights {
    size_t experts, hidden, inter, gate_up_groups, down_groups;
    ov::Shape gate_up_shape() const {
        return {experts, 2 * inter, hidden};
    }
    ov::Shape gate_up_scale_shape() const {
        return {experts, 2 * inter, gate_up_groups};
    }
    ov::Shape down_shape() const {
        return {experts, hidden, inter};
    }
    ov::Shape down_scale_shape() const {
        return {experts, hidden, down_groups};
    }
};

BlockWeights get_block_weights(const GroupedMoEParams& p) {
    const auto hidden = static_cast<size_t>(p.hidden_shape[1].get_length());
    const size_t gate_up_groups = p.group_size == 0 ? 1 : hidden / p.group_size;
    const size_t down_group_size = p.defect == Defect::DownGroupSizeDiffers ? p.group_size / 2 : p.group_size;
    const size_t down_groups = p.group_size == 0 ? 1 : p.inter_size / down_group_size;
    return {p.num_experts, hidden, p.inter_size, gate_up_groups, down_groups};
}

std::shared_ptr<GroupedMatMulCompressed> make_gmm(const ov::Output<ov::Node>& rows,
                                                  const ov::Output<ov::Node>& weights,
                                                  const ov::Output<ov::Node>& offsets,
                                                  const ov::Output<ov::Node>& scale,
                                                  const ov::Output<ov::Node>& zero_point) {
    return zero_point.get_node() ? std::make_shared<GroupedMatMulCompressed>(rows, weights, offsets, scale, zero_point)
                                 : std::make_shared<GroupedMatMulCompressed>(rows, weights, offsets, scale);
}

// Router ids -> MoEExpertSort -> Gather -> GroupedMatMulCompressed (gate_up) -> GLU -> GroupedMatMulCompressed (down) -> MoEScatterReduce
std::shared_ptr<ov::Model> getModel(const GroupedMoEParams& p) {
    auto hidden_shape = p.hidden_shape;
    auto ids_shape = p.ids_shape;
    if (p.defect != Defect::HiddenOtherTokens && hidden_shape[0].is_dynamic()) {
        // The hidden states and the ids have the same number of tokens, as SymbolicPropagation sets it in the pipeline
        hidden_shape[0].set_symbol(std::make_shared<ov::Symbol>());
        ids_shape[0] = hidden_shape[0];
    }
    auto hidden = std::make_shared<ov::op::v0::Parameter>(p.activation_type, hidden_shape);
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ids_shape);
    auto routing = std::make_shared<ov::op::v0::Parameter>(p.activation_type, ids_shape);

    const auto w = get_block_weights(p);
    auto sort = std::make_shared<ov::intel_gpu::op::MoEExpertSort>(ids, p.num_experts);
    auto down_sort = p.defect == Defect::DownUsesOtherSort ? std::make_shared<ov::intel_gpu::op::MoEExpertSort>(ids, p.num_experts) : sort;

    auto axis0 = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
    auto rows = std::make_shared<ov::op::v8::Gather>(hidden, sort->output(0), axis0);
    auto gate_up_w = ov::op::v0::Constant::create(p.weights_type, w.gate_up_shape(), make_values(ov::shape_size(w.gate_up_shape()), 1));
    auto gate_up_s = ov::op::v0::Constant::create(ov::element::f16, w.gate_up_scale_shape(), make_scale_values(ov::shape_size(w.gate_up_scale_shape())));
    auto down_w = ov::op::v0::Constant::create(p.weights_type, w.down_shape(), make_values(ov::shape_size(w.down_shape()), 2));
    auto down_s = ov::op::v0::Constant::create(ov::element::f16, w.down_scale_shape(), make_scale_values(ov::shape_size(w.down_scale_shape())));
    ov::Output<ov::Node> gate_up_zp, down_zp;
    if (p.zero_point) {
        const auto gate_up_zp_shape = p.scalar_zero_point ? ov::Shape{1, 1, 1} : w.gate_up_scale_shape();
        const auto down_zp_shape = p.scalar_zero_point ? ov::Shape{1, 1, 1} : w.down_scale_shape();
        gate_up_zp = ov::op::v0::Constant::create(p.weights_type, gate_up_zp_shape, make_values(ov::shape_size(gate_up_zp_shape), 3));
        if (p.defect != Defect::DownWithoutZeroPoint) {
            down_zp = ov::op::v0::Constant::create(p.weights_type, down_zp_shape, make_values(ov::shape_size(down_zp_shape), 4));
        }
    }
    auto gate_up = make_gmm(rows, gate_up_w, sort->output(1), gate_up_s, gate_up_zp);

    auto axis1 = ov::op::v0::Constant::create(ov::element::i32, {}, {1});
    auto lengths = ov::op::v0::Constant::create(ov::element::i32, {2}, {static_cast<int32_t>(p.inter_size), static_cast<int32_t>(p.inter_size)});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(gate_up, axis1, lengths);
    const bool second = p.defect == Defect::ActivationOnSecondHalf;
    const auto activated_half = split->output(second ? 1 : 0);
    const auto other_half = split->output(second ? 0 : 1);
    std::shared_ptr<ov::Node> activation;
    switch (p.activation) {
    case Activation::Swish:
        activation = std::make_shared<ov::op::v4::Swish>(activated_half);
        break;
    case Activation::GeluTanh:
        activation = std::make_shared<ov::op::v7::Gelu>(activated_half, ov::op::GeluApproximationMode::TANH);
        break;
    case Activation::GeluErf:
        activation = std::make_shared<ov::op::v7::Gelu>(activated_half, ov::op::GeluApproximationMode::ERF);
        break;
    }
    auto glu = std::make_shared<ov::op::v1::Multiply>(activation, other_half);

    auto down = make_gmm(glu, down_w, down_sort->output(1), down_s, down_zp);
    auto out = std::make_shared<ov::intel_gpu::op::MoEScatterReduce>(down, routing, sort->output(2));
    return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{hidden, routing, ids});
}

// MOECompressed on the gate, up and down weights, which are written out here instead of sliced from the gate_up ones
std::shared_ptr<ov::Model> getModelRef(const GroupedMoEParams& p) {
    auto hidden = std::make_shared<ov::op::v0::Parameter>(p.activation_type, p.hidden_shape);
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, p.ids_shape);
    auto routing = std::make_shared<ov::op::v0::Parameter>(p.activation_type, p.ids_shape);

    const auto w = get_block_weights(p);
    const size_t E = w.experts;
    const size_t I = w.inter;
    const auto gate_up_values = make_values(ov::shape_size(w.gate_up_shape()), 1);
    const auto scale_values = make_scale_values(ov::shape_size(w.gate_up_scale_shape()));
    auto half_weights = [&](size_t begin, size_t end) {
        return ov::op::v0::Constant::create(p.weights_type, {E, I, w.hidden}, take_rows(gate_up_values, E, 2 * I, w.hidden, begin, end));
    };
    auto half_scale = [&](size_t begin, size_t end) {
        return ov::op::v0::Constant::create(ov::element::f16, {E, I, w.gate_up_groups}, take_rows(scale_values, E, 2 * I, w.gate_up_groups, begin, end));
    };
    auto down_w = ov::op::v0::Constant::create(p.weights_type, w.down_shape(), make_values(ov::shape_size(w.down_shape()), 2));
    auto down_s = ov::op::v0::Constant::create(ov::element::f16, w.down_scale_shape(), make_scale_values(ov::shape_size(w.down_scale_shape())));

    // Absent zero points (symmetric quantization) are constants of the dynamic type
    ov::Output<ov::Node> gate_zp = std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0});
    ov::Output<ov::Node> up_zp = gate_zp;
    ov::Output<ov::Node> down_zp = gate_zp;
    if (p.zero_point) {
        // u3 zero points are converted to u8 for the oneDNN grouped GEMM
        const auto zp_type = p.weights_type == ov::element::u3 ? ov::element::u8 : p.weights_type;
        auto zp = [&](const ov::Shape& shape, const std::vector<int>& values) {
            return ov::op::v0::Constant::create(zp_type, shape, values)->output(0);
        };
        const auto down_zp_shape = p.scalar_zero_point ? ov::Shape{1, 1, 1} : w.down_scale_shape();
        if (p.defect != Defect::DownWithoutZeroPoint) {
            down_zp = zp(down_zp_shape, make_values(ov::shape_size(down_zp_shape), 4));
        }
        if (p.scalar_zero_point) {
            gate_zp = up_zp = zp({1, 1, 1}, make_values(1, 3));
        } else {
            const auto zp_values = make_values(ov::shape_size(w.gate_up_scale_shape()), 3);
            gate_zp = zp({E, I, w.gate_up_groups}, take_rows(zp_values, E, 2 * I, w.gate_up_groups, 0, I));
            up_zp = zp({E, I, w.gate_up_groups}, take_rows(zp_values, E, 2 * I, w.gate_up_groups, I, 2 * I));
        }
    }

    auto activation_type = ov::op::internal::MOE::Activation_type::SWIGLU;
    if (p.activation == Activation::GeluTanh) {
        activation_type = ov::op::internal::MOE::Activation_type::GEGLU_TANH;
    } else if (p.activation == Activation::GeluErf) {
        activation_type = ov::op::internal::MOE::Activation_type::GEGLU_ERF;
    }
    const MOECompressed::Config config{{ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU, 0.0F, 1.0F, 0, activation_type},
                                       w.hidden,
                                       I,
                                       E,
                                       0,
                                       static_cast<size_t>(p.ids_shape[1].get_length()),
                                       p.group_size == 0 ? std::numeric_limits<size_t>::max() : p.group_size,
                                       false,
                                       p.zero_point,
                                       ov::element::f16};
    auto moe = std::make_shared<MOECompressed>(ov::OutputVector{hidden,
                                                                routing,
                                                                ids,
                                                                half_weights(0, I),
                                                                half_scale(0, I),
                                                                gate_zp,
                                                                half_weights(I, 2 * I),
                                                                half_scale(I, 2 * I),
                                                                up_zp,
                                                                down_w,
                                                                down_s,
                                                                down_zp},
                                               config);
    ov::Output<ov::Node> out = moe;
    if (p.activation_type != ov::element::f16) {
        out = std::make_shared<ov::op::v0::Convert>(moe, p.activation_type);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{hidden, routing, ids});
}

}  // namespace

class FuseGroupedMatMulMoETest : public TransformationTestsF, public WithParamInterface<GroupedMoEParams> {
public:
    static std::string get_test_case_name(const TestParamInfo<GroupedMoEParams>& info) {
        const auto& p = info.param;
        std::ostringstream name;
        name << "hidden_" << p.hidden_shape << "_ids_" << p.ids_shape << "_" << p.activation_type << "_E" << p.num_experts << "_I" << p.inter_size << "_"
             << p.weights_type << "_group" << p.group_size << "_sg" << p.subgroup_size
             << (p.zero_point ? (p.scalar_zero_point ? "_ScalarZp" : "_Zp") : "_NoZp");
        switch (p.activation) {
        case Activation::Swish:
            name << "_Swish";
            break;
        case Activation::GeluTanh:
            name << "_GeluTanh";
            break;
        case Activation::GeluErf:
            name << "_GeluErf";
            break;
        }
        switch (p.defect) {
        case Defect::None:
            break;
        case Defect::ActivationOnSecondHalf:
            name << "_ActivationOnSecondHalf";
            break;
        case Defect::DownUsesOtherSort:
            name << "_DownUsesOtherSort";
            break;
        case Defect::HiddenOtherTokens:
            name << "_HiddenOtherTokens";
            break;
        case Defect::DownGroupSizeDiffers:
            name << "_DownGroupSizeDiffers";
            break;
        case Defect::DownWithoutZeroPoint:
            name << "_DownWithoutZeroPoint";
            break;
        }
        return name.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& p = GetParam();
        model = getModel(p);
        if (p.fused) {
            model_ref = getModelRef(p);
        }
        manager.register_pass<FuseGroupedMatMulMoE>(std::vector<ov::element::Type>{ov::element::f16, ov::element::f32}, p.subgroup_size, 32);
        // The absent zero point is a constant of the dynamic type, whose values cannot be read
        if (p.zero_point && p.defect != Defect::DownWithoutZeroPoint) {
            comparator.enable(FunctionsComparator::CONST_VALUES);
        }
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

TEST_P(FuseGroupedMatMulMoETest, Transform) {}

INSTANTIATE_TEST_SUITE_P(
    smoke_Fused,
    FuseGroupedMatMulMoETest,
    Values(
        // 4-bit weights quantized in groups, with zero points
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::None, 16, true},
        // the GeGLU activations
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::GeluTanh, Defect::None, 16, true},
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::GeluErf, Defect::None, 16, true},
        // 8-bit weights, per-channel scales, with zero points
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::i8, 0, true, false, Activation::Swish, Defect::None, 16, true},
        // symmetric 8-bit weights
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::i8, 0, false, false, Activation::Swish, Defect::None, 16, true},
        // f32 hidden states: the output is converted back
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f32, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::None, 16, true},
        // 3-bit weights with one zero point
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u3, 32, true, true, Activation::Swish, Defect::None, 16, true},
        // static number of tokens
        GroupedMoEParams{{5, 64}, {5, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::None, 16, true},
        // a zero point of the gate_up GEMM only
        GroupedMoEParams{{-1, 64},
                         {-1, 2},
                         ov::element::f16,
                         4,
                         64,
                         ov::element::u4,
                         32,
                         true,
                         false,
                         Activation::Swish,
                         Defect::DownWithoutZeroPoint,
                         16,
                         true},
        // groups of the subgroup size are split inside an iteration
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::None, 32, true},
        // 64 elements of a group are 2 per lane of a 32 wide subgroup
        GroupedMoEParams{{-1, 128}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 64, true, false, Activation::Swish, Defect::None, 32, true}),
    FuseGroupedMatMulMoETest::get_test_case_name);

INSTANTIATE_TEST_SUITE_P(
    smoke_NotFused,
    FuseGroupedMatMulMoETest,
    Values(
        // the second half of the gate_up output is activated
        GroupedMoEParams{{-1, 64},
                         {-1, 2},
                         ov::element::f16,
                         4,
                         64,
                         ov::element::u4,
                         32,
                         true,
                         false,
                         Activation::Swish,
                         Defect::ActivationOnSecondHalf,
                         16,
                         false},
        // the GEMMs have the offsets of different sorts
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::DownUsesOtherSort, 16, false},
        // the hidden states are not the tokens of the router ids
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::HiddenOtherTokens, 16, false},
        // MOECompressed has a single group size
        GroupedMoEParams{{-1, 64},
                         {-1, 2},
                         ov::element::f16,
                         4,
                         64,
                         ov::element::u4,
                         64,
                         true,
                         false,
                         Activation::Swish,
                         Defect::DownGroupSizeDiffers,
                         16,
                         false},
        // 3-bit weights take a zero point for all the GEMMs or for none
        GroupedMoEParams{{-1, 64},
                         {-1, 2},
                         ov::element::f16,
                         4,
                         64,
                         ov::element::u3,
                         32,
                         true,
                         true,
                         Activation::Swish,
                         Defect::DownWithoutZeroPoint,
                         16,
                         false},
        // the groups are not a multiple of the alignment
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 16, true, false, Activation::Swish, Defect::None, 16, false},
        // bf16 activations are not supported
        GroupedMoEParams{{-1, 64}, {-1, 2}, ov::element::bf16, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::None, 16, false},
        // the hidden size is not a multiple of the 4 * 32 elements of an iteration that is split between groups of the subgroup size
        GroupedMoEParams{{-1, 96}, {-1, 2}, ov::element::f16, 4, 64, ov::element::u4, 32, true, false, Activation::Swish, Defect::None, 32, false},
        // the batched GEMV kernels need the hidden size to be a multiple of 32
        GroupedMoEParams{{-1, 48}, {-1, 2}, ov::element::f16, 4, 64, ov::element::i8, 0, false, false, Activation::Swish, Defect::None, 16, false}),
    FuseGroupedMatMulMoETest::get_test_case_name);

}  // namespace ov::test::intel_gpu
