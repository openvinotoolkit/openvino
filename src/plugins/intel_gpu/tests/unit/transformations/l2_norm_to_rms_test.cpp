// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/l2_norm_to_rms.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/low_precision/mark_dequantization_subgraph.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;

// ---------------------------------------------------------------------------------------------------------------------
// Last-axis form
// ---------------------------------------------------------------------------------------------------------------------

constexpr size_t hidden = 64;
constexpr float last_axis_eps = 1e-6f;

// x / sqrt(ReduceSum(x^2, axis) + eps) * gamma, as an ONNX LpNormalization(p=2) followed by a scale exports it.
std::shared_ptr<ov::Node> l2_norm(const ov::Output<ov::Node>& x,
                                  const ov::Output<ov::Node>& gamma,
                                  int64_t axis = -1,
                                  bool keep_dims = true,
                                  float eps = last_axis_eps,
                                  const ov::op::AutoBroadcastSpec& gamma_broadcast = ov::op::AutoBroadcastType::NUMPY) {
    auto power = std::make_shared<v1::Power>(x, v0::Constant::create(x.get_element_type(), {}, {2.f}));
    auto axes = v0::Constant::create(ov::element::i64, {1}, {axis});
    auto sum = std::make_shared<v1::ReduceSum>(power, axes, keep_dims);
    auto add = std::make_shared<v1::Add>(sum, v0::Constant::create(x.get_element_type(), {}, {eps}));
    auto sqrt = std::make_shared<v0::Sqrt>(add);
    auto div = std::make_shared<v1::Divide>(x, sqrt);
    return std::make_shared<v1::Multiply>(div, gamma, gamma_broadcast);
}

std::shared_ptr<ov::Node> last_axis_rms(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& gamma, ov::element::Type out_type) {
    auto inv_sqrt_n = v0::Constant::create(gamma.get_element_type(), {}, {1.0 / std::sqrt(static_cast<double>(hidden))});
    // Folded when gamma is a Constant.
    auto scaled_gamma = ov::op::util::make_try_fold<v1::Multiply>(gamma, inv_sqrt_n);
    return std::make_shared<ov::op::internal::RMS>(x, scaled_gamma, last_axis_eps / static_cast<float>(hidden), out_type);
}

// ---------------------------------------------------------------------------------------------------------------------
// Channel-axis form
// ---------------------------------------------------------------------------------------------------------------------

constexpr size_t channels = 32;
constexpr float scale_value = 2.5f;

// The pass fuses only an eps <= denorm_min(type) / 1024: 1e-12, torch's F.normalize default, qualifies for f16
// (limit ~5.8e-11), while for f32 practically only 0 does.
double negligible_eps(ov::element::Type type) {
    return type == ov::element::f16 ? 1e-12 : 0.0;
}

enum class Floor { Clamp, MaxMin, Max };
enum class Inverse { Divide, Power };

std::ostream& operator<<(std::ostream& os, Floor floor) {
    return os << (floor == Floor::Clamp ? "Clamp" : floor == Floor::MaxMin ? "MaxMin" : "Max");
}
std::ostream& operator<<(std::ostream& os, Inverse inverse) {
    return os << (inverse == Inverse::Divide ? "Divide" : "PowerMinusOne");
}

double type_max(ov::element::Type type) {
    return type == ov::element::f16 ? 65504.0 : static_cast<double>(std::numeric_limits<float>::max());
}

ov::PartialShape channel_shape(size_t rank) {
    return rank == 4 ? ov::PartialShape{2, channels, 6, 10} : ov::PartialShape{1, channels, 3, 6, 10};
}

// {1, C, 1, ...} for a rank-`rank` tensor.
ov::Shape per_channel_shape(size_t rank) {
    ov::Shape shape(rank, 1);
    shape[1] = channels;
    return shape;
}

// Non-uniform gamma 0.5 + 0.01 * c, rounded to `type` the way a Constant of that type stores it.
std::vector<float> gamma_values(ov::element::Type type) {
    std::vector<float> values(channels);
    for (size_t c = 0; c < channels; ++c) {
        const float value = 0.5f + 0.01f * static_cast<float>(c);
        values[c] = type == ov::element::f16 ? static_cast<float>(ov::float16(value)) : value;
    }
    return values;
}

// A Constant of `type`, or a f16 Constant behind a decompression Convert to `type`.
ov::Output<ov::Node> make_const(ov::element::Type type, const ov::Shape& shape, const std::vector<float>& values, bool decompress) {
    if (!decompress) {
        return v0::Constant::create(type, shape, values);
    }
    return std::make_shared<v0::Convert>(v0::Constant::create(ov::element::f16, shape, values), type);
}

struct ChannelL2Norm {
    Floor floor = Floor::Clamp;
    Inverse inverse = Inverse::Divide;
    std::vector<int64_t> axes = {1};
    bool keep_dims = true;
    bool broadcast = true;
    std::optional<double> clip;  // largest finite value of the element type by default
    std::optional<double> eps;   // negligible_eps of the element type by default
};

// eps as the pass reads it: a Clamp keeps the double attribute, a Maximum Constant rounds it to its element type
// (1e-12 underflows to 0 in f16).
double floor_eps(ov::element::Type type, Floor floor, double eps) {
    return floor == Floor::Clamp ? eps : v0::Constant::create(type, {}, {static_cast<float>(eps)})->cast_vector<double>()[0];
}

// x / Broadcast(max(ReduceL2(x, axis 1), eps) [clipped]), as torch's F.normalize(x, dim=1) exports it.
ov::Output<ov::Node> l2_norm_channel(const ov::Output<ov::Node>& x, const ChannelL2Norm& cfg = {}) {
    const auto type = x.get_element_type();
    const double clip = cfg.clip.value_or(type_max(type));
    const double eps = cfg.eps.value_or(negligible_eps(type));
    auto axes = v0::Constant::create(ov::element::i64, {cfg.axes.size()}, cfg.axes);
    ov::Output<ov::Node> norm = std::make_shared<v4::ReduceL2>(x, axes, cfg.keep_dims);
    if (cfg.floor == Floor::Clamp) {
        norm = std::make_shared<v0::Clamp>(norm, eps, clip);
    } else {
        norm = std::make_shared<v1::Maximum>(norm, v0::Constant::create(type, {}, {static_cast<float>(eps)}));
        if (cfg.floor == Floor::MaxMin) {
            norm = std::make_shared<v1::Minimum>(norm, v0::Constant::create(type, {}, {clip}));
        }
    }
    if (cfg.broadcast) {
        // ShapeOf(x) rather than a constant shape, as torch exports it; this also works for dynamic shapes.
        norm = std::make_shared<v3::Broadcast>(norm, std::make_shared<v3::ShapeOf>(x));
    }
    if (cfg.inverse == Inverse::Power) {
        return std::make_shared<v1::Multiply>(x, std::make_shared<v1::Power>(norm, v0::Constant::create(type, {}, {-1.f})));
    }
    return std::make_shared<v1::Divide>(x, norm);
}

// gamma' = 1/sqrt(C) [* scale] [* gamma], in the f32 operation order the pass folds it in.
std::vector<float> fused_gamma(std::optional<float> scale, const std::optional<std::vector<float>>& gamma) {
    float base = static_cast<float>(1.0 / std::sqrt(static_cast<double>(channels)));
    if (scale) {
        base *= *scale;
    }
    std::vector<float> values(channels, base);
    if (gamma) {
        for (size_t c = 0; c < channels; ++c) {
            values[c] = base * (*gamma)[c];
        }
    }
    return values;
}

std::shared_ptr<ov::Node> channel_rms(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& gamma, std::optional<double> eps = std::nullopt) {
    const double value = eps.value_or(negligible_eps(x.get_element_type()));
    return std::make_shared<ov::op::internal::RMS>(x, gamma, value * value / static_cast<double>(channels), x.get_element_type(), 1);
}

std::shared_ptr<ov::Node> channel_rms(const ov::Output<ov::Node>& x, const std::vector<float>& gamma, std::optional<double> eps = std::nullopt) {
    return channel_rms(x, v0::Constant::create(x.get_element_type(), ov::Shape{channels}, gamma), eps);
}

}  // namespace

// Fixture for single-case tests: comparator also checks constant values (fused gamma) and attributes (eps, axis).
class L2NormToRMSTest : public TransformationTestsF {
public:
    L2NormToRMSTest() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<L2NormToRMS>(1024);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Last-axis tests
// ---------------------------------------------------------------------------------------------------------------------

TEST_F(L2NormToRMSTest, LastAxis) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma)}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{last_axis_rms(x, gamma, ov::element::f32)}, ov::ParameterVector{x, gamma});
    }
}

// f16 activations normalized in f32 and converted back: RMS takes the f16 input and writes f16 directly.
TEST_F(L2NormToRMSTest, LastAxisWithConverts) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto x_f32 = std::make_shared<v0::Convert>(x, ov::element::f32);
        auto out = std::make_shared<v0::Convert>(l2_norm(x_f32, gamma), ov::element::f16);
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{last_axis_rms(x, gamma, ov::element::f16)}, ov::ParameterVector{x, gamma});
    }
}

// The Multiply also feeds something else than the trailing Convert: RMS replaces the Multiply and the Convert stays.
TEST_F(L2NormToRMSTest, LastAxisConvertNotSoleConsumer) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto norm = l2_norm(x, gamma);
        auto out = std::make_shared<v0::Convert>(norm, ov::element::f16);
        model = std::make_shared<ov::Model>(ov::OutputVector{out, norm}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto rms = last_axis_rms(x, gamma, ov::element::f32);
        auto out = std::make_shared<v0::Convert>(rms, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out, rms}, ov::ParameterVector{x, gamma});
    }
}

// gamma {1, 1, n} still scales the normalized axis only: fused.
TEST_F(L2NormToRMSTest, LastAxisGammaWithLeadingOnes) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, hidden});
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma)}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, hidden});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{last_axis_rms(x, gamma, ov::element::f32)}, ov::ParameterVector{x, gamma});
    }
}

// Not normalized over the last axis: left alone.
TEST_F(L2NormToRMSTest, LastAxisNotLastAxis) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, hidden, hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden, 1});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma, 1)}, ov::ParameterVector{x, gamma});
}

// Without keep_dims the reduced tensor does not broadcast against x the way RMS needs: left alone.
TEST_F(L2NormToRMSTest, LastAxisNoKeepDims) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma, -1, false)}, ov::ParameterVector{x, gamma});
}

// gamma {n, 1} has n elements but scales each row, not the normalized axis: left alone.
TEST_F(L2NormToRMSTest, LastAxisGammaColumn) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, hidden, hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden, 1});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma)}, ov::ParameterVector{x, gamma});
}

// gamma with more dims than x would change the output rank: left alone.
TEST_F(L2NormToRMSTest, LastAxisGammaHigherRank) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 1, hidden});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma)}, ov::ParameterVector{x, gamma});
}

// Rank 6 has no RMS implementation on GPU: left alone.
TEST_F(L2NormToRMSTest, LastAxisRankSix) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 1, 1, 4, hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma)}, ov::ParameterVector{x, gamma});
}

// A row too long for one work group of the RMS kernel (hidden / 8 > max work group size): left alone.
TEST_F(TransformationTestsF, L2NormToRMSLastAxisRowTooLong) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, gamma)}, ov::ParameterVector{x, gamma});
    manager.register_pass<L2NormToRMS>(4);
}

// ---------------------------------------------------------------------------------------------------------------------
// Channel-axis tests: the full chain x / norm * s * gamma + 0 over ranks, precisions and op variants
// ---------------------------------------------------------------------------------------------------------------------

using ChannelParams = std::tuple<size_t /* rank */, ov::element::Type, Floor, Inverse>;

class L2NormToRMSChannelTest : public testing::WithParamInterface<ChannelParams>, public TransformationTestsF {
public:
    L2NormToRMSChannelTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<ChannelParams>& info) {
        const auto& [rank, type, floor, inverse] = info.param;
        std::ostringstream ss;
        ss << "rank" << rank << "_" << type << "_" << floor << "_" << inverse;
        return ss.str();
    }

    static std::shared_ptr<ov::Model> getModel(size_t rank, ov::element::Type type, Floor floor, Inverse inverse) {
        auto x = std::make_shared<v0::Parameter>(type, channel_shape(rank));
        ChannelL2Norm cfg;
        cfg.floor = floor;
        cfg.inverse = inverse;
        auto normalized = l2_norm_channel(x, cfg);
        auto scaled = std::make_shared<v1::Multiply>(normalized, v0::Constant::create(type, {}, {scale_value}));
        auto weighted = std::make_shared<v1::Multiply>(scaled, v0::Constant::create(type, per_channel_shape(rank), gamma_values(type)));
        auto out = std::make_shared<v1::Add>(weighted, v0::Constant::create(type, {}, {0.f}));
        return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }

    static std::shared_ptr<ov::Model> getModelRef(size_t rank, ov::element::Type type, Floor floor) {
        auto x = std::make_shared<v0::Parameter>(type, channel_shape(rank));
        auto rms = channel_rms(x, fused_gamma(scale_value, gamma_values(type)), floor_eps(type, floor, negligible_eps(type)));
        return std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{x});
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [rank, type, floor, inverse] = GetParam();
        model = getModel(rank, type, floor, inverse);
        model_ref = getModelRef(rank, type, floor);
        manager.register_pass<L2NormToRMS>(1024);
    }
};

TEST_P(L2NormToRMSChannelTest, FusesFullChain) {}

INSTANTIATE_TEST_SUITE_P(L2NormToRMSChannel,
                         L2NormToRMSChannelTest,
                         ::testing::Combine(::testing::Values(4, 5),
                                            ::testing::Values(ov::element::f32, ov::element::f16),
                                            ::testing::Values(Floor::Clamp, Floor::MaxMin, Floor::Max),
                                            ::testing::Values(Inverse::Divide, Inverse::Power)),
                         L2NormToRMSChannelTest::getTestCaseName);

// ---------------------------------------------------------------------------------------------------------------------
// Channel-axis tests: optional parts of the chain and corner cases
// ---------------------------------------------------------------------------------------------------------------------
TEST_F(L2NormToRMSTest, ChannelNoScaleNoGamma) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x)}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(std::nullopt, std::nullopt))}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelGammaWithoutLeadingOne) {
    const auto gamma = gamma_values(ov::element::f32);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto out = std::make_shared<v1::Multiply>(l2_norm_channel(x), v0::Constant::create(ov::element::f32, {channels, 1, 1}, gamma));
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(std::nullopt, gamma))}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelDecompressedConstants) {
    const auto gamma = gamma_values(ov::element::f16);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        ChannelL2Norm cfg;
        cfg.floor = Floor::MaxMin;
        auto scaled = std::make_shared<v1::Multiply>(l2_norm_channel(x, cfg), make_const(ov::element::f32, {}, {scale_value}, true));
        auto weighted = std::make_shared<v1::Multiply>(scaled, make_const(ov::element::f32, per_channel_shape(4), gamma, true));
        auto out = std::make_shared<v1::Add>(weighted, make_const(ov::element::f32, {}, {0.f}, true));
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(scale_value, gamma))}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelNonConstGamma) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, per_channel_shape(4));
        auto scaled = std::make_shared<v1::Multiply>(l2_norm_channel(x), v0::Constant::create(ov::element::f32, {}, {scale_value}));
        auto out = std::make_shared<v1::Multiply>(scaled, gamma);
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, per_channel_shape(4));
        auto scale = v0::Constant::create(ov::element::f32, {}, {fused_gamma(scale_value, std::nullopt)[0]});
        auto fused = std::make_shared<v1::Reshape>(std::make_shared<v1::Multiply>(scale, gamma), v0::Constant::create(ov::element::i64, {1}, {-1}), false);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused->output(0))}, ov::ParameterVector{x, gamma});
    }
}

TEST_F(L2NormToRMSTest, ChannelNegativeAxis) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        ChannelL2Norm cfg;
        cfg.axes = {-3};
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(std::nullopt, std::nullopt))}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelDynamicSpatial) {
    const auto gamma = gamma_values(ov::element::f16);
    const ov::PartialShape shape{-1, channels, -1, -1};
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, shape);
        auto out = std::make_shared<v1::Multiply>(l2_norm_channel(x), v0::Constant::create(ov::element::f16, per_channel_shape(4), gamma));
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, shape);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(std::nullopt, gamma))}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelWithoutBroadcast) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(5));
        ChannelL2Norm cfg;
        cfg.broadcast = false;
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(5));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(std::nullopt, std::nullopt))}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelV1BroadcastConstantTarget) {
    const auto shape = channel_shape(4).to_shape();
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        auto norm = std::make_shared<v4::ReduceL2>(x, v0::Constant::create(ov::element::i64, {1}, {1}), true);
        auto clamp = std::make_shared<v0::Clamp>(norm, negligible_eps(ov::element::f32), type_max(ov::element::f32));
        auto bcast = std::make_shared<v1::Broadcast>(clamp, v0::Constant::create(ov::element::i64, {shape.size()}, shape));
        model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<v1::Divide>(x, bcast)}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(std::nullopt, std::nullopt))}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelNonZeroBiasStaysOutside) {
    const auto gamma = gamma_values(ov::element::f32);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto weighted = std::make_shared<v1::Multiply>(l2_norm_channel(x), v0::Constant::create(ov::element::f32, per_channel_shape(4), gamma));
        auto out = std::make_shared<v1::Add>(weighted, v0::Constant::create(ov::element::f32, {}, {0.1f}));
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto out = std::make_shared<v1::Add>(channel_rms(x, fused_gamma(std::nullopt, gamma)), v0::Constant::create(ov::element::f32, {}, {0.1f}));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
}

TEST_F(L2NormToRMSTest, ChannelSpatialFactorStaysOutside) {
    const auto shape = channel_shape(4).to_shape();
    const ov::Shape factor_shape{1, 1, shape[2], shape[3]};
    const std::vector<float> factor(ov::shape_size(factor_shape), 2.f);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        auto out = std::make_shared<v1::Multiply>(l2_norm_channel(x), v0::Constant::create(ov::element::f32, factor_shape, factor));
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        auto rms = channel_rms(x, fused_gamma(std::nullopt, std::nullopt));
        auto out = std::make_shared<v1::Multiply>(rms, v0::Constant::create(ov::element::f32, factor_shape, factor));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Channel-axis negative tests
// ---------------------------------------------------------------------------------------------------------------------

// A clip below the largest finite value of the element type can change the result, so it must stay.
TEST_F(L2NormToRMSTest, ChannelClipBelowTypeMax) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f16, channel_shape(4));
    ChannelL2Norm cfg;
    cfg.clip = 32000.0;
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
}

// Regression: a f16-maximum clip is not a no-op for a f32 norm, which can exceed 65504.
TEST_F(L2NormToRMSTest, ChannelF16MaxClampOnF32) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
    ChannelL2Norm cfg;
    cfg.clip = 65504.0;
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
}

TEST_F(L2NormToRMSTest, ChannelF16MaxMinimumOnF32) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
    ChannelL2Norm cfg;
    cfg.floor = Floor::MaxMin;
    cfg.clip = 65504.0;
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
}

// Same, with the f16 clip decompressed to f32 as a compressed f32 model carries it.
TEST_F(L2NormToRMSTest, ChannelDecompressedF16MaxMinimumOnF32) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
    auto norm = std::make_shared<v4::ReduceL2>(x, v0::Constant::create(ov::element::i64, {1}, {1}), true);
    auto max = std::make_shared<v1::Maximum>(norm, v0::Constant::create(ov::element::f32, {}, {negligible_eps(ov::element::f32)}));
    auto min = std::make_shared<v1::Minimum>(max, make_const(ov::element::f32, {}, {65504.f}, true));
    model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<v1::Divide>(x, min)}, ov::ParameterVector{x});
}

// RMS maps axis 1 to the feature axis for rank-4/5 tensors only.
TEST_F(L2NormToRMSTest, ChannelRankThree) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, channels, 28});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x)}, ov::ParameterVector{x});
}

// C goes into gamma and eps, so it must be static.
TEST_F(L2NormToRMSTest, ChannelDynamicChannels) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 8, 8});
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x)}, ov::ParameterVector{x});
}

// Without keep_dims the norm is not a per-pixel divisor of the RMS form.
TEST_F(L2NormToRMSTest, ChannelNoKeepDims) {
    // Batch 1, so the reduced {1, H, W} still numpy-broadcasts to {1, C, H, W}.
    const ov::Shape shape{1, channels, 6, 10};
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
    auto norm = std::make_shared<v4::ReduceL2>(x, v0::Constant::create(ov::element::i64, {1}, {1}), false);
    auto clamp = std::make_shared<v0::Clamp>(norm, negligible_eps(ov::element::f32), type_max(ov::element::f32));
    auto bcast = std::make_shared<v1::Broadcast>(clamp, v0::Constant::create(ov::element::i64, {shape.size()}, shape));
    model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<v1::Divide>(x, bcast)}, ov::ParameterVector{x});
}

// Normalized over a spatial axis: not RMS on axis 1.
TEST_F(L2NormToRMSTest, ChannelSpatialAxis) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
    ChannelL2Norm cfg;
    cfg.axes = {2};
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
}

// Normalized over the channel and a spatial axis: not RMS on axis 1.
TEST_F(L2NormToRMSTest, ChannelAndSpatialAxes) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
    ChannelL2Norm cfg;
    cfg.axes = {1, 2};
    model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
}

// The norm is used elsewhere too: fusing would not remove the reduction.
TEST_F(L2NormToRMSTest, ChannelNormHasOtherConsumer) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
    auto norm = std::make_shared<v4::ReduceL2>(x, v0::Constant::create(ov::element::i64, {1}, {1}), true);
    auto clamp = std::make_shared<v0::Clamp>(norm, negligible_eps(ov::element::f32), type_max(ov::element::f32));
    auto div = std::make_shared<v1::Divide>(x, clamp);
    model = std::make_shared<ov::Model>(ov::OutputVector{div, norm}, ov::ParameterVector{x});
}

// The normalized x is used elsewhere too: the gamma Multiply stays outside, and RMS replaces the normalization.
TEST_F(L2NormToRMSTest, ChannelNormalizedHasOtherConsumer) {
    const auto gamma = gamma_values(ov::element::f32);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto normalized = l2_norm_channel(x);
        auto weighted = std::make_shared<v1::Multiply>(normalized, v0::Constant::create(ov::element::f32, per_channel_shape(4), gamma));
        model = std::make_shared<ov::Model>(ov::OutputVector{weighted, normalized}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto rms = channel_rms(x, fused_gamma(std::nullopt, std::nullopt));
        auto weighted = std::make_shared<v1::Multiply>(rms, v0::Constant::create(ov::element::f32, per_channel_shape(4), gamma));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{weighted, rms}, ov::ParameterVector{x});
    }
}

// Only the root may have several consumers.
TEST_F(L2NormToRMSTest, ChannelRootHasTwoConsumers) {
    const auto gamma = gamma_values(ov::element::f32);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto weighted = std::make_shared<v1::Multiply>(l2_norm_channel(x), v0::Constant::create(ov::element::f32, per_channel_shape(4), gamma));
        model = std::make_shared<ov::Model>(ov::OutputVector{weighted, weighted}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto rms = channel_rms(x, fused_gamma(std::nullopt, gamma));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms, rms}, ov::ParameterVector{x});
    }
}

// The Broadcast expands x itself, so the result does not have the shape of RMS(x).
TEST_F(L2NormToRMSTest, ChannelBroadcastExpandsX) {
    const ov::Shape x_shape{1, channels, 1, 10};
    const ov::Shape target{1, channels, 6, 10};
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, x_shape);
    auto norm = std::make_shared<v4::ReduceL2>(x, v0::Constant::create(ov::element::i64, {1}, {1}), true);
    auto clamp = std::make_shared<v0::Clamp>(norm, negligible_eps(ov::element::f32), type_max(ov::element::f32));
    auto bcast = std::make_shared<v3::Broadcast>(clamp, v0::Constant::create(ov::element::i64, {target.size()}, target));
    model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<v1::Divide>(x, bcast)}, ov::ParameterVector{x});
}

// ---------------------------------------------------------------------------------------------------------------------
// eps gate: the floor max(||x||_2, eps) is fused only for an eps negligible in the element type of the norm
// ---------------------------------------------------------------------------------------------------------------------

// The f16 model form: a f32 eps Constant decompressed to the f16 Maximum. The pass reads the f32 value (1e-12).
TEST_F(L2NormToRMSTest, ChannelF16DecompressedF32Eps) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, channel_shape(4));
        auto norm = std::make_shared<v4::ReduceL2>(x, v0::Constant::create(ov::element::i64, {1}, {1}), true);
        auto eps = std::make_shared<v0::Convert>(v0::Constant::create(ov::element::f32, {}, {1e-12f}), ov::element::f16);
        auto max = std::make_shared<v1::Maximum>(norm, eps);
        model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<v1::Divide>(x, max)}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, channel_shape(4));
        auto rms = channel_rms(x, fused_gamma(std::nullopt, std::nullopt), static_cast<double>(1e-12f));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{x});
    }
}

// eps exactly at the f16 limit, denorm_min(f16) / 1024 = 2^-34: fused.
TEST_F(L2NormToRMSTest, ChannelF16EpsAtLimit) {
    const double eps = std::ldexp(1.0, -34);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, channel_shape(4));
        ChannelL2Norm cfg;
        cfg.eps = eps;
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, channel_shape(4));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(x, fused_gamma(std::nullopt, std::nullopt), eps)}, ov::ParameterVector{x});
    }
}

struct EpsNotNegligibleCase {
    std::string name;
    ov::element::Type type;
    Floor floor;
    double eps;
};

class L2NormToRMSChannelEpsNotNegligibleTest : public testing::WithParamInterface<EpsNotNegligibleCase>, public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& p = GetParam();
        auto x = std::make_shared<v0::Parameter>(p.type, channel_shape(4));
        ChannelL2Norm cfg;
        cfg.floor = p.floor;
        cfg.eps = p.eps;
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_channel(x, cfg)}, ov::ParameterVector{x});
        manager.register_pass<L2NormToRMS>(1024);
    }
};

// The floor would differ from RMS's addend by more than the element type resolves: left alone.
TEST_P(L2NormToRMSChannelEpsNotNegligibleTest, LeftAlone) {}

INSTANTIATE_TEST_SUITE_P(L2NormToRMSChannel,
                         L2NormToRMSChannelEpsNotNegligibleTest,
                         ::testing::Values(EpsNotNegligibleCase{"f32_Clamp_1em12", ov::element::f32, Floor::Clamp, 1e-12},
                                           EpsNotNegligibleCase{"f32_Max_1em12", ov::element::f32, Floor::Max, 1e-12},
                                           EpsNotNegligibleCase{"f32_MaxMin_1em12", ov::element::f32, Floor::MaxMin, 1e-12},
                                           EpsNotNegligibleCase{"f16_Clamp_just_above_limit", ov::element::f16, Floor::Clamp, std::ldexp(1.0, -33)},
                                           EpsNotNegligibleCase{"f16_Clamp_1em4", ov::element::f16, Floor::Clamp, 1e-4},
                                           EpsNotNegligibleCase{"f16_Max_1em4", ov::element::f16, Floor::Max, 1e-4},
                                           EpsNotNegligibleCase{"f32_Clamp_negative", ov::element::f32, Floor::Clamp, -1.0},
                                           EpsNotNegligibleCase{"f32_Max_inf", ov::element::f32, Floor::Max, std::numeric_limits<double>::infinity()}),
                         [](const testing::TestParamInfo<EpsNotNegligibleCase>& info) {
                             return info.param.name;
                         });

// ---------------------------------------------------------------------------------------------------------------------
// auto_broadcast: only numpy-broadcasting eltwise ops are taken in
// ---------------------------------------------------------------------------------------------------------------------

// A PDPD-broadcast gamma Multiply is not folded into gamma; the numpy chain below it still is.
TEST_F(L2NormToRMSTest, ChannelPdpdGammaStaysOutside) {
    const auto gamma = gamma_values(ov::element::f32);
    const ov::op::AutoBroadcastSpec pdpd(ov::op::AutoBroadcastType::PDPD);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto out = std::make_shared<v1::Multiply>(l2_norm_channel(x), v0::Constant::create(ov::element::f32, per_channel_shape(4), gamma), pdpd);
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto rms = channel_rms(x, fused_gamma(std::nullopt, std::nullopt));
        auto out = std::make_shared<v1::Multiply>(rms, v0::Constant::create(ov::element::f32, per_channel_shape(4), gamma), pdpd);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});
    }
}

// A PDPD-broadcast gamma Multiply in the last-axis form: left alone.
TEST_F(L2NormToRMSTest, LastAxisPdpdGamma) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
    auto out = l2_norm(x, gamma, -1, true, last_axis_eps, ov::op::AutoBroadcastType::PDPD);
    model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
}

// Regression: an inf eps is outside the range the callback accepts, so the pattern must not match it (it used to
// assert in the callback).
TEST_F(L2NormToRMSTest, LastAxisInfiniteEps) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
    auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
    auto out = l2_norm(x, gamma, -1, true, std::numeric_limits<float>::infinity());
    model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
}

namespace {

// A model output together with the parameters it depends on, so a test builds model and model_ref separately.
struct NormInput {
    ov::Output<ov::Node> x;
    ov::ParameterVector params;
};

std::shared_ptr<ov::Node> constant_gamma() {
    return ov::op::v0::Constant::create(ov::element::f32, {hidden}, {1.5f});
}

std::shared_ptr<ov::Model> make_model(const std::shared_ptr<ov::Node>& out, const ov::ParameterVector& params) {
    return std::make_shared<ov::Model>(ov::OutputVector{out}, params);
}

// MatMul(x, W) {1, 16, n}
NormInput matmul_output() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, hidden});
    return {std::make_shared<ov::op::v0::MatMul>(x, ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, {0.01f})), {x}};
}

// Projection outputs: a MatMul, possibly behind ops that only move or select elements.
enum class Projection {
    MatMul,
    HeadSplit,  // Reshape -> Transpose -> Gather, as a q/k head split
    Split,      // VariadicSplit
};

// MatMul(x, W) {1, 16, n} after the f32 -> f16 ConvertPrecision of the model inputs too: x and W are f16.
NormInput matmul_output_f16() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 16, hidden});
    return {std::make_shared<ov::op::v0::MatMul>(x, ov::op::v0::Constant::create(ov::element::f16, {hidden, hidden}, {0.01f})), {x}};
}

// The projection of a MatMul output in.
NormInput project(Projection projection, NormInput in) {
    switch (projection) {
    case Projection::MatMul:
        return in;
    case Projection::HeadSplit: {
        auto heads =
            std::make_shared<ov::op::v1::Reshape>(in.x, ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 16, 1, hidden}), false);
        auto transposed = std::make_shared<ov::op::v1::Transpose>(heads, ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 2, 1, 3}));
        auto head = std::make_shared<ov::op::v8::Gather>(transposed,
                                                         ov::op::v0::Constant::create(ov::element::i64, {}, {0}),
                                                         ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
        return {head, in.params};
    }
    case Projection::Split: {
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(in.x,
                                                                 ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                                                 ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{8, 8}));
        return {split->output(0), in.params};
    }
    }
    OPENVINO_THROW("unknown Projection");
}

NormInput projection_output(Projection projection) {
    return project(projection, matmul_output());
}

// Other inputs: the early pass leaves their norms to the L2NormToRMS run after ConvertPrecision.
enum class NotProjection {
    ResidualAdd,  // MatMul + MatMul
    BiasAdd,      // MatMul + constant bias
    ModelInput,
    ReadValue,  // MatMul + ReadValue state
    Exp,        // Exp(MatMul): may overflow f16, MarkExpInReduceOpPath keeps it in FP32
};

std::shared_ptr<ov::Model> norm_of(NotProjection input) {
    switch (input) {
    case NotProjection::ResidualAdd: {
        auto a = matmul_output();
        auto b = matmul_output();
        auto residual = std::make_shared<ov::op::v1::Add>(a.x, b.x);
        return make_model(l2_norm(residual, constant_gamma()), {a.params[0], b.params[0]});
    }
    case NotProjection::BiasAdd: {
        auto in = matmul_output();
        auto biased = std::make_shared<ov::op::v1::Add>(in.x, ov::op::v0::Constant::create(ov::element::f32, {hidden}, {0.5f}));
        return make_model(l2_norm(biased, constant_gamma()), in.params);
    }
    case NotProjection::ModelInput: {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, hidden});
        return make_model(l2_norm(x, constant_gamma()), {x});
    }
    case NotProjection::ReadValue: {
        const ov::Shape shape{1, 16, hidden};
        auto in = matmul_output();
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, ov::element::f32, "residual_state"});
        auto state = std::make_shared<ov::op::v6::ReadValue>(ov::op::v0::Constant::create(ov::element::f32, shape, {0.f}), variable);
        auto residual = std::make_shared<ov::op::v1::Add>(in.x, state);
        auto assign = std::make_shared<ov::op::v6::Assign>(residual, variable);
        return std::make_shared<ov::Model>(ov::OutputVector{l2_norm(residual, constant_gamma())}, ov::SinkVector{assign}, in.params);
    }
    case NotProjection::Exp: {
        auto in = matmul_output();
        return make_model(l2_norm(std::make_shared<ov::op::v0::Exp>(in.x), constant_gamma()), in.params);
    }
    }
    OPENVINO_THROW("unknown NotProjection");
}

// A node of the decomposed norm that is already marked to stay in FP32 before the pass, e.g. by the model's rt_info.
enum class MarkedNode {
    MatMul,  // the projection: x is computed in FP32
    View,    // a Reshape between the MatMul and the norm
    Divide,
    OutputConvert,         // the trailing Convert that the RMS would absorb
    DivideFromF32,         // disable_conversion(node, f32, f16): only for its own source type
    OutputConvertFromF32,  // disable_conversion(node, f32, f16): only for its own source type
};

bool on_output_convert(MarkedNode marked) {
    return marked == MarkedNode::OutputConvert || marked == MarkedNode::OutputConvertFromF32;
}

void mark_fp32(const std::shared_ptr<ov::Node>& node, MarkedNode marked) {
    if (marked == MarkedNode::DivideFromF32 || marked == MarkedNode::OutputConvertFromF32) {
        ov::disable_conversion(node, ov::element::f32, ov::element::f16);
    } else {
        ov::disable_conversion(node, ov::element::f16);
    }
}

// A norm of a MatMul output, with one node marked to stay in FP32.
std::shared_ptr<ov::Model> norm_with_marked_node(MarkedNode marked) {
    auto in = matmul_output();
    if (marked == MarkedNode::MatMul) {
        mark_fp32(in.x.get_node_shared_ptr(), marked);
        return make_model(l2_norm(in.x, constant_gamma()), in.params);
    }
    if (marked == MarkedNode::View) {
        auto view = std::make_shared<ov::op::v1::Reshape>(in.x, ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{1, 16, hidden}), false);
        mark_fp32(view, marked);
        return make_model(l2_norm(view, constant_gamma()), in.params);
    }
    auto norm = l2_norm(in.x, constant_gamma());
    if (on_output_convert(marked)) {
        auto convert = std::make_shared<ov::op::v0::Convert>(norm, ov::element::f32);
        mark_fp32(convert, marked);
        return make_model(convert, in.params);
    }
    mark_fp32(norm->get_input_node_shared_ptr(0), marked);  // the Divide
    return make_model(norm, in.params);
}

// gamma = (Convert(u16 weight) - zp) * scale with weight up to 65535 (above the f16 range)
std::shared_ptr<ov::Node> u16_dequantized_gamma() {
    std::vector<uint16_t> q(hidden, 40000);
    q[0] = 65535;
    auto weight = std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::u16, {hidden}, q), ov::element::f32);
    auto zp = std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::u16, {}, {127}), ov::element::f32);
    auto shifted = std::make_shared<ov::op::v1::Subtract>(weight, zp);
    return std::make_shared<ov::op::v1::Multiply>(shifted, ov::op::v0::Constant::create(ov::element::f32, {}, {0.000855f}));
}

// L2NormToRMSBeforeConvertPrecision followed by KeepDequantizationPrecision and the f32 -> f16 ConvertPrecision of the
// GPU pipeline, with precision-sensitive subgraphs kept in FP32. Unlike in the GPU pipeline, model inputs and outputs
// are converted too: the Convert that ConvertPrecision otherwise inserts before a Result does not take over the
// Result's tensor names, which the fixture checks. The references are the graphs after ConvertPrecision, so the
// comparison also checks element types: an FP32 mark on the RMS would keep it in f32.
class L2NormToRMSPipeline : public TransformationTestsF {
public:
    L2NormToRMSPipeline() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
        manager.register_pass<ov::pass::KeepDequantizationPrecision>(ov::element::TypeVector{ov::element::i32, ov::element::u32, ov::element::u16}, true);
        manager.register_pass<ov::pass::ConvertPrecision>(ov::element::f32, ov::element::f16, type_to_fuse_map{}, true, true);
    }
};

// f16 RMS of x with the given f32 gamma, scaled by 1 / sqrt(N) in f32 as the pass folds it, then stored in f16.
std::shared_ptr<ov::Node> f16_rms(const ov::Output<ov::Node>& x, const std::vector<float>& gamma) {
    const auto inv_sqrt_n = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hidden)));
    std::vector<ov::float16> scaled;
    scaled.reserve(gamma.size());
    for (const float g : gamma) {
        scaled.emplace_back(g * inv_sqrt_n);
    }
    auto gamma_f16 = ov::op::v0::Constant::create(ov::element::f16, {hidden}, scaled);
    return std::make_shared<ov::op::internal::RMS>(x, gamma_f16, last_axis_eps / static_cast<float>(hidden), ov::element::f16);
}

class L2NormToRMSEarlyProjection : public TransformationTestsF, public WithParamInterface<Projection> {};

class L2NormToRMSEarlyNotProjection : public TransformationTestsF, public WithParamInterface<NotProjection> {};

class L2NormToRMSEarlyMarkedNode : public TransformationTestsF, public WithParamInterface<MarkedNode> {};

}  // namespace

// Before ConvertPrecision, the norm of a projection output is fused, without an FP32 mark on the RMS.
TEST_P(L2NormToRMSEarlyProjection, Fused) {
    {
        auto in = projection_output(GetParam());
        model = make_model(l2_norm(in.x, constant_gamma()), in.params);
    }
    {
        auto in = projection_output(GetParam());
        model_ref = make_model(last_axis_rms(in.x, constant_gamma(), ov::element::f32), in.params);
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSEarlyProjection, Values(Projection::MatMul, Projection::HeadSplit, Projection::Split));

// Before ConvertPrecision, any other norm stays decomposed (the reference is the unchanged model): the L2NormToRMS run
// after ConvertPrecision fuses it, and MarkDivWithEps keeps it and a residual stream in FP32 until then.
TEST_P(L2NormToRMSEarlyNotProjection, LeftDecomposed) {
    model = norm_of(GetParam());
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         L2NormToRMSEarlyNotProjection,
                         Values(NotProjection::ResidualAdd, NotProjection::BiasAdd, NotProjection::ModelInput, NotProjection::ReadValue, NotProjection::Exp));

// Before ConvertPrecision, an FP32 mark on the norm is not lost. A norm with a marked node stays decomposed (the
// reference is the unchanged model): the fusion would remove that node, and copy_runtime_info does not copy the mark to
// the RMS. A marked trailing Convert is not absorbed: the norm is fused, and the Convert stays with its mark.
TEST_P(L2NormToRMSEarlyMarkedNode, MarkKept) {
    model = norm_with_marked_node(GetParam());
    if (on_output_convert(GetParam())) {
        auto in = matmul_output();
        auto convert = std::make_shared<ov::op::v0::Convert>(last_axis_rms(in.x, constant_gamma(), ov::element::f32), ov::element::f32);
        mark_fp32(convert, GetParam());
        model_ref = make_model(convert, in.params);
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         L2NormToRMSEarlyMarkedNode,
                         Values(MarkedNode::MatMul,
                                MarkedNode::View,
                                MarkedNode::Divide,
                                MarkedNode::OutputConvert,
                                MarkedNode::DivideFromF32,
                                MarkedNode::OutputConvertFromF32));

// A q/k norm (head split of a MatMul output) runs in f16 after ConvertPrecision: x, gamma and the output are f16.
TEST_F(L2NormToRMSPipeline, ProjectionNormRunsInF16) {
    {
        auto in = projection_output(Projection::HeadSplit);
        model = make_model(l2_norm(in.x, constant_gamma()), in.params);
    }
    {
        auto in = project(Projection::HeadSplit, matmul_output_f16());
        model_ref = make_model(f16_rms(in.x, std::vector<float>(hidden, 1.5f)), in.params);
    }
}

// A q/k norm with a gamma dequantized from a u16 Constant (known at compile time, fits in f16) runs in f16 after
// ConvertPrecision, and its gamma is finite: the dequantization is folded in FP32 before the conversion to f16, so
// 65535 does not become inf.
TEST_F(L2NormToRMSPipeline, DequantizedConstantGammaNormRunsInF16) {
    {
        auto in = projection_output(Projection::HeadSplit);
        model = make_model(l2_norm(in.x, u16_dequantized_gamma()), in.params);
    }
    {
        std::vector<float> gamma(hidden, (40000.f - 127.f) * 0.000855f);
        gamma[0] = (65535.f - 127.f) * 0.000855f;
        auto in = project(Projection::HeadSplit, matmul_output_f16());
        model_ref = make_model(f16_rms(in.x, gamma), in.params);
    }
}

// Before ConvertPrecision, a gamma dequantized from a u16 Constant is known at compile time and fits in f16: the norm
// of a projection output is fused, without precision marks, and the RMS takes gamma / sqrt(N) folded from the
// dequantized value.
TEST_F(TransformationTestsF, L2NormToRMS_DequantizedConstantGammaFused) {
    {
        auto in = matmul_output();
        model = make_model(l2_norm(in.x, u16_dequantized_gamma()), in.params);
    }
    {
        auto in = matmul_output();
        // gamma / sqrt(N) folded from the dequantized value, in f32
        std::vector<float> scaled(hidden, (40000.f - 127.f) * 0.000855f * 0.125f);
        scaled[0] = (65535.f - 127.f) * 0.000855f * 0.125f;
        auto rms = std::make_shared<ov::op::internal::RMS>(in.x,
                                                           ov::op::v0::Constant::create(ov::element::f32, {hidden}, scaled),
                                                           last_axis_eps / static_cast<float>(hidden),
                                                           ov::element::f32);
        model_ref = make_model(rms, in.params);
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Before ConvertPrecision, a projection norm whose gamma exceeds half the f16 maximum stays decomposed (the reference is
// the unchanged model): 40000 fits in f16, but the bound leaves room for the rounding of the scaled gamma.
TEST_F(TransformationTestsF, L2NormToRMS_EarlyGammaOutOfF16RangeLeftDecomposed) {
    auto in = matmul_output();
    model = make_model(l2_norm(in.x, ov::op::v0::Constant::create(ov::element::f32, {hidden}, {40000.f})), in.params);
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
}

// Before ConvertPrecision, a projection norm whose gamma is not known at compile time (a model input) stays decomposed
// (the reference is the unchanged model): its range cannot be checked against f16.
TEST_F(TransformationTestsF, L2NormToRMS_EarlyNonConstantGammaLeftDecomposed) {
    auto in = matmul_output();
    auto gamma = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{hidden});
    in.params.push_back(gamma);
    model = make_model(l2_norm(in.x, gamma), in.params);
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
}

// Before ConvertPrecision, a projection norm is fused even if its output feeds a residual stream, and the norm of that
// residual stream stays decomposed for the L2NormToRMS run after ConvertPrecision.
TEST_F(TransformationTestsF, L2NormToRMS_EarlyFusedNormFeedsDeferredResidualNorm) {
    {
        auto projected = matmul_output();
        auto other = matmul_output();
        auto residual = std::make_shared<ov::op::v1::Add>(l2_norm(projected.x, constant_gamma()), other.x);
        model = make_model(l2_norm(residual, constant_gamma()), {projected.params[0], other.params[0]});
    }
    {
        auto projected = matmul_output();
        auto other = matmul_output();
        auto residual = std::make_shared<ov::op::v1::Add>(last_axis_rms(projected.x, constant_gamma(), ov::element::f32), other.x);
        model_ref = make_model(l2_norm(residual, constant_gamma()), {projected.params[0], other.params[0]});
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// Before ConvertPrecision, a projection norm with a negative eps stays decomposed (the reference is the unchanged model):
// the output bound of the f16 RMS needs eps >= 0.
TEST_F(TransformationTestsF, L2NormToRMS_EarlyNegativeEpsLeftDecomposed) {
    auto in = matmul_output();
    model = make_model(l2_norm(in.x, constant_gamma(), -1, true, -1e-6f), in.params);
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
}
