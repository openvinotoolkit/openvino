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
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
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
#include "openvino/op/util/variable.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/convert_precision.hpp"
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
    // Folded when gamma is a Constant; otherwise marked to stay in FP32, as the pass does.
    auto scaled_gamma = ov::op::util::make_try_fold<v1::Multiply>(gamma, inv_sqrt_n);
    if (!ov::is_type<v0::Constant>(scaled_gamma)) {
        ov::disable_conversion(scaled_gamma, ov::element::f16);
    }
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

std::shared_ptr<ov::Node> add_bias(const ov::Output<ov::Node>& x) {
    return std::make_shared<ov::op::v1::Add>(x, ov::op::v0::Constant::create(ov::element::f32, {hidden}, {0.5f}));
}

std::shared_ptr<ov::Node> constant_gamma() {
    return ov::op::v0::Constant::create(ov::element::f32, {hidden}, {1.5f});
}

// MatMul(x, W): not a residual stream (a model input itself counts as one)
NormInput matmul_output() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, hidden});
    return {std::make_shared<ov::op::v0::MatMul>(x, ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, {0.01f})), {x}};
}

// (h + b) + (branch + bias) with h, b, branch MatMul outputs: a residual stream, the final Add has two non-constant
// inputs. The walk stops at the MatMuls, so only the residual Add makes the norm residual-fed (not a model input).
NormInput residual_stream() {
    auto h = matmul_output();
    auto b = matmul_output();
    auto branch = matmul_output();
    auto prev_residual = std::make_shared<ov::op::v1::Add>(h.x, b.x);
    auto residual = std::make_shared<ov::op::v1::Add>(prev_residual, add_bias(branch.x));
    return {residual, {h.params[0], b.params[0], branch.params[0]}};
}

// MatMul + bias: an Add with a constant input is a bias, not a residual connection
NormInput bias_only() {
    auto in = matmul_output();
    return {add_bias(in.x), in.params};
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

std::shared_ptr<ov::Model> make_model(const std::shared_ptr<ov::Node>& out, const ov::ParameterVector& params) {
    return std::make_shared<ov::Model>(ov::OutputVector{out}, params);
}

// What lies between the residual Add and the norm. The FP32 mark propagates up through each of these ops.
enum class ResidualLink {
    Direct,
    BiasAdd,    // Add of a constant bias
    Reshape,    // rank-changing Reshape {1, 16, n} -> {16, n}
    Abs,        // unary elementwise arithmetic
    Broadcast,  // {1, 16, n} -> {2, 16, n}
};

ov::Output<ov::Node> link_to_norm(const ov::Output<ov::Node>& residual, ResidualLink link) {
    switch (link) {
    case ResidualLink::Direct:
        return residual;
    case ResidualLink::BiasAdd:
        return add_bias(residual);
    case ResidualLink::Reshape:
        return std::make_shared<ov::op::v1::Reshape>(residual, ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{16, hidden}), false);
    case ResidualLink::Abs:
        return std::make_shared<ov::op::v0::Abs>(residual);
    case ResidualLink::Broadcast:
        return std::make_shared<ov::op::v3::Broadcast>(residual, ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{2, 16, hidden}));
    }
    OPENVINO_THROW("unknown ResidualLink");
}

// L2NormToRMSBeforeConvertPrecision followed by the f32 -> f16 ConvertPrecision of the GPU pipeline
// (precision-sensitive subgraphs kept in FP32, model inputs and outputs keep their types).
void fuse_and_convert_to_f16(const std::shared_ptr<ov::Model>& model) {
    ov::pass::Manager manager;
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    manager.register_pass<ov::pass::ConvertPrecision>(ov::element::f32, ov::element::f16, type_to_fuse_map{}, true, false);
    manager.run_passes(model);
}

std::shared_ptr<ov::op::internal::RMS> single_rms(const std::shared_ptr<ov::Model>& model) {
    std::shared_ptr<ov::op::internal::RMS> found;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto rms = ov::as_type_ptr<ov::op::internal::RMS>(op)) {
            EXPECT_EQ(found, nullptr) << "expected a single RMS";
            found = rms;
        }
    }
    return found;
}

const std::vector<ResidualLink> residual_links{ResidualLink::Direct, ResidualLink::BiasAdd, ResidualLink::Reshape, ResidualLink::Abs, ResidualLink::Broadcast};

class L2NormToRMSResidualFed : public TransformationTestsF, public WithParamInterface<ResidualLink> {};

class L2NormToRMSResidualFedPipeline : public TestWithParam<ResidualLink> {};

}  // namespace

// A residual-fed norm is fused and its RMS is marked to stay in FP32, so ConvertPrecision keeps the residual stream
// in FP32 (as MarkDivWithEps did for the decomposed norm).
TEST_P(L2NormToRMSResidualFed, FusedAndMarkedFP32) {
    {
        auto in = residual_stream();
        model = make_model(l2_norm(link_to_norm(in.x, GetParam()), constant_gamma()), in.params);
    }
    {
        auto in = residual_stream();
        auto fused = last_axis_rms(link_to_norm(in.x, GetParam()), constant_gamma(), ov::element::f32);
        ov::disable_conversion(fused, ov::element::f16);
        model_ref = make_model(fused, in.params);
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// After ConvertPrecision the residual Adds and the RMS stay in FP32.
TEST_P(L2NormToRMSResidualFedPipeline, ResidualStreamStaysFP32AfterConvertPrecision) {
    auto in = residual_stream();
    auto m = make_model(l2_norm(link_to_norm(in.x, GetParam()), constant_gamma()), in.params);
    fuse_and_convert_to_f16(m);

    const auto fused = single_rms(m);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(fused->get_output_element_type(0), ov::element::f32);
    for (const auto& op : m->get_ordered_ops()) {
        if (ov::is_type<ov::op::v1::Add>(op)) {
            EXPECT_EQ(op->get_output_element_type(0), ov::element::f32) << op->get_friendly_name();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSResidualFed, ValuesIn(residual_links));
INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSResidualFedPipeline, ValuesIn(residual_links));

// A norm fed by a bias Add is not residual-fed: fused without the FP32 mark.
TEST_F(TransformationTestsF, L2NormToRMS_BiasFedNormFused) {
    {
        auto in = bias_only();
        model = make_model(l2_norm(in.x, constant_gamma()), in.params);
    }
    {
        auto in = bias_only();
        model_ref = make_model(last_axis_rms(in.x, constant_gamma(), ov::element::f32), in.params);
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

namespace {
// A node of the decomposed norm that is already marked to stay in FP32 before the pass, e.g. by the model's rt_info.
enum class MarkedNode {
    Divide,
    OutputConvert,         // the trailing Convert that the RMS absorbs
    DivideFromF32,         // disable_conversion(node, f32, f16): only for its own source type
    OutputConvertFromF32,  // disable_conversion(node, f32, f16): only for its own source type
};

bool on_output_convert(MarkedNode marked) {
    return marked == MarkedNode::OutputConvert || marked == MarkedNode::OutputConvertFromF32;
}

// Other rt_info of the absorbed output Convert, which the RMS takes over.
constexpr const char* output_convert_rt_key = "l2_norm_to_rms_test_output_convert";

// A norm fed by a MatMul (not a residual connection), with one node marked to stay in FP32.
std::shared_ptr<ov::Model> norm_with_marked_node(MarkedNode marked) {
    auto in = matmul_output();
    auto norm = l2_norm(in.x, constant_gamma());
    std::shared_ptr<ov::Node> out = norm;
    std::shared_ptr<ov::Node> node = norm->get_input_node_shared_ptr(0);  // the Divide
    if (on_output_convert(marked)) {
        out = std::make_shared<ov::op::v0::Convert>(norm, ov::element::f32);
        out->get_rt_info()[output_convert_rt_key] = std::string("kept");
        node = out;
    }
    if (marked == MarkedNode::DivideFromF32 || marked == MarkedNode::OutputConvertFromF32) {
        ov::disable_conversion(node, ov::element::f32, ov::element::f16);
    } else {
        ov::disable_conversion(node, ov::element::f16);
    }
    return make_model(out, in.params);
}

const std::vector<MarkedNode> marked_nodes{MarkedNode::Divide, MarkedNode::OutputConvert, MarkedNode::DivideFromF32, MarkedNode::OutputConvertFromF32};

class L2NormToRMSMarkedNode : public TransformationTestsF, public WithParamInterface<MarkedNode> {};

class L2NormToRMSMarkedNodePipeline : public TestWithParam<MarkedNode> {};
}  // namespace

// The fusion removes the marked node: the RMS gets its FP32 mark (and the rt_info of an absorbed output Convert).
TEST_P(L2NormToRMSMarkedNode, MarkKeptOnRMS) {
    model = norm_with_marked_node(GetParam());
    {
        auto in = matmul_output();
        auto fused = last_axis_rms(in.x, constant_gamma(), ov::element::f32);
        ov::disable_conversion(fused, ov::element::f16);
        if (on_output_convert(GetParam())) {
            fused->get_rt_info()[output_convert_rt_key] = std::string("kept");
        }
        model_ref = make_model(fused, in.params);
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

// After ConvertPrecision the RMS still computes and writes f32. In f16 a large input (e.g. 70000) would give inf and
// then NaN.
TEST_P(L2NormToRMSMarkedNodePipeline, RMSStaysFP32AfterConvertPrecision) {
    auto m = norm_with_marked_node(GetParam());
    fuse_and_convert_to_f16(m);

    const auto fused = single_rms(m);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(fused->get_output_element_type(0), ov::element::f32);
}

INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSMarkedNode, ValuesIn(marked_nodes));
INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSMarkedNodePipeline, ValuesIn(marked_nodes));

// A residual Add of a MatMul output and a ReadValue with a Constant initializer: the state changes at run time, so the
// Add is a residual connection and stays in FP32 (in f16 the sum can overflow).
TEST(L2NormToRMSPipeline, ResidualWithReadValueStaysFP32) {
    const ov::Shape shape{1, 16, hidden};
    auto in = matmul_output();
    auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, ov::element::f32, "residual_state"});
    auto state = std::make_shared<ov::op::v6::ReadValue>(ov::op::v0::Constant::create(ov::element::f32, shape, {0.f}), variable);
    auto residual = std::make_shared<ov::op::v1::Add>(in.x, state);
    auto assign = std::make_shared<ov::op::v6::Assign>(residual, variable);
    auto m = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(residual, constant_gamma())}, ov::SinkVector{assign}, in.params);
    fuse_and_convert_to_f16(m);

    const auto fused = single_rms(m);
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(ov::is_conversion_disabled(fused, ov::element::f16));
    EXPECT_EQ(fused->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(residual->get_output_element_type(0), ov::element::f32);
}

namespace {
// The norm is not residual-fed, so after ConvertPrecision it runs in f16. The graph comparison in the tests above
// does not catch an extra FP32 mark: it checks only that the reference's rt_info keys are present.
void expect_norm_runs_in_f16(const NormInput& in) {
    auto m = make_model(l2_norm(in.x, constant_gamma()), in.params);
    fuse_and_convert_to_f16(m);

    const auto fused = single_rms(m);
    ASSERT_NE(fused, nullptr);
    EXPECT_FALSE(ov::is_conversion_disabled(fused, ov::element::f16));
    EXPECT_EQ(fused->get_input_element_type(0), ov::element::f16);
    EXPECT_EQ(fused->get_output_element_type(0), ov::element::f16);
}
}  // namespace

TEST(L2NormToRMSPipeline, BiasFedNormRunsInF16) {
    expect_norm_runs_in_f16(bias_only());
}

// A q/k-norm-like L2 norm fed by a MatMul (not a residual connection) runs in f16 after ConvertPrecision.
TEST(L2NormToRMSPipeline, NonResidualNormRunsInF16) {
    expect_norm_runs_in_f16(matmul_output());
}

// A norm fed directly by a model input stays in FP32, as the decomposed norm did: the input may carry a residual
// stream, e.g. in a model split per layer.
TEST(L2NormToRMSPipeline, ModelInputFedNormStaysFP32) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, hidden});
    auto m = make_model(l2_norm(x, constant_gamma()), {x});
    fuse_and_convert_to_f16(m);

    const auto fused = single_rms(m);
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(ov::is_conversion_disabled(fused, ov::element::f16));
    EXPECT_EQ(fused->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(fused->get_output_element_type(0), ov::element::f32);
}

// gamma = (Convert(u16 model input) - zp) * scale, as ONNX Runtime with the OpenVINO EP feeds a shared gamma
// initializer: after ConvertPrecision the Convert of the u16 input still converts to f32 (to f16, 65535 is inf), and
// the dequantization and the scaled gamma stay in FP32. x is a MatMul output (a PSX q/k norm), so the RMS itself runs
// in f16 and nothing but the gamma marks keeps the gamma path in FP32.
TEST(L2NormToRMSPipeline, U16GammaModelInputConvertStaysFP32) {
    auto in = matmul_output();
    auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::u16, ov::Shape{hidden});
    auto weight_convert = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32);
    auto zp = std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::u16, {}, {127}), ov::element::f32);
    auto shifted = std::make_shared<ov::op::v1::Subtract>(weight_convert, zp);
    auto gamma = std::make_shared<ov::op::v1::Multiply>(shifted, ov::op::v0::Constant::create(ov::element::f32, {}, {0.000855f}));
    auto m = make_model(l2_norm(in.x, gamma), {in.params[0], weight});
    fuse_and_convert_to_f16(m);

    const auto fused = single_rms(m);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->get_input_element_type(0), ov::element::f16);
    // The scaled gamma is computed in FP32 and converted to f16 for the f16 RMS (it fits in f16).
    const auto* gamma_to_rms = fused->get_input_node_ptr(1);
    ASSERT_TRUE(ov::is_type<ov::op::v0::Convert>(gamma_to_rms));
    const auto* scaled_gamma = gamma_to_rms->get_input_node_ptr(0);
    ASSERT_TRUE(ov::is_type<ov::op::v1::Multiply>(scaled_gamma));
    EXPECT_EQ(scaled_gamma->get_input_node_ptr(0), gamma.get());
    EXPECT_EQ(scaled_gamma->get_output_element_type(0), ov::element::f32);
    ASSERT_EQ(weight->get_output_target_inputs(0).size(), 1);
    const auto* convert = weight->get_output_target_inputs(0).begin()->get_node();
    ASSERT_TRUE(ov::is_type<ov::op::v0::Convert>(convert));
    EXPECT_EQ(convert->get_output_element_type(0), ov::element::f32);
    for (const ov::Node* node : std::initializer_list<const ov::Node*>{shifted.get(), gamma.get()}) {
        EXPECT_EQ(node->get_output_element_type(0), ov::element::f32) << node->get_friendly_name();
    }
}

// A norm fused before ConvertPrecision with gamma dequantized from u16: the scaled gamma is marked to stay in FP32
// (no Divide is left for MarkDivWithEps, and a u16 -> f16 conversion of 65535 gives inf).
TEST_F(TransformationTestsF, L2NormToRMS_U16DequantizedGammaKeptFP32) {
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, hidden});
        model = make_model(l2_norm(x, u16_dequantized_gamma()), {x});
    }
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, hidden});
        model_ref = make_model(last_axis_rms(x, u16_dequantized_gamma(), ov::element::f32), {x});
    }
    manager.register_pass<L2NormToRMSBeforeConvertPrecision>(1024);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}
