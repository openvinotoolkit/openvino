// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/l2_norm_to_rms.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/plugin/transformations_pipeline.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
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
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/rms.hpp"
#include "test_utils.h"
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

// gamma * (x / sqrt(...)): the norm with the Multiply inputs swapped, as some exporters emit it.
std::shared_ptr<ov::Node> l2_norm_gamma_first(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& gamma) {
    const auto norm = l2_norm(x, gamma);
    return std::make_shared<v1::Multiply>(gamma, norm->input_value(0));
}

std::shared_ptr<ov::Node> last_axis_rms(const ov::Output<ov::Node>& x,
                                        const ov::Output<ov::Node>& gamma,
                                        ov::element::Type out_type,
                                        float eps = last_axis_eps) {
    auto inv_sqrt_n = v0::Constant::create(gamma.get_element_type(), {}, {1.0 / std::sqrt(static_cast<double>(hidden))});
    // Folded when gamma is a Constant.
    auto scaled_gamma = ov::op::util::make_try_fold<v1::Multiply>(gamma, inv_sqrt_n);
    return std::make_shared<ov::op::internal::RMS>(x, scaled_gamma, eps / static_cast<float>(hidden), out_type);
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

// Without f16 inference precision no FP32 mark is needed, so x^2 may feed other ops too; Power stays for them.
TEST_F(L2NormToRMSTest, LastAxisSharedPower) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        const auto norm = l2_norm(x, gamma);
        const auto power = norm->get_input_node_ptr(0)->get_input_node_ptr(1)->get_input_node_ptr(0)->get_input_node_ptr(0)->get_input_node_shared_ptr(0);
        ASSERT_TRUE(ov::is_type<v1::Power>(power));
        model = std::make_shared<ov::Model>(ov::OutputVector{norm, power}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto power = std::make_shared<v1::Power>(x, v0::Constant::create(ov::element::f32, {}, {2.f}));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{last_axis_rms(x, gamma, ov::element::f32), power}, ov::ParameterVector{x, gamma});
    }
}

TEST_F(L2NormToRMSTest, LastAxisGammaFirst) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm_gamma_first(x, gamma)}, ov::ParameterVector{x, gamma});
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

// Converts from or to an integer type stay: the GPU RMS kernels read and write floating-point types only, and a
// Convert to an integer type truncates.
TEST_F(L2NormToRMSTest, LastAxisIntegerConvertsKept) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto x_f32 = std::make_shared<v0::Convert>(x, ov::element::f32);
        auto out = std::make_shared<v0::Convert>(l2_norm(x_f32, gamma), ov::element::i32);
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto x_f32 = std::make_shared<v0::Convert>(x, ov::element::f32);
        auto out = std::make_shared<v0::Convert>(last_axis_rms(x_f32, gamma, ov::element::f32), ov::element::i32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
    }
}

// A Convert to f8 stays too: not every GPU RMS kernel writes f8 (the reference kernel does not).
TEST_F(L2NormToRMSTest, LastAxisF8ConvertKept) {
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto out = std::make_shared<v0::Convert>(l2_norm(x, gamma), ov::element::f8e4m3);
        model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
    }
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, hidden});
        auto gamma = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{hidden});
        auto out = std::make_shared<v0::Convert>(last_axis_rms(x, gamma, ov::element::f32), ov::element::f8e4m3);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x, gamma});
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

// An f16 model with f32 inference: ConvertPrecision makes the norm f32 later, so gamma / sqrt(N) is folded in f32.
// Folded in f16, the smallest f16 gamma 2^-24 / 8 would be rounded to 0.
TEST_F(TransformationTestsF, L2NormToRMSLastAxisF16ModelF32InferenceGammaScaledInF32) {
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    const float eps = std::ldexp(1.f, -14);  // exact in f16
    std::vector<float> gamma(hidden, 1.5f);
    gamma[0] = std::ldexp(1.f, -24);
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::Shape{1, 16, hidden});
        model = std::make_shared<ov::Model>(ov::OutputVector{l2_norm(x, v0::Constant::create(ov::element::f16, {hidden}, gamma), -1, true, eps)},
                                            ov::ParameterVector{x});
        manager.register_pass<L2NormToRMS>(1024, ov::element::f32);
    }
    {
        std::vector<float> scaled(gamma.size());
        std::transform(gamma.begin(), gamma.end(), scaled.begin(), [](float g) {
            return g / 8.f;  // sqrt(64)
        });
        auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::Shape{1, 16, hidden});
        auto rms = std::make_shared<ov::op::internal::RMS>(x, v0::Constant::create(ov::element::f32, {hidden}, scaled), eps / static_cast<float>(hidden), ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rms}, ov::ParameterVector{x});
    }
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

// MatMul(x, W) {1, 16, width}. With type f16 it is the MatMul after the f32 -> f16 ConvertPrecision of the model
// inputs too, or of an f16 model.
NormInput matmul_output(ov::element::Type type = ov::element::f32, size_t width = hidden) {
    auto x = std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{1, 16, width});
    return {std::make_shared<ov::op::v0::MatMul>(x, ov::op::v0::Constant::create(type, {width, width}, {0.01f})), {x}};
}

// MatMul(norm, W), as the attention after a q/k norm: a projection norm that reaches a model output is kept in FP32.
std::shared_ptr<ov::Node> next_matmul(const ov::Output<ov::Node>& norm) {
    const auto width = static_cast<size_t>(norm.get_partial_shape().rbegin()->get_length());
    return std::make_shared<ov::op::v0::MatMul>(norm, ov::op::v0::Constant::create(norm.get_element_type(), {width, width}, {0.01f}));
}

// Reshape -> Transpose -> Gather of a MatMul output, as a q/k head split.
NormInput head_split(NormInput in) {
    auto heads =
        std::make_shared<ov::op::v1::Reshape>(in.x, ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 16, 1, hidden}), false);
    auto transposed = std::make_shared<ov::op::v1::Transpose>(heads, ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 2, 1, 3}));
    auto head = std::make_shared<ov::op::v8::Gather>(transposed,
                                                     ov::op::v0::Constant::create(ov::element::i64, {}, {0}),
                                                     ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
    return {head, in.params};
}

// VariadicSplit of a MatMul output, as q, k and v of a fused projection.
NormInput variadic_split(NormInput in) {
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(in.x,
                                                             ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                                             ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{8, 8}));
    // The second part: the pattern must bind the matched output, not output 0.
    return {split->output(1), in.params};
}

// A parametrized test case: its name and how it builds its graph.
template <typename Make>
struct Case {
    std::string name;
    Make make;
};

template <typename C>
std::string case_name(const TestParamInfo<C>& info) {
    return info.param.name;
}

using ProjectionCase = Case<std::function<NormInput(NormInput)>>;
using ModelCase = Case<std::function<std::shared_ptr<ov::Model>()>>;
// Builds the model from the norm (decomposed or RMS) of a MatMul output and the parameters it depends on.
using ConsumerCase = Case<std::function<std::shared_ptr<ov::Model>(const ov::Output<ov::Node>&, ov::ParameterVector)>>;

// Projection outputs: a MatMul, possibly behind ops that only move or select elements.
std::vector<ProjectionCase> projections() {
    return {{"MatMul",
             [](NormInput in) {
                 return in;
             }},
            {"HeadSplit", head_split},
            {"Split", variadic_split}};
}

// Builds a norm of x with gamma and eps: decomposed in a test model, the expected RMS in its reference.
using NormFn = std::function<std::shared_ptr<ov::Node>(const ov::Output<ov::Node>& x, const std::shared_ptr<ov::Node>& gamma, float eps)>;
using KeptInFP32Case = Case<std::function<std::shared_ptr<ov::Model>(const NormFn&)>>;

std::shared_ptr<ov::Node> decomposed_norm(const ov::Output<ov::Node>& x, const std::shared_ptr<ov::Node>& gamma, float eps) {
    return l2_norm(x, gamma, -1, true, eps);
}

// The RMS that L2NormToRMS builds and DisableFP16CompForL2NormRMS marks: gamma / sqrt(N) folded
// in f32, marked to stay in FP32.
std::shared_ptr<ov::Node> rms_kept_in_fp32(const ov::Output<ov::Node>& x, const std::shared_ptr<ov::Node>& gamma, float eps) {
    auto rms = last_axis_rms(x, gamma, ov::element::f32, eps);
    ov::disable_conversion(rms, ov::element::f16);
    return rms;
}

// Norms that L2NormToRMS fuses and marks to stay in FP32: not the norm of a projection output that is safe in f16.
std::vector<KeptInFP32Case> kept_in_fp32_early() {
    return {
        // gamma computed at run time (a model input): its values cannot be checked against f16, so even the norm of a
        // projection output stays in FP32
        {"RuntimeGamma",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto gamma = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{hidden});
             in.params.push_back(gamma);
             return make_model(next_matmul(norm(in.x, gamma, last_axis_eps)), in.params);
         }},
        // MatMul + MatMul
        {"ResidualAdd",
         [](const NormFn& norm) {
             auto a = matmul_output();
             auto b = matmul_output();
             return make_model(next_matmul(norm(std::make_shared<ov::op::v1::Add>(a.x, b.x), constant_gamma(), last_axis_eps)), {a.params[0], b.params[0]});
         }},
        // a model input
        {"ModelInput",
         [](const NormFn& norm) {
             auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, hidden});
             return make_model(next_matmul(norm(x, constant_gamma(), last_axis_eps)), {x});
         }},
        // MatMul + constant bias
        {"BiasAdd",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto biased = std::make_shared<ov::op::v1::Add>(in.x, ov::op::v0::Constant::create(ov::element::f32, {hidden}, {0.5f}));
             return make_model(next_matmul(norm(biased, constant_gamma(), last_axis_eps)), in.params);
         }},
        // Exp(MatMul): may overflow f16, MarkExpInReduceOpPath keeps it in FP32
        {"Exp",
         [](const NormFn& norm) {
             auto in = matmul_output();
             return make_model(next_matmul(norm(std::make_shared<ov::op::v0::Exp>(in.x), constant_gamma(), last_axis_eps)), in.params);
         }},
        // MatMul -> Transpose -> Reshape: not the fixed projection layout
        {"OtherLayout",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto transposed =
                 std::make_shared<ov::op::v1::Transpose>(in.x, ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{1, 0, 2}));
             auto view = std::make_shared<ov::op::v1::Reshape>(transposed,
                                                               ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{16, hidden}),
                                                               false);
             return make_model(next_matmul(norm(view, constant_gamma(), last_axis_eps)), in.params);
         }},
        // 40000 fits in f16, but the bound leaves room for the rounding of the scaled gamma
        {"GammaOutOfF16Range",
         [](const NormFn& norm) {
             auto in = matmul_output();
             return make_model(next_matmul(norm(in.x, ov::op::v0::Constant::create(ov::element::f32, {hidden}, {40000.f}), last_axis_eps)), in.params);
         }},
        // a non-zero gamma_i / sqrt(N) below the f16 min normal would lose its precision
        {"TinyGamma",
         [](const NormFn& norm) {
             std::vector<float> gamma(hidden, 1.5f);
             gamma[0] = std::ldexp(1.f, -23);  // / sqrt(64) = 2^-26, 0 in f16
             gamma[1] = 0.f;
             auto in = matmul_output();
             return make_model(next_matmul(norm(in.x, ov::op::v0::Constant::create(ov::element::f32, {hidden}, gamma), last_axis_eps)), in.params);
         }},
        // the output bound of the f16 RMS needs eps >= 0
        {"NegativeEps",
         [](const NormFn& norm) {
             auto in = matmul_output();
             return make_model(next_matmul(norm(in.x, constant_gamma(), -1e-6f)), in.params);
         }},
        // an Add behind a Reshape, which the FP32 mark passes through: it could overflow in f16 (a direct residual Add:
        // L2NormToRMSPipeline.ProjectionNormFeedingResidualKeptInF32)
        {"FeedsAddAfterView",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto view = std::make_shared<ov::op::v1::Reshape>(norm(in.x, constant_gamma(), last_axis_eps),
                                                               ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{16, hidden}),
                                                               false);
             auto biased = std::make_shared<ov::op::v1::Add>(view, ov::op::v0::Constant::create(ov::element::f32, {hidden}, {0.5f}));
             return make_model(biased, in.params);
         }},
        // norm * 2: could overflow in f16
        {"FeedsLargeScale",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto scaled =
                 std::make_shared<ov::op::v1::Multiply>(norm(in.x, constant_gamma(), last_axis_eps), ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
             return make_model(next_matmul(scaled), in.params);
         }},
        // norm * 2^-26: below the f16 min normal, the scale would become 0 in f16
        {"FeedsTinyScale",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto scaled = std::make_shared<ov::op::v1::Multiply>(norm(in.x, constant_gamma(), last_axis_eps),
                                                                  ov::op::v0::Constant::create(ov::element::f32, {}, {std::ldexp(1.f, -26)}));
             return make_model(next_matmul(scaled), in.params);
         }},
        // norm * 2^-14 as a model output: the scale is an f16 normal number, but the product (down to 2^-28 here) can
        // be 0 in f16, while the decomposed norm delivers it in FP32
        {"FeedsScaledOutput",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto scaled = std::make_shared<ov::op::v1::Multiply>(norm(in.x, constant_gamma(), last_axis_eps),
                                                                  ov::op::v0::Constant::create(ov::element::f32, {}, {std::ldexp(1.f, -14)}));
             return make_model(scaled, in.params);
         }},
        // the norm as a model output
        {"FeedsOutput",
         [](const NormFn& norm) {
             auto in = matmul_output();
             return make_model(norm(in.x, constant_gamma(), last_axis_eps), in.params);
         }},
        // a model output behind a Reshape, which the FP32 mark passes through
        {"FeedsOutputAfterView",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto view = std::make_shared<ov::op::v1::Reshape>(norm(in.x, constant_gamma(), last_axis_eps),
                                                               ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{16, hidden}),
                                                               false);
             return make_model(view, in.params);
         }},
        // a next MatMul marked to stay in FP32: it would take the decomposed norm's result in FP32
        {"FeedsMarkedMatMul",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto next = next_matmul(norm(in.x, constant_gamma(), last_axis_eps));
             ov::disable_conversion(next, ov::element::f16);
             return make_model(next, in.params);
         }},
        // integer model input converted to f32, norm converted to an integer output: both Converts stay (see
        // L2NormToRMSTest.LastAxisIntegerConvertsKept)
        {"IntegerConverts",
         [](const NormFn& norm) {
             auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 16, hidden});
             auto x_f32 = std::make_shared<ov::op::v0::Convert>(x, ov::element::f32);
             return make_model(std::make_shared<ov::op::v0::Convert>(norm(x_f32, constant_gamma(), last_axis_eps), ov::element::i32), {x});
         }},
        // A node already marked to stay in FP32 (e.g. by the model's rt_info) keeps its mark. The projection MatMul: x is
        // computed in FP32.
        {"MarkedMatMul",
         [](const NormFn& norm) {
             auto in = matmul_output();
             ov::disable_conversion(in.x.get_node_shared_ptr(), ov::element::f16);
             return make_model(next_matmul(norm(in.x, constant_gamma(), last_axis_eps)), in.params);
         }},
        // a marked Reshape between the MatMul and the norm
        {"MarkedView",
         [](const NormFn& norm) {
             auto in = matmul_output();
             auto view =
                 std::make_shared<ov::op::v1::Reshape>(in.x, ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{1, 16, hidden}), false);
             ov::disable_conversion(view, ov::element::f16);
             return make_model(next_matmul(norm(view, constant_gamma(), last_axis_eps)), in.params);
         }},
    };
}

// Norms that L2NormToRMS leaves decomposed.
std::vector<ModelCase> not_fused_early() {
    return {
        // x^2 is also a model output: it would stay without the FP32 mark, and could overflow in f16
        {"SharedPower",
         [] {
             auto in = matmul_output();
             const auto norm = l2_norm(in.x, constant_gamma());
             const auto power = ov::as_type_ptr<ov::op::v1::Power>(norm->get_input_node_ptr(0)  // Divide
                                                                       ->get_input_node_ptr(1)  // Sqrt
                                                                       ->get_input_node_ptr(0)  // Add
                                                                       ->get_input_node_ptr(0)  // ReduceSum
                                                                       ->get_input_node_shared_ptr(0));
             OPENVINO_ASSERT(power, "l2_norm is expected to square x with Power");
             return std::make_shared<ov::Model>(ov::OutputVector{norm, power}, in.params);
         }},
    };
}

// Ops after a q/k norm that cannot overflow in f16, or that the FP32 mark of the decomposed norm does not reach.
std::vector<ConsumerCase> safe_consumers() {
    return {
        // norm * 0.35, then a MatMul
        {"SmallScale",
         [](const ov::Output<ov::Node>& norm, ov::ParameterVector params) {
             auto scaled = std::make_shared<ov::op::v1::Multiply>(norm, ov::op::v0::Constant::create(ov::element::f32, {}, {0.35f}));
             return make_model(std::make_shared<ov::op::v0::MatMul>(scaled, ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, {0.01f})), params);
         }},
        // norm * 2^-14, the f16 min normal, then a MatMul
        {"MinNormalScale",
         [](const ov::Output<ov::Node>& norm, ov::ParameterVector params) {
             auto scaled = std::make_shared<ov::op::v1::Multiply>(norm, ov::op::v0::Constant::create(ov::element::f32, {}, {std::ldexp(1.f, -14)}));
             return make_model(std::make_shared<ov::op::v0::MatMul>(scaled, ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, {0.01f})), params);
         }},
        // with another projection, then a Transpose
        {"Concat",
         [](const ov::Output<ov::Node>& norm, ov::ParameterVector params) {
             auto other = matmul_output();
             params.push_back(other.params[0]);
             auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{norm, other.x}, 1);
             return make_model(
                 std::make_shared<ov::op::v1::Transpose>(concat, ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 2, 1})),
                 params);
         }},
        // the FP32 mark of the decomposed norm stops at the Gather, so it does not reach the Add
        {"AddAfterGather",
         [](const ov::Output<ov::Node>& norm, ov::ParameterVector params) {
             auto row = std::make_shared<ov::op::v8::Gather>(norm,
                                                             ov::op::v0::Constant::create(ov::element::i64, {}, {0}),
                                                             ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
             return make_model(std::make_shared<ov::op::v1::Add>(row, ov::op::v0::Constant::create(ov::element::f32, {hidden}, {0.5f})), params);
         }},
    };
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

// Also compares constant values and attributes. Runtime info is compared one way only (an extra FP32 mark passes), so
// L2NormToRMSEarlyTest also checks the RMS marks both ways.
class L2NormToRMSValuesTest : public TransformationTestsF {
public:
    L2NormToRMSValuesTest() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }
};

// L2NormToRMS and DisableFP16CompForL2NormRMS; each RMS must carry the FP32 mark exactly when its reference does.
class L2NormToRMSEarlyTest : public L2NormToRMSValuesTest {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<L2NormToRMS>(1024, ov::element::f16);
        manager.register_pass<DisableFP16CompForL2NormRMS>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFatalFailure()) {
            return;
        }
        const auto rms_marks = [](const std::shared_ptr<ov::Model>& m) {
            std::vector<bool> marks;
            for (const auto& node : m->get_ordered_ops()) {
                if (ov::is_type<ov::op::internal::RMS>(node)) {
                    marks.push_back(ov::is_conversion_disabled(node, node->get_output_element_type(0), ov::element::f16));
                }
            }
            return marks;
        };
        EXPECT_EQ(rms_marks(model), rms_marks(model_ref)) << "FP32 marks of the RMS nodes, in topological order";
    }
};

// L2NormToRMS and DisableFP16CompForL2NormRMS followed by KeepDequantizationPrecision and an f32 -> f16 ConvertPrecision, as in the GPU pipeline
// but also converting model inputs and outputs (the fixture checks Result tensor names). The references are after
// ConvertPrecision, so element types show the FP32 marks.
class L2NormToRMSPipeline : public L2NormToRMSValuesTest {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<L2NormToRMS>(1024, ov::element::f16);
        manager.register_pass<DisableFP16CompForL2NormRMS>();
        manager.register_pass<ov::pass::KeepDequantizationPrecision>(ov::element::TypeVector{ov::element::i32, ov::element::u32, ov::element::u16}, true);
        manager.register_pass<ov::pass::ConvertPrecision>(ov::element::f32, ov::element::f16, type_to_fuse_map{}, true, true);
    }
};

class L2NormToRMSEarlyProjection : public L2NormToRMSEarlyTest, public WithParamInterface<ProjectionCase> {};

class L2NormToRMSEarlyKeptInFP32 : public L2NormToRMSEarlyTest, public WithParamInterface<KeptInFP32Case> {};

class L2NormToRMSEarlyNotFused : public L2NormToRMSEarlyTest, public WithParamInterface<ModelCase> {};

class L2NormToRMSEarlySafeConsumer : public L2NormToRMSEarlyTest, public WithParamInterface<ConsumerCase> {};

}  // namespace

// Before ConvertPrecision, the norm of a projection output is fused, without an FP32 mark on the RMS.
TEST_P(L2NormToRMSEarlyProjection, Fused) {
    {
        auto in = GetParam().make(matmul_output());
        model = make_model(next_matmul(l2_norm(in.x, constant_gamma())), in.params);
    }
    {
        auto in = GetParam().make(matmul_output());
        model_ref = make_model(next_matmul(last_axis_rms(in.x, constant_gamma(), ov::element::f32)), in.params);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSEarlyProjection, ValuesIn(projections()), case_name<ProjectionCase>);

// Before ConvertPrecision, any other norm is fused too, and the RMS is marked to stay in FP32.
TEST_P(L2NormToRMSEarlyKeptInFP32, Fused) {
    model = GetParam().make(decomposed_norm);
    model_ref = GetParam().make(rms_kept_in_fp32);
}

INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSEarlyKeptInFP32, ValuesIn(kept_in_fp32_early()), case_name<KeptInFP32Case>);

// A marked node of the norm: the fusion removes it, and the RMS is marked.
TEST_F(L2NormToRMSEarlyTest, MarkedDivideFusedInFP32) {
    {
        auto in = matmul_output();
        auto norm = l2_norm(in.x, constant_gamma());
        ov::disable_conversion(norm->get_input_node_shared_ptr(0), ov::element::f16);
        model = make_model(next_matmul(norm), in.params);
    }
    {
        auto in = matmul_output();
        model_ref = make_model(next_matmul(rms_kept_in_fp32(in.x, constant_gamma(), last_axis_eps)), in.params);
    }
}

// The same, marked only for its own source type: disable_conversion(node, f32, f16).
TEST_F(L2NormToRMSEarlyTest, MarkedDivideFromF32FusedInFP32) {
    {
        auto in = matmul_output();
        auto norm = l2_norm(in.x, constant_gamma());
        ov::disable_conversion(norm->get_input_node_shared_ptr(0), ov::element::f32, ov::element::f16);
        model = make_model(next_matmul(norm), in.params);
    }
    {
        auto in = matmul_output();
        model_ref = make_model(next_matmul(rms_kept_in_fp32(in.x, constant_gamma(), last_axis_eps)), in.params);
    }
}

namespace {
// x / Broadcast(min(max(ReduceL2(x), 1e-12), FLT_MAX)) of f32 x behind an Abs: with f16 inference a fused RMS would
// get eps 0 (1e-12 rounded to f16).
struct MarkedChannelNorm {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Node> input, eps, minimum, divide;
};

MarkedChannelNorm marked_channel_norm_parts() {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
    auto input = std::make_shared<v0::Abs>(x);
    auto norm = std::make_shared<v4::ReduceL2>(input, v0::Constant::create(ov::element::i64, {1}, {1}), true);
    auto eps = v0::Constant::create(ov::element::f32, {}, {1e-12f});
    auto minimum = std::make_shared<v1::Minimum>(std::make_shared<v1::Maximum>(norm, eps),
                                                 v0::Constant::create(ov::element::f32, {}, {std::numeric_limits<float>::max()}));
    auto divide = std::make_shared<v1::Divide>(input, std::make_shared<v3::Broadcast>(minimum, std::make_shared<v3::ShapeOf>(input)));
    return {std::make_shared<ov::Model>(ov::OutputVector{divide}, ov::ParameterVector{x}), input, eps, minimum, divide};
}
}  // namespace

// A channel-axis norm is left decomposed with f16 inference if a node of it, or the producer of one of its inputs, is
// already marked to stay in FP32: ConvertPrecision would keep the chain in FP32 (eps 1e-12), the RMS could not keep
// the mark. The same chain without a mark is fused (ChannelUnmarkedFused).
TEST_F(L2NormToRMSEarlyTest, ChannelMarkedMinimumLeftDecomposed) {
    const auto norm = marked_channel_norm_parts();
    ov::disable_conversion(norm.minimum, ov::element::f16);
    model = norm.model;
}

TEST_F(L2NormToRMSEarlyTest, ChannelMarkedDivideLeftDecomposed) {
    const auto norm = marked_channel_norm_parts();
    ov::disable_conversion(norm.divide, ov::element::f16);
    model = norm.model;
}

TEST_F(L2NormToRMSEarlyTest, ChannelMarkedInputLeftDecomposed) {
    const auto norm = marked_channel_norm_parts();
    ov::disable_conversion(norm.input, ov::element::f16);
    model = norm.model;
}

TEST_F(L2NormToRMSEarlyTest, ChannelMarkedEpsLeftDecomposed) {
    const auto norm = marked_channel_norm_parts();
    ov::disable_conversion(norm.eps, ov::element::f16);
    model = norm.model;
}

// The same chain without a mark: fused (the positive control of the tests above).
TEST_F(L2NormToRMSEarlyTest, ChannelUnmarkedFused) {
    model = marked_channel_norm_parts().model;
    {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, channel_shape(4));
        auto input = std::make_shared<v0::Abs>(x);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{channel_rms(input, fused_gamma(std::nullopt, std::nullopt), 0.0)}, ov::ParameterVector{x});
    }
}

// Before ConvertPrecision, these norms stay decomposed: the L2NormToRMS run after ConvertPrecision fuses them, and
// MarkDivWithEps keeps them in FP32 until then.
TEST_P(L2NormToRMSEarlyNotFused, LeftDecomposed) {
    model = GetParam().make();
}

INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSEarlyNotFused, ValuesIn(not_fused_early()), case_name<ModelCase>);

// The norm is fused when the ops it feeds cannot overflow in f16, or are not kept in FP32 by the decomposed norm.
TEST_P(L2NormToRMSEarlySafeConsumer, Fused) {
    {
        auto in = matmul_output();
        model = GetParam().make(l2_norm(in.x, constant_gamma()), in.params);
    }
    {
        auto in = matmul_output();
        model_ref = GetParam().make(last_axis_rms(in.x, constant_gamma(), ov::element::f32), in.params);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, L2NormToRMSEarlySafeConsumer, ValuesIn(safe_consumers()), case_name<ConsumerCase>);

// A marked trailing Convert is absorbed by the RMS, which DisableFP16CompForL2NormRMS marks instead.
// Marked only for its source type (disable_conversion(node, f32, f16)).
TEST_F(L2NormToRMSEarlyTest, MarkedOutputConvertFusedInFP32) {
    {
        auto in = matmul_output();
        auto convert = std::make_shared<ov::op::v0::Convert>(l2_norm(in.x, constant_gamma()), ov::element::f32);
        ov::disable_conversion(convert, ov::element::f32, ov::element::f16);
        model = make_model(next_matmul(convert), in.params);
    }
    {
        auto in = matmul_output();
        model_ref = make_model(next_matmul(rms_kept_in_fp32(in.x, constant_gamma(), last_axis_eps)), in.params);
    }
}

// Multiply is commutative: the norm is fused also as gamma * (x / sqrt(...)).
TEST_F(L2NormToRMSEarlyTest, GammaFirstFused) {
    {
        auto in = head_split(matmul_output());
        model = make_model(next_matmul(l2_norm_gamma_first(in.x, constant_gamma())), in.params);
    }
    {
        auto in = head_split(matmul_output());
        model_ref = make_model(next_matmul(last_axis_rms(in.x, constant_gamma(), ov::element::f32)), in.params);
    }
}

namespace {

// A width whose square root is irrational: the bound 2^-14 * sqrt(N) is not an f16 value, and gamma / sqrt(N)
// rounded in f16 twice (1 / sqrt(N), then the product) can differ from the product computed in f32 and rounded once.
constexpr size_t wide = 118;

std::shared_ptr<ov::op::v0::Constant> f16_gamma(const std::vector<ov::float16>& gamma) {
    return ov::op::v0::Constant::create(ov::element::f16, {gamma.size()}, gamma);
}

}  // namespace

// An f16 gamma just below the bound: 0x116e / sqrt(118) = 6.1016e-5 is below the f16 min normal 2^-14, so the
// projection norm is marked to stay in FP32.
TEST_F(L2NormToRMSEarlyTest, F16GammaBelowMinNormalFusedInFP32) {
    std::vector<ov::float16> gamma(wide, ov::float16(1.5f));
    gamma[0] = ov::float16::from_bits(0x116e);
    {
        auto in = matmul_output(ov::element::f16, wide);
        model = make_model(next_matmul(l2_norm(in.x, f16_gamma(gamma))), in.params);
    }
    {
        const auto inv_sqrt_n = static_cast<float>(1.0 / std::sqrt(static_cast<double>(wide)));
        std::vector<ov::float16> scaled;
        scaled.reserve(gamma.size());
        for (const auto g : gamma) {
            scaled.emplace_back(static_cast<float>(g) * inv_sqrt_n);
        }
        auto in = matmul_output(ov::element::f16, wide);
        const auto eps = static_cast<float>(ov::float16(last_axis_eps)) / static_cast<float>(wide);
        auto rms = std::make_shared<ov::op::internal::RMS>(in.x, f16_gamma(scaled), eps, ov::element::f16);
        ov::disable_conversion(rms, ov::element::f16);
        model_ref = make_model(next_matmul(rms), in.params);
    }
}

// gamma / sqrt(N) of an f16 gamma is computed in f32 and rounded once: 1 + 2^-10 gives 0.092163 (0.092102 if 1/sqrt(118)
// were rounded first), 0x116f gives the f16 min normal, and a zero entry stays 0.
TEST_F(L2NormToRMSEarlyTest, F16GammaScaledInF32Fused) {
    std::vector<ov::float16> gamma(wide, ov::float16(1.0009765625f));
    gamma[0] = ov::float16::from_bits(0x116f);
    gamma[2] = ov::float16(0.f);
    const auto inv_sqrt_n = static_cast<float>(1.0 / std::sqrt(static_cast<double>(wide)));
    std::vector<ov::float16> scaled;
    scaled.reserve(gamma.size());
    for (const auto g : gamma) {
        scaled.emplace_back(static_cast<float>(g) * inv_sqrt_n);
    }
    ASSERT_EQ(scaled[0], ov::float16(std::ldexp(1.f, -14)));
    ASSERT_NE(scaled[1].to_bits(), ov::float16(static_cast<float>(gamma[1]) * static_cast<float>(ov::float16(inv_sqrt_n))).to_bits());
    {
        auto in = matmul_output(ov::element::f16, wide);
        model = make_model(next_matmul(l2_norm(in.x, f16_gamma(gamma))), in.params);
    }
    {
        auto in = matmul_output(ov::element::f16, wide);
        const auto eps = static_cast<float>(ov::float16(last_axis_eps)) / static_cast<float>(wide);
        model_ref = make_model(next_matmul(std::make_shared<ov::op::internal::RMS>(in.x, f16_gamma(scaled), eps, ov::element::f16)), in.params);
    }
    // The model comparison takes f16 constants within 1e-3 as equal, so it does not tell 0.092163 from 0.092102: compare
    // the stored gamma bit by bit.
    manager.register_pass<ov::pass::InjectionPass>([expected = f16_gamma(scaled)](const std::shared_ptr<ov::Model>& transformed) {
        const auto rms = transformed->get_result()->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
        EXPECT_TRUE(ov::op::util::constants_are_equal(ov::as_type_ptr<ov::op::v0::Constant>(rms->get_input_node_shared_ptr(1)), expected));
    });
}

// A q/k norm runs in f16 after ConvertPrecision. Its gamma, dequantized from a u16 Constant, is folded in FP32 before
// the conversion, so 65535 does not become inf.
TEST_F(L2NormToRMSPipeline, DequantizedConstantGammaNormRunsInF16) {
    {
        auto in = head_split(matmul_output());
        model = make_model(next_matmul(l2_norm(in.x, u16_dequantized_gamma())), in.params);
    }
    {
        std::vector<float> gamma(hidden, (40000.f - 127.f) * 0.000855f);
        gamma[0] = (65535.f - 127.f) * 0.000855f;
        auto in = head_split(matmul_output(ov::element::f16));
        model_ref = make_model(next_matmul(f16_rms(in.x, gamma)), in.params);
    }
}

// A projection norm that feeds a residual Add is marked: ConvertPrecision keeps the RMS and the Add in FP32, so the sum
// cannot overflow f16.
TEST_F(L2NormToRMSPipeline, ProjectionNormFeedingResidualKeptInF32) {
    {
        auto projected = matmul_output();
        auto other = matmul_output();
        auto residual = std::make_shared<ov::op::v1::Add>(l2_norm(projected.x, constant_gamma()), other.x);
        auto next = std::make_shared<ov::op::v0::MatMul>(residual, ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, {0.01f}));
        model = make_model(next, {projected.params[0], other.params[0]});
    }
    {
        auto projected = matmul_output(ov::element::f16);
        auto other = matmul_output(ov::element::f16);
        auto norm = last_axis_rms(std::make_shared<ov::op::v0::Convert>(projected.x, ov::element::f32), constant_gamma(), ov::element::f32);
        auto residual = std::make_shared<ov::op::v1::Add>(norm, std::make_shared<ov::op::v0::Convert>(other.x, ov::element::f32));
        auto next = std::make_shared<ov::op::v0::MatMul>(std::make_shared<ov::op::v0::Convert>(residual, ov::element::f16),
                                                         ov::op::v0::Constant::create(ov::element::f16, {hidden, hidden}, {0.01f}));
        model_ref = make_model(next, {projected.params[0], other.params[0]});
    }
}

// A norm of a residual stream is marked: ConvertPrecision keeps the RMS and the residual Add feeding it in FP32, as
// MarkDivWithEps does for the decomposed norm.
TEST_F(L2NormToRMSPipeline, ResidualFedNormKeptInF32) {
    {
        auto a = matmul_output();
        auto b = matmul_output();
        auto norm = l2_norm(std::make_shared<ov::op::v1::Add>(a.x, b.x), constant_gamma());
        auto next = std::make_shared<ov::op::v0::MatMul>(norm, ov::op::v0::Constant::create(ov::element::f32, {hidden, hidden}, {0.01f}));
        model = make_model(next, {a.params[0], b.params[0]});
    }
    {
        auto a = matmul_output(ov::element::f16);
        auto b = matmul_output(ov::element::f16);
        auto residual = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v0::Convert>(a.x, ov::element::f32),
                                                          std::make_shared<ov::op::v0::Convert>(b.x, ov::element::f32));
        auto norm = last_axis_rms(residual, constant_gamma(), ov::element::f32);
        auto next = std::make_shared<ov::op::v0::MatMul>(std::make_shared<ov::op::v0::Convert>(norm, ov::element::f16),
                                                         ov::op::v0::Constant::create(ov::element::f16, {hidden, hidden}, {0.01f}));
        model_ref = make_model(next, {a.params[0], b.params[0]});
    }
}

namespace {
// Transpose -> last-axis L2 norm (eps 1e-3, above the f16 min normal) -> inverse Transpose.
std::shared_ptr<ov::Model> transposed_norm_model() {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, hidden, 2, 2});
    auto to_last = std::make_shared<v1::Transpose>(x, v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 2, 3, 1}));
    auto norm = l2_norm(to_last, constant_gamma(), -1, true, 1e-3f);
    auto back = std::make_shared<v1::Transpose>(norm, v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 3, 1, 2}));
    return make_model(back, {x});
}
}  // namespace

// The early fusion runs after FoldRMSTransposes, which rebuilds an RMS without its FP32 mark: a norm between a
// Transpose and its inverse stays a last-axis RMS in FP32.
TEST(L2NormToRMSGpuPipeline, TransposedNormKeptInFP32) {
    // Built in a function, so that only the model holds its nodes: a node kept alive here would stay a consumer of the
    // Transpose after the fusion, and FoldRMSTransposes takes only a Transpose with a single consumer.
    const auto model = transposed_norm_model();

    auto& engine = tests::get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto config = tests::get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(ov::element::f16));
    config.set_user_property(ov::hint::activations_scale_factor(-1.f));
    config.finalize(context.get(), model.get());
    TransformationsPipeline(config, context).apply(model);

    std::vector<std::shared_ptr<ov::op::internal::RMS>> rms;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto r = ov::as_type_ptr<ov::op::internal::RMS>(node)) {
            rms.push_back(r);
        }
    }
    ASSERT_EQ(rms.size(), 1u);
    EXPECT_EQ(rms[0]->get_axis(), -1);
    EXPECT_EQ(rms[0]->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(rms[0]->get_input_element_type(1), ov::element::f32);
}

namespace {
// L2 norm (eps 1e-3) of a + b + r, where r is a ReduceMean RMS norm of c, which RMSFusion fuses.
std::shared_ptr<ov::Model> mixed_rms_model() {
    ov::ParameterVector params;
    for (size_t i = 0; i < 3; ++i) {
        params.push_back(std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, hidden}));
    }
    const auto& c = params[2];
    auto square = std::make_shared<v1::Power>(c, v0::Constant::create(ov::element::f32, {}, {2.f}));
    auto mean = std::make_shared<v1::ReduceMean>(square, v0::Constant::create(ov::element::i64, {1}, {-1}), true);
    auto root = std::make_shared<v0::Sqrt>(std::make_shared<v1::Add>(mean, v0::Constant::create(ov::element::f32, {}, {1e-3f})));
    auto r = std::make_shared<v1::Multiply>(std::make_shared<v1::Divide>(c, root), v0::Constant::create(ov::element::f32, {hidden}, {0.5f}));
    auto residual = std::make_shared<v1::Add>(std::make_shared<v1::Add>(params[0], params[1]), r);
    return make_model(l2_norm(residual, constant_gamma(), -1, true, 1e-3f), params);
}
}  // namespace

// The early fusion runs after DisableFP16CompForGemma3RMSPattern (RMS(a + b + RMS(c))): otherwise the fused L2 norm
// would complete that pattern and keep the RMSFusion RMS of c in FP32. It stays f16; the L2 norm RMS is FP32.
TEST(L2NormToRMSGpuPipeline, MixedRMSOrigins) {
    const auto model = mixed_rms_model();

    auto& engine = tests::get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto config = tests::get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(ov::element::f16));
    config.set_user_property(ov::hint::activations_scale_factor(-1.f));
    config.finalize(context.get(), model.get());
    TransformationsPipeline(config, context).apply(model);

    // The L2 norm RMS normalizes the residual Add, possibly behind a Convert; the RMSFusion RMS normalizes c.
    std::shared_ptr<ov::Node> l2_rms;
    std::shared_ptr<ov::Node> fused_rms;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::internal::RMS>(node)) {
            continue;
        }
        auto data = node->get_input_node_shared_ptr(0);
        if (ov::is_type<v0::Convert>(data)) {
            data = data->get_input_node_shared_ptr(0);
        }
        (ov::is_type<v1::Add>(data) ? l2_rms : fused_rms) = node;
    }
    ASSERT_NE(l2_rms, nullptr);
    ASSERT_NE(fused_rms, nullptr);
    EXPECT_EQ(fused_rms->get_input_element_type(1), ov::element::f16);
    EXPECT_EQ(fused_rms->get_output_element_type(0), ov::element::f16);
    EXPECT_EQ(l2_rms->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(l2_rms->get_input_element_type(1), ov::element::f32);
}

namespace {
// Last-axis L2 norm of a residual stream a + b, with gamma = Convert(u16 model input) * scale (a weight shared as a
// model input, dequantized without a zero point).
std::shared_ptr<ov::Model> runtime_gamma_norm_model() {
    auto a = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, hidden});
    auto b = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, hidden});
    auto q = std::make_shared<v0::Parameter>(ov::element::u16, ov::Shape{hidden});
    auto gamma = std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32), v0::Constant::create(ov::element::f32, {}, {0.000855f}));
    return make_model(l2_norm(std::make_shared<v1::Add>(a, b), gamma), {a, b, q});
}
}  // namespace

// A norm with a gamma computed at run time from a u16 model input is fused and stays in FP32. (The Convert of the u16
// input becomes f16 as without the fusion: the mark does not propagate through a Convert of a non-constant input.)
TEST(L2NormToRMSGpuPipeline, RuntimeU16GammaNormKeptInFP32) {
    const auto model = runtime_gamma_norm_model();

    auto& engine = tests::get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto config = tests::get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(ov::element::f16));
    config.set_user_property(ov::hint::activations_scale_factor(-1.f));
    config.finalize(context.get(), model.get());
    TransformationsPipeline(config, context).apply(model);

    std::vector<std::shared_ptr<ov::Node>> rms;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::RMS>(node)) {
            rms.push_back(node);
        }
    }
    ASSERT_EQ(rms.size(), 1u);
    EXPECT_EQ(rms[0]->get_input_element_type(0), ov::element::f32);
    EXPECT_EQ(rms[0]->get_input_element_type(1), ov::element::f32);
    EXPECT_EQ(rms[0]->get_output_element_type(0), ov::element::f32);
}

namespace {
// A channel-axis L2 norm of a model input [* per-channel gamma], compiled through the GPU TransformationsPipeline.
struct ChannelPipelineCase {
    std::string name;
    ChannelL2Norm norm;
    bool weighted;
    ov::element::Type infer_precision;
    std::string expected;  // what the pipeline gives on master (late L2NormToRMS), see describe_rms
    ov::element::Type model_type = ov::element::f32;
};

std::ostream& operator<<(std::ostream& os, const ChannelPipelineCase& c) {
    return os << c.name;
}

// "rms=<count> in=<data>,<gamma> out=<type>" of the RMS nodes after the pipeline ("rms=0" when not fused).
std::string describe_rms(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::shared_ptr<ov::Node>> rms;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::RMS>(node)) {
            rms.push_back(node);
        }
    }
    std::ostringstream out;
    out << "rms=" << rms.size();
    if (rms.size() == 1) {
        out << " in=" << rms[0]->get_input_element_type(0) << "," << rms[0]->get_input_element_type(1) << " out=" << rms[0]->get_output_element_type(0);
    }
    return out.str();
}

std::shared_ptr<ov::Model> channel_pipeline_model(const ChannelPipelineCase& c) {
    auto x = std::make_shared<v0::Parameter>(c.model_type, channel_shape(4));
    ov::Output<ov::Node> norm = l2_norm_channel(x, c.norm);
    if (c.weighted) {
        norm = std::make_shared<v1::Multiply>(norm, v0::Constant::create(c.model_type, per_channel_shape(4), gamma_values(c.model_type)));
    }
    return make_model(norm.get_node_shared_ptr(), {x});
}

ChannelL2Norm channel_norm(Floor floor,
                           double eps,
                           Inverse inverse = Inverse::Divide,
                           double clip = static_cast<double>(std::numeric_limits<float>::max())) {
    ChannelL2Norm cfg;
    cfg.floor = floor;
    cfg.eps = eps;
    cfg.inverse = inverse;
    cfg.clip = clip;
    return cfg;
}

class L2NormToRMSGpuPipelineChannel : public testing::TestWithParam<ChannelPipelineCase> {};
}  // namespace

// Channel-axis norms (torch F.normalize(x, dim=1) and its ONNX export forms) through the GPU pipeline: fused or not,
// and in which precision, as when L2NormToRMS ran after ConvertPrecision.
TEST_P(L2NormToRMSGpuPipelineChannel, AsOnMaster) {
    const auto& c = GetParam();
    const auto model = channel_pipeline_model(c);

    auto& engine = tests::get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto config = tests::get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(c.infer_precision));
    config.set_user_property(ov::hint::activations_scale_factor(-1.f));
    config.finalize(context.get(), model.get());
    TransformationsPipeline(config, context).apply(model);

    EXPECT_EQ(describe_rms(model), c.expected);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         L2NormToRMSGpuPipelineChannel,
                         testing::Values(
                             // ONNX Clip(min = eps) exports Minimum(max, Maximum(eps, x))
                             ChannelPipelineCase{"MaxMin", channel_norm(Floor::MaxMin, 1e-12), false, ov::element::f16, "rms=1 in=f16,f16 out=f16"},
                             ChannelPipelineCase{"MaxMinWeighted", channel_norm(Floor::MaxMin, 1e-12), true, ov::element::f16, "rms=1 in=f16,f16 out=f16"},
                             ChannelPipelineCase{"MaxMinPower", channel_norm(Floor::MaxMin, 1e-12, Inverse::Power), false, ov::element::f16, "rms=1 in=f16,f16 out=f16"},
                             ChannelPipelineCase{"Max", channel_norm(Floor::Max, 1e-12), false, ov::element::f16, "rms=0"},
                             ChannelPipelineCase{"MaxPower", channel_norm(Floor::Max, 1e-12, Inverse::Power), false, ov::element::f16, "rms=0"},
                             ChannelPipelineCase{"MaxZeroEps", channel_norm(Floor::Max, 0.0), false, ov::element::f16, "rms=0"},
                             ChannelPipelineCase{"Clamp", channel_norm(Floor::Clamp, 1e-12), false, ov::element::f16, "rms=1 in=f16,f16 out=f16"},
                             ChannelPipelineCase{"ClampWeighted", channel_norm(Floor::Clamp, 1e-12), true, ov::element::f16, "rms=1 in=f16,f16 out=f16"},
                             ChannelPipelineCase{"MaxMinF32", channel_norm(Floor::MaxMin, 1e-12), false, ov::element::f32, "rms=0"},
                             ChannelPipelineCase{"MaxZeroEpsF32", channel_norm(Floor::Max, 0.0), false, ov::element::f32, "rms=1 in=f32,f32 out=f32"},
                             // eps 1e-8 is not negligible in f16 as such, but the f32 Constant rounds to 0 in f16
                             ChannelPipelineCase{"MaxMinEps1e8", channel_norm(Floor::MaxMin, 1e-8), false, ov::element::f16, "rms=1 in=f16,f16 out=f16"},
                             // clip 65500 is below the f16 max as such, but the f32 Constant rounds to 65504 in f16
                             ChannelPipelineCase{"MaxMinClip65500", channel_norm(Floor::MaxMin, 1e-12, Inverse::Divide, 65500.0), false, ov::element::f16, "rms=1 in=f16,f16 out=f16"},
                             // an f16 model: nothing is converted, so an FP32 mark does not keep the norm in f32
                             ChannelPipelineCase{"NativeF16MaxMin", channel_norm(Floor::MaxMin, 1e-12, Inverse::Divide, 65504.0), false, ov::element::f16, "rms=1 in=f16,f16 out=f16", ov::element::f16},
                             ChannelPipelineCase{"NativeF16MaxZeroEps", channel_norm(Floor::Max, 0.0, Inverse::Divide, 65504.0), false, ov::element::f16, "rms=1 in=f16,f16 out=f16", ov::element::f16}),
                         [](const testing::TestParamInfo<ChannelPipelineCase>& info) {
                             return info.param.name;
                         });

// With f32 inference there is no conversion to f16: a last-axis norm (here with a gamma computed at run time) is fused
// before ConvertPrecision as it was after it, and stays f32.
TEST(L2NormToRMSGpuPipeline, LastAxisNormF32Inference) {
    const auto model = runtime_gamma_norm_model();

    auto& engine = tests::get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto config = tests::get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(ov::element::f32));
    config.finalize(context.get(), model.get());
    TransformationsPipeline(config, context).apply(model);

    EXPECT_EQ(describe_rms(model), "rms=1 in=f32,f32 out=f32");
}
