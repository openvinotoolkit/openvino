// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/ops.hpp"
#include "partitioning/partitioning.hpp"
#include "partitioning/patterns/dcoff.hpp"

namespace {

using ov::npuw::patterns::ClosureRemap;
using ov::npuw::patterns::DCOFFParams;

std::shared_ptr<ov::op::v0::Parameter> make_param(const ov::element::Type& type) {
    return std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{16});
}

ov::npuw::Function make_function(const ov::ParameterVector& params, std::size_t param_offset) {
    ov::npuw::Function f;
    f._model = std::make_shared<ov::Model>(ov::OutputVector{params.front()}, params);
    f._param_offset = param_offset;
    return f;
}

ov::npuw::weights::LazyTensor make_lazy() {
    return ov::npuw::weights::LazyTensor(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.f}));
}

}  // namespace

TEST(NpuwDcoffRemap, BuildsRemapForClosureOnlyAsymmetricChain) {
    auto rt = make_param(ov::element::f32);
    auto w = make_param(ov::element::u4);
    auto z = make_param(ov::element::u4);
    auto s = make_param(ov::element::f16);
    auto f = make_function({rt, w, z, s}, 1);

    DCOFFParams p;
    p.zerops_asymm[w] = z;
    p.scales[s] = w;

    ClosureRemap m;
    ASSERT_NO_THROW(m = ov::npuw::patterns::build_remap(f, p));
    EXPECT_EQ(m.closure_remap, (std::vector<std::size_t>{0}));
    EXPECT_EQ(m.zerop_remap.at(0), 1u);
    EXPECT_EQ(m.scale_remap.at(0), 2u);
}

TEST(NpuwDcoffRemap, RejectsScaledWeightBelowParamOffset) {
    auto w = make_param(ov::element::u4);
    auto s = make_param(ov::element::f16);
    auto f = make_function({w, s}, 1);

    DCOFFParams p;
    p.scales[s] = w;

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::patterns::build_remap(f, p), ov::Exception, "pindex >= 0");
}

TEST(NpuwDcoffRemap, RejectsAsymmetricZeroPointBelowParamOffset) {
    auto z = make_param(ov::element::u4);
    auto w = make_param(ov::element::u4);
    auto s = make_param(ov::element::f16);
    auto f = make_function({z, w, s}, 1);

    DCOFFParams p;
    p.zerops_asymm[w] = z;
    p.scales[s] = w;

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::patterns::build_remap(f, p), ov::Exception, "pindex >= 0");
}

// Two chains whose +1/-1 cardinality errors cancel out in the aggregate size checks of build_remap():
//   chain 1: closure weight W1, runtime zero point Z1
//   chain 2: runtime weight W2, closure zero point Z2
TEST(NpuwDcoffRemap, RejectsCompensatingCrossBoundaryChains) {
    auto z1 = make_param(ov::element::u4);
    auto w2 = make_param(ov::element::u4);
    auto w1 = make_param(ov::element::u4);
    auto z2 = make_param(ov::element::u4);
    auto s1 = make_param(ov::element::f16);
    auto s2 = make_param(ov::element::f16);
    auto f = make_function({z1, w2, w1, z2, s1, s2}, 2);

    DCOFFParams p;
    p.zerops_asymm[w1] = z1;
    p.zerops_asymm[w2] = z2;
    p.scales[s1] = w1;
    p.scales[s2] = w2;

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::patterns::build_remap(f, p), ov::Exception, "pindex >= 0");
}

// A runtime scale is never visited by the closure scan, and the aggregate size checks still add up.
TEST(NpuwDcoffRemap, RejectsRuntimeScaleOfClosureWeight) {
    auto s = make_param(ov::element::f16);
    auto w = make_param(ov::element::u4);
    auto f = make_function({s, w}, 1);

    DCOFFParams p;
    p.scales[s] = w;

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::patterns::build_remap(f, p), ov::Exception, "pindex >= 0");
}

TEST(NpuwDcoffRemap, RejectsRuntimeScaleOfAsymmetricClosureWeight) {
    auto s = make_param(ov::element::f16);
    auto w = make_param(ov::element::u4);
    auto z = make_param(ov::element::u4);
    auto f = make_function({s, w, z}, 1);

    DCOFFParams p;
    p.zerops_asymm[w] = z;
    p.scales[s] = w;

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::patterns::build_remap(f, p), ov::Exception, "pindex >= 0");
}

TEST(NpuwDcoffRemap, ApplyRemapRejectsZeroPointIndexOutsideClosure) {
    ov::npuw::Subgraph fcall;
    fcall._closure.resize(1);
    fcall._lazy_closure.push_back(make_lazy());

    ClosureRemap m;
    m.closure_remap = {0};
    m.zerop_remap[0] = 5;
    m.zero_points.resize(1);

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::patterns::apply_remap(fcall, m), ov::Exception, "Assertion");
}

TEST(NpuwDcoffRemap, ApplyRemapRejectsScaleIndexOutsideClosure) {
    ov::npuw::Subgraph fcall;
    fcall._closure.resize(1);
    fcall._lazy_closure.push_back(make_lazy());

    ClosureRemap m;
    m.closure_remap = {0};
    m.scale_remap[0] = 5;
    m.zero_points.resize(1);

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::patterns::apply_remap(fcall, m), ov::Exception, "Assertion");
}

TEST(NpuwDcoffRemap, ApplyRemapAcceptsIndicesInsideClosure) {
    ov::npuw::Subgraph fcall;
    fcall._closure.resize(2);
    fcall._lazy_closure.push_back(make_lazy());
    fcall._lazy_closure.push_back(make_lazy());

    ClosureRemap m;
    m.closure_remap = {0};
    m.zerop_remap[0] = 1;
    m.zero_points.resize(2);

    ASSERT_NO_THROW(ov::npuw::patterns::apply_remap(fcall, m));
    EXPECT_EQ(fcall._closure.size(), 1u);
    EXPECT_EQ(fcall._lazy_closure.size(), 1u);
    ASSERT_EQ(fcall._zerops.size(), 1u);
    EXPECT_TRUE(fcall._zerops[0]);
}
