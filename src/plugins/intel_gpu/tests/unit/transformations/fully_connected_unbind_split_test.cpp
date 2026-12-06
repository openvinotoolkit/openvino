// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fully_connected_unbind_split.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"

namespace ov {
namespace test {
namespace intel_gpu {

using ov::intel_gpu::op::FullyConnected;
using ov::intel_gpu::op::FullyConnectedCompressed;
using ov::intel_gpu::op::Placeholder;

namespace {

// One canonical unbind block: [256, 64] -> FC -> [256, 1152] -> Reshape [256, 3, 4, 96], P = 3 parts of [256, 4, 96].
constexpr size_t kRows = 256;
constexpr size_t kK = 64;
constexpr size_t kParts = 3;
constexpr size_t kPartSize = 384;
constexpr size_t kN = kParts * kPartSize;

const ov::Shape kInputShape{kRows, kK};
const ov::Shape kWeightShape{kN, kK};
const ov::Shape kReshapeShape{kRows, kParts, 4, 96};
const ov::Shape kPartShape{kRows, 4, 96};

std::shared_ptr<ov::op::v0::Parameter> make_input() {
    return std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kInputShape);
}

std::vector<float> float_values(size_t size, float base = 0.25f, float step = 0.001f) {
    std::vector<float> data(size);
    // The period is prime and never divides a part size, so each part slice is a different sequence: with 64 the
    // slices of any 384- or 256-channel part were byte-identical and CONST_VALUES could not catch a wrong offset.
    for (size_t i = 0; i < size; ++i) {
        data[i] = base + step * static_cast<float>(static_cast<int64_t>(i % 127) - 63);
    }
    return data;
}

std::vector<int8_t> i8_values(size_t size) {
    std::vector<int8_t> data(size);
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<int8_t>(static_cast<int64_t>(i % 83) - 41);
    }
    return data;
}

std::vector<uint8_t> u8_values(size_t size) {
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<uint8_t>(i % 13);
    }
    return data;
}

std::shared_ptr<ov::Node> make_weight(const ov::element::Type& type) {
    if (type == ov::element::i8) {
        return ov::op::v0::Constant::create(type, kWeightShape, i8_values(ov::shape_size(kWeightShape)));
    }
    return ov::op::v0::Constant::create(type, kWeightShape, float_values(ov::shape_size(kWeightShape)));
}

std::shared_ptr<ov::Node> make_bias() {
    return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN}, float_values(kN));
}

std::shared_ptr<ov::Node> make_add_bias() {
    return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, kN}, float_values(kN));
}

// The i8 weight with a per-channel scale FC that most of the tests below start from.
std::shared_ptr<FullyConnectedCompressed> make_canonical_fc(const std::shared_ptr<ov::op::v0::Parameter>& input) {
    return std::make_shared<FullyConnectedCompressed>(input,
                                                      make_weight(ov::element::i8),
                                                      std::make_shared<Placeholder>(),
                                                      ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
}

template <typename T>
std::shared_ptr<ov::Node> slice_values(const std::vector<T>& data,
                                       const ov::element::Type& type,
                                       const ov::Shape& shape,
                                       size_t axis,
                                       size_t start,
                                       size_t stop) {
    auto block_shape = shape;
    block_shape[axis] = stop - start;
    size_t inner = 1;
    for (size_t dim = axis + 1; dim < shape.size(); ++dim) {
        inner *= shape[dim];
    }
    size_t outer = 1;
    for (size_t dim = 0; dim < axis; ++dim) {
        outer *= shape[dim];
    }
    std::vector<T> block;
    block.reserve(ov::shape_size(block_shape));
    for (size_t o = 0; o < outer; ++o) {
        const size_t offset = (o * shape[axis] + start) * inner;
        block.insert(block.end(), data.begin() + offset, data.begin() + offset + (stop - start) * inner);
    }
    return ov::op::v0::Constant::create(type, block_shape, block);
}

template <typename T>
std::shared_ptr<ov::Node> part_block(const std::vector<T>& data, const ov::element::Type& type, const ov::Shape& shape, size_t axis, size_t part) {
    const size_t per_part = shape[axis] / kParts;
    return slice_values(data, type, shape, axis, part * per_part, (part + 1) * per_part);
}

std::shared_ptr<ov::op::v0::Constant> i64_pattern(const ov::Shape& shape) {
    std::vector<int64_t> pattern(shape.begin(), shape.end());
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{shape.size()}, pattern);
}

std::shared_ptr<ov::op::v1::Reshape> reshape_to(const ov::Output<ov::Node>& data, const ov::Shape& shape) {
    return std::make_shared<ov::op::v1::Reshape>(data, i64_pattern(shape), false);
}

std::shared_ptr<ov::op::v0::Result> gather_result(const ov::Output<ov::Node>& data, int64_t index, int64_t axis) {
    auto index_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {index});
    auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    return std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v8::Gather>(data, index_const, axis_const));
}

// A Gather index given with rank 1 or 2 instead of the usual scalar: the canonical op keeps (or gains) a dim.
std::shared_ptr<ov::op::v0::Result> gather_result_index_rank(const ov::Output<ov::Node>& data, int64_t index, int64_t axis, size_t index_rank) {
    const auto index_shape = index_rank == 1 ? ov::Shape{1} : ov::Shape{1, 1};
    auto index_const = ov::op::v0::Constant::create(ov::element::i64, index_shape, {index});
    auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    return std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v8::Gather>(data, index_const, axis_const));
}

ov::ResultVector unbind_results(const ov::Output<ov::Node>& data, const ov::Shape& reshape_shape, int64_t axis, const std::vector<int64_t>& order) {
    auto reshape = reshape_to(data, reshape_shape);
    ov::ResultVector results;
    for (const auto index : order) {
        results.push_back(gather_result(reshape, index, axis));
    }
    return results;
}

const std::vector<int64_t> kIdentityOrder{0, 1, 2};

// The expected graph for a split of the canonical compressed FC: one part FC per part, reshaped to the part shape that
// the block's Gather produces.
ov::ResultVector canonical_part_results(const std::shared_ptr<ov::op::v0::Parameter>& input, const ov::Shape& part_shape) {
    const auto weights = i8_values(ov::shape_size(kWeightShape));
    const auto scales = float_values(kN);
    ov::ResultVector results;
    for (size_t p = 0; p < kParts; ++p) {
        auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                             part_block(weights, ov::element::i8, kWeightShape, 0, p),
                                                             std::make_shared<Placeholder>(),
                                                             part_block(scales, ov::element::f32, ov::Shape{kN, 1}, 0, p));
        results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, part_shape)));
    }
    return results;
}

std::shared_ptr<ov::Model> make_unbind_model(const ov::Output<ov::Node>& fc_output, const std::shared_ptr<ov::op::v0::Parameter>& input) {
    return std::make_shared<ov::Model>(unbind_results(fc_output, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
}

enum class BiasForm { None, FcInput, AddFirst, AddSecond };

struct FcForm {
    bool compressed = true;
    ov::element::Type weight_type = ov::element::i8;
    size_t scale_groups = 1;  // compressed only
    bool scale_transposed = true;
    size_t zp_groups = 0;  // 0 => no zero point
    bool zp_transposed = true;
    BiasForm bias = BiasForm::None;
};

ov::Shape scale_param_shape(const FcForm& form) {
    return form.scale_transposed ? ov::Shape{kN, form.scale_groups} : ov::Shape{form.scale_groups, kN};
}

ov::Shape zp_param_shape(const FcForm& form) {
    return form.zp_transposed ? ov::Shape{kN, form.zp_groups} : ov::Shape{form.zp_groups, kN};
}

size_t param_axis(bool transposed) {
    return transposed ? 0 : 1;
}

std::shared_ptr<FullyConnected> make_fc(const FcForm& form,
                                        const ov::Output<ov::Node>& input,
                                        const ov::Output<ov::Node>& weight,
                                        const ov::Output<ov::Node>& bias,
                                        const ov::Output<ov::Node>& scale,
                                        const ov::Output<ov::Node>& zp) {
    if (!form.compressed) {
        return std::make_shared<FullyConnected>(input, weight, bias);
    }
    if (form.zp_groups == 0) {
        return std::make_shared<FullyConnectedCompressed>(input,
                                                          weight,
                                                          bias,
                                                          scale,
                                                          ov::element::dynamic,
                                                          /*transpose_b=*/true,
                                                          form.scale_transposed,
                                                          /*transpose_b_zp=*/true);
    }
    return std::make_shared<FullyConnectedCompressed>(input,
                                                      weight,
                                                      bias,
                                                      scale,
                                                      zp,
                                                      ov::element::dynamic,
                                                      /*transpose_b=*/true,
                                                      form.scale_transposed,
                                                      form.zp_transposed);
}

std::shared_ptr<ov::Model> getModel(const FcForm& form) {
    auto input = make_input();
    auto bias = form.bias == BiasForm::FcInput ? make_bias() : std::make_shared<Placeholder>();
    ov::Output<ov::Node> scale;
    ov::Output<ov::Node> zp;
    if (form.compressed) {
        const auto s_shape = scale_param_shape(form);
        scale = ov::op::v0::Constant::create(ov::element::f32, s_shape, float_values(ov::shape_size(s_shape)));
        if (form.zp_groups != 0) {
            const auto z_shape = zp_param_shape(form);
            zp = ov::op::v0::Constant::create(ov::element::u8, z_shape, u8_values(ov::shape_size(z_shape)));
        }
    }
    auto fc = make_fc(form, input, make_weight(form.weight_type), bias, scale, zp);
    ov::Output<ov::Node> output = fc;
    if (form.bias == BiasForm::AddFirst) {
        output = std::make_shared<ov::op::v1::Add>(make_add_bias(), output);
    } else if (form.bias == BiasForm::AddSecond) {
        output = std::make_shared<ov::op::v1::Add>(output, make_add_bias());
    }
    return make_unbind_model(output, input);
}

std::shared_ptr<ov::Model> getModelRef(const FcForm& form) {
    auto input = make_input();
    const auto i8_weights = i8_values(ov::shape_size(kWeightShape));
    const auto f32_weights = float_values(ov::shape_size(kWeightShape));
    ov::ResultVector results;
    for (size_t p = 0; p < kParts; ++p) {
        std::shared_ptr<ov::Node> weight = form.weight_type == ov::element::i8 ? part_block(i8_weights, ov::element::i8, kWeightShape, 0, p)
                                                                               : part_block(f32_weights, form.weight_type, kWeightShape, 0, p);
        auto bias = form.bias == BiasForm::FcInput ? part_block(float_values(kN), ov::element::f32, ov::Shape{kN}, 0, p)
                                                   : std::shared_ptr<ov::Node>(std::make_shared<Placeholder>());
        ov::Output<ov::Node> scale;
        ov::Output<ov::Node> zp;
        if (form.compressed) {
            scale = part_block(float_values(ov::shape_size(scale_param_shape(form))),
                               ov::element::f32,
                               scale_param_shape(form),
                               param_axis(form.scale_transposed),
                               p);
            if (form.zp_groups != 0) {
                zp = part_block(u8_values(ov::shape_size(zp_param_shape(form))), ov::element::u8, zp_param_shape(form), param_axis(form.zp_transposed), p);
            }
        }
        std::shared_ptr<ov::Node> fc = make_fc(form, input, weight, bias, scale, zp);
        ov::Output<ov::Node> output = fc;
        if (form.bias == BiasForm::AddFirst) {
            output = std::make_shared<ov::op::v1::Add>(part_block(float_values(kN), ov::element::f32, ov::Shape{1, kN}, 1, p), output);
        } else if (form.bias == BiasForm::AddSecond) {
            output = std::make_shared<ov::op::v1::Add>(output, part_block(float_values(kN), ov::element::f32, ov::Shape{1, kN}, 1, p));
        }
        results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(output, kPartShape)));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

std::string form_name(const FcForm& form) {
    std::ostringstream ss;
    ss << (form.compressed ? "compressed_" : "plain_") << form.weight_type;
    if (form.compressed) {
        ss << "_scale" << form.scale_groups << (form.scale_transposed ? "t" : "n") << "_zp" << form.zp_groups << (form.zp_transposed ? "t" : "n");
    }
    switch (form.bias) {
    case BiasForm::None:
        ss << "_nobias";
        break;
    case BiasForm::FcInput:
        ss << "_fcbias";
        break;
    case BiasForm::AddFirst:
        ss << "_addbiasfirst";
        break;
    case BiasForm::AddSecond:
        ss << "_addbiassecond";
        break;
    }
    return ss.str();
}

}  // namespace

// ATTRIBUTES, CONST_VALUES and CONSUMERS_COUNT: the pass clones nodes, rewrites part data and shares parameters.
class UnbindSplitFixture : public TransformationTestsF {
public:
    UnbindSplitFixture() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_gpu::FullyConnectedUnbindSplit>();
    }

    // The pass runs in TearDown(), after the test body: nodes kept here (e.g. dead readers) outlive the body until then.
    ov::NodeVector retained_nodes;
};

class FullyConnectedUnbindSplitTests : public UnbindSplitFixture {};

class FullyConnectedUnbindSplitFormTests : public UnbindSplitFixture, public testing::WithParamInterface<FcForm> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FcForm>& info) {
        return form_name(info.param);
    }

protected:
    void SetUp() override {
        UnbindSplitFixture::SetUp();
        model = getModel(GetParam());
        model_ref = getModelRef(GetParam());
    }
};

INSTANTIATE_TEST_SUITE_P(FullyConnectedUnbindSplit,
                         FullyConnectedUnbindSplitFormTests,
                         ::testing::Values(FcForm{true, ov::element::i8, 1, true, 0, true, BiasForm::AddSecond},
                                           FcForm{true, ov::element::i8, 1, true, 1, true, BiasForm::None},
                                           FcForm{true, ov::element::i8, 2, true, 2, true, BiasForm::FcInput},
                                           FcForm{true, ov::element::i8, 2, false, 2, false, BiasForm::AddFirst},
                                           FcForm{true, ov::element::i8, 1, true, 2, false, BiasForm::None},
                                           FcForm{false, ov::element::bf16, 1, true, 0, true, BiasForm::FcInput},
                                           FcForm{false, ov::element::f32, 1, true, 0, true, BiasForm::AddSecond},
                                           FcForm{false, ov::element::bf16, 1, true, 0, true, BiasForm::None}),
                         FullyConnectedUnbindSplitFormTests::getTestCaseName);

TEST_P(FullyConnectedUnbindSplitFormTests, SplitsIntoOneFullyConnectedPerPart) {}

// The real KN form: weight [K, N], scale and zp [groups, N], all cut along their last axis. The transpose_b = false
// form without a zero point is a subset of this one, so it has no test of its own.
TEST_F(FullyConnectedUnbindSplitTests, SplitsKnLayoutWeight) {
    constexpr size_t rows = 512;
    constexpr size_t k = 64;
    constexpr size_t part_size = 256;  // = 4 * 64, the trailing dims of the reshape
    constexpr size_t n = kParts * part_size;
    constexpr size_t groups = 1;
    const ov::Shape weight_shape{k, n};      // [K, N] because transpose_b = false
    const ov::Shape scale_shape{groups, n};  // [groups, N] because transpose_b_scale = false
    const ov::Shape zp_shape{groups, n};     // [groups, N] because transpose_b_zp = false
    const ov::Shape reshape_shape{rows, kParts, 4, 64};
    const ov::Shape part_shape{rows, 4, 64};
    const auto weights = i8_values(k * n);
    const auto scales = float_values(n);
    const auto zps = u8_values(n);

    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, k});
        auto weight = ov::op::v0::Constant::create(ov::element::i8, weight_shape, weights);
        auto scale = ov::op::v0::Constant::create(ov::element::f32, scale_shape, scales);
        auto zp = ov::op::v0::Constant::create(ov::element::u8, zp_shape, zps);
        auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                             weight,
                                                             std::make_shared<Placeholder>(),
                                                             scale,
                                                             zp,
                                                             ov::element::dynamic,
                                                             /*transpose_b=*/false,
                                                             /*transpose_b_scale=*/false,
                                                             /*transpose_b_zp=*/false);
        model = std::make_shared<ov::Model>(unbind_results(fc, reshape_shape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, k});
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto weight = slice_values(weights, ov::element::i8, weight_shape, 1, p * part_size, (p + 1) * part_size);
            auto scale = slice_values(scales, ov::element::f32, scale_shape, 1, p * part_size, (p + 1) * part_size);
            auto zp = slice_values(zps, ov::element::u8, zp_shape, 1, p * part_size, (p + 1) * part_size);
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 weight,
                                                                 std::make_shared<Placeholder>(),
                                                                 scale,
                                                                 zp,
                                                                 ov::element::dynamic,
                                                                 /*transpose_b=*/false,
                                                                 /*transpose_b_scale=*/false,
                                                                 /*transpose_b_zp=*/false);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, part_shape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// A [1]-shaped index is still a single part: the Gather output keeps that dim, and the new Reshape reproduces it.
TEST_F(FullyConnectedUnbindSplitTests, SplitsRankOneIndex) {
    {
        auto input = make_input();
        auto reshape = reshape_to(make_canonical_fc(input), kReshapeShape);
        ov::ResultVector results;
        for (const int64_t index : kIdentityOrder) {
            results.push_back(gather_result_index_rank(reshape, index, 1, 1));
        }
        model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        model_ref = std::make_shared<ov::Model>(canonical_part_results(input, ov::Shape{kRows, 1, 4, 96}), ov::ParameterVector{input});
    }
}

// A [1, 1]-shaped index makes the canonical Gather gain a dim that a part Reshape cannot reproduce, so one such reader
// makes the block predicate decline.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitGatherWithARankTwoSingletonIndex) {
    auto input = make_input();
    auto reshape = reshape_to(make_canonical_fc(input), kReshapeShape);
    ov::ResultVector results{gather_result(reshape, 0, 1), gather_result_index_rank(reshape, 1, 1, 2), gather_result(reshape, 2, 1)};
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// Gathers created as 2, 0, 1: part p must still be the p-th block of the weight.
TEST_F(FullyConnectedUnbindSplitTests, SplitsWithPermutedGatherOrder) {
    const std::vector<int64_t> order{2, 0, 1};
    {
        auto input = make_input();
        auto fc = make_canonical_fc(input);
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, order), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        const auto weights = i8_values(ov::shape_size(kWeightShape));
        const auto scales = float_values(kN);
        ov::ResultVector results;
        for (auto index : order) {
            const auto part = static_cast<size_t>(index);
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, kWeightShape, 0, part),
                                                                 std::make_shared<Placeholder>(),
                                                                 part_block(scales, ov::element::f32, ov::Shape{kN, 1}, 0, part));
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// The dims before the split axis only group rows -- the flat index of a Reshape element is row * N + n -- so a
// Reshape that regroups them into [128, 2, P, R] is still a contiguous block of N per part.
TEST_F(FullyConnectedUnbindSplitTests, SplitsWhenTheSplitAxisFollowsAGroupedRowDim) {
    {
        auto input = make_input();
        model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), ov::Shape{128, 2, kParts, kPartSize}, 2, kIdentityOrder),
                                            ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        model_ref = std::make_shared<ov::Model>(canonical_part_results(input, ov::Shape{128, 2, kPartSize}), ov::ParameterVector{input});
    }
}

// A rank-3 FC output [2, 128, N] whose rows are regrouped into one dim: the split axis sits before the last source dim
// and the parts are still contiguous blocks of N.
TEST_F(FullyConnectedUnbindSplitTests, SplitsWhenTheSplitAxisPrecedesTheLastSourceDim) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 128, kK});
        model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), ov::Shape{kRows, kParts, kPartSize}, 1, kIdentityOrder),
                                            ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 128, kK});
        model_ref = std::make_shared<ov::Model>(canonical_part_results(input, ov::Shape{kRows, kPartSize}), ov::ParameterVector{input});
    }
}

// Rank-3 activation [B, S, N] -> Reshape [B, S, P, H, D] -> Gather(axis = 2).
TEST_F(FullyConnectedUnbindSplitTests, SplitsRank3Activation) {
    constexpr size_t batch = 4;
    constexpr size_t seq = 256;
    const ov::Shape input_shape{batch, seq, kK};
    const ov::Shape reshape_shape{batch, seq, kParts, 4, 96};
    const ov::Shape part_shape{batch, seq, 4, 96};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
        auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                             make_weight(ov::element::i8),
                                                             std::make_shared<Placeholder>(),
                                                             ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
        model = std::make_shared<ov::Model>(unbind_results(fc, reshape_shape, 2, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, input_shape);
        model_ref = std::make_shared<ov::Model>(canonical_part_results(input, part_shape), ov::ParameterVector{input});
    }
}

// f16 activation with an f32 FC output: `added` is counted in the activation precision, which is what makes it pay.
TEST_F(FullyConnectedUnbindSplitTests, SplitsWhenTheActivationElementSizeMakesItProfitable) {
    constexpr size_t k = 768;
    const ov::Shape input_shape{kRows, k};
    const ov::Shape weight_shape{kN, k};
    const auto weights = float_values(ov::shape_size(weight_shape));
    const auto biases = float_values(kN);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, input_shape);
        auto weight = ov::op::v0::Constant::create(ov::element::f16, weight_shape, weights);
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN}, biases);
        auto fc = std::make_shared<FullyConnected>(input, weight, bias, ov::element::f32, /*transpose_b=*/true);
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, input_shape);
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnected>(input,
                                                       part_block(weights, ov::element::f16, weight_shape, 0, p),
                                                       part_block(biases, ov::element::f32, ov::Shape{kN}, 0, p),
                                                       ov::element::f32,
                                                       /*transpose_b=*/true);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// Convert(Constant) weight: the blocks come from the f16 Constant and each part is re-wrapped in its own Convert.
TEST_F(FullyConnectedUnbindSplitTests, SplitsConvertOfConstantWeightPerPart) {
    const auto weights = float_values(ov::shape_size(kWeightShape));
    const auto biases = float_values(kN);
    {
        auto input = make_input();
        auto weight_constant = ov::op::v0::Constant::create(ov::element::f16, kWeightShape, weights);
        auto weight = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::bf16);
        auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto weight_constant = part_block(weights, ov::element::f16, kWeightShape, 0, p);
            auto weight = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::bf16);
            auto bias = part_block(biases, ov::element::f32, ov::Shape{kN}, 0, p);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(std::make_shared<FullyConnected>(input, weight, bias), kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// A scalar scale/zp is reused by every part; only CONSUMERS_COUNT can tell that from P equal scalars.
TEST_F(FullyConnectedUnbindSplitTests, ReusesScalarScaleAndZeroPointForEveryPart) {
    {
        auto input = make_input();
        auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.25f});
        auto zp = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{1}, {7});
        auto fc = std::make_shared<FullyConnectedCompressed>(input, make_weight(ov::element::i8), std::make_shared<Placeholder>(), scale, zp);
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.25f});
        auto zp = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{1}, {7});
        const auto weights = i8_values(ov::shape_size(kWeightShape));
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, kWeightShape, 0, p),
                                                                 std::make_shared<Placeholder>(),
                                                                 scale,
                                                                 zp);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// The same rule for a scalar bias the FC carries itself.
TEST_F(FullyConnectedUnbindSplitTests, ReusesScalarFcBiasForEveryPart) {
    const auto weights = i8_values(ov::shape_size(kWeightShape));
    const auto scales = float_values(kN);
    {
        auto input = make_input();
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.5f});
        auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                             make_weight(ov::element::i8),
                                                             bias,
                                                             ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.5f});
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, kWeightShape, 0, p),
                                                                 bias,
                                                                 part_block(scales, ov::element::f32, ov::Shape{kN, 1}, 0, p));
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// The same rule for a bias applied by a separate Add.
TEST_F(FullyConnectedUnbindSplitTests, ReusesScalarAddBiasForEveryPart) {
    const auto weights = i8_values(ov::shape_size(kWeightShape));
    const auto scales = float_values(kN);
    {
        auto input = make_input();
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.5f});
        auto fc = make_canonical_fc(input);
        auto add = std::make_shared<ov::op::v1::Add>(fc, bias);
        model = std::make_shared<ov::Model>(unbind_results(add, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {0.5f});
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, kWeightShape, 0, p),
                                                                 std::make_shared<Placeholder>(),
                                                                 part_block(scales, ov::element::f32, ov::Shape{kN, 1}, 0, p));
            auto add = std::make_shared<ov::op::v1::Add>(fc, bias);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(add, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// The precision/decompression markers are not copyable, so the pass re-applies them; RUNTIME_KEYS pins them.
TEST_F(FullyConnectedUnbindSplitTests, KeepsFoldingAndDecompressionMarkers) {
    const auto weights = float_values(ov::shape_size(kWeightShape));
    const auto biases = float_values(kN);
    {
        auto input = make_input();
        auto weight_constant = ov::op::v0::Constant::create(ov::element::f16, kWeightShape, weights);
        ov::pass::disable_constant_folding(weight_constant);
        ov::enable_keep_const_precision(weight_constant);
        auto weight = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::bf16);
        ov::pass::disable_constant_folding(weight);
        ov::mark_as_decompression(weight);
        auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto weight_constant = part_block(weights, ov::element::f16, kWeightShape, 0, p);
            ov::pass::disable_constant_folding(weight_constant);
            ov::enable_keep_const_precision(weight_constant);
            auto weight = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::bf16);
            ov::pass::disable_constant_folding(weight);
            ov::mark_as_decompression(weight);
            auto bias = part_block(biases, ov::element::f32, ov::Shape{kN}, 0, p);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(std::make_shared<FullyConnected>(input, weight, bias), kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// Every weight Constant is tagged at load, so a tagged weight still splits; cache mode is gated on registration.
TEST_F(FullyConnectedUnbindSplitTests, SplitsWeightTaggedForWeightlessCache) {
    const auto weights = float_values(ov::shape_size(kWeightShape));
    const auto biases = float_values(kN);
    {
        auto input = make_input();
        auto weight = ov::op::v0::Constant::create(ov::element::bf16, kWeightShape, weights);
        weight->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] = ov::WeightlessCacheAttribute(1, 7, ov::element::f16);
        auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnected>(input,
                                                       part_block(weights, ov::element::bf16, kWeightShape, 0, p),
                                                       part_block(biases, ov::element::f32, ov::Shape{kN}, 0, p));
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// A second *live* reader of the weight Constant would keep the full weight alive next to the P slices, so the block
// is left alone.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitSharedWeightConstant) {
    auto input = make_input();
    auto weight_constant = ov::op::v0::Constant::create(ov::element::f16, kWeightShape, float_values(ov::shape_size(kWeightShape)));
    auto weight = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::bf16);
    auto weight_f32 = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::f32);
    auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
    auto results = unbind_results(fc, kReshapeShape, 1, kIdentityOrder);
    results.push_back(std::make_shared<ov::op::v0::Result>(weight_f32));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// A reader of the weight Constant that nothing reads costs nothing, and real graphs keep them: the block still splits.
// The fixture retains the dead Convert through TearDown(), where the pass runs, which is what makes it show up as a reader.
TEST_F(FullyConnectedUnbindSplitTests, SplitsDeadReaderOfTheWeightConstant) {
    const auto weights = float_values(ov::shape_size(kWeightShape));
    auto weight_constant = ov::op::v0::Constant::create(ov::element::f16, kWeightShape, weights);
    auto dead_reader = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::f32);
    retained_nodes.push_back(dead_reader);
    {
        auto input = make_input();
        auto weight = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::bf16);
        auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        const auto biases = float_values(kN);
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto part_constant = part_block(weights, ov::element::f16, kWeightShape, 0, p);
            auto weight = std::make_shared<ov::op::v0::Convert>(part_constant, ov::element::bf16);
            auto bias = part_block(biases, ov::element::f32, ov::Shape{kN}, 0, p);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(std::make_shared<FullyConnected>(input, weight, bias), kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// A Result reads the weight Constant directly, which is a live reader even though the Result itself has no reader:
// the full weight stays in the graph next to the P slices, so the block is left alone.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitResultReaderOfTheWeightConstant) {
    auto input = make_input();
    auto weight_constant = ov::op::v0::Constant::create(ov::element::i8, kWeightShape, i8_values(ov::shape_size(kWeightShape)));
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         weight_constant,
                                                         std::make_shared<Placeholder>(),
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
    auto results = unbind_results(fc, kReshapeShape, 1, kIdentityOrder);
    results.push_back(std::make_shared<ov::op::v0::Result>(weight_constant));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// The dead reader hangs off the Convert around the weight here, not off the Constant: it is still dead, so the block
// splits. The fixture retains the dead Convert through TearDown(), where the pass runs, which is what makes it show up
// as a reader.
TEST_F(FullyConnectedUnbindSplitTests, SplitsDeadReaderOfTheWeightConvert) {
    const auto weights = float_values(ov::shape_size(kWeightShape));
    auto weight_constant = ov::op::v0::Constant::create(ov::element::f16, kWeightShape, weights);
    auto weight = std::make_shared<ov::op::v0::Convert>(weight_constant, ov::element::bf16);
    auto dead_reader = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32);
    retained_nodes.push_back(dead_reader);
    {
        auto input = make_input();
        auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        const auto biases = float_values(kN);
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto part_constant = part_block(weights, ov::element::f16, kWeightShape, 0, p);
            auto part_weight = std::make_shared<ov::op::v0::Convert>(part_constant, ov::element::bf16);
            auto bias = part_block(biases, ov::element::f32, ov::Shape{kN}, 0, p);
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(std::make_shared<FullyConnected>(input, part_weight, bias), kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// The FC's own bias goes through the same form check as its zero point: a bias of unknown shape cannot be sliced per
// part, so the block is left alone even though the rest of it is the canonical form.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitBiasOfUnknownShape) {
    auto input = make_input();
    auto bias = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         make_weight(ov::element::i8),
                                                         bias,
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input, bias});
}

// The fixture registers the pass in SetUp(); registering it once more here means TearDown's run_passes() applies it
// twice, so the comparison pins that a second application adds nothing. FcForm{} is the canonical form.
TEST_F(FullyConnectedUnbindSplitTests, SplitsOnceWhenAppliedTwice) {
    auto input = make_input();
    model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    manager.register_pass<ov::intel_gpu::FullyConnectedUnbindSplit>();
    model_ref = getModelRef(FcForm{});
}

// Slice cannot constant-fold a non-byte element type, so the blocks cannot be produced. The u4 Constant is created
// by the (type, shape) ctor, which zero-fills it, so the comparator reads zeros, not uninitialised bytes.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitSubByteWeights) {
    constexpr size_t rows = 1024;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, kK});
    auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u4, kWeightShape);
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         weight,
                                                         std::make_shared<Placeholder>(),
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
    model = std::make_shared<ov::Model>(unbind_results(fc, ov::Shape{rows, kParts, 4, 96}, 1, kIdentityOrder), ov::ParameterVector{input});
}

// rows == N, so the [N, 1] Add constant is a per-row bias, not a per-channel one.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitBiasOnTheWrongAxis) {
    constexpr size_t rows = kN;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, kK});
    auto fc = make_canonical_fc(input);
    auto add = std::make_shared<ov::op::v1::Add>(fc, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
    model = std::make_shared<ov::Model>(unbind_results(add, ov::Shape{rows, kParts, 4, 96}, 1, kIdentityOrder), ov::ParameterVector{input});
}

// A second consumer of the full [rows, N] activation keeps the original FC live.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitFcOutputWithSecondConsumer) {
    constexpr size_t rows = 1024;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, kK});
    auto fc = make_canonical_fc(input);
    auto results = unbind_results(fc, ov::Shape{rows, kParts, 4, 96}, 1, kIdentityOrder);
    results.push_back(std::make_shared<ov::op::v0::Result>(fc));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// FC fan-out behind a bias Add: the Add's own consumers_count(1) cannot see it, the FC predicate must.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitFcFanoutBehindABiasAdd) {
    auto input = make_input();
    auto fc = make_canonical_fc(input);
    auto add = std::make_shared<ov::op::v1::Add>(fc, make_add_bias());
    auto results = unbind_results(add, kReshapeShape, 1, kIdentityOrder);
    results.push_back(std::make_shared<ov::op::v0::Result>(fc));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// Mirror case: the Add's post-bias output has a second consumer, so the Add predicate must decline.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitBiasAddOutputWithSecondConsumer) {
    auto input = make_input();
    auto fc = make_canonical_fc(input);
    auto add = std::make_shared<ov::op::v1::Add>(fc, make_add_bias());
    auto results = unbind_results(add, kReshapeShape, 1, kIdentityOrder);
    results.push_back(std::make_shared<ov::op::v0::Result>(add));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// Gather indices {0, 2}: part 1 is never extracted, so only parts 0 and 2 are materialised and the wide FC dies
// with its last Gather. Each callback owns one Gather, so no coverage set is required.
TEST_F(FullyConnectedUnbindSplitTests, SplitsOnlyTheGatheredParts) {
    {
        auto input = make_input();
        model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 1, {0, 2}), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        const auto weights = i8_values(ov::shape_size(kWeightShape));
        ov::ResultVector results;
        for (const size_t p : {size_t{0}, size_t{2}}) {
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, kWeightShape, 0, p),
                                                                 std::make_shared<Placeholder>(),
                                                                 part_block(float_values(kN), ov::element::f32, ov::Shape{kN, 1}, 0, p));
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// A veto from the user callback covers the whole block: vetoing part 1 keeps the wide FC alive for parts 0 and 2 too.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitWhenTheCallbackVetoesOneReader) {
    auto input = make_input();
    model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    manager.get_pass_config()->set_callback<ov::intel_gpu::FullyConnectedUnbindSplit>([](const std::shared_ptr<const ov::Node>& node) {
        const auto index = ov::as_type_ptr<const ov::op::v0::Constant>(node->input_value(1).get_node_shared_ptr());
        return index && index->cast_vector<int64_t>()[0] == 1;
    });
}

// A negative index is a legal Gather index and means the last part: -1 here is part 2, so the block still splits.
TEST_F(FullyConnectedUnbindSplitTests, SplitsNegativeIndex) {
    {
        auto input = make_input();
        model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 1, {0, 1, -1}), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        model_ref = std::make_shared<ov::Model>(canonical_part_results(input, kPartShape), ov::ParameterVector{input});
    }
}

// The same for the axis: -3 of a rank-4 Reshape is axis 1.
TEST_F(FullyConnectedUnbindSplitTests, SplitsNegativeAxis) {
    {
        auto input = make_input();
        model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, -3, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        model_ref = std::make_shared<ov::Model>(canonical_part_results(input, kPartShape), ov::ParameterVector{input});
    }
}

// -2 and 1 are the same part once normalised, so this is a repeat and the block declines.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitIndexRepeatedInAnotherSign) {
    auto input = make_input();
    model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 1, {1, -2}), ov::ParameterVector{input});
}

// The index of a part has to be in [-P, P); this model builds fine, so the bound is this pass's own rule.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitIndexOutsideOfTheSplitAxis) {
    auto input = make_input();
    model =
        std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 1, {0, static_cast<int64_t>(kParts)}), ov::ParameterVector{input});
}

// A u4 zero point cannot be sliced into blocks either, so the block declines.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitSubByteZeroPoint) {
    auto input = make_input();
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         make_weight(ov::element::i8),
                                                         std::make_shared<Placeholder>(),
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)),
                                                         std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{kN, 1}));
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
}

// Two readers of the same part would build the same block twice, so the block declines instead of duplicating a
// weight slice.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitRepeatedIndex) {
    auto input = make_input();
    model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 1, {0, 1, 1}), ov::ParameterVector{input});
}

// One reader picks on another axis: the block is inconsistent, and splitting the three axis-1 readers would leave the
// wide FC, its weight and the full activation alive for this one.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitMixedGatherAxes) {
    auto input = make_input();
    auto reshape = reshape_to(make_canonical_fc(input), kReshapeShape);
    ov::ResultVector results;
    for (const int64_t index : kIdentityOrder) {
        results.push_back(gather_result(reshape, index, 1));
    }
    results.push_back(gather_result(reshape, 0, 2));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// A non-Gather reader of the Reshape (here a Result on the full activation) keeps the wide FC alive.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitExtraReshapeConsumer) {
    auto input = make_input();
    auto reshape = reshape_to(make_canonical_fc(input), kReshapeShape);
    ov::ResultVector results;
    for (const int64_t index : kIdentityOrder) {
        auto index_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {index});
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v8::Gather>(reshape, index_const, axis_const)));
    }
    results.push_back(std::make_shared<ov::op::v0::Result>(reshape));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// A dynamic FC input is the horizontal fusion case, not this one's: the rows must be static.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitDynamicFcInput) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kK});
    auto fc = make_canonical_fc(input);
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
}

// A weight Convert with a second consumer would keep the wide post-Convert tensor live.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitSharedWeightConvert) {
    auto input = make_input();
    auto weight =
        std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::f16, kWeightShape, float_values(ov::shape_size(kWeightShape))),
                                              ov::element::bf16);
    auto weight_square = std::make_shared<ov::op::v1::Multiply>(weight, weight);
    auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
    auto results = unbind_results(fc, kReshapeShape, 1, kIdentityOrder);
    results.push_back(std::make_shared<ov::op::v0::Result>(weight_square));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// Convert(Parameter) is not a compile-time weight, so no block can be folded.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitConvertOfParameterWeight) {
    auto input = make_input();
    auto weight_parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, kWeightShape);
    auto weight = std::make_shared<ov::op::v0::Convert>(weight_parameter, ov::element::f32);
    auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input, weight_parameter});
}

// A weight that is not a Constant cannot be cut into blocks at compile time.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitParameterWeight) {
    auto input = make_input();
    auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, kWeightShape);
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         weight,
                                                         std::make_shared<Placeholder>(),
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input, weight});
}

// A scale whose middle part is only known at runtime: parts 0 and 2 would fold on their own, but the wide FC would
// then stay alive for part 1, so the whole block is left alone.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitPartiallyFoldableScale) {
    auto input = make_input();
    const ov::Shape part_shape{kPartSize, 1};
    auto scale_part = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, part_shape);
    auto scale = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ov::op::v0::Constant::create(ov::element::f32, part_shape, float_values(kPartSize)),
                                                                       scale_part,
                                                                       ov::op::v0::Constant::create(ov::element::f32, part_shape, float_values(kPartSize))},
                                                      0);
    auto fc = std::make_shared<FullyConnectedCompressed>(input, make_weight(ov::element::i8), std::make_shared<Placeholder>(), scale);
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input, scale_part});
}

// Extra a_* inputs are copied unchanged, so an FC carrying them declines. The pattern excludes the 6..8 input forms,
// but the op only offers a constructor for the 8-input one, so the 6- and 7-input forms stay untested.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitFcWithExtraInputs) {
    auto input = make_input();
    auto placeholder = [] {
        return std::make_shared<Placeholder>();
    };
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         make_weight(ov::element::i8),
                                                         placeholder(),
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)),
                                                         placeholder(),
                                                         placeholder(),
                                                         placeholder(),
                                                         placeholder());
    ASSERT_EQ(fc->inputs().size(), 8u);
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
}

// The part geometry is a block predicate, so each of these builds the same graph and declines on one rule only.
// {rows, P, dim before the tail, tail} -> R = dim * tail, N = P * R.
struct PartGeometry {
    size_t rows;
    size_t parts;
    size_t part_rows;
    size_t part_cols;
    const char* name;
};

class FullyConnectedUnbindSplitGeometryTests : public UnbindSplitFixture, public testing::WithParamInterface<PartGeometry> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<PartGeometry>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        UnbindSplitFixture::SetUp();
        const auto& geometry = GetParam();
        const size_t part_size = geometry.part_rows * geometry.part_cols;
        const size_t n = geometry.parts * part_size;
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{static_cast<int64_t>(geometry.rows), static_cast<int64_t>(kK)});
        auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                             ov::op::v0::Constant::create(ov::element::i8, ov::Shape{n, kK}, i8_values(n * kK)),
                                                             std::make_shared<Placeholder>(),
                                                             ov::op::v0::Constant::create(ov::element::f32, ov::Shape{n, 1}, float_values(n)));
        std::vector<int64_t> order(geometry.parts);
        std::iota(order.begin(), order.end(), 0);
        const ov::Shape reshape_shape{geometry.rows, geometry.parts, geometry.part_rows, geometry.part_cols};
        model = std::make_shared<ov::Model>(unbind_results(fc, reshape_shape, 1, order), ov::ParameterVector{input});
    }
};

TEST_P(FullyConnectedUnbindSplitGeometryTests, DoesNotSplitUnsupportedPartGeometry) {}

INSTANTIATE_TEST_SUITE_P(FullyConnectedUnbindSplit,
                         FullyConnectedUnbindSplitGeometryTests,
                         ::testing::Values(
                             // R = 4 * 16 = 64 < 128; rows keeps the traffic gate met.
                             PartGeometry{2048, 3, 4, 16, "part_size_below_the_floor"},
                             // R = 8 * 17 = 136: above the floor, but 136 % 16 = 8.
                             PartGeometry{1024, 3, 8, 17, "part_size_not_a_multiple_of_16"},
                             // P = 9 is above the 2..8 limit, with R = 128 and the traffic gate met.
                             PartGeometry{256, 9, 2, 64, "more_parts_than_supported"},
                             // P = 1 is a reshape, not a split, with R = 4 * 96 = 384.
                             PartGeometry{1024, 1, 4, 96, "single_part"}),
                         FullyConnectedUnbindSplitGeometryTests::getTestCaseName);

// Large K: the re-read activation (33 MB) outweighs the 9.4 MB the rewrite saves.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitWhenTheTrafficGuardSaysNo) {
    constexpr size_t rows = 1024;
    constexpr size_t k = 4096;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, k});
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         ov::op::v0::Constant::create(ov::element::i8, ov::Shape{kN, k}, i8_values(kN * k)),
                                                         std::make_shared<Placeholder>(),
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, float_values(kN)));
    model = std::make_shared<ov::Model>(unbind_results(fc, ov::Shape{rows, kParts, 4, 96}, 1, kIdentityOrder), ov::ParameterVector{input});
}

// Above `added` but below 2 * added (N = 768 < (P - 1) * K = 1024), so only the 2x margin declines.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitWhenTheMarginIsNotMet) {
    constexpr size_t rows = 512;
    constexpr size_t k = 1024;
    constexpr size_t part_size = 384;
    constexpr size_t n = 2 * part_size;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, k});
    auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{n, k}, float_values(n * k));
    auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{n}, float_values(n));
    auto fc = std::make_shared<FullyConnected>(input, weight, bias);
    model = std::make_shared<ov::Model>(unbind_results(fc, ov::Shape{rows, 2, 4, 96}, 1, {0, 1}), ov::ParameterVector{input});
}

// saved = 576 KB is below the 1 MB floor although the 2x margin holds.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitBelowTheAbsoluteTrafficFloor) {
    constexpr size_t rows = 64;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{rows, kK});
    auto weight = ov::op::v0::Constant::create(ov::element::f32, kWeightShape, float_values(ov::shape_size(kWeightShape)));
    auto fc = std::make_shared<FullyConnected>(input, weight, make_bias());
    model = std::make_shared<ov::Model>(unbind_results(fc, ov::Shape{rows, kParts, 4, 96}, 1, kIdentityOrder), ov::ParameterVector{input});
}

// A scale claimed as transposed whose leading extent is not N: these params are not shape-inferred against N.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitScaleWithTheWrongExtent) {
    const auto doubled = float_values(2 * kN);
    auto input = make_input();
    auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                         make_weight(ov::element::i8),
                                                         std::make_shared<Placeholder>(),
                                                         ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2 * kN, 1}, doubled));
    model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
}

// The dims from the split axis on have to multiply to N: here they are 3 * 192 = 576, not N = 1152.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitWhenThePartsDoNotCoverN) {
    constexpr size_t batch = 4;
    constexpr size_t seq = 256;
    constexpr size_t block = 2;  // a row-grouping dim: [B, S, block, P, D], D = 192
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{batch, seq, kK});
    auto fc = make_canonical_fc(input);
    model = std::make_shared<ov::Model>(unbind_results(fc, ov::Shape{batch, seq, block, kParts, 192}, 3, kIdentityOrder), ov::ParameterVector{input});
}

// No GNK test on purpose: a GNK weight is rank 3, so the weight's rank_equals(2) rejects every one of them.

// All three Gathers pick on axis 2 instead of axis 1: the readers agree, but the dims from axis 2 on multiply to
// 4 * 96 = 384, not N = 1152 (and 96 is below the part-size floor), so the block predicate declines.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitGatherOnANonSplitAxis) {
    auto input = make_input();
    model = std::make_shared<ov::Model>(unbind_results(make_canonical_fc(input), kReshapeShape, 2, kIdentityOrder), ov::ParameterVector{input});
}

// A non-Constant Add operand has no compile-time value to cut per part.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitAddWithNonConstantOperand) {
    auto input = make_input();
    auto bias_parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{kN});
    auto fc = make_canonical_fc(input);
    auto add = std::make_shared<ov::op::v1::Add>(fc, bias_parameter);
    model = std::make_shared<ov::Model>(unbind_results(add, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input, bias_parameter});
}

// PDPD places a [1, N] operand according to its axis attribute instead of aligning trailing dims, so the pass does
// not accept it.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitPdpdBroadcastAdd) {
    auto input = make_input();
    auto fc = make_canonical_fc(input);
    auto add = std::make_shared<ov::op::v1::Add>(fc, make_add_bias(), ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::PDPD));
    model = std::make_shared<ov::Model>(unbind_results(add, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
}

namespace {

// The stock torch form reshape(B, S, P, H, D).permute(2, 0, 3, 1, 4).unbind(0): the Gather axis is read through the
// Transpose order, and each part keeps the remaining permutation.
std::shared_ptr<ov::op::v1::Transpose> transpose_to(const ov::Output<ov::Node>& data, const std::vector<int64_t>& order) {
    return std::make_shared<ov::op::v1::Transpose>(data, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{order.size()}, order));
}

ov::ResultVector transposed_unbind_results(const ov::Output<ov::Node>& data,
                                           const ov::Shape& reshape_shape,
                                           const std::vector<int64_t>& order,
                                           int64_t axis,
                                           const ov::Shape& index_shape = {}) {
    auto transpose = transpose_to(reshape_to(data, reshape_shape), order);
    auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    ov::ResultVector results;
    for (const auto index : kIdentityOrder) {
        auto index_const = ov::op::v0::Constant::create(ov::element::i64, index_shape, {index});
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v8::Gather>(transpose, index_const, axis_const)));
    }
    return results;
}

// canonical_part_results() with every part transposed by `order`.
ov::ResultVector transposed_part_results(const std::shared_ptr<ov::op::v0::Parameter>& input, const ov::Shape& part_shape, const std::vector<int64_t>& order) {
    auto results = canonical_part_results(input, part_shape);
    for (auto& result : results) {
        result = std::make_shared<ov::op::v0::Result>(transpose_to(result->input_value(0), order));
    }
    return results;
}

const ov::Shape kBatchedInputShape{2, 128, kK};
const ov::Shape kHeadsReshapeShape{2, 128, kParts, 4, 96};
const std::vector<int64_t> kHeadsOrder{2, 0, 3, 1, 4};

}  // namespace

TEST_F(FullyConnectedUnbindSplitTests, SplitsTransposedUnbind) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        model =
            std::make_shared<ov::Model>(transposed_unbind_results(make_canonical_fc(input), kHeadsReshapeShape, kHeadsOrder, 0), ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        model_ref =
            std::make_shared<ov::Model>(transposed_part_results(input, ov::Shape{2, 128, 4, 96}, std::vector<int64_t>{0, 2, 1, 3}), ov::ParameterVector{input});
    }
}

// A [1]-shaped index keeps the split axis as a 1, so each part is transposed by the full order.
TEST_F(FullyConnectedUnbindSplitTests, SplitsTransposedUnbindWithRankOneIndex) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        model = std::make_shared<ov::Model>(transposed_unbind_results(make_canonical_fc(input), kHeadsReshapeShape, kHeadsOrder, 0, ov::Shape{1}),
                                            ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        model_ref = std::make_shared<ov::Model>(transposed_part_results(input, ov::Shape{2, 128, 1, 4, 96}, kHeadsOrder), ov::ParameterVector{input});
    }
}

// Moving only the split axis leaves nothing to transpose per part.
TEST_F(FullyConnectedUnbindSplitTests, SplitsTransposeOfTheSplitAxisOnly) {
    {
        auto input = make_input();
        model = std::make_shared<ov::Model>(transposed_unbind_results(make_canonical_fc(input), kReshapeShape, std::vector<int64_t>{1, 0, 2, 3}, 0),
                                            ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        model_ref = std::make_shared<ov::Model>(canonical_part_results(input, kPartShape), ov::ParameterVector{input});
    }
}

// Gather axis 2 of [256, 96, 3, 4] is Reshape axis 1; the part [256, 4, 96] is transposed to [256, 96, 4].
TEST_F(FullyConnectedUnbindSplitTests, SplitsTransposedGatherAxis) {
    {
        auto input = make_input();
        model = std::make_shared<ov::Model>(transposed_unbind_results(make_canonical_fc(input), kReshapeShape, std::vector<int64_t>{0, 3, 1, 2}, 2),
                                            ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        model_ref = std::make_shared<ov::Model>(transposed_part_results(input, kPartShape, std::vector<int64_t>{0, 2, 1}), ov::ParameterVector{input});
    }
}

// Gather axis 1 of [256, 4, 3, 96] is Reshape axis 2 (the heads), not the split axis.
TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitTransposedGatherOnANonSplitAxis) {
    auto input = make_input();
    model = std::make_shared<ov::Model>(transposed_unbind_results(make_canonical_fc(input), kReshapeShape, std::vector<int64_t>{0, 2, 1, 3}, 1),
                                        ov::ParameterVector{input});
}

TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitNonConstantTransposeOrder) {
    auto input = make_input();
    auto order = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{4});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(reshape_to(make_canonical_fc(input), kReshapeShape), order);
    ov::ResultVector results;
    for (const auto index : kIdentityOrder) {
        results.push_back(gather_result(transpose, index, 0));
    }
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input, order});
}

TEST_F(FullyConnectedUnbindSplitTests, DoesNotSplitExtraTransposeConsumer) {
    auto input = make_input();
    auto transpose = transpose_to(reshape_to(make_canonical_fc(input), kReshapeShape), std::vector<int64_t>{1, 0, 2, 3});
    ov::ResultVector results;
    for (const auto index : kIdentityOrder) {
        results.push_back(gather_result(transpose, index, 0));
    }
    results.push_back(std::make_shared<ov::op::v0::Result>(transpose));
    model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

// Leading 1s of a bias with more dims than the FC output only add broadcast dims, so it is still per-channel.
TEST_F(FullyConnectedUnbindSplitTests, SplitsBiasAddConstantOfHigherRank) {
    const ov::Shape bias_shape{1, 1, kN};
    const auto weights = i8_values(ov::shape_size(kWeightShape));
    const auto scales = float_values(kN);
    const auto biases = float_values(kN, 0.5f);
    {
        auto input = make_input();
        auto add = std::make_shared<ov::op::v1::Add>(make_canonical_fc(input), ov::op::v0::Constant::create(ov::element::f32, bias_shape, biases));
        model = std::make_shared<ov::Model>(unbind_results(add, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, kWeightShape, 0, p),
                                                                 std::make_shared<Placeholder>(),
                                                                 part_block(scales, ov::element::f32, ov::Shape{kN, 1}, 0, p));
            auto add = std::make_shared<ov::op::v1::Add>(fc, part_block(biases, ov::element::f32, bias_shape, 2, p));
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(add, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// A Placeholder zero point is not sliced: every part gets its own.
TEST_F(FullyConnectedUnbindSplitTests, SplitsPlaceholderZeroPoint) {
    const auto weights = i8_values(ov::shape_size(kWeightShape));
    const auto scales = float_values(kN);
    {
        auto input = make_input();
        auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                             make_weight(ov::element::i8),
                                                             std::make_shared<Placeholder>(),
                                                             ov::op::v0::Constant::create(ov::element::f32, ov::Shape{kN, 1}, scales),
                                                             std::make_shared<Placeholder>());
        model = std::make_shared<ov::Model>(unbind_results(fc, kReshapeShape, 1, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = make_input();
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, kWeightShape, 0, p),
                                                                 std::make_shared<Placeholder>(),
                                                                 part_block(scales, ov::element::f32, ov::Shape{kN, 1}, 0, p),
                                                                 std::make_shared<Placeholder>());
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, kPartShape)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

TEST_F(FullyConnectedUnbindSplitTests, SplitsTransposedUnbindWithNegativeAxis) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        model =
            std::make_shared<ov::Model>(transposed_unbind_results(make_canonical_fc(input), kHeadsReshapeShape, kHeadsOrder, -5), ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        model_ref =
            std::make_shared<ov::Model>(transposed_part_results(input, ov::Shape{2, 128, 4, 96}, std::vector<int64_t>{0, 2, 1, 3}), ov::ParameterVector{input});
    }
}

// The Transpose form with a Convert weight and a bias Add: each part is Convert -> FC -> Add -> Reshape -> Transpose.
TEST_F(FullyConnectedUnbindSplitTests, SplitsTransposedUnbindWithConvertWeightAndBiasAdd) {
    const auto weights = float_values(ov::shape_size(kWeightShape));
    const auto biases = float_values(kN, 0.5f);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        auto weight = std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::f16, kWeightShape, weights), ov::element::f32);
        auto fc = std::make_shared<FullyConnected>(input, weight, std::make_shared<Placeholder>());
        auto add = std::make_shared<ov::op::v1::Add>(fc, ov::op::v0::Constant::create(ov::element::f32, {kN}, biases));
        model = std::make_shared<ov::Model>(transposed_unbind_results(add, kHeadsReshapeShape, kHeadsOrder, 0), ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, kBatchedInputShape);
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto weight = std::make_shared<ov::op::v0::Convert>(part_block(weights, ov::element::f16, kWeightShape, 0, p), ov::element::f32);
            auto fc = std::make_shared<FullyConnected>(input, weight, std::make_shared<Placeholder>());
            auto add = std::make_shared<ov::op::v1::Add>(fc, part_block(biases, ov::element::f32, {kN}, 0, p));
            results.push_back(std::make_shared<ov::op::v0::Result>(transpose_to(reshape_to(add, ov::Shape{2, 128, 4, 96}), std::vector<int64_t>{0, 2, 1, 3})));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

// A rank-2 Reshape [P, R] is a valid block only for a single row, and the 1 MB floor then needs N >= 128K.
TEST_F(FullyConnectedUnbindSplitTests, SplitsSingleRowIntoRankOneParts) {
    constexpr size_t k = 16;
    constexpr size_t part_size = 43776;  // 2 * part_size * kParts * sizeof(f32) just clears the 1 MB floor
    constexpr size_t n = kParts * part_size;
    const ov::Shape weight_shape{n, k};
    const auto weights = i8_values(n * k);
    const auto scales = float_values(n);
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, k});
        auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                             ov::op::v0::Constant::create(ov::element::i8, weight_shape, weights),
                                                             std::make_shared<Placeholder>(),
                                                             ov::op::v0::Constant::create(ov::element::f32, ov::Shape{n, 1}, scales));
        model = std::make_shared<ov::Model>(unbind_results(fc, ov::Shape{kParts, part_size}, 0, kIdentityOrder), ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, k});
        ov::ResultVector results;
        for (size_t p = 0; p < kParts; ++p) {
            auto fc = std::make_shared<FullyConnectedCompressed>(input,
                                                                 part_block(weights, ov::element::i8, weight_shape, 0, p),
                                                                 std::make_shared<Placeholder>(),
                                                                 part_block(scales, ov::element::f32, ov::Shape{n, 1}, 0, p));
            results.push_back(std::make_shared<ov::op::v0::Result>(reshape_to(fc, ov::Shape{part_size})));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
