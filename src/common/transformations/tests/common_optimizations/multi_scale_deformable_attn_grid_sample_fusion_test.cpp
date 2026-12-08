// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/multi_scale_deformable_attn_grid_sample_fusion.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/grid_sample.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/msda.hpp"

using namespace ov;

namespace {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v8 = ov::op::v8;
namespace v9 = ov::op::v9;

// Shape constants: element type and length follow the vector, so heterogeneous
// literal lists deduce cleanly.
std::shared_ptr<v0::Constant> i64_const(std::vector<int64_t> v) {
    return v0::Constant::create(element::i64, ov::Shape{v.size()}, v);
}

struct PatternParams {
    size_t levels = 4;
    size_t points = 4;
    size_t heads = 2;
    size_t embed = 32;
    size_t batch = 1;
    size_t queries = 5;
    bool dynamic_value = false;
    bool align_corners = false;
    v9::GridSample::InterpolationMode mode = v9::GridSample::InterpolationMode::BILINEAR;
    bool foreign_second_level_value = false;
    bool wrong_normalization = false;
    // Shape-compatible graphs whose element order differs from MSDA.
    bool wrong_coords_order = false;
    bool wrong_weights_order = false;
    bool swapped_level_locations = false;
    // Gather with a [1] index followed by Squeeze, as in the StridedSlice
    // based exports after GroupedStridedSliceOptimizer.
    bool squeezed_level_index = false;
    // Level 1 reads output 1 of a second VariadicSplit of value with other split lengths.
    bool levels_read_different_splits = false;
    // Element type of value and weights, and of locations when it differs.
    element::Type data_type = element::f32;
    element::Type locations_type = element::dynamic;
    // A Convert to f32 between the last Reshape and Transpose, as the GPU
    // pipeline leaves it when f16 inference keeps the model output in f32.
    bool converted_output = false;
    // The sum as ConvertReduceToPooling leaves it: AvgPool over the samples times
    // their count (pooled_sum_scale; 0 means the count), then a Reshape back to
    // [B*H, D, Q] unless a later pass folds it into the next Reshape.
    bool pooled_sum = false;
    bool pooled_sum_reshape = true;
    float pooled_sum_scale = 0.f;
};

element::Type locations_type(const PatternParams& p) {
    return p.locations_type == element::dynamic ? p.data_type : p.locations_type;
}

// Spatial size of level l: h = 4 + 2 * l, w = 5 + l.
size_t level_h(size_t l) {
    return 4 + 2 * l;
}
size_t level_w(size_t l) {
    return 5 + l;
}

// Builds the GridSample based multi-scale deformable attention pattern as it
// reaches the GPU plugin pipeline: VariadicSplit(value) per-level image
// chains, Gather per-level location slices, GridSample, Concat, broadcast
// Multiply and last-axis ReduceSum followed by the final Transpose([0,2,1]).
// Parameters: [0] value, [1] locations, [2] weights, [3] optional second value
// source.
std::shared_ptr<ov::Model> getModel(const PatternParams& p) {
    size_t keys = 0;
    for (size_t l = 0; l < p.levels; ++l)
        keys += level_h(l) * level_w(l);

    PartialShape value_ps(Shape{p.batch, keys, p.heads, p.embed});
    if (p.dynamic_value)
        value_ps[0] = Dimension::dynamic();
    auto value = std::make_shared<v0::Parameter>(p.data_type, value_ps);
    value->set_friendly_name("value");
    auto weights = std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, p.queries, p.heads, p.levels, p.points});
    weights->set_friendly_name("weights");

    // Locations: Add(Multiply(x, 2), -1) normalizes [0,1] locations to the
    // [-1,1] coordinates GridSample consumes.
    std::shared_ptr<v0::Parameter> loc_param =
        std::make_shared<v0::Parameter>(locations_type(p), Shape{p.batch, p.queries, p.heads, p.levels, p.points, 2});
    auto scale = v0::Constant::create(locations_type(p), Shape{1}, {p.wrong_normalization ? 3.f : 2.f});
    auto minus_one = v0::Constant::create(locations_type(p), Shape{1}, {-1.f});
    std::shared_ptr<ov::Node> normalized =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(loc_param, scale), minus_one);
    loc_param->set_friendly_name("locations");

    ParameterVector params{value, loc_param, weights};
    std::shared_ptr<v0::Parameter> foreign_value;
    if (p.foreign_second_level_value) {
        foreign_value = std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, keys, p.heads, p.embed});
        foreign_value->set_friendly_name("foreign_value");
        params.push_back(foreign_value);
    }

    std::vector<std::shared_ptr<v1::VariadicSplit>> splits;
    std::vector<int64_t> split_sizes;
    for (size_t l = 0; l < p.levels; ++l)
        split_sizes.push_back(static_cast<int64_t>(level_h(l) * level_w(l)));
    auto axis_one = v0::Constant::create(element::i64, Shape{}, {1});
    splits.push_back(
        std::make_shared<v1::VariadicSplit>(value,
                                            axis_one,
                                            v0::Constant::create(element::i64, Shape{p.levels}, split_sizes)));
    if (foreign_value)
        splits.push_back(
            std::make_shared<v1::VariadicSplit>(foreign_value,
                                                axis_one,
                                                v0::Constant::create(element::i64, Shape{p.levels}, split_sizes)));
    if (p.levels_read_different_splits) {
        // Output 1 keeps its size but starts one key later, and the sizes still add up to the keys.
        auto shifted_sizes = split_sizes;
        shifted_sizes[0] += 1;
        shifted_sizes[2] -= 1;
        splits.push_back(
            std::make_shared<v1::VariadicSplit>(value,
                                                axis_one,
                                                v0::Constant::create(element::i64, Shape{p.levels}, shifted_sizes)));
    }

    OutputVector level_outputs;
    for (size_t l = 0; l < p.levels; ++l) {
        const size_t h = level_h(l), w = level_w(l), s = h * w;
        const bool second_split = (p.foreign_second_level_value || p.levels_read_different_splits) && l == 1;
        const auto& split = second_split ? splits[1] : splits[0];

        // Image chain: Reshape -> Transpose -> Reshape -> GridSample input 0.
        auto image_flat =
            std::make_shared<v1::Reshape>(split->output(l),
                                          i64_const({int64_t(p.batch), int64_t(s), int64_t(p.heads * p.embed)}),
                                          true);
        auto image_transpose = std::make_shared<v1::Transpose>(image_flat, i64_const({0, 2, 1}));
        auto image = std::make_shared<v1::Reshape>(
            image_transpose,
            i64_const({int64_t(p.batch * p.heads), int64_t(p.embed), int64_t(h), int64_t(w)}),
            true);

        // Locations chain: Gather -> Transpose -> Reshape -> GridSample input 1.
        const auto level_index = int64_t(p.swapped_level_locations ? p.levels - 1 - l : l);
        std::shared_ptr<ov::Node> gathered = std::make_shared<v8::Gather>(
            normalized,
            v0::Constant::create(element::i64, p.squeezed_level_index ? Shape{1} : Shape{}, {level_index}),
            v0::Constant::create(element::i64, Shape{}, {3}));
        if (p.squeezed_level_index)
            gathered = std::make_shared<v0::Squeeze>(gathered, i64_const({3}));
        auto coords_transpose =
            std::make_shared<v1::Transpose>(gathered,
                                            i64_const(p.wrong_coords_order ? std::vector<int64_t>{0, 1, 2, 3, 4}
                                                                           : std::vector<int64_t>{0, 2, 1, 3, 4}));
        auto coords = std::make_shared<v1::Reshape>(
            coords_transpose,
            i64_const({int64_t(p.batch * p.heads), int64_t(p.queries), int64_t(p.points), 2}),
            true);

        v9::GridSample::Attributes attributes{p.align_corners, p.mode, v9::GridSample::PaddingMode::ZEROS};
        auto grid = std::make_shared<v9::GridSample>(image, coords, attributes);
        level_outputs.push_back(std::make_shared<v1::Reshape>(
            grid,
            i64_const({int64_t(p.batch * p.heads), int64_t(p.embed), int64_t(p.queries), 1, int64_t(p.points)}),
            true));
    }

    auto concat = std::make_shared<v0::Concat>(level_outputs, -2);
    auto values_reshape =
        std::make_shared<v1::Reshape>(concat, i64_const({0, int64_t(p.embed), 0, int64_t(p.levels * p.points)}), true);

    // Weights chain: Reshape -> Transpose -> Reshape -> broadcast operand.
    auto weights_value = std::make_shared<v1::Reshape>(
        weights,
        i64_const({int64_t(p.batch), int64_t(p.queries), int64_t(p.heads), int64_t(p.levels), int64_t(p.points)}),
        true);
    auto weights_transpose = std::make_shared<v1::Transpose>(
        weights_value,
        i64_const(p.wrong_weights_order ? std::vector<int64_t>{0, 1, 2, 3, 4} : std::vector<int64_t>{0, 2, 1, 3, 4}));
    auto weights_reshape = std::make_shared<v1::Reshape>(
        weights_transpose,
        i64_const({int64_t(p.batch * p.heads), 1, int64_t(p.queries), int64_t(p.levels * p.points)}),
        true);

    auto mul = std::make_shared<v1::Multiply>(values_reshape, weights_reshape);
    std::shared_ptr<ov::Node> reduce;
    if (p.pooled_sum) {
        const auto samples = p.levels * p.points;
        auto pool = std::make_shared<v1::AvgPool>(mul,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{0, 0},
                                                  Shape{1, samples},
                                                  true,
                                                  ov::op::RoundingType::FLOOR);
        const float scale = p.pooled_sum_scale != 0.f ? p.pooled_sum_scale : static_cast<float>(samples);
        reduce = std::make_shared<v1::Multiply>(pool, v0::Constant::create(p.data_type, Shape{1}, {scale}));
        if (p.pooled_sum_reshape)
            reduce = std::make_shared<v1::Reshape>(
                reduce,
                i64_const({int64_t(p.batch * p.heads), int64_t(p.embed), int64_t(p.queries)}),
                true);
    } else {
        reduce = std::make_shared<v1::ReduceSum>(mul, i64_const({-1}), false);
    }
    std::shared_ptr<ov::Node> heads =
        std::make_shared<v1::Reshape>(reduce, i64_const({-1, int64_t(p.heads * p.embed), 0}), true);
    if (p.converted_output)
        heads = std::make_shared<v0::Convert>(heads, element::f32);
    auto output = std::make_shared<v1::Transpose>(heads, i64_const({0, 2, 1}));

    return std::make_shared<ov::Model>(OutputVector{output}, params, "MSDAPattern");
}

// The MSDA the fusion produces for getModel(p): value, the level sizes and
// start offsets, the [0,1] locations and the weights operand.
std::shared_ptr<ov::Model> getModelRef(const PatternParams& p) {
    size_t keys = 0;
    std::vector<int32_t> spatial_shapes, level_starts;
    for (size_t l = 0; l < p.levels; ++l) {
        spatial_shapes.push_back(static_cast<int32_t>(level_h(l)));
        spatial_shapes.push_back(static_cast<int32_t>(level_w(l)));
        level_starts.push_back(static_cast<int32_t>(keys));
        keys += level_h(l) * level_w(l);
    }
    auto value = std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, keys, p.heads, p.embed});
    auto locations =
        std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, p.queries, p.heads, p.levels, p.points, 2});
    auto weights = std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, p.queries, p.heads, p.levels, p.points});
    auto weights_value = std::make_shared<v1::Reshape>(
        weights,
        i64_const({int64_t(p.batch), int64_t(p.queries), int64_t(p.heads), int64_t(p.levels), int64_t(p.points)}),
        true);
    auto msda =
        std::make_shared<ov::op::internal::MSDA>(value,
                                                 v0::Constant::create(element::i32, Shape{p.levels, 2}, spatial_shapes),
                                                 v0::Constant::create(element::i32, Shape{p.levels}, level_starts),
                                                 locations,
                                                 weights_value);
    std::shared_ptr<ov::Node> output = msda;
    if (p.converted_output)
        output = std::make_shared<v0::Convert>(msda, element::f32);
    return std::make_shared<ov::Model>(OutputVector{output}, ParameterVector{value, locations, weights});
}

}  // namespace

class MultiScaleDeformableAttnGridSampleFusionTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::MultiScaleDeformableAttnGridSampleFusion>();
    }
};

// batch, levels, points, heads, channels per head, Gather with a [1] index and Squeeze
using FusionParams = std::tuple<size_t, size_t, size_t, size_t, size_t, bool>;

class MultiScaleDeformableAttnGridSampleFusionFused : public MultiScaleDeformableAttnGridSampleFusionTest,
                                                      public testing::WithParamInterface<FusionParams> {
public:
    MultiScaleDeformableAttnGridSampleFusionFused() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<FusionParams>& info) {
        const auto& [batch, levels, points, heads, embed, squeezed] = info.param;
        std::ostringstream name;
        name << "batch=" << batch << "_levels=" << levels << "_points=" << points << "_heads=" << heads
             << "_embed=" << embed << (squeezed ? "_squeezed_index" : "_scalar_index");
        return name.str();
    }

protected:
    void SetUp() override {
        MultiScaleDeformableAttnGridSampleFusionTest::SetUp();
        PatternParams p;
        std::tie(p.batch, p.levels, p.points, p.heads, p.embed, p.squeezed_level_index) = GetParam();
        model = getModel(p);
        model_ref = getModelRef(p);
    }
};

TEST_P(MultiScaleDeformableAttnGridSampleFusionFused, Fused) {}

INSTANTIATE_TEST_SUITE_P(MultiScaleDeformableAttnGridSampleFusion,
                         MultiScaleDeformableAttnGridSampleFusionFused,
                         testing::Values(FusionParams{1, 4, 4, 2, 32, false},
                                         FusionParams{1, 3, 2, 3, 16, false},
                                         FusionParams{1, 1, 4, 2, 32, false},
                                         FusionParams{1, 4, 4, 2, 32, true},
                                         FusionParams{2, 4, 4, 4, 32, false},
                                         FusionParams{2, 3, 2, 3, 16, true}),
                         MultiScaleDeformableAttnGridSampleFusionFused::getTestCaseName);

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, ConvertedOutput) {
    // f16 subgraph whose output the plugin keeps in f32.
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    PatternParams p;
    p.data_type = element::f16;
    p.converted_output = true;
    model = getModel(p);
    model_ref = getModelRef(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, PooledSum) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    PatternParams p;
    p.pooled_sum = true;
    model = getModel(p);
    model_ref = getModelRef(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, PooledSumWithoutReshape) {
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    PatternParams p;
    p.pooled_sum = true;
    p.pooled_sum_reshape = false;
    model = getModel(p);
    model_ref = getModelRef(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, PooledSumWrongScale) {
    // AvgPool times half the number of samples is not their sum.
    PatternParams p;
    p.pooled_sum = true;
    p.pooled_sum_scale = static_cast<float>(p.levels * p.points / 2);
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, WrongNormalization) {
    // Add(Multiply(x, 3), -1) does not map [0,1] to the GridSample coordinate range.
    PatternParams p;
    p.wrong_normalization = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, DynamicValue) {
    PatternParams p;
    p.dynamic_value = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, AlignCorners) {
    PatternParams p;
    p.align_corners = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, NearestMode) {
    PatternParams p;
    p.mode = ov::op::v9::GridSample::InterpolationMode::NEAREST;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, LevelsSampleDifferentValues) {
    PatternParams p;
    p.foreign_second_level_value = true;
    model = getModel(p);
}

// The remaining graphs are shape compatible with the pattern but read the
// elements in a different order than MSDA.
TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, WrongCoordsOrder) {
    // With as many queries as heads only the Transpose order differs.
    PatternParams p;
    p.queries = p.heads;
    p.wrong_coords_order = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, WrongWeightsOrder) {
    PatternParams p;
    p.wrong_weights_order = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, SwappedLevelLocations) {
    PatternParams p;
    p.levels = 2;
    p.points = 2;
    p.swapped_level_locations = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, SwappedLevelLocationsSqueezedIndex) {
    PatternParams p;
    p.squeezed_level_index = true;
    p.swapped_level_locations = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, LevelsReadDifferentSplits) {
    // Level 1 reads a split output of the right size at another offset of value.
    PatternParams p;
    p.levels = 3;
    p.levels_read_different_splits = true;
    model = getModel(p);
}

TEST_F(MultiScaleDeformableAttnGridSampleFusionTest, LocationsTypeDiffersFromValue) {
    PatternParams p;
    p.locations_type = element::f16;
    model = getModel(p);
}

namespace {

struct SingleScaleParams {
    size_t batch = 1;
    size_t queries = 6;
    size_t heads = 2;
    size_t embed = 4;
    size_t points = 2;
    size_t h = 3;
    size_t w = 5;
    element::Type data_type = element::f32;
    // GridSample coordinates are scale * x + offset; the pass retains this evaluated tensor.
    float scale = 2.f;
    float offset = -1.f;
    // The offset is an f32 Constant behind a Convert to the coordinate type.
    bool converted_offset = false;
    // The coordinate chain narrows to f16 and widens back to f32 before the Transpose.
    bool coordinate_round_trip = false;
    // The coordinate input widens from f16 to the inference type before normalization.
    bool coordinate_widening = false;
    // The coordinate chain narrows an f16 input through bf16 and widens it back to f16.
    bool bf16_coordinate_round_trip = false;
    // The form the GPU low-precision pipeline leaves: Transpose, then (x - 0.5) * 2 in f32, then Convert.
    bool int8_gpu_form = false;
    bool pooled_sum = false;
    // The AvgPool multiplier; only read when pooled_sum is set. A sum over P samples needs P.
    float pooled_sum_scale = 0.f;
    bool dynamic_value = false;
    bool align_corners = false;
    bool wrong_weights_order = false;
    // Reshape [B, Q, H, P, 2] -> [B, H, Q, P, 2] before the coordinate Transpose: a different axis meaning.
    bool regroup_before_transpose = false;
    // GridSample coordinate type; dynamic means data_type.
    element::Type grid_type = element::dynamic;
};

element::Type single_scale_grid_type(const SingleScaleParams& p) {
    return p.grid_type == element::dynamic ? p.data_type : p.grid_type;
}

element::Type single_scale_locations_type(const SingleScaleParams& p) {
    if (p.int8_gpu_form)
        return element::f32;
    if (p.coordinate_widening)
        return element::f16;
    return single_scale_grid_type(p);
}

std::shared_ptr<ov::Node> getSingleScaleGridCoords(const SingleScaleParams& p,
                                                   const std::shared_ptr<ov::Node>& locations) {
    const auto B = int64_t(p.batch), Q = int64_t(p.queries), H = int64_t(p.heads), P = int64_t(p.points);
    const auto grid_type = single_scale_grid_type(p);
    const auto loc_type = single_scale_locations_type(p);

    std::shared_ptr<ov::Node> coords;
    if (p.int8_gpu_form) {
        auto t = std::make_shared<v1::Transpose>(locations, i64_const({0, 2, 1, 3, 4}));
        auto sub = std::make_shared<v1::Subtract>(t, v0::Constant::create(element::f32, Shape{1}, {0.5f}));
        auto mul = std::make_shared<v1::Multiply>(sub, v0::Constant::create(element::f32, Shape{1}, {2.f}));
        coords = std::make_shared<v0::Convert>(mul, grid_type);
    } else {
        std::shared_ptr<ov::Node> src = locations;
        if (p.coordinate_widening)
            src = std::make_shared<v0::Convert>(src, grid_type);
        if (p.coordinate_round_trip) {
            // Narrow the [0,1] locations to f16 and widen them back to f32 before the normalization.
            src = std::make_shared<v0::Convert>(src, element::f16);
            src = std::make_shared<v0::Convert>(src, loc_type);
        }
        if (p.bf16_coordinate_round_trip) {
            src = std::make_shared<v0::Convert>(src, element::bf16);
            src = std::make_shared<v0::Convert>(src, loc_type);
        }
        auto mul = std::make_shared<v1::Multiply>(src, v0::Constant::create(grid_type, Shape{1}, {p.scale}));
        std::shared_ptr<ov::Node> offset =
            v0::Constant::create(p.converted_offset ? element::f32 : grid_type, Shape{1}, {p.offset});
        if (p.converted_offset)
            offset = std::make_shared<v0::Convert>(offset, grid_type);
        auto norm = std::make_shared<v1::Add>(mul, offset);
        // The level slice of a single level keeps every point.
        auto slice = std::make_shared<v8::Slice>(norm, i64_const({0}), i64_const({P}), i64_const({1}), i64_const({3}));
        std::shared_ptr<ov::Node> grid_src = slice;
        if (p.regroup_before_transpose)
            grid_src = std::make_shared<v1::Reshape>(slice, i64_const({B, H, Q, P, 2}), false);
        coords = std::make_shared<v1::Transpose>(grid_src, i64_const({0, 2, 1, 3, 4}));
    }
    return std::make_shared<v1::Reshape>(coords, i64_const({B * H, Q, P, 2}), false);
}

// Single-level deformable attention as exported by RF-DETR: no VariadicSplit and no level Concat.
// Parameters: [0] value [B, S, H*D], [1] locations [B, Q, H, P, 2], [2] weights [B, Q, H, P].
std::shared_ptr<ov::Model> getSingleScaleModel(const SingleScaleParams& p) {
    const auto B = int64_t(p.batch), Q = int64_t(p.queries), H = int64_t(p.heads), D = int64_t(p.embed),
               P = int64_t(p.points), h = int64_t(p.h), w = int64_t(p.w);
    PartialShape value_ps(Shape{p.batch, p.h * p.w, p.heads * p.embed});
    if (p.dynamic_value)
        value_ps[0] = Dimension::dynamic();
    auto value = std::make_shared<v0::Parameter>(p.data_type, value_ps);
    auto locations = std::make_shared<v0::Parameter>(single_scale_locations_type(p),
                                                     Shape{p.batch, p.queries, p.heads, p.points, 2});
    auto weights = std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, p.queries, p.heads, p.points});

    auto value_t = std::make_shared<v1::Transpose>(value, i64_const({0, 2, 1}));
    auto value_heads = std::make_shared<v1::Reshape>(value_t, i64_const({B, H, D, h * w}), false);
    auto image = std::make_shared<v1::Reshape>(value_heads, i64_const({B * H, D, h, w}), false);
    auto grid_coords = getSingleScaleGridCoords(p, locations);

    v9::GridSample::Attributes attributes{p.align_corners,
                                          v9::GridSample::InterpolationMode::BILINEAR,
                                          v9::GridSample::PaddingMode::ZEROS};
    auto grid = std::make_shared<v9::GridSample>(image, grid_coords, attributes);

    auto weights_t = std::make_shared<v1::Transpose>(
        weights,
        i64_const(p.wrong_weights_order ? std::vector<int64_t>{0, 1, 2, 3} : std::vector<int64_t>{0, 2, 1, 3}));
    auto weights_r = std::make_shared<v1::Reshape>(weights_t, i64_const({B * H, 1, Q, P}), false);
    auto mul = std::make_shared<v1::Multiply>(grid, weights_r);

    std::shared_ptr<ov::Node> sum;
    if (p.pooled_sum) {
        auto pool = std::make_shared<v1::AvgPool>(mul,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{0, 0},
                                                  Shape{1, p.points},
                                                  true,
                                                  ov::op::RoundingType::FLOOR);
        const auto sum_scale = p.pooled_sum_scale == 0.f ? static_cast<float>(p.points) : p.pooled_sum_scale;
        sum = std::make_shared<v1::Multiply>(pool, v0::Constant::create(p.data_type, Shape{1}, {sum_scale}));
    } else {
        sum = std::make_shared<v1::ReduceSum>(mul, i64_const({-1}), false);
    }
    auto output = std::make_shared<v1::Reshape>(sum, i64_const({B, H * D, Q}), false);
    return std::make_shared<ov::Model>(OutputVector{output},
                                       ParameterVector{value, locations, weights},
                                       "SingleScaleMSDAPattern");
}

// The MSDA with one level that the fusion produces for getSingleScaleModel(p), transposed back to [B, H*D, Q].
std::shared_ptr<ov::Model> getSingleScaleModelRef(const SingleScaleParams& p) {
    const auto B = int64_t(p.batch), Q = int64_t(p.queries), H = int64_t(p.heads), D = int64_t(p.embed),
               P = int64_t(p.points);
    auto value = std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, p.h * p.w, p.heads * p.embed});
    auto locations = std::make_shared<v0::Parameter>(single_scale_locations_type(p),
                                                     Shape{p.batch, p.queries, p.heads, p.points, 2});
    auto weights = std::make_shared<v0::Parameter>(p.data_type, Shape{p.batch, p.queries, p.heads, p.points});
    auto grid_coords = getSingleScaleGridCoords(p, locations);
    std::shared_ptr<ov::Node> loc =
        std::make_shared<v1::Add>(grid_coords, v0::Constant::create(p.data_type, Shape{}, {1.0}));
    loc = std::make_shared<v1::Multiply>(loc, v0::Constant::create(p.data_type, Shape{}, {0.5}));
    auto loc_5d = std::make_shared<v1::Reshape>(loc, i64_const({B, H, Q, P, 2}), false);
    auto loc_transposed = std::make_shared<v1::Transpose>(loc_5d, i64_const({0, 2, 1, 3, 4}));

    auto msda = std::make_shared<ov::op::internal::MSDA>(
        std::make_shared<v1::Reshape>(value, i64_const({B, int64_t(p.h * p.w), H, D}), false),
        v0::Constant::create(element::i32, Shape{1, 2}, std::vector<int32_t>{int32_t(p.h), int32_t(p.w)}),
        v0::Constant::create(element::i32, Shape{1}, std::vector<int32_t>{0}),
        std::make_shared<v1::Reshape>(loc_transposed, i64_const({B, Q, H, 1, P, 2}), false),
        std::make_shared<v1::Reshape>(weights, i64_const({B, Q, H, 1, P}), false));
    auto output = std::make_shared<v1::Transpose>(msda, i64_const({0, 2, 1}));
    return std::make_shared<ov::Model>(OutputVector{output}, ParameterVector{value, locations, weights});
}

}  // namespace

class SingleScaleDeformableAttnGridSampleFusionTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::SingleScaleDeformableAttnGridSampleFusion>();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    void expect_fused(const SingleScaleParams& p) {
        model = getSingleScaleModel(p);
        model_ref = getSingleScaleModelRef(p);
    }
};

class SingleScaleDeformableAttnGridSampleFusionFused : public SingleScaleDeformableAttnGridSampleFusionTest,
                                                       public testing::WithParamInterface<SingleScaleParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SingleScaleParams>& info) {
        const auto& p = info.param;
        std::ostringstream name;
        name << "Type_" << p.data_type << "_Batch_" << p.batch << "_Heads_" << p.heads << "_Points_" << p.points
             << "_Map_" << p.h << "x" << p.w << (p.int8_gpu_form ? "_Int8GpuForm" : "");
        return name.str();
    }
};

TEST_P(SingleScaleDeformableAttnGridSampleFusionFused, Fused) {
    expect_fused(GetParam());
}

INSTANTIATE_TEST_SUITE_P(SingleScaleConfigurations,
                         SingleScaleDeformableAttnGridSampleFusionFused,
                         testing::Values(
                             SingleScaleParams{},
                             [] {
                                 SingleScaleParams p;
                                 p.data_type = element::f16;
                                 return p;
                             }(),
                             [] {
                                 SingleScaleParams p;
                                 p.batch = 2;
                                 p.heads = 4;
                                 p.points = 4;
                                 return p;
                             }(),
                             // f32 locations normalized after the Transpose as (x - 0.5) * 2, then Convert.
                             [] {
                                 SingleScaleParams p;
                                 p.data_type = element::f16;
                                 p.int8_gpu_form = true;
                                 return p;
                             }(),
                             // The widest map that accepts the narrowing coordinate Convert.
                             [] {
                                 SingleScaleParams p;
                                 p.data_type = element::f16;
                                 p.int8_gpu_form = true;
                                 p.h = 1;
                                 p.w = 1024;
                                 return p;
                             }()),
                         SingleScaleDeformableAttnGridSampleFusionFused::getTestCaseName);

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, Int8GpuFormTooWide) {
    // At width 4096 x = 0.9998 rounds to f16 1.0 and samples half outside, while f16(2 * x - 1) stays inside.
    SingleScaleParams p;
    p.data_type = element::f16;
    p.int8_gpu_form = true;
    p.h = 1;
    p.w = 4096;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, ConvertedOffsetFoldsToMinusOne) {
    // Convert(f32 -0.9998) to f16 is exactly -1, so MSDA samples at x with no extra shift.
    SingleScaleParams p;
    p.data_type = element::f16;
    p.offset = -0.9998f;
    p.converted_offset = true;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, PooledSum) {
    SingleScaleParams p;
    p.pooled_sum = true;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, RescaledCoordinates) {
    // 3 * x - 0.5 samples at MSDA location 1.5 * x + 0.25.
    SingleScaleParams p;
    p.scale = 3.f;
    p.offset = -0.5f;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, DynamicValue) {
    SingleScaleParams p;
    p.dynamic_value = true;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, AlignCorners) {
    SingleScaleParams p;
    p.align_corners = true;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, WrongWeightsOrder) {
    SingleScaleParams p;
    p.wrong_weights_order = true;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, ReshapeBeforeCoordsTranspose) {
    // locations [1,6,2,2,2] -> Reshape [1,2,6,2,2] -> Transpose(0,2,1,3,4) -> Reshape [2,6,2,2] -> GridSample
    SingleScaleParams p;
    p.regroup_before_transpose = true;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, GridTypeDiffersFromValue) {
    // f16 image sampled at f32 coordinates: MSDA would sample at f16 coordinates instead.
    SingleScaleParams p;
    p.data_type = element::f16;
    p.grid_type = element::f32;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, NativeF16CoordinatesTooWide) {
    // The inversion rounds the grid in f16 by up to width * 2^-12 pixels, so f16 stops at 1024.
    SingleScaleParams p;
    p.data_type = element::f16;
    p.h = 1;
    p.w = 4096;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, NativeF16CoordinatesWithinGuard) {
    // The other side of the bound: 1024 is a limit, not a ban on f16.
    SingleScaleParams p;
    p.data_type = element::f16;
    p.h = 1;
    p.w = 1024;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, WideF32CoordinatesFuse) {
    // f32 inversion is exact at any allocatable width, so no bound applies.
    SingleScaleParams p;
    p.h = 1;
    p.w = 4096;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, CoordinatesNarrowedThenWidened) {
    // The normalized GridSample coordinate retains the f16 round trip instead of rebuilding from
    // the unrounded f32 source.
    SingleScaleParams p;
    p.coordinate_round_trip = true;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, CoordinatesWidenedBeforeNormalization) {
    SingleScaleParams p;
    p.coordinate_widening = true;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, Bfloat16CoordinateRoundTrip) {
    SingleScaleParams p;
    p.data_type = element::f16;
    p.bf16_coordinate_round_trip = true;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, LargeAffineConstants) {
    SingleScaleParams p;
    p.scale = 100000000.f;
    p.offset = -100000000.f;
    expect_fused(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, NoSamplingPoints) {
    // Zero-sized point tensors: safe in the kernel, fragile in the runtime, and no gain from fusion.
    SingleScaleParams p;
    p.points = 0;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, NoQueries) {
    SingleScaleParams p;
    p.queries = 0;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, ZeroWidth) {
    SingleScaleParams p;
    p.w = 0;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, ZeroHeight) {
    SingleScaleParams p;
    p.h = 0;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, LevelDoesNotFitI32) {
    SingleScaleParams p;
    p.w = static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1;
    model = getSingleScaleModel(p);
}

TEST_F(SingleScaleDeformableAttnGridSampleFusionTest, PooledSumWrongScale) {
    // AvgPool times half the number of samples is not their sum. The guard rejects any multiplier
    // other than P, so this is what pins it: without the check the graph still matches and fuses.
    SingleScaleParams p;
    p.pooled_sum = true;
    p.pooled_sum_scale = static_cast<float>(p.points / 2);
    model = getSingleScaleModel(p);
}

namespace {
// Every element of a Constant, as double. Empty when the node is not a Constant or is not filled.
std::vector<double> constant_elements(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<v0::Constant>(output.get_node_shared_ptr());
    if (!constant || !constant->get_element_type().is_real())
        return {};
    return constant->cast_vector<double>();
}

bool filled_with(const ov::Output<ov::Node>& output, double expected) {
    const auto values = constant_elements(output);
    return !values.empty() && std::all_of(values.begin(), values.end(), [expected](double v) {
        return v == expected;
    });
}
}  // namespace

// Pins the anchor itself rather than a mirrored builder: the emitted locations must be the inverse of
// the very tensor GridSample consumed.
TEST(SingleScaleMSDAContract, LocationsAreTheInverseOfTheRetainedGrid) {
    SingleScaleParams p;
    p.data_type = element::f16;
    auto fused_model = getSingleScaleModel(p);

    // Capture what GridSample reads before anything is rewritten.
    std::shared_ptr<ov::Node> grid_op;
    for (const auto& op : fused_model->get_ordered_ops())
        if (ov::is_type<v9::GridSample>(op))
            grid_op = op;
    ASSERT_TRUE(grid_op != nullptr);
    const auto retained_grid = grid_op->input_value(1);

    ov::pass::Manager pass_manager;
    pass_manager.register_pass<ov::pass::SingleScaleDeformableAttnGridSampleFusion>();
    pass_manager.run_passes(fused_model);

    std::shared_ptr<ov::op::internal::MSDA> msda;
    for (const auto& op : fused_model->get_ordered_ops())
        if (auto node = ov::as_type_ptr<ov::op::internal::MSDA>(op))
            msda = node;
    ASSERT_TRUE(msda != nullptr);

    // Reach the arithmetic through the layout Reshape/Transpose chain. Layout order itself is pinned by
    // the reference comparisons above, so only the arithmetic and its anchor matter here.
    ov::Output<ov::Node> cur = msda->input_value(3);
    std::shared_ptr<v1::Multiply> scale;
    for (int depth = 0; depth < 6 && !scale; ++depth) {
        scale = std::dynamic_pointer_cast<v1::Multiply>(cur.get_node_shared_ptr());
        if (scale)
            break;
        const bool layout = ov::is_type<v1::Reshape>(cur.get_node()) || ov::is_type<v1::Transpose>(cur.get_node()) ||
                            ov::is_type<v0::Squeeze>(cur.get_node());
        if (!layout || cur.get_node()->get_input_size() == 0)
            break;
        cur = cur.get_node()->input_value(0);
    }
    ASSERT_TRUE(scale != nullptr) << "locations are not produced by a Multiply, root is "
                                  << msda->input_value(3).get_node()->get_type_name();
    EXPECT_TRUE(filled_with(scale->input_value(0), 0.5) || filled_with(scale->input_value(1), 0.5))
        << "the Multiply is not by a half";
    EXPECT_EQ(msda->input_value(3).get_element_type(), p.data_type);

    auto shift = std::dynamic_pointer_cast<v1::Add>(scale->input_value(0).get_node_shared_ptr());
    if (!shift)
        shift = std::dynamic_pointer_cast<v1::Add>(scale->input_value(1).get_node_shared_ptr());
    ASSERT_TRUE(shift != nullptr) << "the half is not applied to an Add";
    EXPECT_TRUE(filled_with(shift->input_value(0), 1.0) || filled_with(shift->input_value(1), 1.0))
        << "the Add does not raise the grid by one";

    // Walk down to the producer captured above: the anchor must be that exact output, not an
    // equivalent re-derivation of it.
    cur = shift->input_value(0);
    if (filled_with(cur, 1.0))
        cur = shift->input_value(1);
    bool anchored = false;
    for (int depth = 0; depth < 8 && !anchored; ++depth) {
        anchored = cur == retained_grid;
        if (!anchored && cur.get_node()->get_input_size() > 0)
            cur = cur.get_node()->input_value(0);
    }
    EXPECT_TRUE(anchored) << "MSDA locations do not derive from the tensor GridSample consumed";
}
