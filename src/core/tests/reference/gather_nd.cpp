// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/reference/gather_nd.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/reference/scatter_nd_update.hpp"
#include "openvino/runtime/tensor.hpp"

namespace {
template <typename ScatterOp>
std::shared_ptr<ov::Model> make_dynamic_scatter_nd_model() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic());
    auto updates = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto scatter = std::make_shared<ScatterOp>(data, indices, updates);
    return std::make_shared<ov::Model>(ov::OutputVector{scatter}, ov::ParameterVector{data, indices, updates});
}

std::shared_ptr<ov::Model> make_loop_dynamic_rank_scatter_model(bool make_rank0_data) {
    auto p0 = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{2});
    auto nz = std::make_shared<ov::op::v3::NonZero>(p0, ov::element::i64);
    auto flat_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
    auto target_shape = std::make_shared<ov::op::v1::Reshape>(nz, flat_shape, false);
    auto data_src = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, std::vector<float>{10.0f});
    auto data_dyn = std::make_shared<ov::op::v1::Reshape>(data_src, target_shape, false);

    std::shared_ptr<ov::op::v0::Constant> indices;
    std::shared_ptr<ov::op::v0::Constant> updates;
    std::vector<int32_t> seed_vals;
    if (make_rank0_data) {
        seed_vals = {0, 0};
        indices = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1, 0}, std::vector<int64_t>{});
        updates = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, std::vector<float>{42.0f});
    } else {
        seed_vals = {0, 1};
        indices = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1, 1}, std::vector<int64_t>{0});
        updates = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, std::vector<float>{99.0f});
    }
    auto scatter = std::make_shared<ov::op::v3::ScatterNDUpdate>(data_dyn, indices, updates);

    auto body_cond = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1}, std::vector<bool>{false});
    auto res_cond = std::make_shared<ov::op::v0::Result>(body_cond);
    auto res_out = std::make_shared<ov::op::v0::Result>(scatter);
    auto body = std::make_shared<ov::Model>(ov::ResultVector{res_cond, res_out}, ov::ParameterVector{p0});

    auto trip = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
    auto exec_cond = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1}, std::vector<bool>{true});
    auto seed = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, seed_vals);

    auto loop = std::make_shared<ov::op::v5::Loop>(trip, exec_cond);
    loop->set_function(body);
    loop->set_special_body_ports({-1, 0});
    loop->set_invariant_input(p0, seed);
    auto loop_out = loop->get_iter_value(res_out, -1);
    loop->validate_and_infer_types();

    return std::make_shared<ov::Model>(ov::OutputVector{loop_out}, ov::ParameterVector{});
}

// 2^(bits of size_t / 2): half_range * half_range wraps to zero when multiplied in size_t.
constexpr size_t half_range = size_t{1} << (std::numeric_limits<size_t>::digits / 2);
// 2^(bits of size_t - 4): 8 * 4 * wide_range does not fit into size_t while 8 * wide_range does.
constexpr size_t wide_range = size_t{1} << (std::numeric_limits<size_t>::digits - 4);
}  // namespace

TEST(ReferenceGatherND, FullRankCoordinatesPositiveAndNegative) {
    const std::array<int, 6> params{0, 1, 2, 3, 4, 5};
    const std::array<int64_t, 4> indices{0, 1, -1, -1};
    std::array<int, 2> output{};

    const ov::Shape params_shape{2, 3};
    const ov::Shape indices_shape{2, 2};
    const ov::Shape output_shape{2};

    ov::reference::gather_nd(params.data(), indices.data(), output.data(), params_shape, indices_shape, output_shape);

    EXPECT_EQ(output, (std::array<int, 2>{1, 5}));
}

TEST(ReferenceGatherND, SliceGatherValidControl) {
    const std::array<int, 6> params{0, 1, 2, 3, 4, 5};
    const std::array<int64_t, 2> indices_valid{1, 0};
    std::array<int, 6> output{};

    const ov::Shape params_shape{2, 3};
    const ov::Shape indices_shape{2, 1};
    const ov::Shape output_shape{2, 3};

    ov::reference::gather_nd(params.data(),
                             indices_valid.data(),
                             output.data(),
                             params_shape,
                             indices_shape,
                             output_shape);

    EXPECT_EQ(output, (std::array<int, 6>{3, 4, 5, 0, 1, 2}));
}

TEST(ReferenceGatherND, OutOfBoundsCoordinateRejected) {
    const std::array<int, 6> params{0, 1, 2, 3, 4, 5};
    const std::array<int64_t, 2> indices_oob{0, 3};
    std::array<int, 1> output{};

    const ov::Shape params_shape{2, 3};
    const ov::Shape indices_shape{1, 2};
    const ov::Shape output_shape{1};

    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices_oob.data(),
                                          output.data(),
                                          params_shape,
                                          indices_shape,
                                          output_shape),
                 ov::Exception);
}

TEST(ReferenceGatherND, GatherNDZeroCoordinateLength) {
    const std::array<int, 6> params{0, 1, 2, 3, 4, 5};
    std::array<int, 12> output{};

    ov::reference::gather_nd(params.data(),
                             static_cast<const int64_t*>(nullptr),
                             output.data(),
                             ov::Shape{2, 3},
                             ov::Shape{2, 0},
                             ov::Shape{2, 2, 3},
                             0);
    EXPECT_EQ(output, (std::array<int, 12>{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5}));

    std::array<int, 6> batched_output{};
    ov::reference::gather_nd(params.data(),
                             static_cast<const int64_t*>(nullptr),
                             batched_output.data(),
                             ov::Shape{2, 3},
                             ov::Shape{2, 1, 0},
                             ov::Shape{2, 1, 3},
                             1);
    EXPECT_EQ(batched_output, (std::array<int, 6>{0, 1, 2, 3, 4, 5}));
}

TEST(ReferenceGatherND, GatherNDBatchedAndZeroSliceValidControl) {
    const std::array<int, 12> params{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const std::array<int64_t, 8> indices{0, 1, -1, 0, 1, -1, 0, 0};
    std::array<int, 4> output{};

    ov::reference::gather_nd(params.data(),
                             indices.data(),
                             output.data(),
                             ov::Shape{2, 3, 2},
                             ov::Shape{2, 2, 2},
                             ov::Shape{2, 2},
                             1);
    EXPECT_EQ(output, (std::array<int, 4>{1, 4, 9, 6}));

    const std::array<int64_t, 2> single_idx{1, -1};
    std::array<int, 1> scalar_out{};
    ov::reference::gather_nd(params.data(),
                             single_idx.data(),
                             scalar_out.data(),
                             ov::Shape{2, 3},
                             ov::Shape{2},
                             ov::Shape{},
                             0);
    EXPECT_EQ(scalar_out[0], 5);

    const std::array<int64_t, 1> zero_slice_idx{1};
    ov::reference::gather_nd(static_cast<const int*>(nullptr),
                             zero_slice_idx.data(),
                             static_cast<int*>(nullptr),
                             ov::Shape{2, 0},
                             ov::Shape{1, 1},
                             ov::Shape{1, 0},
                             0);
}

TEST(ReferenceGatherND, GatherNDInvalidShapePreconditionsRejected) {
    const std::array<int, 6> params{0, 1, 2, 3, 4, 5};
    const std::array<int64_t, 2> indices{0, 1};
    std::array<int, 6> output{};

    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 3},
                                          ov::Shape{1, 2},
                                          ov::Shape{1},
                                          -1),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{},
                                          ov::Shape{1, 1},
                                          ov::Shape{1},
                                          0),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 3},
                                          ov::Shape{},
                                          ov::Shape{1},
                                          0),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 3},
                                          ov::Shape{2, 3, 1},
                                          ov::Shape{2, 3},
                                          2),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 3, 4},
                                          ov::Shape{2, 1},
                                          ov::Shape{2, 4},
                                          2),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 3},
                                          ov::Shape{3, 1},
                                          ov::Shape{2},
                                          1),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 3},
                                          ov::Shape{1, 3},
                                          ov::Shape{1},
                                          0),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(params.data(),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 3},
                                          ov::Shape{1, 2},
                                          ov::Shape{2},
                                          0),
                 std::domain_error);
    EXPECT_THROW(ov::reference::gather_nd(static_cast<const int*>(nullptr),
                                          indices.data(),
                                          output.data(),
                                          ov::Shape{2, 0},
                                          ov::Shape{1, 1},
                                          ov::Shape{1},
                                          0),
                 std::domain_error);
}

TEST(ReferenceGatherND, GatherNDElementCountOverflowRejected) {
    // None of the shapes below can describe an existing buffer, because its element count does not fit into
    // size_t. Every call must throw before any buffer is accessed, so null pointers are passed.
    const auto* no_params = static_cast<const int*>(nullptr);
    const auto* no_indices = static_cast<const int64_t*>(nullptr);
    auto* no_out = static_cast<int*>(nullptr);

    // The product of the batch dimensions of params_shape does not fit into size_t.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{half_range, half_range, 1},
                                          ov::Shape{half_range, half_range, 1, 1},
                                          ov::Shape{half_range, half_range, 1, 1}),
                 ov::Exception);
    // The product of the slice dimensions of indices_shape does not fit into size_t.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{2, 3},
                                          ov::Shape{half_range, half_range, 1},
                                          ov::Shape{0}),
                 ov::Exception);
    // slice_size does not fit into size_t.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{1, half_range, half_range},
                                          ov::Shape{1, 1},
                                          ov::Shape{1, half_range, half_range}),
                 ov::Exception);
    // The element count of indices_shape does not fit into size_t while every other count does.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{2, 3, 4},
                                          ov::Shape{std::numeric_limits<size_t>::max(), 2},
                                          ov::Shape{}),
                 ov::Exception);
    // The element count of out_shape does not fit into size_t.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{2, 3},
                                          ov::Shape{1, 1},
                                          ov::Shape{half_range, half_range}),
                 ov::Exception);
    // Boundary: a single dimension equal to the maximum of size_t is an exact element count and is not an
    // overflow, so this call is rejected by the shape consistency check (std::domain_error), not by the
    // overflow check (ov::Exception).
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{2, 3},
                                          ov::Shape{std::numeric_limits<size_t>::max(), 1},
                                          ov::Shape{1}),
                 std::domain_error);
}

TEST(ReferenceGatherND, GatherNDStrideProductOverflowRejected) {
    const auto* no_params = static_cast<const int*>(nullptr);
    const auto* no_indices = static_cast<const int64_t*>(nullptr);
    auto* no_out = static_cast<int*>(nullptr);

    // A stride inside indices_offsets does not fit into size_t.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{2, half_range, half_range, 1},
                                          ov::Shape{2, 3},
                                          ov::Shape{2, 1}),
                 ov::Exception);
    // batch_offset does not fit into size_t.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{half_range, half_range},
                                          ov::Shape{half_range, 1},
                                          ov::Shape{half_range, 1}),
                 ov::Exception);
    // batch_size * batch_offset, the element count of params_shape, does not fit into size_t while every
    // single count and stride of the call does.
    EXPECT_THROW(ov::reference::gather_nd(no_params,
                                          no_indices,
                                          no_out,
                                          ov::Shape{8, 4, wide_range},
                                          ov::Shape{1, 1},
                                          ov::Shape{8, 1, wide_range}),
                 ov::Exception);
}

TEST(ReferenceGatherND, ScatterNDUpdateScalarDataShape) {
    const std::array<int, 1> input_data{10};
    const std::array<int64_t, 0> indices{};
    const std::array<int, 1> updates{42};
    std::array<int, 1> output{0};

    const ov::Shape data_shape{};
    const ov::Shape indices_shape{1, 0};
    const ov::Shape updates_shape{1};

    ov::reference::scatterNdUpdate(input_data.data(),
                                   indices.data(),
                                   updates.data(),
                                   output.data(),
                                   data_shape,
                                   indices_shape,
                                   updates_shape);

    EXPECT_EQ(output[0], 42);
}

TEST(ReferenceGatherND, ScatterNDUpdateValidAndBoundaryControls) {
    const std::array<int, 6> input_data{1, 2, 3, 4, 5, 6};
    const std::array<int64_t, 2> slice_indices{-1, 0};
    const std::array<int, 6> slice_updates{10, 20, 30, 40, 50, 60};
    std::array<int, 6> output{};

    ov::reference::scatterNdUpdate(input_data.data(),
                                   slice_indices.data(),
                                   slice_updates.data(),
                                   output.data(),
                                   ov::Shape{2, 3},
                                   ov::Shape{2, 1},
                                   ov::Shape{2, 3});
    EXPECT_EQ(output, (std::array<int, 6>{40, 50, 60, 10, 20, 30}));

    ov::reference::scatterNdUpdate(input_data.data(),
                                   slice_indices.data(),
                                   slice_updates.data(),
                                   output.data(),
                                   ov::Shape{2, 3},
                                   ov::Shape{2, 1},
                                   ov::Shape{2, 3},
                                   ov::op::v15::ScatterNDUpdate::Reduction::SUM);
    EXPECT_EQ(output, (std::array<int, 6>{41, 52, 63, 14, 25, 36}));

    const std::array<int, 4> vec_data{1, 2, 3, 4};
    const std::array<int64_t, 1> vec_idx{-4};
    const std::array<int, 1> vec_upd{99};
    std::array<int, 4> vec_out{};
    ov::reference::scatterNdUpdate(vec_data.data(),
                                   vec_idx.data(),
                                   vec_upd.data(),
                                   vec_out.data(),
                                   ov::Shape{4},
                                   ov::Shape{1},
                                   ov::Shape{});
    EXPECT_EQ(vec_out, (std::array<int, 4>{99, 2, 3, 4}));

    ov::reference::scatterNdUpdate(vec_data.data(),
                                   static_cast<const int64_t*>(nullptr),
                                   static_cast<const int*>(nullptr),
                                   vec_out.data(),
                                   ov::Shape{4},
                                   ov::Shape{0, 1},
                                   ov::Shape{0});
    EXPECT_EQ(vec_out, (std::array<int, 4>{1, 2, 3, 4}));

    const std::array<int64_t, 1> min_idx{std::numeric_limits<int64_t>::min()};
    EXPECT_THROW(ov::reference::scatterNdUpdate(vec_data.data(),
                                                min_idx.data(),
                                                vec_upd.data(),
                                                vec_out.data(),
                                                ov::Shape{4},
                                                ov::Shape{1},
                                                ov::Shape{1}),
                 ov::Exception);
}

TEST(ReferenceGatherND, ScatterNDUpdateRank0IndicesRejected) {
    const std::array<int, 2> input_data{10, 20};
    const std::array<int64_t, 1> indices{0};
    const std::array<int, 2> updates{42, 43};
    std::array<int, 2> output{0, 0};

    EXPECT_THROW(ov::reference::scatterNdUpdate(input_data.data(),
                                                indices.data(),
                                                updates.data(),
                                                output.data(),
                                                ov::Shape{2},
                                                ov::Shape{},
                                                ov::Shape{2}),
                 ov::Exception);
}

TEST(ReferenceGatherND, ScatterNDUpdateIndicesLastDimExceedsDataRankRejected) {
    const std::array<int, 2> input_data{10, 20};
    const std::array<int64_t, 3> indices{0, 0, 0};
    const std::array<int, 1> updates{42};
    std::array<int, 2> output{0, 0};

    EXPECT_THROW(ov::reference::scatterNdUpdate(input_data.data(),
                                                indices.data(),
                                                updates.data(),
                                                output.data(),
                                                ov::Shape{2},
                                                ov::Shape{1, 3},
                                                ov::Shape{1}),
                 ov::Exception);

    EXPECT_THROW(ov::reference::scatterNdUpdate(input_data.data(),
                                                indices.data(),
                                                updates.data(),
                                                output.data(),
                                                ov::Shape{},
                                                ov::Shape{1, 1},
                                                ov::Shape{1}),
                 ov::Exception);
}

TEST(ReferenceGatherND, ScatterNDUpdateUpdatesElementCountMismatchRejected) {
    const std::array<int, 8> input_data{0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<int64_t, 2> indices{0, 1};
    const std::array<int, 1> short_updates{42};
    const std::array<int, 9> long_updates{0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::array<int, 8> output{};

    EXPECT_THROW(ov::reference::scatterNdUpdate(input_data.data(),
                                                indices.data(),
                                                short_updates.data(),
                                                output.data(),
                                                ov::Shape{2, 4},
                                                ov::Shape{2, 1},
                                                ov::Shape{1}),
                 ov::Exception);

    EXPECT_THROW(ov::reference::scatterNdUpdate(input_data.data(),
                                                indices.data(),
                                                long_updates.data(),
                                                output.data(),
                                                ov::Shape{2, 4},
                                                ov::Shape{2, 1},
                                                ov::Shape{9}),
                 ov::Exception);

    EXPECT_THROW(ov::reference::scatterNdUpdate(static_cast<const int*>(nullptr),
                                                indices.data(),
                                                short_updates.data(),
                                                static_cast<int*>(nullptr),
                                                ov::Shape{2, 0},
                                                ov::Shape{2, 1},
                                                ov::Shape{1}),
                 ov::Exception);
}

TEST(ReferenceGatherND, ScatterNDUpdateElementCountOverflowRejected) {
    // None of the shapes below can describe an existing buffer, because its element count does not fit into
    // size_t. Every call must throw before indices, updates or out are accessed, so null pointers are passed
    // for them. data and out are valid for the first two calls, whose remaining shapes only need a rejection.
    const auto* no_data = static_cast<const int*>(nullptr);
    const auto* no_indices = static_cast<const int64_t*>(nullptr);
    const auto* no_updates = static_cast<const int*>(nullptr);
    auto* no_out = static_cast<int*>(nullptr);
    const std::array<int, 6> data{1, 2, 3, 4, 5, 6};
    std::array<int, 6> out{};

    // The element count of updatesShape does not fit into size_t.
    EXPECT_THROW(ov::reference::scatterNdUpdate(data.data(),
                                                no_indices,
                                                no_updates,
                                                out.data(),
                                                ov::Shape{2, 3},
                                                ov::Shape{0, 1},
                                                ov::Shape{half_range, half_range}),
                 ov::Exception);
    // The number of updates does not fit into size_t.
    EXPECT_THROW(ov::reference::scatterNdUpdate(data.data(),
                                                no_indices,
                                                no_updates,
                                                out.data(),
                                                ov::Shape{2, 3},
                                                ov::Shape{half_range, half_range, 1},
                                                ov::Shape{0, 3}),
                 ov::Exception);
    // The element count of the update chunk does not fit into size_t.
    EXPECT_THROW(ov::reference::scatterNdUpdate(no_data,
                                                no_indices,
                                                no_updates,
                                                no_out,
                                                ov::Shape{2, half_range, half_range},
                                                ov::Shape{1, 1},
                                                ov::Shape{0}),
                 ov::Exception);
    // The element count of dataShape does not fit into size_t.
    EXPECT_THROW(ov::reference::scatterNdUpdate(no_data,
                                                no_indices,
                                                no_updates,
                                                no_out,
                                                ov::Shape{half_range, half_range},
                                                ov::Shape{1, 2},
                                                ov::Shape{1}),
                 ov::Exception);
    // The element count of indicesShape does not fit into size_t while the number of updates alone does.
    EXPECT_THROW(ov::reference::scatterNdUpdate(no_data,
                                                no_indices,
                                                no_updates,
                                                no_out,
                                                ov::Shape{2, 3, 4},
                                                ov::Shape{std::numeric_limits<size_t>::max(), 2},
                                                ov::Shape{std::numeric_limits<size_t>::max(), 3}),
                 ov::Exception);
}

TEST(ReferenceGatherND, ScatterNDUpdateEvaluateValidDynamicControl) {
    auto model = make_dynamic_scatter_nd_model<ov::op::v3::ScatterNDUpdate>();
    ov::Tensor data(ov::element::f32, ov::Shape{2, 2});
    auto* d = data.data<float>();
    d[0] = 1.0f;
    d[1] = 2.0f;
    d[2] = 3.0f;
    d[3] = 4.0f;
    ov::Tensor indices(ov::element::i64, ov::Shape{1, 2});
    indices.data<int64_t>()[0] = 1;
    indices.data<int64_t>()[1] = 0;
    ov::Tensor updates(ov::element::f32, ov::Shape{1});
    updates.data<float>()[0] = 99.0f;

    ov::TensorVector outputs{ov::Tensor(ov::element::f32, ov::Shape{2, 2})};
    ASSERT_TRUE(model->evaluate(outputs, ov::TensorVector{data, indices, updates}));
    ASSERT_EQ(outputs[0].get_shape(), (ov::Shape{2, 2}));
    const auto* out = outputs[0].data<const float>();
    EXPECT_FLOAT_EQ(out[0], 1.0f);
    EXPECT_FLOAT_EQ(out[1], 2.0f);
    EXPECT_FLOAT_EQ(out[2], 99.0f);
    EXPECT_FLOAT_EQ(out[3], 4.0f);

    auto loop_model = make_loop_dynamic_rank_scatter_model(false);
    ASSERT_TRUE(ov::pass::ConstantFolding().run_on_model(loop_model));
    auto folded =
        std::dynamic_pointer_cast<ov::op::v0::Constant>(loop_model->get_results().at(0)->get_input_node_shared_ptr(0));
    ASSERT_NE(folded, nullptr);
    EXPECT_EQ(folded->get_shape(), (ov::Shape{1}));
    EXPECT_EQ(folded->cast_vector<float>(), (std::vector<float>{99.0f}));
}

TEST(ReferenceGatherND, ScatterNDUpdateEvaluateRejectsInvalidDynamicShapes) {
    auto run_eval = [](const std::shared_ptr<ov::Model>& model,
                       const ov::Shape& data_shape,
                       const ov::Shape& indices_shape,
                       const ov::Shape& updates_shape) {
        ov::Tensor data(ov::element::f32, data_shape);
        ov::Tensor indices(ov::element::i64, indices_shape);
        ov::Tensor updates(ov::element::f32, updates_shape);
        if (indices.get_size() > 0) {
            std::fill_n(indices.data<int64_t>(), indices.get_size(), int64_t{0});
        }
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, ov::Shape{1})};
        model->evaluate(outputs, ov::TensorVector{data, indices, updates});
    };

    auto model_v3 = make_dynamic_scatter_nd_model<ov::op::v3::ScatterNDUpdate>();
    auto model_v15 = make_dynamic_scatter_nd_model<ov::op::v15::ScatterNDUpdate>();
    for (const auto& model : {model_v3, model_v15}) {
        EXPECT_THROW(run_eval(model, ov::Shape{}, ov::Shape{1, 0}, ov::Shape{1}), ov::Exception);
        EXPECT_THROW(run_eval(model, ov::Shape{2}, ov::Shape{}, ov::Shape{2}), ov::Exception);
        EXPECT_THROW(run_eval(model, ov::Shape{2}, ov::Shape{1, 3}, ov::Shape{1}), ov::Exception);
        EXPECT_THROW(run_eval(model, ov::Shape{2, 4}, ov::Shape{2, 1}, ov::Shape{1}), ov::Exception);
    }

    auto loop_model = make_loop_dynamic_rank_scatter_model(true);
    EXPECT_THROW(ov::pass::ConstantFolding().run_on_model(loop_model), ov::Exception);
}
