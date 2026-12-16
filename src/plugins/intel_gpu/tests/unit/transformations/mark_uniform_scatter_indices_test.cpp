// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/mark_uniform_scatter_indices.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/pass/manager.hpp"

using namespace ov::intel_gpu;

namespace {

using Reduction = ov::op::v12::ScatterElementsUpdate::Reduction;

std::vector<int32_t> as_i32(const std::vector<int64_t>& values) {
    return std::vector<int32_t>(values.begin(), values.end());
}

std::shared_ptr<ov::Node> make_v3_broadcast(const std::shared_ptr<ov::op::v0::Parameter>& param, const std::vector<int64_t>& dst, ov::op::BroadcastType mode) {
    auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{dst.size()}, as_i32(dst));
    if (mode == ov::op::BroadcastType::EXPLICIT) {
        std::vector<int64_t> mapping(dst.size());
        for (size_t d = 0; d < mapping.size(); ++d) {
            mapping[d] = static_cast<int64_t>(d);
        }
        auto axes_mapping = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{mapping.size()}, as_i32(mapping));
        return std::make_shared<ov::op::v3::Broadcast>(param, target, axes_mapping, mode);
    }
    return std::make_shared<ov::op::v3::Broadcast>(param, target, mode);
}

struct MarkUniformScatterIndicesCase {
    std::string name;
    ov::PartialShape src_shape;
    ov::PartialShape data_shape;
    ov::PartialShape updates_shape;
    std::function<std::shared_ptr<ov::Node>(const std::shared_ptr<ov::op::v0::Parameter>&, const std::shared_ptr<ov::op::v0::Parameter>&)> make_indices;
    int64_t axis = 0;
    Reduction reduction = Reduction::SUM;
    bool expected_mark = true;
};

class MarkUniformScatterIndicesTest : public testing::TestWithParam<MarkUniformScatterIndicesCase> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<MarkUniformScatterIndicesCase>& info) {
        return info.param.name;
    }
};

TEST_P(MarkUniformScatterIndicesTest, MarksUniformIndices) {
    const auto& cfg = GetParam();
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, cfg.data_shape);
    auto idx_src = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, cfg.src_shape);
    auto updates = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, cfg.updates_shape);
    auto indices = cfg.make_indices(idx_src, updates);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {cfg.axis});
    auto scatter = std::make_shared<ov::op::v12::ScatterElementsUpdate>(data, indices, updates, axis, cfg.reduction, true);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{scatter}, ov::ParameterVector{data, idx_src, updates});

    ov::pass::Manager manager;
    manager.register_pass<MarkUniformScatterIndices>();
    manager.run_passes(model);
    EXPECT_EQ(scatter->get_rt_info().count(SCATTER_UNIFORM_INDICES_KEY), cfg.expected_mark ? 1U : 0U);

    // Second run preserves the same annotation.
    manager.run_passes(model);
    EXPECT_EQ(scatter->get_rt_info().count(SCATTER_UNIFORM_INDICES_KEY), cfg.expected_mark ? 1U : 0U);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         MarkUniformScatterIndicesTest,
                         ::testing::ValuesIn(std::vector<MarkUniformScatterIndicesCase>{
                             {"v1_numpy_column",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                                  return std::make_shared<ov::op::v1::Broadcast>(param, target, ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY));
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"v3_numpy_column",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"v3_numpy_unit_source",
                              {1, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"v3_bidirectional",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::BIDIRECTIONAL);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"v3_explicit_identity",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::EXPLICIT);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"v3_pdpd_axis_0",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, ov::op::BroadcastModeSpec(ov::op::BroadcastType::PDPD, 0));
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"v3_explicit_1d_to_2d_axis_0",
                              {10},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                                  auto axis_0 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{0});
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, axis_0, ov::op::BroadcastType::EXPLICIT);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"convert_wrapping_broadcast",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto bcast = make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                                  return std::make_shared<ov::op::v0::Convert>(bcast, ov::element::i32);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"tile_column",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, 4});
                                  return std::make_shared<ov::op::v0::Tile>(param, repeats);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"tile_rank_expanding_axis_1",
                              {10, 1},
                              {2, 8, 4},
                              {2, 10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{2, 1, 4});
                                  return std::make_shared<ov::op::v0::Tile>(param, repeats);
                              },
                              1,
                              Reduction::SUM,
                              true},
                             {"tile_rank_expanding_varies_along_non_scatter",
                              {4},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{10, 1});
                                  return std::make_shared<ov::op::v0::Tile>(param, repeats);
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"negative_axis_feature",
                              {1, 4},
                              {10, 8},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                              },
                              -1,
                              Reduction::PROD,
                              true},
                             {"dynamic_source_shape",
                              {ov::Dimension::dynamic(), 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"dynamic_numpy_both_shapes",
                              {ov::Dimension::dynamic(), 1},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              [](const auto& param, const auto& updates) {
                                  auto target = std::make_shared<ov::op::v3::ShapeOf>(updates, ov::element::i32);
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"dynamic_numpy_1d_to_2d_axis_1",
                              {ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              [](const auto& param, const auto& updates) {
                                  auto target = std::make_shared<ov::op::v3::ShapeOf>(updates, ov::element::i32);
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, ov::op::BroadcastType::NUMPY);
                              },
                              1,
                              Reduction::MEAN,
                              true},
                             {"dynamic_explicit_1d_to_2d_axis_0",
                              {ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              [](const auto& param, const auto& updates) {
                                  auto target = std::make_shared<ov::op::v3::ShapeOf>(updates, ov::element::i32);
                                  auto axis_0 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{0});
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, axis_0, ov::op::BroadcastType::EXPLICIT);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"dynamic_tile_column",
                              {ov::Dimension::dynamic(), 1},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              [](const auto& param, const auto& updates) {
                                  auto repeats = std::make_shared<ov::op::v3::ShapeOf>(updates, ov::element::i64);
                                  return std::make_shared<ov::op::v0::Tile>(param, repeats);
                              },
                              0,
                              Reduction::SUM,
                              true},
                             {"v3_numpy_varies_along_row",
                              {1, 4},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"v3_explicit_mapped_to_column_axis",
                              {4},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                                  auto axis_1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{1});
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, axis_1, ov::op::BroadcastType::EXPLICIT);
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"v3_pdpd_axis_1_varies_along_row",
                              {4, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, ov::op::BroadcastModeSpec(ov::op::BroadcastType::PDPD, 1));
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"tile_varies_along_row",
                              {1, 4},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{10, 1});
                                  return std::make_shared<ov::op::v0::Tile>(param, repeats);
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"dynamic_non_scatter_dim_not_marked",
                              {1, ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              {ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                              [](const auto& param, const auto& updates) {
                                  auto target = std::make_shared<ov::op::v3::ShapeOf>(updates, ov::element::i32);
                                  return std::make_shared<ov::op::v3::Broadcast>(param, target, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"dynamic_rank_source_not_marked",
                              ov::PartialShape::dynamic(),
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"plain_parameter",
                              {10, 4},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) -> std::shared_ptr<ov::Node> {
                                  return param;
                              },
                              0,
                              Reduction::SUM,
                              false},
                             {"reduction_none_not_marked",
                              {10, 1},
                              {8, 4},
                              {10, 4},
                              [](const auto& param, const auto& /*updates*/) {
                                  return make_v3_broadcast(param, {10, 4}, ov::op::BroadcastType::NUMPY);
                              },
                              0,
                              Reduction::NONE,
                              false},
                         }),
                         MarkUniformScatterIndicesTest::get_test_case_name);

}  // namespace
