// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/scatter_elements_update.hpp"

#include <algorithm>

#include "common_test_utils/test_constants.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"

namespace {
using ov::test::ScatterElementsUpdate12LayerTest;
using ov::test::ScatterElementsUpdateLayerTest;

// Without an explicit inference precision, the GPU test config selects f32 and the plugin converts the bf16 model to f32.
class ScatterElementsUpdate12LayerTestBF16GPU : public ScatterElementsUpdate12LayerTest {
protected:
    void SetUp() override {
        ScatterElementsUpdate12LayerTest::SetUp();
        const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
        if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::BF16) == capabilities.end()) {
            GTEST_SKIP() << "Device does not support BF16";
        }
        configuration.insert(ov::hint::inference_precision(ov::element::bf16));
    }

    void validate() override {
        ScatterElementsUpdate12LayerTest::validate();
        const auto runtime_model = compiledModel.get_runtime_model();
        const auto& ops = runtime_model->get_ordered_ops();
        const auto scatter = std::find_if(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& op) {
            return op->get_rt_info().at("layerType").as<std::string>() == "scatter_elements_update";
        });
        ASSERT_NE(scatter, ops.end());
        EXPECT_EQ((*scatter)->get_rt_info().at("runtimePrecision").as<std::string>(), "bf16");
    }
};

TEST_P(ScatterElementsUpdate12LayerTestBF16GPU, Inference) {
    run();
}

// map<inputShape, map<indicesShape, axis>>
std::map<std::vector<size_t>, std::map<std::vector<size_t>, std::vector<int>>> axesShapeInShape {
    {{12}, {{{8}, {0}}}},
    {{10, 12, 15}, {{{1, 2, 4}, {0, 1, 2}}, {{2, 2, 2}, {-1, -2, -3}}}},
    {{15, 9, 8, 12}, {{{1, 2, 2, 2}, {0, 1, 2, 3}}, {{1, 2, 1, 4}, {-1, -2, -3, -4}}}},
    {{9, 9, 8, 8, 11, 10}, {{{1, 2, 1, 2, 1, 2}, {5, -3}}}},
};

// index value should not be random data
const std::vector<std::vector<size_t>> idxValue = {
        {1, 0, 4, 6, 2, 3, 7, 5}
};

const std::vector<ov::element::Type> inputPrecisions = {
        ov::element::f32,
        ov::element::f16,
        ov::element::i32,
};

const std::vector<ov::element::Type> idxPrecisions = {
        ov::element::i32,
        ov::element::i64,
};

std::vector<ov::test::axisShapeInShape> combine_shapes(
    const std::map<std::vector<size_t>, std::map<std::vector<size_t>, std::vector<int>>>& input_shapes) {
    std::vector<ov::test::axisShapeInShape> res_vec;
    for (auto& input_shape : input_shapes) {
        for (auto& item : input_shape.second) {
            for (auto& elt : item.second) {
                res_vec.push_back(ov::test::axisShapeInShape{
                    ov::test::static_shapes_to_test_representation({input_shape.first, item.first}),
                    elt});
            }
        }
    }
    return res_vec;
}

INSTANTIATE_TEST_SUITE_P(
    smoke_ScatterEltsUpdate,
    ScatterElementsUpdateLayerTest,
    ::testing::Combine(::testing::ValuesIn(combine_shapes(axesShapeInShape)),
                       ::testing::ValuesIn(idxValue),
                       ::testing::ValuesIn(inputPrecisions),
                       ::testing::ValuesIn(idxPrecisions),
                       ::testing::Values(ov::test::utils::DEVICE_GPU)),
    ScatterElementsUpdateLayerTest::getTestCaseName);


const std::vector<ov::op::v12::ScatterElementsUpdate::Reduction> reduceModes{
    // Reduction::NONE is omitted intentionally, because v12 with Reduction::NONE is converted to v3,
    // and v3 is already tested by smoke_ScatterEltsUpdate testsuite. It doesn't make sense to test the same code twice.
    // Don't forget to add Reduction::NONE when/if ConvertScatterElementsUpdate12ToScatterElementsUpdate3
    // transformation will be disabled (in common transforamtions pipeline or for GPU only).
    ov::op::v12::ScatterElementsUpdate::Reduction::SUM,
    ov::op::v12::ScatterElementsUpdate::Reduction::PROD,
    ov::op::v12::ScatterElementsUpdate::Reduction::MIN,
    ov::op::v12::ScatterElementsUpdate::Reduction::MAX,
    ov::op::v12::ScatterElementsUpdate::Reduction::MEAN
};

const std::vector<std::vector<int64_t>> idxWithNegativeValues = {
    {1, 0, 4, 6, 2, 3, 7, 5},
    {-1, 0, -4, -6, -2, -3, -7, -5},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_ScatterEltsUpdate12,
    ScatterElementsUpdate12LayerTest,
    ::testing::Combine(::testing::ValuesIn(combine_shapes(axesShapeInShape)),
                       ::testing::ValuesIn(idxWithNegativeValues),
                       ::testing::ValuesIn(reduceModes),
                       ::testing::ValuesIn({true, false}),
                       ::testing::Values(inputPrecisions[0]),
                       ::testing::Values(idxPrecisions[0]),
                       ::testing::Values(ov::test::utils::DEVICE_GPU)),
    ScatterElementsUpdate12LayerTest::getTestCaseName);

const std::map<std::vector<size_t>, std::map<std::vector<size_t>, std::vector<int>>> batch1100Shapes {
    {{1100, 4, 1, 1}, {{{1100, 1, 1, 1}, {1}}}},
};

const std::vector<std::vector<int64_t>> batch1100Indices = {
    std::vector<int64_t>(1100, 0),
    std::vector<int64_t>(1100, 1),
};

INSTANTIATE_TEST_SUITE_P(smoke_lws_constraint_batch1100_ScatterEltsUpdate12,
                         ScatterElementsUpdate12LayerTest,
                         ::testing::Combine(::testing::ValuesIn(combine_shapes(batch1100Shapes)),
                                            ::testing::ValuesIn(batch1100Indices),
                                            ::testing::ValuesIn(reduceModes),
                                            ::testing::Values(true),
                                            ::testing::Values(inputPrecisions[0]),
                                            ::testing::Values(idxPrecisions[0]),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         ScatterElementsUpdate12LayerTest::getTestCaseName);

// Derived from ScatterElementsUpdate12LayerTest to feed indices from a Broadcast or Tile of a
// Parameter (a Constant would be folded before MarkUniformScatterIndices runs) and verify kernel selection.
class ScatterElementsUpdate12RowReduceBase : public ScatterElementsUpdate12LayerTest {
protected:
    virtual std::shared_ptr<ov::Node> make_indices_producer(const std::shared_ptr<ov::op::v0::Parameter>& index_src,
                                                            const std::shared_ptr<ov::op::v0::Parameter>& updates_param,
                                                            const ov::Shape& target_shape,
                                                            const ov::Shape& src_shape) const = 0;

    virtual bool expect_row_reduce() const {
        return true;
    }

    void SetUp() override {
        ScatterElementsUpdate12LayerTest::SetUp();

        const auto& params = GetParam();
        OPENVINO_ASSERT(std::get<1>(params) == std::vector<int64_t>{0}, "The indices are built from a Parameter, the value is not used");
        const int axis = std::get<1>(std::get<0>(params));
        const auto indices_type = std::get<5>(params);
        const auto& indices_dyn_shape = inputDynamicShapes.at(1);
        const size_t rank = static_cast<size_t>(indices_dyn_shape.rank().get_length());
        m_norm_axis = static_cast<size_t>(axis < 0 ? axis + static_cast<int>(rank) : axis);
        const size_t varying_axis = expect_row_reduce() ? m_norm_axis : (m_norm_axis + 1) % rank;

        ov::PartialShape src_dyn_shape(std::vector<ov::Dimension>(rank, ov::Dimension(1)));
        src_dyn_shape[varying_axis] = indices_dyn_shape[varying_axis];

        std::vector<ov::Shape> src_static_shapes;
        src_static_shapes.reserve(targetStaticShapes.size());
        for (const auto& static_shapes : targetStaticShapes) {
            ov::Shape src_shape(rank, 1);
            src_shape[varying_axis] = static_shapes.at(1)[varying_axis];
            src_static_shapes.push_back(std::move(src_shape));
        }

        const auto updates_param = function->get_parameters().at(1);
        auto indices_param = std::make_shared<ov::op::v0::Parameter>(indices_type, src_dyn_shape);
        auto indices_node = make_indices_producer(indices_param, updates_param, targetStaticShapes.at(0).at(1), src_static_shapes.at(0));

        auto scatter = function->get_result()->get_input_node_shared_ptr(0);
        scatter->input(1).replace_source_output(indices_node);
        function->add_parameters({indices_param});
        function->validate_nodes_and_infer_types();

        init_input_shapes({ov::test::InputShape{src_dyn_shape, std::move(src_static_shapes)}});
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        ScatterElementsUpdate12LayerTest::generate_inputs(target_input_static_shapes);

        const size_t axis_size = target_input_static_shapes.at(0).at(m_norm_axis);
        const auto& idx_param = function->get_parameters().back();
        auto idx_tensor = ov::Tensor(idx_param->get_element_type(), target_input_static_shapes.back());
        const auto fill_indices = [&](auto* ptr) {
            using T = std::remove_pointer_t<decltype(ptr)>;
            for (size_t i = 0; i < idx_tensor.get_size(); ++i) {
                const auto dest = static_cast<int64_t>((i == 1) ? 0 : (i % axis_size));
                ptr[i] = static_cast<T>((i % 3 == 0 && dest != 0) ? -dest : dest);
            }
        };
        if (idx_param->get_element_type() == ov::element::i64) {
            fill_indices(idx_tensor.data<int64_t>());
        } else {
            fill_indices(idx_tensor.data<int32_t>());
        }
        inputs[idx_param] = std::move(idx_tensor);
    }

    void validate() override {
        ScatterElementsUpdate12LayerTest::validate();

        const auto runtime_model = compiledModel.get_runtime_model();
        ASSERT_NE(runtime_model, nullptr);
        const auto nodes = ov::test::GetNodesWithTypes(runtime_model, {"ScatterElementsUpdate", "scatter_elements_update"});
        ASSERT_EQ(nodes.size(), 1U);
        const auto& rt_info = nodes.front()->get_rt_info();
        const auto impl_it = rt_info.find(ov::exec_model_info::IMPL_TYPE);
        ASSERT_NE(impl_it, rt_info.end());
        const auto& implementation = impl_it->second.as<std::string>();
        EXPECT_EQ(implementation.find("row_reduce") != std::string::npos, expect_row_reduce()) << implementation;
    }

private:
    size_t m_norm_axis = 0;
};

class ScatterElementsUpdate12RowReduceBroadcastTest : public ScatterElementsUpdate12RowReduceBase {
protected:
    std::shared_ptr<ov::Node> make_indices_producer(const std::shared_ptr<ov::op::v0::Parameter>& index_src,
                                                    const std::shared_ptr<ov::op::v0::Parameter>& updates_param,
                                                    const ov::Shape& target_shape,
                                                    const ov::Shape& /*src_shape*/) const override {
        if (updates_param->get_partial_shape().is_dynamic()) {
            auto target_shape_node = std::make_shared<ov::op::v3::ShapeOf>(updates_param, ov::element::i32);
            return std::make_shared<ov::op::v3::Broadcast>(index_src, target_shape_node, ov::op::BroadcastType::NUMPY);
        }
        std::vector<int32_t> target_dims(target_shape.begin(), target_shape.end());
        auto target_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{target_dims.size()}, target_dims);
        return std::make_shared<ov::op::v3::Broadcast>(index_src, target_const, ov::op::BroadcastType::NUMPY);
    }
};

class ScatterElementsUpdate12RowReduceTileTest : public ScatterElementsUpdate12RowReduceBase {
protected:
    std::shared_ptr<ov::Node> make_indices_producer(const std::shared_ptr<ov::op::v0::Parameter>& index_src,
                                                    const std::shared_ptr<ov::op::v0::Parameter>& /*updates_param*/,
                                                    const ov::Shape& target_shape,
                                                    const ov::Shape& src_shape) const override {
        std::vector<int64_t> repeats(target_shape.size(), 1);
        for (size_t d = 0; d < target_shape.size(); ++d) {
            repeats[d] = static_cast<int64_t>(target_shape[d] / src_shape[d]);
        }
        auto repeats_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{repeats.size()}, repeats);
        return std::make_shared<ov::op::v0::Tile>(index_src, repeats_const);
    }
};

class ScatterElementsUpdate12NonUniformBroadcastTest : public ScatterElementsUpdate12RowReduceBroadcastTest {
protected:
    bool expect_row_reduce() const override {
        return false;
    }
};

TEST_P(ScatterElementsUpdate12RowReduceBroadcastTest, Inference) {
    run();
}

TEST_P(ScatterElementsUpdate12RowReduceTileTest, Inference) {
    run();
}

TEST_P(ScatterElementsUpdate12NonUniformBroadcastTest, Inference) {
    run();
}

const std::map<std::vector<size_t>, std::map<std::vector<size_t>, std::vector<int>>> rowReduceBroadcastShapes{
    {{8, 32}, {{{6, 32}, {0}}}},
    {{4, 8, 4, 2}, {{{4, 8, 5, 2}, {2}}}},
};

const std::map<std::vector<size_t>, std::map<std::vector<size_t>, std::vector<int>>> rowReduceSingleShape{
    {{8, 32}, {{{6, 32}, {0}}}},
};

const std::vector<std::vector<int64_t>> dummySingleIndex{{0}};

INSTANTIATE_TEST_SUITE_P(smoke_ScatterEltsUpdate12_RowReduce_Broadcast,
                         ScatterElementsUpdate12RowReduceBroadcastTest,
                         ::testing::Combine(::testing::ValuesIn(combine_shapes(rowReduceBroadcastShapes)),
                                            ::testing::ValuesIn(dummySingleIndex),
                                            ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::SUM),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::ValuesIn(idxPrecisions),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         ScatterElementsUpdate12LayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ScatterEltsUpdate12_RowReduce_Tile,
                         ScatterElementsUpdate12RowReduceTileTest,
                         ::testing::Combine(::testing::ValuesIn(combine_shapes(rowReduceSingleShape)),
                                            ::testing::ValuesIn(dummySingleIndex),
                                            ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::SUM),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         ScatterElementsUpdate12LayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ScatterEltsUpdate12_RowReduce_NonUniformFallback,
                         ScatterElementsUpdate12NonUniformBroadcastTest,
                         ::testing::Combine(::testing::ValuesIn(combine_shapes(rowReduceSingleShape)),
                                            ::testing::ValuesIn(dummySingleIndex),
                                            ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::SUM),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         ScatterElementsUpdate12LayerTest::getTestCaseName);

const std::vector<ov::test::axisShapeInShape> rowReduceDynamicShapes{
    {{{{-1, -1}, {{8, 32}, {12, 48}}}, {{-1, -1}, {{6, 32}, {10, 48}}}}, 0},
    {{{{-1, -1, -1}, {{6, 8, 4}, {4, 10, 6}}}, {{-1, -1, -1}, {{6, 5, 4}, {4, 7, 6}}}}, 1},
};

INSTANTIATE_TEST_SUITE_P(smoke_ScatterEltsUpdate12_RowReduce_Dynamic,
                         ScatterElementsUpdate12RowReduceBroadcastTest,
                         ::testing::Combine(::testing::ValuesIn(rowReduceDynamicShapes),
                                            ::testing::ValuesIn(dummySingleIndex),
                                            ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::SUM),
                                            ::testing::Values(true),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         ScatterElementsUpdate12LayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BF16_ScatterEltsUpdate12,
                         ScatterElementsUpdate12LayerTestBF16GPU,
                         ::testing::Combine(::testing::Values(ov::test::axisShapeInShape{ov::test::static_shapes_to_test_representation({{2, 8}, {2, 4}}), 1}),
                                            ::testing::Values(std::vector<int64_t>{-1, 0, -1, 0, 3, 1, 3, 1}),
                                            ::testing::ValuesIn(reduceModes),
                                            ::testing::Bool(),
                                            ::testing::Values(ov::element::bf16),
                                            ::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         ScatterElementsUpdate12LayerTest::getTestCaseName);

// Every update row repeats positions and mixes positive and negative aliases along the scattered axis of size 4.
const std::vector<int64_t> bf16_4d_indices = [] {
    std::vector<int64_t> indices(60);
    for (size_t i = 0; i < indices.size(); ++i) {
        indices[i] = static_cast<int64_t>((i * 5) % 8) - 4;
    }
    return indices;
}();

INSTANTIATE_TEST_SUITE_P(
    smoke_BF16_4D_ScatterEltsUpdate12,
    ScatterElementsUpdate12LayerTestBF16GPU,
    ::testing::Combine(::testing::Values(ov::test::axisShapeInShape{ov::test::static_shapes_to_test_representation({{2, 3, 4, 5}, {2, 3, 2, 5}}), -2}),
                       ::testing::Values(bf16_4d_indices),
                       ::testing::ValuesIn(reduceModes),
                       ::testing::Bool(),
                       ::testing::Values(ov::element::bf16),
                       ::testing::Values(ov::element::i32),
                       ::testing::Values(ov::test::utils::DEVICE_GPU)),
    ScatterElementsUpdate12LayerTest::getTestCaseName);
}  // namespace
