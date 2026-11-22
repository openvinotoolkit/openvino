// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {
using ov::test::InputShape;

// ScatterElementsUpdate fed by a Broadcast or Tile of the index tensor: cases the row-reduce kernel
// serves, plus two where the reference kernel is used, all checked for correctness.
enum class RowReduceCase {
    NumpyV3,             // opset3 Broadcast([N,1] -> [N,C], NUMPY), SUM: row-reduce kernel expected
    NumpyV1,             // opset1 Broadcast([N,1] -> [N,C], NUMPY), SUM: row-reduce kernel expected
    ExplicitIdentity,    // Broadcast([N,1] -> [N,C], EXPLICIT, axes_mapping {0,1}), SUM: row-reduce kernel expected
    Explicit1D,          // Broadcast([N] -> [N,C], EXPLICIT, axes_mapping {0}), SUM: row-reduce kernel expected
    TilePerRow,          // Tile([N,1], repeats {1,C}), SUM: row-reduce kernel expected
    MeanReduction,       // Broadcast([N,1] -> [N,C], NUMPY), MEAN: row-reduce kernel expected
    MinReduction,        // Broadcast([N,1] -> [N,C], NUMPY), MIN: row-reduce kernel expected
    MaxReduction,        // Broadcast([N,1] -> [N,C], NUMPY), MAX: row-reduce kernel expected
    SumNoInitVal,        // Broadcast([N,1] -> [N,C], NUMPY), SUM, use_init_val=false: row-reduce kernel expected
    BroadcastPerColumn,  // Broadcast([1,C] -> [N,C], NUMPY): index varies across the row, reference kernel
    Rank4Broadcast,      // Broadcast([N,1,1,1] -> [N,C,1,1], NUMPY), SUM: row-reduce kernel expected
    Rank3Broadcast,      // Broadcast([N,1,1] -> [N,C,H], NUMPY), SUM: reference kernel (Y != 1)
};

class ScatterElementsUpdateRowReduce : public testing::WithParamInterface<RowReduceCase>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RowReduceCase>& obj) {
        switch (obj.param) {
        case RowReduceCase::NumpyV3:
            return "NumpyV3";
        case RowReduceCase::NumpyV1:
            return "NumpyV1";
        case RowReduceCase::ExplicitIdentity:
            return "ExplicitIdentity";
        case RowReduceCase::Explicit1D:
            return "Explicit1D";
        case RowReduceCase::TilePerRow:
            return "TilePerRow";
        case RowReduceCase::MeanReduction:
            return "MeanReduction";
        case RowReduceCase::MinReduction:
            return "MinReduction";
        case RowReduceCase::MaxReduction:
            return "MaxReduction";
        case RowReduceCase::SumNoInitVal:
            return "SumNoInitVal";
        case RowReduceCase::BroadcastPerColumn:
            return "BroadcastPerColumn";
        case RowReduceCase::Rank4Broadcast:
            return "Rank4Broadcast";
        case RowReduceCase::Rank3Broadcast:
            return "Rank3Broadcast";
        }
        return "Unknown";
    }

    static bool fast_path_expected(RowReduceCase row_reduce_case) {
        return row_reduce_case != RowReduceCase::BroadcastPerColumn && row_reduce_case != RowReduceCase::Rank3Broadcast;
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        function = init_subgraph(GetParam());

        std::vector<InputShape> input_shapes_vec;
        const auto shapes = input_shapes(GetParam());
        input_shapes_vec.reserve(shapes.size());
        for (const auto& shape : shapes) {
            input_shapes_vec.emplace_back(ov::PartialShape(shape), std::vector<ov::Shape>{shape});
        }
        init_input_shapes(input_shapes_vec);

        // Integer-valued f16 inputs keep the f16 storage and the kernels' fixed-point accumulation exact.
        abs_threshold = 1e-2F;
        rel_threshold = 1e-2F;
    }

    static std::vector<std::vector<std::size_t>> input_shapes(RowReduceCase row_reduce_case) {
        if (row_reduce_case == RowReduceCase::BroadcastPerColumn) {
            return {{8, 16}, {1, 16}, {8, 16}};
        }
        if (row_reduce_case == RowReduceCase::Explicit1D) {
            return {{64, 1000}, {96}, {96, 1000}};
        }
        if (row_reduce_case == RowReduceCase::Rank4Broadcast) {
            return {{64, 1000, 1, 1}, {96, 1, 1, 1}, {96, 1000, 1, 1}};
        }
        if (row_reduce_case == RowReduceCase::Rank3Broadcast) {
            return {{64, 10, 4}, {96, 1, 1}, {96, 10, 4}};
        }
        return {{64, 1000}, {96, 1}, {96, 1000}};
    }

    static std::shared_ptr<ov::Model> init_subgraph(RowReduceCase row_reduce_case) {
        const auto shapes = input_shapes(row_reduce_case);
        const auto& indices_shape = shapes[2];

        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(shapes[0]));
        auto index_src = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape(shapes[1]));
        auto updates = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape(shapes[2]));

        std::vector<int32_t> target_dims;
        target_dims.reserve(indices_shape.size());
        for (const auto dim : indices_shape) {
            target_dims.push_back(static_cast<int32_t>(dim));
        }
        auto target_shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{target_dims.size()}, target_dims);

        std::shared_ptr<ov::Node> indices;
        if (row_reduce_case == RowReduceCase::NumpyV1) {
            indices = std::make_shared<ov::op::v1::Broadcast>(index_src, target_shape, ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY));
        } else if (row_reduce_case == RowReduceCase::ExplicitIdentity) {
            auto axes_mapping = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {0, 1});
            indices = std::make_shared<ov::op::v3::Broadcast>(index_src, target_shape, axes_mapping, ov::op::BroadcastType::EXPLICIT);
        } else if (row_reduce_case == RowReduceCase::Explicit1D) {
            auto axes_mapping = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {0});
            indices = std::make_shared<ov::op::v3::Broadcast>(index_src, target_shape, axes_mapping, ov::op::BroadcastType::EXPLICIT);
        } else if (row_reduce_case == RowReduceCase::TilePerRow) {
            std::vector<int64_t> repeats(indices_shape.size(), 1);
            repeats.back() = static_cast<int64_t>(indices_shape.back());
            auto repeats_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{repeats.size()}, repeats);
            indices = std::make_shared<ov::op::v0::Tile>(index_src, repeats_shape);
        } else {
            indices = std::make_shared<ov::op::v3::Broadcast>(index_src, target_shape, ov::op::BroadcastType::NUMPY);
        }

        using Reduction = ov::op::v12::ScatterElementsUpdate::Reduction;
        Reduction mode = Reduction::SUM;
        bool use_init_val = true;
        if (row_reduce_case == RowReduceCase::MeanReduction) {
            mode = Reduction::MEAN;
        } else if (row_reduce_case == RowReduceCase::MinReduction) {
            mode = Reduction::MIN;
        } else if (row_reduce_case == RowReduceCase::MaxReduction) {
            mode = Reduction::MAX;
        } else if (row_reduce_case == RowReduceCase::SumNoInitVal) {
            use_init_val = false;
        }

        auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto seu = std::make_shared<ov::op::v12::ScatterElementsUpdate>(data, indices, updates, axes, mode, use_init_val);

        auto model = std::make_shared<ov::Model>(ov::OutputVector{seu}, ov::ParameterVector{data, index_src, updates}, "ScatterElementsUpdateRowReduce");
        model->get_parameters()[0]->set_friendly_name("data");
        model->get_parameters()[1]->set_friendly_name("indices");
        model->get_parameters()[2]->set_friendly_name("updates");
        return model;
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& func_inputs = function->inputs();

        const auto rows = target_input_static_shapes[0][0];
        auto indices_tensor = ov::Tensor(func_inputs[1].get_element_type(), target_input_static_shapes[1]);
        auto* indices_data = indices_tensor.data<int32_t>();
        for (size_t i = 0; i < indices_tensor.get_size(); ++i) {
            const auto dest = static_cast<int32_t>(i % rows);
            indices_data[i] = (i % 3 == 0) ? -dest : dest;
        }
        inputs.emplace(func_inputs[1].get_node_shared_ptr(), std::move(indices_tensor));

        const auto fill_small_ints = [&](size_t input_idx, int offset, size_t modulus) {
            auto tensor = ov::Tensor(func_inputs[input_idx].get_element_type(), target_input_static_shapes[input_idx]);
            auto* data_ptr = tensor.data<ov::float16>();
            for (size_t i = 0; i < tensor.get_size(); ++i) {
                data_ptr[i] = static_cast<ov::float16>(static_cast<int>(i % modulus) - offset);
            }
            inputs.emplace(func_inputs[input_idx].get_node_shared_ptr(), std::move(tensor));
        };
        fill_small_ints(0, 6, 13);
        fill_small_ints(2, 3, 7);
    }

    void validate() override {
        ov::test::SubgraphBaseTest::validate();

        // Kernel selection is visible in the runtime graph: only the cases the row-reduce kernel can serve
        // report it in the implementation info.
        const auto runtime_model = compiledModel.get_runtime_model();
        ASSERT_NE(runtime_model, nullptr);
        const auto nodes = ov::test::GetNodesWithTypes(runtime_model, {"ScatterElementsUpdate", "scatter_elements_update"});
        ASSERT_EQ(nodes.size(), 1U);
        const auto& rt_info = nodes.front()->get_rt_info();
        const auto impl_it = rt_info.find(ov::exec_model_info::IMPL_TYPE);
        ASSERT_NE(impl_it, rt_info.end());
        const auto& implementation = impl_it->second.as<std::string>();
        EXPECT_EQ(implementation.find("row_reduce") != std::string::npos, fast_path_expected(GetParam())) << implementation;
    }
};

TEST_P(ScatterElementsUpdateRowReduce, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ScatterElementsUpdateRowReduce,
                         ScatterElementsUpdateRowReduce,
                         ::testing::Values(RowReduceCase::NumpyV3,
                                           RowReduceCase::NumpyV1,
                                           RowReduceCase::ExplicitIdentity,
                                           RowReduceCase::Explicit1D,
                                           RowReduceCase::TilePerRow,
                                           RowReduceCase::MeanReduction,
                                           RowReduceCase::MinReduction,
                                           RowReduceCase::MaxReduction,
                                           RowReduceCase::SumNoInitVal,
                                           RowReduceCase::BroadcastPerColumn,
                                           RowReduceCase::Rank4Broadcast,
                                           RowReduceCase::Rank3Broadcast),
                         ScatterElementsUpdateRowReduce::getTestCaseName);
}  // namespace
