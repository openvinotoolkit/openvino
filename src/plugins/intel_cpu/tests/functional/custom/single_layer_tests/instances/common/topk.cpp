// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/topk.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <sstream>
#include <tuple>

#include "openvino/op/convert.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"

namespace ov::test {
namespace {

using TopKIntegerParams = std::tuple<ov::element::Type,  // data precision
                                     ov::op::TopKMode,
                                     ov::op::TopKSortType,
                                     int64_t,      // axis
                                     InputShape>;  // data shape

// Integer data with negative (signed types) and large unsigned (u8) values, whose order differs from the order of
// the same bytes reinterpreted as f32. All values are distinct, so the expected indices are unambiguous.
class TopKIntegerCPUTest : public testing::WithParamInterface<TopKIntegerParams>,
                           virtual public SubgraphBaseTest,
                           public CPUTestUtils::CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<TopKIntegerParams>& obj) {
        const auto& [type, mode, sort, axis, shape] = obj.param;
        std::ostringstream result;
        result << "prc=" << type << "_mode=" << mode << "_sort=" << sort << "_axis=" << axis
               << "_IS=" << ov::test::utils::partialShape2str({shape.first}) << "_TS=";
        for (const auto& item : shape.second) {
            result << ov::test::utils::vec2str(item) << "_";
        }
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [type, mode, sort, axis, shape] = GetParam();
        init_input_shapes({shape});

        // The reference TopK has no i8 and u8 kernels, so the reference model selects from the data widened to i32
        const bool is_8bit = type == ov::element::i8 || type == ov::element::u8;
        auto make_model = [&](bool widen) {
            auto data = std::make_shared<ov::op::v0::Parameter>(type, inputDynamicShapes.front());
            data->set_friendly_name("data");  // inputs are matched to the reference model by name
            std::shared_ptr<ov::Node> source = data;
            if (widen) {
                source = std::make_shared<ov::op::v0::Convert>(data, ov::element::i32);
            }
            auto k = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {3});
            auto topk = std::make_shared<ov::op::v11::TopK>(source, k, axis, mode, sort, ov::element::i32, true);
            ov::Output<ov::Node> values = topk->output(0);
            if (widen) {
                values = std::make_shared<ov::op::v0::Convert>(values, type);
            }
            return std::make_shared<ov::Model>(ov::OutputVector{values, topk->output(1)},
                                               ov::ParameterVector{data},
                                               "TopK");
        };
        function = make_model(false);
        if (is_8bit) {
            functionRefs = make_model(true);
        }
    }

    void generate_inputs(const std::vector<ov::Shape>& shapes) override {
        inputs.clear();
        const auto data = function->inputs().front();
        const auto type = data.get_element_type();
        ov::Tensor tensor(type, shapes.front());

        std::vector<int> values(tensor.get_size());
        std::iota(values.begin(), values.end(), type == ov::element::u8 ? 0 : -static_cast<int>(values.size() / 2));
        std::shuffle(values.begin(), values.end(), std::mt19937(0));

        auto fill = [&](auto* dst) {
            std::copy(values.begin(), values.end(), dst);
        };
        if (type == ov::element::i8) {
            fill(tensor.data<int8_t>());
        } else if (type == ov::element::u8) {
            fill(tensor.data<uint8_t>());
        } else if (type == ov::element::i32) {
            fill(tensor.data<int32_t>());
        } else {
            fill(tensor.data<int64_t>());
        }
        inputs.insert({data.get_node_shared_ptr(), tensor});
    }
};

TEST_P(TopKIntegerCPUTest, CompareWithRefs) {
    run();
    CheckNumberOfNodesWithType(compiledModel, "TopK", 1);
}

// At most 144 elements, so that the values are distinct for i8 and u8
const std::vector<InputShape> integerShapes = {
    {{}, {{2, 8, 9}}},
    {{-1, -1, -1}, {{2, 8, 9}, {1, 5, 17}}},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_TopK_Integer,
    TopKIntegerCPUTest,
    ::testing::Combine(::testing::Values(ov::element::i8, ov::element::u8, ov::element::i32, ov::element::i64),
                       ::testing::Values(ov::op::TopKMode::MIN, ov::op::TopKMode::MAX),
                       ::testing::Values(ov::op::TopKSortType::SORT_VALUES, ov::op::TopKSortType::SORT_INDICES),
                       ::testing::Values<int64_t>(1, 2),
                       ::testing::ValuesIn(integerShapes)),
    TopKIntegerCPUTest::getTestCaseName);

}  // namespace
}  // namespace ov::test
