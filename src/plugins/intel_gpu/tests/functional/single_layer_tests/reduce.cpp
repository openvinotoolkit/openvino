// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>

#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {

using ov::test::InputShape;
using ReduceInputParams = std::tuple<
                            ov::Shape,                // Input shapes
                            ov::element::Type,        // Input precision
                            std::vector<int64_t>,     // Reduce Axes
                            bool>;                    // Keep dims


class ReduceSumSqueezeTest : public testing::WithParamInterface<ReduceInputParams>,
          virtual public ov::test::SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceInputParams>& obj) {
        const auto& [input_shape, input_precisions, reduce_axes, keep_dims] = obj.param;

        std::ostringstream result;
        result << "IS=ReduceSum_";
        result << ov::test::utils::vec2str(input_shape) << "_";
        result << "reduce_axes=" << ov::test::utils::vec2str(reduce_axes) << "_";
        result << "keep_dims=" << keep_dims << "_";
        result << "input_precision=" << input_precisions;
        return result.str();
    }

protected:
    ov::Shape input_shape;
    std::vector<int64_t> reduce_axes;
    bool keep_dims;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration.insert(ov::enable_profiling(true));

        const auto& [_input_shape, input_precision, _reduce_axes, _keep_dims] = GetParam();
        input_shape = _input_shape;
        reduce_axes = _reduce_axes;
        keep_dims = _keep_dims;

        ov::Shape add_val_shape = {input_shape.begin(), input_shape.end() - 1};
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = -10;
        in_data.range = 10;
        auto add_val_tensor = ov::test::utils::create_and_fill_tensor(input_precision, add_val_shape, in_data);

        auto input_node = std::make_shared<ov::op::v0::Parameter>(input_precision, input_shape);
        auto axes_node = ov::op::v0::Constant::create(ov::element::i64, {1}, reduce_axes);
        auto reduce_node = std::make_shared<ov::op::v1::ReduceSum>(input_node, axes_node, keep_dims);
        reduce_node->set_friendly_name("ReduceSum");
        auto add_val_node = std::make_shared<ov::op::v0::Constant>(add_val_tensor);
        auto add_node = std::make_shared<ov::op::v1::Add>(reduce_node, add_val_node);
        auto mul_val_node = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, 1.5f);
        auto mul_node = std::make_shared<ov::op::v1::Multiply>(add_node, mul_val_node);
        auto result = std::make_shared<ov::op::v0::Result>(mul_node);
        function = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_node}, "input");
    }

    void run() override {
        ov::test::SubgraphBaseStaticTest::run();

        const auto& [input_shape, _ignore, _ignore1, _ignore2] = GetParam();
        std::ignore = _ignore;
        std::ignore = _ignore1;
        std::ignore = _ignore2;
        auto profile_info = inferRequest.get_profiling_info();
        auto num_executed = std::count_if(profile_info.begin(), profile_info.end(),
            [](const ov::ProfilingInfo& p) { return p.status == ov::ProfilingInfo::Status::EXECUTED; });
        // This ensures that primitive_fusing_through does not happen across "dimension-change-barrier" in reduce
        ASSERT_EQ(num_executed, 3);
    }
};

TEST_P(ReduceSumSqueezeTest, Inference) {
    run();
}

const std::vector<ov::Shape> input_shapes = {{{1, 2, 3, 2, 4}}};
const std::vector<ov::element::Type> input_prec = {ov::element::f16};

INSTANTIATE_TEST_SUITE_P(
    smoke_ReduceSumSqueezeTest,
    ReduceSumSqueezeTest,
    ::testing::Combine(::testing::ValuesIn(input_shapes),
                       ::testing::ValuesIn(input_prec),
                       ::testing::Values(std::vector<int64_t>{4}),
                       ::testing::Values(false)),
    ReduceSumSqueezeTest::getTestCaseName);

struct LargeF16ReduceParams {
    std::string name;
    ov::Shape input_shape;
    std::vector<int64_t> axes;
    ov::Shape output_shape;
};

class LargeF16ReduceTest : public testing::TestWithParam<LargeF16ReduceParams> {};

TEST_P(LargeF16ReduceTest, Inference) {
    const auto& params = GetParam();
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, params.input_shape);
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{params.axes.size()}, params.axes);
    auto reduce = std::make_shared<ov::op::v1::ReduceSum>(input, axes, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{input});

    ov::Core core;
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::hint::inference_precision(ov::element::f16));
    auto request = compiled.create_infer_request();
    ov::Tensor data(ov::element::f16, params.input_shape);
    std::fill_n(data.data<ov::float16>(), data.get_size(), ov::float16{0.0f});
    data.data<ov::float16>()[0] = ov::float16{1.0f / 256.0f};
    request.set_input_tensor(data);
    request.infer();

    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_shape(), params.output_shape);
    EXPECT_FLOAT_EQ(static_cast<float>(output.data<ov::float16>()[0]), 1.0f / 256.0f);
    EXPECT_FLOAT_EQ(static_cast<float>(output.data<ov::float16>()[1]), 0.0f);
}

INSTANTIATE_TEST_SUITE_P(smoke_ReduceSumGPU,
                         LargeF16ReduceTest,
                         ::testing::Values(LargeF16ReduceParams{"Spatial", {2, 1, 256, 256}, {2, 3}, {2, 1}},
                                           LargeF16ReduceParams{"NonSpatial", {2, 512, 600}, {1, 2}, {2}}),
                         [](const testing::TestParamInfo<LargeF16ReduceParams>& info) {
                             return info.param.name;
                         });

} // namespace
