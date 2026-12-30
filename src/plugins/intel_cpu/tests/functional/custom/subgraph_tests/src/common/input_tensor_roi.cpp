// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/util/variable.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {

struct InputTensorROIParamType {
    ov::PartialShape shape;
    ov::element::Type type;
    ov::Layout layout;
};

class InputTensorROI : public ::testing::TestWithParam<InputTensorROIParamType> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<InputTensorROIParamType>& obj) {
        std::ostringstream result;
        result << "type=" << obj.param.type << "_";
        result << "shape=" << obj.param.shape << "_";
        result << "layout=" << obj.param.layout.to_string();
        return result.str();
    }

protected:
    std::shared_ptr<ov::Model> create_test_function(element::Type type,
                                                    const ov::PartialShape& shape,
                                                    const ov::Layout& layout) {
        ResultVector res;
        ParameterVector params;

        auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
        param->set_friendly_name("input_0");
        param->get_output_tensor(0).set_names({"tensor_input_0"});
        param->set_layout(layout);

        auto constant = ov::op::v0::Constant::create(type, {1}, {1});

        auto add = std::make_shared<ov::op::v1::Add>(param, constant);
        add->set_friendly_name("Add");

        auto result = std::make_shared<ov::op::v0::Result>(add);
        result->set_friendly_name("result_0");
        result->get_output_tensor(0).set_names({"tensor_output_0"});

        params.push_back(param);
        res.push_back(result);

        return std::make_shared<ov::Model>(res, params);
    }

    template <typename T>
    void Run() {
        std::shared_ptr<ov::Core> ie = ov::test::utils::PluginCache::get().core();

        // Compile model
        auto fn_shape = GetParam().shape;
        auto model = create_test_function(GetParam().type, fn_shape, GetParam().layout);
        auto compiled_model = ie->compile_model(model, "CPU");

        // Create InferRequest
        ov::InferRequest req = compiled_model.create_infer_request();

        // Create input tensor
        auto input_shape = Shape{1, 4, 4, 4};
        auto input_shape_size = ov::shape_size(input_shape);
        std::vector<T> data(input_shape_size);
        std::iota(data.begin(), data.end(), 0);
        auto input_tensor = ov::Tensor(GetParam().type, input_shape, &data[0]);

        // Set ROI
        auto roi = ov::Tensor(input_tensor, {0, 1, 1, 1}, {1, 3, 3, 3});
        req.set_tensor("tensor_input_0", roi);

        // Infer
        req.infer();

        // Check result
        auto actual_tensor = req.get_tensor("tensor_output_0");
        auto* actual = actual_tensor.data<T>();
        EXPECT_EQ(actual[0], 21 + 1);
        EXPECT_EQ(actual[1], 22 + 1);
        EXPECT_EQ(actual[2], 25 + 1);
        EXPECT_EQ(actual[3], 26 + 1);
        EXPECT_EQ(actual[4], 37 + 1);
        EXPECT_EQ(actual[5], 38 + 1);
        EXPECT_EQ(actual[6], 41 + 1);
        EXPECT_EQ(actual[7], 42 + 1);
    }
};

TEST_P(InputTensorROI, SetInputTensorROI) {
    switch (GetParam().type) {
    case ov::element::Type_t::f32: {
        Run<float>();
        break;
    }
    case ov::element::Type_t::u8: {
        Run<uint8_t>();
        break;
    }
    case ov::element::Type_t::i64: {
        Run<int64_t>();
        break;
    }
    default:
        break;
    }
}

static InputTensorROI::ParamType InputTensorROIParams[] = {
    {ov::PartialShape{1, 2, 2, 2}, element::f32, "NCHW"},
    {ov::PartialShape{1, 2, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, element::f32, "NCHW"},
    {ov::PartialShape{1, 2, 2, 2}, element::u8, "NCHW"},
    {ov::PartialShape{1, 2, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, element::u8, "NCHW"},
    {ov::PartialShape{1, 2, 2, 2}, element::i64, "NCHW"},
    {ov::PartialShape{1, 2, ov::Dimension::dynamic(), ov::Dimension::dynamic()}, element::i64, "NCHW"},
};

INSTANTIATE_TEST_SUITE_P(smoke_InputTensorROI,
                         InputTensorROI,
                         ::testing::ValuesIn(InputTensorROIParams),
                         InputTensorROI::getTestCaseName);

struct LowPrecisionRoiCase {
    ov::Shape owner_shape;
    ov::Coordinate begin;
    ov::Coordinate end;
};

using LowPrecisionTensorROIParams = std::tuple<ov::element::Type, LowPrecisionRoiCase>;

class LowPrecisionTensorROI : public ::testing::TestWithParam<LowPrecisionTensorROIParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<LowPrecisionTensorROIParams>& info) {
        const auto& [type, roi] = info.param;
        std::ostringstream name;
        const auto append = [&name](const char* label, const std::vector<size_t>& dims) {
            name << "_" << label;
            for (auto d : dims) {
                name << "_" << d;
            }
        };
        name << type;
        append("owner", roi.owner_shape);
        append("begin", roi.begin);
        append("end", roi.end);
        return name.str();
    }

protected:
    static constexpr uint8_t sentinel = 0xA5;

    static uint8_t pattern(size_t i) {
        return static_cast<uint8_t>((i * 2654435761U) >> 24);
    }

    ov::Shape roi_shape() const {
        const auto& roi = std::get<1>(GetParam());
        ov::Shape shape(roi.begin.size());
        for (size_t i = 0; i < shape.size(); ++i) {
            shape[i] = roi.end[i] - roi.begin[i];
        }
        return shape;
    }

    ov::InferRequest compile(const ov::element::Type& in_type, const ov::element::Type& out_type) const {
        auto param = std::make_shared<ov::op::v0::Parameter>(in_type, roi_shape());
        auto convert = std::make_shared<ov::op::v0::Convert>(param, out_type);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{convert}, ov::ParameterVector{param});
        return utils::PluginCache::get().core()->compile_model(model, "CPU").create_infer_request();
    }

    ov::Tensor make_roi(const ov::Tensor& owner) const {
        const auto& roi = std::get<1>(GetParam());
        return ov::Tensor(owner, roi.begin, roi.end);
    }

    // Fills owner with the pattern and returns a dense copy of its ROI rows, built without ov::Tensor::copy_to.
    ov::Tensor fill_and_extract_roi(ov::Tensor& owner) const {
        auto* owner_bytes = static_cast<uint8_t*>(owner.data());
        for (size_t i = 0; i < owner.get_byte_size(); ++i) {
            owner_bytes[i] = pattern(i);
        }
        ov::Tensor dense(std::get<0>(GetParam()), roi_shape());
        auto* dense_bytes = static_cast<uint8_t*>(dense.data());
        for_each_roi_row(owner, [&](size_t owner_offset, size_t dense_offset, size_t row_bytes) {
            std::memcpy(dense_bytes + dense_offset, owner_bytes + owner_offset, row_bytes);
        });
        return dense;
    }

    static void expect_equal_bytes(const ov::Tensor& actual, const ov::Tensor& expected) {
        ASSERT_EQ(actual.get_byte_size(), expected.get_byte_size());
        EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.get_byte_size()), 0);
    }

    // Calls fn(owner_byte_offset, dense_byte_offset, row_bytes) for each innermost row of the ROI.
    template <class Fn>
    void for_each_roi_row(const ov::Tensor& owner, Fn&& fn) const {
        const auto& [type, roi] = GetParam();
        const auto shape = roi_shape();
        const auto& owner_strides = owner.get_strides();
        const auto row_bytes = shape.back() * type.bitwidth() / 8;
        const auto rows = ov::shape_size(shape) / shape.back();
        for (size_t row = 0; row < rows; ++row) {
            size_t owner_offset = 0;
            size_t rest = row;
            for (size_t dim = shape.size() - 1; dim-- > 0;) {
                owner_offset += (roi.begin[dim] + rest % shape[dim]) * owner_strides[dim];
                rest /= shape[dim];
            }
            fn(owner_offset, row * row_bytes, row_bytes);
        }
    }
};

TEST_P(LowPrecisionTensorROI, RoiInputMatchesDenseInput) {
    const auto& [type, roi] = GetParam();
    if (type == ov::element::u1) {
        GTEST_SKIP() << "CPU plugin does not support u1 inputs";
    }
    ov::Tensor owner(type, roi.owner_shape);
    const auto dense_input = fill_and_extract_roi(owner);

    auto expected_request = compile(type, ov::element::f32);
    expected_request.set_input_tensor(dense_input);
    expected_request.infer();

    auto request = compile(type, ov::element::f32);
    request.set_input_tensor(make_roi(owner));
    request.infer();

    expect_equal_bytes(request.get_output_tensor(), expected_request.get_output_tensor());
}

TEST_P(LowPrecisionTensorROI, RoiStateMatchesDenseState) {
    const auto& [type, roi] = GetParam();
    if (type == ov::element::u1) {
        GTEST_SKIP() << "cpu_convert overruns u1 sources, so u1 states do not work even with dense tensors";
    }
    const auto variable = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape(roi_shape()), type, "state"});
    const auto init = ov::op::v0::Constant::create(type, roi_shape(), {0});
    const auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
    const auto assign = std::make_shared<ov::op::v6::Assign>(read, variable);
    const auto convert = std::make_shared<ov::op::v0::Convert>(read, ov::element::f32);
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{convert}, ov::SinkVector{assign}, ov::ParameterVector{});
    auto compiled = utils::PluginCache::get().core()->compile_model(model, "CPU");

    ov::Tensor owner(type, roi.owner_shape);
    const auto dense_state = fill_and_extract_roi(owner);

    auto expected_request = compiled.create_infer_request();
    expected_request.query_state().front().set_state(dense_state);
    expected_request.infer();

    auto request = compiled.create_infer_request();
    request.query_state().front().set_state(make_roi(owner));
    request.infer();

    expect_equal_bytes(request.get_output_tensor(), expected_request.get_output_tensor());
}

TEST_P(LowPrecisionTensorROI, RoiOutputWritesOnlyRoiRows) {
    const auto& [type, roi] = GetParam();
    ov::Tensor input(ov::element::f32, roi_shape());
    auto* input_data = input.data<float>();
    for (size_t i = 0; i < input.get_size(); ++i) {
        input_data[i] = static_cast<float>(pattern(i) & 1);
    }

    auto expected_request = compile(ov::element::f32, type);
    expected_request.set_input_tensor(input);
    expected_request.infer();
    const auto& dense_output = expected_request.get_output_tensor();
    const auto* dense_bytes = static_cast<const uint8_t*>(dense_output.data());

    ov::Tensor owner(type, roi.owner_shape);
    auto* owner_bytes = static_cast<uint8_t*>(owner.data());
    std::memset(owner_bytes, sentinel, owner.get_byte_size());
    std::vector<uint8_t> expected_owner(owner.get_byte_size(), sentinel);
    for_each_roi_row(owner, [&](size_t owner_offset, size_t dense_offset, size_t row_bytes) {
        std::memcpy(expected_owner.data() + owner_offset, dense_bytes + dense_offset, row_bytes);
    });

    auto request = compile(ov::element::f32, type);
    request.set_input_tensor(input);
    request.set_output_tensor(make_roi(owner));
    request.infer();

    EXPECT_EQ(std::memcmp(owner_bytes, expected_owner.data(), expected_owner.size()), 0);
}

INSTANTIATE_TEST_SUITE_P(
    smoke_LowPrecisionTensorROI,
    LowPrecisionTensorROI,
    ::testing::Combine(::testing::Values(ov::element::i8,
                                         ov::element::i4,
                                         ov::element::u4,
                                         ov::element::u2,
                                         ov::element::u1,
                                         ov::element::nf4,
                                         ov::element::f4e2m1),
                       ::testing::Values(LowPrecisionRoiCase{{1, 2, 64, 64}, {0, 0, 0, 0}, {1, 2, 48, 64}},
                                         LowPrecisionRoiCase{{1, 1, 64, 64}, {0, 0, 0, 0}, {1, 1, 48, 64}},
                                         LowPrecisionRoiCase{{1, 2, 16, 64}, {0, 0, 3, 0}, {1, 2, 9, 64}},
                                         LowPrecisionRoiCase{{4, 64}, {1, 0}, {3, 64}})),
    LowPrecisionTensorROI::getTestCaseName);

}  // namespace test
}  // namespace ov
