// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_scatter_nd_update15_to_scatter_elements_update12.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "transformations/utils/utils.hpp"

using namespace ov::op;
using ov::op::util::make_try_fold;

namespace {
using Reduction = v15::ScatterNDUpdate::Reduction;
using ElementsReduction = v12::ScatterElementsUpdate::Reduction;

// Data shape, indices shape [..., k] and in-bounds index values (duplicates and negative values included).
struct ScatterCase {
    std::string name;
    ov::Shape data_shape;
    ov::Shape indices_shape;
    std::vector<int32_t> indices;
};

const std::vector<ScatterCase> scatter_cases = {
    {"rows", {6, 4, 5}, {7, 1}, {0, 5, -1, 2, 0, -6, 3}},
    {"partialDepthBatched", {3, 4, 5}, {2, 2, 2}, {0, 1, 2, 3, -1, 0, 0, 1}},
    {"elementwise", {5, 3}, {4, 2}, {0, 0, 4, 2, 0, 0, -1, -3}},
    {"rank1", {8}, {5, 1}, {1, 7, 1, -2, 0}},
    {"singleTuple", {3, 4, 5}, {2}, {-1, 2}},
};

// Which data dimension is dynamic: none, the last one (with the matching updates dimension) or the first one.
enum class Dynamic { NONE, TRAILING, LEADING };

ov::Shape updates_shape(const ScatterCase& c) {
    ov::Shape shape(c.indices_shape.begin(), c.indices_shape.end() - 1);
    shape.insert(shape.end(), c.data_shape.begin() + c.indices_shape.back(), c.data_shape.end());
    return shape;
}

std::pair<ov::PartialShape, ov::PartialShape> input_shapes(const ScatterCase& c, Dynamic dynamic) {
    ov::PartialShape data(c.data_shape), updates(updates_shape(c));
    if (dynamic == Dynamic::TRAILING && c.data_shape.size() > c.indices_shape.back()) {
        data[data.size() - 1] = ov::Dimension::dynamic();
        updates[updates.size() - 1] = ov::Dimension::dynamic();
    } else if (dynamic == Dynamic::LEADING) {
        data[0] = ov::Dimension::dynamic();
    }
    return {data, updates};
}

std::shared_ptr<ov::Model> getModel(const ScatterCase& c,
                                    const ov::element::Type& type,
                                    Reduction reduction,
                                    Dynamic dynamic,
                                    const ov::element::Type& index_type = ov::element::i32) {
    const auto [data_shape, upd_shape] = input_shapes(c, dynamic);
    const auto data = std::make_shared<v0::Parameter>(type, data_shape);
    const auto indices = std::make_shared<v0::Parameter>(index_type, c.indices_shape);
    const auto updates = std::make_shared<v0::Parameter>(type, upd_shape);
    const auto scatter = std::make_shared<v15::ScatterNDUpdate>(data, indices, updates, reduction);
    return std::make_shared<ov::Model>(scatter->outputs(), ov::ParameterVector{data, indices, updates});
}

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

std::shared_ptr<ov::Model> getModelRef(const ScatterCase& c,
                                       const ov::element::Type& type,
                                       Reduction reduction,
                                       Dynamic dynamic,
                                       const ov::element::Type& index_type) {
    const auto [data_shape, upd_shape] = input_shapes(c, dynamic);
    const auto data = std::make_shared<v0::Parameter>(type, data_shape);
    const auto indices = std::make_shared<v0::Parameter>(index_type, c.indices_shape);
    const auto updates = std::make_shared<v0::Parameter>(type, upd_shape);
    const auto depth = static_cast<int64_t>(c.indices_shape.back());
    const bool is_boolean = type == ov::element::boolean;

    ov::Output<ov::Node> scattered_updates = updates;
    ElementsReduction elements_reduction = ElementsReduction::NONE;
    switch (reduction) {
    case Reduction::SUM:
        elements_reduction = is_boolean ? ElementsReduction::MAX : ElementsReduction::SUM;
        break;
    case Reduction::PROD:
        elements_reduction = is_boolean ? ElementsReduction::MIN : ElementsReduction::PROD;
        break;
    case Reduction::MIN:
        elements_reduction = ElementsReduction::MIN;
        break;
    case Reduction::MAX:
        elements_reduction = ElementsReduction::MAX;
        break;
    case Reduction::SUB:
        scattered_updates = std::make_shared<v0::Negative>(updates);
        elements_reduction = ElementsReduction::SUM;
        break;
    default:
        break;
    }

    const auto shape = make_try_fold<v3::ShapeOf>(data, ov::element::i64);
    const auto slice = [&](int64_t begin, int64_t end) {
        return make_try_fold<v8::Slice>(shape, i64_const({begin}), i64_const({end}), i64_const({1}));
    };
    const auto prod = [&](const ov::Output<ov::Node>& dims) {
        return make_try_fold<v1::ReduceProd>(dims, i64_const({0}), true);
    };
    const auto lead_dims = slice(0, depth);
    const auto trailing_size = prod(slice(depth, std::numeric_limits<int64_t>::max()));
    const auto data_2d =
        std::make_shared<v1::Reshape>(data,
                                      make_try_fold<v0::Concat>(ov::OutputVector{prod(lead_dims), trailing_size}, 0),
                                      false);
    const auto updates_2d =
        std::make_shared<v1::Reshape>(scattered_updates,
                                      make_try_fold<v0::Concat>(ov::OutputVector{i64_const({-1}), trailing_size}, 0),
                                      false);
    ov::OutputVector stride_parts;
    for (int64_t i = 0; i < depth; ++i) {
        stride_parts.push_back(prod(slice(i + 1, depth)));
    }
    const auto strides = make_try_fold<v0::Concat>(stride_parts, 0);
    ov::Output<ov::Node> tuples = indices;
    if (index_type != ov::element::i64) {
        tuples = std::make_shared<v0::Convert>(indices, ov::element::i64);
    }
    const auto normalized = std::make_shared<v1::Select>(
        std::make_shared<v1::Less>(tuples, v0::Constant::create(ov::element::i64, ov::Shape{}, {0})),
        std::make_shared<v1::Add>(tuples, lead_dims),
        tuples);
    const auto rows =
        std::make_shared<v1::ReduceSum>(std::make_shared<v1::Multiply>(normalized, strides), i64_const({-1}), false);
    const auto rows_2d = std::make_shared<v3::Broadcast>(std::make_shared<v1::Reshape>(rows, i64_const({-1, 1}), false),
                                                         make_try_fold<v3::ShapeOf>(updates_2d, ov::element::i64));
    const auto scattered =
        std::make_shared<v12::ScatterElementsUpdate>(data_2d,
                                                     rows_2d,
                                                     updates_2d,
                                                     v0::Constant::create(ov::element::i64, ov::Shape{}, {0}),
                                                     elements_reduction,
                                                     true);
    const auto result = std::make_shared<v1::Reshape>(scattered, shape, false);
    return std::make_shared<ov::Model>(result->outputs(), ov::ParameterVector{data, indices, updates});
}

ov::Tensor make_values(const ov::element::Type& type, const ov::Shape& shape, std::mt19937& rng) {
    ov::Tensor tensor(type, shape);
    std::uniform_int_distribution<int> dist(-4, 4);
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        const int value = dist(rng);
        if (type == ov::element::f32) {
            tensor.data<float>()[i] = static_cast<float>(value) * 0.5f;
        } else if (type == ov::element::i32) {
            tensor.data<int32_t>()[i] = value;
        } else {
            tensor.data<char>()[i] = static_cast<char>(value > 0);
        }
    }
    return tensor;
}

const char* reduction_name(Reduction reduction) {
    switch (reduction) {
    case Reduction::SUM:
        return "sum";
    case Reduction::SUB:
        return "sub";
    case Reduction::PROD:
        return "prod";
    case Reduction::MIN:
        return "min";
    case Reduction::MAX:
        return "max";
    default:
        return "none";
    }
}

const char* dynamic_name(Dynamic dynamic) {
    return dynamic == Dynamic::TRAILING ? "_dynamicTrailing" : dynamic == Dynamic::LEADING ? "_dynamicLeading" : "";
}

using ScatterParams = std::tuple<ScatterCase, ov::element::Type, Reduction, Dynamic, ov::element::Type>;

class ConvertScatterNDUpdate15ToScatterElementsUpdate12Test : public TransformationTestsF,
                                                              public testing::WithParamInterface<ScatterParams> {
public:
    ConvertScatterNDUpdate15ToScatterElementsUpdate12Test() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

    static std::string getTestCaseName(const testing::TestParamInfo<ScatterParams>& info) {
        const auto& [scatter_case, type, reduction, dynamic, index_type] = info.param;
        std::ostringstream name;
        name << scatter_case.name << "_" << type << "_" << reduction_name(reduction) << dynamic_name(dynamic)
             << "_indices" << index_type;
        return name.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& [scatter_case, type, reduction, dynamic, index_type] = GetParam();
        model = getModel(scatter_case, type, reduction, dynamic, index_type);
        m_original = model->clone();
        model_ref = getModelRef(scatter_case, type, reduction, dynamic, index_type);
        manager.register_pass<ov::pass::ConvertScatterNDUpdate15ToScatterElementsUpdate12>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        // The structural comparison does not prove the row arithmetic: compare the values with ScatterNDUpdate-15
        // (ACCURACY skips dynamic models and would draw out-of-bounds indices).
        const auto& [scatter_case, type, reduction, dynamic, index_type] = GetParam();
        std::mt19937 rng(42);
        const auto data = make_values(type, scatter_case.data_shape, rng);
        ov::Tensor indices(index_type, scatter_case.indices_shape);
        for (size_t i = 0; i < scatter_case.indices.size(); ++i) {
            if (index_type == ov::element::i64) {
                indices.data<int64_t>()[i] = scatter_case.indices[i];
            } else {
                indices.data<int32_t>()[i] = scatter_case.indices[i];
            }
        }
        const auto updates = make_values(type, updates_shape(scatter_case), rng);
        const auto expected = ov::test::utils::infer_on_template(m_original, ov::TensorVector{data, indices, updates});
        const auto actual = ov::test::utils::infer_on_template(model, ov::TensorVector{data, indices, updates});
        ASSERT_EQ(actual[0].get_shape(), expected[0].get_shape());
        ASSERT_EQ(0, std::memcmp(actual[0].data(), expected[0].data(), expected[0].get_byte_size()));
    }

    std::shared_ptr<ov::Model> m_original;
};

TEST_P(ConvertScatterNDUpdate15ToScatterElementsUpdate12Test, Transform) {}

INSTANTIATE_TEST_SUITE_P(
    Numeric,
    ConvertScatterNDUpdate15ToScatterElementsUpdate12Test,
    testing::Combine(testing::ValuesIn(scatter_cases),
                     testing::Values(ov::element::f32, ov::element::i32),
                     testing::Values(Reduction::SUM, Reduction::SUB, Reduction::PROD, Reduction::MIN, Reduction::MAX),
                     testing::Values(Dynamic::NONE, Dynamic::TRAILING, Dynamic::LEADING),
                     testing::Values(ov::element::i32)),
    ConvertScatterNDUpdate15ToScatterElementsUpdate12Test::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(Int64Indices,
                         ConvertScatterNDUpdate15ToScatterElementsUpdate12Test,
                         testing::Combine(testing::ValuesIn(scatter_cases),
                                          testing::Values(ov::element::f32),
                                          testing::Values(Reduction::SUM, Reduction::MAX),
                                          testing::Values(Dynamic::NONE),
                                          testing::Values(ov::element::i64)),
                         ConvertScatterNDUpdate15ToScatterElementsUpdate12Test::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    Boolean,
    ConvertScatterNDUpdate15ToScatterElementsUpdate12Test,
    testing::Combine(testing::ValuesIn(scatter_cases),
                     testing::Values(ov::element::boolean),
                     testing::Values(Reduction::SUM, Reduction::PROD, Reduction::MIN, Reduction::MAX),
                     testing::Values(Dynamic::NONE),
                     testing::Values(ov::element::i32)),
    ConvertScatterNDUpdate15ToScatterElementsUpdate12Test::getTestCaseName);

class ConvertScatterNDUpdate15ToScatterElementsUpdate12NegativeTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::ConvertScatterNDUpdate15ToScatterElementsUpdate12>();
    }

    static std::shared_ptr<ov::Model> make_scatter(const ov::PartialShape& data_shape,
                                                   const ov::PartialShape& indices_shape,
                                                   const ov::element::Type& type,
                                                   Reduction reduction) {
        const auto data = std::make_shared<v0::Parameter>(type, data_shape);
        const auto indices = std::make_shared<v0::Parameter>(ov::element::i32, indices_shape);
        const auto updates = std::make_shared<v0::Parameter>(type, ov::PartialShape::dynamic());
        const auto scatter = std::make_shared<v15::ScatterNDUpdate>(data, indices, updates, reduction);
        return std::make_shared<ov::Model>(scatter->outputs(), ov::ParameterVector{data, indices, updates});
    }
};

TEST_F(ConvertScatterNDUpdate15ToScatterElementsUpdate12NegativeTest, NoReduction) {
    model = getModel(scatter_cases[0], ov::element::f32, Reduction::NONE, Dynamic::NONE);
}

TEST_F(ConvertScatterNDUpdate15ToScatterElementsUpdate12NegativeTest, BooleanSub) {
    model = getModel(scatter_cases[0], ov::element::boolean, Reduction::SUB, Dynamic::NONE);
}

TEST_F(ConvertScatterNDUpdate15ToScatterElementsUpdate12NegativeTest, UnsignedSub) {
    model = getModel(scatter_cases[0], ov::element::u8, Reduction::SUB, Dynamic::NONE);
}

TEST_F(ConvertScatterNDUpdate15ToScatterElementsUpdate12NegativeTest, DynamicIndexDepth) {
    model = make_scatter(ov::PartialShape{6, 4, 5}, ov::PartialShape{7, -1}, ov::element::f32, Reduction::SUM);
}

TEST_F(ConvertScatterNDUpdate15ToScatterElementsUpdate12NegativeTest, ZeroIndexDepth) {
    model = make_scatter(ov::PartialShape{6, 4, 5}, ov::PartialShape{7, 0}, ov::element::f32, Reduction::SUM);
}

TEST_F(ConvertScatterNDUpdate15ToScatterElementsUpdate12NegativeTest, DynamicDataRank) {
    model = make_scatter(ov::PartialShape::dynamic(), ov::PartialShape{7, 1}, ov::element::f32, Reduction::SUM);
}
}  // namespace
