// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/pad_fusion.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/opsets/opset12_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/common_optimizations.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/init_node_info.hpp"
#include "transformations/utils/utils.hpp"

using namespace testing;
using namespace ov;
using namespace ov::opset12;

using NodePtr = std::shared_ptr<ov::Node>;

class IPadFactory {
public:
    explicit IPadFactory(const std::string& type_name) : type_name_(type_name) {}
    virtual ~IPadFactory() = default;
    virtual std::shared_ptr<ov::Node> create(const Output<Node>& arg,
                                             const Output<Node>& pads_begin,
                                             const Output<Node>& pads_end,
                                             ov::op::PadMode pad_mode) const = 0;
    virtual std::shared_ptr<ov::Node> create(const Output<Node>& arg,
                                             const Output<Node>& pads_begin,
                                             const Output<Node>& pads_end,
                                             const Output<Node>& arg_pad_value,
                                             ov::op::PadMode pad_mode) const = 0;

    const std::string& getTypeName() const {
        return type_name_;
    }

private:
    const std::string type_name_;
};
using PadFactoryPtr = std::shared_ptr<IPadFactory>;

template <typename PadT>
class PadFactory : public IPadFactory {
public:
    explicit PadFactory(const std::string& type_name) : IPadFactory(type_name) {}
    NodePtr create(const Output<Node>& arg,
                   const Output<Node>& pads_begin,
                   const Output<Node>& pads_end,
                   ov::op::PadMode pad_mode) const override {
        return std::make_shared<PadT>(arg, pads_begin, pads_end, pad_mode);
    }
    NodePtr create(const Output<Node>& arg,
                   const Output<Node>& pads_begin,
                   const Output<Node>& pads_end,
                   const Output<Node>& arg_pad_value,
                   ov::op::PadMode pad_mode) const override {
        return std::make_shared<PadT>(arg, pads_begin, pads_end, arg_pad_value, pad_mode);
    }
};

template <typename PadT>
PadFactoryPtr CreatePadFactory(const std::string& type_name) {
    return std::make_shared<PadFactory<PadT>>(type_name);
}

struct ITestModelFactory {
    explicit ITestModelFactory(const std::string& a_test_name) : test_name(a_test_name) {}
    virtual ~ITestModelFactory() = default;
    virtual void setup(PadFactoryPtr pad_factory, ov::pass::Manager& manager) = 0;
    std::string test_name;
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Model> model_ref;
};
using TestModelFactoryPtr = std::shared_ptr<ITestModelFactory>;

using TestParams = std::tuple<PadFactoryPtr, TestModelFactoryPtr>;

class PadFusionTestFixture : public ::testing::WithParamInterface<TestParams>, public TransformationTestsF {
public:
    static std::string get_test_name(const ::testing::TestParamInfo<TestParams>& obj) {
        const auto& [pad_factory, model_factory] = obj.param;

        std::ostringstream test_name;
        test_name << "pad_factory=" << pad_factory->getTypeName() << "/";
        test_name << "model_factory=" << model_factory->test_name;

        return test_name.str();
    }
};

TEST_P(PadFusionTestFixture, CompareFunctions) {
    const auto& [pad_factory, model_factory] = this->GetParam();

    model_factory->setup(pad_factory, manager);
    model = model_factory->model;
    model_ref = model_factory->model_ref;
    if (!model_ref)
        model_ref = model->clone();
}

#define TEST_BODY(TestName)                                                         \
    struct TestName : public ITestModelFactory {                                    \
        TestName() : ITestModelFactory(#TestName) {}                                \
        void setup(PadFactoryPtr pad_factory, ov::pass::Manager& manager) override; \
    };                                                                              \
    void TestName::setup(PadFactoryPtr pad_factory, ov::pass::Manager& manager)

TEST_BODY(PadElimination) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 0, 0});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 0, 0});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::EliminatePad>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(data,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1},
                                                  op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadElimination) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::EliminatePad>();
    }
    // Reference function is equal to function
}

TEST_BODY(PadFusionAvgPoolExcludePad) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto avg_pool = std::make_shared<AvgPool>(pad,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{0, 0},
                                                  Shape{4, 4},
                                                  true,
                                                  op::RoundingType::FLOOR);
        model = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto avg_pool = std::make_shared<AvgPool>(data,
                                                  Strides{1, 1},
                                                  Shape{1, 1},
                                                  Shape{2, 2},
                                                  Shape{4, 4},
                                                  false,
                                                  op::RoundingType::FLOOR,
                                                  op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
    }
}

TEST_BODY(NegativePadFusionAvgPoolExcludePad) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, -2, -2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto avg_pool = std::make_shared<AvgPool>(pad,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{0, 0},
                                                  Shape{4, 4},
                                                  true,
                                                  op::RoundingType::FLOOR);
        model = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
        manager.register_pass<ov::pass::PadFusion>();
    }
    // Reference function is equal to function
}

TEST_BODY(PadFusionAvgPoolDontExcludePad) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto avg_pool = std::make_shared<AvgPool>(pad,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{1, 1},
                                                  Shape{4, 4},
                                                  false,
                                                  op::RoundingType::FLOOR);
        model = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto avg_pool = std::make_shared<AvgPool>(data,
                                                  Strides{1, 1},
                                                  Shape{1, 1},
                                                  Shape{3, 3},
                                                  Shape{4, 4},
                                                  false,
                                                  op::RoundingType::FLOOR,
                                                  op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
    }
}

TEST_BODY(NegativePadFusionAvgPoolDontExcludePad) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, -2, -2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto avg_pool = std::make_shared<AvgPool>(pad,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{1, 1},
                                                  Shape{4, 4},
                                                  false,
                                                  op::RoundingType::FLOOR);
        model = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
        manager.register_pass<ov::pass::PadFusion>();
    }
    // Reference function is equal to function
}

TEST_BODY(PadFusionConvolution) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(data,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{1, 1},
                                                  CoordinateDiff{3, 3},
                                                  Shape{1, 1},
                                                  op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadFusionConvolution) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, -2, -2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    // Reference function is equal to function
}

TEST_BODY(PadFusionConvolutionBackpropData) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);

        auto filters = std::make_shared<Parameter>(element::f32, Shape{3, 2, 5, 5});
        auto conv = std::make_shared<ConvolutionBackpropData>(pad,
                                                              filters,
                                                              Strides{1, 1},
                                                              CoordinateDiff{4, 4},
                                                              CoordinateDiff{3, 3},
                                                              Shape{1, 1});

        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{3, 2, 5, 5});
        auto conv = std::make_shared<ConvolutionBackpropData>(data,
                                                              filters,
                                                              Strides{1, 1},
                                                              CoordinateDiff{3, 3},
                                                              CoordinateDiff{1, 1},
                                                              Shape{1, 1});

        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(PadFusionGroupConvolution) {
    Shape data_shape{1, 4, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{1, 1, 4, 4, 4});
        auto conv = std::make_shared<GroupConvolution>(pad,
                                                       filters,
                                                       Strides{1, 1},
                                                       CoordinateDiff{0, 0},
                                                       CoordinateDiff{1, 1},
                                                       Shape{1, 1});

        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{1, 1, 4, 4, 4});
        auto conv = std::make_shared<GroupConvolution>(data,
                                                       filters,
                                                       Strides{1, 1},
                                                       CoordinateDiff{1, 1},
                                                       CoordinateDiff{3, 3},
                                                       Shape{1, 1},
                                                       op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadFusionGroupConvolution) {
    Shape data_shape{1, 4, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, -2, -2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{1, 1, 4, 4, 4});
        auto conv = std::make_shared<GroupConvolution>(pad,
                                                       filters,
                                                       Strides{1, 1},
                                                       CoordinateDiff{0, 0},
                                                       CoordinateDiff{1, 1},
                                                       Shape{1, 1});

        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    // Reference function is equal to function
}

TEST_BODY(PadFusionGroupConvolutionBackpropData) {
    Shape data_shape{1, 4, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 3, 1});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{2, 2, 1, 5, 5});
        auto conv = std::make_shared<GroupConvolutionBackpropData>(pad,
                                                                   filters,
                                                                   Strides{1, 1},
                                                                   CoordinateDiff{3, 2},
                                                                   CoordinateDiff{4, 3},
                                                                   Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{2, 2, 1, 5, 5});
        auto conv = std::make_shared<GroupConvolutionBackpropData>(data,
                                                                   filters,
                                                                   Strides{1, 1},
                                                                   CoordinateDiff{2, 1},
                                                                   CoordinateDiff{1, 2},
                                                                   Shape{1, 1});
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(PadFusionAvgPoolNonConstPadValue) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        std::shared_ptr<Node> pad_value = Constant::create(element::f16, Shape{}, {0});
        pad_value = std::make_shared<Convert>(pad_value, element::f32);
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto avg_pool = std::make_shared<AvgPool>(pad,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{0, 0},
                                                  Shape{4, 4},
                                                  true,
                                                  op::RoundingType::FLOOR);
        model = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto avg_pool = std::make_shared<AvgPool>(data,
                                                  Strides{1, 1},
                                                  Shape{1, 1},
                                                  Shape{2, 2},
                                                  Shape{4, 4},
                                                  false,
                                                  op::RoundingType::FLOOR,
                                                  op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
    }
}

TEST_BODY(PadFusionConvolutionNonConstPadValue) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        std::shared_ptr<Node> pad_value = Constant::create(element::f16, Shape{}, {0});
        pad_value = std::make_shared<Convert>(pad_value, element::f32);
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(data,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{1, 1},
                                                  CoordinateDiff{3, 3},
                                                  Shape{1, 1},
                                                  op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(PadFusionConvolutionBackpropDataNonConstPadValue) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        std::shared_ptr<Node> pad_value = Constant::create(element::f16, Shape{}, {0});
        pad_value = std::make_shared<Convert>(pad_value, element::f32);
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);

        auto filters = std::make_shared<Parameter>(element::f32, Shape{3, 2, 5, 5});
        auto conv = std::make_shared<ConvolutionBackpropData>(pad,
                                                              filters,
                                                              Strides{1, 1},
                                                              CoordinateDiff{4, 4},
                                                              CoordinateDiff{3, 3},
                                                              Shape{1, 1});

        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{3, 2, 5, 5});
        auto conv = std::make_shared<ConvolutionBackpropData>(data,
                                                              filters,
                                                              Strides{1, 1},
                                                              CoordinateDiff{3, 3},
                                                              CoordinateDiff{1, 1},
                                                              Shape{1, 1});

        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(PadFusionGroupConvolutionNonConstPadValue) {
    Shape data_shape{1, 4, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        std::shared_ptr<Node> pad_value = Constant::create(element::f16, Shape{}, {0});
        pad_value = std::make_shared<Convert>(pad_value, element::f32);
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{1, 1, 4, 4, 4});
        auto conv = std::make_shared<GroupConvolution>(pad,
                                                       filters,
                                                       Strides{1, 1},
                                                       CoordinateDiff{0, 0},
                                                       CoordinateDiff{1, 1},
                                                       Shape{1, 1});

        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{1, 1, 4, 4, 4});
        auto conv = std::make_shared<GroupConvolution>(data,
                                                       filters,
                                                       Strides{1, 1},
                                                       CoordinateDiff{1, 1},
                                                       CoordinateDiff{3, 3},
                                                       Shape{1, 1},
                                                       op::PadType::EXPLICIT);
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(PadFusionGroupConvolutionBackpropDataNonConstPadValue) {
    Shape data_shape{1, 4, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 3, 1});
        std::shared_ptr<Node> pad_value = Constant::create(element::f16, Shape{}, {0});
        pad_value = std::make_shared<Convert>(pad_value, element::f32);
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{2, 2, 1, 5, 5});
        auto conv = std::make_shared<GroupConvolutionBackpropData>(pad,
                                                                   filters,
                                                                   Strides{1, 1},
                                                                   CoordinateDiff{3, 2},
                                                                   CoordinateDiff{4, 3},
                                                                   Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);
        auto filters = std::make_shared<Parameter>(element::f32, Shape{2, 2, 1, 5, 5});
        auto conv = std::make_shared<GroupConvolutionBackpropData>(data,
                                                                   filters,
                                                                   Strides{1, 1},
                                                                   CoordinateDiff{2, 1},
                                                                   CoordinateDiff{1, 2},
                                                                   Shape{1, 1});
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadFusionNonConstantPadMode) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::REFLECT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::REFLECT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadFusionNonZeroPadValue) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad_value = Constant::create(element::i32, Shape{}, {2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad_value = Constant::create(element::i32, Shape{}, {2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadFusionPadForBatchSize) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {1, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad_value = Constant::create(element::i32, Shape{}, {0});
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {1, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad_value = Constant::create(element::i32, Shape{}, {0});
        auto pad = pad_factory->create(data, pads_begin, pads_end, pad_value, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadFusionAvgPoolExcludePadNonZeroPads) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto avg_pool = std::make_shared<AvgPool>(pad,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{1, 1},
                                                  Shape{4, 4},
                                                  true,
                                                  op::RoundingType::FLOOR);
        model = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 1, 1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto avg_pool = std::make_shared<AvgPool>(pad,
                                                  Strides{1, 1},
                                                  Shape{0, 0},
                                                  Shape{1, 1},
                                                  Shape{4, 4},
                                                  true,
                                                  op::RoundingType::FLOOR);
        model_ref = std::make_shared<Model>(OutputVector{avg_pool}, ParameterVector{data});
    }
}

TEST_BODY(NegativePadFusionConvolutionBackpropDataTooSmallPad) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);

        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);

        auto filters = std::make_shared<Parameter>(element::f32, Shape{3, 2, 5, 5});
        auto conv = std::make_shared<ConvolutionBackpropData>(pad,
                                                              filters,
                                                              Strides{1, 1},
                                                              CoordinateDiff{1, 1},
                                                              CoordinateDiff{1, 1},
                                                              Shape{1, 1});

        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    {
        auto data = std::make_shared<Parameter>(element::f32, data_shape);

        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, 2, 2});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);

        auto filters = std::make_shared<Parameter>(element::f32, Shape{3, 2, 5, 5});
        auto conv = std::make_shared<ConvolutionBackpropData>(pad,
                                                              filters,
                                                              Strides{1, 1},
                                                              CoordinateDiff{1, 1},
                                                              CoordinateDiff{1, 1},
                                                              Shape{1, 1});

        model_ref = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    }
}

TEST_BODY(NegativePadPreservation) {
    Shape data_shape{1, 3, 14, 14};
    {
        auto data = std::make_shared<Parameter>(element::i32, data_shape);
        auto pads_begin = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pads_end = Constant::create(element::i32, Shape{4}, {0, 0, -1, -1});
        auto pad = pad_factory->create(data, pads_begin, pads_end, op::PadMode::CONSTANT);
        auto filters = std::make_shared<Parameter>(element::i32, Shape{1, 3, 4, 4});
        auto conv = std::make_shared<Convolution>(pad,
                                                  filters,
                                                  Strides{1, 1},
                                                  CoordinateDiff{0, 0},
                                                  CoordinateDiff{1, 1},
                                                  Shape{1, 1});
        model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
        manager.register_pass<ov::pass::PadFusion>();
    }
    // Reference function is equal to function
}

namespace {

#undef CREATE_MODEL_FACTORY
#define CREATE_MODEL_FACTORY(type_name) std::make_shared<type_name>()

std::vector<TestModelFactoryPtr> model_factories = {
    CREATE_MODEL_FACTORY(PadElimination),
    CREATE_MODEL_FACTORY(PadFusionAvgPoolExcludePad),
    CREATE_MODEL_FACTORY(PadFusionAvgPoolDontExcludePad),
    CREATE_MODEL_FACTORY(PadFusionConvolution),
    CREATE_MODEL_FACTORY(PadFusionConvolutionBackpropData),
    CREATE_MODEL_FACTORY(PadFusionGroupConvolution),
    CREATE_MODEL_FACTORY(PadFusionGroupConvolutionBackpropData),
    CREATE_MODEL_FACTORY(PadFusionAvgPoolNonConstPadValue),
    CREATE_MODEL_FACTORY(PadFusionConvolutionNonConstPadValue),
    CREATE_MODEL_FACTORY(PadFusionConvolutionBackpropDataNonConstPadValue),
    CREATE_MODEL_FACTORY(PadFusionGroupConvolutionNonConstPadValue),
    CREATE_MODEL_FACTORY(PadFusionGroupConvolutionBackpropDataNonConstPadValue),
    CREATE_MODEL_FACTORY(NegativePadFusionNonConstantPadMode),
    CREATE_MODEL_FACTORY(NegativePadFusionNonZeroPadValue),
    CREATE_MODEL_FACTORY(NegativePadFusionPadForBatchSize),
    CREATE_MODEL_FACTORY(NegativePadFusionAvgPoolExcludePadNonZeroPads),
    CREATE_MODEL_FACTORY(NegativePadFusionConvolutionBackpropDataTooSmallPad),
    CREATE_MODEL_FACTORY(NegativePadPreservation),
    CREATE_MODEL_FACTORY(NegativePadElimination),
    CREATE_MODEL_FACTORY(NegativePadFusionAvgPoolExcludePad),
    CREATE_MODEL_FACTORY(NegativePadFusionAvgPoolDontExcludePad),
    CREATE_MODEL_FACTORY(NegativePadFusionConvolution),
    CREATE_MODEL_FACTORY(NegativePadFusionGroupConvolution)};

#undef CREATE_PAD_FACTORY
#define CREATE_PAD_FACTORY(type_name, type_str) CreatePadFactory<type_name>(type_str)

std::vector<PadFactoryPtr> pad_factories = {CREATE_PAD_FACTORY(ov::op::v1::Pad, "op_v1_Pad"),
                                            CREATE_PAD_FACTORY(ov::op::v12::Pad, "op_v12_Pad")};

}  // namespace

INSTANTIATE_TEST_SUITE_P(PadTestSuite,
                         PadFusionTestFixture,
                         ::testing::Combine(::testing::ValuesIn(pad_factories), ::testing::ValuesIn(model_factories)),
                         PadFusionTestFixture::get_test_name);

namespace {

struct BackpropPadCase {
    const char* name;
    bool is_group;
    Shape data, filter;
    Strides strides;
    CoordinateDiff pb, pe, cb, ce;
    bool expect_fused;
    Strides dilations = {};
    CoordinateDiff out_pad = {};
};

using BackpropPadParams = std::tuple<PadFactoryPtr, BackpropPadCase, bool>;

NodePtr make_backprop_conv(bool is_group,
                           const Output<Node>& data,
                           const Output<Node>& w,
                           const Strides& s,
                           const CoordinateDiff& pb,
                           const CoordinateDiff& pe,
                           const Strides& dilations = {},
                           const CoordinateDiff& out_pad = {}) {
    const Strides d = dilations.empty() ? Strides(s.size(), 1) : dilations;
    const CoordinateDiff op = out_pad.empty() ? CoordinateDiff(s.size(), 0) : out_pad;
    if (is_group)
        return std::make_shared<GroupConvolutionBackpropData>(data, w, s, pb, pe, d, op::PadType::EXPLICIT, op);
    return std::make_shared<ConvolutionBackpropData>(data, w, s, pb, pe, d, op::PadType::EXPLICIT, op);
}

Tensor make_tensor(const Shape& shape, size_t offset) {
    Tensor t(element::f32, shape);
    auto* ptr = t.data<float>();
    for (size_t i = 0; i < t.get_size(); ++i)
        ptr[i] = static_cast<float>(static_cast<int>((i * 7 + offset) % 15) - 7) * 0.25f;
    return t;
}

class PadFusionBackpropDataStridesTest : public TransformationTestsF,
                                         public ::testing::WithParamInterface<BackpropPadParams> {
public:
    static std::string get_test_name(const ::testing::TestParamInfo<BackpropPadParams>& info) {
        const auto& [pad_factory, c, dynamic] = info.param;
        return pad_factory->getTypeName() + "_" + c.name + (dynamic ? "_dynamic" : "_static");
    }

protected:
    void TearDown() override {
        TransformationTestsF::TearDown();
        const TensorVector inputs{m_data, m_filters};
        const auto expected = ov::test::utils::infer_on_template(m_original, inputs);
        const auto actual = ov::test::utils::infer_on_template(model, inputs);
        ASSERT_EQ(expected.size(), 1u);
        ASSERT_EQ(actual.size(), 1u);
        ASSERT_EQ(actual[0].get_shape(), expected[0].get_shape());
        for (size_t i = 0; i < expected[0].get_size(); ++i)
            ASSERT_NEAR(actual[0].data<float>()[i], expected[0].data<float>()[i], 1e-5f) << "at " << i;
    }

    std::shared_ptr<Model> m_original;
    Tensor m_data, m_filters;
};

const std::vector<BackpropPadCase> backprop_pad_cases = {
    {"conv_1d_s2", false, {1, 2, 3}, {2, 2, 3}, {2}, {1}, {1}, {2}, {2}, true},
    {"conv_2d_asym", false, {1, 2, 3, 3}, {2, 2, 3, 3}, {1, 2}, {1, 1}, {2, 1}, {3, 3}, {2, 3}, true, {2, 1}, {0, 1}},
    {"conv_3d", false, {1, 1, 2, 2, 2}, {1, 1, 3, 3, 3}, {2, 1, 2}, {1, 1, 0}, {0, 1, 1}, {2, 2, 1}, {1, 1, 2}, true},
    {"conv_2d_begin_small", false, {1, 2, 3, 3}, {2, 2, 3, 3}, {2, 2}, {1, 1}, {1, 1}, {1, 2}, {2, 2}, false},
    {"conv_2d_end_small", false, {1, 2, 3, 3}, {2, 2, 3, 3}, {1, 2}, {1, 1}, {1, 1}, {2, 2}, {2, 1}, false},
    {"group_2d_s2", true, {1, 4, 3, 4}, {2, 2, 2, 3, 3}, {2, 2}, {1, 1}, {1, 2}, {3, 2}, {2, 4}, true},
    {"group_asym", true, {1, 4, 3, 3}, {2, 2, 1, 3, 3}, {1, 2}, {1, 1}, {2, 1}, {3, 3}, {2, 3}, true, {2, 1}, {0, 1}},
    {"group_2d_begin_small", true, {1, 4, 3, 3}, {2, 2, 2, 3, 3}, {2, 2}, {1, 1}, {1, 1}, {1, 2}, {2, 2}, false},
    {"group_2d_end_small", true, {1, 4, 3, 3}, {2, 2, 2, 3, 3}, {1, 2}, {1, 1}, {1, 1}, {2, 2}, {2, 1}, false},
};

}  // namespace

TEST_P(PadFusionBackpropDataStridesTest, CompareAndInfer) {
    const auto& [pad_factory, c, dynamic] = GetParam();
    m_data = make_tensor(c.data, 1);
    m_filters = make_tensor(c.filter, 5);

    PartialShape data_pshape(c.data);
    if (dynamic) {
        for (size_t i = 2; i < data_pshape.size(); ++i)
            data_pshape[i] = Dimension::dynamic();
    }
    auto make_pad = [](const CoordinateDiff& p) {
        std::vector<int64_t> vals{0, 0};
        vals.insert(vals.end(), p.begin(), p.end());
        return Constant::create(element::i64, Shape{vals.size()}, vals);
    };

    auto data = std::make_shared<Parameter>(element::f32, data_pshape);
    auto filters = std::make_shared<Parameter>(element::f32, c.filter);
    auto pad = pad_factory->create(data, make_pad(c.pb), make_pad(c.pe), op::PadMode::CONSTANT);
    auto conv = make_backprop_conv(c.is_group, pad, filters, c.strides, c.cb, c.ce, c.dilations, c.out_pad);
    model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    m_original = model->clone();

    if (c.expect_fused) {
        CoordinateDiff fb = c.cb, fe = c.ce;
        for (size_t i = 0; i < c.strides.size(); ++i) {
            fb[i] -= c.pb[i] * static_cast<std::ptrdiff_t>(c.strides[i]);
            fe[i] -= c.pe[i] * static_cast<std::ptrdiff_t>(c.strides[i]);
        }
        auto rd = std::make_shared<Parameter>(element::f32, data_pshape);
        auto rf = std::make_shared<Parameter>(element::f32, c.filter);
        auto rc = make_backprop_conv(c.is_group, rd, rf, c.strides, fb, fe, c.dilations, c.out_pad);
        model_ref = std::make_shared<Model>(OutputVector{rc}, ParameterVector{rd, rf});
    }

    manager.register_pass<ov::pass::PadFusion>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

INSTANTIATE_TEST_SUITE_P(PadFusionBackpropDataStrides,
                         PadFusionBackpropDataStridesTest,
                         ::testing::Combine(::testing::ValuesIn(pad_factories),
                                            ::testing::ValuesIn(backprop_pad_cases),
                                            ::testing::Bool()),
                         PadFusionBackpropDataStridesTest::get_test_name);

TEST_F(TransformationTestsF, PadFusionConvolutionBackpropDataPadStrideOverflow) {
    const int64_t overflow_pad = std::numeric_limits<int64_t>::max() / 2 + 1;
    auto data = std::make_shared<Parameter>(element::f32, PartialShape{1, 2, -1, -1});
    auto filters = std::make_shared<Parameter>(element::f32, Shape{2, 2, 3, 3});
    auto pad = std::make_shared<ov::op::v12::Pad>(
        data,
        Constant::create(element::i64, Shape{4}, std::vector<int64_t>{0, 0, overflow_pad, 0}),
        Constant::create(element::i64, Shape{4}, {0, 0, 0, 0}),
        op::PadMode::CONSTANT);
    auto conv = make_backprop_conv(false, pad, filters, {2, 2}, {4, 4}, {4, 4});
    model = std::make_shared<Model>(OutputVector{conv}, ParameterVector{data, filters});
    manager.register_pass<ov::pass::PadFusion>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, PadFusionBackpropDataCommonOptimizations) {
    auto build = [](bool fused) {
        auto d1 = std::make_shared<Parameter>(element::f32, Shape{1, 4, 3, 3});
        auto d2 = std::make_shared<Parameter>(element::f32, Shape{1, 4, 3, 3});
        auto f1 = std::make_shared<Parameter>(element::f32, Shape{4, 2, 3, 3});
        auto f2 = std::make_shared<Parameter>(element::f32, Shape{2, 2, 2, 3, 3});
        Output<Node> in1 = d1, in2 = d2;
        CoordinateDiff pads{0, 0};
        if (!fused) {
            auto pad_c = Constant::create(element::i64, Shape{4}, {0, 0, 1, 1});
            in1 = std::make_shared<ov::op::v12::Pad>(d1, pad_c, pad_c, op::PadMode::CONSTANT);
            in2 = std::make_shared<ov::op::v12::Pad>(d2, pad_c, pad_c, op::PadMode::CONSTANT);
            pads = {2, 2};
        }
        return std::make_shared<Model>(OutputVector{make_backprop_conv(false, in1, f1, {2, 2}, pads, pads),
                                                    make_backprop_conv(true, in2, f2, {2, 2}, pads, pads)},
                                       ParameterVector{d1, d2, f1, f2});
    };
    model = build(false);
    model_ref = build(true);
    manager.register_pass<ov::pass::CommonOptimizations>();
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}
