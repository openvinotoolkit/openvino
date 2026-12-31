// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "llm_test_helpers.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "v1/elements/pyramid.hpp"

namespace {

using ov::npuw::pyramid::Axis;
using ov::npuw::pyramid::Callbacks;
using ov::npuw::pyramid::CompiledModel;
using ov::npuw::pyramid::InferRequest;
using ov::npuw::pyramid::InputContext;
using ov::npuw::pyramid::OutputContext;

constexpr std::size_t kHidden = 4;

// What the level executables observed, keyed by the level index.
struct Log {
    std::vector<std::shared_ptr<ov::Model>> compiled;
    std::map<std::size_t, std::size_t> created;
    std::map<std::size_t, std::size_t> infers;
    std::map<std::size_t, ov::AnyMap> properties;
    std::vector<std::size_t> released;
    std::vector<ov::Tensor> last_inputs;      // copies of the last level inputs
    std::vector<const void*> last_input_ptrs;  // the tensors bound to the last level
};

class EvalCompiledModel;

// Runs the level model with the reference evaluator.
class EvalRequest final : public ov::ISyncInferRequest {
public:
    EvalRequest(const std::shared_ptr<const EvalCompiledModel>& compiled_model,
                std::shared_ptr<ov::Model> model,
                std::size_t index,
                std::shared_ptr<Log> log);

    void infer() override {
        ov::TensorVector inputs;
        m_log->last_inputs.clear();
        m_log->last_input_ptrs.clear();
        for (const auto& port : get_inputs()) {
            auto tensor = ov::make_tensor(get_tensor(port));
            m_log->last_input_ptrs.push_back(tensor.data());
            ov::Tensor copy(tensor.get_element_type(), tensor.get_shape());
            tensor.copy_to(copy);
            m_log->last_inputs.push_back(copy);
            inputs.push_back(tensor);
        }
        ov::TensorVector outputs;
        for (const auto& port : get_outputs()) {
            outputs.push_back(port.get_partial_shape().is_static() ? ov::make_tensor(get_tensor(port)) : ov::Tensor());
        }
        OPENVINO_ASSERT(m_model->evaluate(outputs, inputs), "Level evaluation failed");
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            if (get_outputs()[i].get_partial_shape().is_dynamic()) {
                ov::ISyncInferRequest::set_tensor(get_outputs()[i], ov::get_tensor_impl(outputs[i]));
            }
        }
        ++m_log->infers[m_index];
    }
    void check_tensors() const override {}
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        ov::ProfilingInfo info;
        info.node_name = "level_" + std::to_string(m_index);
        return {info};
    }

private:
    std::shared_ptr<ov::Model> m_model;
    std::size_t m_index;
    std::shared_ptr<Log> m_log;
};

class EvalCompiledModel final : public ov::ICompiledModel {
public:
    EvalCompiledModel(const std::shared_ptr<ov::Model>& model, std::size_t index, std::shared_ptr<Log> log)
        : ov::ICompiledModel(model, std::make_shared<ov::test::npuw::NullPlugin>()),
          m_model(model),
          m_index(index),
          m_log(std::move(log)) {}

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        ++m_log->created[m_index];
        return std::make_shared<EvalRequest>(std::static_pointer_cast<const EvalCompiledModel>(shared_from_this()),
                                             m_model,
                                             m_index,
                                             m_log);
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void export_model(std::ostream&) const override {}
    void set_property(const ov::AnyMap& properties) override {
        m_log->properties[m_index] = properties;
    }
    ov::Any get_property(const std::string& name) const override {
        OPENVINO_ASSERT(name == "LEVEL_INDEX", "Unsupported property ", name);
        return m_index;
    }
    void release_memory() override {
        m_log->released.push_back(m_index);
    }

private:
    std::shared_ptr<ov::Model> m_model;
    std::size_t m_index;
    std::shared_ptr<Log> m_log;
};

EvalRequest::EvalRequest(const std::shared_ptr<const EvalCompiledModel>& compiled_model,
                         std::shared_ptr<ov::Model> model,
                         std::size_t index,
                         std::shared_ptr<Log> log)
    : ov::ISyncInferRequest(compiled_model),
      m_model(std::move(model)),
      m_index(index),
      m_log(std::move(log)) {
    for (const auto& ports : {get_inputs(), get_outputs()}) {
        for (const auto& port : ports) {
            if (port.get_partial_shape().is_static()) {
                ov::Tensor tensor(port.get_element_type(), port.get_shape());
                std::memset(tensor.data(), 0, tensor.get_byte_size());
                ov::ISyncInferRequest::set_tensor(port, ov::get_tensor_impl(tensor));
            }
        }
    }
}

// ---- Test models ----------------------------------------------------------

std::shared_ptr<ov::op::v0::Constant> axes_const(std::vector<int64_t> axes) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
}

std::shared_ptr<ov::op::v0::Parameter> param(const ov::element::Type& type,
                                             const ov::PartialShape& shape,
                                             const std::string& name) {
    auto p = std::make_shared<ov::op::v0::Parameter>(type, shape);
    p->set_friendly_name(name);
    p->output(0).set_names({name});
    return p;
}

std::shared_ptr<ov::Model> make_model(const ov::OutputVector& outputs, const ov::ParameterVector& params) {
    ov::ResultVector results;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        auto result = std::make_shared<ov::op::v0::Result>(outputs[i]);
        result->output(0).set_names({"out" + std::to_string(i)});
        results.push_back(result);
    }
    return std::make_shared<ov::Model>(results, params);
}

// x[1, S, H] -> sum over S: [1, H]
std::shared_ptr<ov::Model> sum_model(std::size_t length = 8, const ov::element::Type& type = ov::element::f32) {
    auto x = param(type, {1, static_cast<int64_t>(length), kHidden}, "x");
    ov::Output<ov::Node> input = x;
    if (type != ov::element::f32) {
        input = std::make_shared<ov::op::v0::Convert>(x, ov::element::f32);
    }
    return make_model({std::make_shared<ov::op::v1::ReduceSum>(input, axes_const({1}), false)}, {x});
}

// x[1, S, H] -> 2 * x
std::shared_ptr<ov::Model> scale_model(const ov::PartialShape& shape = {1, 8, kHidden}) {
    auto x = param(ov::element::f32, shape, "x");
    auto two = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    return make_model({std::make_shared<ov::op::v1::Multiply>(x, two)}, {x});
}

// x[1, S, H], bias[1, H] -> sum over S + bias
std::shared_ptr<ov::Model> bias_model() {
    auto x = param(ov::element::f32, {1, 8, kHidden}, "x");
    auto bias = param(ov::element::f32, {1, kHidden}, "bias");
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(x, axes_const({1}), false);
    return make_model({std::make_shared<ov::op::v1::Add>(sum, bias)}, {x, bias});
}

// k[1, S, H], mask[1, S + 1] -> (sum of k over S [1, H], 2 * mask [1, S + 1])
std::shared_ptr<ov::Model> offset_model() {
    auto k = param(ov::element::f32, {1, 8, kHidden}, "k");
    auto mask = param(ov::element::f32, {1, 9}, "mask");
    auto two = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    return make_model({std::make_shared<ov::op::v1::ReduceSum>(k, axes_const({1}), false),
                       std::make_shared<ov::op::v1::Multiply>(mask, two)},
                      {k, mask});
}

// A 2nd-token-like model: past[1, S, H], mask[1, S + 1], current[1, 1, H] ->
// (logits = sum of mask-weighted present [1, H], present = concat(past, current) [1, S + 1, H])
std::shared_ptr<ov::Model> decoder_model() {
    auto past = param(ov::element::f32, {1, 8, kHidden}, "past");
    auto mask = param(ov::element::f32, {1, 9}, "mask");
    auto current = param(ov::element::f32, {1, 1, kHidden}, "current");
    auto present = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, current}, 1);
    auto weights = std::make_shared<ov::op::v0::Unsqueeze>(mask, axes_const({2}));
    auto weighted = std::make_shared<ov::op::v1::Multiply>(present, weights);
    auto logits = std::make_shared<ov::op::v1::ReduceSum>(weighted, axes_const({1}), false);
    return make_model({logits, present}, {past, mask, current});
}

// x[1, S, H] -> concat(x, x) [1, 2S, H]
std::shared_ptr<ov::Model> doubled_model() {
    auto x = param(ov::element::f32, {1, 8, kHidden}, "x");
    return make_model({std::make_shared<ov::op::v0::Concat>(ov::OutputVector{x, x}, 1)}, {x});
}

// x[1, S, H], length[1] -> sum of x over S + length
std::shared_ptr<ov::Model> length_model() {
    auto x = param(ov::element::f32, {1, 12, kHidden}, "x");
    auto length = param(ov::element::i64, {1}, "length");
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(x, axes_const({1}), false);
    auto converted = std::make_shared<ov::op::v0::Convert>(length, ov::element::f32);
    return make_model({std::make_shared<ov::op::v1::Add>(sum, converted)}, {x, length});
}

std::shared_ptr<ov::Model> stateful_model() {
    auto x = param(ov::element::f32, {1, 8, kHidden}, "x");
    auto variable = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape{1, kHidden}, ov::element::f32, "state"});
    auto init = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, kHidden}, {0.f});
    auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(x, axes_const({1}), false);
    auto add = std::make_shared<ov::op::v1::Add>(sum, read);
    auto assign = std::make_shared<ov::op::v6::Assign>(add, variable);
    auto result = std::make_shared<ov::op::v0::Result>(add);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::SinkVector{assign}, ov::ParameterVector{x});
}

// ---- Tensor helpers ---------------------------------------------------------

ov::Tensor tensor(const ov::Shape& shape, float base = 1.f) {
    ov::Tensor result(ov::element::f32, shape);
    auto* data = result.data<float>();
    for (std::size_t i = 0; i < result.get_size(); ++i) {
        data[i] = base + static_cast<float>(i % 17) * 0.25f;
    }
    return result;
}

ov::Tensor filled(const ov::Shape& shape, float value) {
    ov::Tensor result(ov::element::f32, shape);
    std::fill_n(result.data<float>(), result.get_size(), value);
    return result;
}

std::vector<float> values(const ov::Tensor& t) {
    const auto* data = t.data<const float>();
    return {data, data + t.get_size()};
}

std::vector<ov::Tensor> reference(const std::shared_ptr<ov::Model>& model, const std::vector<ov::Tensor>& inputs) {
    auto ref = model->clone();
    std::map<std::size_t, ov::PartialShape> shapes;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        shapes.emplace(i, inputs[i].get_shape());
    }
    ref->reshape(shapes);
    ov::TensorVector outputs(ref->outputs().size());
    OPENVINO_ASSERT(ref->evaluate(outputs, ov::TensorVector(inputs.begin(), inputs.end())));
    return {outputs.begin(), outputs.end()};
}

void expect_equal(const ov::Tensor& actual, const ov::Tensor& expected) {
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    const auto a = values(actual);
    const auto e = values(expected);
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(a[i], e[i], 1e-5f) << "at " << i;
    }
}

// ---- Fixture ------------------------------------------------------------------

class NPUWPyramidElementTest : public ::testing::Test {
protected:
    CompiledModel::Compile compile() {
        return [log = m_log](const std::shared_ptr<ov::Model>& level,
                             std::size_t index) -> ov::SoPtr<ov::ICompiledModel> {
            log->compiled.push_back(level);
            return std::make_shared<EvalCompiledModel>(level, index, log);
        };
    }

    std::shared_ptr<CompiledModel> make(const std::shared_ptr<ov::Model>& model,
                                        std::vector<Axis> axes,
                                        std::vector<std::size_t> sizes,
                                        Callbacks callbacks = {}) {
        return std::make_shared<CompiledModel>(model,
                                               m_plugin,
                                               std::move(axes),
                                               std::move(sizes),
                                               compile(),
                                               std::move(callbacks));
    }

    static std::shared_ptr<InferRequest> request(const std::shared_ptr<CompiledModel>& compiled) {
        return std::dynamic_pointer_cast<InferRequest>(compiled->create_sync_infer_request());
    }

    static std::vector<ov::Tensor> run(InferRequest& request,
                                       const CompiledModel& compiled,
                                       const std::vector<ov::Tensor>& inputs) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            request.set_tensor(compiled.inputs()[i], ov::get_tensor_impl(inputs[i]));
        }
        request.infer();
        std::vector<ov::Tensor> outputs;
        for (const auto& port : compiled.outputs()) {
            outputs.push_back(ov::make_tensor(request.get_tensor(port)));
        }
        return outputs;
    }

    std::shared_ptr<Log> m_log = std::make_shared<Log>();
    std::shared_ptr<const ov::IPlugin> m_plugin = std::make_shared<ov::test::npuw::NullPlugin>();
};

// ---- Helpers ------------------------------------------------------------------

TEST(NPUWPyramidHelpersTest, UniformSizes) {
    using ov::npuw::pyramid::uniform_sizes;
    EXPECT_EQ(uniform_sizes(4, 10), (std::vector<std::size_t>{4, 8, 10}));
    EXPECT_EQ(uniform_sizes(4, 8), (std::vector<std::size_t>{4, 8}));
    EXPECT_EQ(uniform_sizes(16, 8), (std::vector<std::size_t>{8}));
    EXPECT_EQ(uniform_sizes(1, 3), (std::vector<std::size_t>{1, 2, 3}));
    EXPECT_THROW(uniform_sizes(0, 8), ov::Exception);
    EXPECT_THROW(uniform_sizes(4, 0), ov::Exception);
}

TEST(NPUWPyramidHelpersTest, ReshapeToLevelAppliesOffsets) {
    auto model = offset_model();
    ov::npuw::pyramid::reshape_to_level(model, {{0, 1, 0}, {1, 1, 1}}, 5);
    EXPECT_EQ(model->input(0).get_partial_shape(), ov::PartialShape({1, 5, kHidden}));
    EXPECT_EQ(model->input(1).get_partial_shape(), ov::PartialShape({1, 6}));
    EXPECT_EQ(model->output(1).get_partial_shape(), ov::PartialShape({1, 6}));

    EXPECT_THROW(ov::npuw::pyramid::reshape_to_level(offset_model(), {{0, 1, -6}}, 5), ov::Exception);
    EXPECT_THROW(ov::npuw::pyramid::reshape_to_level(offset_model(), {{2, 1, 0}}, 5), ov::Exception);
    EXPECT_THROW(ov::npuw::pyramid::reshape_to_level(offset_model(), {{1, 2, 0}}, 5), ov::Exception);
}

TEST(NPUWPyramidHelpersTest, DefaultInputBindsMatchingTensorAsIs) {
    auto input = ov::get_tensor_impl(tensor({2, 3}));
    auto buffer = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {2, 3}));
    const InputContext ctx{0, 0, 3, 3, {1}, input, buffer};
    EXPECT_EQ(ov::npuw::pyramid::default_input(ctx)._ptr, input._ptr);
}

TEST(NPUWPyramidHelpersTest, DefaultInputZeroPadsEveryDim) {
    auto input = ov::get_tensor_impl(filled({2, 3}, 7.f));
    auto buffer = ov::get_tensor_impl(filled({3, 5}, -1.f));
    const InputContext ctx{0, 0, 5, 3, {1}, input, buffer};
    auto result = ov::make_tensor(ov::npuw::pyramid::default_input(ctx));
    EXPECT_EQ(result.data(), buffer->data());
    EXPECT_EQ(values(result), (std::vector<float>{7, 7, 7, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0}));
}

TEST(NPUWPyramidHelpersTest, DefaultInputCropsPyramidAxesOnly) {
    auto input = ov::get_tensor_impl(tensor({2, 6}, 0.f));
    auto buffer = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {2, 4}));
    const InputContext ctx{0, 0, 4, 4, {1}, input, buffer};
    auto result = ov::make_tensor(ov::npuw::pyramid::default_input(ctx));
    EXPECT_EQ(values(result), (std::vector<float>{0.f, 0.25f, 0.5f, 0.75f, 1.5f, 1.75f, 2.f, 2.25f}));

    const InputContext not_axis{0, 0, 4, 4, {0}, input, buffer};
    EXPECT_THROW(ov::npuw::pyramid::default_input(not_axis), ov::Exception);
    auto rank_mismatch = ov::get_tensor_impl(ov::Tensor(ov::element::f32, {2, 4, 1}));
    const InputContext rank{0, 0, 4, 4, {1}, input, rank_mismatch};
    EXPECT_THROW(ov::npuw::pyramid::default_input(rank), ov::Exception);
}

TEST(NPUWPyramidHelpersTest, DefaultInputRejectsPackedPadding) {
    auto input = ov::get_tensor_impl(ov::Tensor(ov::element::u4, {1, 2}));
    auto buffer = ov::get_tensor_impl(ov::Tensor(ov::element::u4, {1, 4}));
    const InputContext ctx{0, 0, 4, 2, {1}, input, buffer};
    EXPECT_THROW(ov::npuw::pyramid::default_input(ctx), ov::Exception);
}

TEST(NPUWPyramidHelpersTest, DefaultOutputCropsToExpectedShape) {
    auto output = ov::get_tensor_impl(tensor({2, 5}, 0.f));
    const std::vector<ov::SoPtr<ov::ITensor>> inputs;
    const OutputContext same{0, 0, 5, 5, output, ov::PartialShape{2, 5}, inputs};
    EXPECT_EQ(ov::npuw::pyramid::default_output(same)._ptr, output._ptr);

    const OutputContext crop{0, 0, 5, 3, output, ov::PartialShape{2, 3}, inputs};
    auto view = ov::npuw::pyramid::default_output(crop);
    ov::Tensor result(ov::element::f32, {2, 3});
    view->copy_to(ov::get_tensor_impl(result)._ptr);
    EXPECT_EQ(values(result), (std::vector<float>{0.f, 0.25f, 0.5f, 1.25f, 1.5f, 1.75f}));

    const OutputContext dynamic{0, 0, 5, 3, output, ov::PartialShape{2, ov::Dimension::dynamic()}, inputs};
    EXPECT_THROW(ov::npuw::pyramid::default_output(dynamic), ov::Exception);
    const OutputContext larger{0, 0, 5, 6, output, ov::PartialShape{2, 6}, inputs};
    EXPECT_THROW(ov::npuw::pyramid::default_output(larger), ov::Exception);
    const OutputContext rank{0, 0, 5, 3, output, ov::PartialShape{2, 3, 1}, inputs};
    EXPECT_THROW(ov::npuw::pyramid::default_output(rank), ov::Exception);
}

// ---- Construction ---------------------------------------------------------------

TEST_F(NPUWPyramidElementTest, BuildsAndCompilesOneLevelPerSize) {
    auto compiled = make(sum_model(), {{0, 1}}, {4, 8, 12});
    EXPECT_EQ(compiled->sizes(), (std::vector<std::size_t>{4, 8, 12}));
    ASSERT_EQ(m_log->compiled.size(), 3u);
    for (std::size_t i = 0; i < 3; ++i) {
        const ov::PartialShape expected{1, static_cast<int64_t>(4 * (i + 1)), kHidden};
        EXPECT_EQ(m_log->compiled[i]->input(0).get_partial_shape(), expected);
        EXPECT_EQ(compiled->level(i)->inputs()[0].get_partial_shape(), expected);
    }
    EXPECT_TRUE(m_log->created.empty());
}

TEST_F(NPUWPyramidElementTest, PublicPortsAreDynamicAlongAxesOnly) {
    auto summed = make(sum_model(), {{0, 1}}, {4, 8});
    EXPECT_EQ(summed->inputs()[0].get_partial_shape(), ov::PartialShape({1, ov::Dimension::dynamic(), kHidden}));
    EXPECT_EQ(summed->outputs()[0].get_partial_shape(), ov::PartialShape({1, kHidden}));
    EXPECT_EQ(summed->inputs()[0].get_names(), std::unordered_set<std::string>{"x"});

    auto scaled = make(scale_model(), {{0, 1}}, {4, 8});
    EXPECT_EQ(scaled->outputs()[0].get_partial_shape(), ov::PartialShape({1, ov::Dimension::dynamic(), kHidden}));
    EXPECT_EQ(scaled->get_runtime_model()->input(0).get_partial_shape(),
              ov::PartialShape({1, ov::Dimension::dynamic(), kHidden}));

    auto offsets = make(offset_model(), {{0, 1, 0}, {1, 1, 1}}, {4, 8});
    EXPECT_EQ(offsets->inputs()[1].get_partial_shape(), ov::PartialShape({1, ov::Dimension::dynamic()}));
    EXPECT_EQ(offsets->level(0)->inputs()[1].get_partial_shape(), ov::PartialShape({1, 5}));
    EXPECT_EQ(offsets->level(1)->inputs()[1].get_partial_shape(), ov::PartialShape({1, 9}));
}

TEST_F(NPUWPyramidElementTest, MakeLevelCallbackBuildsLevels) {
    std::vector<std::size_t> seen;
    Callbacks callbacks;
    callbacks.make_level = [&](const std::shared_ptr<ov::Model>& model, std::size_t size) {
        seen.push_back(size);
        ov::npuw::pyramid::reshape_to_level(model, {{0, 1}}, size);
        model->set_friendly_name("level_" + std::to_string(size));
        return model;
    };
    make(sum_model(), {{0, 1}}, {2, 6}, callbacks);
    EXPECT_EQ(seen, (std::vector<std::size_t>{2, 6}));
    ASSERT_EQ(m_log->compiled.size(), 2u);
    EXPECT_EQ(m_log->compiled[0]->get_friendly_name(), "level_2");
    EXPECT_EQ(m_log->compiled[1]->get_friendly_name(), "level_6");
}

TEST_F(NPUWPyramidElementTest, RejectsInvalidConfiguration) {
    EXPECT_THROW(make(nullptr, {{0, 1}}, {4}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {}, {4}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {{1, 1}}, {4}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {{0, 3}}, {4}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {{0, 1}, {0, 1}}, {4}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {{0, 1}}, {}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {{0, 1}}, {8, 4}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {{0, 1}}, {4, 4}), ov::Exception);
    EXPECT_THROW(make(sum_model(), {{0, 1, -5}}, {4, 8}), ov::Exception);
    EXPECT_THROW(make(stateful_model(), {{0, 1}}, {4}), ov::Exception);
    EXPECT_THROW(CompiledModel(sum_model(), m_plugin, {{0, 1}}, {4}, {}), ov::Exception);
    EXPECT_THROW(CompiledModel(sum_model(),
                               m_plugin,
                               {{0, 1}},
                               {4},
                               [](const std::shared_ptr<ov::Model>&, std::size_t) {
                                   return ov::SoPtr<ov::ICompiledModel>{};
                               }),
                 ov::Exception);
}

TEST_F(NPUWPyramidElementTest, RejectsLevelsBreakingTheContract) {
    const auto with_level = [&](decltype(Callbacks::make_level) make_level) {
        Callbacks callbacks;
        callbacks.make_level = std::move(make_level);
        return make(sum_model(), {{0, 1}}, {4, 8}, callbacks);
    };
    EXPECT_THROW(with_level([](const std::shared_ptr<ov::Model>&, std::size_t) {
                     return std::shared_ptr<ov::Model>{};
                 }),
                 ov::Exception);
    // Not reshaped: the axis stays at the template length.
    EXPECT_THROW(with_level([](const std::shared_ptr<ov::Model>& model, std::size_t) {
                     return model;
                 }),
                 ov::Exception);
    EXPECT_THROW(with_level([](const std::shared_ptr<ov::Model>& model, std::size_t size) {
                     ov::npuw::pyramid::reshape_to_level(model, {{0, 1}}, size);
                     model->get_parameters()[0]->set_element_type(ov::element::f16);
                     model->validate_nodes_and_infer_types();
                     return model;
                 }),
                 ov::Exception);
    EXPECT_THROW(with_level([](const std::shared_ptr<ov::Model>& model, std::size_t size) {
                     ov::npuw::pyramid::reshape_to_level(model, {{0, 1}}, size);
                     model->add_results({std::make_shared<ov::op::v0::Result>(model->get_parameters()[0])});
                     return model;
                 }),
                 ov::Exception);

    // The compiled level must keep the level ports.
    EXPECT_THROW(CompiledModel(sum_model(),
                               m_plugin,
                               {{0, 1}},
                               {4},
                               [log = m_log](const std::shared_ptr<ov::Model>&, std::size_t index) {
                                   return ov::SoPtr<ov::ICompiledModel>{
                                       std::make_shared<EvalCompiledModel>(bias_model(), index, log)};
                               }),
                 ov::Exception);
}

// ---- Runtime ----------------------------------------------------------------------

TEST_F(NPUWPyramidElementTest, DispatchesToSmallestFittingLevel) {
    auto model = sum_model();
    auto compiled = make(model, {{0, 1}}, {4, 8, 12});
    auto req = request(compiled);
    ASSERT_TRUE(req);
    EXPECT_FALSE(req->selected_level().has_value());
    for (std::size_t length = 1; length <= 12; ++length) {
        SCOPED_TRACE(length);
        const auto x = tensor({1, length, kHidden});
        const auto outputs = run(*req, *compiled, {x});
        EXPECT_EQ(req->selected_level(), (length - 1) / 4);
        expect_equal(outputs[0], reference(model, {x})[0]);
    }
    EXPECT_EQ(m_log->infers, (std::map<std::size_t, std::size_t>{{0, 4}, {1, 4}, {2, 4}}));
}

TEST_F(NPUWPyramidElementTest, ExactFitBindsPublicTensorWithoutCopy) {
    auto compiled = make(sum_model(), {{0, 1}}, {4, 8});
    auto req = request(compiled);
    const auto exact = tensor({1, 8, kHidden});
    run(*req, *compiled, {exact});
    EXPECT_EQ(m_log->last_input_ptrs[0], exact.data());

    const auto padded = tensor({1, 5, kHidden});
    run(*req, *compiled, {padded});
    EXPECT_NE(m_log->last_input_ptrs[0], padded.data());
}

TEST_F(NPUWPyramidElementTest, PaddingClearsStaleData) {
    auto compiled = make(sum_model(), {{0, 1}}, {8});
    auto req = request(compiled);
    run(*req, *compiled, {filled({1, 7, kHidden}, 1.f)});
    const auto outputs = run(*req, *compiled, {filled({1, 5, kHidden}, 2.f)});

    std::vector<float> expected(8 * kHidden, 0.f);
    std::fill_n(expected.begin(), 5 * kHidden, 2.f);
    EXPECT_EQ(values(m_log->last_inputs[0]), expected);
    EXPECT_EQ(values(outputs[0]), std::vector<float>(kHidden, 10.f));
}

TEST_F(NPUWPyramidElementTest, NonAxisInputsAreBoundAsIs) {
    auto model = bias_model();
    auto compiled = make(model, {{0, 1}}, {4, 8});
    auto req = request(compiled);
    const auto x = tensor({1, 3, kHidden});
    const auto bias = tensor({1, kHidden}, 5.f);
    const auto outputs = run(*req, *compiled, {x, bias});
    EXPECT_EQ(m_log->last_input_ptrs[1], bias.data());
    expect_equal(outputs[0], reference(model, {x, bias})[0]);
}

TEST_F(NPUWPyramidElementTest, ScaledOutputsAreCropped) {
    auto model = scale_model();
    auto compiled = make(model, {{0, 1}}, {4, 8});
    auto req = request(compiled);
    for (std::size_t length : {1, 4, 5, 8}) {
        SCOPED_TRACE(length);
        const auto x = tensor({1, length, kHidden});
        const auto outputs = run(*req, *compiled, {x});
        expect_equal(outputs[0], reference(model, {x})[0]);
    }
}

TEST_F(NPUWPyramidElementTest, OffsetAxesScaleTogether) {
    auto model = offset_model();
    auto compiled = make(model, {{0, 1, 0}, {1, 1, 1}}, {4, 8});
    auto req = request(compiled);
    const auto k = tensor({1, 6, kHidden});
    const auto mask = tensor({1, 7}, 3.f);
    const auto outputs = run(*req, *compiled, {k, mask});
    EXPECT_EQ(req->selected_level(), 1u);
    EXPECT_EQ(m_log->last_inputs[0].get_shape(), ov::Shape({1, 8, kHidden}));
    EXPECT_EQ(m_log->last_inputs[1].get_shape(), ov::Shape({1, 9}));
    const auto expected = reference(model, {k, mask});
    expect_equal(outputs[0], expected[0]);
    expect_equal(outputs[1], expected[1]);
}

TEST_F(NPUWPyramidElementTest, RequestedSizeIsTheLargestOverAxes) {
    auto compiled = make(offset_model(), {{0, 1, 0}, {1, 1, 1}}, {4, 8});
    auto req = request(compiled);
    const auto outputs = run(*req, *compiled, {tensor({1, 3, kHidden}), tensor({1, 7})});
    EXPECT_EQ(req->selected_level(), 1u);
    EXPECT_EQ(outputs[1].get_shape(), ov::Shape({1, 7}));
}

TEST_F(NPUWPyramidElementTest, RejectsInputsBeyondTheLargestLevel) {
    auto compiled = make(sum_model(), {{0, 1}}, {4, 8});
    auto req = request(compiled);
    EXPECT_THROW(run(*req, *compiled, {tensor({1, 9, kHidden})}), ov::Exception);
    EXPECT_TRUE(m_log->created.empty());
    EXPECT_FALSE(req->selected_level().has_value());
}

TEST_F(NPUWPyramidElementTest, RejectsIncompatibleInputs) {
    auto compiled = make(sum_model(), {{0, 1}}, {4, 8});
    auto req = request(compiled);
    const auto& port = compiled->inputs()[0];
    EXPECT_THROW(req->set_tensor(port, ov::get_tensor_impl(ov::Tensor(ov::element::i32, {1, 4, kHidden}))),
                 ov::Exception);
    EXPECT_THROW(run(*req, *compiled, {tensor({1, 4, kHidden + 1})}), ov::Exception);
    EXPECT_THROW(run(*req, *compiled, {tensor({4, kHidden})}), ov::Exception);
    EXPECT_TRUE(m_log->infers.empty());
}

TEST_F(NPUWPyramidElementTest, LevelRequestsAreCreatedLazilyAndReused) {
    auto compiled = make(sum_model(), {{0, 1}}, {4, 8, 12});
    auto req = request(compiled);
    EXPECT_TRUE(m_log->created.empty());
    run(*req, *compiled, {tensor({1, 3, kHidden})});
    run(*req, *compiled, {tensor({1, 2, kHidden})});
    EXPECT_EQ(m_log->created, (std::map<std::size_t, std::size_t>{{0, 1}}));
    run(*req, *compiled, {tensor({1, 10, kHidden})});
    run(*req, *compiled, {tensor({1, 4, kHidden})});
    EXPECT_EQ(m_log->created, (std::map<std::size_t, std::size_t>{{0, 1}, {2, 1}}));
}

TEST_F(NPUWPyramidElementTest, InferRequestsAreIndependent) {
    auto model = sum_model();
    auto compiled = make(model, {{0, 1}}, {4, 8});
    auto first = request(compiled);
    auto second = request(compiled);
    const auto a = tensor({1, 3, kHidden}, 1.f);
    const auto b = tensor({1, 7, kHidden}, 2.f);
    run(*first, *compiled, {a});
    run(*second, *compiled, {b});
    run(*second, *compiled, {a});
    EXPECT_EQ(m_log->created, (std::map<std::size_t, std::size_t>{{0, 2}, {1, 1}}));
    EXPECT_EQ(first->selected_level(), 0u);
    EXPECT_EQ(second->selected_level(), 0u);
    expect_equal(ov::make_tensor(first->get_tensor(compiled->outputs()[0])), reference(model, {a})[0]);
}

TEST_F(NPUWPyramidElementTest, CallerBoundOutputsAreWrittenInPlace) {
    auto model = scale_model();
    auto compiled = make(model, {{0, 1}}, {4, 8});
    auto req = request(compiled);
    ov::Tensor bound(ov::element::f32, {1, 5, kHidden});
    req->set_tensor(compiled->outputs()[0], ov::get_tensor_impl(bound));

    const auto x = tensor({1, 5, kHidden});
    auto outputs = run(*req, *compiled, {x});
    EXPECT_EQ(outputs[0].data(), bound.data());
    expect_equal(bound, reference(model, {x})[0]);

    const auto shorter = tensor({1, 3, kHidden});
    run(*req, *compiled, {shorter});
    EXPECT_EQ(bound.get_shape(), ov::Shape({1, 3, kHidden}));
    expect_equal(bound, reference(model, {shorter})[0]);
}

TEST_F(NPUWPyramidElementTest, OwnOutputsFollowTheShape) {
    auto compiled = make(scale_model(), {{0, 1}}, {4, 8});
    auto req = request(compiled);
    const auto& port = compiled->outputs()[0];
    EXPECT_EQ(req->get_tensor(port)->get_shape(), ov::Shape({1, 0, kHidden}));

    run(*req, *compiled, {tensor({1, 5, kHidden})});
    const auto first = req->get_tensor(port);
    EXPECT_EQ(first->get_shape(), ov::Shape({1, 5, kHidden}));
    run(*req, *compiled, {tensor({1, 5, kHidden}, 3.f)});
    EXPECT_EQ(req->get_tensor(port)._ptr, first._ptr);
    run(*req, *compiled, {tensor({1, 6, kHidden})});
    EXPECT_EQ(req->get_tensor(port)->get_shape(), ov::Shape({1, 6, kHidden}));
}

TEST_F(NPUWPyramidElementTest, DefaultInputTensorsCanBeFilledInPlace) {
    auto model = sum_model();
    auto compiled = make(model, {{0, 1}}, {4, 8});
    auto req = request(compiled);
    auto input = req->get_tensor(compiled->inputs()[0]);
    ASSERT_TRUE(input);
    EXPECT_EQ(input->get_shape(), ov::Shape({1, 0, kHidden}));

    input->set_shape({1, 6, kHidden});
    const auto x = tensor({1, 6, kHidden});
    x.copy_to(ov::make_tensor(input));
    req->infer();
    expect_equal(ov::make_tensor(req->get_tensor(compiled->outputs()[0])), reference(model, {x})[0]);
}

TEST_F(NPUWPyramidElementTest, WorksThroughAsyncInferRequest) {
    auto model = sum_model();
    auto compiled = make(model, {{0, 1}}, {4, 8});
    auto req = compiled->create_infer_request();
    const auto x = tensor({1, 6, kHidden});
    req->set_tensor(compiled->inputs()[0], ov::get_tensor_impl(x));
    req->start_async();
    req->wait();
    expect_equal(ov::make_tensor(req->get_tensor(compiled->outputs()[0])), reference(model, {x})[0]);
    req->infer();
    expect_equal(ov::make_tensor(req->get_tensor(compiled->outputs()[0])), reference(model, {x})[0]);
}

TEST_F(NPUWPyramidElementTest, OtherDynamicDimsPassThrough) {
    auto model = scale_model({ov::Dimension::dynamic(), 8, kHidden});
    auto compiled = make(model, {{0, 1}}, {4, 8});
    EXPECT_TRUE(compiled->level(0)->inputs()[0].get_partial_shape()[0].is_dynamic());
    auto req = request(compiled);
    const auto x = tensor({3, 5, kHidden});
    const auto outputs = run(*req, *compiled, {x});
    EXPECT_EQ(m_log->last_inputs[0].get_shape(), ov::Shape({3, 8, kHidden}));
    expect_equal(outputs[0], reference(model, {x})[0]);
}

TEST_F(NPUWPyramidElementTest, SingleLevelPadsAndCrops) {
    auto model = scale_model();
    auto compiled = make(model, {{0, 1}}, {8});
    auto req = request(compiled);
    const auto x = tensor({1, 3, kHidden});
    const auto outputs = run(*req, *compiled, {x});
    expect_equal(outputs[0], reference(model, {x})[0]);
}

TEST_F(NPUWPyramidElementTest, ZeroLengthInputsUseTheSmallestLevel) {
    auto model = sum_model();
    auto compiled = make(model, {{0, 1}}, {4, 8});
    auto req = request(compiled);
    const auto outputs = run(*req, *compiled, {ov::Tensor(ov::element::f32, {1, 0, kHidden})});
    EXPECT_EQ(req->selected_level(), 0u);
    EXPECT_EQ(values(outputs[0]), std::vector<float>(kHidden, 0.f));
}

TEST_F(NPUWPyramidElementTest, NonAffineOutputsRequireCallback) {
    auto model = doubled_model();
    const auto x = tensor({1, 3, kHidden});
    {
        auto compiled = make(model, {{0, 1}}, {4, 8});
        auto req = request(compiled);
        EXPECT_THROW(run(*req, *compiled, {x}), ov::Exception);
    }

    Callbacks callbacks;
    callbacks.prepare_output = [](const OutputContext& ctx) -> ov::SoPtr<ov::ITensor> {
        EXPECT_TRUE(ctx.expected.is_dynamic());
        const auto rows = ctx.requested_size;
        const auto level_rows = ctx.level_size;
        auto result = ov::make_tensor(ov::element::f32, ov::Shape{1, 2 * rows, kHidden});
        const auto* src = ctx.tensor->data<const float>();
        auto* dst = result->data<float>();
        std::copy_n(src, rows * kHidden, dst);
        std::copy_n(src + level_rows * kHidden, rows * kHidden, dst + rows * kHidden);
        return result;
    };
    auto compiled = make(model, {{0, 1}}, {4, 8}, callbacks);
    auto req = request(compiled);
    expect_equal(run(*req, *compiled, {x})[0], reference(model, {x})[0]);
}

TEST_F(NPUWPyramidElementTest, RequestedSizeCallbackDrivesDispatch) {
    Callbacks callbacks;
    std::size_t calls = 0;
    callbacks.requested_size = [&](const std::vector<ov::SoPtr<ov::ITensor>>& inputs) {
        ++calls;
        EXPECT_EQ(inputs.size(), 2u);
        return static_cast<std::size_t>(inputs[1]->data<const int64_t>()[0]);
    };
    auto compiled = make(length_model(), {{0, 1}}, {4, 8, 12}, callbacks);
    auto req = request(compiled);

    // A capacity-sized input of which only the leading rows are valid.
    const auto x = tensor({1, 12, kHidden});
    ov::Tensor length(ov::element::i64, {1});
    length.data<int64_t>()[0] = 3;
    run(*req, *compiled, {x, length});
    EXPECT_EQ(calls, 1u);
    EXPECT_EQ(req->selected_level(), 0u);
    ASSERT_EQ(m_log->last_inputs[0].get_shape(), ov::Shape({1, 4, kHidden}));
    const auto all = values(x);
    EXPECT_EQ(values(m_log->last_inputs[0]), std::vector<float>(all.begin(), all.begin() + 4 * kHidden));

    length.data<int64_t>()[0] = 13;
    EXPECT_THROW(run(*req, *compiled, {x, length}), ov::Exception);
}

TEST_F(NPUWPyramidElementTest, SelectLevelCallbackPicksTheLevel) {
    Callbacks callbacks;
    std::vector<std::size_t> requested;
    std::size_t choice = 2;
    callbacks.select_level = [&](std::size_t size, const std::vector<std::size_t>& sizes) {
        requested.push_back(size);
        EXPECT_EQ(sizes, (std::vector<std::size_t>{4, 8, 12}));
        return choice;
    };
    auto model = sum_model();
    auto compiled = make(model, {{0, 1}}, {4, 8, 12}, callbacks);
    auto req = request(compiled);
    const auto x = tensor({1, 3, kHidden});
    expect_equal(run(*req, *compiled, {x})[0], reference(model, {x})[0]);
    EXPECT_EQ(req->selected_level(), 2u);
    EXPECT_EQ(requested, (std::vector<std::size_t>{3}));

    choice = 3;
    EXPECT_THROW(run(*req, *compiled, {x}), ov::Exception);
    choice = 0;
    EXPECT_THROW(run(*req, *compiled, {tensor({1, 6, kHidden})}), ov::Exception);
}

// The 2nd token model case: the current token's mask entry goes to the end of
// the level mask and the current token's row is taken from the end of the
// level present KV.
TEST_F(NPUWPyramidElementTest, CallbacksAdaptMaskAndPresentLayout) {
    Callbacks callbacks;
    callbacks.prepare_input = [](const InputContext& ctx) -> ov::SoPtr<ov::ITensor> {
        if (ctx.index != 1) {
            return ov::npuw::pyramid::default_input(ctx);
        }
        EXPECT_EQ(ctx.axes, (std::vector<std::size_t>{1}));
        const auto src_length = ctx.tensor->get_shape()[1];
        const auto dst_length = ctx.buffer->get_shape()[1];
        EXPECT_EQ(src_length, ctx.requested_size + 1);
        EXPECT_EQ(dst_length, ctx.level_size + 1);
        const auto* src = ctx.tensor->data<const float>();
        auto* dst = ctx.buffer->data<float>();
        std::fill_n(dst, dst_length, 0.f);
        std::copy_n(src, src_length - 1, dst);
        dst[dst_length - 1] = src[src_length - 1];
        return ctx.buffer;
    };
    callbacks.prepare_output = [](const OutputContext& ctx) -> ov::SoPtr<ov::ITensor> {
        if (ctx.index != 1) {
            return ov::npuw::pyramid::default_output(ctx);
        }
        const auto shape = ctx.expected.to_shape();
        const auto past = shape[1] - 1;
        auto result = ov::make_tensor(ov::element::f32, shape);
        const auto* src = ctx.tensor->data<const float>();
        auto* dst = result->data<float>();
        std::copy_n(src, past * kHidden, dst);
        std::copy_n(src + ctx.level_size * kHidden, kHidden, dst + past * kHidden);
        return result;
    };

    auto model = decoder_model();
    auto compiled = make(model, {{0, 1, 0}, {1, 1, 1}}, {4, 8}, callbacks);
    auto req = request(compiled);
    for (std::size_t length : {0, 2, 4, 5, 8}) {
        SCOPED_TRACE(length);
        const std::vector<ov::Tensor> inputs{tensor({1, length, kHidden}, 1.f),
                                             tensor({1, length + 1}, 0.5f),
                                             tensor({1, 1, kHidden}, 3.f)};
        const auto outputs = run(*req, *compiled, inputs);
        const auto expected = reference(model, inputs);
        expect_equal(outputs[0], expected[0]);
        expect_equal(outputs[1], expected[1]);
    }
}

TEST_F(NPUWPyramidElementTest, DefaultLayoutBreaksTheDecoderAsDocumented) {
    // Without callbacks the mask is padded at the end, so the current token's
    // weight lands next to the padded past - the reason the callbacks exist.
    auto model = decoder_model();
    auto compiled = make(model, {{0, 1, 0}, {1, 1, 1}}, {8});
    auto req = request(compiled);
    const std::vector<ov::Tensor> inputs{tensor({1, 3, kHidden}),
                                         filled({1, 4}, 1.f),
                                         filled({1, 1, kHidden}, 100.f)};
    const auto outputs = run(*req, *compiled, inputs);
    EXPECT_NE(values(outputs[0]), values(reference(model, inputs)[0]));
}

TEST_F(NPUWPyramidElementTest, CallbackResultsAreValidated) {
    const auto x = tensor({1, 3, kHidden});
    const auto expect_failure = [&](Callbacks callbacks) {
        auto compiled = make(sum_model(), {{0, 1}}, {4, 8}, callbacks);
        auto req = request(compiled);
        EXPECT_THROW(run(*req, *compiled, {x}), ov::Exception);
    };

    Callbacks callbacks;
    callbacks.prepare_input = [](const InputContext&) {
        return ov::SoPtr<ov::ITensor>{};
    };
    expect_failure(callbacks);
    callbacks.prepare_input = [](const InputContext& ctx) {
        return ctx.tensor;  // not padded to the level shape
    };
    expect_failure(callbacks);
    callbacks.prepare_input = [](const InputContext& ctx) -> ov::SoPtr<ov::ITensor> {
        return ov::make_tensor(ov::element::f16, ctx.buffer->get_shape());
    };
    expect_failure(callbacks);

    callbacks = {};
    callbacks.prepare_output = [](const OutputContext& ctx) -> ov::SoPtr<ov::ITensor> {
        return ov::make_tensor(ov::element::f16, ctx.tensor->get_shape());
    };
    expect_failure(callbacks);
    callbacks.prepare_output = [](const OutputContext&) -> ov::SoPtr<ov::ITensor> {
        return ov::make_tensor(ov::element::f32, ov::Shape{1, kHidden, 1});
    };
    expect_failure(callbacks);
}

TEST_F(NPUWPyramidElementTest, PackedInputsRequireCallbackToPad) {
    auto compiled = make(sum_model(8, ov::element::u4), {{0, 1}}, {4, 8});
    auto req = request(compiled);
    ov::Tensor x(ov::element::u4, {1, 3, kHidden});
    std::memset(x.data(), 0x11, x.get_byte_size());
    EXPECT_THROW(run(*req, *compiled, {x}), ov::Exception);
}

TEST_F(NPUWPyramidElementTest, ForwardsPropertiesAndMemoryRelease) {
    auto compiled = make(sum_model(), {{0, 1}}, {4, 8, 12});
    compiled->set_property({{"KEY", "VALUE"}});
    ASSERT_EQ(m_log->properties.size(), 3u);
    for (const auto& [index, properties] : m_log->properties) {
        EXPECT_EQ(properties.at("KEY").as<std::string>(), "VALUE");
    }
    EXPECT_EQ(compiled->get_property("LEVEL_INDEX").as<std::size_t>(), 2u);
    compiled->release_memory();
    EXPECT_EQ(m_log->released, (std::vector<std::size_t>{0, 1, 2}));

    std::stringstream stream;
    EXPECT_THROW(compiled->export_model(stream), ov::Exception);
}

TEST_F(NPUWPyramidElementTest, ReportsSelectedLevelProfilingAndNoState) {
    auto compiled = make(sum_model(), {{0, 1}}, {4, 8});
    auto req = request(compiled);
    EXPECT_TRUE(req->get_profiling_info().empty());
    EXPECT_TRUE(req->query_state().empty());
    run(*req, *compiled, {tensor({1, 5, kHidden})});
    const auto info = req->get_profiling_info();
    ASSERT_EQ(info.size(), 1u);
    EXPECT_EQ(info[0].node_name, "level_1");
}

}  // namespace
