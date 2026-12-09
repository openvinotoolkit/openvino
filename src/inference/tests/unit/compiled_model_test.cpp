// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/compiled_model.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <unit_test_utils/mocks/openvino/runtime/mock_iasync_infer_request.hpp>
#include <unit_test_utils/mocks/openvino/runtime/mock_ivariable_state.hpp>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/descriptor_tensor.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/node_util.hpp"
#include "openvino/runtime/iinfer_request.hpp"
#include "openvino/runtime/ivariable_state.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/variable_state.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icompiled_model.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_iplugin.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_isync_infer_request.hpp"

using namespace ::testing;

namespace {

struct CompiledModel_Impl {
    typedef std::shared_ptr<ov::ICompiledModel> ov::CompiledModel::*type;
    friend type get(CompiledModel_Impl);
};

template <typename Tag, typename Tag::type M>
struct Rob {
    friend typename Tag::type get(Tag) {
        return M;
    }
};

template struct Rob<CompiledModel_Impl, &ov::CompiledModel::_impl>;

}  // namespace

class CompiledModelTests : public ::testing::Test {
private:
    std::shared_ptr<ov::Model> create_model() {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 2, 2});
        param->set_friendly_name("Param");
        param->output(0).set_names({"param"});

        auto relu = std::make_shared<ov::op::v0::Relu>(param);
        relu->set_friendly_name("ReLU");
        relu->output(0).set_names({"relu"});

        return std::make_shared<ov::Model>(ov::OutputVector{relu->output(0)}, ov::ParameterVector{param});
    }

protected:
    std::shared_ptr<ov::MockICompiledModel> mock_compiled_model;
    ov::CompiledModel compiled_model;
    std::shared_ptr<ov::IPlugin> plugin;
    std::shared_ptr<const ov::Model> model;

    void TearDown() override {
        mock_compiled_model.reset();
        compiled_model = {};
        plugin = {};
    }

    void SetUp() override {
        model = create_model();
        auto mock_plugin = std::make_shared<ov::MockIPlugin>();
        plugin = mock_plugin;
        mock_compiled_model = std::make_shared<ov::MockICompiledModel>(model, plugin);
        compiled_model.*get(CompiledModel_Impl()) = mock_compiled_model;
    }
};

TEST_F(CompiledModelTests, GetOutputsThrowsIfReturnErr) {
    EXPECT_CALL(*mock_compiled_model.get(), outputs()).Times(1).WillOnce(Throw(std::runtime_error{""}));

    ASSERT_THROW(compiled_model.outputs(), std::runtime_error);
}

TEST_F(CompiledModelTests, GetOutputs) {
    std::vector<ov::Output<const ov::Node>> data;
    EXPECT_CALL(*mock_compiled_model.get(), outputs()).Times(1).WillOnce(ReturnRefOfCopy(model->outputs()));
    OV_ASSERT_NO_THROW(data = compiled_model.outputs());
    ASSERT_EQ(data, model->outputs());
}

TEST_F(CompiledModelTests, GetInputsThrowsIfReturnErr) {
    EXPECT_CALL(*mock_compiled_model.get(), inputs()).Times(1).WillOnce(Throw(std::runtime_error{""}));

    ASSERT_THROW(compiled_model.inputs(), std::runtime_error);
}

TEST_F(CompiledModelTests, GetInputs) {
    EXPECT_CALL(*mock_compiled_model.get(), inputs()).Times(1).WillOnce(ReturnRefOfCopy(model->inputs()));

    std::vector<ov::Output<const ov::Node>> info;
    OV_ASSERT_NO_THROW(info = compiled_model.inputs());
    ASSERT_EQ(info, model->inputs());
}

class CompiledModelWithIInferReqTests : public CompiledModelTests {
protected:
    std::shared_ptr<ov::MockIAsyncInferRequest> mock_infer_request;

    void SetUp() override {
        CompiledModelTests::SetUp();
        mock_infer_request = std::make_shared<ov::MockIAsyncInferRequest>();
    }
};

TEST_F(CompiledModelWithIInferReqTests, CanCreateInferRequest) {
    EXPECT_CALL(*mock_compiled_model.get(), create_infer_request()).WillOnce(Return(mock_infer_request));
    ov::InferRequest actualInferReq;
    OV_ASSERT_NO_THROW(actualInferReq = compiled_model.create_infer_request());
}

TEST_F(CompiledModelWithIInferReqTests, CreateInferRequestThrowsIfReturnNotOK) {
    EXPECT_CALL(*mock_compiled_model.get(), create_infer_request()).WillOnce(Throw(std::runtime_error{""}));
    ASSERT_THROW(compiled_model.create_infer_request(), std::runtime_error);
}

TEST_F(CompiledModelWithIInferReqTests, QueryStateThrowsIfReturnErr) {
    EXPECT_CALL(*mock_compiled_model.get(), create_infer_request()).WillOnce(Return(mock_infer_request));
    ov::InferRequest actualInferReq;
    OV_ASSERT_NO_THROW(actualInferReq = compiled_model.create_infer_request());
    EXPECT_CALL(*mock_infer_request.get(), query_state()).Times(1).WillOnce(Throw(std::runtime_error{""}));
    EXPECT_THROW(actualInferReq.query_state(), std::runtime_error);
}

TEST_F(CompiledModelWithIInferReqTests, QueryState) {
    EXPECT_CALL(*mock_compiled_model.get(), create_infer_request()).WillOnce(Return(mock_infer_request));
    ov::InferRequest actualInferReq;
    OV_ASSERT_NO_THROW(actualInferReq = compiled_model.create_infer_request());
    ov::SoPtr<ov::IVariableState> state = std::make_shared<ov::MockIVariableState>();
    EXPECT_CALL(*mock_infer_request.get(), query_state())
        .Times(1)
        .WillOnce(Return(std::vector<ov::SoPtr<ov::IVariableState>>(1, state)));
    std::vector<ov::VariableState> MemState_v;
    MemState_v = actualInferReq.query_state();
    EXPECT_EQ(MemState_v.size(), 1);
}

class CompiledModelBaseTests : public ::testing::Test {
protected:
    std::shared_ptr<ov::MockICompiledModel> mock_compiled_model;
    ov::CompiledModel compiled_model;
    std::shared_ptr<ov::IPlugin> plugin;

    void SetUp() override {
        auto mock_plugin = std::make_shared<ov::MockIPlugin>();
        plugin = mock_plugin;
        mock_compiled_model = std::make_shared<ov::MockICompiledModel>(nullptr, plugin);
        compiled_model.*get(CompiledModel_Impl()) = mock_compiled_model;
    }
};

// CreateInferRequest
TEST_F(CompiledModelBaseTests, canForwardCreateInferRequest) {
    auto inferReqInternal = std::make_shared<ov::MockIAsyncInferRequest>();
    EXPECT_CALL(*mock_compiled_model.get(), create_infer_request()).Times(1).WillRepeatedly(Return(inferReqInternal));
    OV_ASSERT_NO_THROW(compiled_model.create_infer_request());
}

TEST_F(CompiledModelBaseTests, canReportErrorInCreateInferRequest) {
    EXPECT_CALL(*mock_compiled_model.get(), create_infer_request()).WillOnce(Throw(std::runtime_error("compare")));
    OV_EXPECT_THROW_HAS_SUBSTRING(compiled_model.create_infer_request(), std::runtime_error, "compare");
}

// Export
TEST_F(CompiledModelBaseTests, canForwardExport) {
    std::stringstream out_model;
    EXPECT_CALL(*mock_compiled_model.get(), export_model(_)).Times(1);
    EXPECT_NO_THROW(compiled_model.export_model(out_model));
}

TEST_F(CompiledModelBaseTests, canReportErrorInExport) {
    std::stringstream out_model;
    EXPECT_CALL(*mock_compiled_model.get(), export_model(_)).WillOnce(Throw(std::runtime_error("compare")));
    OV_EXPECT_THROW_HAS_SUBSTRING(compiled_model.export_model(out_model), std::runtime_error, "compare");
}

namespace ov::test {

using Names = std::unordered_set<std::string>;
using Ports = std::vector<ov::Output<const ov::Node>>;

enum class Source { PARAMETER, SHARED_RELU, OWN_RELU };

struct PortsCase {
    std::string name;
    Source source;
    std::vector<Names> result_names;  // empty set: Result without own names
};

class CompiledModelPortsTest : public TestWithParam<std::tuple<PortsCase, bool>> {
protected:
    // input -> Results | input -> Relu -> Results | input -> Relu per Result -> Result
    static std::shared_ptr<ov::Model> make_ports_model(const PortsCase& test_case) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2});
        ov::op::util::set_name(*input, "input");
        auto make_relu = [&](const std::string& name) {
            auto relu = std::make_shared<ov::op::v0::Relu>(input);
            ov::op::util::set_name(*relu, name);
            return relu->output(0);
        };
        const auto shared = test_case.source == Source::SHARED_RELU ? make_relu("source") : input->output(0);
        ov::ResultVector results;
        for (const auto& names : test_case.result_names) {
            const auto idx = std::to_string(results.size());
            auto result = std::make_shared<ov::op::v0::Result>(
                test_case.source == Source::OWN_RELU ? make_relu("source_" + idx) : shared);
            result->set_friendly_name("result_" + idx);
            if (!names.empty()) {
                result->output(0).set_names(names);
            }
            results.push_back(result);
        }
        return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
    }

    static size_t tensor_id(const ov::Output<const ov::Node>& port) {
        return ov::descriptor::TensorExtension::get_descriptor(port.get_tensor()).pointer_hash();
    }

    static std::vector<Names> port_names(const Ports& ports) {
        std::vector<Names> names;
        for (const auto& port : ports) {
            names.push_back(port.get_names());
        }
        return names;
    }

    static Ports all_ports(const Ports& inputs, const Ports& outputs) {
        auto ports = inputs;
        ports.insert(ports.end(), outputs.begin(), outputs.end());
        return ports;
    }

    // Index of the first port that shares the tensor with each port.
    static std::vector<size_t> first_port_with_same_tensor(const Ports& ports) {
        std::vector<size_t> ids, pattern;
        for (const auto& port : ports) {
            ids.push_back(tensor_id(port));
        }
        for (const auto id : ids) {
            pattern.push_back(std::find(ids.begin(), ids.end(), id) - ids.begin());
        }
        return pattern;
    }

    static void set_new_tensor_on_each_port(ov::ISyncInferRequest& request, const Ports& ports) {
        for (const auto& port : ports) {
            request.set_tensor(port, {ov::make_tensor(ov::element::f32, ov::Shape{1, 2}), nullptr});
        }
    }

    static std::vector<std::shared_ptr<ov::ITensor>> request_tensors(const ov::ISyncInferRequest& request,
                                                                     const Ports& ports) {
        std::vector<std::shared_ptr<ov::ITensor>> tensors;
        for (const auto& port : ports) {
            tensors.push_back(request.get_tensor(port)._ptr);
        }
        return tensors;
    }

    void SetUp() override {
        const auto& [test_case, clone] = GetParam();
        model = make_ports_model(test_case);
        expected_inputs = port_names(model->inputs());
        expected_outputs = port_names(model->outputs());
        compiled = std::make_shared<ov::MockICompiledModel>(clone ? model->clone() : model, plugin);
        ON_CALL(*compiled, inputs()).WillByDefault(ReturnRef(compiled->ov::ICompiledModel::inputs()));
        ON_CALL(*compiled, outputs()).WillByDefault(ReturnRef(compiled->ov::ICompiledModel::outputs()));
    }

    std::shared_ptr<const ov::Model> model;
    std::vector<Names> expected_inputs, expected_outputs;
    std::shared_ptr<ov::IPlugin> plugin = std::make_shared<ov::MockIPlugin>();
    std::shared_ptr<ov::MockICompiledModel> compiled;
};

TEST_P(CompiledModelPortsTest, port_names_match_model) {
    EXPECT_EQ(port_names(compiled->ov::ICompiledModel::inputs()), expected_inputs);
    EXPECT_EQ(port_names(compiled->ov::ICompiledModel::outputs()), expected_outputs);
}

TEST_P(CompiledModelPortsTest, compile_does_not_change_model_names) {
    EXPECT_EQ(port_names(model->inputs()), expected_inputs);
    EXPECT_EQ(port_names(model->outputs()), expected_outputs);
}

TEST_P(CompiledModelPortsTest, ports_share_tensors_as_model) {
    const auto model_ports = all_ports(model->inputs(), model->outputs());
    const auto compiled_ports =
        all_ports(compiled->ov::ICompiledModel::inputs(), compiled->ov::ICompiledModel::outputs());
    EXPECT_EQ(first_port_with_same_tensor(compiled_ports), first_port_with_same_tensor(model_ports));
}

TEST_P(CompiledModelPortsTest, infer_request_finds_model_ports) {
    ov::MockISyncInferRequest request(compiled);
    const auto model_ports = all_ports(model->inputs(), model->outputs());
    const auto compiled_ports =
        all_ports(compiled->ov::ICompiledModel::inputs(), compiled->ov::ICompiledModel::outputs());
    OV_ASSERT_NO_THROW(set_new_tensor_on_each_port(request, model_ports));
    EXPECT_EQ(request_tensors(request, compiled_ports), request_tensors(request, model_ports));
}

INSTANTIATE_TEST_SUITE_P(
    ICompiledModel,
    CompiledModelPortsTest,
    Combine(Values(PortsCase{"relu_named", Source::SHARED_RELU, {{"out"}}},
                   PortsCase{"relu_implicit", Source::SHARED_RELU, {{}}},
                   PortsCase{"param_named", Source::PARAMETER, {{"out"}}},
                   PortsCase{"param_implicit", Source::PARAMETER, {{}}},
                   PortsCase{"param_same_name", Source::PARAMETER, {{"input"}}},
                   PortsCase{"relu_two_named", Source::SHARED_RELU, {{"first"}, {"second"}}},
                   PortsCase{"relu_two_multi_named", Source::SHARED_RELU, {{"first", "alias"}, {"second"}}},
                   PortsCase{"relu_two_first_implicit", Source::SHARED_RELU, {{}, {"second"}}},
                   PortsCase{"relu_two_second_implicit", Source::SHARED_RELU, {{"first"}, {}}},
                   PortsCase{"relu_two_implicit", Source::SHARED_RELU, {{}, {}}},
                   PortsCase{"relu_three_named", Source::SHARED_RELU, {{"first"}, {"second"}, {"third"}}},
                   PortsCase{"param_two_named", Source::PARAMETER, {{"first"}, {"second"}}},
                   PortsCase{"param_three_named", Source::PARAMETER, {{"first"}, {"second"}, {"third"}}},
                   PortsCase{"param_two_second_implicit", Source::PARAMETER, {{"first"}, {}}},
                   PortsCase{"own_relu_two_named", Source::OWN_RELU, {{"first"}, {"second"}}},
                   PortsCase{"own_relu_two_implicit", Source::OWN_RELU, {{}, {}}}),
            Bool()),
    [](const TestParamInfo<std::tuple<PortsCase, bool>>& info) {
        return std::get<0>(info.param).name + (std::get<1>(info.param) ? "_cloned" : "");
    });

}  // namespace ov::test
