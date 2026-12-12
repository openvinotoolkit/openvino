// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/pass/make_stateless.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/opsets/opset8_decl.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/init_node_info.hpp"

using namespace testing;
using namespace ov;
using namespace opset8;
using namespace std;

namespace op_util = ov::op::util;

namespace {

const Shape kStateShape{32, 1, 10};

op_util::Variable::Ptr make_variable(const std::string& id, const PartialShape& shape = kStateShape) {
    return std::make_shared<op_util::Variable>(op_util::VariableInfo{shape, element::f32, id});
}

std::shared_ptr<Constant> make_state_constant(const Shape& shape) {
    size_t count = 1;
    for (const auto& dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    return std::make_shared<Constant>(element::f32, shape, vector<float>(count, 1.0f));
}

/**
 * @brief stateful model without results:
 *
 *   ReadValue(x), ReadValue(y) -> Add -> Assign(x)
 *                                      -> Assign(y)
 */
std::shared_ptr<ov::Model> get_stateful_model(const std::string& x_id = "xstate0",
                                              const std::string& y_id = "ystate1") {
    auto variable_x = make_variable(x_id);
    auto variable_y = make_variable(y_id);
    auto read_val_x = make_shared<ReadValue>(variable_x);
    auto read_val_y = make_shared<ReadValue>(variable_y);

    auto node = make_shared<Add>(read_val_x, read_val_y);
    auto assign_x = make_shared<Assign>(node, variable_x);
    auto assign_y = make_shared<Assign>(node, variable_y);
    assign_x->add_control_dependency(read_val_x);
    assign_y->add_control_dependency(read_val_y);

    auto model = make_shared<Model>(ResultVector{}, SinkVector{assign_x, assign_y}, ParameterVector{});
    model->validate_nodes_and_infer_types();
    return model;
}

/**
 * @brief the expected stateless counterpart of get_stateful_model:
 *
 *   Parameter(x), Parameter(y) -> Add -> Result
 *                                      -> Result
 */
std::shared_ptr<ov::Model> get_stateless_ref_model() {
    auto X = make_shared<Parameter>(element::f32, kStateShape);
    auto Y = make_shared<Parameter>(element::f32, kStateShape);
    X->get_output_tensor(0).set_names({"xstate0"});
    Y->get_output_tensor(0).set_names({"ystate1"});
    auto node = make_shared<Add>(X, Y);
    auto model = make_shared<Model>(ResultVector{make_shared<Result>(node), make_shared<Result>(node)},
                                    ParameterVector{X, Y});
    model->validate_nodes_and_infer_types();
    return model;
}

/**
 * @brief converts `model` with a fixture-equivalent pipeline: runtime info is initialized before
 * the transformation so that the post-transformation state can be checked with check_rt_info().
 */
void run_make_stateless(const std::shared_ptr<ov::Model>& model) {
    pass::Manager manager;
    manager.register_pass<ov::pass::InitNodeInfo>();
    manager.register_pass<ov::pass::MakeStateless>();
    manager.run_passes(model);
}

}  // namespace

//
// MakeStateless always exposes the state writes as new Results. The TransformationTestsF fixture
// cannot be used for such cases: its CheckUniqueNames pass requires every Result of the
// transformed model to be known to InitUniqueNames, and a Result added by a transformation is
// not (the same reason LowLatency2 keeps the manual pattern). The read-only case keeps the
// number of Results unchanged, so it runs on the fixture; all other cases keep the manual
// Manager pattern, check runtime info explicitly and compare against structural references.
//

TEST_F(TransformationTestsF, make_stateless_read_only_variable) {
    manager.register_pass<ov::pass::MakeStateless>();
    {
        //   ReadValue(x) -> Multiply(const) -> Result
        auto variable_x = make_variable("xstate0");
        auto read_val_x = make_shared<ReadValue>(variable_x);
        auto constant = make_state_constant(kStateShape);
        auto node = make_shared<Multiply>(read_val_x, constant);
        model = make_shared<Model>(ResultVector{make_shared<Result>(node)}, ParameterVector{});
        model->validate_nodes_and_infer_types();
    }
    {
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        X->get_output_tensor(0).set_names({"xstate0"});
        auto constant = make_state_constant(kStateShape);
        auto node = make_shared<Multiply>(X, constant);
        model_ref = make_shared<Model>(ResultVector{make_shared<Result>(node)}, ParameterVector{X});
        model_ref->validate_nodes_and_infer_types();
    }
}

TEST(TransformationTests, make_stateless) {
    std::shared_ptr<ov::Model> f(nullptr);
    {
        f = get_stateful_model();
        f->validate_nodes_and_infer_types();
    }

    auto f_ref = get_stateless_ref_model();

    run_make_stateless(f);

    OV_ASSERT_NO_THROW(check_rt_info(f));
    OV_ASSERT_NO_THROW(f->validate_nodes_and_infer_types());

    auto res = compare_functions(f, f_ref);
    EXPECT_TRUE(res.first) << res.second;

    EXPECT_EQ(f->get_variables().size(), 0);
    EXPECT_EQ(f->get_sinks().size(), 0);
    EXPECT_EQ(f->get_parameters().size(), 2);
    EXPECT_EQ(f->get_results().size(), 2);
    EXPECT_EQ(f->get_parameters()[0]->get_friendly_name(), "xstate0");
    EXPECT_EQ(f->get_parameters()[1]->get_friendly_name(), "ystate1");
}

TEST(TransformationTests, make_stateless_selected_variables) {
    std::shared_ptr<ov::Model> f(nullptr);
    {
        f = get_stateful_model("state_a", "state_b");
        f->validate_nodes_and_infer_types();
    }

    /**
     * @brief only state_a is converted: state_b keeps its ReadValue, Assign and Variable.
     *
     *   Parameter(a), ReadValue(b) -> Add -> Result
     *                                      -> Assign(b)
     */
    std::shared_ptr<ov::Model> f_ref(nullptr);
    {
        auto variable_b = make_variable("state_b");
        auto read_val_b = make_shared<ReadValue>(variable_b);
        auto A = make_shared<Parameter>(element::f32, kStateShape);
        A->get_output_tensor(0).set_names({"state_a"});
        auto node = make_shared<Add>(A, read_val_b);
        auto result = make_shared<Result>(node);
        auto assign_b = make_shared<Assign>(node, variable_b);
        assign_b->add_control_dependency(read_val_b);
        f_ref = make_shared<Model>(ResultVector{result}, SinkVector{assign_b}, ParameterVector{A});
        f_ref->validate_nodes_and_infer_types();
    }

    pass::Manager manager;
    manager.register_pass<ov::pass::InitNodeInfo>();
    manager.register_pass<ov::pass::MakeStateless>(std::unordered_set<std::string>{"state_a"});
    manager.run_passes(f);

    OV_ASSERT_NO_THROW(check_rt_info(f));
    OV_ASSERT_NO_THROW(f->validate_nodes_and_infer_types());

    auto res = compare_functions(f, f_ref);
    EXPECT_TRUE(res.first) << res.second;

    EXPECT_EQ(f->get_variables().size(), 1);
    EXPECT_EQ(f->get_variables()[0]->get_info().variable_id, "state_b");
    EXPECT_EQ(f->get_sinks().size(), 1);
    EXPECT_EQ(f->get_parameters().size(), 1);
    EXPECT_EQ(f->get_parameters()[0]->get_friendly_name(), "state_a");
    EXPECT_EQ(f->get_results().size(), 1);
}

TEST(TransformationTests, make_stateless_written_but_not_read_variable) {
    std::shared_ptr<ov::Model> f(nullptr);
    {
        // Assign without a corresponding ReadValue:
        //   Parameter -> Result
        //   Parameter -> Assign
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        auto result = make_shared<Result>(X);
        auto variable_x = make_variable("xstate0");
        auto assign_x = make_shared<Assign>(X, variable_x);

        f = make_shared<Model>(ResultVector{result}, SinkVector{assign_x}, ParameterVector{X});
        f->validate_nodes_and_infer_types();
    }

    std::shared_ptr<ov::Model> f_ref(nullptr);
    {
        // the written value is exposed as a second Result instead of being dropped
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        auto result0 = make_shared<Result>(X);
        auto result1 = make_shared<Result>(X);
        f_ref = make_shared<Model>(ResultVector{result0, result1}, ParameterVector{X});
        f_ref->validate_nodes_and_infer_types();
    }

    run_make_stateless(f);

    OV_ASSERT_NO_THROW(check_rt_info(f));
    OV_ASSERT_NO_THROW(f->validate_nodes_and_infer_types());

    auto res = compare_functions(f, f_ref);
    EXPECT_TRUE(res.first) << res.second;

    EXPECT_EQ(f->get_variables().size(), 0);
    EXPECT_EQ(f->get_sinks().size(), 0);
    EXPECT_EQ(f->get_parameters().size(), 1);
    EXPECT_EQ(f->get_results().size(), 2);
}

TEST(TransformationTests, make_stateless_multiple_writers) {
    std::shared_ptr<ov::Model> f(nullptr);
    {
        auto variable_x = make_variable("xstate0");
        auto read_val_x = make_shared<ReadValue>(variable_x);
        auto node = make_shared<Add>(read_val_x, read_val_x);
        auto assign_x0 = make_shared<Assign>(node, variable_x);
        auto assign_x1 = make_shared<Assign>(node, variable_x);
        assign_x0->add_control_dependency(read_val_x);
        assign_x1->add_control_dependency(read_val_x);

        f = make_shared<Model>(ResultVector{}, SinkVector{assign_x0, assign_x1}, ParameterVector{});
        f->validate_nodes_and_infer_types();

        pass::Manager manager;
        manager.register_pass<ov::pass::InitNodeInfo>();
        manager.register_pass<ov::pass::MakeStateless>();
        try {
            manager.run_passes(f);
        } catch (::ov::AssertFailure& ex) {
            EXPECT_STR_CONTAINS(ex.what(), "doesn't support several Assign operations");
            return;
        } catch (...) {
            FAIL() << "Expected ::ov::AssertFailure";
        }
        FAIL() << "Expected ::ov::AssertFailure";
    }
}

TEST(TransformationTests, make_stateless_result_consumes_assign_without_sink) {
    // An Assign consumed by a Result without being registered as a sink must still be
    // converted: the state value stays reachable and no Variable is left behind.
    std::shared_ptr<ov::Model> f(nullptr);
    {
        //   Parameter -> Assign <- Result
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        auto variable_x = make_variable("xstate0");
        auto assign_x = make_shared<Assign>(X, variable_x);
        auto result_on_assign = make_shared<Result>(assign_x);

        f = make_shared<Model>(ResultVector{result_on_assign}, ParameterVector{X});
        f->validate_nodes_and_infer_types();
    }

    std::shared_ptr<ov::Model> f_ref(nullptr);
    {
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        auto result0 = make_shared<Result>(X);
        auto result1 = make_shared<Result>(X);
        f_ref = make_shared<Model>(ResultVector{result0, result1}, ParameterVector{X});
        f_ref->validate_nodes_and_infer_types();
    }

    run_make_stateless(f);

    OV_ASSERT_NO_THROW(check_rt_info(f));
    OV_ASSERT_NO_THROW(f->validate_nodes_and_infer_types());

    auto res = compare_functions(f, f_ref);
    EXPECT_TRUE(res.first) << res.second;

    EXPECT_EQ(f->get_variables().size(), 0);
    EXPECT_EQ(f->get_sinks().size(), 0);
    EXPECT_EQ(f->get_parameters().size(), 1);
    EXPECT_EQ(f->get_results().size(), 2);
}

TEST(TransformationTests, make_stateless_result_consumes_assign_with_sink) {
    // Same as above, but the Assign is additionally registered as a sink; both paths must
    // redirect the data consumers and transfer the control dependents of the sink.
    std::shared_ptr<ov::Model> f(nullptr);
    {
        //   Parameter -> Assign <- Result, with the Assign registered as a sink
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        auto variable_x = make_variable("xstate0");
        auto assign_x = make_shared<Assign>(X, variable_x);
        auto result_on_assign = make_shared<Result>(assign_x);

        f = make_shared<Model>(ResultVector{result_on_assign}, SinkVector{assign_x}, ParameterVector{X});
        f->validate_nodes_and_infer_types();
    }

    std::shared_ptr<ov::Model> f_ref(nullptr);
    {
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        auto result0 = make_shared<Result>(X);
        auto result1 = make_shared<Result>(X);
        f_ref = make_shared<Model>(ResultVector{result0, result1}, ParameterVector{X});
        f_ref->validate_nodes_and_infer_types();
    }

    run_make_stateless(f);

    OV_ASSERT_NO_THROW(check_rt_info(f));
    OV_ASSERT_NO_THROW(f->validate_nodes_and_infer_types());

    auto res = compare_functions(f, f_ref);
    EXPECT_TRUE(res.first) << res.second;

    EXPECT_EQ(f->get_variables().size(), 0);
    EXPECT_EQ(f->get_sinks().size(), 0);
    EXPECT_EQ(f->get_parameters().size(), 1);
    EXPECT_EQ(f->get_results().size(), 2);
}

TEST(TransformationTests, make_stateless_ordered_readers) {
    // Two readers of one variable ordered by a control dependency: merging them into a shared
    // Parameter must not transfer the intra-group edge, otherwise the Parameter would depend
    // on itself and topological validation would fail.
    std::shared_ptr<ov::Model> f(nullptr);
    {
        //   ReadValue(x) -> Add <- ReadValue(x), read1 waits on read0
        auto variable_x = make_variable("xstate0");
        auto read0 = make_shared<ReadValue>(variable_x);
        auto read1 = make_shared<ReadValue>(variable_x);
        read1->add_control_dependency(read0);

        auto node = make_shared<Add>(read0, read1);
        f = make_shared<Model>(ResultVector{make_shared<Result>(node)}, ParameterVector{});
        f->validate_nodes_and_infer_types();
    }

    std::shared_ptr<ov::Model> f_ref(nullptr);
    {
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        X->get_output_tensor(0).set_names({"xstate0"});
        auto node = make_shared<Add>(X, X);
        f_ref = make_shared<Model>(ResultVector{make_shared<Result>(node)}, ParameterVector{X});
        f_ref->validate_nodes_and_infer_types();
    }

    run_make_stateless(f);

    OV_ASSERT_NO_THROW(check_rt_info(f));
    OV_ASSERT_NO_THROW(f->validate_nodes_and_infer_types());

    auto res = compare_functions(f, f_ref);
    EXPECT_TRUE(res.first) << res.second;

    EXPECT_EQ(f->get_variables().size(), 0);
    EXPECT_EQ(f->get_parameters().size(), 1);
    EXPECT_EQ(f->get_results().size(), 1);
}

TEST(TransformationTests, make_stateless_same_id_distinct_variable_objects) {
    // Two ReadValue operations constructed with the same id own distinct Variable objects:
    // all of them must be removed. A get_variable_by_id() based removal would only drop the
    // first matching object and leave the model with an undeclared Variable.
    std::shared_ptr<ov::Model> f(nullptr);
    {
        auto variable_a = make_variable("xstate0");
        auto variable_b = make_variable("xstate0");
        auto read0 = make_shared<ReadValue>(variable_a);
        auto read1 = make_shared<ReadValue>(variable_b);

        auto node = make_shared<Add>(read0, read1);
        f = make_shared<Model>(ResultVector{make_shared<Result>(node)}, ParameterVector{});
        f->validate_nodes_and_infer_types();
    }

    std::shared_ptr<ov::Model> f_ref(nullptr);
    {
        auto X = make_shared<Parameter>(element::f32, kStateShape);
        X->get_output_tensor(0).set_names({"xstate0"});
        auto node = make_shared<Add>(X, X);
        f_ref = make_shared<Model>(ResultVector{make_shared<Result>(node)}, ParameterVector{X});
        f_ref->validate_nodes_and_infer_types();
    }

    run_make_stateless(f);

    OV_ASSERT_NO_THROW(check_rt_info(f));
    OV_ASSERT_NO_THROW(f->validate_nodes_and_infer_types());

    auto res = compare_functions(f, f_ref);
    EXPECT_TRUE(res.first) << res.second;

    EXPECT_EQ(f->get_variables().size(), 0);
    EXPECT_EQ(f->get_parameters().size(), 1);
    EXPECT_EQ(f->get_results().size(), 1);
}

TEST(TransformationTests, make_stateless_dynamic_state_reshape) {
    // The motivating reshape flow: a partially dynamic cache state is converted to a static
    // input by MakeStateless, and the model is then reshaped by the former variable id.
    std::shared_ptr<ov::Model> f(nullptr);
    {
        //   ReadValue(cache, [-1, 2, 8]) -> Multiply(const) -> Result
        //   state_input -> Assign(cache)
        auto variable_cache = make_variable("cache_dyn", PartialShape{-1, 2, 8});
        auto read_cache = make_shared<ReadValue>(variable_cache);
        auto constant = make_state_constant(Shape{1, 2, 8});
        auto node = make_shared<Multiply>(read_cache, constant);
        auto result = make_shared<Result>(node);

        auto input = make_shared<Parameter>(element::f32, PartialShape{-1, 2, 8});
        input->get_output_tensor(0).set_names({"state_input"});
        auto assign = make_shared<Assign>(input, variable_cache);
        assign->add_control_dependency(read_cache);

        f = make_shared<Model>(ResultVector{result}, SinkVector{assign}, ParameterVector{input});
        f->validate_nodes_and_infer_types();

        pass::Manager manager;
        manager.register_pass<ov::pass::InitNodeInfo>();
        manager.register_pass<ov::pass::MakeStateless>();
        manager.run_passes(f);
    }

    EXPECT_EQ(f->get_variables().size(), 0);
    EXPECT_EQ(f->get_sinks().size(), 0);
    ASSERT_EQ(f->get_parameters().size(), 2);
    EXPECT_EQ(f->get_results().size(), 2);

    OV_ASSERT_NO_THROW(f->reshape({{"cache_dyn", Shape{4, 2, 8}}, {"state_input", Shape{4, 2, 8}}}));

    EXPECT_EQ(f->get_parameters()[0]->get_partial_shape(), ov::PartialShape({4, 2, 8}));
    EXPECT_EQ(f->get_parameters()[1]->get_partial_shape(), ov::PartialShape({4, 2, 8}));
}
