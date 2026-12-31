// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <set>

#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/util/op_types.hpp"
#include "partitioning/patterns/opt.hpp"

namespace {

using namespace ov;

struct SharedWeightModel {
    std::shared_ptr<Model> model;
    std::shared_ptr<op::v0::Constant> weight;
    std::shared_ptr<op::v0::Convert> convert;
    std::vector<std::shared_ptr<op::v1::Add>> readers;
};

SharedWeightModel make_model(std::size_t reader_count) {
    SharedWeightModel m;
    m.weight = op::v0::Constant::create(element::u8, Shape{4}, {0, 1, 127, 255});
    m.convert = std::make_shared<op::v0::Convert>(m.weight, element::f32);
    m.convert->set_friendly_name("weight_convert");
    auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{4});
    ResultVector results;
    for (std::size_t i = 0; i < reader_count; ++i) {
        auto add = std::make_shared<op::v1::Add>(input, m.convert);
        add->set_friendly_name("reader_" + std::to_string(i));
        m.readers.push_back(add);
        results.push_back(std::make_shared<op::v0::Result>(add));
    }
    m.model = std::make_shared<Model>(results, ParameterVector{input});
    return m;
}

TEST(UntangleWeightConvertsTest, GivesEachReaderIndependentConvertWithSharedWeight) {
    auto m = make_model(3);
    m.convert->get_rt_info()["test_attribute"] = std::string("preserved");

    npuw::patterns::opt::untangleWeightConverts(m.model);

    std::set<const Node*> converts;
    std::set<std::string> names;
    for (const auto& reader : m.readers) {
        const auto convert = as_type_ptr<op::v0::Convert>(reader->input_value(1).get_node_shared_ptr());
        ASSERT_NE(convert, nullptr);
        converts.insert(convert.get());
        names.insert(convert->get_friendly_name());
        EXPECT_EQ(convert->input_value(0).get_node_shared_ptr(), m.weight);
        EXPECT_EQ(convert->get_destination_type(), element::f32);
        EXPECT_EQ(convert->get_shape(), Shape{4});
        EXPECT_EQ(convert->output(0).get_target_inputs().size(), 1u);
        EXPECT_EQ(convert->get_rt_info().at("test_attribute").as<std::string>(), "preserved");
    }
    EXPECT_EQ(converts.size(), 3u);
    EXPECT_EQ(names.size(), 3u);
    EXPECT_EQ(m.readers.front()->input_value(1).get_node_shared_ptr(), m.convert);
    EXPECT_NO_THROW(m.model->validate_nodes_and_infer_types());
}

TEST(UntangleWeightConvertsTest, PreservesNumericalOutputs) {
    auto m = make_model(3);
    Tensor input(element::f32, Shape{4});
    for (std::size_t i = 0; i < input.get_size(); ++i) {
        input.data<float>()[i] = static_cast<float>(i) - 2.f;
    }
    TensorVector before(3), after(3);
    for (std::size_t i = 0; i < before.size(); ++i) {
        before[i] = Tensor(element::f32, Shape{4});
        after[i] = Tensor(element::f32, Shape{4});
    }
    ASSERT_TRUE(m.model->evaluate(before, TensorVector{input}));

    npuw::patterns::opt::untangleWeightConverts(m.model);

    ASSERT_TRUE(m.model->evaluate(after, TensorVector{input}));
    for (std::size_t i = 0; i < after.size(); ++i) {
        for (std::size_t j = 0; j < input.get_size(); ++j) {
            EXPECT_EQ(after[i].data<float>()[j], before[i].data<float>()[j]);
        }
    }
}

TEST(UntangleWeightConvertsTest, WeightCutOffDoesNotModifyOtherReaders) {
    auto m = make_model(2);
    npuw::patterns::opt::untangleWeightConverts(m.model);
    auto first = m.readers[0]->input_value(1).get_node_shared_ptr();
    auto second = m.readers[1]->input_value(1).get_node_shared_ptr();
    auto closure = std::make_shared<op::v0::Parameter>(element::u8, Shape{4});

    first->input(0).replace_source_output(closure);

    EXPECT_EQ(first->input_value(0).get_node_shared_ptr(), closure);
    EXPECT_EQ(second->input_value(0).get_node_shared_ptr(), m.weight);
    auto first_model = std::make_shared<Model>(ResultVector{m.model->get_results()[0]},
                                               ParameterVector{m.model->get_parameters()[0], closure});
    auto second_model =
        std::make_shared<Model>(ResultVector{m.model->get_results()[1]}, ParameterVector{m.model->get_parameters()[0]});
    EXPECT_NO_THROW(first_model->validate_nodes_and_infer_types());
    EXPECT_NO_THROW(second_model->validate_nodes_and_infer_types());
}

TEST(UntangleWeightConvertsTest, LeavesSingleReaderUnchangedAndIsIdempotent) {
    for (std::size_t count : {1u, 3u}) {
        auto m = make_model(count);
        npuw::patterns::opt::untangleWeightConverts(m.model);
        NodeVector converts;
        for (const auto& reader : m.readers) {
            converts.push_back(reader->input_value(1).get_node_shared_ptr());
        }

        npuw::patterns::opt::untangleWeightConverts(m.model);

        for (std::size_t i = 0; i < count; ++i) {
            EXPECT_EQ(m.readers[i]->input_value(1).get_node_shared_ptr(), converts[i]);
        }
        EXPECT_EQ(converts.front(), m.convert);
    }
}

TEST(UntangleWeightConvertsTest, LeavesActivationConvertShared) {
    auto input = std::make_shared<op::v0::Parameter>(element::u8, Shape{4});
    auto convert = std::make_shared<op::v0::Convert>(input, element::f32);
    auto add = std::make_shared<op::v1::Add>(convert, convert);
    auto model = std::make_shared<Model>(ResultVector{std::make_shared<op::v0::Result>(add)}, ParameterVector{input});

    npuw::patterns::opt::untangleWeightConverts(model);

    EXPECT_EQ(add->input_value(0).get_node_shared_ptr(), convert);
    EXPECT_EQ(add->input_value(1).get_node_shared_ptr(), convert);
    EXPECT_NO_THROW(model->validate_nodes_and_infer_types());
}

TEST(UntangleWeightConvertsTest, HandlesMultiplePortsOfSameReader) {
    auto m = make_model(1);
    m.readers[0]->input(0).replace_source_output(m.convert);

    npuw::patterns::opt::untangleWeightConverts(m.model);

    EXPECT_NE(m.readers[0]->input_value(0), m.readers[0]->input_value(1));
    for (const auto& input : m.readers[0]->input_values()) {
        EXPECT_EQ(input.get_node_shared_ptr()->input_value(0).get_node_shared_ptr(), m.weight);
    }
    EXPECT_NO_THROW(m.model->validate_nodes_and_infer_types());
}

TEST(UntangleWeightConvertsTest, ProducesStableNamesForEquivalentGraphs) {
    auto first = make_model(3);
    auto second = make_model(3);
    npuw::patterns::opt::untangleWeightConverts(first.model);
    npuw::patterns::opt::untangleWeightConverts(second.model);

    for (std::size_t i = 0; i < first.readers.size(); ++i) {
        EXPECT_EQ(first.readers[i]->input_value(1).get_node()->get_friendly_name(),
                  second.readers[i]->input_value(1).get_node()->get_friendly_name());
    }
}

// --- untangleSharedMatMulWeights ---------------------------------------------------------

struct SharedMatMulWeightModel {
    std::shared_ptr<Model> model;
    std::shared_ptr<Node> weight;  // The node shared by all MatMuls
    std::shared_ptr<op::v0::Constant> weight_const;
    std::vector<std::shared_ptr<op::v0::MatMul>> readers;
};

// decompression = false: f32 Const[8,4] -> N x MatMul
// decompression = true:  u8 Const[2,16] -> Convert(f16) -> Multiply(scale) -> Reshape[8,4] -> Convert(f32) -> N x
// MatMul
SharedMatMulWeightModel make_matmul_model(std::size_t reader_count, bool decompression) {
    SharedMatMulWeightModel m;
    if (decompression) {
        std::vector<uint8_t> values(32);
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<uint8_t>(i * 7);
        }
        m.weight_const = op::v0::Constant::create(element::u8, Shape{2, 16}, values);
        auto cvt = std::make_shared<op::v0::Convert>(m.weight_const, element::f16);
        auto scale = op::v0::Constant::create(element::f16, Shape{2, 1}, {0.5f, 0.25f});
        auto mul = std::make_shared<op::v1::Multiply>(cvt, scale);
        auto shape = op::v0::Constant::create(element::i64, Shape{2}, {8, 4});
        auto reshape = std::make_shared<op::v1::Reshape>(mul, shape, false);
        m.weight = std::make_shared<op::v0::Convert>(reshape, element::f32);
    } else {
        std::vector<float> values(32);
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(i) * 0.1f;
        }
        m.weight_const = op::v0::Constant::create(element::f32, Shape{8, 4}, values);
        m.weight = m.weight_const;
    }
    m.weight->set_friendly_name("shared_weight");
    auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 8});
    ResultVector results;
    for (std::size_t i = 0; i < reader_count; ++i) {
        auto mm = std::make_shared<op::v0::MatMul>(input, m.weight);
        mm->set_friendly_name("matmul_" + std::to_string(i));
        m.readers.push_back(mm);
        results.push_back(std::make_shared<op::v0::Result>(mm));
    }
    m.model = std::make_shared<Model>(results, ParameterVector{input});
    return m;
}

std::shared_ptr<op::v0::Constant> find_weight_const(const std::shared_ptr<Node>& node) {
    auto n = node;
    while (!ov::op::util::is_constant(n)) {
        n = n->input_value(0).get_node_shared_ptr();
    }
    return as_type_ptr<op::v0::Constant>(n);
}

class UntangleSharedMatMulWeightsTest : public ::testing::TestWithParam<bool> {};

TEST_P(UntangleSharedMatMulWeightsTest, GivesEachMatMulPrivateWeight) {
    auto m = make_matmul_model(3, GetParam());
    Tensor in(element::f32, Shape{1, 8});
    for (std::size_t i = 0; i < in.get_size(); ++i) {
        in.data<float>()[i] = static_cast<float>(i) - 3.f;
    }
    TensorVector before(3), after(3);
    for (std::size_t i = 0; i < 3; ++i) {
        before[i] = Tensor(element::f32, Shape{1, 4});
        after[i] = Tensor(element::f32, Shape{1, 4});
    }
    ASSERT_TRUE(m.model->evaluate(before, TensorVector{in}));
    m.weight_const->get_rt_info()[WeightlessCacheAttribute::get_type_info_static()] =
        WeightlessCacheAttribute(m.weight_const->get_byte_size(), 4242u, m.weight_const->get_element_type());

    npuw::patterns::opt::untangleSharedMatMulWeights(m.model);

    std::set<const Node*> weights, consts;
    std::set<std::string> names;
    for (const auto& mm : m.readers) {
        auto w = mm->input_value(1).get_node_shared_ptr();
        EXPECT_EQ(w->output(0).get_target_inputs().size(), 1u);
        weights.insert(w.get());
        names.insert(w->get_friendly_name());
        auto c = find_weight_const(w);
        ASSERT_NE(c, nullptr);
        EXPECT_EQ(c->output(0).get_target_inputs().size(), 1u);
        EXPECT_EQ(c->get_data_ptr(), m.weight_const->get_data_ptr());  // Data is shared, not copied
        // The location in the weights file is preserved (no extra copy for weightless export)
        auto wl_attr = c->get_rt_info().find(WeightlessCacheAttribute::get_type_info_static());
        ASSERT_NE(wl_attr, c->get_rt_info().end());
        EXPECT_EQ(wl_attr->second.as<WeightlessCacheAttribute>().bin_offset, 4242u);
        consts.insert(c.get());
    }
    EXPECT_EQ(weights.size(), 3u);
    EXPECT_EQ(consts.size(), 3u);
    EXPECT_EQ(names.size(), 3u);
    EXPECT_EQ(m.readers.front()->input_value(1).get_node_shared_ptr(), m.weight);
    EXPECT_NO_THROW(m.model->validate_nodes_and_infer_types());

    ASSERT_TRUE(m.model->evaluate(after, TensorVector{in}));
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < after[i].get_size(); ++j) {
            EXPECT_EQ(after[i].data<float>()[j], before[i].data<float>()[j]);
        }
    }

    // Idempotent
    NodeVector weights_after;
    for (const auto& mm : m.readers) {
        weights_after.push_back(mm->input_value(1).get_node_shared_ptr());
    }
    npuw::patterns::opt::untangleSharedMatMulWeights(m.model);
    for (std::size_t i = 0; i < m.readers.size(); ++i) {
        EXPECT_EQ(m.readers[i]->input_value(1).get_node_shared_ptr(), weights_after[i]);
    }
}

INSTANTIATE_TEST_SUITE_P(UntangleSharedMatMulWeights,
                         UntangleSharedMatMulWeightsTest,
                         ::testing::Values(false, true),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? std::string("DecompressionChain") : std::string("PlainConstant");
                         });

TEST(UntangleSharedMatMulWeightsTest, LeavesNonMatMulReadersShared) {
    auto m = make_matmul_model(2, false);
    // An extra non-MatMul reader (e.g. a tied embedding Gather) - keep the weight shared
    auto indices = op::v0::Constant::create(element::i32, Shape{1}, {0});
    auto axis = op::v0::Constant::create(element::i32, Shape{}, {0});
    auto gather = std::make_shared<op::v8::Gather>(m.weight, indices, axis);
    m.model->add_results({std::make_shared<op::v0::Result>(gather)});

    npuw::patterns::opt::untangleSharedMatMulWeights(m.model);

    for (const auto& mm : m.readers) {
        EXPECT_EQ(mm->input_value(1).get_node_shared_ptr(), m.weight);
    }
    EXPECT_EQ(gather->input_value(0).get_node_shared_ptr(), m.weight);
}

TEST(UntangleSharedMatMulWeightsTest, LeavesActivationsShared) {
    // Shared activation (Parameter-rooted) read by MatMuls as the 2nd input
    auto act = std::make_shared<op::v0::Parameter>(element::f16, Shape{8, 4});
    auto cvt = std::make_shared<op::v0::Convert>(act, element::f32);
    auto input = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 8});
    auto mm0 = std::make_shared<op::v0::MatMul>(input, cvt);
    auto mm1 = std::make_shared<op::v0::MatMul>(input, cvt);
    auto model = std::make_shared<Model>(
        ResultVector{std::make_shared<op::v0::Result>(mm0), std::make_shared<op::v0::Result>(mm1)},
        ParameterVector{input, act});

    npuw::patterns::opt::untangleSharedMatMulWeights(model);

    EXPECT_EQ(mm0->input_value(1).get_node_shared_ptr(), cvt);
    EXPECT_EQ(mm1->input_value(1).get_node_shared_ptr(), cvt);
}

TEST(UntangleSharedMatMulWeightsTest, LeavesConstantOnActivationPortShared) {
    auto c = op::v0::Constant::create(element::f32, Shape{1, 8}, std::vector<float>(8, 1.f));
    auto w0 = std::make_shared<op::v0::Parameter>(element::f32, Shape{8, 4});
    auto w1 = std::make_shared<op::v0::Parameter>(element::f32, Shape{8, 4});
    auto mm0 = std::make_shared<op::v0::MatMul>(c, w0);
    auto mm1 = std::make_shared<op::v0::MatMul>(c, w1);
    auto model = std::make_shared<Model>(
        ResultVector{std::make_shared<op::v0::Result>(mm0), std::make_shared<op::v0::Result>(mm1)},
        ParameterVector{w0, w1});

    npuw::patterns::opt::untangleSharedMatMulWeights(model);

    EXPECT_EQ(mm0->input_value(0).get_node_shared_ptr(), c);
    EXPECT_EQ(mm1->input_value(0).get_node_shared_ptr(), c);
}

}  // namespace
