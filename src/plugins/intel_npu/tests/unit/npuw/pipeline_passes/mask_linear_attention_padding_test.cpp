// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/mask_linear_attention_padding.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "llm_pass_test_fixture.hpp"
#include "npuw_transformations/kv_axes_position.hpp"
#include "npuw_transformations/optimize_lincache_layout.hpp"
#include "npuw_transformations/reshape_to_static.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/openvino.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"

namespace {

using ov::test::npuw::RecordingFactory;

constexpr uint32_t kTotal = 32;  // static attention_mask length of the prefill model
constexpr uint32_t kStored = 8;  // tokens already processed by the previous chunks

class MaskLinearAttentionPaddingTest : public ov::test::npuw::LLMPassTestFixture {
protected:
    static std::shared_ptr<ov::Model> stateless(std::shared_ptr<ov::Model> model) {
        ov::pass::StatefulToStateless().run_on_model(model);
        return model;
    }

    // Static prefill model as NPUW builds it for a chunked prefill with the given chunk size.
    static std::shared_ptr<ov::Model> make_static(const std::shared_ptr<ov::Model>& stateless_model, uint32_t chunk) {
        auto model = stateless_model->clone();
        ov::npuw::ReshapeToStatic(chunk, kTotal, ov::npuw::KVAxesPosition{0u, 2u}, 0u, 0u, true).run_on_model(model);
        return model;
    }

    static std::map<std::string, ov::Tensor> run(const std::shared_ptr<ov::Model>& model,
                                                 uint32_t chunk,
                                                 uint32_t padding,
                                                 const std::map<std::string, ov::Tensor>& lincache_past) {
        ov::Core core;
        auto compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32));
        auto request = compiled.create_infer_request();

        for (const auto& input : compiled.inputs()) {
            const auto name = input.get_any_name();
            auto tensor = request.get_tensor(input);
            std::memset(tensor.data(), 0, tensor.get_byte_size());
            if (name == "input_ids") {
                auto* ids = tensor.data<int64_t>();
                // Real tokens right-aligned, `padding` pad tokens in front of them.
                for (uint32_t i = padding; i < chunk; ++i) {
                    ids[i] = 3 + 7 * (i - padding);
                }
            } else if (name == "attention_mask") {
                auto* mask = tensor.data<int64_t>();
                for (uint32_t i = 0; i < kStored; ++i) {
                    mask[i] = 1;
                }
                for (uint32_t i = kTotal - chunk + padding; i < kTotal; ++i) {
                    mask[i] = 1;
                }
            } else if (name == "position_ids") {
                auto* pos = tensor.data<int64_t>();
                for (uint32_t i = padding; i < chunk; ++i) {
                    pos[i] = kStored + i - padding;
                }
            } else if (lincache_past.count(name)) {
                lincache_past.at(name).copy_to(tensor);
            }
        }
        request.infer();

        std::map<std::string, ov::Tensor> outputs;
        for (const auto& output : compiled.outputs()) {
            const auto name = output.get_any_name();
            if (name.find("cache_params.present") != std::string::npos || name == "logits" ||
                name.find("aux_") == 0) {
                ov::Tensor copy(output.get_element_type(), output.get_shape());
                request.get_tensor(output).copy_to(copy);
                outputs[name] = copy;
            }
        }
        return outputs;
    }

    static std::map<std::string, ov::Tensor> make_lincache_past(const std::shared_ptr<ov::Model>& model) {
        std::map<std::string, ov::Tensor> past;
        size_t seed = 1;
        for (const auto& input : model->inputs()) {
            const auto name = input.get_any_name();
            if (name.find("cache_params.past") == std::string::npos) {
                continue;
            }
            ov::Tensor tensor(input.get_element_type(), input.get_shape());
            auto* data = tensor.data<float>();
            for (size_t i = 0; i < tensor.get_size(); ++i) {
                data[i] = 0.5f * std::sin(0.37f * static_cast<float>(i + 11 * seed));
            }
            ++seed;
            past[name] = tensor;
        }
        return past;
    }

    // Number of Loop inputs (summed over all Loops) that are fed by a Multiply, i.e. masked g / beta.
    static size_t count_masked_loop_inputs(const std::shared_ptr<ov::Model>& model) {
        size_t masked = 0;
        for (const auto& node : model->get_ordered_ops()) {
            if (auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node)) {
                for (const auto& desc : loop->get_input_descriptions()) {
                    masked += ov::is_type<ov::op::v1::Multiply>(loop->input_value(desc->m_input_index).get_node());
                }
            }
        }
        return masked;
    }

    // Feeds the gate of every recurrence Loop in f16 and converts it back in the body right before Exp,
    // the mixed-precision layout FuseGatedDeltaNet also accepts.
    static void convert_gate_before_exp(const std::shared_ptr<ov::Model>& model) {
        for (const auto& node : model->get_ordered_ops()) {
            const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node);
            if (!loop) {
                continue;
            }
            const auto body = loop->get_function();
            for (const auto& desc : loop->get_input_descriptions()) {
                const auto param = body->get_parameters().at(desc->m_body_parameter_index);
                const auto targets = param->output(0).get_target_inputs();
                const bool is_gate = std::any_of(targets.begin(), targets.end(), [](const ov::Input<ov::Node>& t) {
                    return ov::is_type<ov::op::v0::Exp>(t.get_node());
                });
                if (!is_gate) {
                    continue;
                }
                const auto type = param->get_element_type();
                param->set_element_type(ov::element::f16);
                const auto back = std::make_shared<ov::op::v0::Convert>(param, type);
                for (auto target : targets) {
                    target.replace_source_output(back);
                }
                const auto source = loop->input_value(desc->m_input_index);
                loop->input(desc->m_input_index)
                    .replace_source_output(std::make_shared<ov::op::v0::Convert>(source, ov::element::f16));
            }
            body->validate_nodes_and_infer_types();
        }
        model->validate_nodes_and_infer_types();
    }

    // Applies `edit` to the body of every recurrence Loop together with its per-token g and beta parameters.
    template <class Edit>
    static void edit_loop_bodies(const std::shared_ptr<ov::Model>& model, const Edit& edit) {
        for (const auto& node : model->get_ordered_ops()) {
            const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node);
            if (!loop) {
                continue;
            }
            const auto body = loop->get_function();
            std::shared_ptr<ov::op::v0::Parameter> gate;
            std::shared_ptr<ov::op::v0::Parameter> beta;
            for (const auto& desc : loop->get_input_descriptions()) {
                if (!ov::is_type<ov::op::util::SubGraphOp::SliceInputDescription>(desc) ||
                    loop->get_input_partial_shape(desc->m_input_index).size() != 3) {
                    continue;
                }
                const auto param = body->get_parameters().at(desc->m_body_parameter_index);
                const auto targets = param->output(0).get_target_inputs();
                const bool feeds_exp = std::any_of(targets.begin(), targets.end(), [](const ov::Input<ov::Node>& t) {
                    return ov::is_type<ov::op::v0::Exp>(t.get_node());
                });
                (feeds_exp ? gate : beta) = param;
            }
            ASSERT_TRUE(gate && beta);
            edit(body, gate, beta);
            body->validate_nodes_and_infer_types();
        }
        model->validate_nodes_and_infer_types();
    }

    // beta is not consumed by the Multiply scaling the delta anymore, but by an unrelated operation.
    static void insert_op_after_beta(const std::shared_ptr<ov::Model>& model) {
        edit_loop_bodies(model, [](const auto&, const auto&, const auto& beta) {
            const auto targets = beta->output(0).get_target_inputs();
            const auto negated = std::make_shared<ov::op::v0::Negative>(beta);
            for (auto target : targets) {
                target.replace_source_output(negated);
            }
        });
    }

    // Inserts the node made by `make` between the updated state and the back edge of every recurrence Loop.
    template <class Make>
    static void insert_op_before_back_edge(const std::shared_ptr<ov::Model>& model, const Make& make) {
        for (const auto& node : model->get_ordered_ops()) {
            const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node);
            if (!loop) {
                continue;
            }
            const auto body = loop->get_function();
            for (const auto& desc : loop->get_input_descriptions()) {
                const auto merged = ov::as_type_ptr<ov::op::util::SubGraphOp::MergedInputDescription>(desc);
                if (!merged || loop->get_input_partial_shape(desc->m_input_index).size() != 4) {
                    continue;
                }
                const auto result = body->get_results().at(merged->m_body_value_index);
                result->input(0).replace_source_output(make(result->input_value(0)));
            }
            body->validate_nodes_and_infer_types();
        }
        model->validate_nodes_and_infer_types();
    }

    // Number of distinct tensors the masked g / beta Loop inputs are multiplied with.
    static size_t count_ssm_masks(const std::shared_ptr<ov::Model>& model) {
        std::set<ov::Output<ov::Node>> masks;
        for (const auto& node : model->get_ordered_ops()) {
            if (auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node)) {
                for (const auto& desc : loop->get_input_descriptions()) {
                    const auto source = loop->input_value(desc->m_input_index).get_node_shared_ptr();
                    if (ov::is_type<ov::op::v1::Multiply>(source)) {
                        masks.insert(source->input_value(1));
                    }
                }
            }
        }
        return masks.size();
    }

    // std::max(diff, NaN) keeps diff, so a non-finite output must fail the test explicitly.
    static float max_abs_diff(const ov::Tensor& a, const ov::Tensor& b) {
        EXPECT_EQ(a.get_shape(), b.get_shape());
        float diff = 0.f;
        for (size_t i = 0; i < a.get_size(); ++i) {
            const float delta = std::abs(a.data<float>()[i] - b.data<float>()[i]);
            if (!std::isfinite(delta)) {
                ADD_FAILURE() << "non-finite value at element " << i << ": " << a.data<float>()[i] << " vs "
                              << b.data<float>()[i];
                return std::numeric_limits<float>::infinity();
            }
            diff = std::max(diff, delta);
        }
        return diff;
    }

    static bool cpu_available() {
        const auto devices = ov::Core().get_available_devices();
        return std::find(devices.begin(), devices.end(), "CPU") != devices.end();
    }

    static std::shared_ptr<ov::op::v0::Parameter> find_param(const std::shared_ptr<ov::Model>& model,
                                                             const std::string& name) {
        for (const auto& param : model->get_parameters()) {
            if (param->get_output_tensor(0).get_names().count(name)) {
                return param;
            }
        }
        return nullptr;
    }

    // First consumer of the given type of a state parameter, looking through a single Transpose.
    template <class T>
    static ov::Input<ov::Node> state_consumer(const std::shared_ptr<ov::op::v0::Parameter>& param) {
        for (const auto& target : param->output(0).get_target_inputs()) {
            if (ov::is_type<T>(target.get_node())) {
                return target;
            }
            if (ov::is_type<ov::op::v1::Transpose>(target.get_node())) {
                for (const auto& next : target.get_node()->output(0).get_target_inputs()) {
                    if (ov::is_type<T>(next.get_node())) {
                        return next;
                    }
                }
            }
        }
        throw std::runtime_error("no consumer of " + param->get_friendly_name());
    }

    static void rename_conv_states_to_ple_conv(const std::shared_ptr<ov::Model>& model) {
        auto rename = [](const std::unordered_set<std::string>& names) {
            std::unordered_set<std::string> renamed;
            for (const auto& name : names) {
                const auto pos = name.find(".conv.");
                renamed.insert(pos == std::string::npos
                                   ? name
                                   : name.substr(0, pos) + ".ple_conv." + name.substr(pos + 6));
            }
            return renamed;
        };
        for (const auto& param : model->get_parameters()) {
            param->output(0).set_names(rename(param->output(0).get_names()));
        }
        for (const auto& result : model->get_results()) {
            result->output(0).set_names(rename(result->output(0).get_names()));
        }
    }
};

TEST_F(MaskLinearAttentionPaddingTest, HybridModelIsRewrittenForAnyChunkLength) {
    const auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    const auto n_conv = count_inputs(base, "cache_params.past.conv");
    const auto n_ssm = count_inputs(base, "cache_params.past.ssm");
    ASSERT_GT(n_conv, 0u);
    ASSERT_EQ(n_conv, n_ssm);

    for (const uint32_t chunk : {4u, 8u, 16u}) {
        auto model = make_static(base, chunk);
        const auto scatters_before = count_ops<ov::op::v3::ScatterUpdate>(model);

        ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model)) << "chunk " << chunk;
        ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

        // One ScatterUpdate writing the history per conv state.
        EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model) - scatters_before, n_conv) << "chunk " << chunk;

        // g and beta of every recurrence Loop are masked.
        EXPECT_EQ(count_masked_loop_inputs(model), 2u * n_ssm) << "chunk " << chunk;
        EXPECT_EQ(count_ssm_masks(model), 1u) << "chunk " << chunk;
    }
}

TEST_F(MaskLinearAttentionPaddingTest, GateConvertedBeforeExpIsRecognized) {
    auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    convert_gate_before_exp(base);
    auto model = make_static(base, 8u);
    const auto n_ssm = count_inputs(model, "cache_params.past.ssm");
    ASSERT_GT(n_ssm, 0u);

    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(count_masked_loop_inputs(model), 2u * n_ssm);
}

TEST_F(MaskLinearAttentionPaddingTest, ShortConvModelWithoutSsmIsRewritten) {
    const auto base = stateless(ov::test::npuw::build_lfm2_llm_test_model());
    auto model = make_static(base, 8u);
    const auto n_conv = count_inputs(model, "cache_params.past.conv");
    ASSERT_GT(n_conv, 0u);
    ASSERT_EQ(count_inputs(model, "cache_params.past.ssm"), 0u);

    const auto scatters_before = count_ops<ov::op::v3::ScatterUpdate>(model);
    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model) - scatters_before, n_conv);
}

TEST_F(MaskLinearAttentionPaddingTest, PleConvStatesAreRewritten) {
    auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    rename_conv_states_to_ple_conv(base);
    auto model = make_static(base, 8u);
    const auto n_ple = count_inputs(model, "cache_params.past.ple_conv");
    ASSERT_GT(n_ple, 0u);
    ASSERT_EQ(count_inputs(model, "cache_params.past.conv"), 0u);

    const auto scatters_before = count_ops<ov::op::v3::ScatterUpdate>(model);
    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model) - scatters_before, n_ple);
    EXPECT_EQ(count_masked_loop_inputs(model), 2u * count_inputs(model, "cache_params.past.ssm"));
}

// A model whose only linear-attention states are ple_conv ones: without recognizing ple_conv the
// pass counts zero states and silently leaves the model unprotected.
TEST_F(MaskLinearAttentionPaddingTest, PleConvOnlyModelIsRewritten) {
    auto base = stateless(ov::test::npuw::build_lfm2_llm_test_model());
    rename_conv_states_to_ple_conv(base);
    auto model = make_static(base, 8u);
    ASSERT_GT(count_inputs(model, "cache_params.past.ple_conv"), 0u);
    ASSERT_EQ(count_inputs(model, "cache_params.past.conv"), 0u);
    ASSERT_EQ(count_inputs(model, "cache_params.past.ssm"), 0u);

    const auto scatters_before = count_ops<ov::op::v3::ScatterUpdate>(model);
    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model) - scatters_before,
              count_inputs(model, "cache_params.past.ple_conv"));
}

TEST_F(MaskLinearAttentionPaddingTest, ModelWithoutLinearAttentionIsUntouched) {
    auto model = make_static(stateless(ov::test::npuw::build_llm_test_model()), 8u);
    const auto ops_before = model->get_ops().size();
    EXPECT_FALSE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

// Two Concats consuming the same past conv state and none consuming the other one: the number of
// recognized sites matches the number of states, but a state is not covered.
TEST_F(MaskLinearAttentionPaddingTest, ConvStateWithoutRecognizedSiteLeavesModelUntouched) {
    auto model = make_static(stateless(ov::test::npuw::build_hybrid_llm_test_model()), 8u);
    const auto first = find_param(model, "cache_params.past.conv.0");
    const auto second = find_param(model, "cache_params.past.conv.1");
    ASSERT_TRUE(first && second);
    ASSERT_EQ(first->get_partial_shape(), second->get_partial_shape());

    state_consumer<ov::op::v0::Concat>(second).replace_source_output(first->output(0));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    const auto ops_before = model->get_ops().size();
    EXPECT_FALSE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

TEST_F(MaskLinearAttentionPaddingTest, SsmStateWithoutRecognizedSiteLeavesModelUntouched) {
    auto model = make_static(stateless(ov::test::npuw::build_hybrid_llm_test_model()), 8u);
    const auto first = find_param(model, "cache_params.past.ssm.0");
    const auto second = find_param(model, "cache_params.past.ssm.1");
    ASSERT_TRUE(first && second);
    ASSERT_EQ(first->get_partial_shape(), second->get_partial_shape());

    state_consumer<ov::op::v5::Loop>(second).replace_source_output(first->output(0));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    const auto ops_before = model->get_ops().size();
    EXPECT_FALSE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

TEST_F(MaskLinearAttentionPaddingTest, BetaNotScalingTheDeltaLeavesModelUntouched) {
    auto model = make_static(stateless(ov::test::npuw::build_hybrid_llm_test_model()), 8u);
    insert_op_after_beta(model);

    const auto ops_before = model->get_ops().size();
    EXPECT_FALSE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

// The decay is applied to a tensor which is not the state carried by the Loop.
TEST_F(MaskLinearAttentionPaddingTest, DecayNotAppliedToCarriedStateLeavesModelUntouched) {
    auto model = make_static(stateless(ov::test::npuw::build_hybrid_llm_test_model()), 8u);
    edit_loop_bodies(model, [](const auto&, const auto& gate, const auto&) {
        const auto exp = (*gate->output(0).get_target_inputs().begin()).get_node();
        const auto unsqueeze = (*exp->output(0).get_target_inputs().begin()).get_node();
        const auto decay = (*unsqueeze->output(0).get_target_inputs().begin()).get_node();
        const size_t state_idx = decay->input_value(0).get_node() == unsqueeze ? 1 : 0;
        const auto& state = decay->input_value(state_idx);
        decay->input(state_idx).replace_source_output(
            ov::op::v0::Constant::create(state.get_element_type(),
                                         state.get_shape(),
                                         std::vector<float>(ov::shape_size(state.get_shape()), 0.f)));
    });

    const auto ops_before = model->get_ops().size();
    EXPECT_FALSE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

// Something else updates the state after the delta is added.
TEST_F(MaskLinearAttentionPaddingTest, UpdateAfterTheDeltaAddLeavesModelUntouched) {
    auto model = make_static(stateless(ov::test::npuw::build_hybrid_llm_test_model()), 8u);
    insert_op_before_back_edge(model, [](const ov::Output<ov::Node>& state) {
        return std::make_shared<ov::op::v0::Negative>(state);
    });

    const auto ops_before = model->get_ops().size();
    EXPECT_FALSE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

TEST_F(MaskLinearAttentionPaddingTest, ConvertOnTheBackEdgeIsRecognized) {
    auto model = make_static(stateless(ov::test::npuw::build_hybrid_llm_test_model()), 8u);
    const auto n_ssm = count_inputs(model, "cache_params.past.ssm");
    insert_op_before_back_edge(model, [](const ov::Output<ov::Node>& state) {
        return std::make_shared<ov::op::v0::Convert>(state, state.get_element_type());
    });

    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(count_masked_loop_inputs(model), 2u * n_ssm);
}

TEST_F(MaskLinearAttentionPaddingTest, DynamicShapesAreLeftUntouched) {
    auto model = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    const auto ops_before = model->get_ops().size();
    EXPECT_FALSE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

// The Concat infers a rank-3 output from x alone when the past conv state has a dynamic rank.
TEST_F(MaskLinearAttentionPaddingTest, RankDynamicConvStateLeavesModelUntouched) {
    auto model = make_static(stateless(ov::test::npuw::build_hybrid_llm_test_model()), 8u);
    const auto past = find_param(model, "cache_params.past.conv.0");
    ASSERT_TRUE(past);
    past->set_partial_shape(ov::PartialShape::dynamic());
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    ASSERT_EQ(state_consumer<ov::op::v0::Concat>(past).get_node()->get_output_partial_shape(0).size(), 3u);

    const auto ops_before = model->get_ops().size();
    bool rewritten = true;
    ASSERT_NO_THROW(rewritten = ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    EXPECT_FALSE(rewritten);
    EXPECT_EQ(model->get_ops().size(), ops_before);
}

// A partial chunk padded on the left must leave exactly the same conv/ssm state and the same
// logits as the same tokens processed in a chunk of their own length, for a non-zero carried state.
// The conv state is checked both in its original [B, C, K] layout and re-laid out as [B, K, C], and the
// gate both in the precision of the model and converted from f16 right before Exp.
class MaskLinearAttentionPaddingNumericsTest : public MaskLinearAttentionPaddingTest,
                                               public ::testing::WithParamInterface<std::tuple<uint32_t, bool, bool>> {
};

TEST_P(MaskLinearAttentionPaddingNumericsTest, PaddedChunkMatchesUnpaddedChunk) {
    if (!cpu_available()) {
        GTEST_SKIP() << "CPU plugin is required to execute the models";
    }
    const uint32_t chunk = 8u;
    const auto [padding, relayout_conv, f16_gate] = GetParam();
    ASSERT_LT(padding, chunk);

    auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    if (relayout_conv) {
        ASSERT_TRUE(ov::npuw::util::OptimizeLinCacheLayout().run_on_model(base));
    }
    if (f16_gate) {
        convert_gate_before_exp(base);
    }
    const auto past = make_lincache_past(make_static(base, chunk));

    const auto reference_model = make_static(base, chunk - padding);
    const auto reference = run(reference_model, chunk - padding, 0u, past);

    auto padded_model = make_static(base, chunk);
    const auto padded_without_pass = run(padded_model, chunk, padding, past);
    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(padded_model));
    const auto padded = run(padded_model, chunk, padding, past);

    ASSERT_FALSE(reference.empty());
    float diff_with_pass = 0.f;
    float diff_without_pass = 0.f;
    for (const auto& [name, expected] : reference) {
        ASSERT_TRUE(padded.count(name)) << name;
        if (name == "logits") {
            // Compare the last position only: the earlier ones belong to different chunk layouts.
            const auto vocab = expected.get_shape().back();
            const auto last = [&](const ov::Tensor& t) {
                return ov::Tensor(t,
                                  ov::Coordinate{0, t.get_shape()[1] - 1, 0},
                                  ov::Coordinate{1, t.get_shape()[1], vocab});
            };
            diff_with_pass = std::max(diff_with_pass, max_abs_diff(last(expected), last(padded.at(name))));
            diff_without_pass =
                std::max(diff_without_pass, max_abs_diff(last(expected), last(padded_without_pass.at(name))));
        } else {
            EXPECT_LT(max_abs_diff(expected, padded.at(name)), 1e-4f) << name;
            diff_without_pass = std::max(diff_without_pass, max_abs_diff(expected, padded_without_pass.at(name)));
        }
    }
    EXPECT_LT(diff_with_pass, 1e-4f);
    // The comparison is only meaningful if the unmasked model is actually wrong.
    EXPECT_GT(diff_without_pass, 1e-3f);
}

INSTANTIATE_TEST_SUITE_P(PaddingLength,
                         MaskLinearAttentionPaddingNumericsTest,
                         ::testing::Combine(::testing::Values(1u, 3u, 7u), ::testing::Bool(), ::testing::Bool()));

TEST_F(MaskLinearAttentionPaddingTest, PaddedChunkWithPleConvHistoryMatchesUnpadded) {
    if (!cpu_available()) {
        GTEST_SKIP() << "CPU plugin is required to execute the models";
    }
    const uint32_t chunk = 8u;
    const uint32_t padding = 5u;
    ASSERT_LT(padding, chunk);

    auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    rename_conv_states_to_ple_conv(base);
    const auto past = make_lincache_past(make_static(base, chunk));

    const auto reference_model = make_static(base, chunk - padding);
    const auto reference = run(reference_model, chunk - padding, 0u, past);

    auto padded_model = make_static(base, chunk);
    const auto padded_without_pass = run(padded_model, chunk, padding, past);
    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(padded_model));
    const auto padded = run(padded_model, chunk, padding, past);

    ASSERT_FALSE(reference.empty());
    float ple_conv_diff_without_pass = 0.f;
    for (const auto& [name, expected] : reference) {
        ASSERT_TRUE(padded.count(name)) << name;
        if (name == "logits") {
            // Compare the last position only: the earlier ones belong to different chunk layouts.
            const auto vocab = expected.get_shape().back();
            const auto last = [&](const ov::Tensor& t) {
                return ov::Tensor(t,
                                  ov::Coordinate{0, t.get_shape()[1] - 1, 0},
                                  ov::Coordinate{1, t.get_shape()[1], vocab});
            };
            EXPECT_LT(max_abs_diff(last(expected), last(padded.at(name))), 1e-4f) << name;
        } else {
            EXPECT_LT(max_abs_diff(expected, padded.at(name)), 1e-4f) << name;
            if (name.find("cache_params.present.ple_conv") != std::string::npos) {
                ple_conv_diff_without_pass =
                    std::max(ple_conv_diff_without_pass, max_abs_diff(expected, padded_without_pass.at(name)));
            }
        }
    }
    // The comparison is only meaningful if the unmasked model is actually wrong on the returned PLE history.
    EXPECT_GT(ple_conv_diff_without_pass, 1e-3f) << "the returned PLE history must differ without the rewrite";
}

// Only the convolution and state write-back edges are shifted: an auxiliary Concat(history, zeros)
// and an unrelated consumer attached directly to the conv Concat must keep their original values.
TEST_F(MaskLinearAttentionPaddingTest, PleConvUnrelatedConsumersKeepOriginalValues) {
    const uint32_t chunk = 8u;
    const uint32_t padding = 2u;

    auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    rename_conv_states_to_ple_conv(base);
    auto model = make_static(base, chunk);

    const auto ple_past = find_param(model, "cache_params.past.ple_conv.0");
    ASSERT_TRUE(ple_past);
    const auto conv_concat_input = state_consumer<ov::op::v0::Concat>(ple_past);
    const auto conv_concat = conv_concat_input.get_node()->shared_from_this();
    const auto tokens_shape = conv_concat->get_input_shape(1);
    const auto tokens_type = conv_concat->get_input_element_type(1);

    // 1) A second Concat(history, zeros_like(tokens)) feeding an auxiliary ReduceSum.
    const auto zeros = ov::op::v0::Constant::create(tokens_type,
                                                    tokens_shape,
                                                    std::vector<float>(ov::shape_size(tokens_shape), 0.f));
    const auto aux_concat = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{conv_concat->input_value(0), zeros->output(0)},
        2);
    const auto reduce_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 1, 2});
    const auto aux_sum = std::make_shared<ov::op::v1::ReduceSum>(aux_concat, reduce_axes, false);
    const auto aux_result = std::make_shared<ov::op::v0::Result>(aux_sum);
    aux_result->output(0).set_names({"aux_concat_sum"});

    // 2) An unrelated ReduceSum consuming the convolution Concat directly.
    const auto direct_sum = std::make_shared<ov::op::v1::ReduceSum>(conv_concat, reduce_axes, false);
    const auto direct_result = std::make_shared<ov::op::v0::Result>(direct_sum);
    direct_result->output(0).set_names({"aux_direct_sum"});

    model->add_results(ov::ResultVector{aux_result, direct_result});
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    const auto n_ple = count_inputs(model, "cache_params.past.ple_conv");
    const auto scatters_before = count_ops<ov::op::v3::ScatterUpdate>(model);

    const auto past = make_lincache_past(model);
    std::map<std::string, ov::Tensor> before;
    if (cpu_available()) {
        before = run(model, chunk, padding, past);
    }

    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    // The auxiliary Concat is not rewritten, and the direct unrelated consumer still reads conv_concat.
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model) - scatters_before, n_ple);
    EXPECT_EQ(aux_sum->input_value(0).get_node(), aux_concat.get());
    EXPECT_EQ(direct_sum->input_value(0).get_node(), conv_concat.get());

    if (cpu_available()) {
        const auto after = run(model, chunk, padding, past);
        ASSERT_TRUE(before.count("aux_concat_sum") && after.count("aux_concat_sum"));
        ASSERT_TRUE(before.count("aux_direct_sum") && after.count("aux_direct_sum"));
        EXPECT_LT(max_abs_diff(before.at("aux_concat_sum"), after.at("aux_concat_sum")), 1e-5f);
        EXPECT_LT(max_abs_diff(before.at("aux_direct_sum"), after.at("aux_direct_sum")), 1e-5f);

        const auto reference = run(make_static(base, chunk - padding), chunk - padding, 0u, past);
        ASSERT_TRUE(reference.count("cache_params.present.ple_conv.0"));
        EXPECT_LT(max_abs_diff(reference.at("cache_params.present.ple_conv.0"),
                               after.at("cache_params.present.ple_conv.0")),
                  1e-4f);
    }
}

// An equivalent tail write-back using Gather-8 with negative indices [-K, ..., -1] on axis 2
// must keep conv and SSM padding protection active on partial chunks with carried history.
TEST_F(MaskLinearAttentionPaddingTest, GatherTailWritebackWithCarriedHistoryMatchesUnpadded) {
    const uint32_t chunk = 8u;
    const uint32_t padding = 5u;

    const auto replace_tail_slice_with_gather = [](const std::shared_ptr<ov::Model>& model) {
        const auto param = find_param(model, "cache_params.past.conv.0");
        ASSERT_TRUE(param);
        const auto concat = state_consumer<ov::op::v0::Concat>(param).get_node()->shared_from_this();
        const auto kernel = static_cast<int64_t>(concat->get_input_shape(0)[2]);

        std::shared_ptr<ov::Node> slice;
        for (const auto& target : concat->output(0).get_target_inputs()) {
            if (ov::is_type<ov::op::v8::Slice>(target.get_node())) {
                slice = target.get_node()->shared_from_this();
                break;
            }
        }
        ASSERT_TRUE(slice);

        std::vector<int64_t> idx(static_cast<size_t>(kernel));
        for (int64_t i = 0; i < kernel; ++i) {
            idx[static_cast<size_t>(i)] = i - kernel;
        }
        const auto gather = std::make_shared<ov::op::v8::Gather>(
            concat->output(0),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{idx.size()}, idx),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2}));
        gather->output(0).set_names(slice->output(0).get_names());
        slice->output(0).replace(gather->output(0));
        ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    };

    const auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    auto reference_model = make_static(base, chunk - padding);
    auto padded_model = make_static(base, chunk);
    replace_tail_slice_with_gather(reference_model);
    replace_tail_slice_with_gather(padded_model);

    const auto scatters_before = count_ops<ov::op::v3::ScatterUpdate>(padded_model);
    const auto past = make_lincache_past(padded_model);
    const auto reference = cpu_available() ? run(reference_model, chunk - padding, 0u, past)
                                           : std::map<std::string, ov::Tensor>{};
    const auto unmasked =
        cpu_available() ? run(padded_model, chunk, padding, past) : std::map<std::string, ov::Tensor>{};

    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(padded_model));
    ASSERT_NO_THROW(padded_model->validate_nodes_and_infer_types());
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(padded_model) - scatters_before,
              count_inputs(base, "cache_params.past.conv"));
    EXPECT_EQ(count_masked_loop_inputs(padded_model), 2u * count_inputs(base, "cache_params.past.ssm"));

    if (cpu_available()) {
        const auto padded = run(padded_model, chunk, padding, past);
        const auto& exp_conv = reference.at("cache_params.present.conv.0");
        EXPECT_LT(max_abs_diff(exp_conv, padded.at("cache_params.present.conv.0")), 1e-4f);
        EXPECT_GT(max_abs_diff(exp_conv, unmasked.at("cache_params.present.conv.0")), 1e-3f);
        EXPECT_LT(max_abs_diff(reference.at("cache_params.present.ssm.0"), padded.at("cache_params.present.ssm.0")),
                  1e-4f);
    }
}

TEST_F(MaskLinearAttentionPaddingTest, FullChunkIsUnchanged) {
    if (!cpu_available()) {
        GTEST_SKIP() << "CPU plugin is required to execute the models";
    }
    const uint32_t chunk = 8u;
    const auto base = stateless(ov::test::npuw::build_hybrid_llm_test_model());
    const auto past = make_lincache_past(make_static(base, chunk));

    auto model = make_static(base, chunk);
    const auto reference = run(model, chunk, 0u, past);
    ASSERT_TRUE(ov::npuw::MaskLinearAttentionPadding().run_on_model(model));
    const auto masked = run(model, chunk, 0u, past);

    for (const auto& [name, expected] : reference) {
        EXPECT_LT(max_abs_diff(expected, masked.at(name)), 1e-5f) << name;
    }
}

TEST_F(MaskLinearAttentionPaddingTest, ChunkedPrefillPipelineAppliesThePass) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
    ASSERT_NO_THROW(compiled = create_compiled_model(ov::test::npuw::build_hybrid_llm_test_model(),
                                                     {{"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"}},
                                                     recorder));

    const auto& prefill = require_sub_model(recorder, "_prefill");
    EXPECT_EQ(count_masked_loop_inputs(prefill.model), 2u * count_inputs(prefill.model, "cache_params.past.ssm"));
}

// The chunked-prefill pipeline applies the pass to the renamed PLE convolution states as well: one
// history-repositioning ScatterUpdate (".../pad_aware") per ple_conv state in the prefill sub-model.
TEST_F(MaskLinearAttentionPaddingTest, ChunkedPrefillPipelineAppliesThePassToPleConvStates) {
    RecordingFactory recorder;
    auto base = ov::test::npuw::build_hybrid_llm_test_model();
    for (const auto& variable : base->get_variables()) {
        auto info = variable->get_info();
        std::string::size_type pos = 0;
        while ((pos = info.variable_id.find(".conv.", pos)) != std::string::npos) {
            info.variable_id.replace(pos, 6, ".ple_conv.");
            pos += 10;
        }
        variable->update(info);
    }
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
    ASSERT_NO_THROW(compiled = create_compiled_model(base, {{"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"}}, recorder));

    const auto& prefill = require_sub_model(recorder, "_prefill");
    EXPECT_EQ(count_masked_loop_inputs(prefill.model), 2u * count_inputs(prefill.model, "cache_params.past.ssm"));
    // Guard the count-based expectation below against a vacuous pass: it is only meaningful
    // if the pipeline actually kept PLE convolution ports in the prefill sub-model.
    const auto n_ple_conv = count_inputs(prefill.model, "cache_params.past.ple_conv");
    ASSERT_GT(n_ple_conv, 0u);
    const auto ops = prefill.model->get_ops();
    const size_t n_pad_aware =
        std::count_if(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& op) {
            return op->get_friendly_name().find("/pad_aware") != std::string::npos;
        });
    EXPECT_EQ(n_pad_aware, n_ple_conv);
}

TEST_F(MaskLinearAttentionPaddingTest, WholePrefillDoesNotApplyThePass) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;
    ASSERT_NO_THROW(compiled = create_compiled_model(ov::test::npuw::build_hybrid_llm_test_model(),
                                                     {{"NPUW_LLM_PREFILL_CHUNK_SIZE", "0"}},
                                                     recorder));
    const auto& prefill = require_sub_model(recorder, "_prefill");
    EXPECT_EQ(count_masked_loop_inputs(prefill.model), 0u);
}

// A restored prefix would leave the conv/ssm history zeroed, so the combination is rejected.
TEST_F(MaskLinearAttentionPaddingTest, PrefixCachingIsRejectedForRecurrentStateModels) {
    const ov::AnyMap props{{"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"}, {"NPUW_LLM_ENABLE_PREFIX_CACHING", "YES"}};
    const std::vector<std::shared_ptr<ov::Model>> models{ov::test::npuw::build_hybrid_llm_test_model(),
                                                         ov::test::npuw::build_lfm2_llm_test_model()};
    for (const auto& model : models) {
        RecordingFactory recorder;
        EXPECT_THROW(create_compiled_model(model, props, recorder), ov::Exception);
    }

    RecordingFactory recorder;
    EXPECT_NO_THROW(create_compiled_model(ov::test::npuw::build_llm_test_model(), props, recorder));
}

// Whole prefill never restores a prefix, so the recurrent state cannot go stale there.
TEST_F(MaskLinearAttentionPaddingTest, PrefixCachingStillCompilesWithWholePrefillForRecurrentStateModels) {
    // The chunk covers the whole prompt, which turns chunking off after the option was read.
    const ov::AnyMap props{{"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                           {"NPUW_LLM_MAX_PROMPT_LEN", "64"},
                           {"NPUW_LLM_PREFILL_CHUNK_SIZE", "64"},
                           {"NPUW_LLM_ENABLE_PREFIX_CACHING", "YES"}};
    const std::vector<std::shared_ptr<ov::Model>> models{ov::test::npuw::build_hybrid_llm_test_model(),
                                                         ov::test::npuw::build_lfm2_llm_test_model()};
    for (const auto& model : models) {
        RecordingFactory recorder;
        EXPECT_NO_THROW(create_compiled_model(model, props, recorder));
    }
}

}  // namespace
