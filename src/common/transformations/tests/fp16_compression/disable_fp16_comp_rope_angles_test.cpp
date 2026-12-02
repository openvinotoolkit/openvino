// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/einsum.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"
#include "transformations/op_conversions/convert_broadcast3.hpp"
#include "transformations/op_conversions/einsum_decomposition.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v7 = ov::op::v7;
namespace v15 = ov::op::v15;

namespace {

// How the exporters build the angles from the integer positions
enum class AngleForm {
    MatMulTranspose,       // Llama / Qwen3: inv_freq[1, D/2, 1] @ positions[1, 1, L] -> Transpose
    MatMulPositionsFirst,  // torch.outer: Unsqueeze(positions.float())[1, L, 1] @ inv_freq[1, 1, D/2]
    Multiply,              // transformers main: positions[..., None].float() * inv_freq
    ModernBert,            // torch.export of ModernBERT: Broadcast -> Reshape -> MatMul -> Reshape -> Transpose
    Einsum,                // torch.einsum("i,j->ij", positions, inv_freq) (GPT-NeoX, Falcon remote code)
    ShapeOpChain,          // several shape operations between the Convert and the Multiply: v1 Broadcast, v15 Squeeze
    FloatPositions,        // float positions (Flux, diffusion timesteps): Unsqueeze(positions) * freq
    LtxVideo,              // LTX-Video float grid: Multiply -> Add(Constant) -> Transpose -> Reshape
};

constexpr const char* angle_form_names[] = {"MatMulTranspose",
                                            "MatMulPositionsFirst",
                                            "Multiply",
                                            "ModernBert",
                                            "Einsum",
                                            "ShapeOpChain",
                                            "FloatPositions",
                                            "LtxVideo"};

constexpr size_t half_dim = 4;

std::vector<float> inv_freq() {
    std::vector<float> values(half_dim);
    for (size_t i = 0; i < half_dim; i++) {
        values[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(2 * half_dim));
    }
    return values;
}

std::shared_ptr<v0::Constant> i64_constant(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

std::shared_ptr<ov::Node> filled_constant(const ov::element::Type& type, const ov::Shape& shape, float value) {
    return v0::Constant::create(type, shape, std::vector<float>(ov::shape_size(shape), value));
}

ov::DisabledPrecisionMap rope_disabled_conversions(const ov::Node* node) {
    const auto& rt_info = node->get_rt_info();
    const auto it = rt_info.find(ov::DisablePrecisionConversion::get_type_info_static());
    return it == rt_info.end() ? ov::DisabledPrecisionMap{}
                               : it->second.as<ov::DisablePrecisionConversion>().m_disabled_precisions;
}

bool has_entry(const ov::DisabledPrecisionMap& map, const ov::element::Type& from, const ov::element::Type& to) {
    const auto it = map.find(from);
    return it != map.end() && it->second.count(to) != 0;
}

// The mark the pass writes: disable_conversion(node, f32, f16), node-local
bool has_kept_mark(const ov::Node* node) {
    return has_entry(rope_disabled_conversions(node), ov::element::f32, ov::element::f16);
}

// The mark MarkSugraphsToKeepInMixedPrecision reads and propagates: disable_conversion(node, f16)
bool has_propagated_mark(const ov::Node* node) {
    return has_entry(rope_disabled_conversions(node), ov::element::dynamic, ov::element::f16);
}

// a Constant, or its decompression Convert (e.g. f16 -> f32)
bool is_constant_input(const ov::Output<ov::Node>& output) {
    const auto node = output.get_node();
    return ov::is_type<v0::Constant>(node) ||
           (ov::is_type<v0::Convert>(node) && ov::is_type<v0::Constant>(node->get_input_node_ptr(0)) &&
            node->get_input_element_type(0).is_real());
}

// The reference marks of a node the pass keeps in f32: the node and its floating-point Constant inputs (with their
// decompression Converts), all with the (f32, f16) form
void keep(const std::shared_ptr<ov::Node>& node) {
    ov::disable_conversion(node, ov::element::f32, ov::element::f16);
    for (const auto& input : node->input_values()) {
        if (input.get_element_type().is_real() && is_constant_input(input)) {
            const auto constant = input.get_node_shared_ptr();
            ov::disable_conversion(constant, ov::element::f32, ov::element::f16);
            if (ov::is_type<v0::Convert>(constant)) {
                ov::disable_conversion(constant->get_input_node_shared_ptr(0), ov::element::f32, ov::element::f16);
            }
        }
    }
}

void keep_all(const ov::NodeVector& nodes) {
    for (const auto& node : nodes) {
        keep(node);
    }
}

// position_ids -> Unsqueeze/Convert(f32) (in either order, the Convert absent for float positions) -> angles ->
// [Concat(x, x)] -> Sin, Cos
struct RopeAngles {
    std::shared_ptr<v0::Parameter> position_ids;
    std::shared_ptr<v0::Parameter> q;
    std::vector<std::shared_ptr<ov::Node>> chain;  // the nodes the pass keeps in f32, Sin and Cos excluded
    std::shared_ptr<v0::Sin> sin;
    std::shared_ptr<v0::Cos> cos;
};

RopeAngles make_angles(AngleForm form, bool with_concat, const ov::PartialShape& positions_shape) {
    RopeAngles r;
    const bool float_positions = form == AngleForm::FloatPositions || form == AngleForm::LtxVideo;
    r.position_ids =
        std::make_shared<v0::Parameter>(float_positions ? ov::element::f32 : ov::element::i64, positions_shape);
    const auto unsqueeze_axis = form == AngleForm::MatMulTranspose ? 1 : -1;
    std::shared_ptr<ov::Node> convert;
    if (float_positions) {
        // the Unsqueeze of the float positions is kept as a producer of the angles
        convert = std::make_shared<v0::Unsqueeze>(r.position_ids, i64_constant({unsqueeze_axis}));
    } else if (form == AngleForm::Einsum) {
        convert = std::make_shared<v0::Convert>(r.position_ids, ov::element::f32);
    } else if (form == AngleForm::MatMulPositionsFirst) {
        // torch.outer: the float positions are unsqueezed
        convert = std::make_shared<v0::Convert>(r.position_ids, ov::element::f32);
        r.chain.push_back(convert);
        convert = std::make_shared<v0::Unsqueeze>(convert, i64_constant({unsqueeze_axis}));
    } else {
        auto positions = std::make_shared<v0::Unsqueeze>(r.position_ids, i64_constant({unsqueeze_axis}));
        convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
    }
    r.chain.push_back(convert);
    std::shared_ptr<ov::Node> angles;
    switch (form) {
    case AngleForm::MatMulTranspose: {
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim, 1}, inv_freq());
        auto matmul = std::make_shared<v0::MatMul>(freq, convert);
        angles = std::make_shared<v1::Transpose>(matmul, i64_constant({0, 2, 1}));
        r.chain.insert(r.chain.end(), {matmul, angles});
        break;
    }
    case AngleForm::MatMulPositionsFirst: {
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v0::MatMul>(convert, freq);
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::Multiply: {
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v1::Multiply>(convert, freq);
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::ModernBert: {
        auto broadcast =
            std::make_shared<v3::Broadcast>(convert, i64_constant({1, 1, 1}), ov::op::BroadcastType::BIDIRECTIONAL);
        auto reshaped = std::make_shared<v1::Reshape>(broadcast, i64_constant({1, 1, -1}), false);
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim, 1}, inv_freq());
        auto matmul = std::make_shared<v0::MatMul>(freq, reshaped);
        auto matmul_reshaped =
            std::make_shared<v1::Reshape>(matmul, i64_constant({1, static_cast<int64_t>(half_dim), -1}), false);
        angles = std::make_shared<v1::Transpose>(matmul_reshaped, i64_constant({0, 2, 1}));
        r.chain.insert(r.chain.end(), {broadcast, reshaped, matmul, matmul_reshaped, angles});
        break;
    }
    case AngleForm::Einsum: {
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq());
        angles = std::make_shared<v7::Einsum>(ov::OutputVector{convert, freq}, "bi,j->bij");
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::ShapeOpChain: {
        auto broadcast = std::make_shared<v1::Broadcast>(convert, std::make_shared<v3::ShapeOf>(convert));
        auto squeezed = std::make_shared<v15::Squeeze>(broadcast, i64_constant({-1}));
        auto unsqueezed = std::make_shared<v0::Unsqueeze>(squeezed, i64_constant({-1}));
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v1::Multiply>(unsqueezed, freq);
        r.chain.insert(r.chain.end(), {broadcast, squeezed, unsqueezed, angles});
        break;
    }
    case AngleForm::FloatPositions: {
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v1::Multiply>(convert, freq);
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::LtxVideo: {
        auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
        auto multiply = std::make_shared<v1::Multiply>(convert, freq);
        auto add = std::make_shared<v1::Add>(multiply, v0::Constant::create(ov::element::f32, {}, {-1.0f}));
        auto transpose = std::make_shared<v1::Transpose>(add, i64_constant({1, 0, 2}));
        angles = std::make_shared<v1::Reshape>(transpose, i64_constant({1, -1, static_cast<int64_t>(half_dim)}), false);
        r.chain.insert(r.chain.end(), {multiply, add, transpose, angles});
        break;
    }
    }
    if (with_concat) {
        angles = std::make_shared<v0::Concat>(ov::OutputVector{angles, angles}, -1);
        r.chain.push_back(angles);
    }
    r.sin = std::make_shared<v0::Sin>(angles);
    r.cos = std::make_shared<v0::Cos>(angles);
    const auto dim = static_cast<int64_t>(with_concat ? 2 * half_dim : half_dim);
    r.q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, positions_shape[1], dim});
    return r;
}

void mark_chain(const RopeAngles& r) {
    keep_all(r.chain);
    keep(r.sin);
    keep(r.cos);
}

// q * cos + q * sin
std::shared_ptr<ov::Model> make_rotation(const RopeAngles& r,
                                         const ov::Output<ov::Node>& cos,
                                         const ov::Output<ov::Node>& sin) {
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(r.q, cos), std::make_shared<v1::Multiply>(r.q, sin));
    return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{r.position_ids, r.q});
}

std::shared_ptr<ov::Model> make_model(AngleForm form, bool with_concat, const ov::PartialShape& positions_shape) {
    const auto r = make_angles(form, with_concat, positions_shape);
    return make_rotation(r, r.cos, r.sin);
}

std::shared_ptr<ov::Model> make_model_ref(AngleForm form, bool with_concat, const ov::PartialShape& positions_shape) {
    const auto r = make_angles(form, with_concat, positions_shape);
    mark_chain(r);
    return make_rotation(r, r.cos, r.sin);
}

// Loop that does not allow transformations in its body, as snippets::op::Subgraph
class LoopWithoutBodyTransformations : public ov::op::v5::Loop {
public:
    LoopWithoutBodyTransformations(const ov::Output<ov::Node>& trip_count, const ov::Output<ov::Node>& condition)
        : Loop(trip_count, condition) {
        m_transformations_allowed = false;
    }
};

// The model as the body of a Loop with one iteration; the model inputs are invariant inputs of the Loop
std::shared_ptr<ov::Model> wrap_in_loop(const std::shared_ptr<ov::Model>& body_model,
                                        bool transformations_allowed = true) {
    ov::ResultVector body_results{
        std::make_shared<v0::Result>(v0::Constant::create(ov::element::boolean, ov::Shape{}, {true}))};
    const auto& results = body_model->get_results();
    body_results.insert(body_results.end(), results.begin(), results.end());
    const auto body = std::make_shared<ov::Model>(body_results, body_model->get_parameters());

    const auto trip_count = v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    const auto condition = v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
    std::shared_ptr<ov::op::v5::Loop> loop;
    if (transformations_allowed) {
        loop = std::make_shared<ov::op::v5::Loop>(trip_count, condition);
    } else {
        loop = std::make_shared<LoopWithoutBodyTransformations>(trip_count, condition);
    }
    loop->set_function(body);
    loop->set_special_body_ports({-1, 0});
    ov::ParameterVector parameters;
    for (const auto& body_parameter : body->get_parameters()) {
        parameters.push_back(
            std::make_shared<v0::Parameter>(body_parameter->get_element_type(), body_parameter->get_partial_shape()));
        loop->set_invariant_input(body_parameter, parameters.back());
    }
    ov::OutputVector outputs;
    for (size_t i = 1; i < body_results.size(); ++i) {
        outputs.push_back(loop->get_iter_value(body_results[i], -1));
    }
    loop->validate_and_infer_types();  // before the outer Results are created on the Loop outputs
    return std::make_shared<ov::Model>(outputs, parameters);
}

// The two models (with the same inputs) as the branches of an If with a constant condition
std::shared_ptr<ov::Model> wrap_in_if(const std::shared_ptr<ov::Model>& then_body,
                                      const std::shared_ptr<ov::Model>& else_body) {
    auto if_op = std::make_shared<ov::op::v8::If>(v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true}));
    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    ov::ParameterVector parameters;
    for (size_t i = 0; i < then_body->get_parameters().size(); ++i) {
        const auto& then_parameter = then_body->get_parameters()[i];
        parameters.push_back(
            std::make_shared<v0::Parameter>(then_parameter->get_element_type(), then_parameter->get_partial_shape()));
        if_op->set_input(parameters.back(), then_parameter, else_body->get_parameters()[i]);
    }
    ov::OutputVector outputs;
    for (size_t i = 0; i < then_body->get_results().size(); ++i) {
        outputs.push_back(if_op->set_output(then_body->get_results()[i], else_body->get_results()[i]));
    }
    return std::make_shared<ov::Model>(outputs, parameters);
}

// The mark forms of each node (in the order of get_ordered_ops), the bodies of If/Loop/TensorIterator included:
// whether it has the (f32, f16) mark and whether it has the disable_conversion(node, f16) mark
void collect_mark_forms(const std::shared_ptr<ov::Model>& m,
                        const std::string& prefix,
                        std::vector<std::pair<std::string, std::pair<bool, bool>>>& forms) {
    for (const auto& node : m->get_ordered_ops()) {
        forms.emplace_back(prefix + node->get_type_name(),
                           std::make_pair(has_kept_mark(node.get()), has_propagated_mark(node.get())));
        if (const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
            for (size_t i = 0; i < multi_subgraph->get_internal_subgraphs_size(); ++i) {
                collect_mark_forms(multi_subgraph->get_function(static_cast<int>(i)),
                                   prefix + node->get_type_name() + "/" + std::to_string(i) + "/",
                                   forms);
            }
        }
    }
}

// Checks the exact mark form of every node and the bodies of If nodes; the tests register the passes
class RopeAnglesMarksTest : public TransformationTestsF {
public:
    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        // The comparator checks that the reference rt_info keys are in the model, not their values: compare the mark
        // forms node by node, both ways ((f32, f16) present where expected, disable_conversion(node, f16) absent)
        std::vector<std::pair<std::string, std::pair<bool, bool>>> forms, ref_forms;
        collect_mark_forms(model, "", forms);
        collect_mark_forms(model_ref, "", ref_forms);
        ASSERT_EQ(forms.size(), ref_forms.size());
        for (size_t i = 0; i < forms.size(); ++i) {
            EXPECT_EQ(forms[i].first, ref_forms[i].first);
            EXPECT_EQ(forms[i].second.first, ref_forms[i].second.first)
                << "(f32, f16) mark of " << forms[i].first << " (#" << i << ")";
            EXPECT_EQ(forms[i].second.second, ref_forms[i].second.second)
                << "disable_conversion(f16) mark of " << forms[i].first << " (#" << i << ")";
        }
        // the comparator does not compare the bodies of If nodes
        const auto if_op = find_if(model);
        const auto if_op_ref = find_if(model_ref);
        ASSERT_EQ(if_op == nullptr, if_op_ref == nullptr);
        if (if_op) {
            for (size_t i = 0; i < if_op->get_internal_subgraphs_size(); ++i) {
                const auto result = comparator.compare(if_op->get_function(static_cast<int>(i)),
                                                       if_op_ref->get_function(static_cast<int>(i)));
                EXPECT_TRUE(result.valid) << result.message;
            }
        }
    }

    static std::shared_ptr<ov::op::v8::If> find_if(const std::shared_ptr<ov::Model>& m) {
        for (const auto& node : m->get_ordered_ops()) {
            if (const auto if_op = ov::as_type_ptr<ov::op::v8::If>(node)) {
                return if_op;
            }
        }
        return nullptr;
    }
};

class DisableFP16CompForRopeAnglesTest : public RopeAnglesMarksTest {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    }
};

using RopeAnglesParams = std::tuple<AngleForm, bool, ov::PartialShape>;

class DisableFP16CompForRopeAnglesParamTest : public DisableFP16CompForRopeAnglesTest,
                                              public testing::WithParamInterface<RopeAnglesParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RopeAnglesParams>& info) {
        const auto& [form, with_concat, positions_shape] = info.param;
        const auto forms = angle_form_names;
        std::ostringstream name;
        name << forms[static_cast<int>(form)] << "_" << (with_concat ? "Concat" : "NoConcat") << "_"
             << (positions_shape.is_static() ? "static" : "dynamic");
        return name.str();
    }
};

}  // namespace

// The angle chain is marked with the node-local (f32, f16) form, with its Constant inputs; nothing is inserted.
TEST_P(DisableFP16CompForRopeAnglesParamTest, MarksAngleChain) {
    const auto& [form, with_concat, positions_shape] = GetParam();
    model = make_model(form, with_concat, positions_shape);
    model_ref = make_model_ref(form, with_concat, positions_shape);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesParamTest,
                         testing::Combine(testing::Values(AngleForm::MatMulTranspose,
                                                          AngleForm::MatMulPositionsFirst,
                                                          AngleForm::Multiply,
                                                          AngleForm::ModernBert,
                                                          AngleForm::Einsum,
                                                          AngleForm::ShapeOpChain,
                                                          AngleForm::FloatPositions,
                                                          AngleForm::LtxVideo),
                                          testing::Values(true, false),
                                          testing::Values(ov::PartialShape{1, 16}, ov::PartialShape{1, -1})),
                         DisableFP16CompForRopeAnglesParamTest::getTestCaseName);

// Running the pass twice gives the same model as running it once.
TEST_F(DisableFP16CompForRopeAnglesTest, IsIdempotent) {
    model = make_model(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1});
    manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    model_ref = make_model_ref(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1});
}

// The pass changes rt_info only: it reports no change and adds no node, in a body as well.
TEST(TransformationTests, DisableFP16CompForRopeAnglesReturnsFalseAndAddsNoNodes) {
    const auto model = wrap_in_loop(make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
    std::shared_ptr<ov::Model> loop_body;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node)) {
            loop_body = loop->get_function();
        }
    }
    ASSERT_NE(loop_body, nullptr);
    const auto nodes = model->get_ordered_ops().size();
    const auto body_nodes = loop_body->get_ordered_ops().size();
    EXPECT_FALSE(ov::pass::DisableFP16CompForRopeAngles().run_on_model(model));
    EXPECT_EQ(model->get_ordered_ops().size(), nodes);
    EXPECT_EQ(loop_body->get_ordered_ops().size(), body_nodes);
    size_t marked = 0;
    for (const auto& node : loop_body->get_ordered_ops()) {
        marked += has_kept_mark(node.get()) ? 1 : 0;
        EXPECT_FALSE(has_propagated_mark(node.get())) << node;
    }
    EXPECT_GT(marked, 0u);
}

// One position Convert shared by two tables (e.g. local and global RoPE): both chains are kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksTablesSharingPositionConvert) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1}));
        auto convert = std::make_shared<v0::Convert>(unsqueeze, ov::element::f32);
        ov::NodeVector kept{convert};
        ov::OutputVector outputs;
        for (float base : {1.0f, 0.5f}) {
            auto multiply =
                std::make_shared<v1::Multiply>(convert, filled_constant(ov::element::f32, {1, 1, half_dim}, base));
            auto sin = std::make_shared<v0::Sin>(multiply);
            auto cos = std::make_shared<v0::Cos>(multiply);
            kept.insert(kept.end(), {multiply, sin, cos});
            outputs.push_back(std::make_shared<v1::Add>(sin, cos));
        }
        if (reference) {
            keep_all(kept);
        }
        return std::make_shared<ov::Model>(outputs, ov::ParameterVector{position_ids});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Two tables share the position Convert and one angle Multiply has another consumer: both chains are kept in f32, and
// that consumer is not marked.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksAnglesWithOtherConsumerOfSharedPositions) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                     ov::element::f32);
        ov::NodeVector kept{convert};
        ov::OutputVector outputs;
        for (float base : {1.0f, 0.5f}) {
            auto multiply =
                std::make_shared<v1::Multiply>(convert, filled_constant(ov::element::f32, {1, 1, half_dim}, base));
            auto sin = std::make_shared<v0::Sin>(multiply);
            auto cos = std::make_shared<v0::Cos>(multiply);
            kept.insert(kept.end(), {multiply, sin, cos});
            outputs.push_back(std::make_shared<v1::Add>(sin, cos));
            if (base == 0.5f) {
                outputs.push_back(
                    std::make_shared<v1::Multiply>(multiply, v0::Constant::create(ov::element::f32, {}, {2.0f})));
            }
        }
        if (reference) {
            keep_all(kept);
        }
        return std::make_shared<ov::Model>(outputs, ov::ParameterVector{position_ids});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Float positions converted from f16 to f32: the angles are kept in f32 with the Convert, a producer of the positions.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksFloatPositionsConvertedFromF16) {
    const auto getModel = [](bool reference) {
        auto positions = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto angles =
            std::make_shared<v1::Multiply>(convert, filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({convert, angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Only a Sin (no Cos sibling) of integer positions: as quantized in f16 as a RoPE table, kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksSinOnlyWithIntegerPositions) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                     ov::element::f32);
        auto angles =
            std::make_shared<v1::Multiply>(convert, filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f));
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({convert, angles, sin});
        }
        auto rotated = std::make_shared<v1::Multiply>(q, sin);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Only a Sin of integer positions behind several shape operations (v1 Broadcast, v15 Squeeze, Unsqueeze): the shape
// operations are followed up to the integer position Convert, which the Sin alone requires.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksSinOnlyThroughShapeOps) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::ShapeOpChain, false, ov::PartialShape{1, -1});
        if (reference) {
            keep_all(r.chain);
            keep(r.sin);
        }
        auto rotated = std::make_shared<v1::Multiply>(r.q, r.sin);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Only a Sin of float values, as in the Snake activation x + sin(a * x)^2 / a: an activation, left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsSinOnlyWithFloatPositions) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto alpha = filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f);
    auto sin = std::make_shared<v0::Sin>(std::make_shared<v1::Multiply>(x, alpha));
    auto snake =
        std::make_shared<v1::Add>(x, std::make_shared<v1::Divide>(std::make_shared<v1::Multiply>(sin, sin), alpha));
    model = std::make_shared<ov::Model>(ov::OutputVector{snake}, ov::ParameterVector{x});
}

// Concat of two different tensors is not the duplicated RoPE table: left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsConcatOfDifferentInputs) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto other = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(convert, filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f));
    auto concat = std::make_shared<v0::Concat>(ov::OutputVector{angles, other}, -1);
    auto add = std::make_shared<v1::Add>(std::make_shared<v0::Sin>(concat), std::make_shared<v0::Cos>(concat));
    model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{position_ids, other});
}

// The table concatenates two angle tensors built from distinct position Converts: each input of the Concat is followed,
// and both halves are kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksConcatOfDistinctAngles) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2 * half_dim});
        auto positions = std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1}));
        auto freq = filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f);
        auto first_convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto second_convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto first = std::make_shared<v1::Multiply>(first_convert, freq);
        auto second = std::make_shared<v1::Multiply>(second_convert, freq);
        auto concat = std::make_shared<v0::Concat>(ov::OutputVector{first, second}, -1);
        auto cos = std::make_shared<v0::Cos>(concat);
        auto sin = std::make_shared<v0::Sin>(concat);
        if (reference) {
            keep_all({first_convert, second_convert, first, second, concat, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Integer constant positions (an IR that is not constant folded): kept in f32, so that ConvertPrecision folds the
// table in f32 rather than in f16. The integer Constant is not marked.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksConstantPositions) {
    const auto getModel = [](bool reference) {
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, half_dim});
        auto positions = v0::Constant::create(ov::element::i64, ov::Shape{1, 16, 1}, std::vector<int64_t>(16, 3));
        auto convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto angles =
            std::make_shared<v1::Multiply>(convert, filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({convert, angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

constexpr int64_t first_constant_position = 8191;
constexpr size_t constant_positions = 4;

std::vector<float> cos_table() {
    std::vector<float> values;
    const auto frequencies = inv_freq();
    for (size_t p = 0; p < constant_positions; ++p) {
        for (size_t i = 0; i < half_dim; ++i) {
            values.push_back(
                std::cos(static_cast<float>(first_constant_position + 2 * static_cast<int64_t>(p)) * frequencies[i]));
        }
    }
    return values;
}

// q * cos(Convert(positions) * inv_freq) with constant integer positions 8191, 8193, ...
std::shared_ptr<ov::Model> getConstantPositionsModel() {
    std::vector<int64_t> position_values;
    for (size_t p = 0; p < constant_positions; ++p) {
        position_values.push_back(first_constant_position + 2 * static_cast<int64_t>(p));
    }
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, constant_positions, half_dim});
    auto positions = v0::Constant::create(ov::element::i64, ov::Shape{1, constant_positions, 1}, position_values);
    auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
    auto angles = std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(positions, ov::element::f32), freq);
    auto rotated = std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles));
    return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{q});
}

// After ConvertPrecision: the f32 table converted to f16 in front of the f16 rotation of q
std::shared_ptr<ov::Model> getConstantPositionsModelRef() {
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, constant_positions, half_dim});
    auto table = v0::Constant::create(ov::element::f32, ov::Shape{1, constant_positions, half_dim}, cos_table());
    auto rotated = std::make_shared<v1::Multiply>(q, std::make_shared<v0::Convert>(table, ov::element::f16));
    return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{q});
}

// DisableFP16CompForRopeAngles, ConvertPrecision(f32 -> f16) with the precision sensitive nodes kept in f32, and
// ConstantFolding
class DisableFP16CompForRopeAnglesFoldingTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
        manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                          type_to_fuse_map{},
                                                          true);
        manager.register_pass<ov::pass::ConstantFolding>();
    }
};

}  // namespace

// With integer constant positions, ConvertPrecision folds the cos table in f32 (in f16, the angles would be off by up
// to 4 rad at these positions, and inv_freq rounded to f16 too), and converts it to f16 in front of the f16 rotation.
TEST_F(DisableFP16CompForRopeAnglesFoldingTest, FoldsConstantPositionsInFP32) {
    model = getConstantPositionsModel();
    model_ref = getConstantPositionsModelRef();
}

// The angle chains in the body of a Loop, nested or not, are kept in f32 there; the Loop itself is not marked.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksAngleChainInLoopBody) {
    model = wrap_in_loop(make_model(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1}));
    model_ref = wrap_in_loop(make_model_ref(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1}));
}

TEST_F(DisableFP16CompForRopeAnglesTest, MarksAngleChainInNestedLoopBody) {
    model = wrap_in_loop(wrap_in_loop(make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1})));
    model_ref = wrap_in_loop(wrap_in_loop(make_model_ref(AngleForm::Multiply, true, ov::PartialShape{1, -1})));
}

// A Loop that does not allow transformations in its body (as snippets::op::Subgraph): left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsBodyWithoutTransformations) {
    model = wrap_in_loop(make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1}), false);
}

namespace {

// Integer positions converted to f32 in the outer model, in front of a Loop whose body computes the angles from them
std::shared_ptr<ov::Model> make_loop_with_positions_converted_outside(bool reference) {
    auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto angles = std::make_shared<v1::Multiply>(positions, filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f));
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (reference) {
        keep_all({angles, cos, sin});
    }
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    auto loop_model =
        wrap_in_loop(std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q}));
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1, 1});
    auto outer_positions = loop_model->get_parameters()[0];
    ov::replace_node(outer_positions, std::make_shared<v0::Convert>(position_ids, ov::element::f32));
    return std::make_shared<ov::Model>(loop_model->get_results(),
                                       ov::ParameterVector{position_ids, loop_model->get_parameters()[1]});
}

}  // namespace

// Positions converted to f32 outside of a Loop are a float Parameter in its body: the body chain is marked as with
// float positions. The outer Convert is not marked (see the next test for the resulting types).
TEST_F(DisableFP16CompForRopeAnglesTest, MarksBodyWithPositionsConvertedOutside) {
    model = make_loop_with_positions_converted_outside(false);
    model_ref = make_loop_with_positions_converted_outside(true);
}

// Limitation: ConvertPrecision converts the outer Convert to i64 -> f16 and the body Parameter to f16, so the positions
// reach the body already rounded to f16; only the angles and Sin/Cos computed from them are kept in f32.
TEST(TransformationTests, DisableFP16CompForRopeAnglesPositionsConvertedOutsideLoopReachBodyInF16) {
    const auto model = make_loop_with_positions_converted_outside(false);
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                      type_to_fuse_map{},
                                                      true);
    manager.run_passes(model);

    std::shared_ptr<ov::Node> outer_convert;
    std::shared_ptr<ov::op::v5::Loop> loop;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<v0::Convert>(node)) {
            outer_convert = node;
        } else if (const auto as_loop = ov::as_type_ptr<ov::op::v5::Loop>(node)) {
            loop = as_loop;
        }
    }
    ASSERT_NE(outer_convert, nullptr);
    ASSERT_NE(loop, nullptr);
    EXPECT_EQ(outer_convert->get_input_element_type(0), ov::element::i64);
    EXPECT_EQ(outer_convert->get_output_element_type(0), ov::element::f16);
    const auto body = loop->get_function();
    EXPECT_EQ(body->get_parameters()[0]->get_element_type(), ov::element::f16);
    size_t sin_cos = 0;
    for (const auto& node : body->get_ordered_ops()) {
        if (ov::is_type<v0::Sin>(node) || ov::is_type<v0::Cos>(node)) {
            // Sin/Cos and the angle Multiply they read
            EXPECT_EQ(node->get_output_element_type(0), ov::element::f32) << node;
            EXPECT_EQ(node->get_input_element_type(0), ov::element::f32) << node;
            ++sin_cos;
        }
    }
    EXPECT_EQ(sin_cos, 2u);
}

// The positions Convert also feeds a ShapeOf (e.g. the dynamic shape of the angles): reading only the shape, it does
// not prevent the chain from being kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, AllowsShapeOfConsumers) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        auto shape = std::make_shared<ov::op::v3::ShapeOf>(r.chain.front());
        if (reference) {
            mark_chain(r);
        }
        auto rotated = make_rotation(r, r.cos, r.sin)->get_results()[0]->input_value(0);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated, shape}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Float positions and frequencies multiplied directly (e.g. Qwen-Image, handled on GPU by
// DisableFP16CompForDirectMultiplySinCos): the angles are kept in f32; the model inputs are not marked.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksFloatInputDirectMultiply) {
    const auto getModel = [](bool reference) {
        auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
        auto frequencies = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, half_dim});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto angles = std::make_shared<v1::Multiply>(positions, frequencies);
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, frequencies, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

enum class FrequencySource {
    SelectOfConstants,            // Phi-3 LongRoPE: torch.where(is_long, long_factors, short_factors)
    GatherOfConstants,            // a factor table indexed at run time
    SelectOfParameter,            // one of the factors is a model input, which is not marked
    SelectWithOtherConsumer,      // the selected factors also feed another op, which is not marked
    SelectThroughConvert,         // the selected factors go through a Convert that keeps the type (e.g. a Cast)
    GatherOfParameter,            // the factor table is a model input, which is not marked
    LongProducerChain,            // the factors go through a long chain of operations
    SharedConstant,               // a Constant of the frequencies also feeds another op: it is marked all the same
    SelectOfCompressedConstants,  // the factors are f16 Constants decompressed to f32 (ovc default compression)
};

// inv_freq = 1 / (factors * base_powers), factors computed at run time from constants
std::shared_ptr<ov::Model> make_scaled_frequencies_model(FrequencySource source, bool reference) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2 * half_dim});
    ov::ParameterVector parameters{position_ids, q};
    const auto factor_constant = [&](float value) -> std::shared_ptr<ov::Node> {
        if (source == FrequencySource::SelectOfCompressedConstants) {
            return std::make_shared<v0::Convert>(filled_constant(ov::element::f16, {half_dim}, value),
                                                 ov::element::f32);
        }
        return filled_constant(ov::element::f32, {half_dim}, value);
    };
    auto long_factors = factor_constant(4.0f);
    std::shared_ptr<ov::Node> short_factors = factor_constant(1.0f);
    if (source == FrequencySource::SelectOfParameter) {
        auto parameter = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{half_dim});
        parameters.push_back(parameter);
        short_factors = parameter;
    }
    std::shared_ptr<ov::Node> factors;
    // the producers the pass keeps (their Constant inputs with them)
    ov::NodeVector producers;
    if (source == FrequencySource::GatherOfConstants || source == FrequencySource::GatherOfParameter) {
        std::shared_ptr<ov::Node> table = filled_constant(ov::element::f32, {2, half_dim}, 2.0f);
        if (source == FrequencySource::GatherOfParameter) {
            auto parameter = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, half_dim});
            parameters.push_back(parameter);
            table = parameter;
        }
        auto index = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{});
        parameters.push_back(index);
        factors = std::make_shared<ov::op::v8::Gather>(table, index, v0::Constant::create(ov::element::i64, {}, {0}));
        producers = {factors};
    } else {
        auto is_long = std::make_shared<v0::Parameter>(ov::element::boolean, ov::PartialShape{});
        parameters.push_back(is_long);
        factors = std::make_shared<v1::Select>(is_long, long_factors, short_factors);
        producers = {factors};
        if (source == FrequencySource::SelectThroughConvert) {
            factors = std::make_shared<v0::Convert>(factors, ov::element::f32);
            producers.push_back(factors);
        } else if (source == FrequencySource::LongProducerChain) {
            for (size_t i = 0; i < 100; ++i) {
                factors = std::make_shared<v1::Multiply>(factors, v0::Constant::create(ov::element::f32, {}, {1.0f}));
                producers.push_back(factors);
            }
        }
    }
    auto base_powers = v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq());
    auto scaled = std::make_shared<v1::Multiply>(factors, base_powers);
    auto frequencies = std::make_shared<v1::Divide>(v0::Constant::create(ov::element::f32, {}, {1.0f}), scaled);
    producers.insert(producers.end(), {scaled, frequencies});

    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(convert, frequencies);
    auto table = std::make_shared<v0::Concat>(ov::OutputVector{angles, angles}, -1);
    auto sin = std::make_shared<v0::Sin>(table);
    auto cos = std::make_shared<v0::Cos>(table);
    if (reference) {
        keep_all({convert, angles, table, sin, cos});
        keep_all(producers);
    }
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    ov::OutputVector outputs{rotated};
    if (source == FrequencySource::SharedConstant) {
        auto other = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{half_dim});
        parameters.push_back(other);
        outputs.push_back(std::make_shared<v1::Multiply>(other, base_powers));
    }
    if (source == FrequencySource::SelectWithOtherConsumer) {
        outputs.push_back(std::make_shared<v1::Multiply>(factors, v0::Constant::create(ov::element::f32, {}, {2.0f})));
    }
    return std::make_shared<ov::Model>(outputs, parameters);
}

std::shared_ptr<ov::Model> getScaledFrequenciesModel(FrequencySource source) {
    return make_scaled_frequencies_model(source, false);
}

std::shared_ptr<ov::Model> getScaledFrequenciesModelRef(FrequencySource source) {
    return make_scaled_frequencies_model(source, true);
}

class DisableFP16CompForRopeAnglesFrequencyTest : public DisableFP16CompForRopeAnglesTest,
                                                  public testing::WithParamInterface<FrequencySource> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FrequencySource>& info) {
        const char* sources[] = {"SelectOfConstants",
                                 "GatherOfConstants",
                                 "SelectOfParameter",
                                 "SelectWithOtherConsumer",
                                 "SelectThroughConvert",
                                 "GatherOfParameter",
                                 "LongProducerChain",
                                 "SharedConstant",
                                 "SelectOfCompressedConstants"};
        return sources[static_cast<int>(info.param)];
    }
};

}  // namespace

// The frequencies computed through a Select or a Gather from Constants, decompressed or not, or model inputs are kept
// in f32 with the chain, with their Constants (and decompression Converts); model inputs and other consumers are not
// marked.
TEST_P(DisableFP16CompForRopeAnglesFrequencyTest, MarksFrequencyProducers) {
    model = getScaledFrequenciesModel(GetParam());
    model_ref = getScaledFrequenciesModelRef(GetParam());
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesFrequencyTest,
                         testing::Values(FrequencySource::SelectOfConstants,
                                         FrequencySource::GatherOfConstants,
                                         FrequencySource::SelectOfParameter,
                                         FrequencySource::SelectWithOtherConsumer,
                                         FrequencySource::SelectThroughConvert,
                                         FrequencySource::GatherOfParameter,
                                         FrequencySource::LongProducerChain,
                                         FrequencySource::SharedConstant,
                                         FrequencySource::SelectOfCompressedConstants),
                         DisableFP16CompForRopeAnglesFrequencyTest::getTestCaseName);

// The angle chains in both branches of an If are kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksAngleChainsInIfBranches) {
    model = wrap_in_if(make_model(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1}),
                       make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
    model_ref = wrap_in_if(make_model_ref(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1}),
                           make_model_ref(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
}

namespace {

// 1 / Maximum(1 - cos, eps): a precision sensitive consumer of Cos, kept in f32 by ConvertPrecision
std::shared_ptr<ov::Node> make_inverse_one_minus(const ov::Output<ov::Node>& cos) {
    auto one_minus_cos = std::make_shared<v1::Subtract>(v0::Constant::create(ov::element::f32, {}, {1.0f}), cos);
    auto clamped = std::make_shared<v1::Maximum>(one_minus_cos, v0::Constant::create(ov::element::f32, {}, {1.0e-12f}));
    return std::make_shared<v1::Divide>(v0::Constant::create(ov::element::f32, {}, {1.0f}), clamped);
}

// The rotation of make_rotation after DisableFP16CompForRopeAngles, ConvertPrecision(f32 -> f16) and EliminateConvert:
// the angles and Sin/Cos stay in f32, the rotation of q reads them through f32 -> f16 Converts and is in f16. With
// sensitive_consumer, Cos also feeds 1 / Maximum(1 - cos, eps), kept in f32: it reads the f32 cos.
std::shared_ptr<ov::Model> make_converted_rotation(AngleForm form, bool sensitive_consumer) {
    const auto r = make_angles(form, true, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, r.q->get_output_partial_shape(0));
    auto rotated = std::make_shared<v1::Add>(
        std::make_shared<v1::Multiply>(q, std::make_shared<v0::Convert>(r.cos, ov::element::f16)),
        std::make_shared<v1::Multiply>(q, std::make_shared<v0::Convert>(r.sin, ov::element::f16)));
    ov::Output<ov::Node> output = rotated;
    if (sensitive_consumer) {
        output =
            std::make_shared<v0::MatMul>(rotated,
                                         std::make_shared<v0::Convert>(make_inverse_one_minus(r.cos), ov::element::f16),
                                         false,
                                         true);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{r.position_ids, q});
}

// make_converted_rotation with the sensitive consumer, in a Loop body: ConvertPrecision marks a body twice (in the run
// on the parent model and in the run on the body), and in the second run the downward propagation of the marks that
// the upward propagation from the sensitive consumer left on Cos and the table keeps the rotation of q in f32, as
// without DisableFP16CompForRopeAngles. The rotation reads q through f16 -> f32 Converts, and the MatMul reads it
// through an f32 -> f16 Convert.
std::shared_ptr<ov::Model> make_converted_rotation_kept_in_f32(AngleForm form) {
    const auto r = make_angles(form, true, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, r.q->get_output_partial_shape(0));
    auto rotated = std::make_shared<v1::Add>(
        std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32), r.cos),
        std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32), r.sin));
    auto output =
        std::make_shared<v0::MatMul>(std::make_shared<v0::Convert>(rotated, ov::element::f16),
                                     std::make_shared<v0::Convert>(make_inverse_one_minus(r.cos), ov::element::f16),
                                     false,
                                     true);
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{r.position_ids, q});
}

// make_rotation, scaled by the precision sensitive consumer of Cos when requested
std::shared_ptr<ov::Model> make_rotation_model(AngleForm form, bool sensitive_consumer) {
    const auto r = make_angles(form, true, ov::PartialShape{1, -1});
    auto model = make_rotation(r, r.cos, r.sin);
    if (!sensitive_consumer) {
        return model;
    }
    const auto inverse = make_inverse_one_minus(r.cos);
    // the f32 branch feeds an f16 MatMul (the marks are not propagated through it), so that its Convert to f16 is not
    // in front of a Result
    auto scaled = std::make_shared<v0::MatMul>(model->get_results()[0]->input_value(0), inverse, false, true);
    return std::make_shared<ov::Model>(ov::OutputVector{scaled}, ov::ParameterVector{r.position_ids, r.q});
}

// DisableFP16CompForRopeAngles followed by ConvertPrecision(f32 -> f16) with the precision sensitive nodes kept in f32
// and EliminateConvert, as in the CPU plugin: the outcome is the same at top level and in a body. The inputs and
// outputs are converted too (the plugin keeps them, which only adds Converts at the model inputs and outputs;
// ConvertPrecision always converts them in a body).
class RopeAnglesConvertPrecisionTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
        manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                          type_to_fuse_map{},
                                                          true);
        manager.register_pass<ov::pass::EliminateConvert>();
    }
};

class DisableFP16CompForRopeAnglesConvertPrecisionTest
    : public RopeAnglesConvertPrecisionTest,
      public testing::WithParamInterface<std::tuple<AngleForm, bool>> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::tuple<AngleForm, bool>>& info) {
        const auto& [form, in_loop] = info.param;
        const auto forms = angle_form_names;
        return std::string(forms[static_cast<int>(form)]) + (in_loop ? "_Loop" : "_TopLevel");
    }
};

}  // namespace

// The angles stay in f32 and the rotation of q in f16.
TEST_P(DisableFP16CompForRopeAnglesConvertPrecisionTest, KeepsAnglesInFP32) {
    const auto& [form, in_loop] = GetParam();
    model = make_rotation_model(form, false);
    model_ref = make_converted_rotation(form, false);
    if (in_loop) {
        model = wrap_in_loop(model);
        model_ref = wrap_in_loop(model_ref);
    }
}

// Cos also feeds 1 / Maximum(1 - cos, eps), which ConvertPrecision keeps in f32: that consumer reads the f32 cos (in
// f16, 1 - cos is 0 for the small angles). At top level the rotation reads the cos/sin in f16; in a Loop body it is
// kept in f32 by ConvertPrecision, as without the pass (see make_converted_rotation_kept_in_f32).
TEST_P(DisableFP16CompForRopeAnglesConvertPrecisionTest, PrecisionSensitiveConsumer) {
    const auto& [form, in_loop] = GetParam();
    model = make_rotation_model(form, true);
    model_ref = in_loop ? make_converted_rotation_kept_in_f32(form) : make_converted_rotation(form, true);
    if (in_loop) {
        model = wrap_in_loop(model);
        model_ref = wrap_in_loop(model_ref);
    }
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesConvertPrecisionTest,
                         testing::Combine(testing::Values(AngleForm::MatMulTranspose,
                                                          AngleForm::MatMulPositionsFirst,
                                                          AngleForm::Multiply,
                                                          AngleForm::ModernBert),
                                          testing::Values(false, true)),
                         DisableFP16CompForRopeAnglesConvertPrecisionTest::getTestCaseName);

namespace {

// Two layers recompute the same Llama cos/sin tables (inv_freq * Broadcast(1) -> MatMul -> Transpose -> Concat ->
// Cos/Sin -> Unsqueeze). After ConvertPrecision (the reference), the second layer reads the tables of the first one, as
// RoPEShareCosSin (run by RoPEFusion after ConvertPrecision in the CPU plugin) makes it.
std::shared_ptr<ov::Model> make_two_layer_rope(bool reference) {
    const bool converted = reference, shared = reference;
    const auto float_type = converted ? ov::element::f16 : ov::element::f32;
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto target_shape = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{3});
    auto positions = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({1})),
                                                   ov::element::f32);
    auto q = std::make_shared<v0::Parameter>(float_type, ov::PartialShape{1, 2, -1, 2 * half_dim});
    std::shared_ptr<ov::Node> first_cos, first_sin;
    ov::OutputVector outputs;
    for (size_t layer = 0; layer < 2; ++layer) {
        std::shared_ptr<ov::Node> cos, sin;
        if (shared && layer == 1) {
            cos = first_cos;
            sin = first_sin;
        } else {
            auto ones = std::make_shared<v1::Broadcast>(v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                        target_shape,
                                                        v0::Constant::create(ov::element::u8, ov::Shape{1}, {0}),
                                                        ov::op::AutoBroadcastType::NUMPY);
            auto freq = std::make_shared<v1::Multiply>(
                v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim, 1}, inv_freq()),
                ones);
            auto matmul = std::make_shared<v0::MatMul>(freq, positions);
            auto transpose = std::make_shared<v1::Transpose>(matmul, i64_constant({0, 2, 1}));
            auto table = std::make_shared<v0::Concat>(ov::OutputVector{transpose, transpose}, -1);
            ov::Output<ov::Node> cos_table = std::make_shared<v0::Cos>(table);
            ov::Output<ov::Node> sin_table = std::make_shared<v0::Sin>(table);
            if (converted) {
                cos_table = std::make_shared<v0::Convert>(cos_table, ov::element::f16);
                sin_table = std::make_shared<v0::Convert>(sin_table, ov::element::f16);
            }
            cos = std::make_shared<v0::Unsqueeze>(cos_table, i64_constant({1}));
            sin = std::make_shared<v0::Unsqueeze>(sin_table, i64_constant({1}));
        }
        if (layer == 0) {
            first_cos = cos;
            first_sin = sin;
        }
        outputs.push_back(
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin)));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{position_ids, target_shape, q});
}

// DisableFP16CompForRopeAngles, ConvertPrecision as in DisableFP16CompForRopeAnglesConvertPrecisionTest, then
// RoPEShareCosSin. Shared tables and identical copies differ by the number of consumers only.
class DisableFP16CompForRopeAnglesCosSinSharingTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
        manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                          type_to_fuse_map{},
                                                          true);
        manager.register_pass<ov::pass::RoPEShareCosSin>();
    }
};

std::shared_ptr<ov::Model> getTwoLayerRopeModel() {
    return make_two_layer_rope(false);
}

std::shared_ptr<ov::Model> getTwoLayerRopeModelRef() {
    return make_two_layer_rope(true);
}

}  // namespace

// The f32 -> f16 Converts that AlignMixedFP32FP16Types inserts after Sin/Cos do not prevent RoPEShareCosSin from
// sharing the tables.
TEST_F(DisableFP16CompForRopeAnglesCosSinSharingTest, KeepsCosSinSharing) {
    model = getTwoLayerRopeModel();
    model_ref = getTwoLayerRopeModelRef();
}

namespace {

// A Fourier head on the residual stream: x + x @ W -> LayerNorm -> @ B -> Sin, Cos -> Concat -> @ W added to the
// residual stream
std::shared_ptr<ov::Model> getFourierHeadModel() {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 8});
    auto residual =
        std::make_shared<v1::Add>(x, std::make_shared<v0::MatMul>(x, filled_constant(ov::element::f32, {8, 8}, 0.1f)));
    auto mvn =
        std::make_shared<ov::op::v6::MVN>(residual, i64_constant({-1}), true, 1e-5f, ov::op::MVNEpsMode::INSIDE_SQRT);
    auto norm =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(mvn, filled_constant(ov::element::f32, {8}, 1.0f)),
                                  filled_constant(ov::element::f32, {8}, 0.0f));
    auto angles = std::make_shared<v0::MatMul>(norm, filled_constant(ov::element::f32, {8, 4}, 3.0f));
    auto features = std::make_shared<v0::Concat>(
        ov::OutputVector{std::make_shared<v0::Sin>(angles), std::make_shared<v0::Cos>(angles)},
        -1);
    auto next = std::make_shared<v1::Add>(
        residual,
        std::make_shared<v0::MatMul>(features, filled_constant(ov::element::f32, {8, 8}, 0.1f)));
    return std::make_shared<ov::Model>(ov::OutputVector{next}, ov::ParameterVector{x});
}

// After ConvertPrecision: the residual stream and the LayerNorm in f16, the angle MatMul, its weights and Sin/Cos in
// f32
std::shared_ptr<ov::Model> getFourierHeadModelRef() {
    auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8});
    auto residual =
        std::make_shared<v1::Add>(x, std::make_shared<v0::MatMul>(x, filled_constant(ov::element::f16, {8, 8}, 0.1f)));
    auto mvn =
        std::make_shared<ov::op::v6::MVN>(residual, i64_constant({-1}), true, 1e-5f, ov::op::MVNEpsMode::INSIDE_SQRT);
    auto norm =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(mvn, filled_constant(ov::element::f16, {8}, 1.0f)),
                                  filled_constant(ov::element::f16, {8}, 0.0f));
    auto angles = std::make_shared<v0::MatMul>(std::make_shared<v0::Convert>(norm, ov::element::f32),
                                               filled_constant(ov::element::f32, {8, 4}, 3.0f));
    auto features = std::make_shared<v0::Concat>(
        ov::OutputVector{std::make_shared<v0::Convert>(std::make_shared<v0::Sin>(angles), ov::element::f16),
                         std::make_shared<v0::Convert>(std::make_shared<v0::Cos>(angles), ov::element::f16)},
        -1);
    auto next = std::make_shared<v1::Add>(
        residual,
        std::make_shared<v0::MatMul>(features, filled_constant(ov::element::f16, {8, 8}, 0.1f)));
    return std::make_shared<ov::Model>(ov::OutputVector{next}, ov::ParameterVector{x});
}

}  // namespace

// Float positions computed by the network: a Fourier head MatMul(LayerNorm(x + y), B) -> Sin, Cos. The angles are kept
// in f32, and the LayerNorm reaches the angle MatMul through the f16 -> f32 Convert of AlignMixedFP32FP16Types: the
// marks are not propagated up, so the residual Adds and the LayerNorm stay in f16.
TEST_F(RopeAnglesConvertPrecisionTest, LeavesNetworkProducersInF16) {
    model = getFourierHeadModel();
    model_ref = getFourierHeadModelRef();
}

namespace {

std::shared_ptr<v4::Range> make_float_range(const ov::Output<ov::Node>& length) {
    return std::make_shared<v4::Range>(v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                       length,
                                       v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                       ov::element::f32);
}

std::shared_ptr<ov::Node> make_first(const ov::Output<ov::Node>& data) {
    return std::make_shared<ov::op::v8::Gather>(data,
                                                v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                v0::Constant::create(ov::element::i64, {}, {0}));
}

// A length feeding both a float Range and the angles: length * inv_freq -> Sin, Cos -> q * cos + q * sin. The Range and
// the rotation are read by ops that ConvertPrecision converts (a Gather, a MatMul), so that no Convert is inserted in
// front of a Result.
std::shared_ptr<ov::Model> getSharedRangeInputModel() {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, half_dim});
    auto first = make_first(make_float_range(length));
    auto angles =
        std::make_shared<v1::Multiply>(length, v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq()));
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{first, projected}, ov::ParameterVector{length, q});
}

// After ConvertPrecision: MarkFloatingPointRange marks the length as an input of the Range, and its downward
// propagation keeps the angles and the rotation in f32; q, the Gather and the MatMul are converted to f16.
std::shared_ptr<ov::Model> getSharedRangeInputModelRef() {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, half_dim});
    auto first = make_first(std::make_shared<v0::Convert>(make_float_range(length), ov::element::f16));
    auto angles =
        std::make_shared<v1::Multiply>(length, v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq()));
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32),
                                                                 std::make_shared<v0::Cos>(angles)),
                                  std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32),
                                                                 std::make_shared<v0::Sin>(angles)));
    auto projected = std::make_shared<v0::MatMul>(std::make_shared<v0::Convert>(rotated, ov::element::f16),
                                                  filled_constant(ov::element::f16, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{first, projected}, ov::ParameterVector{length, q});
}

}  // namespace

// The length of a float Range also feeds the angles: MarkFloatingPointRange marks it as an input of the Range, and the
// downward propagation of that mark keeps the rotation of q in f32 as without the pass.
TEST_F(RopeAnglesConvertPrecisionTest, KeepsRotationOfSharedRangeInput) {
    model = getSharedRangeInputModel();
    model_ref = getSharedRangeInputModelRef();
}

namespace {

// Float positions ReduceMean(x) times frequencies from a float Range: ReduceMean(x) * Unsqueeze(Range(0, length, 1)) ->
// Sin, Cos -> q * cos + q * sin, read by a Transpose (converted by ConvertPrecision, so that no Convert is inserted in
// front of a Result)
std::shared_ptr<ov::Model> getRangeFrequenciesModel() {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1});
    auto positions = std::make_shared<ov::op::v1::ReduceMean>(x, i64_constant({1}), true);
    auto angles =
        std::make_shared<v1::Multiply>(positions,
                                       std::make_shared<v0::Unsqueeze>(make_float_range(length), i64_constant({0})));
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    auto transposed = std::make_shared<v1::Transpose>(rotated, i64_constant({1, 0}));
    return std::make_shared<ov::Model>(ov::OutputVector{transposed}, ov::ParameterVector{length, x, q});
}

// After ConvertPrecision: the Range keeps the angles and the rotation in f32, and the upward propagation of its marks
// the ReduceMean too; x, q and the Transpose are converted to f16.
std::shared_ptr<ov::Model> getRangeFrequenciesModelRef() {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 4});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1});
    auto positions = std::make_shared<ov::op::v1::ReduceMean>(std::make_shared<v0::Convert>(x, ov::element::f32),
                                                              i64_constant({1}),
                                                              true);
    auto angles =
        std::make_shared<v1::Multiply>(positions,
                                       std::make_shared<v0::Unsqueeze>(make_float_range(length), i64_constant({0})));
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32),
                                                                 std::make_shared<v0::Cos>(angles)),
                                  std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32),
                                                                 std::make_shared<v0::Sin>(angles)));
    auto transposed =
        std::make_shared<v1::Transpose>(std::make_shared<v0::Convert>(rotated, ov::element::f16), i64_constant({1, 0}));
    return std::make_shared<ov::Model>(ov::OutputVector{transposed}, ov::ParameterVector{length, x, q});
}

// A float Range A gives, through a Squeeze, an integer length (Convert to i32) used both as the stop of a float Range B
// and, converted to f32, as the positions of the angles: length * inv_freq -> Sin, Cos -> q * cos + q * sin. Range B
// and the rotation are read by ops that ConvertPrecision converts (a Gather, a MatMul).
std::shared_ptr<ov::Model> getChainedRangesModel() {
    auto stop = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, half_dim});
    auto length =
        std::make_shared<v0::Convert>(std::make_shared<v0::Squeeze>(make_float_range(stop), i64_constant({0})),
                                      ov::element::i32);
    auto first = make_first(make_float_range(length));
    auto angles =
        std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(length, ov::element::f32),
                                       v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq()));
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{first, projected}, ov::ParameterVector{stop, q});
}

// After ConvertPrecision: the Ranges, the length, the angles and the rotation in f32; q, the Gather and the MatMul in
// f16
std::shared_ptr<ov::Model> getChainedRangesModelRef() {
    auto stop = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, half_dim});
    auto length =
        std::make_shared<v0::Convert>(std::make_shared<v0::Squeeze>(make_float_range(stop), i64_constant({0})),
                                      ov::element::i32);
    auto first = make_first(std::make_shared<v0::Convert>(make_float_range(length), ov::element::f16));
    auto angles =
        std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(length, ov::element::f32),
                                       v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq()));
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32),
                                                                 std::make_shared<v0::Cos>(angles)),
                                  std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(q, ov::element::f32),
                                                                 std::make_shared<v0::Sin>(angles)));
    auto projected = std::make_shared<v0::MatMul>(std::make_shared<v0::Convert>(rotated, ov::element::f16),
                                                  filled_constant(ov::element::f16, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{first, projected}, ov::ParameterVector{stop, q});
}

}  // namespace

// The integer length is the input of Range B and on the range path of Range A: MarkFloatingPointRange carries the
// path through both Converts, and the downward propagation keeps the angles and the rotation in f32 as without the
// pass.
TEST_F(RopeAnglesConvertPrecisionTest, KeepsRotationOfChainedRanges) {
    model = getChainedRangesModel();
    model_ref = getChainedRangesModelRef();
}

// Float positions computed by an op that the pass does not walk (a ReduceMean), with frequencies computed from a float
// Range: the upward propagation of the marks of MarkFloatingPointRange keeps the positions in f32 as without the pass.
TEST_F(RopeAnglesConvertPrecisionTest, KeepsPositionsOfRangeFrequencies) {
    model = getRangeFrequenciesModel();
    model_ref = getRangeFrequenciesModelRef();
}

// Positions from a float Range (torch.arange(dtype=float) * inv_freq): the Range is kept as a producer of the float
// positions, with its Constant start and step; its stop is a model input.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksFloatRangePositions) {
    const auto getModel = [](bool reference) {
        auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, half_dim});
        auto positions = make_float_range(length);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(positions, i64_constant({-1}));
        auto angles =
            std::make_shared<v1::Multiply>(unsqueeze,
                                           v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim}, inv_freq()));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({positions, unsqueeze, angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{length, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Integer positions with frequencies computed from a float Range (1 / 10000^(arange(0, D, 2, dtype=float) / D)): the
// chain is kept with the frequency producers, the Range and all the Constants included.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksIntegerPositionsWithFloatRangeFrequencies) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto exponents = std::make_shared<v4::Range>(v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                     v0::Constant::create(ov::element::f32, {}, {2.0f * half_dim}),
                                                     v0::Constant::create(ov::element::f32, {}, {2.0f}),
                                                     ov::element::f32);
        auto scaled =
            std::make_shared<v1::Divide>(exponents, v0::Constant::create(ov::element::f32, {}, {2.0f * half_dim}));
        auto powers = std::make_shared<v1::Power>(v0::Constant::create(ov::element::f32, {}, {10000.0f}), scaled);
        auto freq = std::make_shared<v1::Divide>(v0::Constant::create(ov::element::f32, {}, {1.0f}), powers);
        auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                     ov::element::f32);
        auto angles = std::make_shared<v1::Multiply>(convert, freq);
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({exponents, scaled, powers, freq, convert, angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// A float Range behind a MatMul (torch.outer(arange(dtype=float), inv_freq)): the chain is kept with the Range, a
// producer of the float positions.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksMatMulOfFloatRange) {
    const auto getModel = [](bool reference) {
        auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, half_dim});
        auto positions = make_float_range(length);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(positions, i64_constant({-1}));
        auto angles =
            std::make_shared<v0::MatMul>(unsqueeze,
                                         v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim}, inv_freq()));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({positions, unsqueeze, angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{length, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// SAM PositionEmbeddingRandom: 2 * pi * ((2 * coords - 1) @ G) -> Sin, Cos. The constant scale is followed up to the
// angle MatMul, which is kept in f32 with the producers of the coordinates.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksAngleBehindConstantScale) {
    const auto getModel = [](bool reference) {
        auto coords = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2});
        auto doubled = std::make_shared<v1::Multiply>(coords, v0::Constant::create(ov::element::f32, {}, {2.0f}));
        auto centered = std::make_shared<v1::Subtract>(doubled, v0::Constant::create(ov::element::f32, {}, {1.0f}));
        auto projected = std::make_shared<v0::MatMul>(centered, filled_constant(ov::element::f32, {2, half_dim}, 7.0f));
        auto angles =
            std::make_shared<v1::Multiply>(v0::Constant::create(ov::element::f32, {}, {6.2831855f}), projected);
        auto sin = std::make_shared<v0::Sin>(angles);
        auto cos = std::make_shared<v0::Cos>(angles);
        if (reference) {
            keep_all({doubled, centered, projected, angles, sin, cos});
        }
        auto features = std::make_shared<v0::Concat>(ov::OutputVector{sin, cos}, -1);
        auto output = std::make_shared<v1::Multiply>(features, v0::Constant::create(ov::element::f32, {}, {0.5f}));
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{coords});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Integer positions behind a constant scale of the angles (attention scaling of the angles): the positions stay
// integer, so a Sin alone is kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksSinOnlyBehindConstantScale) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::MatMulTranspose, false, ov::PartialShape{1, -1});
        auto scaled = std::make_shared<v1::Divide>(r.chain.back(), v0::Constant::create(ov::element::f32, {}, {2.0f}));
        auto sin = std::make_shared<v0::Sin>(scaled);
        if (reference) {
            keep_all(r.chain);
            keep_all({scaled, sin});
        }
        auto rotated = std::make_shared<v1::Multiply>(r.q, sin);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Float positions whose Sin and Cos read the angles through separate shape operations: they still form a pair.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksFloatSinCosThroughSeparateShapeOps) {
    const auto getModel = [](bool reference) {
        auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, half_dim});
        auto angles = std::make_shared<v1::Multiply>(
            positions,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
        auto sin_input = std::make_shared<v0::Unsqueeze>(angles, i64_constant({1}));
        auto cos_input = std::make_shared<v0::Unsqueeze>(angles, i64_constant({1}));
        auto sin = std::make_shared<v0::Sin>(sin_input);
        auto cos = std::make_shared<v0::Cos>(cos_input);
        if (reference) {
            keep_all({angles, sin_input, cos_input, sin, cos});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

// The pass, EinsumDecomposition and ConvertBroadcast3, then the pass again, as in the CPU plugin under bf16
class DisableFP16CompForRopeAnglesDecomposedOpsTest : public RopeAnglesMarksTest,
                                                      public testing::WithParamInterface<AngleForm> {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
        manager.register_pass<ov::pass::EinsumDecomposition>();
        manager.register_pass<ov::pass::ConvertBroadcast3>();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    }

    static std::string getTestCaseName(const testing::TestParamInfo<AngleForm>& info) {
        return angle_form_names[static_cast<int>(info.param)];
    }
};

std::shared_ptr<ov::Model> getDecomposedOpsModel(AngleForm form) {
    const auto r = make_angles(form, true, ov::PartialShape{1, -1});
    return std::make_shared<ov::Model>(ov::OutputVector{r.sin, r.cos}, ov::ParameterVector{r.position_ids});
}

// The Einsum decomposed to Unsqueeze(positions) * Unsqueeze(inv_freq), the v3 Broadcast to positions * ones, all marked
std::shared_ptr<ov::Model> getDecomposedOpsModelRef(AngleForm form) {
    auto r = make_angles(form, true, ov::PartialShape{1, -1});
    const auto& convert = r.chain[0];
    if (form == AngleForm::Einsum) {
        const auto& einsum = r.chain[1];
        auto positions = std::make_shared<v0::Unsqueeze>(convert, i64_constant({2}));
        auto frequencies = std::make_shared<v0::Unsqueeze>(einsum->input_value(1), i64_constant({0, 1}));
        auto angles = std::make_shared<v1::Multiply>(positions, frequencies);
        ov::replace_node(einsum, angles);
        r.chain[1] = angles;
        r.chain.insert(r.chain.end(), {positions, frequencies});
    } else {
        const auto& broadcast = r.chain[1];
        auto ones =
            std::make_shared<v1::Multiply>(convert, v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1}, {1.0f}));
        ov::replace_node(broadcast, ones);
        r.chain[1] = ones;
    }
    mark_chain(r);
    return std::make_shared<ov::Model>(ov::OutputVector{r.sin, r.cos}, ov::ParameterVector{r.position_ids});
}

}  // namespace

// Under bf16 the CPU plugin runs the pass after EinsumDecomposition and ConvertBroadcast3, which replace marked ops
// without copying the marks: every operation from the positions to Sin/Cos ends up marked.
TEST_P(DisableFP16CompForRopeAnglesDecomposedOpsTest, MarksDecomposedOps) {
    model = getDecomposedOpsModel(GetParam());
    model_ref = getDecomposedOpsModelRef(GetParam());
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesDecomposedOpsTest,
                         testing::Values(AngleForm::Einsum, AngleForm::ModernBert),
                         DisableFP16CompForRopeAnglesDecomposedOpsTest::getTestCaseName);

// Invariant: the pass writes only the (f32, f16) form, which MarkSugraphsToKeepInMixedPrecision neither reads nor
// propagates, so on every graph the marks MarkSugraphsToKeepInMixedPrecision sets are those it sets without the pass,
// and after ConvertPrecision every node has the type it has without the pass, except the nodes the pass keeps in f32.

namespace {

// How the rotation of q (a Multiply reading Sin or Cos) ends up after ConvertPrecision without the pass (Unchanged:
// only compared with the model without the pass)
enum class RotationType { F16, F32, Unchanged };

struct BaselineMarkingCase {
    std::string name;
    std::function<std::shared_ptr<ov::Model>()> build;
    RotationType rotation;
};

using ModelTransform = std::function<void(const std::shared_ptr<ov::Model>&)>;

void run_pass(const std::shared_ptr<ov::Model>& model) {
    ov::pass::DisableFP16CompForRopeAngles().run_on_model(model);
}

bool is_rotation(const std::shared_ptr<ov::Node>& node) {
    if (!ov::is_type<v1::Multiply>(node)) {
        return false;
    }
    for (const auto& input : node->input_values()) {
        if (ov::is_type_any_of<v0::Sin, v0::Cos>(input.get_node())) {
            return true;
        }
    }
    return false;
}

// Gives each node a deterministic friendly name (its position in get_ordered_ops, in its body), so that the nodes of
// two builds of a case, and of a model before and after ConvertPrecision, can be matched; Sin, Cos and the rotation of
// q are tagged
void name_nodes(const std::shared_ptr<ov::Model>& model, const std::string& prefix = "") {
    size_t index = 0;
    for (const auto& node : model->get_ordered_ops()) {
        std::string tag = node->get_type_name();
        if (ov::is_type<v0::Sin>(node)) {
            tag = "rope_sin";
        } else if (ov::is_type<v0::Cos>(node)) {
            tag = "rope_cos";
        } else if (is_rotation(node)) {
            tag = "rope_rotation";
        }
        const auto name = prefix + tag + "_" + std::to_string(index++);
        node->set_friendly_name(name);
        if (const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
            for (size_t i = 0; i < multi_subgraph->get_internal_subgraphs_size(); ++i) {
                name_nodes(multi_subgraph->get_function(static_cast<int>(i)), name + "/" + std::to_string(i) + "/");
            }
        }
    }
}

std::shared_ptr<ov::Model> build_named(const BaselineMarkingCase& test_case) {
    const auto model = test_case.build();
    name_nodes(model);
    return model;
}

// The nodes by friendly name, the bodies included (the names of name_nodes are unique)
void collect_nodes(const std::shared_ptr<ov::Model>& model, std::map<std::string, std::shared_ptr<ov::Node>>& nodes) {
    for (const auto& node : model->get_ordered_ops()) {
        nodes[node->get_friendly_name()] = node;
        if (const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
            for (size_t i = 0; i < multi_subgraph->get_internal_subgraphs_size(); ++i) {
                collect_nodes(multi_subgraph->get_function(static_cast<int>(i)), nodes);
            }
        }
    }
}

std::map<std::string, std::shared_ptr<ov::Node>> nodes_of(const std::shared_ptr<ov::Model>& model) {
    std::map<std::string, std::shared_ptr<ov::Node>> nodes;
    collect_nodes(model, nodes);
    return nodes;
}

// the rt_info keys other than the disabled precision conversions
std::set<std::string> other_rt_keys(const ov::RTMap& rt_info) {
    const std::string disabled_conversions_key = ov::DisablePrecisionConversion::get_type_info_static();
    std::set<std::string> keys;
    for (const auto& [key, value] : rt_info) {
        if (key != disabled_conversions_key) {
            keys.insert(key);
        }
    }
    return keys;
}

// the conversions disabled from any type (the disable_conversion(node, to) form)
std::set<ov::element::Type> propagated_marks(const ov::Node* node) {
    const auto map = rope_disabled_conversions(node);
    const auto it = map.find(ov::element::dynamic);
    return it == map.end() ? std::set<ov::element::Type>{} : it->second;
}

// The rt_info MarkSugraphsToKeepInMixedPrecision reads and writes: the disable_conversion(node, to) marks and the other
// rt_info keys of the node and of its inputs, compared node by node
void compare_baseline_marks(const std::map<std::string, std::shared_ptr<ov::Node>>& nodes,
                            const std::map<std::string, std::shared_ptr<ov::Node>>& ref_nodes,
                            std::ostream& errors) {
    if (nodes.size() != ref_nodes.size()) {
        errors << "different numbers of nodes: " << nodes.size() << " and " << ref_nodes.size() << "\n";
    }
    for (const auto& [name, ref_node] : ref_nodes) {
        const auto it = nodes.find(name);
        if (it == nodes.end()) {
            errors << name << " is missing\n";
            continue;
        }
        const auto& node = it->second;
        if (propagated_marks(node.get()) != propagated_marks(ref_node.get())) {
            errors << name << ": disable_conversion(node, to) marks differ\n";
        }
        if (other_rt_keys(node->get_rt_info()) != other_rt_keys(ref_node->get_rt_info())) {
            errors << name << ": rt_info keys differ\n";
        }
        for (size_t i = 0; i < node->get_input_size() && i < ref_node->get_input_size(); ++i) {
            if (other_rt_keys(node->input(i).get_rt_info()) != other_rt_keys(ref_node->input(i).get_rt_info())) {
                errors << name << ": rt_info keys of input " << i << " differ\n";
            }
        }
    }
}

// The transform changes neither the nodes nor the edges, and adds the (f32, f16) mark only
testing::AssertionResult adds_only_kept_marks(const BaselineMarkingCase& test_case) {
    const auto model = build_named(test_case);
    const auto ref = build_named(test_case);
    std::ostringstream errors;
    if (ov::pass::DisableFP16CompForRopeAngles().run_on_model(model)) {
        errors << "the pass reports a change\n";
    }
    const auto nodes = nodes_of(model);
    const auto ref_nodes = nodes_of(ref);
    compare_baseline_marks(nodes, ref_nodes, errors);
    size_t kept = 0;
    for (const auto& [name, ref_node] : ref_nodes) {
        const auto it = nodes.find(name);
        if (it == nodes.end()) {
            continue;
        }
        const auto& node = it->second;
        if (node->get_type_info() != ref_node->get_type_info() ||
            node->get_input_size() != ref_node->get_input_size()) {
            errors << name << ": different node\n";
            continue;
        }
        for (size_t i = 0; i < node->get_input_size(); ++i) {
            const auto source = node->input_value(i), ref_source = ref_node->input_value(i);
            if (source.get_node()->get_friendly_name() != ref_source.get_node()->get_friendly_name() ||
                source.get_index() != ref_source.get_index()) {
                errors << name << ": input " << i << " has another source\n";
            }
        }
        for (size_t i = 0; i < node->get_output_size(); ++i) {
            if (node->output(i).get_target_inputs().size() != ref_node->output(i).get_target_inputs().size()) {
                errors << name << ": output " << i << " has other consumers\n";
            }
            if (node->get_output_element_type(i) != ref_node->get_output_element_type(i)) {
                errors << name << ": output " << i << " has another type\n";
            }
        }
        auto disabled = rope_disabled_conversions(node.get());
        if (has_entry(disabled, ov::element::f32, ov::element::f16)) {
            ++kept;
            disabled[ov::element::f32].erase(ov::element::f16);
            if (disabled[ov::element::f32].empty()) {
                disabled.erase(ov::element::f32);
            }
        }
        if (disabled != rope_disabled_conversions(ref_node.get())) {
            errors << name << ": a conversion other than f32 -> f16 is disabled\n";
        }
    }
    if (kept == 0) {
        errors << "no node is kept in f32\n";
    }
    const auto message = errors.str();
    return message.empty() ? testing::AssertionSuccess() : testing::AssertionFailure() << message;
}

// MarkSugraphsToKeepInMixedPrecision as ConvertPrecision runs it: on the model (its matcher passes go into the bodies
// too), then, for each If/Loop/TensorIterator that ConvertPrecision does not skip, on each body, recursively
void mark_as_convert_precision(const std::shared_ptr<ov::Model>& model) {
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.run_passes(model);
    for (const auto& node : model->get_ordered_ops()) {
        const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node);
        // ConvertPrecision skips a node whose f32 -> f16 conversion is disabled, its bodies included
        if (!multi_subgraph || ov::is_conversion_disabled(node, ov::element::f32, ov::element::f16)) {
            continue;
        }
        for (size_t i = 0; i < multi_subgraph->get_internal_subgraphs_size(); ++i) {
            mark_as_convert_precision(multi_subgraph->get_function(static_cast<int>(i)));
        }
    }
}

// After MarkSugraphsToKeepInMixedPrecision run as in ConvertPrecision, the model transformed by the transform has
// the marks of the model without it
testing::AssertionResult keeps_baseline_marks(const BaselineMarkingCase& test_case, const ModelTransform& transform) {
    const auto model = build_named(test_case);
    const auto ref = build_named(test_case);
    transform(model);
    mark_as_convert_precision(model);
    mark_as_convert_precision(ref);
    std::ostringstream errors;
    compare_baseline_marks(nodes_of(model), nodes_of(ref), errors);
    const auto message = errors.str();
    return message.empty() ? testing::AssertionSuccess() : testing::AssertionFailure() << message;
}

void convert_to_f16(const std::shared_ptr<ov::Model>& model) {
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                      type_to_fuse_map{},
                                                      true,    // keep_precision_sensitive_in_fp32
                                                      false);  // convert_input_output_precision
    manager.run_passes(model);
}

// After ConvertPrecision(f32 -> f16) with the precision sensitive nodes kept in f32, every node of the model
// transformed by the transform has the type it has without it, except the nodes the transform keeps in f32, which are
// f32. Sin and Cos are f32, and the rotation of q has the expected type.
testing::AssertionResult keeps_baseline_types(const BaselineMarkingCase& test_case, const ModelTransform& transform) {
    const auto model = build_named(test_case);
    const auto ref = build_named(test_case);
    transform(model);
    std::set<std::string> kept;
    for (const auto& [name, node] : nodes_of(model)) {
        if (ov::is_conversion_disabled(node, ov::element::f32, ov::element::f16)) {
            kept.insert(name);
        }
    }
    // the names and output types before ConvertPrecision
    std::map<std::string, std::vector<ov::element::Type>> original_types;
    for (const auto& [name, node] : nodes_of(ref)) {
        for (const auto& output : node->outputs()) {
            original_types[name].push_back(output.get_element_type());
        }
    }
    std::ostringstream errors;
    for (const auto& [converted, label] :
         {std::make_pair(ref, "without the transform"), std::make_pair(model, "with it")}) {
        try {
            convert_to_f16(converted);
            converted->validate_nodes_and_infer_types();
        } catch (const std::exception& e) {
            return testing::AssertionFailure() << "ConvertPrecision or validation failed " << label << ": " << e.what();
        }
    }
    const auto nodes = nodes_of(model);
    const auto ref_nodes = nodes_of(ref);
    size_t rotations = 0;
    for (const auto& [name, types] : original_types) {
        const auto it = nodes.find(name);
        const auto ref_it = ref_nodes.find(name);
        if ((it == nodes.end()) != (ref_it == ref_nodes.end())) {
            errors << name << " is in one model only\n";
            continue;
        }
        if (it == nodes.end()) {
            continue;
        }
        const auto& node = it->second;
        const auto& ref_node = ref_it->second;
        for (size_t i = 0; i < node->get_output_size(); ++i) {
            const auto type = node->get_output_element_type(i), ref_type = ref_node->get_output_element_type(i);
            if (kept.count(name) && i < types.size() && types[i] == ov::element::f32) {
                if (type != ov::element::f32) {
                    errors << name << " is kept but " << type << "\n";
                }
            } else if (type != ref_type) {
                errors << name << ": " << type << " instead of " << ref_type << "\n";
            }
        }
        if (name.find("rope_sin") != std::string::npos || name.find("rope_cos") != std::string::npos) {
            if (node->get_output_element_type(0) != ov::element::f32) {
                errors << name << " is " << node->get_output_element_type(0) << "\n";
            }
        }
        if (name.find("rope_rotation") != std::string::npos) {
            ++rotations;
            const auto type = ref_node->get_output_element_type(0);
            if ((test_case.rotation == RotationType::F16 && type != ov::element::f16) ||
                (test_case.rotation == RotationType::F32 && type != ov::element::f32)) {
                errors << name << " (without the pass) is " << type << "\n";
            }
        }
    }
    if (test_case.rotation != RotationType::Unchanged && rotations == 0) {
        errors << "no rotation\n";
    }
    const auto message = errors.str();
    return message.empty() ? testing::AssertionSuccess() : testing::AssertionFailure() << message;
}

// Cos -> {rotation, 1 / Maximum(1 - cos, eps)}
std::shared_ptr<ov::Model> make_sensitive_consumer_model() {
    return make_rotation_model(AngleForm::MatMulTranspose, true);
}

// In a Loop body, integer positions -> angles -> Sin S, Cos; S -> {Add(S, Range(0, stop, 1)), q * S}
std::shared_ptr<ov::Model> make_sin_with_range_consumer_model() {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto stop = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles =
        std::make_shared<v1::Multiply>(convert,
                                       v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
    auto sin = std::make_shared<v0::Sin>(angles);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto with_range = std::make_shared<v1::Add>(sin, make_float_range(stop));
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    return std::make_shared<ov::Model>(ov::OutputVector{rotated, with_range},
                                       ov::ParameterVector{position_ids, stop, q});
}

// float positions -> * inv_freq -> Sin, Cos -> q * cos + q * sin -> MatMul
std::shared_ptr<ov::Model> make_rotation_of_positions(const ov::Output<ov::Node>& positions,
                                                      const ov::ParameterVector& parameters) {
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto angles =
        std::make_shared<v1::Multiply>(positions,
                                       v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    auto all_parameters = parameters;
    all_parameters.push_back(q);
    return std::make_shared<ov::Model>(ov::OutputVector{projected}, all_parameters);
}

// Downward propagation from MarkDivWithEps: positions p / (s + 1e-9)
std::shared_ptr<ov::Model> make_div_with_eps_positions_model() {
    auto p = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto s = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto positions =
        std::make_shared<v1::Divide>(p,
                                     std::make_shared<v1::Add>(s, v0::Constant::create(ov::element::f32, {}, {1e-9f})));
    return make_rotation_of_positions(positions, {p, s});
}

// Downward propagation from MarkExpInReduceOpPath: positions ReduceSum(Exp(x))
std::shared_ptr<ov::Model> make_exp_in_reduce_positions_model() {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 4});
    auto positions = std::make_shared<v1::ReduceSum>(std::make_shared<v0::Exp>(x), i64_constant({-1}), true);
    return make_rotation_of_positions(positions, {x});
}

// Downward propagation from the RandomUniform marking: random positions
std::shared_ptr<ov::Model> make_random_uniform_positions_model() {
    auto positions = std::make_shared<ov::op::v8::RandomUniform>(i64_constant({1, 16, 1}),
                                                                 v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                                 v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                                 ov::element::f32);
    return make_rotation_of_positions(positions, {});
}

// Downward propagation from marks set before ConvertPrecision (the dequantization of compressed frequencies marked as
// by KeepDequantizationPrecision): integer positions * ((Convert(u8) - zero point) * scale)
std::shared_ptr<ov::Model> make_premarked_dequantization_model() {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto weights = std::make_shared<v0::Convert>(
        v0::Constant::create(ov::element::u8, ov::Shape{1, 1, half_dim}, std::vector<uint8_t>{1, 2, 3, 4}),
        ov::element::f32);
    auto zero_point =
        std::make_shared<v0::Convert>(v0::Constant::create(ov::element::u8, ov::Shape{}, {1}), ov::element::f32);
    auto shifted = std::make_shared<v1::Subtract>(weights, zero_point);
    auto frequencies = std::make_shared<v1::Multiply>(shifted, v0::Constant::create(ov::element::f32, {}, {0.01f}));
    for (const auto& node : ov::NodeVector{weights, zero_point, shifted, frequencies}) {
        ov::disable_conversion(node, ov::element::f16);
    }
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(convert, frequencies);
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{projected}, ov::ParameterVector{position_ids, q});
}

// A FakeQuantize on float Range positions: FakeQuantize(Unsqueeze(Range(0, stop, 1))) * inv_freq -> Sin, Cos
std::shared_ptr<ov::Model> make_fake_quantized_range_positions_model() {
    auto stop = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto range =
        std::make_shared<v0::Unsqueeze>(std::make_shared<v0::Unsqueeze>(make_float_range(stop), i64_constant({0})),
                                        i64_constant({-1}));
    auto positions = std::make_shared<v0::FakeQuantize>(range,
                                                        v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                        v0::Constant::create(ov::element::f32, {}, {255.0f}),
                                                        v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                        v0::Constant::create(ov::element::f32, {}, {255.0f}),
                                                        256);
    return make_rotation_of_positions(positions, {stop});
}

std::vector<BaselineMarkingCase> baseline_marking_cases() {
    std::vector<BaselineMarkingCase> cases;
    for (const auto form : {AngleForm::MatMulTranspose,
                            AngleForm::MatMulPositionsFirst,
                            AngleForm::Multiply,
                            AngleForm::ModernBert,
                            AngleForm::Einsum,
                            AngleForm::ShapeOpChain,
                            AngleForm::FloatPositions,
                            AngleForm::LtxVideo}) {
        const std::string form_name = angle_form_names[static_cast<int>(form)];
        const auto build = [form] {
            return make_rotation_model(form, false);
        };
        cases.push_back({form_name + "_TopLevel", build, RotationType::F16});
        cases.push_back({form_name + "_Loop",
                         [build] {
                             return wrap_in_loop(build());
                         },
                         RotationType::F16});
        cases.push_back({form_name + "_If",
                         [build] {
                             return wrap_in_if(build(), build());
                         },
                         RotationType::F16});
        cases.push_back({form_name + "_NestedLoop",
                         [build] {
                             return wrap_in_loop(wrap_in_loop(build()));
                         },
                         RotationType::F16});
    }
    cases.push_back({"SensitiveConsumer", make_sensitive_consumer_model, RotationType::F16});
    cases.push_back({"SensitiveConsumerInLoop",
                     [] {
                         return wrap_in_loop(make_sensitive_consumer_model());
                     },
                     RotationType::F32});
    // SharedRangeInput is not wrapped in a Loop: there, ConvertPrecision fails with or without the pass (the body
    // Parameter kept in f32 by MarkFloatingPointRange gets the f16 type of the Loop input on revalidation, and its
    // f32 consumer throws). See https://github.com/openvinotoolkit/openvino/issues/40593
    cases.push_back({"SharedRangeInput", getSharedRangeInputModel, RotationType::F32});
    cases.push_back({"ChainedRanges", getChainedRangesModel, RotationType::F32});
    cases.push_back({"RangeFrequencies", getRangeFrequenciesModel, RotationType::F32});
    cases.push_back({"SinWithRangeConsumer", make_sin_with_range_consumer_model, RotationType::Unchanged});
    cases.push_back({"SinWithRangeConsumerInLoop",
                     [] {
                         return wrap_in_loop(make_sin_with_range_consumer_model());
                     },
                     RotationType::F32});
    cases.push_back({"DivWithEpsPositions", make_div_with_eps_positions_model, RotationType::Unchanged});
    cases.push_back({"ExpInReducePositions", make_exp_in_reduce_positions_model, RotationType::Unchanged});
    cases.push_back({"RandomUniformPositions", make_random_uniform_positions_model, RotationType::Unchanged});
    cases.push_back({"PremarkedDequantization", make_premarked_dequantization_model, RotationType::Unchanged});
    cases.push_back(
        {"FakeQuantizedRangePositions", make_fake_quantized_range_positions_model, RotationType::Unchanged});
    cases.push_back({"FourierHead", getFourierHeadModel, RotationType::Unchanged});
    return cases;
}

class DisableFP16CompForRopeAnglesBaselineTest : public testing::TestWithParam<BaselineMarkingCase> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<BaselineMarkingCase>& info) {
        return info.param.name;
    }
};

// The negative control of the invariant: the pass with its marks turned into the disable_conversion(node, f16) form,
// which MarkSugraphsToKeepInMixedPrecision propagates
void run_pass_with_propagated_marks(const std::shared_ptr<ov::Model>& model) {
    run_pass(model);
    for (const auto& [name, node] : nodes_of(model)) {
        if (has_kept_mark(node.get())) {
            ov::enable_conversion(node, ov::element::f32, ov::element::f16);
            ov::disable_conversion(node, ov::element::f16);
        }
    }
}

}  // namespace

// The pass alone adds no node and no edge, changes no type, and adds only the (f32, f16) mark.
TEST_P(DisableFP16CompForRopeAnglesBaselineTest, AddsOnlyKeptMarks) {
    EXPECT_TRUE(adds_only_kept_marks(GetParam()));
}

// MarkSugraphsToKeepInMixedPrecision, run as ConvertPrecision runs it (on the model, then on each body), sets the
// same marks with and without the pass.
TEST_P(DisableFP16CompForRopeAnglesBaselineTest, KeepsBaselineMarks) {
    EXPECT_TRUE(keeps_baseline_marks(GetParam(), run_pass));
}

// After ConvertPrecision, every node has the type it has without the pass, except the nodes the pass keeps in
// f32.
TEST_P(DisableFP16CompForRopeAnglesBaselineTest, KeepsBaselineTypes) {
    EXPECT_TRUE(keeps_baseline_types(GetParam(), run_pass));
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesBaselineTest,
                         testing::ValuesIn(baseline_marking_cases()),
                         DisableFP16CompForRopeAnglesBaselineTest::getTestCaseName);

// The invariant detects seeding: with the marks of the pass in the disable_conversion(node, f16) form, which
// MarkSugraphsToKeepInMixedPrecision propagates, the checks fail (the rotation of q, or the producers of float
// positions, end up in f32, or more nodes are marked). Except where every node the pass marks is already marked
// without the pass with that form (a float Range, MarkDivWithEps, MarkExpInReduceOpPath or RandomUniform seed reaching
// the whole angle chain): seeding it again changes nothing there.
TEST(TransformationTests, DisableFP16CompForRopeAnglesBaselineTestDetectsPropagatedMarks) {
    const std::set<std::string> already_marked_without_pass{"SharedRangeInput",
                                                            "ChainedRanges",
                                                            "RangeFrequencies",
                                                            "DivWithEpsPositions",
                                                            "ExpInReducePositions",
                                                            "RandomUniformPositions"};
    size_t checked = 0;
    for (const auto& test_case : baseline_marking_cases()) {
        if (already_marked_without_pass.count(test_case.name)) {
            continue;
        }
        ++checked;
        const bool marks = keeps_baseline_marks(test_case, run_pass_with_propagated_marks);
        const bool types = keeps_baseline_types(test_case, run_pass_with_propagated_marks);
        EXPECT_FALSE(marks && types) << test_case.name;
    }
    EXPECT_EQ(checked, baseline_marking_cases().size() - already_marked_without_pass.size());
}
