// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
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
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/convert_precision.hpp"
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

// The reference marks of the nodes that MarkSugraphsToKeepInMixedPrecision keeps in f32: disable_conversion(node, f16)
void keep_sensitive(const ov::NodeVector& nodes) {
    for (const auto& node : nodes) {
        ov::disable_conversion(node, ov::element::f16);
    }
}

// The Convert that AlignMixedFP32FP16Types inserts in front of a node kept in f32, with the mark form of that node:
// disable_conversion(convert, f16) when it is kept by MarkSugraphsToKeepInMixedPrecision, (f32, f16) otherwise
std::shared_ptr<v0::Convert> converted_to_f32(const ov::Output<ov::Node>& input, bool sensitive_consumer) {
    auto convert = std::make_shared<v0::Convert>(input, ov::element::f32);
    if (sensitive_consumer) {
        ov::disable_conversion(convert, ov::element::f16);
    } else {
        ov::disable_conversion(convert, ov::element::f32, ov::element::f16);
    }
    ov::pass::disable_constant_folding(convert);
    return convert;
}

// The Convert to f16 that AlignMixedFP32FP16Types inserts after a node kept in f32 (not marked)
std::shared_ptr<v0::Convert> converted_to_f16(const ov::Output<ov::Node>& output) {
    auto convert = std::make_shared<v0::Convert>(output, ov::element::f16);
    ov::pass::disable_constant_folding(convert);
    return convert;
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

// The precision of the angles: as built (f32), or after ConvertPrecision(f32 -> f16) with the angles kept in f32 by
// DisableFP16CompForRopeAngles or converted to f16 without it (the inputs are then in f16)
enum class AnglesPrecision { Original, KeptInF32, ConvertedToF16 };

RopeAngles make_angles(AngleForm form,
                       bool with_concat,
                       const ov::PartialShape& positions_shape,
                       AnglesPrecision precision = AnglesPrecision::Original) {
    RopeAngles r;
    const bool converted = precision != AnglesPrecision::Original;
    const bool kept_after_conversion = precision == AnglesPrecision::KeptInF32;
    const auto float_type = precision == AnglesPrecision::ConvertedToF16 ? ov::element::f16 : ov::element::f32;
    const auto input_type = converted ? ov::element::f16 : ov::element::f32;
    const bool float_positions = form == AngleForm::FloatPositions || form == AngleForm::LtxVideo;
    r.position_ids = std::make_shared<v0::Parameter>(float_positions ? input_type : ov::element::i64, positions_shape);
    const auto unsqueeze_axis = form == AngleForm::MatMulTranspose ? 1 : -1;
    std::shared_ptr<ov::Node> convert;
    if (float_positions) {
        // the Unsqueeze of the float positions is kept as a producer of the angles (when kept after the conversion,
        // it reads the f16 positions through the Convert of AlignMixedFP32FP16Types)
        const auto positions =
            kept_after_conversion ? converted_to_f32(r.position_ids, false)->output(0) : r.position_ids->output(0);
        convert = std::make_shared<v0::Unsqueeze>(positions, i64_constant({unsqueeze_axis}));
    } else if (form == AngleForm::Einsum) {
        convert = std::make_shared<v0::Convert>(r.position_ids, float_type);
    } else if (form == AngleForm::MatMulPositionsFirst) {
        // torch.outer: the float positions are unsqueezed
        convert = std::make_shared<v0::Convert>(r.position_ids, float_type);
        r.chain.push_back(convert);
        convert = std::make_shared<v0::Unsqueeze>(convert, i64_constant({unsqueeze_axis}));
    } else {
        auto positions = std::make_shared<v0::Unsqueeze>(r.position_ids, i64_constant({unsqueeze_axis}));
        convert = std::make_shared<v0::Convert>(positions, float_type);
    }
    r.chain.push_back(convert);
    std::shared_ptr<ov::Node> angles;
    switch (form) {
    case AngleForm::MatMulTranspose: {
        auto freq = v0::Constant::create(float_type, ov::Shape{1, half_dim, 1}, inv_freq());
        auto matmul = std::make_shared<v0::MatMul>(freq, convert);
        angles = std::make_shared<v1::Transpose>(matmul, i64_constant({0, 2, 1}));
        r.chain.insert(r.chain.end(), {matmul, angles});
        break;
    }
    case AngleForm::MatMulPositionsFirst: {
        auto freq = v0::Constant::create(float_type, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v0::MatMul>(convert, freq);
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::Multiply: {
        auto freq = v0::Constant::create(float_type, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v1::Multiply>(convert, freq);
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::ModernBert: {
        auto broadcast =
            std::make_shared<v3::Broadcast>(convert, i64_constant({1, 1, 1}), ov::op::BroadcastType::BIDIRECTIONAL);
        auto reshaped = std::make_shared<v1::Reshape>(broadcast, i64_constant({1, 1, -1}), false);
        auto freq = v0::Constant::create(float_type, ov::Shape{1, half_dim, 1}, inv_freq());
        auto matmul = std::make_shared<v0::MatMul>(freq, reshaped);
        auto matmul_reshaped =
            std::make_shared<v1::Reshape>(matmul, i64_constant({1, static_cast<int64_t>(half_dim), -1}), false);
        angles = std::make_shared<v1::Transpose>(matmul_reshaped, i64_constant({0, 2, 1}));
        r.chain.insert(r.chain.end(), {broadcast, reshaped, matmul, matmul_reshaped, angles});
        break;
    }
    case AngleForm::Einsum: {
        auto freq = v0::Constant::create(float_type, ov::Shape{half_dim}, inv_freq());
        angles = std::make_shared<v7::Einsum>(ov::OutputVector{convert, freq}, "bi,j->bij");
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::ShapeOpChain: {
        // when kept after the conversion, the ShapeOf (converted) reads the f32 positions through the Convert of
        // AlignMixedFP32FP16Types
        const auto shape_of_input = kept_after_conversion ? converted_to_f16(convert)->output(0) : convert->output(0);
        auto broadcast = std::make_shared<v1::Broadcast>(convert, std::make_shared<v3::ShapeOf>(shape_of_input));
        auto squeezed = std::make_shared<v15::Squeeze>(broadcast, i64_constant({-1}));
        auto unsqueezed = std::make_shared<v0::Unsqueeze>(squeezed, i64_constant({-1}));
        auto freq = v0::Constant::create(float_type, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v1::Multiply>(unsqueezed, freq);
        r.chain.insert(r.chain.end(), {broadcast, squeezed, unsqueezed, angles});
        break;
    }
    case AngleForm::FloatPositions: {
        auto freq = v0::Constant::create(float_type, ov::Shape{1, 1, half_dim}, inv_freq());
        angles = std::make_shared<v1::Multiply>(convert, freq);
        r.chain.push_back(angles);
        break;
    }
    case AngleForm::LtxVideo: {
        auto freq = v0::Constant::create(float_type, ov::Shape{1, 1, half_dim}, inv_freq());
        auto multiply = std::make_shared<v1::Multiply>(convert, freq);
        auto add = std::make_shared<v1::Add>(multiply, v0::Constant::create(float_type, {}, {-1.0f}));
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
    r.q = std::make_shared<v0::Parameter>(input_type, ov::PartialShape{1, positions_shape[1], dim});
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

// The rt_info of a node that the comparator does not compare by value: its disabled precision conversions (all the
// entries) and whether its constant folding is disabled
struct NodeMarks {
    std::string name;
    ov::DisabledPrecisionMap disabled_conversions;
    bool constant_folding_disabled;
};

// The marks of each node (in the order of get_ordered_ops), the bodies of If/Loop/TensorIterator included
void collect_marks(const std::shared_ptr<ov::Model>& m, const std::string& prefix, std::vector<NodeMarks>& marks) {
    for (const auto& node : m->get_ordered_ops()) {
        marks.push_back({prefix + node->get_type_name(),
                         rope_disabled_conversions(node.get()),
                         ov::pass::constant_folding_is_disabled(node)});
        if (const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
            for (size_t i = 0; i < multi_subgraph->get_internal_subgraphs_size(); ++i) {
                collect_marks(multi_subgraph->get_function(static_cast<int>(i)),
                              prefix + node->get_type_name() + "/" + std::to_string(i) + "/",
                              marks);
            }
        }
    }
}

// Checks the exact disabled conversions and constant folding marks of every node and the bodies of If nodes; the tests
// register the passes
class RopeAnglesMarksTest : public TransformationTestsF {
public:
    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        // The comparator checks that the reference rt_info keys are in the model, not their values (and not the keys
        // of the model missing from the reference): compare the marks node by node, both ways
        std::vector<NodeMarks> marks, ref_marks;
        collect_marks(model, "", marks);
        collect_marks(model_ref, "", ref_marks);
        ASSERT_EQ(marks.size(), ref_marks.size());
        for (size_t i = 0; i < marks.size(); ++i) {
            EXPECT_EQ(marks[i].name, ref_marks[i].name);
            EXPECT_EQ(marks[i].disabled_conversions, ref_marks[i].disabled_conversions)
                << "disabled conversions of " << marks[i].name << " (#" << i << ")";
            EXPECT_EQ(marks[i].constant_folding_disabled, ref_marks[i].constant_folding_disabled)
                << "disabled constant folding of " << marks[i].name << " (#" << i << ")";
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

namespace {

// Runs the pass P and expects it to report no change
template <class P>
struct ExpectNoChange : ov::pass::ModelPass {
    OPENVINO_MODEL_PASS_RTTI("ExpectNoChange");
    bool run_on_model(const std::shared_ptr<ov::Model>& m) override {
        EXPECT_FALSE(P().run_on_model(m));
        return false;
    }
};

}  // namespace

// The pass changes rt_info only: it reports no change and adds no node, in a body as well.
TEST_F(RopeAnglesMarksTest, ReportsNoChangeAndAddsNoNodes) {
    model = wrap_in_loop(make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
    manager.register_pass<ExpectNoChange<ov::pass::DisableFP16CompForRopeAngles>>();
    model_ref = wrap_in_loop(make_model_ref(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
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

// Two Sins of float values (one behind a shape operation, so both have the same table root), and two Cos of other
// float values: no root feeds both a Sin and a Cos, so these are activations, left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsTwoSinsOrTwoCosWithFloatPositions) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto sin_angles =
        std::make_shared<v1::Multiply>(x,
                                       v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
    auto sin = std::make_shared<v0::Sin>(sin_angles);
    auto unsqueezed_sin = std::make_shared<v0::Sin>(std::make_shared<v0::Unsqueeze>(sin_angles, i64_constant({0})));
    auto cos_angles = std::make_shared<v1::Multiply>(x, filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f));
    auto cos = std::make_shared<v0::Cos>(cos_angles);
    auto other_cos = std::make_shared<v0::Cos>(cos_angles);
    model = std::make_shared<ov::Model>(ov::OutputVector{sin, unsqueezed_sin, cos, other_cos}, ov::ParameterVector{x});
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

// After ConvertPrecision: the f32 table converted to f16 (by the Convert of AlignMixedFP32FP16Types) in front of the
// f16 rotation of q. The folded table has no mark: ConstantFolding copies only the copyable rt_info.
std::shared_ptr<ov::Model> getConstantPositionsModelRef() {
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, constant_positions, half_dim});
    auto table = v0::Constant::create(ov::element::f32, ov::Shape{1, constant_positions, half_dim}, cos_table());
    auto rotated = std::make_shared<v1::Multiply>(q, converted_to_f16(table));
    return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{q});
}

// DisableFP16CompForRopeAngles, ConvertPrecision(f32 -> f16) with the precision sensitive nodes kept in f32, and
// ConstantFolding
class DisableFP16CompForRopeAnglesFoldingTest : public RopeAnglesMarksTest {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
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

// After ConvertPrecision: the outer Convert is i64 -> f16 and the body Parameters are f16; in the body, the positions
// reach the angles through the f16 -> f32 Convert of AlignMixedFP32FP16Types, and the rotation of q, in f16, reads
// Sin/Cos through its f32 -> f16 Converts
std::shared_ptr<ov::Model> getPositionsConvertedOutsideLoopModelRef() {
    auto positions = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, half_dim});
    auto angles = std::make_shared<v1::Multiply>(converted_to_f32(positions, false),
                                                 filled_constant(ov::element::f32, {1, 1, half_dim}, 0.5f));
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    keep_all({angles, cos, sin});
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, converted_to_f16(cos)),
                                             std::make_shared<v1::Multiply>(q, converted_to_f16(sin)));
    auto loop_model =
        wrap_in_loop(std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q}));
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1, 1});
    auto outer_positions = loop_model->get_parameters()[0];
    ov::replace_node(outer_positions, std::make_shared<v0::Convert>(position_ids, ov::element::f16));
    return std::make_shared<ov::Model>(loop_model->get_results(),
                                       ov::ParameterVector{position_ids, loop_model->get_parameters()[1]});
}

// DisableFP16CompForRopeAngles and ConvertPrecision(f32 -> f16) with the precision sensitive nodes kept in f32
class DisableFP16CompForRopeAnglesLoopInputTest : public RopeAnglesMarksTest {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
        manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                          type_to_fuse_map{},
                                                          true);
    }
};

}  // namespace

// Positions converted to f32 outside of a Loop are a float Parameter in its body: the body chain is marked as with
// float positions. The outer Convert is not marked (see the next test for the resulting types).
TEST_F(DisableFP16CompForRopeAnglesTest, MarksBodyWithPositionsConvertedOutside) {
    model = make_loop_with_positions_converted_outside(false);
    model_ref = make_loop_with_positions_converted_outside(true);
}

// Limitation: ConvertPrecision converts the outer Convert to i64 -> f16 and the body Parameter to f16, so the positions
// reach the body already rounded to f16; only the angles and Sin/Cos computed from them are kept in f32.
TEST_F(DisableFP16CompForRopeAnglesLoopInputTest, PositionsConvertedOutsideLoopReachBodyInF16) {
    model = make_loop_with_positions_converted_outside(false);
    model_ref = getPositionsConvertedOutsideLoopModelRef();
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

// The reference marks of the angles of make_angles after ConvertPrecision: the (f32, f16) marks of the pass (with
// it), and the disable_conversion(node, f16) marks that MarkPrecisionSensitiveShapeOfSubgraphs sets on the target
// shapes of the Reshapes and Broadcasts (precision sensitive inputs; its shape path stops at a ShapeOf)
void mark_converted_angles(const RopeAngles& r, bool with_pass = true) {
    if (with_pass) {
        mark_chain(r);
    }
    for (const auto& node : r.chain) {
        if (ov::is_type_any_of<v1::Reshape, ov::op::util::BroadcastBase>(node) &&
            !ov::is_type<v3::ShapeOf>(node->get_input_node_ptr(1))) {
            ov::disable_conversion(node->get_input_node_shared_ptr(1), ov::element::f16);
        }
    }
}

// The reference marks of MarkSugraphsToKeepInMixedPrecision for 1 / Maximum(1 - cos, eps): MarkDivWithEps marks the
// Divide, and the upward propagation the Maximum, the Subtract and their Constants, then Cos and the table Concat, and
// through a Multiply angle operation (an elementwise operation) the angles and their frequency Constant. The
// propagation stops at a MatMul, a Transpose and the Convert of the positions.
void mark_sensitive_consumer(const RopeAngles& r, const std::shared_ptr<ov::Node>& inverse) {
    std::vector<std::shared_ptr<ov::Node>> nodes{inverse};
    while (!nodes.empty()) {
        const auto node = nodes.back();
        nodes.pop_back();
        if (node == r.cos) {
            continue;
        }
        ov::disable_conversion(node, ov::element::f16);
        for (const auto& input : node->input_values()) {
            nodes.push_back(input.get_node_shared_ptr());
        }
    }
    const auto& table = r.chain.back();
    keep_sensitive({r.cos, table});
    if (const auto angles = ov::as_type_ptr<v1::Multiply>(table->get_input_node_shared_ptr(0))) {
        keep_sensitive({angles, angles->get_input_node_shared_ptr(1)});
    }
}

// The rotation of make_rotation after [DisableFP16CompForRopeAngles,] ConvertPrecision(f32 -> f16) and
// EliminateConvert: the rotation of q is in f16; with the pass, the angles and Sin/Cos stay in f32 and the rotation
// reads them through f32 -> f16 Converts, without it they are in f16. With sensitive_consumer (with the pass), Cos also
// feeds 1 / Maximum(1 - cos, eps), kept in f32: it reads the f32 cos.
std::shared_ptr<ov::Model> make_converted_rotation(AngleForm form, bool sensitive_consumer, bool with_pass = true) {
    const auto r = make_angles(form,
                               true,
                               ov::PartialShape{1, -1},
                               with_pass ? AnglesPrecision::KeptInF32 : AnglesPrecision::ConvertedToF16);
    mark_converted_angles(r, with_pass);
    const auto in_f16 = [with_pass](const std::shared_ptr<ov::Node>& node) {
        return with_pass ? converted_to_f16(node)->output(0) : node->output(0);
    };
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(r.q, in_f16(r.cos)),
                                             std::make_shared<v1::Multiply>(r.q, in_f16(r.sin)));
    ov::Output<ov::Node> output = rotated;
    if (sensitive_consumer) {
        const auto inverse = make_inverse_one_minus(r.cos);
        mark_sensitive_consumer(r, inverse);
        output = std::make_shared<v0::MatMul>(rotated, converted_to_f16(inverse), false, true);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{r.position_ids, r.q});
}

// make_converted_rotation with the sensitive consumer, in a Loop body: ConvertPrecision marks a body twice (in the run
// on the parent model and in the run on the body), and in the second run the downward propagation of the marks that
// the upward propagation from the sensitive consumer left on Cos and the table keeps Sin and the rotation of q in f32,
// as without DisableFP16CompForRopeAngles. The rotation reads q through f16 -> f32 Converts, and the MatMul reads it
// through an f32 -> f16 Convert.
std::shared_ptr<ov::Model> make_converted_rotation_kept_in_f32(AngleForm form) {
    const auto r = make_angles(form, true, ov::PartialShape{1, -1}, AnglesPrecision::KeptInF32);
    mark_converted_angles(r);
    auto rotated_cos = std::make_shared<v1::Multiply>(converted_to_f32(r.q, true), r.cos);
    auto rotated_sin = std::make_shared<v1::Multiply>(converted_to_f32(r.q, true), r.sin);
    auto rotated = std::make_shared<v1::Add>(rotated_cos, rotated_sin);
    const auto inverse = make_inverse_one_minus(r.cos);
    mark_sensitive_consumer(r, inverse);
    keep_sensitive({r.sin, rotated_cos, rotated_sin, rotated});
    auto output = std::make_shared<v0::MatMul>(converted_to_f16(rotated), converted_to_f16(inverse), false, true);
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{r.position_ids, r.q});
}

// make_rotation, scaled by the precision sensitive consumer of Cos when requested; kept: with the marks of the pass
std::shared_ptr<ov::Model> make_rotation_model(AngleForm form, bool sensitive_consumer, bool kept = false) {
    const auto r = make_angles(form, true, ov::PartialShape{1, -1});
    if (kept) {
        mark_chain(r);
    }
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
void register_conversion(ov::pass::Manager& manager, bool with_pass) {
    if (with_pass) {
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    }
    manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                      type_to_fuse_map{},
                                                      true);
    manager.register_pass<ov::pass::EliminateConvert>();
}

class RopeAnglesConvertPrecisionTest : public RopeAnglesMarksTest {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        register_conversion(manager, true);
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
// RoPEShareCosSin (run by RoPEFusion after ConvertPrecision in the CPU plugin) makes it; the first layer is kept in f32
// from the positions Convert and the frequencies to Sin/Cos, and MarkPrecisionSensitiveShapeOfSubgraphs marks the
// target shape of the Broadcasts.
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
            auto cos_angles = std::make_shared<v0::Cos>(table);
            auto sin_angles = std::make_shared<v0::Sin>(table);
            ov::Output<ov::Node> cos_table = cos_angles, sin_table = sin_angles;
            if (converted) {
                keep_all({positions, ones, freq, matmul, transpose, table, cos_angles, sin_angles});
                ov::disable_conversion(target_shape, ov::element::f16);
                cos_table = converted_to_f16(cos_angles);
                sin_table = converted_to_f16(sin_angles);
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
class DisableFP16CompForRopeAnglesCosSinSharingTest : public RopeAnglesMarksTest {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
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
// kept: with the marks of the pass
std::shared_ptr<ov::Model> getFourierHeadModel(bool kept = false) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 8});
    auto residual =
        std::make_shared<v1::Add>(x, std::make_shared<v0::MatMul>(x, filled_constant(ov::element::f32, {8, 8}, 0.1f)));
    auto mvn =
        std::make_shared<ov::op::v6::MVN>(residual, i64_constant({-1}), true, 1e-5f, ov::op::MVNEpsMode::INSIDE_SQRT);
    auto norm =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(mvn, filled_constant(ov::element::f32, {8}, 1.0f)),
                                  filled_constant(ov::element::f32, {8}, 0.0f));
    auto angles = std::make_shared<v0::MatMul>(norm, filled_constant(ov::element::f32, {8, 4}, 3.0f));
    auto sin = std::make_shared<v0::Sin>(angles);
    auto cos = std::make_shared<v0::Cos>(angles);
    if (kept) {
        keep_all({angles, sin, cos});
    }
    auto features = std::make_shared<v0::Concat>(ov::OutputVector{sin, cos}, -1);
    auto next = std::make_shared<v1::Add>(
        residual,
        std::make_shared<v0::MatMul>(features, filled_constant(ov::element::f32, {8, 8}, 0.1f)));
    return std::make_shared<ov::Model>(ov::OutputVector{next}, ov::ParameterVector{x});
}

// After ConvertPrecision: the residual stream and the LayerNorm in f16; with the pass, the angle MatMul, its weights
// and Sin/Cos in f32 (with the (f32, f16) marks, as the Convert of the LayerNorm in front of the MatMul), in f16
// without it
std::shared_ptr<ov::Model> getFourierHeadModelRef(bool with_pass = true) {
    const auto angle_type = with_pass ? ov::element::f32 : ov::element::f16;
    auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8});
    auto residual =
        std::make_shared<v1::Add>(x, std::make_shared<v0::MatMul>(x, filled_constant(ov::element::f16, {8, 8}, 0.1f)));
    auto mvn =
        std::make_shared<ov::op::v6::MVN>(residual, i64_constant({-1}), true, 1e-5f, ov::op::MVNEpsMode::INSIDE_SQRT);
    auto norm =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(mvn, filled_constant(ov::element::f16, {8}, 1.0f)),
                                  filled_constant(ov::element::f16, {8}, 0.0f));
    auto angles = std::make_shared<v0::MatMul>(with_pass ? converted_to_f32(norm, false)->output(0) : norm->output(0),
                                               filled_constant(angle_type, {8, 4}, 3.0f));
    auto sin = std::make_shared<v0::Sin>(angles);
    auto cos = std::make_shared<v0::Cos>(angles);
    ov::OutputVector features_inputs{sin, cos};
    if (with_pass) {
        keep_all({angles, sin, cos});
        features_inputs = {converted_to_f16(sin), converted_to_f16(cos)};
    }
    auto features = std::make_shared<v0::Concat>(features_inputs, -1);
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
std::shared_ptr<ov::Model> getSharedRangeInputModel(bool kept = false) {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, half_dim});
    auto first = make_first(make_float_range(length));
    auto angles =
        std::make_shared<v1::Multiply>(length, v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq()));
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (kept) {
        keep_all({angles, cos, sin});
    }
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{first, projected}, ov::ParameterVector{length, q});
}

// The rotation of q kept in f32 by MarkSugraphsToKeepInMixedPrecision (with the disable_conversion(node, f16) marks),
// as AlignMixedFP32FP16Types and ConvertPrecision leave it: q * cos + q * sin, reading the f16 q through f16 -> f32
// Converts. Returns the rotation, in f32.
std::shared_ptr<ov::Node> make_rotation_kept_in_f32(const std::shared_ptr<v0::Parameter>& q,
                                                    const std::shared_ptr<ov::Node>& cos,
                                                    const std::shared_ptr<ov::Node>& sin) {
    auto rotated_cos = std::make_shared<v1::Multiply>(converted_to_f32(q, true), cos);
    auto rotated_sin = std::make_shared<v1::Multiply>(converted_to_f32(q, true), sin);
    auto rotated = std::make_shared<v1::Add>(rotated_cos, rotated_sin);
    keep_sensitive({rotated_cos, rotated_sin, rotated});
    return rotated;
}

// The reference marks of MarkFloatingPointRange for a float Range: the Range and its inputs
void mark_float_range(const std::shared_ptr<ov::Node>& range) {
    keep_sensitive({range});
    for (const auto& input : range->input_values()) {
        keep_sensitive({input.get_node_shared_ptr()});
    }
}

// After ConvertPrecision: MarkFloatingPointRange marks the length as an input of the Range, and its downward
// propagation keeps the angles and the rotation in f32 (and the upward one the frequencies); q, the Gather and the
// MatMul are converted to f16. The pass adds its marks to the angles and Sin/Cos.
std::shared_ptr<ov::Model> getSharedRangeInputModelRef(bool with_pass = true) {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, half_dim});
    auto range = make_float_range(length);
    mark_float_range(range);
    auto first = make_first(converted_to_f16(range));
    auto frequencies = v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq());
    auto angles = std::make_shared<v1::Multiply>(length, frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (with_pass) {
        keep_all({angles, cos, sin});
    }
    keep_sensitive({angles, frequencies, cos, sin});
    auto rotated = make_rotation_kept_in_f32(q, cos, sin);
    auto projected = std::make_shared<v0::MatMul>(converted_to_f16(rotated),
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
std::shared_ptr<ov::Model> getRangeFrequenciesModel(bool kept = false) {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1});
    auto positions = std::make_shared<ov::op::v1::ReduceMean>(x, i64_constant({1}), true);
    auto range = make_float_range(length);
    auto frequencies = std::make_shared<v0::Unsqueeze>(range, i64_constant({0}));
    auto angles = std::make_shared<v1::Multiply>(positions, frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (kept) {
        keep_all({range, frequencies, angles, cos, sin});
    }
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    auto transposed = std::make_shared<v1::Transpose>(rotated, i64_constant({1, 0}));
    return std::make_shared<ov::Model>(ov::OutputVector{transposed}, ov::ParameterVector{length, x, q});
}

// After ConvertPrecision: the Range keeps the angles and the rotation in f32, and the upward propagation of its marks
// the ReduceMean too; x, q and the Transpose are converted to f16. The pass keeps the angles and Sin/Cos in f32 with
// the frequency producers (the Unsqueeze and the Range).
std::shared_ptr<ov::Model> getRangeFrequenciesModelRef(bool with_pass = true) {
    auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto x = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 4});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1});
    auto positions = std::make_shared<ov::op::v1::ReduceMean>(converted_to_f32(x, true), i64_constant({1}), true);
    auto range = make_float_range(length);
    auto frequencies = std::make_shared<v0::Unsqueeze>(range, i64_constant({0}));
    auto angles = std::make_shared<v1::Multiply>(positions, frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (with_pass) {
        keep_all({range, frequencies, angles, cos, sin});
    }
    mark_float_range(range);
    keep_sensitive({frequencies, angles, cos, sin, positions});
    auto rotated = make_rotation_kept_in_f32(q, cos, sin);
    auto transposed = std::make_shared<v1::Transpose>(converted_to_f16(rotated), i64_constant({1, 0}));
    return std::make_shared<ov::Model>(ov::OutputVector{transposed}, ov::ParameterVector{length, x, q});
}

// A float Range A gives, through a Squeeze, an integer length (Convert to i32) used both as the stop of a float Range B
// and, converted to f32, as the positions of the angles: length * inv_freq -> Sin, Cos -> q * cos + q * sin. Range B
// and the rotation are read by ops that ConvertPrecision converts (a Gather, a MatMul).
std::shared_ptr<ov::Model> getChainedRangesModel(bool kept = false) {
    auto stop = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, half_dim});
    auto length =
        std::make_shared<v0::Convert>(std::make_shared<v0::Squeeze>(make_float_range(stop), i64_constant({0})),
                                      ov::element::i32);
    auto first = make_first(make_float_range(length));
    auto positions = std::make_shared<v0::Convert>(length, ov::element::f32);
    auto angles =
        std::make_shared<v1::Multiply>(positions,
                                       v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq()));
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (kept) {
        keep_all({positions, angles, cos, sin});
    }
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{first, projected}, ov::ParameterVector{stop, q});
}

// After ConvertPrecision: the Ranges, the length, the angles and the rotation in f32; q, the Gather and the MatMul in
// f16. MarkFloatingPointRange marks the Ranges with their inputs, and the Squeeze and both Converts on the range path;
// the pass keeps the positions Convert, the angles and Sin/Cos.
std::shared_ptr<ov::Model> getChainedRangesModelRef(bool with_pass = true) {
    auto stop = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{2, half_dim});
    auto first_range = make_float_range(stop);
    auto squeeze = std::make_shared<v0::Squeeze>(first_range, i64_constant({0}));
    auto length = std::make_shared<v0::Convert>(squeeze, ov::element::i32);
    auto second_range = make_float_range(length);
    auto first = make_first(converted_to_f16(second_range));
    auto positions = std::make_shared<v0::Convert>(length, ov::element::f32);
    auto frequencies = v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq());
    auto angles = std::make_shared<v1::Multiply>(positions, frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (with_pass) {
        keep_all({positions, angles, cos, sin});
    }
    mark_float_range(first_range);
    mark_float_range(second_range);
    keep_sensitive({squeeze, positions, angles, frequencies, cos, sin});
    auto rotated = make_rotation_kept_in_f32(q, cos, sin);
    auto projected = std::make_shared<v0::MatMul>(converted_to_f16(rotated),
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

namespace {

// The first value of a 1D tensor, a scalar
std::shared_ptr<ov::Node> make_first_scalar(const ov::Output<ov::Node>& data) {
    return std::make_shared<ov::op::v8::Gather>(data,
                                                v0::Constant::create(ov::element::i64, {}, {0}),
                                                v0::Constant::create(ov::element::i64, {}, {0}));
}

// Integer positions times the frequencies -> Sin, Cos -> q * cos + q * sin; the positions Convert, the angles and
// Sin/Cos are appended to kept
std::shared_ptr<ov::Model> make_rotation_of_frequencies(const ov::Output<ov::Node>& frequencies,
                                                        ov::ParameterVector parameters,
                                                        ov::NodeVector& kept) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, -1});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(convert, frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    kept.insert(kept.end(), {convert, angles, cos, sin});
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    parameters.insert(parameters.end(), {position_ids, q});
    return std::make_shared<ov::Model>(ov::OutputVector{rotated}, parameters);
}

}  // namespace

// Frequencies from nested float Ranges, each reading the first value of the previous one as its step and, plus 2, as
// its stop: R_k = Range(1, R_{k-1}[0] + 2, R_{k-1}[0]). The chain is kept with every Range, Gather and Add. The DAG is
// linear; a walk per Range input would visit the first Range 2^(levels - 1) times.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksRangesSharingInputsOnce) {
    const auto getModel = [](bool reference) {
        constexpr size_t levels = 40;
        auto step = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
        ov::NodeVector kept;
        const auto make_range = [&kept](const ov::Output<ov::Node>& value) {
            auto stop = std::make_shared<v1::Add>(value, v0::Constant::create(ov::element::f32, {}, {2.0f}));
            auto range = std::make_shared<v4::Range>(v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                     stop,
                                                     value,
                                                     ov::element::f32);
            kept.insert(kept.end(), {stop, range});
            return range;
        };
        std::shared_ptr<ov::Node> frequencies = make_range(step);
        for (size_t level = 1; level < levels; ++level) {
            auto first = make_first_scalar(frequencies);
            kept.push_back(first);
            frequencies = make_range(first);
        }
        const auto model = make_rotation_of_frequencies(frequencies, {step}, kept);
        if (reference) {
            keep_all(kept);
        }
        return model;
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// The stop of the frequency Range reads an earlier float Range through a Gather, which the step reads too through an
// operation that the walk does not follow (ReduceSum(Exp)): the earlier Range is kept through the stop, the step is
// not.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksRangeInputSharedWithUnfollowedSibling) {
    const auto getModel = [](bool reference) {
        auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
        auto earlier = make_float_range(length);
        auto first = make_first_scalar(earlier);
        auto stop = std::make_shared<v1::Add>(first, v0::Constant::create(ov::element::f32, {}, {2.0f}));
        auto step = std::make_shared<v1::ReduceSum>(std::make_shared<v0::Exp>(earlier), i64_constant({0}));
        auto frequencies = std::make_shared<v4::Range>(v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                       stop,
                                                       step,
                                                       ov::element::f32);
        ov::NodeVector kept{earlier, first, stop, frequencies};
        const auto model = make_rotation_of_frequencies(frequencies, {length}, kept);
        if (reference) {
            keep_all(kept);
        }
        return model;
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Float positions doubled, tripled and concatenated at each level: table_k = Concat(table_{k-1} * 2, table_{k-1} * 3),
// then angles = table * 0.5 -> Sin, Cos. Every Concat input leads to angles, so the whole DAG is one table, walked from
// the Sin/Cos: every level is kept with its Constants, and the positions, a model input, are not marked. A table walk
// that revisits the shared inputs would walk the first level 2^levels times.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksTableConcatsSharingInputsOnce) {
    const auto getModel = [](bool reference) {
        constexpr size_t levels = 30;
        auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
        ov::NodeVector kept;
        std::shared_ptr<ov::Node> table = positions;
        for (size_t level = 0; level < levels; ++level) {
            auto doubled = std::make_shared<v1::Multiply>(table, v0::Constant::create(ov::element::f32, {}, {2.0f}));
            auto tripled = std::make_shared<v1::Multiply>(table, v0::Constant::create(ov::element::f32, {}, {3.0f}));
            table = std::make_shared<v0::Concat>(ov::OutputVector{doubled, tripled}, 0);
            kept.insert(kept.end(), {doubled, tripled, table});
        }
        auto angles = std::make_shared<v1::Multiply>(table, v0::Constant::create(ov::element::f32, {}, {0.5f}));
        auto sin = std::make_shared<v0::Sin>(angles);
        auto cos = std::make_shared<v0::Cos>(angles);
        if (reference) {
            keep_all(kept);
            keep_all({angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Angles of integer positions read by a Sin alone and, through a Concat with angles of float positions, by another Sin
// alone. The first Sin reads integer positions only, so it is a RoPE table: it is kept with its angle MatMul and the
// positions Convert. The second Sin, without a Cos, reaches float positions through the Concat: an activation, so its
// Concat and float angles are not marked. The angles of integer positions are kept although the skipped table reaches
// them too. The graph is built twice, with the outputs in either order, so that either Sin comes first in topological
// order.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksAcceptedTableSharingSkippedTable) {
    const auto getModel = [](bool reference) {
        ov::ParameterVector parameters;
        ov::OutputVector outputs;
        for (bool skipped_first : {true, false}) {
            auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{half_dim, -1});
            auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{half_dim, half_dim});
            auto convert = std::make_shared<v0::Convert>(position_ids, ov::element::f32);
            auto integer_angles = std::make_shared<v0::MatMul>(x, convert);
            auto float_angles = std::make_shared<v0::MatMul>(x, x);
            auto concat = std::make_shared<v0::Concat>(ov::OutputVector{integer_angles, float_angles}, -1);
            auto skipped = std::make_shared<v0::Sin>(concat);
            auto accepted = std::make_shared<v0::Sin>(integer_angles);
            if (reference) {
                keep_all({convert, integer_angles, accepted});
            }
            // the cone of the later output comes first in topological order
            if (skipped_first) {
                outputs.insert(outputs.end(), {accepted, skipped});
            } else {
                outputs.insert(outputs.end(), {skipped, accepted});
            }
            parameters.insert(parameters.end(), {position_ids, x});
        }
        return std::make_shared<ov::Model>(outputs, parameters);
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Angles of float positions read by a Sin and a Cos, a RoPE table kept in f32, and, through a Concat with angles of
// integer positions, by another Sin alone. That Sin, without a Cos, reaches float positions (the shared angles), an
// activation: its Concat, the angles of integer positions and their Convert are not marked, although the Concat also
// reads integer positions. The graph is built twice, with the outputs in either order, so that either table comes first
// in topological order.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsSinOnlyWithFloatAngleSharedWithAcceptedChain) {
    const auto getModel = [](bool reference) {
        ov::ParameterVector parameters;
        ov::OutputVector outputs;
        for (bool accepted_first : {true, false}) {
            auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{half_dim, -1});
            auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{half_dim, half_dim});
            auto convert = std::make_shared<v0::Convert>(position_ids, ov::element::f32);
            auto integer_angles = std::make_shared<v0::MatMul>(x, convert);
            auto float_angles = std::make_shared<v0::MatMul>(x, x);
            auto sin = std::make_shared<v0::Sin>(float_angles);
            auto cos = std::make_shared<v0::Cos>(float_angles);
            auto accepted = std::make_shared<v1::Add>(sin, cos);
            auto concat = std::make_shared<v0::Concat>(ov::OutputVector{integer_angles, float_angles}, -1);
            auto skipped = std::make_shared<v0::Sin>(concat);
            if (reference) {
                keep_all({float_angles, sin, cos});
            }
            // the cone of the later output comes first in topological order
            if (accepted_first) {
                outputs.insert(outputs.end(), {skipped, accepted});
            } else {
                outputs.insert(outputs.end(), {accepted, skipped});
            }
            parameters.insert(parameters.end(), {position_ids, x});
        }
        return std::make_shared<ov::Model>(outputs, parameters);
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

// LTX-Video angles in an IR compressed to f16 (the ovc default): the frequencies and the offset are f16 Constants
// read through decompression Converts to f32. A decompressed Constant is a constant, so the Add is a constant offset of
// the angles: the angles are kept with the Constants and their decompression Converts (the marks are listed one by one,
// not through keep).
TEST_F(DisableFP16CompForRopeAnglesTest, MarksCompressedConstantOffset) {
    const auto getModel = [](bool reference) {
        auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto compressed_freq = v0::Constant::create(ov::element::f16, ov::Shape{1, 1, half_dim}, inv_freq());
        auto freq = std::make_shared<v0::Convert>(compressed_freq, ov::element::f32);
        auto multiply = std::make_shared<v1::Multiply>(positions, freq);
        auto compressed_offset = v0::Constant::create(ov::element::f16, {}, {-1.0f});
        auto offset = std::make_shared<v0::Convert>(compressed_offset, ov::element::f32);
        auto angles = std::make_shared<v1::Add>(multiply, offset);
        auto sin = std::make_shared<v0::Sin>(angles);
        auto cos = std::make_shared<v0::Cos>(angles);
        if (reference) {
            for (const auto& node :
                 ov::NodeVector{compressed_freq, freq, multiply, compressed_offset, offset, angles, sin, cos}) {
                ov::disable_conversion(node, ov::element::f32, ov::element::f16);
            }
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

// The operations that move or replicate the float positions without computing on them (e.g. timesteps[:, None],
// ids[..., a:b], ids.chunk(2), ids.repeat(...))
enum class PositionsMove { StridedSlice, Slice, Split, VariadicSplit, Tile };

constexpr const char* positions_move_names[] = {"StridedSlice", "Slice", "Split", "VariadicSplit", "Tile"};

// One row of the positions [2, L] (the second for Split, both rows for Tile)
ov::Output<ov::Node> move_positions(PositionsMove move, const ov::Output<ov::Node>& positions) {
    const auto axis = v0::Constant::create(ov::element::i64, {}, {0});
    switch (move) {
    case PositionsMove::StridedSlice:
        return std::make_shared<v1::StridedSlice>(positions,
                                                  i64_constant({0, 0}),
                                                  i64_constant({1, 0}),
                                                  i64_constant({1, 1}),
                                                  std::vector<int64_t>{0, 1},
                                                  std::vector<int64_t>{0, 1})
            ->output(0);
    case PositionsMove::Slice:
        return std::make_shared<ov::op::v8::Slice>(positions,
                                                   i64_constant({0}),
                                                   i64_constant({1}),
                                                   i64_constant({1}),
                                                   i64_constant({0}))
            ->output(0);
    case PositionsMove::Split:
        return std::make_shared<v1::Split>(positions, axis, 2)->output(1);
    case PositionsMove::VariadicSplit:
        return std::make_shared<v1::VariadicSplit>(positions, axis, i64_constant({1, 1}))->output(0);
    case PositionsMove::Tile:
        return std::make_shared<v0::Tile>(positions, i64_constant({1, 1}))->output(0);
    }
    OPENVINO_THROW("Unknown positions move");
}

// Float positions [2, L] -> moved -> Unsqueeze -> * inv_freq -> Sin, Cos -> q * cos + q * sin. The moved positions are
// producers of the angles, kept with them; the positions, a model input, are not marked. with_other_consumer: the moved
// positions also feed a Multiply with a model input, which is not marked.
std::shared_ptr<ov::Model> make_moved_positions_model(PositionsMove move, bool with_other_consumer, bool reference) {
    auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, half_dim});
    const auto moved = move_positions(move, positions);
    auto unsqueeze = std::make_shared<v0::Unsqueeze>(moved, i64_constant({-1}));
    auto angles =
        std::make_shared<v1::Multiply>(unsqueeze,
                                       v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
    auto sin = std::make_shared<v0::Sin>(angles);
    auto cos = std::make_shared<v0::Cos>(angles);
    if (reference) {
        keep_all({moved.get_node_shared_ptr(), unsqueeze, angles, sin, cos});
    }
    ov::OutputVector outputs{
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin))};
    ov::ParameterVector parameters{positions, q};
    if (with_other_consumer) {
        auto activations = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1});
        outputs.push_back(std::make_shared<v1::Multiply>(moved, activations));
        parameters.push_back(activations);
    }
    return std::make_shared<ov::Model>(outputs, parameters);
}

class DisableFP16CompForRopeAnglesMovedPositionsTest : public DisableFP16CompForRopeAnglesTest,
                                                       public testing::WithParamInterface<PositionsMove> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<PositionsMove>& info) {
        return positions_move_names[static_cast<int>(info.param)];
    }
};

}  // namespace

// Float positions sliced, split or tiled in front of the angles: these operations copy positions, so the moved
// positions are kept in f32 with the angles (in f16, a timestep of 1000 is up to 0.25 off).
TEST_P(DisableFP16CompForRopeAnglesMovedPositionsTest, MarksMovedFloatPositions) {
    model = make_moved_positions_model(GetParam(), false, false);
    model_ref = make_moved_positions_model(GetParam(), false, true);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesMovedPositionsTest,
                         testing::Values(PositionsMove::StridedSlice,
                                         PositionsMove::Slice,
                                         PositionsMove::Split,
                                         PositionsMove::VariadicSplit,
                                         PositionsMove::Tile),
                         DisableFP16CompForRopeAnglesMovedPositionsTest::getTestCaseName);

// The moved positions also feed another operation: they are kept in f32, and the other consumer is not marked.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksMovedPositionsWithOtherConsumer) {
    model = make_moved_positions_model(PositionsMove::Slice, true, false);
    model_ref = make_moved_positions_model(PositionsMove::Slice, true, true);
}

// torch.outer(positions[1:], inv_freq): the outer MatMul is the angle operation, kept with the Unsqueezes of both of
// its inputs, the frequencies and the sliced float positions.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksMovedPositionsOfOuterMatMul) {
    const auto getModel = [](bool reference) {
        auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, half_dim});
        auto sliced = std::make_shared<v1::StridedSlice>(positions,
                                                         i64_constant({1}),
                                                         i64_constant({0}),
                                                         i64_constant({1}),
                                                         std::vector<int64_t>{0},
                                                         std::vector<int64_t>{1});
        auto column = std::make_shared<v0::Unsqueeze>(sliced, i64_constant({-1}));
        auto row =
            std::make_shared<v0::Unsqueeze>(v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq()),
                                            i64_constant({0}));
        auto angles = std::make_shared<v0::MatMul>(column, row);
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({sliced, column, row, angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Integer positions sliced after their Convert to f32 (position_ids.float()[:, -16:]): the Slice is not a shape
// operation, so the positions count as float, and the Convert and the Slice are kept as their producers (in f16,
// positions above 2048 are rounded to a multiple of 2 or more).
TEST_F(DisableFP16CompForRopeAnglesTest, MarksIntegerPositionsSlicedAfterConvert) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2 * half_dim});
        auto convert = std::make_shared<v0::Convert>(position_ids, ov::element::f32);
        auto last = std::make_shared<ov::op::v8::Slice>(convert,
                                                        i64_constant({-16}),
                                                        i64_constant({std::numeric_limits<int64_t>::max()}),
                                                        i64_constant({1}),
                                                        i64_constant({1}));
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(last, i64_constant({1}));
        auto matmul =
            std::make_shared<v0::MatMul>(v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim, 1}, inv_freq()),
                                         unsqueeze);
        auto transpose = std::make_shared<v1::Transpose>(matmul, i64_constant({0, 2, 1}));
        auto concat = std::make_shared<v0::Concat>(ov::OutputVector{transpose, transpose}, -1);
        auto cos = std::make_shared<v0::Cos>(concat);
        auto sin = std::make_shared<v0::Sin>(concat);
        if (reference) {
            keep_all({convert, last, unsqueeze, matmul, transpose, concat, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Float positions sliced from a value computed by the network (a LayerNorm): the angles are kept in f32, but the slice
// of the network value is not followed, so the StridedSlice, its Unsqueeze and the MVN are not marked.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsMovedNetworkValues) {
    const auto getModel = [](bool reference) {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 8});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto mvn =
            std::make_shared<ov::op::v6::MVN>(x, i64_constant({-1}), true, 1e-5f, ov::op::MVNEpsMode::INSIDE_SQRT);
        // mvn[..., 0]
        auto sliced = std::make_shared<v1::StridedSlice>(mvn,
                                                         i64_constant({0, 0, 0}),
                                                         i64_constant({0, 0, 1}),
                                                         i64_constant({1, 1, 1}),
                                                         std::vector<int64_t>{1, 1, 0},
                                                         std::vector<int64_t>{1, 1, 0},
                                                         std::vector<int64_t>{0, 0, 0},
                                                         std::vector<int64_t>{0, 0, 1});
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(sliced, i64_constant({-1}));
        auto angles = std::make_shared<v1::Multiply>(
            unsqueeze,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            keep_all({angles, cos, sin});
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{x, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// A slice of an embedding read by a Sin alone (an activation of float values) and by a projection: no Sin and Cos pair
// reads it, so the table of float values is skipped, and the embedding, its Gather and Slice stay unmarked.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsMovedEmbeddingWithoutAngleTable) {
    auto ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
    auto embedding = std::make_shared<ov::op::v8::Gather>(filled_constant(ov::element::f32, {1024, 64}, 0.5f),
                                                          ids,
                                                          v0::Constant::create(ov::element::i64, {}, {0}));
    auto sliced = std::make_shared<ov::op::v8::Slice>(embedding,
                                                      i64_constant({0}),
                                                      i64_constant({32}),
                                                      i64_constant({1}),
                                                      i64_constant({-1}));
    auto sin = std::make_shared<v0::Sin>(
        std::make_shared<v1::Multiply>(sliced, filled_constant(ov::element::f32, {32}, 2.0f)));
    auto projected = std::make_shared<v0::MatMul>(sliced, filled_constant(ov::element::f32, {32, 8}, 0.1f));
    model = std::make_shared<ov::Model>(ov::OutputVector{sin, projected}, ov::ParameterVector{ids});
}

// Angles already computed in f16 (an f16 Convert of the positions, f16 frequencies, f16 Sin and Cos): there are no f32
// angles to keep out of the f32 -> f16 conversion, so nothing is marked.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsF16Angles) {
    const auto r =
        make_angles(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1}, AnglesPrecision::ConvertedToF16);
    model = make_rotation(r, r.cos, r.sin);
}

// The transformation callback rejects every Sin and Cos: nothing is marked.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsSinCosRejectedByCallback) {
    manager.get_pass_config()->set_callback<ov::pass::DisableFP16CompForRopeAngles>(
        [](const std::shared_ptr<const ov::Node>&) {
            return true;
        });
    model = make_model(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1});
}

// Float positions read by a Sin and a Cos, the Sin rejected by the transformation callback: the rejected Sin is not
// marked, but it still makes the pair with the Cos, so the Cos is kept with the table it shares with the Sin.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksCosWithSinRejectedByCallback) {
    manager.get_pass_config()->set_callback<ov::pass::DisableFP16CompForRopeAngles>(
        [](const std::shared_ptr<const ov::Node>& node) {
            return ov::is_type<v0::Sin>(node);
        });
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::FloatPositions, true, ov::PartialShape{1, -1});
        if (reference) {
            keep_all(r.chain);
            keep(r.cos);
        }
        return make_rotation(r, r.cos, r.sin);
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
// propagates. So, on every graph, the pass alone adds only its marks, and ConvertPrecision gives the same model with
// and without the pass except on the nodes the pass keeps (in f32, with its marks) and the Converts that
// AlignMixedFP32FP16Types inserts at their border. Each case builds the model, with or without the marks of the pass,
// and the model after ConvertPrecision, with or without the pass, from one builder in which the pass only changes
// those nodes; the instances without the pass pin the outcome of ConvertPrecision alone.

namespace {

// A builder of a model taking whether the pass is applied (its marks, or the pass before ConvertPrecision)
using ModelBuilder = std::function<std::shared_ptr<ov::Model>(bool)>;

struct BaselineCase {
    std::string name;
    ModelBuilder build;      // the model, with the marks of the pass when true
    ModelBuilder converted;  // the model after ConvertPrecision, with the pass when true
};

void PrintTo(const BaselineCase& test_case, std::ostream* os) {
    *os << test_case.name;
}

ModelBuilder in_loop(const ModelBuilder& builder) {
    return [builder](bool with_pass) {
        return wrap_in_loop(builder(with_pass));
    };
}

ModelBuilder in_if(const ModelBuilder& builder) {
    return [builder](bool with_pass) {
        return wrap_in_if(builder(with_pass), builder(with_pass));
    };
}

// MatMulTranspose angles -> Concat -> Sin, Cos; Cos -> {rotation of q, 1 / Maximum(1 - cos, eps)}, after
// ConvertPrecision (make_rotation_model with the sensitive consumer). MarkSugraphsToKeepInMixedPrecision keeps the
// sensitive consumer, Cos and the table Concat in f32; without the pass, the Concat reads the f16 angles through
// f16 -> f32 Converts. In a body (ConvertPrecision marks it twice, see make_converted_rotation_kept_in_f32) Sin and the
// rotation of q are kept in f32 too; at top level Sin is in f16 without the pass and the rotation of q is in f16.
std::shared_ptr<ov::Model> make_converted_sensitive_consumer(bool in_body, bool with_pass) {
    const auto angle_type = with_pass ? ov::element::f32 : ov::element::f16;
    RopeAngles r;
    r.position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    r.q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 2 * half_dim});
    auto positions =
        std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(r.position_ids, i64_constant({1})), angle_type);
    auto matmul = std::make_shared<v0::MatMul>(v0::Constant::create(angle_type, ov::Shape{1, half_dim, 1}, inv_freq()),
                                               positions);
    auto transpose = std::make_shared<v1::Transpose>(matmul, i64_constant({0, 2, 1}));
    const auto table_input = [&]() {
        return with_pass ? transpose->output(0) : converted_to_f32(transpose, true)->output(0);
    };
    auto table = std::make_shared<v0::Concat>(ov::OutputVector{table_input(), table_input()}, -1);
    r.chain = {positions, matmul, transpose, table};
    r.cos = std::make_shared<v0::Cos>(table);
    r.sin = std::make_shared<v0::Sin>(with_pass || in_body ? table->output(0) : converted_to_f16(table)->output(0));
    if (with_pass) {
        mark_chain(r);
    }
    const auto inverse = make_inverse_one_minus(r.cos);
    mark_sensitive_consumer(r, inverse);
    ov::Output<ov::Node> rotated;
    if (in_body) {
        keep_sensitive({r.sin});
        rotated = converted_to_f16(make_rotation_kept_in_f32(r.q, r.cos, r.sin));
    } else {
        rotated = std::make_shared<v1::Add>(
            std::make_shared<v1::Multiply>(r.q, converted_to_f16(r.cos)),
            std::make_shared<v1::Multiply>(r.q, with_pass ? converted_to_f16(r.sin)->output(0) : r.sin->output(0)));
    }
    auto output = std::make_shared<v0::MatMul>(rotated, converted_to_f16(inverse), false, true);
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{r.position_ids, r.q});
}

// Integer positions -> angles -> Sin S, Cos; S -> {Add(S, Range(0, stop, 1)), q * S}. The Add is read by a Gather
// (converted by ConvertPrecision), so that no Convert is inserted in front of a Result.
std::shared_ptr<ov::Model> make_sin_with_range_consumer_model(bool kept) {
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
    if (kept) {
        keep_all({convert, angles, sin, cos});
    }
    auto with_range = std::make_shared<v1::Add>(sin, make_float_range(stop));
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    return std::make_shared<ov::Model>(ov::OutputVector{rotated, make_first(with_range)},
                                       ov::ParameterVector{position_ids, stop, q});
}

// make_sin_with_range_consumer_model after ConvertPrecision: MarkFloatingPointRange keeps the Range in f32, and the
// upward propagation of its marks the Add, Sin, the angles and the frequencies; without the pass, the angles read the
// f16 positions through an f16 -> f32 Convert, and Cos (not marked) is in f16 at top level. In a body (ConvertPrecision
// marks it twice) the downward propagation keeps Cos and the rotation of q in f32 too; at top level the rotation of q
// is in f16.
std::shared_ptr<ov::Model> make_converted_sin_with_range_consumer(bool in_body, bool with_pass) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    // ConvertPrecision converts the body Parameters, MarkFloatingPointRange keeps the top-level one in f32
    auto stop = std::make_shared<v0::Parameter>(in_body ? ov::element::f16 : ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, half_dim});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 with_pass ? ov::element::f32 : ov::element::f16);
    auto frequencies = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
    auto angles =
        std::make_shared<v1::Multiply>(with_pass ? convert->output(0) : converted_to_f32(convert, true)->output(0),
                                       frequencies);
    auto sin = std::make_shared<v0::Sin>(angles);
    auto range = make_float_range(stop);
    mark_float_range(range);
    auto with_range = std::make_shared<v1::Add>(sin, range);
    keep_sensitive({frequencies, angles, sin, with_range});
    auto cos =
        std::make_shared<v0::Cos>(with_pass || in_body ? angles->output(0) : converted_to_f16(angles)->output(0));
    if (with_pass) {
        keep_all({convert, angles, sin, cos});
    }
    ov::Output<ov::Node> rotated;
    if (in_body) {
        keep_sensitive({cos});
        rotated = converted_to_f16(make_rotation_kept_in_f32(q, cos, sin));
    } else {
        rotated = std::make_shared<v1::Add>(
            std::make_shared<v1::Multiply>(q, with_pass ? converted_to_f16(cos)->output(0) : cos->output(0)),
            std::make_shared<v1::Multiply>(q, converted_to_f16(sin)));
    }
    return std::make_shared<ov::Model>(ov::OutputVector{rotated, make_first(converted_to_f16(with_range))},
                                       ov::ParameterVector{position_ids, stop, q});
}

// float positions -> * inv_freq -> Sin, Cos -> q * cos + q * sin -> MatMul; kept: with the marks of the pass on the
// angles, Sin/Cos and the given producers of the positions
std::shared_ptr<ov::Model> make_rotation_of_positions(const ov::Output<ov::Node>& positions,
                                                      const ov::ParameterVector& parameters,
                                                      bool kept,
                                                      const ov::NodeVector& kept_producers = {}) {
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto angles =
        std::make_shared<v1::Multiply>(positions,
                                       v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (kept) {
        keep_all(kept_producers);
        keep_all({angles, cos, sin});
    }
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    auto all_parameters = parameters;
    all_parameters.push_back(q);
    return std::make_shared<ov::Model>(ov::OutputVector{projected}, all_parameters);
}

// make_rotation_of_positions after ConvertPrecision, for positions kept in f32 by MarkSugraphsToKeepInMixedPrecision:
// the downward propagation of the marks keeps the angles, Sin/Cos and the rotation of q in f32 (and the upward one the
// frequencies); q and the MatMul are converted to f16. The pass adds its marks to the angles, Sin/Cos and the given
// producers of the positions.
std::shared_ptr<ov::Model> make_converted_rotation_of_positions(const ov::Output<ov::Node>& positions,
                                                                const ov::ParameterVector& parameters,
                                                                bool with_pass,
                                                                const ov::NodeVector& kept_producers = {}) {
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, half_dim});
    auto frequencies = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq());
    auto angles = std::make_shared<v1::Multiply>(positions, frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    keep_sensitive({frequencies, angles, cos, sin});
    if (with_pass) {
        keep_all(kept_producers);
        keep_all({angles, cos, sin});
    }
    auto projected = std::make_shared<v0::MatMul>(converted_to_f16(make_rotation_kept_in_f32(q, cos, sin)),
                                                  filled_constant(ov::element::f16, {half_dim, half_dim}, 0.5f));
    auto all_parameters = parameters;
    all_parameters.push_back(q);
    return std::make_shared<ov::Model>(ov::OutputVector{projected}, all_parameters);
}

// Downward propagation from MarkDivWithEps: positions p / (s + 1e-9). With converted, after ConvertPrecision.
std::shared_ptr<ov::Model> make_div_with_eps_positions_model(bool with_pass, bool converted = false) {
    const auto input_type = converted ? ov::element::f16 : ov::element::f32;
    auto p = std::make_shared<v0::Parameter>(input_type, ov::PartialShape{1, -1, 1});
    auto s = std::make_shared<v0::Parameter>(input_type, ov::PartialShape{1, -1, 1});
    const auto in_f32 = [converted](const std::shared_ptr<ov::Node>& node) {
        return converted ? converted_to_f32(node, true)->output(0) : node->output(0);
    };
    auto eps = v0::Constant::create(ov::element::f32, {}, {1e-9f});
    auto shifted = std::make_shared<v1::Add>(in_f32(s), eps);
    auto positions = std::make_shared<v1::Divide>(in_f32(p), shifted);
    if (!converted) {
        return make_rotation_of_positions(positions, {p, s}, with_pass, {shifted, positions});
    }
    keep_sensitive({eps, shifted, positions});
    return make_converted_rotation_of_positions(positions, {p, s}, with_pass, {shifted, positions});
}

// Downward propagation from MarkExpInReduceOpPath: positions ReduceSum(Exp(x)). With converted, after
// ConvertPrecision.
std::shared_ptr<ov::Model> make_exp_in_reduce_positions_model(bool with_pass, bool converted = false) {
    auto x =
        std::make_shared<v0::Parameter>(converted ? ov::element::f16 : ov::element::f32, ov::PartialShape{1, -1, 4});
    auto exp = std::make_shared<v0::Exp>(converted ? converted_to_f32(x, true)->output(0) : x->output(0));
    auto positions = std::make_shared<v1::ReduceSum>(exp, i64_constant({-1}), true);
    if (!converted) {
        return make_rotation_of_positions(positions, {x}, with_pass);
    }
    keep_sensitive({exp, positions});
    return make_converted_rotation_of_positions(positions, {x}, with_pass);
}

// Downward propagation from the RandomUniform marking: random positions. With converted, after ConvertPrecision.
std::shared_ptr<ov::Model> make_random_uniform_positions_model(bool with_pass, bool converted = false) {
    auto shape = i64_constant({1, 16, 1});
    auto min = v0::Constant::create(ov::element::f32, {}, {0.0f});
    auto max = v0::Constant::create(ov::element::f32, {}, {1.0f});
    auto positions = std::make_shared<ov::op::v8::RandomUniform>(shape, min, max, ov::element::f32);
    if (!converted) {
        return make_rotation_of_positions(positions, {}, with_pass);
    }
    keep_sensitive({shape, min, max, positions});
    return make_converted_rotation_of_positions(positions, {}, with_pass);
}

// Downward propagation from marks set before ConvertPrecision (the dequantization of compressed frequencies marked as
// by KeepDequantizationPrecision): integer positions * ((Convert(u8) - zero point) * scale)
std::shared_ptr<ov::Model> make_premarked_dequantization_model(bool kept) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto weights = std::make_shared<v0::Convert>(
        v0::Constant::create(ov::element::u8, ov::Shape{1, 1, half_dim}, std::vector<uint8_t>{1, 2, 3, 4}),
        ov::element::f32);
    auto zero_point =
        std::make_shared<v0::Convert>(v0::Constant::create(ov::element::u8, ov::Shape{}, {1}), ov::element::f32);
    auto shifted = std::make_shared<v1::Subtract>(weights, zero_point);
    auto frequencies = std::make_shared<v1::Multiply>(shifted, v0::Constant::create(ov::element::f32, {}, {0.01f}));
    keep_sensitive({weights, zero_point, shifted, frequencies});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(convert, frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    if (kept) {
        // the u8 weights are not floating-point Constants
        keep_all({weights, zero_point, shifted, frequencies, convert, angles, cos, sin});
    }
    auto rotated =
        std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f32, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{projected}, ov::ParameterVector{position_ids, q});
}

// make_premarked_dequantization_model after ConvertPrecision: the dequantization is folded into an f32 Constant
// (without marks), the downward propagation of its marks keeps the angles, Sin/Cos and the rotation of q in f32;
// without the pass, the angles read the f16 positions through an f16 -> f32 Convert
std::shared_ptr<ov::Model> make_converted_premarked_dequantization(bool with_pass) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, half_dim});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 with_pass ? ov::element::f32 : ov::element::f16);
    auto frequencies = v0::Constant::create(ov::element::f32,
                                            ov::Shape{1, 1, half_dim},
                                            std::vector<float>{0.0f, 0.01f, 0.02f, 0.03f});
    auto angles =
        std::make_shared<v1::Multiply>(with_pass ? convert->output(0) : converted_to_f32(convert, true)->output(0),
                                       frequencies);
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    keep_sensitive({angles, cos, sin});
    if (with_pass) {
        keep_all({convert, cos, sin});
        // not keep(): the folded Constant has no mark
        ov::disable_conversion(angles, ov::element::f32, ov::element::f16);
    }
    auto projected = std::make_shared<v0::MatMul>(converted_to_f16(make_rotation_kept_in_f32(q, cos, sin)),
                                                  filled_constant(ov::element::f16, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{projected}, ov::ParameterVector{position_ids, q});
}

// A FakeQuantize on float Range positions: FakeQuantize(Unsqueeze(Range(0, stop, 1))) * inv_freq -> Sin, Cos
std::shared_ptr<ov::Model> make_fake_quantized_range_positions_model(bool kept) {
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
    return make_rotation_of_positions(positions, {stop}, kept);
}

// make_fake_quantized_range_positions_model after ConvertPrecision: MarkFloatingPointRange keeps the Range and the
// Unsqueezes in f32, the FakeQuantize (where the propagation stops) and the rotation of q are in f16; the angles and
// Sin/Cos are in f32 with the pass (reading the FakeQuantize through an f16 -> f32 Convert), in f16 without it.
std::shared_ptr<ov::Model> make_converted_fake_quantized_range_positions(bool with_pass) {
    const auto angle_type = with_pass ? ov::element::f32 : ov::element::f16;
    auto stop = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
    auto q = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, half_dim});
    auto range = make_float_range(stop);
    auto first_unsqueeze = std::make_shared<v0::Unsqueeze>(range, i64_constant({0}));
    auto second_unsqueeze = std::make_shared<v0::Unsqueeze>(first_unsqueeze, i64_constant({-1}));
    mark_float_range(range);
    keep_sensitive({first_unsqueeze, second_unsqueeze});
    auto positions = std::make_shared<v0::FakeQuantize>(converted_to_f16(second_unsqueeze),
                                                        v0::Constant::create(ov::element::f16, {}, {0.0f}),
                                                        v0::Constant::create(ov::element::f16, {}, {255.0f}),
                                                        v0::Constant::create(ov::element::f16, {}, {0.0f}),
                                                        v0::Constant::create(ov::element::f16, {}, {255.0f}),
                                                        256);
    auto angles =
        std::make_shared<v1::Multiply>(with_pass ? converted_to_f32(positions, false)->output(0) : positions->output(0),
                                       v0::Constant::create(angle_type, ov::Shape{1, 1, half_dim}, inv_freq()));
    auto cos = std::make_shared<v0::Cos>(angles);
    auto sin = std::make_shared<v0::Sin>(angles);
    const auto in_f16 = [with_pass](const std::shared_ptr<ov::Node>& node) {
        return with_pass ? converted_to_f16(node)->output(0) : node->output(0);
    };
    if (with_pass) {
        keep_all({angles, cos, sin});
    }
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, in_f16(cos)),
                                             std::make_shared<v1::Multiply>(q, in_f16(sin)));
    auto projected =
        std::make_shared<v0::MatMul>(rotated, filled_constant(ov::element::f16, {half_dim, half_dim}, 0.5f));
    return std::make_shared<ov::Model>(ov::OutputVector{projected}, ov::ParameterVector{stop, q});
}

// A case whose model and model after ConvertPrecision come from one builder(with_pass, converted)
BaselineCase make_case(const std::string& name, std::shared_ptr<ov::Model> (*builder)(bool, bool)) {
    return {name,
            [builder](bool kept) {
                return builder(kept, false);
            },
            [builder](bool with_pass) {
                return builder(with_pass, true);
            }};
}

std::vector<BaselineCase> baseline_cases() {
    std::vector<BaselineCase> cases;
    for (const auto form : {AngleForm::MatMulTranspose,
                            AngleForm::MatMulPositionsFirst,
                            AngleForm::Multiply,
                            AngleForm::ModernBert,
                            AngleForm::Einsum,
                            AngleForm::ShapeOpChain,
                            AngleForm::FloatPositions,
                            AngleForm::LtxVideo}) {
        const std::string form_name = angle_form_names[static_cast<int>(form)];
        const ModelBuilder build = [form](bool kept) {
            return make_rotation_model(form, false, kept);
        };
        const ModelBuilder converted = [form](bool with_pass) {
            return make_converted_rotation(form, false, with_pass);
        };
        cases.push_back({form_name + "_TopLevel", build, converted});
        cases.push_back({form_name + "_Loop", in_loop(build), in_loop(converted)});
        cases.push_back({form_name + "_If", in_if(build), in_if(converted)});
        cases.push_back({form_name + "_NestedLoop", in_loop(in_loop(build)), in_loop(in_loop(converted))});
    }
    const ModelBuilder sensitive_consumer = [](bool kept) {
        return make_rotation_model(AngleForm::MatMulTranspose, true, kept);
    };
    cases.push_back({"SensitiveConsumer", sensitive_consumer, [](bool with_pass) {
                         return make_converted_sensitive_consumer(false, with_pass);
                     }});
    cases.push_back({"SensitiveConsumerInLoop", in_loop(sensitive_consumer), in_loop([](bool with_pass) {
                         return make_converted_sensitive_consumer(true, with_pass);
                     })});
    // SharedRangeInput is not wrapped in a Loop: there, ConvertPrecision fails with or without the pass (the body
    // Parameter kept in f32 by MarkFloatingPointRange gets the f16 type of the Loop input on revalidation, and its
    // f32 consumer throws). See https://github.com/openvinotoolkit/openvino/issues/40593
    cases.push_back({"SharedRangeInput", getSharedRangeInputModel, getSharedRangeInputModelRef});
    cases.push_back({"ChainedRanges", getChainedRangesModel, getChainedRangesModelRef});
    cases.push_back({"RangeFrequencies", getRangeFrequenciesModel, getRangeFrequenciesModelRef});
    cases.push_back({"SinWithRangeConsumer", make_sin_with_range_consumer_model, [](bool with_pass) {
                         return make_converted_sin_with_range_consumer(false, with_pass);
                     }});
    cases.push_back(
        {"SinWithRangeConsumerInLoop", in_loop(make_sin_with_range_consumer_model), in_loop([](bool with_pass) {
             return make_converted_sin_with_range_consumer(true, with_pass);
         })});
    cases.push_back(make_case("DivWithEpsPositions", make_div_with_eps_positions_model));
    cases.push_back(make_case("ExpInReducePositions", make_exp_in_reduce_positions_model));
    cases.push_back(make_case("RandomUniformPositions", make_random_uniform_positions_model));
    cases.push_back(
        {"PremarkedDequantization", make_premarked_dequantization_model, make_converted_premarked_dequantization});
    cases.push_back({"FakeQuantizedRangePositions",
                     make_fake_quantized_range_positions_model,
                     make_converted_fake_quantized_range_positions});
    cases.push_back({"FourierHead", getFourierHeadModel, getFourierHeadModelRef});
    return cases;
}

class DisableFP16CompForRopeAnglesBaselineTest : public RopeAnglesMarksTest,
                                                 public testing::WithParamInterface<BaselineCase> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<BaselineCase>& info) {
        return info.param.name;
    }
};

using BaselineConversionParams = std::tuple<BaselineCase, bool>;

class DisableFP16CompForRopeAnglesBaselineConversionTest
    : public RopeAnglesMarksTest,
      public testing::WithParamInterface<BaselineConversionParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<BaselineConversionParams>& info) {
        const auto& [test_case, with_pass] = info.param;
        return test_case.name + (with_pass ? "_WithPass" : "_WithoutPass");
    }

    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        register_conversion(manager, std::get<1>(GetParam()));
    }
};

}  // namespace

// The pass alone reports no change, adds no node, and adds only its (f32, f16) marks.
TEST_P(DisableFP16CompForRopeAnglesBaselineTest, AddsOnlyKeptMarks) {
    comparator.enable(FunctionsComparator::CONSUMERS_COUNT);
    manager.register_pass<ExpectNoChange<ov::pass::DisableFP16CompForRopeAngles>>();
    model = GetParam().build(false);
    model_ref = GetParam().build(true);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesBaselineTest,
                         testing::ValuesIn(baseline_cases()),
                         DisableFP16CompForRopeAnglesBaselineTest::getTestCaseName);

// ConvertPrecision gives the same marks and types with and without the pass, except on the nodes the pass keeps in
// f32 and the Converts at their border.
TEST_P(DisableFP16CompForRopeAnglesBaselineConversionTest, KeepsBaselineMarksAndTypes) {
    const auto& [test_case, with_pass] = GetParam();
    model = test_case.build(false);
    model_ref = test_case.converted(with_pass);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesBaselineConversionTest,
                         testing::Combine(testing::ValuesIn(baseline_cases()), testing::Bool()),
                         DisableFP16CompForRopeAnglesBaselineConversionTest::getTestCaseName);
