// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <cmath>
#include <map>
#include <memory>
#include <sstream>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/precision_boundary.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;

namespace {

// How the exporters build the angles from the integer positions
enum class AngleForm {
    MatMulTranspose,       // Llama / Qwen3: inv_freq[1, D/2, 1] @ positions[1, 1, L] -> Transpose
    MatMulPositionsFirst,  // torch.outer: Unsqueeze(positions.float())[1, L, 1] @ inv_freq[1, 1, D/2]
    Multiply,              // transformers main: positions[..., None].float() * inv_freq
    ModernBert,            // torch.export of ModernBERT: Broadcast -> Reshape -> MatMul -> Reshape -> Transpose
};

constexpr const char* angle_form_names[] = {"MatMulTranspose", "MatMulPositionsFirst", "Multiply", "ModernBert"};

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

// position_ids -> Unsqueeze/Convert(f32) (in either order) -> angles -> [Concat(x, x)] -> Sin, Cos
struct RopeAngles {
    std::shared_ptr<v0::Parameter> position_ids;
    std::shared_ptr<v0::Parameter> q;
    std::vector<std::shared_ptr<ov::Node>> chain;  // the nodes the pass keeps in f32, Sin and Cos excluded
    std::shared_ptr<v0::Sin> sin;
    std::shared_ptr<v0::Cos> cos;
};

RopeAngles make_angles(AngleForm form, bool with_concat, const ov::PartialShape& positions_shape) {
    RopeAngles r;
    r.position_ids = std::make_shared<v0::Parameter>(ov::element::i64, positions_shape);
    const auto unsqueeze_axis = form == AngleForm::MatMulTranspose ? 1 : -1;
    std::shared_ptr<ov::Node> convert;
    if (form == AngleForm::MatMulPositionsFirst) {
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
    for (const auto& node : r.chain) {
        ov::disable_conversion(node, ov::element::f16);
    }
    ov::disable_conversion(r.sin, ov::element::f16);
    ov::disable_conversion(r.cos, ov::element::f16);
}

// the Convert inserted by the pass between Sin/Cos and one of its consumers
std::shared_ptr<v0::Convert> boundary(const ov::Output<ov::Node>& trig) {
    auto convert = std::make_shared<v0::Convert>(trig, ov::element::f32);
    ov::mark_as_precision_boundary(convert);
    return convert;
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
    return make_rotation(r, boundary(r.cos), boundary(r.sin));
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

class DisableFP16CompForRopeAnglesTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        // the fixture checks that the reference marks are in the model; check the converse too, so that a mark the
        // reference does not expect fails the test
        EXPECT_EQ(count_marks(model), count_marks(model_ref));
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

    // number of nodes kept from f16 conversion, per op type, and of precision boundaries, the bodies of
    // If/Loop/TensorIterator included
    static std::map<std::string, size_t> count_marks(const std::shared_ptr<ov::Model>& m) {
        std::map<std::string, size_t> counts;
        for (const auto& node : m->get_ordered_ops()) {
            if (ov::is_conversion_disabled(node, ov::element::f16)) {
                counts[node->get_type_name()]++;
            }
            if (ov::is_precision_boundary(node)) {
                counts["precision boundary"]++;
            }
            if (const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
                for (const auto& body : multi_subgraph->get_functions()) {
                    for (const auto& [type, count] : count_marks(body)) {
                        counts[type] += count;
                    }
                }
            }
        }
        return counts;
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

// The angle chain is kept in f32 and bounded by a Convert after Sin/Cos, so that the rotation keeps f16.
TEST_P(DisableFP16CompForRopeAnglesParamTest, MarksAngleChainAndInsertsBoundary) {
    const auto& [form, with_concat, positions_shape] = GetParam();
    model = make_model(form, with_concat, positions_shape);
    model_ref = make_model_ref(form, with_concat, positions_shape);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesParamTest,
                         testing::Combine(testing::Values(AngleForm::MatMulTranspose,
                                                          AngleForm::MatMulPositionsFirst,
                                                          AngleForm::Multiply,
                                                          AngleForm::ModernBert),
                                          testing::Values(true, false),
                                          testing::Values(ov::PartialShape{1, 16}, ov::PartialShape{1, -1})),
                         DisableFP16CompForRopeAnglesParamTest::getTestCaseName);

// Running the pass twice gives the same model as running it once: Sin/Cos already feed the boundary Convert.
TEST_F(DisableFP16CompForRopeAnglesTest, IsIdempotent) {
    model = make_model(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1});
    manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    model_ref = make_model_ref(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1});
}

// One position Convert shared by two tables (e.g. local and global RoPE): both chains are kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, SharedPositionConvert) {
    const auto freq = [](float base) {
        return v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, base));
    };
    {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1}));
        auto convert = std::make_shared<v0::Convert>(unsqueeze, ov::element::f32);
        ov::OutputVector outputs;
        for (float base : {1.0f, 0.5f}) {
            auto multiply = std::make_shared<v1::Multiply>(convert, freq(base));
            outputs.push_back(
                std::make_shared<v1::Add>(std::make_shared<v0::Sin>(multiply), std::make_shared<v0::Cos>(multiply)));
        }
        model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{position_ids});
    }
    {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1}));
        auto convert = std::make_shared<v0::Convert>(unsqueeze, ov::element::f32);
        ov::disable_conversion(convert, ov::element::f16);
        ov::OutputVector outputs;
        for (float base : {1.0f, 0.5f}) {
            auto multiply = std::make_shared<v1::Multiply>(convert, freq(base));
            auto sin = std::make_shared<v0::Sin>(multiply);
            auto cos = std::make_shared<v0::Cos>(multiply);
            for (const auto& node : ov::NodeVector{multiply, sin, cos}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            outputs.push_back(std::make_shared<v1::Add>(boundary(sin), boundary(cos)));
        }
        model_ref = std::make_shared<ov::Model>(outputs, ov::ParameterVector{position_ids});
    }
}

// Two tables share the position Convert and one angle Multiply has another consumer: that chain is dropped, and then
// the other one, whose shared Convert would drag the dropped chain into f32. The model is left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsSharedPositionsOfRejectedChain) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    ov::OutputVector outputs;
    for (float base : {1.0f, 0.5f}) {
        auto multiply = std::make_shared<v1::Multiply>(
            convert,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, base)));
        outputs.push_back(
            std::make_shared<v1::Add>(std::make_shared<v0::Sin>(multiply), std::make_shared<v0::Cos>(multiply)));
        if (base == 0.5f) {
            outputs.push_back(
                std::make_shared<v1::Multiply>(multiply, v0::Constant::create(ov::element::f32, {}, {2.0f})));
        }
    }
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{position_ids});
}

// Sin/Cos feeding Results directly: the chain is marked, no Convert is inserted in front of a Result.
TEST_F(DisableFP16CompForRopeAnglesTest, NoBoundaryBeforeResult) {
    {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        model = std::make_shared<ov::Model>(ov::OutputVector{r.sin, r.cos}, ov::ParameterVector{r.position_ids});
    }
    {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        mark_chain(r);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{r.sin, r.cos}, ov::ParameterVector{r.position_ids});
    }
}

// A Sin/Cos consumer already kept in f32 reads the table directly.
TEST_F(DisableFP16CompForRopeAnglesTest, NoBoundaryBeforeKeptConsumer) {
    {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        auto kept = std::make_shared<v1::Multiply>(r.q, r.cos);
        ov::disable_conversion(kept, ov::element::f16);
        auto rotated = std::make_shared<v1::Add>(kept, std::make_shared<v1::Multiply>(r.q, r.sin));
        model = std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{r.position_ids, r.q});
    }
    {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        mark_chain(r);
        auto kept = std::make_shared<v1::Multiply>(r.q, r.cos);
        ov::disable_conversion(kept, ov::element::f16);
        auto rotated = std::make_shared<v1::Add>(kept, std::make_shared<v1::Multiply>(r.q, boundary(r.sin)));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{r.position_ids, r.q});
    }
}

// Float positions converted to f32: not integer positions, left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsFloatPositions) {
    auto positions = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(
        convert,
        v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    model = std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q});
}

// Only a Sin (no Cos sibling): not a RoPE table, left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsSinOnly) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(
        convert,
        v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
    auto rotated = std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles));
    model = std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
}

// The positions Convert also feeds an unrelated op: marking it would drag that op into f32, left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsPositionsWithOtherUsers) {
    const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
    auto other = std::make_shared<v1::Multiply>(r.chain.front(), v0::Constant::create(ov::element::f32, {}, {2.0f}));
    auto rotated = make_rotation(r, r.cos, r.sin)->get_results()[0]->input_value(0);
    model = std::make_shared<ov::Model>(ov::OutputVector{rotated, other}, ov::ParameterVector{r.position_ids, r.q});
}

// The angle MatMul also feeds a non-trigonometric op: left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsAngleWithOtherUsers) {
    const auto r = make_angles(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1});
    auto other = std::make_shared<v1::Multiply>(r.chain[1], v0::Constant::create(ov::element::f32, {}, {2.0f}));
    auto rotated = make_rotation(r, r.cos, r.sin)->get_results()[0]->input_value(0);
    model = std::make_shared<ov::Model>(ov::OutputVector{rotated, other}, ov::ParameterVector{r.position_ids, r.q});
}

// Concat of two different tensors is not the duplicated RoPE table: left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsConcatOfDifferentInputs) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto other = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(
        convert,
        v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
    auto concat = std::make_shared<v0::Concat>(ov::OutputVector{angles, other}, -1);
    auto add = std::make_shared<v1::Add>(std::make_shared<v0::Sin>(concat), std::make_shared<v0::Cos>(concat));
    model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{position_ids, other});
}

// The table concatenates two angle tensors built from distinct position Converts: not the duplicated RoPE table,
// left untouched (marking only the matched half would keep the other half in f16).
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsConcatOfDistinctAngles) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2 * half_dim});
    auto positions = std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1}));
    auto freq = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f));
    auto first = std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(positions, ov::element::f32), freq);
    auto second = std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(positions, ov::element::f32), freq);
    auto concat = std::make_shared<v0::Concat>(ov::OutputVector{first, second}, -1);
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(concat)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(concat)));
    model = std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
}

// Integer constant positions are folded at compile time, not a runtime table: left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsConstantPositions) {
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, half_dim});
    auto positions = v0::Constant::create(ov::element::i64, ov::Shape{1, 16, 1}, std::vector<int64_t>(16, 3));
    auto convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(
        convert,
        v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    model = std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{q});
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

// Known limitation: positions converted to f32 outside of a Loop reach its body as an f32 Parameter, so the body chain
// is not matched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsBodyWithPositionsConvertedOutside) {
    auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto angles = std::make_shared<v1::Multiply>(
        positions,
        v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    auto loop_model =
        wrap_in_loop(std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q}));
    // the integer positions are converted to f32 in the outer model, in front of the Loop
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1, 1});
    auto outer_positions = loop_model->get_parameters()[0];
    ov::replace_node(outer_positions, std::make_shared<v0::Convert>(position_ids, ov::element::f32));
    model = std::make_shared<ov::Model>(loop_model->get_results(),
                                        ov::ParameterVector{position_ids, loop_model->get_parameters()[1]});
}

// Cos feeds two consumers: each one reads it through its own boundary Convert.
TEST_F(DisableFP16CompForRopeAnglesTest, InsertsOneBoundaryPerConsumer) {
    // the reference has the boundaries and the marks
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        ov::Output<ov::Node> cos_1 = r.cos, cos_2 = r.cos, sin = r.sin;
        if (reference) {
            mark_chain(r);
            cos_1 = boundary(r.cos);
            cos_2 = boundary(r.cos);
            sin = boundary(r.sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(r.q, cos_1),
                                                 std::make_shared<v1::Multiply>(r.q, sin));
        auto scaled = std::make_shared<v1::Multiply>(cos_2, v0::Constant::create(ov::element::f32, {}, {2.0f}));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated, scaled}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// The positions Convert also feeds a ShapeOf (e.g. the dynamic shape of the angles): reading only the shape, it does
// not prevent the chain from being kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, AllowsShapeOfConsumers) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        auto shape = std::make_shared<ov::op::v3::ShapeOf>(r.chain.front());
        ov::Output<ov::Node> cos = r.cos, sin = r.sin;
        if (reference) {
            mark_chain(r);
            cos = boundary(r.cos);
            sin = boundary(r.sin);
        }
        auto rotated = make_rotation(r, cos, sin)->get_results()[0]->input_value(0);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated, shape}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// The precision boundary attribute is not copied with the runtime info (e.g. to the Converts ConvertPrecision derives
// from a boundary), so that only the boundaries inserted by the pass let the marks go up.
TEST(TransformationTests, PrecisionBoundaryIsNotCopied) {
    const auto input = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2});
    const auto boundary_node = std::make_shared<v0::Convert>(input, ov::element::f32);
    ov::mark_as_precision_boundary(boundary_node);
    const auto copy = std::make_shared<v0::Convert>(input, ov::element::f16);
    ov::copy_runtime_info(boundary_node, copy);
    EXPECT_TRUE(ov::is_precision_boundary(boundary_node));
    EXPECT_FALSE(ov::is_precision_boundary(copy));
}

// Float positions multiplied directly (e.g. Qwen-Image, handled on GPU by DisableFP16CompForDirectMultiplySinCos):
// no integer position Convert, left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsFloatInputDirectMultiply) {
    auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
    auto frequencies = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, half_dim});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto angles = std::make_shared<v1::Multiply>(positions, frequencies);
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, std::make_shared<v0::Cos>(angles)),
                                             std::make_shared<v1::Multiply>(q, std::make_shared<v0::Sin>(angles)));
    model = std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, frequencies, q});
}

namespace {

enum class FrequencySource {
    SelectOfConstants,        // Phi-3 LongRoPE: torch.where(is_long, long_factors, short_factors)
    GatherOfConstants,        // a factor table indexed at run time
    SelectOfParameter,        // one of the factors is a model input: not computed from constants
    SelectWithOtherConsumer,  // the selected factors also feed another op
    SelectThroughConvert,     // the selected factors go through a Convert that keeps the type (e.g. a Cast)
    GatherOfParameter,        // the factor table is a model input: not computed from constants
    LongProducerChain,        // the factors go through more operations than the bounded walk visits
    SharedConstant,           // a Constant of the frequencies also feeds another op: it is not marked by the pass
};

// inv_freq = 1 / (factors * base_powers), factors computed at run time from constants
std::shared_ptr<ov::Model> make_scaled_frequencies_model(FrequencySource source, bool reference) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2 * half_dim});
    ov::ParameterVector parameters{position_ids, q};
    auto long_factors = v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, std::vector<float>(half_dim, 4.0f));
    std::shared_ptr<ov::Node> short_factors =
        v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, std::vector<float>(half_dim, 1.0f));
    if (source == FrequencySource::SelectOfParameter) {
        auto parameter = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{half_dim});
        parameters.push_back(parameter);
        short_factors = parameter;
    }
    std::shared_ptr<ov::Node> factors;
    ov::NodeVector producers;
    if (source == FrequencySource::GatherOfConstants || source == FrequencySource::GatherOfParameter) {
        std::shared_ptr<ov::Node> table =
            v0::Constant::create(ov::element::f32, ov::Shape{2, half_dim}, std::vector<float>(2 * half_dim, 2.0f));
        if (source == FrequencySource::GatherOfParameter) {
            auto parameter = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, half_dim});
            parameters.push_back(parameter);
            table = parameter;
        }
        auto index = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{});
        parameters.push_back(index);
        factors = std::make_shared<ov::op::v8::Gather>(table, index, v0::Constant::create(ov::element::i64, {}, {0}));
        producers = {table, factors};
    } else {
        auto is_long = std::make_shared<v0::Parameter>(ov::element::boolean, ov::PartialShape{});
        parameters.push_back(is_long);
        factors = std::make_shared<v1::Select>(is_long, long_factors, short_factors);
        producers = {long_factors, short_factors, factors};
        if (source == FrequencySource::SelectThroughConvert) {
            factors = std::make_shared<v0::Convert>(factors, ov::element::f32);
            producers.push_back(factors);
        } else if (source == FrequencySource::LongProducerChain) {
            for (size_t i = 0; i < 100; ++i) {
                factors = std::make_shared<v1::Multiply>(factors, v0::Constant::create(ov::element::f32, {}, {1.0f}));
            }
        }
    }
    auto base_powers = v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, inv_freq());
    auto scaled = std::make_shared<v1::Multiply>(factors, base_powers);
    auto frequencies = std::make_shared<v1::Divide>(v0::Constant::create(ov::element::f32, {}, {1.0f}), scaled);
    producers.insert(producers.end(), {base_powers, scaled, frequencies->get_input_node_shared_ptr(0), frequencies});

    auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                 ov::element::f32);
    auto angles = std::make_shared<v1::Multiply>(convert, frequencies);
    auto table = std::make_shared<v0::Concat>(ov::OutputVector{angles, angles}, -1);
    auto sin = std::make_shared<v0::Sin>(table);
    auto cos = std::make_shared<v0::Cos>(table);
    ov::Output<ov::Node> sin_out = sin, cos_out = cos;
    if (reference) {
        for (const auto& node : ov::NodeVector{convert, angles, table, sin, cos}) {
            ov::disable_conversion(node, ov::element::f16);
        }
        if (source == FrequencySource::SelectOfConstants || source == FrequencySource::GatherOfConstants ||
            source == FrequencySource::SelectThroughConvert || source == FrequencySource::SharedConstant) {
            for (const auto& node : producers) {
                // the Constants are marked by MarkSugraphsToKeepInMixedPrecision, not by the pass
                if (!ov::is_type<v0::Constant>(node)) {
                    ov::disable_conversion(node, ov::element::f16);
                }
            }
        }
        sin_out = boundary(sin);
        cos_out = boundary(cos);
    }
    auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                             std::make_shared<v1::Multiply>(q, sin_out));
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
                                 "SharedConstant"};
        return sources[static_cast<int>(info.param)];
    }
};

}  // namespace

// The frequencies computed from constants through a Select or a Gather are kept in f32 with the chain, unless a
// producer other than a Constant has another consumer; otherwise only the chain is kept in f32.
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
                                         FrequencySource::SharedConstant),
                         DisableFP16CompForRopeAnglesFrequencyTest::getTestCaseName);

// The angle chains in both branches of an If are kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksAngleChainsInIfBranches) {
    const auto make_if = [](const std::shared_ptr<ov::Model>& then_body, const std::shared_ptr<ov::Model>& else_body) {
        auto if_op = std::make_shared<ov::op::v8::If>(v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true}));
        if_op->set_then_body(then_body);
        if_op->set_else_body(else_body);
        ov::ParameterVector parameters;
        for (size_t i = 0; i < then_body->get_parameters().size(); ++i) {
            const auto& then_parameter = then_body->get_parameters()[i];
            parameters.push_back(std::make_shared<v0::Parameter>(then_parameter->get_element_type(),
                                                                 then_parameter->get_partial_shape()));
            if_op->set_input(parameters.back(), then_parameter, else_body->get_parameters()[i]);
        }
        const auto output = if_op->set_output(then_body->get_results()[0], else_body->get_results()[0]);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, parameters);
    };
    model = make_if(make_model(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1}),
                    make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
    model_ref = make_if(make_model_ref(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1}),
                        make_model_ref(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
}

// A change in a body is reported, and running again changes nothing.
TEST(TransformationTests, DisableFP16CompForRopeAnglesReportsBodyChanges) {
    const auto model = wrap_in_loop(make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
    ov::pass::DisableFP16CompForRopeAngles pass;
    EXPECT_TRUE(pass.run_on_model(model));
    EXPECT_FALSE(pass.run_on_model(model));
}

// Only the insertion of boundary Converts changes the graph: marking alone (Sin/Cos feeding Results) is not reported.
TEST(TransformationTests, DisableFP16CompForRopeAnglesDoesNotReportMarksOnly) {
    const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{r.sin, r.cos}, ov::ParameterVector{r.position_ids});
    ov::pass::DisableFP16CompForRopeAngles pass;
    EXPECT_FALSE(pass.run_on_model(model));
    EXPECT_TRUE(ov::is_conversion_disabled(r.sin, ov::element::f16));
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
// outputs are converted too (the plugin keeps them, which only adds Converts at the model boundaries; ConvertPrecision
// always converts them in a body).
class DisableFP16CompForRopeAnglesConvertPrecisionTest
    : public TransformationTestsF,
      public testing::WithParamInterface<std::tuple<AngleForm, bool>> {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
        manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                          type_to_fuse_map{},
                                                          true);
        manager.register_pass<ov::pass::EliminateConvert>();
    }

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
// f16, 1 - cos is 0 for the small angles), while the rotation still reads the cos/sin in f16. In a Loop body as well:
// ConvertPrecision marks a body twice (in the run on the parent model and in the run on the body), and the marks of the
// precision sensitive consumer go up through its own boundary Convert only, not to the rotation.
TEST_P(DisableFP16CompForRopeAnglesConvertPrecisionTest, PrecisionSensitiveConsumer) {
    const auto& [form, in_loop] = GetParam();
    model = make_rotation_model(form, true);
    model_ref = make_converted_rotation(form, true);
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

// The boundary Converts, f32 -> f16 after ConvertPrecision, do not prevent RoPEShareCosSin from sharing the tables.
TEST_F(DisableFP16CompForRopeAnglesCosSinSharingTest, KeepsCosSinSharing) {
    model = getTwoLayerRopeModel();
    model_ref = getTwoLayerRopeModelRef();
}
