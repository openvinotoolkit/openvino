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
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/einsum.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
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
#include "transformations/op_conversions/convert_broadcast3.hpp"
#include "transformations/op_conversions/einsum_decomposition.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/precision_boundary.hpp"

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
        // the Unsqueeze of the float positions is marked as a producer of the angles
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

// Checks the marks both ways and the bodies of If nodes; the tests register the passes
class RopeAnglesMarksTest : public TransformationTestsF {
public:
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

class DisableFP16CompForRopeAnglesTest : public RopeAnglesMarksTest {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    }
};

// Marks only, as the CPU plugin runs the pass under bf16
class DisableFP16CompForRopeAnglesMarksOnlyTest : public RopeAnglesMarksTest {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>(false);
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
                                                          AngleForm::ModernBert,
                                                          AngleForm::Einsum,
                                                          AngleForm::ShapeOpChain,
                                                          AngleForm::FloatPositions,
                                                          AngleForm::LtxVideo),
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

// Two tables share the position Convert and one angle Multiply has another consumer: both chains are kept in f32, and
// that consumer reads the angles through a boundary Convert.
TEST_F(DisableFP16CompForRopeAnglesTest, BoundsAngleWithOtherConsumerOfSharedPositions) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto convert = std::make_shared<v0::Convert>(std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1})),
                                                     ov::element::f32);
        ov::NodeVector kept{convert};
        ov::OutputVector outputs;
        for (float base : {1.0f, 0.5f}) {
            auto multiply = std::make_shared<v1::Multiply>(
                convert,
                v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, base)));
            auto sin = std::make_shared<v0::Sin>(multiply);
            auto cos = std::make_shared<v0::Cos>(multiply);
            kept.insert(kept.end(), {multiply, sin, cos});
            if (reference) {
                outputs.push_back(std::make_shared<v1::Add>(boundary(sin), boundary(cos)));
            } else {
                outputs.push_back(std::make_shared<v1::Add>(sin, cos));
            }
            if (base == 0.5f) {
                ov::Output<ov::Node> angles = reference ? boundary(multiply) : multiply->output(0);
                outputs.push_back(
                    std::make_shared<v1::Multiply>(angles, v0::Constant::create(ov::element::f32, {}, {2.0f})));
            }
        }
        if (reference) {
            for (const auto& node : kept) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(outputs, ov::ParameterVector{position_ids});
    };
    model = getModel(false);
    model_ref = getModel(true);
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

// A Sin/Cos consumer that the downward propagation of the marks does not reach (a MatMul) reads the table directly.
TEST_F(DisableFP16CompForRopeAnglesTest, NoBoundaryBeforeUnpropagatedConsumer) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        ov::Output<ov::Node> cos = r.cos, sin = r.sin;
        if (reference) {
            mark_chain(r);
            cos = boundary(r.cos);
            sin = boundary(r.sin);
        }
        auto rotated = make_rotation(r, cos, sin)->get_results()[0]->input_value(0);
        auto projected =
            std::make_shared<v0::MatMul>(r.cos,
                                         v0::Constant::create(ov::element::f32,
                                                              ov::Shape{2 * half_dim, 2 * half_dim},
                                                              std::vector<float>(4 * half_dim * half_dim, 0.5f)));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated, projected},
                                           ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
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

// Float positions converted from f16 to f32: the angles are kept in f32 with the Convert, a producer of the positions.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksFloatPositionsConvertedFromF16) {
    const auto getModel = [](bool reference) {
        auto positions = std::make_shared<v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto angles = std::make_shared<v1::Multiply>(
            convert,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        ov::Output<ov::Node> cos_out = cos, sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{convert, angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            cos_out = boundary(cos);
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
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
        auto angles = std::make_shared<v1::Multiply>(
            convert,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
        auto sin = std::make_shared<v0::Sin>(angles);
        ov::Output<ov::Node> sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{convert, angles, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Multiply>(q, sin_out);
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
        ov::Output<ov::Node> sin = r.sin;
        if (reference) {
            mark_chain(r);
            sin = boundary(r.sin);
        }
        auto rotated = std::make_shared<v1::Multiply>(r.q, sin);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Only a Sin of float values, as in the Snake activation x + sin(a * x)^2 / a: an activation, left untouched.
TEST_F(DisableFP16CompForRopeAnglesTest, SkipsSinOnlyWithFloatPositions) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
    auto alpha = v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f));
    auto sin = std::make_shared<v0::Sin>(std::make_shared<v1::Multiply>(x, alpha));
    auto snake =
        std::make_shared<v1::Add>(x, std::make_shared<v1::Divide>(std::make_shared<v1::Multiply>(sin, sin), alpha));
    model = std::make_shared<ov::Model>(ov::OutputVector{snake}, ov::ParameterVector{x});
}

// The positions Convert also feeds an unrelated op: the chain is kept in f32, and that op reads the positions through a
// boundary Convert, so that the marks are not propagated down to it.
TEST_F(DisableFP16CompForRopeAnglesTest, BoundsPositionsWithOtherUsers) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        ov::Output<ov::Node> positions = r.chain.front(), cos = r.cos, sin = r.sin;
        if (reference) {
            mark_chain(r);
            positions = boundary(r.chain.front());
            cos = boundary(r.cos);
            sin = boundary(r.sin);
        }
        auto other = std::make_shared<v1::Multiply>(positions, v0::Constant::create(ov::element::f32, {}, {2.0f}));
        auto rotated = make_rotation(r, cos, sin)->get_results()[0]->input_value(0);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated, other}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// The angle MatMul also feeds a non-trigonometric op: that op reads the angles through a boundary Convert.
TEST_F(DisableFP16CompForRopeAnglesTest, BoundsAngleWithOtherUsers) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::MatMulTranspose, true, ov::PartialShape{1, -1});
        ov::Output<ov::Node> angles = r.chain[1], cos = r.cos, sin = r.sin;
        if (reference) {
            mark_chain(r);
            angles = boundary(r.chain[1]);
            cos = boundary(r.cos);
            sin = boundary(r.sin);
        }
        auto other = std::make_shared<v1::Multiply>(angles, v0::Constant::create(ov::element::f32, {}, {2.0f}));
        auto rotated = make_rotation(r, cos, sin)->get_results()[0]->input_value(0);
        return std::make_shared<ov::Model>(ov::OutputVector{rotated, other}, ov::ParameterVector{r.position_ids, r.q});
    };
    model = getModel(false);
    model_ref = getModel(true);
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

// The table concatenates two angle tensors built from distinct position Converts: each input of the Concat is followed,
// and both halves are kept in f32.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksConcatOfDistinctAngles) {
    const auto getModel = [](bool reference) {
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2 * half_dim});
        auto positions = std::make_shared<v0::Unsqueeze>(position_ids, i64_constant({-1}));
        auto freq =
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f));
        auto first_convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto second_convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto first = std::make_shared<v1::Multiply>(first_convert, freq);
        auto second = std::make_shared<v1::Multiply>(second_convert, freq);
        auto concat = std::make_shared<v0::Concat>(ov::OutputVector{first, second}, -1);
        auto cos = std::make_shared<v0::Cos>(concat);
        auto sin = std::make_shared<v0::Sin>(concat);
        ov::Output<ov::Node> cos_out = cos, sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{first_convert, second_convert, first, second, concat, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            cos_out = boundary(cos);
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Integer constant positions (an IR that is not constant folded): kept in f32, so that ConvertPrecision folds the
// table in f32 rather than in f16.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksConstantPositions) {
    const auto getModel = [](bool reference) {
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, half_dim});
        auto positions = v0::Constant::create(ov::element::i64, ov::Shape{1, 16, 1}, std::vector<int64_t>(16, 3));
        auto convert = std::make_shared<v0::Convert>(positions, ov::element::f32);
        auto angles = std::make_shared<v1::Multiply>(
            convert,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        ov::Output<ov::Node> cos_out = cos, sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{convert, angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            cos_out = boundary(cos);
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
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
// to 4 rad at these positions), and converts it to f16 in front of the f16 rotation.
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

// Positions converted to f32 outside of a Loop reach its body as an f32 Parameter: the body chain is kept in f32 as
// float positions.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksBodyWithPositionsConvertedOutside) {
    const auto getModel = [](bool reference) {
        auto positions = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto angles = std::make_shared<v1::Multiply>(
            positions,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, std::vector<float>(half_dim, 0.5f)));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        ov::Output<ov::Node> cos_out = cos, sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            cos_out = boundary(cos);
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
        auto loop_model =
            wrap_in_loop(std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q}));
        // the integer positions are converted to f32 in the outer model, in front of the Loop
        auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1, 1});
        auto outer_positions = loop_model->get_parameters()[0];
        ov::replace_node(outer_positions, std::make_shared<v0::Convert>(position_ids, ov::element::f32));
        return std::make_shared<ov::Model>(loop_model->get_results(),
                                           ov::ParameterVector{position_ids, loop_model->get_parameters()[1]});
    };
    model = getModel(false);
    model_ref = getModel(true);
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
        ov::Output<ov::Node> cos_out = cos, sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            cos_out = boundary(cos);
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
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
    SelectWithOtherConsumer,      // the selected factors also feed another op, which reads them through a boundary
    SelectThroughConvert,         // the selected factors go through a Convert that keeps the type (e.g. a Cast)
    GatherOfParameter,            // the factor table is a model input, which is not marked
    LongProducerChain,            // the factors go through a long chain of operations
    SharedConstant,               // a Constant of the frequencies also feeds another op: it is not marked by the pass
    SelectOfCompressedConstants,  // the factors are f16 Constants decompressed to f32 (ovc default compression)
};

// inv_freq = 1 / (factors * base_powers), factors computed at run time from constants
std::shared_ptr<ov::Model> make_scaled_frequencies_model(FrequencySource source, bool reference) {
    auto position_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2 * half_dim});
    ov::ParameterVector parameters{position_ids, q};
    // the decompression Converts are left to the upward propagation of the marks, as the Constants
    const auto factor_constant = [&](float value) -> std::shared_ptr<ov::Node> {
        if (source == FrequencySource::SelectOfCompressedConstants) {
            return std::make_shared<v0::Convert>(
                v0::Constant::create(ov::element::f16, ov::Shape{half_dim}, std::vector<float>(half_dim, value)),
                ov::element::f32);
        }
        return v0::Constant::create(ov::element::f32, ov::Shape{half_dim}, std::vector<float>(half_dim, value));
    };
    auto long_factors = factor_constant(4.0f);
    std::shared_ptr<ov::Node> short_factors = factor_constant(1.0f);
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
        producers = {factors};
        if (source != FrequencySource::SelectOfCompressedConstants) {
            producers.insert(producers.end(), {long_factors, short_factors});
        }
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
        for (const auto& node : producers) {
            // the Constants are marked by MarkSugraphsToKeepInMixedPrecision and the model inputs are not converted
            if (!ov::is_type_any_of<v0::Constant, v0::Parameter>(node)) {
                ov::disable_conversion(node, ov::element::f16);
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
        ov::Output<ov::Node> selected = reference ? boundary(factors) : factors->output(0);
        outputs.push_back(std::make_shared<v1::Multiply>(selected, v0::Constant::create(ov::element::f32, {}, {2.0f})));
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
// in f32 with the chain; another consumer of a producer reads it through a boundary Convert.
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

// A change in a body is reported, and running again changes nothing (the return values are checked on a clone).
TEST_F(DisableFP16CompForRopeAnglesTest, ReportsBodyChanges) {
    model = wrap_in_loop(make_model(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
    model_ref = wrap_in_loop(make_model_ref(AngleForm::Multiply, true, ov::PartialShape{1, -1}));
    const auto clone = model->clone();
    ov::pass::DisableFP16CompForRopeAngles pass;
    EXPECT_TRUE(pass.run_on_model(clone));
    EXPECT_FALSE(pass.run_on_model(clone));
}

// Only the insertion of Converts changes the graph: marking alone (Sin/Cos feeding Results) is not reported (the
// return value is checked on a clone).
TEST_F(DisableFP16CompForRopeAnglesTest, DoesNotReportMarksOnly) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::Multiply, true, ov::PartialShape{1, -1});
        if (reference) {
            mark_chain(r);
        }
        return std::make_shared<ov::Model>(ov::OutputVector{r.sin, r.cos}, ov::ParameterVector{r.position_ids});
    };
    model = getModel(false);
    model_ref = getModel(true);
    EXPECT_FALSE(ov::pass::DisableFP16CompForRopeAngles().run_on_model(model->clone()));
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

// The f32 -> f16 Converts that AlignMixedFP32FP16Types inserts after Sin/Cos (the boundary Converts become no-op
// Converts and are removed) do not prevent RoPEShareCosSin from sharing the tables.
TEST_F(DisableFP16CompForRopeAnglesCosSinSharingTest, KeepsCosSinSharing) {
    model = getTwoLayerRopeModel();
    model_ref = getTwoLayerRopeModelRef();
}

namespace {

std::shared_ptr<ov::Node> filled_constant(const ov::element::Type& type, const ov::Shape& shape, float value) {
    return v0::Constant::create(type, shape, std::vector<float>(ov::shape_size(shape), value));
}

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
// in f32, and the LayerNorm reaches the angle MatMul through an unmarked Convert, so that ConvertPrecision does not
// propagate the marks up to the residual stream: the residual Adds and the LayerNorm stay in f16, and the stop and the
// boundaries are removed as no-op Converts.
TEST_F(RopeAnglesConvertPrecisionTest, StopsMarksAtNetworkProducers) {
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
// downward propagation of that mark keeps the rotation of q in f32 as without the pass, which a boundary would stop.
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

}  // namespace

// Float positions computed by an op that the pass does not walk (a ReduceMean), with frequencies computed from a float
// Range: the upward propagation of the marks of MarkFloatingPointRange keeps the positions in f32 as without the pass,
// so no stop Convert is inserted in front of them.
TEST_F(RopeAnglesConvertPrecisionTest, KeepsPositionsOfRangeFrequencies) {
    model = getRangeFrequenciesModel();
    model_ref = getRangeFrequenciesModelRef();
}

// Float positions computed by an op that the upward propagation of the marks does not go up to (a CumSum): no stop
// Convert is inserted in front of it.
TEST_F(DisableFP16CompForRopeAnglesTest, NoStopBeforeUnpropagatedProducer) {
    const auto getModel = [](bool reference) {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, half_dim});
        auto positions = std::make_shared<ov::op::v0::CumSum>(x, v0::Constant::create(ov::element::i64, {}, {1}));
        auto angles = std::make_shared<v1::Multiply>(
            positions,
            v0::Constant::create(ov::element::f32, ov::Shape{1, 1, half_dim}, inv_freq()));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        ov::Output<ov::Node> cos_out = cos, sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            cos_out = boundary(cos);
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{x, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// MatMul(MVN(x), B) -> Sin, Cos with float positions: the MVN reaches the angle MatMul through one unmarked Convert,
// also when the pass runs twice.
TEST_F(DisableFP16CompForRopeAnglesTest, InsertsStopBeforeNetworkProducerOnce) {
    manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>();
    const auto getModel = [](bool reference) {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 8});
        auto mvn =
            std::make_shared<ov::op::v6::MVN>(x, i64_constant({-1}), true, 1e-5f, ov::op::MVNEpsMode::INSIDE_SQRT);
        ov::Output<ov::Node> features = mvn;
        if (reference) {
            features = std::make_shared<v0::Convert>(mvn, ov::element::f32);
        }
        auto angles = std::make_shared<v0::MatMul>(
            features,
            v0::Constant::create(ov::element::f32, ov::Shape{8, half_dim}, std::vector<float>(8 * half_dim, 3.0f)));
        auto sin = std::make_shared<v0::Sin>(angles);
        auto cos = std::make_shared<v0::Cos>(angles);
        ov::Output<ov::Node> sin_out = sin, cos_out = cos;
        if (reference) {
            for (const auto& node : ov::NodeVector{angles, sin, cos}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            sin_out = boundary(sin);
            cos_out = boundary(cos);
        }
        auto output = std::make_shared<v1::Add>(sin_out, cos_out);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{x});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// A network producer already marked before the pass (kept in f32 anyway) gets no stop.
TEST_F(DisableFP16CompForRopeAnglesTest, NoStopBeforeMarkedProducer) {
    const auto getModel = [](bool reference) {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 8});
        auto mvn =
            std::make_shared<ov::op::v6::MVN>(x, i64_constant({-1}), true, 1e-5f, ov::op::MVNEpsMode::INSIDE_SQRT);
        ov::disable_conversion(mvn, ov::element::f16);
        auto angles = std::make_shared<v0::MatMul>(
            mvn,
            v0::Constant::create(ov::element::f32, ov::Shape{8, half_dim}, std::vector<float>(8 * half_dim, 3.0f)));
        auto sin = std::make_shared<v0::Sin>(angles);
        auto cos = std::make_shared<v0::Cos>(angles);
        ov::Output<ov::Node> sin_out = sin, cos_out = cos;
        if (reference) {
            for (const auto& node : ov::NodeVector{angles, sin, cos}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            sin_out = boundary(sin);
            cos_out = boundary(cos);
        }
        auto output = std::make_shared<v1::Add>(sin_out, cos_out);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{x});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Positions from a float Range reaching Sin/Cos through operations the marks are propagated down through (as
// torch.arange(dtype=float) * inv_freq): the chain is marked, but MarkFloatingPointRange keeps it in f32 down to the
// rotation of q, so no boundary is inserted after the nodes it reaches.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksFloatRangeChainWithoutBoundaries) {
    const auto getModel = [](bool reference) {
        auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, half_dim});
        auto positions = std::make_shared<v4::Range>(v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                     length,
                                                     v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                     ov::element::f32);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(positions, i64_constant({-1}));
        auto angles =
            std::make_shared<v1::Multiply>(unsqueeze,
                                           v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim}, inv_freq()));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            for (const auto& node : ov::NodeVector{unsqueeze, angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{length, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// A float Range reaching the angles through a ReduceMean, which the downward propagation of the marks goes through: no
// stop in front of the ReduceMean and no boundary after the angles.
TEST_F(DisableFP16CompForRopeAnglesTest, FollowsFloatRangeThroughReduce) {
    const auto getModel = [](bool reference) {
        auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, half_dim});
        auto range = std::make_shared<v4::Range>(v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                 length,
                                                 v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                 ov::element::f32);
        auto columns = std::make_shared<v1::Reshape>(range, i64_constant({-1, 1}), false);
        auto positions = std::make_shared<ov::op::v1::ReduceMean>(columns, i64_constant({1}), true);
        auto angles =
            std::make_shared<v1::Multiply>(positions,
                                           v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim}, inv_freq()));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        if (reference) {
            for (const auto& node : ov::NodeVector{angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{length, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Integer positions with frequencies computed from a float Range (1 / 10000^(arange(0, D, 2, dtype=float) / D)): the
// chain is marked with the frequency producers; the Range reaches Sin/Cos, so they get no boundary.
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
            for (const auto& node : ov::NodeVector{scaled, powers, freq, convert, angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        auto rotated =
            std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos), std::make_shared<v1::Multiply>(q, sin));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{position_ids, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// A float Range behind a MatMul (torch.outer(arange(dtype=float), inv_freq)): MarkFloatingPointRange does not propagate
// through the MatMul, so the pass keeps the chain; the Range is a leaf kept by MarkFloatingPointRange.
TEST_F(DisableFP16CompForRopeAnglesTest, MarksMatMulOfFloatRange) {
    const auto getModel = [](bool reference) {
        auto length = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{});
        auto q = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, half_dim});
        auto positions = std::make_shared<v4::Range>(v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                     length,
                                                     v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                     ov::element::f32);
        auto unsqueeze = std::make_shared<v0::Unsqueeze>(positions, i64_constant({-1}));
        auto angles =
            std::make_shared<v0::MatMul>(unsqueeze,
                                         v0::Constant::create(ov::element::f32, ov::Shape{1, half_dim}, inv_freq()));
        auto cos = std::make_shared<v0::Cos>(angles);
        auto sin = std::make_shared<v0::Sin>(angles);
        ov::Output<ov::Node> cos_out = cos, sin_out = sin;
        if (reference) {
            for (const auto& node : ov::NodeVector{unsqueeze, angles, cos, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            cos_out = boundary(cos);
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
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
        auto projected = std::make_shared<v0::MatMul>(
            centered,
            v0::Constant::create(ov::element::f32, ov::Shape{2, half_dim}, std::vector<float>(2 * half_dim, 7.0f)));
        auto angles =
            std::make_shared<v1::Multiply>(v0::Constant::create(ov::element::f32, {}, {6.2831855f}), projected);
        auto sin = std::make_shared<v0::Sin>(angles);
        auto cos = std::make_shared<v0::Cos>(angles);
        ov::Output<ov::Node> sin_out = sin, cos_out = cos;
        if (reference) {
            for (const auto& node : ov::NodeVector{doubled, centered, projected, angles, sin, cos}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            sin_out = boundary(sin);
            cos_out = boundary(cos);
        }
        auto features = std::make_shared<v0::Concat>(ov::OutputVector{sin_out, cos_out}, -1);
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
        ov::Output<ov::Node> sin_out = sin;
        if (reference) {
            for (const auto& node : r.chain) {
                ov::disable_conversion(node, ov::element::f16);
            }
            for (const auto& node : ov::NodeVector{scaled, sin}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            sin_out = boundary(sin);
        }
        auto rotated = std::make_shared<v1::Multiply>(r.q, sin_out);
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
        ov::Output<ov::Node> sin_out = sin, cos_out = cos;
        if (reference) {
            for (const auto& node : ov::NodeVector{angles, sin_input, cos_input, sin, cos}) {
                ov::disable_conversion(node, ov::element::f16);
            }
            sin_out = boundary(sin);
            cos_out = boundary(cos);
        }
        auto rotated = std::make_shared<v1::Add>(std::make_shared<v1::Multiply>(q, cos_out),
                                                 std::make_shared<v1::Multiply>(q, sin_out));
        return std::make_shared<ov::Model>(ov::OutputVector{rotated}, ov::ParameterVector{positions, q});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// Marks only (bound_marks = false, as under bf16 in the CPU plugin): the chain is marked, no Convert is inserted.
TEST_F(DisableFP16CompForRopeAnglesMarksOnlyTest, MarksOnlyWithoutBoundaries) {
    const auto getModel = [](bool reference) {
        const auto r = make_angles(AngleForm::ModernBert, true, ov::PartialShape{1, -1});
        if (reference) {
            mark_chain(r);
        }
        return make_rotation(r, r.cos, r.sin);
    };
    model = getModel(false);
    model_ref = getModel(true);
}

namespace {

// The marks only run, EinsumDecomposition and ConvertBroadcast3, then the marks only run again
class DisableFP16CompForRopeAnglesDecomposedOpsTest : public RopeAnglesMarksTest,
                                                      public testing::WithParamInterface<AngleForm> {
public:
    void SetUp() override {
        RopeAnglesMarksTest::SetUp();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>(false);
        manager.register_pass<ov::pass::EinsumDecomposition>();
        manager.register_pass<ov::pass::ConvertBroadcast3>();
        manager.register_pass<ov::pass::DisableFP16CompForRopeAngles>(false);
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

// Under bf16 the CPU plugin runs the pass (marks only) after EinsumDecomposition and ConvertBroadcast3, which replace
// marked ops without copying the marks: every operation from the positions to Sin/Cos ends up marked.
TEST_P(DisableFP16CompForRopeAnglesDecomposedOpsTest, MarksDecomposedOps) {
    model = getDecomposedOpsModel(GetParam());
    model_ref = getDecomposedOpsModelRef(GetParam());
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         DisableFP16CompForRopeAnglesDecomposedOpsTest,
                         testing::Values(AngleForm::Einsum, AngleForm::ModernBert),
                         DisableFP16CompForRopeAnglesDecomposedOpsTest::getTestCaseName);
