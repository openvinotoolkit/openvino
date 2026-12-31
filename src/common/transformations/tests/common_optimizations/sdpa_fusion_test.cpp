// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <openvino/core/model.hpp>
#include <openvino/pass/manager.hpp>
#include <transformations/common_optimizations/sdpa_fusion.hpp>
#include <transformations/utils/utils.hpp>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"

using namespace std;
using namespace testing;

using namespace ov;
using namespace ov::pass;
using namespace ov::element;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
enum class InputType : int { Q, K, V, SDPA };
enum class SinksSliceType : int { None, Slice, StridedSlice };

class SDPA {
public:
    SDPA(element::Type type, const PartialShape& q_shape, const PartialShape& k_shape, const PartialShape& v_shape)
        : m_type(type) {
        params.push_back(make_shared<op::v0::Parameter>(m_type, q_shape));
        params.push_back(make_shared<op::v0::Parameter>(m_type, k_shape));
        params.push_back(make_shared<op::v0::Parameter>(m_type, v_shape));

        nodes[InputType::Q] = params[0];
        nodes[InputType::K] = params[1];
        nodes[InputType::V] = params[2];
    }

    void set_mask(const PartialShape& new_mask_pshape) {
        with_mask = true;
        m_mask = make_shared<v0::Parameter>(m_type, new_mask_pshape);
        params.push_back(m_mask);
    }

    void set_scale(float new_scale) {
        with_scale = true;
        m_scale = new_scale;
    }

    void set_sinks(const PartialShape& sinks_shape,
                   const std::vector<size_t>& sinks_broadcast_shape,
                   SinksSliceType sinks_slice_type = SinksSliceType::None) {
        // Adjust the code for sinks if you see other values for them.
        // For now, there has been only one model with sinks: gpt-oss
        with_sinks = true;
        m_sinks_slice_type = sinks_slice_type;
        std::vector<size_t> broadcast_shape_value(sinks_broadcast_shape.begin(), sinks_broadcast_shape.end());
        auto broadcast_to_shape =
            v0::Constant::create(element::i32, Shape{sinks_broadcast_shape.size()}, broadcast_shape_value);
        auto sinks_param = make_shared<v0::Parameter>(element::f16, sinks_shape);
        m_sinks =
            make_shared<ov::op::v3::Broadcast>(sinks_param, broadcast_to_shape, ov::op::BroadcastType::BIDIRECTIONAL);
        m_sinks_rank = sinks_broadcast_shape.size();
        params.push_back(sinks_param);
    }

    void set_preprocessing_callback(const std::function<void(unordered_map<InputType, Output<Node>>&)>& cb) {
        m_preprocessing_callback = cb;
    }

    void scale_qk_inputs(float scale) {
        multiply_q(scale);
        multiply_k(scale);
    }

    void squeeze(InputType which, const vector<int64_t>& axes) {
        auto axes_const = op::v0::Constant::create(element::i64, {axes.size()}, axes);
        nodes[which] = make_shared<op::v0::Squeeze>(nodes[which], axes_const);
    }
    void unsqueeze(InputType which, const vector<int64_t>& axes) {
        auto axes_const = op::v0::Constant::create(element::i64, {axes.size()}, axes);
        nodes[which] = make_shared<op::v0::Unsqueeze>(nodes[which], axes_const);
    }
    void reshape(InputType which, const Shape& shape) {
        auto shape_const = op::v0::Constant::create(element::i64, {shape.size()}, shape);
        nodes[which] = make_shared<op::v1::Reshape>(nodes[which], shape_const, false);
    }
    void transpose(InputType which, const vector<size_t>& order) {
        auto order_const = op::v0::Constant::create(element::i64, {order.size()}, order);
        nodes[which] = make_shared<op::v1::Transpose>(nodes[which], order_const);
    }

    void reshape_q(const Shape& shape) {
        reshape(InputType::Q, shape);
    }
    void reshape_k(const Shape& shape) {
        reshape(InputType::K, shape);
    }
    void reshape_v(const Shape& shape) {
        reshape(InputType::V, shape);
    }
    void reshape_sdpa(const Shape& shape) {
        reshape(InputType::SDPA, shape);
    }

    void unsqueeze_q(const vector<int64_t>& axes) {
        unsqueeze(InputType::Q, axes);
    }
    void unsqueeze_k(const vector<int64_t>& axes) {
        unsqueeze(InputType::K, axes);
    }
    void unsqueeze_v(const vector<int64_t>& axes) {
        unsqueeze(InputType::V, axes);
    }
    void unsqueeze_sdpa(const vector<int64_t>& axes) {
        unsqueeze(InputType::SDPA, axes);
    }

    void squeeze_q(const vector<int64_t>& axes) {
        squeeze(InputType::Q, axes);
    }
    void squeeze_k(const vector<int64_t>& axes) {
        squeeze(InputType::K, axes);
    }
    void squeeze_v(const vector<int64_t>& axes) {
        squeeze(InputType::V, axes);
    }
    void squeeze_sdpa(const vector<int64_t>& axes) {
        squeeze(InputType::SDPA, axes);
    }

    void transpose_q(const vector<size_t>& order) {
        transpose(InputType::Q, order);
    }
    void transpose_sdpa(const vector<size_t>& order) {
        transpose(InputType::SDPA, order);
    }
    void transpose_k(const vector<size_t>& order) {
        transpose(InputType::K, order);
    }
    void transpose_v(const vector<size_t>& order) {
        transpose(InputType::V, order);
    }
    void multiply_input(InputType which, float scale) {
        auto scale_const = op::v0::Constant::create(m_type, ov::Shape{}, {scale});
        nodes[which] = std::make_shared<op::v1::Multiply>(nodes[which], scale_const);
    }
    void multiply_q(float scale) {
        multiply_input(InputType::Q, scale);
    }
    void multiply_k(float scale) {
        multiply_input(InputType::K, scale);
    }
    void multiply_v(float scale) {
        multiply_input(InputType::V, scale);
    }

    // Build pattern (MatMul -> scale -> mask -> Softmax -> MatMul)
    void create_pattern_sdpa(bool transpose_b = false, int softmax_axis = -1) {
        m_preprocessing_callback(nodes);

        auto attn_scores = make_shared<op::v0::MatMul>(nodes[InputType::Q], nodes[InputType::K], false, transpose_b);
        shared_ptr<Node> attn_scores_scaled = attn_scores;
        if (with_scale) {
            auto scale_const = op::v0::Constant::create(m_type, {}, {m_scale});
            attn_scores_scaled = make_shared<op::v1::Multiply>(attn_scores, scale_const);
        }
        shared_ptr<Node> attn_scores_with_mask = attn_scores_scaled;
        if (with_mask) {
            attn_scores_with_mask = make_shared<op::v1::Add>(attn_scores_scaled, m_mask);
        }
        if (with_sinks) {
            attn_scores_with_mask = make_shared<v0::Concat>(OutputVector{attn_scores_with_mask, m_sinks}, -1);
            auto reduce_max =
                make_shared<v1::ReduceMax>(attn_scores_with_mask, op::v0::Constant::create(i64, {}, {-1}), true);
            attn_scores_with_mask = make_shared<v1::Subtract>(attn_scores_with_mask, reduce_max);
        }

        std::shared_ptr<ov::Node> softmax = make_shared<op::v8::Softmax>(attn_scores_with_mask, softmax_axis);
        if (with_sinks && m_sinks_slice_type != SinksSliceType::None) {
            // Adjust the code for sinks if you see other values for them.
            // For now, there has been only one model with sinks: gpt-oss
            if (m_sinks_slice_type == SinksSliceType::Slice) {
                softmax = make_shared<op::v8::Slice>(softmax,
                                                     v0::Constant::create(element::i64, Shape{1}, {0}),
                                                     v0::Constant::create(element::i64, Shape{1}, {-1}),
                                                     v0::Constant::create(element::i64, Shape{1}, {1}),
                                                     v0::Constant::create(element::i64, Shape{1}, {m_sinks_rank - 1}));
            } else {
                std::vector<int> start(m_sinks_rank, 0);
                std::vector<int> stop(m_sinks_rank, 0);
                std::vector<int> step(m_sinks_rank, 1);
                stop[stop.size() - 1] = -1;

                std::vector<int64_t> begin_mask(m_sinks_rank, 1);
                std::vector<int64_t> end_mask(m_sinks_rank, 1);
                begin_mask[begin_mask.size() - 1] = 0;
                end_mask[end_mask.size() - 1] = 0;

                softmax =
                    make_shared<op::v1::StridedSlice>(softmax,
                                                      v0::Constant::create(element::i64, Shape{m_sinks_rank}, start),
                                                      v0::Constant::create(element::i64, Shape{m_sinks_rank}, stop),
                                                      v0::Constant::create(element::i64, Shape{m_sinks_rank}, step),
                                                      begin_mask,
                                                      end_mask);
            }
        }
        auto output = make_shared<op::v0::MatMul>(softmax, nodes[InputType::V]);

        nodes[InputType::SDPA] = output;
    }

    // fused ScaledDotProductAttention op
    void create_reference_sdpa(bool causal = false) {
        auto scale_const = op::v0::Constant::create(m_type, Shape{}, {m_scale});

        shared_ptr<Node> mask_input = m_mask;
        if (!with_mask) {
            mask_input = v0::Constant::create(m_type, {}, {0.f});
        } else {
            auto mask_input_ps = mask_input->get_output_partial_shape(0);
            auto mask_input_rank = mask_input_ps.size();
            if (mask_input_rank < 2) {
                // OpenVINO SDPA specification requires the attention mask to have rank >= 2.
                auto diff = 2 - mask_input_rank;
                std::vector<int64_t> axes(diff);
                std::iota(axes.begin(), axes.end(), 0);
                auto axes_const = v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
                auto mask_unsqueeze = std::make_shared<v0::Unsqueeze>(mask_input, axes_const);
                mask_input = mask_unsqueeze;
            } else {
                std::vector<int64_t> axes;
                // -2 because OpenVINO SDPA specification requires the attention mask to have rank >= 2.
                for (size_t i = 0; i < (mask_input_rank - 2); ++i) {
                    if (mask_input_ps[i].is_static() && mask_input_ps[i].get_length() == 1) {
                        axes.push_back(i);
                    } else {
                        break;
                    }
                }
                if (!axes.empty()) {
                    auto axes_const = v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
                    auto mask_squeeze = std::make_shared<v0::Squeeze>(mask_input, axes_const);
                    mask_input = mask_squeeze;
                }
            }
        }

        m_preprocessing_callback(nodes);

        ov::Output<ov::Node> sinks_input;
        if (with_sinks) {
            sinks_input = m_sinks->get_input_source_output(0);
        }

        auto query = nodes[InputType::Q];
        auto key = nodes[InputType::K];
        auto value = nodes[InputType::V];
        nodes[InputType::SDPA] = with_sinks ? std::make_shared<op::v13::ScaledDotProductAttention>(query,
                                                                                                   key,
                                                                                                   value,
                                                                                                   mask_input,
                                                                                                   scale_const,
                                                                                                   sinks_input,
                                                                                                   causal)
                                            : std::make_shared<op::v13::ScaledDotProductAttention>(query,
                                                                                                   key,
                                                                                                   value,
                                                                                                   mask_input,
                                                                                                   scale_const,
                                                                                                   causal);
    }

    shared_ptr<Model> build_model() {
        OutputVector outputs = {nodes.at(InputType::SDPA)};
        return make_shared<Model>(outputs, params);
    }

private:
    shared_ptr<v0::Parameter> m_mask;
    shared_ptr<ov::Node> m_sinks;
    size_t m_sinks_rank;
    ParameterVector params;
    unordered_map<InputType, Output<Node>> nodes;
    std::function<void(unordered_map<InputType, Output<Node>>&)> m_preprocessing_callback =
        [](unordered_map<InputType, Output<Node>>&) {
            return;
        };

    bool with_mask = false;
    bool with_scale = false;
    bool with_sinks = false;
    SinksSliceType m_sinks_slice_type = SinksSliceType::None;

    element::Type m_type = f32;

    float m_scale = 1.0f;
};

struct SDPAFusionParams {
    ov::PartialShape q_shape;
    ov::PartialShape k_shape;
    ov::PartialShape v_shape;
    ov::PartialShape mask_shape;
    float scale;
};

namespace {

vector<size_t> get_tranpose_order(size_t rank) {
    // 1d case is not supported
    // todo: insert exception/assert
    vector<size_t> order(rank);
    std::iota(order.begin(), order.end(), 0);
    std::swap(order[order.size() - 1], order[order.size() - 2]);
    return order;
}

}  // namespace

class SDPAFusionImplicitTranspose
    : public TransformationTestsF,
      public ::testing::WithParamInterface<std::tuple<Type, bool, bool, SDPAFusionParams>> {};

// K Shape is implicitly transposed in the pattern, so we need to transpose it back in the reference model
TEST_P(SDPAFusionImplicitTranspose, SDPAFusionTest_implicit_transpose) {
    // Parametrization
    const auto& type = std::get<0>(GetParam());
    const auto& with_mask = std::get<1>(GetParam());
    const auto& with_scale = std::get<2>(GetParam());
    const auto& param = std::get<3>(GetParam());

    // Init.
    SDPA sdpa(type, param.q_shape, param.k_shape, param.v_shape);
    SDPA sdpa_ref(type, param.q_shape, param.k_shape, param.v_shape);

    // Attention mask processing.
    if (with_mask) {
        sdpa.set_mask(param.mask_shape);
        sdpa_ref.set_mask(param.mask_shape);
    }

    // Scale processing.
    if (with_scale) {
        sdpa.set_scale(param.scale);
        sdpa_ref.set_scale(param.scale);
    }

    // SDPA model.
    {
        sdpa.create_pattern_sdpa();
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.transpose_k(get_tranpose_order(param.q_shape.size()));
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    // comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
}

SDPAFusionParams
implicit_transpose_4d(int B, int H, int S_q, int S_kv, int E, int Ev, std::vector<Dimension> mask_shape, float scale) {
    return SDPAFusionParams{{B, H, S_q, E},    // Q
                            {B, H, E, S_kv},   // K
                            {B, H, S_kv, Ev},  // V
                            mask_shape.empty() ? ov::PartialShape{} : PartialShape{mask_shape},
                            scale};
}

SDPAFusionParams
implicit_transpose_3d(int B, int S_q, int S_kv, int E, int Ev, std::vector<Dimension> mask_shape, float scale) {
    return SDPAFusionParams{{B, S_q, E},    // Q
                            {B, E, S_kv},   // K
                            {B, S_kv, Ev},  // V
                            mask_shape.empty() ? ov::PartialShape{} : PartialShape{mask_shape},
                            scale};
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPAFusionImplicitTranspose,
                         Combine(Values(f32, f16, bf16, f64),       // Types
                                 Values(true, false),               // Use attention_mask
                                 Values(true, false),               // Use scale
                                 Values(implicit_transpose_4d(1,    // B (batch)
                                                              32,   // H (heads)
                                                              5,    // S_q (query len)
                                                              3,    // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ),
                                        implicit_transpose_4d(1,               // B (batch)
                                                              32,              // H (heads)
                                                              128,             // S_q (query len)
                                                              128,             // S_kv (kv len)
                                                              64,              // E (embedding)
                                                              64,              // Ev (V embedding)
                                                              {32, 128, 128},  // mask_shape
                                                              0.125f           // scale
                                                              ),
                                        implicit_transpose_3d(1,    // B (batch)
                                                              5,    // S_q (query len)
                                                              3,    // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ))));

SDPAFusionParams
explicit_transpose_4d(int B, int H, int S_q, int S_kv, int E, int Ev, std::vector<Dimension> mask_shape, float scale) {
    return SDPAFusionParams{{B, H, S_q, E},    // Q
                            {B, H, S_kv, E},   // K
                            {B, H, S_kv, Ev},  // V
                            mask_shape.empty() ? ov::PartialShape{} : PartialShape{mask_shape},
                            scale};
}

SDPAFusionParams
explicit_transpose_3d(int B, int S_q, int S_kv, int E, int Ev, std::vector<Dimension> mask_shape, float scale) {
    return SDPAFusionParams{{B, S_q, E},    // Q
                            {B, S_kv, E},   // K
                            {B, S_kv, Ev},  // V
                            mask_shape.empty() ? ov::PartialShape{} : PartialShape{mask_shape},
                            scale};
}

class SDPAFusionTransposeInMatmul
    : public TransformationTestsF,
      public ::testing::WithParamInterface<std::tuple<Type, bool, bool, SDPAFusionParams>> {};

// Test for SDPAFusion with transpose_b = true in MatMul
TEST_P(SDPAFusionTransposeInMatmul, SDPAFusionTest_transpose_in_matmul) {
    // Parametrization
    const auto& type = std::get<0>(GetParam());
    const auto& with_mask = std::get<1>(GetParam());
    const auto& with_scale = std::get<2>(GetParam());
    const auto& param = std::get<3>(GetParam());

    // Init.
    SDPA sdpa(type, param.q_shape, param.k_shape, param.v_shape);
    SDPA sdpa_ref(type, param.q_shape, param.k_shape, param.v_shape);

    // Attention mask processing.
    if (with_mask) {
        sdpa.set_mask(param.mask_shape);
        sdpa_ref.set_mask(param.mask_shape);
    }

    // Scale processing.
    if (with_scale) {
        sdpa.set_scale(param.scale);
        sdpa_ref.set_scale(param.scale);
    }

    // SDPA model.
    {
        bool transpose_inside_matmul = true;  // transpose_b = true for matmul
        sdpa.create_pattern_sdpa(transpose_inside_matmul);
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPAFusionTransposeInMatmul,
                         Combine(Values(f32, f16, bf16, f64),       // Types
                                 Values(true, false),               // Use attention_mask
                                 Values(true, false),               // Use scale
                                 Values(explicit_transpose_4d(1,    // B (batch)
                                                              32,   // H (heads)
                                                              5,    // S_q (query len)
                                                              3,    // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ),
                                        explicit_transpose_4d(1,               // B (batch)
                                                              32,              // H (heads)
                                                              128,             // S_q (query len)
                                                              128,             // S_kv (kv len)
                                                              64,              // E (embedding)
                                                              64,              // Ev (V embedding)
                                                              {32, 128, 128},  // mask_shape
                                                              0.125f           // scale
                                                              ),
                                        explicit_transpose_4d(1,                // B (batch)
                                                              32,               // H (heads)
                                                              -1,               // S_q (query len)
                                                              -1,               // S_kv (kv len)
                                                              32,               // E (embedding)
                                                              32,               // Ev (V embedding)
                                                              {1, 32, -1, -1},  // mask_shape
                                                              0.125f            // scale
                                                              ),
                                        explicit_transpose_4d(1,               // B (batch)
                                                              32,              // H (heads)
                                                              10,              // S_q (query len)
                                                              10,              // S_kv (kv len)
                                                              32,              // E (embedding)
                                                              32,              // Ev (V embedding)
                                                              {1, 1, 10, 10},  // mask_shape
                                                              0.125f           // scale
                                                              ),
                                        explicit_transpose_4d(1,                 // B (batch)
                                                              10,                // H (heads)
                                                              1024,              // S_q (query len)
                                                              1024,              // S_kv (kv len)
                                                              64,                // E (embedding)
                                                              64,                // Ev (V embedding)
                                                              {10, 1024, 1024},  // mask_shape
                                                              0.125f             // scale
                                                              ),
                                        explicit_transpose_3d(1,    // B (batch)
                                                              5,    // S_q (query len)
                                                              3,    // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ))));

class SDPAFusionSoftmaxAxis : public TransformationTestsF,
                              public ::testing::WithParamInterface<std::tuple<Type, bool, bool, SDPAFusionParams>> {};

// Test for SDPAFusion with axis = 3 in softmax
TEST_P(SDPAFusionSoftmaxAxis, SDPAFusionTest_softmax_axis) {
    // Parametrization
    const auto& [type, with_mask, with_scale, param] = GetParam();

    // Init.
    SDPA sdpa(type, param.q_shape, param.k_shape, param.v_shape);
    SDPA sdpa_ref(type, param.q_shape, param.k_shape, param.v_shape);

    // Attention mask processing.
    if (with_mask) {
        sdpa.set_mask(param.mask_shape);
        sdpa_ref.set_mask(param.mask_shape);
    }

    // Scale processing.
    if (with_scale) {
        sdpa.set_scale(param.scale);
        sdpa_ref.set_scale(param.scale);
    }

    // SDPA model.
    {
        bool transpose_inside_matmul = true;                   // transpose_b = true for matmul
        sdpa.create_pattern_sdpa(transpose_inside_matmul, 3);  // axis = (rank size -1) (4d, so axis = 3)
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPAFusionSoftmaxAxis,
                         Combine(Values(f32, f16),                  // Types
                                 Values(true, false),               // Use attention_mask
                                 Values(true, false),               // Use scale
                                 Values(explicit_transpose_4d(1,    // B (batch)
                                                              32,   // H (heads)
                                                              5,    // S_q (query len)
                                                              3,    // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ),
                                        explicit_transpose_4d(1,               // B (batch)
                                                              32,              // H (heads)
                                                              128,             // S_q (query len)
                                                              128,             // S_kv (kv len)
                                                              64,              // E (embedding)
                                                              64,              // Ev (V embedding)
                                                              {32, 128, 128},  // mask_shape
                                                              0.125f           // scale
                                                              ),
                                        explicit_transpose_4d(1,                // B (batch)
                                                              32,               // H (heads)
                                                              -1,               // S_q (query len)
                                                              -1,               // S_kv (kv len)
                                                              32,               // E (embedding)
                                                              32,               // Ev (V embedding)
                                                              {1, 32, -1, -1},  // mask_shape
                                                              0.125f            // scale
                                                              ),
                                        explicit_transpose_4d(1,               // B (batch)
                                                              32,              // H (heads)
                                                              10,              // S_q (query len)
                                                              10,              // S_kv (kv len)
                                                              32,              // E (embedding)
                                                              32,              // Ev (V embedding)
                                                              {1, 1, 10, 10},  // mask_shape
                                                              0.125f           // scale
                                                              ),
                                        explicit_transpose_4d(1,                 // B (batch)
                                                              10,                // H (heads)
                                                              1024,              // S_q (query len)
                                                              1024,              // S_kv (kv len)
                                                              64,                // E (embedding)
                                                              64,                // Ev (V embedding)
                                                              {10, 1024, 1024},  // mask_shape
                                                              0.125f             // scale
                                                              ))));

class SDPAFusionExplicitTranspose
    : public TransformationTestsF,
      public ::testing::WithParamInterface<std::tuple<Type, bool, bool, SDPAFusionParams>> {};

// Test for SDPAFusion with explicit transpose for K node in the pattern
TEST_P(SDPAFusionExplicitTranspose, SDPAFusionTest_explicit_transpose) {
    // Parametrization
    const auto& type = std::get<0>(GetParam());
    const auto& with_mask = std::get<1>(GetParam());
    const auto& with_scale = std::get<2>(GetParam());
    const auto& param = std::get<3>(GetParam());

    // Init.
    SDPA sdpa(type, param.q_shape, param.k_shape, param.v_shape);
    SDPA sdpa_ref(type, param.q_shape, param.k_shape, param.v_shape);

    // Attention mask processing.
    if (with_mask) {
        sdpa.set_mask(param.mask_shape);
        sdpa_ref.set_mask(param.mask_shape);
    }

    // Scale processing.
    if (with_scale) {
        sdpa.set_scale(param.scale);
        sdpa_ref.set_scale(param.scale);
    }

    // SDPA model.
    {
        sdpa.transpose_k(get_tranpose_order(param.q_shape.size()));
        sdpa.create_pattern_sdpa();
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        // insert additional transpose, the transposes will be eliminated in another transformation, e.g.
        // TransposeSinking
        sdpa_ref.transpose_k(get_tranpose_order(param.q_shape.size()));
        sdpa_ref.transpose_k(get_tranpose_order(param.q_shape.size()));

        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPAFusionExplicitTranspose,
                         Combine(Values(f32, f16),                  // Types
                                 Values(true, false),               // Use attention_mask
                                 Values(true, false),               // Use scale
                                 Values(explicit_transpose_4d(1,    // B (batch)
                                                              32,   // H (heads)
                                                              5,    // S_q (query len)
                                                              3,    // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ),
                                        explicit_transpose_4d(1,               // B (batch)
                                                              32,              // H (heads)
                                                              128,             // S_q (query len)
                                                              128,             // S_kv (kv len)
                                                              64,              // E (embedding)
                                                              64,              // Ev (V embedding)
                                                              {32, 128, 128},  // mask_shape
                                                              0.125f           // scale
                                                              ),
                                        explicit_transpose_3d(1,    // B (batch)
                                                              5,    // S_q (query len)
                                                              3,    // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ),
                                        explicit_transpose_4d(-1,   // B (batch)
                                                              32,   // H (heads)
                                                              -1,   // S_q (query len)
                                                              -1,   // S_kv (kv len)
                                                              32,   // E (embedding)
                                                              32,   // Ev (V embedding)
                                                              {},   // mask_shape
                                                              1.0f  // scale
                                                              ))));

TEST_F(TransformationTestsF, SDPAFusionTest7) {
    using namespace ov;
    using namespace ov::element;

    // Init.
    const PartialShape query_shape{1, 8, -1, 32};
    const PartialShape key_shape{-1, 1, 8, 32};
    const PartialShape value_shape{1, 8, -1, 32};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);
    vector<size_t> order = {1, 2, 3, 0};

    // SDPA model.
    {
        sdpa.transpose_k(order);
        sdpa.create_pattern_sdpa();
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        // Insert additional transpose, the transposes will be eliminated in another transformation, e.g.
        // TransposeSinking
        sdpa_ref.transpose_k(order);
        sdpa_ref.transpose_k(get_tranpose_order(query_shape.size()));

        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest9) {
    // Init.
    const PartialShape query_shape{1, 10, 1024, 64};
    const PartialShape key_shape{1, 10, 1024, 64};
    const PartialShape value_shape{1, 10, 1024, 64};
    const PartialShape mask_shape{10, 1024, 1024};

    const Shape query_reshaped{10, 1024, 64};
    const Shape key_reshaped{10, 1024, 64};
    const Shape value_reshaped{10, 1024, 64};
    const Shape final_output{1, 10, 1024, 64};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // SDPA model.
    {
        sdpa.set_mask(mask_shape);
        sdpa.reshape_q(query_reshaped);
        sdpa.reshape_k(key_reshaped);
        sdpa.reshape_v(value_reshaped);
        sdpa.transpose_k({0, 2, 1});
        sdpa.set_scale(1.0f);
        sdpa.create_pattern_sdpa();
        sdpa.reshape_sdpa(final_output);

        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_mask(mask_shape);
        sdpa_ref.set_scale(1.0f);
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest10) {
    const PartialShape query_shape{1, 10, 1024, 64};
    const PartialShape key_shape{1, 10, 77, 64};
    const PartialShape value_shape{1, 10, 77, 64};

    const Shape query_reshaped{10, 1024, 64};
    const Shape key_reshaped{10, 77, 64};
    const Shape value_reshaped{10, 77, 64};
    const Shape final_output{1, 10, 1024, 64};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // SDPA model.
    {
        sdpa.reshape_q(query_reshaped);
        sdpa.reshape_k(key_reshaped);
        sdpa.reshape_v(value_reshaped);
        sdpa.set_scale(1.0f);
        sdpa.create_pattern_sdpa(/*transpose_b=*/true);
        sdpa.reshape_sdpa(final_output);

        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_scale(1.0f);
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest11) {
    // Init.
    const PartialShape query_shape{1, 10, 1024, 64};
    const PartialShape key_shape{1, 10, 77, 64};
    const PartialShape value_shape{1, 10, 77, 64};
    const PartialShape mask_shape{10, 1024, 77};

    const Shape query_reshaped{10, 1024, 64};
    const Shape key_reshaped{10, 77, 64};
    const Shape value_reshaped{10, 77, 64};
    const Shape final_output{1, 10, 1024, 64};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // SDPA model.
    {
        sdpa.set_mask(mask_shape);
        sdpa.reshape_q(query_reshaped);
        sdpa.reshape_k(key_reshaped);
        sdpa.reshape_v(value_reshaped);
        sdpa.transpose_k({0, 2, 1});
        sdpa.set_scale(1.0f);
        sdpa.create_pattern_sdpa();
        sdpa.reshape_sdpa(final_output);

        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_mask(mask_shape);
        sdpa_ref.set_scale(1.0f);
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest12) {
    // Init.
    const PartialShape query_shape{1, 1, 49, 128};
    const PartialShape key_shape{1, 128, 1, 49};
    const PartialShape value_shape{1, 1, 49, 128};

    const PartialShape mask_shape{1, 1, 49, 49};

    const Shape query_reshaped{49, 128};
    const Shape key_reshaped{128, 49};
    const Shape value_reshaped{49, 128};

    const Shape final_output{1, 1, 49, 128};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // SDPA model.
    {
        sdpa.set_mask(mask_shape);
        sdpa.set_scale(1.0f);

        sdpa.reshape_q(query_reshaped);
        sdpa.reshape_k(key_reshaped);
        sdpa.reshape_v(value_reshaped);

        sdpa.create_pattern_sdpa();
        sdpa.reshape_sdpa(final_output);

        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_mask(mask_shape);
        sdpa_ref.set_scale(1.0f);

        sdpa_ref.transpose_k({0, 2, 3, 1});
        sdpa_ref.create_reference_sdpa();

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest13) {
    const PartialShape query_shape{1, 64, 1, 64};
    const PartialShape key_shape{1, 8, 8, 3, 64};
    const PartialShape value_shape{1, 8, 8, 3, 64};

    const PartialShape mask_shape{1, 1, 1, 3};

    const Shape key_reshaped{1, 64, 3, 64};
    const Shape value_reshaped{1, 64, 3, 64};

    const Shape sinks_shape{1, 64, 1, 1};
    std::vector<size_t> sinks_broadcast_shape{1, 64, 1, 1};

    const Shape final_order{0, 2, 1, 3};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    {
        sdpa.set_mask(mask_shape);
        sdpa.set_scale(0.125f);
        sdpa.set_sinks(sinks_shape, sinks_broadcast_shape, SinksSliceType::Slice);

        sdpa.reshape_k(key_reshaped);
        sdpa.reshape_v(value_reshaped);

        sdpa.create_pattern_sdpa(true);
        sdpa.transpose_sdpa(final_order);
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    {
        sdpa_ref.set_mask(mask_shape);
        sdpa_ref.set_scale(0.125f);
        sdpa_ref.set_sinks(sinks_shape, sinks_broadcast_shape);

        sdpa_ref.reshape_k(key_reshaped);
        sdpa_ref.reshape_v(value_reshaped);

        sdpa_ref.create_reference_sdpa();
        sdpa_ref.transpose_sdpa(final_order);
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest14) {
    const PartialShape query_shape{1, 64, 1, 64};
    const PartialShape key_shape{1, 8, 8, 3, 64};
    const PartialShape value_shape{1, 8, 8, 3, 64};

    const PartialShape mask_shape{1, 1, 1, 3};

    const Shape key_reshaped{1, 64, 3, 64};
    const Shape value_reshaped{1, 64, 3, 64};

    const Shape sinks_shape{1, 64, 1, 1};
    std::vector<size_t> sinks_broadcast_shape{1, 64, 1, 1};

    const Shape final_order{0, 2, 1, 3};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    {
        sdpa.set_mask(mask_shape);
        sdpa.set_scale(0.125f);
        sdpa.set_sinks(sinks_shape, sinks_broadcast_shape, SinksSliceType::StridedSlice);

        sdpa.reshape_k(key_reshaped);
        sdpa.reshape_v(value_reshaped);

        sdpa.create_pattern_sdpa(true);
        sdpa.transpose_sdpa(final_order);
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    {
        sdpa_ref.set_mask(mask_shape);
        sdpa_ref.set_scale(0.125f);
        sdpa_ref.set_sinks(sinks_shape, sinks_broadcast_shape);

        sdpa_ref.reshape_k(key_reshaped);
        sdpa_ref.reshape_v(value_reshaped);

        sdpa_ref.create_reference_sdpa();
        sdpa_ref.transpose_sdpa(final_order);
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_Split) {
    // Init.
    const PartialShape query_shape{1, 1, 49, 128};
    const PartialShape key_shape{1, 1, 128, 49};
    const PartialShape value_shape{1, 1, 49, 128};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // Preprocessing callback.
    auto callback = [](auto& nodes) {
        auto concat = std::make_shared<v0::Concat>(OutputVector{nodes[InputType::Q], nodes[InputType::V]}, 3);
        auto axis = v0::Constant::create(i64, {}, {3});
        auto split = std::make_shared<v1::Split>(concat, axis, 2);
        nodes[InputType::Q] = split->output(0);
        nodes[InputType::V] = split->output(1);
    };

    // SDPA model.
    {
        sdpa.set_preprocessing_callback(callback);

        sdpa.create_pattern_sdpa();

        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_preprocessing_callback(callback);

        sdpa_ref.transpose_k({0, 1, 3, 2});
        sdpa_ref.create_reference_sdpa();

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_ReshapeOptimization) {
    // Init.
    const PartialShape query_shape{1, 49, 52};
    const PartialShape key_shape{1, 49, 52};
    const PartialShape value_shape{1, 49, 52};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // SDPA model.
    {
        sdpa.reshape_q({1, 49, 1, 52});
        sdpa.reshape_k({1, 49, 1, 52});
        sdpa.reshape_v({1, 49, 1, 52});

        sdpa.reshape_q({1, 1, 49, 52});
        sdpa.reshape_k({1, 1, 49, 52});
        sdpa.reshape_v({1, 1, 49, 52});

        sdpa.reshape_q({1, 49, 52});
        sdpa.reshape_k({1, 49, 52});
        sdpa.reshape_v({1, 49, 52});

        sdpa.create_pattern_sdpa(true);

        sdpa.reshape_sdpa({1, 1, 49, 52});

        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.reshape_q({1, 49, 1, 52});
        sdpa_ref.reshape_k({1, 49, 1, 52});
        sdpa_ref.reshape_v({1, 49, 1, 52});

        sdpa_ref.reshape_q({1, 1, 49, 52});
        sdpa_ref.reshape_k({1, 1, 49, 52});
        sdpa_ref.reshape_v({1, 1, 49, 52});

        sdpa_ref.create_reference_sdpa();

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_ReshapeOptimizationWithMask) {
    // Init.
    const PartialShape query_shape{2, 49, 52};
    const PartialShape key_shape{2, 49, 52};
    const PartialShape value_shape{2, 49, 52};
    const PartialShape mask_shape{-1, 1, 49, 49};
    const Shape reshape_shape_4d{1, 2, 49, 52};
    const Shape reshape_shape_3d{2, 49, 52};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // SDPA model.
    {
        sdpa.reshape_q(reshape_shape_4d);
        sdpa.reshape_k(reshape_shape_4d);
        sdpa.reshape_v(reshape_shape_4d);
        sdpa.set_mask(mask_shape);

        sdpa.create_pattern_sdpa(true);

        sdpa.reshape_sdpa(reshape_shape_4d);
        sdpa.reshape_sdpa(reshape_shape_3d);

        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.reshape_q(reshape_shape_4d);
        sdpa_ref.reshape_k(reshape_shape_4d);
        sdpa_ref.reshape_v(reshape_shape_4d);
        sdpa_ref.set_mask(mask_shape);

        sdpa_ref.create_reference_sdpa();

        sdpa_ref.reshape_sdpa(reshape_shape_4d);
        sdpa_ref.reshape_sdpa(reshape_shape_3d);

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_ReshapeOptimizationWithMaskCausal) {
    // Init.
    const PartialShape query_shape{2, 49, 52};
    const PartialShape key_shape{2, 49, 52};
    const PartialShape value_shape{2, 49, 52};
    const PartialShape mask_shape{-1, 1, 49, 49};
    const Shape reshape_shape_4d{1, 2, 49, 52};
    const Shape reshape_shape_3d{2, 49, 52};

    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);
    SDPA sdpa(f16, query_shape, key_shape, value_shape);

    // SDPA model.
    {
        sdpa.reshape_q(reshape_shape_4d);
        sdpa.reshape_k(reshape_shape_4d);
        sdpa.reshape_v(reshape_shape_4d);
        sdpa.set_mask(mask_shape);

        sdpa.create_reference_sdpa(/*causal=*/true);

        sdpa.reshape_sdpa(reshape_shape_4d);
        sdpa.reshape_sdpa(reshape_shape_3d);

        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_mask(mask_shape);

        sdpa_ref.create_reference_sdpa(/*causal=*/true);

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

class SDPASqueezeOutput : public TransformationTestsF, public ::testing::WithParamInterface<PartialShape> {};

TEST_P(SDPASqueezeOutput, SDPAFusionTest_SqueezeOutput) {
    // Parametrization
    const auto& shape = GetParam();

    SDPA sdpa(f16, shape, shape, shape);
    SDPA sdpa_ref(f16, shape, shape, shape);

    // SDPA model.
    {
        sdpa.create_pattern_sdpa(true);
        sdpa.transpose_sdpa({1, 0});
        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.unsqueeze_q({0});
        sdpa_ref.unsqueeze_k({0});
        sdpa_ref.unsqueeze_v({0});
        sdpa_ref.create_reference_sdpa();
        sdpa_ref.squeeze_sdpa({0});
        sdpa_ref.transpose_sdpa({1, 0});
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPASqueezeOutput,
                         Values(PartialShape{55, 128},   // Static 2D
                                PartialShape{-1, 128},   // Dynamic batch
                                PartialShape{55, -1},    // Dynamic embedding
                                PartialShape{-1, -1}));  // Fully dynamic

class SDPAUnsqueezeOutput : public TransformationTestsF, public ::testing::WithParamInterface<PartialShape> {};

TEST_P(SDPAUnsqueezeOutput, SDPAFusionTest_UnsqueezeOutput) {
    // Parametrization
    const auto& shape = GetParam();

    SDPA sdpa(f16, shape, shape, shape);
    SDPA sdpa_ref(f16, shape, shape, shape);

    // SDPA model.
    {
        sdpa.set_mask({1, 1, shape[1], shape[1]});
        sdpa.create_pattern_sdpa(true);
        sdpa.transpose_sdpa({0, 1, 3, 2});
        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_mask({1, 1, shape[1], shape[1]});
        sdpa_ref.create_reference_sdpa();
        sdpa_ref.unsqueeze_sdpa({0});
        sdpa_ref.transpose_sdpa({0, 1, 3, 2});
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPAUnsqueezeOutput,
                         Values(PartialShape{1, 55, 128},   // Static
                                PartialShape{1, -1, 128},   // Dynamic batch
                                PartialShape{1, 55, -1},    // Dynamic embedding
                                PartialShape{1, -1, -1}));  // Fully dynamic

TEST_F(TransformationTestsF, SDPAFusionTest_4dAttentionMaskWithBatch2) {
    // Init.
    int64_t batch = 2;
    const PartialShape query_shape{batch, 49, 52};
    const PartialShape key_shape{batch, 49, 52};
    const PartialShape value_shape{batch, 49, 52};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // Preprocessing callback.
    auto callback = [](auto& nodes) {
        int64_t axis = 0;
        auto axes_node = v0::Constant::create(ov::element::i64, ov::Shape{1}, {axis});
        nodes[InputType::Q] = std::make_shared<v0::Unsqueeze>(nodes[InputType::Q], axes_node)->output(0);

        auto axes_node1 = v0::Constant::create(ov::element::i64, ov::Shape{1}, {axis});
        nodes[InputType::K] = std::make_shared<v0::Unsqueeze>(nodes[InputType::K], axes_node1)->output(0);

        auto axes_node2 = v0::Constant::create(ov::element::i64, ov::Shape{1}, {axis});
        nodes[InputType::V] = std::make_shared<v0::Unsqueeze>(nodes[InputType::V], axes_node2)->output(0);
    };

    // SDPA model.
    {
        sdpa.set_mask({batch, 1, 1, 49});
        sdpa.create_pattern_sdpa(true);

        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_mask({batch, 1, 1, 49});
        sdpa_ref.set_preprocessing_callback(callback);
        sdpa_ref.create_reference_sdpa();

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_KScaledInput) {
    // Init.
    const PartialShape query_shape{1, 1, 4096, 512};
    const PartialShape key_shape{1, 1, 4096, 512};
    const PartialShape value_shape{1, 1, 4096, 512};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    // Preprocessing callback that scales the K input
    auto callback = [](auto& nodes) {
        auto scale_const = v0::Constant::create(f16, Shape{}, {1.f});
        nodes[InputType::K] = std::make_shared<v1::Multiply>(nodes[InputType::K], scale_const);
    };

    // SDPA model.
    {
        sdpa.set_preprocessing_callback(callback);
        sdpa.create_pattern_sdpa(true);

        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.set_scale(1.f);
        sdpa_ref.create_reference_sdpa();

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_WithConvertAfterScale) {
    using namespace ov;
    using namespace ov::element;

    const PartialShape query_shape{1, 1, 4096, 512};
    const PartialShape key_shape{1, 1, 4096, 512};
    const PartialShape value_shape{1, 1, 4096, 512};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    auto callback = [](auto& nodes) {
        auto scale_const = v0::Constant::create(f16, {1}, {0.125f});
        nodes[InputType::Q] = std::make_shared<v1::Multiply>(nodes[InputType::Q], scale_const);
        auto mul_k = std::make_shared<v1::Multiply>(nodes[InputType::K], scale_const);
        nodes[InputType::K] = std::make_shared<v0::Convert>(mul_k, f16);
    };

    sdpa.set_preprocessing_callback(callback);
    sdpa_ref.set_preprocessing_callback(callback);

    // SDPA model.
    {
        sdpa.create_pattern_sdpa(true);
        model = sdpa.build_model();

        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // SDPA reference model.
    {
        sdpa_ref.create_reference_sdpa();

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_QKInputScale) {
    const ov::PartialShape query_shape{1, 1, 8, 64};
    const ov::PartialShape key_shape{1, 1, 64, 8};
    const ov::PartialShape value_shape{1, 1, 8, 64};

    SDPA sdpa(ov::element::f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(ov::element::f16, query_shape, key_shape, value_shape);

    // SDPA model with scaled inputs
    {
        sdpa.multiply_q(0.5f);
        sdpa.multiply_k(0.5f);
        sdpa.create_pattern_sdpa();

        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    // Reference model with fused scale and scaled query input
    {
        sdpa_ref.multiply_q(0.5f);
        sdpa_ref.set_scale(0.5f);
        sdpa_ref.transpose_k(get_tranpose_order(key_shape.size()));
        sdpa_ref.create_reference_sdpa();

        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_ConvertedInputs) {
    const PartialShape query_shape{1, 1, 4096, 512};
    const PartialShape key_shape{1, 1, 4096, 512};
    const PartialShape value_shape{1, 1, 4096, 512};

    SDPA sdpa(f16, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f16, query_shape, key_shape, value_shape);

    auto callback = [](auto& nodes) {
        nodes[InputType::Q] = std::make_shared<v0::Convert>(nodes[InputType::Q], f16);
        nodes[InputType::K] = std::make_shared<v0::Convert>(nodes[InputType::K], f16);
        nodes[InputType::V] = std::make_shared<v0::Convert>(nodes[InputType::V], f16);
    };

    sdpa.set_preprocessing_callback(callback);
    sdpa_ref.set_preprocessing_callback(callback);

    {
        sdpa.create_pattern_sdpa(true);
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    {
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_DynamicMaskScores) {
    // Both the attention scores and the mask have trailing dynamic dimensions
    const PartialShape query_shape{1, 4, -1, 64};
    // K has E before S_kv so that MatMul produces [..., -1, -1]
    const PartialShape key_shape{1, 4, 64, -1};
    const PartialShape value_shape{1, 4, -1, 64};
    const PartialShape mask_shape{1, 1, -1, -1};

    SDPA sdpa(f32, query_shape, key_shape, value_shape);
    SDPA sdpa_ref(f32, query_shape, key_shape, value_shape);

    sdpa.set_mask(mask_shape);
    sdpa_ref.set_mask(mask_shape);

    {
        sdpa.create_pattern_sdpa();
        model = sdpa.build_model();
        manager.register_pass<ov::pass::SDPAFusion>();
    }

    {
        sdpa_ref.transpose_k(get_tranpose_order(query_shape.size()));
        sdpa_ref.create_reference_sdpa();
        model_ref = sdpa_ref.build_model();
    }

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

namespace {
ParameterVector make_qkv_params(const PartialShape& q_shape, const PartialShape& k_shape, const PartialShape& v_shape) {
    return {make_shared<v0::Parameter>(f32, q_shape),
            make_shared<v0::Parameter>(f32, k_shape),
            make_shared<v0::Parameter>(f32, v_shape)};
}

// Q x KT -> Softmax -> Reshape -> x V, where the Reshape changes the rank of the attention output.
shared_ptr<Node> make_attention_with_softmax_reshape(const ParameterVector& qkv,
                                                     const vector<int64_t>& softmax_target) {
    auto qk = make_shared<v0::MatMul>(qkv[0], qkv[1]);
    auto softmax = make_shared<op::v8::Softmax>(qk, -1);
    auto target = v0::Constant::create(i64, {softmax_target.size()}, softmax_target);
    auto reshape = make_shared<v1::Reshape>(softmax, target, false);
    return make_shared<v0::MatMul>(reshape, qkv[2]);
}

struct SinksAttentionParams {
    std::string name;
    Dimension q_len;
    int64_t sinks_axis;  // axis the sinks are concatenated to
    bool reduce_keep_dims;
    vector<int64_t> slice_start;
    vector<int64_t> slice_stop;
    vector<int64_t> slice_axes;
    bool strided_slice;  // StridedSlice as produced by SliceToStridedSlice instead of Slice
    bool transpose_v;
};

void PrintTo(const SinksAttentionParams& params, std::ostream* os) {
    *os << params.name;
}

constexpr int64_t sinks_heads = 2, sinks_kv_len = 12, sinks_head_size = 16, sinks_v_head_size = 32;
constexpr int64_t int64_max = std::numeric_limits<int64_t>::max();

// Q x K^T + mask -> Concat(sinks) -> Subtract(ReduceMax) -> Softmax -> Slice -> x V
shared_ptr<Model> make_sinks_attention_model(const SinksAttentionParams& p) {
    const auto v_shape = p.transpose_v ? PartialShape{1, sinks_heads, sinks_v_head_size, sinks_kv_len}
                                       : PartialShape{1, sinks_heads, sinks_kv_len, sinks_v_head_size};
    auto params = make_qkv_params({1, sinks_heads, p.q_len, sinks_head_size},
                                  {1, sinks_heads, sinks_kv_len, sinks_head_size},
                                  v_shape);
    params.push_back(make_shared<v0::Parameter>(f32, Shape{1, sinks_heads, 1, sinks_kv_len}));
    params.push_back(make_shared<v0::Parameter>(f32, Shape{1, 1, 1, 1}));
    const auto& [q, k, v, mask, sinks] = std::tie(params[0], params[1], params[2], params[3], params[4]);

    auto qk = make_shared<v0::MatMul>(q, k, false, true);
    auto masked = make_shared<v1::Add>(qk, mask);
    // scores shape with 1 on the sinks axis: Q dims before the sinks axis, then 1, then the remaining scores dims
    vector<int64_t> leading_axes(p.sinks_axis);
    std::iota(leading_axes.begin(), leading_axes.end(), 0);
    vector<int64_t> trailing_dims{1};
    if (p.sinks_axis == 2) {
        trailing_dims.push_back(sinks_kv_len);
    }
    auto leading_dims = make_shared<op::v8::Gather>(make_shared<op::v3::ShapeOf>(q),
                                                    v0::Constant::create(i64, {leading_axes.size()}, leading_axes),
                                                    v0::Constant::create(i64, {}, {0}));
    auto sinks_shape = make_shared<v0::Concat>(
        OutputVector{leading_dims, v0::Constant::create(i64, {trailing_dims.size()}, trailing_dims)},
        0);
    auto sinks_broadcast = make_shared<op::v3::Broadcast>(sinks, sinks_shape, ov::op::BroadcastType::BIDIRECTIONAL);
    auto concat = make_shared<v0::Concat>(OutputVector{masked, sinks_broadcast}, p.sinks_axis);
    auto reduce_max = make_shared<v1::ReduceMax>(concat, v0::Constant::create(i64, {}, {-1}), p.reduce_keep_dims);
    auto softmax = make_shared<op::v8::Softmax>(make_shared<v1::Subtract>(concat, reduce_max), -1);
    shared_ptr<Node> slice;
    if (p.strided_slice) {
        const size_t rank = 4;
        vector<int64_t> begin(rank, 0), end(rank, 0), begin_mask(rank, 1), end_mask(rank, 1);
        for (size_t i = 0; i < p.slice_axes.size(); ++i) {
            const auto axis = static_cast<size_t>(p.slice_axes[i]);
            begin[axis] = p.slice_start[i];
            end[axis] = p.slice_stop[i];
            begin_mask[axis] = end_mask[axis] = 0;
        }
        slice = make_shared<v1::StridedSlice>(softmax,
                                              v0::Constant::create(i64, {rank}, begin),
                                              v0::Constant::create(i64, {rank}, end),
                                              v0::Constant::create(i64, {rank}, vector<int64_t>(rank, 1)),
                                              begin_mask,
                                              end_mask);
    } else {
        const auto slice_rank = p.slice_axes.size();
        slice = make_shared<op::v8::Slice>(softmax,
                                           v0::Constant::create(i64, {slice_rank}, p.slice_start),
                                           v0::Constant::create(i64, {slice_rank}, p.slice_stop),
                                           v0::Constant::create(i64, {slice_rank}, vector<int64_t>(slice_rank, 1)),
                                           v0::Constant::create(i64, {slice_rank}, p.slice_axes));
    }
    auto qkv = make_shared<v0::MatMul>(slice, v, false, p.transpose_v);
    return make_shared<Model>(OutputVector{qkv}, params);
}
}  // namespace

struct ConsumerReshapeParams {
    std::string name;
    vector<int64_t> target;
    bool special_zero;
    bool aligned_with_unsqueeze;  // whether the fused SDPA output [1, 8, 1, 32] needs an Unsqueeze before the Reshape
};

void PrintTo(const ConsumerReshapeParams& params, std::ostream* os) {
    *os << params.name;
}

// The SDPA output [1, 8, 1, 32] has a lower rank than the original output [1, 1, 8, 1, 32]. The consumer Reshape
// restores the original output by itself unless its target copies input dims by position (0 with special_zero).
class SDPAFusionConsumerReshape : public TransformationTestsF, public WithParamInterface<ConsumerReshapeParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConsumerReshapeParams>& info) {
        return info.param.name;
    }
};

TEST_P(SDPAFusionConsumerReshape, SDPAFusionTest_ConsumerReshape) {
    const auto& p = GetParam();
    const Shape q_shape{1, 8, 1, 16}, kT_shape{1, 8, 16, 24}, v_shape{1, 8, 24, 32};
    auto make_consumer = [&](const Output<Node>& input) {
        return make_shared<v1::Reshape>(input, v0::Constant::create(i64, {p.target.size()}, p.target), p.special_zero);
    };
    {
        auto params = make_qkv_params(q_shape, kT_shape, v_shape);
        auto attention = make_attention_with_softmax_reshape(params, {1, 1, 8, 1, 24});
        model = make_shared<Model>(OutputVector{make_consumer(attention)}, params);
        manager.register_pass<ov::pass::SDPAFusion>();
    }
    {
        auto params = make_qkv_params(q_shape, kT_shape, v_shape);
        auto k = make_shared<v1::Transpose>(params[1], v0::Constant::create(i64, {4}, {0, 1, 3, 2}));
        shared_ptr<Node> sdpa = make_shared<op::v13::ScaledDotProductAttention>(params[0],
                                                                                k,
                                                                                params[2],
                                                                                v0::Constant::create(f32, {}, {0}),
                                                                                v0::Constant::create(f32, {}, {1}),
                                                                                false);
        if (p.aligned_with_unsqueeze) {
            sdpa = make_shared<v0::Unsqueeze>(sdpa, v0::Constant::create(i64, {1}, {0}));
        }
        model_ref = make_shared<Model>(OutputVector{make_consumer(sdpa)}, params);
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPAFusionConsumerReshape,
                         Values(ConsumerReshapeParams{"copies_input_dims", {0, 0, 0, 32, 1}, true, true},
                                ConsumerReshapeParams{"inferred_dim", {1, 1, 8, -1, 1}, false, false}),
                         SDPAFusionConsumerReshape::getTestCaseName);

// The Softmax Reshape [B, 2, 4, 12] -> [B, 1, 2, 4, 12] inserts a dim behind the batch dim, which a leading Unsqueeze
// of the fused SDPA output [B, 2, 4, 16] cannot restore.
class SDPAFusionSoftmaxReshapeInsertsInnerDim : public TransformationTestsF, public WithParamInterface<Dimension> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<Dimension>& info) {
        return info.param.is_static() ? "static_batch" : "dynamic_batch";
    }
};

TEST_P(SDPAFusionSoftmaxReshapeInsertsInnerDim, SDPAFusionTest_NotFused) {
    const auto& batch = GetParam();
    const int64_t batch_target = batch.is_static() ? batch.get_length() : -1;
    auto params = make_qkv_params({batch, 2, 4, 8}, {batch, 2, 8, 12}, {1, 2, 12, 16});
    auto attention = make_attention_with_softmax_reshape(params, {batch_target, 1, 2, 4, 12});
    model = make_shared<Model>(OutputVector{attention}, params);
    manager.register_pass<ov::pass::SDPAFusion>();
}

INSTANTIATE_TEST_SUITE_P(SDPAFusion,
                         SDPAFusionSoftmaxReshapeInsertsInnerDim,
                         Values(Dimension(8), Dimension::dynamic()),
                         SDPAFusionSoftmaxReshapeInsertsInnerDim::getTestCaseName);

// Sinks subgraphs that do not compute attention with sinks along the last axis must not be fused.
class SDPAFusionSinksNotFused : public TransformationTestsF, public WithParamInterface<SinksAttentionParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SinksAttentionParams>& info) {
        return info.param.name;
    }
};

TEST_P(SDPAFusionSinksNotFused, SDPAFusionTest_NotFused) {
    model = make_sinks_attention_model(GetParam());
    manager.register_pass<ov::pass::SDPAFusion>();
}

INSTANTIATE_TEST_SUITE_P(
    SDPAFusion,
    SDPAFusionSinksNotFused,
    Values(SinksAttentionParams{"slice_drops_query_rows_static", 8, 3, true, {0, 0}, {1, -1}, {2, 3}, false, false},
           SinksAttentionParams{"slice_drops_query_rows_dynamic", -1, 3, true, {0, 0}, {1, -1}, {2, 3}, false, false},
           SinksAttentionParams{"strided_slice_drops_query_rows", -1, 3, true, {0, 0}, {1, -1}, {2, 3}, true, false},
           SinksAttentionParams{"slice_drops_first_score", 8, 3, true, {1}, {13}, {3}, false, false},
           SinksAttentionParams{"reduce_max_without_keep_dims", 1, 3, false, {0}, {-1}, {3}, false, false},
           SinksAttentionParams{"sinks_on_query_axis", 8, 2, true, {0}, {-1}, {2}, false, false},
           SinksAttentionParams{"transposed_value", 8, 3, true, {0}, {-1}, {3}, false, true},
           SinksAttentionParams{"slice_all_axes_negative_stop",
                                8,
                                3,
                                true,
                                {0, 0, 0, 0},
                                {int64_max, int64_max, -1, -1},
                                {0, 1, 2, 3},
                                false,
                                false},
           SinksAttentionParams{"strided_slice_non_zero_start",
                                8,
                                3,
                                true,
                                {0, 1, 0, 0},
                                {1, 2, 8, 12},
                                {0, 1, 2, 3},
                                true,
                                false}),
    SDPAFusionSinksNotFused::getTestCaseName);

// gpt-oss attention with sinks: the sinks are sliced off by Slice or by the StridedSlice SliceToStridedSlice converts
// it to, either on the last axis only or on all axes with the non-last ones kept whole (as WebNN slice is converted).
class SDPAFusionSinksFused : public TransformationTestsF, public WithParamInterface<SinksAttentionParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SinksAttentionParams>& info) {
        return info.param.name;
    }
};

TEST_P(SDPAFusionSinksFused, SDPAFusionTest_Fused) {
    const auto& p = GetParam();
    model = make_sinks_attention_model(p);
    manager.register_pass<ov::pass::SDPAFusion>();
    {
        auto params = make_qkv_params({1, sinks_heads, p.q_len, sinks_head_size},
                                      {1, sinks_heads, sinks_kv_len, sinks_head_size},
                                      {1, sinks_heads, sinks_kv_len, sinks_v_head_size});
        auto mask = make_shared<v0::Parameter>(f32, Shape{1, sinks_heads, 1, sinks_kv_len});
        auto sinks = make_shared<v0::Parameter>(f32, Shape{1, 1, 1, 1});
        params.push_back(mask);
        params.push_back(sinks);
        auto mask_squeeze = make_shared<v0::Squeeze>(mask, v0::Constant::create(i64, {1}, {0}));
        auto sdpa = make_shared<op::v13::ScaledDotProductAttention>(params[0],
                                                                    params[1],
                                                                    params[2],
                                                                    mask_squeeze,
                                                                    v0::Constant::create(f32, {}, {1}),
                                                                    sinks,
                                                                    false);
        model_ref = make_shared<Model>(OutputVector{sdpa}, params);
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

INSTANTIATE_TEST_SUITE_P(
    SDPAFusion,
    SDPAFusionSinksFused,
    Values(SinksAttentionParams{"slice_dynamic_q_len", -1, 3, true, {0}, {-1}, {3}, false, false},
           SinksAttentionParams{"strided_slice_dynamic_q_len", -1, 3, true, {0}, {-1}, {3}, true, false},
           SinksAttentionParams{"slice_all_axes", 8, 3, true, {0, 0, 0, 0}, {1, 2, 8, 12}, {0, 1, 2, 3}, false, false},
           SinksAttentionParams{"strided_slice_all_axes",
                                8,
                                3,
                                true,
                                {0, 0, 0, 0},
                                {1, 2, 8, 12},
                                {0, 1, 2, 3},
                                true,
                                false},
           SinksAttentionParams{"slice_all_axes_dynamic_q_len",
                                -1,
                                3,
                                true,
                                {0, 0, 0, 0},
                                {int64_max, int64_max, int64_max, -1},
                                {0, 1, 2, 3},
                                false,
                                false}),
    SDPAFusionSinksFused::getTestCaseName);

// Regression test that locks in the order of `set_friendly_name` and `try_align_outputs` inside the
// SDPAFusion callback. The fused SDPA must inherit the match-root's friendly name *before* the
// alignment step runs, because `try_align_outputs` derives the wrapping reshape's name from the SDPA's
// name with a "/Reshape" suffix. If a future refactor reorders these steps the assertions below fail.
TEST(SDPAFusionTest, AlignedOutputFriendlyName) {
    const PartialShape shape{55, 128};

    auto q_param = make_shared<v0::Parameter>(f16, shape);
    auto k_param = make_shared<v0::Parameter>(f16, shape);
    auto v_param = make_shared<v0::Parameter>(f16, shape);

    auto qk = make_shared<v0::MatMul>(q_param, k_param, false, true);
    auto softmax = make_shared<ov::op::v8::Softmax>(qk, -1);
    auto qkv = make_shared<v0::MatMul>(softmax, v_param, false, false);

    constexpr auto kMatchRootName = "match_root";
    qkv->set_friendly_name(kMatchRootName);

    const auto model = make_shared<Model>(OutputVector{qkv}, ParameterVector{q_param, k_param, v_param});

    ov::pass::Manager manager;
    manager.register_pass<ov::pass::SDPAFusion>();
    manager.run_passes(model);

    const auto result = model->get_results().front();
    const auto wrapping = result->get_input_node_shared_ptr(0);

    ASSERT_TRUE(ov::is_type<v0::Squeeze>(wrapping))
        << "Expected a Squeeze to wrap the SDPA output for 2D inputs (rank-3 SDPA → rank-2 match-root).";
    EXPECT_EQ(wrapping->get_friendly_name(), std::string(kMatchRootName) + "/Reshape");

    const auto fused_sdpa = wrapping->get_input_node_shared_ptr(0);
    ASSERT_TRUE(ov::is_type<ov::op::v13::ScaledDotProductAttention>(fused_sdpa));
    EXPECT_EQ(fused_sdpa->get_friendly_name(), kMatchRootName);
}

namespace {
namespace v8 = ov::op::v8;
namespace v13 = ov::op::v13;

// Builds the split-attention sub-graph matched by SDPASplitAttentionFusionMatcher.
//
//   K layout flag:  false  → K stored as [B,H,S,D]  (qk MatMul.transpose_b = true)
//                   true   → K stored as [B,H,D,S]  (qk MatMul.transpose_b = false)
//   V layout flag:  false  → V stored as [B,H,S,D]  (attn MatMul.transpose_b = false)
//                   true   → V stored as [B,H,D,S]  (attn MatMul.transpose_b = true)
//   softmax_axis : passed straight to v8::Softmax (use -1 for the well-formed pattern).
struct SplitAttnDims {
    int64_t B = 1;
    int64_t H = 4;
    int64_t D = 64;
    int64_t S_q = 16;
    int64_t S_cache = 128;
    int64_t S_new = 16;
};

std::shared_ptr<ov::Model> build_split_attention_model(const SplitAttnDims& d,
                                                       bool k_transposed,
                                                       bool v_transposed,
                                                       int64_t softmax_axis) {
    const auto et = ov::element::f32;
    const PartialShape q_shape{d.B, d.H, d.S_q, d.D};
    const PartialShape k_cache_shape =
        k_transposed ? PartialShape{d.B, d.H, d.D, d.S_cache} : PartialShape{d.B, d.H, d.S_cache, d.D};
    const PartialShape k_new_shape =
        k_transposed ? PartialShape{d.B, d.H, d.D, d.S_new} : PartialShape{d.B, d.H, d.S_new, d.D};
    const PartialShape v_cache_shape =
        v_transposed ? PartialShape{d.B, d.H, d.D, d.S_cache} : PartialShape{d.B, d.H, d.S_cache, d.D};
    const PartialShape v_new_shape =
        v_transposed ? PartialShape{d.B, d.H, d.D, d.S_new} : PartialShape{d.B, d.H, d.S_new, d.D};
    const PartialShape mask_shape{d.B, 1, d.S_q, d.S_cache + d.S_new};

    auto Q = std::make_shared<v0::Parameter>(et, q_shape);
    auto Kc = std::make_shared<v0::Parameter>(et, k_cache_shape);
    auto Kn = std::make_shared<v0::Parameter>(et, k_new_shape);
    auto Vc = std::make_shared<v0::Parameter>(et, v_cache_shape);
    auto Vn = std::make_shared<v0::Parameter>(et, v_new_shape);
    auto M = std::make_shared<v0::Parameter>(et, mask_shape);

    auto qk_cache = std::make_shared<v0::MatMul>(Q, Kc, /*transpose_a*/ false, /*transpose_b*/ !k_transposed);
    auto qk_new = std::make_shared<v0::MatMul>(Q, Kn, /*transpose_a*/ false, /*transpose_b*/ !k_transposed);

    auto scores = std::make_shared<v0::Concat>(ov::OutputVector{qk_cache, qk_new}, -1);
    auto masked = std::make_shared<v1::Add>(scores, M);
    auto probs = std::make_shared<v8::Softmax>(masked, softmax_axis);

    auto split_axis = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
    auto split_sizes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {d.S_cache, d.S_new});
    auto split = std::make_shared<v1::VariadicSplit>(probs, split_axis, split_sizes);

    auto attn_cache = std::make_shared<v0::MatMul>(split->output(0), Vc, false, v_transposed);
    auto attn_new = std::make_shared<v0::MatMul>(split->output(1), Vn, false, v_transposed);
    auto out = std::make_shared<v1::Add>(attn_cache, attn_new);

    return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{Q, Kc, Kn, Vc, Vn, M});
}

// Builds the post-fusion reference: a single v13::ScaledDotProductAttention fed by
// a Concat of (K_cache, K_new) along the sequence axis (with an optional Transpose
// for pre-transposed inputs), same for V, mask, and scale = 1.0.
std::shared_ptr<ov::Model> build_split_attention_reference(const SplitAttnDims& d,
                                                           bool k_transposed,
                                                           bool v_transposed) {
    const auto et = ov::element::f32;
    const PartialShape q_shape{d.B, d.H, d.S_q, d.D};
    const PartialShape k_cache_shape =
        k_transposed ? PartialShape{d.B, d.H, d.D, d.S_cache} : PartialShape{d.B, d.H, d.S_cache, d.D};
    const PartialShape k_new_shape =
        k_transposed ? PartialShape{d.B, d.H, d.D, d.S_new} : PartialShape{d.B, d.H, d.S_new, d.D};
    const PartialShape v_cache_shape =
        v_transposed ? PartialShape{d.B, d.H, d.D, d.S_cache} : PartialShape{d.B, d.H, d.S_cache, d.D};
    const PartialShape v_new_shape =
        v_transposed ? PartialShape{d.B, d.H, d.D, d.S_new} : PartialShape{d.B, d.H, d.S_new, d.D};
    const PartialShape mask_shape{d.B, 1, d.S_q, d.S_cache + d.S_new};

    auto Q = std::make_shared<v0::Parameter>(et, q_shape);
    auto Kc = std::make_shared<v0::Parameter>(et, k_cache_shape);
    auto Kn = std::make_shared<v0::Parameter>(et, k_new_shape);
    auto Vc = std::make_shared<v0::Parameter>(et, v_cache_shape);
    auto Vn = std::make_shared<v0::Parameter>(et, v_new_shape);
    auto M = std::make_shared<v0::Parameter>(et, mask_shape);

    const int64_t k_axis = k_transposed ? 3 : 2;
    const int64_t v_axis = v_transposed ? 3 : 2;
    std::shared_ptr<ov::Node> k_in = std::make_shared<v0::Concat>(ov::OutputVector{Kc, Kn}, k_axis);
    std::shared_ptr<ov::Node> v_in = std::make_shared<v0::Concat>(ov::OutputVector{Vc, Vn}, v_axis);
    if (k_transposed) {
        auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
        k_in = std::make_shared<v1::Transpose>(k_in, perm);
    }
    if (v_transposed) {
        auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
        v_in = std::make_shared<v1::Transpose>(v_in, perm);
    }

    auto scale = v0::Constant::create(et, ov::Shape{}, {1.0f});
    auto sdpa = std::make_shared<v13::ScaledDotProductAttention>(Q, k_in, v_in, M, scale, /*is_causal=*/false);
    return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{Q, Kc, Kn, Vc, Vn, M});
}
}  // namespace

TEST_F(TransformationTestsF, SDPAFusionTest_SplitAttention_Standard) {
    // K and V stored as [B,H,S,D]; no pre-transpose flags on either MatMul pair.
    SplitAttnDims d;
    model = build_split_attention_model(d, /*k_transposed=*/false, /*v_transposed=*/false, /*softmax_axis=*/-1);
    manager.register_pass<ov::pass::SDPAFusion>();
    model_ref = build_split_attention_reference(d, /*k_transposed=*/false, /*v_transposed=*/false);

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_SplitAttention_PreTransposedK) {
    // K stored as [B,H,D,S]; qk MatMul.transpose_b=false. Fusion must insert
    // a Transpose to bring the concatenated K back to [B,H,S,D] for v13::SDPA.
    SplitAttnDims d;
    model = build_split_attention_model(d, /*k_transposed=*/true, /*v_transposed=*/false, /*softmax_axis=*/-1);
    manager.register_pass<ov::pass::SDPAFusion>();
    model_ref = build_split_attention_reference(d, /*k_transposed=*/true, /*v_transposed=*/false);

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_SplitAttention_PreTransposedV) {
    // V stored as [B,H,D,S]; attn MatMul.transpose_b=true. Fusion must insert
    // a Transpose for V as well.
    SplitAttnDims d;
    model = build_split_attention_model(d, /*k_transposed=*/false, /*v_transposed=*/true, /*softmax_axis=*/-1);
    manager.register_pass<ov::pass::SDPAFusion>();
    model_ref = build_split_attention_reference(d, /*k_transposed=*/false, /*v_transposed=*/true);

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, SDPAFusionTest_SplitAttention_WrongSoftmaxAxisNoFusion) {
    // Softmax on a non-trailing axis must prevent fusion: leave the graph untouched.
    SplitAttnDims d;
    model = build_split_attention_model(d, /*k_transposed=*/false, /*v_transposed=*/false, /*softmax_axis=*/0);
    manager.register_pass<ov::pass::SDPAFusion>();
    model_ref = build_split_attention_model(d, /*k_transposed=*/false, /*v_transposed=*/false, /*softmax_axis=*/0);

    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}
