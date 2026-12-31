// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "op_table.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::tensorflow_lite::op {
namespace {

Output<Node> transpose(const Output<Node>& x, const std::vector<int64_t>& order) {
    const auto order_const = ov::op::v0::Constant::create(element::i64, Shape{order.size()}, order);
    return std::make_shared<ov::op::v1::Transpose>(x, order_const);
}

Output<Node> zero_like(const Output<Node>& x) {
    return ov::op::v0::Constant::create(x.get_element_type(), Shape{}, {0});
}

void check_rank(const Output<Node>& x, int64_t rank, const char* name) {
    const auto& ps = x.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(ps.rank().is_static() && ps.rank().get_length() == rank,
                                  "gated_delta_update: input '",
                                  name,
                                  "' must have rank ",
                                  rank,
                                  ", got ",
                                  ps);
}

/// \brief Builds mask[b, 0, t] = t < valid_len[b] with shape [B, 1, T] from gate [B, H, T].
Output<Node> valid_token_mask(const Output<Node>& gate, const Output<Node>& valid_len) {
    const auto gate_shape = std::make_shared<ov::op::v3::ShapeOf>(gate, element::i32);
    const auto seq_len = std::make_shared<ov::op::v8::Gather>(gate_shape,
                                                              ov::op::v0::Constant::create(element::i32, Shape{}, {2}),
                                                              ov::op::v0::Constant::create(element::i32, Shape{}, {0}));
    const auto positions = std::make_shared<ov::op::v4::Range>(ov::op::v0::Constant::create(element::i32, Shape{}, {0}),
                                                               seq_len,
                                                               ov::op::v0::Constant::create(element::i32, Shape{}, {1}),
                                                               element::i32);
    const auto valid_len_i32 = std::make_shared<ov::op::v0::Convert>(valid_len, element::i32);
    const auto valid_len_b1 =
        std::make_shared<ov::op::v0::Unsqueeze>(valid_len_i32,
                                                ov::op::v0::Constant::create(element::i32, Shape{}, {1}));
    // [T] < [B, 1] -> [B, T]; values outside [0, T] behave like clamp(valid_len, 0, T).
    const auto mask_bt = std::make_shared<ov::op::v1::Less>(positions, valid_len_b1);
    return std::make_shared<ov::op::v0::Unsqueeze>(mask_bt, ov::op::v0::Constant::create(element::i32, Shape{}, {1}));
}

}  // namespace

/// \brief Translates the litert-torch `gated_delta_update` custom op into ov::op::internal::GatedDeltaNet.
///
/// Operands (BHTD / BHT layouts): query [B, Hk, T, Dk], key [B, Hk, T, Dk], value [B, Hv, T, Dv],
/// beta [B, Hv, T], gate [B, Hv, T], recurrent_state [B, Hv, Dk, Dv], optional valid_len [B].
/// Results: attention [B, Hv, T, Dv], new recurrent state [B, Hv, Dk, Dv].
///
/// Semantics follow the LiteRT reference kernel: only tokens t < valid_len[b] update the state and padded
/// outputs are zero; gate > 0 does not decay and beta <= 0 does not update. The custom op uses the query
/// as is, while GatedDeltaNet scales it by 1/sqrt(Dk) internally, so the query is pre-multiplied by
/// sqrt(Dk) to cancel that scale. GatedDeltaNet maps query/key heads to value heads as
/// h_qk = h_v / (Hv / Hk), which matches the reference kernel.
///
/// query/key/value/beta/gate must share one element type; recurrent_state may differ (the exporter keeps it
/// in f32). GatedDeltaNet outputs the attention in the query type and the new state in the state type.
///
/// Not part of get_supported_ops(): enabled per model by the "enable_gated_delta_update" load option.
OutputVector gated_delta_update(const ov::frontend::tensorflow_lite::NodeContext& node) {
    auto inputs = node.get_inputs();
    FRONT_END_OP_CONVERSION_CHECK(inputs.size() == 6 || inputs.size() == 7,
                                  "gated_delta_update expects 6 or 7 inputs, got ",
                                  inputs.size());
    dequantize_inputs(inputs, node.get_decoder());

    const auto& query = inputs[0];
    const auto& key = inputs[1];
    const auto& value = inputs[2];
    const auto& beta = inputs[3];
    const auto& gate = inputs[4];
    const auto& state = inputs[5];

    check_rank(query, 4, "query");
    check_rank(key, 4, "key");
    check_rank(value, 4, "value");
    check_rank(beta, 3, "beta");
    check_rank(gate, 3, "gate");
    check_rank(state, 4, "recurrent_state");

    const auto activation_type = query.get_element_type();
    for (const auto& [input, name] : {std::pair{&key, "key"},
                                      std::pair{&value, "value"},
                                      std::pair{&beta, "beta"},
                                      std::pair{&gate, "gate"}}) {
        FRONT_END_OP_CONVERSION_CHECK(input->get_element_type() == activation_type,
                                      "gated_delta_update: input '",
                                      name,
                                      "' must have the query element type ",
                                      activation_type,
                                      ", got ",
                                      input->get_element_type());
    }

    const auto& state_ps = state.get_partial_shape();
    const auto& query_ps = query.get_partial_shape();
    int64_t k_head_size = -1;
    if (state_ps[2].is_static()) {
        k_head_size = state_ps[2].get_length();
    } else if (query_ps[3].is_static()) {
        k_head_size = query_ps[3].get_length();
    }
    FRONT_END_OP_CONVERSION_CHECK(k_head_size > 0,
                                  "gated_delta_update: key head size must be static, got recurrent_state ",
                                  state_ps,
                                  " and query ",
                                  query_ps);

    // Sentinel semantics of the reference kernel: gate > 0 -> no decay, beta <= 0 -> no update.
    Output<Node> gate_eff = std::make_shared<ov::op::v1::Minimum>(gate, zero_like(gate));
    Output<Node> beta_eff = std::make_shared<ov::op::v1::Maximum>(beta, zero_like(beta));

    // Padded tokens (t >= valid_len) become identity steps: exp(0) = 1 decay and a zero update. The
    // reference kernel skips them entirely, so their key/value are zeroed as well: otherwise a non-finite
    // padded value (e.g. f16 overflow) would turn the zero update into NaN and corrupt the state.
    Output<Node> mask;
    Output<Node> mask_bhtd;
    Output<Node> key_eff = key;
    Output<Node> value_eff = value;
    if (inputs.size() == 7) {
        const auto& valid_len = inputs[6];
        const auto& valid_len_ps = valid_len.get_partial_shape();
        FRONT_END_OP_CONVERSION_CHECK(valid_len_ps.rank().is_static() && valid_len_ps.rank().get_length() == 1,
                                      "gated_delta_update: input 'valid_len' must have rank 1, got ",
                                      valid_len_ps);
        FRONT_END_OP_CONVERSION_CHECK(valid_len.get_element_type().is_integral_number(),
                                      "gated_delta_update: input 'valid_len' must be an integer tensor, got ",
                                      valid_len.get_element_type());
        mask = valid_token_mask(gate, valid_len);
        gate_eff = std::make_shared<ov::op::v1::Select>(mask, gate_eff, zero_like(gate));
        beta_eff = std::make_shared<ov::op::v1::Select>(mask, beta_eff, zero_like(beta));
        // [B, 1, T] -> [B, 1, T, 1], broadcast over heads and head dims.
        mask_bhtd =
            std::make_shared<ov::op::v0::Unsqueeze>(mask, ov::op::v0::Constant::create(element::i32, Shape{}, {-1}));
        key_eff = std::make_shared<ov::op::v1::Select>(mask_bhtd, key, zero_like(key));
        value_eff = std::make_shared<ov::op::v1::Select>(mask_bhtd, value, zero_like(value));
    }

    const auto q_rescale =
        ov::op::v0::Constant::create(query.get_element_type(), Shape{}, {std::sqrt(static_cast<float>(k_head_size))});
    const auto query_unscaled = std::make_shared<ov::op::v1::Multiply>(query, q_rescale);

    const std::vector<int64_t> bhtd_to_bthd = {0, 2, 1, 3};
    const std::vector<int64_t> bht_to_bth = {0, 2, 1};
    const auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(transpose(query_unscaled, bhtd_to_bthd),
                                                                       transpose(key_eff, bhtd_to_bthd),
                                                                       transpose(value_eff, bhtd_to_bthd),
                                                                       state,
                                                                       transpose(gate_eff, bht_to_bth),
                                                                       transpose(beta_eff, bht_to_bth));
    gdn->set_friendly_name(node.get_name());

    Output<Node> attention = transpose(gdn->output(0), bhtd_to_bthd);
    if (mask_bhtd.get_node()) {
        attention = std::make_shared<ov::op::v1::Select>(mask_bhtd, attention, zero_like(attention));
    }
    // The GatedDeltaNet node carries the op name and produces the new state; name the node producing the
    // attention output too, so both outputs are traceable to this op in the converted model.
    attention.get_node()->set_friendly_name(node.get_name() + "/attention");
    return {attention, gdn->output(1)};
}

}  // namespace ov::frontend::tensorflow_lite::op
