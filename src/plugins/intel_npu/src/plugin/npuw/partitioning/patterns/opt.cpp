// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "opt.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

#include "../../logging.hpp"
#include "../../npuw_transformations/insert_vocab_sub128.hpp"
#include "../../util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/pattern/op/label.hpp"  // any_input
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/common_util.hpp"

namespace ov {
namespace npuw {
namespace patterns {
namespace opt {

namespace {

bool is_subtract_128(const std::shared_ptr<ov::Node>& node) {
    const auto subtract = ov::as_type_ptr<ov::op::v1::Subtract>(node);
    return subtract != nullptr && subtract->get_rt_info().count(ov::npuw::NPUW_SUB128_SHIFT_RT_INFO) > 0;
}

std::shared_ptr<ov::op::v0::Parameter> find_matched_param(const ov::pass::pattern::PatternValueMap& matched,
                                                          const std::shared_ptr<ov::Node>& pattern) {
    const auto it = matched.find(pattern);
    return it == matched.end() ? nullptr
                               : std::static_pointer_cast<ov::op::v0::Parameter>(it->second.get_node_shared_ptr());
}

// Group-wise weights are i4 without a zero point, or u2 with a zero point of the same type and the scale
// shape. The split-by-groups (full) mode has no zero point support.
bool is_group_quantized_weight(const std::shared_ptr<ov::op::v0::Parameter>& weight,
                               const std::shared_ptr<ov::op::v0::Parameter>& zerop,
                               const ov::Shape& coeff_shape,
                               const bool mm_dq_full) {
    if (!zerop) {
        return weight->get_element_type() == ov::element::i4;
    }
    return !mm_dq_full && weight->get_element_type() == ov::element::u2 &&
           zerop->get_element_type() == ov::element::u2 && zerop->get_shape() == coeff_shape;
}

// Only the split-by-groups (full) mode reshapes the activation and requires rank 3. The permute-only mode
// does not depend on the activation, so the rank-4 layout of GGUF frontend models is accepted there.
bool is_supported_act_rank(const ov::Shape& act_shape, const bool mm_dq_full) {
    return act_shape.size() == 3 || (act_shape.size() == 4 && !mm_dq_full);
}

// Only the permute-only mode accepts a rank-2 activation; the split-by-groups (full) mode needs rank 3.
bool is_single_token_act(const ov::Shape& act_shape, const bool mm_dq_full) {
    return (act_shape.size() == 3 && act_shape[1] == 1) || (act_shape.size() == 2 && act_shape[0] == 1 && !mm_dq_full);
}

bool is_multi_token_act(const ov::Shape& act_shape, const bool mm_dq_full) {
    return (act_shape.size() == 3 && act_shape[1] > 1) || (act_shape.size() == 2 && act_shape[0] > 1 && !mm_dq_full);
}

}  // namespace

Context::Context(std::shared_ptr<const ov::Model> model, std::size_t param_base_idx)
    : model(std::move(model)),
      param_base_idx(param_base_idx) {
    NPUW_ASSERT(this->model);
    NPUW_ASSERT(param_base_idx <= this->model->get_parameters().size());
}

bool Context::is_closure(const PPtr& param) const {
    if (param_base_idx == 0) {
        return true;
    }
    const auto idx = model->get_parameter_index(param);
    return idx < 0 || static_cast<std::size_t>(idx) >= param_base_idx;
}

void Context::permute(const PPtr& orig_param, const Context::Axes& order) {
    closures_to_permute[orig_param] = order;

    const auto& orig_shape = orig_param->get_shape();
    ov::Shape tw_shape;
    for (const auto& axis : order) {
        tw_shape.push_back(orig_shape[axis]);
    }
    orig_param->set_partial_shape(tw_shape);
    orig_param->validate_and_infer_types();
}

void Context::to_f16(const PPtr& orig_param) {
    closures_to_f16.insert(orig_param);

    orig_param->set_element_type(ov::element::f16);
    orig_param->validate_and_infer_types();
}

Context::PPtr Context::subtract_128(const PPtr& orig_param) {
    auto shifted_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, orig_param->get_partial_shape());
    shifted_param->set_friendly_name(orig_param->get_friendly_name() + "_sub128");
    closures_to_subtract_128.emplace(shifted_param, orig_param);
    return shifted_param;
}

void Context::register_parallel_matmul(const O& multiply, std::size_t axis, DQParMM&& mm) {
    par_dq_mms[std::make_pair(multiply, axis)].push_back(std::move(mm));
}

Context::PPtr Context::concat(ov::ParameterVector&& v, std::size_t dim) {
    // Sanity check dimensions - all dims other tham dim must match
    std::size_t sum = 0u;
    const auto& first = v.front();
    const auto& first_shape = first->get_shape();
    for (auto&& p : v) {
        const auto& this_shape = p->get_shape();
        NPUW_ASSERT(first_shape.size() == this_shape.size());
        for (std::size_t d = 0; d < first_shape.size(); d++) {
            if (d != dim) {
                NPUW_ASSERT(first_shape[d] == this_shape[d]);
            } else {
                sum += this_shape[d];
            }
        }
        NPUW_ASSERT(first->get_element_type() == p->get_element_type());
    }
    auto out_shape = first_shape;
    out_shape[dim] = sum;

    auto new_param = std::make_shared<ov::op::v0::Parameter>(first->get_element_type(), out_shape);
    params_to_concat[new_param] = {std::move(v), dim};
    return new_param;
}

Context::PPtr Context::unpack(const Context::PPtr& w,
                              const Context::PPtr& z,
                              const Context::PPtr& s,
                              ov::element::Type type) {
    const auto& w_shape = w->get_shape();
    const auto& s_shape = s->get_shape();

    Context::PPtr new_param;
    if (w_shape.size() == 3 && s_shape.size() == 3) {
        // Assume already reshaped tensor (as it does with unpack)
        ov::Shape new_shape = {w_shape[0], w_shape[1] * w_shape[2]};
        new_param = std::make_shared<ov::op::v0::Parameter>(type, new_shape);
    } else if (w_shape.size() == 2 && s_shape.size() == 2) {
        new_param = std::make_shared<ov::op::v0::Parameter>(type, w_shape);
    } else {
        NPUW_ASSERT(false && "Yet unsupported combination");
    }

    NPUW_ASSERT(new_param);
    params_to_unpack[new_param] = {w, z, s};
    return new_param;
}

Context::PPtr Context::unpack(const Context::PPtr& w, const Context::PPtr& s, ov::element::Type type) {
    const auto& w_shape = w->get_shape();
    const auto& s_shape = s->get_shape();

    Context::PPtr new_param;
    if (w_shape.size() == 3 && s_shape.size() == 3) {
        // Assume already reshaped tensor (as it does with unpack)
        ov::Shape new_shape = {w_shape[0], w_shape[1] * w_shape[2]};
        new_param = std::make_shared<ov::op::v0::Parameter>(type, new_shape);
    } else if (w_shape.size() == 2 && s_shape.size() == 2) {
        new_param = std::make_shared<ov::op::v0::Parameter>(type, w_shape);
    } else {
        NPUW_ASSERT(false && "Yet unsupported combination");
    }

    NPUW_ASSERT(new_param);
    params_to_unpack[new_param] = {w, {}, s};
    return new_param;
}

Context::PPtr Context::gather_cb4(const Context::PPtr& w, const ov::Tensor& t, ov::element::Type type) {
    const auto& w_shape = w->get_shape();

    Context::PPtr new_param;
    if (w_shape.size() == 2) {
        new_param = std::make_shared<ov::op::v0::Parameter>(type, w_shape);
    } else {
        NPUW_ASSERT(false && "Yet unsupported combination");
    }

    NPUW_ASSERT(new_param);
    params_to_nf4_gather[new_param] = {w, t};
    return new_param;
}

Context::PPtr Context::host_gather(const Context::PPtr& w, const Context::PPtr& ids) {
    const auto& w_shape = w->get_shape();
    const auto& ids_shape = ids->get_shape();

    NPUW_ASSERT(w_shape.size() == 2);
    NPUW_ASSERT(ids_shape.size() == 2);
    NPUW_ASSERT(ids_shape[0] == 1);

    ov::Shape new_shape = {1, ids_shape[1], w_shape[1]};
    auto new_param = std::make_shared<ov::op::v0::Parameter>(w->get_element_type(), new_shape);
    params_to_gather = Gather{new_param, w, ids};
    return new_param;
}

Context::PPtr Context::host_gather_unpack_quant(const Context::PPtr& ids,
                                                const Context::PPtr& w,
                                                const Context::PPtr& z,
                                                const Context::PPtr& s,
                                                ov::element::Type type) {
    const auto& w_shape = w->get_shape();
    const auto& ids_shape = ids->get_shape();

    NPUW_ASSERT(ids_shape.size() == 2);
    NPUW_ASSERT(ids_shape[0] == 1);

    Context::PPtr new_param;

    if (s) {
        const auto& s_shape = s->get_shape();
        if (w_shape.size() == 3 && s_shape.size() == 3) {
            ov::Shape new_shape = {1, ids_shape[1], w_shape[1] * w_shape[2]};
            new_param = std::make_shared<ov::op::v0::Parameter>(type, new_shape);
        } else if (w_shape.size() == 2 && s_shape.size() == 2) {
            ov::Shape new_shape = {1, ids_shape[1], w_shape[1]};
            new_param = std::make_shared<ov::op::v0::Parameter>(type, new_shape);
        } else {
            NPUW_ASSERT(false && "Yet unsupported combination");
        }
    } else {
        // No scale, no zerop
        if (w_shape.size() == 3) {
            ov::Shape new_shape = {1, ids_shape[1], w_shape[1] * w_shape[2]};
            new_param = std::make_shared<ov::op::v0::Parameter>(type, new_shape);
        } else if (w_shape.size() == 2) {
            ov::Shape new_shape = {1, ids_shape[1], w_shape[1]};
            new_param = std::make_shared<ov::op::v0::Parameter>(type, new_shape);
        } else {
            NPUW_ASSERT(false && "Yet unsupported combination");
        }
    }

    NPUW_ASSERT(new_param);
    params_to_quant_gather_unpack = QuantizedGather{};
    params_to_quant_gather_unpack->params_to_runtime_unpack_gather[new_param] = {w, z, s};
    params_to_quant_gather_unpack->pids = ids;
    return new_param;
}

bool Context::found_host_gather_quant() const {
    return params_to_quant_gather_unpack.has_value();
}

namespace opp = ov::pass::pattern;
namespace uat = ov::npuw::util::at;

// FROM:
//     ???(Act) ------------------------------------------------------------>
//     Param(W) -------> (Reshape) -> to(f16/f32) -> Multiply -> (to(f32)) -> MatMul
//     Param/Const(S) -> (Reshape) -> (to(f32)) --->
//
// TO:
//     ???(Act) --------------------> to(f16/f32) ->
//     Param(W) -------> (Reshape) -> to(f16/f32) -> MatMul -> Multiply -> (to(f32))
//     Param/Const(S) -> (Reshape) -> (to(f32)) -> Reshape -->
//

DQMatMulCWi::DQMatMulCWi(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::any_input();
    auto reshapew = opp::optional<ov::op::v1::Reshape>({qweight, opp::any_input()});
    auto reshapec = opp::optional<ov::op::v1::Reshape>({qcoeff, opp::any_input()});
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({reshapew});
    auto qcvtc = opp::optional<ov::op::v0::Convert>({reshapec->output(0)});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcvtc});
    auto qcvtm = opp::optional<ov::op::v0::Convert>({qmuls->output(0)});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qcvtm});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        auto qcoeff_shape = matched_node_qcoeff->output(0).get_shape();

        if ((ov::element::i4 == matched_qweight->get_element_type() ||
             ov::element::i8 == matched_qweight->get_element_type() ||
             ov::element::nf4 == matched_qweight->get_element_type()) &&
            (ov::op::util::is_parameter(matched_node_qcoeff) || ov::op::util::is_constant(matched_node_qcoeff)) &&
            qcoeff_shape[1] == 1 && !matched_matmul->get_transpose_a() && matched_matmul->get_transpose_b()) {
            auto matched_node_cvtw = node_to_output.at(qcvtw).get_node_shared_ptr();
            auto matched_node_muls = node_to_output.at(qmuls).get_node_shared_ptr();
            auto matched_node_mmi = node_to_output.at(qmmi).get_node_shared_ptr();
            auto& matched_node_qcoeff_out = uat::_(node_to_output).at_or_at_or_at(qcvtc, reshapec, qcoeff);
            auto& matched_node_muls_out = uat::_(node_to_output).at_or_at(qcvtm, qmuls);

            if (!ctx.get().mm_dq_full) {
                const auto& matm_mul_out_shape = matched_matmul->get_output_shape(0);
                const auto& matm_mul_in_shape = matched_matmul->get_input_shape(1);
                NPUW_ASSERT(matm_mul_out_shape.back() == matm_mul_in_shape.front());
                NPUW_ASSERT(matched_matmul->get_transpose_b());
                return false;  // root hasn't changed
            }

            // The rewrite repurposes the scale Multiply and optional output Convert in place.
            // Both outputs must be exclusive to this dequantization chain.
            if (matched_node_muls->output(0).get_target_inputs().size() != 1 ||
                matched_node_muls_out.get_target_inputs().size() != 1) {
                return false;  // root hasn't changed
            }

            // Reconnect MatMul to read from Convert(W) directly.
            // Note: ACT has to be converted too.
            auto cvt_prec = matched_node_cvtw->output(0).get_element_type();
            auto new_cvt_act = std::make_shared<ov::op::v0::Convert>(matched_node_mmi, cvt_prec);
            matched_matmul->input(0).replace_source_output(new_cvt_act);
            matched_matmul->input(1).replace_source_output(matched_node_cvtw);

            // Store MatMul's readers
            auto mm_readers = matched_matmul->output(0).get_target_inputs();

            // Introduce a Reshape to alter Scale factor's shape
            auto new_dims = std::vector<std::size_t>{qcoeff_shape[1], qcoeff_shape[0]};
            auto new_const = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, new_dims);
            auto new_reshape = std::make_shared<ov::op::v1::Reshape>(matched_node_qcoeff_out, new_const, false);

            // Reconnect Multiply's both inputs. Drop all outputs
            matched_node_muls->input(0).replace_source_output(matched_matmul);
            matched_node_muls->input(1).replace_source_output(new_reshape);
            for (auto&& r : matched_node_muls->output(0).get_target_inputs()) {
                matched_node_muls->output(0).remove_target_input(r);
            }

            // Reconnect Convert(M) to convert the Multiply's result (optional)
            if (matched_node_muls_out != matched_node_muls) {
                matched_node_muls_out.get_node()->input(0).replace_source_output(matched_node_muls);
            }

            // Reconnect MatMul's old readers to Convert(Multiply)
            for (auto&& r : mm_readers) {
                r.replace_source_output(matched_node_muls_out);
            }
            return true;  // root has changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qmm, "OptDQMatMulCWi"), std::move(callback));
}

// FROM:
//     ???(Act) ----------------------------------------------->
//     Param(W) -------> to(f16/f32) -> Multiply -> Transpose -> MatMul
//     Param/Const(S) ---------------->
//
// TO:
//     ???(Act) ---------------------------------->
//     Param(W) -------> to(f16/f32) -> Multiply -> MatMul (Transpose Attributes)
//     Param/Const(S) ---------------->
//
DQMatMulCWi_Transpose::DQMatMulCWi_Transpose(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto qtrans = opp::wrap_type<ov::op::v1::Transpose>({qmuls, opp::any_input()});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qtrans});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_node_transpose = node_to_output.at(qtrans).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        const auto& tr_in_shape = matched_node_transpose->input(0).get_shape();
        const auto& tr_out_shape = matched_node_transpose->output(0).get_shape();

        if ((ov::element::i4 == matched_qweight->get_element_type() ||
             ov::element::i8 == matched_qweight->get_element_type() ||
             ov::element::nf4 == matched_qweight->get_element_type()) &&
            !matched_matmul->get_transpose_a() && !matched_matmul->get_transpose_b() && tr_in_shape.size() == 2 &&
            tr_out_shape.size() == 2 && tr_in_shape[0] == tr_out_shape[1] && tr_in_shape[1] == tr_out_shape[0]) {
            auto matched_node_qmuls = node_to_output.at(qmuls).get_node_shared_ptr();
            matched_matmul->input(1).replace_source_output(matched_node_qmuls);
            matched_matmul->set_transpose_b(true);

            return true;  // root has changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qmm, "OptDQMatMulCWi_Transpose"), std::move(callback));
}

// 1 token case (generate)
//
// FROM:
//     ???(Act) -------------------------------------------->
//     Param(W) -> Convert(f16|f32) -> Multiply -> Reshape -> MatMul
//     Param(S) --------------------->
//
// WHERE (example):
//     Act: [ 1,  1, 4096]
//     W:   [32,128,11008]
//     S:   [32,  1,11008]
//                                         [1, 1 ,128]   x
// TO:                                     [1,11K,128]T  =
//                 [32,1,128]              [1, 1 ,11K]        [32,1,11K]
//     ???(Act)  -> Reshape > Split(/32) ->[to(f16) ->       ]}
//     Param(W*) -----------> Split(/32) ->[to(f16) -> MatMul]} Concat v
//     Param(S)  ---------------------------------------------> Multiply
//                                                              Reshape(1,a,b,c)
//                                                              ReduceSum(1)
//                                                              Reshape(a,b,c)
//                                                              to(f32)
// WHERE:
//     W* : [32,11008,128]
//
// The scheme above is the split-by-groups mode (mm_dq_full) and needs a rank-3 Act. In the permute-only mode
// the Act is not changed and can also be rank 2 ([1, 4096]): W and S are permuted to [32,11008,128] and
// [32,11008,1], a Transpose is inserted before the weight Reshape, and the MatMul gets transpose_b=true.

DQMatMulGQi::DQMatMulGQi(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto qreshp = opp::wrap_type<ov::op::v1::Reshape>({qmuls, opp::any_input()});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qreshp});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_qmuls = node_to_output.at(qmuls).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_node_qreshp = node_to_output.at(qreshp).get_node_shared_ptr();
        auto matched_out_mmi = node_to_output.at(qmmi);

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        auto qweight_shape = matched_qweight->output(0).get_shape();
        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();
        auto act_shape = matched_out_mmi.get_shape();
        auto out_shape = matched_node_matmul->output(0).get_shape();

        if (ov::element::i4 == matched_qweight->get_element_type() && qweight_shape.size() == 3 &&
            (ov::element::f32 == matched_qcoeff->get_element_type() ||
             ov::element::f16 == matched_qcoeff->get_element_type()) &&
            qcoeff_shape.size() == 3 && is_single_token_act(act_shape, ctx.get().mm_dq_full) &&  // single-token case
            qcoeff_shape[0] == qweight_shape[0] && qcoeff_shape[1] == 1 && qcoeff_shape[2] == qweight_shape[2] &&
            !matched_matmul->get_transpose_a() && !matched_matmul->get_transpose_b()) {
            if (!ctx.get().mm_dq_full) {
                // Transpose weight and coeff
                ctx.get().permute(matched_qweight, {0, 2, 1});
                ctx.get().permute(matched_qcoeff, {0, 2, 1});

                // Add Transpose and insert it
                std::vector<std::size_t> new_transpose_order = {1, 0, 2};
                auto new_transpose_order_c =
                    std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, new_transpose_order);
                auto new_transpose = std::make_shared<ov::op::v1::Transpose>(matched_node_qmuls, new_transpose_order_c);
                matched_node_qreshp->input(0).replace_source_output(new_transpose);
                matched_node_qreshp->validate_and_infer_types();

                // Change Reshape's shape
                std::vector<std::size_t> transposed_shape = {qweight_shape[2], qweight_shape[0] * qweight_shape[1]};
                auto transposed_shape_c =
                    std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, transposed_shape);
                matched_node_qreshp->input(1).replace_source_output(transposed_shape_c);
                matched_node_qreshp->validate_and_infer_types();

                matched_matmul->set_transpose_b(true);
                matched_matmul->validate_and_infer_types();

                const auto& matm_mul_out_shape = matched_matmul->get_output_shape(0);
                const auto& matm_mul_in_shape = matched_matmul->get_input_shape(1);
                NPUW_ASSERT(matm_mul_out_shape.back() == matm_mul_in_shape.front());
                return false;  // root hasn't changed
            }

            // Mark W closure to transpose, and transpose the respective parameter
            ctx.get().permute(matched_qweight, {0, 2, 1});

            // Mark S closure to be lowered fo f16
            if (ov::element::f32 == matched_qcoeff->get_element_type()) {
                ctx.get().to_f16(matched_qcoeff);
            }

            // Reshape the Act to group format
            const auto NSPLIT = qweight_shape[0];
            std::vector<std::size_t> rshp_act_v = {NSPLIT, act_shape[1], act_shape[2] / NSPLIT};
            auto rshp_act_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, rshp_act_v);
            auto rshp_act = std::make_shared<ov::op::v1::Reshape>(matched_out_mmi, rshp_act_c, false);

            // Split Act and W, and S tensors by NSPLIT
            auto split_axis = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
            auto split_a = std::make_shared<ov::op::v1::Split>(rshp_act, split_axis, NSPLIT);
            auto split_w = std::make_shared<ov::op::v1::Split>(matched_qweight, split_axis, NSPLIT);

            // Do the CW MM for every split
            std::vector<std::shared_ptr<ov::Node>> to_concat;
            for (std::size_t i = 0; i < NSPLIT; i++) {
                auto a_f16 = std::make_shared<ov::op::v0::Convert>(split_a->output(i), ov::element::f16);
                auto w_f16 = std::make_shared<ov::op::v0::Convert>(split_w->output(i), ov::element::f16);
                auto m_f16 = std::make_shared<ov::op::v0::MatMul>(a_f16, w_f16, false, true);
                to_concat.push_back(m_f16);
            }

            // Now concat and scale the result
            auto concat = std::make_shared<ov::op::v0::Concat>(to_concat, 0);
            auto s_f16 = std::make_shared<ov::op::v1::Multiply>(concat, matched_qcoeff);

            // Now reshape to a better shape, ReduceSum, and reshape to the right size again
            std::vector<std::size_t> rshp_ccat_v = {1, NSPLIT, 1, qweight_shape[2]};
            auto rshp_ccat_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, rshp_ccat_v);
            auto rshp_ccat = std::make_shared<ov::op::v1::Reshape>(s_f16, rshp_ccat_c, false);

            auto reduce_axis = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 1);
            auto reduce = std::make_shared<ov::op::v1::ReduceSum>(rshp_ccat, reduce_axis, true);

            auto rshp_out_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, out_shape);
            auto rshp_out = std::make_shared<ov::op::v1::Reshape>(reduce, rshp_out_c, false);

            // Convert the result to f32 to maintain the graph contracts. FIXME should be avoided
            auto out = std::make_shared<ov::op::v0::Convert>(rshp_out, ov::element::f32);

            // Now.. Reconnect the matmul readers to the new output (reducesum)
            for (auto&& r : matched_matmul->output(0).get_target_inputs()) {
                r.replace_source_output(out);
            }
            return true;  // root has changed
        }
        return false;  // did nothing here
    };
    register_matcher(std::make_shared<opp::Matcher>(qmm, "OptDQMatMulGQi"), std::move(callback));
}

// FROM:
//     ???(Act) -------------------------------------------------------->
//     Param(W) -> Convert(f16) -> Multiply -> Reshape -> Convert(f32) -> MatMul
//     Param(S) ----------------->
//
// WHERE (example):
//     Act: [  1, 1,2048]
//     W:   [512,16, 128]
//     S:   [512,16,   1]
//                                         [1,  1,128]   x
// TO:                                     [1,512,128]T  =
//                 [16,1,128]              [1,  1,512]            [16,1,512]
//     ???(Act)  -> Reshape > Split(/16) ->[to(f16) ->         ]}
//     Param(W*) -----------> Split(/16) ->[to(f16) -> MatMul >]} Concat
//                                                                 v
//     Param(S*) ---------------------------------------------> Multiply
//                                                              Reshape(1,16,1,512)
//                                                              ReduceSum(1)
//                                                              Reshape(   1,1,512)
//                                                              to(f32)
// WHERE:
//     W* : [16,512,128]
//     S* : [16,  1,512]

DQMatMulGQ2i::DQMatMulGQ2i(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qzerop = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qzerop});
    auto qsubt = opp::optional<ov::op::v1::Subtract>({qcvtw->output(0), qcvtz->output(0)});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsubt, qcoeff});
    auto qcvtm = opp::optional<ov::op::v0::Convert>({qmuls->output(0)});
    auto qreshp = opp::wrap_type<ov::op::v1::Reshape>({qcvtm, opp::any_input()});
    auto qcvtr = opp::optional<ov::op::v0::Convert>({qreshp->output(0)});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qcvtr});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_qmuls = node_to_output.at(qmuls).get_node_shared_ptr();
        std::shared_ptr<Node> matched_node_qcvtm = nullptr;
        if (node_to_output.count(qcvtm)) {
            matched_node_qcvtm = node_to_output.at(qcvtm).get_node_shared_ptr();
        }
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_node_qreshp = node_to_output.at(qreshp).get_node_shared_ptr();
        auto matched_out_mmi = node_to_output.at(qmmi);

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        auto qweight_shape = matched_qweight->output(0).get_shape();
        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();
        auto act_shape = matched_out_mmi.get_shape();
        auto out_shape = matched_node_matmul->output(0).get_shape();

        if (const auto matched_qzerop = find_matched_param(node_to_output, qzerop);
            is_group_quantized_weight(matched_qweight, matched_qzerop, qcoeff_shape, ctx.get().mm_dq_full) &&
            qweight_shape.size() == 3 && ov::element::f16 == matched_qcoeff->get_element_type() &&
            qcoeff_shape.size() == 3 && is_supported_act_rank(act_shape, ctx.get().mm_dq_full) && act_shape[0] == 1 &&
            act_shape[1] == 1 && qcoeff_shape[0] == qweight_shape[0] && qcoeff_shape[2] == 1 &&
            qcoeff_shape[1] == qweight_shape[1] && !matched_matmul->get_transpose_a() &&
            matched_matmul->get_transpose_b()) {
            if (!ctx.get().mm_dq_full) {
                // Transpose weight and coeff
                ctx.get().permute(matched_qweight, {1, 0, 2});
                ctx.get().permute(matched_qcoeff, {1, 0, 2});
                if (matched_qzerop) {
                    ctx.get().permute(matched_qzerop, {1, 0, 2});
                }

                // Add Transpose and insert it
                std::vector<std::size_t> new_transpose_order = {1, 0, 2};
                auto new_transpose_order_c =
                    std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, new_transpose_order);
                auto new_transpose = std::make_shared<ov::op::v1::Transpose>(matched_node_qmuls, new_transpose_order_c);
                if (matched_node_qcvtm) {
                    new_transpose = std::make_shared<ov::op::v1::Transpose>(matched_node_qcvtm, new_transpose_order_c);
                }
                matched_node_qreshp->input(0).replace_source_output(new_transpose);
                matched_node_qreshp->validate_and_infer_types();
                matched_matmul->validate_and_infer_types();

                const auto& matm_mul_out_shape = matched_matmul->get_output_shape(0);
                const auto& matm_mul_in_shape = matched_matmul->get_input_shape(1);
                NPUW_ASSERT(matm_mul_out_shape.back() == matm_mul_in_shape.front());
                NPUW_ASSERT(matched_matmul->get_transpose_b());
                return false;  // root hasn't changed
            }

            // Mark W closure to transpose, and transpose the respective parameter
            ctx.get().permute(matched_qweight, {1, 0, 2});

            // Also transpose S, but in a different way (see diagram above)
            ctx.get().permute(matched_qcoeff, {1, 2, 0});

            // Reshape the Act to group format
            const auto NSPLIT = qweight_shape[1];
            std::vector<std::size_t> rshp_act_v = {NSPLIT, 1, act_shape[2] / NSPLIT};
            auto rshp_act_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, rshp_act_v);
            auto rshp_act = std::make_shared<ov::op::v1::Reshape>(matched_out_mmi, rshp_act_c, false);

            // Split Act and W, and S tensors by NSPLIT
            auto split_axis = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
            auto split_a = std::make_shared<ov::op::v1::Split>(rshp_act, split_axis, NSPLIT);
            auto split_w = std::make_shared<ov::op::v1::Split>(matched_qweight, split_axis, NSPLIT);

            // Do the CW MM for every split
            std::vector<std::shared_ptr<ov::Node>> to_concat;
            for (std::size_t i = 0; i < NSPLIT; i++) {
                auto a_f16 = std::make_shared<ov::op::v0::Convert>(split_a->output(i), ov::element::f16);
                auto w_f16 = std::make_shared<ov::op::v0::Convert>(split_w->output(i), ov::element::f16);
                auto m_f16 = std::make_shared<ov::op::v0::MatMul>(a_f16, w_f16, false, true);
                to_concat.push_back(m_f16);
            }

            // Now concat and scale the result
            auto concat = std::make_shared<ov::op::v0::Concat>(to_concat, 0);
            auto scaled = std::make_shared<ov::op::v1::Multiply>(concat, matched_qcoeff);

            // Now reshape to a better shape, ReduceSum, and reshape to the right size again
            std::vector<std::size_t> rshp_ccat_v = {1, NSPLIT, 1, qweight_shape[0]};
            auto rshp_ccat_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{4}, rshp_ccat_v);
            auto rshp_ccat = std::make_shared<ov::op::v1::Reshape>(scaled, rshp_ccat_c, false);

            auto reduce_axis = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 1);
            // Make reduceSum not to keep axis because then it will convert to poolings in compiler.
            // Otherwise reduceSum will convert to the convolution which is less efficient than poolings.
            auto reduce = std::make_shared<ov::op::v1::ReduceSum>(rshp_ccat, reduce_axis, false);

            auto rshp_out_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, out_shape);
            auto rshp_out = std::make_shared<ov::op::v1::Reshape>(reduce, rshp_out_c, false);

            // Convert the result to f32 to maintain the graph contracts if required.
            std::shared_ptr<ov::Node> out = rshp_out;
            if (matched_matmul->get_element_type() == ov::element::f32) {
                out = std::make_shared<ov::op::v0::Convert>(rshp_out, ov::element::f32);
            }

            // Now.. Reconnect the matmul readers to the new output (reducesum)
            for (auto&& r : matched_matmul->output(0).get_target_inputs()) {
                r.replace_source_output(out);
            }
            return true;  // root has changed
        }
        return false;  // did nothing here
    };
    register_matcher(std::make_shared<opp::Matcher>(qmm, "OptDQMatMulGQ2i"), std::move(callback));
}

// N token case (prompt)
//
// FROM:
//     ???(Act) -------------------------------------------->
//     Param(W) -> Convert(f16|f32) -> Multiply -> Reshape -> MatMul
//     Param(S) --------------------->
//
// WHERE (example):
//     Act: [ 1,  N, 4096]
//     W:   [32,128,11008]
//     S:   [32,  1,11008]
//                                                              [1, N ,128]   x
// TO:                                                          [1,11K,128]T  =
//                 [N,32,128]                         [1,N,128] [1, N ,11K]     [32,N,11K]
//     ???(Act)  -> Reshape > Split(/32) ->[to(f16) -> Reshape ->            ]}
//     Param(W*) -----------> Split(/32) ->[to(f16) ------------> MatMul v   ]} 32xAdd
//     Param(S)  -------------Split(/32) ->[--------------------> Multiply   ]}     v
//                                                                             to(f32)
// WHERE:
//     W* : [32,11008,128]
//
// The scheme above is the split-by-groups mode (mm_dq_full) and needs a rank-3 Act. In the permute-only mode
// the Act is not changed and can also be rank 2 ([N, 4096]): W and S are permuted to [32,11008,128] and
// [32,11008,1], a Transpose is inserted before the weight Reshape, and the MatMul gets transpose_b=true.
DQMatMulGQiP::DQMatMulGQiP(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto qreshp = opp::wrap_type<ov::op::v1::Reshape>({qmuls, opp::any_input()});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qreshp});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_qmuls = node_to_output.at(qmuls).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_node_qreshp = node_to_output.at(qreshp).get_node_shared_ptr();
        auto matched_out_mmi = node_to_output.at(qmmi);

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        auto qweight_shape = matched_qweight->output(0).get_shape();
        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();
        auto act_shape = matched_out_mmi.get_shape();

        if (ov::element::i4 == matched_qweight->get_element_type() && qweight_shape.size() == 3 &&
            (ov::element::f32 == matched_qcoeff->get_element_type() ||
             ov::element::f16 == matched_qcoeff->get_element_type()) &&
            qcoeff_shape.size() == 3 && is_multi_token_act(act_shape, ctx.get().mm_dq_full) &&  // multi-token case
            qcoeff_shape[0] == qweight_shape[0] && qcoeff_shape[1] == 1 && qcoeff_shape[2] == qweight_shape[2] &&
            !matched_matmul->get_transpose_a() && !matched_matmul->get_transpose_b()) {
            if (!ctx.get().mm_dq_full) {
                // Transpose weight and coeff
                ctx.get().permute(matched_qweight, {0, 2, 1});
                ctx.get().permute(matched_qcoeff, {0, 2, 1});

                // Add Transpose and insert it
                std::vector<std::size_t> new_transpose_order = {1, 0, 2};
                auto new_transpose_order_c =
                    std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, new_transpose_order);
                auto new_transpose = std::make_shared<ov::op::v1::Transpose>(matched_node_qmuls, new_transpose_order_c);
                matched_node_qreshp->input(0).replace_source_output(new_transpose);
                matched_node_qreshp->validate_and_infer_types();

                // // Change Reshape's shape
                std::vector<std::size_t> transposed_shape = {qweight_shape[2], qweight_shape[0] * qweight_shape[1]};
                auto transposed_shape_c =
                    std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, transposed_shape);
                matched_node_qreshp->input(1).replace_source_output(transposed_shape_c);
                matched_node_qreshp->validate_and_infer_types();

                matched_matmul->set_transpose_b(true);
                matched_matmul->validate_and_infer_types();

                const auto& matm_mul_out_shape = matched_matmul->get_output_shape(0);
                const auto& matm_mul_in_shape = matched_matmul->get_input_shape(1);
                NPUW_ASSERT(matm_mul_out_shape.back() == matm_mul_in_shape.front());
                return false;  // root hasn't changed
            }

            // Mark W closure to transpose, and transpose the respective parameter
            ctx.get().permute(matched_qweight, {0, 2, 1});

            // Mark S closure to be lowered fo f16
            if (ov::element::f32 == matched_qcoeff->get_element_type()) {
                ctx.get().to_f16(matched_qcoeff);
            }

            // Reshape the Act to group format
            const auto NSPLIT = qweight_shape[0];
            std::vector<std::size_t> rshp_act_v = {act_shape[1], NSPLIT, act_shape[2] / NSPLIT};
            auto rshp_act_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, rshp_act_v);
            auto rshp_act = std::make_shared<ov::op::v1::Reshape>(matched_out_mmi, rshp_act_c, false);

            // Split Act and W, and S tensors by NSPLIT
            auto split_axis_a = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 1);
            auto split_a = std::make_shared<ov::op::v1::Split>(rshp_act, split_axis_a, NSPLIT);

            auto split_axis_w = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
            auto split_w = std::make_shared<ov::op::v1::Split>(matched_qweight, split_axis_w, NSPLIT);
            auto split_s = std::make_shared<ov::op::v1::Split>(matched_qcoeff, split_axis_w, NSPLIT);

            std::vector<std::size_t> r_a_v = {1, act_shape[1], act_shape[2] / NSPLIT};
            auto r_a_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, r_a_v);

            // Do the CW MM for every split
            std::vector<std::shared_ptr<ov::Node>> to_concat;
            for (std::size_t i = 0; i < NSPLIT; i++) {
                auto a_f16 = std::make_shared<ov::op::v0::Convert>(split_a->output(i), ov::element::f16);
                auto r_f16 = std::make_shared<ov::op::v1::Reshape>(a_f16, r_a_c, false);
                auto w_f16 = std::make_shared<ov::op::v0::Convert>(split_w->output(i), ov::element::f16);
                auto m_f16 = std::make_shared<ov::op::v0::MatMul>(r_f16, w_f16, false, true);
                auto s_f16 = std::make_shared<ov::op::v1::Multiply>(m_f16, split_s->output(i));
                to_concat.push_back(s_f16);
            }

            // Reduce via Add
            std::vector<ov::Output<ov::Node>> reduce;
            reduce.push_back(std::make_shared<ov::op::v1::Add>(to_concat[0], to_concat[1]));
            for (std::size_t i = 1; i < NSPLIT - 1; i++) {
                reduce.push_back(std::make_shared<ov::op::v1::Add>(reduce[i - 1], to_concat[i + 1]));
            }

            // Convert the result to f32 to maintain the graph contracts. FIXME should be avoided
            auto out = std::make_shared<ov::op::v0::Convert>(reduce.back(), ov::element::f32);

            // Now.. Reconnect the matmul readers to the new output (reducesum)
            for (auto&& r : matched_matmul->output(0).get_target_inputs()) {
                r.replace_source_output(out);
            }
            return true;  // root has changed
        }
        return false;  // did nothing here
    };
    register_matcher(std::make_shared<opp::Matcher>(qmm, "OptDQMatMulGQiP"), std::move(callback));
}

// N token case (prompt)
//
// FROM:
//     ???(Act) ------------------------------------------------------->
//     Param(W) -> Convert(f16|f32) -> Multiply -> Reshape -> Convert -> MatMul
//     Param(S) --------------------->
//
// WHERE (example):
//     Act: [    1, N,4096]
//     W:   [11008,32, 128]
//     S:   [11008,32,   1]
//                                                             [1, N ,128]   x
// TO:                                                         [1,11K,128]T  =
//                 [N,32,128]                        [1,N,128] [1, N ,11K]     [32,N,11K]
//     ???(Act)  -> Reshape > Split(/32) ->[to(f16) - Reshape ->            ]}
//     Param(W*) -----------> Split(/32) ->[to(f16) -----------> MatMul v   ]} 32xAdd
//     Param(S*) -----------> Split(/32) ->[-------------------> Multiply   ]}     v
//                                                                             to(f32)
// WHERE:
//     W* : [32,11008,  128]
//     S* : [32,    1,11008]
DQMatMulGQ2iP::DQMatMulGQ2iP(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qzerop = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qzerop});
    auto qsubt = opp::optional<ov::op::v1::Subtract>({qcvtw->output(0), qcvtz->output(0)});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsubt, qcoeff});
    auto qcvtm = opp::optional<ov::op::v0::Convert>({qmuls->output(0)});
    auto qreshp = opp::wrap_type<ov::op::v1::Reshape>({qcvtm, opp::any_input()});
    auto qcvtr = opp::optional<ov::op::v0::Convert>({qreshp->output(0)});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qcvtr});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_qmuls = node_to_output.at(qmuls).get_node_shared_ptr();
        std::shared_ptr<Node> matched_node_qcvtm = nullptr;
        if (node_to_output.count(qcvtm)) {
            matched_node_qcvtm = node_to_output.at(qcvtm).get_node_shared_ptr();
        }
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_node_qreshp = node_to_output.at(qreshp).get_node_shared_ptr();
        auto matched_out_mmi = node_to_output.at(qmmi);

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        auto qweight_shape = matched_qweight->output(0).get_shape();
        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();
        auto act_shape = matched_out_mmi.get_shape();

        const auto just_one = [](std::size_t a, std::size_t b) {
            return (a == 1 && b > 1) || (a > 1 && b == 1);
        };

        if (const auto matched_qzerop = find_matched_param(node_to_output, qzerop);
            is_group_quantized_weight(matched_qweight, matched_qzerop, qcoeff_shape, ctx.get().mm_dq_full) &&
            qweight_shape.size() == 3 && ov::element::f16 == matched_qcoeff->get_element_type() &&
            qcoeff_shape.size() == 3 && act_shape.size() == 3 &&
            just_one(act_shape[0], act_shape[1]) &&  // multi-token case
            qcoeff_shape[0] == qweight_shape[0] && qcoeff_shape[1] == qweight_shape[1] && qcoeff_shape[2] == 1 &&
            !matched_matmul->get_transpose_a() && matched_matmul->get_transpose_b()) {
            if (!ctx.get().mm_dq_full) {
                // Transpose weight and coeff
                ctx.get().permute(matched_qweight, {1, 0, 2});
                ctx.get().permute(matched_qcoeff, {1, 0, 2});
                if (matched_qzerop) {
                    ctx.get().permute(matched_qzerop, {1, 0, 2});
                }

                // Add Transpose and insert it
                std::vector<std::size_t> new_transpose_order = {1, 0, 2};
                auto new_transpose_order_c =
                    std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, new_transpose_order);
                auto new_transpose = std::make_shared<ov::op::v1::Transpose>(matched_node_qmuls, new_transpose_order_c);
                if (matched_node_qcvtm) {
                    new_transpose = std::make_shared<ov::op::v1::Transpose>(matched_node_qcvtm, new_transpose_order_c);
                }
                matched_node_qreshp->input(0).replace_source_output(new_transpose);
                matched_node_qreshp->validate_and_infer_types();
                matched_matmul->validate_and_infer_types();

                const auto& matm_mul_out_shape = matched_matmul->get_output_shape(0);
                const auto& matm_mul_in_shape = matched_matmul->get_input_shape(1);
                NPUW_ASSERT(matm_mul_out_shape.back() == matm_mul_in_shape.front());
                NPUW_ASSERT(matched_matmul->get_transpose_b());
                return false;  // root hasn't changed
            }

            // Mark W closure to transpose, and transpose the respective parameter
            ctx.get().permute(matched_qweight, {1, 0, 2});

            // Also transpose S, but in a different way (see diagram above)
            ctx.get().permute(matched_qcoeff, {1, 2, 0});

            // Select proper activation shape
            std::size_t act_dim = act_shape[0] > act_shape[1] ? 0 : 1;

            // Reshape the Act to group format
            const auto NSPLIT = qweight_shape[1];
            std::vector<std::size_t> rshp_act_v = {act_shape[act_dim], NSPLIT, act_shape[2] / NSPLIT};
            auto rshp_act_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, rshp_act_v);
            auto rshp_act = std::make_shared<ov::op::v1::Reshape>(matched_out_mmi, rshp_act_c, false);

            // Split Act and W, and S tensors by NSPLIT
            auto split_axis_a = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 1);
            auto split_a = std::make_shared<ov::op::v1::Split>(rshp_act, split_axis_a, NSPLIT);

            auto split_axis_w = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
            auto split_w = std::make_shared<ov::op::v1::Split>(matched_qweight, split_axis_w, NSPLIT);
            auto split_s = std::make_shared<ov::op::v1::Split>(matched_qcoeff, split_axis_w, NSPLIT);

            std::vector<std::size_t> r_a_v = {1, act_shape[act_dim], act_shape[2] / NSPLIT};
            auto r_a_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, r_a_v);

            // Do the CW MM for every split
            std::vector<std::shared_ptr<ov::Node>> to_concat;
            for (std::size_t i = 0; i < NSPLIT; i++) {
                auto a_f16 = std::make_shared<ov::op::v0::Convert>(split_a->output(i), ov::element::f16);
                auto r_f16 = std::make_shared<ov::op::v1::Reshape>(a_f16, r_a_c, false);
                auto w_f16 = std::make_shared<ov::op::v0::Convert>(split_w->output(i), ov::element::f16);
                auto m_f16 = std::make_shared<ov::op::v0::MatMul>(r_f16, w_f16, false, true);
                auto s_f16 = std::make_shared<ov::op::v1::Multiply>(m_f16, split_s->output(i));
                to_concat.push_back(s_f16);
            }

            // Reduce via Add
            std::vector<ov::Output<ov::Node>> reduce;
            reduce.push_back(std::make_shared<ov::op::v1::Add>(to_concat[0], to_concat[1]));
            for (std::size_t i = 1; i < NSPLIT - 1; i++) {
                reduce.push_back(std::make_shared<ov::op::v1::Add>(reduce[i - 1], to_concat[i + 1]));
            }

            ov::Output<ov::Node> out = reduce.back();
            if (matched_matmul->output(0).get_element_type() == ov::element::f32) {
                // Convert the result to f32 to maintain the graph contracts, if needed
                out = std::make_shared<ov::op::v0::Convert>(out, ov::element::f32);
            }

            if (act_shape[0] > act_shape[1]) {
                std::vector<std::size_t> new_out_size = {act_shape[0], act_shape[1], qweight_shape[0]};
                auto new_out_shape =
                    std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, new_out_size);
                out = std::make_shared<ov::op::v1::Reshape>(out, new_out_shape, false);
            }

            // Now.. Reconnect the matmul readers to the new output (reducesum)
            for (auto&& r : matched_matmul->output(0).get_target_inputs()) {
                r.replace_source_output(out);
            }
            return true;  // root has changed
        }
        return false;  // did nothing here
    };
    register_matcher(std::make_shared<opp::Matcher>(qmm, "OptDQMatMulGQ2iP"), std::move(callback));
}

////////////////////////////////////////////////////////////////////////////////
// Parallel matmuls
// Identifies this pattern
//
// Multiply -----------------------------------> MatMul
// Param(W) -> to(f32) -> Multiply -> Reshape ->
// Param(S) ------------>

DQParMMGQ::DQParMMGQ(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto qreshp = opp::wrap_type<ov::op::v1::Reshape>({qmuls, opp::any_input()});
    auto qmmi = opp::wrap_type<ov::op::v1::Multiply>({opp::any_input(), opp::any_input()});
    auto qcvtr = opp::optional<ov::op::v0::Convert>({qreshp->output(0)});
    auto qcvtm = opp::optional<ov::op::v0::Convert>({qmmi->output(0)});
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qcvtm, qcvtr});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto w_param =
            std::static_pointer_cast<ov::op::v0::Parameter>(node_to_output.at(qweight).get_node_shared_ptr());
        auto s_param = std::static_pointer_cast<ov::op::v0::Parameter>(node_to_output.at(qcoeff).get_node_shared_ptr());
        auto matmul = std::static_pointer_cast<ov::op::v0::MatMul>(node_to_output.at(qmm).get_node_shared_ptr());

        auto qmmi_shape = node_to_output.at(qmm).get_shape();

        if (qmmi_shape.size() != 3 || qmmi_shape[0] != 1) {
            // Not handling such cases
            return false;
        }

        if (!ctx.get().is_closure(w_param) || !ctx.get().is_closure(s_param)) {
            // Only closures can be concatenated. Function inputs stay unchanged.
            return false;
        }

        if (!matmul->get_transpose_a() && !matmul->get_transpose_b()) {
            ctx.get().register_parallel_matmul(
                node_to_output.at(qmmi),
                2,
                Context::DQParMM{std::move(w_param), std::move(s_param), std::move(matmul)});
        } else if (!matmul->get_transpose_a() && matmul->get_transpose_b()) {
            ctx.get().register_parallel_matmul(
                node_to_output.at(qmmi),
                0,
                Context::DQParMM{std::move(w_param), std::move(s_param), std::move(matmul)});
        }
        return false;  // no change here
    };
    register_matcher(std::make_shared<opp::Matcher>(qmm, "OptDQParMMGQ"), std::move(callback));
}

void mergeParallelMatMuls(const std::shared_ptr<ov::Model>& m, Context& ctx) {
    for (auto&& mul_to_mms : ctx.par_dq_mms) {
        auto& parallel_matmuls = mul_to_mms.second;
        if (parallel_matmuls.size() < 2) {
            continue;
        }
        ov::Output<ov::Node> orig_multiply;

        std::size_t axis_to_concat = -1;
        std::tie(orig_multiply, axis_to_concat) = mul_to_mms.first;

        const ov::Shape orig_act_shape = orig_multiply.get_shape();

        if (!util::is_set(axis_to_concat, ctx.pmm_dims)) {
            LOG_VERB("Parallel MatMuls found, but fusion over dim " << axis_to_concat << " is not enabled");
            continue;
        }

        const auto& first_w = parallel_matmuls[0].w;
        const auto& first_s = parallel_matmuls[0].s;
        ov::ParameterVector old_w, old_s;
        bool all_ok = true;
        for (auto&& dqmm : parallel_matmuls) {
            if (first_w->get_shape().size() != dqmm.w->get_shape().size() ||
                first_s->get_shape().size() != dqmm.s->get_shape().size() ||
                dqmm.w->get_shape().size() != dqmm.s->get_shape().size()) {
                all_ok = false;
                break;
            }
            for (std::size_t d = 0u; d < first_w->get_shape().size(); d++) {
                if (d != axis_to_concat && (first_w->get_shape()[d] != dqmm.w->get_shape()[d] ||
                                            first_s->get_shape()[d] != dqmm.s->get_shape()[d])) {
                    all_ok = false;
                    break;
                }
            }
            old_w.push_back(dqmm.w);
            old_s.push_back(dqmm.s);
        }
        if (!all_ok) {
            continue;
        }
        auto new_w = ctx.concat(std::move(old_w), axis_to_concat);
        auto new_s = ctx.concat(std::move(old_s), axis_to_concat);
        auto new_cvt = std::make_shared<ov::op::v0::Convert>(new_w, new_s->get_element_type());

        std::shared_ptr<ov::Node> new_mul = std::make_shared<ov::op::v1::Multiply>(new_cvt, new_s);
        if ((new_s->get_element_type() == ov::element::f16) && (orig_multiply.get_element_type() == ov::element::f32)) {
            new_mul = std::make_shared<ov::op::v0::Convert>(new_mul, ov::element::f32);
        }
        auto new_w_shape = new_w->get_shape();

        using S = std::vector<std::size_t>;
        S new_rshp_v;
        if (axis_to_concat == 2) {
            new_rshp_v = S{new_w_shape[0] * new_w_shape[1], new_w_shape[2]};
        } else if (axis_to_concat == 0) {
            new_rshp_v = S{new_w_shape[0], new_w_shape[1] * new_w_shape[2]};
        } else {
            NPUW_ASSERT(false);
        }
        auto new_rshp_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, new_rshp_v);
        auto new_rshp = std::make_shared<ov::op::v1::Reshape>(new_mul, new_rshp_c, false);

        // Transpose input_b if concat was done by 0th axis (meaning the original MM's input_b were also transposed)
        auto new_mm = std::make_shared<ov::op::v0::MatMul>(orig_multiply, new_rshp, false, (axis_to_concat == 0));

        // Create new slices & reconnect matmuls
        // FIXME: use zip
        std::size_t offset = 0u;
        for (std::size_t i = 0u; i < parallel_matmuls.size(); i++) {
            auto this_orig_wshape = parallel_matmuls[i].w->get_shape();
            auto this_slice_start =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, S{0, 0, offset});
            auto this_slice_end = std::make_shared<ov::op::v0::Constant>(
                ov::element::i32,
                ov::Shape{3},
                S{1, orig_act_shape[1], offset + this_orig_wshape[axis_to_concat]});
            auto this_slice_step = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, S{1, 1, 1});
            auto this_slice =
                std::make_shared<ov::op::v8::Slice>(new_mm, this_slice_start, this_slice_end, this_slice_step);

            // redirect the original matmul's readers to the slice
            for (auto&& r : parallel_matmuls[i].mm->output(0).get_target_inputs()) {
                r.replace_source_output(this_slice);
            }
            offset += this_orig_wshape[axis_to_concat];
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// Head/tail (Gather + Vocab)

// Identify a Gather+DQ Asym CW MatMul pattern, lift Gather up
// Note: this pattern is applied on the full model before any partitioning
DQLiftGatherAsymCW::DQLiftGatherAsymCW() {
    auto qweight = opp::wrap_type<ov::op::v0::Constant>();
    auto qzerop = opp::wrap_type<ov::op::v0::Constant>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Constant>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qzerop});
    auto qshiftw = opp::optional<ov::op::v1::Subtract>({qcvtw->output(0), opp::any_input()}, is_subtract_128);
    auto qshiftz = opp::optional<ov::op::v1::Subtract>({qcvtz->output(0), opp::any_input()}, is_subtract_128);
    auto qsubz = opp::wrap_type<ov::op::v1::Subtract>({qshiftw, qshiftz});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsubz, qcoeff});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qmuls});

    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({qcvtm, cvtids, opp::any_input()});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        // Create new gathers on W, Z, and S respectively
        auto matched_out_w = node_to_output.at(qweight);
        auto matched_out_z = node_to_output.at(qzerop);
        auto matched_out_s = node_to_output.at(qcoeff);
        auto matched_out_ids = uat::_(node_to_output).at_or_at(cvtids, pids);
        const auto& matched_out_gather = node_to_output.at(gather);

        const bool has_weight_shift = node_to_output.count(qshiftw) != 0;
        const bool has_zeropoint_shift = node_to_output.count(qshiftz) != 0;
        if (has_weight_shift != has_zeropoint_shift) {
            return false;
        }
        // Replicate the compute part
        auto gather_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
        auto new_g_w = std::make_shared<ov::op::v8::Gather>(matched_out_w, matched_out_ids, gather_c);
        auto new_g_z = std::make_shared<ov::op::v8::Gather>(matched_out_z, matched_out_ids, gather_c);
        auto new_g_s = std::make_shared<ov::op::v8::Gather>(matched_out_s, matched_out_ids, gather_c);

        auto new_cvt_w = std::make_shared<ov::op::v0::Convert>(new_g_w, ov::element::f16);
        auto new_cvt_z = std::make_shared<ov::op::v0::Convert>(new_g_z, ov::element::f16);
        std::shared_ptr<ov::Node> dequantized_w = new_cvt_w;
        std::shared_ptr<ov::Node> dequantized_z = new_cvt_z;
        if (has_weight_shift && has_zeropoint_shift) {
            auto shift = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {128.0f});
            auto shifted_w = std::make_shared<ov::op::v1::Subtract>(new_cvt_w, shift);
            auto shifted_z = std::make_shared<ov::op::v1::Subtract>(new_cvt_z, shift);
            ov::copy_runtime_info(node_to_output.at(qshiftw).get_node_shared_ptr(), shifted_w);
            ov::copy_runtime_info(node_to_output.at(qshiftz).get_node_shared_ptr(), shifted_z);
            shifted_w->get_rt_info()[ov::npuw::NPUW_SUB128_SHIFT_RT_INFO] = true;
            shifted_z->get_rt_info()[ov::npuw::NPUW_SUB128_SHIFT_RT_INFO] = true;
            dequantized_w = shifted_w;
            dequantized_z = shifted_z;
        }
        auto new_sub = std::make_shared<ov::op::v1::Subtract>(dequantized_w, dequantized_z);
        auto new_mul = std::make_shared<ov::op::v1::Multiply>(new_sub, new_g_s);
        auto new_out = std::make_shared<ov::op::v0::Convert>(new_mul, ov::element::f32);

        // Reconnect old gather readers to the new Multiply
        for (auto&& r : matched_out_gather.get_target_inputs()) {
            r.replace_source_output(new_out);
        }
        return true;  // root was changed
    };
    register_matcher(std::make_shared<opp::Matcher>(gather, "DQGatherAsymCW"), std::move(callback));
}

// Identify a Gather+DQ Sym CW MatMul pattern, lift Gather up
// Note: this pattern is applied on the full model before any partitioning
DQLiftGatherSymCW::DQLiftGatherSymCW() {
    auto qweight = opp::wrap_type<ov::op::v0::Constant>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Constant>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto qcvtm = opp::optional<ov::op::v0::Convert>({qmuls->output(0)});

    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({qcvtm, cvtids, opp::any_input()});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_out_w = node_to_output.at(qweight);
        auto matched_out_s = node_to_output.at(qcoeff);
        auto matched_out_ids = uat::_(node_to_output).at_or_at(cvtids, pids);
        const auto& matched_out_gather = node_to_output.at(gather);

        // Create new gathers on W and S, connect respectively
        auto new_cvt_w = std::make_shared<ov::op::v0::Convert>(matched_out_w, ov::element::f16);
        auto gather_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
        auto new_g_w = std::make_shared<ov::op::v8::Gather>(new_cvt_w, matched_out_ids, gather_c);
        auto new_scale_out = matched_out_s;

        if (matched_out_s.get_element_type() != ov::element::f16) {
            new_scale_out = std::make_shared<ov::op::v0::Convert>(matched_out_s, ov::element::f16);
        }

        auto new_g_s = std::make_shared<ov::op::v8::Gather>(new_scale_out, matched_out_ids, gather_c);
        auto new_mul = std::make_shared<ov::op::v1::Multiply>(new_g_w, new_g_s);

        // Handle case with non-f16 scale
        if (matched_out_s.get_element_type() != ov::element::f16) {
            auto new_out = std::make_shared<ov::op::v0::Convert>(new_mul, matched_out_s.get_element_type());

            NPUW_ASSERT(node_to_output.find(qcvtm) == node_to_output.end());

            // Reconnect old gather readers to the new Convert
            for (auto&& r : matched_out_gather.get_target_inputs()) {
                r.replace_source_output(new_out);
            }

            return true;  // root was changed
        }

        auto new_out = std::make_shared<ov::op::v0::Convert>(new_mul, ov::element::f32);
        // Reconnect old gather readers to the new Multiply
        for (auto&& r : matched_out_gather.get_target_inputs()) {
            r.replace_source_output(new_out);
        }

        return true;  // root was changed
    };
    register_matcher(std::make_shared<opp::Matcher>(gather, "DQGatherSymCW"), std::move(callback));
}

// FIXME: this is mostly a workaround pattern for the partitioning
DQLiftGatherCW::DQLiftGatherCW() {
    auto qweight = opp::wrap_type<ov::op::v0::Constant>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});

    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({qcvtw, cvtids, opp::any_input()});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_out_w = node_to_output.at(qweight);
        auto matched_out_ids = uat::_(node_to_output).at_or_at(cvtids, pids);
        const auto& matched_out_gather = node_to_output.at(gather);

        // Create new gathers on W, connect respectively
        auto new_cvt_w = std::make_shared<ov::op::v0::Convert>(matched_out_w, ov::element::f16);
        auto gather_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
        auto new_g_w = std::make_shared<ov::op::v8::Gather>(new_cvt_w, matched_out_ids, gather_c);

        auto new_out = std::make_shared<ov::op::v0::Convert>(new_g_w, ov::element::f32);
        // Reconnect old gather readers to the new Convert
        for (auto&& r : matched_out_gather.get_target_inputs()) {
            r.replace_source_output(new_out);
        }

        return true;  // root was changed
    };
    register_matcher(std::make_shared<opp::Matcher>(gather, "DQGatherCW"), std::move(callback));
}

// Identify a Gather+DQ GQ MatMul pattern (only a u2 zero point is optional), lift Gather up
// Note(1): this pattern is applied on the full model before any partitioning
// Note(2): here's a difference, the new lifted Gathers stay behind Convert(W) & Convert(Z)
DQLiftGatherSymGQ::DQLiftGatherSymGQ() {
    auto qweight = opp::wrap_type<ov::op::v0::Constant>();
    auto qzerop = opp::wrap_type<ov::op::v0::Constant>(opp::type_matches(ov::element::u2));
    auto qcoeff = opp::wrap_type<ov::op::v0::Constant>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qzerop});
    auto qsubz = opp::optional<ov::op::v1::Subtract>({qcvtw->output(0), qcvtz->output(0)});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsubz, qcoeff});
    auto qreshp = opp::wrap_type<ov::op::v1::Reshape>({qmuls, opp::any_input()});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qreshp});

    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({qcvtm, cvtids, opp::any_input()});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        // Create new gathers on W and S respectively
        auto matched_out_w = node_to_output.at(qweight);
        auto matched_out_s = node_to_output.at(qcoeff);
        auto matched_out_ids = uat::_(node_to_output).at_or_at(cvtids, pids);
        const auto& matched_out_gather = node_to_output.at(gather);

        auto matched_gather_shape = matched_out_gather.get_shape();

        // Replicate the compute part
        auto new_cvt_w = std::make_shared<ov::op::v0::Convert>(matched_out_w, ov::element::f16);

        auto gather_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
        auto new_g_w = std::make_shared<ov::op::v8::Gather>(new_cvt_w, matched_out_ids, gather_c);
        auto new_g_s = std::make_shared<ov::op::v8::Gather>(matched_out_s, matched_out_ids, gather_c);

        std::shared_ptr<ov::Node> new_dq = new_g_w;
        if (node_to_output.count(qzerop)) {
            const auto matched_out_z = node_to_output.at(qzerop);
            std::shared_ptr<ov::Node> new_z = std::make_shared<ov::op::v0::Convert>(matched_out_z, ov::element::f16);
            // A zero point broadcast over the vocab rows (a scalar or a single row) has no rows to gather
            if (matched_out_z.get_shape().size() == matched_out_w.get_shape().size() &&
                matched_out_z.get_shape()[0] == matched_out_w.get_shape()[0]) {
                new_z = std::make_shared<ov::op::v8::Gather>(new_z, matched_out_ids, gather_c);
            }
            new_dq = std::make_shared<ov::op::v1::Subtract>(new_g_w, new_z);
        }
        auto new_mul = std::make_shared<ov::op::v1::Multiply>(new_dq, new_g_s);

        auto new_rshp_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                 ov::Shape{matched_gather_shape.size()},
                                                                 matched_gather_shape);
        auto new_reshape = std::make_shared<ov::op::v1::Reshape>(new_mul, new_rshp_c, false);

        auto new_out = std::make_shared<ov::op::v0::Convert>(new_reshape, ov::element::f32);

        // Reconnect old gather readers to the new Multiply
        for (auto&& r : matched_out_gather.get_target_inputs()) {
            r.replace_source_output(new_out);
        }
        return true;  // root was changed
    };
    register_matcher(std::make_shared<opp::Matcher>(gather, "DQGatherSymGQ"), std::move(callback));
}

ConvertDQVocab::ConvertDQVocab(Context::Ref ctx) {
    const auto weight = opp::wrap_type<ov::op::v0::Parameter>(opp::type_matches(ov::element::u8));
    const auto zerop = opp::wrap_type<ov::op::v0::Parameter>(opp::type_matches(ov::element::u8));
    const auto weight_convert = opp::wrap_type<ov::op::v0::Convert>({weight});
    const auto zerop_convert = opp::wrap_type<ov::op::v0::Convert>({zerop});
    const auto weight_shift = opp::wrap_type<ov::op::v1::Subtract>({weight_convert, opp::any_input()}, is_subtract_128);
    const auto zerop_shift = opp::wrap_type<ov::op::v1::Subtract>({zerop_convert, opp::any_input()}, is_subtract_128);
    const auto dequantized = opp::wrap_type<ov::op::v1::Subtract>({weight_shift, zerop_shift});

    auto callback = [=](ov::pass::pattern::Matcher& matcher) {
        const auto& values = matcher.get_pattern_value_map();
        for (const auto& convert : {weight_convert, zerop_convert}) {
            const auto type = values.at(convert).get_element_type();
            if (type != ov::element::f16 && type != ov::element::f32) {
                return false;
            }
        }

        for (const auto& shift : {weight_shift, zerop_shift}) {
            const auto matched_shift = values.at(shift).get_node_shared_ptr();
            const auto convert = matched_shift->input_value(0).get_node_shared_ptr();
            const auto source = ov::as_type_ptr<ov::op::v0::Parameter>(convert->input_value(0).get_node_shared_ptr());
            OPENVINO_ASSERT(source, "ConvertDQVocab source must be a parameter");
            auto shifted = ctx.get().subtract_128(source);
            // after this we have: i8 derived Parameter -> Convert -> Subtract(128) -> outer Subtract
            convert->input(0).replace_source_output(shifted);
            // after this we have: i8 derived Parameter -> Convert -> outer Subtract
            ov::replace_node(matched_shift, convert);
        }
        return true;
    };
    register_matcher(std::make_shared<opp::Matcher>(dequantized, "ConvertDQVocab"), std::move(callback));
}

// This is a companion to DQLiftGatherAsymCW step. This pass runs if
// the respective block (mainly, a head) was turned a function
// (e.g. with FUNCALL_FOR_ALL) As in this case the DQUnpackDictMatMulCWu
// compile-time converts asymmetric MM to fp16, do the same thing here
DQUnpackDictGatheru::DQUnpackDictGatheru(Context::Ref ctx) {
    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});

    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qzerop = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qgthrw = opp::wrap_type<ov::op::v8::Gather>({qweight, cvtids, opp::any_input()});
    auto qgthrz = opp::wrap_type<ov::op::v8::Gather>({qzerop, cvtids, opp::any_input()});
    auto qgthrs = opp::wrap_type<ov::op::v8::Gather>({qcoeff, cvtids, opp::any_input()});

    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qgthrw});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qgthrz});
    auto qsubz = opp::wrap_type<ov::op::v1::Subtract>({qcvtw, qcvtz});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsubz, qgthrs});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qmuls});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qzerop = node_to_output.at(qzerop).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_out_ids = uat::_(node_to_output).at_or_at(cvtids, pids);
        auto matched_node_cvt = node_to_output.at(qcvtm).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qzerop = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qzerop);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);

        // Strip down the DQ subgraph, replace the original Q-ed closure tensor with unpacked fp16
        auto new_wi = ctx.get().unpack(matched_qweight, matched_qzerop, matched_qcoeff, ov::element::f16);
        auto w_shape = matched_node_qweight->get_shape();
        auto new_w_shape = new_wi->get_shape();
        std::shared_ptr<ov::Node> gather_in = new_wi;
        if (new_w_shape.size() == 2 && w_shape.size() == 3) {
            NPUW_ASSERT(new_w_shape[0] == w_shape[0] && w_shape[1] * w_shape[2] == new_w_shape[1]);
            auto new_const = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, w_shape);
            gather_in = std::make_shared<ov::op::v1::Reshape>(new_wi, new_const, false);
        }
        NPUW_ASSERT(gather_in);

        auto gather_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
        auto new_g = std::make_shared<ov::op::v8::Gather>(gather_in, matched_out_ids, gather_c);
        matched_node_cvt->input(0).replace_source_output(new_g);

        return true;  // root has changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qcvtm, "DQDictGatheru"), std::move(callback));
}

// This is a follow-up to DQLiftGatherSymGQ step, which happens if the respective
// block (mainly, a head) was turned a function (e.g. with FUNCALL_FOR_ALL)
DQUnpackDictGatherGQi::DQUnpackDictGatherGQi(Context::Ref ctx) {
    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});

    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qgthrw = opp::wrap_type<ov::op::v8::Gather>({qweight, cvtids, opp::any_input()});
    auto qgthrs = opp::wrap_type<ov::op::v8::Gather>({qcoeff, cvtids, opp::any_input()});

    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qgthrw});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qgthrs});
    auto qrshp = opp::wrap_type<ov::op::v1::Reshape>({qmuls, opp::any_input()});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qrshp});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_out_ids = uat::_(node_to_output).at_or_at(cvtids, pids);
        auto matched_node_cvt = node_to_output.at(qcvtm).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);

        // Strip down the DQ subgraph, replace the original Q-ed closure tensor with unpacked fp16
        auto new_wi = ctx.get().unpack(matched_qweight, matched_qcoeff, ov::element::f16);

        auto gather_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, 0);
        auto new_g = std::make_shared<ov::op::v8::Gather>(new_wi, matched_out_ids, gather_c);
        matched_node_cvt->input(0).replace_source_output(new_g);

        return true;  // root has changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qcvtm, "DQDictGatherGQu"), std::move(callback));
}

namespace {

// The ids feeding a vocab Gather may come guarded by a Minimum(N-1, Maximum(-N, ids))
// clamp instead of straight from the Parameter. The HostGather* passes below all feed
// their host-side gather from that Parameter, so the clamp is folded away and
// util::gather() saturates into the same range in its place. The pattern therefore has
// to look through the clamp, and the callback has to confirm it really is that clamp -
// folding away a guard with any other bound would change results.
struct IdClamp {
    std::shared_ptr<ov::Node> maxids, minids;
};

IdClamp id_clamp(const std::shared_ptr<ov::Node>& ids) {
    auto maxids = opp::optional<ov::op::v1::Maximum>({ids, opp::any_input()});
    auto minids = opp::optional<ov::op::v1::Minimum>({maxids, opp::any_input()});
    return {maxids, minids};
}

bool id_clamp_ok(const ov::pass::pattern::PatternValueMap& m,
                 const IdClamp& clamp,
                 const ov::Output<ov::Node>& gather) {
    const auto vocab_size = static_cast<int64_t>(gather.get_node_shared_ptr()->get_input_shape(0)[0]);
    auto bound_is = [&](const std::shared_ptr<ov::Node>& pattern_node, int64_t expected) {
        const auto iter = m.find(pattern_node);
        if (iter == m.end()) {
            return true;
        }
        for (auto&& in : iter->second.get_node_shared_ptr()->input_values()) {
            const auto bound = ov::as_type_ptr<ov::op::v0::Constant>(in.get_node_shared_ptr());
            if (bound && ov::shape_size(bound->get_shape()) == 1 && bound->cast_vector<int64_t>()[0] == expected) {
                return true;
            }
        }
        return false;
    };
    return bound_is(clamp.maxids, -vocab_size) && bound_is(clamp.minids, vocab_size - 1);
}

}  // anonymous namespace

// This is a companion to DQLiftGatherAsymCW step. This pass runs if
// the respective block (mainly, a head) was turned a function
// (e.g. with FUNCALL_FOR_ALL) As in this case the HostGatherQuant
// compile-time converts asymmetric MM to fp16, do the same thing here
// Overall it's a combination of DQUnpackDictGather and HostGather
// but we do unpack and gather in the runtime.
template <typename WType>
HostGatherQuantAsymm<WType>::HostGatherQuantAsymm(Context::Ref ctx, bool verify_only) {
    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto ids = id_clamp(cvtids);

    auto qweight = opp::wrap_type<WType>();
    auto qzerop = opp::wrap_type<WType>();
    auto qcoeff = opp::wrap_type<WType>();
    auto qgthrw = opp::wrap_type<ov::op::v8::Gather>({qweight, ids.minids, opp::any_input()});
    auto qgthrz = opp::wrap_type<ov::op::v8::Gather>({qzerop, ids.minids, opp::any_input()});
    auto qgthrs = opp::wrap_type<ov::op::v8::Gather>({qcoeff, ids.minids, opp::any_input()});

    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qgthrw});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qgthrz});
    auto qshiftw = opp::optional<ov::op::v1::Subtract>({qcvtw->output(0), opp::any_input()}, is_subtract_128);
    auto qshiftz = opp::optional<ov::op::v1::Subtract>({qcvtz->output(0), opp::any_input()}, is_subtract_128);
    auto qsubz = opp::wrap_type<ov::op::v1::Subtract>({qshiftw, qshiftz});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsubz, qgthrs});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qmuls});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        const auto& matched_out_mul = node_to_output.at(qmuls);
        auto out_shape = matched_out_mul.get_shape();

        const bool has_weight_shift = node_to_output.count(qshiftw) != 0;
        const bool has_zeropoint_shift = node_to_output.count(qshiftz) != 0;
        if (has_weight_shift != has_zeropoint_shift) {
            return false;
        }
        if (out_shape.size() != 3 && out_shape.size() != 4) {
            return false;
        }

        if (!id_clamp_ok(node_to_output, ids, node_to_output.at(qgthrw))) {
            return false;
        }

        // shape=3 == CW model, 1 x N x Hs
        // shape=4 == GQ model, 1 x G x(N/G) x Hs
        // were Hs = hidden size, G is # of groups, N is the prompt size.
        auto out_len = out_shape.size() == 3 ? out_shape[2] : out_shape[2] * out_shape[3];

        auto sole_reader = [](ov::Output<ov::Node> out) {
            const auto readers = out.get_target_inputs();
            NPUW_ASSERT(readers.size() >= 1);
            return readers.begin()->get_node();
        };

        if (out_len >= MIN_HOST_GATHER_HIDDEN_SIZE &&
            (matched_out_mul.get_target_inputs().size() > 1 ||
             ov::is_type<ov::op::v0::Convert>(sole_reader(matched_out_mul)))) {
            if (verify_only) {
                // No transformations needed, just set dummy QuantizedGather
                ctx.get().params_to_quant_gather_unpack = Context::QuantizedGather{};
                return false;  // root hasn't changed
            }
            auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
            auto matched_node_qzerop = node_to_output.at(qzerop).get_node_shared_ptr();
            auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
            auto matched_node_ids = node_to_output.at(pids).get_node_shared_ptr();
            auto matched_node_cvt = node_to_output.at(qcvtm).get_node_shared_ptr();

            auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
            auto matched_qzerop = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qzerop);
            auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
            auto matched_ids = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_ids);

            const bool use_sub128 = has_weight_shift && has_zeropoint_shift;
            const bool weight_is_sub128 = use_sub128 && matched_qweight->get_element_type() == ov::element::u8;
            const bool zerop_is_sub128 = use_sub128 && matched_qzerop->get_element_type() == ov::element::u8;
            if (weight_is_sub128 != zerop_is_sub128) {
                return false;
            }
            auto host_weight = matched_qweight;
            auto host_zerop = matched_qzerop;
            if (weight_is_sub128) {
                host_weight = ctx.get().subtract_128(matched_qweight);
                host_zerop = ctx.get().subtract_128(matched_qzerop);
            }

            // Strip down the DQ subgraph, replace the original Q-ed closure tensor with future- unpacked and gathered
            // fp16
            auto new_wi = ctx.get().host_gather_unpack_quant(matched_ids,
                                                             host_weight,
                                                             host_zerop,
                                                             matched_qcoeff,
                                                             ov::element::f16);
            matched_node_cvt->input(0).replace_source_output(new_wi);

            matched_node_cvt->validate_and_infer_types();

            return true;  // root has changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qcvtm, "HostGatherQuantAsymm"), std::move(callback));
}

template class HostGatherQuantAsymm<ov::op::v0::Parameter>;
template class HostGatherQuantAsymm<ov::op::v0::Constant>;

// This is a follow-up to DQLiftGatherSymGQ step, which happens if the respective
// block (mainly, a head) was turned a function (e.g. with FUNCALL_FOR_ALL)
// Overall it's a combination of DQUnpackDictGatherGQi and HostGatherDQ
// but we do unpack and gather in the runtime.
template <typename WType>
HostGatherQuantSymm<WType>::HostGatherQuantSymm(Context::Ref ctx, bool verify_only) {
    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto ids = id_clamp(cvtids);

    auto qweight = opp::wrap_type<WType>();
    auto qcoeff = opp::wrap_type<WType>();
    auto qgthrw = opp::wrap_type<ov::op::v8::Gather>({qweight, ids.minids, opp::any_input()});
    auto qgthrs = opp::wrap_type<ov::op::v8::Gather>({qcoeff, ids.minids, opp::any_input()});

    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qgthrw});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qgthrs});
    auto qrshp = opp::wrap_type<ov::op::v1::Reshape>({qmuls, opp::any_input()});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qrshp});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        const auto& matched_out_mul = node_to_output.at(qmuls);
        auto out_shape = matched_out_mul.get_shape();

        if (out_shape.size() != 3 && out_shape.size() != 4) {
            return false;
        }

        if (!id_clamp_ok(node_to_output, ids, node_to_output.at(qgthrw))) {
            return false;
        }

        // shape=3 == CW model, 1 x N x Hs
        // shape=4 == GQ model, 1 x G x(N/G) x Hs
        // were Hs = hidden size, G is # of groups, N is the prompt size.
        auto out_len = out_shape.size() == 3 ? out_shape[2] : out_shape[2] * out_shape[3];

        const auto& matched_out_qweight = node_to_output.at(qweight);
        const auto& matched_out_reshape = node_to_output.at(qweight);
        auto qweight_type = matched_out_qweight.get_element_type();

        auto sole_reader = [](ov::Output<ov::Node> out) {
            const auto readers = out.get_target_inputs();
            NPUW_ASSERT(readers.size() >= 1);
            return readers.begin()->get_node();
        };

        if (out_len >= MIN_HOST_GATHER_HIDDEN_SIZE &&
            (qweight_type == ov::element::i4 || qweight_type == ov::element::i8 ||
             qweight_type == ov::element::f8e4m3 || qweight_type == ov::element::f8e5m2 ||
             qweight_type == ov::element::f8e8m0) &&
            (matched_out_reshape.get_target_inputs().size() > 1 ||
             ov::is_type<ov::op::v0::Convert>(sole_reader(matched_out_reshape)))) {
            if (verify_only) {
                // No transformations needed, just set dummy QuantizedGather
                ctx.get().params_to_quant_gather_unpack = Context::QuantizedGather{};
                return false;  // root hasn't changed
            }
            auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
            auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
            auto matched_node_ids = node_to_output.at(pids).get_node_shared_ptr();
            auto matched_node_cvt = node_to_output.at(qcvtm).get_node_shared_ptr();

            auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
            auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
            auto matched_ids = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_ids);

            // Strip down the DQ subgraph, replace the original Q-ed closure tensor with unpacked fp16
            auto new_wi = ctx.get().host_gather_unpack_quant(matched_ids,
                                                             matched_qweight,
                                                             matched_qcoeff,
                                                             nullptr,
                                                             ov::element::f16);
            matched_node_cvt->input(0).replace_source_output(new_wi);

            matched_node_cvt->validate_and_infer_types();

            return true;  // root has changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qcvtm, "HostGatherQuantSymm"), std::move(callback));
}

template class HostGatherQuantSymm<ov::op::v0::Parameter>;
template class HostGatherQuantSymm<ov::op::v0::Constant>;

// Identify the case* where the FP16/32 vocab tensor is gathered with
// input_ids and the embedding size is high. In this case, substitute
// gather with a host-side op. Lower vocab tensor to f16.
// * - This case normally happens as a result of other
// * - DictGather-related transformations
HostGather::HostGather(Context::Ref ctx) {
    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto ids = id_clamp(cvtids);

    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qweight_cvt = opp::optional<ov::op::v0::Convert>({qweight->output(0)});
    auto qgthrw = opp::wrap_type<ov::op::v8::Gather>({qweight_cvt, ids.minids, opp::any_input()});

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto out_shape = node_to_output.at(qgthrw).get_shape();
        auto& matched_out_qweight = node_to_output.at(qweight);
        auto qweight_type = matched_out_qweight.get_element_type();
        auto matched_qweight =
            std::static_pointer_cast<ov::op::v0::Parameter>(matched_out_qweight.get_node_shared_ptr());

        const auto& matched_out_gather = node_to_output.at(qgthrw);

        if (!id_clamp_ok(node_to_output, ids, matched_out_gather)) {
            return false;
        }

        auto sole_reader = [](ov::Output<ov::Node> out) {
            const auto readers = out.get_target_inputs();
            NPUW_ASSERT(readers.size() >= 1);
            return readers.begin()->get_node();
        };

        // NB: Only a closure can be the vocab. A function input (an output of
        // another subgraph) is not a weight and stays unchanged.
        if (out_shape.back() >= MIN_HOST_GATHER_HIDDEN_SIZE &&
            (qweight_type == ov::element::f16 || qweight_type == ov::element::f32) &&
            ctx.get().is_closure(matched_qweight) &&
            (matched_out_gather.get_target_inputs().size() > 1 ||
             ov::is_type<ov::op::v0::Convert>(sole_reader(matched_out_gather)))) {
            auto matched_node_ids = node_to_output.at(pids).get_node_shared_ptr();
            const auto& matched_out_gthr = node_to_output.at(qgthrw);
            auto matched_ids = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_ids);

            if (qweight_type == ov::element::f32) {
                ctx.get().to_f16(matched_qweight);
            }
            auto new_param = ctx.get().host_gather(matched_qweight, matched_ids);
            std::shared_ptr<ov::Node> new_cvt;
            if (qweight_type == ov::element::f16) {
                new_cvt = new_param;
            } else {
                new_cvt = std::make_shared<ov::op::v0::Convert>(new_param, ov::element::f32);
            }
            NPUW_ASSERT(new_cvt);
            for (auto&& r : matched_out_gthr.get_target_inputs()) {
                r.replace_source_output(new_cvt);
            }
            return true;  // Root has changed
        }
        return false;  // Root hasn't changed (yet)
    };
    register_matcher(std::make_shared<opp::Matcher>(qgthrw, "HostGather"), std::move(callback));
}

// Identify the case* where the gather is applied on a compressed
// vocab tensor. Both CW and GQ paths are supported. The zero point is
// only supported for u2 GQ weights.
//
// FIXME: This may be inefficient: 4x-es the memory consumption
// due to i4-to-fp16 conversion.
HostGatherDQ::HostGatherDQ(Context::Ref ctx) {
    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::optional<ov::op::v0::Convert>({pids->output(0)});
    auto ids = id_clamp(cvtids);

    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});

    auto qzerop = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qzerop});

    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtc = opp::optional<ov::op::v0::Convert>({qcoeff->output(0)});

    auto qgthrw = opp::wrap_type<ov::op::v8::Gather>({qcvtw, ids.minids, opp::any_input()});
    auto qgthrz = opp::wrap_type<ov::op::v8::Gather>({qcvtz, ids.minids, opp::any_input()});
    auto qgthrc = opp::wrap_type<ov::op::v8::Gather>({qcvtc, ids.minids, opp::any_input()});
    auto qsubz = opp::optional<ov::op::v1::Subtract>({qgthrw->output(0), qgthrz->output(0)});
    auto qmul = opp::wrap_type<ov::op::v1::Multiply>({qsubz, qgthrc});

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        const auto& matched_out_mul = node_to_output.at(qmul);
        auto out_shape = matched_out_mul.get_shape();

        const auto& matched_out_qweight = node_to_output.at(qweight);
        auto qweight_type = matched_out_qweight.get_element_type();

        if ((out_shape.size() != 3 && out_shape.size() != 4) ||
            (out_shape.size() == 2 && qweight_type != ov::element::nf4)) {
            return false;
        }

        if (!id_clamp_ok(node_to_output, ids, node_to_output.at(qgthrw))) {
            return false;
        }

        // shape=3 == CW model, 1 x N x Hs
        // shape=4 == GQ model, 1 x G x(N/G) x Hs
        // were Hs = hidden size, G is # of groups, N is the prompt size.
        auto out_len = out_shape.size() == 3 ? out_shape[2] : out_shape[2] * out_shape[3];

        const auto matched_qzerop = find_matched_param(node_to_output, qzerop);
        const auto& matched_qweight_shape = matched_out_qweight.get_shape();
        const auto& matched_qcoeff_shape = node_to_output.at(qcoeff).get_shape();
        // util::unpack of u2 weights asserts f16 scales of the [V, G, 1] layout
        const bool is_supported_weight =
            matched_qzerop
                ? is_group_quantized_weight(
                      std::static_pointer_cast<ov::op::v0::Parameter>(matched_out_qweight.get_node_shared_ptr()),
                      matched_qzerop,
                      matched_qcoeff_shape,
                      false) &&
                      matched_qweight_shape.size() == 3 &&
                      matched_qcoeff_shape == ov::Shape{matched_qweight_shape[0], matched_qweight_shape[1], 1} &&
                      node_to_output.at(qcoeff).get_element_type() == ov::element::f16
                : (qweight_type == ov::element::i4 || qweight_type == ov::element::i8 ||
                   qweight_type == ov::element::nf4 || qweight_type == ov::element::f8e4m3 ||
                   qweight_type == ov::element::f8e5m2 || qweight_type == ov::element::f8e8m0);

        if (out_len >= MIN_HOST_GATHER_HIDDEN_SIZE && is_supported_weight) {
            auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
            auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
            auto matched_node_ids = node_to_output.at(pids).get_node_shared_ptr();

            auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
            auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
            auto matched_ids = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_ids);

            auto fp16vocab = matched_qzerop
                                 ? ctx.get().unpack(matched_qweight, matched_qzerop, matched_qcoeff, ov::element::f16)
                                 : ctx.get().unpack(matched_qweight, matched_qcoeff, ov::element::f16);
            auto new_param = ctx.get().host_gather(fp16vocab, matched_ids);
            for (auto&& r : matched_out_mul.get_target_inputs()) {
                r.replace_source_output(new_param);
            }
            return true;  // Root has changed
        }
        return false;  // Root hasn't changed (yet)
    };
    register_matcher(std::make_shared<opp::Matcher>(qmul, "HostGatherDQ"), std::move(callback));
}

HostGatherCB4::HostGatherCB4(Context::Ref ctx) {
    auto pids = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtids = opp::wrap_type<ov::op::v0::Convert>({pids});
    auto ids = id_clamp(cvtids);

    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qtable = opp::wrap_type<ov::op::v0::Constant>();
    auto qcvtwt = opp::wrap_type<ov::op::v0::Convert>({qtable});
    auto qweightg = opp::wrap_type<ov::op::v8::Gather>({qcvtwt, qcvtw, opp::any_input()});

    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();

    auto qmul = opp::wrap_type<ov::op::v1::Multiply>({qweightg, qcoeff});
    auto qcvtmul = opp::wrap_type<ov::op::v0::Convert>({qmul});

    auto qgthr = opp::wrap_type<ov::op::v8::Gather>({qcvtmul, ids.minids, opp::any_input()});

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        const auto& matched_out_mul = node_to_output.at(qmul);
        auto out_shape = matched_out_mul.get_shape();

        if (!id_clamp_ok(node_to_output, ids, node_to_output.at(qgthr))) {
            return false;
        }

        if (out_shape.size() == 2 && out_shape.back() >= 2048 &&
            node_to_output.at(qweight).get_element_type() == ov::element::u4) {
            auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
            auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
            auto matched_node_ids = node_to_output.at(pids).get_node_shared_ptr();
            auto matched_node_qgthr = node_to_output.at(qgthr).get_node_shared_ptr();
            auto matched_node_qtable = node_to_output.at(qtable).get_node_shared_ptr();

            auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
            auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
            auto matched_ids = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_ids);
            auto matched_qtable = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_qtable);

            // Need to gather the weight into f16 first
            auto fp16weight = ctx.get().gather_cb4(matched_qweight,
                                                   ov::npuw::util::copy_tensor_from_const(matched_qtable),
                                                   ov::element::f16);
            auto fp16vocab = ctx.get().unpack(fp16weight, matched_qcoeff, ov::element::f16);
            auto new_param = ctx.get().host_gather(fp16vocab, matched_ids);

            NPUW_ASSERT(new_param);
            NPUW_ASSERT(matched_node_qgthr->get_element_type() == ov::element::f32);
            auto cvt_new_param = std::make_shared<ov::op::v0::Convert>(new_param, ov::element::f32);

            for (auto&& r : node_to_output.at(qgthr).get_target_inputs()) {
                r.replace_source_output(cvt_new_param);
            }
            return true;  // Root has changed
        }
        return false;  // Root hasn't changed (yet)
    };
    register_matcher(std::make_shared<opp::Matcher>(qgthr, "HostGatherCB4"), std::move(callback));
}

// FROM:
//     Param(W) -> to(f16) ->
//     Param(Z) -> to(f16) -> Subtract
//     Param(S) ---------------------> Multiply -> to(f32) -> MatMul -> Result
//     ???(Act) -------------------------------------------->
//
// TO:
//     Param(W) ------------>
//     ???(Act) -> to(f16) -> MatMul -> to(f32) -> Result

DQUnpackDictMatMulCWu::DQUnpackDictMatMulCWu(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qzerop = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qzerop});
    auto qsub = opp::wrap_type<ov::op::v1::Subtract>({qcvtw, qcvtz});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsub, qcoeff});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qmuls});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qcvtm});
    auto qres = opp::wrap_type<ov::op::v0::Result>({qmm});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qzerop = node_to_output.at(qzerop).get_node_shared_ptr();
        auto matched_node_cvtw = node_to_output.at(qcvtw).get_node_shared_ptr();
        auto matched_node_cvtz = node_to_output.at(qcvtz).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_mmi = node_to_output.at(qmmi);
        auto matched_node_res = node_to_output.at(qres).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qzerop = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qzerop);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);
        auto matched_result = std::static_pointer_cast<ov::op::v0::Result>(matched_node_res);

        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();

        if (ov::element::u8 == matched_qweight->get_element_type() && qcoeff_shape[1] == 1 &&
            !matched_matmul->get_transpose_a() && matched_matmul->get_transpose_b()) {
            auto new_cvt_a = std::make_shared<ov::op::v0::Convert>(matched_mmi, ov::element::f16);

            auto new_wi = ctx.get().unpack(matched_qweight, matched_qzerop, matched_qcoeff, ov::element::f16);
            auto new_mm = std::make_shared<ov::op::v0::MatMul>(new_cvt_a, new_wi, false, true);
            auto new_out = std::make_shared<ov::op::v0::Convert>(new_mm, ov::element::f32);

            matched_result->input(0).replace_source_output(new_out);

            return true;  // root was changed
        }
        return false;  // root has changed (yet)
    };
    register_matcher(std::make_shared<opp::Matcher>(qres, "OptDQUnpackDictMatMulCWu"), std::move(callback));
}

// FROM:
//     Param(W) ---> to(f16) --->
//     Param(S) ----------------> Multiply -> MatMul -> Result
//     ???(Act) ---------------------------->
//
// TO:
//     Param(W) -- to(f16) ->
//     ???(Act) -> to(f16) -> MatMul -> to(f32) -> Result

DQUnpackDictMatMulCWf8::DQUnpackDictMatMulCWf8(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qmuls});
    auto qres = opp::wrap_type<ov::op::v0::Result>({qmm});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_cvtw = node_to_output.at(qcvtw).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_mmi = node_to_output.at(qmmi);
        auto matched_node_res = node_to_output.at(qres).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);
        auto matched_result = std::static_pointer_cast<ov::op::v0::Result>(matched_node_res);

        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();

        if ((ov::element::f8e4m3 == matched_qweight->get_element_type() ||
             ov::element::f8e5m2 == matched_qweight->get_element_type() ||
             ov::element::f8e8m0 == matched_qweight->get_element_type()) &&
            qcoeff_shape[1] == 1 && !matched_matmul->get_transpose_a() && matched_matmul->get_transpose_b()) {
            auto new_cvt_a = std::make_shared<ov::op::v0::Convert>(matched_mmi, ov::element::f16);

            auto new_wi = ctx.get().unpack(matched_qweight, matched_qcoeff, ov::element::f16);

            auto new_mm = std::make_shared<ov::op::v0::MatMul>(new_cvt_a, new_wi, false, true);
            auto new_out = std::make_shared<ov::op::v0::Convert>(new_mm, matched_matmul->get_element_type());

            matched_result->input(0).replace_source_output(new_out);

            return true;  // root was changed
        }
        return false;  // root has changed (yet)
    };
    register_matcher(std::make_shared<opp::Matcher>(qres, "OptDQUnpackDictMatMulCWf8"), std::move(callback));
}

// FROM:
//     Param(W) -> to(f16) ->
//     Param(S) ------------> Multiply -> Reshape -> to(f32) -> MatMul -> Result
//     ???(Act) ---------------------------------------------->
//
// TO:
//     Param(W) ------------>
//     ???(Act) -> to(f16) -> MatMul -> to(f32) -> Result
// NB: This pass only worsens the performance so is disabled
DQUnpackDictMatMulGQi::DQUnpackDictMatMulGQi(Context::Ref ctx) {
    auto qweight = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Parameter>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto qreshp = opp::wrap_type<ov::op::v1::Reshape>({qmuls, opp::any_input()});
    auto qcvtm = opp::wrap_type<ov::op::v0::Convert>({qreshp});
    auto qcvtr = opp::wrap_type<ov::op::v0::Convert>({qreshp});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qcvtr});
    auto qres = opp::wrap_type<ov::op::v0::Result>({qmm});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_cvtw = node_to_output.at(qcvtw).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();
        auto matched_mmi = node_to_output.at(qmmi);
        auto matched_node_res = node_to_output.at(qres).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);
        auto matched_result = std::static_pointer_cast<ov::op::v0::Result>(matched_node_res);

        const auto& qcoeff_shape = matched_qcoeff->output(0).get_shape();

        if (ov::element::i4 == matched_qweight->get_element_type() && qcoeff_shape.size() == 3) {
            auto new_cvt_a = std::make_shared<ov::op::v0::Convert>(matched_mmi, ov::element::f16);

            auto new_wi = ctx.get().unpack(matched_qweight, matched_qcoeff, ov::element::f16);
            auto new_mm = std::make_shared<ov::op::v0::MatMul>(new_cvt_a,
                                                               new_wi,
                                                               matched_matmul->get_transpose_a(),
                                                               matched_matmul->get_transpose_b());
            auto new_out = std::make_shared<ov::op::v0::Convert>(new_mm, ov::element::f32);

            matched_result->input(0).replace_source_output(new_out);

            return true;  // root was changed
        }
        return false;  // root has changed (yet)
    };
    register_matcher(std::make_shared<opp::Matcher>(qres, "OptDQDictMatMulGQi"), std::move(callback));
}

// FROM:
//     Param(W):f32 ->
//     ???(Act) -----> MatMul -> Result
//
// TO:
//     Param(W):f16 -------->
//     ???(Act) -> to(f16) -> MatMul -> to(f32) -> Result
// NB: Only closure weights are compressed. A Parameter that is a function
// input (an output of another subgraph) is not a weight and stays unchanged.
CompressDictMatMulf32::CompressDictMatMulf32(Context::Ref ctx) {
    auto weight = opp::wrap_type<ov::op::v0::Parameter>();
    auto mmi = opp::any_input();
    auto mm = opp::wrap_type<ov::op::v0::MatMul>({mmi, weight});
    auto res = opp::wrap_type<ov::op::v0::Result>({mm});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_weight = node_to_output.at(weight).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(mm).get_node_shared_ptr();
        auto matched_mmi = node_to_output.at(mmi);
        auto matched_node_res = node_to_output.at(res).get_node_shared_ptr();

        auto matched_weight = std::static_pointer_cast<ov::op::v0::Parameter>(matched_node_weight);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);
        auto matched_result = std::static_pointer_cast<ov::op::v0::Result>(matched_node_res);

        if (ov::element::f32 == matched_weight->get_element_type() && ctx.get().is_closure(matched_weight) &&
            matched_matmul->output(0).get_target_inputs().size() == 1) {
            auto new_cvt_a = std::make_shared<ov::op::v0::Convert>(matched_mmi, ov::element::f16);

            ctx.get().to_f16(matched_weight);
            auto new_mm = std::make_shared<ov::op::v0::MatMul>(new_cvt_a,
                                                               matched_weight,
                                                               matched_matmul->get_transpose_a(),
                                                               matched_matmul->get_transpose_b());
            auto new_out = std::make_shared<ov::op::v0::Convert>(new_mm, ov::element::f32);

            matched_result->input(0).replace_source_output(new_out);
        }
        return false;  // root has changed (yet)
    };
    register_matcher(std::make_shared<opp::Matcher>(res, "OptCompressDictMatMulf32"), std::move(callback));
}

//     Const(W) -> to(f16) ->
//     Const(Z) -> to(f16) -> Subtract
//     Const(S) ---------------------> Multiply -> [to(f32) ->] MatMul -> Result
//     ???(Act) -------------------------------------------->

PreserveConstDictMatMulAsymm::PreserveConstDictMatMulAsymm(Context::Ref ctx,
                                                           PreserveConstDictMatMulAsymm::Results to_keep) {
    auto qweight = opp::wrap_type<ov::op::v0::Constant>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Constant>();
    auto qzerop = opp::wrap_type<ov::op::v0::Constant>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qcvtz = opp::wrap_type<ov::op::v0::Convert>({qzerop});
    auto qsub = opp::wrap_type<ov::op::v1::Subtract>({qcvtw, qcvtz});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qsub, qcoeff});
    // The Convert between Multiply and MatMul is optional (some models omit it when Multiply is already f32)
    auto qcvtm = opp::optional<ov::op::v0::Convert>({qmuls});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, qcvtm});
    std::shared_ptr<Node> qres;

    // MatMul -> Divide -> Tanh -> Multiply -> Result
    if (ctx.get().mm_gate) {
        auto div = opp::wrap_type<ov::op::v1::Multiply, ov::op::v1::Divide>({qmm, opp::any_input()});
        auto tanh = opp::wrap_type<ov::op::v0::Tanh>({div});
        auto matmul_multiply = opp::wrap_type<ov::op::v1::Multiply>({tanh, opp::any_input()});

        auto matmul_or =
            std::make_shared<ov::pass::pattern::op::Or>(ov::OutputVector{qmm->output(0), matmul_multiply->output(0)});

        qres = opp::wrap_type<ov::op::v0::Result>({matmul_or});
    } else {
        qres = opp::wrap_type<ov::op::v0::Result>({qmm});
    }

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qzerop = node_to_output.at(qzerop).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_qweight);
        auto matched_qzerop = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_qzerop);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();

        // Standard layout: weight [OC, IC], scale [OC, 1], transpose_b=true
        const bool standard_layout = qcoeff_shape.size() == 2 && qcoeff_shape[1] == 1 &&
                                     !matched_matmul->get_transpose_a() && matched_matmul->get_transpose_b();
        // Pre-transposed layout: weight [IC, OC], scale [1, OC], transpose_b=false
        const bool pretransposed_layout = qcoeff_shape.size() == 2 && qcoeff_shape[0] == 1 &&
                                          !matched_matmul->get_transpose_a() && !matched_matmul->get_transpose_b();
        if (ov::element::u8 == matched_qweight->get_element_type() && (standard_layout || pretransposed_layout)) {
            to_keep.get().push_back(matched_qweight);
            to_keep.get().push_back(matched_qzerop);
            to_keep.get().push_back(matched_qcoeff);
            return false;  // root hasn't changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qres, "OptPreserveConstDictMatMulAsymm"), std::move(callback));
}

//     Const(W) ---> to(f16) --->
//     Const(S) ----------------> Multiply -> MatMul -> Result
//     ???(Act) ---------------------------->

PreserveConstDictMatMulFP8::PreserveConstDictMatMulFP8(Context::Ref ctx, PreserveConstDictMatMulFP8::Results to_keep) {
    auto qweight = opp::wrap_type<ov::op::v0::Constant>();
    auto qcoeff = opp::wrap_type<ov::op::v0::Constant>();
    auto qcvtw = opp::wrap_type<ov::op::v0::Convert>({qweight});
    auto qmuls = opp::wrap_type<ov::op::v1::Multiply>({qcvtw, qcoeff});
    auto optional_cvt = opp::optional<ov::op::v0::Convert>({qmuls});
    auto qmmi = opp::any_input();
    auto qmm = opp::wrap_type<ov::op::v0::MatMul>({qmmi, optional_cvt});
    std::shared_ptr<Node> qres;
    // // MatMul -> Divide -> Tanh -> Multiply -> Result
    if (ctx.get().mm_gate) {
        auto div = opp::wrap_type<ov::op::v1::Multiply, ov::op::v1::Divide>({qmm, opp::any_input()});
        auto tanh = opp::wrap_type<ov::op::v0::Tanh>({div});
        auto matmul_multiply = opp::wrap_type<ov::op::v1::Multiply>({tanh, opp::any_input()});

        auto matmul_or =
            std::make_shared<ov::pass::pattern::op::Or>(ov::OutputVector{qmm->output(0), matmul_multiply->output(0)});

        qres = opp::wrap_type<ov::op::v0::Result>({matmul_or});
    } else {
        qres = opp::wrap_type<ov::op::v0::Result>({qmm});
    }

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_qweight = node_to_output.at(qweight).get_node_shared_ptr();
        auto matched_node_qcoeff = node_to_output.at(qcoeff).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(qmm).get_node_shared_ptr();

        auto matched_qweight = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_qweight);
        auto matched_qcoeff = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_qcoeff);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        auto qcoeff_shape = matched_qcoeff->output(0).get_shape();

        if ((ov::element::f8e4m3 == matched_qweight->get_element_type() ||
             ov::element::f8e5m2 == matched_qweight->get_element_type() ||
             ov::element::f8e8m0 == matched_qweight->get_element_type()) &&
            qcoeff_shape[1] == 1 && !matched_matmul->get_transpose_a() && matched_matmul->get_transpose_b()) {
            to_keep.get().push_back(matched_qweight);
            to_keep.get().push_back(matched_qcoeff);
            return false;  // root hasn't changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(qres, "OptPreserveConstDictMatMulFP8"), std::move(callback));
}

SliceLastMatmul::SliceLastMatmul() {
    auto matmul = opp::wrap_type<ov::op::v0::MatMul>({opp::any_input(), opp::any_input()});
    auto convert = opp::optional<ov::op::v0::Convert>({matmul->output(0)});
    auto res = opp::wrap_type<ov::op::v0::Result>({convert});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto& matched_out_matmul = node_to_output.at(matmul);

        auto shape = matched_out_matmul.get_node()->input(0).get_shape();

        if (shape.size() == 3 && shape[1] > 1) {
            auto start = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                ov::Shape{3},
                                                                std::vector<int32_t>{0, int32_t(shape[1] - 1), 0});
            auto stop =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                       ov::Shape{3},
                                                       std::vector<int32_t>{1, int32_t(shape[1]), int32_t(shape[2])});
            auto step =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{1, 1, 1});

            auto slice =
                std::make_shared<ov::op::v8::Slice>(matched_out_matmul.get_node()->input_value(0), start, stop, step);

            matched_out_matmul.get_node()->input(0).replace_source_output(slice);

            return true;  // root was changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(res, "SliceLastMatmul"), std::move(callback));
}

SliceLastMatmulAdd::SliceLastMatmulAdd() {
    auto matmul = opp::wrap_type<ov::op::v0::MatMul>({opp::any_input(), opp::any_input()});
    auto add = opp::wrap_type<ov::op::v1::Add>({matmul, opp::any_input()});
    auto res = opp::wrap_type<ov::op::v0::Result>({add});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto& matched_out_matmul = node_to_output.at(matmul);

        auto shape = matched_out_matmul.get_node()->input(0).get_shape();

        if (shape.size() == 3 && shape[1] > 1) {
            auto start = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                ov::Shape{3},
                                                                std::vector<int32_t>{0, int32_t(shape[1] - 1), 0});
            auto stop =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                       ov::Shape{3},
                                                       std::vector<int32_t>{1, int32_t(shape[1]), int32_t(shape[2])});
            auto step =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{1, 1, 1});

            auto slice =
                std::make_shared<ov::op::v8::Slice>(matched_out_matmul.get_node()->input_value(0), start, stop, step);

            matched_out_matmul.get_node()->input(0).replace_source_output(slice);

            return true;  // root was changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(res, "SliceLastMatmulAdd"), std::move(callback));
}

SliceLastMatmulTranspose::SliceLastMatmulTranspose() {
    auto matmul = opp::wrap_type<ov::op::v0::MatMul>({opp::any_input(), opp::any_input()});
    auto add = opp::wrap_type<ov::op::v1::Transpose>({matmul, opp::any_input()});
    auto res = opp::wrap_type<ov::op::v0::Result>({matmul});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto& matched_out_matmul = node_to_output.at(matmul);

        auto shape = matched_out_matmul.get_node()->input(0).get_shape();

        if (shape.size() == 3 && shape[1] > 1) {
            auto start = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                ov::Shape{3},
                                                                std::vector<int32_t>{0, int32_t(shape[1] - 1), 0});
            auto stop =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                       ov::Shape{3},
                                                       std::vector<int32_t>{1, int32_t(shape[1]), int32_t(shape[2])});
            auto step =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{1, 1, 1});

            auto slice =
                std::make_shared<ov::op::v8::Slice>(matched_out_matmul.get_node()->input_value(0), start, stop, step);

            matched_out_matmul.get_node()->input(0).replace_source_output(slice);

            return true;  // root was changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(res, "SliceLastMatmulTranspose"), std::move(callback));
}

SliceLastMatmulMultiply::SliceLastMatmulMultiply() {
    auto matmul = opp::wrap_type<ov::op::v0::MatMul>({opp::any_input(), opp::any_input()});
    auto div = opp::wrap_type<ov::op::v1::Multiply, ov::op::v1::Divide>({matmul, opp::any_input()});
    auto tanh = opp::wrap_type<ov::op::v0::Tanh>({div});
    auto multiply = opp::wrap_type<ov::op::v1::Multiply>({tanh, opp::any_input()});
    auto res = opp::wrap_type<ov::op::v0::Result>({multiply});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto& matched_out_matmul = node_to_output.at(matmul);

        auto shape = matched_out_matmul.get_node()->input(0).get_shape();

        if (shape.size() == 3 && shape[1] > 1) {
            auto start = std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                                ov::Shape{3},
                                                                std::vector<int32_t>{0, int32_t(shape[1] - 1), 0});
            auto stop =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32,
                                                       ov::Shape{3},
                                                       std::vector<int32_t>{1, int32_t(shape[1]), int32_t(shape[2])});
            auto step =
                std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{1, 1, 1});

            auto slice =
                std::make_shared<ov::op::v8::Slice>(matched_out_matmul.get_node()->input_value(0), start, stop, step);

            matched_out_matmul.get_node()->input(0).replace_source_output(slice);

            return true;  // root was changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(res, "SliceLastMatmulMultiply"), std::move(callback));
}

// FROM:
//     -> Transpose ------------------------------>
//     Param --------> Convert(f32) --> Multiply -> Convolution -> Transpose ->
//     Param/Const -> (Convert(f32)) ->
//
// TO:
//     ------------------------------------------------------>
//     Param -------> Reshape --> Convert(f32) --> Multiply -> MatMul ->
//     Param/Const -> Reshape -> (Convert(f32)) ->
//

ConvToMatmul::ConvToMatmul(Context::Ref ctx) {
    auto param = opp::wrap_type<ov::op::v0::Parameter>();
    auto convert = opp::wrap_type<ov::op::v0::Convert>({param->output(0)});
    auto param2 = opp::any_input();
    auto convert2 = opp::optional<ov::op::v0::Convert>({param2->output(0)});
    auto multiply = opp::wrap_type<ov::op::v1::Multiply>({convert, convert2});
    auto tr_input = opp::any_input();
    auto transpose_in = opp::wrap_type<ov::op::v1::Transpose>({tr_input, opp::any_input()});
    auto conv = opp::wrap_type<ov::op::v1::Convolution>({transpose_in, multiply});
    auto transpose_out = opp::wrap_type<ov::op::v1::Transpose>({conv, opp::any_input()});

    // Note: Use [=] to make sure the above objects stay alive in the callback
    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_param = node_to_output.at(param).get_node_shared_ptr();
        auto matched_node_param2 = node_to_output.at(param2).get_node_shared_ptr();
        auto matched_node_convert = node_to_output.at(convert).get_node_shared_ptr();
        auto matched_node_tr_input = node_to_output.at(tr_input);
        auto matched_node_transpose_in = node_to_output.at(transpose_in).get_node_shared_ptr();
        auto matched_node_transpose_out = node_to_output.at(transpose_out).get_node_shared_ptr();
        auto matched_node_multiply = node_to_output.at(multiply).get_node_shared_ptr();
        const auto& cvt2_or_multiply = uat::_(node_to_output).at_or_at(convert2, multiply);

        const auto& shape = matched_node_param->get_shape();
        const auto& shape2 = matched_node_param2->get_shape();
        const auto& tr_in_shape = matched_node_transpose_in->input(0).get_shape();
        const auto& tr_out_shape = matched_node_transpose_out->output(0).get_shape();

        auto check_shape = [](const ov::Shape& shape) {
            // last 2 dims are 1
            return shape.size() == 4 && shape[2] == 1 && shape[3] == 1;
        };

        auto check_transpose_shape = [](const ov::Shape& shape) {
            // first 2 dims are 1
            return shape.size() == 4 && shape[0] == 1 && shape[1] == 1;
        };

        if ((matched_node_param->get_element_type() == ov::element::i4 ||
             matched_node_param->get_element_type() == ov::element::i8) &&
            (matched_node_param2->get_element_type() == ov::element::f32 ||
             matched_node_param2->get_element_type() == ov::element::f16) &&
            (ov::op::util::is_parameter(matched_node_param2) || ov::op::util::is_constant(matched_node_param2)) &&
            check_shape(shape) && check_shape(shape2) && check_transpose_shape(tr_in_shape) &&
            check_transpose_shape(tr_out_shape)) {
            // Add Reshape before Params/Const
            auto new_dims = std::vector<std::size_t>{shape[0], shape[1]};
            auto new_const = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, new_dims);
            auto new_reshape = std::make_shared<ov::op::v1::Reshape>(matched_node_param, new_const, false);
            matched_node_convert->input(0).replace_source_output(new_reshape);
            matched_node_convert->validate_and_infer_types();

            auto new_dims2 = std::vector<std::size_t>{shape2[0], shape2[1]};
            auto new_const2 = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{2}, new_dims2);
            auto new_reshape2 = std::make_shared<ov::op::v1::Reshape>(matched_node_param2, new_const2, false);

            // Connect to Reshape
            if (cvt2_or_multiply == matched_node_multiply) {  // param -> multiply
                matched_node_multiply->input(1).replace_source_output(new_reshape2);
                matched_node_multiply->validate_and_infer_types();
            } else {  // constant -> (convert) -> multiply
                node_to_output.at(convert2).get_node_shared_ptr()->input(0).replace_source_output(new_reshape2);
                node_to_output.at(convert2).get_node_shared_ptr()->validate_and_infer_types();
                matched_node_multiply->validate_and_infer_types();
            }

            // Get rid of Transposes
            auto matmul =
                std::make_shared<ov::op::v0::MatMul>(matched_node_tr_input, matched_node_multiply, false, true);

            for (auto&& r : matched_node_transpose_out->output(0).get_target_inputs()) {
                r.replace_source_output(matmul);
            }
            return true;  // root has changed
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(transpose_out, "ConvToMatmul"), std::move(callback));
}

struct Untangled_Const {
    static constexpr const char* name = "NPUW::Untangled_Const";
};

void untangleConst(std::shared_ptr<ov::Model> model) {
    // Duplicate small Constants which are consumed by multiple operators
    // to simplify match bank validation in the future
    for (const auto& ov_node : model->get_ordered_ops()) {
        if (!ov::op::util::is_constant(ov_node)) {
            continue;
        }

        const auto readers = ov_node->output(0).get_target_inputs();
        if (readers.size() <= 1) {
            continue;
        }
        auto this_const = std::static_pointer_cast<ov::op::v0::Constant>(ov_node);
        auto this_type = this_const->get_element_type();
        auto this_shape = ov_node->output(0).get_shape();

        const bool is_single = (this_shape.size() == 0u) || (this_shape.size() == 1u && this_shape[0] == 1);
        if (this_type == ov::element::i64 && is_single) {
            // Keep the first reader with the original const, but redirect
            // all others to use their individual instance
            // NB: copy the data - a get_tensor_view() does not own it and dangles if this_const is freed
            auto it = readers.begin();
            while (++it != readers.end()) {
                auto new_const =
                    std::make_shared<ov::op::v0::Constant>(this_type, this_shape, this_const->get_data_ptr());
                new_const->set_friendly_name(util::Unique<Untangled_Const>::name());
                it->replace_source_output(new_const);
            }
        }
    }
}

void untangleWeightConverts(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v0::Convert>(node) ||
            !ov::op::util::is_constant(node->input_value(0).get_node_shared_ptr())) {
            continue;
        }
        const auto targets = node->output(0).get_target_inputs();
        if (targets.size() <= 1) {
            continue;
        }
        std::vector<std::pair<ov::Node*, std::size_t>> readers;
        for (const auto& target : targets) {
            readers.emplace_back(target.get_node(), target.get_index());
        }
        std::sort(readers.begin(), readers.end(), [](const auto& lhs, const auto& rhs) {
            return std::make_pair(lhs.first->get_friendly_name(), lhs.second) <
                   std::make_pair(rhs.first->get_friendly_name(), rhs.second);
        });
        // Function creation replaces the Constant input with a closure Parameter.
        // Keep these mutable Converts private to their readers, not shared across submodels.
        // Stable names also allow a dumped partitioning plan to be reused.
        auto reader = readers.begin();
        while (++reader != readers.end()) {
            auto copy = node->clone_with_new_inputs(node->input_values());
            copy->set_friendly_name(node->get_friendly_name() + "_npuw_reader_" + reader->first->get_friendly_name() +
                                    "_" + std::to_string(reader->second));
            ov::copy_runtime_info(node, copy);
            reader->first->input(reader->second).replace_source_output(copy);
        }
    }
}

namespace {
// Collect a small constant-only (weight) subgraph which produces `root`, e.g.
// Const(i4) -> Convert -> Multiply(Const scale) -> Reshape(Const) -> Convert.
// Returns false if anything but Constants feeds the subgraph, if it contains an
// unexpected operation, if an intermediate value has readers outside of the
// subgraph or if the subgraph is too large. On success, `nodes` gets all nodes
// of the subgraph (including Constants, excluding `root`) in topological order.
bool collectWeightSubgraph(const std::shared_ptr<ov::Node>& node,
                           const std::shared_ptr<ov::Node>& root,
                           std::vector<std::shared_ptr<ov::Node>>& nodes,
                           std::unordered_set<ov::Node*>& visited) {
    constexpr std::size_t MAX_NODES = 16u;
    if (visited.count(node.get())) {
        return true;
    }
    const bool is_const = ov::op::util::is_constant(node);
    if (node != root) {
        if (node->get_output_size() != 1u) {
            return false;
        }
        if (!is_const && node->output(0).get_target_inputs().size() != 1u) {
            return false;  // Intermediate values must be private to this subgraph (Constants may be shared)
        }
    }
    if (!is_const && !ov::is_type<ov::op::v0::Convert>(node) && !ov::is_type<ov::op::v1::Multiply>(node) &&
        !ov::is_type<ov::op::v1::Subtract>(node) && !ov::is_type<ov::op::v1::Reshape>(node) &&
        !ov::is_type<ov::op::v1::Transpose>(node) && !ov::is_type<ov::op::v0::Unsqueeze>(node) &&
        !ov::is_type<ov::op::v0::Squeeze>(node)) {
        return false;
    }
    visited.insert(node.get());
    if (!is_const) {
        for (const auto& input : node->input_values()) {
            if (!collectWeightSubgraph(input.get_node_shared_ptr(), root, nodes, visited)) {
                return false;
            }
        }
    }
    if (node != root) {
        if (nodes.size() >= MAX_NODES) {
            return false;
        }
        nodes.push_back(node);
    }
    return true;
}
}  // namespace

void untangleSharedMatMulWeights(const std::shared_ptr<ov::Model>& model) {
    // A weight (a Constant or a constant-only decompression subgraph) may be shared by
    // several MatMuls when the same layer is reused multiple times in the model (e.g.
    // looped / recurrent-depth transformers). Instances of a repeated block which contain
    // such a weight then differ from the other instances: the weight is either seen as a
    // shared (non-bankable) constant, or a weight-sized tensor is passed between
    // submodels as an activation. Give every MatMul reader its own copy of the weight
    // subgraph. Constant copies share the same data buffer, so no extra memory is used.
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_output_size() != 1u) {
            continue;
        }
        const auto targets = node->output(0).get_target_inputs();
        if (targets.size() <= 1u) {
            continue;
        }
        const bool all_matmul_weights = std::all_of(targets.begin(), targets.end(), [](const ov::Input<ov::Node>& t) {
            return ov::is_type<ov::op::v0::MatMul>(t.get_node()) && t.get_index() == 1u;
        });
        if (!all_matmul_weights) {
            continue;
        }
        std::vector<std::shared_ptr<ov::Node>> weight_nodes;
        if (ov::op::util::is_constant(node)) {
            if (node->get_output_partial_shape(0).rank().get_length() < 2) {
                continue;  // Not a weight
            }
        } else {
            std::unordered_set<ov::Node*> visited;
            if (!ov::is_type<ov::op::v0::Convert>(node) && !ov::is_type<ov::op::v1::Multiply>(node) &&
                !ov::is_type<ov::op::v1::Reshape>(node) && !ov::is_type<ov::op::v1::Transpose>(node)) {
                continue;
            }
            if (!collectWeightSubgraph(node, node, weight_nodes, visited)) {
                continue;  // Not a weight - e.g. an activation
            }
        }

        std::vector<std::pair<ov::Node*, std::size_t>> readers;
        for (const auto& target : targets) {
            readers.emplace_back(target.get_node(), target.get_index());
        }
        // Stable order and names, so a dumped partitioning plan can be reused
        std::sort(readers.begin(), readers.end(), [](const auto& lhs, const auto& rhs) {
            return std::make_pair(lhs.first->get_friendly_name(), lhs.second) <
                   std::make_pair(rhs.first->get_friendly_name(), rhs.second);
        });
        auto reader = readers.begin();
        while (++reader != readers.end()) {
            const auto suffix =
                "_npuw_reader_" + reader->first->get_friendly_name() + "_" + std::to_string(reader->second);
            std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>> cloned;
            auto clone_node = [&](const std::shared_ptr<ov::Node>& orig) {
                ov::OutputVector inputs;
                for (const auto& input : orig->input_values()) {
                    inputs.push_back(ov::Output<ov::Node>(cloned.at(input.get_node()), input.get_index()));
                }
                auto copy = orig->clone_with_new_inputs(inputs);
                copy->set_friendly_name(orig->get_friendly_name() + suffix);
                ov::copy_runtime_info(orig, copy);
                if (ov::op::util::is_constant(orig)) {
                    // The data is not changed (it is shared with the original Constant), so keep its
                    // location in the weights file. WeightlessCacheAttribute is not copyable by design.
                    const auto& orig_rt_info = orig->get_rt_info();
                    auto wl_attr = orig_rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
                    if (wl_attr != orig_rt_info.end()) {
                        copy->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] = wl_attr->second;
                    }
                }
                cloned[orig.get()] = copy;
                return copy;
            };
            for (const auto& weight_node : weight_nodes) {
                clone_node(weight_node);
            }
            auto copy = clone_node(node);
            reader->first->input(reader->second).replace_source_output(copy);
        }
    }
}

}  // namespace opt
}  // namespace patterns
}  // namespace npuw
}  // namespace ov
