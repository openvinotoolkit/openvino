// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dcoff.hpp"

#include "../../lazy_tensor.hpp"
#include "../../logging.hpp"
#include "../../util.hpp"
#include "../partitioning.hpp"  // Subgraph
#include "openvino/op/ops.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/pattern/op/label.hpp"  // any_input
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/common_util.hpp"
#include "transformations/utils/utils.hpp"

namespace ov {
namespace npuw {

namespace patterns {

namespace opp = ov::pass::pattern;
namespace uat = ov::npuw::util::at;

// The update procedure is tricky: The closure vector needs to be
// freed of the scale coefficient tensors which are no longer the
// arguments to the function.  At the same time, these scale
// coefficients need to be recorded elsewhere.

// How does the procedure look like:
// - Take the function body;
// - Walk through its parameters, starting with base offset (the base
//   offset indicates where the closure parameters start)
// - If a Parameter is found in the params_to_scale map, it is
//   a Scaling factor Parameter for a compressed Weight:
//   1. This parameter [i] is removed from the _parameters list
//   2. Scale remap [k++] is set to [i-base] -> meaning the k'th
//      Scale tensor will be taken from [i-base]'th closure
//      - also remember which Closure tensor this Scale tensor stands
//        for
// - If a Parameter is NOT found, this tensor doesn't need
//   scaling/decompression:
//   1. The Const remap [n++] is set to [i-base] -> meaning the n'th
//      Const tensor will be taken from [i-base]'th closure in the
//      updated closure tensor.

ClosureRemap build_remap(const Function& fbody, const DCOFFParams& params_to) {
    LOG_DEBUG("Creating a closure remap for " << fbody._model->get_friendly_name());
    LOG_BLOCK();

    const auto& body_params = fbody._model->get_parameters();
    LOG_DEBUG("There is " << body_params.size() << " parameters for this function");

    ClosureRemap m;

    using PPtr = std::shared_ptr<ov::op::v0::Parameter>;
    std::unordered_set<PPtr> ban_list;

    for (const auto& scale_pair : params_to.scales) {
        ban_list.insert(scale_pair.first);
    }

    for (const auto& zerop_pair : params_to.zerops_asymm) {
        ban_list.insert(zerop_pair.second);
    }

    // A matched parameter must be a closure one (located after the runtime parameters),
    // otherwise the subtraction below underflows into a huge closure index.
    auto closure_index_of = [&](const PPtr& param) -> std::size_t {
        const auto pindex = fbody._model->get_parameter_index(param);
        NPUW_ASSERT(pindex >= 0 && static_cast<std::size_t>(pindex) >= fbody._param_offset);
        return static_cast<std::size_t>(pindex) - fbody._param_offset;
    };

    // The scan below only visits closure parameters, so a runtime parameter at either end of a match
    // (e.g. a runtime scale of a closure weight) would otherwise go unnoticed and be left unremapped.
    for (const auto& scale_pair : params_to.scales) {
        static_cast<void>(closure_index_of(scale_pair.first));
        static_cast<void>(closure_index_of(scale_pair.second));
    }
    for (const auto& zerop_pair : params_to.zerops_asymm) {
        static_cast<void>(closure_index_of(zerop_pair.first));
        static_cast<void>(closure_index_of(zerop_pair.second));
    }

    // FIXME: use indexed() here instead
    for (std::size_t i = fbody._param_offset; i < body_params.size(); i++) {
        const auto& param = body_params[i];
        LOG_DEBUG("Checking the function parameter " << param);
        LOG_BLOCK();

        auto cindex = i - fbody._param_offset;

        // First find among scale factors...
        auto pscale_iter = params_to.scales.find(param);
        auto pzerop_iter = params_to.zerops_asymm.find(param);
        if (pscale_iter != params_to.scales.end()) {
            LOG_DEBUG("This is a Scale factor parameter, will be removed");
            auto pscale_weight_cindex = closure_index_of(pscale_iter->second);
            m.scale_remap[pscale_weight_cindex] = cindex;
            m.params_to_remove.push_back(param);
        } else if (pzerop_iter != params_to.zerops_asymm.end()) {
            LOG_DEBUG("There is an Asymmetric zero point corresponding to this parameter, it will be removed");
            auto zerop_cindex = closure_index_of(pzerop_iter->second);
            m.zerop_remap[cindex] = zerop_cindex;
            m.params_to_remove.push_back(pzerop_iter->second);
            m.closure_remap.push_back(cindex);
        } else if (ban_list.find(param) == ban_list.end()) {
            // If it's not in the ban list, it's an OK parameter and should be kept
            LOG_DEBUG("This is an OK parameter, will be kept");
            m.closure_remap.push_back(cindex);

            // FIXME: type should be queried from a lazy tensor
            // and compared against param->get_element_type()
            // to decide 100%
            // FIXME: workaround, in case of lazy unpack do not do unpack here
            if (fbody._idx_lazy_unpack.find(cindex) == fbody._idx_lazy_unpack.end()) {
                m.weights_to_unpack.insert(cindex);
            }
        }

        // Process zero points for parameters
        auto zerop_iter = params_to.zerops.find(param);
        if (zerop_iter != params_to.zerops.end()) {
            LOG_DEBUG("This parameter requires zero point: " << zerop_iter->second);
            m.zero_points.push_back(ov::npuw::util::copy_tensor_from_const(zerop_iter->second));
        } else {
            m.zero_points.push_back(ov::Tensor());
        }
    }
    NPUW_ASSERT((body_params.size() - fbody._param_offset) ==
                (m.scale_remap.size() + m.closure_remap.size() + m.zerop_remap.size()));
    NPUW_ASSERT((body_params.size() - fbody._param_offset) == m.zero_points.size());

    LOG_DEBUG("DONE");
    return m;
}

void apply_remap(Subgraph& fcall, const ClosureRemap& m) {
    std::vector<ov::Tensor> new_closure;
    std::vector<ov::npuw::weights::LazyTensor> new_lazy_closure;
    std::vector<ov::Tensor> new_scales;
    std::vector<ov::Tensor> new_zerops;

    // Every remapped index must refer to this call's closure.
    for (auto&& i : m.closure_remap) {
        NPUW_ASSERT(i < fcall._lazy_closure.size() && i < fcall._closure.size() && i < m.zero_points.size());
    }
    for (auto&& kv : m.scale_remap) {
        NPUW_ASSERT(kv.first < fcall._lazy_closure.size() && kv.second < fcall._lazy_closure.size());
    }
    for (auto&& kv : m.zerop_remap) {
        NPUW_ASSERT(kv.first < fcall._lazy_closure.size() && kv.second < fcall._lazy_closure.size());
    }

    // For a new_lazy_closure vector by rearranging the old one.  Also
    // reserve a new_scales vector to have the same size, filled with
    // empty tensors by default.
    for (auto&& i : m.closure_remap) {
        new_lazy_closure.push_back(fcall._lazy_closure[i]);
        if (fcall._closure[i]) {
            new_closure.push_back(fcall._closure[i]);
        } else {
            // Only support permute transformations
            auto transforms = fcall._lazy_closure[i].get_transformations();
            if (transforms.size() == 2 && std::holds_alternative<ov::npuw::weights::op::Permute>(transforms[0])) {
                // Assuming we only match weights where DQ did set Transpose after - thus nothing extra to do here
                new_closure.push_back(fcall._closure[i]);
            } else {
                bool weight_to_unpack = m.weights_to_unpack.count(i) > 0;
                new_closure.push_back(weight_to_unpack ? fcall._lazy_closure[i].eval() : fcall._closure[i]);
                // Note: It's important here to manually detach LazyTensor since it's not going to be present in the
                // bank - thus left in memory
                if (weight_to_unpack) {
                    fcall._lazy_closure[i].detach();
                }
            }
        }

        auto scale_iter = m.scale_remap.find(i);
        auto zerop_iter = m.zerop_remap.find(i);

        new_scales.push_back(scale_iter != m.scale_remap.end() ? fcall._lazy_closure[scale_iter->second].eval()
                                                               : ov::Tensor());
        // Check for asymmetric zero points and add them to new_zerops
        new_zerops.push_back(zerop_iter != m.zerop_remap.end() ? fcall._lazy_closure[zerop_iter->second].eval()
                                                               : m.zero_points[i]);
        // Note: It's important here to manually detach LazyTensor since it's not going to be present in the bank - thus
        // left in memory
        if (scale_iter != m.scale_remap.end()) {
            fcall._lazy_closure[scale_iter->second].detach();
        }
        if (zerop_iter != m.zerop_remap.end()) {
            fcall._lazy_closure[zerop_iter->second].detach();
        }
    }
    fcall._scales = std::move(new_scales);
    fcall._zerops = std::move(new_zerops);
    fcall._closure = std::move(new_closure);
    fcall._lazy_closure = std::move(new_lazy_closure);
}

void finalize_remap(Function& fbody, Subgraph& fsg, const ClosureRemap& m) {
    LOG_DEBUG("Removing retired parameters...");
    LOG_BLOCK();

    // Unfortunate truth - this function has to be aware of the
    // Host Gather existence to properly update indices after
    // Remap.
    using PPtr = std::shared_ptr<ov::op::v0::Parameter>;
    struct GatherParams {
        PPtr pidx;  // Parameter @ function body - input_ids
        PPtr psrc;  // Parameter @ function body - vocab tensor
        PPtr pdst;  // Parameter @ function body - gathered ids
    };
    GatherParams gather_params;
    const auto& params = fbody._model->get_parameters();
    if (fsg._host_gather.dst_idx != -1) {
        gather_params = GatherParams{params[fsg._host_gather.idx_idx],
                                     params[fsg._host_gather.src_idx],
                                     params[fsg._host_gather.dst_idx]};
    }

    struct QuantUnpackGatherParams {
        PPtr pdst;  // Parameter @ function body - gathered and unpacked ids

        PPtr psrcw;  // Parameter @ function body - vocab tensor
        PPtr psrcz;  // Parameter @ function body - vocab tensor zeropoint
        PPtr psrcs;  // Parameter @ function body - vocab tensor scale

        PPtr pidx;  // Parameter @ function body - input_ids
    };
    QuantUnpackGatherParams quant_unpack_gather_params;
    if (fsg._quant_unpack_gather.dst_idx != -1) {
        quant_unpack_gather_params = QuantUnpackGatherParams{params[fsg._quant_unpack_gather.dst_idx],
                                                             params[fsg._quant_unpack_gather.src_w_idx],
                                                             params[fsg._quant_unpack_gather.src_z_idx],
                                                             params[fsg._quant_unpack_gather.src_s_idx],
                                                             params[fsg._quant_unpack_gather.idx_idx]};
    }

    for (auto&& p : m.params_to_remove) {
        LOG_DEBUG("Removing parameter " << p);
        LOG_BLOCK();
        fbody._model->remove_parameter(p);
    }

    // Update indices for gather
    if (fsg._host_gather.dst_idx != -1) {
        fsg._host_gather.idx_idx = fbody._model->get_parameter_index(gather_params.pidx);
        fsg._host_gather.src_idx = fbody._model->get_parameter_index(gather_params.psrc);
        fsg._host_gather.dst_idx = fbody._model->get_parameter_index(gather_params.pdst);
    }

    if (fsg._quant_unpack_gather.dst_idx != -1) {
        // Update indices for gather
        fsg._quant_unpack_gather.idx_idx = fbody._model->get_parameter_index(quant_unpack_gather_params.pidx);

        fsg._quant_unpack_gather.src_w_idx = fbody._model->get_parameter_index(quant_unpack_gather_params.psrcw);
        fsg._quant_unpack_gather.src_z_idx = fbody._model->get_parameter_index(quant_unpack_gather_params.psrcz);
        fsg._quant_unpack_gather.src_s_idx = fbody._model->get_parameter_index(quant_unpack_gather_params.psrcs);

        fsg._quant_unpack_gather.dst_idx = fbody._model->get_parameter_index(quant_unpack_gather_params.pdst);
    }

    fbody._model->validate_nodes_and_infer_types();

    LOG_DEBUG("DONE");
}

////////////////////////////////////////////////////////////////////////////////
//
// Decompression Cut-off patterns
//
////////////////////////////////////////////////////////////////////////////////

//------------------------------------------------------------------------------
// Pattern: 4/8SymW16A
//
// In the diagram below, pattern on the left is identified and
// is modified to pattern in the middle:
//
//   Parameter:A  Parameter:B      Parameter:A  Parameter:B      Parameter:A
//   int4|int8    fp32|fp16           fp16      fp32|fp16             fp16
//         :      :            ->        :      :            ->        :
//         V      :                      V      :                      V
//        Convert :                     Convert :                     Convert
//          fp32  :            ->         fp32  :            ->         fp32
//           :    :                        :    :                        :
//           V    V                        V    V                        :
//    (...) Multiply           ->   (...) Multiply           ->   (...)  :
//       :    fp32                     :    fp32                     :   :
//       :     :                       :     :                       :   :
//       V     V               ->      V     V               ->      V   V
//  [MatMul|Gather]                 [MatMul|Gather]               [MatMul|Gather]
//        fp32                          fp32                          fp32
//         :                   ->        :                   ->        :
//         V                             V                             V
//
// An easy change, but how does it work? The key here is that the
// original closure tensor (Parameter:A) stays the same in the
// closure, we just make the function body think it is no longer
// int4/int8 but fp16 now. The int4/int8-to-fp16 conversion will
// happen on host (e.g., CPU) as part of the function prologue.
//
// What else we need to do here? Just store that this Parameter:A
// requires such manual conversion so we don't forget about this
// in the function prologue.
//
// If OPENVINO_NPUW_DCOFF_SCALE is YES, then the Multiply in the
// above graph also removed from the function body (as well as
// its Parameter B).
namespace SymmNoZP {

DCOFFPassBase::DCOFFPassBase(DCOffMode dcoff_mode, ov::element::Type dcoff_type, DCOFFParamRef pref)
    : m_dcoff_mode(dcoff_mode),
      m_dcoff_type(dcoff_type),
      m_params_to(pref) {}

void DCOFFPassBase::build() {
    paramA = opp::wrap_type<ov::op::v0::Parameter>();
    paramB = opp::wrap_type<ov::op::v0::Parameter>();
    toFP32 = opp::wrap_type<ov::op::v0::Convert>({paramA});
    mulply = opp::wrap_type<ov::op::v1::Multiply>({toFP32, paramB});
    transposeopt = opp::optional<ov::op::v1::Transpose>({mulply->output(0), opp::any_input()});
}

bool DCOFFPassBase::matcher_callback(ov::pass::pattern::Matcher& m) {
    auto& node_to_output = m.get_pattern_value_map();
    auto matched_nodeA = node_to_output.at(paramA).get_node_shared_ptr();
    NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeA));

    auto matched_paramA = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeA);
    auto element_type = matched_paramA->get_element_type();
    if (element_type == ov::element::i4 || element_type == ov::element::i8 || element_type == ov::element::nf4) {
        LOG_DEBUG("Matched: " << matched_paramA << ", set element type to " << m_dcoff_type);
        matched_paramA->set_element_type(m_dcoff_type);

        if (m_dcoff_mode == DCOffMode::CAST_SCALE) {
            LOG_DEBUG("Removing Multiply as part of DCOFF...");
            LOG_BLOCK();

            NPUW_ASSERT(m_dcoff_type == ov::element::f16);
            // Off-graph scaling works only for f16 target data type.
            // Extra transformation here: remove multiply, mark paramB for removal
            // MatMul/Gather will be reconnected to Convert directly

            auto matched_nodeB = node_to_output.at(paramB).get_node_shared_ptr();
            NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeB));

            auto matched_paramB = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeB);
            LOG_DEBUG("Matched: " << matched_paramB << " - parameter to remove...");

            // Record mapping from the Scale coeff paramter to the Real weight parameter
            m_params_to.get().scales[matched_paramB] = matched_paramA;

            // Disconnect Multiply and Convert from their outputs
            auto matched_mulply = uat::_(node_to_output).at_or_at(transposeopt, mulply).get_node_shared_ptr();
            auto matched_convrt = node_to_output.at(toFP32).get_node_shared_ptr();
            auto drop_outputs = [](const std::shared_ptr<ov::Node>& node) {
                for (auto&& node_outputs : node->outputs()) {
                    for (auto&& node_reader_port : node_outputs.get_target_inputs()) {
                        node_outputs.remove_target_input(node_reader_port);
                    }
                }
            };
            LOG_DEBUG("Dropping the connections...");
            drop_outputs(matched_mulply);
            drop_outputs(matched_convrt);

            LOG_DEBUG("Reconnecting the root...");
            reconnect_root_to_convert(m);

            LOG_DEBUG("Done");
        }
    }
    return false;  // root node hasn't changed
}

void DCOFFPassMatMul::build() {
    DCOFFPassBase::build();
    auto _mmin1 = opp::any_input();
    cvtopt = opp::optional<ov::op::v0::Convert>({transposeopt->output(0)});
    matmul = opp::wrap_type<ov::op::v0::MatMul>({_mmin1, cvtopt});
    register_matcher(std::make_shared<opp::Matcher>(matmul, "TagDCOFFMatMul"),
                     std::bind(&DCOFFPassMatMul::matcher_callback, this, std::placeholders::_1));
}

void DCOFFPassMatMul::reconnect_root_to_convert(ov::pass::pattern::Matcher& m) {
    // In this pattern, Convert goes to the MatMul's (root) 1st (0-based) input
    auto& node_to_output = m.get_pattern_value_map();
    auto matched_convrt = node_to_output.at(toFP32).get_node_shared_ptr();
    auto matched_matmul = node_to_output.at(matmul).get_node_shared_ptr();

    auto cvt = std::static_pointer_cast<ov::op::v0::Convert>(matched_convrt);
    auto matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_matmul);

    // NB: In case convert and matmul types don't match
    cvt->set_destination_type(matmul->inputs()[1].get_element_type());

    matched_matmul->input(1).replace_source_output(matched_convrt);
}

void DCOFFPassGather::build() {
    DCOFFPassBase::build();
    auto _gin2 = opp::any_input();
    auto _gin3 = opp::any_input();
    gather = opp::wrap_type<ov::op::v8::Gather>({transposeopt, _gin2, _gin3});
    register_matcher(std::make_shared<opp::Matcher>(gather, "TagDCOFFGather"),
                     std::bind(&DCOFFPassGather::matcher_callback, this, std::placeholders::_1));
}

void DCOFFPassGather::reconnect_root_to_convert(ov::pass::pattern::Matcher& m) {
    // In this pattern, Convert goes to the Gathers's (root) 0's input
    auto& node_to_output = m.get_pattern_value_map();
    auto matched_convrt = node_to_output.at(toFP32).get_node_shared_ptr();
    auto matched_gather = node_to_output.at(gather).get_node_shared_ptr();
    matched_gather->input(0).replace_source_output(matched_convrt);
}

}  // namespace SymmNoZP

//------------------------------------------------------------------------------
// Pattern: SymmZP, and in fact is used for GPTQ.
//
namespace SymmZP {

// As seen in ChatGLM3 and a newer LLaMa-v2:
// Since it is Symm, all zero points for all blocks must have the same
// value so NPUW will detect it and fuse to function body (so it is
// not Parameter but Const).
//
// In the diagram below, pattern on the left is identified and
// is modified to pattern in the right if type is promoted to f16
//
//   "tensor"     "zero point" "scale"
//   Parameter:A  Parameter:B  Parameter:C  >    Parameter:A
//                Const:B
//         u4      u4|f32       f16|f32     >       f16
//         :         :          :           >        :
//         V         :         :            >        V
//        Convert  Convert    :             >       Convert
//        f16|f32   f16      :              >          f32  <Const>
//            :      :      :               >           :     :
//            V      V     :                >           V     V
//            Subtract    :                 >        Reshape|Convert
//              f16|f32  :                  >             :
//               :      :                   >             V
//               V      V                   >
//               Multiply                   >
//               fp16|f32 <Const>           >
//                  :     :                 >
//                  V     V                 >
//              Reshape|Convert             >
//                    :                     >
//                    V                     >
//

DCOFFPassBase::DCOFFPassBase(DCOffMode dcoff_mode, ov::element::Type dcoff_type, DCOFFParamRef pref)
    : m_dcoff_mode(dcoff_mode),
      m_dcoff_type(dcoff_type),
      m_params_to(pref) {}

void DCOFFPassBase::build() {
    paramA = opp::wrap_type<ov::op::v0::Parameter>();
    constB = opp::wrap_type<ov::op::v0::Constant>();
    paramC = opp::wrap_type<ov::op::v0::Parameter>();
    cvtA = opp::wrap_type<ov::op::v0::Convert>({paramA});
    cvtB = opp::wrap_type<ov::op::v0::Convert>({constB});
    subtr = opp::wrap_type<ov::op::v1::Subtract>({cvtA, cvtB});
    mulply = opp::wrap_type<ov::op::v1::Multiply>({subtr, paramC});
    transposeopt = opp::optional<ov::op::v1::Transpose>({mulply->output(0), opp::any_input()});
}

bool DCOFFPassBase::matcher_callback(ov::pass::pattern::Matcher& m) {
    auto& node_to_output = m.get_pattern_value_map();
    auto matched_nodeA = node_to_output.at(paramA).get_node_shared_ptr();
    auto matched_nodeB = node_to_output.at(constB).get_node_shared_ptr();
    auto matched_nodeC = node_to_output.at(paramC).get_node_shared_ptr();

    NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeA));
    NPUW_ASSERT(ov::op::util::is_constant(matched_nodeB));
    NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeC));

    auto matched_paramA = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeA);
    auto matched_valueB = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeB);
    auto matched_paramC = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeC);

    if (ov::element::u4 == matched_paramA->get_element_type() &&
        ov::element::u4 == matched_valueB->get_element_type() &&
        ov::element::f16 == matched_paramC->get_element_type()) {
        LOG_DEBUG("Matched: " << matched_paramA << ", set element type to " << m_dcoff_type);
        matched_paramA->set_element_type(m_dcoff_type);

        if (m_dcoff_mode == DCOffMode::CAST_SCALE) {
            NPUW_ASSERT(m_dcoff_type == ov::element::f16);

            LOG_DEBUG("Matched: " << matched_valueB << " - value to remove...");
            LOG_DEBUG("Matched: " << matched_paramC << " - parameter to remove...");
            LOG_BLOCK();

            // Extra transformation here:
            // - remove Subtract + Multiply,
            // - mark paramB and paramC for removal.
            // Rshape will be reconnected to Convert directly (TODO:
            // it can be probably eliminated as well)

            // Record mapping from the Scale coeff paramter to the Real weight parameter
            m_params_to.get().zerops[matched_paramA] = matched_valueB;
            m_params_to.get().scales[matched_paramC] = matched_paramA;

            // Disconnect Multiply and Convert from their outputs
            auto matched_mulply = uat::_(node_to_output).at_or_at(transposeopt, mulply).get_node_shared_ptr();
            auto matched_convrt = node_to_output.at(cvtA).get_node_shared_ptr();
            auto drop_outputs = [](const std::shared_ptr<ov::Node>& node) {
                for (auto&& node_outputs : node->outputs()) {
                    for (auto&& node_reader_port : node_outputs.get_target_inputs()) {
                        node_outputs.remove_target_input(node_reader_port);
                    }
                }
            };
            LOG_DEBUG("Dropping the connections...");
            drop_outputs(matched_mulply);
            drop_outputs(matched_convrt);

            LOG_DEBUG("Reconnecting the root...");
            reconnect_root(m);
        }
        LOG_DEBUG("Done");
    }
    return false;  // root node hasn't changed
}

void DCOFFPassReshape1::build() {
    DCOFFPassBase::build();
    auto scalar = opp::wrap_type<ov::op::v0::Constant>();
    reshpe = opp::wrap_type<ov::op::v1::Reshape>({transposeopt, scalar});
    register_matcher(std::make_shared<opp::Matcher>(reshpe, "TagDCOFFReshape1"),
                     std::bind(&DCOFFPassReshape1::matcher_callback, this, std::placeholders::_1));
}

void DCOFFPassReshape1::reconnect_root(ov::pass::pattern::Matcher& m) {
    auto& node_to_output = m.get_pattern_value_map();
    auto matched_convrt = node_to_output.at(cvtA).get_node_shared_ptr();
    auto matched_reshpe = node_to_output.at(reshpe).get_node_shared_ptr();
    matched_reshpe->input(0).replace_source_output(matched_convrt);
}

void DCOFFPassConvert1::build() {
    DCOFFPassBase::build();
    cvtEnd = opp::wrap_type<ov::op::v0::Convert>({transposeopt});
    register_matcher(std::make_shared<opp::Matcher>(cvtEnd, "TagDCOFFConvert1"),
                     std::bind(&DCOFFPassConvert1::matcher_callback, this, std::placeholders::_1));
}

void DCOFFPassConvert1::reconnect_root(ov::pass::pattern::Matcher& m) {
    // FIXME: Two converts can be further squashed into one!
    auto& node_to_output = m.get_pattern_value_map();
    auto matched_convrt = node_to_output.at(cvtA).get_node_shared_ptr();
    auto matched_cvtEnd = node_to_output.at(cvtEnd).get_node_shared_ptr();
    matched_cvtEnd->input(0).replace_source_output(matched_convrt);
}

//------------------------------------------------------------------------------
// Pattern: LlamaGPTQ
//
// As seen in llama2_7B_chat_GPTQ:
// Since it is Symm, all zero points for all blocks must have the same
// value so NPUW will detect it and fuse to function body (so it is
// not Parameter but Const).
//
// In the diagram below, pattern on the left is identified and
// is modified to pattern in the right if type is promoted to f16
//
//   "tensor"     "zero point" "scale"
//   Parameter:A  Const:B      Parameter:C  >    Parameter:A
//         u4       f32         f32         >       f16
//         :         :          :           >        :
//         V         :         :            >        V
//        Convert    :        :             >       Convert
//         f32       :       :              >          f32
//            :      :      :               >           :
//            V      V     :                >           V
//            Subtract    :                 >        Reshape
//              f32      :                  >             :
//               :      :                   >             V
//               V      V                   >
//               Multiply                   >
//                 f32  <Const>             >
//                  :      :                >
//                  V      V                >
//                   Reshape                >
//                      :                   >
//                      V                   >
//

DCOFFPassReshape2::DCOFFPassReshape2(DCOffMode dcoff_mode, ov::element::Type dcoff_type, DCOFFParamRef pref) {
    auto paramA = opp::wrap_type<ov::op::v0::Parameter>();
    auto constB = opp::wrap_type<ov::op::v0::Constant>();
    auto paramC = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({paramA});
    auto subtr = opp::wrap_type<ov::op::v1::Subtract>({cvtA, constB});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({subtr, paramC});
    auto transposeopt = opp::optional<ov::op::v1::Transpose>({mulply->output(0), opp::any_input()});

    auto scalar = opp::wrap_type<ov::op::v0::Constant>();
    auto reshpe = opp::wrap_type<ov::op::v1::Reshape>({transposeopt, scalar});

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_nodeA = node_to_output.at(paramA).get_node_shared_ptr();
        auto matched_nodeB = node_to_output.at(constB).get_node_shared_ptr();
        auto matched_nodeC = node_to_output.at(paramC).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeA));
        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeB));
        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeC));

        auto matched_paramA = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeA);
        auto matched_valueB = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeB);
        auto matched_paramC = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeC);

        if (ov::element::u4 == matched_paramA->get_element_type() &&
            ov::element::f32 == matched_valueB->get_element_type() &&
            ov::element::f32 == matched_paramC->get_element_type()) {
            LOG_DEBUG("Matched: " << matched_paramA << ", set element type to " << dcoff_type);
            matched_paramA->set_element_type(dcoff_type);

            if (dcoff_mode == DCOffMode::CAST_SCALE) {
                NPUW_ASSERT(dcoff_type == ov::element::f16);

                LOG_DEBUG("Matched: " << matched_valueB << " - value to remove...");
                LOG_DEBUG("Matched: " << matched_paramC << " - parameter to remove...");
                LOG_BLOCK();

                // Extra transformation here:
                // - remove Subtract + Multiply,
                // - mark paramC for removal.
                // Reshape will be reconnected to Convert directly

                // Record mapping from the Scale coeff parameter to the Real weight parameter
                pref.get().zerops[matched_paramA] = matched_valueB;
                pref.get().scales[matched_paramC] = matched_paramA;

                // Disconnect Multiply and Convert from their outputs
                auto matched_mulply = uat::_(node_to_output).at_or_at(transposeopt, mulply).get_node_shared_ptr();
                auto matched_convrt = node_to_output.at(cvtA).get_node_shared_ptr();
                auto drop_outputs = [](std::shared_ptr<ov::Node> node) {
                    for (auto&& node_outputs : node->outputs()) {
                        for (auto&& node_reader_port : node_outputs.get_target_inputs()) {
                            node_outputs.remove_target_input(node_reader_port);
                        }
                    }
                };
                LOG_DEBUG("Dropping the connections...");
                drop_outputs(matched_mulply);
                drop_outputs(matched_convrt);

                LOG_DEBUG("Reconnecting the Root...");
                auto matched_reshpe = node_to_output.at(reshpe).get_node_shared_ptr();
                matched_reshpe->input(0).replace_source_output(matched_convrt);
            }
            LOG_DEBUG("Done");
        }
        return false;  // root node hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(reshpe, "TagDCOFFReshape2"), std::move(callback));
}

// Pattern: Phi-3 4SymW16A
//
//
//   "tensor"       "scale"           >            "tensor"
//    Param:A       Param:C           >             Param:A
//      i4          f16|f32           >              f16
//       :           :                >               :
//       V          :                 >               V
//     Convert     :                  >              Convert
//     f16|f32    :                   >                f32
//        :      :                    >
//        V      V                    >
//        Multiply                    >
//         f16|f32                    >
//            :                       >
//            :                       >
//            V                       >
//         Convert

DCOFFPassReshape3::DCOFFPassReshape3(DCOffMode dcoff_mode, ov::element::Type dcoff_type, DCOFFParamRef pref) {
    auto paramA = opp::wrap_type<ov::op::v0::Parameter>();
    auto paramC = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({paramA});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({cvtA, paramC});
    auto cvt = opp::wrap_type<ov::op::v0::Convert>({mulply});
    auto transposeopt = opp::optional<ov::op::v1::Transpose>({cvt->output(0), opp::any_input()});

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_nodeA = node_to_output.at(paramA).get_node_shared_ptr();
        auto matched_nodeC = node_to_output.at(paramC).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeA));
        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeC));

        auto matched_paramA = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeA);
        auto matched_paramC = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeC);

        if (ov::element::i4 == matched_paramA->get_element_type() &&
            (ov::element::f16 == matched_paramC->get_element_type() ||
             ov::element::f32 == matched_paramC->get_element_type())) {
            LOG_DEBUG("Matched: " << matched_paramA << ", set element type to " << dcoff_type);
            matched_paramA->set_element_type(dcoff_type);

            if (dcoff_mode == DCOffMode::CAST_SCALE) {
                NPUW_ASSERT(dcoff_type == ov::element::f16);

                LOG_DEBUG("Matched: " << matched_paramC << " - parameter to remove...");
                LOG_BLOCK();

                // Extra transformation here:
                // - remove Multiply + Intermediate Convert
                // - mark paramC for removal.
                // Convert will be reconnected to paramA directly.

                // Record mapping from the Scale coeff parameter to the Real weight parameter
                pref.get().scales[matched_paramC] = matched_paramA;

                // Disconnect Multiply and Convert from their outputs
                auto matched_mulply = node_to_output.at(mulply).get_node_shared_ptr();
                auto matched_convrt = node_to_output.at(cvtA).get_node_shared_ptr();
                auto drop_outputs = [](std::shared_ptr<ov::Node> node) {
                    for (auto&& node_outputs : node->outputs()) {
                        for (auto&& node_reader_port : node_outputs.get_target_inputs()) {
                            node_outputs.remove_target_input(node_reader_port);
                        }
                    }
                };
                LOG_DEBUG("Dropping the connections...");
                drop_outputs(matched_mulply);
                drop_outputs(matched_convrt);

                LOG_DEBUG("Reconnecting the Root...");
                auto matched_cvt = uat::_(node_to_output).at_or_at(transposeopt, cvt).get_node_shared_ptr();
                matched_cvt->input(0).replace_source_output(matched_paramA);
            }
            LOG_DEBUG("Done");
        }
        return false;  // root node hasn't changed
    };

    register_matcher(std::make_shared<opp::Matcher>(transposeopt, "TagDCOFFPassReshape3"), std::move(callback));
}

// Pattern: i4 group-quant
//
//
//   "tensor"       "scale"           >            "tensor"
//    Param:A       Param:C           >             Param:A
//      i4          f16|f32           >              f16
//       :           :                >               :
//       V          :                 >               V
//     Convert     :                  >            [ Convert]
//     f16|f32    :                   >            [   f32  ]
//        :      :                    >                :
//        V      V                    >                V
//        Multiply                    >              Reshape
//         f16|f32                    >              f16|f32
//            :                       >
//            :                       >
//         Reshape                    >
//         f16|f32                    >

DCOFFPassReshape4::DCOFFPassReshape4(DCOffMode dcoff_mode, ov::element::Type dcoff_type, DCOFFParamRef pref) {
    auto paramA = opp::wrap_type<ov::op::v0::Parameter>();
    auto paramC = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({paramA});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({cvtA, paramC});
    auto transposeopt = opp::optional<ov::op::v1::Transpose>({mulply->output(0), opp::any_input()});
    auto scalar = opp::wrap_type<ov::op::v0::Constant>();
    auto reshape = opp::wrap_type<ov::op::v1::Reshape>({transposeopt, scalar});

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_nodeA = node_to_output.at(paramA).get_node_shared_ptr();
        auto matched_nodeC = node_to_output.at(paramC).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeA));
        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeC));

        auto matched_paramA = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeA);
        auto matched_paramC = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeC);

        const auto& matched_out_mulply = node_to_output.at(mulply);

        if (ov::element::i4 == matched_paramA->get_element_type() &&
            (ov::element::f16 == matched_paramC->get_element_type() ||
             ov::element::f32 == matched_paramC->get_element_type())) {
            LOG_DEBUG("Matched: " << matched_paramA << ", set element type to " << dcoff_type);
            matched_paramA->set_element_type(dcoff_type);

            if (dcoff_mode == DCOffMode::CAST_SCALE) {
                NPUW_ASSERT(dcoff_type == ov::element::f16);

                LOG_DEBUG("Matched: " << matched_paramC << " - parameter to remove...");
                LOG_BLOCK();

                // Record mapping from the Scale coeff parameter to the Real weight parameter
                pref.get().scales[matched_paramC] = matched_paramA;

                std::shared_ptr<ov::Node> new_rshp_in = matched_paramA;
                if (matched_out_mulply.get_element_type() == ov::element::f32) {
                    new_rshp_in = std::make_shared<ov::op::v0::Convert>(matched_paramA, ov::element::f32);
                }

                LOG_DEBUG("Reconnecting the Root...");
                auto matched_reshape = uat::_(node_to_output).at_or_at(transposeopt, reshape).get_node_shared_ptr();
                matched_reshape->input(0).replace_source_output(new_rshp_in);
            }
            LOG_DEBUG("Done");
        }
        return false;  // root node hasn't changed
    };

    register_matcher(std::make_shared<opp::Matcher>(reshape, "TagDCOFFPassReshape4"), std::move(callback));
}

//------------------------------------------------------------------------------
// Pattern: 4SymW16A for CWAI
//
// Note: it is the same pattern as in above, but it is called in the different
// function processing pipeline and at a different stage. The purpose is different
// too - preserve Scale tensors in the function bodies when folding is not done.
// So it doesn't really transform anything, just collecting the information
//
// FIXME: Think how it can be unified with the above
//
//   "tensor"   "zero point"  "scale"
//    Const:A      Const:B    Const:C
//         u4      u4|f32    f16|f32
//         :         :          :
//         V         :         :
//        Convert  Convert    :
//        f16|f32   f16      :
//            :      :      :
//            V      V     :
//            Subtract    :
//              f16|f32  :
//               :      :
//               V      V
//               Multiply
//               fp16|f32

CWAI1::CWAI1(CWAI1::Results scales) {
    auto constA = opp::wrap_type<ov::op::v0::Constant>();
    auto constB = opp::wrap_type<ov::op::v0::Constant>();
    auto constC = opp::wrap_type<ov::op::v0::Constant>();
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({constA});
    auto cvtB = opp::wrap_type<ov::op::v0::Convert>({constB});
    auto subtr = opp::wrap_type<ov::op::v1::Subtract>({cvtA, cvtB});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({subtr, constC});

    auto matcher_callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_nodeA = node_to_output.at(constA).get_node_shared_ptr();
        auto matched_nodeB = node_to_output.at(constB).get_node_shared_ptr();
        auto matched_nodeC = node_to_output.at(constC).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeA));
        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeB));
        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeC));

        auto matched_valueA = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeA);
        auto matched_valueB = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeB);
        auto matched_valueC = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeC);

        if (ov::element::u4 == matched_valueA->get_element_type() &&
            (ov::element::u4 == matched_valueB->get_element_type() ||
             ov::element::f32 == matched_valueB->get_element_type()) &&
            (ov::element::f16 == matched_valueC->get_element_type() ||
             ov::element::f32 == matched_valueC->get_element_type())) {
            LOG_DEBUG("Matched: " << matched_valueC);
            scales.get().push_back(matched_valueC);
        }
        return false;  // passive collector - graph unchanged, let other matchers run on the same root
    };  // matcher_callback

    register_matcher(std::make_shared<opp::Matcher>(mulply, "TagCWAI1"), std::move(matcher_callback));
}

// FIXME: Think how it can be unified with the above. THIS is the GPTQ verision
//
//   "tensor"   "zero point"  "scale"
//    Const:A      Const:B    Const:C
//         u4       f32       f16|f32
//         :         :          :
//         V         :         :
//        Convert    :        :
//           f32     :       :
//            :      :      :
//            V      V     :
//            Subtract    :
//              f16|f32  :
//               :      :
//               V      V
//               Multiply
//               fp16|f32

CWAI2::CWAI2(CWAI2::Results scales) {
    auto constA = opp::wrap_type<ov::op::v0::Constant>();
    auto constB = opp::wrap_type<ov::op::v0::Constant>();
    auto constC = opp::wrap_type<ov::op::v0::Constant>();
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({constA});
    auto subtr = opp::wrap_type<ov::op::v1::Subtract>({cvtA, constB});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({subtr, constC});

    auto matcher_callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_nodeA = node_to_output.at(constA).get_node_shared_ptr();
        auto matched_nodeB = node_to_output.at(constB).get_node_shared_ptr();
        auto matched_nodeC = node_to_output.at(constC).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeA));
        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeB));
        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeC));

        auto matched_valueA = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeA);
        auto matched_valueB = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeB);
        auto matched_valueC = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeC);

        if (ov::element::u4 == matched_valueA->get_element_type() &&
            ov::element::f32 == matched_valueB->get_element_type() &&
            (ov::element::f16 == matched_valueC->get_element_type() ||
             ov::element::f32 == matched_valueC->get_element_type())) {
            LOG_DEBUG("Matched: " << matched_valueC);
            scales.get().push_back(matched_valueC);
        }
        return false;  // passive collector - graph unchanged, let other matchers run on the same root
    };  // matcher_callback

    register_matcher(std::make_shared<opp::Matcher>(mulply, "TagCWAI2"), std::move(matcher_callback));
}

// Keep the Weight scales as Constants in Graph
// The patern matching has been generalized for the following cases in the Graph. fp32 (non-compressed), fp16
// (compressed), slice, non-slice:
//
//   "tensor"       "scale"
//    Const:A       Const:C
//      i4          f16|f32
//       :             :
//       V             V
//     Slice        Convert
//   (optional)     fp16|f32
//       :         (optional)
//       V             :
//    Convert          V
//    f16|f32        Slice
//       :         (optional)
//       :            :
//       :          :
//       :        :
//       :      :
//       V      V
//       Multiply
//        f16|f32
//           :
//           V
//         MatMul
//         f16|f32
//
CWAI3::CWAI3(CWAI3::Results scales) {
    auto constA = opp::wrap_type<ov::op::v0::Constant>();
    auto constC = opp::wrap_type<ov::op::v0::Constant>();
    auto sliceA = opp::optional<ov::op::v8::Slice>(
        {constA->output(0), opp::any_input(), opp::any_input(), opp::any_input(), opp::any_input()});
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({sliceA});
    auto cvtC = opp::optional<ov::op::v0::Convert>({constC->output(0)});
    auto sliceC = opp::optional<ov::op::v8::Slice>(
        {cvtC->output(0), opp::any_input(), opp::any_input(), opp::any_input(), opp::any_input()});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({cvtA, sliceC});
    auto matmul = opp::wrap_type<ov::op::v0::MatMul>({opp::any_input(), mulply});

    auto matcher_callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_node_A = node_to_output.at(constA).get_node_shared_ptr();
        auto matched_node_C = node_to_output.at(constC).get_node_shared_ptr();
        auto matched_node_matmul = node_to_output.at(matmul).get_node_shared_ptr();

        auto matched_A = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_A);
        auto matched_C = std::static_pointer_cast<ov::op::v0::Constant>(matched_node_C);
        auto matched_matmul = std::static_pointer_cast<ov::op::v0::MatMul>(matched_node_matmul);

        if ((ov::element::f16 == matched_C->get_element_type() || ov::element::f32 == matched_C->get_element_type()) &&
            (ov::element::f16 == matched_matmul->get_element_type() ||
             ov::element::f32 == matched_matmul->get_element_type()) &&
            (ov::element::i4 == matched_A->get_element_type() || ov::element::nf4 == matched_A->get_element_type() ||
             ov::element::i8 == matched_A->get_element_type())) {
            auto matched_C_shape = matched_C->output(0).get_shape();

            if (matched_C_shape.size() == 2 && matched_matmul->get_transpose_b()) {
                scales.get().push_back(matched_C);
                LOG_DEBUG("Matched: " << matched_C->get_friendly_name());
                return false;  // root hasn't changed
            }
        }
        return false;  // root hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(matmul, "TagCWAI3"), std::move(matcher_callback));
}

// As seen in LLaMa-v2-7b:
// Since it is Symm, all zero points for all blocks must have the same
// value so NPUW will detect it and fuse to function body (so it is
// not Parameter but Const).

// In the diagram below, pattern on the left is identified and
// is modified to pattern in the right:
//
//   "tensor"     "zero point" "scale"
//   Parameter:A  Parameter:B  Parameter:C  >    Parameter:A
//                Const:B                   >
//         u4       f32         f32         >       f16
//         :         :          :           >        :
//         V         :         :            >        V
//        Convert    :        :             >       Convert
//        f16|f32    :       :              >          f32  <Const>
//            :      :      :               >           :     :
//            V      V     :                >           V     V
//            Subtract    :                 >           Reshape
//              f16|f32  :                  >             :
//               :      :                   >             V
//               V      V                   >
//               Multiply                   >
//               fp16|f32 <Const>           >
//                  :     :                 >
//                  V     V                 >
//                  Reshape                 >
//                    :                     >
//                    V                     >
//

// Implementation TBD

}  // namespace SymmZP

//------------------------------------------------------------------------------
// Pattern: ASymmZP, weights with asymmetric quantization
//
namespace AsymmZP {
// As seen in asymmetric TinyLlama:
// Since it is ASymm, all zero points for all blocks have different
// values so they will be Parameters but not Constants.
//
// In the diagram below, pattern on the left is identified and
// is modified to pattern in the right if type is promoted to f16
//
//   "tensor"     "zero point" "scale"
//   Parameter:A  Parameter:B  Parameter:C  >    Parameter:A
//         u4        u4        f16          >       f16     <Const>
//         :         :          :           >        :         :
//         V         :         :            >        V         V
//        Convert  Convert    :             >       Reshape|Convert
//           f16    f16      :              >
//            :      :      :               >
//            V      V     :                >
//            Subtract    :                 >
//              f16      :                  >
//               :      :                   >
//               V      V                   >
//               Multiply                   >
//               fp16  <Const>              >
//                  :     :                 >
//                  V     V                 >
//              Reshape|Convert             >
//                    :                     >
//                    V                     >
//
DCOFFPassReshape::DCOFFPassReshape(DCOffMode dcoff_mode, ov::element::Type dcoff_type, DCOFFParamRef pref) {
    auto paramA = opp::wrap_type<ov::op::v0::Parameter>();
    auto paramB = opp::wrap_type<ov::op::v0::Parameter>();
    auto paramC = opp::wrap_type<ov::op::v0::Parameter>();
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({paramA});
    auto cvtB = opp::wrap_type<ov::op::v0::Convert>({paramB});
    auto subtr = opp::wrap_type<ov::op::v1::Subtract>({cvtA, cvtB});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({subtr, paramC});
    auto transposeopt = opp::optional<ov::op::v1::Transpose>({mulply->output(0), opp::any_input()});

    auto scalar = opp::wrap_type<ov::op::v0::Constant>();
    auto reshpe = opp::wrap_type<ov::op::v1::Reshape>({transposeopt, scalar});

    auto callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_nodeA = node_to_output.at(paramA).get_node_shared_ptr();
        auto matched_nodeB = node_to_output.at(paramB).get_node_shared_ptr();
        auto matched_nodeC = node_to_output.at(paramC).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeA));
        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeB));
        NPUW_ASSERT(ov::op::util::is_parameter(matched_nodeC));

        auto matched_paramA = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeA);
        auto matched_paramB = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeB);
        auto matched_paramC = std::static_pointer_cast<ov::op::v0::Parameter>(matched_nodeC);

        if (ov::element::u4 == matched_paramA->get_element_type() &&
            ov::element::u4 == matched_paramB->get_element_type() &&
            ov::element::f16 == matched_paramC->get_element_type()) {
            LOG_DEBUG("Matched: " << matched_paramA << ", set element type to " << dcoff_type);
            matched_paramA->set_element_type(dcoff_type);

            if (dcoff_mode == DCOffMode::CAST_SCALE) {
                NPUW_ASSERT(dcoff_type == ov::element::f16);

                LOG_DEBUG("Matched: " << matched_paramB << " - value to remove...");
                LOG_DEBUG("Matched: " << matched_paramC << " - parameter to remove...");
                LOG_BLOCK();

                // Extra transformation here:
                // - remove Subtract + Multiply,
                // - mark paramC for removal.
                // Reshape will be reconnected to ParamA directly

                // Record mapping from the Scale coeff parameter to the Real weight parameter
                pref.get().zerops_asymm[matched_paramA] = matched_paramB;
                pref.get().scales[matched_paramC] = matched_paramA;

                // Disconnect Multiply and Convert from their outputs
                auto matched_mulply = uat::_(node_to_output).at_or_at(transposeopt, mulply).get_node_shared_ptr();
                auto matched_convrt = node_to_output.at(cvtA).get_node_shared_ptr();
                auto drop_outputs = [](std::shared_ptr<ov::Node> node) {
                    for (auto&& node_outputs : node->outputs()) {
                        for (auto&& node_reader_port : node_outputs.get_target_inputs()) {
                            node_outputs.remove_target_input(node_reader_port);
                        }
                    }
                };
                LOG_DEBUG("Dropping the connections...");
                drop_outputs(matched_mulply);
                drop_outputs(matched_convrt);

                LOG_DEBUG("Reconnecting the Root...");
                auto matched_reshpe = node_to_output.at(reshpe).get_node_shared_ptr();
                matched_reshpe->input(0).replace_source_output(matched_paramA);
            }
            LOG_DEBUG("Done");
        }
        return false;  // root node hasn't changed
    };
    register_matcher(std::make_shared<opp::Matcher>(reshpe, "TagDCOFFReshape"), std::move(callback));
}

// Soft CWAI for asymmetric per-channel quantization. Unlike the active
// DCOFFPassReshape above, this is a passive collector: it identifies the
// zero-point and scale Constants feeding the dequantization chain and
// asks the partitioner to keep them as Constants in the function body
// (via consts_to_keep). Only the quantized weight Const is then cut to
// a Parameter and routed to the shared bank, so prefill/decode dedup the
// large weight tensors while the NPU compiler still sees a fully
// const-folded dequant chain at the MatMul input.
//
//   "tensor"     "zero point" "scale"
//   Const:A      Const:B      Const:C
//      u2|u4|u8     f32         f16|f32
//        :          :            :
//        V          :            :
//      Convert      :            :
//       f32         :            :
//        :          :            :
//        V          V            :
//        Subtract                :
//          f32                   :
//           :                    :
//           V                    V
//           Multiply
//            f16|f32
//
CWAI::CWAI(CWAI::Results to_keep) {
    auto constA = opp::wrap_type<ov::op::v0::Constant>();
    auto constB = opp::wrap_type<ov::op::v0::Constant>();
    auto constC = opp::wrap_type<ov::op::v0::Constant>();
    auto cvtA = opp::wrap_type<ov::op::v0::Convert>({constA});
    auto subtr = opp::wrap_type<ov::op::v1::Subtract>({cvtA, constB});
    auto mulply = opp::wrap_type<ov::op::v1::Multiply>({subtr, constC});

    auto matcher_callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();
        auto matched_nodeA = node_to_output.at(constA).get_node_shared_ptr();
        auto matched_nodeB = node_to_output.at(constB).get_node_shared_ptr();
        auto matched_nodeC = node_to_output.at(constC).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeA));
        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeB));
        NPUW_ASSERT(ov::op::util::is_constant(matched_nodeC));

        auto matched_valueA = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeA);
        auto matched_valueB = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeB);
        auto matched_valueC = std::static_pointer_cast<ov::op::v0::Constant>(matched_nodeC);

        const auto& tA = matched_valueA->get_element_type();
        const auto& tB = matched_valueB->get_element_type();
        const auto& tC = matched_valueC->get_element_type();

        const bool weight_ok = (tA == ov::element::u2 || tA == ov::element::u4 || tA == ov::element::u8);
        const bool zp_ok = (tB == ov::element::f32);
        const bool scale_ok = (tC == ov::element::f16 || tC == ov::element::f32);

        if (weight_ok && zp_ok && scale_ok) {
            LOG_DEBUG("Matched (asymm CWAI): keep ZP " << matched_valueB << " and scale " << matched_valueC);
            to_keep.get().push_back(matched_valueB);
            to_keep.get().push_back(matched_valueC);
        }
        return false;  // root hasn't changed
    };

    register_matcher(std::make_shared<opp::Matcher>(mulply, "TagAsymmCWAI"), std::move(matcher_callback));
}
}  // namespace AsymmZP

//------------------------------------------------------------------------------
// Pattern: RMSNorm soft CWAI
//
// Soft CWAI for the RMSNorm decomposition emitted by ov::decomposition::rms_norm
// (see src/common/transformations/src/decompositions/rms_norm.cpp). Like
// AsymmZP::CWAI above this is a passive collector: it matches the canonical
// decomposition graph and asks the partitioner to keep its Constants in the
// function body (via consts_to_keep) so they don't get promoted to Parameters
// by the CWAI cut. Without this, gamma (per-channel weight, the largest of the
// constants) becomes a Parameter, defeating the const-folding the NPU compiler
// expects on the RMSFusion input chain.
//
//          x                         (any input — Parameter or activation)
//          :       Const:exp2 (==2)
//          V       :
//          Power ..:
//           :        Const:axes
//           V        :
//           ReduceMean
//             :       Const:eps
//             V       :
//             Add ....:
//              :
//              V
//              Sqrt
//               :     Const:expN1 (==-1)
//               V     :
//               Power :
//                :
//                V
//   x .........> Multiply
//                  :         Const:gamma
//                  V         :
//                  Multiply <:
//                    :
//                    V
//
// All five Constants (exp2, axes, eps, expN1, gamma) are recorded so they are
// preserved in the function body when func_group.consts_to_keep is consulted
// during the parameter-cut pass.

namespace RMSNorm {
CWAI::CWAI(CWAI::Results to_keep) {
    auto x = opp::any_input();

    auto exp2 = opp::wrap_type<ov::op::v0::Constant>();
    auto power_sq = opp::wrap_type<ov::op::v1::Power>({x, exp2});

    auto axes = opp::wrap_type<ov::op::v0::Constant>();
    auto reduce_mean = opp::wrap_type<ov::op::v1::ReduceMean>({power_sq, axes});

    auto eps = opp::wrap_type<ov::op::v0::Constant>();
    auto add_eps = opp::wrap_type<ov::op::v1::Add>({reduce_mean, eps});

    auto sqrt = opp::wrap_type<ov::op::v0::Sqrt>({add_eps});

    auto exp_neg1 = opp::wrap_type<ov::op::v0::Constant>();
    auto inv_rms = opp::wrap_type<ov::op::v1::Power>({sqrt, exp_neg1});

    auto x_mul = opp::wrap_type<ov::op::v1::Multiply>({opp::any_input(), inv_rms});

    auto gamma = opp::wrap_type<ov::op::v0::Constant>();
    auto gamma_mul = opp::wrap_type<ov::op::v1::Multiply>({gamma, x_mul});

    auto matcher_callback = [=](ov::pass::pattern::Matcher& m) {
        auto& node_to_output = m.get_pattern_value_map();

        auto matched_exp2 = node_to_output.at(exp2).get_node_shared_ptr();
        auto matched_axes = node_to_output.at(axes).get_node_shared_ptr();
        auto matched_eps = node_to_output.at(eps).get_node_shared_ptr();
        auto matched_exp_neg1 = node_to_output.at(exp_neg1).get_node_shared_ptr();
        auto matched_gamma = node_to_output.at(gamma).get_node_shared_ptr();

        NPUW_ASSERT(ov::op::util::is_constant(matched_exp2));
        NPUW_ASSERT(ov::op::util::is_constant(matched_axes));
        NPUW_ASSERT(ov::op::util::is_constant(matched_eps));
        NPUW_ASSERT(ov::op::util::is_constant(matched_exp_neg1));
        NPUW_ASSERT(ov::op::util::is_constant(matched_gamma));

        auto exp2_const = std::static_pointer_cast<ov::op::v0::Constant>(matched_exp2);
        auto axes_const = std::static_pointer_cast<ov::op::v0::Constant>(matched_axes);
        auto eps_const = std::static_pointer_cast<ov::op::v0::Constant>(matched_eps);
        auto exp_neg1_const = std::static_pointer_cast<ov::op::v0::Constant>(matched_exp_neg1);
        auto gamma_const = std::static_pointer_cast<ov::op::v0::Constant>(matched_gamma);

        // Confirm the two Power exponents are the rms_norm sentinels (2 and -1):
        // the pattern is otherwise generic (Power-ReduceMean-Add-Sqrt-Power-Mul-Mul)
        // and could match unrelated chains in the body.
        float exp2_val = 0.f;
        float exp_neg1_val = 0.f;
        if (!ov::op::util::get_single_value(exp2_const, exp2_val) || exp2_val != 2.f) {
            return false;
        }
        if (!ov::op::util::get_single_value(exp_neg1_const, exp_neg1_val) || exp_neg1_val != -1.f) {
            return false;
        }

        LOG_DEBUG("Matched (RMSNorm CWAI): keep gamma " << gamma_const << ", axes " << axes_const << ", eps "
                                                        << eps_const << ", exp2 " << exp2_const << ", expN1 "
                                                        << exp_neg1_const);
        to_keep.get().push_back(gamma_const);
        to_keep.get().push_back(axes_const);
        to_keep.get().push_back(eps_const);
        to_keep.get().push_back(exp2_const);
        to_keep.get().push_back(exp_neg1_const);
        return false;  // passive collector
    };

    register_matcher(std::make_shared<opp::Matcher>(gamma_mul, "TagRMSNormCWAI"), std::move(matcher_callback));
}
}  // namespace RMSNorm
}  // namespace patterns
}  // namespace npuw
}  // namespace ov
