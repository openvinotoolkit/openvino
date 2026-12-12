// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "registry/implementation_manager.hpp"
#include "intel_gpu/primitives/implementation_desc.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "pass_manager.h"
#include "program_node.h"
#include "permute_inst.h"
#include "reorder_inst.h"
#include "reshape_inst.h"
#include "openvino/core/except.hpp"
#include "intel_gpu/primitives/deconvolution.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "to_string_utils.h"
#include "fully_connected_inst.h"
#include "registry/registry.hpp"
#if OV_GPU_WITH_CM
#include "impls/cm/fully_connected_woq_u2.hpp"
#endif
#include <iostream>
#include <sstream>
#include <intel_gpu/primitives/fully_connected.hpp>


using namespace cldnn;

namespace {

void print_selected_formats(const program_node& n) {
    std::stringstream ss;
    ov::write_all_to_stream(ss, "select_preferred_formats:", n.id(), ":\n");

    const auto& in_fmts = n.get_preferred_input_fmts();
    const auto& out_fmts = n.get_preferred_output_fmts();

    for (size_t i = 0; i < in_fmts.size(); i++) {
        ss << "\tIn " << i << ": " << fmt_to_str(in_fmts[i]) << std::endl;
    }

    for (size_t i = 0; i < out_fmts.size(); i++) {
        ss << "\tOut " << i << ": " << fmt_to_str(out_fmts[i]) << std::endl;
    }
    GPU_DEBUG_LOG << ss.str() << std::endl;
}

void optimize_conv_permute(program_node& node) {
    // In conv-permute pattern, sets the output format of conv to byxf so that permute can be optimized.
    // ex) oneDNN convolution -> (byxf) -> permute -> (bfyx) -> output
    //     output layout of convolution: byxf [b:1, f:128, y:2, x:2]
    //     output layout of permute:     bfyx [b:1, f:2, y:2, x:128]
    // In this case, it can be handled by changing only the shape of permute without the kernel execution.
    if (node.get_output_layout().get_rank() == 4
        && node.get_users().size() == 1 && node.get_users().front()->is_type<permute>()) {
        auto& pnode = node.get_users().front()->as<permute>();
        auto can_optimize_permute = pnode.get_output_layout().data_type == node.get_output_layout().data_type
            && !pnode.has_fused_primitives()
            && !pnode.is_output() && pnode.get_input_layout(0).is_static()
            && pnode.is_rotating_except_batch();
        if (can_optimize_permute) {
            node.set_preferred_output_fmt(0, format::byxf);
            pnode.init_preferred_fmt(1, 1);
            pnode.set_preferred_input_fmt(0, cldnn::format::byxf);
            pnode.set_preferred_output_fmt(0, cldnn::format::bfyx);
            pnode.can_be_optimized(true);
        }
    }
}

void optimize_permute_conv(program_node& node) {
    // Goal: Eliminate the Reorder by aligning connection to byxf
    if (node.get_dependencies().empty()) {
        return;
    }

    auto& dep = node.get_dependency(0);

    // Dependency must be a Permute node (not network output)
    if (!dep.is_type<permute>() || dep.is_output()) {
        return;
    }

    if ((node.get_users().size() != 1) || (node.get_output_layout().get_rank() != 4)) {
        return;
    }

    auto& pnode = dep.as<permute>();

    if (pnode.get_output_layout().data_type != node.get_output_layout().data_type) {
        return;
    }

    // NHWC <-> NCHW (ensures reverse rotation pattern)
    if (!pnode.is_reverse_rotating_except_batch()) {
        return;
    }

    auto pnode_upstream_fmt = pnode.get_dependency(0).get_preferred_output_fmt();
    auto node_fmt = node.get_preferred_output_fmt();

    bool is_compatible_format = ((pnode_upstream_fmt == format::bfyx || pnode_upstream_fmt == format::any)
                                && (node_fmt == format::byxf));

    if (!is_compatible_format) {
        return;
    }

    // Set the layouts so that the memory buffer is re-interpreted rather than physically shuffled.
    node.set_preferred_input_fmt(0, format::byxf);

    // Set Permute Input to match upstream format
    pnode.set_preferred_input_fmt(0, format::bfyx);

    // This aligns with the Pre-Transpose memory, allowing it to be a zero copy optimization.
    // alternative approach is to force the Permute node to set output fmt to match convolution input fmt
    // which will eliminate reorder before convolution: pnode.set_preferred_output_fmt(0, node.get_preferred_input_fmt())
    // however, for non planar blocked format (b_fs_yx_fsv16) The kernel has to calculate complex offsets to pack 16 channels together into a block.
    // and may degrade performance which may possibly be not visible for small input like 56x56
    // as small working set the working set fits largely in the GPU L2 cache. And penalty for complex addressing calculation
    // may get masked by high L2 bandwidth.
    pnode.set_preferred_output_fmt(0, format::byxf);

    if (!pnode.has_fused_primitives()) {
        pnode.can_be_optimized(true);
    }
}

void optimize_conv_reshape_reorder(program_node& node) {
    // A rank-changing ov::Reshape is lowered to "reorder(planar) -> reshape" at plugin build time
    // (see CreateCommonReshapeOp in plugin/ops/reshape.cpp), because cldnn reshape assumes a planar
    // input. If the producing convolution emits that planar format itself, the reorder becomes a
    // pure buffer reinterpret and remove_redundant_reorders drops it.
    // ex) conv (b_fs_yx_fsv16 [b:6, f:256, y:108, x:108]) -> reorder (bfyx [b:6, f:256, y:11664, x:1]) -> reshape
    //     becomes conv (bfyx) -> (reorder optimized out) -> reshape
    if (node.is_output() || node.get_users().size() != 1) {
        return;
    }

    auto& user = *node.get_users().front();
    if (!user.is_type<reorder>() || user.is_output() || user.get_users().size() != 1) {
        return;
    }

    auto& r_node = user.as<reorder>();
    if (!r_node.is_simple_reorder() || !r_node.get_users().front()->is_type<reshape>()) {
        return;
    }

    const auto& conv_layout = node.get_output_layout(false);
    const auto& reorder_layout = r_node.get_output_layout(false);
    if (conv_layout.is_dynamic() || reorder_layout.is_dynamic()) {
        return;
    }

    // Mirror the default-format branch of layout::compatible(), which is what lets
    // remove_redundant_reorders reinterpret the buffer instead of copying it.
    if (!format::is_default_format(reorder_layout.format)) {
        return;
    }

    if (conv_layout.get_rank() != reorder_layout.format.dimension()) {
        return;
    }

    if (conv_layout.data_type != reorder_layout.data_type) {
        return;
    }

    if (conv_layout.data_padding || reorder_layout.data_padding) {
        return;
    }

    if (conv_layout.get_linear_size() != reorder_layout.get_linear_size()) {
        return;
    }

    node.set_preferred_output_fmt(0, reorder_layout.format);
}

} // namespace

void select_preferred_formats::run(program& p) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, "pass::select_preferred_formats");

#ifdef ENABLE_ONEDNN_FOR_GPU
    auto& engine = p.get_engine();
    if (!p.get_layout_optimizer().is_empty_onednn_impls_optimization_attribute()) {
        engine.create_onednn_engine(p.get_config());
    }
#endif  // ENABLE_ONEDNN_FOR_GPU

    auto forcing_map = p.get_config().get_force_implementations();

    // Returns the chosen factory, if any.
    auto select_formats_for = [&](program_node* n) -> std::shared_ptr<ImplementationManager> {
        n->recalc_output_layout();
        if (n->is_input() || !n->is_in_data_flow()) {
            return nullptr;
        }

        auto forced_fmt = format::any;
        auto forced_impl = impl_types::any;

        if (std::find_if(forcing_map.begin(), forcing_map.end(),
                [&n](const std::pair<std::string, ov::intel_gpu::ImplementationDesc>& it) {
                    return (it.first == n->id() && it.second.output_format != format::any);
                }) != forcing_map.end()) {
            forced_fmt = forcing_map.at(n->id()).output_format;
            forced_impl = forcing_map.at(n->id()).impl_type;
        }

        const auto& params = n->get_kernel_impl_params();
        auto shape_type = ImplementationManager::get_shape_type(*params);
        // temporary set format to any as we need to query that from impl and don't want impl to be rejected
        // also drop padding as it may be handled later
        auto factory = test_format<std::shared_ptr<ImplementationManager>>(*n, format::any,
            [&shape_type](program_node& n) {
                return test_no_input_pad<std::shared_ptr<ImplementationManager>>(n, [&shape_type](program_node& n) {
                    return n.type()->choose_impl(n, shape_type);
            });
        });

        if (factory) {
#ifdef OV_GPU_VENDOR_NVIDIA
            // test_format() above probes the node with the default (plain) format, so the factory may be an
            // implementation that validate() rejects once the real layouts are taken into account. Applying
            // the preferred formats of an implementation that will not be selected in compile_graph leaves a
            // stale preference behind, which turns into a reorder that changes the layout of this node.
            if (!factory->validate(*n)) {
                return nullptr;
            }
#endif
            try {
                auto fmts = factory->query_formats(*n);
                for (size_t i = 0; i < fmts.first.size(); i++) {
                    n->set_preferred_input_fmt(i, fmts.first[i]);
                }
                for (size_t i = 0; i < fmts.second.size(); i++) {
                    n->set_preferred_output_fmt(i, fmts.second[i]);
                }

                if ((forced_impl & factory->get_impl_type()) == factory->get_impl_type() && forced_fmt != format::any) {
                    n->set_preferred_output_fmt(0, forced_fmt);
                }
                if (factory->get_impl_type() == impl_types::onednn && (n->is_type<convolution>() || n->is_type<deconvolution>())) {
                    optimize_conv_permute(*n);
                    optimize_permute_conv(*n);
                    optimize_conv_reshape_reorder(*n);
                }
            } catch (std::exception& exception) {
                GPU_DEBUG_LOG << "WARNING(select_preferred_formats): " << exception.what() << std::endl;
            }
            print_selected_formats(*n);
        }
        if (n->is_type<fully_connected>()) {
            const auto& fc_prim = n->as<fully_connected>().get_primitive();
            size_t decompression_param_idx =
                fc_prim->bias.is_valid() ? 3 : 2;

            if (fc_prim->decompression_scale.is_valid()) {
                if (n->get_preferred_input_fmt(decompression_param_idx) == format::any) {
                    n->set_preferred_input_fmt(
                        decompression_param_idx,
                        n->get_input_layout(decompression_param_idx).format);
                }
                // The index must advance even when the format was already chosen (e.g. by oneDNN
                // query_formats), otherwise the zero-point slot below would re-check the scale index.
                decompression_param_idx++;
            } if (fc_prim->decompression_zero_point.is_valid()) {
                if (n->get_preferred_input_fmt(decompression_param_idx) == format::any) {
                    n->set_preferred_input_fmt(decompression_param_idx, n->get_input_layout(decompression_param_idx).format);
                }
            }
        }
        return factory;
    };

    for (auto* n : p.get_processing_order()) {
        auto factory = select_formats_for(n);

        // u2 scale/zp were left bfyx by prepare_quantization; CM keeps them, other impls get the usual reorder.
        if (n->is_type<fully_connected>()) {
            auto& fc_node = n->as<fully_connected>();
            if (defer_u2_decompression_reorder(fc_node)) {
                bool cm_selected = false;
#if OV_GPU_WITH_CM
                cm_selected = factory && factory->get_type_info() == ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::get_type_info_static();
#else
                (void)factory;
#endif
                GPU_DEBUG_TRACE_DETAIL << fc_node.id() << " : u2 FC, CM " << (cm_selected ? "selected, scale/zp kept bfyx" : "not selected") << std::endl;
                if (!cm_selected) {
                    // New reorders precede fc_node in processing order, so the main loop would skip them.
                    for (auto* new_reorder : reorder_fc_decompression_params_if_needed(fc_node, p)) {
                        select_formats_for(new_reorder);
                    }
                    const auto& fc_prim = fc_node.get_primitive();
                    size_t decompression_param_idx = fc_prim->bias.is_valid() ? 3 : 2;
                    if (fc_prim->decompression_scale.is_valid()) {
                        fc_node.set_preferred_input_fmt(decompression_param_idx, fc_node.get_input_layout(decompression_param_idx).format);
                        decompression_param_idx++;
                    }
                    if (fc_prim->decompression_zero_point.is_valid()) {
                        fc_node.set_preferred_input_fmt(decompression_param_idx, fc_node.get_input_layout(decompression_param_idx).format);
                    }
                }
            }
        }
    }
}
