// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_gated_residual_write_read.hpp"

#include <memory>

#include "intel_gpu/op/gated_residual.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"

namespace ov::intel_gpu {

FuseGatedResidualWriteRead::FuseGatedResidualWriteRead() {
    using namespace ov::pass::pattern;
    using GrOp = ov::intel_gpu::op::GatedResidual;

    // A READ whose residual is the output of a WRITE of the same branch geometry and type (the READ's input count depends
    // on its form, so the WRITE is checked through the READ's input rather than as a pattern input)
    const auto read_of_write = [](const ov::Output<ov::Node>& output) {
        const auto read = ov::as_type_ptr<GrOp>(output.get_node_shared_ptr());
        if (!read || read->get_mode() != GrOp::Mode::READ) {
            return false;
        }
        const auto write = ov::as_type_ptr<GrOp>(read->get_input_node_shared_ptr(GrOp::ReadInputIdx::RESIDUAL));
        return write && write->get_mode() == GrOp::Mode::WRITE && write->get_hc_count() == read->get_hc_count() &&
               write->get_hidden_size() == read->get_hidden_size() && write->get_output_element_type(0) == read->get_input_element_type(0);
    };
    auto read_m = wrap_type<GrOp>(read_of_write);

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto read = ov::as_type_ptr<GrOp>(m.get_match_root());
        OPENVINO_ASSERT(read, "FuseGatedResidualWriteRead: the match root is not a GatedResidual");
        if (transformation_callback(read)) {
            return false;
        }
        const auto write = ov::as_type_ptr<GrOp>(read->get_input_node_shared_ptr(GrOp::ReadInputIdx::RESIDUAL));
        OPENVINO_ASSERT(write, "FuseGatedResidualWriteRead: the READ's residual is not a GatedResidual WRITE");

        auto args = read->input_values();
        args[GrOp::ReadInputIdx::RESIDUAL] = write->input_value(GrOp::WriteInputIdx::RESIDUAL);
        args.push_back(write->input_value(GrOp::WriteInputIdx::SUBLAYER_Y));
        args.push_back(write->input_value(GrOp::WriteInputIdx::WRITE_GATE));
        auto fused = std::make_shared<GrOp>(args,
                                            GrOp::Mode::WRITE_READ,
                                            read->get_hc_count(),
                                            read->get_hidden_size(),
                                            read->get_lowrank(),
                                            read->get_epsilon(),
                                            read->get_produce_write_gate(),
                                            read->get_scale_gn());
        fused->set_friendly_name(read->get_friendly_name());
        ov::copy_runtime_info({write, read}, fused);

        for (size_t i = 0; i < read->get_output_size(); ++i) {
            fused->output(i).get_tensor().set_names(read->output(i).get_names());
            read->output(i).replace(fused->output(i));
        }
        // R' for the WRITE's other consumers (the READ itself is gone)
        const auto r_out = fused->output(fused->get_output_size() - 1);
        r_out.get_tensor().set_names(write->output(0).get_names());
        for (auto& input : write->output(0).get_target_inputs()) {
            if (input.get_node() != read.get()) {
                input.replace_source_output(r_out);
            }
        }
        return true;
    };

    auto m = std::make_shared<Matcher>(read_m, "FuseGatedResidualWriteRead");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
