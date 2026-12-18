// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/gemm.hpp"
#include "primitive_inst.h"

#include <string>

namespace cldnn {
template <>
struct typed_program_node<gemm> : public typed_program_node_base<gemm> {
    using parent = typed_program_node_base<gemm>;

public:
    using parent::parent;

    program_node& input(size_t idx = 0) const { return get_dependency(idx); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
};

using gemm_node = typed_program_node<gemm>;

template <>
class typed_primitive_inst<gemm> : public typed_primitive_inst_base<gemm> {
    using parent = typed_primitive_inst_base<gemm>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(gemm_node const& /*node*/, const kernel_impl_params& impl_param);
    static layout calc_output_layout(gemm_node const& node, kernel_impl_params const& impl_param);
    static std::string to_string(gemm_node const& node);

    static std::vector<layout> transform_input_layouts(const std::shared_ptr<const gemm> primitive,
                                                       const std::vector<layout>& input_layouts,
                                                       const bool allow_new_shape_infer);
    static layout transform_output_layout(const std::shared_ptr<const gemm> primitive, const std::vector<layout>& input_layouts, const layout& output_layout);

    static bool zero_reduction_may_be_empty(const ov::PartialShape& input0_shape,
                                            const ov::PartialShape& input1_shape,
                                            const std::vector<int64_t>& input0_order,
                                            const std::vector<int64_t>& input1_order) {
        const auto reduction_dim_may_be_empty = [](const ov::PartialShape& input_shape,
                                                   const std::vector<int64_t>& input_order,
                                                   bool first_input) {
            if (!input_shape.rank().is_static() || input_shape.rank().get_length() == 0 || input_order.size() > input_shape.size()) {
                return true;
            }

            const auto rank = input_shape.size();
            if (rank == 1) {
                return input_shape[0].get_min_length() == 0;
            }

            const auto rank_diff = rank - input_order.size();
            const auto reduction_axis = rank - (first_input ? 1 : 2);
            if (reduction_axis < rank_diff) {
                return input_shape[reduction_axis].get_min_length() == 0;
            }

            const auto order_axis = reduction_axis - rank_diff;
            if (order_axis >= input_order.size() || input_order[order_axis] < 0 ||
                static_cast<size_t>(input_order[order_axis]) >= input_order.size()) {
                return true;
            }

            const auto source_axis = rank_diff + static_cast<size_t>(input_order[order_axis]);
            return input_shape[source_axis].get_min_length() == 0;
        };

        return reduction_dim_may_be_empty(input0_shape, input0_order, true) ||
               reduction_dim_may_be_empty(input1_shape, input1_order, false);
    }

    static bool is_fusable_permute_input_order_onednn(const std::vector<size_t>& permute_order, format& fmt) {
        const std::vector<format> gemm_in_format_white_list = {format::bfyx,
                                                               format::bfxy,
                                                               format::fyxb,
                                                               format::byfx,
                                                               format::bxfy,
                                                               format::fybx,
                                                               format::ybfx,
                                                               format::xbfy};
        auto target_permute_order = permute_order;
        for (size_t i = 0; i < permute_order.size(); ++i) {
            target_permute_order[permute_order[i]] = i;
        }

        for (const auto& cand_format : gemm_in_format_white_list) {
            const auto cand_format_order = format::traits(static_cast<format::type>(cand_format))._order;
            if (cand_format_order == target_permute_order) {
                fmt = cand_format;
                return true;
            }
        }
        return false;
    }

    static bool is_fusable_permute_output_order_onednn(const std::vector<size_t>& target_order, format& fmt) {
        const std::vector<format> gemm_out_format_white_list = {format::bfyx,
                                                                format::bfxy,
                                                                format::fyxb,
                                                                format::fybx,
                                                                format::byfx,
                                                                format::ybfx};

        for (const auto& cand_format : gemm_out_format_white_list) {
            const auto cand_format_order = format::traits(static_cast<format::type>(cand_format))._order;
            if (cand_format_order == target_order) {
                fmt = cand_format;
                return true;
            }
        }
        return false;
    }


    typed_primitive_inst(network& network, gemm_node const& node);
};

using gemm_inst = typed_primitive_inst<gemm>;

}  // namespace cldnn
