// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <sstream>
#include <string>
#include <vector>

#include "dsv4_inst.h"
#include "json_object.h"
#include "primitive_type_base.h"
#include "to_string_utils.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(dsv4)

layout dsv4_inst::calc_output_layout(const dsv4_node& node, const kernel_impl_params& impl_param) {
    return calc_output_layouts<ov::PartialShape>(node, impl_param)[0];
}

template <typename ShapeType>
std::vector<layout> dsv4_inst::calc_output_layouts(const dsv4_node& node, const kernel_impl_params& impl_param) {
    const auto& desc = impl_param.typed_desc<dsv4>();
    const auto shape = [&](size_t i) {
        return impl_param.get_input_layout(i).get<ShapeType>();
    };
    const auto type = [&](size_t out, size_t in) {
        return desc->output_data_types.size() > out && desc->output_data_types[out] ? *desc->output_data_types[out] : impl_param.get_input_layout(in).data_type;
    };
    const auto make = [](const ShapeType& s, ov::element::Type t) {
        return layout{s, t, format::get_default_format(s.size())};
    };
    const auto dim = [](int64_t v) {
        return ov::Dimension(v);
    };
    using K = dsv4::Kind;
    switch (desc->kind) {
    case K::compress: {
        const auto kv = shape(0), carry = shape(3);
        ov::Dimension rows = ov::Dimension::dynamic(), rest = ov::Dimension::dynamic();
        if (kv[1].is_static() && carry[1].is_static()) {
            const auto total = kv[1].get_length() + carry[1].get_length();
            rows = dim(total / desc->ratio);
            rest = dim(total % desc->ratio);
        }
        return {make(ShapeType{kv[0], rows, kv[2]}, type(0, 0)),
                make(ShapeType{kv[0], rows}, ov::element::i32),
                make(ShapeType{kv[0], rest, carry[2]}, type(2, 3))};
    }
    case K::paged_compress: {
        const auto kv = shape(0);
        ov::Dimension rows = ov::Dimension::dynamic();
        const auto& deps = impl_param.memory_deps;
        if (deps.count(2) && deps.count(3)) {
            mem_lock<int32_t, mem_lock_type::read> past(deps.at(2), impl_param.get_stream());
            mem_lock<int32_t, mem_lock_type::read> begins(deps.at(3), impl_param.get_stream());
            int64_t total = 0;
            for (size_t s = 0; s < past.size(); ++s) {
                const int64_t end = static_cast<int64_t>(past[s]) + begins[s + 1] - begins[s];
                total += end / desc->ratio - past[s] / desc->ratio;
            }
            rows = dim(total);
        }
        return {make(ShapeType{rows, kv[1]}, type(0, 0)), make(ShapeType{rows}, ov::element::i32)};
    }
    case K::index:
    case K::paged_index: {
        const auto q = shape(0);
        const bool paged = desc->kind == K::paged_index;
        ShapeType selected = paged ? ShapeType{q[0], dim(desc->top_k)} : ShapeType{q[0], q[1], dim(desc->top_k)};
        std::vector<layout> out{make(selected, ov::element::i32)};
        if (desc->candidate_mode == static_cast<int32_t>(ov::op::internal::DSV4IndexerConfig::CandidateMode::select)) {
            ShapeType candidates = paged ? ShapeType{q[0], dim(desc->candidate_top_k)} : ShapeType{q[0], q[1], dim(desc->candidate_top_k)};
            out.push_back(make(candidates, ov::element::i32));
        }
        return out;
    }
    case K::attend: {
        const auto q = shape(0), kv = shape(1), raw = shape(2);
        return {make(q, type(0, 0)), make(ShapeType{raw[0], raw[1] + kv[1], raw[2]}, type(1, 2))};
    }
    case K::paged_attend:
        return {make(shape(0), type(0, 0))};
    }
    OPENVINO_THROW("[GPU] dsv4: unknown kind");
}

template std::vector<layout> dsv4_inst::calc_output_layouts<ov::PartialShape>(const dsv4_node& node, const kernel_impl_params& impl_param);

std::string dsv4_inst::to_string(const dsv4_node& node) {
    auto node_info = node.desc_to_json();
    auto desc = node.get_primitive();
    std::stringstream primitive_description;
    json_composite info;
    info.add("kind", static_cast<int>(desc->kind));
    info.add("ratio", desc->ratio);
    info.add("top_k", desc->top_k);
    info.add("candidate_mode", desc->candidate_mode);
    info.add("window", desc->window);
    node_info->add("dsv4_info", info);
    node_info->dump(primitive_description);
    return primitive_description.str();
}

dsv4_inst::typed_primitive_inst(network& network, const dsv4_node& node) : parent(network, node) {}

}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::dsv4)
