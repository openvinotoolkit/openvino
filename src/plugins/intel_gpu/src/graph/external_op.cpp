// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstring>
#include <sstream>

#include "external_op_inst.h"
#include "input_layout_inst.h"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "json_object.h"
#include "primitive_type_base.h"
#include "read_value_inst.h"
#include "shape_of_inst.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(external_op);

namespace {

// Values are serialized into compiled models: new tags are only appended.
// The tags are the canonical attribute types listed in openvino/runtime/extension/op_attributes.hpp.
enum class AttrTag : uint8_t { BOOL, I64, F64, STRING, VEC_I64, VEC_F64, VEC_STRING };

template <typename T>
void put(std::string& out, const T& v) {
    out.append(reinterpret_cast<const char*>(&v), sizeof(T));
}

void put_bytes(std::string& out, const void* data, size_t size) {
    put<uint64_t>(out, size);
    out.append(static_cast<const char*>(data), size);
}

template <typename T>
void put_vec(std::string& out, AttrTag tag, const std::vector<T>& v) {
    put(out, tag);
    put_bytes(out, v.data(), v.size() * sizeof(T));
}

class Reader {
public:
    explicit Reader(const std::string& s) : m_s(s) {}
    bool done() const {
        return m_pos == m_s.size();
    }
    template <typename T>
    T get() {
        OPENVINO_ASSERT(m_pos + sizeof(T) <= m_s.size(), "[GPU] external_op: corrupted attribute blob");
        T v;
        std::memcpy(&v, m_s.data() + m_pos, sizeof(T));
        m_pos += sizeof(T);
        return v;
    }
    std::string get_bytes() {
        const auto size = get<uint64_t>();
        OPENVINO_ASSERT(size <= m_s.size() - m_pos, "[GPU] external_op: corrupted attribute blob");
        std::string r = m_s.substr(m_pos, size);
        m_pos += size;
        return r;
    }
    template <typename T>
    std::vector<T> get_vec() {
        const auto bytes = get_bytes();
        OPENVINO_ASSERT(bytes.size() % sizeof(T) == 0, "[GPU] external_op: corrupted attribute blob");
        std::vector<T> v(bytes.size() / sizeof(T));
        if (!v.empty()) {
            std::memcpy(v.data(), bytes.data(), bytes.size());
        }
        return v;
    }

private:
    const std::string& m_s;
    size_t m_pos = 0;
};

ov::PartialShape to_partial_shape(const ov::intel_gpu::ext::TensorDesc& desc) {
    std::vector<ov::Dimension> dims;
    dims.reserve(desc.dims.size());
    for (auto d : desc.dims) {
        dims.emplace_back(d < 0 ? ov::Dimension::dynamic() : ov::Dimension(d));
    }
    return ov::PartialShape(dims);
}

ov::intel_gpu::ext::TensorDesc to_tensor_desc(const layout& l) {
    ov::intel_gpu::ext::TensorDesc desc;
    desc.type = l.data_type;
    const auto& ps = l.get_partial_shape();
    OPENVINO_ASSERT(ps.rank().is_static(), "[GPU] external_op: dynamic rank is not supported");
    desc.dims.reserve(ps.size());
    for (const auto& d : ps) {
        desc.dims.push_back(d.is_static() ? d.get_length() : -1);
    }
    return desc;
}

}  // namespace

std::string external_op::encode_attrs(const ov::AnyMap& attrs) {
    std::string out;
    put<uint64_t>(out, attrs.size());
    for (const auto& [name, value] : attrs) {  // std::map -> deterministic order
        put_bytes(out, name.data(), name.size());
        if (value.is<bool>()) {
            put(out, AttrTag::BOOL);
            put<uint8_t>(out, value.as<bool>() ? 1 : 0);
        } else if (value.is<int64_t>()) {
            put(out, AttrTag::I64);
            put(out, value.as<int64_t>());
        } else if (value.is<double>()) {
            put(out, AttrTag::F64);
            put(out, value.as<double>());
        } else if (value.is<std::string>()) {
            put(out, AttrTag::STRING);
            const auto& s = value.as<std::string>();
            put_bytes(out, s.data(), s.size());
        } else if (value.is<std::vector<int64_t>>()) {
            put_vec(out, AttrTag::VEC_I64, value.as<std::vector<int64_t>>());
        } else if (value.is<std::vector<double>>()) {
            put_vec(out, AttrTag::VEC_F64, value.as<std::vector<double>>());
        } else if (value.is<std::vector<std::string>>()) {
            const auto& strings = value.as<std::vector<std::string>>();
            put(out, AttrTag::VEC_STRING);
            put<uint64_t>(out, strings.size());
            for (const auto& s : strings) {
                put_bytes(out, s.data(), s.size());
            }
        } else {
            OPENVINO_THROW("[GPU] external_op: attribute '",
                           name,
                           "' has type ",
                           value.type_info().name(),
                           " that is not a canonical attribute type (see openvino/runtime/extension/op_attributes.hpp)");
        }
    }
    return out;
}

ov::AnyMap external_op::decode_attrs(const std::string& blob) {
    ov::AnyMap attrs;
    if (blob.empty()) {
        return attrs;
    }
    Reader r(blob);
    const auto count = r.get<uint64_t>();
    for (uint64_t i = 0; i < count; i++) {
        auto name = r.get_bytes();
        const auto tag = r.get<AttrTag>();
        switch (tag) {
        case AttrTag::BOOL:
            attrs[name] = r.get<uint8_t>() != 0;
            break;
        case AttrTag::I64:
            attrs[name] = r.get<int64_t>();
            break;
        case AttrTag::F64:
            attrs[name] = r.get<double>();
            break;
        case AttrTag::STRING:
            attrs[name] = r.get_bytes();
            break;
        case AttrTag::VEC_I64:
            attrs[name] = r.get_vec<int64_t>();
            break;
        case AttrTag::VEC_F64:
            attrs[name] = r.get_vec<double>();
            break;
        case AttrTag::VEC_STRING: {
            const auto size = r.get<uint64_t>();
            std::vector<std::string> strings;
            for (uint64_t k = 0; k < size; k++) {
                strings.push_back(r.get_bytes());
            }
            attrs[name] = std::move(strings);
            break;
        }
        default:
            OPENVINO_THROW("[GPU] external_op: unknown attribute tag ", static_cast<uint32_t>(tag));
        }
    }
    OPENVINO_ASSERT(r.done(), "[GPU] external_op: trailing data in attribute blob");
    return attrs;
}

namespace {
// A ReadValue only degenerates into the variable memory when nothing else can observe the data it returns (the same
// rule as the ov level check, where a ShapeOf is allowed): can_be_optimized() alone is also set for a two-user KV cache.
bool single_use_read_value(const program_node& dep) {
    size_t users = 0;
    for (const auto* user : dep.get_users()) {
        if (user->is_type<shape_of>()) {
            continue;
        }
        if (++users > 1) {
            return false;
        }
    }
    return users == 1;
}

}  // namespace

bool external_op_inst::check_dense(const layout& l) {
    if (l.get_partial_shape().rank().is_dynamic()) {
        return false;
    }
    return l.format == format::get_default_format(l.get_rank()) && !l.data_padding;
}

std::shared_ptr<const ov::intel_gpu::ext::IGpuKernelProvider> external_op_inst::get_provider(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<external_op>();
    const auto& registry = params.get_program().get_extension_context().registry;
    OPENVINO_ASSERT(registry != nullptr,
                    "[GPU] external_op ",
                    desc->id,
                    ": no runtime extension is registered, required provider: ",
                    cldnn::derive_provider_id(desc->op_type()));
    if (const auto conflict = registry->conflict_error(desc->op_type()); !conflict.empty()) {
        OPENVINO_THROW("[GPU] external_op ", desc->id, ": ", conflict);
    }
    auto provider = registry->find_provider(desc->op_type());
    OPENVINO_ASSERT(provider != nullptr,
                    "[GPU] external_op ",
                    desc->id,
                    ": kernel provider ",
                    cldnn::derive_provider_id(desc->op_type()),
                    " is not registered");
    return provider;
}

ov::intel_gpu::ext::DeviceCaps external_op_inst::get_device_caps(const kernel_impl_params& params) {
    // CM JIT support is cached on the program: dynamic shape inference must not probe under the global lock.
    const auto& prog = params.get_program();
    return ov::intel_gpu::make_ext_device_caps(params.get_device_info(),
                                               prog.get_config().get_use_cm(),
                                               prog.get_cm_jit_supported());
}

ov::intel_gpu::ext::NodeView external_op_inst::make_input_view(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<external_op>();
    ov::intel_gpu::ext::NodeView view;
    view.provider_id = cldnn::derive_provider_id(desc->op_type());
    view.attrs = desc->attrs;
    for (const auto& l : params.input_layouts) {
        view.inputs.push_back(to_tensor_desc(l));
    }
    view.device = get_device_caps(params);
    return view;
}

ov::intel_gpu::ext::NodeView external_op_inst::make_node_view(const kernel_impl_params& params) {
    auto view = make_input_view(params);
    for (const auto& l : params.output_layouts) {
        view.outputs.push_back(to_tensor_desc(l));
    }
    return view;
}

template <typename ShapeType>
std::vector<layout> external_op_inst::calc_output_layouts(const external_op_node& /*node*/, const kernel_impl_params& impl_param) {
    const auto desc = impl_param.typed_desc<external_op>();
    auto provider = get_provider(impl_param);

    // The output layouts in impl_param are not valid yet (placeholders at compile time, stale shapes at run time):
    // infer_outputs() gets a view without outputs.
    const auto view = make_input_view(impl_param);
    const auto outputs = provider->infer_outputs(view);
    OPENVINO_ASSERT(outputs.size() == desc->num_outputs,
                    "[GPU] external_op ",
                    desc->id,
                    ": provider returned ",
                    outputs.size(),
                    " outputs, expected ",
                    desc->num_outputs);

    std::vector<layout> layouts;
    for (size_t i = 0; i < outputs.size(); i++) {
        auto type = outputs[i].type;
        if (type == ov::element::dynamic) {
            type = desc->output_data_types[i].value_or(impl_param.get_input_layout(0).data_type);
        }
        auto shape = to_partial_shape(outputs[i]);
        layouts.emplace_back(shape, type, format::get_default_format(shape.size()));
    }
    return layouts;
}

template std::vector<layout> external_op_inst::calc_output_layouts<ov::PartialShape>(const external_op_node& node, const kernel_impl_params& impl_param);

std::string external_op_inst::to_string(const external_op_node& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    json_composite external_info;
    external_info.add("provider_id", cldnn::derive_provider_id(desc->op_type()));
    node_info->add("external_op info", external_info);

    std::stringstream primitive_description;
    node_info->dump(primitive_description);
    return primitive_description.str();
}

external_op_inst::typed_primitive_inst(network& network, const external_op_node& node) : parent(network, node) {
    // Final-graph invariant for inputs a kernel writes in place: this constructor runs on the compile path and on the
    // cache import path (which does not run the optimizer), so no graph optimization can introduce a copy after it.
    // The producers are read from the graph node: the dependency list of the instance is filled later.
    const auto desc = node.get_primitive();
    OPENVINO_ASSERT(desc->inout_inputs.empty() || !node.get_program().is_body_program(),
                    "[GPU] external_op ",
                    desc->id,
                    ": ArgKind::INOUT inputs are not allowed inside subgraph bodies (If/Loop)");
    for (const auto idx : desc->inout_inputs) {
        OPENVINO_ASSERT(idx < node.get_dependencies().size(),
                        "[GPU] external_op ",
                        desc->id,
                        ": INOUT input index ",
                        idx,
                        " has no dependency in the final graph, so the in-place write would be lost");
        const auto& dep = node.get_dependency(idx);
        const bool direct_binding = dep.is_type<input_layout>() || (dep.is_type<read_value>() && dep.can_be_optimized() && single_use_read_value(dep));
        OPENVINO_ASSERT(direct_binding,
                        "[GPU] external_op ",
                        desc->id,
                        ": INOUT input ",
                        idx,
                        " must be bound to the memory of a Parameter or of a ReadValue, but the final graph feeds it from node ",
                        dep.id(),
                        " (primitive ",
                        dep.get_primitive()->type->to_string(dep),
                        "): the kernel would write a temporary copy instead of the caller's buffer");
        OPENVINO_ASSERT(check_dense(dep.get_output_layout()),
                        "[GPU] external_op ",
                        desc->id,
                        ": INOUT input ",
                        idx,
                        " must be dense, but ",
                        dep.id(),
                        " produces a ",
                        dep.get_output_layout().to_string(),
                        ": the kernel would write the wrong elements");
    }
}

}  // namespace cldnn
