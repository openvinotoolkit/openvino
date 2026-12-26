// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/type.hpp"
#include "primitive.hpp"

namespace cldnn {

/// @brief Provider id derived from an operation type (`<name>@<version_id>`), e.g. "ExtScaleAdd@ve1". The operation type
/// is the only key of the extension registry; this id names its provider in diagnostics and in exported compiled models.
inline std::string derive_provider_id(const ov::DiscreteTypeInfo& op_type) {
    return std::string(op_type.name == nullptr ? "" : op_type.name) + "@" +
           (op_type.version_id == nullptr ? "" : op_type.version_id);
}

/// @brief Generic primitive executed by a kernel provider registered by a runtime extension
/// (see openvino/runtime/extension/gpu_extension_api.hpp).
/// @details The provider is looked up by `op_type` in the GPU extension registry stored in the program's `ExtensionContext`.
/// The identifier derived from `op_type` (`<name>@<version_id>`) is what the provider sees in NodeView: it is
/// reconstructed on demand from the serialized operation type, never stored.
/// Attributes are kept as a canonical typed byte encoding so that they survive model cache export / import.
struct external_op : public primitive_base<external_op> {
    CLDNN_DECLARE_PRIMITIVE(external_op)

    external_op() : primitive_base("", {}) {}

    external_op(const primitive_id& id,
                const std::vector<input_info>& inputs,
                ov::DiscreteTypeInfo op_type,
                const ov::AnyMap& attrs,
                size_t num_outputs,
                std::vector<optional_data_type> output_data_types,
        std::vector<uint32_t> host_read_inputs,
        std::vector<uint32_t> inout_inputs = {})
        : primitive_base(id, inputs, num_outputs, std::move(output_data_types)),
          attrs_blob(encode_attrs(attrs)),
          attrs(decode_attrs(attrs_blob)),
          host_read_inputs(std::move(host_read_inputs)),
          inout_inputs(std::move(inout_inputs)),
          m_op_type_name(op_type.name == nullptr ? "" : op_type.name),
          m_op_type_version(op_type.version_id == nullptr ? "" : op_type.version_id) {}

    /// @brief Operation type the provider is registered for: the only key of the extension registry. Constructed on
    /// demand from the serialized strings, so it never points into storage of this object (which clone() and a
    /// deserialization into another object would invalidate).
    ov::DiscreteTypeInfo op_type() const {
        return ov::DiscreteTypeInfo(m_op_type_name.c_str(), m_op_type_version.c_str());
    }
    /// Canonical encoding of `attrs` (source of truth for hashing, comparison and serialization)
    std::string attrs_blob;
    ov::AnyMap attrs;
    std::vector<uint32_t> host_read_inputs;
    /// Inputs that any stage of the provider declares ArgKind::INOUT (written in place by a kernel); sorted, unique.
    std::vector<uint32_t> inout_inputs;
    /// Friendly names of the operations fused into this one by transformations (debug / execution graph only,
    /// does not affect hashing or comparison)
    std::vector<std::string> fused_names;

    /// @brief Encodes attributes. Accepts exactly the canonical attribute types listed in
    /// openvino/runtime/extension/op_attributes.hpp and throws for any other type.
    static std::string encode_attrs(const ov::AnyMap& attrs);
    static ov::AnyMap decode_attrs(const std::string& blob);

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_range(seed, m_op_type_name.begin(), m_op_type_name.end());
        seed = hash_range(seed, m_op_type_version.begin(), m_op_type_version.end());
        seed = hash_range(seed, attrs_blob.begin(), attrs_blob.end());
        seed = hash_range(seed, host_read_inputs.begin(), host_read_inputs.end());
        seed = hash_range(seed, inout_inputs.begin(), inout_inputs.end());
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        auto rhs_casted = downcast<const external_op>(rhs);
        return m_op_type_name == rhs_casted.m_op_type_name && m_op_type_version == rhs_casted.m_op_type_version &&
               attrs_blob == rhs_casted.attrs_blob && host_read_inputs == rhs_casted.host_read_inputs && inout_inputs == rhs_casted.inout_inputs;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<external_op>::save(ob);
        ob << m_op_type_name;
        ob << m_op_type_version;
        ob << attrs_blob;
        ob << host_read_inputs;
        ob << inout_inputs;
        ob << fused_names;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<external_op>::load(ib);
        ib >> m_op_type_name;
        ib >> m_op_type_version;
        ib >> attrs_blob;
        ib >> host_read_inputs;
        ib >> inout_inputs;
        ib >> fused_names;
        attrs = decode_attrs(attrs_blob);
    }

private:
    // Operation type as its serialized (name, version) strings: the backing storage of op_type().
    std::string m_op_type_name;
    std::string m_op_type_version;
};

}  // namespace cldnn
