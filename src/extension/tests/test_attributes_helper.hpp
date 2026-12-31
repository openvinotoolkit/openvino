// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Test-only construction of extension operations by name and attributes: the extension objects of a library are
// obtained the way the Python NodeFactory does it (ov::detail::load_extensions) and ov::BaseOpExtension::create sets
// the attributes through an AnyMap based ov::AttributeVisitor. OpenVINO itself has no such factory: production code
// includes the operation class of the developer API (openvino/extension/dev/ops) or reads an IR.

#pragma once

#include <algorithm>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/attribute_adapter.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/axis_vector.hpp"
#include "openvino/core/coordinate.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/core/strides.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov_ext_test {

namespace detail {

template <typename AT>
bool is_adapter_of(const ov::ValueAccessor<void>& adapter) {
    return adapter.get_type_info() == ov::AttributeAdapter<AT>::get_type_info_static();
}

template <typename T>
void check_in_range(int64_t value) {
    OPENVINO_ASSERT(std::in_range<T>(value),
                    "value ",
                    value,
                    " is out of range [",
                    static_cast<long long>(std::numeric_limits<T>::min()),
                    ", ",
                    static_cast<unsigned long long>(std::numeric_limits<T>::max()),
                    "]");
}

template <typename AT>
void check_integer(const ov::ValueAccessor<void>& adapter, int64_t value) {
    if (is_adapter_of<AT>(adapter)) {
        check_in_range<AT>(value);
    }
}

// Containers of unsigned values are accessed as std::vector<int64_t>
inline void check_non_negative(const ov::ValueAccessor<void>& adapter, const std::vector<int64_t>& values) {
    const bool unsigned_container = is_adapter_of<ov::Shape>(adapter) || is_adapter_of<ov::Strides>(adapter) ||
                                    is_adapter_of<ov::Coordinate>(adapter) || is_adapter_of<ov::AxisVector>(adapter);
    if (unsigned_container) {
        OPENVINO_ASSERT(std::none_of(values.begin(),
                                     values.end(),
                                     [](int64_t v) {
                                         return v < 0;
                                     }),
                        "negative values are not allowed");
    }
}

// Integer vector attributes with a narrower element type than std::vector<int64_t>
template <typename T>
bool set_integer_vector(ov::ValueAccessor<void>& adapter, const std::vector<int64_t>& values) {
    if (!is_adapter_of<std::vector<T>>(adapter)) {
        return false;
    }
    std::vector<T> converted;
    converted.reserve(values.size());
    for (const auto value : values) {
        check_in_range<T>(value);
        converted.push_back(static_cast<T>(value));
    }
    static_cast<ov::ValueAccessor<std::vector<T>>&>(adapter).set(converted);
    return true;
}

inline bool set_integer_vector(ov::ValueAccessor<void>& adapter, const std::vector<int64_t>& values) {
    return set_integer_vector<int8_t>(adapter, values) || set_integer_vector<int16_t>(adapter, values) ||
           set_integer_vector<int32_t>(adapter, values) || set_integer_vector<uint8_t>(adapter, values) ||
           set_integer_vector<uint16_t>(adapter, values) || set_integer_vector<uint32_t>(adapter, values) ||
           set_integer_vector<uint64_t>(adapter, values);
}

inline void set_attribute(ov::ValueAccessor<void>& adapter, const ov::Any& value) {
    if (is_adapter_of<ov::element::Type>(adapter)) {
        // The adapter accepts a string only: also accept ov::element::Type
        if (value.is<ov::element::Type>()) {
            static_cast<ov::ValueAccessor<std::string>&>(adapter).set(value.as<ov::element::Type>().get_type_name());
            return;
        }
    } else if (value.is<int64_t>()) {
        const auto v = value.as<int64_t>();
        check_integer<int8_t>(adapter, v);
        check_integer<int16_t>(adapter, v);
        check_integer<int32_t>(adapter, v);
        check_integer<uint8_t>(adapter, v);
        check_integer<uint16_t>(adapter, v);
        check_integer<uint32_t>(adapter, v);
        check_integer<uint64_t>(adapter, v);
    } else if (value.is<std::vector<int64_t>>()) {
        const auto& values = value.as<std::vector<int64_t>>();
        check_non_negative(adapter, values);
        if (set_integer_vector(adapter, values)) {
            return;
        }
    } else if (value.is<std::vector<double>>() && is_adapter_of<std::vector<float>>(adapter)) {
        const auto& values = value.as<std::vector<double>>();
        static_cast<ov::ValueAccessor<std::vector<float>>&>(adapter).set(
            std::vector<float>(values.begin(), values.end()));
        return;
    }
    adapter.set_as_any(value);
}

}  // namespace detail

/// Sets operation attributes from an ov::AnyMap. Attributes that are absent from the map keep their value; names that
/// the operation does not visit are reported by unused(). Besides the canonical attribute types of
/// ov::read_attributes() a value of the type that the attribute accessor uses is accepted (e.g. float for a float
/// attribute).
class AnyMapAttributeReader : public ov::AttributeVisitor {
public:
    explicit AnyMapAttributeReader(const ov::AnyMap& attributes) : m_attributes(attributes) {}

    void on_adapter(const std::string& name, ov::ValueAccessor<void>& adapter) override {
        const auto it = m_attributes.find(name);
        if (it == m_attributes.end()) {
            return;
        }
        try {
            detail::set_attribute(adapter, it->second);
        } catch (const std::exception& e) {
            OPENVINO_THROW("Cannot set attribute '", name, "': ", e.what());
        }
        m_visited.insert(name);
    }

    std::vector<std::string> unused() const {
        std::vector<std::string> names;
        for (const auto& [name, value] : m_attributes) {
            if (!m_visited.count(name)) {
                names.push_back(name);
            }
        }
        return names;
    }

private:
    const ov::AnyMap& m_attributes;
    std::unordered_set<std::string> m_visited;
};

/// Operations provided by the extension objects of one library.
class OpFactory {
public:
    explicit OpFactory(const std::filesystem::path& library) : m_library(library.string()) {
        for (auto ext : ov::detail::load_extensions(library)) {
            if (auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(ext)) {
                ext = so_ext->extension();
            }
            if (auto op_extension = std::dynamic_pointer_cast<ov::BaseOpExtension>(ext)) {
                m_op_extensions.push_back(std::move(op_extension));
            }
            m_extensions.push_back(ext);
        }
    }

    ov::OutputVector create(const std::string& type,
                            const std::string& version,
                            const ov::OutputVector& inputs,
                            const ov::AnyMap& attributes) const {
        for (const auto& op_extension : m_op_extensions) {
            const auto& type_info = op_extension->get_type_info();
            if (type != type_info.name || version != type_info.version_id) {
                continue;
            }
            AnyMapAttributeReader reader(attributes);
            auto outputs = op_extension->create(inputs, reader);
            const auto unused = reader.unused();
            OPENVINO_ASSERT(unused.empty(),
                            "Operation ",
                            type,
                            " (version ",
                            version,
                            ") has no attribute '",
                            unused.front(),
                            "'");
            return outputs;
        }
        OPENVINO_THROW("Operation ", type, " (version ", version, ") is not provided by ", m_library);
    }

private:
    std::string m_library;
    std::vector<ov::Extension::Ptr> m_extensions;  // keep the libraries alive
    std::vector<std::shared_ptr<ov::BaseOpExtension>> m_op_extensions;
};

/// Creates an operation of the extension library `library` (loaded once per process, never unloaded).
inline ov::OutputVector create_op(const std::filesystem::path& library,
                                  const std::string& type,
                                  const std::string& version,
                                  const ov::OutputVector& inputs,
                                  const ov::AnyMap& attributes = {}) {
    static std::mutex mutex;
    static std::map<std::string, std::unique_ptr<OpFactory>> factories;
    const OpFactory* factory = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto& entry = factories[library.string()];
        if (!entry) {
            entry = std::make_unique<OpFactory>(library);
        }
        factory = entry.get();
    }
    return factory->create(type, version, inputs, attributes);
}

}  // namespace ov_ext_test
