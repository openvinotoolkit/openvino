// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/extension/op_attributes.hpp"

#include <utility>

#include "openvino/core/except.hpp"

namespace {

// Collects the attributes of a node with the canonical types documented in op_attributes.hpp.
class AttributeCollector : public ov::AttributeVisitor {
public:
    void on_adapter(const std::string& name, ov::ValueAccessor<void>& /*adapter*/) override {
        m_unsupported.push_back(name);
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<bool>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<double>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::string>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int8_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int16_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int32_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int64_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint8_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint16_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint32_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint64_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<float>>& adapter) override {
        const auto& values = adapter.get();
        m_attrs[name] = std::vector<double>(values.begin(), values.end());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<double>>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<std::string>>& adapter) override {
        m_attrs[name] = adapter.get();
    }

    ov::AnyMap& attrs() {
        return m_attrs;
    }
    const std::vector<std::string>& unsupported() const {
        return m_unsupported;
    }

private:
    template <typename T>
    void add_integers(const std::string& name, const std::vector<T>& values) {
        std::vector<int64_t> converted;
        converted.reserve(values.size());
        for (const auto value : values) {
            OPENVINO_ASSERT(std::in_range<int64_t>(value),
                            "Attribute '",
                            name,
                            "' has a value that does not fit int64_t");
            converted.push_back(static_cast<int64_t>(value));
        }
        m_attrs[name] = std::move(converted);
    }

    ov::AnyMap m_attrs;
    std::vector<std::string> m_unsupported;
};

}  // namespace

ov::AnyMap ov::read_attributes(const ov::Node& node) {
    AttributeCollector collector;
    // visit_attributes() is non-const for historical reasons; the collector only reads.
    OPENVINO_ASSERT(const_cast<ov::Node&>(node).visit_attributes(collector),
                    "Failed to visit attributes of ",
                    node.get_friendly_name());
    OPENVINO_ASSERT(collector.unsupported().empty(),
                    node.get_type_name(),
                    ": unsupported attribute type of ",
                    collector.unsupported().front());
    return std::move(collector.attrs());
}
