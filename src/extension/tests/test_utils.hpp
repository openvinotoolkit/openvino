// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <sstream>
#include <string>

#include "openvino/core/attribute_adapter.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/tensor.hpp"
#include "test_attributes_helper.hpp"

namespace ov_ext_test {

inline std::filesystem::path path_from_env_or(const char* env_name, const char* fallback) {
    if (const char* env = std::getenv(env_name); env != nullptr && *env != '\0') {
        return std::filesystem::path(env);
    }
    return std::filesystem::path(fallback);
}

inline std::filesystem::path extension_library() {
    return path_from_env_or("OV_EXT_LIBRARY_PATH", OV_EXT_LIBRARY_PATH);
}

/// The sample extension (tests/mocks/sample/sample_extension.cpp): the operation, providers and passes the functional
/// tests use. It is a test artifact, not the shipped library.
inline std::filesystem::path sample_library() {
    return path_from_env_or("OV_EXT_SAMPLE_LIBRARY_PATH", OV_EXT_SAMPLE_LIBRARY_PATH);
}

inline std::filesystem::path mock_library(const std::string& kind_lower) {
    return path_from_env_or("OV_EXT_MOCK_DIR", OV_EXT_MOCK_DIR) /
           (std::string(OV_EXT_MOCK_PREFIX) + "ov_runtime_ext_mock_" + kind_lower + OV_EXT_MOCK_SUFFIX);
}

/// Sets (or unsets) an environment variable for the lifetime of the guard.
class EnvGuard {
public:
    EnvGuard(const char* name, const std::optional<std::string>& value) : m_name(name) {
        if (const char* old = std::getenv(name)) {
            m_old = std::string(old);
        }
        set(value);
    }
    ~EnvGuard() {
        set(m_old);
    }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    void set(const std::optional<std::string>& value) {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), value ? value->c_str() : "");
#else
        if (value) {
            ::setenv(m_name.c_str(), value->c_str(), 1);
        } else {
            ::unsetenv(m_name.c_str());
        }
#endif
    }
    std::string m_name;
    std::optional<std::string> m_old;
};

/// Temporary directory removed on destruction.
class TempDir {
public:
    TempDir() {
        std::random_device rd;
        m_path = std::filesystem::temp_directory_path() / ("ov_ext_test_" + std::to_string(rd()));
        std::filesystem::create_directories(m_path);
        std::filesystem::permissions(m_path,
                                     std::filesystem::perms::owner_all | std::filesystem::perms::group_read |
                                         std::filesystem::perms::group_exec | std::filesystem::perms::others_read |
                                         std::filesystem::perms::others_exec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
    }
    const std::filesystem::path& path() const {
        return m_path;
    }

private:
    std::filesystem::path m_path;
};

struct SerializedModel {
    std::string xml;
    std::string bin;
    ov::Tensor weights() const {
        ov::Tensor t(ov::element::u8, ov::Shape{bin.size()});
        if (!bin.empty()) {
            std::memcpy(t.data(), bin.data(), bin.size());
        }
        return t;
    }
};

inline SerializedModel serialize(const std::shared_ptr<ov::Model>& model) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    return {xml.str(), bin.str()};
}

/// Core with the shipped library loaded through ov::Core::add_extension(): the pure framework skeleton, no operation.
inline ov::Core core_with_extension() {
    ov::Core core;
    core.add_extension(extension_library());
    return core;
}

/// Core with the sample extension loaded: the operation, providers and passes the functional tests need.
inline ov::Core core_with_sample_extension() {
    ov::Core core;
    core.add_extension(sample_library());
    return core;
}

/// y = SampleScaleAdd(x, alpha, beta), created by name through the extension objects of the sample library (create_op
/// of test_attributes_helper.hpp): the tests do not compile or link the sample sources.
inline std::shared_ptr<ov::Model> make_scale_add_model(ov::element::Type type,
                                                       const ov::PartialShape& shape,
                                                       float alpha,
                                                       float beta) {
    auto x = std::make_shared<ov::op::v0::Parameter>(type, shape);
    auto y = create_op(sample_library(), "SampleScaleAdd", "ve1", {x}, {{"alpha", alpha}, {"beta", beta}});
    return std::make_shared<ov::Model>(y, ov::ParameterVector{x});
}

inline std::shared_ptr<ov::Node> find_scale_add(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ordered_ops()) {
        const auto& type_info = op->get_type_info();
        if (std::string(type_info.name) == "SampleScaleAdd" && std::string(type_info.version_id) == "ve1") {
            return op;
        }
    }
    return nullptr;
}

/// Reads a floating point attribute (float attributes are visited through a double accessor).
inline double get_double_attribute(const std::shared_ptr<ov::Node>& node, const std::string& name) {
    class Reader : public ov::AttributeVisitor {
    public:
        explicit Reader(std::string name) : m_name(std::move(name)) {}
        void on_adapter(const std::string&, ov::ValueAccessor<void>&) override {}
        void on_adapter(const std::string& name, ov::ValueAccessor<double>& adapter) override {
            if (name == m_name) {
                m_value = adapter.get();
            }
        }
        std::string m_name;
        std::optional<double> m_value;
    } reader(name);
    node->visit_attributes(reader);
    OPENVINO_ASSERT(reader.m_value.has_value(), "No floating point attribute ", name);
    return *reader.m_value;
}

}  // namespace ov_ext_test
