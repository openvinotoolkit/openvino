// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "serializer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <ios>
#include <map>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>

#include "cpu/platform.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/runtime_attribute.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/version.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/xml_util/constant_writer.hpp"
#include "openvino/xml_util/xml_serialize_util.hpp"

namespace ov::intel_cpu {

class WeightlessWriter : public util::ConstantWriter {
public:
    explicit WeightlessWriter(util::ConstantWriter& other) : util::ConstantWriter(other), m_offset{} {}

    WeightlessWriter(std::ostream& bin_file) : util::ConstantWriter(bin_file), m_offset{} {}

    WeightlessWriter::FilePosition write([[maybe_unused]] const char* ptr,
                                         size_t size,
                                         size_t& new_size,
                                         [[maybe_unused]] bool compress_to_fp16,
                                         [[maybe_unused]] ov::element::Type src_type,
                                         [[maybe_unused]] bool ptr_is_temporary) override {
        WeightlessWriter::FilePosition offset = 0L;

        if (m_skip_weights) {
            new_size = 0LU;
            offset = m_offset;
            m_offset += size;
        } else {
            offset = util::ConstantWriter::write(ptr, size, new_size, compress_to_fp16, src_type, ptr_is_temporary);
        }

        return offset;
    }

    void skip_weights(bool skip_weights) {
        m_skip_weights = skip_weights;
    }

private:
    WeightlessWriter::FilePosition m_offset;
    bool m_skip_weights = false;
};

class XmlSerializer : public util::XmlSerializer {
public:
    XmlSerializer(pugi::xml_node& data,
                  const std::string& node_type_name,
                  util::ConstantWriter& constant_write_handler,
                  int64_t version,
                  bool deterministic = false,
                  bool compress_to_fp16 = false,
                  ov::element::Type output_element_type = ov::element::dynamic,
                  bool data_is_temporary = false,
                  bool wl_mode = false)
        : util::XmlSerializer(data,
                              node_type_name,
                              constant_write_handler,
                              version,
                              deterministic,
                              compress_to_fp16,
                              output_element_type,
                              data_is_temporary),
          m_weightless_const_writer(constant_write_handler),
          m_weightless_mode(wl_mode) {}

private:
    bool append_rt_attribute(pugi::xml_node& node, const ov::RuntimeAttribute& attribute) override {
        bool result = false;
        if (const auto* wl_attr = ov::as_type<const ov::WeightlessCacheAttribute>(&attribute)) {
            m_weightless_const_writer.skip_weights(true);

            const auto& type_info = attribute.get_type_info();
            node.append_attribute("name").set_value(type_info.name);
            node.append_attribute("version").set_value(type_info.get_version().data());
            node.append_attribute("original_dtype")
                .set_value(util::get_ir_precision_name(wl_attr->original_dtype).data());
            node.append_attribute("bin_offset").set_value(wl_attr->bin_offset);
            node.append_attribute("original_size").set_value(wl_attr->original_size);

            result = true;
        } else {
            result = util::XmlSerializer::append_rt_attribute(node, attribute);
        }

        return result;
    }

    bool append_node_attributes(ov::Node& node) override {
        m_weightless_const_writer.skip_weights(
            m_weightless_mode && node.get_rt_info().count(ov::WeightlessCacheAttribute::get_type_info_static()) != 0);

        auto result = util::XmlSerializer::append_node_attributes(node);

        return result;
    }

    ov::util::ConstantWriter& get_constant_write_handler() override {
        return m_weightless_const_writer;
    }

    std::unique_ptr<util::XmlSerializer> make_visitor(pugi::xml_node& data,
                                                      const std::string& node_type_name,
                                                      util::ConstantWriter& constant_write_handler,
                                                      int64_t version,
                                                      bool deterministic,
                                                      bool compress_to_fp16,
                                                      ov::element::Type output_element_type,
                                                      bool data_is_temporary) const override {
        return std::make_unique<XmlSerializer>(data,
                                               node_type_name,
                                               constant_write_handler,
                                               version,
                                               deterministic,
                                               compress_to_fp16,
                                               output_element_type,
                                               data_is_temporary,
                                               m_weightless_mode);
    }

    WeightlessWriter m_weightless_const_writer;
    bool m_weightless_mode = false;
};

////////// ModelSerializer //////////

ModelSerializer::ModelSerializer(std::ostream& ostream, const CacheEncrypt& encrypt_fn, bool weightless_mode)
    : ov::pass::StreamSerialize(
          ostream,
          [](std::ostream& stream) {
              pugi::xml_document xml_doc;
              pugi::xml_node root = xml_doc.append_child("cnndata");
              root.append_child("outputs");
              xml_doc.save(stream);
          },
          encrypt_fn),
      m_weightless_mode(weightless_mode) {};

void ModelSerializer::operator<<(const std::shared_ptr<ov::Model>& model) {
    run_on_model(std::const_pointer_cast<ov::Model>(model->clone()));
}

bool ModelSerializer::use_absolute_offset() {
    return false;
}

std::unique_ptr<util::XmlSerializer> ModelSerializer::make_serializer(pugi::xml_node& data,
                                                                      const std::string& node_type_name,
                                                                      util::ConstantWriter& constant_write_handler,
                                                                      int64_t version,
                                                                      bool deterministic,
                                                                      bool compress_to_fp16,
                                                                      ov::element::Type output_element_type,
                                                                      bool data_is_temporary) const {
    return std::make_unique<XmlSerializer>(data,
                                           node_type_name,
                                           constant_write_handler,
                                           version,
                                           deterministic,
                                           compress_to_fp16,
                                           output_element_type,
                                           data_is_temporary,
                                           m_weightless_mode);
}

void serialize_model(std::shared_ptr<ov::Model> model,
                     std::ostream& weights,
                     std::ostream& xml,
                     const ModelSerializer::CacheEncrypt& encrypt_fn,
                     bool weightless_mode) {
    auto version = static_cast<int64_t>(ov::pass::Serialize::Version::UNSPECIFIED);
    if (const auto& rt_info = model->get_rt_info(); rt_info.count("version") != 0) {
        version = rt_info.at("version").as<int64_t>();
    }
    if (version == static_cast<int64_t>(ov::pass::Serialize::Version::UNSPECIFIED)) {
        version = static_cast<int64_t>(ov::pass::Serialize::Version::IR_V11);
    }

    const std::string name = "net";
    pugi::xml_document xml_doc;
    auto net_node = xml_doc.append_child(name.c_str());
    util::ConstantWriter constant_writer(weights);
    XmlSerializer visitor(net_node,
                          name,
                          constant_writer,
                          version,
                          /*deterministic=*/false,
                          /*compress_to_fp16=*/false,
                          /*output_element_type=*/ov::element::dynamic,
                          /*data_is_temporary=*/false,
                          weightless_mode);
    visitor.on_attribute(name, model);

    if (encrypt_fn) {
        std::stringstream plain_xml;
        xml_doc.save(plain_xml);
        const auto encrypted_xml = encrypt_fn(plain_xml.str());
        xml.write(encrypted_xml.data(), static_cast<std::streamsize>(encrypted_xml.size()));
    } else {
        xml_doc.save(xml);
    }
    weights.flush();
    xml.flush();
}

std::string build_runtime_requirements() {
    std::ostringstream ss;
    ss << "meta=1.0"
       << ";ov=" << OPENVINO_VERSION_MAJOR << "." << OPENVINO_VERSION_MINOR << "." << OPENVINO_VERSION_PATCH
       << ";isa=" << dnnl::impl::cpu::platform::get_isa_info();
    return ss.str();
}

bool is_openvino_version_compatible(std::string_view version) {
    const auto build_info = version.find('-');
    const auto numbers = version.substr(0, build_info);
    const auto is_number = [](std::string_view str) {
        return !str.empty() && std::all_of(str.begin(), str.end(), [](char c) {
            return c >= '0' && c <= '9';
        });
    };
    std::string_view major;
    std::string_view minor;
    size_t count = 0;
    for (size_t begin = 0;; ++count) {
        const auto end = numbers.find('.', begin);
        const auto number = numbers.substr(begin, end == std::string_view::npos ? end : end - begin);
        if (!is_number(number)) {
            return false;
        }
        if (count == 0) {
            major = number;
        } else if (count == 1) {
            minor = number;
        }
        if (end == std::string_view::npos) {
            break;
        }
        begin = end + 1;
    }
    // A build number (CI_BUILD_NUMBER) may have a fourth, tweak version number: <major>.<minor>.<patch>.<tweak>-<build>
    const size_t max_count = build_info == std::string_view::npos ? 2 : 3;
    if (count < 2 || count > max_count) {
        return false;
    }
    // Internal operations stay compatible across patch versions of the same major and minor version. Developers must
    // not break the compatibility of internal operations within a minor version: any incompatible change, including
    // adding new internal operations, may only be introduced together with a minor or major version change.
    return major == std::to_string(OPENVINO_VERSION_MAJOR) && minor == std::to_string(OPENVINO_VERSION_MINOR);
}

bool is_runtime_requirements_compatible(const std::string& requirements) {
    std::map<std::string, std::string, std::less<>> fields;
    std::istringstream stream(requirements);
    for (std::string field; std::getline(stream, field, ';');) {
        const auto pos = field.find('=');
        if (pos == std::string::npos || !fields.emplace(field.substr(0, pos), field.substr(pos + 1)).second) {
            return false;
        }
    }
    if (fields.size() != 3 || requirements.back() == ';') {
        return false;
    }
    const auto meta = fields.find("meta");
    const auto version = fields.find("ov");
    const auto isa = fields.find("isa");
    return meta != fields.end() && meta->second == "1.0" && version != fields.end() &&
           is_openvino_version_compatible(version->second) && isa != fields.end() &&
           isa->second == dnnl::impl::cpu::platform::get_isa_info();
}

}  // namespace ov::intel_cpu
