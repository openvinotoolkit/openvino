// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <istream>
#include <pugixml.hpp>
#include <string>
#include <variant>

#include "../xml_util/include/openvino/xml_util/xml_deserialize_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/util/memory.hpp"
#include "openvino/util/xml_parse_utils.hpp"
#include "openvino/xml_util/weights_provider.hpp"
#include "utils/codec_xor.hpp"

namespace ov {
class ICore;
}
namespace ov::intel_cpu {

template <class T>
bool getParameters(const pugi::xml_node& node, const std::string& name, std::vector<T>& value) {
    ov::util::str_to_container(ov::util::pugixml::get_str_attr(node, name.c_str()), value);
    return true;
}

class XmlDeserializer : public ov::util::XmlDeserializer {
public:
    explicit XmlDeserializer(const pugi::xml_node& node,
                             const std::shared_ptr<ov::util::WeightsProvider>& weights_provider,
                             const std::shared_ptr<ov::util::IMutableBuffer>& origin_weights,
                             const std::unordered_map<std::string, ov::OpSet>& opsets,
                             const std::unordered_map<ov::DiscreteTypeInfo, ov::BaseOpExtension::Ptr>& extensions,
                             std::unordered_map<std::string, std::shared_ptr<ov::op::util::Variable>>& variables,
                             size_t version)
        : ov::util::XmlDeserializer(node, weights_provider, opsets, extensions, variables, version),
          m_origin_weights{origin_weights} {}

    explicit XmlDeserializer(const pugi::xml_node& node,
                             const std::shared_ptr<ov::util::IMutableBuffer>& weights,
                             const std::shared_ptr<ov::util::IMutableBuffer>& origin_weights,
                             const std::unordered_map<std::string, ov::OpSet>& opsets,
                             const std::unordered_map<ov::DiscreteTypeInfo, ov::BaseOpExtension::Ptr>& extensions,
                             std::unordered_map<std::string, std::shared_ptr<ov::op::util::Variable>>& variables,
                             size_t version)
        : XmlDeserializer(node,
                          weights ? std::make_shared<ov::util::BufferWeightsProvider>(weights) : nullptr,
                          origin_weights,
                          opsets,
                          extensions,
                          variables,
                          version) {}

    explicit XmlDeserializer(const pugi::xml_node& node,
                             const std::shared_ptr<ov::util::IMutableBuffer>& weights,
                             const std::unordered_map<std::string, ov::OpSet>& opsets,
                             const std::unordered_map<ov::DiscreteTypeInfo, ov::BaseOpExtension::Ptr>& extensions,
                             std::unordered_map<std::string, std::shared_ptr<ov::op::util::Variable>>& variables,
                             size_t version)
        : XmlDeserializer(node, weights, nullptr, opsets, extensions, variables, version) {}

protected:
    ov::Any parse_weightless_cache_attribute(const pugi::xml_node& node) const override;

    void set_constant_num_buffer(ov::AttributeAdapter<std::shared_ptr<ov::util::IMutableBuffer>>& adapter) override;

private:
    std::unique_ptr<ov::util::XmlDeserializer> make_visitor(
        const pugi::xml_node& node,
        const std::shared_ptr<ov::util::WeightsProvider>& weights_provider,
        const std::unordered_map<std::string, ov::OpSet>& opsets,
        const std::unordered_map<ov::DiscreteTypeInfo, ov::BaseOpExtension::Ptr>& extensions,
        std::unordered_map<std::string, std::shared_ptr<ov::op::util::Variable>>& variables,
        size_t version) const override {
        return std::make_unique<XmlDeserializer>(node,
                                                 weights_provider,
                                                 m_origin_weights,
                                                 opsets,
                                                 extensions,
                                                 variables,
                                                 version);
    }

    std::shared_ptr<ov::util::IMutableBuffer> m_origin_weights;
};

/// @brief Common base class for model deserializers, handling weightless-cache support and cache decryption setup.
class ModelDeserializerBase {
public:
    virtual ~ModelDeserializerBase() = default;

    virtual void operator>>(std::shared_ptr<ov::Model>& model) = 0;

protected:
    ModelDeserializerBase(const std::shared_ptr<ov::ICore>& core,
                          const CacheDecrypt& decrypt_fn,
                          bool decript_from_string,
                          const std::string& origin_weights_path);

    std::shared_ptr<ov::Model> create_ov_model(const std::shared_ptr<ov::AlignedBuffer>& model,
                                               const std::shared_ptr<ov::AlignedBuffer>& weights,
                                               const std::shared_ptr<ov::util::IMutableBuffer>& origin_weights);

    std::shared_ptr<ov::ICore> m_core;
    CacheDecrypt m_cache_decrypt;
    bool m_decript_from_string;
    std::shared_ptr<ov::util::IMutableBuffer> m_origin_weights_buf;
};

/// Legacy blob: one stream with DataHeader, custom data, constants and the IR XML.
class ModelDeserializer : public ModelDeserializerBase {
public:
    ModelDeserializer(std::shared_ptr<ov::AlignedBuffer>& model_buffer,
                      const std::shared_ptr<ov::ICore>& core,
                      const CacheDecrypt& decrypt_fn,
                      bool decript_from_string,
                      const std::string& origin_weights_path = "");

    ModelDeserializer(std::istream& model_stream,
                      const std::shared_ptr<ov::ICore>& core,
                      const CacheDecrypt& decrypt_fn,
                      bool decript_from_string,
                      const std::string& origin_weights_path = "");

    void operator>>(std::shared_ptr<ov::Model>& model) override;

protected:
    static void set_info(pugi::xml_node& root, std::shared_ptr<ov::Model>& model);

    void process_model(std::shared_ptr<ov::Model>& model, const std::shared_ptr<ov::AlignedBuffer>& model_buffer);

    void process_model(std::shared_ptr<ov::Model>& model, std::reference_wrapper<std::istream> model_stream);

    std::variant<std::shared_ptr<ov::AlignedBuffer>, std::reference_wrapper<std::istream>> m_model;
};

/// HSM blob: Deserializer sections into xml and weights.
class HsmModelDeserializer final : public ModelDeserializerBase {
public:
    struct Sections {
        std::shared_ptr<ov::AlignedBuffer> xml;      //!< Encrypted when cache encryption is on.
        std::shared_ptr<ov::AlignedBuffer> weights;  //!< Null when the blob stores no constants.
    };

    HsmModelDeserializer(Sections sections,
                         const std::shared_ptr<ov::ICore>& core,
                         const CacheDecrypt& decrypt_fn,
                         bool decript_from_string,
                         const std::string& origin_weights_path = "");

    void operator>>(std::shared_ptr<ov::Model>& model) override;

private:
    Sections m_sections;
};

}  //  namespace ov::intel_cpu
