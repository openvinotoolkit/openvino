// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <string>

#include "openvino/core/deprecated.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/op/constant.hpp"

namespace ONNX_NAMESPACE {
// forward declaration
class NodeProto;
}  // namespace ONNX_NAMESPACE

namespace ov::frontend::onnx {
namespace error::node {
struct UnknownAttribute : ov::Exception {
    OPENVINO_SUPPRESS_DEPRECATED_START
    explicit UnknownAttribute(const std::string& node, const std::string& name)
        : ov::Exception{"Node (" + node + "): unknown attribute \'" + name + "\'"} {}
    OPENVINO_SUPPRESS_DEPRECATED_END
};

}  // namespace error::node

// forward declaration
class Graph;
class Subgraph;
class Tensor;
class SparseTensor;
class Attribute;
class DecoderBaseOperation;
class TranslateSession;

using ::ONNX_NAMESPACE::NodeProto;

class Node {
public:
    Node() = delete;
    // TODO: hide this ctor since it uses protobufs generated structures
    Node(const NodeProto& node_proto, Graph* graph);
    Node(std::shared_ptr<const DecoderBaseOperation> decoder, TranslateSession* translate_session);

    Node(Node&&) noexcept;
    Node(const Node&);

    Node& operator=(Node&&) noexcept = delete;
    Node& operator=(const Node&) = delete;

    ov::OutputVector get_ov_inputs() const;
    const std::string& domain() const;
    const std::string& op_type() const;
    const std::string& get_name() const;
    int64_t opset_version() const;
    std::vector<std::string> get_attribute_names() const;
    const Attribute& get_attribute(const std::string& name) const;
    ov::Any get_attribute_any(const std::string& name) const;

    /// \brief Describe the ONNX Node to make debugging graphs easier
    /// Function will return the Node's name if it has one, or the names of its outputs.
    /// \return Description of Node
    const std::string& get_description() const;

    const std::string& input(int index) const;
    std::size_t get_inputs_size() const;

    const std::vector<std::reference_wrapper<const std::string>> get_output_names() const;
    const std::string& output(int index) const;
    std::size_t get_outputs_size() const;
    /// \brief Declared (value_info / graph output) shape of an output; dynamic when the model doesn't declare it.
    ov::PartialShape get_output_partial_shape(std::size_t index) const;

    bool has_attribute(const std::string& name) const;

    bool has_subgraphs() const;
    const std::unordered_map<std::string, std::shared_ptr<Subgraph>>& get_subgraphs() const;

    template <typename T>
    T get_attribute_value(const std::string& name, T default_value) const;

    template <typename T>
    T get_attribute_value(const std::string& name) const;

    template <typename T>
    std::shared_ptr<ov::op::v0::Constant> get_attribute_as_constant(const std::string& name) const;

    template <typename T>
    std::shared_ptr<ov::op::v0::Constant> get_attribute_as_constant(const std::string& name,
                                                                    ov::element::Type type) const;

    template <typename T>
    std::shared_ptr<ov::op::v0::Constant> get_attribute_as_constant(const std::string& name, T default_value) const;

    template <typename T>
    std::shared_ptr<ov::op::v0::Constant> get_attribute_as_constant(const std::string& name,
                                                                    T default_value,
                                                                    ov::element::Type type) const;

    inline bool has_decoder() const {
        return m_decoder != nullptr;
    }

    TranslateSession* get_translate_session() const {
        return m_translate_session;
    }

private:
    template <typename T>
    std::shared_ptr<ov::op::v0::Constant> get_decoder_attribute_as_constant(const std::string& name) const;

    template <typename T>
    std::shared_ptr<ov::op::v0::Constant> get_decoder_attribute_as_constant(const std::string& name,
                                                                            T default_value) const;
    class Impl;
    // In this case we need custom deleter, because Impl is an incomplete
    // type. Node's are elements of std::vector. Without custom deleter
    // compilation fails; the compiler is unable to parameterize an allocator's
    // default deleter due to incomple type.
    std::unique_ptr<Impl, void (*)(Impl*)> m_pimpl;
    std::shared_ptr<const DecoderBaseOperation> m_decoder;
    TranslateSession* m_translate_session;
};

template <>
float Node::get_attribute_value(const std::string& name, float default_value) const;

template <>
double Node::get_attribute_value(const std::string& name, double default_value) const;

template <>
std::int64_t Node::get_attribute_value(const std::string& name, std::int64_t default_value) const;

template <>
std::string Node::get_attribute_value(const std::string& name, std::string default_value) const;

template <>
Tensor Node::get_attribute_value(const std::string& name, Tensor default_value) const;

template <>
SparseTensor Node::get_attribute_value(const std::string& name, SparseTensor default_value) const;

template <>
Graph Node::get_attribute_value(const std::string& name, Graph default_value) const;

template <>
std::vector<float> Node::get_attribute_value(const std::string& name, std::vector<float> default_value) const;

template <>
std::vector<double> Node::get_attribute_value(const std::string& name, std::vector<double> default_value) const;

template <>
std::vector<std::int64_t> Node::get_attribute_value(const std::string& name,
                                                    std::vector<std::int64_t> default_value) const;

template <>
std::vector<std::size_t> Node::get_attribute_value(const std::string& name,
                                                   std::vector<std::size_t> default_value) const;

template <>
std::vector<std::string> Node::get_attribute_value(const std::string& name,
                                                   std::vector<std::string> default_value) const;

template <>
std::vector<Tensor> Node::get_attribute_value(const std::string& name, std::vector<Tensor> default_value) const;

template <>
std::vector<SparseTensor> Node::get_attribute_value(const std::string& name,
                                                    std::vector<SparseTensor> default_value) const;

template <>
std::vector<Graph> Node::get_attribute_value(const std::string& name, std::vector<Graph> default_value) const;

template <>
std::shared_ptr<ov::Model> Node::get_attribute_value(const std::string& name,
                                                     std::shared_ptr<ov::Model> default_value) const;

template <>
float Node::get_attribute_value(const std::string& name) const;

template <>
double Node::get_attribute_value(const std::string& name) const;

template <>
std::int64_t Node::get_attribute_value(const std::string& name) const;

template <>
std::size_t Node::get_attribute_value(const std::string& name) const;

template <>
std::string Node::get_attribute_value(const std::string& name) const;

template <>
Tensor Node::get_attribute_value(const std::string& name) const;

template <>
SparseTensor Node::get_attribute_value(const std::string& name) const;

template <>
Subgraph Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<float> Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<double> Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<std::int64_t> Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<std::size_t> Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<std::string> Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<Tensor> Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<SparseTensor> Node::get_attribute_value(const std::string& name) const;

template <>
std::vector<Graph> Node::get_attribute_value(const std::string& name) const;

template <>
std::shared_ptr<ov::Model> Node::get_attribute_value(const std::string& name) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<std::vector<int64_t>>(
    const std::string& name) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<std::vector<int64_t>>(
    const std::string& name,
    ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      std::vector<int64_t> default_value) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      std::vector<int64_t> default_value,
                                                                      ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<float>(const std::string& name) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      float default_value) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      float default_value,
                                                                      ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<float>(const std::string& name,
                                                                             ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<double>(const std::string& name) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      double default_value) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<double>(const std::string& name,
                                                                              ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      double default_value,
                                                                      ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<int64_t>(const std::string& name) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<int64_t>(const std::string& name,
                                                                               ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      int64_t default_value) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant<int64_t>(const std::string& name,
                                                                               ov::element::Type type) const;

template <>
std::shared_ptr<ov::op::v0::Constant> Node::get_attribute_as_constant(const std::string& name,
                                                                      int64_t default_value,
                                                                      ov::element::Type type) const;

OPENVINO_SUPPRESS_DEPRECATED_START
inline std::ostream& operator<<(std::ostream& outs, const Node& node) {
    return (outs << "<Node(" << node.op_type() << "): " << node.get_description() << ">");
}
OPENVINO_SUPPRESS_DEPRECATED_END

}  // namespace ov::frontend::onnx
