// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/graph_iterator_c.hpp"

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/onnx/decoder.hpp"
#include "openvino/util/file_util.hpp"
#include "utils/common.hpp"
#include "utils/tensor_external_data.hpp"

namespace ov::frontend::onnx {
namespace {

// A non-null data pointer is what marks a tensor as an initializer, so empty RAW data points here.
constexpr uint8_t empty_payload = 0;

std::string to_std_string(const char* str) {
    return str != nullptr ? std::string{str} : std::string{};
}

std::string to_std_string(const ov_onnx_gi_string_t& str) {
    FRONT_END_GENERAL_CHECK(str.data != nullptr || str.size == 0,
                            "ONNX graph iterator: string of ",
                            str.size,
                            " bytes has no data");
    return str.size == 0 ? std::string{} : std::string{str.data, str.size};
}

template <class To>
bool fits(uint64_t value) {
    if constexpr (sizeof(To) >= sizeof(uint64_t)) {
        return true;
    } else {
        return value <= std::numeric_limits<To>::max();
    }
}

template <class T>
void check_array(const T* data, size_t count, const char* what) {
    FRONT_END_GENERAL_CHECK(data != nullptr || count == 0,
                            "ONNX graph iterator: ",
                            what,
                            " has ",
                            count,
                            " elements but no data");
}

std::vector<std::string> to_strings(const ov_onnx_gi_string_t* data, size_t count, const char* what) {
    check_array(data, count, what);
    std::vector<std::string> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        result.push_back(to_std_string(data[i]));
    }
    return result;
}

ov::PartialShape to_partial_shape(int64_t rank, const int64_t* dims) {
    if (rank == -1) {
        return ov::PartialShape::dynamic();
    }
    FRONT_END_GENERAL_CHECK(rank >= 0 && fits<size_t>(static_cast<uint64_t>(rank)),
                            "ONNX graph iterator: invalid tensor rank ",
                            rank);
    const auto count = static_cast<size_t>(rank);
    check_array(dims, count, "tensor shape");
    std::vector<ov::Dimension> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        FRONT_END_GENERAL_CHECK(dims[i] >= -1, "ONNX graph iterator: invalid dimension ", dims[i], " at index ", i);
        result.emplace_back(dims[i] == -1 ? ov::Dimension::dynamic() : ov::Dimension(dims[i]));
    }
    return ov::PartialShape(std::move(result));
}

std::optional<std::string> find_handle_error(const ov_onnx_graph_iterator_t* handle) {
    if (handle == nullptr) {
        return "the handle is NULL";
    }
    if (handle->version != OV_ONNX_GRAPH_ITERATOR_VERSION) {
        return "version " + std::to_string(handle->version) + " is not supported (expected " +
               std::to_string(OV_ONNX_GRAPH_ITERATOR_VERSION) + ")";
    }
    if (handle->struct_size < sizeof(ov_onnx_graph_iterator_t)) {
        return "handle struct_size " + std::to_string(handle->struct_size) + " is smaller than " +
               std::to_string(sizeof(ov_onnx_graph_iterator_t));
    }
    const auto* api = handle->api;
    if (api == nullptr) {
        return "the function table is NULL";
    }
    if (api->version != OV_ONNX_GRAPH_ITERATOR_VERSION) {
        return "function table version " + std::to_string(api->version) + " is not supported (expected " +
               std::to_string(OV_ONNX_GRAPH_ITERATOR_VERSION) + ")";
    }
    if (api->struct_size < sizeof(ov_onnx_graph_iterator_api_t)) {
        return "function table struct_size " + std::to_string(api->struct_size) + " is smaller than " +
               std::to_string(sizeof(ov_onnx_graph_iterator_api_t));
    }
    const bool complete = api->release != nullptr && api->get_model_dir != nullptr &&
                          api->get_opset_version != nullptr && api->get_metadata != nullptr &&
                          api->get_input_count != nullptr && api->get_input != nullptr &&
                          api->get_output_count != nullptr && api->get_output != nullptr &&
                          api->get_node_count != nullptr && api->acquire_node != nullptr &&
                          api->release_node != nullptr;
    if (!complete) {
        return "the function table has a NULL entry (only get_last_error may be NULL)";
    }
    return std::nullopt;
}

void validate_handle(const ov_onnx_graph_iterator_t* handle) {
    const auto error = find_handle_error(handle);
    FRONT_END_GENERAL_CHECK(!error, "ONNX graph iterator: ", error.value_or(""));
}

class NodeHandle;

/// Client graph context. Owns `ctx` (calls release) for top-level graphs. A nested graph borrows `ctx` from the node
/// whose attribute holds it and keeps that node alive, so everything that refers to the nested graph (its iterator,
/// decoders and their nodes) also keeps every enclosing node and the top-level context alive.
class GraphContext {
public:
    GraphContext(const ov_onnx_graph_iterator_api_t* api,
                 void* ctx,
                 bool owned,
                 std::shared_ptr<const NodeHandle> parent = nullptr)
        : m_api(api),
          m_ctx(ctx),
          m_owned(owned),
          m_parent(std::move(parent)) {}

    ~GraphContext() {
        // `release` sits at a fixed position in every version of the table, so this is safe before validation.
        if (m_owned && m_api != nullptr && m_api->release != nullptr) {
            m_api->release(m_ctx);
        }
    }

    GraphContext(const GraphContext&) = delete;
    GraphContext& operator=(const GraphContext&) = delete;
    GraphContext(GraphContext&&) = delete;
    GraphContext& operator=(GraphContext&&) = delete;

    const ov_onnx_graph_iterator_api_t& api() const {
        return *m_api;
    }

    void* ctx() const {
        return m_ctx;
    }

    void check(int32_t status, const char* callback) const {
        if (status == OV_ONNX_GI_OK) {
            return;
        }
        const char* message = m_api->get_last_error != nullptr ? m_api->get_last_error(m_ctx) : nullptr;
        FRONT_END_GENERAL_CHECK(status == OV_ONNX_GI_OK,
                                "ONNX graph iterator: ",
                                callback,
                                " failed with status ",
                                status,
                                message != nullptr ? ": " : "",
                                to_std_string(message));
    }

private:
    const ov_onnx_graph_iterator_api_t* m_api;
    void* m_ctx;
    bool m_owned;
    // Destroyed after the destructor body, so the parent node is released after this context.
    std::shared_ptr<const NodeHandle> m_parent;
};

/// A node acquired from the client; released when the last decoder or nested graph that uses it is destroyed.
class NodeHandle {
public:
    NodeHandle(std::shared_ptr<const GraphContext> graph, const ov_onnx_gi_node_t* node)
        : m_graph(std::move(graph)),
          m_node(node) {}

    ~NodeHandle() {
        m_graph->api().release_node(m_graph->ctx(), m_node);
    }

    NodeHandle(const NodeHandle&) = delete;
    NodeHandle& operator=(const NodeHandle&) = delete;
    NodeHandle(NodeHandle&&) = delete;
    NodeHandle& operator=(NodeHandle&&) = delete;

    const ov_onnx_gi_node_t& node() const {
        return *m_node;
    }

    const GraphContext& graph() const {
        return *m_graph;
    }

private:
    std::shared_ptr<const GraphContext> m_graph;
    const ov_onnx_gi_node_t* m_node;
};

/// TensorMetaInfo together with the name storage it points to. Not movable: m_tensor_name points into the object.
struct OwnedTensorMetaInfo {
    OwnedTensorMetaInfo() = default;
    OwnedTensorMetaInfo(const OwnedTensorMetaInfo&) = delete;
    OwnedTensorMetaInfo& operator=(const OwnedTensorMetaInfo&) = delete;
    OwnedTensorMetaInfo(OwnedTensorMetaInfo&&) = delete;
    OwnedTensorMetaInfo& operator=(OwnedTensorMetaInfo&&) = delete;

    void assign(const ov_onnx_gi_tensor_t& tensor);

    std::string name;
    TensorMetaInfo info{};
};

void validate_source_provenance(const ov_onnx_gi_tensor_t& tensor) {
    const auto location = tensor.source_location;
    FRONT_END_GENERAL_CHECK(location >= OV_ONNX_GI_SOURCE_UNKNOWN && location <= OV_ONNX_GI_SOURCE_EXTERNAL,
                            "ONNX graph iterator: tensor '",
                            to_std_string(tensor.name),
                            "' has unknown source_location ",
                            location);
    FRONT_END_GENERAL_CHECK(tensor.source_external.location == nullptr || location == OV_ONNX_GI_SOURCE_EXTERNAL,
                            "ONNX graph iterator: tensor '",
                            to_std_string(tensor.name),
                            "' declares a source external data location but its source_location is ",
                            location);
}

void OwnedTensorMetaInfo::assign(const ov_onnx_gi_tensor_t& tensor) {
    name = to_std_string(tensor.name);
    info = TensorMetaInfo{};
    info.m_tensor_name = &name;
    info.m_element_type = common::get_ov_element_type(tensor.element_type);
    info.m_partial_shape = to_partial_shape(tensor.rank, tensor.dims);
    info.m_tensor_data = nullptr;
    info.m_tensor_data_size = 0;
    info.m_external_location = nullptr;
    info.m_is_raw = false;

    switch (tensor.data_kind) {
    case OV_ONNX_GI_DATA_NONE:
        break;
    case OV_ONNX_GI_DATA_RAW: {
        const auto& raw = tensor.data.raw;
        FRONT_END_GENERAL_CHECK(raw.data != nullptr || raw.size == 0,
                                "ONNX graph iterator: tensor '",
                                name,
                                "' has ",
                                raw.size,
                                " bytes of RAW data but no data pointer");
        info.m_tensor_data = raw.data != nullptr ? static_cast<const uint8_t*>(raw.data) : &empty_payload;
        info.m_tensor_data_size = raw.size;
        info.m_is_raw = true;
        break;
    }
    case OV_ONNX_GI_DATA_STRINGS:
        FRONT_END_GENERAL_CHECK(info.m_element_type == ov::element::string,
                                "ONNX graph iterator: tensor '",
                                name,
                                "' has STRINGS data but element type ",
                                info.m_element_type);
        info.m_tensor_data_any = to_strings(tensor.data.strings.data, tensor.data.strings.count, "string tensor");
        // For non-raw data the FE expects the element count.
        info.m_tensor_data_size = tensor.data.strings.count;
        break;
    case OV_ONNX_GI_DATA_EXTERNAL: {
        const auto& external = tensor.data.external;
        const auto location = to_std_string(external.location);
        FRONT_END_GENERAL_CHECK(!location.empty(),
                                "ONNX graph iterator: tensor '",
                                name,
                                "' has EXTERNAL data without a location");
        FRONT_END_GENERAL_CHECK(location != detail::ORT_MEM_ADDR,
                                "ONNX graph iterator: tensor '",
                                name,
                                "' uses the reserved location ",
                                detail::ORT_MEM_ADDR,
                                "; pass data held in memory as RAW");
        FRONT_END_GENERAL_CHECK(fits<uintptr_t>(external.offset) && fits<size_t>(external.size),
                                "ONNX graph iterator: tensor '",
                                name,
                                "' external data offset ",
                                external.offset,
                                " or size ",
                                external.size,
                                " does not fit the address space");
        info.m_external_location = std::make_shared<std::string>(location);
        // FE convention for external data: m_tensor_data carries the file offset, it is never dereferenced.
        info.m_tensor_data = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(external.offset));
        info.m_tensor_data_size = static_cast<size_t>(external.size);
        break;
    }
    default:
        FRONT_END_GENERAL_CHECK(false,
                                "ONNX graph iterator: tensor '",
                                name,
                                "' has unknown data_kind ",
                                tensor.data_kind);
    }
    validate_source_provenance(tensor);
}

/// Decoder for a graph input or output, or for a tensor attribute.
class CDecoderTensor : public DecoderBaseTensor {
public:
    /// \param owner  keeps alive the client object that owns the tensor's data
    CDecoderTensor(const ov_onnx_gi_tensor_t& tensor,
                   int64_t input_idx,
                   int64_t output_idx,
                   std::shared_ptr<const void> owner)
        : m_owner(std::move(owner)),
          m_input_idx(input_idx),
          m_output_idx(output_idx) {
        m_info.assign(tensor);
    }

    const TensorMetaInfo& get_tensor_info() const override {
        return m_info.info;
    }
    int64_t get_input_idx() const override {
        return m_input_idx;
    }
    int64_t get_output_idx() const override {
        return m_output_idx;
    }
    ov::Any get_attribute(const std::string&) const override {
        return nullptr;
    }
    size_t get_input_size() const override {
        return 0;
    }
    void get_input_node(size_t, std::string&, std::string&, size_t&) const override {}
    const std::string& get_op_type() const override {
        return m_empty;
    }
    const std::string& get_op_name() const override {
        return m_empty;
    }

private:
    std::shared_ptr<const void> m_owner;
    OwnedTensorMetaInfo m_info;
    int64_t m_input_idx;
    int64_t m_output_idx;
    const std::string m_empty{};
};

class CGraphIterator : public GraphIterator {
public:
    explicit CGraphIterator(std::shared_ptr<const GraphContext> graph);

    size_t size() const override {
        return m_size;
    }
    void reset() override {
        m_index = 0;
    }
    void next() override {
        if (m_index < m_size) {
            ++m_index;
        }
    }
    bool is_end() const override {
        return m_index >= m_size;
    }
    std::shared_ptr<DecoderBase> get_decoder() const override;
    int64_t get_opset_version(const std::string& domain) const override;
    std::map<std::string, std::string> get_metadata() const override;
    std::filesystem::path get_model_dir() const override;

private:
    std::shared_ptr<const GraphContext> m_graph;
    size_t m_input_count = 0;
    size_t m_output_count = 0;
    size_t m_size = 0;
    size_t m_index = 0;
};

GraphIterator::Ptr make_nested_graph_iterator(const ov_onnx_graph_iterator_t* handle,
                                              std::shared_ptr<const NodeHandle> parent) {
    validate_handle(handle);
    std::shared_ptr<const GraphContext> graph =
        std::make_shared<GraphContext>(handle->api, handle->ctx, false, std::move(parent));
    return std::make_shared<CGraphIterator>(std::move(graph));
}

class CDecoderOperation : public DecoderBaseOperation {
public:
    explicit CDecoderOperation(std::shared_ptr<const NodeHandle> node_handle);

    const std::string& get_input_tensor_name(size_t idx) const override {
        return input(idx).name;
    }
    ov::element::Type get_input_tensor_type(size_t idx) const override {
        return input(idx).info.m_element_type;
    }
    const std::string& get_output_tensor_name(size_t idx) const override {
        return output(idx).name;
    }
    ov::element::Type get_output_tensor_type(size_t idx) const override {
        return output(idx).info.m_element_type;
    }
    const TensorMetaInfo& get_input_tensor_info(size_t idx) const override {
        return input(idx).info;
    }
    const TensorMetaInfo& get_output_tensor_info(size_t idx) const override {
        return output(idx).info;
    }
    size_t get_input_size() const override {
        return m_inputs.size();
    }
    size_t get_output_size() const override {
        return m_outputs.size();
    }
    uint64_t get_op_set() const override {
        return m_opset;
    }
    const std::string& get_domain() const override {
        return m_domain;
    }
    const std::string& get_op_type() const override {
        return m_op_type;
    }
    const std::string& get_op_name() const override {
        return m_name;
    }
    const std::string& get_name() const override {
        return m_name;
    }
    bool has_attribute(const std::string& name) const override {
        return m_attributes.count(name) != 0;
    }
    ov::Any get_attribute(const std::string& name) const override;
    void get_input_node(size_t, std::string&, std::string&, size_t&) const override {}
    void experimental_get_internal_structures(const void** node_def) const override {
        FRONT_END_GENERAL_CHECK(node_def != nullptr, "ONNX graph iterator: node_def output pointer is NULL");
        *node_def = m_node->node().native_handle;
    }

private:
    const OwnedTensorMetaInfo& input(size_t idx) const {
        FRONT_END_GENERAL_CHECK(idx < m_inputs.size(),
                                "ONNX graph iterator: input index ",
                                idx,
                                " is out of range for node '",
                                m_name,
                                "' with ",
                                m_inputs.size(),
                                " inputs");
        return m_inputs[idx];
    }
    const OwnedTensorMetaInfo& output(size_t idx) const {
        FRONT_END_GENERAL_CHECK(idx < m_outputs.size(),
                                "ONNX graph iterator: output index ",
                                idx,
                                " is out of range for node '",
                                m_name,
                                "' with ",
                                m_outputs.size(),
                                " outputs");
        return m_outputs[idx];
    }
    std::shared_ptr<DecoderBase> make_tensor_decoder(const ov_onnx_gi_tensor_t* tensor, const std::string& attr) const;

    std::shared_ptr<const NodeHandle> m_node;
    std::string m_op_type;
    std::string m_name;
    std::string m_domain;
    uint64_t m_opset = 0;
    // Sized once in the constructor and never resized: TensorMetaInfo::m_tensor_name points into the elements.
    std::vector<OwnedTensorMetaInfo> m_inputs;
    std::vector<OwnedTensorMetaInfo> m_outputs;
    std::unordered_map<std::string, const ov_onnx_gi_attribute_t*> m_attributes;
};

CDecoderOperation::CDecoderOperation(std::shared_ptr<const NodeHandle> node_handle)
    : m_node(std::move(node_handle)) {
    const auto& node = m_node->node();
    m_op_type = to_std_string(node.op_type);
    m_name = to_std_string(node.name);
    m_domain = to_std_string(node.domain);
    // The operator registry keys the default domain as "".
    if (m_domain == "ai.onnx") {
        m_domain.clear();
    }
    FRONT_END_GENERAL_CHECK(!m_op_type.empty(), "ONNX graph iterator: node '", m_name, "' has no op_type");
    FRONT_END_GENERAL_CHECK(node.opset_version >= 0,
                            "ONNX graph iterator: node '",
                            m_name,
                            "' has invalid opset_version ",
                            node.opset_version);
    m_opset = static_cast<uint64_t>(node.opset_version);

    check_array(node.inputs, node.input_count, "node inputs");
    check_array(node.outputs, node.output_count, "node outputs");
    check_array(node.attributes, node.attribute_count, "node attributes");

    m_inputs = std::vector<OwnedTensorMetaInfo>(node.input_count);
    for (size_t i = 0; i < node.input_count; ++i) {
        m_inputs[i].assign(node.inputs[i]);
    }
    m_outputs = std::vector<OwnedTensorMetaInfo>(node.output_count);
    for (size_t i = 0; i < node.output_count; ++i) {
        m_outputs[i].assign(node.outputs[i]);
    }

    m_attributes.reserve(node.attribute_count);
    for (size_t i = 0; i < node.attribute_count; ++i) {
        const auto& attribute = node.attributes[i];
        auto attr_name = to_std_string(attribute.name);
        FRONT_END_GENERAL_CHECK(!attr_name.empty(),
                                "ONNX graph iterator: node '",
                                m_name,
                                "' has an attribute without a name");
        const bool inserted = m_attributes.emplace(attr_name, &attribute).second;
        FRONT_END_GENERAL_CHECK(inserted,
                                "ONNX graph iterator: node '",
                                m_name,
                                "' has duplicate attribute '",
                                attr_name,
                                "'");
    }
}

std::shared_ptr<DecoderBase> CDecoderOperation::make_tensor_decoder(const ov_onnx_gi_tensor_t* tensor,
                                                                    const std::string& attr) const {
    FRONT_END_GENERAL_CHECK(tensor != nullptr,
                            "ONNX graph iterator: tensor attribute '",
                            attr,
                            "' of node '",
                            m_name,
                            "' is NULL");
    return std::make_shared<CDecoderTensor>(*tensor, -1, -1, m_node);
}

ov::Any CDecoderOperation::get_attribute(const std::string& name) const {
    const auto it = m_attributes.find(name);
    if (it == m_attributes.end()) {
        return nullptr;
    }
    const auto& attr = *it->second;
    // Converted on every call, like the protobuf decoder: a nested graph iterator must start at its first item for
    // each InputModel built from it.
    switch (attr.type) {
    case OV_ONNX_GI_ATTR_FLOAT:
        return attr.value.f;
    case OV_ONNX_GI_ATTR_INT:
        return attr.value.i;
    case OV_ONNX_GI_ATTR_STRING:
        return to_std_string(attr.value.s);
    case OV_ONNX_GI_ATTR_FLOATS: {
        const auto& floats = attr.value.floats;
        check_array(floats.data, floats.count, "float attribute");
        return std::vector<float>(floats.data, floats.data + floats.count);
    }
    case OV_ONNX_GI_ATTR_INTS: {
        const auto& ints = attr.value.ints;
        check_array(ints.data, ints.count, "int attribute");
        return std::vector<int64_t>(ints.data, ints.data + ints.count);
    }
    case OV_ONNX_GI_ATTR_STRINGS:
        return to_strings(attr.value.strings.data, attr.value.strings.count, "string attribute");
    case OV_ONNX_GI_ATTR_TENSOR:
        return make_tensor_decoder(attr.value.tensor, name);
    case OV_ONNX_GI_ATTR_SPARSE_TENSOR: {
        const auto* sparse = attr.value.sparse_tensor;
        FRONT_END_GENERAL_CHECK(sparse != nullptr,
                                "ONNX graph iterator: sparse tensor attribute '",
                                name,
                                "' of node '",
                                m_name,
                                "' is NULL");
        SparseTensorInfo info{};
        info.m_partial_shape = to_partial_shape(sparse->rank, sparse->dims);
        info.m_values = make_tensor_decoder(&sparse->values, name);
        info.m_indices = make_tensor_decoder(&sparse->indices, name);
        return info;
    }
    case OV_ONNX_GI_ATTR_GRAPH:
        FRONT_END_GENERAL_CHECK(attr.value.graph != nullptr,
                                "ONNX graph iterator: graph attribute '",
                                name,
                                "' of node '",
                                m_name,
                                "' is NULL");
        return make_nested_graph_iterator(attr.value.graph, m_node);
    default:
        FRONT_END_GENERAL_CHECK(false,
                                "ONNX graph iterator: attribute '",
                                name,
                                "' of node '",
                                m_name,
                                "' has unsupported type ",
                                attr.type);
    }
    return nullptr;
}

CGraphIterator::CGraphIterator(std::shared_ptr<const GraphContext> graph) : m_graph(std::move(graph)) {
    const auto& api = m_graph->api();
    m_input_count = api.get_input_count(m_graph->ctx());
    m_output_count = api.get_output_count(m_graph->ctx());
    const size_t node_count = api.get_node_count(m_graph->ctx());
    constexpr auto max_size = std::numeric_limits<size_t>::max();
    FRONT_END_GENERAL_CHECK(m_input_count <= max_size - m_output_count &&
                                node_count <= max_size - m_input_count - m_output_count,
                            "ONNX graph iterator: too many items (",
                            m_input_count,
                            " inputs, ",
                            m_output_count,
                            " outputs, ",
                            node_count,
                            " nodes)");
    m_size = m_input_count + m_output_count + node_count;
}

std::shared_ptr<DecoderBase> CGraphIterator::get_decoder() const {
    if (m_index >= m_size) {
        return nullptr;
    }
    const auto& api = m_graph->api();
    void* ctx = m_graph->ctx();
    const ov_onnx_gi_tensor_t* tensor = nullptr;
    if (m_index < m_input_count) {
        m_graph->check(api.get_input(ctx, m_index, &tensor), "get_input");
        FRONT_END_GENERAL_CHECK(tensor != nullptr, "ONNX graph iterator: get_input returned NULL for index ", m_index);
        return std::make_shared<CDecoderTensor>(*tensor, static_cast<int64_t>(m_index), -1, m_graph);
    }
    if (m_index < m_input_count + m_output_count) {
        const size_t output_idx = m_index - m_input_count;
        m_graph->check(api.get_output(ctx, output_idx, &tensor), "get_output");
        FRONT_END_GENERAL_CHECK(tensor != nullptr,
                                "ONNX graph iterator: get_output returned NULL for index ",
                                output_idx);
        return std::make_shared<CDecoderTensor>(*tensor, -1, static_cast<int64_t>(output_idx), m_graph);
    }
    const size_t node_idx = m_index - m_input_count - m_output_count;
    const ov_onnx_gi_node_t* node = nullptr;
    m_graph->check(api.acquire_node(ctx, node_idx, &node), "acquire_node");
    FRONT_END_GENERAL_CHECK(node != nullptr, "ONNX graph iterator: acquire_node returned NULL for index ", node_idx);
    std::shared_ptr<const NodeHandle> node_handle = std::make_shared<NodeHandle>(m_graph, node);
    return std::make_shared<CDecoderOperation>(std::move(node_handle));
}

int64_t CGraphIterator::get_opset_version(const std::string& domain) const {
    return m_graph->api().get_opset_version(m_graph->ctx(), domain.c_str());
}

std::map<std::string, std::string> CGraphIterator::get_metadata() const {
    const ov_onnx_gi_metadata_entry_t* entries = nullptr;
    size_t count = 0;
    m_graph->check(m_graph->api().get_metadata(m_graph->ctx(), &entries, &count), "get_metadata");
    check_array(entries, count, "metadata");
    std::map<std::string, std::string> result;
    for (size_t i = 0; i < count; ++i) {
        FRONT_END_GENERAL_CHECK(entries[i].key != nullptr, "ONNX graph iterator: metadata entry ", i, " has no key");
        result[entries[i].key] = to_std_string(entries[i].value);
    }
    return result;
}

std::filesystem::path CGraphIterator::get_model_dir() const {
    return ov::util::make_path(to_std_string(m_graph->api().get_model_dir(m_graph->ctx())));
}

}  // namespace

bool is_supported_graph_iterator(const ov_onnx_graph_iterator_t* handle) {
    return !find_handle_error(handle).has_value();
}

GraphIterator::Ptr make_graph_iterator(const ov_onnx_graph_iterator_t* handle) {
    FRONT_END_GENERAL_CHECK(handle != nullptr, "ONNX graph iterator: the handle is NULL");
    // Take ownership before validating, so that every exit path releases the client context.
    std::shared_ptr<const GraphContext> graph = std::make_shared<GraphContext>(handle->api, handle->ctx, true);
    validate_handle(handle);
    return std::make_shared<CGraphIterator>(std::move(graph));
}

}  // namespace ov::frontend::onnx
