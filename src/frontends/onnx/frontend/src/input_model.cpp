// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "input_model.hpp"

#include <utility>

#include "openvino/frontend/exception.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/log.hpp"
#include "ops_bridge.hpp"
#include "place.hpp"

using namespace ov;
using namespace ov::frontend::onnx;

InputModel::InputModel(const std::filesystem::path& path, const bool enable_mmap, frontend::ExtensionHolder extensions)
    : m_editor{std::make_shared<ONNXModelEditor>(path, enable_mmap, std::move(extensions))} {}

InputModel::InputModel(std::istream& model_stream, const bool enable_mmap, frontend::ExtensionHolder extensions)
    : m_editor{std::make_shared<ONNXModelEditor>(model_stream, "", enable_mmap, std::move(extensions))} {}

InputModel::InputModel(std::istream& model_stream,
                       const std::filesystem::path& path,
                       const bool enable_mmap,
                       frontend::ExtensionHolder extensions)
    : m_editor{std::make_shared<ONNXModelEditor>(model_stream, path, enable_mmap, std::move(extensions))} {}

InputModel::InputModel(std::shared_ptr<ModelProto> model_proto, frontend::ExtensionHolder extensions)
    : m_editor{std::make_shared<ONNXModelEditor>(model_proto, std::move(extensions))} {}

std::vector<ov::frontend::Place::Ptr> InputModel::get_inputs() const {
    const auto& inputs = m_editor->model_inputs();
    std::vector<ov::frontend::Place::Ptr> in_places;
    in_places.reserve(inputs.size());
    for (const auto& input : inputs) {
        in_places.push_back(std::make_shared<PlaceTensor>(input, m_editor));
    }
    return in_places;
}

std::vector<ov::frontend::Place::Ptr> InputModel::get_outputs() const {
    const auto& outputs = m_editor->model_outputs();
    std::vector<ov::frontend::Place::Ptr> out_places;
    out_places.reserve(outputs.size());
    for (const auto& output : outputs) {
        out_places.push_back(std::make_shared<PlaceTensor>(output, m_editor));
    }
    return out_places;
}

ov::frontend::Place::Ptr InputModel::get_place_by_tensor_name(const std::string& tensor_name) const {
    if (m_editor->is_correct_tensor_name(tensor_name)) {
        return std::make_shared<PlaceTensor>(tensor_name, m_editor);
    }
    return nullptr;
}

ov::frontend::Place::Ptr InputModel::get_place_by_input_index(size_t input_idx) const {
    FRONT_END_NOT_IMPLEMENTED(get_place_by_input_index);
}

ov::frontend::Place::Ptr InputModel::get_place_by_operation_name(const std::string& operation_name) const {
    if (m_editor->is_correct_and_unambiguous_node(operation_name)) {
        const auto node_index = m_editor->get_node_index(EditorNode{operation_name});
        EditorNode node{node_index};
        node.m_node_name = operation_name;
        return std::make_shared<PlaceOp>(node, m_editor);
    }
    return nullptr;
}

ov::frontend::Place::Ptr InputModel::get_place_by_operation_name_and_input_port(const std::string& operation_name,
                                                                                int input_port_index) {
    const auto op = get_place_by_operation_name(operation_name);
    if (op != nullptr) {
        return op->get_input_port(input_port_index);
    }
    return nullptr;
}

ov::frontend::Place::Ptr InputModel::get_place_by_operation_name_and_output_port(const std::string& operation_name,
                                                                                 int output_port_index) {
    const auto op = get_place_by_operation_name(operation_name);
    if (op != nullptr) {
        return op->get_output_port(output_port_index);
    }
    return nullptr;
}

void InputModel::set_name_for_tensor(const ov::frontend::Place::Ptr& tensor, const std::string& new_name) {
    FRONT_END_GENERAL_CHECK(tensor, __FUNCTION__, " expects a pointer to place.");

    const auto onnx_tensor = std::dynamic_pointer_cast<PlaceTensor>(tensor);
    FRONT_END_GENERAL_CHECK(onnx_tensor, __FUNCTION__, " expects a pointer to place of ONNX tensor type.");
    const auto original_name = onnx_tensor->get_names().at(0);
    onnx_tensor->set_name(new_name);

    if (m_additional_tensor_names.count(original_name) > 0) {
        m_additional_tensor_names[new_name] = m_additional_tensor_names[original_name];
        m_additional_tensor_names.erase(original_name);
    }

    if (m_inputs_to_reshape.count(original_name) > 0) {
        m_inputs_to_reshape[new_name] = m_inputs_to_reshape[original_name];
        m_inputs_to_reshape.erase(original_name);
    }
}

void InputModel::set_name_for_operation(const ov::frontend::Place::Ptr& operation, const std::string& new_name) {
    FRONT_END_GENERAL_CHECK(operation, __FUNCTION__, " expects a pointer to place.");

    const auto onnx_operation = std::dynamic_pointer_cast<PlaceOp>(operation);
    FRONT_END_GENERAL_CHECK(onnx_operation, __FUNCTION__, " expects a pointer to place of ONNX operation type.");
    onnx_operation->set_name(new_name);
}

void InputModel::free_name_for_operation(const std::string& name) {
    m_editor->clear_nodes_name(name);
}

void InputModel::set_name_for_dimension(const ov::frontend::Place::Ptr& tensor,
                                        size_t shape_dim_index,
                                        const std::string& dim_name) {
    FRONT_END_GENERAL_CHECK(tensor, __FUNCTION__, " expects a pointer to place.");

    const auto onnx_tensor = std::dynamic_pointer_cast<PlaceTensor>(tensor);
    FRONT_END_GENERAL_CHECK(onnx_tensor, __FUNCTION__, " expects a pointer to place of ONNX tensor type.");
    onnx_tensor->set_name_for_dimension(shape_dim_index, dim_name);
}

void InputModel::add_name_for_tensor(const ov::frontend::Place::Ptr& tensor, const std::string& new_name) {
    FRONT_END_GENERAL_CHECK(tensor, __FUNCTION__, " expects a pointer to place.");
    FRONT_END_GENERAL_CHECK(!new_name.empty(), "The additional tensor name cannot be empty.");

    ov::frontend::Place::Ptr tensor_place = tensor;
    const auto input_edge = std::dynamic_pointer_cast<PlaceInputEdge>(tensor);
    if (input_edge) {
        tensor_place = input_edge->get_source_tensor();
    }

    const auto onnx_tensor = std::dynamic_pointer_cast<PlaceTensor>(tensor_place);
    FRONT_END_GENERAL_CHECK(onnx_tensor != nullptr,
                            "Incorrect Place passed to add_name_for_tensor. This method expects a PlaceTensor object "
                            "pointing to the ONNX tensor.");

    auto& names_to_add = m_additional_tensor_names[onnx_tensor->get_names().at(0)];
    names_to_add.insert(new_name);
}

void InputModel::free_name_for_tensor(const std::string&) {
    FRONT_END_THROW("Method free_name_for_tensor is not applicable for ONNX model. ONNX tensor name is an identifier.");
}

void InputModel::set_partial_shape(const ov::frontend::Place::Ptr& place, const ov::PartialShape& shape) {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    std::string input_name;  // name of the model input which should be reshaped
    const auto input_edge = std::dynamic_pointer_cast<PlaceInputEdge>(place);
    if (input_edge) {
        const auto tensor_names = input_edge->get_source_tensor()->get_names();
        OPENVINO_ASSERT(!tensor_names.empty(), "Cannot retrieve input name. Setting new input shape is not possible.");
        input_name = tensor_names[0];
    } else {
        // fallback in case something else than an InputEdge is passed in - try to retrieve its name and reshape
        OPENVINO_ASSERT(!place->get_names().empty(),
                        "Cannot retrieve input name. Setting new input shape is not possible.");
        input_name = place->get_names()[0];
    }

    m_editor->set_input_shapes({{input_name, shape}});

    if (shape.get_min_shape() != shape.get_max_shape())
        m_inputs_to_reshape[input_name] = shape;
}

ov::PartialShape InputModel::get_partial_shape(const ov::frontend::Place::Ptr& place) const {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    std::string tensor_name;  // name of the model input which should be reshaped
    const auto input_edge = std::dynamic_pointer_cast<PlaceInputEdge>(place);
    const auto output_edge = std::dynamic_pointer_cast<PlaceOutputEdge>(place);
    if (input_edge) {
        const auto tensor_names = input_edge->get_source_tensor()->get_names();
        OPENVINO_ASSERT(!tensor_names.empty(),
                        "Cannot retrieve source tensor name for this InputEdge and thus partial shape.");
        tensor_name = tensor_names[0];
    } else if (output_edge) {
        const auto tensor_names = output_edge->get_target_tensor()->get_names();
        OPENVINO_ASSERT(!tensor_names.empty(),
                        "Cannot retrieve target tensor name for this OutputEdge and thus partial shape.");
        tensor_name = tensor_names[0];
    } else {
        tensor_name = place->get_names().at(0);
    }

    return m_editor->get_tensor_shape(tensor_name);
}

void InputModel::set_element_type(const ov::frontend::Place::Ptr& place, const ov::element::Type& type) {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    std::map<std::string, ov::element::Type_t> m;
    m[place->get_names().at(0)] = type;
    m_editor->set_input_types(m);
}

ov::element::Type InputModel::get_element_type(const ov::frontend::Place::Ptr& place) const {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    std::string tensor_name;
    const auto input_edge = std::dynamic_pointer_cast<PlaceInputEdge>(place);
    const auto output_edge = std::dynamic_pointer_cast<PlaceOutputEdge>(place);
    if (input_edge) {
        const auto tensor_names = input_edge->get_source_tensor()->get_names();
        OPENVINO_ASSERT(!tensor_names.empty(),
                        "Cannot retrieve source tensor name for this InputEdge and thus its element type.");
        tensor_name = tensor_names[0];
    } else if (output_edge) {
        const auto tensor_names = output_edge->get_target_tensor()->get_names();
        OPENVINO_ASSERT(!tensor_names.empty(),
                        "Cannot retrieve target tensor name for this OutputEdge and thus its element type.");
        tensor_name = tensor_names[0];
    } else {
        OPENVINO_ASSERT(place->get_names().size() > 0, "Place must have its name.");
        tensor_name = place->get_names().at(0);
    }

    if (place->is_input()) {
        return m_editor->get_input_type(tensor_name);
    }
    // now we can return the concrete element type only for model inputs
    return ov::element::dynamic;
}

std::shared_ptr<Model> InputModel::decode() {
    return m_editor->decode();
}

std::shared_ptr<Model> InputModel::convert() {
    auto converted_model = m_editor->get_function();
    add_tensor_names(converted_model);
    reshape_model_inputs(converted_model);
    return converted_model;
}

// Editor features
bool InputModel::is_correct_place(const ov::frontend::Place::Ptr& place) const {
    if (const auto tensor = std::dynamic_pointer_cast<PlaceTensor>(place)) {
        return m_editor->is_correct_tensor_name(tensor->get_names()[0]);
    }
    if (const auto op = std::dynamic_pointer_cast<PlaceOp>(place)) {
        return m_editor->is_correct_and_unambiguous_node(op->get_editor_node());
    }
    if (const auto input_edge = std::dynamic_pointer_cast<PlaceInputEdge>(place)) {
        if (auto tensor = std::dynamic_pointer_cast<PlaceTensor>(input_edge->get_source_tensor())) {
            return m_editor->is_correct_tensor_name(tensor->get_names()[0]);
        }
    }
    if (const auto output_edge = std::dynamic_pointer_cast<PlaceOutputEdge>(place)) {
        if (auto tensor = std::dynamic_pointer_cast<PlaceTensor>(output_edge->get_target_tensor())) {
            return m_editor->is_correct_tensor_name(tensor->get_names()[0]);
        }
    }
    return false;
}

void InputModel::override_all_outputs(const std::vector<ov::frontend::Place::Ptr>& outputs) {
    std::vector<Place::Ptr> expected_valid_outputs;
    for (const auto& output : outputs) {
        bool is_correct = is_correct_place(output);
        if (!is_correct)
            OPENVINO_WARN("Name  ",
                          output->get_names().at(0),
                          " of output node is not a correct node name. Ignoring this parameter.");
        else
            expected_valid_outputs.push_back(output);
    }

    extract_subgraph({}, expected_valid_outputs);

    FRONT_END_GENERAL_CHECK(std::all_of(std::begin(expected_valid_outputs),
                                        std::end(expected_valid_outputs),
                                        [](const ov::frontend::Place::Ptr& place) {
                                            return place->is_output();
                                        }),
                            "Not all provided arguments of override_all_outputs are new outputs of the model");

    const auto current_outputs = get_outputs();
    FRONT_END_GENERAL_CHECK(std::all_of(std::begin(current_outputs),
                                        std::end(current_outputs),
                                        [&](const Place::Ptr& current_out) {
                                            return std::find_if(std::begin(expected_valid_outputs),
                                                                std::end(expected_valid_outputs),
                                                                [&](const Place::Ptr& expected_out) {
                                                                    return expected_out->is_equal(current_out);
                                                                }) != std::end(current_outputs);
                                        }),
                            "Some other than expected outputs were created during override_all_outputs");
}

void InputModel::override_all_inputs(const std::vector<ov::frontend::Place::Ptr>& inputs) {
    std::vector<Place::Ptr> expected_valid_inputs;
    for (const auto& input : inputs) {
        bool is_correct = is_correct_place(input);
        if (!is_correct)
            OPENVINO_WARN("Name  ",
                          input->get_names().at(0),
                          " of input node is not a correct node. Ignoring this parameter.");
        else
            expected_valid_inputs.push_back(input);
    }

    const auto outputs_before_extraction = m_editor->model_outputs();
    extract_subgraph({expected_valid_inputs}, {});

    FRONT_END_GENERAL_CHECK(std::equal(std::begin(outputs_before_extraction),
                                       std::end(outputs_before_extraction),
                                       std::begin(m_editor->model_outputs())),
                            "All outputs should be preserved after override_all_inputs. Provided inputs does "
                            "not satisfy all outputs");

    const auto current_inputs = get_inputs();
    FRONT_END_GENERAL_CHECK(std::all_of(std::begin(current_inputs),
                                        std::end(current_inputs),
                                        [&](const Place::Ptr& current_in) {
                                            return std::find_if(std::begin(expected_valid_inputs),
                                                                std::end(expected_valid_inputs),
                                                                [&](const Place::Ptr& expected_in) {
                                                                    return expected_in->is_equal(current_in);
                                                                }) != std::end(current_inputs);
                                        }),
                            "Some other than expected inputs were created during override_all_inputs");
}

void InputModel::extract_subgraph(const std::vector<ov::frontend::Place::Ptr>& inputs,
                                  const std::vector<ov::frontend::Place::Ptr>& outputs) {
    std::vector<InputEdge> onnx_inputs = convert_place_to_input_edge(inputs);
    std::vector<OutputEdge> onnx_outputs = convert_place_to_output_edge(outputs);

    m_editor->extract_subgraph(onnx_inputs, onnx_outputs);
}

ov::frontend::Place::Ptr InputModel::add_output(const ov::frontend::Place::Ptr& place) {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    std::string name = place->get_names().at(0);

    const auto& outputs = m_editor->model_outputs();
    const auto& inputs = m_editor->model_inputs();

    auto find_output = std::find(std::begin(outputs), std::end(outputs), name);
    auto find_input = std::find(std::begin(inputs), std::end(inputs), name);

    if (find_input != inputs.end()) {
        return nullptr;
    }

    const auto output_port = place->get_producing_port();

    if (find_output != outputs.end()) {
        return place;
    } else if (const auto tensor = std::dynamic_pointer_cast<PlaceTensor>(place)) {
        auto tensor_name = tensor->get_names()[0];
        auto output_edge = m_editor->find_output_edge(tensor_name);
        m_editor->add_output(output_edge);
    } else if (const auto onnx_output_edge = std::dynamic_pointer_cast<PlaceOutputEdge>(output_port)) {
        FRONT_END_GENERAL_CHECK(onnx_output_edge, "Non-onnx output place was passed.");
        m_editor->add_output(onnx_output_edge->get_output_edge());
    } else {
        return nullptr;
    }

    return std::make_shared<PlaceTensor>(name, m_editor);
}

void InputModel::remove_output(const ov::frontend::Place::Ptr& place) {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    std::string name = place->get_names().at(0);
    std::vector<ov::frontend::Place::Ptr> outputs = get_outputs();
    const auto& output_names = m_editor->model_outputs();

    auto find_output = std::find(output_names.begin(), output_names.end(), name);

    if (find_output != output_names.end()) {
        outputs.erase(std::remove_if(outputs.begin(),
                                     outputs.end(),
                                     [&place](const ov::frontend::Place::Ptr& output) {
                                         return output->is_equal(place);
                                     }),
                      outputs.end());

        extract_subgraph({}, {outputs});
    }
}

void InputModel::cut_and_add_new_input(const ov::frontend::Place::Ptr& place, const std::string& new_name_optional) {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    if (place->is_input())
        return;

    std::vector<ov::frontend::Place::Ptr> inputs = get_inputs();
    std::vector<ov::frontend::Place::Ptr> outputs = get_outputs();

    const auto edge_place = convert_place_to_input_edge({place});
    const auto edge_outputs = convert_place_to_output_edge(outputs);

    if (!edge_place.empty() && !edge_outputs.empty()) {
        m_editor->extract_subgraph(edge_place, edge_outputs, true);

        // change name for newly created input, it is the last entry in get_inputs()
        if (!new_name_optional.empty()) {
            auto new_inputs = get_inputs();
            m_editor->set_tensor_name(new_inputs.back()->get_names().at(0), new_name_optional);
        }
    }
}

void InputModel::set_tensor_value(const ov::frontend::Place::Ptr& place, const void* value) {
    FRONT_END_GENERAL_CHECK(place, __FUNCTION__, " expects a pointer to place.");

    if (const auto var_place = std::dynamic_pointer_cast<PlaceTensor>(place)) {
        std::map<std::string, std::shared_ptr<ov::op::v0::Constant>> map;

        auto name = place->get_names().at(0);
        auto p_shape = m_editor->get_tensor_shape(name);
        auto el_type = m_editor->get_input_type(name);

        std::shared_ptr<ov::op::v0::Constant> constant =
            ov::op::v0::Constant::create(el_type, p_shape.to_shape(), value);

        constant->set_friendly_name(name);
        map.emplace(name, constant);
        m_editor->set_input_values(map);
    }
}

std::vector<InputEdge> InputModel::convert_place_to_input_edge(const std::vector<ov::frontend::Place::Ptr>& inputs) {
    std::vector<InputEdge> onnx_inputs;
    onnx_inputs.reserve(inputs.size());
    for (const auto& input : inputs) {
        if (const auto input_port = std::dynamic_pointer_cast<PlaceInputEdge>(input)) {
            input_port->check_if_valid();
            onnx_inputs.push_back(input_port->get_input_edge());
        } else if (const auto tensor = std::dynamic_pointer_cast<PlaceTensor>(input)) {
            const auto name = tensor->get_names().at(0);
            const auto consumers = m_editor->find_output_consumers(name);
            std::transform(std::begin(consumers),
                           std::end(consumers),
                           std::back_inserter(onnx_inputs),
                           [](const InputEdge& edge) {
                               return edge;
                           });
        } else if (const auto op = std::dynamic_pointer_cast<PlaceOp>(input)) {
            op->check_if_valid();
            const auto editor_node = op->get_editor_node();
            const auto op_inputs = m_editor->get_input_ports(editor_node);
            int node_idx = m_editor->get_node_index(editor_node);
            int port_idx = 0;
            std::transform(std::begin(op_inputs),
                           std::end(op_inputs),
                           std::back_inserter(onnx_inputs),
                           [&node_idx, &port_idx](const std::string&) {
                               return InputEdge{node_idx, port_idx++};
                           });
        }
    }

    return onnx_inputs;
}

std::vector<OutputEdge> InputModel::convert_place_to_output_edge(const std::vector<ov::frontend::Place::Ptr>& outputs) {
    std::vector<OutputEdge> onnx_outputs;
    onnx_outputs.reserve(outputs.size());
    for (const auto& output : outputs) {
        if (const auto output_port = std::dynamic_pointer_cast<PlaceOutputEdge>(output)) {
            output_port->check_if_valid();
            onnx_outputs.push_back(output_port->get_output_edge());
        } else if (const auto tensor = std::dynamic_pointer_cast<PlaceTensor>(output)) {
            const auto output_port = tensor->get_producing_port();
            const auto onnx_output_edge = std::dynamic_pointer_cast<PlaceOutputEdge>(output_port);
            FRONT_END_GENERAL_CHECK(onnx_output_edge,
                                    "Non-onnx output place was passed as extraction subgraph argument");
            onnx_outputs.push_back(onnx_output_edge->get_output_edge());
        } else if (const auto op = std::dynamic_pointer_cast<PlaceOp>(output)) {
            op->check_if_valid();
            const auto editor_node = op->get_editor_node();
            const auto op_outputs = m_editor->get_output_ports(editor_node);
            int node_idx = m_editor->get_node_index(editor_node);
            int port_idx = 0;
            std::transform(std::begin(op_outputs),
                           std::end(op_outputs),
                           std::back_inserter(onnx_outputs),
                           [&node_idx, &port_idx](const std::string&) {
                               return OutputEdge{node_idx, port_idx++};
                           });
        }
    }

    return onnx_outputs;
}

void InputModel::add_tensor_names(std::shared_ptr<Model>& model) {
    FRONT_END_GENERAL_CHECK(model, __FUNCTION__, " expects a pointer to model.");

    auto model_inputs = model->inputs();
    const auto find_input_by_tensor_name = [&model_inputs](const std::string& name) {
        return std::find_if(std::begin(model_inputs),
                            std::end(model_inputs),
                            [&name](const ov::OutputVector::value_type& input) {
                                return input.get_names().count(name) > 0;
                            });
    };

    for (auto& tensor_names : m_additional_tensor_names) {
        auto it = find_input_by_tensor_name(tensor_names.first);
        // add names only to the tensors which still exist in the converted model
        // multiple graph cuts might have removed some parts of the model which initially required additional names
        if (it != model_inputs.end()) {
            it->add_names(tensor_names.second);
        }
    }
}

void InputModel::reshape_model_inputs(std::shared_ptr<Model>& model) {
    FRONT_END_GENERAL_CHECK(model, __FUNCTION__, " expects a pointer to model.");

    const auto& inputs = model->inputs();
    const auto is_input_name = [&inputs](const std::string& name) {
        return std::find_if(std::begin(inputs), std::end(inputs), [&name](const ov::OutputVector::value_type& input) {
                   return input.get_names().count(name) > 0;
               }) != std::end(inputs);
    };

    // assure that names actually refer to model's inputs
    std::map<std::string, ov::PartialShape> actual_inputs_to_reshape;
    for (const auto& in : m_inputs_to_reshape)
        if (is_input_name(in.first)) {
            actual_inputs_to_reshape.insert(in);
        }

    if (!actual_inputs_to_reshape.empty()) {
        model->reshape(actual_inputs_to_reshape);
    }
}

namespace ov::frontend::onnx::unify {

class InputModel::InputModelONNXImpl {
public:
    InputModelONNXImpl(const GraphIterator::Ptr& graph_iterator,
                       const ov::frontend::InputModel& input_model,
                       const std::shared_ptr<TelemetryExtension>& telemetry,
                       const bool enable_mmap,
                       const bool reuse_const_data);

    InputModelONNXImpl(const GraphIterator::Ptr& graph_iterator,
                       const ov::frontend::InputModel& input_model,
                       unify::InputModel::Ptr parent_model);

    // The caller supplies an iterator already positioned at its first decoder. Rewind only
    // after this InputModel has consumed it in an earlier walk.
    GraphIterator::Ptr get_graph_iterator_for_walk() {
        if (m_iterator_walked) {
            m_graph_iterator->reset();
        }
        m_iterator_walked = true;
        return m_graph_iterator;
    }

    bool is_loaded() const {
        return m_loaded;
    }

    // Whether constant data may be wrapped zero-copy (vs. deep-copied). The single-pass converter
    // needs this because it materializes Constants directly, bypassing the Place graph that would
    // otherwise carry the flag.
    bool is_const_data_reusable() const {
        return m_reuse_const_data;
    }

    std::vector<ov::frontend::Place::Ptr> get_inputs() const;
    std::vector<ov::frontend::Place::Ptr> get_outputs() const;
    ov::frontend::Place::Ptr get_place_by_tensor_name(const std::string& tensorName) const;
    ov::frontend::Place::Ptr get_place_by_operation_name(const std::string& operation_name) const;

    /////  Searching for places  /////
    std::vector<std::shared_ptr<OpPlace>>& get_op_places() {
        ensure_loaded();
        return m_op_places;
    }
    std::map<std::string, std::shared_ptr<TensorONNXPlace>>& get_tensor_places() {
        ensure_loaded();
        return m_tensor_places;
    }

    ///// Naming and annotation  /////
    void set_name_for_tensor(const Place::Ptr& tensor, const std::string& new_name);
    void add_name_for_tensor(const Place::Ptr& tensor, const std::string& new_name);
    void set_name_for_operation(const Place::Ptr& operation, const std::string& new_name);
    void free_name_for_operation(const std::string& name);
    void set_name_for_dimension(const Place::Ptr& place, size_t shape_dim_index, const std::string& dim_name);
    bool has_edited_names() const {
        return m_names_edited;
    }

    ///// Setting / getting tensor properties  /////
    void set_partial_shape(ov::frontend::Place::Ptr place, const ov::PartialShape& shape);
    ov::PartialShape get_partial_shape(ov::frontend::Place::Ptr place) const;
    void set_element_type(ov::frontend::Place::Ptr place, const ov::element::Type& type);
    ov::element::Type get_element_type(ov::frontend::Place::Ptr place) const;
    void set_tensor_value(ov::frontend::Place::Ptr place, const void* value);

    ///// Topology Editing  /////
    void override_all_outputs(const std::vector<ov::frontend::Place::Ptr>& outputs);
    void override_all_inputs(const std::vector<ov::frontend::Place::Ptr>& inputs);
    void extract_subgraph(const std::vector<ov::frontend::Place::Ptr>& inputs,
                          const std::vector<ov::frontend::Place::Ptr>& outputs);

    std::map<std::string, std::string> get_metadata() const {
        return m_loaded ? m_metadata : m_graph_iterator->get_metadata();
    }

    std::shared_ptr<TelemetryExtension> get_telemetry_extension() const {
        return m_telemetry;
    }

    bool is_enabled_mmap() const {
        return m_enable_mmap;
    }

    detail::MappedMemoryHandles get_mmap_cache() const {
        return m_mmap_cache;
    }

    detail::LocalStreamHandles get_stream_cache() const {
        return m_stream_cache;
    }

    std::filesystem::path get_model_dir() const {
        return m_model_dir;
    }

private:
    void load_model();
    void clean_up();
    // Builds the Place graph on first access when construction deferred it.
    void ensure_loaded() {
        if (!m_loaded) {
            load_model();
            m_loaded = true;
        }
    }

    bool m_loaded = false;
    bool m_iterator_walked = false;
    std::vector<std::shared_ptr<OpPlace>> m_op_places;
    std::map<std::string, std::shared_ptr<OpPlace>> m_op_places_map;
    // Keyed by the tensor names of the model; a renamed tensor keeps its key.
    std::map<std::string, std::shared_ptr<TensorONNXPlace>> m_tensor_places;
    std::map<std::string, std::shared_ptr<TensorPlace>> m_renamed_tensor_places;
    bool m_names_edited = false;
    std::vector<ov::frontend::Place::Ptr> m_inputs;
    std::vector<ov::frontend::Place::Ptr> m_outputs;

    std::shared_ptr<GraphIterator> m_graph_iterator;
    const ov::frontend::InputModel& m_input_model;
    std::vector<std::shared_ptr<ov::frontend::onnx::unify::InputModel>> m_subgraphs;
    std::map<std::string, std::string> m_metadata;
    std::shared_ptr<TelemetryExtension> m_telemetry;
    bool m_enable_mmap;
    bool m_reuse_const_data;

    // This is used for keeping MMAP cache handles
    detail::MappedMemoryHandles m_mmap_cache;
    // This is used for keeping external data read without MMAP
    detail::LocalStreamHandles m_stream_cache;
    std::filesystem::path m_model_dir;

    std::shared_ptr<TensorONNXPlace> register_tensor_place(const std::shared_ptr<TensorONNXPlace>& tensor_place);
    std::shared_ptr<TensorONNXPlace> find_tensor_place(const TensorMetaInfo& tensor_meta_info) const;
    std::shared_ptr<TensorONNXPlace> ensure_tensor_place(const TensorMetaInfo& tensor_meta_info);
    void connect_inputs(const std::shared_ptr<OpPlace>& op_place, const std::shared_ptr<DecoderBaseOperation>& decoder);
    void connect_outputs(const std::shared_ptr<OpPlace>& op_place,
                         const std::shared_ptr<DecoderBaseOperation>& decoder);
};

namespace {
std::shared_ptr<ov::frontend::onnx::TensorONNXPlace> decode_tensor_place(
    const ov::frontend::onnx::TensorMetaInfo& tensor_meta_info,
    const ov::frontend::InputModel& model,
    const bool reuse_const_data) {
    auto tensor_place =
        std::make_shared<ov::frontend::onnx::TensorONNXPlace>(model,
                                                              tensor_meta_info.m_partial_shape,
                                                              tensor_meta_info.m_element_type,
                                                              std::vector<std::string>{*tensor_meta_info.m_tensor_name},
                                                              tensor_meta_info.m_tensor_data,
                                                              tensor_meta_info.m_tensor_data_size,
                                                              tensor_meta_info.m_tensor_data_any,
                                                              tensor_meta_info.m_external_location,
                                                              tensor_meta_info.m_is_raw,
                                                              reuse_const_data);
    return tensor_place;
}

}  // namespace

void InputModel::InputModelONNXImpl::load_model() {
    // A previous walk may have stopped partway through after an exception.
    m_op_places.clear();
    m_op_places_map.clear();
    m_tensor_places.clear();
    m_renamed_tensor_places.clear();
    m_names_edited = false;
    m_inputs.clear();
    m_outputs.clear();
    m_metadata.clear();
    get_graph_iterator_for_walk();
    std::map<std::string, uint64_t> op_statistics;  // for telemetry

    // Track output indices separately from TensorPlace (handles duplicate output names correctly)
    std::vector<int64_t> output_indices;

    m_op_places.reserve(m_graph_iterator->size());
    for (; !m_graph_iterator->is_end(); m_graph_iterator->next()) {
        const auto& decoder = m_graph_iterator->get_decoder();

        if (auto tensor_decoder = std::dynamic_pointer_cast<DecoderBaseTensor>(decoder)) {
            auto tensor_place =
                decode_tensor_place(tensor_decoder->get_tensor_info(), m_input_model, m_reuse_const_data);
            const auto output_idx = tensor_decoder->get_output_idx();
            tensor_place->set_input_index(tensor_decoder->get_input_idx());
            tensor_place->set_output_index(output_idx);

            const bool has_data = tensor_place->get_data() != nullptr || tensor_place->get_data_location() != nullptr ||
                                  !tensor_place->get_data_any().empty();
            // Skip constants that are not graph outputs — they don't contribute to the model graph.
            if (has_data && output_idx < 0)
                continue;

            auto tensor_place_registered = register_tensor_place(tensor_place);
            if (!tensor_place_registered)
                continue;

            if (!has_data && tensor_place_registered->is_input())
                m_inputs.push_back(tensor_place_registered);
            if (output_idx >= 0) {
                m_outputs.push_back(tensor_place_registered);
                output_indices.push_back(output_idx);
            }
        } else {
            auto op_place = std::make_shared<OpPlace>(m_input_model, decoder);
            m_op_places.push_back(op_place);

            auto operation_decoder = std::dynamic_pointer_cast<DecoderBaseOperation>(decoder);
            FRONT_END_GENERAL_CHECK(operation_decoder, "Operation decoder is expected");

            if (m_telemetry) {
                std::string op_name =
                    operation_decoder->get_op_type() + "-" +
                    std::to_string(m_graph_iterator->get_opset_version(operation_decoder->get_domain()));
                op_statistics[op_name]++;
            }

            const auto& operation_name = operation_decoder->get_op_name();
            if (!operation_name.empty()) {
                // A name shared by several operations does not identify a place.
                const auto res = m_op_places_map.emplace(operation_name, op_place);
                if (!res.second) {
                    res.first->second = nullptr;
                }
            }

            connect_inputs(op_place, operation_decoder);
            connect_outputs(op_place, operation_decoder);
        }
    }

    auto sorting_places_by_idx = [](bool are_input_places) {
        return
            [are_input_places](const ov::frontend::Place::Ptr& lhs_place, const ov::frontend::Place::Ptr& rhs_place) {
                auto onnx_lhs_place = std::dynamic_pointer_cast<ov::frontend::onnx::TensorONNXPlace>(lhs_place);
                auto onnx_rhs_place = std::dynamic_pointer_cast<ov::frontend::onnx::TensorONNXPlace>(rhs_place);
                FRONT_END_GENERAL_CHECK(onnx_lhs_place != nullptr && onnx_rhs_place != nullptr,
                                        "ONNX Frontend works with TensorONNXPlaces only");
                size_t rhs_idx, lhs_idx;
                if (are_input_places) {
                    lhs_idx = onnx_lhs_place->get_input_index();
                    rhs_idx = onnx_rhs_place->get_input_index();
                } else {
                    lhs_idx = onnx_lhs_place->get_output_index();
                    rhs_idx = onnx_rhs_place->get_output_index();
                }
                return lhs_idx < rhs_idx;
            };
    };
    std::sort(m_inputs.begin(), m_inputs.end(), sorting_places_by_idx(true));

    // Sort outputs using the separately tracked indices (handles duplicate names correctly)
    if (!m_outputs.empty() && m_outputs.size() == output_indices.size()) {
        std::vector<std::pair<int64_t, ov::frontend::Place::Ptr>> indexed(m_outputs.size());
        for (size_t i = 0; i < m_outputs.size(); ++i) {
            indexed[i] = {output_indices[i], std::move(m_outputs[i])};
        }
        std::stable_sort(indexed.begin(), indexed.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (size_t i = 0; i < indexed.size(); ++i) {
            m_outputs[i] = std::move(indexed[i].second);
        }
    }

    if (m_telemetry) {
        for (const auto& op : op_statistics) {
            m_telemetry->send_event("op_count", "onnx_" + op.first, static_cast<int>(op.second));
        }
    }

    m_metadata = m_graph_iterator->get_metadata();
}

std::shared_ptr<TensorONNXPlace> InputModel::InputModelONNXImpl::register_tensor_place(
    const std::shared_ptr<TensorONNXPlace>& tensor_place) {
    if (!tensor_place) {
        return nullptr;
    }

    const auto& names = tensor_place->get_names();
    if (names.empty()) {
        return nullptr;
    }

    const auto& tensor_name = names.front();
    const auto it = m_tensor_places.emplace(tensor_name, tensor_place).first;
    return it->second;
}

std::shared_ptr<TensorONNXPlace> InputModel::InputModelONNXImpl::find_tensor_place(
    const TensorMetaInfo& tensor_meta_info) const {
    if (!tensor_meta_info.m_tensor_name || tensor_meta_info.m_tensor_name->empty()) {
        return nullptr;
    }

    const auto it = m_tensor_places.find(*tensor_meta_info.m_tensor_name);
    if (it == m_tensor_places.end()) {
        return nullptr;
    }
    return it->second;
}

std::shared_ptr<TensorONNXPlace> InputModel::InputModelONNXImpl::ensure_tensor_place(
    const TensorMetaInfo& tensor_meta_info) {
    if (auto existing = find_tensor_place(tensor_meta_info)) {
        return existing;
    }
    return register_tensor_place(decode_tensor_place(tensor_meta_info, m_input_model, m_reuse_const_data));
}

void InputModel::InputModelONNXImpl::connect_inputs(const std::shared_ptr<OpPlace>& op_place,
                                                    const std::shared_ptr<DecoderBaseOperation>& decoder) {
    const auto input_count = decoder->get_input_size();
    for (size_t i = 0; i < input_count; ++i) {
        auto tensor_place = ensure_tensor_place(decoder->get_input_tensor_info(i));
        if (!tensor_place) {
            continue;
        }

        auto in_port = std::make_shared<InPortPlace>(m_input_model);
        tensor_place->add_consuming_port(in_port);
        in_port->set_source_tensor(tensor_place);
        in_port->set_op(op_place);

        op_place->add_in_port(in_port, static_cast<int>(i));
    }
}

void InputModel::InputModelONNXImpl::connect_outputs(const std::shared_ptr<OpPlace>& op_place,
                                                     const std::shared_ptr<DecoderBaseOperation>& decoder) {
    const auto output_count = decoder->get_output_size();
    for (size_t i = 0; i < output_count; ++i) {
        auto tensor_place = ensure_tensor_place(decoder->get_output_tensor_info(i));
        if (!tensor_place) {
            continue;
        }

        auto out_port = std::make_shared<OutPortPlace>(m_input_model);
        tensor_place->add_producing_port(out_port);
        out_port->set_target_tensor(tensor_place);
        out_port->set_op(op_place);
        op_place->add_out_port(out_port, static_cast<int>(i));
    }
}

InputModel::InputModelONNXImpl::InputModelONNXImpl(const GraphIterator::Ptr& graph_iterator,
                                                   const ov::frontend::InputModel& input_model,
                                                   const std::shared_ptr<TelemetryExtension>& telemetry,
                                                   const bool enable_mmap,
                                                   const bool reuse_const_data)
    : m_graph_iterator(graph_iterator),
      m_input_model(input_model),
      m_telemetry(telemetry),
      m_enable_mmap(enable_mmap),
      m_reuse_const_data(reuse_const_data) {
    FRONT_END_GENERAL_CHECK(m_graph_iterator, "Null pointer specified for GraphIterator");
    if (const auto graph_iterator = std::dynamic_pointer_cast<GraphIterator>(m_graph_iterator)) {
        m_model_dir = graph_iterator->get_model_dir();
    }
    if (m_enable_mmap) {
        m_mmap_cache = std::make_shared<std::map<std::filesystem::path, std::shared_ptr<ov::MappedMemory>>>();
        m_stream_cache = nullptr;
    } else {
        m_mmap_cache = nullptr;
        m_stream_cache = std::make_shared<std::map<std::filesystem::path, std::shared_ptr<std::ifstream>>>();
    }
    // The single-pass converter translates straight from the GraphIterator decoders and never reads
    // the Place graph, so building it at construction is pure overhead. The Place graph is always
    // deferred; any Place-graph accessor (editor API, decode, fallback convert) lazily builds it.
}

InputModel::InputModelONNXImpl::InputModelONNXImpl(const GraphIterator::Ptr& graph_iterator,
                                                   const ov::frontend::InputModel& input_model,
                                                   unify::InputModel::Ptr parent_model)
    : m_graph_iterator(graph_iterator),
      m_input_model(input_model),
      m_telemetry(parent_model->get_telemetry_extension()),
      m_enable_mmap(parent_model->is_enabled_mmap()),
      m_reuse_const_data(false),
      m_mmap_cache(parent_model->_impl->m_mmap_cache),
      m_stream_cache(parent_model->_impl->m_stream_cache) {
    FRONT_END_GENERAL_CHECK(m_graph_iterator, "Null pointer specified for GraphIterator");
    if (const auto graph_iterator = std::dynamic_pointer_cast<GraphIterator>(m_graph_iterator)) {
        m_model_dir = graph_iterator->get_model_dir();
    } else {
        m_model_dir = parent_model->_impl->m_model_dir;
    }
    load_model();
    m_loaded = true;
}

std::vector<ov::frontend::Place::Ptr> InputModel::InputModelONNXImpl::get_inputs() const {
    const_cast<InputModelONNXImpl*>(this)->ensure_loaded();
    return m_inputs;
}

std::vector<ov::frontend::Place::Ptr> InputModel::InputModelONNXImpl::get_outputs() const {
    const_cast<InputModelONNXImpl*>(this)->ensure_loaded();
    return m_outputs;
}

std::shared_ptr<TensorPlace> castToTensorPlace(const ov::frontend::Place::Ptr& place) {
    if (auto var_place = std::dynamic_pointer_cast<TensorPlace>(place)) {
        return var_place;
    }
    FRONT_END_GENERAL_CHECK(false, "Cannot cast this Place to TensorPlace.");
}

ov::frontend::Place::Ptr InputModel::InputModelONNXImpl::get_place_by_tensor_name(const std::string& tensorName) const {
    const_cast<InputModelONNXImpl*>(this)->ensure_loaded();
    const auto it = m_tensor_places.find(tensorName);
    if (it != m_tensor_places.end()) {
        const auto names = it->second->get_names();
        if (!names.empty() && names.front() == tensorName) {
            return it->second;
        }
    }
    const auto renamed_it = m_renamed_tensor_places.find(tensorName);
    return renamed_it != m_renamed_tensor_places.end() ? renamed_it->second : nullptr;
}

ov::frontend::Place::Ptr InputModel::InputModelONNXImpl::get_place_by_operation_name(
    const std::string& operation_name) const {
    const_cast<InputModelONNXImpl*>(this)->ensure_loaded();
    const auto it = m_op_places_map.find(operation_name);
    return it != m_op_places_map.end() ? it->second : nullptr;
}

// A port stands for the tensor it is connected to.
std::shared_ptr<TensorPlace> tensor_of(const ov::frontend::Place::Ptr& place) {
    FRONT_END_GENERAL_CHECK(place, "A pointer to place is expected.");
    if (const auto in_port = std::dynamic_pointer_cast<InPortPlace>(place)) {
        return castToTensorPlace(in_port->get_source_tensor());
    }
    if (const auto out_port = std::dynamic_pointer_cast<OutPortPlace>(place)) {
        return castToTensorPlace(out_port->get_target_tensor());
    }
    return castToTensorPlace(place);
}

std::shared_ptr<OpPlace> castToOpPlace(const ov::frontend::Place::Ptr& place) {
    if (auto var_place = std::dynamic_pointer_cast<OpPlace>(place)) {
        return var_place;
    }
    FRONT_END_GENERAL_CHECK(false, "Cannot cast this Place to TensorPlace.");
}

void InputModel::InputModelONNXImpl::set_partial_shape(ov::frontend::Place::Ptr place, const PartialShape& shape) {
    tensor_of(place)->set_partial_shape(shape);
}

ov::PartialShape InputModel::InputModelONNXImpl::get_partial_shape(ov::frontend::Place::Ptr place) const {
    return tensor_of(place)->get_partial_shape();
}

void InputModel::InputModelONNXImpl::set_element_type(ov::frontend::Place::Ptr place, const element::Type& type) {
    tensor_of(place)->set_element_type(type);
}

ov::element::Type InputModel::InputModelONNXImpl::get_element_type(ov::frontend::Place::Ptr place) const {
    return tensor_of(place)->get_element_type();
}

void InputModel::InputModelONNXImpl::set_tensor_value(ov::frontend::Place::Ptr place, const void* value) {
    FRONT_END_NOT_IMPLEMENTED(set_tensor_value);
}

void InputModel::InputModelONNXImpl::set_name_for_tensor(const Place::Ptr& tensor, const std::string& new_name) {
    const auto onnx_tensor = castToTensorPlace(tensor);
    OPENVINO_ASSERT(!new_name.empty(), "New name must not be empty.");
    auto names = onnx_tensor->get_names();
    if (!names.empty() && names.front() == new_name) {
        return;
    }
    OPENVINO_ASSERT(!get_place_by_tensor_name(new_name), "The name '", new_name, "' is already used by another tensor.");
    if (names.empty()) {
        names.push_back(new_name);
    } else {
        m_renamed_tensor_places.erase(names.front());
        names.front() = new_name;
    }
    onnx_tensor->set_names(names);
    m_renamed_tensor_places[new_name] = onnx_tensor;
    m_names_edited = true;
}

void InputModel::InputModelONNXImpl::add_name_for_tensor(const Place::Ptr& tensor, const std::string& new_name) {
    FRONT_END_GENERAL_CHECK(!new_name.empty(), "The additional tensor name cannot be empty.");
    const auto onnx_tensor = tensor_of(tensor);
    auto names = onnx_tensor->get_names();
    if (std::find(names.begin(), names.end(), new_name) == names.end()) {
        names.push_back(new_name);
        onnx_tensor->set_names(names);
        m_names_edited = true;
    }
}

void InputModel::InputModelONNXImpl::set_name_for_operation(const Place::Ptr& operation, const std::string& new_name) {
    const auto op = castToOpPlace(operation);
    const auto names = op->get_names();
    if (!names.empty()) {
        const auto it = m_op_places_map.find(names.front());
        if (it != m_op_places_map.end() && it->second == op) {
            m_op_places_map.erase(it);
        }
    }
    op->set_names({new_name});
    if (!new_name.empty()) {
        const auto res = m_op_places_map.emplace(new_name, op);
        if (!res.second && res.first->second != op) {
            res.first->second = nullptr;
        }
    }
    m_names_edited = true;
}

void InputModel::InputModelONNXImpl::free_name_for_operation(const std::string& name) {
    ensure_loaded();
    for (const auto& op : m_op_places) {
        const auto names = op->get_names();
        if (!names.empty() && names.front() == name) {
            op->set_names({std::string{}});
            m_names_edited = true;
        }
    }
    m_op_places_map.erase(name);
}

void InputModel::InputModelONNXImpl::set_name_for_dimension(const Place::Ptr& place,
                                                            size_t shape_dim_index,
                                                            const std::string& dim_name) {
    OPENVINO_ASSERT(!dim_name.empty(), "Dimension name must not be empty.");
    const auto tensor = tensor_of(place);
    const auto onnx_tensor = std::dynamic_pointer_cast<TensorONNXPlace>(tensor);
    const bool is_initializer = onnx_tensor && (onnx_tensor->get_data() != nullptr ||
                                                onnx_tensor->get_data_location() != nullptr ||
                                                !onnx_tensor->get_data_any().empty());
    OPENVINO_ASSERT(!is_initializer, "ONNX initializer shape dimension cannot be dynamic.");

    // The name is not kept: a named dimension of an ONNX model is a dynamic dimension of the converted model.
    const auto& shape = tensor->get_partial_shape();
    std::vector<Dimension> dims;
    if (shape.rank().is_static()) {
        dims.assign(shape.begin(), shape.end());
    }
    if (dims.size() <= shape_dim_index) {
        dims.resize(shape_dim_index + 1, Dimension::dynamic());
    }
    dims[shape_dim_index] = Dimension::dynamic();
    tensor->set_partial_shape(PartialShape(dims));
}

void InputModel::InputModelONNXImpl::override_all_inputs(const std::vector<ov::frontend::Place::Ptr>& inputs) {
    // Only support the case when new inputs are same as before
    bool is_same_as_existing_inputs = true;
    for (const auto& input : inputs) {
        if (!std::any_of(m_inputs.begin(), m_inputs.end(), [&input](const auto& existing_input) {
                return input->is_equal(existing_input);
            })) {
            is_same_as_existing_inputs = false;
            break;
        }
    }
    if (is_same_as_existing_inputs) {
        return;
    }
    FRONT_END_NOT_IMPLEMENTED(override_all_inputs);
}

void InputModel::InputModelONNXImpl::override_all_outputs(const std::vector<ov::frontend::Place::Ptr>& outputs) {
    // Only support reducing the number of outputs or changing their order.
    // Graph editing (e.g. promoting intermediate tensors to outputs) is not supported.
    FRONT_END_GENERAL_CHECK(!outputs.empty(), "override_all_outputs: at least one output place must be provided");
    std::vector<ov::frontend::Place::Ptr> new_outputs;
    new_outputs.reserve(outputs.size());
    for (const auto& output : outputs) {
        FRONT_END_GENERAL_CHECK(output, "override_all_outputs: null place provided");
        auto it = std::find_if(m_outputs.begin(), m_outputs.end(), [&output](const ov::frontend::Place::Ptr& existing) {
            return existing->is_equal(output);
        });
        if (it != m_outputs.end()) {
            new_outputs.push_back(*it);
            continue;
        }
        // The place is not an existing model output — model editing is not supported.
        const auto& names = output->get_names();
        FRONT_END_THROW("override_all_outputs: place '" + (names.empty() ? std::string("<unnamed>") : names[0]) +
                        "' is not an existing model output. "
                        "Only reducing or reordering existing model outputs is supported");
    }
    m_outputs = std::move(new_outputs);
}

void InputModel::InputModelONNXImpl::extract_subgraph(const std::vector<ov::frontend::Place::Ptr>& inputs,
                                                      const std::vector<ov::frontend::Place::Ptr>& outputs) {
    FRONT_END_NOT_IMPLEMENTED(extract_subgraph);
}

void InputModel::InputModelONNXImpl::clean_up() {}

InputModel::InputModel(const GraphIterator::Ptr& graph_iterator,
                       const bool enable_mmap,
                       const std::shared_ptr<TelemetryExtension>& telemetry,
                       const bool reuse_const_data)
    : _impl{std::make_shared<InputModelONNXImpl>(graph_iterator, *this, telemetry, enable_mmap, reuse_const_data)} {}

ov::frontend::onnx::GraphIterator::Ptr InputModel::get_graph_iterator_for_walk() {
    return _impl->get_graph_iterator_for_walk();
}

bool InputModel::is_loaded() const {
    return _impl->is_loaded();
}

bool InputModel::is_const_data_reusable() const {
    return _impl->is_const_data_reusable();
}

InputModel::InputModel(const GraphIterator::Ptr& graph_iterator,
                       ov::frontend::onnx::unify::InputModel::Ptr parent_model)
    : _impl{std::make_shared<InputModelONNXImpl>(graph_iterator, *this, parent_model)} {}

std::vector<std::shared_ptr<ov::frontend::onnx::OpPlace>> InputModel::get_op_places() const {
    return _impl->get_op_places();
}

std::map<std::string, std::shared_ptr<ov::frontend::onnx::TensorONNXPlace>>& InputModel::get_tensor_places() const {
    return _impl->get_tensor_places();
}

std::vector<ov::frontend::Place::Ptr> InputModel::get_inputs() const {
    return _impl->get_inputs();
}

std::vector<ov::frontend::Place::Ptr> InputModel::get_outputs() const {
    return _impl->get_outputs();
}

ov::frontend::Place::Ptr InputModel::get_place_by_tensor_name(const std::string& tensorName) const {
    return _impl->get_place_by_tensor_name(tensorName);
}

ov::frontend::Place::Ptr InputModel::get_place_by_input_index(size_t input_idx) const {
    FRONT_END_NOT_IMPLEMENTED(get_place_by_input_index);
}

ov::frontend::Place::Ptr InputModel::get_place_by_operation_name(const std::string& operation_name) const {
    return _impl->get_place_by_operation_name(operation_name);
}

ov::frontend::Place::Ptr InputModel::get_place_by_operation_name_and_input_port(const std::string& operation_name,
                                                                                int input_port_index) {
    const auto op = get_place_by_operation_name(operation_name);
    return op ? op->get_input_port(input_port_index) : nullptr;
}

ov::frontend::Place::Ptr InputModel::get_place_by_operation_name_and_output_port(const std::string& operation_name,
                                                                                 int output_port_index) {
    const auto op = get_place_by_operation_name(operation_name);
    return op ? op->get_output_port(output_port_index) : nullptr;
}

void InputModel::set_partial_shape(const Place::Ptr& place, const PartialShape& shape) {
    _impl->set_partial_shape(place, shape);
}

ov::PartialShape InputModel::get_partial_shape(const Place::Ptr& place) const {
    return _impl->get_partial_shape(place);
}

void InputModel::set_element_type(const Place::Ptr& place, const element::Type& type) {
    _impl->set_element_type(place, type);
}

ov::element::Type InputModel::get_element_type(const Place::Ptr& place) const {
    return _impl->get_element_type(place);
}

void InputModel::set_tensor_value(const Place::Ptr& place, const void* value) {
    _impl->set_tensor_value(place, value);
}

void InputModel::set_name_for_tensor(const Place::Ptr& tensor, const std::string& new_name) {
    _impl->set_name_for_tensor(tensor, new_name);
}

void InputModel::add_name_for_tensor(const Place::Ptr& tensor, const std::string& new_name) {
    _impl->add_name_for_tensor(tensor, new_name);
}

void InputModel::set_name_for_operation(const Place::Ptr& operation, const std::string& new_name) {
    _impl->set_name_for_operation(operation, new_name);
}

void InputModel::free_name_for_tensor(const std::string&) {
    FRONT_END_THROW("Method free_name_for_tensor is not applicable for ONNX model. ONNX tensor name is an identifier.");
}

void InputModel::free_name_for_operation(const std::string& name) {
    _impl->free_name_for_operation(name);
}

void InputModel::set_name_for_dimension(const Place::Ptr& place, size_t shape_dim_index, const std::string& dim_name) {
    _impl->set_name_for_dimension(place, shape_dim_index, dim_name);
}

bool InputModel::has_edited_names() const {
    return _impl->has_edited_names();
}

void InputModel::override_all_outputs(const std::vector<ov::frontend::Place::Ptr>& outputs) {
    _impl->override_all_outputs(outputs);
}

void InputModel::override_all_inputs(const std::vector<ov::frontend::Place::Ptr>& inputs) {
    _impl->override_all_inputs(inputs);
}

void InputModel::extract_subgraph(const std::vector<ov::frontend::Place::Ptr>& inputs,
                                  const std::vector<ov::frontend::Place::Ptr>& outputs) {
    _impl->extract_subgraph(inputs, outputs);
}

std::map<std::string, std::string> InputModel::get_metadata() const {
    return _impl->get_metadata();
}

std::shared_ptr<TelemetryExtension> InputModel::get_telemetry_extension() {
    return _impl->get_telemetry_extension();
}

bool InputModel::is_enabled_mmap() const {
    return _impl->is_enabled_mmap();
}

detail::MappedMemoryHandles InputModel::get_mmap_cache() const {
    return _impl->get_mmap_cache();
}

detail::LocalStreamHandles InputModel::get_stream_cache() const {
    return _impl->get_stream_cache();
}

std::filesystem::path InputModel::get_model_dir() const {
    return _impl->get_model_dir();
}

}  // namespace ov::frontend::onnx::unify
