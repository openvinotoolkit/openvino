// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "place.hpp"

#include "openvino/frontend/exception.hpp"
#include "openvino/frontend/node_context.hpp"

namespace ov::frontend::onnx {
bool Place::is_input() const {
    const auto& model_ins = m_input_model.get_inputs();

    const auto cmp = [this](const ov::frontend::Place::Ptr& p) {
        return p.get() == this;
    };
    return std::find_if(model_ins.begin(), model_ins.end(), cmp) != model_ins.end();
}

bool Place::is_output() const {
    const auto& model_outs = m_input_model.get_outputs();
    const auto cmp = [this](const ov::frontend::Place::Ptr& p) {
        return p.get() == this;
    };
    return std::find_if(model_outs.begin(), model_outs.end(), cmp) != model_outs.end();
}

OpPlace::OpPlace(const ov::frontend::InputModel& input_model, std::shared_ptr<DecoderBase> op_decoder)
    : Place(input_model, {op_decoder->get_op_name()}),
      m_op_decoder(op_decoder),
      m_back_edge_set(false) {}

void OpPlace::set_next_iteration_back_edge(const std::string& next_iteration_producer_name,
                                           size_t next_iteration_producer_output_port_idx) {
    m_next_iteration_producer_name = next_iteration_producer_name;
    m_next_iteration_producer_output_port_idx = next_iteration_producer_output_port_idx;
    m_back_edge_set = true;
}

void OpPlace::get_next_iteration_back_edge(std::string& next_iteration_producer_name,
                                           size_t& next_iteration_producer_output_port_idx) const {
    FRONT_END_GENERAL_CHECK(m_back_edge_set, "[ONNX Frontend] internal error: back edge for NextIteration is not set");
    next_iteration_producer_name = m_next_iteration_producer_name;
    next_iteration_producer_output_port_idx = m_next_iteration_producer_output_port_idx;
}

namespace {
std::string first_name(const ov::frontend::Place::Ptr& place) {
    const auto names = place->get_names();
    return names.empty() ? std::string{} : names.front();
}

template <typename Port>
void set_port(std::vector<std::shared_ptr<Port>>& ports, const std::shared_ptr<Port>& port, int idx) {
    FRONT_END_GENERAL_CHECK(idx >= 0, "Port index to be added is negative.");
    const auto port_index = static_cast<size_t>(idx);
    if (port_index >= ports.size()) {
        ports.resize(port_index + 1);
    }
    ports[port_index] = port;
}

template <typename Port>
std::shared_ptr<Port> port_by_index(const std::vector<std::shared_ptr<Port>>& ports, int idx) {
    return idx >= 0 && static_cast<size_t>(idx) < ports.size() ? ports[idx] : nullptr;
}

std::vector<std::shared_ptr<InPortPlace>> in_ports_by_name(const std::vector<std::shared_ptr<InPortPlace>>& ports,
                                                           const std::string& name) {
    std::vector<std::shared_ptr<InPortPlace>> found;
    for (const auto& port : ports) {
        if (port && first_name(port->get_source_tensor()) == name) {
            found.push_back(port);
        }
    }
    return found;
}
}  // namespace

const std::vector<std::shared_ptr<OutPortPlace>>& OpPlace::get_output_ports() const {
    return m_output_ports;
}

const std::vector<std::shared_ptr<InPortPlace>>& OpPlace::get_input_ports() const {
    return m_input_ports;
}

std::shared_ptr<DecoderBase> OpPlace::get_decoder() const {
    return m_op_decoder;
}

void OpPlace::add_out_port(const std::shared_ptr<OutPortPlace>& output, int idx) {
    set_port(m_output_ports, output, idx);
}

void OpPlace::add_in_port(const std::shared_ptr<InPortPlace>& input, int idx) {
    set_port(m_input_ports, input, idx);
}

ov::frontend::Place::Ptr OpPlace::get_input_port() const {
    return m_input_ports.size() == 1 ? m_input_ports[0] : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_input_port(int inputPortIndex) const {
    return port_by_index(m_input_ports, inputPortIndex);
}

ov::frontend::Place::Ptr OpPlace::get_input_port(const std::string& inputName) const {
    const auto ports = in_ports_by_name(m_input_ports, inputName);
    return ports.size() == 1 ? ports[0] : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_input_port(const std::string& inputName, int inputPortIndex) const {
    return port_by_index(in_ports_by_name(m_input_ports, inputName), inputPortIndex);
}

ov::frontend::Place::Ptr OpPlace::get_output_port() const {
    return m_output_ports.size() == 1 ? m_output_ports[0] : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_output_port(int outputPortIndex) const {
    return port_by_index(m_output_ports, outputPortIndex);
}

ov::frontend::Place::Ptr OpPlace::get_output_port(const std::string& outputName) const {
    std::shared_ptr<OutPortPlace> found;
    for (const auto& port : m_output_ports) {
        if (port && first_name(port->get_target_tensor()) == outputName) {
            if (found) {
                return nullptr;
            }
            found = port;
        }
    }
    return found;
}

std::vector<ov::frontend::Place::Ptr> OpPlace::get_consuming_ports() const {
    std::vector<ov::frontend::Place::Ptr> consuming_ports;
    for (const auto& out_port : m_output_ports) {
        if (!out_port) {
            continue;
        }
        const auto ports = out_port->get_consuming_ports();
        consuming_ports.insert(consuming_ports.end(), ports.begin(), ports.end());
    }
    return consuming_ports;
}

std::vector<ov::frontend::Place::Ptr> OpPlace::get_consuming_operations() const {
    std::vector<ov::frontend::Place::Ptr> consuming_ops;
    for (const auto& out_port : m_output_ports) {
        if (!out_port) {
            continue;
        }
        const auto ops = out_port->get_consuming_operations();
        consuming_ops.insert(consuming_ops.end(), ops.begin(), ops.end());
    }
    return consuming_ops;
}

std::vector<ov::frontend::Place::Ptr> OpPlace::get_consuming_operations(int outputPortIndex) const {
    const auto port = get_output_port(outputPortIndex);
    return port ? port->get_consuming_operations() : std::vector<ov::frontend::Place::Ptr>{};
}

std::vector<ov::frontend::Place::Ptr> OpPlace::get_consuming_operations(const std::string& outputName) const {
    const auto port = get_output_port(outputName);
    return port ? port->get_consuming_operations() : std::vector<ov::frontend::Place::Ptr>{};
}

ov::frontend::Place::Ptr OpPlace::get_source_tensor() const {
    const auto port = get_input_port();
    return port ? port->get_source_tensor() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_source_tensor(const std::string& inputName) const {
    const auto port = get_input_port(inputName);
    return port ? port->get_source_tensor() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_source_tensor(int inputPortIndex) const {
    const auto port = get_input_port(inputPortIndex);
    return port ? port->get_source_tensor() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_source_tensor(const std::string& inputName, int inputPortIndex) const {
    const auto port = get_input_port(inputName, inputPortIndex);
    return port ? port->get_source_tensor() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_target_tensor() const {
    const auto port = get_output_port();
    return port ? port->get_target_tensor() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_target_tensor(int outputPortIndex) const {
    const auto port = get_output_port(outputPortIndex);
    return port ? port->get_target_tensor() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_target_tensor(const std::string& outputName) const {
    const auto port = get_output_port(outputName);
    return port ? port->get_target_tensor() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_producing_operation() const {
    const auto port = get_input_port();
    return port ? port->get_producing_operation() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_producing_operation(int inputPortIndex) const {
    const auto port = get_input_port(inputPortIndex);
    return port ? port->get_producing_operation() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_producing_operation(const std::string& inputName) const {
    const auto port = get_input_port(inputName);
    return port ? port->get_producing_operation() : nullptr;
}

ov::frontend::Place::Ptr OpPlace::get_producing_operation(const std::string& inputName, int inputPortIndex) const {
    const auto port = get_input_port(inputName, inputPortIndex);
    return port ? port->get_producing_operation() : nullptr;
}

TensorPlace::TensorPlace(const ov::frontend::InputModel& input_model,
                         const ov::PartialShape& pshape,
                         ov::element::Type type,
                         const std::vector<std::string>& names)
    : Place(input_model, names),
      m_pshape(pshape),
      m_type(type) {
    m_operation_name = (names.size() > 0) ? names[0] : m_operation_name;
}

TensorPlace::TensorPlace(const ov::frontend::InputModel& input_model,
                         const ov::PartialShape& pshape,
                         ov::element::Type type,
                         const std::vector<std::string>& names,
                         const std::string& operation_name)
    : Place(input_model, names),
      m_pshape(pshape),
      m_type(type),
      m_operation_name(operation_name) {}

std::vector<ov::frontend::Place::Ptr> TensorPlace::get_consuming_ports() const {
    std::vector<ov::frontend::Place::Ptr> consuming_ports;
    for (const auto& consuming_port : m_consuming_ports) {
        if (const auto& locked = consuming_port.lock()) {
            consuming_ports.push_back(locked);
        } else {
            FRONT_END_THROW("Consuming Port has expired.");
        }
    }
    return consuming_ports;
}

ov::frontend::Place::Ptr TensorPlace::get_producing_port() const {
    FRONT_END_GENERAL_CHECK(!m_producing_ports.empty(),
                            "Tensor '",
                            get_names().empty() ? std::string{} : get_names().front(),
                            "' has no producing port: it is a model input or an initializer.");
    FRONT_END_GENERAL_CHECK(m_producing_ports.size() == 1, "Only one producing port is supported.");
    if (const auto& producing_port = m_producing_ports[0].lock()) {
        return producing_port;
    }
    FRONT_END_THROW("Producing Port has expired.");
}

void TensorPlace::add_producing_port(const std::shared_ptr<OutPortPlace>& out_port) {
    m_producing_ports.push_back(out_port);
}

void TensorPlace::add_consuming_port(const std::shared_ptr<InPortPlace>& in_port) {
    m_consuming_ports.push_back(in_port);
}

std::vector<ov::frontend::Place::Ptr> TensorPlace::get_consuming_operations() const {
    std::vector<ov::frontend::Place::Ptr> consuming_ops;
    for (const auto& consuming_port : m_consuming_ports) {
        if (auto port_ptr = consuming_port.lock()) {
            auto port_consuming_ops = port_ptr->get_consuming_operations();
            consuming_ops.insert(consuming_ops.end(), port_consuming_ops.begin(), port_consuming_ops.end());
        } else {
            FRONT_END_THROW("Port has expired.");
        }
    }
    return consuming_ops;
}

bool TensorPlace::is_equal_data(const ov::frontend::Place::Ptr& another) const {
    auto consuming_ports = get_consuming_ports();
    bool eq_to_consuming_port =
        std::any_of(consuming_ports.begin(), consuming_ports.end(), [&another](const Ptr& place) {
            return place->is_equal(another);
        });
    const bool eq_to_producing_port = m_producing_ports.size() == 1 && get_producing_port()->is_equal(another);
    return is_equal(another) || eq_to_producing_port || eq_to_consuming_port;
}

ov::frontend::Place::Ptr TensorPlace::get_producing_operation() const {
    return get_producing_port()->get_producing_operation();
}

std::shared_ptr<OpPlace> InPortPlace::get_op() {
    if (const auto& op = m_op.lock()) {
        return op;
    }
    FRONT_END_THROW("Operation has expired.");
}

void InPortPlace::set_source_tensor(const std::weak_ptr<TensorPlace>& source_tensor) {
    m_source_tensor = source_tensor;
}

std::vector<ov::frontend::Place::Ptr> InPortPlace::get_consuming_operations() const {
    if (const auto& consuming_op = m_op.lock()) {
        return {consuming_op};
    }
    FRONT_END_THROW("Operation has expired.");
}

ov::frontend::Place::Ptr InPortPlace::get_source_tensor() const {
    if (const auto& tensor = m_source_tensor.lock()) {
        return tensor;
    }
    FRONT_END_THROW("Source Tensor has expired.");
}

ov::frontend::Place::Ptr InPortPlace::get_producing_port() const {
    return get_source_tensor()->get_producing_port();
}

bool InPortPlace::is_equal_data(const ov::frontend::Place::Ptr& another) const {
    return get_source_tensor()->is_equal_data(another);
}

ov::frontend::Place::Ptr InPortPlace::get_producing_operation() const {
    return get_producing_port()->get_producing_operation();
}

std::vector<ov::frontend::Place::Ptr> OutPortPlace::get_consuming_operations() const {
    if (auto tensor_ptr = m_target_tensor.lock()) {
        return tensor_ptr->get_consuming_operations();
    }
    FRONT_END_THROW("Tensor has expired.");
}

void OutPortPlace::set_target_tensor(const std::weak_ptr<TensorPlace>& target_tensor) {
    m_target_tensor = target_tensor;
}

std::vector<ov::frontend::Place::Ptr> OutPortPlace::get_consuming_ports() const {
    if (auto tensor_ptr = m_target_tensor.lock()) {
        return tensor_ptr->get_consuming_ports();
    }
    FRONT_END_THROW("Tensor has expired.");
}

bool OutPortPlace::is_equal_data(const ov::frontend::Place::Ptr& another) const {
    return get_target_tensor()->is_equal_data(another);
}

ov::frontend::Place::Ptr OutPortPlace::get_target_tensor() const {
    if (const auto& target_tensor = m_target_tensor.lock()) {
        return target_tensor;
    }
    FRONT_END_THROW("Target Tensor has expired.");
}

ov::frontend::Place::Ptr OutPortPlace::get_producing_operation() const {
    if (auto op = m_op.lock()) {
        return op;
    }
    FRONT_END_THROW("Operation has expired.");
}

}  // namespace ov::frontend::onnx
