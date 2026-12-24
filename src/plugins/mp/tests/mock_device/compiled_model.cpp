// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "compiled_model.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

#include "backend.hpp"
#include "executable.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/collective_all_reduce.hpp"
#include "openvino/op/collective_gather.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/variable_context.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/ivariable_state.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "paged_attention.hpp"

namespace ov::test::mp_mock {
namespace {

constexpr const char* blob_magic = "MOCK_RANK_BLOB/1";
constexpr uint64_t max_section_size = uint64_t{1} << 32;

/// Properties a compilation accepts and does not use.
bool is_ignored(const std::string& name) {
    for (const auto* ignored : {ov::device::id.name(),
                                ov::cache_dir.name(),
                                ov::hint::performance_mode.name(),
                                ov::hint::num_requests.name(),
                                ov::loaded_from_cache.name(),
                                ov::hint::compiled_blob.name(),
                                ov::hint::model.name(),
                                ov::weights_path.name()}) {
        if (name == ignored)
            return true;
    }
    return false;
}

/// A copy of `model` with constants of its own: the caller may change its buffers after the compilation.
std::shared_ptr<ov::Model> copy_with_constants(const std::shared_ptr<const ov::Model>& model) {
    auto copy = model->clone();
    for (const auto& op : copy->get_ordered_ops()) {
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op)) {
            auto own = std::make_shared<ov::op::v0::Constant>(constant->get_element_type(),
                                                              constant->get_shape(),
                                                              constant->get_data_ptr());
            own->set_friendly_name(constant->get_friendly_name());
            // All of it, the attributes that are not copied by default included.
            own->get_rt_info() = constant->get_rt_info();
            ov::replace_node(constant, own);
        }
    }
    return copy;
}

bool has_collectives(const ov::Model& model) {
    const auto ops = model.get_ordered_ops();
    return std::any_of(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& op) {
        return ov::is_type<ov::op::util::MPCollectiveBase>(op);
    });
}

/// Turns the constants that the model's weights file holds as they are into inputs of `model`. Returns the inputs:
/// name, offset and size in the file, a line each.
std::string leave_out_weights(ov::Model& model) {
    std::ostringstream table;
    size_t index = 0;
    for (const auto& op : model.get_ordered_ops()) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op);
        if (!constant)
            continue;
        const auto& rt_info = constant->get_rt_info();
        const auto it = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
        if (it == rt_info.end())
            continue;
        const auto origin = it->second.as<ov::WeightlessCacheAttribute>();
        if (origin.original_dtype != constant->get_element_type() || origin.original_size != constant->get_byte_size())
            continue;
        auto placeholder = std::make_shared<ov::op::v0::Parameter>(constant->get_element_type(), constant->get_shape());
        const auto name = "mock_weights_" + std::to_string(index++);
        placeholder->set_friendly_name(name);
        ov::replace_node(constant, placeholder);
        model.add_parameters({placeholder});
        table << name << ' ' << origin.bin_offset << ' ' << origin.original_size << '\n';
    }
    return table.str();
}

/// Puts back the constants leave_out_weights() turned into inputs, read from ov::weights_path of `properties`.
void restore_weights(ov::Model& model, const std::string& table, const ov::AnyMap& properties) {
    if (table.empty())
        return;
    const auto path = properties.find(ov::weights_path.name());
    OPENVINO_ASSERT(path != properties.end(),
                    "[MOCK] the blob holds no weights; import it with ",
                    ov::weights_path.name());
    const auto file_name = path->second.as<std::string>();
    std::ifstream file(file_name, std::ios::binary | std::ios::ate);
    OPENVINO_ASSERT(file, "[MOCK] cannot open the weights ", file_name);
    const auto file_size = static_cast<uint64_t>(file.tellg());
    std::istringstream lines(table);
    for (std::string name; lines >> name;) {
        uint64_t offset = 0;
        uint64_t size = 0;
        lines >> offset >> size;
        std::shared_ptr<ov::op::v0::Parameter> parameter;
        for (const auto& input : model.get_parameters()) {
            if (input->get_friendly_name() == name)
                parameter = input;
        }
        const auto expected_size =
            parameter ? (ov::shape_size(parameter->get_shape()) * parameter->get_element_type().bitwidth() + 7) / 8 : 0;
        OPENVINO_ASSERT(parameter && size == expected_size && offset <= file_size && size <= file_size - offset,
                        "[MOCK] the blob refers to weights ",
                        name,
                        " that ",
                        file_name,
                        " does not hold");
        std::vector<char> bytes(size);
        file.seekg(static_cast<std::streamoff>(offset));
        file.read(bytes.data(), static_cast<std::streamsize>(size));
        OPENVINO_ASSERT(file, "[MOCK] cannot read the weights ", name, " from ", file_name);
        auto constant =
            std::make_shared<ov::op::v0::Constant>(parameter->get_element_type(), parameter->get_shape(), bytes.data());
        constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
            ov::WeightlessCacheAttribute(size, offset, constant->get_element_type());
        ov::replace_node(parameter, constant);
        model.remove_parameter(parameter);
    }
}

void write_section(std::ostream& stream, const std::string& bytes) {
    const uint64_t size = bytes.size();
    stream.write(reinterpret_cast<const char*>(&size), sizeof(size));
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string read_section(std::istream& stream, uint64_t max_size = max_section_size) {
    uint64_t size = 0;
    stream.read(reinterpret_cast<char*>(&size), sizeof(size));
    OPENVINO_ASSERT(stream.gcount() == sizeof(size) && size <= max_size,
                    "[MOCK] the blob is not a mock compiled model");
    std::string bytes(size, '\0');
    stream.read(bytes.data(), static_cast<std::streamsize>(size));
    OPENVINO_ASSERT(static_cast<uint64_t>(stream.gcount()) == size, "[MOCK] the blob is truncated");
    return bytes;
}

void allocate(ov::SoPtr<ov::ITensor>& tensor, const ov::Output<const ov::Node>& port) {
    const auto& partial_shape = port.get_partial_shape();
    const auto shape = partial_shape.is_static()          ? partial_shape.to_shape()
                       : partial_shape.rank().is_static() ? partial_shape.get_min_shape()
                                                          : ov::Shape{0};
    if (!tensor || tensor->get_element_type() != port.get_element_type()) {
        tensor = ov::make_tensor(port.get_element_type(), shape);
    } else {
        tensor->set_shape(shape);
    }
}

class VariableState : public ov::IVariableState {
public:
    VariableState(const ov::op::util::VariableInfo& info, std::shared_ptr<ov::op::util::VariableValue> value)
        : ov::IVariableState(info.variable_id),
          m_info(info),
          m_value(std::move(value)) {
        m_state = ov::get_tensor_impl(m_value->get_state());
    }

    void set_state(const ov::SoPtr<ov::ITensor>& state) override {
        OPENVINO_ASSERT(
            m_info.data_shape.compatible(state->get_shape()) && m_info.data_type.compatible(state->get_element_type()),
            "[MOCK] state ",
            get_name(),
            " of ",
            m_info.data_type,
            m_info.data_shape,
            " cannot be set to ",
            state->get_element_type(),
            state->get_shape());
        // A device tensor copies itself out; a host one may be strided.
        state->copy_to(m_state._ptr);
        m_value->set_reset(false);
    }

    void reset() override {
        if (m_state->get_byte_size() != 0)
            std::memset(m_state->data_rw(), 0, m_state->get_byte_size());
        m_value->set_reset(true);
    }

private:
    ov::op::util::VariableInfo m_info;
    std::shared_ptr<ov::op::util::VariableValue> m_value;
};

void collect_variables(const std::shared_ptr<ov::Model>& model,
                       ov::op::util::VariableContext& context,
                       std::vector<ov::SoPtr<ov::IVariableState>>& states) {
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto subgraphs = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
            for (const auto& body : subgraphs->get_functions())
                collect_variables(body, context, states);
        }
    }
    for (const auto& variable : model->get_variables()) {
        if (context.get_variable_value(variable))
            continue;
        const auto& info = variable->get_info();
        const auto shape = info.data_shape.is_dynamic() ? ov::Shape{0} : info.data_shape.to_shape();
        auto value = std::make_shared<ov::op::util::VariableValue>(ov::Tensor(info.data_type, shape));
        context.set_variable_value(variable, value);
        states.emplace_back(std::make_shared<VariableState>(info, value), nullptr);
    }
}

}  // namespace

void Config::set(const ov::AnyMap& properties) {
    for (const auto& [name, value] : properties) {
        if (name == ov::num_streams.name()) {
            // AUTO and NUMA: one stream.
            const auto streams = value.as<ov::streams::Num>().num;
            num_streams = streams > 0 ? static_cast<uint32_t>(streams) : 1;
        } else if (name == ov::mp::internal::channel_base.name()) {
            channel_base = value.as<uint32_t>();
        } else if (name == ov::hint::inference_precision.name()) {
            inference_precision = value.as<ov::element::Type>();
        } else if (name == ov::hint::kv_cache_precision.name()) {
            kv_cache_precision = value.as<ov::element::Type>();
            OPENVINO_ASSERT(kv_cache_precision == ov::element::f32 || kv_cache_precision == ov::element::f16 ||
                                kv_cache_precision == ov::element::bf16,
                            "[MOCK] a KV cache of ",
                            kv_cache_precision,
                            " is not supported");
        } else if (name == ov::hint::execution_mode.name()) {
            execution_mode = value.as<ov::hint::ExecutionMode>();
        } else if (name == ov::enable_profiling.name()) {
            enable_profiling = value.as<bool>();
        } else if (name == ov::cache_mode.name()) {
            cache_mode = value.as<ov::CacheMode>();
        } else {
            OPENVINO_ASSERT(is_ignored(name), "[MOCK] unsupported property ", name);
        }
    }
}

ov::AnyMap Config::get() const {
    return {{ov::num_streams.name(), ov::streams::Num(static_cast<int32_t>(num_streams))},
            {ov::mp::internal::channel_base.name(), channel_base},
            {ov::hint::inference_precision.name(), inference_precision},
            {ov::hint::kv_cache_precision.name(), kv_cache_precision},
            {ov::hint::execution_mode.name(), execution_mode},
            {ov::cache_mode.name(), cache_mode}};
}

std::shared_ptr<ov::Model> prepare_model(const std::shared_ptr<const ov::Model>& model, const Config& config) {
    auto prepared = copy_with_constants(model);
    settle_caches(*prepared, config.kv_cache_precision);
    return prepared;
}

CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             const ov::SoPtr<ov::IRemoteContext>& context,
                             const Config& config)
    : ov::ICompiledModel(model, plugin, context),
      m_model(model),
      m_context(std::dynamic_pointer_cast<Context>(context._ptr)),
      m_config(config) {
    OPENVINO_ASSERT(m_context, "[MOCK] the context is not a context of a mock device");
    OPENVINO_ASSERT(m_config.num_streams == 1, "[MOCK] the mock runs one stream, not ", m_config.num_streams);
    const auto& communicator = m_context->communicator();
    if (communicator) {
        OPENVINO_ASSERT(m_config.channel_base + m_config.num_streams <= communicator->channels(),
                        "[MOCK] the model runs on channel ",
                        m_config.channel_base,
                        ", the MP context has ",
                        communicator->channels(),
                        " channel(s)");
        m_group = communicator->bind(*m_model, m_config.channel_base);
    } else {
        OPENVINO_ASSERT(!has_collectives(*m_model), "[MOCK] a model with collectives needs an MP context");
    }
    if (m_group)
        m_rendezvous = std::make_shared<Rendezvous>(m_group, m_config.channel_base);
    m_executed = m_model->clone();
    bind_paged_attention(*m_executed);
}

void CompiledModel::export_model(std::ostream& stream) const {
    auto exported = m_model;
    std::string weightless;
    if (m_config.cache_mode == ov::CacheMode::OPTIMIZE_SIZE) {
        exported = m_model->clone();
        weightless = leave_out_weights(*exported);
    }
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(exported);
    std::ostringstream settings;
    for (const auto& [name, value] : m_config.get())
        settings << name << '\n' << value.as<std::string>() << '\n';
    write_section(stream, blob_magic);
    write_section(stream, settings.str());
    write_section(stream, weightless);
    write_section(stream, xml.str());
    write_section(stream, bin.str());
}

std::shared_ptr<ov::Model> read_blob(std::istream& stream, const ov::AnyMap& properties, ov::AnyMap& config) {
    OPENVINO_ASSERT(read_section(stream, std::strlen(blob_magic)) == blob_magic,
                    "[MOCK] the blob is not a mock compiled model");
    std::istringstream settings(read_section(stream));
    for (std::string name, value; std::getline(settings, name) && std::getline(settings, value);)
        config[name] = value;
    const auto weightless = read_section(stream);
    const auto xml = read_section(stream);
    const auto bin = read_section(stream);
    ov::Tensor weights;
    if (!bin.empty()) {
        weights = ov::Tensor(ov::element::u8, ov::Shape{bin.size()});
        std::memcpy(weights.data(), bin.data(), bin.size());
    }
    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::CollectiveAllReduce>>());
    core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::CollectiveGather>>());
    core.add_extension(std::make_shared<ov::OpExtension<ov::op::PagedAttentionExtension>>());
    auto model = core.read_model(xml, weights);
    // Whatever the reader says, the weights read from the blob are not in the model's weights file.
    for (const auto& op : model->get_ordered_ops())
        op->get_rt_info().erase(ov::WeightlessCacheAttribute::get_type_info_static());
    restore_weights(*model, weightless, properties);
    return model;
}

std::shared_ptr<const ov::Model> CompiledModel::get_runtime_model() const {
    return m_model;
}

void CompiledModel::set_property(const ov::AnyMap&) {
    OPENVINO_THROW("[MOCK] the properties of a compiled model are read-only");
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    if (name == ov::supported_properties.name()) {
        return std::vector<ov::PropertyName>{
            ov::PropertyName{ov::supported_properties.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::model_name.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::optimal_number_of_infer_requests.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::execution_devices.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::num_streams.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::hint::inference_precision.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::hint::execution_mode.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::enable_profiling.name(), ov::PropertyMutability::RO}};
    }
    if (name == ov::model_name.name())
        return m_model->get_friendly_name();
    if (name == ov::optimal_number_of_infer_requests.name())
        return uint32_t{1};
    if (name == ov::execution_devices.name())
        return std::vector<std::string>{m_context->get_device_name()};
    if (name == ov::num_streams.name())
        return ov::streams::Num(static_cast<int32_t>(m_config.num_streams));
    if (name == ov::hint::inference_precision.name())
        return m_config.inference_precision;
    if (name == ov::hint::execution_mode.name())
        return m_config.execution_mode;
    if (name == ov::enable_profiling.name())
        return m_config.enable_profiling;
    if (name == ov::mp::internal::cache_groups.name())
        return cache_groups(*m_model);
    // What reached the MP context of the rank, for a test to check.
    if (const auto it = m_context->get_property().find(name); it != m_context->get_property().end())
        return it->second;
    OPENVINO_THROW("[MOCK] unsupported property ", name);
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    return std::make_shared<InferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}

void CompiledModel::abort_collectives(const std::string& reason) const {
    if (m_group)
        m_group->abort(m_context->get_device_name() + " failed: " + reason);
}

InferRequest::InferRequest(const std::shared_ptr<const CompiledModel>& model)
    : ov::ISyncInferRequest(model),
      m_model(model) {
    for (const auto& port : get_inputs()) {
        allocate_tensor(port, [port](ov::SoPtr<ov::ITensor>& tensor) {
            allocate(tensor, port);
        });
    }
    for (const auto& port : get_outputs()) {
        allocate_tensor(port, [port](ov::SoPtr<ov::ITensor>& tensor) {
            allocate(tensor, port);
        });
    }
    m_executable = ov::runtime::Backend::create()->compile(model->executed_model());
    ov::op::util::VariableContext variables;
    collect_variables(m_executable->get_model(), variables, m_states);
    m_evaluation_context.emplace("VariableContext", variables);
    if (model->rendezvous())
        m_evaluation_context.emplace(ov::op::util::CollectiveRendezvous::context_key, model->rendezvous());
}

void InferRequest::infer() {
    // Like an in-order queue of the device: one inference at a time, its collectives included.
    std::lock_guard<std::mutex> queue(m_model->device().queue());
    try {
        run();
    } catch (const std::exception& e) {
        m_model->abort_collectives(e.what());
        throw;
    }
}

void InferRequest::run() {
    convert_batched_tensors();
    std::vector<ov::Tensor> inputs;
    for (const auto& port : get_inputs()) {
        const auto tensor = get_tensor(port);
        if (const auto remote = std::dynamic_pointer_cast<RemoteTensor>(tensor._ptr)) {
            inputs.push_back(remote->view());
            continue;
        }
        OPENVINO_ASSERT(!std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor._ptr),
                        "[MOCK] the input ",
                        port,
                        " is a tensor of another device");
        if (tensor->is_continuous()) {
            inputs.push_back(ov::make_tensor(tensor));
        } else {
            ov::Tensor dense(tensor->get_element_type(), tensor->get_shape());
            tensor->copy_to(ov::get_tensor_impl(dense)._ptr);
            inputs.push_back(dense);
        }
    }

    // Static outputs are written in place, into a host or a device tensor.
    const auto& results = m_executable->get_model()->get_results();
    std::vector<ov::Tensor> outputs(get_outputs().size());
    std::vector<const void*> in_place(outputs.size(), nullptr);
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (results[i]->get_output_partial_shape(0).is_dynamic())
            continue;
        const auto tensor = get_tensor(get_outputs()[i]);
        if (const auto remote = std::dynamic_pointer_cast<RemoteTensor>(tensor._ptr)) {
            outputs[i] = remote->view();
        } else if (!std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor._ptr) && tensor->is_continuous()) {
            outputs[i] = ov::make_tensor(tensor);
        }
        if (outputs[i])
            in_place[i] = outputs[i].data();
    }

    OPENVINO_ASSERT(m_executable->call(outputs, inputs, m_evaluation_context, false),
                    "[MOCK] the inference was cancelled");

    for (size_t i = 0; i < outputs.size(); ++i) {
        if (in_place[i] && outputs[i].data() == in_place[i])
            continue;
        auto destination = ov::make_tensor(get_tensor(get_outputs()[i]));
        outputs[i].copy_to(destination);
    }
}

void InferRequest::check_tensors() const {
    try {
        ov::ISyncInferRequest::check_tensors();
    } catch (const std::exception& e) {
        m_model->abort_collectives(e.what());
        throw;
    }
}

std::vector<ov::SoPtr<ov::IVariableState>> InferRequest::query_state() const {
    return m_states;
}

std::vector<ov::ProfilingInfo> InferRequest::get_profiling_info() const {
    return {};
}

}  // namespace ov::test::mp_mock
