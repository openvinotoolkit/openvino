#include "tensor_alloc_modifiers.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <utility>

#include "compiled_model.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "util.hpp"

namespace ov {
namespace npuw {
namespace weights {
namespace {

void merge_tensor_params(std::optional<ov::AnyMap>& stored_params, ov::AnyMap new_params) {
    if (!stored_params) {
        stored_params = std::move(new_params);
        return;
    }

    const auto tensor_type = ov::intel_npu::tensor_type.name();
    if (new_params.count(tensor_type) == 0) {
        stored_params->erase(tensor_type);
    } else {
        new_params.erase(tensor_type);
    }

    for (const auto& param : new_params) {
        stored_params->insert_or_assign(param.first, param.second);
    }
}

}  // namespace

static bool wc_weights_requested() {
    static const bool enabled = [] {
        // OPENVINO_NPUW_WC_WEIGHTS=1 allocates NPU-only weights write-combined, i.e. not snooped by the NPU.
        // Default value or absent is write-combined enabled (1).
        const char* value = std::getenv("OPENVINO_NPUW_WC_WEIGHTS");
        if (value == nullptr) {
            return true;
        }
        std::string wc_value(value);
        std::transform(wc_value.begin(), wc_value.end(), wc_value.begin(), [](unsigned char ch) {
            return std::tolower(ch);
        });
        return wc_value.empty() || wc_value == "1" || wc_value == "true" || wc_value == "yes";
    }();
    return enabled;
}

void TensorAllocModifiers::collect_weights_read_requirements(const CompiledModel& compiled_model) {
    for (std::size_t idx = 0; idx < compiled_model.m_compiled_submodels.size(); ++idx) {
        const auto& desc = compiled_model.m_compiled_submodels[idx];
        if (!desc.compiled_model && !desc.replaced_by) {
            continue;
        }
        const auto& body = compiled_model.m_compiled_submodels.at(desc.replaced_by.value_or(idx));
        const auto& closure = desc.closure.get();
        for (std::size_t cidx = 0; cidx < closure.closure_uid.size(); ++cidx) {
            const auto uid = closure.closure_uid[cidx];
            if (uid == -1) {
                continue;
            }
            auto& tensor_modifier = by_uid[uid];
            const auto device = compiled_model.submodel_device(desc.replaced_by.value_or(idx));
            ov::AnyMap params;
            if (!body.compiled_model || desc.get_closure_param_id(cidx) >= body.compiled_model->inputs().size()) {
                tensor_modifier.gather_params(std::move(params), device);
                continue;
            }
            const auto type = body.compiled_model->inputs()[desc.get_closure_param_id(cidx)].get_element_type();
            tensor_modifier.add_input_type(type);
            if (!compiled_model.is_read_by_host_routing(idx, cidx) && ov::npuw::util::starts_with(device, "NPU")) {
                params.insert(ov::intel_npu::tensor_type(ov::intel_npu::TensorType::INPUT));
            }
            tensor_modifier.gather_params(std::move(params), device);
        }
    }
}

void TensorAllocModifier::add_input_type(const ov::element::Type& type) {
    m_input_types.insert(type);
}

bool TensorAllocModifier::accepts_input_type(const ov::element::Type& type) const {
    return m_input_types.size() == 1 && m_input_types.count(type) != 0;
}

void TensorAllocModifier::gather_params(ov::AnyMap params, const std::string& device) {
    if (!ov::npuw::util::starts_with(device, "NPU")) {
        return;
    }
    merge_tensor_params(m_params, std::move(params));
}

ov::AnyMap TensorAllocModifier::get_allowable_import_modifiers(const ov::element::Type& type,
                                                               const std::string& device) const {
    auto params = m_params.value_or(ov::AnyMap{});
    const auto tensor_type = ov::intel_npu::tensor_type.name();
    if (wc_weights_requested() && ov::npuw::util::starts_with(device, "NPU") && !type.is_dynamic() &&
        accepts_input_type(type)) {
        params.insert_or_assign(tensor_type, ov::intel_npu::TensorType::INPUT);
    } else {
        params.erase(tensor_type);
    }
    return params;
}

const TensorAllocModifier::InputTypes& TensorAllocModifier::input_types() const {
    return m_input_types;
}

ov::AnyMap TensorAllocModifier::get_allocation_modifiers(const std::string& device) const {
    auto params = m_params.value_or(ov::AnyMap{});
    if (!wc_weights_requested() || !ov::npuw::util::starts_with(device, "NPU")) {
        params.erase(ov::intel_npu::tensor_type.name());
    }
    return params;
}

}  // namespace weights
}  // namespace npuw
}  // namespace ov