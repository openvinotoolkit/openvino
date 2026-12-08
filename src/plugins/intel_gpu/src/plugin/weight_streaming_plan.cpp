// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/weight_streaming_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <map>
#include <vector>

#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "weight_streaming.hpp"

namespace ov::intel_gpu {

namespace {

constexpr size_t min_gather_table_bytes = 64 * 1024 * 1024;

// Module that owns the constant: all consumers within a few hops that belong to a decoder layer agree on it.
// Empty if the constant is shared between modules or is not used by a decoder layer.
std::string owner_module(const ov::Node& constant) {
    std::vector<std::pair<const ov::Node*, int>> queue;
    for (const auto& target : constant.output(0).get_target_inputs()) {
        queue.emplace_back(target.get_node(), 1);
    }
    std::string owner;
    for (size_t i = 0; i < queue.size(); ++i) {
        const auto [node, depth] = queue[i];
        const auto key = cldnn::weight_streaming::module_key(node->get_friendly_name());
        if (!key.empty()) {
            if (!owner.empty() && owner != key) {
                return {};
            }
            owner = key;
            continue;
        }
        if (depth >= 4) {
            return {};
        }
        for (const auto& output : node->outputs()) {
            for (const auto& target : output.get_target_inputs()) {
                queue.emplace_back(target.get_node(), depth + 1);
            }
        }
    }
    return owner;
}

}  // namespace

std::shared_ptr<WeightStreamingPlan> WeightStreamingPlan::create(const ov::Model& model, const ExecutionConfig& config, cldnn::engine& engine) {
    const bool streaming = cldnn::weight_streaming::requested(config);
    const auto& match = config.get_weights_streaming_host_model_match();
    if (!streaming && !config.get_weights_streaming_host_gather() && match.empty()) {
        return nullptr;
    }

    std::shared_ptr<WeightStreamingPlan> plan(new WeightStreamingPlan());
    plan->m_host_gather = config.get_weights_streaming_host_gather();
    if (!match.empty()) {
        for (const auto& node : model.get_ordered_ops()) {
            if (ov::is_type<ov::op::v0::Constant>(node) && node->get_friendly_name().find(match) != std::string::npos) {
                plan->m_host_model = true;
                break;
            }
        }
    }
    if (!streaming) {
        return plan;
    }

    OPENVINO_ASSERT(cldnn::weight_streaming::is_supported(engine, config),
                    "[GPU] ",
                    ov::intel_gpu::weights_streaming_budget.name(),
                    " requires a GPU with the OpenCL runtime and USM device memory");
    plan->m_force_device_constants = engine.get_device_info().dev_type != cldnn::device_type::discrete_gpu;

    // Constants that go to host memory anyway do not count against the budget.
    std::map<std::string, size_t> module_bytes;
    std::vector<std::string> module_order;
    size_t total = 0;
    for (const auto& node : model.get_ordered_ops()) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (!constant || plan->keep_on_host(*constant)) {
            continue;
        }
        total += constant->get_byte_size();
        const auto key = owner_module(*constant);
        if (key.empty()) {
            continue;
        }
        if (module_bytes.find(key) == module_bytes.end()) {
            module_order.push_back(key);
        }
        module_bytes[key] += constant->get_byte_size();
    }
    std::vector<cldnn::weight_streaming::candidate> eligible;
    for (const auto& key : module_order) {
        if (module_bytes[key] >= cldnn::weight_streaming::min_unit_bytes) {
            eligible.push_back({key, module_bytes[key]});
        }
    }
    const bool verbose = config.get_weights_streaming_verbose();
    const uint64_t budget = cldnn::weight_streaming::resolve_budget(config, eligible, total);
    if (total <= budget || eligible.empty()) {
        if (verbose) {
            std::cerr << "[GPU] weight streaming plan: model=" << model.get_friendly_name() << " constants=" << total << " budget=" << budget
                      << " streamed_units=0" << std::endl;
        }
        // Models without decoder layers (embedding, vision) share the property in a pipeline; the budget does not apply to them.
        if (total > budget) {
            // OPENVINO_WARN is compiled out in release builds, and this must not go unnoticed.
            std::cerr << "[GPU] Warning: " << ov::intel_gpu::weights_streaming_budget.name() << " of " << budget << " bytes is not applied to model "
                      << model.get_friendly_name() << ": its " << total
                      << " bytes of constants have no streamable module (decoder layer constants named \"<...>.layers|h|blocks.<N>.<module>\""
                      << " of at least " << cldnn::weight_streaming::min_unit_bytes << " bytes)" << std::endl;
        }
        return plan;
    }

    // The slot is as large as the largest streamed module, so the smallest modules are tried first.
    const auto best = cldnn::weight_streaming::select_modules(eligible, total, budget);
    plan->m_streamed_modules = best.modules;
    OPENVINO_ASSERT(!plan->m_streamed_modules.empty(),
                    "[GPU] ",
                    ov::intel_gpu::weights_streaming_budget.name(),
                    " of ",
                    budget,
                    " bytes is too small for model ",
                    model.get_friendly_name(),
                    ", even streaming all ",
                    eligible.size(),
                    " modules needs a budget of at least ",
                    best.min_budget,
                    " bytes");
    if (verbose) {
        std::cerr << "[GPU] weight streaming plan: model=" << model.get_friendly_name() << " constants=" << total << " budget=" << budget
                  << " streamed_units=" << plan->m_streamed_modules.size() << " streamed_bytes=" << best.streamed_bytes << " slot_bytes=" << best.slot_bytes
                  << " estimated_device_bytes=" << best.device_bytes << std::endl;
    }
    return plan;
}

bool WeightStreamingPlan::streamed_module_constant(const ov::op::v0::Constant& constant) const {
    if (m_streamed_modules.empty() || host_resident(constant)) {
        return false;
    }
    const auto key = owner_module(constant);
    return !key.empty() && m_streamed_modules.count(key) != 0;
}

bool WeightStreamingPlan::keep_on_host(const ov::op::v0::Constant& constant) const {
    return host_resident(constant) || streamed_module_constant(constant);
}

bool WeightStreamingPlan::host_resident(const ov::op::v0::Constant& constant) const {
    const size_t bytes = constant.get_byte_size();
    if (m_host_model && bytes >= cldnn::weight_streaming::min_host_model_constant_bytes) {
        return true;
    }
    if (m_host_gather && bytes >= min_gather_table_bytes) {
        // Only the rows selected by the indices are read, so the GPU can take them from host memory directly.
        const auto targets = constant.output(0).get_target_inputs();
        if (!targets.empty() && std::all_of(targets.begin(), targets.end(), [](const ov::Input<ov::Node>& target) {
                const auto* node = target.get_node();
                return target.get_index() == 0 && (ov::is_type<ov::op::internal::GatherCompressed>(node) || ov::is_type<ov::op::util::GatherBase>(node));
            })) {
            return true;
        }
    }
    return false;
}

}  // namespace ov::intel_gpu
