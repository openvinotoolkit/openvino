// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

///////////////////////////////////////////////////////////////////////////////////////////////////
#include "plugin.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <transformations/utils/utils.hpp>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "adaptive/ipf_signal_source.hpp"
#include "auto_compiled_model.hpp"
#include "auto_schedule.hpp"
#include "cumulative_compiled_model.hpp"
#include "cumulative_schedule.hpp"
#include "itt.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/runtime/auto/properties.hpp"
#include "openvino/runtime/compilation_context.hpp"
#include "openvino/runtime/device_id_parser.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/util/file_util.hpp"
#include "utils/device_telemetry.hpp"

namespace {
    const std::string get_model_precision(const std::shared_ptr<const ov::Model> &model) {
        bool is_int_model = ov::op::util::has_op_with_type<ov::op::v0::FakeQuantize>(model);
        if (is_int_model) {
            return "INT8";
        }
        for (auto & node : model->get_ordered_ops()) {
            if (ov::as_type_ptr<ov::op::v1::Convolution>(node) ||
                ov::as_type_ptr<ov::op::v1::GroupConvolution>(node) ||
                ov::as_type_ptr<ov::op::v1::GroupConvolutionBackpropData>(node) ||
                ov::as_type_ptr<ov::op::v1::ConvolutionBackpropData>(node)) {
                auto layer_type = node->input(1).get_element_type().get_type_name();
                if (layer_type == "f32")
                    return "FP32";
                if (layer_type == "f16")
                    return "FP16";
            }
        }
        return "FP32";
    }
    int map_priority_value(ov::hint::Priority priority) {
        switch (priority) {
            case ov::hint::Priority::HIGH:
                return 0;
            case ov::hint::Priority::MEDIUM:
                return 1;
            case ov::hint::Priority::LOW:
                return 2;
            default:
                return 1;
        }
    }
    template <typename T>
    T inter_section(const T& lhs, const T& rhs) {
        T result;
        const auto& min_set = (lhs.size() < rhs.size()) ? lhs : rhs;
        const auto& max_set = (lhs.size() >= rhs.size()) ? lhs : rhs;
        for (auto&& val : min_set) {
            if (max_set.find(val) != max_set.end()) {
                result.insert(val);
            }
        }
        return result;
    }
}  // namespace

namespace ov {
namespace auto_plugin {

std::shared_ptr<std::mutex> Plugin::m_mtx = std::make_shared<std::mutex>();
std::shared_ptr<std::map<unsigned int, std::list<std::string>>> Plugin::m_priority_map =
    std::make_shared<std::map<unsigned int, std::list<std::string>>>();
ov::SoPtr<ov::IRemoteContext> Plugin::create_context(const ov::AnyMap& remote_properties) const {
    OPENVINO_NOT_IMPLEMENTED;
}

ov::SoPtr<ov::IRemoteContext> Plugin::get_default_context(const ov::AnyMap& remote_properties) const {
    OPENVINO_NOT_IMPLEMENTED;
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& model,
                                                         const ov::AnyMap& properties) const {
    OPENVINO_NOT_IMPLEMENTED;
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& model,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    OPENVINO_NOT_IMPLEMENTED;
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& model,
                                                         const ov::AnyMap& properties) const {
    OPENVINO_NOT_IMPLEMENTED;
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& model,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    OPENVINO_NOT_IMPLEMENTED;
}

bool Plugin::is_meta_device(const std::string& priorities) const {
    std::vector<std::string> candidate_devices = m_plugin_config.parse_priorities_devices(priorities);
    for (const auto& device : candidate_devices) {
        if (device.find("AUTO") == 0 || device.find("MULTI") == 0) {
            return true;
        }
    }
    return false;
}

ov::AnyMap Plugin::get_device_config(const DeviceName& device_with_id, const ov::AnyMap& properties) const {
    auto device_config = get_core()->get_supported_property(device_with_id, properties);
    auto is_set_perfhint = properties.find(ov::hint::performance_mode.name()) != properties.end();
    auto is_set_device_properties = false;
    auto item = properties.find(ov::device::properties.name());
    if (item != properties.end()) {
        ov::AnyMap devicesProperties;
        std::stringstream strConfigs(item->second.as<std::string>());
        // Parse the device properties to common property into deviceConfigs.
        ov::util::Read<ov::AnyMap>{}(strConfigs, devicesProperties);
        auto it = devicesProperties.find(device_with_id);
        if (it != devicesProperties.end()) {
            is_set_device_properties = true;
        }
    }
    if (get_device_name() == "AUTO" && !is_set_perfhint && !is_set_device_properties) {
        // setting latency as the default performance mode if
        // 1. no hints setting for AUTO plugin
        // 2. no ov::device::properties(secondary properties) setting for target device
        device_config[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::LATENCY;
    } else if (get_device_name() == "MULTI") {
        auto is_set_numstreams = properties.find(ov::num_streams.name()) != properties.end();
        auto is_set_numthreads = properties.find(ov::inference_num_threads.name()) != properties.end();
        if (!is_set_perfhint && !is_set_numthreads && !is_set_device_properties && !is_set_numstreams) {
            // setting tput as the default performance mode if
            // 1. no hints setting for MULTI plugin
            // 2. no inference_num_threads setting for MULTI plugin
            // 3. no ov::device::properties(secondary properties) setting for target device
            // 4. no ov::num_streams setting for target device
            device_config[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::THROUGHPUT;
        }
    }
    // only in case of cumulative, update to tput for hardware device
    auto&& iter = device_config.find(ov::hint::performance_mode.name());
    if (iter != device_config.end() && iter->second.as<std::string>() == "CUMULATIVE_THROUGHPUT")
        iter->second = ov::hint::PerformanceMode::THROUGHPUT;
    // validate the device validity
    get_core()->get_property(device_with_id, ov::supported_properties, device_config);
    return device_config;
}

std::vector<DeviceInformation> Plugin::parse_meta_devices(const std::string& priorities,
                                                          const ov::AnyMap& properties) const {
    std::vector<DeviceInformation> meta_devices;

    // parsing the string and splitting to tokens
    std::vector<std::string> devices_with_requests = m_plugin_config.parse_priorities_devices(priorities);

    auto get_default_device_id = [this](std::string device_name) -> std::string {
        try {
            auto device_id = get_core()->get_property(device_name, ov::device::id);
            return device_id;
        } catch (ov::Exception&) {
            LOG_DEBUG_TAG("get default device id failed for %s", device_name.c_str());
            return "";
        }
    };
    auto check_priority_config = [&] (const std::string& pri_string) {
        if (pri_string.empty() || pri_string.find(",") == std::string::npos)
            return false;
        std::string::size_type pos = 0;
        std::string::size_type endpos = 0;
        while ((endpos = pri_string.find(",", pos)) != std::string::npos) {
            auto subStr = pri_string.substr(pos, endpos - pos);
            if (subStr.find("-") != 0)
                return true;
            pos = endpos + 1;
        }
        if (pri_string.substr(pos, pri_string.length() - pos).find("-") != 0 )
            return true;
        return false;
    };
    unsigned int device_priority = 0;
    auto prioritiesIter = properties.find(ov::device::priorities.name());
    // if AUTO:-***,-***...., also do not need to enable device priority
    bool enable_device_priority = (prioritiesIter != properties.end()) &&
                                check_priority_config(prioritiesIter->second.as<std::string>());

    for (auto && d : devices_with_requests) {
        auto opening_bracket = d.find_first_of('(');
        auto closing_bracket = d.find_first_of(')', opening_bracket);
        auto device_name = d.substr(0, opening_bracket);

        int num_requests = -1;
        if (closing_bracket != std::string::npos && opening_bracket < closing_bracket) {
            num_requests = std::stol(d.substr(opening_bracket + 1, closing_bracket - 1));

            if (num_requests <= 0) {
                OPENVINO_THROW("Priority value for", device_name, "must be > 0, while ", num_requests, "is passed");
            }
        }

        ov::DeviceIDParser parsed{device_name};
        std::string deviceid = parsed.get_device_id();
        std::vector<std::string> same_type_devices;

        if (deviceid.empty()) {
            // if AUTO:GPU case, replace GPU with GPU.0 and GPU.1
            std::vector<std::string> device_list_with_id = {};
            try {
                auto device_id_list = get_core()
                                          ->get_property(parsed.get_device_name(), ov::available_devices.name(), {})
                                          .as<std::vector<std::string>>();
                for (auto&& device_id : device_id_list) {
                    if (device_id.empty())
                        continue;
                    device_list_with_id.push_back(parsed.get_device_name() + "." + device_id);
                }
                if (device_id_list.empty()) {
                    device_id_list.push_back(parsed.get_device_name());
                }
            } catch (const ov::Exception&) {
                device_list_with_id.push_back(parsed.get_device_name());
                LOG_DEBUG_TAG("Failed to get available devices for ", parsed.get_device_name().c_str());
            }
            for (auto&& device : device_list_with_id) {
                if (device.find(device_name) != std::string::npos) {
                    same_type_devices.push_back(std::move(device));
                }
            }
        }
        // it's a virtual device like HETERO, TEMPLATE
        // or real device with ID like GPU.1
        if (same_type_devices.size() == 0) {
            same_type_devices.push_back(std::move(device_name));
        }

        for (auto&& device_name_with_id : same_type_devices) {
            ov::DeviceIDParser new_parsed{device_name_with_id};
            std::string default_device_id = "";
            std::string temp_device_id = "";
            if (new_parsed.get_device_id().empty()) {
                default_device_id = get_default_device_id(device_name_with_id);
                temp_device_id = default_device_id;
            } else {
                temp_device_id = new_parsed.get_device_id();
            }

            std::string full_device_name = "";
            std::string unique_name = "";
            if (new_parsed.get_device_name() == "GPU") {
                try {
                    full_device_name = get_core()->get_property(device_name_with_id, ov::device::full_name);
                } catch (ov::Exception&) {
                    LOG_DEBUG_TAG("get full device name failed for ", device_name_with_id.c_str());
                }
            }

            if (full_device_name.empty()) {
                unique_name = new_parsed.get_device_name() + "_" + temp_device_id;
            } else {
                unique_name = full_device_name + "_" + temp_device_id;
            }

            LOG_DEBUG_TAG("deviceNameWithID:%s, defaultDeviceID:%s, uniqueName:%s",
                    device_name_with_id.c_str(), default_device_id.c_str(), unique_name.c_str());
            // create meta device
            try {
                meta_devices.push_back({device_name_with_id,
                                        get_device_config(device_name_with_id, properties),
                                        num_requests,
                                        default_device_id,
                                        unique_name,
                                        device_priority});
            } catch (const ov::Exception&) {
                LOG_DEBUG_TAG("Failed to create meta device for deviceNameWithID:%s, defaultDeviceID:%s, uniqueName:%s",
                              device_name_with_id.c_str(),
                              default_device_id.c_str(),
                              unique_name.c_str());
            }
        }
        if (enable_device_priority) {
            device_priority++;
        }
    }

    return meta_devices;
}

ov::Any Plugin::get_property(const std::string& name, const ov::AnyMap& arguments) const {
    if (ov::supported_properties == name) {
        auto ret = m_plugin_config.supported_properties(get_device_name());
        return ret;
    } else if (name == ov::internal::supported_properties.name()) {
        return decltype(ov::internal::supported_properties)::value_type{};
    } else if (name == ov::device::full_name) {
        return decltype(ov::device::full_name)::value_type {get_device_name()};
    } else if (name == ov::device::capabilities.name()) {
        if (arguments.count(ov::device::priorities.name())) {
            // By default, all devices are assumed to support caching ability when Core checks caching ability for AUTO.
            return std::vector<std::string>{ov::device::capability::EXPORT_IMPORT};
        }
        std::string priorities = m_plugin_config.get_property(ov::device::priorities.name()).as<std::string>();
        std::vector<std::string> device_list = !priorities.empty()
                                                   ? m_plugin_config.parse_priorities_devices(priorities)
                                                   : get_core()->get_available_devices();

        std::vector<std::string> capabilities;
        for (const auto& device : device_list) {
            try {
                auto dev_capabilities = get_core()->get_property(device, ov::device::capabilities);
                capabilities.insert(capabilities.end(), dev_capabilities.begin(), dev_capabilities.end());
            } catch (const ov::Exception&) {
                LOG_DEBUG_TAG("Failed to get capabilities for device: ", device.c_str());
            }
        }
        std::sort(capabilities.begin(), capabilities.end());
        capabilities.resize(std::distance(capabilities.begin(), std::unique(capabilities.begin(), capabilities.end())));
        auto delItem = std::find(capabilities.begin(), capabilities.end(), ov::device::capability::EXPORT_IMPORT);
        if (delItem != capabilities.end()) {
            capabilities.erase(delItem);
        }
        return capabilities;
    }
    return m_plugin_config.get_property(name);
}

void Plugin::set_property(const ov::AnyMap& properties) {
    // with setConfig, only multi/auto supported internal configs can be accepted
    auto property_to_set = properties;
    m_plugin_config.set_property(property_to_set);
}

// ! [plugin:create_plugin_engine]
static const ov::Version version = {CI_BUILD_NUMBER, "openvino_auto_plugin"};
OV_DEFINE_PLUGIN_CREATE_FUNCTION(ov::auto_plugin::Plugin, version)
// ! [plugin:create_plugin_engine]

// This plugin does not participate in device-name dispatch; export the probe as a stub.
OV_DEFINE_PLUGIN_ENUMERATE_STUB()

Plugin::Plugin() {
    set_device_name("AUTO");
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                              const ov::AnyMap& properties,
                                                              const ov::SoPtr<ov::IRemoteContext>& context) const {
    OPENVINO_NOT_IMPLEMENTED;
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties) const {
    auto model_precision = get_model_precision(model);
    return compile_model_impl({}, model, properties, model_precision);
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::filesystem::path& model_path,
                                                          const ov::AnyMap& properties) const {
    return compile_model_impl(model_path, nullptr, properties);
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model_impl(const std::filesystem::path& model_path,
                                                               const std::shared_ptr<const ov::Model>& model,
                                                               const ov::AnyMap& properties,
                                                               const std::string& model_precision) const {
    OV_ITT_SCOPED_TASK(itt::domains::AutoPlugin, "Plugin::compile_model");
    OPENVINO_ASSERT(get_core() , "OpenVINO Core is missing!");
    if (model_path.empty() && model == nullptr)
        OPENVINO_THROW("OpenVino Model is empty!");
    bool work_mode_auto = get_device_name() == "AUTO";
    auto load_config = m_plugin_config;
    // if no perf hint from user with compiled model, or already been set with plugin
    // apply latency for AUTO, tput for MULTI
    auto iter_config = properties.find(ov::hint::performance_mode.name());
    bool is_hint_set = m_plugin_config.is_set_by_user(ov::hint::performance_mode) || iter_config != properties.end();
    if (!is_hint_set && work_mode_auto) {
        // NO user sets perfHint, then set perfhint to 'LATENCY' for AutoCompiledModel.
        load_config.set_property(ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    }
    // updateFromMap will check config valid
    load_config.set_user_property(properties);
    load_config.apply_user_properties();
    if (!work_mode_auto) {
        if (iter_config != properties.end() && iter_config->second.as<std::string>() != "THROUGHPUT") {
            LOG_WARNING_TAG("User set perf_hint:%s, but MULTI supports THROUGHPUT only",
                            iter_config->second.as<std::string>().c_str());
        }
        load_config.set_property(ov::hint::performance_mode(ov::hint::PerformanceMode::CUMULATIVE_THROUGHPUT));
    }
    auto full_property = load_config.get_full_properties();

    // Remove the performance hint as this is set by plugin logic, not from user
    if (!is_hint_set)
        full_property.erase(ov::hint::performance_mode.name());
    if (!load_config.is_set_by_user(ov::hint::execution_mode))
        full_property.erase(ov::hint::execution_mode.name());
    // collect the settings that are applicable to the devices we are loading the model to
    std::unordered_map<std::string, ov::Any> multi_model_config;
    std::vector<DeviceInformation> meta_devices;
    auto priorities = load_config.get_property(ov::device::priorities);
    if (priorities.empty() && !work_mode_auto)
        OPENVINO_THROW("KEY_MULTI_DEVICE_PRIORITIES key is not set for ", get_device_name());
    if (is_meta_device(priorities))
        OPENVINO_THROW("The meta device should not in the device candidate list: ", priorities);
    // check the configure and check if need to set PerfCounters configure to device
    // and set filter configure
    auto auto_s_context = std::make_shared<ScheduleContext>();
    ov::AnyMap filter_property;
    auto str_devices = get_device_list(full_property, model, model_path);
    // in case startup or runtime fallback is set caused by cache blob checking, we need to set the property
    if (full_property.count(ov::intel_auto::enable_startup_fallback.name())) {
        load_config.set_property(ov::intel_auto::enable_startup_fallback(
            full_property.at(ov::intel_auto::enable_startup_fallback.name()).as<bool>()));
    }
    if (full_property.count(ov::intel_auto::enable_runtime_fallback.name())) {
        load_config.set_property(ov::intel_auto::enable_runtime_fallback(
            full_property.at(ov::intel_auto::enable_runtime_fallback.name()).as<bool>()));
    }
    // fill in the context for auto
    if (load_config.get_property(ov::enable_profiling)) {
        filter_property.insert({ov::enable_profiling(true)});
        auto_s_context->m_need_perf_counters = true;
    }
    auto_s_context->m_model_priority = map_priority_value(load_config.get_property(ov::hint::model_priority));
    auto_s_context->m_batching_disabled = load_config.is_batching_disabled();
    // set performanceHint for AutoCompiledModel
    auto_s_context->m_performance_hint = load_config.get_property(ov::hint::performance_mode);
    // filter the device that supports filter configure
    meta_devices = parse_meta_devices(str_devices, full_property);
    auto support_devices_by_property = filter_device(meta_devices, filter_property);
    if (support_devices_by_property.empty()) {
        OPENVINO_THROW("There is no device support the current configure");
    }
    auto support_devices = support_devices_by_property;
    // reset the str_devices to support devices
    str_devices = "";
    bool is_cumulative =
        (auto_s_context->m_performance_hint == ov::hint::PerformanceMode::CUMULATIVE_THROUGHPUT) ? true : false;
    std::list<DeviceInformation> devices_with_priority(support_devices.begin(), support_devices.end());
    bool is_stateful_model = false;
    if (model_path.empty()) {
        support_devices = filter_device_by_model(support_devices_by_property, model, load_config, is_stateful_model);
    } else {
        // AUTO / MULTI don't support caching explicitly, but can redirect this functionality to actual HW plugin
        LOG_INFO_TAG("compile model with model path");
    }
    if (!is_cumulative) {
        devices_with_priority = get_valid_device(support_devices, model_precision);
    }
    for (auto iter = devices_with_priority.begin(); iter != devices_with_priority.end(); iter++) {
        str_devices += iter->device_name;
        str_devices += ",";
    }
    str_devices.pop_back();
    for (auto iter = support_devices.begin(); iter != support_devices.end(); iter++) {
        auto& configs = iter->config;
        for (auto& config : configs) {
            LOG_INFO_TAG("device:%s, config:%s=%s",
                         iter->device_name.c_str(),
                         config.first.c_str(),
                         config.second.as<std::string>().c_str());
        }
        LOG_INFO_TAG("device:%s, priority:%ld", iter->device_name.c_str(), iter->device_priority);
    }
    auto device_utilization_thresholds = load_config.get_property(ov::intel_auto::devices_utilization_threshold);
    if (!device_utilization_thresholds.empty()) {
        auto_s_context->m_selection_policy.utilization_thresholds.insert(device_utilization_thresholds.begin(),
                                                                        device_utilization_thresholds.end());
        for (const auto& item : device_utilization_thresholds) {
            LOG_DEBUG_TAG("Device: %s. Utilization threshold: %s",
                          item.first.c_str(),
                          std::to_string(item.second).c_str());
        }
    }
    // Values are already validated by PerfCurveTableValidator when the property is set, so no re-check here.
    auto perf_curve_table = load_config.get_property(ov::intel_auto::perf_curve_table);
    if (!perf_curve_table.empty()) {
        auto_s_context->m_selection_policy.perf_curve_table = perf_curve_table;
        LOG_DEBUG_TAG("PERF_CURVE_TABLE contains %s device curves", std::to_string(perf_curve_table.size()).c_str());
        for (const auto& [device_key, curve] : perf_curve_table) {
            LOG_DEBUG_TAG("PERF_CURVE_TABLE[%s] contains %s points", device_key.c_str(), std::to_string(curve.size()).c_str());
            for (const auto& [utilization, score] : curve) {
                LOG_DEBUG_TAG("PERF_CURVE_TABLE[%s]: utilization=%u, score=%lf", device_key.c_str(), utilization, score);
            }
        }
    }
    auto low_power_device = load_config.get_property(ov::intel_auto::low_power_device);
    if (!low_power_device.empty()) {
        OPENVINO_ASSERT(!is_meta_device(low_power_device),
                        "The meta device should not be used as low_power_device: ",
                        low_power_device);
        try {
            // prefer a candidate matching by exact or base name, so "GPU" keeps resolving to the listed GPU
            const auto candidate = std::find_if(
                devices_with_priority.begin(),
                devices_with_priority.end(),
                [&low_power_device](const DeviceInformation& device) {
                    return device.device_name == low_power_device ||
                           ov::DeviceIDParser(device.device_name).get_device_name() == low_power_device;
                });
            if (candidate != devices_with_priority.end()) {
                auto_s_context->m_low_power_device = *candidate;
            } else {
                auto resolved_low_power_device = parse_meta_devices(low_power_device, full_property);
                if (!resolved_low_power_device.empty())
                    auto_s_context->m_low_power_device = resolved_low_power_device.front();
            }
        } catch (const ov::Exception& ex) {
            LOG_WARNING_TAG("low_power_device '%s' is not available and will be ignored: %s",
                            low_power_device.c_str(),
                            ex.what());
        }
        if (auto_s_context->m_low_power_device)
            LOG_INFO_TAG("low_power_device is set to %s", low_power_device.c_str());
    }
    auto_s_context->m_startup_fallback = load_config.get_property(ov::intel_auto::enable_startup_fallback);
    auto_s_context->m_runtime_fallback = load_config.get_property(ov::intel_auto::enable_runtime_fallback);
    auto_s_context->m_bind_buffer = load_config.get_property(ov::intel_auto::device_bind_buffer);
    const bool has_resource_aware_property = !auto_s_context->m_selection_policy.utilization_thresholds.empty() ||
                                             !auto_s_context->m_selection_policy.perf_curve_table.empty() ||
                                             auto_s_context->m_low_power_device.has_value();
    const auto& low_power_info = auto_s_context->m_low_power_device;
    // there is nothing to switch to unless a second candidate or a low power device out of the candidates exists
    const bool has_alternative_device =
        support_devices.size() > 1 ||
        (low_power_info.has_value() &&
         std::none_of(support_devices.begin(), support_devices.end(), [&](const DeviceInformation& device) {
             return device.unique_name == low_power_info->unique_name;
         }));
    const bool is_throughput = auto_s_context->m_performance_hint == ov::hint::PerformanceMode::THROUGHPUT;
    const bool is_dynamic_candidate =
        // dynamic selection requires an in-memory model and is incompatible with bind_buffer
        model_path.empty() && !is_cumulative && !is_stateful_model && !auto_s_context->m_bind_buffer &&
        !is_throughput && has_alternative_device && has_resource_aware_property;
    // without the telemetry backend nothing could be evaluated, it would only serialize the inference
    const bool telemetry_available = !is_dynamic_candidate || is_telemetry_available();
    auto_s_context->m_dynamic_device_selection = is_dynamic_candidate && telemetry_available;
    if (auto_s_context->m_dynamic_device_selection) {
        auto_s_context->m_selection_policy.reserve_device = false;
        LOG_INFO_TAG("[dynamic] per inference device selection enabled by the resource aware selection properties");
        // load_config treats every property as user set by now, so read the explicit ones from the inputs
        const auto is_enabled_by_user = [&](const auto& property) {
            const auto iter = properties.find(property.name());
            if (iter != properties.end()) {
                return iter->second.template as<bool>();
            }
            return m_plugin_config.is_set_by_user(property) && m_plugin_config.get_property(property);
        };
        OPENVINO_ASSERT(!is_enabled_by_user(ov::intel_auto::enable_startup_fallback),
                        "ENABLE_STARTUP_FALLBACK is not supported together with the resource aware device selection");
        OPENVINO_ASSERT(!is_enabled_by_user(ov::intel_auto::enable_runtime_fallback),
                        "ENABLE_RUNTIME_FALLBACK is not supported together with the resource aware device selection");
        if (properties.count(ov::hint::model_priority.name()) || m_plugin_config.is_set_by_user(ov::hint::model_priority)) {
            LOG_WARNING_TAG("MODEL_PRIORITY is ignored when the resource aware device selection is active");
        }
        const auto has_multiple_streams = [](const ov::AnyMap& config) {
            const auto iter = config.find(ov::num_streams.name());
            return iter != config.end() && iter->second.as<ov::streams::Num>().num > 1;
        };
        bool multiple_streams = has_multiple_streams(properties);
        for (const auto& device : support_devices) {
            multiple_streams = multiple_streams || has_multiple_streams(device.config);
        }
        multiple_streams =
            multiple_streams || (low_power_info.has_value() && has_multiple_streams(low_power_info->config));
        OPENVINO_ASSERT(!multiple_streams,
                        "More than one NUM_STREAMS is not supported together with the resource aware device selection");
        // the inference is serialized, so unless the user chose a stream count one stream is enough
        const auto set_single_stream = [&](DeviceInformation& device) {
            if (properties.count(ov::num_streams.name()) || device.config.count(ov::num_streams.name())) {
                return;
            }
            const auto supported = get_core()->get_supported_property(device.device_name, {ov::num_streams(1)});
            device.config.insert(supported.begin(), supported.end());
        };
        for (auto& device : support_devices) {
            set_single_stream(device);
        }
        if (auto_s_context->m_low_power_device) {
            set_single_stream(*auto_s_context->m_low_power_device);
        }
        // disable startup fallback and runtime fallback
        auto_s_context->m_startup_fallback = false;
        auto_s_context->m_runtime_fallback = false;
    } else if (has_resource_aware_property) {
        if (is_stateful_model) {
            LOG_WARNING_TAG("resource aware device selection properties are ignored for stateful models");
        } else if (is_throughput) {
            LOG_WARNING_TAG("resource aware device selection properties are ignored for THROUGHPUT performance hint");
        } else if (!has_alternative_device) {
            LOG_INFO_TAG("resource aware device selection properties are ignored, there is only one candidate device");
        } else if (!telemetry_available) {
            LOG_WARNING_TAG("resource aware device selection properties are ignored, the telemetry backend (IPF) is "
                            "not available");
        }
    }
    // in case of mismatching shape conflict when AUTO creates the infer requests for actual device with reshaped model
    auto_s_context->m_model = model_path.empty() ? std::const_pointer_cast<ov::Model>(model) : nullptr;
    auto_s_context->m_model_path = model_path;
    auto_s_context->m_device_priorities = support_devices;
    auto_s_context->m_device_priorities_initial = std::move(support_devices);
    auto_s_context->m_str_devices = std::move(str_devices);
    auto_s_context->m_str_devices_initial = m_plugin_config.parse_priorities_devices(priorities);
    LOG_INFO_TAG("Original device list(%s) size to load the model: %d",
                 priorities.c_str(),
                 auto_s_context->m_str_devices_initial.size());
    auto_s_context->m_plugin = shared_from_this();
    auto_s_context->m_ov_core = get_core();
    OPENVINO_ASSERT(auto_s_context->m_ov_core);
    auto_s_context->m_log_tag = get_device_name();
    auto_s_context->m_model_precision = model_precision;
    auto_s_context->m_compile_for_all = load_config.get_property(ov::intel_auto::compile_for_all);
    auto_s_context->m_dynamic_adaptive = *parse_dynamic_adaptive(load_config.get_property(dynamic_adaptive));
    if (auto_s_context->m_compile_for_all) {
        std::vector<const DeviceInformation*> precompile_candidates;
        for (const auto& device : auto_s_context->m_device_priorities_initial) {
            if (ov::DeviceIDParser(device.device_name).get_device_name() != "CPU")
                precompile_candidates.push_back(&device);
        }
        // A user blob ID does not identify a device, so blobs compiled for other devices would overwrite each other.
        const bool has_blob_id =
            CacheManager::has_user_blob_id(full_property) ||
            std::any_of(auto_s_context->m_device_priorities_initial.begin(),
                        auto_s_context->m_device_priorities_initial.end(),
                        [](const DeviceInformation& device) {
                            return CacheManager::has_user_blob_id(device.config);
                        });
        if (is_cumulative || has_blob_id) {
            LOG_WARNING_TAG("compile_for_all is ignored: %s",
                            is_cumulative ? "not supported in cumulative mode" : "not supported with ov::cache_blob_id");
            auto_s_context->m_compile_for_all = false;
        } else if (!std::any_of(auto_s_context->m_device_priorities_initial.begin(),
                                auto_s_context->m_device_priorities_initial.end(),
                                [this](const DeviceInformation& device) {
                                    return !CacheManager::get_cache_location(*get_core(),
                                                                             device.config,
                                                                             device.device_name)
                                                .empty();
                                })) {
            // Independent of how many devices the host has, so the contract of an explicit true is the same everywhere.
            OPENVINO_THROW(ov::intel_auto::compile_for_all.name(), " requires ov::cache_dir or ov::cache_path to be set");
        } else if (precompile_candidates.empty() || auto_s_context->m_device_priorities_initial.size() < 2) {
            LOG_WARNING_TAG("compile_for_all is ignored: no other candidate device to compile");
            auto_s_context->m_compile_for_all = false;
        }
    }
    auto_s_context->m_schedule_policy = load_config.get_property(ov::intel_auto::schedule_policy);
    auto_s_context->m_mtx = m_mtx;
    auto_s_context->m_priority_map = m_priority_map;
    std::shared_ptr<ov::ICompiledModel> impl;
    std::shared_ptr<Schedule> scheduler =
        is_cumulative ? std::static_pointer_cast<Schedule>(std::make_shared<CumuSchedule>())
                      : std::static_pointer_cast<Schedule>(std::make_shared<AutoSchedule>());
    scheduler->launch(auto_s_context);
    OPENVINO_ASSERT(auto_s_context->m_hw_metadata, "no valid compiled model available");
    const ov::SoPtr<ov::IRemoteContext> device_context = auto_s_context->m_hw_metadata->context;
    if (is_cumulative) {
        impl = std::make_shared<AutoCumuCompiledModel>(auto_s_context->m_model,
                                                       shared_from_this(),
                                                       device_context,
                                                       auto_s_context,
                                                       scheduler);
    } else {
        if (std::static_pointer_cast<AutoSchedule>(scheduler)->m_compile_context[ACTUALDEVICE].is_ready()) {
            // release all the models here if actual device finish compiling model.
            auto_s_context->m_model.reset();
        }
        impl = std::make_shared<AutoCompiledModel>(auto_s_context->m_model,
                                                   shared_from_this(),
                                                   device_context,
                                                   auto_s_context,
                                                   scheduler);
    }
    return impl;
}

ov::SupportedOpsMap Plugin::query_model(const std::shared_ptr<const ov::Model>& model,
                                    const ov::AnyMap& properties) const {
    OPENVINO_ASSERT(model, "OpenVINO Model is empty!");
    OPENVINO_ASSERT(get_core(), "Core is missing!");
    ov::SupportedOpsMap res;

    auto queryconfig = m_plugin_config;
    // updateFromMap will check config valid
    queryconfig.set_user_property(properties);
    queryconfig.apply_user_properties();
    auto full_property = queryconfig.get_full_properties();
    auto priorities = full_property.find(ov::device::priorities.name());
    if (priorities!= full_property.end() && !priorities->second.empty()) {
        auto meta_devices = parse_meta_devices(priorities->second.as<std::string>(), full_property);
        if (meta_devices.empty()) {
            OPENVINO_THROW(get_device_name(), ": cannot parse valid device from ", priorities->second.as<std::string>());
        }
        std::unordered_set<std::string> supported_layers;
        for (auto&& value : meta_devices) {
            auto device_qm = get_core()->query_model(model, value.device_name, value.config);
            std::unordered_set<std::string> device_supported_layers;
            for (auto&& layer_qm : device_qm) {
                device_supported_layers.emplace(layer_qm.first);
            }
            supported_layers = supported_layers.empty()
                            ? std::move(device_supported_layers) : (device_supported_layers.empty()
                            ? supported_layers : inter_section(supported_layers, device_supported_layers));
        }
        for (auto&& iter : supported_layers) {
            res[iter] = get_device_name();
        }
    } else {
        OPENVINO_THROW(get_device_name(), ": device priority is missing for query model");
    }
    return res;
}

std::unordered_map<std::string, float> Plugin::get_device_utilizations(const std::list<DeviceInformation>& devices) {
    std::call_once(m_telemetry_client_init_once, [this]() {
        m_telemetry_client = std::make_unique<device_monitor::TelemetryClient>();
    });
    std::vector<std::pair<std::string, std::string>> device_name_and_type;
    device_name_and_type.reserve(devices.size());
    for (const auto& device : devices) {
        device_name_and_type.emplace_back(device.device_name, resolve_device_key(device.device_name).device_type);
    }
    std::shared_ptr<SignalHub> hub;
    {
        std::lock_guard<std::mutex> lock(m_signal_hub_mutex);
        hub = m_signal_hub;
    }
    if (hub) {
        std::vector<std::string> names;
        names.reserve(devices.size());
        for (const auto& device : devices) {
            names.push_back(device.device_name);
        }
        if (const auto observation = hub->read(names)) {
            Utilizations from_hub;
            for (const auto& device : devices) {
                if (const auto it = observation->utilizations.find(device.device_name);
                    it != observation->utilizations.end()) {
                    from_hub.emplace(*it);
                }
            }
            m_hub_reads++;
            LOG_DEBUG_TAG(
                "[IPF] utilization is %lf ms old, refreshed in the background",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - observation->observed_at)
                    .count());
            return from_hub;
        }
    }
    const auto query_start_time = std::chrono::steady_clock::now();
    m_sync_queries++;
    const auto result = [&] {
        std::lock_guard<std::mutex> lock(m_telemetry_mutex);
        return m_telemetry_client->utilizations(device_name_and_type);
    }();
    LOG_DEBUG_TAG("[IPF] utilization query took %lf ms",
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - query_start_time).count());
    for (const auto& device : devices) {
        if (result.find(device.device_name) == result.end()) {
            LOG_DEBUG_TAG("[IPF] Device %s utilization query failed/unavailable", device.device_name.c_str());
        }
    }
    return result;
}

std::string Plugin::telemetry_summary() {
    std::shared_ptr<SignalHub> hub;
    {
        std::lock_guard<std::mutex> lock(m_signal_hub_mutex);
        hub = m_signal_hub;
    }
    std::string text = "utilization queried by the selection:" + std::to_string(m_sync_queries.load()) +
                       ", read from the background:" + std::to_string(m_hub_reads.load());
    if (hub) {
        const auto summary = hub->summary();
        text += ", background queries:" + std::to_string(summary.queries) +
                ", data refreshes seen:" + std::to_string(summary.refreshes) + ", refresh period:" +
                (summary.period ? std::to_string(summary.period->count()) + " ms" : std::string("not regular"));
    }
    return text;
}

std::shared_ptr<SignalHub::Subscription> Plugin::subscribe_telemetry(const std::vector<DeviceInformation>& devices,
                                                                     SignalHub::StatsFn stats,
                                                                     SignalHub::HeadroomFn headroom) {
    std::call_once(m_telemetry_client_init_once, [this]() {
        m_telemetry_client = std::make_unique<device_monitor::TelemetryClient>();
    });
    std::shared_ptr<SignalHub> hub;
    {
        std::lock_guard<std::mutex> lock(m_signal_hub_mutex);
        if (!m_signal_hub) {
            m_signal_hub =
                std::make_shared<SignalHub>(std::make_shared<IpfSignalSource>(*m_telemetry_client, m_telemetry_mutex));
        }
        hub = m_signal_hub;
    }
    DeviceQuery query;
    query.reserve(devices.size());
    for (const auto& device : devices) {
        query.emplace_back(device.device_name, resolve_device_key(device.device_name).device_type);
    }
    return hub->subscribe(std::move(query), std::move(stats), std::move(headroom));
}

std::optional<bool> Plugin::get_low_power_mode() {
    std::call_once(m_telemetry_client_init_once, [this]() {
        m_telemetry_client = std::make_unique<device_monitor::TelemetryClient>();
    });
    return m_telemetry_client->is_low_power_mode();
}

bool Plugin::is_telemetry_available() const {
    std::call_once(m_telemetry_client_init_once, [this]() {
        m_telemetry_client = std::make_unique<device_monitor::TelemetryClient>();
    });
    return m_telemetry_client->is_available();
}

std::list<DeviceInformation> Plugin::get_valid_device(const std::vector<DeviceInformation>& meta_devices,
                                                      const std::string& model_precision) const {
    if (meta_devices.empty()) {
        OPENVINO_THROW("No available device to select in ", get_device_name());
    }
    bool is_default_list = true;
    std::list<DeviceInformation> valid_devices;
    std::list<DeviceInformation> valid_filtered_devices;
    std::list<DeviceInformation> CPU;
    std::list<DeviceInformation> dGPU;
    std::list<DeviceInformation> iGPU;
    std::list<DeviceInformation> Others;
    auto is_supported_model = [this, model_precision](const std::string& device_name) {
        // Check if candidate device supported the specified model precision.
        std::vector<std::string> capability;
        try {
            capability = get_core()->get_property(device_name, ov::device::capabilities);
        } catch (const ov::Exception&) {
            LOG_DEBUG_TAG("cannot get device capabity from device: %s", device_name.c_str());
        }
        auto support_model = std::find(capability.begin(), capability.end(), (model_precision));
        bool is_support_fp16 =
            model_precision == "FP32" && std::find(capability.begin(), capability.end(), ("FP16")) != capability.end();
        return support_model != capability.end() || is_support_fp16;
    };
    for (auto&& device_info : meta_devices) {
        if (device_info.device_priority > 0)
            is_default_list = false;
        // check if device support this model precision
        if (!is_supported_model(device_info.device_name) && meta_devices.size() > 1)
            continue;

        valid_filtered_devices.push_back(device_info);
        if (device_info.device_name.find("CPU") == 0) {
            CPU.push_back(device_info);
        } else if (device_info.device_name.find("GPU") == 0) {
            const auto device_key = resolve_device_key(device_info.device_name);
            if (device_key.logical_key == "iGPU") {
                iGPU.push_back(device_info);
            } else if (device_key.logical_key == "dGPU") {
                dGPU.push_back(device_info);
            } else {
                LOG_DEBUG_TAG("Unknown device type for %s", device_info.device_name.c_str());
            }
        } else {
            Others.push_back(device_info);
        }
        valid_devices.push_back(device_info);
    }

    if (valid_devices.empty()) {
        OPENVINO_THROW("Cannot select any device");
    }

    if (valid_devices.size() == 1) {
        return valid_devices;
    }

    if (is_default_list) {
        // Generate the default device priority for selecting logic of AUTO.
        // Default priority of selecting device: dGPU > iGPU > 3rd part devices > CPU
        std::list<DeviceInformation> default_valid_devices;
        default_valid_devices.splice(default_valid_devices.end(), dGPU);
        default_valid_devices.splice(default_valid_devices.end(), iGPU);
        default_valid_devices.splice(default_valid_devices.end(), Others);
        default_valid_devices.splice(default_valid_devices.end(), CPU);
        return default_valid_devices.empty() ? (valid_filtered_devices.empty() ? valid_devices : valid_filtered_devices)
                                             : default_valid_devices;
    }
    auto compare_by_priority = [](const DeviceInformation& a, const DeviceInformation& b) {
        return a.device_priority < b.device_priority;
    };
    // sort validDevices
    valid_devices.sort(compare_by_priority);
    if (valid_filtered_devices.empty())
        return valid_devices;

    valid_filtered_devices.sort(compare_by_priority);
    return valid_filtered_devices;
}

Plugin::DeviceKey Plugin::resolve_device_key(const std::string& device_name) const {
    DeviceKey key;
    key.base_name = ov::DeviceIDParser(device_name).get_device_name();
    key.logical_key = key.base_name;
    if (key.base_name != "GPU") {
        return key;
    }
    // A GPU maps to "iGPU"/"dGPU" via ov::device::type; leave logical_key empty when it is unavailable.
    // Read as std::string for consistency with get_valid_device() (the typed GPU 2.0 API is future work).
    try {
        key.device_type = get_core()->get_property(device_name, ov::device::type.name(), {}).as<std::string>();
    } catch (const ov::Exception&) {
        key.device_type.clear();
    }
    if (key.device_type == "integrated") {
        key.logical_key = "iGPU";
    } else if (key.device_type == "discrete") {
        key.logical_key = "dGPU";
    } else {
        key.logical_key.clear();
    }
    return key;
}

DeviceInformation Plugin::select_device(const std::vector<DeviceInformation>& meta_devices,
                                        const std::string& model_precision,
                                        unsigned int priority,
                                        const DeviceSelectionPolicy& selection_policy,
                                        const std::optional<DeviceInformation>& low_power_device) {
    OV_ITT_SCOPED_TASK(itt::domains::AutoPlugin, "Plugin::SelectDevice");

    // every candidate has been excluded, only a low power device outside of the list can still run
    if (meta_devices.empty() && low_power_device.has_value() && get_low_power_mode().value_or(false)) {
        if (selection_policy.reserve_device) {
            register_priority(priority, low_power_device->unique_name);
        }
        return *low_power_device;
    }

    const auto& utilization_thresholds = selection_policy.utilization_thresholds;
    const auto& perf_curve_table = selection_policy.perf_curve_table;
    std::list<DeviceInformation> valid_devices = get_valid_device(meta_devices, model_precision);

    // all available Devices are in valid_devices now
    // need to remove higher priority devices
    // save the last device first
    DeviceInformation last_device = valid_devices.back();
    {
        // begin to filter devices, a selection which reserves nothing takes no part in the priority arbitration
        if (selection_policy.reserve_device && m_mtx && m_priority_map) {
            std::lock_guard<std::mutex> lck(*m_mtx);
            for (auto&& kvp : *m_priority_map) {
                if (kvp.first >= priority) {
                    continue;
                }
                auto& filter_devices = kvp.second;
                auto sd = std::remove_if(valid_devices.begin(),
                                         valid_devices.end(),
                                         [&filter_devices](const DeviceInformation& device) {
                                             auto iter = std::find_if(filter_devices.begin(),
                                                                      filter_devices.end(),
                                                                      [&device](std::string uniqueName) {
                                                                          return (uniqueName == device.unique_name);
                                                                      });
                                             return iter != filter_devices.end() ? true : false;
                                         });
                valid_devices.erase(sd, valid_devices.end());
            }
        }
    }

    const DeviceInformation* ptr_select_device = nullptr;
    std::list<DeviceInformation> perf_curve_sorted_devices;
    // Resolve a device's effective utilization threshold: prefer an exact device-name match
    // (e.g. "GPU.0"), then fall back to the base device name (e.g. "GPU").
    auto find_utilization_threshold =
        [&utilization_thresholds](const std::string& device_name,
                                  const std::string& base_name) -> std::optional<unsigned> {
        if (utilization_thresholds.empty()) {
            return std::nullopt;
        }
        const auto exact_it = utilization_thresholds.find(device_name);
        if (exact_it != utilization_thresholds.end()) {
            return exact_it->second;
        }
        const auto base_it = utilization_thresholds.find(base_name);
        if (base_it != utilization_thresholds.end()) {
            return base_it->second;
        }
        return std::nullopt;
    };
    // Finds the configured low-power device
    auto find_low_power_device = [&]() -> const DeviceInformation* {
        if (!low_power_device.has_value() || !get_low_power_mode().value_or(false)) {
            return nullptr;
        }
        auto it = std::find_if(valid_devices.begin(), valid_devices.end(), [&](const DeviceInformation& device) {
            return device.unique_name == low_power_device->unique_name;
        });
        return it != valid_devices.end() ? &(*it) : &low_power_device.value();
    };
    if (auto* low_power_selected = find_low_power_device()) {
        ptr_select_device = low_power_selected;
    } else if (valid_devices.empty()) {
        // after remove higher priority device,but the available devices is null,
        // so select the last device of all available Devices.
        ptr_select_device = &last_device;
    } else {
        std::unordered_map<std::string, float> device_utilizations;
        if (!utilization_thresholds.empty() || !perf_curve_table.empty()) {
            device_utilizations =
                selection_policy.utilizations ? *selection_policy.utilizations : get_device_utilizations(valid_devices);
        }
        // Apply utilization thresholds before performance-curve ranking.
        if (!utilization_thresholds.empty()) {
            last_device = valid_devices.front();
            std::list<DeviceInformation> threshold_filtered_devices;

            for (const auto& device : valid_devices) {
                bool is_excluded = false;
                const auto base_name = ov::DeviceIDParser(device.device_name).get_device_name();
                const auto device_threshold = find_utilization_threshold(device.device_name, base_name);
                if (device_threshold.has_value()) {
                    const auto utilization_it = device_utilizations.find(device.device_name);
                    if (utilization_it == device_utilizations.end()) {
                        LOG_DEBUG_TAG("Cannot get utilization for %s. Will keep it in the list", device.device_name.c_str());
                    } else {
                        is_excluded = utilization_it->second >= device_threshold.value();
                        LOG_DEBUG_TAG("Device: %s utilization: %s, threshold: %s%s",
                                      device.device_name.c_str(),
                                      std::to_string(utilization_it->second).c_str(),
                                      std::to_string(device_threshold.value()).c_str(),
                                      is_excluded ? ", exceeded" : "");
                    }
                }
                if (!is_excluded) {
                    threshold_filtered_devices.push_back(device);
                }
            }

            if (threshold_filtered_devices.empty()) {
                // Nothing is under its threshold: take the device with the lowest measured latency of this model,
                // or the least loaded one when none has one. std::min_element keeps the priority order on ties.
                std::list<DeviceInformation> measured_devices;
                for (const auto& device : valid_devices) {
                    if (selection_policy.latencies && selection_policy.latencies->count(device.device_name) > 0) {
                        measured_devices.push_back(device);
                    }
                }
                if (!measured_devices.empty()) {
                    const auto& latencies = *selection_policy.latencies;
                    last_device = *std::min_element(measured_devices.begin(),
                                                    measured_devices.end(),
                                                    [&](const DeviceInformation& a, const DeviceInformation& b) {
                                                        return latencies.at(a.device_name) <
                                                               latencies.at(b.device_name);
                                                    });
                    LOG_DEBUG_TAG("All candidate devices exceed their utilization thresholds. "
                                  "Falling back to the fastest measured one: %s",
                                  last_device.device_name.c_str());
                } else {
                    last_device = *std::min_element(valid_devices.begin(),
                                                    valid_devices.end(),
                                                    [&](const DeviceInformation& a, const DeviceInformation& b) {
                                                        return device_utilizations.at(a.device_name) <
                                                               device_utilizations.at(b.device_name);
                                                    });
                    LOG_DEBUG_TAG("All candidate devices exceed their utilization thresholds. "
                                  "Falling back to the least loaded one: %s",
                                  last_device.device_name.c_str());
                }
                ptr_select_device = &last_device;
            } else {
                valid_devices = std::move(threshold_filtered_devices);
            }
        }

        if (!ptr_select_device && !perf_curve_table.empty()) {
            // Rank candidates with performance curves.
            size_t scored_count = 0;
            perf_curve_sorted_devices =
                sort_device_by_perf_curve(device_utilizations, valid_devices, perf_curve_table, &scored_count);
            if (scored_count > 0) {
                ptr_select_device = &perf_curve_sorted_devices.front();
            }
        }

        if (!ptr_select_device) {
            // No scored device from perf_curve_table: choose the highest-priority remaining candidate.
            ptr_select_device = &valid_devices.front();
        }
    }
    //recode the device priority
    if (selection_policy.reserve_device) {
        register_priority(priority, ptr_select_device->unique_name);
    }
    return *ptr_select_device;
}

float Plugin::interpolate_perf_score(const std::map<unsigned, float>& curve, float utilization) {
    if (curve.empty()) {
        OPENVINO_THROW("perf_curve_table contains an empty curve; cannot compute performance score");
    }
    if (!std::isfinite(utilization)) {
        OPENVINO_THROW("Device utilization is not a finite value; cannot compute performance score");
    }
    const float min_key = static_cast<float>(curve.begin()->first);
    const float max_key = static_cast<float>(curve.rbegin()->first);
    if (utilization < min_key || utilization > max_key) {
        OPENVINO_THROW("Device utilization ",
                       utilization,
                       " is out of the perf_curve_table range [",
                       min_key,
                       ", ",
                       max_key,
                       "]");
    }
    // upper_bound(floor(util)) is the upper bracket; when util equals a key, the lower bracket
    // yields ratio == 0 so exact matches need no special case.
    auto hi_it = curve.upper_bound(static_cast<unsigned>(utilization));
    if (hi_it == curve.end()) {
        // utilization == max_key: no upper bracket, return the last entry.
        return curve.rbegin()->second;
    }
    auto lo_it = std::prev(hi_it);
    const float lo_key = static_cast<float>(lo_it->first);
    const float hi_key = static_cast<float>(hi_it->first);
    const float ratio = (utilization - lo_key) / (hi_key - lo_key);
    return lo_it->second + ratio * (hi_it->second - lo_it->second);
}

std::list<DeviceInformation> Plugin::sort_device_by_perf_curve(
        const std::unordered_map<std::string, float>& device_utilizations,
        const std::list<DeviceInformation>& valid_devices,
        const ov::intel_auto::PerfCurveTable& perf_curve_table,
        size_t* out_scored_count) {
    // Use (index, score) pairs to avoid copying DeviceInformation during sorting.
    const std::vector<const DeviceInformation*> device_ptrs = [&] {
        std::vector<const DeviceInformation*> v;
        v.reserve(valid_devices.size());
        for (const auto& d : valid_devices) {
            v.push_back(&d);
        }
        return v;
    }();
    const size_t n = device_ptrs.size();
    std::vector<std::optional<float>> scores(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& device = *device_ptrs[i];
        const auto device_key = resolve_device_key(device.device_name);
        if (device_key.logical_key.empty()) {
            // GPU whose integrated/discrete type is unavailable: leave unscored.
            LOG_DEBUG_TAG("[%s] No logical device key resolved for perf_curve_table lookup; treat as no-score",
                          device.device_name.c_str());
            continue;
        }
        const auto curve_it = perf_curve_table.find(device_key.logical_key);
        if (curve_it == perf_curve_table.end()) {
            LOG_DEBUG_TAG("[%s] No perf_curve_table entry for key %s; treat as no-score",
                          device.device_name.c_str(),
                          device_key.logical_key.c_str());
            continue;  // no curve entry for this device -> unscored
        }
        const auto utilization_it = device_utilizations.find(device.device_name);
        if (utilization_it == device_utilizations.end()) {
            LOG_DEBUG_TAG("Cannot get utilization for %s via perf_curve_table lookup", device.device_name.c_str());
            continue;
        }
        try {
            scores[i] = interpolate_perf_score(curve_it->second, utilization_it->second);
            LOG_DEBUG_TAG("[%s] perf_curve_table: key=%s, utilization=%lf, performance_score=%lf",
                          device.device_name.c_str(),
                          device_key.logical_key.c_str(),
                          utilization_it->second,
                          scores[i].value());
        } catch (const ov::Exception& ex) {
            LOG_DEBUG_TAG("[%s] perf_curve_table score computation failed: %s. Treat as no-score",
                          device.device_name.c_str(),
                          ex.what());
        }
    }
    // Sort indices: scored devices ascending, unscored devices trailing in original order.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    const auto boundary_it = std::stable_partition(order.begin(), order.end(), [&scores](size_t i) {
        return scores[i].has_value();
    });
    if (out_scored_count) {
        *out_scored_count = static_cast<size_t>(std::distance(order.begin(), boundary_it));
    }
    std::stable_sort(order.begin(), boundary_it, [&scores](size_t a, size_t b) {
        return scores[a].value() < scores[b].value();
    });
    std::list<DeviceInformation> result;
    for (size_t idx : order) {
        result.push_back(*device_ptrs[idx]);
    }
    return result;
}


void Plugin::unregister_priority(const unsigned int& priority, const std::string& device_name) {
    if (m_mtx && m_priority_map) {
        std::lock_guard<std::mutex> lck(*m_mtx);
        auto& priority_devices = (*m_priority_map)[priority];
        // remove the most recently registered matching entry
        for (auto iter = priority_devices.rbegin(); iter != priority_devices.rend(); ++iter) {
            if (*iter == device_name) {
                priority_devices.erase(std::next(iter).base());
                break;
            }
        }
    }
}

void Plugin::register_priority(const unsigned int& priority, const std::string& device_name) {
    if (m_mtx && m_priority_map) {
        std::lock_guard<std::mutex> lck(*m_mtx);
        auto& priority_devices = (*m_priority_map)[priority];
        priority_devices.push_back(device_name);
    }
}

std::string Plugin::get_device_list(ov::AnyMap& properties,
                                    const std::shared_ptr<const ov::Model>& model,
                                    const std::filesystem::path& model_path) const {
    std::string all_devices;
    std::string device_architecture;
    auto device_list_config = properties.find(ov::device::priorities.name());
    auto get_gpu_architecture = [&](const std::string& name) -> std::string {
        try {
            auto architectureInfo = get_core()->get_property(name, ov::device::architecture);
            return architectureInfo;
        } catch (const ov::Exception&) {
            LOG_DEBUG_TAG("get property:%s for %s failed ", "DEVICE_ARCHITECTURE", name.c_str());
        }
        return "";
    };
    std::vector<std::string> devices_merged;
    bool enable_startup_cpu = properties.count(ov::intel_auto::enable_startup_fallback.name())
                                  ? properties.at(ov::intel_auto::enable_startup_fallback.name()).as<bool>()
                                  : true;
    bool enable_runtime_cpu = properties.count(ov::intel_auto::enable_runtime_fallback.name())
                                  ? properties.at(ov::intel_auto::enable_runtime_fallback.name()).as<bool>()
                                  : true;
    bool is_cumulative_tput =
        get_device_name() != "AUTO" ||
        (properties.count(ov::hint::performance_mode.name()) &&
         properties.at(ov::hint::performance_mode.name()).as<std::string>() == "CUMULATIVE_THROUGHPUT");
    const bool preserve_cpu_for_compile_retry = !is_cumulative_tput &&
                                                !CacheManager::has_user_blob_id(properties) &&
                                                properties.count(ov::intel_auto::compile_for_all.name()) &&
                                                properties.at(ov::intel_auto::compile_for_all.name()).as<bool>();
    if (device_list_config != properties.end() && !(device_list_config->second.as<std::string>().empty())) {
        auto priorities = device_list_config->second;
        // parsing the string and splitting the comma-separated tokens
        std::vector<std::string> devices_to_be_merged =
            m_plugin_config.parse_priorities_devices(priorities.as<std::string>());
        bool can_preserve_cpu_for_compile_retry = preserve_cpu_for_compile_retry;
        if (can_preserve_cpu_for_compile_retry) {
            for (const auto& device : devices_to_be_merged) {
                if (device.empty())
                     continue;
                if (device.front() == '-')
                    continue;
                try {
                    const auto device_config = get_device_config(device, properties);
                    if (CacheManager::has_user_blob_id(device_config)) {
                        can_preserve_cpu_for_compile_retry = false;
                        break;
                    }
                } catch (const std::exception&) {
                    can_preserve_cpu_for_compile_retry = false;
                    break;
                }
            }
        }
        std::size_t num_blob_files = 0;
        bool if_need_cache_check = !is_cumulative_tput && enable_startup_cpu && !can_preserve_cpu_for_compile_retry &&
                                   (model || !model_path.empty()) && !CacheManager::has_user_blob_id(properties);
        if (if_need_cache_check) {
            for (auto&& device : devices_to_be_merged) {
                // Skip the excluded device
                if (device.front() == '-')
                    continue;
                ov::DeviceIDParser parsed{device};
                if (parsed.get_device_name().find("CPU") != std::string::npos)
                    continue;
                // check if cached model exists for other devices
                bool is_blob_file_exist = false;
                try {
                    // The cache key follows the config the device is compiled with, which adds the default hints.
                    const auto device_config = get_device_config(device, properties);
                    if (CacheManager::has_user_blob_id(device_config))
                        continue;
                    is_blob_file_exist =
                        CacheManager::is_blob_cached(*get_core(), device, device_config, model, model_path);
                } catch (const std::exception& ex) {
                    // The probe is an optimization only; a failing device must not break compilation.
                    LOG_DEBUG_TAG("cache probe failed for %s: %s", device.c_str(), ex.what());
                }
                num_blob_files += is_blob_file_exist;
                LOG_DEBUG_TAG("device: %s %s cached blob", device.c_str(), is_blob_file_exist ? "found" : "not found");
            }

            if (enable_startup_cpu && num_blob_files) {
                LOG_DEBUG_TAG("Disabling CPU fallback as a cached blob file was found for a device in the candidate "
                              "list. AUTO will work as pass-through mode.");
            }
        }
        std::vector<std::string> devices_to_be_deleted(devices_to_be_merged.size());
        const auto& iterDel = std::copy_if(devices_to_be_merged.begin(),
                                           devices_to_be_merged.end(),
                                           devices_to_be_deleted.begin(),
                                           [](const std::string& item) {
                                               return item.front() == '-';
                                           });
        devices_to_be_deleted.resize(std::distance(devices_to_be_deleted.begin(), iterDel));
        const auto& iter_merge =
            std::remove_if(devices_to_be_merged.begin(), devices_to_be_merged.end(), [](const std::string& item) {
                return item.front() == '-';
            });
        devices_to_be_merged.resize(std::distance(devices_to_be_merged.begin(), iter_merge));
        for (auto&& device : devices_to_be_deleted)
            LOG_INFO_TAG("remove %s from device candidate list", device.c_str());
        auto is_any_dev = [](std::string& device, const std::vector<std::string>& devices) {
            auto iter = std::find_if(devices.begin(), devices.end(), [device](const std::string& dev_item) {
                return dev_item.find(device) != std::string::npos;
            });
            return iter != devices.end();
        };
        auto is_any_dev_with_empty_merged = [](std::string& device, const std::vector<std::string>& devices) {
            auto iter = std::find_if(devices.begin(), devices.end(), [device](const std::string& dev_item) {
                std::string device_name = device;
                std::string::size_type real_end_pos = 0;
                if ((real_end_pos = device_name.find('.')) != std::string::npos && dev_item.find('.') == std::string::npos) {
                    device_name = device_name.substr(0, real_end_pos);
                }
                return dev_item.find(device_name) != std::string::npos;
            });
            return iter != devices.end();
        };
        auto device_with_default_id = [](std::string& device) -> std::string {
            // AUTO assume the default device ID will be "0" for the single device.
            return device.find(".") == std::string::npos ? device + ".0" : device;
        };
        if (devices_to_be_merged.empty()) {
            auto device_list = get_core()->get_available_devices();
            for (auto&& device : device_list) {
                all_devices += device + ",";
                if (device.find("GPU") != std::string::npos) {
                    device_architecture = get_gpu_architecture(device);
                }
                if (is_any_dev_with_empty_merged(device, devices_to_be_deleted) || !m_plugin_config.is_supported_device(device, device_architecture))
                    continue;
                devices_merged.push_back(device);
            }
        } else {
            for (auto&& device : devices_to_be_merged) {
                ov::DeviceIDParser parsed{device};
                std::vector<std::string> device_list = {};
                try {
                    if (parsed.get_device_name().find("CPU") != std::string::npos) {
                        // Disable CPU if any blob files found
                        if (num_blob_files) {
                            properties[ov::intel_auto::enable_startup_fallback.name()] = false;
                            properties[ov::intel_auto::enable_runtime_fallback.name()] = false;
                            continue;
                        }
                        // Disable CPU if enable_startup_cpu and enable_runtime_cpu are both disabled
                        if (!enable_startup_cpu && !enable_runtime_cpu && !can_preserve_cpu_for_compile_retry) {
                            continue;
                        }
                    }
                    auto device_id_list = get_core()
                                              ->get_property(parsed.get_device_name(), ov::available_devices.name(), {})
                                              .as<std::vector<std::string>>();
                    for (auto&& device_id : device_id_list) {
                        if (device_id.empty())
                            continue;
                        device_list.push_back(parsed.get_device_name() + "." + device_id);
                    }
                    if (device_id_list.empty()) {
                        device_id_list.push_back(parsed.get_device_name());
                    }
                } catch (const ov::Exception&) {
                    device_list.push_back(parsed.get_device_name());
                    LOG_DEBUG_TAG("no available devices found for %s", device.c_str());
                }
                if (!is_any_dev(device, device_list)) {
                    auto iter = std::find(devices_merged.begin(), devices_merged.end(), parsed.get_device_name());
                    if (iter != devices_merged.end() && parsed.get_device_name() != device && parsed.get_device_id() == "0")
                        // The device is the device with default device ID (eg. GPU.0) and
                        // its wide name (eg. GPU) has been in device candidate list.
                        continue;
                    // Add user specified device into candidate list
                    devices_merged.push_back(device);
                } else {
                    // Update device name if supported device with id existed
                    for (auto&& item : device_list) {
                        auto real_device = device_with_default_id(item);
                        if (is_any_dev(real_device, devices_to_be_deleted) || item.find(device) == std::string::npos)
                            continue;
                        auto iter = std::find(devices_merged.begin(), devices_merged.end(), device_with_default_id(item));
                        // Remove the device with default device id from candidate device list (eg. GPU.0)
                        // if its wide name is a single device (eg. GPU).
                        ov::DeviceIDParser parsed{item};
                        if (parsed.get_device_name() == item && iter != devices_merged.end())
                            devices_merged.erase(iter);
                        // continue if targe device has been in the candidate device list.
                        if (std::find(devices_merged.begin(), devices_merged.end(), item) != devices_merged.end())
                            continue;
                        devices_merged.push_back(item);
                    }
                }
            }
        }
        all_devices.clear();
        std::for_each(devices_merged.begin(), devices_merged.end(), [&all_devices](const std::string& device) {
            all_devices += device + ",";
        });
    } else {
        auto device_list = get_core()->get_available_devices();
        for (auto&& device : device_list) {
            if (device.find("GPU") != std::string::npos) {
                device_architecture = get_gpu_architecture(device);
            }
            if (!m_plugin_config.is_supported_device(device, device_architecture))
                continue;
            all_devices += device + ",";
        }
    }

    if (all_devices.empty()) {
        OPENVINO_THROW("Please, check environment due to no supported devices can be used");
    }
    // remove the last ',' if exist
    if (all_devices.back() == ',')
        all_devices.pop_back();

    return all_devices;
}

std::vector<DeviceInformation> Plugin::filter_device(const std::vector<DeviceInformation>& meta_devices,
        const ov::AnyMap& properties) const {
    if (meta_devices.empty()) {
        OPENVINO_THROW("No available device to filter ", get_device_name(), " plugin");
    }

    if (properties.size() == 0) {
        return meta_devices;
    }

    std::vector<DeviceInformation> filter_device;
    for (auto&& item : meta_devices) {
        bool support = true;
        try {
            auto support_keys = get_core()->get_property(item.device_name, ov::supported_properties);
            for (auto&& kvp : properties) {
                auto target_key = std::find(support_keys.begin(), support_keys.end(), kvp.first);
                // if device have the key, and is a mutable key, we think the device support it
                if (target_key != support_keys.end() && target_key->is_mutable()) {
                    continue;
                } else {
                    support = false;
                    break;
                }
            }
        } catch (ov::Exception&) {
            support = false;
        }
        if (support) {
            filter_device.push_back(item);
        }
    }
    return filter_device;
}

std::vector<DeviceInformation> Plugin::filter_device_by_model(const std::vector<DeviceInformation>& meta_devices,
                                                              const std::shared_ptr<const ov::Model>& model,
                                                              PluginConfig& load_config,
                                                              bool& is_stateful_model) const {
    is_stateful_model = false;
    if (meta_devices.empty()) {
        OPENVINO_THROW("No available device to filter ", get_device_name(), " plugin");
    }

    auto disable_startup_runtime_fallback = [&]() {
        if (load_config.get_property(ov::intel_auto::enable_startup_fallback)) {
            LOG_WARNING_TAG("Setting property ov::intel_auto::enable_startup_fallback to false for stateful model.");
            load_config.set_property(ov::intel_auto::enable_startup_fallback(false));
        }
        if (load_config.get_property(ov::intel_auto::enable_runtime_fallback)) {
            LOG_WARNING_TAG("Setting property ov::intel_auto::enable_running_fallback to false for stateful model.");
            load_config.set_property(ov::intel_auto::enable_runtime_fallback(false));
        }
    };

    // detect statefulness before the single-candidate early return below, so callers that gate behavior on
    // is_stateful_model (e.g. per inference dynamic device selection) get a correct answer even then
    std::vector<std::string> stateful_node_names;
    for (auto& op : model->get_ops()) {
        if (ov::as_type_ptr<ov::op::util::AssignBase>(op) ||
            ov::as_type_ptr<ov::op::util::ReadValueBase>(op)) {
            stateful_node_names.push_back(op->get_friendly_name());
        }
    }
    is_stateful_model = !stateful_node_names.empty();

    if (!is_stateful_model) {
        return meta_devices;
    }

    // disable the startup helper and runtime fallback if model is stateful, including the single candidate case
    disable_startup_runtime_fallback();

    if (meta_devices.size() == 1) {
        return meta_devices;
    }

    bool isCumulative = (get_device_name() == "MULTI") || (load_config.get_property(ov::hint::performance_mode) ==
                                                           ov::hint::PerformanceMode::CUMULATIVE_THROUGHPUT);
    if (isCumulative) {
        if (meta_devices.size() > 1)
            OPENVINO_THROW("AUTO cumulative model doesn't support stateful model.");
        else
            return meta_devices;
    }
    return meta_devices;
}

std::string Plugin::get_log_tag() const noexcept {
    return get_device_name();
}
} // namespace auto_plugin
} // namespace ov
