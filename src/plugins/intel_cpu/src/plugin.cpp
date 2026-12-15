// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin.h"

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/types.h>
#endif

#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4244 4267 4334)
#endif

#include "compiled_model.h"
#include "config.h"
#include "cpu_streams_calculation.hpp"
#include "graph_context.h"
#include "internal_properties.hpp"
#include "itt.h"
#include "node.h"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/version.hpp"
#include "openvino/itt.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/common.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/runtime/threading/cpu_message.hpp"
#include "openvino/runtime/threading/executor_manager.hpp"
#include "openvino/runtime/threading/istreams_executor.hpp"
#include "openvino/runtime/weightless_properties_utils.hpp"
#include "openvino/util/log.hpp"
#include "openvino/util/xml_parse_utils.hpp"
#include "sigstack_manager.h"
#include "transformations/transformation_pipeline.h"
#include "transformations/utils/utils.hpp"
#include "utils/codec_xor.hpp"
#include "utils/debug_capabilities.h"
#include "utils/denormals.hpp"
#include "utils/graph_serializer/deserializer.hpp"
#include "utils/graph_serializer/hsm_reader_handler.hpp"
#include "utils/graph_serializer/runtime_requirements.hpp"
#include "utils/precision_support.h"
#include "weights_cache.hpp"

#if defined(OPENVINO_ARCH_X86_64)
#    include "cpu/x64/cpu_isa_traits.hpp"
#    include "xbyak/xbyak_util.h"
#endif

#ifdef _MSC_VER
#    pragma warning(pop)
#endif

using namespace ov::threading;

namespace ov::intel_cpu {

static std::string getDeviceFullName() {
    std::string brand_string;
#if defined(__EMSCRIPTEN__)
    brand_string = "WebAssembly CPU";
#elif defined(OPENVINO_ARCH_RISCV64)
    // TODO: extract actual device name
    brand_string = "RISCV-64 CPU";
#elif defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
#    if defined(__APPLE__) || defined(__MACOSX)
    {
        auto read_sysctl_str = [](const char* name) -> std::string {
            size_t size = 0;
            if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) {
                return {};
            }
            std::string out(size, '\0');
            if (sysctlbyname(name, out.data(), &size, nullptr, 0) != 0 || size == 0) {
                return {};
            }
            if (!out.empty() && out.back() == '\0') {
                out.pop_back();
            }
            return out;
        };

        brand_string = read_sysctl_str("machdep.cpu.brand_string");
        if (brand_string.empty()) {
            brand_string = read_sysctl_str("hw.model");
        }
    }
#    elif defined(__linux__)
    {
        auto trim = [](std::string s) -> std::string {
            const auto start = s.find_first_not_of(" \t\r\n");
            const auto end = s.find_last_not_of(" \t\r\n");
            if (start == std::string::npos || end == std::string::npos) {
                return {};
            }
            return s.substr(start, end - start + 1);
        };
        auto read_first_line = [&](const std::filesystem::path& path) -> std::string {
            std::ifstream f(path);
            if (!f.is_open()) {
                return {};
            }
            std::string line;
            std::getline(f, line);
            return trim(line);
        };
        auto pick_value = [&](const std::string& s) -> std::string {
            const auto pos = s.find(':');
            if (pos == std::string::npos) {
                return {};
            }
            return trim(s.substr(pos + 1));
        };

        // 1) Prefer device-tree model if available (not present in many containers)
        brand_string = read_first_line("/sys/firmware/devicetree/base/model");
        if (brand_string.empty()) {
            brand_string = read_first_line("/proc/device-tree/model");
        }

        // 2) Fall back to /proc/cpuinfo keys commonly seen on ARM
        if (brand_string.empty()) {
            std::ifstream cpuinfo("/proc/cpuinfo");
            std::string line;
            std::string implementer_hex;  // e.g., 0x41
            std::string part_hex;         // e.g., 0xd40
            while (cpuinfo.is_open() && std::getline(cpuinfo, line)) {
                if (line.rfind("model name", 0) == 0 || line.rfind("Hardware", 0) == 0 ||
                    line.rfind("Processor", 0) == 0 || line.rfind("Model", 0) == 0) {
                    auto v = pick_value(line);
                    if (!v.empty()) {
                        brand_string = v;
                        break;
                    }
                } else if (line.rfind("CPU implementer", 0) == 0) {
                    implementer_hex = pick_value(line);
                } else if (line.rfind("CPU part", 0) == 0) {
                    part_hex = pick_value(line);
                }
            }

            // 3) If we still don't have a friendly string, synthesize something readable
            if (brand_string.empty()) {
                auto vendor_from_impl = [](const std::string& hex) -> const char* {
                    // Map common implementer IDs (see Linux arch/arm64/include/asm/sysreg.h / MIDR)
                    static const std::unordered_map<uint32_t, const char*> vendor_map = {
                        {0x41, "ARM"},
                        {0x42, "Broadcom"},
                        {0x43, "Cavium"},
                        {0x44, "DEC"},
                        {0x46, "Fujitsu"},
                        {0x48, "HiSilicon"},
                        {0x49, "Infineon"},
                        {0x4C, "Motorola"},
                        {0x4D, "MediaTek"},
                        {0x4E, "NVIDIA"},
                        {0x50, "Applied Micro"},
                        {0x51, "Qualcomm"},
                        {0x53, "Samsung"},
                        {0x56, "Marvell"},
                        {0x61, "Apple"},
                        {0x69, "Intel"},
                        {0x7A, "Allwinner"},
                        {0xC0, "Ampere"},
                    };

                    if (hex.length() >= 3) {
                        try {
                            auto id = std::stoul(hex, nullptr, 16);
                            auto it = vendor_map.find(id);
                            return it != vendor_map.end() ? it->second : nullptr;
                        } catch (const std::exception&) {
                            return nullptr;
                        }
                    }
                    return nullptr;
                };

                const char* vendor = vendor_from_impl(implementer_hex);
                if (vendor) {
                    if (!part_hex.empty()) {
                        brand_string = std::string(vendor) + " (" + part_hex + ")";
                    } else {
                        brand_string = vendor;
                    }
                }
            }
        }
    }
#    endif
    if (brand_string.empty()) {
        brand_string = "ARM CPU";
    }
#elif defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
    const unsigned int addr_list[3] = {0x80000002, 0x80000003, 0x80000004};
    unsigned int regs[4];
    for (auto addr : addr_list) {
        regs[0] = addr;
#    ifdef _WIN32
        __cpuid(reinterpret_cast<int*>(regs), regs[0]);
#    else
        __cpuid(regs[0], regs[0], regs[1], regs[2], regs[3]);
#    endif
        auto* ch = reinterpret_cast<char*>(&regs[0]);
        for (size_t j = 0; j < sizeof(regs); j++) {
            if (ch[j] != '\0') {
                brand_string += ch[j];
            }
        }
    }
#else
#    error "Unkown CPU architecture. Please, add support to openvino/core/visibility.hpp"
#endif
    // Strip any extra null terminators
    while (!brand_string.empty() && brand_string.back() == '\0') {
        brand_string.pop_back();
    }
    return brand_string;
}

Plugin::Plugin() : deviceFullName(getDeviceFullName()), specialSetup(new CPUSpecialSetup) {
    set_device_name("CPU");
#if defined(OPENVINO_ARCH_X86_64)
    // Initialize Xbyak::util::Cpu object on Pcore for hybrid cores machine
    get_executor_manager()->execute_task_by_streams_executor(ov::hint::SchedulingCoreType::PCORE_ONLY, [] {
        dnnl::impl::cpu::x64::cpu();
    });
#endif
    const auto& ov_version = ov::get_openvino_version();
    m_compiled_model_runtime_properties["OV_VERSION"] = std::string(ov_version.buildNumber);
    m_msg_manager = ov::threading::message_manager();
}

Plugin::~Plugin() {
    executor_manager()->clear("CPU");
    executor_manager()->clear("CPUStreamsExecutor");
    executor_manager()->clear(CALLER_THREAD_STREAMS_EXECUTOR_NAME);
    executor_manager()->clear("CPUMainStreamExecutor");
    executor_manager()->clear("CPUCallbackExecutor");
}

static bool streamsSet(const ov::AnyMap& config) {
    return config.find(ov::num_streams.name()) != config.end();
}

void Plugin::get_performance_streams(Config& config, const std::shared_ptr<ov::Model>& model) {
    int streams_set = config.streams;
    int streams = 0;
    if (config.streamsChanged) {
        streams = streams_set;
    } else if (config.hintPerfMode == ov::hint::PerformanceMode::LATENCY) {
        streams = 1;
    } else if (config.hintPerfMode == ov::hint::PerformanceMode::THROUGHPUT) {
        streams = 0;
    } else {
        streams = streams_set == 1 ? 0 : streams_set;
    }

    // Caller-thread sync needs a real stream plan (graph slots, 1 thread per stream, eager graph init), so explicit
    // num_streams(0) resolves to a single stream through the regular planner instead of the zero-stream config.
    const bool zero_streams_in_caller_thread_mode =
        config.streamsChanged && 0 == streams_set && is_caller_thread_sync_candidate(config);
    if (zero_streams_in_caller_thread_mode) {
        config.streams = 1;
        get_num_streams(config.streams, model, config);
    } else if ((0 != streams_set) || !config.streamsChanged) {
        get_num_streams(streams, model, config);
    } else {
        config.streamExecutorConfig = IStreamsExecutor::Config{"CPUStreamsExecutor", streams};
    }
}

void Plugin::calculate_streams(Config& conf, const std::shared_ptr<ov::Model>& model, bool imported) {
    std::vector<std::string> model_prefer_name = {std::string("MODEL_PREFER_THREADS_LATENCY"),
                                                  std::string("MODEL_PREFER_THREADS_THROUGHPUT"),
                                                  std::string("TBB_PARTITIONER")};
    if (imported && model->has_rt_info("intel_cpu_hints_config")) {
        // load model_prefer_threads and tbbPartitioner from cache
        const auto& hints_config = model->get_rt_info<ov::AnyMap>("intel_cpu_hints_config");
        for (auto& one_name : model_prefer_name) {
            auto it_model_prefer = hints_config.find(one_name);
            if (it_model_prefer != hints_config.end()) {
                try {
                    if (one_name == std::string("TBB_PARTITIONER")) {
                        conf.tbbPartitioner = it_model_prefer->second.as<ov::intel_cpu::TbbPartitioner>();
                    } else if (one_name == std::string("MODEL_PREFER_THREADS_LATENCY")) {
                        conf.modelPreferThreadsLatency = it_model_prefer->second.as<int>();
                    } else {
                        conf.modelPreferThreadsThroughput = it_model_prefer->second.as<int>();
                    }
                } catch (const ov::Exception&) {
                    OPENVINO_THROW("Cache file doesn't have valid value for " + one_name);
                }
            }
        }
        conf.modelPreferThreads = 0;
    }
    get_performance_streams(conf, model);
    // save model_prefer_threads to model rt_info when loading network
    if (!imported) {
        ov::AnyMap hints_props;
        hints_props.insert({model_prefer_name[0], std::to_string(conf.modelPreferThreadsLatency)});
        hints_props.insert({model_prefer_name[1], std::to_string(conf.modelPreferThreadsThroughput)});
        std::stringstream tbb_partitioner;
        tbb_partitioner << conf.tbbPartitioner;
        hints_props.insert({model_prefer_name[2], tbb_partitioner.str()});
        model->set_rt_info(hints_props, "intel_cpu_hints_config");
    }
}

static Config::ModelType getModelType(const std::shared_ptr<const Model>& model) {
    if (op::util::has_op_with_type<op::v13::ScaledDotProductAttention>(model)) {
        if (!model->get_variables().empty()) {
            return Config::ModelType::LLM;
        }
        return Config::ModelType::Unknown;
    }
    if (op::util::has_op_with_type<ov::op::PagedAttentionExtension>(model)) {
        return Config::ModelType::LLM;
    }
    if (op::util::has_op_with_type<op::v1::Convolution>(model) ||
        op::util::has_op_with_type<op::v1::ConvolutionBackpropData>(model)) {
        return Config::ModelType::CNN;
    }

    return Config::ModelType::Unknown;
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& orig_config) const {
    OV_ITT_SCOPED_TASK(itt::domains::ov_intel_cpu, "Plugin::compile_model");
    CREATE_DEBUG_TIMER(debugLoadTimer);

    // verification of supported input
    for (const auto& ii : model->inputs()) {
        auto input_precision = ii.get_element_type();
        static const std::set<ov::element::Type_t> supported_precisions = {
            ov::element::Type_t::u4,   ov::element::Type_t::i4,      ov::element::Type_t::u8,
            ov::element::Type_t::i8,   ov::element::Type_t::f8e4m3,  ov::element::Type_t::f8e5m2,
            ov::element::Type_t::u16,  ov::element::Type_t::i16,     ov::element::Type_t::u32,
            ov::element::Type_t::i32,  ov::element::Type_t::u64,     ov::element::Type_t::i64,
            ov::element::Type_t::bf16, ov::element::Type_t::f16,     ov::element::Type_t::f32,
            ov::element::Type_t::f64,  ov::element::Type_t::boolean, ov::element::Type_t::string,
            ov::element::Type_t::nf4,  ov::element::Type_t::f4e2m1,  ov::element::Type_t::f8e8m0,
            ov::element::Type_t::u2,   ov::element::Type_t::u3,      ov::element::Type_t::dynamic};

        if (supported_precisions.find(input_precision) == supported_precisions.end()) {
            OPENVINO_THROW_NOT_IMPLEMENTED("CPU plugin: Input image format ",
                                           input_precision,
                                           " is not supported yet...");
        }
    }

    const auto& config = orig_config;
    const std::shared_ptr<ov::Model> cloned_model = model->clone();
    Config::ModelType modelType = getModelType(model);
    DEBUG_LOG(PrintableModel(*cloned_model, "org_"));

    // update the props after the perf mode translated to configs
    // TODO: Clarify the behavior of SetConfig method. Skip eng_config or not?
    Config conf = engConfig;
    conf.applyRtInfo(cloned_model);
    conf.readProperties(config, modelType);

    Transformations transformations(cloned_model, conf);

    transformations.UpToLpt();

    calculate_streams(conf, cloned_model);

    if (!conf.cacheEncrypt || !conf.cacheDecrypt) {
        conf.cacheEncrypt = codec_xor_str;
        conf.cacheDecrypt = codec_xor_str;
    }

    transformations.PostLpt();
    transformations.Snippets();

    transformations.CpuSpecificOpSet();

    DEBUG_LOG(PrintableModel(*cloned_model, "cpu_"));

    OPENVINO_ASSERT(cloned_model->inputs().size() == model->inputs().size() &&
                        cloned_model->outputs().size() == model->outputs().size(),
                    "Input/output ports count mismatch between the original model and after the transformation! "
                    "Original model inputs count: ",
                    model->inputs().size(),
                    " after the transformations ",
                    cloned_model->inputs().size(),
                    ". Original model outputs count:",
                    model->inputs().size(),
                    " after the transformations ",
                    cloned_model->outputs().size());
    // Make output ports have the same tensor names with original model
    for (size_t idx = 0; idx < cloned_model->outputs().size(); idx++) {
        auto new_result = cloned_model->output(idx);
        auto orig_result = model->output(idx);
        new_result.get_tensor().set_names(orig_result.get_tensor().get_names());
    }

#if defined(OPENVINO_ARCH_X86_64)
    // SSE runtime check is needed for some ATOM machine, which is x86-64 but w/o SSE
    static Xbyak::util::Cpu cpu;
    if (cpu.has(Xbyak::util::Cpu::tSSE)) {
        if (conf.denormalsOptMode == Config::DenormalsOptMode::DO_On) {
            flush_to_zero(true);
            conf.DAZOn = denormals_as_zero(true);
        } else if (conf.denormalsOptMode == Config::DenormalsOptMode::DO_Off) {
            flush_to_zero(false);
            denormals_as_zero(false);
        }
    }
#endif
    store_producer_info(*cloned_model, conf);
    return std::make_shared<CompiledModel>(cloned_model, shared_from_this(), conf, false);
}

void Plugin::set_property(const ov::AnyMap& config) {
    // @todo after Legacy configuration is dropped, use some wrapper class to keep both the property and
    // "ifSetExplicitly" flag
    streamsExplicitlySetForEngine = streamsSet(config);

    engConfig.readProperties(config);
}

ov::Any Plugin::get_property(const std::string& name, const ov::AnyMap& options) const {
    if (name == ov::optimal_number_of_infer_requests) {
        const auto streams = engConfig.streamExecutorConfig.get_streams();
        return static_cast<decltype(ov::optimal_number_of_infer_requests)::value_type>(
            streams);  // ov::optimal_number_of_infer_requests has no negative values
    }
    if (name == ov::num_streams) {
        const auto streams = engConfig.streamExecutorConfig.get_streams();
        return decltype(ov::num_streams)::value_type(
            streams);  // ov::num_streams has special negative values (AUTO = -1, NUMA = -2)
    }
    if (name == ov::device::id.name()) {
        return decltype(ov::device::id)::value_type{engConfig.device_id};
    }
    if (name == ov::inference_num_threads) {
        const auto threads = engConfig.streamExecutorConfig.get_threads();
        return static_cast<decltype(ov::inference_num_threads)::value_type>(threads);
    }
    if (name == ov::enable_profiling.name()) {
        const bool perfCount = engConfig.collectPerfCounters;
        return static_cast<decltype(ov::enable_profiling)::value_type>(perfCount);
    }
    if (name == ov::hint::inference_precision) {
        return decltype(ov::hint::inference_precision)::value_type(engConfig.inferencePrecision);
    }
    if (name == ov::hint::performance_mode) {
        return engConfig.hintPerfMode;
    }
    if (name == ov::hint::enable_cpu_pinning) {
        const bool pin_value = engConfig.enableCpuPinning;
        return static_cast<decltype(ov::hint::enable_cpu_pinning)::value_type>(pin_value);
    }
    if (name == ov::hint::enable_cpu_reservation) {
        const bool reserve_value = engConfig.enableCpuReservation;
        return static_cast<decltype(ov::hint::enable_cpu_reservation)::value_type>(reserve_value);
    }
    if (name == ov::hint::scheduling_core_type) {
        const auto core_type = engConfig.schedulingCoreType;
        return core_type;
    }
    if (name == ov::hint::model_distribution_policy) {
        const auto& distribution_policy = engConfig.modelDistributionPolicy;
        return distribution_policy;
    }
    if (name == ov::hint::enable_hyper_threading) {
        const bool ht_value = engConfig.enableHyperThreading;
        return static_cast<decltype(ov::hint::enable_hyper_threading)::value_type>(ht_value);
    }
    if (name == ov::hint::num_requests) {
        return static_cast<decltype(ov::hint::num_requests)::value_type>(engConfig.hintNumRequests);
    }
    if (name == ov::hint::execution_mode) {
        return engConfig.executionMode;
    }
    if (name == ov::internal::compiled_model_runtime_properties.name()) {
        auto model_runtime_properties = ov::Any(m_compiled_model_runtime_properties);
        return decltype(ov::internal::compiled_model_runtime_properties)::value_type(
            std::move(model_runtime_properties.as<std::string>()));
    }
    if (name == ov::log::level) {
        return engConfig.logLevel;
    }
    if (name == ov::internal::compiled_model_runtime_properties_supported.name()) {
        ov::Any res = true;
        auto it = options.find(ov::internal::compiled_model_runtime_properties.name());
        if (it == options.end()) {
            res = false;
        } else {
            ov::AnyMap input_map = it->second.as<ov::AnyMap>();
            for (const auto& item : m_compiled_model_runtime_properties) {
                auto it = input_map.find(item.first);
                if (it == input_map.end()) {
                    res = false;
                    break;
                }
                const auto blob_value = it->second.as<std::string>();
                const auto runtime_value = item.second.as<std::string>();
                if (item.first == "OV_VERSION") {
                    if (!is_openvino_version_compatible(blob_value)) {
                        res = false;
                        break;
                    }
                } else if (blob_value != runtime_value) {
                    res = false;
                    break;
                }
            }
        }
        return res;
    }
    if (name == ov::internal::exclusive_async_requests.name()) {
        return engConfig.exclusiveAsyncRequests;
    }

    if (name == ov::hint::dynamic_quantization_group_size) {
        return static_cast<decltype(ov::hint::dynamic_quantization_group_size)::value_type>(
            engConfig.fcDynamicQuantizationGroupSize);
    }

    if (name == ov::hint::activations_scale_factor) {
        return static_cast<decltype(ov::hint::activations_scale_factor)::value_type>(engConfig.activationsScaleFactor);
    }

    if (name == ov::hint::kv_cache_precision) {
        return decltype(ov::hint::kv_cache_precision)::value_type(engConfig.kvCachePrecision);
    }

    if (name == ov::key_cache_precision) {
        return decltype(ov::key_cache_precision)::value_type(engConfig.keyCachePrecision);
    }

    if (name == ov::value_cache_precision) {
        return decltype(ov::value_cache_precision)::value_type(engConfig.valueCachePrecision);
    }

    if (name == ov::key_cache_group_size) {
        return static_cast<decltype(ov::key_cache_group_size)::value_type>(engConfig.keyCacheGroupSize);
    }

    if (name == ov::value_cache_group_size) {
        return decltype(ov::value_cache_group_size)::value_type(engConfig.valueCacheGroupSize);
    }

    if (name == ov::weights_path) {
        return decltype(ov::weights_path)::value_type(std::string(""));
    }

    if (name == ov::enable_weightless) {
        return decltype(ov::enable_weightless)::value_type{engConfig.enableWeightless};
    }

    if (name == ov::internal::emit_hsm_format) {
        return engConfig.exportHsmFormat;
    }

    return get_ro_property(name, options);
}

ov::Any Plugin::get_ro_property(const std::string& name, [[maybe_unused]] const ov::AnyMap& options) const {
    auto RO_property = [](const std::string& propertyName) {
        return ov::PropertyName(propertyName, ov::PropertyMutability::RO);
    };
    auto RW_property = [](const std::string& propertyName) {
        return ov::PropertyName(propertyName, ov::PropertyMutability::RW);
    };
    auto WO_property = [](const std::string& propertyName) {
        return ov::PropertyName(propertyName, ov::PropertyMutability::WO);
    };

    if (name == ov::supported_properties) {
        std::vector<ov::PropertyName> roProperties{
            RO_property(ov::supported_properties.name()),
            RO_property(ov::available_devices.name()),
            RO_property(ov::range_for_async_infer_requests.name()),
            RO_property(ov::range_for_streams.name()),
            RO_property(ov::execution_devices.name()),
            RO_property(ov::device::full_name.name()),
            RO_property(ov::device::capabilities.name()),
            RO_property(ov::device::type.name()),
            RO_property(ov::device::architecture.name()),
            RO_property(ov::compatibility_check.name()),
        };
        // the whole config is RW before model is loaded.

        std::vector<ov::PropertyName> rwProperties{RW_property(ov::num_streams.name()),
                                                   RW_property(ov::inference_num_threads.name()),
                                                   RW_property(ov::enable_profiling.name()),
                                                   RW_property(ov::hint::inference_precision.name()),
                                                   RW_property(ov::hint::performance_mode.name()),
                                                   RW_property(ov::hint::execution_mode.name()),
                                                   RW_property(ov::hint::num_requests.name()),
                                                   RW_property(ov::hint::enable_cpu_pinning.name()),
                                                   RW_property(ov::hint::enable_cpu_reservation.name()),
                                                   RW_property(ov::hint::scheduling_core_type.name()),
                                                   RW_property(ov::hint::model_distribution_policy.name()),
                                                   RW_property(ov::hint::enable_hyper_threading.name()),
                                                   RW_property(ov::device::id.name()),
                                                   RW_property(ov::intel_cpu::denormals_optimization.name()),
                                                   RW_property(ov::log::level.name()),
                                                   RW_property(ov::intel_cpu::sparse_weights_decompression_rate.name()),
                                                   RW_property(ov::intel_cpu::multi_app_thread_sync_execution.name()),
                                                   RW_property(ov::intel_cpu::enable_tensor_parallel.name()),
                                                   RW_property(ov::intel_cpu::tbb_partitioner.name()),
                                                   RW_property(ov::hint::dynamic_quantization_group_size.name()),
                                                   RW_property(ov::hint::activations_scale_factor.name()),
                                                   RW_property(ov::hint::kv_cache_precision.name()),
                                                   RW_property(ov::key_cache_precision.name()),
                                                   RW_property(ov::value_cache_precision.name()),
                                                   RW_property(ov::key_cache_group_size.name()),
                                                   RW_property(ov::value_cache_group_size.name()),
                                                   RW_property(ov::enable_weightless.name())};

        std::vector<ov::PropertyName> wo_properties{WO_property(ov::weights_path.name())};

        std::vector<ov::PropertyName> supportedProperties;
        supportedProperties.reserve(roProperties.size() + rwProperties.size() + wo_properties.size());
        supportedProperties.insert(supportedProperties.end(), roProperties.begin(), roProperties.end());
        supportedProperties.insert(supportedProperties.end(), rwProperties.begin(), rwProperties.end());
        supportedProperties.insert(supportedProperties.end(), wo_properties.begin(), wo_properties.end());

        return decltype(ov::supported_properties)::value_type(std::move(supportedProperties));
    }

    if (ov::internal::supported_properties == name) {
        return decltype(ov::internal::supported_properties)::value_type{
            ov::PropertyName{ov::internal::caching_properties.name(), ov::PropertyMutability::RO},
#if !defined(OPENVINO_ARCH_ARM) && !(defined(__APPLE__) || defined(__MACOSX))
            ov::PropertyName{ov::internal::caching_with_mmap.name(), ov::PropertyMutability::RO},
#endif
            ov::PropertyName{ov::internal::exclusive_async_requests.name(), ov::PropertyMutability::RW},
            ov::PropertyName{ov::internal::emit_hsm_format.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::internal::compiled_model_runtime_properties.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::internal::compiled_model_runtime_properties_supported.name(),
                             ov::PropertyMutability::RO}};
    }
    if (name == ov::device::full_name) {
        return decltype(ov::device::full_name)::value_type(deviceFullName);
    }
    if (name == ov::available_devices) {
        const std::vector<std::string> availableDevices = {""};
        return decltype(ov::available_devices)::value_type(availableDevices);
    }
    if (name == ov::device::capabilities) {
        std::vector<std::string> capabilities;
        if (ov::with_cpu_x86_bfloat16() || ov::with_cpu_x86_avx2_vnni_2()) {
            capabilities.emplace_back(ov::device::capability::BF16);
        }
        if (ov::with_cpu_x86_avx512_core()) {
            capabilities.emplace_back(ov::device::capability::WINOGRAD);
        }
        capabilities.emplace_back(ov::device::capability::FP32);
        if (hasHardwareSupport(ov::element::f16)) {
            capabilities.emplace_back(ov::device::capability::FP16);
        }
        capabilities.emplace_back(ov::device::capability::INT8);
        capabilities.emplace_back(ov::device::capability::BIN);
        capabilities.emplace_back(ov::device::capability::EXPORT_IMPORT);
        return decltype(ov::device::capabilities)::value_type(std::move(capabilities));
    }
    if (name == ov::range_for_async_infer_requests) {
        const std::tuple<unsigned int, unsigned int, unsigned int> range = std::make_tuple(1, 1, 1);
        return decltype(ov::range_for_async_infer_requests)::value_type(range);
    }
    if (name == ov::range_for_streams) {
        const std::tuple<unsigned int, unsigned int> range = std::make_tuple(1, parallel_get_max_threads());
        return decltype(ov::range_for_streams)::value_type(range);
    }
    if (name == ov::internal::caching_properties) {
        // One cache entry per CPU model, so that CPUs sharing a cache directory do not overwrite each other's blob and
        // a blob of a less capable CPU is not reused silently. The blob itself is not bound to the CPU model: on
        // import, only the runtime requirements stored in it decide whether it can run on the current CPU.
        // The precision and dynamic quantization hints are part of the key as well: an imported blob keeps the
        // inference precision and group size it was compiled with, so a compilation with other hints must not reuse it
        std::vector<ov::PropertyName> cachingProperties = {ov::device::full_name,
                                                           ov::hint::inference_precision,
                                                           ov::hint::execution_mode,
                                                           ov::hint::dynamic_quantization_group_size};
        return decltype(ov::internal::caching_properties)::value_type(std::move(cachingProperties));
    }
    if (name == ov::intel_cpu::denormals_optimization) {
        return static_cast<decltype(ov::intel_cpu::denormals_optimization)::value_type>(
            engConfig.denormalsOptMode == Config::DenormalsOptMode::DO_On);
    }
    if (name == ov::intel_cpu::sparse_weights_decompression_rate) {
        return static_cast<decltype(ov::intel_cpu::sparse_weights_decompression_rate)::value_type>(
            engConfig.fcSparseWeiDecompressionRate);
    }
    if (name == ov::intel_cpu::multi_app_thread_sync_execution) {
        return static_cast<decltype(ov::intel_cpu::multi_app_thread_sync_execution)::value_type>(
            engConfig.multiAppThreadSyncExecution);
    }
    if (name == ov::intel_cpu::enable_tensor_parallel) {
        return static_cast<decltype(ov::intel_cpu::enable_tensor_parallel)::value_type>(engConfig.enableTensorParallel);
    }
    if (name == ov::intel_cpu::tbb_partitioner) {
        return static_cast<decltype(ov::intel_cpu::tbb_partitioner)::value_type>(engConfig.tbbPartitioner);
    }
    if (name == ov::execution_devices) {
        return decltype(ov::execution_devices)::value_type{get_device_name()};
    }
    if (name == ov::device::type) {
        return static_cast<decltype(ov::device::type)::value_type>(ov::device::Type::INTEGRATED);
    }
    if (name == ov::device::architecture) {
#if defined(OPENVINO_ARCH_X86_64)
        return decltype(ov::device::architecture)::value_type{"intel64"};
#elif defined(OPENVINO_ARCH_X86)
        return decltype(ov::device::architecture)::value_type{"ia32"};
#elif defined(OPENVINO_ARCH_ARM)
        return decltype(ov::device::architecture)::value_type{"armhf"};
#elif defined(OPENVINO_ARCH_ARM64)
        return decltype(ov::device::architecture)::value_type{"arm64"};
#elif defined(OPENVINO_ARCH_RISCV64)
        return decltype(ov::device::architecture)::value_type{"riscv"};
#else
#    error "Undefined system processor"
#endif
    }
    if (name == ov::compatibility_check) {
        if (auto it = options.find(ov::runtime_requirements.name()); it != options.end()) {
            const auto& requirements = it->second.as<std::string>();
            if (!requirements.empty()) {
                return is_runtime_requirements_compatible(requirements) ? ov::CompatibilityCheck::SUPPORTED
                                                                        : ov::CompatibilityCheck::UNSUPPORTED;
            }
        }
        return ov::CompatibilityCheck::NOT_APPLICABLE;
    }

    OPENVINO_THROW("Cannot get unsupported property: ", name);
}

ov::SupportedOpsMap Plugin::query_model(const std::shared_ptr<const ov::Model>& model, const ov::AnyMap& config) const {
    WeightsSharing::Ptr fake_w_cache;

    OPENVINO_ASSERT(model, "Only ngraph-based models are supported!");
    Config conf = engConfig;
    Config::ModelType modelType = getModelType(model);
    conf.applyRtInfo(model);
    conf.readProperties(config, modelType);

    auto context = std::make_shared<GraphContext>(conf, fake_w_cache, false);

    auto supported = ov::get_supported_nodes(
        model,
        [&](std::shared_ptr<ov::Model>& model) {
            Transformations transformation(model, conf);
            transformation.UpToLpt();
            transformation.PostLpt();
            transformation.Snippets();
            transformation.CpuSpecificOpSet();
        },
        [&](const std::shared_ptr<ov::Node>& op) {
            std::unique_ptr<Node> ptr;
            try {
                ptr.reset(Node::factory().create(op, context));
            } catch (const ov::Exception&) {
                return false;
            }
            return true;
        });

    ov::SupportedOpsMap res;
    for (auto&& layerName : supported) {
        res.emplace(layerName, get_device_name());
    }

    return res;
}

static std::string get_origin_weights_path(const ov::AnyMap& config) {
    std::string origin_weights_path;

    if (ov::util::is_weightless_enabled(config).value_or(false)) {
        auto wp_it = config.find(ov::weights_path.name());
        if (wp_it != config.end()) {
            origin_weights_path = wp_it->second.as<std::string>();
        }
    }

    return origin_weights_path;
}

static bool get_cache_decrypt_fn(const ov::AnyMap& config, CacheDecrypt& decrypt) {
    if (auto it = config.find(ov::cache_encryption_callbacks.name()); it != config.end()) {
        const auto& encryption_callbacks = it->second.as<EncryptionCallbacks>();
        decrypt.m_decrypt_str = encryption_callbacks.decrypt;
        return true;
    } else {
        return false;
    }
}

static std::string validate_runtime_requirements(const char* base_ptr, size_t total_bytes, size_t& offset) {
    // requirements_magic
    OPENVINO_ASSERT(offset + sizeof(uint64_t) <= total_bytes,
                    "[CPU] Cannot import compiled blob: buffer underflow reading magic.");
    uint64_t requirements_magic = 0;
    std::memcpy(&requirements_magic, base_ptr + offset, sizeof(requirements_magic));
    offset += sizeof(requirements_magic);
    OPENVINO_ASSERT(requirements_magic == runtime_requirements_magic,
                    "[CPU] Cannot import compiled blob: incompatible runtime requirements magic.");

    // runtime_requirements
    OPENVINO_ASSERT(offset + sizeof(uint64_t) <= total_bytes,
                    "[CPU] Cannot import compiled blob: buffer underflow reading requirements size.");
    uint64_t reqs_size = 0;
    std::memcpy(&reqs_size, base_ptr + offset, sizeof(reqs_size));
    offset += sizeof(reqs_size);
    OPENVINO_ASSERT(reqs_size > 0 && reqs_size <= runtime_requirements_max_size && offset + reqs_size <= total_bytes,
                    "[CPU] Cannot import compiled blob: corrupted runtime requirements block.");
    std::string runtime_requirements(base_ptr + offset, static_cast<size_t>(reqs_size));
    offset += static_cast<size_t>(reqs_size);
    const auto reason = check_runtime_requirements(runtime_requirements);
    OPENVINO_ASSERT(reason.empty(),
                    "[CPU] Cannot import compiled blob: its runtime requirements are not met by this runtime or "
                    "device: ",
                    reason,
                    ".\n"
                    "  blob requirements: ",
                    runtime_requirements);
    return runtime_requirements;
}

static std::string read_header(std::istream& model_stream) {
    constexpr size_t max_header_footprint = sizeof(uint64_t) + sizeof(uint64_t) + runtime_requirements_max_size;
    std::vector<char> header_buffer(max_header_footprint);

    model_stream.read(header_buffer.data(), static_cast<std::streamsize>(max_header_footprint));
    size_t bytes_read = static_cast<size_t>(model_stream.gcount());

    OPENVINO_ASSERT(bytes_read >= (sizeof(uint64_t) + sizeof(uint64_t)),
                    "[CPU] Cannot import compiled blob: failed to read minimal requirements header.");

    size_t offset = 0;
    auto runtime_requirements = validate_runtime_requirements(header_buffer.data(), bytes_read, offset);

    // Clear stream flags in case we hit EOF while over-reading into our fixed scratch buffer
    model_stream.clear();

    std::streamoff remaining_unread_bytes = static_cast<std::streamoff>(bytes_read - offset);
    model_stream.seekg(-remaining_unread_bytes, std::ios_base::cur);
    return runtime_requirements;
}

static HsmModelDeserializer::Sections read_hsm_sections(const ov::runtime::hsm::Reader& reader,
                                                        std::shared_ptr<ov::AlignedBuffer> source_blob,
                                                        std::string& runtime_requirements) {
    HsmReaderHandler handler{std::move(source_blob)};
    HsmReaderHandler::check_manifest(reader);
    handler.read_sections(reader);
    runtime_requirements = handler.runtime_requirements.value_or(std::string{});
    return {std::move(handler.model_struct), std::move(handler.weights)};
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& model_stream, const ov::AnyMap& config) const {
    OV_ITT_SCOPE(FIRST_INFERENCE, itt::domains::ov_intel_cpu_LT, "import_model");

    CacheDecrypt decrypt{codec_xor};
    auto decrypt_from_string = get_cache_decrypt_fn(config, decrypt);
    const auto origin_weights_path = get_origin_weights_path(config);

    const auto blob_start = model_stream.tellg();
    if (auto reader = ov::runtime::hsm::Reader::open(model_stream)) {
        std::string hsm_runtime_requirements;
        HsmModelDeserializer deserializer(read_hsm_sections(*reader, nullptr, hsm_runtime_requirements),
                                          get_core(),
                                          decrypt,
                                          decrypt_from_string,
                                          origin_weights_path);
        return deserialize_model(deserializer, config, std::move(hsm_runtime_requirements));
    }

    // Not an HSM container: rewind and read the legacy layout.
    model_stream.clear();
    model_stream.seekg(blob_start);

    auto runtime_requirements = read_header(model_stream);

    ModelDeserializer deserializer(model_stream, get_core(), decrypt, decrypt_from_string, origin_weights_path);

    return deserialize_model(deserializer, config, std::move(runtime_requirements));
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& model_tensor,
                                                         const ov::AnyMap& config) const {
    OV_ITT_SCOPE(FIRST_INFERENCE, itt::domains::ov_intel_cpu_LT, "import_model");

    CacheDecrypt decrypt{codec_xor};
    auto decrypt_from_string = get_cache_decrypt_fn(config, decrypt);
    const auto origin_weights_path = get_origin_weights_path(config);

    size_t total_bytes = model_tensor.get_byte_size();

    // `const_cast` intentionally used as AlignedBuffer requires non-const pointer
    // but is used as read-only in deserializer
    auto* base_ptr = reinterpret_cast<char*>(const_cast<void*>(model_tensor.data()));

    if (auto reader = ov::runtime::hsm::Reader::open(reinterpret_cast<const std::byte*>(base_ptr), total_bytes)) {
        auto source_blob = std::make_shared<ov::SharedBuffer<ov::Tensor>>(base_ptr, total_bytes, model_tensor);
        std::string hsm_runtime_requirements;
        HsmModelDeserializer deserializer(read_hsm_sections(*reader, std::move(source_blob), hsm_runtime_requirements),
                                          get_core(),
                                          decrypt,
                                          decrypt_from_string,
                                          origin_weights_path);
        return deserialize_model(deserializer, config, std::move(hsm_runtime_requirements));
    }

    size_t offset = 0;
    auto runtime_requirements = validate_runtime_requirements(base_ptr, total_bytes, offset);
    std::shared_ptr<ov::AlignedBuffer> model_buffer =
        std::make_shared<ov::SharedBuffer<ov::Tensor>>(base_ptr + offset, total_bytes - offset, model_tensor);

    ModelDeserializer deserializer(model_buffer, get_core(), decrypt, decrypt_from_string, origin_weights_path);

    return deserialize_model(deserializer, config, std::move(runtime_requirements));
}

std::shared_ptr<ov::ICompiledModel> Plugin::deserialize_model(ModelDeserializerBase& deserializer,
                                                              const ov::AnyMap& config,
                                                              std::string runtime_requirements) const {
    std::shared_ptr<ov::Model> model;
    deserializer >> model;

    auto _config = config;
    Config conf = engConfig;
    Config::ModelType modelType = getModelType(model);
    conf.applyRtInfo(model);
    // check ov::loaded_from_cache property and erase it to avoid exception in readProperties.
    const auto& it = _config.find(ov::loaded_from_cache.name());
    bool loaded_from_cache = false;
    if (it != _config.end()) {
        loaded_from_cache = it->second.as<bool>();
        _config.erase(it);
    }
    conf.readProperties(_config, modelType);
    if (const auto ignored = apply_producer_precision(*model, conf);
        ignored.has_value() && conf.logLevel >= ov::log::Level::WARNING) {
        ov::util::LogHelper(ov::util::LOG_TYPE::_LOG_TYPE_WARNING, __FILE__, __LINE__).stream()
            << "[CPU] The requested inference precision " << ignored.value()
            << " is ignored for the imported compiled model: it was compiled for inference precision "
            << conf.inferencePrecision << ", which is used. Compile the model with the requested precision instead.";
    }
    if (const auto ignored = apply_producer_dynamic_quantization(*model, conf);
        ignored.has_value() && conf.logLevel >= ov::log::Level::WARNING) {
        ov::util::LogHelper(ov::util::LOG_TYPE::_LOG_TYPE_WARNING, __FILE__, __LINE__).stream()
            << "[CPU] The requested dynamic quantization group size " << ignored.value()
            << " is ignored for the imported compiled model: it was compiled with group size "
            << conf.fcDynamicQuantizationGroupSize
            << ", which is used. Compile the model with the requested group size instead.";
    }
    if (const auto missing = capabilities_missing_on_producer(*model);
        !missing.empty() && conf.logLevel >= ov::log::Level::WARNING) {
        auto log = ov::util::LogHelper(ov::util::LOG_TYPE::_LOG_TYPE_WARNING, __FILE__, __LINE__);
        log.stream() << "[CPU] The imported compiled model was produced on a less capable CPU (without ";
        for (size_t i = 0; i < missing.size(); ++i) {
            log.stream() << (i == 0 ? "" : ", ") << missing[i];
        }
        log.stream() << "). It runs correctly here, but may be slower than the model compiled on this CPU; "
                        "recompile the model for optimal performance.";
    }

    // import config props from caching model
    calculate_streams(conf, model, true);
    auto compiled_model = std::make_shared<CompiledModel>(model,
                                                          shared_from_this(),
                                                          conf,
                                                          loaded_from_cache,
                                                          nullptr,
                                                          std::move(runtime_requirements));
    return compiled_model;
}
}  // namespace ov::intel_cpu

using namespace ov::intel_cpu;

#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
static const ov::Version version = {CI_BUILD_NUMBER, "openvino_arm_cpu_plugin"};
#elif defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
static const ov::Version version = {CI_BUILD_NUMBER, "openvino_intel_cpu_plugin"};
#elif defined(OPENVINO_ARCH_RISCV64)
static const ov::Version version = {CI_BUILD_NUMBER, "openvino_riscv_cpu_plugin"};
#else
#    error "Undefined system processor"
#endif

OV_DEFINE_PLUGIN_CREATE_FUNCTION(Plugin, version)

// This plugin does not participate in device-name dispatch; export the probe as a stub.
OV_DEFINE_PLUGIN_ENUMERATE_STUB()
