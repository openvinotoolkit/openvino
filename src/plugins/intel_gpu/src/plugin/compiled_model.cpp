// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/compiled_model.hpp"

#include <sys/types.h>

#include "openvino/runtime/mp/collective_contract.hpp"
#include "weight_streaming.hpp"

#include <algorithm>
#include <limits>
#include <pugixml.hpp>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "data_inst.h"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/op/atan2.hpp"
#include "intel_gpu/op/swoosh.hpp"
#include "intel_gpu/plugin/async_infer_request.hpp"
#include "intel_gpu/plugin/graph.hpp"
#include "intel_gpu/plugin/hsm_writer_handler.hpp"
#include "intel_gpu/runtime/engine_configuration.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/version.hpp"
#include "openvino/frontend/manager.hpp"
#include "openvino/runtime/icore.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/plugin_config.hpp"
#include "openvino/util/memory.hpp"
#include "openvino/util/mmap_object.hpp"

namespace ov::intel_gpu {

namespace {
std::shared_ptr<ov::Model> read_custom_shape_model(const std::shared_ptr<ov::ICore>& core,
                                                 const std::string& xml) {
    try {
        return core->read_model(xml, ov::Tensor{}, true);
    } catch (const ov::Exception&) {
        // The importing Core still owns user extensions. Retry the GPU-fused
        // operations with a private frontend, without changing Core's registry.
        pugi::xml_document document;
        OPENVINO_ASSERT(document.load_buffer(xml.data(), xml.size()), "[GPU] Invalid custom shape IR");
        bool has_internal_op = false;
        for (const auto& layer : document.child("net").child("layers").children("layer")) {
            const std::string type = layer.attribute("type").value();
            has_internal_op |= (type == "Atan2" || type == "Swoosh") && std::string(layer.attribute("version").value()) == "ie_internal_opset";
        }
        if (!has_internal_op) {
            throw;
        }
    }
    ov::frontend::FrontEndManager manager;
    auto frontend = manager.load_by_framework("ir");
    OPENVINO_ASSERT(frontend, "[GPU] Custom shape inference requires the IR frontend");
    frontend->add_extension(std::make_shared<ov::OpExtension<ov::intel_gpu::op::Atan2>>());
    frontend->add_extension(std::make_shared<ov::OpExtension<ov::intel_gpu::op::Swoosh>>());
    std::istringstream stream(xml);
    return frontend->convert(frontend->load(static_cast<std::istream*>(&stream)));
}

size_t estimate_encrypted_payload_capacity(const cldnn::program& program) {
    constexpr size_t max_size = std::numeric_limits<size_t>::max();
    constexpr size_t max_overhead = 64 * 1024 * 1024;
    size_t weight_bytes = 0;
    for (const auto* node : program.get_processing_order()) {
        if (!node->is_type<cldnn::data>()) {
            continue;
        }
        const auto& data = node->as<cldnn::data>();
        const auto memory = data.get_primitive()->mem ? data.get_primitive()->mem : data.get_attached_memory_ptr();
        if (memory) {
            if (memory->size() > max_size - weight_bytes) {
                return 0;
            }
            weight_bytes += memory->size();
        }
    }
    const auto overhead = std::min(weight_bytes / 32, max_overhead);
    return overhead <= max_size - weight_bytes ? weight_bytes + overhead : 0;
}

std::shared_ptr<ov::threading::ITaskExecutor> create_task_executor(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                                   const ExecutionConfig& config) {
    if (config.get_exclusive_async_requests()) {
        // exclusive_async_requests essentially disables the streams (and hence should be checked first) => aligned with
        // the CPU behavior
        return plugin->get_executor_manager()->get_executor("GPU");
    }
    if (config.get_enable_cpu_pinning() || config.get_enable_cpu_reservation()) {
        bool enable_cpu_pinning = config.get_enable_cpu_pinning();
        bool enable_cpu_reservation = config.get_enable_cpu_reservation();
        return std::make_shared<ov::threading::CPUStreamsExecutor>(
            ov::threading::IStreamsExecutor::Config{"Intel GPU plugin executor",
                                                    config.get_num_streams(),
                                                    1,
                                                    ov::hint::SchedulingCoreType::PCORE_ONLY,
                                                    enable_cpu_reservation,
                                                    enable_cpu_pinning});
    }
    return std::make_shared<ov::threading::CPUStreamsExecutor>(ov::threading::IStreamsExecutor::Config{"Intel GPU plugin executor",
                                                                                                       config.get_num_streams(),
                                                                                                       0,
                                                                                                       ov::hint::SchedulingCoreType::ANY_CORE,
                                                                                                       false,
                                                                                                       false,
                                                                                                       false});
}
}  // namespace

CompiledModel::CompiledModel(std::shared_ptr<ov::Model> model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             RemoteContextImpl::Ptr context,
                             const ExecutionConfig& config,
                             ov::internal::WeightSharingCtxPtr weightSharingContext)
    : ov::ICompiledModel(model, plugin, context, create_task_executor(plugin, config), nullptr),
      m_context(context),
      m_config(config),
      m_wait_executor(std::make_shared<ov::threading::CPUStreamsExecutor>(
          ov::threading::IStreamsExecutor::Config{"Intel GPU plugin wait executor"})),
      m_model_name(model->get_friendly_name()),
      m_inputs(ov::ICompiledModel::inputs()),
      m_outputs(ov::ICompiledModel::outputs()),
      m_loaded_from_cache(false),
      m_weight_sharing_context(std::move(weightSharingContext)) {
    m_runtime_requirements = build_runtime_requirements(m_context->get_engine().get_device_info());
    auto graph_base = std::make_shared<Graph>(model, m_context, m_config, 0, m_weight_sharing_context);
    m_weight_sharing_source_buffers = graph_base->get_weight_sharing_source_buffers();
    for (uint16_t n = 0; n < m_config.get_num_streams(); n++) {
        auto graph = n == 0 ? graph_base : std::make_shared<Graph>(graph_base, n);
        m_graphs.push_back(graph);
    }
}

CompiledModel::CompiledModel(cldnn::BinaryInputBuffer& ib,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             RemoteContextImpl::Ptr context,
                             const ExecutionConfig& config,
                             const bool loaded_from_cache,
                             ov::internal::WeightSharingCtxPtr weightSharingContext)
    : ov::ICompiledModel(nullptr,
                         plugin,
                         context,
                         create_task_executor(plugin, config),
                         nullptr)
    , m_context(context)
    , m_config(config)
    , m_wait_executor(std::make_shared<ov::threading::CPUStreamsExecutor>(ov::threading::IStreamsExecutor::Config{"Intel GPU plugin wait executor"}))
    , m_loaded_from_cache(loaded_from_cache)
    , m_weight_sharing_context(std::move(weightSharingContext)) {
    // The compiled blob starts (after ov::CacheMode) with a magic-guarded, versioned
    // compatibility descriptor. Any rejection below throws ov::Exception;
    // So the caller (cache layer / OV EP) catches it and recompiles instead of consuming a bad blob.

    // Missing magic => blob produced by an OpenVINO build predating this feature.
    uint64_t requirements_magic = 0;
    ib >> requirements_magic;
    if (requirements_magic != runtime_requirements_magic) {
        OPENVINO_THROW("[GPU] Cannot import compiled blob: missing compatibility descriptor "
                       "(blob produced by an incompatible OpenVINO version).");
    }

    // Unknown descriptor version => on-disk contract we can't parse safely.
    uint32_t requirements_version = 0;
    ib >> requirements_version;
    if (requirements_version != runtime_requirements_version) {
        OPENVINO_THROW("[GPU] Unsupported compatibility descriptor version ", requirements_version,
                       " in compiled blob (expected ", runtime_requirements_version, ").");
    }
    ib >> m_runtime_requirements;

    // Descriptor content mismatch => blob built for a different runtime (OpenVINO version/driver).
    const auto& device_info = m_context->get_engine().get_device_info();
    if (!is_runtime_requirements_compatible(m_runtime_requirements, device_info)) {
        OPENVINO_THROW("[GPU] Cannot import compiled blob: it was built for a different runtime "
                       "configuration (OpenVINO version/driver mismatch) and cannot be executed on "
                       "this device.\n"
                       "  blob:    ", m_runtime_requirements, "\n"
                       "  current: ", build_runtime_requirements(device_info));
    }

    {
        size_t num_params = 0;
        ib >> num_params;

        for (size_t idx = 0; idx < num_params; ++idx) {
            std::string param_name;
            ib >> param_name;
            ov::element::Type param_element_type;
            std::string str_element_type;
            ib >> str_element_type;
            std::stringstream oss(str_element_type);
            oss >> param_element_type;
            ov::PartialShape param_shape;
            ib >> param_shape;
            std::unordered_set<std::string> param_names;
            size_t num_names;
            ib >> num_names;
            for (size_t i = 0; i < num_names; ++i) {
                std::string name;
                ib >> name;
                param_names.emplace(name);
            }

            // Allocate public port nodes and their shared-pointer control blocks in
            // the core runtime, so copied ports do not require the GPU library.
            auto new_param = ov::as_type_ptr<ov::op::v0::Parameter>(
                ov::op::v0::Parameter(param_element_type, param_shape).clone_with_new_inputs({}));
            new_param->set_friendly_name(param_name);
            new_param->set_element_type(param_element_type);
            new_param->output(0).get_tensor().set_names(param_names);
            new_param->validate_and_infer_types();
            m_inputs.push_back(new_param->output(0));
        }
    }

    {
        size_t num_results;
        ib >> num_results;

        for (size_t idx = 0; idx < num_results; ++idx) {
            ov::element::Type fake_element_type;
            std::string str_element_type;
            ib >> str_element_type;
            std::stringstream oss(str_element_type);
            oss >> fake_element_type;

            ov::PartialShape fake_shape;
            ib >> fake_shape;

            std::string fake_name;
            ib >> fake_name;

            std::string param_name;
            ib >> param_name;

            std::unordered_set<std::string> param_names;
            size_t num_names;
            ib >> num_names;
            for (size_t i = 0; i < num_names; ++i) {
                std::string name;
                ib >> name;
                param_names.emplace(name);
            }

            auto fake_param = ov::op::v0::Parameter(fake_element_type, fake_shape).clone_with_new_inputs({});
            fake_param->set_friendly_name(fake_name);
            fake_param->validate_and_infer_types();

            auto new_result = ov::op::v0::Result(fake_param).clone_with_new_inputs({fake_param});
            new_result->set_friendly_name(param_name);
            new_result->output(0).get_tensor().set_names(param_names);
            new_result->validate_and_infer_types();
            m_outputs.push_back(new_result->output(0));
        }
    }

    using ShapeModels = std::unordered_map<std::string, std::shared_ptr<ov::Model>>;
    auto shape_models = std::make_shared<ShapeModels>();
    ib.set_model_reader([core = plugin->get_core(), shape_models](const std::string& xml) {
        OPENVINO_ASSERT(core, "[GPU] Importing Core is not available");
        auto found = shape_models->find(xml);
        if (found == shape_models->end()) {
            found = shape_models->emplace(xml, read_custom_shape_model(core, xml)).first;
        }
        // Runtime shape inference already clones the operation before assigning
        // concrete inputs. Share only the parsed prototype and its library owners.
        return found->second;
    });
    auto graph_base = std::make_shared<Graph>(ib, context, m_config, 0);
    // Graph serialization already preserves its finalized ExecutionConfig. Propagate resolved
    // compilation options to the compiled-model config so get_property() reflects the imported graph.
    const auto kv_cache_precision = graph_base->get_config().get_kv_cache_precision();
    if (kv_cache_precision != ov::element::dynamic) {
        m_config.set_user_property({ov::hint::kv_cache_precision(kv_cache_precision)}, OptionVisibility::RELEASE);
    }
    const auto group_size = graph_base->get_config().get_dynamic_quantization_group_size();
    m_config.set_user_property({ov::hint::dynamic_quantization_group_size(group_size)}, OptionVisibility::RELEASE);
    m_config.set_user_property({ov::intel_gpu::export_hsm_format(graph_base->get_config().get_export_hsm_format())});
    for (uint16_t n = 0; n < m_config.get_num_streams(); n++) {
        auto graph = n == 0 ? graph_base : std::make_shared<Graph>(graph_base, n);
        m_graphs.push_back(graph);
    }
    m_config.set_user_property({ov::hint::model(std::shared_ptr<const ov::Model>(nullptr))});
}

std::shared_ptr<ov::IAsyncInferRequest> CompiledModel::create_infer_request() const {
    auto sync_request = create_sync_infer_request();
    auto async_infer_request = std::make_shared<AsyncInferRequest>(std::static_pointer_cast<SyncInferRequest>(sync_request),
                                                                   get_task_executor(),
                                                                   m_wait_executor,
                                                                   get_callback_executor());
    return async_infer_request;
}

// Cache blob format (ov::CacheMode is written here but consumed by Plugin::import_model):
//     [ ov::CacheMode ]
//     [ compatibility-descriptor block:
//           [ uint64 magic ][ uint32 descriptor layout version ][ descriptor string ] ]
//     [ inputs:  count + per-input  records ]
//     [ outputs: count + per-output records ]
//     [ ov::intel_gpu::Graph ]
void CompiledModel::export_model(std::ostream& model) const {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "CompiledModel::export_model");
    OPENVINO_ASSERT(!m_graphs.empty(), "[GPU] Model not loaded");

    const ov::EncryptionCallbacks encryption_callbacks = m_config.get_cache_encryption_callbacks();

    const ov::CacheMode cache_mode = m_config.get_cache_mode();
    if (m_config.get_export_hsm_format()) {
        const auto plaintext_capacity = encryption_callbacks.encrypt && cache_mode == ov::CacheMode::OPTIMIZE_SPEED &&
                                                !m_config.get_enable_weightless()
                                            ? estimate_encrypted_payload_capacity(*get_graph(0)->get_network()->get_program())
                                            : 0;
        hsm::write_model(
            model,
            cache_mode,
            m_runtime_requirements,
            [&](cldnn::BinaryOutputBuffer& output) {
                export_payload(output);
            },
            encryption_callbacks.encrypt,
            plaintext_capacity);
        return;
    }
    std::unique_ptr<cldnn::BinaryOutputBuffer> ob_ptr =
        encryption_callbacks.encrypt
            ? std::make_unique<cldnn::EncryptedBinaryOutputBuffer>(model, encryption_callbacks.encrypt)
            : std::make_unique<cldnn::BinaryOutputBuffer>(model);
    auto& ob = *ob_ptr;

    ob << cldnn::make_data(&cache_mode, sizeof(ov::CacheMode));

    // Compatibility-descriptor block (see blob format above).
    const uint64_t requirements_magic = runtime_requirements_magic;
    ob << requirements_magic;
    const uint32_t requirements_version = runtime_requirements_version;
    ob << requirements_version;
    ob << m_runtime_requirements;

    export_payload(ob);
    ob.flush();
}

void CompiledModel::export_payload(cldnn::BinaryOutputBuffer& ob) const {
    // Inputs
    {
        const auto& params = inputs();
        ob << params.size();

        for (const auto& param : params) {
            std::stringstream ss;
            ss << param.get_element_type();

            ob << param.get_node()->get_friendly_name();
            ob << ss.str();
            ob << param.get_partial_shape();
            ob << param.get_names().size();
            for (const auto& name : param.get_names()) {
                ob << name;
            }
        }
    }

    // Outputs
    {
        const auto& results = outputs();
        ob << results.size();

        for (const auto& param : results) {
            std::stringstream ss;
            ss << param.get_element_type();

            ob << ss.str();
            ob << param.get_partial_shape();
            ob << param.get_node()->get_input_node_ptr(0)->get_friendly_name();
            ob << param.get_node()->get_friendly_name();
            ob << param.get_names().size();
            for (const auto& name : param.get_names()) {
                ob << name;
            }
        }
    }

    get_graph(0)->export_model(ob);
    if (!ob.is_encrypted() && m_config.get_enable_zero_copy_cache_load()) {
        const auto pad =
            ov::util::align_padding_size(static_cast<size_t>(ov::util::get_system_page_size()), ob.get_offset());
        if (pad > 0) {
            std::vector<uint8_t> zeros(pad, 0);
            ob << cldnn::make_data(zeros.data(), zeros.size());
        }
    }
}

std::shared_ptr<const ov::Model> CompiledModel::get_runtime_model() const {
    return get_graph(0)->get_runtime_model();
}

std::string CompiledModel::build_runtime_requirements(const cldnn::device_info& info) {
    // v3 GPU compatibility descriptor: meta=<schema>;ov=<major.minor.patch>;desc=[<device props>].
    // The desc fields are the device properties that invalidate a compiled blob if changed:
    //   rt (compile-time runtime - OCL/ZE store incompatible kernel binaries), driver (owns the
    //   kernel binaries), ip (GFX IP hardware version), eus (execution units).
    std::ostringstream ss;
    ss << "meta=1.1"
       << ";ov=" << OPENVINO_VERSION_MAJOR << "." << OPENVINO_VERSION_MINOR << "." << OPENVINO_VERSION_PATCH
       << ";desc=[rt=" << cldnn::get_runtime_cache_tag()
       << ";driver=" << info.driver_version
       << ";ip=" << info.gfx_ver.major << "." << static_cast<uint32_t>(info.gfx_ver.minor) << "."
       << static_cast<uint32_t>(info.gfx_ver.revision)
       << ";eus=" << info.execution_units_count << "]";
    return ss.str();
}

bool CompiledModel::is_runtime_requirements_compatible(const std::string& requirements, const cldnn::device_info& info) {
    // v1 policy: exact match of the full, device-deterministic descriptor. Change this single
    // function to adjust the policy (e.g. OpenVINO-version-only) for both import and compatibility_check.
    return requirements == build_runtime_requirements(info);
}

const std::vector<std::shared_ptr<Graph>>& CompiledModel::get_graphs() const {
    return m_graphs;
}
std::shared_ptr<Graph> CompiledModel::get_graph(size_t n) const {
    OPENVINO_ASSERT(m_graphs.size() >= n, "[GPU] Invalid graph idx: ", n, ". Only ", m_graphs.size(), " were created");
    return m_graphs[n];
}

bool CompiledModel::needs_backing_tensor() const {
    if (m_graphs.empty()) {
        return true;
    }
    const auto& streaming = m_graphs.front()->get_network()->get_program()->get_weight_streaming();
    return streaming == nullptr || !streaming->reads_blob_file;
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    if (name == ov::supported_properties) {
        return decltype(ov::supported_properties)::value_type{
            // Metrics
            ov::PropertyName{ov::supported_properties.name(), PropertyMutability::RO},
            ov::PropertyName{ov::model_name.name(), PropertyMutability::RO},
            ov::PropertyName{ov::optimal_number_of_infer_requests.name(), PropertyMutability::RO},

            // Configs
            ov::PropertyName{ov::enable_profiling.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::enable_cpu_pinning.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::enable_cpu_reservation.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::model_priority.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::hint::host_task_priority.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::hint::queue_priority.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::hint::enable_large_allocations.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::hint::queue_throttle.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::enable_loop_unrolling.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::disable_winograd_convolution.name(), PropertyMutability::RO},
            ov::PropertyName{ov::cache_dir.name(), PropertyMutability::RO},
            ov::PropertyName{ov::cache_mode.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::performance_mode.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::execution_mode.name(), PropertyMutability::RO},
            ov::PropertyName{ov::compilation_num_threads.name(), PropertyMutability::RO},
            ov::PropertyName{ov::num_streams.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::num_requests.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::inference_precision.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::dynamic_quantization_group_size.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::activations_scale_factor.name(), PropertyMutability::RO},
            ov::PropertyName{ov::hint::kv_cache_precision.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::offload_ratio.name(), PropertyMutability::RO},
            ov::PropertyName{ov::device::id.name(), PropertyMutability::RO},
            ov::PropertyName{ov::execution_devices.name(), PropertyMutability::RO},
            ov::PropertyName{ov::runtime_requirements.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::weights_streaming_streamable_bytes.name(), PropertyMutability::RO},
            ov::PropertyName{ov::intel_gpu::weights_streaming_min_budget.name(), PropertyMutability::RO},
        };
    }
    if (name == ov::model_name) {
        return decltype(ov::model_name)::value_type {m_model_name};
    }
    if (name == ov::loaded_from_cache) {
        return decltype(ov::loaded_from_cache)::value_type {m_loaded_from_cache};
    }
    if (name == ov::optimal_number_of_infer_requests) {
        unsigned int nr = m_config.get_num_streams();
        if (m_config.get_performance_mode() != ov::hint::PerformanceMode::LATENCY) {
            nr *= 2;
        }
        return decltype(ov::optimal_number_of_infer_requests)::value_type {nr};
    }
    if (name == ov::execution_devices) {
        return decltype(ov::execution_devices)::value_type{m_context->get_device_name()};
    }
    if (name == ov::runtime_requirements) {
        return decltype(ov::runtime_requirements)::value_type{m_runtime_requirements};
    }
    if (name == ov::intel_gpu::weights_streaming_streamable_bytes) {
        const auto& program = *get_graph(0)->get_network()->get_program();
        return decltype(ov::intel_gpu::weights_streaming_streamable_bytes)::value_type{program.get_streamable_weights_bytes()};
    }
    if (name == ov::intel_gpu::weights_streaming_min_budget) {
        const auto& program = *get_graph(0)->get_network()->get_program();
        return decltype(ov::intel_gpu::weights_streaming_min_budget)::value_type{program.get_weights_streaming_min_budget()};
    }
    if (name == ov::mp::internal::cache_groups.name()) {
        return decltype(ov::mp::internal::cache_groups)::value_type{get_graph(0)->get_cache_groups(m_inputs)};
    }

    return m_config.get_property(name, OptionVisibility::RELEASE);
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "CompiledModel::create_sync_infer_request");
    OPENVINO_ASSERT(!m_graphs.empty(), "[GPU] Model not loaded");

    for (const auto& graph : m_graphs) {
        OPENVINO_ASSERT(graph != nullptr, "[GPU] Model not loaded: graph is nullptr");
        OPENVINO_ASSERT(graph->is_loaded(), "[GPU] Model not loaded: invalid graph");
    }

    return std::make_shared<SyncInferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}


void CompiledModel::release_memory() {
#ifdef ENABLE_ONEDNN_FOR_GPU
    auto capacity = dnnl::get_primitive_cache_capacity();
    dnnl::set_primitive_cache_capacity(0);
    dnnl::set_primitive_cache_capacity(capacity);
#endif
}
}  // namespace ov::intel_gpu
