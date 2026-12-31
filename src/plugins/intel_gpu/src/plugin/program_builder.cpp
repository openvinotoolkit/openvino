// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"

#include <algorithm>
#include <iterator>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/weights_prefetch.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/lstm_cell.hpp"
#include "openvino/op/lstm_sequence.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/symbolic_transformations/symbolic_optimizations.hpp"

#if defined(__linux__) || defined(__APPLE__)
#    include <dlfcn.h>
#endif

#if defined(__unix__) && !defined(__ANDROID__)
#include <malloc.h>
#endif


namespace ov::intel_gpu {

const cldnn::primitive_id ProgramBuilder::m_preProcessTag("_cldnn_input_preprocess");
const cldnn::primitive_id ProgramBuilder::m_preCustomLayerTag("_cldnn_custom_preprocess");
const cldnn::primitive_id ProgramBuilder::m_postCustomLayerTag("_cldnn_custom_postprocess");
ProgramBuilder::factories_map_t ProgramBuilder::factories_map = {};
std::mutex ProgramBuilder::m_mutex = {};

std::string layer_type_lower(const ov::Node* op) {
    std::string layerType = op->get_type_name();
    std::transform(layerType.begin(), layerType.end(), layerType.begin(),
        [](unsigned char c) -> unsigned char { return std::tolower(c); });
    return layerType;
}

std::string layer_type_name_ID(const ov::Node* op) {
    return layer_type_lower(op) + ":" + op->get_friendly_name();
}

std::string layer_type_lower(const std::shared_ptr<ov::Node>& op) {
    return layer_type_lower(op.get());
}

std::string layer_type_name_ID(const std::shared_ptr<ov::Node>& op) {
    return layer_type_name_ID(op.get());
}


ProgramBuilder::ProgramBuilder(std::shared_ptr<ov::Model> model,
                               cldnn::engine& engine,
                               const ExecutionConfig& config,
                               ExtensionContext ext_ctx,
                               ov::internal::WeightSharingCtxPtr weight_sharing_ctx) :
    ProgramBuilder(model, engine, config, std::move(ext_ctx), nullptr, nullptr, false, weight_sharing_ctx) {
}

ProgramBuilder::ProgramBuilder(std::shared_ptr<ov::Model> model, cldnn::engine& engine, const ExecutionConfig& config,
                               ExtensionContext ext_ctx,
                               std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                               std::shared_ptr<cldnn::ICompilationContext> compilation_context,
                               bool is_inner_program,
                               ov::internal::WeightSharingCtxPtr weight_sharing_ctx)
    : m_model(model)
    , m_config(config)
    , m_ext_ctx(std::move(ext_ctx))
    , m_engine(engine)
    , queryMode(false)
    , m_task_executor(task_executor)
    , m_compilation_context(compilation_context)
    , m_is_inner_program(is_inner_program) {
    // Remember weight sharing context for the program builder, so that it can be used to share weights across multiple compiled models
    m_weight_sharing_ctx = weight_sharing_ctx;

    // Constant GPU uploads use the engine before cldnn::program ctor syncs config to the engine.
    m_engine.set_enable_large_allocations(m_config.get_enable_large_allocations());

    if (m_task_executor == nullptr) {
        m_task_executor = cldnn::program::make_task_executor(m_config);
    }

    if (m_compilation_context == nullptr) {
        m_compilation_context = cldnn::program::make_compilation_context(m_config);
    }
    // locate global custom kernel config
    // and auto-load kernels from it
#ifdef _WIN32
    CHAR mpath[MAX_PATH + 1];
    HMODULE nModule;
    GetModuleHandleEx(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        (LPCSTR)CustomLayer::LoadFromFile,
        &nModule);
    GetModuleFileName(nModule, mpath, sizeof(mpath));
#elif defined(__linux__) || defined(__APPLE__)
    Dl_info dl_info;
    dladdr(reinterpret_cast<void *>(CustomLayer::LoadFromFile), &dl_info);
    const char* mpath = dl_info.dli_fname;
#else
#error "Intel GPU plugin: unknown target system"
#endif
    std::string configFile(mpath);
    std::size_t dir_split_pos = configFile.find_last_of("/\\");
    std::string config_path;

    if (dir_split_pos != std::string::npos) {
        // path contains directory
        config_path = configFile.substr(0, dir_split_pos);
    }
    config_path += "/cldnn_global_custom_kernels/cldnn_global_custom_kernels.xml";

    CustomLayer::LoadFromFile(config_path, m_custom_layers, true);
    auto custom_layers_config = m_config.get_config_file();
    CustomLayer::LoadFromFile(custom_layers_config, m_custom_layers, custom_layers_config.empty());

    // Run symbolic shape propagation because GPU plugin relies on this information. (currently, for binary_mul_inplace)
    ov::pass::SymbolicPropagation().run_on_model(model);

    auto ops = model->get_ordered_ops();

    GPU_DEBUG_LOG << "Build model name: " << m_model->get_name() << " friendly name: " << m_model->get_friendly_name() << std::endl;
    m_program = build(ops, is_inner_program);
}

ProgramBuilder::ProgramBuilder(cldnn::engine& engine, const ExecutionConfig& config, ExtensionContext ext_ctx)
        : m_config(config)
        , m_ext_ctx(std::move(ext_ctx))
        , m_engine(engine)
        , queryMode(false) {
    m_task_executor = cldnn::program::make_task_executor(m_config);
}

std::shared_ptr<cldnn::program> ProgramBuilder::get_compiled_program() const {
    return m_program;
}

void ProgramBuilder::prepare_build() {
    m_topology.reset(new cldnn::topology());
}

void ProgramBuilder::cleanup_build() {
    m_topology.reset();
    m_constant_staging.reset();
#if defined(OPENVINO_GNU_LIBC) && !defined(__ANDROID__)
    //  NOTE: In linux, without malloc_trim, an amount of the memory used by compilation is not being returned to system thought they are freed.
    //  (It is at least 500 MB when we perform parallel compilation)
    //  It is observed that freeing the memory manually with malloc_trim saves significant amount of the memory.
    //  Also, this is not happening in Windows.
    //  So, added malloc_trim for linux build until we figure out a better solution.
    malloc_trim(0);
#endif
}

std::shared_ptr<cldnn::program> ProgramBuilder::build(const std::vector<std::shared_ptr<ov::Node>>& ops, bool is_inner_program) {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "ProgramBuilder::build");

    prepare_build();
    {
        GPU_DEBUG_DEFINE_MEM_LOGGER("CreateSingleLayerPrimitives");
        // Attached constants are read, and prefetched, in program::transfer_memory_to_device()
        std::vector<std::shared_ptr<ov::Node>> prefetched_ops;
        if (m_config.get_offload_ratio() == 0) {
            std::copy_if(ops.begin(), ops.end(), std::back_inserter(prefetched_ops), [this](const std::shared_ptr<ov::Node>& op) {
                const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op);
                return constant && !attaches_constant(*constant);
            });
        }
        ov::util::OrderedPrefetchScheduler weights_prefetch(prefetched_ops);
        for (const auto& op : ops) {
            weights_prefetch.acquire(*op);
            CreateSingleLayerPrimitive(op);
            weights_prefetch.release(*op);
        }
    }

    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "ProgramBuilder::CreateProgram");
    cldnn::program::ptr program;
    try {
        program = cldnn::program::build_program(m_engine,
                                                std::move(m_topology),
                                                m_config,
                                                get_task_executor(),
                                                get_compilation_context(),
                                                false,
                                                false,
                                                is_inner_program);
    } catch (std::exception& e) {
        OPENVINO_ASSERT(false, "[GPU] ProgramBuilder build failed!\n", e.what());
    }
    cleanup_build();

    return program;
}

bool ProgramBuilder::is_op_supported(const std::shared_ptr<ov::Node>& op) {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "ProgramBuilder::is_op_supported");
    try {
        // Query mode disables checks that input primitives are created,
        // as is_op_supported method is called for each operation separately
        // So we just ensure that inputs count is valid for given operation
        EnableQueryMode();
        // Creating topology object for each operation is supposed to be more time-consuming than
        // simple check by op type, but it has 2 big advantages:
        // 1. Code reuse. We don't need to have separate white-list of supported operations or
        //    add any ugly macro/templates to apply single function to multiple cases.
        // 2. We also check parameters of each operation, which means we have more
        //    reliable results of QueryNetwork call.
        prepare_build();
        if (!data_types_are_supported(op.get())) {
            return false;
        }

        CreateSingleLayerPrimitive(op);
        cleanup_build();
        DisableQueryMode();
    } catch (std::exception&) {
        // Exception means that an operation or some of it's parameters are not supported
        cleanup_build();
        return false;
    }

    return true;
}

void ProgramBuilder::CreateSingleLayerPrimitive(const std::shared_ptr<ov::Node>& op) {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "ProgramBuilder::CreateSingleLayerPrimitive");
    GPU_DEBUG_LOG << "Process " << "op::" << op->get_type_info().version_id << "::" << op->get_type_name() << " operation "
                  << "(friendly_name=" << op->get_friendly_name() << ")" << std::endl;

    const auto customLayer = m_custom_layers.find(op->get_type_name());
    if (customLayer != m_custom_layers.end()) {
        CreateCustomOp(*this, op, customLayer->second);
        return;
    }

    const auto& ext_registry = m_ext_ctx.registry;
    bool is_created = false;
    const ov::NodeTypeInfo* op_type_info = &op->get_type_info();
    while (op_type_info != nullptr) {
        auto factory_it = factories_map.find(*op_type_info);
        if (factory_it != factories_map.end()) {
            // The factory was found only through the parent chain: the operation derives from a built-in operation. If a
            // runtime extension provides a kernel for the exact type, running the inherited built-in implementation would
            // silently give the extension operation the semantics of its ancestor.
            if (op_type_info != &op->get_type_info() && ext_registry && ext_registry->find_provider(op->get_type_info())) {
                OPENVINO_THROW("Operation: ",
                               op->get_friendly_name(),
                               " of type ",
                               op->get_type_name(),
                               "(",
                               op->get_type_info().version_id,
                               ") derives from built-in operation ",
                               op_type_info->name,
                               " and has a runtime extension kernel provider. Extension operations must derive directly from "
                               "ov::op::Op, otherwise the built-in implementation would be used instead of the provider");
            }
            factory_it->second(*this, op);
            is_created = true;
            break;
        }
        op_type_info = op_type_info->parent;
    }

    if (!is_created) {
        // Built-in factories take precedence: a runtime extension kernel provider is only used for operations that have no
        // built-in factory (extension-defined operations). A provider registered for an OpenVINO operation type is never
        // reached; such an operation has to be rewritten into an extension operation by a plugin pass instead.
        if (ext_registry) {
            if (const auto conflict = ext_registry->conflict_error(op->get_type_info()); !conflict.empty()) {
                OPENVINO_THROW("Operation: ", op->get_friendly_name(), " of type ", op->get_type_name(), ": ", conflict);
            }
            if (auto provider = ext_registry->find_provider(op->get_type_info())) {
                CreateExternalOp(*this, op, provider);
                return;
            }
        }
        OPENVINO_THROW("Operation: ",
                       op->get_friendly_name(),
                       " of type ",
                       op->get_type_name(),
                       "(",
                       op->get_type_info().version_id,
                       ") is not supported",
                       (m_ext_ctx.error.empty()
                            ? std::string{}
                            : " (runtime extension binding failed: " + m_ext_ctx.error + ")"));
    }
}

std::vector<cldnn::input_info> ProgramBuilder::GetInputInfo(const std::shared_ptr<ov::Node>& op) const {
    if (!op) {
        return {};
    }

    // Currently multiple outputs are supported only in the dynamic shape case,
    // So the output index of the dependency is not processed
    std::vector<cldnn::input_info> inputInfo;
    for (size_t i = 0; i < op->get_input_size(); i++) {
        auto* prevOp = op->get_input_node_ptr(i);
        std::string prevName = layer_type_name_ID(prevOp);
        // Note: Currently Split/Variadic Split are divided to multiple crops
        // LSTMCell contains its own body network, and each output has a unique pid
        // But there is no need to maintain output port index for the next node e.g. Result
        bool is_legacy_multiple_outputs = !use_new_shape_infer()
                                          || ov::is_type<ov::op::v1::Split>(prevOp)
                                          || ov::is_type<ov::op::v1::VariadicSplit>(prevOp)
                                          || ov::is_type<ov::op::v4::LSTMCell>(prevOp);

        // Custom op need to maintain output port index for multiple outputs.
        if (m_custom_layers.find(prevOp->get_type_name()) != m_custom_layers.end()) {
            is_legacy_multiple_outputs = false;
        }

        // Runtime extension operations always maintain the output port index. query_model finalizes the configuration
        // before the plugin passes run, so an operation created by an extension pass is not known to it yet.
        if (m_ext_ctx.registry && m_ext_ctx.registry->find_provider(prevOp->get_type_info())) {
            is_legacy_multiple_outputs = false;
        }

        if (prevOp->get_output_size() > 1 && is_legacy_multiple_outputs) {
            prevName += ".out" + std::to_string(op->get_input_source_output(i).get_index());
        }

        if (ov::is_type<op::Placeholder>(prevOp)) {
            inputInfo.push_back(cldnn::input_info{});
            continue;
        }
        if (!queryMode) {
            if (primitive_ids.find(prevName) == primitive_ids.end()) {
                OPENVINO_THROW("Input ", prevName, " hasn't been found in primitive_ids map");
            }
            inputInfo.push_back(
                cldnn::input_info(primitive_ids.at(prevName), is_legacy_multiple_outputs ? 0: static_cast<int>(op->get_input_source_output(i).get_index())));
        } else {
            inputInfo.push_back(cldnn::input_info(prevName, is_legacy_multiple_outputs ? 0 : static_cast<int>(op->get_input_source_output(i).get_index())));
        }
    }
    return inputInfo;
}

void ProgramBuilder::init_profile_info(const cldnn::primitive& prim) {
    perfMap[prim.id].first = prim.id;
    auto& perfEntry = perfMap[prim.id].second;
    perfEntry.layerType = prim.origin_op_type_name;
    perfEntry.status = ov::ProfilingInfo::Status::EXECUTED;
    perfEntry.cpu_uSec = perfEntry.realTime_uSec = 0;
    perfEntry.isCPU = false;
    perfEntry.parentPrimitive = prim.origin_op_name;
}

void ProgramBuilder::add_primitive(const ov::Node& op, std::shared_ptr<cldnn::primitive> prim, std::vector<std::string> aliases) {
    OPENVINO_ASSERT(m_topology != nullptr, "[GPU] Invalid ProgramBuilder builder state: topology is nullptr");

    prim->origin_op_name = op.get_friendly_name();
    prim->origin_op_type_name = op.get_type_name();
    prim->is_shape_of_subgraph_root = op.get_rt_info().count("gpu_shape_of_subgraph_root") != 0;

    if (this->m_config.get_enable_weightless()) {
        if (auto* data_prim = dynamic_cast<cldnn::data*>(prim.get())) {
            auto rt_info = op.get_rt_info();

            auto weightless_cache_attr = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
            if (weightless_cache_attr != rt_info.end()) {
                auto& attr = weightless_cache_attr->second.as<ov::WeightlessCacheAttribute>();
                data_prim->cache_info->set_constant_info(attr.bin_offset,
                                                         attr.original_size,
                                                         attr.original_dtype,
                                                         op.get_output_element_type(0),
                                                         op.get_output_shape(0));
            }
        }
    }

    bool should_profile = prim->type != cldnn::mutable_data::type_id() &&
                          prim->type != cldnn::data::type_id();

    auto prim_id = prim->id;
    auto id = layer_type_name_ID(&op);
    primitive_ids[id] = prim_id;

    bool multi_output_case = ends_with(prim_id, ".out0") && prim_id.length() > 5 && prim_id.substr(0, prim_id.length() - 5) == id;
    if (id != prim_id) {
        primitive_ids[prim_id] = prim_id;

        if (!multi_output_case) {
            prim->origin_op_type_name = prim->type_string();
        }
    }

    if (this->m_config.get_enable_profiling() && should_profile) {
        profiling_ids.push_back(prim_id);
        init_profile_info(*prim);
    }

    for (auto& alias : aliases) {
        primitive_ids[alias] = prim_id;
    }

    m_topology->add_primitive(prim);
}

int64_t ProgramBuilder::get_parameter_index(const std::shared_ptr<ov::op::v0::Parameter>& parameter) const {
    return m_model->get_parameter_index(parameter);
}

int64_t ProgramBuilder::get_result_index(const ov::Output<ov::Node>& value) const {
    return  m_model->get_result_index(value);
}

int64_t ProgramBuilder::get_result_index(const ov::Output<const ov::Node>& value) const {
    return m_model->get_result_index(value);
}

void ProgramBuilder::register_weight_sharing_source_buffer(std::shared_ptr<ov::AlignedBuffer> source) {
    m_weight_sharing_source_buffers.insert(source);
}

bool ProgramBuilder::uploads_constants_to_device() const {
    return m_engine.keeps_constants_in_device_memory() && m_engine.get_device_info().dev_type == cldnn::device_type::discrete_gpu;
}

bool ProgramBuilder::attaches_constant(const ov::op::v0::Constant& op) const {
    const auto& type = op.get_output_element_type(0);
    return uploads_constants_to_device() && type == ov::element::Type(cldnn::element_type_to_data_type(type));
}

void validate_inputs_count(const std::shared_ptr<ov::Node>& op, std::vector<size_t> valid_inputs_count) {
    for (auto ic : valid_inputs_count) {
        if (op->get_input_size() == ic) {
            return;
        }
    }

    OPENVINO_THROW("Invalid inputs count (", op->get_input_size(), ") in ",
                   op->get_friendly_name(), " (", op->get_type_name(),
                   " ", op->get_type_info().version_id, ")");
}

}  // namespace ov::intel_gpu
