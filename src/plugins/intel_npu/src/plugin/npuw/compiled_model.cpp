// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "compiled_model.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "accuracy/comparator.hpp"
#include "attn/attn_subgraph.hpp"
#include "flux2_compiled_model.hpp"
#include "gqa_compiled_model.hpp"
#include "import_properties.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "just_sync_infer_request.hpp"
#include "logging.hpp"
#include "moe/moe_subgraph.hpp"
#include "npuw_transformations/strip_noop_gather_ids_reshape.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/device_id_parser.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/common_util.hpp"
#include "orc/schema_npuw.hpp"
#include "pa_compiled_model.hpp"
#include "partitioning/patterns/opt.hpp"
#include "pipelines/kokoro/kokoro_compiled_model.hpp"
#include "pipelines/vision_merger/vision_merger_compiled_model.hpp"
#include "plugin.hpp"
#include "serialization.hpp"
#include "unfold_sync_infer_request.hpp"
#include "util.hpp"
#include "v1/elements/accuracy_checked.hpp"
#include "v1/elements/batched.hpp"
#include "v1/elements/failsafe.hpp"

// required for get_properties_per_device()
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npuw_private_properties.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "llm_compiled_model.hpp"
#include "openvino/core/descriptor/tensor.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/device_id_parser.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/file_util.hpp"
#include "partitioning/patterns/sdpa.hpp"
#include "transformations/convert_precision.hpp"

namespace {
using ov::npuw::import_props::drop_refused_properties;
using ov::npuw::import_props::drop_unapplied_runtime_options;
using ov::npuw::import_props::drop_unsupported_runtime_options;
using ov::npuw::import_props::get_compile_time_properties;
using ov::npuw::import_props::get_plugin_defaults;
using ov::npuw::import_props::make_exported_properties;
using ov::npuw::import_props::merge_import_properties;
using ov::npuw::import_props::pair_disabled_profiling;

std::string canonical_device_name(const std::string& device_name) {
    const auto dot_pos = device_name.find('.');
    return dot_pos == std::string::npos ? device_name : device_name.substr(0, dot_pos);
}

void pre_load_transform(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& props);

void split_properties(const ov::AnyMap& properties,
                      ov::AnyMap& npu_plugin_properties,
                      ov::AnyMap& npuw_path_properties) {
    for (auto it = properties.begin(); it != properties.end(); ++it) {
        if (it->first.find("NPUW") != it->first.npos) {
            npuw_path_properties.insert(*it);
        } else {
            npu_plugin_properties.insert(*it);
        }
    }
}

std::map<std::string, std::string> any_copy(const ov::AnyMap& params) {
    std::map<std::string, std::string> result;
    for (auto&& value : params) {
        result.emplace(value.first, value.second.as<std::string>());
    }
    return result;
}

bool can_use_weightless_flow(const ::intel_npu::Config& config) {
    return config.get<::intel_npu::NPUW_FOLD>() || !config.get<::intel_npu::NPUW_FOLD_ONLY>().empty() ||
           config.get<::intel_npu::NPUW_CWAI>();
}

bool should_use_weightless_flow(const ov::AnyMap& non_npuw_props,
                                const ::intel_npu::Config& config,
                                const std::unordered_map<const void*, std::size_t>& const_to_offset) {
    if (!can_use_weightless_flow(config)) {
        return false;
    }

    bool is_weightless = true;
    if (auto it = non_npuw_props.find(ov::enable_weightless.name()); it != non_npuw_props.end()) {
        is_weightless = it->second.as<bool>();
    } else if (auto it = non_npuw_props.find(ov::cache_mode.name());
               it != non_npuw_props.end() && it->second.as<ov::CacheMode>() == ov::CacheMode::OPTIMIZE_SPEED) {
        is_weightless = false;
    }

    // Weightless serialization is only valid when WAI metadata was generated.
    if (is_weightless && const_to_offset.empty()) {
        is_weightless = false;
    }

    return is_weightless;
}

ov::npuw::s11n::ImportWeightsContext make_weightless_import_weights_ctx(const ov::AnyMap& properties,
                                                                        const ov::npuw::s11n::BF16Cache& bf16_consts) {
    using namespace ov::npuw::s11n;

    std::string weights_path;
    ImportWeightsContext::ConstsCache consts_cache;
    ov::FileHandleProvider handle_provider = nullptr;
    if (const auto handle_it = properties.find(ov::intel_npu::npuw::weights_handle_provider.name());
        handle_it != properties.end()) {
        if (handle_it->second.is<ov::FileHandleProvider>()) {
            handle_provider = handle_it->second.as<ov::FileHandleProvider>();
        } else {
            LOG_WARN("WEIGHTS_HANDLE_PROVIDER property is present but is not a FileHandleProvider; falling back to "
                     "other weightless import sources");
        }
    }
    if (!handle_provider && properties.find(ov::weights_path.name()) != properties.end()) {
        weights_path = properties.at(ov::weights_path.name()).as<std::string>();
        NPUW_ASSERT(!weights_path.empty() &&
                    "Empty weights_path. Please provide WEIGHTS_PATH or MODEL_PTR in the configuration.");
    } else if (!handle_provider && properties.find(ov::hint::model.name()) != properties.end()) {
        auto model_ptr = std::const_pointer_cast<ov::Model>(
                             properties.at(ov::hint::model.name()).as<std::shared_ptr<const ov::Model>>())
                             ->clone();
        NPUW_ASSERT(model_ptr &&
                    "Empty model passed in MODEL_PTR. Please provide WEIGHTS_PATH or MODEL_PTR in the configuration.");
        pre_load_transform(model_ptr, {});
        for (const auto& node : model_ptr->get_ordered_ops()) {
            if (!ov::op::util::is_constant(node)) {
                continue;
            }

            const auto& c = std::static_pointer_cast<ov::op::v0::Constant>(node);
            std::optional<ov::weight_sharing::WeightOriginMetaData> origin_metadata =
                ov::weight_sharing::Extension::get_constant_origin(*c);
            if (!origin_metadata) {
                continue;
            }
            // Here `c->get_byte_size()` and `origin_metadata->m_size` are not always equal.
            // Example: the ONNX frontend marks constants of a model without external data with original_size = 0
            // (src/frontends/onnx/frontend/src/frontend.cpp:117-123).
            // The constant is then cached as {idx, 0}, but serialization.cpp:407 and lazy_tensor.cpp:169 look up
            //{idx, <byte size>}. A weightless import with MODEL_PTR fails with "Couldn't find Constant in cache!".
            consts_cache[{origin_metadata->m_offset, c->get_byte_size()}] = node;
        }
    } else if (!handle_provider) {
        NPUW_ASSERT(false && "Blob is weightless but no WEIGHTS_PATH nor MODEL_PTR property is provided!");
    }

    WeightsPtr weights = nullptr;
    std::shared_ptr<ov::MappedMemory> mapped_memory;
    if (handle_provider) {
        mapped_memory = mmap_weights(handle_provider);
    } else if (!weights_path.empty()) {
        mapped_memory = ov::load_mmap_object(ov::util::make_path(weights_path));
    }
    if (mapped_memory) {
        weights = std::make_shared<Weights>(mapped_memory->data(), mapped_memory->size(), mapped_memory);
    }

    return {true, weights, weights_path, consts_cache, bf16_consts, handle_provider};
}

ov::npuw::s11n::ImportWeightsContext make_import_weights_ctx(const ov::AnyMap& properties,
                                                             bool is_weightless,
                                                             const ov::npuw::s11n::BF16Cache& bf16_consts) {
    if (is_weightless) {
        return make_weightless_import_weights_ctx(properties, bf16_consts);
    }
    ov::npuw::s11n::ImportWeightsContext ctx;
    ctx.is_weightless = false;
    ctx.bf16_consts = bf16_consts;
    return ctx;
}

std::function<std::string(const std::string&)> get_encrypt_callback(const ov::AnyMap& properties) {
    if (auto it = properties.find(ov::cache_encryption_callbacks.name()); it != properties.end()) {
        return it->second.as<ov::EncryptionCallbacks>().encrypt;
    }
    return {};
}

std::function<std::string(const std::string&)> get_decrypt_callback_or_throw(const ov::AnyMap& properties) {
    if (auto it = properties.find(ov::cache_encryption_callbacks.name()); it != properties.end()) {
        if (const auto decrypt = it->second.as<ov::EncryptionCallbacks>().decrypt) {
            return decrypt;
        }
    }
    OPENVINO_THROW("Blob is encrypted, but no decryption callback was provided");
}

std::set<std::string> device_list_to_set(const std::string& device_list) {
    std::set<std::string> result;
    if (!device_list.empty()) {
        const auto devices = ov::DeviceIDParser::get_hetero_devices(device_list);
        for (auto&& d : devices) {
            result.insert(std::move(d));
        }
    }
    return result;
}

void validate_closure_metadata_sizes(std::size_t closure_size,
                                     std::size_t lazy_closure_size,
                                     std::size_t is_remote_size,
                                     std::size_t closure_uid_size,
                                     std::size_t scales_size,
                                     std::size_t zerops_size) {
    NPUW_ASSERT(lazy_closure_size == closure_size &&
                "Malformed ORC blob: lazy_closure size does not match closure size");
    NPUW_ASSERT(is_remote_size == closure_size && "Malformed ORC blob: is_remote size does not match closure size");
    NPUW_ASSERT(closure_uid_size == closure_size && "Malformed ORC blob: closure_uid size does not match closure size");
    // Quantization metadata is optional, but when present it is indexed by closure index
    const bool has_quant_metadata = scales_size != 0 || zerops_size != 0;
    NPUW_ASSERT((!has_quant_metadata || scales_size == closure_size) &&
                "Malformed ORC blob: scales size does not match closure size");
    NPUW_ASSERT((!has_quant_metadata || zerops_size == closure_size) &&
                "Malformed ORC blob: zerops size does not match closure size");
}

std::shared_ptr<ov::weight_sharing::Context> extract_model_sharing_context(ov::AnyMap& config) {
    if (auto it = config.find(ov::internal::model_sharing_context.name()); it != config.end()) {
        return it->second.as<std::shared_ptr<ov::weight_sharing::Context>>();
    }
    return nullptr;
}
}  // anonymous namespace

namespace ov {
namespace npuw {

namespace {
ov::AnyMap make_submodel_import_config(const std::string& device,
                                       const ::intel_npu::Config& cfg,
                                       const ov::npuw::DeviceProperties& import_devices = {},
                                       const std::unordered_set<std::string>& compile_time_properties = {}) {
    // import_devices holds the saved and import-time properties, filtered per device
    ov::AnyMap import_config;
    auto it = import_devices.find(device);
    if (it != import_devices.end()) {
        import_config = it->second;
    }
    ov::npuw::import_props::erase_top_level_properties(import_config);
    // Only for the NPU: another plugin may read a property of the same name on import
    if (ov::npuw::util::starts_with(device, "NPU")) {
        ov::npuw::import_props::erase_compile_time_properties(import_config, compile_time_properties);
    }
    if (ov::npuw::util::starts_with(device, "NPU") && cfg.get<::intel_npu::NPUW_UNFOLD_IREQS>()) {
        import_config["NPU_RUN_INFERENCES_SEQUENTIALLY"] = "YES";
    }
    return import_config;
}

ov::npuw::DeviceProperties get_properties_per_device(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                     const std::string& device_priorities,
                                                     const ov::AnyMap& properties) {
    auto core = plugin->get_core();
    auto device_names = ov::DeviceIDParser::get_hetero_devices(device_priorities);
    DeviceProperties device_properties;
    for (const auto& device_name : device_names) {
        auto properties_it = device_properties.find(device_name);
        if (device_properties.end() == properties_it) {
            device_properties[device_name] = core->get_supported_property(device_name, properties);

            // Do extra handling for the private NPU options
            if (ov::npuw::util::starts_with(device_name, "NPU")) {
                for (auto&& opt : properties) {
                    if (ov::npuw::util::starts_with(opt.first, "NPU")) {
                        device_properties[device_name][opt.first] = opt.second;
                    }
                }
            }  // if(NPU)
        }
    }
    return device_properties;
}

// The device each model of a subgraph was actually compiled on. The main (un-suffixed) model wins over the sub-models
// some compile executors (MoE) build, which are only a fallback for when the main model is never compiled. The first
// recorded device of each kind is kept.
class CompileDeviceRecord {
public:
    void record(const std::string& profile_suffix, const std::string& device) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto& slot = profile_suffix.empty() ? m_main : m_sub;
        if (slot.empty()) {
            slot = device;
        }
    }

    // The main model's device, else any sub-model's device, else the given last resort (the first candidate)
    std::string resolve(const std::string& last_resort) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return !m_main.empty() ? m_main : !m_sub.empty() ? m_sub : last_resort;
    }

private:
    mutable std::mutex m_mutex;
    std::string m_main;
    std::string m_sub;
};

// Query the properties for each of the given devices. A device which can't be queried is skipped
// (with a warning), so this never throws. The first result is kept for a repeated device.
ov::npuw::DeviceProperties get_import_properties_per_device(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                            const std::vector<std::string>& devices,
                                                            const ov::AnyMap& properties) {
    return ov::npuw::import_props::query_devices_for_import(devices, [&](const std::string& device) {
        // get_properties_per_device() needs the core, a plugin without one can't be queried
        OPENVINO_ASSERT(plugin->get_core() != nullptr, "The plugin has no core to query the devices");
        return get_properties_per_device(plugin, device, properties);
    });
}
}  // anonymous namespace
}  // namespace npuw

std::string ov::npuw::CompiledModel::offline_target_warning(const std::string& device, const std::string& platform) {
    const auto dot = device.find('.');
    if (dot == std::string::npos) {
        return {};
    }
    const auto id = device.substr(dot + 1);
    // An architecture id is digits, where 'X' stands for any digit of a whole family (NPU.40XX)
    const auto is_device_version_symbol = [](unsigned char c) {
        return std::isdigit(c) != 0 || c == 'X' || c == 'x';
    };
    // Only architecture-like ids (NPU.4000, NPU.5010) are comparable to a platform; small ids are device indices
    if (id.size() < 4 || !std::all_of(id.begin(), id.end(), is_device_version_symbol)) {
        return {};
    }
    std::string platform_digits;
    std::copy_if(platform.begin(), platform.end(), std::back_inserter(platform_digits), [](unsigned char c) {
        return std::isdigit(c) != 0;  // "NPU5010" -> "5010"; the platform itself is never a pattern
    });
    if (platform_digits.size() < 4 || platform_digits.size() != id.size()) {
        return {};
    }
    const bool same_architecture = std::equal(id.begin(), id.end(), platform_digits.begin(), [](char dev, char plat) {
        return dev == 'X' || dev == 'x' || dev == plat;
    });
    if (same_architecture) {
        return {};
    }
    return "device \"" + device + "\" differs from NPU_PLATFORM=" + platform +
           ": an offline compile targets the platform, not the device name, so the blob is recorded for \"" + device +
           "\" but was built for " + platform +
           ". Importing it needs that device; pin the subgraphs with "
           "NPUW_SUBMODEL_DEVICE or list the matching device first in NPUW_DEVICES.";
}

std::size_t ov::npuw::CompiledModel::find_device_index(const std::vector<std::string>& devices,
                                                       const std::string& device_name,
                                                       bool exact_first) {
    // A recorded selector prefers the exact name so that e.g. NPU.4000 and NPU.5010 stay distinguishable. A device
    // reported by the runtime is always "NPU.0", which says nothing about the selector: only the canonical
    // (un-indexed) name is matched for it.
    auto it = exact_first ? std::find(devices.begin(), devices.end(), device_name) : devices.end();
    if (it == devices.end()) {
        const auto canonical_name = canonical_device_name(device_name);
        it = std::find_if(devices.begin(), devices.end(), [&](const std::string& candidate) {
            return canonical_device_name(candidate) == canonical_name;
        });
    }
    if (it == devices.end()) {
        std::string list;
        for (const auto& d : devices) {
            list += (list.empty() ? "" : ",") + d;
        }
        OPENVINO_THROW("NPUW: cannot serialize a submodel for device \"",
                       device_name,
                       "\": it is not listed in NPUW_DEVICES (",
                       list,
                       ")");
    }
    return static_cast<std::size_t>(it - devices.begin());
}
}  // namespace ov

namespace {
template <typename T>
auto cfg_get(const ov::AnyMap& properties) -> typename T::ValueType {
    const auto& opt_name = std::string(T::key());
    if (properties.count(opt_name)) {
        return properties.at(opt_name).as<typename T::ValueType>();
    }
    return T::defaultValue();
}

void pre_load_transform(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& props) {
    ov::pass::ConvertPrecision(ov::element::bf16, ov::element::f16).run_on_model(model);

    if (cfg_get<::intel_npu::NPUW_HOST_GATHER>(props)) {
        ov::npuw::StripNoopGatherIdsReshape().run_on_model(model);
    }

    if (cfg_get<::intel_npu::NPUW_FOLD>(props) && cfg_get<::intel_npu::NPUW_FUNCALL_FOR_ALL>(props)) {
        // If there's folding enabled AND non-repeating graphs are forced to be
        // functions, do extra lifting for gather (if any)
        ov::pass::GraphRewrite rewr;
        rewr.add_matcher<ov::npuw::patterns::opt::DQLiftGatherAsymCW>();
        rewr.add_matcher<ov::npuw::patterns::opt::DQLiftGatherSymCW>();
        rewr.add_matcher<ov::npuw::patterns::opt::DQLiftGatherSymGQ>();
        rewr.add_matcher<ov::npuw::patterns::opt::DQLiftGatherCW>();
        rewr.run_on_model(model);
    }

    if (cfg_get<::intel_npu::NPUW_FOLD>(props)) {
        // Having folding enabled assumes Scalar bank matching,
        // make this procedure a little bit more reliable by untangling
        // the excess tiny Const connections
        ov::npuw::patterns::opt::untangleConst(model);
    }

    ov::npuw::patterns::opt::untangleWeightConverts(model);

    if (cfg_get<::intel_npu::NPUW_SLICE_OUT>(props)) {
        // Add Slice before last MatMul for the prefill model
        ov::pass::GraphRewrite rewr;
        rewr.add_matcher<ov::npuw::patterns::opt::SliceLastMatmul>();
        rewr.add_matcher<ov::npuw::patterns::opt::SliceLastMatmulAdd>();
        rewr.add_matcher<ov::npuw::patterns::opt::SliceLastMatmulTranspose>();
        rewr.add_matcher<ov::npuw::patterns::opt::SliceLastMatmulMultiply>();
        rewr.run_on_model(model);
    }
    model->validate_nodes_and_infer_types();
}
}  // anonymous namespace

std::shared_ptr<ov::npuw::ICompiledModel> ov::npuw::ICompiledModel::create(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    LOG_INFO("Choosing which NPUW CompiledModel to create");
    LOG_BLOCK();
    ov::npuw::util::reset_gqa_present_kv_to_auto(model);
    std::shared_ptr<ov::npuw::ICompiledModel> compiled_model;
    auto use_flux2_key = ov::intel_npu::npuw::flux2::enabled.name();
    auto use_gqa_key = ov::intel_npu::npuw::gqa::enabled.name();
    auto use_llm_key = ov::intel_npu::npuw::llm::enabled.name();
    auto use_pa_key = ov::intel_npu::npuw::pa::enabled.name();
    auto use_kokoro_key = ov::intel_npu::npuw::kokoro::enabled.name();
    auto use_vision_merger_key = ov::intel_npu::npuw::vision_merger::enabled.name();

    // Drop CACHE_DIR from the config
    // If it's present we will be utilizing .*CompiledModel's import
    // and not the underlying models and submodels
    auto config = properties;
    config.erase(ov::cache_dir.name());

    const bool flux2_requested = properties.count(use_flux2_key) && properties.at(use_flux2_key).as<bool>() == true;
    const bool llm_requested = properties.count(use_llm_key) && properties.at(use_llm_key).as<bool>() == true;
    const bool pa_requested = properties.count(use_pa_key) && properties.at(use_pa_key).as<bool>() == true;
    const bool kokoro_requested = properties.count(use_kokoro_key) && properties.at(use_kokoro_key).as<bool>() == true;
    const bool vision_merger_requested =
        properties.count(use_vision_merger_key) && properties.at(use_vision_merger_key).as<bool>() == true;
    if (!vision_merger_requested) {
        // Only the vision merger registers its options; the other front-ends reject them.
        config.erase(use_vision_merger_key);
        config.erase(ov::intel_npu::npuw::vision_merger::max_len.name());
    }

    const bool gqa_explicitly_set = properties.count(use_gqa_key) > 0;
    const bool gqa_explicitly_disabled = gqa_explicitly_set && properties.at(use_gqa_key).as<bool>() == false;
    const bool gqa_requested = gqa_explicitly_set && properties.at(use_gqa_key).as<bool>() == true;
    // Auto-detect GQA models unless NPUW_GQA=NO or another front-end was explicitly requested.
    const bool gqa_detected = !gqa_explicitly_disabled && !flux2_requested && !llm_requested && !pa_requested &&
                              !kokoro_requested && ov::npuw::GQACompiledModel::supports(model);

    if (flux2_requested) {
        LOG_INFO("ov::npuw::Flux2CompiledModel will be created.");
        compiled_model = std::make_shared<ov::npuw::Flux2CompiledModel>(model, plugin, config);
    } else if (vision_merger_requested) {
        LOG_INFO("ov::npuw::VisionMergerCompiledModel will be created.");
        compiled_model = std::make_shared<ov::npuw::VisionMergerCompiledModel>(model, plugin, config);
    } else if (gqa_requested || gqa_detected) {
        LOG_INFO("ov::npuw::GQACompiledModel will be created.");
        compiled_model = std::make_shared<ov::npuw::GQACompiledModel>(model, plugin, config);
    } else if (llm_requested) {
        LOG_INFO("ov::npuw::LLMCompiledModel will be created.");
        auto llm_compiled_model = std::make_shared<ov::npuw::LLMCompiledModel>(model, plugin, config);
        const auto scoring_tags = ov::npuw::batched::scoring_tags(config);
        if (scoring_tags.text_rerank || scoring_tags.text_embed) {
            // Single-shot scoring pipelines (text rerank / embedding) may submit
            // batched [N, ...] inputs, while the LLM pipeline pins everything to a
            // static batch of 1. The batched element unrolls such an infer row by
            // row over the unchanged batch-1 inner request.
            LOG_INFO("Wrapping with ov::npuw::batched::CompiledModel.");
            compiled_model =
                std::make_shared<ov::npuw::batched::CompiledModel>(llm_compiled_model, plugin, scoring_tags);
        } else {
            compiled_model = llm_compiled_model;
        }
    } else if (pa_requested) {
        LOG_INFO("ov::npuw::PACompiledModel will be created.");
        compiled_model = std::make_shared<ov::npuw::PACompiledModel>(model, plugin, config);
    } else if (kokoro_requested) {
        LOG_INFO("ov::npuw::KokoroCompiledModel will be created.");
        compiled_model = std::make_shared<ov::npuw::KokoroCompiledModel>(model, plugin, config);
    } else {
        LOG_INFO("ov::npuw::CompiledModel will be created.");
        compiled_model = std::make_shared<ov::npuw::CompiledModel>(model, plugin, config);
    }
    LOG_INFO("Done");
    return compiled_model;
}

namespace {
bool has_npuw_indicator(std::istream& stream) {
    const auto start = stream.tellg();
    ov::npuw::s11n::IndicatorType indicator;
    const bool found = ov::npuw::orc::try_read_bytes(stream, indicator.data(), indicator.size()) &&
                       indicator == NPUW_SERIALIZATION_INDICATOR;
    stream.clear();
    stream.seekg(start);
    return found;
}
}  // anonymous namespace

bool ov::npuw::ICompiledModel::is_npuw_blob(std::istream& stream) {
    return ov::npuw::orc::is_orc(stream).has_value() || has_npuw_indicator(stream);
}

std::shared_ptr<ov::npuw::ICompiledModel> ov::npuw::ICompiledModel::import_model(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    LOG_INFO("Choosing which NPUW CompiledModel to import");
    LOG_BLOCK();

    const auto orc_header = orc::is_orc(stream);
    if (orc_header.has_value()) {
        if (orc_header->schema_uuid == ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA) {
            return ov::npuw::GQACompiledModel::import_model(stream, plugin, properties);
        }
        if (orc_header->schema_uuid == ov::npuw::orc::schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA) {
            return ov::npuw::CompiledModel::import_model(stream, plugin, properties);
        }
        NPUW_ASSERT(false && "Couldn't determine blob type from ORC root section");
    }

    const auto stream_start_pos = stream.tellg();
    ov::npuw::s11n::IndicatorType serialization_indicator;
    OPENVINO_ASSERT(
        ov::npuw::orc::try_read_bytes(stream, serialization_indicator.data(), serialization_indicator.size()) &&
            serialization_indicator == NPUW_SERIALIZATION_INDICATOR,
        "Couldn't deserialize NPUW blob - no NPUW serialization indicator found!");
    ov::npuw::s11n::IndicatorType compiled_model_indicator;
    OPENVINO_ASSERT(
        ov::npuw::orc::try_read_bytes(stream, compiled_model_indicator.data(), compiled_model_indicator.size()),
        "Couldn't deserialize NPUW blob - no compiled model indicator found!");
    stream.clear();
    stream.seekg(stream_start_pos);

    std::string legacy_kind_cmod;
    if (compiled_model_indicator == NPUW_FLUX2_COMPILED_MODEL_INDICATOR) {
        return ov::npuw::Flux2CompiledModel::import_model(stream, plugin, properties);
    } else if (compiled_model_indicator == NPUW_LLM_COMPILED_MODEL_INDICATOR) {
        // Properties are required for ov::weights_path
        return ov::npuw::LLMCompiledModel::import_model(stream, plugin, properties);
    } else if (compiled_model_indicator == NPUW_BATCHED_COMPILED_MODEL_INDICATOR) {
        return ov::npuw::batched::CompiledModel::import_model(stream, plugin, properties);
    } else if (compiled_model_indicator == NPUW_COMPILED_MODEL_INDICATOR) {
        // The flat CompiledModel and GQACompiledModel moved to the ORC container above; its old
        // indicator-headed layout has no reader anymore.
        legacy_kind_cmod = "CompiledModel";
    } else if (compiled_model_indicator == NPUW_GQA_COMPILED_MODEL_INDICATOR) {
        legacy_kind_cmod = "GQACompiledModel";
    }
    if (!legacy_kind_cmod.empty()) {
        OPENVINO_THROW("Legacy flat NPUW ",
                       legacy_kind_cmod,
                       " blobs are no longer supported. Re-export the model with "
                       "the current ORC serializer.");
    }
    OPENVINO_THROW("Couldn't deserialize NPUW blob - fatal error!");
}

ov::npuw::ICompiledModel::ICompiledModel(const std::shared_ptr<ov::Model>& model,
                                         const std::shared_ptr<const ov::IPlugin>& plugin)
    : ov::ICompiledModel(model, plugin) {}

ov::npuw::CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& model,
                                       const std::shared_ptr<const ov::IPlugin>& plugin,
                                       const ov::AnyMap& properties)
    : CompiledModel(model, plugin, properties, nullptr) {}

ov::npuw::CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& model,
                                       const std::shared_ptr<const ov::IPlugin>& plugin,
                                       const ov::AnyMap& properties,
                                       const ov::npuw::v1::subgraphs::PatternRegistry* subgraph_patterns)
    : ov::npuw::ICompiledModel_v0(model, plugin),
      m_options_desc(std::make_shared<::intel_npu::OptionsDesc>()),
      m_cfg(m_options_desc),
      m_name(model->get_friendly_name()),
      m_loaded_from_cache(false) {
    init_profiling();
    m_plugin_defaults_at_creation = get_plugin_defaults(plugin);

    // Note: we need to identify original bf16 constants for potential weightless deserialization later
    // And only then do bf16 to f16 transformation
    m_bf16_consts = ov::npuw::s11n::get_bf16_consts(model);
    pre_load_transform(model, properties);

    auto attn_isolation = [](auto properties) {
        if (properties.count("NPUW_ATTN") > 0 && properties.at("NPUW_ATTN") != "STATIC") {
            return true;
        }

        if (properties.count("NPUW_ONLINE_ISOLATE") > 0) {
            auto val = properties.at("NPUW_ONLINE_ISOLATE").template as<std::string>();
            return val == "ATTN" || val.find("attn") != std::string::npos;
        }
        return false;
    };

    if (attn_isolation(properties)) {
        // In case we bypass LLMCompiledModel and step directly into CompiledModel we still need to regularize SDPA for
        // the attention isolation to work properly
        ov::npuw::patterns::regularize::RegularizeSDPA(true).run_on_model(model);
    }

    ::intel_npu::registerNPUWOptions(*m_options_desc);

    std::map<std::string, ov::Any> npuw_props;
    split_properties(properties, m_non_npuw_props, npuw_props);

    m_cfg.parseEnvVars();
    m_cfg.update(any_copy(npuw_props));

    const std::string dev_list_str = m_cfg.get<::intel_npu::NPUW_DEVICES>();
    m_dev_list = ov::DeviceIDParser::get_hetero_devices(dev_list_str);
    m_meta_devices = ov::npuw::get_properties_per_device(plugin, dev_list_str, m_non_npuw_props);

    const bool acc_check_opt = m_cfg.get<::intel_npu::NPUW_ACC_CHECK>();
    if (acc_check_opt) {
        const double threshold_opt = m_cfg.get<::intel_npu::NPUW_ACC_THRESH>();

        m_acc_check = metrics::NRMSE(threshold_opt);
        m_ref_device = m_cfg.getString<::intel_npu::NPUW_ACC_DEVICE>();
        LOG_INFO("Accuracy check is enabled.");
    }

    // Initialize weights bank
    const std::string weights_bank_opt = m_cfg.get<::intel_npu::NPUW_WEIGHTS_BANK>();
    const std::string wbank_alloc = m_cfg.get<::intel_npu::NPUW_WEIGHTS_BANK_ALLOC>();
    m_shared_ctx_ptr = extract_model_sharing_context(m_non_npuw_props);
    m_weights_bank = ov::npuw::weights::bank(weights_bank_opt, plugin->get_core(), wbank_alloc, m_shared_ctx_ptr);

    LOG_VERB("*** Original model ***");
    const auto& orig_parameters = model->get_parameters();
    {
        LOG_BLOCK();
        for (auto&& p : orig_parameters) {
            LOG_VERB(p);
        }
    }
    const auto& orig_results = model->get_results();
    {
        LOG_BLOCK();
        for (auto&& r : orig_results) {
            LOG_VERB(r);
        }
    }

    // Store original constants' offset for serialization purposes
    // For full deserialization flow with weights (promoted to ICompiledModel_v0)
    // For weightless serialization flow
    m_const_to_offset = ov::npuw::s11n::collect_const_offsets(model);

    std::optional<ov::npuw::v1::subgraphs::PatternRegistry> combined_subgraph_patterns;
    std::vector<ov::npuw::v1::subgraphs::ScopedPatternRegistration> builtin_pattern_registrations;
    combined_subgraph_patterns.emplace();
    if (subgraph_patterns != nullptr) {
        combined_subgraph_patterns->append_from(*subgraph_patterns);
    }
    builtin_pattern_registrations =
        ov::npuw::moe::register_patterns(*combined_subgraph_patterns,
                                         m_cfg.get<::intel_npu::NPUW_MOE_TOKEN_CHUNK_SIZE>());

    {
        auto attn_registrations = ov::npuw::attn::register_patterns(*combined_subgraph_patterns);
        for (auto& r : attn_registrations) {
            builtin_pattern_registrations.push_back(std::move(r));
        }
    }

    ov::npuw::PartitioningContext ctx;
    // Identify based on compiler version, user config and pattern
    ctx.use_host_gather_quant = should_use_quantized_host_gather(model, npuw_props);
    ctx.subgraph_patterns = &combined_subgraph_patterns.value();

    ov::npuw::Partitioning partitioning;
    m_profile["partitioning"].record([&]() {
        partitioning = getPartitioning(model, m_cfg, ctx);
    });

    m_total_stat.gflops = partitioning.total_gflops;
    m_total_stat.ops = partitioning.total_ops;
    const std::vector<ov::npuw::Subgraph>& orderedSubgraphs = partitioning.subgraphs;

    // Prepare mapping between original inputs/outputs and compiled
    // submodels inputs/outputs. Example:
    // original input 0 -> submodel 0 input 0,
    // original input 1 -> submodel 1 input 0,
    // original output 0 -> submodel 1 output 0.
    //
    // Note that several partitioning schemes can result in multiple
    // submodels reading from the same parameter. Unfortunately, the
    // OpenVINO plugin model assumes there's just one tensor for this
    // case, but in fact there's many. See how this case is handled
    // below.
    //
    // Also, now some subgraphs may be (reusable) functions.
    // If a function reads a parameter, it can be be set only once
    // before the inference.
    m_inputs_to_submodels_inputs.resize(orig_parameters.size(), NO_LINK);
    m_outputs_to_submodels_outputs.resize(orig_results.size(), NO_LINK);

    for (size_t id = 0; id < orderedSubgraphs.size(); id++) {
        LOG_VERB("Subgraph[" << id << "]");
        LOG_BLOCK();
        if (orderedSubgraphs[id]._optimized_out) {
            LOG_VERB("OPTIMIZED OUT");
            continue;
        }
        auto process_params = [&](const ov::ParameterVector& _parameters) {
            for (size_t i = 0; i < _parameters.size(); i++) {
                NPUW_ASSERT(_parameters[i]);
                LOG_VERB(_parameters[i]);
                for (size_t j = 0; j < orig_parameters.size(); j++) {
                    if (_parameters[i] == orig_parameters[j]) {
                        LOG_BLOCK();
                        LOG_VERB("MATCHED WITH " << orig_parameters[j]);
                        if (NO_LINK == m_inputs_to_submodels_inputs[j]) {
                            // Easy case, first come first served
                            LOG_VERB("Map this parameter directly");
                            m_inputs_to_submodels_inputs[j] = ToSubmodel{id, i};
                        } else {
                            // There's multiple subgraphs reading from the same Parameter.
                            // Record them here, see how this list is later used in the
                            // sync_infer_request.cpp
                            LOG_VERB("Subscribe this parameter to tensor");
                            m_param_subscribers[j].push_back(ToSubmodel{id, i});
                        }  // if(NO_LINK)
                        // Regardless of the order, if the reader is a function,
                        // remember that to avoid confusion in function prologue
                    }  // if(param == orig_param)
                }  // for(orig_params)
            }  // for(subgraph_params)
        };
        auto process_results = [&](const ov::ResultVector& _results) {
            for (size_t i = 0; i < _results.size(); i++) {
                if (!_results[i]) {
                    // See the rearrange_to_function_protocol<>()...
                    continue;
                }
                LOG_VERB(_results[i]);
                for (size_t j = 0; j < orig_results.size(); j++) {
                    if (_results[i] == orig_results[j]) {
                        // FIXME: There may be a problem, see below (!)
                        LOG_BLOCK();
                        LOG_VERB("MATCHED WITH " << orig_results[j]);
                        m_outputs_to_submodels_outputs[j] = {id, i};
                    }
                }
            }  // for(results)
        };
        // Sheer ugliness here again
        if (orderedSubgraphs[id]._funcall.empty()) {
            process_params(orderedSubgraphs[id]._parameters);
            process_results(orderedSubgraphs[id]._results);
        } else {
            // Match via the original parameters to generate indices
            process_params(orderedSubgraphs[id]._parameters);
            process_results(orderedSubgraphs[id]._results);

            // (!) Problem here: when functions are folded, in the
            // KVcache-like scenarios (where every function call
            // produces its own result), its result(s) will be matched
            // with _all_ instances of the result (see pic).
        }
    }  // for(ordered_subgraphs)
    // NOTE(dm): there's a better way to do it, like we do in G-API backends.

    // Store mapping between manually splitted inputs/outputs
    // to connect tensors between compiled submodels
    m_submodels_input_to_prev_output = partitioning.input_to_prev_output;

    // Before the compilation:
    // - initialize the OV models
    // - dump the subgraphs, if necessary
    std::map<std::string, std::size_t> compiledFunctions;
    m_compiled_submodels.resize(orderedSubgraphs.size());

    const std::size_t end_sub_idx = orderedSubgraphs.size();

    const std::string dump_sub_opt = m_cfg.get<::intel_npu::NPUW_DUMP_SUBS>();

    LOG_INFO("Creating submodels...");
    for (std::size_t id = 0u; id < orderedSubgraphs.size(); id++) {
        LOG_BLOCK();

        const auto& subgraph = orderedSubgraphs[id];
        m_compiled_submodels[id].stat.gflops = subgraph._gflops;
        m_compiled_submodels[id].stat.ops = subgraph._ops;

        if (subgraph._optimized_out) {
            // FIXME: filter out the optimized out subgraph from this process early,
            // only dispatch real compilation to the threads
            LOG_INFO("Skipping Subgraph[" << id << "] - optimized out!");
            continue;
        }
        LOG_INFO("Creating Subgraph[" << id << "]...");
        if (subgraph._funcall.empty()) {
            // NOT a function call - an easy case!
            m_compiled_submodels[id].model = std::make_shared<ov::Model>(subgraph._results,
                                                                         subgraph._sinks,
                                                                         subgraph._parameters,
                                                                         m_name + '_' + std::to_string(id));
            m_compiled_submodels[id].pipeline.registration = subgraph._pipeline.registration;
            m_compiled_submodels[id].pipeline.context = subgraph._pipeline.context;
            if (subgraph._pipeline.compile_stage) {
                subgraph._pipeline.compile_stage(m_compiled_submodels[id].pipeline,
                                                 m_compiled_submodels[id].pipeline.context);
            }
        } else {
            LOG_BLOCK();
            auto& fcn_template = partitioning.functions.at(subgraph._funcall);
            auto compiled_fcn_iter = compiledFunctions.find(subgraph._funcall);
            if (compiled_fcn_iter == compiledFunctions.end()) {
                // A function call: store the model for function call only once...
                compiledFunctions.insert({subgraph._funcall, id});

                // For HFA, use the final tile model instead of the original SDPA model
                // because the original SDPA model won't be compiled.
                // Invariant: the prototype model must expose exactly the same number of
                // results as the HFA tile model.  A mismatch means the prototype carries
                // extra pass-through outputs (e.g. shared-KV block tensors routed to
                // downstream subgraphs) that the tile model does not produce.  Allowing
                // this silently would leave those output slots unregistered in
                // m_funcall_result and cause an invalid-key crash at inference time.
                if (fcn_template._host_flash_attention) {
                    const auto& hfa = fcn_template._host_flash_attention.value();
                    const size_t proto_outs = fcn_template._model->get_results().size();
                    const size_t tile_outs = hfa._final_tile_model->outputs().size();
                    if (proto_outs != tile_outs) {
                        OPENVINO_THROW("NPUW HFA: subgraph[",
                                       id,
                                       "] prototype model has ",
                                       proto_outs,
                                       " result(s) but the HFA tile model has ",
                                       tile_outs,
                                       ".  The prototype carries extra outputs that would be silently"
                                       " dropped, causing inference failures.  Ensure all shared-KV"
                                       " fan-outs are resolved before HFA is applied.");
                    }
                    m_compiled_submodels[id].model = hfa._final_tile_model;
                } else {
                    m_compiled_submodels[id].model = fcn_template._model;
                }

                m_compiled_submodels[id].replaced_by = id;  // FIXME: UGLY

                // Fill in the spatial information, if it is present
                if (fcn_template._spatial) {
                    m_compiled_submodels[id].spatial =
                        compiled::Spatial(fcn_template._spatial.value(), fcn_template._model);
                }
                LOG_INFO("Subgraph[" << id << "] is a function body for " << subgraph._funcall);
            } else {
                // ...and refer to it in other calls
                m_compiled_submodels[id].replaced_by = compiled_fcn_iter->second;
                LOG_INFO("Subgraph[" << id << "] is a function call to [" << compiled_fcn_iter->second << "]");
            }
            auto& closure_desc = m_compiled_submodels[id].closure.get();

            m_compiled_submodels[id].pipeline.registration = fcn_template._pipeline.registration;
            m_compiled_submodels[id].pipeline.context = fcn_template._pipeline.context;
            if (compiled_fcn_iter == compiledFunctions.end()) {
                if (fcn_template._pipeline.compile_stage) {
                    fcn_template._pipeline.compile_stage(m_compiled_submodels[id].pipeline,
                                                         m_compiled_submodels[id].pipeline.context);
                    ov::npuw::moe::clear_partition_state(fcn_template._pipeline.context);
                }
            } else {
                const auto real_id = m_compiled_submodels[id].replaced_by.value();
                m_compiled_submodels[id].pipeline.runtime_behavior =
                    m_compiled_submodels[real_id].pipeline.runtime_behavior;
            }
            m_compiled_submodels[id].host_gather = subgraph._host_gather;
            m_compiled_submodels[id].quant_unpack_gather = subgraph._quant_unpack_gather;
            m_compiled_submodels[id].param_base = fcn_template._param_offset;
            closure_desc.closure = subgraph._closure;
            m_compiled_submodels[id].lazy_closure = subgraph._lazy_closure;
            closure_desc.closure_uid.resize(subgraph._closure.size(), -1);
            m_compiled_submodels[id].scales = subgraph._scales;
            m_compiled_submodels[id].zerops = subgraph._zerops;
            m_compiled_submodels[id].forced_to_fcall = subgraph._forced_to_fcall;
            closure_desc.is_remote.resize(subgraph._closure.size(), false);
        }  // if(!funcall)

        if (!m_compiled_submodels[id].model && !m_compiled_submodels[id].replaced_by) {
            OPENVINO_THROW("Fatal: submodel ", id, " is neither a model nor a function call!");
        }
        const std::size_t real_id = m_compiled_submodels[id].replaced_by.value_or(id);
        auto& pipeline = m_compiled_submodels[id].pipeline;
        pipeline.is_function_call =
            m_compiled_submodels[id].replaced_by.has_value() && m_compiled_submodels[id].replaced_by.value() != id;
        pipeline.function_body_subgraph_idx = m_compiled_submodels[id].replaced_by;

        // FIXME: a hotfix for a crash where we have too many names in submodel's output
        // Do it just once if that's a function
        if (real_id == id) {
            auto fix_tensor_names = [&](const std::shared_ptr<ov::Model>& model) {
                if (model) {
                    remove_long_output_names(model);
                    fill_empty_tensor_names(model);
                }
            };

            // Fix tensor names for MoE expert models
            if (const auto* moe_experts =
                    ov::npuw::moe::get_compiled_experts(m_compiled_submodels[real_id].pipeline.context)) {
                for (const auto& [chunk_size, model] : moe_experts->_models_to_compile) {
                    fix_tensor_names(model);
                }
            }

            // Fix tensor names for pyramid attention models
            if (const auto* pyramid_attn =
                    ov::npuw::attn::get_compiled_pyramid(m_compiled_submodels[real_id].pipeline.context)) {
                for (const auto& model : pyramid_attn->_models_to_compile) {
                    fix_tensor_names(model);
                }
            }

            // Fix tensor names for main model (if not replaced by special models above)
            fix_tensor_names(m_compiled_submodels[real_id].model);
        }

        dump_subgraph_model(id, subgraph._funcall, dump_sub_opt);
    }  // for(orderedSubGraphs)

#ifdef NPU_PLUGIN_DEVELOPER_BUILD
    if (!dump_sub_opt.empty()) {
        dump_subgraph_composition(orderedSubgraphs);
    }
#endif

    std::map<std::size_t, std::string> forced_sub_devices{};
    std::string fsd_opt = m_cfg.get<::intel_npu::NPUW_SUBMODEL_DEVICE>();
    // Change "last" keyword to tail subgraph number
    std::size_t last_pos = fsd_opt.find("last");
    if (last_pos != std::string::npos) {
        fsd_opt.erase(last_pos, 4);
        fsd_opt.insert(last_pos, std::to_string(end_sub_idx));
    }
    forced_sub_devices = ::intel_npu::OptionParser<std::map<std::size_t, std::string>>::parse(fsd_opt);

    // Exclude optimized out subgraphs from compilation target beforehand - otherwise we might get head and repeated
    // block in the same chunk
    std::vector<std::size_t> idx_subgraph_to_compile;
    for (std::size_t i = 0u; i < orderedSubgraphs.size(); i++) {
        if (orderedSubgraphs[i]._optimized_out || m_compiled_submodels[i].replaced_by.value_or(i) != i) {
            continue;  // do nothing here
        } else {
            idx_subgraph_to_compile.push_back(i);
        }
    }

    // Compile submodels. Some of them can be functions: track which model will be
    // used as function(s): function name -> index of the compiled subgraph
    auto compile = [&](size_t i) {
        const auto& id = idx_subgraph_to_compile[i];
        const auto& subgraph = orderedSubgraphs[id];

        NPUW_ASSERT(!subgraph._optimized_out);

        const std::size_t real_id = m_compiled_submodels[id].replaced_by.value_or(id);
        m_compiled_submodels[real_id].devices_to_avoid = device_list_to_set(orderedSubgraphs[real_id]._avoid_list);

        // Build the filtered device list before passing to compile_for_success.
        // A forced device (if valid) produces a single-element list; otherwise the full
        // m_dev_list is used with avoided devices removed.
        std::vector<std::string> devices;
        if (forced_sub_devices.count(id)) {
            const std::string& forced_device = forced_sub_devices[id];
            auto forced_dev_it = std::find(m_dev_list.begin(), m_dev_list.end(), forced_device);
            if (forced_dev_it == m_dev_list.end()) {
                LOG_WARN("Target device for Subgraph[" << id << "] was set to " << forced_device
                                                       << ", but was not found in the device list: " << "["
                                                       << dev_list_str << "] -- ignoring");
            } else {
                LOG_INFO("Force Subgraph[" << id << "] target device to " << *forced_dev_it);
                devices.push_back(*forced_dev_it);
            }
        }
        if (devices.empty()) {
            const auto& avoid = m_compiled_submodels[real_id].devices_to_avoid;
            for (const auto& device_name : m_dev_list) {
                if (avoid.count(device_name) > 0) {
                    LOG_BLOCK();
                    LOG_INFO(device_name << " was found in the 'Avoid' list for this subgraph, skipping...");
                } else {
                    devices.push_back(device_name);
                }
            }
        }

        LOG_INFO("Compiling Subgraph[" << id << "]: " << m_compiled_submodels[real_id].model->get_friendly_name()
                                       << "...");
        if (!compile_for_success(id, devices)) {
            OPENVINO_THROW("Failed to compile ",
                           m_compiled_submodels[real_id].model->get_friendly_name(),
                           " for all devices in [",
                           dev_list_str,
                           "]");
        }

        LOG_INFO("Done (Subgraph[" << id << "]).");
    };  // compile

    // Parallel compilation is unstable so is disabled by default.
    const bool par_opt = m_cfg.get<::intel_npu::NPUW_PARALLEL_COMPILE>();
    if (par_opt) {
        ov::parallel_for(idx_subgraph_to_compile.size(), compile);
    } else {
        ov::npuw::util::non_parallel_for(idx_subgraph_to_compile.size(), compile);
    }

    // Finalize memory in closures and weight banks
    finalize_weights_bank();
    detach_memory();

    // Print stats report when possible
    {
        LOG_INFO("Initial device distribution:");
        LOG_BLOCK();
        log_device_dist();
    }

    implement_properties();
    report_io();
}

ov::npuw::CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& model,
                                       const std::shared_ptr<const ov::IPlugin>& plugin,
                                       const bool serialized)
    : ov::npuw::ICompiledModel_v0(model, plugin),
      m_options_desc(std::make_shared<::intel_npu::OptionsDesc>()),
      m_cfg(m_options_desc),
      m_name(model->get_friendly_name()),
      m_loaded_from_cache(serialized) {
    NPUW_ASSERT(serialized && "This constructor should only be utilized during deserialization!");
    init_profiling();
    m_plugin_defaults_at_creation = get_plugin_defaults(plugin);

    ::intel_npu::registerNPUWOptions(*m_options_desc);
    LOG_DEBUG("CompiledModel is being deserialized, skipping the full constructor flow...");
}

void ov::npuw::CompiledModel::init_profiling() {
    // to be called from contructors
    m_profile.report_on_die = ov::npuw::profiling_enabled();
    m_profile.area = m_name + "/compilation";
}

bool ov::npuw::CompiledModel::should_use_quantized_host_gather(const std::shared_ptr<ov::Model>& model,
                                                               const ov::AnyMap& properties) const {
    LOG_INFO("Identifying best HOST_GATHER config value...");
    LOG_BLOCK();
    // Check if was explicitly specified
    auto it_hg = properties.find(intel_npu::npuw::partitioning::host_gather.name());
    std::optional<bool> explicit_hg_value;
    if (it_hg != properties.end()) {
        explicit_hg_value = it_hg->second.as<bool>();
    }

    // Check NPUW_HOST_GATHER:QUANT based on the patterns (for tail vocab)
    // Before closure extraction, every Parameter is a function input.
    ov::npuw::patterns::opt::Context ctx(model, model->get_parameters().size());
    ov::pass::GraphRewrite rewr;
    rewr.add_matcher<ov::npuw::patterns::opt::HostGatherQuantAsymm<ov::op::v0::Constant>>(std::ref(ctx), true);
    rewr.add_matcher<ov::npuw::patterns::opt::HostGatherQuantSymm<ov::op::v0::Constant>>(std::ref(ctx), true);
    rewr.run_on_model(model);

    using CPtr = std::shared_ptr<ov::op::v0::Constant>;
    std::vector<CPtr> to_keep;

    ov::pass::GraphRewrite rewr2;
    ctx.mm_gate = m_cfg.get<::intel_npu::NPUW_MM_GATED>();

    rewr2.add_matcher<ov::npuw::patterns::opt::PreserveConstDictMatMulAsymm>(std::ref(ctx), std::ref(to_keep));
    rewr2.add_matcher<ov::npuw::patterns::opt::PreserveConstDictMatMulFP8>(std::ref(ctx), std::ref(to_keep));
    rewr2.run_on_model(model);
    // FIXME: since 3-model pipeline is the default option, the tail will be separate,
    // so we need to match either head or tail pattern here for host gather quantized feature to work.
    // However, there might be a case where tail pattern is matched, but head is not (for the same model)
    // or vice versa. This would lead to worse performance. Consider adding this check to LLMCompiledModel
    // as well, since there we have uncut model.
    // Head or tail
    const bool pattern_matched = ctx.found_host_gather_quant() || !to_keep.empty();

    // Check the compiler version
    const auto npu_devices = get_plugin()->get_core()->get_property("NPU", ov::available_devices);
    const auto is_suitable_comp = [](int64_t ver, const std::string& arch) {
        if (arch == "3720" || arch == "4000") {
            return ver >= ONEAPI_MAKE_VERSION(7, 21);
        }
        return ver >= ONEAPI_MAKE_VERSION(7, 25);
    };
    const bool compiler_version_enough =
        !npu_devices.empty() &&
        is_suitable_comp(get_plugin()->get_core()->get_property("NPU", ov::intel_npu::compiler_version),
                         get_plugin()->get_core()->get_property("NPU", ov::device::architecture));
    // FIXME: go from
    //     get_plugin()->get_core()->get_property("NPU", ..
    // to
    ///    plugin->get_property(..

    const bool can_enable_hgq = pattern_matched && (compiler_version_enough || npu_devices.empty());

    // Now make a decision based on the checks above
    if (!explicit_hg_value) {
        // Default value is used, can force the best option
        if (can_enable_hgq) {
            LOG_INFO("Forcing quantized tail vocabulary for better performance.");
            return true;
        }
    } else if (!explicit_hg_value.value()) {  // explicit NO
        if (can_enable_hgq) {
            LOG_WARN("Consider removing NPUW_HOST_GATHER:NO from the config for better performance.");
        } else {
            LOG_WARN("Consider enabling NPUW_HOST_GATHER:YES for better performance.");
        }
    } else {  // explicit YES
        if (can_enable_hgq) {
            LOG_WARN("Consider removing NPUW_HOST_GATHER:YES from the config for better performance.");
        }
    }  // explicit_hg_value
    LOG_INFO("DONE.");
    return false;
}

namespace {
// Routing checks that need no compiled model, so they can also run for a function call desc
// (whose compiled model lives in the function body and is not resolvable at codec time).
void validate_routing_self_consistency(const ov::npuw::Subgraph::Gather& host_gather,
                                       const ov::npuw::Subgraph::QuantUnpackGather& quant_unpack_gather,
                                       std::size_t param_base,
                                       std::size_t closure_size) {
    auto require_sentinel_or_non_negative = [](int64_t idx, const char* field_name) {
        OPENVINO_ASSERT(idx >= -1,
                        "NPUW routing: \"",
                        field_name,
                        "\" value ",
                        idx,
                        " is negative and not the -1 sentinel");
    };
    require_sentinel_or_non_negative(host_gather.dst_idx, "host_gather.dst_idx");
    require_sentinel_or_non_negative(host_gather.src_idx, "host_gather.src_idx");
    require_sentinel_or_non_negative(host_gather.idx_idx, "host_gather.idx_idx");
    require_sentinel_or_non_negative(quant_unpack_gather.dst_idx, "quant_unpack_gather.dst_idx");
    require_sentinel_or_non_negative(quant_unpack_gather.src_w_idx, "quant_unpack_gather.src_w_idx");
    require_sentinel_or_non_negative(quant_unpack_gather.src_z_idx, "quant_unpack_gather.src_z_idx");
    require_sentinel_or_non_negative(quant_unpack_gather.src_s_idx, "quant_unpack_gather.src_s_idx");
    require_sentinel_or_non_negative(quant_unpack_gather.idx_idx, "quant_unpack_gather.idx_idx");

    // Validate consistency of host_gather indices.
    if (host_gather.dst_idx != -1) {
        OPENVINO_ASSERT(host_gather.src_idx != -1,
                        "NPUW routing: \"host_gather.src_idx\" cannot be -1 when \"host_gather.dst_idx\" is active");
        OPENVINO_ASSERT(host_gather.idx_idx != -1,
                        "NPUW routing: \"host_gather.idx_idx\" cannot be -1 when \"host_gather.dst_idx\" is active");
    } else {
        OPENVINO_ASSERT(host_gather.src_idx == -1,
                        "NPUW routing: \"host_gather.src_idx\" must be -1 when \"host_gather.dst_idx\" is -1");
        OPENVINO_ASSERT(host_gather.idx_idx == -1,
                        "NPUW routing: \"host_gather.idx_idx\" must be -1 when \"host_gather.dst_idx\" is -1");
    }

    // Validate consistency of quant_unpack_gather indices.
    if (quant_unpack_gather.dst_idx != -1) {
        OPENVINO_ASSERT(quant_unpack_gather.idx_idx != -1,
                        "NPUW routing: \"quant_unpack_gather.idx_idx\" cannot be -1 when "
                        "\"quant_unpack_gather.dst_idx\" is active");
        OPENVINO_ASSERT(quant_unpack_gather.src_w_idx != -1,
                        "NPUW routing: \"quant_unpack_gather.src_w_idx\" cannot be -1 when "
                        "\"quant_unpack_gather.dst_idx\" is active");
        OPENVINO_ASSERT(quant_unpack_gather.src_s_idx != -1,
                        "NPUW routing: \"quant_unpack_gather.src_s_idx\" cannot be -1 when "
                        "\"quant_unpack_gather.dst_idx\" is active");
    } else {
        OPENVINO_ASSERT(
            quant_unpack_gather.idx_idx == -1,
            "NPUW routing: \"quant_unpack_gather.idx_idx\" must be -1 when \"quant_unpack_gather.dst_idx\" is -1");
        OPENVINO_ASSERT(
            quant_unpack_gather.src_w_idx == -1,
            "NPUW routing: \"quant_unpack_gather.src_w_idx\" must be -1 when \"quant_unpack_gather.dst_idx\" is -1");
        OPENVINO_ASSERT(
            quant_unpack_gather.src_s_idx == -1,
            "NPUW routing: \"quant_unpack_gather.src_s_idx\" must be -1 when \"quant_unpack_gather.dst_idx\" is -1");
        OPENVINO_ASSERT(
            quant_unpack_gather.src_z_idx == -1,
            "NPUW routing: \"quant_unpack_gather.src_z_idx\" must be -1 when \"quant_unpack_gather.dst_idx\" is -1");
    }

    // host_gather.src_idx is an index into closure (not inputs): validate against closure_size.
    if (host_gather.src_idx != -1) {
        OPENVINO_ASSERT(static_cast<std::size_t>(host_gather.src_idx) >= param_base,
                        "NPUW routing: \"host_gather.src_idx\" (",
                        host_gather.src_idx,
                        ") is less than param_base (",
                        param_base,
                        ")");
        const std::size_t closure_idx = static_cast<std::size_t>(host_gather.src_idx) - param_base;
        OPENVINO_ASSERT(closure_idx < closure_size,
                        "NPUW routing: host_gather.src_idx - param_base (",
                        closure_idx,
                        ") is out of closure bounds [0, ",
                        closure_size,
                        ")");
    }
}
}  // anonymous namespace

void ov::npuw::validate_submodel_indices(const Subgraph::Gather& host_gather,
                                         const Subgraph::QuantUnpackGather& quant_unpack_gather,
                                         std::size_t param_base,
                                         std::size_t closure_size,
                                         bool has_compiled_model,
                                         std::size_t n_model_inputs,
                                         bool skip_param_base_bound_check) {
    if (!has_compiled_model) {
        // No compiled model was loaded: all routing indices must be the disabled sentinel (-1).
        auto require_disabled = [](int64_t idx, const char* field_name) {
            OPENVINO_ASSERT(idx == -1,
                            "NPUW routing: \"",
                            field_name,
                            "\" = ",
                            idx,
                            " but no compiled model was loaded for this subgraph");
        };
        require_disabled(host_gather.dst_idx, "host_gather.dst_idx");
        require_disabled(host_gather.src_idx, "host_gather.src_idx");
        require_disabled(host_gather.idx_idx, "host_gather.idx_idx");
        require_disabled(quant_unpack_gather.dst_idx, "quant_unpack_gather.dst_idx");
        require_disabled(quant_unpack_gather.src_w_idx, "quant_unpack_gather.src_w_idx");
        require_disabled(quant_unpack_gather.src_z_idx, "quant_unpack_gather.src_z_idx");
        require_disabled(quant_unpack_gather.src_s_idx, "quant_unpack_gather.src_s_idx");
        require_disabled(quant_unpack_gather.idx_idx, "quant_unpack_gather.idx_idx");
        return;
    }

    validate_routing_self_consistency(host_gather, quant_unpack_gather, param_base, closure_size);

    // Validate indices that directly address compiled_model->inputs().
    auto check_input_idx = [&](int64_t idx, const char* field_name) {
        OPENVINO_ASSERT(idx == -1 || (idx >= 0 && static_cast<std::size_t>(idx) < n_model_inputs),
                        "NPUW routing: \"",
                        field_name,
                        "\" value ",
                        idx,
                        " is out of range [0, ",
                        n_model_inputs,
                        ")");
    };
    check_input_idx(host_gather.dst_idx, "host_gather.dst_idx");
    check_input_idx(host_gather.idx_idx, "host_gather.idx_idx");
    check_input_idx(quant_unpack_gather.dst_idx, "quant_unpack_gather.dst_idx");
    check_input_idx(quant_unpack_gather.src_w_idx, "quant_unpack_gather.src_w_idx");
    check_input_idx(quant_unpack_gather.src_z_idx, "quant_unpack_gather.src_z_idx");
    check_input_idx(quant_unpack_gather.src_s_idx, "quant_unpack_gather.src_s_idx");
    check_input_idx(quant_unpack_gather.idx_idx, "quant_unpack_gather.idx_idx");

    // HFA with block or quantized KV has more function params than its tile model's inputs.
    if (!skip_param_base_bound_check) {
        OPENVINO_ASSERT(param_base <= n_model_inputs && closure_size <= n_model_inputs - param_base,
                        "NPUW routing: param_base (",
                        param_base,
                        ") + closure_size (",
                        closure_size,
                        ") exceeds n_model_inputs (",
                        n_model_inputs,
                        ")");
    }
}

void ov::npuw::CompiledModel::validate_submodels(const std::vector<CompiledModelDesc>& submodels) {
    for (std::size_t idx = 0; idx < submodels.size(); ++idx) {
        const auto& subm = submodels[idx];
        ov::SoPtr<ov::ICompiledModel> effective_compiled_model = subm.compiled_model;
        // Imported function calls do not restore pipeline state, the function body owns it.
        const CompiledModelDesc* behavior_desc = &subm;

        if (subm.replaced_by.has_value()) {
            const std::size_t target_idx = subm.replaced_by.value();
            OPENVINO_ASSERT(target_idx < submodels.size(),
                            "NPUW routing: submodel ",
                            idx,
                            " replaced_by index ",
                            target_idx,
                            " is out of range [0, ",
                            submodels.size(),
                            ")");
            effective_compiled_model = submodels[target_idx].compiled_model;
            behavior_desc = &submodels[target_idx];
            OPENVINO_ASSERT(effective_compiled_model,
                            "NPUW routing: submodel ",
                            idx,
                            " replaced_by target ",
                            target_idx,
                            " has no compiled model");
        }

        const auto& closure_desc = subm.closure.get();
        const std::size_t closure_size = closure_desc.closure.size();
        const bool has_compiled_model = static_cast<bool>(effective_compiled_model);
        const std::size_t n_model_inputs = has_compiled_model ? effective_compiled_model->inputs().size() : 0u;
        const bool skip_param_base_bound_check = ov::npuw::attn::hfa_owns_function_params(behavior_desc->pipeline);

        validate_submodel_indices(subm.host_gather,
                                  subm.quant_unpack_gather,
                                  subm.param_base,
                                  closure_size,
                                  has_compiled_model,
                                  n_model_inputs,
                                  skip_param_base_bound_check);
    }
}

bool ov::npuw::CompiledModel::CompiledModelDesc::is_host_read_gather_closure(int64_t closure_id) const {
    return host_gather.dst_idx != -1 && host_gather.src_idx >= 0 &&
           static_cast<std::size_t>(host_gather.src_idx) == get_closure_param_id(closure_id);
}

bool ov::npuw::CompiledModel::CompiledModelDesc::is_host_read_quantized_gather_closure(int64_t closure_id) const {
    const auto closure_param_id = get_closure_param_id(closure_id);
    const auto matches_closure = [closure_param_id](int64_t idx) {
        return idx >= 0 && static_cast<std::size_t>(idx) == closure_param_id;
    };
    if (quant_unpack_gather.dst_idx != -1 &&
        (matches_closure(quant_unpack_gather.src_w_idx) || matches_closure(quant_unpack_gather.src_z_idx) ||
         matches_closure(quant_unpack_gather.src_s_idx))) {
        return true;
    }
    return false;
}

template <typename WeightsCtx>
void ov::npuw::CompiledModel::CompiledModelDesc::serialize_impl(
    ov::npuw::s11n::Stream& stream,
    const WeightsCtx& ctx,
    std::optional<std::size_t> orc_device_index,
    const ov::npuw::s11n::SubmodelDeserializeCtx* submodel_ctx) {
    using namespace ov::npuw::s11n;

    auto serialize_weightless_tensors = [&](std::vector<ov::Tensor>& tensors) {
        if constexpr (std::is_same_v<WeightsCtx, ImportWeightsContext>) {
            deserialize_weightless(stream, tensors, ctx);
        } else {
            serialize_weightless(stream, tensors, ctx);
        }
    };

    OPENVINO_ASSERT((stream.output() == std::is_same_v<WeightsCtx, ExportWeightsContext>) ||
                        (stream.input() == std::is_same_v<WeightsCtx, ImportWeightsContext>),
                    "CompiledModelDesc stream direction does not match its import/export context");
    if (stream.output()) {
        LOG_DEBUG("Serializing CompiledModelDesc...");
    } else {
        LOG_DEBUG("Deserializing CompiledModelDesc...");
    }
    LOG_BLOCK();

    ov::SoPtr<ov::ICompiledModel> imported_compiled_model;
    std::optional<ov::npuw::s11n::SubmodelDeserializeCtx> resolved_submodel_ctx;
    if (orc_device_index.has_value() || (stream.input() && submodel_ctx != nullptr && submodel_ctx->device_by_index)) {
        std::size_t device_index = orc_device_index.value_or(0u);
        stream & device_index;

        bool has_compiled_model = static_cast<bool>(compiled_model);
        stream & has_compiled_model;

        if (stream.output()) {
            if (has_compiled_model) {
                std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
                compiled_model->export_model(buffer);
                auto model_blob = buffer.str();
                stream & model_blob;
            }
        } else {
            NPUW_ASSERT(submodel_ctx != nullptr && "Submodel deserialization context must be provided for ORC import");
            NPUW_ASSERT(submodel_ctx->device_by_index &&
                        "Submodel deserialization context must provide device_by_index for ORC import");
            const auto device = submodel_ctx->device_by_index(device_index);
            // Remember where the submodel was imported, so that it can be exported again without a physical device
            compile_device = device;
            device_from_blob = true;
            const auto import_config = submodel_ctx->import_config_for_device(device);
            if (has_compiled_model) {
                std::string model_blob;
                stream & model_blob;
                imported_compiled_model = ov::npuw::import_props::import_child_model(submodel_ctx->plugin,
                                                                                     model_blob,
                                                                                     device,
                                                                                     import_config,
                                                                                     submodel_ctx->import_tracker);
            }
            compiled_model = imported_compiled_model;
            resolved_submodel_ctx.emplace(submodel_ctx->plugin,
                                          device,
                                          compiled_model,
                                          import_config,
                                          submodel_ctx->import_tracker);
            submodel_ctx = &(*resolved_submodel_ctx);
        }
    }

    stream & replaced_by & param_base & forced_to_fcall & host_gather.dst_idx & host_gather.src_idx &
        host_gather.idx_idx & quant_unpack_gather.dst_idx & quant_unpack_gather.src_w_idx &
        quant_unpack_gather.src_z_idx & quant_unpack_gather.src_s_idx & quant_unpack_gather.idx_idx & spatial;

    // Closure size is not yet known at this point; full index bounds validation (including
    // src_idx vs closure) is deferred to after closure_size is read – see calls below.

    // Function calls share pipeline.context with their function body at runtime.
    // There is no need to serialize the compiled moe/attn state for each call –
    // doing so would re-import NPU blobs for every repeated layer (one per call),
    // causing O(N_layers) memory growth on import.  Only the function body
    // (compiled_model is set, or replaced_by is absent) writes/reads state.
    const bool is_fcall = replaced_by.has_value() && !static_cast<bool>(compiled_model);
    if (!is_fcall) {
        ov::npuw::moe::serialize_compiled_state(pipeline.context, stream, submodel_ctx);
        ov::npuw::attn::serialize_compiled_state(pipeline.context, stream, submodel_ctx);

        if (stream.input()) {
            if (ov::npuw::attn::get_compiled_dynamic(pipeline.context) != nullptr) {
                ov::npuw::attn::attach_runtime_behavior(pipeline,
                                                        pipeline.context,
                                                        ov::npuw::attn::BehaviorKind::Dynamic);
            } else if (ov::npuw::attn::get_compiled_pyramid(pipeline.context) != nullptr) {
                ov::npuw::attn::attach_runtime_behavior(pipeline,
                                                        pipeline.context,
                                                        ov::npuw::attn::BehaviorKind::Pyramid);
            } else if (ov::npuw::attn::get_compiled_hfa(pipeline.context) != nullptr) {
                ov::npuw::attn::attach_runtime_behavior(pipeline, pipeline.context, ov::npuw::attn::BehaviorKind::HFA);
            } else if (ov::npuw::moe::get_compiled_experts(pipeline.context) != nullptr) {
                ov::npuw::moe::attach_runtime_behavior(pipeline,
                                                       pipeline.context,
                                                       ov::npuw::moe::BehaviorRole::EXPERTS,
                                                       true);
            } else if (ov::npuw::moe::get_compiled_downstream(pipeline.context) != nullptr) {
                ov::npuw::moe::attach_runtime_behavior(pipeline,
                                                       pipeline.context,
                                                       ov::npuw::moe::BehaviorRole::DOWNSTREAM,
                                                       true);
            }
        }
    }

    auto& closure_desc = closure.get();

    stream & closure_desc.is_remote & closure_desc.closure_uid;

    // A funcall's own compiled_model lives in the function body and cannot be resolved here, so only
    // the model-independent checks run for it - validate_submodels() covers the rest once all descs are read.
    auto validate_routing_indices = [&](std::size_t closure_size) {
        if (is_fcall) {
            validate_routing_self_consistency(host_gather, quant_unpack_gather, param_base, closure_size);
        } else {
            const bool skip_param_base_bound_check = ov::npuw::attn::hfa_owns_function_params(pipeline);
            ov::npuw::validate_submodel_indices(host_gather,
                                                quant_unpack_gather,
                                                param_base,
                                                closure_size,
                                                static_cast<bool>(compiled_model),
                                                compiled_model ? compiled_model->inputs().size() : 0u,
                                                skip_param_base_bound_check);
        }
    };

    if (ctx.is_weightless) {
        serialize_weightless_tensors(scales);
        serialize_weightless_tensors(zerops);

        std::size_t closure_size = closure_desc.closure.size();
        stream & closure_size;
        validate_routing_indices(closure_size);
        if (stream.input()) {
            validate_closure_metadata_sizes(closure_size,
                                            closure_size,
                                            closure_desc.is_remote.size(),
                                            closure_desc.closure_uid.size(),
                                            scales.size(),
                                            zerops.size());
        }
        std::vector<ov::Tensor> cpu_closures;
        std::vector<std::size_t> cpu_closure_ids;
        std::vector<ov::npuw::weights::LazyTensor> non_cpu_tensors;
        std::vector<std::size_t> non_cpu_tensors_ids;
        if (stream.output()) {
            for (std::size_t cidx = 0; cidx < closure_desc.closure.size(); ++cidx) {
                if (closure_desc.closure_uid[cidx] == -1) {
                    cpu_closure_ids.push_back(cidx);
                    cpu_closures.push_back(closure_desc.closure[cidx]);
                } else {
                    non_cpu_tensors_ids.push_back(cidx);
                    non_cpu_tensors.push_back(lazy_closure[cidx]);
                }
            }
            stream & cpu_closure_ids;
            serialize_weightless_tensors(cpu_closures);
            stream & non_cpu_tensors_ids & non_cpu_tensors;
        } else {
            closure_desc.closure.resize(closure_size);
            lazy_closure.resize(closure_size);
            stream & cpu_closure_ids;
            serialize_weightless_tensors(cpu_closures);
            NPUW_ASSERT(cpu_closure_ids.size() == cpu_closures.size() &&
                        "Malformed ORC blob: CPU closure ids count does not match CPU closure tensor count");
            stream & non_cpu_tensors_ids & non_cpu_tensors;
            NPUW_ASSERT(non_cpu_tensors_ids.size() == non_cpu_tensors.size() &&
                        "Malformed ORC blob: non-CPU closure ids count does not match non-CPU tensor count");
            std::vector<bool> seen(closure_size, false);
            for (std::size_t tidx = 0; tidx < cpu_closure_ids.size(); ++tidx) {
                const auto idx = cpu_closure_ids[tidx];
                NPUW_ASSERT(idx < closure_size && "Malformed ORC blob: CPU closure index is out of range");
                NPUW_ASSERT(!seen[idx] && "Malformed ORC blob: duplicate closure index");
                NPUW_ASSERT(closure_desc.closure_uid[idx] == -1 &&
                            "Malformed ORC blob: CPU closure id does not match closure_uid classification");
                NPUW_ASSERT(cpu_closures[tidx] && "Malformed ORC blob: CPU closure tensor is uninitialized");
                seen[idx] = true;
            }
            for (std::size_t ltidx = 0; ltidx < non_cpu_tensors_ids.size(); ++ltidx) {
                const auto idx = non_cpu_tensors_ids[ltidx];
                NPUW_ASSERT(idx < closure_size && "Malformed ORC blob: non-CPU closure index is out of range");
                NPUW_ASSERT(!seen[idx] && "Malformed ORC blob: duplicate closure index");
                NPUW_ASSERT(closure_desc.closure_uid[idx] != -1 &&
                            "Malformed ORC blob: non-CPU closure id does not match closure_uid classification");
                NPUW_ASSERT(non_cpu_tensors[ltidx] && "Malformed ORC blob: non-CPU closure tensor is uninitialized");
                seen[idx] = true;
            }
            NPUW_ASSERT(std::all_of(seen.begin(),
                                    seen.end(),
                                    [](bool is_seen) {
                                        return is_seen;
                                    }) &&
                        "Malformed ORC blob: closure ids do not cover the closure");
            std::size_t tidx = 0;
            for (const auto& idx : cpu_closure_ids) {
                closure_desc.closure[idx] = std::move(cpu_closures[tidx++]);
            }
            std::size_t ltidx = 0;
            for (const auto& idx : non_cpu_tensors_ids) {
                lazy_closure[idx] = std::move(non_cpu_tensors[ltidx++]);
            }
            if constexpr (std::is_same_v<WeightsCtx, ImportWeightsContext>) {
                for (std::size_t cidx = 0; cidx < closure_desc.closure.size(); ++cidx) {
                    if (closure_desc.closure_uid[cidx] != -1 && lazy_closure[cidx]) {
                        lazy_closure[cidx].read_weight(ctx);
                    }
                }
            }
        }
    } else {
        stream & scales & zerops;

        std::size_t closure_size = closure_desc.closure.size();
        stream & closure_size;
        validate_routing_indices(closure_size);
        if (stream.input()) {
            validate_closure_metadata_sizes(closure_size,
                                            closure_size,
                                            closure_desc.is_remote.size(),
                                            closure_desc.closure_uid.size(),
                                            scales.size(),
                                            zerops.size());
        }
        std::vector<std::size_t> cpu_closure_ids;
        if (stream.output()) {
            std::vector<ov::Tensor> cpu_closures;
            for (std::size_t cidx = 0; cidx < closure_desc.closure.size(); ++cidx) {
                if (closure_desc.closure_uid[cidx] == -1) {
                    cpu_closure_ids.push_back(cidx);
                    cpu_closures.push_back(closure_desc.closure[cidx]);
                }
            }
            stream & cpu_closure_ids;
            for (auto& tensor : cpu_closures) {
                stream & tensor;
            }
        } else {
            stream & cpu_closure_ids;
            closure_desc.closure.resize(closure_size);
            for (const auto& cidx : cpu_closure_ids) {
                NPUW_ASSERT(cidx < closure_size && "Malformed ORC blob: CPU closure index is out of range");
                stream & closure_desc.closure[cidx];
            }
        }
    }

    LOG_DEBUG("DONE.");
}

void ov::npuw::CompiledModel::CompiledModelDesc::serialize(ov::npuw::s11n::Stream& stream,
                                                           const ov::npuw::s11n::ExportWeightsContext& ctx,
                                                           std::optional<std::size_t> orc_device_index) {
    OPENVINO_ASSERT(stream.output(), "CompiledModelDesc serialization requires an output stream");
    serialize_impl<ov::npuw::s11n::ExportWeightsContext>(stream, ctx, orc_device_index, nullptr);
}

void ov::npuw::CompiledModel::CompiledModelDesc::deserialize(
    ov::npuw::s11n::Stream& stream,
    const ov::npuw::s11n::ImportWeightsContext& ctx,
    const ov::npuw::s11n::SubmodelDeserializeCtx* submodel_ctx) {
    OPENVINO_ASSERT(stream.input(), "CompiledModelDesc deserialization requires an input stream");
    serialize_impl<ov::npuw::s11n::ImportWeightsContext>(stream, ctx, std::nullopt, submodel_ctx);
}

ov::npuw::CompiledModel::~CompiledModel() {
    if (m_eval_future.valid()) {
        m_eval_future.wait();
    }
}

void ov::npuw::CompiledModel::export_model(std::ostream& raw_stream) const {
    serialize_orc(raw_stream);
}

std::shared_ptr<ov::npuw::CompiledModel> ov::npuw::CompiledModel::import_model(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    if (!ov::npuw::orc::is_orc(stream).has_value()) {
        OPENVINO_THROW("Legacy flat NPUW CompiledModel blobs are no longer supported. Re-export the model with the "
                       "current OpenVINO package.");
    }
    return deserialize_orc(stream, plugin, properties);
}

void ov::npuw::CompiledModel::ensure_phase0_compatibility() const {
    for (std::size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        const auto& subm = m_compiled_submodels[idx];
        const auto name = format_subgraph_name(idx, "");
        const auto real_idx = subm.replaced_by.value_or(idx);
        const auto device = target_device(real_idx);
        auto fail = [&](const auto& feature) {
            OPENVINO_THROW("Cannot produce ORC-compatible blob: subgraph ",
                           idx,
                           " (\"",
                           name,
                           "\") has ",
                           feature,
                           " - not yet versioned for NPUW phase 0. Recompile without NPUW_ENSURE_COMPATIBILITY or wait "
                           "for a later phase.");
        };

        if (!ov::npuw::util::starts_with(device, "NPU")) {
            fail(std::string("device \"") + device + "\"");
        }
        if (subm.spatial.has_value()) {
            fail("Spatial");
        }
        if (ov::npuw::attn::get_compiled_dynamic(subm.pipeline.context) != nullptr) {
            fail("Attention");
        }
        if (ov::npuw::attn::get_compiled_pyramid(subm.pipeline.context) != nullptr) {
            fail("PyramidAttention");
        }
        if (ov::npuw::attn::get_compiled_hfa(subm.pipeline.context) != nullptr) {
            fail("HostFlashAttention");
        }
        if (ov::npuw::moe::get_compiled_experts(subm.pipeline.context) != nullptr) {
            fail("MoEExperts");
        }
        if (ov::npuw::moe::get_compiled_downstream(subm.pipeline.context) != nullptr) {
            fail("MoEDownstream");
        }
        if (subm.pipeline.runtime_behavior.has_value()) {
            fail("runtime behavior");
        }
    }
}

void ov::npuw::CompiledModel::serialize_orc(std::ostream& stream) const {
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA);
    serialize_orc_container(stream, true, get_encrypt_callback(non_npuw_props()));
}

void ov::npuw::CompiledModel::serialize_orc_container(std::ostream& stream,
                                                      bool include_weights_bank,
                                                      const std::function<std::string(const std::string&)>& encrypt,
                                                      const ov::npuw::s11n::BF16Cache* bf16_consts) const {
    using namespace ov::npuw;

    validate_submodels(m_compiled_submodels);

    if (m_cfg.get<::intel_npu::NPUW_ENSURE_COMPATIBILITY>()) {
        if (encrypt) {
            OPENVINO_THROW("Cannot produce ORC-compatible blob: encrypted export is not yet supported in "
                           "NPUW_ENSURE_COMPATIBILITY mode");
        }
        ensure_phase0_compatibility();
    }

    // The callbacks and the sharing context are never stored, drop them before the values are made storable
    ov::AnyMap stored_props = non_npuw_props();
    stored_props.erase(ov::cache_encryption_callbacks.name());
    stored_props.erase(ov::internal::model_sharing_context.name());
    const ov::AnyMap serializable_props = make_exported_properties(std::move(stored_props), [this] {
        return effective_profiling_type();
    });
    bool is_weightless = should_use_weightless_flow(serializable_props, m_cfg, m_const_to_offset);
    if (include_weights_bank && !is_weightless) {
        warn_offline_weights_unimportable();
    }
    LOG_INFO("Serialization will be done via " << (is_weightless ? "weightless" : "flow with weights") << ".");
    // For top-level CompiledModel export we serialize this model's own BF16 cache.
    // For nested export (e.g. inside LLMCompiledModel) the parent may provide a
    // cache collected before graph splitting / BF16->FP16 conversion, and that
    // propagated view must win so weightless import can reconstruct tensors correctly.
    const auto& bf16_cache = bf16_consts != nullptr ? *bf16_consts : m_bf16_consts;

    s11n::ExportWeightsContext weights_ctx{is_weightless, m_const_to_offset};

    auto write_children = [&](std::ostream& body_stream) {
        for (std::size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
            auto& subm = const_cast<CompiledModelDesc&>(m_compiled_submodels[idx]);
            const auto real_idx = subm.replaced_by.value_or(idx);
            const auto device_index = real_idx == idx ? serialization_device_index(real_idx) : 0u;
            ov::npuw::orc::with_leaf_section(body_stream,
                                             CompiledModelDesc::kOrcType,
                                             CompiledModelDesc::kOrcVersion,
                                             [&] {
                                                 auto desc_stream = ov::npuw::s11n::Stream::writer(body_stream);
                                                 subm.serialize(desc_stream, weights_ctx, device_index);
                                             });
        }

        if (include_weights_bank) {
            ov::npuw::orc::with_leaf_section(body_stream, weights::Bank::kOrcType, weights::Bank::kOrcVersion, [&] {
                auto weights_stream = ov::npuw::s11n::Stream::writer(body_stream);
                auto bank_name = m_weights_bank->get_name();
                weights_stream & bank_name;
                if (!is_weightless) {
                    weights_stream&* m_weights_bank;
                }
            });
        }
    };

    const auto root_flags =
        encrypt ? static_cast<ov::npuw::orc::SectionFlags>(ov::npuw::orc::SectionFlag::ENCRYPTED) : 0u;
    ov::npuw::orc::with_section(stream, kOrcType, kOrcVersion, root_flags, [&] {
        ov::npuw::orc::with_leaf_section(stream, ov::npuw::orc::META_SECTION_TYPE, 0u, [&] {
            auto meta_stream = ov::npuw::s11n::Stream::writer(stream);
            meta_stream & m_name;
            meta_stream& inputs() & outputs();
            meta_stream & m_inputs_to_submodels_inputs & m_outputs_to_submodels_outputs & m_param_subscribers &
                m_submodels_input_to_prev_output;
            meta_stream & m_dev_list;
            meta_stream& const_cast<::intel_npu::Config&>(m_cfg);
            meta_stream & serializable_props;
            meta_stream & is_weightless;
            // Persist the BF16 interpretation map that weightless import later feeds
            // into LazyTensor::read_weight() when it decides whether raw bytes should
            // be read as FP16 directly or converted from BF16 source storage.
            meta_stream& const_cast<ov::npuw::s11n::BF16Cache&>(bf16_cache);
            if (encrypt) {
                std::stringstream payload_stream(std::ios::in | std::ios::out | std::ios::binary);
                write_children(payload_stream);
                auto encrypted_payload = encrypt(payload_stream.str());
                meta_stream & encrypted_payload;
            }
        });
        if (!encrypt) {
            write_children(stream);
        }
    });
}

std::shared_ptr<ov::npuw::CompiledModel> ov::npuw::CompiledModel::deserialize_orc(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties) {
    const auto header = ov::npuw::orc::read_file_header(stream);
    if (header.schema_uuid != ov::npuw::orc::schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA) {
        OPENVINO_THROW("Unsupported ORC schema for NPUW CompiledModel");
    }
    return deserialize_orc_container(stream, plugin, properties, true, {});
}

std::shared_ptr<ov::npuw::CompiledModel> ov::npuw::CompiledModel::deserialize_orc_container(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties,
    bool require_weights_bank,
    const std::function<std::string(const std::string&)>& decrypt) {
    ov::npuw::orc::ScopedReadSection root(stream);
    if (root.header().type != kOrcType || root.header().version > kOrcVersion ||
        ov::npuw::orc::has_flag(root.header().flags, ov::npuw::orc::SectionFlag::LEAF)) {
        OPENVINO_THROW("Unsupported ORC NPUW root section");
    }

    // Variables populated during metadata read but used in the child-reading
    // phase below.  Extracted before the version branch so both paths share
    // the same child-consuming lambdas.
    std::shared_ptr<ov::npuw::CompiledModel> compiled;
    bool is_weightless = false;
    std::string encrypted_payload;

    const bool encrypted = ov::npuw::orc::has_flag(root.header().flags, ov::npuw::orc::SectionFlag::ENCRYPTED);

    // Read the model-level metadata fields.  In v0 these were written as raw
    // s11n bytes directly into the container body; v1 wraps them in an
    // explicit META leaf child so the section tree is fully self-describing.
    // Which of the properties the submodels were imported with they really got
    std::shared_ptr<ov::npuw::import_props::ImportTracker> import_tracker;
    std::unordered_set<std::string> compile_time_props;
    auto read_meta_fields = [&](ov::npuw::s11n::Stream meta_stream) {
        std::string model_name;
        ov::ParameterVector parameters;
        ov::NodeVector results;
        meta_stream & model_name & parameters & results;

        auto ov_model = std::make_shared<ov::Model>(ov::as_output_vector(results), parameters, model_name);
        compiled = std::make_shared<ov::npuw::CompiledModel>(ov_model, plugin, true);
        compiled->m_name = std::move(model_name);
        meta_stream & compiled->m_inputs_to_submodels_inputs & compiled->m_outputs_to_submodels_outputs &
            compiled->m_param_subscribers & compiled->m_submodels_input_to_prev_output;
        meta_stream & compiled->m_dev_list;
        meta_stream & compiled->m_cfg;
        compiled->m_cfg.parseEnvVars();
        // NPUW_WEIGHTS_BANK_NONCOHERENT is UNCACHED: its value is not part of the blob, so a blob compiled with one
        // value must honour the one requested for this import. An explicit property wins over the environment.
        if (const auto it = properties.find(std::string(::intel_npu::NPUW_WEIGHTS_BANK_NONCOHERENT::key()));
            it != properties.end()) {
            compiled->m_cfg.update(any_copy(ov::AnyMap{{it->first, it->second}}));
        }
        meta_stream & compiled->m_non_npuw_props;
        meta_stream & is_weightless;
        meta_stream & compiled->m_bf16_consts;
        if (encrypted) {
            meta_stream & encrypted_payload;
        }

        // Import-time properties override the saved ones, except the compile-time-only options
        // (the blob keeps the values it was compiled with). The result is kept in m_non_npuw_props,
        // so a model exported again keeps it as its defaults, like the compile-time properties.
        compile_time_props = get_compile_time_properties(plugin);
        import_tracker = std::make_shared<ov::npuw::import_props::ImportTracker>(
            compiled->m_cfg.get<::intel_npu::NPUW_UNFOLD_IREQS>());
        compiled->m_non_npuw_props = drop_unsupported_runtime_options(
            merge_import_properties(std::move(compiled->m_non_npuw_props), properties, compile_time_props),
            plugin);
        pair_disabled_profiling(compiled->m_non_npuw_props, properties, [&] {
            return compiled->effective_profiling_type();
        });

        // The per-device config the submodels are imported with, which set_property() updates. The
        // devices are the ones saved in the blob: the submodels are imported there.
        // The NPU plugin itself skips the compile-time options on import.
        compiled->m_meta_devices =
            ov::npuw::get_import_properties_per_device(plugin, compiled->m_dev_list, compiled->m_non_npuw_props);
        ov::npuw::import_props::erase_process_wide_properties(compiled->m_meta_devices);

        // Report only the options which some submodel really received (e.g. a CPU-only blob ignores them)
        drop_unapplied_runtime_options(compiled->m_non_npuw_props, compiled->m_meta_devices);
    };

    if (root.header().version == 0) {
        // v0: metadata written as raw s11n bytes at the start of the container body.
        read_meta_fields(root.reader());
    } else if (root.header().version == 1) {
        // v1: metadata wrapped in a META leaf child section.
        ov::npuw::orc::ScopedReadSection meta(stream, root.remaining());
        if (meta.header().type != ov::npuw::orc::META_SECTION_TYPE ||
            !ov::npuw::orc::has_flag(meta.header().flags, ov::npuw::orc::SectionFlag::LEAF)) {
            OPENVINO_THROW("Expected ORC NPUW metadata section, got type ", meta.header().type);
        }
        read_meta_fields(meta.reader());
        meta.expect_end();
    } else {
        OPENVINO_THROW("Unsupported ORC NPUW PartitionedModel version ", root.header().version);
    }

    compiled->m_import_weights_ctx = make_import_weights_ctx(properties, is_weightless, compiled->m_bf16_consts);
    bool have_weights = false;
    auto consume_submodel = [&](ov::npuw::orc::ScopedReadSection& child) {
        if (child.header().version != CompiledModelDesc::kOrcVersion) {
            OPENVINO_THROW("Unsupported ORC NPUW subgraph version ", child.header().version);
        }

        compiled->m_compiled_submodels.emplace_back();
        auto& submodel = compiled->m_compiled_submodels.back();
        auto child_stream = child.reader();
        ov::npuw::s11n::SubmodelDeserializeCtx submodel_ctx(
            plugin,
            submodel.compiled_model,
            [&](std::size_t device_index) {
                return compiled->m_dev_list.at(device_index);
            },
            [&](const std::string& device) {
                return make_submodel_import_config(device,
                                                   compiled->m_cfg,
                                                   compiled->m_meta_devices,
                                                   compile_time_props);
            });
        submodel_ctx.import_tracker = import_tracker;
        submodel.deserialize(child_stream, compiled->m_import_weights_ctx, &submodel_ctx);
        child.expect_end();
    };

    auto consume_weights_bank = [&](ov::npuw::orc::ScopedReadSection& child) {
        if (child.header().type != weights::Bank::kOrcType) {
            OPENVINO_THROW("Unexpected ORC child type ID ", child.header().type, " in NPUW CompiledModel container");
        }
        if (child.header().version != weights::Bank::kOrcVersion) {
            OPENVINO_THROW("Unsupported ORC NPUW weights version ", child.header().version);
        }

        auto child_stream = child.reader();
        std::string bank_name;
        child_stream & bank_name;
        compiled->m_weights_bank = ov::npuw::weights::bank(bank_name, compiled->get_plugin()->get_core(), "");
        if (is_weightless) {
            child.expect_end();
            compiled->finalize_weights_bank();
        } else {
            child_stream& * compiled->m_weights_bank;
            child.expect_end();
            compiled->reconstruct_closure();
        }
        have_weights = true;
    };

    // Reads each child header once and consumes submodels; returns the first non-submodel child.
    auto consume_submodels = [&](std::istream& source, const auto& remaining_in_parent) {
        while (const auto available = remaining_in_parent()) {
            ov::npuw::orc::ScopedReadSection child(source, available);
            if (child.header().type != CompiledModelDesc::kOrcType) {
                return std::optional<ov::npuw::orc::ScopedReadSection>(child);
            }
            consume_submodel(child);
        }
        return std::optional<ov::npuw::orc::ScopedReadSection>();
    };

    if (encrypted) {
        root.expect_end();

        const auto decrypt_fn = decrypt ? decrypt : get_decrypt_callback_or_throw(properties);
        std::istringstream decrypted_stream(decrypt_fn(encrypted_payload));
        auto decrypted_reader = ov::npuw::orc::Stream::reader(decrypted_stream);
        auto bank_section = consume_submodels(decrypted_stream, [&] {
            return decrypted_reader.remaining();
        });
        // Validate before consuming the weights bank: closure reconstruction can dereference
        // replaced_by and routing indices.
        validate_import_routing_tables(compiled);
        if (require_weights_bank) {
            if (!bank_section) {
                OPENVINO_THROW("Missing ORC weights bank container");
            }
            consume_weights_bank(*bank_section);
        }
    } else {
        auto bank_section = consume_submodels(stream, [&] {
            return root.remaining();
        });
        // Validate before consuming the weights bank: closure reconstruction can dereference
        // replaced_by and routing indices.
        validate_import_routing_tables(compiled);
        if (require_weights_bank) {
            if (!bank_section) {
                OPENVINO_THROW("Missing ORC weights bank container");
            }
            consume_weights_bank(*bank_section);
        } else if (bank_section) {
            OPENVINO_THROW("Unexpected ORC child after CompiledModelDesc containers");
        }
        root.expect_end();
    }

    if (require_weights_bank && !have_weights) {
        OPENVINO_THROW("Missing ORC weights bank container");
    }

    validate_submodels(compiled->m_compiled_submodels);
    validate_import_routing_tables(compiled);

    // A submodel which refused the forwarded properties was imported without them: don't report or
    // save what none of the submodels uses
    drop_refused_properties(compiled->m_non_npuw_props, compiled->m_meta_devices, *import_tracker);
    drop_unapplied_runtime_options(compiled->m_non_npuw_props, compiled->m_meta_devices, *import_tracker);

    compiled->implement_properties();
    return compiled;
}

void ov::npuw::CompiledModel::validate_import_routing_tables(const std::shared_ptr<CompiledModel>& compiled) {
    const auto num_submodels = compiled->m_compiled_submodels.size();

    // The NO_LINK sentinel is only meaningful for global inputs (a Parameter may be unused by
    // any submodel). Every other table is dereferenced without checking for it, so accepting the
    // sentinel there would turn a malformed blob into an out-of-bounds access at infer-request time.
    const auto ensure_submodel_index = [&](const char* table_name,
                                           std::size_t owner_idx,
                                           const char* field_name,
                                           const auto& link,
                                           bool allow_no_link) {
        if (link == CompiledModel::NO_LINK) {
            if (allow_no_link) {
                return;
            }
            OPENVINO_THROW("Invalid ", table_name, "[", owner_idx, "] ", field_name, " link: NO_LINK is not allowed");
        }
        if (link.first >= num_submodels) {
            OPENVINO_THROW("Invalid ",
                           table_name,
                           "[",
                           owner_idx,
                           "] ",
                           field_name,
                           " submodel index ",
                           link.first,
                           " (submodel count: ",
                           num_submodels,
                           ")");
        }
    };

    const auto ensure_input_port_index =
        [&](const char* table_name, std::size_t owner_idx, const auto& link, bool allow_no_link) {
            ensure_submodel_index(table_name, owner_idx, "input", link, allow_no_link);
            if (link == CompiledModel::NO_LINK) {
                return;
            }
            const auto real_idx = compiled->m_compiled_submodels.at(link.first).replaced_by.value_or(link.first);
            const auto& submodel_desc = compiled->m_compiled_submodels.at(real_idx);
            if (submodel_desc.compiled_model == nullptr) {
                return;
            }
            // HFA with block or quantized KV has more function params than its tile model's inputs.
            // Routed ports are function params, all of them are before the closure.
            const std::size_t n_inputs = ov::npuw::attn::hfa_owns_function_params(submodel_desc.pipeline)
                                             ? submodel_desc.param_base
                                             : submodel_desc.compiled_model->inputs().size();
            if (link.second >= n_inputs) {
                OPENVINO_THROW("Invalid ",
                               table_name,
                               "[",
                               owner_idx,
                               "] input port index ",
                               link.second,
                               " for submodel ",
                               link.first,
                               " (inputs: ",
                               n_inputs,
                               ")");
            }
        };

    const auto ensure_output_port_index =
        [&](const char* table_name, std::size_t owner_idx, const auto& link, bool allow_no_link) {
            ensure_submodel_index(table_name, owner_idx, "output", link, allow_no_link);
            if (link == CompiledModel::NO_LINK) {
                return;
            }
            const auto real_idx = compiled->m_compiled_submodels.at(link.first).replaced_by.value_or(link.first);
            const auto& submodel_desc = compiled->m_compiled_submodels.at(real_idx);
            if (submodel_desc.compiled_model != nullptr &&
                link.second >= submodel_desc.compiled_model->outputs().size()) {
                OPENVINO_THROW("Invalid ",
                               table_name,
                               "[",
                               owner_idx,
                               "] output port index ",
                               link.second,
                               " for submodel ",
                               link.first,
                               " (outputs: ",
                               submodel_desc.compiled_model->outputs().size(),
                               ")");
            }
        };

    for (std::size_t idx = 0u; idx < compiled->m_compiled_submodels.size(); ++idx) {
        const auto& submodel_desc = compiled->m_compiled_submodels[idx];
        if (submodel_desc.replaced_by.has_value() && submodel_desc.replaced_by.value() >= num_submodels) {
            OPENVINO_THROW("Invalid m_compiled_submodels[",
                           idx,
                           "].replaced_by index ",
                           submodel_desc.replaced_by.value(),
                           " (submodel count: ",
                           num_submodels,
                           ")");
        }
        if (submodel_desc.replaced_by.has_value() &&
            compiled->m_compiled_submodels[submodel_desc.replaced_by.value()].compiled_model == nullptr) {
            OPENVINO_THROW("Invalid m_compiled_submodels[",
                           idx,
                           "].replaced_by target ",
                           submodel_desc.replaced_by.value(),
                           " has no compiled model");
        }
    }

    if (compiled->m_inputs_to_submodels_inputs.size() != compiled->inputs().size()) {
        OPENVINO_THROW("Invalid m_inputs_to_submodels_inputs size ",
                       compiled->m_inputs_to_submodels_inputs.size(),
                       " (expected ",
                       compiled->inputs().size(),
                       ")");
    }

    if (compiled->m_outputs_to_submodels_outputs.size() != compiled->outputs().size()) {
        OPENVINO_THROW("Invalid m_outputs_to_submodels_outputs size ",
                       compiled->m_outputs_to_submodels_outputs.size(),
                       " (expected ",
                       compiled->outputs().size(),
                       ")");
    }

    for (std::size_t idx = 0u; idx < compiled->m_inputs_to_submodels_inputs.size(); ++idx) {
        ensure_input_port_index("m_inputs_to_submodels_inputs", idx, compiled->m_inputs_to_submodels_inputs[idx], true);
    }

    for (std::size_t idx = 0u; idx < compiled->m_outputs_to_submodels_outputs.size(); ++idx) {
        ensure_output_port_index("m_outputs_to_submodels_outputs",
                                 idx,
                                 compiled->m_outputs_to_submodels_outputs[idx],
                                 false);
    }

    for (const auto& kvp : compiled->m_param_subscribers) {
        const auto input_idx = kvp.first;
        if (input_idx >= compiled->m_inputs_to_submodels_inputs.size()) {
            OPENVINO_THROW("Invalid m_param_subscribers key ",
                           input_idx,
                           " (inputs: ",
                           compiled->m_inputs_to_submodels_inputs.size(),
                           ")");
        }
        for (const auto& link_to : kvp.second) {
            ensure_input_port_index("m_param_subscribers", input_idx, link_to, false);
        }
    }

    std::size_t routing_idx = 0u;
    for (const auto& kvp : compiled->m_submodels_input_to_prev_output) {
        ensure_input_port_index("m_submodels_input_to_prev_output", routing_idx, kvp.first, false);
        ensure_output_port_index("m_submodels_input_to_prev_output", routing_idx, kvp.second, false);
        ++routing_idx;
    }
}

void ov::npuw::CompiledModel::serialize(std::ostream& stream, const ov::npuw::s11n::CompiledContext& enc_ctx) const {
    if (enc_ctx.encrypted) {
        NPUW_ASSERT(enc_ctx.encrypt && "Encryption function isn't provided!");
    }
    // Preserve the caller-provided BF16 cache for nested serialization.
    // LLMCompiledModel relies on this to pass original-model BF16 metadata down
    // into child CompiledModel blobs.
    serialize_orc_container(stream,
                            false,
                            enc_ctx.encrypted ? enc_ctx.encrypt : std::function<std::string(const std::string&)>{},
                            &enc_ctx.bf16_consts);
}

std::shared_ptr<ov::npuw::CompiledModel> ov::npuw::CompiledModel::deserialize(
    std::istream& stream,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const ov::AnyMap& properties,
    const ov::npuw::s11n::CompiledContext& enc_ctx) {
    if (enc_ctx.encrypted) {
        NPUW_ASSERT(enc_ctx.decrypt && "Decryption function isn't provided!");
    }
    return deserialize_orc_container(
        stream,
        plugin,
        properties,
        false,
        enc_ctx.encrypted ? enc_ctx.decrypt : std::function<std::string(const std::string&)>{});
}

void ov::npuw::CompiledModel::reconstruct_closure() {
    for (size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        auto& comp_model_desc = m_compiled_submodels[idx];

        // Skip optimized out and non-functions
        if (!comp_model_desc.compiled_model && !comp_model_desc.replaced_by) {
            continue;
        }

        const auto real_idx = comp_model_desc.replaced_by.value_or(idx);
        auto& desc_closure = comp_model_desc.closure.get();

        validate_closure_metadata_sizes(desc_closure.closure.size(),
                                        desc_closure.closure.size(),
                                        desc_closure.is_remote.size(),
                                        desc_closure.closure_uid.size(),
                                        comp_model_desc.scales.size(),
                                        comp_model_desc.zerops.size());

        for (std::size_t cidx = 0; cidx < desc_closure.closure.size(); ++cidx) {
            if (desc_closure.closure[cidx]) {
                // host-side closure - already set, do nothing
                NPUW_ASSERT(!desc_closure.is_remote[cidx]);
                continue;
            }
            NPUW_ASSERT(desc_closure.closure_uid[cidx] != -1);
            desc_closure.closure[cidx] =
                m_weights_bank->get(desc_closure.closure_uid[cidx], weights_bank_device(real_idx));
            // The serialized flag reflects the exporting side: an offline compile keeps weights in plain host
            // memory (false), but the bank restored here may hold NPU host tensors. Derive it from the bank,
            // as finalize_weights_bank() does, so those tensors are bound directly instead of copied.
            desc_closure.is_remote[cidx] = m_weights_bank->is_remote(desc_closure.closure_uid[cidx]);
        }
    }
}

std::size_t ov::npuw::CompiledModel::num_submodels() const {
    return m_compiled_submodels.size();
}

bool ov::npuw::CompiledModel::attention_dynamic_enabled() const {
    return m_cfg.get<::intel_npu::NPUW_ATTN_DYN>();
}

bool ov::npuw::CompiledModel::attention_no_copy() const {
    return m_cfg.get<::intel_npu::NPUW_ATTN_NO_COPY>();
}

std::shared_ptr<ov::npuw::weights::Bank> ov::npuw::CompiledModel::get_weights_bank() const {
    return m_weights_bank;
}

void ov::npuw::CompiledModel::set_weights_bank(std::shared_ptr<ov::npuw::weights::Bank> bank) {
    m_weights_bank = std::move(bank);
}

void ov::npuw::CompiledModel::finalize_weights_bank() {
    LOG_INFO("Finalizing weights bank...");
    // A bank is shared by name between models and keeps the first allocation of every weight, so models with
    // different NPUW_WEIGHTS_BANK_NONCOHERENT values get the first model's policy (a warning is logged here, before
    // the async work starts)
    for (std::size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        const auto& desc = m_compiled_submodels[idx];
        if ((desc.compiled_model || desc.replaced_by) &&
            ov::npuw::util::starts_with(submodel_device(desc.replaced_by.value_or(idx)), "NPU")) {
            m_weights_bank->claim_noncoherent_policy(m_cfg.get<::intel_npu::NPUW_WEIGHTS_BANK_NONCOHERENT>());
            break;
        }
    }
    // Fix the bank key of every subgraph before the asynchronous work starts: a runtime failover (e.g. during infer
    // request creation) changes the execution device, and weights must be looked up under the key they were put in
    std::vector<std::string> bank_devices(m_compiled_submodels.size());
    for (std::size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        const auto& desc = m_compiled_submodels[idx];
        if (desc.compiled_model || desc.replaced_by) {
            bank_devices[idx] = weights_bank_device(desc.replaced_by.value_or(idx));
        }
    }
    auto finalize_weights = [this, bank_devices]() {
        // Register lazy tensors
        for (std::size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
            auto& comp_model_desc = m_compiled_submodels[idx];

            // Skip optimized out and non-functions
            if (!comp_model_desc.compiled_model && !comp_model_desc.replaced_by) {
                continue;
            }

            validate_closure_metadata_sizes(comp_model_desc.closure.unsafe_get().closure.size(),
                                            comp_model_desc.lazy_closure.size(),
                                            comp_model_desc.closure.unsafe_get().is_remote.size(),
                                            comp_model_desc.closure.unsafe_get().closure_uid.size(),
                                            comp_model_desc.scales.size(),
                                            comp_model_desc.zerops.size());

            const std::string& preferred_device = bank_devices[idx];
            // NPUW_WEIGHTS_BANK_NONCOHERENT (default YES): allocate NPU-only weights as write-combined
            // (non-snooped) memory.
            // Set NPUW_WEIGHTS_BANK_NONCOHERENT=NO to keep them in regular cacheable memory.
            const bool noncoherent_weights = m_cfg.get<::intel_npu::NPUW_WEIGHTS_BANK_NONCOHERENT>();
            for (std::size_t tidx = 0; tidx < comp_model_desc.lazy_closure.size(); ++tidx) {
                if (comp_model_desc.closure.unsafe_get().closure[tidx]) {
                    continue;  // host-side closure
                }
                ov::AnyMap params;
                if (noncoherent_weights && !this->is_read_by_host(idx, tidx) &&
                    ov::npuw::util::starts_with(preferred_device, "NPU")) {
                    params.insert(ov::intel_npu::tensor_type(ov::intel_npu::TensorType::INPUT));
                }
                comp_model_desc.closure.unsafe_get().closure_uid[tidx] =
                    m_weights_bank->registerLT(comp_model_desc.lazy_closure[tidx], preferred_device, std::move(params));
            }
        }

        // Evaluate and allocate all LazyTensors inside the bank
        m_weights_bank->evaluate_and_allocate();

        // Set evaluated and allocated ov::Tensors to closures
        for (size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
            auto& comp_model_desc = m_compiled_submodels[idx];

            // Skip optimized out and non-functions
            if (!comp_model_desc.compiled_model && !comp_model_desc.replaced_by) {
                continue;
            }

            auto& desc_closure = comp_model_desc.closure.unsafe_get();

            for (std::size_t tidx = 0; tidx < desc_closure.closure.size(); ++tidx) {
                if (desc_closure.closure[tidx]) {
                    // host-side closure - already set, do nothing
                    desc_closure.is_remote[tidx] = false;
                    continue;
                }
                const auto& uid = desc_closure.closure_uid[tidx];
                NPUW_ASSERT(uid != -1);  // All tensors should be registered at this point
                desc_closure.closure[tidx] = m_weights_bank->get(uid, bank_devices[idx]);
                // FIXME: find a more reliable way to do so
                desc_closure.is_remote[tidx] = m_weights_bank->is_remote(uid);
            }
        }

        m_import_weights_ctx.reset();
    };

    m_eval_future = std::async(std::launch::async, finalize_weights);

    for (size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        auto& comp_model_desc = m_compiled_submodels[idx];

        // Skip optimized out and non-functions
        if (!comp_model_desc.compiled_model && !comp_model_desc.replaced_by) {
            continue;
        }

        comp_model_desc.closure.set_future(m_eval_future);
        comp_model_desc.off_device_weights = bank_devices[idx] == ov::npuw::weights::kOffDeviceBank;
    }

    LOG_INFO("Done.");
}

void ov::npuw::CompiledModel::detach_memory() {
    LOG_INFO("Detaching model & weight memory...");
    LOG_BLOCK();

    const bool no_runtime_fallback = !m_cfg.get<::intel_npu::NPUW_FALLBACK_EXEC>();

    for (size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        auto& comp_model_desc = m_compiled_submodels[idx];
        auto& proto_comp_model_desc = m_compiled_submodels[comp_model_desc.replaced_by.value_or(idx)];
        if (!proto_comp_model_desc.model || !proto_comp_model_desc.compiled_model) {
            continue;  // optimized-out OR already cleared - skip
        }

        // Ask the failsafe wrapper whether runtime fallover to another device is still
        // possible.  If it is, keep the ov::Model alive so the factory (which captures
        // it by weak_ptr) can recompile.  For non-failsafe compiled models (single
        // device) there is no fallback, so we can always release.
        bool can_clear = true;
        auto failsafe =
            std::dynamic_pointer_cast<ov::npuw::failsafe::CompiledModel>(proto_comp_model_desc.compiled_model._ptr);
        if (failsafe && !failsafe->is_at_last_device() && !no_runtime_fallback) {
            can_clear = false;
        }

        if (can_clear) {
            LOG_INFO("No fallback expected - clear the OV model for Subgraph[" << idx << "]");
            proto_comp_model_desc.model.reset();
        } else {
            LOG_INFO("Runtime fallback still possible - keeping OV model for Subgraph[" << idx << "]");
        }

        // No need to clear pyramid attention data - it's self-contained!
        // The _models_to_compile is already cleared in set_compiled_models()
        // and compiled::PyramidAttention only stores _compiled_models (not original models)
    }
    LOG_INFO("Done");
}

std::string ov::npuw::CompiledModel::global_mem_device() const {
    // Force globally set device if set
    const std::string& device_alloc = m_cfg.get<::intel_npu::NPUW_WEIGHTS_BANK_ALLOC>();
    if (!device_alloc.empty()) {
        return device_alloc;
    }

    // Check if there is at least 1 NPU submodel
    for (std::size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        auto& comp_model_desc = m_compiled_submodels[idx];
        if (!comp_model_desc.compiled_model) {
            continue;
        }
        if (ov::npuw::util::starts_with(submodel_device(idx), "NPU")) {
            return "NPU";
        }
    }

    return "CPU";
}

std::string ov::npuw::CompiledModel::funcall_mem_device(const std::size_t idx) const {
    // Force globally set device if set
    const std::string& device_alloc = m_cfg.get<::intel_npu::NPUW_WEIGHTS_BANK_ALLOC>();
    if (!device_alloc.empty()) {
        return device_alloc;
    }

    return submodel_device(idx);
}

void ov::npuw::CompiledModel::remove_long_output_names(const std::shared_ptr<ov::Model>& model) {
    NPUW_ASSERT(model.get() != nullptr);
    for (auto node : model->get_ordered_ops()) {
        for (auto&& output : node->outputs()) {
            const auto& tensor_names = output.get_tensor().get_names();
            if (tensor_names.size() > 32) {
                LOG_VERB(model->get_friendly_name() << " output " << output << " exceeds the name limit, removing...");
                output.get_tensor().set_names({});
            }
        }
    }
}

void ov::npuw::CompiledModel::fill_empty_tensor_names(const std::shared_ptr<ov::Model>& model) {
    NPUW_ASSERT(model.get() != nullptr);

    size_t in_tensor_idx = 0;
    size_t out_tensor_idx = 0;

    for (auto& input : model->inputs()) {
        const auto& tensor_names = input.get_tensor().get_names();
        if (tensor_names.empty()) {
            input.get_tensor().set_names({"npuw_in_tensor_" + std::to_string(in_tensor_idx)});
            LOG_VERB("Added input tensor name for " << model->get_friendly_name());
        }
        in_tensor_idx++;
    }
    for (auto& output : model->outputs()) {
        const auto& tensor_names = output.get_tensor().get_names();
        if (tensor_names.empty()) {
            output.get_tensor().set_names({"npuw_out_tensor_" + std::to_string(out_tensor_idx)});
            LOG_VERB("Added output tensor name for " << model->get_friendly_name());
        }
        out_tensor_idx++;
    }
}

void ov::npuw::CompiledModel::report_io() const {
    LOG_VERB("*** Partition graph ***");
    int idx_in = 0, idx_out = 0;  // FIXME: use indexed()
    for (const auto& to_submodel : m_inputs_to_submodels_inputs) {
        LOG_BLOCK();
        if (to_submodel == NO_LINK) {
            LOG_WARN("Input (Parameter) " << inputs()[idx_in]
                                          << " is not used by any subgraph. It happens sometimes,"
                                             " but better check your model");
            idx_in++;  // FIXME: PLEASE use indexed() here
            continue;
        }
        const auto& submodel_idx = to_submodel.first;
        const auto& input_idx = to_submodel.second;
        LOG_VERB("Input (Parameter) " << inputs()[idx_in] << " from Subgraph[" << submodel_idx << "]/" << input_idx);
        idx_in++;
    }
    for (const auto& from_submodel : m_outputs_to_submodels_outputs) {
        NPUW_ASSERT(from_submodel != NO_LINK);
        LOG_BLOCK();  // in fact, to_submodel <is> from_submodel here, but who cares
        const auto& submodel_idx = from_submodel.first;
        const auto& output_idx = from_submodel.second;
        LOG_VERB("Output (Result) " << outputs()[idx_out] << " from Subgraph[" << submodel_idx << "]/" << output_idx);
        idx_out++;
    }
}

bool ov::npuw::CompiledModel::compile_for_success(std::size_t id, const std::vector<std::string>& devices) {
    if (m_compiled_submodels[id].replaced_by && m_compiled_submodels[id].replaced_by != id) {
        LOG_BLOCK();
        LOG_INFO("Skip compilation for Subgraph[" << id
                                                  << "] "
                                                     "as it was already compiled (function)");
        return true;
    }

    auto& desc = m_compiled_submodels[id];
    if (devices.empty()) {
        return false;
    }

    // Apply NPU workarounds: pre-filter devices that would trigger unrecoverable failures.
    // These checks apply only to the main model compilation (not MoE/pyramid/HFA sub-models).
    std::vector<std::string> main_candidates;
    for (const auto& device : devices) {
        if (npuw::util::starts_with(device, "NPU")) {
            if (desc.model->inputs().empty()) {
                LOG_INFO("Avoid compilation for " << device << " as the model should be constant-folded");
                dump_on_fail(id, device, "Avoided due to workaround");
                continue;
            }
            if (ov::npuw::attn::get_compiled_dynamic(desc.pipeline.context) != nullptr) {
                bool has_dynamic = false;
                for (const auto& input : desc.model->inputs()) {
                    if (input.get_partial_shape().is_dynamic()) {
                        has_dynamic = true;
                        break;
                    }
                }
                if (has_dynamic) {
                    LOG_INFO("Avoid compilation for " << device << " as attention model has dynamic shapes");
                    dump_on_fail(id, device, "Avoided due to dynamic shapes");
                    continue;
                }
            }
        }
        main_candidates.push_back(device);
    }
    if (main_candidates.empty()) {
        return false;
    }

    // Factory builder: returns a failsafe::CompiledModel::Factory for the given model+suffix.
    // Captures the model as weak_ptr so that detach_memory() can truly release it when
    // no runtime fallback is expected. If the model has been cleared and failover fires
    // anyway, the lock() fails and the factory throws, which failsafe propagates correctly.
    auto make_factory = [this](const std::shared_ptr<ov::Model>& model,
                               const std::string& profile_suffix) -> ov::npuw::failsafe::CompiledModel::Factory {
        std::weak_ptr<ov::Model> weak_model = model;
        return [this, weak_model, profile_suffix](const std::string& device) -> ov::SoPtr<ov::ICompiledModel> {
            auto locked_model = weak_model.lock();
            OPENVINO_ASSERT(locked_model, "Failsafe factory: ov::Model was released before recompilation");
            ov::SoPtr<ov::ICompiledModel> compiled;
            // FIXME: Concurrent write access to the profile map, if compiled in parallel
            m_profile["compile/" + device + profile_suffix].record([&]() {
                compiled = compile_submodel(locked_model, device);
            });
            return compiled;
        };
    };

    // The device each model was actually compiled on, recorded right after compilation (before any runtime
    // failover can change the active device).
    CompileDeviceRecord compile_devices;

    auto make_failsafe = [&](const std::shared_ptr<ov::Model>& model,
                             const std::string& profile_suffix,
                             const std::vector<std::string>& devs) -> ov::SoPtr<ov::ICompiledModel> {
        if (!m_cfg.get<::intel_npu::NPUW_FALLBACK_EXEC>()) {
            std::exception_ptr last_failure;
            auto factory = make_factory(model, profile_suffix);
            for (const auto& device : devs) {
                try {
                    auto compiled = factory(device);
                    OPENVINO_ASSERT(compiled._ptr != nullptr,
                                    "Failsafe factory returned null compiled model for device ",
                                    device);
                    compile_devices.record(profile_suffix, device);
                    return compiled;
                } catch (...) {
                    last_failure = std::current_exception();
                }
            }
            if (last_failure) {
                std::rethrow_exception(last_failure);
            }
            OPENVINO_THROW("No candidate devices available for compilation");
        }

        auto failsafe_cm =
            ov::npuw::failsafe::CompiledModel::create(model, get_plugin(), devs, make_factory(model, profile_suffix));
        // create() compiles eagerly in the order of the candidates: the active one is the device that compiled
        if (auto* fs = dynamic_cast<ov::npuw::failsafe::CompiledModel*>(failsafe_cm._ptr.get())) {
            compile_devices.record(profile_suffix, fs->active_device_name());
        }
        return failsafe_cm;
    };

    auto make_wrapped = [&](const std::shared_ptr<ov::Model>& model,
                            const std::string& profile_suffix,
                            const std::vector<std::string>& devs) -> ov::SoPtr<ov::ICompiledModel> {
        auto main_cm = make_failsafe(model, profile_suffix, devs);
        if (m_acc_check) {
            const auto exec_devs = main_cm->get_property(ov::execution_devices.name()).as<std::vector<std::string>>();
            const std::string actual_device = exec_devs.empty() ? "" : exec_devs.front();
            if (actual_device != m_ref_device) {
                LOG_INFO("Wrapping with AccuracyChecked (main: " << actual_device << ", ref: " << m_ref_device << ").");
                auto ref_cm = compile_submodel(model, m_ref_device);
                return ov::npuw::accuracy_checked::CompiledModel::create(model,
                                                                         get_plugin(),
                                                                         std::move(main_cm),
                                                                         std::move(ref_cm),
                                                                         m_acc_check);
            }
        }
        return main_cm;
    };

    if (desc.pipeline.compile_executor) {
        ov::npuw::v1::subgraphs::CompileContext compile_context{desc.model, desc.compiled_model, devices, make_wrapped};
        desc.pipeline.compile_executor(compile_context);
    } else {
        desc.compiled_model = make_wrapped(desc.model, "", main_candidates);
    }

    // Remember what the subgraph was compiled for. Only needed when the compiled model reports no execution device
    // (off-device compile).
    desc.compile_device = compile_devices.resolve(main_candidates.empty() ? std::string{} : main_candidates.front());

    // Diagnostic only: an offline compile cannot tell whether a candidate named like another architecture exists
    if (submodel_device(id).empty()) {
        const auto warning = offline_target_warning(desc.compile_device, compile_platform());
        if (!warning.empty() && first_offline_warning_for(desc.compile_device)) {
            // NPUW's LOG_WARN exists only in developer builds; the plugin logger works in release builds too
            // (visible with LOG_LEVEL=LOG_WARNING / OV_NPU_LOG_LEVEL=LOG_WARNING). Use only the latter so the
            // warning is not logged twice in developer builds.
            ::intel_npu::Logger("NPUW", ::intel_npu::Logger::global().level())
                .warning("Subgraph[%zu]: %s (reported once per device)", id, warning.c_str());
        }
    }

    if (auto* pyramid_attn = ov::npuw::attn::get_compiled_pyramid(desc.pipeline.context)) {
        LOG_INFO("Compiling pyramid attention submodels for Subgraph[" << id << "]...");
        LOG_BLOCK();

        const auto& pyramid_attn_models = pyramid_attn->_models_to_compile;
        const size_t total_models = pyramid_attn_models.size();
        const size_t models_to_compile = total_models > 0 ? total_models - 1 : 0;

        std::vector<ov::SoPtr<ov::ICompiledModel>> compiled_models(total_models);

        // Check if device supports strided I/O for non-last pyramid models.
        // The last model reuses the already-compiled main subgraph model (compiled without
        // enable_strides_for), so strided I/O only applies to the explicitly compiled models.
        bool support_strides_for = false;
        std::string npu_device_str;
        std::string saved_strides;
        for (const auto& device : devices) {
            if (ov::npuw::util::starts_with(device, "NPU") && models_to_compile > 0 && pyramid_attn->num_models() > 0) {
                const auto supported_properties =
                    get_npuw_plugin()->get_core()->get_property(device, ov::supported_properties);
                support_strides_for = std::find(supported_properties.begin(),
                                                supported_properties.end(),
                                                ov::intel_npu::enable_strides_for.name()) != supported_properties.end();
                if (support_strides_for) {
                    pyramid_attn->_can_use_tensor_view = true;
                    const auto& first_model = pyramid_attn_models[0];
                    npu_device_str = device;
                    const auto& strides_key = ov::intel_npu::enable_strides_for.name();
                    std::lock_guard<std::mutex> lock(m_props_mutex);
                    const ov::Any existing_any =
                        ov::npuw::util::at::_(m_meta_devices[npu_device_str]).at_or(strides_key, std::string{});
                    saved_strides = existing_any.as<std::string>();
                    std::string strided_inputs = saved_strides;
                    pyramid_attn->collect_strided_input_names(*first_model, strided_inputs);
                    m_meta_devices[npu_device_str][strides_key] = strided_inputs;
                    LOG_INFO("Enabled using tensor view for device: " << device
                                                                      << " for pyramid inputs: " << strided_inputs);
                }  // if(support_strides_for)
            }  // if(npu)
        }  // for(devices)

        auto compile_one = [&](size_t model_id) {
            compiled_models[model_id] =
                make_wrapped(pyramid_attn_models[model_id], "/pyramid_" + std::to_string(model_id), devices);
        };
        const bool par_opt = m_cfg.get<::intel_npu::NPUW_PARALLEL_COMPILE>();
        if (par_opt && models_to_compile > 0) {
            ov::parallel_for(models_to_compile, compile_one);
        } else {
            for (size_t model_id = 0; model_id < models_to_compile; ++model_id) {
                compile_one(model_id);
            }
        }

        if (total_models > 0) {
            OPENVINO_ASSERT(desc.compiled_model, "Original compiled model should exist");
            compiled_models[total_models - 1] = desc.compiled_model;
        }

        pyramid_attn->set_compiled_models(std::move(compiled_models));
        LOG_INFO("Pyramid attention compilation complete for Subgraph[" << id << "]");

        if (support_strides_for && !npu_device_str.empty()) {
            const auto& strides_key = ov::intel_npu::enable_strides_for.name();
            std::lock_guard<std::mutex> lock(m_props_mutex);
            if (saved_strides.empty()) {
                m_meta_devices[npu_device_str].erase(strides_key);
            } else {
                m_meta_devices[npu_device_str][strides_key] = saved_strides;
            }
        }
    }  // if (pyramid_attn)

    if (auto* hfa = ov::npuw::attn::get_compiled_hfa(desc.pipeline.context)) {
        LOG_INFO("Compiling host flash attention tile models for Subgraph[" << id << "]...");
        LOG_BLOCK();

        if (!hfa->_tile_model_to_compile) {
            LOG_WARN("Host flash attention tile model is null, skipping compilation");
        } else {
            bool supports_strides_for = false;
            std::string npu_device_str;
            std::string saved_strides;
            for (const auto& device : devices) {
                if (!ov::npuw::util::starts_with(device, "NPU")) {
                    continue;
                }

                const auto supported_properties =
                    get_npuw_plugin()->get_core()->get_property(device, ov::supported_properties);
                const bool support_strides_for =
                    std::find(supported_properties.begin(),
                              supported_properties.end(),
                              ov::intel_npu::enable_strides_for.name()) != supported_properties.end();
                if (!support_strides_for) {
                    break;
                }

                hfa->_can_use_tensor_view = true;
                npu_device_str = device;
                const auto& strides_key = ov::intel_npu::enable_strides_for.name();
                std::lock_guard<std::mutex> lock(m_props_mutex);
                const ov::Any existing_any =
                    ov::npuw::util::at::_(m_meta_devices[device]).at_or(strides_key, std::string{});
                saved_strides = existing_any.as<std::string>();
                std::string strided_inputs = saved_strides;
                if (!strided_inputs.empty()) {
                    strided_inputs += ",";
                }
                strided_inputs += std::string(hfa_tile_input_id_to_string(HFATileInputId::K_TILE)) + "," +
                                  std::string(hfa_tile_input_id_to_string(HFATileInputId::V_TILE));
                // The scale / zero-point tiles of an int8-compressed KV cache are views of their blocks, too
                const auto& tile_in = hfa->_sdpa_attention_info._tile_input_indices;
                constexpr auto no_input = ov::npuw::compiled::HostFlashAttentionInfo::kNoInput;
                for (const auto& [input_idx, quant_id] : {std::pair{tile_in.k_scale, HFATileQuantInputId::K_SCALE_TILE},
                                                          std::pair{tile_in.k_zp, HFATileQuantInputId::K_ZP_TILE},
                                                          std::pair{tile_in.v_scale, HFATileQuantInputId::V_SCALE_TILE},
                                                          std::pair{tile_in.v_zp, HFATileQuantInputId::V_ZP_TILE}}) {
                    if (input_idx != no_input) {
                        strided_inputs += std::string(",") + hfa_tile_quant_input_id_to_string(quant_id);
                    }
                }
                m_meta_devices[device][strides_key] = strided_inputs;
                supports_strides_for = true;
                LOG_INFO("Enabled using tensor view for device: " << device << " for inputs: " << strided_inputs);
            }

            hfa->set_compiled_tile_model(make_wrapped(hfa->_tile_model_to_compile, "/hfa_tile", devices));
            if (hfa->_masked_tile_model_to_compile) {
                hfa->set_compiled_masked_tile_model(
                    make_wrapped(hfa->_masked_tile_model_to_compile, "/hfa_masked_tile", devices));
            }
            hfa->set_compiled_final_tile_model(desc.compiled_model);
            LOG_INFO("Host flash attention compilation complete for Subgraph[" << id << "]");

            if (supports_strides_for && !npu_device_str.empty()) {
                const auto& strides_key = ov::intel_npu::enable_strides_for.name();
                std::lock_guard<std::mutex> lock(m_props_mutex);
                if (saved_strides.empty()) {
                    m_meta_devices[npu_device_str].erase(strides_key);
                } else {
                    m_meta_devices[npu_device_str][strides_key] = saved_strides;
                }
            }
        }
    }  //  if (hfa)

    return true;
}

ov::SoPtr<ov::ICompiledModel> ov::npuw::CompiledModel::compile_submodel(const std::shared_ptr<ov::Model>& submodel,
                                                                        const std::string& device) {
    auto plugin = get_npuw_plugin();
    auto core = plugin->get_core();

    // set exclusive_async_requests in case when model is split
    // NOTE(dm): Not sure if it is required for the NPUW plugin, but likely it is
    // Make a device config COPY here! It may be called at runtime (failsafe fallback) while
    // set_property() updates the per-device configs
    ov::AnyMap device_config;
    {
        std::lock_guard<std::mutex> lock(m_props_mutex);
        if (auto it = m_meta_devices.find(device); it != m_meta_devices.end()) {
            device_config = it->second;
        }
    }

    if (ov::npuw::util::starts_with(device, "NPU") && m_cfg.get<::intel_npu::NPUW_UNFOLD_IREQS>()) {
        device_config["NPU_RUN_INFERENCES_SEQUENTIALLY"] = "YES";
    }

    if (ov::npuw::util::starts_with(device, "NPU")) {
        // Internal submodel recompilation; prevent re-entering NPUW auto-detect
        // (e.g. on an un-decomposed GroupQueryAttention op).
        device_config[ov::intel_npu::use_npuw.name()] = false;
    }

    const auto& cache_dir = m_cfg.get<::intel_npu::NPUW_CACHE_DIR>();
    if (!cache_dir.empty()) {
        LOG_INFO("NPUW will try to utilize CACHE_DIR for " << submodel->get_friendly_name() << " submodel.");
        device_config.insert(ov::cache_dir(cache_dir));
    }

    if (m_compiled_submodels.size() > 1) {
        auto supported_internal_properties = core->get_property(device, ov::internal::supported_properties);
        if (std::find(supported_internal_properties.begin(),
                      supported_internal_properties.end(),
                      ov::internal::exclusive_async_requests) != supported_internal_properties.end()) {
            // adds property if it is not set yet
            device_config.insert(ov::internal::exclusive_async_requests(true));
        }
    }  // if(subgraphs > 1)
    return core->compile_model(submodel, device, device_config);
}

void ov::npuw::CompiledModel::dump_on_fail(std::size_t id, const std::string& device_to_try, const char* extra) {
    const std::string dof_opt = m_cfg.get<::intel_npu::NPUW_DUMP_SUBS_ON_FAIL>();
    const std::size_t end_idx = m_compiled_submodels.size();
    const std::size_t real_idx = m_compiled_submodels[id].replaced_by.value_or(id);

    if (ov::npuw::util::is_set(id, dof_opt, real_idx, end_idx)) {
        ov::npuw::dump_failure(m_compiled_submodels[id].model, device_to_try, extra);
    }
}

std::string ov::npuw::CompiledModel::format_subgraph_name(std::size_t id, const std::string& funcall) const {
    std::string name = m_name + "_" + ov::npuw::util::fmt(id, m_compiled_submodels.size());
    if (!funcall.empty()) {
        name += "_" + funcall;
    }
    return name;
}

void ov::npuw::CompiledModel::dump_subgraph_model(std::size_t id,
                                                  const std::string& funcall,
                                                  const std::string& dump_sub_opt) {
    const std::size_t end_sub_idx = m_compiled_submodels.size();
    const std::size_t real_id = m_compiled_submodels[id].replaced_by.value_or(id);

    if (!ov::npuw::util::is_set(id, dump_sub_opt, real_id, end_sub_idx)) {
        return;
    }

    LOG_INFO("Dumping Subgraph[" << id << "]");
    LOG_BLOCK();
    if (real_id != id) {
        LOG_INFO("NOTE: Dumping Subgraph[" << real_id << "]" << " as it is a function body for Subgraph[" << id << "]");
    }

    const std::string dump_dir = m_cfg.get<::intel_npu::NPUW_DUMP_SUBS_DIR>();

    // Dump MoE expert models if present
    if (const auto* moe_experts = ov::npuw::moe::get_compiled_experts(m_compiled_submodels[id].pipeline.context)) {
        LOG_INFO("NOTE: Subgraph[" << id << "] has MoE experts mechanism.");
        const auto& moe_models = moe_experts->_models_to_compile;

        if (moe_models.empty()) {
            LOG_WARN("MoE experts models are empty (already compiled and cleared)");
        } else {
            for (const auto& entry : moe_models) {
                size_t chunk_size = entry.first;
                const auto& moe_model = entry.second;

                std::string moe_model_file_name =
                    format_subgraph_name(id, funcall) + "_moe_chunk_" + std::to_string(chunk_size) + ".xml";
                std::string moe_model_dump_path = ov::util::path_join({dump_dir, moe_model_file_name}).string();
                ov::save_model(moe_model, moe_model_dump_path);
                LOG_INFO("Wrote " << moe_model_dump_path);
            }
        }
        return;  // MoE experts don't have a single model to dump
    }

    // Dump MoE downstream model if present (the shape-reduced model passed to compile)
    if (const auto* moe_downstream =
            ov::npuw::moe::get_compiled_downstream(m_compiled_submodels[id].pipeline.context)) {
        LOG_INFO("NOTE: Subgraph[" << id << "] has MoE downstream mechanism.");
        if (moe_downstream->_model_to_compile) {
            std::string downstream_model_name = format_subgraph_name(id, funcall) + "_moe_downstream.xml";
            std::string downstream_model_dump_path = ov::util::path_join({dump_dir, downstream_model_name}).string();
            ov::save_model(moe_downstream->_model_to_compile, downstream_model_dump_path);
            LOG_INFO("Wrote " << downstream_model_dump_path);
        } else {
            LOG_WARN("MoE downstream model already compiled and cleared, cannot dump");
        }
        return;
    }

    const auto model_to_dump = m_compiled_submodels[real_id].model;
    if (!model_to_dump) {
        LOG_WARN("Model is null, cannot dump Subgraph[" << id << "]");
        return;
    }

    const std::string file_name = format_subgraph_name(id, funcall) + ".xml";
    const std::string model_dump_path = ov::util::path_join({dump_dir, file_name}).string();
    ov::save_model(model_to_dump, model_dump_path);
    LOG_INFO("Wrote " << model_dump_path);

    // Dump pyramid attention models if present
    if (const auto* pyramid_attn = ov::npuw::attn::get_compiled_pyramid(m_compiled_submodels[id].pipeline.context)) {
        LOG_INFO("NOTE: Subgraph[" << id << "] has a pyramid attention mechanism.");
        const auto& pyramid_attention_models = pyramid_attn->_models_to_compile;
        for (std::size_t idx = 0; idx < pyramid_attention_models.size(); ++idx) {
            std::string pyramid_attention_model_name = format_subgraph_name(id, funcall) + "_pyramid_" +
                                                       ov::npuw::util::fmt(idx, pyramid_attention_models.size()) +
                                                       ".xml";
            std::string pyramid_attention_model_dump_path =
                ov::util::path_join({dump_dir, pyramid_attention_model_name}).string();
            ov::save_model(pyramid_attention_models[idx], pyramid_attention_model_dump_path);
            LOG_INFO("Wrote " << pyramid_attention_model_dump_path);
        }
    }

    // Dump host flash attention models if present
    if (const auto* hfa = ov::npuw::attn::get_compiled_hfa(m_compiled_submodels[id].pipeline.context)) {
        LOG_INFO("NOTE: Subgraph[" << id << "] has a host flash attention mechanism.");
        const auto& hfa_tile_model = hfa->_tile_model_to_compile;
        std::string hfa_tile_model_name = format_subgraph_name(id, funcall) + "_hfa_tile.xml";
        std::string hfa_tile_model_dump_path = ov::util::path_join({dump_dir, hfa_tile_model_name}).string();
        ov::save_model(hfa_tile_model, hfa_tile_model_dump_path);
        LOG_INFO("Wrote " << hfa_tile_model_dump_path);

        const auto& hfa_final_tile_model = hfa->_final_tile_model_to_compile;
        std::string hfa_final_tile_model_name = format_subgraph_name(id, funcall) + "_hfa_final_tile.xml";
        std::string hfa_final_tile_model_dump_path =
            ov::util::path_join({dump_dir, hfa_final_tile_model_name}).string();
        ov::save_model(hfa_final_tile_model, hfa_final_tile_model_dump_path);
    }
}

void ov::npuw::CompiledModel::dump_subgraph_composition(const std::vector<ov::npuw::Subgraph>& orderedSubgraphs) const {
    LOG_INFO("Dumping subgraph composition for " << m_name << "...");
    LOG_BLOCK();

    const std::string dump_dir = m_cfg.get<::intel_npu::NPUW_DUMP_SUBS_DIR>();
    const std::string sg_file = "npuw_" + m_name + ".xml.sg";
    const std::string sg_path = ov::util::path_join({dump_dir, sg_file}).string();

    // Collect unique subgraphs via replaced_by()
    std::map<std::size_t, std::size_t> real_id_counts;
    for (size_t id = 0; id < orderedSubgraphs.size(); id++) {
        if (orderedSubgraphs[id]._optimized_out) {
            continue;
        }
        const std::size_t real_id = m_compiled_submodels[id].replaced_by.value_or(id);
        real_id_counts[real_id]++;
    }

    std::vector<std::pair<std::string, size_t>> subgraph_info;
    std::vector<std::string> base_subgraphs;
    std::vector<std::string> attn_subgraphs;
    std::vector<std::string> moe_subgraphs;

    for (const auto& [real_id, count] : real_id_counts) {
        const std::string& funcall = orderedSubgraphs[real_id]._funcall;
        std::string base_name = format_subgraph_name(real_id, funcall);
        subgraph_info.emplace_back(base_name, count);

        if (const auto* moe_experts =
                ov::npuw::moe::get_compiled_experts(m_compiled_submodels[real_id].pipeline.context)) {
            const auto& moe_models = moe_experts->_models_to_compile;
            if (!moe_models.empty()) {
                for (const auto& [chunk_size, model] : moe_models) {
                    moe_subgraphs.push_back(base_name + "_moe_chunk_" + std::to_string(chunk_size) + ".xml");
                }
            } else {
                base_subgraphs.push_back(base_name + ".xml");
            }
        } else if (ov::npuw::moe::get_compiled_downstream(m_compiled_submodels[real_id].pipeline.context) != nullptr) {
            base_subgraphs.push_back(base_name + ".xml");
            moe_subgraphs.push_back(base_name + "_moe_downstream.xml");
        } else {
            base_subgraphs.push_back(base_name + ".xml");

            if (const auto* pyramid_attn =
                    ov::npuw::attn::get_compiled_pyramid(m_compiled_submodels[real_id].pipeline.context)) {
                const auto& pyramid_models = pyramid_attn->_models_to_compile;
                for (std::size_t idx = 0; idx < pyramid_models.size(); ++idx) {
                    attn_subgraphs.push_back(base_name + "_pyramid_" + ov::npuw::util::fmt(idx, pyramid_models.size()) +
                                             ".xml");
                }
            }
            if (ov::npuw::attn::get_compiled_hfa(m_compiled_submodels[real_id].pipeline.context) != nullptr) {
                attn_subgraphs.push_back(base_name + "_hfa_tile.xml");
                attn_subgraphs.push_back(base_name + "_hfa_final_tile.xml");
            }
        }
    }

    std::ofstream json_file(sg_path);
    if (!json_file.is_open()) {
        const auto dir_path = ov::util::make_path(dump_dir);
        if (!ov::util::directory_exists(dir_path)) {
            LOG_ERROR("Failed to open file for writing: " << sg_path << ". Directory does not exist: " << dump_dir);
        } else {
            LOG_ERROR("Failed to open file for writing: " << sg_path << ". Check file permissions or disk space.");
        }
        return;
    }

    json_file << "{\n";
    json_file << "  \"pipeline_name\": \"npuw_" << m_name << "\",\n";
    json_file << "  \"repeated_numbers\": {\n";
    json_file << "    \"total_subgraphs\": " << subgraph_info.size();
    for (const auto& [name, count] : subgraph_info) {
        json_file << ",\n    \"" << name << "\": " << count;
    }
    json_file << "\n  },\n";
    json_file << "  \"subgraphs\": [\n";
    for (size_t i = 0; i < base_subgraphs.size(); i++) {
        json_file << "    \"" << base_subgraphs[i] << "\"";
        if (i < base_subgraphs.size() - 1) {
            json_file << ",";
        }
        json_file << "\n";
    }
    json_file << "  ]";

    // Add attention subgraphs if any exist
    if (!attn_subgraphs.empty()) {
        json_file << ",\n  \"attn_subgraphs\": [\n";
        for (size_t i = 0; i < attn_subgraphs.size(); i++) {
            json_file << "    \"" << attn_subgraphs[i] << "\"";
            if (i < attn_subgraphs.size() - 1) {
                json_file << ",";
            }
            json_file << "\n";
        }
        json_file << "  ]";
    }

    // Add MoE subgraphs if any exist
    if (!moe_subgraphs.empty()) {
        json_file << ",\n  \"moe_subgraphs\": [\n";
        for (size_t i = 0; i < moe_subgraphs.size(); i++) {
            json_file << "    \"" << moe_subgraphs[i] << "\"";
            if (i < moe_subgraphs.size() - 1) {
                json_file << ",";
            }
            json_file << "\n";
        }
        json_file << "  ]";
    }

    json_file << "\n}\n";

    json_file.close();
    LOG_INFO("Wrote " << sg_path);
}

std::shared_ptr<ov::npuw::IBaseInferRequest> ov::npuw::CompiledModel::create_base_infer_request() const {
    // Synchronous infer request implementation may vary based on the
    // selected strategy
    auto* non_const_this = const_cast<ov::npuw::CompiledModel*>(this);  // because of const in API
    auto non_const_this_sptr = std::static_pointer_cast<ov::npuw::CompiledModel>(non_const_this->shared_from_this());

    auto no_spatial_unpack = [&]() {
        const auto num_submodels = m_compiled_submodels.size();
        for (std::size_t idx = 0u; idx < num_submodels; idx++) {
            const auto& comp_model_desc = m_compiled_submodels[idx];
            if (!comp_model_desc.replaced_by.has_value() || comp_model_desc.forced_to_fcall) {
                // not a funcall, do nothing, or a subgraph that was forced to funcall
                // (a 1-call function) - skip
                continue;
            }
            const auto real_idx = comp_model_desc.replaced_by.value();
            if (m_compiled_submodels[real_idx].spatial) {
                LOG_WARN("Subgraph[" << idx << "] is a call to spatial function, unfold can't be done");
                return false;  // Spatial graph
            }
            if (unpack_required(idx)) {
                LOG_WARN("Subgraph[" << idx << "] requires unpack, unfold can't be done");
                return false;  // Unpack required
            }
        }
        return true;  // no spatial & subgraphs requiring unpack found
    };

    // UnfoldInferRequest caches direct references into compiled submodels; it is not safe
    // to use when runtime device failover is in play (failsafe wrapper may swap the inner
    // compiled model mid-inference).  Safe when either: only one device is configured,
    // or the user has explicitly disabled runtime fallback.
    auto no_failsafe_concern = [&]() {
        return m_dev_list.size() == 1 || !m_cfg.get<::intel_npu::NPUW_FALLBACK_EXEC>();
    };

    auto no_subgraph_behavior_concern = [&]() {
        for (std::size_t idx = 0u; idx < m_compiled_submodels.size(); idx++) {
            if (m_compiled_submodels[idx].pipeline.runtime_behavior.has_value()) {
                LOG_WARN("Subgraph[" << idx << "] has a runtime behavior, unfold can't be done");
                return false;
            }
        }
        return true;
    };

    std::shared_ptr<ov::npuw::IBaseInferRequest> result;
    if (m_cfg.get<::intel_npu::NPUW_UNFOLD_IREQS>() && no_spatial_unpack() && no_failsafe_concern() &&
        no_subgraph_behavior_concern()) {
        result = std::make_shared<ov::npuw::UnfoldInferRequest>(non_const_this_sptr);
    } else {
        result = std::make_shared<ov::npuw::JustInferRequest>(non_const_this_sptr);
    }
    NPUW_ASSERT(result);
    return result;
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::CompiledModel::create_sync_infer_request() const {
    return create_base_infer_request();
}

std::shared_ptr<ov::IAsyncInferRequest> ov::npuw::CompiledModel ::wrap_async_infer_request(
    std::shared_ptr<ov::npuw::IBaseInferRequest> internal_request) const {
    return std::make_shared<ov::IAsyncInferRequest>(internal_request, get_task_executor(), get_callback_executor());
}

std::shared_ptr<ov::IAsyncInferRequest> ov::npuw::CompiledModel::create_infer_request() const {
    return wrap_async_infer_request(create_base_infer_request());
}

namespace {
// Validates a user-supplied value and returns it in the property's typed form
using PropertyNormalizer = ov::Any (*)(const ov::Any&);

template <typename T, ov::PropertyMutability M>
std::pair<std::string, PropertyNormalizer> typed_property(const ov::Property<T, M>& property) {
    return {property.name(), [](const ov::Any& value) {
                return ov::Any(value.as<T>());
            }};
}
}  // anonymous namespace

void ov::npuw::CompiledModel::set_property(const ov::AnyMap& properties) {
    // Properties which can be changed after compilation.
    static const std::unordered_map<std::string, PropertyNormalizer> runtime_mutable = {
        typed_property(ov::hint::model_priority)};

    ov::AnyMap updates;
    for (const auto& [key, value] : properties) {
        const auto it = runtime_mutable.find(key);
        if (it == runtime_mutable.end()) {
            OPENVINO_THROW("NPUW CompiledModel: '", key, "' cannot be changed after the model is compiled");
        }
        updates.emplace(key, it->second(value));
    }
    if (updates.empty()) {
        return;
    }

    std::lock_guard<std::mutex> set_property_lock(m_set_property_mutex);

    // Each device config gets only the keys its device can change (e.g. CPU can't change any).
    // Query the devices outside of m_props_mutex, take it only to access the maps.
    std::vector<std::string> devices;
    {
        std::lock_guard<std::mutex> props_lock(m_props_mutex);
        for (const auto& [device, device_props] : m_meta_devices) {
            devices.push_back(device);
        }
    }
    auto core = get_npuw_plugin()->get_core();
    std::unordered_map<std::string, ov::AnyMap> device_updates;
    for (const auto& device : devices) {
        // An imported model keeps an entry for every device saved in the blob, also one which is
        // absent here and has no submodel
        try {
            const auto device_mutable =
                ov::npuw::util::mutable_properties(core->get_property(device, ov::supported_properties));
            for (const auto& [key, value] : updates) {
                if (device_mutable.count(key)) {
                    device_updates[device][key] = value;
                }
            }
        } catch (const std::exception& ex) {
            LOG_WARN("Can't query the properties of '" << device << "', not updating it: " << ex.what());
        }
    }

    // Collect every device-level compiled model owned by this partitioned model, once.
    // Function calls have neither a compiled model nor extra models of their own (they run
    // their body's), so each model appears only in the submodel which owns it. The extra
    // models may reuse that submodel's own compiled model (e.g. the last pyramid model or
    // the HFA final tile), so skip those.
    std::vector<ov::SoPtr<ov::ICompiledModel>> targets;
    for (const auto& desc : m_compiled_submodels) {
        if (desc.compiled_model) {
            targets.push_back(desc.compiled_model);
        }
        if (desc.pipeline.for_each_extra_compiled_model) {
            desc.pipeline.for_each_extra_compiled_model(desc.pipeline.context,
                                                        [&](const ov::SoPtr<ov::ICompiledModel>& cm) {
                                                            if (cm && cm._ptr != desc.compiled_model._ptr) {
                                                                targets.push_back(cm);
                                                            }
                                                        });
        }
    }

    // Keys which at least one compiled submodel can change at runtime. Only those are
    // remembered, so get_property never reports a value no submodel uses.
    ov::AnyMap applied;

    // Same for the compiled submodels
    std::vector<std::pair<ov::SoPtr<ov::ICompiledModel>, ov::AnyMap>> cm_updates;
    for (const auto& cm : targets) {
        const auto cm_mutable = ov::npuw::util::mutable_properties(
            cm->get_property(ov::supported_properties.name()).as<std::vector<ov::PropertyName>>());
        ov::AnyMap props;
        for (const auto& [key, value] : updates) {
            if (cm_mutable.count(key)) {
                props.emplace(key, value);
                applied[key] = value;
            }
        }
        if (props.empty()) {
            LOG_DEBUG("Skipping a submodel which can't change any of the requested properties");
            continue;
        }
        cm_updates.emplace_back(cm, std::move(props));
    }

    for (const auto& [key, value] : updates) {
        if (!applied.count(key)) {
            LOG_WARN("NPUW CompiledModel: '" << key << "' can't be changed by any of the submodels, ignoring it");
        }
    }

    // Update the per-device configs first, so submodels compiled from now on (e.g. failsafe
    // fallbacks) inherit the new values, and remember them for get_property/export. A fallback
    // which already took the old config holds its failsafe lock until it's done, so the
    // propagation below waits for it and then reaches the newly compiled model.
    {
        std::lock_guard<std::mutex> props_lock(m_props_mutex);
        for (const auto& [device, props] : device_updates) {
            auto& device_props = m_meta_devices.at(device);
            for (const auto& [key, value] : props) {
                device_props[key] = value;
            }
        }
        for (const auto& [key, value] : applied) {
            m_non_npuw_props[key] = value;
        }
    }

    for (const auto& [cm, props] : cm_updates) {
        cm->set_property(props);
    }
}

ov::AnyMap ov::npuw::CompiledModel::non_npuw_props() const {
    std::lock_guard<std::mutex> lock(m_props_mutex);
    return m_non_npuw_props;
}

std::string ov::npuw::CompiledModel::effective_profiling_type() const {
    const auto it = m_plugin_defaults_at_creation.find(ov::intel_npu::profiling_type.name());
    if (it != m_plugin_defaults_at_creation.end()) {
        // A copy: converting an ov::Any writes to it, and this is called concurrently
        return ov::Any(it->second).as<std::string>();
    }
    return get_plugin()->get_property(ov::intel_npu::profiling_type.name(), ov::AnyMap{}).as<std::string>();
}

std::shared_ptr<const ov::Model> ov::npuw::CompiledModel::get_runtime_model() const {
    // NOTE(dm): See hetero plugin implementation if need to bring this method back
    // (that code should work as-is)
    OPENVINO_NOT_IMPLEMENTED;
}

std::shared_ptr<const ov::IPlugin> ov::npuw::CompiledModel::get_npuw_plugin() const {
    auto plugin = get_plugin();
    OPENVINO_ASSERT(plugin);
    return plugin;
}

ov::Any ov::npuw::CompiledModel::get_property(const std::string& name) const {
    OPENVINO_SUPPRESS_DEPRECATED_START
    auto&& configIterator = m_prop_to_opt.find(name);
    if (configIterator != m_prop_to_opt.cend()) {
        return std::get<1>(configIterator->second)(m_cfg);
    }
    {
        std::lock_guard<std::mutex> lock(m_props_mutex);
        if (auto it = m_non_npuw_props.find(name); it != m_non_npuw_props.end()) {
            return it->second;
        }
    }
    // Not given at compile/import time: report the plugin's value the submodels use
    if (ov::npuw::import_props::reports_plugin_default(name)) {
        if (name == ov::intel_npu::profiling_type.name()) {
            return ov::Any(effective_profiling_type());
        }
        const auto it = m_plugin_defaults_at_creation.find(name);
        if (it != m_plugin_defaults_at_creation.end()) {
            return it->second;
        }
        return get_plugin()->get_property(name, ov::AnyMap());
    }

    OPENVINO_THROW("Unsupported configuration key: ", name);
    OPENVINO_SUPPRESS_DEPRECATED_END
}

std::string ov::npuw::CompiledModel::submodel_device(const std::size_t idx) const {
    OPENVINO_ASSERT(idx < m_compiled_submodels.size(), "Invalid NPUW submodel index ", idx);
    const std::size_t real_idx = m_compiled_submodels[idx].replaced_by.value_or(idx);
    OPENVINO_ASSERT(real_idx < m_compiled_submodels.size(), "Invalid NPUW replacement submodel index ", real_idx);
    const auto& comp_subm_desc = m_compiled_submodels[real_idx];

    if (!comp_subm_desc.compiled_model) {
        return "";
    }

    const auto exec_devs =
        comp_subm_desc.compiled_model->get_property(ov::execution_devices.name()).as<std::vector<std::string>>();
    return exec_devs.empty() ? "" : exec_devs.front();
}

std::string ov::npuw::CompiledModel::target_device(const std::size_t idx) const {
    // Device name used for serialization and the compatibility check. A model compiled off-device reports no
    // execution device, so fall back to the device it was compiled for. Deliberately separate from
    // submodel_device(): runtime memory placement and CPU failover must only see devices that are physically there.
    auto device = submodel_device(idx);
    const std::size_t real_idx = m_compiled_submodels.at(idx).replaced_by.value_or(idx);
    const auto& desc = m_compiled_submodels.at(real_idx);
    if (!device.empty()) {
        // A model restored from a blob reports its physical device ("NPU.0"), not the selector it was imported on.
        // Keep the recorded selector while it names the same kind of device, so that a re-export does not fall back
        // to the first NPUW_DEVICES entry of that kind and lose a pinned one (NPU.5010 -> NPU.4000).
        if (desc.device_from_blob && !desc.compile_device.empty() &&
            canonical_device_name(desc.compile_device) == canonical_device_name(device)) {
            return desc.compile_device;
        }
        return device;
    }
    return desc.compiled_model ? desc.compile_device : std::string{};
}

std::size_t ov::npuw::CompiledModel::serialization_device_index(const std::size_t idx) const {
    const std::size_t real_idx = m_compiled_submodels.at(idx).replaced_by.value_or(idx);
    const bool recorded_selector = m_compiled_submodels.at(real_idx).device_from_blob || submodel_device(idx).empty();
    return find_device_index(m_dev_list, target_device(idx), recorded_selector);
}

std::string ov::npuw::CompiledModel::compile_platform() const {
    const auto platform_it = m_non_npuw_props.find(ov::intel_npu::platform.name());
    if (platform_it != m_non_npuw_props.end()) {
        return platform_it->second.as<std::string>();
    }
    // NPU_PLATFORM can also be set on the plugin. Only used for a diagnostic, which must never fail a compile.
    try {
        const auto value = get_plugin()->get_property(ov::intel_npu::platform.name(), {});
        return value.empty() ? std::string{} : value.as<std::string>();
    } catch (const std::exception&) {
        return {};
    }
}

bool ov::npuw::CompiledModel::first_offline_warning_for(const std::string& device) {
    std::lock_guard<std::mutex> lock(m_offline_warning_mutex);
    return m_offline_warned_devices.insert(device).second;
}

std::string ov::npuw::CompiledModel::weights_bank_device(const std::size_t idx) const {
    // No physical device to allocate on (off-device compilation): keep the weights in host memory under a key that
    // is not "CPU", so they are neither confused with real CPU weights nor captured by NPUW_WEIGHTS_BANK_ALLOC.
    auto device = submodel_device(idx);
    return device.empty() ? std::string(ov::npuw::weights::kOffDeviceBank) : device;
}

std::string ov::npuw::CompiledModel::offline_weights_failover_warning() const {
    for (std::size_t idx = 0; idx < m_compiled_submodels.size(); ++idx) {
        const auto& desc = m_compiled_submodels[idx];
        // Skip optimized out subgraphs and those whose weights were never banked off-device
        if ((!desc.compiled_model && !desc.replaced_by) || !desc.off_device_weights) {
            continue;
        }
        // Only closures that live in the weights bank make the blob depend on the bank key. Host closures are
        // written inline, so a subgraph without bank references exports fine whatever device it runs on now.
        const auto& closure_uid = desc.closure.get().closure_uid;
        const bool banked = std::any_of(closure_uid.begin(), closure_uid.end(), [](int64_t uid) {
            return uid != -1;
        });
        if (!banked) {
            continue;
        }
        // The bank is written as the un-indexed "NPU" bank, which any "NPU.<n>" device resolves. Only a child that
        // moved to another kind of device (CPU after a failover) would look for a bank the blob does not have.
        const auto real_idx = desc.replaced_by.value_or(idx);
        const auto device = submodel_device(real_idx);
        if (!device.empty() && !ov::npuw::util::starts_with(device, "NPU")) {
            return "subgraph " + std::to_string(idx) +
                   " was compiled off-device (its weights are kept for an NPU) but now runs on \"" + device +
                   "\" after a failover. The blob is exported, but it cannot be imported: its weights are in the NPU "
                   "bank, which a subgraph on \"" +
                   device + "\" does not resolve (the same as for a model compiled on a device that failed over).";
        }
    }
    return {};
}

void ov::npuw::CompiledModel::warn_offline_weights_unimportable() const {
    if (const auto warning = offline_weights_failover_warning(); !warning.empty()) {
        // NPUW's LOG_WARN exists only in developer builds; the plugin logger works in release builds too
        ::intel_npu::Logger("NPUW", ::intel_npu::Logger::global().level()).warning("Export: %s", warning.c_str());
    }
}

bool ov::npuw::CompiledModel::unpack_required(const std::size_t idx) const {
    auto& comp_model_desc = m_compiled_submodels.at(idx);
    for (std::size_t cidx = 0u; cidx < comp_model_desc.closure.get().closure.size(); cidx++) {
        if (unpack_required(idx, cidx)) {
            return true;
        }
    }
    return false;
}

bool ov::npuw::CompiledModel::unpack_required(const std::size_t idx, const std::size_t cidx) const {
    if (is_host_write_gather_closure(idx, cidx)) {
        return false;
    }

    auto& comp_model_desc = m_compiled_submodels.at(idx);
    const auto real_idx = comp_model_desc.replaced_by.value();
    auto& func_desc = m_compiled_submodels.at(real_idx);

    auto& closure = comp_model_desc.closure.get().closure.at(cidx);
    const auto closure_param_id = comp_model_desc.get_closure_param_id(cidx);

    auto& iport = func_desc.compiled_model->inputs()[closure_param_id];
    return (closure.get_element_type() != iport.get_element_type());
}

bool ov::npuw::CompiledModel::is_read_by_host(const std::size_t idx, const std::size_t cidx) const {
    // True if the host reads this closure at inference time (host gather source, quantized gather source, or CPU
    // unpack because the closure type differs from the function's port type); such weights must stay cacheable.
    auto& comp_model_desc = m_compiled_submodels.at(idx);
    const auto real_idx = comp_model_desc.replaced_by.value();
    auto& func_desc = m_compiled_submodels.at(real_idx);

    // Source routing may be attached to either the call descriptor or the reusable function body.
    // The destination predicate is different: it checks the function body's compiled input.
    // That's why we check both the call descriptor and the reusable function body for host reads.
    for (const auto* d : {&comp_model_desc, &func_desc}) {
        if (d->is_host_read_gather_closure(cidx) || d->is_host_read_quantized_gather_closure(cidx)) {
            return true;
        }
    }
    // Check if the closure needs to be unpacked on host due to type mismatch with the function's input port.
    if (func_desc.compiled_model) {
        const auto& iport = func_desc.compiled_model->inputs()[comp_model_desc.get_closure_param_id(cidx)];
        if (comp_model_desc.lazy_closure[cidx].eval_meta().type != iport.get_element_type()) {
            return true;
        }
    }
    return false;
}

bool ov::npuw::CompiledModel::is_host_write_gather_closure(const std::size_t idx, const std::size_t cidx) const {
    auto& comp_model_desc = m_compiled_submodels.at(idx);
    const auto real_idx = comp_model_desc.replaced_by.value();
    auto& func_desc = m_compiled_submodels.at(real_idx);

    const auto closure_param_id = comp_model_desc.get_closure_param_id(cidx);

    if (func_desc.host_gather.dst_idx != -1 &&
        static_cast<uint64_t>(func_desc.host_gather.dst_idx) == closure_param_id) {
        return true;
    }
    return false;
}

void ov::npuw::CompiledModel::log_device_dist() const {
    std::unordered_map<std::string, execution_stats> stats_for_devices;
    execution_stats stats_for_optimized_out{0.f, 0ul};

    for (std::size_t id = 0u; id < m_compiled_submodels.size(); id++) {  // FIXME: zip()
        auto real_id = m_compiled_submodels[id].replaced_by.value_or(id);
        auto& real_cm = m_compiled_submodels.at(real_id);

        execution_stats& stat =
            real_cm.compiled_model ? stats_for_devices[submodel_device(real_id)] : stats_for_optimized_out;

        stat.gflops += real_cm.stat.gflops;
        stat.ops += real_cm.stat.ops;
    }

    auto print_stats = [this](const std::string& device, const execution_stats& stat) {
        float flops_prcnt = 100.f;
        float ops_prcnt = 100.f;
        if (m_total_stat.gflops > 0 && m_total_stat.ops > 0) {
            flops_prcnt = stat.gflops / static_cast<float>(m_total_stat.gflops) * 100;
            ops_prcnt = stat.ops / static_cast<float>(m_total_stat.ops) * 100;
        }
        LOG_INFO(device << ": " << flops_prcnt << "% FLOPS, " << ops_prcnt << "% Layers");
    };
    for (auto&& device_st : stats_for_devices) {
        LOG_BLOCK();
        print_stats(device_st.first, device_st.second);
    }
    if (stats_for_optimized_out.gflops > 0 || stats_for_optimized_out.ops > 0) {
        LOG_BLOCK();
        print_stats("Optimized out", stats_for_optimized_out);
    }
}

void ov::npuw::CompiledModel::implement_properties() {
    // This function fills the map: {`property name`: `getter for property value`},
    // that can be used later to return requested properties by user.
    // It does it in 3 steps:
    //
    // 1. Create mappings for OV public properties and hints, exposed
    //    in ::intel_npu::CompiledModel.
    // 2. Fill `m_all_supported_props` vector with property names from
    //    the 1st step. It will be returned as response to `ov::supported_properties`
    //    request. So the vector will define public properties.
    // 3. Create mappings for all remaining (private) NPUW-specific properties
    //    to getters of their values from config.

#define GET_PLUGIN_PROP(property) return get_plugin()->get_property(property.name(), ov::AnyMap());

    // Report the value given at compile/import time (kept in m_non_npuw_props), fall back to the
    // plugin's one
#define GET_LOCAL_OR_PLUGIN_PROP(property)                                                        \
    do {                                                                                          \
        {                                                                                         \
            std::lock_guard<std::mutex> lock(m_props_mutex);                                      \
            if (auto it = m_non_npuw_props.find(property.name()); it != m_non_npuw_props.end()) { \
                return it->second.as<std::decay_t<decltype(property)>::value_type>();             \
            }                                                                                     \
        }                                                                                         \
        GET_PLUGIN_PROP(property);                                                                \
    } while (0)

    // 1.
    // OV Public

    m_prop_to_opt = {
        {ov::supported_properties.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> std::vector<PropertyName>& {
              return m_all_supported_props;
          }}},
        {ov::device::id.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) {
              GET_PLUGIN_PROP(ov::device::id);
          }}},
        {ov::enable_profiling.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> ov::Any {
              GET_LOCAL_OR_PLUGIN_PROP(ov::enable_profiling);
          }}},
        {ov::model_name.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> std::string& {
              return m_name;
          }}},
        {ov::optimal_number_of_infer_requests.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) {
              return 1u;
          }}},
        {ov::execution_devices.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) {
              return "NPU";
          }}},
        {ov::loaded_from_cache.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) {
              return m_loaded_from_cache;
          }}},
        // OV Public Hints
        {ov::hint::performance_mode.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> ov::Any {
              GET_LOCAL_OR_PLUGIN_PROP(ov::hint::performance_mode);
          }}},
        {ov::hint::execution_mode.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> ov::Any {
              GET_LOCAL_OR_PLUGIN_PROP(ov::hint::execution_mode);
          }}},
        {ov::hint::num_requests.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> ov::Any {
              GET_LOCAL_OR_PLUGIN_PROP(ov::hint::num_requests);
          }}},
        {ov::hint::inference_precision.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> ov::Any {
              GET_LOCAL_OR_PLUGIN_PROP(ov::hint::inference_precision);
          }}},
        // The NPU plugin no longer exposes enable_cpu_pinning, so it cannot be queried from there. NPUW still accepts
        // it (it is forwarded to the submodels on devices which support it, e.g. CPU), so report the value given by
        // the user and fall back to the property default otherwise.
        {ov::hint::enable_cpu_pinning.name(),
         {ov::PropertyMutability::RO,
          [&](const ::intel_npu::Config&) -> ov::Any {
              {
                  std::lock_guard<std::mutex> lock(m_props_mutex);
                  if (auto it = m_non_npuw_props.find(ov::hint::enable_cpu_pinning.name());
                      it != m_non_npuw_props.end()) {
                      return it->second.as<bool>();
                  }
              }
              return false;
          }}},
        // clang-format off
        {ov::hint::model_priority.name(),
         {ov::PropertyMutability::RW,
          [&](const ::intel_npu::Config&) -> ov::Any {
              // The priority the submodels actually use (set at compile time, on import or via set_property)
              GET_LOCAL_OR_PLUGIN_PROP(ov::hint::model_priority);
          }}}
        // clang-format on
    };

#undef GET_LOCAL_OR_PLUGIN_PROP
#undef GET_PLUGIN_PROP

    // 2.
    for (auto& p : m_prop_to_opt) {
        m_all_supported_props.emplace_back(ov::PropertyName(p.first, std::get<0>(p.second)));
    }

    // 3.
#define BIND(N, T)                                                                         \
    {                                                                                      \
        ov::intel_npu::N.name(), {                                                         \
            ov::PropertyMutability::RW, [](const ::intel_npu::Config& config) -> ov::Any { \
                return config.get<::intel_npu::T>();                                       \
            }                                                                              \
        }                                                                                  \
    }

    m_prop_to_opt.insert({BIND(use_npuw, NPU_USE_NPUW),
                          BIND(npuw::devices, NPUW_DEVICES),
                          BIND(npuw::submodel_device, NPUW_SUBMODEL_DEVICE),
                          BIND(npuw::partitioning::online::pipeline, NPUW_ONLINE_PIPELINE),
                          BIND(npuw::partitioning::online::min_size, NPUW_ONLINE_MIN_SIZE),
                          BIND(npuw::partitioning::online::keep_blocks, NPUW_ONLINE_KEEP_BLOCKS),
                          BIND(npuw::partitioning::online::keep_block_size, NPUW_ONLINE_KEEP_BLOCK_SIZE),
                          BIND(npuw::partitioning::online::keep_block_tag, NPUW_ONLINE_KEEP_BLOCKS_TAGGED),
                          BIND(npuw::partitioning::online::avoid, NPUW_ONLINE_AVOID),
                          BIND(npuw::partitioning::online::isolate, NPUW_ONLINE_ISOLATE),
                          BIND(npuw::partitioning::online::nofold, NPUW_ONLINE_NO_FOLD),
                          BIND(npuw::partitioning::online::dump_plan, NPUW_ONLINE_DUMP_PLAN),
                          BIND(npuw::partitioning::plan, NPUW_PLAN),
                          BIND(npuw::partitioning::fold, NPUW_FOLD),
                          BIND(npuw::partitioning::fold_only, NPUW_FOLD_ONLY),
                          BIND(npuw::partitioning::cwai, NPUW_CWAI),
                          BIND(npuw::partitioning::dyn_quant, NPUW_DQ),
                          BIND(npuw::partitioning::dyn_quant_full, NPUW_DQ_FULL),
                          BIND(npuw::partitioning::par_matmul_merge_dims, NPUW_PMM),
                          BIND(npuw::partitioning::matmul_gate_preserve_constants, NPUW_MM_GATED),
                          BIND(npuw::partitioning::slice_out, NPUW_SLICE_OUT),
                          BIND(npuw::partitioning::spatial, NPUW_SPATIAL),
                          BIND(npuw::partitioning::spatial_nway, NPUW_SPATIAL_NWAY),
                          BIND(npuw::partitioning::spatial_dyn, NPUW_SPATIAL_DYN),
                          BIND(npuw::partitioning::host_gather, NPUW_HOST_GATHER),
                          BIND(npuw::partitioning::funcall_for_all, NPUW_FUNCALL_FOR_ALL),
                          BIND(npuw::partitioning::f16_interconnect, NPUW_F16IC),
                          BIND(npuw::partitioning::dcoff_type, NPUW_DCOFF_TYPE),
                          BIND(npuw::partitioning::dcoff_with_scale, NPUW_DCOFF_SCALE),
                          BIND(npuw::partitioning::attn_hfa_fused, NPUW_ATTN_HFA_FUSED),
                          BIND(npuw::parallel_compilation, NPUW_PARALLEL_COMPILE),
                          BIND(npuw::ensure_compatibility, NPUW_ENSURE_COMPATIBILITY),
                          BIND(npuw::funcall_async, NPUW_FUNCALL_ASYNC),
                          BIND(npuw::unfold_ireqs, NPUW_UNFOLD_IREQS),
                          BIND(npuw::weights_bank, NPUW_WEIGHTS_BANK),
                          BIND(npuw::weights_bank_alloc, NPUW_WEIGHTS_BANK_ALLOC),
                          BIND(npuw::weights_bank_noncoherent, NPUW_WEIGHTS_BANK_NONCOHERENT),
                          BIND(npuw::cache_dir, NPUW_CACHE_DIR),
                          BIND(npuw::accuracy::check, NPUW_ACC_CHECK),
                          BIND(npuw::accuracy::threshold, NPUW_ACC_THRESH),
                          BIND(npuw::accuracy::reference_device, NPUW_ACC_DEVICE),
#ifdef NPU_PLUGIN_DEVELOPER_BUILD
                          BIND(npuw::dump::full, NPUW_DUMP_FULL),
                          BIND(npuw::dump::subgraphs, NPUW_DUMP_SUBS),
                          BIND(npuw::dump::subgraphs_on_fail, NPUW_DUMP_SUBS_ON_FAIL),
                          BIND(npuw::dump::inputs_outputs, NPUW_DUMP_IO),
                          BIND(npuw::dump::io_iters, NPUW_DUMP_IO_ITERS)
#endif
    });
#undef BIND
}
