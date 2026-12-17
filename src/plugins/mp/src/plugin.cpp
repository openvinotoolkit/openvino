// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <istream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "compiled_model.hpp"
#include "hsm_reader_handler.hpp"
#include "hsm_section_io.hpp"
#include "mp/itt.hpp"
#include "mp/mp_config.hpp"
#include "mp/mp_debug.hpp"
#include "mp_transformations/analyzer.hpp"
#include "mp_transformations/annotations.hpp"
#include "mp_transformations/rank_passes.hpp"
#include "mp_transformations/rank_weights.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/util/mp_collective_base.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "openvino/runtime/icore.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/common_util.hpp"
#include "openvino/util/container_util.hpp"

namespace ov::mp {

namespace {
void expect_one_stream(const ov::AnyMap& config) {
    const auto it = config.find(ov::num_streams.name());
    if (it == config.end()) {
        return;
    }
    const auto value = it->second.as<std::string>();
    OPENVINO_ASSERT(ov::Any(value).as<ov::streams::Num>() == 1,
                    "[MP] supports one stream per device (ov::num_streams = 1), got ",
                    value,
                    ".");
}

/// A collective call is matched across the ranks by the channel of the rank
/// model's stream, and the stream that runs a request is picked per request:
/// with more than one, the ranks of one MP request could meet on different
/// channels.
void force_one_stream(ov::AnyMap& forwarded) {
    expect_one_stream(forwarded);
    if (const auto it = forwarded.find(ov::device::properties.name()); it != forwarded.end()) {
        for (const auto& device : it->second.as<ov::AnyMap>()) {
            expect_one_stream(device.second.as<ov::AnyMap>());
        }
    }
    forwarded[ov::num_streams.name()] = ov::streams::Num{1};
}

/// Drops what names a cache entry, also from the properties given per device: a rank compilation adds no entry.
void strip_cache_location(ov::AnyMap& forwarded) {
    const auto strip = [](ov::AnyMap& config) {
        for (const auto* name :
             {ov::cache_dir.name(), ov::cache_path.name(), ov::cache_model_path.name(), ov::cache_blob_id.name()})
            config.erase(name);
    };
    strip(forwarded);
    if (const auto it = forwarded.find(ov::device::properties.name()); it != forwarded.end()) {
        auto devices = it->second.as<ov::AnyMap>();
        for (auto& device : devices) {
            auto properties = device.second.as<ov::AnyMap>();
            strip(properties);
            device.second = std::move(properties);
        }
        it->second = std::move(devices);
    }
}

/// The kind of parallelism is the caller's choice, never a default: each kind
/// splits a model differently, and only one of them exists so far.
void check_parallelism(const MPConfig& config) {
    OPENVINO_ASSERT(config.parallelism_chosen(),
                    "[MP] compile_model needs the kind of parallelism: set ",
                    ov::mp::parallelism.name(),
                    ", e.g. ov::mp::parallelism(ov::mp::Parallelism::TENSOR); supported: TENSOR");
    const auto parallelism = config.get_parallelism();
    OPENVINO_ASSERT(parallelism == Parallelism::TENSOR,
                    "[MP] ",
                    ov::mp::parallelism.name(),
                    " ",
                    parallelism,
                    " is not supported yet; supported: TENSOR");
}

void reject_linear_attention(const ov::Model& model) {
    constexpr const char* unsupported = "[MP] does not support models with linear-attention state yet.";
    for (const auto& op : model.get_ops()) {
        const bool linear_attention = ov::is_type_any_of<ov::op::internal::PagedGatedDeltaNet,
                                                         ov::op::internal::PagedCausalConv1D,
                                                         ov::op::internal::PagedSelectiveSSM>(op);
        OPENVINO_ASSERT(!linear_attention,
                        unsupported,
                        " Found ",
                        op->get_type_name(),
                        " '",
                        op->get_friendly_name(),
                        "'.");
    }
    for (const auto& input : model.inputs()) {
        for (const auto& name : input.get_names()) {
            OPENVINO_ASSERT(name.find("_state_table.") == std::string::npos,
                            unsupported,
                            " Found the state input '",
                            name,
                            "'.");
        }
    }
}

/// Diagnostic (MP_TP_SHARD_ONLY=1): strip every collective from a shard so it can
/// run alone on one device -- the upper bound tensor parallelism is chasing, with
/// no collectives, no cross-rank dispatch and no coordinator.
///
/// AllReduce preserves its shape, so it is dropped by reconnecting consumers to
/// its input. TPGather does not: on rank 0 it widens the vocabulary axis, and
/// its consumer is the model's Result. It becomes a concatenation of the shard
/// with itself -- the shape returns, the weights stay sharded, and only a copy
/// of a few hundred kilobytes of logits is added.
///
/// The values such a model produces are wrong; only its timings may be read.
void strip_collectives(const std::shared_ptr<ov::Model>& shard) {
    size_t dropped = 0;
    size_t widened = 0;
    for (const auto& node : shard->get_ordered_ops()) {
        if (!ov::is_type<ov::op::util::MPCollectiveBase>(node)) {
            continue;
        }
        OPENVINO_ASSERT(node->get_input_size() == 1 && node->get_output_size() == 1,
                        "[MP] MP_TP_SHARD_ONLY cannot handle ",
                        node->get_type_info().name,
                        ": it does not have exactly one input and one output.");

        const auto& in_shape = node->get_input_partial_shape(0);
        const auto& out_shape = node->get_output_partial_shape(0);
        if (out_shape.compatible(in_shape)) {
            ov::replace_output_update_name(node->output(0), node->input_value(0));
            ++dropped;
            continue;
        }

        // Find the one axis that grew and repeat the input along it.
        OPENVINO_ASSERT(in_shape.rank().is_static() && out_shape.rank() == in_shape.rank(),
                        "[MP] MP_TP_SHARD_ONLY cannot widen ",
                        node->get_type_info().name,
                        ": ranks differ or are dynamic.");
        int64_t axis = -1;
        int64_t factor = 0;
        for (int64_t i = 0; i < in_shape.rank().get_length(); ++i) {
            if (in_shape[i] == out_shape[i]) {
                continue;
            }
            OPENVINO_ASSERT(axis < 0 && in_shape[i].is_static() && out_shape[i].is_static() &&
                                out_shape[i].get_length() % in_shape[i].get_length() == 0,
                            "[MP] MP_TP_SHARD_ONLY cannot widen ",
                            node->get_type_info().name,
                            ": expected exactly one axis to grow by a whole factor, got ",
                            in_shape,
                            " -> ",
                            out_shape);
            axis = i;
            factor = out_shape[i].get_length() / in_shape[i].get_length();
        }
        OPENVINO_ASSERT(axis >= 0,
                        "[MP] MP_TP_SHARD_ONLY: ",
                        node->get_type_info().name,
                        " changes shape but no axis grew: ",
                        in_shape,
                        " -> ",
                        out_shape);

        ov::OutputVector copies(static_cast<std::size_t>(factor), node->input_value(0));
        auto concat = std::make_shared<ov::op::v0::Concat>(copies, axis);
        concat->set_friendly_name(node->get_friendly_name());
        ov::replace_node(node, concat);
        ++widened;
    }
    shard->validate_nodes_and_infer_types();

    MP_WARN_ALWAYS << "[MP] " << ov::mp::tp::shard_only.name() << ": " << dropped << " collectives short-circuited, "
                   << widened << " replaced by a self-concat. Results of this model are meaningless.";
}

void log_analysis(const tp::TPAnalysisReport& report, size_t num_collectives) {
    MP_LOG_INFO << "[MP] Analysis: attention blocks=" << report.attention_blocks << " mlp blocks=" << report.mlp_blocks
                << " lm head=" << (report.lm_head ? "split" : "whole") << " collectives=" << num_collectives
                << " heads=" << report.num_heads << " kv_heads=" << report.num_kv_heads
                << " head_dim=" << report.head_dim << " intermediate=" << report.intermediate_size
                << " sharded variables=" << report.sharded_variables.size() << std::endl;
    if (report.kv_replicas > 1) {
        MP_LOG_INFO << "[MP] " << report.num_kv_heads << " KV heads on " << report.num_kv_heads * report.kv_replicas
                    << " ranks: " << report.kv_replicas
                    << " ranks share each KV head and compute its K/V projections alike" << std::endl;
    }
    if (report.lm_head_copy_bytes != 0) {
        MP_LOG_INFO << "[MP] The LM head shares its weight with the embedding, which stays whole: splitting the LM "
                       "head adds a cut copy of "
                    << report.lm_head_copy_bytes / (1024 * 1024) << " MiB on every rank. Set OV_"
                    << ov::mp::tp::disable_lm_head_sharding.name()
                    << "=YES to keep it whole: less device memory, a slower decode step." << std::endl;
    }

    // Not an error, but it costs: whoever hits it needs to know without having been told to look.
    if (!report.unclaimed.empty()) {
        MP_WARN_ALWAYS << "[MP] Warning: " << report.unclaimed.size()
                       << " linear layers are not part of a recognized block and stay whole on every rank ("
                       << report.unclaimed_bytes / (1024 * 1024) << " MiB each rank); the first is '"
                       << report.unclaimed.front() << "'";
    }
}

/// `<directory>/tp_sharding_states_<model>_<N>ranks.txt`, the directory created; empty when not asked for.
std::string sharding_states_file(const MPConfig& cfg, const ov::Model& model, uint32_t world_size) {
    const auto directory = cfg.dump_sharding_states();
    if (directory.empty())
        return {};
    std::string name = model.get_friendly_name();
    std::replace_if(
        name.begin(),
        name.end(),
        [](unsigned char c) {
            return !std::isalnum(c) && c != '-';
        },
        '_');
    std::filesystem::create_directories(directory);
    const auto file = std::filesystem::path(directory) /
                      ("tp_sharding_states_" + name + "_" + std::to_string(world_size) + "ranks.txt");
    MP_REPORT << "[MP] Writing the sharding states to " << file.string() << std::endl;
    return file.string();
}

size_t constant_bytes(const ov::Model& model) {
    size_t bytes = 0;
    for (const auto& node : model.get_ops()) {
        if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(node))
            bytes += c->get_byte_size();
    }
    return bytes;
}

std::string mib(size_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / (1024.0 * 1024.0);
    return out.str();
}

std::string gib(uint64_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0) << " GiB";
    return out.str();
}

size_t count_collectives(const ov::Model& model) {
    size_t count = 0;
    for (const auto& node : model.get_ops()) {
        const auto* role = tp::get_role(*node);
        count += role && role->collective != tp::Collective::NONE ? 1 : 0;
    }
    return count;
}

constexpr const char* kNoRemoteContextImport =
    "[MP] importing into a caller-provided remote context is not supported: the plugin "
    "creates the rank contexts of its device group itself";

// Like any import, leaves the stream right after the blob. The header was validated by the reader.
void seek_past_container(std::istream& stream, std::streampos start) {
    runtime::hsm::Header header{};
    stream.clear();
    stream.seekg(start);
    stream.read(reinterpret_cast<char*>(&header), sizeof(header));
    stream.seekg(start + static_cast<std::streamoff>(header.container_size));
}

// Core hands a mapped blob to the devices that report caching_with_mmap, which is also how a tensor import is
// advertised.
bool device_imports_tensor(const std::shared_ptr<ov::ICore>& core, const std::string& device) {
    return ov::util::contains(core->get_property(device, ov::internal::supported_properties),
                              ov::internal::caching_with_mmap);
}
}  // namespace

Plugin::Plugin() {
    set_device_name("MP");
}

std::vector<ov::SoPtr<ov::IRemoteContext>> Plugin::create_rank_contexts(const std::vector<std::string>& device_names,
                                                                        const MPConfig& config) const {
    // The contexts are created one after another: creating one only publishes
    // the rank's setup payload, and the device plugin collects them all when
    // the first rank model is bound, by which time every rank has published.
    const auto rank_count = static_cast<uint32_t>(device_names.size());
    OV_ITT_SCOPED_TASK_BASE(itt::domains::mp_plugin, "MP::create_rank_contexts");
    const auto timeout_ms = config.get_communication_timeout_ms();
    auto endpoints = InProcessExchange::create_group(rank_count, std::chrono::milliseconds{timeout_ms});

    std::vector<ov::SoPtr<ov::IRemoteContext>> contexts(device_names.size());
    for (uint32_t rank = 0; rank < rank_count; ++rank) {
        ov::AnyMap params;
        params[ov::mp::internal::device_group.name()] = device_names;
        params[ov::mp::internal::groups.name()] = std::map<uint32_t, CollectiveGroup>{
            {0, CollectiveGroup{endpoints[rank], config.get_communication_backend()}}};
        params[ov::mp::internal::communication_timeout_ms.name()] = timeout_ms;
        if (const auto communication_buffer_size = config.get_communication_buffer_size();
            communication_buffer_size != 0) {
            params[ov::mp::internal::communication_buffer_size.name()] = communication_buffer_size;
        }
        contexts[rank] = get_core()->create_context(device_names[rank], params);
    }

    MP_LOG_INFO << "[MP] Created " << rank_count << " rank contexts" << std::endl;
    return contexts;
}

void Plugin::build_call_config(const ov::AnyMap& properties, MPConfig& config, ov::AnyMap& forwarded) const {
    // Whatever the plugin was configured with first, so the call can override
    // it rather than lose to it -- the old insert-into-a-map did the opposite
    // and silently kept the older value.
    config.set_user_property(m_config.user_properties(), ov::OptionVisibility::RELEASE);

    forwarded = m_device_config;
    ov::AnyMap own;
    for (const auto& entry : properties) {
        if (config.owns(entry.first)) {
            own.insert(entry);
        } else {
            forwarded[entry.first] = entry.second;
        }
    }
    config.set_user_property(own, ov::OptionVisibility::RELEASE);

    // The MP blob contains the rank blobs, and the core caches it as a whole;
    // a rank compilation must not add a cache entry of its own.
    strip_cache_location(forwarded);
    forwarded[ov::cache_dir.name()] = std::string{};
    force_one_stream(forwarded);

    // Reads the environment, then locks the values down.
    config.finalize(nullptr, nullptr);
}

void Plugin::check_collective_support(const std::vector<std::string>& device_names, const MPConfig& config) const {
    OV_ITT_SCOPED_TASK_BASE(itt::domains::mp_plugin, "MP::check_collective_support");
    const auto type = MPConfig::device_type(device_names);
    const auto internal = get_core()->get_property(type, ov::internal::supported_properties);
    OPENVINO_ASSERT(ov::util::contains(internal, ov::mp::internal::communication_support.name()) &&
                        ov::util::contains(internal, ov::mp::internal::communication_backends.name()),
                    "[MP] the ",
                    type,
                    " plugin does not support model-parallel collectives");

    // The device plugin decides what it can serve, distinct devices included.
    const ov::AnyMap group{{ov::mp::internal::device_group.name(), device_names}};
    auto query = group;
    query[ov::mp::internal::communication_backend.name()] = config.get_communication_backend();
    const auto reason =
        get_core()->get_property(type, ov::mp::internal::communication_support.name(), query).as<std::string>();
    if (reason.empty())
        return;

    // What would serve these devices instead, so the caller does not have to guess.
    const auto backends = get_core()
                              ->get_property(type, ov::mp::internal::communication_backends.name(), group)
                              .as<std::vector<std::string>>();
    OPENVINO_THROW("[MP] ",
                   reason,
                   "; communication backends available for ",
                   ov::util::join(device_names, ","),
                   ": ",
                   backends.empty() ? std::string("none") : ov::util::join(backends, ","));
}

void Plugin::check_rank_memory(const ov::Model& analyzed,
                               const std::vector<std::string>& device_names,
                               uint32_t shard_degree,
                               size_t staging,
                               const ov::AnyMap& rank_config) const {
    const auto type = MPConfig::device_type(device_names);
    const auto internal = get_core()->get_property(type, ov::internal::supported_properties);
    if (!ov::util::contains(internal, ov::mp::internal::device_memory.name()))
        return;

    // The fixed staging is allocated with the rank contexts, before any weight: it counts as kept whole.
    auto weights = tp::rank_weights(analyzed, shard_degree, constant_precision(device_names.front(), rank_config));
    weights.replicated += staging;
    for (auto& bytes : weights.per_rank)
        bytes += staging;
    const std::string what = staging == 0 ? " for its weights" : " for its weights and collective staging";
    uint64_t min_free = std::numeric_limits<uint64_t>::max();
    std::ostringstream failure;
    for (size_t rank = 0; rank < device_names.size(); ++rank) {
        const auto memory = get_core()
                                ->get_property(device_names[rank], ov::mp::internal::device_memory.name(), {})
                                .as<ov::mp::internal::DeviceMemory>();
        OPENVINO_ASSERT(staging <= memory.max_allocation,
                        "[MP] ",
                        ov::mp::communication_buffer_size.name(),
                        " of ",
                        staging,
                        " bytes is more than ",
                        device_names[rank],
                        " allocates at once (",
                        memory.max_allocation,
                        " bytes)");
        const uint64_t free = memory.total > memory.used ? memory.total - memory.used : 0;
        min_free = std::min(min_free, free);
        MP_LOG_INFO << "[MP] Rank " << rank << what << ": at least " << gib(weights.per_rank[rank]) << ", "
                    << device_names[rank] << " has " << gib(free) << " free of " << gib(memory.total) << std::endl;
        if (weights.per_rank[rank] > free && failure.tellp() == 0) {
            failure << "rank " << rank << " needs at least " << gib(weights.per_rank[rank]) << what << ", "
                    << device_names[rank] << " has " << gib(free) << " free of " << gib(memory.total);
        }
    }
    if (failure.tellp() == 0)
        return;

    const auto needed = tp::min_world_size(weights, static_cast<size_t>(min_free));
    std::ostringstream advice;
    if (needed == 0) {
        advice << "the part every rank keeps whole alone is more than a device has free, so no number of devices "
                  "is enough";
    } else {
        advice << "at least " << std::max<size_t>(needed, shard_degree + 1)
               << " devices with this much free memory are needed";
    }
    OPENVINO_THROW("[MP] The model does not fit even split over ",
                   shard_degree,
                   " devices: ",
                   failure.str(),
                   ". Every rank keeps ",
                   gib(weights.replicated),
                   " of the weights whole and a share of the other ",
                   gib(weights.split),
                   "; ",
                   advice.str(),
                   ".");
}

ov::element::Type Plugin::constant_precision(const std::string& device, const ov::AnyMap& rank_config) const {
    const auto config = get_core()->get_supported_property(device, rank_config, false);
    const auto supported = get_core()->get_property(device, ov::supported_properties);
    // The rank's compile configuration first, then what the device itself is set to.
    const auto setting = [&](const std::string& name) -> ov::Any {
        if (const auto it = config.find(name); it != config.end())
            return it->second;
        if (ov::util::contains(supported, name))
            return get_core()->get_property(device, name, {});
        return {};
    };
    const auto mode = setting(ov::hint::execution_mode.name());
    if (!mode.empty() && mode.as<ov::hint::ExecutionMode>() == ov::hint::ExecutionMode::ACCURACY)
        return ov::element::dynamic;
    const auto precision = setting(ov::hint::inference_precision.name());
    return precision.empty() ? ov::element::dynamic : precision.as<ov::element::Type>();
}

std::vector<std::string> Plugin::device_uuids(const std::vector<std::string>& device_names) const {
    std::vector<std::string> uuids;
    uuids.reserve(device_names.size());
    for (const auto& name : device_names) {
        uuids.push_back(ov::Any(get_core()->get_property(name, ov::device::uuid)).as<std::string>());
    }
    return uuids;
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties) const {
    OV_ITT_SCOPED_TASK_BASE(itt::domains::mp_plugin, "MP::compile_model");
    MPConfig cfg;
    ov::AnyMap config;
    build_call_config(properties, cfg, config);

    auto device_names = cfg.resolve_device_names();
    check_parallelism(cfg);
    reject_linear_attention(*model);
    const bool shard_only = cfg.shard_only();
    if (!shard_only) {
        check_collective_support(device_names, cfg);
    }
    // Weights are always divided by however many devices were asked for.
    // Under shard_only only the first rank is built and run, so the number of
    // ranks drops to one while the sharding degree does not.
    const auto shard_degree = static_cast<uint32_t>(device_names.size());
    if (shard_only) {
        device_names.resize(1);
    }
    const auto rank_count = static_cast<uint32_t>(device_names.size());
    auto device_keys = device_uuids(device_names);

    // Pass 1, once: annotations proven for the whole model.
    auto analyzed = model->clone();
    auto report = std::make_shared<tp::TPAnalysisReport>();
    {
        tp::TPAnalyzerConfig analyzer_config{shard_degree, !cfg.get_disable_lm_head_sharding()};
        analyzer_config.dump_sharding_states = sharding_states_file(cfg, *model, shard_degree);
        ov::pass::Manager manager("TP analysis");
        manager.register_pass<tp::TPLayerAnalyzer>(analyzer_config, report);
        manager.run_passes(analyzed);
    }
    const size_t num_collectives = shard_only ? 0 : count_collectives(*analyzed);
    log_analysis(*report, num_collectives);
    check_rank_memory(*analyzed,
                      device_names,
                      shard_degree,
                      shard_only ? 0 : cfg.get_communication_buffer_size(),
                      config);

    // A shard stripped of its collectives runs alone, on an ordinary context.
    const auto rank_contexts =
        shard_only ? std::vector<ov::SoPtr<ov::IRemoteContext>>{} : create_rank_contexts(device_names, cfg);

    std::vector<ov::SoPtr<ov::ICompiledModel>> rank_compiled(rank_count);
    for (uint32_t rank = 0; rank < rank_count; ++rank) {
        // Passes 2 and 3 on a clone that shares the constant data.
        auto rank_model = analyzed->clone();
        auto stats = std::make_shared<tp::TPShardingStats>();
        {
            ov::pass::Manager manager("TP rank " + std::to_string(rank));
            manager.register_pass<tp::TPWeightShardingPass>(rank, shard_degree, stats);
            manager.register_pass<tp::TPInsertCollectives>(rank, shard_degree);
            manager.run_passes(rank_model);
        }
        tp::strip_annotations(*rank_model);

        MP_LOG_INFO << "[MP] Rank " << rank << ": " << rank_model->get_ordered_ops().size() << " ops, "
                    << num_collectives << " collectives, " << mib(constant_bytes(*rank_model))
                    << " MiB of constants; weights cut: " << stats->views << " views, " << stats->copies << " copies ("
                    << mib(stats->copied_bytes) << " MiB copied)" << std::endl;

        if (shard_only) {
            strip_collectives(rank_model);
            rank_compiled[rank] = get_core()->compile_model(rank_model, device_names[rank], config);
        } else {
            OV_ITT_SCOPED_TASK_BASE(itt::domains::mp_plugin, "MP::compile_rank");
            rank_compiled[rank] = get_core()->compile_model(rank_model, rank_contexts[rank], config);
        }
    }

    return std::make_shared<CompiledModel>(model,
                                           shared_from_this(),
                                           std::move(rank_compiled),
                                           std::move(device_names),
                                           std::move(device_keys),
                                           std::move(report->sharded_variables),
                                           report->kv_replicas,
                                           /*loaded_from_cache=*/false,
                                           cfg);
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties,
                                                          const ov::SoPtr<ov::IRemoteContext>& context) const {
    OPENVINO_NOT_IMPLEMENTED;
}

void Plugin::set_property(const ov::AnyMap& properties) {
    ov::AnyMap own;
    for (const auto& entry : properties) {
        if (m_config.owns(entry.first)) {
            own.insert(entry);
        } else {
            m_device_config[entry.first] = entry.second;
        }
    }
    // Validated here rather than at the next compile, and overwriting rather
    // than losing to whatever was set first.
    m_config.set_user_property(own, ov::OptionVisibility::RELEASE);
}

std::vector<std::string> Plugin::query_devices(const ov::AnyMap& arguments) const {
    MPConfig cfg;
    ov::AnyMap forwarded;
    build_call_config(arguments, cfg, forwarded);

    return cfg.requested_device_names();
}

std::vector<ov::PropertyName> Plugin::rank_caching_properties(const ov::AnyMap& arguments) const {
    // Without rank devices there is no device plugin to ask.
    const auto devices = query_devices(arguments);
    if (devices.empty()) {
        return {};
    }
    return get_core()->get_property(devices.front(), ov::internal::caching_properties);
}

ov::Any Plugin::aggregate_rank_property(const std::string& name, const ov::AnyMap& arguments) const {
    // Set on MP, the value reaches every rank in place of the device plugin's own.
    if (const auto it = m_device_config.find(name); it != m_device_config.end()) {
        return it->second;
    }
    // An MP blob is a container of one device-plugin blob per rank, so anything
    // that makes a single rank's blob unique makes the whole thing unique.
    // Values are joined across ranks so a heterogeneous set of devices cannot
    // collide with a homogeneous one in the cache hash.
    const auto devices = query_devices(arguments);
    std::string joined;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (i != 0) {
            joined += ";";
        }
        joined += get_core()->get_property(devices[i], name, {}).as<std::string>();
    }
    return joined;
}

ov::Any Plugin::get_property(const std::string& name, const ov::AnyMap& arguments) const {
    if (name == ov::supported_properties.name()) {
        std::vector<ov::PropertyName> properties{
            ov::PropertyName{ov::supported_properties.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::device::full_name.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::device::capabilities.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::compatibility_check.name(), ov::PropertyMutability::RO},
            // The core hands it over on a weightless cache load; the ranks read their weights from it.
            ov::PropertyName{ov::weights_path.name(), ov::PropertyMutability::RW},
        };

        const auto own = m_config.supported_properties();
        properties.insert(properties.end(), own.begin(), own.end());
        return properties;
    } else if (name == ov::device::full_name.name()) {
        return std::string("MP");
    } else if (name == ov::device::capabilities.name()) {
        return std::vector<std::string>{ov::device::capability::EXPORT_IMPORT};
    } else if (name == ov::compatibility_check.name()) {
        if (const auto it = arguments.find(ov::runtime_requirements.name()); it != arguments.end()) {
            const auto& requirements = it->second.as<std::string>();
            if (!requirements.empty()) {
                return hsm::is_runtime_requirements_compatible(requirements) ? ov::CompatibilityCheck::SUPPORTED
                                                                             : ov::CompatibilityCheck::UNSUPPORTED;
            }
        }
        return ov::CompatibilityCheck::NOT_APPLICABLE;
    } else if (name == ov::internal::supported_properties.name()) {
        return std::vector<ov::PropertyName>{
            ov::PropertyName{ov::internal::caching_properties.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::internal::caching_with_mmap.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::internal::emit_hsm_format.name(), ov::PropertyMutability::RO},
        };
    } else if (name == ov::internal::emit_hsm_format.name()) {
        return true;
    } else if (name == ov::internal::caching_properties.name()) {
        auto properties = rank_caching_properties(arguments);
        properties.emplace_back(ov::device::priorities.name(), ov::PropertyMutability::RW);
        properties.emplace_back(ov::mp::parallelism.name(), ov::PropertyMutability::RW);
        // The rank blobs hold the collectives of the backend the rank contexts resolved.
        properties.emplace_back(ov::mp::communication_backend.name(), ov::PropertyMutability::RW);
        // Changes the rank models and the collectives baked into the blob.
        properties.emplace_back(ov::mp::tp::disable_lm_head_sharding.name(), ov::PropertyMutability::RW);
        // Properties for single rank devices change their blobs as well.
        properties.emplace_back(ov::device::properties.name(), ov::PropertyMutability::RW);
        return properties;
    } else if (name == ov::device::properties.name()) {
        const auto it = m_device_config.find(name);
        return it != m_device_config.end() ? it->second : ov::Any{ov::AnyMap{}};
    } else if (name == ov::weights_path.name()) {
        const auto it = m_device_config.find(name);
        return it != m_device_config.end() ? it->second : ov::Any{std::string{}};
    } else if (name == ov::mp::tp::disable_lm_head_sharding.name()) {
        // Set through the environment only: the cache key needs the value in effect.
        MPConfig cfg;
        ov::AnyMap forwarded;
        build_call_config(arguments, cfg, forwarded);
        return cfg.get_disable_lm_head_sharding();
    } else if (name == ov::mp::parallelism.name() && m_config.user_properties().count(name) == 0) {
        // No default: compile_model() refuses a call that does not choose it.
        return {};
    } else if (m_config.owns(name)) {
        // Unset options answer with their default rather than refusing: the
        // cache hash queries every caching property before any topology has
        // been chosen, and a throw there would disable caching outright.
        return m_config.get_property(name, ov::OptionVisibility::RELEASE);
    }

    // Everything the device plugin folds into its cache hash has to be answerable
    // here too, otherwise Core cannot build a compile config for MP.
    if (ov::util::contains(rank_caching_properties(arguments), name)) {
        return aggregate_rank_property(name, arguments);
    }
    OPENVINO_THROW("[MP] Unsupported property: ", name);
}

ov::SoPtr<ov::IRemoteContext> Plugin::create_context(const ov::AnyMap&) const {
    OPENVINO_THROW_NOT_IMPLEMENTED("[MP] has no remote context of its own; the context of an MP compiled model, "
                                   "CompiledModel::get_context(), gives host tensors");
}

ov::SoPtr<ov::IRemoteContext> Plugin::get_default_context(const ov::AnyMap&) const {
    OPENVINO_THROW_NOT_IMPLEMENTED("[MP] has no remote context of its own; the context of an MP compiled model, "
                                   "CompiledModel::get_context(), gives host tensors");
}

ov::SupportedOpsMap Plugin::query_model(const std::shared_ptr<const ov::Model>& model,
                                        const ov::AnyMap& properties) const {
    OPENVINO_ASSERT(model != nullptr, "[MP] query_model: model is null");

    MPConfig cfg;
    ov::AnyMap config;
    build_call_config(properties, cfg, config);

    const auto device_names = cfg.resolve_device_names();

    // Every rank compiles the same op set, so whatever the device plugin supports
    // on one rank is what MP supports as a whole. The collectives inserted
    // later are invisible at query time -- they do not exist in the user model.
    auto supported = get_core()->query_model(model, device_names.front(), config);
    for (auto& entry : supported) {
        entry.second = get_device_name();
    }
    return supported;
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_container(const ov::runtime::hsm::Reader& reader,
                                                             const ov::Tensor& container,
                                                             const ov::AnyMap& properties) const {
    OV_ITT_SCOPED_TASK_BASE(itt::domains::mp_plugin, "MP::import_model");
    // Nothing else is read from a blob this runtime cannot use.
    check_hsm_runtime_requirements(reader);

    HsmReaderHandler sections;
    reader.read_sections({&sections});
    sections.check_structure();
    auto metadata = read_hsm_metadata(sections.metadata());
    OPENVINO_ASSERT(sections.rank_count() == metadata.world_size,
                    "[MP] Cannot import compiled blob: ",
                    metadata.world_size,
                    " ranks declared but ",
                    sections.rank_count(),
                    " rank sections found");

    MPConfig cfg;
    ov::AnyMap config;
    build_call_config(properties, cfg, config);

    // The MP blob is what we are reading right now. Forwarding it would
    // make the device plugin try to import the outer blob instead of its own.
    config.erase(ov::hint::compiled_blob.name());

    // The blob is bound to the topology it was produced on: rank r's graph was
    // compiled for a specific device, and the collectives assume that exact
    // rank order. Silently retargeting would produce a model that runs and is
    // wrong.
    const auto requested_devices = cfg.requested_device_names();
    OPENVINO_ASSERT(requested_devices.empty() || requested_devices == metadata.device_names,
                    "[MP] compiled blob was produced for ",
                    ov::Any(metadata.device_names).as<std::string>(),
                    " but ",
                    ov::Any(requested_devices).as<std::string>(),
                    " was requested");
    OPENVINO_ASSERT(!cfg.parallelism_chosen() || cfg.get_parallelism() == metadata.parallelism,
                    "[MP] compiled blob was produced for ",
                    ov::mp::parallelism.name(),
                    " ",
                    metadata.parallelism,
                    " but ",
                    cfg.get_parallelism(),
                    " was requested");
    check_collective_support(metadata.device_names, cfg);
    auto device_keys = device_uuids(metadata.device_names);

    const auto rank_contexts = create_rank_contexts(metadata.device_names, cfg);

    std::vector<ov::SoPtr<ov::ICompiledModel>> rank_compiled(metadata.world_size);
    for (uint32_t rank = 0; rank < metadata.world_size; ++rank) {
        const auto& section = sections.rank(rank);
        OPENVINO_ASSERT(section.size() != 0, "[MP] compiled blob has an empty payload for rank ", rank);
        if (container && device_imports_tensor(get_core(), metadata.device_names[rank])) {
            // A view of the mapped container: the rank blob is not copied before its device reads it.
            rank_compiled[rank] =
                get_core()->import_model(hsm::section_tensor(section, container), rank_contexts[rank], config);
        } else {
            hsm::SectionStreamBuf buffer{section};
            std::istream payload{&buffer};
            rank_compiled[rank] = get_core()->import_model(payload, rank_contexts[rank], config);
        }
        OPENVINO_ASSERT(rank_compiled[rank],
                        "[MP] the device plugin refused the cached blob of rank ",
                        rank,
                        " on ",
                        metadata.device_names[rank],
                        "; it was compiled with a different cache mode");
    }

    // No IR here: the user model was consumed at compile time and is not part
    // of the blob, only its ports are.
    return std::make_shared<CompiledModel>(nullptr,
                                           shared_from_this(),
                                           std::move(rank_compiled),
                                           std::move(metadata.device_names),
                                           std::move(device_keys),
                                           std::move(metadata.sharded_state_ids),
                                           metadata.state_replicas,
                                           /*loaded_from_cache=*/true,
                                           cfg,
                                           ImportedPorts{std::move(metadata.inputs), std::move(metadata.outputs)});
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& model, const ov::AnyMap& properties) const {
    const auto start = model.tellg();
    auto reader = ov::runtime::hsm::Reader::open(model);
    OPENVINO_ASSERT(reader,
                    start == std::streampos(-1) ? "[MP] import_model needs a seekable stream"
                                                : "[MP] the stream does not hold an MP compiled blob");
    auto compiled = import_container(*reader, {}, properties);
    seek_past_container(model, start);
    return compiled;
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& model,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    OPENVINO_THROW(kNoRemoteContextImport);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& model, const ov::AnyMap& properties) const {
    auto reader = ov::runtime::hsm::Reader::open(static_cast<const std::byte*>(model.data()), model.get_byte_size());
    OPENVINO_ASSERT(reader, "[MP] the tensor does not hold an MP compiled blob");
    return import_container(*reader, model, properties);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& model,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    OPENVINO_THROW(kNoRemoteContextImport);
}

}  // namespace ov::mp
