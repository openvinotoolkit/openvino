// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "mp/mp_config.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "openvino/runtime/iplugin.hpp"

namespace ov::mp {

class Plugin : public ov::IPlugin {
public:
    Plugin();
    ~Plugin() = default;

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties) const override;

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties,
                                                      const ov::SoPtr<ov::IRemoteContext>& context) const override;

    void set_property(const ov::AnyMap& properties) override;

    ov::Any get_property(const std::string& name, const ov::AnyMap& arguments) const override;

    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap& remote_properties) const override;

    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap& remote_properties) const override;

    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>& model,
                                    const ov::AnyMap& properties) const override;

    std::shared_ptr<ov::ICompiledModel> import_model(std::istream& model, const ov::AnyMap& properties) const override;

    std::shared_ptr<ov::ICompiledModel> import_model(std::istream& model,
                                                     const ov::SoPtr<ov::IRemoteContext>& context,
                                                     const ov::AnyMap& properties) const override;

    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor& model,
                                                     const ov::AnyMap& properties) const override;

    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor& model,
                                                     const ov::SoPtr<ov::IRemoteContext>& context,
                                                     const ov::AnyMap& properties) const override;

private:
    /// One remote context per rank, created by the device plugin with the MP
    /// parameters of the collective contract: the device group and this rank's
    /// endpoint of an in-process exchange. The device plugin builds the
    /// communicator; every rank model compiled or imported with its context is
    /// bound to it. Used by both compile and import.
    std::vector<ov::SoPtr<ov::IRemoteContext>> create_rank_contexts(const std::vector<std::string>& device_names,
                                                                    const MPConfig& config) const;

    /// Restores a compiled model from an MP blob, shared by the `import_model`
    /// overloads. `container` is the tensor the reader was opened on, if any:
    /// the ranks then import views of it instead of copies.
    std::shared_ptr<ov::ICompiledModel> import_container(const ov::runtime::hsm::Reader& reader,
                                                         const ov::Tensor& container,
                                                         const ov::AnyMap& properties) const;

    /// The rank device list for property queries, which arrive without a
    /// compile config. Empty when the arguments name no devices.
    std::vector<std::string> query_devices(const ov::AnyMap& arguments) const;

    /// The rank device plugin's cache-defining properties, which are also
    /// supported: an MP blob is a container of rank blobs.
    std::vector<ov::PropertyName> rank_caching_properties(const ov::AnyMap& arguments) const;

    /// Answers a device-plugin property on behalf of the whole rank set.
    ov::Any aggregate_rank_property(const std::string& name, const ov::AnyMap& arguments) const;

    /// Builds the configuration of one call: what the plugin was configured
    /// with, overridden by what the call passed, finalized so the environment
    /// gets its say. Everything that is not supported by MP lands
    /// in `forwarded`, ready for the rank compilations.
    void build_call_config(const ov::AnyMap& properties, MPConfig& config, ov::AnyMap& forwarded) const;

    /// Asks the rank devices' plugin whether it can run the collectives of
    /// `device_names` with the configured backend; throws its reason if not.
    void check_collective_support(const std::vector<std::string>& device_names, const MPConfig& config) const;

    /// Throws, with the fewest devices that would do, when a rank's weights and fixed staging
    /// buffer exceed its device's free memory, or the staging buffer its largest allocation. Skipped
    /// when the device plugin does not report its memory.
    void check_rank_memory(const ov::Model& analyzed,
                           const std::vector<std::string>& device_names,
                           uint32_t shard_degree,
                           size_t staging,
                           const ov::AnyMap& rank_config) const;

    /// The precision `device` keeps floating-point constants in when compiled with `rank_config`: its inference
    /// precision; dynamic when it keeps them as they are (ACCURACY execution mode) or reports no precision.
    ov::element::Type constant_precision(const std::string& device, const ov::AnyMap& rank_config) const;

    /// The UUIDs of the devices, which identify a device across its names.
    std::vector<std::string> device_uuids(const std::vector<std::string>& device_names) const;

    /// Only ever holds what was explicitly set -- defaults and the environment
    /// are resolved per call.
    MPConfig m_config;

    /// Everything else set on the plugin, forwarded verbatim to the rank
    /// compilations.
    ov::AnyMap m_device_config;
};

}  // namespace ov::mp
