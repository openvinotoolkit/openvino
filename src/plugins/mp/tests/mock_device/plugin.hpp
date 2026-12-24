// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "compiled_model.hpp"
#include "context.hpp"
#include "openvino/runtime/iplugin.hpp"

namespace ov::test::mp_mock {

/// The device plugin of the mock rank devices. Its name comes from the registration.
class Plugin : public ov::IPlugin {
public:
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties) const override;
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties,
                                                      const ov::SoPtr<ov::IRemoteContext>& context) const override;
    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name, const ov::AnyMap& arguments) const override;
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap& remote_properties) const override;
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap& remote_properties) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream& model, const ov::AnyMap& properties) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream& model,
                                                     const ov::SoPtr<ov::IRemoteContext>& context,
                                                     const ov::AnyMap& properties) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor& model,
                                                     const ov::AnyMap& properties) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor& model,
                                                     const ov::SoPtr<ov::IRemoteContext>& context,
                                                     const ov::AnyMap& properties) const override;
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>& model,
                                    const ov::AnyMap& properties) const override;

private:
    /// The device ids of a device group, or why the mock cannot run it.
    struct DeviceGroup {
        std::vector<size_t> ids;
        std::string problem;
    };

    DeviceGroup describe(const std::vector<std::string>& names) const;
    /// Empty if the group runs with `backend`, otherwise the reason.
    std::string support(const DeviceGroup& group, const std::string& backend) const;
    /// Whether the plugin implements the collective contract, as registered.
    bool has_collectives() const;
    ov::Any query_collectives(const std::string& name, const ov::AnyMap& arguments) const;
    std::shared_ptr<Context> create_mp_context(const ov::AnyMap& params) const;
    std::string device_name(size_t id) const;

    Config m_config;
    mutable std::mutex m_mutex;
    mutable std::vector<std::shared_ptr<Context>> m_default_contexts;
};

}  // namespace ov::test::mp_mock
