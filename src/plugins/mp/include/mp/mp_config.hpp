// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "mp/internal_properties.hpp"
#include "mp/mp_debug.hpp"
#include "openvino/runtime/plugin_config.hpp"

#ifdef MP_DEBUG_CONFIG
#    define OV_CONFIG_MP_DEBUG_OPTION(PropertyNamespace, PropertyVar, ...) \
        OV_CONFIG_DEBUG_OPTION(PropertyNamespace, PropertyVar, __VA_ARGS__)
#    define OV_CONFIG_MP_DEBUG_GLOBAL_OPTION(PropertyNamespace, PropertyVar, ...) \
        OV_CONFIG_DEBUG_GLOBAL_OPTION(PropertyNamespace, PropertyVar, __VA_ARGS__)
#else
#    define OV_CONFIG_MP_DEBUG_OPTION(...)
#    define OV_CONFIG_MP_DEBUG_GLOBAL_OPTION(...)
#endif

namespace ov::mp {

struct MPConfig : public ov::PluginConfig {
    MPConfig() = default;
    explicit MPConfig(const ov::AnyMap& properties) {
        set_property(properties);
    }

    MPConfig(const MPConfig& other) : MPConfig() {
        assign(other);
    }
    MPConfig& operator=(const MPConfig& other) {
        if (this != &other) {
            assign(other);
        }
        return *this;
    }

    /// The rank devices in rank order, from ov::device::priorities ("MP:GPU.0,GPU.1").
    ///
    /// Empty when no device was listed, which is legal on import: the blob
    /// carries the devices it was produced on and the config only gets a say
    /// when it asks for different ones. `compile_model` requires devices and
    /// calls `resolve_device_names` instead.
    std::vector<std::string> requested_device_names() const;

    /// `requested_device_names()` checked for compilation: at least two
    /// devices, all of one device type.
    std::vector<std::string> resolve_device_names() const;

    /// The device type shared by all `names` ("GPU" for "GPU.0,GPU.1"); throws
    /// when they have different types.
    static std::string device_type(const std::vector<std::string>& names);

    /// Whether `name` is one of this plugin's own options rather than
    /// something meant for the per-rank GPU compilations.
    bool owns(const std::string& name) const;

    /// The options a user is allowed to set through the public API.
    std::vector<ov::PropertyName> supported_properties() const;

    /// What was explicitly set, so a per-call config can start from what the
    /// plugin was configured with.
    const ov::AnyMap& user_properties() const {
        return m_user_properties;
    }

    /// Whether the caller set ov::mp::parallelism, on the plugin or in the call;
    /// still known after finalize(), which forgets what was set explicitly.
    bool parallelism_chosen() const {
        return m_parallelism_chosen;
    }

    // ---- Debug tier ------------------------------------------------------
    //
    // Named accessors rather than MP_DEBUG_OPT at every call site: the macro
    // and the release-build value then live in exactly one place each, and
    // reading a debug option looks the same as reading any other.

    static ov::log::Level verbosity() {
        return MP_DEBUG_GLOBAL_OPT(verbose, ov::log::Level::NO);
    }

    std::string dump_sharding_states() const {
        return MP_DEBUG_OPT(*this, dump_sharding_states, std::string{});
    }

    bool shard_only() const {
        return MP_DEBUG_OPT(*this, shard_only, false);
    }

protected:
    void finalize_impl(const ov::IRemoteContext*) override {
        m_parallelism_chosen = is_set_by_user(ov::mp::parallelism);
    }

private:
    void assign(const MPConfig& other) {
        m_user_properties = other.m_user_properties;
        m_is_finalized = other.m_is_finalized;
        m_parallelism_chosen = other.m_parallelism_chosen;
        for (const auto& entry : other.m_options_map) {
            m_options_map.at(entry.first)->set_any(entry.second->get_any());
        }
    }

    bool m_parallelism_chosen = false;

#include "mp/options.inl"
};

}  // namespace ov::mp

#undef OV_CONFIG_MP_DEBUG_OPTION
#undef OV_CONFIG_MP_DEBUG_GLOBAL_OPTION
