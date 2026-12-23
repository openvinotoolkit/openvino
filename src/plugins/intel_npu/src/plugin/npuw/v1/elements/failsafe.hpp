// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "../../weight_sharing_tensor_view.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov::npuw::failsafe {

class InferRequest;

// Every NPUW sub-request is a failsafe request, a single device included: it selects the tensor of a shared weight
// (WeightSharingTensorView) for the device it runs on. The device changes on a fallback: the remote tensor imported
// into the NPU must not reach the CPU.
class CompiledModel final : public ov::ICompiledModel {
public:
    using Factory = std::function<ov::SoPtr<ov::ICompiledModel>(const std::string& device)>;

    static ov::SoPtr<ov::ICompiledModel> create(const std::shared_ptr<ov::Model>& model,
                                                const std::shared_ptr<const ov::IPlugin>& plugin,
                                                const std::vector<std::string>& devices,
                                                const Factory& factory);

    CompiledModel(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const std::vector<std::string>& devices,
                  const Factory& factory);

    void export_model(std::ostream& model) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;

    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;
    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override;

    std::size_t active_device_index() const;
    std::string active_device_name() const;
    bool is_at_last_device() const;

private:
    friend class InferRequest;

    struct ActiveState {
        std::size_t device_index = 0;
        std::size_t generation = 0;
        ov::SoPtr<ov::ICompiledModel> compiled_model;
    };

    ActiveState ensure_active_compiled_model_locked() const;
    ActiveState failover_from_locked(std::size_t generation, const char* stage, std::exception_ptr failure) const;
    std::shared_ptr<ov::IAsyncInferRequest> create_request(std::size_t& generation) const;
    bool is_generation_current(std::size_t generation) const;

    std::vector<std::string> m_devices;
    Factory m_factory;
    mutable std::mutex m_mutex;
    mutable std::optional<ActiveState> m_active_state;
};

class InferRequest final : public ov::ISyncInferRequest {
public:
    explicit InferRequest(std::shared_ptr<const CompiledModel> compiled_model);

    void infer() override;

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override;
    void check_tensors() const override;

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

private:
    friend class CompiledModel;

    // The wrapper exposes stable public tensors even if the inner infer request
    // gets recreated on failover. Keying by (node, port index, input/output
    // side) keeps wrapper-owned tensors distinct from the inner request's
    // transient tensor handles and also avoids collisions in trivial graphs
    // where input/output descriptors may alias.
    struct PortKey {
        const ov::Node* node = nullptr;
        std::size_t index = 0;
        bool is_output = false;

        bool operator<(const PortKey& other) const {
            return std::tie(node, index, is_output) < std::tie(other.node, other.index, other.is_output);
        }
    };

    void ensure_inner_request_locked() const;
    // The port of the inner request matching a port of this request
    ov::Output<const ov::Node> inner_port_locked(const ov::Output<const ov::Node>& port) const;
    // Binds the tensor to the inner request; a shared weight is given as the tensor for the active device
    void set_inner_tensor_locked(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) const;
    // The tensor bound to the port: the WeightSharingTensorView of a shared weight, the inner request's one otherwise
    ov::SoPtr<ov::ITensor> get_tensor_locked(const ov::Output<const ov::Node>& port) const;
    PortKey port_key_locked(const ov::Output<const ov::Node>& port) const;
    bool is_output_port_locked(const ov::Output<const ov::Node>& port) const;

    std::shared_ptr<const CompiledModel> m_failsafe_compiled_model;
    mutable std::mutex m_mutex;
    mutable std::shared_ptr<ov::IAsyncInferRequest> m_request;
    mutable std::size_t m_generation = std::numeric_limits<std::size_t>::max();
    // The shared weights set to this request: the inner request may hold their remote tensors instead
    std::map<PortKey, ov::SoPtr<ov::ITensor>> m_weight_sharing_views;
};

}  // namespace ov::npuw::failsafe
