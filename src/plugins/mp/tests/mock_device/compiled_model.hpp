// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "context.hpp"
#include "openvino/core/model.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::runtime {
class Executable;
}  // namespace ov::runtime

namespace ov::test::mp_mock {

/// What a model is compiled with.
struct Config {
    uint32_t num_streams = 1;
    uint32_t channel_base = 0;
    ov::element::Type inference_precision = ov::element::f32;
    ov::element::Type kv_cache_precision = ov::element::f16;
    ov::hint::ExecutionMode execution_mode = ov::hint::ExecutionMode::PERFORMANCE;
    ov::CacheMode cache_mode = ov::CacheMode::OPTIMIZE_SPEED;
    bool enable_profiling = false;

    /// Throws for a property the mock does not know.
    void set(const ov::AnyMap& properties);
    /// What an export keeps.
    ov::AnyMap get() const;
};

/// A copy of `model` to compile: constants of its own, the cache inputs settled.
std::shared_ptr<ov::Model> prepare_model(const std::shared_ptr<const ov::Model>& model, const Config& config);

class CompiledModel : public ov::ICompiledModel {
public:
    /// `model` comes from prepare_model().
    CompiledModel(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const ov::SoPtr<ov::IRemoteContext>& context,
                  const Config& config);

    void export_model(std::ostream& stream) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;
    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

    /// What the reference interpreter runs: the paged attention bound to the mock's caches.
    const std::shared_ptr<ov::Model>& executed_model() const {
        return m_executed;
    }
    /// Where the collectives of the model meet those of the other ranks; null for a model without collectives.
    const std::shared_ptr<ov::op::util::CollectiveRendezvous>& rendezvous() const {
        return m_rendezvous;
    }
    Device& device() const {
        return m_context->device();
    }
    /// Fails the calls of the rank's group, so that the other ranks do not wait for this one.
    void abort_collectives(const std::string& reason) const;

private:
    std::shared_ptr<ov::Model> m_model;
    std::shared_ptr<ov::Model> m_executed;
    std::shared_ptr<Context> m_context;
    Config m_config;
    std::shared_ptr<Group> m_group;
    std::shared_ptr<ov::op::util::CollectiveRendezvous> m_rendezvous;
};

class InferRequest : public ov::ISyncInferRequest {
public:
    explicit InferRequest(const std::shared_ptr<const CompiledModel>& model);

    void infer() override;
    void check_tensors() const override;
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

private:
    void run();

    std::shared_ptr<const CompiledModel> m_model;
    std::shared_ptr<ov::runtime::Executable> m_executable;
    ov::EvaluationContext m_evaluation_context;
    std::vector<ov::SoPtr<ov::IVariableState>> m_states;
};

/// Reads a blob of CompiledModel::export_model(); `properties` of the import give the weights left out of it.
std::shared_ptr<ov::Model> read_blob(std::istream& stream, const ov::AnyMap& properties, ov::AnyMap& config);

}  // namespace ov::test::mp_mock
