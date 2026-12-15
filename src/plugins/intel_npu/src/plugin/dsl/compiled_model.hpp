// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "dsl/dsl_model.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icompiled_model.hpp"

namespace intel_npu::dsl {

// A package loaded on the device: the model (device, kernels, weights) that its infer requests share. Each request has a session of its own on it.
class CompiledModel final : public ov::ICompiledModel {
public:
    CompiledModel(const std::shared_ptr<const ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const ov::AnyMap& properties);

    void export_model(std::ostream&) const override {
        OPENVINO_THROW_NOT_IMPLEMENTED("DSL: export_model");
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {
        OPENVINO_THROW_NOT_IMPLEMENTED("DSL: set_property on a compiled model");
    }
    ov::Any get_property(const std::string& name) const override;

    std::shared_ptr<DslModel> dslModel() const {
        return m_dslModel;
    }

protected:
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

private:
    std::shared_ptr<const ov::Model> m_model;
    std::shared_ptr<DslModel> m_dslModel;
};

}  // namespace intel_npu::dsl
