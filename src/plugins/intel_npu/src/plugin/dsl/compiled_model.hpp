// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "dsl/package.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icompiled_model.hpp"

namespace intel_npu::dsl {

// Selects the DSL path: a model package directory of the npu_dsl compiler, run on the plugin's own device instead of NPUW
// and the NPU compiler.
constexpr const char* package_key = "DSL_PACKAGE";

// A package loaded on the device: the kernels and weights that its infer requests share. Each request has a session of
// its own on it.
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

    std::shared_ptr<Package> package() const {
        return m_package;
    }

protected:
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

private:
    std::shared_ptr<const ov::Model> m_model;
    std::shared_ptr<Package> m_package;
};

}  // namespace intel_npu::dsl
