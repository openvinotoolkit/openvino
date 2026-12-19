// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "megakernel/package/package.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/iplugin.hpp"

namespace intel_npu::megakernel {

// Selects the megakernel path: a model package directory (decode and prefill kernels, weights, model.json), run on the
// plugin's own device instead of NPUW and the NPU compiler.
constexpr const char* package_key = "MEGAKERNEL_PACKAGE";

// A package loaded on the device: the kernels and weights that its infer requests share. Each request has a session of
// its own on it.
class CompiledModel final : public ov::ICompiledModel {
public:
    CompiledModel(const std::shared_ptr<const ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const ov::AnyMap& properties);

    void export_model(std::ostream&) const override {
        OPENVINO_THROW_NOT_IMPLEMENTED("Megakernel: export_model");
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {
        OPENVINO_THROW_NOT_IMPLEMENTED("Megakernel: set_property on a compiled model");
    }
    ov::Any get_property(const std::string& name) const override;

    std::shared_ptr<Package> package() const {
        return m_package;
    }
    // The vocabulary the model's logits port states (the package's may be padded beyond it); 0: the port does not say.
    std::size_t modelVocab() const {
        return m_modelVocab;
    }

protected:
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

private:
    std::shared_ptr<const ov::Model> m_model;
    std::shared_ptr<Package> m_package;
    std::size_t m_modelVocab = 0;
};

}  // namespace intel_npu::megakernel
