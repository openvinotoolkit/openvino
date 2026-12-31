// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstddef>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "graph/include/variable.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/primitive.hpp"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/shape_predictor.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/ivariable_state.hpp"

namespace ov::intel_gpu {
class RemoteContextImpl;

struct VariableStateInfo {
    VariableStateInfo(const std::string& id,
                      const cldnn::layout& layout,
                      ov::element::Type_t user_specified_type = ov::element::dynamic)
        : m_id(id),
          m_layout(layout),
          m_user_specified_type(user_specified_type),
          transpose_required(false) {}

    std::string m_id;
    cldnn::layout m_layout;
    ov::element::Type m_user_specified_type;
    bool transpose_required;
    std::set<const cldnn::primitive*> m_primitives;
    std::vector<std::weak_ptr<cldnn::memory_state::releasable_variable>> m_release_variable_inst;
};

class VariableStateBase : public ov::IVariableState {
public:
    VariableStateBase(const std::string& id, std::shared_ptr<RemoteContextImpl> context) : ov::IVariableState(id), m_context(context) {}
    virtual cldnn::memory::ptr get_memory() const = 0;
    virtual const cldnn::layout& get_layout() const = 0;
    virtual void set_layout(const cldnn::layout& new_layout) = 0;
    virtual void set_memory(const cldnn::memory::ptr& new_mem, const cldnn::layout& actual_layout) = 0;
    virtual size_t get_actual_mem_size() const = 0;

    void set() { m_is_set = true; }
    bool is_set() const { return m_is_set; }

protected:
    bool m_is_set = false;
    std::shared_ptr<RemoteContextImpl> m_context;
};

class VariableState : public VariableStateBase {
public:
    VariableState(const VariableStateInfo& info, std::shared_ptr<RemoteContextImpl> context,
                  ShapePredictor::Ptr shape_predictor,
                  std::shared_ptr<cldnn::tensor_conversion> conversion = nullptr);
    ~VariableState() override;
    using Ptr = std::shared_ptr<VariableState>;

    void reset() override;
    void set_state(const ov::SoPtr<ov::ITensor>& state) override;
    ov::SoPtr<ov::ITensor> get_state() const override;

    cldnn::memory::ptr get_memory() const override;
    const cldnn::layout& get_layout() const override;

    void set_layout(const cldnn::layout& new_layout) override;
    void set_memory(const cldnn::memory::ptr& new_mem, const cldnn::layout& actual_layout) override;
    size_t get_actual_mem_size() const override {
        return actual_size;
    }

    const cldnn::layout& get_initial_layout() const {
        return m_initial_layout;
    }

    ov::element::Type get_user_specified_type() const;

protected:
    cldnn::layout m_layout;
    ov::element::Type m_user_specified_type;
    std::shared_ptr<cldnn::ShapePredictor> m_shape_predictor;
    std::vector<std::weak_ptr<cldnn::memory_state::releasable_variable>> m_prim_inst;
    cldnn::memory::ptr m_memory = nullptr;
    bool m_transpose_required = false;
    std::shared_ptr<cldnn::tensor_conversion> m_conversion;
    size_t actual_size = 0;

    const cldnn::layout m_initial_layout;

    // Retain staging memory until GPU conversion completes.
    // TODO: Review synchronization for concurrent state access across graph switches and external queues.
    mutable PendingConversion m_pending;

    void wait_for_gpu_conversion() const;
    void update_device_buffer();
};

using VariablesMap = std::unordered_map<std::string, std::shared_ptr<VariableStateBase>>;
using VariablesInfoMap = std::unordered_map<std::string, VariableStateInfo>;

}  // namespace ov::intel_gpu
