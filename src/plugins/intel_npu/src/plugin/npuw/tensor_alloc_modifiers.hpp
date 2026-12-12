// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>

#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/iplugin.hpp"

namespace ov {
namespace npuw {
class CompiledModel;
namespace weights {

class TensorAllocModifier {
public:
    using InputTypes = std::set<ov::element::Type>;

    void gather_params(ov::AnyMap params, const std::string& device);
    ov::AnyMap get_allocation_modifiers(const std::string& device) const;
    ov::AnyMap get_allowable_import_modifiers(const ov::element::Type& type, const std::string& device) const;

private:
    friend struct TensorAllocModifiers;

    void add_input_type(const ov::element::Type& type);
    bool accepts_input_type(const ov::element::Type& type) const;
    const InputTypes& input_types() const;

    InputTypes m_input_types;
    std::optional<ov::AnyMap> m_params;
};

struct TensorAllocModifiers {
    std::unordered_map<int64_t, TensorAllocModifier> by_uid;

    void collect_weights_read_requirements(const CompiledModel& compiled_model);
};

}  // namespace weights
}  // namespace npuw
}  // namespace ov