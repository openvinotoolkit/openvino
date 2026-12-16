// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "openvino/core/model.hpp"
#include "openvino/runtime/exec_model_info.hpp"

namespace ov {
namespace test {

// The weight inputs (ports first..last) of every node of `layer_type` come straight from Const nodes, without a Reorder.
inline void check_weights_from_const(const std::shared_ptr<const ov::Model>& exec_model,
                                     const std::string& layer_type,
                                     size_t first,
                                     size_t last) {
    for (const auto& n : exec_model->get_ordered_ops()) {
        if (n->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>() != layer_type)
            continue;
        for (size_t i = first; i <= last; i++) {
            auto parent = n->get_input_node_shared_ptr(i);
            ASSERT_EQ(parent->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>(), "Const")
                << layer_type << " weight input " << i << " is fed by " << parent->get_friendly_name();
        }
    }
}

}  // namespace test
}  // namespace ov
