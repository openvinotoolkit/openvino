// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "gguf.hpp"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace ov {
class Node;
class Model;
}  // namespace ov

namespace ov::frontend::gguf {

void normalize_u2_zero_points(const std::shared_ptr<ov::Model>& model);

std::shared_ptr<ov::Node> make_weight_node(const GgufWeight& source);

}  // namespace ov::frontend::gguf
