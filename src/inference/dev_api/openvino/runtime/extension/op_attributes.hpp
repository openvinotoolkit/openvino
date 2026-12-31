// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Canonical representation of operation attributes: reading them from an ov::Node.
 * @file openvino/runtime/extension/op_attributes.hpp
 */

#pragma once

#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/node.hpp"
#include "openvino/runtime/common.hpp"

namespace ov {

/**
 * @brief Reads the attributes that an operation exposes through ov::Node::visit_attributes().
 *
 * Canonical attribute types. This is the only list of attribute types that the runtime extension framework supports.
 * Every attribute is stored in the returned map with exactly one of these types:
 *   - bool
 *   - int64_t: every integer type
 *   - double: float and double
 *   - std::string: strings, enums and ov::element::Type (its type name, e.g. "f16")
 *   - std::vector<int64_t>: vectors of integers, ov::Shape, ov::Strides, ov::Coordinate, ov::AxisVector
 *   - std::vector<double>: vectors of float and double
 *   - std::vector<std::string>
 *
 * The same set is what the GPU plugin (attributes of a cldnn::external_op, model cache) stores.
 *
 * @param node Operation to read.
 * @return Attribute values by name.
 * @throws ov::Exception if the operation does not implement visit_attributes() or exposes an attribute that is not
 * representable with a canonical type (e.g. a sub-model, ov::PartialShape or constant data), or an integer that does
 * not fit int64_t.
 */
OPENVINO_RUNTIME_API ov::AnyMap read_attributes(const ov::Node& node);

}  // namespace ov
