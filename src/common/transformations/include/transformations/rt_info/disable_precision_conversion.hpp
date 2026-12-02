// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <set>
#include <vector>

#include "openvino/core/attribute_adapter.hpp"
#include "openvino/core/deprecated.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/runtime_attribute.hpp"
#include "transformations_visibility.hpp"

namespace ov {

TRANSFORMATIONS_API void postpone_fp16_compression(RTMap& rt_info);

TRANSFORMATIONS_API bool is_fp16_compression_postponed(const RTMap& rt_info);

TRANSFORMATIONS_API void do_not_postpone_fp16_compression(RTMap& rt_info);

/**
 * @ingroup ov_runtime_attr_api
 * @brief DisableFP16Compression class represents runtime info attribute that marks operation
 * as prohibited to convert to lower precision (e.g. to FP16) and they should be inferred precisely in the original
 * precision.
 * @deprecated Use disable_conversion(node, element::f16) and is_conversion_disabled(node, element::f16) instead.
 */
class TRANSFORMATIONS_API OPENVINO_DEPRECATED("Use disable_conversion(node, element::f16) instead")
    DisableFP16Compression : public RuntimeAttribute {
public:
    OPENVINO_RTTI("precise", "0", RuntimeAttribute);

    DisableFP16Compression() = default;

    bool visit_attributes(AttributeVisitor& visitor) override {
        return true;
    }

    bool is_copyable() const override {
        return false;
    }
};

/**
 * @brief Disable precision conversion from any type (dynamic) to the specified type on a @ref Node.
 *
 * @param node  Node to apply the attribute to.
 * @param to    Target element type to disable conversion to.
 */
TRANSFORMATIONS_API void disable_conversion(const std::shared_ptr<Node>& node, const element::Type& to);

/**
 * @brief Disable precision conversion from one type to another on a @ref Node.
 *
 * The (f32, f16) form keeps the node in f32 for ConvertPrecision and AlignMixedFP32FP16Types, like the
 * disable_conversion(node, f16) form, but it is node-local: MarkSugraphsToKeepInMixedPrecision neither reads nor
 * propagates it.
 *
 * @param node  Node to apply the attribute to.
 * @param from  Source element type.
 * @param to    Target element type.
 */
TRANSFORMATIONS_API void disable_conversion(const std::shared_ptr<Node>& node,
                                            const element::Type& from,
                                            const element::Type& to);

/**
 * @brief Disable precision conversion for all combinations of the specified source and target types on a @ref Node.
 *
 * @param node        Node to apply the attribute to.
 * @param from_types  Source element types.
 * @param to_types    Target element types.
 */
TRANSFORMATIONS_API void disable_conversion(const std::shared_ptr<Node>& node,
                                            const element::TypeVector& from_types,
                                            const element::TypeVector& to_types);

/**
 * @brief Enable precision conversion from any type (dynamic) to the specified type on a @ref Node.
 *
 * @param node  Node to remove the attribute from.
 * @param to    Target element type to enable conversion to.
 */
TRANSFORMATIONS_API void enable_conversion(const std::shared_ptr<Node>& node, const element::Type& to);

/**
 * @brief Enable precision conversion from one type to another on a @ref Node.
 *
 * @param node  Node to remove the attribute from.
 * @param from  Source element type.
 * @param to    Target element type.
 */
TRANSFORMATIONS_API void enable_conversion(const std::shared_ptr<Node>& node,
                                           const element::Type& from,
                                           const element::Type& to);

/**
 * @brief Enable precision conversion for all combinations of the specified source and target types on a @ref Node.
 *
 * @param node        Node to remove the attribute from.
 * @param from_types  Source element types.
 * @param to_types    Target element types.
 */
TRANSFORMATIONS_API void enable_conversion(const std::shared_ptr<Node>& node,
                                           const element::TypeVector& from_types,
                                           const element::TypeVector& to_types);

/**
 * @brief Disable the conversion from one type to another on nodes, e.g. on the nodes that replace a node, when it is
 * disabled with that explicit (from, to) entry on one of the source nodes (copy_runtime_info does not copy it). The
 * other entries, the disable_conversion(node, to) form included, are not copied.
 *
 * @param from       Nodes to check.
 * @param to         Nodes to apply the attribute to.
 * @param from_type  Source element type of the entry.
 * @param to_type    Target element type of the entry.
 */
TRANSFORMATIONS_API void copy_disabled_conversion(const NodeVector& from,
                                                  const NodeVector& to,
                                                  const element::Type& from_type,
                                                  const element::Type& to_type);

/**
 * @brief Check if precision conversion from any type (dynamic) to the specified type is disabled on a @ref Node.
 *
 * @param node  Node to check.
 * @param to    Target element type to check.
 * @return true if conversion to the given type is disabled, false otherwise.
 */
TRANSFORMATIONS_API bool is_conversion_disabled(const std::shared_ptr<const Node>& node, const element::Type& to);

/**
 * @brief Check if precision conversion from one type to another is disabled on a @ref Node.
 *
 * @param node  Node to check.
 * @param from  Source element type.
 * @param to    Target element type.
 * @return true if conversion from the given source to the given target type is disabled, false otherwise.
 */
TRANSFORMATIONS_API bool is_conversion_disabled(const std::shared_ptr<const Node>& node,
                                                const element::Type& from,
                                                const element::Type& to);

using DisabledPrecisionMap = std::map<ov::element::Type, std::set<ov::element::Type>>;

class TRANSFORMATIONS_API DisablePrecisionConversion : public RuntimeAttribute {
public:
    OPENVINO_RTTI("DisablePrecisionConversion", "0", RuntimeAttribute);

    DisablePrecisionConversion() = default;

    explicit DisablePrecisionConversion(const element::Type& from, const element::Type& to) {
        m_disabled_precisions[from].insert(to);
    }

    bool is_copyable() const override {
        return false;
    }

    bool visit_attributes(AttributeVisitor& visitor) override;

    DisabledPrecisionMap m_disabled_precisions = {};
};

template <>
class TRANSFORMATIONS_API AttributeAdapter<DisabledPrecisionMap> : public ValueAccessor<std::string> {
public:
    OPENVINO_RTTI("AttributeAdapter<DisabledPrecisionMap>");

    explicit AttributeAdapter(DisabledPrecisionMap& value) : m_ref(value), m_serialized() {}

    const std::string& get() override;
    void set(const std::string& value) override;

private:
    DisabledPrecisionMap& m_ref;
    std::string m_serialized;
};

}  // namespace ov