// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyopenvino/experimental/experimental.hpp"

#include <pybind11/stl.h>

#include "openvino/core/bound_evaluation_util.hpp"
#include "openvino/core/descriptor_tensor.hpp"
#include "openvino/core/validation_util.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace py = pybind11;

template <typename... Args>
using overload_cast_ = pybind11::detail::overload_cast_impl<Args...>;

void regmodule_experimental(py::module m) {
    py::module m_dev = m.def_submodule("experimental", "openvino.experimental submodule");

    m_dev.def("evaluate_as_partial_shape",
              &ov::util::evaluate_as_partial_shape,
              py::arg("output"),
              py::arg("partial_shape"),
              R"(
                    Evaluates lower and upper value estimations for the output tensor.
                    The estimation will be represented as a partial shape object,
                    using Dimension(min, max) for each element.

                    :param output: Node output pointing to the tensor for estimation.
                    :type output: openvino.Output
                    :param partial_shape: The resulting estimation will be stored in this PartialShape.
                    :type partial_shape: openvino.PartialShape
                    :return: True if estimation evaluation was successful, false otherwise.
                    :rtype: bool
                )");
    m_dev.def("evaluate_both_bounds",
              &ov::util::evaluate_both_bounds,
              py::arg("output"),
              R"(
                    Evaluates lower and upper value estimations of the output tensor.
                    It traverses the graph upwards to deduce the estimation.

                    :param output: Node output pointing to the tensor for estimation.
                    :type output: openvino.Output
                    :return: Tensors representing the lower and upper bound value estimations.
                    :rtype: tuple[openvino.Tensor, openvino.Tensor]
                )");
    m_dev.def("set_element_type",
              &ov::descriptor::set_element_type,
              py::arg("tensor"),
              py::arg("element_type"),
              R"(
                    Sets element type for a tensor descriptor in the OV model graph.

                    :param tensor: The tensor descriptor whose element type is to be set.
                    :type tensor: openvino.Tensor
                    :param element_type: A new element type of the tensor descriptor.
                    :type element_type: openvino.Type
                )");
    m_dev.def("set_tensor_type",
              &ov::descriptor::set_tensor_type,
              py::arg("tensor"),
              py::arg("element_type"),
              py::arg("partial_shape"),
              R"(
                    Changes element type and partial shape of a tensor descriptor in the OV model graph.

                    :param tensor: The tensor descriptor whose element type is to be set.
                    :type tensor: openvino.Tensor
                    :param element_type: A new element type of the tensor descriptor.
                    :type element_type: openvino.Type
                    :param partial_shape: A new partial shape of the tensor descriptor.
                    :type partial_shape: openvino.PartialShape
                )");

    using NodePtr = std::shared_ptr<ov::Node>;
    using ov::element::Type;
    using ov::element::TypeVector;

    m_dev.def("disable_conversion",
              overload_cast_<const NodePtr&, const Type&>()(&ov::disable_conversion),
              py::arg("node").none(false),
              py::arg("to_type"),
              R"(
                Keeps a node in its original precision: marks it so that it is not converted
                to `to_type` (from any type), e.g. by the f16 compression a GPU applies under
                the f16 inference precision hint.

                Python equivalent of the C++ `ov::disable_conversion(node, to)`.

                :param node: The node to mark.
                :type node: openvino.Node
                :param to_type: The element type the node must not be converted to, e.g. `Type.f16`.
                :type to_type: openvino.Type
            )");

    m_dev.def("disable_conversion",
              overload_cast_<const NodePtr&, const Type&, const Type&>()(&ov::disable_conversion),
              py::arg("node").none(false),
              py::arg("from_type"),
              py::arg("to_type"),
              R"(
                Marks a node so that it is not converted from `from_type` to `to_type`.

                :param node: The node to mark.
                :type node: openvino.Node
                :param from_type: The source element type.
                :type from_type: openvino.Type
                :param to_type: The target element type.
                :type to_type: openvino.Type
            )");

    m_dev.def("disable_conversion",
              overload_cast_<const NodePtr&, const TypeVector&, const TypeVector&>()(&ov::disable_conversion),
              py::arg("node").none(false),
              py::arg("from_types"),
              py::arg("to_types"),
              R"(
                Marks a node so that it is not converted from any of `from_types` to any of `to_types`.

                :param node: The node to mark.
                :type node: openvino.Node
                :param from_types: The source element types.
                :type from_types: list[openvino.Type]
                :param to_types: The target element types.
                :type to_types: list[openvino.Type]
            )");

    m_dev.def("enable_conversion",
              overload_cast_<const NodePtr&, const Type&>()(&ov::enable_conversion),
              py::arg("node").none(false),
              py::arg("to_type"),
              R"(
                Removes a mark set by `disable_conversion(node, to_type)`.

                :param node: The node to unmark.
                :type node: openvino.Node
                :param to_type: The target element type.
                :type to_type: openvino.Type
            )");

    m_dev.def("enable_conversion",
              overload_cast_<const NodePtr&, const Type&, const Type&>()(&ov::enable_conversion),
              py::arg("node").none(false),
              py::arg("from_type"),
              py::arg("to_type"),
              R"(
                Removes a mark set by `disable_conversion(node, from_type, to_type)`.

                :param node: The node to unmark.
                :type node: openvino.Node
                :param from_type: The source element type.
                :type from_type: openvino.Type
                :param to_type: The target element type.
                :type to_type: openvino.Type
            )");

    m_dev.def("enable_conversion",
              overload_cast_<const NodePtr&, const TypeVector&, const TypeVector&>()(&ov::enable_conversion),
              py::arg("node").none(false),
              py::arg("from_types"),
              py::arg("to_types"),
              R"(
                Removes the marks set by `disable_conversion(node, from_types, to_types)`.

                :param node: The node to unmark.
                :type node: openvino.Node
                :param from_types: The source element types.
                :type from_types: list[openvino.Type]
                :param to_types: The target element types.
                :type to_types: list[openvino.Type]
            )");

    m_dev.def(
        "is_conversion_disabled",
        [](const NodePtr& node, const Type& to_type) {
            return ov::is_conversion_disabled(node, to_type);
        },
        py::arg("node").none(false),
        py::arg("to_type"),
        R"(
                Checks whether converting the node to `to_type` is disabled.

                :param node: The node to check.
                :type node: openvino.Node
                :param to_type: The target element type.
                :type to_type: openvino.Type
                :return: True if the conversion is disabled.
                :rtype: bool
            )");

    m_dev.def(
        "is_conversion_disabled",
        [](const NodePtr& node, const Type& from_type, const Type& to_type) {
            return ov::is_conversion_disabled(node, from_type, to_type);
        },
        py::arg("node").none(false),
        py::arg("from_type"),
        py::arg("to_type"),
        R"(
                Checks whether converting the node from `from_type` to `to_type` is disabled.

                :param node: The node to check.
                :type node: openvino.Node
                :param from_type: The source element type.
                :type from_type: openvino.Type
                :param to_type: The target element type.
                :type to_type: openvino.Type
                :return: True if the conversion is disabled.
                :rtype: bool
            )");
}
