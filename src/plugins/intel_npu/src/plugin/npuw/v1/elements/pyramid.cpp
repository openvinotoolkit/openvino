// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyramid.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/runtime/make_tensor.hpp"

namespace {

ov::Shape min_shape(const ov::PartialShape& shape) {
    ov::Shape result;
    if (shape.rank().is_static()) {
        for (const auto& dim : shape) {
            result.push_back(static_cast<std::size_t>(dim.get_min_length()));
        }
    }
    return result;
}

void check_axis(const ov::PartialShape& shape, const ov::npuw::pyramid::Axis& axis) {
    OPENVINO_ASSERT(shape.rank().is_static() && axis.dim < static_cast<std::size_t>(shape.rank().get_length()),
                    "Pyramid axis ",
                    axis.dim,
                    " is out of range of input ",
                    axis.input,
                    " with shape ",
                    shape);
}

std::int64_t axis_length(const ov::npuw::pyramid::Axis& axis, std::size_t size) {
    const auto length = static_cast<std::int64_t>(size) + axis.offset;
    OPENVINO_ASSERT(length >= 0,
                    "Pyramid level size ",
                    size,
                    " makes axis ",
                    axis.dim,
                    " of input ",
                    axis.input,
                    " negative with offset ",
                    axis.offset);
    return length;
}

}  // namespace

namespace ov::npuw::pyramid {

std::vector<std::size_t> uniform_sizes(std::size_t step, std::size_t maximum) {
    OPENVINO_ASSERT(step > 0 && maximum > 0, "Pyramid step and maximum must be positive");
    std::vector<std::size_t> sizes;
    for (std::size_t size = std::min(step, maximum);; size = std::min(size + step, maximum)) {
        sizes.push_back(size);
        if (size == maximum) {
            break;
        }
    }
    return sizes;
}

void reshape_to_level(const std::shared_ptr<ov::Model>& model, const std::vector<Axis>& axes, std::size_t size) {
    OPENVINO_ASSERT(model, "Pyramid requires a model");
    std::map<std::size_t, ov::PartialShape> shapes;
    for (const auto& axis : axes) {
        OPENVINO_ASSERT(axis.input < model->inputs().size(), "Pyramid input ", axis.input, " is out of range");
        auto& shape = shapes.emplace(axis.input, model->input(axis.input).get_partial_shape()).first->second;
        check_axis(shape, axis);
        shape[axis.dim] = axis_length(axis, size);
    }
    model->reshape(shapes);
}

ov::SoPtr<ov::ITensor> default_input(const InputContext& ctx) {
    OPENVINO_ASSERT(ctx.tensor && ctx.buffer, "Pyramid input ", ctx.index, " has no tensor or level buffer");
    const auto& src = ctx.tensor->get_shape();
    const auto& dst = ctx.buffer->get_shape();
    if (src == dst) {
        return ctx.tensor;
    }

    OPENVINO_ASSERT(src.size() == dst.size(),
                    "Pyramid input ",
                    ctx.index,
                    " shape ",
                    src,
                    " doesn't match the level shape ",
                    dst);
    ov::Shape region(src.size());
    for (std::size_t dim = 0; dim < src.size(); ++dim) {
        const bool is_axis = std::find(ctx.axes.begin(), ctx.axes.end(), dim) != ctx.axes.end();
        OPENVINO_ASSERT(src[dim] <= dst[dim] || is_axis,
                        "Pyramid input ",
                        ctx.index,
                        " shape ",
                        src,
                        " doesn't fit the level shape ",
                        dst);
        region[dim] = std::min(src[dim], dst[dim]);
    }

    const auto type = ctx.tensor->get_element_type();
    OPENVINO_ASSERT(type.bitwidth() >= 8,
                    "Pyramid can't pad the packed ",
                    type,
                    " input ",
                    ctx.index,
                    ", provide a prepare_input callback");
    if (type == ov::element::string) {
        std::fill_n(ctx.buffer->data<std::string>(), ctx.buffer->get_size(), std::string{});
    } else {
        std::memset(ctx.buffer->data(), 0, ctx.buffer->get_byte_size());
    }
    if (ov::shape_size(region) != 0) {
        const ov::Coordinate origin(region.size(), 0);
        const auto view = [&](const ov::SoPtr<ov::ITensor>& tensor) {
            return tensor->get_shape() == region ? tensor._ptr
                                                 : ov::make_tensor(tensor._ptr, origin, ov::Coordinate(region));
        };
        view(ctx.tensor)->copy_to(view(ctx.buffer));
    }
    return ctx.buffer;
}

ov::SoPtr<ov::ITensor> default_output(const OutputContext& ctx) {
    OPENVINO_ASSERT(ctx.tensor, "Pyramid output ", ctx.index, " has no level tensor");
    OPENVINO_ASSERT(ctx.expected.is_static(),
                    "Pyramid can't derive the shape ",
                    ctx.expected,
                    " of output ",
                    ctx.index,
                    ", provide a prepare_output callback");
    const auto expected = ctx.expected.to_shape();
    const auto& actual = ctx.tensor->get_shape();
    if (expected == actual) {
        return ctx.tensor;
    }

    OPENVINO_ASSERT(expected.size() == actual.size(),
                    "Pyramid output ",
                    ctx.index,
                    " shape ",
                    expected,
                    " doesn't match the level shape ",
                    actual);
    for (std::size_t dim = 0; dim < expected.size(); ++dim) {
        OPENVINO_ASSERT(expected[dim] <= actual[dim],
                        "Pyramid output ",
                        ctx.index,
                        " shape ",
                        expected,
                        " exceeds the level shape ",
                        actual);
    }
    OPENVINO_ASSERT(ctx.tensor->get_element_type().bitwidth() >= 8,
                    "Pyramid can't crop the packed ",
                    ctx.tensor->get_element_type(),
                    " output ",
                    ctx.index,
                    ", provide a prepare_output callback");
    return {ov::make_tensor(ctx.tensor._ptr, ov::Coordinate(expected.size(), 0), ov::Coordinate(expected)),
            ctx.tensor._so};
}

CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             std::vector<Axis> axes,
                             std::vector<std::size_t> sizes,
                             const Compile& compile,
                             Callbacks callbacks)
    // Copied, not moved: make_dynamic_model reads it and argument order is unspecified.
    : CompiledModel(make_dynamic_model(model, axes),
                    model,
                    plugin,
                    axes,
                    std::move(sizes),
                    compile,
                    std::move(callbacks)) {}

CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& dynamic_model,
                             const std::shared_ptr<ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             std::vector<Axis> axes,
                             std::vector<std::size_t> sizes,
                             const Compile& compile,
                             Callbacks callbacks)
    : ov::ICompiledModel(dynamic_model, plugin),
      m_model(dynamic_model),
      m_axes(std::move(axes)),
      m_sizes(std::move(sizes)),
      m_callbacks(std::move(callbacks)) {
    OPENVINO_ASSERT(compile, "Pyramid requires a compile callback");
    OPENVINO_ASSERT(!m_sizes.empty(), "Pyramid requires at least one level size");
    OPENVINO_ASSERT(std::adjacent_find(m_sizes.begin(), m_sizes.end(), std::greater_equal<std::size_t>()) ==
                        m_sizes.end(),
                    "Pyramid level sizes must be strictly ascending");
    for (const auto& axis : m_axes) {
        axis_length(axis, m_sizes.front());
    }
    build_levels(model, compile);
    analyze_outputs();
}

std::shared_ptr<ov::Model> CompiledModel::make_dynamic_model(const std::shared_ptr<ov::Model>& model,
                                                             const std::vector<Axis>& axes) {
    OPENVINO_ASSERT(model, "Pyramid requires a model");
    OPENVINO_ASSERT(!axes.empty(), "Pyramid requires at least one axis");
    OPENVINO_ASSERT(model->get_variables().empty(), "Pyramid doesn't support stateful models");

    auto dynamic_model = model->clone();
    std::map<std::size_t, ov::PartialShape> shapes;
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const auto& axis = axes[i];
        OPENVINO_ASSERT(axis.input < dynamic_model->inputs().size(), "Pyramid input ", axis.input, " is out of range");
        for (std::size_t j = 0; j < i; ++j) {
            OPENVINO_ASSERT(axes[j].input != axis.input || axes[j].dim != axis.dim,
                            "Duplicate pyramid axis ",
                            axis.dim,
                            " of input ",
                            axis.input);
        }
        auto& shape = shapes.emplace(axis.input, dynamic_model->input(axis.input).get_partial_shape()).first->second;
        check_axis(shape, axis);
        shape[axis.dim] = ov::Dimension::dynamic();
    }
    dynamic_model->reshape(shapes);
    return dynamic_model;
}

void CompiledModel::build_levels(const std::shared_ptr<ov::Model>& model, const Compile& compile) {
    const auto& public_inputs = inputs();
    const auto& public_outputs = outputs();
    for (std::size_t index = 0; index < m_sizes.size(); ++index) {
        const auto size = m_sizes[index];
        std::shared_ptr<ov::Model> level;
        if (m_callbacks.make_level) {
            level = m_callbacks.make_level(model->clone(), size);
        } else {
            level = model->clone();
            reshape_to_level(level, m_axes, size);
        }
        OPENVINO_ASSERT(level, "Pyramid level ", size, " model is empty");
        OPENVINO_ASSERT(level->get_variables().empty(), "Pyramid doesn't support stateful models");

        const auto check_ports = [&](const auto& level_inputs, const auto& level_outputs) {
            OPENVINO_ASSERT(level_inputs.size() == public_inputs.size() &&
                                level_outputs.size() == public_outputs.size(),
                            "Pyramid level ",
                            size,
                            " changed the number of ports");
            for (std::size_t i = 0; i < level_inputs.size(); ++i) {
                OPENVINO_ASSERT(level_inputs[i].get_element_type() == public_inputs[i].get_element_type(),
                                "Pyramid level ",
                                size,
                                " changed the element type of input ",
                                i);
            }
            for (std::size_t i = 0; i < level_outputs.size(); ++i) {
                OPENVINO_ASSERT(level_outputs[i].get_element_type() == public_outputs[i].get_element_type(),
                                "Pyramid level ",
                                size,
                                " changed the element type of output ",
                                i);
            }
            for (const auto& axis : m_axes) {
                const auto& shape = level_inputs[axis.input].get_partial_shape();
                check_axis(shape, axis);
                OPENVINO_ASSERT(shape[axis.dim] == ov::Dimension(axis_length(axis, size)),
                                "Pyramid level ",
                                size,
                                " has input ",
                                axis.input,
                                " shape ",
                                shape,
                                ", expected ",
                                axis_length(axis, size),
                                " at axis ",
                                axis.dim);
            }
        };
        check_ports(level->inputs(), level->outputs());

        auto compiled = compile(level, index);
        OPENVINO_ASSERT(compiled, "Pyramid level ", size, " failed to compile");
        check_ports(compiled->inputs(), compiled->outputs());
        m_levels.push_back(std::move(compiled));
    }
}

void CompiledModel::analyze_outputs() {
    for (std::size_t index = 0; index < outputs().size(); ++index) {
        const auto& shape = outputs()[index].get_partial_shape();
        auto& dims = m_output_dims.emplace_back();
        if (shape.rank().is_dynamic()) {
            continue;
        }
        for (std::size_t dim = 0; dim < static_cast<std::size_t>(shape.rank().get_length()); ++dim) {
            if (shape[dim].is_static()) {
                dims.push_back({OutputDim::Kind::Fixed, shape[dim].get_length()});
                continue;
            }
            std::optional<std::int64_t> offset;
            OutputDim result{OutputDim::Kind::Scaled, 0};
            for (std::size_t level = 0; level < m_levels.size(); ++level) {
                const auto& level_shape = m_levels[level]->outputs()[index].get_partial_shape();
                OPENVINO_ASSERT(level_shape.rank().is_dynamic() || level_shape.rank() == shape.rank(),
                                "Pyramid level ",
                                m_sizes[level],
                                " changed the rank of output ",
                                index);
                if (level_shape.rank().is_dynamic() || level_shape[dim].is_dynamic()) {
                    result.kind = OutputDim::Kind::Passthrough;
                    break;
                }
                const auto level_offset = level_shape[dim].get_length() - static_cast<std::int64_t>(m_sizes[level]);
                if (offset && *offset != level_offset) {
                    result.kind = OutputDim::Kind::Unknown;
                }
                offset = level_offset;
            }
            if (result.kind == OutputDim::Kind::Scaled) {
                result.value = *offset;
            }
            dims.push_back(result);
        }
    }
}

std::vector<std::size_t> CompiledModel::input_axes(std::size_t input) const {
    std::vector<std::size_t> dims;
    for (const auto& axis : m_axes) {
        if (axis.input == input) {
            dims.push_back(axis.dim);
        }
    }
    return dims;
}

ov::PartialShape CompiledModel::expected_output_shape(std::size_t index,
                                                      std::size_t requested,
                                                      const ov::Shape& level_shape) const {
    const auto& dims = m_output_dims.at(index);
    if (dims.empty()) {
        return level_shape;
    }
    OPENVINO_ASSERT(dims.size() == level_shape.size(),
                    "Pyramid output ",
                    index,
                    " level shape ",
                    level_shape,
                    " has an unexpected rank");
    std::vector<ov::Dimension> shape;
    for (std::size_t dim = 0; dim < dims.size(); ++dim) {
        switch (dims[dim].kind) {
        case OutputDim::Kind::Fixed:
            shape.emplace_back(dims[dim].value);
            break;
        case OutputDim::Kind::Scaled:
            shape.emplace_back(std::max<std::int64_t>(static_cast<std::int64_t>(requested) + dims[dim].value, 0));
            break;
        case OutputDim::Kind::Passthrough:
            shape.emplace_back(static_cast<std::int64_t>(level_shape[dim]));
            break;
        case OutputDim::Kind::Unknown:
            shape.emplace_back(ov::Dimension::dynamic());
            break;
        }
    }
    return ov::PartialShape(shape);
}

const std::vector<Axis>& CompiledModel::axes() const {
    return m_axes;
}

const std::vector<std::size_t>& CompiledModel::sizes() const {
    return m_sizes;
}

const ov::SoPtr<ov::ICompiledModel>& CompiledModel::level(std::size_t index) const {
    return m_levels.at(index);
}

std::size_t CompiledModel::requested_size(const std::vector<ov::SoPtr<ov::ITensor>>& inputs) const {
    OPENVINO_ASSERT(inputs.size() == this->inputs().size(), "Pyramid got ", inputs.size(), " input tensors");
    if (m_callbacks.requested_size) {
        return m_callbacks.requested_size(inputs);
    }
    std::size_t requested = 0;
    for (const auto& axis : m_axes) {
        const auto& shape = inputs[axis.input]->get_shape();
        OPENVINO_ASSERT(axis.dim < shape.size(),
                        "Pyramid input ",
                        axis.input,
                        " shape ",
                        shape,
                        " has no axis ",
                        axis.dim);
        const auto length = static_cast<std::int64_t>(shape[axis.dim]);
        OPENVINO_ASSERT(length >= axis.offset,
                        "Pyramid input ",
                        axis.input,
                        " shape ",
                        shape,
                        " is shorter than the axis offset ",
                        axis.offset);
        requested = std::max(requested, static_cast<std::size_t>(length - axis.offset));
    }
    return requested;
}

std::size_t CompiledModel::select_level(std::size_t requested) const {
    std::size_t index = 0;
    if (m_callbacks.select_level) {
        index = m_callbacks.select_level(requested, m_sizes);
        OPENVINO_ASSERT(index < m_sizes.size(), "Pyramid selected level ", index, " is out of range");
    } else {
        index = static_cast<std::size_t>(
            std::distance(m_sizes.begin(), std::lower_bound(m_sizes.begin(), m_sizes.end(), requested)));
        OPENVINO_ASSERT(index < m_sizes.size(),
                        "Pyramid requested size ",
                        requested,
                        " exceeds the largest level ",
                        m_sizes.back());
    }
    OPENVINO_ASSERT(requested <= m_sizes[index],
                    "Pyramid level ",
                    m_sizes[index],
                    " is smaller than the requested size ",
                    requested);
    return index;
}

void CompiledModel::export_model(std::ostream&) const {
    OPENVINO_THROW("Pyramid compiled model export is not supported");
}

std::shared_ptr<const ov::Model> CompiledModel::get_runtime_model() const {
    return m_model;
}

void CompiledModel::set_property(const ov::AnyMap& properties) {
    for (const auto& level : m_levels) {
        level->set_property(properties);
    }
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    return m_levels.back()->get_property(name);
}

void CompiledModel::release_memory() {
    for (const auto& level : m_levels) {
        level->release_memory();
    }
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    return std::make_shared<InferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}

InferRequest::InferRequest(std::shared_ptr<const CompiledModel> compiled_model)
    : ov::ISyncInferRequest(compiled_model),
      m_compiled_model(std::move(compiled_model)),
      m_levels(m_compiled_model->m_levels.size()) {
    for (const auto& port : get_inputs()) {
        const auto shape = min_shape(port.get_partial_shape());
        ov::ISyncInferRequest::set_tensor(port, ov::make_tensor(port.get_element_type(), shape));
    }
    for (const auto& port : get_outputs()) {
        m_own_outputs.emplace_back(ov::make_tensor(port.get_element_type(), min_shape(port.get_partial_shape())));
    }
}

InferRequest::Level& InferRequest::level(std::size_t index) {
    auto& level = m_levels.at(index);
    if (!level.request) {
        const auto& compiled = m_compiled_model->level(index);
        level.request = compiled->create_infer_request();
        OPENVINO_ASSERT(level.request,
                        "Pyramid level ",
                        m_compiled_model->sizes()[index],
                        " returned an empty request");
        for (const auto& port : compiled->inputs()) {
            level.buffers.push_back(level.request->get_tensor(port));
        }
    }
    return level;
}

void InferRequest::infer() {
    const auto& public_inputs = get_inputs();
    const auto& public_outputs = get_outputs();

    std::vector<ov::SoPtr<ov::ITensor>> inputs;
    for (std::size_t index = 0; index < public_inputs.size(); ++index) {
        const auto& port = public_inputs[index];
        auto tensor = get_tensor(port);
        OPENVINO_ASSERT(tensor, "Pyramid input ", index, " has no tensor");
        OPENVINO_ASSERT(tensor->get_element_type() == port.get_element_type(),
                        "Pyramid input ",
                        index,
                        " has element type ",
                        tensor->get_element_type(),
                        ", expected ",
                        port.get_element_type());
        OPENVINO_ASSERT(port.get_partial_shape().compatible(tensor->get_shape()),
                        "Pyramid input ",
                        index,
                        " has shape ",
                        tensor->get_shape(),
                        ", expected ",
                        port.get_partial_shape());
        inputs.push_back(std::move(tensor));
    }

    const auto& callbacks = m_compiled_model->m_callbacks;
    const auto requested = m_compiled_model->requested_size(inputs);
    const auto selected = m_compiled_model->select_level(requested);
    const auto level_size = m_compiled_model->sizes()[selected];
    auto& level = this->level(selected);
    const auto& compiled = m_compiled_model->level(selected);

    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const auto& port = compiled->inputs()[index];
        const auto& level_shape = port.get_partial_shape();
        auto target = inputs[index]->get_shape();
        if (level_shape.rank().is_static()) {
            OPENVINO_ASSERT(static_cast<std::size_t>(level_shape.rank().get_length()) == target.size(),
                            "Pyramid input ",
                            index,
                            " shape ",
                            target,
                            " doesn't match the level shape ",
                            level_shape);
            for (std::size_t dim = 0; dim < target.size(); ++dim) {
                if (level_shape[dim].is_static()) {
                    target[dim] = static_cast<std::size_t>(level_shape[dim].get_length());
                }
            }
        }
        auto& buffer = level.buffers[index];
        if (!buffer || buffer->get_shape() != target) {
            buffer = ov::make_tensor(port.get_element_type(), target);
        }

        const InputContext ctx{index, selected, level_size, requested, m_compiled_model->input_axes(index),
                               inputs[index], buffer};
        auto tensor = callbacks.prepare_input ? callbacks.prepare_input(ctx) : default_input(ctx);
        OPENVINO_ASSERT(tensor && tensor->get_element_type() == port.get_element_type() &&
                            level_shape.compatible(tensor->get_shape()),
                        "Pyramid input ",
                        index,
                        " was prepared incompatible with the level shape ",
                        level_shape);
        level.request->set_tensor(port, tensor);
    }

    level.request->infer();
    m_selected = selected;

    for (std::size_t index = 0; index < public_outputs.size(); ++index) {
        const auto& port = public_outputs[index];
        auto tensor = level.request->get_tensor(compiled->outputs()[index]);
        OPENVINO_ASSERT(tensor, "Pyramid level ", level_size, " produced no output ", index);

        const OutputContext ctx{index,
                                selected,
                                level_size,
                                requested,
                                tensor,
                                m_compiled_model->expected_output_shape(index, requested, tensor->get_shape()),
                                inputs};
        auto result = callbacks.prepare_output ? callbacks.prepare_output(ctx) : default_output(ctx);
        OPENVINO_ASSERT(result && result->get_element_type() == port.get_element_type() &&
                            port.get_partial_shape().compatible(result->get_shape()),
                        "Pyramid output ",
                        index,
                        " was prepared incompatible with the shape ",
                        port.get_partial_shape());

        if (auto bound = ov::ISyncInferRequest::get_tensor(port)) {
            result->copy_to(bound._ptr);
            continue;
        }
        auto& own = m_own_outputs[index];
        if (own->get_shape() != result->get_shape()) {
            own = ov::make_tensor(port.get_element_type(), result->get_shape());
        }
        result->copy_to(own._ptr);
    }
}

ov::SoPtr<ov::ITensor> InferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    if (auto bound = ov::ISyncInferRequest::get_tensor(port)) {
        return bound;
    }
    auto found = find_port(port);
    OPENVINO_ASSERT(found.is_output(), "Cannot find pyramid tensor for port ", port);
    return m_own_outputs.at(found.idx);
}

void InferRequest::check_tensors() const {
    for (const auto& port : get_inputs()) {
        check_tensor(port, get_tensor(port));
    }
    for (const auto& port : get_outputs()) {
        if (auto bound = ov::ISyncInferRequest::get_tensor(port)) {
            check_tensor(port, bound);
        }
    }
}

std::vector<ov::SoPtr<ov::IVariableState>> InferRequest::query_state() const {
    return {};
}

std::vector<ov::ProfilingInfo> InferRequest::get_profiling_info() const {
    if (!m_selected) {
        return {};
    }
    return m_levels.at(*m_selected).request->get_profiling_info();
}

std::optional<std::size_t> InferRequest::selected_level() const {
    return m_selected;
}

}  // namespace ov::npuw::pyramid
