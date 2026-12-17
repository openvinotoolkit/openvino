// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/descriptor_tensor.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/topk_base.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/op/util/variable_extension.hpp"
#include "openvino/op/variadic_split.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::frontend::gguf {

namespace {

class VariableIdVisitor : public ov::AttributeVisitor {
public:
    explicit VariableIdVisitor(std::string id) : m_id(std::move(id)) {}

    using ov::AttributeVisitor::on_adapter;
    void on_adapter(const std::string&, ov::ValueAccessor<void>&) override {}
    void on_adapter(const std::string& name, ov::ValueAccessor<std::string>& adapter) override {
        if (name == "variable_id")
            adapter.set(m_id);
    }

private:
    std::string m_id;
};

}  // namespace

void namespace_model_variables(const std::shared_ptr<ov::Model>& model, const std::string& prefix, bool restore) {
    OPENVINO_ASSERT(!prefix.empty(), "[GGUF] empty MTP variable prefix");
    const auto variables = model->get_variables();
    ov::op::util::VariableVector renamed_variables;
    std::unordered_map<const ov::op::util::Variable*, size_t> replacements;
    for (const auto& variable : variables) {
        auto info = variable->get_info();
        if (restore) {
            OPENVINO_ASSERT(info.variable_id.rfind(prefix, 0) == 0,
                            "[GGUF] invalid MTP variable ID: ",
                            info.variable_id);
            info.variable_id = info.variable_id.substr(prefix.size());
        } else {
            info.variable_id = prefix + info.variable_id;
        }
        OPENVINO_ASSERT(replacements.emplace(variable.get(), renamed_variables.size()).second,
                        "[GGUF] duplicate MTP variable");
        renamed_variables.push_back(std::make_shared<ov::op::util::Variable>(info));
    }
    for (const auto& node : model->get_ordered_ops()) {
        const auto variable_op = std::dynamic_pointer_cast<ov::op::util::VariableExtension>(node);
        if (!variable_op)
            continue;
        const auto found = replacements.find(variable_op->get_variable().get());
        OPENVINO_ASSERT(found != replacements.end(), "[GGUF] MTP operation references an unregistered variable");
        const auto& renamed = renamed_variables[found->second];
        variable_op->set_variable(renamed);
        const auto& id = renamed->get_info().variable_id;
        if (variable_op->get_variable_id() != id) {
            // Older state operations keep the ID in an attribute rather than in the Variable.
            VariableIdVisitor visitor(id);
            node->visit_attributes(visitor);
        }
        OPENVINO_ASSERT(variable_op->get_variable_id() == id, "[GGUF] cannot rename MTP variable ID: ", id);
    }
    for (const auto& variable : variables)
        model->remove_variable(variable);
    model->add_variables(renamed_variables);
}

void namespace_model_boundaries(const std::shared_ptr<ov::Model>& model, const std::string& prefix, bool restore) {
    OPENVINO_ASSERT(!prefix.empty(), "[GGUF] empty MTP boundary prefix");
    const auto rename = [&](const std::string& name) {
        if (!restore)
            return prefix + name;
        OPENVINO_ASSERT(name.rfind(prefix, 0) == 0, "[GGUF] invalid MTP boundary name: ", name);
        return name.substr(prefix.size());
    };
    using Names = std::unordered_set<std::string>;
    const auto rename_names = [&](const Names& names) {
        Names renamed;
        for (const auto& name : names)
            renamed.insert(rename(name));
        return renamed;
    };
    std::unordered_set<const ov::descriptor::Tensor*> seen;
    std::vector<std::pair<ov::Output<ov::Node>, Names>> tensors;
    std::vector<std::pair<ov::Output<ov::Node>, Names>> results;
    const auto save_tensor = [&](const ov::Output<ov::Node>& output) {
        if (seen.insert(&output.get_tensor()).second)
            tensors.emplace_back(output, rename_names(output.get_names()));
    };
    for (const auto& parameter : model->get_parameters())
        save_tensor(parameter->output(0));
    for (const auto& result : model->get_results()) {
        save_tensor(result->input_value(0));
        auto output = result->output(0);
        results.emplace_back(output, rename_names(ov::descriptor::get_assigned_names(output.get_tensor())));
    }
    for (const auto& [output, names] : results)
        output.get_tensor().set_names(names);
    for (const auto& [output, names] : tensors)
        output.get_tensor().set_names(names);
    for (const auto& parameter : model->get_parameters())
        parameter->set_friendly_name(rename(parameter->get_friendly_name()));
    for (const auto& result : model->get_results())
        result->set_friendly_name(rename(result->get_friendly_name()));
}

bool has_nonnegative_indices(const ov::Output<ov::Node>& output) {
    auto current = output;
    while (true) {
        const auto node = current.get_node_shared_ptr();
        if (ov::is_type<ov::op::util::TopKBase>(node))
            return current.get_index() == 1;
        if (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
            const auto source_type = convert->get_input_element_type(0);
            const auto target_type = convert->get_output_element_type(0);
            if (source_type != target_type && !(source_type == ov::element::i32 && target_type == ov::element::i64))
                return false;
        } else if (!ov::is_type<ov::op::v1::Reshape>(node) && !ov::is_type<ov::op::v1::Transpose>(node) &&
                   !ov::is_type<ov::op::v0::Squeeze>(node) && !ov::is_type<ov::op::v0::Unsqueeze>(node) &&
                   !ov::is_type<ov::op::v8::Slice>(node)) {
            return false;
        }
        current = node->input_value(0);
    }
}

namespace {
constexpr char hadamard_marker[] = "gguf_hadamard_block";

Output<Node> hadamard_butterfly(Output<Node> input,
                                int64_t block,
                                const NodeContext* context = nullptr,
                                bool keep_fp32 = false) {
    using namespace ov::op;
    const auto original_type = input.get_element_type();
    if (keep_fp32 && original_type != ov::element::f32)
        input = std::make_shared<v0::Convert>(input, ov::element::f32);
    const auto constant = [&](ov::element::Type type, const ov::Shape& shape, const std::vector<int64_t>& values) {
        return context ? context->get_constant(type, shape, values) : v0::Constant::create(type, shape, values);
    };
    const auto axis = constant(ov::element::i64, {}, {1});
    for (int64_t stride = 1; stride < block; stride *= 2) {
        std::vector<int64_t> indices(block), stage_signs(block);
        for (int64_t i = 0; i < block; ++i) {
            indices[i] = i ^ stride;
            stage_signs[i] = (i & stride) == 0 ? 1 : -1;
        }
        const auto permuted =
            std::make_shared<v8::Gather>(input,
                                         constant(ov::element::i64, {static_cast<size_t>(block)}, indices),
                                         axis);
        const auto signed_input = std::make_shared<v1::Multiply>(
            input,
            constant(input.get_element_type(), {static_cast<size_t>(block)}, stage_signs));
        input = std::make_shared<v1::Add>(signed_input, permuted);
        if (keep_fp32) {
            for (const auto& node : ov::NodeVector{permuted, signed_input, input.get_node_shared_ptr()})
                ov::disable_conversion(node, ov::element::f16);
        }
    }
    const auto scale = v0::Constant::create(input.get_element_type(), {}, {1.f / std::sqrt(static_cast<float>(block))});
    input = std::make_shared<v1::Multiply>(input, scale);
    if (keep_fp32) {
        ov::disable_conversion(input.get_node_shared_ptr(), ov::element::f16);
        if (original_type != ov::element::f32)
            input = std::make_shared<v0::Convert>(input, original_type);
    }
    return input;
}
}  // namespace

Output<Node>* NodeContext::get_hadamard_cache_entry(const Output<Node>& input,
                                                    int64_t block,
                                                    bool inverse,
                                                    bool matrix_form,
                                                    const std::vector<int64_t>& heads,
                                                    const ov::Tensor& signs) const {
    if (signs && !signs.is_continuous())
        return nullptr;
    auto type = ov::element::Type_t::dynamic;
    ov::Shape shape;
    std::vector<uint8_t> values;
    if (signs) {
        type = static_cast<ov::element::Type_t>(signs.get_element_type());
        shape = signs.get_shape();
        const auto* bytes = static_cast<const uint8_t*>(signs.data());
        values.assign(bytes, bytes + signs.get_byte_size());
    }
    return &m_constant_cache->hadamard_outputs[{input, block, inverse, matrix_form, heads, type, shape, values}];
}

Output<Node> NodeContext::get_f32_activation(const Output<Node>& input) const {
    if (input.get_element_type() == ov::element::f32)
        return input;
    auto& output = m_constant_cache->f32_activations[input];
    if (!output.get_node())
        output = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    return output;
}

Output<Node> NodeContext::get_rank3_activation(const Output<Node>& input) const {
    auto& output = m_constant_cache->rank3_activations[input];
    if (!output.get_node()) {
        const auto width = input.get_partial_shape()[3].get_length();
        output =
            std::make_shared<ov::op::v1::Reshape>(input, get_constant(ov::element::i64, {3}, {0, -1, width}), true);
    }
    return output;
}

ov::Output<ov::Node> apply_hadamard(const NodeContext& context, ov::Output<ov::Node> input, bool matrix_form) {
    const auto block = context.get_attribute<int64_t>("hadamard_block", 0);
    if (block == 0)
        return input;
    using namespace ov::op;
    const auto shape = input.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(shape.rank().is_static() && shape.size() > 0 && shape[shape.size() - 1].is_static(),
                                  "Hadamard requires a static feature width");
    const auto width = shape[shape.size() - 1].get_length();
    FRONT_END_OP_CONVERSION_CHECK(block > 0 && block <= 4096 && (block & (block - 1)) == 0 && width % block == 0,
                                  "Invalid Hadamard block size/width");
    const auto pattern = [&](const std::vector<int64_t>& dims) {
        return context.get_constant(ov::element::i64, {dims.size()}, dims);
    };
    const auto heads = context.get_attribute<std::vector<int64_t>>("hadamard_gdn_heads", {});
    const auto signs = context.get_attribute<ov::Tensor>("hadamard_signs", ov::Tensor{});
    const bool inverse = context.get_attribute<bool>("hadamard_inverse", false);
    const bool use_matrix =
        (matrix_form || inverse) && block >= 256 &&
        (input.get_element_type() == ov::element::f32 || input.get_element_type() == ov::element::f16);
    auto* cached = context.get_hadamard_cache_entry(input, block, inverse, use_matrix, heads, signs);
    if (cached && cached->get_node())
        return *cached;
    ov::Output<ov::Node> original;
    if (!use_matrix || !heads.empty())
        original = std::make_shared<v3::ShapeOf>(input, ov::element::i64);
    if (!heads.empty()) {
        FRONT_END_OP_CONVERSION_CHECK(heads.size() == 3 && heads[0] * heads[1] * heads[2] == width,
                                      "Invalid Hadamard GDN feature order");
        input = std::make_shared<v1::Reshape>(input, pattern({-1, heads[0], heads[1], heads[2]}), false);
        input = std::make_shared<v1::Transpose>(input, pattern({0, 2, 1, 3}));
        input = std::make_shared<v1::Reshape>(input, original, false);
    }
    ov::Output<ov::Node> sign_node;
    if (signs) {
        sign_node = std::make_shared<v0::Constant>(signs);
        if (sign_node.get_element_type() != input.get_element_type())
            sign_node = std::make_shared<v1::ConvertLike>(sign_node, input);
    }
    if (signs && !inverse) {
        input = std::make_shared<v1::Multiply>(input, sign_node);
        input.get_node_shared_ptr()->get_rt_info()["gguf_hadamard_input_sign"] = true;
    }
    if (use_matrix) {
        std::vector<int64_t> matrix_shape(shape.size() + 1, 0);
        matrix_shape[shape.size() - 1] = width / block;
        matrix_shape.back() = block;
        input = std::make_shared<v1::Reshape>(input, pattern(matrix_shape), true);
        input = std::make_shared<v0::MatMul>(input,
                                             context.get_hadamard_matrix(input.get_element_type(), block),
                                             false,
                                             false);
        input.get_node_shared_ptr()->get_rt_info()[hadamard_marker] = block;
        std::vector<int64_t> restored_shape(shape.size(), 0);
        restored_shape.back() = width;
        input = std::make_shared<v1::Reshape>(input, pattern(restored_shape), true);
    } else {
        input = std::make_shared<v1::Reshape>(input, pattern({-1, block}), false);
        input = hadamard_butterfly(input, block, &context, block == 1024);
        input = std::make_shared<v1::Reshape>(input, original, false);
    }
    if (signs && inverse)
        input = std::make_shared<v1::Multiply>(input, sign_node);
    if (cached)
        *cached = input;
    return input;
}

void decompose_hadamard(Output<Node> input) {
    while (ov::is_type<ov::op::v0::Convert>(input.get_node_shared_ptr()) ||
           ov::is_type<ov::op::v1::Reshape>(input.get_node_shared_ptr()) ||
           ov::is_type<ov::op::v0::Squeeze>(input.get_node_shared_ptr()) ||
           ov::is_type<ov::op::v0::Unsqueeze>(input.get_node_shared_ptr())) {
        input = input.get_node()->input_value(0);
    }
    const auto rotation = ov::as_type_ptr<ov::op::v0::MatMul>(input.get_node_shared_ptr());
    if (!rotation)
        return;
    const auto marker = rotation->get_rt_info().find(hadamard_marker);
    if (marker == rotation->get_rt_info().end() || rotation->output(0).get_target_inputs().empty())
        return;
    input = rotation->input_value(0);
    const auto block = marker->second.as<int64_t>();
    const bool flatten = input.get_partial_shape().rank() != 2;
    std::shared_ptr<ov::Node> shape;
    if (flatten) {
        shape = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
        input = std::make_shared<ov::op::v1::Reshape>(
            input,
            ov::op::v0::Constant::create<int64_t>(ov::element::i64, {2}, {-1, block}),
            false);
    }
    ov::Output<ov::Node> replacement = hadamard_butterfly(input, block, nullptr, true);
    if (flatten)
        replacement = std::make_shared<ov::op::v1::Reshape>(replacement, shape, false);
    rotation->get_rt_info().erase(marker);
    ov::copy_runtime_info(rotation, replacement.get_node_shared_ptr());
    ov::copy_output_runtime_info({rotation->output(0)}, {replacement});
    replacement.get_node_shared_ptr()->set_friendly_name(rotation->get_friendly_name());
    ov::replace_node(rotation, replacement.get_node_shared_ptr());
}

void num_inputs_check(const NodeContext& context, size_t min_inputs, size_t max_inputs) {
    auto input_size = context.get_input_size();
    FRONT_END_OP_CONVERSION_CHECK(input_size >= min_inputs, "Got less inputs than expected");
    FRONT_END_OP_CONVERSION_CHECK(input_size <= max_inputs, "Got more inputs than expected");
}

std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> get_glu_inputs(const NodeContext& context) {
    num_inputs_check(context, 1, 2);

    ov::Output<ov::Node> src0;
    ov::Output<ov::Node> src1;
    if (context.get_input_size() == 2) {
        src0 = context.get_input(0);
        src1 = context.get_input(1);
    } else {
        // GGUF splits along ne[0] (OV last axis) using floor division. Both halves have nc
        // elements; an odd trailing element is dropped.
        auto combined = context.get_input(0);
        const auto combined_shape = combined.get_partial_shape();
        const auto last_dim = combined_shape[combined_shape.rank().get_length() - 1].get_length();
        const auto half_dim = last_dim / 2;

        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
        if (last_dim % 2 == 0) {
            // VariadicSplit is the form GLUFusion matches.
            auto lengths = ov::op::v0::Constant::create(ov::element::i64, {2}, {half_dim, half_dim});
            auto split = std::make_shared<ov::op::v1::VariadicSplit>(combined, axis, lengths);
            src0 = split->output(0);
            src1 = split->output(1);
        } else {
            auto step = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
            auto start0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
            auto stop0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {half_dim});
            auto start1 = ov::op::v0::Constant::create(ov::element::i64, {1}, {half_dim});
            auto stop1 = ov::op::v0::Constant::create(ov::element::i64, {1}, {2 * half_dim});

            src0 = std::make_shared<ov::op::v8::Slice>(combined, start0, stop0, step, axis);
            src1 = std::make_shared<ov::op::v8::Slice>(combined, start1, stop1, step, axis);
        }
    }

    if (context.get_attribute<bool>("swapped")) {
        std::swap(src0, src1);
    }
    return {src0, src1};
}

std::shared_ptr<ov::op::v0::Parameter> find_parameter(const std::shared_ptr<ov::Model>& model,
                                                      const std::string& name) {
    for (const auto& p : model->get_parameters()) {
        if (p->get_friendly_name() == name || p->output(0).get_names().count(name)) {
            return p;
        }
    }
    return nullptr;
}

int64_t mmproj_int_metadata(const std::shared_ptr<ov::Model>& model, const std::string& key, int64_t minimum) {
    OPENVINO_ASSERT(model->has_rt_info({"gguf_mmproj", key}), "[GGUF] missing mmproj metadata ", key);
    const auto& attribute = model->get_rt_info<ov::Any>({"gguf_mmproj", key});
    OPENVINO_ASSERT(attribute.is<std::string>(), "[GGUF] mmproj metadata must be a string: ", key);
    const auto& text = attribute.as<std::string>();
    int64_t value;
    size_t end;
    try {
        value = std::stoll(text, &end);
    } catch (const std::invalid_argument&) {
        OPENVINO_THROW("[GGUF] invalid integer mmproj metadata ", key, ": '", text, "'");
    } catch (const std::out_of_range&) {
        OPENVINO_THROW("[GGUF] out-of-range integer mmproj metadata ", key, ": '", text, "'");
    }
    OPENVINO_ASSERT(end == text.size() && value >= minimum,
                    "[GGUF] invalid integer mmproj metadata ",
                    key,
                    ": '",
                    text,
                    "'");
    return value;
}

int non_cont_dim(std::vector<size_t> ne, std::vector<size_t> nb) {
    const auto dim = static_cast<int>(nb.size() - 1);
    size_t bytes = nb[dim];
    for (int i = dim; i > 0; i--) {
        bytes *= ne[i];
        if (bytes != nb[i - 1]) {
            return i;
        }
    }
    return 0;
}

ov::Output<ov::Node> make_l2_norm_eps_under_sqrt(const ov::Output<ov::Node>& x, float eps) {
    const auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    ov::Output<ov::Node> value = x;
    if (value.get_element_type() != ov::element::f32)
        value = std::make_shared<ov::op::v0::Convert>(value, ov::element::f32);
    const auto squares =
        std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(value, value), axis, true);
    const auto norm = std::make_shared<ov::op::v0::Sqrt>(
        std::make_shared<ov::op::v1::Add>(squares, ov::op::v0::Constant::create(ov::element::f32, {}, {eps})));
    ov::Output<ov::Node> result = std::make_shared<ov::op::v1::Divide>(value, norm);
    if (x.get_element_type() != ov::element::f32)
        result = std::make_shared<ov::op::v0::Convert>(result, x.get_element_type());
    return result;
}

ov::Output<ov::Node> make_l2_norm(const ov::Output<ov::Node>& x, float eps) {
    const auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    ov::Output<ov::Node> value = x;
    if (value.get_element_type() != ov::element::f32)
        value = std::make_shared<ov::op::v0::Convert>(value, ov::element::f32);
    const auto length = std::make_shared<ov::op::v4::ReduceL2>(value, axis, true);
    ov::Output<ov::Node> norm;
    if (std::isfinite(eps))
        norm = std::make_shared<ov::op::v0::Clamp>(length, eps, std::numeric_limits<float>::infinity());
    else
        norm =
            std::make_shared<ov::op::v1::Maximum>(length, ov::op::v0::Constant::create(ov::element::f32, {1}, {eps}));
    ov::NodeVector protected_nodes{length, norm.get_node_shared_ptr()};
    ov::Output<ov::Node> result;
    if (eps > 0.f && eps < std::numeric_limits<float>::min()) {
        result = std::make_shared<ov::op::v1::Divide>(value, norm);
    } else {
        const auto scale =
            std::make_shared<ov::op::v1::Power>(norm, ov::op::v0::Constant::create(ov::element::f32, {}, {-1.f}));
        protected_nodes.push_back(scale);
        result = std::make_shared<ov::op::v1::Multiply>(value, scale);
    }
    protected_nodes.push_back(result.get_node_shared_ptr());
    for (const auto& node : protected_nodes)
        ov::disable_conversion(node, ov::element::f16);
    if (result.get_element_type() != x.get_element_type())
        result = std::make_shared<ov::op::v0::Convert>(result, x.get_element_type());
    return result;
}

void name_output(const ov::Output<ov::Node>& out, const std::string& name) {
    out.get_node_shared_ptr()->set_friendly_name(name);
    out.get_node_shared_ptr()->output(0).set_names({name});
}

std::shared_ptr<ov::Node> gather_dims(const ov::Output<ov::Node>& shape, const std::vector<int>& dims) {
    using namespace ov::op;
    const auto zero = v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    const auto dims_const = v0::Constant::create(ov::element::i32, ov::Shape{dims.size()}, dims);
    return std::make_shared<v8::Gather>(shape, dims_const, zero);
}

std::shared_ptr<ov::Node> get_dimensions(const ov::Output<ov::Node>& output, const std::vector<int>& dims) {
    return gather_dims(std::make_shared<ov::op::v3::ShapeOf>(output), dims);
}

std::shared_ptr<ov::op::v0::Constant> i64s(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, {values.size()}, values);
}

int64_t static_dim(const ov::Output<ov::Node>& value, int64_t axis, const char* what) {
    const auto& shape = value.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(shape.rank().is_static(), what, " requires a static rank");
    const auto rank = shape.rank().get_length();
    const auto dim = shape[axis < 0 ? rank + axis : axis];
    FRONT_END_OP_CONVERSION_CHECK(dim.is_static(), what, " requires a static dimension ", axis);
    return dim.get_length();
}

ov::Output<ov::Node> to_type(const ov::Output<ov::Node>& value, const ov::element::Type& type) {
    return value.get_element_type() == type ? value : std::make_shared<ov::op::v0::Convert>(value, type)->output(0);
}

OutputVector rename_outputs_with_suffix(OutputVector outputs, const std::string& suffix) {
    for (const auto& output : outputs) {
        auto node = output.get_node_shared_ptr();
        std::string name = node->get_friendly_name();
        name += "_";
        name += suffix;
        node->set_friendly_name(name);
    }
    return outputs;
}

ov::Output<ov::Node> make_topk_indices(const ov::Output<ov::Node>& input,
                                       const ov::Output<ov::Node>& k,
                                       int64_t axis,
                                       ov::op::v11::TopK::Mode mode,
                                       bool stable) {
    auto topk = std::make_shared<ov::op::v11::TopK>(input,
                                                    k,
                                                    axis,
                                                    mode,
                                                    ov::op::v11::TopK::SortType::SORT_VALUES,
                                                    ov::element::i32,
                                                    stable);
    return topk->output(1);  // indices
}

namespace {
ov::Output<ov::Node> rope_yarn_ramp_mix(int n_dims, const float corr_dims[2], float ext_factor) {
    int half_n_dims = n_dims / 2;
    std::vector<float> dim_ids_vec(half_n_dims);
    // Fill 0,1,2,... explicitly (std::iota on a float vector warns on the int->float assignment).
    for (int i = 0; i < half_n_dims; ++i) {
        dim_ids_vec[i] = static_cast<float>(i);
    }
    auto dim_ids = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, (size_t)half_n_dims}, dim_ids_vec);
    auto corr_low = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {corr_dims[0]});
    auto corr_high = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {corr_dims[1]});
    auto denom = std::make_shared<ov::op::v1::Maximum>(
        std::make_shared<ov::op::v1::Subtract>(corr_high, corr_low),
        ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {0.001f}));
    auto ramp_y =
        std::make_shared<ov::op::v1::Divide>(std::make_shared<ov::op::v1::Subtract>(dim_ids, corr_low), denom);
    auto ramp_clamped = std::make_shared<ov::op::v0::Clamp>(ramp_y, 0.0f, 1.0f);
    // rope_yarn_ramp returns (1 - clamp(y)), so invert before scaling
    auto one = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {1.0f});
    auto ramp_inverted = std::make_shared<ov::op::v1::Subtract>(one, ramp_clamped);
    auto ext_factor_node = ov::op::v0::Constant::create(ov::element::f32, Shape{}, {ext_factor});
    auto ramp_mix = std::make_shared<ov::op::v1::Multiply>(ramp_inverted, ext_factor_node);
    return ramp_mix;
}

float gguf_rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif
    return static_cast<float>(n_dims) * logf(static_cast<float>(n_ctx_orig) / (n_rot * 2 * static_cast<float>(M_PI))) /
           (2 * logf(base));
}

void gguf_rope_yarn_corr_dims(int n_dims,
                              int n_ctx_orig,
                              float freq_base,
                              float beta_fast,
                              float beta_slow,
                              bool truncate,
                              float dims[2]) {
    float start = gguf_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end = gguf_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = floorf(start);
        end = ceilf(end);
    }
    dims[0] = std::max(0.0f, start);
    dims[1] = std::min(static_cast<float>(n_dims - 1), end);
}
}  // namespace

std::pair<ov::Output<Node>, ov::Output<Node>> rope_yarn_sin_cos(const RopeConfig& rope_config,
                                                                const ov::Output<Node>& positions,
                                                                const std::vector<float>& factors,
                                                                std::shared_ptr<ov::Node> rope_freqs_weight,
                                                                float* mscale_out) {
    const auto n_pairs = static_cast<int64_t>(factors.size());
    Output<Node> factor = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{factors.size()}, factors);
    if (rope_freqs_weight) {
        Output<Node> freqs = rope_freqs_weight;
        const auto& freqs_shape = freqs.get_partial_shape();
        FRONT_END_GENERAL_CHECK(freqs_shape.rank().is_static() && freqs_shape.size() >= 1,
                                "RoPE frequency factors must be ranked");
        if (freqs_shape[freqs_shape.size() - 1].is_dynamic() ||
            freqs_shape[freqs_shape.size() - 1].get_length() != n_pairs) {
            freqs = std::make_shared<ov::op::v8::Slice>(freqs,
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {n_pairs}),
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}));
        }
        freqs = std::make_shared<ov::op::v1::Reshape>(freqs,
                                                      ov::op::v0::Constant::create(ov::element::i64, {1}, {n_pairs}),
                                                      false);
        if (freqs.get_element_type() != ov::element::f32) {
            freqs = std::make_shared<ov::op::v0::Convert>(freqs, ov::element::f32);
        }
        factor = std::make_shared<ov::op::v1::Divide>(factor, freqs);
    }
    Output<Node> theta_extrap = std::make_shared<ov::op::v1::Multiply>(positions, factor);
    Output<Node> theta = theta_extrap;
    if (rope_config.freq_scale != 1.0f) {
        theta = std::make_shared<ov::op::v1::Multiply>(
            theta_extrap,
            ov::op::v0::Constant::create(ov::element::f32, {1}, {rope_config.freq_scale}));
    }
    float mscale = rope_config.attn_factor;
    if (rope_config.ext_factor != 0.0f) {
        float corr_dims[2];
        gguf_rope_yarn_corr_dims(rope_config.n_dims,
                                 rope_config.n_ctx_orig,
                                 rope_config.freq_base,
                                 rope_config.beta_fast,
                                 rope_config.beta_slow,
                                 rope_config.truncate,
                                 corr_dims);
        auto ramp_mix = std::make_shared<ov::op::v1::Reshape>(
            rope_yarn_ramp_mix(static_cast<int>(2 * n_pairs), corr_dims, rope_config.ext_factor),
            ov::op::v0::Constant::create(ov::element::i64, {1}, {n_pairs}),
            false);
        auto one = ov::op::v0::Constant::create(ov::element::f32, {1}, {1.0f});
        theta = std::make_shared<ov::op::v1::Add>(
            std::make_shared<ov::op::v1::Multiply>(theta, std::make_shared<ov::op::v1::Subtract>(one, ramp_mix)),
            std::make_shared<ov::op::v1::Multiply>(theta_extrap, ramp_mix));
        mscale *= 1.0f + 0.1f * std::log(1.0f / rope_config.freq_scale);
    }
    Output<Node> cos_theta = std::make_shared<ov::op::v0::Cos>(theta);
    Output<Node> sin_theta = std::make_shared<ov::op::v0::Sin>(theta);
    if (mscale_out) {
        *mscale_out = mscale;
    } else if (mscale != 1.0f) {
        auto mscale_node = ov::op::v0::Constant::create(ov::element::f32, Shape{}, {mscale});
        cos_theta = std::make_shared<ov::op::v1::Multiply>(cos_theta, mscale_node);
        sin_theta = std::make_shared<ov::op::v1::Multiply>(sin_theta, mscale_node);
    }
    return {sin_theta, cos_theta};
}

std::pair<ov::Output<Node>, ov::Output<Node>> make_sin_cos(const RopeConfig& rope_config,
                                                           std::shared_ptr<ov::Node> inp_pos,
                                                           std::shared_ptr<ov::Node> rope_freqs_weight,
                                                           RopeSections sections_mode,
                                                           bool stateful) {
    const bool multi_axis = sections_mode != RopeSections::NONE;
    if (stateful) {
        inp_pos =
            std::make_shared<ov::op::v0::Squeeze>(inp_pos, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
        inp_pos = std::make_shared<ov::op::v0::Convert>(inp_pos, ov::element::f32);
        auto pos_perm =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{2, 1, 0});
        inp_pos = std::make_shared<ov::op::v1::Transpose>(inp_pos, pos_perm);
    } else if (multi_axis) {
        inp_pos = std::make_shared<ov::op::v0::Convert>(inp_pos, ov::element::f32);
        auto pos_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {0, 0, 0, 4, -1});
        inp_pos = std::make_shared<ov::op::v1::Reshape>(inp_pos, pos_shape, true);
        auto pos_transpose_shape =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{5}, std::vector<int64_t>{0, 1, 2, 4, 3});
        inp_pos = std::make_shared<ov::op::v1::Transpose>(inp_pos, pos_transpose_shape);
    } else {
        inp_pos = std::make_shared<ov::op::v0::Convert>(inp_pos, ov::element::f32);
        auto pos_perm =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 3, 1, 2});
        inp_pos = std::make_shared<ov::op::v1::Transpose>(inp_pos, pos_perm);
    }

    const float freq_base = rope_config.freq_base;
    const float freq_scale = rope_config.freq_scale;
    const float ext_factor = rope_config.ext_factor;
    const float attn_factor = rope_config.attn_factor;
    const float beta_fast = rope_config.beta_fast;
    const float beta_slow = rope_config.beta_slow;
    const int n_dims = rope_config.n_dims;
    const size_t n_dims_half = n_dims >> 1;
    const int n_ctx_orig = rope_config.n_ctx_orig;

    const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(n_dims));

    std::vector<float> factor(n_dims_half);

    Output<Node> freq_factors;

    Output<Node> theta;
    float mscale = attn_factor;
    if (multi_axis) {
        FRONT_END_GENERAL_CHECK(!stateful, "Multi-axis RoPE does not support the stateful position layout");
        std::vector<int64_t> gather_indices(n_dims_half);
        const auto& sections = rope_config.sections;
        FRONT_END_GENERAL_CHECK(std::all_of(sections.begin(),
                                            sections.end(),
                                            [](int32_t s) {
                                                return s >= 0;
                                            }),
                                "M-RoPE sections must be nonnegative");
        // Four int32 counts always fit in 64 bits.
        const int64_t total = std::accumulate(sections.begin(), sections.end(), int64_t{0});
        const int64_t s01 = int64_t{sections[0]} + sections[1];
        const int64_t s012 = s01 + sections[2];
        for (size_t j = 0; j < n_dims_half; j++) {
            if (sections_mode == RopeSections::CONTIGUOUS) {
                const int64_t sector = static_cast<int64_t>(j) % (total > 0 ? total : int64_t(n_dims_half));
                gather_indices[j] = sector < sections[0] ? 0 : sector < s01 ? 1 : sector < s012 ? 2 : 3;
            } else {
                const size_t sector = total ? j % static_cast<size_t>(total) : j;
                gather_indices[j] = !total                                                             ? j % 3
                                    : sector % 3 == 1 && sector < 3 * static_cast<size_t>(sections[1]) ? 1
                                    : sector % 3 == 2 && sector < 3 * static_cast<size_t>(sections[2]) ? 2
                                    : sector % 3 == 0 && sector < 3 * static_cast<size_t>(sections[0]) ? 0
                                                                                                       : 3;
            }
            factor[j] = static_cast<float>(std::pow(theta_scale, j));
        }
        auto gather_indices_const =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{n_dims_half}, gather_indices);
        auto gather_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {4});
        inp_pos = std::make_shared<ov::op::v8::Gather>(inp_pos, gather_indices_const, gather_axis);
        return rope_yarn_sin_cos(rope_config, inp_pos, factor, rope_freqs_weight);
    } else {
        float corr_dims[2];
        gguf_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, rope_config.truncate, corr_dims);
        factor[0] = 1.0f;
        for (size_t i = 1; i < factor.size(); i++) {
            factor[i] = theta_scale * factor[i - 1];
        }
        if (stateful) {
            freq_factors =
                std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1, 1, factor.size()}, factor);
        } else {
            freq_factors =
                std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1, 1, 1, factor.size()}, factor);
        }
        if (rope_freqs_weight) {
            // rope_freqs_weight has shape [N] for the model's maximum n_dims/2. When this
            // ROPE op uses a smaller n_dims (e.g. gemma4 SWA layers), slice to n_dims_half.
            auto rfw_shape = rope_freqs_weight->get_output_partial_shape(0);
            if (rfw_shape.is_static() && rfw_shape.size() == 1 &&
                rfw_shape[0].get_length() > static_cast<int64_t>(n_dims_half)) {
                auto start = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
                auto stop = ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(n_dims_half)});
                auto step = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
                auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
                rope_freqs_weight = std::make_shared<ov::op::v8::Slice>(rope_freqs_weight, start, stop, step, axes)
                                        ->output(0)
                                        .get_node_shared_ptr();
            }
            freq_factors = std::make_shared<ov::op::v1::Divide>(freq_factors, rope_freqs_weight);
        }

        auto theta_extrap = std::make_shared<ov::op::v1::Multiply>(freq_factors, inp_pos);
        auto theta_interp =
            std::make_shared<ov::op::v1::Multiply>(theta_extrap,
                                                   ov::op::v0::Constant::create(ov::element::f32, {1}, {freq_scale}));

        if (ext_factor == 0.0f) {
            theta = theta_interp;
        } else {
            auto ramp_mix = rope_yarn_ramp_mix(n_dims, corr_dims, ext_factor);
            Output<Node> one;
            if (stateful) {
                one = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1}, {1.0f});
            } else {
                one = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {1.0f});
            }
            auto one_minus_ramp = std::make_shared<ov::op::v1::Subtract>(one, ramp_mix);

            theta =
                std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(theta_interp, one_minus_ramp),
                                                  std::make_shared<ov::op::v1::Multiply>(theta_extrap, ramp_mix));
            mscale *= (1.0f + 0.1f * std::log(1.0f / freq_scale));
        }
    }

    Output<Node> cos_theta = std::make_shared<ov::op::v0::Cos>(theta);
    Output<Node> sin_theta = std::make_shared<ov::op::v0::Sin>(theta);

    auto mscale_node = ov::op::v0::Constant::create(ov::element::f32, Shape{}, {mscale});
    cos_theta = std::make_shared<ov::op::v1::Multiply>(cos_theta, mscale_node);
    sin_theta = std::make_shared<ov::op::v1::Multiply>(sin_theta, mscale_node);

    return std::make_pair(sin_theta, cos_theta);
}

ov::Output<ov::Node> process_view_input(const NodeContext& context, int input_index, int slice_len) {
    // Only works for VIEW operations that slice at the lowest dimension
    // If the VIEW also reshape the result, `slice_len` should be provided
    auto input = context.get_input(input_index);

    // The standalone VIEW translator may already have materialized this operand as a Slice and
    // dynamic Reshape. Reapplying the consumer-side legacy view handling would slice the resolved
    // tensor a second time. Falcon K/V projection views expose this at zero cache length: the
    // second slice starts beyond the resolved head-width and produces [1,0,H,S]. Treat a shape
    // matching the ggml view itself as authoritative and pass it through unchanged.
    const auto& expected_shape = context.get_input_shape(input_index);
    const auto actual_shape = input.get_partial_shape();
    if (actual_shape.rank().is_static() && expected_shape.rank().is_static() &&
        actual_shape.rank() == expected_shape.rank()) {
        bool view_is_materialized = true;
        for (int64_t i = 0; i < actual_shape.rank().get_length(); ++i) {
            if (expected_shape[i].is_static() &&
                (actual_shape[i].is_dynamic() || actual_shape[i] != expected_shape[i])) {
                view_is_materialized = false;
                break;
            }
        }
        if (view_is_materialized) {
            return input;
        }
    }

    // The decoder already returns the view start offset in ELEMENTS (it divides ggml's raw byte
    // offset by the element size), so no stride division is needed here.
    int64_t split_addr = context.get_input_view_element_offset(input_index);

    auto begin = ov::op::v0::Constant::create(ov::element::i64, {1}, {split_addr});
    auto stride = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});

    ov::Output<ov::Node> end;
    const auto& dim3 = input.get_partial_shape()[3];
    if (slice_len == 0 && dim3.is_dynamic()) {
        // The view's lowest axis is dynamic (e.g. qwen3-next's s_copy recurrent-state slot reorder,
        // whose active-sequence count is only known at runtime), so its length cannot be read at
        // convert time. Derive the slice end at runtime: end = split_addr + shape_of(input)[3].
        auto shape = std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64);
        auto idx = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
        auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto dim = std::make_shared<ov::op::v8::Gather>(shape, idx, gather_axis);
        auto split = ov::op::v0::Constant::create(ov::element::i64, {1}, {split_addr});
        end = std::make_shared<ov::op::v1::Add>(dim, split);
    } else {
        if (slice_len == 0) {
            slice_len = static_cast<int>(dim3.get_length());
        }
        end = ov::op::v0::Constant::create(ov::element::i64, {1}, {split_addr + slice_len});
    }

    auto sliced = std::make_shared<ov::op::v8::Slice>(input, begin, end, stride, axes);
    return sliced;
}

std::string shared_rope_table_name(const RopeConfig& rope_config, RopeSections sections, bool has_freq_factors) {
    std::ostringstream key;
    key << std::hexfloat << "rope_table/" << rope_config.n_dims << ',' << rope_config.n_ctx_orig << ','
        << rope_config.freq_base << ',' << rope_config.freq_scale << ',' << rope_config.ext_factor << ','
        << rope_config.attn_factor << ',' << rope_config.beta_fast << ',' << rope_config.beta_slow << ','
        << rope_config.truncate << ',' << static_cast<int>(sections) << ',' << has_freq_factors;
    if (sections != RopeSections::NONE) {
        for (const auto section : rope_config.sections) {
            key << ',' << section;
        }
    }
    return key.str();
}

ov::Output<ov::Node> update_axis_range(const ov::Output<ov::Node>& data,
                                       const ov::Output<ov::Node>& begin,
                                       const ov::Output<ov::Node>& length,
                                       int64_t axis,
                                       const std::function<ov::Output<ov::Node>(const ov::Output<ov::Node>&)>& update) {
    auto end = std::make_shared<ov::op::v1::Add>(begin, length);
    auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto limit = ov::op::v0::Constant::create(ov::element::i64, {1}, {std::numeric_limits<int64_t>::max()});
    auto axis_node = ov::op::v0::Constant::create(ov::element::i64, {1}, {axis});
    auto head = std::make_shared<ov::op::v8::Slice>(data, zero, begin, one, axis_node);
    auto middle = std::make_shared<ov::op::v8::Slice>(data, begin, end, one, axis_node);
    auto tail = std::make_shared<ov::op::v8::Slice>(data, end, limit, one, axis_node);
    return std::make_shared<ov::op::v0::Concat>(ov::OutputVector{head, update(middle), tail}, axis);
}

ov::Output<ov::Node> accurate_expm1(const ov::Output<ov::Node>& x) {
    const auto type = x.get_element_type();
    const auto scalar = [&](float value) {
        return ov::op::v0::Constant::create(type, ov::Shape{}, {value});
    };
    ov::Output<ov::Node> p = scalar(1.0f / 40320.0f);
    for (float k : {1.0f / 5040.0f, 1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f}) {
        p = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(p, x), scalar(k));
    }
    auto series = std::make_shared<ov::op::v1::Multiply>(x, p);
    auto direct = std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v0::Exp>(x), scalar(1.0f));
    auto small = std::make_shared<ov::op::v1::LessEqual>(std::make_shared<ov::op::v0::Abs>(x), scalar(0.5f));
    return std::make_shared<ov::op::v1::Select>(small, series, direct);
}

}  // namespace ov::frontend::gguf
