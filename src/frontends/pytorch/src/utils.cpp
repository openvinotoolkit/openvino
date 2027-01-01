// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils.hpp"

#include <numeric>

#include "op_table.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/complex_type_mark.hpp"
#include "openvino/frontend/pytorch/decoder.hpp"
#include "openvino/frontend/sequence_mark.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_promote_types.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_nd.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/mod.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/util/log.hpp"
#include "pt_framework_node.hpp"
#include "translate_session.hpp"

namespace ov::frontend::pytorch {

using namespace ov::op;

void num_inputs_check(const NodeContext& context, size_t min_inputs, size_t max_inputs, bool allow_complex) {
    auto num_inputs = context.get_input_size();
    FRONT_END_OP_CONVERSION_CHECK(num_inputs >= min_inputs,
                                  "Got less inputs ",
                                  num_inputs,
                                  " than expected ",
                                  min_inputs);
    if (!allow_complex) {
        // verify that no input is complex
        for (int i = 0; i < static_cast<int>(std::min(num_inputs, max_inputs)); ++i) {
            auto input = context.get_input(i);
            auto complex_type_mark = as_type_ptr<ComplexTypeMark>(input.get_node_shared_ptr());
            PYTORCH_OP_CONVERSION_CHECK(!complex_type_mark, "The operation doesn't allow complex type.");
        }
    }
    // Check that additional inputs are all None, otherwise raise exception
    for (auto i = max_inputs; i < num_inputs; i++) {
        FRONT_END_OP_CONVERSION_CHECK(context.input_is_none(i), "Got more inputs than expected: ", i + 1);
    }
}

const std::string& get_pytorch_prefix() {
    return pytorch_prefix;
}

Output<Node> make_optional_bias(const Output<Node>& base_op,
                                const NodeContext& context,
                                int bias_input_idx,
                                const std::vector<int>& unsqueeze_dims) {
    using std::make_shared;

    if (!context.input_is_none(bias_input_idx)) {
        auto bias = context.get_input(bias_input_idx);
        if (!unsqueeze_dims.empty()) {
            auto indices = v0::Constant::create(element::i32, {unsqueeze_dims.size()}, unsqueeze_dims);
            context.mark_node(indices);
            bias = make_shared<v0::Unsqueeze>(bias, indices);
            context.mark_output(bias);
        }
        return make_shared<v1::Add>(context.mark_output(base_op), bias);
    } else {
        return base_op;
    }
}

Output<Node> reshape_channelwise(const NodeContext& context,
                                 const Output<Node>& data,
                                 const Output<Node>& shape_source) {
    auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(shape_source, element::i32));
    auto input_rank = context.mark_node(std::make_shared<v3::ShapeOf>(input_shape, element::i32));
    auto one_const = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {1}));
    auto two_const = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {2}));
    auto tail_shape_rank = context.mark_node(std::make_shared<v1::Subtract>(input_rank, two_const));
    auto tail_shape = context.mark_node(std::make_shared<v3::Broadcast>(one_const, tail_shape_rank));
    auto channels_dim = context.mark_node(std::make_shared<v3::ShapeOf>(data, element::i32));
    auto new_shape =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{one_const, channels_dim, tail_shape}, 0));

    return context.mark_node(std::make_shared<v1::Reshape>(data, new_shape, false));
}

std::tuple<Output<Node>, Output<Node>> get_shape_rank(const NodeContext& context,
                                                      const Output<Node>& x,
                                                      bool as_scalar,
                                                      element::Type output_type) {
    auto complex_type_mark = as_type_ptr<ComplexTypeMark>(x.get_node_shared_ptr());
    Output<Node> shape;
    if (complex_type_mark) {
        shape = get_complex_shape(context, complex_type_mark->get_data());
    } else {
        shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, output_type));
    }
    Output<Node> rank = context.mark_node(std::make_shared<v3::ShapeOf>(shape, output_type));
    if (as_scalar) {
        auto axis_0 = context.mark_node(v0::Constant::create(output_type, Shape{}, {0}));
        rank = context.mark_node(std::make_shared<v0::Squeeze>(rank, axis_0));
    }
    return std::make_tuple(shape, rank);
}

Output<Node> reshape_kernel_for_group(const NodeContext& context, const Output<Node>& kernel, int64_t groups) {
    using std::make_shared;

    auto axis_0 = v0::Constant::create(element::i32, Shape{}, {0});
    auto groups_const = v0::Constant::create(element::i32, Shape{1}, {groups});
    auto neg_1_const = v0::Constant::create(element::i32, Shape{1}, {-1});

    auto kernel_shape = std::make_shared<v3::ShapeOf>(kernel, element::i32);
    auto c_out_idx = v0::Constant::create(element::i32, Shape{}, {0});
    auto kernel_shape_0 = make_shared<v8::Gather>(kernel_shape, c_out_idx, axis_0);
    auto kernel_shape_0_uns = make_shared<v0::Unsqueeze>(kernel_shape_0, axis_0);
    auto c_out_value = make_shared<v1::Divide>(kernel_shape_0_uns, groups_const);

    auto start = v0::Constant::create(element::i32, Shape{1}, {2});
    auto stop = v0::Constant::create(element::i32, Shape{1}, {std::numeric_limits<int32_t>::max()});
    auto step = v0::Constant::create(element::i32, Shape{1}, {1});
    auto remaining_shape = make_shared<v8::Slice>(kernel_shape, start, stop, step);

    auto new_kernel_shape =
        make_shared<v0::Concat>(OutputVector{groups_const, c_out_value, neg_1_const, remaining_shape}, 0);
    auto res = make_shared<v1::Reshape>(kernel, new_kernel_shape, false);
    context.mark_nodes({axis_0,
                        groups_const,
                        kernel_shape,
                        c_out_idx,
                        kernel_shape_0,
                        kernel_shape_0_uns,
                        c_out_value,
                        start,
                        stop,
                        step,
                        remaining_shape,
                        new_kernel_shape,
                        res});
    return res;
}

Output<Node> ensure_trailing_square(const NodeContext& context,
                                    const Output<Node>& x,
                                    int64_t n,
                                    const std::string& op_label) {
    const auto& pshape = x.get_partial_shape();
    const auto rank = pshape.rank();
    if (rank.is_static()) {
        // A matrix op needs >= 2 axes; reject a lower static rank rather than letting the runtime
        // guard reinterpret e.g. a 1-D n*n tensor as n x n.
        PYTORCH_OP_CONVERSION_CHECK(rank.get_length() >= 2,
                                    op_label,
                                    " requires a batch of ",
                                    n,
                                    "x",
                                    n,
                                    " matrices (rank >= 2), got rank ",
                                    rank.get_length(),
                                    ".");
        const auto& m_dim = pshape[rank.get_length() - 2];
        const auto& n_dim = pshape[rank.get_length() - 1];
        // Fail at conversion on any statically-known trailing dim != n, giving the clean op-labeled
        // message instead of a bare runtime reshape error.
        PYTORCH_OP_CONVERSION_CHECK(
            (!m_dim.is_static() || m_dim.get_length() == n) && (!n_dim.is_static() || n_dim.get_length() == n),
            op_label,
            " is only supported for ",
            n,
            "x",
            n,
            " matrices, got trailing dimensions ",
            m_dim,
            "x",
            n_dim,
            ".");
        if (m_dim.is_static() && n_dim.is_static()) {
            return x;  // genuine static n x n: no runtime guard needed
        }
    }
    // Dynamic trailing dims: pin each trailing axis to n with its own Reshape so the element-count
    // check runs per axis (one [..,n,n] reshape checks only n*n total, so [1,9] would pass as 3x3).
    // A genuine n x n is an identity through both; anything else fails loudly at runtime. The
    // op-labeled name surfaces the op and size in the CPU error, matching the static branch.
    const auto guard_name = op_label + "/requires_" + std::to_string(n) + "x" + std::to_string(n);
    auto step = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto axis = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {0}));
    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {0}));
    auto n_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {n}));
    auto nn = context.mark_node(v0::Constant::create(element::i64, Shape{2}, {n, n}));

    // Pin the last axis to n (fails iff the last extent != n).
    auto shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto neg_one = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));
    auto head = context.mark_node(std::make_shared<v8::Slice>(shape, zero, neg_one, step, axis));
    auto shape_last = context.mark_node(std::make_shared<v0::Concat>(OutputVector{head, n_1d}, 0));
    auto g1 = context.mark_node(std::make_shared<v1::Reshape>(x, shape_last, /*special_zero=*/false));
    g1->set_friendly_name(guard_name);

    // Pin the second-to-last axis to n (fails iff the -2 extent != n), keeping the validated last = n.
    auto shape1 = context.mark_node(std::make_shared<v3::ShapeOf>(g1, element::i64));
    auto neg_two = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-2}));
    auto batch_shape = context.mark_node(std::make_shared<v8::Slice>(shape1, zero, neg_two, step, axis));
    auto new_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{batch_shape, nn}, 0));
    auto g2 = context.mark_node(std::make_shared<v1::Reshape>(g1, new_shape, /*special_zero=*/false));
    g2->set_friendly_name(guard_name);
    return g2;
}

std::shared_ptr<Node> get_axes_range(const NodeContext& context, int input_id) {
    auto x = context.get_input(input_id);
    return get_node_axes_range(context, x);
};

std::shared_ptr<Node> get_node_axes_range(const NodeContext& context, const Output<Node>& x) {
    auto start = std::make_shared<v0::Constant>(element::i32, Shape{}, 0);
    auto step = std::make_shared<v0::Constant>(element::i32, Shape{}, 1);
    Output<Node> reduced_rank;
    std::tie(std::ignore, reduced_rank) = get_shape_rank(context, x, true);
    return context.mark_node(std::make_shared<v4::Range>(start, reduced_rank, step, element::i32));
};

Output<Node> normalize_axis(const NodeContext& context, const Output<Node>& axis, const Output<Node>& rank) {
    if (const auto axis_const = ov::util::get_constant_from_source(axis)) {
        // if axis is already a constant and all values are non-negative, return it
        auto data = axis_const->cast_vector<int64_t>();
        bool all_non_negative = std::all_of(data.begin(), data.end(), [](int64_t v) {
            return v >= 0;
        });
        if (all_non_negative) {
            Output<Node> res = axis_const;
            if (axis_const->get_shape() == Shape({}) && rank.get_partial_shape() == PartialShape({1})) {
                // Unsqueeze scalar const if rank is 1d
                auto zero = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
                res = context.mark_node(std::make_shared<v0::Unsqueeze>(res, zero));
            }
            return res;
        }
    }
    auto axis_rank = std::make_shared<v1::Add>(axis, rank);
    auto new_axis = std::make_shared<v1::Mod>(axis_rank, rank);

    if (const auto axis_const = ov::util::get_constant_from_source(new_axis)) {
        return context.mark_node(axis_const);
    } else {
        context.mark_nodes({axis_rank, new_axis});
        return new_axis;
    }
}

std::shared_ptr<Node> numel(const NodeContext& context, const Output<Node>& x, element::Type output_type) {
    auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, output_type));
    auto axes = context.mark_node(v0::Constant::create(output_type, Shape({1}), {0}));
    return context.mark_node(std::make_shared<v1::ReduceProd>(input_shape, axes, false));
};

namespace {
const std::unordered_map<int64_t, element::Type> TORCH_TO_OV_TYPE{
    {0, element::u8},
    {1, element::i8},
    {2, element::i16},
    {3, element::i32},
    {4, element::i64},
    {5, element::f16},
    {6, element::f32},
    {7, element::f64},
    {8, element::f16},   // complex32
    {9, element::f32},   // complex64
    {10, element::f64},  // complex128
    {11, element::boolean},
    {12, element::i8},   // quantized i8
    {13, element::u8},   // quantized u8
    {14, element::i32},  // quantized i32
    {15, element::bf16},
};

const std::vector<int64_t> COMPLEX_TYPE = {8, 9, 10};

const std::unordered_map<std::string, PadType> TORCH_AUTO_PAD_TO_OV{{"valid", PadType::VALID},
                                                                    {"same", PadType::SAME_UPPER}};
}  // namespace

element::Type convert_dtype(int64_t pt_type) {
    FRONT_END_OP_CONVERSION_CHECK(TORCH_TO_OV_TYPE.count(pt_type), "Unknown type: ", pt_type);
    return TORCH_TO_OV_TYPE.at(pt_type);
};

bool is_complex_dtype(int64_t pt_type) {
    return std::find(COMPLEX_TYPE.begin(), COMPLEX_TYPE.end(), pt_type) != COMPLEX_TYPE.end();
};

Output<Node> apply_dtype(const NodeContext& context, size_t dtype_port, const Output<Node>& input_tensor) {
    if (ov::as_type_ptr<v0::Constant>(context.get_input_from_visible_context(dtype_port).get_node_shared_ptr())) {
        auto dtype = convert_dtype(context.const_input<int64_t>(dtype_port));
        return context.mark_node(std::make_shared<v0::Convert>(input_tensor, dtype));
    } else if (const auto& fw_node =
                   cast_fw_node(context.get_input(static_cast<int>(dtype_port)).get_node_shared_ptr(), "prim::dtype")) {
        auto out_tensor = fw_node->input_value(0);
        return context.mark_node(std::make_shared<v1::ConvertLike>(input_tensor, out_tensor));
    } else {
        FRONT_END_OP_CONVERSION_CHECK(false, "Couldn't get dtype input");
    }
    return input_tensor;
};

Output<Node> apply_optional_dtype(const NodeContext& context, size_t dtype_port, const Output<Node>& input_tensor) {
    if (!context.input_is_none(dtype_port)) {
        return apply_dtype(context, dtype_port, input_tensor);
    }
    if (context.has_attribute("dtype")) {
        // Export passes the keyword-only dtype as an attribute already resolved to an OpenVINO type.
        return context.mark_node(
            std::make_shared<v0::Convert>(input_tensor, context.get_attribute<element::Type>("dtype")));
    }
    return input_tensor;
};

PadType convert_pad(const std::string& pt_pad) {
    FRONT_END_OP_CONVERSION_CHECK(TORCH_AUTO_PAD_TO_OV.count(pt_pad), "Unknown pad: ", pt_pad);
    return TORCH_AUTO_PAD_TO_OV.at(pt_pad);
};

Output<Node> flatten_list_element_for_concat(const Output<Node>& elem) {
    // Shape-list elements mix ranks 0 and 1; reshape to 1-D, since Unsqueeze would make Concat reject them.
    const auto minus_one = v0::Constant::create(element::i32, Shape{1}, {-1});
    return std::make_shared<v1::Reshape>(elem, minus_one, false);
}

ConvPadConfig convert_conv_pad(const std::string& pt_pad,
                               const Output<Node>& weight,
                               const Strides& strides,
                               const Strides& dilations) {
    const auto pad_type = convert_pad(pt_pad);
    const auto num_spatial = strides.size();
    CoordinateDiff pads_begin(num_spatial, 0), pads_end(num_spatial, 0);
    if (pad_type != PadType::SAME_UPPER) {
        return {pad_type, pads_begin, pads_end};
    }
    const auto& kernel = weight.get_partial_shape();
    if (kernel.rank().is_dynamic() || kernel.size() != num_spatial + 2 || dilations.size() != num_spatial ||
        std::any_of(strides.begin(), strides.end(), [](size_t s) {
            return s != 1;
        })) {
        return {pad_type, pads_begin, pads_end};
    }
    for (size_t i = 0; i < num_spatial; ++i) {
        const auto& dim = kernel[i + 2];
        if (dim.is_dynamic()) {
            return {PadType::VALID, pads_begin, pads_end, true};
        }
        // Torch places the extra padding at the end, same as SAME_UPPER.
        const auto total = static_cast<std::ptrdiff_t>(dilations[i] * (dim.get_length() - 1));
        pads_begin[i] = total / 2;
        pads_end[i] = total - pads_begin[i];
    }
    return {PadType::EXPLICIT, pads_begin, pads_end};
}

Output<Node> apply_dynamic_same_padding(const NodeContext& context,
                                        const Output<Node>& input,
                                        const Output<Node>& weight,
                                        const Strides& dilations) {
    const auto spatial_dims = dilations.size();
    const auto weight_shape = context.mark_node(std::make_shared<v3::ShapeOf>(weight, element::i64));
    const auto starts = v0::Constant::create(element::i64, Shape{1}, {2});
    const auto stops = v0::Constant::create(element::i64, Shape{1}, {static_cast<int64_t>(2 + spatial_dims)});
    const auto steps = v0::Constant::create(element::i64, Shape{1}, {1});
    const auto kernel = context.mark_node(std::make_shared<v8::Slice>(weight_shape, starts, stops, steps));

    std::vector<int64_t> ones(spatial_dims, 1);
    std::vector<int64_t> divisors(spatial_dims, 2);
    std::vector<int64_t> dilation_values(dilations.begin(), dilations.end());
    const auto one = context.mark_node(v0::Constant::create(element::i64, Shape{spatial_dims}, ones));
    const auto dilation = context.mark_node(v0::Constant::create(element::i64, Shape{spatial_dims}, dilation_values));
    const auto kernel_minus_one = context.mark_node(std::make_shared<v1::Subtract>(kernel, one));
    const auto effective_padding = context.mark_node(std::make_shared<v1::Multiply>(kernel_minus_one, dilation));
    const auto divisor = context.mark_node(v0::Constant::create(element::i64, Shape{spatial_dims}, divisors));
    const auto pads_begin_spatial = context.mark_node(std::make_shared<v1::Divide>(effective_padding, divisor, false));
    const auto pads_end_spatial =
        context.mark_node(std::make_shared<v1::Subtract>(effective_padding, pads_begin_spatial));

    const auto no_padding = context.mark_node(v0::Constant::create(element::i64, Shape{2}, {0, 0}));
    const auto pads_begin =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{no_padding, pads_begin_spatial}, 0));
    const auto pads_end =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{no_padding, pads_end_spatial}, 0));
    const auto pad_value =
        context.mark_node(std::make_shared<v1::ConvertLike>(v0::Constant::create(element::f32, Shape{}, {0}), input));
    return context.mark_node(std::make_shared<v12::Pad>(input, pads_begin, pads_end, pad_value, PadMode::CONSTANT));
}

Output<Node> concat_list_construct(const Output<Node>& input) {
    if (auto seq_mark = ov::as_type_ptr<SequenceMark>(input.get_node_shared_ptr())) {
        auto list_inputs = seq_mark->input_values();
        OutputVector node_vector;
        auto zero = v0::Constant::create(element::i32, Shape{}, {0});
        for (size_t i = 0; i < list_inputs.size(); i++) {
            auto node = concat_list_construct(list_inputs[i]);
            auto unsqueezed_node = std::make_shared<v0::Unsqueeze>(node, zero);
            node_vector.push_back(unsqueezed_node);
        }
        return std::make_shared<v0::Concat>(node_vector, 0);
    }
    return input;
}

bool is_empty_list(const Output<Node>& input) {
    if (auto seq_mark = ov::as_type_ptr<SequenceMark>(input.get_node_shared_ptr())) {
        return seq_mark->empty();
    }
    return false;
}

namespace {
std::shared_ptr<PtFrameworkNode> create_fw_node_with_exception(const NodeContext& context,
                                                               const ov::OutputVector& inputs,
                                                               size_t num_outputs,
                                                               const std::string& exception_message,
                                                               bool skip_subgraphs = false) {
    auto fw_node = std::make_shared<PtFrameworkNode>(context.get_decoder(), inputs, num_outputs, false, skip_subgraphs);
    context.mark_node(fw_node);
    if (!exception_message.empty()) {
        auto attrs = fw_node->get_attrs();
        std::string message = "Exception happened during conversion of operation " + fw_node->get_friendly_name() +
                              " with schema " + context.get_schema() + '\n' + exception_message;
        attrs[PtFrameworkNode::failed_conversion_key] = std::move(message);
        fw_node->set_attrs(attrs);
    }
    return fw_node;
}
}  // namespace

OutputVector make_framework_node_ignore_bodies(const NodeContext& context, const std::string& exception) {
    auto fw_node =
        create_fw_node_with_exception(context, context.inputs(), context.get_output_size() + 1, exception, true);
    return fw_node->outputs();
}

OutputVector make_framework_node(const NodeContext& context, const std::string& exception) {
    auto schema = context.get_schema();
    // TODO: properly process schema to get the actual position of mutable input
    // Hack. Can indicate mutable inputs, but can it be reliable?
    if (schema.find('!') != std::string::npos) {
        // We create additional output for such nodes. It contains new tensor that represents input that was changed.
        auto fw_node =
            create_fw_node_with_exception(context, context.inputs(), context.get_output_size() + 1, exception);
        auto outputs = fw_node->outputs();
        // Usually mutated input index is 0, because it is usually "self" input, so we need to replace this tensor with
        // output we created.
        context.mutate_input(0, outputs.back());
        OPENVINO_DEBUG("Created node with mutated 0 input. Schema:", schema, "\n");
        // For simplification we do not expect such operations to have extra bodies
        FRONT_END_OP_CONVERSION_CHECK(context.get_decoder()->get_subgraph_size() == 0,
                                      "Mutable operation has subgraphs.");
        return outputs;
    }

    // Pay attention to subgraphs that may appear in the node
    std::map<size_t, ParameterVector> inputs_map;
    std::map<size_t, ResultVector> extra_outputs_map;
    std::set<size_t> input_idxs;  // initial inputs
    std::vector<std::shared_ptr<Model>> bodies;
    // We need to remember initial inputs to be able to find extra inputs to body that were created to propagate
    // external context
    size_t num_body_outs = 0;
    auto session = context.get_session();
    for (size_t i = 0; i < context.get_decoder()->get_subgraph_size(); ++i) {
        auto subgraph_decoder = context.get_decoder()->get_subgraph_decoder(i);
        auto inputs = subgraph_decoder->inputs();
        input_idxs.insert(inputs.begin(), inputs.end());
        auto body = context.convert_subgraph(i);
        bodies.push_back(body);
        for (const auto& param : body->get_parameters()) {
            auto input_idx = session->decode_tensor_name(param->output(0));
            inputs_map[input_idx].push_back(param);
        }
        const auto& body_outputs = subgraph_decoder->outputs();
        if (i == 0) {
            num_body_outs = body_outputs.size();
        } else {
            FRONT_END_OP_CONVERSION_CHECK(
                num_body_outs == body_outputs.size(),
                "Number of outputs of this body is different from number of outputs of first body");
        }
        // Some bodies may have mutated inputs which we need to propagate to external context
        auto body_results = body->get_results();
        for (size_t i = num_body_outs; i < body_results.size(); i++) {
            auto out_idx = session->decode_tensor_name(body_results[i]->input(0).get_source_output());
            FRONT_END_OP_CONVERSION_CHECK(extra_outputs_map.count(out_idx) == 0,
                                          "More than one body output with same tensor name.");
            extra_outputs_map[out_idx].push_back(body_results[i]);
        }
    }
    // Number of body outputs can be higher than number of pt node outputs, e.g. in case of loop first body output is
    // condition, we have to skip such outputs.
    auto num_skip_body_outputs =
        num_body_outs > context.get_output_size() ? num_body_outs - context.get_output_size() : 0;

    // We need to reduce number of outputs, because some outputs are outputs from body
    auto fw_node = create_fw_node_with_exception(context,
                                                 context.inputs(),
                                                 context.get_output_size() - num_body_outs + num_skip_body_outputs,
                                                 exception);
    fw_node->set_friendly_name(context.get_op_type());
    for (size_t i = 0; i < bodies.size(); ++i) {
        fw_node->set_function(static_cast<int>(i), bodies[i]);
    }

    // Connect inputs with external context
    for (const auto& input : inputs_map) {
        if (!input_idxs.count(input.first)) {
            auto external_output = context.get_tensor_from_model_or_create_input(input.first);
            fw_node->set_invariant_inputs(external_output, input.second);
        } else {
            auto external_output = context.get_tensor_from_model(input.first);
            if (external_output.get_node()) {
                fw_node->set_invariant_inputs(external_output, input.second);
            }
        }
    }
    OutputVector res(context.mark_node(fw_node)->outputs());
    if (fw_node->get_internal_subgraphs_size() > 0) {
        auto first_body_results = fw_node->get_function(0)->get_results();
        std::vector<ResultVector> outputs;
        for (size_t i = num_skip_body_outputs; i < num_body_outs; i++) {
            outputs.push_back({first_body_results[i]});
        }
        for (size_t i = 1; i < fw_node->get_internal_subgraphs_size(); i++) {
            auto current_body_results = fw_node->get_function(i)->get_results();
            for (size_t i = num_skip_body_outputs; i < num_body_outs; i++) {
                outputs[i].push_back(current_body_results[i]);
            }
        }
        for (const auto& res_vec : outputs) {
            res.push_back(fw_node->set_body_outputs(res_vec));
        }
    }
    // Propagate extra outputs to external context
    for (const auto& output : extra_outputs_map) {
        context.add_tensor_to_context(output.first, fw_node->set_body_outputs(output.second));
    }
    return res;
}

std::shared_ptr<ov::op::util::FrameworkNode> cast_fw_node(std::shared_ptr<Node> node, const std::string& type) {
    auto fw_node = ov::as_type_ptr<ov::op::util::FrameworkNode>(node);
    if (!fw_node) {
        return nullptr;
    }
    const auto& attrs = fw_node->get_attrs();
    if (attrs.find(PtFrameworkNode::op_type_key) == attrs.end() || attrs.at(PtFrameworkNode::op_type_key) != type) {
        return nullptr;
    }
    return fw_node;
}

std::shared_ptr<ov::op::util::FrameworkNode> cast_fw_node(std::shared_ptr<Node> node,
                                                          std::initializer_list<std::string> types) {
    auto fw_node = ov::as_type_ptr<ov::op::util::FrameworkNode>(node);
    if (!fw_node) {
        return nullptr;
    }
    const auto& attrs = fw_node->get_attrs();
    for (auto type : types) {
        if (attrs.find(PtFrameworkNode::op_type_key) != attrs.end() && attrs.at(PtFrameworkNode::op_type_key) == type) {
            return fw_node;
        }
    }
    return nullptr;
}

std::function<bool(const ov::Output<ov::Node>&)> fw_node_predicate(const std::initializer_list<std::string>& types) {
    const auto types_set = std::unordered_set<std::string>(types);
    return [types_set](const Output<Node>& arg) -> bool {
        auto fw_node = ov::as_type_ptr<ov::op::util::FrameworkNode>(arg.get_node_shared_ptr());
        if (!fw_node) {
            return false;
        }
        const auto& attrs = fw_node->get_attrs();
        const auto op_type = attrs.find(PtFrameworkNode::op_type_key);
        if (op_type == attrs.end()) {
            return false;
        }
        return std::find(types_set.begin(), types_set.end(), op_type->second) != types_set.end();
    };
}

std::shared_ptr<SequenceMark> make_list_construct(const ov::OutputVector& inputs) {
    return std::make_shared<SequenceMark>(inputs);
}

bool is_none_node(const Output<Node>& node) {
    if (const auto& fw_node_inp = ov::as_type_ptr<ov::op::util::FrameworkNode>(node.get_node_shared_ptr())) {
        const auto& attrs = fw_node_inp->get_attrs();
        if (attrs.find("none_value") != attrs.end()) {
            return true;
        }
    }
    return false;
}

Any simplified_type_interpret(Any type) {
    // Interpret Tensor[type] as just type
    // After applying of this interpretation we cannot distinguish true scalars (not tensors) and tensors with elements
    // of the same types
    if (type.is<type::Tensor>()) {
        const auto& tensor = type.as<type::Tensor>();
        if (tensor.element_type.is<element::Type>()) {
            return tensor.element_type;
        }
        // If tensor element type is Complex, return Complex
        if (tensor.element_type.is<type::Complex>()) {
            return tensor.element_type;
        }
    } else if (type.is<type::PyScalar>()) {
        const auto& scalar = type.as<type::PyScalar>();
        if (scalar.element_type.is<element::Type>()) {
            return scalar.element_type;
        }
    }

    return type;
}

bool is_python_scalar_input(const NodeContext& context, size_t index) {
    return context.get_input_type(index).is<type::PyScalar>();
}

std::string normalize_op_type(const std::string& op_type) {
    constexpr std::string_view fx_prefix = "aten.";
    if (op_type.compare(0, fx_prefix.size(), fx_prefix) != 0) {
        return op_type;
    }
    const auto overload = op_type.find('.', fx_prefix.size());
    if (overload == std::string::npos) {
        return op_type;
    }
    return "aten::" + op_type.substr(fx_prefix.size(), overload - fx_prefix.size());
}

void align_eltwise_input_types(const NodeContext& context,
                               Output<Node>& lhs,
                               Output<Node>& rhs,
                               const bool& is_lhs_python_scalar,
                               const bool& is_rhs_python_scalar) {
    auto lhs_complex = as_type_ptr<ComplexTypeMark>(lhs.get_node_shared_ptr());
    auto rhs_complex = as_type_ptr<ComplexTypeMark>(rhs.get_node_shared_ptr());
    if (lhs_complex) {
        lhs = lhs_complex->input_value(0);
    }
    if (rhs_complex) {
        rhs = rhs_complex->input_value(0);
    }

    const auto& lhs_type = lhs.get_element_type();
    const auto& rhs_type = rhs.get_element_type();
    auto const_0 = v0::Constant::create(element::i32, Shape{}, {1});
    auto const_1 = v0::Constant::create(element::i32, Shape{1}, {1});
    // Create temporary copy of lhs and rhs for ConvertPromoteTypes to not modify original nodes.
    ov::Output<ov::Node> tmp_lhs = lhs;
    ov::Output<ov::Node> tmp_rhs = rhs;
    // Python scalar has lower priority than any tensor with any dimension.
    // If only one input is PyScalar, replace it with const to mitigate issues with dynamic type caused by dynamic
    // shape.
    if (is_lhs_python_scalar && !is_rhs_python_scalar) {
        tmp_lhs = context.mark_node(std::make_shared<v1::ConvertLike>(const_0, lhs));
        tmp_rhs = context.mark_node(std::make_shared<v1::ConvertLike>(const_1, rhs));
    } else if (!is_lhs_python_scalar && is_rhs_python_scalar) {
        tmp_lhs = context.mark_node(std::make_shared<v1::ConvertLike>(const_1, lhs));
        tmp_rhs = context.mark_node(std::make_shared<v1::ConvertLike>(const_0, rhs));
    }

    auto at = context.mark_node(std::make_shared<v14::ConvertPromoteTypes>(tmp_lhs, tmp_rhs, true, true, element::f32));
    auto dst_type = at->get_output_element_type(0);
    if (dst_type.is_dynamic()) {
        // Add ConvertLike on original node to not remove changes to shape done to differentiate between tensors and
        // scalars.
        lhs = context.mark_node(std::make_shared<v1::ConvertLike>(lhs, at->output(0)));
        rhs = context.mark_node(std::make_shared<v1::ConvertLike>(rhs, at->output(1)));
    } else {
        // Cast to destination type
        if (dst_type != lhs_type) {
            lhs = context.mark_node(std::make_shared<v0::Convert>(lhs, dst_type));
        }
        if (dst_type != rhs_type) {
            rhs = context.mark_node(std::make_shared<v0::Convert>(rhs, dst_type));
        }
    }

    if (lhs_complex) {
        lhs = ComplexTypeMark::convert_like(context, lhs_complex, lhs);
    }
    if (rhs_complex) {
        rhs = ComplexTypeMark::convert_like(context, rhs_complex, rhs);
    }

    return;
}

void align_output_types(const NodeContext& context, OutputVector& outputs) {
    for (size_t i = 0; i < outputs.size(); i++) {
        auto dtype_any = context.get_output_type(i);
        if (dtype_any.is<element::Type>()) {
            auto dtype = dtype_any.as<element::Type>();
            if (dtype.is_static() && dtype != outputs[i].get_element_type()) {
                outputs[i] = context.mark_node(std::make_shared<v0::Convert>(outputs[i], dtype));
            }
        }
    }
}

Output<Node> try_constfold(const Output<Node>& x) {
    auto res = x;
    if (const auto x_const = ov::util::get_constant_from_source(x)) {
        res = x_const;
    }
    return res;
}

Output<Node> get_input_with_floating_type(const NodeContext& context, size_t idx) {
    auto x = context.get_input(static_cast<int>(idx));
    // This const only needed for type alignment
    auto dummy_const = context.mark_node(v0::Constant::create(element::f32, Shape({}), {0.5}))->output(0);
    align_eltwise_input_types(context, x, dummy_const, false, true);
    return x;
}

Output<Node> scalar_of_same_type(const NodeContext& context, const Output<Node>& like, double value) {
    auto constant = context.mark_node(v0::Constant::create(element::f64, Shape{}, {value}));
    return context.mark_node(std::make_shared<v1::ConvertLike>(constant, like));
}

element::Type get_input_element_type(const NodeContext& context, size_t idx) {
    auto type = context.get_input(static_cast<int>(idx)).get_element_type();
    if (type.is_dynamic()) {
        type = context.get_input_from_visible_context(idx).get_element_type();
    }
    if (type.is_dynamic()) {
        const auto decoded = simplified_type_interpret(context.get_input_type(idx));
        if (decoded.is<element::Type>()) {
            type = decoded.as<element::Type>();
        }
    }
    return type;
}

Output<Node> trunc_toward_zero(const NodeContext& context, const Output<Node>& x) {
    if (x.get_element_type().is_static() && x.get_element_type().is_integral_number()) {
        return x;
    }
    auto zero = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, x));
    auto is_negative = context.mark_node(std::make_shared<v1::Less>(x, zero));
    auto ceil = context.mark_node(std::make_shared<v0::Ceiling>(x));
    auto floor = context.mark_node(std::make_shared<v0::Floor>(x));
    return context.mark_node(std::make_shared<v1::Select>(is_negative, ceil, floor));
}

Output<Node> get_input_as_i32(const NodeContext& context, size_t idx) {
    auto x = context.get_input(static_cast<int>(idx));
    // Handle SequenceMark (list construct) - concatenate elements
    if (auto seq_mark = ov::as_type_ptr<SequenceMark>(x.get_node_shared_ptr())) {
        x = concat_list_construct(x);
    }
    if (x.get_element_type() != element::i32) {
        x = context.mark_node(std::make_shared<v0::Convert>(x, element::i32));
    }
    return x;
}

Output<Node> get_input_concat_if_list(const NodeContext& context, size_t idx) {
    auto x = context.get_input(static_cast<int>(idx));
    const auto& node = x.get_node_shared_ptr();

    // Check if input is a list that needs concatenation
    const bool is_sequence_mark = ov::as_type_ptr<SequenceMark>(node) != nullptr;
    const bool is_list_fw_node =
        context.get_input_type(idx).is<type::List>() && ov::as_type_ptr<ov::op::util::FrameworkNode>(node) != nullptr;

    if (is_sequence_mark || is_list_fw_node) {
        auto elems = get_list_as_outputs(x, true);
        if (elems.empty()) {
            return v0::Constant::create(element::i32, Shape{0}, std::vector<int>{});
        }
        OutputVector inputs;
        inputs.reserve(elems.size());
        for (const auto& elem : elems) {
            inputs.push_back(try_constfold(elem));
        }
        auto new_x = std::make_shared<v0::Concat>(inputs, 0);
        new_x->set_friendly_name(node->get_friendly_name());
        x = new_x;
    }

    if (const auto x_const = ov::util::get_constant_from_source(x)) {
        return x_const;
    }
    return x;
}

std::tuple<Output<Node>, Output<Node>> get_inputs_with_promoted_types(const NodeContext& context,
                                                                      size_t lhs_idx,
                                                                      size_t rhs_idx) {
    FRONT_END_OP_CONVERSION_CHECK(!context.input_is_none(lhs_idx) && !context.input_is_none(rhs_idx),
                                  "Input should not be None.");
    auto lhs = context.get_input(static_cast<int>(lhs_idx));
    auto rhs = context.get_input(static_cast<int>(rhs_idx));
    align_eltwise_input_types(context,
                              lhs,
                              rhs,
                              is_python_scalar_input(context, lhs_idx),
                              is_python_scalar_input(context, rhs_idx));
    return std::make_tuple(lhs, rhs);
}

std::deque<Output<Node>> get_list_as_outputs(const Output<Node>& start, bool unsqueeze_for_concat) {
    std::deque<Output<Node>> res;
    auto current_output = start;

    FRONT_END_OP_CONVERSION_CHECK(
        !ov::as_type_ptr<v5::Loop>(current_output.get_node_shared_ptr()),
        "List is concatenated using loop. This case should be handled by a specific transformation.");

    // Fast path: SequenceMark with get_sequence() handles SequenceInsert chains internally
    if (auto seq_mark = ov::as_type_ptr<SequenceMark>(current_output.get_node_shared_ptr())) {
        for (auto& elem : seq_mark->get_sequence()) {
            if (unsqueeze_for_concat) {
                elem = flatten_list_element_for_concat(elem);
            }
            res.push_back(elem);
        }
        return res;
    }

    // Legacy path: walk aten::append / aten::add FrameworkNodes
    while (const auto& fw_node = ov::as_type_ptr<ov::op::util::FrameworkNode>(current_output.get_node_shared_ptr())) {
        const auto& attrs = fw_node->get_attrs();
        const auto op_type_it = attrs.find(PtFrameworkNode::op_type_key);
        if (op_type_it == attrs.end()) {
            break;
        }

        const auto& op_type = op_type_it->second;
        if (op_type == "aten::append") {
            auto elem = fw_node->get_input_source_output(1);
            if (unsqueeze_for_concat) {
                elem = flatten_list_element_for_concat(elem);
            }
            res.push_front(elem);
        } else if (op_type == "aten::add") {
            // Insert at beginning because we're walking backward through the chain.
            // Elements from RHS list come before any elements appended after this add operation.
            auto&& rhs_list = get_list_as_outputs(fw_node->get_input_source_output(1), unsqueeze_for_concat);
            res.insert(res.begin(), rhs_list.begin(), rhs_list.end());
        } else {
            break;
        }
        current_output = fw_node->get_input_source_output(0);
    }

    // Check for SequenceMark at the end of chain - prepend its elements
    if (auto seq_mark = ov::as_type_ptr<SequenceMark>(current_output.get_node_shared_ptr())) {
        const auto& inputs = seq_mark->inputs();
        for (auto it = inputs.rbegin(); it != inputs.rend(); ++it) {
            auto elem = it->get_source_output();
            if (unsqueeze_for_concat) {
                elem = flatten_list_element_for_concat(elem);
            }
            res.push_front(elem);
        }
    } else {
        res.push_front(current_output);
    }
    return res;
}

void add_exception_to_fw_node(std::shared_ptr<Node> node, const std::string& msg) {
    if (auto fw_node = ov::as_type_ptr<PtFrameworkNode>(node)) {
        auto attrs = fw_node->get_attrs();
        attrs[PtFrameworkNode::failed_conversion_key] = msg;
        fw_node->set_attrs(attrs);
    }
}

void copy_runtime_info_and_name(const std::shared_ptr<Node>& from,
                                ov::NodeVector to,
                                const ov::NodeVector& additional_rt_info_src) {
    if (to.size() == 1) {
        // We do 1 to 1 matching, no need to process names, just inherit initial name
        to[0]->set_friendly_name(from->get_friendly_name());
    } else {
        std::unordered_set<std::string> unique_names;
        size_t idx = 0;
        for (auto& op : to) {
            auto new_name = from->get_friendly_name() + '/' + op->get_type_name();
            if (unique_names.count(new_name)) {
                new_name += '_' + std::to_string(idx++);
            } else {
                unique_names.insert(new_name);
            }
            op->set_friendly_name(std::move(new_name));
        }
    }
    copy_runtime_info(from, to);
    if (!additional_rt_info_src.empty())
        copy_runtime_info(additional_rt_info_src, to);
}

// helper ops
Output<Node> masked_fill(ov::pass::NodeRegistry& rg,
                         const Output<Node>& data,
                         const Output<Node>& mask,
                         const Output<Node>& value) {
    auto _value = rg.make<v1::ConvertLike>(value, data);
    auto bool_mask = rg.make<v0::Convert>(mask, element::boolean);
    return rg.make<v1::Select>(bool_mask, _value, data);
}

Output<Node> masked_select(const NodeContext& context, const Output<Node>& data, const Output<Node>& mask) {
    auto input_order = context.mark_node(v0::Constant::create(element::i32, Shape{2}, {1, 0}));
    const auto& data_pshape = data.get_partial_shape();
    if (data_pshape.is_static() && data_pshape.rank().get_length() > 0 && data_pshape == mask.get_partial_shape()) {
        // shapes are known to be equal, no broadcasting needed
        auto nonzero = context.mark_node(std::make_shared<v3::NonZero>(mask));
        auto masked_id = context.mark_node(std::make_shared<v1::Transpose>(nonzero, input_order));
        return context.mark_node(std::make_shared<v8::GatherND>(data, masked_id));
    }
    // data and mask only need to be broadcastable, so expand both to their common shape
    auto mask_shape = context.mark_node(std::make_shared<v3::ShapeOf>(mask, element::i32));
    auto expanded_data =
        context.mark_node(std::make_shared<v3::Broadcast>(data, mask_shape, BroadcastType::BIDIRECTIONAL));
    auto data_shape = context.mark_node(std::make_shared<v3::ShapeOf>(expanded_data, element::i32));
    auto expanded_mask =
        context.mark_node(std::make_shared<v3::Broadcast>(mask, data_shape, BroadcastType::BIDIRECTIONAL));
    // flatten to 1D: keeps row-major order and supports 0-d inputs, GatherND needs data of rank >= 1
    auto minus_one = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {-1}));
    auto flat_data = context.mark_node(std::make_shared<v1::Reshape>(expanded_data, minus_one, false));
    auto flat_mask = context.mark_node(std::make_shared<v1::Reshape>(expanded_mask, minus_one, false));
    auto nonzero = context.mark_node(std::make_shared<v3::NonZero>(flat_mask));
    auto masked_id = context.mark_node(std::make_shared<v1::Transpose>(nonzero, input_order));
    return context.mark_node(std::make_shared<v8::GatherND>(flat_data, masked_id));
}

std::pair<Output<Node>, Output<Node>> build_multi_head_attention(const NodeContext& context,
                                                                 const Output<Node>& query,
                                                                 const Output<Node>& key,
                                                                 const Output<Node>& value,
                                                                 const Output<Node>& embed_dim,
                                                                 const Output<Node>& num_heads,
                                                                 const Output<Node>& qkv_weight,
                                                                 const Output<Node>& qkv_bias,
                                                                 const Output<Node>& proj_weight,
                                                                 const Output<Node>& proj_bias,
                                                                 const Output<Node>& attn_mask,
                                                                 int64_t mask_type,
                                                                 bool need_weights,
                                                                 bool average_weights) {
    const auto neg_one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));
    const auto zero_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {0}));
    const auto one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    const auto two_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {2}));
    const auto three_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {3}));

    const auto embed_dim_i64 = context.mark_node(std::make_shared<v0::Convert>(embed_dim, element::i64));
    const auto num_heads_i64 = context.mark_node(std::make_shared<v0::Convert>(num_heads, element::i64));
    const auto embed_dim_1d = context.mark_node(std::make_shared<v0::Unsqueeze>(embed_dim_i64, zero_1d));
    const auto heads_1d = context.mark_node(std::make_shared<v0::Unsqueeze>(num_heads_i64, zero_1d));
    const auto embed_dim_2x = context.mark_node(std::make_shared<v1::Multiply>(embed_dim_1d, two_1d));
    const auto embed_dim_3x = context.mark_node(std::make_shared<v1::Multiply>(embed_dim_1d, three_1d));

    // Zeros keep the batch and the sequence dimensions of the input, so no ShapeOf is needed.
    const auto to_heads_shape =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{zero_1d, zero_1d, heads_1d, neg_one_1d}, 0));
    const auto from_heads_shape =
        context.mark_node(std::make_shared<v0::Constant>(element::i64, Shape{3}, std::vector<int64_t>{0, 0, -1}));
    const auto heads_perm =
        context.mark_node(std::make_shared<v0::Constant>(element::i64, Shape{4}, std::vector<int64_t>{0, 2, 1, 3}));

    // Slices the packed projection, applies it and splits the result into heads:
    // [batch, sequence, embed_dim] -> [batch, heads, sequence, embed_dim / heads]
    const auto project = [&](const Output<Node>& x, const Output<Node>& begin, const Output<Node>& end) {
        const auto weight = context.mark_node(std::make_shared<v8::Slice>(qkv_weight, begin, end, one_1d, zero_1d));
        const auto bias = context.mark_node(std::make_shared<v8::Slice>(qkv_bias, begin, end, one_1d, zero_1d));
        Output<Node> res = context.mark_node(std::make_shared<v0::MatMul>(x, weight, false, true));
        res = context.mark_node(std::make_shared<v1::Add>(res, bias));
        res = context.mark_node(std::make_shared<v1::Reshape>(res, to_heads_shape, true));
        return context.mark_node(std::make_shared<v1::Transpose>(res, heads_perm));
    };

    const auto q = project(query, zero_1d, embed_dim_1d);
    const auto k = project(key, embed_dim_1d, embed_dim_2x);
    const auto v = project(value, embed_dim_2x, embed_dim_3x);

    Output<Node> mask = attn_mask;
    if (mask.get_node_shared_ptr() && mask_type == 1) {
        // Key padding mask of shape [batch, sequence] has to be made broadcastable to the attention
        // weights shape [batch, heads, sequence, sequence].
        const auto axes = context.mark_node(v0::Constant::create(element::i64, Shape{2}, {1, 2}));
        mask = context.mark_node(std::make_shared<v0::Unsqueeze>(mask, axes));
    }
    const bool mask_is_boolean = mask.get_node_shared_ptr() && mask.get_element_type() == element::boolean;
    if (mask.get_node_shared_ptr() && !mask_is_boolean) {
        // Any non-boolean mask is additive and has to share the element type with the attention weights.
        mask = context.mark_node(std::make_shared<v1::ConvertLike>(mask, q));
    }

    Output<Node> attention;
    Output<Node> weights;
    if (need_weights) {
        // ScaledDotProductAttention does not expose the attention weights, so it is decomposed here.
        const auto head_dim = context.mark_node(std::make_shared<v1::Divide>(embed_dim_i64, num_heads_i64, true));
        const auto scale_one = context.mark_node(std::make_shared<v1::ConvertLike>(one_1d, q));
        const auto scale_dim = context.mark_node(std::make_shared<v1::ConvertLike>(head_dim, q));
        const auto scale_dim_sqrt = context.mark_node(std::make_shared<v0::Sqrt>(scale_dim));
        const auto scale = context.mark_node(std::make_shared<v1::Divide>(scale_one, scale_dim_sqrt));

        const auto qk = context.mark_node(std::make_shared<v0::MatMul>(q, k, false, true));
        weights = context.mark_node(std::make_shared<v1::Multiply>(qk, scale));
        if (mask_is_boolean) {
            const auto minus_inf = context.mark_node(
                v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()}));
            const auto minus_inf_conv = context.mark_node(std::make_shared<v1::ConvertLike>(minus_inf, weights));
            weights = context.mark_node(std::make_shared<v1::Select>(mask, minus_inf_conv, weights));
        } else if (mask.get_node_shared_ptr()) {
            weights = context.mark_node(std::make_shared<v1::Add>(weights, mask));
        }
        weights = context.mark_node(std::make_shared<v8::Softmax>(weights, -1));
        attention = context.mark_node(std::make_shared<v0::MatMul>(weights, v));
        if (average_weights) {
            weights = context.mark_node(std::make_shared<v1::ReduceMean>(weights, one_1d, false));
        }
    } else {
        OutputVector sdpa_inputs{q, k, v};
        if (mask.get_node_shared_ptr()) {
            // A boolean mask marks the positions to exclude in PyTorch and the positions to keep in
            // ScaledDotProductAttention.
            sdpa_inputs.push_back(mask_is_boolean ? context.mark_node(std::make_shared<v1::LogicalNot>(mask)) : mask);
        }
        // The default ScaledDotProductAttention scale is 1 / sqrt(embed_dim / heads), same as PyTorch uses.
        attention = context.mark_node(std::make_shared<v13::ScaledDotProductAttention>(sdpa_inputs, false));
    }

    // [batch, heads, sequence, embed_dim / heads] -> [batch, sequence, embed_dim]
    Output<Node> res = context.mark_node(std::make_shared<v1::Transpose>(attention, heads_perm));
    res = context.mark_node(std::make_shared<v1::Reshape>(res, from_heads_shape, true));
    res = context.mark_node(std::make_shared<v0::MatMul>(res, proj_weight, false, true));
    res = context.mark_node(std::make_shared<v1::Add>(res, proj_bias));
    return {res, weights};
}

OutputVector build_static_max_pool(ov::pass::NodeRegistry& rg,
                                   Output<Node> input,
                                   int dims,
                                   bool return_indices,
                                   const Shape& kernel,
                                   const Strides& strides,
                                   const Shape& pads,
                                   const Strides& dilations,
                                   RoundingType rounding_type) {
    auto input_shape = rg.make<v3::ShapeOf>(input);

    auto const_0 = rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{0});
    auto const_1 = rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{1});
    bool is_static = input.get_partial_shape().rank().is_static();
    bool no_batch_dim = is_static && input.get_partial_shape().rank().get_length() == dims + 1;

    if (is_static) {
        if (no_batch_dim) {
            input = rg.make<v0::Unsqueeze>(input, const_0);
        }
    } else {
        input = rg.make<v0::Unsqueeze>(input, const_0);
        auto unsqueeze_shape = rg.make<v3::ShapeOf>(input);
        auto rank = rg.make<v0::ShapeOf>(unsqueeze_shape);
        auto end_index = rg.make<v1::Add>(rank, const_1);
        auto start_index = rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{-dims - 2});
        auto reshape_pattern = rg.make<v8::Slice>(unsqueeze_shape, start_index, end_index, const_1, const_0);
        input = rg.make<v1::Reshape>(input, reshape_pattern, true);
    }

    auto res = rg.make<
        v14::MaxPool>(input, strides, dilations, pads, pads, kernel, rounding_type, PadType::EXPLICIT, element::i64, 2);
    if (is_static) {
        if (no_batch_dim) {
            if (return_indices) {
                auto out1 = res->output(0);
                auto out2 = res->output(1);
                out1 = rg.make<v0::Squeeze>(out1, const_0);
                out2 = rg.make<v0::Squeeze>(out2, const_0);
                return {out1, out2};
            } else {
                auto squeezed = rg.make<v0::Squeeze>(res, const_0);
                return {squeezed};
            }
        } else {
            if (return_indices) {
                return {res->output(0), res->output(1)};
            } else {
                return {res};
            }
        }

    } else {
        auto pooled_output_shape = rg.make<v3::ShapeOf>(res);

        auto start_index_input = rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{-dims});
        auto slice_input_shape = rg.make<v8::Slice>(input_shape, const_0, start_index_input, const_1, const_0);

        auto start_index_pooled = rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{-dims});
        auto end_index_pooled = rg.make<v0::Constant>(element::i64, Shape{1}, std::vector<int64_t>{2 + dims});
        auto slice_pooled_output_shape =
            rg.make<v8::Slice>(pooled_output_shape, start_index_pooled, end_index_pooled, const_1, const_0);

        auto concat_shape = rg.make<v0::Concat>(OutputVector{slice_input_shape, slice_pooled_output_shape}, 0);
        if (return_indices) {
            auto out1 = res->output(0);
            auto out2 = res->output(1);
            out1 = rg.make<v1::Reshape>(out1, concat_shape, true);
            out2 = rg.make<v1::Reshape>(out2, concat_shape, true);
            return {out1, out2};
        } else {
            auto reshaped = rg.make<v1::Reshape>(res, concat_shape, true);
            return {reshaped};
        }
    }
}

OutputVector build_meshgrid(ov::pass::NodeRegistry& rg, OutputVector inputs, const std::string& indexing) {
    const bool xy = indexing == "xy" && inputs.size() >= 2;
    if (xy) {
        std::swap(inputs[0], inputs[1]);
    }
    NodeVector cat_shapes;
    NodeVector reshapes;
    auto const_neg_1 = v0::Constant::create(element::i32, Shape{1}, {-1});
    auto const_1 = v0::Constant::create(element::i32, Shape{1}, {1});
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto reshaped_input = rg.make<v1::Reshape>(inputs[i], const_neg_1, false);
        auto shape = rg.make<v3::ShapeOf>(reshaped_input, element::i32);
        cat_shapes.push_back(shape);
        NodeVector cat_inputs(inputs.size(), const_1);
        cat_inputs[i] = shape;
        auto input_cat = rg.make<v0::Concat>(cat_inputs, 0);
        reshapes.push_back(rg.make<v1::Reshape>(reshaped_input, input_cat, false));
    }
    auto cat = rg.make<v0::Concat>(cat_shapes, 0);
    OutputVector outputs;
    for (const auto& reshape : reshapes) {
        outputs.push_back(rg.make<v3::Broadcast>(reshape, cat, ov::op::BroadcastType::BIDIRECTIONAL));
    }
    if (xy) {
        std::swap(outputs[0], outputs[1]);
    }
    return outputs;
}

Output<Node> flatten(ov::pass::NodeRegistry& rg, const Output<Node>& value, size_t axis) {
    // First dimension of output tensor is the product of [d_0, ... d_{axis-1}] dimensions of
    // input tensor. The last dimension is the product of the rest of input tensor dimensions:
    // [d_{axis}, ..., d_n]
    Output<Node> output_shape;
    if (axis == 0) {
        output_shape = v0::Constant::create(element::i32, Shape{2}, {1, -1});
    } else if (axis == 1) {
        output_shape = v0::Constant::create(element::i32, Shape{2}, {0, -1});
    } else {
        const auto value_shape = rg.make<v3::ShapeOf>(value, element::i32);
        const auto value_rank = rg.make<v3::ShapeOf>(value_shape, element::i32);
        const auto axis_node = v0::Constant::create(element::i32, Shape{1}, {axis});
        auto start = v0::Constant::create(element::i32, Shape{1}, {0});
        auto step = v0::Constant::create(element::i32, Shape{1}, {1});
        const auto first_part_dims = rg.make<v8::Slice>(value_shape, start, axis_node, step);
        auto zero = v0::Constant::create(element::i32, {}, {0});
        auto first_part_dims_length = rg.make<v1::ReduceProd>(first_part_dims, zero, true);

        auto remaining_part_length = v0::Constant::create(element::i32, {1}, {-1});

        output_shape = rg.make<v0::Concat>(OutputVector{first_part_dims_length, remaining_part_length}, 0);
    }
    return rg.make<v1::Reshape>(value, output_shape, true);
}

namespace {
// Checks whether the values are positions found by NonZero, which are never negative. Only i32 and i64 values are
// followed, because a conversion to a smaller type can make a position negative: 128 becomes -128 in i8.
bool is_non_zero_result(Output<Node> value) {
    while (ov::is_type_any_of<v0::Convert, v0::Squeeze, v1::Split>(value.get_node_shared_ptr())) {
        if (value.get_element_type() != element::i32 && value.get_element_type() != element::i64) {
            return false;
        }
        value = value.get_node_shared_ptr()->input_value(0);
    }
    return ov::is_type<v3::NonZero>(value.get_node_shared_ptr());
}
}  // namespace

bool index_tensor_on_list(ov::pass::NodeRegistry& rg,
                          const Output<Node>& data,
                          const ov::OutputVector& indices,
                          const ov::Rank& rank,
                          Output<Node>& new_output,
                          bool& use_input_as_output) {
    // Multiple tensors as indices. Each tensor could either be
    //   1. prim::Constant()
    //           representing ":" in python indexing. E.g. tensor[:, :]
    //   2. prim::Constant[value=...] or tensor output
    //           representing advanced indexing. E.g. tensor[[0, 1], [2, 0]].
    // For more info on advanced indexing,
    // check https://docs.scipy.org/doc/numpy/reference/arrays.indexing.html#advanced-indexing

    // Consider a general case of
    //       t: [x_1, y_1, y_2, ..., x_m, ..., y_n]
    // where t is a tensor of rank m+n, {x_i} are axes where tensor index is provided, and {y_i} are axes for
    // ":". Same results can be achieved through transposing t into
    //       t: [x_1, x_2, ..., x_m, y_1, y_2, ..., y_n]
    // and use gather
    //       t: [x_1 * x_2 * ... * x_m, y_1 * y_2 * ... * y_n]
    //       tensor index = \sum_{i=1}^m (ind_i * \prod_{j=i+1}^m (x_j))
    // After gather, reshape and transpose back.
    std::vector<size_t> advanced_ids;
    std::vector<bool> is_masked_bool;
    OutputVector masked_indices;
    // for case when index is bool e.g. x[x>0], replace index with non_zero
    for (size_t i = 0; i < indices.size(); ++i) {
        // skip dimensions where index is None
        bool is_none = false;
        if (!indices[i].get_node_shared_ptr()) {
            is_none = true;
        }
        if (auto const_input = cast_fw_node(indices[i].get_node_shared_ptr(), "prim::Constant")) {
            const auto& attrs = const_input->get_attrs();
            if (attrs.find("none_value") != attrs.end()) {
                is_none = true;
            }
        }
        if (is_none) {
            masked_indices.push_back(indices[i]);
            is_masked_bool.push_back(false);
            continue;
        }
        auto id_dtype = indices[i].get_element_type();
        if (id_dtype == element::boolean || id_dtype == element::u8) {
            auto idx = rg.make<v0::Convert>(indices[i], element::u8);
            auto nonzero = rg.make<v3::NonZero>(idx);
            Output<Node> masked_id;
            if (indices.size() == 1) {
                auto input_order = rg.make<v0::Constant>(element::i32, Shape{2}, std::vector<int32_t>{1, 0});
                masked_id = rg.make<v1::Transpose>(nonzero, input_order);
            } else {
                auto zero_const = rg.make<v0::Constant>(element::i32, Shape{1}, 0);
                masked_id = rg.make<v0::Squeeze>(nonzero, zero_const);
            }
            masked_indices.push_back(masked_id);
            is_masked_bool.push_back(true);
        } else {
            masked_indices.push_back(indices[i]);
            is_masked_bool.push_back(false);
        }
        advanced_ids.push_back(i);
    }

    // all indices prim::Constant(None), return input as is
    if (advanced_ids.size() == 0) {
        new_output = data;
        use_input_as_output = true;
        return true;
    }
    // perform gather for single element case
    if (advanced_ids.size() == 1 && advanced_ids[0] == 0) {
        auto index = masked_indices[advanced_ids[0]];
        if (is_masked_bool[advanced_ids[0]]) {
            auto gather = rg.make<v8::GatherND>(data, index);
            new_output = gather->output(0);
            use_input_as_output = false;
            return true;
        }
        index = rg.make<v0::Convert>(index, element::i32);
        auto dim = rg.make<v0::Constant>(element::i32, Shape{}, static_cast<int32_t>(advanced_ids[0]));
        auto gather = rg.make<v8::Gather>(data, index, dim);
        new_output = gather->output(0);
        use_input_as_output = false;
        return true;
    }
    // index transformation supports only tensors with static rank
    if (rank.is_dynamic()) {
        return false;
    }
    auto adv_idx_count = advanced_ids.size();
    auto input_shape = rg.make<v3::ShapeOf>(data, element::i32);
    auto zero = rg.make<v0::Constant>(element::i32, Shape{}, 0);
    auto input_dims = rg.make<v1::Split>(input_shape, zero, rank.get_length());
    const auto first_advanced_axis = advanced_ids.front();
    const bool trailing_integer_indices = advanced_ids.back() == static_cast<size_t>(rank.get_length() - 1) &&
                                          advanced_ids.size() == rank.get_length() - first_advanced_axis &&
                                          std::none_of(is_masked_bool.begin(), is_masked_bool.end(), [](bool masked) {
                                              return masked;
                                          });
    if (trailing_integer_indices) {
        // Gather selected spatial positions before materializing a dense transpose.
        Output<Node> linear_index = zero;
        Output<Node> valid_indices = rg.make<v0::Constant>(element::boolean, Shape{}, true);
        for (auto axis : advanced_ids) {
            auto index = rg.make<v0::Convert>(masked_indices[axis], element::i32);
            const auto dimension = rg.make<v0::Squeeze>(input_dims->output(axis), zero);
            const auto negative = rg.make<v1::Less>(index, zero);
            const auto normalized = rg.make<v1::Select>(negative, rg.make<v1::Add>(index, dimension), index);
            const auto valid_axis = rg.make<v1::LogicalAnd>(rg.make<v1::GreaterEqual>(normalized, zero),
                                                            rg.make<v1::Less>(normalized, dimension));
            valid_indices = rg.make<v1::LogicalAnd>(valid_indices, valid_axis);
            linear_index = rg.make<v1::Add>(rg.make<v1::Multiply>(linear_index, dimension), normalized);
        }
        linear_index = rg.make<v1::Select>(valid_indices, linear_index, zero);
        auto first_axis = rg.make<v0::Constant>(element::i32, Shape{1}, first_advanced_axis);
        auto start = rg.make<v0::Constant>(element::i32, Shape{1}, 0);
        auto step = rg.make<v0::Constant>(element::i32, Shape{1}, 1);
        auto prefix_shape = rg.make<v8::Slice>(input_shape, start, first_axis, step);
        auto minus_one = rg.make<v0::Constant>(element::i32, Shape{1}, -1);
        auto flat_shape = rg.make<v0::Concat>(OutputVector{prefix_shape, minus_one}, 0);
        auto flattened = rg.make<v1::Reshape>(data, flat_shape, false);
        auto gather_axis = rg.make<v0::Constant>(element::i32, Shape{}, first_advanced_axis);
        const auto gathered = rg.make<v8::Gather>(flattened, linear_index, gather_axis);
        if (first_advanced_axis > 0) {
            std::vector<int32_t> axes(first_advanced_axis);
            std::iota(axes.begin(), axes.end(), 0);
            const auto prefix_axes = rg.make<v0::Constant>(element::i32, Shape{axes.size()}, axes);
            valid_indices = rg.make<v0::Unsqueeze>(valid_indices, prefix_axes);
        }
        const auto output_zero = rg.make<v1::ConvertLike>(zero, data);
        new_output = rg.make<v1::Select>(valid_indices, gathered, output_zero);
        use_input_as_output = false;
        return true;
    }
    std::vector<size_t> non_used_dims;
    for (auto i = 0; i < rank.get_length(); i++) {
        if (std::find(advanced_ids.begin(), advanced_ids.end(), i) == advanced_ids.end()) {
            non_used_dims.push_back(i);
        }
    }
    std::vector<size_t> permutation_dims;
    permutation_dims.insert(permutation_dims.end(), advanced_ids.begin(), advanced_ids.end());
    permutation_dims.insert(permutation_dims.end(), non_used_dims.begin(), non_used_dims.end());
    auto transpose_dims = rg.make<v0::Constant>(element::i32, Shape{permutation_dims.size()}, permutation_dims);
    auto transposed_input = rg.make<v1::Transpose>(data, transpose_dims);
    auto flatten_input = flatten(rg, transposed_input, adv_idx_count);
    // The indexed axes are flattened into one axis, so a negative index of an inner axis would move to another position
    // of the outer axes. A negative index of the outermost axis stays correct, because Gather wraps it.
    // Indices that cannot be negative are used as they are, because transformations such as FuseMOE match that graph.
    const auto get_non_negative_index = [&](size_t axis) -> Output<Node> {
        const auto index = rg.make<v0::Convert>(masked_indices[axis], element::i32);
        if (axis == first_advanced_axis || is_non_zero_result(masked_indices[axis])) {
            return index;
        }
        if (const auto constant = ov::as_type_ptr<v0::Constant>(masked_indices[axis].get_node_shared_ptr())) {
            const auto values = constant->cast_vector<int64_t>();
            if (std::all_of(values.begin(), values.end(), [](int64_t value) {
                    return value >= 0;
                })) {
                return index;
            }
        }
        const auto dimension = rg.make<v0::Squeeze>(input_dims->output(axis), zero);
        const auto is_negative = rg.make<v1::Less>(index, zero);
        const auto wrapped_index = rg.make<v1::Add>(index, dimension);
        return rg.make<v1::Select>(is_negative, wrapped_index, index);
    };
    auto cum_adv_index = get_non_negative_index(advanced_ids[adv_idx_count - 1]);
    auto multiplier = input_dims->output(advanced_ids[adv_idx_count - 1]);
    for (int i = static_cast<int>(adv_idx_count) - 2; i > -1; i--) {
        auto input_id = advanced_ids[i];
        auto m_idx = get_non_negative_index(input_id);
        auto adv_index = rg.make<v1::Multiply>(m_idx, multiplier);
        cum_adv_index = rg.make<v1::Add>(cum_adv_index, adv_index);
        multiplier = rg.make<v1::Multiply>(multiplier, input_dims->output(input_id));
    }
    if (adv_idx_count > 1 && std::all_of(advanced_ids.begin(), advanced_ids.end(), [&](size_t id) {
            return masked_indices[id].get_partial_shape().rank() == 0;
        })) {
        cum_adv_index = rg.make<v0::Squeeze>(cum_adv_index, zero);
    }
    std::shared_ptr<Node> gather = rg.make<v8::Gather>(flatten_input, cum_adv_index, zero);
    OutputVector concat_dims;
    // check if all advanced indices are consecutive.
    std::vector<size_t> consequence_dims;
    auto cum_adv_index_shape_tensor = rg.make<v3::ShapeOf>(cum_adv_index, element::i32);
    for (size_t i = advanced_ids[0]; i <= advanced_ids[advanced_ids.size() - 1]; i++) {
        consequence_dims.push_back(i);
    }
    // unfold regular index axes
    if (advanced_ids == consequence_dims) {
        OutputVector folded_adv_idx_shape_vector;
        auto minus_one = rg.make<v0::Constant>(element::i32, Shape{1}, -1);
        folded_adv_idx_shape_vector.push_back(minus_one);
        for (auto i : non_used_dims) {
            folded_adv_idx_shape_vector.push_back(input_dims->output(i));
        }
        auto folded_adv_idx_shape = rg.make<v0::Concat>(folded_adv_idx_shape_vector, 0);
        gather = rg.make<v1::Reshape>(gather, folded_adv_idx_shape, false);
        std::vector<size_t> adv_idx_permute;
        for (size_t i = 1; i < advanced_ids[0] + 1; i++) {
            adv_idx_permute.push_back(i);
        }
        adv_idx_permute.push_back(0);
        for (size_t i = advanced_ids[0] + 1; i < (rank.get_length() - adv_idx_count + 1); i++) {
            adv_idx_permute.push_back(i);
        }
        // Transpose folded advanced indexed axis to its original location.
        auto permute_indices = rg.make<v0::Constant>(element::i32, Shape{adv_idx_permute.size()}, adv_idx_permute);
        gather = rg.make<v1::Transpose>(gather, permute_indices);
        // unfold advanced index axes
        for (size_t i = 0; i < advanced_ids[0]; i++) {
            concat_dims.push_back(input_dims->output(i));
        }
        concat_dims.push_back(cum_adv_index_shape_tensor);
        for (auto i : non_used_dims) {
            if (i < advanced_ids[0]) {
                continue;
            }
            concat_dims.push_back(input_dims->output(i));
        }

    } else {
        concat_dims.push_back(cum_adv_index_shape_tensor);
        for (auto i : non_used_dims) {
            concat_dims.push_back(input_dims->output(i));
        }
    }
    auto final_shape = rg.make<v0::Concat>(concat_dims, 0);
    gather = rg.make<v1::Reshape>(gather, final_shape, false);
    new_output = gather->output(0);
    use_input_as_output = false;
    return true;
}

Output<Node> get_complex_shape(const NodeContext& context, const Output<Node>& complex_input) {
    auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(complex_input, element::i32));

    auto zero = v0::Constant::create(element::i32, Shape{1}, {0});
    auto stop = v0::Constant::create(element::i32, Shape{1}, {-1});
    auto step = v0::Constant::create(element::i32, Shape{1}, {1});
    // Removing last dim from shape
    return context.mark_node(std::make_shared<v8::Slice>(input_shape, zero, stop, step, zero));
}

std::pair<Output<Node>, std::shared_ptr<ComplexTypeMark>> unwrap_complex(const Output<Node>& input) {
    auto complex = as_type_ptr<ComplexTypeMark>(input.get_node_shared_ptr());
    if (complex) {
        return {complex->get_input_source_output(0), complex};
    }
    return {input, nullptr};
}

Output<Node> wrap_complex(const NodeContext& context,
                          const Output<Node>& result,
                          const std::shared_ptr<ComplexTypeMark>& complex) {
    if (complex) {
        return context.mark_node(std::make_shared<ComplexTypeMark>(result, complex->get_complex_part_type()));
    }
    return result;
}

OutputVector wrap_complex(const NodeContext& context,
                          const OutputVector& results,
                          const std::shared_ptr<ComplexTypeMark>& complex) {
    if (complex) {
        OutputVector wrapped;
        wrapped.reserve(results.size());
        for (const auto& r : results) {
            wrapped.push_back(
                context.mark_node(std::make_shared<ComplexTypeMark>(r, complex->get_complex_part_type())));
        }
        return wrapped;
    }
    return results;
}

std::shared_ptr<ov::op::v0::Parameter> make_tagged_parameter(const NodeContext& context,
                                                             const std::string& tag,
                                                             const element::Type& et,
                                                             const PartialShape& ps) {
    auto param = std::make_shared<v0::Parameter>(et, ps);
    param->set_friendly_name(tag);
    param->output(0).set_names({tag});
    // Register so the final Model::check_all_parameters_registered passes.
    context.add_external_parameter(param);
    return param;
}

std::shared_ptr<ov::op::v0::Parameter> get_or_make_shared_pa_param(const NodeContext& context,
                                                                   const std::string& tag,
                                                                   const element::Type& et,
                                                                   const PartialShape& ps) {
    auto* session = context.get_session();
    if (session) {
        const auto& shared_params = session->get_vllm_paged_attention_state().shared_params;
        auto it = shared_params.find(tag);
        if (it != shared_params.end()) {
            return it->second;
        }
    }
    auto param = make_tagged_parameter(context, tag, et, ps);
    if (session) {
        session->get_vllm_paged_attention_state().shared_params[tag] = param;
    }
    return param;
}

}  // namespace ov::frontend::pytorch
