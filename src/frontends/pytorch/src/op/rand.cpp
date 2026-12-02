// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include <cmath>
#include <random>
#include <string>

#include "openvino/frontend/common/random_normal_helper.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/random_uniform.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sqrt.hpp"
#include "pt_framework_node.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
OutputVector make_random_normal(const NodeContext& context,
                                const Output<Node>& sizes,
                                element::Type target_type,
                                const Output<Node>& scale_const,
                                const Output<Node>& mean_const) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> distrib(0.0f, 9999.0f);
    float seed = distrib(gen);

    pass::NodeRegistry registry;
    auto res = ov::frontend::make_random_normal(registry, sizes, target_type, mean_const, scale_const, seed);
    context.mark_nodes(registry.get());
    return res;
}

// Largest value below 1 representable in the type, so that rounding never produces 1.
float max_below_one(element::Type type) {
    if (type == element::f16)
        return 1.0f - 0x1p-11f;
    if (type == element::bf16)
        return 1.0f - 0x1p-8f;
    return std::nextafter(1.0f, 0.0f);
}

OutputVector translate_random_fx(const NodeContext& context, bool like, bool normal) {
    num_inputs_check(context, 1, 1);
    auto input = context.get_input(0);
    auto sizes = input;
    if (like) {
        sizes = context.mark_node(std::make_shared<v3::ShapeOf>(input, element::i32));
    } else {
        if (context.get_input_type(0).is<type::List>()) {
            sizes = concat_list_construct(sizes);
        }
        sizes = context.mark_node(std::make_shared<v0::Convert>(sizes, element::i32));
    }
    const auto sizes_shape = sizes.get_partial_shape();
    const bool may_be_scalar =
        sizes_shape.rank().is_dynamic() || sizes_shape.rank().get_length() != 1 || sizes_shape[0].get_min_length() == 0;
    auto generation_sizes = sizes;
    if (may_be_scalar) {
        // Generate scalar samples as one-element tensors, then restore the requested shape.
        auto one = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {1}));
        generation_sizes = context.mark_node(std::make_shared<v0::Concat>(OutputVector{sizes, one}, 0));
    }

    auto dtype = element::dynamic;
    const auto dtype_attr = context.get_attribute_as_any("dtype");
    const auto output_dtype_attr = context.get_attribute_as_any("__openvino_fx_output_dtype");
    const bool is_out_overload = context.get_schema().find(".out(") != std::string::npos;
    if (!dtype_attr.empty() && !dtype_attr.is<type::PyNone>()) {
        dtype = dtype_attr.as<element::Type>();
    } else if (like && !is_out_overload) {
        dtype = input.get_element_type();
    } else if (!output_dtype_attr.empty()) {
        dtype = output_dtype_attr.as<element::Type>();
    } else if (like) {
        dtype = input.get_element_type();
    } else {
        dtype = element::f32;
    }
    const bool convert_like = like && dtype.is_dynamic();
    PYTORCH_OP_CONVERSION_CHECK(convert_like || (dtype.is_static() && dtype.is_real()),
                                "Unable to determine a floating-point random dtype");

    const auto generation_type = convert_like || dtype == element::f16 || dtype == element::bf16 ? element::f32 : dtype;
    Output<Node> result;
    if (normal) {
        auto scale = context.mark_node(v0::Constant::create(generation_type, Shape{1}, {1}));
        auto mean = context.mark_node(v0::Constant::create(generation_type, Shape{1}, {0}));
        result = make_random_normal(context, generation_sizes, generation_type, scale, mean)[0];
    } else {
        auto low = context.mark_node(v0::Constant::create(generation_type, Shape{1}, {0}));
        // Avoid rounding a value below 1 to 1 when converting to a narrower type.
        const float max_value = dtype == element::f16 || dtype == element::bf16 ? max_below_one(dtype) : 1.0f;
        auto high = context.mark_node(v0::Constant::create(generation_type, Shape{1}, {max_value}));
        result = context.mark_node(std::make_shared<v8::RandomUniform>(generation_sizes, low, high, generation_type));
    }
    if (convert_like) {
        result = context.mark_node(std::make_shared<v1::ConvertLike>(result, input));
        if (!normal) {
            auto limit_like = [&](float value) {
                auto constant = context.mark_node(v0::Constant::create(element::f32, Shape{}, {value}));
                return context.mark_node(std::make_shared<v1::ConvertLike>(constant, input));
            };
            const auto one = limit_like(1.0f);
            const auto half_max = limit_like(max_below_one(element::f16));
            const auto bfloat_max = limit_like(max_below_one(element::bf16));
            const auto float_max = limit_like(max_below_one(element::f32));
            const auto is_bfloat = context.mark_node(std::make_shared<v1::Equal>(half_max, one));
            const auto is_narrow = context.mark_node(std::make_shared<v1::Equal>(float_max, one));
            const auto narrow_max = context.mark_node(std::make_shared<v1::Select>(is_bfloat, bfloat_max, half_max));
            const auto max_value = context.mark_node(std::make_shared<v1::Select>(is_narrow, narrow_max, one));
            result = context.mark_node(std::make_shared<v1::Minimum>(result, max_value));
        }
    } else if (generation_type != dtype) {
        result = context.mark_node(std::make_shared<v0::Convert>(result, dtype));
    }
    if (may_be_scalar) {
        result = context.mark_node(std::make_shared<v1::Reshape>(result, sizes, false));
    }
    return {result};
}
};  // namespace

OutputVector translate_rand_fx(const NodeContext& context) {
    return translate_random_fx(context, false, false);
}

OutputVector translate_rand_like_fx(const NodeContext& context) {
    return translate_random_fx(context, true, false);
}

OutputVector translate_randn_fx(const NodeContext& context) {
    return translate_random_fx(context, false, true);
}

OutputVector translate_randn_like_fx(const NodeContext& context) {
    return translate_random_fx(context, true, true);
}

OutputVector translate_rand(const NodeContext& context) {
    num_inputs_check(context, 1, 6);
    auto sizes = context.get_input(0);
    if (context.get_input_type(0).is<type::List>()) {
        sizes = concat_list_construct(sizes);
    }
    sizes = context.mark_node(std::make_shared<v0::Convert>(sizes, element::i32));
    auto low = context.mark_node(v0::Constant::create(element::f32, Shape{1}, {0}));
    auto high = context.mark_node(v0::Constant::create(element::f32, Shape{1}, {1}));
    auto dtype = element::f32;
    size_t out_id = 1;
    if (context.get_input_size() == 3) {
        PYTORCH_OP_CONVERSION_CHECK(context.input_is_none(1),
                                    "aten::rand conversion with generator does not supported");
        out_id = 2;
    }
    // aten::rand.out(SymInt[] size, *, Tensor(a!) out) -> Tensor(a!)
    // aten::rand.generator_out(SymInt[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)
    if (context.get_input_size() <= 3) {
        auto res = context.mark_node(std::make_shared<v8::RandomUniform>(sizes, low, high, dtype));
        if (context.get_input_size() >= 2)
            context.mutate_input(out_id, res);
        return {res};
    }
    // aten::rand(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool?
    // pin_memory=None) -> Tensor
    // aten::rand.generator(SymInt[] size, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None,
    // Device? device=None, bool? pin_memory=None) -> Tensor
    bool dtype_applied = true;
    Output<Node> convert_like_out;
    size_t dtype_id = 1;
    if (context.get_input_size() == 6) {
        PYTORCH_OP_CONVERSION_CHECK(context.input_is_none(1),
                                    "aten::rand conversion with generator does not supported");
        dtype_id = 2;
    }
    if (!context.input_is_none(dtype_id)) {
        if (ov::as_type_ptr<v0::Constant>(context.get_input_from_visible_context(dtype_id).get_node_shared_ptr())) {
            dtype = convert_dtype(context.const_input<int64_t>(dtype_id));
            low = context.mark_node(std::make_shared<v0::Convert>(low, dtype));
            high = context.mark_node(std::make_shared<v0::Convert>(high, dtype));
        } else if (const auto& fw_node =
                       cast_fw_node(context.get_input(static_cast<int>(dtype_id)).get_node_shared_ptr(),
                                    "prim::dtype")) {
            convert_like_out = fw_node->input_value(0);
            dtype_applied = false;

        } else {
            PYTORCH_OP_CONVERSION_CHECK(false, "Couldn't get dtype input");
        }
    }
    auto res = context.mark_node(std::make_shared<v8::RandomUniform>(sizes, low, high, dtype));
    if (!dtype_applied) {
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, convert_like_out));
    }
    return {res};
};

OutputVector translate_rand_like(const NodeContext& context) {
    // aten::rand_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool?
    // pin_memory=None, MemoryFormat? memory_format=None) -> Tensor aten::rand_like.out(Tensor self, *,
    // MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)
    num_inputs_check(context, 3, 6);
    auto inp_tensor = context.get_input(0);
    auto sizes = context.mark_node(std::make_shared<v3::ShapeOf>(inp_tensor, element::i32));
    auto low = context.mark_node(v0::Constant::create(element::f32, Shape{1}, {0}));
    auto high = context.mark_node(v0::Constant::create(element::f32, Shape{1}, {1}));
    auto dtype = element::f32;
    if (context.get_input_size() == 3) {
        auto res = context.mark_node(std::make_shared<v8::RandomUniform>(sizes, low, high, dtype));
        context.mutate_input(2, res);
        return {res};
    }
    bool dtype_applied = true;
    Output<Node> convert_like_out;
    if (!context.input_is_none(1)) {
        if (ov::as_type_ptr<v0::Constant>(context.get_input_from_visible_context(1).get_node_shared_ptr())) {
            dtype = convert_dtype(context.const_input<int64_t>(1));
            low = context.mark_node(std::make_shared<v0::Convert>(low, dtype));
            high = context.mark_node(std::make_shared<v0::Convert>(high, dtype));
        } else if (const auto& fw_node =
                       cast_fw_node(context.get_input(static_cast<int>(1)).get_node_shared_ptr(), "prim::dtype")) {
            convert_like_out = fw_node->input_value(0);
            dtype_applied = false;

        } else {
            PYTORCH_OP_CONVERSION_CHECK(false, "Couldn't get dtype input");
        }
    }
    auto res = context.mark_node(std::make_shared<v8::RandomUniform>(sizes, low, high, dtype));
    if (!dtype_applied) {
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, convert_like_out));
    }
    return {res};
};

OutputVector translate_randn(const NodeContext& context) {
    num_inputs_check(context, 2, 6);
    auto sizes = context.get_input(0);
    if (context.get_input_type(0).is<type::List>()) {
        sizes = concat_list_construct(sizes);
    }
    sizes = context.mark_node(std::make_shared<v0::Convert>(sizes, element::i32));
    auto dtype = element::f32;
    size_t out_id = 1;
    if (context.get_input_size() == 3) {
        PYTORCH_OP_CONVERSION_CHECK(context.input_is_none(1),
                                    "aten::randn conversion with generator does not supported");
        out_id = 2;
    }
    // aten::randn.out(SymInt[] size, *, Tensor(a!) out) -> Tensor(a!)
    // aten::randn.generator_out(SymInt[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)
    if (context.get_input_size() == 2 || context.get_input_size() == 3) {
        auto scale = context.mark_node(v0::Constant::create(dtype, Shape{1}, {1}));
        auto mean = context.mark_node(v0::Constant::create(dtype, Shape{1}, {0}));
        auto res = make_random_normal(context, sizes, dtype, scale, mean);
        context.mutate_input(out_id, res[0]);
        return res;
    }
    size_t dtype_id = 1;
    if (context.get_input_size() == 6) {
        PYTORCH_OP_CONVERSION_CHECK(context.input_is_none(1),
                                    "aten::randn conversion with generator does not supported");
        dtype_id = 2;
    }
    // aten::randn(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool?
    // pin_memory=None) -> Tensor
    // aten::randn.generator(SymInt[] size, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None,
    // Device? device=None, bool? pin_memory=None) -> Tensor
    bool dtype_applied = true;
    Output<Node> convert_like_out;
    if (!context.input_is_none(dtype_id)) {
        if (ov::as_type_ptr<v0::Constant>(context.get_input_from_visible_context(dtype_id).get_node_shared_ptr())) {
            dtype = convert_dtype(context.const_input<int64_t>(dtype_id));
        } else if (const auto& fw_node =
                       cast_fw_node(context.get_input(static_cast<int>(dtype_id)).get_node_shared_ptr(),
                                    "prim::dtype")) {
            convert_like_out = fw_node->input_value(0);
            dtype_applied = false;

        } else {
            PYTORCH_OP_CONVERSION_CHECK(false, "Couldn't get dtype input");
        }
    }
    auto scale = context.mark_node(v0::Constant::create(dtype, Shape{1}, {1}));
    auto mean = context.mark_node(v0::Constant::create(dtype, Shape{1}, {0}));
    auto res = make_random_normal(context, sizes, dtype, scale, mean);
    if (!dtype_applied) {
        res[0] = context.mark_node(std::make_shared<v1::ConvertLike>(res[0], convert_like_out));
    }
    return res;
};

OutputVector translate_randn_like(const NodeContext& context) {
    // aten::randn_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool?
    // pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
    // aten::rand_like.out(Tensor self, *, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)
    num_inputs_check(context, 3, 6);
    auto inp_tensor = context.get_input(0);
    auto sizes = context.mark_node(std::make_shared<v3::ShapeOf>(inp_tensor, element::i32));
    auto dtype = element::f32;
    if (context.get_input_size() == 3) {
        auto scale = context.mark_node(v0::Constant::create(dtype, Shape{1}, {1}));
        auto mean = context.mark_node(v0::Constant::create(dtype, Shape{1}, {0}));
        auto res = make_random_normal(context, sizes, dtype, scale, mean);
        context.mutate_input(2, res[0]);
        return res;
    }
    // aten::rand(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool?
    // pin_memory=None) -> Tensor
    bool dtype_applied = true;
    Output<Node> convert_like_out;
    if (!context.input_is_none(1)) {
        if (ov::as_type_ptr<v0::Constant>(context.get_input_from_visible_context(1).get_node_shared_ptr())) {
            dtype = convert_dtype(context.const_input<int64_t>(1));
        } else if (const auto& fw_node =
                       cast_fw_node(context.get_input(static_cast<int>(1)).get_node_shared_ptr(), "prim::dtype")) {
            convert_like_out = fw_node->input_value(0);
            dtype_applied = false;

        } else {
            PYTORCH_OP_CONVERSION_CHECK(false, "Couldn't get dtype input");
        }
    }
    auto scale = context.mark_node(v0::Constant::create(dtype, Shape{1}, {1}));
    auto mean = context.mark_node(v0::Constant::create(dtype, Shape{1}, {0}));
    auto res = make_random_normal(context, sizes, dtype, scale, mean);
    if (!dtype_applied) {
        res[0] = context.mark_node(std::make_shared<v1::ConvertLike>(res[0], convert_like_out));
    }
    return res;
};

OutputVector translate_randint(const NodeContext& context) {
    // aten::randint.low(int low, int high, SymInt[] size, *, ScalarType? dtype=4, Layout? layout=None, Device?
    // device=None, bool? pin_memory=None) -> Tensor
    num_inputs_check(context, 7, 7);
    auto low = context.get_input(0);
    auto high = context.get_input(1);
    auto sizes = context.get_input(2);
    auto dtype = element::i64;
    bool dtype_applied = true;
    Output<Node> convert_like_out;
    if (!context.input_is_none(3)) {
        if (ov::as_type_ptr<v0::Constant>(context.get_input_from_visible_context(3).get_node_shared_ptr())) {
            dtype = convert_dtype(context.const_input<int64_t>(3));
        } else if (const auto& fw_node =
                       cast_fw_node(context.get_input(static_cast<int>(3)).get_node_shared_ptr(), "prim::dtype")) {
            convert_like_out = fw_node->input_value(0);
            dtype_applied = false;
        } else {
            PYTORCH_OP_CONVERSION_CHECK(false, "Couldn't get dtype input");
        }
    }
    low = context.mark_node(std::make_shared<v0::Convert>(low, dtype));
    high = context.mark_node(std::make_shared<v0::Convert>(high, dtype));
    auto res = context.mark_node(std::make_shared<v8::RandomUniform>(sizes, low, high, dtype));
    if (!dtype_applied) {
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, convert_like_out));
    }
    return {res};
};

OutputVector translate_normal_(const NodeContext& context) {
    // aten::normal_(Tensor(a!) self, float mean=0., float std=1., *, Generator? generator=None) -> Tensor(a!)
    num_inputs_check(context, 3, 4);
    auto inp_tensor = context.get_input(0);
    auto mean = context.get_input(1);
    auto std = context.get_input(2);
    auto sizes = context.mark_node(std::make_shared<v3::ShapeOf>(inp_tensor, element::i32));
    auto dtype = element::f32;
    auto res = make_random_normal(context, sizes, dtype, std, mean);
    res[0] = context.mark_node(std::make_shared<v1::ConvertLike>(res[0], inp_tensor));
    context.mutate_input(0, res[0]);
    return res;
}

OutputVector translate_normal(const NodeContext& context) {
    num_inputs_check(context, 2, 8);
    auto mean = context.get_input(0);
    auto std = context.get_input(1);
    auto dtype = element::f32;
    if (context.get_op_type().find("aten.normal.float_float") == 0) {
        if (context.has_attribute("dtype")) {
            dtype = context.get_attribute<element::Type>("dtype");
        }
        return make_random_normal(context, context.get_input(2), dtype, std, mean);
    }
    if (context.get_input_size() >= 2 && context.get_input_size() <= 4) {
        // aten::normal.Tensor_float(Tensor mean, float std=1., *, Generator? generator=None) -> Tensor
        // aten::normal.Tensor_Tensor(Tensor mean, Tensor std, *, Generator? generator=None) -> Tensor
        // aten::normal.float_Tensor(float mean, Tensor std, *, Generator? generator=None) -> Tensor
        // aten::normal.Tensor_float_out(Tensor mean, float std=1., *, Generator? generator=None, Tensor(a!) out) ->
        // Tensor(a!)
        // aten::normal.float_Tensor_out(float mean, Tensor std, *, Generator? generator=None, Tensor(a!)
        // out) -> Tensor(a!)
        // aten::normal.Tensor_Tensor_out(Tensor mean, Tensor std, *, Generator? generator=None,
        // Tensor(a!) out) -> Tensor(a!)
        const auto tensor = is_python_scalar_input(context, 0) ? std : mean;
        auto sizes = context.mark_node(std::make_shared<v3::ShapeOf>(tensor, element::i32));
        auto res = make_random_normal(context, sizes, dtype, std, mean);
        if (!context.input_is_none(3)) {
            // out
            auto out = context.get_input(3);
            res[0] = context.mark_node(std::make_shared<v1::ConvertLike>(res[0], out));
            context.mutate_input(3, res[0]);
        }
        return res;
    } else if (context.get_input_size() == 5) {
        // aten::normal.float_float_out(float mean, float std, SymInt[] size, *, Generator? generator=None, Tensor(a!)
        // out) -> Tensor(a!)
        auto sizes = context.get_input(2);
        auto res = make_random_normal(context, sizes, dtype, std, mean);
        if (!context.input_is_none(4)) {
            // out
            auto out = context.get_input(4);
            res[0] = context.mark_node(std::make_shared<v1::ConvertLike>(res[0], out));
            context.mutate_input(4, res[0]);
        }
        return res;
    } else if (context.get_input_size() == 8) {
        // aten::normal.float_float(float mean, float std, SymInt[] size, *, Generator? generator=None, ScalarType?
        // dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        auto sizes = context.get_input(2);
        Output<Node> convert_like_out;
        bool dtype_applied = true;
        if (!context.input_is_none(4)) {
            if (ov::as_type_ptr<v0::Constant>(context.get_input_from_visible_context(3).get_node_shared_ptr())) {
                dtype = convert_dtype(context.const_input<int64_t>(4));
            } else if (const auto& fw_node = cast_fw_node(context.get_input(3).get_node_shared_ptr(), "prim::dtype")) {
                convert_like_out = fw_node->input_value(0);
                dtype_applied = false;
            } else {
                PYTORCH_OP_CONVERSION_CHECK(false, "Couldn't get dtype input");
            }
        }
        auto res = make_random_normal(context, sizes, dtype, std, mean);
        if (!dtype_applied) {
            res[0] = context.mark_node(std::make_shared<v1::ConvertLike>(res[0], convert_like_out));
        }
        return res;
    } else {
        PYTORCH_OP_CONVERSION_CHECK(false,
                                    "Unsupported number of inputs to aten::normal operation: ",
                                    context.get_input_size());
    }
}

}  // namespace ov::frontend::pytorch::op
