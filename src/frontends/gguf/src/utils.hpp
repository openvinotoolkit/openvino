// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "node_context.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/topk.hpp"

namespace ov {
class Model;
}  // namespace ov

namespace ov::op {
namespace v0 {
class Constant;
class Parameter;
}  // namespace v0
namespace v3 {
class ShapeOf;
}  // namespace v3
}  // namespace ov::op

namespace ov::frontend::gguf {

inline constexpr char genai_soft_cap_removal_key[] = "gguf.allow_attention_soft_cap_removal";
// IR serialization preserves node user-data strings.
inline constexpr char genai_soft_cap_removal_rt_key[] = "user_datagguf.allow_attention_soft_cap_removal";

void num_inputs_check(const NodeContext& context, size_t min_inputs, size_t max_inputs);

/// \brief Resolve one combined or two explicit GLU inputs and apply the decoder's swapped flag.
std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> get_glu_inputs(const NodeContext& context);

/// \brief Find a Parameter whose friendly name or output tensor names include `name`.
/// Returns nullptr if the model has no such Parameter.
std::shared_ptr<ov::op::v0::Parameter> find_parameter(const std::shared_ptr<ov::Model>& model, const std::string& name);

void namespace_model_variables(const std::shared_ptr<ov::Model>& model, const std::string& prefix, bool restore);

void namespace_model_boundaries(const std::shared_ptr<ov::Model>& model, const std::string& prefix, bool restore);

/// \brief Read an integer string attribute from the model's `gguf_mmproj` rt_info; must be >= `minimum`.
int64_t mmproj_int_metadata(const std::shared_ptr<ov::Model>& model, const std::string& key, int64_t minimum = 1);

int non_cont_dim(std::vector<size_t> ne, std::vector<size_t> nb);

template <typename T>
std::vector<T> permute(const std::vector<T>& x, const std::vector<size_t>& perm) {
    std::vector<T> result;
    result.reserve(perm.size());
    for (size_t i : perm) {
        result.push_back(x[i]);
    }
    return result;
}

// Select entries out of an already computed shape vector. Prefer this over repeated get_dimensions
// calls on one tensor, which build a fresh ShapeOf each time.
std::shared_ptr<ov::Node> gather_dims(const ov::Output<ov::Node>& shape, const std::vector<int>& dims);

// Use gather_dims for an existing shape: an Output overload would take its ShapeOf again.
std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<ov::op::v3::ShapeOf>& shape,
                                         const std::vector<int>& dims) = delete;
// Takes the Output rather than the node so a producer with several outputs keeps the right port.
std::shared_ptr<ov::Node> get_dimensions(const ov::Output<ov::Node>& output, const std::vector<int>& dims);

std::shared_ptr<ov::op::v0::Constant> i64s(const std::vector<int64_t>& values);

// The static length of `axis` (negative counts from the end); fails conversion naming `what` otherwise.
int64_t static_dim(const ov::Output<ov::Node>& value, int64_t axis, const char* what);

ov::Output<ov::Node> to_type(const ov::Output<ov::Node>& value, const ov::element::Type& type);

// x / max(sqrt(sum(x^2, -1)), eps), matching ggml's l2_norm.
ov::Output<ov::Node> make_l2_norm(const ov::Output<ov::Node>& x, float eps);
// x / sqrt(sum(x^2) + eps) over the last axis.
ov::Output<ov::Node> make_l2_norm_eps_under_sqrt(const ov::Output<ov::Node>& x, float eps);

ov::Output<ov::Node> apply_hadamard(const NodeContext& context, ov::Output<ov::Node> input, bool matrix_form = false);
void decompose_hadamard(ov::Output<ov::Node> input);

/// \brief Give `out`'s producer and its first output tensor the same name.
void name_output(const ov::Output<ov::Node>& out, const std::string& name);

// Take ownership of the temporary output vector assembled by translators, rename its producers,
// then return the same vector without an extra copy.
OutputVector rename_outputs_with_suffix(OutputVector outputs, const std::string& suffix);

bool has_nonnegative_indices(const ov::Output<ov::Node>& output);

// GGML TOP_K and ARGSORT return I32 indices, which are OpenVINO TopK's second output.
ov::Output<ov::Node> make_topk_indices(const ov::Output<ov::Node>& input,
                                       const ov::Output<ov::Node>& k,
                                       int64_t axis,
                                       ov::op::v11::TopK::Mode mode,
                                       bool stable = false);

// How multi-axis RoPE assigns position axes to rotary pairs: interleaved (qwen3-vl) or contiguous
// sections (qwen2-vl).
enum class RopeSections { NONE, INTERLEAVED, CONTIGUOUS };

// Tensor-map key prefix ("/cos", "/sin") of the shared RoPE table for this configuration. A ROPE op reuses the
// shared table only when it was built from inp_pos with the same configuration and frequency factors.
std::string shared_rope_table_name(const RopeConfig& rope_config, RopeSections sections, bool has_freq_factors);

// sin/cos of the rotary angles for positions already selected per rotary pair ([..., n_pairs], f32),
// with ggml rope_yarn semantics: frequency factors, freq_scale, YaRN ramp and attn_factor. With
// mscale_out the magnitude scale is returned instead of applied.
std::pair<ov::Output<Node>, ov::Output<Node>> rope_yarn_sin_cos(const RopeConfig& rope_config,
                                                                const ov::Output<Node>& positions,
                                                                const std::vector<float>& factors,
                                                                std::shared_ptr<ov::Node> rope_freqs_weight,
                                                                float* mscale_out = nullptr);

std::pair<ov::Output<Node>, ov::Output<Node>> make_sin_cos(const RopeConfig& rope_config,
                                                           std::shared_ptr<ov::Node> inp_pos,
                                                           std::shared_ptr<ov::Node> rope_freqs_weight = nullptr,
                                                           RopeSections sections = RopeSections::NONE,
                                                           bool stateful = false);

ov::Output<ov::Node> process_view_input(const NodeContext& context, int input_index, int slice_len = 0);

// Applies update to the block [begin, begin + length) of data along axis and keeps the rest, e.g. an in-place
// SCALE or FILL of the recurrent-state slots reset for a new sequence. begin and length are [1] i64 tensors.
ov::Output<ov::Node> update_axis_range(const ov::Output<ov::Node>& data,
                                       const ov::Output<ov::Node>& begin,
                                       const ov::Output<ov::Node>& length,
                                       int64_t axis,
                                       const std::function<ov::Output<ov::Node>(const ov::Output<ov::Node>&)>& update);

// expm1(x) like expm1f: exp(x) - 1 loses the digits of a small x, so |x| <= 0.5 takes the Taylor series.
ov::Output<ov::Node> accurate_expm1(const ov::Output<ov::Node>& x);

// A stateless KV cache in the [1, ctx, n_heads_kv, head_size] layout (the decoder gives caches that qualify this
// shape, one token per row), as opposed to [1, 1, ctx, n_heads_kv * head_size]. The stateful path uses it too.
inline bool is_kvcache_4d_shape(const ov::PartialShape& shape) {
    return shape.rank().is_static() && shape.rank().get_length() == 4 && shape[1].is_dynamic() &&
           shape[2].is_static() && shape[3].is_static();
}

namespace op {
template <typename T>
OutputVector translate_1to1_match_1_input(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    auto res = std::make_shared<T>(context.get_input(0));
    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

template <typename T>
OutputVector translate_1to1_match_2_inputs(const NodeContext& context) {
    num_inputs_check(context, 2, 2);
    auto lhs = context.get_input(0);
    auto rhs = context.get_input(1);
    const auto output_type = lhs.get_element_type();
    const bool promote =
        output_type != rhs.get_element_type() && output_type.is_real() && rhs.get_element_type().is_real();
    if (promote) {
        const auto compute_type = output_type == ov::element::f64 || rhs.get_element_type() == ov::element::f64
                                      ? ov::element::f64
                                      : ov::element::f32;
        lhs = std::make_shared<ov::op::v0::Convert>(lhs, compute_type);
        rhs = std::make_shared<ov::op::v0::Convert>(rhs, compute_type);
    }
    ov::Output<ov::Node> res = std::make_shared<T>(lhs, rhs);
    if (promote && res.get_element_type().is_real() && res.get_element_type() != output_type) {
        res = std::make_shared<ov::op::v0::Convert>(res, output_type);
    }
    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}
}  // namespace op

}  // namespace ov::frontend::gguf
