// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <map>
#include <memory>
#include <utility>

#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "convert_matmul_to_fc.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"
#include "transformations/utils/utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/multiply.hpp"

#include "compressed_weights_pattern.hpp"

namespace ov::intel_gpu {

ConvertMatMulToFullyConnected::ConvertMatMulToFullyConnected(bool supports_immad, bool keep_f16_weights) {
    using namespace ov::pass::pattern;
    auto static_rank_gt_1 = [](const ov::Output<ov::Node>& output) {
        const auto& r = output.get_partial_shape().rank();
        return r.is_static() && r.get_length() > 1;
    };
    auto weights_path = [&static_rank_gt_1](const ov::Output<ov::Node>& output) {
        const auto& pshape = output.get_partial_shape();
        return ov::op::util::is_on_path<ov::op::v0::Constant, ov::op::v0::Parameter>(output) &&
               static_rank_gt_1(output) &&
               pshape.is_static();
    };

    FC_COMPRESSED_WEIGHT_PATTERN

    auto activations_m = ov::pass::pattern::any_input(static_rank_gt_1);
    auto general_weights_m = ov::pass::pattern::any_input(weights_path);

    auto matmul_weights_m = compressed_weights_input_m | general_weights_m;
    auto matmul_m =
        ov::pass::pattern::wrap_type<ov::op::v0::MatMul>({activations_m, matmul_weights_m}, ov::pass::pattern::has_static_rank());

    auto shared_weights_cache = std::make_shared<std::map<std::pair<std::shared_ptr<ov::Node>, bool>, ov::Output<ov::Node>>>();

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();

        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(pattern_map.at(matmul_m).get_node_shared_ptr());
        if (!matmul || transformation_callback(matmul)) {
            return false;
        }

        auto fc_input_a = pattern_map.at(activations_m);
        auto fc_input_b = pattern_map.at(matmul_weights_m);

        auto introduces_non_trivial_batch_broadcast = [](const ov::PartialShape& original_shape,
                                                         const ov::PartialShape& broadcasted_shape) {
            if (!original_shape.rank().is_static() || !broadcasted_shape.rank().is_static()) {
                return false;
            }

            const auto original_rank = static_cast<size_t>(original_shape.rank().get_length());
            const auto broadcasted_rank = static_cast<size_t>(broadcasted_shape.rank().get_length());
            if (broadcasted_rank < 2 || original_rank > broadcasted_rank) {
                return false;
            }

            ov::PartialShape aligned_original_shape = original_shape;
            for (size_t i = 0, cnt = broadcasted_rank - original_rank; i < cnt; ++i) {
                aligned_original_shape.insert(aligned_original_shape.begin(), 1);
            }

            for (size_t i = 0; i < broadcasted_rank - 2; ++i) {
                const auto& original_dim = aligned_original_shape[i];
                const auto& broadcasted_dim = broadcasted_shape[i];
                if (original_dim == 1 && broadcasted_dim.is_static() && broadcasted_dim.get_length() != 1) {
                    return true;
                }
            }

            return false;
        };

        auto mul2_it = pattern_map.find(mul2_m);
        if (mul2_it != pattern_map.end() && mul2_it->second.get_node_shared_ptr() == fc_input_b.get_node_shared_ptr()) {
            const auto reshape_output = pattern_map.at(reshape_m);
            // Keep valid 3D compressed FC cases enabled. Only reject the extra post-reshape multiply when broadcasting changes the weights
            // from a shared matrix into data with real batch dimensions. For example, reshape may first squeeze the weights to [16, 32],
            // then an extra multiply with scale [8, 1, 32] broadcasts them to [8, 16, 32], which makes the weights effectively batched again.
            if (introduces_non_trivial_batch_broadcast(reshape_output.get_partial_shape(), fc_input_b.get_partial_shape())) {
                return false;
            }
        }

        // If 'fc_input_b' is shared with another matmul, transposing 'fc_input_b' is restricted.
        // If it is connected to the 'input_a' of another matmul, do not transpose
        // If it is connected to the 'input_b' of another matmul and the transpose option differs between the two matmuls, do not transpose.
        auto input_b = fc_input_b.get_node_shared_ptr();
        for (auto& user : input_b->get_users()) {
            if (user != matmul && ov::is_type<ov::op::v0::MatMul>(user) && ov::is_type<ov::op::v0::Convert>(input_b)) {
                auto other_matmul = ov::as_type_ptr<ov::op::v0::MatMul>(user);
                // Transpose for input_b generates invalid input for other sibling matmul
                if (input_b == other_matmul->get_input_node_shared_ptr(0) || fc_input_b == fc_input_a ||
                    (input_b == other_matmul->get_input_node_shared_ptr(1) && matmul->get_transpose_b() != other_matmul->get_transpose_b())) {
                    return false;
                }
            }
        }

        // fc_input_a and fc_input_b - are the final inputs that will be set to FullyConnected.
        // So in case of adding new operations that takes matmul inputs we need keep update fc_input_a and fc_input_b.
        bool is_convert = false;
        bool f16_weights = false;
        if (auto convert_node = ov::as_type_ptr<ov::op::v0::Convert>(fc_input_b.get_node_shared_ptr())) {
            fc_input_b = convert_node->input_value(0);
            // FullyConnected reads f16 weights with f32 activations, so the f32 copy of the weights would only double their
            // memory footprint and the memory traffic of weights-bound layers (e.g. LLM decoding).
            const auto weights = ov::as_type_ptr<ov::op::v0::Constant>(fc_input_b.get_node_shared_ptr());
            f16_weights = keep_f16_weights && weights && weights->get_element_type() == ov::element::f16 &&
                          convert_node->get_element_type() == ov::element::f32 && fc_input_a.get_element_type() == ov::element::f32 &&
                          ov::is_keep_const_precision(weights) && ov::pass::constant_folding_is_disabled(convert_node);
            is_convert = !f16_weights;
        }

        auto transpose_node = ov::as_type_ptr<ov::op::v1::Transpose>(fc_input_b.get_node_shared_ptr());
        if (transpose_node) {
            fc_input_b = transpose_node->input_value(0);
        }

        auto shape_a = fc_input_a.get_partial_shape();
        auto shape_b = fc_input_b.get_partial_shape();
        OPENVINO_ASSERT(shape_b.is_static());

        auto rank_a = shape_a.rank().get_length();
        auto rank_b = shape_b.rank().get_length();

        // The fully_connected primitive does not support this situation (rank_a < rank_b).
        // So, we need to choose GEMM instead of fully_connected.
        if (rank_a < rank_b) {
            return false;
        }

        /*
         *  get_aligned_shapes function align two input shapes to have the same size and
         *  the same batch dimensions (last two dimensions are not comparable).
         *  It also checks that dimensions are compatible so in case with two shapes
         *  for example: [2, 32, 64] [3, 64, 64] it will raise an exception.
         */

        auto get_aligned_shapes = [&shape_a, &shape_b, &rank_a, &rank_b, &matmul, &supports_immad](const bool is_compressed_weight)
            -> std::tuple<bool, ov::PartialShape, ov::PartialShape> {
            ov::PartialShape shape_a_aligned(shape_a);
            ov::PartialShape shape_b_aligned(shape_b);
            size_t max_size = std::max(rank_a, rank_b);
            for (size_t i = 0, cnt = max_size - rank_a; i < cnt; ++i) {
                shape_a_aligned.insert(shape_a_aligned.begin(), 1);
            }
            for (size_t i = 0, cnt = max_size - rank_b; i < cnt; ++i) {
                shape_b_aligned.insert(shape_b_aligned.begin(), 1);
            }

            if (matmul->get_transpose_a()) {
                std::swap(*(shape_a_aligned.end() - 1), *(shape_a_aligned.end() - 2));
            }
            if (matmul->get_transpose_b()) {
                std::swap(*(shape_b_aligned.end() - 1), *(shape_b_aligned.end() - 2));
            }

            // check on per-batch MatMul which can't be converted to FC
            for (size_t i = 0; i < max_size - 2; ++i) {
                if (shape_b_aligned[i] == 1) {
                    shape_b_aligned[i] = shape_a_aligned[i];
                } else if (!is_compressed_weight || !supports_immad) {
                    return std::make_tuple(false, std::move(shape_a_aligned), std::move(shape_b_aligned));
                }
            }
            return std::make_tuple(true, std::move(shape_a_aligned), std::move(shape_b_aligned));
        };

        /*
         *  create_transpose function return Transpose operation to replace transpose_a or transpose_b
         *  arguments with an operation. In other words in this function we create Transpose operation
         *  with order length equal to output_shape length of given node and fill order with increasing
         *  sequence starting from 0 and replace last two dimension. For example for length = 4  the
         *  order will be [0, 1, 3, 2] that emulates transpose_a or transpose_b attribute.
         */
        ov::NodeVector new_ops;

        auto create_transpose = [this, &new_ops ](const ov::Output<ov::Node>& node, const std::string& transpose_name) {
            std::vector<size_t> transpose_order(node.get_partial_shape().size());
            std::iota(transpose_order.begin(), transpose_order.end(), 0);
            std::swap(*(transpose_order.end() - 1), *(transpose_order.end() - 2));

            auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{ transpose_order.size() }, transpose_order);
            auto transpose = std::make_shared<ov::op::v1::Transpose>(node, transpose_const);
            if (!ov::is_type<ov::op::v0::Constant>(transpose)) {
                new_ops.push_back(transpose_const);
                MatcherPass::register_new_node(transpose);
            }
            transpose->set_friendly_name(transpose_name);
            ov::disable_constant_folding(transpose);
            new_ops.push_back(transpose);
            return transpose;
        };

        bool is_compressed_weight = ((pattern_map.find(compressed_weights_input_m) != pattern_map.end())
                                    && (pattern_map.at(compressed_weights_input_m).get_node_shared_ptr() != nullptr));
        bool success = true;
        ov::PartialShape shape_a_aligned;
        ov::PartialShape shape_b_aligned;
        std::tie(success, shape_a_aligned, shape_b_aligned) = get_aligned_shapes(is_compressed_weight);
        if (!success) {
            return false;
        }

        auto aligned_a_rank = shape_a_aligned.rank();
        auto aligned_b_rank = shape_b_aligned.rank();
        if (aligned_a_rank.get_length() < 2 || aligned_b_rank.get_length() < 2) {
            OPENVINO_THROW("MatMul " + matmul->get_friendly_name() + " shapes are inconsistent.");
        }

        // Weights normalization
        bool use_transposed_weights = true;

        // Sub-byte Parameter weights can't be transposed at runtime (permute kernel doesn't support them).
        // Use non-transposed FC layout instead; requires XMX for the oneDNN path.
        const std::shared_ptr<ov::Node> weights_key = pattern_map.count(weights_m) ? weights_m : std::shared_ptr<ov::Node>(weights_param_m);
        const bool is_parameter_compressed_weight = supports_immad &&
            is_compressed_weight &&
            !transpose_node &&
            !matmul->get_transpose_b() &&
            pattern_map.count(weights_key) != 0 &&
            ov::is_type<ov::op::v0::Parameter>(pattern_map.at(weights_key).get_node_shared_ptr()) &&
            pattern_map.at(weights_key).get_element_type().bitwidth() < 8;

        if (is_parameter_compressed_weight) {
            use_transposed_weights = false;
        } else if (supports_immad && shape_a.is_static() && shape_b.is_static()) {
             auto output_shape = matmul->get_output_shape(0);
             size_t k = 0;
             if (matmul->get_transpose_a()) {
                 k = shape_a[shape_a.rank().get_length() - 2].get_length();
             } else {
                 k = shape_a[shape_a.rank().get_length() - 1].get_length();
             }
             // M is the row/token dimension and N the output dimension of the matmul.
             size_t m = output_shape.size() >= 2 ? output_shape[output_shape.size() - 2] : 1;
             size_t n = !output_shape.empty() ? output_shape[output_shape.size() - 1] : 1;
             // Empirical benchdnn study (f16/bf16 oneDNN matmul on XMX GPUs; shape -> delta table in the
             // commit message): the non-transposed weight layout (onednn abc) wins for matmuls that stay
             // memory-bound, i.e. thin in at least one output dimension. When both M and N are large the
             // GEMM becomes compute-bound and the transposed layout (acb) is faster (the non-transposed
             // kernel can regress by up to ~1.3x there). Two regions use the non-transposed layout:
             //  - large_k_thin_mn: K >= 8192 and (M <= 512 or N <= 4096);
             //  - thin_m_small_k:  M <= 512, K <= 4096 and N <= 16384. Wider N (e.g. vocab projections)
             //    is neutral on B390 but regresses by up to ~1.35x on discrete GPUs at small M.
             // 4096 < K < 8192 is intentionally kept transposed (see MediumK_F16_Transposed test); do not
             // merge the two regions into a single K threshold.
             // MatMul requires equal input element types, so checking input 0 covers the weights as well.
             const auto in_type = matmul->get_input_element_type(0);
             const bool is_half = in_type == ov::element::f16 || in_type == ov::element::bf16;
             const bool large_k_thin_mn = k >= 8192 && (m <= 512 || n <= 4096);
             const bool thin_m_small_k = m <= 512 && k <= 4096 && n <= 16384;
             if (is_half && !is_compressed_weight && (large_k_thin_mn || thin_m_small_k)) {
                 use_transposed_weights = false;
             }
        }

        if (matmul->get_transpose_a()) {
            fc_input_a = create_transpose(fc_input_a, matmul->get_friendly_name() + "/transpose_a");
        }

        auto can_reuse_transpose = [&transpose_node](const ov::Output<ov::Node>& weights) {
            if (!transpose_node || transpose_node->get_input_size() != 2) {
                return false;
            }
            auto order_constant = ov::as_type_ptr<ov::op::v0::Constant>(transpose_node->get_input_node_shared_ptr(1));
            if (!order_constant) {
                return false;
            }
            std::vector<size_t> order = order_constant->cast_vector<size_t>();
            std::vector<size_t> expected_order(weights.get_partial_shape().size());
            std::iota(expected_order.begin(), expected_order.end(), 0);
            std::swap(*(expected_order.end() - 1), *(expected_order.end() - 2));
            return order == expected_order;
        };

        auto convert = is_convert ? pattern_map.at(matmul_weights_m).get_node_shared_ptr() : nullptr;
        auto cache_source = convert;
        if (f16_weights && use_transposed_weights && !matmul->get_transpose_b()) {
            // Share the normalized f16 weights even when different MatMuls have their own Convert.
            cache_source = fc_input_b.get_node_shared_ptr();
        }
        const auto cache_key = std::make_pair(cache_source, use_transposed_weights);
        const auto cached = cache_source ? shared_weights_cache->find(cache_key) : shared_weights_cache->end();
        if (cached != shared_weights_cache->end()) {
            fc_input_b = cached->second;
        } else {
            if (use_transposed_weights) {
                // Weights normalization: FullyConnected expects weights in [N, K] layout (transpose_b=true).
                // A reusable Transpose was skipped above, so its input already has that layout.
                if (!matmul->get_transpose_b() && !can_reuse_transpose(fc_input_b)) {
                    fc_input_b = create_transpose(fc_input_b, matmul->get_friendly_name() + "/transpose_b");
                }
            } else {
                // Squeeze [1, ..., 1, N, K] constant weights (e.g. after MatMulMultiplyFusion) to 2D [N, K] before inserting
                // the reverse Transpose. fuse_constant_transposes() folds a 2D weights Transpose into the constant's format
                // (zero-copy reinterpret), while an N-D one is left to constant folding, which creates an extra transposed
                // copy of the weights. !is_compressed_weight is a guard only: compressed weights currently never reach this
                // branch (they are excluded from the non-transposed heuristic above).
                if (matmul->get_transpose_b() && !is_compressed_weight) {
                    if (auto w_const = ov::as_type_ptr<ov::op::v0::Constant>(fc_input_b.get_node_shared_ptr())) {
                        const auto& w_shape = w_const->get_shape();
                        // The copy-reshape Constant ctor requires an equal element count (it shares the data buffer).
                        if (w_shape.size() > 2 && ov::shape_size(w_shape) == w_shape[w_shape.size() - 2] * w_shape.back()) {
                            auto w_2d = std::make_shared<ov::op::v0::Constant>(*w_const, ov::Shape{w_shape[w_shape.size() - 2], w_shape.back()});
                            w_2d->set_friendly_name(w_const->get_friendly_name());
                            ov::copy_runtime_info(w_const, w_2d);
                            ov::copy_weightless_cache_attr(w_const, w_2d);
                            fc_input_b = w_2d;
                        }
                    }
                }
                if (!matmul->get_transpose_b()) {
                    if (!is_parameter_compressed_weight && can_reuse_transpose(fc_input_b)) {
                        fc_input_b = transpose_node;
                    }
                } else {
                    fc_input_b = create_transpose(fc_input_b, matmul->get_friendly_name() + "/transpose_b");
                }
            }

            // Connect Convert to new input if needed
            if (is_convert) {
                auto new_convert = convert->clone_with_new_inputs({fc_input_b});
                ov::copy_runtime_info(convert, new_convert);
                if (ov::is_decompression(convert)) {
                    ov::mark_as_decompression(new_convert);
                }
                if (ov::pass::constant_folding_is_disabled(convert)) {
                    ov::disable_constant_folding(new_convert);
                }
                new_ops.push_back(new_convert);
                new_convert->validate_and_infer_types();
                fc_input_b = new_convert;
            }
            if (cache_source) {
                shared_weights_cache->emplace(cache_key, fc_input_b);
            }
        }

        auto no_bias = std::make_shared<op::Placeholder>();

        // Create FullyConnected
        const bool transpose_b = use_transposed_weights;
        auto fc = std::make_shared<op::FullyConnected>(fc_input_a,
                                                       fc_input_b,
                                                       no_bias,
                                                       matmul->get_output_element_type(0),
                                                       transpose_b,
                                                       op::fc_default_weights_layout(transpose_b));
        fc->set_friendly_name(matmul->get_friendly_name());
        new_ops.push_back(fc);
        ov::copy_runtime_info(matmul, new_ops);
        ov::replace_node(matmul, fc);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(matmul_m, "ConvertMatMulToFullyConnected");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
