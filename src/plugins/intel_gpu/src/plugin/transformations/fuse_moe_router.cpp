// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_moe_router.hpp"

#include <memory>

#include "intel_gpu/op/moe_router_fused.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/op.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
using namespace ov::pass::pattern;
using namespace ov::pass;

FuseMoESoftmaxRouter::FuseMoESoftmaxRouter(const std::vector<ov::element::Type>& supported_activation_types) {
    auto routing_matmul = wrap_type<ov::op::v0::MatMul>(type_matches_any(supported_activation_types));

    auto softmax_m = wrap_type<ov::op::v8::Softmax>({routing_matmul}, consumers_count(1));
    auto topk_k_m = wrap_const();
    auto topk_m = wrap_type_strict_index<ov::op::v11::TopK>({softmax_m, topk_k_m});

    auto reduce_m = wrap_type<ov::op::v1::ReduceSum>({topk_m->output(0), any_input()}, consumers_count(1));
    auto norm_m = wrap_type<ov::op::v1::Divide>({topk_m->output(0), reduce_m});

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();
        const auto& topk_in_shape = pattern_map.at(softmax_m).get_partial_shape();
        const auto& topk_out_shape = m.get_pattern_map().at(topk_m)->output(0).get_partial_shape();
        for (const auto& shape : {topk_in_shape, topk_out_shape}) {
            if (shape.rank().is_dynamic() || shape.size() == 0 || shape.rbegin()->is_dynamic()) {
                return false;
            }
        }

        const OutputVector router_args{pattern_map.at(routing_matmul)};

        const size_t num_expert = topk_in_shape.rbegin()->get_length();
        const size_t top_k = topk_out_shape.rbegin()->get_length();
        const ov::intel_gpu::op::MoERouterFused::Config router_config{num_expert, top_k, ov::intel_gpu::op::MoERouterFused::RoutingType::SOFTMAX};

        auto router_node = std::make_shared<ov::intel_gpu::op::MoERouterFused>(router_args, router_config);
        ov::copy_runtime_info(m.get_match_root(), router_node);

        OPENVINO_ASSERT(ov::replace_output_update_name(pattern_map.at(norm_m), router_node->output(0)), "MoERouter fusion failed");

        // TopK indices output may be followed by an optional Convert (i64 -> i32).
        // Since the matcher doesn't support several roots, the Convert is detected in the callback.
        auto actual_topk = pattern_map.at(topk_m).get_node_shared_ptr();
        auto indices_output = actual_topk->output(1);
        for (const auto& consumer_in : actual_topk->output(1).get_target_inputs()) {
            if (ov::is_type<ov::op::v0::Convert>(consumer_in.get_node())) {
                indices_output = consumer_in.get_node()->output(0);
                break;
            }
        }
        OPENVINO_ASSERT(ov::replace_output_update_name(indices_output, router_node->output(1)), "MoERouter fusion failed");
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(norm_m, "FuseMoESoftmaxRouter");
    this->register_matcher(matcher, callback);
}

FuseMoESigmoidRouter::FuseMoESigmoidRouter(const std::vector<ov::element::Type>& supported_activation_types) {
    auto routing_matmul = wrap_type<ov::op::v0::MatMul>(type_matches_any(supported_activation_types));

    auto sigmoid_m = wrap_type<ov::op::v0::Sigmoid>({routing_matmul});
    auto routing_bias_m = any_input();
    auto add_m = wrap_type<ov::op::v1::Add>({sigmoid_m, routing_bias_m}, consumers_count(1));
    auto topk_m = wrap_type_strict_index<ov::op::v11::TopK>({add_m, wrap_const()});

    auto convert_topk_m = wrap_type<ov::op::v0::Convert>({topk_m->output(1)});
    auto indices_m = convert_topk_m | topk_m->output(1);
    auto gather_el_m = wrap_type<ov::op::v6::GatherElements>({sigmoid_m, indices_m});
    auto reduce_m = wrap_type<ov::op::v1::ReduceSum>({gather_el_m, any_input()}, consumers_count(1));

    // Note: only scalar eps is supported for now
    auto eps_value_m = wrap_type<ov::op::v0::Constant>([](const ov::Output<ov::Node>& output) {
        return ov::shape_size(output.get_shape()) == 1;
    });
    auto add_eps_m = wrap_type<ov::op::v1::Add>({reduce_m, eps_value_m}, consumers_count(1));
    auto norm_m = wrap_type<ov::op::v1::Divide>({gather_el_m, add_eps_m});

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();
        const auto& topk_in_shape = pattern_map.at(add_m).get_partial_shape();
        const auto& topk_out_shape = m.get_pattern_map().at(topk_m)->output(1).get_partial_shape();
        for (const auto& shape : {topk_in_shape, topk_out_shape}) {
            if (shape.rank().is_dynamic() || shape.size() == 0 || shape.rbegin()->is_dynamic()) {
                return false;
            }
        }

        const size_t top_k = topk_out_shape.rbegin()->get_length();
        const size_t num_expert = topk_in_shape.rbegin()->get_length();
        const ov::intel_gpu::op::MoERouterFused::Config router_config{num_expert, top_k, ov::intel_gpu::op::MoERouterFused::RoutingType::SIGMOID_BIAS};

        OutputVector router_args{pattern_map.at(routing_matmul)};
        router_args.push_back(pattern_map.at(routing_bias_m));
        router_args.push_back(pattern_map.at(eps_value_m));

        auto router_node = std::make_shared<ov::intel_gpu::op::MoERouterFused>(router_args, router_config);
        ov::copy_runtime_info(m.get_match_root(), router_node);

        OPENVINO_ASSERT(ov::replace_output_update_name(pattern_map.at(norm_m), router_node->output(0)), "MoERouter fusion failed");
        OPENVINO_ASSERT(ov::replace_output_update_name(pattern_map.at(indices_m), router_node->output(1)), "MoERouter fusion failed");
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(norm_m, "FuseMoESigmoidRouter");
    this->register_matcher(matcher, callback);
}

FuseMoETopKSoftmaxRouter::FuseMoETopKSoftmaxRouter(const std::vector<ov::element::Type>& supported_activation_types) {
    auto routing_matmul = wrap_type<ov::op::v0::MatMul>(type_matches_any(supported_activation_types));
    auto routing_add = wrap_type<ov::op::v1::Add>({routing_matmul, any_input()}, type_matches_any(supported_activation_types));
    auto routing_logits_m = routing_add | routing_matmul;
    auto topk_m = wrap_type_strict_index<ov::op::util::TopKBase>({routing_logits_m, wrap_const()});
    auto softmax_m = wrap_type<ov::op::v1::Softmax, ov::op::v8::Softmax>({topk_m->output(0)});

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();
        auto actual_topk = ov::as_type_ptr<ov::op::util::TopKBase>(pattern_map.at(topk_m).get_node_shared_ptr());
        if (!actual_topk) {
            return false;
        }
        if (actual_topk->output(0).get_target_inputs().size() != 1) {
            return false;
        }
        if (actual_topk->get_mode() != ov::op::TopKMode::MAX || actual_topk->get_sort_type() != ov::op::TopKSortType::SORT_VALUES) {
            return false;
        }

        const auto& topk_in_shape = actual_topk->input_value(0).get_partial_shape();
        const auto& topk_out_shape = actual_topk->output(0).get_partial_shape();
        if (topk_in_shape.rank().is_dynamic() || topk_out_shape.rank().is_dynamic()) {
            return false;
        }
        const size_t rank = topk_in_shape.size();
        // moe_router_fused returns 2D outputs, so only 2D logits keep the output shape
        if (rank != 2 || topk_out_shape.size() != rank) {
            return false;
        }
        if (topk_in_shape.rbegin()->is_dynamic() || topk_out_shape.rbegin()->is_dynamic()) {
            return false;
        }
        if (actual_topk->get_axis() != rank - 1) {
            return false;
        }

        const size_t num_expert = static_cast<size_t>(topk_in_shape.rbegin()->get_length());
        const size_t top_k = static_cast<size_t>(topk_out_shape.rbegin()->get_length());
        // this matches any TopK + Softmax: without the sub-group top-k the kernel needs a work-item and an SLM slot per expert
        static constexpr size_t max_num_expert = 512;
        if (num_expert == 0 || num_expert > max_num_expert || top_k == 0 || top_k > num_expert) {
            return false;
        }

        auto softmax_node = pattern_map.at(softmax_m).get_node_shared_ptr();
        if (auto sm_v1 = ov::as_type_ptr<ov::op::v1::Softmax>(softmax_node)) {
            if (sm_v1->get_axis() != rank - 1) {
                return false;
            }
        } else if (auto sm_v8 = ov::as_type_ptr<ov::op::v8::Softmax>(softmax_node)) {
            int64_t ax = sm_v8->get_axis();
            if (ax < 0) {
                ax += static_cast<int64_t>(rank);
            }
            if (ax != static_cast<int64_t>(rank - 1)) {
                return false;
            }
        } else {
            return false;
        }

        // Detect optional identity Slice(softmax, start=0, stop=ShapeOf(topk_out), step=1, axes=[0..rank-1])
        std::shared_ptr<ov::op::v8::Slice> absorbed_slice;
        const auto& sm_consumers = softmax_node->output(0).get_target_inputs();
        if (sm_consumers.size() == 1 && sm_consumers.begin()->get_index() == 0) {
            if (auto cand_slice = ov::as_type_ptr<ov::op::v8::Slice>(sm_consumers.begin()->get_node()->shared_from_this())) {
                const size_t n_in = cand_slice->get_input_size();
                if (n_in == 4 || n_in == 5) {
                    auto start_c = ov::as_type_ptr<ov::op::v0::Constant>(cand_slice->get_input_node_shared_ptr(1));
                    auto step_c = ov::as_type_ptr<ov::op::v0::Constant>(cand_slice->get_input_node_shared_ptr(3));
                    auto stop_shape_of = ov::as_type_ptr<ov::op::util::ShapeOfBase>(cand_slice->get_input_node_shared_ptr(2));
                    if (start_c && step_c && stop_shape_of) {
                        const auto starts = start_c->cast_vector<int64_t>();
                        const auto steps = step_c->cast_vector<int64_t>();
                        bool slice_ok = (starts.size() == rank && steps.size() == rank);
                        for (size_t i = 0; slice_ok && i < rank; ++i) {
                            slice_ok = (starts[i] == 0 && steps[i] == 1);
                        }
                        if (slice_ok && n_in == 5) {
                            auto axes_c = ov::as_type_ptr<ov::op::v0::Constant>(cand_slice->get_input_node_shared_ptr(4));
                            slice_ok = static_cast<bool>(axes_c);
                            if (slice_ok) {
                                const auto axes = axes_c->cast_vector<int64_t>();
                                slice_ok = (axes.size() == rank);
                                for (size_t i = 0; slice_ok && i < rank; ++i) {
                                    int64_t ax = axes[i] < 0 ? axes[i] + static_cast<int64_t>(rank) : axes[i];
                                    slice_ok = (ax == static_cast<int64_t>(i));
                                }
                            }
                        }
                        if (slice_ok) {
                            const auto stop_src = stop_shape_of->input_value(0);
                            bool stop_matches = (stop_src == actual_topk->output(0) || stop_src == actual_topk->output(1));
                            if (!stop_matches) {
                                if (auto conv = ov::as_type_ptr<ov::op::v0::Convert>(stop_src.get_node_shared_ptr())) {
                                    stop_matches = (conv->input_value(0) == actual_topk->output(1));
                                }
                            }
                            if (stop_matches && !transformation_callback(cand_slice)) {
                                absorbed_slice = cand_slice;
                            }
                        }
                    }
                }
            }
        }

        auto has_result_consumer = [](const ov::Output<ov::Node>& out) {
            for (const auto& in : out.get_target_inputs()) {
                if (ov::is_type<ov::op::v0::Result>(in.get_node())) {
                    return true;
                }
            }
            return false;
        };

        ov::Output<ov::Node> weights_out = absorbed_slice ? absorbed_slice->output(0) : softmax_node->output(0);
        if (has_result_consumer(weights_out) || has_result_consumer(actual_topk->output(1))) {
            return false;
        }
        for (const auto& consumer_in : actual_topk->output(1).get_target_inputs()) {
            if (auto conv = ov::as_type<ov::op::v0::Convert>(consumer_in.get_node())) {
                if (conv->get_destination_type() == ov::element::i32 && has_result_consumer(conv->output(0))) {
                    return false;
                }
            }
        }

        const OutputVector router_args{pattern_map.at(routing_logits_m)};
        const ov::intel_gpu::op::MoERouterFused::Config router_config{num_expert, top_k, ov::intel_gpu::op::MoERouterFused::RoutingType::SOFTMAX};
        auto router_node = std::make_shared<ov::intel_gpu::op::MoERouterFused>(router_args, router_config);

        ov::NodeVector fused_nodes{actual_topk, softmax_node};
        if (absorbed_slice) {
            fused_nodes.push_back(absorbed_slice);
        }
        ov::copy_runtime_info(fused_nodes, router_node);

        OPENVINO_ASSERT(ov::replace_output_update_name(weights_out, router_node->output(0)), "MoERouter fusion failed");

        const auto topk_idx_consumers = actual_topk->output(1).get_target_inputs();
        std::shared_ptr<ov::op::v0::Convert> lazy_idx_convert;
        for (const auto& consumer_in : topk_idx_consumers) {
            auto* consumer_node = consumer_in.get_node();
            // After replacing absorbed_slice->output(0), any ShapeOf that only fed absorbed_slice has 1 target (absorbed_slice) and is dead
            if (absorbed_slice && ov::is_type<ov::op::util::ShapeOfBase>(consumer_node)) {
                const auto& shape_targets = consumer_node->output(0).get_target_inputs();
                if (shape_targets.empty() || (shape_targets.size() == 1 && shape_targets.begin()->get_node() == absorbed_slice.get())) {
                    continue;
                }
            }
            if (auto conv = ov::as_type<ov::op::v0::Convert>(consumer_node)) {
                if (conv->get_destination_type() == ov::element::i32) {
                    OPENVINO_ASSERT(ov::replace_output_update_name(conv->output(0), router_node->output(1)), "MoERouter fusion failed");
                    continue;
                }
            }
            if (actual_topk->get_index_element_type() == ov::element::i32) {
                consumer_in.replace_source_output(router_node->output(1));
            } else {
                if (!lazy_idx_convert) {
                    lazy_idx_convert = std::make_shared<ov::op::v0::Convert>(router_node->output(1), actual_topk->get_index_element_type());
                    ov::copy_runtime_info(actual_topk, lazy_idx_convert);
                }
                consumer_in.replace_source_output(lazy_idx_convert->output(0));
            }
        }
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(softmax_m, "FuseMoETopKSoftmaxRouter");
    this->register_matcher(matcher, callback);
}

FuseMoERouter::FuseMoERouter(const std::vector<ov::element::Type>& supported_activation_types) {
    add_matcher<FuseMoESoftmaxRouter>(supported_activation_types);
    add_matcher<FuseMoESigmoidRouter>(supported_activation_types);
    add_matcher<FuseMoETopKSoftmaxRouter>(supported_activation_types);
}

}  // namespace ov::intel_gpu
