// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <algorithm>
#include <unordered_set>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/precision_boundary.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;

namespace {

// one RoPE angle chain to keep in f32: the Sin or Cos, the nodes from the position Convert to its input, and the
// producers of the frequencies other than Constants (see collect_frequency_producers)
struct AngleChain {
    std::shared_ptr<ov::Node> trig;
    std::vector<std::shared_ptr<ov::Node>> nodes;
    std::vector<std::shared_ptr<ov::Node>> frequency_producers;
};

bool has_consumer_of_type(const ov::Output<ov::Node>& output, const ov::DiscreteTypeInfo& type) {
    const auto& targets = output.get_target_inputs();
    return std::any_of(targets.begin(), targets.end(), [&](const ov::Input<ov::Node>& input) {
        return input.get_node()->get_type_info() == type;
    });
}

// every consumer of the nodes belongs to a chain, or reads only the shape
bool consumers_within(const std::vector<std::shared_ptr<ov::Node>>& nodes,
                      const std::unordered_set<ov::Node*>& chain_nodes) {
    return std::all_of(nodes.begin(), nodes.end(), [&](const std::shared_ptr<ov::Node>& node) {
        for (const auto& output : node->outputs()) {
            for (const auto& input : output.get_target_inputs()) {
                const auto consumer = input.get_node();
                if (chain_nodes.count(consumer) == 0 && !ov::is_type<ov::op::util::ShapeOfBase>(consumer)) {
                    return false;
                }
            }
        }
        return true;
    });
}

// The frequencies are kept in f32 by the upward propagation of the marks through Constants, Broadcasts and elementwise
// operations, which stops at a Select or a Gather: e.g. Phi-3 LongRoPE selects long or short scaling factors with
// torch.where. Collects the producers of the frequencies when their floating-point inputs all come from Constants
// through value-preserving, elementwise, Select or Gather operations, so that they are marked with the chain. The walk
// follows the floating-point inputs only (not a condition, indices or a target shape) and is bounded. The Constants
// are not returned: the upward propagation of the marks in ConvertPrecision marks them after the downward one, which
// would otherwise spread a mark set by this pass to the other consumers of a shared Constant. Returns no producer when
// the walk fails.
std::vector<std::shared_ptr<ov::Node>> collect_frequency_producers(const ov::Output<ov::Node>& frequencies) {
    constexpr size_t max_nodes = 32;
    std::vector<std::shared_ptr<ov::Node>> nodes;
    std::unordered_set<ov::Node*> visited;
    std::vector<std::shared_ptr<ov::Node>> to_visit{frequencies.get_node_shared_ptr()};
    while (!to_visit.empty()) {
        const auto node = to_visit.back();
        to_visit.pop_back();
        if (!visited.insert(node.get()).second) {
            continue;
        }
        if (visited.size() > max_nodes) {
            return {};
        }
        if (ov::is_type<v0::Constant>(node)) {
            continue;
        }
        nodes.push_back(node);
        const bool type_keeping_convert =
            ov::is_type<v0::Convert>(node) && node->get_input_element_type(0) == node->get_output_element_type(0);
        if (!type_keeping_convert && !ov::is_type_any_of<v1::Select,
                                                         ov::op::util::GatherBase,
                                                         v0::Concat,
                                                         v1::Reshape,
                                                         v0::Unsqueeze,
                                                         v0::Squeeze,
                                                         v1::Transpose,
                                                         ov::op::util::BroadcastBase,
                                                         ov::op::util::BinaryElementwiseArithmetic,
                                                         ov::op::util::UnaryElementwiseArithmetic>(node)) {
            return {};
        }
        for (const auto& input : node->input_values()) {
            if (input.get_element_type().is_real()) {
                to_visit.push_back(input.get_node_shared_ptr());
            }
        }
    }
    return nodes;
}

// Inserts a Convert keeping the type between the Sin/Cos and each of its consumers, see the class description. One
// Convert per consumer: the marks propagated up from a precision sensitive consumer through its Convert do not reach
// the other consumers. PR #38368 proposes a similar boundary (one per Sin/Cos, untagged) for GPU
// DisableFP16CompForDirectMultiplySinCos: to be shared when the passes are merged.
bool insert_boundaries(const std::shared_ptr<ov::Node>& trig) {
    bool inserted = false;
    for (auto input : trig->output(0).get_target_inputs()) {
        const auto consumer = input.get_node()->shared_from_this();
        if (ov::is_type_any_of<v0::Result, v0::Convert>(consumer) ||
            ov::is_conversion_disabled(consumer, ov::element::f32, ov::element::f16)) {
            continue;
        }
        const auto boundary = std::make_shared<v0::Convert>(trig, trig->get_output_element_type(0));
        // deterministic: independent of the order of the consumers
        boundary->set_friendly_name(trig->get_friendly_name() + "/rope_angle_boundary/" +
                                    consumer->get_friendly_name() + ":" + std::to_string(input.get_index()));
        ov::copy_runtime_info(trig, boundary);
        ov::mark_as_precision_boundary(boundary);
        input.replace_source_output(boundary);
        inserted = true;
    }
    return inserted;
}

}  // namespace

bool ov::pass::DisableFP16CompForRopeAngles::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(DisableFP16CompForRopeAngles);
    using namespace ov::pass::pattern;

    auto position_source = any_input([](const ov::Output<ov::Node>& output) {
        return output.get_element_type().is_integral_number() && !ov::is_type<v0::Constant>(output.get_node());
    });
    auto position_convert = wrap_type<v0::Convert>({position_source}, type_matches(element::f32));
    auto position_broadcast = optional<v3::Broadcast>({position_convert, any_input()});
    auto positions = optional<v1::Reshape, v0::Unsqueeze>({position_broadcast, any_input()});
    auto frequencies = any_input(type_matches(element::f32));
    // positions are the second MatMul input in HF exports, the first one with torch.outer
    auto matmul_freq_first = wrap_type<v0::MatMul>({frequencies, positions});
    auto matmul_freq_second = wrap_type<v0::MatMul>({positions, frequencies});
    auto multiply = wrap_type<v1::Multiply>({positions, frequencies});
    auto angle = matmul_freq_first | matmul_freq_second | multiply;
    auto angle_reshape = optional<v1::Reshape>({angle, any_input()});
    auto angle_transpose = optional<v1::Transpose>({angle_reshape, any_input()});
    // the angles duplicated by torch.cat((freqs, freqs), dim=-1)
    auto concat = wrap_type<v0::Concat>({angle_transpose, angle_transpose}, [](const ov::Output<ov::Node>& output) {
        const auto node = output.get_node();
        return node->input_value(0) == node->input_value(1);
    });
    auto table = angle_transpose | concat;
    auto trig = wrap_type<v0::Sin, v0::Cos>({table}, type_matches(element::f32));
    auto matcher = std::make_shared<Matcher>(trig, "DisableFP16CompForRopeAngles");

    bool is_changed = false;
    std::vector<AngleChain> chains;
    for (const auto& node : model->get_ordered_ops()) {
        // the bodies of If, Loop and TensorIterator are separate models, which ConvertPrecision converts too
        const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node);
        if (multi_subgraph && multi_subgraph->get_transformations_allowed()) {
            is_changed |= ov::op::util::process_subgraph(*this, node);
        }
        if (!ov::is_type_any_of<v0::Sin, v0::Cos>(node) || !matcher->match(node->output(0)) ||
            transformation_callback(node)) {
            continue;
        }
        const auto table_output = node->input_value(0);
        if (!has_consumer_of_type(table_output, v0::Sin::get_type_info_static()) ||
            !has_consumer_of_type(table_output, v0::Cos::get_type_info_static())) {
            continue;
        }
        const auto& pattern_map = matcher->get_pattern_value_map();
        AngleChain chain{node, {}, collect_frequency_producers(pattern_map.at(frequencies))};
        // absent optionals and the alternatives of the angle operation that did not match are not bound
        for (const auto& label : {position_convert,
                                  position_broadcast,
                                  positions,
                                  matmul_freq_first,
                                  matmul_freq_second,
                                  multiply,
                                  angle_reshape,
                                  angle_transpose,
                                  concat}) {
            if (pattern_map.count(label)) {
                chain.nodes.push_back(pattern_map.at(label).get_node_shared_ptr());
            }
        }
        chains.push_back(std::move(chain));
    }

    // the nodes of the matched chains, their frequency producers included or not
    const auto chain_nodes = [&](bool with_producers) {
        std::unordered_set<ov::Node*> nodes;
        for (const auto& chain : chains) {
            nodes.insert(chain.trig.get());
            for (const auto& chain_node : chain.nodes) {
                nodes.insert(chain_node.get());
            }
            if (with_producers) {
                for (const auto& producer : chain.frequency_producers) {
                    nodes.insert(producer.get());
                }
            }
        }
        return nodes;
    };

    // Drop the chains whose nodes have consumers outside of the matched chains: marking them would drag those
    // consumers into f32. Dropping a chain can invalidate another one sharing nodes with it, so iterate.
    bool dropped = true;
    while (dropped) {
        const auto nodes = chain_nodes(false);
        const auto size = chains.size();
        chains.erase(std::remove_if(chains.begin(),
                                    chains.end(),
                                    [&](const AngleChain& chain) {
                                        return !consumers_within(chain.nodes, nodes);
                                    }),
                     chains.end());
        dropped = chains.size() != size;
    }

    // The producers of the frequencies are kept with the chain under the same condition. If they have other consumers,
    // only they are left out: the chain itself is still kept in f32.
    dropped = true;
    while (dropped) {
        const auto nodes = chain_nodes(true);
        dropped = false;
        for (auto& chain : chains) {
            if (!consumers_within(chain.frequency_producers, nodes)) {
                chain.frequency_producers.clear();
                dropped = true;
            }
        }
    }

    // only the insertion of the boundaries changes the graph, the marks are rt_info
    for (const auto& chain : chains) {
        for (const auto& chain_node : chain.nodes) {
            ov::disable_conversion(chain_node, element::f16);
        }
        for (const auto& producer : chain.frequency_producers) {
            ov::disable_conversion(producer, element::f16);
        }
        ov::disable_conversion(chain.trig, element::f16);
        is_changed |= insert_boundaries(chain.trig);
    }
    return is_changed;
}
