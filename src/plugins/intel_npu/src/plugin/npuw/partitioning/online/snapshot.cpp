// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snapshot.hpp"

#include "../../logging.hpp"
#include "../../util.hpp"
#include "../patterns/avoid.hpp"
#include "../patterns/compute.hpp"
#include "../patterns/gqa.hpp"
#include "../patterns/moe.hpp"
#include "../patterns/sdpa.hpp"
#include "group.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/opsets/opset1.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/util/common_util.hpp"
#include "utils/utils.hpp"

using ov::npuw::online::Group;
using ov::npuw::online::Repeated;
using ov::npuw::online::Snapshot;
using ov::npuw::online::detail::GPtrSet;
using ov::npuw::online::detail::MICVec;
using ov::npuw::online::detail::OVNodePtr;
using ov::npuw::online::detail::OVNodeSet;
using ov::npuw::online::detail::OVPortsMap;
using ov::npuw::online::detail::PairMICVecIO;
using ov::npuw::online::detail::Uniques;

namespace ov {
namespace npuw {
namespace online {
namespace detail {

bool isOp(const std::shared_ptr<ov::Node>& node) {
    if (ov::op::util::is_constant(node) || ov::op::util::is_parameter(node) || ov::op::util::is_output(node)) {
        return false;
    }
    if (ov::is_type<ov::opset1::Convert>(node)) {
        if (node->output(0).get_target_inputs().size() > 1) {
            // If a Convert node has > 1 reader(s), it is not a simple straight Weight
            // convert we could discard from the partitioning
            return true;
        }
        auto target_input = node->get_input_source_output(0);
        auto parent_node = target_input.get_node()->shared_from_this();
        if (ov::op::util::is_constant(parent_node)) {
            return false;
        }
    }
    return true;
}

std::vector<ov::element::Type> getConstsPrecision(const std::shared_ptr<ov::Node>& node) {
    NPUW_ASSERT(!ov::op::util::is_constant(node) && !ov::op::util::is_parameter(node) &&
                !ov::op::util::is_output(node));

    std::vector<ov::element::Type> precisions;

    for (size_t i = 0; i < node->inputs().size(); ++i) {
        auto target_input = node->get_input_source_output(i);
        auto ov_node_parent = target_input.get_node()->shared_from_this();

        if (ov::is_type<ov::opset1::Convert>(ov_node_parent)) {
            auto target_op_input = ov_node_parent->get_input_source_output(0);
            auto parent_op_node = target_op_input.get_node()->shared_from_this();

            if (ov::op::util::is_constant(parent_op_node)) {
                precisions.push_back(parent_op_node->get_element_type());
            }
        }
    }

    return precisions;
}

}  // namespace detail
}  // namespace online
}  // namespace npuw
}  // namespace ov

namespace {

using NodeSPtr = std::shared_ptr<ov::Node>;
using ov::npuw::online::Repeated;
using ov::npuw::online::detail::GPtrSet;

bool isRegularResultCase(const std::unordered_map<std::shared_ptr<Repeated>, GPtrSet>& reptag_to_gset,
                         const std::unordered_map<std::string, NodeSPtr>& node_id_cache,
                         const std::map<std::string, std::vector<std::set<std::string>>>& m_layer_matches) {
    auto getReadersMask = [](const NodeSPtr& node_ptr) {
        // each element of the vector is
        // the number of ov::Result readers for the corresponding output
        std::vector<int> mask;
        for (auto&& output_desc : node_ptr->outputs()) {
            auto readers = output_desc.get_target_inputs();
            int result_count = 0;
            for (auto&& r : readers) {
                auto reader_node_ptr = r.get_node()->shared_from_this();
                if (ov::op::util::is_output(reader_node_ptr)) {
                    result_count++;
                }
            }
            mask.push_back(result_count);
        }
        return mask;
    };

    for (const auto& reptag_and_gset : reptag_to_gset) {
        auto reptag = reptag_and_gset.first;
        auto gset = reptag_and_gset.second;

        auto matches = m_layer_matches.at(reptag->id());

        if (gset.size() <= 1) {
            continue;
        }

        auto firstGroup = *(gset.begin());
        for (auto output_layer : firstGroup->getOutputs()) {
            // this is the reference mask expected from all other matched layers
            // in the remaining groups of the repeated block
            auto expected_readers_mask = getReadersMask(output_layer);

            auto this_layer_name = output_layer->get_friendly_name();
            auto layer_bank_iter = std::find_if(matches.begin(), matches.end(), [&](const std::set<std::string>& lrs) {
                return lrs.count(this_layer_name) > 0;
            });

            NPUW_ASSERT(layer_bank_iter != matches.end());

            // match output layers across all groups in the repeated block
            // and compare their readers mask
            for (const auto& layer_name : *layer_bank_iter) {
                auto layer_ptr = node_id_cache.at(layer_name);
                auto actual_readers_mask = getReadersMask(layer_ptr);

                if (actual_readers_mask != expected_readers_mask) {
                    LOG_INFO("This is NOT a regular result case. Readers mask mismatch found for "
                             << layer_name << " and " << this_layer_name << " output layers.");
                    return false;
                }
            }
        }
    }

    return true;
}

bool isRegularParameterCase(const std::unordered_map<std::shared_ptr<Repeated>, GPtrSet>& reptag_to_gset,
                            const std::unordered_map<std::string, NodeSPtr>& node_id_cache,
                            const std::map<std::string, std::vector<std::set<std::string>>>& m_layer_matches) {
    auto getProducersMask = [](const NodeSPtr& node_ptr) {
        // each element of the vector is
        // the flag indicating ov::Parameter producer for the corresponding input
        std::vector<bool> mask;
        for (auto&& input_desc : node_ptr->inputs()) {
            auto producer_ptr = input_desc.get_source_output().get_node()->shared_from_this();
            mask.push_back(ov::op::util::is_parameter(producer_ptr));
        }
        return mask;
    };

    for (const auto& reptag_and_gset : reptag_to_gset) {
        auto reptag = reptag_and_gset.first;
        auto gset = reptag_and_gset.second;

        auto matches = m_layer_matches.at(reptag->id());

        if (gset.size() <= 1) {
            continue;
        }

        // Iterate over ALL groups' input layers instead of only the first group's.
        // A group whose boundary node reads exclusively from ov::Parameters (e.g.
        // the first transformer layer reading inputs_embeds) may not expose that
        // node via getInputs() — getInputs() filters out nodes whose only external
        // producers satisfy !isOp() (Parameter/Constant). Any sibling group in the
        // repeated set will have the corresponding boundary node in its getInputs()
        // (its producer is a computation node from the preceding group). That node's
        // match bank also contains the first-layer node, which will show a different
        // producers mask — exactly the mismatch we need to detect.
        for (const auto& gptr : gset) {
            for (auto input_layer : gptr->getInputs()) {
                // this is the reference mask expected from all other matched layers
                // in the remaining groups of the repeated block
                auto expected_producers_mask = getProducersMask(input_layer);

                auto this_layer_name = input_layer->get_friendly_name();
                auto layer_bank_iter =
                    std::find_if(matches.begin(), matches.end(), [&](const std::set<std::string>& lrs) {
                        return lrs.count(this_layer_name) > 0;
                    });

                NPUW_ASSERT(layer_bank_iter != matches.end());

                // match input layers across all groups in the repeated block
                // and compare their producers mask
                for (const auto& layer_name : *layer_bank_iter) {
                    auto layer_ptr = node_id_cache.at(layer_name);
                    auto actual_producers_mask = getProducersMask(layer_ptr);
                    if (actual_producers_mask != expected_producers_mask) {
                        LOG_INFO("This is NOT a regular parameter case. Producers mask mismatch found for "
                                 << layer_name << " and " << this_layer_name << " input layers.");
                        return false;
                    }
                }
            }
        }
    }

    return true;
}

bool isRegularCrossGroupConsumerCase(const std::unordered_map<std::shared_ptr<Repeated>, GPtrSet>& reptag_to_gset,
                                     const std::unordered_map<std::string, NodeSPtr>& node_id_cache,
                                     const std::map<std::string, std::vector<std::set<std::string>>>& m_layer_matches) {
    // Build a map: node name -> group, covering all nodes that belong to a repeated block group.
    std::unordered_map<std::string, std::shared_ptr<ov::npuw::online::Group>> node_name_to_group;
    for (const auto& reptag_and_gset : reptag_to_gset) {
        for (const auto& gptr : reptag_and_gset.second) {
            for (const auto& node : gptr->getContent()) {
                node_name_to_group[node->get_friendly_name()] = gptr;
            }
            for (const auto& node : gptr->getOutputs()) {
                node_name_to_group[node->get_friendly_name()] = gptr;
            }
            for (const auto& node : gptr->getInputs()) {
                node_name_to_group[node->get_friendly_name()] = gptr;
            }
        }
    }

    // For each repeated block, check that the "has external non-Result reader" flag
    // is consistent across all instances within each operation bank.
    for (const auto& reptag_and_gset : reptag_to_gset) {
        const auto& reptag = reptag_and_gset.first;

        if (reptag_and_gset.second.size() <= 1) {
            continue;
        }

        for (const auto& bank : m_layer_matches.at(reptag->id())) {
            // Compute the mask per bank entry: vector<bool> per output port indicating
            // whether that port has at least one reader outside the node's own group.
            std::optional<std::vector<bool>> expected_mask;
            for (const auto& layer_name : bank) {
                auto layer_ptr = node_id_cache.at(layer_name);
                auto group_it = node_name_to_group.find(layer_name);
                auto this_group = (group_it != node_name_to_group.end()) ? group_it->second : nullptr;

                std::vector<bool> mask;
                for (auto&& output_desc : layer_ptr->outputs()) {
                    // This check decides only if F16IC can be used. F16IC converts only f32 ports
                    // to f16. Ports of other types (f16, i64, boolean, ...) keep their type,
                    // so a mismatch on them does not affect F16IC.
                    if (output_desc.get_element_type() != ov::element::f32) {
                        mask.push_back(false);
                        continue;
                    }
                    bool has_external = false;
                    for (auto&& r : output_desc.get_target_inputs()) {
                        auto reader_ptr = r.get_node()->shared_from_this();
                        if (ov::op::util::is_output(reader_ptr)) {
                            continue;  // ov::Result readers are handled by isRegularResultCase
                        }
                        auto reader_group_it = node_name_to_group.find(reader_ptr->get_friendly_name());
                        if (reader_group_it == node_name_to_group.end() || reader_group_it->second != this_group) {
                            has_external = true;
                            break;
                        }
                    }
                    mask.push_back(has_external);
                }

                if (!expected_mask.has_value()) {
                    expected_mask = mask;
                } else if (*expected_mask != mask) {
                    LOG_INFO("This is NOT a regular cross-group consumer case. "
                             << "Cross-group consumer pattern mismatch for layer " << layer_name << " in bank.");
                    return false;
                }
            }
        }
    }

    return true;
}

}  // namespace

using ov::npuw::online::detail::getConstsPrecision;
using ov::npuw::online::detail::isOp;

void Snapshot::buildGraph() {
    LOG_INFO("Online partitioning: parsing OV Model to initial groups...");
    LOG_BLOCK();

    size_t gid = 0;  // unique group id

    // Traverse OV layers
    for (const auto& ov_node : m_model->get_ordered_ops()) {
        if (!isOp(ov_node)) {
            continue;
        }
        m_node_to_prod_cons->insert({ov_node, {}});

        auto nh = m_graph->create();
        auto group = std::make_shared<Group>(ov_node, gid, nh, m_graph, shared_from_this());
        group->addWeightsPrecision(getConstsPrecision(ov_node));
        m_graph->meta(nh).set(group);
        m_node_to_gr->emplace(std::make_pair(ov_node, group));
        ++gid;
    }

    using namespace ov::npuw::util::at;

    for (const auto& nh : m_graph->sorted()) {
        const auto& gptr = m_graph->meta(nh).get<Group::GPtr>();
        auto ov_node = gptr->getInitialNode();

        for (size_t i = 0; i < ov_node->outputs().size(); ++i) {
            const auto target_outputs = ov_node->get_output_target_inputs(i);

            for (const auto& target_output : target_outputs) {
                auto ov_node_child = target_output.get_node()->shared_from_this();

                // Insert readers from other layers
                _(m_node_to_prod_cons).at(ov_node).second.insert(ov_node_child);

                // Save ports for repeated blocks pipeline
                m_ports_map.insert({{ov_node, ov_node_child}, {i, target_output.get_index()}});

                if (!isOp(ov_node_child)) {
                    continue;
                }
                const Group::GPtr& gr_child = _(m_node_to_gr).at(ov_node_child);
                if (!m_graph->linked(nh, gr_child->getHandle())) {
                    m_graph->link(nh, gr_child->getHandle());
                }
            }
        }  // for(outputs)

        for (size_t i = 0; i < ov_node->inputs().size(); ++i) {
            auto target_input = ov_node->get_input_source_output(i);
            auto ov_node_parent = target_input.get_node()->shared_from_this();

            // Insert writers from other layers
            _(m_node_to_prod_cons).at(ov_node).first.insert(ov_node_parent);

            // Save ports for repeated blocks pipeline
            m_ports_map.insert({{ov_node_parent, ov_node}, {target_input.get_index(), i}});

            if (!isOp(ov_node_parent)) {
                continue;
            }

            const Group::GPtr& gr_parent = _(m_node_to_gr).at(ov_node_parent);
            if (!m_graph->linked(gr_parent->getHandle(), nh)) {
                m_graph->link(gr_parent->getHandle(), nh);
            }
        }  // for(inputs)
    }  // for(get_ordered_ops)

    LOG_DEBUG("Initial number of groups: " << graphSize());
    LOG_INFO("DONE.");
}

void Snapshot::splitMixedPrecision() {
    LOG_INFO("Online partitioning: executing splitMixedPrecision pass...");
    LOG_BLOCK();

    auto reptag_to_gset = repeating();
    // Iterate over repeated blocks
    for (const auto& elem : reptag_to_gset) {
        auto reptag = elem.first;
        auto gset = elem.second;

        // Fill a map of ordered consts precisions to a Group
        std::unordered_map<std::vector<ov::element::Type>, GPtrSet> prec_to_new_gset;
        for (const auto& gptr : gset) {
            prec_to_new_gset[gptr->getConstsPrecision()].insert(gptr);
        }

        // In case all precisions match - skip
        if (prec_to_new_gset.size() == 1) {
            continue;
        }

        // Otherwise need to split repeated block based on consts precisions
        for (const auto& elem : prec_to_new_gset) {
            // Assign new reptags - basically create a new repeated block
            std::shared_ptr<Repeated> rep = std::make_shared<Repeated>(getNextRepId());

            LOG_VERB("Identified mixed precision, splitting a new repeated block of " << elem.second.size()
                                                                                      << " groups.");

            for (const auto& gptr : elem.second) {
                gptr->setRepeated(rep);
            }
        }
    }

    LOG_INFO("DONE");
}

void Snapshot::splitIrregularOutputs() {
    // Copies of a repeated block can only be folded together if they expose the same output layers.
    // Some copies may expose an extra one, e.g. hidden-state taps consumed by a speculative decoding draft model.

    LOG_INFO("Online partitioning: executing splitIrregularOutputs pass...");
    LOG_BLOCK();

    // Output layer identity within a block: metadesc + reptrack (IDs instead of pointers for a stable order).
    using RetrackDesc = std::vector<std::size_t>;
    using LayerDesc = std::string;
    using OutputsDesc = std::set<std::pair<LayerDesc, RetrackDesc>>;

    auto getOutputDesc = [this](const Group::GPtr& group) {
        OutputsDesc outputs;
        for (const auto& layer : group->getOutputs()) {
            LayerDesc layer_desc = getMetaDesc(layer);
            RetrackDesc reptrack_desc;
            for (const auto& reptrack : group->getReptrack(layer)) {
                reptrack_desc.push_back(reptrack->m_id);
            }
            outputs.emplace(layer_desc, reptrack_desc);
        }
        return outputs;
    };

    for (const auto& [id, group_set] : repeating()) {
        std::map<OutputsDesc, GPtrSet> outputs_to_group;
        for (const auto& group : group_set) {
            outputs_to_group[getOutputDesc(group)].insert(group);
        }

        if (outputs_to_group.size() == 1) {
            continue;
        }

        for (const auto& [outputs, group] : outputs_to_group) {
            auto rep = std::make_shared<Repeated>(getNextRepId());
            LOG_INFO("Identified irregular Outputs, splitting a new repeated block of "
                     << group.size() << " groups with " << outputs.size() << " outputs.");
            for (const auto& gptr : group) {
                gptr->setRepeated(rep);
            }
        }
    }

    LOG_INFO("DONE");
}

void Snapshot::singleGroup() {
    LOG_INFO("Online partitioning: executing singleGroup pass...");
    LOG_BLOCK();

    auto nh = m_graph->create();
    auto group = std::make_shared<Group>(0, nh, m_graph, shared_from_this());
    m_graph->meta(nh).set(group);

    for (const auto& node : m_model->get_ordered_ops()) {
        if (ov::op::util::is_parameter(node)) {
            auto readers = node->output(0).get_target_inputs();
            for (auto&& r : readers) {
                group->addInput(r.get_node()->shared_from_this());
            }
        } else if (ov::op::util::is_output(node)) {
            group->addOutput(node->input(0).get_source_output().get_node_shared_ptr());
        } else if (isOp(node)) {
            group->addContent(node);
        }
    }  // for (get_ordered_ops)

    NPUW_ASSERT(graphSize() == 1);

    LOG_INFO("DONE.");
}

void Snapshot::collectLHF() {
    LOG_INFO("Online partitioning: executing collectLHF pass...");
    LOG_BLOCK();

    // iterate it topological order
    for (const auto& nh : m_graph->sorted()) {
        // skip if removed by fuse
        if (!m_graph->contains(nh)) {
            continue;
        }
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        auto producers = group->srcNodes();
        if (producers.size() == 1) {
            auto prod = producers.at(0);
            if (prod->dstNodes().size() == 1) {
                const Group::GPtr& prod_group = m_graph->meta(prod).get<Group::GPtr>();
                if (group->isFrozen() || prod_group->isFrozen()) {
                    continue;
                }
                if (group->avoidedTargets() != prod_group->avoidedTargets()) {
                    continue;
                }
                // stop merging groups if the graph is already small enough
                if (graphSize() <= m_ctx.min_graph_size) {
                    break;
                }
                group->fuse(prod_group);
            }
        }
    }

    LOG_INFO("DONE");
}

void Snapshot::fuseRemnantsExtended() {
    LOG_INFO("Online partitioning: executing fuseRemnantsExtended pass...");
    LOG_BLOCK();

    repeat([&] {
        fuseRemnants();
    });
    repeat([&] {
        fuseInputs();
    });

    LOG_INFO("DONE");
}

void Snapshot::fuseRemnants() {
    LOG_INFO("Online partitioning: executing fuseRemnants pass...");
    LOG_BLOCK();

    // iterate it topological order
    for (const auto& nh : m_graph->sorted()) {
        // skip if removed by fuseWith
        if (!m_graph->contains(nh)) {
            continue;
        }
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        if (group->isFrozen()) {
            continue;
        }
        auto consumers = group->dstNodes();
        if (!consumers.empty()) {
            std::sort(consumers.begin(),
                      consumers.end(),
                      [&](const own::ade::NodeHandle& nh1, const own::ade::NodeHandle& nh2) {
                          Group::GPtr g1 = m_graph->meta(nh1).get<Group::GPtr>();
                          Group::GPtr g2 = m_graph->meta(nh2).get<Group::GPtr>();
                          return g1->size() < g2->size();
                      });
            for (const auto& cons : consumers) {  // FIXME: pick the smallest flops
                Group::GPtr cons_group = m_graph->meta(cons).get<Group::GPtr>();
                if (!group->hasCycle(cons_group)) {
                    if (!cons_group->isFrozen() && group->avoidedTargets() == cons_group->avoidedTargets()) {
                        group->fuseWith(cons_group);
                        break;
                    }
                }
            }
            // stop merging groups if the graph is already small enough
            if (graphSize() <= m_ctx.min_graph_size) {
                break;
            }
        }
    }

    LOG_INFO("DONE");
}

void Snapshot::fuseInputs() {
    LOG_INFO("Online partitioning: executing fuseInputs pass...");
    LOG_BLOCK();

    // iterate it topological order
    for (const auto& nh : m_graph->sorted()) {
        // skip if removed by fuseInputs
        if (!m_graph->contains(nh)) {
            continue;
        }
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();

        std::pair<Group::GPtr, Group::GPtr> inputs_to_fuse{nullptr, nullptr};
        auto src_nodes = group->srcNodes();
        for (size_t i = 0; i < src_nodes.size(); ++i) {
            const auto& prod_nh = src_nodes[i];
            const Group::GPtr& group_prod = m_graph->meta(prod_nh).get<Group::GPtr>();
            if (group_prod->isFrozen()) {
                continue;
            }
            inputs_to_fuse.first = group_prod;  // set the first candidate

            // Double loop here since we need to consider every pair of inputs
            for (size_t j = i + 1; j < src_nodes.size(); ++j) {
                const auto& prod_nh_other = src_nodes[j];
                const Group::GPtr& group_prod_other = m_graph->meta(prod_nh_other).get<Group::GPtr>();
                if (group_prod_other->isFrozen()) {
                    continue;
                }
                if (!group_prod->hasCycle(group_prod_other) && !group_prod_other->hasCycle(group_prod)) {
                    // no cycles -> fusion allowed
                    inputs_to_fuse.second = std::move(group_prod_other);
                    break;
                }
            }
            // Found 2 inputs to fuse
            if (inputs_to_fuse.first && inputs_to_fuse.second) {
                if (inputs_to_fuse.first->avoidedTargets() != inputs_to_fuse.second->avoidedTargets()) {
                    inputs_to_fuse = {nullptr, nullptr};
                    continue;
                }
                group->fuseInputs(inputs_to_fuse);
                break;
            }
        }

        // stop merging groups if the graph is already small enough
        if (graphSize() <= m_ctx.min_graph_size) {
            break;
        }
    }

    LOG_INFO("DONE");
}

void Snapshot::markInternalCompute() {
    LOG_INFO("Online partitioning: executing markInternalCompute pass...");
    LOG_BLOCK();

    // Iterate over groups and drop all "fake" tags.
    // It's done for markInternalCompute pass to work properly if
    // there are multiple tags used to not split internal patterns.
    for (const auto& nh : m_graph->sorted()) {
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        if (!group->isolatedTag().empty() && group->isolatedTag() == "fake") {
            group->dontIsolate();
        }
    }

    // iterate it topological order
    for (const auto& nh : m_graph->sorted()) {
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        if (!group->specialTags().empty() || !group->repeated()) {  // we only need repeated groups with empty tags
            continue;
        }

        // We need to filter out compute group
        // with all of it's producers and consumers have the same tags
        std::unordered_set<std::string> prod_cons_tags;
        for (const auto& prod_nh : group->srcNodes()) {
            Group::GPtr group_prod = m_graph->meta(prod_nh).get<Group::GPtr>();
            prod_cons_tags.insert(group_prod->specialTags());
        }
        for (const auto& cons_nh : group->dstNodes()) {
            Group::GPtr group_cons = m_graph->meta(cons_nh).get<Group::GPtr>();
            prod_cons_tags.insert(group_cons->specialTags());
        }
        if (prod_cons_tags.size() == 1 && !(*prod_cons_tags.begin()).empty()) {
            Group::GPtr group_with_tag = nullptr;
            if (group->srcNodes().empty()) {
                NPUW_ASSERT(!group->dstNodes().empty());
                const auto cons_nh = group->dstNodes().at(0);  // all tags are the same, pick either group
                group_with_tag = m_graph->meta(cons_nh).get<Group::GPtr>();
            } else {
                const auto prod_nh = group->srcNodes().at(0);  // all tags are the same, pick either group
                group_with_tag = m_graph->meta(prod_nh).get<Group::GPtr>();
            }

            NPUW_ASSERT(group_with_tag);
            NPUW_ASSERT(!group_with_tag->isolatedTag().empty());
            if (group_with_tag->isolatedTag() !=
                "compute") {  // this pass only operates with "compute" tag set by COMPUTE pipeline
                continue;
            }
            group->isolate(group_with_tag->isolatedTag());
        }
    }

    LOG_INFO("DONE");
}

void Snapshot::resetExcludedRep() {
    for (const auto& nh : m_graph->sorted()) {
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        auto rep = group->repeated();
        if (rep) {
            rep->resetExclude();
        }
    }
}

void Snapshot::earlyAvoids() {
    LOG_INFO("Online partitioning: executing earlyAvoids pass...");
    LOG_BLOCK();

    ov::pass::GraphRewrite rewr;
    bool handle_patterns = false;

    for (const auto& avoid : m_ctx.avoids) {
        switch (avoid.type) {
        case PatternType::OP: {
            for (const auto& nh : m_graph->sorted()) {
                Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
                // This pass should only be called at the very beginning,
                // thus check and match only the single initial layer
                if (group->getInitialNode()->description() == avoid.pattern) {
                    group->avoid(avoid.device);
                }
            }
            break;
        }
        case PatternType::PATTERN: {
            // FIXME: refactor as more patterns are supported
            if (avoid.pattern != "RMSNorm" && avoid.pattern != "SinCos" && avoid.pattern != "GemmaRoPE" &&
                avoid.pattern != "FloorModFP32" && avoid.pattern != "CumSumSinGen" &&
                avoid.pattern != "BoxMullerNoise" && avoid.pattern != "AngleComplex") {
                LOG_WARN("OPENVINO_NPUW_AVOID only supports RMSNorm, SinCos, GemmaRoPE, "
                         "FloorModFP32, CumSumSinGen, BoxMullerNoise "
                         "and AngleComplex as patterns "
                         "(don't confuse with operations). "
                         "Avoid pattern "
                         << avoid.pattern << " is skipped!");
                break;
            }
            handle_patterns = true;
            if (avoid.pattern == "RMSNorm") {
                rewr.add_matcher<ov::npuw::patterns::avoid::RMSNorm>(shared_from_this(), avoid.device);
            } else if (avoid.pattern == "SinCos") {
                rewr.add_matcher<ov::npuw::patterns::avoid::SinCos>(shared_from_this(), avoid.device);
            } else if (avoid.pattern == "GemmaRoPE") {
                rewr.add_matcher<ov::npuw::patterns::avoid::GemmaRoPE>(shared_from_this(), avoid.device);
            } else if (avoid.pattern == "FloorModFP32") {
                rewr.add_matcher<ov::npuw::patterns::avoid::FloorModFP32>(shared_from_this(), avoid.device);
            } else if (avoid.pattern == "CumSumSinGen") {
                rewr.add_matcher<ov::npuw::patterns::avoid::CumSumSinGen>(shared_from_this(), avoid.device);
            } else if (avoid.pattern == "BoxMullerNoise") {
                rewr.add_matcher<ov::npuw::patterns::avoid::BoxMullerNoise>(shared_from_this(), avoid.device);
            } else if (avoid.pattern == "AngleComplex") {
                rewr.add_matcher<ov::npuw::patterns::avoid::AngleComplex>(shared_from_this(), avoid.device);
            }

            break;
        }
        }
    }

    if (handle_patterns) {
        // Check the model for all specified patterns
        rewr.run_on_model(m_model);
    }

    LOG_INFO("DONE.");
}

void Snapshot::earlyRegroup() {
    LOG_INFO("Online partitioning: executing earlyRegroup pass...");
    LOG_BLOCK();

    ov::pass::GraphRewrite rewr;
    ov::pass::GraphRewrite rewr_fake;
    bool handle_patterns = false;

    for (const auto& isolate : m_ctx.isolates) {
        switch (isolate.type) {
        case PatternType::OP: {
            for (const auto& nh : m_graph->sorted()) {
                Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
                // This pass should only be called at the very beginning,
                // thus check and match only the single initial layer
                if (group->getInitialNode()->description() == isolate.pattern) {
                    group->isolate(isolate.tag);
                }
            }
            break;
        }
        case PatternType::PATTERN: {
            bool pattern_handled = false;
            if (m_ctx.subgraph_patterns != nullptr) {
                pattern_handled =
                    m_ctx.subgraph_patterns->register_matcher(rewr, shared_from_this(), isolate.pattern, isolate.tag);
                handle_patterns = pattern_handled || handle_patterns;
            }
            if (!pattern_handled) {
                // Keep the legacy built-in matcher list as a fallback so existing ISOLATE pattern names
                // continue to work unchanged when they are not handled by the injected pattern registry.
#define HNDL(p)                                                                            \
    if (isolate.pattern == #p) {                                                           \
        rewr.add_matcher<ov::npuw::patterns::compute::p>(shared_from_this(), isolate.tag); \
        pattern_handled = true;                                                            \
    }
#define HNDL_FAKE(p)                                                                            \
    if (isolate.pattern == #p) {                                                                \
        rewr_fake.add_matcher<ov::npuw::patterns::compute::p>(shared_from_this(), isolate.tag); \
        pattern_handled = true;                                                                 \
    }
#define HNDL_ATTN(p)                                                                    \
    if (isolate.pattern == #p) {                                                        \
        rewr.add_matcher<ov::npuw::patterns::attn::p>(shared_from_this(), isolate.tag); \
        pattern_handled = true;                                                         \
    }
#define HNDL_MOE(p)                                                                    \
    if (isolate.pattern == #p) {                                                       \
        rewr.add_matcher<ov::npuw::patterns::moe::p>(shared_from_this(), isolate.tag); \
        pattern_handled = true;                                                        \
    }
                HNDL(RMSNorm);
                HNDL(RMSNorm2);
                HNDL(RMSNorm3);
                HNDL(RMSNorm4);
                HNDL(DQMatMulCWu4);
                HNDL(DQMatMulGQu4);
                HNDL(DQMatMulCWi4);
                HNDL(DQMatMulGQi4);
                HNDL(DQMatMulConv);
                HNDL(VocabMatMul);
                HNDL(VariadicSplit);
                HNDL_MOE(GPTOSSExpert);
                HNDL_MOE(GPTOSSRouter);
                HNDL_MOE(Qwen3Expert);
                HNDL_MOE(Qwen3Router);
                HNDL_MOE(Gemma4Expert);
                HNDL_MOE(Gemma4Router);
                HNDL_MOE(BatchedExpert);
                HNDL_FAKE(FakeConvert);
                HNDL_FAKE(FakeQuantize);
                HNDL_ATTN(SDPA);
                HNDL_ATTN(SDPADecomposed);
                HNDL_ATTN(QuantizedSDPAWithGlobalMask);
                HNDL_ATTN(GQA);
                HNDL_ATTN(SDPACompressed);
#undef HNDL_MOE
#undef HNDL_ATTN
#undef HNDL_FAKE
#undef HNDL
                handle_patterns = pattern_handled || handle_patterns;
            }
        }
        }
    }
    // FIXME: No warning here if the pattern is unknown?
    // FIXME: High coupling, known patterns mnemonics are listed in utils
    // (see ISOL_PRESETS), but actual passes handled here!

    if (handle_patterns) {
        // Check the model for all specified patterns
        // Note: it's important to run Fake patterns first so it won't mix with the compute ones
        rewr_fake.run_on_model(m_model);
        rewr.run_on_model(m_model);
    }

    LOG_INFO("DONE.");
}

void Snapshot::repeatedBlocks(Snapshot::CB&& on_done) {
    LOG_INFO("Online partitioning: executing repeatedBlocks pass group...");
    LOG_BLOCK();

    identifyUniques();
    repeat([&] {
        repeat([&] {
            repeat([&] {
                mergeUniques();
            });
            mergeTriangles();
            markInternalCompute();
            resetExcludedRep();
        });
        // While the current process is entirely done, let the caller
        // influence the partitioning - so the algorithm could continue.
        if (on_done) {
            on_done();
        } else {
            return;  // FROM top-level repeat!
        }
    });
    splitMixedPrecision();
    splitIrregularOutputs();
    cleanUpUniques();

    LOG_INFO("Number of groups after compiler pass: " << graphSize());

    LOG_INFO("DONE");
}

void Snapshot::identifyUniques() {
    LOG_INFO("Online partitioning: executing identifyUniques pass...");
    LOG_BLOCK();

    Uniques uniques;

    for (const auto& nh : m_graph->sorted()) {
        const Group::GPtr& group = m_graph->meta(nh).get<Group::GPtr>();
        // This pass should only be called at the very beginning,
        // thus check and use only the single initial layer
        auto ov_node = group->getInitialNode();
        auto metadesc = getMetaDesc(ov_node);
        const auto& avoids = group->avoidedTargets();
        const auto& special_tags = group->specialTags();
        uniques[{metadesc, avoids, special_tags}].insert(group);
    }

    for (const auto& elem : uniques) {
        if (elem.second.size() > 1) {
            std::shared_ptr<Repeated> rep = std::make_shared<Repeated>(getNextRepId());

            for (const auto& gptr : elem.second) {
                gptr->setRepeated(rep);
            }
        }
    }

    LOG_INFO("DONE");
}

void Snapshot::mergeTriangles() {
    LOG_INFO("Online partitioning: executing mergeTriangles pass...");
    LOG_BLOCK();

    // Handle a special case where one repeating group can be a producer
    // to multiple other repeating groups at once, like in
    //
    //       A1             A2            A3
    //    .  .  .        .  .  .       .  .  .
    //    :  :  :        :  :  :       :  :  :
    //    B1 B2 B3       B4 B5 B6      B7 B8 B9
    //
    // mergeUniques doesn't handle this case - when two candidate vectors
    // (producers + consumers) are selected for this merge,
    // 1. We'll get the two vectors as [ A1 A1 A1 A2 A2 A2 A3 A3 A3 ] x
    //    [ B1 B2 B3 B4 B5 B6 B7 B8 B9 ]
    // 2. We'll 'squash' the A vector to set to check the inconsistency,
    //    will get a [ A1 A2 A3 ] set which won't match the original one,
    //    and fail the test to merge

    std::unordered_set<std::shared_ptr<Repeated>> merged_this_time;

    for (const auto& nh : m_graph->sorted()) {
        if (!m_graph->contains(nh)) {
            continue;
        }

        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        auto rep = group->repeated();

        GPtrSet repeating_groups;

        // Note: openForMerge is not used here
        if (rep && !group->isFrozen() && merged_this_time.count(rep) == 0) {
            repeating_groups = getRepGroups(group);
        }

        if (!repeating_groups.empty()) {
            auto new_rep = tryMergeTriangles(repeating_groups);
            if (new_rep) {
                merged_this_time.insert(new_rep);
            }
        }
    }

    LOG_INFO("Number of groups after compiler pass: " << graphSize());
    LOG_INFO("DONE");
}

// FIXME: At this point, it is almost a full duplicate of tryGrowRepeatingGroups
std::shared_ptr<Repeated> Snapshot::tryMergeTriangles(const GPtrSet& repeating_groups) {
    const auto& first_rep_group = *(repeating_groups.begin());
    // Those 3 should be the same for each group inside
    auto this_rep_tag = first_rep_group->repeated();
    const auto& this_avoided = first_rep_group->avoidedTargets();
    const auto& this_special = first_rep_group->specialTags();

    if (repeating_groups.size() < 2) {
        return {};
    }

    std::unordered_map<PairMICVecIO, std::unordered_map<Group::GPtr, std::unordered_set<Group::GPtr>>> mics;

    std::vector<Group::GPtr> repeating_groups_sorted(repeating_groups.begin(), repeating_groups.end());

    // FIXME: this was introduced to make the partitioning
    // the same every run when created the same way.
    // This std::sort allows to prioritize the groups from the tail
    // of the original model. It's possible due to preservation of
    // group IDs in topological order throughout the whole partitioning process.
    // In the networks we're looking at, ensuring the merge order from the bottom
    // of the network gives a better generalization for the identified repeated blocks,
    // e.g. we can guarantee we can find one more, which otherwise would fuse into
    // head or tail (depending on the topology).
    // FIXME: might not be needed for triangles at all
    std::sort(repeating_groups_sorted.begin(),
              repeating_groups_sorted.end(),
              [&](const Group::GPtr& gptr_a, const Group::GPtr& gptr_b) {
                  return gptr_a->getId() > gptr_b->getId();
              });

    for (const auto& group : repeating_groups_sorted) {
        auto consumers = group->dstNodes();
        for (const auto& cons_nh : consumers) {
            const Group::GPtr& cons_group = m_graph->meta(cons_nh).get<Group::GPtr>();
            if (cons_group->repeated() && !group->hasCycle(cons_group) && cons_group->repeated() != this_rep_tag &&
                cons_group->avoidedTargets() == this_avoided && cons_group->specialTags() == this_special) {
                auto meta_interconnect = cons_group->metaInterconnect(group);

                // FIXME: find a better way to reduce time complexity
                // Need to align interconnects in the same format via sort, so they could be compared later
                MICVec mic_sorted_key(meta_interconnect.first.begin(), meta_interconnect.first.end());
                std::sort(mic_sorted_key.begin(), mic_sorted_key.end());

                auto& triangle = mics[{mic_sorted_key, meta_interconnect.second}];
                triangle[group].insert(cons_group);
            }
        }
    }

    // FIXME: find a better way to reduce time complexity
    // Below we sort meta interconnects by size, so we could try to merge the bigger ones first
    // Wrapping as:
    // 0. Meta interconnect
    // 1. Repeated triangle
    // 2. Pair of apex + base
    std::vector<std::vector<std::pair<Group::GPtr, std::vector<Group::GPtr>>>> mics_vec;
    for (const auto& mic : mics) {
        mics_vec.push_back({});
        for (const auto& apex_n_base : mic.second) {
            std::vector<Group::GPtr> base(apex_n_base.second.begin(), apex_n_base.second.end());
            mics_vec.back().push_back({apex_n_base.first, base});
        }
        // FIXME: this was introduced to make the partitioning
        // the same every run when created the same way.
        // Worsens time complexity
        std::sort(mics_vec.back().begin(), mics_vec.back().end(), [](const auto& a, const auto& b) {
            return a.first->getId() > b.first->getId();
        });
    }

    std::sort(mics_vec.begin(), mics_vec.end(), [](const auto& a, const auto& b) {
        if (a.size() == b.size()) {
            if (a.empty()) {
                return false;  // doesn't matter for stability - no groups are fused
            }
            return a.at(0).first->getId() > b.at(0).first->getId();
        }
        return a.size() > b.size();
    });

    for (const auto& mic : mics_vec) {
        std::vector<Group::GPtr> prods;
        std::vector<std::vector<Group::GPtr>> conss;

        for (const auto& el : mic) {
            prods.push_back(el.first);
            conss.push_back(el.second);
        }

        auto new_rep = tryMergeTriangles(prods, conss);
        if (new_rep) {
            return new_rep;
        }
    }

    // As this set of passes ignores `excluded` groups, dont exclude here too

    return {};
}

std::shared_ptr<Repeated> Snapshot::tryMergeTriangles(const std::vector<Group::GPtr>& prods,
                                                      const std::vector<std::vector<Group::GPtr>>& conss) {
    if (prods.size() != conss.size()) {
        // FIXME: it's actually possible to merge under certain circumstances?
        OPENVINO_THROW(
            "Online partitioning tried to merge repeated triangles with different sizes of producers and consumers!");
    }

    if (prods.size() < 2) {
        return {};
    }

    // Only bypass the keep_blocks size floor for tags the user explicitly asked to preserve via
    // NPUW_ONLINE_KEEP_BLOCKS_TAGGED
    const auto& isolate_tag = prods.front()->isolatedTag();
    const bool has_isolated_tag =
        !isolate_tag.empty() && m_ctx.keep_block_tags.find(isolate_tag) != m_ctx.keep_block_tags.end();
    if (!has_isolated_tag && prods.size() < m_ctx.keep_blocks) {
        // In some cases (specifically mixed precision) during MergeUniques() pass we could be left with
        // E.g. 10 repeated blocks with tag AAA and 2 repeated blocks with tag BBB
        // TryMergeTriangles() pass checks that producer and consumer have a different tag to be merged further.
        // Let's say in our example 10 AAA blocks are finalized and cannot be merged further due to above check.
        // However we will proceed to merge 3 BBB blocks with 3 AAA blocks since the tags are different.
        // This will create a new tag CCC for the merged blocks and the merge will continue until those 3 blocks
        // consume a large amount of legit AAA blocks.
        // Later in CleanUpUniques() pass those repeated blocks will be stripped off repeated tag due to the same check
        // in this "if". To prevent such cases where we would end up with small number of huge blocks this check was
        // introduced.
        return {};
    }

    // In this special case we only assume
    // our vector of N repeating consumer groups
    // 1. has the same size
    // 2. All consumers have a single consumer itself
    for (const auto& cons : conss) {
        if (cons.size() != conss.front().size()) {
            return {};
        }
        for (const auto& el : cons) {
            // Note: a consumer group with no destination (e.g. it feeds a Result directly)
            // has nothing to look up via dstNodes().front() below - reject it here rather
            // than triggering undefined behavior on an empty vector.
            if (el->dstNodes().empty() || el->dstNodes().size() > 1 || el->srcNodes().size() > 1) {
                return {};
            }
        }
    }

    // We will try to merge the triangle base (formed by each vector in conss) into
    // the prods, but we need to make it in the right order. Remember, our conss
    // vectors are all the same so we need to distinguish it somehow. A reliable way do it is to
    // look at the conss's own metaInterconnect descriptors with their own consumers.
    // There must be difference, and we can use this difference to pick the right candidates at time.
    // This mic2 metaInterconnect is of 2nd oreder in this case.
    std::unordered_map<PairMICVecIO, std::vector<Group::GPtr>> mic2;
    for (const auto& cons : conss) {
        for (const auto& gptr : cons) {
            Group::GPtr group_cons = m_graph->meta(gptr->dstNodes().front()).get<Group::GPtr>();
            auto meta_interconnect = group_cons->metaInterconnect(gptr);

            // FIXME: find a better way to reduce time complexity
            // Need to align interconnects in the same format via sort, so they could be compared later
            MICVec mic_sorted_key(meta_interconnect.first.begin(), meta_interconnect.first.end());
            std::sort(mic_sorted_key.begin(), mic_sorted_key.end());

            mic2[{mic_sorted_key, meta_interconnect.second}].push_back(gptr);
        }
    }

    // Note: mic2.size() and conss.front().size() might not be equal here

    // Cache cons->prod pairs
    std::unordered_map<Group::GPtr, Group::GPtr> cons_prod_cache;
    for (size_t i = 0; i < prods.size(); ++i) {
        for (const auto& con : conss.at(i)) {
            cons_prod_cache[con] = prods.at(i);
        }
    }

    // Fuse bases step by step into apexes
    std::shared_ptr<Repeated> new_rep = nullptr;
    for (const auto& mic : mic2) {
        new_rep = std::make_shared<Repeated>(getNextRepId());
        for (const auto& same_cons : mic.second) {
            auto prod = cons_prod_cache[same_cons];
            prod->fuseWith(same_cons);
            prod->setRepeated(new_rep);  // consumer is consumed, no need to setRepeated() it
        }
    }

    return new_rep;
}

void Snapshot::mergeUniques() {
    LOG_INFO("Online partitioning: executing mergeUniques pass...");
    LOG_BLOCK();

    // Pre-build a rep-tag → GPtrSet index to replace the O(V) scan inside
    // getRepGroups(). Without this, getRepGroups() is called once per distinct rep
    // tag and each call scans all V graph nodes → O(V × nRepTags) = O(V²) total.
    // With small chunk sizes (many KV blocks → large V), this dominates compilation.
    //
    // Correctness: each rep tag is visited at most once (merged_this_time guard).
    // During the loop, tryMergeRepeating() may:
    //   - re-tag consumer groups (they get a new_rep) → stale entries in the index
    //   - remove producer groups from the graph
    // Both cases are handled by the staleness filter below (rep-tag and graph checks).
    std::unordered_map<Repeated*, GPtrSet> rep_index;
    for (const auto& nh_i : m_graph->sorted()) {
        if (!m_graph->contains(nh_i)) {
            continue;
        }
        const Group::GPtr& g = m_graph->meta(nh_i).get<Group::GPtr>();
        const auto& rep_i = g->repeated();
        if (rep_i && !g->isFrozen()) {
            rep_index[rep_i.get()].insert(g);
        }
    }

    std::unordered_set<std::shared_ptr<Repeated>> merged_this_time;

    for (const auto& nh : m_graph->sorted()) {
        if (!m_graph->contains(nh)) {
            continue;
        }
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        auto rep = group->repeated();

        GPtrSet repeating_groups;

        if (rep && rep->openForMerge() && merged_this_time.count(rep) == 0) {
            // Use the prebuilt index (O(|rep_set|)) instead of the O(V) graph scan.
            // Apply a staleness filter: a group's rep tag may have changed if it was
            // merged in an earlier iteration of this same mergeUniques() call.
            auto it = rep_index.find(rep.get());
            if (it != rep_index.end()) {
                for (const auto& g : it->second) {
                    if (m_graph->contains(g->getHandle()) && g->repeated().get() == rep.get() && !g->isFrozen()) {
                        repeating_groups.insert(g);
                    }
                }
            }
        }

        if (!repeating_groups.empty()) {
            auto new_rep = tryGrowRepeatingGroups(repeating_groups);
            if (new_rep) {
                merged_this_time.insert(new_rep);
            }
        }
    }

    LOG_INFO("Number of groups after compiler pass: " << graphSize());
    LOG_INFO("DONE");
}

std::shared_ptr<Repeated> Snapshot::tryGrowRepeatingGroups(const GPtrSet& repeating_groups) {
    const auto& first_rep_group = *(repeating_groups.begin());
    // Those 3 should be the same for each group inside
    auto this_rep_tag = first_rep_group->repeated();
    const auto& this_avoided = first_rep_group->avoidedTargets();
    const auto& this_special = first_rep_group->specialTags();

    LOG_DEBUG("Trying to grow a repeating set tagged \"" << this_special << "\"");
    LOG_BLOCK();

    std::unordered_map<PairMICVecIO, std::vector<std::pair<Group::GPtr, Group::GPtr>>> mics;

    std::vector<Group::GPtr> repeating_groups_sorted(repeating_groups.begin(), repeating_groups.end());

    // FIXME: this was introduced to make the partitioning
    // the same every run when created the same way.
    // This std::sort allows to prioritize the groups from the tail
    // of the original model. It's possible due to preservation of
    // group IDs in topological order throughout the whole partitioning process.
    // In the networks we're looking at, ensuring the merge order from the bottom
    // of the network gives a better generalization for the identified repeated blocks,
    // e.g. we can guarantee we can find one more, which otherwise would fuse into
    // head or tail (depending on the topology).
    std::sort(repeating_groups_sorted.begin(),
              repeating_groups_sorted.end(),
              [&](const Group::GPtr& gptr_a, const Group::GPtr& gptr_b) {
                  return gptr_a->getId() > gptr_b->getId();
              });

    for (const auto& group : repeating_groups_sorted) {
        LOG_DEBUG("cons_group:");
        group->dump();
        LOG_BLOCK();
        auto producers = group->srcNodes();
        for (const auto& prod_nh : producers) {
            Group::GPtr prod_group = m_graph->meta(prod_nh).get<Group::GPtr>();
            LOG_DEBUG("prod_group:");
            prod_group->dump();
            if (prod_group->repeated()) {
                bool cycle = prod_group->hasCycle(group);
                if (!cycle && prod_group->repeated() != this_rep_tag && prod_group->avoidedTargets() == this_avoided &&
                    prod_group->specialTags() == this_special) {
                    auto meta_interconnect = group->metaInterconnect(prod_group);

                    // FIXME: find a better way to reduce time complexity
                    // Need to align interconnects in the same format via sort, so they could be compared later
                    MICVec mic_sorted_key(meta_interconnect.first.begin(), meta_interconnect.first.end());
                    std::sort(mic_sorted_key.begin(), mic_sorted_key.end());
                    mics[{mic_sorted_key, meta_interconnect.second}].push_back({prod_group, group});
                    LOG_DEBUG("Add the pair to the merge vector!");
                } else if (ov::npuw::debug_groups()) {
                    LOG_DEBUG("Couldn't add the pair to the merge vector due to failed checks:");
                    LOG_BLOCK();
#define INSPECT(x) LOG_DEBUG(#x " = " << (x))
                    INSPECT(prod_group->specialTags());
                    INSPECT(prod_group->repeated() != this_rep_tag);
                    INSPECT(cycle);
                    INSPECT(prod_group->avoidedTargets() == this_avoided);
                    INSPECT(prod_group->specialTags() == this_special);
#undef INSPECT
                }
            }
        }
    }

    // FIXME: find a better way to reduce time complexity
    // Below we sort meta interconnects by size, so we could try to merge the bigger ones first
    std::vector<std::vector<std::pair<Group::GPtr, Group::GPtr>>> mics_vec;
    for (const auto& mic : mics) {
        mics_vec.push_back(mic.second);
    }

    std::sort(mics_vec.begin(), mics_vec.end(), [](const auto& a, const auto& b) {
        if (a.size() == b.size()) {
            if (a.empty()) {
                return false;  // doesn't matter for stability - no groups are fused
            }
            // This std::sort allows to prioritize groups from the tail
            // of the original model. It's possible due to preservation of
            // group IDs in topological order throughout the whole partitioning process.
            // In the networks we're looking at, ensuring the merge order from the bottom
            // of the network gives a better structure of a repeated block which can be
            // later optimized by the plugin.
            return a.at(0).first->getId() > b.at(0).first->getId();
        }
        // Generally we prefer bigger blocks (in terms of number of layers)
        // to be merged first. For other cases check the comment above
        return a.size() > b.size();
    });

    for (const auto& mic : mics_vec) {
        std::vector<Group::GPtr> prods;
        std::vector<Group::GPtr> conss;

        for (const auto& el : mic) {
            prods.push_back(el.first);
            conss.push_back(el.second);
        }

        auto new_rep = tryMergeRepeating(prods, conss);
        if (new_rep) {
            return new_rep;
        }
    }

    // No merges happened at all? Exclude this group from the merge procedure and indicate via return value.
    this_rep_tag->exclude();

    return {};
}

std::shared_ptr<Repeated> Snapshot::tryMergeRepeating(const std::vector<Group::GPtr>& prods,
                                                      const std::vector<Group::GPtr>& conss) {
    if (prods.size() != conss.size()) {
        // FIXME: it's actually possible to merge under certain circumstances
        OPENVINO_THROW(
            "Online partitioning tried to merge repeated groups with different sizes of producers and consumers!");
    }

    if (conss.size() == 1) {
        LOG_DEBUG("Skip - consumer size is 1");
        return {};
    }

    std::unordered_set<Group::GPtr> prods_set;
    for (const auto& prod : prods) {
        prods_set.insert(prod);
    }

    if (prods_set.size() != conss.size()) {
        // Unintentionally this is also a check which prevents repeating producer/consumer
        // triangles to be merged. For a configuration like
        //
        //  A1     A2
        // .  .   .  .
        // B1 B2  B3 B4
        //
        // In this method we get [ A1, A1, A2, A2 ] as prods what is not very correct
        // but this check using std::set reverts it back to the proper [ A1, A2 ] form and the check fails
        LOG_DEBUG("Skip - triangle case");
        return {};
    }

    for (const auto& cons : conss) {
        if (std::find(prods.begin(), prods.end(), cons) != prods.end()) {
            OPENVINO_THROW("Online partitioning tried to merge repeated groups which overlap!");
        }
    }

    // Only bypass the keep_blocks size floor for tags the user explicitly asked to preserve via
    // NPUW_ONLINE_KEEP_BLOCKS_TAGGED
    const auto& isolate_tag = conss.front()->isolatedTag();
    const bool has_isolated_tag =
        !isolate_tag.empty() && m_ctx.keep_block_tags.find(isolate_tag) != m_ctx.keep_block_tags.end();
    if (!has_isolated_tag && prods.size() < m_ctx.keep_blocks) {
        // In some cases (specifically mixed precision) during MergeUniques() pass we could be left with
        // E.g. 10 repeated blocks with tag AAA and 2 repeated blocks with tag BBB
        // TryMergeRepeating() pass checks that producer and consumer have a different tag to be merged further.
        // Let's say in our example 10 AAA blocks are finalized and cannot be merged further due to above check.
        // However we will proceed to merge 3 BBB blocks with 3 AAA blocks since the tags are different.
        // This will create a new tag CCC for the merged blocks and the merge will continue until those 3 blocks
        // consume a large amount of legit AAA blocks.
        // Later in CleanUpUniques() pass those repeated blocks will be stripped off repeated tag due to the same check
        // in this "if". To prevent such cases where we would end up with small number of huge blocks this check was
        // introduced.
        LOG_DEBUG("Skip: " << prods.size() << " < " << m_ctx.keep_blocks);
        return {};
    }

    std::shared_ptr<Repeated> new_rep = std::make_shared<Repeated>(getNextRepId());

    for (size_t i = 0; i < conss.size(); ++i) {
        conss.at(i)->fuse(prods.at(i));
        conss.at(i)->setRepeated(new_rep);  // producer is consumed, no need to setRepeated() it
    }

    for (const auto& cons : conss) {
        auto prod_nhs = cons->srcNodes();
        for (const auto& nh : prod_nhs) {
            Group::GPtr prod_group = m_graph->meta(nh).get<Group::GPtr>();
            if (prod_group == cons) {
                OPENVINO_THROW(
                    "Online partitioning have merged repeated groups incorrectly: producers/consumers overlap!");
            }
        }
    }

    return new_rep;
}

std::unordered_map<std::shared_ptr<Repeated>, GPtrSet> Snapshot::repeating() const {
    std::unordered_map<std::shared_ptr<Repeated>, GPtrSet> repeating;
    for (const auto& nh : m_graph->sorted()) {
        const Group::GPtr& group = m_graph->meta(nh).get<Group::GPtr>();
        auto rep = group->repeated();
        if (rep) {
            repeating[rep].insert(group);
        }
    }

    return repeating;
}

void Snapshot::cleanUpUniques() {
    LOG_INFO("Online partitioning: executing cleanUpUniques pass...");
    LOG_BLOCK();

    for (auto& reptag_to_gset : repeating()) {
        bool keep = cleanUpUniquesImpl(reptag_to_gset.second);

        if (!keep) {
            continue;  // If we dropped repeated blocks in cleanUpUniquesImpl, skip the next section
        }

        completeRepeating(reptag_to_gset.first, reptag_to_gset.second);
    }

    afterUniques();

    LOG_INFO("Number of groups after compiler pass: " << graphSize());
    LOG_INFO("DONE");
}

void Snapshot::afterUniques() {
    LOG_INFO("Online partitioning: executing afterUniques pass...");
    LOG_BLOCK();

    for (const auto& nh : m_graph->sorted()) {
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        const auto& tag = group->isolatedTag();

        // Not expecting thousands of tags here, thus std::find on a vector
        if (!tag.empty() && std::find(m_ctx.nofolds.begin(), m_ctx.nofolds.end(), tag) != m_ctx.nofolds.end()) {
            group->noFold();
        }
    }

    LOG_INFO("DONE");
}

bool Snapshot::cleanUpUniquesImpl(const GPtrSet& gptrs) {
    for (const auto& gptr : gptrs) {
        if (!gptr->avoidedTargets().empty() || gptr->isNoFold()) {
            auto block_layer_size = (*(gptrs.begin()))->size();
            LOG_VERB("Keeping a repeated block of " << gptrs.size() << " groups with " << block_layer_size
                                                    << " layers - has AVOIDs");
            // Special case - keep it
            for (const auto& g : gptrs) {
                g->freeze();
            }
            return true;
        }
    }

    // Another special case, actually a workaround. Keep it
    // FIXME: slightly different from Ensemble since we don't check flops and keep it by size only
    auto block_layer_size = (*(gptrs.begin()))->size();
    std::string isolate_tag = (*(gptrs.begin()))->isolatedTag();
    NPUW_ASSERT(std::all_of(gptrs.begin(), gptrs.end(), [&](const auto& g) {
        return g->isolatedTag() == isolate_tag;
    }));

    const bool keep_by_size = gptrs.size() >= m_ctx.keep_blocks && block_layer_size >= m_ctx.keep_block_size;
    const bool keep_by_isolate_tag =
        !isolate_tag.empty() && std::find(m_ctx.keep_block_tags.begin(), m_ctx.keep_block_tags.end(), isolate_tag) !=
                                    m_ctx.keep_block_tags.end();
    if (keep_by_size || keep_by_isolate_tag) {
        LOG_VERB("Keeping a repeated block of " << gptrs.size() << " groups with " << block_layer_size
                                                << " layers tagged '" << isolate_tag << "', "
                                                << "by_size=" << keep_by_size << ",  by_tag=" << keep_by_isolate_tag);
        for (const auto& g : gptrs) {
            g->freeze();
        }
        return true;
    }

    // Not good enough to keep
    for (const auto& gptr : gptrs) {
        gptr->setRepeated(nullptr);
    }
    LOG_VERB("Repeated block of " << gptrs.size() << " groups with " << block_layer_size << " layers is dropped.");

    return false;
}

void Snapshot::completeRepeating(const std::shared_ptr<Repeated>& reptag, const GPtrSet& gset) {
    std::unordered_map<Repeated::Archetype, std::unordered_set<ov::npuw::online::detail::OVNodePtr>> matches;

    for (const auto& gptr : gset) {
        for (const auto& layer : gptr->getContent()) {  // FIXME: should it be a part of group's API instead?
            const auto& metadesc = getMetaDesc(layer);
            const auto& archetype = gptr->getReptrack(layer);
            matches[{std::move(metadesc), std::move(archetype)}].insert(layer);
        }
    }

    // Sanity check:
    // 1. For every node archetype, there must be the same number of instances:
    //    equal to the number of groups.
    // 2. Total count of archetypes must be equal to size of every individual group
    for (const auto& elem : matches) {
        const auto& node_set = elem.second;
        if (node_set.size() != gset.size()) {
            OPENVINO_THROW("Online partitioning couldn't match properly "
                           "during repeated blocks pass (node archetype). "
                           "Got ",
                           node_set.size(),
                           ", expected ",
                           gset.size());
        }
    }
    for (const auto& gptr : gset) {
        if (matches.size() != gptr->getContent().size()) {
            OPENVINO_THROW("Online partitioning couldn't match properly "
                           "during repeated blocks pass (count of archetypes). "
                           "Got ",
                           matches.size(),
                           ", expected ",
                           gptr->getContent().size());
        }
    }

    std::vector<std::set<std::string>> layer_matches;
    for (const auto& elem : matches) {
        layer_matches.push_back({});
        for (const auto& layer : elem.second) {
            layer_matches.back().insert(layer->get_friendly_name());
        }
    }

    std::string tag = reptag->id();
    m_layer_matches.insert({tag, layer_matches});
}

GPtrSet Snapshot::getRepGroups(const Group::GPtr& group) const {
    auto rep = group->repeated();

    GPtrSet repeating_groups;

    for (const auto& nh_other : m_graph->sorted()) {
        if (!m_graph->contains(nh_other)) {
            continue;
        }
        const Group::GPtr& group_other = m_graph->meta(nh_other).get<Group::GPtr>();
        auto rep_other = group_other->repeated();

        if (rep_other && !group_other->isFrozen() && (rep_other.get() == rep.get())) {
            repeating_groups.insert(group_other);
        }
    }

    return repeating_groups;
}

const OVNodeSet& Snapshot::getNodeProducers(const OVNodePtr& node) const {
    return ov::npuw::util::at::_(m_node_to_prod_cons).at(node).first;
}

const OVNodeSet& Snapshot::getNodeConsumers(const OVNodePtr& node) const {
    return ov::npuw::util::at::_(m_node_to_prod_cons).at(node).second;
}

// Updated within a group during fusion
const ov::npuw::online::detail::OVNodeToGroupMapPtr& Snapshot::getNodeToGroupMap() const {
    return m_node_to_gr;
}

std::shared_ptr<own::ade::Graph> Snapshot::getGraph() const {
    return m_graph;
}

size_t Snapshot::graphSize() const {
    return m_graph->nodes().size();
}

std::string Snapshot::getMetaDesc(const std::shared_ptr<ov::Node>& node) const {
    auto id = node->get_instance_id();
    auto it = m_metadesc_cache.find(id);
    if (it != m_metadesc_cache.end()) {
        return it->second;
    }
    auto result = util::getMetaDesc(node);
    m_metadesc_cache.emplace(id, result);
    return result;
}

const OVPortsMap& Snapshot::getPortsMap() const {
    return m_ports_map;
}

const std::map<std::string, std::vector<std::set<std::string>>>& Snapshot::getMatches() const {
    return m_layer_matches;
}

void Snapshot::repeat(detail::Pass&& pass) {
    size_t prev_graph_size = 0;
    size_t curr_graph_size = graphSize();

    while (graphSize() > m_ctx.min_graph_size && curr_graph_size != prev_graph_size) {
        prev_graph_size = graphSize();
        pass();
        curr_graph_size = graphSize();
    }

    LOG_INFO("Number of groups after compiler pass: " << graphSize());
}

void Snapshot::setCtx(const ov::npuw::online::PassContext& ctx) {
    m_ctx = ctx;
}

void Snapshot::stripTag(const std::string& tag) {
    for (auto&& nh : m_graph->nodes()) {
        const auto& gptr = m_graph->meta(nh).get<Group::GPtr>();
        if (gptr->isolatedTag() == tag) {
            gptr->dontIsolate();
        }
    }
}

void Snapshot::fuseUnfolded() {
    if (!m_ctx.fuse_unfolded) {
        return;
    }

    LOG_INFO("Online partitioning: executing fuseUnfolded pass...");
    LOG_BLOCK();

    const std::set<std::string> fold_only_set(m_ctx.fold_only_tags.begin(), m_ctx.fold_only_tags.end());
    size_t stripped = 0;

    for (const auto& nh : m_graph->sorted()) {
        Group::GPtr group = m_graph->meta(nh).get<Group::GPtr>();
        if (!group->isFrozen() || !group->repeated()) {
            continue;
        }
        const auto& tag = group->isolatedTag();
        if (fold_only_set.count(tag) == 0) {
            // This group is repeated but not destined for folding: release it so
            // fuseRemnants can absorb it into adjacent non-folded subgraphs.
            group->unfreeze();
            group->setRepeated(nullptr);
            ++stripped;
        }
    }

    LOG_INFO("Stripped reptag from " << stripped << " non-fold-only repeated groups.");
    LOG_INFO("DONE");
}

bool Snapshot::isRegularIOCase() const {
    LOG_INFO("Online partitioning: executing isRegularIOCase pass...");
    LOG_BLOCK();

    std::unordered_map<std::string, NodeSPtr> node_id_cache;
    for (auto&& node_ptr : m_model->get_ordered_ops()) {
        node_id_cache[node_ptr->get_friendly_name()] = node_ptr;
    }

    auto reptag_to_gset = repeating();
    if (!reptag_to_gset.empty()) {
        NPUW_ASSERT(!m_layer_matches.empty());
    }

    // This method works around an issue where the final partitioning fails the sanity check
    // because of a different number of output Convert across repeated block groups.
    // The issue was initially observed in a model where only the final block has an additional ov::Result consumer.
    // For example, Group[0..30] has only external consumers (i.e. consumers that belong to other groups):
    //   OpA -> OpB(external group)
    //       -> OpC(external group)
    // but very last Group[31] has an additional ov::Result consumer:
    //   OpA -> ov::Result
    //       -> OpB(external group)
    //       -> OpC(external group)
    // Later, if NPUW_F16IC is set, "Partitioner::identifySubgraphs" method adds output Converts to each Group[0..30],
    // but skips Group[31] due to internal implementation details.
    // "Partitioner::identifySubgraphs" can't:
    //   - add Convert to the Group[31] because it would require adding opposite Convert for the ov::Result
    //   - skip adding Converts to Group[0..30] because it would break symmetry of the repeated blocks, i.e.
    //        in the given graph `Convert(group0) -> output -> input -> Convert(group1)` input `Convert(group1)` should
    //        be also eliminated
    // Therefore, we disable F16IC early in such cases.

    if (!isRegularResultCase(reptag_to_gset, node_id_cache, m_layer_matches)) {
        LOG_INFO("This is not a regular result case");
        LOG_INFO("DONE");
        return false;
    }

    // This method is similar to isRegularResultCase but checks for irregular input ov::Parameters.
    // For example, Group[1..31] has only external producers (i.e. producers that belong to other groups):
    //   OpA(external group)
    //                       |
    //                        -> AddOp
    //                       |
    //   OpB(external group)
    // but the first Group[0] has an ov::Parameter producer:
    //   ov::Parameter
    //                       |
    //                        -> AddOp
    //                       |
    //   OpB(external group)
    // Later, if NPUW_F16IC is set, "Partitioner::identifySubgraphs" method adds two input Converts to each Group[1..31]
    // but only one input Convert to Group[0], since it skips adding Convert for ov::Parameter.
    // Therefore, sanity check fails due to different number of input Converts across repeated block groups.

    if (!isRegularParameterCase(reptag_to_gset, node_id_cache, m_layer_matches)) {
        LOG_INFO("This is not a regular parameter case");
        LOG_INFO("DONE");
        return false;
    }

    // Checks that f32 cross-group (non-Result) consumer patterns are symmetric across all
    // instances of each repeated block. F16IC inserts Convert nodes only on f32 cross-group
    // connections, so asymmetric f32 connectivity (e.g. KV-sharing in Gemma4 where non-head
    // layers have no external consumer for an output that head layers forward to K/V
    // projection) would produce different Convert counts per instance and break folding.
    if (!isRegularCrossGroupConsumerCase(reptag_to_gset, node_id_cache, m_layer_matches)) {
        LOG_INFO("This is not a regular cross-group consumer case");
        return false;
    }

    LOG_INFO("This is a regular IO case");
    LOG_INFO("DONE");
    return true;
}

size_t Snapshot::getNextRepId() {
    return m_current_rep_count++;
}
