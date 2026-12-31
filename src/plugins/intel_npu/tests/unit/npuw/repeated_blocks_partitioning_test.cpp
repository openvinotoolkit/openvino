// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "openvino/op/ops.hpp"
#include "partitioning/partitioning.hpp"

namespace {

::intel_npu::Config make_fold_cfg() {
    auto opt_desc = std::make_shared<::intel_npu::OptionsDesc>();
    ::intel_npu::registerNPUWOptions(*opt_desc);
    auto cfg = ::intel_npu::Config(opt_desc);
    cfg.update({{"NPUW_FOLD", "YES"},
                {"NPUW_ONLINE_AVOID", ""},
                {"NPUW_ONLINE_MIN_SIZE", "1"},
                {"NPUW_ONLINE_KEEP_BLOCKS", "1"}});
    return cfg;
}

template <typename Node>
std::shared_ptr<Node> named(std::shared_ptr<Node> node, const std::string& name) {
    node->set_friendly_name(name);
    return node;
}

// Repeated MatMul blocks, every fourth one with another activation, like layers of different attention types.
// The outputs of the `tapped` blocks are model outputs as well.
std::shared_ptr<ov::Model> build_repeated_blocks(const std::vector<size_t>& tapped) {
    constexpr size_t num_blocks = 24;
    auto x = named(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8}), "x");
    ov::Output<ov::Node> hidden = x;
    std::vector<ov::Output<ov::Node>> taps;
    for (size_t i = 0; i < num_blocks; ++i) {
        const auto id = std::to_string(i);
        auto weight = named(ov::op::v0::Constant::create(ov::element::f32,
                                                         ov::Shape{8, 8},
                                                         std::vector<float>(64, 0.01f * static_cast<float>(i + 1))),
                            "weight_" + id);
        auto matmul = named(std::make_shared<ov::op::v0::MatMul>(hidden, weight), "matmul_" + id);
        std::shared_ptr<ov::Node> activation;
        if (i % 4 == 3) {
            activation = named(std::make_shared<ov::op::v0::Sigmoid>(matmul), "activation_" + id);
        } else {
            activation = named(std::make_shared<ov::op::v0::Relu>(matmul), "activation_" + id);
        }
        hidden = named(std::make_shared<ov::op::v1::Add>(activation, hidden), "add_" + id);
        for (const auto block : tapped) {
            if (block == i) {
                taps.push_back(hidden);
            }
        }
    }
    ov::ResultVector results{named(std::make_shared<ov::op::v0::Result>(hidden), "y")};
    if (!taps.empty()) {
        auto concat = named(std::make_shared<ov::op::v0::Concat>(taps, -1), "taps");
        results.push_back(named(std::make_shared<ov::op::v0::Result>(concat), "tapped"));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{x});
}

std::vector<std::string> partition_port_names(const ov::npuw::Partitioning& partitioning) {
    std::vector<std::string> names;
    for (const auto& subgraph : partitioning.subgraphs) {
        for (const auto& parameter : subgraph._parameters) {
            names.push_back(parameter->get_friendly_name());
        }
        for (const auto& result : subgraph._results) {
            if (result) {
                names.push_back(result->get_friendly_name());
            }
        }
    }
    return names;
}

TEST(RepeatedBlocksPartitioningTest, FoldsBlocksWhenOnlySomeInstancesHaveOutputs) {
    auto cfg = make_fold_cfg();
    ov::npuw::Partitioning partitioning;
    ASSERT_NO_THROW(partitioning = ov::npuw::getPartitioning(build_repeated_blocks({11}), cfg));
    EXPECT_FALSE(partitioning.functions.empty());
}

TEST(RepeatedBlocksPartitioningTest, PortNamesDoNotDependOnNodeCounters) {
    auto cfg = make_fold_cfg();
    const auto first = partition_port_names(ov::npuw::getPartitioning(build_repeated_blocks({}), cfg));
    // Shifts the counters behind automatic friendly names, as another process would have them.
    std::vector<std::shared_ptr<ov::Node>> unrelated;
    for (size_t i = 0; i < 100; ++i) {
        unrelated.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1}));
    }
    const auto second = partition_port_names(ov::npuw::getPartitioning(build_repeated_blocks({}), cfg));
    EXPECT_FALSE(first.empty());
    EXPECT_EQ(first, second);
}

}  // namespace
