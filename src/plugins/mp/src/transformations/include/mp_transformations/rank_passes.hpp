// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>

#include "openvino/pass/pass.hpp"

namespace ov {
namespace mp {
namespace tp {

/// How TPWeightShardingPass cut one rank's weights.
struct TPShardingStats {
    size_t views = 0;  ///< contiguous slices pointing into the original buffer
    size_t copies = 0;
    size_t copied_bytes = 0;
};

/// Pass 2, per rank on a clone of the analyzed model: gives every tp_shard node the rank's cut, so the
/// rank holds and computes only its share of each split dimension.
///
///     annotated weight           the rank's slice along the axis: a view into the original buffer when
///                                it is one contiguous run of whole bytes, a copy otherwise
///     annotated shape constant   the listed elements get the rank's sizes or bounds
///     annotated ReadValue        its variable gets the rank's shape
///     listed rt_info entries     the rank's size
///
/// A replacement constant keeps the rt_info of the one it replaces, but for tp_shard, and is named
/// "<name>_shard". The weightless cache attribute moves to the slice of a view of a constant the .bin
/// holds unconverted, and is dropped otherwise. A second run leaves the model as the first left it.
class TPWeightShardingPass : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("TPWeightShardingPass");
    TPWeightShardingPass(uint32_t rank, uint32_t world_size, std::shared_ptr<TPShardingStats> stats = nullptr)
        : m_rank(rank),
          m_world_size(world_size),
          m_stats(std::move(stats)) {}
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    uint32_t m_rank;
    uint32_t m_world_size;
    std::shared_ptr<TPShardingStats> m_stats;
};

/// Pass 3, per rank: the collective of every tp_role projection on its output, where a row-parallel
/// projection leaves a partial sum and a vocabulary-parallel one a band of the logits.
///
///     proj (ALL_REDUCE) - consumers   =>   proj - TPAllReduce(SUM) - consumers
///     proj (GATHER)     - consumers   =>   proj - TPGather(axis -1) - consumers
///
/// The collective carries the role's group and collective id, takes over the projection's rt_info (but
/// for tp_role) and output tensor names, and is named "tp_allreduce/<proj>" or "tp_gather/<proj>".
/// A projection already followed by its collective is skipped, so a second run changes nothing.
class TPInsertCollectives : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("TPInsertCollectives");
    TPInsertCollectives(uint32_t rank, uint32_t world_size) : m_rank(rank), m_world_size(world_size) {}
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    uint32_t m_rank;
    uint32_t m_world_size;
};

}  // namespace tp
}  // namespace mp
}  // namespace ov
