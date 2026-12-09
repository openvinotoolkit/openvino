// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/icore.hpp"
#include "openvino/runtime/iplugin_managed_cache.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov {
namespace mp {

/// \brief Plugin-managed caches of a tensor-parallel model, supporting both split KEY_VALUE
/// and replicated LINEAR_ATTENTION_STATE cache groups.
///
/// Each group is exposed in the model-level representation: KEY_VALUE tensors carry the model's
/// full KV head count (split across ranks along axis 1), while LINEAR_ATTENTION_STATE tensors are
/// replicated identically on every rank. Block indices address the same logical blocks on every
/// rank within a group, and each group is allocated, resized, copied, zeroed, and deallocated
/// independently. Every allocated group is bound to every infer request of the compiled model as
/// soon as it exists, and unbound when that group is freed.
class CacheController : public ov::IPluginManagedCache {
public:
    /// Null when the rank models report no plugin-managed cache groups.
    /// \param kv_replicas Consecutive ranks holding the same KV heads (fewer KV heads than ranks).
    static std::shared_ptr<CacheController> create(const std::vector<ov::SoPtr<ov::ICompiledModel>>& rank_compiled,
                                                   const std::vector<std::string>& device_names,
                                                   std::shared_ptr<const ov::ICore> core,
                                                   size_t kv_replicas);

    std::vector<ov::CacheGroupInfo> get_groups() const override;
    size_t get_available_memory() const override;
    void allocate(size_t group, size_t num_blocks, bool zero_initialize) override;
    void reallocate(size_t group, size_t num_blocks, bool zero_initialize_new_blocks) override;
    void deallocate(size_t group) override;
    size_t get_num_allocated_blocks(size_t group) const override;
    void copy_blocks(size_t group, const std::map<size_t, std::list<size_t>>& block_copy_map) override;
    void zero_blocks(size_t group, const std::set<size_t>& block_indices) override;

    /// Binds every currently allocated group to a new infer request's rank requests and keeps doing so until unregistered.
    uint64_t register_request(const std::vector<ov::SoPtr<ov::IAsyncInferRequest>>& rank_requests);
    void unregister_request(uint64_t id);

    /// Throws unless every managed cache group has been allocated.
    void check_allocated() const;

    /// Union of all managed cache ports on rank 0, across every cache group.
    const std::vector<ov::Output<const ov::Node>>& ports() const {
        return m_ports;
    }

private:
    using RankTensors = std::vector<std::vector<ov::SoPtr<ov::ITensor>>>;  // [rank][tensor]

    struct RankDevice {
        std::string device;
        ov::SoPtr<ov::IRemoteContext> context;
    };

    struct RankGroup {
        std::vector<ov::Output<const ov::Node>> ports;
        std::vector<ov::element::Type> precisions;
        std::vector<ov::Shape> shapes;  ///< 0 blocks
        size_t block_bytes = 0;         ///< one block of all tensors of this group on this rank
        size_t max_tensor_block_bytes = 0;
    };

    struct Group {
        ov::CacheGroupInfo info;
        std::vector<RankGroup> ranks;  ///< [rank]
        RankTensors tensors;           ///< [rank][tensor]
        size_t num_blocks = 0;
    };

    CacheController() = default;
    void check_group(size_t group) const;
    /// Builds `group` storage with `num_blocks` blocks, copying blocks [0, keep) from `group.tensors`; touches no member.
    RankTensors build(const Group& group, size_t num_blocks, size_t keep, bool zero_new) const;
    /// Binds `tensors` for `group`'s ports only to every registered request.
    void bind_all(const Group& group, const RankTensors& tensors);
    void bind(const Group& group,
              const std::vector<std::weak_ptr<ov::IAsyncInferRequest>>& request,
              const RankTensors& tensors) const;
    RankTensors placeholders(const Group& group) const;
    void zero(const ov::SoPtr<ov::ITensor>& tensor, size_t first_block, size_t num_blocks) const;

    std::vector<RankDevice> m_ranks;
    std::shared_ptr<const ov::ICore> m_core;
    std::vector<Group> m_groups;
    std::vector<ov::Output<const ov::Node>> m_ports;

    mutable std::mutex m_mutex;
    std::map<uint64_t, std::vector<std::weak_ptr<ov::IAsyncInferRequest>>> m_requests;
    uint64_t m_next_request = 0;
};

using CacheControllerPtr = std::shared_ptr<CacheController>;

}  // namespace mp
}  // namespace ov
