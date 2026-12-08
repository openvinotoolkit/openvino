// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "lazy_tensor.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/tensor.hpp"
#include "orc.hpp"
#include "orc/schema_npuw.hpp"
#include "weight_sharing_context_adapter.hpp"

namespace ov {
namespace npuw {
namespace weights {
class Bank;
}  // namespace weights
namespace orc {
void serialize(ov::npuw::orc::Stream& stream, ov::npuw::weights::Bank& var);
}  // namespace orc
}  // namespace npuw
}  // namespace ov

namespace ov {
namespace npuw {
// Forward declaration
class LLMCompiledModel;
class CompiledModel;
namespace weights {

class Bank : public WeightSharingContextAccessor {
public:
    static constexpr ov::npuw::orc::TypeId kOrcType =
        static_cast<ov::npuw::orc::TypeId>(ov::npuw::orc::schema_npuw::WeightsBank::ID);
    static constexpr ov::npuw::orc::Version kOrcVersion = 1u;

    Bank(const std::shared_ptr<const ov::ICore>& core,
         const std::string& alloc_device,
         const std::string& bank_name,
         std::shared_ptr<ov::weight_sharing::Context> weight_sharing_context = nullptr,
         int32_t requested_version = -1,
         bool ensure_compatibility = false);

    // Register LazyTensor in a bank if it's not there. Returns LazyTensor's unique id.
    int64_t registerLT(const LazyTensor& tensor, const std::string& device, ov::AnyMap params = {});

    // Get registered, allocated and evaluated tensor on a specified device
    ov::Tensor get(int64_t uid, const std::string& device);

    // Evaluate and allocate all LazyTensors in the bank
    void evaluate_and_allocate();

    bool is_remote(int64_t uid) const;

    std::string get_name() const;
    ov::npuw::orc::Version get_version() const;
    bool supports_reshape_views(const std::string& device) const;
    static ov::npuw::orc::Version serialization_version(int32_t requested_version, bool ensure_compatibility);
    LazyTensor prepare_tensor(const LazyTensor& tensor, const std::string& device) const;

    struct Statistics {
        std::string to_string() const;
        std::unordered_map<std::string, std::size_t> values;
    };

private:
    friend class ov::npuw::LLMCompiledModel;
    friend class ov::npuw::CompiledModel;
    friend void ov::npuw::orc::serialize(ov::npuw::orc::Stream& stream, ov::npuw::weights::Bank& var);

    struct StoredTensor {
        LazyTensor lt;
        ov::Tensor tensor;
        std::optional<int64_t> owner_uid;
        std::optional<ov::AnyMap> params;
        std::optional<int64_t> copy_from_uid;
        bool write_combined = false;
        bool is_evaluated() const;
    };
    // Constant data pointer -> allocation uids, one per element type and size
    using BufferOwners = std::unordered_map<const void*, std::vector<int64_t>>;
    // Bank for specified device and their allocated memory
    struct DeviceBank {
        std::unordered_map<int64_t, StoredTensor> storage;
        std::unordered_multimap<LazyTensor, int64_t, LazyTensor::Hash> registered_tensors;
        std::unordered_multimap<std::size_t, int64_t> embedded_tensors;
        std::vector<LazyTensor> duplicates;
        // The source buffer may be gone or its address reused, so a hit is only trusted after comparing the bytes
        BufferOwners aliases;
    };
    std::unordered_map<std::string, DeviceBank> m_device_banks;

    // uid -> tensor to evaluate, ordered by uid
    using Candidates = std::map<int64_t, LazyTensor>;
    using Pending = std::vector<std::pair<int64_t, LazyTensor>>;
    // view uid -> uid of the allocation it shares
    using Views = std::map<int64_t, int64_t>;

    static Views find_earlier_owners(const DeviceBank& device_bank,
                                     const Candidates& candidates,
                                     const std::string& device);
    static BufferOwners split_owners_and_views(const Candidates& candidates, Views& views);
    void bind_views(DeviceBank& device_bank, const Views& views, const std::string& device);

    int64_t register_tensor(DeviceBank& device_bank,
                            const LazyTensor& tensor,
                            bool use_reshape_views,
                            const std::string& device,
                            const ov::AnyMap& params);
    const std::string& allocation_device(const std::string& device) const;
    void evaluate_cpu(DeviceBank& device_bank, const Pending& to_process);
    void evaluate_and_allocate_on_device(DeviceBank& device_bank, const Pending& to_process, const std::string& device);

    void serialize(ov::npuw::orc::Stream& stream);
    void deserialize(ov::npuw::orc::Stream& stream, std::optional<ov::npuw::orc::Version> expected_version = {});
    void deserialize_section(ov::npuw::orc::Stream& stream);
    void deserialize_weight_context(ov::npuw::orc::Stream& stream, std::size_t bank_size);
    void read_and_add_tensor(ov::npuw::orc::Stream& stream, int64_t uid, const std::string& device);
    void read_and_add_view(int64_t uid, int64_t owner_uid, const ov::Shape& shape, const std::string& device);

    mutable std::mutex m_mutex;
    std::mutex m_weight_sharing_mutex;
    std::shared_ptr<const ov::ICore> m_core = nullptr;
    std::string m_alloc_device;
    const ov::npuw::orc::Version m_version;
    int64_t uid_count = 0;
    std::string m_bank_name;
    std::unordered_map<std::string, Statistics> m_statistics;
};

std::shared_ptr<Bank> bank(const std::string& bank_name,
                           const std::shared_ptr<const ov::ICore>& core,
                           const std::string& alloc_device,
                           std::shared_ptr<ov::weight_sharing::Context> weight_shared_context = nullptr,
                           int32_t requested_version = -1,
                           bool ensure_compatibility = false);

}  // namespace weights
}  // namespace npuw
}  // namespace ov
