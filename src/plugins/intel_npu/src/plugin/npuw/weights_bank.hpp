// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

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

// In-memory bank key for weights of a submodel that was compiled off-device (no physical device to allocate on, so
// the weights stay in plain host memory). Deliberately distinct from "CPU": a real CPU submodel and an explicit
// NPUW_WEIGHTS_BANK_ALLOC=CPU must not be mixed up with weights that only wait for an NPU on the importing host.
inline constexpr const char* kOffDeviceBank = "OFF_DEVICE";

// Single predicate for "plain host memory" banks
inline bool is_host_bank(const std::string& bank_key) {
    return bank_key == "CPU" || bank_key == kOffDeviceBank;
}

// Name of the bank in a blob. The blob format is unchanged: the off-device bank is written under the un-indexed
// "NPU" key, which every reader already resolves for any "NPU.<n>" request (see Bank::get()).
inline std::string wire_bank_name(const std::string& bank_key) {
    return bank_key == kOffDeviceBank ? std::string("NPU") : bank_key;
}

class Bank : public WeightSharingContextAccessor {
public:
    static constexpr ov::npuw::orc::TypeId kOrcType =
        static_cast<ov::npuw::orc::TypeId>(ov::npuw::orc::schema_npuw::WeightsBank::ID);
    // Version 0 is the frozen baseline on the wire. Any further layout changes
    // must be introduced through a new versioned payload rather than by mutating v0.
    static constexpr ov::npuw::orc::Version kOrcVersion = 0u;
    // Version 1: the version 0 payload followed by the table of reshaped views (see serialize_views()).
    // Written only when the bank holds views.
    static constexpr ov::npuw::orc::Version kOrcVersionWithViews = 1u;

    Bank(const std::shared_ptr<const ov::ICore>& core,
         const std::string& alloc_device,
         const std::string& bank_name,
         std::shared_ptr<ov::weight_sharing::Context> weight_sharing_context = nullptr);

    // Register LazyTensor in a bank if it's not there. Returns LazyTensor's unique id.
    int64_t registerLT(const LazyTensor& tensor, const std::string& device, ov::AnyMap params = {});

    // Get registered, allocated and evaluated tensor on a specified device
    ov::Tensor get(int64_t uid, const std::string& device);

    // Evaluate and allocate all LazyTensors in the bank
    void evaluate_and_allocate();

    bool is_remote(int64_t uid) const;

    // Record the NPUW_WEIGHTS_BANK_NONCOHERENT policy of a model that puts NPU weights in this bank. Weights keep their
    // first allocation, so a model asking for the other policy gets the first model's memory type: warns then and keeps
    // the first policy.
    void claim_noncoherent_policy(bool noncoherent);

    std::string get_name() const;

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
        std::optional<ov::AnyMap> params;
        // Set for a Reshape: the uid whose allocation this tensor views. Views are never allocated.
        std::optional<int64_t> view_of;
        bool is_evaluated() const;
    };
    // Bank for specified device and their allocated memory
    struct DeviceBank {
        std::unordered_map<int64_t, StoredTensor> storage;
        std::unordered_map<LazyTensor, int64_t, LazyTensor::Hash> registered_tensors;
    };
    std::unordered_map<std::string, DeviceBank> m_device_banks;

    int64_t register_unlocked(DeviceBank& device_bank,
                              const LazyTensor& tensor,
                              const std::string& device,
                              ov::AnyMap params);
    void bind_views(DeviceBank& device_bank, Statistics& stats);
    bool has_views() const;

    void evaluate_cpu(DeviceBank& device_bank, const std::vector<LazyTensor>& to_process, const std::string& bank_key);
    // NPUW_WEIGHTS_BANK_ALLOC overrides the bank of every device except the off-device one
    std::string bank_key_for(const std::string& device) const;
    void evaluate_and_allocate_on_device(DeviceBank& device_bank,
                                         const std::vector<LazyTensor>& to_process,
                                         const std::string& device);

    void serialize(ov::npuw::orc::Stream& stream);
    void deserialize(ov::npuw::orc::Stream& stream);
    // Views are not written as tensors: this table maps each view to the uid it views
    void serialize_views(ov::npuw::orc::Stream& stream);
    void deserialize_views(ov::npuw::orc::Stream& stream);
    void deserialize_without_weight_context_impl(ov::npuw::orc::Stream& stream);
    void read_and_add_tensor(ov::npuw::orc::Stream& stream, int64_t uid, const std::string& device);

    mutable std::mutex m_mutex;
    std::mutex m_weight_sharing_mutex;
    std::shared_ptr<const ov::ICore> m_core = nullptr;
    std::string m_alloc_device;
    int64_t uid_count = 0;
    std::optional<bool> m_noncoherent_policy;
    std::string m_bank_name;
    std::unordered_map<std::string, Statistics> m_statistics;
};

std::shared_ptr<Bank> bank(const std::string& bank_name,
                           const std::shared_ptr<const ov::ICore>& core,
                           const std::string& alloc_device,
                           std::shared_ptr<ov::weight_sharing::Context> weight_shared_context = nullptr);

}  // namespace weights
}  // namespace npuw
}  // namespace ov
