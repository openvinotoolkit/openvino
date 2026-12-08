// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights_bank.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>

#include "intel_npu/config/npuw.hpp"
#include "intel_npu/utils/stable_tensor_view.hpp"
#include "logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "serialization.hpp"
#include "util.hpp"

using ov::npuw::weights::Bank;
using ov::npuw::weights::LazyTensor;
using ov::npuw::weights::tensor_factory;

using RemoteCtxCacheKey = std::string;
using RemoteCtxCacheMap = std::map<RemoteCtxCacheKey, ov::SoPtr<ov::IRemoteContext>>;

namespace {
ov::SoPtr<ov::IRemoteContext> get_cached_remote_context(RemoteCtxCacheMap& remote_ctxs,
                                                        const std::shared_ptr<const ov::ICore>& core,
                                                        const std::string& device,
                                                        const ov::AnyMap& params) {
    // stringify the parameters to create a unique key for the cache
    std::ostringstream key_stream;
    for (const auto& [name, param] : params) {
        key_stream << name << ':';
        param.print(key_stream);
        key_stream << '\n';
    }
    key_stream << device;
    auto key = key_stream.str();

    // create a context if it doesn't exist in the cache yet
    if (const auto it = remote_ctxs.find(key); it != remote_ctxs.end()) {
        return it->second;
    }

    auto context = params.empty() ? core->get_default_context(device) : core->create_context(device, params);
    remote_ctxs.emplace(std::move(key), context);
    return context;
}
}  // namespace

class BankManager {
public:
    static BankManager& getInstance() {
        static BankManager instance;
        return instance;
    }

private:
    BankManager() {}
    BankManager(const BankManager&) = delete;
    void operator=(const BankManager&) = delete;

public:
    // Public API
    std::shared_ptr<Bank> getBank(const std::string& bank_name,
                                  const std::shared_ptr<const ov::ICore>& core,
                                  const std::string& alloc_device,
                                  std::shared_ptr<ov::weight_sharing::Context> weight_shared_context,
                                  int32_t requested_version,
                                  bool ensure_compatibility);

private:
    // Data
    std::unordered_map<std::string, std::weak_ptr<Bank>> m_bank_map;
    std::mutex m_mutex;
};

Bank::Bank(const std::shared_ptr<const ov::ICore>& core,
           const std::string& alloc_device,
           const std::string& bank_name,
           std::shared_ptr<ov::weight_sharing::Context> weight_sharing_ctx,
           int32_t requested_version,
           bool ensure_compatibility)
    : WeightSharingContextAccessor(weight_sharing_ctx),
      m_core(core),
      m_alloc_device(alloc_device),
      m_version(serialization_version(requested_version, ensure_compatibility)),
      m_bank_name(bank_name) {
    if (m_bank_name.empty()) {
        auto unique_name = ov::npuw::util::generate_random_string();
        LOG_WARN("Got an empty name for weights bank! Using a uniquely generated instead: " << unique_name);
        m_bank_name = unique_name;
    }
}

static void merge_tensor_params(std::optional<ov::AnyMap>& stored_params,
                                ov::AnyMap new_params,
                                const std::string& alloc_device,
                                bool allocated) {
    // TODO properties are NPU specific at the moment, consider generalizing if needed
    if (!ov::npuw::util::starts_with(alloc_device, "NPU")) {
        return;
    }

    if (!stored_params) {
        // if stored_params doesn't exist yet, we simply store the incoming params
        stored_params = std::move(new_params);
        return;
    }

    // If the stored_params has already the property "ov::intel_npu::tensor_type" and
    // next params does not have it, we remove it from the stored_params to indicate it's must be cacheable
    // and we must not optimize it, as a tensor shared by several closures stays cacheable if any of them is read by the
    // host.
    const auto tensor_type = ov::intel_npu::tensor_type.name();
    if (new_params.count(tensor_type) == 0) {
        if (allocated && stored_params->count(tensor_type)) {
            LOG_WARN("Removing intel_npu::tensor_type from stored_params for device: "
                     << alloc_device << " will not affect the existing allocations that have already been made");
        }
        stored_params->erase(tensor_type);
    } else {
        // If the stored_params hasn't had the parameter from the very beginning,
        // we must not set the tensor type in stored_params from new_params,
        // as absence of the param means that some consumers expect the tensor to be cacheable.
        new_params.erase(tensor_type);
    }

    for (const auto& param : new_params) {
        stored_params->insert_or_assign(param.first, std::move(param.second));
    }
}

static bool compatible_with_consumer(bool write_combined, const ov::AnyMap& params, const std::string& device) {
    return !write_combined || !ov::npuw::util::starts_with(device, "NPU") ||
           params.count(ov::intel_npu::tensor_type.name()) != 0;
}

int64_t Bank::registerLT(const LazyTensor& tensor, const std::string& device, ov::AnyMap params) {
    const std::string& device_for_alloc = allocation_device(device);

    std::unique_lock guard(m_mutex);

    auto& device_bank = m_device_banks[device_for_alloc];
    return register_tensor(device_bank, tensor, supports_reshape_views(device), device_for_alloc, params);
}

int64_t Bank::register_tensor(DeviceBank& device_bank,
                              const LazyTensor& tensor,
                              bool use_reshape_views,
                              const std::string& device,
                              const ov::AnyMap& params) {
    std::optional<int64_t> owner_uid;
    if (use_reshape_views) {
        const auto source = tensor.reshape_source();
        if (source) {
            owner_uid = register_tensor(device_bank, source, true, device, params);
        }
    }

    std::optional<int64_t> copy_from_uid;
    const auto find_duplicate = [&](auto first, auto last) -> std::optional<int64_t> {
        for (auto iter = first; iter != last; ++iter) {
            auto& stored = device_bank.storage.at(iter->second);
            if (owner_uid != stored.owner_uid || !tensor.is_duplicate_of(stored.lt, stored.tensor)) {
                continue;
            }
            if (stored.is_evaluated() && !compatible_with_consumer(stored.write_combined, params, device)) {
                copy_from_uid = iter->second;
                continue;
            }
            merge_tensor_params(stored.params, params, device, stored.is_evaluated());
            return iter->second;
        }
        return std::nullopt;
    };
    const auto fingerprint = tensor.embedded_fingerprint();
    std::optional<int64_t> duplicate;
    if (fingerprint) {
        const auto range = device_bank.embedded_tensors.equal_range(*fingerprint);
        duplicate = find_duplicate(range.first, range.second);
    } else {
        const auto range = device_bank.registered_tensors.equal_range(tensor);
        duplicate = find_duplicate(range.first, range.second);
    }
    if (duplicate) {
        device_bank.duplicates.push_back(tensor);
        return *duplicate;
    }
    NPUW_ASSERT(uid_count < std::numeric_limits<int64_t>::max() && "Weights bank uid space exhausted");
    const auto uid = uid_count++;
    device_bank.registered_tensors.emplace(tensor, uid);
    if (fingerprint) {
        device_bank.embedded_tensors.emplace(*fingerprint, uid);
    }
    auto& stored = device_bank.storage[uid];
    stored = {tensor, ov::Tensor(), owner_uid, std::nullopt, copy_from_uid, false};
    merge_tensor_params(stored.params, params, device, false);
    return uid;
}

ov::Tensor Bank::get(int64_t uid, const std::string& device) {
    const std::string& device_for_alloc = allocation_device(device);

    std::unique_lock guard(m_mutex);

    auto iter_bank =
        std::find_if(m_device_banks.begin(), m_device_banks.end(), [&device_for_alloc, uid](const auto& device_bank) {
            if (device_bank.second.storage.count(uid) != 1) {
                return false;
            }
            // Exact device key, or the un-indexed "NPU" key written by old blobs,
            // which serves any NPU.<n> request for the uids restored under it. uids are unique across
            // the bank, so at most one key can hold a given uid.
            return device_bank.first == device_for_alloc ||
                   (device_bank.first == "NPU" && ov::npuw::util::starts_with(device_for_alloc, "NPU."));
        });
    OPENVINO_ASSERT(iter_bank != m_device_banks.end(),
                    "NPUW: weights bank '",
                    m_bank_name,
                    "' has no storage for device '",
                    device_for_alloc,
                    "'");
    auto& device_bank = iter_bank->second;
    auto iter_device = device_bank.storage.find(uid);

    NPUW_ASSERT(iter_device != device_bank.storage.end() && iter_device->second.tensor &&
                "Tensor should be registered and allocated first!");

    return iter_device->second.tensor;
}

struct TensorToAllocate {
    LazyTensor::Meta meta;
    ov::Tensor allocated_tensor;
    int64_t uid;
    ov::AnyMap params;
};

namespace {
// Reshaped view of an already allocated buffer, keeps the owner alive
ov::Tensor make_alias_view(const ov::Tensor& owner, const LazyTensor::Meta& meta) {
    NPUW_ASSERT(owner.get_element_type() == meta.type);
    auto owner_impl = ov::get_tensor_impl(owner);
    auto view = std::make_shared<intel_npu::StableTensorView>(owner_impl, meta.shape);
    return ov::make_tensor(ov::SoPtr<ov::ITensor>(view, owner_impl._so));
}

// A shorter view or another element type may start at the same address: only equal type and size can be shared
bool same_buffer_layout(const LazyTensor::Meta& a, const LazyTensor::Meta& b) {
    return a.type == b.type && ov::shape_size(a.shape) == ov::shape_size(b.shape);
}
}  // namespace

// The source buffer of an earlier owner may have been freed and its address reused by different data, so a hit is
// only taken after comparing the bytes: the candidate's own source is alive here, the owner's copy is host-accessible.
Bank::Views Bank::find_earlier_owners(const DeviceBank& device_bank,
                                      const Candidates& candidates,
                                      const std::string& device) {
    struct Match {
        int64_t uid;
        int64_t owner;
        const void* source;
        bool same_bytes = false;
    };
    std::vector<Match> matches;
    for (const auto& [uid, lt] : candidates) {
        const void* source = lt.const_data_ptr();
        if (source == nullptr) {
            continue;
        }
        const auto iter_alias = device_bank.aliases.find(source);
        if (iter_alias == device_bank.aliases.end()) {
            continue;
        }
        for (const auto owner_uid : iter_alias->second) {
            const auto iter_owner = device_bank.storage.find(owner_uid);
            if (iter_owner == device_bank.storage.end() || !iter_owner->second.tensor) {
                continue;
            }
            const auto& candidate = device_bank.storage.at(uid);
            if (!compatible_with_consumer(iter_owner->second.write_combined,
                                          candidate.params.value_or(ov::AnyMap{}),
                                          device)) {
                continue;
            }
            const auto& owner = iter_owner->second.tensor;
            if (same_buffer_layout(lt.eval_meta(), {owner.get_shape(), owner.get_element_type()})) {
                matches.push_back({uid, owner_uid, source});
                break;
            }
        }
    }
    ov::parallel_for(matches.size(), [&](std::size_t idx) {
        auto& match = matches[idx];
        const auto& owner = device_bank.storage.at(match.owner).tensor;
        match.same_bytes = std::memcmp(match.source, owner.data(), owner.get_byte_size()) == 0;
    });

    Views views;
    for (const auto& match : matches) {
        if (match.same_bytes) {
            views.emplace(match.uid, match.owner);
        }
    }
    return views;
}

// Within one pass every source buffer is alive, so equal pointers mean the same buffer: the lowest uid owns it and
// the rest become views of it. Returns the new owners.
Bank::BufferOwners Bank::split_owners_and_views(const Candidates& candidates, Views& views) {
    BufferOwners owners;
    for (const auto& [uid, lt] : candidates) {
        if (views.count(uid) != 0) {
            continue;
        }
        const void* source = lt.const_data_ptr();
        if (source == nullptr) {
            continue;
        }
        auto& source_owners = owners[source];
        const auto meta = lt.eval_meta();
        const auto iter_owner = std::find_if(source_owners.begin(), source_owners.end(), [&](int64_t owner_uid) {
            return same_buffer_layout(meta, candidates.at(owner_uid).eval_meta());
        });
        if (iter_owner == source_owners.end()) {
            source_owners.push_back(uid);
        } else {
            views.emplace(uid, *iter_owner);
        }
    }
    return owners;
}

void Bank::bind_views(DeviceBank& device_bank, const Views& views, const std::string& device) {
    std::size_t shared_bytes = 0u;
    for (const auto& [uid, owner_uid] : views) {
        const auto& owner = device_bank.storage.at(owner_uid).tensor;
        NPUW_ASSERT(owner && "Owner of a shared tensor should be allocated first!");
        auto& stored_tensor = device_bank.storage.at(uid);
        auto view = make_alias_view(owner, stored_tensor.lt.eval_meta());
        register_tensor_as_shared_weight_source(uid, device, view);
        stored_tensor.tensor = std::move(view);
        stored_tensor.write_combined = device_bank.storage.at(owner_uid).write_combined;
        shared_bytes += owner.get_byte_size();
    }
    if (!views.empty()) {
        LOG_INFO("WeightsBank: shared " << views.size() << " tensors with existing allocations on " << device
                                        << ", covering " << shared_bytes / 1024.0 / 1024.0 << " MiB of views");
    }
}

static void appendStat(Bank::Statistics& stat, const TensorToAllocate& st) {
    if (st.params.count(ov::intel_npu::tensor_type.name())) {
        stat.values["non_coherent_mem_weights"]++;
        stat.values["non_coherent_mem_bytes"] += st.allocated_tensor.get_byte_size();
    }
    stat.values["total_weights"]++;
    stat.values["total_bytes"] += st.allocated_tensor.get_byte_size();
}

static bool wc_weights_requested() {
    static const bool enabled = [] {
        // OPENVINO_NPUW_WC_WEIGHTS=1 allocates NPU-only weights write-combined, i.e. not snooped by the NPU.
        // Default value or absent is write-combined enabled (1).
        const char* v = std::getenv("OPENVINO_NPUW_WC_WEIGHTS");
        if (v == nullptr) {
            // turn on by default
            return true;
        }
        std::string wc_value(v);
        std::transform(wc_value.begin(), wc_value.end(), wc_value.begin(), [](unsigned char c) {
            return std::tolower(c);
        });
        return wc_value.empty() || wc_value == "1" || wc_value == "true" || wc_value == "yes";
    }();
    return enabled;
}

void Bank::evaluate_and_allocate() {
    std::unique_lock guard(m_mutex);
    std::vector<LazyTensor> to_detach;

    for (auto&& bank : m_device_banks) {
        const auto& device_for_alloc = bank.first;
        auto& device_bank = bank.second;

        Pending to_process;
        to_process.reserve(device_bank.storage.size());
        for (const auto& el : device_bank.storage) {
            // Add non-allocated tensors for furter evaluation and allocation
            if (!el.second.is_evaluated()) {
                to_process.emplace_back(el.first, el.second.lt);
                to_detach.push_back(el.second.lt);
            }
        }

        if (device_for_alloc == "CPU") {
            evaluate_cpu(device_bank, to_process);
        } else {
            evaluate_and_allocate_on_device(device_bank, to_process, device_for_alloc);
        }
    }  // for (m_device_banks)
    for (auto& tensor : to_detach) {
        tensor.detach();
    }
    for (auto& bank : m_device_banks) {
        for (auto& duplicate : bank.second.duplicates) {
            duplicate.detach();
        }
        bank.second.duplicates.clear();
    }
}

void Bank::evaluate_cpu(Bank::DeviceBank& device_bank, const Pending& to_process) {
    // Note: not locking here. This is a private function, so Bank should handle the locks around it
    // as we lock in evaluate_and_allocate() now.
    ov::parallel_for(to_process.size(), [&](std::size_t idx) {
        const auto& [uid, lt] = to_process[idx];
        auto t = lt.eval();

        auto& stored_tensor = device_bank.storage.at(uid);

        // Each LazyTensor describes either a shared `constant` or a shared `transformation` of such constants.
        // "Shared" means that, once allocated, the tensor's memory may be reused across different compiled-model
        // instances if the same `transformation` is repeated. If other models repeat the same `transformations`, the
        // LazyTensor representing a given `transformation` will have the same UID in the `Bank`. Encountering the same
        // UID while compiling another model using the same `Bank` means that the `transformation` has already been
        // encountered and its memory may already be allocated. The memory for a shared `transformation` is allocated as
        // follows:
        // 1. Allocate memory for the shared `transformation`, aligned to the page size for subsequent use.
        // 2. Register the allocated memory as a `source_id` in `ov::weight_sharing::Context`.
        //    The `source_id` has the same value as the UID of the shared `transformation` represented by the
        //    LazyTensor.
        // 3. Create an `ov::Tensor` using the allocated memory.
        // `WeightSharingContextAccessor` only introduces step 2, while encapsulating step 1 internally.
        // `WeightSharingContextAccessor` owns and manages access to the shared weight memory.
        // It also provides access to `ov::weight_sharing::Context`.
        {
            // Serialize mapper and context updates among workers in this parallel_for.
            std::lock_guard weight_sharing_guard(m_weight_sharing_mutex);
            auto shared_source =
                this->request_shared_weight_source_buffer(uid, t.get_element_type(), t.get_shape(), "CPU");
            stored_tensor.tensor = tensor_factory(nullptr, t.get_element_type(), t.get_shape(), shared_source);
        }
        // Get ownership of the weights, might be a mmaped object during import
        t.copy_to(stored_tensor.tensor);
    });
}

// Note: there are no locks in this function's parallel_for
// At this point all the LazyTensor->Tensor pairs in the map are already
// allocated and there are no conflicting reads/writes since all the tensors are unique.

// FIXME: this whole flow could be improved for the same bank
// processing from different threads. We could separate LazyTensors
// evaluation and the bank access. But it requires additional rework.
void Bank::evaluate_and_allocate_on_device(Bank::DeviceBank& device_bank,
                                           const Pending& to_process,
                                           const std::string& device) {
    // Note: not locking here. This is a private function, so Bank should handle the locks around it
    // as we lock in evaluate_and_allocate() now.
    Candidates candidates;
    for (const auto& [uid, lt] : to_process) {
        candidates.emplace(uid, lt);
    }

    // Tensors which only differ by shape from an already allocated one are views of it, not new allocations
    Views views;
    BufferOwners owners;
    if (m_version >= 1u) {
        views = find_earlier_owners(device_bank, candidates, device);
        for (const auto& [uid, lt] : candidates) {
            const auto& owner_uid = device_bank.storage.at(uid).owner_uid;
            if (owner_uid) {
                views.emplace(uid, *owner_uid);
            }
        }
        owners = split_owners_and_views(candidates, views);
    }

    for (auto iter = views.rbegin(); iter != views.rend(); ++iter) {
        auto& owner = device_bank.storage.at(iter->second);
        const auto& view = device_bank.storage.at(iter->first);
        merge_tensor_params(owner.params, view.params.value_or(ov::AnyMap{}), device, owner.is_evaluated());
    }

    std::vector<TensorToAllocate> uids_to_allocated;
    uids_to_allocated.reserve(candidates.size() - views.size());
    for (const auto& [uid, lt] : candidates) {
        if (views.count(uid) == 0) {
            uids_to_allocated.push_back(
                {lt.eval_meta(), ov::Tensor(), uid, device_bank.storage.at(uid).params.value_or(ov::AnyMap{})});
        }
    }

    // Allocate memory sequentially - in order of UID
    const bool use_wc = wc_weights_requested();
    RemoteCtxCacheMap remote_ctxs;
    for (auto&& allocated : uids_to_allocated) {
        if (!use_wc) {
            allocated.params.erase(ov::intel_npu::tensor_type.name());
        }
        auto ctx = get_cached_remote_context(remote_ctxs, m_core, device, allocated.params);
        OPENVINO_ASSERT(ctx, "Failed to obtain weights allocation context for device ", device);
        allocated.allocated_tensor = tensor_factory(ctx._ptr, allocated.meta.type, allocated.meta.shape, nullptr);
    }

    // Evaluate and copy into the device memory
    ov::parallel_for(uids_to_allocated.size(), [&](std::size_t idx) {
        auto& allocated = uids_to_allocated[idx];
        auto& stored_tensor = device_bank.storage.at(allocated.uid);

        if (stored_tensor.copy_from_uid) {
            device_bank.storage.at(*stored_tensor.copy_from_uid).tensor.copy_to(allocated.allocated_tensor);
        } else {
            auto transformed = stored_tensor.lt.eval();
            transformed.copy_to(allocated.allocated_tensor);
        }
    });

    for (const auto& allocated : uids_to_allocated) {
        register_tensor_as_shared_weight_source(allocated.uid, device, allocated.allocated_tensor);
    }
    for (auto& allocated : uids_to_allocated) {
        appendStat(m_statistics[device], allocated);
        auto& stored = device_bank.storage.at(allocated.uid);
        stored.tensor = std::move(allocated.allocated_tensor);
        stored.write_combined = allocated.params.count(ov::intel_npu::tensor_type.name()) != 0;
        stored.params = std::move(allocated.params);
        stored.copy_from_uid.reset();
    }
    LOG_INFO("[NPUW_WC_WEIGHTS] bank '" << m_bank_name << "' on " << device << ": WC weights requested: "
                                        << (use_wc ? "yes" : "no") << m_statistics[device].to_string());

    // Published only once the owners are allocated, so a failed pass leaves no entry behind
    for (const auto& [key, new_owners] : owners) {
        auto& stored_owners = device_bank.aliases[key];
        for (const auto uid : new_owners) {
            const auto& new_owner = device_bank.storage.at(uid).tensor;
            const auto iter = std::find_if(stored_owners.begin(), stored_owners.end(), [&](int64_t owner_uid) {
                const auto& owner = device_bank.storage.at(owner_uid).tensor;
                return same_buffer_layout({new_owner.get_shape(), new_owner.get_element_type()},
                                          {owner.get_shape(), owner.get_element_type()});
            });
            if (iter == stored_owners.end()) {
                stored_owners.push_back(uid);
            } else {
                *iter = uid;
            }
        }
    }
    bind_views(device_bank, views, device);
}

bool Bank::is_remote(int64_t uid) const {
    // FIXME: make generic
    std::unique_lock guard(m_mutex);

    for (const auto& bank : m_device_banks) {
        if (ov::npuw::util::starts_with(bank.first, "NPU")) {
            if (bank.second.storage.find(uid) != bank.second.storage.end()) {
                // Found in NPU bank so considered remote (utterly wrong for the generic case)
                return true;
            }
        }
    }
    return false;
}

void Bank::serialize(ov::npuw::orc::Stream& stream) {
    NPUW_ASSERT(stream.output() && "Bank::serialize must use an output stream");
    const bool preserve_views = m_version >= 1u;
    LOG_INFO("Serializing weights bank...");
    LOG_BLOCK();

    std::unique_lock guard(m_mutex);
    // The native context format writes every UID separately; v1 must retain owner/view relationships.
    if (!preserve_views && this->serialize_native_format(stream)) {
        LOG_INFO("Bank has been serialized using OV weight sharing.");
        return;
    }

    if (preserve_views) {
        // The reserved bank count distinguishes this payload from the frozen v0 layout.
        std::size_t marker = std::numeric_limits<std::size_t>::max();
        std::uint16_t payload_version = 1;
        stream & marker & payload_version;
    }
    std::size_t bank_size = m_device_banks.size();
    stream & bank_size;

    for (const auto& elem : m_device_banks) {
        const auto& device = elem.first;
        const auto& device_bank = elem.second;
        auto storage_size = device_bank.storage.size();
        stream & device & storage_size;
        // Write tensors sequentially according to sorted uids for better memory allocation and utilization
        std::set<int64_t> uids;
        for (const auto& t_pair : device_bank.storage) {
            uids.insert(t_pair.first);
        }

        BufferOwners serialized_owners;
        for (const auto& uid : uids) {
            stream & uid;
            auto tensor = device_bank.storage.at(uid).tensor;
            int64_t owner_uid = -1;
            if (preserve_views && device != "CPU" && tensor && tensor.get_byte_size() != 0) {
                auto& owners = serialized_owners[tensor.data()];
                for (const auto candidate_uid : owners) {
                    const auto& candidate = device_bank.storage.at(candidate_uid).tensor;
                    if (same_buffer_layout({tensor.get_shape(), tensor.get_element_type()},
                                           {candidate.get_shape(), candidate.get_element_type()})) {
                        owner_uid = candidate_uid;
                        break;
                    }
                }
                if (owner_uid == -1) {
                    owners.push_back(uid);
                }
            }
            if (preserve_views) {
                const bool is_view = owner_uid != -1;
                stream & is_view;
                if (is_view) {
                    auto shape = tensor.get_shape();
                    stream & owner_uid & shape;
                    continue;
                }
            }
            transfer_tensor(stream, tensor);
        }
    }

    LOG_INFO("DONE.");
}

void Bank::read_and_add_view(int64_t uid, int64_t owner_uid, const ov::Shape& shape, const std::string& device) {
    std::unique_lock guard(m_mutex);
    NPUW_ASSERT(uid >= 0 && uid < std::numeric_limits<int64_t>::max() && "Malformed blob: invalid weights bank uid");
    NPUW_ASSERT(owner_uid >= 0 && owner_uid < uid && "Malformed blob: invalid weights bank view owner");
    for (const auto& bank : m_device_banks) {
        NPUW_ASSERT(bank.second.storage.count(uid) == 0 && "Malformed blob: duplicate weights bank uid");
    }
    auto& device_bank = m_device_banks[device];
    const auto owner_it = device_bank.storage.find(owner_uid);
    NPUW_ASSERT(owner_it != device_bank.storage.end() && owner_it->second.tensor &&
                "Malformed blob: weights bank view owner not found");
    const auto& owner = owner_it->second.tensor;
    const auto byte_size = ov::util::get_memory_size_safe(owner.get_element_type(), shape);
    NPUW_ASSERT(byte_size && *byte_size == owner.get_byte_size() && ov::shape_size(shape) == owner.get_size() &&
                "Malformed blob: weights bank view shape does not match owner");
    device_bank.storage[uid].tensor = make_alias_view(owner, {shape, owner.get_element_type()});
    device_bank.storage[uid].owner_uid = owner_uid;
    register_tensor_as_shared_weight_source(uid, device, device_bank.storage[uid].tensor);
    uid_count = std::max(uid_count, uid + 1);
}

void Bank::read_and_add_tensor(ov::npuw::orc::Stream& stream, int64_t uid, const std::string& device) {
    // This method is supposed to be used only during deserialization
    std::unique_lock guard(m_mutex);
    NPUW_ASSERT(uid >= 0 && "Malformed blob: negative weights bank uid");
    NPUW_ASSERT(static_cast<uint64_t>(uid) < static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
                "Malformed blob: weights bank uid exceeds max int value");

    for (const auto& bank : m_device_banks) {
        NPUW_ASSERT(bank.second.storage.count(uid) == 0 && "Malformed blob: duplicate weights bank uid");
    }
    auto& device_bank = m_device_banks[device];
    uid_count = std::max(uid_count, uid + 1);

    if (device == "CPU") {
        transfer_tensor(stream,
                        device_bank.storage[uid].tensor,
                        [&](const ov::element::Type& type, const ov::Shape& shape) {
                            auto source = request_shared_weight_source_buffer(uid, type, shape, device);
                            return tensor_factory(nullptr, type, shape, source);
                        });
        return;
    }

    // Need to allocate on device and copy deserialized tensor to that memory
    auto remote_ctx = m_core->get_default_context(device)._ptr;
    transfer_tensor(stream,
                    device_bank.storage[uid].tensor,
                    [&remote_ctx](const ov::element::Type& type, const ov::Shape& shape) {
                        ov::SoPtr<ov::ITensor> remote_tensor = remote_ctx->create_host_tensor(type, shape);
                        return ov::make_tensor(remote_tensor);
                    });
    NPUW_ASSERT(device_bank.storage[uid].tensor && "Remote tensor should be initialized during bank deserialize");
    device_bank.storage[uid].lt = LazyTensor();
    register_tensor_as_shared_weight_source(uid, device, device_bank.storage[uid].tensor);
}

std::string Bank::get_name() const {
    return m_bank_name;
}

ov::npuw::orc::Version Bank::get_version() const {
    return m_version;
}

const std::string& Bank::allocation_device(const std::string& device) const {
    return m_alloc_device.empty() ? device : m_alloc_device;
}

bool Bank::supports_reshape_views(const std::string& device) const {
    return m_version >= 1u && allocation_device(device) != "CPU";
}

ov::npuw::orc::Version Bank::serialization_version(int32_t requested_version, bool ensure_compatibility) {
    OPENVINO_ASSERT(requested_version == -1 || requested_version == 0 || requested_version == 1,
                    "Unsupported NPUW_BANK_COMPATIBILITY_VERSION: ",
                    requested_version);
    OPENVINO_ASSERT(!ensure_compatibility || requested_version <= 0,
                    "NPUW_ENSURE_COMPATIBILITY requires weights bank version 0");
    return requested_version == -1 ? (ensure_compatibility ? 0u : kOrcVersion)
                                   : static_cast<ov::npuw::orc::Version>(requested_version);
}

LazyTensor Bank::prepare_tensor(const LazyTensor& tensor, const std::string& device) const {
    if (m_version == 0u) {
        return tensor;
    }
    const auto prepared = tensor.prepare_weight_source_types();
    return supports_reshape_views(device) ? prepared.canonicalize_constant_shape() : prepared;
}

void Bank::deserialize_section(ov::npuw::orc::Stream& stream) {
    deserialize(stream, m_version);
}

void Bank::deserialize(ov::npuw::orc::Stream& stream, std::optional<ov::npuw::orc::Version> expected_version) {
    NPUW_ASSERT(stream.input() && "Bank::deserialize must use an input stream");
    LOG_INFO("Deserializing weights bank...");
    LOG_BLOCK();

    std::size_t bank_size = 0;
    stream & bank_size;
    bool preserve_views = false;
    if (bank_size == std::numeric_limits<std::size_t>::max()) {
        std::uint16_t version = 0;
        stream & version;
        OPENVINO_ASSERT(version == 1, "Unsupported weights bank payload version ", version);
        stream & bank_size;
        preserve_views = true;
    }
    OPENVINO_ASSERT(!expected_version || *expected_version == (preserve_views ? 1u : 0u),
                    "Weights bank section and payload versions do not match");

    if (!preserve_views && m_context) {
        deserialize_weight_context(stream, bank_size);
        return;
    }

    for (std::size_t i = 0; i < bank_size; ++i) {
        std::string device;
        stream & device;
        std::size_t storage_size = 0;
        stream & storage_size;
        for (std::size_t j = 0; j < storage_size; ++j) {
            int64_t uid = -1;
            stream & uid;
            bool is_view = false;
            if (preserve_views) {
                stream & is_view;
            }
            if (is_view) {
                int64_t owner_uid = -1;
                ov::Shape shape;
                stream & owner_uid & shape;
                read_and_add_view(uid, owner_uid, shape, device);
            } else {
                read_and_add_tensor(stream, uid, device);
            }
        }
    }
    LOG_INFO("DONE.");
}

void Bank::deserialize_weight_context(ov::npuw::orc::Stream& stream, std::size_t bank_size) {
    std::unique_lock guard(m_mutex);
    OPENVINO_ASSERT(m_core, "Bank::deserialize requires a core for the weight-sharing context");
    const auto uids = consume_from(stream, *m_core, bank_size);
    for (const auto uid : uids) {
        NPUW_ASSERT(uid >= 0 && uid < std::numeric_limits<int64_t>::max() &&
                    "Malformed blob: invalid weights bank uid");
        for (const auto& bank : m_device_banks) {
            NPUW_ASSERT(bank.second.storage.count(uid) == 0 && "Malformed blob: duplicate weights bank uid");
        }
        uid_count = std::max(uid_count, uid + 1);
        const auto context_ids = ids_mapper.get_ov_context_ids(uid);
        NPUW_ASSERT(context_ids.has_value() && "Bank::deserialize: Context IDs not found for UID");
        const auto source_id = context_ids->first;
        const auto registry_it = m_context->m_weight_registry.find(source_id);
        NPUW_ASSERT(registry_it != m_context->m_weight_registry.end() &&
                    "Bank::deserialize: Source ID not found in weight registry");
        NPUW_ASSERT(registry_it->second.size() == 1 &&
                    "Bank::deserialize: weight_meta_map must contain exactly one entry");
        const auto weight_source = ov::weight_sharing::get_runtime_weight_source(*m_context, source_id);
        const auto shared_source = weight_source.m_weights.lock();
        NPUW_ASSERT(shared_source && "Bank::deserialize: WeightSource must provide a valid shared source buffer");
        for (const auto& [constant_id, weight_meta] : registry_it->second) {
            NPUW_ASSERT(constant_id == 0 && weight_meta.m_offset == 0 &&
                        "Bank::deserialize: invalid transformed constant");
            auto constant_buffer = ov::weight_sharing::get_buffer(*m_context, shared_source, constant_id);
            const auto& constant = get_transformed_constant(weight_source.m_device, uid);
            auto& stored = m_device_banks[weight_source.m_device].storage[uid];
            stored.tensor = weight_source.m_device == "CPU"
                                ? tensor_factory(nullptr, weight_meta.m_type, constant.get_shape(), constant_buffer)
                                : tensor_from_shared_buffer(shared_source);
        }
    }
}

bool Bank::StoredTensor::is_evaluated() const {
    return static_cast<bool>(tensor);
}

std::string Bank::Statistics::to_string() const {
    std::ostringstream oss;
    for (const auto& [key, value] : values) {
        oss << key << ": ";

        if (key.find("bytes") != std::string::npos) {
            oss << (value >> 20) << " MiB" << "\n";
        } else {
            oss << value << "\n";
        }
    }
    return oss.str();
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::weights::Bank& var) {
    if (stream.output()) {
        var.serialize(stream);
    } else {
        var.deserialize(stream);
    }
}

std::shared_ptr<Bank> BankManager::getBank(const std::string& bank_name,
                                           const std::shared_ptr<const ov::ICore>& core,
                                           const std::string& alloc_device,
                                           std::shared_ptr<ov::weight_sharing::Context> weight_shared_context,
                                           int32_t requested_version,
                                           bool ensure_compatibility) {
    std::unique_lock guard(m_mutex);

    auto iter = m_bank_map.find(bank_name);
    auto existing = iter == m_bank_map.end() ? std::shared_ptr<Bank>{} : iter->second.lock();
    if (!existing) {
        auto bank = std::make_shared<Bank>(core,
                                           alloc_device,
                                           bank_name,
                                           weight_shared_context,
                                           requested_version,
                                           ensure_compatibility);
        m_bank_map[bank_name] = bank;
        return bank;
    }
    OPENVINO_ASSERT(existing->get_version() == Bank::serialization_version(requested_version, ensure_compatibility),
                    "Weights bank '",
                    bank_name,
                    "' is already in use with a different NPUW_BANK_COMPATIBILITY_VERSION");
    return existing;
}

std::shared_ptr<Bank> ov::npuw::weights::bank(const std::string& bank_name,
                                              const std::shared_ptr<const ov::ICore>& core,
                                              const std::string& alloc_device,
                                              std::shared_ptr<ov::weight_sharing::Context> weight_shared_context,
                                              int32_t requested_version,
                                              bool ensure_compatibility) {
    if (bank_name.empty()) {
        // Don't share this bank in manager
        return std::make_shared<Bank>(core,
                                      alloc_device,
                                      bank_name,
                                      weight_shared_context,
                                      requested_version,
                                      ensure_compatibility);
    }

    auto& instance = BankManager::getInstance();
    return instance
        .getBank(bank_name, core, alloc_device, weight_shared_context, requested_version, ensure_compatibility);
}
