// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights_bank.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>

#include "intel_npu/config/npuw.hpp"
#include "intel_npu/utils/stable_tensor_view.hpp"
#include "logging.hpp"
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
                                  std::shared_ptr<ov::weight_sharing::Context> weight_shared_context = nullptr);

private:
    // Data
    std::unordered_map<std::string, std::weak_ptr<Bank>> m_bank_map;
    std::mutex m_mutex;
};

Bank::Bank(const std::shared_ptr<const ov::ICore>& core,
           const std::string& alloc_device,
           const std::string& bank_name,
           std::shared_ptr<ov::weight_sharing::Context> weight_sharing_ctx)
    : WeightSharingContextAccessor(weight_sharing_ctx),
      m_core(core),
      m_alloc_device(alloc_device),
      m_bank_name(bank_name) {
    if (m_bank_name.empty()) {
        auto unique_name = ov::npuw::util::generate_random_string();
        LOG_WARN("Got an empty name for weights bank! Using a uniquely generated instead: " << unique_name);
        m_bank_name = unique_name;
    }
}

static void merge_tensor_params(std::optional<ov::AnyMap>& stored_params,
                                ov::AnyMap new_params,
                                const std::string& alloc_device) {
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
        LOG_WARN("Removing intel_npu::tensor_type from stored_params for device: "
                 << alloc_device << " will not affect the existing allocations that have already been made");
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

std::string Bank::bank_key_for(const std::string& device) const {
    return (m_alloc_device.empty() || device == kOffDeviceBank) ? device : m_alloc_device;
}

int64_t Bank::registerLT(const LazyTensor& tensor, const std::string& device, ov::AnyMap params) {
    const std::string device_for_alloc = bank_key_for(device);

    std::unique_lock guard(m_mutex);
    return register_unlocked(m_device_banks[device_for_alloc], tensor, device_for_alloc, std::move(params));
}

int64_t Bank::register_unlocked(DeviceBank& device_bank,
                                const LazyTensor& tensor,
                                const std::string& device,
                                ov::AnyMap params) {
    // A Reshape views the allocation of its source, so the source is always registered on its own
    std::optional<int64_t> view_of;
    if (const auto source = tensor.get_source_of_reshape()) {
        const auto source_uid = register_unlocked(device_bank, source, device, params);
        view_of = device_bank.storage.at(source_uid).view_of.value_or(source_uid);
    }

    auto iter_registered = device_bank.registered_tensors.find(tensor);
    if (iter_registered == device_bank.registered_tensors.end()) {
        NPUW_ASSERT(uid_count < std::numeric_limits<int64_t>::max() && "Weights bank uid space exhausted");
        auto uid = uid_count++;
        device_bank.registered_tensors[tensor] = uid;
        auto& stored_tensor = device_bank.storage[uid];
        stored_tensor.lt = tensor;
        stored_tensor.view_of = view_of;

        merge_tensor_params(stored_tensor.params, std::move(params), device);
        return uid;
    }

    auto& stored_tensor = device_bank.storage.at(iter_registered->second);
    merge_tensor_params(stored_tensor.params, std::move(params), device);
    // Already registered - can be safely detach the incoming tensor. Not if it is the very object the bank
    // evaluates later, and not a Reshape: its source may be that object, and was handled above.
    if (!view_of && !tensor.is_same_object(stored_tensor.lt)) {
        const_cast<LazyTensor&>(tensor).detach();
    }
    return iter_registered->second;
}

ov::Tensor Bank::get(int64_t uid, const std::string& device) {
    const std::string device_for_alloc = bank_key_for(device);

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

static void appendStat(Bank::Statistics& stat, const TensorToAllocate& st) {
    if (st.params.count(ov::intel_npu::tensor_type.name())) {
        stat.values["non_coherent_mem_weights"]++;
        stat.values["non_coherent_mem_bytes"] += st.allocated_tensor.get_byte_size();
    }
    stat.values["total_weights"]++;
    stat.values["total_bytes"] += st.allocated_tensor.get_byte_size();
}

void Bank::evaluate_and_allocate() {
    std::unique_lock guard(m_mutex);

    for (auto&& bank : m_device_banks) {
        const auto& device_for_alloc = bank.first;
        auto& device_bank = bank.second;

        std::vector<LazyTensor> to_process;
        to_process.reserve(device_bank.storage.size());
        for (const auto& el : device_bank.storage) {
            // Add non-allocated tensors for furter evaluation and allocation. Views are bound below.
            if (!el.second.is_evaluated() && !el.second.view_of) {
                to_process.push_back(el.second.lt);
            }
        }

        if (is_host_bank(device_for_alloc)) {
            evaluate_cpu(device_bank, to_process, wire_bank_name(device_for_alloc));
            bind_views(device_bank, m_statistics[device_for_alloc]);
        } else {
            evaluate_and_allocate_on_device(device_bank, to_process, device_for_alloc);
        }
    }  // for (m_device_banks)
}

void Bank::bind_views(DeviceBank& device_bank, Statistics& stats) {
    // Note: not locking here, the callers hold m_mutex
    for (auto& [uid, stored_tensor] : device_bank.storage) {
        if (!stored_tensor.view_of || stored_tensor.is_evaluated()) {
            continue;
        }
        const auto& source = device_bank.storage.at(*stored_tensor.view_of);
        NPUW_ASSERT(source.is_evaluated() && "The source of a view should be allocated first!");
        stored_tensor.tensor = stored_tensor.lt.get_reshaped_view_tensor(source.tensor);
        stats.values["shared_mem_weights"]++;
        stats.values["shared_mem_bytes"] += stored_tensor.tensor.get_byte_size();
    }
}

bool Bank::has_views() const {
    std::unique_lock guard(m_mutex);
    for (const auto& bank : m_device_banks) {
        for (const auto& el : bank.second.storage) {
            if (el.second.view_of) {
                return true;
            }
        }
    }
    return false;
}

void Bank::evaluate_cpu(Bank::DeviceBank& device_bank,
                        const std::vector<LazyTensor>& to_process,
                        const std::string& bank_key) {
    // Note: not locking here. This is a private function, so Bank should handle the locks around it
    // as we lock in evaluate_and_allocate() now.
    ov::parallel_for(to_process.size(), [&](std::size_t idx) {
        const auto& lt = to_process[idx];
        auto iter_device_registered = device_bank.registered_tensors.find(lt);
        NPUW_ASSERT(iter_device_registered != device_bank.registered_tensors.end() &&
                    "Tensor should be registered first!");
        auto uid = iter_device_registered->second;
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
                this->request_shared_weight_source_buffer(uid, t.get_element_type(), t.get_shape(), bank_key);
            stored_tensor.tensor = tensor_factory(nullptr, t.get_element_type(), t.get_shape(), shared_source);
        }
        // Get ownership of the weights, might be a mmaped object during import
        t.copy_to(stored_tensor.tensor);
        const_cast<LazyTensor&>(lt).detach();
    });
}

// Note: there are no locks in this function's parallel_for
// At this point all the LazyTensor->Tensor pairs in the map are already
// allocated and there are no conflicting reads/writes since all the tensors are unique.

// FIXME: this whole flow could be improved for the same bank
// processing from different threads. We could separate LazyTensors
// evaluation and the bank access. But it requires additional rework.
void Bank::evaluate_and_allocate_on_device(Bank::DeviceBank& device_bank,
                                           const std::vector<LazyTensor>& to_process,
                                           const std::string& device) {
    // Note: not locking here. This is a private function, so Bank should handle the locks around it
    // as we lock in evaluate_and_allocate() now.
    std::vector<TensorToAllocate> uids_to_allocated;
    uids_to_allocated.reserve(to_process.size());

    for (const auto& lt : to_process) {
        auto iter_device_registered = device_bank.registered_tensors.find(lt);
        NPUW_ASSERT(iter_device_registered != device_bank.registered_tensors.end() &&
                    "Tensor should be registered first!");
        auto uid = iter_device_registered->second;
        uids_to_allocated.push_back(
            {lt.eval_meta(), ov::Tensor(), uid, device_bank.storage.at(uid).params.value_or(ov::AnyMap{})});
    }
    // Sort by UIDs, lowest first
    std::sort(uids_to_allocated.begin(),
              uids_to_allocated.end(),
              [](const TensorToAllocate& a, const TensorToAllocate& b) {
                  return a.uid < b.uid;
              });

    // WC weights are requested per tensor via the tensor_type param (see NPUW_WEIGHTS_BANK_NONCOHERENT)
    const bool use_wc = std::any_of(uids_to_allocated.begin(), uids_to_allocated.end(), [](const auto& t) {
        return t.params.count(ov::intel_npu::tensor_type.name()) > 0;
    });
    // Allocate memory sequentially - in order of UID
    RemoteCtxCacheMap remote_ctxs;
    for (auto&& allocated : uids_to_allocated) {
        auto ctx = get_cached_remote_context(remote_ctxs, m_core, device, allocated.params);
        // The main difference here in comparison to the CPU path is that
        // we don't ask WeightSharingContextAccessor for creating the shared buffer beforehand,
        // because OpenVINO and NPU plugin do not provide an API for constructing a Host Tensor
        // from a predefined staged memory buffer.
        // Instead we create the tensor first, extract the buffer from it, and then register it as a shared weight
        // source buffer.
        //
        // Registration here is sequential under Bank::m_mutex. The CPU path uses a bank-scoped mutex because its
        // registration runs in parallel_for.
        ov::Tensor tensor = tensor_factory(ctx._ptr, allocated.meta.type, allocated.meta.shape, nullptr);
        this->register_tensor_as_shared_weight_source(allocated.uid, device, tensor);
        allocated = {allocated.meta, std::move(tensor), allocated.uid, allocated.params};
        appendStat(m_statistics[device], allocated);
    }

    // Evaluate and copy into the device memory
    ov::parallel_for(uids_to_allocated.size(), [&](std::size_t idx) {
        auto& allocated = uids_to_allocated[idx];
        auto& stored_tensor = device_bank.storage.at(allocated.uid);

        auto transformed = stored_tensor.lt.eval();
        transformed.copy_to(allocated.allocated_tensor);
        stored_tensor.tensor = std::move(allocated.allocated_tensor);

        // Detach the evaluated LazyTensor from its memory here - when it is 100%
        // not needed anymore (transformations, if any, and copies are done)
        // Note: this is the non-CPU path!
        const_cast<LazyTensor&>(stored_tensor.lt).detach();
    });

    bind_views(device_bank, m_statistics[device]);

    LOG_INFO("[NPUW_WEIGHTS_BANK_NONCOHERENT] bank '" << m_bank_name << "' on " << device << ": WC weights requested: "
                                                      << (use_wc ? "yes" : "no") << m_statistics[device].to_string());
}

void Bank::claim_noncoherent_policy(bool noncoherent) {
    std::unique_lock guard(m_mutex);
    if (!m_noncoherent_policy.has_value()) {
        m_noncoherent_policy = noncoherent;
    } else if (*m_noncoherent_policy != noncoherent) {
        LOG_WARN("Weights bank '" << m_bank_name << "' is already used by a model with NPUW_WEIGHTS_BANK_NONCOHERENT="
                                  << (*m_noncoherent_policy ? "YES" : "NO") << ", but a model sharing it sets "
                                  << (noncoherent ? "YES" : "NO") << ". The bank's existing allocation policy ("
                                  << (*m_noncoherent_policy ? "YES" : "NO") << ") is kept.");
    }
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
    LOG_INFO("Serializing weights bank...");
    LOG_BLOCK();

    std::unique_lock guard(m_mutex);
    if (this->serialize_native_format(stream)) {
        LOG_INFO("Bank has been serialized using OV weight sharing.");
        return;
    }

    std::size_t bank_size = m_device_banks.size();
    stream & bank_size;

    for (const auto& elem : m_device_banks) {
        const auto& device = elem.first;
        const auto& device_bank = elem.second;
        // Views are written by serialize_views(), not as tensors
        std::set<int64_t> uids;
        for (const auto& t_pair : device_bank.storage) {
            if (!t_pair.second.view_of) {
                uids.insert(t_pair.first);
            }
        }
        auto storage_size = uids.size();
        const std::string wire_name = wire_bank_name(device);
        stream & wire_name & storage_size;
        // Write tensors sequentially according to sorted uids for better memory allocation and utilization
        for (const auto& uid : uids) {
            stream & uid;
            auto tensor = device_bank.storage.at(uid).tensor;
            transfer_tensor(stream, tensor);
        }
    }

    LOG_INFO("DONE.");
}

void Bank::deserialize(ov::npuw::orc::Stream& stream) {
    NPUW_ASSERT(stream.input() && "Bank::deserialize must use an input stream");
    LOG_INFO("Deserializing weights bank...");
    LOG_BLOCK();

    {
        std::unique_lock guard(m_mutex);
        if (m_context) {
            auto deserialized_uids_by_weight_ctx = this->consume_from(stream, *m_core);
            for (auto uid : deserialized_uids_by_weight_ctx) {
                NPUW_ASSERT(uid >= 0 && "Malformed blob: negative weights bank uid");
                NPUW_ASSERT(static_cast<uint64_t>(uid) < static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
                            "Malformed blob: weights bank uid exceeds max int value");
                for (const auto& bank : m_device_banks) {
                    NPUW_ASSERT(bank.second.storage.count(uid) == 0 && "Malformed blob: duplicate weights bank uid");
                }
                uid_count = std::max(uid_count, uid + 1);

                const auto context_ids = ids_mapper.get_ov_context_ids(uid);
                NPUW_ASSERT(context_ids.has_value() && "Bank::deserialize: Context IDs not found for UID");
                const auto source_id = context_ids->first;
                auto m_weight_registry_it = m_context->m_weight_registry.find(source_id);
                NPUW_ASSERT(m_weight_registry_it != m_context->m_weight_registry.end() &&
                            "Bank::deserialize: Source ID not found in weight registry");
                const auto& weight_meta_map = m_weight_registry_it->second;
                NPUW_ASSERT(weight_meta_map.size() == 1 &&
                            "Bank::deserialize: weight_meta_map must contain exactly one entry");
                auto weight_source = ov::weight_sharing::get_runtime_weight_source(*m_context, source_id);
                auto shared_source = weight_source.m_weights.lock();
                NPUW_ASSERT(shared_source &&
                            "Bank::deserialize: WeightSource must provide a valid shared source buffer");
                for (const auto& [constant_id, weight_meta] : weight_meta_map) {
                    NPUW_ASSERT(constant_id == 0 &&
                                "Bank::deserialize: constant id must be 0 for each weight transformation");
                    NPUW_ASSERT(weight_meta.m_offset == 0 &&
                                "Bank::deserialize: constant id must have m_offset 0 for each weight transformation");

                    // insert the restored data into the device bank for consistency
                    const std::string& device = weight_source.m_device;
                    auto constant_buffer = ov::weight_sharing::get_buffer(*m_context, shared_source, constant_id);
                    const auto& ov_transformed_constant = this->get_transformed_constant(device, uid);

                    auto& device_bank = m_device_banks[device];
                    auto iter_device = device_bank.storage.find(uid /* not constant_id! */);
                    NPUW_ASSERT(iter_device == device_bank.storage.end() &&
                                "Bank::deserialize: Tensor with this UID already exists in the device bank");
                    if (is_host_bank(device)) {
                        device_bank.storage[uid].tensor = tensor_factory(nullptr,
                                                                         weight_meta.m_type,
                                                                         ov_transformed_constant.get_shape(),
                                                                         constant_buffer);
                    } else {
                        device_bank.storage[uid].tensor = tensor_from_shared_buffer(shared_source);
                    }

                    device_bank.storage[uid].lt = LazyTensor();
                }
            }
            LOG_INFO("Bank uids: " << deserialized_uids_by_weight_ctx.size()
                                   << " has been deserialized using OV weight sharing.");
            return;
        }
    }

    // use legacy deserialization if no weight sharing context is available or applicable
    deserialize_without_weight_context_impl(stream);
}

void Bank::deserialize_without_weight_context_impl(ov::npuw::orc::Stream& stream) {
    std::size_t bank_size;
    stream & bank_size;

    for (std::size_t i = 0; i < bank_size; ++i) {
        std::string device;
        std::size_t storage_size;
        stream & device & storage_size;

        for (std::size_t j = 0; j < storage_size; ++j) {
            int64_t uid;
            stream & uid;
            read_and_add_tensor(stream, uid, device);
        }
    }

    LOG_INFO("Deserialized in the legacy way.");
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

    if (is_host_bank(device)) {
        // Just read deserialized tensor into the bank
        transfer_tensor(stream, device_bank.storage[uid].tensor);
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
}

std::string Bank::get_name() const {
    return m_bank_name;
}

void Bank::serialize_views(ov::npuw::orc::Stream& stream) {
    NPUW_ASSERT(stream.output() && "Bank::serialize_views must use an output stream");
    std::unique_lock guard(m_mutex);

    std::map<int64_t, std::pair<int64_t, ov::Shape>> views;
    for (const auto& bank : m_device_banks) {
        for (const auto& [uid, stored_tensor] : bank.second.storage) {
            if (stored_tensor.view_of) {
                NPUW_ASSERT(stored_tensor.is_evaluated() && "Weights bank view should be bound before serialization");
                views.emplace(uid, std::make_pair(*stored_tensor.view_of, stored_tensor.tensor.get_shape()));
            }
        }
    }
    std::size_t num_views = views.size();
    stream & num_views;
    for (auto& [uid, view] : views) {
        auto view_uid = uid;
        stream & view_uid & view.first & view.second;
    }
}

void Bank::deserialize_views(ov::npuw::orc::Stream& stream) {
    NPUW_ASSERT(stream.input() && "Bank::deserialize_views must use an input stream");
    std::unique_lock guard(m_mutex);

    std::size_t num_views = 0;
    stream & num_views;
    for (std::size_t i = 0; i < num_views; ++i) {
        int64_t uid = -1;
        int64_t source_uid = -1;
        ov::Shape shape;
        stream & uid & source_uid & shape;
        NPUW_ASSERT(uid >= 0 && uid < std::numeric_limits<int64_t>::max() &&
                    "Malformed blob: invalid weights bank uid");

        DeviceBank* source_bank = nullptr;
        for (auto& bank : m_device_banks) {
            NPUW_ASSERT(bank.second.storage.count(uid) == 0 && "Malformed blob: duplicate weights bank uid");
            if (bank.second.storage.count(source_uid) != 0) {
                source_bank = &bank.second;
            }
        }
        NPUW_ASSERT(source_bank && "Malformed blob: the source of a weights bank view is missing");
        const auto& source = source_bank->storage.at(source_uid);
        NPUW_ASSERT(source.is_evaluated() && !source.view_of && "Malformed blob: invalid weights bank view source");

        auto view = ::intel_npu::make_tensor_view(source.tensor, shape);
        auto& stored_tensor = source_bank->storage[uid];
        stored_tensor.tensor = std::move(view);
        stored_tensor.view_of = source_uid;
        uid_count = std::max(uid_count, uid + 1);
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
        var.serialize_views(stream);
    } else {
        var.deserialize(stream);
        var.deserialize_views(stream);
        LOG_INFO("DONE.");
    }
}

std::shared_ptr<Bank> BankManager::getBank(const std::string& bank_name,
                                           const std::shared_ptr<const ov::ICore>& core,
                                           const std::string& alloc_device,
                                           std::shared_ptr<ov::weight_sharing::Context> weight_shared_context) {
    std::unique_lock guard(m_mutex);

    auto iter = m_bank_map.find(bank_name);
    if (iter == m_bank_map.end() || iter->second.expired()) {
        auto bank = std::make_shared<Bank>(core, alloc_device, bank_name, weight_shared_context);
        m_bank_map[bank_name] = bank;
        return bank;
    }
    return iter->second.lock();
}

std::shared_ptr<Bank> ov::npuw::weights::bank(const std::string& bank_name,
                                              const std::shared_ptr<const ov::ICore>& core,
                                              const std::string& alloc_device,
                                              std::shared_ptr<ov::weight_sharing::Context> weight_shared_context) {
    if (bank_name.empty()) {
        // Don't share this bank in manager
        return std::make_shared<Bank>(core, alloc_device, bank_name, weight_shared_context);
    }

    auto& instance = BankManager::getInstance();
    return instance.getBank(bank_name, core, alloc_device, weight_shared_context);
}
