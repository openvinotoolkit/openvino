// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights_bank.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "logging.hpp"
#include "openvino/core/parallel.hpp"
#include "serialization.hpp"
#include "util.hpp"

using ov::npuw::weights::Bank;
using ov::npuw::weights::LazyTensor;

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
                                  const std::string& alloc_device);

private:
    // Data
    std::unordered_map<std::string, std::weak_ptr<Bank>> m_bank_map;
    std::mutex m_mutex;
};

Bank::Bank(const std::shared_ptr<const ov::ICore>& core, const std::string& alloc_device, const std::string& bank_name)
    : m_core(core),
      m_alloc_device(alloc_device),
      m_bank_name(bank_name) {
    if (m_bank_name.empty()) {
        auto unique_name = ov::npuw::util::generate_random_string();
        LOG_WARN("Got an empty name for weights bank! Using a uniquely generated instead: " << unique_name);
        m_bank_name = unique_name;
    }
}

int64_t Bank::registerLT(const LazyTensor& tensor, const std::string& device, std::size_t expert_count) {
    const std::string& device_for_alloc = m_alloc_device.empty() ? device : m_alloc_device;

    std::unique_lock guard(m_mutex);

    auto& device_bank = m_device_banks[device_for_alloc];

    auto iter_registered = device_bank.registered_tensors.find(tensor);
    if (iter_registered == device_bank.registered_tensors.end()) {
        NPUW_ASSERT(uid_count < std::numeric_limits<int64_t>::max() && "Weights bank uid space exhausted");
        auto uid = uid_count++;
        device_bank.registered_tensors[tensor] = uid;
        auto& stored = device_bank.storage[uid];
        stored.lt = tensor;
        stored.expert_count = expert_count;
        return uid;
    } else {
        auto& stored = device_bank.storage.at(iter_registered->second);
        if (expert_count != 0) {
            OPENVINO_ASSERT(stored.expert_count == 0 || stored.expert_count == expert_count,
                            "NPUW: incompatible expert counts for shared weights");
            stored.expert_count = expert_count;
        }
        // Already registered - can be safely detach the incoming tensor
        const_cast<LazyTensor&>(tensor).detach();
    }

    return iter_registered->second;
}

std::pair<std::string, Bank::DeviceBank*> Bank::find_device_bank(int64_t uid, const std::string& device) {
    const std::string& device_for_alloc = m_alloc_device.empty() ? device : m_alloc_device;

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
    return {iter_bank->first, &iter_bank->second};
}

ov::Tensor Bank::allocate_tensor(const ov::element::Type& type,
                                 const ov::Shape& shape,
                                 const std::string& device) const {
    if (device == "CPU") {
        return ov::Tensor(type, shape);
    }
    OPENVINO_ASSERT(m_core, "NPUW: cannot allocate weights on ", device, " without a core");
    auto remote_ctx = m_core->get_default_context(device)._ptr;
    OPENVINO_ASSERT(remote_ctx, "NPUW: failed to obtain a weights context for ", device);
    return ov::make_tensor(remote_ctx->create_host_tensor(type, shape));
}

std::vector<ov::Tensor> Bank::allocate_experts(const LazyTensor::Meta& meta,
                                               std::size_t expert_count,
                                               const std::string& device) const {
    OPENVINO_ASSERT(expert_count > 1 && !meta.shape.empty() && meta.shape[0] == expert_count,
                    "NPUW: invalid expert weight shape or expert count");
    OPENVINO_ASSERT(meta.type == ov::element::i4 || meta.type == ov::element::u4 || meta.type == ov::element::nf4,
                    "NPUW: split expert weights require a packed 4-bit tensor");
    auto expert_shape = meta.shape;
    expert_shape[0] = 1;
    OPENVINO_ASSERT(ov::shape_size(expert_shape) % 2 == 0,
                    "NPUW: packed expert weights must have byte-aligned boundaries");
    LOG_INFO("Allocating " << expert_count << " independent expert weights on " << device << ", grouped shape "
                           << meta.shape);
    std::shared_ptr<ov::IRemoteContext> remote_ctx;
    if (device != "CPU") {
        OPENVINO_ASSERT(m_core, "NPUW: cannot allocate weights on ", device, " without a core");
        remote_ctx = m_core->get_default_context(device)._ptr;
        OPENVINO_ASSERT(remote_ctx, "NPUW: failed to obtain a weights context for ", device);
    }
    std::vector<ov::Tensor> result;
    result.reserve(expert_count);
    for (std::size_t i = 0; i < expert_count; ++i) {
        if (remote_ctx) {
            result.push_back(ov::make_tensor(remote_ctx->create_host_tensor(meta.type, expert_shape)));
        } else {
            result.emplace_back(meta.type, expert_shape);
        }
    }
    return result;
}

void Bank::copy_to_experts(const ov::Tensor& source, std::vector<ov::Tensor>& experts) {
    OPENVINO_ASSERT(source && source.is_continuous() && !experts.empty(),
                    "NPUW: invalid source for split expert weights");
    const auto expert_bytes = experts.front().get_byte_size();
    OPENVINO_ASSERT(source.get_byte_size() > 0 && source.get_byte_size() % experts.size() == 0 &&
                        expert_bytes == source.get_byte_size() / experts.size(),
                    "NPUW: split expert weight sizes do not match the source");
    const auto* data = static_cast<const uint8_t*>(source.data());
    for (std::size_t i = 0; i < experts.size(); ++i) {
        OPENVINO_ASSERT(
            experts[i].get_byte_size() == expert_bytes && experts[i].get_element_type() == source.get_element_type(),
            "NPUW: inconsistent split expert weight tensors");
        ov::Tensor slice(source.get_element_type(),
                         experts[i].get_shape(),
                         const_cast<uint8_t*>(data + i * expert_bytes));
        slice.copy_to(experts[i]);
    }
}

void Bank::split_stored_tensor(StoredTensor& stored, std::size_t expert_count, const std::string& device) {
    OPENVINO_ASSERT(stored.expert_count == 0 || stored.expert_count == expert_count,
                    "NPUW: incompatible expert counts for shared weights");
    if (!stored.experts.empty()) {
        OPENVINO_ASSERT(stored.experts.size() == expert_count, "NPUW: invalid split expert weight count");
        return;
    }
    OPENVINO_ASSERT(stored.tensor, "NPUW: tensor must be allocated before splitting");
    LazyTensor::Meta meta{stored.tensor.get_shape(), stored.tensor.get_element_type()};
    auto experts = allocate_experts(meta, expert_count, device);
    copy_to_experts(stored.tensor, experts);
    stored.meta = std::move(meta);
    stored.experts = std::move(experts);
    stored.expert_count = expert_count;
    stored.tensor = ov::Tensor();
}

LazyTensor::Meta Bank::get_meta(int64_t uid, const std::string& device) {
    std::unique_lock guard(m_mutex);
    auto* bank = find_device_bank(uid, device).second;
    auto& stored = bank->storage.at(uid);
    if (stored.tensor) {
        return {stored.tensor.get_shape(), stored.tensor.get_element_type()};
    }
    if (!stored.experts.empty()) {
        return stored.meta;
    }
    OPENVINO_ASSERT(stored.lt, "NPUW: weights metadata is unavailable");
    return stored.lt.eval_meta();
}

std::vector<ov::Tensor> Bank::get_experts(int64_t uid, const std::string& device, std::size_t expert_count) {
    std::unique_lock guard(m_mutex);
    auto [bank_device, bank] = find_device_bank(uid, device);
    auto& stored = bank->storage.at(uid);
    split_stored_tensor(stored, expert_count, bank_device);
    return stored.experts;
}

ov::Tensor Bank::get(int64_t uid, const std::string& device) {
    std::unique_lock guard(m_mutex);
    auto [bank_device, bank] = find_device_bank(uid, device);
    auto& stored = bank->storage.at(uid);
    if (!stored.tensor && !stored.experts.empty()) {
        LOG_WARN("Grouped access to split expert weights " << uid << " requires an additional allocation on "
                                                           << bank_device);
        auto tensor = allocate_tensor(stored.meta.type, stored.meta.shape, bank_device);
        auto* data = static_cast<uint8_t*>(tensor.data());
        std::size_t offset = 0;
        for (const auto& expert : stored.experts) {
            OPENVINO_ASSERT(
                offset <= tensor.get_byte_size() && expert.get_byte_size() <= tensor.get_byte_size() - offset,
                "NPUW: split expert weights exceed grouped tensor size");
            std::memcpy(data + offset, expert.data(), expert.get_byte_size());
            offset += expert.get_byte_size();
        }
        OPENVINO_ASSERT(offset == tensor.get_byte_size(), "NPUW: split expert weight sizes do not match");
        stored.tensor = std::move(tensor);
    }
    OPENVINO_ASSERT(stored.tensor, "NPUW: tensor should be registered and allocated first");
    return stored.tensor;
}

struct TensorToAllocate {
    LazyTensor::Meta meta;
    ov::Tensor allocated_tensor;
    std::vector<ov::Tensor> allocated_experts;
    int64_t uid;
};

void Bank::evaluate_and_allocate() {
    std::unique_lock guard(m_mutex);

    for (auto&& bank : m_device_banks) {
        const auto& device_for_alloc = bank.first;
        auto& device_bank = bank.second;

        std::vector<LazyTensor> to_process;
        to_process.reserve(device_bank.storage.size());
        for (const auto& el : device_bank.storage) {
            // Add non-allocated tensors for furter evaluation and allocation
            if (!el.second.tensor && el.second.experts.empty()) {
                to_process.push_back(el.second.lt);
            }
        }

        if (device_for_alloc == "CPU") {
            evaluate_cpu(device_bank, to_process);
        } else {
            evaluate_and_allocate_on_device(device_bank, to_process, device_for_alloc);
        }
    }  // for (m_device_banks)
}

void Bank::evaluate_cpu(Bank::DeviceBank& device_bank, const std::vector<LazyTensor>& to_process) {
    // Note: not locking here. This is a private function, so Bank should handle the locks around it
    // as we lock in evaluate_and_allocate() now.
    ov::parallel_for(to_process.size(), [&](std::size_t idx) {
        const auto& lt = to_process[idx];
        auto iter_device_registered = device_bank.registered_tensors.find(lt);
        NPUW_ASSERT(iter_device_registered != device_bank.registered_tensors.end() &&
                    "Tensor should be registered first!");
        auto uid = iter_device_registered->second;
        auto t = lt.eval();
        auto& stored = device_bank.storage.at(uid);
        if (stored.expert_count != 0) {
            LazyTensor::Meta meta{t.get_shape(), t.get_element_type()};
            auto experts = allocate_experts(meta, stored.expert_count, "CPU");
            copy_to_experts(t, experts);
            stored.meta = std::move(meta);
            stored.experts = std::move(experts);
        } else {
            stored.tensor = ov::Tensor(t.get_element_type(), t.get_shape());
            // Get ownership of the weights, might be a mmaped object during import
            t.copy_to(stored.tensor);
        }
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
        uids_to_allocated.push_back({lt.eval_meta(), ov::Tensor(), {}, uid});
    }
    // Sort by UIDs, lowest first
    std::sort(uids_to_allocated.begin(),
              uids_to_allocated.end(),
              [](const TensorToAllocate& a, const TensorToAllocate& b) {
                  return a.uid < b.uid;
              });

    // Allocate memory sequentially - in order of UID
    auto remote_ctx = m_core->get_default_context(device)._ptr;
    for (auto&& allocated : uids_to_allocated) {
        const auto count = device_bank.storage.at(allocated.uid).expert_count;
        if (count != 0) {
            allocated.allocated_experts = allocate_experts(allocated.meta, count, device);
        } else {
            ov::SoPtr<ov::ITensor> remote_tensor =
                remote_ctx->create_host_tensor(allocated.meta.type, allocated.meta.shape);
            allocated.allocated_tensor = ov::make_tensor(remote_tensor);
        }
    }

    // Evaluate and copy into the device memory
    ov::parallel_for(uids_to_allocated.size(), [&](std::size_t idx) {
        auto& allocated = uids_to_allocated[idx];
        auto& stored_tensor = device_bank.storage.at(allocated.uid);

        auto transformed = stored_tensor.lt.eval();
        if (!allocated.allocated_experts.empty()) {
            OPENVINO_ASSERT(transformed.get_shape() == allocated.meta.shape &&
                                transformed.get_element_type() == allocated.meta.type,
                            "NPUW: evaluated expert weights do not match their metadata");
            copy_to_experts(transformed, allocated.allocated_experts);
            stored_tensor.meta = std::move(allocated.meta);
            stored_tensor.experts = std::move(allocated.allocated_experts);
        } else {
            transformed.copy_to(allocated.allocated_tensor);
            stored_tensor.tensor = std::move(allocated.allocated_tensor);
        }

        // Detach the evaluated LazyTensor from its memory here - when it is 100%
        // not needed anymore (transformations, if any, and copies are done)
        // Note: this is the non-CPU path!
        const_cast<LazyTensor&>(stored_tensor.lt).detach();
    });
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
    LOG_INFO("Serializing weights bank...");
    LOG_BLOCK();

    std::unique_lock guard(m_mutex);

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

        for (const auto& uid : uids) {
            stream & uid;
            const auto& stored = device_bank.storage.at(uid);
            if (stored.tensor || stored.experts.empty()) {
                auto tensor = stored.tensor;
                transfer_tensor(stream, tensor);
            } else {
                bool initialized = true;
                auto type = stored.meta.type.to_string();
                auto shape = stored.meta.shape;
                std::size_t bytes = 0;
                for (const auto& expert : stored.experts) {
                    bytes += expert.get_byte_size();
                }
                stream & initialized & type & shape & bytes;
                for (auto expert : stored.experts) {
                    stream.bytes(expert.data(), expert.get_byte_size());
                }
            }
        }
    }

    LOG_INFO("DONE.");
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

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::weights::Bank& var) {
    if (stream.output()) {
        var.serialize(stream);
    } else {
        LOG_INFO("Deserializing weights bank...");
        LOG_BLOCK();

        std::size_t bank_size = 0;
        stream & bank_size;

        for (std::size_t i = 0; i < bank_size; ++i) {
            std::string device;
            stream & device;
            std::size_t storage_size = 0;
            stream & storage_size;
            for (std::size_t j = 0; j < storage_size; ++j) {
                int64_t uid = -1;
                stream & uid;
                var.read_and_add_tensor(stream, uid, device);
            }
        }

        LOG_INFO("DONE.");
    }
}

std::shared_ptr<Bank> BankManager::getBank(const std::string& bank_name,
                                           const std::shared_ptr<const ov::ICore>& core,
                                           const std::string& alloc_device) {
    std::unique_lock guard(m_mutex);

    auto iter = m_bank_map.find(bank_name);
    if (iter == m_bank_map.end() || iter->second.expired()) {
        auto bank = std::make_shared<Bank>(core, alloc_device, bank_name);
        m_bank_map[bank_name] = bank;
        return bank;
    }
    return iter->second.lock();
}

std::shared_ptr<Bank> ov::npuw::weights::bank(const std::string& bank_name,
                                              const std::shared_ptr<const ov::ICore>& core,
                                              const std::string& alloc_device) {
    if (bank_name.empty()) {
        // Don't share this bank in manager
        return std::make_shared<Bank>(core, alloc_device, bank_name);
    }

    auto& instance = BankManager::getInstance();
    return instance.getBank(bank_name, core, alloc_device);
}
