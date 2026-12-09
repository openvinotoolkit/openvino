// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "cache_controller.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/icore.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"

namespace ov::mp::tests {
namespace {

using ::testing::HasSubstr;

size_t bytes_of(const ov::element::Type& type, const ov::Shape& shape) {
    return (ov::shape_size(shape) * type.bitwidth() + 7) / 8;
}

ov::Strides row_major_strides(const ov::element::Type& type, const ov::Shape& shape) {
    ov::Strides strides(shape.size(), 0);
    if (shape.empty())
        return strides;
    size_t stride = type.size();
    for (size_t d = shape.size(); d-- > 0;) {
        strides[d] = stride;
        stride *= shape[d];
    }
    return strides;
}

struct DeviceMemState {
    uint64_t total = 0;
    uint64_t used = 0;
    uint64_t max_allocation = 0;
    bool fail_next_create = false;
    size_t fail_create_after = std::numeric_limits<size_t>::max();
    size_t create_calls = 0;
};

class FakeRemoteTensor : public ov::IRemoteTensor {
public:
    FakeRemoteTensor(std::string device,
                     ov::element::Type type,
                     ov::Shape shape,
                     std::shared_ptr<DeviceMemState> mem)
        : m_device(std::move(device)),
          m_type(type),
          m_shape(std::move(shape)),
          m_strides(row_major_strides(type, m_shape)),
          m_bytes(bytes_of(type, m_shape), 0xAB),
          m_mem(std::move(mem)) {
        if (m_mem)
            m_mem->used += m_bytes.size();
    }

    ~FakeRemoteTensor() override {
        if (m_mem) {
            OPENVINO_ASSERT(m_mem->used >= m_bytes.size());
            m_mem->used -= m_bytes.size();
        }
    }

    void set_shape(ov::Shape shape) override {
        const size_t old_size = m_bytes.size();
        m_shape = std::move(shape);
        m_strides = row_major_strides(m_type, m_shape);
        m_bytes.resize(bytes_of(m_type, m_shape), 0xAB);
        if (m_mem)
            m_mem->used = m_mem->used - old_size + m_bytes.size();
    }

    const ov::element::Type& get_element_type() const override {
        return m_type;
    }

    const ov::Shape& get_shape() const override {
        return m_shape;
    }

    const ov::Strides& get_strides() const override {
        return m_strides;
    }

    const ov::AnyMap& get_properties() const override {
        return m_props;
    }

    const std::string& get_device_name() const override {
        return m_device;
    }

    void copy_to(const std::shared_ptr<ov::ITensor>& dst,
                 size_t src_offset,
                 size_t dst_offset,
                 const ov::Shape& roi_shape) const override {
        const size_t copy_bytes = roi_shape.empty() ? m_bytes.size() : bytes_of(m_type, roi_shape);
        OPENVINO_ASSERT(src_offset + copy_bytes <= m_bytes.size(), "FakeRemoteTensor::copy_to src out of bounds");
        if (auto remote_dst = std::dynamic_pointer_cast<FakeRemoteTensor>(dst)) {
            OPENVINO_ASSERT(dst_offset + copy_bytes <= remote_dst->m_bytes.size(),
                            "FakeRemoteTensor::copy_to dst out of bounds");
            std::memmove(remote_dst->m_bytes.data() + dst_offset, m_bytes.data() + src_offset, copy_bytes);
            return;
        }
        OPENVINO_ASSERT(dst_offset + copy_bytes <= dst->get_byte_size(), "FakeRemoteTensor::copy_to host out of bounds");
        std::memcpy(static_cast<uint8_t*>(dst->data()) + dst_offset, m_bytes.data() + src_offset, copy_bytes);
    }

    void copy_from(const std::shared_ptr<const ov::ITensor>& src,
                   size_t src_offset,
                   size_t dst_offset,
                   const ov::Shape& roi_shape) override {
        const size_t copy_bytes = roi_shape.empty() ? m_bytes.size() : bytes_of(m_type, roi_shape);
        OPENVINO_ASSERT(dst_offset + copy_bytes <= m_bytes.size(), "FakeRemoteTensor::copy_from dst out of bounds");
        if (auto remote_src = std::dynamic_pointer_cast<const FakeRemoteTensor>(src)) {
            OPENVINO_ASSERT(src_offset + copy_bytes <= remote_src->m_bytes.size(),
                            "FakeRemoteTensor::copy_from src out of bounds");
            std::memmove(m_bytes.data() + dst_offset, remote_src->m_bytes.data() + src_offset, copy_bytes);
            return;
        }
        OPENVINO_ASSERT(src_offset + copy_bytes <= src->get_byte_size(),
                        "FakeRemoteTensor::copy_from host out of bounds");
        std::memcpy(m_bytes.data() + dst_offset,
                    static_cast<const uint8_t*>(src->data()) + src_offset,
                    copy_bytes);
    }

    std::vector<uint8_t>& raw() {
        return m_bytes;
    }

    const std::vector<uint8_t>& raw() const {
        return m_bytes;
    }

    void fill_block(size_t block, uint8_t value) {
        const size_t block_bytes = m_strides.front();
        std::memset(m_bytes.data() + block * block_bytes, value, block_bytes);
    }

    bool block_equals(size_t block, uint8_t value) const {
        const size_t block_bytes = m_strides.front();
        for (size_t i = 0; i < block_bytes; ++i) {
            if (m_bytes[block * block_bytes + i] != value)
                return false;
        }
        return true;
    }

private:
    std::string m_device;
    ov::element::Type m_type;
    ov::Shape m_shape;
    ov::Strides m_strides;
    ov::AnyMap m_props;
    std::vector<uint8_t> m_bytes;
    std::shared_ptr<DeviceMemState> m_mem;
};

class FakeRemoteContext : public ov::IRemoteContext {
public:
    FakeRemoteContext(std::string device, std::shared_ptr<DeviceMemState> mem)
        : m_device(std::move(device)),
          m_mem(std::move(mem)) {}

    const std::string& get_device_name() const override {
        return m_device;
    }

    const ov::AnyMap& get_property() const override {
        return m_props;
    }

    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type,
                                               const ov::Shape& shape,
                                               const ov::AnyMap&) override {
        const size_t call = m_mem->create_calls++;
        if (m_mem->fail_next_create) {
            m_mem->fail_next_create = false;
            OPENVINO_THROW("FakeRemoteContext: injected allocation failure on ", m_device);
        }
        if (call >= m_mem->fail_create_after) {
            OPENVINO_THROW("FakeRemoteContext: injected allocation failure after limit on ", m_device);
        }
        const size_t req_bytes = bytes_of(type, shape);
        if (m_mem->max_allocation > 0 && req_bytes > m_mem->max_allocation) {
            OPENVINO_THROW("FakeRemoteContext: allocation ", req_bytes, " exceeds max_allocation ",
                           m_mem->max_allocation);
        }
        if (m_mem->total > 0 && m_mem->used + req_bytes > m_mem->total) {
            OPENVINO_THROW("FakeRemoteContext: OOM on ", m_device);
        }
        return {std::make_shared<FakeRemoteTensor>(m_device, type, shape, m_mem), nullptr};
    }

private:
    std::string m_device;
    ov::AnyMap m_props;
    std::shared_ptr<DeviceMemState> m_mem;
};

class FakePlugin : public ov::IPlugin {
public:
    FakePlugin() = default;

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
};

class FakeCompiledModel : public ov::ICompiledModel {
public:
    FakeCompiledModel(const std::shared_ptr<const ov::Model>& model,
                      const std::shared_ptr<const ov::IPlugin>& plugin,
                      ov::SoPtr<ov::IRemoteContext> context,
                      std::vector<ov::CacheGroupInfo> groups)
        : ov::ICompiledModel(model, plugin, std::move(context)),
          m_groups(std::move(groups)) {}

    void export_model(std::ostream&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    void set_property(const ov::AnyMap&) override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    ov::Any get_property(const std::string& name) const override {
        if (name == ov::mp::internal::cache_groups.name()) {
            return m_groups;
        }
        OPENVINO_THROW("FakeCompiledModel: unknown property ", name);
    }

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

private:
    std::vector<ov::CacheGroupInfo> m_groups;
};

class FakeAsyncInferRequest : public ov::IAsyncInferRequest {
public:
    FakeAsyncInferRequest() : ov::IAsyncInferRequest(nullptr, nullptr, nullptr) {}

    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override {
        const auto name = port.get_any_name();
        if (fail_on_port == name) {
            fail_on_port.clear();
            OPENVINO_THROW("FakeAsyncInferRequest: injected set_tensor failure on ", name);
        }
        bound[name] = tensor;
        set_counts[name] += 1;
    }

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override {
        return bound.at(port.get_any_name());
    }

    std::shared_ptr<FakeRemoteTensor> bound_remote(const std::string& name) const {
        const auto it = bound.find(name);
        if (it == bound.end())
            return nullptr;
        return std::dynamic_pointer_cast<FakeRemoteTensor>(it->second._ptr);
    }

    std::map<std::string, ov::SoPtr<ov::ITensor>> bound;
    std::map<std::string, size_t> set_counts;
    std::string fail_on_port;
};

class FakeCore : public ov::ICore {
public:
    void set_device_memory(const std::string& device, std::shared_ptr<DeviceMemState> mem) {
        m_devices[device] = std::move(mem);
    }

    ov::Any get_property(const std::string& device, const std::string& name, const ov::AnyMap&) const override {
        if (name == ov::mp::internal::device_memory.name()) {
            const auto& m = *m_devices.at(device);
            return ov::mp::internal::DeviceMemory{m.total, m.used, m.max_allocation};
        }
        OPENVINO_THROW("FakeCore: unsupported property ", name);
    }

    ov::AnyMap get_supported_property(const std::string&, const ov::AnyMap&, const bool) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::AnyMap create_compile_config(const std::string&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const std::string&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::vector<std::string> get_available_devices() const override {
        return {};
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&,
                                    const std::string&,
                                    const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> import_model(std::istream&, const std::string&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> import_model(const ov::Tensor&, const std::string&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                const std::string&,
                                                const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                const ov::SoPtr<ov::IRemoteContext>&,
                                                const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> compile_model(const std::filesystem::path&,
                                                const std::string&,
                                                const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> compile_model(const std::string&,
                                                const ov::Tensor&,
                                                const std::string&,
                                                const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::Model> read_model(const std::string&, const ov::Tensor&, bool) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::Model> read_model(const std::filesystem::path&,
                                          const std::filesystem::path&,
                                          const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    std::shared_ptr<ov::Model> read_model(const std::shared_ptr<ov::AlignedBuffer>&,
                                          const std::shared_ptr<ov::AlignedBuffer>&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const std::string&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> import_model(std::istream&,
                                               const ov::SoPtr<ov::IRemoteContext>&,
                                               const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    ov::SoPtr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                               const ov::SoPtr<ov::IRemoteContext>&,
                                               const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
    bool device_supports_model_caching(const std::string&) const override {
        return false;
    }
    void set_property(const std::string&, const ov::AnyMap&) override {}

private:
    std::map<std::string, std::shared_ptr<DeviceMemState>> m_devices;
};

/// Builds a dummy ov::Model whose Parameter ports match every tensor in `groups` (plus one extra "input").
std::shared_ptr<ov::Model> make_rank_model_for_groups(const std::vector<ov::CacheGroupInfo>& groups) {
    ov::ParameterVector params;
    ov::OutputVector results;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    x->set_friendly_name("input");
    x->output(0).set_names({"input"});
    params.push_back(x);
    results.push_back(std::make_shared<ov::op::v0::Relu>(x));

    for (const auto& group : groups) {
        for (const auto& t : group.tensors) {
            auto p = std::make_shared<ov::op::v0::Parameter>(
                t.element_type.is_static() ? t.element_type : ov::element::f16,
                t.shape);
            p->set_friendly_name(t.name);
            p->output(0).set_names({t.name});
            params.push_back(p);
        }
    }
    return std::make_shared<ov::Model>(results, params, "MockRankModel");
}

ov::CacheGroupInfo make_kv_group(size_t rank_kv_heads,
                                 size_t head_dim = 16,
                                 size_t block_size = 16,
                                 ov::element::Type et = ov::element::f16,
                                 size_t layer = 0) {
    ov::CacheGroupInfo group;
    group.kind = ov::CacheKind::KEY_VALUE;
    group.block_size = block_size;
    const ov::PartialShape pshape{ov::Dimension::dynamic(),
                                  static_cast<int64_t>(rank_kv_heads),
                                  static_cast<int64_t>(block_size),
                                  static_cast<int64_t>(head_dim)};
    const size_t one_tensor_bytes = (rank_kv_heads * block_size * head_dim * et.bitwidth() + 7) / 8;
    group.tensors.push_back({"key_cache." + std::to_string(layer), layer, et, pshape});
    group.tensors.push_back({"value_cache." + std::to_string(layer), layer, et, pshape});
    group.block_size_in_bytes = 2 * one_tensor_bytes;
    return group;
}

ov::CacheGroupInfo make_la_group(size_t conv_hidden = 64,
                                 size_t conv_window = 4,
                                 size_t gdn_heads = 4,
                                 size_t gdn_v_dim = 16,
                                 size_t gdn_k_dim = 16,
                                 ov::element::Type conv_et = ov::element::f16,
                                 ov::element::Type gdn_et = ov::element::f16,
                                 size_t layer = 1) {
    ov::CacheGroupInfo group;
    group.kind = ov::CacheKind::LINEAR_ATTENTION_STATE;
    group.block_size = 1;
    const ov::PartialShape conv_shape{ov::Dimension::dynamic(),
                                      static_cast<int64_t>(conv_hidden),
                                      static_cast<int64_t>(conv_window)};
    const ov::PartialShape gdn_shape{ov::Dimension::dynamic(),
                                     static_cast<int64_t>(gdn_heads),
                                     static_cast<int64_t>(gdn_v_dim),
                                     static_cast<int64_t>(gdn_k_dim)};
    group.tensors.push_back({"conv_state_table." + std::to_string(layer), layer, conv_et, conv_shape});
    group.tensors.push_back({"gated_delta_state_table." + std::to_string(layer), layer, gdn_et, gdn_shape});
    const size_t conv_bytes = (conv_hidden * conv_window * conv_et.bitwidth() + 7) / 8;
    const size_t gdn_bytes = (gdn_heads * gdn_v_dim * gdn_k_dim * gdn_et.bitwidth() + 7) / 8;
    group.block_size_in_bytes = conv_bytes + gdn_bytes;
    return group;
}

struct MockRig {
    std::shared_ptr<FakeCore> core = std::make_shared<FakeCore>();
    std::shared_ptr<FakePlugin> plugin = std::make_shared<FakePlugin>();
    std::vector<std::string> devices;
    std::vector<std::shared_ptr<DeviceMemState>> mems;
    std::vector<ov::SoPtr<ov::ICompiledModel>> compiled;

    static MockRig build(const std::vector<std::vector<ov::CacheGroupInfo>>& per_rank_groups,
                         uint64_t total_mem = 1ULL << 30,
                         uint64_t used_mem = 100ULL << 20,
                         uint64_t max_alloc = 512ULL << 20) {
        MockRig rig;
        for (size_t r = 0; r < per_rank_groups.size(); ++r) {
            const std::string dev = "GPU." + std::to_string(r);
            auto mem = std::make_shared<DeviceMemState>(DeviceMemState{total_mem, used_mem, max_alloc});
            rig.core->set_device_memory(dev, mem);
            rig.devices.push_back(dev);
            rig.mems.push_back(mem);
            ov::SoPtr<ov::IRemoteContext> ctx{std::make_shared<FakeRemoteContext>(dev, mem), nullptr};
            auto model = make_rank_model_for_groups(per_rank_groups[r]);
            rig.compiled.push_back(
                {std::make_shared<FakeCompiledModel>(model, rig.plugin, std::move(ctx), per_rank_groups[r]), nullptr});
        }
        return rig;
    }

    std::vector<std::shared_ptr<FakeAsyncInferRequest>> make_fake_requests() const {
        std::vector<std::shared_ptr<FakeAsyncInferRequest>> reqs;
        reqs.reserve(devices.size());
        for (size_t r = 0; r < devices.size(); ++r)
            reqs.push_back(std::make_shared<FakeAsyncInferRequest>());
        return reqs;
    }

    static std::vector<ov::SoPtr<ov::IAsyncInferRequest>> as_so_ptrs(
        const std::vector<std::shared_ptr<FakeAsyncInferRequest>>& reqs) {
        std::vector<ov::SoPtr<ov::IAsyncInferRequest>> out;
        out.reserve(reqs.size());
        for (const auto& r : reqs)
            out.push_back({r, nullptr});
        return out;
    }
};

TEST(CacheControllerTest, ReturnsNullWhenNoRankReportsCacheGroups) {
    auto rig = MockRig::build({{}, {}});
    auto controller = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/1);
    EXPECT_EQ(controller, nullptr);
}

TEST(CacheControllerTest, SingleKeyValueGroupReportsModelLevelMetadata) {
    // 4 ranks, 2 KV heads/rank, kv_replicas = 1 => 8 model KV heads.
    {
        auto kv = make_kv_group(/*rank_kv_heads=*/2, /*head_dim=*/16, /*block_size=*/16, ov::element::f16);
        auto rig = MockRig::build({{kv}, {kv}, {kv}, {kv}});
        auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/1);
        ASSERT_NE(ctrl, nullptr);

        const auto groups = ctrl->get_groups();
        ASSERT_EQ(groups.size(), 1u);
        EXPECT_EQ(groups[0].kind, ov::CacheKind::KEY_VALUE);
        EXPECT_EQ(groups[0].block_size, 16u);
        // 2 tensors * (8 heads * 16 tokens * 16 dim * 2 bytes) = 65536 bytes.
        EXPECT_EQ(groups[0].block_size_in_bytes, 2u * 8u * 16u * 16u * 2u);
        ASSERT_EQ(groups[0].tensors.size(), 2u);
        EXPECT_EQ(groups[0].tensors[0].name, "key_cache.0");
        EXPECT_EQ(groups[0].tensors[0].shape, (ov::PartialShape{ov::Dimension::dynamic(), 8, 16, 16}));
        EXPECT_EQ(groups[0].tensors[1].name, "value_cache.0");
        EXPECT_EQ(groups[0].tensors[1].shape, (ov::PartialShape{ov::Dimension::dynamic(), 8, 16, 16}));
        EXPECT_EQ(ctrl->ports().size(), 2u);
    }

    // 4 ranks, 1 KV head/rank, kv_replicas = 2 => 2 model KV heads (like Qwen3.5-122B on 4x B70).
    {
        auto kv = make_kv_group(/*rank_kv_heads=*/1, /*head_dim=*/16, /*block_size=*/16, ov::element::i8);
        auto rig = MockRig::build({{kv}, {kv}, {kv}, {kv}});
        auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/2);
        ASSERT_NE(ctrl, nullptr);

        const auto groups = ctrl->get_groups();
        ASSERT_EQ(groups.size(), 1u);
        EXPECT_EQ(groups[0].kind, ov::CacheKind::KEY_VALUE);
        EXPECT_EQ(groups[0].tensors[0].shape, (ov::PartialShape{ov::Dimension::dynamic(), 2, 16, 16}));
        EXPECT_EQ(groups[0].block_size_in_bytes, 2u * 2u * 16u * 16u * 1u);
    }
}

TEST(CacheControllerTest, SingleKeyValueGroupAvailableMemoryMatchesPR38520Formula) {
    // 4 ranks, 1 KV head/rank, head_dim=16, block_size=16, f16:
    // rank_kv_bytes = 2 * (1 * 16 * 16 * 2) = 1024; max_tensor_block_bytes = 512.
    auto kv = make_kv_group(/*rank_kv_heads=*/1, /*head_dim=*/16, /*block_size=*/16, ov::element::f16);

    // Case 1: kv_replicas = 1 => model_kv_bytes = 4096 (4x rank_kv_bytes).
    {
        auto rig = MockRig::build({{kv}, {kv}, {kv}, {kv}}, /*total=*/100000, /*used=*/10000, /*max_alloc=*/100000);
        // Make rank 2 tighter: total=100000, used=20000 => used_1_1=22000, free=78000 => 78000/1024 = 76 blocks.
        rig.mems[2]->used = 20000;
        auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/1);
        const size_t expected_blocks = 78000 / 1024;
        EXPECT_EQ(ctrl->get_available_memory(), expected_blocks * 4096u);

        // Allocate 10 blocks: each rank's used grows by 10 * 1024 = 10240.
        auto reqs = rig.make_fake_requests();
        ctrl->register_request(MockRig::as_so_ptrs(reqs));
        const size_t before = ctrl->get_available_memory();
        ctrl->allocate(0, 10, false);
        const size_t after = ctrl->get_available_memory();
        EXPECT_LE(after + 10u * 4096u, before);
        ctrl->deallocate(0);
        EXPECT_EQ(ctrl->get_available_memory(), before);

        // Tight max_allocation cap: max_alloc = 512 * 5 + 100 => 5 blocks.
        rig.mems[1]->max_allocation = 512 * 5 + 100;
        EXPECT_EQ(ctrl->get_available_memory(), 5u * 4096u);

        // Underflow clamp: used * 1.1 >= total => 0.
        rig.mems[0]->used = 95000;
        EXPECT_EQ(ctrl->get_available_memory(), 0u);
    }

    // Case 2: kv_replicas = 2 => model_kv_bytes = 2048 (2x rank_kv_bytes).
    {
        auto rig = MockRig::build({{kv}, {kv}, {kv}, {kv}}, /*total=*/100000, /*used=*/10000, /*max_alloc=*/100000);
        rig.mems[3]->used = 20000;  // free = 78000 => 76 blocks
        auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/2);
        EXPECT_EQ(ctrl->get_available_memory(), (78000u / 1024u) * 2048u);
    }
}

TEST(CacheControllerTest, PureLinearAttentionGroupReplicatesStorageAndOperations) {
    // 2 ranks, 1 LINEAR_ATTENTION_STATE group with 3D conv (f16) + 4D gdn (f32).
    auto la = make_la_group(/*conv_hidden=*/8,
                            /*conv_window=*/4,
                            /*gdn_heads=*/2,
                            /*gdn_v_dim=*/4,
                            /*gdn_k_dim=*/4,
                            ov::element::f16,
                            ov::element::f32,
                            /*layer=*/0);
    // conv block = 8*4*2 = 64 B, gdn block = 2*4*4*4 = 128 B => group block = 192 B.
    auto rig = MockRig::build({{la}, {la}}, /*total=*/100000, /*used=*/10000, /*max_alloc=*/100000);
    rig.mems[1]->used = 20000;  // rank 1 free = 100000 - 22000 = 78000.

    auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/1);
    ASSERT_NE(ctrl, nullptr);

    const auto groups = ctrl->get_groups();
    ASSERT_EQ(groups.size(), 1u);
    EXPECT_EQ(groups[0].kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
    EXPECT_EQ(groups[0].block_size, 1u);
    EXPECT_EQ(groups[0].block_size_in_bytes, 192u);
    ASSERT_EQ(groups[0].tensors.size(), 2u);
    EXPECT_EQ(groups[0].tensors[0].shape, (ov::PartialShape{ov::Dimension::dynamic(), 8, 4}));
    EXPECT_EQ(groups[0].tensors[1].shape, (ov::PartialShape{ov::Dimension::dynamic(), 2, 4, 4}));

    // ADR 0003: pure LINEAR_ATTENTION_STATE returns min_r(free_r) = 78000 (not scaled by world_size).
    EXPECT_EQ(ctrl->get_available_memory(), 78000u);

    auto reqs = rig.make_fake_requests();
    ctrl->register_request(MockRig::as_so_ptrs(reqs));

    // Allocate 4 blocks with zero_initialize = true.
    ctrl->allocate(0, 4, /*zero_initialize=*/true);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 4u);
    for (size_t r = 0; r < 2; ++r) {
        auto conv = reqs[r]->bound_remote("conv_state_table.0");
        auto gdn = reqs[r]->bound_remote("gated_delta_state_table.0");
        ASSERT_NE(conv, nullptr);
        ASSERT_NE(gdn, nullptr);
        EXPECT_EQ(conv->get_shape(), (ov::Shape{4, 8, 4}));
        EXPECT_EQ(gdn->get_shape(), (ov::Shape{4, 2, 4, 4}));
        for (size_t b = 0; b < 4; ++b) {
            EXPECT_TRUE(conv->block_equals(b, 0x00));
            EXPECT_TRUE(gdn->block_equals(b, 0x00));
        }
        // Paint distinct patterns in block 0 and block 1 on each rank.
        conv->fill_block(0, static_cast<uint8_t>(0x10 + r));
        gdn->fill_block(0, static_cast<uint8_t>(0x20 + r));
        conv->fill_block(1, 0x33);
        gdn->fill_block(1, 0x44);
    }

    // copy_blocks: 0 -> {2, 3} replicated identically on every rank.
    ctrl->copy_blocks(0, {{0, {2, 3}}});
    for (size_t r = 0; r < 2; ++r) {
        auto conv = reqs[r]->bound_remote("conv_state_table.0");
        auto gdn = reqs[r]->bound_remote("gated_delta_state_table.0");
        EXPECT_TRUE(conv->block_equals(2, static_cast<uint8_t>(0x10 + r)));
        EXPECT_TRUE(conv->block_equals(3, static_cast<uint8_t>(0x10 + r)));
        EXPECT_TRUE(gdn->block_equals(2, static_cast<uint8_t>(0x20 + r)));
        EXPECT_TRUE(gdn->block_equals(3, static_cast<uint8_t>(0x20 + r)));
    }

    // zero_blocks: non-consecutive + consecutive run {0, 2, 3} leaves block 1 untouched.
    ctrl->zero_blocks(0, {0, 2, 3});
    for (size_t r = 0; r < 2; ++r) {
        auto conv = reqs[r]->bound_remote("conv_state_table.0");
        auto gdn = reqs[r]->bound_remote("gated_delta_state_table.0");
        EXPECT_TRUE(conv->block_equals(0, 0x00));
        EXPECT_TRUE(conv->block_equals(1, 0x33));
        EXPECT_TRUE(conv->block_equals(2, 0x00));
        EXPECT_TRUE(conv->block_equals(3, 0x00));
        EXPECT_TRUE(gdn->block_equals(1, 0x44));
        EXPECT_TRUE(gdn->block_equals(3, 0x00));
    }

    // reallocate grow 4 -> 6 with zero_initialize_new_blocks=true: block 1 preserved, blocks 4..5 zeroed.
    ctrl->reallocate(0, 6, /*zero_initialize_new_blocks=*/true);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 6u);
    for (size_t r = 0; r < 2; ++r) {
        auto conv = reqs[r]->bound_remote("conv_state_table.0");
        auto gdn = reqs[r]->bound_remote("gated_delta_state_table.0");
        EXPECT_EQ(conv->get_shape(), (ov::Shape{6, 8, 4}));
        EXPECT_TRUE(conv->block_equals(1, 0x33));
        EXPECT_TRUE(conv->block_equals(4, 0x00));
        EXPECT_TRUE(conv->block_equals(5, 0x00));
        EXPECT_TRUE(gdn->block_equals(1, 0x44));
        EXPECT_TRUE(gdn->block_equals(5, 0x00));
    }

    // reallocate shrink 6 -> 2: block 1 preserved.
    ctrl->reallocate(0, 2, /*zero_initialize_new_blocks=*/false);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 2u);
    for (size_t r = 0; r < 2; ++r) {
        EXPECT_TRUE(reqs[r]->bound_remote("conv_state_table.0")->block_equals(1, 0x33));
        EXPECT_TRUE(reqs[r]->bound_remote("gated_delta_state_table.0")->block_equals(1, 0x44));
    }

    // deallocate frees remote tensors and restores used/available memory.
    ctrl->deallocate(0);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 0u);
    EXPECT_EQ(ctrl->get_available_memory(), 78000u);
    for (size_t r = 0; r < 2; ++r) {
        EXPECT_EQ(reqs[r]->bound_remote("conv_state_table.0"), nullptr);
        EXPECT_EQ(reqs[r]->bound["conv_state_table.0"]->get_shape()[0], 0u);
    }
    // Idempotent deallocate and re-allocate.
    EXPECT_NO_THROW(ctrl->deallocate(0));
    ctrl->allocate(0, 3, /*zero_initialize=*/false);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 3u);
    EXPECT_TRUE(reqs[0]->bound_remote("conv_state_table.0")->block_equals(0, 0xAB));
}

TEST(CacheControllerTest, HybridCacheReportsBothGroupsAndUsesPerRankFreeMemory) {
    // 4 ranks, kv_replicas = 2 (1 KV head/rank -> 2 model KV heads), plus replicated LA group.
    auto kv = make_kv_group(/*rank_kv_heads=*/1, /*head_dim=*/16, /*block_size=*/16, ov::element::i8, /*layer=*/0);
    // rank_kv_bytes = 2 * (1 * 16 * 16 * 1) = 512; model_kv_bytes = 2 * (2 * 16 * 16 * 1) = 1024.
    auto la = make_la_group(/*conv_hidden=*/16,
                            /*conv_window=*/4,
                            /*gdn_heads=*/2,
                            /*gdn_v_dim=*/8,
                            /*gdn_k_dim=*/8,
                            ov::element::f16,
                            ov::element::f16,
                            /*layer=*/1);
    // conv = 128 B, gdn = 256 B => model_la_bytes = rank_la_bytes = 384 B.

    // Test both group orderings: {KEY_VALUE, LINEAR_ATTENTION_STATE} and reversed {LINEAR_ATTENTION_STATE, KEY_VALUE}.
    for (bool reversed : {false, true}) {
        SCOPED_TRACE(reversed ? "LA then KV" : "KV then LA");
        std::vector<ov::CacheGroupInfo> rank_groups = reversed ? std::vector<ov::CacheGroupInfo>{la, kv}
                                                               : std::vector<ov::CacheGroupInfo>{kv, la};
        auto rig = MockRig::build({rank_groups, rank_groups, rank_groups, rank_groups},
                                  /*total=*/1000000,
                                  /*used=*/100000,
                                  /*max_alloc=*/1000000);
        rig.mems[1]->used = 200000;  // tightest rank: free = 1000000 - 220000 = 780000.

        auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/2);
        ASSERT_NE(ctrl, nullptr);

        const size_t kv_idx = reversed ? 1 : 0;
        const size_t la_idx = reversed ? 0 : 1;

        const auto groups = ctrl->get_groups();
        ASSERT_EQ(groups.size(), 2u);
        EXPECT_EQ(groups[kv_idx].kind, ov::CacheKind::KEY_VALUE);
        EXPECT_EQ(groups[kv_idx].block_size, 16u);
        EXPECT_EQ(groups[kv_idx].block_size_in_bytes, 1024u);
        EXPECT_EQ(groups[kv_idx].tensors[0].shape, (ov::PartialShape{ov::Dimension::dynamic(), 2, 16, 16}));

        EXPECT_EQ(groups[la_idx].kind, ov::CacheKind::LINEAR_ATTENTION_STATE);
        EXPECT_EQ(groups[la_idx].block_size, 1u);
        EXPECT_EQ(groups[la_idx].block_size_in_bytes, 384u);
        EXPECT_EQ(groups[la_idx].tensors[0].shape, (ov::PartialShape{ov::Dimension::dynamic(), 16, 4}));
        EXPECT_EQ(groups[la_idx].tensors[1].shape, (ov::PartialShape{ov::Dimension::dynamic(), 2, 8, 8}));

        // ADR 0003: returns min_r(free_r) = 780000.
        const size_t before = ctrl->get_available_memory();
        EXPECT_EQ(before, 780000u);

        auto reqs = rig.make_fake_requests();
        ctrl->register_request(MockRig::as_so_ptrs(reqs));

        // Allocating 100 KV blocks uses 100 * 512 = 51200 B/rank -> free drops by 1.1 * 51200 = 56320.
        ctrl->allocate(kv_idx, 100, false);
        const size_t after_kv = ctrl->get_available_memory();
        EXPECT_LE(after_kv + 100u * 512u, before);
        EXPECT_EQ(after_kv, 1000000u - static_cast<size_t>(static_cast<double>(200000 + 51200) * 1.1));

        // Allocating 50 LA blocks uses 50 * 384 = 19200 B/rank -> free drops further.
        ctrl->allocate(la_idx, 50, false);
        const size_t after_both = ctrl->get_available_memory();
        EXPECT_LE(after_both + 50u * 384u, after_kv);
        EXPECT_EQ(after_both, 1000000u - static_cast<size_t>(static_cast<double>(200000 + 51200 + 19200) * 1.1));

        // Deallocating both restores exact available memory.
        ctrl->deallocate(kv_idx);
        EXPECT_EQ(ctrl->get_available_memory(), 1000000u - static_cast<size_t>(static_cast<double>(200000 + 19200) * 1.1));
        ctrl->deallocate(la_idx);
        EXPECT_EQ(ctrl->get_available_memory(), before);

        // Tight max_allocation on LA's largest tensor (256 B): max_alloc = 256 * 10 + 100 => 10 * 384 = 3840 B cap.
        rig.mems[2]->max_allocation = 256 * 10 + 100;
        EXPECT_EQ(ctrl->get_available_memory(), 10u * 384u);
    }
}

TEST(CacheControllerTest, HybridCacheOperatesPerGroupIndependentlyWithoutClobberingBindings) {
    auto kv = make_kv_group(/*rank_kv_heads=*/2, /*head_dim=*/8, /*block_size=*/8, ov::element::f16, /*layer=*/0);
    auto la = make_la_group(/*conv_hidden=*/8, /*conv_window=*/4, /*gdn_heads=*/2, /*gdn_v_dim=*/4, /*gdn_k_dim=*/4,
                            ov::element::f16, ov::element::f16, /*layer=*/1);
    auto rig = MockRig::build({{kv, la}, {kv, la}});
    auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/1);

    // Request 0 registered BEFORE any allocation.
    auto req0 = rig.make_fake_requests();
    const auto id0 = ctrl->register_request(MockRig::as_so_ptrs(req0));

    // Allocate group 0 (KEY_VALUE) only.
    ctrl->allocate(0, 4, true);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 4u);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(1), 0u);
    for (size_t r = 0; r < 2; ++r) {
        EXPECT_NE(req0[r]->bound_remote("key_cache.0"), nullptr);
        EXPECT_NE(req0[r]->bound_remote("value_cache.0"), nullptr);
        EXPECT_EQ(req0[r]->bound.count("conv_state_table.1"), 0u);
        EXPECT_EQ(req0[r]->bound.count("gated_delta_state_table.1"), 0u);
    }

    // Request 1 registered AFTER group 0 is allocated, BEFORE group 1 is allocated.
    auto req1 = rig.make_fake_requests();
    const auto id1 = ctrl->register_request(MockRig::as_so_ptrs(req1));
    for (size_t r = 0; r < 2; ++r) {
        EXPECT_EQ(req1[r]->bound_remote("key_cache.0"), req0[r]->bound_remote("key_cache.0"));
        EXPECT_EQ(req1[r]->bound.count("conv_state_table.1"), 0u);
    }

    // Record KV tensor pointers and set counts before touching group 1.
    const auto kv0_ptr = req0[0]->bound_remote("key_cache.0");
    const size_t kv0_sets_before = req0[0]->set_counts["key_cache.0"];
    kv0_ptr->fill_block(0, 0x5A);

    // Allocate group 1 (LINEAR_ATTENTION_STATE): must NOT touch KV bindings!
    ctrl->allocate(1, 3, true);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 4u);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(1), 3u);
    EXPECT_EQ(req0[0]->bound_remote("key_cache.0"), kv0_ptr);
    EXPECT_EQ(req0[0]->set_counts["key_cache.0"], kv0_sets_before);
    EXPECT_EQ(req1[0]->bound_remote("conv_state_table.1"), req0[0]->bound_remote("conv_state_table.1"));
    EXPECT_EQ(req0[0]->bound_remote("conv_state_table.1")->get_shape(), (ov::Shape{3, 8, 4}));

    // Paint LA state and verify KV reallocate/copy/zero/deallocate does NOT touch LA!
    const auto la0_ptr = req0[0]->bound_remote("conv_state_table.1");
    const size_t la0_sets_before = req0[0]->set_counts["conv_state_table.1"];
    la0_ptr->fill_block(0, 0x7E);

    ctrl->reallocate(0, 6, true);
    ctrl->copy_blocks(0, {{0, {1}}});
    ctrl->zero_blocks(0, {2});
    EXPECT_EQ(req0[0]->bound_remote("conv_state_table.1"), la0_ptr);
    EXPECT_EQ(req0[0]->set_counts["conv_state_table.1"], la0_sets_before);
    EXPECT_TRUE(la0_ptr->block_equals(0, 0x7E));
    EXPECT_TRUE(req0[0]->bound_remote("key_cache.0")->block_equals(1, 0x5A));

    // Request 2 registered AFTER both groups are allocated gets both bound immediately.
    auto req2 = rig.make_fake_requests();
    const auto id2 = ctrl->register_request(MockRig::as_so_ptrs(req2));
    EXPECT_EQ(req2[0]->bound_remote("key_cache.0"), req0[0]->bound_remote("key_cache.0"));
    EXPECT_EQ(req2[0]->bound_remote("conv_state_table.1"), la0_ptr);

    // Unregister req1, then deallocate group 0: req0 & req2 get placeholders for KV only,
    // req1 is not touched, and group 1 stays intact on all requests.
    ctrl->unregister_request(id1);
    const size_t req1_kv_sets = req1[0]->set_counts["key_cache.0"];
    ctrl->deallocate(0);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 0u);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(1), 3u);
    EXPECT_EQ(req0[0]->bound_remote("key_cache.0"), nullptr);
    EXPECT_EQ(req2[0]->bound_remote("key_cache.0"), nullptr);
    EXPECT_EQ(req1[0]->set_counts["key_cache.0"], req1_kv_sets);
    EXPECT_EQ(req0[0]->bound_remote("conv_state_table.1"), la0_ptr);
    EXPECT_EQ(req0[0]->set_counts["conv_state_table.1"], la0_sets_before);
    EXPECT_TRUE(la0_ptr->block_equals(0, 0x7E));

    ctrl->unregister_request(id0);
    ctrl->unregister_request(id2);
}

TEST(CacheControllerTest, HybridCacheFailedReallocatePreservesPreviousTensorsAndOtherGroup) {
    auto kv = make_kv_group(/*rank_kv_heads=*/2, /*head_dim=*/8, /*block_size=*/8, ov::element::f16, /*layer=*/0);
    auto la = make_la_group(/*conv_hidden=*/8, /*conv_window=*/4, /*gdn_heads=*/2, /*gdn_v_dim=*/4, /*gdn_k_dim=*/4,
                            ov::element::f16, ov::element::f16, /*layer=*/1);
    auto rig = MockRig::build({{kv, la}, {kv, la}});
    auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/1);

    auto req = rig.make_fake_requests();
    ctrl->register_request(MockRig::as_so_ptrs(req));
    ctrl->allocate(0, 3, true);
    ctrl->allocate(1, 2, true);

    auto orig_kv0 = req[0]->bound_remote("key_cache.0");
    auto orig_kv1 = req[1]->bound_remote("key_cache.0");
    auto orig_la0 = req[0]->bound_remote("conv_state_table.1");
    orig_kv0->fill_block(0, 0x11);
    orig_kv1->fill_block(0, 0x22);
    orig_la0->fill_block(0, 0x33);

    // 1. Failure during create_tensor on rank 1 while reallocating group 0.
    rig.mems[1]->fail_next_create = true;
    EXPECT_THROW(ctrl->reallocate(0, 8, false), ov::Exception);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 3u);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(1), 2u);
    EXPECT_EQ(req[0]->bound_remote("key_cache.0"), orig_kv0);
    EXPECT_EQ(req[1]->bound_remote("key_cache.0"), orig_kv1);
    EXPECT_EQ(req[0]->bound_remote("conv_state_table.1"), orig_la0);
    EXPECT_TRUE(orig_kv0->block_equals(0, 0x11));
    EXPECT_TRUE(orig_kv1->block_equals(0, 0x22));
    EXPECT_TRUE(orig_la0->block_equals(0, 0x33));

    // 2. Failure during set_tensor on rank 1 while reallocating group 0 rolls back rank 0's KV binding
    //    without touching group 1.
    const size_t la_sets_before = req[0]->set_counts["conv_state_table.1"];
    req[1]->fail_on_port = "value_cache.0";
    EXPECT_THROW(ctrl->reallocate(0, 5, false), ov::Exception);
    EXPECT_EQ(ctrl->get_num_allocated_blocks(0), 3u);
    EXPECT_EQ(req[0]->bound_remote("key_cache.0"), orig_kv0);
    EXPECT_EQ(req[1]->bound_remote("key_cache.0"), orig_kv1);
    EXPECT_EQ(req[0]->bound_remote("conv_state_table.1"), orig_la0);
    EXPECT_EQ(req[0]->set_counts["conv_state_table.1"], la_sets_before);
}

TEST(CacheControllerTest, HybridCacheCheckAllocatedRequiresEveryGroupAndPortsReturnsUnion) {
    auto kv = make_kv_group(/*rank_kv_heads=*/2, /*head_dim=*/8, /*block_size=*/8, ov::element::f16, /*layer=*/0);
    auto la = make_la_group(/*conv_hidden=*/8, /*conv_window=*/4, /*gdn_heads=*/2, /*gdn_v_dim=*/4, /*gdn_k_dim=*/4,
                            ov::element::f16, ov::element::f16, /*layer=*/1);
    auto rig = MockRig::build({{kv, la}, {kv, la}});
    auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/1);

    // ports() returns union of KV and LA state ports.
    std::vector<std::string> port_names;
    for (const auto& port : ctrl->ports())
        port_names.push_back(port.get_any_name());
    EXPECT_EQ(port_names,
              (std::vector<std::string>{"key_cache.0", "value_cache.0", "conv_state_table.1", "gated_delta_state_table.1"}));

    // Neither group allocated -> throws naming group 0 (KEY_VALUE).
    OV_EXPECT_THROW(ctrl->check_allocated(), ov::Exception, HasSubstr("group 0 (KEY_VALUE)"));

    // Only group 0 allocated -> throws naming group 1 (LINEAR_ATTENTION_STATE).
    ctrl->allocate(0, 2, false);
    OV_EXPECT_THROW(ctrl->check_allocated(), ov::Exception, HasSubstr("group 1 (LINEAR_ATTENTION_STATE)"));

    // Both groups allocated -> succeeds.
    ctrl->allocate(1, 2, false);
    EXPECT_NO_THROW(ctrl->check_allocated());

    // Deallocate group 0 -> throws naming group 0.
    ctrl->deallocate(0);
    OV_EXPECT_THROW(ctrl->check_allocated(), ov::Exception, HasSubstr("group 0 (KEY_VALUE)"));

    // Re-allocate group 0, deallocate group 1 -> throws naming group 1.
    ctrl->allocate(0, 2, false);
    ctrl->deallocate(1);
    OV_EXPECT_THROW(ctrl->check_allocated(), ov::Exception, HasSubstr("group 1 (LINEAR_ATTENTION_STATE)"));
}

TEST(CacheControllerTest, RejectsMismatchedRanksAndInvalidArguments) {
    auto kv = make_kv_group(/*rank_kv_heads=*/2, /*head_dim=*/8, /*block_size=*/8, ov::element::f16, /*layer=*/0);
    auto la = make_la_group(/*conv_hidden=*/8, /*conv_window=*/4, /*gdn_heads=*/2, /*gdn_v_dim=*/4, /*gdn_k_dim=*/4,
                            ov::element::f16, ov::element::f16, /*layer=*/1);

    // 1. Ranks disagree on group count.
    {
        auto rig = MockRig::build({{kv, la}, {kv}});
        OV_EXPECT_THROW(CacheController::create(rig.compiled, rig.devices, rig.core, 1),
                        ov::Exception,
                        HasSubstr("number of plugin-managed cache groups"));
    }

    // 2. Ranks disagree on group kind.
    {
        auto rig = MockRig::build({{kv}, {la}});
        OV_EXPECT_THROW(CacheController::create(rig.compiled, rig.devices, rig.core, 1),
                        ov::Exception,
                        HasSubstr("kind"));
    }

    // 3. Ranks disagree on replicated LA state shapes.
    {
        auto la_other = make_la_group(/*conv_hidden=*/16, 4, 2, 4, 4, ov::element::f16, ov::element::f16, 1);
        auto rig = MockRig::build({{kv, la}, {kv, la_other}});
        OV_EXPECT_THROW(CacheController::create(rig.compiled, rig.devices, rig.core, 1),
                        ov::Exception,
                        HasSubstr("LINEAR_ATTENTION_STATE"));
    }

    // 4. Ranks disagree on KV non-head dimension.
    {
        auto kv_other = make_kv_group(/*rank_kv_heads=*/2, /*head_dim=*/16, /*block_size=*/8, ov::element::f16, 0);
        auto rig = MockRig::build({{kv}, {kv_other}});
        OV_EXPECT_THROW(CacheController::create(rig.compiled, rig.devices, rig.core, 1),
                        ov::Exception,
                        HasSubstr("non-head dimensions"));
    }

    // 5. LA group with block_size != 1.
    {
        auto bad_la = la;
        bad_la.block_size = 16;
        auto rig = MockRig::build({{bad_la}, {bad_la}});
        OV_EXPECT_THROW(CacheController::create(rig.compiled, rig.devices, rig.core, 1),
                        ov::Exception,
                        HasSubstr("block_size == 1"));
    }

    // 6. Total KV heads not divisible by kv_replicas.
    {
        auto kv1 = make_kv_group(/*rank_kv_heads=*/1, 8, 8, ov::element::f16, 0);
        auto rig = MockRig::build({{kv1}, {kv1}});  // total = 2, kv_replicas = 3
        OV_EXPECT_THROW(CacheController::create(rig.compiled, rig.devices, rig.core, /*kv_replicas=*/3),
                        ov::Exception,
                        HasSubstr("not divisible by kv_replicas"));
    }

    // 7. Runtime argument & state validation on a valid hybrid controller.
    {
        auto rig = MockRig::build({{kv, la}, {kv, la}});
        auto ctrl = CacheController::create(rig.compiled, rig.devices, rig.core, 1);
        EXPECT_THROW(ctrl->allocate(2, 4, false), ov::Exception);
        EXPECT_THROW(ctrl->get_num_allocated_blocks(2), ov::Exception);
        EXPECT_THROW(ctrl->allocate(0, 0, false), ov::Exception);
        EXPECT_THROW(ctrl->reallocate(0, 4, false), ov::Exception);
        EXPECT_THROW(ctrl->copy_blocks(0, {{0, {1}}}), ov::Exception);
        EXPECT_THROW(ctrl->zero_blocks(0, {0}), ov::Exception);

        ctrl->allocate(0, 2, false);
        EXPECT_THROW(ctrl->allocate(0, 4, false), ov::Exception);
        EXPECT_THROW(ctrl->reallocate(0, 0, false), ov::Exception);
        EXPECT_THROW(ctrl->copy_blocks(0, {{2, {0}}}), ov::Exception);
        EXPECT_THROW(ctrl->copy_blocks(0, {{0, {2}}}), ov::Exception);
        EXPECT_THROW(ctrl->zero_blocks(0, {2}), ov::Exception);
    }
}

}  // namespace
}  // namespace ov::mp::tests
