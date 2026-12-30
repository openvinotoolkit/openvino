// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#ifdef OV_GPU_WITH_SYCL_RT

#include "sycl_test_context.hpp"

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/remote_tensor.hpp"
#include "intel_gpu/runtime/device.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "runtime/sycl/sycl_device.hpp"
#include "runtime/sycl/sycl_engine.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

using namespace sycl_tests;
using ov::intel_gpu::RemoteContextImpl;
using ov::intel_gpu::RemoteTensorImpl;
using ov::intel_gpu::TensorType;

namespace {

std::shared_ptr<RemoteContextImpl> create_sycl_remote_context(const sycl_test_context& ctx) {
    return std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{ctx.sycl_test_engine->get_device()});
}

// Address of the SYCL context that every allocation and queue of the RemoteContext's engine belongs to.
void* get_sycl_context_handle(RemoteContextImpl& context) {
    const auto& engine = cldnn::downcast<const cldnn::sycl::sycl_engine>(context.get_engine());
    return const_cast<void*>(static_cast<const void*>(&engine.get_sycl_context()));
}

struct usm_tensor_case {
    TensorType tensor_type;
    cldnn::allocation_type alloc_type;
    ::sycl::usm::alloc sycl_alloc;
    ov::intel_gpu::SharedMemType shared_mem_type;
};

std::vector<usm_tensor_case> get_supported_usm_tensor_cases(const cldnn::engine& engine) {
    std::vector<usm_tensor_case> cases;
    if (engine.supports_allocation(cldnn::allocation_type::usm_host)) {
        cases.push_back({TensorType::BT_USM_HOST_INTERNAL, cldnn::allocation_type::usm_host, ::sycl::usm::alloc::host,
                         ov::intel_gpu::SharedMemType::USM_HOST_BUFFER});
    }
    if (engine.supports_allocation(cldnn::allocation_type::usm_device)) {
        cases.push_back({TensorType::BT_USM_DEVICE_INTERNAL, cldnn::allocation_type::usm_device, ::sycl::usm::alloc::device,
                         ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER});
    }
    return cases;
}

}  // namespace

TEST(sycl_remote_context, default_context_type_is_sycl) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    ASSERT_EQ(context->get_engine().runtime_type(), cldnn::runtime_types::sycl);

    const auto& props = context->get_property();
    ASSERT_NE(props.find(ov::intel_gpu::context_type.name()), props.end());
    EXPECT_EQ(props.at(ov::intel_gpu::context_type.name()).as<ov::intel_gpu::ContextType>(), ov::intel_gpu::ContextType::SYCL);

    ASSERT_NE(props.find(ov::intel_gpu::ocl_context.name()), props.end());
    EXPECT_EQ(props.at(ov::intel_gpu::ocl_context.name()).as<ov::intel_gpu::gpu_handle_param>(), get_sycl_context_handle(*context));
}

TEST(sycl_remote_context, context_type_string_roundtrip) {
    EXPECT_EQ(ov::Any(ov::intel_gpu::ContextType::SYCL).as<std::string>(), "SYCL");
    EXPECT_EQ(ov::Any(std::string("SYCL")).as<ov::intel_gpu::ContextType>(), ov::intel_gpu::ContextType::SYCL);
}

TEST(sycl_remote_context, create_tensor_without_params) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    const ov::Shape shape{2, 3};
    ov::SoPtr<ov::IRemoteTensor> tensor;
    OV_ASSERT_NO_THROW(tensor = context->create_tensor(ov::element::f32, shape, {}));

    auto remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(tensor._ptr);
    ASSERT_NE(remote_tensor, nullptr);
    EXPECT_EQ(remote_tensor->get_shape(), shape);
    EXPECT_EQ(remote_tensor->get_element_type(), ov::element::f32);
    EXPECT_EQ(remote_tensor->get_original_memory()->get_allocation_type(), cldnn::allocation_type::sycl_buffer);
}

TEST(sycl_remote_context, rejects_unsupported_shared_mem_types) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    // These types are rejected before their other parameters are read, so only shared_mem_type is given.
    const std::vector<ov::intel_gpu::SharedMemType> unsupported_types{ov::intel_gpu::SharedMemType::OCL_BUFFER,
                                                                      ov::intel_gpu::SharedMemType::OCL_IMAGE2D,
                                                                      ov::intel_gpu::SharedMemType::VA_SURFACE,
                                                                      ov::intel_gpu::SharedMemType::DX_BUFFER,
                                                                      ov::intel_gpu::SharedMemType::BUFFER_FROM_HANDLE,
                                                                      ov::intel_gpu::SharedMemType::CPU_VA,
                                                                      ov::intel_gpu::SharedMemType::MMAPED_FILE};
    for (const auto mem_type : unsupported_types) {
        SCOPED_TRACE(ov::Any(mem_type).as<std::string>());
        OV_EXPECT_THROW(context->create_tensor(ov::element::f32, ov::Shape{2, 3}, {ov::intel_gpu::shared_mem_type(mem_type)}),
                        ov::Exception,
                        testing::HasSubstr("is not supported on the SYCL runtime"));
    }
}

TEST(sycl_remote_tensor, buffer_internal_properties) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    auto tensor = std::make_shared<RemoteTensorImpl>(context, ov::Shape{4, 5}, ov::element::f32, TensorType::BT_BUF_INTERNAL);
    ASSERT_EQ(tensor->get_original_memory()->get_allocation_type(), cldnn::allocation_type::sycl_buffer);

    const auto& props = tensor->get_properties();
    ASSERT_NE(props.find(ov::intel_gpu::shared_mem_type.name()), props.end());
    ASSERT_NE(props.find(ov::intel_gpu::mem_handle.name()), props.end());
    ASSERT_NE(props.find(ov::intel_gpu::ocl_context.name()), props.end());

    // The handle is not a cl_mem, so the tensor must not be reported as OCL_BUFFER (which would let
    // ov::intel_gpu::ocl::ClBufferTensor accept it).
    EXPECT_EQ(props.at(ov::intel_gpu::shared_mem_type.name()).as<ov::intel_gpu::SharedMemType>(), ov::intel_gpu::SharedMemType::SYCL_BUFFER);

    // For a SYCL buffer the handle is the address of the plugin-owned sycl::buffer object.
    const auto mem_handle = props.at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>();
    EXPECT_NE(mem_handle, nullptr);
    EXPECT_EQ(mem_handle, tensor->get_original_memory_buf_ptr());
    EXPECT_EQ(props.at(ov::intel_gpu::ocl_context.name()).as<ov::intel_gpu::gpu_handle_param>(), get_sycl_context_handle(*context));
}

TEST(sycl_remote_tensor, shared_mem_type_string_roundtrip) {
    EXPECT_EQ(ov::Any(ov::intel_gpu::SharedMemType::SYCL_BUFFER).as<std::string>(), "SYCL_BUFFER");
    EXPECT_EQ(ov::Any(std::string("SYCL_BUFFER")).as<ov::intel_gpu::SharedMemType>(), ov::intel_gpu::SharedMemType::SYCL_BUFFER);
}

TEST(sycl_remote_tensor, usm_internal_properties) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);
    auto cases = get_supported_usm_tensor_cases(context->get_engine());
    if (cases.empty()) {
        GTEST_SKIP() << "No supported SYCL USM allocation types";
    }

    const auto& sycl_engine = cldnn::downcast<const cldnn::sycl::sycl_engine>(context->get_engine());
    for (const auto& c : cases) {
        SCOPED_TRACE(static_cast<int>(c.tensor_type));
        auto tensor = std::make_shared<RemoteTensorImpl>(context, ov::Shape{4, 5}, ov::element::f32, c.tensor_type);
        ASSERT_EQ(tensor->get_original_memory()->get_allocation_type(), c.alloc_type);

        const auto& props = tensor->get_properties();
        ASSERT_NE(props.find(ov::intel_gpu::shared_mem_type.name()), props.end());
        ASSERT_NE(props.find(ov::intel_gpu::mem_handle.name()), props.end());
        ASSERT_NE(props.find(ov::intel_gpu::ocl_context.name()), props.end());
        EXPECT_EQ(props.at(ov::intel_gpu::shared_mem_type.name()).as<ov::intel_gpu::SharedMemType>(), c.shared_mem_type);

        // For USM the handle is the raw USM pointer, which must belong to the engine's SYCL context.
        const auto mem_handle = props.at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>();
        ASSERT_NE(mem_handle, nullptr);
        EXPECT_EQ(mem_handle, tensor->get_original_memory_buf_ptr());
        EXPECT_EQ(::sycl::get_pointer_type(mem_handle, sycl_engine.get_sycl_context()), c.sycl_alloc);
        EXPECT_EQ(props.at(ov::intel_gpu::ocl_context.name()).as<ov::intel_gpu::gpu_handle_param>(), get_sycl_context_handle(*context));
    }
}

TEST(sycl_remote_tensor, host_roundtrip_copy) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    std::vector<TensorType> tensor_types{TensorType::BT_BUF_INTERNAL};
    for (const auto& c : get_supported_usm_tensor_cases(context->get_engine())) {
        tensor_types.push_back(c.tensor_type);
    }

    const ov::Shape shape{2, 3, 4};
    for (auto tensor_type : tensor_types) {
        SCOPED_TRACE(static_cast<int>(tensor_type));
        auto tensor = std::make_shared<RemoteTensorImpl>(context, shape, ov::element::f32, tensor_type);

        auto host_src = ov::make_tensor(ov::element::f32, shape);
        auto* src_data = static_cast<float*>(host_src->data());
        std::iota(src_data, src_data + ov::shape_size(shape), 1.0f);

        auto host_dst = ov::make_tensor(ov::element::f32, shape);
        auto* dst_data = static_cast<float*>(host_dst->data());
        std::fill(dst_data, dst_data + ov::shape_size(shape), -1.0f);

        OV_ASSERT_NO_THROW(tensor->copy_from(host_src, 0, 0, {}));
        OV_ASSERT_NO_THROW(tensor->copy_to(host_dst, 0, 0, {}));

        const std::vector<float> expected(src_data, src_data + ov::shape_size(shape));
        const std::vector<float> actual(dst_data, dst_data + ov::shape_size(shape));
        EXPECT_EQ(expected, actual);
    }
}

namespace {

ov::AnyMap sycl_buffer_params(::sycl::buffer<std::byte, 1>* buffer) {
    return {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::SYCL_BUFFER),
            ov::intel_gpu::mem_handle(static_cast<ov::intel_gpu::gpu_handle_param>(buffer))};
}

std::vector<float> read_buffer(::sycl::buffer<std::byte, 1>& buffer, size_t count) {
    std::vector<float> values(count);
    ::sycl::host_accessor accessor(buffer, ::sycl::read_only);
    std::memcpy(values.data(), &accessor[0], count * sizeof(float));
    return values;
}

void write_buffer(::sycl::buffer<std::byte, 1>& buffer, const std::vector<float>& values) {
    ::sycl::host_accessor accessor(buffer, ::sycl::write_only);
    std::memcpy(&accessor[0], values.data(), values.size() * sizeof(float));
}

}  // namespace

TEST(sycl_remote_tensor, shares_user_buffer) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    const ov::Shape shape{2, 3, 4};
    const auto count = ov::shape_size(shape);
    ::sycl::buffer<std::byte, 1> user_buffer{::sycl::range<1>(count * sizeof(float))};

    ov::SoPtr<ov::IRemoteTensor> tensor;
    OV_ASSERT_NO_THROW(tensor = context->create_tensor(ov::element::f32, shape, sycl_buffer_params(&user_buffer)));
    auto remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(tensor._ptr);
    ASSERT_NE(remote_tensor, nullptr);
    EXPECT_EQ(remote_tensor->get_original_memory()->get_allocation_type(), cldnn::allocation_type::sycl_buffer);
    EXPECT_EQ(remote_tensor->get_properties().at(ov::intel_gpu::shared_mem_type.name()).as<ov::intel_gpu::SharedMemType>(),
              ov::intel_gpu::SharedMemType::SYCL_BUFFER);

    // The plugin writes to the user's buffer, and the user reads the result through a host accessor.
    auto host_src = ov::make_tensor(ov::element::f32, shape);
    auto* src_data = static_cast<float*>(host_src->data());
    std::iota(src_data, src_data + count, 1.0f);
    OV_ASSERT_NO_THROW(remote_tensor->copy_from(host_src, 0, 0, {}));
    EXPECT_EQ(read_buffer(user_buffer, count), std::vector<float>(src_data, src_data + count));

    // The user writes to its buffer, and the plugin reads the update.
    std::vector<float> user_values(count);
    std::iota(user_values.begin(), user_values.end(), -100.0f);
    write_buffer(user_buffer, user_values);
    auto host_dst = ov::make_tensor(ov::element::f32, shape);
    OV_ASSERT_NO_THROW(remote_tensor->copy_to(host_dst, 0, 0, {}));
    const auto* dst_data = static_cast<const float*>(host_dst->data());
    EXPECT_EQ(std::vector<float>(dst_data, dst_data + count), user_values);
}

// A SYCL sub-buffer can't be split into smaller sub-buffers, but the plugin reinterprets a shared buffer for every copy.
TEST(sycl_remote_tensor, shares_user_sub_buffer_larger_than_tensor) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    const ov::Shape shape{4, 5};
    const auto count = ov::shape_size(shape);
    const auto tensor_bytes = count * sizeof(float);
    const auto& device = cldnn::downcast<const cldnn::sycl::sycl_engine>(*ctx.sycl_test_engine).get_sycl_device();
    const size_t alignment = std::max<size_t>(device.get_info<::sycl::info::device::mem_base_addr_align>() / 8, 1);
    const size_t offset = (tensor_bytes + alignment - 1) / alignment * alignment;
    ::sycl::buffer<std::byte, 1> parent{::sycl::range<1>(offset + 2 * tensor_bytes)};
    ::sycl::buffer<std::byte, 1> user_buffer(parent, ::sycl::id<1>(offset), ::sycl::range<1>(2 * tensor_bytes));
    ASSERT_TRUE(user_buffer.is_sub_buffer());

    ov::SoPtr<ov::IRemoteTensor> tensor;
    OV_ASSERT_NO_THROW(tensor = context->create_tensor(ov::element::f32, shape, sycl_buffer_params(&user_buffer)));
    auto remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(tensor._ptr);
    ASSERT_NE(remote_tensor, nullptr);

    auto host_src = ov::make_tensor(ov::element::f32, shape);
    auto* src_data = static_cast<float*>(host_src->data());
    std::iota(src_data, src_data + count, 1.0f);
    OV_ASSERT_NO_THROW(remote_tensor->copy_from(host_src, 0, 0, {}));
    EXPECT_EQ(read_buffer(user_buffer, count), std::vector<float>(src_data, src_data + count));

    std::vector<float> user_values(count);
    std::iota(user_values.begin(), user_values.end(), -100.0f);
    write_buffer(user_buffer, user_values);
    auto host_dst = ov::make_tensor(ov::element::f32, shape);
    OV_ASSERT_NO_THROW(remote_tensor->copy_to(host_dst, 0, 0, {}));
    const auto* dst_data = static_cast<const float*>(host_dst->data());
    EXPECT_EQ(std::vector<float>(dst_data, dst_data + count), user_values);
}

// The buffer shared by the user can be larger than the tensor, and the storage beyond the tensor belongs to the application.
TEST(sycl_remote_tensor, fill_does_not_touch_storage_beyond_tensor) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    const ov::Shape shape{4, 5};
    const auto count = ov::shape_size(shape);
    const auto tensor_bytes = count * sizeof(float);
    const auto& device = cldnn::downcast<const cldnn::sycl::sycl_engine>(*ctx.sycl_test_engine).get_sycl_device();
    const size_t alignment = std::max<size_t>(device.get_info<::sycl::info::device::mem_base_addr_align>() / 8, 1);
    const size_t offset = (tensor_bytes + alignment - 1) / alignment * alignment;
    ::sycl::buffer<std::byte, 1> parent{::sycl::range<1>(offset + 2 * tensor_bytes)};
    ::sycl::buffer<std::byte, 1> sub_buffer(parent, ::sycl::id<1>(offset), ::sycl::range<1>(2 * tensor_bytes));
    ::sycl::buffer<std::byte, 1> plain_buffer{::sycl::range<1>(2 * tensor_bytes)};

    for (auto* user_buffer : {&plain_buffer, &sub_buffer}) {
        SCOPED_TRACE(user_buffer->is_sub_buffer() ? "sub-buffer" : "buffer");
        const auto sentinel = static_cast<std::byte>(0xAB);
        {
            ::sycl::host_accessor acc(*user_buffer, ::sycl::write_only);
            std::fill(acc.begin(), acc.end(), sentinel);
        }

        ov::SoPtr<ov::IRemoteTensor> tensor;
        OV_ASSERT_NO_THROW(tensor = context->create_tensor(ov::element::f32, shape, sycl_buffer_params(user_buffer)));
        auto remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(tensor._ptr);
        ASSERT_NE(remote_tensor, nullptr);

        auto stream = ctx.sycl_test_engine->create_stream(::tests::get_test_default_config(*ctx.sycl_test_engine));
        OV_ASSERT_NO_THROW(remote_tensor->get_original_memory()->fill(*stream, static_cast<unsigned char>(0), {}, true));

        ::sycl::host_accessor acc(*user_buffer, ::sycl::read_only);
        for (size_t i = 0; i < 2 * tensor_bytes; i++) {
            ASSERT_EQ(acc[i], i < tensor_bytes ? std::byte{0} : sentinel) << "byte " << i;
        }
    }
}

TEST(sycl_remote_tensor, shares_reinterpreted_typed_buffer) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    const ov::Shape shape{4, 5};
    const auto count = ov::shape_size(shape);
    ::sycl::buffer<float, 1> typed_buffer{::sycl::range<1>(count)};
    // A buffer of another element type is shared through a std::byte view of the same storage.
    auto byte_buffer = typed_buffer.reinterpret<std::byte, 1>(::sycl::range<1>(count * sizeof(float)));

    ov::SoPtr<ov::IRemoteTensor> tensor;
    OV_ASSERT_NO_THROW(tensor = context->create_tensor(ov::element::f32, shape, sycl_buffer_params(&byte_buffer)));
    auto remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(tensor._ptr);
    ASSERT_NE(remote_tensor, nullptr);

    auto host_src = ov::make_tensor(ov::element::f32, shape);
    auto* src_data = static_cast<float*>(host_src->data());
    std::iota(src_data, src_data + count, 0.5f);
    OV_ASSERT_NO_THROW(remote_tensor->copy_from(host_src, 0, 0, {}));

    ::sycl::host_accessor accessor(typed_buffer, ::sycl::read_only);
    for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(accessor[i], src_data[i]) << "at index " << i;
    }
}

TEST(sycl_remote_tensor, rejects_invalid_user_buffer) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    const ov::Shape shape{2, 3, 4};
    ::sycl::buffer<std::byte, 1> small_buffer{::sycl::range<1>(ov::shape_size(shape) * sizeof(float) - 1)};
    OV_EXPECT_THROW(context->create_tensor(ov::element::f32, shape, sycl_buffer_params(&small_buffer)),
                    ov::Exception,
                    testing::HasSubstr("The shared SYCL buffer is too small"));
    OV_EXPECT_THROW(context->create_tensor(ov::element::f32, shape, sycl_buffer_params(nullptr)),
                    ov::Exception,
                    testing::HasSubstr("Can't share a SYCL buffer as the user handle is nullptr"));
}

TEST(sycl_remote_tensor, user_buffers_at_same_address_are_not_mixed) {
    auto ctx = create_sycl_test_context();
    auto context = create_sycl_remote_context(ctx);

    const ov::Shape shape{2, 3, 4};
    const auto count = ov::shape_size(shape);
    const ::sycl::range<1> range(count * sizeof(float));

    // The first tensor stays alive after the user's buffer object is destroyed, and a second buffer is then created
    // at the same address. The second tensor must use the storage of the second buffer.
    std::optional<::sycl::buffer<std::byte, 1>> user_buffer;
    user_buffer.emplace(range);
    auto* const first_address = &*user_buffer;
    ov::SoPtr<ov::IRemoteTensor> first_tensor;
    OV_ASSERT_NO_THROW(first_tensor = context->create_tensor(ov::element::f32, shape, sycl_buffer_params(&*user_buffer)));
    write_buffer(*user_buffer, std::vector<float>(count, 1.0f));

    user_buffer.emplace(range);
    ASSERT_EQ(&*user_buffer, first_address);
    write_buffer(*user_buffer, std::vector<float>(count, 2.0f));
    ov::SoPtr<ov::IRemoteTensor> second_tensor;
    OV_ASSERT_NO_THROW(second_tensor = context->create_tensor(ov::element::f32, shape, sycl_buffer_params(&*user_buffer)));

    const auto read_tensor = [&](const ov::SoPtr<ov::IRemoteTensor>& tensor) {
        auto host = ov::make_tensor(ov::element::f32, shape);
        std::dynamic_pointer_cast<RemoteTensorImpl>(tensor._ptr)->copy_to(host, 0, 0, {});
        const auto* data = static_cast<const float*>(host->data());
        return std::vector<float>(data, data + count);
    };
    EXPECT_EQ(read_tensor(first_tensor), std::vector<float>(count, 1.0f));
    EXPECT_EQ(read_tensor(second_tensor), std::vector<float>(count, 2.0f));
}

// A SYCL context and an in-order queue created by the application, separate from the context of the plugin's
// default RemoteContext, are shared with the plugin.
class sycl_remote_shared_context : public ::testing::Test {
protected:
    void SetUp() override {
        ctx = create_sycl_test_context();
        default_context = std::make_shared<RemoteContextImpl>("GPU.0", std::vector<cldnn::device::ptr>{ctx.sycl_test_engine->get_device()});
        known_contexts = {{"0", default_context}};

        const auto& device = get_user_device();
        user_context.emplace(device);
        user_queue.emplace(*user_context, device, ::sycl::property::queue::in_order{});
    }

    const ::sycl::device& get_user_device() const {
        return cldnn::downcast<const cldnn::sycl::sycl_engine>(*ctx.sycl_test_engine).get_sycl_device();
    }

    ov::AnyMap shared_context_params(::sycl::queue* queue = nullptr) {
        ov::AnyMap params{ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL),
                          ov::intel_gpu::ocl_context(static_cast<ov::intel_gpu::gpu_handle_param>(&*user_context))};
        if (queue != nullptr) {
            params.insert(ov::intel_gpu::ocl_queue(static_cast<ov::intel_gpu::gpu_handle_param>(queue)));
        }
        return params;
    }

    std::shared_ptr<RemoteContextImpl> create_shared_context(const ov::AnyMap& params) {
        return std::make_shared<RemoteContextImpl>(known_contexts, params);
    }

    void set_known_devices(const std::vector<::sycl::device>& devices) {
        known_contexts.clear();
        for (size_t index = 0; index < devices.size(); ++index) {
            const auto& device = devices[index];
            auto listed = std::make_shared<cldnn::sycl::sycl_device>(device, ::sycl::context(device), device.get_platform());
            const auto id = std::to_string(index);
            known_contexts.emplace(id, std::make_shared<RemoteContextImpl>("GPU." + id, std::vector<cldnn::device::ptr>{listed}, false));
        }
    }

    sycl_test_context ctx;
    std::shared_ptr<RemoteContextImpl> default_context;
    std::map<std::string, RemoteContextImpl::Ptr> known_contexts;
    std::optional<::sycl::context> user_context;
    std::optional<::sycl::queue> user_queue;
};

TEST_F(sycl_remote_shared_context, uses_user_context) {
    auto shared = create_shared_context(shared_context_params());

    const auto& engine = cldnn::downcast<const cldnn::sycl::sycl_engine>(shared->get_engine());
    const auto& default_engine = cldnn::downcast<const cldnn::sycl::sycl_engine>(default_context->get_engine());
    EXPECT_TRUE(engine.get_sycl_context() == *user_context);
    EXPECT_FALSE(engine.get_sycl_context() == default_engine.get_sycl_context());

    const auto& props = shared->get_property();
    EXPECT_EQ(props.at(ov::intel_gpu::context_type.name()).as<ov::intel_gpu::ContextType>(), ov::intel_gpu::ContextType::SYCL);
    auto* reported = static_cast<::sycl::context*>(props.at(ov::intel_gpu::ocl_context.name()).as<ov::intel_gpu::gpu_handle_param>());
    ASSERT_NE(reported, nullptr);
    EXPECT_TRUE(*reported == *user_context);

    // The device of the user context is matched with the default context to get the device name.
    EXPECT_EQ(shared->get_device_name(), "GPU.0");
    EXPECT_EQ(shared->get_external_queue(), nullptr);
}

TEST_F(sycl_remote_shared_context, tensors_are_allocated_in_user_context) {
    auto shared = create_shared_context(shared_context_params());
    auto cases = get_supported_usm_tensor_cases(shared->get_engine());
    if (cases.empty()) {
        GTEST_SKIP() << "No supported SYCL USM allocation types";
    }

    for (const auto& c : cases) {
        SCOPED_TRACE(static_cast<int>(c.tensor_type));
        auto tensor = std::make_shared<RemoteTensorImpl>(shared, ov::Shape{4, 5}, ov::element::f32, c.tensor_type);
        const auto mem_handle = tensor->get_properties().at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>();
        ASSERT_NE(mem_handle, nullptr);
        EXPECT_EQ(::sycl::get_pointer_type(mem_handle, *user_context), c.sycl_alloc);
    }
}

TEST_F(sycl_remote_shared_context, shares_user_usm_allocation) {
    auto shared = create_shared_context(shared_context_params());
    if (!shared->get_engine().use_unified_shared_memory()) {
        GTEST_SKIP() << "USM is not supported on this device";
    }

    const ov::Shape shape{2, 3, 4};
    const auto count = ov::shape_size(shape);
    std::unique_ptr<float, std::function<void(float*)>> user_mem(::sycl::malloc_device<float>(count, *user_queue),
                                                                 [this](float* ptr) {
                                                                     ::sycl::free(ptr, *user_context);
                                                                 });
    ASSERT_NE(user_mem, nullptr);

    auto host_src = ov::make_tensor(ov::element::f32, shape);
    auto* src_data = static_cast<float*>(host_src->data());
    std::iota(src_data, src_data + count, 1.0f);

    {
        // The plugin writes to the application's allocation through a tensor that wraps it.
        const ov::AnyMap tensor_params{ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_USER_BUFFER),
                                       ov::intel_gpu::mem_handle(static_cast<ov::intel_gpu::gpu_handle_param>(user_mem.get()))};
        ov::SoPtr<ov::IRemoteTensor> tensor;
        OV_ASSERT_NO_THROW(tensor = shared->create_tensor(ov::element::f32, shape, tensor_params));
        auto remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(tensor._ptr);
        ASSERT_NE(remote_tensor, nullptr);
        OV_ASSERT_NO_THROW(remote_tensor->copy_from(host_src, 0, 0, {}));
    }

    // The application reads the result back through its own queue.
    std::vector<float> actual(count, -1.0f);
    user_queue->memcpy(actual.data(), user_mem.get(), count * sizeof(float)).wait();

    const std::vector<float> expected(src_data, src_data + count);
    EXPECT_EQ(expected, actual);
}

// A model compiled in a shared SYCL context with the user queue reads a shared SYCL buffer and writes a USM allocation of
// the application, which the application reads back through its own queue.
TEST_F(sycl_remote_shared_context, infers_on_user_queue) {
    if (!ctx.sycl_test_engine->use_unified_shared_memory()) {
        GTEST_SKIP() << "USM is not supported on this device";
    }

    const ov::Shape shape{2, 3, 4};
    const auto count = ov::shape_size(shape);
    // The allocations of the application are declared first, so that they outlive the compiled model.
    ::sycl::buffer<std::byte, 1> user_input{::sycl::range<1>(count * sizeof(float))};
    std::unique_ptr<float, std::function<void(float*)>> user_output(::sycl::malloc_device<float>(count, *user_queue),
                                                                    [this](float* ptr) {
                                                                        ::sycl::free(ptr, *user_context);
                                                                    });
    ASSERT_NE(user_output, nullptr);

    ov::Core core;
    auto context = core.create_context("GPU", shared_context_params(&*user_queue));
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{param});
    auto compiled_model = core.compile_model(model, context, ov::hint::inference_precision(ov::element::f32));
    auto request = compiled_model.create_infer_request();

    std::vector<float> input_values(count);
    std::iota(input_values.begin(), input_values.end(), -10.0f);
    write_buffer(user_input, input_values);
    request.set_input_tensor(context.create_tensor(ov::element::f32, shape, sycl_buffer_params(&user_input)));
    request.set_output_tensor(context.create_tensor(
        ov::element::f32,
        shape,
        {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_USER_BUFFER),
         ov::intel_gpu::mem_handle(static_cast<ov::intel_gpu::gpu_handle_param>(user_output.get()))}));
    OV_ASSERT_NO_THROW(request.infer());

    std::vector<float> actual(count, -1.0f);
    user_queue->memcpy(actual.data(), user_output.get(), count * sizeof(float)).wait();

    std::vector<float> expected(count);
    std::transform(input_values.begin(), input_values.end(), expected.begin(), [](float value) {
        return std::max(value, 0.0f);
    });
    EXPECT_EQ(expected, actual);
}

TEST_F(sycl_remote_shared_context, uses_user_queue) {
    auto shared = create_shared_context(shared_context_params(&*user_queue));
    EXPECT_EQ(shared->get_external_queue(), static_cast<ov::intel_gpu::gpu_handle_param>(&*user_queue));
    EXPECT_EQ(shared->get_property().at(ov::intel_gpu::ocl_queue.name()).as<ov::intel_gpu::gpu_handle_param>(),
              static_cast<ov::intel_gpu::gpu_handle_param>(&*user_queue));

    cldnn::stream::ptr stream;
    OV_ASSERT_NO_THROW(stream = shared->get_engine().create_stream(::tests::get_test_default_config(shared->get_engine()),
                                                                   shared->get_external_queue()));
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->get_queue_type(), ov::intel_gpu::QueueTypes::in_order);
}

TEST_F(sycl_remote_shared_context, rejects_queue_of_another_context) {
    ::sycl::context other_context(get_user_device());
    ::sycl::queue other_queue(other_context, get_user_device(), ::sycl::property::queue::in_order{});

    auto shared = create_shared_context(shared_context_params(&other_queue));
    OV_EXPECT_THROW(shared->get_engine().create_stream(::tests::get_test_default_config(shared->get_engine()), shared->get_external_queue()),
                    ov::Exception,
                    testing::HasSubstr("does not belong to the SYCL context of the engine"));
}

TEST_F(sycl_remote_shared_context, rejects_invalid_params) {
    const auto user_handle = static_cast<ov::intel_gpu::gpu_handle_param>(&*user_context);

    // Missing or null context handle
    OV_EXPECT_THROW(create_shared_context({ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL)}),
                    ov::Exception,
                    testing::HasSubstr("No parameter OCL_CONTEXT found"));
    OV_EXPECT_THROW(create_shared_context({ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL),
                                           ov::intel_gpu::ocl_context(static_cast<ov::intel_gpu::gpu_handle_param>(nullptr))}),
                    ov::Exception,
                    testing::HasSubstr("Can't create shared SYCL context as user handle is nullptr"));
    // Only a SYCL context can be shared with the SYCL runtime
    OV_EXPECT_THROW(create_shared_context({ov::intel_gpu::context_type(ov::intel_gpu::ContextType::OCL), ov::intel_gpu::ocl_context(user_handle)}),
                    ov::Exception,
                    testing::HasSubstr("Only ContextType::SYCL can be shared with the SYCL runtime"));
    // A tile of the user context can't be selected
    OV_EXPECT_THROW(create_shared_context({ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL),
                                           ov::intel_gpu::ocl_context(user_handle),
                                           ov::intel_gpu::tile_id(0)}),
                    ov::Exception,
                    testing::HasSubstr("tile_id is not supported for a shared context with the SYCL runtime"));
}

TEST_F(sycl_remote_shared_context, context_device_id) {
    const auto n_devices = static_cast<int>(user_context->get_devices().size());
    const auto& device = get_user_device();
    int own_index = -1;
    for (int i = 0; i < n_devices; i++) {
        if (user_context->get_devices()[i] == device) {
            own_index = i;
        }
    }
    ASSERT_GE(own_index, 0);

    // An explicit index selects the device at that position of the context
    auto params = shared_context_params();
    params.insert(ov::intel_gpu::ocl_context_device_id(own_index));
    auto shared = create_shared_context(params);
    const auto& engine = cldnn::downcast<const cldnn::sycl::sycl_engine>(shared->get_engine());
    EXPECT_TRUE(engine.get_sycl_device() == device);

    // Out-of-range indices are rejected
    for (int bad_id : {n_devices, n_devices + 1, -1}) {
        SCOPED_TRACE(bad_id);
        auto bad_params = shared_context_params();
        bad_params.insert(ov::intel_gpu::ocl_context_device_id(bad_id));
        OV_EXPECT_THROW(create_shared_context(bad_params),
                        ov::Exception,
                        testing::HasSubstr("User defined context does not have supported GPU device"));
    }
}

// Needs at least two GPUs of the same kind on the platform of the test device, and skips otherwise.
TEST_F(sycl_remote_shared_context, multi_device_context) {
    const auto& test_device = get_user_device();
    std::vector<::sycl::device> gpus;
    for (const auto& device : test_device.get_platform().get_devices()) {
        if (device.is_gpu() && device.get_backend() == test_device.get_backend() &&
            device.get_info<::sycl::info::device::vendor_id>() == test_device.get_info<::sycl::info::device::vendor_id>()) {
            gpus.push_back(device);
        }
    }
    if (gpus.size() < 2) {
        GTEST_SKIP() << "At least two GPUs are needed to build a multi-device context";
    }

    ::sycl::context multi_context(gpus);
    const auto context_devices = multi_context.get_devices();
    ASSERT_GE(context_devices.size(), 2u);
    set_known_devices(context_devices);
    const auto params_with = [&](std::optional<int> index, ::sycl::queue* queue = nullptr) {
        ov::AnyMap params{ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL),
                          ov::intel_gpu::ocl_context(static_cast<ov::intel_gpu::gpu_handle_param>(&multi_context))};
        if (index) {
            params.insert(ov::intel_gpu::ocl_context_device_id(*index));
        }
        if (queue != nullptr) {
            params.insert(ov::intel_gpu::ocl_queue(static_cast<ov::intel_gpu::gpu_handle_param>(queue)));
        }
        return params;
    };
    const auto engine_device = [](RemoteContextImpl& context) {
        return cldnn::downcast<const cldnn::sycl::sycl_engine>(context.get_engine()).get_sycl_device();
    };
    // Compiles and runs a small model, which builds its kernels in the shared context for the selected device
    const auto run_relu = [](cldnn::engine& engine) {
        const cldnn::layout layout{ov::PartialShape{1, 1, 2, 4}, cldnn::data_types::f32, cldnn::format::bfyx};
        cldnn::topology topology(cldnn::input_layout("input", layout),
                                 cldnn::activation("relu", cldnn::input_info("input"), cldnn::activation_func::relu));
        cldnn::network network(engine, topology, ::tests::get_test_default_config(engine));

        auto input = engine.allocate_memory(layout);
        {
            const std::vector<float> values{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, -3.0f, 3.0f, -4.0f};
            cldnn::mem_lock<float, cldnn::mem_lock_type::write> lock(input, network.get_stream());
            std::copy(values.begin(), values.end(), lock.begin());
        }
        network.set_input_data("input", input);
        auto output = network.execute().at("relu").get_memory();
        cldnn::mem_lock<float, cldnn::mem_lock_type::read> lock(output, network.get_stream());
        return std::vector<float>(lock.begin(), lock.end());
    };
    const std::vector<float> expected_relu{0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 0.0f, 3.0f, 0.0f};

    // Without an index, the first device of the context is selected
    auto first = create_shared_context(params_with(std::nullopt));
    EXPECT_TRUE(engine_device(*first) == context_devices.front());
    EXPECT_TRUE(cldnn::downcast<const cldnn::sycl::sycl_engine>(first->get_engine()).get_sycl_context() == multi_context);

    // Each index selects the device at that position, the device name follows the matching default context, and a
    // model compiles and runs on that device
    for (size_t index = 0; index < context_devices.size(); index++) {
        SCOPED_TRACE(index);
        auto shared = create_shared_context(params_with(static_cast<int>(index)));
        EXPECT_TRUE(engine_device(*shared) == context_devices[index]);
        EXPECT_EQ(shared->get_device_name(), "GPU." + std::to_string(index));
        std::vector<float> actual;
        OV_ASSERT_NO_THROW(actual = run_relu(shared->get_engine()));
        EXPECT_EQ(actual, expected_relu);
    }

    // A queue of another device of the same context is rejected when the stream is created
    ::sycl::queue other_queue(multi_context, context_devices[1], ::sycl::property::queue::in_order{});
    auto shared = create_shared_context(params_with(0, &other_queue));
    OV_EXPECT_THROW(shared->get_engine().create_stream(::tests::get_test_default_config(shared->get_engine()), shared->get_external_queue()),
                    ov::Exception,
                    testing::HasSubstr("does not belong to the SYCL device of the engine"));
}

// A GPU that can be partitioned into NUMA tiles reports its sub-devices in addition to itself, which must not make
// sharing a context of the root device fail. Skipped when no GPU of the platform can be partitioned.
TEST_F(sycl_remote_shared_context, shares_context_of_partitionable_device) {
    using namespace ::sycl::info;
    const auto is_partitionable = [](const ::sycl::device& gpu) {
        if (gpu.get_info<device::partition_max_sub_devices>() == 0) {
            return false;
        }
        const auto props = gpu.get_info<device::partition_properties>();
        const auto domains = gpu.get_info<device::partition_affinity_domains>();
        const auto has_domain = [&](partition_affinity_domain domain) {
            return std::find(domains.begin(), domains.end(), domain) != domains.end();
        };
        return std::find(props.begin(), props.end(), partition_property::partition_by_affinity_domain) != props.end() &&
               has_domain(partition_affinity_domain::numa) && has_domain(partition_affinity_domain::next_partitionable);
    };

    const auto& test_device = get_user_device();
    std::optional<::sycl::device> root;
    for (const auto& candidate : test_device.get_platform().get_devices()) {
        if (candidate.is_gpu() && candidate.get_backend() == test_device.get_backend() && is_partitionable(candidate)) {
            root = candidate;
            break;
        }
    }
    if (!root) {
        GTEST_SKIP() << "No GPU that can be partitioned into NUMA tiles";
    }

    set_known_devices({*root});
    ::sycl::context root_context(*root);
    ov::AnyMap params{ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL),
                      ov::intel_gpu::ocl_context(static_cast<ov::intel_gpu::gpu_handle_param>(&root_context))};
    std::shared_ptr<RemoteContextImpl> shared;
    OV_ASSERT_NO_THROW(shared = create_shared_context(params));
    const auto& engine = cldnn::downcast<const cldnn::sycl::sycl_engine>(shared->get_engine());
    EXPECT_TRUE(engine.get_sycl_device() == *root);
    EXPECT_TRUE(engine.get_sycl_context() == root_context);
}

TEST_F(sycl_remote_shared_context, rejects_unlisted_device) {
    known_contexts.clear();

    OV_EXPECT_THROW(create_shared_context(shared_context_params()), ov::Exception, testing::HasSubstr("not among the devices enumerated by the GPU plugin"));
}

TEST(sycl_remote_context, rejects_unsupported_vendors_and_backends) {
    const auto supported = [](const ::sycl::device& device) {
        return cldnn::sycl::matches_build_config(device.get_info<::sycl::info::device::vendor_id>(), device.get_backend());
    };
    cldnn::sycl::sycl_device_detector detector;
    const auto listed = detector.get_available_devices(nullptr, nullptr, 0, -1);
    for (const auto& [id, device] : listed) {
        const auto listed_device = std::dynamic_pointer_cast<cldnn::sycl::sycl_device>(device);
        ASSERT_NE(listed_device, nullptr);
        EXPECT_TRUE(supported(listed_device->get_device())) << id;
    }

    bool checked = false;
    for (const auto& device : ::sycl::device::get_devices(::sycl::info::device_type::gpu)) {
        if (supported(device)) {
            continue;
        }
        ::sycl::context context(device);
        OV_EXPECT_THROW(detector.get_available_devices(&context, nullptr, 0, -1),
                        ov::Exception,
                        testing::HasSubstr("User defined context does not have supported GPU device"));
        checked = true;
    }
    if (!checked) {
        GTEST_SKIP() << "No GPU with an unsupported vendor or backend available";
    }
}

TEST(sycl_remote_context, deduplicates_level_zero_and_opencl_before_sharing) {
    if (!cldnn::sycl::matches_build_config(cldnn::INTEL_VENDOR_ID, ::sycl::backend::ext_oneapi_level_zero) ||
        !cldnn::sycl::matches_build_config(cldnn::INTEL_VENDOR_ID, ::sycl::backend::opencl)) {
        GTEST_SKIP() << "This build does not support both Level Zero and OpenCL for Intel GPUs";
    }

    const auto is_target_gpu = [](const ::sycl::device& device) {
        const auto backend = device.get_backend();
        return (backend == ::sycl::backend::ext_oneapi_level_zero || backend == ::sycl::backend::opencl) &&
               device.get_info<::sycl::info::device::vendor_id>() == cldnn::INTEL_VENDOR_ID;
    };
    ov::Core core;
    std::map<std::string, ::sycl::device> listed;
    for (const auto& id : core.get_property("GPU", ov::available_devices)) {
        const auto context = core.get_default_context("GPU." + id);
        const auto params = context.get_params();
        ASSERT_EQ(params.at(ov::intel_gpu::context_type.name()).as<ov::intel_gpu::ContextType>(), ov::intel_gpu::ContextType::SYCL);
        auto* const handle = params.at(ov::intel_gpu::ocl_context.name()).as<ov::intel_gpu::gpu_handle_param>();
        ASSERT_NE(handle, nullptr);
        const auto devices = static_cast<const ::sycl::context*>(handle)->get_devices();
        ASSERT_EQ(devices.size(), 1U);
        if (is_target_gpu(devices.front())) {
            listed.emplace("GPU." + id, devices.front());
        }
    }

    struct identified_gpu {
        ::sycl::device device;
        ov::device::UUID uuid;
        cldnn::pci_bus_info pci;
    };
    std::vector<identified_gpu> gpus;
    for (const auto& device : ::sycl::device::get_devices(::sycl::info::device_type::gpu)) {
        if (!is_target_gpu(device)) {
            continue;
        }
        const auto uuid = cldnn::sycl::get_device_uuid(device);
        const auto pci = cldnn::sycl::get_pci_bus_info(device);
        if (uuid && pci) {
            gpus.push_back({device, *uuid, *pci});
        }
    }

    const auto try_context = [](const ::sycl::device& device) -> std::optional<::sycl::context> {
        try {
            ::sycl::context context(device);
            cldnn::sycl::sycl_device probe(device, context, device.get_platform());
            return context;
        } catch (const std::exception& error) {
            testing::Test::RecordProperty(device.get_backend() == ::sycl::backend::opencl ? "opencl_error" : "level_zero_error", error.what());
            return std::nullopt;
        }
    };
    const auto share = [&](::sycl::context& context) {
        return core.create_context("GPU",
                                   {ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL),
                                    ov::intel_gpu::ocl_context(static_cast<ov::intel_gpu::gpu_handle_param>(&context))});
    };
    size_t checked = 0;
    for (const auto& level_zero : gpus) {
        if (level_zero.device.get_backend() != ::sycl::backend::ext_oneapi_level_zero) {
            continue;
        }
        const auto matches = [&](const identified_gpu& gpu) {
            return gpu.uuid.uuid == level_zero.uuid.uuid && gpu.pci == level_zero.pci;
        };
        const auto opencl = std::find_if(gpus.begin(), gpus.end(), [&](const identified_gpu& gpu) {
            return gpu.device.get_backend() == ::sycl::backend::opencl && matches(gpu);
        });
        if (opencl == gpus.end() || std::count_if(gpus.begin(), gpus.end(), matches) != 2) {
            continue;
        }

        SCOPED_TRACE(testing::Message() << "GPU UUID: " << level_zero.uuid);
        auto level_zero_context = try_context(level_zero.device);
        auto opencl_context = try_context(opencl->device);
        if (!level_zero_context && !opencl_context) {
            continue;
        }
        const auto& expected_device = level_zero_context ? level_zero.device : opencl->device;
        std::vector<std::string> names;
        for (const auto& [name, device] : listed) {
            if (device == level_zero.device || device == opencl->device) {
                EXPECT_TRUE(device == expected_device);
                names.push_back(name);
            }
        }
        ASSERT_EQ(names.size(), 1U);
        auto& selected = level_zero_context ? *level_zero_context : *opencl_context;
        EXPECT_EQ(share(selected).get_device_name(), names.front());
        if (level_zero_context && opencl_context) {
            OV_EXPECT_THROW(share(*opencl_context), ov::Exception, testing::HasSubstr("not among the devices enumerated by the GPU plugin"));
        }
        ++checked;
    }
    if (checked == 0) {
        GTEST_SKIP() << "No usable Intel GPU with a unique matching UUID and PCI address on Level Zero and OpenCL";
    }
}

#endif  // OV_GPU_WITH_SYCL_RT
