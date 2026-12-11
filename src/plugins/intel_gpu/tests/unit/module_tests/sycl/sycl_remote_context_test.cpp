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
#include "intel_gpu/runtime/memory_caps.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "runtime/sycl/sycl_engine.hpp"

#include <memory>
#include <numeric>
#include <string>
#include <utility>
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

#endif  // OV_GPU_WITH_SYCL_RT
