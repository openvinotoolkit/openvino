// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/remote_tensor.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"

#include <map>

using namespace cldnn;
using namespace ov::intel_gpu;
using namespace ::tests;

class RemoteTensorStridesTest : public ::testing::Test {};

TEST_F(RemoteTensorStridesTest, get_strides_byte_granular_type) {
    auto& engine = get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    auto tensor = std::make_shared<RemoteTensorImpl>(context, ov::Shape{2, 3}, ov::element::f32);

    EXPECT_EQ(tensor->get_strides(), ov::Strides({12, 4}));
}

TEST_F(RemoteTensorStridesTest, get_strides_dense_sub_byte_type) {
    auto& engine = get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    // u4: 100 elements per row, byte-aligned (100 * 4 bits == 50 bytes).
    auto tensor = std::make_shared<RemoteTensorImpl>(context, ov::Shape{2, 100}, ov::element::u4);

    EXPECT_EQ(tensor->get_strides(), ov::Strides({50, 1}));
}

TEST_F(RemoteTensorStridesTest, get_strides_unaligned_sub_byte_shape_is_empty) {
    auto& engine = get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});

    // u4 with an odd last-dimension count (3 * 4 bits == 12 bits) is not byte-aligned, so byte
    // strides are not representable.
    auto tensor = std::make_shared<RemoteTensorImpl>(context, ov::Shape{2, 3}, ov::element::u4);

    EXPECT_TRUE(tensor->get_strides().empty());
}

#ifndef OV_GPU_WITH_SYCL_RT
// The SYCL context type and SYCL buffers can be shared only with the SYCL runtime.
TEST(RemoteContextWithoutSyclTest, rejects_sycl_context_type) {
    const ov::AnyMap params{ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL)};
    OV_EXPECT_THROW((void)std::make_shared<RemoteContextImpl>(std::map<std::string, RemoteContextImpl::Ptr>{}, params),
                    ov::Exception,
                    testing::HasSubstr("ContextType::SYCL can be shared only with the SYCL runtime"));
}

TEST(RemoteContextWithoutSyclTest, rejects_sycl_buffer) {
    auto& engine = get_test_engine();
    auto context = std::make_shared<RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    OV_EXPECT_THROW(context->create_tensor(ov::element::f32,
                                           ov::Shape{2, 3},
                                           {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::SYCL_BUFFER)}),
                    ov::Exception,
                    testing::HasSubstr("SYCL_BUFFER can be shared only with the SYCL runtime"));
}
#endif
